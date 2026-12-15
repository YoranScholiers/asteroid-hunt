"""PC worker: refuses unsafe units, waits for download permits, reports fixed fields only."""
import json
import tempfile
import threading
import unittest
from pathlib import Path

from hunt import worker
from hunt.ledger import Ledger
from hunt.server import make_handler
from http.server import ThreadingHTTPServer


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


class LocalServer:
    """The server API called straight on a Ledger (same calls the HTTP handler makes)."""
    def __init__(self, ledger, name):
        self.l, self.name, self.calls = ledger, name, []

    def __call__(self, path, body=None):
        body = body or {}
        self.calls.append((path, body))
        if path == "claim":
            return {"unit": self.l.claim(self.name, body.get("kinds"))}
        if path == "finish":
            return {"status": self.l.finish(self.name, body["key"], body["ok"], body.get("result"), body.get("error"))}
        if path == "permit":
            pid, wait = self.l.permit(self.name, body["archive"])
            return {"permit": pid} if pid else {"wait": wait}
        if path == "release":
            self.l.release(self.name, body["permit"])
            return {}
        if path == "heartbeat":
            self.l.heartbeat(self.name, body.get("status"), body.get("renew", []), body.get("permits", []))
            return {}
        raise KeyError(path)


class FakeDash:
    def __init__(self, clock, polls=2, final="done"):
        self.clock, self.polls, self.final, self.jobs = clock, polls, final, []

    def submit(self, cmd, args, label):
        self.jobs.append(dict(cmd=cmd, args=args, label=label, n=0))
        return f"job{len(self.jobs)}"

    def status(self, jid):
        j = self.jobs[int(jid[3:]) - 1]
        j["n"] += 1
        return dict(id=jid, status="running" if j["n"] <= self.polls else self.final, rc=0)


class TestCheckUnit(unittest.TestCase):
    def test_refusals(self):
        ok = dict(key="k", kind="decam-run", args=["--night", "2019-08-31", "--ra", "348.7", "--dec", "-6.0",
                                                   "--ccd", "28", "--offline"])
        self.assertIsNone(worker.check_unit(ok))
        for bad in (dict(ok, kind="autopilot"), dict(ok, kind="rm"),
                    dict(ok, args=["--out", "x.ecsv"]), dict(ok, args=["--out=x"]),
                    dict(ok, args=["../../etc"]), dict(ok, args=["/data/x"]), dict(ok, args=["a b"]),
                    dict(ok, args=["$(reboot)"]), dict(ok, args="--night"), dict(ok, args=["x"] * 61)):
            self.assertIsNotNone(worker.check_unit(bad), bad)
        self.assertIsNotNone(worker.check_unit(ok, kinds={"revet"}))

    def test_archive(self):
        self.assertEqual(worker.needs_archive(dict(kind="decam-run", args=[])), "noirlab")
        self.assertIsNone(worker.needs_archive(dict(kind="decam-run", args=["--offline"])))
        self.assertIsNone(worker.needs_archive(dict(kind="revet", args=["r"])))


class TestWorker(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.clock = Clock()
        self.ledger = Ledger(Path(self.tmp.name) / "l.sqlite", now=self.clock)

    def tearDown(self):
        self.tmp.cleanup()

    def mk(self, name="pc", dash=None):
        srv = LocalServer(self.ledger, name)
        return Worker(srv, dash or FakeDash(self.clock), now=self.clock, sleep=self.clock.sleep, log=lambda m: None), srv

    def test_no_work(self):
        w, _ = self.mk()
        self.assertIsNone(w.step())

    def test_runs_and_reports_fixed_fields(self):
        self.ledger.add("u1", "revet", ["decam_2019-08-31_348.7_-6.0_c28_mba"], label="revet c28")
        w, srv = self.mk()
        self.assertEqual(w.step(), "done")
        self.assertEqual(w.dash.jobs[0]["cmd"], "revet")
        self.assertTrue(w.dash.jobs[0]["label"].startswith(worker.LABEL_TAG))
        fin = [b for p, b in srv.calls if p == "finish"][0]
        self.assertEqual(set(fin["result"]), {"job", "status", "rc", "seconds", "uploaded"})
        self.assertEqual(self.ledger.summary()["units"], {"done": 1})
        self.assertFalse(any(p == "permit" for p, _ in srv.calls))     # revet fetches no images

    def test_refused_unit_runs_nothing(self):
        self.ledger.add("u1", "decam-run", ["--out", "x"])
        w, _ = self.mk()
        self.assertEqual(w.step(), "queued")          # first try failed, one attempt left
        self.assertEqual(w.dash.jobs, [])
        self.assertIsNone(w.step())                   # not back to the same machine for 6 h (another one may)
        self.assertEqual(w.dash.jobs, [])

    def test_failed_job(self):
        self.ledger.add("u1", "photcal", ["r"])
        w, _ = self.mk(dash=FakeDash(self.clock, final="failed"))
        self.assertEqual(w.step(), "queued")

    def test_dashboard_refusal_is_reported(self):
        import urllib.error

        class Refusing(FakeDash):
            def submit(self, cmd, args, label):
                raise urllib.error.HTTPError("http://x/api/jobs", 400, "Bad Request", {}, None)
        self.ledger.add("u1", "decam-night", ["--night", "2016-03-10"])
        w, srv = self.mk("laptop", dash=Refusing(self.clock))
        self.assertEqual(w.step(), "queued")             # reported, not left claimed for 3 h
        self.assertEqual(self.ledger.summary()["downloads_active"], {})   # its download permit was returned
        self.assertIsNone(w.step())                      # another machine gets it first
        w2, _ = self.mk("pc")
        self.assertEqual(w2.step(), "done")

    def test_download_waits_for_permit_and_releases(self):
        self.ledger.add("u1", "decam-run", ["--night", "2019-08-31"])
        other = self.ledger.permit("otherpc", "noirlab")[0]          # another PC is downloading
        self.assertIsNotNone(other)
        w, srv = self.mk()
        orig = w.server

        def server(path, body=None):                                  # the other PC finishes after one wait
            if path == "permit" and sum(p == "permit" for p, _ in srv.calls) == 1:
                self.ledger.release("otherpc", other)
            return orig(path, body)
        w.server = server
        self.assertEqual(w.step(), "done")
        n = sum(p == "permit" for p, _ in srv.calls)
        self.assertEqual(n, 2)
        self.assertTrue(any(p == "release" for p, _ in srv.calls))
        self.assertEqual(self.ledger.summary()["downloads_active"], {})

    def test_long_job_keeps_claim_and_permit(self):
        self.ledger.add("u1", "decam-run", ["--night", "2019-08-31"])
        polls = int(5 * 3600 / worker.JOB_POLL_S)                        # 5 h, longer than claim and permit
        w, _ = self.mk(dash=FakeDash(self.clock, polls=polls))
        self.assertEqual(w.step(), "done")                              # finish accepted: the claim never expired


Worker = worker.Worker


class TestHttp(unittest.TestCase):
    """Worker <-> real HTTP server on localhost."""
    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            led = Ledger(Path(d) / "l.sqlite")
            led.add("u1", "link", [], label="link all")
            tok = "t" * 40
            srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(led, {tok: "pc"}))
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            try:
                url = f"http://127.0.0.1:{srv.server_address[1]}"
                clock = Clock()
                w = Worker(worker.Server(url, tok), FakeDash(clock), sleep=clock.sleep, log=lambda m: None)
                self.assertEqual(w.step(), "done")
                self.assertEqual(led.summary()["units"], {"done": 1})
                bad = Worker(worker.Server(url, "x" * 40), FakeDash(clock), log=lambda m: None)
                with self.assertRaises(OSError):                       # HTTPError 401 is an OSError
                    bad.step()
            finally:
                srv.shutdown()


if __name__ == "__main__":
    unittest.main()
