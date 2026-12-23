"""The shared NOIRLab download budget: permits for jobs started on this computer, connection limits, outage pause,
and fetching the right CCD at once."""
import json
import multiprocessing as mp
import os
import tempfile
import threading
import time
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from hunt import autopilot, budget, locks
from hunt import decam as D
from hunt.ledger import OUTAGE_S, PERMIT_S, Ledger
from hunt.server import make_handler

ADMIN, LAPTOP = "a" * 40, "b" * 40


class Hub(unittest.TestCase):
    """A real work server on a free local port, and this computer's config pointing to it."""
    def setUp(self):
        tmp = Path(tempfile.mkdtemp())
        self.skew = 0
        self.L = Ledger(tmp / "l.sqlite", now=lambda: time.time() + self.skew, archives={"noirlab": (1, 0)})
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0),
                                       make_handler(self.L, {ADMIN: {"name": "home", "admin": True}, LAPTOP: "laptop"}))
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.cfg = tmp / "config.json"
        self.config(noirlab_connections=5)
        self.worker_active = False
        env = {k: v for k, v in os.environ.items() if k != "HUNT_WORKER_JOB"}
        for p in (mock.patch.object(locks, "DIR", tmp / "locks"), mock.patch.object(budget, "CONFIG", self.cfg),
                  mock.patch.object(budget, "_worker_active", lambda: self.worker_active),
                  mock.patch.dict(os.environ, env, clear=True),
                  mock.patch.dict(budget._st, dict(mode=None, until=0.0, last_use=0.0, timer=None))):
            p.start()
            self.addCleanup(p.stop)
        self.addCleanup(self.stop_hub)
        self.addCleanup(lambda: budget._st["timer"] and budget._st["timer"].cancel())

    def config(self, url=None, **kw):
        url = url or f"http://127.0.0.1:{self.srv.server_address[1]}"
        self.cfg.write_text(json.dumps(dict(workserver=dict(url=url, admin_token=ADMIN), **kw)))

    def stop_hub(self):
        if self.srv:
            self.srv.shutdown()
            self.srv.server_close()
            self.srv = None

    def active(self):
        return self.L.summary()["downloads_active"].get("noirlab", 0)


class TestPermit(Hub):
    def test_job_on_this_computer_takes_and_returns_the_permit(self):
        with budget.session("x"):
            budget.ensure()
            self.assertEqual((self.active(), budget.limit()), (1, 5))
            budget.ensure()                                     # still the same one
            self.assertIsNone(self.L.permit("laptop", "noirlab")[0])
            budget._give_back()                                 # not while downloading
            self.assertEqual(self.active(), 1)
        self.assertEqual(self.active(), 1)                      # kept a moment for the next request
        budget._give_back()
        self.assertEqual(self.active(), 0)
        self.assertEqual(self.L.summary()["workers"], [])       # a job is not shown as a helper machine

    def test_waits_while_another_computer_downloads(self):
        pid, _ = self.L.permit("laptop", "noirlab")
        naps = []

        def nap(s):
            naps.append(s)
            self.L.release("laptop", pid)
        with budget.session("x"), mock.patch.object(budget.time, "sleep", nap):
            budget.ensure(lambda m: None)
        self.assertEqual((len(naps), budget._st["mode"]), (1, "permit"))

    def test_next_job_takes_over_what_a_killed_job_left(self):
        def job():
            with budget.session("x"):
                budget.ensure()
                os._exit(0)
        p = mp.get_context("fork").Process(target=job)
        p.start()
        p.join()
        self.assertEqual(self.active(), 1)
        with budget.session("y"), mock.patch.object(budget.time, "sleep", side_effect=AssertionError("waited")):
            budget.ensure()
        self.assertEqual(budget._st["mode"], "permit")

    def test_lost_permit_is_asked_for_again(self):
        with budget.session("x"):
            budget.ensure()
            old = budget._read("permit")["id"]
            budget._write("permit", dict(id=old, confirmed=time.time() - budget.CONFIRM_S - 1))
            budget.ensure()                                     # renewed
            self.assertEqual(budget._read("permit")["id"], old)
            self.skew = PERMIT_S + 1                            # it ran out (this computer slept)
            theirs, _ = self.L.permit("laptop", "noirlab")      # and the laptop is downloading now
            self.assertIsNotNone(theirs)
            budget._write("permit", dict(id=old, confirmed=time.time() - budget.CONFIRM_S - 1))
            with mock.patch.object(budget.time, "sleep", lambda s: self.L.release("laptop", theirs)):
                budget.ensure(lambda m: None)
            self.assertNotIn(budget._read("permit")["id"], (old, theirs))

    def test_limits(self):
        self.assertLessEqual(budget.MAX_WITH_PERMIT + budget.ALONE, 8)       # NOIRLab: 8 over all computers
        self.assertLessEqual(budget.MAX_WITH_PERMIT, D.FAIL_STOP)            # one hiccup: at most 5 errors
        self.config(noirlab_connections=50)
        self.assertEqual(budget.wanted(), budget.MAX_WITH_PERMIT)
        self.worker_active = True                       # the agent's permit: no second one, and few connections
        budget.ensure()
        self.assertEqual((self.active(), budget.limit()), (0, budget.ALONE))
        self.config()                                                       # default: 2
        budget._st["mode"] = "permit"
        self.assertEqual(budget.limit(), 2)

    def test_server_away(self):
        self.stop_hub()
        self.config(url="http://127.0.0.1:9", noirlab_connections=5)
        budget.ensure(lambda m: None)
        self.assertEqual(budget.limit(), budget.ALONE)

    def test_worker_job_needs_no_permit_of_its_own(self):
        from hunt.dashboard import _job_env
        self.assertNotIn("HUNT_WORKER_JOB", _job_env(dict(label="[autopilot] x")))
        with mock.patch.dict(os.environ, _job_env(dict(label="[worker] x"))):
            budget.ensure()
            self.assertEqual((self.active(), budget.limit()), (0, 5))


class TestWorkerActive(unittest.TestCase):
    def test_only_download_jobs_of_the_agent(self):
        def active(**kw):
            j = dict(dict(status="running", label="[worker] n", cmd="decam-night", args=[]), **kw)
            with mock.patch.object(autopilot, "_api", lambda p: [j]):
                return budget._worker_active()
        self.assertTrue(active())
        self.assertTrue(active(status="queued"))
        self.assertFalse(active(status="done"))
        self.assertFalse(active(label="[autopilot] n"))
        self.assertFalse(active(args=["--offline"]))
        self.assertFalse(active(cmd="cfht-run"))


class TestOutage(Hub):
    def test_outage_pauses_everything_until_resumed(self):
        self.L.add("n", "decam-night", ["--night", "2021-05-07"])
        self.L.add("off", "decam-run", ["--offline"])
        budget.report_outage("5 failures")
        with self.assertRaises(D.ArchiveDown):
            budget.ensure()
        self.assertIsNone(self.L.permit("laptop", "noirlab")[0])
        self.assertEqual(self.L.claim("laptop")["key"], "off")               # cached images only: still handed out
        self.L.finish("laptop", "off", True)
        self.assertIsNone(self.L.claim("laptop"))
        later = "2999-01-01T00:00:00+00:00"
        self.assertEqual(budget.pause_until({"pause_until": later}), later)
        self.assertIsNotNone(budget.pause_until({}))
        self.assertTrue(budget.clear_outage())
        self.assertIsNone(budget.pause_until({}))
        budget.ensure()
        self.assertEqual(self.L.claim("laptop")["key"], "n")

    def test_worker_unit_that_met_an_outage(self):
        self.L.add("n", "decam-night", [])
        for day in range(3):                     # never 'failed for good' because of the archive
            self.assertEqual(self.L.claim("laptop")["key"], "n")
            self.assertEqual(self.L.finish("laptop", "n", False, result=dict(rc=3, status="failed")), "queued")
            self.assertIsNone(self.L.claim("other"))                         # nor does the next computer try
            with self.assertRaises(D.ArchiveDown):                           # and jobs here hear it from the server
                budget.ensure()
            self.skew += OUTAGE_S + 1
            budget._file("outage").unlink()
        self.assertEqual(self.L.claim("laptop")["key"], "n")
        self.assertEqual(self.L.finish("laptop", "n", False, result=dict(rc=1)), "queued")    # a real failure counts
        self.assertEqual(self.L.claim("other")["key"], "n")

    def test_only_admin_ends_it(self):
        budget.report_outage("x")
        with mock.patch.object(budget, "_hub", lambda: (budget.json.loads(self.cfg.read_text())["workserver"]["url"],
                                                        LAPTOP)):
            self.assertFalse(budget.clear_outage())
        self.assertIsNotNone(self.L.outage_until("noirlab"))

    def test_giving_up_on_the_archive_starts_it(self):
        state = dict(last=0.0, fails=0, slow=0, gap=D.MIN_INTERVAL_S, requests=0, bytes=0)
        bad, asked = mock.Mock(status_code=503, content=b""), []
        with mock.patch.dict(D._state, state), mock.patch.object(D.time, "sleep"), \
                mock.patch.object(D.requests, "request", side_effect=lambda *a, **k: asked.append(1) or bad):
            for _ in range(2):
                with self.assertRaises(D.ArchiveDown):
                    D._request("GET", "u")
        self.assertEqual(len(asked), 4)                       # the second call never reached the archive
        self.assertIsNotNone(self.L.outage_until("noirlab"))


class TestConnections(Hub):
    def test_never_more_requests_at_once_than_allowed(self):
        now, top, mu = [0], [0], threading.Lock()

        def request(*a, **k):
            with mu:
                now[0] += 1
                top[0] = max(top[0], now[0])
            time.sleep(0.05)
            with mu:
                now[0] -= 1
            return mock.Mock(status_code=200, content=b"x")
        for n in (2, 4):
            self.config(noirlab_connections=n)
            top[0] = 0
            with mock.patch.object(D, "MIN_INTERVAL_S", 0), mock.patch.dict(D._state, dict(gap=0, fails=0, slow=0)), \
                    mock.patch.object(D.requests, "request", request):
                ts = [threading.Thread(target=D._request, args=("GET", "u")) for _ in range(16)]
                [t.start() for t in ts]
                [t.join() for t in ts]
            self.assertEqual(top[0], n)


class TestRightCcd(unittest.TestCase):
    """Files that leave out dead CCDs: the extension is learned from the small mask, once per night."""
    def fetch(self, night, dead, ccds, n=4):
        tmp = Path(tempfile.mkdtemp())
        layout = [0] + [c for c in range(1, 63) if c not in dead]
        got = []

        def download(url, dest):
            if dest.exists():
                return
            idx = int(url.rsplit(",", 1)[1])
            got.append((url.split("/")[-2][:3], idx))
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(str(layout[idx]))
        ex = [dict(image=f"img{i}", mask=f"msk{i}", name=f"c4d_{i}_ooi_r_v1.fits.fz", date=night) for i in range(n)]
        with mock.patch.object(D, "CACHE", tmp), mock.patch.object(D, "_download", download), \
                mock.patch.object(D, "_file_ccdnum", lambda p: int(p.read_text())), mock.patch.object(D, "_shifts", {}):
            res = [D._fetch_one(e, c, lambda m: None) for e in ex for c in ccds]
            for r, c in zip(res, [c for _ in ex for c in ccds]):
                if r:
                    self.assertEqual([p.read_text() for p in r], [str(c)] * 2)
        return res, got

    def test_all_ccds_present(self):
        res, got = self.fetch("2019-08-31", [], [28, 35])
        self.assertTrue(all(res))
        self.assertEqual(len(got), 16)

    def test_dead_ccd_costs_one_small_file_per_night(self):
        res, got = self.fetch("2015-06-01", [2, 61], [27, 28, 35, 47])
        self.assertTrue(all(res))
        self.assertEqual(sum(k == "img" for k, _ in got), 16)            # no image twice
        self.assertEqual(sum(k == "msk" for k, _ in got), 17)            # one wrong guess, 0.2 MB

    def test_asking_for_a_dead_ccd_never_fetches_an_image(self):
        res, got = self.fetch("2015-06-01", [2], [2])
        self.assertFalse(any(res))
        self.assertFalse([k for k, _ in got if k == "img"])


if __name__ == "__main__":
    unittest.main()
