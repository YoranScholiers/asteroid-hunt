"""Work server as hub: result bundles, uploads by the unit's worker only, admin endpoints, collect into runs/."""
import io
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import zipfile
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

from hunt import bundle

TOK1, TOK2, ADMIN = "a" * 40, "b" * 40, "c" * 40


def make_run(root, name="decam_2019-08-31_348.7_-6.0_c28_mba"):
    d = Path(root) / name
    (d / "cands").mkdir(parents=True)
    (d / "views").mkdir()
    (d / "run.json").write_text(json.dumps({"name": name, "survey": "decam"}))
    (d / "candidates.ecsv").write_text("# %ECSV 1.0\nid\n1\n")
    (d / "cands" / "0001_astrometry.csv").write_text("mjd,ra,dec,x,y\n")
    (d / "cands" / "0001.png").write_bytes(b"\x89PNG")
    (d / "views" / "secret.png").write_bytes(b"\x89PNG")
    (d / "log.txt").write_text("log")
    (d / "image.fits").write_bytes(b"SIMPLE")
    (d / "ARCHIVED").write_text("archived (test)")
    return d


class TestBundle(unittest.TestCase):
    def test_roundtrip_only_results(self):
        with tempfile.TemporaryDirectory() as t:
            d = make_run(Path(t) / "a")
            data = bundle.make(d)
            run, members = bundle.check(data)
            self.assertEqual(run, d.name)
            self.assertEqual(sorted(members), sorted(["cands/0001.png", "cands/0001_astrometry.csv",
                                                      "candidates.ecsv", "run.json", "ARCHIVED"]))
            out = Path(t) / "b"
            out.mkdir()
            self.assertEqual(bundle.extract(data, out, origin={"worker": "pc2"}), d.name)
            self.assertTrue((out / d.name / "cands" / "0001.png").exists())
            self.assertFalse((out / d.name / "views").exists())
            self.assertEqual(json.loads((out / d.name / "ORIGIN.json").read_text())["worker"], "pc2")
            self.assertIsNone(bundle.extract(data, out))                   # already there: left alone

    def test_rejects_bad_members(self):
        for bad in ("../x.json", "/etc/x.json", "views/a.png", "a/b/c.csv", "x.fits", "log.txt"):
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as z:
                z.writestr("RUN", "decam_x")
                z.writestr("run.json", "{}")
                z.writestr(bad, "x")
            with self.assertRaises(bundle.BadBundle, msg=bad):
                bundle.check(buf.getvalue())
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            z.writestr("RUN", "../evil")
            z.writestr("run.json", "{}")
        with self.assertRaises(bundle.BadBundle):
            bundle.check(buf.getvalue())
        with self.assertRaises(bundle.BadBundle):
            bundle.check(b"not a zip")


class TestHub(unittest.TestCase):
    def setUp(self):
        from hunt.ledger import Ledger
        from hunt.server import make_handler
        self.tmp = tempfile.TemporaryDirectory()
        self.L = Ledger(Path(self.tmp.name) / "l.sqlite")
        tokens = {TOK1: "pc1", TOK2: "pc2", ADMIN: {"name": "home", "admin": True}}
        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.L, tokens))
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        self.tmp.cleanup()

    def call(self, path, body=None, token=TOK1, raw=None, ctype="application/json"):
        data = raw if raw is not None else json.dumps(body or {}).encode()
        r = urllib.request.Request(self.url + path, data=data, headers={"X-Token": token, "Content-Type": ctype})
        try:
            with urllib.request.urlopen(r, timeout=10) as f:
                b = f.read()
                return f.status, (b if f.headers["Content-Type"] == "application/zip" else json.loads(b))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_admin_only(self):
        self.assertEqual(self.call("/api/add", {"units": []})[0], 403)
        self.assertEqual(self.call("/api/results", {})[0], 403)
        self.assertEqual(self.call("/api/add", {"units": [{"key": "k", "kind": "revet", "args": ["r"]}]},
                                   token=ADMIN), (200, {"added": 1}))
        self.assertEqual(self.call("/api/add", {"units": [{"key": "k", "kind": "rm", "args": []}]}, token=ADMIN)[0], 400)

    def test_upload_and_collect(self):
        from hunt import collect, worker as W
        from hunt.cli import night_run_names
        units = collect.units_for([dict(night="2019-08-31", ra=348.7, dec=-6.0, proposal="2019B-1014")], [27, 28])
        self.assertEqual(len(units), 1)                                  # one unit per night
        for u in units:
            self.assertIsNone(W.check_unit(u), u)                     # what we feed passes the worker's rules
        names = W.run_names(units[0])
        self.assertIn("decam_2019-08-31_348.7_-6.0_c28_mba", names)
        self.assertEqual(names, night_run_names("2019-08-31", 348.7, -6.0, [27, 28]))   # worker == cli naming
        self.assertEqual(W.run_names(dict(units[0], args=units[0]["args"] + ["--suffix", "_t"]))[0],
                         "decam_2019-08-31_348.7_-6.0_c27_t")
        self.call("/api/add", {"units": units}, token=ADMIN)
        key = self.call("/api/claim", {"kinds": ["decam-night"]})[1]["unit"]["key"]
        with tempfile.TemporaryDirectory() as t:
            d = make_run(t)
            data = bundle.make(d)
        self.assertEqual(self.call(f"/api/upload?key={key}", raw=data, token=TOK2, ctype="application/zip")[0], 403)
        self.assertEqual(self.call("/api/upload?key=nope", raw=data, ctype="application/zip")[0], 403)
        self.assertEqual(self.call(f"/api/upload?key={key}", raw=b"junk", ctype="application/zip")[0], 400)
        code, out = self.call(f"/api/upload?key={key}", raw=data, ctype="application/zip")
        self.assertEqual((code, out["run"]), (200, d.name))
        self.assertEqual(len(list((Path(self.tmp.name) / "results").glob("*.zip"))), 1)
        # the home PC collects it
        cfg = {"workserver": {"url": self.url, "admin_token": ADMIN}}
        with tempfile.TemporaryDirectory() as t:
            runs = Path(t) / "runs"
            runs.mkdir()
            with mock.patch.object(collect, "RUNS", runs), mock.patch.object(collect, "STATE", Path(t) / "st.json"):
                self.assertEqual(collect.collect(cfg, log=lambda *a: None), [d.name])
                self.assertTrue((runs / d.name / "candidates.ecsv").exists())
                self.assertEqual(json.loads((runs / d.name / "ORIGIN.json").read_text())["worker"], "pc1")
                self.assertEqual(collect.collect(cfg, log=lambda *a: None), [])      # nothing new the second time

    def test_worker_uploads_after_search(self):
        from hunt import worker as W
        from hunt.ledger import Ledger  # noqa: F401
        self.call("/api/add", {"units": [{"key": "decam:2019-08-31_348.7_-6.0_c28:mba", "kind": "decam-run",
                                          "args": ["--name", "decam_2019-08-31_348.7_-6.0_c28_mba"]}]}, token=ADMIN)

        class Dash:
            def submit(self, cmd, args, label):
                return "j1"

            def status(self, jid):
                return {"id": jid, "status": "done", "rc": 0}

        with tempfile.TemporaryDirectory() as t:
            make_run(t)
            w = W.Worker(W.Server(self.url, TOK1), Dash(), kinds={"decam-run"}, sleep=lambda s: None,
                         log=lambda *a: None, runs_dir=t)
            self.assertEqual(w.step(), "done")
        res = self.call("/api/results", {}, token=ADMIN)[1]["results"]
        self.assertEqual([r["run"] for r in res], ["decam_2019-08-31_348.7_-6.0_c28_mba"])
        unit = self.L.results()[0][0]
        self.assertEqual(unit["worker"], "pc1")


class TestEnroll(unittest.TestCase):
    def test_one_time_code(self):
        from hunt.ledger import Ledger
        from hunt.server import make_handler
        with tempfile.TemporaryDirectory() as t:
            tp = Path(t) / "tokens.json"
            tokens = {ADMIN: {"name": "home", "admin": True}, TOK1: "pc1"}
            tp.write_text(json.dumps(tokens))
            srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(Ledger(Path(t) / "l.sqlite"), tokens,
                                                                     tokens_path=tp))
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            url = f"http://127.0.0.1:{srv.server_address[1]}"

            def call(path, body, token=""):
                r = urllib.request.Request(url + path, data=json.dumps(body).encode(),
                                           headers={"X-Token": token, "Content-Type": "application/json"})
                try:
                    with urllib.request.urlopen(r, timeout=10) as f:
                        return f.status, json.loads(f.read())
                except urllib.error.HTTPError as e:
                    return e.code, json.loads(e.read())
            try:
                self.assertEqual(call("/api/enroll-code", {"name": "laptop"}, TOK1)[0], 403)     # admins only
                self.assertEqual(call("/api/enroll-code", {"name": "pc1"}, ADMIN)[0], 400)       # name taken
                self.assertEqual(call("/api/enroll-code", {"name": "../x"}, ADMIN)[0], 400)
                code = call("/api/enroll-code", {"name": "laptop"}, ADMIN)[1]["code"]
                self.assertEqual(call("/api/enroll", {"code": "AAAA-BBBB-CCCC"})[0], 403)
                code2, out = call("/api/enroll", {"code": code.lower()})
                self.assertEqual((code2, out["name"]), (200, "laptop"))
                self.assertEqual(call("/api/enroll", {"code": code})[0], 403)                   # once only
                self.assertEqual(call("/api/summary", {}, out["token"])[0], 200)                 # the token works
                self.assertEqual(json.loads(tp.read_text())[out["token"]], "laptop")              # and is kept
                self.assertEqual(tp.stat().st_mode & 0o777, 0o600)
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
