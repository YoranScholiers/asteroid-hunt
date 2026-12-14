import json
import tempfile
import time
import unittest
from pathlib import Path

# A log with everything that must never reach the public page: candidate positions, field coordinates, run names,
# paths, a host name, a token-like string and a table row of a follow-up result.
SECRET_LOG = """$ python -m hunt decam-recover decam_2019-09-01_348.7_-6.0_c28_mba --ids 20
== recovery for decam_2019-09-01_348.7_-6.0_c28_mba: 1 candidates, CCD 16, looking at 2019-08-31 g
DECam fetch: 20 exposures, 20 files to download (cached: 0); 2 connections, >= 1 s apart
  10/20 exposures ready (12 s, {'requests': 10, 'megabytes': 52.1})
   archive strained (34 s for 5.2 MB): now 1 connection, >= 10 s between requests
 20   PASS       2019-08-31      g    20  -0.992       45.2    24.05 inconclusive 4.11  348.855274 -5.602381 58727.29
report: 3 candidates (1 known, 2 unknown passing cuts) -> /data/runs/decam_2019-09-01_348.7_-6.0_c28_mba
GPU busy (search on secret-host.lan); waiting for it to finish ...
ntfy_token=tk_supersecret123
"""
FORBIDDEN = ["348.", "-5.60", "-6.0", "decam_", "/data", "runs/", "secret", "tk_", "58727", "PASS",
             "c28", "--ids", "mba", "MY LABEL"]


class TestStatus(unittest.TestCase):
    def setUp(self):
        from hunt import status, export
        self.S, self.E = status, export
        self.tmp = Path(tempfile.mkdtemp())
        (self.tmp / "jobs").mkdir()
        (self.tmp / "followup").mkdir()
        (self.tmp / "site").mkdir()
        (self.tmp / "site" / export.MARKER).write_text("x")
        (self.tmp / ".gpu.lock").write_text(json.dumps(dict(what="search secret", host="secret-host.lan")))
        self.now = 1797278000.0
        (self.tmp / "jobs" / "a.log").write_text(SECRET_LOG)
        (self.tmp / "followup" / "queue.json").write_text(json.dumps(dict(
            items=[dict(key="1", status="done", run="decam_x_348.7"), dict(key="2", status="queued", run="decam_y"),
                   dict(key="3", status="failed", run="decam_z", error="/data/runs/secret 348.7")],
            runs={"decam_y_348.7": dict(state="A")})))
        self.jobs = [
            dict(id="a", cmd="decam-recover", args=["decam_2019-09-01_348.7_-6.0_c28_mba", "--ids", "20"],
                 label="[autopilot] MY LABEL decam_2019 348.7", status="running", kind="download",
                 created=self.now - 900, started=self.now - 600, log="jobs/a.log"),
            dict(id="b", cmd="decam-run", args=["--night", "2019-09-01", "--ra", "348.7", "--dec", "-6.0"],
                 label="MY LABEL", status="queued", kind="download", created=self.now - 100, log="jobs/b.log"),
            dict(id="c", cmd="evil-cmd", args=["/data/secret"], label="MY LABEL", status="failed", kind="weird",
                 created=self.now - 4000, started=self.now - 3900, ended=self.now - 3000, log="../../etc/passwd"),
            dict(id="d", cmd="mpc-check", args=["decam_x"], label="MY LABEL", status="done", kind="network",
                 created=self.now - 9e5, started=self.now - 9e5, ended=self.now - 9e5 + 60, log="jobs/d.log"),
        ]
        self.cfg = dict(enabled=True, nights_per_day=3, ntfy_url="https://secret-host.lan/x",
                        ntfy_token="tk_supersecret123", followup_items_per_day=48, followup_gap_min=10)
        self.state = dict(last_tick=self.now - 1200, followup_last_kick=self.now - 300,
                          followup_items={time.strftime("%Y-%m-%d", time.gmtime()): 4},
                          pause_until="2099-01-01T00:00:00+00:00", jobs_seen=["decam_secret"])

    def test_nothing_private_leaks(self):
        s = self.S.write(self.jobs, self.cfg, self.state, data=self.tmp, now=self.now)
        for name in ("status.json", "status.html"):
            text = (self.tmp / "site" / name).read_text()
            for bad in FORBIDDEN:
                self.assertNotIn(bad, text, f"{bad!r} leaked into {name}")
        self.assertTrue(s["ok"] is False)              # paused -> not ok

    def test_fields(self):
        s = self.S.snapshot(self.jobs, self.cfg, self.state, data=self.tmp, now=self.now)
        r = s["running"][0]
        self.assertEqual(r["what"], "Look for candidates on other nights")
        self.assertEqual(r["step"], "waiting for the graphics card")     # the last matching line decides
        self.assertEqual(r["minutes"], 10)
        self.assertTrue(r["automatic"])
        self.assertEqual(s["queued"]["count"], 1)
        self.assertEqual(s["queued"]["next"][0]["night"], "2019-09-01")   # a date, not coordinates
        self.assertEqual([j["what"] for j in s["recent"]], ["Other task"])  # 'd' is older than 48 h
        self.assertIsNone(s["recent"][0]["kind"])
        self.assertEqual(s["followup"], dict(waiting=1, running=0, done=1, failed=1, searches_in_progress=1,
                                             pieces_today=4, pieces_per_day=48, minutes_between_pieces=10,
                                             last_piece_queued=self.S._iso(self.now - 300)))
        self.assertTrue(s["autopilot"]["paused"])
        self.assertTrue(s["gpu_busy"])
        self.assertEqual(s["last_24h"], dict(done=0, failed=1))

    def test_read_log_progress(self):
        lines = SECRET_LOG.splitlines()[:5]
        r = self.S.read_log(lines)
        self.assertEqual(r["step"], "downloading images")
        self.assertEqual(r["progress"], dict(done=10, total=20, unit="images"))
        self.assertTrue(r["archive_slow"])
        r = self.S.read_log(lines + ["   archive responsive again: back to normal pacing",
                                     "  20/20 exposures ready (0 s, {})", "noise renormalisation (native): x",
                                     "=== unit 2/5: 2019-08-31_348.7"])
        self.assertEqual((r["step"], r["progress"], r["archive_slow"]), ("stacking images", None, False))
        self.assertEqual(r["unit"], dict(done=2, total=5))

    def test_no_site_no_write(self):
        (self.tmp / "site" / self.E.MARKER).unlink()
        self.assertIsNone(self.S.write(self.jobs, self.cfg, self.state, data=self.tmp, now=self.now))
        self.assertFalse((self.tmp / "site" / "status.json").exists())

    def test_every_dashboard_command_has_words(self):
        from hunt import dashboard as D
        self.assertEqual(sorted(D.ALLOWED_CMDS - set(self.S.WHAT)), [])


if __name__ == "__main__":
    unittest.main()
