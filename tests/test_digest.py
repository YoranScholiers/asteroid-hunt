"""Notifications (user, 2026-12-15): finished jobs go to one quiet daily summary; failures are still pushed."""
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from hunt import autopilot as A


class TestDigest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.p = mock.patch.object(A, "DIGEST", Path(self.tmp.name) / "digest.jsonl")
        self.p.start()
        self.sent = []
        self.n = mock.patch.object(A, "notify", side_effect=lambda cfg, t, m, log=None, priority=3:
                                   self.sent.append((t, m, priority)))
        self.n.start()

    def tearDown(self):
        self.n.stop()
        self.p.stop()
        self.tmp.cleanup()

    def test_done_is_digested_failed_is_pushed(self):
        state = dict(notify_jobs_since=0)
        now = time.time()
        jobs = [dict(id="1", status="done", cmd="cfht-run", label="new data: CFHT M67", started=now - 60, ended=now),
                dict(id="2", status="done", cmd="revet", label="streak-aware vetting test: x", started=now, ended=now),
                dict(id="3", status="failed", cmd="photcal", label="photcal x", started=now, ended=now, rc=1)]
        with mock.patch.object(A, "_job_summary", return_value="400 candidates"), \
                mock.patch.object(A, "request_escalation"):
            A.notify_jobs({}, state, jobs, log=lambda *a: None)
        # plain words from the command, never the raw label (labels can hold run names, 2026-12-22)
        self.assertEqual([t for t, _, _ in self.sent], ["asteroid-hunt: FAILED: Calibrate brightness"])
        # the summary: once a day, after 08:00 local time, one quiet message
        from datetime import datetime
        from zoneinfo import ZoneInfo
        morning = datetime(2026, 12, 16, 7, 30, tzinfo=ZoneInfo("Europe/Paris")).timestamp()
        cfg = dict(timezone="Europe/Paris")
        self.assertFalse(A.send_digest(cfg, state, log=lambda *a: None, now=morning))
        later = morning + 3600
        self.assertTrue(A.send_digest(cfg, state, log=lambda *a: None, now=later))
        t, m, prio = self.sent[-1]
        self.assertEqual(prio, A.QUIET)
        self.assertIn("1 jobs finished", m)
        self.assertIn("1 tests finished", m)
        self.assertIn("new data: CFHT M67", m)
        self.assertNotIn("streak-aware", m)              # tests are counted, not listed
        self.assertFalse(A.send_digest(cfg, state, log=lambda *a: None, now=later + 60))   # once a day


class TestExpectedOutcomes(unittest.TestCase):
    """User, 2026-12-19: expected answers (ADES rc 4, --offline with images not cached) never escalate."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        (root / "jobs").mkdir()
        self.ps = [mock.patch.object(A, "DATA", root), mock.patch.object(A, "ESC", root / "esc"),
                   mock.patch.object(A, "DIGEST", root / "digest.jsonl"),
                   mock.patch.object(A, "notify", side_effect=lambda *a, **k: self.sent.append(a[1]))]
        for p in self.ps:
            p.start()
        self.root, self.sent = root, []

    def tearDown(self):
        for p in self.ps:
            p.stop()
        self.tmp.cleanup()

    def job(self, id, cmd, rc, tail, label="x"):
        (self.root / "jobs" / f"{id}.log").write_text(tail)
        return dict(id=id, cmd=cmd, rc=rc, status="failed", label=label, log=f"jobs/{id}.log",
                    started=time.time(), ended=time.time())

    def queued(self):
        q = self.root / "esc" / "queue"
        return sorted(f.stem for f in q.glob("*.json")) if q.exists() else []

    def test_expected_never_escalate_real_failures_do(self):
        ades = self.job("a", "ades-link", 4, "fewer than two nights with measurable positions: no combined draft\n",
                        "[autopilot] ADES draft")
        off = self.job("o", "decam-run", 1, "76 exposures\n--offline: 3 files are not cached; not downloading\n")
        real = self.job("r", "decam-run", 1, "torch.OutOfMemoryError: CUDA out of memory.\n")
        self.assertIn("too faint", A.expected_outcome(ades))
        self.assertIn("3 files are not cached", A.expected_outcome(off))
        self.assertIsNone(A.expected_outcome(real))
        for j in (ades, off, real):
            A.request_escalation(j, "job failed", log=lambda *a: None)
        self.assertEqual(self.queued(), ["r"])
        # through the notify path: expected ones go to the summary, the real one is pushed
        A.notify_jobs({}, dict(notify_jobs_since=0), [dict(off, id="o2", log="jobs/o.log"), dict(real, id="r2", log="jobs/r.log")],
                      log=lambda *a: None)
        self.assertEqual(len(self.sent), 1)
        self.assertIn("r2", self.queued())
        self.assertNotIn("o2", self.queued())
        self.assertIn("offline, nothing downloaded", (self.root / "digest.jsonl").read_text())


if __name__ == "__main__":
    unittest.main()
