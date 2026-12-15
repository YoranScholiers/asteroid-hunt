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
        self.assertEqual([t for t, _, _ in self.sent], ["asteroid-hunt: FAILED: photcal x"])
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


if __name__ == "__main__":
    unittest.main()
