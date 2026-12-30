"""Notifications (user, 2026-12-15): finished jobs go to one quiet daily summary; failures are still pushed."""
import time
import unittest
from unittest import mock

from helpers import TempCase
from hunt import autopilot as A


class TestDigest(TempCase):
    def setUp(self):
        super().setUp()
        self.sent = []
        self.patch(A, "DIGEST", self.tmp / "digest.jsonl")
        self.patch(A, "notify", side_effect=lambda cfg, t, m, log=None, priority=3: self.sent.append((t, m, priority)))

    def test_done_is_digested_failed_is_pushed(self):
        state = dict(notify_jobs_since=0)
        now = time.time()
        jobs = [dict(id="1", status="done", cmd="cfht-run", label="new data: CFHT M67", started=now - 60, ended=now),
                dict(id="2", status="done", cmd="revet", label="streak-aware vetting test: x", started=now, ended=now),
                dict(id="3", status="failed", cmd="photcal", label="photcal x", started=now, ended=now, rc=1)]
        with mock.patch.object(A, "_job_summary", return_value="400 candidates"):
            A.notify_jobs({}, state, jobs, log=lambda *a: None)
        # plain words from the command, never the raw label (labels can hold run names, 2026-12-22)
        self.assertEqual([t for t, _, _ in self.sent], ["asteroid-hunt: a job failed, reason unknown"])
        self.assertIn("Calibrate brightness", self.sent[0][1])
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

    def test_failed_push_and_damaged_line(self):
        """2026-12-30: a push that failed emptied the summary; half a line stopped the summary and all steps after it."""
        A.DIGEST.write_text('{"kind": "job", "line": "first"}\n{"kind": "jo\n"text"\n{"kind": "job", "line": "last"}\n')
        state, quiet = {}, lambda *a: None
        noon = 1.7672e9                                    # 17:00 UTC
        with mock.patch.object(A, "notify", return_value=False):
            self.assertFalse(A.send_digest({}, state, quiet, now=noon))
        self.assertNotIn("digest_sent", state)
        self.assertTrue(A.send_digest({}, state, quiet, now=noon + 300))
        self.assertIn("first", self.sent[-1][1])
        self.assertIn("last", self.sent[-1][1])
        self.assertEqual(A.DIGEST.read_text(), "")

    def test_interrupted_draft_is_made_again(self):
        """2026-12-30: a restart during ades-link left the object without a draft for good."""
        now, queued, state = time.time(), [], dict(notify_jobs_since=0)
        self.patch(A, "submit", lambda *a: queued.append(a))
        j = dict(id="5", status="interrupted", cmd="ades-link", args=["r#1", "s#2"], label="[autopilot] ADES draft",
                 log="none", ended=now)
        jobs = [j, dict(j, id="1", args=["old#1"], ended=now - 9 * 86400), dict(j, id="2", args=["x#1"], label="by hand"),
                dict(j, id="3", args=["y#1"]), dict(j, id="4", args=["y#1"], status="done")]
        for _ in range(2):
            A.notify_jobs({}, state, jobs, log=lambda *a: None)
        self.assertEqual(queued, [("ades-link", ["r#1", "s#2"], "ADES draft")])
        self.assertEqual(self.sent, [])                                    # no second alert


class TestExpectedOutcomes(TempCase):
    """User, 2026-12-19: expected answers (ADES rc 4, --offline with images not cached) are no failures."""
    def setUp(self):
        super().setUp()
        self.root, self.sent = self.tmp, []
        (self.root / "jobs").mkdir()
        self.patch_all((A, "DATA", self.root), (A, "ESC", self.root / "esc"), (A, "DIGEST", self.root / "digest.jsonl"))
        self.patch(A, "notify", side_effect=lambda *a, **k: self.sent.append(a[1]))

    def job(self, id, cmd, rc, tail, label="x"):
        (self.root / "jobs" / f"{id}.log").write_text(tail)
        return dict(id=id, cmd=cmd, rc=rc, status="failed", label=label, log=f"jobs/{id}.log",
                    started=time.time(), ended=time.time())

    def test_expected_goes_to_the_summary_real_failures_are_handled(self):
        ades = self.job("a", "ades-link", 4, "fewer than two nights with measurable positions: no combined draft\n",
                        "[autopilot] ADES draft")
        off = self.job("o", "decam-run", 1, "76 exposures\n--offline: 3 files are not cached; not downloading\n")
        real = self.job("r", "decam-run", 1, "IndexError: list index out of range\n")
        self.assertIn("too faint", A.expected_outcome(ades))
        self.assertIn("3 files are not cached", A.expected_outcome(off))
        self.assertIsNone(A.expected_outcome(real))
        # through the notify path: expected ones go to the summary, the real one is pushed
        state = dict(notify_jobs_since=0)
        A.notify_jobs({}, state, [dict(off, id="o2", log="jobs/o.log"), dict(real, id="r2", log="jobs/r.log")],
                      log=lambda *a: None)
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(state["failures_seen"], ["r2"])
        self.assertFalse((self.root / "esc").exists())                  # nothing asks Claude by itself
        self.assertIn("offline, nothing downloaded", (self.root / "digest.jsonl").read_text())


if __name__ == "__main__":
    unittest.main()
