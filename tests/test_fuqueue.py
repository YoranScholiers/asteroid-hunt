import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock


class TestFollowupQueue(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.runs, self.dir = root / "runs", root / "followup"
        (self.runs / "r").mkdir(parents=True)
        (self.runs / "r" / "run.json").write_text(json.dumps({"night": "2019-08-31"}))
        from hunt import fuqueue as Q
        self.Q = Q
        self.p = [mock.patch.object(Q, "DIR", self.dir), mock.patch.object(Q, "QUEUE", self.dir / "queue.json"),
                  mock.patch.object(Q.F, "RUNS", self.runs)]
        for p in self.p:
            p.start()

    def tearDown(self):
        for p in self.p:
            p.stop()
        self.tmp.cleanup()

    def test_fifo_flow_every_group_then_finish(self):
        Q, F = self.Q, self.Q.F
        self.assertTrue(Q.enqueue_run("r", log=lambda *a: None))
        self.assertFalse(Q.enqueue_run("r", log=lambda *a: None))          # not twice
        groups = [("n1", "g", 27, [1, 2], ["lead", "lead"]), ("n1", "g", 35, [3], ["lead"])]
        done = []
        with mock.patch.object(F, "_leads", return_value=[]), mock.patch.object(F, "plan", return_value=groups), \
                mock.patch.object(F, "do_group", side_effect=lambda *a, **k: done.append(a[3])), \
                mock.patch.object(Q, "_finish_stage") as fin:
            Q.run_next(log=lambda *a: None)              # plan -> 2 group items, no cap
            self.assertEqual(len(Q.pending()), 2)
            Q.run_next(log=lambda *a: None)
            fin.assert_not_called()                      # one group still waiting
            Q.run_next(log=lambda *a: None)
            fin.assert_called_once()
        self.assertEqual(done, [27, 35])                 # first in, first out
        self.assertIsNone(Q.run_next(log=lambda *a: None))

    def test_failed_item_retried_then_failed(self):
        Q, F = self.Q, self.Q.F
        Q.enqueue_run("r", log=lambda *a: None)
        with mock.patch.object(F, "_leads", side_effect=RuntimeError("boom")):
            for _ in range(2):
                with self.assertRaises(RuntimeError):
                    Q.run_next(log=lambda *a: None)
        q = json.loads((self.dir / "queue.json").read_text())
        self.assertEqual(q["items"][0]["status"], "failed")

    def test_kick_one_at_a_time_and_paced(self):
        Q = self.Q
        Q.enqueue_run("r", log=lambda *a: None)
        sub, state, cfg = mock.Mock(), {}, dict(enabled=True, followup_gap_min=10, followup_items_per_day=48)
        Q.kick(cfg, state, [], sub, log=lambda *a: None)
        self.assertEqual(sub.call_count, 1)
        Q.kick(cfg, state, [dict(cmd="followup-next", status="running")], sub, log=lambda *a: None)
        Q.kick(cfg, state, [], sub, log=lambda *a: None)             # within the gap
        self.assertEqual(sub.call_count, 1)
        Q.kick(dict(cfg, enabled=False), {}, [], sub, log=lambda *a: None)
        self.assertEqual(sub.call_count, 1)

    def test_kick_force_skips_gap_and_switch_but_not_one_at_a_time(self):
        Q = self.Q
        Q.enqueue_run("r", log=lambda *a: None)
        sub, cfg = mock.Mock(), dict(enabled=False, followup_gap_min=10, followup_items_per_day=48)
        state = {"followup_last_kick": __import__("time").time()}            # gap not over, autopilot off
        self.assertEqual(Q.kick(cfg, state, [], sub, log=lambda *a: None), "autopilot is off")
        self.assertEqual(Q.kick(dict(cfg, enabled=True), state, [], sub, log=lambda *a: None),
                         "waiting for the gap between pieces")
        busy = [dict(cmd="followup-next", status="queued")]
        self.assertIn("already", Q.kick(cfg, state, busy, sub, log=lambda *a: None, force=True))
        self.assertEqual(sub.call_count, 0)
        self.assertEqual(Q.kick(cfg, state, [], sub, log=lambda *a: None, force=True), "queued one piece")
        self.assertEqual(sub.call_count, 1)
        self.assertIn("paused", Q.kick(cfg, {"pause_until": "2999-01-01T00:00:00+00:00"}, [], sub,
                                       log=lambda *a: None, force=True))
        self.assertEqual(sub.call_count, 1)

    def test_retry_failed_item(self):
        Q, F = self.Q, self.Q.F
        Q.enqueue_run("r", log=lambda *a: None)
        with mock.patch.object(F, "_leads", side_effect=RuntimeError("boom")):
            for _ in range(2):
                with self.assertRaises(RuntimeError):
                    Q.run_next(log=lambda *a: None)
        with self.assertRaises(KeyError):
            Q.retry("999999", log=lambda *a: None)
        item = Q.retry("000001", log=lambda *a: None)
        self.assertEqual((item["status"], item["attempts"]), ("queued", 0))
        self.assertIn("boom", item["last_error"])
        with self.assertRaises(ValueError):                               # only failed items
            Q.retry("000001", log=lambda *a: None)
        # the plan failed for good, so the stage got its wrap-up (with a warning); it waits for the retried plan
        self.assertEqual([i["type"] for i in Q.pending()], ["plan", "finish"])

    def test_stage_b_goes_first(self):
        Q = self.Q
        (self.runs / "r2").mkdir()
        (self.runs / "r2" / "run.json").write_text(json.dumps({"night": "2019-09-01"}))
        Q.enqueue_run("r", log=lambda *a: None)
        Q.enqueue_run("r2", log=lambda *a: None)
        with Q._locked() as q:                                   # r's stage A is over: its stage B plan is added last
            q["items"][0]["status"] = "done"
            Q._add(q, type="plan", run="r", stage="B", ids=[19])
        seen = []
        with mock.patch.object(Q, "_do", side_effect=lambda item, log: seen.append(item["key"]) or []), \
                mock.patch.object(Q, "_finish_stage"):
            Q.run_next(log=lambda *a: None)
            Q.run_next(log=lambda *a: None)
        self.assertEqual(seen, ["000003", "000002"])             # B before r2's stage A


if __name__ == "__main__":
    unittest.main()
