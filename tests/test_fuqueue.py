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


if __name__ == "__main__":
    unittest.main()
