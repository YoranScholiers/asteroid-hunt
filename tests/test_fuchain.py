"""Cached follow-up pieces run back to back (fuqueue.run_chain)."""
import unittest
from unittest import mock

from hunt import fuqueue as Q


class TestChain(unittest.TestCase):
    def _run(self, items, **kw):
        req = {"n": 0}
        seq = list(items)

        def fake_next(log=print):
            if not seq:
                return None
            it = seq.pop(0)
            req["n"] += it.get("requests", 0)
            return it
        with mock.patch.object(Q, "run_next", fake_next):
            return Q.run_chain(log=lambda *a: None, usage=lambda: {"requests": req["n"]}, **kw), seq

    def test_cached_pieces_run_until_empty(self):
        done, left = self._run([{"key": "1"}, {"key": "2"}, {"key": "3"}])
        self.assertEqual([i["key"] for i in done], ["1", "2", "3"])

    def test_download_ends_the_chain(self):
        done, left = self._run([{"key": "1"}, {"key": "2", "requests": 5}, {"key": "3"}])
        self.assertEqual([i["key"] for i in done], ["1", "2"])
        self.assertEqual(len(left), 1)

    def test_stage_finish_ends_the_chain(self):
        done, _ = self._run([{"key": "1", "finished_stage": True}, {"key": "2"}])
        self.assertEqual(len(done), 1)

    def test_pause_and_time_limit(self):
        done, _ = self._run([{"key": "1"}, {"key": "2"}], stop=lambda: True)
        self.assertEqual(len(done), 1)
        done, _ = self._run([{"key": "1"}, {"key": "2"}], minutes=-1)
        self.assertEqual(len(done), 1)


if __name__ == "__main__":
    unittest.main()
