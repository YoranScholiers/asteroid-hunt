import multiprocessing as mp
import tempfile
import threading
import time
import unittest
from pathlib import Path

from hunt import locks


def _hold(d, secs, q):
    locks.DIR = Path(d)
    with locks.named("x", "child"):
        q.put("got")
        time.sleep(secs)


class TestNamedLocks(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        locks.DIR = Path(self.d)

    def test_reentrant_across_threads(self):
        out = []
        with locks.named("x"):
            t = threading.Thread(target=lambda: locks.named("x").__enter__() or out.append(1))
            t.start()
            t.join(2)
            self.assertEqual(out, [1])          # same process: no blocking

    def test_blocks_other_process(self):
        q = mp.Queue()
        p = mp.get_context("fork").Process(target=_hold, args=(self.d, 1.5, q))
        p.start()
        self.assertEqual(q.get(timeout=5), "got")
        self.assertEqual(locks.holder("x")["what"], "child")
        t0 = time.time()
        with locks.named("x"):
            waited = time.time() - t0
        p.join()
        self.assertGreater(waited, 0.8)
        self.assertIsNone(locks.holder("x"))


if __name__ == "__main__":
    unittest.main()
