import tempfile
import threading
import unittest
from pathlib import Path


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class TestLedger(unittest.TestCase):
    def setUp(self):
        from hunt.ledger import Ledger
        self.clock = Clock()
        self.L = Ledger(Path(tempfile.mkdtemp()) / "l.sqlite", now=self.clock, archives={"noirlab": (1, 60)})

    def test_claim_finish_and_order(self):
        L = self.L
        self.assertTrue(L.add("a", "decam-run", ["--night", "2019-08-31"]))
        self.assertFalse(L.add("a", "decam-run", []))                       # same key: ignored
        L.add("b", "revet", ["x"], priority=5)
        self.assertEqual(L.claim("pc1")["key"], "b")                          # priority first
        u = L.claim("pc2")
        self.assertEqual((u["key"], u["args"]), ("a", ["--night", "2019-08-31"]))
        self.assertIsNone(L.claim("pc3"))                                     # nothing left
        with self.assertRaises(PermissionError):
            L.finish("pc1", "a", True)                                        # not pc1's claim
        self.assertEqual(L.finish("pc2", "a", True, result={"n_pass": 3}), "done")
        self.assertEqual(L.summary()["units"], {"claimed": 1, "done": 1})

    def test_unknown_kind_and_bad_args(self):
        with self.assertRaises(ValueError):
            self.L.add("x", "rm -rf", [])
        with self.assertRaises(ValueError):
            self.L.add("x", "revet", "not a list")

    def test_expired_claims_and_attempts(self):
        from hunt.ledger import CLAIM_S
        L = self.L
        L.add("a", "revet", [])
        L.claim("pc1")
        self.clock.t += CLAIM_S + 1                                           # pc1 died
        self.assertEqual(L.claim("pc2")["key"], "a")                          # second attempt
        L.heartbeat("pc2", renew=["a"])
        self.clock.t += CLAIM_S - 10
        self.assertIsNone(L.claim("pc3"))                                     # renewed: still pc2's
        self.assertEqual(L.finish("pc2", "a", False, error="boom"), "failed")  # 2 attempts used
        self.assertTrue(L.retry("a"))
        self.assertEqual(L.claim("pc1")["key"], "a")
        # the second worker dies too: failed, and reported like any other failure (2026-12-30)
        self.clock.t += CLAIM_S + 1
        self.assertEqual(L.claim("pc3")["key"], "a")
        since = self.clock.t
        self.clock.t += CLAIM_S + 1
        self.assertIsNone(L.claim("pc4"))
        self.assertEqual([f["key"] for f in L.results(since)[1]], ["a"])

    def test_night_done_in_part_goes_on_with_the_rest(self):
        L = self.L
        L.add("n", "decam-night", ["--night", "2019-08-31", "--ccds", "27,28,29"])
        L.claim("pc1")
        self.assertEqual(L.finish("pc1", "n", False, result=dict(rc=1, ccds="28,29,99")), "queued")
        self.assertEqual(L.claim("pc2")["args"], ["--night", "2019-08-31", "--ccds", "28,29"])
        L.finish("pc2", "n", False, result=dict(rc=1, ccds="99"))                 # nonsense: left as it was
        L.retry("n")
        self.assertEqual(L.claim("pc3")["args"][-1], "28,29")

    def test_heartbeat_tells_what_is_still_held(self):
        from hunt.ledger import CLAIM_S
        L = self.L
        L.add("a", "decam-run", [])
        L.claim("laptop")
        p, _ = L.permit("laptop", "noirlab")
        self.assertEqual(L.heartbeat("laptop", renew=["a"], permits=[p]), dict(units=["a"], permits=[p]))
        self.clock.t += CLAIM_S + 1                                           # the laptop sleeps
        L.claim("pc")
        for _ in range(3):
            self.assertEqual(L.heartbeat("laptop", renew=["a", "never"], permits=[p]), dict(units=[], permits=[]))
        self.assertEqual([(h["worker"], h["event"]) for h in L.history("a")],
                         [("laptop", "claimed"), ("laptop", "expired"), ("pc", "claimed"), ("laptop", "lost")])
        self.assertEqual(L.history("never"), [])

    def test_failure_requeues_once(self):
        L = self.L
        L.add("a", "revet", [])
        L.claim("pc1")
        self.assertEqual(L.finish("pc1", "a", False, error="x"), "queued")

    def test_failed_unit_goes_to_another_worker_first(self):
        L = self.L
        L.add("a", "decam-night", [])
        L.claim("laptop")
        L.finish("laptop", "a", False, error="GPU out of memory")
        self.assertIsNone(L.claim("laptop"))                 # not straight back to the machine it failed on
        self.assertEqual(L.claim("pc")["key"], "a")

    def test_worker_that_lost_its_unit_gets_it_back(self):
        L = self.L
        L.add("a", "decam-night", [])
        L.add("b", "decam-night", [], priority=-1)
        self.assertEqual(L.claim("laptop")["key"], "a")
        self.assertEqual(L.claim("laptop")["key"], "a")      # it restarted: same unit again, not a second one
        self.assertEqual(L.claim("pc")["key"], "b")
        self.assertEqual(L.summary()["units"], {"claimed": 2})
        self.assertEqual(L.finish("laptop", "a", True), "done")
        self.assertIsNone(L.claim("laptop", kinds=["revet"]))  # a held unit of another kind is not handed out

    def test_download_budget_is_shared(self):
        L = self.L
        p1, wait = L.permit("pc1", "noirlab")
        self.assertIsNotNone(p1)
        self.assertEqual(L.permit("pc2", "noirlab")[0], None)                 # one at a time over ALL workers
        L.release("pc1", p1)
        p, wait = L.permit("pc2", "noirlab")
        self.assertIsNone(p)
        self.assertGreater(wait, 0)                                            # and the gap between starts
        self.clock.t += 61
        p2, _ = L.permit("pc2", "noirlab")
        self.assertIsNotNone(p2)
        from hunt.ledger import PERMIT_S
        self.clock.t += PERMIT_S + 1                                          # pc2 crashed: permit expires
        self.assertIsNotNone(L.permit("pc1", "noirlab")[0])
        with self.assertRaises(ValueError):
            L.permit("pc1", "somewhere")

    def test_concurrent_claims_never_double(self):
        L = self.L
        for k in range(20):
            L.add(f"u{k}", "revet", [])
        got = []

        def grab(w):
            while True:
                u = L.claim(w)
                if u is None:
                    return
                got.append(u["key"])
                L.finish(w, u["key"], True)          # one unit at a time, like a real worker
        ts = [threading.Thread(target=grab, args=(f"pc{i}",)) for i in range(4)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(sorted(got), sorted(f"u{k}" for k in range(20)))


if __name__ == "__main__":
    unittest.main()
