import unittest

import numpy as np


class TestTrail(unittest.TestCase):
    def test_trail_keeps_flux_and_smears(self):
        from hunt.inject import _add_trail
        a = np.zeros((64, 64), np.float32)
        b = np.zeros((64, 64), np.float32)
        self.assertTrue(_add_trail(a, 32, 32, 1000.0, 1.5, 0.0, 0.0))      # no motion: a point
        self.assertTrue(_add_trail(b, 32, 32, 1000.0, 1.5, 19.0, 0.0))     # 5" at 0.263"/px
        self.assertAlmostEqual(a.sum(), 1000.0, delta=1)
        self.assertAlmostEqual(b.sum(), 1000.0, delta=1)
        self.assertLess(b.max(), a.max() / 4)                              # peak spread over the trail
        xs = np.nonzero(b.sum(0) > 1)[0]
        self.assertGreater(xs.max() - xs.min(), 18)


if __name__ == "__main__":
    unittest.main()
