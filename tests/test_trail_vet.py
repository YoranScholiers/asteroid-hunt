"""Streak-aware shape check (vet.trail_corr): a trailed source along the track's motion matches; the same streak
across the motion, gains nothing from it."""
import unittest
from types import SimpleNamespace

import numpy as np

from hunt import vet
from hunt.inject import _add_trail


def _med(dx, dy, sig=1.3):
    r = vet.STAMP_R
    img = np.zeros((2 * r + 1, 2 * r + 1), np.float32)
    _add_trail(img, r, r, 1000.0, sig, dx, dy)
    return img + np.random.default_rng(0).normal(0, 0.2, img.shape).astype(np.float32)


class TestTrail(unittest.TestCase):
    def setUp(self):
        # 12 px per exposure along x: 120 s exposures, 12*720 px/day
        self.stack = SimpleNamespace(zt=np.array([0.0, 0.1]), exptime=120.0)
        self.track = np.array([[0.0, 0.0], [0.1 * 12 * 720, 0.0]])

    def test_length(self):
        self.assertAlmostEqual(vet.trail_length(self.stack, self.track), 12.0, places=6)

    def test_along_motion_matches(self):
        along = vet.trail_corr(_med(12, 0), 1.3, self.track, self.stack)
        across = vet.trail_corr(_med(0, 12), 1.3, self.track, self.stack)
        self.assertGreater(along, 0.9)
        self.assertLess(across, 0.5)


if __name__ == "__main__":
    unittest.main()
