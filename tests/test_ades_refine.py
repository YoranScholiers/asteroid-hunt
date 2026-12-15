"""Per-visit position search (motion 9 px per exposure, like 2010 KQ72 on CFHT) for CFHT nights of separate visits (ades._refine_offset / measure_nights refine_px)."""
import unittest

import numpy as np

from hunt import ades as AD
from hunt.stack import Stack


def _stack(T=10, H=400, W=400, seed=1):
    rng = np.random.default_rng(seed)
    sci = rng.normal(0, 1, (T, H, W)).astype(np.float32)
    var = np.ones((T, H, W), np.float32)
    times = np.r_[np.arange(5) * 0.002, 0.2 + np.arange(5) * 0.002]
    return Stack(sci=sci, var=var, psf=[None] * T, sigma_psf=np.full(T, 1.5), times=times, wcs=None,
                 names=[str(i) for i in range(T)], maglim=np.zeros(T))


def _add(st, t, x, y, amp):
    yy, xx = np.mgrid[:st.sci.shape[1], :st.sci.shape[2]]
    st.sci[t] += amp * np.exp(-0.5 * ((xx - x) ** 2 + (yy - y) ** 2) / 1.5 ** 2)


class TestRefine(unittest.TestCase):
    def test_finds_object_off_the_line(self):
        st = _stack()
        track = np.column_stack([np.full(10, 200.0), 150 + np.arange(10) * 9.0])
        for t in range(5):                                   # true object 60 px to the right in visit 1
            _add(st, t, 260 + 0.0, track[t, 1] + 10, 4.0)
        r = AD._refine_offset(st, track, np.arange(5), 80, 5.0)
        self.assertIsNotNone(r)
        self.assertEqual((r[0], r[1]), (60, 10))

    def test_static_streak_is_not_taken(self):
        st = _stack(seed=2)
        track = np.column_stack([np.full(10, 200.0), 150 + np.arange(10) * 9.0])
        for t in range(5):                                   # bright static source: a streak in the moving frame
            _add(st, t, 240, 170, 12.0)
        self.assertIsNone(AD._refine_offset(st, track, np.arange(5), 80, 5.0))

    def test_stays_when_on_the_line(self):
        st = _stack(seed=3)
        track = np.column_stack([np.full(10, 200.0), 150 + np.arange(10) * 9.0])
        for t in range(5):
            _add(st, t, track[t, 0], track[t, 1], 4.0)
        self.assertIsNone(AD._refine_offset(st, track, np.arange(5), 80, 5.0))


if __name__ == "__main__":
    unittest.main()
