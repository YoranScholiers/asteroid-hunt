"""The Review page's large picture, rebuilt from the stamp sheet (hunt/reviewpic.py)."""
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np

from hunt import reviewpic as P, vet


def _sheet(path, T=30, quarters=(1, 1, 1, 1)):
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[-12:13, -12:13]
    on = np.repeat(quarters, int(np.ceil(T / 4)))[:T, None, None]
    st = rng.normal(size=(T, 25, 25)) + 3 * on * np.exp(-0.5 * (xx ** 2 + (yy - 4) ** 2) / 4)     # 4 px above the centre
    st[:, :, :3] = np.nan                          # a blanked strip on the left
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore")
        mean, med = np.nanmean(st, 0), np.nanmedian(st, 0)
    vet.plot_candidate(path, None, dict(id=1, known="", lh=20.0, mag=24.0, nobs=T, dist=None), st, mean, med)
    return st, mean, med


class TestReviewPicture(unittest.TestCase):
    def test_reads_the_sheet_back(self):
        with tempfile.TemporaryDirectory() as t:
            for T in (5, 32):
                st, mean, med = _sheet(Path(t) / "a.png", T)
                p = P.read_sheet(Path(t) / "a.png")
                for got, im in [(p[0], mean), (p[1], med), (p[2], st[0]), (p[T + 1], st[-1])]:
                    want = np.clip(im / np.nanpercentile(np.abs(im), 99), -1, 1.5)
                    self.assertTrue(np.isnan(got[:, :3]).all())
                    self.assertLess(np.nanmax(np.abs(got[:, 3:] - want[:, 3:])), 0.02)

    def test_quarters_show_when_the_light_was_there(self):
        with tempfile.TemporaryDirectory() as t:
            _sheet(Path(t) / "a.png", 32, (0, 1, 0, 0))
            q = [z[16, 12] for _, z in P.panels(Path(t) / "a.png")[2:]]
            self.assertGreater(q[1], 5)
            self.assertLess(max(q[0], q[2], q[3]), 4)

    def test_same_way_up_as_the_sheet(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as t:
            _sheet(Path(t) / "a.png", 32)
            im = np.asarray(Image.open(io.BytesIO(P.picture(Path(t) / "a.png"))).convert("L"), float)
            big = im[16:im.shape[0], :im.shape[0] - 16]
            yy, xx = np.unravel_index(np.argmax(np.where(big > 250, big, 0)[20:-20, 40:-40]), (big.shape[0] - 40, big.shape[1] - 80))
            self.assertLess(yy + 20, big.shape[0] / 2)             # above the centre in both


if __name__ == "__main__":
    unittest.main()
