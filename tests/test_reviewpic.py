"""The Review page's large picture, rebuilt from the stamp sheet (hunt/reviewpic.py)."""
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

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

    def test_checker_reads_its_files_and_the_stacks(self):
        """hunt/leadsort.py: the real way in, with a small checker trained here and saved like the real one."""
        import json
        import pickle
        import torch
        from sklearn.ensemble import HistGradientBoostingClassifier
        from hunt import leadsort as S
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            _sheet(t / "a.png", 32, (0, 1, 0, 0))
            x = S.stacks(t / "a.png")
            self.assertEqual((x.shape, bool(np.isfinite(x).all())), ((7, 25, 25), True))
            self.assertEqual(int(np.argmax(x[2:6, 16, 12])), 1)
            self.assertEqual((x[6, 5, 1], x[6, 5, 9]), (0, 10))              # share of usable images: blanked / all
            num = S.numbers(dict(lh=20.0, lh_half1=6.0, exp_half1=3.0, mag=24.0), {"lh", "lh_half1", "exp_half1", "mag"},
                            dict(maglim_median=25.0))
            self.assertEqual((len(num), num[0], num[-3], num[-1]), (14, 20.0, 2.0, -1.0))
            F = np.random.default_rng(0).normal(size=(80, 14))
            trees = HistGradientBoostingClassifier(max_iter=5).fit(F, F[:, 0] > 0)
            net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(7 * 625, 1))
            torch.nn.init.zeros_(net[1].weight)
            torch.nn.init.zeros_(net[1].bias)                                 # always answers 0.5
            with mock.patch.object(S, "FOLDER", t):
                self.assertEqual(S.likely_junk([("r", 1, t / "a.png", 0, num)]), (set(), "not installed"))
                (t / "models.pkl").write_bytes(pickle.dumps(dict(numbers=trees)))
                torch.save([net, net], t / "image_nets.pt")
                (t / "cuts.json").write_text(json.dumps(dict(cuts=dict(both=[0, 0, 0, 1.1]))))
                want = (trees.predict_proba([num])[0, 1] + 0.5) / 2
                self.assertAlmostEqual(float(S.scores([num], x[None])[0]), want, places=6)
                (t / "b.png").write_bytes(b"broken")
                bad, err = S.likely_junk([("r", 1, t / "a.png", 0, num), ("r", 2, t / "b.png", 0, num)])
                self.assertEqual((bad, err), ({("r", 1)}, None))              # the unreadable one: no opinion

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
