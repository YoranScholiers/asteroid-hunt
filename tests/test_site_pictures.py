"""Site picture sheets (display only): blanked and too-shallow single images are left out, faint leads get partial
stacks, old runs fall back to the two stacks, and other-night looks that cannot show anything become a grey box."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np


def _stamps(T=40, n=25, snr1=1.0, seed=1):
    """T noise tiles (sigma 1) with an object of per-image S/N snr1 (PSF sigma 1.5 px) at the centre."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:n, :n] - n // 2
    psf = np.exp(-0.5 * (xx ** 2 + yy ** 2) / 1.5 ** 2)
    psf /= np.sqrt((psf ** 2).sum())          # matched-filter S/N of amplitude 1 = 1 with unit noise
    return rng.normal(0, 1, (T, n, n)).astype(np.float32) + snr1 * psf[None].astype(np.float32)


class TestTiles(unittest.TestCase):
    def setUp(self):
        from hunt import vet
        self.V = vet

    def test_blanked_and_shallow_images_are_left_out(self):
        st = _stamps(T=10)
        st[2, 10:15, 10:15] = np.nan             # a star mask over the object
        st[5, :, :8] = np.nan                    # blanked far from the object: still fine
        maglim = np.full(10, 24.0)
        maglim[7] = 21.0                         # a shallow image: object (mag 23) < 3 sigma there
        masked, exp_snr, good = self.V.tile_quality(maglim, st, 23.0)
        self.assertAlmostEqual(exp_snr[0], 5 * 10 ** 0.4, places=3)
        self.assertFalse(good[2])
        self.assertTrue(good[5])
        self.assertFalse(good[7])
        self.assertEqual(int(good.sum()), 8)

    def test_unknown_depth_shows_no_single_images(self):
        st = _stamps(T=6)
        _, exp_snr, good = self.V.tile_quality(None, st, 23.0)
        self.assertFalse(good.any())
        self.assertTrue(np.isnan(exp_snr).all())

    def test_faint_lead_gets_partial_stacks_that_show_it(self):
        T = 60
        st = _stamps(T=T, snr1=1.2)                  # invisible in one image, S/N ~9 in all 60
        maglim = np.full(T, 25.0)
        mag = 25.0 - 2.5 * np.log10(1.2 / 5)         # exp_snr 1.2 per image
        masked, exp_snr, good = self.V.tile_quality(maglim, st, mag)
        self.assertFalse(good.any())
        parts = self.V.partial_stacks(st, masked, exp_snr)
        self.assertEqual(len(parts), 3)              # 60 * 1.44 / 25 = 3.5 -> 3 parts of S/N ~5
        self.assertEqual(sum(len(g) for g, _ in parts), T)
        idx = np.concatenate([g for g, _ in parts])
        self.assertTrue((np.diff(idx) > 0).all())    # time order, no image twice
        for _, im in parts:                          # the object is the brightest spot near the middle
            c = im[10:15, 10:15].sum() / self.V._noise(im) / 5
            self.assertGreater(c, 2.0)

    def test_every_part_holds_two_images_and_parts_replace_singles(self):
        T = 12
        st = _stamps(T=T, snr1=2.0)
        maglim = np.full(T, 25.0)
        maglim[0] = 25.0 + 2.5 * np.log10(3)         # one deep image (S/N 6) would fill a part on its own
        mag = 25.0 - 2.5 * np.log10(2.0 / 5)
        masked, exp_snr, good = self.V.tile_quality(maglim, st, mag)
        self.assertTrue(good[0])
        parts = self.V.partial_stacks(st, masked, exp_snr)
        self.assertGreaterEqual(len(parts), 2)
        self.assertTrue(all(len(g) >= 2 for g, _ in parts))
        with np.errstate(all="ignore"):
            tiles, info = self.V.site_sheet(dict(mag=mag), st, np.nanmean(st, 0), np.nanmedian(st, 0), maglim)
        self.assertEqual(info["singles_shown"], 0)    # with parts, the lone good image is not shown on its own
        self.assertFalse(any(lbl.startswith("image") for lbl, _ in tiles))

    def test_too_faint_for_even_two_parts(self):
        st = _stamps(T=10)
        masked, exp_snr, _ = self.V.tile_quality(np.full(10, 25.0), st, 27.0)
        self.assertEqual(self.V.partial_stacks(st, masked, exp_snr), [])

    def test_few_deep_images_still_get_parts(self):
        # real case (2019 QY110, DEEP 2022-08-23): 4 of 39 images deep enough on their own, the rest too shallow:
        # the night is not 'clear', so partial stacks are shown instead of 4 weak single images
        T = 40
        st = _stamps(T=T, snr1=2.5)
        exp = np.full(T, 2.5)
        exp[[5, 15, 25, 35]] = 6.0
        maglim = 24.0 + 2.5 * np.log10(exp / 5)
        with np.errstate(all="ignore"):
            mean, med = np.nanmean(st, 0), np.nanmedian(st, 0)
        tiles, info = self.V.site_sheet(dict(id=1, mag=24.0), st, mean, med, maglim)
        self.assertGreaterEqual(len(info["parts"]), 2)
        self.assertEqual(info["singles_shown"], 0)

    def test_sheet_written_with_summary(self):
        T = 30
        st = _stamps(T=T, snr1=6.0)
        st[3, 8:17, 8:17] = np.nan
        with np.errstate(all="ignore"):
            mean, med = np.nanmean(st, 0), np.nanmedian(st, 0)
        tmp = Path(tempfile.mkdtemp())
        info = self.V.plot_site_sheet(tmp / "0007_site.png", dict(id=7, mag=24.0), st, mean, med,
                                      np.full(T, 24.0 + 2.5 * np.log10(6 / 5)))
        self.assertTrue((tmp / "0007_site.png").exists())
        self.assertEqual(json.loads((tmp / "0007_site.json").read_text()), info)
        self.assertEqual(info["images"], T)
        self.assertEqual(info["blanked"], 1)
        self.assertEqual(info["singles_shown"], T - 1)
        self.assertIn("29 of 30", self.V.site_note(info))


class TestExportPictures(unittest.TestCase):
    def test_old_run_falls_back_to_the_two_stacks(self):
        from PIL import Image
        from hunt import export as X
        tmp = Path(tempfile.mkdtemp())
        png = tmp / "0001.png"
        Image.new("L", (1080, 270), 128).save(png)     # 12 columns of 25-px tiles on a 27-px grid, x 3.33
        assert X._site_sheet(png, tmp / "a.png")
        w, h = Image.open(tmp / "a.png").size
        self.assertLess(w, 1080 / 4 * 4)               # only two tiles wide, not the whole sheet
        self.assertGreater(w, h)
        (tmp / "0001_site.png").write_bytes(png.read_bytes())
        assert X._site_sheet(png, tmp / "b.png")
        self.assertEqual((tmp / "b.png").read_bytes(), png.read_bytes())

    def test_usable_look(self):
        from hunt.export import _usable_look
        cols = ["masked_frac", "masked_centre"]
        self.assertFalse(_usable_look(dict(masked_frac=0.1, masked_centre=0.0), cols, "too shallow"))
        self.assertFalse(_usable_look(dict(masked_frac=0.7, masked_centre=0.0), cols, "not seen"))
        self.assertFalse(_usable_look(dict(masked_frac=0.1, masked_centre=0.9), cols, "inconclusive"))
        self.assertTrue(_usable_look(dict(masked_frac=0.7, masked_centre=0.9), cols, "recovered"))
        self.assertTrue(_usable_look(dict(masked_frac=0.1, masked_centre=0.0), cols, "not seen"))
        self.assertTrue(_usable_look(dict(), [], "not seen"))            # old tables: only the verdict
        self.assertTrue(_usable_look(dict(masked_frac=np.nan, masked_centre=np.nan), cols, "unclear"))


if __name__ == "__main__":
    unittest.main()
