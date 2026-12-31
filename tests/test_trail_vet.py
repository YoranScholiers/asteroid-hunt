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


class TestDotCheck(unittest.TestCase):
    """vet.beside_light: the 2019-07-05 stripes along the detector edge passed every other cut."""
    SIG = 1.9

    def setUp(self):
        r = vet.STAMP_R
        self.yy, self.xx = np.mgrid[-r:r + 1, -r:r + 1]
        self.noise = np.random.default_rng(3).normal(0, 0.05, self.xx.shape)
        self.dot = np.exp(-0.5 * (self.xx ** 2 + self.yy ** 2) / self.SIG ** 2) + self.noise
        self.stripe = np.exp(-0.5 * (self.xx / 3.0) ** 2) + self.noise

    def ratio(self, im, d=(0.0, 0.0)):
        return vet.beside_light(im, self.SIG, d)

    def test_dot_and_streak_pass(self):
        self.assertLess(self.ratio(self.dot), 0.25)
        r = vet.STAMP_R
        img = np.zeros(self.xx.shape, np.float32)
        _add_trail(img, r, r, 100.0, self.SIG, 0.0, 5.4)
        self.assertLess(self.ratio(img, (0.0, 5.4)), 0.25)

    def test_no_dot_fails(self):
        half = self.stripe.copy()
        half[:, :8] = np.nan                                    # stripe at the detector edge, like lead #47
        for im in (self.stripe, half, 1 + self.noise, 1 + self.xx / 24 + self.noise):
            self.assertGreater(self.ratio(im), vet.BESIDE_MAX)
        self.assertGreater(self.ratio(self.stripe, (0.0, 5.4)), vet.BESIDE_MAX)

    def test_neighbour_star_and_masks_do_not_reject(self):
        star = self.dot + 5 * np.exp(-0.5 * ((self.xx - 9) ** 2 + self.yy ** 2) / 1.0 ** 2)
        self.assertLess(self.ratio(star), vet.BESIDE_MAX)
        gone = np.where(np.hypot(self.xx, self.yy) > 4, np.nan, self.dot)
        self.assertTrue(np.isnan(self.ratio(gone)))             # can't tell

    def test_cut_only_when_asked(self):
        t = np.arange(6) / 50
        stack = SimpleNamespace(zt=t, times=t, exptime=0.0, sigma_psf=np.full(6, self.SIG), shape=(80, 80),
                                sci=np.ones((6, 80, 80), np.float32))
        for cut in (False, True):
            c = vet.dot_check(stack, {"track": np.full((6, 2), 40.0), "pass": True}, cut=cut)
            self.assertAlmostEqual(c["beside"], 1.0, places=2)
            self.assertEqual((c["dot_ok"], c["pass"]), (False, not cut))
        c = vet.dot_check(stack, {"track": np.full((6, 2), -500.0), "pass": True}, cut=True)
        self.assertTrue(c["pass"])                              # nothing to see: no objection

    def test_second_look(self):
        ok = dict(lh=20., nobs=10, psf_corr=0.9, frac_pos=0.9, mean_med_ratio=1.0, near_mask=0.9, far_epochs=2, far_snr=1., far_ratio=1.,
                  lh_a=14., lh_b=14., exp_a=14., exp_b=14.)

        def look(**k):
            c = vet.second_look(vet.classify(dict(ok, **k), 10.0, 16, far_snr_min=5.0), 32)
            return c["pass"], c["second"]
        self.assertEqual(look(), (True, True))                          # few images and beside a mask, but a clear dot
        self.assertEqual(look(nobs=30, near_mask=0.), (True, False))    # needed no second look
        for k in (dict(lh=11.9), dict(psf_corr=0.69), dict(nobs=9), dict(frac_pos=0.79), dict(mean_med_ratio=4.), dict(lh_a=1.)):
            self.assertEqual(look(**k), (False, False), k)
        c = vet.second_look(vet.classify(dict(ok, nobs=5), 10.0, 4, far_snr_min=5.0), 8)
        self.assertFalse(c["pass"])                                     # never on fewer than 6 images
        for beside, second, want in ((0.1, True, True), (0.3, True, False), (np.nan, True, False), (0.3, False, True)):
            c = vet.second_dot({"pass": True, "second": second, "beside": beside})
            self.assertEqual(c["pass"], want)

    def test_seen_counts_only_images_with_data(self):
        t = np.arange(6) / 50
        sci = np.ones((6, 80, 80), np.float32)
        sci[4:] = np.nan                                        # masked at the end
        stack = SimpleNamespace(zt=t, times=t, exptime=0.0, sigma_psf=np.full(6, self.SIG), shape=(80, 80), sci=sci)
        track = np.column_stack([np.linspace(-5, 20, 6), np.full(6, 40.0)])         # enters after the first image
        seen = lambda tr: vet.metrics(stack, dict(track=tr, flux=1.0))[0]["seen"]           # noqa: E731
        self.assertEqual(seen(track), (1, 3))
        self.assertIsNone(seen(track - 500))

    def test_default(self):
        """On for new single DECam nights; a re-vet of an older run keeps the cuts it was made with."""
        import argparse
        from hunt import cli
        p = argparse.ArgumentParser()
        cli._search_opts(p)
        new = p.parse_args([])
        self.assertTrue(cli.dot_check_on(new, "DECam", "night"))
        self.assertFalse(cli.dot_check_on(new, "DECam", "tno"))             # several nights together: not tested
        self.assertFalse(cli.dot_check_on(new, "MegaCam", "night"))
        self.assertFalse(cli.dot_check_on(p.parse_args(["--no-dot-check"]), "DECam", "night"))
        self.assertTrue(cli.dot_check_on(p.parse_args(["--dot-check"]), "DECam", "tno"))
        self.assertFalse(cli.dot_check_on(argparse.Namespace(), "DECam", "night"))
        self.assertFalse(cli.dot_check_on(argparse.Namespace(dot_check=False), "DECam", "night"))


if __name__ == "__main__":
    unittest.main()
