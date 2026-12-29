import unittest

import numpy as np

from hunt import inject as I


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



class TestMovingSmear(unittest.TestCase):
    """2026-12-29: two asteroids of V 21-22 were masked as 'stars' by the smear they leave in the night's median."""

    def night(self, rate_px, n=32, flux=4000.0):
        rng = np.random.default_rng(3)
        cube = rng.normal(0, 10, (n, 160, 160)).astype(np.float32)
        x = 60 + rate_px * np.arange(n) / (n - 1)
        for t in range(n):
            I._add_psf(cube[t], 40.0, 40.0, 30000.0, 1.35)                      # stars
            I._add_psf(cube[t], 120.0, 40.0, 1500.0 * (1 + 0.3 * (t % 2)), 1.35)
            I._add_psf(cube[t], x[t], 110.0, flux, 1.35)                        # the asteroid
        cube[5, 100:104, 30:34] += 5000                                         # one cosmic ray
        return cube, x

    def test_smear_is_not_a_star(self):
        from hunt import decam as D
        cube, x = self.night(20)
        tmpl = np.median(cube, axis=0)
        path = (np.full(len(x), 110), np.round(x).astype(int))
        self.assertGreater(D.template_source_mask(tmpl, 3.2)[path].mean(), 0.6)               # the bug
        log = []
        m = D.template_source_mask(tmpl, 3.2, moving=D.moving_pixels(cube, tmpl, 3.2), log=log.append)
        self.assertLess(m[path].mean(), 0.1)
        self.assertTrue(m[40, 40] and m[40, 120])                                             # stars stay masked
        self.assertIn("smears of moving objects", log[0])

    def test_nothing_moves_nothing_changes(self):
        from hunt import decam as D
        cube, _ = self.night(0)
        tmpl = np.median(cube, axis=0)
        np.testing.assert_array_equal(D.template_source_mask(tmpl, 3.2),
                                      D.template_source_mask(tmpl, 3.2, moving=D.moving_pixels(cube, tmpl, 3.2)))

    def test_fakes_before_cleaning(self):
        cube = np.zeros((10, 200, 200), np.float32)
        mjd = 60000 + np.arange(10) / 240
        tr = I.raw(5, mag_range=(20, 21), vmax_mba=300.0, vmin_frac=0.3)(cube, mjd, np.full(10, 3.2), np.full(10, 60.0), 0.263)
        self.assertEqual(len(tr), 5)
        self.assertAlmostEqual(cube[0].sum(), sum(10 ** (-0.4 * (t["mag"] - 26.0)) for t in tr), delta=2)

    def test_option(self):
        import argparse
        from hunt import cli, decam
        p = argparse.ArgumentParser()
        cli._search_opts(p)
        self.assertTrue(cli._loader_opts(p.parse_args(["--keep-movers"]))["keep_movers"])
        self.assertEqual(decam.cleaning_record(0.2, keep_movers=True)["method"], "drop-noisy 0.2 + keep-movers")
        self.assertNotIn("keep_movers", decam.cleaning_record(0.2))


if __name__ == "__main__":
    unittest.main()
