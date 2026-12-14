import unittest

import numpy as np


class TestPhotcal(unittest.TestCase):
    def test_offset_recovers_injected_zero_point(self):
        """Stars at known PS1 magnitudes, image made 1.3 mag too bright: dm must come out +1.3."""
        from astropy.table import Table
        from astropy.wcs import WCS
        from hunt import photcal as P
        from hunt.stack import ZP_COMMON
        rng = np.random.default_rng(3)
        H, W, fwhm = 600, 600, 4.0
        w = WCS(naxis=2)
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        w.wcs.crval = [10.0, 0.0]
        w.wcs.crpix = [W / 2, H / 2]
        w.wcs.cdelt = [-0.263 / 3600, 0.263 / 3600]
        n = 40
        x, y = rng.uniform(40, W - 40, n), rng.uniform(40, H - 40, n)
        sky = w.pixel_to_world(x, y)
        mag = rng.uniform(17, 20, n)
        true_dm = 1.3
        img = rng.normal(0, 1.0, (H, W)).astype(np.float32)
        yy, xx = np.mgrid[0:H, 0:W]
        s = fwhm / 2.355
        for xi, yi, m in zip(x, y, mag):
            f = 10 ** (-0.4 * (m - true_dm - ZP_COMMON))       # the image reads 1.3 mag too bright
            img += (f / (2 * np.pi * s * s) * np.exp(-((xx - xi) ** 2 + (yy - yi) ** 2) / (2 * s * s))).astype(np.float32)
        cat = Table(dict(RAJ2000=sky.ra.deg, DEJ2000=sky.dec.deg, rmag=mag, rKmag=mag + 0.02,
                         gmag=mag + 0.5, imag=mag - 0.2))
        r = P.offset(img, w, "r", fwhm, cat)
        self.assertIsNotNone(r)
        self.assertAlmostEqual(r["dm"], true_dm, delta=0.03)

    def test_no_band_no_offset(self):
        from hunt import photcal as P
        self.assertIsNone(P.offset(np.zeros((10, 10)), None, "VR", 4.0, None))


class TestColour(unittest.TestCase):
    def test_describe(self):
        from hunt import colour as K
        self.assertIn("redder than the Sun", K.describe({"g-r": (0.78, 0.11)}))
        self.assertIn("rotation", K.describe({"g-r": (0.78, 0.11)}, span_h=4.5))
        self.assertIn("close to the Sun", K.describe({"g-r": (0.42, 0.05)}))
        self.assertIn("too uncertain", K.describe({"g-r": (0.6, 0.3)}))


if __name__ == "__main__":
    unittest.main()
