"""Cloud check: cloudy exposures are left out, clear nights and merely bad seeing / moonlight are not."""
import argparse
import unittest
from unittest import mock

import numpy as np

from hunt import cli, clouds, decam

H, W = 640, 1280
ZP, EXP = 30.0, 90.0


def night(n=30, cloudy=(), stars=200, seed=0, dim=0.0, patch=0.0, star_frac=1.0, sky=1.0, noise=1.0):
    """Measurements of n exposures with a fixed galaxy-like pattern; the `cloudy` ones get the given faults."""
    rng = np.random.default_rng(seed)
    field = rng.normal(0, 3.0, (H // 64, W // 64)).repeat(64, 0).repeat(64, 1)
    q, zp = [], []
    for k in range(n):
        img = (field + rng.normal(0, 10.0 * (noise if k in cloudy else 1.0), (H, W))).astype(np.float32)
        img += np.linspace(0, 20.0 * k / n, W, dtype=np.float32)            # a gradient growing through the night
        bad = k in cloudy
        if bad and patch:
            img += rng.normal(0, patch, (H // 64, W // 64)).repeat(64, 0).repeat(64, 1).astype(np.float32)
        img[100:120, 200:400] = np.nan
        q.append(clouds.measure(img, 1000.0 * (sky if bad else 1.0),
                                stars * (star_frac if bad else 1.0) + rng.integers(-8, 9), 4.0))
        zp.append(ZP - (dim if bad else 0.0) + rng.normal(0, 0.02))
    return q, zp, [EXP] * n


class TestAssess(unittest.TestCase):
    def cloudy(self, **kw):
        a = clouds.assess(*night(**kw))
        return set(np.flatnonzero(a["cloudy"])), a

    def test_clear_night_loses_nothing(self):
        self.assertEqual(self.cloudy()[0], set())

    def test_each_kind_of_cloud(self):
        bad = {4, 5, 6, 20}
        self.assertEqual(self.cloudy(cloudy=bad, dim=0.6)[0], bad)                          # light lost
        self.assertEqual(self.cloudy(cloudy=bad, star_frac=0.2)[0], bad)                    # most stars lost
        found, a = self.cloudy(cloudy=bad, star_frac=0.6, patch=5.0)                        # two weaker signs
        self.assertEqual(found, bad)
        self.assertIn("stars missing, patchy sky", a["why"][4])

    def test_one_weak_sign_is_not_a_cloud(self):
        self.assertEqual(self.cloudy(cloudy={3, 9}, star_frac=0.6)[0], set())               # bad seeing
        self.assertEqual(self.cloudy(cloudy={3, 9}, sky=2.5)[0], set())                     # moonlight
        self.assertEqual(self.cloudy(cloudy={3, 9}, sky=2.5, star_frac=0.6)[0], set())      # twilight: fewer stars too
        self.assertEqual(self.cloudy(cloudy={3, 9}, dim=0.22, star_frac=0.6)[0], {3, 9})

    def test_mostly_cloudy_night(self):
        """The clear exposures are the reference, also when they are the minority (2019-07-08: 40 of 121)."""
        bad = set(range(20))
        found, a = self.cloudy(cloudy=bad, dim=1.5, patch=15.0, noise=4.0)
        self.assertEqual(found, bad)
        self.assertLess(np.nanmax(a["patchy"][20:]), 2.0)
        self.assertGreater(np.nanmin(a["patchy"][:20]), 2.0)

    def test_exposure_times_differ(self):
        q, zp, ex = night()
        zp[0] += 2.5 * np.log10(2)               # twice as long: more counts, not a clearer sky
        ex[0] *= 2
        q[0]["sky"] *= 2
        a = clouds.assess(q, zp, ex)
        self.assertFalse(a["cloudy"].any())
        self.assertLess(abs(a["dim"][0]), 0.1)

    def test_limits(self):
        def a(noise, cloudy):
            return dict(signal=1 / np.array(noise, float) ** 2, cloudy=np.array(cloudy, bool))
        thick = a([10.0] * 20 + [1.0] * 30, [1] * 20 + [0] * 30)       # hardly any signal in them: all go
        self.assertEqual(set(np.flatnonzero(clouds.leave_out(thick))), set(range(20)))
        thin = a([1.2] * 15 + [1.0] * 35, [1] * 25 + [0] * 25)         # each holds ~1.5% of the signal
        self.assertEqual(clouds.leave_out(thin).sum(), 3)
        mixed = a([1.2, 9.0, 1.2, 5.0] + [1.0] * 26, [1] * 12 + [0] * 18)           # the noisiest go first
        self.assertEqual(set(np.flatnonzero(clouds.leave_out(mixed)))  & {1, 3}, {1, 3})
        many = a([50.0] * 80 + [1.0] * 20, [1] * 80 + [0] * 20)
        self.assertEqual(clouds.leave_out(many).sum(), 60)             # MAX_DROP
        few = a([50.0] * 20 + [1.0] * 12, [1] * 20 + [0] * 12)
        self.assertEqual(clouds.leave_out(few).sum(), 12)              # MIN_KEEP stay
        light = a([10.0] * 5 + [1.0] * 35, [1] * 5 + [0] * 35)         # MIN_CLOUDY: a few clouds change nothing
        self.assertEqual(clouds.leave_out(light).sum(), 0)
        noisy = np.arange(100) < 20
        d = clouds.leave_out(many, already=noisy)
        self.assertEqual((d.sum(), d[noisy].all()), (60, True))

    def test_seeing_counts_in_the_signal(self):
        q, zp, ex = night(n=30)
        q[3]["fwhm"] *= 2
        a = clouds.assess(q, zp, ex)
        self.assertAlmostEqual(a["signal"][3] / np.median(a["signal"]), 0.25, delta=0.03)

    def test_no_information(self):
        q, _, ex = night(n=12)
        for x in q:
            x["sky"], x["blocks"] = 0.0, x["blocks"] * np.nan
        a = clouds.assess(q, [np.nan] * 12, ex)
        self.assertFalse(a["cloudy"].any())

    def test_scaled(self):
        q = night(n=1)[0][0]
        s = clouds.scaled(q, 2.0)
        self.assertEqual((s["sky"], s["stars"]), (2 * q["sky"], q["stars"]))
        np.testing.assert_allclose(s["blocks"], 2 * q["blocks"])


class TestStack(unittest.TestCase):
    """The option in the loader: right exposures out, recorded, and nothing changes without it."""

    def stack(self, quality, **kw):
        n, rng = 40, np.random.default_rng(1)
        res = [(rng.normal(0, 1 + 0.01 * k, (64, 64)).astype(np.float32), 58000 + k / 500, 4.0, EXP, ZP) for k in range(n)]
        seen = {}

        def stop(cube, rows=128):          # everything up to the template is what this test is about
            seen["n"] = len(cube)
            raise StopIteration
        log = []
        with mock.patch.object(decam, "_nanmedian_rows", stop), self.assertRaises(StopIteration):
            decam.stack_from_res([f"e{k}" for k in range(n)], res, None, (64, 64), log.append, quality=quality, **kw)
        return seen["n"], "\n".join(log)

    def test_with_and_without(self):
        q, _, _ = night(n=40, cloudy=set(range(14)), star_frac=0.1, noise=5.0)
        self.assertEqual(self.stack(None)[0], 40)
        self.assertEqual(self.stack(None, drop_noisy=0.2)[0], 32)
        n, log = self.stack(q, drop_noisy=0.2)              # noisiest = the last 8, cloudy = the first 14
        self.assertEqual(n, 20)                             # MIN_KEEP: 12 of the 14 go
        self.assertIn("drop-noisy 0.2 + cloud-check v", log)
        self.assertRegex(log, r"  left out: e\d+: stars missing")
        self.assertEqual(self.stack(q)[0], 26)

    def test_empty_images(self):
        """One image without any pixel (noise NaN) must not throw all the others out (2026-12-30)."""
        rng = np.random.default_rng(1)
        res = [(rng.normal(0, 1, (64, 64)).astype(np.float32), 58000 + k / 500, 4.0, EXP, ZP) for k in range(12)]
        res[3] = (res[3][0] * np.nan, *res[3][1:])
        seen = []

        def stop(cube, rows=128):
            seen.append(np.isfinite(cube).any(axis=(1, 2)))
            raise StopIteration
        go = lambda: decam.stack_from_res([f"e{k}" for k in range(12)], res, None, (64, 64), lambda *a: None, drop_noisy=0.2,  # noqa: E731
                                          unit="CCD 5")
        with mock.patch.object(decam, "_nanmedian_rows", stop), self.assertRaises(StopIteration):
            go()
        self.assertTrue(seen[0].all() and len(seen[0]) >= 8)
        res = [(r[0] * np.nan, *r[1:]) for r in res]
        with self.assertRaises(decam.EmptyImages):
            go()

    def test_median_in_parts(self):
        cube = np.random.default_rng(2).normal(0, 1, (7, 301, 50)).astype(np.float32)
        cube[:, 100:110] = np.nan
        cube[2, ::3] = np.nan
        np.testing.assert_array_equal(decam._nanmedian_rows(cube), np.nanmedian(cube, axis=0))

    def test_record_and_option(self):
        r = decam.cleaning_record(0.2, dropped=6, cloudy=2)
        self.assertEqual((r["cloud_check"], r["cloudy"], r["dropped"]), (clouds.VERSION, 2, 6))
        self.assertEqual(decam.cleaning_record(0.2, dropped=6, cloudy=0)["method"],
                         f"drop-noisy 0.2 + cloud-check v{clouds.VERSION}")       # recorded on clear nights too
        self.assertNotIn("cloud_check", decam.cleaning_record(0.2, dropped=6))
        p = argparse.ArgumentParser()
        cli._search_opts(p)
        self.assertNotIn("cloud_check", cli._loader_opts(p.parse_args([])))       # off by default
        self.assertTrue(cli._loader_opts(p.parse_args(["--cloud-check"]))["cloud_check"])


class TestCompare(unittest.TestCase):
    def test_same_fakes(self):
        import sys
        import tempfile
        from pathlib import Path
        from astropy.table import Table
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        import cloud_ab
        d = Path(tempfile.mkdtemp())
        for n, mags, ok in (("a", [21.0, 22.0, 23.0, 24.0], [1, 1, 0, 1]), ("b", [21.0, 23.0, 24.0, 25.0], [1, 1, 0, 1])):
            (d / n).mkdir()
            Table(dict(mag=mags, passed=np.array(ok, bool))).write(d / n / "injection.ecsv")
        self.assertEqual(cloud_ab.paired(d / "a", d / "b"), (3, 1, 1))
        self.assertIsNone(cloud_ab.paired(d / "a", d / "c"))


if __name__ == "__main__":
    unittest.main()
