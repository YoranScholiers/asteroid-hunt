"""Cloud check: cloudy exposures are left out, clear nights and merely bad seeing / moonlight are not."""
import argparse
import unittest
from unittest import mock

import numpy as np

from hunt import cli, clouds, decam

H, W = 640, 1280
ZP, EXP = 30.0, 90.0


def night(n=30, cloudy=(), stars=200, seed=0, dim=0.0, patch=0.0, star_frac=1.0, sky=1.0):
    """Measurements of n exposures with a fixed galaxy-like pattern; the `cloudy` ones get the given faults."""
    rng = np.random.default_rng(seed)
    field = rng.normal(0, 3.0, (H // 64, W // 64)).repeat(64, 0).repeat(64, 1)
    q, zp = [], []
    for k in range(n):
        img = (field + rng.normal(0, 10.0, (H, W))).astype(np.float32)
        img += np.linspace(0, 20.0 * k / n, W, dtype=np.float32)            # a gradient growing through the night
        bad = k in cloudy
        if bad and patch:
            img += rng.normal(0, patch, (H // 64, W // 64)).repeat(64, 0).repeat(64, 1).astype(np.float32)
        img[100:120, 200:400] = np.nan
        q.append(clouds.measure(img, 1000.0 * (sky if bad else 1.0),
                                stars * (star_frac if bad else 1.0) + rng.integers(-8, 9)))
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

    def test_exposure_times_differ(self):
        q, zp, ex = night()
        zp[0] += 2.5 * np.log10(2)               # twice as long: more counts, not a clearer sky
        ex[0] *= 2
        q[0]["sky"] *= 2
        a = clouds.assess(q, zp, ex)
        self.assertFalse(a["cloudy"].any())
        self.assertLess(abs(a["dim"][0]), 0.1)

    def test_limits(self):
        q, zp, ex = night(cloudy=range(18), dim=0.8)          # thr = 80th percentile: still the clear ones
        a = clouds.assess(q, zp, ex)
        self.assertEqual(a["cloudy"].sum(), 18)
        self.assertEqual(clouds.leave_out(a).sum(), 12)       # 40% of 30
        noisy = np.arange(30) < 6
        d = clouds.leave_out(a, already=noisy)
        self.assertEqual(d.sum(), 12)
        self.assertTrue(d[noisy].all())
        few = {k: (v[:11] if hasattr(v, "__len__") else v) for k, v in a.items()}
        self.assertEqual(clouds.leave_out(few).sum(), 1)      # at least MIN_KEEP stay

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
        n, rng = 20, np.random.default_rng(1)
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
        q, _, _ = night(n=20, cloudy={0, 1}, star_frac=0.1)
        self.assertEqual(self.stack(None)[0], 20)
        self.assertEqual(self.stack(None, drop_noisy=0.2)[0], 16)
        n, log = self.stack(q, drop_noisy=0.2)              # noisiest = 16..19, cloudy = 0, 1
        self.assertEqual(n, 14)
        self.assertIn("drop-noisy 0.2 + cloud-check v", log)
        self.assertIn("left out: e0: stars missing", log)
        self.assertEqual(self.stack(q)[0], 18)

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


if __name__ == "__main__":
    unittest.main()
