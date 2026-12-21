"""Multi-night search: cleaning options reach every night; the matched-false-alarm depth report."""
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hunt import mnreport as M  # noqa: E402
from hunt import multinight as MN  # noqa: E402


class TestThresholdAndDepth(unittest.TestCase):
    def test_threshold_is_highest_scrambled_pass_or_floor(self):
        self.assertEqual(M.fa_threshold([10.8, 16.5, 12.5]), 16.5)
        self.assertEqual(M.fa_threshold([]), M.LH_FLOOR)
        self.assertEqual(M.fa_threshold([float("nan"), 9.0]), M.LH_FLOOR)
        self.assertIsNone(M.fa_threshold(None))

    def test_m50_recovers_a_known_logistic(self):
        rng = np.random.default_rng(1)
        mags = rng.uniform(23, 27, 4000)
        ok = rng.uniform(size=mags.size) < 1 / (1 + np.exp((mags - 25.3) / 0.25))
        self.assertAlmostEqual(M.m50(mags, ok), 25.3, delta=0.05)

    def test_m50_undefined_cases(self):
        self.assertIsNone(M.m50([24, 25] * 10, [True] * 20))
        self.assertIsNone(M.m50([24, 25] * 10, [False] * 20))
        self.assertIsNone(M.m50([24, 25], [True, False]))


class TestReportOnFiles(unittest.TestCase):
    """A tiny fake runs folder: multi run + scrambled + injection copies, one single night with a scramble."""

    def setUp(self):
        from astropy.table import Table
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

        def run(name, info, cands=None, inj=None):
            d = root / name
            d.mkdir()
            (d / "run.json").write_text(json.dumps(info))
            if cands is not None:
                Table(rows=cands, names=("lh", "status")).write(d / "candidates.ecsv")
            if inj is not None:
                Table(rows=inj, names=("mag", "lh", "passed")).write(d / "injection.ecsv")

        rng = np.random.default_rng(2)

        def fakes(m0, n=400):
            mags = rng.uniform(23, 27, n)
            lh = 10 ** ((m0 + 0.5 - mags) / 2.5) * 20       # ~20 at m0 + 0.5: crosses a threshold near m0
            return [(float(m), float(h), bool(h > 10)) for m, h in zip(mags, lh)]

        run("decam_n1_c28", dict(), cands=[(12.0, "PASS")], inj=None)
        run("decam_n1_c28_scramble_scrambled", dict(), cands=[(11.0, "PASS")])
        run("decam_n1_c28_inj_inj300", dict(), inj=fakes(25.0))
        run("multi_n1+1n_c28", dict(nights=["n1", "n2"], runs=["decam_n1_c28"], filter="VR",
                                    known_expected=["a"], known_recovered=["a"]),
            cands=[(30.0, "PASS"), (13.0, "PASS"), (40.0, "FAIL")])
        run("multi_n1+1n_c28_scr_scrambled", dict(), cands=[(14.0, "PASS"), (50.0, "FAIL")])
        run("multi_n1+1n_c28_inj_inj300", dict(), inj=fakes(25.4))
        self.patch = mock.patch.object(M, "RUNS", root)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def test_field_report(self):
        rows = M.report()
        self.assertEqual([r["field"] for r in rows], ["multi_n1+1n_c28"])     # copies are not fields
        f = rows[0]
        self.assertEqual(f["multi"]["threshold"], 14.0)       # FAILED scrambled leads do not count
        self.assertEqual((f["multi"]["leads_above"], f["multi"]["leads_pass"]), (1, 2))
        self.assertEqual(f["singles"][0]["threshold"], 11.0)
        self.assertEqual(f["known"], dict(expected=1, recovered=1))
        self.assertIsNotNone(f["gain"])
        self.assertGreater(f["gain"], 0)
        self.assertIn("multi_n1+1n_c28", M.text(rows))

    def test_no_scrambled_single_means_no_gain(self):
        (M.RUNS / "decam_n1_c28_scramble_scrambled" / "candidates.ecsv").unlink()
        (M.RUNS / "decam_n1_c28_scramble_scrambled").rename(M.RUNS / "unrelated")
        f = M.report()[0]
        self.assertFalse(f["singles"][0]["scrambled"])
        self.assertEqual(f["singles"][0]["threshold"], M.LH_FLOOR)
        self.assertIsNone(f["gain"])
        self.assertIn("10.0*", M.text([f]))


class TestCleaningReachesEveryNight(unittest.TestCase):
    def test_load_passes_loader_options_and_records_cleaning(self):
        calls = []
        rec = lambda d: dict(method="drop-noisy 0.2", drop_noisy=0.2, dropped=d)

        def part(t0, dropped):
            return types.SimpleNamespace(sci=np.zeros((2, 16, 16)), var=np.ones((2, 16, 16)), psf=[0, 0],
                                         sigma_psf=np.ones(2), times=np.array([t0, t0 + .1]), wcs=None,
                                         names=["a", "b"], maglim=np.ones(2) * 23, pixscale=.263, location=None,
                                         mpc_code="W84", exptime=90., instrument="DECam",
                                         info=dict(cleaning=rec(dropped)))

        parts = iter([part(1.0, 3), part(2.0, 5)])

        def load_sequence(ex, paths, ccd, **kw):
            calls.append(kw)
            return next(parts)

        fake_d = types.SimpleNamespace(missing_files=lambda ex, ccd: 0, fetch=lambda ex, ccd, log: [("p",)],
                                       reference_grid=lambda p: ("hdr", (16, 16)), load_sequence=load_sequence)

        class FakeStack:
            def __init__(self, sci, var, psf, sig, times, *a, **k):
                self.times = times
                self.zt = times - times[0]

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for r, n in (("r1", "n1"), ("r2", "n2")):
            (root / r).mkdir()
            (root / r / "run.json").write_text(json.dumps(dict(ccdnum=28, night=n)))
            (root / r / "exposures.json").write_text("[]")
        with mock.patch.object(MN, "RUNS", root), mock.patch.dict(sys.modules, {"hunt.decam": fake_d}), \
                mock.patch("hunt.stack.Stack", FakeStack), mock.patch("hunt.decam", fake_d, create=True):
            import hunt
            with mock.patch.object(hunt, "decam", fake_d, create=True):
                st, infos, ccd = MN.load(["r1", "r2"], 20, log=lambda *a: None, drop_noisy=0.2, mask_grow=1)
        self.assertEqual(len(calls), 2)
        for kw in calls:
            self.assertEqual((kw["drop_noisy"], kw["mask_grow"], kw["max_epochs"]), (0.2, 1, 20))
        self.assertEqual(st.info["cleaning"]["dropped"], 8)
        self.assertEqual(st.info["cleaning"]["dropped_per_night"], [3, 5])
        self.assertEqual(st.info["cleaning"]["method"], "drop-noisy 0.2")

    def test_run_uses_the_cli_cleaning_options(self):
        src = (Path(MN.__file__)).read_text()
        self.assertIn("load(runs, a.epochs_per_night, log, **cli._loader_opts(a))", src)

    def test_combined_cleaning_mixed_and_empty(self):
        self.assertIsNone(MN.combined_cleaning([None, None]))
        c = MN.combined_cleaning([dict(method="standard", dropped=0), dict(method="drop-noisy 0.2", dropped=4)])
        self.assertEqual(c["method"], "standard | drop-noisy 0.2")
        self.assertEqual(c["dropped"], 4)


if __name__ == "__main__":
    unittest.main()
