import json
import tempfile
import unittest
from pathlib import Path

import numpy as np


def _run(d, rows, known=("A", "B"), maglim=23.0, used=32):
    """A minimal run directory: run.json + candidates.ecsv with the columns compare_runs reads."""
    from astropy.table import Table
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps(dict(known_recovered=list(known), maglim_median=maglim,
                                                exposures_used=used, epochs=used)))
    t = Table(rows=rows, names=("id", "status", "known", "lh", "ra_mid", "dec_mid", "mjd_mid", "ra_rate",
                                "dec_rate", "rate_arcsec_h"),
              dtype=(int, str, str, float, float, float, float, float, float, float))
    t.write(d / "candidates.ecsv", format="ascii.ecsv")
    return d


def _rows(n_known=4, n_pass=20, dt_days=0.0, lh_scale=1.0, drop=0):
    rng = np.random.default_rng(3)
    rows = []
    for i in range(n_known + n_pass):
        st = "KNOWN" if i < n_known else "PASS"
        ra, dec = 308.5 + rng.uniform(0, 0.1), -19.1 + rng.uniform(0, 0.1)
        vra, vdec = rng.uniform(-30, 30), rng.uniform(-10, 10)        # "/h on the sky
        # the same track, described at a mid-time shifted by dt_days
        ra2 = ra + vra / 3600 / np.cos(np.radians(dec)) * dt_days * 24
        dec2 = dec + vdec / 3600 * dt_days * 24
        rows.append((i + 1, st, "k" if st == "KNOWN" else "", 20.0 * (1 + i) * lh_scale, ra2, dec2,
                     58673.3 + dt_days, vra, vdec, float(np.hypot(vra, vdec))))
    return rows[: len(rows) - drop] if drop else rows


class TestVersions(unittest.TestCase):
    def test_lock_diff(self):
        from hunt.updatecheck import diff_versions, n_changes, read_lock
        with tempfile.TemporaryDirectory() as t:
            a, b = Path(t, "a"), Path(t, "b")
            a.write_text("# comment\nastropy==8.0.3\nSep==1.4.1\ngone==1.0\n")
            b.write_text("# comment\nastropy==8.1.0\nsep==1.4.1\nnew_pkg==2.0\n")
            d = diff_versions(read_lock(a), read_lock(b))
        self.assertEqual(d["changed"], [("astropy", "8.0.3", "8.1.0")])
        self.assertEqual(d["added"], [("new-pkg", "2.0")])
        self.assertEqual(d["removed"], [("gone", "1.0")])
        self.assertEqual(n_changes(d), 3)

    def test_repo_lock_is_complete(self):
        """The lock pins the libraries the Dockerfile installs, and not KBMOD (pinned by commit instead)."""
        from hunt.updatecheck import read_lock
        root = Path(__file__).resolve().parents[1]
        lock = root / "requirements-worker.lock"
        if not lock.exists():            # the tests run inside the container, where only tests/ and hunt/ exist
            self.skipTest("repo root not mounted")
        v = read_lock(lock)
        for name in ("astropy", "astroquery", "sep", "jupyterlab", "iau-ades", "torch", "numpy", "pip"):
            self.assertIn(name, v)
        self.assertNotIn("kbmod", v)


class TestCompare(unittest.TestCase):
    def setUp(self):
        self.t = tempfile.TemporaryDirectory()
        self.d = Path(self.t.name)

    def tearDown(self):
        self.t.cleanup()

    def test_identical(self):
        from hunt.updatecheck import compare_runs
        a = _run(self.d / "a", _rows())
        b = _run(self.d / "b", _rows())
        self.assertEqual(compare_runs(a, b)["verdict"], "identical")

    def test_same_within_tolerance_other_mid_time(self):
        """Tiny strength changes and another mid-time still count as the same tracks."""
        from hunt.updatecheck import compare_runs
        a = _run(self.d / "a", _rows())
        b = _run(self.d / "b", _rows(dt_days=0.01, lh_scale=1.01))
        c = compare_runs(a, b)
        self.assertEqual(c["verdict"], "same", c)
        self.assertEqual(c["counts"]["PASS"]["matched"], 20)

    def test_different(self):
        from hunt.updatecheck import compare_runs
        a = _run(self.d / "a", _rows())
        self.assertEqual(compare_runs(a, _run(self.d / "b", _rows(lh_scale=1.2)))["verdict"], "different")
        self.assertEqual(compare_runs(a, _run(self.d / "c", _rows(), known=("A",)))["verdict"], "different")
        self.assertEqual(compare_runs(a, _run(self.d / "e", _rows(drop=5)))["verdict"], "different")
        self.assertEqual(compare_runs(a, _run(self.d / "f", _rows(), maglim=22.8))["verdict"], "different")


class TestVerdict(unittest.TestCase):
    CH = dict(worker=dict(changed=[("astropy", "8.0.3", "8.1.0")], added=[], removed=[]),
              build=dict(changed=[], added=[], removed=[]), pins=[])

    def facts(self, **kw):
        ref = dict(label="x", current="a", candidate="b")
        f = dict(date="2027-01-16", changes=self.CH, references=[ref, ref],
                 tests=dict(current=dict(ok=True), candidate=dict(ok=True)),
                 comparisons=[dict(verdict="identical"), dict(verdict="same")])
        f.update(kw)
        return f

    def test_states(self):
        from hunt.updatecheck import verdict
        self.assertEqual(verdict(self.facts())[0], "ready")
        self.assertEqual(verdict(self.facts(changes={}))[0], "nothing_new")
        self.assertEqual(verdict(self.facts(tests=dict(current=dict(ok=True), candidate=dict(ok=False))))[0], "failed")
        self.assertEqual(verdict(self.facts(comparisons=[dict(verdict="identical"), dict(verdict="different")]))[0],
                         "failed")
        self.assertEqual(verdict(self.facts(comparisons=[dict(verdict="identical")]))[0], "failed")   # one missing
        self.assertEqual(verdict(self.facts(error="build failed"))[0], "failed")

    def test_report_and_notify_policy(self):
        """Only a passed update pushes; everything else goes to the quiet daily summary. Nothing is adopted."""
        from unittest import mock
        from hunt import updatecheck as U, autopilot as A
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            for facts, pushed in ((self.facts(references=[]), False), (self.facts(), True)):
                f = dict(facts)
                if not f.get("references"):
                    f["comparisons"] = []
                (d / "facts.json").write_text(json.dumps(f))
                with mock.patch.object(U, "compare_runs", return_value=dict(verdict="same", summary="same", notes=[])), \
                     mock.patch.object(A, "notify") as notify, mock.patch.object(A, "digest") as digest, \
                     mock.patch.object(A, "config", return_value={}):
                    state = U.report(d, log=lambda *a: None)
                self.assertEqual(notify.called, pushed, state)
                self.assertEqual(digest.called, not pushed, state)
                text = (d / "report.md").read_text()
                self.assertIn("astropy: 8.0.3 -> 8.1.0", text)
                self.assertEqual(json.loads((d / "facts.json").read_text())["state"], state)
            self.assertIn("adopt", text)


if __name__ == "__main__":
    unittest.main()
