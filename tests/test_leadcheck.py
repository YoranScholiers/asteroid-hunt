"""Comparison of automatic lead checkers (hunt/leadcheck.py): the answer key must not leak or mislabel anything."""
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from astropy.table import Table

from hunt import leadcheck as L, vet


def _sheet(path, T=30, bright=True, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[-12:13, -12:13]
    st = rng.normal(size=(T, 25, 25)) + (3 if bright else 0) * np.exp(-0.5 * (xx ** 2 + yy ** 2) / 4)
    st[:, :, :3] = np.nan                          # a masked strip on the left
    mean, med = np.nanmean(st, 0) if T else 0, np.nanmedian(st, 0)
    c = dict(id=1, known="SECRET NAME", lh=20.0, mag=24.0, nobs=T, dist=None)
    vet.plot_candidate(path, None, c, st, mean, med)
    return st, mean, med


def _run(root, name, settings=None, notes=None, finished=100.0, archived=False, known=("", "", "Vesta", "Vesta")):
    d = root / name
    (d / "cands").mkdir(parents=True)
    (d / "run.json").write_text(json.dumps(dict(night="2019-07-08", ccdnum=28, maglim_median=24.0, finished=finished,
                                                settings=settings or {})))
    n = len(known)
    cols = {k: [1.0] * n for k in ("mag", "nobs", "rate_arcsec_h", "psf_corr", "trail_px", "frac_pos", "near_mask",
                                   "far_epochs", "far_snr", "far_ratio", "mean_med", "lh_half1", "lh_half2",
                                   "exp_half1", "exp_half2")}
    Table(dict(id=list(range(1, n + 1)), status=["KNOWN" if k else "PASS" for k in known], known=list(known),
               lh=[12.0 + i for i in range(n)], **cols)).write(d / "candidates.ecsv")
    for i in range(n):
        (d / "cands" / f"{i + 1:04d}.png").write_bytes(b"x")
    if notes:
        (d / "notes.json").write_text(json.dumps(notes))
    if archived:
        (d / "ARCHIVED").write_text("x")
    return d


class TestSheet(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as t:
            for T in (5, 30):                      # one row and several rows
                st, mean, med = _sheet(Path(t) / "a.png", T)
                p = L.read_sheet(Path(t) / "a.png")
                for got, im in [(p[0], mean), (p[1], med), (p[2], st[0]), (p[T + 1], st[-1])]:
                    want = np.clip(im / np.nanpercentile(np.abs(im), 99), -1, 1.5)
                    self.assertTrue(np.isnan(got[:, :3]).all())
                    self.assertLess(np.nanmax(np.abs(got[:, 3:] - want[:, 3:])), 0.02)
                self.assertTrue(np.isnan(p[T + 2:]).all())

    def test_stacks_show_the_dot(self):
        with tempfile.TemporaryDirectory() as t:
            _sheet(Path(t) / "a.png", 40)
            x = L.stacks(L.read_sheet(Path(t) / "a.png"))
            self.assertEqual(x.shape, (7, 25, 25))
            self.assertTrue(np.isfinite(x).all())
            self.assertGreater(x[2:6, 12, 12].min(), 3)
            self.assertEqual(x[6, 12, 0], 0)
            self.assertTrue(L.picture(x).startswith(b"\x89PNG"))


    def test_bright_object_is_not_left_empty(self):
        p = np.full((6, 25, 25), 0.0)              # noise far below one grey step
        p[:, 10:15, 10:15] = 1.0
        x = L.stacks(p)
        self.assertGreater(x[:6, 12, 12].min(), 5)


class TestAnswerKey(unittest.TestCase):
    def rows(self, *a, **k):
        with tempfile.TemporaryDirectory() as t:
            return {r["id"]: r for r in L.rows_of_run(_run(Path(t), "r1", *a, **k))}

    def test_marks_and_one_row_per_asteroid(self):
        r = self.rows(notes={"1": dict(label="artefact", time=200.0), "2": dict(label="keep", time=50.0)})
        self.assertEqual({i: q["src"] for i, q in r.items()}, {1: "junk", 2: "keep", 4: "known"})
        self.assertFalse(r[1]["stale"])
        self.assertTrue(r[2]["stale"])             # marked before the last search: the number may mean another lead

    def test_known_must_be_as_strong_as_a_lead(self):
        weak = self.rows(dict(lh_min=15.5))        # both Vesta tracks are weaker than any lead of this search
        self.assertNotIn("known", {q["src"] for q in weak.values()})

    def test_test_runs(self):
        self.assertEqual({q["src"] for q in self.rows(dict(scramble=True), archived=True).values()}, {"scramble"})
        self.assertEqual(self.rows(archived=True), {})

    def test_fakes_need_one_clear_match(self):
        c = Table(dict(id=[1, 2, 3], lh=[12.0, 15.0, 15.0]))
        inj = Table(dict(mag=[23.0, 24.0, 25.0], found=[True, True, True], passed=[True, True, False], lh=[12.0, 15.0, 12.0]))
        self.assertEqual(L.match_fakes(inj, c), {1: 23.0})


class TestCompare(unittest.TestCase):
    def test_neighbouring_nights_stay_together(self):
        rows = [dict(night=n, src="known") for n in ("2019-07-06", "2019-07-08", "2019-08-31", "2019-09-01", "2022-08-23")]
        f = L.folds(rows)
        self.assertEqual(f[0], f[1])
        self.assertEqual(f[2], f[3])
        self.assertEqual(len({f[0], f[2], f[4]}), 3)

    def test_judge(self):
        rng = np.random.default_rng(0)
        src = np.array((["known"] * 200 + ["junk"] * 200) * 2)
        score = np.where(src == "known", 0.9, 0.1) + rng.normal(0, 0.05, 800)
        r = L.judge(score, src, np.full(800, 12.0), np.repeat([0, 1], 400))
        self.assertGreater(r["auc"], 0.99)
        self.assertEqual(r["junk"], (400, 400))
        self.assertLess(r["known"][0], 15)
        self.assertAlmostEqual(L.auc(np.ones(5), np.ones(5)), 0.5)

    def test_no_opinion_where_real_examples_are_rare(self):
        src = np.array(["known"] * 20 + ["junk"] * 20)
        r = L.judge(np.where(src == "known", 0.9, 0.1), src, np.full(40, 11.0), np.arange(40) % 2)
        self.assertEqual(r["junk"], (0, 20))
        self.assertEqual(r["steps"][0]["false"], (0, 20))

    def test_extra_rows_only_help_to_set_the_cut(self):
        src = np.array(["known"] * 200 + ["junk"] * 20)
        score, lh, fold = np.where(src == "known", 0.9, 0.1), np.full(220, 11.0), np.arange(220) % 2
        count = np.arange(220) >= 190                          # 10 known and all junk reported, 190 known only for the cut
        r = L.judge(score, src, lh, fold, count=count)
        self.assertEqual((r["known"], r["junk"]), ((0, 10), (20, 20)))

    def test_extra_searches_keep_the_folds(self):
        rows = [dict(night=n, src="known") for n in ("2019-07-06", "2019-07-08", "2019-08-31", "2022-08-23")]
        more = rows + [dict(night="2022-08-23", src="fake", extra=True)] * 50
        self.assertEqual(L.folds(rows).tolist(), L.folds(more)[:4].tolist())

    def test_llm_answers(self):
        self.assertEqual(L.parse_answer('ok {"real": 80, "why": "dot"}'), dict(real=0.8, why="dot"))
        self.assertEqual(L.parse_answer("no idea"), {})
        self.assertEqual(L.parse_answer('{"real": 900}'), {})
        with self.assertRaises(ValueError):
            L.ask("http://example.com", "m", [])

    def test_learns_and_scores_unseen_nights(self):
        rng = np.random.default_rng(0)
        rows, X = [], []
        yy, xx = np.mgrid[-12:13, -12:13]
        dot = 6 * np.exp(-0.5 * (xx ** 2 + yy ** 2) / 4)
        for i in range(400):
            s = ("fake", "junk")[i % 2]
            X.append(rng.normal(size=(7, 25, 25)) + (dot if s == "fake" else 0))
            rows.append(dict(src=s, night=f"20{10 + i % 5}-01-01", numbers=[12.0 + rng.random()] + [rng.random()] * 13))
        with tempfile.TemporaryDirectory() as t, mock.patch.object(L, "OUT", Path(t)), \
                mock.patch.object(L, "load", return_value=(rows, np.array(X, dtype=np.float32))):
            L.train(types.SimpleNamespace(threads=2, seeds=1))
            s = json.loads((Path(t) / "scores.json").read_text())
        img, real = np.array(s["images"]), np.array([r["src"] == "fake" for r in rows])
        self.assertGreater(L.auc(img[real], img[~real]), 0.97)


if __name__ == "__main__":
    unittest.main()
