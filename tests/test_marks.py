"""Leads marked junk by hand (user, 2026-12-16): hidden from the site and the follow-up, never deleted, still linked
(a junk-marked lead that links up with another night is called out as a possible mistake). The site shows only
leads seen on two or more nights or identified, plus hand-written finds."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from astropy.table import Table

from hunt import autopilot, export as X, followup as F, fuqueue, marks


def _run(root, name, ids, junk=(), keep=()):
    d = root / name
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps(dict(survey="decam", night="2019-07-08", settings={})))
    Table(dict(id=list(ids), status=["PASS"] * len(ids), known=[""] * len(ids), lh=[20.0] * len(ids),
               rate_arcsec_h=[30.0] * len(ids), mpc_dup=[0] * len(ids))).write(d / "candidates.ecsv")
    notes = {str(i): dict(label="artefact", text="streak", time=0) for i in junk}
    notes.update({str(i): dict(label="keep", text="", time=0) for i in keep})
    (d / "notes.json").write_text(json.dumps(notes))
    return d


class TestMarks(unittest.TestCase):
    def test_junk_ids_and_members(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            _run(root, "r1", [1, 2, 3], junk=[2], keep=[3])
            self.assertEqual(marks.junk_ids("r1", root), {2})
            self.assertEqual(marks.junk_ids("missing", root), set())
            self.assertEqual(marks.junk_members(["r1#1", "r1#2", "r2#2"], root), ["r1#2"])
            # nothing is deleted: the candidate is still in the run's table
            self.assertEqual(list(Table.read(root / "r1" / "candidates.ecsv")["id"]), [1, 2, 3])

    def test_damaged_marks_are_never_overwritten(self):
        """2026-12-30: one new mark on a damaged notes.json wiped all earlier marks of that search."""
        from hunt import dashboard as D
        with tempfile.TemporaryDirectory() as t, mock.patch.object(D, "DATA", Path(t)):
            d = _run(Path(t) / "runs", "r1", [1, 2, 3], junk=[2])
            self.assertEqual(set(D.save_note("r1", 3, "keep", "")), {"2", "3"})
            D.save_note("r1", 3, "", "")
            D.save_note("r1", 2, "", "")
            D.save_note("r1", 1, "artefact", "")                      # from an empty list again
            with mock.patch.object(Path, "replace", side_effect=OSError("disk full")), self.assertRaises(OSError):
                D.save_note("r1", 3, "keep", "")
            self.assertEqual(marks.junk_ids("r1", Path(t) / "runs"), {1})      # stopped halfway: the old file stays
            damaged = (d / "notes.json").read_text()[:-5]
            (d / "notes.json").write_text(damaged)
            with self.assertRaises(ValueError):
                D.save_note("r1", 3, "keep", "")
            self.assertEqual((d / "notes.json").read_text(), damaged)

    def test_followup_skips_junk(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            _run(root, "r1", [1, 2], junk=[2])
            with mock.patch.object(F, "RUNS", root):
                self.assertEqual([int(r["id"]) for r, k in F._leads("r1")], [1])
                # a piece planned before the mark leaves the lead out; only junk leads left -> skipped
                done = []
                with mock.patch.object(F, "do_group", lambda run, n, f, c, ids, kinds, *a: done.append(ids)):
                    fuqueue._do(dict(type="group", run="r1", night="n", filter="g", ccd=1, ids=[1, 2],
                                     kinds=["lead", "lead"]), log=lambda m: None)
                    fuqueue._do(dict(type="group", run="r1", night="n", filter="g", ccd=1, ids=[2, 9],
                                     kinds=["lead", "known"]), log=lambda m: None)
                self.assertEqual(done, [[1]])

    def test_link_with_junk_is_called_out(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            _run(root / "runs", "decam_a_c28", [5], junk=[5])
            _run(root / "runs", "decam_b_c28", [6])
            links = [("decam_a_c28#5+decam_b_c28#6", 2, 23.0, 30.0)]
            with mock.patch.object(autopilot, "DATA", root):
                self.assertIn("marked junk", autopilot._links_message(links, True))
                self.assertNotIn("marked junk", autopilot._links_message([("decam_b_c28#6+decam_b_c28#7", 2, 23.0,
                                                                            30.0)], True))


class TestSiteHidesNoise(unittest.TestCase):
    def test_hide_noise(self):
        L = lambda k, i, grp: dict(k=k, id=i, grp=grp)
        leads = [L("a", 1, "new"), L("a", 2, "single"), L("a", 3, "artefact"), L("b", 4, "two"), L("b", 5, "new"),
                 L("b", 6, "single"), L("b", 7, "weak")]
        objs = {f"{l['k']}-{l['id']}": dict(rows=[]) for l in leads}
        objs["a-1"]["rows"] = [dict(href="object.html?k=a&id=2"), dict(href="object.html?k=b&id=4"),
                               dict(href=None, cap=["found"], link=dict(href="object.html?k=b&id=5", text="lead #5")),
                               dict(href=None, cap=["found"], link=dict(href="night.html?d=x#b-7", text="lead #7")),
                               dict(href=None, cap=["found"], link=dict(href="object.html?k=b&id=4", text="lead #4"))]
        objs["a-1"]["also"] = [dict(id=2, href="object.html?k=a&id=2")]
        nd = {"2019-07-08": dict(searches=[dict(k="a", leads=leads[:3], pairs=[dict(id=1), dict(id=2)])])}
        shown, counts = X._hide_noise(leads, objs, nd, junk={"b-5"}, keep={"b-6"})
        self.assertEqual([(l["k"], l["id"]) for l in shown], [("a", 1), ("b", 4), ("b", 6)])
        self.assertEqual(counts, dict(single=1, artefact=1, junk=1, weak=1))
        self.assertEqual(set(objs), {"a-1", "b-4", "b-6"})
        rows = objs["a-1"]["rows"]
        self.assertEqual([r["href"] for r in rows[:2]], [None, "object.html?k=b&id=4"])
        self.assertEqual([(r["link"], r["cap"]) for r in rows[2:4]],           # the words stay, the dead link goes
                         [(None, ["found", "lead #5"]), (None, ["found", "lead #7"])])
        self.assertEqual(rows[4]["link"]["href"], "object.html?k=b&id=4")
        self.assertEqual(objs["a-1"]["also"], [])
        b = nd["2019-07-08"]["searches"][0]
        self.assertEqual(([l["id"] for l in b["leads"]], [p["id"] for p in b["pairs"]], b["hidden"]), ([1], [1], 2))

    def test_only_named_images(self):
        files = {"data/x.json": '{"img": "k_0001_s.png", "full": "fu_full_k_0001_2019-08-31_g.png"}'}
        self.assertEqual(X._used_images(files, {"k_0001_s.png", "k_0002_s.png", "fu_full_k_0001_2019-08-31_g.png"}),
                         {"k_0001_s.png", "fu_full_k_0001_2019-08-31_g.png"})


if __name__ == "__main__":
    unittest.main()


class TestReviewPage(unittest.TestCase):
    def test_eye_review_lists_unlabelled_leads(self):
        from hunt import dashboard as DB
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            d = _run(root, "r1", [1, 2, 3], junk=[2])
            (d / "cands").mkdir()
            for i in (1, 2):
                (d / "cands" / f"{i:04d}.png").write_bytes(b"png")
            with mock.patch.object(DB, "RUNS", root):
                q = DB.eye_review()
            self.assertEqual((q["total"], [x["id"] for x in q["leads"]]), (1, [1]))   # 2 marked, 3 has no picture
            self.assertFalse({"ra_mid", "dec_mid"} & set(q["leads"][0]))

    def test_cant_tell_has_its_own_pile_and_hides_nothing(self):
        from hunt import dashboard as DB
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            d = _run(root, "r1", [1, 2, 3], junk=[3])
            (d / "cands").mkdir()
            for i in (1, 2, 3):
                (d / "cands" / f"{i:04d}.png").write_bytes(b"png")
            with mock.patch.object(DB, "RUNS", root), mock.patch.object(DB, "DATA", root.resolve()), \
                    mock.patch.object(DB, "safe_path", lambda rel: root / rel.removeprefix("runs/")):
                DB.save_note("r1", 2, "unsure", "")
                q, u = DB.eye_review(), DB.eye_review(pile="unsure")
            self.assertEqual((q["total"], q["unsure"], [x["id"] for x in q["leads"]]), (1, 1, [1]))
            self.assertEqual([x["id"] for x in u["leads"]], [2])
            self.assertEqual(marks.junk_ids("r1", root), {3})          # not junk: site and follow-up keep it

    def test_eye_review_leaves_out_test_searches(self):
        from hunt import dashboard as DB
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            for name, settings in (("real", {}), ("fakes", dict(inject=300)), ("shuffled", dict(scramble=True))):
                d = _run(root, name, [1])
                (d / "run.json").write_text(json.dumps(dict(night="2019-07-08", settings=settings)))
                (d / "cands").mkdir()
                (d / "cands" / "0001.png").write_bytes(b"png")
            with mock.patch.object(DB, "RUNS", root):
                q = DB.eye_review()
            self.assertEqual((q["total"], [x["run"] for x in q["leads"]]), (1, ["real"]))

    def test_likely_junk_comes_last_and_nothing_is_left_out(self):
        """Whatever the checker says, or when it can't work at all, every lead stays in the list."""
        import numpy as np
        from hunt import dashboard as DB, leadsort as S
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            d = _run(root, "r1", [1, 2, 3, 4])
            tab = Table.read(d / "candidates.ecsv")
            tab["lh"], tab["psf_corr"] = [40.0, 30.0, 15.0, 11.0], [0.9] * 4
            tab.write(d / "candidates.ecsv", overwrite=True)
            multi = _run(root, "multi", [1])                # several nights together: the checker never learned those
            Table.read(d / "candidates.ecsv")[:1].write(multi / "candidates.ecsv", overwrite=True)
            (multi / "run.json").write_text(json.dumps(dict(survey="decam", night="2019-07-07", multinight=True)))
            for q, ids in ((d, (1, 2, 3, 4)), (multi, (1,))):
                (q / "cands").mkdir()
                for i in ids:
                    (q / "cands" / f"{i:04d}.png").write_bytes(b"png")
            before = {f: f.read_bytes() for f in root.rglob("*") if f.is_file()}
            asked = []

            def score(F, X):
                asked.append([f[0] for f in F])
                return np.array([{40.0: 0.1, 30.0: 0.9, 15.0: 0.3, 11.0: 0.0}[f[0]] for f in F])
            ids = lambda q: [(x["run"], x["id"], x["junk"]) for x in q["leads"]]
            S._seen.clear()
            with mock.patch.object(DB, "RUNS", root), mock.patch.object(S, "scores", score), \
                    mock.patch.object(S, "stacks", lambda png: np.zeros((7, 25, 25))), \
                    mock.patch.object(S, "_load", lambda: (None, None, [None, 0.1, 0.4, 0.6])):
                q = DB.eye_review()
                # 40 and 15 are under their cuts; 11 has no cut, so no opinion; the other order is kept
                self.assertEqual(ids(q), [("r1", 2, False), ("r1", 4, False), ("multi", 1, False),
                                          ("r1", 1, True), ("r1", 3, True)])
                self.assertEqual((q["total"], q["order"]["junk"], q["order"]["error"]), (5, 2, None))
                self.assertEqual([x["id"] for x in DB.eye_review(limit=1)["leads"]], [2])
                self.assertEqual(asked, [[40.0, 30.0, 15.0, 11.0]])                 # a second visit asks nothing again
                with mock.patch.object(S, "_load", side_effect=ValueError("made by another version")):
                    q = DB.eye_review()
                self.assertEqual([x["id"] for x in q["leads"]], [1, 2, 3, 4, 1])
                self.assertEqual((q["order"]["error"], q["total"]), ("ValueError", 5))
            self.assertEqual({f: f.read_bytes() for f in root.rglob("*") if f.is_file()}, before)

    def test_second_look_offers_contradicted_marks_until_marked_again(self):
        import numpy as np
        from hunt import dashboard as DB, leadsort as S
        with tempfile.TemporaryDirectory() as t:
            root = Path(t).resolve()
            d = _run(root / "runs", "r1", range(1, 11), junk=[1, 2, 3, 7, 9, 10], keep=[4, 5, 6])      # 8 = not marked
            tab = Table.read(d / "candidates.ecsv")
            tab["lh"], tab["psf_corr"] = [21.0, 22.0, 23.0, 24.0, 25.0, 11.0, 27.0, 28.0, 13.0, 12.0], [0.9] * 10
            tab["known"] = ["", "", "2015 CK86", "", "", "", "", "", "(2015 CK86)", "2016 AG370"]   # 9: a weaker copy of 3
            tab["status"] = ["PASS", "PASS", "KNOWN"] + ["PASS"] * 5 + ["KNOWN", "REJECTED"]
            tab.write(d / "candidates.ecsv", overwrite=True)
            (d / "run.json").write_text(json.dumps(dict(survey="decam", night="2019-07-08", finished=100.0)))
            nts = json.loads((d / "notes.json").read_text())
            for k, v in nts.items():
                v["time"] = 50.0 if k == "7" else 200.0           # 7 was marked before the last search
            (d / "notes.json").write_text(json.dumps(nts))
            (d / "cands").mkdir()
            for i in range(1, 11):
                (d / "cands" / f"{i:04d}.png").write_bytes(b"png")
            for i in (3, 9):
                (d / "cands" / f"{i:04d}_astrometry.csv").write_text("mjd,ra,dec,x,y\n" + "".join(
                    f"{j},0,0,{100 + j * i},50\n" for j in range(5)))
            real = {12.0: 0.01, 21.0: 0.9, 22.0: 0.2, 23.0: 0.3, 24.0: 0.05, 25.0: 0.8, 11.0: 0.0}
            S._seen.clear()
            with mock.patch.object(DB, "RUNS", root / "runs"), mock.patch.object(DB, "DATA", root), \
                    mock.patch.object(S, "scores", lambda F, X: np.array([real[f[0]] for f in F])), \
                    mock.patch.object(S, "stacks", lambda png: np.zeros((7, 25, 25))), \
                    mock.patch.object(S, "_load", lambda: (None, None, [None, 0.5, 0.5, 0.5])):
                look = lambda **k: DB.eye_review(pile="second", **k)
                q = look()
                # a named asteroid first; 2 and 5 agree with the checker; it has no opinion on 6
                self.assertEqual([(x["id"], x["mark"], x["named"], x["score"]) for x in q["leads"]],
                                 [(3, "artefact", "2015 CK86", 0.3), (10, "artefact", "2016 AG370", 0.01), (4, "keep", "", 0.05), (1, "artefact", "", 0.9)])
                self.assertEqual((q["total"], q["marks"], q["hints"]), (4, 8, 0))
                self.assertEqual([(x["id"], x["of"]) for x in q["copies"]], [(9, 3)])
                self.assertEqual({c["id"]: c["copy_of"] for c in DB.run_detail("r1")["candidates"] if c["copy_of"]}, {9: 3})
                with mock.patch.object(S, "SURE", 0.95):                                 # 1 is only a weak hint then
                    self.assertEqual(([x["id"] for x in look()["leads"]], look()["hints"]), ([3, 10, 4], 1))
                    self.assertEqual(([x["id"] for x in look(weak=True)["leads"]], look(weak=True)["hints"]), ([3, 10, 4, 1], 0))
                self.assertFalse({"ra_mid", "dec_mid"} & set(q["leads"][0]))
                DB.save_note("r1", 1, "artefact", "streak", again=True)                  # still junk: settled
                self.assertEqual([x["id"] for x in look()["leads"]], [3, 10, 4])
                DB.save_note("r1", 1, "artefact", "streak")                              # undone
                self.assertEqual([x["id"] for x in look()["leads"]], [3, 10, 4, 1])
                with mock.patch.object(S, "_load", side_effect=ValueError("made by another version")):
                    q = look()
                self.assertEqual(([x["id"] for x in q["leads"]], q["order"]["error"]), ([3, 10], "ValueError"))


class TestHelpersPanel(unittest.TestCase):
    def test_helpers_summary_has_no_secrets(self):
        from hunt import collect, dashboard as DB
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            (root / "autopilot").mkdir()
            (root / "autopilot" / "config.json").write_text(json.dumps(dict(workserver=dict(
                url="http://10.9.9.9:8891", admin_token="SECRET", feed=True))))
            fake = lambda w, path, body, **k: dict(units=dict(done=8), workers=[dict(name="laptop", seen=5.0)])
            with mock.patch.object(DB, "DATA", root), mock.patch.object(collect, "_post", fake):
                DB._helpers.update(t=0.0, v=None)
                v = DB.helpers_cached()
            self.assertEqual(v, dict(ok=True, feed=True, units=dict(done=8), workers=[dict(name="laptop", seen=5.0)]))
            self.assertNotIn("SECRET", json.dumps(v))
            self.assertNotIn("10.9.9.9", json.dumps(v))


class TestLeadAlert(unittest.TestCase):
    def test_plain_words_and_a_link(self):
        from hunt import export as X
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            run = "decam_2019-07-07_308.8_-19.2_c47_mba"
            d = root / run
            d.mkdir()
            (d / "run.json").write_text(json.dumps(dict(night="2019-07-07", ccdnum=47,
                                                        settings=dict(vmin_arcsec_h=6.0))))
            Table(dict(id=[9], mag=[23.4], rate_arcsec_h=[31.2])).write(d / "candidates.ecsv")
            saved = X.SALT, X._salt
            X.SALT, X._salt = root / "salt", None
            try:
                with mock.patch.object(F, "RUNS", root):
                    title, text, url = F._lead_alert(run, 9, ["2019-07-08"], dict(site_url="https://example.org/"))
                k = X._key(run)
            finally:
                X.SALT, X._salt = saved
            self.assertEqual(title, "Possible new asteroid: seen on two nights")
            self.assertIn("Lead #9", text)
            self.assertIn("7 Jul 2019", text)
            self.assertIn("8 Jul 2019", text)
            self.assertNotIn("308.8", text)
            self.assertNotIn("decam_", text)
            self.assertEqual(url, f"https://example.org/object.html?k={k}&id=9")
            with mock.patch.object(F, "RUNS", root):
                self.assertIsNone(F._lead_alert(run, 9, None, {})[2])       # no site_url: no link
