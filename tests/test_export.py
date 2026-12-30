"""Public site export: data files carry no positions of unconfirmed leads and no run names, known objects keep
theirs, a second export changes nothing, and the leak check stops an export that would publish a position."""
import json
import unittest
from pathlib import Path

from astropy.table import Table

from helpers import TempCase

RUN = "decam_2019-08-31_348.7_-6.0_c28_mba"
LEAD_RA, LEAD_DEC = 348.712345, -5.987654          # unconfirmed: must never appear
KNOWN_RA, KNOWN_DEC = 348.601234, -6.102345        # catalogued: shown in full


class ExportCase(TempCase):
    """One pretend run with a lead and a known object, and the export pointed at it (no tests here)."""
    def setUp(self):
        from hunt import export as X
        self.X = X
        super().setUp()
        runs = self.tmp / "runs"
        d = runs / RUN
        (d / "cands").mkdir(parents=True)
        (d / "run.json").write_text(json.dumps(dict(
            survey="decam", night="2019-08-31", ccdnum=28, filter="g", epochs=40, maglim_median=23.5, mode="mba",
            ra=348.7, dec=-6.0, settings=dict(vmin_arcsec_h=10, vmax_arcsec_h=60),
            flags=[dict(level="warn", code="impossible_motion", msg="leads #7 (348.71 -5.98) move oddly")])))
        t = Table(dict(id=[1, 2, 3], status=["PASS", "KNOWN", "UNCHECKED"], known=["", "2001 QE199", ""],
                       lh=[30.0, 80.0, 12.0], mag=[24.1, 21.0, 25.0], rate_arcsec_h=[30.0, 35.0, 20.0],
                       ra_mid=[LEAD_RA, KNOWN_RA, LEAD_RA + 0.01], dec_mid=[LEAD_DEC, KNOWN_DEC, LEAD_DEC + 0.01],
                       mjd_mid=[58726.2] * 3))
        t.write(d / "candidates.ecsv")
        self.saved = {k: getattr(X, k) for k in ("RUNS", "LINKS", "FINDS", "VALID", "SALT")}
        X.RUNS, X.LINKS, X.FINDS, X.VALID = runs, self.tmp / "no_links.ecsv", self.tmp / "finds.json", self.tmp / "v"
        X.SALT, X._salt = self.tmp / "salt", None
        X.FINDS.write_text(json.dumps([dict(title="A find", text="text", status="candidate",
                                            status_text="needs a second night", image=dict(run=RUN, id=1))]))
        self.out = self.tmp / "site"

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(self.X, k, v)
        self.X._salt = None

    def texts(self):
        return {p.relative_to(self.out).as_posix(): p.read_text() for p in self.out.rglob("*")
                if p.is_file() and p.suffix in (".json", ".html", ".js")}


class TestExport(ExportCase):
    def test_no_positions_or_run_names(self):
        self.X.export(self.out, log=lambda *a: None)
        files = self.texts()
        self.assertIn("data/site.json", files)
        leads = json.loads(files["data/leads.json"])
        # lead 3 (one night, not a find) is not shown since 2026-12-16; lead 1 is named in finds.json: shown
        self.assertEqual(sorted(l["id"] for l in leads), [1])
        for l in leads:
            self.assertFalse({"ra", "dec", "ra_mid", "dec_mid", "mjd", "mjd_mid"} & set(l))
        for path, text in files.items():
            for x in (LEAD_RA, LEAD_DEC, LEAD_RA + 0.01, LEAD_DEC + 0.01):
                for dd in (2, 3, 4):
                    s = f"{x:.{dd}f}"
                    self.assertNotIn(s, text, f"{s} in {path}")
            self.assertNotIn(RUN, text, path)
            self.assertNotIn("348.7", text, path)       # field centre, also via a flag message
        night = json.loads(files["data/nights/2019-08-31.json"])
        known = night["searches"][0]["known"]
        self.assertEqual(known[0][0], "2001 QE199")
        self.assertEqual((known[0][3], known[0][4]), (round(KNOWN_RA, 4), round(KNOWN_DEC, 4)))
        self.assertIn("night.html?d=2019-08-31", files["nights/2019-08-31.html"])      # old address redirects
        k = leads[0]["k"]
        self.assertRegex(k, r"^[0-9a-f]{10}$")
        self.assertIn(f"data/objects/{k}-1.json", files)
        site = json.loads(files["data/site.json"])
        self.assertEqual(site["finds"], [])                  # one night only: not a find, just "also waiting"
        self.assertIn(f"object.html?k={k}&id=1", site["also"][0]["href"])
        self.assertEqual(leads[0]["ev"], "one night")
        self.assertEqual(site["hidden"], dict(single=1))
        self.assertEqual(night["searches"][0]["hidden"], 1)
        k3 = f"{k}-3"
        self.assertNotIn(f"data/objects/{k3}.json", files)
        self.assertFalse((self.out / "img" / f"{k}_0003_s.png").exists())

    def test_two_fields_on_one_night(self):
        """2026-12-30: a night with two fields showed only the newest search of each detector number."""
        def copy(name, ra, **kw):
            d = self.X.RUNS / name
            d.mkdir()
            i = json.loads((self.X.RUNS / RUN / "run.json").read_text())
            (d / "run.json").write_text(json.dumps(dict(i, ra=ra, **kw)))
            (d / "candidates.ecsv").write_text((self.X.RUNS / RUN / "candidates.ecsv").read_text())
        copy("decam_2019-08-31_310.0_-19.2_c28_mba", 310.0)
        copy(RUN + "_v2", 348.74)                                  # the first field again, a hair beside it: a rerun
        copy("scr_far", 310.0, settings=dict(vmin_arcsec_h=10, scramble=True))
        real, calib, alias = self.X._load_runs()
        self.assertEqual((len(real), len(alias)), (2, 1))
        self.assertIn("decam_2019-08-31_310.0_-19.2_c28_mba", {i["_dir"].name for i in real})
        # a false-alarm test counts only for its own field
        self.addCleanup(self.X.TRUST.clear)
        self.X.TRUST.update(self.X._trust(calib))
        self.assertEqual({round(i["ra"]): self.X._false_alarms(i, "2019-08-31", 28) for i in real}, {349: None, 310: 2})
        self.X.export(self.out, log=lambda *a: None)
        self.assertEqual(json.loads((self.out / "data/site.json").read_text())["totals"]["fields"], 2)

    def test_second_export_changes_nothing(self):
        logs = []
        self.X.export(self.out, log=logs.append)
        self.X.export(self.out, log=logs.append)
        self.assertIn("(0 files changed, 0 removed)", logs[-1])

    def test_same_object_merged(self):
        """A lead found again by another lead's follow-up takes that lead's evidence, is shown once in Finds,
        and its page lists the earlier lead once (not once per filter)."""
        X = self.X
        a = dict(k="aaaaaaaaaa", id=20, night="2019-08-31", day="31 Aug", ev="strong", sightings=6, nights=2,
                 filters=["g", "r", "i"], on=["31 Aug", "1 Sep"], dates=["2019-08-31", "2019-09-01"], why=["seen 6 times"], rank=0, st="2 nights · new?",
                 cls="red", grp="new", img=None, kind="asteroids", where="Aquarius", mag=24.3, rate=38.7, score=33)
        b = dict(a, k="bbbbbbbbbb", id=11, night="2019-09-01", day="1 Sep", ev="one night", sightings=1, nights=1,
                 filters=["g"], dates=["2019-09-01"], why=["seen 1 time"], rank=3, st="not in JPL/MPC", cls="mute", grp="single")
        X._salt = "s"
        ka, kb = X._key("runA"), X._key("runB")
        a["k"], b["k"] = ka, kb
        objs = {f"{kb}-11": dict(dl=[["Status", "x"], ["Evidence", "x"]],
                                 rows=[dict(href=f"object.html?k={ka}&id=20", cap=["old"])])}
        X.OBJ_BACK.clear()
        X.OBJ_BACK[("runB", 11)] = [("runA", 20, "2019-08-31")]
        try:
            X._merge_same([a, b], objs)
        finally:
            X.OBJ_BACK.clear()
        self.assertEqual((b["ev"], b["grp"], b["same"]), ("strong", "new", f"{ka}-20"))
        self.assertNotIn("same", a)
        objs[f"{ka}-20"] = dict(dl=[], rows=[])
        X.OBJ_BACK[("runB", 11)] = [("runA", 20, "2019-08-31")]
        try:
            X._merge_same([a, b], objs)
        finally:
            X.OBJ_BACK.clear()
        self.assertEqual(objs[f"{ka}-20"]["also"], [dict(id=11, day="1 Sep", href=f"object.html?k={kb}&id=11")])
        self.assertIn("by the search of 31 Aug, as lead #20", objs[f"{kb}-11"]["rows"][0]["cap"][0])
        for l in (a, b):
            l["p"], l["w"] = X._plain(l)
        self.assertEqual(X._reported([], [a, b], {})[2]["new"], 1)         # one object, counted once

    def test_plain_words(self):
        """Every status text of a lead has its group on the front page."""
        for st, want in (("2 nights · new?", ("new", "In no catalogue")), ("2 nights · reported by us", ("ours", "Reported by us")),
                         ("4 nights · checks incomplete", ("check", "Lookup not finished")),
                         ("3 nights · 2009 WW1", ("known", "Known: 2009 WW1")), ("possibly (2015 BY123)", ("known", "Probably 2015 BY123")),
                         ("known: Bestla", ("known", "Known: Bestla")), ("reported by others", ("seen", "Others saw it too"))):
            self.assertEqual(self.X._plain(dict(grp="two", st=st, nights=2)), want)
        self.assertEqual(self.X._plain(dict(grp="single", st="not in JPL/MPC", nights=1))[0], "one")

    def test_reported_page_always_stays(self):
        """The MPC has the address of a lead we reported: the page stays when the lead would be hidden, even as junk."""
        from hunt import submissions
        self.X.FINDS.write_text("[]")
        subs = self.tmp / "submissions.json"
        self.patch(submissions, "SUBS", subs)
        subs.write_text(json.dumps([dict(trksub="a", submission_id="x", members=[f"{RUN}#3"])]))
        (self.X.RUNS / RUN / "notes.json").write_text(json.dumps({"3": dict(label="artefact")}))
        self.X.export(self.out, log=lambda *a: None)
        self.assertIn(f"data/objects/{self.X._key(RUN)}-3.json", self.texts())

    def test_clearest_picture_is_the_main_one(self):
        l = dict(grp="new", st="2 nights · new?", nights=2, dates=[], where="", mag=1, rate=1, ev="good", img="found.png")
        o = dict(rows=[dict(day="1 Sep", _n="2019-09-01", _s=0, img="found.png"), dict(day="31 Aug", _n="2019-08-31", _s=9, img="g.png"),
                       dict(day="31 Aug", _n="2019-08-31", _s=13, img="r.png"), dict(day="31 Aug", _n="2019-08-31", _s=None, img="no.png"),
                       dict(day="31 Aug", _n="2019-08-31", _s="colour", img="rgb.png")])
        self.X._present(l, o)
        self.assertEqual((l["pic"], o["colour"]), ("r.png", "rgb.png"))
        self.assertEqual(o["pics"], [["31 Aug", "r.png", 13], ["1 Sep", "found.png", 0]])

    def test_sightings_in_date_order(self):
        """Object page rows are sorted by night (search detections first, then g, r, i looks, colour last) and the
        sort keys are not published."""
        X = self.X
        o = dict(rows=[dict(day="1 Sep", _n="2019-09-01", _o=(0,)), dict(day="31 Aug", _n="2019-08-31", _o=(1, 2)),
                       dict(day="31 Aug", _n="2019-08-31", _o=(1, 0)), dict(day="1 Sep", _n="2019-09-01", _o=(1, 1)),
                       dict(day="31 Aug", _n="2019-08-31", _o=(0,)), dict(day="31 Aug", _n="2019-08-31", _o=(9,)),
                       dict(day="2 Jan", _n="2020-01-02", _o=(1, 0))])
        X._date_order(o)
        self.assertEqual([(r["day"]) for r in o["rows"]], ["31 Aug"] * 4 + ["1 Sep"] * 2 + ["2 Jan"])
        self.assertEqual(o["rows"][0], dict(day="31 Aug"))
        self.assertFalse(any("_n" in r or "_o" in r for r in o["rows"]))
        self.assertEqual(X._own_search_words("= #20 of 31 Aug, unknown there too"),
                         "that night's own search found it too: lead #20")
        self.assertEqual(X._own_search_words("= #9 of 1 Sep, already reported by others"),
                         "that night's own search found it too: lead #9 (already reported by others)")

    def test_identity_line(self):
        """Our own report shows the date it was sent, not the night of the images; what another night's search says
        is given once, not once per filter."""
        from hunt import submissions
        line, own = self.X._identity_line, self.X.OWN_REPORT
        self.assertEqual(line(own, "2019-08-31", ["= #19 of 1 Sep, " + own] * 3 + [None, ""], "2026-12-12"),
                         "reported by us to the MPC on 12 Dec 2026 (images of 31 Aug 2019); = #19 of 1 Sep")
        self.assertEqual(line(own, "2019-08-31", [], "2026-12-12"), "reported by us to the MPC on 12 Dec 2026")
        self.assertEqual(line(own, "2019-08-31", []), own)
        self.assertEqual(line(self.X.ID_NEW, "2019-08-31", ["= #9 of 1 Sep, already reported by others"] * 2
                              + ["= #9 of 1 Sep, unknown there too"]),
                         f"{self.X.ID_NEW} (images of 31 Aug 2019); = #9 of 1 Sep, already reported by others")
        self.assertEqual(line("", "2019-08-31", ["= #9 of 1 Sep, catalogue match"]), "")
        subs = self.tmp / "submissions.json"
        self.patch(submissions, "SUBS", subs)
        self.assertIsNone(self.X._reported_on(RUN, 1))                   # no submissions file
        subs.write_text(json.dumps([
            dict(trksub="a", submission_id="2026-12-12T22:26:15.545_0000COvw", members=[f"{RUN}#1"], added="2026-12-14"),
            dict(trksub="b", submission_id="", members=[f"{RUN}#3"], added="2026-12-14")]))
        self.assertEqual(self.X._reported_on(RUN, 1), "2026-12-12")
        self.assertIsNone(self.X._reported_on(RUN, 3))                   # 'added' is not the date of the report

    def test_stale_files_removed_status_kept(self):
        self.X.export(self.out, log=lambda *a: None)
        (self.out / "nights" / "old.html").write_text("x")
        (self.out / "status.json").write_text("{}")
        self.X.export(self.out, log=lambda *a: None)
        self.assertFalse((self.out / "nights" / "old.html").exists())
        self.assertTrue((self.out / "status.json").exists())

    def test_leak_check_refuses(self):
        self.X.export(self.out, log=lambda *a: None)
        before = self.texts()
        self.X.FINDS.write_text(json.dumps([dict(title=f"at {LEAD_RA:.4f} {LEAD_DEC:.4f}", text="", status="candidate")]))
        with self.assertRaises(RuntimeError):
            self.X.export(self.out, log=lambda *a: None)
        self.assertEqual(before, self.texts())            # nothing written

    def test_leak_check_needs_ra_and_dec_together(self):
        """2019-08-31/09-01: a lead's RA and Dec each appeared in a DIFFERENT known-object row of a night file, and
        the export was refused for a day. Apart = no position; side by side = refused."""
        X = self.X
        ra, dec = f"{LEAD_RA:.4f}", f"{LEAD_DEC:.4f}"
        apart = f'[["x",21.0,30.0,{ra},-9.1111,1.0],' + '["y",21.0,30.0,1.0,2.0,3.0],' * 3 + f'["z",1,2,3.1111,{dec},1.0]]'
        self.assertFalse(X._near(apart, ra, dec))
        self.assertTrue(X._near(f'"ra":{ra},"dec":{dec}', ra, dec))
        self.assertTrue(X._near(f"RA {ra} Dec {dec}", ra, dec))

    def test_js_knows_every_group(self):
        js = (Path(self.X.__file__).with_name("site_app.js")).read_text()
        for g in self.X.GROUP.values():
            self.assertRegex(js, rf'\["{g}", "')


class TestNights(ExportCase):
    """One count of nights on the whole site (user, 2026-12-27: 4 nights on the dashboard, never more than 2 here):
    the nights on which the searches found the object by themselves (links.ecsv) count too."""
    NIGHTS = ("2019-08-31", "2019-09-01", "2019-09-02")

    def setUp(self):
        super().setUp()
        self.X.FINDS.write_text("[]")
        src = self.X.RUNS / RUN
        self.runs = [RUN] + [RUN.replace("2019-08-31", n) for n in self.NIGHTS[1:]]
        for run, night in zip(self.runs, self.NIGHTS):
            d = self.X.RUNS / run
            (d / "cands").mkdir(parents=True, exist_ok=True)
            info = json.loads((src / "run.json").read_text())
            (d / "run.json").write_text(json.dumps(dict(info, night=night, flags=[])))
            if d != src:
                (d / "candidates.ecsv").write_text((src / "candidates.ecsv").read_text())
            Table(dict(id=[1, 3], jpl_match=["", ""], jpl_possible=["", ""], mpc_dup=["0", "0"])).write(d / "mpc_check.ecsv")
        self.X.LINKS = self.tmp / "links.ecsv"

    def link(self, nights, cid=1, status="PASS", stale=False):
        from hunt.provenance import generation
        t = Table(rows=[dict(link=1, run=r, id=cid, night=n, status=status if k else "PASS",
                             generation="old" if stale else generation(self.X.RUNS / r))
                        for k, (r, n) in enumerate(list(zip(self.runs, self.NIGHTS))[:nights])])
        t.write(self.X.LINKS, overwrite=True)

    def site(self):
        self.X.export(self.out, log=lambda *a: None)
        f = self.texts()
        return json.loads(f["data/site.json"]), json.loads(f["data/leads.json"]), f

    def test_three_nights_count_once(self):
        self.link(3)
        site, leads, files = self.site()
        self.assertEqual({(l["nights"], l["st"], l["ev"]) for l in leads}, {(3, "3 nights · new?", "strong")})
        self.assertEqual([bool(l.get("same")) for l in sorted(leads, key=lambda l: l["night"])], [False, True, True])
        self.assertIn("1 is in no catalogue so far", site["intro"][-1][1])            # one object, not three
        self.assertEqual((site["links"][0][0], len(site["links"][0][1])), ("in no catalogue so far", 3))
        main = next(l for l in leads if not l.get("same"))
        self.assertEqual(site["links"][0][3], f"object.html?k={main['k']}&id=1")
        o = json.loads(files[f"data/objects/{main['k']}-1.json"])
        self.assertEqual([r["day"] for r in o["rows"]], ["31 Aug", "1 Sep", "2 Sep"])
        self.assertEqual(o["dates"], list(self.NIGHTS))

    def test_two_nights_stay_a_lead(self):
        self.link(2)
        site, leads, _ = self.site()
        self.assertEqual({(l["nights"], l["st"], l["ev"]) for l in leads}, {(2, "2 nights · new?", "weak")})

    def test_not_counted(self):
        for what in ("junk", "old numbers", "one below the limit"):
            with self.subTest(what):
                self.link(2 if what.startswith("one") else 3, status="low" if what.startswith("one") else "PASS",
                          stale=what == "old numbers")
                notes = self.X.RUNS / self.runs[1] / "notes.json"
                notes.write_text(json.dumps({"1": dict(label="artefact")} if what == "junk" else {}))
                site, leads, _ = self.site()
                self.assertEqual((site["links"], leads), ([], []))

    def test_known_or_unchecked_is_not_new(self):
        self.link(3)
        f = self.X.RUNS / self.runs[2] / "mpc_check.ecsv"
        Table(dict(id=[1], jpl_match=[""], jpl_possible=[""], mpc_dup=[""])).write(f, overwrite=True)
        site, leads, _ = self.site()
        self.assertEqual({(l["st"], l["p"]) for l in leads}, {("3 nights · checks incomplete", "check")})
        self.link(3, cid=2)                                        # the catalogued one: named, positions as before
        site, leads, _ = self.site()
        self.assertEqual((site["links"][0][0], leads), ("2001 QE199", []))


class TestEmptySearch(ExportCase):
    """A search that found nothing saved candidates.ecsv as a table WITHOUT columns (2015-02 RA 150 field,
    2026-12-20); every export then stopped with KeyError('status') and the site stayed old for two days.
    With such a run beside it, the normal run exports exactly as before."""
    EMPTY = "decam_2015-02-09_150.1_+2.2_c34"

    def setUp(self):
        super().setUp()
        self.X.export(self.out, log=lambda *a: None)
        self.alone = self.texts()                             # the export without the empty search
        d = self.X.RUNS / self.EMPTY
        d.mkdir()
        (d / "run.json").write_text(json.dumps(dict(          # no 'flags' yet: export computes them first
            survey="decam", night="2015-02-09", ccdnum=34, filter="VR", epochs=20, maglim_median=24.0, mode="tno",
            ra=150.1, dec=2.2, settings=dict(vmin_arcsec_h=1, vmax_arcsec_h=10), finished=1.)))
        (d / "candidates.ecsv").write_text("# %ECSV 1.0\n# ---\n# datatype: []\n# schema: astropy-2.0\n\n")
        self.raw = (d / "candidates.ecsv").read_bytes()

    def test_empty_search_counts_and_normal_run_unchanged(self):
        self.X.export(self.out, log=lambda *a: None)
        files = self.texts()
        self.assertEqual(sorted(l["id"] for l in json.loads(files["data/leads.json"])), [1])   # normal run as before
        night = json.loads(files["data/nights/2015-02-09.json"])                               # searched, 0 leads
        self.assertEqual(len(night["searches"]), 1)
        for path in ("data/leads.json", "data/nights/2019-08-31.json"):
            self.assertEqual(files[path], self.alone[path])
        self.assertEqual({p for p in self.alone if p.startswith("data/objects/")},
                         {p for p in files if p.startswith("data/objects/")})
        real, calib, alias = self.X._load_runs()
        self.assertEqual(self.X.leaks(files, real), [])                    # (export itself refuses on a leak)
        self.assertEqual(sorted(i["_dir"].name for i in real), sorted([RUN, self.EMPTY]))
        for text in files.values():
            self.assertNotIn(self.EMPTY, text)
        d = self.X.RUNS / self.EMPTY
        self.assertEqual((d / "candidates.ecsv").read_bytes(), self.raw)                       # file left as it is
        info = json.loads((d / "run.json").read_text())
        self.assertEqual((info["night"], info["survey"], info["finished"]), ("2015-02-09", "decam", 1.))  # kept
        self.assertIn("flags", info)
        logs = []
        self.X.export(self.out, log=logs.append)
        self.assertIn("(0 files changed, 0 removed)", logs[-1])

    def test_read_candidates(self):
        from hunt.sanity import read_candidates
        t = read_candidates(self.X.RUNS / self.EMPTY / "candidates.ecsv")
        self.assertEqual(len(t), 0)
        self.assertTrue({"id", "status", "known", "ra_mid", "dec_mid"} <= set(t.colnames))
        self.assertEqual(list(read_candidates(self.X.RUNS / RUN / "candidates.ecsv")["id"]), [1, 2, 3])


class TestEvidence(unittest.TestCase):
    """The evidence levels (export._evidence) on hand-made sightings."""
    def setUp(self):
        from hunt import export as X
        self.X = X
        self.i = dict(night="2019-08-31", ccdnum=28, filter="g", settings=dict(vmin_arcsec_h=10))
        X.TRUST.clear()
        X.TRUST[("2019-09-01", 35, "asteroids")] = [({}, 27)]      # noisy detector
        X.TRUST[("2019-09-01", 27, "asteroids")] = [({}, 0)]

    def tearDown(self):
        self.X.TRUST.clear()

    def fu(self, night="2019-09-01", f="g", snr=12.0, ccd=27, verdict="recovered", other=None):
        return dict(night=night, filter=f, snr=snr, ccd=ccd, verdict=verdict, other=other)

    def ev(self, *fol):
        return self.X._evidence(self.i, list(fol))["ev"]

    def test_levels(self):
        self.assertEqual(self.ev(), "one night")
        self.assertEqual(self.ev(self.fu(f="g"), self.fu(f="r")), "strong")          # two filters, clear
        self.assertEqual(self.ev(self.fu(snr=12, other=("x", 1))), "strong")          # clear + independent
        self.assertEqual(self.ev(self.fu(snr=30)), "strong")                          # very clear once
        self.assertEqual(self.ev(self.fu(snr=8)), "good")
        self.assertEqual(self.ev(self.fu(snr=6, other=("x", 1))), "good")             # faint but independent
        self.assertEqual(self.ev(self.fu(snr=5)), "weak")                             # found again, but faintly
        self.assertEqual(self.X._evidence(self.i, [self.fu(snr=5)])["nights"], 2)     # ... still a second night
        self.assertEqual(self.ev(self.fu(verdict="inconclusive", snr=9)), "one night")
        # same night, other filters: more sightings, but not a second night
        e = self.X._evidence(self.i, [self.fu(night="2019-08-31", f="r", ccd=None), self.fu(snr=8)])
        self.assertEqual((e["ev"], e["sightings"], e["filters"]), ("good", 3, ["g", "r"]))

    def test_noisy_detector(self):
        self.assertEqual(self.ev(self.fu(ccd=35, snr=14), self.fu(ccd=35, f="r", snr=13)), "weak")
        self.assertEqual(self.ev(self.fu(ccd=35, snr=14, other=("x", 1))), "weak")
        self.assertEqual(self.ev(self.fu(ccd=35, snr=500)), "strong")                # bright: unmistakable


if __name__ == "__main__":
    unittest.main()


class TestFollowupAtEdge(unittest.TestCase):
    """A follow-up whose best spot sits on the rim of its search box does not count as found again."""

    def test_column_wins(self):
        from hunt.export import _at_edge
        self.assertTrue(_at_edge({"at_edge": True, "offset_arcsec": 1.0, "box_arcsec": 90.0},
                                 ["at_edge", "offset_arcsec", "box_arcsec"]))
        self.assertFalse(_at_edge({"at_edge": False, "offset_arcsec": 89.8, "box_arcsec": 90.5},
                                  ["at_edge", "offset_arcsec", "box_arcsec"]))

    def test_old_tables_use_the_offset(self):
        from hunt.export import _at_edge
        cols = ["offset_arcsec", "box_arcsec"]
        self.assertTrue(_at_edge({"offset_arcsec": 89.8, "box_arcsec": 90.5}, cols))     # lead #387, 2019-07-08
        self.assertFalse(_at_edge({"offset_arcsec": 46.4, "box_arcsec": 56.5}, cols))    # known 2023 SC92
        self.assertFalse(_at_edge({"offset_arcsec": float("nan"), "box_arcsec": 9.0}, cols))
        self.assertFalse(_at_edge({}, []))

    def test_caption_says_why_a_look_cannot_tell(self):
        """'too faint to be sure' stood next to 'signal 71 times the noise' (2019-09-01 c28_mba #19, a bright hook)."""
        from hunt import export as X
        cols = ["filter", "flux_ratio", "snr", "control_p99"]
        row = lambda f, fr, snr, p99: dict(zip(cols, (f, fr, snr, p99)))
        self.assertEqual(X._look_doubt(row("i", 12.37, 71.06, 140.78), cols, "g"), "bright")
        self.assertEqual(X._look_doubt(row("g", 2.57, 9.3, 9.25), cols, "g"), "bright")       # discovery filter: 2.5x
        self.assertEqual(X._look_doubt(row("r", 2.57, 9.3, 9.25), cols, "g"), "")              # other filter: 4x
        self.assertEqual(X._look_doubt(row("r", 0.72, 22.39, 90.03), cols, "g"), "crowded")
        self.assertEqual(X._look_doubt(row("r", float("nan"), 6.0, float("nan")), cols, "g"), "")
        self.assertEqual(X._look_doubt({}, [], None), "")
        words = lambda v, d: X._look_words(dict(verdict=v, doubt=d))
        self.assertIn("too bright to be this object", words("inconclusive", "bright")[1])
        self.assertIn("random places", words("inconclusive", "crowded")[1])
        self.assertEqual(words("recovered", "bright"), ("found", "found"))                      # only for 'can't tell'
        self.assertFalse(any("too faint" in w for w in X.PAGE_WORDS.values()))
