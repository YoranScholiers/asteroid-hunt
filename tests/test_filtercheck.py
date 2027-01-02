"""Unknown leads in the other colour filters of their own night (hunt/filtercheck.py). No network, no images."""
import json
import time
import unittest
from pathlib import Path
from unittest import mock

from astropy.table import Table

from helpers import TempCase, write_run
from hunt import decam as D, filtercheck as C, followup as F, marks

NIGHT = "2019-08-31"


def lead(cid, lh=20.0, status="PASS", rate=30.0):
    return dict(id=cid, status=status, known="", lh=lh, mag=23.0, mjd_mid=58726.1, ra_mid=10.0 + cid / 100, dec_mid=-5.0,
                ra_rate=rate, dec_rate=0.0, rate_arcsec_h=rate)


def row(run, cid, f, verdict="recovered", night=NIGHT, **kw):
    from hunt.provenance import manifest_id, track_id
    d = F.RUNS / run
    c = Table.read(d / "candidates.ecsv")
    return dict(dict(id=cid, track_id=track_id(c[c["id"] == cid][0], manifest_id(d)), kind="lead", ccd=28, night=night,
                     filter=f, verdict=verdict, snr=12.0, snr_exp=11.0, control_p99=4.0, flux_ratio=1.1, mag_disc=23.0,
                     mag=23.0, mag_cal=23.0, zp_offset=0.0, ra_rec=10.0 + cid / 100, dec_rec=-5.0, mjd_rec=58726.1,
                     dt_days=0.0, offset_arcsec=0.5, box_arcsec=7.0, masked_frac=0.1, masked_centre=0.0), **kw)


class Case(TempCase):
    """Two searches of one night: 'decam_a' holds lead 1 of an object seen on two nights, 'decam_b' only other leads."""
    def setUp(self):
        super().setUp()
        runs = self.tmp / "runs"
        info = dict(survey="decam", night=NIGHT, ccdnum=28, proposal="P", ra=10.0, dec=-5.0)
        for name in ("decam_a", "decam_b"):
            write_run(runs, name, info, [lead(1), lead(2), lead(3, status="low"), lead(4, rate=2.0)], [dict(filter="g")])
        self.missing = {}                                      # filter -> files still to download
        self.objects = [("decam_a#1", {"decam_a": {1}})]
        self.looked = []                                       # (run, filter, ids) in the order they were done
        self.verdicts = {}
        self.patch_all((F, "RUNS", runs), (marks, "RUNS", runs), (D, "CACHE", self.tmp / "cache"),
                       (C, "objects", lambda: self.objects),
                       (D, "find_exposures", lambda *a, **k: [dict(filter=f, n=n) for f in "gri" for n in range(8)]),
                       (D, "missing_files", lambda ex, ccd: self.missing.get(ex[0]["filter"], 0)), (C, "_look", self.look))
        q = self.tmp / "cache" / "queries"
        q.mkdir(parents=True)
        (q / f"{NIGHT}_P.json").write_text("[]")
        self.picture = self.patch(__import__("hunt.colour", fromlist=["x"]), "colour_image")
        self.picture.side_effect = lambda run, i, night=None, **k: C._picture(F.RUNS / run, i, night).parent.mkdir(
            exist_ok=True) or C._picture(F.RUNS / run, i, night).write_bytes(b"x")

    def look(self, run, night, f, ccd, ids, log, gen=None):
        self.looked.append((run, f, list(ids)))
        return Table(rows=[row(run, i, f, self.verdicts.get((i, f), "recovered")) for i in ids])

    def run_all(self, **kw):
        return C.run(log=lambda *a: None, **kw)


class WhatToDo(Case):
    def test_images_on_disk_are_used_for_every_unknown_lead_objects_of_two_nights_first(self):
        p = C.pieces({})
        self.assertEqual([(x["run"], x["filter"], x["ids"]) for x in p],
                         [("decam_a", "i", [1, 2]), ("decam_a", "r", [1, 2]), ("decam_b", "i", [1, 2]), ("decam_b", "r", [1, 2])])
        self.run_all()
        self.assertEqual(C.pieces(C.load()), [])            # every lead is looked at once

    def test_nothing_is_downloaded_for_leads_of_one_night(self):
        self.missing = {"r": 40, "i": 40}
        self.assertEqual({x["run"] for x in C.pieces({})}, {"decam_a"})
        self.objects = []
        self.assertEqual(C.pieces({}), [])

    def test_downloads_stop_after_the_days_number_of_objects_and_never_offline(self):
        self.missing = {"r": 40}
        self.objects = [("one", {"decam_a": {1}}), ("two", {"decam_b": {2}})]
        self.run_all(offline=True)
        fetched = lambda: [x[0] for x in self.looked if x[1] == "r"]
        self.assertEqual(fetched(), [])
        self.run_all(per_day=1)
        self.assertEqual(fetched(), ["decam_a"])
        n = len(self.looked)
        self.run_all(per_day=1)
        self.assertEqual(len(self.looked), n)                # today's object is used: the second one waits
        self.assertGreater(C.load()["next"], time.time())
        rec = C.load()
        rec["objects"] = {"2000-01-01": ["one"]}             # the next day
        C._save(rec)
        self.run_all(per_day=1)
        self.assertEqual(fetched(), ["decam_a", "decam_b"])

    def test_a_job_ends_after_a_piece_that_downloaded(self):
        self.missing = {"r": 40, "i": 40}
        self.run_all()
        self.assertEqual(len(self.looked), 1)

    def test_junk_archived_and_test_searches_are_left_out(self):
        (F.RUNS / "decam_a" / "notes.json").write_text(json.dumps({"1": {"label": "artefact"}}))
        (F.RUNS / "decam_b" / "ARCHIVED").write_text("x")
        self.assertEqual({tuple(x["ids"]) for x in C.pieces({})}, {(2,)})
        info = json.loads((F.RUNS / "decam_a" / "run.json").read_text())
        (F.RUNS / "decam_a" / "run.json").write_text(json.dumps(dict(info, settings=dict(inject=300))))
        self.assertEqual(C.pieces({}), [])

    def test_a_search_done_again_is_looked_at_again_and_a_look_of_the_follow_up_counts(self):
        F._merge("decam_a", Table(rows=[row("decam_a", 1, "r"), row("decam_a", 2, "r")]))
        self.assertNotIn(("decam_a", "r"), {(x["run"], x["filter"]) for x in C.pieces({})})
        self.run_all()
        Table(rows=[lead(1, rate=31.0)]).write(F.RUNS / "decam_a" / "candidates.ecsv", overwrite=True)
        self.assertEqual({(x["run"], x["filter"], tuple(x["ids"])) for x in C.pieces(C.load())},
                         {("decam_a", "r", (1,)), ("decam_a", "i", (1,))})

    def test_a_piece_that_keeps_failing_is_given_up_and_an_outage_costs_no_try(self):
        self.objects = []
        with mock.patch.object(C, "_look", side_effect=ValueError("odd image")):
            self.assertEqual(self.run_all(), (4, 4))
            self.assertEqual(self.run_all(), (4, 4))
            self.assertEqual(self.run_all(), (0, 0))
        C._file().unlink()
        with mock.patch.object(C, "_look", side_effect=SystemExit("old table")):     # must not end the job for good
            self.assertEqual(self.run_all(), (4, 4))
        C._file().unlink()
        with mock.patch.object(C, "_look", side_effect=D.ArchiveDown("down")), self.assertRaises(D.ArchiveDown):
            self.run_all()
        self.assertEqual(len(C.pieces(C.load())), 4)

    def test_a_result_for_a_list_that_changed_meanwhile_is_not_kept(self):
        def slow(run, *a):
            Table(rows=[lead(1, rate=33.0)]).write(F.RUNS / run / "candidates.ecsv", overwrite=True)
            return Table(rows=[row(run, 1, "r")])
        with mock.patch.object(C, "_look", side_effect=slow):
            C.do_piece({}, C.pieces({})[0], log=lambda *a: None)
        self.assertFalse((F.RUNS / "decam_a" / F.OUT).exists())


class Results(Case):
    def test_colour_picture_only_when_all_three_filters_show_the_lead(self):
        self.verdicts = {(2, "i"): "not seen"}
        self.run_all()
        self.assertIn(("decam_a", "g", [1]), self.looked)     # the search's own filter, for the picture
        made = [(Path(c.args[0]).name, c.args[1]) for c in self.picture.call_args_list]
        self.assertEqual(sorted(made), [("decam_a", 1), ("decam_b", 1)])
        self.assertEqual({c.kwargs["max_exp"] for c in self.picture.call_args_list}, {F.AUTO_EXP})     # no extra downloads
        self.assertEqual(C.colour_pictures("decam_a", log=lambda *a: None), [])        # once

    def test_pictures_left_behind_by_a_stopped_job_are_made_by_the_next_one(self):
        with mock.patch.object(C, "_pictures", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            C.do_piece(C.load(), dict(C.pieces({})[0]), log=lambda *a: None)
        rows = [row("decam_a", i, f) for i in (1, 2) for f in "ri"]
        F._merge("decam_a", Table(rows=rows))
        self.objects, n = [], self.picture.call_count
        (F.RUNS / "decam_b" / "ARCHIVED").write_text("x")
        self.run_all()
        self.assertEqual((n, self.picture.call_count), (0, 2))

    def test_a_picture_of_another_lead_with_the_same_number_is_not_shown(self):
        from hunt.provenance import manifest_id, track_id
        d = F.RUNS / "decam_a"
        png = C._picture(d, 1, NIGHT)
        png.parent.mkdir()
        png.write_bytes(b"x")
        c = Table.read(d / "candidates.ecsv")
        png.with_suffix(".json").write_text(json.dumps(dict(track_id=track_id(c[c["id"] == 1][0], manifest_id(d)))))
        F._merge("decam_a", Table(rows=[row("decam_a", 1, "r")]))
        self.assertTrue(C.words("decam_a")[1]["picture"])
        Table(rows=[lead(1, rate=31.0)]).write(d / "candidates.ecsv", overwrite=True)
        F._merge("decam_a", Table(rows=[row("decam_a", 1, "r")]))
        self.assertIsNone(C.words("decam_a")[1]["picture"])

    def test_a_lead_marked_junk_while_the_job_runs_is_not_looked_at(self):
        p = C.pieces({})[0]
        (F.RUNS / "decam_a" / "notes.json").write_text(json.dumps({"1": {"label": "artefact"}, "2": {"label": "artefact"}}))
        C.do_piece({}, p, log=lambda *a: None)
        self.assertEqual(self.looked, [])

    def test_words_for_the_review_page(self):
        F._merge("decam_a", Table(rows=[
            row("decam_a", 1, "r"), row("decam_a", 1, "i", "not seen", snr=2.0),
            row("decam_a", 2, "r", "not seen", masked_centre=1.0), row("decam_a", 2, "i", "too shallow"),
            row("decam_a", 2, "g", night="2019-09-01")]))
        w = C.words("decam_a")
        self.assertEqual([x["verdict"] for x in w[1]["looks"]], ["seen", "not seen"])
        self.assertEqual([x["verdict"] for x in w[2]["looks"]], ["can't tell"] * 2)   # hidden by a star / too faint
        self.assertIn("also seen in red", w[1]["looks"][0]["text"])
        self.assertIsNone(w[1]["picture"])
        F._merge("decam_a", Table(rows=[row("decam_a", 1, "r", offset_arcsec=4.0), row("decam_a", 1, "i", "not seen", snr=8.0)]))
        self.assertEqual([x["verdict"] for x in C.words("decam_a")[1]["looks"]], ["can't tell"] * 2)    # wrong place / fainter
        self.assertEqual(C._seen(Table.read(F.RUNS / "decam_a" / F.OUT), NIGHT, "r"), set())
        self.assertEqual(C.words("decam_b"), {})

    def test_a_look_on_the_same_night_is_no_second_night_and_asks_the_mpc_nothing(self):
        F._merge("decam_a", Table(rows=[row("decam_a", 1, "r"), row("decam_a", 2, "r", "not seen")]))
        t = Table.read(F.RUNS / "decam_a" / F.OUT)
        rates = F.lead_rates("decam_a")
        self.assertEqual(F.new_two_night(t, rates, NIGHT, "g"), {})
        with mock.patch.object(F, "night_detections", return_value=[]):
            F.mpc_other_night("decam_a", t, cnd=mock.Mock(side_effect=AssertionError("asked")), log=lambda *a: None)
            s = F.summary("decam_a", t, {})
        self.assertEqual((s["identified_again"], s["not_followed"]), ([], [1, 2, 4]))
        from hunt.export import _followups, _lead_status
        self.assertEqual(_lead_status(NIGHT, 2, 20.0, _followups(F.RUNS / "decam_a"), {}, set(), set())[1], "not checked")


class Kick(Case):
    def kick(self, jobs=(), state=None, **cfg):
        sent = []
        C.kick(dict(dict(enabled=True), **cfg), {} if state is None else state, list(jobs), lambda *a: sent.append(a[0]),
               log=lambda *a: None)
        return sent

    def test_one_job_at_a_time_never_beside_a_follow_up_piece(self):
        from hunt import budget
        self.patch(budget, "pause_until", return_value=None)
        self.assertEqual(self.kick(), ["filter-check"])
        self.assertEqual(self.kick(enabled=False), [])
        for cmd in ("filter-check", "followup-next"):
            self.assertEqual(self.kick([dict(cmd=cmd, status="running")]), [])
        self.assertEqual(self.kick(state=dict(filter_last_kick=time.time())), [])
        C._save(dict(next=time.time() + 100))
        self.assertEqual(self.kick(), [])

    def test_known_to_the_dashboard(self):
        from hunt import dashboard, jobwords, status
        self.assertIn("filter-check", dashboard.ALLOWED_CMDS)
        self.assertIn("filter-check", dashboard.JOB_KINDS["download"])
        self.assertIn("filter-check", status.WHAT)
        self.assertIn(jobwords.COMMANDS["filter-check"], jobwords.KINDS)


if __name__ == "__main__":
    unittest.main()
