"""Offline regression tests. All coordinates, names and measurements here are synthetic."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from astropy.table import Table
from astropy.time import Time

from hunt import autopilot as A, cli, export, followup as F, fuqueue as Q, mpc, provenance, recover


def look(**kw):
    r = dict(id=1, night="2000-01-03", filter="g", dt_days=1., kind="lead", ccd=5,
             ra_rec=0., dec_rec=0., mjd_rec=51546., mag=22., mag_cal=22.,
             verdict="recovered", flux_ratio=1., control_p99=5., snr=8.)
    return dict(r, **kw)


class Integrity(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "runs"
        self.root.mkdir()
        self.d = self.root / "sample"
        self.d.mkdir()
        (self.d / "run.json").write_text(json.dumps(dict(night="2000-01-02", ra=0., dec=0., ccdnum=5, filter="g")))
        (self.d / "exposures.json").write_text('[{"filter":"g"}]')
        self.c = Table(rows=[dict(id=1, ra_mid=0., dec_mid=0., mjd_mid=51545., ra_rate=2., dec_rate=0.)])
        self.c.write(self.d / "candidates.ecsv")
        for mod, key, val in [(F, "RUNS", self.root), (cli, "RUNS", self.root),
                              (Q, "DIR", self.root), (Q, "QUEUE", self.root / "queue.json")]:
            p = patch.object(mod, key, val)
            p.start()
            self.addCleanup(p.stop)

    def test_partial_detector(self):
        xy = np.array([[0, 0], [1, 1], [0, 0], [2, 2]])
        ps = [np.zeros((4, 4)) for i in xy]
        fs = [np.full((4, 4), i+1.) for i in range(4)]
        ps[1][1, 1], ps[3][2, 2] = 20., 40.
        p, f, track, times = recover._select_epochs(ps, fs, xy, np.arange(4), xy[:, 0] > 0)
        np.testing.assert_array_equal(times, [1, 3])
        self.assertAlmostEqual(recover._box_stack(p, f, track, 0)[1].item(), 10.)
        with self.assertRaises(ValueError):
            recover._box_stack(ps, fs, track, 0)

    def test_duplicate_wins_in_both_orders(self):
        rows = [look(mpc_dup_other="none", cnd_midpoint=True),
                look(filter="r", mpc_dup_other="id", cnd_midpoint=True)]
        for order in (rows, rows[::-1]):
            t = Table(rows=order)
            self.assertFalse(F.new_two_night(t))
            self.assertFalse(F.fully_checked(t, 1, ["2000-01-03"]))
        t.write(self.d / F.OUT)
        fol = export._followups(self.d)
        self.assertIn("prior report", export._lead_status("2000-01-02", 1, 20, fol, {}, [], [])[1])

    def test_identified_search_vetoes_other_filter(self):
        t = Table(rows=[look(), look(filter="r")])
        with patch.object(F, "other_night_match", side_effect=[("x", 1, "PASS"), ("y", 1, "KNOWN")]):
            self.assertFalse(F.new_two_night(t))

    def test_wrap_and_quality(self):
        def det(key, status):
            return key, 1, status, "", 51546., 359.9999, 0., 2., 0., 22.
        rows = [det("a", "PASS"), det("b", "KNOWN"), det("c", "DUP")]
        with patch.object(F, "night_detections", return_value=rows):
            self.assertEqual(F.other_night_match("n", 5, 0., 0., 51546., (2., 0.))[0], "b")
            self.assertTrue(F.spot_taken("n", 5, 0., 0., 51546., (-5., 0.), 1.))
        with patch.object(F, "night_detections", return_value=rows[2:]):
            self.assertIsNone(F.other_night_match("n", 5, 0., 0., 51546.))
        a, b = dict(ra=359.9999, dec=0., mjd=1.), dict(ra=0., dec=0., mjd=1.)
        self.assertAlmostEqual(F._sep_moved(a, b, None), .36)

    def test_midpoint_and_missing_exposures(self):
        ex = dict(date="2000-01-03T00:00:00", exptime=600, filter="g")
        rows = Table(rows=[look(mpc_dup_other="none"), look(filter="r", mpc_dup_other="none")])
        with patch.object(F.D, "find_exposures", return_value=[ex]), patch.object(mpc, "obs80") as obs, \
                patch.object(mpc, "cnd_lines", return_value={}) as cnd:
            t = F.mpc_other_night("sample", rows)
            self.assertEqual(obs.call_args.args[1], Time(ex["date"]).mjd)
            self.assertEqual([F.dup_of(r) for r in t], ["none", "?"])
            self.assertFalse(F.fully_checked(t, 1, ["2000-01-03"]))
            self.assertTrue(F.fully_checked(t[:1], 1, ["2000-01-03"]))
            F.mpc_other_night("sample", t)
            cnd.assert_called_once()

    def test_slow_has_identity_path_without_fast_limit(self):
        t = Table(rows=[look(dt_days=3.)])
        t.remove_columns(["kind", "ccd"])
        F.merge_slow("sample", t, 5)
        t = Table.read(self.d / F.OUT)
        self.assertEqual(F.new_two_night(t), {1: ["2000-01-03"]})
        self.assertEqual(int(t["ccd"][0]), 5)

    def test_renumbering(self):
        value = provenance.track_id(self.c[0], provenance.manifest_id(self.d))
        t = Table(rows=[look(track_id=value)])
        self.assertEqual(len(provenance.current_rows(self.d, t)), 1)
        self.c["ra_mid"][0] = 1.
        self.c.write(self.d / "candidates.ecsv", overwrite=True)
        self.assertFalse(len(provenance.current_rows(self.d, t)))
        legacy = Table(rows=[look(offset_arcsec=48.)])
        self.assertFalse(len(provenance.current_rows(self.d, legacy)))

    def test_retry_finalisation_only(self):
        Q.enqueue_run("sample")
        with patch.object(Q, "_do", return_value=[]) as do, \
                patch.object(Q, "_finish_stage", side_effect=[RuntimeError("test"), None]):
            with self.assertRaises(RuntimeError):
                Q.run_next()
            self.assertEqual(Q.pending()[0]["type"], "finish")
            Q.run_next()
            do.assert_called_once()
            self.assertEqual(Q.pending(), [])

    def test_changed_generation_stops_queue(self):
        Q.enqueue_run("sample")
        (self.d / "exposures.json").write_text("[]")
        with patch.object(A, "digest"), patch.object(Q, "_do") as do:
            self.assertEqual(Q.run_next()["status"], "stale")
        do.assert_not_called()

    def test_hourly_does_not_consume_links(self):
        with patch.object(A, "config", return_value={}), patch.object(A, "_load", return_value={}), \
                patch.object(A, "_api", side_effect=OSError()), patch.object(A, "_save"), \
                patch.object(A, "_new_links") as check:
            A._tick(lambda *a: None, False)
            check.assert_not_called()

    def test_failed_dispatch_is_retried(self):
        key = "a#1+b#1"
        state = {"links_notified": [key]}
        with patch.object(A, "_new_links", return_value=[(key, 2, 23., 2.)]), \
                patch.object(A, "submit", side_effect=OSError()), patch.object(A, "notify"), \
                patch.object(F, "existing_draft", return_value=None), patch.object(F, "link_conflicts", return_value=[]):
            A._dispatch_links({}, state, lambda *a: None)
        self.assertFalse(state["links_notified"])

    def test_ades_requires_fresh_distinct_nights(self):
        args = SimpleNamespace(members=["sample#1", "second#1"], trksub="test", min_snr=5, segments=2, rms_floor=.15)
        other = self.root / "second"
        (other / "ades").mkdir(parents=True)
        self.c.write(other / "candidates.ecsv")          # ades-link reads the members' current rows first
        (other / "ades/0001_test.psv").write_text("stale")
        for night, result in [("2000-01-03", {}), ("2000-01-02", {1: ("new", False, [51546.1])})]:
            (other / "run.json").write_text(json.dumps(dict(night=night)))
            with patch.object(cli, "_ades_decam", side_effect=[{1: ("new", False, [51546.1])}, result]), \
                    self.assertRaises(SystemExit) as exc:
                cli.cmd_ades_link(args)
            self.assertEqual(exc.exception.code, cli.NOT_MEASURABLE)

    def test_partial_cnd_answer_is_not_a_negative(self):
        with patch.object(mpc, "_cached", return_value=({"results": {"a": None}}, True)):
            with self.assertRaises(ValueError):
                mpc.cnd_lines(["a", "b"])

    def test_nights_from_measurements(self):
        self.assertEqual(cli._observing_nights([51545.99, 51546.01], "decam"), {"2000-01-02"})
        self.assertEqual(cli._observing_nights([51546.1], "cfht"), {"2000-01-02"})

    def test_combined_members_include_only_measured_tracks(self):
        args = SimpleNamespace(members=["sample#1", "second#1", "third#3"], trksub="test",
                               min_snr=5, segments=2, rms_floor=.15)
        for directory in ("second", "third"):
            (self.root / directory).mkdir()
            (self.root / directory / "run.json").write_text(json.dumps(dict(night="2000-01-03")))
            t = self.c.copy()
            t["id"] = [3 if directory == "third" else 1]
            t.write(self.root / directory / "candidates.ecsv")
        fresh = [{1: ("a|b\n1|2\n", False, [51546.1])}, {}, {3: ("a|b\n3|4\n", True, [51547.1])}]
        with patch.object(cli, "_ades_decam", side_effect=fresh), patch("hunt.orbit.available", return_value=False):
            cli.cmd_ades_link(args)
        result = next((self.root.parent / "ades_drafts").glob("*DRAFT*.members.json"))
        self.assertEqual(json.loads(result.read_text()), ["sample#1", "third#3"])

    def test_low_does_not_confirm(self):
        d = self.root / "decam_2000-01-03_field_c05"
        d.mkdir()
        t = self.c.copy()
        t["mjd_mid"], t["status"], t["mag"] = 51546., "low", 22.
        t.write(d / "candidates.ecsv")
        self.assertFalse(F.new_two_night(Table(rows=[look(verdict="inconclusive")]), {1: (2., 0.)}))

    def test_legacy_recovery_is_incomplete_on_site(self):
        Table(rows=[look(mpc_dup_other="none")]).write(self.d / F.OUT)
        fol = export._followups(self.d)
        self.assertIn("incomplete", export._lead_status("2000-01-02", 1, 20, fol, {}, [], [])[1])

    def test_followup_replacement_preserves_old_table(self):
        F._merge("sample", Table(rows=[look()]))
        old = (self.d / F.OUT).read_bytes()
        F._merge("sample", Table(rows=[look(verdict="inconclusive")]))
        self.assertEqual(next((self.d / "history").glob("*.ecsv")).read_bytes(), old)
        self.assertEqual(Table.read(self.d / F.OUT)["verdict"][0], "inconclusive")

    def test_far_recovery_excluded_from_duplicate_memory(self):
        t = Table(rows=[look(dt_days=3.)])
        self.assertEqual(len(F.sightings("sample", 1, t)[0]), 1)

    def test_conflict_blocks_automatic_draft(self):
        rows = Table(rows=[dict(run="sample", id=1, generation=provenance.generation(self.d))])
        self.assertFalse(provenance.link_conflict(self.root, rows))
        Table(rows=[look(mpc_dup_other="prior")]).write(self.d / F.OUT)
        self.assertTrue(provenance.link_conflict(self.root, rows))
        rows["id"] = 2
        self.assertFalse(provenance.link_conflict(self.root, rows))
        (self.d / "exposures.json").write_text("[]")
        self.assertTrue(provenance.link_conflict(self.root, rows))
