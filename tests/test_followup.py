import json
import unittest
from unittest import mock

import numpy as np

from helpers import TempCase


class TestFollowup(TempCase):
    def setUp(self):
        super().setUp()
        self.runs = self.tmp

    def test_merge_replaces_same_rows_keeps_others(self):
        from astropy.table import Table
        from hunt import followup as F
        (self.runs / "r").mkdir()
        with mock.patch.object(F, "RUNS", self.runs):
            F._merge("r", Table(dict(id=[1, 2], night=["n1", "n1"], filter=["g", "g"], verdict=["not seen", "x"])))
            t = F._merge("r", Table(dict(id=[1, 1], night=["n1", "n1"], filter=["g", "r"],
                                         verdict=["recovered", "recovered"])))
        got = {(int(r["id"]), str(r["filter"])): str(r["verdict"]) for r in t}
        self.assertEqual(got, {(1, "g"): "recovered", (1, "r"): "recovered", (2, "g"): "x"})

    def test_needs_auto(self):
        from hunt import followup as F
        d = self.runs / "decam_2019-08-31_348.7_-6.0_c28_mba"
        d.mkdir()
        (d / "run.json").write_text(json.dumps(dict(mpc_check=dict(jpl_ok=True, cnd_ok=True))))
        (d / "mpc_check.ecsv").write_text("")
        with mock.patch.object(F, "RUNS", self.runs), mock.patch.object(F, "_leads", return_value=[("r", "lead")]):
            self.assertTrue(F.needs_auto(d))
            (d / "run.json").write_text(json.dumps(dict(mpc_check=dict(jpl_ok=False, cnd_ok=True))))
            self.assertFalse(F.needs_auto(d))          # identity check incomplete: wait for the retry
            (d / "run.json").write_text(json.dumps(dict(followup_auto=dict(time="x"))))
            self.assertFalse(F.needs_auto(d))          # done already
            inj = self.runs / "decam_x_c28_inj_inj300"
            inj.mkdir()
            self.assertFalse(F.needs_auto(inj))

    def test_new_two_night_excludes_identified(self):
        from astropy.table import Table
        from hunt import followup as F
        t = Table(dict(id=[1, 2, 3, 4], kind=["lead", "lead", "lead", "known"], night=["n"] * 4, ccd=[27] * 4,
                       verdict=["recovered", "recovered", "not seen", "recovered"],
                       ra_rec=[1.0] * 4, dec_rec=[1.0] * 4, mjd_rec=[1.0] * 4,
                       mpc_dup_other=["", "K19R00X", "", ""]))
        with mock.patch.object(F, "other_night_match", return_value=None):
            self.assertEqual(F.new_two_night(t), {1: ["n"]})
        with mock.patch.object(F, "other_night_match", return_value=("run", 11, "REPORTED")):
            self.assertEqual(F.new_two_night(t), {})

    def test_one_control_per_known_object(self):
        """2019-08-31: 14 KNOWN rows were 4 objects (faint copies at nearby trial speeds); keep the brightest."""
        from astropy.table import Table
        from hunt import followup as F
        c = Table(dict(id=[1, 24, 11, 4, 107, 5, 9], mag=[19.64, 22.98, 22.2, 20.76, 23.74, 20.93, 22.0],
                       status=["KNOWN"] * 6 + ["PASS"],
                       known=["2005 YE24", "2005 YE24", "2005 YE24 ", "2015 TL436", "2015 TL436", "(2019 RE65)", ""],
                       jpl_match=["224599", "", "", "", "", "", ""]))
        got = F._one_control_each([(r, "known" if r["status"] == "KNOWN" else "lead") for r in c])
        self.assertEqual(sorted(int(r["id"]) for r, _ in got), [1, 4, 5, 9])

    def test_control_score_counts_objects_not_copies(self):
        """The 31 Aug follow-up table: 11 known rows, 2 objects, both recovered via their brightest row."""
        from astropy.table import Table
        from hunt import followup as F
        ids = [4, 40, 107, 396, 397, 1, 24, 34, 398, 399, 400]
        names = ["2015 TL436"] * 5 + ["2005 YE24"] * 6
        mags = [20.76, 23.46, 23.74, 24.11, 24.24, 19.64, 22.98, 23.30, 24.15, 24.32, 24.39]
        v = ["recovered", "not seen", "recovered", "inconclusive", "inconclusive", "recovered", "not seen",
             "inconclusive", "inconclusive", "inconclusive", "inconclusive"]
        t = Table(dict(id=ids, kind=["known"] * 11, known=names, mag_disc=mags, verdict=v))
        self.assertEqual(F.control_score(t), [2, 2])
        t["verdict"][0] = "not seen"            # TL436's own row missed: #107 picking up its light must not count
        self.assertEqual(F.control_score(t), [1, 2])
        t["verdict"][:5] = "off CCD"            # not looked at: not a measured control
        self.assertEqual(F.control_score(t), [1, 1])
        self.assertIsNone(F.control_score(t[t["known"] == "x"]))

    def test_dup_value_survives_ecsv_round_trip(self):
        """'checked, nothing found' must not turn into 'reported by others' after write + read (masked '--')."""
        import numpy as np
        from astropy.table import Table, vstack
        from hunt import followup as F
        t = Table(dict(id=[1, 2], mpc_dup_other=np.array([F.NO_DUP, "K19R00A"], dtype="U60")))
        p = self.tmp / "t.ecsv"
        t.write(p, overwrite=True)
        t = Table.read(p)
        self.assertEqual([F.dup_of(r) for r in t], [F.NO_DUP, "K19R00A"])
        t = vstack([t, Table(dict(id=[3]))], join_type="outer")          # a row merged in after the check
        self.assertEqual(F.dup_of(t[2]), F.NOT_CHECKED)
        t.write(p, overwrite=True)
        self.assertEqual([F.dup_of(r) for r in Table.read(p)], [F.NO_DUP, "K19R00A", F.NOT_CHECKED])
        old = Table(dict(id=[1], mpc_dup_other=[""]))                        # tables written before NO_DUP
        old.write(p, overwrite=True)
        self.assertEqual(F.dup_of(Table.read(p)[0]), F.NOT_CHECKED)         # checked again, never 'reported'
        self.assertEqual(F.dup_of(Table(dict(id=[1]))[0]), F.NOT_CHECKED)

    def test_mpc_other_night_widens_a_narrow_column(self):
        """A table read back with only '?' has a 1-character column: 'none' must not become 'n'."""
        import numpy as np
        from astropy.table import Table
        from hunt import followup as F
        t = Table(dict(id=[1], kind=["lead"], ra_rec=[np.nan], mpc_dup_other=np.array(["?"])))
        (self.runs / "r").mkdir(parents=True, exist_ok=True)
        (self.runs / "r" / "run.json").write_text(json.dumps({"night": "2019-08-31", "ccdnum": 28}))
        Table(dict(id=[1])).write(self.runs / "r" / "candidates.ecsv", overwrite=True)
        with mock.patch.object(F, "lead_rates", return_value={}), mock.patch.object(F, "RUNS", self.runs):
            t = F.mpc_other_night("r", t, log=lambda *a: None)
        self.assertEqual(t["mpc_dup_other"].dtype, np.dtype("U60"))


if __name__ == "__main__":
    unittest.main()


class TestAlertMemory(unittest.TestCase):
    """2026-12-18: a re-searched field renumbered its leads; the same objects were alerted again, from both nights."""
    def test_same_object_other_number(self):
        from hunt import followup as F
        a = [dict(mjd=58727.10, ra=348.70, dec=-6.0)]
        rate = (-36.0, 0.0)                                   # "/h on the sky
        later = dict(mjd=58727.20, ra=348.70 + (-36.0 * 2.4) / 3600 / np.cos(np.radians(-6.0)), dec=-6.0)
        mem = [("old#1", [later])]
        self.assertEqual(F.seen_before(a, rate, mem), "old#1")
        self.assertIsNone(F.seen_before(a, (0.0, 0.0), mem))  # a static source there is not that object
        self.assertIsNone(F.seen_before([dict(a[0], mjd=58729.1)], rate, mem))   # other night: no match

    def test_remember_and_reload(self):
        import tempfile
        from pathlib import Path
        from unittest import mock
        from hunt import followup as F
        with tempfile.TemporaryDirectory() as d, mock.patch.object(F, "ALERTED", Path(d) / "a.json"), \
                mock.patch.object(F, "ADES_DIR", Path(d)):
            (Path(d) / "trk1_x.psv").write_text("permID |trkSub |obsTime |ra |dec\n|trk1 |2019-09-01T03:00:00Z |"
                                                "348.7 |-6.0\n")
            mem = F.alert_memory()
            F.remember([dict(mjd=1.0, ra=2.0, dec=3.0)], "r#5", mem)
            labels = [m[0] for m in F.alert_memory()]
        self.assertIn("r#5", labels)


class TestExistingDraft(unittest.TestCase):
    def test_draft_of_same_object_is_found(self):
        import tempfile
        from pathlib import Path
        from unittest import mock
        from hunt import followup as F
        with tempfile.TemporaryDirectory() as d, mock.patch.object(F, "ADES_DIR", Path(d)), \
                mock.patch.object(F, "sightings", lambda run, cid, t: ([dict(mjd=58727.125, ra=348.7, dec=-6.0)],
                                                                        (0.0, 0.0))):
            self.assertIsNone(F.existing_draft(["decam_x_c28#5"]))
            (Path(d) / "trk9_2019-08-31.psv").write_text("permID |trkSub |obsTime |ra |dec\n|trk9 |"
                                                        "2019-09-01T03:00:00Z |348.7 |-6.0\n")
            self.assertEqual(F.existing_draft(["decam_x_c28#5"]), "trk9")
            # a draft of two nights that shares only one sighting with a link is another combination: not "the same object"
            (Path(d) / "trk9_2019-08-31.psv").write_text("permID |trkSub |obsTime |ra |dec\n|trk9 |2019-09-01T03:00:00Z |348.7 |"
                                                        "-6.0\n|trk9 |2019-09-02T03:00:00Z |348.5 |-6.0\n")
            where = {5: (58727.125, 348.7), 6: (58728.125, 348.4), 7: (58728.125, 348.5)}
            with mock.patch.object(F, "sightings", lambda run, cid, t: ([dict(mjd=where[cid][0], ra=where[cid][1], dec=-6.0)], (0.0, 0.0))):
                self.assertIsNone(F.existing_draft(["decam_x_c28#5", "decam_y_c28#6"]))
                self.assertEqual(F.existing_draft(["decam_x_c28#5", "decam_y_c28#7"]), "trk9")
