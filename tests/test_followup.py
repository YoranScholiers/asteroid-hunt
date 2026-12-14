import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np


class TestFollowup(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.runs = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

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


if __name__ == "__main__":
    unittest.main()
