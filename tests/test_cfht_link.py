"""CFHT runs are linked too and get their own MPC station code (568) in the orbit-fit input."""
import inspect
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from hunt import link, orbit


class TestCfhtLink(unittest.TestCase):
    def test_default_surveys_include_cfht(self):
        d = inspect.signature(link.load_candidates).parameters["surveys"].default
        self.assertIn("cfht", d)
        self.assertIn("decam", d)

    def test_station_per_run(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            for name, survey in (("cfht_x", "cfht"), ("decam_x", "decam")):
                (root / name).mkdir()
                (root / name / "run.json").write_text(json.dumps({"survey": survey}))
            with mock.patch.object(orbit, "RUNS", root):
                self.assertEqual(orbit._station("cfht_x"), "568")
                self.assertEqual(orbit._station("decam_x"), "W84")
                self.assertEqual(orbit._station("missing"), "W84")

    def test_psv_uses_cfht_station(self):
        with mock.patch.object(orbit, "_track_points", return_value=[(58462.4, 132.8, 11.9), (58462.6, 132.7, 11.8)]), \
             mock.patch.object(orbit, "_band", return_value="i"), \
             mock.patch.object(orbit, "_station", return_value="568"):
            p = orbit.track_psv([("cfht_x", 1)], tsub="t")
        self.assertIn("mpcCode 568", p)
        self.assertNotIn("W84", p)
        self.assertIn("|568|", p.replace(" ", ""))


if __name__ == "__main__":
    unittest.main()
