"""Plain-language job descriptions for the dashboard (hunt/jobwords.py)."""
import unittest

from hunt.jobwords import describe


class TestJobWords(unittest.TestCase):
    def test_ab_depth_test(self):
        j = dict(cmd="decam-run", label="[autopilot] [idle] cleaning A/B test: depth (drop) decam_x key=1",
                 args=["--night", "2019-07-08", "--ccd", "27", "--vmin-arcsec-h", "6.0", "--offline", "--prototype",
                       "--drop-noisy", "0.2", "--inject", "300", "--inject-mag", "21.6", "24.6"])
        a = describe(j)
        self.assertEqual(a["title"], "Depth test · cleaning compared: noisiest 20% of the exposures left out")
        self.assertEqual(a["detail"], "8 Jul 2019, detector 27, asteroid speeds")
        text = " ".join(a["notes"])
        self.assertIn("300 fake asteroids of brightness 21.6 to 24.6 mag", text)
        self.assertIn("noisiest exposures of the night (20% of them)", text)
        self.assertIn("idle-time test", text)

    def test_scramble_and_tno(self):
        a = describe(dict(cmd="decam-run", label="", args=["--night", "2019-09-01", "--ccd", "35",
                                                             "--vmin-arcsec-h", "1.0", "--scramble"]))
        self.assertTrue(a["title"].startswith("False-alarm test"))
        self.assertIn("distant-object speeds", a["detail"])

    def test_night(self):
        a = describe(dict(cmd="decam-night", label="", args=["--night", "2016-03-08", "--ccds", "28,35",
                                                               "--modes", "tno,mba"]))
        self.assertEqual(a["title"], "Search a whole night")
        self.assertEqual(a["detail"], "8 Mar 2016, detectors 28, 35, distant-object speeds + asteroid speeds")

    def test_followup_from_log(self):
        head = ("$ python -m hunt followup-next\nfollow-up item 000057: group decam_2019-07-06_308.8_-19.2_c28_mba\n"
                "== recovery for decam_2019-07-06_308.8_-19.2_c28_mba: 4 candidates, CCD 34, looking at 2019-07-08 VR\n")
        a = describe(dict(cmd="followup-next", label="[autopilot] follow-up item (78 waiting)", args=[]), head)
        self.assertEqual(a["title"], "Follow-up: look for leads on another night")
        self.assertEqual(a["detail"], "4 lead(s) from 6 Jul 2019, detector 28, asteroid speeds · looking on "
                                      "8 Jul 2019, detector 34, filter VR")
        a = describe(dict(cmd="followup-next", label="[autopilot] follow-up item (78 waiting)", args=[]))
        self.assertEqual(a["detail"], "78 pieces waiting")

    def test_unknown_command_falls_back(self):
        self.assertEqual(describe(dict(cmd="weird", args=["x"]))["title"], "weird")
        self.assertEqual(describe(dict(cmd="link", args=[]))["title"], "Link detections across nights")


if __name__ == "__main__":
    unittest.main()
