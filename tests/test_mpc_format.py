"""MPC coordinates never show 60 seconds (2026-12-17: the MPC rejected 'Dec -01 24 60.00')."""
import unittest

from hunt import mpc


class TestSexagesimal(unittest.TestCase):
    def test_no_sixty_seconds(self):
        dec = -(1 + 25 / 60 - 0.001 / 3600)            # -01 24 59.999 -> must read -01 25 00.00
        ra = 15 * (1 + 20 / 60 - 0.0001 / 3600)        # 01 19 59.9999 h -> 01 20 00.000
        line = mpc.obs80("ah00004", 60962.05477, ra, dec, 23.8, "R", "W84")
        self.assertIn("01 20 00.000-01 25 00.00", line)
        self.assertEqual(mpc._sex(dec, False), "M01-25-00.0")
        self.assertEqual(mpc._sex(ra, True), "01-20-00.00")
        self.assertEqual(mpc._sex(360 - 1e-9, True), "00-00-00.00")

    def test_ordinary_values_unchanged(self):
        line = mpc.obs80("ah00004", 60962.05477, 15 * (1 + 19 / 60 + 20.9 / 3600), -(1 + 24 / 60 + 30.12 / 3600),
                         23.8, "R", "W84")
        self.assertIn("01 19 20.900-01 24 30.12", line)
        self.assertEqual(len(line), 80)


if __name__ == "__main__":
    unittest.main()
