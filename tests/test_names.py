"""Lead/link names with '+' in run names (multi_<night>+1n_...): one shared helper, used everywhere (2026-12-18)."""
import pathlib
import re
import tempfile
import unittest

from hunt import names, marks

MULTI = "multi_2019-08-31+1n_348.7_-6.0_c28"


class TestNames(unittest.TestCase):
    def test_round_trip_with_plus_in_run_names(self):
        members = [("decam_b_c28", 22), (MULTI, 326), ("multi_x+2n_y_c27", 5)]
        key = names.join_members(members)
        self.assertEqual(sorted(names.parse_member(m) for m in names.split_members(key)), sorted(members))
        self.assertEqual(names.join_members(names.split_members(key)), key)

    def test_single_member_and_bad_input(self):
        self.assertEqual(names.split_members(f"{MULTI}#7"), [f"{MULTI}#7"])
        self.assertEqual(names.parse_member(f"{MULTI}#7"), (MULTI, 7))
        for bad in ("multi_2019-08-31", "a#1+b", "", "a#x"):
            with self.assertRaises(ValueError):
                names.split_members(bad) if "+" in bad or bad == "" else names.parse_member(bad)
        with self.assertRaises(ValueError):
            names.member("a#b", 1)

    def test_file_and_url_safe(self):
        self.assertEqual(names.safe_filename(f"{MULTI}#7 x/y"), f"{MULTI}#7_x_y")
        self.assertEqual(names.url_part(MULTI), "multi_2019-08-31%2B1n_348.7_-6.0_c28")

    def test_copies_of_one_asteroid(self):
        import numpy as np
        from hunt.names import asteroid_key as k, copies
        self.assertEqual(k("(2016 AG370)"), k("2016 AG370 "))
        self.assertEqual(k("515701 (2014 QD201)"), k("2014 QD201"))
        self.assertEqual(k("433 Eros (A898 PA)"), k("Eros"))
        rows = [(20, "(2016 AG370)", "KNOWN", 35.8), (46, "2016 AG370", "KNOWN", 13.3), (5, "", "PASS", 50.0), (6, "--", "PASS", 9.0),
                (7, "Eros", "REJECTED", 40.0), (8, "433 Eros (A898 PA)", "KNOWN", 12.0), (9, "2014 QD201", "REJECTED", 9.0)]
        line = lambda x, v: np.column_stack([x + v * np.arange(5.0), np.zeros(5)])
        path = {20: line(0, 10), 46: line(-60, 40), 7: line(0, 1), 8: line(0, 1)}
        self.assertEqual(copies(rows, path.get), {46: 20})    # crosses it halfway; 7 is stronger than the good track 8
        self.assertEqual(copies(rows, path.get, only={8}), {})
        self.assertEqual(copies(rows, {**path, 46: line(500, 10)}.get), {})                # same name, separate object
        self.assertEqual(copies(rows, {20: path[20]}.get), {})                             # path not kept

    def test_junk_members_with_plus(self):
        with tempfile.TemporaryDirectory() as d:
            (pathlib.Path(d) / MULTI).mkdir()
            (pathlib.Path(d) / MULTI / "notes.json").write_text('{"326": {"label": "%s"}}' % marks.JUNK)
            key = names.join_members([("decam_b_c28", 22), (MULTI, 326)])
            self.assertEqual(marks.junk_members(names.split_members(key), d), [f"{MULTI}#326"])

    def test_no_ad_hoc_member_splitting(self):
        """Member keys are only cut/joined in hunt/names.py (the 15 Dec crash came from a stray split('+'))."""
        bad = re.compile(r"""\.split\(["']\+["']|\.split\(["']#["']\)\[|partition\(["']#["']\)""")
        for f in (pathlib.Path(__file__).parent.parent / "hunt").glob("*.py"):
            if f.name != "names.py":
                self.assertFalse(bad.search(f.read_text()), f"{f.name}: use hunt.names instead of split('+'/'#')")


if __name__ == "__main__":
    unittest.main()
