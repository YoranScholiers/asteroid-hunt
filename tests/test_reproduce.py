"""The public example (hunt/reproduce.py): the comparison says DIFF when something differs, and the example stays complete."""
import copy
import json
import unittest


class TestCompare(unittest.TestCase):
    def setUp(self):
        from hunt import reproduce as R
        self.R = R
        self.cfg = json.loads((R.EXAMPLE / "expected.json").read_text())
        self.got = dict(images=dict(self.cfg["images"]), scrambled=self.cfg["scrambled"], fakes=dict(self.cfg["fakes"]),
                        tracks=[dict(copy.deepcopy(o), id=i) for i, o in enumerate(self.cfg["objects"], 1)],
                        positions={i: copy.deepcopy(o["positions"]) for i, o in enumerate(self.cfg["objects"], 1)})

    def bad(self, device="cuda"):
        return [line for ok, line in self.R.compare(self.cfg, self.got, device) if not ok]

    def test_our_own_result_is_the_same(self):
        self.assertEqual(self.bad(), [])

    def test_each_kind_of_difference_is_reported(self):
        g = self.got
        for what, change in (
                ("images:", lambda: g["images"].update({next(iter(g["images"])): ["x", "y"]})),
                ("NOT found", lambda: g["tracks"].pop()),
                ("score", lambda: g["tracks"][0].update(lh=g["tracks"][0]["lh"] * 1.05)),
                ("from ours", lambda: g["positions"][1][0].update(dec=g["positions"][1][0]["dec"] + 0.1 / 3600)),
                ("positions measured", lambda: g["positions"][1].pop()),
                ("other tracks", lambda: g["tracks"].append(dict(g["tracks"][0], id=99, dec_mid=2.0))),
                ("false alarms", lambda: g.update(scrambled=self.cfg["scrambled"] + 2)),
                ("found again", lambda: g["fakes"].update(found=g["fakes"]["found"] - 0.05))):
            with self.subTest(what):
                self.setUp()
                g = self.got
                change()
                bad = self.bad()
                self.assertEqual(len(bad), 1, bad)
                self.assertIn(what, bad[0])

    def test_same_tracks_when_the_name_services_are_down(self):
        """2026-12-28: SkyBoT and JPL were both down, the tracks were marked UNCHECKED and all five asteroids 'NOT found'."""
        import tempfile
        from pathlib import Path
        from astropy.table import Table
        row = dict(alias_of=0, known="", lh=20.0, mag=22.0, ra_mid=150.0, dec_mid=2.0, mjd_mid=57064.36, ra_rate=-30.0, dec_rate=5.0)
        with tempfile.TemporaryDirectory() as d:
            Table([dict(row, id=1, status="UNCHECKED"), dict(row, id=2, status="DUP", alias_of=1),
                   dict(row, id=3, status="low")]).write(Path(d) / "candidates.ecsv")
            self.assertEqual([t["id"] for t in self.R.tracks(Path(d))], [1])

    def test_track_is_matched_at_the_same_moment(self):
        """A repeat may describe the track at another mid-time: the motion between the two is taken along."""
        w = self.cfg["objects"][0]
        t = dict(w, id=1, mjd_mid=w["mjd_mid"] + 0.5 / 24, dec_mid=w["dec_mid"] + w["dec_rate"] * 0.5 / 3600,
                 ra_mid=w["ra_mid"] + w["ra_rate"] * 0.5 / 3600)
        self.assertIsNotNone(self.R.find(w, [t]))
        self.assertIsNone(self.R.find(w, [dict(t, mjd_mid=w["mjd_mid"])]))

    def test_example_is_public_safe_and_complete(self):
        """Only named, catalogued asteroids, each with JPL's position; every exposure has its fingerprint."""
        ex = json.loads((self.R.EXAMPLE / "exposures.json").read_text())
        self.assertEqual({e["name"] for e in ex}, set(self.cfg["images"]))
        self.assertEqual(len(self.cfg["objects"]), 5)
        for o in self.cfg["objects"]:
            self.assertTrue(o["name"])
            for p in o["positions"]:
                d = self.R.offset(p["ra"], p["dec"], p["jpl"]["ra"], p["jpl"]["dec"])
                self.assertLess(max(map(abs, d)), 1.0)


if __name__ == "__main__":
    unittest.main()
