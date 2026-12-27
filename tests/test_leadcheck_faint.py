"""Extra searches for the lead checker (scripts/leadcheck_faint.py): only safe, offline, archived test searches."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import leadcheck_faint as F         # noqa: E402

from hunt import leadcheck as L     # noqa: E402


def _real(night, ccd, vmax=60.0):
    return dict(night=night, ra=1.0, dec=2.0, ccdnum=ccd, maglim_median=24.0, proposal="P", _proposal="P", _dir=Path(f"/x/{night}_c{ccd}"),
                settings=dict(cmd="decam-batch", vmin_arcsec_h=6.0 if vmax > 10 else 1.0, vmax_arcsec_h=vmax))


class TestFaint(unittest.TestCase):
    def test_tasks(self):
        q = F.tasks([_real("2019-07-08", c) for c in (27, 28, 29)] + [_real("2019-08-31", 28, 6.0)], 2)
        self.assertEqual(len(q), 6)                             # 2 detectors + 1, fakes and shuffled each
        self.assertEqual({t["night"] for t in q[:4]}, {"2019-07-08", "2019-08-31"})
        for t in q:
            self.assertTrue({"--offline", "--prototype", "--no-mpc-check", "--no-dot-check"} <= set(t["args"]))
            self.assertIn(L.EXTRA, t["final"])
            self.assertFalse(t["final"].endswith("_inj300"))    # else the depth table would read them
            self.assertEqual("--inject" in t["args"], t["kind"] == "fakes")
        self.assertIn("--inject-trailed", next(t for t in q if t["kind"] == "fakes" and "07-08" in t["night"])["args"])

    def test_night_searches_find_their_image_list(self):
        i = _real("2021-05-01", 28)
        i["settings"]["cmd"] = "decam-night"
        self.assertEqual(F.proposal(i, lambda t: t["proposal"] == "P"), "P")
        self.assertIsNone(F.proposal(i, lambda t: t["proposal"] is None))
        self.assertIs(F.proposal(i, lambda t: False), False)

    def test_waits_for_real_work(self):
        from unittest import mock
        with mock.patch.object(F, "paused", lambda: None), mock.patch.object(F, "holder", lambda: None):
            self.assertTrue(F.free([dict(status="done")]))
            self.assertFalse(F.free([dict(status="queued")]))
        with mock.patch.object(F, "paused", lambda: None), mock.patch.object(F, "holder", lambda: dict(what="x")):
            self.assertFalse(F.free([]))


if __name__ == "__main__":
    unittest.main()
