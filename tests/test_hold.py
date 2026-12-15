"""Dashboard 'Needs you': items can be put on hold; they come back when the link changes (user, 2026-12-15)."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from astropy.table import Table

from hunt import dashboard as D


def _links(root, ids):
    (root / "links").mkdir(exist_ok=True)
    n = len(ids)
    Table(dict(link=[1] * n, n_nights=[2] * n, run=[f"decam_{k}_c28" for k in range(n)], id=ids, night=["2019-08-31"] * n,
               status=["PASS"] * n, mag=[23.0] * n, known=[""] * n)).write(root / "links" / "links.ecsv", overwrite=True)


class TestHold(unittest.TestCase):
    def test_hold_and_return(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            with mock.patch.object(D, "DATA", root), mock.patch.object(D, "SUBMITTED", root / "s.json"), \
                    mock.patch.object(D, "ON_HOLD", root / "on_hold.json"):
                _links(root, [5, 7])
                n = D.needs_you()
                self.assertEqual(len(n["links"]), 1)
                D.set_hold([n["links"][0]["key"]], True, "waiting for SARC")
                n = D.needs_you()
                self.assertEqual((len(n["links"]), len(n["on_hold"])), (0, 1))
                self.assertEqual(n["on_hold"][0]["hold"]["reason"], "waiting for SARC")
                _links(root, [5, 7, 9])                        # a new sighting: back in the list
                n = D.needs_you()
                self.assertEqual((len(n["links"]), len(n["on_hold"])), (1, 0))
                D.set_hold([n["links"][0]["key"]], True)
                D.set_hold([n["links"][0]["key"]], False)        # "back to the list"
                self.assertEqual(len(D.needs_you()["links"]), 1)
                with self.assertRaises(ValueError):
                    D.set_hold("x", True)


if __name__ == "__main__":
    unittest.main()
