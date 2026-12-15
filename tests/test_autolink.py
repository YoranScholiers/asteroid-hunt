"""Automatic linking: archived (prototype) runs are never linked or notified; ades-link gets whole run names."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from astropy.table import Table

from hunt import autopilot, link


def _run(root, name, night, archived=False):
    d = root / "runs" / name
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps(dict(survey="decam", night=night, settings={})))
    Table(dict(id=[1], status=["PASS"], known=[""], lh=[30.0], mag=[23.0], mjd_mid=[58727.0], ra_mid=[348.0],
               dec_mid=[-6.0], ra_rate=[0.001], dec_rate=[0.0])).write(d / "candidates.ecsv")
    if archived:
        (d / "ARCHIVED").write_text("archived (prototype)")


class TestAutoLink(unittest.TestCase):
    def test_archived_runs_skipped(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            _run(root, "decam_a_c28", "2019-08-31")
            _run(root, "decam_a_c28_fast", "2019-08-31", archived=True)
            with mock.patch.object(link, "RUNS", root / "runs"):
                runs = set(link.load_candidates()["run"])
                self.assertEqual(runs, {"decam_a_c28"})
                # asked for by name: still loaded (manual use)
                self.assertEqual(set(link.load_candidates(["decam_a_c28_fast"])["run"]), {"decam_a_c28_fast"})

    def test_new_links_and_members(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            (root / "links").mkdir()
            _run(root, "decam_b_c28", "2019-09-01")
            _run(root, "multi_2019-08-31+1n_c28", "2019-08-31", archived=True)
            _run(root, "decam_a_c28_mba", "2019-08-31")
            rows = dict(link=[1, 1, 2, 2], run=["decam_b_c28", "multi_2019-08-31+1n_c28", "decam_b_c28",
                                                 "decam_a_c28_mba"],
                        id=[5, 7, 6, 8], known=["", "", "", ""], status=["PASS"] * 4, n_nights=[2] * 4,
                        mag=[24.0] * 4, ra_rate=[0.001] * 4, dec_rate=[0.0] * 4)
            Table(rows).write(root / "links" / "links.ecsv")
            with mock.patch.object(autopilot, "DATA", root):
                out = autopilot._new_links({})
            self.assertEqual([o[0] for o in out], ["decam_a_c28_mba#8+decam_b_c28#6"])   # link 1 has an archived run
        key = "decam_b_c28#22+multi_2019-08-31+1n_348.7_-6.0_c28#326"
        self.assertEqual(autopilot.link_members(key),
                         ["decam_b_c28#22", "multi_2019-08-31+1n_348.7_-6.0_c28#326"])


if __name__ == "__main__":
    unittest.main()
