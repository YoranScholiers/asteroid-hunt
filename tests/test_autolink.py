"""Automatic linking: archived (prototype) runs are never linked or notified; ades-link gets whole run names."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from astropy.table import Table

from hunt import autopilot, link


def _run(root, name, night, archived=False):
    d = root / "runs" / name
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps(dict(survey="decam", night=night, settings={})))
    ids = [1, 5, 6, 7, 8]     # the leads the links below name (links act on members' CURRENT rows, 2026-12-22)
    Table(dict(id=ids, status=["PASS"] * 5, known=[""] * 5, lh=[30.0] * 5, mag=[23.0] * 5, mjd_mid=[58727.0] * 5,
               ra_mid=[348.0] * 5, dec_mid=[-6.0] * 5, ra_rate=[0.001] * 5, dec_rate=[0.0] * 5)).write(d / "candidates.ecsv")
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

    def test_earth_rotation_does_not_hide_the_next_night(self):
        """2027-01-01: a night's speed includes the Earth's rotation, so a straight line missed 6 of 9 pairs of October 2025."""
        def nights(dv=0.0, names=("", "")):
            rows = dict(run=["a", "b"], mjd_mid=[60959.20, 60961.23], ra_mid=[20.0, 20.0], dec_mid=[-5.0, -5.0], ra_rate=[-31.3, -31.0 + dv],
                        dec_rate=[-9.0, -8.9], mag=[23.0, 23.1], primary=[True, True], known=list(names))
            t = Table(rows)
            (P, V), h = link.rotation(t), 2.03 * 24                     # an asteroid at 1.1 AU, as seen from Chile
            x = -31.15 * h - (P[1] - P[0])[0] / 1.1, -8.95 * h - (P[1] - P[0])[1] / 1.1
            t["ra_mid"][1] += x[0] / 3600 / np.cos(np.radians(5.0))
            t["dec_mid"][1] += x[1] / 3600
            t["ra_rate"] -= V[:, 0] / 1.1
            t["dec_rate"] -= V[:, 1] / 1.1
            return t
        self.assertEqual(len(link.link(nights(), method="straight")), 0)
        p, = link.link(nights())
        self.assertLess(p["sep_arcsec"], 3)
        self.assertEqual(len(link.link(nights(names=("2008 AA1", "")))), 1)
        self.assertEqual(len(link.link(nights(names=("2008 AA1", "2009 BB2")))), 0)
        self.assertEqual(len(link.link(nights(names=("2008 AA1", "222266 (2008 AA1)")))), 1)      # one asteroid, two spellings
        self.assertEqual(len(link.link(nights(dv=6.0))), 0)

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
            # a run that searched two reductions of the same exposure: its links wait for the redo
            (root / "runs" / "decam_a_c28_mba" / "exposures.json").write_text(json.dumps([{"date": "x"}, {"date": "x"}]))
            Table(rows).write(root / "links" / "links.ecsv", overwrite=True)
            with mock.patch.object(autopilot, "DATA", root):
                self.assertEqual(autopilot._new_links({}), [])
        key = "decam_b_c28#22+multi_2019-08-31+1n_348.7_-6.0_c28#326"
        self.assertEqual(autopilot.link_members(key),
                         ["decam_b_c28#22", "multi_2019-08-31+1n_348.7_-6.0_c28#326"])


    def test_one_message_for_many_links(self):
        links = [("decam_2019-07-06_308.8_-19.2_c29_mba#5+decam_2019-07-07_308.8_-19.2_c29_mba#6", 2, 22.5, 28.9),
                 ("decam_2019-07-06_308.8_-19.2_c40_mba#22+decam_2019-07-07_308.8_-19.2_c40_mba#6", 2, 23.4, 27.3)]
        m = autopilot._links_message(links, True)
        self.assertIn("2 unknown objects", m)
        self.assertNotIn("2019-07-06_308.8_-19.2", m)
        self.assertNotIn("#", m)                       # no candidate ids in the grouped message
        self.assertNotIn("c29_mba#5", autopilot._links_message(links[:1], True))


if __name__ == "__main__":
    unittest.main()


class TestBudgetCache(unittest.TestCase):
    """Only nights that still need archive files count against the daily night budget (user, 2026-12-15)."""
    def test_needs_download(self):
        from hunt import decam
        row = dict(night="2019-08-31", proposal="P", ra=1.0, dec=2.0)
        ex = [dict(filter="g", exptime=90)] * 10 + [dict(filter="r", exptime=90)]
        with mock.patch.object(decam, "query_cached", return_value=True), \
                mock.patch.object(decam, "find_exposures", return_value=ex), \
                mock.patch.object(decam, "usable", side_effect=lambda e, v, log=None: e):
            with mock.patch.object(decam, "missing_files", return_value=0) as mf:
                self.assertFalse(autopilot._needs_download(row, "28,35"))
                self.assertEqual(len(mf.call_args_list[0].args[0]), 10)     # the most common filter only
            with mock.patch.object(decam, "missing_files", side_effect=lambda e, k: k == 35):
                self.assertTrue(autopilot._needs_download(row, "28,35"))
            self.assertTrue(autopilot._needs_download(row, "all"))
        with mock.patch.object(decam, "query_cached", return_value=False):
            self.assertTrue(autopilot._needs_download(row, "28"))
        with mock.patch.object(decam, "query_cached", side_effect=OSError):
            self.assertTrue(autopilot._needs_download(row, "28"))           # unsure -> counts


class TestNotMeasurable(unittest.TestCase):
    """An ADES draft that one night is too faint for is an answer, not an alarm (user, 2026-12-15)."""
    def test_no_push_for_not_measurable(self):
        pushed, digested = [], []
        jobs = [dict(id="j1", cmd="ades-link", status="failed", rc=4, label="[autopilot] ADES draft + orbit",
                     started=1.0, ended=2.0, log="jobs/j1.log"),
                dict(id="j2", cmd="ades-link", status="failed", rc=1, label="[autopilot] ADES draft + orbit",
                     started=1.0, ended=2.0, log="jobs/j2.log")]
        with mock.patch.object(autopilot, "notify", lambda cfg, t, m, log, p=None: pushed.append(t)), \
                mock.patch.object(autopilot, "digest", lambda m, k, log: digested.append(m)), \
                mock.patch.object(autopilot, "_job_summary", lambda j: ""):
            autopilot.notify_jobs({}, {"notify_jobs_since": 0}, jobs, log=lambda m: None)
        self.assertEqual(len(pushed), 1)              # only the real failure (rc 1)
        self.assertEqual(len(digested), 1)
        self.assertIn("too faint", digested[0])
