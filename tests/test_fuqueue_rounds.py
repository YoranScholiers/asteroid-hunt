"""Follow-up queue: candidate fingerprint, stale runs, failed pieces, rounds (2026-12-21 review of branch phase3a).
Everything here is synthetic and offline."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from astropy.table import Table

from hunt import autopilot as A, followup as F, fuqueue as Q, provenance


class QueueBase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "runs"
        self.root.mkdir()
        self.d = self.root / "sample"
        self.d.mkdir()
        (self.d / "run.json").write_text(json.dumps(dict(night="2000-01-02", ra=0., dec=0., ccdnum=5, filter="g")))
        (self.d / "exposures.json").write_text('[{"filter":"g"}]')
        Table(rows=[dict(id=1, status="PASS", known="", ra_mid=0., dec_mid=0., mjd_mid=51545.123456789,
                         ra_rate=2.1, dec_rate=-0.3),
                    dict(id=2, status="PASS", known="", ra_mid=0.01, dec_mid=0., mjd_mid=51545.2,
                         ra_rate=20., dec_rate=1.)]).write(self.d / "candidates.ecsv")
        self.digests = []
        for mod, key, val in [(F, "RUNS", self.root), (Q, "DIR", self.root), (Q, "QUEUE", self.root / "queue.json"),
                              (A, "digest", lambda line, kind="job", log=print: self.digests.append(line))]:
            p = patch.object(mod, key, val)
            p.start()
            self.addCleanup(p.stop)

    def queue(self):
        return json.loads(Q.QUEUE.read_text())

    def statuses(self):
        return [(i["type"], i["status"]) for i in self.queue()["items"]]

    def annotate(self):
        """What mpc.check_run does: same candidates, rewritten status/identity columns with other dtypes."""
        t = Table.read(self.d / "candidates.ecsv")
        t["status"] = t["status"].astype("U12")
        t["status"][0] = "KNOWN"
        t["known"] = ["2000 AB1", ""]
        t["mpc_dup"] = [0, 1]
        t["jpl_match"] = ["2000 AB1", ""]
        t["jpl_possible"] = ["", ""]
        t.write(self.d / "candidates.ecsv", overwrite=True)

    def change_track(self):
        t = Table.read(self.d / "candidates.ecsv")
        t["ra_rate"][0] = 2.2
        t.write(self.d / "candidates.ecsv", overwrite=True)


class Fingerprint(QueueBase):
    def test_annotations_and_round_trip_keep_it(self):
        g = provenance.generation(self.d)
        self.annotate()
        self.assertEqual(provenance.generation(self.d), g)
        Table.read(self.d / "candidates.ecsv")[::-1].write(self.d / "candidates.ecsv", overwrite=True)  # row order
        self.assertEqual(provenance.generation(self.d), g)

    def test_track_id_or_exposures_change_it(self):
        g = provenance.generation(self.d)
        self.change_track()
        g2 = provenance.generation(self.d)
        self.assertNotEqual(g2, g)
        t = Table.read(self.d / "candidates.ecsv")
        t["id"][1] = 3
        t.write(self.d / "candidates.ecsv", overwrite=True)
        self.assertNotEqual(provenance.generation(self.d), g2)
        g3 = provenance.generation(self.d)
        (self.d / "exposures.json").write_text("[]")
        self.assertNotEqual(provenance.generation(self.d), g3)

    def test_old_and_empty_tables(self):
        Table(rows=[dict(id=1, ra=0., dec=0.)]).write(self.d / "candidates.ecsv", overwrite=True)  # no track columns
        g = provenance.generation(self.d)
        Table(names=["id", "ra_mid"], dtype=[int, float]).write(self.d / "candidates.ecsv", overwrite=True)
        self.assertNotEqual(provenance.generation(self.d), g)
        (self.d / "candidates.ecsv").unlink()
        provenance.generation(self.d)


class Stale(QueueBase):
    def test_identity_check_rewrite_does_not_block(self):         # A1
        Q.enqueue_run("sample")
        self.annotate()
        with patch.object(Q, "_do", return_value=[]), patch.object(Q, "_finish_stage") as fin:
            Q.run_next()
        fin.assert_called_once()
        self.assertEqual(self.statuses(), [("plan", "done"), ("finish", "done")])

    def test_changed_candidates_stop_then_new_round(self):
        Q.enqueue_run("sample")
        with patch.object(Q, "_do", return_value=[dict(type="group", run="sample", stage="A", night="n", filter="g",
                                                       ccd=5, ids=[1]) for _ in range(2)]), \
                patch.object(Q, "_finish_stage"):
            Q.run_next()
        self.change_track()
        with patch.object(Q, "_do") as do, patch.object(Q, "_finish_stage") as fin:
            self.assertEqual(Q.run_next()["status"], "stale")      # no exception: not a failed job
            self.assertIsNone(Q.run_next())                       # the other piece is stale too, not run
            do.assert_not_called()
            fin.assert_not_called()
        self.assertEqual(self.statuses(), [("plan", "done"), ("group", "stale"), ("group", "stale")])
        self.assertEqual(self.queue()["runs"]["sample"]["state"], "stale")
        self.assertEqual(len(self.digests), 1)
        self.assertTrue(Q.enqueue_run("sample", log=lambda *a: None))          # new round
        self.assertFalse(Q.enqueue_run("sample", log=lambda *a: None))         # not twice
        self.assertEqual(self.statuses()[-1], ("plan", "queued"))
        self.assertEqual(len(self.digests), 1)

    def test_changed_while_waiting_enqueue_replans(self):
        """After a revet the autopilot enqueues the run again before any of its pieces ran."""
        Q.enqueue_run("sample")
        self.change_track()
        self.assertTrue(Q.enqueue_run("sample", log=lambda *a: None))
        self.assertEqual(self.statuses(), [("plan", "stale"), ("plan", "queued")])
        self.assertEqual(len(self.digests), 1)

    def test_retry_refuses_changed_candidates(self):
        Q.enqueue_run("sample")
        with Q._locked() as q:
            q["items"][0].update(status="failed", attempts=2)
        self.change_track()
        with self.assertRaisesRegex(ValueError, "candidate list changed"):
            Q.retry(self.queue()["items"][0]["key"], log=lambda *a: None)


if __name__ == "__main__":
    unittest.main()
