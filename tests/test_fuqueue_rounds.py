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


def groups(n):
    return [dict(type="group", run="sample", stage="A", night=f"2000-01-0{3 + k}", filter="g", ccd=5, ids=[1])
            for k in range(n)]


class FailedPieces(QueueBase):
    def plan(self, n):
        Q.enqueue_run("sample", log=lambda *a: None)
        with patch.object(Q, "_do", return_value=groups(n)):
            Q.run_next(log=lambda *a: None)
        return [i["key"] for i in self.queue()["items"] if i["type"] == "group"]

    def drive(self, fail_keys, calls=8):
        fin, out = [], []

        def do(item, log):
            if item["key"] in fail_keys:
                raise RuntimeError("piece fails")
            return []
        with patch.object(Q, "_do", side_effect=do), \
                patch.object(Q, "_finish_stage", side_effect=lambda run, stage, log: fin.append(stage)):
            for _ in range(calls):
                try:
                    out.append(bool(Q.run_next(log=lambda *a: None)))
                except RuntimeError:
                    out.append("raised")
        return fin, out

    def test_failed_piece_does_not_block(self):                 # A2: the first piece fails, the last succeeds
        a, b = self.plan(2)
        fin, _ = self.drive({a})
        self.assertEqual(fin, ["A"])
        self.assertEqual(Q.failed_pieces(self.queue(), "sample"), 1)

    def test_last_piece_fails_for_good(self):
        a, b = self.plan(2)
        fin, out = self.drive({b})
        self.assertEqual(fin, ["A"])
        self.assertEqual([t for t, st in self.statuses()].count("finish"), 1)
        self.assertIn(("finish", "done"), self.statuses())

    def test_abandoned_running_item(self):
        a, = self.plan(1)
        with Q._locked() as q:
            next(i for i in q["items"] if i["key"] == a).update(status="running", attempts=2)
        submitted = []
        for _ in range(2):          # twice: still one finish
            Q.kick({"enabled": True}, {}, [], lambda *x: submitted.append(x), log=lambda *a: None, force=True)
        self.assertEqual([st for t, st in self.statuses() if t == "finish"], ["queued"])
        self.assertEqual(len(submitted), 2)
        fin, _ = self.drive(set(), calls=1)
        self.assertEqual(fin, ["A"])

    def test_failed_finish_stays_failed_then_retry(self):
        self.plan(1)
        with patch.object(Q, "_do", return_value=[]), \
                patch.object(Q, "_finish_stage", side_effect=RuntimeError("wrap-up fails")):
            for _ in range(3):
                try:
                    Q.run_next(log=lambda *a: None)
                except RuntimeError:
                    pass
        self.assertEqual([st for t, st in self.statuses() if t == "finish"], ["failed"])
        self.assertEqual(Q.failed_pieces(self.queue(), "sample"), 0)      # the wrap-up is not a 'left out' piece
        key = next(i["key"] for i in self.queue()["items"] if i["type"] == "finish")
        Q.retry(key, log=lambda *a: None)
        fin, _ = self.drive(set(), calls=1)
        self.assertEqual(fin, ["A"])

    def test_retry_after_done_finishes_again(self):
        a, b = self.plan(2)
        self.drive({a})
        with Q._locked() as q:
            q["runs"]["sample"]["state"] = "done"            # what _finish_stage does at the end
        Q.retry(a, log=lambda *a: None)
        fin, _ = self.drive(set(), calls=2)
        self.assertEqual(fin, ["A"])
        self.assertEqual(Q.failed_pieces(self.queue(), "sample"), 0)

    def test_wrap_up_waits_for_retried_piece(self):
        a, = self.plan(1)
        self.drive({a}, calls=2)                        # fails twice: wrap-up queued (not run yet)
        with Q._locked() as q:
            fin = next(i for i in q["items"] if i["type"] == "finish")
            fin.update(status="queued", attempts=0)
            next(i for i in q["items"] if i["key"] == a).update(status="queued", attempts=0)  # as if retried
        order = []
        with patch.object(Q, "_do", side_effect=lambda item, log: order.append(item["type"]) or []), \
                patch.object(Q, "_finish_stage", side_effect=lambda run, stage, log: order.append("finish")):
            while Q.run_next(log=lambda *a: None):
                pass
        self.assertEqual(order, ["group", "finish"])

    def test_warning_reaches_run_and_summary(self):
        a, b = self.plan(2)
        with patch.object(Q, "_do", side_effect=RuntimeError("x")), patch.object(Q, "_finish_stage"):
            for _ in range(4):
                try:
                    Q.run_next(log=lambda *a: None)
                except RuntimeError:
                    pass
        sent = []
        with patch.object(F, "summary", return_value=dict(new_checked=[], new_unchecked=[], identified_again=[],
                                                          controls=None, not_followed=[], taken=[])), \
                patch.object(F, "_notify", side_effect=lambda run, rec, log: sent.append(rec)):
            Q.run_next(log=lambda *a: None)
        self.assertEqual(sent[0]["failed_pieces"], 2)
        info = json.loads((self.d / "run.json").read_text())
        self.assertEqual(info["followup_auto"]["failed_pieces"], 2)
        with patch.object(A, "config", return_value={}), patch.object(A, "notify"):
            F._notify("sample", sent[0], lambda *a: None)
        self.assertIn("2 piece(s) failed twice", self.digests[-1])


if __name__ == "__main__":
    unittest.main()
