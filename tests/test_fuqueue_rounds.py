"""Follow-up queue: candidate fingerprint, stale runs, failed pieces, rounds (2026-12-21 review of branch phase3a).
Everything here is synthetic and offline."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from astropy.table import Table

from hunt import autopilot as A, followup as F, fuqueue as Q, provenance

SAVE = F.save_followup          # the real one (Alerts patches it out)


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
                patch.object(Q, "_finish_stage", side_effect=lambda run, stage, log, **k: fin.append(stage)):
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
                patch.object(Q, "_finish_stage", side_effect=lambda run, stage, log, **k: order.append("finish")):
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


class Rounds(QueueBase):
    plan, drive = FailedPieces.plan, FailedPieces.drive

    def test_old_round_failed_piece_does_not_block(self):       # A3
        a, b = self.plan(2)
        self.drive({a})
        with Q._locked() as q:
            q["runs"]["sample"]["state"] = "done"
        self.assertTrue(Q.enqueue_run("sample", log=lambda *a: None))
        with patch.object(Q, "_do", return_value=groups(1)):
            Q.run_next(log=lambda *a: None)
        fin, _ = self.drive(set(), calls=3)
        self.assertEqual(fin, ["A"])
        q = self.queue()
        self.assertEqual(Q.failed_pieces(q, "sample"), 0)
        self.assertEqual(q["runs"]["sample"]["round"], 2)
        new = [i for i in q["items"] if i.get("round") == 2]
        self.assertTrue(new and all(i["generation"] == q["runs"]["sample"]["generation"] for i in new))
        with self.assertRaisesRegex(ValueError, "earlier round"):
            Q.retry(a, log=lambda *a: None)

    def test_legacy_queue_without_rounds(self):
        legacy = dict(seq=4, runs={"sample": dict(state="A", added="2026-12-15T00:00:00Z"),
                                   "other": dict(state="done", added="2026-12-15T00:00:00Z")},
                      items=[dict(key="000001", type="plan", run="sample", stage="A", status="done", attempts=1),
                             dict(key="000002", type="group", run="sample", stage="A", night="2000-01-03",
                                  filter="g", ccd=5, ids=[1], status="queued", attempts=0),
                             dict(key="000003", type="plan", run="other", stage="A", status="done", attempts=1),
                             dict(key="000004", type="group", run="other", stage="A", night="2000-01-03",
                                  filter="g", ccd=5, ids=[1], status="failed", attempts=2, error="x")])
        Q.QUEUE.write_text(json.dumps(legacy))
        fin, _ = self.drive(set(), calls=2)
        self.assertEqual(fin, ["A"])                      # legacy items of the legacy run still finish it
        self.assertEqual(Q.failed_pieces(self.queue(), "other"), 1)
        Q.retry("000004", log=lambda *a: None)              # a legacy failed piece can still be retried
        self.assertEqual(self.queue()["runs"]["other"]["state"], "A")

    def test_round_replaced_while_a_piece_runs(self):
        self.plan(1)

        def do(item, log):                 # meanwhile a revet changed the run and the autopilot enqueued it again
            self.change_track()
            Q.enqueue_run("sample", log=lambda *a: None)
            return groups(3)
        with patch.object(Q, "_do", side_effect=do), patch.object(Q, "_finish_stage") as fin:
            Q.run_next(log=lambda *a: None)
        fin.assert_not_called()
        q = self.queue()
        self.assertEqual([(i["type"], i["status"], i.get("round")) for i in q["items"]],
                         [("plan", "done", 1), ("group", "stale", 1), ("plan", "queued", 2)])
        self.assertIn("nothing planned from it", q["items"][1]["note"])


LOOK = dict(id=1, night="2000-01-03", filter="g", dt_days=1., kind="lead", ccd=5, ra_rec=0., dec_rec=0.,
            mjd_rec=51546., mag=22., mag_cal=22., verdict="recovered", flux_ratio=1., control_p99=5., snr=8.)


class AlertsBase(QueueBase):
    def setUp(self):
        super().setUp()
        self.complete = False
        self.where = {1: 0., 2: 0., 3: 1.}         # leads 1 and 2: the same object; 3 another one
        self.pushes = []
        info = json.loads((self.d / "run.json").read_text())
        info["mpc_check"] = dict(jpl_ok=True, cnd_ok=True)
        (self.d / "run.json").write_text(json.dumps(info))
        t = Table.read(self.d / "candidates.ecsv")
        t["mpc_dup"] = ["0", "0"]
        t.add_row(dict(id=3, status="PASS", known="", ra_mid=1., dec_mid=0., mjd_mid=51545.2, ra_rate=2.,
                       dec_rate=0., mpc_dup="0"))
        t.write(self.d / "candidates.ecsv", overwrite=True)
        sights = lambda run, cid, t: ([dict(mjd=51545.2, ra=self.where[cid], dec=0.)], (2., 0.))
        for mod, key, val in [
                (F, "ALERTED", self.root / "alerted.json"), (F, "_leads", lambda *a, **k: [(dict(id=i), "lead")
                                                                                        for i in (1, 2, 3)]),
                (F, "own_reports", lambda run: {}), (F, "sightings", sights), (F, "disc_filter", lambda run: "g"),
                (F, "other_night_match", lambda *a, **k: None), (F, "lead_rates", lambda run: {}),
                (F, "fully_checked", lambda t, cid, *a, **k: cid in self.complete if isinstance(self.complete, set)
                                  else self.complete), (F, "_lead_alert", lambda *a: ("t", "x", None)),
                (F, "mpc_other_night", lambda run, t, log: t), (F, "save_followup", lambda *a: None),
                (F, "_colour_images", lambda *a: []), (A, "config", lambda: {}),
                (A, "notify", self.fake_notify)]:
            p = patch.object(mod, key, val)
            p.start()
            self.addCleanup(p.stop)
        Table(rows=[LOOK]).write(self.d / F.OUT)
        with Q._locked() as q:
            q["runs"]["sample"] = dict(state="B")

    ntfy_up = True

    def fake_notify(self, cfg, title, text, log, prio, **k):
        if not self.ntfy_up:
            return False
        self.pushes.append(prio)
        return True

    def finish(self, ids=(1,), notify_fails=False):
        with patch.object(F, "new_two_night", return_value={i: ["2000-01-03"] for i in ids}):
            if notify_fails:
                with patch.object(F, "_notify", side_effect=RuntimeError("ntfy down")):
                    with self.assertRaises(RuntimeError):
                        Q._finish_stage("sample", "B", lambda *a: None)
            else:
                Q._finish_stage("sample", "B", lambda *a: None)
        return json.loads((self.d / "run.json").read_text())["followup_auto"]


class Alerts(AlertsBase):
    def test_unchecked_remembered_then_one_checked_alert(self):     # A4
        rec = self.finish()
        self.assertEqual((rec["new_unchecked"], self.pushes), ([1], [A.HIGH]))
        rec = self.finish()                      # seen again, still unchecked: daily summary only
        self.assertEqual((rec["new_unchecked"], self.pushes), ([1], [A.HIGH]))
        self.assertIn("told before", self.digests[-1])
        self.complete = True
        rec = self.finish()                      # now fully checked: exactly one urgent alert
        self.assertEqual((rec["new_checked"], self.pushes), ([1], [A.HIGH, A.URGENT]))
        rec = self.finish()
        self.assertEqual((rec["new_checked"], rec["identified_again"], self.pushes),
                         ([1], [], [A.HIGH, A.URGENT]))
        self.assertNotIn("_memory", rec)                                 # positions never in run.json
        saved = json.loads(F.ALERTED.read_text())
        self.assertEqual([(e["label"], e["checked"]) for e in saved], [("sample#1", True)])

    def test_two_leads_of_one_object_one_alert(self):
        self.complete = True
        rec = self.finish(ids=(1, 2, 3))
        self.assertEqual(self.pushes, [A.URGENT, A.URGENT])               # lead 1 (= lead 2) and lead 3
        self.assertEqual(rec["identified_again"], ["#2 same object as sample#1"])

    def test_crash_between_summary_and_notify_does_not_lose_alert(self):
        self.complete = True
        self.finish(notify_fails=True)
        self.assertFalse(F.ALERTED.exists())
        rec = self.finish()                      # the retried wrap-up
        self.assertEqual((rec["new_checked"], self.pushes), ([1], [A.URGENT]))

    def test_crash_after_notify_does_not_repeat_or_rename(self):
        self.complete = True
        self.finish()
        with Q._locked() as q:                   # crash before the state was set: wrap-up retried
            q["runs"]["sample"]["state"] = "B"
        rec = self.finish()
        self.assertEqual((rec["new_checked"], rec["identified_again"], self.pushes), ([1], [], [A.URGENT]))

    def test_old_memory_entries_count_as_checked(self):
        F.ALERTED.write_text(json.dumps([dict(label="other#7", sightings=[dict(mjd=51545.2, ra=0., dec=0.)])]))
        rec = self.finish()
        self.assertEqual((rec["identified_again"], self.pushes), (["#1 same object as other#7"], []))

    def test_renumbered_lead_gets_its_own_alert(self):              # R1
        self.complete = True
        self.finish()                            # X = sample#1 at ra 0: alerted, fully checked
        self.where[1] = 5.                       # re-search: #1 is now another object Y
        self.complete = False
        rec = self.finish()
        self.assertEqual((rec["new_unchecked"], self.pushes), ([1], [A.URGENT, A.HIGH]))
        self.complete = True
        rec = self.finish()                      # Y fully checked: its own urgent alert, once
        self.assertEqual((rec["new_checked"], self.pushes), ([1], [A.URGENT, A.HIGH, A.URGENT]))
        self.finish()
        self.assertEqual(len(self.pushes), 3)
        saved = json.loads(F.ALERTED.read_text())
        self.assertEqual(sorted((e["sightings"][0]["ra"], e["checked"]) for e in saved), [(0., True), (5., True)])

    def test_new_round_during_wrap_up(self):                       # R2: stage B wrap-up of an old round
        Q.QUEUE.unlink()                         # a fresh queue: this run planned by enqueue_run
        Q.enqueue_run("sample", log=lambda *a: None)
        with Q._locked() as q:
            q["runs"]["sample"]["state"] = "B"
        real = F.summary

        def summary_then_new_round(*a):
            out = real(*a)
            self.change_track()
            Q.enqueue_run("sample", log=lambda *a: None)       # the autopilot after a revet
            return out
        self.complete = True
        with patch.object(F, "summary", side_effect=summary_then_new_round):
            rec = self.finish()
        q = self.queue()["runs"]["sample"]
        self.assertEqual((q["state"], q["round"]), ("A", 2))
        self.assertEqual(self.pushes, [])
        self.assertNotIn("new_checked", rec)                   # run.json not written by the old wrap-up
        self.assertFalse(F.ALERTED.exists())

    def test_new_round_during_stage_a_wrap_up(self):              # R2: no stage B plan into the new round
        Q.QUEUE.unlink()                         # a fresh queue: this run planned by enqueue_run
        Q.enqueue_run("sample", log=lambda *a: None)

        def new_then_round(*a):
            self.change_track()
            Q.enqueue_run("sample", log=lambda *a: None)
            return {1: ["2000-01-03"]}
        with patch.object(F, "new_two_night", side_effect=new_then_round):
            Q._finish_stage("sample", "A", lambda *a: None)
        q = self.queue()
        self.assertEqual(q["runs"]["sample"]["state"], "A")
        self.assertEqual([(i["type"], i.get("stage"), i["status"]) for i in q["items"]],
                         [("plan", "A", "stale"), ("plan", "A", "queued")])

    def test_old_piece_does_not_stop_new_round(self):              # R2: the stale path
        Q.QUEUE.unlink()                         # a fresh queue: this run planned by enqueue_run
        Q.enqueue_run("sample", log=lambda *a: None)
        with Q._locked() as q:
            old = q["items"][0]
            old.update(status="running", attempts=1)
            old = dict(old)
        self.change_track()
        Q.enqueue_run("sample", log=lambda *a: None)          # meanwhile: round 2
        self.assertEqual(Q._execute(old, lambda *a: None)["status"], "stale")
        q = self.queue()
        self.assertEqual((q["runs"]["sample"]["state"], q["items"][-1]["status"]), ("A", "queued"))

    def test_checked_lead_first_one_alert(self):                   # R3, both orders
        for checked in ({2}, {1}):
            with self.subTest(checked=checked):
                F.ALERTED.unlink(missing_ok=True)
                self.pushes.clear()
                self.complete = checked
                self.finish(ids=(1, 2))
                self.assertEqual(self.pushes, [A.URGENT])

    def test_no_memory_without_notification(self):                 # R4
        self.complete = True
        leads = lambda *a, fast=True, **k: [(dict(id=1), "lead")] if fast else []
        with patch.object(F, "_leads", leads), patch.object(F, "run_followup", lambda *a, **k: Table(rows=[LOOK])), \
                patch.object(F, "new_two_night", return_value={1: ["2000-01-03"]}):
            F.auto("sample", log=lambda *a: None, notify=False)
        self.assertFalse(F.ALERTED.exists())
        self.assertEqual(self.pushes, [])

    def test_failed_push_is_not_remembered(self):                  # R5
        self.complete = True
        self.ntfy_up = False
        self.finish()
        self.assertFalse(F.ALERTED.exists())
        self.assertIn("could NOT be sent", self.digests[-1])
        self.ntfy_up = True
        self.finish()                            # the next wrap-up sends it
        self.assertEqual(self.pushes, [A.URGENT])
        self.finish()
        self.assertEqual(self.pushes, [A.URGENT])


class WrapUpTable(AlertsBase):
    """The wrap-up's MPC check of recovery_followup.ecsv runs over the network for minutes; whatever it found must
    not overwrite a table written meanwhile by a newer round or by a piece (2026-12-22 review, issue 3)."""
    def setUp(self):
        super().setUp()
        p = patch.object(F, "save_followup", SAVE)
        p.start()
        self.addCleanup(p.stop)
        self.p = self.d / F.OUT
        Q.QUEUE.unlink()
        Q.enqueue_run("sample", log=lambda *a: None)
        with Q._locked() as q:
            q["runs"]["sample"]["state"] = "B"
        SAVE(self.p, Table.read(self.p))             # an earlier saved version: history/ already holds one copy
        self.history = sorted((self.d / "history").iterdir())
        self.complete = True

    @staticmethod
    def checked(t):
        t = t.copy()
        t["mpc_dup_other"] = [F.NO_DUP] * len(t)
        return t

    def test_new_round_and_table_during_lookup_keep_the_newer_table(self):
        def lookup_meanwhile_new_round(run, t, log):
            self.change_track()                                  # re-searched ...
            Q.enqueue_run("sample", log=lambda *a: None)         # ... a new round (takes the queue lock: not held)
            newer = Table(rows=[dict(LOOK, night="2000-01-01", snr=9.)])
            SAVE(self.p, newer)                                  # ... and its first piece wrote the table
            self.newer = self.p.read_bytes()
            return self.checked(t)
        with patch.object(F, "mpc_other_night", side_effect=lookup_meanwhile_new_round):
            rec = self.finish()
        self.assertEqual(self.p.read_bytes(), self.newer)        # the newer table is unchanged
        self.assertNotIn("mpc_dup_other", Table.read(self.p).colnames)
        q = self.queue()["runs"]["sample"]
        self.assertEqual((q["state"], q["round"]), ("A", 2))
        self.assertEqual(self.pushes, [])
        self.assertNotIn("new_checked", rec)
        now = sorted((self.d / "history").iterdir())
        self.assertTrue(set(self.history) <= set(now))           # history kept, nothing of the old wrap-up added
        for h in self.history:
            self.assertTrue(h.exists())

    def test_new_round_only_during_lookup(self):
        before = self.p.read_bytes()

        def lookup_meanwhile_new_round(run, t, log):
            with Q._locked() as q:                                # e.g. 'Add to follow-up' pressed again
                q["runs"]["sample"]["round"] += 1
            return self.checked(t)
        with patch.object(F, "mpc_other_night", side_effect=lookup_meanwhile_new_round):
            self.finish()
        self.assertEqual(self.p.read_bytes(), before)
        self.assertEqual(self.pushes, [])

    def test_piece_merge_during_lookup_is_checked_again(self):
        calls = []

        def lookup(run, t, log):
            calls.append(len(t))
            if len(calls) == 1:                                   # a piece of the same round merges a row meanwhile
                F._merge("sample", Table(rows=[dict(LOOK, night="2000-01-01", snr=9.)]))   # (table lock: not held)
            return self.checked(t)
        with patch.object(F, "mpc_other_night", side_effect=lookup):
            self.finish()
        self.assertEqual(calls, [1, 2])
        t = Table.read(self.p)
        self.assertEqual(sorted(t["night"]), ["2000-01-01", "2000-01-03"])   # the piece's row is kept ...
        self.assertTrue(all(v == F.NO_DUP for v in t["mpc_dup_other"]))       # ... and checked too

    def test_unchanged_table_is_saved_as_before(self):
        with patch.object(F, "mpc_other_night", side_effect=lambda run, t, log: self.checked(t)):
            self.finish()
        self.assertEqual(list(Table.read(self.p)["mpc_dup_other"]), [F.NO_DUP])
        self.assertEqual(len(list((self.d / "history").iterdir())), len(self.history))   # same content kept once

    def test_merge_waits_for_the_table_lock(self):
        import threading
        done = threading.Event()
        with F.table_lock(self.p):
            th = threading.Thread(target=lambda: (F._merge("sample", Table(rows=[dict(LOOK, night="2000-01-01")])),
                                                  done.set()))
            th.start()
            self.assertFalse(done.wait(0.5))
        th.join(5)
        self.assertTrue(done.is_set())


if __name__ == "__main__":
    unittest.main()
