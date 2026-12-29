"""Link members identified AFTER linking (2026-12-22 review). links.ecsv keeps each member's status/known from link
time; generation() ignores annotations on purpose, so before an alert, an ADES draft, a 'needs you' entry or a
public label the members' CURRENT rows are read. All names and numbers here are synthetic."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from astropy.table import Table

from helpers import TempCase
from hunt import autopilot as A, cli, dashboard, export, followup as F, provenance as P, submissions

KEY = "decam_2000-01-02_f_c05#1+decam_2000-01-03_f_c05#1"
RUN1, RUN2 = "decam_2000-01-02_f_c05", "decam_2000-01-03_f_c05"


class LinkIdentity(TempCase):
    def setUp(self):
        super().setUp()
        self.data = self.tmp
        self.runs = self.data / "runs"
        for i, run in enumerate((RUN1, RUN2)):
            self.make_run(run, f"2000-01-0{2 + i}")
        (self.data / "links").mkdir()
        self.write_links()
        self.patch_all((A, "DATA", self.data), (dashboard, "DATA", self.data),
                       (dashboard, "SUBMITTED", self.data / "submitted.json"),
                       (dashboard, "ON_HOLD", self.data / "on_hold.json"),
                       (export, "LINKS", self.data / "links" / "links.ecsv"), (export, "RUNS", self.runs),
                       (submissions, "DATA", self.data), (submissions, "SUBS", self.data / "submissions.json"),
                       (cli, "RUNS", self.runs), (F, "RUNS", self.runs))
        self.sent, self.jobs = [], []
        self.patch_all((A, "notify", lambda *a, **k: self.sent.append(a[1]) or True),
                       (A, "submit", lambda cmd, args, label: self.jobs.append((cmd, list(args)))),
                       (A, "digest", lambda *a, **k: None))
        self.patch(F, "existing_draft", return_value=None)
        self.patch(F, "link_conflicts", return_value=[])

    def make_run(self, run, night, status="PASS", **extra):
        d = self.runs / run
        d.mkdir(parents=True, exist_ok=True)
        (d / "run.json").write_text(json.dumps(dict(night=night)))
        (d / "exposures.json").write_text(json.dumps([dict(filter="g", date=night + "T03:00:00")]))
        self.write_cands(run, status, **extra)

    def write_cands(self, run, status="PASS", known="", jpl_match="", mpc_dup=-1):
        """As search + mpc-check write it: the same track, only the annotation columns change."""
        Table(rows=[dict(id=1, status=status, known=known, jpl_match=jpl_match, jpl_possible="", mpc_dup=mpc_dup,
                         mjd_mid=51545.1, ra_mid=10., dec_mid=0., ra_rate=-20., dec_rate=5., lh=30., mag=22.)]) \
            .write(self.runs / run / "candidates.ecsv", overwrite=True)

    def write_links(self, extra=()):
        rows = [dict(link=1, n_nights=2, known="", run=r, id=1, status="PASS", night=f"2000-01-0{2 + i}",
                     generation=P.generation(self.runs / r), mag=22., ra_rate=-20., dec_rate=5.)
                for i, r in enumerate((RUN1, RUN2))] + list(extra)
        Table(rows=rows).write(self.data / "links" / "links.ecsv", overwrite=True)

    def dispatch(self, state):
        A._dispatch_links({}, state, lambda *a: None)

    # ---------------------------------------------------------------- alerts + automatic drafts
    def test_unchanged_unknown_link_alerts_once_and_queues_one_draft(self):
        state = {}
        self.dispatch(state)
        self.dispatch(state)
        self.assertEqual(len(self.sent), 1)
        gens = [P.generation(self.runs / RUN1), P.generation(self.runs / RUN2)]
        self.assertEqual(self.jobs, [("ades-link", [f"{RUN1}#1", f"{RUN2}#1", "--expect-generations"] + gens)])

    def test_member_known_after_linking_gets_no_alert_and_no_draft(self):
        gen = P.generation(self.runs / RUN2)
        self.write_cands(RUN2, "KNOWN", known="2000 AA1", jpl_match="2000 AA1")
        self.assertEqual(P.generation(self.runs / RUN2), gen)      # the queue fingerprint rightly stays the same
        state = {}
        self.dispatch(state)
        self.assertEqual((self.sent, self.jobs), ([], []))
        self.assertNotIn(KEY, state.get("links_notified", []))

    def test_member_reported_after_linking_gets_no_alert_and_no_draft(self):
        self.write_cands(RUN1, "REPORTED", mpc_dup=3)
        state = {}
        self.dispatch(state)
        self.assertEqual((self.sent, self.jobs), ([], []))

    def test_mpc_dup_alone_identifies(self):
        self.write_cands(RUN1, "PASS", mpc_dup=1)
        self.assertEqual(P.link_identity(self.runs, KEY.split("+"))[0], P.IDENTIFIED)
        self.write_cands(RUN1, "PASS", mpc_dup=0)
        self.assertEqual(P.link_identity(self.runs, KEY.split("+"))[0], P.OK)

    def test_identity_changes_between_new_links_and_submit(self):
        def mpc_check_now(members):
            self.write_cands(RUN2, "KNOWN", known="2000 AA1")
            return None
        state = {}
        with patch.object(F, "existing_draft", side_effect=mpc_check_now):
            self.dispatch(state)
        self.assertEqual((self.sent, self.jobs), ([], []))
        self.assertNotIn(KEY, state["links_notified"])
        self.dispatch(state)                                   # and it stays quiet afterwards
        self.assertEqual((self.sent, self.jobs), ([], []))

    def test_unreadable_candidates_are_withheld_then_retried(self):
        good = (self.runs / RUN2 / "candidates.ecsv").read_bytes()
        (self.runs / RUN2 / "candidates.ecsv").write_text("# %ECSV 1.0\n# half written")
        state = {}
        self.dispatch(state)                                   # must not raise either (the notify tick goes on)
        self.assertEqual((self.sent, self.jobs), ([], []))
        self.assertNotIn(KEY, state.get("links_notified", []))
        (self.runs / RUN2 / "candidates.ecsv").write_bytes(good)
        self.dispatch(state)
        self.assertEqual(len(self.sent), 1)
        self.assertEqual(len(self.jobs), 1)

    def test_low_secondary_member(self):
        run3 = "decam_2000-01-04_f_c05"
        self.make_run(run3, "2000-01-04", status="low")
        low = dict(link=1, n_nights=3, known="", run=run3, id=1, status="low", night="2000-01-04",
                   generation=P.generation(self.runs / run3), mag=22., ra_rate=-20., dec_rate=5.)
        self.write_links([low])
        state = {}
        self.dispatch(state)                                   # below the cut: does not block
        self.assertEqual(len(self.jobs), 1)
        self.jobs.clear(); self.sent.clear()
        self.write_cands(run3, "low", known="2000 AA1")        # but identified now: it does
        self.write_links([dict(low, mag=22.1)])
        self.assertEqual(P.link_identity(self.runs, [f"{RUN1}#1", f"{RUN2}#1", f"{run3}#1"])[0], P.IDENTIFIED)
        state = {}
        self.dispatch(state)
        self.assertEqual((self.sent, self.jobs), ([], []))

    def test_jpl_possible_alone_does_not_block(self):
        t = Table.read(self.runs / RUN1 / "candidates.ecsv")
        t["jpl_possible"] = ["2000 AA1?"]
        t.write(self.runs / RUN1 / "candidates.ecsv", overwrite=True)
        self.assertEqual(P.link_identity(self.runs, KEY.split("+"))[0], P.OK)

    # ---------------------------------------------------------------- the ades-link job
    def args(self, **kw):
        return SimpleNamespace(members=KEY.split("+"), trksub="t", min_snr=5, segments=2, rms_floor=.15,
                               even_if_identified=False, **kw)

    def test_ades_link_job_stops_when_identified_while_waiting(self):
        self.write_cands(RUN2, "KNOWN", known="2000 AA1")
        with patch.object(cli, "_ades_decam") as measure, self.assertRaises(SystemExit) as exc:
            cli.cmd_ades_link(self.args())
        self.assertEqual(exc.exception.code, cli.IDENTIFIED_NOW)
        measure.assert_not_called()
        self.assertTrue(A.expected_outcome(dict(cmd="ades-link", rc=cli.IDENTIFIED_NOW)))

    def test_ades_link_by_hand_with_flag(self):
        self.write_cands(RUN2, "KNOWN", known="2000 AA1")
        a = self.args()
        a.even_if_identified = True
        with patch.object(cli, "_ades_decam", side_effect=[{}, {}]) as measure, self.assertRaises(SystemExit) as exc:
            cli.cmd_ades_link(a)
        self.assertEqual(measure.call_count, 2)                # it measured: stopped later for lack of nights
        self.assertEqual(exc.exception.code, cli.NOT_MEASURABLE)

    def test_own_submission_coming_back_does_not_block_a_redraft(self):
        (self.data / "submitted.json").write_text(json.dumps({f"{RUN1}#1": "ours"}))
        self.write_cands(RUN1, "REPORTED", mpc_dup=2)
        with patch.object(cli, "_ades_decam", side_effect=[{}, {}]) as measure, self.assertRaises(SystemExit) as exc:
            cli.cmd_ades_link(self.args())
        self.assertEqual(measure.call_count, 2)
        self.assertEqual(exc.exception.code, cli.NOT_MEASURABLE)
        self.write_cands(RUN1, "KNOWN", known="2000 AA1")      # a designation is still an identification
        with patch.object(cli, "_ades_decam") as measure, self.assertRaises(SystemExit) as exc:
            cli.cmd_ades_link(self.args())
        self.assertEqual(exc.exception.code, cli.IDENTIFIED_NOW)

    def test_ades_link_unreadable_member_fails(self):
        (self.runs / RUN2 / "candidates.ecsv").unlink()
        with patch.object(cli, "_ades_decam") as measure, self.assertRaises(SystemExit) as exc:
            cli.cmd_ades_link(self.args())
        self.assertEqual(exc.exception.code, 1)
        measure.assert_not_called()

    # ---------------------------------------------------------------- stale candidate generation (2026-12-22 review)
    def queued_job(self, state):
        """Dispatch as the notify tick does; returns the queued ades-link job as the dashboard would run it."""
        self.dispatch(state)
        self.assertEqual(len(self.jobs), 1)
        cmd, args = self.jobs[-1]
        stop = args.index("--expect-generations")
        return self.args(expect_generations=args[stop + 1:]), dict(cmd=cmd, args=args, label="[autopilot] draft")

    def refit(self, run, **change):
        """A re-search of the run: candidate 1 is now a different fitted track (same number)."""
        t = Table.read(self.runs / run / "candidates.ecsv")
        for k, v in change.items():
            t[k] = [v]
        t.write(self.runs / run / "candidates.ecsv", overwrite=True)

    def test_same_id_different_track_while_queued(self):
        state = {}
        a, job = self.queued_job(state)
        self.refit(RUN2, ra_mid=10.5, ra_rate=-12.)
        with patch.object(cli, "_ades_decam") as measure, self.assertRaises(SystemExit) as exc:
            cli.cmd_ades_link(a)
        self.assertEqual(exc.exception.code, cli.STALE_NOW)
        measure.assert_not_called()
        self.assertFalse((self.data / "ades_drafts").exists())
        job["rc"], job["status"] = cli.STALE_NOW, "failed"
        self.assertTrue(A.expected_outcome(job))               # daily summary, not a failure
        # the claim is dropped; the stale link stays silent until `link` makes it afresh, then it is judged again
        A._unclaim_stale_link(job, state, lambda *x: None)
        self.assertNotIn(KEY, state["links_notified"])
        self.jobs.clear(); self.sent.clear()
        self.dispatch(state)
        self.assertEqual((self.sent, self.jobs), ([], []))
        self.write_links()
        self.dispatch(state)
        self.assertEqual(len(self.jobs), 1)
        self.assertIn(P.generation(self.runs / RUN2), self.jobs[0][1])

    def test_own_submission_and_flag_never_override_a_generation_mismatch(self):
        (self.data / "submitted.json").write_text(json.dumps({f"{RUN1}#1": "ours", f"{RUN2}#1": "ours"}))
        state = {}
        a, _ = self.queued_job(state)
        self.refit(RUN1, dec_mid=0.3)
        a.even_if_identified = True
        with patch.object(cli, "_ades_decam") as measure, self.assertRaises(SystemExit) as exc:
            cli.cmd_ades_link(a)
        self.assertEqual(exc.exception.code, cli.STALE_NOW)
        measure.assert_not_called()

    def test_stale_link_is_not_queued(self):
        self.refit(RUN2, ra_mid=10.5)                          # re-searched before the tick, links.ecsv not redone yet
        state = {}
        self.dispatch(state)
        self.assertEqual((self.sent, self.jobs), ([], []))
        self.assertNotIn(KEY, state.get("links_notified", []))

    def test_rows_recheck_right_before_queueing(self):
        def research_now(members):                             # a re-search lands between _new_links and submit
            self.refit(RUN2, ra_mid=10.5)
            return None
        state = {}
        with patch.object(F, "existing_draft", side_effect=research_now):
            self.dispatch(state)
        self.assertEqual((self.sent, self.jobs), ([], []))
        self.assertNotIn(KEY, state["links_notified"])

    def other_night_report(self, run, dup):
        Table(rows=[dict(id=1, night="2000-01-09", filter="g", verdict="recovered", mpc_dup_other=dup)]) \
            .write(self.runs / run / F.OUT, overwrite=True)

    def test_positive_other_night_identity_while_queued(self):
        state = {}
        a, _ = self.queued_job(state)
        self.other_night_report(RUN1, "K00A01A")               # wrap-up's MPC check found another observer's report
        with patch.object(cli, "_ades_decam") as measure, self.assertRaises(SystemExit) as exc:
            cli.cmd_ades_link(a)
        self.assertEqual(exc.exception.code, cli.IDENTIFIED_NOW)
        measure.assert_not_called()

    def test_negative_other_night_check_still_drafts(self):
        state = {}
        a, _ = self.queued_job(state)
        self.other_night_report(RUN1, F.NO_DUP)
        with patch.object(cli, "_ades_decam", side_effect=[{}, {}]) as measure, self.assertRaises(SystemExit) as exc:
            cli.cmd_ades_link(a)
        self.assertEqual(measure.call_count, 2)
        self.assertEqual(exc.exception.code, cli.NOT_MEASURABLE)

    def measured(self, change):
        """A fake _ades_decam: measures candidate 1 on the run's night; `change` runs while 'measuring'."""
        def fn(o, rdir, log):
            change(o.run)
            night = json.loads((rdir / "run.json").read_text())["night"]
            from astropy.time import Time
            return {1: (f"# version=2017\n|obsTime|\n|{night}|\n", False, [Time(night + "T15:00:00").mjd])}
        return fn

    def run_measured(self, a, change):
        with patch.object(cli, "_ades_decam", side_effect=self.measured(change)), \
                patch.object(cli, "combine_psv", side_effect=lambda texts: "".join(texts)), \
                patch("hunt.orbit.available", return_value=False):
            cli.cmd_ades_link(a)

    def drafts(self):
        d = self.data / "ades_drafts"
        return sorted(p.name for p in d.iterdir()) if d.exists() else []

    def test_generation_changes_during_measurement(self):
        for manual in (False, True):
            with self.subTest(manual=manual):
                state = {}
                self.jobs.clear()
                a, _ = self.queued_job(state)
                if manual:
                    a.expect_generations = None                # by hand (dashboard): start vs. before writing
                done = []

                def research(run):
                    if run == RUN2 and not done:
                        done.append(1)
                        self.refit(RUN1, ra_mid=10.7)
                with self.assertRaises(SystemExit) as exc:
                    self.run_measured(a, research)
                self.assertEqual(exc.exception.code, cli.STALE_NOW)
                self.assertEqual(self.drafts(), [])
                self.make_run(RUN1, "2000-01-02")              # back to the linked track for the next round
                self.write_links()

    def test_identity_changes_during_measurement(self):
        state = {}
        a, _ = self.queued_job(state)
        with self.assertRaises(SystemExit) as exc:
            self.run_measured(a, lambda run: run == RUN2 and self.write_cands(RUN1, "KNOWN", known="2000 AA1"))
        self.assertEqual(exc.exception.code, cli.IDENTIFIED_NOW)
        self.assertEqual(self.drafts(), [])

    def test_annotation_only_update_still_drafts(self):
        state = {}
        a, _ = self.queued_job(state)
        self.write_cands(RUN2, "PASS", mpc_dup=0, jpl_match="")   # mpc-check ran: nothing found, track unchanged
        self.run_measured(a, lambda run: run == RUN2 and self.write_cands(RUN1, "PASS", mpc_dup=0))
        got = self.drafts()
        self.assertEqual(len([n for n in got if n.endswith(".psv")]), 1)
        self.assertEqual(len([n for n in got if n.endswith(".members.json")]), 1)

    def test_manual_draft_without_expectations_still_works(self):
        a = self.args()                                        # no --expect-generations: as typed by hand
        self.run_measured(a, lambda run: None)
        self.assertEqual(len([n for n in self.drafts() if n.endswith(".psv")]), 1)

    # ---------------------------------------------------------------- dashboard + site
    def test_needs_you_shows_current_identity(self):
        self.assertEqual(len(dashboard.needs_you()["links"]), 1)
        self.write_cands(RUN2, "KNOWN", known="2000 AA1")
        nd = dashboard.needs_you()
        self.assertEqual(nd["links"], [])
        self.assertEqual(len(nd["identified"]), 1)
        self.assertIn("2000 AA1", nd["identified"][0]["identity"])

    def test_site_label_uses_current_identity(self):
        real = [dict(_dir=self.runs / r) for r in (RUN1, RUN2)]
        label = lambda: [r[0] for r in export._links_data(export._linked(real, {}), [])]
        self.assertEqual(label(), ["checks incomplete"])                  # no JPL/MPC answers in these runs
        self.write_cands(RUN2, "KNOWN", known="2000 AA1")
        self.assertEqual(label(), [])            # an asteroid's name on one of two nights is mostly chance: not counted
        self.write_cands(RUN1, "PASS", jpl_match="12345 (2000 AA1)")
        self.assertEqual(label(), ["2000 AA1"])                           # both nights, both ways of writing it
        self.write_cands(RUN1, "PASS")
        self.write_cands(RUN2, "REPORTED", mpc_dup=2)
        self.assertEqual(label(), ["reported by others"])


if __name__ == "__main__":
    unittest.main()
