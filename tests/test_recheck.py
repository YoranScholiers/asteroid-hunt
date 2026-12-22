"""followup-recheck (2026-12-22): the wrap-up's MPC duplicate check again, at mid-exposure times, for the other-night
looks of NAMED leads only. Everything here is synthetic and offline; the MPC is mocked."""
import contextlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from astropy.table import Table

from hunt import autopilot as A, followup as F, fuqueue as Q, mpc as M

RUN = "decam_2000-01-02_10.0_+0.0_c05"
EXPOSURES = [dict(date=f"2000-01-03T0{h}:00:00", filter="g") for h in (3, 4, 5)]


class Recheck(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.make_run(RUN)
        for mod, key, val in [(F, "RUNS", self.root)]:
            p = patch.object(mod, key, val)
            p.start()
            self.addCleanup(p.stop)
        for target, kw in [((F.D, "find_exposures"), dict(side_effect=lambda *a, **k: EXPOSURES)),
                           ((A, "notify"), dict(side_effect=AssertionError("no push"))),
                           ((F, "_notify"), dict(side_effect=AssertionError("no push"))),
                           ((F, "_lead_alert"), dict(side_effect=AssertionError("no push"))),
                           ((Q, "_add"), dict(side_effect=AssertionError("no queue item"))),
                           ((A, "submit"), dict(side_effect=AssertionError("no job")))]:
            p = patch.object(*target, **kw)
            p.start()
            self.addCleanup(p.stop)
        self.calls = []

    def make_run(self, run):
        d = self.root / run
        d.mkdir()
        (d / "run.json").write_text(json.dumps(dict(night="2000-01-02", ra=10., dec=0., ccdnum=5, proposal="x")))
        (d / "exposures.json").write_text(json.dumps([dict(filter="g", date="2000-01-02T03:00:00")]))
        Table(dict(id=[1, 2, 3], status=["PASS"] * 3, ra_rate=[20.] * 3, dec_rate=[1.] * 3,
                   mjd_mid=[51545.1] * 3, ra_mid=[10., 10.01, 10.02], dec_mid=[0.] * 3)).write(d / "candidates.ecsv")
        look = dict(night="2000-01-03", filter="g", kind="lead", ccd=5, verdict="recovered", mag=22., mag_cal=22.,
                    ra_rec=10.1, dec_rec=0., mjd_rec=51546.2, dt_days=1.0, control_p99=5., flux_ratio=1.)
        Table(rows=[dict(look, id=1, mpc_dup_other="none"), dict(look, id=2, mpc_dup_other="none"),
                    dict(look, id=3, mpc_dup_other="?")]).write(d / F.OUT)
        same = {k: v for k, v in look.items() if k not in ("kind", "ccd")}
        same["dt_days"] = 2.0          # a slow lead's same-CCD look 2 days away: beyond the asteroid limit, still a look
        Table(rows=[dict(same, id=1, night="2000-01-01"), dict(same, id=3, night="2000-01-01")]) \
            .write(d / "recovery.ecsv")
        self.run_json = (d / "run.json").read_bytes()

    def cnd(self, answer=None, fail=False):
        def fn(lines, **kw):
            self.calls.append(len(lines))
            if fail:
                raise RuntimeError("MPC down")
            return answer or {}
        return patch.object(M, "cnd_lines", side_effect=fn)

    def table(self, name=F.OUT):
        return Table.read(self.root / RUN / name)

    def test_only_named_leads_change(self):
        before = self.table()
        with self.cnd():
            s = F.recheck_leads([f"{RUN}#1"], log=lambda *a: None)
        self.assertEqual((s["leads"], s["looks"], s["answered"], s["requests"]), (1, 2, 2, 1))
        self.assertEqual(self.calls, [6])                   # 3 exposures x 2 looks (both tables), one request
        t = self.table()
        self.assertTrue(bool(t["cnd_midpoint"][0]))
        self.assertEqual(str(t["mpc_dup_other"][0]), F.NO_DUP)
        for i in (1, 2):                                    # not named: values as before, no new mark
            self.assertTrue(np.ma.is_masked(t["cnd_midpoint"][i]))
            for c in before.colnames:
                self.assertEqual(str(t[c][i]), str(before[c][i]), c)
        r = self.table("recovery.ecsv")                     # same-CCD look of lead 1 checked too, lead 3 not
        self.assertTrue(bool(r["cnd_midpoint"][0]))
        self.assertTrue(np.ma.is_masked(r["cnd_midpoint"][1]))
        self.assertEqual((self.root / RUN / "run.json").read_bytes(), self.run_json)
        self.assertTrue(list((self.root / RUN / "history").iterdir()))     # old copies kept

    def test_positive_answer_is_a_prior_report(self):
        with self.cnd({0: ["K00A01A"]}):
            s = F.recheck_leads([f"{RUN}#1"], log=lambda *a: None)
        self.assertEqual(s["reported"], 1)
        rows = list(self.table()) + list(self.table("recovery.ecsv"))
        self.assertEqual(sorted(F.dup_of(x) for x in rows if int(x["id"]) == 1), ["K00A01A", F.NO_DUP])

    def test_failed_answer_stays_not_checked_and_stops(self):
        for n in (2, 3):
            self.make_run(RUN.replace("c05", f"c0{n}"))
        raw = {p: p.read_bytes() for p in self.root.rglob("*.ecsv")}
        with self.cnd(fail=True):
            s = F.recheck_leads([f"{RUN}#1", f"{RUN.replace('c05', 'c02')}#1", f"{RUN.replace('c05', 'c03')}#1"],
                                log=lambda *a: None, pause=0)
        self.assertEqual(len(s["failed"]), 2)              # stopped after two failures: the third is not asked
        self.assertEqual(len(self.calls), 2)
        self.assertEqual({p: p.read_bytes() for p in self.root.rglob("*.ecsv")}, raw)

    def test_dry_run_sends_and_saves_nothing(self):
        raw = {p: p.read_bytes() for p in self.root.rglob("*.ecsv")}
        with self.cnd():
            s = F.recheck_leads([f"{RUN}#1", f"{RUN}#3"], log=lambda *a: None, dry=True)
        self.assertEqual(self.calls, [])
        self.assertEqual((s["leads"], s["looks"], s["positions"], s["requests"]), (2, 4, 12, 1))
        self.assertEqual({p: p.read_bytes() for p in self.root.rglob("*.ecsv")}, raw)

    def test_saved_under_the_table_lock_and_not_over_a_newer_table(self):
        used = []
        real = F.table_lock

        @contextlib.contextmanager
        def lock(path):
            with real(path):
                used.append(path.name)
                yield
        with self.cnd(), patch.object(F, "table_lock", lock):
            F.recheck_leads([f"{RUN}#1"], log=lambda *a: None)
        self.assertEqual(sorted(used), sorted([F.OUT, "recovery.ecsv"]))

        def newer_meanwhile(lines, **kw):                   # a piece writes the table during the lookup
            Table(rows=[dict(id=9, night="2000-01-04", kind="lead", verdict="low")]).write(
                self.root / RUN / F.OUT, overwrite=True)
            return {}
        with patch.object(M, "cnd_lines", side_effect=newer_meanwhile):
            s = F.recheck_leads([f"{RUN}#2"], log=lambda *a: None)
        self.assertEqual(list(self.table()["id"]), [9])     # the newer table is left as it is
        self.assertTrue(any("changed meanwhile" in x for x in s["skipped"]))

    def test_command_is_registered(self):
        from hunt import dashboard, jobwords, status
        self.assertIn("followup-recheck", dashboard.ALLOWED_CMDS)
        self.assertIn("followup-recheck", dashboard.JOB_KINDS["network"])
        self.assertIn("followup-recheck", status.WHAT)
        self.assertIn("--dry-run", jobwords.OPTION_WORDS)


if __name__ == "__main__":
    unittest.main()
