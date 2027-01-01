import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

STD = dict(cmd="decam-run", vmin_arcsec_h=1.0, vmax_arcsec_h=6.0, max_exposures=0, max_epochs_decam=40,
           coarse_bin=2, proposal=None, inject=0, scramble=False, lh_min=10.0, tol=2.0)


def make_run(root, name, night="2019-08-31", ccd=28, n_pass=0, archived=False, maglim=23.5, **settings):
    d = root / name
    d.mkdir()
    s = dict(STD, name=name, **settings)
    (d / "run.json").write_text(json.dumps(dict(name=name, survey="decam", night=night, ra=348.7, dec=-6.0,
                                                proposal="2019B-1010",
                                                ccdnum=ccd, n_pass=n_pass, maglim_median=maglim, settings=s)))
    (d / "exposures.json").write_text("[]")
    if archived:
        (d / "ARCHIVED").write_text("archived")
    return d


class TestIdle(unittest.TestCase):
    def setUp(self):
        from hunt import idle
        self.I = idle
        p = mock.patch.object(idle, "prototype_tasks", return_value=[])     # tested separately below
        p.start()
        self.addCleanup(p.stop)
        self.root = Path(tempfile.mkdtemp())
        make_run(self.root, "decam_a_c28", n_pass=2)                                   # TNO speeds, 2 leads
        make_run(self.root, "decam_a_c28_mba", n_pass=9, vmin_arcsec_h=6.0, vmax_arcsec_h=60.0, coarse_bin=4,
                 maglim=22.96)
        make_run(self.root, "decam_a_c28_scramble_scrambled", scramble=True)            # a's scramble exists
        make_run(self.root, "decam_b_c28", night="2019-09-01", n_pass=5, archived=True)   # archived: skipped
        make_run(self.root, "decam_c_c28", night="2019-09-02", n_pass=50, lh_min=7.0)    # non-standard: skipped
        make_run(self.root, "decam_d_c28", night="2019-09-03", n_pass=1, cmd="decam-batch")  # batch: plan's proposal

    def test_tasks(self):
        t = self.I.tasks(self.root)
        self.assertEqual([x["key"] for x in t], ["scramble:decam_a_c28_mba", "scramble:decam_d_c28",
                                                  "inject:decam_a_c28_mba", "inject:decam_a_c28", "inject:decam_d_c28"])
        d = next(x for x in t if x["base"] == "decam_d_c28")
        self.assertEqual(d["args"][d["args"].index("--proposal") + 1], "2019B-1010")
        a = t[2]["args"]
        self.assertIn("--offline", a)
        self.assertEqual(a[a.index("--name") + 1], "decam_a_c28_mba_inj")       # -> *_inj_inj300 (summary script)
        self.assertEqual(a[a.index("--inject-mag") + 1:a.index("--inject-mag") + 3], ["22.5", "25.5"])
        self.assertEqual(a[a.index("--vmin-arcsec-h") + 1], "6.0")
        self.assertEqual(a[a.index("--coarse-bin") + 1], "4")
        self.assertIn("--scramble", t[0]["args"])
        self.assertNotIn("--inject", t[0]["args"])

    def test_controls_of_the_old_cuts_do_not_count_for_the_new(self):
        """Astra's review, 2027-01-01: a search with --clear-dot needs its own false-alarm and depth test."""
        d = make_run(self.root, "decam_new_c28", n_pass=3, clear_dot=True)      # same field and speeds as decam_a_c28
        os.utime(d / "run.json", (4e9, 4e9))
        t = {x["key"]: x["args"] for x in self.I.tasks(self.root)}
        self.assertIn("--clear-dot", t["scramble:decam_new_c28"])
        self.assertIn("--no-clear-dot", t["scramble:decam_d_c28"])
        make_run(self.root, "decam_new_c28_scramble_scrambled", scramble=True, clear_dot=True)
        self.assertNotIn("scramble:decam_new_c28", [x["key"] for x in self.I.tasks(self.root)])

    def test_two_fields_on_one_night(self):
        """2026-12-30: the same detector of another field on that night was taken for the same search."""
        far = make_run(self.root, "decam_far_c28_mba", n_pass=3, vmin_arcsec_h=6.0, vmax_arcsec_h=60.0, coarse_bin=4)
        i = json.loads((far / "run.json").read_text())
        (far / "run.json").write_text(json.dumps(dict(i, ra=310.0)))
        keys = {x["key"] for x in self.I.tasks(self.root)}
        self.assertTrue({f"{k}:{r}" for k in ("scramble", "inject") for r in ("decam_a_c28_mba", "decam_far_c28_mba")}
                        <= keys, keys)

    def test_depth_table_leaves_out_archived_tests(self):
        """2026-12-30: scripts/injection_summary.py listed 31 archived comparison tests, as 'distant objects'."""
        import contextlib, importlib.util, io
        import numpy as np
        from astropy.table import Table
        spec = importlib.util.spec_from_file_location(
            "injection_summary", Path(__file__).parent.parent / "scripts" / "injection_summary.py")
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        mag = np.linspace(22, 26, 300)
        (self.root / "runs").mkdir()
        for name, archived, vmin in (("x_c28_mba", False, 6.0), ("x_c28_mba_ab-mid", True, 6.0), ("x_c28", False, 1.0),
                                     ("x_c28_mba_v3", False, 6.0)):
            d = make_run(self.root / "runs", f"{name}_inj_inj300", archived=archived, vmin_arcsec_h=vmin)
            Table(dict(mag=mag, passed=(mag < 24.5))).write(d / "injection.ecsv")
        with mock.patch.object(m, "DATA", self.root), contextlib.redirect_stdout(io.StringIO()):
            m.main([])
        t = Table.read(self.root / "validation" / "injection_depth.ecsv")
        self.assertEqual({r["run"]: r["mode"] for r in t},
                         {"x_c28_mba": "asteroid", "x_c28": "tno", "x_c28_mba_v3": "asteroid"})

    def test_no_tests_on_empty_images(self):
        """2021-09-07: a depth of nan gave tests with --inject-mag nan nan, which crashed 33 times."""
        n = len(self.I.tasks(self.root))
        make_run(self.root, "decam_e_c28", night="2019-09-04", maglim=float("nan"))
        self.assertEqual(len(self.I.tasks(self.root)), n)
        self.assertNotIn("decam_e_c28", [i["name"] for i in self.I._real(self.root, 1.0, 6.0).values()])

    def _kick(self, jobs, state=None, holder=None, cfg=None):
        sub = []
        state = {} if state is None else state
        with mock.patch("hunt.gpulock.holder", return_value=holder):
            msg = self.I.kick(cfg or {}, state, jobs, lambda c, a, l: sub.append((c, a, l)), log=lambda *a: None,
                              runs_dir=self.root, cache_check=lambda t, r: True)
        return msg, sub, state

    def test_kick_rules(self):
        msg, sub, state = self._kick([])
        self.assertEqual(len(sub), 1)
        self.assertEqual(sub[0][0], "decam-run")
        self.assertTrue(sub[0][2].startswith("[idle]") and sub[0][2].endswith("key=scramble:decam_a_c28_mba"))
        running_idle = dict(id="1", status="running", label=sub[0][2], cmd="decam-run")
        self.assertEqual(self._kick([running_idle])[1], [])                         # one at a time
        self.assertEqual(self._kick([dict(id="2", status="queued", label="x", cmd="revet")])[1], [])
        two = [dict(id=str(i), status="running", label="x", cmd="followup-next") for i in (3, 4)]
        self.assertEqual(self._kick(two)[1], [])                                    # both lanes busy
        self.assertEqual(self._kick([], holder={"what": "search"})[1], [])          # GPU in use
        self.assertEqual(self._kick([], cfg=dict(idle_work=False))[1], [])
        # a download job runs, the GPU is free: start
        self.assertEqual(len(self._kick([dict(id="5", status="running", label="x", cmd="followup-next")])[1]), 1)
        # daily budget
        import time
        st = dict(idle_jobs={time.strftime("%Y-%m-%d", time.gmtime()): 48})
        self.assertEqual(self._kick([], state=st)[1], [])

    def test_old_searches_are_repeated_only_without_new_nights(self):
        """User, 2026-12-30: repeat all old searches when the day's limit leaves no new nights."""
        import time
        from hunt import again
        day = time.strftime("%Y-%m-%d", time.gmtime())
        out = Path(tempfile.mkdtemp())
        with mock.patch.object(again, "OUT", out):
            names = again.todo(self.root, cached=lambda d, c: True)
            self.assertEqual(names, ["decam_a_c28", "decam_c_c28", "decam_d_c28", "decam_a_c28_mba"])   # slow first; no
            #                                                                         scramble, no archived run
            make_run(self.root, "decam_f_c28", night="2026-12-30", keep_movers=True, mid_start=True)    # today's method
            again._save("decam_a_c28", dict(done=1.0))
            again._save("decam_c_c28", dict(tries=again.MAX_TRIES))
            self.assertEqual(again.todo(self.root, cached=lambda d, c: True), ["decam_d_c28", "decam_a_c28_mba"])
            self.assertEqual(again.todo(self.root, cached=lambda d, c: False), [])
            used = dict(idle_jobs={day: 48})                            # no test due
            with mock.patch.object(again, "todo", return_value=["decam_d_c28"]):
                self.assertEqual(self._kick([], state=dict(used))[1], [])                        # new nights: nothing
                st = dict(used)
                again.note_new_nights(st, "today's nights are used")
                sub = self._kick([], state=st)[1]
                self.assertEqual([s[0] for s in sub], ["decam-again"])
                self.assertTrue(sub[0][2].startswith("[idle]"))         # so it never holds up new nights
                self.assertEqual(self._kick([], state=dict(st), cfg=dict(reruns=False))[1], [])
                st["no_new_nights"]["t"] -= 4 * 3600                    # an old word doesn't count
                self.assertEqual(self._kick([], state=st)[1], [])

    def test_repeats_from_before_the_clear_dot_rule(self):
        """User, 2027-01-01: search them again, but only where that rule can matter."""
        from astropy.table import Table
        from hunt import again
        root, out = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
        good = dict(id=1, status="low", ra_mid=1.0, dec_mid=0.0, mjd_mid=60000.0, lh=15.0, psf_corr=0.9, nobs=12, frac_pos=0.95, mean_med=1.1)
        cases = dict(yes={}, rule={}, lead=dict(status="PASS"), weak=dict(lh=11.9), shape=dict(psf_corr=0.69), few=dict(nobs=11),
                     pos=dict(frac_pos=0.7), flash=dict(mean_med=3.5))
        for n, change in cases.items():
            d = make_run(root, f"{n}_again", **(dict(clear_dot=True) if n == "rule" else {}))
            info = json.loads((d / "run.json").read_text())
            (d / "run.json").write_text(json.dumps(dict(info, epochs=40)))
            Table(rows=[dict(good, **change)]).write(d / "candidates.ecsv")
        with mock.patch.object(again, "RUNS", root), mock.patch.object(again, "OUT", out):
            for n in [*cases, "gone"]:
                again._save(n, dict(run=n, done=5.0, tries=2, rules=again.RULES, new=[dict(id=1)]))
            self.assertEqual(again.redo_clear_dot(log=lambda m: None), ["yes"])
            r = again.record("yes")
            self.assertEqual((r.get("done"), r["first_done"], r["tries"], r["new"]), (None, 5.0, 0, [dict(id=1)]))
            self.assertEqual([again._first(x) for x in (r, dict(r, done=9.0), dict(done=7.0), {})], [0, 5.0, 7.0, 0])
            self.assertEqual(again.redo_clear_dot(log=lambda m: None), [])
            info = json.loads((root / "weak_again" / "run.json").read_text())
            info["settings"]["max_report"] = 1                              # a table that was cut off can't tell
            (root / "weak_again" / "run.json").write_text(json.dumps(info))
            self.assertEqual(again.redo_clear_dot(log=lambda m: None), ["weak"])
        old = dict(mjd=60000.0, ra=359.9999, dec=10.0, ra_rate=30.0, dec_rate=-10.0)
        h = lambda dx, dy: dict(old, mjd=60000 + 1 / 24, ra=(359.9999 + dx / 3600 / 0.98480775) % 360, dec=10 + dy / 3600)
        self.assertEqual([again._listed_before(x, [old]) for x in (old, h(30, -10), h(30, 0), h(0, 0))], [True, True, False, False])
        self.assertFalse(again._listed_before(old, []))

    @staticmethod
    def _table(*rows):
        """rows: (status, x arcsec at MJD 60000 + h, h, arcsec/h, name, alias)."""
        from astropy.table import Table
        t = Table(rows=[dict(id=n + 1, status=s, ra_mid=(359.9999 + ra / 3600) % 360, dec_mid=0.0, mjd_mid=60000.0 + h / 24, lh=20.0 - n,
                             mag=22.0, nobs=30, ra_rate=v, dec_rate=0.0, known=k, alias_of=a, t0=60000 - 2 / 24, t1=60000 + 2 / 24)
                        for n, (s, ra, h, v, k, a) in enumerate(rows)])
        t["status"], t["known"] = t["status"].astype("U12"), t["known"].astype("U12")
        return t

    def test_only_new_leads_of_a_repeat(self):
        from hunt import again
        table = self._table
        old = table(("PASS", 0, 0, 3.6, "", 0), ("low", 100, 0, 3.6, "", 0), ("KNOWN", 200, 0, 3.6, "2000 AA1", 0),
                    ("PASS", 900, 0, 3.6, "", 0), ("KNOWN", 950, 0, 3.6, "2000 BB2", 0), ("KNOWN", 1200, 0, 3.6, "2000 CC3", 0))
        new = table(("PASS", 7.2, 2, 3.6, "", 0),                       # the old lead, two hours later
                    ("PASS", 100, 0, 3.6, "", 0), ("UNCHECKED", 300, 0, 3.6, "", 0), ("PASS", 400, 0, 3.6, "", 3),
                    ("low", 500, 0, 3.6, "", 0), ("KNOWN", 204, 0, 3.6, "2000 AA1", 0),
                    ("PASS", 208, 0, 3.6, "", 0), ("PASS", 1201, 0, 3.6, "", 0))    # pieces of a known one; CC3 without its name
        self.assertEqual([(i, n["was"]) for i, n in again.new_leads([old], new)], [(1, "low"), (2, "")])
        self.assertEqual(again.recovery(old, new), dict(known_gained=[], known_confirmed=["2000 AA1"], known_place_only=["2000 CC3"],
                                                        known_lost=["2000 BB2"], leads_gone=[4]))
        other = table(("PASS", 300, 0, 3.6, "", 0))                     # another search of the same images had it
        self.assertEqual([i for i, _ in again.new_leads([old, other], new)], [1])
        self.assertEqual(again.new_leads([old[:0]], new[:0]), [])
        self.assertEqual(again.recovery(old, new[:0])["leads_gone"], [1, 4])

    def test_crossing_objects_are_not_the_same(self):
        """Astra's review, 2026-12-30: same place at the middle image, moving opposite ways."""
        from hunt import again
        old = self._table(("PASS", 0, 0, 10, "", 0), ("KNOWN", 500, 0, 10, "2000 AA1", 0))
        new = self._table(("PASS", 0, 0, -10, "", 0), ("PASS", 500, 0, -10, "", 0), ("PASS", 540, 0, -10, "", 0))
        got = dict(again.new_leads([old], new))
        self.assertEqual(sorted(got), [0, 1, 2])
        self.assertEqual((got[0]["crosses"], got[0]["near_known"]), ("#1", ""))
        self.assertEqual([got[i]["near_known"] for i in (1, 2)], ["2000 AA1"] * 2)          # known only from the OLD search
        self.assertEqual(again.recovery(old, new)["leads_gone"], [1])
        # one rule, both ways: whatever is new was not "seen again"
        for dx in (0, 2, 4, 6, 20):
            new = self._table(("PASS", dx, 0, 10, "", 0))
            self.assertEqual(bool(again.new_leads([old], new)), bool(again.recovery(old, new)["leads_gone"]), dx)
            self.assertTrue((again.relation(old, new)[0] == again.relation(new, old)[0].T).all())
        # never seen at the same time: only the extrapolated paths meet
        old, new = self._table(("PASS", -30, -3, 10, "", 0)), self._table(("PASS", 39, 3, 13, "", 0))
        old["t0"], old["t1"], new["t0"], new["t1"] = 60000 - 5 / 24, 60000 - 1 / 24, 60000 + 1 / 24, 60000 + 5 / 24
        self.assertEqual([n["crosses"] for _, n in again.new_leads([old], new)], ["#1"])
        self.assertEqual(again.recovery(old, new)["leads_gone"], [1])

    def _repeat(self, old, new, check_run):
        """finish() on a pretend repeat; check_run(folder, ids) stands in for JPL + the MPC."""
        from hunt import again, mpc
        root, out = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
        for n, t in (("x", old), ("x_again", new)):
            make_run(root, n, archived=n != "x")
            t.write(root / n / "candidates.ecsv")
        asked = []

        def ask(d, ids=None, **k):
            asked.append(list(ids))
            check_run(d, ids)
        for p in (mock.patch.object(again, "RUNS", root), mock.patch.object(again, "OUT", out), mock.patch.object(mpc, "check_run", ask)):
            p.start()
            self.addCleanup(p.stop)
        rec = again.finish("x", log=lambda *a: None)
        return rec, asked, root / "x_again"

    @staticmethod
    def _answers(d, ids, names=None):
        """Save an answer from both services, as mpc.check_run does."""
        from astropy.table import Table
        t = Table.read(d / "candidates.ecsv")
        t["status"], t["known"] = t["status"].astype("U12"), t["known"].astype("U12")
        t["mpc_dup"] = [0 if i in ids else -1 for i in t["id"]]
        for i, n in (names or {}).items():
            t["status"][i - 1], t["known"][i - 1] = "KNOWN", n
        t.write(d / "candidates.ecsv", overwrite=True)
        c = Table(rows=[dict(id=i) for i in ids])
        c.meta.update(jpl_ok=True, cnd_ok=True)
        c.write(d / "mpc_check.ecsv", overwrite=True)

    def test_checked_means_the_answers_are_saved(self):
        from hunt import again
        old = self._table(("PASS", 900, 0, 10, "", 0))
        new = self._table(("PASS", 0, 0, 10, "", 0), ("PASS", 60, 0, 10, "", 0))

        def disk_full(d, ids):
            raise OSError("No space left on device")
        rec, asked, d = self._repeat(old, new, disk_full)
        self.assertEqual([x["checked"] for x in rec["new"]], [False, False])
        self.assertEqual(again.to_check(), [])                          # not again at once
        again._save("x", dict(rec, check_t=0))
        self.assertEqual(again.to_check(), ["x"])
        self._answers(d, [1, 2])                                        # saved: also a comparison without questions sees it
        self.assertEqual([x["checked"] for x in again.finish("x", lambda *a: None, check=False)["new"]], [True, True])
        self.assertEqual((asked, again.to_check()), ([[1, 2]], []))

    def test_compared_again_after_a_new_name(self):
        """The second lead is 4" from the first, which JPL then names: it is a piece of that asteroid, not new."""
        from hunt import again
        rec, _, _ = self._repeat(self._table(("PASS", 900, 0, 10, "", 0)),
                                 self._table(("PASS", 0, 0, 10, "", 0), ("PASS", 4, 0, 10, "", 0), ("PASS", 25, 0, 10, "", 0)),
                                 lambda d, ids: self._answers(d, ids, {1: "2000 AA1"}))
        self.assertEqual([(x["id"], x["near_known"]) for x in rec["new"]], [(3, "2000 AA1")])
        self.assertEqual((rec["known_gained"], rec["rules"]), (["2000 AA1"], again.RULES))
        again._save("x", dict(rec, rules=1, new=[]))                    # made with older rules: done again by itself
        self.assertEqual(again.recompare(lambda *a: None), ["x"])
        self.assertEqual((len(again.record("x")["new"]), again.record("x")["done"]), (1, rec["done"]))
        self.assertEqual(again.recompare(lambda *a: None), [])

    def test_reported_lead_is_kept_and_a_lost_comparison_is_made(self):
        """The MPC compares places only: a new lead crossing a reported object stays, marked. A job that died between the
        search and the comparison is picked up by the idle work, also when no search is left; not for ever."""
        from astropy.table import Table
        from hunt import again

        def reported(d, ids):
            self._answers(d, ids)
            t = Table.read(d / "candidates.ecsv")
            t["status"] = t["status"].astype("U12")
            t["status"][0], t["mpc_dup"][0] = "REPORTED", 1
            t.write(d / "candidates.ecsv", overwrite=True)
        rec, _, d = self._repeat(self._table(("REPORTED", 0, 0, 10, "", 0)), self._table(("PASS", 0, 0, -10, "", 0)), reported)
        self.assertEqual([(x["reported"], x["checked"], x["crosses"]) for x in rec["new"]], [(1, True, "#1")])
        again._save("x", dict(done=1.0, rules=0, tries=1))
        st, sub = {}, []
        again.note_new_nights(st, "today's nights are used")
        go = lambda: again.kick({}, st, lambda *a: sub.append(a), lambda *a: None, runs_dir=self.root, cached=lambda d, c: False)
        go()
        self.assertEqual(len(sub), 1)
        again.recompare(lambda *a: None)
        self.assertEqual(len(again.record("x")["new"]), 1)
        (again.OUT / again.TOLD).write_text("told")                     # nothing to do and the end report was sent
        go()
        self.assertEqual(len(sub), 1)
        (d / "candidates.ecsv").write_text("broken")
        again._save("x", dict(done=1.0, rules=0))
        with mock.patch.object(again, "todo", return_value=[]), mock.patch.object(again, "table"):      # the job goes on with other work
            again._save("x", dict(done=1.0, rules=again.RULES, new=[dict(checked=False)]))
            self.assertEqual(again.run(mock.Mock(recompare=False, redo_clear_dot=False, runs=[], no_mpc_check=False, batch=5)), 0)
        self.assertEqual((again.record("x")["check_tries"], again.to_check()), (1, []))
        again._save("x", dict(done=1.0, rules=0))
        for _ in range(again.MAX_COMPARES):
            self.assertEqual(again.recompare(lambda *a: None), ["x"])
        go()
        self.assertEqual(len(sub), 1)

    def test_the_end_report_names_what_is_missing(self):
        """Astra's review, 2026-12-30: 'all repeated' was said when nothing could be started any more, also with failures."""
        from hunt import again
        out, said = Path(tempfile.mkdtemp()), []
        with mock.patch.object(again, "OUT", out), mock.patch.object(again, "RUNS", self.root), \
                mock.patch.object(again, "_cached", None):
            hidden = {"decam_c_c28"}
            see = lambda d, c: d.name not in hidden                                                 # noqa: E731
            real = again.overview
            with mock.patch.object(again, "overview", lambda: real(self.root, see)):
                again._save("decam_a_c28", dict(done=1.0, rules=again.RULES, new=[dict(checked=False, reported=0, near_known="", score=9.0)]))
                again._save("decam_d_c28", dict(tries=again.MAX_TRIES, error="search stopped (code 1)"))
                tell = lambda: again.tell_the_end(lambda line, kind: said.append(line))              # noqa: E731
                tell()
                self.assertEqual(said, [])                              # decam_a_c28_mba still waits
                again._save("decam_a_c28_mba", dict(done=2.0, rules=again.RULES - 1, compares=again.MAX_COMPARES))
                o = again.overview()
                self.assertEqual((o["done"], o["failed"], o["no_images"], o["not_compared"], o["waiting"], o["unchecked"]),
                                 (["decam_a_c28"], ["decam_d_c28"], ["decam_c_c28"], ["decam_a_c28_mba"], [], 1))
                tell()
                tell()                                                  # said once
                self.assertEqual(said, ["1 of 4 old searches are repeated: 1 failed 2 times, 1 without all images on disk, 1 searched "
                                        "but not compared are not finished. 1 new lead(s), 1 of them not checked with JPL and the MPC yet"])
                self.assertIn("failed: decam_d_c28", (out / again.TOLD).read_text())
                hidden.clear()                                          # its images came back
                tell()
                self.assertEqual(len(said), 1)
                for n in ("decam_a_c28", "decam_a_c28_mba", "decam_c_c28", "decam_d_c28"):
                    again._save(n, dict(done=1.0, rules=again.RULES, new=[]))
                tell()
                self.assertEqual(said[1], "4 of 4 old searches are repeated. 0 new lead(s)")
                self.assertNotIn("failed:", (out / again.TOLD).read_text())
                # a lead whose old search was archived since stays in the list, so it counts here too
                again._save("gone", dict(done=1.0, rules=again.RULES, new=[dict(checked=False, reported=0, near_known="", score=9.0)]))
                again.tell_the_end(lambda line, kind: False)            # the summary could not be saved
                self.assertTrue(again._told())                          # not every five minutes
                os.utime(out / again.TOLD, (1, 1))
                self.assertFalse(again._told())
                tell()
                self.assertTrue(again._told())
                self.assertEqual(said[2:], ["4 of 4 old searches are repeated. 1 new lead(s), 1 of them not checked with JPL and the "
                                            "MPC yet"])
                # same numbers, other search missing: the list of names follows, no second line
                again._save("decam_d_c28", dict(tries=again.MAX_TRIES))
                tell()
                again._save("decam_d_c28", dict(done=1.0, rules=again.RULES, new=[]))
                again._save("decam_a_c28", dict(tries=again.MAX_TRIES))
                tell()
                self.assertEqual(len(said), 4)
                self.assertIn("failed: decam_a_c28", (out / again.TOLD).read_text())
                self.assertNotIn("decam_d_c28", (out / again.TOLD).read_text())

    def test_unsent_report_is_retried_when_every_repeat_failed(self):
        from hunt import again
        out, got = Path(tempfile.mkdtemp()), []
        with mock.patch.object(again, "OUT", out), mock.patch.object(again, "RUNS", self.root), \
                mock.patch.object(again, "no_new_nights", lambda s: True), mock.patch.object(again, "todo", lambda *a, **k: []):
            go = lambda: again.kick({}, {}, lambda *a: got.append(a), lambda m: None)            # noqa: E731
            go()
            self.assertEqual(got, [])                                   # nothing was ever repeated: nothing to tell
            again._save("decam_a_c28", dict(tries=again.MAX_TRIES))
            (out / again.TOLD).write_text(again.NOT_SENT + "\n")
            go()
            self.assertEqual(got, [])
            os.utime(out / again.TOLD, (1, 1))
            go()
            self.assertEqual(len(got), 1)

    def test_when_a_track_was_really_seen(self):
        """The track files hold a predicted place for every image, also those where the object was off the detector."""
        from astropy.table import Table
        from hunt import again
        d = Path(tempfile.mkdtemp())
        (d / "cands").mkdir()
        rows = [dict(id=i, status="PASS", mjd_mid=2.0) for i in (1, 2, 3)]
        Table(rows=rows).write(d / "candidates.ecsv")
        lines = "mjd,ra,dec,x,y\n1.0,0,0,-30,50\n2.0,0,0,-0.2,50\n3.0,0,0,2045.4,50\n4.0,0,0,2045.8,50\n"
        for i in (1, 2):
            (d / "cands" / f"{i:04d}_astrometry.csv").write_text(lines)
        t = again.load(d)
        self.assertEqual([list(t["t0"]), list(t["t1"])], [[2, 2, 2], [3, 3, 3]])        # 3 has no file: the others' night
        t = Table(rows=[dict(r, mjd_first=f, mjd_last=b) for r, f, b in zip(rows, (2.5, float("nan"), 1.5), (2.8, float("nan"), 2.5))])
        t.write(d / "candidates.ecsv", overwrite=True)                   # the search said it itself, except for 2
        t = again.load(d)
        self.assertEqual([list(t["t0"]), list(t["t1"])], [[2.5, 2, 1.5], [2.8, 3, 2.5]])

    def test_two_repeats_do_not_hide_each_others_lead(self):
        from hunt import again
        with mock.patch.object(again, "RUNS", self.root), mock.patch.object(again, "OUT", Path(tempfile.mkdtemp())):
            for n, t in (("decam_a_c28", 1.0), ("decam_a_c28_mba", 2.0)):
                make_run(self.root, f"{n}_again", archived=True)
                for x in (n, f"{n}_again"):
                    (self.root / x / "candidates.ecsv").write_text("")
                again._save(n, dict(done=t))
            self.assertEqual([d.name for d in again._siblings("decam_a_c28")], ["decam_a_c28_mba"])
            self.assertEqual([d.name for d in again._siblings("decam_a_c28_mba")], ["decam_a_c28", "decam_a_c28_again"])

    def test_failed_twice_is_skipped(self):
        state = {}
        lab = "[idle] false-alarm test (scrambled times) decam_a_c28_mba key=scramble:decam_a_c28_mba"
        for n in range(2):
            jobs = [dict(id=f"f{i}", status="failed", label=lab, cmd="decam-run") for i in range(n + 1)]
            msg, sub, state = self._kick(jobs, state=state)
        self.assertEqual(state["idle_attempts"]["scramble:decam_a_c28_mba"], 2)
        self.assertTrue(sub[0][2].endswith("key=scramble:decam_d_c28"))

    def test_done_without_run_is_not_repeated(self):
        # a test that exits 0 without writing a run (e.g. no short exposures) must not be queued again (2026-12-15:
        # one fast-mover search ran 38 times and used the whole day's budget)
        lab = "[idle] false-alarm test (scrambled times) decam_a_c28_mba key=scramble:decam_a_c28_mba"
        msg, sub, state = self._kick([dict(id="d1", status="done", label=lab, cmd="decam-run")])
        self.assertFalse(sub[0][2].endswith("key=scramble:decam_a_c28_mba"))

    def test_not_cached_is_skipped(self):
        sub = []
        with mock.patch("hunt.gpulock.holder", return_value=None):
            msg = self.I.kick({}, {}, [], lambda c, a, l: sub.append(l), log=lambda *a: None, runs_dir=self.root,
                              cache_check=lambda t, r: t["kind"] == "inject")
        self.assertTrue(sub[0].endswith("key=inject:decam_a_c28_mba"))

    def test_cache_check(self):
        from hunt import decam as D
        cache = Path(tempfile.mkdtemp())
        e = dict(date="2019-08-31T01:00:00", name="c4d_190831_010000_ooi_g_v1.fits.fz", image="img", mask="msk")
        with mock.patch.object(D, "CACHE", cache):
            self.assertEqual(D.missing_files([e], 28), 2)
            self.assertFalse(D.query_cached("2019-08-31"))
            img, msk = D._ccd_paths(e, 28)
            img.parent.mkdir(parents=True)
            img.write_text("x")
            msk.write_text("x")
            (cache / "queries").mkdir()
            (cache / "queries" / "2019-08-31_any.json").write_text("[]")
            self.assertEqual(D.missing_files([e], 28), 0)
            self.assertTrue(D.query_cached("2019-08-31"))
            (self.root / "decam_a_c28" / "exposures.json").write_text(json.dumps([e]))
            t = next(x for x in self.I.tasks(self.root) if x["base"] == "decam_a_c28")
            self.assertTrue(self.I.cached(t, self.root))

    def test_status_page_names_tests(self):
        from hunt import status
        j = dict(cmd="decam-run", args=["--night", "2019-08-31", "--scramble"], status="queued",
                 label="[idle] x key=scramble:decam_secret")
        out = status._job(j, 0, Path("/nonexistent"))
        self.assertEqual(out["what"], "False-alarm test (scrambled image times)")
        self.assertNotIn("secret", json.dumps(out))


if __name__ == "__main__":
    unittest.main()


class TestPrototypeTasks(unittest.TestCase):
    def test_multinight_groups_and_fast(self):
        from hunt import idle
        root = Path(tempfile.mkdtemp())
        for n in ("2019-08-31", "2019-09-01", "2019-09-09"):       # the third is 9 days later: its own group
            make_run(root, f"decam_{n}_c28", night=n)
            make_run(root, f"decam_{n}_c28_mba", night=n, vmin_arcsec_h=6.0, vmax_arcsec_h=60.0, coarse_bin=4)
        t = idle.prototype_tasks(root)
        multi = [x for x in t if x["cmd"] == "decam-multinight"]
        self.assertEqual({x["kind"] for x in multi}, {"multi", "multi-scramble", "multi-inject"})
        self.assertTrue(all(x["bases"] == ["decam_2019-08-31_c28", "decam_2019-09-01_c28"] for x in multi))
        fast = [x for x in t if x["kind"] == "fast"]
        self.assertEqual(len(fast), 3)
        a = fast[0]["args"]
        self.assertIn("--prototype", a)
        self.assertIn("--offline", a)
        self.assertEqual(a[a.index("--vmin-arcsec-h") + 1], "40")
        self.assertTrue(fast[0]["name"].endswith("_c28_fast"))
        inj = next(x for x in t if x["kind"] == "fast-inject")
        self.assertIn("--inject-trailed", inj["args"])
        # done ones drop out
        (root / multi[0]["name"]).mkdir()
        (root / multi[0]["name"] / "run.json").write_text("{}")
        self.assertNotIn(multi[0]["key"], [x["key"] for x in idle.prototype_tasks(root)])


class TestTestsFirst(unittest.TestCase):
    def test_followup_does_not_block_tests(self):
        from hunt import idle
        root = Path(tempfile.mkdtemp())
        make_run(root, "decam_a_c28_mba", n_pass=3, vmin_arcsec_h=6.0, vmax_arcsec_h=60.0, coarse_bin=4)
        jobs = [dict(id="1", status="running", cmd="followup-next", label="[autopilot] follow-up item")]
        sub = []
        with mock.patch("hunt.gpulock.holder", return_value={"what": "followup"}):
            msg = idle.kick({}, {}, jobs, lambda c, a, l: sub.append(c), log=lambda *a: None, runs_dir=root,
                            cache_check=lambda t, r: True)
            self.assertEqual(sub, [])                       # normal rule: the GPU is in use
            idle.kick({}, {}, jobs, lambda c, a, l: sub.append(c), log=lambda *a: None, runs_dir=root,
                      cache_check=lambda t, r: True, ignore_followup=True)
        self.assertEqual(sub, ["decam-run"])


class TestAB(unittest.TestCase):
    """Cleaning A/B tests (2026-12-15): only for real searches flagged search_limit; 5 variants x 3 kinds each."""
    def test_ab_tasks(self):
        from hunt import idle
        root = Path(tempfile.mkdtemp())
        d = make_run(root, "decam_a_c28", n_pass=3)
        make_run(root, "decam_b_c28", night="2019-09-01", n_pass=9)                    # not flagged: no A/B
        rj = json.loads((d / "run.json").read_text())
        rj["flags"] = [dict(level="warn", code="search_limit", msg="...")]
        (d / "run.json").write_text(json.dumps(rj))
        t = idle.ab_tasks(root)
        self.assertEqual(len(t), len(idle.AB_VARIANTS) * 3)
        self.assertEqual({x["base"] for x in t}, {"decam_a_c28"})
        lim = next(x for x in t if x["key"] == "ab:limit:decam_a_c28")
        self.assertIn("10000", lim["args"])
        self.assertIn("--prototype", lim["args"])
        self.assertIn("--offline", lim["args"])
        (root / "decam_a_c28_ab-base").mkdir()
        (root / "decam_a_c28_ab-base" / "run.json").write_text("{}")
        self.assertEqual(len(idle.ab_tasks(root)), len(idle.AB_VARIANTS) * 3 - 1)   # done ones drop out
        (root / "decam_a_c28_ab-base" / "run.json").write_text('{"status": "incomplete"}')
        self.assertEqual(len(idle.ab_tasks(root)), len(idle.AB_VARIANTS) * 3)       # cut off by a reboot: again


class TestLoaderOpts(unittest.TestCase):
    def test_only_changed_options_passed(self):
        import argparse
        from hunt.cli import _loader_opts
        self.assertEqual(_loader_opts(argparse.Namespace(bkg_mesh=None, mask_grow=0, drop_noisy=0.0)), {})
        self.assertEqual(_loader_opts(argparse.Namespace()), {})               # old runs' settings
        self.assertEqual(_loader_opts(argparse.Namespace(bkg_mesh=32, mask_grow=3, drop_noisy=0.2)),
                         dict(bkg_mesh=32, mask_grow=3, drop_noisy=0.2))
