"""The worker that keeps asking JPL and the MPC until every lead has an answer (hunt/idcheck.py). Offline."""
import json
import os
import time

import requests
from astropy.table import Table

from helpers import TempCase
from hunt import export, idcheck as I, mpc as M

H = 3600
OLD, NEW = "decam_2015-02-10_1.0_+2.0_c28", "decam_2019-08-31_1.0_+2.0_c34"


class IdCheck(TempCase):
    def setUp(self):
        super().setUp()
        self.patch_all((I, "DATA", self.tmp), (M, "CACHE", self.tmp / "cache"), (I, "MAX_POSITIONS", 6))
        self.silent, self.jpl, self.asked = set(), [], []

        def sb(*a):
            self.asked.append(a)
            if "JPL" in self.silent:
                raise requests.ReadTimeout("busy")
            return self.jpl, {}

        def cached(kind, body, fetch):
            if "MPC" in self.silent:
                raise requests.ConnectionError("down")
            return {"results": {ln: [] for ln in body["obs"]}}, False
        self.patch(M, "sb_ident", side_effect=sb)
        self.patch(M, "_cached", side_effect=cached)
        self.now = time.time()

    def run_dir(self, name, n=3, checked=None, **settings):
        """n leads; checked: what the search's own check of the first two leads got (None = it never ran)."""
        d = self.tmp / "runs" / name
        (d / "cands").mkdir(parents=True)
        rows = [dict(id=i, status="PASS", known="", lh=50. - i, mag=23., ra_rate=20., dec_rate=1., mjd_mid=57063.1,
                     ra_mid=10. + i * .01, dec_mid=0.) for i in range(1, n + 1)]
        info = dict(survey="decam", night=name[6:16], settings=settings)
        if checked is not None:
            for r in rows:
                r.update(mpc_dup=0 if r["id"] <= 2 else -1, jpl_match="", jpl_possible="")
            info["mpc_check"] = dict(checked)
            t = Table(rows=[dict(id=i, status="PASS", jpl_match="", jpl_possible="", mpc_dup=0) for i in (1, 2)])
            t.meta.update(checked)
            t.write(d / "mpc_check.ecsv")
        Table(rows=rows).write(d / "candidates.ecsv")
        for r in rows:
            Table(dict(mjd=[57063.05, 57063.1, 57063.15], ra=[r["ra_mid"]] * 3, dec=[0.] * 3)).write(
                d / "cands" / f"{r['id']:04d}_astrometry.csv", format="ascii.csv")
        (d / "run.json").write_text(json.dumps(info))
        os.utime(d / "run.json", (self.now - 7 * H,) * 2)
        return d

    def next(self, hours=0.):
        return I.run_next(log=lambda *a: None, now=self.now + hours * H)

    def test_which_leads_are_open(self):
        ok, bad = dict(jpl_ok=True, cnd_ok=True), dict(jpl_ok=False, cnd_ok=True)
        self.assertEqual(I.open_leads(self.run_dir("decam_a", 3, ok)), [3])              # beyond the strongest 200
        self.assertEqual(I.open_leads(self.run_dir("decam_b", 3, bad)), [1, 2, 3])       # JPL was silent
        self.assertEqual(I.open_leads(self.run_dir("decam_c", 2)), [1, 2])               # never checked
        self.assertEqual(I.open_leads(self.run_dir("decam_d", 2, scramble=True)), [])
        d = self.run_dir("decam_e", 2)
        (d / "ARCHIVED").touch()
        self.assertEqual(I.open_leads(d), [])

    def test_goes_on_until_every_lead_has_an_answer(self):
        d = self.run_dir(NEW, 5, dict(jpl_ok=False, cnd_ok=True))
        self.jpl = [dict(name="2000 AA1", ra=10.05, dec=0., ra_rate=20., dec_rate=1., V=23.)]
        self.assertEqual(self.next(), "answered")                    # 2 leads of 3 positions fit in one job
        self.assertEqual(I.open_leads(d), [3, 4, 5])
        self.assertEqual({k: export._identity(d)[k] for k in (1, 2)}, {1: export.ID_NEW, 2: export.ID_NEW})
        self.assertFalse(json.loads((d / "run.json").read_text())["mpc_check"]["jpl_ok"])       # not complete yet
        self.assertEqual([self.next(), self.next(), self.next()], ["answered", "answered", "nothing"])
        info = json.loads((d / "run.json").read_text())
        self.assertTrue(info["mpc_check"]["jpl_ok"] and info["mpc_check"]["cnd_ok"])
        self.assertNotIn("identity_check_incomplete", [f["code"] for f in info.get("flags", [])])
        self.assertEqual(str(Table.read(d / "candidates.ecsv")["known"][4]), "2000 AA1")
        self.assertEqual(len(set(self.asked)), 1)                    # every batch uses the same JPL question
        self.assertEqual((I.shown()["leads"], I.shown()["named"]), (0, 1))

    def test_no_answer_comes_back_later_and_never_gives_up(self):
        d = self.run_dir(NEW, 1)
        before = (d / "candidates.ecsv").read_bytes()
        self.silent, t = {"JPL"}, 0
        for wait in (6, 12, 24, 48, 72, 72, 72):
            self.assertEqual(self.next(t), "no answer")
            self.assertEqual(self.next(t + wait - 1), "later")
            t += wait
        self.assertEqual((d / "candidates.ecsv").read_bytes(), before)
        self.silent = set()
        self.assertEqual(self.next(t), "answered")

    def test_a_silent_service_gets_a_rest_but_old_nights_dont_stop_the_others(self):
        self.silent = {"JPL"}
        for name in (OLD, OLD + "_mba"):
            self.run_dir(name, 1)
        self.next(), self.next()
        self.assertNotIn("next", I.load())
        self.silent = {"MPC"}
        for name in (NEW, NEW + "_mba"):
            self.run_dir(name, 1)
        self.next(), self.next()
        self.assertGreater(I.load()["next"], self.now + 5 * H)

    def test_objects_seen_on_several_nights_go_first(self):
        self.run_dir(NEW, 3)
        d = self.run_dir(OLD, 3)
        (self.tmp / "links").mkdir()
        Table(rows=[dict(run=OLD, id=3)]).write(self.tmp / "links/links.ecsv")
        (d / "notes.json").write_text(json.dumps({"1": dict(label="artefact")}))
        self.assertEqual([(rd.name, ids) for rd, ids in I.waiting()], [(OLD, [3, 2, 1]), (NEW, [1, 2, 3])])

    def test_old_and_newer_nights_take_turns(self):
        for name in (OLD, OLD + "_mba", NEW, NEW + "_mba"):
            self.run_dir(name, 1)
        done, check = [], M.check_run
        self.patch(M, "check_run", side_effect=lambda rd, **kw: done.append(rd.name[6:10]) or check(rd, **kw))
        for _ in range(4):
            self.next()
        self.assertEqual(sorted(done[:2]) + sorted(done[2:]), ["2015", "2019"] * 2)

    def test_searched_again_meanwhile_writes_nothing(self):
        d = self.run_dir(NEW, 1)

        def new_search(*a):
            t = Table.read(d / "candidates.ecsv")
            t["ra_mid"] = 11.
            t.write(d / "candidates.ecsv", overwrite=True)
            return [], {}
        M.sb_ident.side_effect = new_search
        self.assertEqual(self.next(), "no answer")
        self.assertFalse((d / "mpc_check.ecsv").exists())

    def test_a_lead_without_track_file_does_not_block_the_rest(self):
        d = self.run_dir(NEW, 2)
        (d / "cands/0001_astrometry.csv").unlink()
        self.assertEqual(self.next(), "answered")
        self.assertEqual(I.open_leads(d), [1])
        self.assertEqual(self.next(1), "later")

    def test_kick_is_paced(self):
        sent, state, cfg = [], {}, dict(enabled=True, idcheck_per_day=2)
        day = 86400 * 20000.
        kick = lambda m, jobs=(): I.kick(cfg, state, jobs, lambda *a: sent.append(a), lambda *a: None, now=day + m * 60)
        self.assertEqual(kick(0, [dict(cmd="mpc-check", status="running")]), "a check is already queued or running")
        self.assertEqual([kick(m) for m in (0, 10, 30, 60)], ["queued", "waiting for the gap between checks", "queued",
                                                             "today's checks are used"])
        self.assertEqual(sent[0][:2], ("mpc-check", ["--next"]))
        self.assertEqual(kick(24 * 60), "queued")


class AskJpl(TempCase):
    """Old dates time out at JPL: the question is split, and every try gets further."""

    def setUp(self):
        super().setUp()
        self.patch_all((M, "CACHE", self.tmp), (M.locks, "DIR", self.tmp / "locks"))
        self.asked, self.slow = [], set()

        def get(url, headers, timeout, params):
            self.asked.append(params)
            self.assertIn("github.com", headers["User-Agent"])                    # JPL wants a contact
            self.assertIsNotNone(M.locks.holder("jpl"))                           # and one request at a time
            part = (params.get("sb-ns", params.get("sb-kind", "all")) + " " + params.get("sb-cdata", "")).strip()
            if part in self.slow:
                raise requests.ReadTimeout("400 s")
            row = [part, "00:40:00.0", "-01 00'00\"", 0, 0, 0, "20", "1", "2"]
            return type("R", (), dict(json=lambda s: dict(n_second_pass=1, data_second_pass=[row]), status_code=200,
                                      raise_for_status=lambda s: None))()
        self.patch(M.requests, "get", side_effect=get)

    def ask(self, mjd):
        self.asked.clear()
        return {r["name"] for r in M.sb_ident(10, -1, .1, .1, mjd, "W84")[0]}

    def test_split(self):
        self.assertEqual((self.ask(61000.), len(self.asked)), ({"all"}, 1))       # recent: one question, as before
        sizes = [f"{ns} {c}" for ns in "nu" for c in M._SIZES]
        self.slow = {sizes[1]}
        with self.assertRaises(requests.Timeout):
            self.ask(57063.)
        self.assertEqual(self.ask(57063.), {"c", *sizes} - {sizes[1]} | {f"n {c}" for c in M._FINER[M._SIZES[1]]})
        self.assertEqual(len(self.asked), 3 + 4 + 1)          # the finer parts + what was not asked yet; the rest is kept
        self.ask(57063.)
        self.assertEqual(self.asked, [])

    def test_sizes_leave_no_gap(self):
        """Every orbit size (and an unknown one) is in exactly one part, at both levels."""
        ops = dict(LT=lambda a, v: a is not None and a < float(v), GE=lambda a, v: a is not None and a >= float(v),
                   ND=lambda a, v=None: a is None)

        def inside(c, a):
            (how, rules), = json.loads(c).items()
            hits = [ops[r.split("|")[1]](a, *r.split("|")[2:]) for r in rules]
            return any(hits) if how == "OR" else all(hits)
        for a in (None, -5., .7, 2.29, 2.3, 2.45, 2.5, 2.6, 2.75, 2.8, 2.99, 3., 3.13, 40.):
            self.assertEqual(sum(inside(c, a) for c in M._SIZES), 1, a)
            self.assertEqual(sum(inside(f, a) for c in M._SIZES for f in M._FINER[c]), 1, a)
            self.assertEqual([c for c in M._SIZES if inside(c, a)],
                             [c for c in M._SIZES if any(inside(f, a) for f in M._FINER[c])], a)
