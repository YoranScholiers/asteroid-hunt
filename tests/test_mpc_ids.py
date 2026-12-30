"""mpc-check --ids (2026-12-22): the identity check of CHOSEN candidates, also beyond the strongest 200, leaving
every other row and the run's own check record as they are. Synthetic and offline: JPL and the MPC are mocked."""
import json
import unittest
from unittest.mock import patch

import numpy as np
from astropy.table import Table
from astropy.time import Time

from helpers import TempCase
from hunt import mpc as M, provenance as P

N = 210


class ChosenIds(TempCase):
    def setUp(self):
        super().setUp()
        self.run = self.tmp / "decam_2000-01-02_10.0_+0.0_c05"
        (self.run / "cands").mkdir(parents=True)
        (self.run / "run.json").write_text(json.dumps(dict(survey="decam", night="2000-01-02")))
        (self.run / "exposures.json").write_text("[]")
        rows = [dict(id=i, status="PASS", known="", lh=1000. - i, mag=23., ra_rate=20., dec_rate=1.,
                     mjd_mid=51545.1, ra_mid=10. + i * 1e-3, dec_mid=0.) for i in range(1, N + 1)]
        Table(rows=rows).write(self.run / "candidates.ecsv")
        for r in rows:
            Table(dict(mjd=[51545.05, 51545.1, 51545.15], ra=[r["ra_mid"]] * 3, dec=[0.] * 3)).write(
                self.run / "cands" / f"{r['id']:04d}_astrometry.csv", format="ascii.csv")
        self.patch(M, "CACHE", self.tmp / "cache")
        M.CACHE.mkdir()
        self.jpl = []                                   # catalogued objects JPL 'finds'
        self.dups = set()                               # candidate ids the MPC has published observations for
        self.fail = None

    def lookups(self):
        def sb(*a, **k):
            if self.fail == "jpl":
                raise TimeoutError("JPL busy")
            return self.jpl, {}

        def cached(kind, body, fetch):
            if self.fail == "mpc":
                raise TimeoutError("MPC busy")
            cid = lambda ln: int(ln[ln.index("ah") + 2:ln.index("ah") + 7])
            res = {ln: ([{"obs80": "     K00A01A"}] if cid(ln) in self.dups else []) for ln in body["obs"]}
            return {"results": res}, False
        return patch.object(M, "sb_ident", side_effect=sb), patch.object(M, "_cached", side_effect=cached)

    def check(self, **kw):
        a, b = self.lookups()
        with a, b:
            return M.check_run(self.run, log=lambda *x: None, **kw)

    def state(self):
        return (Table.read(self.run / "candidates.ecsv"), Table.read(self.run / "mpc_check.ecsv"),
                json.loads((self.run / "run.json").read_text()))

    def test_default_checks_the_strongest_200(self):
        self.check()
        c, m, info = self.state()
        self.assertEqual(len(m), 200)
        self.assertNotIn(205, set(m["id"]))
        self.assertTrue(info["mpc_check"]["jpl_ok"] and info["mpc_check"]["cnd_ok"])
        self.assertNotIn("mpc_check_partial", info)

    def test_chosen_beyond_200_only_that_row_changes(self):
        self.check()
        c0, m0, info0 = self.state()
        gen = P.generation(self.run)
        self.dups = {205}
        self.check(ids=[205])
        c, m, info = self.state()
        self.assertEqual(P.generation(self.run), gen)              # annotations only: same fingerprint
        self.assertEqual(len(m), 201)
        r = m[m["id"] == 205][0]
        self.assertEqual(int(r["mpc_dup"]), 3)
        self.assertEqual(str(c[c["id"] == 205][0]["status"]), "REPORTED")
        for i in range(N):                                         # every other candidate as it was
            if int(c0["id"][i]) == 205:
                continue
            for col in c0.colnames:
                self.assertEqual(str(c[col][i]), str(c0[col][i]), (col, i))
        old = {int(x["id"]): x for x in m0}
        for x in m:
            if int(x["id"]) != 205:
                self.assertEqual([str(v) for v in x], [str(v) for v in old[int(x["id"])]])
        self.assertEqual(info["mpc_check"], info0["mpc_check"])    # the whole run's record is kept
        self.assertEqual(info["mpc_check_partial"][0]["ids"], [205])
        self.assertEqual(m.meta["jpl_ok"], m0.meta["jpl_ok"])

    def test_known_match_beyond_200(self):
        self.jpl = [dict(name="2000 AA1", ra=10. + 207e-3, dec=0., ra_rate=20., dec_rate=1., V=23.)]
        self.check(ids=[207])
        c, m, _ = self.state()
        self.assertEqual((str(c[c["id"] == 207][0]["status"]), str(c[c["id"] == 207][0]["known"])),
                         ("KNOWN", "2000 AA1"))
        self.assertEqual(str(c[c["id"] == 207][0]["jpl_match"]), "2000 AA1")       # was cut to its first letter

    def test_failed_lookup_writes_nothing(self):
        self.check()
        before = {f: (self.run / f).read_bytes() for f in ("candidates.ecsv", "mpc_check.ecsv", "run.json")}
        for what in ("jpl", "mpc"):
            self.fail = what
            self.assertIsNone(self.check(ids=[205]))
            self.assertEqual({f: (self.run / f).read_bytes() for f in before}, before, what)

    def test_grouped_images_are_asked_at_the_time_of_an_image(self):
        """2026-12-30: four images per epoch, 3 min apart: the mean time is 90 s from every image, so the MPC (60 s) could
        never say 'reported'. Such old answers count as not given."""
        images = 51545.0 + np.arange(12) * 180 / 86400
        (self.run / "exposures.json").write_text(json.dumps([dict(date=Time(m, format="mjd").isot + "Z") for m in images]))
        epochs = images.reshape(3, 4).mean(axis=1)
        for i in range(1, N + 1):
            Table(dict(mjd=epochs, ra=(359.999 + (epochs - epochs[1]) * 10) % 360, dec=[0.] * 3)).write(
                self.run / "cands" / f"{i:04d}_astrometry.csv", format="ascii.csv", overwrite=True)
        got, right = M.image_positions(self.run, Table.read(self.run / "cands" / "0001_astrometry.csv"))
        self.assertTrue(right and np.allclose([g[0] for g in got], images, atol=1e-7))
        self.assertTrue(np.allclose([(g[1] - 359.999 + 180) % 360 - 180 for g in got], (images - epochs[1]) * 10, atol=1e-5))
        asked = []
        real = M.obs80
        with patch.object(M, "obs80", side_effect=lambda d, m, *a: asked.append(m) or real(d, m, *a)):
            self.check()
        self.assertLess(max(np.min(np.abs(images - m)) for m in asked) * 86400, 0.1)
        c, m, _ = self.state()
        self.assertEqual(M.unanswered(c, m), list(range(201, 211)))
        m.meta["wrong_times"] = True                                    # an old table, asked at the wrong times
        self.assertEqual(len(M.unanswered(c, m)), N)
        m.write(self.run / "mpc_check.ecsv", overwrite=True)
        self.check(ids=[5])
        c, m, _ = self.state()
        self.assertEqual(len(M.unanswered(c, m)), N - 1)
        from hunt import followup as F                                  # and no alert may say "every check answered"
        self.patch(F, "RUNS", self.tmp)
        self.assertEqual(F._discovery_checked(self.run.name, self.state()[2]), {5})
        # one image per epoch: asked at the epochs, as before
        Table(dict(mjd=images[:5], ra=[1.] * 5, dec=[0.] * 5)).write(self.run / "cands" / "0002_astrometry.csv", overwrite=True)
        self.assertEqual(len(M.image_positions(self.run, Table.read(self.run / "cands" / "0002_astrometry.csv"))[0]), 5)

    def test_every_image_is_within_reach_of_a_question(self):
        track = lambda t: Table(dict(mjd=t, ra=[1.] * len(t), dec=[0.] * len(t)))                       # noqa: E731
        for step, name, exptime, questions in ((90, "c4d_1", 60, 6), (30, "c4d_1", 20, 3), (400, "c4d_1", 300, 12), (400, "2360038p", 300, 12)):
            mid = 51545.0 + np.arange(12) * step / 86400
            start = mid - (0 if name.startswith("c4d") else exptime / 2 / 86400)                       # CFHT lists the start
            (self.run / "exposures.json").write_text(json.dumps(
                [dict(name=name, exptime=exptime, date=Time(m, format="mjd").isot) for m in start]))
            got, right = M.image_positions(self.run, track(mid.reshape(6, 2).mean(axis=1)))
            asked = np.array([g[0] for g in got])
            self.assertEqual((len(asked), right), (questions, True))
            self.assertLess(np.max(np.min(np.abs(mid[:, None] - asked[None]), axis=1)) * 86400, 60)
            self.assertEqual([g[0] for g in M.image_positions(self.run, track(mid))[0]], list(mid))     # one image per epoch
        # pairs with a long wait inside and a short one between them: every mean is 90 s from an image
        mid = 51545.0 + np.ravel([(k * 210, k * 210 + 180) for k in range(24)]) / 86400
        write = lambda m: (self.run / "exposures.json").write_text(json.dumps(                              # noqa: E731
            [dict(name="c4d_1", date=Time(x, format="mjd").isot) for x in m]))
        write(mid)
        asked = np.array([g[0] for g in M.image_positions(self.run, track(mid.reshape(24, 2).mean(axis=1)))[0]])
        self.assertLess(np.max(np.min(np.abs(mid[:, None] - asked[None]), axis=1)) * 86400, 60)
        mid = 51545.0 + np.arange(40) * 150 / 86400
        write(mid)
        self.assertEqual(len(M.image_positions(self.run, track(np.delete(mid, [3, 9, 10, 11, 20, 25, 30, 33])))[0]), 40)     # noisy ones left out
        # groups of three around their middle image, some close together, some not
        start, uneven = 0, []
        for g in range(16):
            step = 90 if g < 6 else 45
            uneven.append([start, start + step, start + 2 * step])
            start += 3 * step + 60
        uneven = 51545.0 + np.array(uneven) / 86400
        write(uneven.ravel())
        asked = np.array([g[0] for g in M.image_positions(self.run, track(uneven.mean(axis=1)))[0]])
        self.assertLess(np.max(np.min(np.abs(uneven.ravel()[:, None] - asked[None]), axis=1)) * 86400, 60)
        self.assertFalse(M.image_positions(self.run, track(mid + 5))[1])                            # images of another night
        write(mid)
        self.assertGreater(len(M.image_positions(self.run, track(mid[:39].reshape(13, 3).mean(axis=1)))[0]), 38)     # groups of three
        (self.run / "exposures.json").write_text("half a fi")
        self.assertFalse(M.image_positions(self.run, track(mid))[1])
        self.check()
        c, m, _ = self.state()
        self.assertFalse(m.meta["image_times"])
        m.meta["wrong_times"] = True                                    # a marked table stays marked after such a check
        m.write(self.run / "mpc_check.ecsv", overwrite=True)
        self.check()
        c, m, _ = self.state()
        self.assertEqual(len(M.unanswered(c, m)), N)

    def test_whole_check_keeps_answers_that_came_in_meanwhile(self):
        a, b = self.lookups()
        busy = []

        def jpl(*x, **k):
            if not busy:
                busy.append(1)
                M.check_run(self.run, ids=[205], log=lambda *x: None)
            return [], {}
        with b, patch.object(M, "sb_ident", side_effect=jpl):
            M.check_run(self.run, log=lambda *x: None)
        c, m, _ = self.state()
        self.assertEqual((len(m), 205 in M.unanswered(c, m), 206 in M.unanswered(c, m)), (201, False, True))
        busy.clear()

        def jpl_down(*x, **k):                                          # the whole check fails, the one of lead 5 did not
            if not busy:
                busy.append(1)
                self.dups = {5}
                M.check_run(self.run, ids=[5], log=lambda *x: None)
                self.dups = set()
                raise TimeoutError
            return [], {}
        with b, patch.object(M, "sb_ident", side_effect=jpl_down):
            M.check_run(self.run, log=lambda *x: None)
        c, m, _ = self.state()
        self.assertEqual((str(c["status"][4]), len(m), M.answered(m)), ("REPORTED", 200, {5}))

    def test_whole_check_never_puts_an_old_list_back(self):
        """The run is searched again while JPL is thinking (Astra-style review, 2026-12-30)."""
        a, b = self.lookups()

        def again(*x, **k):
            t = Table.read(self.run / "candidates.ecsv")[:5]
            t["ra_mid"] += 1
            t.write(self.run / "candidates.ecsv", overwrite=True)
            return [], {}
        with b, patch.object(M, "sb_ident", side_effect=again):
            self.assertIsNone(M.check_run(self.run, log=lambda *x: None))
        self.assertEqual(len(Table.read(self.run / "candidates.ecsv")), 5)
        self.assertFalse((self.run / "mpc_check.ecsv").exists())

    def test_unknown_id_is_a_clear_error(self):
        with self.assertRaisesRegex(ValueError, "no such candidate"):
            self.check(ids=[999])

    def test_partial_without_an_earlier_full_check(self):
        self.check(ids=[3])
        c, m, info = self.state()
        self.assertEqual(list(m["id"]), [3])
        self.assertNotIn("mpc_check", info)                        # no claim that the whole run was checked


if __name__ == "__main__":
    unittest.main()
