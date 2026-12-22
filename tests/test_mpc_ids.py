"""mpc-check --ids (2026-12-22): the identity check of CHOSEN candidates, also beyond the strongest 200, leaving
every other row and the run's own check record as they are. Synthetic and offline: JPL and the MPC are mocked."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from astropy.table import Table

from hunt import mpc as M, provenance as P

N = 210


class ChosenIds(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name) / "decam_2000-01-02_10.0_+0.0_c05"
        (self.run / "cands").mkdir(parents=True)
        (self.run / "run.json").write_text(json.dumps(dict(survey="decam", night="2000-01-02")))
        (self.run / "exposures.json").write_text("[]")
        rows = [dict(id=i, status="PASS", known="", lh=1000. - i, mag=23., ra_rate=20., dec_rate=1.,
                     mjd_mid=51545.1, ra_mid=10. + i * 1e-3, dec_mid=0.) for i in range(1, N + 1)]
        Table(rows=rows).write(self.run / "candidates.ecsv")
        for r in rows:
            Table(dict(mjd=[51545.05, 51545.1, 51545.15], ra=[r["ra_mid"]] * 3, dec=[0.] * 3)).write(
                self.run / "cands" / f"{r['id']:04d}_astrometry.csv", format="ascii.csv")
        p = patch.object(M, "CACHE", Path(tmp.name) / "cache")
        p.start()
        self.addCleanup(p.stop)
        (Path(tmp.name) / "cache").mkdir()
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

    def test_failed_lookup_writes_nothing(self):
        self.check()
        before = {f: (self.run / f).read_bytes() for f in ("candidates.ecsv", "mpc_check.ecsv", "run.json")}
        for what in ("jpl", "mpc"):
            self.fail = what
            self.assertIsNone(self.check(ids=[205]))
            self.assertEqual({f: (self.run / f).read_bytes() for f in before}, before, what)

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
