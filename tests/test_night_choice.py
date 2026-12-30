"""Which new nights the autopilot picks: finished, short and already listed nights take no place in the daily limit
(real cases of 2026-12-25), and images that are broken at the archive are not fetched again and again."""
import json
import threading
import time
import unittest
from unittest import mock

from hunt import autopilot as A
from hunt import collect as W
from hunt import decam as D
from hunt.ledger import Ledger
from hunt.server import make_handler
from helpers import TempCase, serve

ADMIN = "a" * 40
NORTH = ["2013-02-09", "2013-02-11", "2013-02-12", "2015-02-07", "2015-02-09", "2015-02-11"]


def images(night, n, filt="g", exptime=100):
    return [dict(image=f"i{night}{filt}{k}", mask=f"m{night}{filt}{k}", name=f"c4d_{night}_{filt}{k:03d}_ooi_{filt}_v1.fits.fz",
                 date=f"{night}T01:00:00", exptime=exptime, filter=filt, ra=1., dec=1., proposal="P") for k in range(n)]


def row(night, ra=150.1, dec=2.2, n=30):
    return dict(night=night, ra=ra, dec=dec, n=n, proposal="P", filters=["g "], beta=1.0)


class Nights(TempCase):
    """An autopilot with its own data folder, a real work server, and image lists held in self.lists."""
    def setUp(self):
        super().setUp()
        self.today = "2026-12-25"
        self.L = Ledger(self.tmp / "l.sqlite")
        url, stop = serve(make_handler(self.L, {ADMIN: {"name": "home", "admin": True}}))
        self.addCleanup(stop)
        self.cfg = dict(A.DEFAULTS, enabled=True, nights_per_day=6, ccds="27,28", max_beta=90, min_gal_b=0, min_n=5,
                        min_free_gb=0, workserver=dict(url=url, admin_token=ADMIN, feed=True))
        self.lists, self.cached = {}, set()
        plans = self.tmp / "plans"
        for name, value in (("DATA", self.tmp), ("STATE", self.tmp / "state.json"), ("PLAN", plans / "p.ecsv"),
                            ("SHORT", plans / "short.json"), ("SEQUENCES", self.tmp / "seq.json")):
            self.patch(A, name, value)
        for name in ("notify_jobs", "notify", "digest"):
            self.patch(A, name, lambda *a, **k: None)
        self.patch(A, "config", lambda: self.cfg)
        self.patch(A, "_api", lambda *a, **k: [])
        self.patch(D, "query_cached", lambda night, prop=None: night in self.lists)
        self.patch(D, "find_exposures", lambda night, *a, **k: self.lists[night])
        self.patch(D, "missing_files", lambda ex, ccd: 0 if ex[0]["date"][:10] in self.cached else 2)
        self.patch(D.requests, "request", side_effect=AssertionError("contacted the archive"))

    def seq(self, *rows):
        A.SEQUENCES.write_text(json.dumps(list(rows)))

    def finish(self, night, ra="150.1", dec="+2.2"):
        for ccd in (27, 28):
            d = self.tmp / "runs" / f"decam_{night}_{ra}_{dec}_c{ccd}"
            d.mkdir(parents=True)
            (d / "candidates.ecsv").write_text("")
            (d / "run.json").write_text("{}")

    def tick(self, day=None):
        A._save(A.STATE, dict(A._load(A.STATE, {})))
        class Clock(A.datetime):
            @classmethod
            def now(cls, tz=None):
                return cls.fromisoformat((day or self.today) + "T12:00:00+00:00")
        with mock.patch.object(A, "datetime", Clock):
            A._tick(lambda *a: None, False)
        return A._load(A.STATE, {})["nights_queued"].get(day or self.today, 0)

    def listed(self):
        with self.L._db() as db:
            return sorted(r["key"].split(":")[1][:10] for r in db.execute("select key from units"))


class TestChoice(Nights):
    def test_finished_northern_nights_are_finished(self):
        for n in NORTH:
            self.finish(n)
        self.finish("2019-08-31", "348.7", "-6.0")
        self.finish("2014-01-01", "10.0", "3.0")            # a name from before the sign was written
        self.assertIn("2015-02-07_150.1_+2.2_c27", A._all_done())
        self.assertIn("2019-08-31_348.7_-6.0_c28", A._all_done())
        self.assertIn("2014-01-01_10.0_+3.0_c27", A._all_done())
        self.seq(*[row(n) for n in NORTH], row("2020-05-01", 200., -5.))
        self.tick()
        self.assertEqual(self.listed(), ["2020-05-01"])
        # cut off after it wrote its list (2026-12-30): not finished
        (self.tmp / "runs" / "decam_2015-02-07_150.1_+2.2_c27" / "run.json").write_text('{"status": "incomplete"}')
        self.assertNotIn("2015-02-07_150.1_+2.2_c27", A._all_done())

    def test_night_whose_worker_died_twice_frees_its_place(self):
        """2026-12-30: such a unit was never reported, and took a place of every day after."""
        r, clock = row("2020-01-01", 20., -5.), [time.time()]
        self.L.now = lambda: clock[0]
        self.seq(r)
        self.assertEqual(self.tick(), 1)
        for _ in range(2):
            self.L.claim("laptop")
            clock[0] += 4 * 3600
        self.assertIsNone(self.L.claim("pc"))
        told = []
        with mock.patch.object(W, "STATE", self.tmp / "st.json"):
            W.collect(self.cfg, lambda m: None, plan_failed=A.PLAN.with_suffix(".failed"), tell=told.append)
            W.collect(self.cfg, lambda m: None, plan_failed=A.PLAN.with_suffix(".failed"), tell=told.append)
        self.assertEqual(len(told), 1)
        self.assertIn("claim expired", told[0])
        self.assertEqual(self.tick("2026-12-26"), 0)

    def test_short_nights_give_their_place_away(self):
        self.lists = {"2016-03-10": images("2016-03-10", 6, "z") + images("2016-03-10", 15, "N9"),
                      "2016-03-11": images("2016-03-11", 2, "z") + images("2016-03-11", 5, "VR"),
                      "2016-03-08": images("2016-03-08", 6, "g") + images("2016-03-08", 6, "r") + images("2016-03-08", 8, "i"),
                      "2020-05-01": images("2020-05-01", 10)}
        self.seq(*[row(n) for n in self.lists], row("2021-01-01", 100., 10.))    # the last one: list not cached
        self.assertEqual(self.tick(), 2)
        self.assertEqual(self.listed(), ["2020-05-01", "2021-01-01"])
        short = json.loads(A.SHORT.read_text())
        self.assertEqual({k[:10]: (v["images"], v["filter"]) for k, v in short.items()},
                         {"2016-03-10": (6, "z"), "2016-03-11": (5, "VR"), "2016-03-08": (8, "i")})
        self.lists["2021-01-01"] = images("2021-01-01", 9)              # learned when it came up
        self.tick()
        self.assertEqual(len(json.loads(A.SHORT.read_text())), 4)

    def test_night_on_the_list_is_not_counted_again(self):
        rows = [row(f"2020-0{k}-01", 20. * k, -5.) for k in range(1, 9)]
        self.seq(*rows)
        W.feed_one(self.cfg, rows[0], [27, 28])                         # listed before this was remembered
        self.tick()
        self.tick()
        self.assertEqual(self.tick(), 6)                                # six really new ones, never more
        self.assertEqual(len(self.listed()), 7)
        self.tick()
        self.assertEqual(len(self.listed()), 7)

    def test_last_field_of_the_day_never_passes_the_limit(self):
        self.seq(*[row(f"2020-{m:02d}-0{k}", 20. * m, -5.) for m in range(1, 5) for k in (1, 2, 3, 4)[:3 if m < 2 else 2]])
        for _ in range(3):                                              # fields of 3 + 2 + 2 + 2 nights
            used = self.tick()
        self.assertEqual((used, len(self.listed())), (5, 5))

    def test_same_night_twice_in_the_plan(self):
        twice = [dict(night="2020-01-01", ra=20.0, dec=-5.0, proposal=p) for p in "PQ"]
        self.assertEqual([W.feed_one(self.cfg, r, [27, 28])[1] for r in twice], [True, False])

    def test_waiting_nights_count_on_the_day_they_are_downloaded(self):
        self.seq(*[row(f"2020-{m:02d}-01", 20. * m, -5.) for m in range(1, 13)])
        self.assertEqual(self.tick(), 6)
        for _ in range(2):                                               # two of the six are done the same day
            k = self.L.claim("pc")["key"]
            self.L.finish("pc", k, True)
        self.assertEqual(self.tick("2026-12-26"), 6)                      # four still to come + two new ones
        self.assertEqual(len(self.listed()), 8)

    def test_cached_night_costs_nothing(self):
        self.lists = {"2020-01-01": images("2020-01-01", 12)}
        self.cached = {"2020-01-01"}
        self.seq(row("2020-01-01", 20., -5.))
        self.assertEqual(self.tick(), 0)
        self.assertEqual(self.listed(), ["2020-01-01"])

    def test_dry_run_changes_nothing(self):
        self.seq(row("2020-01-01", 20., -5.))
        A._tick(lambda *a: None, True)
        self.assertEqual((self.listed(), A._load(A.STATE, {})["nights_queued"]), ([], {}))


class TestBroken(TempCase):
    """CCD 29 of c4d_210508_032750 (night 2021-05-07): arrives complete, cannot be read, was fetched four times."""
    def setUp(self):
        super().setUp()
        self.patch(D, "CACHE", self.tmp)
        self.patch(D, "_shifts", {})
        self.e = dict(images("2021-05-08", 1, "VR")[0], name="c4d_210508_032750_ooi_VR_v1.fits.fz")
        self.img, self.msk = D._ccd_paths(self.e, 29)
        self.asked, self.ccd, self.error = [], -1, None
        self.patch(D, "_download", self.download)
        self.patch(D, "_file_ccdnum", lambda p: 29 if p == self.msk else self.ccd)

    def download(self, url, dest):
        if dest.exists():
            return
        self.asked.append("mask" if dest == self.msk else "image")
        if self.error and dest != self.msk:
            raise self.error
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("x")

    def fetch(self, times=1):
        for _ in range(times):
            r = D._fetch_one(self.e, 29, lambda m: None)
        return r

    def test_left_alone_for_30_days(self):
        self.assertIsNone(self.fetch(5))
        self.assertEqual(self.asked.count("image"), D.BROKEN_AFTER)
        self.assertEqual(D.missing_files([self.e], 29), 0)                # nothing left to download: the night is complete
        with mock.patch.object(D.time, "time", return_value=time.time() + 31 * 86400):
            self.assertEqual(D.missing_files([self.e], 29), 1)
            self.fetch(3)
            self.assertEqual(self.asked.count("image"), D.BROKEN_AFTER + 1)   # one new try, then quiet again
        with mock.patch.object(D.time, "time", return_value=time.time() + 70 * 86400):
            self.ccd = 29                                                 # repaired
            self.assertIsNotNone(self.fetch())
        self.assertEqual(D._broken_list(), {})

    def test_server_trouble_is_never_remembered(self):
        for self.error in (RuntimeError("not a FITS file"), TimeoutError(), FileNotFoundError("404"),
                           ValueError("NOIRLab HTTP 400")):
            self.fetch(3)
        self.error = D.ArchiveDown("outage")
        for _ in range(3):
            with self.assertRaises(D.ArchiveDown):
                self.fetch()
        self.assertEqual((D._broken_list(), self.asked.count("image")), ({}, 15))

    def test_many_threads(self):
        self.tmp.mkdir(exist_ok=True)
        ts = [threading.Thread(target=D._note_broken, args=(self.tmp / f"f{k % 4}.fits", True)) for k in range(40)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        self.assertEqual(sorted(b["n"] for b in D._broken_list().values()), [10] * 4)

    def test_other_images_of_the_night_are_fetched(self):
        self.fetch(3)
        self.assertEqual(D.missing_files([self.e], 28), 2)


class TestOneFilter(unittest.TestCase):
    def test_most_used(self):
        ex = images("a", 3, "r") + images("a", 4, "g")
        self.assertEqual(D.one_filter(ex), ex[3:])
        self.assertEqual(D.one_filter([]), [])


if __name__ == "__main__":
    unittest.main()
