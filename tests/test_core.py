"""Fast unit tests (no GPU, no network, no data). Run inside the container:

    docker compose exec -T dashboard python -m unittest discover -s tests -v
"""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.wcs import WCS

from hunt import ades as AD
from hunt import autopilot as AP
from hunt import stack as S
from hunt import vet as V
from hunt.decam import CTIO

HEADER = {"version": "2022", "observatory": {"mpcCode": "W84", "name": "Cerro Tololo-DECam"},
          "submitter": {"name": "A. Tester", "institution": ""}, "observers": ["B. Observer"],
          "measurers": ["A. Tester"], "telescope": {"name": "Blanco 4-m", "design": "Reflector", "aperture": "4.0",
                                                     "detector": "CCD"},
          "software": {"objectDetection": "test"}, "comment": ["x " * 120],
          "obs": {"mode": "CCD", "astCat": "Gaia2", "band": "Sg", "photCat": "PS1_DR1", "notes": ""}}
MEAS = dict(mjd=58726.1, ra=348.7, dec=-6.0, rms_ra=0.02, rms_dec=0.03, corr=-0.0001, mag=23.8, rms_mag=0.12,
            snr=8.0, seeing=1.1, exp=2400, n_img=20)


class TestAdes(unittest.TestCase):
    def test_trksub_is_8_alphanumeric_and_stable(self):
        t = AD.trksub("run_a", 12)
        self.assertRegex(t, r"^[a-z0-9]{8}$")
        self.assertEqual(t, AD.trksub("run_a", 12))
        self.assertNotEqual(t, AD.trksub("run_a", 13))

    def test_records_validate_and_apply_rms_floor(self):
        recs = AD.build_records(HEADER, [MEAS], "ah123456", images="DECam 120s difference images", rms_floor=0.15)
        self.assertEqual(AD.validate_record(recs[0]), [])
        self.assertEqual(recs[0]["rmsRA"], "0.150")
        self.assertEqual(recs[0]["rmsDec"], "0.150")
        self.assertEqual(recs[0]["rmsCorr"], "0.000")          # no "-0.000"
        self.assertLessEqual(len(recs[0]["remarks"]), AD.MAX_TEXT)

    def test_bad_record_is_rejected(self):
        r = AD.build_records(HEADER, [MEAS], "ah123456")[0]
        r["trkSub"] = "toolong123"
        r["remarks"] = "y" * 101
        errs = AD.validate_record(r)
        self.assertTrue(any("trkSub" in e for e in errs))
        self.assertTrue(any("remarks" in e for e in errs))

    def test_psv_lines_respect_mpc_text_limit(self):
        psv = AD.to_psv(HEADER, AD.build_records(HEADER, [MEAS], "ah123456"))
        for ln in psv.splitlines():
            if ln.startswith("! "):
                self.assertLessEqual(len(ln.split(" ", 2)[-1]), AD.MAX_TEXT, ln)
        self.assertIn("! mpcCode W84", psv)

    def test_too_long_header_value_raises(self):
        h = json.loads(json.dumps(HEADER))
        h["telescope"]["name"] = "z" * 101
        with self.assertRaises(ValueError):
            AD.to_psv(h, AD.build_records(h, [MEAS], "ah123456"))

    def test_segments_split_night_in_equal_time_parts(self):
        g = AD.segments(np.linspace(0, 1, 30), 3)
        self.assertEqual(sorted(set(g.tolist())), [0, 1, 2])
        self.assertEqual(np.bincount(g).tolist(), [10, 10, 10])

    def test_psf_fit_recovers_position_and_flux(self):
        rng = np.random.default_rng(1)
        n, sig, x0, y0, flux = 21, 1.5, 10.3, 9.6, 400.0
        yy, xx = np.mgrid[:n, :n]
        img = flux / (2 * np.pi * sig ** 2) * np.exp(-0.5 * ((xx - x0) ** 2 + (yy - y0) ** 2) / sig ** 2)
        img = img + rng.normal(0, 1.0, img.shape)
        f = AD.fit_psf(img, np.ones_like(img), sig)
        self.assertLess(abs(f["x"] - x0), 0.15)
        self.assertLess(abs(f["y"] - y0), 0.15)
        self.assertLess(abs(f["flux"] - flux) / flux, 0.15)
        snr = f["flux"] / f["eflux"]
        expected = flux / np.sqrt(4 * np.pi * sig ** 2)            # optimal PSF photometry, unit noise
        self.assertLess(abs(snr / expected - 1), 0.3)


class TestVet(unittest.TestCase):
    def test_discovered_after(self):
        mjd_2023_09_16 = 60203.0
        self.assertTrue(V.discovered_after("2023 TW161", None, mjd_2023_09_16))    # T = Oct 1-15 2023
        self.assertFalse(V.discovered_after("2023 RW161", None, mjd_2023_09_16))   # R = Sep 1-15 2023
        self.assertFalse(V.discovered_after("2023 TW161", 12345, mjd_2023_09_16))  # numbered
        self.assertFalse(V.discovered_after("Makemake", None, mjd_2023_09_16))     # not a designation
        self.assertFalse(V.discovered_after("2019 QE112", "--", 59814.0))


    def test_jpl_names_to_skybot_style(self):
        self.assertEqual(V._jpl_name("433 Eros (A898 PA)"), ("Eros", 433))
        self.assertEqual(V._jpl_name("12345 (2000 AB1)"), ("2000 AB1", 12345))
        self.assertEqual(V._jpl_name("(2019 QE112)"), ("2019 QE112", None))
        self.assertEqual(V._jpl_name("136472 Makemake (2005 FY9)"), ("Makemake", 136472))

    def test_jpl_fallback_table_has_quantity_columns(self):
        """known_completeness/match_known call .to()/.to_value() on RA, DEC, rates: needs Quantity columns."""
        from unittest import mock
        import astropy.units as u
        from astropy.coordinates import SkyCoord
        rows = [dict(name="433 Eros (A898 PA)", ra=10.0, dec=-1.0, ra_rate=20.0, dec_rate=-5.0, V=21.0)]
        stack = type("S", (), {"mpc_code": "W84"})()
        cen = SkyCoord(10.0, -1.0, unit="deg")
        corners = SkyCoord([9.9, 10.1], [-1.1, -0.9], unit="deg")
        with mock.patch("hunt.mpc.sb_ident", return_value=(rows, None)):
            t = V.known_from_jpl(stack, cen, corners, 60000.0)
        self.assertAlmostEqual(t["RA"].to_value(u.deg)[0], 10.0)
        self.assertAlmostEqual(t["RA_rate"].to(u.arcsec / u.h).value[0], 20.0)
        self.assertEqual(t["Name"][0], "Eros")

        # a lead only gets the name when it is really there (2026-12-27: leads up to 10' away were called known)
        from types import SimpleNamespace
        import numpy as np
        from astropy.wcs import WCS
        w = WCS(naxis=2)
        w.wcs.ctype, w.wcs.crval, w.wcs.crpix, w.wcs.cdelt = ["RA---TAN", "DEC--TAN"], [10, -1], [1, 1], [-1 / 3600, 1 / 3600]
        times = 60000.0 + np.linspace(-1, 1, 21) / 24
        st = SimpleNamespace(times=times, wcs=w)
        h = (times - 60000.0) * 24
        leads = [dict(track=np.column_stack([-20.0 * h, -5.0 * h + off])) for off in (3.0, 200.0)]
        V.match_known(st, leads, t, 60000.0)
        self.assertEqual([c.get("known") for c in leads], ["Eros", None])
        # an uncertain orbit: the name may go to a dot 200" away, but not when the asteroid itself was found (2027-01-01)
        t["posunc"] = [100.0] * u.arcsec
        line = lambda off, v=-5.0: np.column_stack([-20.0 * h, v * h + off])

        def named(*ls):
            ls = [dict(track=tr, lh=lh, **{"pass": ok}) for tr, lh, ok in ls]
            V.match_known(st, ls, t, 60000.0)
            return [c.get("known") for c in ls]
        self.assertEqual(named((line(3.0), 50.0, True), (line(200.0), 90.0, True)), ["Eros", None])
        self.assertEqual(named((line(3.0), 50.0, False), (line(200.0), 90.0, True)), ["Eros", None])      # fails the cuts, but is it
        self.assertEqual(named((line(3.0), 9.0, False), (line(200.0), 90.0, True)), ["Eros", "Eros"])     # nothing real near it
        self.assertEqual(named((line(3.0), 50.0, True), (line(25.0), 9.0, True)), ["Eros", None])
        self.assertEqual(named((line(18.0), 50.0, True), (line(25.0), 9.0, True)), ["Eros", "Eros"])      # a copy beside it

    def test_skybot_down_tries_three_times_then_asks_jpl_at_once(self):
        """2026-12-29: it also waited 90 s after the last failed try, with the GPU held (32 of 200 searches)."""
        from types import SimpleNamespace
        from unittest import mock
        from astroquery.imcce import Skybot
        from hunt import mpc
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        w = WCS(naxis=2)
        w.wcs.ctype, w.wcs.crval, w.wcs.crpix, w.wcs.cdelt = ["RA---TAN", "DEC--TAN"], [10, -1], [50, 50], [-1 / 3600, 1 / 3600]
        st = SimpleNamespace(shape=(100, 100), wcs=w, times=np.array([60000.0]), mpc_code="W84", location=CTIO)
        steps = []

        def down(*a, **k):
            steps.append("skybot")
            raise OSError("down")
        ask = mock.Mock(side_effect=down)
        jpl = mock.Mock(side_effect=lambda *a: steps.append("jpl") or [1])
        with mock.patch.object(Skybot, "cone_search", ask), mock.patch.object(V, "known_from_jpl", jpl), \
                mock.patch.object(V.time, "sleep", steps.append), mock.patch.object(mpc, "CACHE", Path(tmp.name)):
            self.assertEqual(V.known_objects(st, log=lambda *a: None), ([1], 60000.0, True))
            self.assertEqual(steps, ["skybot", 30, "skybot", 60, "skybot", "jpl"])
            # an answer (also 'nothing there') is kept: the same question is asked only once
            ask.side_effect = RuntimeError("No solar system object was found")
            for _ in range(2):
                self.assertEqual(V.known_objects(st, log=lambda *a: None), (None, 60000.0, True))
            self.assertEqual(len(steps), 6)
            self.assertEqual(ask.call_count, 4)

    def test_lookup_runs_beside_the_search(self):
        """The images can be freed while SkyBoT still thinks; its log lines and errors come out in result()."""
        import threading
        from unittest import mock
        w = WCS(naxis=2)
        w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        st = S.Stack(np.zeros((3, 8, 9), np.float32), np.ones((3, 8, 9), np.float32), [], np.ones(3), np.arange(3.0), w, [], np.zeros(3))
        go, lines = threading.Event(), []

        def slow(view, log):
            go.wait(10)
            log("answer")
            return view.shape, view.times[1], True
        with mock.patch.object(V, "known_objects", slow):
            k = V.KnownLookup(st)
            V.free_images(st)
            self.assertEqual((st.shape, st.sci.strides), ((8, 9), (0, 0, 0)))        # same size, no memory
            go.set()
            self.assertEqual(k.result(lines.append), ((8, 9), 1.0, True))
        self.assertEqual(lines, ["answer"])
        with mock.patch.object(V, "known_objects", side_effect=ValueError("bad")), self.assertRaises(ValueError):
            V.KnownLookup(st).result()

    def test_a_miss_says_why(self):
        """2005 GW210, 2019 PS99: nobody knows where they were, so no fair test; 2017 HJ27: its whole path was masked."""
        from astropy.table import QTable
        w = WCS(naxis=2)
        w.wcs.ctype, w.wcs.crval, w.wcs.crpix, w.wcs.cdelt = ["RA---TAN", "DEC--TAN"], [10, 0], [201, 201], [-1 / 3600, 1 / 3600]
        sci = np.zeros((5, 400, 400), np.float32)
        sci[:, 230:, :] = np.nan
        st = S.Stack(sci, sci, [], np.ones(5), 60000 + np.arange(5) / 240, w, [], np.full(5, 24.0), pixscale=1.0)
        n = 4
        t = QTable(dict(Name=["masked", "vague", "clear", "Triton"], Number=[1, 2, 3, 0], Type=["MB"] * 3 + ["Satellite"], RA=[10.0] * n * u.deg,
                        DEC=[50 / 3600, -20 / 3600, -40 / 3600, -40 / 3600] * u.deg, RA_rate=[3.0] * n * u.arcsec / u.h,
                        DEC_rate=[0.0] * n * u.arcsec / u.h, V=[21.0] * n))
        orbit = lambda name, tmid, station: {"vague": 5e6, "masked": 0.2}[name]              # noqa: E731
        lines = []
        for freed in (False, True):
            if freed:
                V.free_images(st)
            rows = V.known_completeness(st, t, 60000.01, [dict(known="clear", **{"pass": freed})], (10, 500), log=lines.append,
                                        orbit=orbit)
            self.assertEqual([(r["found"], r["passed"]) for r in rows], [(False, False)] * 2 + [(True, freed), (False, False)])
            self.assertEqual([(r["expected"], r["usable"], r["orbit_poor"]) for r in rows],
                             [(True, 0.0, False), (False, 1.0, True), (True, 1.0, False), (False, 1.0, False)])
        self.assertIn("1/2 expected known objects recovered, 0 of them", lines[0])
        self.assertIn("0% of its path usable", lines[1])

    def test_skybot_speeds_get_the_earths_rotation(self):
        """2017 HJ27, 2021-09-09 01:00 UT from CTIO: SkyBoT 1.50"/h, JPL Horizons 3.09"/h (-3.064, +0.391). Its lead did
        not get its name."""
        from astropy.table import QTable
        t = QTable(dict(RA=[308.4889] * u.deg, DEC=[-18.47879] * u.deg, RA_rate=[-1.404] * u.arcsec / u.h,
                        DEC_rate=[0.541] * u.arcsec / u.h, geodist=[1.163981] * u.au))
        r = V._with_rotation(t, 59467.041, CTIO)
        self.assertAlmostEqual(r["RA_rate"].value[0], -3.064, delta=0.02)
        self.assertAlmostEqual(r["DEC_rate"].value[0], 0.391, delta=0.02)
        self.assertAlmostEqual(t["RA_rate"].value[0], -1.404)              # the kept answer itself stays as it was

    def test_jpl_rough_first_pass_names_nothing(self):
        """sb_ident lists thousands of objects with positions good to degrees first; only its second pass counts."""
        from unittest import mock
        from hunt import mpc
        fields = ["Object name", "RA", "Dec", "", "", "", "V", 'RA rate ("/h)', 'Dec rate ("/h)']
        row = ["433 Eros (A898 PA)", "00:40:00.00", "-01 00'00.0\"", "0.", "0.", "0.", "21.0", "2.0E+01", "-5.0E+00"]
        ask = lambda j: mock.patch.object(mpc, "_cached", return_value=(j, True))     # noqa: E731
        base = dict(data_first_pass=[row] * 3, fields_first=fields)
        with ask(dict(base, data_second_pass=[row], fields_second=fields, n_second_pass=1)):
            rows, _ = mpc.sb_ident(10, -1, .1, .1, 60000.0, "W84")
            self.assertEqual((len(rows), rows[0]["ra_rate"]), (1, 20.0))
        with ask(dict(base, n_second_pass=0)):
            self.assertEqual(mpc.sb_ident(10, -1, .1, .1, 60000.0, "W84")[0], [])      # nothing in this field
        with ask(base), self.assertRaises(ValueError):                                 # incomplete answer: not checked
            mpc.sb_ident(10, -1, .1, .1, 60000.0, "W84")

    def test_repair_of_wrong_names_in_old_searches(self):
        """scripts/repair_names.py: the status a lead gets when its wrong name goes away."""
        import importlib.util
        from pathlib import Path
        from astropy.table import Table
        f = Path(__file__).resolve().parents[1] / "scripts" / "repair_names.py"
        spec = importlib.util.spec_from_file_location("repair_names", f)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        good = dict(lh=20., nobs=40, psf_corr=0.9, frac_pos=0.9, mean_med=1.0, near_mask=0.0, far_epochs=0, far_snr=0.,
                    far_ratio=0., lh_half1=14., lh_half2=14., exp_half1=14., exp_half2=14., alias_of=0, mpc_dup=0,
                    jpl_match="")
        info = dict(min_obs=20, settings=dict(lh_min=10.0))
        new = lambda beside=np.nan, **k: m.new_status(Table([dict(good, **k)])[0], info, beside)     # noqa: E731
        self.assertEqual(new(), ("PASS", ""))
        self.assertEqual(new(beside=0.2), ("PASS", ""))
        self.assertEqual(new(beside=0.9), ("low", ""))                       # a stripe, not a dot
        self.assertEqual(new(lh=5.), ("low", ""))
        self.assertEqual(new(alias_of=3), ("DUP", ""))
        self.assertEqual(new(mpc_dup=2), ("REPORTED", ""))
        self.assertEqual(new(jpl_match="Eros"), ("KNOWN", "Eros"))           # JPL's precise position agrees



class TestReproject(unittest.TestCase):
    def test_bilinear_matches_exact_reprojection(self):
        from reproject import reproject_interp
        w1 = WCS(naxis=2)
        w1.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        w1.wcs.crval = [150.0, 2.0]
        w1.wcs.crpix = [100, 100]
        w1.wcs.cdelt = [-0.263 / 3600, 0.263 / 3600]
        w2 = w1.deepcopy()
        w2.wcs.crpix = [103.4, 97.7]
        w2.wcs.pc = [[np.cos(0.01), -np.sin(0.01)], [np.sin(0.01), np.cos(0.01)]]
        data = np.random.default_rng(2).normal(size=(200, 200)).astype(np.float32)
        fast = S.reproject_bilinear(data, w1, w2, (200, 200))
        exact = reproject_interp((data, w1), w2, shape_out=(200, 200), return_footprint=False, order="bilinear")
        both = np.isfinite(fast) & np.isfinite(exact)
        self.assertGreater(both.mean(), 0.9)
        self.assertLess(np.nanmax(np.abs(fast[both] - exact[both])), 1e-3)


class TestAutopilotRank(unittest.TestCase):
    def rank(self, seq, **cfg):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "sequences.json"
            p.write_text(json.dumps(seq))
            old = AP.SEQUENCES
            AP.SEQUENCES = p
            try:
                c = dict(AP.DEFAULTS, **cfg)
                return AP.rank(c)
            finally:
                AP.SEQUENCES = old

    def seq(self, night, n=60, filt="VR", ra=10.0, dec=0.0, beta=2.0):
        return dict(night=night, ra=ra, dec=dec, n=n, proposal="x", filters=[filt], beta=beta)

    def test_campaign_span_and_ranking(self):
        s = [self.seq("2020-01-01"), self.seq("2020-01-03"), self.seq("2020-01-05"),   # 3 nights within 4 days
             self.seq("2020-01-09"),                                                   # span 8 days: new campaign
             self.seq("2020-02-01", ra=40.0, filt="g")]                                # other field, 1 night, g
        camps = self.rank(s)
        nights = [[r["night"] for r in c["rows"]] for c in camps]
        self.assertEqual(nights[0], ["2020-01-01", "2020-01-03", "2020-01-05"])
        self.assertIn(["2020-01-09"], nights)
        self.assertEqual(camps[0]["nights"], 3)
        self.assertGreater(camps[0]["score"], camps[-1]["score"])
        for c in camps:
            ds = [r["night"] for r in c["rows"]]
            self.assertEqual(len(ds), len(set(ds)))                                   # one row per date

    def test_filters_on_n_beta_and_galactic_latitude(self):
        s = [self.seq("2020-01-01", n=10),                    # too few exposures
             self.seq("2020-01-02", beta=40.0),               # far from the ecliptic
             self.seq("2020-01-03", ra=266.4, dec=-28.9)]     # galactic centre
        self.assertEqual(self.rank(s), [])

    def test_deepest_row_kept_for_a_date(self):
        s = [self.seq("2020-01-01", n=40), self.seq("2020-01-01", n=120), self.seq("2020-01-02", n=60)]
        c = self.rank(s)[0]
        self.assertEqual([r["n"] for r in c["rows"] if r["night"] == "2020-01-01"], [120])



class TestArchiveBackoff(unittest.TestCase):
    def test_slow_and_failing_requests_back_off(self):
        from unittest import mock
        from hunt import decam as D
        saved = dict(D._state)
        try:
            D._state.update(last=0.0, fails=0, slow=0, gap=D.MIN_INTERVAL_S)
            ok = mock.Mock(status_code=200, content=b"x" * 10)
            clock = iter([0, 0, 0, 100, 100, 100, 100, 101, 101, 101, 101, 102] + list(range(200, 400)))
            import contextlib
            from hunt import budget
            with mock.patch.multiple(budget, session=lambda *a, **k: contextlib.nullcontext(), ensure=lambda *a: None,
                                     report_outage=lambda why: None), \
                 mock.patch.object(D.requests, "request", return_value=ok), \
                 mock.patch.object(D.time, "time", side_effect=lambda: next(clock)), \
                 mock.patch.object(D.time, "sleep"):
                D._request("GET", "u")                    # took 100 s: busy -> slow down, but not "trouble"
                self.assertGreaterEqual(D._state["gap"], 10)
                self.assertLessEqual(D._state["gap"], D.MAX_GAP_S)
                self.assertEqual(D._state["slow"], 0)
                g = D._state["gap"]
                D._request("GET", "u")                    # fast: relax
                self.assertLess(D._state["gap"], g)
                self.assertEqual(D._state["slow"], 0)
                D._state.update(slow=D.SLOW_STOP)     # inside the patch: never wait for the real archive lock
                with self.assertRaises(D.ArchiveDown):
                    D._request("GET", "u")
        finally:
            D._state.clear()
            D._state.update(saved)


class TestRecoverFilters(unittest.TestCase):
    def test_groups_other_filters_include_the_discovery_night(self):
        from hunt import recover as R
        g = R._groups("2019-08-31", "g", ["2019-08-31"], ["r", "i"])
        self.assertEqual(g, [("2019-08-31", "r"), ("2019-08-31", "i")])
        # the discovery filter listed explicitly: measured on the discovery night too (colours)
        g = R._groups("2019-08-31", "g", ["2019-08-31"], ["r", "i", "g"])
        self.assertEqual(g, [("2019-08-31", "g"), ("2019-08-31", "r"), ("2019-08-31", "i")])
        g = R._groups("2019-08-31", "g", ["2019-09-01"], None)
        self.assertEqual(g, [("2019-09-01", "g")])                          # old behaviour unchanged

    def test_spread_keeps_first_last_and_limits_count(self):
        from hunt import recover as R
        ex = list(range(100))
        s = R._spread(ex, 30)
        self.assertEqual(len(s), 30)
        self.assertEqual((s[0], s[-1]), (0, 99))
        self.assertEqual(R._spread(ex[:5], 30), ex[:5])
        self.assertEqual(R._spread(ex, None), ex)

    def test_box_stack_survives_one_masked_epoch(self):
        """A masked pixel in one epoch must not wipe out the position (it did, losing bright asteroids)."""
        from hunt import recover as R
        rng = np.random.default_rng(0)
        E, H, W, half = 10, 40, 40, 3
        psis, phis = [], []
        for k in range(E):
            psi, phi = rng.normal(0, 1, (H, W)), np.ones((H, W))
            psi[20, 20] += 10.0                       # S/N 10 per epoch at the predicted spot
            if k == 4:
                psi[20, 20], phi[20, 20] = 0.0, 0.0   # masked star in one epoch
            psis.append(psi)
            phis.append(phi)
        snr, flux, F, n, _ = R._box_stack(psis, phis, np.full((E, 2), 20.0), half)
        self.assertTrue(np.isfinite(snr[half, half]))
        self.assertGreater(snr[half, half], 20)
        self.assertAlmostEqual(flux[half, half], 10.0, delta=1.5)


FO_SAMPLE = """Orbital elements:  ah9j2ke5
   Perihelion 2020 Jan 30.02864 +/- 225 TT =  0:41:14 (JD 2458878.52864)
Epoch 2019 Sep  2.0 TT = JDT 2458728.5                           Find_Orb
M 330.41747559 +/- 38               (J2000)
n   0.19717918 +/- 0.0468           Peri.   38.97478 +/- 60
a   2.92344776 +/- 0.463            Node   347.43464 +/- 0.41
e   0.1849729 +/- 0.193             Incl.    9.24659 +/- 3.1
P   4.99854                H 20.27  G  0.15   U 10.7  SR
q 2.38268896 +/- 0.391    Q 3.46420656 +/- 1.85
From 5 observations 2019 Sept. 1-2 (26.9 hr); mean residual 0".07
"""


class TestOrbit(unittest.TestCase):
    def test_parse_find_orb_elements(self):
        from hunt import orbit as O
        o = O.parse(FO_SAMPLE)
        self.assertAlmostEqual(o["a"], 2.92344776)
        self.assertAlmostEqual(o["e"], 0.1849729)
        self.assertAlmostEqual(o["i"], 9.24659)
        self.assertAlmostEqual(o["q"], 2.38268896)
        self.assertEqual((o["H"], o["U"], o["residual"], o["n_obs"]), (20.27, 10.7, 0.07, 5))
        self.assertAlmostEqual(o["arc_days"], 26.9 / 24)

    def test_kind(self):
        from hunt import orbit as O
        self.assertEqual(O.kind(dict(a=2.9, q=2.4)), "main belt")
        self.assertEqual(O.kind(dict(a=2.2, q=1.1)), "near-Earth")
        self.assertEqual(O.kind(dict(a=5.2, q=4.9)), "Jupiter Trojan")
        self.assertEqual(O.kind(dict(a=44.0, q=40.0)), "beyond Neptune")

if __name__ == "__main__":
    unittest.main()
