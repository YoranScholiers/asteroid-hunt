"""'What the search saw' pictures (hunt/views.py): the maths on a small synthetic stack (CPU), and the files."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np


def synthetic(T=16, H=96, W=128, v=(300.0, 120.0), start=(30.0, 40.0), flux=60.0, seed=0):
    """Noise frames (sigma 1) with one moving Gaussian source; times over 0.15 d. Returns stack, track."""
    from hunt.stack import Stack, gaussian_kernel
    rng = np.random.default_rng(seed)
    times = 58727.0 + np.linspace(0, 0.15, T)
    zt = times - times[0]
    sig = 1.5
    sci = rng.normal(0, 1, (T, H, W)).astype(np.float32)
    yy, xx = np.mgrid[0:H, 0:W]
    track = np.column_stack([start[0] + v[0] * zt, start[1] + v[1] * zt])
    for t in range(T):
        g = np.exp(-0.5 * ((xx - track[t, 0]) ** 2 + (yy - track[t, 1]) ** 2) / sig ** 2)
        sci[t] += (flux * g / g.sum()).astype(np.float32)
    var = np.ones_like(sci)
    k = gaussian_kernel(sig)
    st = Stack(sci=sci, var=var, psf=[k] * T, sigma_psf=np.full(T, sig), times=times, wcs=None,
               names=[f"e{t}" for t in range(T)], maglim=np.full(T, 24.0), pixscale=0.263, instrument="DECam")
    return st, track


class TestViews(unittest.TestCase):
    def test_right_motion_beats_wrong_and_still(self):
        from hunt import views as V
        st, track = synthetic()
        right = V.centre_snr(V.moving_stack(st.sci, track)[0])
        wrong = V.centre_snr(V.moving_stack(st.sci, V.wrong_track(track))[0])
        still = V.centre_snr(V.moving_stack(st.sci, V.still_track(track))[0])
        self.assertGreater(right, 8)
        self.assertLess(abs(wrong), right / 3)
        self.assertLess(abs(still), right / 3)

    def test_wrong_track_same_speed_other_direction(self):
        from hunt import views as V
        tr = np.column_stack([np.arange(5.0) * 3, np.arange(5.0) * 4])
        w = V.wrong_track(tr)
        self.assertAlmostEqual(np.hypot(*(w[-1] - w[0])), np.hypot(*(tr[-1] - tr[0])))
        self.assertAlmostEqual(float(np.dot(w[-1] - w[0], tr[-1] - tr[0])), 0.0)
        np.testing.assert_allclose(w[2], tr[2])

    def test_signal_map_peaks_at_the_object(self):
        from hunt import search as S
        from hunt import views as V
        st, track = synthetic()
        vel = S.velocity_annulus_sector(100.0, 500.0, 20.0)
        m = V.signal_map(st, vel, b=2, device="cpu")
        y, x = np.unravel_index(np.nanargmax(m), m.shape)
        self.assertLessEqual(abs(x * 2 + 0.5 - track[0, 0]), 3)
        self.assertLessEqual(abs(y * 2 + 0.5 - track[0, 1]), 3)
        self.assertGreater(m[y, x], 3 * np.nanmedian(m))
        # the object is gone when the images are scrambled in time
        st.sci = st.sci[np.random.default_rng(1).permutation(len(st.sci))]
        m2 = V.signal_map(st, vel, b=2, device="cpu")
        self.assertLess(np.nanmax(m2), m[y, x] / 2)

    def test_map_plan_respects_budget(self):
        from hunt import views as V
        b, step = V.map_plan(40, 4096, 2048, 0.18, 547.5, 5475.0)
        n = np.pi * (5475.0 ** 2 - 547.5 ** 2) / step ** 2
        self.assertIn(b, (2, 4, 8))
        self.assertLessEqual(n * 40 * (4096 // b) * (2048 // b), V.MAP_BUDGET * 1.01)
        b2, step2 = V.map_plan(40, 4096, 2048, 0.18, 0.0, 30.0)      # slow movers: finest binning
        self.assertEqual(b2, 2)

    def test_make_writes_pictures_and_index(self):
        from astropy.table import Table
        from hunt import views as V
        st, track = synthetic()
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "cands").mkdir()
            (d / "run.json").write_text(json.dumps(dict(mode="night", settings=dict(vmin_mba=100.0, vmax_mba=500.0))))
            Table(rows=[dict(id=1, status="PASS", known="", lh=20.0, rate_arcsec_h=3.5),
                        dict(id=2, status="low", known="", lh=7.0, rate_arcsec_h=1.0)]).write(d / "candidates.ecsv")
            Table(dict(mjd=st.times, x=track[:, 0], y=track[:, 1])).write(d / "cands" / "0001_astrometry.csv")
            items = V.make(st, d, log=lambda *a: None, device="cpu")
            idx = json.loads((d / "views" / "index.json").read_text())
            files = {it["file"] for it in idx["items"]}
            self.assertEqual(files, {"differences.png", "signal_map.png", "cand_0001.png"})
            for f in ("differences.png", "signal_map.png", "cand_0001.png", "cand_0001_frames.gif", "cand_0001_stack.gif"):
                self.assertGreater((d / "views" / f).stat().st_size, 1000, f)
            self.assertEqual(len(items), 3)          # 'low' candidates get no pictures

    def test_pick_keeps_some_known_objects(self):
        from hunt import views as V
        leads = [dict(status="PASS", lh=float(i)) for i in range(30)]
        known = [dict(status="KNOWN", known=f"k{i}", lh=float(i)) for i in range(10)]
        got = V.pick_candidates(leads + known + [dict(status="low", lh=99.0)])
        self.assertEqual(len(got), V.MAX_CANDS)
        self.assertEqual(sum(r["status"] == "KNOWN" for r in got), 6)
        self.assertEqual(got[0]["lh"], 29.0)                       # strongest lead first
        self.assertEqual(len(V.pick_candidates(leads[:3] + known)), 13)
        dup = [dict(status="KNOWN", known="2003 SY389", lh=50.0), dict(status="KNOWN", known="2003 SY389", lh=20.0)]
        self.assertEqual(len(V.pick_candidates(dup)), 1)             # partial duplicate tracks: one picture

    def test_views_never_exported(self):
        src = (Path(__file__).parents[1] / "hunt" / "export.py").read_text()
        self.assertNotIn("views", src)


if __name__ == "__main__":
    unittest.main()
