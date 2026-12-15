"""One product per DECam exposure: the archive holds some exposures in several reductions (v1, v2, ls9, ...)."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from hunt import decam


def _row(stem, kind, filt, ver, md5, t, exptime=180):
    code = {"image": "ooi", "dqmask": "ood", "wtmap": "oow"}[kind]
    return dict(md5sum=md5, archive_filename=f"/net/archive/{stem}_{code}_{filt}_{ver}.fits.fz", prod_type=kind,
                dateobs_center=t, exposure=exptime, ifilter=f"{filt} DECam SDSS c0004", ra_center=150.1,
                dec_center=2.2, proposal="2016A-0610", seeing=1.0, filesize=1, release_date="2017-01-01")


class TestVersions(unittest.TestCase):
    def test_rank(self):
        r = decam._version_rank
        self.assertGreater(r("c4d_1_2_ooi_z_v2.fits.fz"), r("c4d_1_2_ooi_z_v1.fits.fz"))
        self.assertGreater(r("c4d_1_2_ooi_z_v1.fits.fz"), r("c4d_1_2_ooi_z_ls10.fits.fz"))
        self.assertGreater(r("c4d_1_2_ooi_z_a1.fits.fz"), r("c4d_1_2_ooi_z_ls11.fits.fz"))
        self.assertGreater(r("c4d_1_2_ooi_z_v1.fits.fz"), r("c4d_1_2_ooi_z_vx.fits.fz"))

    def test_one_product_per_exposure_with_its_own_mask(self):
        rows = []
        for stem, t in (("c4d_160311_005952", "2016-03-11T00:58:31Z"), ("c4d_160311_010320", "2016-03-11T01:01:01Z")):
            for ver in ("v1", "ls9"):
                rows += [_row(stem, "image", "z", ver, f"img-{stem}-{ver}", t),
                         _row(stem, "dqmask", "z", ver, f"msk-{stem}-{ver}", t),
                         _row(stem, "wtmap", "z", ver, f"wt-{stem}-{ver}", t)]
        rows.append(_row("c4d_160311_011000", "image", "z", "ls9", "img-only-ls9", "2016-03-11T01:10:00Z"))
        rows.append(_row("c4d_160311_011000", "dqmask", "z", "ls9", "msk-only-ls9", "2016-03-11T01:10:00Z"))
        with tempfile.TemporaryDirectory() as d, mock.patch.object(decam, "CACHE", Path(d)):
            q = Path(d) / "queries" / "2016-03-10_2016A-0610.json"
            q.parent.mkdir()
            q.write_text(json.dumps(rows))
            ex = decam.find_exposures("2016-03-10", "2016A-0610")
        self.assertEqual([e["image"] for e in ex],
                         ["img-c4d_160311_005952-v1", "img-c4d_160311_010320-v1", "img-only-ls9"])
        self.assertEqual([e["mask"] for e in ex],
                         ["msk-c4d_160311_005952-v1", "msk-c4d_160311_010320-v1", "msk-only-ls9"])


class TestGuards(unittest.TestCase):
    def test_stack_refuses_the_same_exposure_twice(self):
        import numpy as np
        img = np.zeros((4, 4), np.float32)
        res = [(img, 57458.04, 4.0, 180.0, 26.0), (img, 57458.04, 4.0, 180.0, 26.0)]
        with self.assertRaises(RuntimeError):
            decam.stack_from_res(["a_v1", "a_ls9"], res, None, (4, 4), log=lambda m: None)

    def test_sanity_flag_for_old_runs(self):
        from hunt import sanity
        with tempfile.TemporaryDirectory() as d:
            run = Path(d) / "decam_x_c28"
            run.mkdir()
            (run / "run.json").write_text(json.dumps(dict(survey="decam", settings={}, n_pass=0)))
            (run / "exposures.json").write_text(json.dumps([{"date": "t1"}, {"date": "t1"}, {"date": "t2"}]))
            codes = [f["code"] for f in sanity.compute(run)[0]]
        self.assertIn("doubled_exposures", codes)


if __name__ == "__main__":
    unittest.main()
