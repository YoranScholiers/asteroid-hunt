"""A whole-night unit restarted after a shutdown keeps the searches that already finished."""
import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from hunt import cli


class TestResume(unittest.TestCase):
    def args(self, **kw):
        a = dict(night="2019-09-01", ra=348.7, dec=-6.0, proposal=None, ccds="28,35", modes="tno,mba", suffix="",
                 prototype=False, redo=False, offline=True, vmin_arcsec_h=1.0, vmax_arcsec_h=6.0, mba_vmin=6.0,
                 mba_vmax=60.0, mba_max_exposures=40, max_epochs_decam=40)
        a.update(kw)
        return argparse.Namespace(**a)

    def run_night(self, **kw):
        ran = []
        with tempfile.TemporaryDirectory() as d, mock.patch.object(cli, "RUNS", Path(d)), \
                mock.patch.object(cli, "run_decam", lambda *a: ran.append(a[-1])):
            done = Path(d) / "decam_2019-09-01_348.7_-6.0_c28"
            done.mkdir()
            (done / "run.json").write_text(json.dumps({"finished": "2026-12-15T12:00:00"}))
            half = Path(d) / "decam_2019-09-01_348.7_-6.0_c28_mba"     # stopped mid-search: no finish time
            half.mkdir()
            (half / "run.json").write_text(json.dumps({"started": "2026-12-15T12:05:00"}))
            cli.cmd_decam_night(self.args(**kw))
        return ran

    def test_finished_searches_are_kept(self):
        self.assertEqual(self.run_night(), ["decam_2019-09-01_348.7_-6.0_c28_mba", "decam_2019-09-01_348.7_-6.0_c35",
                                            "decam_2019-09-01_348.7_-6.0_c35_mba"])

    def test_redo(self):
        self.assertEqual(len(self.run_night(redo=True)), 4)


if __name__ == "__main__":
    unittest.main()
