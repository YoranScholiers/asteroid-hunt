"""A whole-night unit restarted after a shutdown keeps the searches that already finished."""
import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from hunt import cli, decam as D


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
        with mock.patch.object(cli, "_backup_run", lambda n: None):
            self.assertEqual(len(self.run_night(redo=True)), 4)

    def test_old_run_without_finish_time_is_kept(self):
        """Runs from before 2026-12-15 have no finish time; with results they count as done (2026-12-18: such
        runs were searched again and renumbered)."""
        ran = []
        with tempfile.TemporaryDirectory() as d, mock.patch.object(cli, "RUNS", Path(d) / "runs"), \
                mock.patch.object(cli, "run_decam", lambda *a: ran.append(a[-1])):
            for n in ("decam_2019-09-01_348.7_-6.0_c28", "decam_2019-09-01_348.7_-6.0_c28_mba"):
                (cli.RUNS / n).mkdir(parents=True)
                (cli.RUNS / n / "run.json").write_text("{}")
                (cli.RUNS / n / "candidates.ecsv").write_text("")
            cli.cmd_decam_night(self.args())
            self.assertEqual(ran, ["decam_2019-09-01_348.7_-6.0_c35", "decam_2019-09-01_348.7_-6.0_c35_mba"])
            # stopped while its pictures were made: candidates are there, the run is not finished (2026-12-30)
            (cli.RUNS / n / "run.json").write_text(json.dumps(dict(status="incomplete")))
            ran.clear()
            cli.cmd_decam_night(self.args())
            self.assertIn(n, ran)

    def test_search_cut_off_after_its_list_is_done_again(self):
        """2026-12-30: with a candidates.ecsv the 'incomplete' run.json from the start was taken for a finished one."""
        ran = []
        with tempfile.TemporaryDirectory() as d, mock.patch.object(cli, "RUNS", Path(d) / "runs"), \
                mock.patch.object(cli, "run_decam", lambda *a: ran.append(a[-1])):
            n = "decam_2019-09-01_348.7_-6.0_c28"
            (cli.RUNS / n).mkdir(parents=True)
            (cli.RUNS / n / "run.json").write_text('{"status": "incomplete"}')
            (cli.RUNS / n / "candidates.ecsv").write_text("old")
            cli.cmd_decam_night(self.args(ccds="28", modes="tno"))
            kept = list(Path(d).glob(f"runs_superseded/*/{n}/candidates.ecsv"))
        self.assertEqual((ran, len(kept)), ([n], 1))                       # and the old list is kept

    def test_night_that_failed_in_part_is_not_done(self):
        """2026-12-30: exit code 0 as soon as one search worked, so the others were never tried again."""
        def run(*a):
            if "c35" in a[-1]:
                raise RuntimeError("CUDA out of memory")
        with tempfile.TemporaryDirectory() as d, mock.patch.object(cli, "RUNS", Path(d)), \
                mock.patch.object(cli, "run_decam", run), self.assertRaises(SystemExit) as e:
            cli.cmd_decam_night(self.args())
        self.assertEqual(e.exception.code, 1)

    def test_detector_with_empty_images(self):
        """Its other speeds are not tried, the other detectors are; a finished answer (no exit code)."""
        import contextlib, io
        for bad in ({"c28"}, {"c28", "c35"}):
            ran, out = [], io.StringIO()

            def run(*a):
                ran.append(a[-1])
                if any(b in a[-1] for b in bad):
                    raise D.EmptyImages("empty")
            with self.subTest(bad=bad), tempfile.TemporaryDirectory() as d, mock.patch.object(cli, "RUNS", Path(d)), \
                    mock.patch.object(cli, "run_decam", run), contextlib.redirect_stdout(out):
                cli.cmd_decam_night(self.args())
            self.assertEqual(len(ran), 4 - len(bad))
            self.assertIn("night not searched" if len(bad) == 2 else "night done: 2 of 2", out.getvalue())

    def test_backup_before_redo(self):
        with tempfile.TemporaryDirectory() as d:
            runs = Path(d) / "runs"
            (runs / "decam_x_c28").mkdir(parents=True)
            with mock.patch.object(cli, "RUNS", runs):
                dest = cli._backup_run("decam_x_c28")
            self.assertTrue(dest.exists() and not (runs / "decam_x_c28").exists())
            self.assertIn("runs_superseded", str(dest))


if __name__ == "__main__":
    unittest.main()
