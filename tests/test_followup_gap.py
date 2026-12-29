"""Follow-up gap limit (user, 2026-12-19): asteroid-speed leads are only looked for on nights at most ~1 day from
the discovery night; a straight-line prediction misses by more than the search box after 3 days (2022-08-24/27:
0 of 25 known asteroids found again). Wider gaps count only through both nights' own searches (link)."""
import json
import unittest
from unittest import mock

import numpy as np
from astropy.table import Table

from helpers import QueueCase, TempCase


def _row(**kw):
    d = dict(id=7, kind="lead", known="", night="2022-08-24", filter="VR", ccd=36, dt_days=-2.95,
             verdict="recovered", snr=16.3, control_p99=12.0, flux_ratio=1.0, ra_rec=np.nan, dec_rec=np.nan,
             mjd_rec=np.nan, mag_disc=24.0)
    d.update(kw)
    return Table({k: [v] for k, v in d.items()})


class TestGap(TempCase):
    def setUp(self):
        super().setUp()
        self.runs = self.tmp / "runs"
        self.runs.mkdir()
        from hunt import followup as F
        self.F = F
        F._GAPCFG.clear()
        self.addCleanup(F._GAPCFG.clear)
        self.patch(F, "RUNS", self.runs)

    def test_limit_separates_adjacent_nights_from_wider_gaps(self):
        F = self.F
        self.assertEqual(F.max_gap_mba(), F.MAX_GAP_DAYS_MBA)
        for dt in (0.0, 0.8, 1.0, -1.25):            # adjacent nights: 0.8-1.25 d between the exposures
            self.assertFalse(F.too_far(dt), dt)
        for dt in (1.9, 2.1, -2.95, 3.0):            # two or more nights apart
            self.assertTrue(F.too_far(dt), dt)
        self.assertFalse(F.too_far(F.night_gap("n1", "2019-08-31")))     # not a date: never too far
        self.assertEqual(F.night_gap("2022-08-27", "2022-08-24"), 3.0)

    def test_config_value_is_used(self):
        F = self.F
        cfg = self.runs.parent / "autopilot" / "config.json"
        cfg.parent.mkdir()
        cfg.write_text(json.dumps(dict(followup_max_gap_days_mba=3.5)))
        self.assertEqual(F.max_gap_mba(), 3.5)
        self.assertFalse(F.too_far(2.95))

    def test_wide_gap_look_is_neither_found_nor_not_found(self):
        F = self.F
        for v in ("recovered", "inconclusive", "not seen", "too shallow"):
            t = _row(verdict=v)
            self.assertEqual(F.effective_verdict(t[0], t.colnames, (-14.0, -3.0), "2022-08-27")[:2],
                             (F.FAR, F.FAR_WHY), v)
        t = _row(verdict="off CCD")                   # not looked at for another reason: kept as it is
        self.assertEqual(F.effective_verdict(t[0], t.colnames, None, "2022-08-27")[0], "off CCD")
        t = _row(dt_days=1.02)                        # 2019-08-31 -> 09-01: unchanged
        self.assertEqual(F.effective_verdict(t[0], t.colnames, None, "2019-08-31")[0], "recovered")

    def test_slow_leads_keep_their_gaps(self):
        """recovery.ecsv (TNO-speed leads on their own CCD) has no 'kind' column: 2019 QE112 was found again
        after 2.1 days, 3.4" from the prediction in an 11.8" box."""
        F = self.F
        t = _row(dt_days=-2.111, snr=14.96, control_p99=4.72)
        t.remove_column("kind")
        self.assertEqual(F.effective_verdict(t[0], t.colnames, None, "2022-08-23")[0], "recovered")

    def test_controls_and_two_night_leave_out_wide_gaps(self):
        F = self.F
        t = _row(kind="known", known="2000 SB310")
        self.assertIsNone(F.control_score(t))         # not measured at all, not 'missed'
        t = _row(dt_days=1.0, kind="known", known="2015 TL436")
        self.assertEqual(F.control_score(t), [1, 1])
        t = _row(ra_rec=194.5, dec_rec=-20.8, mjd_rec=59816.1, mpc_dup_other="none")
        with mock.patch.object(F, "other_night_match", return_value=(None, 14, "PASS")) as m:
            self.assertEqual(F.new_two_night(t, {7: (-14.0, -3.0)}, "2022-08-27"), {})
            m.assert_not_called()                     # not even asked: a wide-gap spot is no evidence

    def test_plan_skips_wide_gap_nights_without_asking_the_archive(self):
        F = self.F
        d = self.runs / "r"
        d.mkdir()
        (d / "run.json").write_text(json.dumps(dict(night="2022-08-27", ra=294.8, dec=-20.8)))
        (d / "exposures.json").write_text(json.dumps([dict(filter="VR")]))
        asked, skipped = [], []
        lead = dict(id=1)
        with mock.patch.object(F, "_leads", return_value=[(lead, "lead")]), \
                mock.patch.object(F.D, "find_exposures", side_effect=lambda n, *a: asked.append(n) or []):
            F.plan("r", days=3, log=lambda *a: None, skipped=skipped)
        self.assertEqual(asked, ["2022-08-26", "2022-08-28"])
        self.assertEqual(skipped, ["2022-08-24", "2022-08-25", "2022-08-29", "2022-08-30"])

    def test_plan_with_images_the_archive_has_no_position_for(self):
        """2021-09-07: every CCD of the middle image came with empty positions, and the follow-up crashed (13 jobs)."""
        F = self.F
        d = self.runs / "r"
        d.mkdir()
        (d / "run.json").write_text(json.dumps(dict(night="2031-08-27", ra=10.0, dec=5.0)))
        (d / "exposures.json").write_text(json.dumps([dict(filter="VR")]))
        ex = [dict(image=f"im{i}", filter="VR", date="2031-08-28T05:00:00") for i in range(20)]
        lead = dict(id=1, mjd_mid=F.Time("2031-08-28T05:00:00").mjd, ra_mid=10.0, dec_mid=5.0, ra_rate=0.0,
                    dec_rate=0.0, rate_arcsec_h=30.0)
        self.patch(F.D, "CACHE", self.tmp / "cache")
        row = lambda ccd, *box: {"hdu:hdu_idx": ccd, "hdu:CCDNUM": ccd, **dict(zip(
            ("hdu:ra_min", "hdu:ra_max", "hdu:dec_min", "hdu:dec_max"), box))}
        empty, good = [row(27, *[None] * 4)], [row(27, *[None] * 4), row(28, 9.0, 11.0, 4.0, 6.0)]
        for answers, want, n in (([empty, good], [("2031-08-28", "VR", 28, [1], ["lead"])], 2),
                                 ([empty] * 5, [], F.POINTING_TRIES)):
            with self.subTest(n=n), mock.patch.object(F, "_leads", return_value=[(lead, "lead")]), \
                    mock.patch.object(F.D, "find_exposures", return_value=ex), \
                    mock.patch.object(F.D, "_request") as req:
                req.return_value.json.side_effect = [[{}] + a for a in answers]
                self.assertEqual(F.plan("r", nights=["2031-08-28"], log=lambda *a: None), want)
                self.assertEqual(req.call_count, n)
            for f in (self.tmp / "cache" / "hdus").iterdir():
                f.unlink()


class TestQueueSkip(QueueCase):
    NIGHT = "2022-08-24"

    def setUp(self):
        super().setUp()
        self.Q.F._GAPCFG.clear()

    def test_queued_wide_gap_piece_is_skipped_not_deleted(self):
        Q, F = self.Q, self.Q.F
        with Q._locked() as q:
            q["runs"]["r"] = dict(state="A")
            Q._add(q, type="group", run="r", stage="A", night="2022-08-27", filter="VR", ccd=36, ids=[7],
                   kinds=["lead"])
            Q._add(q, type="group", run="r", stage="A", night="2022-08-25", filter="VR", ccd=36, ids=[7],
                   kinds=["lead"])
        done = []
        with mock.patch.object(F, "do_group", side_effect=lambda *a, **k: done.append(a[1])), \
                mock.patch.object(Q, "_finish_stage"):
            Q.run_next(log=lambda *a: None)
            Q.run_next(log=lambda *a: None)
        self.assertEqual(done, ["2022-08-25"])        # the adjacent night still runs
        items = json.loads((self.dir / "queue.json").read_text())["items"]
        self.assertEqual([i["type"] for i in items], ["group", "group", "finish"])
        self.assertEqual(items[2]["status"], "done")
        self.assertEqual(items[0]["status"], "done")
        self.assertIn(F.FAR_WHY, items[0]["note"])
        self.assertNotIn("note", items[1])


class TestSiteWords(unittest.TestCase):
    def test_lead_status_says_too_far_apart(self):
        from hunt import export as E
        self.assertIn("too far apart", E.FOLLOW_WORDS["too far apart"])
        self.assertIn("too far", E.PAGE_WORDS["too far apart"])
        self.assertFalse(E._usable_look(_row()[0], [], "too far apart"))


if __name__ == "__main__":
    unittest.main()
