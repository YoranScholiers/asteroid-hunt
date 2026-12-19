"""Found-again checks of 2026-12-19: a found spot that belongs to another object ('taken'), 'recovered' without a
noise control, brightness that does not fit, and link sightings claimed by another lead's follow-up. The numbers
are those of lead 2022-08-24 c28_mba #20 and draft ah6pthem (c35_mba #12 of 08-24 + c27_mba #14 of 08-27), with
every RA shifted by the same amount (unconfirmed objects: no real positions in the public repo; only differences
matter)."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

N24, N27 = "2022-08-24", "2022-08-27"
RUN20 = "decam_2022-08-24_294.8_-20.8_c28_mba"
RUN12 = "decam_2022-08-24_294.8_-20.8_c35_mba"
RUN14 = "decam_2022-08-27_294.8_-20.8_c27_mba"
# lead #20 (08-24), its 08-27 'found again' row, and that night's own detection #14 (ah6pthem)
L20 = dict(id=20, status="PASS", mjd_mid=59816.087259, ra_mid=194.873679, dec_mid=-20.692722,
           ra_rate=-16.24, dec_rate=-4.901, mag=24.84, rate_arcsec_h=16.964, lh=21.9)
L12 = dict(id=12, status="PASS", mjd_mid=59816.09931, ra_mid=194.825216, dec_mid=-20.895009,
           ra_rate=-17.166, dec_rate=5.5, mag=23.59, rate_arcsec_h=18.025, lh=15.0)
D14 = dict(id=14, status="PASS", mjd_mid=59819.045431, ra_mid=194.535333, dec_mid=-20.781579,
           ra_rate=-13.369, dec_rate=5.779, mag=23.74, rate_arcsec_h=14.565, lh=24.0)
REC20 = dict(id=20, kind="lead", known="", night=N27, filter="VR", ccd=27, dt_days=2.945, verdict="recovered",
             snr=11.16, flux_ratio=0.48, ra_rec=194.536932, dec_rec=-20.780775, mjd_rec=59819.03261,
             control_p99=np.nan, mag_disc=24.84)


def _cands(rows):
    from astropy.table import Table
    keys = ["id", "status", "known", "mjd_mid", "ra_mid", "dec_mid", "ra_rate", "dec_rate", "mag", "rate_arcsec_h",
            "lh"]
    return Table({k: [r.get(k, "") if k in ("status", "known") else r.get(k, 0.0) for r in rows] for k in keys})


def _row(**kw):
    from astropy.table import Table
    d = dict(REC20, **kw)
    return Table({k: [v] for k, v in d.items()})


class TestTaken(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.runs = Path(self.tmp.name)
        from hunt import followup as F
        F._DETS.clear()
        self.p = mock.patch.object(F, "RUNS", self.runs)
        self.p.start()
        # these numbers span 3 days, beyond the follow-up's ~1-day limit (test_followup_gap): lifted here so the
        # 'taken' logic itself is still tested on them (it also guards link_conflicts and older tables)
        self.g = mock.patch.object(F, "max_gap_mba", return_value=99.0)
        self.g.start()

    def tearDown(self):
        self.g.stop()
        self.p.stop()
        self.tmp.cleanup()

    def _run(self, name, rows, night, ccd, ra=294.8, dec=-20.8):
        d = self.runs / name
        d.mkdir(exist_ok=True)
        _cands(rows).write(d / "candidates.ecsv", overwrite=True)
        (d / "run.json").write_text(json.dumps(dict(night=night, ccdnum=ccd, ra=ra, dec=dec)))
        (d / "exposures.json").write_text(json.dumps([dict(filter="VR")]))
        return d

    def test_lead_20_spot_is_taken_by_14(self):
        from hunt import followup as F
        self._run(RUN14, [D14], N27, 27)
        t = _row(control_p99=3.0)                     # even with a noise control: the spot is someone else's
        v, why, tk = F.effective_verdict(t[0], t.colnames, (L20["ra_rate"], L20["dec_rate"]), N24)
        self.assertEqual(v, "taken")
        self.assertEqual((tk["run"], tk["id"]), (RUN14, 14))
        self.assertAlmostEqual(tk["sep"], 4.8, delta=0.15)
        self.assertAlmostEqual(tk["dv"], 11.1, delta=0.1)
        self.assertIn(f"{RUN14}#14", why)
        self.assertEqual(F.new_two_night(t, {20: (L20["ra_rate"], L20["dec_rate"])}, N24), {})

    def test_same_object_moving_alike_is_not_taken(self):
        """#12 -> #14 is one object (ah6pthem, orbit residual 0.05"): rates 3.8"/h apart in 3 days, allowed 5.3."""
        from hunt import followup as F
        self._run(RUN14, [D14], N27, 27)
        self.assertAlmostEqual(F.rate_allow(16.3, 2.946), 5.3, delta=0.05)
        t = _row(control_p99=3.0)
        v, _, tk = F.effective_verdict(t[0], t.colnames, (L12["ra_rate"], L12["dec_rate"]), N24)
        self.assertEqual((v, tk), ("recovered", None))

    def test_low_neighbours_and_far_ones_do_not_take(self):
        from hunt import followup as F
        low = dict(D14, status="low")
        far = dict(D14, id=15, ra_mid=D14["ra_mid"] + 8 / 3600)         # ~7" away
        self._run(RUN14, [low, far], N27, 27)
        t = _row(control_p99=3.0)
        self.assertEqual(F.effective_verdict(t[0], t.colnames, (L20["ra_rate"], L20["dec_rate"]), N24)[0],
                         "recovered")

    def test_one_alike_detection_wins_over_a_different_one(self):
        """A bright object is often detected twice at a spot (a faint copy at a wrong trial speed): if any
        detection there moves like the lead, the spot is the lead's."""
        from hunt import followup as F
        same = dict(D14, id=16, ra_rate=L20["ra_rate"], dec_rate=L20["dec_rate"], mag=24.9)
        self._run(RUN14, [D14, same], N27, 27)
        t = _row(control_p99=3.0)
        self.assertEqual(F.effective_verdict(t[0], t.colnames, (L20["ra_rate"], L20["dec_rate"]), N24)[0],
                         "recovered")

    def test_known_control_matched_by_name(self):
        from hunt import followup as F
        self._run(RUN14, [dict(D14, status="KNOWN", known="2019 UT67")], N27, 27)
        t = _row(control_p99=3.0, kind="known", known="2019 UT67")
        self.assertEqual(F.effective_verdict(t[0], t.colnames, (L20["ra_rate"], L20["dec_rate"]), N24)[0],
                         "recovered")

    def test_no_noise_control_is_cant_tell(self):
        from hunt import followup as F
        t = _row()                                    # control_p99 NaN, as #20's real row; no own search there
        v, why, _ = F.effective_verdict(t[0], t.colnames, (L20["ra_rate"], L20["dec_rate"]), N24)
        self.assertEqual((v, why), ("inconclusive", "no noise control"))
        self.assertEqual(F.new_two_night(t, {20: (L20["ra_rate"], L20["dec_rate"])}, N24), {})
        t = _row(control_p99=3.0)
        self.assertEqual(F.new_two_night(t, {20: (L20["ra_rate"], L20["dec_rate"])}, N24), {20: [N27]})

    def test_control_score_needs_the_noise_control(self):
        from hunt import followup as F
        t = _row(kind="known", known="2014 KS109")
        self.assertEqual(F.control_score(t), [0, 1])
        t = _row(kind="known", known="2014 KS109", control_p99=4.0)
        self.assertEqual(F.control_score(t), [1, 1])

    def test_much_brighter_in_the_discovery_filter_is_cant_tell(self):
        from hunt import followup as F
        rate = (L20["ra_rate"], L20["dec_rate"])
        t = _row(control_p99=3.0, flux_ratio=2.8)
        v, why, _ = F.effective_verdict(t[0], t.colnames, rate, N24, filt0="VR")
        self.assertEqual(v, "inconclusive")
        self.assertIn("brighter", why)
        t = _row(control_p99=3.0, flux_ratio=2.8, filter="g")        # another filter: colour, allowed
        self.assertEqual(F.effective_verdict(t[0], t.colnames, rate, N24, filt0="VR")[0], "recovered")

    def test_link_conflict_names_the_other_claim(self):
        """ah6pthem's 08-27 sighting (#14) was also #20's 'found again' spot."""
        from hunt import followup as F
        from hunt.names import member
        self._run(RUN14, [D14], N27, 27)
        self._run(RUN12, [L12], N24, 35)
        d20 = self._run(RUN20, [L20], N24, 28)
        _row().write(d20 / F.OUT, overwrite=True)
        got = F.link_conflicts([member(RUN12, 12), member(RUN14, 14)])
        self.assertEqual(len(got), 1)
        self.assertIn(member(RUN20, 20), got[0])
        self.assertIn(member(RUN14, 14), got[0])
        # a claim by a lead that moves like the link's member is agreement, not a conflict
        _cands([dict(L20, ra_rate=D14["ra_rate"], dec_rate=D14["dec_rate"])]).write(d20 / "candidates.ecsv",
                                                                                    overwrite=True)
        self.assertEqual(F.link_conflicts([member(RUN12, 12), member(RUN14, 14)]), [])

    def test_site_words_for_taken(self):
        from hunt import export as X
        self.assertIn("taken", X.FOLLOW_WORDS)
        self.assertIn("does not count", X.PAGE_WORDS["taken"])


class TestRecoverJudge(unittest.TestCase):
    def test_no_control_never_recovered(self):
        from hunt import recover as R
        self.assertEqual(R.judge(11.2, np.nan, 0.48, 0.3, 2.5, False, 37.6), "inconclusive")
        self.assertEqual(R.judge(11.2, 6.0, 0.48, 0.3, 2.5, False, 37.6), "recovered")
        self.assertEqual(R.judge(11.2, 12.0, 0.48, 0.3, 2.5, False, 37.6), "inconclusive")
        self.assertEqual(R.judge(11.2, 6.0, 0.48, 0.3, 2.5, True, 37.6), "inconclusive")     # box rim
        self.assertEqual(R.judge(2.0, 6.0, 0.1, 0.3, 2.5, False, 37.6), "not seen")
        self.assertEqual(R.judge(2.0, np.nan, 0.1, 0.3, 2.5, False, 2.0), "too shallow")

    def test_control_need_follows_the_target_box(self):
        from hunt import recover as R
        self.assertEqual(R.control_need(1.0), 0.7)                   # unchanged on clean fields
        self.assertAlmostEqual(R.control_need(0.424), 0.34, places=2)  # #20's box: 58% blanked
        self.assertEqual(R.control_need(0.05), 0.2)


if __name__ == "__main__":
    unittest.main()
