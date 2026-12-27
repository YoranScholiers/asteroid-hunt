"""Counting new nights for the junk checker's exam (hunt/newnights.py): the rules, and one message when there are enough."""
import json
import unittest
from datetime import datetime, timezone

from astropy.table import Table

from helpers import TempCase, write_run
from hunt import autopilot as A, newnights as N

ROW = dict(status="KNOWN", lh=20., psf_corr=.9, frac_pos=.9, mean_med=1., lh_half1=14., exp_half1=14., lh_half2=14.,
           exp_half2=14.)


class TestNewNights(TempCase):
    def setUp(self):
        super().setUp()
        self.patch(N, "DATA", self.tmp)
        (self.tmp / "leadcheck/exam/frozen").mkdir(parents=True)
        (self.tmp / "leadcheck/exam/frozen/cuts.json").write_text(json.dumps(dict(nights=["2031-02-01"])))

    def add(self, night, rows, tail="", picture=True, **settings):
        d = write_run(self.tmp / "runs", f"decam_{night}_1.0_+2.0_c28{tail}", dict(night=night, settings=settings),
                      [dict(ROW, id=i, **r) for i, r in enumerate(rows, 1)])
        (d / "cands").mkdir()
        for i in range(1, len(rows) + 1) if picture else ():
            (d / "cands" / f"{i:04d}.png").touch()
        return d

    def test_rules(self):
        self.add("2031-02-05", [dict(known="A")])                                  # 4 days from a used night: too close
        self.add("2031-02-06", [dict(known="A"), dict(known="A", lh=12.), dict(known="B", lh=9.), dict(known="")])
        self.add("2031-02-07", [dict(known="C", psf_corr=.2)])                      # too weak to be a lead
        self.add("2031-02-08", [dict(known="D")], picture=False)
        self.add("2031-02-09", [dict(known="E")], tail="_ab-base")                  # comparison of settings
        (self.add("2031-02-10", [dict(known="F")]) / "ARCHIVED").touch()
        self.add("2031-02-06", [dict(known="", status="PASS"), dict(known="", status="low")], tail="_scramble", scramble=True)
        c = N.count()
        self.assertEqual((c["per_night"], c["known"], c["shuffled"], c["enough"]), ({"2031-02-06": 1}, 1, 1, False))
        (self.tmp / "leadcheck/exam/result.json").write_text("{}")
        self.assertIsNone(N.count())                                                # the exam is done

    def test_one_message_when_there_are_enough(self):
        sent, state = [], {}
        self.patch(A, "notify", side_effect=lambda cfg, t, m, *a: sent.append(t) or True)
        day = lambda d, h: datetime(2031, 3, d, h, tzinfo=timezone.utc).timestamp()
        N.check({}, state, lambda *a: None, now=day(1, 9))
        self.assertEqual((sent, state["exam"]["nights"]), ([], 0))
        for n in range(6):
            self.add(f"2031-02-{10 + n}", [dict(known=f"K{i}") for i in range(25)])
        self.assertFalse(N.count()["enough"])                                       # the exam also wants both tests
        self.add("2031-02-10", [dict(known="", status="PASS")], tail="_scramble", scramble=True)
        self.assertFalse(N.count()["enough"])
        d = self.add("2031-02-10", [], tail="_inj", inject=300)
        Table(rows=[(True, True), (True, False)], names=("found", "passed")).write(d / "injection.ecsv")
        self.assertEqual(N.count()["fakes"], 1)
        N.check({}, state, lambda *a: None, now=day(1, 10))                         # once a day
        N.check({}, state, lambda *a: None, now=day(2, 7))                          # not before 8
        self.assertEqual(state["exam"]["nights"], 0)
        for d in (2, 3):
            N.check({}, state, lambda *a: None, now=day(d, 9))
        self.assertEqual((len(sent), state["exam"]["known"]), (1, 150))


if __name__ == "__main__":
    unittest.main()
