"""Plain-language job descriptions for the dashboard (hunt/jobwords.py)."""
import unittest

from hunt.dashboard import ALLOWED_CMDS
from hunt.jobwords import COMMANDS, KINDS, describe, help_list


class TestJobWords(unittest.TestCase):
    def test_ab_depth_test(self):
        j = dict(cmd="decam-run", label="[autopilot] [idle] cleaning A/B test: depth (drop) decam_x key=1",
                 args=["--night", "2019-07-08", "--ccd", "27", "--vmin-arcsec-h", "6.0", "--offline", "--prototype",
                       "--drop-noisy", "0.2", "--inject", "300", "--inject-mag", "21.6", "24.6"])
        a = describe(j)
        self.assertEqual(a["title"], "Check of our own search: ways to clean the images "
                                     "(noisiest 20% of the exposures left out), planted fake asteroids")
        self.assertEqual(a["detail"], "8 Jul 2019, detector 27, asteroid speeds")
        text = " ".join(a["notes"])
        self.assertIn("300 fake asteroids of brightness 21.6 to 24.6 mag", text)
        self.assertIn("noisiest exposures of the night (20% of them)", text)
        self.assertIn("idle-time test", text)

    def test_scramble_and_tno(self):
        a = describe(dict(cmd="decam-run", label="", args=["--night", "2019-09-01", "--ccd", "35",
                                                             "--vmin-arcsec-h", "1.0", "--scramble"]))
        self.assertEqual(a["title"], "Check of our own search: shuffled image times")
        self.assertIn("distant-object speeds", a["detail"])

    def test_night(self):
        a = describe(dict(cmd="decam-night", label="", args=["--night", "2016-03-08", "--ccds", "28,35",
                                                               "--modes", "tno,mba"]))
        self.assertEqual(a["title"], "Search a whole night")
        self.assertEqual(a["detail"], "8 Mar 2016, detectors 28, 35, distant-object speeds + asteroid speeds")

    def test_followup_from_log(self):
        head = ("$ python -m hunt followup-next\nfollow-up item 000057: group decam_2019-07-06_308.8_-19.2_c28_mba\n"
                "== recovery for decam_2019-07-06_308.8_-19.2_c28_mba: 4 candidates, CCD 34, looking at 2019-07-08 VR\n")
        a = describe(dict(cmd="followup-next", label="[autopilot] follow-up item (78 waiting)", args=[]), head)
        self.assertEqual(a["title"], "Follow-up: look for leads on another night")
        self.assertEqual(a["detail"], "4 lead(s) from 6 Jul 2019, detector 28, asteroid speeds · looking on "
                                      "8 Jul 2019, detector 34, filter VR")
        a = describe(dict(cmd="followup-next", label="[autopilot] follow-up item (78 waiting)", args=[]))
        self.assertEqual(a["detail"], "78 pieces waiting")

    def test_lead_checker_pair_reads_differently(self):
        base = ["--night", "2025-10-11", "--ra", "0.6", "--dec", "-1.3", "--ccd", "28", "--vmin-arcsec-h", "6.0",
                "--offline", "--prototype", "--name", "decam_2025-10-11_0.6_-1.3_c28_mba_lcf"]
        run = "decam_2025-10-11_0.6_-1.3_c28_mba"
        a = describe(dict(cmd="decam-run", args=base + ["--inject", "150", "--inject-mag", "24.3", "25.5"],
                          label=f"[idle] lead checker training (fakes) {run} key=lcf-fakes:{run}"))
        b = describe(dict(cmd="decam-run", args=base + ["--scramble"],
                          label=f"[idle] lead checker training (shuffled) {run} key=lcf-shuffled:{run}"))
        self.assertEqual(a["title"], "Lead checker training: planted fake asteroids")
        self.assertEqual(b["title"], "Lead checker training: shuffled image times")
        self.assertEqual(a["detail"], "11 Oct 2025, detector 28, asteroid speeds")
        self.assertIn("learns", a["why"])

    def test_purposes(self):
        def title(cmd, label="", *args):
            return describe(dict(cmd=cmd, label=label, args=list(args)))["title"]
        self.assertEqual(title("decam-night", "[worker] search night", "--night", "2013-08-07"), "New field: search a whole night")
        self.assertEqual(title("decam-batch", "[autopilot] 2 night(s): field RA 1.0"), "New field: search whole nights")
        self.assertEqual(title("decam-run", "[worker] hub test", "--offline"), "Search for moving objects")   # not new sky
        self.assertEqual(title("decam-run", "my own words"), "Search for moving objects")                      # no guess
        self.assertEqual(title("decam-run", "[autopilot] [idle] fast-mover false-alarm test (prototype) x", "--scramble"),
                         "Check of our own search: fast movers, shuffled image times")
        self.assertEqual(title("decam-multinight", "", "decam_x", "--inject", "300"),
                         "Check of our own search: several nights together, planted fake asteroids")

    def test_retry_says_how_many_searches(self):
        runs = [f"decam_2013-08-07_336.4_-10.6_c{c}_mba" for c in (27, 28, 47)] + ["decam_2013-08-06_336.4_-10.6_c28"]
        a = describe(dict(cmd="mpc-check", label="[autopilot] retry identity check of 4 run(s)", args=runs))
        self.assertEqual(a["title"], "Second try: compare candidates with known objects")
        self.assertEqual(a["detail"], "4 searches: 7 Aug 2013, detectors 27, 28, 47, asteroid speeds · "
                                      "6 Aug 2013, detector 28, distant-object speeds")
        a = describe(dict(cmd="mpc-check", label="", args=[runs[0], "--ids", "320", "354"]))
        self.assertEqual(a["detail"], "leads #320, #354, 7 Aug 2013, detector 27, asteroid speeds")

    def test_every_command_is_explained(self):
        for cmd in ALLOWED_CMDS:
            a = describe(dict(cmd=cmd, label="", args=[]))
            self.assertNotEqual(a["title"], cmd)
            for k in ("does", "why", "result"):
                self.assertTrue(a[k].endswith("."), f"{cmd}: no '{k}' sentence")
                self.assertLess(len(a[k]), 180, f"{cmd}: '{k}' is long")
        self.assertEqual(set(COMMANDS), set(ALLOWED_CMDS))
        self.assertTrue(set(COMMANDS.values()) <= set(KINDS))
        titles = [h["title"] for h in help_list()]
        self.assertEqual(len(titles), len(set(titles)))

    def test_no_private_words(self):
        """Titles go to the phone: never a run name, a position, a path or the raw label."""
        run = "decam_2019-08-31_348.7_-6.0_c28_mba"
        label = "[worker] search night RA 348.7 Dec -6.0 SECRETWORD"
        lcf = f"[idle] lead checker training (fakes) {run} SECRETWORD key=lcf-fakes:{run}"
        pos = ["--night", "2019-08-31", "--ra", "348.7", "--dec", "-6.0", "--ccd", "28", "--name", run]
        for cmd in ALLOWED_CMDS:
            for lab in (label, lcf, f"[autopilot] [idle] cleaning A/B test: depth (SECRETWORD) {run}", "[autopilot] SECRETWORD"):
                for args in ([], pos, [run, "--ids", "3"], [f"{run}#3", f"{run}#4"], ["/data/plans/SECRETWORD.ecsv"],
                             ["other_348.7_-6.0"], ["other_348.7_-6.0#3"]):
                    for head in ("", "follow-up item 000057: SECRETWORD other_348.7_-6.0\n"):
                        a = describe(dict(cmd=cmd, label=lab, args=args), head)
                        text = " ".join([a["title"], a["detail"], a["does"], a["why"], a["result"], *a["notes"]])
                        for bad in ("348.7", "-6.0", "decam_", "/data", "SECRETWORD"):
                            self.assertNotIn(bad, text, f"{cmd} {args} {lab}")

    def test_unknown_command_falls_back(self):
        self.assertEqual(describe(dict(cmd="weird", args=["x"]))["title"], "weird")
        self.assertEqual(describe(dict(cmd="link", args=[]))["title"], "Link detections across nights")


if __name__ == "__main__":
    unittest.main()
