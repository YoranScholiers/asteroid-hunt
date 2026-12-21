"""Phone pushes never carry run names, run#id leads, field keys, coordinates or host paths (2026-12-22 review).
Every push path is driven for real and the bytes and headers handed to urlopen are inspected; nothing is sent
(urlopen is mocked). All run names, positions and ids here are synthetic."""
import ast
import contextlib
import io
import json
import re
import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from zoneinfo import ZoneInfo

from astropy.table import Table

from hunt import autopilot as A, cli, export, followup as F, fuqueue as Q, names

R1 = "decam_2031-02-03_0.4_+1.5_c05_mba"             # RA near 0, positive Dec
R2 = "decam_2031-02-04_359.9_-12.3_c62"              # RA near 360, negative Dec
R3 = "multi_2031-02-03+1n_200.5_-45.6_c28_inj100"    # multi-night name with '+'
R4 = "cfht_2031-02-05_12.3_+7.8_c13_mba_visits2"
RUNS = (R1, R2, R3, R4)
LINK = names.join_members([(R1, 7), (R2, 9)])
COORDS = ("0.4_+1.5", "359.9_-12.3", "200.5_-45.6", "12.3_+7.8", "359.951234", "-12.345678", "0.012345",
          "23 59 48.30 -12 20 44.4", "00h01m02.3s")
CFG = dict(ntfy_url="https://ntfy.invalid/topic", ntfy_token="tok", timezone="UTC", site_url="https://site.invalid",
           enabled=False, min_free_gb=50)
LEAK = re.compile(r"(?:decam|cfht|ztf|multi)_|\d{4}-\d\d-\d\d_\d|/data/|/home/|/mnt/|\$DATA")


class PushPrivacy(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        for r, night in zip(RUNS, ("2031-02-03", "2031-02-04", "2031-02-03", "2031-02-05")):
            d = self.data / "runs" / r
            d.mkdir(parents=True)
            (d / "run.json").write_text(json.dumps(dict(night=night, ccdnum=5, settings=dict(vmin_arcsec_h=8))))
            Table(rows=[dict(id=i, status="PASS", known="", mag=22.4, rate_arcsec_h=31., mjd_mid=62000., ra_mid=0.4,
                             dec_mid=1.5, ra_rate=-30., dec_rate=5.) for i in (7, 8, 9)]).write(d / "candidates.ecsv")
        (self.data / "jobs").mkdir()
        (self.data / "autopilot").mkdir()
        for mod, key, val in [(A, "DATA", self.data), (A, "DIGEST", self.data / "autopilot/digest.jsonl"),
                              (A, "ESC", self.data / "autopilot/escalations"), (A, "STATE", self.data / "state.json"),
                              (F, "RUNS", self.data / "runs"), (cli, "RUNS", self.data / "runs"),
                              (export, "SALT", self.data / "autopilot/site_salt")]:
            p = mock.patch.object(mod, key, val)
            p.start()
            self.addCleanup(p.stop)
        self.posts = []

        def urlopen(req, timeout=None):
            self.posts.append((dict(req.header_items()), req.data.decode()))
            return SimpleNamespace(read=lambda: b"")
        p = mock.patch.object(A.urllib.request, "urlopen", urlopen)
        p.start()
        self.addCleanup(p.stop)
        for name, val in [("config", CFG), ("request_escalation", None)]:
            p = mock.patch.object(A, name, return_value=val)
            p.start()
            self.addCleanup(p.stop)

    def assert_clean(self, *useful):
        self.assertTrue(self.posts, "nothing was pushed")
        for headers, body in self.posts:
            for text in (headers.get("Title", ""), body):
                self.assertFalse(LEAK.search(text), text)
                for r in RUNS:
                    self.assertNotIn(r, text)
                for c in COORDS:
                    self.assertNotIn(c, text)
            self.assertNotIn("site.invalid/object", body)       # the tap link goes in the Click header only
        allt = " ".join(h.get("Title", "") + " " + b for h, b in self.posts)
        for w in useful:
            self.assertIn(w, allt)

    def job_log(self, jid, text):
        (self.data / "jobs" / f"{jid}.log").write_text(text)
        return f"jobs/{jid}.log"

    # ---------------------------------------------------------------- the push paths
    def test_links_single_and_multi(self):
        for links in ([(LINK, 2, 22.5, 31.0)], [(LINK, 2, 22.5, 31.0), (names.join_members([(R3, 8), (R4, 7)]), 3, 23.1, 2.5)]):
            self.posts.clear()
            with mock.patch.object(A, "_new_links", return_value=links), mock.patch.object(A, "submit"), \
                    mock.patch.object(F, "existing_draft", return_value=None), \
                    mock.patch.object(F, "link_conflicts", return_value=[f"{R1}#7 also claimed by {R2}#9"]), \
                    mock.patch("hunt.provenance.link_identity", return_value=("ok", {})), \
                    mock.patch.object(A, "_link_rows", return_value=object()), \
                    mock.patch("hunt.provenance.link_conflict", return_value=False), \
                    mock.patch.object(A, "_expected_generations", return_value=["g1", "g2"]), \
                    mock.patch("hunt.marks.junk_members", return_value=[f"{R1}#7"]):
                A._dispatch_links(CFG, {"links_notified": [k for k, *_ in links]}, lambda *a: None)
            self.assert_clean("mag 22.5", "nights")

    def test_two_night_checked_and_unchecked(self):
        rec = dict(push_checked=[7], push_unchecked=[8], new_checked=[7], new_unchecked=[8, 9],
                   new_two_night={"7": ["2031-02-04"]}, controls=[1, 2], identified_again=[f"#3 {R2}#4"],
                   not_followed=[9], taken=[f"{R1}#9 also claimed by {R2}#4"], failed_pieces=2)
        F._notify(R1, rec, lambda *a: None)
        self.assert_clean("Lead #7", "4 Feb 2031", "#8")
        self.assertTrue(any("Click" in h and "object.html" in h["Click"] for h, _ in self.posts))   # link kept

    def test_failed_manual_job(self):
        log = self.job_log("j1", f"start {R2}\n!! {R2} #9 failed: ValueError('bad at 359.951234 -12.345678')\n"
                                 f"see /data/runs/{R2}/log.txt\n")
        job = dict(id="j1", status="failed", cmd="decam-run", args=["--name", R2], label=f"search {R2}", rc=1,
                   log=log, started=time.time() - 120, ended=time.time())
        A.notify_jobs(CFG, dict(notify_jobs_since=0), [job], lambda *a: None)
        self.assert_clean("FAILED", "stopped with an error", "job j1")

    def test_failed_job_reasons(self):
        for tail, reason in [("!! NOIRLab archive unavailable (HTTPError 503)", "an archive was unavailable"),
                             ("torch.OutOfMemoryError: CUDA out of memory", "out of memory"),
                             ("FileNotFoundError: [Errno 2] No such file", "files not on disk"),
                             ("KeyboardInterrupt", "timed out or was interrupted")]:
            self.posts.clear()
            jid = f"r{abs(hash(reason)) % 999}"
            job = dict(id=jid, status="failed", cmd="revet", args=[R1], label=f"revet {R1}", rc=1,
                       log=self.job_log(jid, f"{R1}: {tail}\n"), started=time.time(), ended=time.time())
            A.notify_jobs(CFG, dict(notify_jobs_since=0), [job], lambda *a: None)
            self.assert_clean(reason)

    def test_autopilot_failed_job_and_disk_full(self):
        job = dict(id="a1", status="failed", cmd="decam-batch", args=[R1], label=f"[autopilot] new field {R1}", rc=1,
                   log=self.job_log("a1", f"!! {R1}#7 failed at 0.012345 +1.5\n"), started=time.time(), ended=time.time())
        with mock.patch.object(A, "_api", return_value=[job]), mock.patch.object(A, "notify_jobs"):
            A._tick(lambda *a: None, False)
        self.assert_clean("job failed", "job a1")
        self.posts.clear()
        cfg = dict(CFG, enabled=True, min_free_gb=10 ** 9)
        with mock.patch.object(A, "config", return_value=cfg), mock.patch.object(A, "_api", return_value=[]), \
                mock.patch.object(A, "notify_jobs"):
            A._tick(lambda *a: None, False)
        self.assert_clean("disk almost full")

    def test_ades_link_unreadable_member(self):
        (self.data / "runs" / R2 / "candidates.ecsv").write_text("# %ECSV 1.0\n# broken")
        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit):
            cli.cmd_ades_link(SimpleNamespace(members=names.split_members(LINK),
                                              trksub="t", min_snr=5, segments=2, rms_floor=.15))
        self.assertIn(R2, out.getvalue())                     # the details stay in the private job log
        job = dict(id="d1", status="failed", cmd="ades-link", args=names.split_members(LINK), rc=1,
                   label="[autopilot] ADES draft + orbit, object over 2 nights",
                   log=self.job_log("d1", out.getvalue()), started=time.time(), ended=time.time())
        A.notify_jobs(CFG, dict(notify_jobs_since=0), [job], lambda *a: None)
        self.assert_clean("a linked candidate could not be read")

    def test_digest_with_every_kind_of_line(self):
        for line, kind in [(f"follow-up done: {R1}: known controls found 1/2", "followup"),
                           (f"link {R1}#7, {R2}#9: same object as draft ah1abcd2; no new draft", "job"),
                           (f"conflict, needs a look: {R1}#7 also claimed by {R3}#8 on 2031-02-04", "job"),
                           (f"[autopilot] new field {R4}: offline, nothing downloaded", "job"),
                           ("x" * 280 + f" {R2}#9 at 359.951234 -12.345678", "job"),     # cut inside the name
                           (f"position 23 59 48.30 -12 20 44.4 in /home/u/data/{R2}", "other")]:
            A.digest(line, kind, lambda *a: None)
        Q._stale_digest(R3, lambda *a: None)
        morning = datetime(2031, 2, 6, 9, 0, tzinfo=ZoneInfo("UTC")).timestamp()
        self.assertTrue(A.send_digest(CFG, {}, lambda *a: None, now=morning))
        self.assert_clean("daily summary", "3 Feb 2031, detector 5 #7", "ah1abcd2", "known controls found 1/2")

    def test_mpc_status_change(self):
        with mock.patch("hunt.submissions.check", return_value=(None, [("ah1abcd2", "x", "W", "P", "2031 AB1")])), \
                mock.patch.object(A, "_api", side_effect=OSError()), mock.patch.object(A, "_dispatch_links"), \
                mock.patch("hunt.collect.collect", return_value=[]):
            A._notify_tick(lambda *a: None)
        self.assert_clean("ah1abcd2", "2031 AB1")

    def test_escalation_report(self):
        rep = self.data / "autopilot/escalations/reports"
        rep.mkdir(parents=True)
        (rep / "j9.md").write_text(f"# {R2} search stopped at 359.951234, -12.345678\n\nThe run {R3} ... see "
                                   f"/data/runs/{R2}/log.txt and $DATA_DIR/jobs/j9.log. Link {LINK} looks fine.\n")
        A.push_escalation_reports(CFG, {}, lambda *a: None)
        self.assert_clean("Claude looked into", "search stopped")

    def test_generic_text_if_the_filter_fails(self):
        with mock.patch.object(names, "public_text", side_effect=RuntimeError("boom")):
            A.notify(CFG, f"title {R1}", f"text {R1}#7", lambda *a: None)
        self.assert_clean()
        self.assertEqual(self.posts[0][0]["Title"], A.GENERIC[0])

    # ---------------------------------------------------------------- the text filter itself
    def test_public_text_keeps_useful_words(self):
        s = names.public_text(f"Lead {R1}#7: mag 22.4, 31.0\"/h, S/N 7.2, trkSub ah1abcd2, 3 of 5, 21 Dec 2026 22:47:06")
        for w in ("3 Feb 2031, detector 5 #7", "mag 22.4", "31.0\"/h", "S/N 7.2", "ah1abcd2", "3 of 5",
                  "21 Dec 2026 22:47:06"):
            self.assertIn(w, s)
        q = names.public_text(names.url_part(LINK))
        self.assertIn("3 Feb 2031, detector 5 #7 + 4 Feb 2031, detector 62 #9", q)
        for t in (s, q, names.public_text(R3), names.public_text(LINK[:20]), names.public_text("field 2031-02-04_359.9_-12.3")):
            self.assertTrue(names.is_public(t))
            self.assertFalse(LEAK.search(t), t)

    def test_notify_is_the_only_place_that_posts_to_ntfy(self):
        root = Path(A.__file__).parent
        for f in root.glob("*.py"):
            src = f.read_text()
            if "ntfy_url" not in src:
                continue
            self.assertEqual(f.name, "autopilot.py", f"{f.name} mentions ntfy_url: pushes go through autopilot.notify")
            tree = ast.parse(src)
            for fn in ast.walk(tree):
                if isinstance(fn, ast.FunctionDef):
                    body = ast.get_source_segment(src, fn) or ""
                    sends = re.search(r"urlopen|Request\(|requests\.(?:post|get|put)|http\.client", body)
                    if fn.name != "notify" and "ntfy_url" in body and sends:
                        self.fail(f"{fn.name} sends to ntfy_url itself: pushes go through autopilot.notify")


if __name__ == "__main__":
    unittest.main()
