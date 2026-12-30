"""Failed jobs are handled without Claude (user, 2026-12-27): the cause in plain words, new tries where they help, a push
only when the user can do something. The log endings are from real failures (Dec 2026), without names and positions."""
import stat
import subprocess
import unittest
from pathlib import Path

from helpers import TempCase
from hunt import autopilot as A, budget, failures as F, gpulock

REAL = [      # (exit code, end of the log, cause)
    (3, "!! NOIRLab archive unavailable (6 consecutive failures; stopping to spare the archive); stopping. Re-run the "
        "same command later.", "archive"),
    (3, "!! NOIRLab unavailable (giving up on https://a.invalid/x (Read timed out. (read timeout=900)));", "archive"),
    (1, "Total Memory: 9873.62 MB\nTraceback (most recent call last):\nRuntimeError: Unable to allocate GPU memory "
        "(3700644864 bytes). Error code = 2", "gpu_memory"),
    (1, "RuntimeError: GPU search kernel launch failed. Error code = 2", "gpu_memory"),
    (1, "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 1.19 GiB.", "gpu_memory"),
    (1, "JPL sb_ident failed: ReadTimeout(ReadTimeoutError(\"Read timed out. (read timeout=400)\"))\nMPC CND: 64 positions "
        "checked\n!! JPL or the MPC did not answer: nothing written\n!! the identity check of the chosen candidates did "
        "not complete: nothing changed", "lookup"),
    (1, "DECam: 40 exposure(s) without MAGZERO and only 0 calibrated: skipped\nDECam: image cleaning: standard\n!! x "
        "failed: ValueError('need at least one array to stack')\nnight done: 0 of 16 searches", "no_calibration"),
    (1, "    raise EmptyImages(\nhunt.decam.EmptyImages: the 9 images left of CCD 27 are empty (no pixels to measure)",
     "empty_images"),
    (1, "76 exposures\n--offline: 3 files are not cached; not downloading", "not_saved"),
    (1, "--offline: the image list of 2031-02-03 is not cached; not asking the archive", "not_saved"),
    (1, "no recovered rows with positions for #118 on 2031-02-03 in recovery_colours.ecsv", "no_measurements"),
    (2, "hunt decam-run: error: argument --ra: invalid float value: ''", "command"),
    (-9, "loading images", "memory"),
    (1, "    ~~~^^^\nIndexError: list index out of range", "unknown"),
    (1, "FileNotFoundError: [Errno 2] No such file or directory: 'run.json'", "unknown"),
    (1, "!! decam_x_c29 failed: ValueError('x')\nnight done: 6 of 8 searches; failed: ['decam_x_c29']", "part_of_night"),
    (1, "!! decam_x_c29 failed: ValueError('x')\nnight done: 0 of 8 searches; failed: ['decam_x_c29']", "unknown"),
    # trouble that was solved on the way is not the reason
    (1, "IRSA looks unavailable (3 consecutive failures): pausing\n" + "step\n" * 9 + "KeyError: 'x'", "unknown"),
]


class TestDiagnose(unittest.TestCase):
    def test_real_failures(self):
        for rc, text, code in REAL:
            self.assertEqual(F.diagnose(rc, text.splitlines()).code, code, text[-80:])

    def test_key_line(self):
        self.assertEqual(F.key_line(["$ python -m hunt x", "IndexError: list index out of range", "", "bye"]),
                         "IndexError: list index out of range")
        self.assertEqual(F.key_line([]), "")


class TestHandle(TempCase):
    def setUp(self):
        super().setUp()
        (self.tmp / "jobs").mkdir()
        self.pushed, self.noted, self.queued, self.n = [], [], [], 0
        self.patch_all((A, "DATA", self.tmp), (A, "ESC", self.tmp / "esc"), (A, "STATE", self.tmp / "state.json"),
                       (budget, "pause_until", lambda s: None), (gpulock, "holder", lambda: None),
                       (gpulock, "paused", lambda: None))
        self.patch(A, "notify", side_effect=lambda cfg, t, m, *a, **k: self.pushed.append((t, m)) or True)
        self.patch(A, "digest", side_effect=lambda ln, *a: self.noted.append(ln))
        self.patch(A, "_api", side_effect=lambda path, body=None: self.queued.append(body))
        self.state = {}

    def fail(self, text, cmd="mpc-check", label="identity check", rc=1, args=("r", "--ids", "1")):
        self.n += 1
        jid = f"2031{self.n:03d}"
        (self.tmp / "jobs" / f"{jid}.log").write_text(text)
        j = dict(id=jid, cmd=cmd, args=list(args), label=label, rc=rc, status="failed", log=f"jobs/{jid}.log")
        A.handle_failure({}, self.state, j, lambda *a: None)
        return j

    def due(self, **more):
        """Let all waiting times pass and run the retries."""
        for r in self.state.get("retry_queue", []):
            r["at"] = 0
        A.run_retries(more, self.state, [], lambda *a: None)

    def test_lookup_is_retried_and_never_pushed(self):
        for k in range(1, 4):
            self.fail(REAL[5][1])
            self.assertEqual(len(self.state["retry_queue"]), 1)
            A.run_retries({}, self.state, [], lambda *a: None)      # not its time yet
            self.assertEqual(len(self.queued), k - 1)
            self.due()
            self.assertEqual(self.queued[-1], dict(cmd="mpc-check", args=["r", "--ids", "1"], label="identity check"))
        self.fail(REAL[5][1])                                       # the fourth time: stop
        self.assertEqual(self.state["retry_queue"], [])
        self.assertIn("stopped trying", self.noted[-1])
        self.assertEqual((len(self.queued), self.pushed), (3, []))

    def test_card_memory_pushes_only_after_the_retry(self):
        self.fail(REAL[4][1], cmd="revet")
        self.assertEqual(self.pushed, [])
        self.patch(gpulock, "holder", lambda: dict(what="a search"))
        self.due()
        self.assertEqual(self.queued, [])                           # card in use: wait
        self.patch(gpulock, "holder", lambda: None)
        self.due()
        self.fail(REAL[4][1], cmd="revet")
        self.assertEqual([t for t, _ in self.pushed], ["asteroid-hunt: the graphics card ran out of memory"])
        self.assertIn("Close other programs", self.pushed[0][1])

    def test_unknown_is_pushed_once_a_day_with_the_log_line(self):
        for n in (1, 2):
            self.fail(f"IndexError: list index {n} out of range", cmd="ades-link", args=(str(n),))
        self.assertEqual(len(self.pushed), 1)
        self.assertIn("IndexError: list index 1 out of range", self.pushed[0][1])
        self.assertIn("Ask Claude", self.pushed[0][1])
        self.assertEqual(len(self.noted), 1)                        # the second one: daily summary
        self.assertFalse((self.tmp / "esc").exists())               # nothing asked Claude
        self.state["trouble_pushed"] = {k: 0 for k in self.state["trouble_pushed"]}
        self.fail("IndexError: list index 3 out of range", cmd="ades-link", args=("3",))
        self.assertEqual(len(self.pushed), 2)                       # the next day again

    def test_disk_full_waits_for_room(self):
        self.fail("OSError: [Errno 28] No space left on device", cmd="revet")
        self.assertEqual([t for t, _ in self.pushed], ["asteroid-hunt: the disk is full"])
        self.due(min_free_gb=1e9)
        self.assertEqual(self.queued, [])
        self.due(min_free_gb=0)
        self.assertEqual(len(self.queued), 1)

    def test_lists_do_their_own_retries(self):
        for label, cmd in (("[worker] search night", "decam-night"), ("[autopilot] [idle] test key=x", "decam-run"),
                           ("[autopilot] follow-up item (3 waiting)", "followup-next"),
                           ("[autopilot] 3 night(s)", "decam-batch")):
            for _ in range(2):
                self.fail(REAL[4][1], cmd=cmd, label=label, args=(label,))
        self.assertNotIn("retry_queue", self.state)
        # after the last try: a real search that doesn't fit the card is told once, tests and follow-up pieces are not
        self.assertEqual(len(self.pushed), 1)
        self.assertIn("search a whole night", self.pushed[0][1])

    def test_archive_pause_and_work_already_done(self):
        j = self.fail(REAL[0][1], rc=3)
        self.patch(budget, "pause_until", lambda s: "2999-01-01T00:00:00+00:00")
        self.due()
        self.assertEqual((self.queued, len(self.state["retry_queue"]), self.pushed), ([], 1, []))
        A.run_retries({}, self.state, [dict(j, id="2031999", status="done")], lambda *a: None)
        self.assertEqual((self.queued, self.state["retry_queue"]), ([], []))

    def test_same_job_is_handled_once(self):
        j = self.fail("KeyError: 'x'")
        A.handle_failure({}, self.state, j, lambda *a: None)
        self.assertEqual((len(self.pushed), len(self.noted)), (1, 0))

    def test_low_disk_is_told_once_a_day(self):
        self.patch(A, "config", return_value=dict(A.DEFAULTS, enabled=True, min_free_gb=10 ** 9))
        self.patch(A, "_api", return_value=[])
        for _ in range(3):
            A._tick(lambda *a: None, False)
        self.assertEqual(len(self.pushed), 1)


class TestAskClaude(TempCase):
    SCRIPT = Path(A.__file__).parent.parent / "scripts" / "ask_claude.sh"

    def setUp(self):
        super().setUp()
        self.esc = self.tmp / "autopilot" / "escalations"
        (self.tmp / "jobs").mkdir()
        (self.tmp / "jobs" / "j1.log").write_text("KeyError: 'x'\n")
        self.patch_all((A, "DATA", self.tmp), (A, "ESC", self.esc), (A, "STATE", self.tmp / "state.json"))
        self.job = dict(id="j1", cmd="link", args=[], status="failed", rc=1, log="jobs/j1.log")

    def run_script(self, claude=None):
        """The host script with a pretend claude program (None: not installed)."""
        bin = self.tmp / "bin"
        bin.mkdir(exist_ok=True)
        for tool in ("bash", "dirname", "basename", "mkdir", "flock", "mv", "rm", "timeout", "touch"):
            path = next(Path(p) / tool for p in ("/usr/bin", "/bin") if (Path(p) / tool).exists())
            if not (bin / tool).exists():
                (bin / tool).symlink_to(path)
        if claude:
            f = bin / "claude"
            f.write_text(f"#!/bin/bash\ntouch {self.tmp}/started\n{claude}\n")
            f.chmod(f.stat().st_mode | stat.S_IXUSR)
        subprocess.run([str(bin / "bash"), str(self.SCRIPT)], env=dict(PATH=str(bin), DATA_DIR=str(self.tmp)), check=True,
                       capture_output=True, timeout=30)

    def test_only_the_button_starts_claude(self):
        (self.esc / "queue").mkdir(parents=True)
        (self.esc / "queue" / "old.json").write_text("{}")           # a request of the old automatic kind
        self.run_script("echo '# it is fine'")
        self.assertFalse((self.tmp / "started").exists())
        A.ask_claude(self.job)
        self.assertTrue(A.failure_info(self.job, {})["asked"])
        self.run_script("echo '# it is fine'")
        info = A.failure_info(self.job, {})
        self.assertEqual((info["report"].strip(), info["asked"]), ("# it is fine", None))
        with self.assertRaises(ValueError):
            A.ask_claude(self.job)                                   # there is a report already
        with self.assertRaises(ValueError):
            A.ask_claude(dict(self.job, id="j2", status="done"))

    def test_without_claude(self):
        A.ask_claude(self.job)
        self.run_script()
        self.assertIn("not installed", A.failure_info(self.job, {})["report"])
        self.assertEqual([f.name for f in (self.esc / "done").iterdir()], ["j1.json"])

    def test_nothing_else_mentions_the_claude_program(self):
        root = Path(A.__file__).parent.parent
        for f in [*root.glob("hunt/*.py"), *root.glob("scripts/*")]:
            if f.is_file() and f.name != "ask_claude.sh":
                self.assertNotRegex(f.read_text(errors="replace"), r"\bclaude -p\b|[\"']claude[\"']", f.name)


if __name__ == "__main__":
    unittest.main()
