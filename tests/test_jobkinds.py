import unittest


class TestJobKinds(unittest.TestCase):
    def setUp(self):
        from hunt import dashboard as D
        self.D = D

    def test_every_allowed_command_has_a_kind(self):
        D = self.D
        listed = set().union(*D.JOB_KINDS.values())
        self.assertEqual(sorted(D.ALLOWED_CMDS - listed), [])
        self.assertEqual(D.job_kind("nonsense"), "download")     # unknown -> the slow kind

    def test_pick_next(self):
        D = self.D
        j = lambda i, cmd, st="queued": dict(id=i, cmd=cmd, status=st)
        # nothing running: plain first in, first out
        self.assertEqual(D.pick_next([j(1, "decam-run"), j(2, "revet")])["id"], 1)
        # a download job runs: the first non-download job goes first
        self.assertEqual(D.pick_next([j(0, "followup-next", "running"), j(1, "decam-run"), j(2, "revet"),
                                      j(3, "export-site")])["id"], 2)
        # only download jobs waiting: still started (side by side, downloads serialise on the archive lock)
        self.assertEqual(D.pick_next([j(0, "decam-run", "running"), j(1, "decam-run")])["id"], 1)
        # a local job runs: FIFO
        self.assertEqual(D.pick_next([j(0, "revet", "running"), j(1, "decam-run"), j(2, "flags")])["id"], 1)
        self.assertIsNone(D.pick_next([j(0, "revet", "done")]))

    def test_start_next_moves_to_front(self):
        D = self.D
        j = lambda i, cmd, st="queued", **k: dict(id=i, cmd=cmd, status=st, **k)
        self.assertEqual(D.pick_next([j(1, "decam-run"), j(2, "decam-run", front=5.0)])["id"], 2)
        # two pressed: the first one pressed goes first
        self.assertEqual(D.pick_next([j(1, "revet", front=9.0), j(2, "revet", front=5.0), j(3, "revet")])["id"], 2)
        # a download job runs: a local job still goes before a download job that was moved to the front
        self.assertEqual(D.pick_next([j(0, "decam-run", "running"), j(1, "decam-run", front=1.0),
                                      j(2, "flags")])["id"], 2)

    def test_lane_survives_a_full_disk_and_a_job_that_cannot_start(self):
        """2026-12-30: an error while starting a job ended that lane for good, and the job stayed 'running'."""
        import errno, tempfile, types
        from pathlib import Path
        from unittest import mock
        D = self.D
        with tempfile.TemporaryDirectory() as d, mock.patch.object(D, "DATA", Path(d)), \
                mock.patch.object(D, "JOBS", Path(d) / "jobs"), mock.patch.object(D.Jobs, "MAX_PARALLEL", 0), \
                mock.patch.object(D.Jobs, "FULL_DISK_S", 0), mock.patch("builtins.print"):
            q = D.Jobs()                                               # no lanes: the steps are done here
            jid = q.submit("link", [])["id"]
            with mock.patch.object(D.subprocess, "Popen", side_effect=OSError(errno.ENOSPC, "No space left on device")):
                self.assertTrue(q._lane_step())
            self.assertEqual(q.get(jid)["status"], "queued")            # it waits for room
            ok, fails, save = types.SimpleNamespace(wait=lambda: 0, pid=1), [1, 1], q._save

            def full(j):                                               # full again when the job ends
                if j["status"] == "done" and fails:
                    raise OSError(fails.pop(), "x")
                save(j)
            with mock.patch.object(D.subprocess, "Popen", return_value=ok), mock.patch.object(q, "_save", full):
                self.assertTrue(q._lane_step())
            self.assertEqual((q.get(jid)["status"], q.procs), ("done", {}))
            jid = q.submit("link", [])["id"]
            with mock.patch.object(D.subprocess, "Popen", side_effect=PermissionError("no")):
                q._lane_step()
            self.assertEqual(q.get(jid)["status"], "failed")
            self.assertIn("could not start", q.get(jid)["error"])
            self.assertFalse(q._lane_step())

    def test_automation_shows_no_secrets_and_pause_resume(self):
        import tempfile
        from pathlib import Path
        from unittest import mock
        from hunt import autopilot as A, fuqueue as Q
        D = self.D
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "config.json").write_text('{"enabled": true, "ntfy_token": "SECRET", "ntfy_url": "https://x/y"}')
            with mock.patch.object(A, "STATE", d / "state.json"), mock.patch.object(A, "CONFIG", d / "config.json"), \
                    mock.patch.object(Q, "QUEUE", d / "queue.json"):
                out = D.automation()
                self.assertNotIn("SECRET", repr(out))
                self.assertNotIn("https://x/y", repr(out))
                self.assertFalse(out["autopilot"]["paused"])
                D.automation_action("pause", {"hours": 2})
                self.assertTrue(D.automation()["autopilot"]["paused"])
                with self.assertRaises(ValueError):
                    D.automation_action("pause", {"hours": 9999})
                D.automation_action("resume", {})
                self.assertFalse(D.automation()["autopilot"]["paused"])
                with self.assertRaises(FileNotFoundError):
                    D.automation_action("nonsense", {})


if __name__ == "__main__":
    unittest.main()
