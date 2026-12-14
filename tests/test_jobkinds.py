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
