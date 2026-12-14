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


if __name__ == "__main__":
    unittest.main()
