"""'Pause GPU': the search in progress finishes, no new GPU work starts, the worker agent takes no new units."""
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from hunt import gpulock, worker
from hunt.ledger import Ledger


class TestPause(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.p = [mock.patch.object(gpulock, "PAUSE", d / ".gpu.pause"), mock.patch.object(gpulock, "LOCK", d / ".gpu.lock")]
        for p in self.p:
            p.start()

    def tearDown(self):
        for p in self.p:
            p.stop()
        self.tmp.cleanup()

    def test_on_off_and_expiry(self):
        self.assertIsNone(gpulock.paused())
        gpulock.set_paused(True)
        self.assertIsNotNone(gpulock.paused())
        gpulock.set_paused(False)
        self.assertIsNone(gpulock.paused())
        gpulock.set_paused(True, hours=1)
        self.assertIsNotNone(gpulock.paused())
        with mock.patch.object(gpulock.time, "time", lambda: time.monotonic() + 1e10):
            self.assertIsNone(gpulock.paused())               # past its end time: off

    def test_new_gpu_work_waits_until_resume(self):
        gpulock.set_paused(True)
        started = threading.Event()

        def job():
            with gpulock.gpu_lock("test", log=lambda m: None):
                started.set()
        real_sleep = time.sleep
        with mock.patch.object(gpulock.time, "sleep", lambda s: real_sleep(0.01)):
            t = threading.Thread(target=job)
            t.start()
            self.assertFalse(started.wait(0.3))              # waiting while paused
            gpulock.set_paused(False)
            self.assertTrue(started.wait(5))
            t.join()

    def test_worker_takes_no_work_while_paused(self):
        led = Ledger(Path(self.tmp.name) / "l.sqlite")
        led.add("u1", "revet", ["r"])
        calls = []

        class Dash:
            paused_flag = True

            def paused(self):
                return self.paused_flag

            def submit(self, cmd, args, label):
                calls.append(cmd)
                return "job1"

            def status(self, jid):
                return dict(status="done", rc=0)

        def server(path, body=None):
            body = body or {}
            if path == "claim":
                return {"unit": led.claim("pc", body.get("kinds"))}
            if path == "finish":
                return {"status": led.finish("pc", body["key"], body["ok"], body.get("result"), body.get("error"))}
            return {}
        d = Dash()
        w = worker.Worker(server, d, log=lambda m: None)
        self.assertIsNone(w.step())
        self.assertEqual((calls, led.summary()["units"]), ([], {"queued": 1}))
        d.paused_flag = False
        self.assertEqual(w.step(), "done")


if __name__ == "__main__":
    unittest.main()
