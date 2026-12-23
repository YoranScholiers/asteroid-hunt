"""Shared set-up for the tests: use these before writing a new setUp (rule in CLAUDE.md).

TempCase     a throw-away folder in self.tmp, self.patch(...) for the length of one test
QueueCase    a follow-up queue with one run 'r' in an empty runs folder
write_run    a small pretend search run (run.json, exposures.json, candidates.ecsv)
serve        a real HTTP server on a free local port
"""
import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock


class TempCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def patch(self, target, name, *value, **kw):
        """mock.patch.object until the test ends."""
        p = mock.patch.object(target, name, *value, **kw)
        self.addCleanup(p.stop)
        return p.start()

    def patch_all(self, *triples):
        for target, name, value in triples:
            self.patch(target, name, value)


class QueueCase(TempCase):
    NIGHT = "2019-08-31"

    def setUp(self):
        super().setUp()
        from hunt import fuqueue as Q
        self.Q, self.runs, self.dir = Q, self.tmp / "runs", self.tmp / "followup"
        write_run(self.runs, "r", dict(night=self.NIGHT))
        self.patch_all((Q, "DIR", self.dir), (Q, "QUEUE", self.dir / "queue.json"), (Q.F, "RUNS", self.runs))


def write_run(root, name, info, rows=None, exposures=None):
    """root/name with run.json, and exposures.json / candidates.ecsv (a list of dicts) when given."""
    d = Path(root) / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "run.json").write_text(json.dumps(info))
    if exposures is not None:
        (d / "exposures.json").write_text(json.dumps(exposures))
    if rows is not None:
        from astropy.table import Table        # here: the server tests need no astropy
        Table(rows=rows).write(d / "candidates.ecsv", overwrite=True)
    return d


def serve(handler):
    """(url, stop). Stopping takes milliseconds; Python's default checks only every half second."""
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, args=(0.01,), daemon=True).start()

    def stop():
        srv.shutdown()
        srv.server_close()
    return f"http://127.0.0.1:{srv.server_address[1]}", stop
