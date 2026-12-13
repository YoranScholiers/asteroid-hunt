"""One GPU job at a time, across containers (CLI runs, dashboard jobs, batch).

A file lock on the shared data drive: every process that uses the GPU for a whole unit
holds it; others wait. The lock file also records who holds it, for the dashboard.
"""
import contextlib
import fcntl
import json
import os
import time
from pathlib import Path

LOCK = Path("/data/.gpu.lock")


@contextlib.contextmanager
def gpu_lock(what, log=print):
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    f = open(LOCK, "a+")
    try:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            h = holder()
            log(f"GPU busy ({h.get('what') if h else 'another job'}); waiting for it to finish ...")
            fcntl.flock(f, fcntl.LOCK_EX)
            log("GPU free; starting")
        f.seek(0)
        f.truncate()
        f.write(json.dumps(dict(what=what, since=time.time(), pid=os.getpid(), host=os.uname().nodename)))
        f.flush()
        yield
    finally:
        try:
            f.seek(0)
            f.truncate()
            f.flush()
        except OSError:
            pass
        fcntl.flock(f, fcntl.LOCK_UN)
        f.close()


def holder():
    """Who holds the lock (dict) or None. The content is only trusted if the lock is really held."""
    if not LOCK.exists():
        return None
    with open(LOCK, "a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            f.seek(0)
            try:
                return json.loads(f.read() or "{}") or {"what": "unknown job"}
            except ValueError:
                return {"what": "unknown job"}
        fcntl.flock(f, fcntl.LOCK_UN)
        return None
