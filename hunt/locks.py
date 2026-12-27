"""Named locks shared by every process on this machine (file locks on the data drive).

Used so that jobs running side by side never talk to the same archive at once: each process
keeps its own polite limits (connections, spacing), and this lock makes those limits hold
across processes too. Re-entrant within one process (any thread), so a batch's prefetch thread and its
main thread share the lock instead of blocking each other.

Order rule (no deadlocks): never wait for the GPU lock while holding an archive lock. Downloads happen
before `gpu_lock`; code that downloads while holding the GPU lock is fine (the other way round only).
"""
import contextlib
import fcntl
import json
import os
import threading
import time
from pathlib import Path

DIR = Path("/data/.locks")
_guard = threading.Lock()
_state = {}          # name -> dict(fh, count, mu)


def _entry(name):
    with _guard:
        return _state.setdefault(name, dict(fh=None, count=0, mu=threading.Lock()))


@contextlib.contextmanager
def named(name, what="", log=None):
    s = _entry(name)
    with s["mu"]:
        if s["count"] == 0:
            DIR.mkdir(parents=True, exist_ok=True)
            fh = open(DIR / f"{name}.lock", "a+")
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                if log:
                    h = holder(name)
                    log(f"{name} is in use by another job ({(h or {}).get('what') or 'unknown'}); waiting ...")
                fcntl.flock(fh, fcntl.LOCK_EX)
                if log:
                    log(f"{name} free; continuing")
            fh.seek(0)
            fh.truncate()
            fh.write(json.dumps(dict(what=what, since=time.time(), pid=os.getpid())))
            fh.flush()
            s["fh"] = fh
        s["count"] += 1
    try:
        yield
    finally:
        with s["mu"]:
            s["count"] -= 1
            if s["count"] == 0:
                fh, s["fh"] = s["fh"], None
                try:
                    fh.seek(0)
                    fh.truncate()
                    fh.flush()
                except OSError:
                    pass
                fcntl.flock(fh, fcntl.LOCK_UN)
                fh.close()


def if_free(name, fn):
    """Run fn() while holding the lock, only if nobody (this process included) holds it now. Returns True if it ran."""
    s = _entry(name)
    with s["mu"]:
        if s["count"]:
            return False
        DIR.mkdir(parents=True, exist_ok=True)
        with open(DIR / f"{name}.lock", "a+") as fh:
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            fn()                                  # closing the file frees the lock
    return True


def holder(name):
    """Who holds the lock (dict) or None."""
    p = DIR / f"{name}.lock"
    if not p.exists():
        return None
    with open(p, "a+") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            f.seek(0)
            try:
                return json.loads(f.read() or "{}") or {"what": "unknown"}
            except ValueError:
                return {"what": "unknown"}
        fcntl.flock(f, fcntl.LOCK_UN)
        return None
