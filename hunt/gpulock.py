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
# The search runs on the graphics card. HUNT_DEVICE=cpu runs it on the processor instead (slow; for repeating a result on
# a computer without an NVIDIA card, docs/reproduce.md). Never chosen automatically: a broken driver must stop a job, not
# turn a 2-minute search into one of hours.
DEVICE = "cpu" if os.environ.get("HUNT_DEVICE") == "cpu" else "cuda"
PAUSE = Path("/data/.gpu.pause")     # "Pause GPU" on the dashboard: no NEW GPU work on this machine until removed


def paused():
    """The owner paused GPU work on this machine (e.g. to play a game). Returns the pause info dict or None.
    A pause with an end time that has passed counts as off."""
    try:
        p = json.loads(PAUSE.read_text() or "{}")
    except FileNotFoundError:
        return None
    except (OSError, ValueError):
        p = {}
    if p.get("until") and time.time() > float(p["until"]):
        return None
    return p


def set_paused(on, hours=None):
    if not on:
        PAUSE.unlink(missing_ok=True)
        return None
    p = dict(since=time.time(), until=time.time() + float(hours) * 3600 if hours else None)
    PAUSE.parent.mkdir(parents=True, exist_ok=True)
    tmp = PAUSE.with_suffix(".tmp")
    tmp.write_text(json.dumps(p))
    tmp.replace(PAUSE)
    return p


@contextlib.contextmanager
def gpu_lock(what, log=print):
    if paused():                 # the search in progress finished; the next one waits until "Resume"
        log("GPU paused on this machine (dashboard); waiting for Resume ...")
        while paused():
            time.sleep(15)
        log("GPU resumed; going on")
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
        _release_gpu_memory()
        try:
            f.seek(0)
            f.truncate()
            f.flush()
        except OSError:
            pass
        fcntl.flock(f, fcntl.LOCK_UN)
        f.close()


def _release_gpu_memory():
    """Hand the GPU memory PyTorch keeps cached back to the card before the next job gets the lock. A long batch
    otherwise kept ~6 GB between its searches (while downloading), and the next job ran out of memory."""
    import gc
    import sys
    torch = sys.modules.get("torch")
    if torch is None:
        return
    try:
        if torch.cuda.is_initialized():
            gc.collect()
            torch.cuda.empty_cache()
    except Exception:
        pass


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
