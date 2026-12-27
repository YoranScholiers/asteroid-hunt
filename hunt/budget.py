"""The shared NOIRLab download budget (2026-12-23): who may download now, with how many connections.

NOIRLab allows 8 connections at once over ALL our computers. The rules that keep us below that:
  * on one computer, one job downloads at a time (the 'noirlab' lock, hunt/locks.py);
  * over all computers, the work server hands out ONE download permit at a time (hunt/ledger.py). A job that holds it
    may use `noirlab_connections` (autopilot/config.json; default 2, at most MAX_WITH_PERMIT);
  * a computer that can't ask (no work server set up, or it doesn't answer) uses at most ALONE connections.
  So the worst case is MAX_WITH_PERMIT + ALONE = 7, also when the PC can't reach the work server while the laptop can.
  MAX_WITH_PERMIT is not higher because a job must stop after at most 5 errors in a row (decam.FAIL_STOP): with more
  connections, one hiccup could already give more errors than that.

Where a job's permit comes from:
  * a job started by this computer's worker agent (env HUNT_WORKER_JOB): the agent holds a permit for it;
  * any other job: while such a worker job is queued or running here, it downloads on the agent's permit (the lock keeps
    the two apart), with at most ALONE connections because the agent may give the permit back at any moment; else it asks the work server itself, with the token
    in autopilot/config.json `workserver` (`admin_token` or `token`), and waits while another computer downloads.
The permit belongs to the computer, not to the process: it is kept in a file, guarded by the 'noirlab' lock, so the next
job here takes over what a stopped job left. It goes back IDLE_S after the last download, or when the process ends.
Order: take the 'noirlab' lock first, then wait for the permit.

Outage: when decam.py gives up on the archive, nothing on this computer contacts it for OUTAGE_S (file next to the locks),
and the work server is told, which then hands out no permits and no download work to any computer. The dashboard's Resume
button ends it early. Jobs of the worker agent only listen to the server for this.
"""
import atexit
import contextlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from . import locks
from .ledger import OUTAGE_S, PERMIT_S

ARCHIVE = "noirlab"
CONFIG = Path("/data/autopilot/config.json")
ALONE = 2
MAX_WITH_PERMIT = 5
CONFIRM_S = 300            # confirm the permit with the server when the last confirmation is older than this
KEEP_S = PERMIT_S - 1000   # server silent for this long: no longer count on the permit (one request takes <= 900 s)
RECHECK_S = 60             # how long "the worker agent holds a permit" / "no server" is believed
IDLE_S = 120

_mu = threading.Lock()
_st = dict(mode=None, until=0.0, last_use=0.0, timer=None)


class ArchiveDown(RuntimeError):
    pass


def _config():
    try:
        return json.loads(CONFIG.read_text())
    except (OSError, ValueError):
        return {}


def wanted():
    """Connections a job with a permit may use (the setting, within its limits)."""
    try:
        return max(1, min(MAX_WITH_PERMIT, int(_config().get("noirlab_connections", ALONE))))
    except (TypeError, ValueError):
        return ALONE


def limit():
    """Connections allowed right now (after ensure())."""
    return wanted() if _st["mode"] in ("permit", "covered") else min(ALONE, wanted())


def worker_job():
    return bool(os.environ.get("HUNT_WORKER_JOB"))


# ---------------------------------------------------------------- the work server
def _hub():
    w = _config().get("workserver") or {}
    tok = w.get("admin_token") or w.get("token")
    return (w["url"].rstrip("/"), tok) if w.get("url") and tok else None


def _post(path, body):
    url, tok = _hub()
    req = urllib.request.Request(f"{url}/api/{path}", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "X-Token": tok})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read() or b"{}")


def _worker_active():
    """A download job of this computer's worker agent is queued or running: the agent holds a permit."""
    from .autopilot import _api
    from .worker import LABEL_TAG, needs_archive
    try:
        return any(j.get("status") in ("queued", "running") and (j.get("label") or "").startswith(LABEL_TAG)
                   and needs_archive(dict(kind=j.get("cmd"), args=j.get("args") or [])) == ARCHIVE
                   for j in _api("/jobs"))
    except Exception:          # no dashboard here: then no worker job either
        return False


# ---------------------------------------------------------------- the permit
def _file(what):
    return locks.DIR / f"{ARCHIVE}.{what}.json"


def _read(what):
    try:
        return json.loads(_file(what).read_text())
    except (OSError, ValueError):
        return None


def _write(what, obj):
    p = _file(what)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    tmp.replace(p)


def _held():
    """Do we still hold the permit in the file? True / False (no permit, or lost)."""
    p = _read("permit")
    if not p:
        return False
    t = time.time()
    if t - p["confirmed"] < CONFIRM_S:
        return True
    try:
        ok = p["id"] in _post("heartbeat", dict(permits=[p["id"]]))["permits"]
    except (OSError, ValueError, KeyError):
        return t - p["confirmed"] < KEEP_S
    if ok:
        _write("permit", dict(id=p["id"], confirmed=t))
    else:
        _file("permit").unlink(missing_ok=True)
    return ok


def _set(mode, secs):
    _st.update(mode=mode, until=time.time() + secs)


def ensure(log=print):
    """Call before every request, holding the 'noirlab' lock: returns once this computer may download. Raises
    ArchiveDown during an outage pause."""
    with _mu:
        said = False
        while True:
            if worker_job():
                _st["mode"] = "covered"
                return
            check_outage()
            if _st["mode"] in ("shared", "alone") and time.time() < _st["until"]:
                return
            if _hub() is None:
                return _set("alone", RECHECK_S)
            if _held():
                _st["mode"] = "permit"
                return
            if _worker_active():
                return _set("shared", RECHECK_S)
            t = time.time()
            try:
                r = _post("permit", dict(archive=ARCHIVE))
            except (OSError, ValueError) as e:
                log(f"   work server not reachable ({e.__class__.__name__}): at most {ALONE} connections")
                return _set("alone", RECHECK_S)
            if r.get("permit"):
                _write("permit", dict(id=r["permit"], confirmed=t))
                _st["mode"] = "permit"
                return
            if r.get("outage_until"):
                _write("outage", dict(until=float(r["outage_until"]), why="reported by another computer"))
                continue
            if not said:
                log("   another computer is downloading from NOIRLab: waiting for our turn ...")
                said = True
            time.sleep(max(5, min(60, int(r.get("wait") or 60))))


def _give_back():
    """Return the permit, unless a download is going on here (then that job uses it)."""
    def release():
        p = _read("permit")
        if p:
            _file("permit").unlink(missing_ok=True)
            with contextlib.suppress(OSError, ValueError, TypeError):
                _post("release", dict(permit=p["id"]))         # not reached: it runs out by itself
    locks.if_free(ARCHIVE, release)


def _idle():
    if time.time() - _st["last_use"] >= IDLE_S - 1:
        _give_back()


@contextlib.contextmanager
def session(what, log=None):
    """The 'noirlab' lock, plus giving back the permit once nothing was downloaded for IDLE_S."""
    with locks.named(ARCHIVE, what, log):
        try:
            yield
        finally:
            _st["last_use"] = time.time()
    if _st["mode"] == "permit":
        if _st["timer"] is None:
            atexit.register(_give_back)
        else:
            _st["timer"].cancel()
        _st["timer"] = threading.Timer(IDLE_S, _idle)
        _st["timer"].daemon = True
        _st["timer"].start()


# ---------------------------------------------------------------- outage
def outage_until():
    """Unix time until which the archive is left alone, or None."""
    o = _read("outage")
    return o["until"] if o and o.get("until", 0) > time.time() else None


def check_outage():
    t = outage_until()
    if t:
        raise ArchiveDown("paused after an outage until " + time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(t)))


def report_outage(why):
    """decam.py gave up on the archive: leave it alone for OUTAGE_S, on every computer."""
    if outage_until():
        return
    try:
        _write("outage", dict(until=time.time() + OUTAGE_S, why=str(why)[:300]))
        if not worker_job() and _hub():       # a worker job ends with exit code 3, which tells the server
            _post("outage", dict(archive=ARCHIVE))
    except (OSError, ValueError) as e:
        print(f"   could not pass on the archive outage ({e.__class__.__name__})", flush=True)


def clear_outage():
    """The dashboard's Resume button. Returns False if the work server could not be told."""
    _file("outage").unlink(missing_ok=True)
    if _hub() is None:
        return True
    try:
        _post("outage", dict(archive=ARCHIVE, clear=True))
        return True
    except (OSError, ValueError):
        return False


def pause_until(state):
    """The later of the autopilot's own pause (state.json) and an archive outage: ISO time, or None."""
    o = outage_until()
    ends = [state["pause_until"]] if state.get("pause_until") else []
    if o:
        ends.append(datetime.fromtimestamp(o, timezone.utc).isoformat())
    return max(ends, key=datetime.fromisoformat, default=None)
