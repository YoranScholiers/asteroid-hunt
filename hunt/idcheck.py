"""Keeps asking until every lead has been compared with the known asteroids (user, 2026-12-28).

A search checks its 200 strongest candidates at JPL (catalogue) and the MPC (published observations). Leads beyond
those, and leads of a search where one of the two services did not answer, used to stay unchecked: a failed check was
repeated once. This is the slow worker behind it: notify_tick -> `kick` queues one small `mpc-check --next` job at a
time, `run_next` takes the most promising leads that still lack an answer (`mpc.unanswered`), and a run whose services
did not answer comes back later, with growing pauses, for as long as it takes.

A lead that has its answer is never asked about again. Politeness: one run per job, at most MAX_POSITIONS positions
(20 MPC requests), `idcheck_gap_min` between jobs, `idcheck_per_day` jobs a day, and a longer pause for everything
when two different runs in a row got no answer. Only looks things up; nothing is ever submitted.
"""
import json
import time
from pathlib import Path

from astropy.table import Table
from astropy.time import Time

from . import mpc
from .marks import junk_ids
from .names import parse_member

DATA = Path("/data")
RETRY_H = (6, 12, 24, 48, 72)     # pause after the 1st, 2nd, ... try without an answer; the last one repeats
SETTLE_H = 6                      # leave a run alone this long after its search (its own check may still be running)
DOWN_H = 6                        # two different runs in a row without an answer: the service is down, ask nobody
IDLE_H = 6                        # nothing to do: look again after this
MAX_POSITIONS = 2000              # MPC positions per job (mpc.CND_CHUNK = 100 per request)


def _file():
    return DATA / "autopilot" / "idcheck.json"


def load():
    try:
        return json.loads(_file().read_text())
    except (OSError, ValueError):
        return {}


def _save(rec):
    f = _file()
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec, indent=1))
    tmp.replace(f)


def _linked():
    """{run: ids} of candidates that belong to an object seen on several nights."""
    out = {}
    f = DATA / "links" / "links.ecsv"
    if f.exists():
        for r in Table.read(f):
            out.setdefault(str(r["run"]), set()).add(int(r["id"]))
    return out


def open_leads(rd):
    """Leads of a run without a complete answer, strongest first; [] for test and archived searches."""
    if (rd / "ARCHIVED").exists():
        return []
    try:
        info = json.loads((rd / "run.json").read_text())
        st = info.get("settings") or {}
        if st.get("inject") or st.get("scramble") or info.get("status") == "incomplete":
            return []
        cands = Table.read(rd / "candidates.ecsv")
        if not len(cands):
            return []
        f = rd / "mpc_check.ecsv"
        return mpc.unanswered(cands, Table.read(f) if f.exists() else None)
    except (OSError, ValueError, KeyError):        # a search that is being written right now
        return []


def waiting():
    """[(run folder, ids)] of every run with open leads: leads of objects seen on several nights first (runs and
    ids), then the newest runs (run_next lets old and newer nights take turns);
    leads the user marked as junk come last within their run."""
    linked, out = _linked(), []
    for pattern in ("decam_*", "cfht_*"):
        for rd in (DATA / "runs").glob(pattern):
            ids = open_leads(rd)
            if ids:
                mine, junk = linked.get(rd.name, set()), junk_ids(rd.name, DATA / "runs")
                ids.sort(key=lambda i: (i in junk, i not in mine))          # stable: strongest first within a group
                first = any(i in mine and i not in junk for i in ids)
                out.append((not first, -(rd / "run.json").stat().st_mtime, rd.name, rd, ids))
    return [(rd, ids) for *_, rd, ids in sorted(out, key=lambda x: x[:3])]


def _old(rd):
    """Images so old that JPL often needs too long (mpc.OLD_DAYS)."""
    try:
        night = json.loads((rd / "run.json").read_text()).get("night")
        return bool(time.time() / 86400 + 40587 - Time(night).mjd > mpc.OLD_DAYS)
    except (OSError, ValueError, TypeError):
        return False


def _batch(rd, ids):
    """The first leads whose positions fit in one job (always at least one). A lead without its track file can't be
    asked about: it is returned separately, so that it never blocks the others."""
    take, broken, n = [], [], 0
    f = rd / "mpc_check.ecsv"
    marked = f.exists() and bool(Table.read(f).meta.get("wrong_times"))
    for i in ids:
        try:
            places, right = mpc.image_positions(rd, Table.read(rd / "cands" / f"{i:04d}_astrometry.csv"))
            n_pos = len(places) if right or not marked else 0          # an answer to a wrong question would never count
        except (OSError, ValueError):
            n_pos = 0
        if not n_pos:
            broken.append(i)
            continue
        if take and n + n_pos > MAX_POSITIONS:
            break
        take.append(i)
        n += n_pos
    return take, broken


def run_next(log=print, now=None):
    """Check one batch of leads. Returns what happened: 'nothing', 'later', 'answered' or 'no answer'."""
    now = now or time.time()
    rec = load()
    runs = rec.setdefault("runs", {})
    todo = waiting()
    names = {rd.name for rd, _ in todo}
    for gone in set(runs) - names:                 # finished, archived or removed
        del runs[gone]
    rec.update(at=now, leads=sum(len(ids) for _, ids in todo), searches=len(todo))
    if len({_old(rd) for rd, _ in todo}) == 2:     # old nights (JPL is slow) and newer ones take turns
        todo.sort(key=lambda x: _old(x[0]) == rec.get("last_old", False))
    ready, wake = None, []
    for rd, ids in todo:
        mine = runs.get(rd.name)
        due = mine["next"] if mine else (rd / "run.json").stat().st_mtime + SETTLE_H * 3600
        if due > now:
            wake.append(due)
            continue
        batch, broken = _batch(rd, ids)
        if broken:
            log(f"{rd.name}: no track file for lead(s) {broken}: they can't be checked")
        if batch:
            ready = rd, ids, batch
            break
    if not ready:
        rec["next"] = min([now + IDLE_H * 3600] + wake)
        _save(rec)
        log(f"identity checks: {rec['leads']} lead(s) of {rec['searches']} search(es) still open, none due now"
            if todo else "identity checks: every lead has its answer")
        return "later" if todo else "nothing"
    rd, ids, batch = ready
    rec["last_old"] = _old(rd)
    mine = runs.setdefault(rd.name, dict(tries=0))
    log(f"identity checks: {rec['leads']} lead(s) of {rec['searches']} search(es) still open; now {len(batch)} of the "
        f"{len(ids)} in {rd.name}")
    answers = {}
    try:
        done = mpc.check_run(rd, log=log, ids=batch, outcome=answers) is not None
    except Exception as e:                         # one bad run must not hold up the others
        log(f"identity check of {rd.name} failed: {e!r}")
        mine["error"], done = repr(e)[:200], False
    if done:
        runs[rd.name] = dict(tries=0, next=now)
        rec.update(silent=[], leads=rec["leads"] - len(batch), next=now)
        cands = Table.read(rd / "candidates.ecsv")
        named = [i for i in batch if str(cands["status"][list(cands["id"]).index(i)]) in ("KNOWN", "REPORTED")]
        rec["answered"] = rec.get("answered", 0) + len(batch)
        rec["named"] = rec.get("named", 0) + len(named)
        _save(rec)
        log(f"identity checks: {len(batch)} lead(s) answered, {len(named)} of them already known; {rec['leads']} still open")
        return "answered"
    mine["tries"] += 1
    mine["next"] = now + RETRY_H[min(mine["tries"], len(RETRY_H)) - 1] * 3600
    who = [n for n, k in (("JPL", "jpl_ok"), ("MPC", "cnd_ok")) if answers.get(k) is False]
    if who:                                        # a service was silent (not: this run has a problem of its own)
        mine["error"] = " and ".join(who) + " did not answer"
    if who and not (who == ["JPL"] and _old(rd)):  # JPL timing out on old images says nothing about other nights
        rec["silent"] = sorted(set(rec.get("silent", [])) | {rd.name})
        if len(rec["silent"]) >= 2:
            rec.update(silent=[], next=now + DOWN_H * 3600)
    _save(rec)
    log(f"identity checks: no answer ({mine.get('error', 'the run changed meanwhile')}); try {mine['tries']}, again in "
        f"{(mine['next'] - now) / 3600:.0f} h")
    return "no answer"


def kick(cfg, state, jobs, submit, log=print, now=None):
    """Queue one `mpc-check --next` when it is time. Cheap: the job itself looks for work."""
    now = now or time.time()
    if not cfg.get("enabled") or not cfg.get("idcheck", True):
        return "off"
    if any(j.get("cmd") == "mpc-check" and j["status"] in ("queued", "running") for j in jobs):
        return "a check is already queued or running"
    if now < load().get("next", 0):
        return "nothing due"
    if now - state.get("idcheck_last_kick", 0) < 60 * cfg.get("idcheck_gap_min", 30):
        return "waiting for the gap between checks"
    today = time.strftime("%Y-%m-%d", time.gmtime(now))
    used = state.setdefault("idcheck_jobs", {}).get(today, 0)
    if used >= cfg.get("idcheck_per_day", 40):
        return "today's checks are used"
    submit("mpc-check", ["--next"], "compare leads with known objects (keeps trying)")
    state["idcheck_last_kick"] = now
    state["idcheck_jobs"] = {today: used + 1}
    log("identity checks: queued one")
    return "queued"


def shown():
    """For the dashboard's Automation page."""
    rec = load()
    if "at" not in rec:
        return None
    late = [dict(run=r, tries=v["tries"], next=v["next"], error=v.get("error", ""))
            for r, v in rec["runs"].items() if v["tries"]]
    return dict(at=rec["at"], leads=rec["leads"], searches=rec["searches"], answered=rec.get("answered", 0),
                named=rec.get("named", 0), next=rec.get("next"), late=sorted(late, key=lambda x: x["run"]))
