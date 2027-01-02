"""Follow-up FIFO (user's idea, 2026-12-14): every candidate gets verified, slowly, one small piece at a time.

Instead of one capped decam-autofollow job per run, the follow-up of a run is split into items in a persistent
first-in-first-out list (/data/followup/queue.json):

  plan   (stage A)  work out which other nights / CCDs to look at -> appends one `group` item per
                    (night, filter, CCD), plus one `slow` item for TNO-speed leads;
  group             download that CCD for <= AUTO_EXP exposures of that night, then recover (GPU lock) and merge
                    into runs/<run>/recovery_followup.ecsv;
  slow              plain recover on the same CCD (TNO-speed leads, +-AUTO_DAYS);
  plan   (stage B)  for leads found again and still unknown: +-WIDE_DAYS, every broad-band filter. Stage B items
                    jump the line (run_next): a possible discovery is finished before other runs' stage A.

When the last item of a stage is done the stage is finished: MPC duplicate check at the other-night positions,
stage B (if any lead was found again and is unknown), colour pictures, then the notifications (followup._notify:
urgent only for a fully checked new two-night object, quiet for routine results/validation).

Nothing is dropped: no per-run cap, the pace is set by the worker instead. The worker (`kick`, called by the
5-minute notify timer) queues ONE `followup-next` job at a time on the dashboard queue, at least `followup_gap_min`
minutes after the previous one, at most `followup_items_per_day` per day, and not while the autopilot is paused
(archive outage). So the archives see one small follow-up download at a time.
"""
import fcntl
import json
import time
from contextlib import contextmanager
from pathlib import Path

from . import followup as F
from .provenance import generation

DIR = Path("/data/followup")
QUEUE = DIR / "queue.json"
MAX_ATTEMPTS = 2


@contextmanager
def _locked():
    DIR.mkdir(parents=True, exist_ok=True)
    with open(DIR / ".lock", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            q = json.loads(QUEUE.read_text()) if QUEUE.exists() else {}
            q.setdefault("items", [])
            q.setdefault("runs", {})
            q.setdefault("seq", 0)
            yield q
            tmp = QUEUE.with_suffix(".tmp")
            tmp.write_text(json.dumps(q, indent=1, default=str))
            tmp.replace(QUEUE)
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _add(q, **item):
    """New piece of the run's CURRENT round (enqueue_run numbers the rounds; legacy runs have none)."""
    r = q["runs"].get(item.get("run")) or {}
    for k in ("round", "generation"):
        if k in r:
            item.setdefault(k, r[k])
    q["seq"] += 1
    item.update(key=f"{q['seq']:06d}", status="queued", added=_now(), attempts=0)
    q["items"].append(item)
    return item


OPEN = ("queued", "running")


def _current(q, i):
    """Does piece i belong to its run's current round? Pieces and runs from before rounds existed (no 'round'
    key on either) count as one round."""
    return i.get("round") == ((q.get("runs") or {}).get(i["run"]) or {}).get("round")


def _open_left(q, run):
    """Pieces of this run's current round that can still run. 'failed' ones are not waited for (they get a
    warning instead); pieces of earlier rounds never count."""
    return any(i["run"] == run and i["status"] in OPEN and _current(q, i) for i in q["items"])


def failed_pieces(q, run):
    """Pieces of the run's current follow-up round that failed for good (not the wrap-up step): a warning."""
    return sum(1 for i in q["items"] if i["run"] == run and i["status"] == "failed" and i["type"] != "finish"
               and _current(q, i))


def _add_finish(q, run):
    """Queue the wrap-up of the run's current stage, unless one is already waiting or failed (never two: a failed
    wrap-up stays failed until Retry)."""
    r = q["runs"].get(run) or {}
    if r.get("state") not in ("A", "B"):
        return None
    if any(i["run"] == run and i["type"] == "finish" and i["status"] in OPEN + ("failed",) and _current(q, i)
           for i in q["items"]):
        return None
    return _add(q, type="finish", run=run, stage=r["state"])


def _mark_run(run, **fields):
    p = F.RUNS / run / "run.json"
    info = json.loads(p.read_text())
    info["followup_auto"] = {**(info.get("followup_auto") or {}), **fields}
    p.write_text(json.dumps(info, indent=1, default=str))


STALE_WHY = "the run's candidate list changed after this follow-up was planned (new search or revet)"


def _retire(q, run, why):
    """Unfinished pieces of the run (any round) become 'stale': kept in the list, never run, never deleted."""
    for i in q["items"]:
        if i["run"] == run and i["status"] in OPEN:
            i.update(status="stale", ended=_now(), note=f"stopped: {why}")


def _stale(q, run, why=STALE_WHY):
    """Stop a run's follow-up whose candidates changed: its unfinished pieces become 'stale' and the run waits
    for a new round (enqueue_run; the autopilot does that by itself after a revet)."""
    _retire(q, run, why)
    q["runs"][run].update(state="stale", stale=dict(time=_now(), why=why))


def _stale_digest(run, log):
    from . import autopilot as A
    A.digest(f"follow-up of {run} stopped: {STALE_WHY}. Nothing was deleted; it starts again by itself after a "
             "revet, or press 'Add to follow-up' on the run page.", "followup", log)


def enqueue_run(run, log=print):
    """Put a run's follow-up at the end of the list (cheap, no network). Marks run.json so it is not added twice.
    A run already in the list is added again only when its follow-up is done or stale, or its candidates changed
    since it was planned (then the old pieces are marked stale first)."""
    gen = generation(F.RUNS / run)
    went_stale = False
    with _locked() as q:
        r = q["runs"].get(run)
        if r and r.get("state") not in ("done", "stale"):
            if not r.get("generation") or r["generation"] == gen:
                return False
            _stale(q, run)
            went_stale = True
        _retire(q, run, "replaced by a new round of this run's follow-up")
        q["runs"][run] = dict(state="A", added=_now(), generation=gen, round=int((r or {}).get("round") or 0) + 1)
        _add(q, type="plan", run=run, stage="A")
    if went_stale:
        _stale_digest(run, log)
    _mark_run(run, mode="fifo", queued=_now())
    log(f"follow-up queue: added {run}")
    return True


def pending(q=None):
    q = q or (json.loads(QUEUE.read_text()) if QUEUE.exists() else {"items": []})
    return [i for i in q["items"] if i["status"] in ("queued", "running")]


def status(log=print):
    q = json.loads(QUEUE.read_text()) if QUEUE.exists() else {"items": [], "runs": {}}
    by = {}
    for i in q["items"]:
        by.setdefault(i["status"], 0)
        by[i["status"]] += 1
    log(f"follow-up queue: {by or 'empty'}")
    for i in pending(q)[:15]:
        what = i["type"] + (f" {i['night']} {i['filter']} CCD {i['ccd']} ids {i['ids']}" if i["type"] == "group" else
                            f" stage {i.get('stage')}" + (f" ids {i['ids']}" if i.get("ids") else ""))
        log(f"  {i['key']} {i['status']:8s} {i['run']}: {what}")
    for run, r in q["runs"].items():
        if r.get("state") != "done":
            log(f"  run {run}: stage {r.get('state')}")
    return q


# ------------------------------------------------------------------ the worker job (one item)
def run_next(log=print):
    """Do the oldest queued item. Returns the item or None. ArchiveDown propagates (item back to queued)."""
    with _locked() as q:
        # stage B (a lead was found again on another night: a possible discovery) goes before everything else,
        # so a started object is finished first instead of waiting behind every other run's stage A
        queued = [i for i in q["items"] if i["status"] == "queued"]
        # a wrap-up waits while its run still has pieces to do (e.g. a failed piece was retried, or planned more)
        busy = {i["run"] for i in q["items"] if i["status"] in OPEN and i["type"] != "finish" and _current(q, i)}
        queued = [i for i in queued if i["type"] != "finish" or i["run"] not in busy]
        item = next((i for i in queued if i.get("stage") == "B"), queued[0] if queued else None)
        if item is None:
            log("follow-up queue: nothing to do")
            return None
        item.update(status="running", started=_now(), attempts=item["attempts"] + 1)
    return _execute(item, log)


def _execute(item, log):
    log(f"follow-up item {item['key']}: {item['type']} {item['run']}")
    finishing = item["type"] == "finish"
    try:
        with _locked() as q:
            run = q["runs"].get(item["run"], {})
        want = item.get("generation") or run.get("generation")
        if want and want != generation(F.RUNS / item["run"]):
            # not a failure (no FAILED push, nothing retried in a loop): stop this run's follow-up, keep the pieces
            with _locked() as q:
                mine = next(i for i in q["items"] if i["key"] == item["key"])
                whole = _current(q, mine) and (q["runs"].get(item["run"]) or {}).get("state") not in ("done", "stale")
                if whole:
                    _stale(q, item["run"])
                elif mine["status"] in OPEN:    # a piece of an older round: only itself, never the new round
                    mine.update(status="stale", ended=_now(), note=f"stopped: {STALE_WHY}")
            if whole:
                _stale_digest(item["run"], log)
            log(f"   {STALE_WHY}: follow-up of {item['run']} stopped (pieces kept as 'stale')")
            item.update(status="stale")
            return item
        if finishing:
            # A crash after the transition must not enqueue stage B a second time.
            if run.get("state") == item["stage"]:
                _finish_stage(item["run"], item["stage"], log, rnd=item.get("round"), own=False)
            new_items = []
        else:
            new_items = _do(item, log)
    except F.D.ArchiveDown:
        with _locked() as q:
            for i in q["items"]:
                if i["key"] == item["key"] and i["status"] == "running":     # not if made stale meanwhile
                    i.update(status="queued", attempts=i["attempts"] - 1)
        raise
    except Exception as e:
        with _locked() as q:
            for i in q["items"]:
                if i["key"] == item["key"] and i["status"] == "running":     # not if made stale meanwhile
                    i.update(status="queued" if i["attempts"] < MAX_ATTEMPTS else "failed", error=repr(e)[:300])
                    if i["status"] == "failed" and not finishing and _current(q, i) \
                            and not _open_left(q, item["run"]):
                        _add_finish(q, item["run"])     # the last piece failed for good: the stage still ends
        raise
    with _locked() as q:
        mine = next(i for i in q["items"] if i["key"] == item["key"])
        live = mine["status"] == "running" and _current(q, mine)
        if mine["status"] == "running":
            mine.update(status="done", ended=_now(), **({"note": item["note"]} if item.get("note") else {}))
        if not live:        # its round was replaced (or stopped) while it ran: plan nothing more from it
            mine["note"] = (mine.get("note", "") + "; " if mine.get("note") else "") + \
                "finished after its round was replaced; nothing planned from it"
            new_items = []
        for n in new_items:
            _add(q, **n)
        finish = None
        if live and not finishing and not _open_left(q, item["run"]):
            # Commit the retryable finaliser and completion of the last piece atomically.
            finish = _add_finish(q, item["run"])
            if finish:
                finish.update(status="running", started=_now(), attempts=1)
    if finish:
        _execute(finish, log)
    if finishing or finish:
        item["finished_stage"] = True
    return item


def run_chain(minutes=20, log=print, usage=None, stop=None):
    """Do queued items back to back while they need nothing from the archive (user, 2026-12-15: a cached piece
    takes ~10 s and then the queue sat idle for the 10-minute gap). Stops after a piece that downloaded something
    (the next one waits for the gap, as before), after a piece that finished a stage (that one asks MPC/JPL),
    when `stop()` says so (pause), when the queue is empty, or after `minutes`. Returns the items done."""
    if usage is None:
        from .decam import usage
    done, t_end = [], time.time() + 60 * minutes
    while True:
        before = usage()["requests"]
        item = run_next(log=log)
        if item is None:
            break
        done.append(item)
        if usage()["requests"] > before:
            log("   this piece used the archive: the next one waits for the gap")
            break
        if item.get("finished_stage"):
            log("   a follow-up stage finished: the next piece waits for the gap")
            break
        if time.time() > t_end:
            log(f"   {minutes} min of cached pieces done: the rest waits for the next job")
            break
        if stop and stop():
            log("   paused: stopping here")
            break
        log("   images were already on disk: going straight on with the next piece")
    return done


def _do(item, log):
    run = item["run"]
    if item["type"] == "plan":
        out, far = [], []
        if item["stage"] == "A":
            slow = [int(r["id"]) for r, k in F._leads(run, include_known=False, fast=False, auto=True) if k == "lead"]
            if slow:
                out.append(dict(type="slow", run=run, stage="A", ids=slow))
            groups = F.plan(run, days=F.AUTO_DAYS, auto=True, log=log, skipped=far)
        else:
            groups = F.plan(run, days=F.WIDE_DAYS, filters="all", ids=item["ids"], include_known=False,
                            auto=True, log=log, skipped=far)
        if far:     # recorded with the run: those nights count only through their own searches
            old = (json.loads((F.RUNS / run / "run.json").read_text()).get("followup_auto") or {})
            _mark_run(run, too_far_nights=sorted(set(old.get("too_far_nights") or []) | set(far)))
        for n, f, c, ids_, kinds in groups:
            out.append(dict(type="group", run=run, stage=item["stage"], night=n, filter=f, ccd=int(c),
                            ids=[int(i) for i in ids_], kinds=list(kinds)))
        log(f"   planned {len(out)} item(s)")
        return out
    if item["type"] in ("slow", "group"):         # leads marked junk after the item was planned: left out
        from .marks import junk_ids
        junk = junk_ids(run, F.RUNS)
        if junk and junk & set(int(i) for i in item["ids"]):
            kinds = item.get("kinds") or ["lead"] * len(item["ids"])
            keep = [(int(i), k) for i, k in zip(item["ids"], kinds) if not (k == "lead" and int(i) in junk)]
            if not any(k == "lead" for _, k in keep):
                log(f"   every lead of this piece was marked junk by hand: skipped (nothing deleted)")
                return []
            gone = sorted(junk & {int(i) for i in item["ids"]})
            item = dict(item, ids=[i for i, _ in keep], kinds=[k for _, k in keep] if item.get("kinds") else None)
            log(f"   leaving out lead(s) marked junk by hand: {gone}")
    if item["type"] == "slow":
        from . import recover as R
        from .gpulock import gpu_lock
        info = json.loads((F.RUNS / run / "run.json").read_text())
        kw = dict(ids=item["ids"], nights=R._nights_around(info["night"], F.AUTO_DAYS), log=log, max_exp=F.AUTO_EXP)
        R.recover(run, fetch_only=True, **kw)
        with gpu_lock(f"recover {run}", log):
            t = R.recover(run, **kw)
        F.merge_slow(run, t, info["ccdnum"])
        return []
    if item["type"] == "group":
        info = json.loads((F.RUNS / run / "run.json").read_text())
        if F.too_far(F.night_gap(item["night"], info.get("night"))):   # planned before the limit existed
            log(f"   {item['night']}: {F.FAR_WHY} (more than {F.max_gap_mba():g} days from the discovery night): "
                "skipped, nothing downloaded (the item stays in the list as done)")
            item["note"] = f"skipped: {F.FAR_WHY}"
            return []
        F.do_group(run, item["night"], item["filter"], item["ccd"], item["ids"], item["kinds"], F.AUTO_EXP, log)
        return []
    raise ValueError(f"unknown item type {item['type']}")


class RoundReplaced(Exception):
    """The run's follow-up got a new round while this wrap-up ran: it must not write into the new round."""


def _same_round(q, run, rnd):
    return ((q.get("runs") or {}).get(run) or {}).get("round") == rnd


TABLE_TRIES = 3      # the follow-up table changed during the MPC lookup this often: give up, the piece is retried


def _checked_table(run, p, rnd, log):
    """The wrap-up's MPC check of the follow-up table, published only if nothing changed meanwhile.
    The lookup (network) runs with no lock held. Then, holding the table lock and the queue lock (local disk only),
    the round, the run's candidate generation and the table's content are checked and the result saved in one step:
    a re-search, a new round or a piece that merged rows meanwhile is never overwritten by this older result. A
    changed table is checked again (same round); a new round or a changed candidate list ends this wrap-up
    (RoundReplaced). save_followup keeps the replaced table under history/ as before."""
    from astropy.table import Table
    for _ in range(TABLE_TRIES):
        version = F.table_version(p)
        if version is None:
            return None
        gen = generation(F.RUNS / run)
        t = F.mpc_other_night(run, Table.read(p), log)
        with F.table_lock(p), _locked() as q:
            if not _same_round(q, run, rnd) or generation(F.RUNS / run) != gen:
                raise RoundReplaced()
            want = (q["runs"].get(run) or {}).get("generation")
            if want and want != gen:
                raise RoundReplaced()
            if F.table_version(p) == version:
                F.save_followup(p, t)
                return t
        log(f"   the follow-up table of {run} changed during the MPC check: checking it again")
    raise RuntimeError(f"follow-up table kept changing during the MPC check ({TABLE_TRIES} tries); retried later")


def _finish_stage(run, stage, log, rnd=None, own=True):
    """All items of the current stage are done: MPC check, maybe stage B, else wrap up + notify.
    rnd = the round of the wrap-up piece (default: the run's round now). Every write to the run's state, run.json
    followup_auto, new pieces and the notification first re-checks, under the queue lock, that the round is still
    the run's current one: a wrap-up takes minutes (MPC queries, pictures) and a new round may start meanwhile."""
    from astropy.table import Table
    if own:
        with _locked() as q:
            rnd = ((q.get("runs") or {}).get(run) or {}).get("round")

    def still(q):
        if not _same_round(q, run, rnd):
            log(f"   follow-up of {run} got a new round meanwhile: this wrap-up of round {rnd} writes nothing more")
            raise RoundReplaced()
    p = F.RUNS / run / F.OUT
    try:
        t = _checked_table(run, p, rnd, log)
    except RoundReplaced:
        log(f"   follow-up of {run} got a new round meanwhile: this wrap-up of round {rnd} writes nothing")
        return
    night0 = json.loads((F.RUNS / run / "run.json").read_text())["night"]
    new = F.new_two_night(t, F.lead_rates(run), night0, F.disc_filter(run)) if t is not None else {}
    try:
        if stage == "A" and new:
            ids = sorted(new)
            with _locked() as q:
                still(q)
                _mark_run(run, stage_a=dict(found_again_unknown=ids))
                q["runs"][run]["state"] = "B"
                _add(q, type="plan", run=run, stage="B", ids=ids)
            log(f"stage A of {run} done; stage B queued for {ids}")
            return
        with _locked() as q:
            failed = failed_pieces(q, run)
        rec = dict(time=_now(), mode="fifo", new_two_night={str(k): sorted(set(v)) for k, v in new.items()},
                   failed_pieces=failed)
        if stage == "B" and t is not None:
            rec["colour_images"] = F._colour_images(run, t, sorted(new), log)
        rec.update(F.summary(run, t, new))
        memory = rec.pop("_memory", [])         # positions: never in run.json
        with _locked() as q:
            still(q)
            _mark_run(run, **rec)
        with _locked() as q:
            still(q)
        sent = F._notify(run, rec, log)
        # only what really went out is remembered; the rest is pushed by a later wrap-up
        F.remember_entries([e for e in memory if e["label"] in (sent or ())])
        with _locked() as q:
            still(q)
            q["runs"][run]["state"] = "done"
    except RoundReplaced:
        return
    log(f"follow-up of {run} finished: new {rec['new_checked']}, unchecked {rec['new_unchecked']}, "
        f"identified again {rec['identified_again']}")


# ------------------------------------------------------------------ the pacing (called every few minutes)
def kick(cfg, state, jobs, submit, log=print, force=False):
    """Queue one `followup-next` job if none is queued/running, the gap since the last one has passed and today's
    budget is not used up. Items left 'running' by a crashed job go back to the queue (or fail after MAX_ATTEMPTS).
    force (dashboard button "do next piece now"): skip the gap and the autopilot's on/off switch; still one piece
    at a time, not while paused, within the daily budget. Returns a short reason (shown on the dashboard)."""
    if not QUEUE.exists():
        return "the follow-up queue is empty"
    if not cfg.get("enabled") and not force:
        return "autopilot is off"
    active = [j for j in jobs if j.get("cmd") in ("followup-next", "filter-check") and j["status"] in ("queued", "running")]
    if active:
        return "a follow-up piece is already queued or running"
    with _locked() as q:
        for i in q["items"]:
            if i["status"] == "running":       # its job is gone
                i["status"] = "queued" if i["attempts"] < MAX_ATTEMPTS else "failed"
                if i["status"] == "failed":
                    i.setdefault("error", "its job ended without finishing it (twice)")
                    if i["type"] != "finish" and _current(q, i) and not _open_left(q, i["run"]):
                        _add_finish(q, i["run"])
        todo = [i for i in q["items"] if i["status"] == "queued"]
    if not todo:
        return "nothing waiting"
    now = time.time()
    from . import budget
    pause = budget.pause_until(state)
    if pause:
        from datetime import datetime, timezone
        if datetime.now(timezone.utc) < datetime.fromisoformat(pause):
            return f"paused until {pause}"
    if not force and now - state.get("followup_last_kick", 0) < 60 * cfg.get("followup_gap_min", 10):
        return "waiting for the gap between pieces"
    today = time.strftime("%Y-%m-%d", time.gmtime())
    used = state.setdefault("followup_items", {}).get(today, 0)
    if used >= cfg.get("followup_items_per_day", 48):
        return "today's budget of pieces is used"
    submit("followup-next", [], f"follow-up item ({len(todo)} waiting)" + (" (started by hand)" if force else ""))
    state["followup_last_kick"] = now
    state["followup_items"][today] = used + 1
    state["followup_items"] = dict(sorted(state["followup_items"].items())[-30:])
    log(f"follow-up queue: queued one item ({len(todo)} waiting)")
    return "queued one piece"


def retry(key, log=print):
    """Put a failed item back in the queue (dashboard button) with a fresh attempt count."""
    with _locked() as q:
        item = next((i for i in q["items"] if i["key"] == key), None)
        if item is None:
            raise KeyError(f"no follow-up item {key}")
        if item["status"] != "failed":
            raise ValueError(f"item {key} is {item['status']}, not failed")
        r = q["runs"].get(item["run"], {})
        if not _current(q, item):
            raise ValueError(f"item {key} belongs to an earlier round of this run's follow-up; the newer round "
                             "replaces it, so it is not retried.")
        want = item.get("generation") or r.get("generation")
        if r.get("state") == "stale" or (want and want != generation(F.RUNS / item["run"])):
            raise ValueError(f"item {key} can't be retried: {STALE_WHY}. Add the run to the follow-up again "
                             "(run page) to start a new round.")
        item.update(status="queued", attempts=0, last_error=item.pop("error", None), retried=_now())
        if r.get("state") == "done":     # its run was wrapped up without it: finish that stage again afterwards
            had_b = any(i["run"] == item["run"] and i.get("stage") == "B" and _current(q, i) for i in q["items"])
            r["state"] = "B" if had_b else item.get("stage", "A")      # never plan stage B twice
    log(f"follow-up item {key}: back in the queue")
    return item
