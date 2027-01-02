"""Is an unknown lead also there in the other colour filters of the same night? (user, 2027-01-02)

A flaw in the images of one filter does not come back at the right place in the images of another one, and a moving object
does. So the images in other broad-band filters of the night a lead was found on are a second, separate look at it. The
look itself is hunt/recover.py (other-filter mode: that filter's own images, its own noise control); the results are rows
of recovery_followup.ecsv, as in stage B of the follow-up, which did this only for leads found again on another night.

Who gets a look: unknown leads at asteroid speed that the user did not mark as junk.
  - Images that are already on disk are always used, for every such lead of that search.
  - Missing images are downloaded only for objects that the searches of two or more nights found (links), the strongest
    first, for at most `filter_objects_per_day` (5) objects a day. Other leads on the same detector go along for free.
Where g, r and i all show the lead, a colour picture is made (hunt/colour.py).

What it may say: "seen" (within followup.SAME_NIGHT_ARCSEC of the prediction) adds proof; "not seen" and "can't tell" change
nothing by themselves. Numbers: docs/autopilot.md.

The notify tick (`kick`) queues one `filter-check` job at a time; `run` does pieces until one of them downloaded something
or the time is up. State: /data/followup/filters.json.
"""
import json
import time
from pathlib import Path

import numpy as np

from . import decam as D
from . import followup as F
from . import recover as R
from .provenance import current_rows, generation

COLOURS = {"g": "green", "r": "red", "i": "near-infrared (i)", "z": "near-infrared (z)", "Y": "near-infrared (Y)",
           "VR": "the wide VR filter"}
TABLE = "recovery_colours.ecsv"       # colour pictures: the three filters of one night, the search's own included
RGB = ("g", "r", "i")
MAX_TRIES = 2
IDLE_H = 3                            # nothing to do: look again after this


def _file():
    return F.RUNS.parent / "followup" / "filters.json"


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


# ------------------------------------------------------------------ what is there to do
def objects():
    """[(key, {run: ids})] of unknown objects that the searches of two or more nights found, strongest first (most
    nights, then the weakest sighting: an object is as sure as its weakest night). Identified ones and the ones we
    reported are left out (dashboard.needs_you)."""
    from .dashboard import needs_you
    from .names import member
    from .tablecache import table
    need, out = needs_you(), []
    for o in need["links"] + need["on_hold"]:
        runs, lh = {}, []
        for m in o["members"]:
            runs.setdefault(m["run"], set()).add(int(m["id"]))
            try:
                c = table(F.RUNS / m["run"] / "candidates.ecsv")
                lh.append(float(c["lh"][np.asarray(c["id"]) == int(m["id"])][0]))
            except (OSError, IndexError, KeyError):
                lh.append(0.0)
        out.append((-int(o["nights"]), -min(lh), min(member(m["run"], m["id"]) for m in o["members"]), runs))
    return [(key, runs) for _, _, key, runs in sorted(out, key=lambda x: x[:3])]


def _usable_run(d):
    """run.json of a finished, real, single-night DECam search at asteroid speed, else None."""
    if (d / "ARCHIVED").exists() or not (d / "candidates.ecsv").exists() or not (d / "exposures.json").exists():
        return None
    try:
        i = json.loads((d / "run.json").read_text())
    except (OSError, ValueError):
        return None
    s = i.get("settings") or {}
    if i.get("status") == "incomplete" or i.get("survey") != "decam" or s.get("inject") or s.get("scramble") \
            or not i.get("night") or not i.get("ccdnum"):
        return None
    return i


def _images(info, filt0, ask=False):
    """{filter: exposures} of the other broad-band filters of that night with enough images. None: the list of that
    night's images is not on disk, and `ask` does not allow one small question to the archive."""
    if not ask and not (D.CACHE / "queries" / f"{info['night']}_{info.get('proposal') or 'any'}.json").exists():
        return None
    ex = D.find_exposures(info["night"], info.get("proposal"), info["ra"], info["dec"])
    by = {f: [e for e in ex if e["filter"] == f] for f in F.BROAD if f != filt0}
    return {f: R._spread(e, F.AUTO_EXP) for f, e in by.items() if len(e) >= R.MIN_SELF_TEMPLATE}


def _looked(d, night):
    """{filter: ids} that already have a row of this night for the run's present leads (stage B of the follow-up)."""
    from .tablecache import table
    p = d / F.OUT
    out = {}
    if p.exists():
        t = table(p)
        for r in current_rows(d, t) if "filter" in t.colnames else []:       # very old tables: the search's own filter only
            if str(r["night"]) == night:
                out.setdefault(str(r["filter"]), set()).add(int(r["id"]))
    return out


def pieces(rec, log=print, ask=False):
    """Everything left to look at: [dict(run, filter, night, ccd, ids, files, object)], in the order it should be done.
    files = images still to download; object = the two-night object it is for (None: only single-night leads)."""
    first = {}
    for n, (key, runs) in enumerate(objects()):
        for run, ids in runs.items():
            first.setdefault(run, []).append((n, key, ids))
    out = []
    for d in F.RUNS.glob("decam_*"):
        info = _usable_run(d)
        if info is None:
            continue
        run, mine = d.name, first.get(d.name, [])
        try:
            filt0 = F.disc_filter(run)
            images = _images(info, filt0, ask=ask and bool(mine))
            if not images:
                continue
            leads = {int(r["id"]) for r, k in F._leads(run, include_known=False) if k == "lead"}
            if not leads:
                continue
            gen, looked = generation(d), _looked(d, info["night"])
        except D.ArchiveDown:
            raise
        except Exception as e:                    # a run that is being written right now, or an odd old one
            log(f"{run}: left out of the filter check ({e!r})")
            continue
        for f, ex in images.items():
            old = rec.get("looks", {}).get(f"{run}|{f}") or {}
            old = old if old.get("generation") == gen else {}
            ids = leads - looked.get(f, set()) - set(old.get("ids", []))
            if not ids or old.get("tries", 0) >= MAX_TRIES:
                continue
            files = D.missing_files(ex, int(info["ccdnum"]))
            want = [(n, key) for n, key, linked in mine if linked & ids]
            if files and not want:
                continue                          # nothing is downloaded for leads of a single night
            out.append(dict(run=run, filter=f, night=info["night"], ccd=int(info["ccdnum"]), ids=sorted(ids), files=files,
                            generation=gen, rank=min(want)[0] if want else None, object=min(want)[1] if want else None))
    # on disk first (strongest objects, then single-night leads), then the downloads in the order of the objects
    return sorted(out, key=lambda p: (p["files"] > 0, p["rank"] is None, p["rank"] or 0, p["run"], p["filter"]))


def _allowed(rec, piece, per_day, offline):
    """May this piece start now? Downloads: at most per_day different objects a day."""
    if not piece["files"]:
        return True
    today = (rec.get("objects") or {}).get(time.strftime("%Y-%m-%d", time.gmtime()), [])
    return not offline and (piece["object"] in today or len(today) < per_day)


# ------------------------------------------------------------------ doing it
def _look(run, night, f, ccd, ids, log, gen=None):
    """One filter of one search: download what is missing, then look (GPU lock: one stack in memory at a time)."""
    from .gpulock import gpu_lock
    R.recover(run, fetch_only=True, **F._kw(night, f, ccd, ids, F.AUTO_EXP, log))
    with gpu_lock(f"filter check {run}", log):
        if gen and generation(F.RUNS / run) != gen:       # before any picture of a lead number is replaced
            return None
        t = R.recover(run, **F._kw(night, f, ccd, ids, F.AUTO_EXP, log))
    if t is None or not len(t):
        return None
    t["ccd"], t["kind"] = ccd, "lead"
    return t


def _seen(t, night, f):
    return {int(r["id"]) for r in t if str(r["night"]) == night and str(r["filter"]) == f and r["verdict"] == "recovered"
            and not F.off_the_spot(r, t.colnames)}


def colour_pictures(run, log=print):
    """Colour pictures of the leads that g, r and i all show on the night of the search, each made once per lead and
    version of the search. The search's own filter is measured the same way first (its images are on disk)."""
    from astropy.table import Table, vstack
    from . import colour as K
    from .marks import junk_ids
    d = F.RUNS / run
    info = json.loads((d / "run.json").read_text())
    night, filt0, ccd = info["night"], F.disc_filter(run), int(info["ccdnum"])
    if not (d / F.OUT).exists():
        return []
    t = current_rows(d, Table.read(d / F.OUT))
    others = [f for f in RGB if f != filt0]
    ids = set.intersection(*(_seen(t, night, f) for f in others)) - junk_ids(run, F.RUNS)
    old = current_rows(d, Table.read(d / TABLE)) if (d / TABLE).exists() else None
    have = {int(r["id"]) for r in old if str(r["night"]) == night} if old is not None else set()
    todo = sorted(i for i in ids if i not in have or
                  (len(_all_three(old, night, i)) == 3 and not K.is_current(d, i, _picture(d, i, night))))
    new = [i for i in todo if i not in have]
    if new:
        rows = [t[[int(r["id"]) in new and str(r["night"]) == night and str(r["filter"]) in others for r in t]]]
        if filt0 in RGB:
            own = _look(run, night, filt0, ccd, new, log)
            if own is None:
                return []
            rows.append(own)
        with F.table_lock(d / TABLE):
            F._merge_locked(d / TABLE, vstack(rows, metadata_conflicts="silent", join_type="outer"))
        old = current_rows(d, Table.read(d / TABLE))
    made = []
    for i in todo:
        if len(_all_three(old, night, i)) < 3:
            continue
        try:
            K.colour_image(run, i, night=night, table=TABLE, max_exp=F.AUTO_EXP,      # the images the looks used: nothing extra
                           log=lambda *a: None)
            made.append(i)
        except D.ArchiveDown:
            raise
        except (Exception, SystemExit) as e:
            log(f"colour picture #{i}: {e!r}")
    if made:
        log(f"colour pictures: {', '.join(f'#{i}' for i in made)}")
    return made


def _all_three(t, night, cid):
    return {str(r["filter"]) for r in t if int(r["id"]) == cid and str(r["night"]) == night and r["verdict"] == "recovered"
            and str(r["filter"]) in RGB and not F.off_the_spot(r, t.colnames)}


def _picture(d, cid, night):
    return d / "recovery" / f"colour_{cid:04d}_{night}.png"


def do_piece(rec, p, log=print):
    """Look at one (search, filter) piece and write it down. An archive outage leaves the piece as it was."""
    from .marks import junk_ids
    p = dict(p, ids=[i for i in p["ids"] if i not in junk_ids(p["run"], F.RUNS)])       # marked while this job ran
    if not p["ids"]:
        return True
    log(f"filter check: {len(p['ids'])} lead(s) of {p['run']} in filter {p['filter']}"
        + (f", {p['files']} files to download" if p["files"] else ", images on disk"))
    key = f"{p['run']}|{p['filter']}"
    old = rec.setdefault("looks", {}).get(key) or {}
    if old.get("generation") != p["generation"]:
        old = dict(generation=p["generation"], ids=[], tries=0)
    if p["files"]:
        today = time.strftime("%Y-%m-%d", time.gmtime())
        mine = (rec.get("objects") or {}).get(today, [])
        rec["objects"] = {today: mine + [p["object"]] * (p["object"] not in mine)}
        _save(rec)
    ok = False
    try:
        t = _look(p["run"], p["night"], p["filter"], p["ccd"], p["ids"], log, p["generation"])
        if generation(F.RUNS / p["run"]) != p["generation"]:      # searched again meanwhile: these are other leads now
            log("   the search was repeated meanwhile: result not kept")
            return True
        if t is not None:
            rec["colour"] = sorted(set(rec.get("colour", [])) | {p["run"]})       # still to make, also after a crash
            _save(rec)
            F._merge(p["run"], t)
        old.update(ids=sorted(set(old["ids"]) | set(p["ids"])), tries=0)
        old.pop("error", None)
        ok = True
    except D.ArchiveDown:
        raise
    except (Exception, SystemExit) as e:          # recover says SystemExit for tables it can't use
        log(f"   failed: {e!r}")
        old.update(tries=old["tries"] + 1, error=repr(e)[:200])
    old["at"] = time.time()
    rec["looks"][key] = old
    _save(rec)
    _pictures(rec, log)
    return ok


def _pictures(rec, log):
    """Colour pictures of the searches with new looks, including those a stopped job left behind."""
    for name in list(rec.get("colour", [])):
        try:
            colour_pictures(name, log)
        except D.ArchiveDown:
            raise
        except (Exception, SystemExit) as e:       # a picture is an extra: the looks are saved
            log(f"colour pictures of {name}: {e!r}")
        rec["colour"].remove(name)
        _save(rec)


def run(minutes=20, offline=False, per_day=5, log=print, stop=None):
    """Do pieces until one needed a download, the time is up, or nothing is left. Returns (done, failed)."""
    rec, done, failed = load(), 0, 0
    _pictures(rec, log)
    todo = pieces(rec, log, ask=not offline)
    left = list(todo)
    end = time.time() + 60 * minutes
    for p in todo:
        if not _allowed(rec, p, per_day, offline):
            continue
        ok = do_piece(rec, p, log)
        done, failed = done + 1, failed + (not ok)
        left.remove(p)
        if p["files"] or time.time() > end or (stop and stop()):
            break
    waits = not any(_allowed(rec, p, per_day, offline) for p in left)
    rec.update(at=time.time(), waiting=len(left), downloads=sum(p["files"] > 0 for p in left),
               next=time.time() + IDLE_H * 3600 if waits else 0)
    _save(rec)
    log(f"filter check: {done} piece(s) done, {failed} failed; {len(left)} left, {rec['downloads']} of them need downloads")
    return done, failed


def kick(cfg, state, jobs, submit, log=print, now=None):
    """Queue one `filter-check` job when there is something to do. Never beside a follow-up piece: both wait for the
    archive, and together they would fill both lanes."""
    now = now or time.time()
    if not cfg.get("enabled") or not cfg.get("filter_check", True):
        return "off"
    if any(j.get("cmd") in ("filter-check", "followup-next") and j["status"] in ("queued", "running") for j in jobs):
        return "a follow-up job is already queued or running"
    if now < load().get("next", 0):
        return "nothing due"
    if now - state.get("filter_last_kick", 0) < 60 * cfg.get("followup_gap_min", 10):
        return "waiting for the gap between pieces"
    from datetime import datetime, timezone
    from . import budget
    pause = budget.pause_until(state)
    if pause and datetime.now(timezone.utc) < datetime.fromisoformat(pause):
        return f"paused until {pause}"
    submit("filter-check", [], "look for unknown leads in the other colour filters of the same night")
    state["filter_last_kick"] = now
    log("filter check: queued one")
    return "queued"


# ------------------------------------------------------------------ what the Review page says
def words(run):
    """{id: dict(looks=[dict(filter, colour, verdict, text, png)], picture)} for the leads of a run that were looked for in
    other filters of their own night. verdict: seen / not seen / can't tell. Paths are relative to the run."""
    from .colour import is_current
    from .export import _followups
    d = F.RUNS / run
    if not (d / F.OUT).exists():
        return {}
    night = json.loads((d / "run.json").read_text()).get("night")
    out = {}
    for cid, looks in _followups(d).items():
        mine = [_words(x) for x in looks if x["night"] == night]
        if mine:
            pic = _picture(d, cid, night)
            out[cid] = dict(looks=mine, picture=f"recovery/{pic.name}" if is_current(d, cid, pic) else None)
    return out


def _words(x):
    colour = COLOURS.get(x["filter"], x["filter"])
    v = x["verdict"]
    if v == "recovered":
        verdict, text = "seen", f"also seen in {colour} ({x['snr']:.0f} times the noise)"
    elif v == "not seen" and x["usable"] and x["snr"] < 5:       # 'not seen' with a signal = much fainter than expected
        verdict, text = "not seen", f"not seen in {colour}"
    else:
        why = "too faint for those images" if v == "too shallow" else \
            "moves too slowly for this check" if v.startswith("too slow") else \
            "outside those images" if v == "off CCD" else \
            "something brighter is there" if x["doubt"] == "bright" else \
            "a star or a gap hides the spot" if not x["usable"] else \
            "there is some light, but not enough or not at the right place"
        verdict, text = "can't tell", f"can't tell in {colour}: {why}"
    return dict(filter=x["filter"], colour=colour, verdict=verdict, text=text,
                png=f"recovery/{x['png'].name}" if x["png"] else None)
