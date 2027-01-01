"""Search the old nights again with today's search (user, 2026-12-30), on images we already have.

Since 2026-12-30 a search no longer hides bright, slow objects (--keep-movers) and also finds objects that come onto the
detector after the first image (--mid-start). Every older single-night DECam search is repeated once with both. The old
search stays as it is, with its lead numbers, marks and follow-up; the new one is written next to it as <run>_again,
ARCHIVED, and only the leads the old search did NOT have are listed: /data/reruns/new_leads.ecsv.

Started by the notify tick (hunt/idle.py `kick`), only when there are no new nights to search (`no_new_nights`: the day's
limit is used, the archive is paused or the plan is empty) and nothing else wants the GPU. A job does at most BATCH
searches and stops earlier when another job starts waiting. No images are downloaded (--offline, and a fixed image list).
New leads are compared with JPL and the MPC (MAX_CHECK strongest per search); nothing is ever submitted.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

DATA = Path("/data")
RUNS = DATA / "runs"
OUT = DATA / "reruns"
BATCH = 5                  # searches per job
MAX_TRIES = 2
DETECTOR = (2046, 4094)    # DECam pixels: x, y
MAX_CHECK = 40             # new leads per search compared with JPL and the MPC (32 positions each)
# Two tracks are the same object when they are together in the middle of the time both were seen AND at both ends of it, and
# move alike (`relation`). Limits from 364 pairs of tracks of one named asteroid in two searches of the same images (2026-12-30):
# 99% within 5.5" in the middle and 9.4" at the ends.
SAME_ARCSEC = 5.0
END_ARCSEC = 10.0
MIN_SPAN_H = 1.0           # shared time shorter than this is stretched to it: motion can't be told from a moment
BESIDE_ARCSEC = 30.0       # a lead that comes this close to a known object is kept but named as such: often a piece of its smear
CHECK_TRIES = 3            # JPL/MPC checks of one search's new leads, CHECK_GAP_H apart
CHECK_GAP_H = 20
NOT_SENT = "not sent"
TOLD = "end_report.txt"     # in OUT: the last overview that was sent, and which searches are missing
MAX_COMPARES = 5           # automatic tries to compare one repeat again
RULES = 5                  # version of the comparison; records made with an older one are compared again from the saved tables
FLAG_H = 3                 # the hourly tick's word that there are no new nights holds this long
LEAD = ("PASS", "UNCHECKED")
REJECTED = ("low", "DUP")


# ------------------------------------------------------------------ when
def note_new_nights(state, why):
    """autopilot._tick: why there is nothing new to search now ('' = there is)."""
    state["no_new_nights"] = dict(t=time.time(), why=why)


def no_new_nights(state):
    f = state.get("no_new_nights") or {}
    return bool(f.get("why")) and time.time() - f.get("t", 0) < FLAG_H * 3600


# ------------------------------------------------------------------ what
def record(name):
    try:
        return json.loads((OUT / f"{name}.json").read_text())
    except (OSError, ValueError):
        return {}


def _save(name, rec):
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / f"{name}.json.part"
    tmp.write_text(json.dumps(rec, indent=1))
    tmp.replace(OUT / f"{name}.json")


def _cached(d, ccd):
    from . import decam as D
    try:
        return not D.missing_files(json.loads((d / "exposures.json").read_text()), ccd)
    except (OSError, ValueError):
        return False


def old_searches(runs_dir=None):
    """Every old search this is about, repeated or not: slow objects first (most was hidden there), then most images."""
    from . import idle
    out = []
    for i in idle._runs(runs_dir or RUNS, cmds=("decam-run", "decam-batch", "decam-night")):
        s = i["settings"]
        if i.get("survey", "decam") != "decam" or s.get("inject") or s.get("scramble") or not idle._has_depth(i):
            continue
        if (s.get("keep_movers") and s.get("mid_start")) or not s.get("vmin_arcsec_h") or not s.get("vmax_arcsec_h"):
            continue
        out.append(i)
    return sorted(out, key=lambda i: (float(i["settings"]["vmin_arcsec_h"]) >= 6, -int(i.get("exposures") or 0), i["_dir"].name))


def todo(runs_dir=None, cached=_cached, limit=None):
    """Names of the old searches that can be repeated now."""
    names = []
    for i in old_searches(runs_dir):
        if limit and len(names) >= limit:
            break
        r = record(i["_dir"].name)
        if not r.get("done") and r.get("tries", 0) < MAX_TRIES and cached(i["_dir"], int(i["ccdnum"])):
            names.append(i["_dir"].name)
    return names


def overview(runs_dir=None, cached=_cached):
    """Where every old search stands: {done, not_compared, waiting, failed, no_images: names; unchecked: leads without an answer
    from JPL and the MPC}. Each search is in exactly one of the first five."""
    o = dict(done=[], not_compared=[], waiting=[], failed=[], no_images=[], unchecked=0)
    for i in old_searches(runs_dir):
        n = i["_dir"].name
        r = record(n)
        k = ("done" if r.get("rules") == RULES else "not_compared") if r.get("done") else "failed" if r.get("tries", 0) >= MAX_TRIES \
            else "waiting" if cached(i["_dir"], int(i["ccdnum"])) else "no_images"
        o[k].append(n)
    o["unchecked"] = sum(not x.get("checked") for x in _leads())           # of the whole list, like its total
    return o


def report(o, leads):
    """One line about all old searches; what is missing is named, never left out."""
    n = {k: len(v) for k, v in o.items() if k != "unchecked"}
    total, rest = sum(n.values()), [f"{n[k]} {w}" for k, w in (
        ("failed", f"failed {MAX_TRIES} times"), ("no_images", "without all images on disk"),
        ("not_compared", "searched but not compared")) if n[k]]
    line = f"{n['done']} of {total} old searches are repeated" + (": " + ", ".join(rest) + " are not finished" if rest else "")
    return line + f". {leads} new lead(s)" + (f", {o['unchecked']} of them not checked with JPL and the MPC yet" if o["unchecked"] else
                                             ", all checked with JPL and the MPC" if leads else "")


def _told():
    """The end report was sent, or a failed try is less than CHECK_GAP_H old."""
    f = OUT / TOLD
    return f.exists() and (f.read_text().split("\n")[0] != NOT_SENT or time.time() - f.stat().st_mtime < CHECK_GAP_H * 3600)


def tell_the_end(digest):
    """Once nothing is waiting any more: the overview in the daily summary, again only when it changed (e.g. last checks came in)."""
    o = overview()
    if o["waiting"]:
        return
    line, f = report(o, len(table())), OUT / TOLD
    if not (f.exists() and f.read_text().split("\n")[0] == line) and digest(line, "other") is False:
        line = NOT_SENT                                                     # tried again later (`_told`)
    f.write_text("\n".join([line] + [f"{k}: {n}" for k in ("failed", "no_images", "not_compared") for n in o[k]]) + "\n")


def search_args(run):
    from . import idle
    info = json.loads((RUNS / run / "run.json").read_text())
    s = info["settings"]
    a = ["--night", str(info["night"]), "--ra", str(info["ra"]), "--dec", str(info["dec"]), "--ccd", str(info["ccdnum"]),
         "--exposures", str(RUNS / run / "exposures.json")]
    for c in idle.COPIED:
        if s.get(c) is not None:
            a += ["--" + c.replace("_", "-"), str(s[c])]
    return a + ["--keep-movers", "--mid-start", "--clear-dot", "--offline", "--no-mpc-check", "--prototype", "--name", f"{run}_again"]


# ------------------------------------------------------------------ what is new
def load(d):
    """candidates.ecsv of a search + t0, t1: when each track was first and last seen (MJD). Searches since 2026-12-30 say so
    themselves (mjd_first, mjd_last: images with data under the track). For older ones: the track's predicted places that lie on the
    detector; what a mask hid can't be told from the saved files."""
    from astropy.table import Table
    t = Table.read(d / "candidates.ecsv")
    span = np.full((len(t), 2), np.nan)
    if len(t) and "mjd_first" in t.colnames:
        span = np.column_stack([_col(t, "mjd_first"), _col(t, "mjd_last")])
    for k, i in enumerate(t["id"] if len(t) else []):
        if np.isfinite(span[k]).all():
            continue
        try:
            rows = [[float(v) for v in x.split(",")] for x in (d / "cands" / f"{int(i):04d}_astrometry.csv").read_text().split()[1:]]
            on = [x[0] for x in rows if 0 <= round(x[3]) < DETECTOR[0] and 0 <= round(x[4]) < DETECTOR[1]] or [x[0] for x in rows]
            span[k] = on[0], on[-1]
        except (OSError, ValueError, IndexError):
            pass
    if len(t):                                          # no list of images for a track: the whole night
        night = (np.nanmin(span[:, 0]), np.nanmax(span[:, 1])) if np.isfinite(span).any() else (min(t["mjd_mid"]), max(t["mjd_mid"]))
        for c in (0, 1):
            span[~np.isfinite(span[:, c]), c] = night[c]
        t["t0"], t["t1"] = span[:, 0], span[:, 1]
    return t


def _col(t, c):
    return np.ma.filled(np.ma.asarray(t[c], float), np.nan)


def _status(t):
    return np.asarray(t["status"]).astype(str) if len(t) else np.zeros(0, str)


def _names(t):
    return np.asarray([str(k) for k in t["known"]]) if len(t) else np.zeros(0, str)


def _alias(t):
    return np.ma.filled(np.ma.asarray(t["alias_of"], float), 0) > 0 if len(t) and "alias_of" in t.colnames else np.zeros(len(t), bool)


def relation(a, b):
    """The ONE rule for "is this the same object", the same in both directions: (same, closest), matrices len(a) x len(b).
    same: together in the middle and at both ends of the time both were seen, and moving alike. closest: their smallest
    distance (arcsec) in that time, or in the gap between them if they were never seen at the same time (then never `same`). Close but not the same = they cross, or it can't be told: such a lead is kept."""
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)), bool), np.full((len(a), len(b)), np.inf)
    A = {c: _col(a, c)[:, None] for c in ("ra_mid", "dec_mid", "ra_rate", "dec_rate", "mjd_mid", "t0", "t1")}
    B = {c: _col(b, c)[None, :] for c in A}
    lo, hi = np.maximum(A["t0"], B["t0"]), np.minimum(A["t1"], B["t1"])
    shared = hi >= lo
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    mid, half = (lo + hi) / 2, np.maximum((hi - lo) / 2, MIN_SPAN_H / 48)
    cos = np.cos(np.radians((A["dec_mid"] + B["dec_mid"]) / 2))
    vx, vy = B["ra_rate"] - A["ra_rate"], B["dec_rate"] - A["dec_rate"]         # arcsec/h on the sky
    x = ((B["ra_mid"] - A["ra_mid"] + 180) % 360 - 180) * cos * 3600 \
        + (B["ra_rate"] * (mid - B["mjd_mid"]) - A["ra_rate"] * (mid - A["mjd_mid"])) * 24
    y = (B["dec_mid"] - A["dec_mid"]) * 3600 + (B["dec_rate"] * (mid - B["mjd_mid"]) - A["dec_rate"] * (mid - A["mjd_mid"])) * 24
    h = half * 24
    dv2 = vx ** 2 + vy ** 2
    t = np.clip(-(x * vx + y * vy) / np.where(dv2 > 0, dv2, 1), -h, h)
    speed = np.maximum(np.hypot(A["ra_rate"], A["dec_rate"]), np.hypot(B["ra_rate"], B["dec_rate"]))
    same = shared & (np.hypot(x, y) <= SAME_ARCSEC) & (np.hypot(x - vx * h, y - vy * h) <= END_ARCSEC) \
        & (np.hypot(x + vx * h, y + vy * h) <= END_ARCSEC) & (np.sqrt(dv2) <= np.maximum(1.0, 0.3 * speed))
    return same, np.nan_to_num(np.hypot(x + vx * t, y + vy * t), nan=np.inf)


def new_leads(olds, new):
    """Leads of `new` that are not the same object as a lead, a known object or a reported one in any table of `olds`, nor a
    known object in `new` itself. List of (index, notes): was = 'low' when an old search had the track but rejected it;
    near_known = a known object that comes close; crosses = an old lead that comes close but moves differently.
    reported = number of published positions near ours, that somebody reported to the MPC: kept, because the MPC is asked about places only
    and one or a few matches can be another object that crosses."""
    st, alias = _status(new), _alias(new)
    own, own_d = relation(new, new)
    rel = [(o, _status(o), *relation(new, o)) for o in olds]
    out = []
    for i in range(len(new)):
        if st[i] not in LEAD + ("REPORTED",) or alias[i] or (own[i] & (st == "KNOWN")).any() \
                or any((same[i] & ~np.isin(so, REJECTED)).any() for _, so, same, _ in rel):
            continue
        near = [(d[i][k], _names(t)[k]) for t, s_, d in [(new, st, own_d)] + [(o, so, d) for o, so, _, d in rel]
                for k in np.flatnonzero((d[i] <= BESIDE_ARCSEC) & (s_ == "KNOWN"))]
        cross = [int(o["id"][k]) for o, so, _, d in rel[:1]
                 for k in np.flatnonzero((d[i] <= SAME_ARCSEC) & np.isin(so, LEAD + ("REPORTED",)))]
        out.append((i, dict(was="low" if any(same[i].any() for _, _, same, _ in rel) else "",
                            near_known=min(near)[1] if near else "", crosses=",".join(f"#{c}" for c in cross),
                            reported=int(new["mpc_dup"][i]) if st[i] == "REPORTED" else 0)))
    return out


def recovery(old, new):
    """What became of the old search's finds, by the same rule. Names and places are counted apart: known_place_only =
    something is there and moves alike, but the new search did not give it that name."""
    so, sn = _status(old), _status(new)
    seen = (relation(old, new)[0] & ~np.isin(sn, REJECTED)).any(axis=1) if len(new) else np.zeros(len(old), bool)
    was, now = {n for n, s in zip(_names(old), so) if s == "KNOWN"}, {n for n, s in zip(_names(new), sn) if s == "KNOWN"}
    place = {n for n, s, k in zip(_names(old), so, seen) if s == "KNOWN" and k}
    return dict(known_gained=sorted(now - was), known_confirmed=sorted(was & now), known_place_only=sorted((was - now) & place),
                known_lost=sorted(was - now - place),
                leads_gone=[int(i) for i, s, k, al in zip(old["id"], so, seen, _alias(old)) if s in LEAD and not k and not al]
                if len(old) else [])


def _first(rec):
    """When this repeat was finished the first time (0 = it is not finished): a repeat made again keeps its place in the order."""
    return rec.get("first_done", rec["done"]) if rec.get("done") else 0


def _listed_before(x, before):
    """True if the lead x was on this search's list already before the search was made again."""
    for b in before:
        h, cos = (x["mjd"] - b["mjd"]) * 24, np.cos(np.radians(x["dec"]))
        dx = ((x["ra"] - b["ra"] + 180) % 360 - 180) * cos * 3600 - b["ra_rate"] * h
        if np.hypot(dx, (x["dec"] - b["dec"]) * 3600 - b["dec_rate"] * h) <= SAME_ARCSEC:
            return True
    return False


def _siblings(run):
    """The other searches of the same images (other speeds), and their repeats: a lead they have is not new."""
    me = json.loads((RUNS / run / "run.json").read_text())
    out = []
    from .idle import _runs
    for i in _runs(RUNS, cmds=("decam-run", "decam-batch", "decam-night")):
        s = i["settings"]
        if (i.get("night"), i.get("ccdnum"), i.get("ra"), i.get("dec")) == tuple(me.get(k) for k in ("night", "ccdnum", "ra", "dec")) \
                and i["_dir"].name != run and not s.get("inject") and not s.get("scramble"):
            out.append(i["_dir"])
            # only repeats from before this one: two repeats with the same new lead must not hide it from each other
            if 0 < _first(record(i["_dir"].name)) < (_first(record(run)) or time.time()):
                out.append(RUNS / f"{i['_dir'].name}_again")
    return [d for d in out if (d / "candidates.ecsv").exists()]


def unchecked(d):
    """Ids in search folder d without a SAVED answer from both JPL and the MPC (mpc.unanswered reads the files: an answer that
    was received but not saved does not count)."""
    from astropy.table import Table
    from . import mpc
    f = d / "mpc_check.ecsv"
    return mpc.unanswered(Table.read(d / "candidates.ecsv"), Table.read(f) if f.exists() else None)


def compare(run, log=print, check=True):
    """The new leads of <run>_again (list of dicts) + `recovery`. check: ask JPL and the MPC about the new leads without a
    saved answer; the comparison is then made again, because a lead beside a newly named asteroid is no longer new."""
    from . import mpc
    d = RUNS / f"{run}_again"
    olds = [load(x) for x in [RUNS / run, *_siblings(run)]]
    new = load(d)
    found = new_leads(olds, new)
    if found and check:
        open_ = set(unchecked(d))
        ids = [i for _, i in sorted(((-float(new["lh"][k]), int(new["id"][k])) for k, _ in found)) if i in open_][:MAX_CHECK]
        if ids:
            try:
                mpc.check_run(d, ids=ids, log=log)
            except Exception as e:      # noqa: BLE001 - the list is still worth having
                log(f"JPL/MPC check failed: {e!r}")
            new = load(d)
            found = new_leads(olds, new)
    open_ = set(unchecked(d)) if found else set()
    rows = []
    for i, notes in found:
        r = new[i]
        rows.append(dict(run=run, id=int(r["id"]), score=round(float(r["lh"]), 1), mag=round(float(r["mag"]), 2),
                         speed=round(float(np.hypot(r["ra_rate"], r["dec_rate"])), 2), images=int(r["nobs"]), **notes,
                         checked=int(r["id"]) not in open_, mjd=float(r["mjd_mid"]), ra=float(r["ra_mid"]),
                         dec=float(r["dec_mid"]), ra_rate=float(r["ra_rate"]), dec_rate=float(r["dec_rate"])))
    return rows, recovery(olds[0], new)


def finish(run, log=print, check=True):
    """Compare a finished repeat with the old searches (saved tables only, no search) and write its record."""
    rec = dict(record(run), run=run)
    rec.setdefault("done", time.time())
    if check:                                   # counted before it starts: a check that always breaks must not go on for ever
        rec.update(check_tries=rec.get("check_tries", 0) + 1, check_t=time.time())
        _save(run, rec)
    leads, back = compare(run, log, check)
    rec.update(back, new=leads, rules=RULES, compares=0)
    rec.pop("error", None)
    _save(run, rec)
    log(f"{run}: {len(leads)} new lead(s); known asteroids: {len(back['known_gained'])} more, {len(back['known_confirmed'])} again, "
        f"{len(back['known_place_only'])} seen but not named, {len(back['known_lost'])} lost; "
        f"{len(back['leads_gone'])} old lead(s) not seen again")
    return rec


def _records():
    return {f.stem: r for f in sorted(OUT.glob("*.json")) if (r := record(f.stem)).get("done")}


def to_compare():
    """Finished repeats whose comparison was never saved (the job died in between) or was made with older rules."""
    return [n for n, r in _records().items() if r.get("rules") != RULES and r.get("compares", 0) < MAX_COMPARES]


def recompare(log=print, everything=False):
    """Compare again from the saved tables: records made with older rules, or all of them. No search, no questions."""
    old = list(_records()) if everything else to_compare()
    for n in sorted(old, key=lambda n: record(n)["done"]):
        _save(n, dict(record(n), compares=record(n).get("compares", 0) + 1))
        try:
            finish(n, log, check=False)
        except Exception as e:      # noqa: BLE001 - one unreadable search must not stop the others
            log(f"{n}: can't compare again: {e!r}")
    return old


def to_check():
    """Finished repeats with new leads that still need an answer from JPL or the MPC."""
    return [n for n, r in _records().items() if any(not x["checked"] for x in r.get("new") or [])
            and r.get("check_tries", 0) < CHECK_TRIES and time.time() - r.get("check_t", 0) > CHECK_GAP_H * 3600]


def _leads():
    return [dict(r, in_search=len(rec.get("new") or [])) for f in sorted(OUT.glob("*.json"))
            for rec in [json.loads(f.read_text())] for r in rec.get("new") or []]


def table():
    """All new leads so far, strongest first; beside a known asteroid, then already reported ones last. Also written to
    /data/reruns/new_leads.ecsv (private: it holds places)."""
    from astropy.table import Table
    rows = _leads()
    rows.sort(key=lambda r: (bool(r.get("reported")), bool(r["near_known"]), -r["score"]))
    t = Table(rows=rows) if rows else Table()
    if rows:
        t.write(OUT / "new_leads.ecsv", overwrite=True)
    else:
        (OUT / "new_leads.ecsv").unlink(missing_ok=True)
    return t


def could_gain(d):
    """True if the saved search d was made without the clear-dot rule (default since 2027-01-01) and has a rejected track that the
    rule might let through: all its limits that the table can tell. `beside` (the sky next to the dot) is not in the table."""
    from .vet import CLEAR_LH, CLEAR_OBS, CLEAR_POS, CLEAR_PSF
    info = json.loads((d / "run.json").read_text())
    if (info.get("settings") or {}).get("clear_dot"):
        return False
    t = load(d)
    if len(t) >= int(info["settings"].get("max_report") or 10 ** 9):
        return True                         # the table was cut off: what is missing can't be told
    if not len(t):
        return False
    epochs = int(info.get("epochs") or 0)
    few = max(CLEAR_OBS[0], int(np.ceil(CLEAR_OBS[1] * epochs)))
    mm = _col(t, "mean_med")
    return bool(((_status(t) == "low") & (_col(t, "lh") >= CLEAR_LH) & (_col(t, "psf_corr") >= CLEAR_PSF - 1e-3) & (_col(t, "nobs") >= few)
                 & (_col(t, "frac_pos") >= CLEAR_POS - 1e-3) & (mm > 0.299) & (mm < 3.001)).any())


def redo_clear_dot(log=print):
    """Put the finished repeats where the clear-dot rule could matter back on the list (user, 2027-01-01). Their new leads stay
    listed until the next search replaces them. Running it again changes nothing for repeats already put back or made with the rule."""
    names = []
    for n, r in _records().items():
        try:
            if not could_gain(RUNS / f"{n}_again"):
                continue
        except (OSError, ValueError, KeyError) as e:
            log(f"{n}: can't tell, left as it is: {e!r}")
            continue
        r = dict(r, first_done=_first(r), before=r.get("new") or [], tries=0, check_tries=0)
        del r["done"]
        _save(n, r)
        names.append(n)
    return names


# ------------------------------------------------------------------ the job
def _others_waiting():
    """A real job is waiting, or the GPU is paused: stop after this search."""
    from .gpulock import paused
    from .idle import is_idle_job
    if paused():
        return True
    try:
        from .autopilot import _api
        return any(j["status"] == "queued" and not is_idle_job(j) for j in _api("/jobs"))
    except Exception:       # noqa: BLE001 - no dashboard: nobody waits
        return False


def one(run, log=print, check=True):
    rec = dict(record(run), run=run)
    rec["tries"] = rec.get("tries", 0) + 1
    _save(run, rec)
    d = RUNS / f"{run}_again"
    log(f"== {run}: searching again")
    r = subprocess.run([sys.executable, "-m", "hunt", "decam-run", *search_args(run)])
    if r.returncode or not (d / "candidates.ecsv").exists():
        rec["error"] = f"search stopped (code {r.returncode})"
        _save(run, rec)
        return None
    (d / "ARCHIVED").write_text(f"archived {time.strftime('%Y-%m-%d %H:%M')} (repeat of {run} with the improved search; "
                                "only its new leads are used, see reruns/)\n")
    rec["cleaning"] = json.loads((d / "run.json").read_text()).get("cleaning")
    rec["done"] = time.time()                           # searched: from here on only the comparison can need repeating
    rec["rules"] = 0
    _save(run, rec)
    return finish(run, log, check)


def run(a):
    from .autopilot import digest
    say = lambda m: print(m, flush=True)        # noqa: E731
    if a.recompare:
        print(f"{len(recompare(say, everything=True))} finished repeats compared again; {len(table())} new leads in total")
        return 0
    if a.redo_clear_dot:
        names = redo_clear_dot(say)
        print(f"{len(names)} finished repeats are put back on the list, {len(_records())} stay as they are")
        return 0
    unsaved = [n for n in to_compare() if not record(n).get("rules")]        # searched, but never compared
    recompare(say)
    if not a.runs and not a.no_mpc_check:
        for n in to_check()[:a.batch]:
            try:
                finish(n, say)
            except Exception as e:      # noqa: BLE001 - one unreadable search must not stop the others
                say(f"{n}: can't check: {e!r}")
    names = a.runs or todo(limit=a.batch)
    got, bad = [record(n) for n in unsaved if record(n).get("rules")], 0
    for k, n in enumerate(names):
        if k and not a.runs and _others_waiting():
            print("another job is waiting: the rest comes later", flush=True)
            break
        rec = one(n, log=say, check=not a.no_mpc_check)
        bad += rec is None
        got += [rec] if rec else []
        time.sleep(3)               # a waiting search gets the GPU first
    if got and not a.runs and not todo(limit=1):
        recompare(say, everything=True)         # the last one: names that other searches got since then count too
    table()
    fresh = [x for r in got for x in r["new"] if not x["reported"] and not _listed_before(x, r.get("before") or [])]
    n, near = len(fresh), sum(bool(x["near_known"]) for x in fresh)
    if n:
        digest(f"old searches repeated: {n} new lead(s) in {len(got)} search(es)"
               + (f", {near} right beside a known asteroid (probably part of it)" if near else ""), "other")
    if not a.runs:
        tell_the_end(digest)
    return 1 if bad and not got else 0


def kick(cfg, state, submit, log=print, runs_dir=None, cached=_cached):
    """Called by idle.kick when the machine is free and no test is due. Returns what was queued, or None."""
    if not cfg.get("reruns", True) or not no_new_nights(state):
        return None
    if not todo(runs_dir, cached, limit=1) and not to_compare() and not to_check() \
            and (_told() or not any(OUT.glob("*.json"))):       # finished and told
        return None
    submit("decam-again", ["--batch", str(BATCH)], "[idle] repeat old searches with the improved search")
    log("idle work: queued a round of old searches")
    return "queued old searches"


def add_parser(sub):
    p = sub.add_parser("decam-again", help="repeat old DECam searches with today's search, cached images only; lists what is new")
    p.add_argument("runs", nargs="*", help="runs to repeat (default: the next ones on the list)")
    p.add_argument("--recompare", action="store_true",
                   help="only compare all finished repeats again, from the saved tables (no search, no questions to JPL or the MPC)")
    p.add_argument("--redo-clear-dot", action="store_true",
                   help="put finished repeats made without the clear-dot rule back on the list, where that rule could matter (no search)")
    p.add_argument("--batch", type=int, default=BATCH)
    p.add_argument("--no-mpc-check", action="store_true", help="don't compare the new leads with JPL and the MPC")
    p.set_defaults(func=lambda a: sys.exit(run(a)))
