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
MAX_CHECK = 40             # new leads per search compared with JPL and the MPC (32 positions each)
SAME_ARCSEC = 3.0          # a lead this close to an old one, at the same moment, is that old one
KNOWN_ARCSEC = 5.0         # wider next to a known object: pieces of a long smear
FLAG_H = 3                 # the hourly tick's word that there are no new nights holds this long
BESIDE_ARCSEC = 30.0       # a lead this close to a known object is kept but named as such: often a piece of its smear
LEAD = ("PASS", "UNCHECKED")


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


def todo(runs_dir=None, cached=_cached, limit=None):
    """Old searches still to repeat: slow objects first (most was hidden there), then the ones with most images."""
    from . import idle
    out = []
    for i in idle._runs(runs_dir or RUNS, cmds=("decam-run", "decam-batch", "decam-night")):
        s = i["settings"]
        if i.get("survey", "decam") != "decam" or s.get("inject") or s.get("scramble") or not idle._has_depth(i):
            continue
        if (s.get("keep_movers") and s.get("mid_start")) or not s.get("vmin_arcsec_h") or not s.get("vmax_arcsec_h"):
            continue
        r = record(i["_dir"].name)
        if r.get("done") or r.get("tries", 0) >= MAX_TRIES:
            continue
        out.append(i)
    out.sort(key=lambda i: (float(i["settings"]["vmin_arcsec_h"]) >= 6, -int(i.get("exposures") or 0), i["_dir"].name))
    names = []
    for i in out:
        if limit and len(names) >= limit:
            break
        if cached(i["_dir"], int(i["ccdnum"])):
            names.append(i["_dir"].name)
    return names


def search_args(run):
    from . import idle
    info = json.loads((RUNS / run / "run.json").read_text())
    s = info["settings"]
    a = ["--night", str(info["night"]), "--ra", str(info["ra"]), "--dec", str(info["dec"]), "--ccd", str(info["ccdnum"]),
         "--exposures", str(RUNS / run / "exposures.json")]
    for c in idle.COPIED:
        if s.get(c) is not None:
            a += ["--" + c.replace("_", "-"), str(s[c])]
    return a + ["--keep-movers", "--mid-start", "--offline", "--no-mpc-check", "--prototype", "--name", f"{run}_again"]


# ------------------------------------------------------------------ what is new
def _near(t, row, arcsec):
    """Which rows of t were within `arcsec` of the track `row` at row's own moment."""
    from astropy.coordinates import SkyCoord

    def col(c):
        return np.ma.filled(np.ma.asarray(t[c], float), np.nan)
    sep = np.full(len(t), np.inf)
    if not len(t):
        return sep < arcsec
    dt = (float(row["mjd_mid"]) - col("mjd_mid")) * 24 / 3600                 # hours x arcsec/h -> deg
    de = col("dec_mid") + col("dec_rate") * dt
    ra = col("ra_mid") + col("ra_rate") * dt / np.cos(np.radians(de))
    ok = np.isfinite(ra) & np.isfinite(de)
    if ok.any():
        sep[ok] = SkyCoord(float(row["ra_mid"]), float(row["dec_mid"]), unit="deg").separation(
            SkyCoord(ra[ok], de[ok], unit="deg")).arcsec
    return sep < arcsec


def _status(t):
    return np.asarray(t["status"]).astype(str) if len(t) else np.zeros(0, str)


def new_leads(olds, new):
    """Leads of `new` that no table in `olds` has as a lead, a known object or a reported one, and that are not a side
    track of a known object. Returns [(index, was)], was = 'low' when an old search had the track but rejected it."""
    st = _status(new)
    alias = np.ma.filled(np.ma.asarray(new["alias_of"], float), 0) if "alias_of" in new.colnames else np.zeros(len(new))
    out = []
    for i in range(len(new)):
        if st[i] not in LEAD or alias[i] > 0 or (st[_near(new, new[i], KNOWN_ARCSEC)] == "KNOWN").any():
            continue
        was = [w for o in olds for w in _status(o)[_near(o, new[i], SAME_ARCSEC)]]
        if any(w not in ("low", "DUP") for w in was) or \
                any((_status(o)[_near(o, new[i], KNOWN_ARCSEC)] == "KNOWN").any() for o in olds):
            continue
        out.append((i, "low" if was else ""))
    return out


def beside_known(t, i):
    """Name of a known object next to lead i of the same search, or ''."""
    j = np.flatnonzero(_near(t, t[i], BESIDE_ARCSEC) & (_status(t) == "KNOWN"))
    return str(t["known"][j[0]]) if len(j) else ""


def not_again(old, new):
    """What the old search had and the new one has not: (names of known objects, ids of leads)."""
    st, good = _status(old), ~np.isin(_status(new), ("low", "DUP"))
    alias = np.ma.filled(np.ma.asarray(old["alias_of"], float), 0) if "alias_of" in old.colnames else np.zeros(len(old))
    back = [i for i in range(len(old)) if st[i] in LEAD + ("KNOWN",) and (_near(new, old[i], KNOWN_ARCSEC) & good).any()]
    names = {str(old["known"][i]) for i in range(len(old)) if st[i] == "KNOWN"}
    leads = [int(old["id"][i]) for i in range(len(old)) if st[i] in LEAD and not alias[i] > 0 and i not in back]
    return sorted(names - {str(old["known"][i]) for i in back}), leads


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
            if record(i["_dir"].name).get("done"):
                out.append(RUNS / f"{i['_dir'].name}_again")
    return [d for d in out if (d / "candidates.ecsv").exists()]


def compare(run, log=print, check=True):
    """The leads of <run>_again that the old searches did not have, after the JPL + MPC check: list of dicts."""
    from astropy.table import Table
    from . import mpc
    d = RUNS / f"{run}_again"
    olds = [Table.read(x / "candidates.ecsv") for x in [RUNS / run, *_siblings(run)]]
    new = Table.read(d / "candidates.ecsv")
    found = new_leads(olds, new)
    ids = [int(new["id"][i]) for i, _ in sorted(found, key=lambda x: -float(new["lh"][x[0]]))][:MAX_CHECK]
    outcome = {}
    if ids and check:
        try:
            mpc.check_run(d, ids=ids, log=log, outcome=outcome)
            new = Table.read(d / "candidates.ecsv")          # some may have a name now
        except Exception as e:      # noqa: BLE001 - the list is still worth having
            log(f"JPL/MPC check failed: {e!r}")
    ok = bool(outcome.get("jpl_ok") and outcome.get("cnd_ok"))
    rows = []
    for i, was in found:
        r = new[i]
        if str(r["status"]) in LEAD:
            rows.append(dict(run=run, id=int(r["id"]), score=round(float(r["lh"]), 1), mag=round(float(r["mag"]), 2),
                             speed=round(float(np.hypot(r["ra_rate"], r["dec_rate"])), 2), images=int(r["nobs"]),
                             was=was, near_known=beside_known(new, i), checked=ok and int(r["id"]) in ids, mjd=float(r["mjd_mid"]),
                             ra=float(r["ra_mid"]), dec=float(r["dec_mid"]), ra_rate=float(r["ra_rate"]),
                             dec_rate=float(r["dec_rate"])))
    return rows


def table():
    """All new leads so far, strongest first, the ones beside a known asteroid last; also written to /data/reruns/new_leads.ecsv (private: it has places)."""
    from astropy.table import Table
    rows = [dict(r, in_search=len(rec.get("new") or [])) for f in sorted(OUT.glob("*.json"))
            for rec in [json.loads(f.read_text())] for r in rec.get("new") or []]
    rows.sort(key=lambda r: (bool(r["near_known"]), -r["score"]))
    t = Table(rows=rows) if rows else Table()
    if rows:
        t.write(OUT / "new_leads.ecsv", overwrite=True)
    return t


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
    from astropy.table import Table
    leads = compare(run, log, check)
    old, new = (Table.read(x / "candidates.ecsv") for x in (RUNS / run, d))
    lost, gone = not_again(old, new)
    info = [json.loads((x / "run.json").read_text()) for x in (RUNS / run, d)]
    known = [set(i.get("known_recovered") or []) for i in info]
    rec.update(new=leads, done=time.time(), known_gained=sorted(known[1] - known[0]), known_lost=lost, leads_gone=gone,
               cleaning=info[1].get("cleaning"))
    rec.pop("error", None)
    _save(run, rec)
    log(f"{run}: {len(rec['new'])} new lead(s), known asteroids +{len(rec['known_gained'])} -{len(rec['known_lost'])}, "
        f"{len(gone)} old lead(s) not seen again")
    return rec


def run(a):
    from .autopilot import digest
    names = a.runs or todo(limit=a.batch)
    got, bad = [], 0
    for k, n in enumerate(names):
        if k and not a.runs and _others_waiting():
            print("another job is waiting: the rest comes later", flush=True)
            break
        rec = one(n, log=lambda m: print(m, flush=True), check=not a.no_mpc_check)
        bad += rec is None
        got += [rec] if rec else []
        time.sleep(3)               # a waiting search gets the GPU first
    table()
    n = sum(len(r["new"]) for r in got)
    near = sum(bool(x["near_known"]) for r in got for x in r["new"])
    if n:
        digest(f"old searches repeated: {n} new lead(s) in {len(got)} search(es)"
               + (f", {near} right beside a known asteroid (probably part of it)" if near else ""), "other")
    if got and not a.runs and not todo(limit=1):
        digest(f"all old searches are repeated: {len(table())} new leads in total", "other")
    return 1 if bad and not got else 0


def kick(cfg, state, submit, log=print, runs_dir=None, cached=_cached):
    """Called by idle.kick when the machine is free and no test is due. Returns what was queued, or None."""
    if not cfg.get("reruns", True) or not no_new_nights(state):
        return None
    names = todo(runs_dir, cached, limit=1)
    if not names:
        return None
    submit("decam-again", ["--batch", str(BATCH)], "[idle] repeat old searches with the improved search")
    log("idle work: queued a round of old searches")
    return "queued old searches"


def add_parser(sub):
    p = sub.add_parser("decam-again", help="repeat old DECam searches with today's search, cached images only; lists what is new")
    p.add_argument("runs", nargs="*", help="runs to repeat (default: the next ones on the list)")
    p.add_argument("--batch", type=int, default=BATCH)
    p.add_argument("--no-mpc-check", action="store_true", help="don't compare the new leads with JPL and the MPC")
    p.set_defaults(func=lambda a: sys.exit(run(a)))
