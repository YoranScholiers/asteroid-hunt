"""Follow-up of a night's unknown leads on other nights and in other filters (decam-followup, decam-autofollow).

Asteroid leads (>= MIN_RATE "/h) leave a 9'x18' DECam CCD within a day, but usually land on another CCD of the same
pointing. For each lead: predict the position at the middle of the other night (linear motion from the discovery
night; the search box grows with the time gap, see recover._tol_arcsec), find the CCD that contains it (documented
NOIRLab HDU search, decam.ccd_boxes), then run recover on that CCD with a template made from that night's own
exposures in that filter (the object moves several FWHM during the night, so it does not cancel itself out).
Downloads happen first, the GPU lock is taken only for the computation. Known asteroids of the run go along as
controls: the method is only trusted if they are recovered too.

Slow (TNO-speed) leads stay on their CCD for days: plain recover (discovery-night template) on the same CCD.

decam-autofollow (the autopilot queues it after each search, before new fields):
  stage A  every unknown lead that is not flagged as an artefact / weak: the other nights within +-AUTO_DAYS in the
           discovery filter, at most AUTO_GROUPS CCD groups of AUTO_EXP exposures (archive politeness);
  stage B  leads found again and still unknown: more nights (+-WIDE_DAYS) in the discovery filter and every other
           broad-band filter (incl. the discovery night itself: colours), a colour picture where g, r, i all worked,
           and the MPC duplicate check at the other-night positions (every exposure time of that night);
  then a phone notification for each lead seen on two nights that no catalogue knows.

Output: runs/<run>/recovery_followup.ecsv (one row per lead, night and filter; merged over calls) and
recovery/<id>_<night>_<filter>.png; run.json `followup_auto` records what was done.
"""
import json
import time
from pathlib import Path
from contextlib import contextmanager

import numpy as np
from astropy.table import Table, vstack
from astropy.time import Time

from . import decam as D
from . import recover as R
from .provenance import current_rows

RUNS = Path("/data/runs")
MIN_RATE = 6.0             # "/h: asteroid leads (cross-CCD); slower leads stay on their CCD: plain recover
OUT = "recovery_followup.ecsv"
BROAD = ("g", "r", "i", "z", "Y", "VR")
AUTO_DAYS, WIDE_DAYS = 3, 7
POINTING_TRIES = 3      # images asked for their sky position (one small archive query each) before a night is skipped
AUTO_GROUPS, AUTO_EXP = 4, 20          # stage A cap per run: <= 80 CCD downloads
WIDE_GROUPS = 8                        # stage B cap per run (only for leads found again)
MATCH_ARCSEC = 5.0
MATCH_RATE = 3.0           # "/h: a real match also moves alike (chance neighbours on a busy CCD do not)
NOT_CHECKED = "?"
# Nights more than this many days apart are not looked at for asteroid-speed leads (user, 2026-12-19). A straight
# line from one night misses by 30-240" after 3 days (Earth's and the asteroid's curved motion), more than the search
# box: in the 2022-08-24/27 field 0 of 25 known asteroids were found again over 3 days, vs 55 of 125 controls on
# nights 1 day apart. Wider gaps rely on both nights' own searches (link). 1.5 separates adjacent nights (time gaps
# 0.8-1.25 d) from nights two apart (>= 1.9 d). Config: followup_max_gap_days_mba in autopilot/config.json.
# Slow (TNO-speed) leads are not limited: their curvature over 3 days is ~7-11" for 25-40 AU, inside their box
# (18-31"), and the known control 2019 QE112 (2.6"/h) was found again after 2.1 days 3.4" from the prediction.
MAX_GAP_DAYS_MBA = 1.5
FAR = "too far apart"
FAR_WHY = "nights too far apart to predict where it went"
_GAPCFG = {}


def max_gap_mba():
    """followup_max_gap_days_mba from the autopilot config (re-read when the file changes), else MAX_GAP_DAYS_MBA."""
    p = RUNS.parent / "autopilot" / "config.json"
    try:
        m = p.stat().st_mtime
    except OSError:
        m = None
    if _GAPCFG.get("m") != m or "v" not in _GAPCFG:
        try:
            v = float(json.loads(p.read_text()).get("followup_max_gap_days_mba", MAX_GAP_DAYS_MBA))
        except (OSError, ValueError, TypeError, AttributeError):
            v = MAX_GAP_DAYS_MBA
        _GAPCFG.update(m=m, v=v)
    return _GAPCFG["v"]


def too_far(dt_days, limit=None):
    """True when an asteroid-speed look spans more than the allowed gap (days)."""
    try:
        return abs(float(dt_days)) > (max_gap_mba() if limit is None else limit)
    except (TypeError, ValueError):
        return False


def night_gap(night, night0):
    """Days between two night dates ('YYYY-MM-DD'); NaN if either is not a date (then never too far)."""
    try:
        return float(Time(str(night)).mjd - Time(str(night0)).mjd)
    except (ValueError, TypeError):
        return float("nan")


def far_row(r, cols):
    """A cross-CCD (asteroid-speed) look of recovery_followup.ecsv over too wide a gap. Rows of the other tables
    (slow leads on their own CCD, other filters of the discovery night) have no 'kind' column: never far."""
    if "slow" in cols and not np.ma.is_masked(r["slow"]) and r["slow"]:
        return False
    return "kind" in cols and "dt_days" in cols and str(r["verdict"]) != "off CCD" and too_far(r["dt_days"])
NO_DUP = "none"      # MPC duplicate check ran and found nothing ("" was used before: it comes back from ECSV masked)


def dup_of(r):
    """mpc_dup_other of a row: NOT_CHECKED, NO_DUP, or the designations. Masked/empty/'--' = not checked (rows merged in
    after the check are masked; old tables wrote "" for 'none', which reads back masked too: checked again, cheap)."""
    if "mpc_dup_other" not in r.colnames:
        return NOT_CHECKED
    v = r["mpc_dup_other"]
    if np.ma.is_masked(v):
        return NOT_CHECKED
    v = str(v).strip()
    return NOT_CHECKED if v in ("", "--", NOT_CHECKED) else v


def _flagged(info):
    """Lead ids the sanity checks call artefacts (impossible motion)."""
    import re
    for f in info.get("flags") or []:
        if f.get("code") == "impossible_motion":
            return {int(x) for x in re.findall(r"#(\d+)", f.get("msg", "").split(")")[0])}
    return set()


def low_priority(run):
    """Lead ids that are flagged (impossible motion) or weak (lh < WEAK_LH on a weak_candidates run): still followed
    up, but their CCD groups come after the others under the politeness cap. #247 of 2019-08-31 (lh 11.3) was real."""
    from .sanity import WEAK_LH
    info = json.loads((RUNS / run / "run.json").read_text())
    c = Table.read(RUNS / run / "candidates.ecsv")
    weak = any(f.get("code") == "weak_candidates" for f in info.get("flags") or [])
    return _flagged(info) | ({int(r["id"]) for r in c if float(r["lh"]) < WEAK_LH} if weak else set())


def _leads(run, include_known=True, min_lh=0.0, ids=None, fast=True, auto=False):
    info = json.loads((RUNS / run / "run.json").read_text())
    c = Table.read(RUNS / run / "candidates.ecsv")
    s = lambda r, k: str(r[k]).strip() if k in c.colnames and str(r[k]) not in ("--", "None", "nan") else ""
    from .marks import junk_ids
    junk = junk_ids(run, RUNS)         # marked junk by the user (2026-12-16): not looked for again
    out = []
    for r in c:
        st, cid, lh = str(r["status"]), int(r["id"]), float(r["lh"])
        if cid in junk:
            continue
        rate = float(r["rate_arcsec_h"])
        if (rate >= MIN_RATE) != fast or lh < min_lh or (ids is not None and cid not in ids):
            continue
        known = s(r, "known") or s(r, "jpl_match")
        if st in ("PASS", "UNCHECKED") and not known and not (s(r, "mpc_dup") not in ("", "0", "-1")):
            out.append((r, "lead"))     # every unknown lead is followed up (user, 2026-12-14): flagged/weak
                                        # ones only come later in the queue (low_priority)
        elif include_known and st == "KNOWN" and known:
            out.append((r, "known"))
    return _one_control_each(out)


def _name(r, col):
    v = str(r[col]).strip() if col in r.colnames else ""
    return "" if v in ("--", "None", "nan") else v


def _object_key(name):
    """'(2019 RE65)', '2019 RE65 ' -> '2019 re65': one key per known object."""
    return " ".join(str(name).replace("(", " ").replace(")", " ").split()).lower()


def _one_control_each(leads):
    """A bright known asteroid is often also found a few more times, much fainter, at nearby trial speeds (2019-08-31:
    14 KNOWN rows, 4 objects). Those copies are not separate controls: keep the brightest row of each object."""
    best = {}
    for r, kind in leads:
        if kind == "known":
            k = _object_key(_name(r, "known") or _name(r, "jpl_match") or f"#{int(r['id'])}")
            if k not in best or float(r["mag"]) < float(best[k]["mag"]):
                best[k] = r
    keep = {int(r["id"]) for r in best.values()}
    return [(r, kind) for r, kind in leads if kind != "known" or int(r["id"]) in keep]


def plan(run, nights=None, days=2, include_known=True, min_lh=0.0, filters=None, ids=None, auto=False, log=print,
         skipped=None):
    """[(night, filter, ccd, [ids], [kinds])] for the other nights of the field. filters: None = the discovery
    filter on the other nights; 'all' = also every other broad-band filter, on the discovery night too.
    Nights further than max_gap_mba() days from the discovery night are skipped (added to `skipped`, if given)."""
    info = json.loads((RUNS / run / "run.json").read_text())
    disc = json.loads((RUNS / run / "exposures.json").read_text())
    filt = disc[0]["filter"]
    nights = list(nights or R._nights_around(info["night"], days))
    far = [n for n in nights if too_far(night_gap(n, info["night"]))]
    if far:
        log(f"   skipped {', '.join(far)}: {FAR_WHY} (more than {max_gap_mba():g} days from the discovery night; "
            "those nights count only through their own searches)")
        if skipped is not None:
            skipped.extend(far)
        nights = [n for n in nights if n not in far]
    leads = _leads(run, include_known, min_lh, ids=ids, auto=auto)
    log(f"{run}: {sum(k == 'lead' for _, k in leads)} unknown asteroid leads, "
        f"{sum(k == 'known' for _, k in leads)} known asteroids as controls")
    if not any(k == "lead" for _, k in leads):
        return []
    allnights = list(dict.fromkeys([info["night"]] + nights)) if filters == "all" else nights
    groups, nowhere = {}, {}
    for night in allnights:
        exn = D.find_exposures(night, info.get("proposal"), info["ra"], info["dec"])
        fs = [f for f in BROAD if f != filt or night != info["night"]] if filters == "all" else [filt]
        for f in fs:
            ex = [e for e in exn if e["filter"] == f]
            if len(ex) < R.MIN_SELF_TEMPLATE:
                if ex or f == filt:
                    log(f"   {night}: {len(ex)} {f} exposures of this field: skipped")
                continue
            by_middle = sorted(range(len(ex)), key=lambda i: abs(i - len(ex) // 2))
            boxes = next((b for i in by_middle[:POINTING_TRIES] if (b := D.ccd_boxes(ex[i]))), None)
            if not boxes:
                log(f"   {night} {f}: the archive has no sky position for these images: skipped")
                continue
            mjd = float(np.median([Time(e["date"]).mjd for e in ex]))
            for r, kind in leads:
                dth = (mjd - float(r["mjd_mid"])) * 24
                dec = float(r["dec_mid"]) + float(r["dec_rate"]) * dth / 3600
                ra = float(r["ra_mid"]) + float(r["ra_rate"]) * dth / 3600 / np.cos(np.radians(float(r["dec_mid"])))
                tol = R._tol_arcsec(float(r["rate_arcsec_h"]), dth / 24)
                ccd = D.ccd_at(boxes, ra % 360, dec, margin_arcsec=min(tol, 60))
                if ccd is None:
                    nowhere.setdefault((night, f), []).append(
                        f"#{int(r['id'])}{'(known)' if kind == 'known' else ''}")
                    continue
                g = groups.setdefault((night, f, ccd), ([], []))
                g[0].append(int(r["id"]))
                g[1].append(kind)
    for (n, f), ids_ in sorted(nowhere.items()):
        log(f"   {n} {f}: on no CCD (gap or outside the pointing): {', '.join(ids_)}")
    out = [(n, f, c, ids_, kinds) for (n, f, c), (ids_, kinds) in sorted(groups.items())]
    for n, f, c, ids_, kinds in out:
        log(f"   {n} {f} CCD {c}: " + ", ".join(f"#{i}{'(known)' if k == 'known' else ''}"
                                             for i, k in zip(ids_, kinds)))
    return out


def preserve_table(path):
    """Keep immutable snapshots of prior follow-up results, including stale rows."""
    import hashlib
    if not path.exists():
        return
    content = path.read_bytes()
    dest = path.parent / "history" / (path.stem + "-" + hashlib.sha256(content).hexdigest() + path.suffix)
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists():
        dest.write_bytes(content)


def save_followup(path, table):
    import tempfile
    preserve_table(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".ecsv", delete=False) as f:
        tmp = Path(f.name)
    try:
        table.write(tmp, overwrite=True)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


@contextmanager
def table_lock(path):
    """Exclusive lock for read-modify-write of one run's follow-up table (fcntl, next to it). Every writer of
    recovery_followup.ecsv in the FIFO (pieces merging rows, the wrap-up's identity check) takes it, so a check +
    write is one step for the others. Local disk only: never hold it during downloads or network lookups."""
    import fcntl
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.parent / ".followup.lock", "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def table_version(path):
    """Content fingerprint of a follow-up table (None = no table): to see whether someone wrote it meanwhile."""
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def _merge(run, t):
    """Add/replace rows (id, night, filter) in recovery_followup.ecsv."""
    p = RUNS / run / OUT
    with table_lock(p):
        return _merge_locked(p, t)


def _merge_locked(p, t):
    if p.exists():
        old = Table.read(p)
        if "filter" in old.colnames:
            key = lambda r: (int(r["id"]), str(r["night"]), str(r["filter"]))
            new = {key(r) for r in t}
            keep = [i for i, r in enumerate(old) if key(r) not in new]
            if keep:
                t = vstack([old[keep], t], metadata_conflicts="silent", join_type="outer")
    save_followup(p, t)
    return t


def merge_slow(run, t, ccd):
    """Use the same identity and reporting pipeline, retaining the slow gap policy."""
    if t is None or not len(t):
        return None
    t = t.copy()
    t["kind"], t["ccd"], t["slow"] = "lead", int(ccd), True
    return _merge(run, t)


def _kw(n, f, c, ids_, max_exp, log):
    return dict(ids=ids_, only=[(n, f)], ccd=c, log=log, max_exp=max_exp, own_template=True,
                out_name=f"recovery_followup_{n}_{f}_c{c:02d}.ecsv")


def do_group(run, n, f, c, ids_, kinds, max_exp=AUTO_EXP, log=print):
    """One (night, filter, CCD) group: download, then recover under the GPU lock, merged into OUT (FIFO worker)."""
    from .gpulock import gpu_lock
    R.recover(run, fetch_only=True, **_kw(n, f, c, ids_, max_exp, log))
    with gpu_lock(f"followup {run}", log):
        t = R.recover(run, **_kw(n, f, c, ids_, max_exp, log))
    if t is None or not len(t):
        log(f"   {n} {f} CCD {c}: nothing measured")
        return None
    t["ccd"] = c
    t["kind"] = [dict(zip(ids_, kinds)).get(int(i), "") for i in t["id"]]
    return _merge(run, t)


def run_followup(run, nights=None, days=2, max_groups=6, max_exp=20, include_known=True, min_lh=0.0, log=print,
                 filters=None, ids=None, auto=False, skipped=None):
    """Plan, download, then recover each (night, filter, CCD) group; merged into recovery_followup.ecsv."""
    from .gpulock import gpu_lock
    info = json.loads((RUNS / run / "run.json").read_text())
    groups = plan(run, nights, days, include_known, min_lh, filters, ids, auto, log, skipped)
    if not groups:
        log("follow-up: no leads to look for")
        return None
    filt = json.loads((RUNS / run / "exposures.json").read_text())[0]["filter"]
    # most leads first; then the discovery filter (confirmation) before other filters (colour), nearest night first
    gap = lambda n: abs(Time(n).mjd - Time(info["night"]).mjd)
    low = low_priority(run)
    groups.sort(key=lambda g: (-sum(k == "lead" and i not in low for i, k in zip(g[3], g[4])),
                               -sum(k == "lead" for k in g[4]), g[1] != filt, gap(g[0])))
    if len(groups) > max_groups:
        left = sorted({i for g in groups[max_groups:] for i, k in zip(g[3], g[4]) if k == "lead"}
                      - {i for g in groups[:max_groups] for i, k in zip(g[3], g[4]) if k == "lead"})
        log(f"   {len(groups)} CCD groups; doing the {max_groups} with the most leads (archive politeness)"
            + (f"; leads with no group left: {left}" if left else ""))
        groups = groups[:max_groups]
    kw = lambda n, f, c, ids_: _kw(n, f, c, ids_, max_exp, log)
    for n, f, c, ids_, _ in groups:                 # downloads first, without the GPU lock
        R.recover(run, fetch_only=True, **kw(n, f, c, ids_))
    tabs = []
    with gpu_lock(f"followup {run}", log):
        for n, f, c, ids_, kinds in groups:
            t = R.recover(run, **kw(n, f, c, ids_))
            if t is not None and len(t):
                t["ccd"] = c
                t["kind"] = [dict(zip(ids_, kinds)).get(int(i), "") for i in t["id"]]
                tabs.append(t)
    if not tabs:
        log("follow-up: nothing measured")
        return None
    t = _merge(run, vstack(tabs, metadata_conflicts="silent", join_type="outer"))
    for kind in ("known", "lead"):
        s = t[t["kind"] == kind]
        if len(s):
            v = {x: int(np.sum(s["verdict"] == x)) for x in sorted(set(s["verdict"]))}
            log(f"follow-up {kind}s: {v}")
    return t


# ------------------------------------------------------------------ identity on the other night
def other_night_match(night, ccd, ra, dec, mjd, rate=None, tol_arcsec=MATCH_ARCSEC, tol_rate=MATCH_RATE):
    """The other night's own blind search may have found the object too: (run, id, status) or None. rate =
    (ra_rate, dec_rate) in "/h of the lead: the match must move alike (2019-08-31 -> 09-01 CCD 35: true matches agree
    to 0.5"/h, chance neighbours within 10" differed by 20-68"/h)."""
    matches = []
    for run, cid, status, _, m, r0, d0, vr, vd, _ in night_detections(night, ccd):
        if status == "DUP":
            continue
        dt = (mjd - m) * 24
        cd = d0 + vd * dt / 3600
        cr = r0 + vr * dt / 3600 / np.cos(np.radians(cd))
        sep = np.hypot(((cr - ra + 180) % 360 - 180) * np.cos(np.radians(dec)), cd - dec) * 3600
        dv = np.hypot(vr - rate[0], vd - rate[1]) if rate is not None else 0
        if sep < tol_arcsec and dv < tol_rate:
            # Do not let a different search mode hide an identity match.
            matches.append((status not in ("KNOWN", "REPORTED"), sep, dv, run, cid, status))
    return min(matches)[3:] if matches else None


# ------------------------------------------------------------------ is the found spot someone else's? (2026-12-19)
# Lead 2022-08-24 c28_mba #20 was 'found again' on 08-27: the forced stack along #20's motion peaked 32" from the
# prediction, 4.8" from that night's own detection c27_mba #14 (draft ah6pthem with c35_mba #12 of 08-24). #14 moves
# (-13.4, +5.8)"/h, #20 (-16.2, -4.9)"/h: 11"/h apart, northward instead of southward. The stack had picked up part of
# a brighter object passing through the box. other_night_match rightly said "not the same object", but "no match" was
# then read as "a new object". Now a found spot on which the other night's own search has a real detection (not 'low')
# that does NOT move like the lead, and none that does, is TAKEN: not found again.
TAKEN_ARCSEC = 6.0       # true identity matches in the old follow-ups: <= 2.5" (63 known controls), #20: 4.8"
REAL_STATUS = ("PASS", "UNCHECKED", "KNOWN", "REPORTED", "DUP")     # 'low' detections are mostly noise (70k of 95k)
RATE_FRAC, RATE_ABS = 0.1, 0.5      # as link.link: one object's rate changes this much over the gap (ah6pthem:
                                    # 3.8"/h in 3 days at 16"/h, allowed 5.3; known controls in old follow-ups <= 2.0)


def rate_allow(v, dt_days):
    """"/h by which one object's in-night rates may differ between two nights dt_days apart (v = its speed)."""
    return max(MATCH_RATE, RATE_FRAC * float(v) * max(1.0, abs(float(dt_days))) + RATE_ABS)


_DETS = {}


def night_detections(night, ccd):
    """[(run, id, status, known_key, mjd, ra, dec, ra_rate, dec_rate, mag)] of the real detections (REAL_STATUS) of
    that night's own searches on that CCD (both speed ranges), cached per file version."""
    out = []
    for d in sorted(RUNS.glob(f"decam_{night}_*_c{int(ccd):02d}*")) if ccd else []:
        f = d / "candidates.ecsv"
        if (d / "ARCHIVED").exists() or "inj" in d.name or "scram" in d.name or not f.exists():
            continue
        key = (str(f), f.stat().st_mtime)
        if key not in _DETS:
            rows = []
            try:
                c = Table.read(f)
                if {"mjd_mid", "ra_mid", "dec_mid", "ra_rate", "dec_rate"} <= set(c.colnames):
                    for r in c:
                        if str(r["status"]) in REAL_STATUS:
                            rows.append((d.name, int(r["id"]), str(r["status"]),
                                         _object_key(_name(r, "known") or _name(r, "jpl_match")),
                                         float(r["mjd_mid"]), float(r["ra_mid"]), float(r["dec_mid"]),
                                         float(r["ra_rate"]), float(r["dec_rate"]), float(r["mag"])))
            except Exception:
                pass
            _DETS[key] = rows
        out += _DETS[key]
    return out


def spot_taken(night, ccd, ra, dec, mjd, rate, dt_days, known=""):
    """The other night's own search has a real detection within TAKEN_ARCSEC of the found spot (moved to mjd along
    its own motion) that does not move like the lead (rate_allow), and none that does: dict(run, id, status, sep,
    dv) of the brightest such detection, else None. A known control is also matched by its own name (a bright
    asteroid is often detected again, fainter, at a wrong trial speed). rate = the lead's (ra_rate, dec_rate)."""
    if rate is None or not np.all(np.isfinite([ra, dec, mjd])):
        return None
    v = float(np.hypot(*rate))
    allow = rate_allow(v, dt_days)
    near, alike = [], False
    for run, cid, st, kk, m, r0, d0, vr, vd, mag in night_detections(night, ccd):
        dth = (mjd - m) * 24
        d1 = d0 + vd * dth / 3600
        r1 = r0 + vr * dth / 3600 / np.cos(np.radians(d1))
        sep = float(np.hypot(((r1 - ra + 180) % 360 - 180) * np.cos(np.radians(dec)), d1 - dec) * 3600)
        if sep > TAKEN_ARCSEC:
            continue
        dv = float(np.hypot(vr - rate[0], vd - rate[1]))
        if dv <= allow or (known and kk and kk == _object_key(known)):
            alike = True
            break
        near.append(dict(run=run, id=cid, status=st, sep=round(sep, 1), dv=round(dv, 1), mag=mag))
    if alike or not near:
        return None
    return min(near, key=lambda x: x["mag"])


# Another filter of the lead's own night: hours apart, so the prediction is good to a fraction of an arcsecond. Measured
# 2027-01-02 (scripts/filter_proof.py): 259 of 269 'recovered' looks at named asteroids lie within 3", but only 2 of the 11 at
# empty spots (of 2007 tried) and 34 of 86 at junk-marked leads. Further off it is something else in the search box.
SAME_NIGHT_ARCSEC = 3.0


def off_the_spot(r, cols):
    """A same-night look whose best spot is too far from the prediction to be the lead itself."""
    try:
        return "offset_arcsec" in cols and float(r["offset_arcsec"]) > SAME_NIGHT_ARCSEC
    except (TypeError, ValueError):
        return False


def has_control(r, cols):
    """A 'recovered' needs its noise control: the same box statistic at random places of the CCD (control_p99).
    In crowded fields every control box used to be thrown away (2022-08-24/27: >30% blanked), and the threshold
    then fell back to plain S/N 5 without saying so. No number = can't tell."""
    if "control_p99" not in cols:
        return True                       # tables from before the control existed: judged as they were
    try:
        return bool(np.isfinite(float(r["control_p99"])))
    except (TypeError, ValueError):
        return False


def doubt(r, cols, rate, night0=None, ccd0=None, filt0=None):
    """(why, taken): why a lead's other-night 'found again' row may not count ('' = no doubt, 'no noise control',
    'spot taken by <run>#<id> (...)') and the spot_taken dict or None. rate = the lead's own (ra_rate, dec_rate);
    ccd0 = the CCD for tables without a ccd column (recovery.ecsv: same CCD as the search); filt0 = the discovery
    filter (in it, a 'recovered' more than ~1 mag brighter than the lead is not trusted: R.BRIGHT_MAX)."""
    v = str(r["verdict"])
    if v not in ("recovered", "inconclusive") or str(r["night"]) == night0:
        return "", None
    why = ""
    if v == "recovered" and not has_control(r, cols):
        why = "no noise control"
    elif v == "recovered" and filt0 and "filter" in cols and str(r["filter"]) == str(filt0) and \
            "flux_ratio" in cols and float(r["flux_ratio"]) > R.BRIGHT_MAX:
        why = f"{float(r['flux_ratio']):.1f}x brighter than the lead"
    try:
        ra, dec, mjd = float(r["ra_rec"]), float(r["dec_rec"]), float(r["mjd_rec"])
        dt = float(r["dt_days"]) if "dt_days" in cols else 1.0
        ccd = int(r["ccd"]) if "ccd" in cols else ccd0
    except (TypeError, ValueError, KeyError):           # old tables without a found position
        return why, None
    known = _name(r, "known") if "known" in cols else ""
    t = spot_taken(str(r["night"]), ccd, ra, dec, mjd, rate, dt, known) if ccd else None
    if t:
        from .names import member
        return (f"spot taken by {member(t['run'], t['id'])} ({t['status'].lower()}, {t['sep']}″ away, "
                f"moves {t['dv']}″/h differently)"), t
    return why, None


def effective_verdict(r, cols, rate, night0=None, ccd0=None, filt0=None):
    """(verdict, why, taken): the verdict to act on. A found spot that belongs to another object is 'taken' (not
    found again); a 'recovered' without a noise control is only 'inconclusive' (it then counts only if that night's
    own search found the lead there too, like any inconclusive row). An asteroid-speed look over more than
    max_gap_mba() days is FAR ('too far apart'): neither found nor not found."""
    if far_row(r, cols):                     # the prediction cannot be trusted over this gap: not a look at all
        return FAR, FAR_WHY, None
    if str(r["night"]) == night0 and str(r["verdict"]) == "recovered" and off_the_spot(r, cols):
        return "inconclusive", "not at the predicted place", None
    why, taken = doubt(r, cols, rate, night0, ccd0, filt0)
    if taken:
        return "taken", why, taken
    if why:                                  # no noise control / brightness does not fit: can't tell
        return "inconclusive", why, None
    return str(r["verdict"]), why, None


def link_conflicts(members):
    """Sightings of a link ('run#id' members) that another lead's follow-up also claims: a 'recovered' spot (any run
    of the same field) on that night within TAKEN_ARCSEC of the member, from a lead that is not in the link and does
    not move like it. ['<member> also claimed by <run>#<id> on <night> (...)']: a conflict to look at (daily
    summary), not a reason to drop the link (2026-12-19: ah6pthem's 08-27 sighting was also #20's 'found again')."""
    from .names import parse_member, member
    out = []
    mine = set(members)
    for m in members:
        run, cid = parse_member(m)
        try:
            info = json.loads((RUNS / run / "run.json").read_text())
            c = Table.read(RUNS / run / "candidates.ecsv")
            me = c[c["id"] == int(cid)][0]
        except Exception:
            continue
        night = str(info.get("night"))
        mrate = (float(me["ra_rate"]), float(me["dec_rate"]))
        for d in sorted(RUNS.glob("decam_*")):
            f = d / OUT
            if d.name == run or not f.exists() or (d / "ARCHIVED").exists():
                continue
            try:
                oi = json.loads((d / "run.json").read_text())
                if (round(float(oi["ra"]) % 360, 1) % 360, round(float(oi["dec"]), 1)) != \
                        (round(float(info["ra"]) % 360, 1) % 360, round(float(info["dec"]), 1)):
                    continue
                t = current_rows(d, Table.read(f))
                rates = lead_rates(d.name)
            except Exception:
                continue
            for r in t:
                if str(r["night"]) != night or night == str(oi.get("night")) or str(r["kind"]) != "lead" or str(r["verdict"]) != "recovered" \
                        or not np.isfinite(r["ra_rec"]) or far_row(r, t.colnames):
                    continue        # only a look that said 'found again' claims the spot ('maybe seen' does not)
                who = member(d.name, int(r["id"]))
                if who in mine:
                    continue
                dth = (float(r["mjd_rec"]) - float(me["mjd_mid"])) * 24
                d1 = float(me["dec_mid"]) + mrate[1] * dth / 3600
                r1 = float(me["ra_mid"]) + mrate[0] * dth / 3600 / np.cos(np.radians(d1))
                sep = float(np.hypot(((r1 - float(r["ra_rec"]) + 180) % 360 - 180) * np.cos(np.radians(d1)), d1 - float(r["dec_rec"])) * 3600)
                rate = rates.get(int(r["id"]))
                if sep > TAKEN_ARCSEC or rate is None:
                    continue
                dv = float(np.hypot(rate[0] - mrate[0], rate[1] - mrate[1]))
                dt = float(r["dt_days"]) if "dt_days" in t.colnames else 1.0
                if dv <= rate_allow(float(np.hypot(*rate)), dt):
                    continue        # the same object followed up from another lead: agreement, not a conflict
                out.append(f"{m} also claimed by {who}'s follow-up on {night} ({sep:.1f}″ away, moves "
                           f"{dv:.1f}″/h differently)")
    return out


def disc_filter(run):
    """The discovery night's filter of a run (exposures.json), or None."""
    try:
        return json.loads((RUNS / run / "exposures.json").read_text())[0]["filter"]
    except (OSError, ValueError, IndexError, KeyError):
        return None


def lead_rates(run):
    """id -> (ra_rate, dec_rate) "/h of a run's candidates."""
    c = Table.read(RUNS / run / "candidates.ecsv")
    return {int(r["id"]): (float(r["ra_rate"]), float(r["dec_rate"])) for r in c}


def supporting_match(row, rate, night0=None, filt0=None):
    """Whether the measurement can support a sighting, and its blind-search match."""
    required = {"kind", "verdict", "night", "ccd", "ra_rec", "dec_rec", "mjd_rec"}
    if not required.issubset(row.colnames):
        return False, None
    if row["kind"] != "lead" or row["verdict"] not in ("recovered", "inconclusive"):
        return False, None
    verdict = effective_verdict(row, row.colnames, rate, night0, filt0=filt0)[0]
    if verdict not in ("recovered", "inconclusive"):
        return False, None
    position = tuple(float(row[k]) for k in ("ra_rec", "dec_rec", "mjd_rec"))
    if not np.all(np.isfinite(position)):
        return False, None
    match = other_night_match(str(row["night"]), row["ccd"], *position, rate=rate)
    return verdict == "recovered" or match is not None, match


def mpc_other_night(run, t, log=print, cnd=None):
    """MPC duplicate check (CND) of leads found again, at their other-night positions: one position per exposure of
    that night in that filter (reporters use start or middle times; the CND window is at most 60 s). Column `mpc_dup_other`:
    designations, NO_DUP ('none') = none found, '?' (or masked) = not checked. cnd: the CND call (default
    mpc.cnd_lines); recheck_leads passes a counting stand-in for its dry run."""
    from . import mpc as M
    cnd = cnd or M.cnd_lines
    info = json.loads((RUNS / run / "run.json").read_text())
    c = Table.read(RUNS / run / "candidates.ecsv")
    valid = current_rows(RUNS / run, t)
    if len(valid) != len(t):
        log(f"Excluded {len(t) - len(valid)} stale follow-up rows from identity checks")
    t = valid
    if "cnd_midpoint" not in t.colnames:
        t["cnd_midpoint"] = np.zeros(len(t), dtype=bool)
    # Legacy negatives used centre + half an exposure. Preserve all positive evidence.
    if "mpc_dup_other" not in t.colnames:
        t["mpc_dup_other"] = np.array([NOT_CHECKED] * len(t), dtype="U60")
    elif t["mpc_dup_other"].dtype != np.dtype("U60"):       # read back from ECSV as narrow as its longest value
        t["mpc_dup_other"] = t["mpc_dup_other"].astype("U60")
    for i, row in enumerate(t):
        if dup_of(row) == NO_DUP and not midpoint_checked(row):
            t["mpc_dup_other"][i] = NOT_CHECKED
    rates = lead_rates(run)
    f0 = disc_filter(run)
    rows = [k for k, r in enumerate(t) if dup_of(r) == NOT_CHECKED
            and supporting_match(r, rates.get(int(r["id"])), info["night"], f0)[0]]
    # other filters of the discovery night (filtercheck.py) are only asked about for leads found again on another night
    again = {int(r["id"]) for r in t if supporting_match(r, rates.get(int(r["id"])), info["night"], f0)[0]
             and str(r["night"]) != info["night"]}
    rows = [k for k in rows if str(t["night"][k]) != info["night"] or int(t["id"][k]) in again]
    if not rows:
        return t
    lines, who = [], []
    for k in rows:
        r = t[k]
        cc = c[c["id"] == r["id"]][0]
        ex = [e for e in D.find_exposures(str(r["night"]), info.get("proposal"), info["ra"], info["dec"])
              if e["filter"] == r["filter"]]
        for e in ex:
            m = Time(e["date"]).mjd  # NOIRLab dateobs_center
            dth = (m - float(r["mjd_rec"])) * 24
            dec = float(r["dec_rec"]) + float(cc["dec_rate"]) * dth / 3600
            ra = float(r["ra_rec"]) + float(cc["ra_rate"]) * dth / 3600 / np.cos(np.radians(dec))
            mag = float(r["mag_cal"]) if np.isfinite(r["mag_cal"]) else float(r["mag"])
            lines.append(M.obs80(f"ah{int(r['id']):05d}", m, ra, dec, mag, str(r["filter"])[:1], "W84"))
            who.append(k)
    if not lines:
        return t
    try:
        dups = cnd(lines, time_separation_s=60, log=log)   # MPC CND allows <= 60 s
    except Exception as e:
        log(f"MPC check at the other-night positions failed: {e!r}")
        return t
    for k in set(who):
        t["cnd_midpoint"][k] = True
        t["mpc_dup_other"][k] = NO_DUP
    for i, desig in dups.items():
        k = who[i]
        cur = set(filter(None, dup_of(t[k]).split(","))) - {NO_DUP, NOT_CHECKED}
        t["mpc_dup_other"][k] = ",".join(sorted(cur | set(desig)))[:60]
    return t


RECHECK_TABLES = (OUT, "recovery.ecsv")
RECHECK_PAUSE_S = 2          # between runs (cnd_lines also waits 2 s between the chunks of one run)
RECHECK_MAX_FAILURES = 2     # MPC failed this often in a row: stop, nothing more is asked


def recheck_leads(members, log=print, dry=False, pause=RECHECK_PAUSE_S):
    """Run the wrap-up's MPC duplicate check (mpc_other_night, mid-exposure times) again on the other-night looks of
    NAMED leads only ('run#id'), in recovery_followup.ecsv and recovery.ecsv (same-CCD looks). For follow-ups that
    finished before the check used mid-exposure times (2026-12-20): their old answers no longer count, so the site
    says 'checks incomplete'. Only rows that really got an answer change (mpc_dup_other, cnd_midpoint); every other
    row, verdict and threshold stays as it is. Saved under the table lock if nobody wrote the table meanwhile
    (history/ keeps the old copy). No alerts, no drafts, no follow-up pieces, run.json untouched.
    One CND call per run (both tables together). dry: count leads, looks and MPC requests, send nothing, save nothing.
    Returns a summary dict."""
    from math import ceil
    from astropy.table import vstack
    from . import mpc as M
    from .names import parse_member
    from .provenance import generation
    by_run = {}
    for m in members:
        run, cid = parse_member(m)
        by_run.setdefault(run, set()).add(int(cid))
    out = dict(leads=sum(len(v) for v in by_run.values()), runs=len(by_run), looks=0, positions=0, requests=0,
               answered=0, reported=0, skipped=[], failed=[])
    failures = 0
    for n, (run, ids) in enumerate(sorted(by_run.items())):
        d = RUNS / run
        info = json.loads((d / "run.json").read_text())
        gen = generation(d)
        tables, parts = {}, []
        for name in RECHECK_TABLES:
            p = d / name
            if not p.exists():
                continue
            full = Table.read(p)
            rows = [i for i, r in enumerate(full) if int(r["id"]) in ids
                    and ("kind" not in full.colnames or str(r["kind"]) == "lead")]
            if not rows:
                continue
            tables[name] = (p, table_version(p), full)
            part = full[rows].copy()
            part["_src"], part["_row"] = name, rows
            if "kind" not in part.colnames:            # recovery.ecsv: leads on the run's own CCD (slow search:
                part["kind"] = "lead"                  # its own day limit, never 'too far apart', see far_row)
                part["slow"] = True
            if "ccd" not in part.colnames:
                part["ccd"] = int(info.get("ccdnum") or 0)
            if "mpc_dup_other" in part.colnames:
                part["mpc_dup_other"] = np.asarray(part["mpc_dup_other"].filled(NOT_CHECKED)
                                                   if hasattr(part["mpc_dup_other"], "filled") else
                                                   part["mpc_dup_other"]).astype("U60")
            parts.append(part)
        if not parts:
            out["skipped"].append(f"{run}: no other-night looks of these leads")
            continue
        sub = vstack(parts, metadata_conflicts="silent", join_type="outer") if len(parts) > 1 else parts[0]
        if hasattr(sub["_row"], "filled"):
            sub["_row"] = sub["_row"].filled(-1)
        sent = []

        def counting(lines, **kw):
            sent.append(len(lines))
            if dry:
                return {}
            try:
                return M.cnd_lines(lines, **kw)
            except Exception:
                sent.append(-1)                        # marks a failed answer
                raise
        if n and not dry:
            time.sleep(pause)
        before = {(str(r["_src"]), int(r["_row"])) for r in sub if midpoint_checked(r)}
        res = mpc_other_night(run, sub, log=log, cnd=counting)
        if sent:
            out["positions"] += sent[0]
            out["requests"] += ceil(sent[0] / M.CND_CHUNK)
        # the rows mpc_other_night asked about (it marks them only after an answer; the dry stand-in answers 'none')
        got = [r for r in res if midpoint_checked(r) and (str(r["_src"]), int(r["_row"])) not in before]
        out["looks"] += len(got)
        if dry:
            continue
        if sent and -1 in sent:
            failures += 1
            out["failed"].append(run)
            log(f"   {run}: MPC did not answer; left as it was")
            if failures >= RECHECK_MAX_FAILURES:
                log(f"MPC failed {failures} times in a row: stopping, nothing more is asked")
                break
            continue
        failures = 0
        if not got:
            continue
        for name, (p, version, full) in tables.items():
            mine = [r for r in got if str(r["_src"]) == name]
            if not mine:
                continue
            with table_lock(p):
                if table_version(p) != version or generation(d) != gen:
                    out["skipped"].append(f"{run}: {name} changed meanwhile, not saved")
                    continue
                full = Table.read(p)
                if "mpc_dup_other" not in full.colnames:
                    full["mpc_dup_other"] = np.ma.masked_array(np.full(len(full), NOT_CHECKED, dtype="U60"),
                                                               mask=True)
                elif full["mpc_dup_other"].dtype != np.dtype("U60"):
                    full["mpc_dup_other"] = full["mpc_dup_other"].astype("U60")
                if "cnd_midpoint" not in full.colnames:
                    full["cnd_midpoint"] = np.ma.masked_array(np.zeros(len(full), dtype=bool), mask=True)
                for r in mine:
                    i = int(r["_row"])
                    full["mpc_dup_other"][i] = str(r["mpc_dup_other"])
                    full["cnd_midpoint"][i] = True
                    out["answered"] += 1
                    out["reported"] += dup_of(r) not in (NO_DUP, NOT_CHECKED)
                save_followup(p, full)
        log(f"   {run}: {len(got)} look(s) checked again at mid-exposure times")
    return out


# ------------------------------------------------------------------ automatic two-stage follow-up
def midpoint_checked(row):
    return ("cnd_midpoint" in row.colnames and not np.ma.is_masked(row["cnd_midpoint"])
            and bool(row["cnd_midpoint"]))


def new_two_night(t, rates=None, night0=None, filt0=None):
    """Lead id -> OTHER nights (not night0, the discovery night: stage B also looks at it in other filters) where it
    was found again and not identified (own search there, MPC duplicate check)."""
    out = {}
    rates = rates or {}
    identified = {int(r["id"]) for r in t if r["kind"] == "lead" and dup_of(r) not in (NO_DUP, NOT_CHECKED)}
    for r in t:
        if str(r["night"]) == night0:
            continue
        cid = int(r["id"])
        supported, m = supporting_match(r, rates.get(cid), night0, filt0)
        if not supported:
            continue
        if m and m[2] in ("KNOWN", "REPORTED"):
            identified.add(cid)
            continue
        out.setdefault(cid, []).append(str(r["night"]))
    return {cid: sorted(set(nights)) for cid, nights in out.items() if cid not in identified}


def auto(run, log=print, notify=True):
    """Stage A + B (see module doc) for one run; records run.json `followup_auto`."""
    rd = RUNS / run
    info = json.loads((rd / "run.json").read_text())
    rec = dict(time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), slow=None, stage_a=None, stage_b=None,
               new_two_night={}, colour_images=[])
    # slow (TNO-speed) leads: plain recover on the same CCD, discovery-night template
    slow = [int(r["id"]) for r, k in _leads(run, include_known=False, fast=False, auto=True) if k == "lead"]
    if slow:
        from .gpulock import gpu_lock
        kw = dict(ids=slow, nights=R._nights_around(info["night"], AUTO_DAYS), log=log, max_exp=AUTO_EXP)
        R.recover(run, fetch_only=True, **kw)
        with gpu_lock(f"recover {run}", log):
            ts = R.recover(run, **kw)
        merge_slow(run, ts, info["ccdnum"])
        rec["slow"] = dict(ids=slow, recovered=sorted({int(r["id"]) for r in ts if r["verdict"] == "recovered"})
                           if ts is not None and len(ts) else [])
    # stage A: asteroid leads, discovery filter, nights within +-AUTO_DAYS
    far = []
    t = run_followup(run, days=AUTO_DAYS, max_groups=AUTO_GROUPS, max_exp=AUTO_EXP, auto=True, log=log, skipped=far)
    if t is None and slow and (rd / OUT).exists():
        t = Table.read(rd / OUT)
    found = []
    if t is not None:
        t = mpc_other_night(run, t, log)
        save_followup(rd / OUT, t)
        found = sorted(new_two_night(t, lead_rates(run), info["night"], disc_filter(run)))
        rec["stage_a"] = dict(found_again_unknown=found)
    # stage B: those leads only, more nights and every filter
    if found:
        log(f"stage B for leads found again and unknown: {found}")
        tb = run_followup(run, days=WIDE_DAYS, max_groups=WIDE_GROUPS, max_exp=AUTO_EXP, filters="all", ids=found,
                          include_known=False, auto=True, log=log, skipped=far)
        if tb is not None:
            t = mpc_other_night(run, tb, log)
            save_followup(rd / OUT, t)
        rec["stage_b"] = dict(ids=found)
        rec["colour_images"] = _colour_images(run, t, found, log)
    new = new_two_night(t, lead_rates(run), info["night"], disc_filter(run)) if t is not None else {}
    rec["new_two_night"] = {str(k): sorted(set(v)) for k, v in new.items()}
    rec["too_far_nights"] = sorted(set(far))
    info = json.loads((rd / "run.json").read_text())        # re-read: recover/sanity may have written it
    log(f"auto follow-up of {run}: " + (f"seen on two nights and unknown: {sorted(new)}" if new else
                                        "no new two-night objects"))
    rec.update(summary(run, t, new))
    memory = rec.pop("_memory", [])
    info["followup_auto"] = rec
    (rd / "run.json").write_text(json.dumps(info, indent=1, default=str))
    if notify:                          # nothing sent = nothing remembered (a later real alert must still go out)
        sent = _notify(run, rec, log)
        remember_entries([e for e in memory if e["label"] in sent])     # only pushes that really went out
    return rec


def fully_checked(t, cid, nights, rate=None, filt0=None):
    """All supporting recoveries must have a successful midpoint check."""
    rows = [r for r in t if int(r["id"]) == cid and r["kind"] == "lead"]
    if not nights or any(dup_of(r) not in (NO_DUP, NOT_CHECKED) for r in rows):
        return False
    for night in nights:
        supporting = [r for r in rows if str(r["night"]) == night
                      and supporting_match(r, rate, filt0=filt0)[0]]
        if not supporting or any(dup_of(r) != NO_DUP or not midpoint_checked(r) for r in supporting):
            return False
    return True


def own_reports(run):
    """Lead id -> trkSub of our own MPC submissions (submissions.json members 'run#id')."""
    from .submissions import SUBS
    from .names import parse_member
    out = {}
    try:
        for sub in json.loads(SUBS.read_text()) if SUBS.exists() else []:
            for m in sub.get("members", []):
                r, cid = parse_member(m)
                if r == run:
                    out[cid] = sub.get("trksub", "")
    except (OSError, ValueError):
        pass
    return out


# Alert memory (user, 2026-12-18: a re-searched field renumbered its leads and the same objects were alerted again,
# once from each night): every alerted object's sightings (mjd, ra, dec) are kept in a private file (never on the
# site), plus our own MPC reports (their ADES drafts). A lead whose sighting on any night lies where a remembered one
# would be (same night, within MEM_ARCSEC + its motion over the time between) is not alerted again.
ALERTED = Path("/data/followup/alerted.json")
ADES_DIR = Path("/data/ades_drafts")
MEM_ARCSEC = 10.0


def _ades_sightings(trksub):
    out = []
    for f in sorted(ADES_DIR.glob(f"{trksub}_*.psv")):
        out += _ades_sightings_file(f)
    return out


def _ades_sightings_file(f):
    """(mjd, ra, dec) of every observation line of an ADES .psv draft."""
    lines = [ln.split("|") for ln in f.read_text().splitlines() if "|" in ln]
    if not lines:
        return []
    hdr = [h.strip() for h in lines[0]]
    out = []
    for row in lines[1:]:
        o = dict(zip(hdr, (x.strip() for x in row)))
        try:
            out.append(dict(mjd=float(Time(o["obsTime"].rstrip("Z"), scale="utc").mjd),
                            ra=float(o["ra"]), dec=float(o["dec"])))
        except (KeyError, ValueError):
            continue
    return out


def alert_memory():
    """[(label, [sightings])]: earlier alerts and our own MPC reports."""
    return [(label, sights) for label, sights, _ in _memory()]


def _memory():
    """[(label, [sightings], checked)]. checked=False: alerted as 'checks incomplete' only (2026-12-21); entries
    written before that flag existed were all fully checked alerts, and our own reports count as checked."""
    mem = []
    try:
        mem = [(e["label"], e["sightings"], bool(e.get("checked", True))) for e in json.loads(ALERTED.read_text())]
    except (OSError, ValueError, KeyError):
        pass
    try:
        from .submissions import SUBS
        for sub in json.loads(SUBS.read_text()) if SUBS.exists() else []:
            sg = _ades_sightings(sub.get("trksub", ""))
            if sg:
                mem.append((f"our report {sub['trksub']}", sg, True))
    except (OSError, ValueError):
        pass
    return mem


def memory_hits(sights, rate, mem):
    """[(label, checked)] of every remembered object this lead would be (same test as seen_before)."""
    return [(label, checked) for label, old, checked in mem if seen_before(sights, rate, [(label, old)])]


def sightings(run, cid, t):
    """Where lead cid was: its own search (mid-night position) and every other-night recovery; and its motion
    (ra_rate, dec_rate) in "/h on the sky."""
    out, rate = [], None
    try:
        c = Table.read(RUNS / run / "candidates.ecsv")
        r = c[c["id"] == cid][0]
        rate = (float(r["ra_rate"]), float(r["dec_rate"]))
        out.append(dict(mjd=float(r["mjd_mid"]), ra=float(r["ra_mid"]), dec=float(r["dec_mid"])))
    except Exception:
        pass
    filt = disc_filter(run) if t is not None else None
    for r in t if t is not None else []:
        if int(r["id"]) == cid and supporting_match(r, rate, filt0=filt)[0]:
            out.append(dict(mjd=float(r["mjd_rec"]), ra=float(r["ra_rec"]), dec=float(r["dec_rec"])))
    return out, rate


def _sep_moved(a, b, rate):
    """Arcsec between sighting b and sighting a moved along `rate` to b's time."""
    dt = (b["mjd"] - a["mjd"]) * 24
    vra, vdec = rate or (0.0, 0.0)
    cd = np.cos(np.radians(a["dec"]))
    ra = a["ra"] + vra * dt / 3600 / cd
    dec = a["dec"] + vdec * dt / 3600
    return float(np.hypot(((ra - b["ra"] + 180) % 360 - 180) * cd, dec - b["dec"]) * 3600)


def seen_before(sights, rate, mem):
    """Label of a remembered object with a sighting on the same night where this lead would be then (moved along
    its own motion; MEM_ARCSEC + 2"/h of rate error), else None."""
    for label, old in mem:
        for a in sights:
            for b in old:
                dt_h = abs(a["mjd"] - b["mjd"]) * 24
                if dt_h <= 12 and _sep_moved(a, b, rate) <= MEM_ARCSEC + 2.0 * dt_h:
                    return label
    return None


def existing_draft(members):
    """trkSub of an ADES draft already made (or submitted) for the object these link members ('run#id') describe,
    by position (same night, moved along the lead's motion), else None (user, 2026-12-18: a re-searched field made
    second drafts of the same objects under new names). Two of the nights must agree (one, when there is only one to
    compare): a draft that shares a single sighting joined it to something else, which the new link no longer does (2027-01-01)."""
    from .names import parse_member
    mem, hits = [], {}
    for f in sorted(ADES_DIR.glob("*.psv")):
        sg = _ades_sightings_file(f)
        if sg:
            mem.append((f.name.split("_")[0], sg))
    for m in members:
        run, cid = parse_member(m)
        sights, rate = sightings(run, int(cid), None)
        for k, one in enumerate(mem):
            if seen_before(sights, rate, [one]):
                hits.setdefault(k, set()).add(int(sights[0]["mjd"]))
    for k, nights in hits.items():
        if len(nights) >= min(2, len(members), len({int(s["mjd"]) for s in mem[k][1]})):
            return mem[k][0]
    return None


def remember_entries(entries):
    """Persist what was alerted: call only AFTER the notification went out (a crash before that must not make the
    retried wrap-up think the lead was already alerted). An entry is the same as a remembered one only if it has
    the same label AND lies where that one would be (seen_before, with the lead's rate): after a re-search
    renumbers a run, run#5 can be another object, and that one is added as a new entry (the old one is kept).
    The same object again: sightings refreshed, and 'checked' can only go from False to True."""
    if not entries:
        return
    try:
        cur = json.loads(ALERTED.read_text()) if ALERTED.exists() else []
    except (OSError, ValueError):
        cur = []
    now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    for e in entries:
        old = next((c for c in cur if c.get("label") == e["label"]
                    and seen_before(e["sightings"], e.get("rate"), [(c["label"], c.get("sightings") or [])])), None)
        if old is None:
            cur.append(dict(label=e["label"], sightings=e["sightings"], checked=bool(e["checked"]), time=now))
        else:
            old.update(sightings=e["sightings"], checked=bool(old.get("checked", True) or e["checked"]), updated=now)
    ALERTED.parent.mkdir(parents=True, exist_ok=True)
    tmp = ALERTED.with_suffix(".tmp")
    tmp.write_text(json.dumps(cur, indent=0))
    tmp.replace(ALERTED)


def remember(sights, label, mem):
    if not sights:
        return
    mem.append((label, sights))
    try:
        cur = json.loads(ALERTED.read_text()) if ALERTED.exists() else []
    except (OSError, ValueError):
        cur = []
    cur.append(dict(label=label, sightings=sights, time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())))
    ALERTED.parent.mkdir(parents=True, exist_ok=True)
    tmp = ALERTED.with_suffix(".tmp")
    tmp.write_text(json.dumps(cur, indent=0))
    tmp.replace(ALERTED)


def _discovery_checked(run, info):
    """Leads whose own (first) night has an answer from JPL and the MPC, and nothing like them in it."""
    checks = info.get("mpc_check") or {}
    discovery_checked = set()
    checked_later = {int(i) for p in info.get("mpc_check_partial") or [] for i in p["ids"]}      # hunt/idcheck.py
    if (checks.get("jpl_ok") and checks.get("cnd_ok")) or checked_later:
        candidates = Table.read(RUNS / run / "candidates.ecsv")
        discovery_checked = {int(r["id"]) for r in candidates if _name(r, "mpc_dup") == "0"
                             and not _name(r, "jpl_possible")}
        if not (checks.get("jpl_ok") and checks.get("cnd_ok")):
            discovery_checked &= checked_later
        table = RUNS / run / "mpc_check.ecsv"       # no saved answer, or one about the wrong moment, is none (mpc.answered)
        from .mpc import answered
        discovery_checked &= answered(Table.read(table) if table.exists() else None)
    return discovery_checked


def summary(run, t, new):
    """What the follow-up showed, for the notifications: new pairs (fully checked or not), leads found again that
    turned out to be identified (validation), controls, and leads that got no follow-up image.
    push_checked / push_unchecked: the leads to push now (not alerted before at that level); `_memory`: what to
    remember once the push went out (remember_entries; holds positions, so never store it in run.json)."""
    out = dict(new_checked=[], new_unchecked=[], identified_again=[], controls=None, not_followed=[], taken=[],
               push_checked=[], push_unchecked=[], _memory=[])
    leads = {int(r["id"]) for fast in (True, False)
             for r, k in _leads(run, include_known=False, fast=fast, auto=True) if k == "lead"}
    if t is None:
        out["not_followed"] = sorted(leads)
        return out
    ours = own_reports(run)
    mem = _memory()
    rates = lead_rates(run)
    info = json.loads((RUNS / run / "run.json").read_text())
    night0, filt0 = info.get("night"), disc_filter(run)
    discovery_checked = _discovery_checked(run, info)
    complete_of = {cid: cid in discovery_checked and fully_checked(t, cid, nights, rates.get(cid), filt0)
                   for cid, nights in new.items()}
    # fully checked leads first: one object with two leads, one checked and one not, gets one (urgent) alert
    for cid, nights in sorted(new.items(), key=lambda kv: (not complete_of[kv[0]], kv[0])):
        if int(cid) not in leads:
            continue
        if int(cid) in ours:            # our own MPC report (still unpublished there): validation, not a discovery
            out["identified_again"].append(f"#{int(cid)} our report {ours[int(cid)]}")
            continue
        own = f"{run}#{int(cid)}"
        sights, rate = sightings(run, int(cid), t)
        hits = memory_hits(sights, rate, mem)
        if any(label == own and checked for label, checked in hits):
            out["new_checked"].append(int(cid))     # this very lead was alerted before (e.g. retried wrap-up)
            continue
        others = sorted({label for label, checked in hits if checked and label != own})
        if others:                      # same object as an earlier alert / our report, under another lead number
            out["identified_again"].append(f"#{int(cid)} same object as {others[0]}")
            continue
        complete = complete_of[cid]
        if complete:                    # first time fully checked: one urgent alert
            out["new_checked"].append(int(cid))
            out["push_checked"].append(int(cid))
        else:
            out["new_unchecked"].append(int(cid))
            if hits:                    # already told 'checks incomplete': daily summary only
                continue
            out["push_unchecked"].append(int(cid))
        if sights:
            mem.append((own, sights, complete))         # a second lead of the same object here: no second alert
            out["_memory"].append(dict(label=own, sightings=sights, checked=complete, rate=rate))
    for r in t:
        if r["kind"] != "lead" or int(r["id"]) in new or not np.isfinite(r["ra_rec"]) or str(r["night"]) == night0:
            continue                    # its own night in another filter: no second night, says nothing about identity
        verdict, why, _ = effective_verdict(r, t.colnames, rates.get(int(r["id"])), night0, filt0=filt0)
        if verdict == FAR:              # no real look: says nothing about identity either
            continue
        if verdict == "taken":          # conflict, needs a look (daily summary): never a discovery
            out["taken"].append(f"#{int(r['id'])} on {r['night']}: {why}")
            continue
        m = other_night_match(str(r["night"]), r["ccd"], float(r["ra_rec"]), float(r["dec_rec"]),
                              float(r["mjd_rec"]), rate=rates.get(int(r["id"])))
        dup = dup_of(r)
        who = (m[2].lower() if m and m[2] not in ("PASS", "UNCHECKED") else
               f"reported ({dup.split(',')[0]})" if dup not in (NO_DUP, NOT_CHECKED) else "")
        if who and (verdict == "recovered" or m):
            out["identified_again"].append(f"#{int(r['id'])} {who}")
    out["identified_again"] = sorted(set(out["identified_again"]))
    out["taken"] = sorted(set(out["taken"]))
    out["controls"] = control_score(t)
    out["not_followed"] = sorted(leads - {int(r["id"]) for r in t if r["kind"] == "lead" and str(r["night"]) != night0})
    return out


def control_score(t):
    """[recovered, measured] known objects, one per object (its brightest row; tables written before
    _one_control_each still hold the faint copies). 'off CCD' and 'too far apart' rows were not looked at and do
    not count."""
    k = t[(t["kind"] == "known") & (t["verdict"] != "off CCD")] if "kind" in t.colnames else t[:0]
    if len(k):                  # looks over too wide a gap were no real look either
        k = k[[not far_row(r, k.colnames) for r in k]]
    if not len(k):
        return None
    mag = np.asarray(k["mag_disc"], float) if "mag_disc" in k.colnames else np.zeros(len(k))
    best = {}
    for r, m in zip(k, mag):
        key = _object_key(_name(r, "known") or f"#{int(r['id'])}")
        if key not in best or m < best[key][0]:
            best[key] = (m, int(r["id"]))
    found = set()
    for key, (m, cid) in best.items():
        if any(r["verdict"] == "recovered" and has_control(r, k.colnames) for r in k if int(r["id"]) == cid):
            found.add(key)
    return [len(found), len(best)]


def _notify(run, rec, log):
    """Discoveries loudly (urgent only when every check answered), routine results quietly."""
    from . import autopilot as A
    cfg = A.config()
    nn = lambda ids: ", ".join(f"#{i}" for i in sorted(ids))
    push_checked = rec.get("push_checked", rec["new_checked"])
    push_unchecked = rec.get("push_unchecked", rec["new_unchecked"])
    sent, unsent = set(), []
    for cid in sorted(push_checked):     # one tappable message per lead (user, 2026-12-16)
        title, text, url = _lead_alert(run, int(cid), rec.get("new_two_night", {}).get(str(cid)), cfg)
        if A.notify(cfg, title, text, log, A.URGENT, click=url) is not False:
            sent.add(f"{run}#{int(cid)}")
        else:
            unsent.append(int(cid))
    if push_unchecked:
        if A.notify(cfg, "asteroid-hunt: object on two nights, checks incomplete",
                    f"{nn(push_unchecked)} found again. Identity checks are incomplete. Review in the dashboard.",
                    log, A.HIGH) is not False:
            sent |= {f"{run}#{int(cid)}" for cid in push_unchecked}
        else:
            unsent += [int(cid) for cid in push_unchecked]
    told = sorted(set(rec["new_unchecked"]) - set(push_unchecked))
    c = rec.get("controls")
    parts = [f"known controls found {c[0]}/{c[1]}" if c else "no known controls",
             f"seen on two nights again, identity checks still incomplete (told before): {nn(told)}" if told else "",
             f"identified on the other night (pipeline works): {'; '.join(rec['identified_again'])}"
             if rec["identified_again"] else "",
             f"no follow-up image for {nn(rec['not_followed'])}" if rec["not_followed"] else "",
             "conflict, needs a look (found spot belongs to another object, not counted): "
             + "; ".join(rec["taken"]) if rec.get("taken") else "",
             f"WARNING: {rec['failed_pieces']} piece(s) failed twice and were left out, so this result may be "
             "incomplete (Retry on the dashboard's Automation page)" if rec.get("failed_pieces") else "",
             f"WARNING: the phone message for {nn(unsent)} could NOT be sent (ntfy failed); not remembered, so the "
             "next wrap-up of this run sends it" if unsent else ""]
    A.digest(f"follow-up done: {run}: " + ". ".join(p for p in parts if p), "followup", log)   # routine: daily summary
    return sent


def _lead_alert(run, cid, other_nights, cfg):
    """(title, text, link) of the phone alert for a lead seen on two nights: plain words, no run name (it holds the
    field centre) and no position; the link opens the lead's own page on the public site (config `site_url`), which
    shows every sighting. Judge it there; J/K on the dashboard Review page."""
    from datetime import date
    from .export import _key
    day = lambda n: (lambda y, m, d: f"{d} {date(y, m, d).strftime('%b')} {y}")(*map(int, str(n)[:10].split("-")))
    info = json.loads((RUNS / run / "run.json").read_text())
    try:
        c = Table.read(RUNS / run / "candidates.ecsv")
        r = c[c["id"] == cid][0]
        mag, rate = float(r["mag"]) + float((info.get("photcal") or {}).get("dm") or 0), float(r["rate_arcsec_h"])
    except Exception:
        mag = rate = None
    what = "asteroid" if float(info.get("settings", {}).get("vmin_arcsec_h") or 0) >= 6 else "slow-moving object"
    others = " and ".join(day(n) for n in sorted(other_nights or [])) or "another night"
    text = (f"Lead #{cid} ({what} search, {day(info['night'])}, detector {info.get('ccdnum')}) was seen again on "
            f"{others}. Unmatched in checks so far."
            + (f" Magnitude {mag:.1f}, moving {rate:.0f}\u2033 per hour." if mag is not None else "")
            + " Tap to see every sighting. Looks like junk? Press J on it in the dashboard's Review page.")
    base = str(cfg.get("site_url") or "").rstrip("/")
    url = f"{base}/object.html?k={_key(run)}&id={cid}" if base else None
    return "Possible new asteroid: seen on two nights" if what == "asteroid" else \
        "Possible new distant object: seen on two nights", text, url


def _colour_images(run, t, ids, log):
    """Colour picture where a lead was found in g, r and i on the same night."""
    from . import colour as K
    out = []
    for cid in ids:
        for night in sorted({str(r["night"]) for r in t if int(r["id"]) == cid}):
            fs = {str(r["filter"]) for r in t if int(r["id"]) == cid and str(r["night"]) == night
                  and r["verdict"] == "recovered"}
            if {"g", "r", "i"} <= fs:
                try:
                    out.append(K.colour_image(run, cid, night=night, table=OUT, max_exp=AUTO_EXP, log=log)["image"])
                except Exception as e:
                    log(f"colour picture #{cid} {night}: {e!r}")
    return out


def needs_auto(rd):
    """A search run that should get the automatic follow-up (not done yet, identity check complete)."""
    if (rd / "ARCHIVED").exists() or "inj" in rd.name or "scram" in rd.name or not rd.name.startswith("decam_"):
        return False
    try:
        info = json.loads((rd / "run.json").read_text())
    except Exception:
        return False
    s = info.get("settings") or {}
    if info.get("followup_auto") or info.get("status") == "incomplete" or s.get("inject") or s.get("scramble"):
        return False
    mc = info.get("mpc_check")
    if not (rd / "mpc_check.ecsv").exists() or (mc and not (mc.get("jpl_ok") and mc.get("cnd_ok"))):
        return False
    try:
        return bool(_leads(rd.name, include_known=False, auto=True)
                    or _leads(rd.name, include_known=False, fast=False, auto=True))
    except Exception:
        return False
