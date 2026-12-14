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

import numpy as np
from astropy.table import Table, vstack
from astropy.time import Time

from . import decam as D
from . import recover as R

RUNS = Path("/data/runs")
MIN_RATE = 6.0             # "/h: asteroid leads (cross-CCD); slower leads stay on their CCD: plain recover
OUT = "recovery_followup.ecsv"
BROAD = ("g", "r", "i", "z", "Y", "VR")
AUTO_DAYS, WIDE_DAYS = 3, 7
AUTO_GROUPS, AUTO_EXP = 4, 20          # stage A cap per run: <= 80 CCD downloads
WIDE_GROUPS = 8                        # stage B cap per run (only for leads found again)
MATCH_ARCSEC = 5.0
MATCH_RATE = 3.0           # "/h: a real match also moves alike (chance neighbours on a busy CCD do not)
NOT_CHECKED = "?"


def _flagged(info):
    """Lead ids the sanity checks call artefacts (impossible motion)."""
    import re
    for f in info.get("flags") or []:
        if f.get("code") == "impossible_motion":
            return {int(x) for x in re.findall(r"#(\d+)", f.get("msg", "").split(")")[0])}
    return set()


def _leads(run, include_known=True, min_lh=0.0, ids=None, fast=True, auto=False):
    info = json.loads((RUNS / run / "run.json").read_text())
    c = Table.read(RUNS / run / "candidates.ecsv")
    s = lambda r, k: str(r[k]).strip() if k in c.colnames and str(r[k]) not in ("--", "None", "nan") else ""
    bad = _flagged(info) if auto else set()
    weak = auto and any(f.get("code") == "weak_candidates" for f in info.get("flags") or [])
    from .sanity import WEAK_LH
    out = []
    for r in c:
        st, cid, lh = str(r["status"]), int(r["id"]), float(r["lh"])
        rate = float(r["rate_arcsec_h"])
        if (rate >= MIN_RATE) != fast or lh < min_lh or (ids is not None and cid not in ids):
            continue
        known = s(r, "known") or s(r, "jpl_match")
        if st in ("PASS", "UNCHECKED") and not known and not (s(r, "mpc_dup") not in ("", "0", "-1")):
            if cid in bad or (weak and lh < WEAK_LH):
                continue
            out.append((r, "lead"))
        elif include_known and st == "KNOWN" and known:
            out.append((r, "known"))
    return out


def plan(run, nights=None, days=2, include_known=True, min_lh=0.0, filters=None, ids=None, auto=False, log=print):
    """[(night, filter, ccd, [ids], [kinds])] for the other nights of the field. filters: None = the discovery
    filter on the other nights; 'all' = also every other broad-band filter, on the discovery night too."""
    info = json.loads((RUNS / run / "run.json").read_text())
    disc = json.loads((RUNS / run / "exposures.json").read_text())
    filt = disc[0]["filter"]
    nights = list(nights or R._nights_around(info["night"], days))
    leads = _leads(run, include_known, min_lh, ids=ids, auto=auto)
    log(f"{run}: {sum(k == 'lead' for _, k in leads)} unknown asteroid leads, "
        f"{sum(k == 'known' for _, k in leads)} known asteroids as controls")
    if not any(k == "lead" for _, k in leads):
        return []
    allnights = list(dict.fromkeys([info["night"]] + nights)) if filters == "all" else nights
    groups = {}
    for night in allnights:
        exn = D.find_exposures(night, info.get("proposal"), info["ra"], info["dec"])
        fs = [f for f in BROAD if f != filt or night != info["night"]] if filters == "all" else [filt]
        for f in fs:
            ex = [e for e in exn if e["filter"] == f]
            if len(ex) < R.MIN_SELF_TEMPLATE:
                if ex or f == filt:
                    log(f"   {night}: {len(ex)} {f} exposures of this field: skipped")
                continue
            mid = ex[len(ex) // 2]
            boxes = D.ccd_boxes(mid)
            mjd = float(np.median([Time(e["date"]).mjd for e in ex]))
            for r, kind in leads:
                dth = (mjd - float(r["mjd_mid"])) * 24
                dec = float(r["dec_mid"]) + float(r["dec_rate"]) * dth / 3600
                ra = float(r["ra_mid"]) + float(r["ra_rate"]) * dth / 3600 / np.cos(np.radians(float(r["dec_mid"])))
                tol = R._tol_arcsec(float(r["rate_arcsec_h"]), dth / 24)
                ccd = D.ccd_at(boxes, ra % 360, dec, margin_arcsec=min(tol, 60))
                if ccd is None:
                    continue
                g = groups.setdefault((night, f, ccd), ([], []))
                g[0].append(int(r["id"]))
                g[1].append(kind)
    out = [(n, f, c, ids_, kinds) for (n, f, c), (ids_, kinds) in sorted(groups.items())]
    for n, f, c, ids_, kinds in out:
        log(f"   {n} {f} CCD {c}: " + ", ".join(f"#{i}{'(known)' if k == 'known' else ''}"
                                             for i, k in zip(ids_, kinds)))
    return out


def _merge(run, t):
    """Add/replace rows (id, night, filter) in recovery_followup.ecsv."""
    p = RUNS / run / OUT
    if p.exists():
        old = Table.read(p)
        if "filter" in old.colnames:
            key = lambda r: (int(r["id"]), str(r["night"]), str(r["filter"]))
            new = {key(r) for r in t}
            keep = [i for i, r in enumerate(old) if key(r) not in new]
            if keep:
                t = vstack([old[keep], t], metadata_conflicts="silent", join_type="outer")
    t.write(p, overwrite=True)
    return t


def run_followup(run, nights=None, days=2, max_groups=6, max_exp=20, include_known=True, min_lh=0.0, log=print,
                 filters=None, ids=None, auto=False):
    """Plan, download, then recover each (night, filter, CCD) group; merged into recovery_followup.ecsv."""
    from .gpulock import gpu_lock
    info = json.loads((RUNS / run / "run.json").read_text())
    groups = plan(run, nights, days, include_known, min_lh, filters, ids, auto, log)
    if not groups:
        log("follow-up: no leads to look for")
        return None
    filt = json.loads((RUNS / run / "exposures.json").read_text())[0]["filter"]
    # most leads first; then the discovery filter (confirmation) before other filters (colour), nearest night first
    gap = lambda n: abs(Time(n).mjd - Time(info["night"]).mjd)
    groups.sort(key=lambda g: (-sum(k == "lead" for k in g[4]), g[1] != filt, gap(g[0])))
    if len(groups) > max_groups:
        log(f"   {len(groups)} CCD groups; doing the {max_groups} with the most leads (archive politeness)")
        groups = groups[:max_groups]
    kw = lambda n, f, c, ids_: dict(ids=ids_, only=[(n, f)], ccd=c, log=log, max_exp=max_exp, own_template=True,
                                    out_name=f"recovery_followup_{n}_{f}_c{c:02d}.ecsv")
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
    for d in sorted(RUNS.glob(f"decam_{night}_*_c{int(ccd):02d}*")) if ccd else []:
        if (d / "ARCHIVED").exists() or "inj" in d.name or "scram" in d.name or not (d / "candidates.ecsv").exists():
            continue
        try:
            c = Table.read(d / "candidates.ecsv")
        except Exception:
            continue
        if not {"mjd_mid", "ra_mid", "dec_mid", "ra_rate", "dec_rate"} <= set(c.colnames) or not len(c):
            continue
        dth = (mjd - np.asarray(c["mjd_mid"], float)) * 24
        cd = np.asarray(c["dec_mid"], float) + np.asarray(c["dec_rate"], float) * dth / 3600
        cr = np.asarray(c["ra_mid"], float) + np.asarray(c["ra_rate"], float) * dth / 3600 / np.cos(np.radians(cd))
        sep = np.hypot((cr - ra) * np.cos(np.radians(dec)), cd - dec) * 3600
        if rate is not None:
            dv = np.hypot(np.asarray(c["ra_rate"], float) - rate[0], np.asarray(c["dec_rate"], float) - rate[1])
            sep = np.where(dv < tol_rate, sep, np.inf)
        k = int(np.argmin(sep))
        if sep[k] < tol_arcsec:
            return d.name, int(c["id"][k]), str(c["status"][k])
    return None


def lead_rates(run):
    """id -> (ra_rate, dec_rate) "/h of a run's candidates."""
    c = Table.read(RUNS / run / "candidates.ecsv")
    return {int(r["id"]): (float(r["ra_rate"]), float(r["dec_rate"])) for r in c}


def mpc_other_night(run, t, log=print):
    """MPC duplicate check (CND) of leads found again, at their other-night positions: one position per exposure of
    that night in that filter (reporters use start or middle times; the CND window is at most 60 s). Column `mpc_dup_other`:
    designations, '' = none found, '?' = not checked."""
    from . import mpc as M
    info = json.loads((RUNS / run / "run.json").read_text())
    c = Table.read(RUNS / run / "candidates.ecsv")
    if "mpc_dup_other" not in t.colnames:
        t["mpc_dup_other"] = np.array([NOT_CHECKED] * len(t), dtype="U60")
    rows = [k for k, r in enumerate(t) if r["kind"] == "lead" and r["verdict"] == "recovered"
            and np.isfinite(r["ra_rec"]) and str(r["mpc_dup_other"]) == NOT_CHECKED]
    if not rows:
        return t
    lines, who = [], []
    for k in rows:
        r = t[k]
        cc = c[c["id"] == r["id"]][0]
        ex = [e for e in D.find_exposures(str(r["night"]), info.get("proposal"), info["ra"], info["dec"])
              if e["filter"] == r["filter"]]
        for e in ex:
            m = Time(e["date"]).mjd + float(e["exptime"]) / 2 / 86400
            dth = (m - float(r["mjd_rec"])) * 24
            dec = float(r["dec_rec"]) + float(cc["dec_rate"]) * dth / 3600
            ra = float(r["ra_rec"]) + float(cc["ra_rate"]) * dth / 3600 / np.cos(np.radians(dec))
            mag = float(r["mag_cal"]) if np.isfinite(r["mag_cal"]) else float(r["mag"])
            lines.append(M.obs80(f"ah{int(r['id']):05d}", m, ra, dec, mag, str(r["filter"])[:1], "W84"))
            who.append(k)
    try:
        dups = M.cnd_lines(lines, time_separation_s=60, log=log)   # MPC CND allows <= 60 s
    except Exception as e:
        log(f"MPC check at the other-night positions failed: {e!r}")
        return t
    for k in rows:
        t["mpc_dup_other"][k] = ""
    for i, desig in dups.items():
        k = who[i]
        cur = set(filter(None, str(t["mpc_dup_other"][k]).split(",")))
        t["mpc_dup_other"][k] = ",".join(sorted(cur | set(desig)))[:60]
    return t


# ------------------------------------------------------------------ automatic two-stage follow-up
def new_two_night(t, rates=None):
    """Lead id -> nights where it was found again and not identified (own search there, MPC duplicate check)."""
    out = {}
    rates = rates or {}
    for r in t:
        if r["kind"] != "lead" or r["verdict"] not in ("recovered", "inconclusive"):
            continue
        m = other_night_match(str(r["night"]), r["ccd"], float(r["ra_rec"]), float(r["dec_rec"]),
                              float(r["mjd_rec"]), rate=rates.get(int(r["id"]))) if np.isfinite(r["ra_rec"]) else None
        if r["verdict"] == "inconclusive" and not m:
            continue        # a weak bump counts only if that night's own search found the object there (as the site)
        if m and m[2] not in ("PASS", "UNCHECKED"):
            continue        # that night's search identified it (known / reported by others)
        if "mpc_dup_other" in t.colnames and str(r["mpc_dup_other"]) not in ("", NOT_CHECKED):
            continue
        out.setdefault(int(r["id"]), []).append(str(r["night"]))
    return out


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
        rec["slow"] = dict(ids=slow, recovered=sorted({int(r["id"]) for r in ts if r["verdict"] == "recovered"})
                           if ts is not None and len(ts) else [])
    # stage A: asteroid leads, discovery filter, nights within +-AUTO_DAYS
    t = run_followup(run, days=AUTO_DAYS, max_groups=AUTO_GROUPS, max_exp=AUTO_EXP, auto=True, log=log)
    found = []
    if t is not None:
        t = mpc_other_night(run, t, log)
        t.write(rd / OUT, overwrite=True)
        found = sorted(new_two_night(t, lead_rates(run)))
        rec["stage_a"] = dict(found_again_unknown=found)
    # stage B: those leads only, more nights and every filter
    if found:
        log(f"stage B for leads found again and unknown: {found}")
        tb = run_followup(run, days=WIDE_DAYS, max_groups=WIDE_GROUPS, max_exp=AUTO_EXP, filters="all", ids=found,
                          include_known=False, auto=True, log=log)
        if tb is not None:
            t = mpc_other_night(run, tb, log)
            t.write(rd / OUT, overwrite=True)
        rec["stage_b"] = dict(ids=found)
        rec["colour_images"] = _colour_images(run, t, found, log)
    new = new_two_night(t, lead_rates(run)) if t is not None else {}
    rec["new_two_night"] = {str(k): sorted(set(v)) for k, v in new.items()}
    info = json.loads((rd / "run.json").read_text())        # re-read: recover/sanity may have written it
    info["followup_auto"] = rec
    (rd / "run.json").write_text(json.dumps(info, indent=1, default=str))
    log(f"auto follow-up of {run}: " + (f"seen on two nights and unknown: {sorted(new)}" if new else
                                        "no new two-night objects"))
    if notify and new:
        from . import autopilot as A
        A.notify(A.config(), "asteroid-hunt: new object on two nights?",
                 f"{run}: lead(s) {', '.join('#%d' % k for k in sorted(new))} found again on "
                 f"{', '.join(sorted({n for v in new.values() for n in v}))}, in no catalogue (JPL/MPC). "
                 f"See the night page on the site ('2 nights · new?').", log)
    return rec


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
                    out.append(K.colour_image(run, cid, night=night, table=OUT, log=log)["image"])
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
