"""Cross-CCD follow-up: look for a night's unknown asteroid leads on the OTHER nights of the same field, on whichever
CCD their predicted position falls (main-belt asteroids leave a 9'x18' CCD within a day, but usually land on another
CCD of the same pointing).

For each lead: predict the position at the middle of the other night (linear motion from the discovery night; the
search box grows with the time gap, see recover._tol_arcsec), find the CCD that contains it (documented NOIRLab HDU
search, decam.ccd_boxes), then run recover on that CCD with a template made from that night's own exposures (the
object moves several FWHM during the night, so it does not cancel itself out). Downloads happen first, the GPU lock is
taken only for the computation. Known asteroids of the run go along as controls: the method is only trusted if they
are recovered too.

Output: runs/<run>/recovery_followup.ecsv (one row per lead and night) and recovery/<id>_<night>_<filter>.png.
"""
import json
from pathlib import Path

import numpy as np
from astropy.table import Table, vstack
from astropy.time import Time

from . import decam as D
from . import recover as R

RUNS = Path("/data/runs")
MIN_RATE = 6.0             # "/h: asteroid leads only (TNO-speed leads stay on their CCD for days: plain recover)
OUT = "recovery_followup.ecsv"


def _leads(run, include_known=True, min_lh=0.0):
    c = Table.read(RUNS / run / "candidates.ecsv")
    s = lambda r, k: str(r[k]).strip() if k in c.colnames and str(r[k]) not in ("--", "None", "nan") else ""
    out = []
    for r in c:
        st = str(r["status"])
        if float(r["rate_arcsec_h"]) < MIN_RATE or float(r["lh"]) < min_lh:
            continue
        known = s(r, "known") or s(r, "jpl_match")
        if st in ("PASS", "UNCHECKED") and not known and not (s(r, "mpc_dup") not in ("", "0", "-1")):
            out.append((r, "lead"))
        elif include_known and st == "KNOWN" and known:
            out.append((r, "known"))
    return out


def plan(run, nights=None, days=2, include_known=True, min_lh=0.0, log=print):
    """[(night, filter, ccd, [ids], [kinds])] for the other nights of the field."""
    info = json.loads((RUNS / run / "run.json").read_text())
    disc = json.loads((RUNS / run / "exposures.json").read_text())
    filt = disc[0]["filter"]
    nights = nights or R._nights_around(info["night"], days)
    leads = _leads(run, include_known, min_lh)
    log(f"{run}: {sum(k == 'lead' for _, k in leads)} unknown asteroid leads, "
        f"{sum(k == 'known' for _, k in leads)} known asteroids as controls")
    groups = {}
    for night in nights:
        ex = [e for e in D.find_exposures(night, info.get("proposal"), info["ra"], info["dec"]) if e["filter"] == filt]
        if len(ex) < R.MIN_SELF_TEMPLATE:
            log(f"   {night}: {len(ex)} {filt} exposures of this field: skipped")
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
            g = groups.setdefault((night, filt, ccd), ([], []))
            g[0].append(int(r["id"]))
            g[1].append(kind)
    out = [(n, f, c, ids, kinds) for (n, f, c), (ids, kinds) in sorted(groups.items())]
    for n, f, c, ids, kinds in out:
        log(f"   {n} {f} CCD {c}: " + ", ".join(f"#{i}{'(known)' if k == 'known' else ''}" for i, k in zip(ids, kinds)))
    return out


def run_followup(run, nights=None, days=2, max_groups=6, max_exp=20, include_known=True, min_lh=0.0, log=print):
    """Plan, download, then recover each (night, CCD) group; one combined table."""
    from .gpulock import gpu_lock
    groups = plan(run, nights, days, include_known, min_lh, log)
    # unknown leads first; known-only groups are controls (kept if there is room)
    groups.sort(key=lambda g: -sum(k == "lead" for k in g[4]))
    if len(groups) > max_groups:
        log(f"   {len(groups)} CCD groups; doing the {max_groups} with the most leads (archive politeness)")
        groups = groups[:max_groups]
    kw = lambda n, c, ids: dict(ids=ids, nights=[n], ccd=c, log=log, max_exp=max_exp, own_template=True,
                                out_name=f"recovery_followup_{n}_c{c:02d}.ecsv")
    for n, f, c, ids, _ in groups:                 # downloads first, without the GPU lock
        R.recover(run, fetch_only=True, **kw(n, c, ids))
    tabs = []
    with gpu_lock(f"followup {run}", log):
        for n, f, c, ids, kinds in groups:
            t = R.recover(run, **kw(n, c, ids))
            if t is not None and len(t):
                t["ccd"] = c
                t["kind"] = [dict(zip(ids, kinds)).get(int(i), "") for i in t["id"]]
                tabs.append(t)
    if not tabs:
        log("follow-up: nothing measured")
        return None
    t = vstack(tabs, metadata_conflicts="silent")
    t.write(RUNS / run / OUT, overwrite=True)
    for kind in ("known", "lead"):
        s = t[t["kind"] == kind]
        if len(s):
            v = {x: int(np.sum(s["verdict"] == x)) for x in sorted(set(s["verdict"]))}
            log(f"follow-up {kind}s: {v}")
    return t
