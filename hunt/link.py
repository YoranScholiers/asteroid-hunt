"""Link candidates of different nights: the same object seen in two (or more) single-night runs.

A single night gives position + rate. The mean rate of two nights, with the Earth's rotation taken out (`misfit`), says how
far an object moves between them to ~2 arcsec a day; the tolerance leaves room for badly measured rates. Fast movers are
only linked over short gaps where chance coincidences stay rare. A link is a strong sign that a candidate is real. Every object seen on >= 2 nights then gets a
preliminary Find_Orb orbit automatically (hunt/orbit.py: link_orbits).
"""
import json
from pathlib import Path

import numpy as np
from astropy.table import Table, vstack

from .names import asteroid_key
from .provenance import generation

RUNS = Path("/data/runs")
LINKS = Path("/data/links")
GOOD = {"PASS", "UNCHECKED", "KNOWN", "REPORTED"}


def _from_astrometry(run, cid):
    a = Table.read(run / "cands" / f"{cid:04d}_astrometry.csv")
    i = len(a) // 2
    dt_h = (a["mjd"][-1] - a["mjd"][0]) * 24
    dra = ((a["ra"][-1] - a["ra"][0] + 180) % 360 - 180) * np.cos(np.radians(a["dec"][i])) * 3600 / dt_h
    return float(a["mjd"][i]), float(dra), float((a["dec"][-1] - a["dec"][0]) * 3600 / dt_h)


def load_candidates(runs=None, lh_low=8.0, surveys=("decam", "cfht")):      # CFHT since 2026-12-15
    """Candidates of real (not injection/scramble) runs. 'primary' = passed the cuts (or known);
    'secondary' = below the cuts but lh >= lh_low: allowed as the other half of a link."""
    tabs = []
    dirs = [RUNS / r if not str(r).startswith("/") else Path(r) for r in runs] if runs else sorted(RUNS.iterdir())
    for d in dirs:
        rj, cf = d / "run.json", d / "candidates.ecsv"
        if not (rj.exists() and cf.exists()):
            continue
        if not runs and (d / "ARCHIVED").exists():
            continue        # prototypes / validation copies: never linked automatically (user, 2026-12-15)
        info = json.loads(rj.read_text())
        st = info.get("settings", {})
        if st.get("inject") or st.get("scramble") or (surveys and info.get("survey", "ztf") not in surveys):
            continue
        fingerprint = generation(d)
        t = Table.read(cf)
        if len(t) == 0:
            continue
        keep = np.array([(s in GOOD) or (s == "low" and lh >= lh_low) for s, lh in zip(t["status"], t["lh"])])
        t = t[keep]
        if len(t) == 0:
            continue
        if "mjd_mid" not in t.colnames:      # runs vetted before these columns existed
            vals = [_from_astrometry(d, int(c)) for c in t["id"]]
            t["mjd_mid"] = [v[0] for v in vals]
            t["ra_rate"] = [v[1] for v in vals]
            t["dec_rate"] = [v[2] for v in vals]
        t["known"] = [str(k) if k is not None and str(k) not in ("--", "None") else "" for k in t["known"]]
        t["run"] = d.name
        t["generation"] = fingerprint
        t["night"] = info.get("night", "")
        t["primary"] = [s in GOOD for s in t["status"]]
        tabs.append(t[["run", "generation", "night", "id", "status", "known", "primary", "lh", "mag", "mjd_mid", "ra_mid",
                       "dec_mid", "ra_rate", "dec_rate"]])
    return vstack(tabs) if tabs else Table()


def rotation(cands):
    """What the Earth's rotation does to each candidate if it were 1 AU away: shift (arcsec east, north) and speed
    (arcsec/h). An object at D AU has 1/D of it: seen = from the Earth's centre - shift/D, the same for the speed."""
    from astropy import units as u
    from astropy.time import Time

    from . import cfht, decam
    P, V = np.zeros((len(cands), 2)), np.zeros((len(cands), 2))
    is_cfht = np.array([str(r).startswith("cfht") for r in cands["run"]])
    for where, rows in ((lambda: decam.CTIO, ~is_cfht), (cfht._location, is_cfht)):
        if not rows.any():
            continue
        loc = where()
        p, v = loc.get_gcrs_posvel(Time(np.asarray(cands["mjd_mid"], float)[rows], format="mjd"))
        ra, de = (np.radians(np.asarray(cands[c], float)[rows]) for c in ("ra_mid", "dec_mid"))
        for out, xyz in ((P, p.xyz.to_value(u.au)), (V, v.xyz.to_value(u.au / u.h))):
            out[rows, 0] = xyz[1] * np.cos(ra) - xyz[0] * np.sin(ra)
            out[rows, 1] = xyz[2] * np.cos(de) - np.sin(de) * (xyz[0] * np.cos(ra) + xyz[1] * np.sin(ra))
    k = np.degrees(1) * 3600
    return P * k, V * k


def misfit(cands, i, j, rot):
    """(arcsec, 1/distance in 1/AU) for lead i and each lead of j: how far they are from being one object. Between the
    nights it moves at the mean of the two speeds (exact when its speed changes evenly). Speeds are measured from a turning
    Earth, which makes up to ~2"/h of difference (40" a day): 1/distance sets how much, and is the one number fitted
    (0 up to what its speed allows)."""
    (P, V), j = rot, np.atleast_1d(j)
    c = {n: np.asarray(cands[n], float) for n in ("mjd_mid", "ra_mid", "dec_mid", "ra_rate", "dec_rate")}
    h = ((c["mjd_mid"][j] - c["mjd_mid"][i]) * 24)[:, None]
    move = np.stack([((c["ra_mid"][j] - c["ra_mid"][i] + 180) % 360 - 180)
                     * np.cos(np.radians(0.5 * (c["dec_mid"][i] + c["dec_mid"][j]))), c["dec_mid"][j] - c["dec_mid"][i]], 1) * 3600
    v = 0.5 * np.stack([c["ra_rate"][i] + c["ra_rate"][j], c["dec_rate"][i] + c["dec_rate"][j]], 1)
    a, b = move - v * h, P[j] - P[i] - 0.5 * (V[i] + V[j]) * h
    w = np.clip(-(a * b).sum(1) / np.maximum((b * b).sum(1), 1e-9), 0, np.minimum(1.5, 0.05 + np.hypot(*v.T) / 15))
    return np.hypot(*(a + w[:, None] * b).T), w


def link(cands, min_gap_d=0.5, max_gap_slow_d=10.0, max_gap_fast_d=3.0, fast=6.0, base_tol=5.0,
         lin_frac=0.03, quad_frac=0.01, rate_frac=None, rate_abs=0.5, max_dmag=1.5,
         method="rotation", rot_base=3.0, rot_rate=0.6, rot_rate_weak=0.15, names_differ=False, score=True):
    """Pairs (i, j) of candidates on different nights consistent with one object.
    method 'straight' (until 2027-01-01): i moves on in a straight line at its own speed;
    tol (arcsec) = base_tol + lin_frac*V*dt + quad_frac*V*dt^2, V in arcsec/day (curvature allowance).
    method 'rotation' (default): the mean speed of both nights, with the Earth's rotation taken out (`misfit`);
    tol = rot_base + rot_rate (arcsec/h, how well a night's speed is known) * hours, rot_rate_weak when one of the two is
    below the cuts. Two different asteroid names are never linked, unless names_differ. score: the best match counts speed
    and brightness too, not only the place. rate_frac: 0.05 (straight: 0.1). Tests: scripts/link_ab.py."""
    if len(cands) == 0:
        return []
    t = np.asarray(cands["mjd_mid"], float)
    ra = np.radians(np.asarray(cands["ra_mid"], float))
    de = np.radians(np.asarray(cands["dec_mid"], float))
    vra = np.asarray(cands["ra_rate"], float)
    vde = np.asarray(cands["dec_rate"], float)
    v = np.hypot(vra, vde)                     # arcsec/h
    mag = np.asarray(cands["mag"], float)
    prim = np.asarray(cands["primary"], bool)
    run = np.asarray(cands["run"])
    _, run_no = np.unique(run, return_inverse=True)
    known = np.array([asteroid_key(k) for k in cands["known"]] if "known" in cands.colnames else [""] * len(cands))
    turning = method == "rotation"
    rate_frac = rate_frac or (0.05 if turning else 0.1)
    if turning:
        rot = rotation(cands)
        plain = {n: np.asarray(cands[n], float) for n in ("mjd_mid", "ra_mid", "dec_mid", "ra_rate", "dec_rate")}
    order = np.argsort(t, kind="stable")
    ts, longest = t[order], max(max_gap_slow_d, max_gap_fast_d)
    pairs = []
    for i in np.nonzero(prim)[0]:
        near = order[np.searchsorted(ts, t[i] - longest):np.searchsorted(ts, t[i] + longest, "right")]
        dt = t[near] - t[i]
        vmean = 0.5 * (v[near] + v[i])
        max_gap = np.where(vmean > fast, max_gap_fast_d, max_gap_slow_d)
        dmag = np.abs(np.nan_to_num(mag[near] - mag[i], nan=0.0))
        drate = np.hypot(vra[near] - vra[i], vde[near] - vde[i])
        rate_tol = rate_frac * vmean * np.maximum(1.0, np.abs(dt)) + rate_abs
        ok = (np.abs(dt) >= min_gap_d) & (np.abs(dt) <= max_gap) & (run_no[near] != run_no[i]) & (dmag <= max_dmag) & (drate <= rate_tol)
        ok &= ~prim[near] | (near > i)          # each primary-primary pair once
        if turning and not names_differ and known[i]:
            ok &= (known[near] == "") | (known[near] == known[i])
        j, dt, vmean = near[ok], dt[ok], vmean[ok]
        if not len(j):
            continue
        h = dt * 24
        if turning:
            sep = misfit(plain, i, j, rot)[0]
            tol = rot_base + np.where(prim[j], rot_rate, rot_rate_weak) * np.abs(h)
        else:
            # predict i at t_j (small-angle tangent offsets are fine at these separations)
            pra = ra[i] + np.radians(vra[i] * h / 3600) / np.cos(de[i])
            pde = de[i] + np.radians(vde[i] * h / 3600)
            sep = np.degrees(np.arccos(np.clip(np.sin(pde) * np.sin(de[j]) + np.cos(pde) * np.cos(de[j])
                                               * np.cos(pra - ra[j]), -1, 1))) * 3600
            V = vmean * 24
            tol = base_tol + lin_frac * V * np.abs(dt) + quad_frac * V * dt ** 2
        bad = sep / tol
        if turning and score:
            bad = np.sqrt(bad ** 2 + (drate[ok] / rate_tol[ok]) ** 2 + (dmag[ok] / max_dmag) ** 2)
        for m in np.nonzero(sep <= tol)[0]:
            pairs.append(dict(i=int(i), j=int(j[m]), dt_d=float(dt[m]), sep_arcsec=float(sep[m]), tol_arcsec=float(tol[m]), bad=float(bad[m])))
    pairs = mutual_best(pairs, run)
    for p in pairs:
        del p["bad"]
    return pairs


def mutual_best(pairs, run):
    """Main-belt asteroids near opposition all move alike, so several can fit within tolerance. Keep a pair
    only if each is the other's best match (smallest sep/tol, or 'bad') among the candidates of the other run."""
    best = {}
    for k, p in enumerate(pairs):
        q = p.get("bad", p["sep_arcsec"] / p["tol_arcsec"])
        for a, b in ((p["i"], p["j"]), (p["j"], p["i"])):
            key = (a, run[b])
            if key not in best or q < best[key][0]:
                best[key] = (q, k)
    keep = [p for k, p in enumerate(pairs)
            if best[(p["i"], run[p["j"]])][1] == k and best[(p["j"], run[p["i"]])][1] == k]
    for p in keep:
        p["ambiguous"] = sum(1 for o in pairs if o is not p and (o["i"] == p["i"] or o["j"] == p["i"])) > 0
    return keep


def chains(n, pairs):
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for p in pairs:
        parent[find(p["i"])] = find(p["j"])
    groups = {}
    for p in pairs:
        groups.setdefault(find(p["i"]), set()).update((p["i"], p["j"]))
    return [sorted(g) for g in groups.values()]


def run_link(runs=None, lh_low=8.0, out=None, log=print, orbits=True, **kw):
    from .locks import named          # jobs run side by side: one writer of /data/links at a time
    with named("links", "link", log):
        return _run_link(runs, lh_low, out, log, orbits, **kw)


def _run_link(runs=None, lh_low=8.0, out=None, log=print, orbits=True, **kw):
    cands = load_candidates(runs, lh_low=lh_low)
    if len(cands) == 0:
        log("no candidates to link")
        return None
    nights = sorted(set(cands["night"]))
    log(f"{len(cands)} candidates ({int(np.sum(cands['primary']))} passing/known) from "
        f"{len(set(cands['run']))} runs on {len(nights)} nights")
    pairs = link(cands, **kw)
    groups = chains(len(cands), pairs)
    rows = []
    for g_id, g in enumerate(sorted(groups, key=lambda g: -len({cands['night'][k] for k in g})), 1):
        names = sorted({asteroid_key(cands["known"][k]): cands["known"][k] for k in g if cands["known"][k]}.values())
        for k in g:
            c = cands[k]
            rows.append(dict(link=g_id, n_nights=len({cands["night"][m] for m in g}), known=",".join(names),
                             run=c["run"], id=int(c["id"]), status=c["status"], night=c["night"],
                             generation=c["generation"],
                             mjd=float(c["mjd_mid"]), ra=float(c["ra_mid"]), dec=float(c["dec_mid"]),
                             ra_rate=float(c["ra_rate"]), dec_rate=float(c["dec_rate"]), mag=float(c["mag"]),
                             lh=float(c["lh"]),
                             ambiguous=any(p["ambiguous"] for p in pairs if k in (p["i"], p["j"]))))
    LINKS.mkdir(parents=True, exist_ok=True)
    out = Path(out or LINKS / "links.ecsv")
    t = Table(rows=rows) if rows else Table(names=("link", "n_nights"), dtype=(int, int))
    if rows and orbits:
        from . import orbit
        t = orbit.link_orbits(t, log=log)
    t.meta["pairs"] = pairs
    t.meta["method"] = kw.get("method", "rotation")
    t.write(out, overwrite=True)
    n_new = len([g for g in groups if not any(cands["known"][k] for k in g)])
    log(f"{len(pairs)} pairs -> {len(groups)} linked objects ({n_new} without a known-object match) -> {out}")
    if rows:
        t.pprint(max_lines=60, max_width=220)
    return t
