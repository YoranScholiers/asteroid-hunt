"""Orbit fits with Find_Orb (Bill Gray, projectpluto.com; built into the image as `fo`, offline, JPL DE440).

Two uses:
  fit(psv_texts)       one object's ADES PSV (e.g. the ah... drafts): `python -m hunt orbit <psv...>`
  link_orbits(table)   automatic, after `link`: every object seen on >= 2 nights gets a PRELIMINARY orbit from
                       its track fits (3 positions per night: start, middle, end of the fitted line). These are
                       not measured astrometry (that is `ades`, which needs the stacks); they are good to a few
                       tenths of an arcsec, enough to see what kind of object it is and where it was before/after.

Nothing leaves this computer. Orbits of unconfirmed objects are not published (they predict positions).
"""
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from astropy.table import Table

RUNS = Path("/data/runs")
ORBITS = Path("/data/links/orbits")
TRACK_RMS = 0.3          # arcsec, assumed uncertainty of a track-fit position

_HEADER = dict(version="2017", observatory={"mpcCode": "W84", "name": "Cerro Tololo-DECam"},
               submitter={"name": "asteroid-hunt pipeline"}, measurers=["asteroid-hunt pipeline"],
               telescope={"design": "Reflector", "aperture": "4.0", "detector": "CCD"})


def available():
    return shutil.which("fo") is not None


def fit(psv_texts, save=None, timeout=300):
    """Run Find_Orb on one object's observations (list of PSV texts, concatenated). Returns dict with the
    elements text and parsed values (a, e, i, q, H, U, residual, n_obs, arc), or None if no orbit."""
    fo = shutil.which("fo")
    if not fo:
        raise RuntimeError("Find_Orb ('fo') not found: rebuild the image (docker compose build)")
    with tempfile.TemporaryDirectory() as d:
        from .cli import combine_psv
        lines = combine_psv(psv_texts).splitlines()
        obs = Path(d) / "obs.psv"
        obs.write_text("\n".join(lines) + "\n")
        out = Path(d) / "out"
        out.mkdir()
        subprocess.run([fo, str(obs), "-O", str(out)], capture_output=True, text=True, timeout=timeout, cwd=d)
        el = out / "elements.txt"
        if not el.exists():
            return None
        text = el.read_text()
        if save:
            save = Path(save)
            save.mkdir(parents=True, exist_ok=True)
            for f in out.iterdir():
                shutil.copy(f, save / f.name)
    return dict(parse(text), text=text.split("# State vector")[0].rstrip())


def _num(pat, text):
    m = re.search(pat, text, re.M)
    return float(m.group(1)) if m else None


def _resid(text):
    m = re.search(r'mean residual\s+(\d*)"?(\.\d+)?', text)      # printed as 0".07 (arcsec)
    return float((m.group(1) or "0") + (m.group(2) or "")) if m else None


def parse(text):
    """The useful numbers from Find_Orb's elements.txt."""
    n = re.search(r"From (\d+) observations (.+?) \(([\d.]+) (hr|days?|d)\)", text)
    arc = None
    if n:
        arc = float(n.group(3)) / (24 if n.group(4) == "hr" else 1)
    return dict(a=_num(r"^a\s+([\d.]+)", text), e=_num(r"^e\s+([\d.]+)", text),
                i=_num(r"Incl\.\s+([\d.]+)", text), q=_num(r"^q\s+([\d.]+)", text),
                H=_num(r"\bH\s+([\d.]+)", text), U=_num(r"\bU\s+([\d.]+)", text),
                residual=_resid(text),
                n_obs=int(n.group(1)) if n else None, arc_days=arc)


def kind(o):
    """Rough plain-language class from a, q (only meaningful when the orbit is reasonably constrained)."""
    a, q = o.get("a"), o.get("q")
    if a is None:
        return ""
    if q is not None and q < 1.3:
        return "near-Earth"
    if a < 2.0:
        return "inner (Hungaria/Mars-crosser)"
    if a < 4.6:
        return "main belt" if a < 3.7 else "outer belt (Hilda)"
    if a < 5.5:
        return "Jupiter Trojan"
    if a < 30:
        return "Centaur"
    return "beyond Neptune"


def _track_points(run, cid):
    """Start, middle and end of a candidate's fitted track: (mjd, ra, dec)."""
    a = Table.read(RUNS / run / "cands" / f"{int(cid):04d}_astrometry.csv")
    idx = sorted({0, len(a) // 2, len(a) - 1})
    return [(float(a["mjd"][k]), float(a["ra"][k]), float(a["dec"][k])) for k in idx]


BANDS = {"g": "g", "r": "r", "i": "i", "z": "z", "Y": "y", "VR": "R"}    # Find_Orb only needs a rough band for H


def _band(run):
    try:
        ex = json.loads((RUNS / run / "exposures.json").read_text())
        return BANDS.get(str(ex[0].get("filter", "")).strip(), "")
    except (OSError, ValueError, IndexError, KeyError):
        return ""


STATIONS = {"decam": "W84", "cfht": "568"}       # MPC observatory codes (CFHT on Mauna Kea: 568)


def _station(run):
    try:
        return STATIONS.get(json.loads((RUNS / run / "run.json").read_text()).get("survey"), "W84")
    except (OSError, ValueError):
        return "W84"


def track_psv(members, tsub="link", mags=None):
    """PSV text (Find_Orb input only, never for submission) from the track fits of one linked object.
    members: (run, id) pairs; mags: {(run, id): magnitude} (for H)."""
    from .ades import _fmt_time, to_psv
    recs = []
    for run, cid in members:
        band, mag, stn = _band(run), (mags or {}).get((run, cid)), _station(run)
        for mjd, ra, dec in _track_points(run, cid):
            r = {"trkSub": tsub[:8], "mode": "CCD", "stn": stn, "obsTime": _fmt_time(mjd),
                 "ra": f"{ra:.6f}", "dec": f"{dec:.6f}", "rmsRA": f"{TRACK_RMS:.3f}",
                 "rmsDec": f"{TRACK_RMS:.3f}", "astCat": "Gaia2"}
            if band and mag is not None and np.isfinite(mag):
                r.update(mag=f"{mag:.2f}", band=band)
            recs.append(r)
    recs.sort(key=lambda r: r["obsTime"])
    hdr = _HEADER
    if recs and recs[0]["stn"] != "W84":          # Find_Orb input only: the header names the first station
        hdr = dict(_HEADER, observatory={"mpcCode": recs[0]["stn"], "name": "CFHT"},
                   telescope={"design": "Reflector", "aperture": "3.6", "detector": "CCD"})
    return to_psv(hdr, recs)


def link_orbits(t, log=print):
    """Preliminary orbit for every linked object seen on >= 2 nights. Adds columns to the links table
    (orbit_a, orbit_e, orbit_i, orbit_H, orbit_U, orbit_kind) and writes the full output per object to
    /data/links/orbits/<runs+ids>.txt plus a summary orbits.json."""
    for c, dt in (("orbit_a", float), ("orbit_e", float), ("orbit_i", float), ("orbit_H", float),
                  ("orbit_U", float), ("orbit_kind", "U40")):
        t[c] = np.full(len(t), np.nan if dt is float else "", dtype=dt)
    if not len(t) or "n_nights" not in t.colnames:
        return t
    if not available():
        log("Find_Orb not available: no orbits")
        return t
    ORBITS.mkdir(parents=True, exist_ok=True)
    summary = {}
    for g in sorted(set(t["link"][t["n_nights"] >= 2])):
        rows = t[t["link"] == g]
        members = sorted((str(r["run"]), int(r["id"])) for r in rows)
        key = "+".join(f"{r}#{i}" for r, i in members)
        name = re.sub(r"[^A-Za-z0-9_.#+-]", "_", key)[:200]
        try:
            mags = {(str(r["run"]), int(r["id"])): float(r["mag"]) for r in rows}
            o = fit([track_psv(members, tsub=f"l{g}", mags=mags)])
        except (OSError, subprocess.TimeoutExpired, KeyError, ValueError) as e:
            log(f"link {g}: orbit fit failed ({e})")
            continue
        if not o:
            log(f"link {g}: Find_Orb found no orbit")
            continue
        (ORBITS / f"{name}.txt").write_text(o["text"] + "\n")
        k = kind(o) + ("?" if (o.get("U") or 0) >= 9 else "")      # U >= 9: barely constrained
        m = t["link"] == g
        for c in ("a", "e", "i", "H", "U"):
            if o.get(c) is not None:
                t[f"orbit_{c}"][m] = o[c]
        t["orbit_kind"][m] = k
        summary[key] = {c: o.get(c) for c in ("a", "e", "i", "q", "H", "U", "residual", "n_obs", "arc_days")}
        summary[key].update(kind=k, known=str(rows["known"][0]), file=f"{name}.txt")
        f = lambda v, fmt: "?" if v is None else format(v, fmt)
        log(f"link {g}{' (' + str(rows['known'][0]) + ')' if rows['known'][0] else ''}: preliminary orbit "
            f"a {f(o['a'], '.2f')} AU, e {f(o['e'], '.2f')}, i {f(o['i'], '.1f')} deg, H {o['H']}, U {o['U']} -> {k}")
    (ORBITS / "orbits.json").write_text(json.dumps(summary, indent=1))
    return t
