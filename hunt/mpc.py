"""External identity checks for a run's candidates (queries only: nothing is ever submitted).

1. JPL Small-Body Identification API (sb_ident): every catalogued object (JPL SBDB, which carries the MPC's
   numbered and unnumbered orbits, updated daily) in the field at the run's mid time, seen from the run's
   station; numerically integrated positions ("two-pass"). An independent check next to SkyBoT. MPChecker
   itself has no API (its CGI form refuses scripted access), so this is the scriptable equivalent.
2. MPC Check Near-Duplicates API (CND): our per-epoch positions as obs80 records against all *published* MPC
   observations (<= 60 s, <= 5"). For archival data this answers "did someone already report detections
   from these same exposures?" - e.g. the survey team itself.

One request per service per run; no personal data in the requests (generic User-Agent). Results go to
mpc_check.ecsv and new columns in candidates.ecsv; passing candidates that match become KNOWN (sb_ident)
or REPORTED (CND).
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import requests
from astropy.coordinates import SkyCoord
from astropy.table import Table, vstack
from astropy.time import Time

RUNS = Path("/data/runs")
UA = {"User-Agent": "asteroid-hunt/0.1 (python-requests)"}
SB_IDENT = "https://ssd-api.jpl.nasa.gov/sb_ident.api"
CND = "https://data.minorplanetcenter.net/api/cnd"
CHECK = ("PASS", "UNCHECKED", "KNOWN", "REPORTED")
CACHE = Path("/data/mpc_cache")
CND_CHUNK = 100
CACHE_DAYS = 7          # identical queries (e.g. revets) reuse the answer; the catalogues change slowly


def _cached(kind, request, fetch):
    """JSON answer of an identical request made in the last CACHE_DAYS days, else fetch() and store it."""
    key = hashlib.sha1(json.dumps([kind, request], sort_keys=True).encode()).hexdigest()
    f = CACHE / f"{kind}_{key}.json"
    if f.exists() and time.time() - f.stat().st_mtime < CACHE_DAYS * 86400:
        return json.loads(f.read_text()), True
    j = fetch()
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".part")
    tmp.write_text(json.dumps(j))
    tmp.rename(f)
    return j, False


def _get(url, tries=3, **kw):
    """GET with retries on 5xx / connection errors only. A read timeout means the server is still busy
    computing our answer: retrying would just add load, so it is not retried (run mpc-check later)."""
    for k in range(tries):
        try:
            r = requests.get(url, headers=UA, timeout=(30, 400), **kw)
            if r.status_code in (500, 502, 503, 504) and k < tries - 1:
                time.sleep(20 * (k + 1))
                continue
            r.raise_for_status()
            return r
        except requests.Timeout:
            raise
        except requests.RequestException:
            if k == tries - 1:
                raise
            time.sleep(20 * (k + 1))


def _hms(x, decimals, wrap=None):
    """x >= 0 (hours or degrees) -> (a, b, 'ss.s..'), rounded ONCE to the shown precision so the seconds never read
    60 (2026-12-17: the MPC rejected 'Dec -01 24 60.00'). wrap=24 for RA (24h -> 0h)."""
    q = 10 ** decimals
    a, r = divmod(round(x * 3600 * q), 3600 * q)
    b, c = divmod(r, 60 * q)
    if wrap is not None:
        a %= wrap
    return a, b, f"{c / q:0{decimals + 3}.{decimals}f}"


def _sex(v, ra):
    """deg -> 'hh-mm-ss.ss' (RA) or 'dd-mm-ss.s' with 'M' for negative (Dec), as sb_ident wants."""
    if ra:
        h, m, s = _hms((float(v) % 360) / 15, 2, wrap=24)
        return f"{h:02d}-{m:02d}-{s}"
    dd, mm, ss = _hms(abs(float(v)), 1)
    return f"{'M' if v < 0 else ''}{dd:02d}-{mm:02d}-{ss}"


def sb_ident(ra_c, dec_c, hw_ra, hw_dec, mjd, mpc_code):
    t = Time(mjd, format="mjd").utc.strftime("%Y-%m-%d_%H:%M:%S")
    params = {"mpc-code": mpc_code, "obs-time": t, "fov-ra-center": _sex(ra_c, True),
              "fov-dec-center": _sex(dec_c, False), "fov-ra-hwidth": f"{hw_ra:.4f}",
              "fov-dec-hwidth": f"{hw_dec:.4f}", "two-pass": "true", "suppress-first-pass": "false",
              "mag-required": "false"}
    j, _ = _cached("sb_ident", params, lambda: _get(SB_IDENT, params=params).json())
    if "signature" in j and j["signature"].get("version") not in ("1.1", "1.2"):
        print(f"note: sb_ident API version {j['signature'].get('version')} (written for 1.1)")
    rows = []
    first = {r[0]: r for r in (j.get("data_first_pass") or [])}
    ff = j.get("fields_first") or []
    for r in (j.get("data_second_pass") or j.get("data_first_pass") or []):
        name = r[0]
        c = SkyCoord(r[1], r[2].replace("'", " ").replace('"', ""), unit=("hourangle", "deg"))
        err = np.nan
        if name in first and "Est. error RA (\")" in ff:
            fr = first[name]
            try:
                err = float(np.hypot(float(fr[ff.index("Est. error RA (\")")]),
                                     float(fr[ff.index("Est. error Dec (\")")])))
            except (ValueError, TypeError):
                pass
        try:
            v = float(r[6])
        except (ValueError, TypeError):
            v = np.nan
        fs = j.get("fields_second") or ff
        try:   # rates in arcsec/h (v1.1 labels them '"/h'); older docs said deg/s
            k = [i for i, f in enumerate(fs) if f.startswith("RA rate")][0]
            unit = 3600.0 * 3600.0 if "deg/s" in fs[k] else 1.0
            vra, vde = float(r[k]) * unit, float(r[k + 1]) * unit
        except (ValueError, TypeError, IndexError):
            vra = vde = np.nan
        rows.append(dict(name=name.strip(), ra=c.ra.deg, dec=c.dec.deg, V=v, err_arcsec=err, ra_rate=vra, dec_rate=vde))
    return rows, j.get("summary")


def obs80(desig, mjd, ra, dec, mag, band, code):
    """MPC 1992 80-column record (CCD)."""
    t = Time(mjd, format="mjd").utc
    day = t.datetime.day + (t.mjd % 1)
    date = f"{t.datetime.year:04d} {t.datetime.month:02d} {day:09.6f}"
    h, m, s = _hms((float(ra) % 360) / 15, 3, wrap=24)
    rs = f"{h:02d} {m:02d} {s}"
    dd, mm, ss = _hms(abs(float(dec)), 2)
    ds = f"{'-' if dec < 0 else '+'}{dd:02d} {mm:02d} {ss}"
    mg = f"{mag:4.1f} " if np.isfinite(mag) else "     "
    line = f"{'':5s}{desig[:7]:7s}  C{date:17s}{rs:12s}{ds:12s}{'':9s}{mg:5s}{band[:1]:1s}{'':6s}{code:3s}"
    assert len(line) == 80, (len(line), line)
    return line


def cnd_lines(lines, time_separation_s=60, angle_arcsec=5, log=print):
    """MPC duplicate check (CND) of MPC1992 lines, in small spaced chunks, cached: {line index: [designations of
    published observations within the time/angle window]}. Raises if the service fails."""
    out, hit_all = {}, True
    for k in range(0, len(lines), CND_CHUNK):
        body = {"obs": lines[k:k + CND_CHUNK], "time_separation_s": time_separation_s,
                "angle_separation_arcsec": angle_arcsec}

        def fetch():
            time.sleep(2 if k else 0)
            r = requests.get(CND, json=body, headers=UA, timeout=300)
            if not r.ok:
                raise requests.HTTPError(f"{r.status_code} {r.reason}: {r.text[:300]}")
            return r.json()
        j, hit = _cached("cnd", body, fetch)
        hit_all &= hit
        res = j.get("results", {})
        for i, ln in enumerate(body["obs"]):
            if ln not in res and ln.rstrip() not in res:
                raise ValueError("MPC duplicate response missing an observation")
            m = res.get(ln) or res.get(ln.rstrip()) or []
            if m:
                out[k + i] = sorted({d.get("obs80", "")[5:12].strip() or d.get("obs80", "")[:5].strip() for d in m})
    log(f"MPC CND: {len(lines)} positions checked; {len(out)} with published observations nearby"
        + (" (cached answer)" if hit_all else ""))
    return out


def _merge_partial(run, info, cands, out, jpl_ok, cnd_ok, log):
    """Write a check of chosen candidates into the run without touching any other row. Nothing is written unless
    both JPL and the MPC answered: a failed lookup leaves the candidates unchecked."""
    if not (jpl_ok and cnd_ok):
        log("!! JPL or the MPC did not answer: nothing written, the chosen candidates stay unchecked")
        return None
    cf, mf = run / "candidates.ecsv", run / "mpc_check.ecsv"
    mine = {int(r["id"]) for r in out}
    if mf.exists():
        old = Table.read(mf)
        keep = old[[int(r["id"]) not in mine for r in old]]
        merged = vstack([keep, out], metadata_conflicts="silent", join_type="outer")
        merged.meta = dict(old.meta)                 # the whole run's record stays as it was
    else:
        merged = out.copy()
        merged.meta = {}
    merged.meta.setdefault("partial_checks", [])
    merged.meta["partial_checks"] = list(merged.meta["partial_checks"]) + [
        dict(time=time.time(), ids=sorted(mine), tmid=out.meta["tmid"], n_jpl=out.meta["n_jpl"])]
    merged.sort("id")
    newly = []
    for col, dflt, dt in (("jpl_match", "", "U60"), ("jpl_possible", "", "U80"), ("mpc_dup", -1, None)):
        if col not in cands.colnames:
            cands[col] = [dflt] * len(cands)
        elif dt and cands[col].dtype.kind == "U" and cands[col].dtype.itemsize < np.dtype(dt).itemsize:
            cands[col] = cands[col].astype(dt)
    for col, dt in (("status", "U12"), ("known", "U60")):
        if col in cands.colnames and cands[col].dtype.kind == "U" and cands[col].dtype.itemsize < np.dtype(dt).itemsize:
            cands[col] = cands[col].astype(dt)
    by = {int(r["id"]): r for r in out}
    for i in range(len(cands)):
        r = by.get(int(cands["id"][i]))
        if r is None:
            continue
        cands["jpl_match"][i] = r["jpl_match"]
        cands["jpl_possible"][i] = r["jpl_possible"]
        cands["mpc_dup"][i] = r["mpc_dup"]
        if cands["status"][i] in ("PASS", "UNCHECKED"):
            if r["jpl_match"]:
                cands["status"][i] = "KNOWN"
                cands["known"][i] = r["jpl_match"]
                newly.append(f"#{r['id']}={r['jpl_match']}")
            elif r["mpc_dup"]:
                cands["status"][i] = "REPORTED"
                newly.append(f"#{r['id']} already reported ({r['mpc_dup_desig'] or 'MPC obs'})")
    merged.write(mf, overwrite=True)
    cands.write(cf, overwrite=True)
    info.setdefault("mpc_check_partial", []).append(dict(time=time.time(), ids=sorted(mine), jpl_ok=True,
                                                         cnd_ok=True, changed=newly))
    info["n_pass"] = int(sum(1 for s in cands["status"] if s in ("PASS", "UNCHECKED")))
    info["known_recovered"] = sorted({str(k) for k, s in zip(cands["known"], cands["status"])
                                      if s == "KNOWN" and str(k) not in ("", "--", "None")})
    (run / "run.json").write_text(json.dumps(info, indent=1, default=str))
    try:
        from . import sanity
        sanity.update(run, log=log)
    except Exception as e:      # flags are advisory; never let them break the check
        log(f"sanity flags failed: {e!r}")
    log(f"MPC/JPL check of chosen candidates {sorted(mine)}: newly identified: {', '.join(newly) or 'none'}")
    out.pprint(max_lines=20, max_width=200)
    return out


def check_run(run, max_cands=200, log=print, ids=None):
    """JPL + MPC identity check of a run's candidates (the max_cands strongest). ids: check ONLY these candidates
    (e.g. leads beyond the strongest 200, 2026-12-22): every other row of candidates.ecsv and mpc_check.ecsv stays
    as it is, run.json's 'mpc_check' record of the whole run is kept (the partial check is added under
    'mpc_check_partial'), and if JPL or the MPC does not answer nothing is written. Raises ValueError on an unknown
    id or one whose status can't be checked."""
    run = Path(run if str(run).startswith("/") else RUNS / run)
    info = json.loads((run / "run.json").read_text())
    st = info.get("settings", {})
    if st.get("inject") or st.get("scramble"):
        log("calibration run: nothing to check")
        return None
    cf = run / "candidates.ecsv"
    cands = Table.read(cf)
    if ids is not None:
        pos = {int(c): i for i, c in enumerate(cands["id"])}
        bad = [int(c) for c in ids if int(c) not in pos]
        if bad:
            raise ValueError(f"no such candidate(s) in {run.name}: {bad}")
        bad = [int(c) for c in ids if cands["status"][pos[int(c)]] not in CHECK]
        if bad:
            raise ValueError(f"candidate(s) {bad} have a status that is not checked ({', '.join(CHECK)} only)")
        return _check_selected(run, info, cands, sorted({pos[int(c)] for c in ids}), log, partial=True)
    sel, seen = [], set()
    for i in np.argsort(-np.asarray(cands["lh"], float)):     # strongest first
        if cands["status"][i] not in CHECK:
            continue
        kn = str(cands["known"][i]) if "known" in cands.colnames else ""
        if cands["status"][i] == "KNOWN" and kn not in ("", "--"):
            if kn in seen:        # fragments of an already identified object: one track per object is enough
                continue
            seen.add(kn)
        sel.append(int(i))
    sel = sorted(sel[:max_cands])
    return _check_selected(run, info, cands, sel, log)


def _check_selected(run, info, cands, sel, log, partial=False):
    cf = run / "candidates.ecsv"
    if not sel:
        log("no passing/known candidates to check")
        return None
    code = {"decam": "W84", "cfht": "568"}.get(info.get("survey"), "I41")
    band = "R" if info.get("survey") in ("decam", "cfht") else "r"
    tracks = {}
    for i in sel:
        cid = int(cands["id"][i])
        tracks[cid] = Table.read(run / "cands" / f"{cid:04d}_astrometry.csv")
    # ---- 1. JPL sb_ident at the mid time over the candidates' area
    mid = {cid: t[len(t) // 2] for cid, t in tracks.items()}
    tmid = float(np.median([r["mjd"] for r in mid.values()]))
    ras = np.array([r["ra"] for r in mid.values()])
    decs = np.array([r["dec"] for r in mid.values()])
    ra_c = float(np.degrees(np.arctan2(np.mean(np.sin(np.radians(ras))), np.mean(np.cos(np.radians(ras))))) % 360)
    dec_c = float(np.mean(decs))
    hw_ra = max(0.1, float(np.max(np.abs(((ras - ra_c + 180) % 360 - 180)))) + 0.05)
    hw_dec = max(0.1, float(np.max(np.abs(decs - dec_c))) + 0.05)
    jpl, jpl_ok = [], True
    try:
        jpl, summ = sb_ident(ra_c, dec_c, hw_ra, hw_dec, tmid, code)
        log(f"JPL sb_ident: {len(jpl)} catalogued objects within {hw_ra:.2f} x {hw_dec:.2f} deg (half-widths) "
            f"at MJD {tmid:.4f} from {code}")
    except Exception as e:
        jpl_ok = False
        log(f"JPL sb_ident failed: {e!r}")
    # ---- 2. MPC CND: every epoch of every candidate
    lines, owner = [], []
    for cid, t in tracks.items():
        mag = float(cands["mag"][list(cands["id"]).index(cid)])
        for r in t:
            lines.append(obs80(f"ah{cid:05d}", float(r["mjd"]), float(r["ra"]), float(r["dec"]), mag, band, code))
            owner.append(cid)
    cnd, cnd_ok = {}, bool(lines) and set(owner) == set(tracks)
    try:
        # in chunks: the API allows 10,000 records, but large GET bodies were refused (400) with ~500 records
        res, hit = {}, True
        for k in range(0, len(lines), CND_CHUNK):
            body = {"obs": lines[k:k + CND_CHUNK], "time_separation_s": 60, "angle_separation_arcsec": 5}

            def fetch():
                time.sleep(2 if k else 0)          # a few small requests, spaced
                r = requests.get(CND, json=body, headers=UA, timeout=300)
                if not r.ok:
                    raise requests.HTTPError(f"{r.status_code} {r.reason}: {r.text[:300]}")
                return r.json()
            j, h = _cached("cnd", body, fetch)
            hit &= h
            res.update(j.get("results", {}))
        for ln, cid in zip(lines, owner):
            if ln not in res and ln.rstrip() not in res:
                raise ValueError("MPC duplicate response missing an observation")
            m = res.get(ln) or res.get(ln.rstrip()) or []
            if m:
                cnd.setdefault(cid, []).extend(m)
        log(f"MPC CND: {len(lines)} positions checked against published observations; "
            f"{len(cnd)} candidates have near-duplicates" + (" (cached answer)" if hit else ""))
    except Exception as e:
        cnd_ok = False
        log(f"MPC CND failed: {e!r}")
    # ---- match
    rows = []
    for k, i in enumerate(sel):
        cid = int(cands["id"][i])
        t = tracks[cid]
        j = int(np.argmin(np.abs(t["mjd"] - tmid)))
        # candidate position at tmid (linear within the night)
        dt_h = (tmid - t["mjd"][j]) * 24
        rr, dd = float(cands["ra_rate"][i]) if "ra_rate" in cands.colnames else 0.0, \
            float(cands["dec_rate"][i]) if "dec_rate" in cands.colnames else 0.0
        pra = t["ra"][j] + rr * dt_h / 3600 / np.cos(np.radians(t["dec"][j]))
        pde = t["dec"][j] + dd * dt_h / 3600
        # identity needs position AND motion: main-belt asteroids near opposition all move alike. Positions are
        # sb_ident's numerically integrated second pass (its 'Est. error' columns describe the rough first pass,
        # not the orbit). Confident: <= 15"; 'possible': 15-60" with matching motion (no status change).
        best, poss = None, None
        crate = np.hypot(rr, dd)
        for o in jpl:
            sep = SkyCoord(pra, pde, unit="deg").separation(SkyCoord(o["ra"], o["dec"], unit="deg")).arcsec
            if np.isfinite(o["ra_rate"]) and crate > 0:
                dv = np.hypot(o["ra_rate"] - rr, o["dec_rate"] - dd)
                if dv > 0.15 * max(crate, 1.0) + 0.5:
                    continue
            if sep <= 15.0:
                if best is None or sep < best[1]:
                    best = (o, sep)
            elif sep <= 60.0 and (poss is None or sep < poss[1]):
                poss = (o, sep)
        dup = cnd.get(cid, [])
        dsig = sorted({d.get("obs80", "")[5:12].strip() or d.get("obs80", "")[:5].strip() for d in dup})
        rows.append(dict(id=cid, status=str(cands["status"][i]), known_skybot=str(cands["known"][i] or ""),
                         jpl_match=best[0]["name"] if best else "", jpl_sep_arcsec=round(best[1], 2) if best else np.nan,
                         jpl_V=best[0]["V"] if best else np.nan,
                         jpl_possible=f"{poss[0]['name']} ({poss[1]:.0f}\")" if poss and not best else "",
                         mpc_dup=len(dup),
                         mpc_dup_desig=",".join(d for d in dsig if d)[:120]))
    out = Table(rows=rows)
    out.meta.update(jpl_ok=jpl_ok, cnd_ok=cnd_ok, tmid=tmid, n_jpl=len(jpl), station=code)
    if partial:
        return _merge_partial(run, info, cands, out, jpl_ok, cnd_ok, log)
    out.write(run / "mpc_check.ecsv", overwrite=True)
    # annotate candidates.ecsv
    for col, dflt in (("jpl_match", ""), ("jpl_possible", ""), ("mpc_dup", -1)):   # -1 = not checked
        if col not in cands.colnames:
            cands[col] = [dflt] * len(cands)
    by = {r["id"]: r for r in rows}
    cands["jpl_match"] = cands["jpl_match"].astype("U60")
    cands["jpl_possible"] = cands["jpl_possible"].astype("U80")
    cands["status"] = cands["status"].astype("U12")
    cands["known"] = np.asarray([str(k) if str(k) not in ("--", "None") else "" for k in cands["known"]], dtype="U60")
    newly = []
    for i in range(len(cands)):
        r = by.get(int(cands["id"][i]))
        if not r:
            continue
        cands["jpl_match"][i] = r["jpl_match"]
        cands["jpl_possible"][i] = r["jpl_possible"]
        cands["mpc_dup"][i] = r["mpc_dup"]
        if cands["status"][i] in ("PASS", "UNCHECKED"):
            if r["jpl_match"]:
                cands["status"][i] = "KNOWN"
                cands["known"][i] = r["jpl_match"]
                newly.append(f"#{r['id']}={r['jpl_match']}")
            elif r["mpc_dup"]:
                cands["status"][i] = "REPORTED"
                newly.append(f"#{r['id']} already reported ({r['mpc_dup_desig'] or 'MPC obs'})")
    cands.write(cf, overwrite=True)
    info["mpc_check"] = dict(time=time.time(), jpl_ok=jpl_ok, cnd_ok=cnd_ok, n_jpl=len(jpl), changed=newly)
    info["n_pass"] = int(sum(1 for s in cands["status"] if s in ("PASS", "UNCHECKED")))
    info["known_recovered"] = sorted({str(k) for k, s in zip(cands["known"], cands["status"]) if s == "KNOWN" and str(k)})
    (run / "run.json").write_text(json.dumps(info, indent=1, default=str))
    try:
        from . import sanity
        sanity.update(run, log=log)
    except Exception as e:      # flags are advisory; never let them break the check
        log(f"sanity flags failed: {e!r}")
    n_new = sum(1 for r in rows if r["status"] in ("PASS", "UNCHECKED") and not r["jpl_match"] and not r["mpc_dup"])
    log(f"MPC/JPL check: {len(rows)} candidates checked; newly identified: {', '.join(newly) or 'none'}; "
        f"still unidentified passing candidates: {n_new}")
    out.pprint(max_lines=60, max_width=200)
    return out
