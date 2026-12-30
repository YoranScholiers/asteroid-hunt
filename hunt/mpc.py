"""External identity checks for a run's candidates (queries only: nothing is ever submitted).

1. JPL Small-Body Identification API (sb_ident): every catalogued object (JPL SBDB, which carries the MPC's
   numbered and unnumbered orbits, updated daily) in the field at the run's mid time, seen from the run's
   station; numerically integrated positions ("two-pass"). An independent check next to SkyBoT. MPChecker
   itself has no API (its CGI form refuses scripted access), so this is the scriptable equivalent.
2. MPC Check Near-Duplicates API (CND): our per-epoch positions as obs80 records against all *published* MPC
   observations (<= 60 s, <= 5"). For archival data this answers "did someone already report detections
   from these same exposures?" - e.g. the survey team itself.

One request per service per run; no personal data in the requests (JPL gets the project page as contact). Results go to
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

from . import locks
from .provenance import generation

RUNS = Path("/data/runs")
UA = {"User-Agent": "asteroid-hunt/0.1 (python-requests)"}
# JPL asks automated programs for a contact (user, 2026-12-29: the project's public page, for JPL only)
UA_JPL = {"User-Agent": "asteroid-hunt/0.1 (+https://github.com/YoranScholiers/asteroid-hunt)"}
SB_IDENT = "https://ssd-api.jpl.nasa.gov/sb_ident.api"
CND = "https://data.minorplanetcenter.net/api/cnd"
CHECK = ("PASS", "UNCHECKED", "KNOWN", "REPORTED")
CACHE = Path("/data/mpc_cache")
CND_CHUNK = 100
CND_REACH_S = 55         # one question covers images this far on either side (the MPC looks within 60 s)
CACHE_DAYS = 7          # identical queries (e.g. revets) reuse the answer; the catalogues change slowly


def _cache_file(kind, request):
    return CACHE / f"{kind}_{hashlib.sha1(json.dumps([kind, request], sort_keys=True).encode()).hexdigest()}.json"


def _cached(kind, request, fetch):
    """JSON answer of an identical request made in the last CACHE_DAYS days, else fetch() and store it."""
    f = _cache_file(kind, request)
    if f.exists() and time.time() - f.stat().st_mtime < CACHE_DAYS * 86400:
        return json.loads(f.read_text()), True
    j = fetch()
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".part")
    tmp.write_text(json.dumps(j))
    tmp.rename(f)
    return j, False


def _get(url, tries=3, headers=UA, **kw):
    """GET with retries on 5xx / connection errors only. A read timeout means the server is still busy
    computing our answer: retrying would just add load, so it is not retried (run mpc-check later)."""
    for k in range(tries):
        try:
            r = requests.get(url, headers=headers, timeout=(30, 400), **kw)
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


def _get_jpl(params):
    """One sb_ident request. JPL's fair-use rules: one request at a time (over all our jobs) and no repeated retries."""
    with locks.named("jpl", "sb_ident"):
        return _get(SB_IDENT, tries=2, headers=UA_JPL, params=params)


def _ask_cnd(body):
    """One question about published observations; one at a time over all our jobs."""
    with locks.named("mpc", "published observations"):
        return requests.get(CND, json=body, headers=UA, timeout=300)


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


# JPL (sb_ident documentation): dates more than ten years back can time out; split such a request with filters and put
# the answers together. The parts leave nothing out: comets + numbered + unnumbered asteroids, then by orbit size.
# Measured on our 2013-2016 nights (2026-12-29): ~10 s per 1000 objects of JPL's first pass, no answer ever after 300 s;
# all (un)numbered asteroids (~30,000) timed out in 33 of 59 tries, one of three sizes (~10,000) in 6 of 75.
OLD_DAYS = 3650
_KINDS = ({"sb-kind": "a", "sb-ns": "n"}, {"sb-kind": "a", "sb-ns": "u"}, {"sb-kind": "c"})
_between = lambda lo, hi: '{"AND":["a|GE|%s","a|LT|%s"]}' % (lo, hi)                       # noqa: E731
_SIZES = ('{"OR":["a|LT|2.5","a|ND"]}', _between(2.5, 2.8), '{"AND":["a|GE|2.8"]}')
_FINER = {_SIZES[0]: ('{"OR":["a|LT|2.3","a|ND"]}', _between(2.3, 2.4), _between(2.4, 2.5)),
          _SIZES[1]: (_between(2.5, 2.6), _between(2.6, 2.7), _between(2.7, 2.8)),
          _SIZES[2]: (_between(2.8, 3.0), _between(3.0, 3.13), '{"AND":["a|GE|3.13"]}')}


def _narrower(params):
    """The same question in smaller parts, or [] when it can't be split further."""
    if "sb-kind" not in params:
        return [dict(params, **k) for k in _KINDS]
    if params["sb-kind"] == "a":
        sizes = _FINER.get(params["sb-cdata"], ()) if "sb-cdata" in params else _SIZES
        return [dict(params, **{"sb-cdata": c}) for c in sizes]
    return []


def _ask_jpl(params, split=False):
    """List of sb_ident answers that together cover the question. A question that timed out before is asked in smaller
    parts the next time; parts that were answered come from the cache, so every try gets further. split (old dates):
    start with the three sizes."""
    f, parts = _cache_file("sb_ident", params), _narrower(params)
    fresh = f.exists() and time.time() - f.stat().st_mtime < CACHE_DAYS * 86400
    slow = f.with_name("slow_" + f.name)
    if parts and not fresh and (split or slow.exists()):
        return [j for p in parts for j in _ask_jpl(p, split and "sb-cdata" not in p)]
    try:
        return [_cached("sb_ident", params, lambda: _get_jpl(params).json())[0]]
    except requests.Timeout:
        CACHE.mkdir(parents=True, exist_ok=True)
        slow.touch()
        raise


def sb_ident(ra_c, dec_c, hw_ra, hw_dec, mjd, mpc_code):
    t = Time(mjd, format="mjd").utc.strftime("%Y-%m-%d_%H:%M:%S")
    params = {"mpc-code": mpc_code, "obs-time": t, "fov-ra-center": _sex(ra_c, True),
              "fov-dec-center": _sex(dec_c, False), "fov-ra-hwidth": f"{hw_ra:.4f}",
              "fov-dec-hwidth": f"{hw_dec:.4f}", "two-pass": "true", "suppress-first-pass": "false",
              "mag-required": "false"}
    answers = _ask_jpl(params, split=Time.now().mjd - mjd > OLD_DAYS)
    rows = {r["name"]: r for j in answers for r in _objects(j)}
    return list(rows.values()), answers[0].get("summary")


def _objects(j):
    """The catalogued objects in one sb_ident answer."""
    if "signature" in j and j["signature"].get("version") not in ("1.1", "1.2"):
        print(f"note: sb_ident API version {j['signature'].get('version')} (written for 1.1)")
    # Only the second pass has real positions. The first pass is a rough pick of a few thousand objects, good to a few
    # DEGREES (its 'Est. error' columns, ~15000"); 'n_second_pass': 0 = no catalogued object in this field.
    second = j.get("data_second_pass") or []
    if not second and j.get("data_first_pass") and int(j.get("n_second_pass", -1)) != 0:
        raise ValueError("JPL sb_ident gave only its rough first pass: not usable to identify anything")
    rows = []
    for r in second:
        name = r[0]
        c = SkyCoord(r[1], r[2].replace("'", " ").replace('"', ""), unit=("hourangle", "deg"))
        try:
            v = float(r[6])
        except (ValueError, TypeError):
            v = np.nan
        fs = j.get("fields_second") or j.get("fields_first") or []
        try:   # rates in arcsec/h (v1.1 labels them '"/h'); older docs said deg/s
            k = [i for i, f in enumerate(fs) if f.startswith("RA rate")][0]
            unit = 3600.0 * 3600.0 if "deg/s" in fs[k] else 1.0
            vra, vde = float(r[k]) * unit, float(r[k + 1]) * unit
        except (ValueError, TypeError, IndexError):
            vra = vde = np.nan
        rows.append(dict(name=name.strip(), ra=c.ra.deg, dec=c.dec.deg, V=v, ra_rate=vra, dec_rate=vde))
    return rows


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
            r = _ask_cnd(body)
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


def unanswered(cands, checks):
    """Ids of the leads (PASS/UNCHECKED) that don't have an answer from both JPL and the MPC yet, strongest first.
    cands: candidates.ecsv; checks: mpc_check.ecsv, or None."""
    done = answered(checks)
    dup = cands["mpc_dup"] if "mpc_dup" in cands.colnames else None
    out = []
    for i in np.argsort(-np.asarray(cands["lh"], float), kind="stable"):
        if cands["status"][i] not in ("PASS", "UNCHECKED"):
            continue
        cid = int(cands["id"][i])
        # a new search or revet rewrites candidates.ecsv without this column: an older mpc_check.ecsv says nothing then
        never = dup is None or np.ma.is_masked(dup[i]) or str(dup[i]) in ("", "--", "-1")
        if never or cid not in done:
            out.append(cid)
    return out


def answered(checks):
    """Ids in mpc_check.ecsv that got an answer from both services: every row when the check of the whole run
    succeeded (tables from before that was recorded count as such), else only those checked by name later.
    Tables marked `wrong_times` (scripts/mpc_wrong_times.py): the MPC was asked about moments without an image, so only the
    checks made since then count."""
    if checks is None:
        return set()
    if checks.meta.get("wrong_times"):
        return {int(i) for p in checks.meta.get("partial_checks", []) if p.get("image_times") for i in p["ids"]}
    if checks.meta.get("jpl_ok", True) and checks.meta.get("cnd_ok", True) and checks.meta.get("whole_run", True):
        return {int(i) for i in checks["id"]}
    return {int(i) for p in checks.meta.get("partial_checks", []) for i in p["ids"]}


def _replace(table, path):
    """Write a table so that nobody ever reads half of it."""
    tmp = path.with_name(path.name + ".part")
    table.write(tmp, format="ascii.ecsv", overwrite=True)
    tmp.replace(path)


def image_times(run):
    """Middle (MJD) of every image a search used, sorted; empty when the list can't be read. DECam lists hold the middle,
    CFHT lists the start of the exposure."""
    try:
        images = json.loads((Path(run) / "exposures.json").read_text())
        t = Time([e["date"].rstrip("Z") for e in images]).mjd if images else np.zeros(0)
        late = [0 if str(e.get("name", "")).startswith("c4d") else float(e.get("exptime") or 0) / 2 / 86400 for e in images]
        return np.sort(t + np.asarray(late, float))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return np.zeros(0)


def image_positions(run, track):
    """([(mjd, ra, dec)] to ask the MPC about, right), for one track (cands/NNNN_astrometry.csv: one row per epoch). The MPC
    compares within 60 s, and reports carry the middle of ONE image. An epoch of several images added together lies between
    images: until 2026-12-30 nothing could match there. Such a track is asked about so that EVERY image it covers is
    within 60 s of a question. right = False: grouped or not can't be told (no list of images), the epochs are used."""
    t = np.asarray(track["mjd"], float)
    ra, dec = np.degrees(np.unwrap(np.radians(np.asarray(track["ra"], float)))), np.asarray(track["dec"], float)
    own = [(float(m), float(a) % 360, float(d)) for m, a, d in zip(t, ra, dec)]
    images = image_times(run)
    if not len(images):
        return own, False
    if len(t) < 2:
        return own, True
    gap = np.median(np.diff(t)) / 2                     # the first and last epoch also hold images just outside t
    images = images[(images >= t[0] - gap) & (images <= t[-1] + gap)]
    if not len(images):                                 # a list of other images
        return own, False
    off = np.abs(t[:, None] - images[None]) * 86400
    keep = own if off.min(axis=1).max() <= 5 else []    # epochs that are images themselves (one image, or the middle of three)
    left = images[off.min(axis=0) > 60] if keep else images              # images no question reaches yet, e.g. the noisy ones
    m, k = [], 0
    while k < len(left):
        n = int(np.searchsorted(left, left[k] + 2 * CND_REACH_S / 86400, side="right"))
        m.append((left[k] + left[n - 1]) / 2)
        k = n
    m = np.array(m)

    def at(v):                                          # along the track; straight on beyond its ends
        out = np.interp(m, t, v)
        for k, j, side in ((0, 1, m < t[0]), (-1, -2, m > t[-1])):
            out[side] = v[k] + (v[k] - v[j]) / (t[k] - t[j]) * (m[side] - t[k])
        return out
    return sorted(keep + [(float(a), float(b) % 360, float(c)) for a, b, c in zip(m, at(ra), at(dec))]), True


def _merge_partial(run, gen, out, jpl_ok, cnd_ok, log):
    """Write a check of chosen candidates into the run without touching any other row. Nothing is written unless
    both JPL and the MPC answered: a failed lookup leaves the candidates unchecked."""
    if not (jpl_ok and cnd_ok):
        log("!! JPL or the MPC did not answer: nothing written, the chosen candidates stay unchecked")
        return None
    cf, mf = run / "candidates.ecsv", run / "mpc_check.ecsv"
    # the lookups can take minutes: write into the run as it is NOW, and not at all if it was searched again meanwhile
    if generation(run) != gen:
        log("!! the run was searched again meanwhile: nothing written")
        return None
    info, cands = json.loads((run / "run.json").read_text()), Table.read(cf)
    mine = {int(r["id"]) for r in out}
    if mf.exists():
        old = Table.read(mf)
        keep = old[[int(r["id"]) not in mine for r in old]]
        merged = vstack([keep, out], metadata_conflicts="silent", join_type="outer")
        merged.meta = dict(old.meta)                 # the whole run's record stays as it was
    else:
        merged = out.copy()
        merged.meta = dict(whole_run=False)          # only the ids under partial_checks were checked
    merged.meta.setdefault("partial_checks", [])
    merged.meta["partial_checks"] = list(merged.meta["partial_checks"]) + [
        dict(time=time.time(), ids=sorted(mine), tmid=out.meta["tmid"], n_jpl=out.meta["n_jpl"],
             image_times=bool(out.meta.get("image_times")))]
    merged.sort("id")
    newly = []
    for col, dflt, dt in (("jpl_match", "", "U60"), ("jpl_possible", "", "U80"), ("mpc_dup", -1, None)):
        if col not in cands.colnames:
            cands[col] = np.full(len(cands), dflt, dtype=dt)       # wide enough: a list of "" keeps one letter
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
    _replace(merged, mf)
    _replace(cands, cf)
    info.setdefault("mpc_check_partial", []).append(dict(time=time.time(), ids=sorted(mine), jpl_ok=True,
                                                         cnd_ok=True, changed=newly))
    mc = info.get("mpc_check")
    if not (mc or {}).get("jpl_ok") or not mc.get("cnd_ok"):
        if not unanswered(cands, merged):             # the last open lead of a run whose own check had failed
            info["mpc_check"] = dict(mc or {}, time=time.time(), jpl_ok=True, cnd_ok=True, completed_later=True,
                                     n_jpl=out.meta["n_jpl"], changed=(mc or {}).get("changed", []) + newly)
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


def check_run(run, max_cands=200, log=print, ids=None, outcome=None):
    """JPL + MPC identity check of a run's candidates (the max_cands strongest). ids: check ONLY these candidates
    (e.g. leads beyond the strongest 200, 2026-12-22): every other row of candidates.ecsv and mpc_check.ecsv stays
    as it is, run.json's 'mpc_check' record of the whole run is kept (the partial check is added under
    'mpc_check_partial'), and if JPL or the MPC does not answer nothing is written. Raises ValueError on an unknown
    id or one whose status can't be checked. outcome: a dict that gets jpl_ok and cnd_ok (which service answered)."""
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
        return _check_selected(run, info, cands, sorted({pos[int(c)] for c in ids}), log, partial=True,
                               outcome=outcome)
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
    return _check_selected(run, info, cands, sel, log, outcome=outcome)


def _save_whole(run, gen, out, rows, jpl_ok, cnd_ok, log, since):
    """Write the check of a whole run; the names it gave, or None when nothing was written."""
    # the lookups take minutes: write into the run as it is NOW, and not at all if it was searched again meanwhile
    if generation(run) != gen:
        log("!! the run was searched again meanwhile: nothing written")
        return None
    cf = run / "candidates.ecsv"
    info, cands = json.loads((run / "run.json").read_text()), Table.read(cf)
    mf = run / "mpc_check.ecsv"
    if mf.exists():
        if Table.read(mf).meta.get("wrong_times") and not out.meta.get("image_times"):
            out.meta["wrong_times"] = True              # asked again, but still not at the right times
        # leads checked by name while this check was running: keep their answers
        old = Table.read(mf)
        parts = [p for p in old.meta.get("partial_checks", []) if p["time"] >= since]
        if not (jpl_ok and cnd_ok):                     # this check got no answer, theirs did
            rows = [r for r in rows if not any(int(r["id"]) in p["ids"] for p in parts)]
            out = out[np.isin(np.asarray(out["id"]), [r["id"] for r in rows])]
        mine = {int(r["id"]) for r in out}
        keep = old[[int(r["id"]) not in mine and any(int(r["id"]) in p["ids"] for p in parts) for r in old]]
        if len(keep):
            meta = dict(out.meta, partial_checks=parts)
            out = vstack([out, keep], metadata_conflicts="silent", join_type="outer")
            out.meta = meta
            out.sort("id")
    _replace(out, mf)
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
    _replace(cands, cf)
    info["mpc_check"] = dict(time=time.time(), jpl_ok=jpl_ok, cnd_ok=cnd_ok, n_jpl=out.meta["n_jpl"], changed=newly)
    info["n_pass"] = int(sum(1 for s in cands["status"] if s in ("PASS", "UNCHECKED")))
    info["known_recovered"] = sorted({str(k) for k, s in zip(cands["known"], cands["status"]) if s == "KNOWN" and str(k)})
    (run / "run.json").write_text(json.dumps(info, indent=1, default=str))
    return newly


def _check_selected(run, info, cands, sel, log, partial=False, outcome=None):
    gen, since = generation(run), time.time()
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
    if partial and all(k in cands.colnames for k in ("mjd_mid", "ra_mid", "dec_mid")):
        # ask about the whole run's field, so that every batch of its leads uses one and the same JPL answer
        every = cands[np.isin(np.asarray(cands["status"]).astype(str), CHECK)]
        tmid = float(np.median(every["mjd_mid"]))
        ras, decs = np.asarray(every["ra_mid"], float), np.asarray(every["dec_mid"], float)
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
    lines, owner, times_right = [], [], True
    for cid, t in tracks.items():
        mag = float(cands["mag"][list(cands["id"]).index(cid)])
        places, right = image_positions(run, t)
        times_right &= right
        for m, ra, dec in places:
            lines.append(obs80(f"ah{cid:05d}", m, ra, dec, mag, band, code))
            owner.append(cid)
    cnd, cnd_ok = {}, bool(lines) and set(owner) == set(tracks)
    try:
        # in chunks: the API allows 10,000 records, but large GET bodies were refused (400) with ~500 records
        res, hit = {}, True
        for k in range(0, len(lines), CND_CHUNK):
            body = {"obs": lines[k:k + CND_CHUNK], "time_separation_s": 60, "angle_separation_arcsec": 5}

            def fetch():
                time.sleep(2 if k else 0)          # a few small requests, spaced
                r = _ask_cnd(body)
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
    if outcome is not None:
        outcome.update(jpl_ok=jpl_ok, cnd_ok=cnd_ok)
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
        # sb_ident's numerically integrated second pass. Confident: <= 15";
        # 'possible': 15-60" with matching motion (no status change).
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
    out.meta.update(image_times=times_right, jpl_ok=jpl_ok, cnd_ok=cnd_ok, tmid=tmid, n_jpl=len(jpl), station=code)
    if partial:
        with locks.named("mpcsave", run.name):      # read, merge, write: two checks of one run must not undo each other's
            return _merge_partial(run, gen, out, jpl_ok, cnd_ok, log)
    with locks.named("mpcsave", run.name):
        newly = _save_whole(run, gen, out, rows, jpl_ok, cnd_ok, log, since)
    if newly is None:
        return None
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
