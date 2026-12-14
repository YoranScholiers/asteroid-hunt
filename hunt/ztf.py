"""ZTF archive access via IRSA IBE: metadata queries, planning, cached parallel downloads."""
import contextlib
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from astropy import units as u
from astropy.coordinates import GeocentricTrueEcliptic, SkyCoord, get_sun
from astropy.table import Table
from astropy.time import Time

IBE_SEARCH = "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci"
IBE_DATA = "https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci"
COLUMNS = "field,ccdid,qid,obsjd,ra,dec,seeing,maglimit,filefracday,imgtypecode,filtercode,infobits"
CACHE = Path("/data/ztf")
_session = requests.Session()
_session.headers["User-Agent"] = "asteroid-hunt/0.1 (python-requests)"

# ---------------------------------------------------------------- polite access
# IRSA publishes no numeric limits, so we impose conservative ones ourselves, centrally,
# for every request this process makes (search, downloads, batch prefetch):
MAX_CONNECTIONS = 2          # concurrent requests
MIN_INTERVAL_S = 0.5         # >= 0.5 s between request starts (<= 2 requests/s)
OUTAGE_AFTER = 3             # consecutive server-side failures -> treat as outage
OUTAGE_PAUSE_S = 600         # pause everything 10 min, then probe once
OUTAGE_GIVE_UP_S = 3 * 3600  # stop trying after 3 h of continuous outage

import threading as _th

_slots = _th.BoundedSemaphore(MAX_CONNECTIONS)
_lock = _th.Lock()
_state = {"last": 0.0, "fails": 0, "outage_since": None, "requests": 0, "bytes": 0}


class IrsaOutage(RuntimeError):
    pass


def usage():
    return dict(requests=_state["requests"], megabytes=round(_state["bytes"] / 1e6, 1))


def _server_error(r):
    if r.status_code in (429, 500, 502, 503, 504):
        return True
    # IRSA sometimes returns 200 with an error page (e.g. backend database unreachable)
    head = r.content[:600]
    return r.status_code == 200 and (b"could not connect" in head or b"UsageFault" in head)


def _get(url, params=None, timeout=300, tries=6):
    """The only function that talks to IRSA. The 'irsa' lock keeps the limits across processes."""
    from .locks import named
    with named("irsa", "IRSA request"):
        return _get1(url, params, timeout, tries)


def _get1(url, params=None, timeout=300, tries=6):
    """Rate-limited, concurrency-limited, outage-aware."""
    for k in range(tries):
        # outage breaker: while in outage, everyone waits; one probe per pause
        while True:
            with _lock:
                since = _state["outage_since"]
            if since is None:
                break
            if time.time() - since > OUTAGE_GIVE_UP_S:
                raise IrsaOutage(f"IRSA unavailable for > {OUTAGE_GIVE_UP_S / 3600:.0f} h; giving up")
            time.sleep(OUTAGE_PAUSE_S)
            with _lock:
                if _state["outage_since"] is not None:
                    _state["fails"] = OUTAGE_AFTER - 1   # allow one probe through
                    _state["outage_since"] = None
                    break
        with _slots:
            with _lock:
                wait = _state["last"] + MIN_INTERVAL_S - time.time()
                _state["last"] = max(time.time(), _state["last"] + MIN_INTERVAL_S)
            if wait > 0:
                time.sleep(wait)
            try:
                r = _session.get(url, params=params, timeout=timeout)
                ok = not _server_error(r)
            except (requests.ConnectionError, requests.Timeout):
                r, ok = None, False
            with _lock:
                _state["requests"] += 1
                if r is not None:
                    _state["bytes"] += len(r.content)
                if ok:
                    _state["fails"] = 0
                else:
                    _state["fails"] += 1
                    if _state["fails"] >= OUTAGE_AFTER and _state["outage_since"] is None:
                        _state["outage_since"] = time.time()
                        print(f"IRSA looks unavailable ({_state['fails']} consecutive failures): pausing all "
                              f"requests for {OUTAGE_PAUSE_S // 60} min", flush=True)
        if ok:
            return r
        if k < tries - 1:
            time.sleep(min(120, 5 * 2 ** k) * (0.5 + random.random()))
    if r is None:
        raise requests.ConnectionError(f"no response from {url}")
    return r


def query(where, pos=None, timeout=900, use_cache=True):
    """Query IBE image metadata. `where` is an SQL fragment; `pos`='ra,dec' optional.
    Successful responses are cached on disk (archive metadata for past dates doesn't change)."""
    import hashlib
    params = {"ct": "csv", "WHERE": where, "columns": COLUMNS}
    if pos:
        params["POS"] = pos
    qfile = CACHE / "queries" / (hashlib.sha1(repr(sorted(params.items())).encode()).hexdigest() + ".csv")
    if use_cache and qfile.exists():
        return _parse(qfile.read_text())
    r = _get(IBE_SEARCH, params, timeout=timeout)
    if not r.text.startswith(COLUMNS.split(",")[0]):
        raise RuntimeError(f"IRSA query failed; response starts: {r.text[:300]!r}")
    qfile.parent.mkdir(parents=True, exist_ok=True)
    qfile.write_text(r.text)
    return _parse(r.text)


def _parse(text):
    if text.count("\n") < 2:
        return Table(names=COLUMNS.split(","))
    t = Table.read(text, format="ascii.csv")
    t.sort("obsjd")
    return t


def opposition_box(date, half_ra=20.0, half_dec=12.0):
    """RA/Dec box around the opposition point (anti-Sun on the ecliptic) on `date`."""
    t = Time(date)
    sun = get_sun(t).transform_to(GeocentricTrueEcliptic(equinox=t))
    opp = SkyCoord(lon=sun.lon + 180 * u.deg, lat=0 * u.deg, frame=GeocentricTrueEcliptic(equinox=t)).icrs
    ra, dec = opp.ra.deg, opp.dec.deg
    return (ra - half_ra) % 360, (ra + half_ra) % 360, max(-30, dec - half_dec), min(90, dec + half_dec)


def region_where(ra1, ra2, dec1, dec2, jd0, jd1, filt="zr"):
    ra_clause = f"ra>{ra1} AND ra<{ra2}" if ra1 < ra2 else f"(ra>{ra1} OR ra<{ra2})"
    return (f"obsjd>{jd0} AND obsjd<{jd1} AND filtercode='{filt}' AND {ra_clause} "
            f"AND dec>{dec1} AND dec<{dec2} AND infobits=0")


def plan(meta, mode, min_epochs=10, min_nights=4, max_seeing=3.5):
    """Rank search units from an image-metadata table.

    tno: unit = (field, ccd, qid) over the whole window; wants many epochs on several nights.
    mba: unit = (field, ccd, qid, night); wants many exposures in one night.
    """
    m = meta[meta["seeing"] < max_seeing]
    night = np.floor(m["obsjd"] - 0.5).astype(int)
    keys = [(f, c, q) if mode == "tno" else (f, c, q, n)
            for f, c, q, n in zip(m["field"], m["ccdid"], m["qid"], night)]
    rows = {}
    for i, k in enumerate(keys):
        rows.setdefault(k, []).append(i)
    out = []
    for k, idx in rows.items():
        sub = m[idx]
        n_ep = len(np.unique(np.round(sub["obsjd"], 4)))
        n_n = len(np.unique(np.floor(sub["obsjd"] - 0.5)))
        span = sub["obsjd"].max() - sub["obsjd"].min()
        if n_ep < min_epochs or (mode == "tno" and n_n < min_nights):
            continue
        c = SkyCoord(np.median(sub["ra"]) * u.deg, np.median(sub["dec"]) * u.deg)
        beta = c.transform_to(GeocentricTrueEcliptic()).lat.deg
        out.append(dict(field=k[0], ccd=k[1], qid=k[2], night=(k[3] if mode == "mba" else -1),
                        epochs=n_ep, nights=n_n, span_days=round(float(span), 3),
                        maglim=round(float(np.median(sub["maglimit"])), 2),
                        ra=round(c.ra.deg, 4), dec=round(c.dec.deg, 4), ecl_lat=round(float(beta), 2),
                        jd0=float(sub["obsjd"].min()), jd1=float(sub["obsjd"].max())))
    if not out:
        return Table()
    t = Table(rows=out)
    # depth gain ~ 1.25 log10(N); prefer low ecliptic latitude for TNOs
    score = t["maglim"] + 1.25 * np.log10(t["epochs"])
    if mode == "tno":
        score -= 0.05 * np.abs(t["ecl_lat"])
    t["score"] = np.round(score, 3)
    t.sort("score", reverse=True)
    return t


def product_url(row, suffix):
    ffd = str(row["filefracday"])
    name = (f"ztf_{ffd}_{int(row['field']):06d}_{row['filtercode']}_c{int(row['ccdid']):02d}_"
            f"{row['imgtypecode']}_q{int(row['qid'])}_{suffix}")
    return f"{IBE_DATA}/{ffd[:4]}/{ffd[4:8]}/{ffd[8:]}/{name}", CACHE / ffd[:4] / ffd[4:8] / ffd[8:] / name


def _fetch(url, dest):
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = _get(url)
    if r.status_code == 404 or not r.content.startswith(b"SIMPLE"):
        return None
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(r.content)
    tmp.rename(dest)
    return dest


def fetch(meta, suffixes=("scimrefdiffimg.fits.fz", "diffimgpsf.fits"), workers=MAX_CONNECTIONS, log=print):
    """Download products for every row (cached). Returns {suffix: [path or None, ...]}."""
    jobs = [(s, i) + product_url(row, s) for i, row in enumerate(meta) for s in suffixes]
    out = {s: [None] * len(meta) for s in suffixes}
    t0 = time.time()
    from .locks import named          # one downloading job at a time (jobs may run side by side)
    todo = any(not Path(j[3]).exists() for j in jobs)
    with (named("irsa", "ZTF download", log) if todo else contextlib.nullcontext()), ThreadPoolExecutor(workers) as ex:
        for (s, i, _, _), res in zip(jobs, ex.map(lambda j: _safe_fetch(j[2], j[3]), jobs)):
            out[s][i] = res
    n_ok = sum(p is not None for p in out[suffixes[0]])
    log(f"fetch: {n_ok}/{len(meta)} images ready ({time.time() - t0:.0f} s); IRSA usage this process: {usage()}")
    return out


def _safe_fetch(url, dest):
    try:
        return _fetch(url, dest)
    except IrsaOutage:
        raise
    except Exception:
        return None


def meta_from_cache(field, ccd, qid, filt, jd0, jd1):
    """Offline fallback: rebuild image metadata from FITS headers of files already in the cache
    (used when IRSA is unavailable). Only images downloaded before are included."""
    from astropy.io import fits
    pat = f"*/*/*/ztf_*_{int(field):06d}_{filt}_c{int(ccd):02d}_o_q{int(qid)}_scimrefdiffimg.fits.fz"
    rows = []
    for p in sorted(CACHE.glob(pat)):
        if not (CACHE / p.relative_to(CACHE).parent / p.name.replace("scimrefdiffimg.fits.fz", "diffimgpsf.fits")).exists():
            continue
        h = fits.getheader(p, 1)
        jd = h["OBSMJD"] + 2400000.5
        if not (jd0 < jd < jd1):
            continue
        ffd = p.name.split("_")[1]
        rows.append(dict(field=int(field), ccdid=int(ccd), qid=int(qid), obsjd=jd, ra=h.get("CRVAL1", np.nan),
                         dec=h.get("CRVAL2", np.nan), seeing=h.get("SEEING", np.nan), maglimit=h.get("MAGLIM", np.nan),
                         filefracday=int(ffd), imgtypecode="o", filtercode=filt, infobits=0))
    t = Table(rows=rows) if rows else Table(names=COLUMNS.split(","))
    if len(t):
        t.sort("obsjd")
    return t
