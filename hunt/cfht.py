"""CFHT MegaCam (MegaPrime) archival images at CADC: polite client, image index and sequence finder.

Based on the CADC documentation (read 2026-12-14, before writing this):
  * TAP (ADQL) metadata service: https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus/sync, tables caom2.Observation
    and caom2.Plane. Public data needs no account; proprietary data is protected until Plane.dataRelease.
  * Files: https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/data/pub/CFHT/<productID>.fits.fz, one CCD with `cutout=[N]`.
  * Elixir-processed 'p' images (calibrationLevel 2): flat-fielded, WCS good to only 0.5-1" (CERROR), photometric
    zero point PHOT_C valid on photometric nights only, no masks -> the loader (not written yet) must fit the WCS to
    Gaia, build its own masks and scale on stars.
  * No documented rate limits: we apply the same limits as for NOIRLab (<= 2 connections, >= 1 s apart, back-off,
    stop after 5 failures) and the cross-process 'cadc' lock. Contact support@canfar.net before any bulk use.
  * Status page: https://cadc.statuspage.io/
  * Acknowledgement when results are published: CADC text + CFHT (see export.py once CFHT data is used).
Nothing here downloads images yet: only metadata (one query per year of data, cached).
"""
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import requests

TAP = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus/sync"
DATA_URL = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/data/pub/CFHT"
CACHE = Path("/data/cfht")
INDEX_DIR = CACHE / "index"
SEQUENCES = CACHE / "sequences.json"
UA = {"User-Agent": "asteroid-hunt/0.1 (python-requests)"}
MIN_INTERVAL_S = 2.0          # metadata queries: one at a time, >= 2 s apart
FAIL_STOP = 5
PIXSCALE = 0.187              # arcsec/px
MPC_CODE = "568"              # Mauna Kea (CFHT)
FIRST_YEAR = 2003             # MegaCam first light
BROAD = {"u", "g", "r", "i", "z", "gri"}     # broad-band filters (narrow bands are too shallow for moving objects)

_state = dict(last=0.0, fails=0, requests=0, bytes=0)


class ArchiveDown(RuntimeError):
    pass


def usage():
    return dict(requests=_state["requests"], megabytes=round(_state["bytes"] / 1e6, 1))


def _request(method, url, tries=4, timeout=300, **kw):
    """The only function that talks to CADC."""
    from .locks import named
    with named("cadc", "CADC request"):
        for attempt in range(tries):
            if _state["fails"] >= FAIL_STOP:
                raise ArchiveDown(f"{_state['fails']} consecutive failures; stopping to spare the archive")
            wait = _state["last"] + MIN_INTERVAL_S - time.time()
            if wait > 0:
                time.sleep(wait)
            _state["last"] = time.time()
            try:
                r = requests.request(method, url, timeout=timeout, headers=UA, **kw)
                _state["requests"] += 1
                _state["bytes"] += len(r.content)
            except requests.RequestException as e:
                r, err = None, e
            if r is not None and r.status_code == 200:
                _state["fails"] = 0
                return r
            if r is not None and r.status_code in (400, 401, 403, 404):
                raise RuntimeError(f"CADC HTTP {r.status_code}: {r.text[:300]}")
            _state["fails"] += 1
            time.sleep(min(300, 20 * 2 ** attempt))
        raise ArchiveDown(f"giving up on {url} ({r.status_code if r is not None else err})")


def tap(query, timeout=600):
    """Run one ADQL query (synchronous) and return the rows as dicts."""
    import csv
    import io
    r = _request("POST", TAP, timeout=timeout, data=dict(REQUEST="doQuery", LANG="ADQL", QUERY=query, FORMAT="csv"))
    return list(csv.DictReader(io.StringIO(r.text)))


# ------------------------------------------------------------------ index
_COLS = ("o.observationID, o.proposal_id, o.target_name, o.environment_seeing, o.environment_photometric, "
         "o.targetPosition_coordinates_cval1 AS ra, o.targetPosition_coordinates_cval2 AS dec, "
         "p.productID, p.energy_bandpassName AS band, p.time_bounds_lower AS mjd, p.time_exposure AS exptime, "
         "p.dataRelease, p.metrics_magLimit AS maglim")


def _year_query(year):
    from astropy.time import Time
    m0, m1 = Time(f"{year}-01-01").mjd, Time(f"{year + 1}-01-01").mjd
    return (f"SELECT {_COLS} FROM caom2.Observation o JOIN caom2.Plane p ON o.obsID = p.obsID "
            f"WHERE o.collection = 'CFHT' AND o.instrument_name = 'MegaPrime' AND p.calibrationLevel = 2 "
            f"AND o.type = 'OBJECT' AND p.time_bounds_lower >= {m0} AND p.time_bounds_lower < {m1}")


def fetch_index(years=None, refresh=False, log=print):
    """Metadata of every processed MegaCam image, one cached file per year (/data/cfht/index/<year>.json).
    Past years are fetched once; the current year is refreshed only with refresh=True."""
    from datetime import date
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    this = date.today().year
    years = years or range(FIRST_YEAR, this + 1)
    n = 0
    for y in years:
        f = INDEX_DIR / f"{y}.json"
        if f.exists() and not (refresh and y >= this - 1):
            continue
        t0 = time.time()
        rows = tap(_year_query(y))
        f.write_text(json.dumps(rows))
        n += 1
        log(f"CFHT index {y}: {len(rows)} images ({time.time() - t0:.0f} s)")
    log(f"CFHT index: {n} year(s) fetched; CADC usage {usage()}")


def load_index():
    rows = []
    for f in sorted(INDEX_DIR.glob("*.json")):
        rows += json.loads(f.read_text())
    return rows


# ------------------------------------------------------------------ sequences
def _f(x, default=float("nan")):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def night_of(mjd):
    """Local (Hawaii, UTC-10) date of the evening the night started."""
    from astropy.time import Time
    return Time(mjd - 22 / 24, format="mjd").iso[:10]


def band_of(b):
    return (b or "").split(".")[0]


def build_sequences(min_n=8, radius_deg=0.1, log=print, now=None):
    """Group public broad-band images into single-night sequences of one pointing (like decam/sequences.json),
    with depth and multi-night information. Writes /data/cfht/sequences.json."""
    from astropy.coordinates import SkyCoord
    from astropy.time import Time
    import astropy.units as u
    now = now or Time.now().isot
    rows = [r for r in load_index()
            if band_of(r["band"]) in BROAD and (r.get("dataRelease") or "9999") < now
            and math.isfinite(_f(r["ra"])) and math.isfinite(_f(r["mjd"]))]
    log(f"{len(rows)} public broad-band MegaCam images in the index")
    groups = defaultdict(list)            # (night, band) -> rows; split by pointing below
    for r in rows:
        groups[(night_of(_f(r["mjd"])), band_of(r["band"]))].append(r)
    seqs = []
    for (night, band), rs in groups.items():
        pts = []
        for r in sorted(rs, key=lambda r: _f(r["mjd"])):
            ra, dec = _f(r["ra"]), _f(r["dec"])
            for p in pts:
                if abs(p["dec"] - dec) < radius_deg and \
                        abs((p["ra"] - ra + 180) % 360 - 180) * math.cos(math.radians(dec)) < radius_deg:
                    p["rows"].append(r)
                    break
            else:
                pts.append(dict(ra=ra, dec=dec, rows=[r]))
        for p in pts:
            rr = p["rows"]
            if len(rr) < min_n:
                continue
            mj = [_f(r["mjd"]) for r in rr]
            ml = [m for m in (_f(r.get("maglim")) for r in rr) if math.isfinite(m)]
            se = [s for s in (_f(r.get("environment_seeing")) for r in rr) if math.isfinite(s)]
            seqs.append(dict(night=night, ra=round(p["ra"], 3), dec=round(p["dec"], 3), n=len(rr), filter=band,
                             proposal=rr[0].get("proposal_id"), target=rr[0].get("target_name"),
                             exptime=round(sum(_f(r["exptime"], 0) for r in rr) / len(rr), 1),
                             span_h=round((max(mj) - min(mj)) * 24, 2),
                             maglim=round(sorted(ml)[len(ml) // 2], 2) if ml else None,
                             seeing=round(sorted(se)[len(se) // 2], 2) if se else None,
                             photometric=any(str(r.get("environment_photometric")).lower() == "true" for r in rr),
                             products=[r["productID"] for r in rr]))
    if seqs:
        c = SkyCoord([s["ra"] for s in seqs], [s["dec"] for s in seqs], unit="deg")
        beta, b = c.barycentrictrueecliptic.lat.deg, c.galactic.b.deg
        for s, be, gb in zip(seqs, beta, b):
            s["beta"], s["gal_b"] = round(float(be), 1), round(float(gb), 1)
        # other nights of the same pointing within 10 days (what confirms a slow object)
        by_pos = defaultdict(list)
        for s in seqs:
            by_pos[(round(s["ra"] * math.cos(math.radians(s["dec"])) / 0.2), round(s["dec"] / 0.2))].append(s)
        for s in seqs:
            t = Time(s["night"]).mjd
            k = (round(s["ra"] * math.cos(math.radians(s["dec"])) / 0.2), round(s["dec"] / 0.2))
            s["nights_10d"] = len({o["night"] for o in by_pos[k] if abs(Time(o["night"]).mjd - t) <= 10})
    seqs.sort(key=lambda s: (s["night"], -s["n"]))
    CACHE.mkdir(parents=True, exist_ok=True)
    SEQUENCES.write_text(json.dumps(seqs))
    log(f"{len(seqs)} sequences with >= {min_n} exposures -> {SEQUENCES}")
    return seqs


def fields(seqs, max_beta=15, min_gal_b=15, gap_days=10):
    """Group sequences into fields (same pointing, nights within `gap_days` of each other): one entry per field
    campaign, ranked for a TNO search (several nights first, then total exposure time)."""
    from astropy.time import Time
    ok = [s for s in seqs if abs(s.get("beta", 99)) <= max_beta and abs(s.get("gal_b", 0)) >= min_gal_b]
    by_pos = defaultdict(list)
    for s in ok:
        by_pos[(round(s["ra"] * math.cos(math.radians(s["dec"])) / 0.2), round(s["dec"] / 0.2))].append(s)
    out = []
    for ss in by_pos.values():
        ss.sort(key=lambda s: s["night"])
        camp = [ss[0]]
        for s in ss[1:] + [None]:
            if s is not None and Time(s["night"]).mjd - Time(camp[-1]["night"]).mjd <= gap_days:
                camp.append(s)
                continue
            nights = sorted({c["night"] for c in camp})
            out.append(dict(ra=camp[0]["ra"], dec=camp[0]["dec"], beta=camp[0]["beta"], first=nights[0],
                            last=nights[-1], nights=len(nights), n=sum(c["n"] for c in camp),
                            hours=round(sum(c["n"] * c["exptime"] for c in camp) / 3600, 1),
                            filters="".join(sorted({c["filter"] for c in camp})),
                            proposal=camp[0]["proposal"], target=camp[0]["target"], sequences=camp))
            camp = [s] if s is not None else []
    out.sort(key=lambda f: (-min(f["nights"], 4), -f["hours"]))
    return out


def summary(seqs, top=25, log=print, **kw):
    """Print the best fields for a TNO search: near the ecliptic, away from the Milky Way, several nights, deep."""
    fs = fields(seqs, **kw)
    log(f"{len(fs)} field campaigns near the ecliptic; {sum(f['nights'] >= 2 for f in fs)} with >= 2 nights")
    for f in fs[:top]:
        log(f"  {f['first']}..{f['last']}  RA {f['ra']:7.2f} Dec {f['dec']:+6.2f}  {f['nights']:2d} night(s)  "
            f"{f['n']:4d} exp  {f['hours']:5.1f} h  {f['filters']:5s} |beta| {abs(f['beta']):4.1f}  {f['proposal']} {f['target']}")
