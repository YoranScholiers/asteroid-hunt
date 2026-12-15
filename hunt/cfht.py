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
import contextlib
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


# ------------------------------------------------------------------ images (one CCD per exposure)
MAUNA_KEA = None              # astropy EarthLocation, built lazily (CFHT, MPC 568)
MIN_STARS_REG = 20


def _location():
    global MAUNA_KEA
    if MAUNA_KEA is None:
        import astropy.units as u
        from astropy.coordinates import EarthLocation
        MAUNA_KEA = EarthLocation(lon=-155.46806 * u.deg, lat=19.82528 * u.deg, height=4204 * u.m)
    return MAUNA_KEA


def sequence_exposures(seq):
    """Exposure dicts (like decam.find_exposures) for one entry of sequences.json, from the cached index."""
    from astropy.time import Time
    want = set(seq["products"])
    rows = [r for r in load_index() if r["productID"] in want]
    out = [dict(name=r["productID"], date=Time(_f(r["mjd"]), format="mjd").isot, exptime=_f(r["exptime"]),
                filter=band_of(r["band"]), ra=_f(r["ra"]), dec=_f(r["dec"]), proposal=r.get("proposal_id"))
           for r in rows]
    out.sort(key=lambda e: e["date"])
    return out


def find_sequence(night, ra, dec, radius=0.1):
    seqs = json.loads(SEQUENCES.read_text())
    near = [s for s in seqs if s["night"] == night and abs(s["dec"] - dec) < radius
            and abs((s["ra"] - ra + 180) % 360 - 180) * math.cos(math.radians(dec)) < radius]
    if not near:
        raise SystemExit(f"no CFHT sequence on {night} near RA {ra} Dec {dec} in {SEQUENCES}")
    return max(near, key=lambda s: s["n"])


def fetch(exposures, ccd, log=print):
    """One CCD (MegaCam 'ccdNN', FITS extension NN+1) of each processed image, via the documented `cutout=[N]`
    (cached, one connection, >= MIN_INTERVAL_S apart). Returns a list of paths (None = failed)."""
    from .locks import named
    out, todo = [], 0
    for e in exposures:
        p = CACHE / "img" / e["date"][:10] / f"{e['name']}.ccd{ccd:02d}.fits"
        todo += not p.exists()
        out.append(p)
    log(f"CFHT fetch: {len(out)} exposures, {todo} to download (CCD {ccd}); one connection, >= {MIN_INTERVAL_S:.0f} s apart")
    t0 = time.time()
    with (named("cadc", f"CFHT download CCD {ccd}", log) if todo else contextlib.nullcontext()):
        for k, (e, p) in enumerate(zip(exposures, out)):
            if p.exists():
                continue
            try:
                r = _request("GET", f"{DATA_URL}/{e['name']}.fits.fz", params={"cutout": f"[{ccd + 1}]"}, timeout=900)
                if not r.content.startswith(b"SIMPLE"):
                    raise RuntimeError("not a FITS file")
                p.parent.mkdir(parents=True, exist_ok=True)
                tmp = p.with_suffix(".part")
                tmp.write_bytes(r.content)
                with fits_open(tmp) as h:
                    if not any(x.header.get("EXTNAME") == f"ccd{ccd:02d}" for x in h):
                        raise RuntimeError(f"extension {ccd + 1} is not ccd{ccd:02d}")
                tmp.rename(p)
            except ArchiveDown:
                raise
            except Exception as ex:
                log(f"  failed {e['name']}: {ex!r}")
                out[k] = None
            if (k + 1) % 10 == 0:
                log(f"  {k + 1}/{len(out)} ({time.time() - t0:.0f} s, {usage()})")
    log(f"CFHT fetch done in {time.time() - t0:.0f} s; CADC usage {usage()}")
    return out


def fits_open(p):
    from astropy.io import fits
    return fits.open(p)


def _measure_fwhm(data):
    """Median FWHM (px) of well-measured isolated stars (sep): 2 x half-light radius (Gaussian)."""
    import numpy as np
    import sep
    a = np.ascontiguousarray(np.nan_to_num(data), dtype=np.float32)
    bad = ~np.isfinite(data)
    bkg = sep.Background(a, mask=bad, bw=128, bh=128)
    a -= bkg.back()
    o = sep.extract(a, 20.0, err=bkg.globalrms, mask=bad, minarea=9)
    o = o[(o["flag"] == 0)]
    if len(o) < 10:
        return float("nan")
    lo, hi = np.percentile(o["flux"], [30, 90])
    o = o[(o["flux"] > lo) & (o["flux"] < hi)]
    r, fl = sep.flux_radius(a, o["x"], o["y"], 6.0 * o["a"], 0.5, subpix=5)
    r = r[(fl == 0) & np.isfinite(r) & (r > 0.5)]
    return float(2.0 * np.median(r)) if len(r) >= 5 else float("nan")


def _read(path):
    """Trimmed image (DATASEC), its WCS, zero point for the total counts, mid-exposure MJD, FWHM (px), exptime.
    Masked (NaN): zeros (Elixir bad pixels / no data) and saturated pixels with a 3" margin."""
    import numpy as np
    from astropy.wcs import WCS
    from scipy.ndimage import binary_dilation
    with fits_open(path) as h:
        ext = next(x for x in h if x.data is not None)
        hdr = ext.header
        x0, x1, y0, y1 = (int(v) for v in hdr["DATASEC"].strip("[]").replace(":", ",").split(","))
        data = ext.data[y0 - 1:y1, x0 - 1:x1].astype(np.float32)
        wcs = WCS(hdr)[y0 - 1:y1, x0 - 1:x1]
    sat = float(hdr.get("SATURATE", hdr.get("MAXLIN", np.inf)))
    bad = (data == 0) | binary_dilation(data >= 0.9 * sat, iterations=16)
    data[bad] = np.nan
    exptime = float(hdr["EXPTIME"])
    zp = float(hdr.get("PHOT_C", np.nan)) + 2.5 * np.log10(exptime)      # docs: m = -2.5 log DN + 2.5 log t + PHOT_C
    mjd = float(hdr["MJD-OBS"]) + exptime / 2 / 86400
    return data, wcs, zp, mjd, _measure_fwhm(data), exptime


def _load_one(path, ref_hdr, shape):
    import numpy as np
    from astropy.wcs import WCS
    from scipy.ndimage import binary_erosion
    from .stack import EDGE_PX, ZP_COMMON, reproject_bilinear
    data, wcs, zp, mjd, fwhm, exptime = _read(path)
    data -= np.nanmedian(data)
    if np.isfinite(zp):
        data *= 10 ** (-0.4 * (zp - ZP_COMMON))
    img = reproject_bilinear(data, wcs, WCS(ref_hdr), shape)
    good = binary_erosion(np.isfinite(img), iterations=EDGE_PX, border_value=0)
    img[~good] = np.nan
    return img, mjd, fwhm, exptime, zp


def align_and_scale(res, names, log=print, max_rms=0.35, max_dzp=1.0):
    """Elixir WCS is good to only 0.5-1" (2-5 px at 0.187"/px): register EVERY exposure to the median of the
    night with an affine star fit (decam.register_affine) and rescale its flux on the stars (decam.relative_scale;
    PHOT_C is only valid on photometric nights). Drops frames that cannot be registered or are far too cloudy."""
    import numpy as np
    from . import decam as D
    from .stack import ZP_COMMON
    tmpl = D._nanmedian_rows(np.stack([r[0] for r in res]))
    fwhm_t = float(np.nanmedian([r[2] for r in res]))
    ref_xy = D._stars(tmpl, 10.0, fwhm_t)
    bright = D.template_source_mask(tmpl, fwhm_t)
    out, dropped, offs, ks = [], [], [], []
    for k, (img, mjd, fwhm, exptime, zp) in enumerate(res):
        fw = fwhm if np.isfinite(fwhm) else fwhm_t
        r = D.register_affine(img, ref_xy, fw, max_shift=40.0)
        why = None
        if r is None:
            why = "too few stars to register"
        elif r[1] > max_rms:
            why = f"registration rms {r[1]:.2f} px"
        if why is None:
            off = D._max_displacement(r[0], img.shape)
            if off > 0.1:
                img = D.resample_affine(img, r[0])
            offs.append(off)
            f = D.relative_scale(img, tmpl, bright, fw / 2.355, fwhm_t / 2.355)
            if f is None:
                why = "no usable stars for the flux scale"
            elif abs(2.5 * np.log10(f)) > max_dzp:
                why = f"flux scale {f:.2f} (clouds?)"
        if why:
            dropped.append(k)
            log(f"CFHT: {names[k]}: {why}; skipped")
            continue
        ks.append(f)
        out.append((img * f, mjd, fw, exptime, zp - 2.5 * np.log10(f) if np.isfinite(zp) else ZP_COMMON))
    if offs:
        log(f"CFHT: {len(out)} exposures registered on the stars (WCS corrections up to {max(offs):.1f} px, median "
            f"{np.median(offs):.1f}); flux scales {min(ks):.2f}..{max(ks):.2f}")
    return out, dropped


def load_sequence(exposures, paths, ccd, log=print, max_epochs=40, n_jobs=8, static_frac=0.5):
    """CFHT MegaCam single-night sequence of one CCD -> Stack (same differencing/stacking as DECam)."""
    import numpy as np
    from joblib import Parallel, delayed
    from astropy.wcs import WCS
    from . import decam as D
    t0 = time.time()
    ok = [(e, p) for e, p in zip(exposures, paths) if p is not None]
    data, wcs, *_ = _read(ok[len(ok) // 2][1])
    ref_hdr, shape = wcs.to_header(relax=True), data.shape
    res = Parallel(n_jobs=n_jobs)(delayed(_load_one)(p, ref_hdr, shape) for _, p in ok)
    res, dropped = align_and_scale(res, [e["name"] for e, _ in ok], log)
    ok = [x for k, x in enumerate(ok) if k not in set(dropped)]
    if len(ok) < 5:
        raise RuntimeError(f"only {len(ok)} usable exposures")
    info = dict(exposures_listed=len(exposures), exposures_dropped=len(dropped))
    try:
        fix = gaia_wcs(res, WCS(ref_hdr), log=log)
        if fix is not None:
            ref_hdr = fix[0].to_header(relax=True)
            info["astrometry"] = fix[1]
    except Exception as e:          # catalogue down: keep Elixir's WCS (0.5-1"), say so
        log(f"CFHT: Gaia astrometric fit failed ({e!r}); keeping the Elixir WCS (good to ~0.5-1\")")
    return D.stack_from_res([e["name"] for e, _ in ok], res, ref_hdr, shape, log, max_epochs=max_epochs,
                            static_frac=static_frac, label="CFHT", unit=f"ccd{ccd:02d}", pixscale=PIXSCALE,
                            location=_location(), mpc_code=MPC_CODE, instrument="MegaCam", t0=t0,
                            info=info)


def gaia_wcs(res, wcs, log=print, match_arcsec=2.0, min_stars=15):
    """Elixir's WCS is good to only 0.5-1": refit the reference grid's WCS on Gaia DR3 stars (moved to the
    night's epoch with their proper motions) found in the night's median image. TAN + SIP order 2 with >= 60
    matches, else plain TAN. Returns (new WCS, summary dict) or None."""
    import numpy as np
    from astropy.coordinates import SkyCoord
    from astropy.time import Time
    from astropy.wcs.utils import fit_wcs_from_points
    import astropy.units as u
    from . import decam as D
    from . import photcal as P
    tmpl = D._nanmedian_rows(np.stack([r[0] for r in res]))
    fwhm = float(np.nanmedian([r[2] for r in res]))
    xy = D._stars(tmpl, 10.0, fwhm, min_flux_pct=0, max_flux_pct=98)
    if len(xy) < min_stars:
        log(f"CFHT: only {len(xy)} stars for the Gaia fit; keeping the Elixir WCS")
        return None
    H, W = tmpl.shape
    c = wcs.pixel_to_world(W / 2, H / 2)
    corners = wcs.pixel_to_world([0, W, 0, W], [0, 0, H, H])
    rad = float(max(c.separation(k).deg for k in corners))
    cat = P.gaia(round(c.ra.deg, 3), round(c.dec.deg, 3), rad, log=log)
    mjd = float(np.median([r[1] for r in res]))
    dt = (Time(mjd, format="mjd").jyear - 2016.0)
    col = lambda n: np.asarray(cat[n].filled(np.nan) if hasattr(cat[n], "filled") else cat[n], float)
    dec0 = col("DE_ICRS")
    pmra, pmde = np.nan_to_num(col("pmRA")), np.nan_to_num(col("pmDE"))
    g = SkyCoord(col("RA_ICRS") + pmra * dt / 3.6e6 / np.cos(np.radians(dec0)), dec0 + pmde * dt / 3.6e6, unit="deg", frame="icrs")
    s = wcs.pixel_to_world(xy[:, 0], xy[:, 1]).icrs        # Elixir headers say FK5 (RADECSYS); match in ICRS
    s = SkyCoord(s.ra, s.dec, frame="icrs")                 # drop obstime etc. (else 'non-matching frames')
    k, d, _ = s.match_to_catalog_sky(g)
    m = d.arcsec < match_arcsec
    if m.sum() < min_stars:
        log(f"CFHT: only {int(m.sum())} Gaia matches; keeping the Elixir WCS")
        return None
    # take out the bulk shift first, then match tightly
    off = s[m].spherical_offsets_to(g[k[m]])
    dra, dde = np.median(off[0].arcsec), np.median(off[1].arcsec)
    s2 = s.spherical_offsets_by(dra * u.arcsec, dde * u.arcsec)
    k, d, _ = s2.match_to_catalog_sky(g)
    m = d.arcsec < 0.5
    sel_xy, sel_g = xy[m], g[k[m]]
    for _ in range(3):                  # fit, clip 3 sigma, refit
        w = fit_wcs_from_points((sel_xy[:, 0], sel_xy[:, 1]), sel_g, projection="TAN",
                                sip_degree=2 if len(sel_xy) >= 60 else None)
        r = w.pixel_to_world(sel_xy[:, 0], sel_xy[:, 1]).separation(sel_g).arcsec
        keep = r < max(3 * 1.4826 * np.median(r), 0.05)
        if keep.all():
            break
        sel_xy, sel_g = sel_xy[keep], sel_g[keep]
    before = s[m].separation(g[k[m]]).arcsec       # Elixir WCS vs Gaia (after nothing)
    summ = dict(catalog="Gaia DR3 (VizieR I/355)", stars=int(len(sel_xy)), rms_arcsec=round(float(np.sqrt(np.mean(r ** 2))), 3),
                elixir_offset_arcsec=[round(float(dra), 3), round(float(dde), 3)], sip=len(sel_xy) >= 60)
    log(f"CFHT: WCS refit on {len(sel_xy)} Gaia DR3 stars: rms {summ['rms_arcsec']:.2f}\" (Elixir was off by "
        f"{dra:+.2f}\" RA, {dde:+.2f}\" Dec; median match {np.median(before):.2f}\")")
    return w, summ
