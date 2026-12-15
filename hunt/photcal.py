"""Photometric calibration against Pan-STARRS1 DR1 stars (VizieR catalogue II/349/ps1).

Why: the DECam pipeline zero points (MAGZERO) put each filter on its own scale. Against PS1 stars the
2019-08-31/09-01 field came out g 1.3-1.4 mag too bright, r 0.2-0.3 too bright, i 0.3 too faint, so
colours from MAGZERO alone are meaningless. Measuring the image's own stars against PS1 fixes that.

How: aperture photometry (radius 2x FWHM, after a 128-px background map) of unsaturated, unmasked PS1
point sources (PSF - Kron < 0.1 mag) of 16-20.5 mag and roughly solar colour (0.3 < g-i < 1.3: an asteroid
is close to solar, so DECam-vs-PS1 colour terms largely cancel). The offset dm is the clipped median of
(PS1 - ours); calibrated mag = ZP_COMMON - 2.5 log10(flux) + dm.

Archive politeness: one cone query per field, cached in /data/catalogs (a cached cone that covers the
requested one is reused), under the 'cds' lock. The main CDS VizieR CGI answered 404 on 2026-12-14; the
official CfA mirror is used. Acknowledgement: "This research has made use of the VizieR catalogue access
tool, CDS, Strasbourg, France" plus the Pan-STARRS1 DR1 acknowledgement (Chambers et al. 2016).
"""
import json
import math
from pathlib import Path

import numpy as np

from .locks import named
from .stack import ZP_COMMON

CAT_DIR = Path("/data/catalogs")
SERVER = "vizier.cfa.harvard.edu"
BANDS = {"g": "g", "r": "r", "i": "i", "z": "z", "Y": "y", "y": "y"}



def _sep_deg(ra1, dec1, ra2, dec2):
    d = math.radians
    c = (math.sin(d(dec1)) * math.sin(d(dec2))
         + math.cos(d(dec1)) * math.cos(d(dec2)) * math.cos(d(ra1 - ra2)))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def ps1(ra, dec, radius_deg=0.2, log=print):
    """PS1 DR1 stars within radius of (ra, dec), from the cache when a cached cone covers it."""
    from astropy.table import Table
    CAT_DIR.mkdir(parents=True, exist_ok=True)
    for meta in CAT_DIR.glob("ps1_*.json"):
        m = json.loads(meta.read_text())
        if _sep_deg(ra, dec, m["ra"], m["dec"]) + radius_deg <= m["radius"] + 0.01:   # ~0.5' edge slack
            return Table.read(meta.with_suffix(".ecsv"))
    name = f"ps1_{ra:08.4f}_{dec:+08.4f}"
    with named("cds", f"PS1 cone {ra:.3f} {dec:+.3f}", log=log):
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        from astroquery.vizier import Vizier
        r = radius_deg * 1.15        # a little margin so neighbouring requests hit the cache
        v = Vizier(catalog="II/349/ps1", columns=_cols(), row_limit=-1, vizier_server=SERVER)
        res = v.query_region(SkyCoord(ra, dec, unit="deg"), radius=r * u.deg)
        if not len(res):
            raise RuntimeError("PS1 query returned no table")
        t = res[0]
    t.write(CAT_DIR / f"{name}.ecsv", overwrite=True)
    (CAT_DIR / f"{name}.json").write_text(json.dumps(dict(ra=ra, dec=dec, radius=r, n=len(t), server=SERVER)))
    log(f"   PS1 catalogue: {len(t)} sources within {r:.2f} deg (cached)")
    return t


def gaia(ra, dec, radius_deg=0.2, log=print):
    """Gaia DR3 stars (G < 20) within radius of (ra, dec) from VizieR I/355/gaiadr3, cached like ps1().
    Positions at epoch J2016.0 with proper motions (move them to the image epoch before matching)."""
    from astropy.table import Table
    CAT_DIR.mkdir(parents=True, exist_ok=True)
    for meta in CAT_DIR.glob("gaia3_*.json"):
        m = json.loads(meta.read_text())
        if _sep_deg(ra, dec, m["ra"], m["dec"]) + radius_deg <= m["radius"] + 0.01:
            return Table.read(meta.with_suffix(".ecsv"))
    name = f"gaia3_{ra:08.4f}_{dec:+08.4f}"
    with named("cds", f"Gaia cone {ra:.3f} {dec:+.3f}", log=log):
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        from astroquery.vizier import Vizier
        r = radius_deg * 1.15
        v = Vizier(catalog="I/355/gaiadr3", columns=["RA_ICRS", "DE_ICRS", "pmRA", "pmDE", "Gmag"],
                   column_filters={"Gmag": "<20"}, row_limit=-1, vizier_server=SERVER)
        res = v.query_region(SkyCoord(ra, dec, unit="deg"), radius=r * u.deg)
        if not len(res):
            raise RuntimeError("Gaia query returned no table")
        t = res[0]
    t.write(CAT_DIR / f"{name}.ecsv", overwrite=True)
    (CAT_DIR / f"{name}.json").write_text(json.dumps(dict(ra=ra, dec=dec, radius=r, n=len(t), server=SERVER)))
    log(f"   Gaia DR3 catalogue: {len(t)} stars within {r:.2f} deg (cached)")
    return t


def _cols():
    out = ["RAJ2000", "DEJ2000", "Qual"]
    for b in "grizy":
        out += [f"{b}mag", f"e_{b}mag", f"{b}Kmag"]
    return out


def catalog_for_image(path_or_header, log=print):
    """PS1 stars covering a single-CCD image (FITS path of a DECam CCD or a WCS header + shape)."""
    from astropy.io import fits
    from astropy.wcs import WCS
    if isinstance(path_or_header, (str, Path)):
        with fits.open(path_or_header) as h:
            ext = next(x for x in h[1:] if x.data is not None) if len(h) > 1 else h[0]
            w, shape = WCS(ext.header), ext.data.shape
    else:
        w, shape = path_or_header
    H, W = shape
    c = w.pixel_to_world(W / 2, H / 2)
    corners = w.pixel_to_world([0, W, 0, W], [0, 0, H, H])
    rad = max(_sep_deg(c.ra.deg, c.dec.deg, a.ra.deg, a.dec.deg) for a in corners)
    return ps1(round(c.ra.deg, 3), round(c.dec.deg, 3), rad, log=log)


def _col(t, name):
    c = t[name]
    return np.asarray(c.filled(np.nan) if hasattr(c, "filled") else c, float)


def offset(img, wcs, filt, fwhm_px, cat, min_stars=10, mag_range=(16.0, 20.5)):
    """Offset dm (PS1 - ours) for an image scaled to ZP_COMMON. None when too few usable stars or no
    PS1 band. Returns dict(dm, err, mad, n)."""
    import sep
    from astropy.coordinates import SkyCoord
    b = BANDS.get(filt)
    if b is None or cat is None or f"{b}mag" not in cat.colnames:
        return None
    m, k, g, i = (_col(cat, c) for c in (f"{b}mag", f"{b}Kmag", "gmag", "imag"))
    sel = ((m > mag_range[0]) & (m < mag_range[1]) & (np.abs(m - k) < 0.1)
           & (g - i > 0.3) & (g - i < 1.3))
    if sel.sum() < min_stars:
        return None
    ra = np.asarray(cat["RAJ2000"], float)[sel]
    dec = np.asarray(cat["DEJ2000"], float)[sel]
    m = m[sel]
    x, y = wcs.world_to_pixel(SkyCoord(ra, dec, unit="deg"))
    H, W = img.shape
    r = 2.0 * fwhm_px
    on = (x > r + 5) & (x < W - r - 5) & (y > r + 5) & (y < H - r - 5)
    if on.sum() < min_stars:
        return None
    x, y, m = x[on], y[on], m[on]
    bad = ~np.isfinite(img)
    a = np.ascontiguousarray(np.nan_to_num(img), dtype=np.float32)
    a -= sep.Background(a, mask=bad, bw=128, bh=128).back()
    fl, _, flag = sep.sum_circle(a, x, y, r, mask=bad)
    ok = ((flag & sep.APER_HASMASKED) == 0) & (fl > 0)
    if ok.sum() < min_stars:
        return None
    d = m[ok] - (ZP_COMMON - 2.5 * np.log10(fl[ok]))
    for _ in range(3):
        med = np.median(d)
        mad = 1.4826 * np.median(np.abs(d - med))
        d = d[np.abs(d - med) < 3 * max(mad, 0.01)]
    if len(d) < min_stars:
        return None
    med = float(np.median(d))
    mad = float(1.4826 * np.median(np.abs(d - med)))
    return dict(dm=round(med, 3), err=round(1.253 * mad / math.sqrt(len(d)), 3), mad=round(mad, 3), n=int(len(d)))


def calibrate_run(run_dir, paths, ccd, filt, log=print, n=5):
    """Zero-point check of a DECam search run: the PS1 offset dm on up to n exposures spread over the
    night (own WCS, no reprojection), stored in run.json as `photcal`. Candidate magnitudes stay on the
    MAGZERO scale in candidates.ecsv; consumers add dm (ADES does). Never fatal."""
    from astropy.wcs import WCS
    from . import decam as D
    run_dir = Path(run_dir)
    ok = [p for p in paths if p is not None]
    if not ok:
        return None
    pick = [ok[i] for i in np.unique(np.linspace(0, len(ok) - 1, min(n, len(ok))).astype(int))]
    try:
        cat = catalog_for_image(pick[0][0], log=log)
    except Exception as e:
        log(f"photometric check: PS1 catalogue unavailable ({str(e)[:120]})")
        return None
    res = []
    for p in pick:
        data, hdr, zp, mjd, fwhm, _ = D._read(p[0], p[1], ccd)
        if not np.isfinite(zp):
            continue
        data -= np.nanmedian(data)
        data *= 10 ** (-0.4 * (zp - ZP_COMMON))
        r = offset(data, WCS(hdr), filt, fwhm, cat)
        if r:
            res.append(dict(r, mjd=round(mjd, 4)))
    if not res:
        log("photometric check: too few PS1 stars measured")
        return None
    dms = np.array([r["dm"] for r in res])
    out = dict(dm=round(float(np.median(dms)), 3), spread=round(float(dms.max() - dms.min()), 3),
               n_images=len(res), n_stars=int(np.median([r["n"] for r in res])), band=filt,
               catalog="PS1 DR1 (VizieR II/349)", per_image=res)
    info = json.loads((run_dir / "run.json").read_text())
    info["photcal"] = out
    (run_dir / "run.json").write_text(json.dumps(info, indent=1, default=str))
    log(f"photometric check vs PS1: candidate magnitudes need {out['dm']:+.3f} mag "
        f"(spread over the night {out['spread']:.3f}, {len(res)} images)")
    return out
