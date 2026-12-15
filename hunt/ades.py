"""Nightly shift-and-stack astrometry/photometry for a candidate, and ADES (PSV) export for the MPC.

Spec: IAU ADES (github.com/IAU-ADES/ADES-Master, ADES_Description.pdf).
Required optical fields: identification (trkSub here), mode, stn, obsTime, ra, dec, astCat.
Required header groups: observatory(mpcCode), submitter(name), measurers(name+), telescope(design, aperture, detector).

THIS MODULE NEVER SUBMITS ANYTHING. It writes a file for a human to review and submit.
Items marked VERIFY in ades_header.yaml are MPC-maintained code lists that could not be checked
automatically (the MPC site blocks scripted access): confirm them before the first submission.
"""
import re
import zlib
from pathlib import Path

import numpy as np
import yaml
from astropy.time import Time
from scipy.ndimage import shift as nd_shift
from scipy.optimize import least_squares

from .stack import ZP_COMMON

R = 10  # stamp half-size for measurement (px)


def night_of(mjd):
    """Palomar observing night (UT boundary ~19:12, i.e. local afternoon)."""
    return np.floor(np.asarray(mjd) + 0.2).astype(int)


def _gauss(p, yy, xx):
    a, x0, y0, s, b = p
    return a * np.exp(-0.5 * ((xx - x0) ** 2 + (yy - y0) ** 2) / s ** 2) + b


def fit_psf(img, wt, sigma0):
    """Weighted 2-D Gaussian fit. Returns dict with centroid, errors (px), flux, flux_err, fwhm."""
    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
    ok = (wt > 0) & np.isfinite(img)
    if ok.sum() < 30:
        return None
    sw = np.sqrt(wt[ok])
    c = (img.shape[0] - 1) / 2
    p0 = [max(np.nanmax(img[ok]), 1e-3), c, c, sigma0, 0.0]

    def res(p):
        return (img[ok] - _gauss(p, yy[ok], xx[ok])) * sw

    try:
        r = least_squares(res, p0, bounds=([0, c - 4, c - 4, 0.5 * sigma0, -np.inf], [np.inf, c + 4, c + 4, 2.5 * sigma0, np.inf]))
    except Exception:
        return None
    J = r.jac
    dof = max(1, ok.sum() - 5)
    chi2 = (r.fun ** 2).sum() / dof
    try:
        cov = np.linalg.inv(J.T @ J) * max(chi2, 1.0)
    except np.linalg.LinAlgError:
        return None
    a, x0, y0, s, b = r.x
    flux = 2 * np.pi * a * s * s
    # Flux and its error as in PSF photometry: linear fit of a PSF of the known width (sigma0) at the fitted
    # centre. The free-width error (amplitude & width errors added) badly overstated the error for faint
    # sources, whose width is poorly constrained: S/N came out ~3x too low and real segments were rejected.
    g = _gauss([1.0, x0, y0, sigma0, 0.0], yy[ok], xx[ok])
    w = wt[ok]
    A = np.column_stack([g, np.ones_like(g)])            # PSF amplitude + constant background
    try:
        C = np.linalg.inv((A * w[:, None]).T @ A)
        amp, _ = C @ ((A * w[:, None]).T @ img[ok])
        r2 = (img[ok] - A @ np.array([amp, _])) ** 2 * w
        chi2f = max(r2.sum() / max(1, ok.sum() - 2), 1.0)
        unit = 2 * np.pi * sigma0 * sigma0                   # flux of a unit-amplitude Gaussian
        flux_psf, fe = amp * unit, np.sqrt(C[0, 0] * chi2f) * unit
    except np.linalg.LinAlgError:
        return None
    if flux_psf > 0:
        flux = flux_psf
    return dict(x=x0, y=y0, ex=np.sqrt(cov[1, 1]), ey=np.sqrt(cov[2, 2]), cxy=cov[1, 2] / np.sqrt(cov[1, 1] * cov[2, 2]),
                flux=flux, eflux=fe, fwhm=2.355 * s, chi2=chi2)


def segments(times, n_seg):
    """Single-night data: split the epochs into n_seg contiguous, equally long time segments (the MPC
    wants several positions per night)."""
    t = np.asarray(times)
    edges = np.linspace(t.min(), t.max() + 1e-9, n_seg + 1)
    return np.clip(np.searchsorted(edges, t, side="right") - 1, 0, n_seg - 1)


def _snr_map(stack, track, idx, B):
    """PSF-matched S/N map of the moving-frame stack of epochs idx, (2B+1)^2 around the track; NaN where an epoch
    lacks data."""
    from scipy.ndimage import gaussian_filter
    H, W = stack.shape
    num = np.zeros((2 * B + 1, 2 * B + 1))
    den = np.zeros_like(num)
    cnt = np.zeros_like(num)
    n = 0
    for t in idx:
        jx, jy = int(round(track[t, 0])), int(round(track[t, 1]))
        if not (B <= jx < W - B and B <= jy < H - B):
            continue
        cut = stack.sci[t, jy - B:jy + B + 1, jx - B:jx + B + 1].astype(np.float64)
        var = stack.var[t, jy - B:jy + B + 1, jx - B:jx + B + 1].astype(np.float64)
        good = np.isfinite(cut) & np.isfinite(var) & (var > 0)
        w = np.where(good, 1 / np.where(good, var, 1), 0.0)
        num += np.where(good, cut, 0.0) * w
        den += w
        cnt += good
        n += 1
    if not n:
        return None
    sig = float(np.median(stack.sigma_psf[idx]))
    k = gaussian_filter(num, sig) * 4 * np.pi * sig ** 2
    v = gaussian_filter(den, sig / np.sqrt(2)) * 4 * np.pi * sig ** 2 / 2
    with np.errstate(invalid="ignore", divide="ignore"):
        snr = np.where(den > 0, k / np.sqrt(v), np.nan)
    full = gaussian_filter((cnt >= n).astype(float), sig) > 0.999      # bright-star residuals sit next to masks
    snr[~full] = np.nan
    snr[:3, :], snr[-3:, :], snr[:, :3], snr[:, -3:] = np.nan, np.nan, np.nan, np.nan
    return snr


def _refine_offset(stack, track, idx, half, min_snr):
    """Look for the object within `half` px of the track in the epochs idx (same motion, shifted). For nights made
    of separate visits hours apart (CFHT queue data) the search's straight line can be ~100 px off in the visit
    that contributed less signal (2010 KQ72, 2018-12-09). Score = the lower S/N of the two halves of the epochs:
    a moving object is at the same moving-frame spot in both, a static residual (smeared into a streak) is not.
    Returns (dx, dy, score) or None."""
    B = half + 3
    if len(idx) < 4:
        return None
    m1 = _snr_map(stack, track, idx[: len(idx) // 2], B)
    m2 = _snr_map(stack, track, idx[len(idx) // 2:], B)
    if m1 is None or m2 is None:
        return None
    score = np.fmin(m1, m2)
    score[np.isnan(m1) | np.isnan(m2)] = np.nan
    if not np.isfinite(score).any():
        return None
    py, px = np.unravel_index(np.nanargmax(score), score.shape)
    best = float(score[py, px])
    here = float(np.nanmax(score[B - 2:B + 3, B - 2:B + 3])) if np.isfinite(score[B - 2:B + 3, B - 2:B + 3]).any() \
        else -np.inf
    # move only to a clearly better spot: noise peaks in a 300x300 px box easily reach S/N ~4
    if best < max(min_snr, here + 3.0):
        return None
    return px - B, py - B, best


def measure_nights(stack, track, min_snr=5.0, groups=None, refine_px=0):
    """track: (T,2) geocentric grid pixel positions of the candidate (from the run).
    Returns a list of per-night (or per-group, e.g. segments of one night) measurements.
    refine_px > 0: per group, first look for the object within that many pixels of the track (same motion,
    shifted): used for CFHT nights of separate visits. Each measurement then records the shift (shift_px)."""
    nights = night_of(stack.times) if groups is None else np.asarray(groups)
    track = np.asarray(track, dtype=float)
    out = []
    for n in np.unique(nights):
        idx = np.where(nights == n)[0]
        shift = (0, 0)
        if refine_px:
            r = _refine_offset(stack, track, idx, int(refine_px), min_snr)
            if r is not None:
                shift = r[:2]
                track = track.copy()
                track[idx] += np.array(shift, dtype=float)
        tref = float(np.mean(stack.times[idx]))
        # local linear motion within the night (exact for 1 epoch)
        if len(idx) > 1:
            A = np.vstack([stack.times[idx] - tref, np.ones(len(idx))]).T
            cx, *_ = np.linalg.lstsq(A, track[idx, 0], rcond=None)
            cy, *_ = np.linalg.lstsq(A, track[idx, 1], rcond=None)
            pref = np.array([cx[1], cy[1]])
        else:
            pref = track[idx[0]].copy()
        ix, iy = int(round(pref[0])), int(round(pref[1]))
        H, W = stack.shape
        if not (R + 3 <= ix < W - R - 3 and R + 3 <= iy < H - R - 3):
            continue
        num = np.zeros((2 * R + 1, 2 * R + 1))
        den = np.zeros_like(num)
        used = []
        o_ref = pref - np.array([ix, iy])           # object offset from stacked-stamp centre
        for t in idx:
            jx, jy = int(round(track[t, 0])), int(round(track[t, 1]))
            if not (R + 3 <= jx < W - R - 3 and R + 3 <= jy < H - R - 3):
                continue
            cut = stack.sci[t, jy - R - 2:jy + R + 3, jx - R - 2:jx + R + 3].astype(np.float64)
            var = stack.var[t, jy - R - 2:jy + R + 3, jx - R - 2:jx + R + 3].astype(np.float64)
            good = np.isfinite(cut) & np.isfinite(var)
            if good[2:-2, 2:-2].mean() < 0.8:
                continue
            w = np.where(good, 1 / var, 0.0)
            cut = np.where(good, cut, 0.0)
            o_t = track[t] - np.array([jx, jy])     # object offset from this cutout's centre (|o| <= 0.5)
            sx, sy = o_ref - o_t                    # sub-pixel shift that aligns the object
            num += nd_shift(cut * w, (sy, sx), order=1, mode="constant")[2:-2, 2:-2]
            den += nd_shift(w, (sy, sx), order=1, mode="constant")[2:-2, 2:-2]
            used.append(t)
        if not used:
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            img = np.where(den > 0, num / den, np.nan)
        sig0 = float(np.median(stack.sigma_psf[used]))
        f = fit_psf(img, den, sig0)
        if f is None or not np.isfinite(f["eflux"]) or f["flux"] <= 0:
            continue
        snr = f["flux"] / f["eflux"]
        if snr < min_snr:
            continue
        # stacked-stamp pixel R <-> grid pixel (ix, iy) at tref
        gx = ix - R + f["x"]
        gy = iy - R + f["y"]
        sky = stack.wcs.pixel_to_world(gx, gy)
        ex_as, ey_as = f["ex"] * stack.pixscale, f["ey"] * stack.pixscale
        out.append(dict(night=int(n), mjd=tref, n_img=len(used), ra=float(sky.ra.deg), dec=float(sky.dec.deg),
                        rms_ra=float(ex_as), rms_dec=float(ey_as), corr=float(f["cxy"]),
                        mag=float(ZP_COMMON - 2.5 * np.log10(f["flux"])), rms_mag=float(1.0857 / snr),
                        snr=float(snr), seeing=float(f["fwhm"] * stack.pixscale), exp=stack.exptime * len(used),
                        x=float(gx), y=float(gy), pred_x=float(pref[0]), pred_y=float(pref[1]),
                        shift_px=float(np.hypot(*shift))))
    return out


# ------------------------------------------------------------------ ADES PSV
PLACEHOLDER = "FILL_ME"
DECAM_HEADER = {
    "version": "2022",                     # VERIFY
    "observatory": {"mpcCode": "W84", "name": "Cerro Tololo-DECam"},
    "submitter": {"name": PLACEHOLDER, "institution": ""},
    "observers": [PLACEHOLDER],            # VERIFY: archival data -> the observing team (OBSERVER/PROPOSER keywords)
    "measurers": [PLACEHOLDER],
    "telescope": {"name": "Blanco 4-m", "design": "Reflector", "aperture": "4.0", "detector": "CCD",
                  "pixelScale": "0.263"},
    "software": {"astrometry": "DECam Community Pipeline WCS; PSF fit on shift-and-stack segments (asteroid-hunt)",
                 "objectDetection": "KBMOD-style shift-and-stack (asteroid-hunt)"},
    "fundingSource": "",
    "comment": ["Measured on public DECam images (NOIRLab Astro Data Archive), differenced against the night's "
                "median; positions from shift-and-stack along the fitted motion. This work used data obtained "
                "with the Dark Energy Camera (DECam)."],  # VERIFY: full NOIRLab/DES acknowledgement text
    "obs": {
        "mode": "CCD",
        "astCat": "Gaia2",                 # VERIFY: catalogue of the CP astrometric solution (Gaia DR2 or DR3)
        "band": "R",                       # VERIFY: MPC band code for DECam VR (wide band) / r
        "photCat": "PS1_DR1",              # MPC code (plain "PS1" is rejected)
        "notes": "",
    },
}

CFHT_HEADER = {          # CFHT MegaCam (archival, CADC). Drafts only: every VERIFY item is checked by hand first
    "version": "2022",
    "observatory": {"mpcCode": "568", "name": "Mauna Kea"},
    "submitter": {"name": PLACEHOLDER, "institution": ""},
    "observers": ["auto"],                 # VERIFY: queue-observed archival data, no observer names in the images
    "measurers": [PLACEHOLDER],
    "telescope": {"name": "CFHT 3.6-m", "design": "Reflector", "aperture": "3.6", "detector": "CCD",
                  "pixelScale": "0.187"},
    "software": {"astrometry": "Elixir WCS, frames registered on stars; PSF fit on shift-and-stack segments "
                               "(asteroid-hunt)",
                 "objectDetection": "KBMOD-style shift-and-stack (asteroid-hunt)"},
    "fundingSource": "",
    "comment": ["Measured on public CFHT MegaCam images (CADC), differenced against the night's median. Based on "
                "observations obtained with MegaPrime/MegaCam at CFHT."],  # VERIFY: full CFHT/CADC acknowledgement
    "obs": {
        "mode": "CCD",
        "astCat": "Gaia2",                 # VERIFY: reference catalogue of the Elixir solution
        "band": "auto",
        "photCat": "PS1_DR1",              # VERIFY: CFHT magnitudes are on PHOT_C (photometric nights only)
        "notes": "",
    },
}

DEFAULT_HEADER = {
    "version": "2022",                     # VERIFY: README of IAU-ADES says v2017 -> v2022 (25-Apr-2022)
    "observatory": {"mpcCode": "I41", "name": "Palomar Mountain--ZTF"},
    "submitter": {"name": PLACEHOLDER, "institution": ""},          # initials then surname, e.g. "J. Doe"
    "observers": [PLACEHOLDER],            # who took the data. Decide with MPC guidance for archival ZTF data
    "measurers": [PLACEHOLDER],            # you (initials then surname)
    "telescope": {"name": "Palomar 48-inch Samuel Oschin Schmidt", "design": "Schmidt", "aperture": "1.2",
                  "detector": "CCD", "pixelScale": "1.01"},
    "software": {"astrometry": "ZTF pipeline WCS; PSF fit on nightly shift-and-stack (asteroid-hunt)",
                 "objectDetection": "KBMOD shift-and-stack (asteroid-hunt)"},
    "fundingSource": "",
    "comment": ["Measured on public ZTF difference images (IRSA); positions from nightly shift-and-stack "
                "along the fitted motion. We acknowledge the Zwicky Transient Facility."],
    "obs": {
        "mode": "CCD",
        "astCat": "Gaia2",                 # VERIFY: ZTF astrometry is calibrated to Gaia DR2; MPC code list
        "band": "r",                       # VERIFY: MPC band code for ZTF r
        "photCat": "PS1_DR1",              # MPC code; ZTF zero points are calibrated to Pan-STARRS1; MPC code list
        "notes": "",                       # VERIFY: MPC note code for stacked measurements, if any
    },
}


def load_header(path, default=None):
    p = Path(path)
    if not p.exists():
        p.write_text("# ADES header for MPC submissions. Fill every FILL_ME; check every VERIFY item.\n"
                     + yaml.safe_dump(default or DEFAULT_HEADER, sort_keys=False))
        raise SystemExit(f"Created {p}. Fill in the FILL_ME fields (and check VERIFY items), then rerun.")
    h = yaml.safe_load(p.read_text())
    bad = [k for k, v in _walk(h) if isinstance(v, str) and PLACEHOLDER in v]
    if bad:
        raise SystemExit(f"{p}: still has {PLACEHOLDER} in: {', '.join(bad)}")
    return h


def _walk(d, pre=""):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from _walk(v, f"{pre}{k}.")
    elif isinstance(d, list):
        for i, v in enumerate(d):
            yield from _walk(v, f"{pre}{i}.")
    else:
        yield pre.rstrip("."), d


def trksub(run_name, cand_id):
    """8 alphanumeric characters, stable per (run, candidate)."""
    h = zlib.crc32(f"{run_name}:{cand_id}".encode()) & 0xFFFFFFFF
    s = ""
    for _ in range(6):
        h, r = divmod(h, 36)
        s += "0123456789abcdefghijklmnopqrstuvwxyz"[r]
    return "ah" + s


def _fmt_time(mjd):
    return Time(mjd, format="mjd", scale="utc").isot[:22] + "Z"   # 0.01 s


def validate_record(r):
    err = []
    if not re.fullmatch(r"[A-Za-z0-9]{1,8}", r["trkSub"]):
        err.append("trkSub must be 1-8 alphanumeric")
    if not (0 <= float(r["ra"]) < 360):
        err.append("ra out of range")
    if not (-90 <= float(r["dec"]) <= 90):
        err.append("dec out of range")
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,6})?Z", r["obsTime"]):
        err.append("obsTime format")
    for k in ("rmsRA", "rmsDec"):
        if k in r and not (0 < float(r[k]) and len(r[k]) <= 7):
            err.append(f"{k} must be positive, <=7 chars")
    if "mag" in r and not (-5 <= float(r["mag"]) <= 35):
        err.append("mag range")
    if len(r.get("remarks", "")) > MAX_TEXT:
        err.append(f"remarks > {MAX_TEXT} chars")
    for k in ("mode", "stn", "astCat", "obsTime", "ra", "dec"):
        if not r.get(k):
            err.append(f"missing required {k}")
    return err


MAX_TEXT = 100      # MPC ADES schema: free-text values (comment lines, remarks, ...) are at most 100 characters


def to_psv(header, records):
    L = [f"# version={header['version']}", "# observatory", f"! mpcCode {header['observatory']['mpcCode']}"]
    if header["observatory"].get("name"):
        L.append(f"! name {header['observatory']['name']}")
    L += ["# submitter", f"! name {header['submitter']['name']}"]
    if header["submitter"].get("institution"):
        L.append(f"! institution {header['submitter']['institution']}")
    if header.get("observers"):
        L.append("# observers")
        L += [f"! name {n}" for n in header["observers"]]
    L.append("# measurers")
    L += [f"! name {n}" for n in header["measurers"]]
    L.append("# telescope")
    L += [f"! {k} {v}" for k, v in header["telescope"].items() if v != ""]
    if header.get("software"):
        L.append("# software")
        L += [f"! {k} {v}" for k, v in header["software"].items() if v]
    if header.get("fundingSource"):
        L.append(f"# fundingSource {header['fundingSource']}")
    if header.get("comment"):
        L.append("# comment")
        import textwrap                     # ADES: each comment line <= 100 characters (MPC schema)
        L += [f"! line {part}" for c in header["comment"] for part in textwrap.wrap(c, MAX_TEXT)]
    long = [ln for ln in L if ln.startswith("! ") and len(ln.split(" ", 2)[-1]) > MAX_TEXT]
    if long:
        raise ValueError(f"ADES header values longer than {MAX_TEXT} characters (MPC rejects them): {long}")
    cols = ["trkSub", "mode", "stn", "obsTime", "ra", "dec", "rmsRA", "rmsDec", "rmsCorr", "astCat",
            "mag", "rmsMag", "band", "photCat", "logSNR", "seeing", "exp", "rmsFit", "nStars", "notes", "remarks"]
    cols = [c for c in cols if any(r.get(c, "") != "" for r in records)]
    w = {c: max(len(c), *(len(str(r.get(c, ""))) for r in records)) for c in cols}
    L.append("|".join(c.ljust(w[c]) for c in cols))
    for r in records:
        L.append("|".join(str(r.get(c, "")).ljust(w[c]) for c in cols))
    return "\n".join(L) + "\n"


def build_records(header, meas, tsub, ast_rms_arcsec=None, n_stars=None, images="ZTF 30s difference images",
                  rms_floor=0.05):
    o = header["obs"]
    recs = []
    for m in meas:
        r = {"trkSub": tsub, "mode": o["mode"], "stn": header["observatory"]["mpcCode"], "obsTime": _fmt_time(m["mjd"]),
             "ra": f"{m['ra']:.6f}", "dec": f"{m['dec']:+.6f}".replace("+", ""),
             # random (measurement) component, per spec; at least rms_floor (a conservative minimum for faint
             # detections; scatter must be judged against an orbit fit with observer positions, not a line)
             "rmsRA": f"{max(m['rms_ra'], rms_floor):.3f}", "rmsDec": f"{max(m['rms_dec'], rms_floor):.3f}",
             "rmsCorr": f"{m['corr'] + 0.0:.3f}".replace("-0.000", "0.000"), "astCat": o["astCat"],
             "mag": f"{m['mag']:.2f}", "rmsMag": f"{m['rms_mag']:.2f}", "band": o["band"], "photCat": o["photCat"],
             "logSNR": f"{np.log10(m['snr']):.2f}", "seeing": f"{m['seeing']:.1f}", "exp": f"{int(round(m['exp']))}",
             "notes": o.get("notes", ""),
             "remarks": f"Shift-and-stack of {m['n_img']} {images} along fitted motion; mean epoch"}
        if ast_rms_arcsec:
            r["rmsFit"] = f"{ast_rms_arcsec:.2f}"
        if n_stars:
            r["nStars"] = str(int(n_stars))
        recs.append(r)
    return recs
