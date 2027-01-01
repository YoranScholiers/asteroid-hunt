"""Merge candidates across hypotheses, compute quality metrics, match known objects, write a report."""
import html
import json
import os
import threading
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table
from astropy.time import Time

from . import locks
from .names import is_owner, touches
from .stack import ZP_COMMON

STAMP_R = 12


def tracks(cands, shifts, zt):
    """Corrected-frame (x0,y0,vx,vy) + shifts -> native geocentric tracks (N,T,2)."""
    c = np.asarray(cands)
    gx = c[:, 0:1] + c[:, 2:3] * zt[None] - shifts[None, :, 0]
    gy = c[:, 1:2] + c[:, 3:4] * zt[None] - shifts[None, :, 1]
    return np.stack([gx, gy], -1)


def merge(results, zt, radius=4.0):
    """results: list of (refined (N,NCOL), shifts, dist). Same object found under several hypotheses
    -> keep highest lh. Compare geocentric positions at start, middle and end."""
    allc = []
    for ref, shifts, dist in results:
        if len(ref) == 0:
            continue
        tr = tracks(ref[:, :4], shifts, zt)
        for i in range(len(ref)):
            allc.append(dict(x0=ref[i, 0], y0=ref[i, 1], vx=ref[i, 2], vy=ref[i, 3], lh=float(ref[i, 4]),
                             flux=float(ref[i, 5]), nobs=int(ref[i, 6]), lh_a=float(ref[i, 7]),
                             lh_b=float(ref[i, 8]), exp_a=float(ref[i, 9]), exp_b=float(ref[i, 10]),
                             dist=dist, track=tr[i]))
    if not allc:
        return []
    from .search import nms_tracks
    keep = nms_tracks(np.stack([c["track"] for c in allc]), [c["lh"] for c in allc], radius=radius, frac=0.3)
    return [allc[i] for i in keep]


def stamps(stack, track, r=STAMP_R):
    T = len(stack.times)
    out = np.full((T, 2 * r + 1, 2 * r + 1), np.nan, np.float32)
    H, W = stack.shape
    for t in range(T):
        ix, iy = int(round(track[t, 0])), int(round(track[t, 1]))
        x0, x1, y0, y1 = max(ix - r, 0), min(ix + r + 1, W), max(iy - r, 0), min(iy + r + 1, H)
        if x0 >= x1 or y0 >= y1:
            continue
        out[t, y0 - (iy - r):y1 - (iy - r), x0 - (ix - r):x1 - (ix - r)] = stack.sci[t, y0:y1, x0:x1]
    return out


TRAIL_MIN_PX = 1.5          # below this the point-source PSF is already a good match


def _motion_px_day(stack, track):
    zt = np.asarray(stack.zt, float)
    if len(zt) < 2 or zt[-1] - zt[0] <= 0:
        return np.zeros(2)
    return (np.asarray(track[-1], float) - np.asarray(track[0], float)) / (zt[-1] - zt[0])


def trail_length(stack, track):
    """Pixels the object moves during one exposure (its streak length)."""
    return float(np.hypot(*_motion_px_day(stack, track)) * float(getattr(stack, "exptime", 0.0) or 0.0) / 86400.0)


def trail_corr(med, sig, track, stack, r=STAMP_R):
    """Correlation of the median stamp with a PSF smeared along the motion (window grows with the trail)."""
    v = _motion_px_day(stack, track)
    d = v * float(stack.exptime) / 86400.0
    L = float(np.hypot(*d))
    rr = int(min(r, max(3, np.ceil(L / 2 + 2.5 * sig))))
    yy, xx = np.mgrid[-rr:rr + 1, -rr:rr + 1]
    k = max(2, int(np.ceil(L / 0.5)))
    tpl = sum(np.exp(-0.5 * ((xx - a * d[0]) ** 2 + (yy - a * d[1]) ** 2) / sig ** 2) for a in np.linspace(-0.5, 0.5, k))
    core = med[r - rr:r + rr + 1, r - rr:r + rr + 1]
    ok = np.isfinite(core)
    if ok.sum() <= 20 or np.nanstd(core) <= 0:
        return 0.0
    return float(np.corrcoef(core[ok], tpl[ok])[0, 1])


def metrics(stack, c):
    st = stamps(stack, c["track"])
    r = STAMP_R
    with np.errstate(all="ignore"):
        mean = np.nanmean(st, 0)
        med = np.nanmedian(st, 0)
    core = med[r - 3:r + 4, r - 3:r + 4]
    sig = float(np.median(stack.sigma_psf))
    yy, xx = np.mgrid[-3:4, -3:4]
    g = np.exp(-0.5 * (xx ** 2 + yy ** 2) / sig ** 2)
    ok = np.isfinite(core)
    psf_corr = float(np.corrcoef(core[ok], g[ok])[0, 1]) if ok.sum() > 20 and np.nanstd(core) > 0 else 0.0
    # fast movers are streaks, not points (2026-12-15): also compare with the PSF smeared along the track's own
    # motion during one exposure; the better of the two counts. Same direction and length as the track only, so
    # a static elongated source (galaxy, bleed) or a streak in another direction gains nothing.
    trail_px = trail_length(stack, c["track"])
    psf_corr_trail = None
    if trail_px >= TRAIL_MIN_PX:
        psf_corr_trail = trail_corr(med, sig, c["track"], stack)
        psf_corr = max(psf_corr, psf_corr_trail)
    cen = st[:, r - 1:r + 2, r - 1:r + 2]
    with np.errstate(all="ignore"):
        per_epoch = np.nansum(cen, axis=(1, 2))
    valid = np.isfinite(cen).all(axis=(1, 2))
    frac_pos = float((per_epoch[valid] > 0).mean()) if valid.any() else 0.0
    # mean vs median coadd agreement: a single bright epoch inflates the mean only
    with np.errstate(all="ignore"):
        mm = float(np.nansum(mean[r - 2:r + 3, r - 2:r + 3]) / max(np.nansum(med[r - 2:r + 3, r - 2:r + 3]), 1e-9))
    mag = ZP_COMMON - 2.5 * np.log10(c["flux"]) if c["flux"] > 0 else np.nan
    # epochs (with data at the centre) where masked pixels lie within 4 px of the track: mask-edge residue
    ctr = np.isfinite(st[:, r, r])
    core9 = st[:, r - 4:r + 5, r - 4:r + 5].reshape(len(st), -1)
    near = (~np.isfinite(core9)).any(1)          # some masked/no-data pixel within 4 px of the track
    near_mask = float((near & ctr).sum() / max(ctr.sum(), 1))
    # is the source also there in epochs AWAY from masks? A real object has the same flux near and far
    # from masked pixels; mask-edge residue (star halos, bleed edges) lives only in the 'near' epochs.
    far = valid & ~near
    nf = int(far.sum())
    if nf >= 3:
        pf = per_epoch[far]
        pa = per_epoch[valid]
        mf, ma = float(np.mean(pf)), float(np.mean(pa))
        sem = float(np.std(pa) / np.sqrt(nf)) if nf > 1 else np.inf
        far_snr = mf / sem if sem > 0 else 0.0
        far_ratio = mf / ma if ma > 0 else 0.0
    else:
        far_snr, far_ratio = 0.0, 0.0
    return dict(psf_corr=psf_corr, trail_px=float(trail_px), frac_pos=frac_pos, mean_med_ratio=mm, mag=float(mag), near_mask=near_mask,
                far_epochs=nf, far_snr=float(far_snr), far_ratio=float(far_ratio),
                seen=(int(np.argmax(ctr)), len(ctr) - 1 - int(np.argmax(ctr[::-1]))) if ctr.any() else None), st, mean, med


# ---- dot check (--dot-check, default for single-night DECam searches since 2026-12-27): a dot has dark sky around it ----
# psf_corr only asks whether the middle of the stacked picture LOOKS like a dot; a track that runs along a stripe of sky
# light (detector edge under cloud, 2019-07-05) passes it, and every other cut too, because the light is really there in
# every image. So also measure the light right beside the lead, in the same way as the lead itself.
BESIDE_MAX = 0.5            # a spot beside the lead may have at most this share of the lead's own light
BESIDE_DIST = 3.5           # distance of those spots, in PSF sigmas (beyond the ends of the streak)
BESIDE_N = 12               # directions looked at
BESIDE_R_MAX = 40           # px: largest picture cut out for it


def _spot(yy, xx, cx, cy, d, sig):
    """A PSF at (cx, cy), smeared along d (px moved during one exposure)."""
    k = max(1, int(np.ceil(np.hypot(*d) / 0.5)))
    ends = np.linspace(-0.5, 0.5, k) if k > 1 else [0.0]
    return sum(np.exp(-0.5 * ((xx - cx - a * d[0]) ** 2 + (yy - cy - a * d[1]) ** 2) / sig ** 2) for a in ends) / k


def _light(im, tpl):
    """Best-fit brightness of `tpl` in `im`, NaN when half of it or more is masked."""
    ok, w = np.isfinite(im), tpl * tpl
    if w[ok].sum() <= 0.5 * w.sum():
        return np.nan
    return float((im[ok] * tpl[ok]).sum() / w[ok].sum())


def beside_light(med, sig, d=(0.0, 0.0)):
    """Light beside the lead / light of the lead, in the stack that moves along with it. A dot: ~0; a stripe, an edge
    or a patch of uneven sky: ~1. It is the SECOND brightest of BESIDE_N directions, so one star or cosmic ray next to
    a real object does not count against it, while a stripe always has two bright sides. NaN = can't tell (masked)."""
    r = med.shape[0] // 2
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    L = float(np.hypot(*d))
    d = np.asarray(d, float) if L >= TRAIL_MIN_PX else np.zeros(2)
    u = d / L if L >= TRAIL_MIN_PX else d
    own = _light(med, _spot(yy, xx, 0, 0, d, sig))
    if not np.isfinite(own):
        return np.nan
    if own <= 0:
        return 99.0
    side = []
    for a in np.arange(BESIDE_N) * 2 * np.pi / BESIDE_N:
        e = np.array([np.cos(a), np.sin(a)])
        q = BESIDE_DIST * sig + abs(float(e @ u)) * L / 2
        side.append(_light(med, _spot(yy, xx, q * e[0], q * e[1], (0.0, 0.0), sig)) if q <= r - sig else np.nan)
    side = np.sort([s for s in side if np.isfinite(s)])
    return float(side[-2] / own) if len(side) >= 2 else np.nan


def dot_check(stack, c, cut=False):
    """c["beside"] for a track that passes the other cuts; with cut=True it must be a dot to keep passing."""
    sig = float(np.median(stack.sigma_psf))
    d = _motion_px_day(stack, c["track"]) * float(getattr(stack, "exptime", 0.0) or 0.0) / 86400.0
    r = int(np.ceil((BESIDE_DIST + 1.5) * sig + np.hypot(*d) / 2))
    r = min(max(r, STAMP_R), BESIDE_R_MAX)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(stamps(stack, c["track"], r), 0)
    c["beside"] = beside_light(med, sig, d)
    c["dot_ok"] = not c["beside"] > BESIDE_MAX          # can't tell (NaN) = no objection
    if cut and not c["dot_ok"]:
        c["pass"] = False
    return c


SPLIT_NSIG = 3.0
SPLIT_FRAC = 0.3


def classify(c, lh_min, min_obs, near_mask_max=0.25, far_snr_min=None):
    """near_mask_max: tracks near masked pixels in more epochs than this need extra evidence, or fail.
    far_snr_min (DECam): that evidence = the source seen at >= this S/N in >= 5 epochs away from masks
    (calibrated on injections: 95% have far S/N >= 7.7; partial/duplicate tracks and mask residue ~3)."""
    # split-half consistency: for a constant-flux source each half's likelihood is ~N(expected, 1),
    # expected = flux * sqrt(sum phi in that half). A spike or artefact in one half leaves the other
    # half far below expectation. (A fixed fraction rule rejected real objects when one half was
    # observed under a bright moon.)
    # Bright real sources also show systematic half-to-half shortfalls (PSF/flux calibration, light
    # curves), so a half also passes if it reaches SPLIT_FRAC of its expectation. Calibrated on 150
    # injections (keeps 93/98 found) vs real-data noise; faint noise passes either way, the lh cut
    # handles that.
    def half_ok(lh, exp):
        return lh >= exp - SPLIT_NSIG or lh >= SPLIT_FRAC * exp
    mask_ok = c["near_mask"] <= near_mask_max or (
        far_snr_min is not None and c.get("far_epochs", 0) >= 5 and c.get("far_snr", 0.0) >= far_snr_min
        and 0.5 <= c.get("far_ratio", 0.0) <= 2.0)
    c["mask_ok"] = bool(mask_ok)
    c["split_ok"] = bool(half_ok(c["lh_a"], c["exp_a"]) and half_ok(c["lh_b"], c["exp_b"]))
    c["pass"] = bool(c["lh"] >= lh_min and c["nobs"] >= min_obs and c["psf_corr"] >= 0.5
                     and c["frac_pos"] >= 0.6 and 0.3 < c["mean_med_ratio"] < 3.0 and c["split_ok"]
                     and mask_ok)
    return c


# A track rejected ONLY for too few images with data and/or for running beside masked pixels may pass after all when it is a
# clear, strong dot. Chosen and tested 2026-12-31 (scripts/cuts_ab.py); the default for single DECam nights since 2027-01-01 (user's yes).
# First test (50 fields, 2026-12-31): 25 extra false alarms, all on the cloudy, stripy 2019-07-05, none of them with dark sky all
# around and above zero in 4 of 5 images; 98% of the extra fakes are. Hence the last two limits.
CLEAR_LH, CLEAR_PSF, CLEAR_OBS = 12.0, 0.7, (6, 0.3)      # signal, shape, images with data: at least 6 and 30%
CLEAR_POS, CLEAR_BESIDE = 0.8, 0.18


def clear_dot(c, n_epochs, lh_min=10.0):
    """After classify: c["clear_dot"] = passes only thanks to this rule; then c["pass"] is set too."""
    few = c["nobs"] >= max(CLEAR_OBS[0], int(np.ceil(CLEAR_OBS[1] * n_epochs)))
    c["clear_dot"] = bool(not c["pass"] and few and c["lh"] >= max(lh_min, CLEAR_LH) and c["psf_corr"] >= CLEAR_PSF
                       and c["frac_pos"] >= CLEAR_POS and 0.3 < c["mean_med_ratio"] < 3.0 and c["split_ok"])
    c["pass"] = c["pass"] or c["clear_dot"]
    return c


def clear_sky(c):
    """After dot_check: this rule needs really dark sky around the dot; can't tell (NaN) = no."""
    if c.get("clear_dot") and not c["beside"] <= CLEAR_BESIDE:
        c["clear_dot"] = c["pass"] = False
    return c


def sky_positions(stack, c):
    return stack.wcs.pixel_to_world(c["track"][:, 0], c["track"][:, 1])


def _skybot(cen, radius, tmid, station):
    """SkyBoT's known objects (QTable) or None = nothing there. Answers are kept for mpc.CACHE_DAYS days: tests and
    repeats of a search ask the same question again."""
    from astropy.table import QTable
    from astroquery.imcce import Skybot
    from . import mpc
    f = mpc._cache_file("skybot", [round(float(cen.ra.deg), 5), round(float(cen.dec.deg), 5), round(radius, 5),
                                   round(float(tmid), 6), station]).with_suffix(".ecsv")
    if f.exists() and time.time() - f.stat().st_mtime < mpc.CACHE_DAYS * 86400:
        t = QTable.read(f)
        return t if len(t) else None
    try:
        t = Skybot.cone_search(cen, radius * u.deg, Time(tmid, format="mjd"), location=station)
    except RuntimeError as e:
        if "no solar system object" not in str(e).lower() and "no object" not in str(e).lower():
            raise
        t = None
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f".part{os.getpid()}")
    (t if t is not None else QTable(names=["Name"], dtype=[str])).write(tmp, format="ascii.ecsv", overwrite=True)
    tmp.replace(f)
    return t if t is not None and len(t) else None      # an empty table = nothing there; a failure raises


def _with_rotation(t, tmid, location):
    """SkyBoT's positions are for the station, its speeds for the Earth's centre: add what the Earth's rotation does to
    the apparent speed (up to ~2"/h for main-belt asteroids). Slow asteroids missed their name by it (2017 HJ27: 1.5"/h
    instead of 3.1; checked against JPL Horizons on 6 objects, within 0.07"/h, 2026-12-29)."""
    if t is None or "geodist" not in t.colnames:
        return t
    _, v = location.get_gcrs_posvel(Time(tmid, format="mjd"))
    v = v.xyz.to_value(u.au / u.h)
    ra, de = t["RA"].to_value(u.rad), t["DEC"].to_value(u.rad)
    k = u.rad.to(u.arcsec) / t["geodist"].to_value(u.au)
    t = t.copy()
    t["RA_rate"] = t["RA_rate"].to(u.arcsec / u.h) - k * (v[1] * np.cos(ra) - v[0] * np.sin(ra)) * u.arcsec / u.h
    t["DEC_rate"] = t["DEC_rate"].to(u.arcsec / u.h) - k * (
        v[2] * np.cos(de) - np.sin(de) * (v[0] * np.cos(ra) + v[1] * np.sin(ra))) * u.arcsec / u.h
    return t


def known_objects(stack, log=print):
    """SkyBoT cone search covering the quadrant at the middle epoch.
    Returns (table or None, tmid, ok). ok=False means the check could not be done (service error):
    candidates must then be treated as UNCHECKED, never as new."""
    H, W = stack.shape
    cen = stack.wcs.pixel_to_world(W / 2, H / 2)
    tmid = stack.times[len(stack.times) // 2]
    corners = stack.wcs.pixel_to_world([0, W, W, 0], [0, 0, H, H])
    radius = float(max(cen.separation(corners).deg)) + 0.05      # whole image + margin
    for attempt in range(3):
        try:
            with locks.named("skybot", "known asteroids"):       # one question at a time over all our jobs
                t = _skybot(cen, radius, tmid, stack.mpc_code)
            if t is None:
                log("SkyBoT: no known objects in the field")
                return None, tmid, True
            log(f"SkyBoT: {len(t)} known objects within {radius:.2f} deg at MJD {tmid:.3f} (station {stack.mpc_code})")
            return _with_rotation(t, tmid, stack.location), tmid, True
        except Exception as e:      # noqa: BLE001 - whatever is wrong with the service
            err = e
        if attempt < 2:          # no wait after the last try: the GPU is held meanwhile (2026-12-29)
            time.sleep(30 * (attempt + 1))
    log(f"SkyBoT FAILED ({err.__class__.__name__}: {str(err)[:120]}); trying JPL sb_ident instead")
    try:
        t = known_from_jpl(stack, cen, corners, tmid)
        log(f"JPL sb_ident (SkyBoT fallback): {len(t)} known objects in the field at MJD {tmid:.3f}")
        return (t if len(t) else None), tmid, True
    except Exception as e:      # noqa: BLE001 - any failure means: not checked
        log(f"JPL sb_ident FAILED too ({e.__class__.__name__}: {str(e)[:120]}): candidates marked UNCHECKED")
    return None, tmid, False


class KnownLookup:
    """known_objects() in the background, so the service answers while the search runs. result() waits for it."""

    def __init__(self, stack):
        # its own small copy: the search may shuffle or free the images meanwhile
        view = SimpleNamespace(shape=tuple(stack.shape), wcs=stack.wcs.deepcopy(), times=np.array(stack.times),
                               mpc_code=stack.mpc_code, location=stack.location)
        self.lines, self.out, self.err = [], None, None

        def run():
            try:
                self.out = known_objects(view, log=self.lines.append)
            except BaseException as e:      # noqa: BLE001 - raised again in result()
                self.err = e
        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def result(self, log=print):
        self.thread.join()
        for m in self.lines:
            log(m)
        if self.err is not None:
            raise self.err
        return self.out


def free_images(stack):
    """Drop the images of a searched stack (up to 14 GB) but keep its size, times and sky positions for the report."""
    stack.usable = np.isfinite(stack.sci).mean(0, dtype=np.float32)       # share of the epochs with data, per pixel
    blank = np.broadcast_to(np.float32(np.nan), stack.sci.shape)
    stack.sci = stack.var = blank
    stack.__dict__.pop("_binned_by", None)


def _jpl_name(raw):
    """sb_ident names -> (SkyBoT-style name, number): '433 Eros (A898 PA)' -> ('Eros', 433),
    '12345 (2000 AB1)' -> ('2000 AB1', 12345), '(2019 QE112)' -> ('2019 QE112', None)."""
    import re
    raw = raw.strip()
    m = re.match(r"^(\d+)\s+(.*?)\s*(?:\((.+)\))?$", raw)
    if m:
        num, nm, des = int(m.group(1)), m.group(2).strip(), (m.group(3) or "").strip()
        return (nm or des or str(num)), num
    m = re.match(r"^\((.+)\)$", raw)
    return (m.group(1).strip() if m else raw), None


def known_from_jpl(stack, cen, corners, tmid):
    """Known objects from JPL's Small-Body Identification API, as a table with SkyBoT's columns (Name, Number,
    Type, RA, DEC, RA_rate, DEC_rate, V) but no posunc: JPL gives none for these positions, so match_known keeps to its
    20" (633 real detections lie within 8.1", 99% within 2.6"). Until 2026-12-27 the error of JPL's rough first pass
    (~4 degrees) stood in for it: every lead within 10' that moved alike got a known asteroid's name. Same cache and politeness as mpc-check (hunt/mpc.py)."""
    from astropy.table import QTable
    from .mpc import sb_ident
    dra, dde = cen.spherical_offsets_to(corners)
    hw_ra = float(np.max(np.abs(dra.deg))) + 0.02
    hw_de = float(np.max(np.abs(dde.deg))) + 0.02
    rows, _ = sb_ident(float(cen.ra.deg), float(cen.dec.deg), hw_ra, hw_de, float(tmid), stack.mpc_code)
    names = [_jpl_name(r["name"]) for r in rows]
    t = QTable()          # Quantity columns, like the SkyBoT result
    t["Name"] = [n for n, _ in names]
    t["Number"] = [num if num is not None else 0 for _, num in names]
    t["Type"] = ["?"] * len(rows)
    t["RA"] = np.array([r["ra"] for r in rows], float) * u.deg
    t["DEC"] = np.array([r["dec"] for r in rows], float) * u.deg
    t["RA_rate"] = np.array([r["ra_rate"] for r in rows], float) * u.arcsec / u.h
    t["DEC_rate"] = np.array([r["dec_rate"] for r in rows], float) * u.arcsec / u.h
    t["V"] = np.array([r["V"] for r in rows], float)
    return t


def _cand_motion(stack, c, imid):
    """Geocentric apparent motion at the middle epoch, arcsec/h in (RA*cos(Dec), Dec)."""
    T = len(stack.times)
    i0, i1 = max(0, imid - 2), min(T - 1, imid + 2)
    if i1 == i0:
        return np.array([np.nan, np.nan])
    a = stack.wcs.pixel_to_world(c["track"][i0, 0], c["track"][i0, 1])
    b = stack.wcs.pixel_to_world(c["track"][i1, 0], c["track"][i1, 1])
    dt_h = (stack.times[i1] - stack.times[i0]) * 24
    dra, ddec = a.spherical_offsets_to(b)
    return np.array([dra.to(u.arcsec).value, ddec.to(u.arcsec).value]) / dt_h


def match_known(stack, cands, known, tmid, ok=True, radius_arcsec=20.0, rate_tol=0.3, rate_floor=1.0):
    """Label candidates that match a known object in position AND motion.
    radius = max(20", 3 x SkyBoT position uncertainty, capped at 10'); motion must agree within
    max(30 %, 1"/h).
    An uncertain orbit widens the radius, but an asteroid is in one place only: once a lead is that asteroid (names.is_owner),
    a lead further away gets it only when its track touches that one (a copy, names.touches). Else it stays unknown and is
    checked like any other (2027-01-01: 26 clear dots 60-370" away had the name of an asteroid found elsewhere in the image)."""
    for c in cands:
        c["checked"] = ok
    if not ok or known is None or len(known) == 0:
        return
    imid = int(np.argmin(np.abs(stack.times - tmid)))
    kc = SkyCoord(known["RA"], known["DEC"])
    krate = np.column_stack([known["RA_rate"].to(u.arcsec / u.h).value, known["DEC_rate"].to(u.arcsec / u.h).value])
    unc = known["posunc"].to(u.arcsec).value if "posunc" in known.colnames else np.zeros(len(known))
    rad = np.clip(np.maximum(radius_arcsec, 3 * np.nan_to_num(unc)), radius_arcsec, 600)
    # SkyBoT positions are for tmid; candidate position interpolated to tmid
    found, owner = [], {}
    for c in cands:
        p = stack.wcs.pixel_to_world(np.interp(tmid, stack.times, c["track"][:, 0]),
                                     np.interp(tmid, stack.times, c["track"][:, 1]))
        sep = p.separation(kc).arcsec
        mv = _cand_motion(stack, c, imid)
        dv = np.hypot(*(krate - mv[None]).T)
        good = (sep < rad) & (dv < np.maximum(rate_tol * np.hypot(*krate.T), rate_floor))
        found.append((c, sep, dv, good))
        if good.any():
            j = int(np.argmin(np.where(good, sep, np.inf)))
            if is_owner(sep[j], c.get("lh", 0), c.get("pass")) and c["lh"] > owner.get(j, {"lh": -np.inf})["lh"]:
                owner[j] = c
    for c, sep, dv, good in found:
        for j in np.flatnonzero(good & (sep >= radius_arcsec)):
            if j in owner and not touches(c["track"], owner[j]["track"]):
                good[j] = False
        if good.any():
            j = int(np.argmin(np.where(good, sep, np.inf)))
            c["known"] = str(known["Name"][j])
            c["known_type"] = str(known["Type"][j])
            c["known_V"] = float(known["V"][j]) if np.isfinite(float(known["V"][j])) else None
            c["known_sep"] = float(sep[j])
            c["known_dv"] = float(dv[j])


_HALF_MONTH = "ABCDEFGHJKLMNOPQRSTUVWXY"      # provisional designation letters (no I): A = Jan 1-15, B = Jan 16-31, ...


def discovered_after(name, number, mjd_obs):
    """True if an unnumbered object's provisional designation (e.g. '2023 TW161': first half of October 2023)
    dates from after the observation: its position then is an extrapolation of a short arc (2023 TW161: 7-day
    arc, SkyBoT and JPL 30 deg apart for 2023-09-16). Such objects are no fair test of the search."""
    import re
    from astropy.time import Time
    try:
        if number is not None and str(number).strip() not in ("", "--", "0", "None") and int(float(str(number))) > 0:
            return False                     # numbered: multi-opposition orbit
    except ValueError:
        pass
    m = re.match(r"^\(?(\d{4}) ([A-HJ-Y])[A-HJ-Z]\d*\)?$", str(name).strip())
    if not m:
        return False
    year, k = int(m.group(1)), _HALF_MONTH.index(m.group(2))
    start = Time(f"{year}-{k // 2 + 1:02d}-{1 if k % 2 == 0 else 16:02d}").mjd
    return start > float(mjd_obs)


ORBIT_UNC_MAX = 60.0        # arcsec (3 sigma, JPL): a worse position is no fair test of the search


def orbit_uncertainty(name, tmid, station):
    """JPL Horizons' 3-sigma position error of a known asteroid at that moment, in arcsec (kept like the other answers).
    SkyBoT's own error is no use for this: 0.001" for 2005 GW210 on 2016-04-25, whose place JPL can't tell at all."""
    from . import mpc

    def ask():
        from astroquery.jplhorizons import Horizons
        with locks.named("jpl", "horizons"):
            e = Horizons(id=name, location=station, epochs=[float(tmid) + 2400000.5], id_type="smallbody").ephemerides()
        return dict(unc=float(np.hypot(float(e["RA_3sigma"][0]), float(e["DEC_3sigma"][0]))))
    j, _ = mpc._cached("horizons_unc", [str(name), round(float(tmid), 4), station], ask)
    return j["unc"]


def known_completeness(stack, known, tmid, cands, vel_range_pxday, mag_margin=0.5, log=print, orbit=None):
    """Which known objects SHOULD this search have found, and did it? A free self-test on real data.
    Expected = inside the grid at tmid, V < median maglim + 1.25 log10(N) - mag_margin (stack depth),
    apparent rate within the searched range. `usable`: how much of its path has data (0 = hidden by a mask or a gap).
    found = the search saw it. passed = it also passed the cuts: only then would it have been shown if nobody knew it yet.
    orbit: orbit_uncertainty, asked once for each miss; one with a position error > ORBIT_UNC_MAX is not counted."""
    if known is None or len(known) == 0:
        return []
    H, W = stack.shape
    px, py = stack.wcs.world_to_pixel(SkyCoord(known["RA"], known["DEC"]))
    rate = np.hypot(known["RA_rate"].to(u.arcsec / u.h).value, known["DEC_rate"].to(u.arcsec / u.h).value)
    rate_pxday = rate * 24 / stack.pixscale
    depth = np.nanmedian(stack.maglim) + 1.25 * np.log10(len(stack.times)) - mag_margin
    found = {c.get("known") for c in cands if c.get("known")}
    passed = {c.get("known") for c in cands if c.get("known") and c.get("pass")}
    # inside = on the usable image for >= 70% of the epochs (an object crossing the edge mid-sequence
    # is not a fair test), propagating linearly with the SkyBoT rates
    dt_h = (np.asarray(stack.times) - float(tmid)) * 24.0
    dra = known["RA_rate"].to(u.arcsec / u.h).value / 3600.0   # RA*cos(dec) rate, deg/h
    dde = known["DEC_rate"].to(u.arcsec / u.h).value / 3600.0
    ra0 = known["RA"].to_value(u.deg) if hasattr(known["RA"], "unit") and known["RA"].unit else np.asarray(known["RA"], float)
    de0 = known["DEC"].to_value(u.deg) if hasattr(known["DEC"], "unit") and known["DEC"].unit else np.asarray(known["DEC"], float)
    cosd = np.cos(np.radians(de0))
    rows = []
    for k in range(len(known)):
        ra_t = ra0[k] + dra[k] * dt_h / cosd[k]
        de_t = de0[k] + dde[k] * dt_h
        xt, yt = stack.wcs.world_to_pixel(SkyCoord(ra_t, de_t, unit="deg"))
        on = (xt > 50) & (xt < W - 50) & (yt > 50) & (yt < H - 50)
        inside = bool(np.mean(on) >= 0.7)
        v = float(known["V"][k])
        in_rate = vel_range_pxday[0] <= rate_pxday[k] <= vel_range_pxday[1]
        name = str(known["Name"][k])
        later = discovered_after(name, known["Number"][k] if "Number" in known.colnames else None, tmid)
        planet = str(known["Type"][k]).split(">")[0] in ("Planet", "Satellite")     # its glare is masked: no fair test
        expected = bool(inside and np.isfinite(v) and v < depth and in_rate and not later and not planet)
        usable = 0.0
        if inside:
            seen = getattr(stack, "usable", None)
            ix = np.clip(np.round(xt).astype(int), 0, W - 1)
            iy = np.clip(np.round(yt).astype(int), 0, H - 1)
            usable = float(np.mean(seen[iy, ix] * on if seen is not None else
                                   np.isfinite(stack.sci[np.arange(len(ix)), iy, ix]) & on))
        poor = False
        if expected and name not in found and orbit is not None:
            try:
                poor = orbit(name, tmid, stack.mpc_code) > ORBIT_UNC_MAX
            except Exception as e:      # noqa: BLE001 - no answer: it stays a miss
                log(f"   JPL gave no position error for {name}: {e.__class__.__name__}")
            expected = not poor
        rows.append(dict(name=name, type=str(known["Type"][k]), V=v, rate_pxday=float(rate_pxday[k]),
                         inside=bool(inside), in_rate=bool(in_rate), expected=expected, found=name in found, passed=name in passed,
                         discovered_later=bool(later), usable=round(usable, 2), orbit_poor=bool(poor)))
    exp = [r for r in rows if r["expected"]]
    hit = [r for r in exp if r["found"]]
    log(f"known-object completeness: {len(hit)}/{len(exp)} expected known objects recovered, "
        f"{sum(r['passed'] for r in hit)} of them would have been a lead without their name "
        f"(stack depth ~{depth:.1f} mag, rates {vel_range_pxday[0]:.0f}-{vel_range_pxday[1]:.0f} px/day)")
    for r in exp:
        if not r["found"]:
            log(f"   MISSED known: {r['name']} ({r['type']}) V={r['V']:.1f} rate={r['rate_pxday']:.0f} px/day, "
                f"{r['usable']:.0%} of its path usable")
    poor = [r["name"] for r in rows if r["orbit_poor"]]
    if poor:
        log(f"   not counted (JPL: orbit too uncertain to say where it was): {', '.join(poor)}")
    later = [r["name"] for r in rows if r["discovered_later"] and r["inside"] and r["in_rate"] and not r["found"]]
    if later:
        log(f"   not counted (discovered after this night, position unreliable): {', '.join(later)}")
    return rows


def plot_candidate(path, stack, c, st, mean, med):
    """One mosaic PNG: [mean | median | epoch stamps...], each panel scaled independently."""
    T, n, _ = st.shape
    panels = [mean, med] + list(st)
    ncol = 12
    nrow = int(np.ceil(len(panels) / ncol))
    pad = 2
    M = np.full((nrow * (n + pad), ncol * (n + pad)), np.nan)
    for k, im in enumerate(panels):
        v = np.nanpercentile(np.abs(im), 99) if np.isfinite(im).any() else 1.0
        r, q = divmod(k, ncol)
        M[r * (n + pad):r * (n + pad) + n, q * (n + pad):q * (n + pad) + n] = np.clip(im / max(v, 1e-9), -1, 1.5)
    fig = plt.figure(figsize=(ncol * 0.9, nrow * 0.9 + 0.5))
    ax = fig.add_axes([0, 0, 1, 1 - 0.5 / (nrow * 0.9 + 0.5)])
    ax.imshow(M, origin="lower", cmap="gray", vmin=-1, vmax=1.5, interpolation="nearest")
    ax.axis("off")
    label = c.get("known") or ("PASS" if c.get("pass") else "low")
    fig.text(0.01, 0.99, f"#{c.get('id')}  {label}  lh={c['lh']:.1f} (halves {c.get('lh_a', 0):.1f}/{c.get('lh_b', 0):.1f}, expected {c.get('exp_a', 0):.1f}/{c.get('exp_b', 0):.1f})  "
             f"mag~{c['mag']:.2f}  nobs={c['nobs']}  d={c['dist'] or '-'} AU   [mean | median | epochs]",
             va="top", fontsize=8)
    fig.savefig(path, dpi=100)
    plt.close(fig)


# ---- the public site's picture sheet (display only: search, scores and the full sheet above are unchanged) ----
SITE_MASK_MAX = 0.2      # an image is left out when > 20% of the pixels within 4 px of the object are blanked
SITE_SNR_MIN = 4.5       # ... or when, at the lead's magnitude, the object would be < 4.5x that image's noise
                         # (at 3 a dot is hardly visible: checked on real sheets, 2026-12-16)
PART_SNR = 5.0           # partial stacks: each one should reach ~5x its noise (enough to see a dot)
PART_MAX = 6
SITE_SINGLE_MAX = 36
SITE_VMIN, SITE_VMAX = -2.5, 6.0     # one brightness scale for every tile, in units of that tile's noise


def tile_quality(maglim, st, mag):
    """Per image along the track: blanked fraction near the object, expected S/N of the object in it
    (from that image's 5-sigma depth and the lead's magnitude; NaN when unknown) and whether it is worth showing."""
    T, n, _ = st.shape
    r = n // 2
    core = st[:, max(r - 4, 0):r + 5, max(r - 4, 0):r + 5].reshape(T, -1)
    masked = (~np.isfinite(core)).mean(1)
    ml = np.asarray(maglim if maglim is not None else [], float).ravel()
    if ml.shape != (T,) or not np.isfinite(mag):
        exp_snr = np.full(T, np.nan)
    else:
        exp_snr = 5.0 * 10 ** (-0.4 * (float(mag) - ml))
    with np.errstate(invalid="ignore"):
        good = (masked <= SITE_MASK_MAX) & (exp_snr >= SITE_SNR_MIN)
    return masked, exp_snr, good


def partial_stacks(st, masked, exp_snr, snr_goal=PART_SNR, kmax=PART_MAX):
    """Split the usable images (time order) into 2..kmax groups of about equal expected S/N, each reaching
    ~snr_goal, and stack each (weights = inverse noise variance, i.e. exp_snr^2). [] when even two groups
    would be too faint to show the object. Returns [(image indices, stack)]."""
    with np.errstate(invalid="ignore"):
        idx = np.where((masked <= SITE_MASK_MAX) & np.isfinite(exp_snr) & (exp_snr > 0))[0]
    if len(idx) < 4:
        return []
    w = exp_snr[idx] ** 2
    k = int(min(kmax, len(idx) // 2, np.floor(w.sum() / snr_goal ** 2)))
    if k < 2:
        return []
    cum = np.cumsum(w)
    cuts = np.searchsorted(cum, cum[-1] * np.arange(1, k) / k, side="right")
    groups = [list(g) for g in np.split(idx, cuts) if len(g)]
    # every part holds >= 2 images (one deep image can fill a part on its own): merge a short part into the next
    # one (the last into the one before)
    j = 0
    while j < len(groups) and len(groups) > 1:
        if len(groups[j]) < 2:
            if j + 1 < len(groups):
                groups[j + 1] = groups[j] + groups[j + 1]
            else:
                groups[j - 1] = groups[j - 1] + groups[j]
            groups.pop(j)
        else:
            j += 1
    groups = [np.array(g) for g in groups]
    if len(groups) < 2:
        return []
    out = []
    for g in groups:
        sub = st[g]
        wg = (exp_snr[g] ** 2)[:, None, None] * np.isfinite(sub)
        with np.errstate(invalid="ignore", divide="ignore"):
            im = np.nansum(np.nan_to_num(sub) * wg, 0) / wg.sum(0)
        im[wg.sum(0) == 0] = np.nan
        out.append((g, im))
    return out


def _noise(im, r_in=5):
    """Robust noise of a tile from the pixels away from its centre."""
    n = im.shape[0]
    yy, xx = np.mgrid[:n, :n] - n // 2
    v = im[(np.hypot(xx, yy) > r_in) & np.isfinite(im)]
    if v.size < 20:
        v = im[np.isfinite(im)]
    if not v.size:
        return 1.0
    s = 1.4826 * float(np.median(np.abs(v - np.median(v))))
    return s if s > 0 else (float(np.std(v)) or 1.0)


def _smooth(im, sigma=1.0):
    """Light smoothing for display (about the size of a star), ignoring blanked pixels, which stay blanked."""
    from scipy.ndimage import gaussian_filter
    ok = np.isfinite(im)
    num = gaussian_filter(np.where(ok, im, 0.0), sigma)
    den = gaussian_filter(ok.astype(float), sigma)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[~ok] = np.nan
    return out


def site_sheet(c, st, mean, med, maglim):
    """What the public site shows for one lead: the two stacks, partial stacks along the night when the object
    is too faint for single images, then only the single images where it could be seen (not blanked, deep
    enough). Every tile on one brightness scale in noise units, so a shallow image does not look like a
    detection. No positions or times. Returns (tiles [(label, image)], summary dict)."""
    masked, exp_snr, good = tile_quality(maglim, st, c.get("mag", np.nan))
    # partial stacks only when single images are not already clear on their own: most of the unblanked images
    # must be deep enough (a few deep ones out of ~40 are not: 2019 QY110 then showed 4 weak singles, no parts)
    usable = int((masked <= SITE_MASK_MAX).sum())
    clear = good.sum() >= max(4, 0.5 * usable) and float(np.median(exp_snr[good])) >= PART_SNR
    parts = [] if clear else partial_stacks(st, masked, exp_snr)
    tiles = [("all, average", mean), ("all, median", med)]
    tiles += [(f"part {j + 1}/{len(parts)}", im) for j, (g, im) in enumerate(parts)]
    singles = np.where(good)[0] if not parts else np.array([], int)   # parts shown: single images are too faint
    if len(singles) > SITE_SINGLE_MAX:       # keep the deepest, shown in time order
        singles = np.sort(singles[np.argsort(-exp_snr[singles])[:SITE_SINGLE_MAX]])
    tiles += [(f"image {t + 1}", st[t]) for t in singles]
    info = dict(images=int(len(st)), singles_shown=int(len(singles)), parts=[int(len(g)) for g, _ in parts],
                blanked=int((masked > SITE_MASK_MAX).sum()),
                too_shallow=int(((masked <= SITE_MASK_MAX) & ~(exp_snr >= SITE_SNR_MIN)).sum()),
                depth_known=bool(np.isfinite(exp_snr).any()))
    return tiles, info


def site_note(info):
    """One plain sentence for under the sheet."""
    n, k, p = info["images"], info["singles_shown"], info["parts"]
    s = f"{n} images in all. "
    if p:
        s += f"Partial stacks: the night split into {len(p)} parts, each added up along the motion. "
    if k:
        s += f"Single images: {k} of {n} are deep enough and clear enough to show it on their own."
    elif info["depth_known"]:
        s += "Too faint to see in any single image: only added-up images show it."
    else:
        s += "Single images are not shown."
    return s


def plot_site_sheet(path, c, st, mean, med, maglim, ncol=8):
    """The public site's version of the candidate sheet (see site_sheet); also writes <path>.json (summary)."""
    tiles, info = site_sheet(c, st, mean, med, maglim)
    ncol = max(2, min(ncol, len(tiles)))
    nrow = int(np.ceil(len(tiles) / ncol))
    cmap = plt.get_cmap("gray").with_extremes(bad="#5a6070")   # blanked pixels (stars, edges): blue-grey, not white
    fig = plt.figure(figsize=(ncol * 1.05, nrow * 1.25 + 0.55), facecolor="white")
    for k, (label, im) in enumerate(tiles):
        r, q = divmod(k, ncol)
        ax = fig.add_axes([q / ncol + 0.004, 1 - (r + 1) * 1.25 / (nrow * 1.25 + 0.55) + 0.02 / nrow,
                           1 / ncol - 0.008, 1.0 / (nrow * 1.25 + 0.55)])
        z = _smooth(im)
        z = np.ma.masked_invalid(z / _noise(z))
        ax.imshow(z, origin="lower", cmap=cmap, vmin=SITE_VMIN, vmax=SITE_VMAX, interpolation="nearest")
        ax.set_xticks([]), ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#c33" if k < 2 else "#36c" if label.startswith("part") else "#999")
        ax.set_title(label, fontsize=7, pad=2)
    import textwrap
    fig.text(0.01, 0.01, textwrap.fill(site_note(info), ncol * 15), fontsize=7, color="#444")
    fig.savefig(path, dpi=100)
    plt.close(fig)
    Path(str(path).replace(".png", ".json")).write_text(json.dumps(info))
    return info


def mark_aliases(cands, radius_px=6.0, frac=0.25, lh_ratio=0.6, log=print):
    """A weaker track that runs within radius_px of a much stronger track in >= frac of the epochs mostly
    collects that object's light where the two paths cross (or is a partial copy of it): flag it as an
    alias ('DUP') of the stronger one. Two real objects crossing like that are rare; the stronger one stays."""
    order = sorted(range(len(cands)), key=lambda i: -cands[i]["lh"])
    strong = []        # indices of non-alias tracks, strongest first
    n = 0
    for i in order:
        c = cands[i]
        c["alias_of"] = None
        for j in strong:
            s = cands[j]
            if c["lh"] > lh_ratio * s["lh"]:
                continue
            d = np.hypot(*(c["track"] - s["track"]).T)
            if np.mean(d < radius_px) >= frac:
                c["alias_of"] = j
                c["_alias_obj"] = s
                break
        if c["alias_of"] is None:
            strong.append(i)
        else:
            if c.get("pass"):
                n += 1
            c["pass"] = False
    if n:
        log(f"flagged {n} otherwise-passing tracks as aliases of stronger tracks (DUP)")
    return cands


def write_outputs(outdir, stack, cands, meta_info, log=print, max_plots=60):
    outdir = Path(outdir)
    (outdir / "cands").mkdir(parents=True, exist_ok=True)
    rows = []
    for i, c in enumerate(cands):
        c["id"] = i + 1
    for i, c in enumerate(cands):
        sky = sky_positions(stack, c)
        imid = len(stack.times) // 2
        dt_h = (stack.zt[-1] - stack.zt[0]) * 24
        rate = sky[0].separation(sky[-1]).arcsec / dt_h if dt_h > 0 else np.nan
        if dt_h > 0:   # rate components (RA*cos(dec), Dec) in arcsec/h, for linking across nights
            ra_rate = float(((sky[-1].ra.deg - sky[0].ra.deg + 180) % 360 - 180) * np.cos(sky[imid].dec.rad) * 3600 / dt_h)
            dec_rate = float((sky[-1].dec.deg - sky[0].dec.deg) * 3600 / dt_h)
        else:
            ra_rate = dec_rate = np.nan
        status = ("KNOWN" if c.get("known") else "DUP" if c.get("alias_of") is not None
                  else ("low" if not c["pass"] else ("PASS" if c.get("checked") else "UNCHECKED")))
        al = c.get("_alias_obj")
        rows.append(dict(id=c["id"], status=status, alias_of=int(al["id"]) if al is not None and "id" in al else 0,
                         known=c.get("known", ""), known_sep=c.get("known_sep", np.nan),
                         lh=round(c["lh"], 2), mag=round(c["mag"], 2), nobs=c["nobs"],
                         dist_hyp=c["dist"] or 0, rate_arcsec_h=round(rate, 3),
                         ra_mid=round(sky[imid].ra.deg, 6), dec_mid=round(sky[imid].dec.deg, 6),
                         mjd_mid=round(float(stack.times[imid]), 6), ra_rate=round(ra_rate, 3), dec_rate=round(dec_rate, 3),
                         lh_half1=round(c["lh_a"], 2), lh_half2=round(c["lh_b"], 2),
                         exp_half1=round(c["exp_a"], 2), exp_half2=round(c["exp_b"], 2),
                         psf_corr=round(c["psf_corr"], 3), trail_px=round(c.get("trail_px", 0.0), 1), frac_pos=round(c["frac_pos"], 3),
                         near_mask=round(c["near_mask"], 3), far_epochs=c.get("far_epochs", 0),
                         far_snr=round(c.get("far_snr", 0.0), 2), far_ratio=round(c.get("far_ratio", 0.0), 2),
                         # first and last epoch with data under the track: it can enter late, leave early or be masked
                         mjd_first=round(float(stack.times[c["seen"][0]]), 6) if c.get("seen") else np.nan,
                         mjd_last=round(float(stack.times[c["seen"][1]]), 6) if c.get("seen") else np.nan,
                         mean_med=round(c["mean_med_ratio"], 3), passed=int(bool(c["pass"])), clear_dot=int(bool(c["pass"] and c.get("clear_dot"))),
                         beside=round(float(c.get("beside", np.nan)), 2)))
        # per-epoch astrometry (pixel-level; good to ~1")
        Table(dict(mjd=stack.times, ra=sky.ra.deg, dec=sky.dec.deg,
                   x=c["track"][:, 0], y=c["track"][:, 1])).write(outdir / "cands" / f"{c['id']:04d}_astrometry.csv",
                                                                   overwrite=True)
    tab = Table(rows=rows) if rows else Table()
    tab.write(outdir / "candidates.ecsv", overwrite=True)
    # plots: every passing (unknown) candidate - the public site shows each lead's image -, then known ones
    # (bright known asteroids also leave many partial duplicate tracks), then the rest, up to max_plots
    order = sorted(range(len(cands)), key=lambda i: (0 if cands[i]["pass"] and not cands[i].get("known")
                                                     else 1 if cands[i].get("known") else 2, -cands[i]["lh"]))
    n_lead = sum(1 for c in cands if c["pass"] and not c.get("known"))
    for i in order[:max(max_plots, min(n_lead, 150))]:   # cap: injection runs have hundreds of fakes
        c = cands[i]
        if "_st" not in c:      # stamps are only kept for top-ranked/passing tracks; recompute
            _, c["_st"], c["_mean"], c["_med"] = metrics(stack, c)
        plot_candidate(outdir / "cands" / f"{c['id']:04d}.png", stack, c, c["_st"], c["_mean"], c["_med"])
        try:
            plot_site_sheet(outdir / "cands" / f"{c['id']:04d}_site.png", c, c["_st"], c["_mean"], c["_med"],
                            getattr(stack, "maglim", None))
        except Exception as e:       # display only: never let it stop a search report
            print(f"site picture for #{c['id']} failed: {e!r}", flush=True)
    # html
    h = [f"<html><head><meta charset='utf-8'><title>{html.escape(meta_info['name'])}</title>",
         "<style>body{font-family:sans-serif}table{border-collapse:collapse}td,th{border:1px solid #ccc;"
         "padding:2px 6px;font-size:13px}.PASS{background:#dfd}.KNOWN{background:#ddf}</style></head><body>",
         f"<h2>{html.escape(meta_info['name'])}</h2><pre>{html.escape(json.dumps(meta_info, indent=1, default=str))}</pre>",
         "<table><tr>" + "".join(f"<th>{k}</th>" for k in (rows[0].keys() if rows else [])) + "<th>stamps</th></tr>"]
    for i in order:
        r = rows[i]
        img = f"cands/{r['id']:04d}.png"
        link = f"<a href='{img}'>png</a>" if (outdir / img).exists() else ""
        h.append(f"<tr class='{r['status']}'>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in r.values())
                 + f"<td>{link}</td></tr>")
    h.append("</table></body></html>")
    (outdir / "index.html").write_text("\n".join(h))
    n_pass = sum(r["status"] == "PASS" for r in rows)
    n_known = sum(r["status"] == "KNOWN" for r in rows)
    n_unch = sum(r["status"] == "UNCHECKED" for r in rows)
    log(f"report: {len(rows)} candidates ({n_known} known, {n_pass} unknown passing cuts"
        + (f", {n_unch} UNCHECKED - known-object service failed" if n_unch else "") + f") -> {outdir / 'index.html'}")
    return tab
