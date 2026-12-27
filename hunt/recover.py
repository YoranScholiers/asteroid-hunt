"""Recovery of single-night DECam candidates on other nights (forced shift-and-stack).

A faint candidate from one night is only interesting once it is seen again. Other nights of the same
field often have just a few exposures: far too few for a blind search, but enough to look at the one
place the candidate must be. For each other night:

  template   = median of the discovery night's exposures (the same field, stars and galaxies; a moving
               object is gone from it), reprojected onto the other night's CCD
  difference = other-night exposure - template, Gaussian PSF-matched (the sharper image is blurred)
  search     = stack the PSF-filtered differences along the predicted path (linear motion from the
               discovery night) over a small box of offsets (rate error, curvature) -> peak S/N
  control    = the same box statistic at random places on the CCD: how high a peak does noise give?

Verdicts: 'recovered' (peak well above the control boxes, brightness consistent, not on the rim of the
box: a peak there is the box catching something outside it), 'not seen'
(expected S/N >= 5 but nothing there: the candidate is in trouble), 'too shallow' (expected S/N < 4).

Other filters (--filters r i): the same night (or others) seen through another colour filter is
independent data, and the brightness ratio gives the object's colour. The template is then the median
of that filter's own exposures of that night (a g template cannot be subtracted from an r image); this
only removes the moving object if it moves well over its own size during those exposures, which is
checked per candidate ('too slow for a same-night template' otherwise). A colour difference changes the
brightness, so the flux window for 'recovered' is wider (0.3-4) and the measured magnitude in that filter
is reported (mag).
"""
import json
import time
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time, TimeDelta
from astropy.wcs import WCS
from joblib import Parallel, delayed
from scipy.ndimage import gaussian_filter

from . import decam as D
from . import photcal as P

EDGE_PX = 2          # a peak this close to the rim of the search box is not called 'recovered'

RUNS = Path("/data/runs")


def _tol_arcsec(rate_arcsec_h, dt_days):
    V = rate_arcsec_h * 24
    return 5.0 + 0.03 * V * abs(dt_days) + 0.01 * V * dt_days ** 2


def _nights_around(night, days):
    t = Time(night)
    return [(t + TimeDelta(d, format="jd")).iso[:10] for d in range(-days, days + 1) if d != 0]


def _psi_phi(diff, var, sigma):
    """Matched-filter maps for a Gaussian PSF of width sigma (normalised to unit sum)."""
    bad = ~np.isfinite(diff) | ~np.isfinite(var) | (var <= 0)
    w = np.where(bad, 0.0, 1.0 / np.where(bad, 1.0, var)).astype(np.float32)
    d = np.where(bad, 0.0, diff).astype(np.float32)
    psi = gaussian_filter(d * w, sigma, mode="constant")
    # conv(w, psf^2): psf^2 is a Gaussian of width sigma/sqrt(2), scaled by 1/(4 pi sigma^2)
    phi = gaussian_filter(w, sigma / np.sqrt(2), mode="constant") / (4 * np.pi * sigma ** 2)
    return psi, phi


def _select_epochs(psis, phis, xy, mjds, on):
    """Use one selection for images, control boxes, plots and the reported epoch."""
    if not len(psis) == len(phis) == len(xy) == len(mjds) == len(on):
        raise ValueError("inconsistent recovery epoch counts")
    indices = np.flatnonzero(on)
    return ([psis[i] for i in indices], [phis[i] for i in indices], xy[on], mjds[on])


def _box_stack(psis, phis, xy, half):
    """Stack psi and phi over epochs along the predicted pixel positions xy (E,2) for every integer offset
    in a (2 half + 1)^2 box. Returns (snr, flux, phi_sum, n_epochs) maps; NaN where poorly covered.
    snr is robust: the weakest of the leave-one-epoch-out stacks (with >= 3 epochs), or of the single
    epochs (with 2), so one exposure with an artefact (satellite trail, residual) cannot make a detection.
    It is scaled to full-stack units (x sqrt(n/(n-1)) resp. x sqrt(2)) so it compares with snr_exp.
    Epochs masked at a position are left out there; the position needs MIN_COVER of the epochs."""
    n = 2 * half + 1
    H, W = psis[0].shape
    Ps, Fs = [], []
    for psi, phi, (x, y) in zip(psis, phis, xy, strict=True):
        ix, iy = int(round(x)), int(round(y))
        x0, y0 = ix - half, iy - half
        if x0 < 0 or y0 < 0 or x0 + n > W or y0 + n > H:
            continue
        Ps.append(psi[y0:y0 + n, x0:x0 + n])
        Fs.append(phi[y0:y0 + n, x0:x0 + n])
    if not Ps:
        nan = np.full((n, n), np.nan)
        return nan, nan, np.zeros((n, n)), 0, nan
    Ps, Fs = np.array(Ps), np.array(Fs)
    E = len(Ps)
    # an epoch whose pixel is masked (a star, a bad column) is left out at that position, not the whole position:
    # over a long track some epoch almost always crosses a masked star (requiring all epochs lost bright asteroids)
    pos = Fs[Fs > 0]
    cov = Fs > 0.25 * np.median(pos) if pos.size else Fs > 0
    Ps, Fs = np.where(cov, Ps, 0.0), np.where(cov, Fs, 0.0)
    P, F = Ps.sum(0), Fs.sum(0)
    m = cov.sum(0)                                                     # covering epochs per position
    with np.errstate(invalid="ignore", divide="ignore"):
        if E >= 3:
            loo = np.where(cov, (P[None] - Ps) / np.sqrt(F[None] - Fs), np.inf)   # (E, n, n)
            snr = np.min(loo, 0) * np.sqrt(m / np.maximum(m - 1, 1))
            snr = np.where(m >= 3, snr, np.nan)
        elif E == 2:
            snr = np.where(cov.all(0), np.min(Ps / np.sqrt(Fs), 0) * np.sqrt(2), np.nan)
        else:
            snr = P / np.sqrt(F)
        flux = P / F
        plain = P / np.sqrt(F)
    good = F >= 0.5 * np.median(F[F > 0]) if (F > 0).any() else F > 0
    if E >= 3:
        good &= m >= max(3, int(np.ceil(MIN_COVER * E)))
    snr = np.where(good, snr, np.nan)
    flux = np.where(good, flux, np.nan)
    plain = np.where(good, plain, np.nan)
    return snr, flux, F, E, plain


_relative_scale = D.relative_scale      # shared with the search loader


def _load_on(ref_hdr, shape, paths, ccdnum, n_jobs=8):
    res = Parallel(n_jobs=n_jobs)(delayed(D._load_one)(p[0], p[1], ccdnum, ref_hdr, shape) for p in paths)
    return res


def _catalog(paths, log):
    """PS1 stars covering the CCD of the first downloaded exposure; None (with a note) if unavailable.
    Never fatal: the uncalibrated magnitudes are still reported."""
    p = next((p for p in paths if p is not None), None)
    if p is None:
        return None
    try:
        return P.catalog_for_image(p[0], log=log)
    except Exception as e:      # catalogue service down: no retry loop, calibrated mags stay empty
        log(f"   PS1 catalogue unavailable ({str(e)[:120]}); magnitudes not calibrated")
        return None


def _spread(ex, n):
    """At most n exposures, evenly spread in time (ex is sorted by time)."""
    if not n or len(ex) <= n:
        return list(ex)
    return [ex[i] for i in np.unique(np.linspace(0, len(ex) - 1, n).round().astype(int))]


def _groups(night0, filt0, nights, filters):
    """(night, filter) pairs to look at: other nights in the discovery filter, and every night (including
    the discovery night itself) in the extra filters. Listing the discovery filter among the extra filters
    adds the discovery night in that filter too (same-night template): a calibrated magnitude in every filter
    of one night, i.e. colours."""
    out = [(n, filt0) for n in nights if n != night0]
    for f in filters or []:
        if f == filt0:
            out.insert(0, (night0, f))
            continue
        out += [(n, f) for n in dict.fromkeys([night0] + list(nights))]
    return out


MIN_COVER = 0.7               # a position must be covered (unmasked) in this fraction of the epochs
CONTROL_FRAC = 0.7             # a control box must be this usable (unblanked) ...
CONTROL_REL = 0.8              # ... or at least 80% as usable as the target box itself (crowded fields)
CONTROL_MIN_FRAC = 0.2
BRIGHT_MAX = 2.5               # flux ratio: found again in the discovery filter at most ~1 mag brighter than found
BRIGHT_MAX_OTHER = 4.0         # the same in another filter: the colour can change it more
MIN_CONTROLS = 50              # of n_control (200) random boxes; fewer = no noise control = can't tell


def control_need(target_frac):
    """Usable fraction a random control box needs, given the target box's own usable fraction."""
    return max(CONTROL_MIN_FRAC, min(CONTROL_FRAC, CONTROL_REL * float(target_frac)))


def judge(peak, p99, fr, lo, hi, at_edge, snr_exp):
    """Verdict of one look. 'recovered' needs a peak above noise at random places (p99, which must exist),
    a consistent brightness (flux ratio lo..hi) and a spot off the rim of the box. Without a noise control a
    good peak is only 'inconclusive' (can't tell)."""
    if np.isfinite(p99) and peak >= max(5.0, p99) and lo <= fr <= hi and not at_edge:
        return "recovered"
    if snr_exp < 4:
        return "too shallow"
    if peak < 3 or fr < 0.3:
        return "not seen"
    return "inconclusive"
MIN_SELF_TEMPLATE = 5          # exposures needed for a same-filter, same-night median template
MIN_MOVE_FWHM = 4.0            # the object must move this many FWHM over those exposures


def recover(run, ids=None, nights=None, days=2, ccd=None, n_template=40, n_control=200, log=print, seed=1,
            filters=None, max_exp=None, self_test=False, fetch_only=False, own_template=False, out_name=None,
            only=None):
    """fetch_only: only download what the recovery needs (no GPU/memory-heavy work), so the caller can
    take the GPU lock afterwards for the computation alone."""
    run = Path(run if str(run).startswith("/") else RUNS / run)
    info = json.loads((run / "run.json").read_text())
    if info.get("survey") != "decam":
        raise SystemExit("recovery is implemented for DECam runs")
    ccdnum = int(ccd or info["ccdnum"])
    from .provenance import manifest_id, track_id
    manifest = manifest_id(run)
    disc = json.loads((run / "exposures.json").read_text())
    filt = disc[0]["filter"]
    cands = Table.read(run / "candidates.ecsv")
    if ids:
        cands = cands[np.isin(cands["id"], ids)]
    else:
        cands = cands[np.isin(cands["status"], ["PASS", "UNCHECKED", "KNOWN"])]
    if "mjd_mid" not in cands.colnames:
        raise SystemExit("candidates.ecsv lacks mjd_mid/ra_rate/dec_rate: revet the run first")
    if len(cands) == 0:
        log("no candidates to recover")
        return None
    nights = nights if nights is not None else _nights_around(info["night"], days)
    groups = _groups(info["night"], filt, nights, filters)
    if self_test:      # check of the same-night method: the discovery filter itself, with its own template
        groups = [(info["night"], filt)]
    if only:           # explicit (night, filter) pairs (decam-followup on another CCD)
        groups = [tuple(x) for x in only]
    log(f"== recovery for {run.name}: {len(cands)} candidates, CCD {ccdnum}, looking at "
        + ", ".join(f"{n} {f}" for n, f in groups))

    tpaths = None
    rows = []
    rng = np.random.default_rng(seed)
    for night, f in groups:
        ex = [e for e in D.find_exposures(night, info.get("proposal"), info["ra"], info["dec"])
              if e["filter"] == f]
        if not ex:
            log(f"{night}: no {f} exposures of this field")
            continue
        own = f != filt or self_test or own_template or night == info["night"]   # this night's own template
        if own and len(ex) < MIN_SELF_TEMPLATE:
            log(f"{night} {f}: only {len(ex)} exposures, too few for a same-night template")
            continue
        ex = _spread(ex, max_exp)
        if not own and tpaths is None:   # discovery night's median (cached files, no new downloads)
            sel = [disc[i] for i in np.unique(np.linspace(0, len(disc) - 1, min(n_template, len(disc))).astype(int))]
            tpaths = [p for p in D.fetch(sel, ccdnum, log=log) if p is not None]
        paths = D.fetch(ex, ccdnum, log=log)
        cat = _catalog(paths, log)        # PS1 stars for the calibrated magnitudes (cached; None if unavailable)
        if fetch_only:
            continue
        okp = [(e, p) for e, p in zip(ex, paths) if p is not None]
        if not okp:
            continue
        t0 = time.time()
        with fits.open(okp[0][1][0]) as h:
            ext = next(x for x in h[1:] if x.data is not None)
            ref_hdr = WCS(ext.header).to_header(relax=True)
            shape = ext.data.shape
        wcs = WCS(ref_hdr)
        rl = _load_on(ref_hdr, shape, [p for _, p in okp], ccdnum)
        tl = rl if own else [r for r in _load_on(ref_hdr, shape, tpaths, ccdnum) if np.isfinite(r[4])]
        tcube = np.stack([r[0] for r in tl])
        tmpl = D._nanmedian_rows(tcube)
        s_t = float(np.median([r[2] for r in tl])) / 2.355
        del tcube, tl
        # static sources as in the search (their residuals would dominate both the box and the controls)
        bright = D.template_source_mask(tmpl, s_t * 2.355, nsig=3.0)
        # calibration of this night+filter against PS1 (MAGZERO scales differ by up to ~1.5 mag between
        # filters and drift through the night), measured on this night's own median image
        if own:
            cal = P.offset(tmpl, wcs, f, s_t * 2.355, cat) if cat is not None else None
        else:
            calc = [r for r in rl if np.isfinite(r[4])]
            med = D._nanmedian_rows(np.stack([r[0] for r in calc])) if calc else None
            cal = (P.offset(med, wcs, f, float(np.median([r[2] for r in calc])), cat)
                   if med is not None and cat is not None else None)
            del med
        dm = cal["dm"] if cal else np.nan
        log(f"{night} {f}: PS1 calibration " + (f"{dm:+.3f} mag (scatter {cal['mad']:.3f}, {cal['n']} stars)"
                                                 if cal else "not available"))
        psis, phis, mjds = [], [], []
        for img, mjd, fwhm, _, zp in rl:
            s_i = fwhm / 2.355
            if np.isnan(img).mean() > 0.5:    # e.g. a twilight exposure: almost everything saturated
                log(f"   exposure at MJD {mjd:.4f}: {np.isnan(img).mean():.0%} masked; skipped")
                continue
            if not np.isfinite(zp):      # no CP zero point: scale to the template on its bright sources
                k = _relative_scale(img, tmpl, bright, s_i, s_t)
                if k is None:
                    log(f"   exposure at MJD {mjd:.4f}: no MAGZERO and no usable stars; skipped")
                    continue
                img = img * k
                log(f"   exposure at MJD {mjd:.4f}: no MAGZERO; scaled to the template (factor {k:.4g})")
            if s_i >= s_t:
                t_m, i_m, s = gaussian_filter(np.nan_to_num(tmpl), np.sqrt(s_i ** 2 - s_t ** 2)), img, s_i
                t_m[~np.isfinite(tmpl)] = np.nan
            else:
                i_m = gaussian_filter(np.nan_to_num(img), np.sqrt(s_t ** 2 - s_i ** 2))
                i_m[~np.isfinite(img)] = np.nan
                t_m, s = tmpl, s_t
            diff = i_m - t_m
            diff[bright] = np.nan
            sig = 1.4826 * np.nanmedian(np.abs(diff[::4, ::4] - np.nanmedian(diff[::4, ::4])))
            diff[np.abs(diff) > 200 * sig] = np.nan
            # smooth leftover background (twilight gradients, scattered light) on 64-px scales
            import sep
            dd = np.ascontiguousarray(np.nan_to_num(diff), dtype=np.float32)
            bkg = sep.Background(dd, mask=~np.isfinite(diff), bw=64, bh=64, fw=3, fh=3)
            diff -= bkg.back()
            sig = 1.4826 * np.nanmedian(np.abs(diff[::4, ::4] - np.nanmedian(diff[::4, ::4])))
            psi, phi = _psi_phi(diff, np.full(shape, sig ** 2, np.float32), s)
            psis.append(psi)
            phis.append(phi)
            mjds.append(mjd)
        mjds = np.array(mjds)
        log(f"{night}: {len(mjds)} exposures differenced against the discovery-night template "
            f"({time.time() - t0:.0f} s); static-source mask {bright.mean():.1%}")
        if not len(mjds):
            continue
        H, W = shape
        for c in cands:
            dt_d = float(np.mean(mjds) - c["mjd_mid"])
            dth = (mjds - c["mjd_mid"]) * 24
            dec = c["dec_mid"] + c["dec_rate"] * dth / 3600
            ra = c["ra_mid"] + c["ra_rate"] * dth / 3600 / np.cos(np.radians(c["dec_mid"]))
            x, y = wcs.world_to_pixel(SkyCoord(ra, dec, unit="deg"))
            xy = np.column_stack([x, y])
            rate = float(np.hypot(c["ra_rate"], c["dec_rate"]))
            half = int(np.ceil(_tol_arcsec(rate, dt_d) / D.PIXSCALE))
            on = (x > half) & (x < W - half) & (y > half) & (y < H - half)
            kn = str(c["known"]) if "known" in c.colnames else ""
            row = dict(id=int(c["id"]), track_id=track_id(c, manifest), status=str(c["status"]), known="" if kn in ("--", "None") else kn,
                       night=night, filter=f, n_exp=0, n_available=len(mjds), dt_days=round(dt_d, 3), box_arcsec=round(half * D.PIXSCALE, 1),
                       mag_disc=float(c["mag"]))
            empty = dict(snr=np.nan, snr_exp=np.nan, flux_ratio=np.nan, mag=np.nan, offset_arcsec=np.nan,
                         control_p99=np.nan, p_value=np.nan, zp_offset=dm, mag_cal=np.nan,
                         ra_rec=np.nan, dec_rec=np.nan, mjd_rec=np.nan, masked_frac=np.nan, masked_centre=np.nan)
            if not on.any():
                rows.append(dict(row, verdict="off CCD", **empty))
                continue
            ps, fs, track, times = _select_epochs(psis, phis, xy, mjds, on)
            row["n_exp"] = len(times)
            if own:
                move = rate * float(times.max() - times.min()) * 24
                if move < MIN_MOVE_FWHM * 2.355 * s_t * D.PIXSCALE:
                    rows.append(dict(row, verdict="too slow for a same-night template", **empty))
                    continue
            snr, flux, F, E, _ = _box_stack(ps, fs, track, half)
            # empirical noise scaling (reprojection correlates pixels) and look-elsewhere control:
            # the same box statistic at random places. A control box must be about as usable as the target box:
            # a fixed "> 70% unblanked" threw every control away in crowded fields (2022-08-24/27: ~45% usable),
            # and the threshold then fell back to plain S/N 5 without saying so (2026-12-19).
            need = control_need(float(np.isfinite(snr).mean()))
            ctrl, ctrl_all = [], []
            for _ in range(n_control):
                ox, oy = rng.uniform(half + 50, W - half - 50), rng.uniform(half + 50, H - half - 50)
                cxy = track - track.mean(0) + [ox, oy]
                cs, _, _, _, cp = _box_stack(ps, fs, cxy, half)
                if np.isfinite(cs).any() and np.isfinite(cs).mean() >= need:
                    ctrl.append(np.nanmax(cs))
                    ctrl_all.append(cp[np.isfinite(cp)].ravel()[::7])   # noise scale from the plain stack
            scale = 1.4826 * np.nanmedian(np.abs(np.concatenate(ctrl_all))) if ctrl_all else 1.0
            snr_n = snr / scale
            ctrl = np.array(ctrl) / scale
            k = np.nanargmax(snr_n) if np.isfinite(snr_n).any() else None
            if k is None:
                continue
            iy, ix = np.unravel_index(k, snr_n.shape)
            f_disc = 10 ** (-0.4 * (float(c["mag"]) - D.ZP_COMMON))
            peak = float(snr_n[iy, ix])
            Fm = float(np.median(F[np.isfinite(snr_n)]))       # typical coverage in the box
            snr_exp = float(f_disc * np.sqrt(Fm) / scale) if Fm > 0 else np.nan
            fr = float(flux[iy, ix] / f_disc)
            enough = len(ctrl) >= MIN_CONTROLS
            p99 = float(np.percentile(ctrl, 99)) if enough else np.nan
            pval = float((np.sum(ctrl >= peak) + 1) / (len(ctrl) + 1)) if enough else np.nan
            # brightness must fit: another filter can change it a lot (colour), the same filter by < ~1 mag (known
            # asteroids found again in the discovery filter: flux ratio 0.40-1.56). A same-night template (own) used
            # to allow up to 4x in the discovery filter too (2022-08-27 c40_mba #38: 'recovered' at 2.8x).
            lo, hi = (0.3, BRIGHT_MAX_OTHER) if f != filt else ((0.3 if own else 0.4), BRIGHT_MAX)
            # a best spot on the rim of the box is the box catching something outside it, not the object
            # (2019-07-06 c28_mba #387: S/N 7 at 89.8" in a 90.5" box, not seen on the night in between)
            at_edge = min(ix, iy, snr_n.shape[1] - 1 - ix, snr_n.shape[0] - 1 - iy) <= EDGE_PX
            verdict = judge(peak, p99, fr, lo, hi, at_edge, snr_exp)
            mag = float(c["mag"]) - 2.5 * np.log10(fr) if fr > 0 else np.nan
            # where the best offset puts the object at the mean time of the epochs on the CCD (linear motion)
            pos = wcs.pixel_to_world(*(track.mean(0) + [ix - half, iy - half]))
            rows.append(dict(row, verdict=verdict, snr=round(peak, 2), snr_exp=round(snr_exp, 2),
                             flux_ratio=round(fr, 2),
                             mag=round(mag, 2), zp_offset=dm, mag_cal=round(mag + dm, 2),
                             ra_rec=round(float(pos.ra.deg), 6), dec_rec=round(float(pos.dec.deg), 6),
                             mjd_rec=round(float(np.mean(times)), 5),
                             offset_arcsec=round(float(np.hypot(ix - half, iy - half) * D.PIXSCALE), 2),
                             control_p99=round(p99, 2), p_value=round(pval, 4), at_edge=bool(at_edge),
                             # display only (site): how much of the box / of the predicted spot is blanked
                             masked_frac=round(float(np.mean(~np.isfinite(snr_n))), 3),
                             masked_centre=round(float(np.mean(~np.isfinite(
                                 snr_n[max(half - 2, 0):half + 3, max(half - 2, 0):half + 3]))), 3)))
            _plot(run / "recovery" / (f"{int(c['id']):04d}_{night}" + (f"_{f}" if own else "") + ".png"), ps, fs,
                  track, half, ix - half, iy - half, snr_n, f"#{int(c['id'])} {night} {f}: {verdict}  S/N {peak:.1f} (expected {snr_exp:.1f}, "
                                     f"control 99% {p99:.1f})  flux ratio {fr:.2f}")
        ps = fs = None
        del psis, phis
    if fetch_only:
        log(f"recovery downloads ready; archive usage {D.usage()}")
        return None
    t = Table(rows=rows) if rows else Table()
    if rows:
        (run / "recovery").mkdir(exist_ok=True)
        # other-filter results go to their own file, so the night-to-night table keeps its meaning
        name = out_name or ("recovery_selftest.ecsv" if self_test else
                "recovery_filters.ecsv" if filters and not any(r["filter"] == filt for r in rows) else "recovery.ecsv")
        t.write(run / name, overwrite=True)
        t.pprint(max_lines=80, max_width=200)
    log(f"recovery done; archive usage {D.usage()}")
    return t


def _plot(path, psis, phis, xy, half, dx, dy, snr_n, title, r=20):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    # S/N-weighted stack of matched-filter flux around the best position
    P = np.zeros((2 * r + 1, 2 * r + 1))
    F = np.zeros_like(P)
    for psi, phi, (x, y) in zip(psis, phis, xy, strict=True):
        ix, iy = int(round(x)) + dx, int(round(y)) + dy
        if r <= ix < psi.shape[1] - r and r <= iy < psi.shape[0] - r:
            P += psi[iy - r:iy + r + 1, ix - r:ix + r + 1]
            F += phi[iy - r:iy + r + 1, ix - r:ix + r + 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        S = P / np.sqrt(F)
    fig, ax = plt.subplots(1, 2, figsize=(8, 4.3))
    c = S[r - 3:r + 4, r - 3:r + 4]
    top = float(np.nanmax(c)) if np.isfinite(c).any() else 6.0
    ax[0].imshow(S, origin="lower", cmap="gray", vmin=-0.4 * max(top, 6), vmax=max(top, 6))
    ax[0].set_title("stack at the best spot (S/N)", fontsize=9)
    peak = float(np.nanmax(snr_n)) if np.isfinite(snr_n).any() else 6.0
    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad("white")          # masked: static sources (stars, galaxies) are blanked out
    ax[1].imshow(snr_n, origin="lower", cmap=cmap, vmin=2.5, vmax=max(6, peak),
                 extent=[-half - .5, half + .5, -half - .5, half + .5])
    ax[1].plot([0], [0], "+", color="cyan", ms=12)
    ax[1].add_patch(plt.Circle((dx, dy), max(3, half / 12), fill=False, color="red", lw=1.5))
    ax[1].set_title("S/N over the search box (+ prediction, o strongest spot,\nwhite = blanked: star or galaxy)",
                    fontsize=8)
    fig.suptitle(title, fontsize=9)
    fig.savefig(path, dpi=90)
    plt.close(fig)
