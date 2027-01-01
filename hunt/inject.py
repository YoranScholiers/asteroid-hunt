"""Inject synthetic moving objects into a Stack (in place) to measure recovery / depth."""
import numpy as np

from .search import EARTH_RATE
from .stack import ZP_COMMON, parallax_shifts


def _add_psf(img, x, y, flux, sigma, r=7):
    ix, iy = int(round(x)), int(round(y))
    H, W = img.shape
    if not (r <= ix < W - r and r <= iy < H - r):
        return False
    yy, xx = np.mgrid[iy - r:iy + r + 1, ix - r:ix + r + 1]
    g = np.exp(-0.5 * ((xx - x) ** 2 + (yy - y) ** 2) / sigma ** 2)
    g *= flux / g.sum()
    sl = img[iy - r:iy + r + 1, ix - r:ix + r + 1]
    if not np.isfinite(sl[r, r]):
        return False
    sl += g.astype(np.float32)
    return True


def _add_trail(img, x, y, flux, sigma, dx, dy):
    """A point source smeared along (dx, dy) px (its motion during the exposure): flux split over sub-steps of
    <= 0.5 px. Returns True if most of it landed."""
    L = float(np.hypot(dx, dy))
    k = max(1, int(np.ceil(L / 0.5)))
    if k == 1:
        return _add_psf(img, x, y, flux, sigma)
    f = np.linspace(-0.5, 0.5, k)
    return sum(_add_psf(img, x + a * dx, y + a * dy, flux / k, sigma, r=7) for a in f) > k / 2


def inject(stack, n, mode, mag_range=(19.0, 22.5), dist_range=(30.0, 120.0), vmax_mba=1500.0, seed=1,
           min_frac=0.7, vmin_frac=0.1, trailed=False, anywhere=False):
    """Returns truth: list of dicts with mag, dist, track (T,2) native geocentric pixels.
    trailed: smear each fake along its motion during one epoch's exposure (stack.exptime), as real fast movers are
    (2026-12-14; matters above ~30"/h: 60"/h in 120 s = 2"). Off by default: the validated depths used points.
    anywhere: the random place is where the fake is at a random moment instead of at the first image, so it may come onto
    the detector later (min_frac still holds). Off by default: older tests all started on the detector."""
    rng = np.random.default_rng(seed)
    H, W = stack.shape
    zt = stack.zt
    truth = []
    tries = 0
    shift_cache = {}
    while len(truth) < n and tries < 50 * n:
        tries += 1
        mag = rng.uniform(*mag_range)
        if mode == "tno":
            u = rng.uniform(1 / dist_range[1], 1 / dist_range[0])
            d = 1 / u
            key = round(d, 1)
            if key not in shift_cache:
                shift_cache[key] = parallax_shifts(stack, key)
            s = shift_cache[key]
            vmag = rng.uniform(0.3, 1.2) * EARTH_RATE * d ** -1.5 / stack.pixscale
        else:
            d, s = None, np.zeros((len(zt), 2))
            vmag = rng.uniform(vmin_frac, 1.0) * vmax_mba
        ang = rng.uniform(0, 2 * np.pi)
        v = vmag * np.array([np.cos(ang), np.sin(ang)])
        c0 = rng.uniform([50, 50], [W - 50, H - 50])
        if anywhere:
            k = rng.integers(len(zt))
            c0 = c0 - v * zt[k] + s[k]
        g = c0[None] + v[None] * zt[:, None] - s
        inb = (g[:, 0] > 10) & (g[:, 0] < W - 10) & (g[:, 1] > 10) & (g[:, 1] < H - 10)
        if inb.mean() < min_frac:
            continue
        flux = 10 ** (-0.4 * (mag - ZP_COMMON))
        if trailed:
            dxy = v * float(stack.exptime) / 86400.0          # px moved during one exposure
            placed = sum(_add_trail(stack.sci[t], g[t, 0], g[t, 1], flux, stack.sigma_psf[t], *dxy)
                         for t in range(len(zt)))
        else:
            placed = sum(_add_psf(stack.sci[t], g[t, 0], g[t, 1], flux, stack.sigma_psf[t]) for t in range(len(zt)))
        if placed < min_frac * len(zt):
            continue
        truth.append(dict(mag=mag, dist=d, vx=v[0], vy=v[1], track=g, epochs_placed=placed))
    return truth


def raw(n, **kw):
    """For decam.stack_from_res(fakes=): plants the fakes in the aligned images, before the night's median and the star
    mask are made from them (inject() alone adds them afterwards and cannot see what those steps do to an object)."""
    from types import SimpleNamespace

    def plant(cube, mjd, fwhm, expt, pixscale):
        view = SimpleNamespace(sci=cube, shape=cube.shape[1:], zt=mjd - mjd[0], sigma_psf=fwhm / 2.355, pixscale=pixscale,
                               exptime=float(np.median(expt)))
        return inject(view, n, "night", **kw)
    return plant


def evaluate(truth, final, tol_px=3.0):
    """Match injected objects to final candidates (median track offset). Returns table rows."""
    rows = []
    for tr in truth:
        best = None
        for c in final:
            dd = np.hypot(*(c["track"] - tr["track"]).T)
            off = np.median(dd)
            if off < tol_px and (best is None or off < best[0]):
                best = (off, c)
        rows.append(dict(mag=tr["mag"], dist=tr["dist"] or 0, found=best is not None,
                         offset=best[0] if best else np.nan, lh=best[1]["lh"] if best else np.nan,
                         passed=bool(best[1]["pass"]) if best else False,
                         clear_dot=bool(best[1].get("clear_dot")) if best else False))
    return rows
