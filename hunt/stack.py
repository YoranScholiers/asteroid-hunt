"""Build an aligned, calibrated time series of difference images (ZTF loader here; DECam in decam.py)."""
import time
from dataclasses import dataclass, field

import numpy as np
from astropy import units as u
from astropy.coordinates import EarthLocation
from astropy.io import fits
from astropy.wcs import WCS
from joblib import Parallel, delayed
from reproject import reproject_interp
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import binary_dilation, binary_erosion, map_coordinates

from .gpulock import DEVICE

ZP_COMMON = 26.0
PIXSCALE = 1.012  # arcsec/px
PALOMAR = EarthLocation(lon=-116.8597 * u.deg, lat=33.3563 * u.deg, height=1712 * u.m)  # ZTF, MPC I41
PSF_SIZE = 15
EDGE_PX = 10          # masked margin along each epoch's data boundary


@dataclass
class Stack:
    sci: np.ndarray            # (T, H, W) float32, background-subtracted, ZP=26 flux units, NaN = no data
    var: np.ndarray            # (T, H, W) float32 variance, NaN = no data
    psf: list                  # T native PSF kernels (PSF_SIZE x PSF_SIZE, normalised)
    sigma_psf: np.ndarray      # (T,) Gaussian-equivalent PSF sigma, native px
    times: np.ndarray          # (T,) MJD mid-exposure
    wcs: WCS                   # common (geocentric) grid
    names: list
    maglim: np.ndarray
    info: dict = field(default_factory=dict)
    # instrument (defaults: ZTF)
    pixscale: float = PIXSCALE                 # arcsec/px
    location: EarthLocation = field(default_factory=lambda: PALOMAR)   # observatory, for parallax
    mpc_code: str = "I41"                      # MPC station code (SkyBoT, ADES)
    exptime: float = 30.0                      # s per epoch image (after any grouping)
    instrument: str = "ZTF"

    @property
    def zt(self):
        return self.times - self.times[0]

    @property
    def shape(self):
        return self.sci.shape[1:]


def reproject_bilinear(data, wcs_in, wcs_out, shape, step=32, max_err_px=0.01):
    """Bilinear resampling of `data` (wcs_in) onto `shape` pixels of wcs_out; NaN where any input pixel
    used is NaN or outside. Same result as reproject_interp(order="bilinear") but ~15x faster: the full
    WCS transform (with distortion terms) is evaluated only on a `step`-px grid and spline-interpolated
    to every pixel. The interpolated mapping is checked at the grid-cell centres; if it is off by more
    than max_err_px (a WCS that is not smooth on that scale) the exact, slow path is used instead."""
    H, W = shape
    ys = np.unique(np.r_[np.arange(0, H, step), H - 1]).astype(float)
    xs = np.unique(np.r_[np.arange(0, W, step), W - 1]).astype(float)
    gx, gy = np.meshgrid(xs, ys)
    px, py = wcs_in.world_to_pixel_values(*wcs_out.pixel_to_world_values(gx, gy))
    ok = np.isfinite(px).all() and np.isfinite(py).all()
    if ok:
        fx = RectBivariateSpline(ys, xs, px)
        fy = RectBivariateSpline(ys, xs, py)
        cy, cx = (ys[:-1] + ys[1:]) / 2, (xs[:-1] + xs[1:]) / 2
        tx, ty = wcs_in.world_to_pixel_values(*wcs_out.pixel_to_world_values(*np.meshgrid(cx, cy)))
        ok = bool(np.nanmax(np.hypot(fx(cy, cx) - tx, fy(cy, cx) - ty)) < max_err_px)
    if not ok:
        return reproject_interp((data, wcs_in), wcs_out, shape_out=shape, return_footprint=False,
                                order="bilinear").astype(np.float32)
    rows = np.arange(H, dtype=float)
    cols = np.arange(W, dtype=float)
    coords = [fy(rows, cols).astype(np.float32), fx(rows, cols).astype(np.float32)]
    good = np.isfinite(data)
    out = map_coordinates(np.where(good, data, 0).astype(np.float32), coords, order=1, mode="constant",
                          cval=0.0, prefilter=False)
    cover = map_coordinates(good.astype(np.float32), coords, order=1, mode="constant", cval=0.0, prefilter=False)
    out[cover < 0.999] = np.nan
    return out


def _load_one(diff_path, psf_path, ref_hdr, shape):
    with fits.open(diff_path) as h:
        hdu = h[1] if len(h) > 1 and h[1].data is not None else h[0]
        data = hdu.data.astype(np.float32)
        hdr = hdu.header
    zp = hdr.get("MAGZP")
    if zp is None or not np.isfinite(data).any():
        return None
    data *= 10 ** (-0.4 * (zp - ZP_COMMON))
    img = reproject_bilinear(data, WCS(hdr), WCS(ref_hdr), shape)
    img[img == 0] = np.nan
    # Difference images are unreliable within a few px of their data boundary (frame edge,
    # reprojection border, large bad regions): drop a margin so tracks can't feed on edge junk.
    good = binary_erosion(np.isfinite(img), iterations=EDGE_PX, border_value=0)
    img[~good] = np.nan
    if psf_path is not None:
        k = fits.getdata(psf_path).astype(np.float64)
        c = k.shape[0] // 2
        h2 = PSF_SIZE // 2
        k = k[c - h2:c + h2 + 1, c - h2:c + h2 + 1]
        k = np.clip(k, 0, None)
        k /= k.sum()
    else:
        k = None
    seeing = float(hdr.get("SEEING", 2.2))
    return img, k, seeing, float(hdr.get("OBSMJD")) + 15 / 86400, float(hdr.get("MAGLIM", np.nan))


def gaussian_kernel(sigma, size=PSF_SIZE):
    r = np.arange(size) - size // 2
    g = np.exp(-0.5 * (r[:, None] ** 2 + r[None, :] ** 2) / sigma ** 2)
    return g / g.sum()


def load_stack(meta, paths, n_jobs=12, log=print, static_frac=0.3, static_nsig=5.0, clip_nsig=200.0):
    """Reproject all images onto the WCS of the middle image, calibrate and mask."""
    t0 = time.time()
    ok = [i for i, p in enumerate(paths["scimrefdiffimg.fits.fz"]) if p is not None]
    ref_i = ok[len(ok) // 2]
    with fits.open(paths["scimrefdiffimg.fits.fz"][ref_i]) as h:
        ref_hdr = WCS(h[1].header).to_header()
        shape = h[1].data.shape
    res = Parallel(n_jobs=n_jobs)(
        delayed(_load_one)(paths["scimrefdiffimg.fits.fz"][i], paths["diffimgpsf.fits"][i], ref_hdr, shape) for i in ok)
    keep = [(i, r) for i, r in zip(ok, res) if r is not None]
    # one image per exposure time (same exposure can't appear twice in a single-quadrant unit)
    keep.sort(key=lambda x: x[1][3])
    T = len(keep)
    sci = np.empty((T,) + shape, np.float32)
    var = np.empty((T,) + shape, np.float32)
    psfs, sig, times, names, maglim = [], [], [], [], []
    for j, (i, (img, k, seeing, mjd, ml)) in enumerate(keep):
        med = np.nanmedian(img)
        s = 1.4826 * np.nanmedian(np.abs(img - med))
        img -= med
        img[np.abs(img) > clip_nsig * s] = np.nan
        sci[j] = img
        var[j] = np.where(np.isfinite(img), s * s, np.nan)
        sp = seeing / 2.355 / PIXSCALE
        psfs.append(k if k is not None else gaussian_kernel(sp))
        sig.append(sp)
        times.append(mjd)
        names.append(str(paths["scimrefdiffimg.fits.fz"][i].name))
        maglim.append(ml)
    return finalize_stack(sci, var, psfs, np.array(sig), np.array(times), WCS(ref_hdr), names,
                          np.array(maglim), t0, log, static_frac, static_nsig)


def static_mask(sci, var, static_frac=0.3, static_nsig=5.0, pixscale=PIXSCALE):
    """Pixels significant in many epochs are subtraction residuals (stars, galaxies, bad columns),
    not moving objects. Bright residuals get a wider halo. Sizes are tuned on ZTF (1.01"/px) and
    scale with the pixel size, so they mean the same on the sky for other cameras."""
    k = PIXSCALE / pixscale
    z = np.abs(sci) / np.sqrt(var)
    hits = np.nansum(z > static_nsig, axis=0)
    valid = np.isfinite(sci).sum(axis=0)
    static = (hits >= np.maximum(3, static_frac * valid))
    static = binary_dilation(static, iterations=max(1, round(2 * k)))
    # bright residuals have faint wings beyond the masked core: grow big masked blobs more
    from scipy.ndimage import label
    lab, n = label(static)
    if n:
        sizes = np.bincount(lab.ravel())
        big_ids = np.where(sizes > 60 * k * k)[0]
        big_ids = big_ids[big_ids > 0]                 # label 0 is background
        static |= binary_dilation(np.isin(lab, big_ids), iterations=max(1, round(6 * k)))
    return static


def finalize_stack(sci, var, psfs, sig, times, wcs, names, maglim, t0, log, static_frac=0.3, static_nsig=5.0,
                   **instrument):
    """Static mask + noise renormalisation + Stack object; shared by all instrument loaders."""
    T, shape = sci.shape[0], sci.shape[1:]
    static = static_mask(sci, var, static_frac, static_nsig, instrument.get("pixscale", PIXSCALE))
    sci[:, static] = np.nan
    var[:, static] = np.nan
    fac = renormalize_variance(sci, var, np.asarray(sig))
    st = Stack(sci, var, psfs, np.asarray(sig), np.asarray(times), wcs, names, np.asarray(maglim), **instrument)
    st.info = dict(static_masked_frac=float(static.mean()), load_s=round(time.time() - t0, 1),
                   noise_renorm_native=[round(float(f), 3) for f in fac])
    log(f"noise renormalisation (native): median factor {np.median(fac):.2f} (range {fac.min():.2f}-{fac.max():.2f})")
    log(f"stack: {T} epochs, {shape[1]}x{shape[0]} px, static mask {static.mean():.2%}, "
        f"median maglim {np.nanmedian(maglim):.2f} ({time.time() - t0:.0f} s)")
    return st


def parallax_shifts(stack, dist_au):
    """Per-epoch pixel offset s(t) (T,2) so that c = g + s is the parallax-corrected position for
    an object at `dist_au` (heliocentric/barycentric), relative to the first epoch. Within one
    quadrant (<1 deg) KBMOD's correction is very nearly a pure translation per epoch."""
    from kbmod.reprojection_utils import correct_parallax_geometrically_vectorized
    H, W = stack.shape
    cen = stack.wcs.pixel_to_world(W / 2, H / 2)
    T = len(stack.times)
    corr = correct_parallax_geometrically_vectorized(
        np.full(T, cen.ra.deg), np.full(T, cen.dec.deg), stack.times, dist_au, stack.location, return_geo_dists=False)
    x, y = stack.wcs.world_to_pixel(corr)
    s = np.stack([x - W / 2, y - H / 2], axis=1)
    return s - s[0]


def bin_stack(stack, b=2):
    """b x b binning (flux-conserving sums; partially-masked blocks rescaled; blocks with < 70% valid
    pixels -> NaN, i.e. < 3 of 4 for b = 2)."""
    T, H, W = stack.sci.shape
    Hb, Wb = H // b * b, W // b * b
    s = stack.sci[:, :Hb, :Wb].reshape(T, Hb // b, b, Wb // b, b)
    v = stack.var[:, :Hb, :Wb].reshape(T, Hb // b, b, Wb // b, b)
    n = np.isfinite(s).sum(axis=(2, 4)).astype(np.float32)
    nn = float(b * b)
    with np.errstate(invalid="ignore", divide="ignore"):
        sb = np.nansum(s, axis=(2, 4)) * nn / n
        vb = np.nansum(v, axis=(2, 4)) * (nn / n) ** 2
    bad = n < np.ceil(0.7 * nn)
    sb[bad] = np.nan
    vb[bad] = np.nan
    return sb.astype(np.float32), vb.astype(np.float32)


def bin2(stack):
    return bin_stack(stack, 2)


def shift_stack(sb, vb, shifts_b):
    """Place each binned epoch at integer offset shifts_b[t] in a larger common frame.
    Returns (sci, var, origin) where frame coord = image coord + shift + origin."""
    sh = np.round(shifts_b).astype(int)
    ox, oy = -sh[:, 0].min(), -sh[:, 1].min()
    T, H, W = sb.shape
    Wo, Ho = W + sh[:, 0].max() + ox, H + sh[:, 1].max() + oy
    so = np.full((T, Ho, Wo), np.nan, np.float32)
    vo = np.full((T, Ho, Wo), np.nan, np.float32)
    for t in range(T):
        x0, y0 = sh[t, 0] + ox, sh[t, 1] + oy
        so[t, y0:y0 + H, x0:x0 + W] = sb[t]
        vo[t, y0:y0 + H, x0:x0 + W] = vb[t]
    return so, vo, np.array([ox, oy]), sh


def renormalize_variance(sci, var, sigmas, device=DEVICE, sample=4):
    """Scale each epoch's variance so the PSF-matched S/N map psi/sqrt(phi) has unit robust spread.
    Corrects for pixel-correlated noise (reprojection interpolation, image differencing), which
    otherwise inflates likelihoods. Works on any (T,H,W) stack (native or binned). In place."""
    import torch
    T = sci.shape[0]
    factors = np.ones(T)
    for t in range(T):
        k = torch.from_numpy(gaussian_kernel(float(sigmas[t]), size=max(7, int(6 * sigmas[t]) | 1))).float().to(device)
        p = k.shape[0] // 2
        s = torch.from_numpy(np.nan_to_num(sci[t] / var[t])).to(device)
        iv = torch.from_numpy(np.nan_to_num(1.0 / var[t])).to(device)
        psi = torch.nn.functional.conv2d(s[None, None], k[None, None], padding=p)[0, 0]
        phi = torch.nn.functional.conv2d(iv[None, None], (k * k)[None, None], padding=p)[0, 0]
        good = torch.from_numpy(np.isfinite(sci[t])).to(device)
        # only pixels whose whole PSF footprint has data
        full = torch.nn.functional.conv2d((~good)[None, None].float(), torch.ones_like(k)[None, None], padding=p)[0, 0] == 0
        snr = (psi / phi.clamp(min=1e-12).sqrt())[full & (phi > 0)][::sample]
        if snr.numel() > 1000:
            med = snr.median()
            mad = (snr - med).abs().median()
            f = float(1.4826 * mad)
            if np.isfinite(f) and f > 0:
                factors[t] = f
                var[t] *= f * f
    return factors
