"""Phase 1 pilot: recover a KNOWN distant object in real ZTF data with KBMOD.

Steps
  1. Horizons ephemeris for the target (observatory I41 = ZTF/Palomar).
  2. IRSA IBE query: all ZTF images (one filter) overlapping the track.
  3. Download difference-image cutouts (scimrefdiffimg) covering the whole track.
  4. Scale to a common zero point, estimate noise, reproject onto one TAN grid.
  5. Blind-ish KBMOD GPU search: speeds 20-100 px/day, angles within +-25 deg of
     the local ecliptic (retrograde/westward). No use of the target's ephemeris.
  6. Compare the best candidates with the Horizons track, and identify the top
     candidate with IMCCE SkyBoT.

Usage (inside container):  python scripts/ztf_pilot.py [--days D] [--max-images N]
Outputs go to /data/pilot/<name>/.
"""
import argparse
import json
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
from astropy import units as u
from astropy.coordinates import GeocentricTrueEcliptic, SkyCoord
from astropy.io import fits
from astropy.table import Table
from astropy.time import Time
from astropy.wcs import WCS
from astroquery.imcce import Skybot
from astroquery.jplhorizons import Horizons
from reproject import reproject_interp

from kbmod.core.psf import PSF
from kbmod.search import StackSearch, kb_has_gpu
from kbmod.reprojection_utils import (correct_parallax_geometrically_vectorized, fit_barycentric_wcs,
                                      invert_correct_parallax_vectorized)
from kbmod.trajectory_generator import KBMODV1Search, VelocityGridSearch
from astropy.coordinates import EarthLocation

IBE_SEARCH = "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci"
IBE_DATA = "https://irsa.ipac.caltech.edu/ibe/data/ztf/products/sci"
PIXSCALE = 1.012  # arcsec / px (ZTF native)
ZP_COMMON = 26.0
PALOMAR = EarthLocation(lon=-116.8597 * u.deg, lat=33.3563 * u.deg, height=1712 * u.m)  # ZTF, I41

p = argparse.ArgumentParser()
p.add_argument("--name", default="makemake2021")
p.add_argument("--hid", default="136472")            # Horizons id (Makemake)
p.add_argument("--start", default="2021-03-20")
p.add_argument("--days", type=float, default=16)
p.add_argument("--field", type=int, default=0)   # 0 = any
p.add_argument("--ccd", type=int, default=0)
p.add_argument("--qid", type=int, default=0)
p.add_argument("--filter", default="zr")
p.add_argument("--max-images", type=int, default=0)
p.add_argument("--vmin", type=float, default=20.0)   # px/day
p.add_argument("--vmax", type=float, default=100.0)
p.add_argument("--bary-dist", type=float, default=0.0,
               help="assumed distance from the Sun (AU). >0: correct each image for Earth's parallax "
                    "(KBMOD 'EBD' reprojection) and search small velocities in that frame")
p.add_argument("--bary-vmax", type=float, default=20.0, help="max |v| (px/day) per axis in the parallax-corrected frame")
p.add_argument("--tol", type=float, default=1.0)  # px of trail error allowed at end of baseline
p.add_argument("--ang-halfwidth", type=float, default=25.0)  # deg around ecliptic
args = p.parse_args()

out = Path("/data/pilot") / args.name
raw = out / "raw"
raw.mkdir(parents=True, exist_ok=True)
log_lines = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    log_lines.append(s)


t_start = time.time()
log(f"KBMOD GPU available: {kb_has_gpu()}")

# ---------------------------------------------------------------- 1. ephemeris
t0 = Time(args.start)
jd0, jd1 = t0.jd, t0.jd + args.days
eph = Horizons(id=args.hid, location="I41",
               epochs={"start": t0.iso[:10], "stop": (t0 + args.days).iso[:10], "step": "2h"}).ephemerides()
eph_jd = np.array(eph["datetime_jd"])
eph_ra, eph_dec = np.array(eph["RA"]), np.array(eph["DEC"])
mid_ra, mid_dec = float(np.mean(eph_ra)), float(np.mean(eph_dec))
log(f"Target {eph['targetname'][0]}  V~{float(np.median(eph['V'])):.1f}  track centre RA={mid_ra:.4f} Dec={mid_dec:.4f}")

# ---------------------------------------------------------------- 2. metadata
# Query at several points along the track so we pick up every field/CCD/quadrant
# that overlaps it (any of them, unless --field/--ccd/--qid restrict it).
where = f"filtercode='{args.filter}' AND obsjd>{jd0} AND obsjd<{jd1} AND infobits=0"
for key, val in (("field", args.field), ("ccdid", args.ccd), ("qid", args.qid)):
    if val:
        where += f" AND {key}={val}"
tabs = []
for k in np.linspace(0, len(eph_ra) - 1, 7).astype(int):
    r = requests.get(IBE_SEARCH, params={"POS": f"{eph_ra[k]},{eph_dec[k]}", "ct": "csv", "WHERE": where}, timeout=120)
    r.raise_for_status()
    if r.text.count("\n") > 1:
        tabs.append(Table.read(r.text, format="ascii.csv"))
from astropy.table import unique, vstack
meta = unique(vstack(tabs, metadata_conflicts="silent"), keys=["filefracday", "field", "ccdid", "qid"])
meta.sort("obsjd")
meta["epoch"] = np.round(meta["obsjd"], 4)
epochs = np.unique(meta["epoch"])
if args.max_images and len(epochs) > args.max_images:
    epochs = epochs[np.linspace(0, len(epochs) - 1, args.max_images).astype(int)]
    meta = meta[np.isin(meta["epoch"], epochs)]
log(f"ZTF images selected: {len(meta)} quadrant images = {len(epochs)} exposures on "
    f"{len(np.unique(np.floor(meta['obsjd'] - 0.5)))} nights, "
    f"{len(np.unique(meta['field']))} field(s), filter {args.filter}")

# ---------------------------------------------------------------- 3. download
track_span = np.hypot((eph_ra.max() - eph_ra.min()) * np.cos(np.radians(mid_dec)), eph_dec.max() - eph_dec.min())
cut_deg = min(track_span + 0.12, 0.8)
log(f"Track length {track_span * 3600:.0f}\" -> cutout size {cut_deg:.2f} deg")


def diff_url(row):
    ffd = str(row["filefracday"])
    name = (f"ztf_{ffd}_{row['field']:06d}_{row['filtercode']}_c{row['ccdid']:02d}_"
            f"{row['imgtypecode']}_q{row['qid']}_scimrefdiffimg.fits.fz")
    return f"{IBE_DATA}/{ffd[:4]}/{ffd[4:8]}/{ffd[8:]}/{name}", name


def fetch(url, center, dest):
    for attempt in range(4):
        try:
            rr = requests.get(url, params={"center": center, "size": f"{cut_deg}", "gzip": "false"}, timeout=300)
            if rr.status_code in (400, 404) or not rr.content.startswith(b"SIMPLE"):
                return False  # centre outside this image (or no such file)
            rr.raise_for_status()
            dest.write_bytes(rr.content)
            return True
        except Exception as e:
            log(f"  retry {attempt + 1} {dest.name}: {e}")
            time.sleep(5 * (attempt + 1))
    return False


files = []
for row in meta:
    url, name = diff_url(row)
    dest = raw / name.replace(".fits.fz", f"_cut{cut_deg:.2f}.fits")
    if not dest.exists():
        # centre on the track midpoint; if that falls outside this quadrant, centre on
        # where the track is at this epoch (the image only partly overlaps the grid then)
        ok = fetch(url, f"{mid_ra},{mid_dec}", dest)
        if not ok:
            ra_e = np.interp(row["obsjd"], eph_jd, eph_ra)
            dec_e = np.interp(row["obsjd"], eph_jd, eph_dec)
            fetch(url, f"{ra_e},{dec_e}", dest)
    files.append(dest if dest.exists() else None)
n_ok = sum(f is not None for f in files)
log(f"Downloaded/cached {n_ok}/{len(files)} difference-image cutouts")

# ---------------------------------------------------------------- 4. prepare
npx = int(np.ceil(cut_deg * 3600 / PIXSCALE * 0.95))
cw = WCS(naxis=2)
cw.wcs.ctype = ["RA---TAN", "DEC--TAN"]
BARY = args.bary_dist > 0
if BARY:
    c_mid = correct_parallax_geometrically_vectorized(
        np.array([mid_ra]), np.array([mid_dec]), np.array([(jd0 + jd1) / 2 - 2400000.5]),
        args.bary_dist, PALOMAR, return_geo_dists=False)
    grid_ra, grid_dec = float(c_mid.ra.deg[0]), float(c_mid.dec.deg[0])
    log(f"Parallax-corrected mode: assumed distance {args.bary_dist} AU")
else:
    grid_ra, grid_dec = mid_ra, mid_dec
cw.wcs.crval = [grid_ra, grid_dec]
cw.wcs.crpix = [npx / 2 + 0.5, npx / 2 + 0.5]
cw.wcs.cdelt = [-PIXSCALE / 3600, PIXSCALE / 3600]
shape = (npx, npx)

sci, var, psfs, times, used = [], [], [], [], []
for ep in epochs:
    parts, seeings, names = [], [], []
    for row, f in zip(meta, files):
        if row["epoch"] != ep or f is None:
            continue
        with fits.open(f) as hdul:
            hdu = next((h for h in hdul if h.data is not None and h.data.ndim == 2), None)
            if hdu is None:
                continue
            data = hdu.data.astype(np.float64)
            hdr = hdu.header
        zp = hdr.get("MAGZP", hdr.get("DIFFMAGZP"))
        if zp is None or not np.isfinite(data).any():
            continue
        wcs_in = WCS(hdr)
        if BARY:  # same pixels, but a WCS describing where they'd be seen from the Sun at this distance
            wcs_in, _ = fit_barycentric_wcs(wcs_in, data.shape[1], data.shape[0], args.bary_dist,
                                            Time(row["obsjd"], format="jd"), PALOMAR, seed=0)
        img, _ = reproject_interp((data * 10 ** (-0.4 * (zp - ZP_COMMON)), wcs_in), cw, shape_out=shape)
        img[img == 0] = np.nan
        # per-quadrant noise + background (different quadrants have different noise)
        med = np.nanmedian(img)
        sig = 1.4826 * np.nanmedian(np.abs(img - med))
        parts.append(((img - med), sig))
        seeings.append(hdr.get("SEEING", row["seeing"]))
        names.append(f.name)
    if not parts:
        continue
    img = np.full(shape, np.nan)
    v = np.full(shape, np.nan)
    for im, sg in parts:  # quadrants of one exposure don't overlap; just paste
        m = np.isfinite(im) & ~np.isfinite(img)
        img[m] = im[m]
        v[m] = sg ** 2
    cov = np.isfinite(img).mean()
    if cov < 0.2:
        log(f"  skip exposure {ep}: only {cov:.0%} coverage on common grid")
        continue
    sig = np.sqrt(np.nanmedian(v))
    img[np.abs(img) > 200 * sig] = np.nan  # mask bad subtraction residuals
    v[~np.isfinite(img)] = np.nan
    sci.append(img.astype(np.float32))
    var.append(v.astype(np.float32))
    psfs.append(PSF.make_gaussian_kernel(max(float(np.median(seeings)), 1.0) / 2.355 / PIXSCALE))
    times.append(ep - 2400000.5 + 15 / 86400)  # MJD, mid-exposure (30 s)
    used.append(names)
log(f"Images in stack: {len(sci)} on a {npx}x{npx} grid")
if len(sci) < 6:
    raise SystemExit("Too few usable images.")

times = np.array(times)
zt = times - times[0]
baseline = zt[-1]

# ---------------------------------------------------------------- 5. search
tol = args.tol  # px of allowed trail error at the end of the baseline
if BARY:
    # Earth's reflex motion is removed, so only the object's own (slow, nearly linear) motion
    # is left. Search all directions on a box grid.
    n = int(np.ceil(2 * args.bary_vmax / (tol / baseline)))
    gen = VelocityGridSearch(n, -args.bary_vmax, args.bary_vmax, n, -args.bary_vmax, args.bary_vmax)
    grid_desc = f"{n} x {n} (vx, vy in +-{args.bary_vmax} px/day)"
else:
    # Local ecliptic direction in pixel coords (westward = retrograde near opposition).
    c0 = SkyCoord(mid_ra * u.deg, mid_dec * u.deg).transform_to(GeocentricTrueEcliptic())
    c_w = SkyCoord(lon=c0.lon - 0.1 * u.deg, lat=c0.lat, frame=GeocentricTrueEcliptic()).icrs
    x0, y0 = cw.world_to_pixel(SkyCoord(mid_ra * u.deg, mid_dec * u.deg))
    x1, y1 = cw.world_to_pixel(c_w)
    ecl_ang = np.arctan2(y1 - y0, x1 - x0)
    hw = np.radians(args.ang_halfwidth)
    vel_steps = int(np.ceil((args.vmax - args.vmin) / (tol / baseline)))
    ang_steps = int(np.ceil(2 * hw / (tol / (baseline * args.vmax))))
    gen = KBMODV1Search(vel_steps, args.vmin, args.vmax, ang_steps, ecl_ang - hw, ecl_ang + hw)
    grid_desc = f"{vel_steps} speeds x {ang_steps} angles"
cands = list(gen)
log(f"Search grid: {grid_desc} = {len(cands):,} velocities "
    f"x {npx * npx:,} start pixels = {len(cands) * npx * npx:.2e} trajectories (baseline {baseline:.1f} d)")

search = StackSearch(sci, var, psfs, zt)
search.set_min_obs(max(5, int(0.6 * len(sci))))
search.enable_gpu_sigmag_filter([0.25, 0.75], 0.7413, 10.0)
ts = time.time()
search.search_all(cands, True)
log(f"GPU search took {time.time() - ts:.1f} s")
res = search.get_results(0, 2000)

# de-duplicate: neighbouring trajectories of the same source
uniq = []
for t in res:
    if all(np.hypot(t.x - q.x, t.y - q.y) > 10
           or np.hypot(t.x + t.vx * baseline - q.x - q.vx * baseline, t.y + t.vy * baseline - q.y - q.vy * baseline) > 10
           for q in uniq):
        uniq.append(t)
    if len(uniq) >= 10:
        break

# ---------------------------------------------------------------- 6. verify
tra = np.interp(times, eph_jd - 2400000.5, eph_ra)
tdec = np.interp(times, eph_jd - 2400000.5, eph_dec)
if BARY:  # put the known object's track in the same parallax-corrected frame
    ex, ey = cw.world_to_pixel(correct_parallax_geometrically_vectorized(
        tra, tdec, times, args.bary_dist, PALOMAR, return_geo_dists=False))
else:
    ex, ey = cw.world_to_pixel(SkyCoord(tra * u.deg, tdec * u.deg))
true_vx = np.polyfit(zt, ex, 1)[0]
true_vy = np.polyfit(zt, ey, 1)[0]
log(f"\nHorizons track on grid: start x={ex[0]:.1f} y={ey[0]:.1f}  vx={true_vx:.2f} vy={true_vy:.2f} px/day")
log("Top unique candidates (start pixel at t0, velocity px/day, likelihood):")
# epochs where the true position actually lands on valid data
covered = np.array([0 <= int(round(ey[k])) < npx and 0 <= int(round(ex[k])) < npx
                    and np.isfinite(sci[k][int(round(ey[k])), int(round(ex[k]))]) for k in range(len(sci))])
log(f"Target position has data in {covered.sum()}/{len(sci)} epochs (rest: CCD gaps / off-grid)")
lin_res = np.hypot(ex - np.polyval(np.polyfit(zt, ex, 1), zt), ey - np.polyval(np.polyfit(zt, ey, 1), zt))
log(f"Curvature: best straight line through the true track deviates up to {lin_res[covered].max():.1f} px")
rows = []
for i, t in enumerate(uniq):
    px, py = t.x + t.vx * zt, t.y + t.vy * zt
    d = np.hypot(px - ex, py - ey)
    off = float(np.median(d[covered])) if covered.any() else float("inf")
    n_on = int((d[covered] < 3).sum())
    rows.append(dict(rank=i + 1, x=t.x, y=t.y, vx=t.vx, vy=t.vy, lh=t.lh, flux=t.flux, obs=t.obs_count,
                     offset_px=off, epochs_within_3px=n_on))
    log(f"  #{i + 1}: x={t.x:5d} y={t.y:5d} vx={t.vx:7.2f} vy={t.vy:7.2f} lh={t.lh:8.1f} obs={t.obs_count:2d}  "
        f"median offset (covered epochs) = {off:6.1f} px, within 3 px in {n_on}/{covered.sum()} epochs")

best = uniq[0]
match = rows[0]["offset_px"] < 3.0
log(f"\nRESULT: {'PASS' if match else 'FAIL'} - top candidate median {rows[0]['offset_px']:.1f} px from the known "
    f"object over epochs with data ({rows[0]['epochs_within_3px']}/{covered.sum()} epochs within 3 px)")

# SkyBoT: what known object sits at the top candidate's position (mid epoch)?
imid = len(times) // 2
sky = cw.pixel_to_world(best.x + best.vx * zt[imid], best.y + best.vy * zt[imid])
if BARY:  # back from the parallax-corrected frame to where it appears from Palomar
    sky = invert_correct_parallax_vectorized(
        SkyCoord(ra=[sky.ra.deg] * u.deg, dec=[sky.dec.deg] * u.deg, distance=[args.bary_dist] * u.AU),
        Time([times[imid]], format="mjd"), PALOMAR)[0]
    sky = SkyCoord(sky.ra, sky.dec)
try:
    sb = Skybot.cone_search(sky, 30 * u.arcsec, Time(times[imid], format="mjd"), location="I41")
    for s in sb:
        log(f"SkyBoT match: {s['Name']} ({s['Type']}), V={s['V']}, sep={s['centerdist'].to(u.arcsec):.1f}")
except Exception as e:
    log(f"SkyBoT: no known object within 30\" ({e.__class__.__name__})")

# stamps along the best trajectory + coadd
R = 15
stamps = []
for k, img in enumerate(sci):
    cx, cy = int(round(best.x + best.vx * zt[k])), int(round(best.y + best.vy * zt[k]))
    s = np.full((2 * R + 1, 2 * R + 1), np.nan, np.float32)
    ys, xs = slice(max(cy - R, 0), min(cy + R + 1, npx)), slice(max(cx - R, 0), min(cx + R + 1, npx))
    s[ys.start - (cy - R): ys.stop - (cy - R), xs.start - (cx - R): xs.stop - (cx - R)] = img[ys, xs]
    stamps.append(s)
coadd = np.nanmean(stamps, axis=0)
ncol = 8
nrow = int(np.ceil((len(stamps) + 1) / ncol))
fig, axs = plt.subplots(nrow, ncol, figsize=(2 * ncol, 2.1 * nrow))
for ax in axs.flat:
    ax.axis("off")
vlim = np.nanpercentile(np.abs(coadd), 99.5)
axs.flat[0].imshow(coadd, origin="lower", cmap="gray", vmin=-vlim, vmax=vlim)
axs.flat[0].set_title("COADD", fontsize=9, color="red")
for k, s in enumerate(stamps):
    v = np.nanpercentile(np.abs(s), 99.5) if np.isfinite(s).any() else 1
    axs.flat[k + 1].imshow(s, origin="lower", cmap="gray", vmin=-v, vmax=v)
    axs.flat[k + 1].set_title(f"MJD {times[k]:.2f}", fontsize=8)
fig.suptitle(f"{args.name}: KBMOD top candidate, {len(stamps)} ZTF diff images "
             f"(offset from Horizons {rows[0]['offset_px']:.1f} px)", fontsize=11)
fig.tight_layout()
fig.savefig(out / "candidate_stamps.png", dpi=110)

json.dump(dict(args=vars(args), images=used, times_mjd=times.tolist(), candidates=rows,
               truth=dict(x0=float(ex[0]), y0=float(ey[0]), vx=float(true_vx), vy=float(true_vy)),
               passed=bool(match)), open(out / "results.json", "w"), indent=2)
log(f"\nTotal runtime {time.time() - t_start:.0f} s. Outputs in {out}")
(out / "log.txt").write_text("\n".join(log_lines) + "\n")
