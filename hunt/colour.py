"""Colour picture of a recovered moving object from one night's g, r, i exposures.

The filters were taken one after the other (e.g. r, then i, then g), so a plain colour composite of the
field shows the asteroid as three separate dots. Here each filter is stacked in the asteroid's own frame
(cutouts shifted along its measured motion, median-combined): the asteroid is one dot, stars smear out
and the median removes most of them. Brightness is PS1-calibrated (`recover` mag_cal / zp_offset) and
divided by the Sun's colour, so an object with the Sun's colours comes out white: a tint is real colour
(redder than the Sun = typical of stony S-type asteroids; neutral = carbon-rich C-type), given the errors.

Input: a `recover` result table with recovered rows for the object in each filter of one night (with
ra_rec/dec_rec/mjd_rec), e.g. `decam-recover <run> --ids N --nights <discovery night> --filters g r i
--out recovery_colours.ecsv`. Images come from the download cache (no new archive requests normally).
CPU only, small memory (cutouts).
"""
import json
from pathlib import Path

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table
from astropy.wcs import WCS
from scipy.ndimage import shift as nd_shift

from . import decam as D
from .stack import ZP_COMMON

RUNS = Path("/data/runs")
# The Sun's colours in the Pan-STARRS1 system (Tonry et al. 2012, ApJ 750, 99: g-r 0.39, r-i 0.12;
# approximate, +-0.02)
SUN = {"g-r": 0.39, "r-i": 0.12}
RGB = ("i", "r", "g")          # red, green, blue


def is_current(run, cid, png):
    """Does a saved colour picture belong to this lead number as it is now? A search done again renumbers its leads, and the
    picture of another object must not show up with the new one. Pictures from before 2027-01-02 don't say: trusted."""
    from .provenance import manifest_id, track_id
    try:
        made_for = json.loads(Path(png).with_suffix(".json").read_text()).get("track_id")
    except (OSError, ValueError):
        return Path(png).exists()
    if not made_for:
        return Path(png).exists()
    from .tablecache import table
    c = table(run / "candidates.ecsv")
    c = c[np.asarray(c["id"]) == cid]
    return bool(len(c)) and Path(png).exists() and track_id(c[0], manifest_id(run)) == made_for


def _predict(c, mjd):
    dth = (np.asarray(mjd) - float(c["mjd_mid"])) * 24
    dec = float(c["dec_mid"]) + float(c["dec_rate"]) * dth / 3600
    ra = float(c["ra_mid"]) + float(c["ra_rate"]) * dth / 3600 / np.cos(np.radians(float(c["dec_mid"])))
    return ra, dec


def _stamp(run_info, c, row, ccd, half, max_exp, log):
    """Median of the cutouts of one filter, in the object's frame, calibrated flux units
    (mag = ZP_COMMON - 2.5 log10(sum of flux))."""
    from .recover import _spread
    night, f = str(row["night"]), str(row["filter"])
    ex = [e for e in D.find_exposures(night, run_info.get("proposal"), run_info["ra"], run_info["dec"])
          if e["filter"] == f]
    ex = _spread(ex, max_exp)
    paths = D.fetch(ex, ccd, log=log)
    # offset of the measured position from the straight-line prediction (orbit curvature over a day)
    ra_p, dec_p = _predict(c, float(row["mjd_rec"]))
    d_ra = ((float(row["ra_rec"]) - ra_p + 180) % 360 - 180) * np.cos(np.radians(dec_p))
    d_dec = float(row["dec_rec"]) - dec_p
    dm = float(row["zp_offset"]) if np.isfinite(row["zp_offset"]) else np.nan
    cuts = []
    m = half + 4
    for p in paths:
        if p is None:
            continue
        data, hdr, zp, mjd, fwhm, _ = D._read(p[0], p[1], ccd)
        if not np.isfinite(zp):
            continue
        ra, dec = _predict(c, mjd)
        ra += d_ra / np.cos(np.radians(dec))
        dec += d_dec
        x, y = WCS(hdr).world_to_pixel(SkyCoord(ra, dec, unit="deg"))
        ix, iy = int(round(float(x))), int(round(float(y)))
        H, W = data.shape
        if not (m <= ix < W - m and m <= iy < H - m):
            continue
        cut = data[iy - m:iy + m + 1, ix - m:ix + m + 1].copy()
        bad = ~np.isfinite(cut)
        if bad.mean() > 0.3:
            continue
        cut -= np.nanmedian(data[max(0, iy - 200):iy + 200, max(0, ix - 200):ix + 200])
        cut *= 10 ** (-0.4 * (zp - ZP_COMMON))
        if np.isfinite(dm):
            cut *= 10 ** (-0.4 * dm)
        sh = (iy - float(y), ix - float(x))        # move the object onto the cutout centre
        cut = nd_shift(np.nan_to_num(cut), sh, order=1, mode="constant")
        badm = nd_shift(bad.astype(np.float32), sh, order=1, mode="constant", cval=1.0) > 0.1
        cut[badm] = np.nan
        cuts.append(cut[4:-4, 4:-4])
    if not cuts:
        return None, 0
    return np.nanmedian(np.stack(cuts), axis=0), len(cuts)


def colours(rows):
    """Colours (calibrated) and errors from recover rows, per filter: dict band -> (mag, err)."""
    out = {}
    for r in rows:
        if r["verdict"] == "recovered" and np.isfinite(r["mag_cal"]):
            out[str(r["filter"])] = (float(r["mag_cal"]), float(1.0857 / max(float(r["snr"]), 1e-3)))
    col = {}
    for a, b in (("g", "r"), ("r", "i")):
        if a in out and b in out:
            col[f"{a}-{b}"] = (round(out[a][0] - out[b][0], 2), round(float(np.hypot(out[a][1], out[b][1])), 2))
    return out, col


def _centre(stamp, half, r=4):
    """Sub-pixel shift that puts the object's light-weighted centre (central box) on the stamp centre."""
    s = np.nan_to_num(stamp)
    box = s[half - r:half + r + 1, half - r:half + r + 1]
    w = np.clip(box - np.median(s), 0, None)
    if w.sum() <= 0:
        return stamp
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    dy, dx = float((w * yy).sum() / w.sum()), float((w * xx).sum() / w.sum())
    if np.hypot(dx, dy) > 2:          # not a clear central source: leave as is
        return stamp
    return nd_shift(s, (-dy, -dx), order=1, mode="nearest")


def describe(col, span_h=0.0):
    """Plain-language reading of g-r (the best-measured colour for asteroid types). span_h: hours between
    the first and last filter: an asteroid's brightness changes as it rotates, so colours from filters
    taken hours apart mix colour and rotation."""
    txt = _describe(col)
    if span_h > 0.5 and "g-r" in col:
        txt += f" (filters taken over {span_h:.1f} h: rotation can mimic colour)"
    return txt


def _describe(col):
    if "g-r" not in col:
        return "colour not measured"
    v, e = col["g-r"]
    sun = SUN["g-r"]
    if e > 0.15:
        return f"g-r {v:.2f} +- {e:.2f}: too uncertain to say what type"
    if v - sun > 2 * e and v > 0.5:
        return (f"g-r {v:.2f} +- {e:.2f}, redder than the Sun ({sun}): typical of stony (S-type) asteroids")
    if abs(v - sun) <= 2 * e or v <= 0.5:
        return (f"g-r {v:.2f} +- {e:.2f}, close to the Sun's colour ({sun}): typical of carbon-rich "
                f"(C-type) asteroids")
    return f"g-r {v:.2f} +- {e:.2f}"


def colour_image(run, cid, night=None, table="recovery_colours.ecsv", half=30, max_exp=30, out=None, log=print):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    run = Path(run if str(run).startswith("/") else RUNS / run)
    info = json.loads((run / "run.json").read_text())
    cands = Table.read(run / "candidates.ecsv")
    c = cands[cands["id"] == cid][0]
    from .provenance import current_rows, manifest_id, track_id
    t = current_rows(run, Table.read(run / table))
    night = night or info["night"]
    rows = [r for r in t if int(r["id"]) == cid and str(r["night"]) == night and r["verdict"] == "recovered"]
    if not rows or "ra_rec" not in t.colnames:
        raise SystemExit(f"no recovered rows with positions for #{cid} on {night} in {table}")
    mags, col = colours(rows)
    stamps, n = {}, {}
    for r in rows:
        ccd = int(r["ccd"]) if "ccd" in r.colnames and np.isfinite(r["ccd"]) else int(info["ccdnum"])
        stamps[str(r["filter"])], n[str(r["filter"])] = _stamp(info, c, r, ccd, half, max_exp, log)
    have = [f for f in RGB if stamps.get(f) is not None]
    span_h = float(np.ptp([float(r["mjd_rec"]) for r in rows]) * 24) if len(rows) > 1 else 0.0
    from scipy.ndimage import gaussian_filter
    # colour panel: each filter centred on the object (sub-pixel differences between the filters' measured
    # positions would show as coloured fringes) and lightly smoothed (pixel noise would show as confetti)
    stamps_c = {f: gaussian_filter(_centre(stamps[f], half), 1.0) for f in have}
    # divide by the Sun's colour: a solar-coloured object has equal r, g, b
    norm = {"r": 1.0, "g": 10 ** (-0.4 * SUN["g-r"]), "i": 10 ** (0.4 * SUN["r-i"])}
    sc = {f: (stamps_c[f] - np.nanmedian(stamps_c[f])) / norm[f] for f in have}   # zero background in each
    ctr = slice(half - 3, half + 4)
    peak = max(float(np.nanmax(sc[f][ctr, ctr])) for f in have)
    soft = 0.08 * peak
    rgb = np.zeros((2 * half + 1, 2 * half + 1, 3))
    for k, f in enumerate(RGB):
        if f in sc:
            v = np.arcsinh(np.clip(np.nan_to_num(sc[f]), 0, None) / soft) / np.arcsinh(peak / soft)
            rgb[..., k] = np.clip(v, 0, 1)
    fig, ax = plt.subplots(1, len(have) + 1, figsize=(3 * (len(have) + 1), 3.4))
    for a, f in zip(ax, [f for f in "gri" if f in have]):
        s = stamps[f]
        lo, hi = np.nanpercentile(s, [5, 99.7])
        a.imshow(s, origin="lower", cmap="gray", vmin=lo, vmax=max(hi, float(np.nanmax(s[ctr, ctr]))))
        m = mags.get(f)
        a.set_title(f"{f}: {m[0]:.2f} +- {m[1]:.2f}  ({n[f]} exp)" if m else f, fontsize=9)
        a.set_xticks([]), a.set_yticks([])
    ax[-1].imshow(rgb, origin="lower")
    ax[-1].set_title("colour (i, r, g = red, green, blue;\nSun's colour = white)", fontsize=9)
    ax[-1].set_xticks([]), ax[-1].set_yticks([])
    import textwrap
    fig.suptitle("\n".join(textwrap.wrap(f"#{cid} {night}: {describe(col, span_h)}", 120)), fontsize=9)
    fig.tight_layout()
    out = Path(out) if out else run / "recovery" / f"colour_{cid:04d}_{night}.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    from PIL import Image          # the colour panel alone (public site: no positions in it)
    Image.fromarray((rgb[::-1] * 255).astype(np.uint8)).resize((240, 240), Image.BICUBIC).save(
        out.with_name(out.stem + "_rgb.png"))
    res = dict(id=cid, track_id=track_id(c, manifest_id(run)), night=night, mags={k: [round(v[0], 2), round(v[1], 2)] for k, v in mags.items()},
               colours=col, description=describe(col, span_h), span_hours=round(span_h, 2), image=str(out), n_exposures=n,
               sun=SUN, calibration="PS1 DR1 stars (hunt/photcal.py)")
    out.with_suffix(".json").write_text(json.dumps(res, indent=1))
    log(json.dumps(res))
    return res
