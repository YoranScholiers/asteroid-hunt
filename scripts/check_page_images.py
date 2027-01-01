"""Real pictures for the public page "How a check works" (hunt/site_check.html -> site/check.html), from ONE known asteroid.

    python scripts/check_page_images.py demo RUN ID [--out hunt/site_check]     # slider strips + before/after pictures
    python scripts/check_page_images.py sheet RUN ID NAME [--out ...]           # one stacked panel of a stored stamp sheet

Cached images only (never downloads), /data/runs is only read, one stack under the GPU lock. Only a lead with status KNOWN
can be the demo: nothing of an unconfirmed object goes on that page. The files hold pixels and the asteroid's name, never a place on the sky.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
S = 49                     # size of the picture on the page
PAD = 5                    # the page smooths with an 11 x 11 dot
OFF = 40.0                 # furthest the guessed path may be off at the first / last image, px
LO, STEP = -5.0, 0.2       # grey value g (1..63) = LO + STEP * (g - 1) noise units; 0 = no data


def strips(sci, sigma, times, track, off=OFF):
    """Cut a window around the track out of every image: (sheet of all windows (uint8), what the page needs to add them up).
    Every window is centred on the real path, and large enough for guesses up to `off` px wrong at the ends."""
    t = (np.asarray(times) - np.mean([times[0], times[-1]])) * 24
    mid = np.array([np.interp(0, t, track[:, j]) for j in (0, 1)])
    rel = track - mid
    d = np.abs(rel).max(0)
    f = off / max(np.hypot(*rel[0]), np.hypot(*rel[-1]))           # largest change of speed, as a share
    hx, hy = (int(np.ceil(f * v)) + S // 2 + PAD + 1 for v in d)
    H, W = sci.shape[1:]
    out = np.zeros((len(t), 2 * hy + 1, 2 * hx + 1), np.uint8)
    for k in range(len(t)):
        ix, iy = np.round(track[k]).astype(int)
        y0, y1, x0, x1 = max(iy - hy, 0), min(iy + hy + 1, H), max(ix - hx, 0), min(ix + hx + 1, W)
        if y0 >= y1 or x0 >= x1:
            continue
        z = sci[k, y0:y1, x0:x1] / sigma[k]
        g = np.where(np.isfinite(z), np.clip(np.round((np.nan_to_num(z) - LO) / STEP) + 1, 1, 63), 0)
        out[k, y0 - iy + hy:y1 - iy + hy, x0 - ix + hx:x1 - ix + hx] = g
    meta = dict(n=len(t), w=2 * hx + 1, h=2 * hy + 1, lo=LO, step=STEP, max=round(float(f), 4),
                rel=[[round(float(a), 2), round(float(b), 2)] for a, b in rel],
                sigma=[round(float(s / np.median(sigma)), 4) for s in sigma], hours=round(float(t[-1] - t[0]), 2))
    return out.reshape(-1, out.shape[2]), meta


def added(sheet, meta, psf, guess=1.0):
    """What the page calculates: signal to noise in the middle when the images are added up along `guess` x the real speed."""
    w, h = meta["w"], meta["h"]
    im = sheet.reshape(-1, h, w)
    j, i = np.mgrid[-PAD:PAD + 1, -PAD:PAD + 1]
    phi = np.exp(-(i ** 2 + j ** 2) / (2 * psf ** 2))
    num = den = 0.0
    for k, g in enumerate(im):
        ox, oy = (int(np.floor((guess - 1) * v + 0.5)) for v in meta["rel"][k])
        q = g[h // 2 + oy - PAD:h // 2 + oy + PAD + 1, w // 2 + ox - PAD:w // 2 + ox + PAD + 1]
        ok, s = q > 0, meta["sigma"][k]
        num += (phi * ok * (LO + STEP * (q.astype(float) - 1)) / s).sum()
        den += (phi ** 2 * ok / s ** 2).sum()
    return float(num / np.sqrt(den)) if den > 0 else 0.0


def typical(sheet, meta, psf):
    """The image nearest the middle whose asteroid is as bright as in most images: not one with a lucky bright spot."""
    im = sheet.reshape(-1, meta["h"], meta["w"])
    v = [added(im[k], dict(meta, rel=[meta["rel"][k]], sigma=[meta["sigma"][k]]), psf) for k in range(len(im))]
    near = np.argsort(np.abs(np.array(v) - np.median(v)))[:max(1, len(im) // 5)]
    return int(min(near, key=lambda k: abs(k - len(im) // 2)))


def grey(a, lo, hi):
    """Dark = light, as on old photographic plates; no data = pale blue-grey."""
    v = np.clip((np.nan_to_num(a, nan=lo) - lo) / (hi - lo), 0, 1)
    g = np.round(255 * (1 - v)).astype(np.uint8)
    rgb = np.stack([g, g, g], -1)
    rgb[~np.isfinite(a)] = (205, 214, 226)
    return Image.fromarray(rgb)


def demo(run, cid, out, size=220):
    from hunt import decam as D
    from hunt.cli import RUNS, _loader_opts
    from hunt.gpulock import gpu_lock
    rd = RUNS / run
    info = json.loads((rd / "run.json").read_text())
    row = next(r for r in Table.read(rd / "candidates.ecsv") if int(r["id"]) == cid)
    if str(row["status"]) != "KNOWN" or not str(row["known"]).strip():
        raise SystemExit(f"{run} #{cid} is not a known asteroid: not for a public page")
    ex, ccd = json.loads((rd / "exposures.json").read_text()), int(info["ccdnum"])
    if D.missing_files(ex, ccd):
        raise SystemExit("images not all cached")
    tr = Table.read(rd / "cands" / f"{cid:04d}_astrometry.csv", format="csv")
    track = np.c_[tr["x"], tr["y"]].astype(float)
    kept, median = {}, D._nanmedian_rows

    def spy(cube, *a, **k):                         # the aligned images, just before the stars are taken away
        m = median(cube, *a, **k)
        if "raw" not in kept and len(cube) >= len(track):
            kept.update(raw=cube[len(cube) // 2].copy(), n=len(cube))
        return m
    o = argparse.Namespace(**info["settings"])
    with gpu_lock(f"pictures for the public page {run}"):
        D._nanmedian_rows = spy
        try:
            st = D.load_sequence(ex, D.fetch(ex, ccd, log=lambda *a: None), ccd, log=print, max_epochs=o.max_epochs_decam, **_loader_opts(o))
        finally:
            D._nanmedian_rows = median
        if len(tr) != len(st.times) or np.max(np.abs(np.asarray(tr["mjd"]) - st.times)) > 1e-6:
            raise SystemExit("the reloaded images are not those of the search")
        sigma = np.sqrt([np.nanmedian(v[::4, ::4]) for v in st.var])
        sheet, meta = strips(st.sci, sigma, st.times, track)
        k = kept["n"] * len(st.times) // kept["n"] // 2              # the same image when nothing was grouped
        H, W = st.shape
        ix, iy = (int(np.clip(round(v), size // 2, n - size // 2)) for v, n in zip(track[k], (W, H)))
        box = np.s_[iy - size // 2:iy + size // 2, ix - size // 2:ix + size // 2]
        raw, clean = kept["raw"][box].copy(), st.sci[k][box].copy()
        psf = float(np.median(st.sigma_psf))
        del st
    m, s = np.nanmedian(raw), 1.4826 * np.nanmedian(np.abs(raw - np.nanmedian(raw)))
    grey(raw, m - 2 * s, m + 12 * s).save(out / "before.png", optimize=True)
    c = 1.4826 * np.nanmedian(np.abs(clean - np.nanmedian(clean)))
    grey(clean, -2 * c, 6 * c).save(out / "after.png", optimize=True)
    Image.fromarray(sheet, "L").save(out / "strips.png", optimize=True)
    meta.update(name=str(row["known"]).strip("() "), night=str(info["night"]), speed=round(float(row["rate_arcsec_h"]), 1),
                mag=round(float(row["mag"]), 1), psf=round(psf, 3), exptime=float(np.median([e.get("exptime") or np.nan for e in ex])),
                one=typical(sheet, meta, psf), scale=round(min(22.0, 215 / max(float(row["lh"]), 1)), 1),
                mark=[round(float(track[k][0] - ix + size // 2), 1), round(float(track[k][1] - iy + size // 2), 1)], box=size,
                program=sorted({str(e.get("proposal")) for e in ex}))
    (out / "demo.json").write_text(json.dumps(meta))
    print(f"lh {float(row['lh']):.1f}; added up: " + ", ".join(f"{g:.2f}x {added(sheet, meta, psf, g):.1f}" for g in
          (1 - meta["max"], 1 - meta["max"] / 2, 1, 1 + meta["max"] / 2, 1 + meta["max"])), (out / "strips.png").stat().st_size, "bytes")


def panel(run, cid, name, out):
    """The average and the four quarters of a stored sheet, side by side, each in its own noise."""
    from hunt import reviewpic as R
    from hunt.cli import RUNS
    p = R.read_sheet(RUNS / run / "cands" / f"{cid:04d}.png")
    ep = p[2:]
    ep = ep[np.isfinite(ep).any((1, 2))]
    ims = [p[0]] + [R.combine(q) for q in np.array_split(ep, 4)]
    out_im = Image.new("RGB", (len(ims) * 27 - 2, 25), "white")
    for i, a in enumerate(ims):
        n = R._noise(a)
        b = np.nanmedian(a)
        out_im.paste(grey((a - b) / n, -2, 8).transpose(Image.FLIP_TOP_BOTTOM), (i * 27, 0))
    out_im.save(out / f"{name}.png", optimize=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("demo", "sheet"))
    p.add_argument("run")
    p.add_argument("id", type=int)
    p.add_argument("name", nargs="?")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "hunt" / "site_check")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    demo(a.run, a.id, a.out) if a.what == "demo" else panel(a.run, a.id, a.name, a.out)
