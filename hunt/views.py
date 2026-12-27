"""'What the search saw': pictures of the inside of a search, for people (private dashboard only).

Off by default. Made at the end of a search with `--views`, or afterwards for a finished DECam run with
`python -m hunt views <run>` (cached images only, never downloads). Everything goes to runs/<run>/views/,
which the public site export never reads (pictures here show positions of unconfirmed objects).

  differences.png      three difference images (stars removed) + all images added without moving
  signal_map.png       for every starting spot: the strongest score any trial speed/direction gave there
  cand_NNNN.png        one candidate: stacked along its own motion | along a wrong direction | not moving
  cand_NNNN_frames.gif the candidate's patch of sky, frame by frame (ring = where the search says it is)
  cand_NNNN_stack.gif  the moving-frame stack growing as frames are added: the dot rises out of the noise
  index.json           list of the pictures with plain-language captions (the dashboard shows these)
"""
import json
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MAX_CANDS = 24              # candidates that get pictures (leads first, then known objects)
STAMP_R = 15                # half-size of the stack panels (native px)
MAP_BUDGET = 1.5e11         # signal map: velocities x epochs x map pixels (GPU element operations)
FRAME_CAP = 5.0             # signal map: a block of one frame counts at most this many times that frame's noise
LEAD_STATUSES = ("PASS", "UNCHECKED")
KNOWN_STATUSES = ("KNOWN", "REPORTED")


# ------------------------------------------------------------------ helpers
def _robust_sigma(a):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if a.size < 10:
        return 1.0
    s = 1.4826 * np.median(np.abs(a - np.median(a)))
    return float(s) if s > 0 else float(np.std(a)) or 1.0


def bin_mean(img, b):
    """b x b block mean ignoring NaN (blocks without data stay NaN)."""
    H, W = img.shape
    H2, W2 = H // b * b, W // b * b
    x = img[:H2, :W2].reshape(H2 // b, b, W2 // b, b)
    with np.errstate(all="ignore"):
        return np.nanmean(x, axis=(1, 3))


def cut(img, cx, cy, r):
    """(2r+1)^2 cut-out centred on integer (cx, cy); outside the image -> NaN."""
    H, W = img.shape
    out = np.full((2 * r + 1, 2 * r + 1), np.nan, np.float32)
    x0, x1, y0, y1 = max(cx - r, 0), min(cx + r + 1, W), max(cy - r, 0), min(cy + r + 1, H)
    if x0 < x1 and y0 < y1:
        out[y0 - (cy - r):y1 - (cy - r), x0 - (cx - r):x1 - (cx - r)] = img[y0:y1, x0:x1]
    return out


def moving_stack(sci, track, r=STAMP_R, upto=None):
    """Mean of the cut-outs along `track` (T,2): what the search adds up for one trial motion."""
    T = len(track) if upto is None else upto
    st = np.stack([cut(sci[t], int(round(track[t, 0])), int(round(track[t, 1])), r) for t in range(T)])
    with np.errstate(all="ignore"):
        mean = np.nanmean(st, 0)
    mean[np.isfinite(st).sum(0) < max(1, T // 2)] = np.nan     # mostly masked there (star): don't show a noisy few
    return mean, st


def wrong_track(track):
    """Same speed, direction turned by 90 degrees about the middle position: a motion the object does NOT have."""
    mid = track[len(track) // 2]
    d = track - mid
    return mid + np.column_stack([-d[:, 1], d[:, 0]])


def still_track(track):
    return np.repeat(track[len(track) // 2][None], len(track), 0)


def centre_snr(mean_img, r=STAMP_R):
    """Rough S/N of the centre (3x3 sum) against the scatter of the rest of the panel."""
    core = mean_img[r - 1:r + 2, r - 1:r + 2]
    ring = mean_img.copy()
    ring[r - 4:r + 5, r - 4:r + 5] = np.nan
    s = _robust_sigma(ring)
    return float(np.nansum(core) / (3 * s)) if np.isfinite(core).any() else float("nan")


# ------------------------------------------------------------------ signal map (GPU)
def map_plan(T, H, W, baseline, vmin, vmax, budget=MAP_BUDGET):
    """Choose the map binning b and velocity step (native px/day) so velocities x epochs x pixels fits the
    budget; prefer the finest binning where the trail error stays <= 0.5 binned px over the night."""
    for b in (2, 4, 8):
        step = b / max(baseline, 1e-3)              # half a step x baseline = 0.5 binned px
        n = np.pi * (vmax ** 2 - vmin ** 2) / step ** 2 + 1
        if n * T * (H // b) * (W // b) <= budget:
            return b, step
    b = 8
    n_max = budget / (T * (H // b) * (W // b))
    step = float(np.sqrt(np.pi * (vmax ** 2 - vmin ** 2) / max(n_max, 1.0)))
    return b, max(step, b / max(baseline, 1e-3))


def binned_psi_phi(st, b, device):
    """Matched-filter images (psi = sci/var * PSF, phi = PSF^2/var), summed over b x b blocks."""
    import torch
    import torch.nn.functional as F
    T, H, W = st.sci.shape
    H2, W2 = H // b * b, W // b * b
    psi = torch.empty((T, H2 // b, W2 // b), dtype=torch.float32, device=device)
    phi = torch.empty_like(psi)
    for t in range(T):
        ok = np.isfinite(st.sci[t]) & np.isfinite(st.var[t]) & (st.var[t] > 0)
        s = torch.from_numpy(np.where(ok, st.sci[t] / np.where(ok, st.var[t], 1), 0).astype(np.float32)).to(device)
        iv = torch.from_numpy(np.where(ok, 1 / np.where(ok, st.var[t], 1), 0).astype(np.float32)).to(device)
        k = torch.from_numpy(np.asarray(st.psf[t], np.float32)[::-1, ::-1].copy()).to(device)
        p = k.shape[0] // 2
        a = F.conv2d(s[None, None], k[None, None], padding=p)[0, 0][:H2, :W2]
        c = F.conv2d(iv[None, None], (k * k)[None, None], padding=p)[0, 0][:H2, :W2]
        okt = torch.from_numpy(ok).to(device)[:H2, :W2]
        a, c = a * okt, c * okt
        psi[t] = a.reshape(H2 // b, b, W2 // b, b).sum((1, 3))
        phi[t] = c.reshape(H2 // b, b, W2 // b, b).sum((1, 3))
        # one frame may not dominate (the real search clips such epochs): cap each block at FRAME_CAP times this
        # frame's own scatter. Star leftovers at mask edges otherwise light up everything within reach of them.
        sq = phi[t].clamp(min=1e-20).sqrt()
        z = torch.where(phi[t] > 0, psi[t] / sq, torch.zeros_like(sq))
        zs = _robust_sigma(z[phi[t] > 0].cpu().numpy()[::7])
        psi[t] = torch.clamp(z, -FRAME_CAP * zs, FRAME_CAP * zs) * sq
    return psi, phi


def signal_map(st, vel, shifts=None, b=4, device="cuda", batch=128):
    """Best score over the trial velocities `vel` (V,2 native px/day) for each starting spot, on a b x b grid.
    Score = sum(psi) / sqrt(sum(phi)) along the straight track (geo track = start + v t - shift(t)); the map is
    then expressed as how far each spot stands out from the map's typical value, in units of its scatter."""
    import torch
    T = len(st.times)
    psi, phi = binned_psi_phi(st, b, device)
    _, Hb, Wb = psi.shape
    zt = np.asarray(st.zt, float)
    sh = np.zeros((T, 2)) if shifts is None else np.asarray(shifts, float)
    dx = np.rint((vel[:, 0:1] * zt[None] - sh[None, :, 0]) / b).astype(np.int64)     # (V,T) binned px
    dy = np.rint((vel[:, 1:2] * zt[None] - sh[None, :, 1]) / b).astype(np.int64)
    m = int(max(np.abs(dx).max(initial=0), np.abs(dy).max(initial=0))) + 1
    Hp, Wp = Hb + 2 * m, Wb + 2 * m
    P = torch.zeros((T, Hp, Wp), dtype=torch.float32, device=device)
    Q = torch.zeros_like(P)
    P[:, m:m + Hb, m:m + Wb] = psi
    Q[:, m:m + Hb, m:m + Wb] = phi
    del psi, phi
    P, Q = P.reshape(T, -1), Q.reshape(T, -1)
    ys, xs = torch.meshgrid(torch.arange(Hb, device=device), torch.arange(Wb, device=device), indexing="ij")
    base = ((ys + m) * Wp + (xs + m)).reshape(-1)
    off = torch.from_numpy(dy * Wp + dx).to(device)                                     # (V,T)
    best = torch.full((Hb * Wb,), -np.inf, device=device)
    for i in range(0, len(vel), batch):
        o = off[i:i + batch]
        sp = torch.zeros((len(o), Hb * Wb), device=device)
        sf = torch.zeros_like(sp)
        for t in range(T):
            idx = base[None] + o[:, t:t + 1]
            sp += P[t][idx]
            sf += Q[t][idx]
        lh = torch.where(sf > 0, sp / sf.clamp(min=1e-20).sqrt(), torch.zeros_like(sp))
        best = torch.maximum(best, lh.max(0).values)
    out = best.reshape(Hb, Wb).cpu().numpy()
    has = np.isfinite(out) & (out != 0)
    med = float(np.median(out[has])) if has.any() else 0.0
    out = (out - med) / _robust_sigma(out[has])      # how much a spot stands out from the rest of the map
    del P, Q, off, base
    torch.cuda.empty_cache() if device == "cuda" else None
    return out


# ------------------------------------------------------------------ pictures
def plot_differences(path, st, b=4):
    T = len(st.times)
    idx = sorted({0, T // 2, T - 1})
    with np.errstate(all="ignore"):
        allsum = np.nanmean(st.sci, 0)
    imgs = [bin_mean(st.sci[t], b) for t in idx] + [bin_mean(allsum, b)]
    titles = [f"frame {t + 1}/{T}" for t in idx] + [f"all {T} frames added, not moving"]
    fig, axs = plt.subplots(1, len(imgs), figsize=(3.2 * len(imgs), 5.6))
    cmap = plt.get_cmap("gray").copy()
    cmap.set_bad("#2b5ea8")
    for ax, im, ti in zip(axs, imgs, titles):
        s = _robust_sigma(im)
        ax.imshow(im, origin="lower", cmap=cmap, vmin=-3 * s, vmax=5 * s, interpolation="nearest")
        ax.set_title(ti, fontsize=9)
        ax.axis("off")
    fig.suptitle("Difference images: each frame minus the night's average sky. Stars and galaxies cancel out; "
                 "what is left is noise,\nleftovers of bright stars (blue = masked: bright stars, bad columns) and anything that changed, "
                 "such as a moving object. Shown 4x4 binned.", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_signal_map(path, smap, b, marks, n_vel):
    fig, ax = plt.subplots(figsize=(6.5, 9))
    hi = max(8.0, min(float(np.nanpercentile(smap, 99.95)), 40.0))
    im = ax.imshow(np.clip(smap, 0, None), origin="lower", cmap="magma", vmin=0, vmax=hi, interpolation="nearest")
    for x, y, lab, col in marks:
        ax.add_patch(plt.Circle((x / b, y / b), 6, fill=False, color=col, lw=1))
        ax.text(x / b + 7, y / b + 7, lab, color=col, fontsize=7)
    ax.axis("off")
    fig.colorbar(im, ax=ax, shrink=0.6, label="how much this spot stands out (x the map's scatter)")
    ax.set_title(f"Signal map: for every starting spot, the best of {n_vel:,} trial paths.\n"
                 f"Bright = adding up along some path gave more than noise.\n"
                 f"Most hotspots are noise or star leftovers; later checks remove them.\n"
                 f"Green = passed every check, cyan = known object. {b}x{b} binned, approximate.", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_candidate_stacks(path, st, track, title):
    panels = []
    for lab, tr in (("along its own motion", track), ("same speed, wrong direction", wrong_track(track)),
                    ("not moving", still_track(track))):
        mean, _ = moving_stack(st.sci, tr)
        panels.append((lab, mean, centre_snr(mean)))
    s = _robust_sigma(np.concatenate([p[1].ravel() for p in panels]))
    fig, axs = plt.subplots(1, 3, figsize=(8.4, 3.4))
    cmap = plt.get_cmap("gray").copy()
    cmap.set_bad("#2b5ea8")
    for ax, (lab, mean, snr) in zip(axs, panels):
        ax.imshow(mean, origin="lower", cmap=cmap, vmin=-3 * s, vmax=6 * s, interpolation="nearest")
        ax.set_title(f"{lab}\nS/N in the centre ~{snr:.1f}", fontsize=8)
        ax.axis("off")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def _frame_image(img, sigma, lo, hi, scale):
    from PIL import Image
    from scipy.ndimage import gaussian_filter
    a = np.nan_to_num(img, nan=0.0)
    if sigma > 0:
        a = gaussian_filter(a, sigma)
    a = np.clip((a - lo) / (hi - lo), 0, 1)
    g = Image.fromarray((a[::-1] * 255).astype(np.uint8), "L").convert("RGB")    # origin lower, like the PNGs
    if scale != 1:
        g = g.resize((g.width * scale, g.height * scale), Image.NEAREST)
    return g


def gif_frames(path, st, track, max_side=220):
    """Fixed patch of sky around the whole track; each frame smoothed by its PSF so faint things show a little."""
    from PIL import ImageDraw
    T = len(st.times)
    pad = 20
    x0, x1 = int(np.floor(track[:, 0].min())) - pad, int(np.ceil(track[:, 0].max())) + pad
    y0, y1 = int(np.floor(track[:, 1].min())) - pad, int(np.ceil(track[:, 1].max())) + pad
    b = max(1, int(np.ceil(max(x1 - x0, y1 - y0) / max_side)))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    r = max(x1 - x0, y1 - y0) // 2
    crops = [cut(st.sci[t], cx, cy, r) for t in range(T)]
    if b > 1:
        crops = [bin_mean(c, b) for c in crops]
    sig = float(np.median(st.sigma_psf)) / b
    from scipy.ndimage import gaussian_filter
    s = _robust_sigma(np.concatenate([gaussian_filter(np.nan_to_num(c), sig).ravel() for c in crops[:: max(1, T // 8)]]))
    n = crops[0].shape[0]
    scale = max(1, 240 // n)
    frames = []
    from astropy.time import Time
    for t, c in enumerate(crops):
        im = _frame_image(c, sig, -2.5 * s, 5 * s, scale)
        d = ImageDraw.Draw(im)
        px = (track[t, 0] - (cx - r)) / b * scale
        py = (n - 1 - (track[t, 1] - (cy - r)) / b) * scale
        rr = max(7, 4 * sig * scale)
        d.ellipse([px - rr, py - rr, px + rr, py + rr], outline=(60, 220, 90))
        d.text((3, 3), f"frame {t + 1}/{T}  {Time(st.times[t], format='mjd').datetime:%H:%M} UT", fill=(255, 230, 90))
        frames.append(im)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=140, loop=0, optimize=True)


def gif_stack(path, st, track, r=STAMP_R):
    """The moving-frame stack after 1, 2, ..., T frames, on one fixed grey scale (that of the full stack)."""
    from PIL import ImageDraw
    T = len(st.times)
    _, stamps = moving_stack(st.sci, track, r)
    with np.errstate(all="ignore"):
        cum = np.nancumsum(np.nan_to_num(stamps), 0) / np.maximum(np.cumsum(np.isfinite(stamps), 0), 1)
    s = _robust_sigma(cum[-1])
    scale = 8
    frames = []
    for t in range(T):
        im = _frame_image(cum[t], 0, -3 * s, 6 * s, scale)
        ImageDraw.Draw(im).text((3, 3), f"{t + 1}/{T} frames added", fill=(255, 230, 90))
        frames.append(im)
    frames += [frames[-1]] * 8          # pause on the full stack
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=160, loop=0, optimize=True)


# ------------------------------------------------------------------ driver
def pick_candidates(rows, n=MAX_CANDS):
    leads = sorted([r for r in rows if r["status"] in LEAD_STATUSES], key=lambda r: -float(r["lh"]))
    known, seen = [], set()
    for r in sorted([r for r in rows if r["status"] in KNOWN_STATUSES], key=lambda r: -float(r["lh"])):
        name = str(r.get("known", "")) or id(r)          # bright known objects leave partial duplicate tracks
        if name not in seen:
            seen.add(name)
            known.append(r)
    k = min(len(known), max(0, n - len(leads)), n) if len(leads) < n - 6 else min(len(known), 6)
    return leads[:n - k] + known[:k]        # a few known objects too: they show what a real one looks like


def map_velocities(st, info):
    """Trial velocities (native px/day) and parallax shifts for the map, like the real search used."""
    from . import search as S
    s = info.get("settings", {})
    baseline = float(st.zt[-1])
    T, H, W = st.sci.shape
    if info.get("mode") == "tno":
        dists, hw, slope_vec, _ = S.distance_grid(st, s["dmin"], s["dmax"], s["tol"])
        d = float(dists[len(dists) // 2])
        r_orb = s["vfac"] * S.EARTH_RATE * d ** -1.5 / st.pixscale
        b, step = map_plan(T, H, W, baseline, 0.0, r_orb + float(np.hypot(*(slope_vec * hw))))
        return S.velocity_stadium(r_orb, slope_vec * hw, step), S.parallax_shifts(st, d), b
    vmin, vmax = float(s["vmin_mba"]), float(s["vmax_mba"])
    b, step = map_plan(T, H, W, baseline, vmin, vmax)
    return S.velocity_annulus_sector(vmin, vmax, step), None, b


def make(st, run_dir, log=print, device="cuda", max_cands=MAX_CANDS):
    """All pictures for a finished run, from its stack (in memory) and its written outputs."""
    from astropy.table import Table
    warnings.filterwarnings("ignore", message="Mean of empty slice")
    run_dir = Path(run_dir)
    out = run_dir / "views"
    out.mkdir(exist_ok=True)
    t0 = time.time()
    info = json.loads((run_dir / "run.json").read_text())
    rows = list(Table.read(run_dir / "candidates.ecsv")) if (run_dir / "candidates.ecsv").exists() else []
    items = []

    plot_differences(out / "differences.png", st)
    items.append(dict(file="differences.png", title="Difference images",
                      caption="Each frame with the unchanging sky (stars, galaxies) taken away. A moving object "
                              "too faint to see here can still be found by adding frames along its path."))

    vel, shifts, b = map_velocities(st, info)
    try:
        smap = signal_map(st, vel, shifts, b=b, device=device)
        marks = []
        for r in pick_candidates(rows, n=200):
            f = run_dir / "cands" / f"{int(r['id']):04d}_astrometry.csv"
            if f.exists():
                tr = Table.read(f)
                marks.append((float(tr["x"][0]), float(tr["y"][0]), f"#{int(r['id'])}",
                              "lime" if r["status"] in LEAD_STATUSES else "cyan"))
        plot_signal_map(out / "signal_map.png", smap, b, marks, len(vel))
        items.append(dict(file="signal_map.png", title="Signal map",
                          caption=f"The search tried {len(vel):,} speeds and directions from every spot. Bright = "
                                  "adding up along some path gave a strong signal. Circles mark where the "
                                  "candidates start."))
        log(f"views: signal map {smap.shape[1]}x{smap.shape[0]} ({b}x{b} binned), {len(vel):,} velocities, "
            f"max {np.nanmax(smap):.1f}x noise")
    except Exception as e:        # pictures are extras: never fail a run because of them
        log(f"views: signal map skipped ({e!r})")

    T = len(st.times)
    for r in pick_candidates(rows, n=max_cands):
        cid = int(r["id"])
        f = run_dir / "cands" / f"{cid:04d}_astrometry.csv"
        if not f.exists():
            continue
        tr = Table.read(f)
        if len(tr) != T:
            log(f"views: #{cid} skipped (its track has {len(tr)} positions, the stack {T} frames)")
            continue
        track = np.column_stack([np.asarray(tr["x"], float), np.asarray(tr["y"], float)])
        what = f"known object {r['known']}" if r["status"] in KNOWN_STATUSES else "lead (passed every check)"
        title = f"#{cid}  {what}  ·  score {float(r['lh']):.1f}  ·  {float(r['rate_arcsec_h']):.1f}\"/h"
        plot_candidate_stacks(out / f"cand_{cid:04d}.png", st, track, title)
        gif_frames(out / f"cand_{cid:04d}_frames.gif", st, track)
        gif_stack(out / f"cand_{cid:04d}_stack.gif", st, track)
        items.append(dict(file=f"cand_{cid:04d}.png", id=cid, status=str(r["status"]), title=title,
                          frames=f"cand_{cid:04d}_frames.gif", stack=f"cand_{cid:04d}_stack.gif",
                          caption="Left: frames added along the object's own motion (a dot). Middle: same speed, "
                                  "wrong direction (the dot is gone). Right: not moving (gone too). Blue = mostly "
                                  "masked there (a bright star)."))
    (out / "index.json").write_text(json.dumps(dict(made=round(time.time(), 1), epochs=T, items=items), indent=1))
    log(f"views: {len(items)} pictures in {out} ({time.time() - t0:.0f} s)")
    return items


def make_for_run(run, log=print):
    """`python -m hunt views <run>`: reload a finished DECam run's stack from the cache (never downloads)."""
    import argparse

    from .cli import _loader_opts
    from . import decam as D
    from .gpulock import gpu_lock
    run_dir = Path(run if str(run).startswith("/") else Path("/data/runs") / run)
    info = json.loads((run_dir / "run.json").read_text())
    s = info.get("settings", {})
    if info.get("survey") != "decam":
        raise SystemExit("views <run> works for DECam runs; for others use --views when searching")
    if s.get("inject") or s.get("scramble"):
        raise SystemExit("calibration run (injected or scrambled): pictures are only made for real searches")
    ex = json.loads((run_dir / "exposures.json").read_text())
    ccd = int(info["ccdnum"])
    if D.missing_files(ex, ccd):
        raise SystemExit(f"{D.missing_files(ex, ccd)} image files of this run are no longer cached; not downloading")
    paths = D.fetch(ex, ccd, log=log)          # everything cached: no archive request
    with gpu_lock(f"views {run_dir.name}", log=log):
        # the run's own image cleaning, so the pictures show the same exposures as the search
        st = D.load_sequence(ex, paths, ccd, log=log, max_epochs=s.get("max_epochs_decam", 40),
                             **_loader_opts(argparse.Namespace(**s)))
        return make(st, run_dir, log=log)
