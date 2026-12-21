"""Cloud check: which exposures of a night were taken through cloud (option `--cloud-check`, 2026-12-21, off by
default until enough A/B tests are in).

`--drop-noisy` always leaves out the same share of a night, cloudy or not. This check looks at each exposure and leaves
out only the ones that look cloudy: none on a clear night, more on a bad one. Four measurements per exposure, each
compared with the night's own clear exposures (so moonlight, filter and field don't matter):

  dim     magnitudes of starlight lost (from the zero point per second of exposure);
  stars   number of stars found, as a fraction of the clear level;
  sky     brightness of the sky background, relative to the night's median;
  patchy  uneven sky on 64-px scales after removing the field's own pattern and a plane (1 = pure noise).

One strong sign is enough (much light or most stars lost); weaker signs only count when two agree, because bad seeing
also hides stars and the Moon also brightens the sky.
"""
import numpy as np

VERSION = 1              # goes into run.json `cleaning`: raise it when a rule or limit below changes
BLOCK = 64               # px
DIM = 0.30               # mag lost: cloudy (airmass alone costs < ~0.2 within a night)
STARS_STRONG, STARS_WEAK = 0.40, 0.70
SKY = 1.5
PATCHY = 2.0             # x the night's median, and
PATCHY_MIN = 3.0         # x the pure-noise level
MAX_DROP = 0.4           # never leave out more than this share (the worst go first)
MIN_KEEP = 10            # exposures


def block_medians(img, b=BLOCK):
    """Median of each b x b block (every 2nd pixel; NaN where more than half is masked)."""
    H, W = img.shape
    a = img[:H // b * b, :W // b * b][::2, ::2]
    h = b // 2
    a = a.reshape(a.shape[0] // h, h, a.shape[1] // h, h).swapaxes(1, 2).reshape(a.shape[0] // h, a.shape[1] // h, -1)
    out = np.full(a.shape[:2], np.nan, np.float32)
    ok = np.isfinite(a).sum(-1) > h * h / 2
    out[ok] = np.nanmedian(a[ok], axis=-1)
    return out


def measure(img, sky, n_stars):
    """Measurements of one sky-subtracted exposure, in the image's own flux units."""
    s = img[::8, ::8]
    return dict(sky=float(sky), stars=int(n_stars), blocks=block_medians(img),
                noise=float(1.4826 * np.nanmedian(np.abs(s - np.nanmedian(s)))))


def scaled(q, f):
    """The same measurements after multiplying the image by f."""
    return dict(q, sky=q["sky"] * f, blocks=q["blocks"] * f, noise=q["noise"] * f)


def _mad(x):
    return 1.4826 * np.nanmedian(np.abs(x - np.nanmedian(x)))


def _patchiness(quality, b=BLOCK):
    maps = np.stack([q["blocks"] for q in quality])
    seen = np.isfinite(maps).sum(0) >= max(3, len(maps) // 2)     # blocks most exposures cover
    if seen.sum() < 10:
        return np.full(len(quality), np.nan)
    v = maps[:, seen]
    d = v - np.nanmedian(v, axis=0)                               # the field's own pattern (galaxies, flat errors)
    yy, xx = np.nonzero(seen)
    P = np.column_stack([xx, yy, np.ones(len(xx))]).astype(float)
    white = np.sqrt(np.pi / 2) / np.sqrt(b * b / 4)               # scatter of a block median / pixel noise
    out = []
    for dk, q in zip(d, quality):
        ok = np.isfinite(dk)
        if ok.sum() < 10 or not q["noise"] > 0:
            out.append(np.nan)
            continue
        r = dk[ok] - P[ok] @ np.linalg.lstsq(P[ok], dk[ok], rcond=None)[0]     # smooth gradients: Moon, airmass
        out.append(_mad(r) / (q["noise"] * white))
    return np.array(out)


def assess(quality, zp, exptime):
    """quality: [measure() on the common flux scale]; zp: zero points in counts per exposure.
    -> dict of arrays: dim, stars, sky, patchy (see the module text), cloudy (bool), score (how bad), why (text)."""
    n = len(quality)
    exptime = np.asarray(exptime, float)
    thr = np.asarray(zp, float) - 2.5 * np.log10(exptime)
    dim = np.nanpercentile(thr, 80) - thr
    stars = np.array([q["stars"] for q in quality], float)
    stars = stars / max(np.percentile(stars, 80), 1.0)
    rate = np.array([q["sky"] for q in quality], float) / exptime
    mid = np.nanmedian(rate)
    sky = rate / mid if mid > 0 else np.ones(n)                   # already sky-subtracted images: no information
    patchy = _patchiness(quality)
    pmed = np.nanmedian(patchy) if np.isfinite(patchy).any() else np.nan
    with np.errstate(invalid="ignore"):
        strong = np.column_stack([dim > DIM, stars < STARS_STRONG])
        weak = np.column_stack([stars < STARS_WEAK, sky > SKY, patchy > max(PATCHY * pmed, PATCHY_MIN)])
        score = np.nansum([np.clip(dim / DIM, 0, None), np.clip((1 - stars) / (1 - STARS_WEAK), 0, None),
                           np.clip((sky - 1) / (SKY - 1), 0, None),
                           np.clip(patchy / max(PATCHY * pmed, PATCHY_MIN), 0, None)], axis=0)
    cloudy = strong.any(1) | (weak.sum(1) >= 2)
    why = [", ".join(w for w, on in zip(("light lost", "stars missing", "stars missing", "bright sky", "patchy sky"),
                                        (*strong[k], weak[k][0] and not strong[k][1], *weak[k][1:])) if on)
           for k in range(n)]
    return dict(dim=dim, stars=stars, sky=sky, patchy=patchy, cloudy=cloudy, score=score, why=why)


def leave_out(a, already=None):
    """Which exposures to leave out: the cloudy ones, worst first, within MAX_DROP and MIN_KEEP.
    already: exposures another rule leaves out anyway; they count towards both limits."""
    n = len(a["cloudy"])
    drop = np.zeros(n, bool) if already is None else np.asarray(already, bool).copy()
    room = min(int(MAX_DROP * n), n - MIN_KEEP) - int(drop.sum())
    todo = [k for k in np.argsort(-a["score"], kind="stable") if a["cloudy"][k] and not drop[k]]
    drop[todo[:max(room, 0)]] = True
    return drop
