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
also hides stars and the Moon also brightens the sky. Fewer stars in a brighter sky is one sign, not two: moonrise and
twilight do exactly that.

Which cloudy exposures go: the noisiest first, as long as together they hold at most MAX_LOSS of the night's signal.
A search weighs an exposure by 1/(noise x seeing)^2, so thick cloud costs almost no depth to leave out, thin cloud does.
On a night with only a few cloudy exposures (< MIN_CLOUDY) nothing is left out: `--drop-noisy` already takes the worst
fifth, and in the tests leaving out one or two more only lost a few faint objects.

Version 2 (2026-12-21, after a survey of 34 cached fields, before any A/B test): the sky pattern comes from the
clear exposures (on mostly cloudy nights the median pattern was the cloudy one, and the clear exposures looked
patchy); the signal limit; stars + sky no longer count as two signs (it flagged twilight on 2025-10-11/13).
Version 3 (2026-12-22, after 16 A/B pairs with version 2): seeing counts in the signal (on 2019-07-07 the least noisy
exposures had the worst seeing, so the signal left out was 5-17%, not 5%, and 42 of 855 fakes were lost for 8 gained);
MIN_CLOUDY (the 7 pairs on other nights: 24 fakes lost, 11 gained, no false alarms to win).
"""
import numpy as np

VERSION = 3              # goes into run.json `cleaning`: raise it when a rule or limit below changes
BLOCK = 64               # px
DIM, DIM_WEAK = 0.30, 0.15   # mag lost (airmass alone costs < ~0.2 within a night)
STARS_STRONG, STARS_WEAK = 0.40, 0.70
SKY = 1.5
PATCHY = 2.0             # x the night's median, and
PATCHY_MIN = 3.0         # x the pure-noise level
MIN_CLOUDY = 1 / 3       # share of the night that must look cloudy before anything is left out
MAX_LOSS = 0.05          # of the night's signal: ~0.03 mag of depth
MAX_DROP = 0.6           # never leave out more than this share, and
MIN_KEEP = 20            # keep this many (a search needs enough points along a track)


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


def measure(img, sky, n_stars, fwhm):
    """Measurements of one sky-subtracted exposure, in the image's own flux units (fwhm in px)."""
    s = img[::8, ::8]
    return dict(sky=float(sky), stars=int(n_stars), fwhm=float(fwhm), blocks=block_medians(img),
                noise=float(1.4826 * np.nanmedian(np.abs(s - np.nanmedian(s)))))


def scaled(q, f):
    """The same measurements after multiplying the image by f."""
    return dict(q, sky=q["sky"] * f, blocks=q["blocks"] * f, noise=q["noise"] * f)


def _mad(x):
    return 1.4826 * np.nanmedian(np.abs(x - np.nanmedian(x)))


def _patchiness(quality, clear, b=BLOCK):
    maps = np.stack([q["blocks"] for q in quality])
    seen = np.isfinite(maps).sum(0) >= max(3, len(maps) // 2)     # blocks most exposures cover
    if seen.sum() < 10:
        return np.full(len(quality), np.nan)
    v = maps[:, seen]
    with np.errstate(all="ignore"):
        d = v - np.nanmedian(v[clear], axis=0)                    # the field's own pattern (galaxies, flat errors)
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
    noise = np.array([q["noise"] for q in quality], float)
    clear = np.argsort(np.where(np.isfinite(noise), noise, np.inf), kind="stable")[:max(5, n // 4)]   # the quietest
    patchy = _patchiness(quality, clear)
    pmed = np.nanmedian(patchy) if np.isfinite(patchy).any() else np.nan
    with np.errstate(invalid="ignore"):
        strong = np.column_stack([dim > DIM, stars < STARS_STRONG])
        weak = np.column_stack([dim > DIM_WEAK, stars < STARS_WEAK, sky > SKY,
                                patchy > max(PATCHY * pmed, PATCHY_MIN)])
    cloudy = strong.any(1) | ((weak.sum(1) >= 2) & (weak[:, 0] | weak[:, 3]))
    words = ("light lost", "stars missing", "bright sky", "patchy sky")
    why = [", ".join(w for w, on in zip(words, row) if on) for row in weak]
    return dict(dim=dim, stars=stars, sky=sky, patchy=patchy, noise=noise, cloudy=cloudy, why=why,
                signal=np.nan_to_num(1.0 / (noise * np.array([q["fwhm"] for q in quality], float)) ** 2))


def leave_out(a, already=None):
    """Which exposures to leave out: the cloudy ones, noisiest first, within MAX_LOSS, MAX_DROP and MIN_KEEP;
    none on a night with few cloudy ones (MIN_CLOUDY).
    already: exposures another rule leaves out anyway (they count towards MAX_DROP and MIN_KEEP)."""
    n = len(a["cloudy"])
    drop = np.zeros(n, bool) if already is None else np.asarray(already, bool).copy()
    room = min(int(MAX_DROP * n), n - MIN_KEEP) - int(drop.sum())
    if np.mean(a["cloudy"]) < MIN_CLOUDY:
        return drop
    signal = np.asarray(a["signal"], float)
    budget = MAX_LOSS * signal[~drop].sum()
    for k in np.argsort(signal, kind="stable"):
        if not a["cloudy"][k] or drop[k]:
            continue
        budget -= signal[k]
        if room <= 0 or budget < 0:
            break
        drop[k] = True
        room -= 1
    return drop
