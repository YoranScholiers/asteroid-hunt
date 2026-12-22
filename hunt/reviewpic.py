"""The Review page's picture of a lead (user, 2026-12-22: faint leads are hard to judge from ten grainy squares).

Built on request from the lead's stamp sheet (cands/<id>.png, vet.plot_candidate), so old leads have it too and nothing
is recomputed from the images: average and median of the whole night, large, and the night cut into four quarters. A
real object shows some light in the centre of most quarters; many false ones live in one. Display only.
"""
import io

import numpy as np

R = 12                       # vet.STAMP_R: half-size of a stamp
N = 2 * R + 1
CELL = N + 2                 # stamp + padding in vet.plot_candidate's mosaic
NCOL, PANEL_PX, HEAD_PX = 12, 90, 50
NO_DATA = (38, 52, 92)       # blanked pixels: dark blue, so they can't be taken for light


def read_sheet(png):
    """The stamps in a cands/<id>.png sheet: array (panels, N, N), NaN = masked or no data. Panel 0 = mean, 1 = median,
    then the exposures; every panel is in its own brightness scale, 8-bit. The text line at the top is not read."""
    from PIL import Image
    g = np.asarray(Image.open(png).convert("L"), dtype=float)
    nrow = int(round((g.shape[0] - HEAD_PX) / PANEL_PX))
    if nrow < 1 or abs(g.shape[1] - NCOL * PANEL_PX) > 2:
        raise ValueError(f"not a stamp sheet: {g.shape}")
    s = PANEL_PX / CELL
    yy = g.shape[0] - 1 - np.floor((np.arange(nrow * CELL) + 0.5) * s).astype(int)      # row 0 is at the bottom
    xx = np.floor((np.arange(NCOL * CELL) + 0.5) * s).astype(int)
    m = g[np.ix_(yy, xx)]
    p = np.stack([m[r * CELL:r * CELL + N, c * CELL:c * CELL + N] for r in range(nrow) for c in range(NCOL)])
    return np.stack([_unmask(q) for q in p])


def _unmask(q):
    """Grey 0-255 -> value; white is either 'no data' or a clipped bright pixel: small white spots inside bright
    surroundings are bright pixels, everything else white is no data."""
    from scipy.ndimage import binary_dilation, label
    v = q / 255 * 2.5 - 1
    white = q >= 255
    if not white.any():
        return v
    lab, n = label(white)
    out = np.where(white, np.nan, v)
    for k in range(1, n + 1):
        spot = lab == k
        ring = binary_dilation(spot) & ~white
        if spot.sum() <= 12 and ring.any() and v[ring].mean() > 0.35:
            out[spot] = 1.5
    return out


def _noise(im):
    ok = np.isfinite(im)
    if ok.sum() < 50:
        return np.nan
    x = im[ok]
    # a bright object fills the 8-bit scale and the noise can fall within one grey step: half a step at least,
    # else the panel would have no noise and be left empty (seen on 21 bright known asteroids)
    return max(1.4826 * np.median(np.abs(x - np.median(x))), 0.5 * 2.5 / 255)


def combine(p):
    """Average of exposures in units of its own noise; NaN where none of them has data."""
    sig = np.array([_noise(q) for q in p])
    good = np.isfinite(sig) & (sig > 0)
    if not good.any():
        return np.full((N, N), np.nan)
    z = p[good] / sig[good][:, None, None]
    n = np.isfinite(z).sum(0)
    return np.where(n > 0, np.nansum(z, 0) / np.sqrt(np.maximum(n, 1)), np.nan)


def panels(png):
    """[(title, image in noise units)]: average, median, four quarters of the night (exposures with any data)."""
    p = read_sheet(png)
    ep = p[2:]
    ep = ep[[bool(np.isfinite(q).any()) for q in ep]]
    out = [(t, q / _noise(q)) for t, q in (("average of the whole night", p[0]), ("median of the whole night", p[1]))]
    for k, q in enumerate(np.array_split(ep, 4)):
        c = q[:, R - 1:R + 2, R - 1:R + 2]
        used = int(np.isfinite(c).any(axis=(1, 2)).sum())      # exposures with data in the centre
        out.append((f"quarter {k + 1}: {used} of {len(q)} images", combine(q) if len(q) else np.full((N, N), np.nan)))
    return out


def _tile(z, size):
    from PIL import Image, ImageDraw
    g = np.clip((np.nan_to_num(z) + 2) / 10, 0, 1) * 255
    rgb = np.repeat(g[::-1, :, None], 3, 2)
    rgb[~np.isfinite(z)[::-1]] = NO_DATA
    im = Image.fromarray(rgb.astype(np.uint8)).resize((size, size), Image.NEAREST)
    d, m, t = ImageDraw.Draw(im), size // 2, max(4, size // 16)
    for a, b in (((m, 0), (m, t)), ((m, size - 1 - t), (m, size - 1)), ((0, m), (t, m)), ((size - 1 - t, m), (size - 1, m))):
        d.line([a, b], fill=(240, 170, 60), width=2)      # ticks point at the centre, where a real one must be
    return im


def picture(png):
    """PNG bytes: average and median large, the four quarters (2 x 2) to the right."""
    from PIL import Image, ImageDraw
    small, gap, head = 6 * N, 10, 16
    big = 2 * small + gap + head                            # two small ones with their titles are as high as a big one
    im = Image.new("RGB", (2 * big + 2 * small + 3 * gap, big + head), (16, 20, 28))
    d = ImageDraw.Draw(im)
    x = [0, big + gap, 2 * (big + gap), 2 * (big + gap) + small + gap]
    places = [(x[0], 0, big), (x[1], 0, big)] + [(x[2 + k % 2], (k // 2) * (small + gap + head), small) for k in range(4)]
    for (title, z), (px, py, size) in zip(panels(png), places):
        d.text((px + 2, py + 2), title, fill=(210, 215, 225))
        im.paste(_tile(z, size), (px, py + head))
    b = io.BytesIO()
    im.save(b, "PNG")
    return b.getvalue()
