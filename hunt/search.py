"""Search: physical grids, coarse KBMOD GPU search on binned data, full-resolution refinement."""
import time

import numpy as np
import torch
from scipy.spatial import cKDTree

from .gpulock import DEVICE
from .stack import bin_stack, parallax_shifts, shift_stack

EARTH_RATE = 3548.2  # arcsec/day: mean motion at 1 AU; circular rate at d AU = EARTH_RATE * d**-1.5


# ------------------------------------------------------------------ grids
def distance_grid(stack, dmin, dmax, tol):
    """Distances (AU) such that leftover curvature between neighbours stays below tol/2 px.
    Parallax displacement scales ~ 1/d, so the grid is uniform in 1/d."""
    d_ref = 50.0
    s = parallax_shifts(stack, d_ref)
    zt = stack.zt
    A = np.vstack([zt, np.ones_like(zt)]).T
    coef, *_ = np.linalg.lstsq(A, s, rcond=None)
    resid = np.hypot(*(s - A @ coef).T).max() * d_ref     # px per unit (1/d)
    slope_vec = coef[0] * d_ref                            # px/day per unit (1/d), direction of parallax drift
    slope = np.hypot(*slope_vec)
    umin, umax = 1 / dmax, 1 / dmin
    half = (tol / 2) / max(resid, 1e-9)
    n = max(1, int(np.ceil((umax - umin) / (2 * half))))
    u = umin + (np.arange(n) + 0.5) * (umax - umin) / n
    hw = (umax - umin) / (2 * n)
    return 1 / u[::-1], hw, slope_vec, resid


def velocity_disc(vmax, step):
    """Velocities (vx, vy) on a square lattice inside a disc of radius vmax."""
    k = int(np.ceil(vmax / step))
    g = np.arange(-k, k + 1) * step
    vx, vy = np.meshgrid(g, g)
    m = np.hypot(vx, vy) <= vmax + 1e-9
    return np.stack([vx[m], vy[m]], axis=1)


def velocity_stadium(r, drift_vec, step):
    """Velocities within distance r of the segment [-drift_vec, +drift_vec]: own orbital motion (disc of
    radius r) plus the one-dimensional residual parallax drift from the distance-grid spacing."""
    L = float(np.hypot(*drift_vec))
    k = int(np.ceil((r + L) / step))
    g = np.arange(-k, k + 1) * step
    vx, vy = np.meshgrid(g, g)
    p = np.stack([vx.ravel(), vy.ravel()], 1)
    if L > 0:
        u = np.asarray(drift_vec) / L
        a = np.clip(p @ u, -L, L)
        dist = np.hypot(*(p - a[:, None] * u[None]).T)
    else:
        dist = np.hypot(*p.T)
    return p[dist <= r + 1e-9]


def velocity_annulus_sector(vmin, vmax, step):
    v = velocity_disc(vmax, step)
    return v[np.hypot(*v.T) >= vmin]


# ------------------------------------------------------------------ coarse
MAX_RAW_HARD = 2_000_000     # coarse results kept at most (memory: Python objects ~1 kB each while converting)
REFINE_GROW = 10             # n_refine may grow up to this factor when more distinct tracks pass
def coarse_search(sci, var, sigma_psf_b, zt, vel, min_obs, lh_min, max_results):
    from kbmod.core.psf import PSF
    from kbmod.search import StackSearch, Trajectory
    psfs = [PSF.make_gaussian_kernel(float(s)) for s in sigma_psf_b]
    search = StackSearch(list(sci), list(var), psfs, zt)
    search.set_min_obs(int(min_obs))
    search.set_min_lh(float(lh_min))
    search.set_results_per_pixel(2)
    search.enable_gpu_sigmag_filter([0.25, 0.75], 0.7413, float(lh_min))
    cands = [Trajectory(vx=float(a), vy=float(b)) for a, b in vel]
    # on the processor KBMOD skips its outlier (sigma-G) filter here; refine() applies the same test to every track
    search.search_all(cands, DEVICE == "cuda")
    # results are sorted by likelihood; fetch in pages so a busy field does not silently cut the weak end
    res, page = [], int(max_results)
    while len(res) < MAX_RAW_HARD:
        got = search.get_results(len(res), min(page, MAX_RAW_HARD - len(res)))
        res.extend(got)
        if len(got) < page:
            break
    out = np.array([(t.x, t.y, t.vx, t.vy, t.lh, t.flux, t.obs_count) for t in res], dtype=float)
    del search
    return out.reshape(-1, 7)


def suppress(cands, baseline, radius):
    """Greedy non-max suppression on (start, end) positions. cands: (N,>=5) x,y,vx,vy,lh,..."""
    if len(cands) == 0:
        return cands
    cands = cands[np.argsort(-cands[:, 4])]
    pts = np.column_stack([cands[:, 0], cands[:, 1],
                           cands[:, 0] + cands[:, 2] * baseline, cands[:, 1] + cands[:, 3] * baseline])
    tree = cKDTree(pts)
    alive = np.ones(len(cands), bool)
    keep = []
    for i in range(len(cands)):
        if not alive[i]:
            continue
        keep.append(i)
        alive[tree.query_ball_point(pts[i], radius)] = False
    return cands[keep]


def nms_tracks(tracks, score, radius, frac, device=None, chunk=1024, max_keep=None):
    """Greedy suppression: a track is a duplicate of a stronger kept track if they are within `radius`
    px in at least `frac` of the epochs where both are defined. tracks: (N,T,2) numpy. Returns kept indices."""
    if len(tracks) == 0:
        return np.zeros(0, int)
    device = device or DEVICE
    order = np.argsort(-np.asarray(score))
    tr = torch.tensor(np.asarray(tracks)[order], dtype=torch.float32, device=device)
    T = tr.shape[1]
    need = max(1, int(np.ceil(frac * T)))
    kept = torch.zeros((0, T, 2), device=device)
    keep_idx = []
    for i in range(0, len(tr), chunk):
        c = tr[i:i + chunk]
        alive = torch.ones(len(c), dtype=torch.bool, device=device)
        if len(kept):
            for j in range(0, len(kept), 512):
                k = kept[j:j + 512]
                close = ((c[:, None] - k[None]).norm(dim=-1) < radius).sum(-1) >= need   # (n, K)
                alive &= ~close.any(1)
        # within-chunk greedy
        idx = torch.nonzero(alive).flatten()
        if len(idx):
            cc = c[idx]
            close = ((cc[:, None] - cc[None]).norm(dim=-1) < radius).sum(-1) >= need
            close = torch.triu(close, diagonal=1)
            ok = torch.ones(len(idx), dtype=torch.bool, device=device)
            cl = close.cpu().numpy()
            okn = ok.cpu().numpy()
            for a in range(len(idx)):
                if okn[a]:
                    okn[cl[a]] = False
                    okn[a] = True
            sel = idx[torch.from_numpy(okn).to(device)]
            kept = torch.cat([kept, c[sel]])
            keep_idx.extend((i + sel.cpu().numpy()).tolist())
        if max_keep and len(keep_idx) >= max_keep:
            break
    return order[np.array(keep_idx[:max_keep] if max_keep else keep_idx, dtype=int)]


# ------------------------------------------------------------------ refine (native, GPU)
class PsiPhi:
    """psi = (sci/var) * PSF, phi = (1/var) * PSF^2 on the native geocentric grid, kept on the GPU.
    Made at the first use, after the coarse search: they need 67 MB per DECam image, and with ~100 images the two don't fit
    on a 10 GB card together. When they would fill more than half of the card they are kept in 16 instead of 32 bits
    (rounding 0.05%, far below the noise), each image scaled to its own typical size."""
    HALF_ABOVE = 0.5

    def __init__(self, stack, device=DEVICE, half=None):
        self.device, self._stack, self.psi = device, stack, None
        if half is None:
            half = str(device).startswith("cuda") and \
                stack.sci.size * 8 > self.HALF_ABOVE * torch.cuda.get_device_properties(device).total_memory
        self.dtype, self.seconds = torch.float16 if half else torch.float32, 0.0
        self.T, self.H, self.W = stack.sci.shape
        self.zt = torch.tensor(stack.zt, dtype=torch.float32, device=device)

    def _make(self):
        t0 = time.time()
        stack, device, (T, H, W) = self._stack, self.device, (self.T, self.H, self.W)
        self.psi = torch.empty((T, H, W), dtype=self.dtype, device=device)
        self.phi = torch.empty((T, H, W), dtype=self.dtype, device=device)
        self.scale = torch.ones(T, 2, device=device)
        for t in range(T):
            s = torch.from_numpy(np.nan_to_num(stack.sci[t] / stack.var[t])).to(device)
            iv = torch.from_numpy(np.nan_to_num(1.0 / stack.var[t])).to(device)
            k = torch.from_numpy(stack.psf[t][::-1, ::-1].copy()).float().to(device)
            p = k.shape[0] // 2
            psi = torch.nn.functional.conv2d(s[None, None], k[None, None], padding=p)[0, 0]
            phi = torch.nn.functional.conv2d(iv[None, None], (k * k)[None, None], padding=p)[0, 0]
            if self.dtype == torch.float16:             # psi / sqrt(phi) is the signal to noise: ~1 after this, room up to 65504
                m = phi[phi > 0].median() if (phi > 0).any() else torch.ones((), device=device)
                self.scale[t, 0], self.scale[t, 1] = m.sqrt(), m
                psi, phi = (psi / m.sqrt()).clamp(-65000, 65000), (phi / m).clamp(max=65000)
            self.psi[t], self.phi[t] = psi, phi
            # no data -> phi 0 so it is ignored
            nodata = torch.from_numpy(~np.isfinite(stack.sci[t])).to(device)
            self.phi[t][nodata] = 0
            self.psi[t][nodata] = 0
        self._stack, self.seconds = None, time.time() - t0

    def curves(self, gx, gy):
        """gx, gy: (..., T) float pixel positions -> psi, phi (..., T); out-of-bounds -> 0."""
        if self.psi is None:
            self._make()
        ix = torch.round(gx).long()
        iy = torch.round(gy).long()
        ok = (ix >= 0) & (ix < self.W) & (iy >= 0) & (iy < self.H)
        ix = ix.clamp(0, self.W - 1)
        iy = iy.clamp(0, self.H - 1)
        tt = torch.arange(self.T, device=self.device).expand_as(ix)
        psi = self.psi[tt, iy, ix] * ok
        phi = self.phi[tt, iy, ix] * ok
        if self.dtype == torch.float16:
            psi, phi = psi.float() * self.scale[:, 0], phi.float() * self.scale[:, 1]
        return psi, phi


def sigma_g_lh(psi, phi, nsig=2.0):
    """KBMOD-style sigma-G clipping of per-epoch flux estimates, then likelihood/flux/n_obs."""
    valid = phi > 0
    f = torch.where(valid, psi / phi.clamp(min=1e-12), torch.nan)
    q25 = torch.nanquantile(f, 0.25, dim=-1, keepdim=True)
    q50 = torch.nanquantile(f, 0.50, dim=-1, keepdim=True)
    q75 = torch.nanquantile(f, 0.75, dim=-1, keepdim=True)
    sg = 0.7413 * (q75 - q25)
    keep = valid & ((f - q50).abs() <= nsig * sg + 1e-12)
    sp = (psi * keep).sum(-1)
    sf = (phi * keep).sum(-1)
    lh = sp / sf.clamp(min=1e-12).sqrt()
    return lh, sp / sf.clamp(min=1e-12), keep.sum(-1), keep


NCOL = 11


def refine(pp, cands, shifts, step_v, dpos=2, nv=5, chunk=256):
    """Local search at native resolution around coarse candidates.
    cands: (N,4) native corrected-frame x0,y0,vx,vy. shifts: (T,2) native parallax shifts s(t).
    Returns (N, NCOL): x0, y0, vx, vy, lh, flux, n_obs, lh_half1, lh_half2, exp_half1, exp_half2
    (corrected frame; geo track = c0 + v t - s)."""
    dev = pp.device
    s = torch.tensor(shifts, dtype=torch.float32, device=dev)
    d = torch.arange(-dpos, dpos + 1, dtype=torch.float32, device=dev)
    dv = torch.linspace(-step_v, step_v, nv, device=dev)
    DX, DY, DVX, DVY = torch.meshgrid(d, d, dv, dv, indexing="ij")
    offs = torch.stack([DX.flatten(), DY.flatten(), DVX.flatten(), DVY.flatten()], 1)  # (M,4)
    out = []
    for i in range(0, len(cands), chunk):
        c = torch.tensor(cands[i:i + chunk], dtype=torch.float32, device=dev)
        trial = c[:, None, :] + offs[None]  # (n, M, 4)
        gx = trial[..., 0:1] + trial[..., 2:3] * pp.zt - s[:, 0]
        gy = trial[..., 1:2] + trial[..., 3:4] * pp.zt - s[:, 1]
        psi, phi = pp.curves(gx, gy)
        lh = psi.sum(-1) / phi.sum(-1).clamp(min=1e-12).sqrt()
        b = lh.argmax(1)
        ar = torch.arange(len(c), device=dev)
        bpsi, bphi = psi[ar, b], phi[ar, b]
        lh_c, flux, nobs, keep = sigma_g_lh(bpsi, bphi)
        # split-half test: likelihood from first and second half of the epochs separately, plus what
        # a constant-flux source would give in each half (flux * sqrt(sum phi)); halves can differ a
        # lot in depth (moon, seeing), so the observed half-likelihoods are judged against that.
        half = pp.T // 2
        lhs, exps = [], []
        for sl in (slice(0, half), slice(half, pp.T)):
            k = keep[:, sl]
            sq = (bphi[:, sl] * k).sum(-1).clamp(min=1e-12).sqrt()
            lhs.append((bpsi[:, sl] * k).sum(-1) / sq)
            exps.append(flux * sq)
        best = trial[ar, b]
        out.append(torch.cat([best, lh_c[:, None], flux[:, None], nobs[:, None].float(),
                              lhs[0][:, None], lhs[1][:, None], exps[0][:, None], exps[1][:, None]],
                             1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, NCOL))


# ------------------------------------------------------------------ one hypothesis
def search_hypothesis(stack, pp, dist_au, vel_native, tol_coarse, min_obs, lh_coarse, n_refine, log,
                      max_results=400_000, coarse_bin=2, mid_start=False):
    """Run coarse + refine for one parallax hypothesis (dist_au=None -> no correction).
    The coarse KBMOD search runs on coarse_bin x coarse_bin binned images: the cost scales as
    pixels x velocities, i.e. ~ 1/coarse_bin^4 for a fixed trail tolerance in binned pixels. The
    refinement is always at native resolution, so binning only affects which tracks get refined.
    mid_start: KBMOD tries every pixel as the place of an object at one moment. At the first image (as before) it
    never tries an object that comes onto the detector later; at the middle one it does: a track that is on
    the detector for at least half of the images (min_obs) is there in the middle too. Same number of trials."""
    t0 = time.time()
    T = len(stack.times)
    b = int(coarse_bin)
    shifts = parallax_shifts(stack, dist_au) if dist_au else np.zeros((T, 2))
    cache = stack.__dict__.setdefault("_binned_by", {})
    if b not in cache:
        from .stack import renormalize_variance
        sb_, vb_ = bin_stack(stack, b)
        fac = renormalize_variance(sb_, vb_, stack.sigma_psf / b)
        stack.info[f"noise_renorm_bin{b}" if b != 2 else "noise_renorm_binned"] = [round(float(f), 3) for f in fac]
        log(f"noise renormalisation ({b}x{b} binned): median factor {np.median(fac):.2f}")
        cache[b] = (sb_, vb_)
    sb, vb = cache[b]
    so, vo, origin, _ = shift_stack(sb, vb, shifts / b)
    t1 = time.time()
    vel_b = vel_native / b
    t_ref = float(np.sort(stack.zt)[T // 2]) if mid_start else 0.0
    raw = coarse_search(so, vo, stack.sigma_psf / b, stack.zt - t_ref, vel_b, min_obs, lh_coarse, max_results)
    raw[:, :2] -= raw[:, 2:4] * t_ref           # from here on: the place at the first image, on the detector or not
    t2 = time.time()
    baseline = stack.zt[-1]
    zt = stack.zt
    pre = suppress(raw, baseline, radius=1.5)   # cheap exact-duplicate removal first
    trb = np.stack([pre[:, 0:1] + pre[:, 2:3] * zt, pre[:, 1:2] + pre[:, 3:4] * zt], -1)
    sup = pre[nms_tracks(trb, pre[:, 4], radius=2.0, frac=0.3, max_keep=n_refine * REFINE_GROW)]
    caps = stack.info.setdefault("search_caps", [])
    label = f"{dist_au:6.1f} AU" if dist_au else "no-parallax"
    if len(sup) > n_refine:
        log(f"  NOTE [{label.strip()}]: {len(sup):,} distinct coarse tracks (> n_refine {n_refine}); refining all of "
            f"them (busy field: many artefacts, so expect a longer vet)")
    if len(raw) >= MAX_RAW_HARD or len(sup) >= n_refine * REFINE_GROW:
        weakest = float(sup[:, 4].min()) if len(sup) else float("nan")
        log(f"  WARNING [{label.strip()}]: search limit reached ({len(raw):,} raw, {len(sup):,} refined); tracks "
            f"weaker than coarse lh {weakest:.1f} were NOT refined. Possible losses: check masks / raise --n-refine")
        caps.append(dict(hypothesis=label.strip(), raw=int(len(raw)), refined=int(len(sup)), weakest_lh=round(weakest, 2)))
    # binned frame -> native corrected frame (centre of the b x b block)
    nat = np.column_stack([b * (sup[:, 0] - origin[0]) + (b - 1) / 2, b * (sup[:, 1] - origin[1]) + (b - 1) / 2,
                           b * sup[:, 2], b * sup[:, 3]]) if len(sup) else np.zeros((0, 4))
    step_v = tol_coarse * b / 2 / baseline      # the coarse velocity spacing (native px/day)
    if b <= 2:
        ref = refine(pp, nat, shifts, step_v)
    else:   # coarser start: wider position box and finer velocity sampling, fewer candidates per chunk
        ref = refine(pp, nat, shifts, step_v, dpos=b, nv=2 * b + 1, chunk=32)
    if len(ref):
        g = np.stack([ref[:, 0:1] + ref[:, 2:3] * zt - shifts[:, 0], ref[:, 1:2] + ref[:, 3:4] * zt - shifts[:, 1]], -1)
        ref = ref[nms_tracks(g, ref[:, 4], radius=4.0, frac=0.3)]
    t3 = time.time()
    log(f"  [{label}] grid {so.shape[2]}x{so.shape[1]} ({b}x{b} binned), {len(vel_b):,} velocities -> "
        f"{len(raw):,} raw, {len(sup):,} refined, {len(ref):,} unique | prep {t1 - t0:.0f}s, GPU {t2 - t1:.0f}s, refine {t3 - t2:.0f}s")
    return ref, shifts
