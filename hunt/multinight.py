"""Multi-night search for distant objects (prototype, user 2026-12-14; idea from heliostack, arXiv 2604.16731).

A single DECam night stacks ~4 hours of images. A trans-Neptunian object (TNO) is visible on several nights of the
same field, but between nights its apparent path bends: most of its motion on the sky is Earth's own motion
(parallax), which depends on the object's distance. So we try a few trial distances: for each one, every image is
shifted to undo Earth's motion for an object at that distance (KBMOD's geometric parallax correction, the same one
the single-night TNO search uses), and what is left is the object's own slow, straight motion. The normal linear
search then runs over ALL nights together: twice the images, so ~0.4 mag deeper for two equal nights.

Here: the nights' cached images of one CCD (from earlier single-night runs of the same field) are aligned to ONE
grid (the first run's middle image); each night is still differenced against its own nightly median; the epochs of
all nights go into one Stack; `process_stack` runs in 'tno' mode (distance grid + velocity stadium per distance).
No downloads (images must be cached: the runs' exposures.json lists them). Runs are written ARCHIVED (not on the
site, not followed up) until the method is validated: known distant objects, injected fakes and scrambled times.
"""
import json
import time
from pathlib import Path

import numpy as np

RUNS = Path("/data/runs")


def load(runs, epochs_per_night=20, log=print, **loader):
    """One Stack from the cached images of several single-night DECam runs of the same CCD.
    loader: image-cleaning options as in decam-run (cli._loader_opts: drop_noisy, mask_grow, bkg_mesh), applied to
    each night on its own, so a multi-night run is cleaned like the single-night runs it is compared with. Before
    2026-12-21 they were not passed on: multi-night runs used the old 'standard' cleaning (no run.json `cleaning`)."""
    from . import decam as D
    from .stack import Stack
    infos = [json.loads((RUNS / r / "run.json").read_text()) for r in runs]
    ccds = {int(i["ccdnum"]) for i in infos}
    if len(ccds) != 1:
        raise SystemExit(f"runs are on different CCDs: {sorted(ccds)}")
    ccd = ccds.pop()
    parts, ref = [], None
    for r, info in zip(runs, infos):
        ex = json.loads((RUNS / r / "exposures.json").read_text())
        if D.missing_files(ex, ccd):
            raise SystemExit(f"{r}: {D.missing_files(ex, ccd)} files are not cached; not downloading")
        paths = D.fetch(ex, ccd, log=log)          # all cached: no request
        if ref is None:
            ok = [p for p in paths if p is not None]
            ref = D.reference_grid(ok[len(ok) // 2][0])
        log(f"-- night {info['night']}: {len(ex)} exposures ({info.get('filter')}) -> {epochs_per_night} epochs")
        parts.append(D.load_sequence(ex, paths, ccd, log=log, max_epochs=epochs_per_night, ref=ref, **loader))
    cover = [float(np.isfinite(p.sci[:, ::8, ::8]).mean()) for p in parts]
    st = Stack(np.concatenate([p.sci for p in parts]), np.concatenate([p.var for p in parts]),
               sum((list(p.psf) for p in parts), []), np.concatenate([p.sigma_psf for p in parts]),
               np.concatenate([p.times for p in parts]), parts[0].wcs, sum((list(p.names) for p in parts), []),
               np.concatenate([p.maglim for p in parts]), pixscale=parts[0].pixscale, location=parts[0].location,
               mpc_code=parts[0].mpc_code, exptime=parts[0].exptime, instrument=parts[0].instrument)
    if (np.diff(st.times) <= 0).any():
        raise SystemExit("give the runs in time order")
    st.info = dict(nights=[i["night"] for i in infos], runs=list(runs),
                   epochs_per_night=[len(p.times) for p in parts],
                   maglim_per_night=[round(float(np.nanmedian(p.maglim)), 2) for p in parts],
                   coverage_per_night=[round(c, 3) for c in cover],
                   noise_renorm_native=sum((p.info.get("noise_renorm_native", []) for p in parts), []),
                   cleaning=combined_cleaning([p.info.get("cleaning") for p in parts]))
    del parts
    log(f"multi-night stack: {len(st.times)} epochs over {st.zt[-1]:.2f} d; data on the common grid: "
        + ", ".join(f"{i['night']} {c:.0%}" for i, c in zip(infos, cover)))
    return st, infos, ccd


def combined_cleaning(records):
    """One run.json `cleaning` record for the nights of a multi-night stack (same options on every night; the
    exposures left out are added up, per night in `dropped_per_night`)."""
    recs = [r for r in records if r]
    if not recs:
        return None
    out = dict(recs[0])
    if len({r.get("method") for r in recs}) > 1:
        out["method"] = " | ".join(str(r.get("method")) for r in recs)
    out["dropped"] = sum(int(r.get("dropped") or 0) for r in recs)
    out["dropped_per_night"] = [int(r.get("dropped") or 0) for r in recs]
    return out


def run(a):
    """`decam-multinight RUN1 RUN2 [...]`: search the nights of several single-night runs together."""
    from . import cli
    from .gpulock import gpu_lock
    runs = a.runs
    first = json.loads((RUNS / runs[0] / "run.json").read_text())
    name = a.name or f"multi_{first['night']}+{len(runs) - 1}n_{first['ra']:.1f}_{first['dec']:+.1f}_c{int(first['ccdnum']):02d}"
    name, outdir, reuse, log = cli._open_run(name, a)
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "ARCHIVED").write_text(f"archived {time.strftime('%Y-%m-%d %H:%M')} (prototype multi-night search, "
                                     "not validated yet: not on the site, not followed up)\n")
    T0, timing = time.time(), {}
    log(f"== {name}  multi-night search of {', '.join(runs)}")
    a.vmin_mba = a.vmax_mba = 0.0
    with gpu_lock(name, log=log):          # one stack in memory: load and search inside the lock
        t = time.time()
        st, infos, ccd = load(runs, a.epochs_per_night, log, **cli._loader_opts(a))
        timing["stack"] = time.time() - t
        ident = dict(survey="decam", night=first["night"], ra=first["ra"], dec=first["dec"], ccdnum=ccd,
                     proposal=first.get("proposal"), filter="+".join(sorted({str(i.get("filter")) for i in infos})),
                     exposures=sum(int(i.get("exposures") or 0) for i in infos), multinight=True)
        jd = [st.times[0] + 2400000.5, st.times[-1] + 2400000.5]
        res = cli.process_stack(st, "tno", name, outdir, log, a, reuse, T0, timing, ident, jd[0], jd[1])
    return res


def add_parser(sub, search_opts):
    p = sub.add_parser("decam-multinight", help="PROTOTYPE: search several cached nights of one DECam CCD together "
                                                "for distant objects (parallax-corrected at trial distances)")
    p.add_argument("runs", nargs="+", help="single-night runs of the same field and CCD, in time order")
    p.add_argument("--name")
    p.add_argument("--epochs-per-night", type=int, default=20)
    search_opts(p)
    p.set_defaults(func=run, no_mpc_check=True)
    return p
