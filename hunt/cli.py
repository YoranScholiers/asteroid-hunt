"""Command line:  python -m hunt {plan,run,batch} ...

  plan   rank ZTF search units (quadrant x window) near opposition
  run    search one unit: fetch -> stack -> [inject] -> search -> vet -> report
  batch  run the top N units of a plan file (resumable; stops cleanly if IRSA goes down)
  revet  re-apply the cuts to a finished run from its saved search results
  decam-pointings / decam-run   DECam sequences from the NOIRLab archive (single-night search)
  decam-plan / decam-batch      DECam campaigns: plan from the sequence list, resumable batch over CCDs
  link                          link candidates of different nights
  decam-recover                 forced search for a run's candidates on other nights / in other filters
  mpc-check                     JPL sb_ident + MPC near-duplicate check (automatic after real searches)
  decam-again                   repeat old DECam searches with today's search and list what is new (hunt/again.py)
  decam-multinight              PROTOTYPE: several cached nights of one CCD searched together (distant objects)
  views                         pictures of what a search saw (difference images, signal map, per-candidate GIFs)
  status-page                   public status page: progress only, from allow-listed fields
  export-site                   read-only static website of the results (positions of unconfirmed candidates withheld)
  flags                         sanity flags: plain-language warnings about suspicious runs (automatic)
"""
import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from astropy.table import Table
from astropy.time import Time

from . import ztf

RUNS = Path("/data/runs")
SEARCH_NPZ = "search_results.npz"
MIN_FETCH_FRAC = 0.9      # online runs abort (and are retried later) if fewer images arrive


class IncompleteUnit(RuntimeError):
    pass


def _log_to(path):
    """Logger that prints and writes to `path` (truncated on the first line, then appended + flushed,
    so the file is always current for the dashboard)."""
    state = {"mode": "w"}

    def log(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open(state["mode"]) as f:
            f.write(s + "\n")
        state["mode"] = "a"
    return log


def _open_run(name, opts):
    """Common start of a run: calibration suffixes on the name, run dir, reuse (revet) check, logger."""
    for flag, sfx in ((opts.inject, f"_inj{opts.inject}"), (opts.scramble, "_scrambled")):
        if flag and not name.endswith(sfx) and sfx + "_" not in name:
            name += sfx
    outdir = RUNS / name
    want = getattr(opts, "reuse_search", False)
    reuse = want and (outdir / SEARCH_NPZ).exists()
    if want and not reuse:
        raise SystemExit(f"{outdir / SEARCH_NPZ} not found (runs made before this feature must be re-searched)")
    return name, outdir, reuse, _log_to(outdir / ("revet_log.txt" if reuse else "log.txt"))


NOT_MEASURABLE = 4   # ades-link: an object's positions are too faint on one of its nights (autopilot: no alarm)
IDENTIFIED_NOW = 5   # ades-link: a member was identified (mpc-check) after linking: no draft (autopilot: no alarm)
STALE_NOW = 6        # ades-link: a member's run was searched again (new candidate list) since linking, or it changed
                     # while measuring: no draft; the link is redone and judged again (autopilot: no alarm)


def _jd(s):
    return float(s) if s.replace(".", "").isdigit() else Time(s).jd


# ------------------------------------------------------------------ plan
def cmd_plan(a):
    jd0 = _jd(a.start)
    jd1 = jd0 + a.days
    box = a.box or ztf.opposition_box(Time(jd0 + a.days / 2, format="jd").iso[:10])
    where = ztf.region_where(*box, jd0, jd1, a.filter)
    print(f"querying IRSA: RA {box[0]:.1f}..{box[1]:.1f}  Dec {box[2]:.1f}..{box[3]:.1f}  "
          f"{Time(jd0, format='jd').iso[:10]} +{a.days} d  filter {a.filter}", flush=True)
    meta = ztf.query(where)
    print(f"{len(meta)} images", flush=True)
    p = ztf.plan(meta, a.mode, min_epochs=a.min_epochs, min_nights=a.min_nights)
    if len(p) == 0:
        print("no unit satisfies the criteria")
        return
    from . import coverage
    seen = coverage.already_searched(p, a.mode, a.filter)
    if seen.any():
        print(f"{seen.sum()} units already searched (coverage ledger)" + ("; kept because --include-searched" if a.include_searched else "; skipped"))
        if not a.include_searched:
            p = p[~seen]
    p.meta.update(dict(mode=a.mode, filter=a.filter, jd0=jd0, jd1=jd1))
    out = Path(a.out or f"/data/plans/{a.mode}_{Time(jd0, format='jd').iso[:10]}_{a.days:g}d_{a.filter}.ecsv")
    out.parent.mkdir(parents=True, exist_ok=True)
    p.write(out, overwrite=True)
    p[: a.show].pprint(max_width=200, max_lines=a.show + 5)
    print(f"\n{len(p)} units -> {out}")


# ------------------------------------------------------------------ run
def run_unit(mode, field, ccd, qid, jd0, jd1, filt, opts, name=None):
    """Search one unit while holding the GPU lock (other runs wait instead of sharing the GPU)."""
    from .gpulock import gpu_lock
    with gpu_lock(name or f"{mode} {field}/c{ccd:02d}/q{qid} {filt}"):
        return _run_unit(mode, field, ccd, qid, jd0, jd1, filt, opts, name)


def _run_unit(mode, field, ccd, qid, jd0, jd1, filt, opts, name=None):
    from . import stack as ST

    name, outdir, reuse, log = _open_run(
        name or f"{mode}_{field}_c{ccd:02d}_q{qid}_{filt}_{Time(jd0, format='jd').iso[:10]}", opts)
    T0 = time.time()
    timing = {}
    log(f"== {name}  mode={mode}  JD {jd0:.3f}..{jd1:.3f}")

    local = opts.offline or reuse
    if reuse:
        # re-vet: same images as the original run, saved search results, no IRSA contact
        meta = Table.read(outdir / "images.ecsv")
        log(f"REUSING saved search results and image list ({len(meta)} images)")
    elif opts.offline:
        meta = ztf.meta_from_cache(field, ccd, qid, filt, jd0, jd1)
        meta = meta[meta["seeing"] < opts.max_seeing]
        log(f"OFFLINE: using {len(meta)} cached images")
    else:
        # No silent fallback to the cache: a partial unit would be logged as searched.
        meta = ztf.query(f"field={field} AND ccdid={ccd} AND qid={qid} AND filtercode='{filt}' "
                         f"AND obsjd>{jd0} AND obsjd<{jd1} AND infobits=0 AND seeing<{opts.max_seeing}")
    if opts.max_epochs and len(meta) > opts.max_epochs and not reuse:
        meta = meta[np.linspace(0, len(meta) - 1, opts.max_epochs).astype(int)]
    log(f"metadata: {len(meta)} images")
    outdir.mkdir(parents=True, exist_ok=True)
    meta.meta.update(dict(jd0=jd0, jd1=jd1, mode=mode, filter=filt))
    meta.write(outdir / "images.ecsv", overwrite=True)
    if len(meta) < 5:
        log("too few images; skipping")
        return None
    paths = ztf.fetch(meta, log=log) if not local else {
        sfx: [ztf.product_url(r, sfx)[1] if ztf.product_url(r, sfx)[1].exists() else None for r in meta]
        for sfx in ("scimrefdiffimg.fits.fz", "diffimgpsf.fits")}
    n_ok = sum(p is not None for p in paths["scimrefdiffimg.fits.fz"])
    if not local and n_ok < MIN_FETCH_FRAC * len(meta):
        raise IncompleteUnit(f"only {n_ok}/{len(meta)} images downloaded")
    timing["fetch"] = time.time() - T0

    t = time.time()
    st = ST.load_stack(meta, paths, log=log)
    timing["stack"] = time.time() - t
    ident = dict(survey="ztf", field=field, ccd=ccd, qid=qid, filter=filt)
    return process_stack(st, mode, name, outdir, log, opts, reuse, T0, timing, ident, jd0, jd1,
                         usage=ztf.usage)


def dot_check_on(opts, instrument, mode):
    """Is the dot check a cut in this search? --dot-check / --no-dot-check decide; not given (None) = on for a single
    DECam night (user, 2026-12-27). Runs made before the option existed have no such setting: they stay as they were."""
    v = getattr(opts, "dot_check", False)
    return bool(v) if v is not None else instrument == "DECam" and mode == "night"


def _fake_opts(o):
    return dict(mag_range=tuple(o.inject_mag), vmax_mba=o.vmax_mba, seed=o.seed,
                vmin_frac=max(0.1, o.vmin_mba / max(o.vmax_mba, 1e-9)), trailed=getattr(o, "inject_trailed", False),
                anywhere=getattr(o, "inject_anywhere", False))


STAMP_BYTES = 1e9        # small pictures kept for tracks beyond --max-report (a known asteroid may be among them)


def process_stack(st, mode, name, outdir, log, opts, reuse, T0, timing, ident, jd0, jd1, usage=lambda: {}, release=None):
    """Everything after loading: [scramble] [inject] -> search -> vet -> known objects -> outputs.
    release: gives the GPU lock back; called once the images are no longer needed, before the waits for SkyBoT, JPL
    and the MPC (2026-12-29: an outage of SkyBoT held the GPU for minutes per search).
    Instrument-independent; `ident` describes the unit (survey, field/ccd/... ) for run.json and the ledger."""
    from . import inject as inj
    from . import search as S
    from . import vet as V

    T = len(st.times)
    baseline = st.zt[-1]
    min_obs = max(4, int(np.ceil(opts.min_obs_frac * T)))
    lookup = V.KnownLookup(st)          # the answer is needed only after the search

    if opts.scramble:
        # False-positive calibration: shuffle which image belongs to which time. Real motion is
        # destroyed, so everything that still passes is a false positive at these settings.
        perm = np.random.default_rng(opts.seed).permutation(T)
        st.sci, st.var = st.sci[perm], st.var[perm]
        st.psf = [st.psf[i] for i in perm]
        st.sigma_psf = st.sigma_psf[perm]
        log("SCRAMBLED image order (false-positive test): all passing candidates are false positives")

    truth = []
    if opts.inject:
        truth = getattr(st, "fakes", None)        # --inject-raw: already in the images
        if truth is None:
            truth = inj.inject(st, opts.inject, mode, dist_range=(opts.dmin, opts.dmax), **_fake_opts(opts))
        log(f"injected {len(truth)} synthetic objects, mag {opts.inject_mag[0]}..{opts.inject_mag[1]}")

    pp = S.PsiPhi(st)

    cb = int(getattr(opts, "coarse_bin", 2) or 2)
    step = opts.tol_coarse * cb / 2 / baseline  # native px/day: tol_coarse/2 binned px of trail over the baseline
    mid = bool(getattr(opts, "mid_start", False))
    results = []
    t = time.time()
    if reuse:
        z = np.load(outdir / SEARCH_NPZ, allow_pickle=False)
        for k in range(int(z["n"])):
            d = float(z[f"dist{k}"])
            results.append((z[f"ref{k}"], z[f"shifts{k}"], None if np.isnan(d) else d))
        if results and results[0][0].shape[1] != S.NCOL:
            raise RuntimeError(f"{SEARCH_NPZ} has an old column layout; rerun the search")
    elif mode == "tno":
        dists, hw, slope_vec, resid = S.distance_grid(st, opts.dmin, opts.dmax, opts.tol)
        log(f"distance grid ({opts.dmin}-{opts.dmax} AU, baseline {baseline:.1f} d): "
            f"{', '.join(f'{d:.1f}' for d in dists)} AU  (parallax curvature {resid / 50:.1f} px at 50 AU)")
        for d in dists:
            r_orb = opts.vfac * S.EARTH_RATE * d ** -1.5 / st.pixscale
            vel = S.velocity_stadium(r_orb, slope_vec * hw, step)
            ref, shifts = S.search_hypothesis(st, pp, d, vel, opts.tol_coarse, min_obs, opts.lh_coarse,
                                              opts.n_refine, log, coarse_bin=cb, mid_start=mid)
            results.append((ref, shifts, float(round(d, 1))))
    else:
        vel = S.velocity_annulus_sector(opts.vmin_mba, opts.vmax_mba, step)
        ref, shifts = S.search_hypothesis(st, pp, None, vel, opts.tol_coarse, min_obs, opts.lh_coarse,
                                          opts.n_refine, log, coarse_bin=cb, mid_start=mid)
        results.append((ref, shifts, None))
    if not reuse:
        np.savez_compressed(outdir / SEARCH_NPZ, n=len(results),
                            **{f"ref{k}": r for k, (r, _, _) in enumerate(results)},
                            **{f"shifts{k}": sh for k, (_, sh, _) in enumerate(results)},
                            **{f"dist{k}": np.nan if d is None else d for k, (_, _, d) in enumerate(results)})
    timing["psiphi"] = pp.seconds                   # made inside the search, after its coarse part
    timing["search"] = time.time() - t - pp.seconds
    st.info["refine_bits"] = 16 if "16" in str(pp.dtype) else 32

    t = time.time()
    cands = V.merge(results, st.zt)
    if mode in ("mba", "night"):
        # refinement can drift a little below the searched range; very slow single-night tracks are
        # where the nightly-median template leaves residuals (partly absorbed sources, refraction drift)
        n0 = len(cands)
        cands = [c for c in cands if np.hypot(c["vx"], c["vy"]) >= 0.9 * opts.vmin_mba]
        if n0 - len(cands):
            log(f"dropped {n0 - len(cands)} tracks slower than the minimum rate")
    # vet EVERY track above lh_report; max_report only limits what is written out afterwards (it used to
    # cut before vetting, so many bright tracks, e.g. in injection runs, pushed faint real ones out)
    near_mask_max = getattr(opts, "near_mask_max", None)
    if near_mask_max is None:
        near_mask_max = 0.25
    # DECam masks 15-20% of a CCD around static sources, so many real tracks run near masks: there a
    # track may instead show it is also detected away from the masks
    far_snr_min = 5.0 if st.instrument == "DECam" else None
    cands = [c for c in cands if c["lh"] >= opts.lh_report]
    dot_cut, n_dot = dot_check_on(opts, st.instrument, mode), 0
    spare = STAMP_BYTES
    opts.dot_check = dot_cut              # run.json `settings` says what was really used
    for k, c in enumerate(cands):
        m, stp, mean, med = V.metrics(st, c)
        c.update(m)
        V.classify(c, opts.lh_min, min_obs, near_mask_max=near_mask_max, far_snr_min=far_snr_min)
        if getattr(opts, "clear_dot", False):
            V.clear_dot(c, T, opts.lh_min)
        if c["pass"]:               # always measured (column `beside`), a cut only with --dot-check
            n_dot += not V.dot_check(st, c, cut=dot_cut)["dot_ok"]
            V.clear_sky(c)
        extra = not (c["pass"] or k < opts.max_report)
        if not extra or spare > 0:                # only keep stamps for what can end up in the report
            c["_st"], c["_mean"], c["_med"] = stp, mean, med
            c["_spare"] = extra
            spare -= stp.nbytes if extra else 0
    if n_dot:
        log(f"dot check: {n_dot} otherwise-passing tracks have light beside them too (no dot): "
            + ("rejected" if dot_cut else "kept (the dot check is off)"))
    timing["vet"] = time.time() - t
    pp = None
    if release and not getattr(opts, "views", False):      # the pictures of --views still need the images
        V.free_images(st)
        release()
    t = time.time()
    known, tmid, known_ok = lookup.result(log)
    V.match_known(st, cands, known, tmid, ok=known_ok)
    V.mark_aliases(cands, log=log)
    if len(cands) > opts.max_report:
        keep = [c for c in cands if c["pass"] or c.get("known")]
        keep_ids = {id(c) for c in keep}
        rest = [c for c in cands if id(c) not in keep_ids and "_st" in c and not c["_spare"]]
        n_all = len(cands)
        cands = sorted(keep + rest[: max(0, opts.max_report - len(keep))], key=lambda c: -c["lh"])
        log(f"vetted {n_all} tracks above lh {opts.lh_report}; report keeps all passing/known + the "
            f"strongest others ({len(cands)})")
    info = dict(name=name, mode=mode, **ident, instrument=st.instrument, epochs=T,
                baseline_days=round(float(baseline), 3), min_obs=min_obs,
                maglim_median=float(np.nanmedian(st.maglim)), **st.info,
                settings={k: v for k, v in vars(opts).items() if k != "func"})
    info["known_check_ok"] = known_ok
    if known is not None:
        if mode == "tno":   # apparent geocentric rates of TNOs: own motion + parallax reflex
            vr = (0.0, float(max(np.hypot(*S.parallax_shifts(st, opts.dmin)[-1]) / baseline, 1.0)
                             + opts.vfac * S.EARTH_RATE * opts.dmin ** -1.5 / st.pixscale))
        else:   # mba / night: no parallax, velocities straight from the options (native px/day)
            vr = (opts.vmin_mba, opts.vmax_mba)
        comp = V.known_completeness(st, known, tmid, cands, vr, log=log,
                                    orbit=None if truth or opts.scramble else V.orbit_uncertainty)
        Table(rows=comp).write(outdir / "known_objects.ecsv", overwrite=True) if comp else None
        info["known_in_field"] = int(len(known))
        info["known_expected"] = [r["name"] for r in comp if r["expected"]]
        info["known_recovered"] = sorted({c.get("known") for c in cands if c.get("known")})
        info["known_rejected"] = [r["name"] for r in comp if r["expected"] and r["found"] and not r["passed"]]
        info["known_missed"] = [r["name"] for r in comp if r["expected"] and not r["found"]]
    tab = V.write_outputs(outdir, st, cands, info, log=log)
    timing["report"] = time.time() - t

    if truth:
        rows = inj.evaluate(truth, cands)
        tt = Table(rows=rows)
        tt.write(outdir / "injection.ecsv", overwrite=True)
        bins = np.arange(np.floor(opts.inject_mag[0]), opts.inject_mag[1] + 0.5, 0.5)
        log("injection recovery (found / passed cuts):")
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (tt["mag"] >= lo) & (tt["mag"] < hi)
            if m.sum():
                log(f"  {lo:4.1f}-{hi:4.1f}: {tt['found'][m].mean():5.0%} / {tt['passed'][m].mean():5.0%}  (n={m.sum()})")
        info["injection"] = dict(n=len(rows), found=float(np.mean(tt["found"])), passed=float(np.mean(tt["passed"])))
    timing = {k: round(v, 1) for k, v in timing.items()}
    timing["total"] = round(time.time() - T0, 1)
    info["timing_s"] = timing
    info["started"] = round(T0, 1)              # unix time; the dashboard shows it as local date/time
    info["finished"] = round(time.time(), 1)
    info["archive_usage"] = usage()
    if ident.get("survey") == "ztf":
        info["irsa_usage"] = info["archive_usage"]
    info["n_pass"] = int(sum(1 for c in cands if c.get("pass") and not c.get("known") and c.get("alias_of") is None))
    (outdir / "run.json").write_text(json.dumps(info, indent=1, default=str))
    from . import coverage
    if not reuse:
        coverage.record(info, st, jd0, jd1, kind="calibration" if (opts.inject or opts.scramble) else "search")
    log(f"timing (s): {timing}; archive usage: {usage()}")
    # after run.json is final: the MPC check updates it (statuses, n_pass, mpc_check entry)
    if not truth and not opts.scramble and info["n_pass"] and not getattr(opts, "no_mpc_check", False):
        try:    # JPL catalogue + MPC published-observation check (small queries; never submits)
            from . import mpc
            mpc.check_run(outdir, log=log)
        except Exception as e:
            log(f"MPC/JPL check failed ({e!r}); run 'mpc-check {name}' later")
    from . import sanity
    sanity.update(outdir, log=log)
    if getattr(opts, "views", False) and not truth and not opts.scramble:
        try:        # pictures of what the search saw (off by default; private dashboard only)
            import torch
            torch.cuda.empty_cache()
            from . import views
            views.make(st, outdir, log=log)
        except Exception as e:
            log(f"views: pictures failed ({e!r}); the search result is not affected")
    return info


# ------------------------------------------------------------------ DECam
def cmd_decam_pointings(a):
    from . import decam as D
    pts = D.pointings(a.night, a.proposal, min_n=a.min_n)
    if not pts:
        print("no pointing with enough exposures that night")
    for (ra, dec, f), n in pts:
        print(f"RA {ra:7.2f}  Dec {dec:+6.2f}  filter {f:3s}  {n:4d} exposures")
    print(f"archive usage: {D.usage()}")


def run_decam(night, ra, dec, ccdnum, opts, proposal=None, name=None):
    from . import decam as D
    from .gpulock import gpu_lock
    name, outdir, reuse, log = _open_run(name or f"decam_{night}_{ra:.1f}_{dec:+.1f}_c{ccdnum:02d}", opts)
    T0, timing = time.time(), {}
    if getattr(opts, "prototype", False):      # new search kinds: kept off the site and out of follow-up
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "ARCHIVED").write_text(f"archived {time.strftime('%Y-%m-%d %H:%M')} (prototype search kind, "
                                         "not validated yet: not on the site, not followed up)\n")
    log(f"== {name}  DECam night {night}  RA {ra} Dec {dec}  CCD {ccdnum}")
    if reuse:
        ex = json.loads((outdir / "exposures.json").read_text())
    elif getattr(opts, "exposures", None):       # a fixed list: exactly these images, whatever the archive lists today
        ex = json.loads(Path(opts.exposures).read_text())
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "exposures.json").write_text(json.dumps(ex, indent=1))
    else:
        if getattr(opts, "offline", False) and not D.query_cached(night, proposal):
            raise SystemExit(f"--offline: the image list of {night} is not cached; not asking the archive")
        ex = D.usable(D.find_exposures(night, proposal, ra, dec), opts.vmax_arcsec_h, log=log)
        ex = D.one_filter(ex)           # before subsampling, which would thin it out
        if opts.max_exposures and len(ex) > opts.max_exposures:
            ex = [ex[i] for i in np.linspace(0, len(ex) - 1, opts.max_exposures).astype(int)]
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "exposures.json").write_text(json.dumps(ex, indent=1))
    log(f"{len(ex)} exposures ({ex[0]['date'][11:16]}-{ex[-1]['date'][11:16]} UT, filter {ex[0]['filter']})" if ex else "no exposures")
    if len(ex) < D.MIN_EXPOSURES:
        log("too few exposures; skipping")
        return None
    if getattr(opts, "offline", False) and D.missing_files(ex, ccdnum):
        raise SystemExit(f"--offline: {D.missing_files(ex, ccdnum)} files are not cached; not downloading")
    paths = D.fetch(ex, ccdnum, log=log)          # outside the GPU lock: downloads don't hold up other runs
    n_ok = sum(p is not None for p in paths)
    if n_ok < MIN_FETCH_FRAC * len(ex):
        raise IncompleteUnit(f"only {n_ok}/{len(ex)} exposures downloaded")
    timing["fetch"] = time.time() - T0
    # rates: arcsec/h -> native px/day for the generic single-night search
    opts.vmin_mba = opts.vmin_arcsec_h * 24 / D.PIXSCALE
    opts.vmax_mba = opts.vmax_arcsec_h * 24 / D.PIXSCALE
    if getattr(opts, "coarse_bin", None) is None:   # 4x4 validated for asteroid rates (c28: identical
        opts.coarse_bin = 4 if opts.vmin_arcsec_h >= 6 else 2   # candidates, depth, 0 FP); TNO rates keep 2
    for k in ("keep_movers", "mid_start", "clear_dot"):  # not given: on (user, 2026-12-30, 2027-01-01); older runs keep theirs
        if getattr(opts, k, False) is None:
            setattr(opts, k, True)
    with contextlib.ExitStack() as gpu:
        gpu.enter_context(gpu_lock(name, log=log))
        t = time.time()
        fakes = {}
        if opts.inject and getattr(opts, "inject_raw", False):
            from . import inject as inj
            fakes = dict(fakes=inj.raw(opts.inject, **_fake_opts(opts)))
        st = D.load_sequence(ex, paths, ccdnum, log=log, max_epochs=opts.max_epochs_decam, **_loader_opts(opts), **fakes)
        timing["stack"] = time.time() - t
        jd = [Time(ex[0]["date"]).jd, Time(ex[-1]["date"]).jd]
        ident = dict(survey="decam", night=night, ra=ra, dec=dec, ccdnum=ccdnum, proposal=ex[0]["proposal"],
                     filter=ex[0]["filter"], exposures=len(ex))
        if not (outdir / "run.json").exists():   # stub so a crash after the search can still be revetted
            (outdir / "run.json").write_text(json.dumps(dict(
                name=name, mode="night", status="incomplete", **ident,
                settings={k: v for k, v in vars(opts).items() if k != "func"}), indent=1, default=str))
        res = process_stack(st, "night", name, outdir, log, opts, reuse, T0, timing, ident, jd[0], jd[1],
                            usage=D.usage, release=gpu.close)
    del st
    _photcal(outdir, paths, ccdnum, ex[0]["filter"], log)
    return res


def _photcal(outdir, paths, ccd, filt, log):
    """PS1 zero-point check after a search (CPU, a few cached images, one cached catalogue query)."""
    from . import photcal as P
    from . import sanity as S
    try:
        if P.calibrate_run(outdir, paths, ccd, filt, log=log):
            S.update(outdir, log=log)
    except Exception as e:          # a check, never a reason to fail the run
        log(f"photometric check failed: {e!r}")


def run_cfht(night, ra, dec, ccd, opts, name=None):
    """CFHT MegaCam: search one CCD of one night's sequence (same search/vetting as DECam)."""
    from . import cfht as C
    from .gpulock import gpu_lock
    name, outdir, reuse, log = _open_run(name or f"cfht_{night}_{ra:.1f}_{dec:+.1f}_c{ccd:02d}", opts)
    T0, timing = time.time(), {}
    log(f"== {name}  CFHT MegaCam night {night}  RA {ra} Dec {dec}  ccd{ccd:02d}")
    if reuse:
        ex = json.loads((outdir / "exposures.json").read_text())
    else:
        ex = C.sequence_exposures(C.find_sequence(night, ra, dec))
        tmax = 5.0 / opts.vmax_arcsec_h * 3600          # same trailing limit as DECam (decam.MAX_TRAIL_ARCSEC)
        ex = [e for e in ex if e["exptime"] <= tmax]
        if opts.max_exposures and len(ex) > opts.max_exposures:
            ex = [ex[i] for i in np.linspace(0, len(ex) - 1, opts.max_exposures).astype(int)]
        outdir.mkdir(parents=True, exist_ok=True)
        (outdir / "exposures.json").write_text(json.dumps(ex, indent=1))
    log(f"{len(ex)} exposures ({ex[0]['date'][11:16]}-{ex[-1]['date'][11:16]} UT, filter {ex[0]['filter']})" if ex else "no exposures")
    if len(ex) < 8:
        log("too few exposures; skipping")
        return None
    paths = C.fetch(ex, ccd, log=log)             # outside the GPU lock
    n_ok = sum(p is not None for p in paths)
    if n_ok < MIN_FETCH_FRAC * len(ex):
        raise IncompleteUnit(f"only {n_ok}/{len(ex)} exposures downloaded")
    timing["fetch"] = time.time() - T0
    opts.vmin_mba = opts.vmin_arcsec_h * 24 / C.PIXSCALE
    opts.vmax_mba = opts.vmax_arcsec_h * 24 / C.PIXSCALE
    if getattr(opts, "coarse_bin", None) is None:   # finer pixels than DECam (0.187" vs 0.263"): same rule for now
        opts.coarse_bin = 4 if opts.vmin_arcsec_h >= 6 else 2
    with contextlib.ExitStack() as gpu:
        gpu.enter_context(gpu_lock(name, log=log))
        t = time.time()
        st = C.load_sequence(ex, paths, ccd, log=log, max_epochs=opts.max_epochs_decam)
        timing["stack"] = time.time() - t
        jd = [Time(ex[0]["date"]).jd, Time(ex[-1]["date"]).jd]
        ident = dict(survey="cfht", night=night, ra=ra, dec=dec, ccdnum=ccd, proposal=ex[0].get("proposal"),
                     filter=ex[0]["filter"], exposures=len(ex))
        if not (outdir / "run.json").exists():
            (outdir / "run.json").write_text(json.dumps(dict(
                name=name, mode="night", status="incomplete", **ident,
                settings={k: v for k, v in vars(opts).items() if k != "func"}), indent=1, default=str))
        return process_stack(st, "night", name, outdir, log, opts, reuse, T0, timing, ident, jd[0], jd[1],
                             usage=C.usage, release=gpu.close)


def cmd_cfht_run(a):
    run_cfht(a.night, a.ra, a.dec, a.ccd, a, a.name)


def cmd_decam_run(a):
    run_decam(a.night, a.ra, a.dec, a.ccd, a, a.proposal, a.name)


def cmd_run(a):
    jd0 = _jd(a.start)
    jd1 = jd0 + a.days
    run_unit(a.mode, a.field, a.ccd, a.qid, jd0, jd1, a.filter, a, a.name)


# MPC ADES band codes (docs.minorplanetcenter.net valid-ades-values, checked 2026-12-12): DECam g/r/i/z are
# Sloan-type filters -> "S" codes; plain "g"/"r" are deprecated. VR = "VR" (DECam wide). Y: not checked.
DECAM_BAND = {"g": "Sg", "r": "Sr", "i": "Si", "z": "Sz", "VR": "VR"}


REFINE_PX_CFHT = 150      # CFHT visits hours apart: the search line can be ~100 px off in one visit (2010 KQ72)


def _cfht_auto_header(header, ex, info, log):
    """CFHT: band from the MegaCam filter (SDSS-like g/r/i/z); observers = the program (QSO queue observing:
    the images carry no observer names, so the draft says FILL_ME and the user decides)."""
    import copy
    h = copy.deepcopy(header)
    if h.get("observers") in (["auto"], "auto"):
        h["observers"] = ["FILL_ME"]
        log(f"observers: CFHT queue data (program {info.get('proposal')}) has no observer names: fill in by hand")
    if h.get("obs", {}).get("band") == "auto":
        h["obs"]["band"] = DECAM_BAND.get(ex[0].get("filter", ""), "FILL_ME")
        log(f"band from filter {ex[0].get('filter')!r}: {h['obs']['band']}")
    return h


def _decam_auto_header(header, ex, paths, log):
    """Fill header values marked 'auto' from the images: observers from the OBSERVER keyword (archival data:
    whoever took the images), band from the filter used."""
    import copy
    from astropy.io import fits
    h = copy.deepcopy(header)
    first = next(p for p in paths if p is not None)[0]
    prim = fits.getheader(first, 0)
    if h.get("observers") in (["auto"], "auto"):
        names = [n.strip() for n in str(prim.get("OBSERVER", "")).replace(";", ",").split(",") if n.strip()]
        fmt = lambda n: ". ".join(w[0] for w in n.split()[:-1]) + (". " if len(n.split()) > 1 else "") + n.split()[-1]
        h["observers"] = [fmt(n) for n in names] or ["FILL_ME"]
        log(f"observers from the images' OBSERVER keyword: {h['observers']}")
    if h.get("obs", {}).get("band") == "auto":
        filt = str(prim.get("FILTER", "")).split()[0] if prim.get("FILTER") else ex[0].get("filter", "")
        h["obs"]["band"] = DECAM_BAND.get(filt, "FILL_ME")
        log(f"band from filter {filt!r}: {h['obs']['band']}")
    return h


def _ades_decam(a, run, log):
    """DECam or CFHT single night: positions from a.segments time segments of the night (MPC wants several)."""
    import yaml
    from . import ades as AD
    from . import decam as D
    from .gpulock import gpu_lock
    info = json.loads((run / "run.json").read_text())
    ex = json.loads((run / "exposures.json").read_text())
    cfht = info.get("survey") == "cfht"
    ccd, mx = int(info["ccdnum"]), info["settings"].get("max_epochs_decam", 40)
    if cfht:
        from . import cfht as C
        paths = C.fetch(ex, ccd, log=log)                        # cached from the run
        with gpu_lock(f"ades {run.name}", log=log):
            st = C.load_sequence(ex, paths, ccd, log=log, max_epochs=mx)
    else:
        paths = D.fetch(ex, ccd, log=log)          # cached from the run
        with gpu_lock(f"ades {run.name}", log=log):
            st = D.load_sequence(ex, paths, ccd, log=log, max_epochs=mx,
                                 **_loader_opts(argparse.Namespace(**info["settings"])))
    default = AD.CFHT_HEADER if cfht else AD.DECAM_HEADER
    hpath = a.header if a.header != "/work/config/ades_header.yaml" else \
        f"/work/config/ades_header_{'cfht' if cfht else 'decam'}.yaml"
    try:
        header = AD.load_header(hpath, default=default)
        draft = False
    except SystemExit as e:
        log(str(e))
        header = yaml.safe_load(Path(hpath).read_text()) if Path(hpath).exists() else default
        draft = True
    header = _cfht_auto_header(header, ex, info, log) if cfht else _decam_auto_header(header, ex, paths, log)
    draft |= any(isinstance(v, str) and AD.PLACEHOLDER in v for _, v in AD._walk(header))   # e.g. no observer names
    cam = "MegaCam" if cfht else "DECam"
    g = max(1, int(np.ceil(len(ex) / mx)))
    images = (f"{cam} {int(ex[0]['exptime'])}s difference images" if g == 1 else
              f"{cam} epochs of {g}x{int(ex[0]['exptime'])}s difference images")
    outdir = run / "ades"
    groups = AD.segments(st.times, a.segments)
    gaps = np.diff(np.sort(np.asarray(st.times))) * 24
    refine = REFINE_PX_CFHT if cfht and len(gaps) and gaps.max() > 1.0 else 0     # only nights of separate visits
    if refine:
        log(f"night made of separate visits ({gaps.max():.1f} h gap): each segment looks for the object within "
            f"{refine} px of the search line")
    measured = {}
    for cid in a.ids:
        tr = Table.read(run / "cands" / f"{cid:04d}_astrometry.csv")
        track = np.column_stack([tr["x"], tr["y"]])
        meas = AD.measure_nights(st, track, min_snr=a.min_snr, groups=groups, refine_px=refine)
        if not meas:
            log(f"candidate {cid}: no segment reached SNR {a.min_snr}")
            continue
        dm = (info.get("photcal") or {}).get("dm")
        if dm is not None:              # MAGZERO scale -> PS1 (the CP zero point can be off by > 1 mag)
            for m in meas:
                m["mag"] += dm
            log(f"candidate {cid}: magnitudes PS1-calibrated ({dm:+.3f} mag)")
        else:
            log(f"candidate {cid}: WARNING no PS1 calibration in run.json (run `photcal {run.name}`): "
                f"magnitudes on the pipeline zero point")
        mt = Table(rows=meas)
        tsub = a.trksub or AD.trksub(run.name, cid)
        if a.horizons:
            from astroquery.jplhorizons import Horizons
            e = Horizons(id=a.horizons, location=st.mpc_code, epochs=list(mt["mjd"] + 2400000.5)).ephemerides()
            dra = ((mt["ra"] - e["RA"] + 180) % 360 - 180) * np.cos(np.radians(mt["dec"])) * 3600
            ddec = (mt["dec"] - e["DEC"]) * 3600
            mt["dRA_arcsec"], mt["dDec_arcsec"] = np.round(dra, 3), np.round(ddec, 3)
            mt["V_horizons"] = e["V"]
            log(f"candidate {cid} vs Horizons {a.horizons}: O-C RA*cosDec mean {np.mean(dra):+.3f}\" rms "
                f"{np.std(dra):.3f}\", Dec mean {np.mean(ddec):+.3f}\" rms {np.std(ddec):.3f}\"  (n={len(mt)})")
        mt.write(outdir / f"{cid:04d}_{tsub}_segments.ecsv", overwrite=True)
        recs = AD.build_records(header, meas, tsub, images=images, rms_floor=a.rms_floor)
        errs = [e for r in recs for e in AD.validate_record(r)]
        if errs:
            log(f"candidate {cid}: VALIDATION ERRORS: {sorted(set(errs))}")
            continue
        name = f"{cid:04d}_{tsub}" + ("_DRAFT_NOT_FOR_SUBMISSION" if draft else "") + ".psv"
        text = AD.to_psv(header, recs)
        (outdir / name).write_text(text)
        measured[cid] = (text, draft, [float(m["mjd"]) for m in meas])
        log(f"candidate {cid}: {len(recs)} positions, SNR {min(m['snr'] for m in meas):.0f}-"
            f"{max(m['snr'] for m in meas):.0f} -> {outdir / name}")
    return measured


def combine_psv(texts):
    """One PSV from several (the nights of one object): header of the first, data rows of all."""
    lines = []
    for k, txt in enumerate(texts):
        txt = txt.splitlines()
        hdr = next(i for i, ln in enumerate(txt) if "|" in ln and not ln.startswith(("#", "!")))
        lines += txt if k == 0 else txt[hdr + 1:]
    return "\n".join(lines) + "\n"


def _observing_nights(epochs, survey):
    if survey == "cfht":
        from .cfht import night_of
        return {night_of(mjd) for mjd in epochs}
    # DECam nights start on the evening of caldat. Use noon UTC to avoid
    # splitting an observing night at midnight.
    return {Time(mjd - .5, format="mjd").iso[:10] for mjd in epochs}


def _member_generations(members):
    """Current candidate-list fingerprint of each member's run (None if it can't be read)."""
    from .provenance import generation
    out = []
    for run, _cid in members:
        try:
            out.append(generation(RUNS / run))
        except Exception:
            out.append(None)
    return out


def _check_link_inputs(a, members, now, expect, since):
    """Exit (no draft) when a linked lead is not the one that was linked, or not unidentified any more.
    Order matters: a changed candidate list (generation) comes first and nothing overrides it; then the current
    identity (our own reports coming back don't count; --even-if-identified overrides by hand); then, for automatic
    jobs (expect given), another observer's report at the other-night position. Member names go on their own line
    in the private job log, never on a '!!' line (that one can reach a notification)."""
    from astropy.table import Table
    from .names import member
    from .provenance import link_conflict, link_identity, IDENTIFIED, UNKNOWN
    from .submissions import own_members
    keys = [member(r, i) for r, i in members]
    if expect is not None:
        if any(g is None for g in now):
            stale = [k for k, g in zip(keys, now) if g is None]
            print(f"members whose current candidate can't be read: {stale}", flush=True)
            print("!! can't read the current candidate of a linked lead: no draft", flush=True)
            sys.exit(1)
        stale = [k for k, g, e in zip(keys, now, expect) if g != e]
        if stale:
            print(f"members whose run has a new candidate list since {since}: {stale}", flush=True)
            print(f"a run was searched again since {since}, so a number may now mean a different track: no draft. "
                  "Nothing is wrong; the link is made again and judged afresh", flush=True)
            sys.exit(STALE_NOW)
    ident, why = link_identity(RUNS, keys, own=own_members())
    if ident == UNKNOWN:      # details (member names) on their own line in the private job log, never on the '!!' line
        print(f"members whose current candidate can't be read: {why}", flush=True)
        print("!! can't read the current candidate of a linked lead: no draft", flush=True)
        sys.exit(1)
    if ident == IDENTIFIED:
        if not getattr(a, "even_if_identified", False):
            print(f"a member is identified now ({why}): no draft. Nothing is wrong; to draft it anyway, run "
                  "ades-link again with --even-if-identified", flush=True)
            sys.exit(IDENTIFIED_NOW)
        if since == "linking":
            print(f"note: drafting although a member is identified now ({why}), as asked", flush=True)
    if expect is not None and not getattr(a, "even_if_identified", False):
        rows = Table(dict(run=[r for r, _ in members], id=[int(i) for _, i in members], generation=list(expect)))
        if link_conflict(RUNS, rows):
            print(f"another observer's report matches a member's other-night sighting, or a member changed "
                  f"({keys}): no draft. Nothing is wrong", flush=True)
            sys.exit(IDENTIFIED_NOW)


def cmd_ades_link(a):
    """ADES draft (measured astrometry, all nights, one trkSub) + Find_Orb orbit for one linked object.
    members: run#id ... Writes $DATA/ades_drafts/<trksub>_<nights>.psv and .orbit.txt. Never submits."""
    from . import ades as AD
    from . import orbit
    from .names import member, parse_member
    members = [parse_member(m) for m in a.members]
    # The job may wait in the queue for hours after the link was made: read the members' CURRENT identity.
    # Our own MPC reports coming back (REPORTED / mpc_dup) don't block a redraft of our own objects.
    # Automatic jobs (autopilot) carry the candidate-list fingerprint each member had when it was linked
    # (--expect-generations, one per member): a run searched again meanwhile may give the same number to a different
    # track. That is checked FIRST and nothing (not --even-if-identified, not our own report) overrides it.
    expect = getattr(a, "expect_generations", None)
    if expect is not None and len(expect) != len(members):
        print("!! --expect-generations needs one value per member: no draft", flush=True)
        sys.exit(2)
    start = _member_generations(members)
    _check_link_inputs(a, members, start, expect, "linking")
    tsub = a.trksub or AD.trksub(*members[0])
    texts, nights, draft, successful = [], set(), False, []
    for run, cid in members:
        rdir = RUNS / run
        o = argparse.Namespace(run=run, ids=[cid], header="/work/config/ades_header.yaml", min_snr=a.min_snr,
                               segments=a.segments, rms_floor=a.rms_floor, trksub=tsub, horizons=None)
        log = _log_to(rdir / "ades" / "log.txt")
        measured = _ades_decam(o, rdir, log)
        info = json.loads((rdir / "run.json").read_text())
        night = info.get("night")
        if cid not in measured or not night:
            print(f"!! {run} #{cid}: no valid measurement with observing night; left out", flush=True)
            continue
        text, is_draft, epochs = measured[cid]
        if _observing_nights(epochs, info.get("survey")) != {night}:
            print("Observation epochs disagree with the run night; review required", flush=True)
            sys.exit(NOT_MEASURABLE)
        if night in nights:
            print("Multiple measurements from one observing night require review", flush=True)
            sys.exit(NOT_MEASURABLE)
        draft |= is_draft
        texts.append(text)
        nights.add(night)
        successful.append((run, cid))
    if len(nights) < 2:
        print("fewer than two nights with measurable positions: no combined draft "
              "(a link that one night cannot confirm is probably not a real object)", flush=True)
        sys.exit(NOT_MEASURABLE)
    # measuring takes minutes: a re-search or an mpc-check may have finished meanwhile. Same checks again, against
    # the candidate lists the measurement started from; nothing is written if any input changed.
    _check_link_inputs(a, members, _member_generations(members), start, "the measurement started")
    dest = RUNS.parent / "ades_drafts"
    dest.mkdir(parents=True, exist_ok=True)
    stem = f"{tsub}_{'+'.join(sorted(nights))}" + ("_DRAFT_NOT_FOR_SUBMISSION" if draft else "")
    psv = combine_psv(texts)
    (dest / f"{stem}.psv").write_text(psv)
    (dest / f"{stem}.members.json").write_text(json.dumps([member(r, i) for r, i in successful]))
    print(f"ADES draft -> {dest / stem}.psv ({len(nights)} nights). Nothing has been submitted.", flush=True)
    if orbit.available():
        o = orbit.fit([psv])
        if o:
            k = orbit.kind(o) + ("?" if (o.get("U") or 0) >= 9 else "")
            (dest / f"{stem}.orbit.txt").write_text(o["text"] + f"\n-> {k}\n")
            print(f"orbit (measured astrometry): a {o['a']} AU, e {o['e']}, i {o['i']} deg, H {o['H']}, "
                  f"U {o['U']}, residual {o['residual']}\" -> {k}", flush=True)
        else:
            print("Find_Orb found no orbit from the measured positions", flush=True)


def cmd_ades(a):
    """Nightly-stack astrometry for chosen candidates of a run -> ADES PSV (never submits)."""
    import re
    from astropy.io import fits
    from . import ades as AD
    from . import stack as ST
    run = Path(a.run if a.run.startswith("/") else RUNS / a.run)
    log = _log_to(run / "ades" / "log.txt")
    if json.loads((run / "run.json").read_text()).get("survey") in ("decam", "cfht"):
        _ades_decam(a, run, log)
        return
    meta_f = run / "images.ecsv"
    if meta_f.exists():
        meta = Table.read(meta_f)
    else:  # runs made before images.ecsv existed: rebuild the query from run.json + log
        info = json.loads((run / "run.json").read_text())
        jd0, jd1 = map(float, re.search(r"JD ([\d.]+)\.\.([\d.]+)", (run / "log.txt").read_text()).groups())
        mx = info["settings"].get("max_seeing", 3.5)
        meta = ztf.query(f"field={info['field']} AND ccdid={info['ccd']} AND qid={info['qid']} AND "
                         f"filtercode='{info['filter']}' AND obsjd>{jd0} AND obsjd<{jd1} AND infobits=0 AND seeing<{mx}")
    paths = ztf.fetch(meta, log=log)
    from .gpulock import gpu_lock
    with gpu_lock(f"ades {run.name}", log=log):
        st = ST.load_stack(meta, paths, log=log)
    hdrs = [fits.getheader(p, 1) for p in paths["scimrefdiffimg.fits.fz"] if p is not None]
    ast_rms = float(np.median([np.hypot(h["ASTRRMS1"], h["ASTRRMS2"]) / np.sqrt(2) * 3600 for h in hdrs]))
    n_stars = int(np.median([h.get("ASTROMN", 0) for h in hdrs]))
    try:
        header = AD.load_header(a.header)
        draft = False
    except SystemExit as e:
        log(str(e))
        import yaml
        header = yaml.safe_load(Path(a.header).read_text()) if Path(a.header).exists() else AD.DEFAULT_HEADER
        draft = True
    outdir = run / "ades"
    for cid in a.ids:
        tr = Table.read(run / "cands" / f"{cid:04d}_astrometry.csv")
        track = np.column_stack([tr["x"], tr["y"]])
        meas = AD.measure_nights(st, track, min_snr=a.min_snr)
        if not meas:
            log(f"candidate {cid}: no night reached SNR {a.min_snr}")
            continue
        mt = Table(rows=meas)
        tsub = AD.trksub(run.name, cid)
        if a.horizons:
            from astroquery.jplhorizons import Horizons
            e = Horizons(id=a.horizons, location=st.mpc_code, epochs=list(mt["mjd"] + 2400000.5)).ephemerides()
            dra = ((mt["ra"] - e["RA"] + 180) % 360 - 180) * np.cos(np.radians(mt["dec"])) * 3600
            ddec = (mt["dec"] - e["DEC"]) * 3600
            mt["dRA_arcsec"], mt["dDec_arcsec"] = np.round(dra, 3), np.round(ddec, 3)
            mt["V_horizons"] = e["V"]
            log(f"candidate {cid} vs Horizons {a.horizons}: O-C RA*cosDec mean {np.mean(dra):+.3f}\" rms {np.std(dra):.3f}\", "
                f"Dec mean {np.mean(ddec):+.3f}\" rms {np.std(ddec):.3f}\"  (n={len(mt)} nights)")
        mt.write(outdir / f"{cid:04d}_{tsub}_nightly.ecsv", overwrite=True)
        recs = AD.build_records(header, meas, tsub, ast_rms, n_stars)
        errs = [e for r in recs for e in AD.validate_record(r)]
        if errs:
            log(f"candidate {cid}: VALIDATION ERRORS: {sorted(set(errs))}")
            continue
        name = f"{cid:04d}_{tsub}" + ("_DRAFT_NOT_FOR_SUBMISSION" if draft else "") + ".psv"
        (outdir / name).write_text(AD.to_psv(header, recs))
        log(f"candidate {cid}: {len(recs)} nightly positions, SNR {min(m['snr'] for m in meas):.0f}-"
            f"{max(m['snr'] for m in meas):.0f}, median rms {np.median([m['rms_ra'] for m in meas]):.2f}\" -> {outdir / name}")
    log("Nothing has been submitted. Review the PSV, run the official ADES validator, then submit to the MPC yourself.")


def _unit_where(row, mode, filt, max_seeing):
    if mode == "tno":
        jd0, jd1 = row["jd0"] - 0.01, row["jd1"] + 0.01
    else:
        jd0, jd1 = row["night"] + 0.5, row["night"] + 1.5
    w = (f"field={int(row['field'])} AND ccdid={int(row['ccd'])} AND qid={int(row['qid'])} AND filtercode='{filt}' "
         f"AND obsjd>{jd0} AND obsjd<{jd1} AND infobits=0 AND seeing<{max_seeing}")
    return w, jd0, jd1


def _prefetch(row, mode, filt, max_seeing):
    try:
        w, _, _ = _unit_where(row, mode, filt, max_seeing)
        ztf.fetch(ztf.query(w), log=lambda *x: None)
    except Exception as e:
        print(f"prefetch failed: {e!r}", flush=True)


def cmd_revet(a):
    """Re-apply vetting/cuts to a finished run using its saved search results (~1 min, no IRSA)."""
    run = Path(a.run if a.run.startswith("/") else RUNS / a.run)
    info = json.loads((run / "run.json").read_text())
    meta = Table.read(run / "images.ecsv") if (run / "images.ecsv").exists() else None
    o = argparse.Namespace(**info["settings"])
    for k in ("lh_min", "lh_report", "max_report"):      # only what was given on the command line
        v = getattr(a, k)
        if v is not None:
            setattr(o, k, v)
    o.reuse_search = True
    o.offline = True
    if getattr(a, "dot_check", None) is not None:
        o.dot_check = a.dot_check
    o.views = bool(getattr(a, "views", False))      # pictures only when asked for this time
    if info.get("survey") == "decam":
        return run_decam(info["night"], info["ra"], info["dec"], info["ccdnum"], o, info.get("proposal"), run.name)
    if info.get("survey") == "cfht":
        return run_cfht(info["night"], info["ra"], info["dec"], info["ccdnum"], o, run.name)
    run_unit(info["mode"], info["field"], info["ccd"], info["qid"], meta.meta["jd0"], meta.meta["jd1"],
             info["filter"], o, name=run.name)


def cmd_coverage(a):
    from . import coverage
    led = coverage.load()
    if led is None:
        print("nothing searched yet")
    else:
        s = led[led["kind"] == "search"]
        print(f"{len(s)} searched units ({len(led) - len(s)} calibration runs); "
              f"{len(set(zip(s['field'], s['ccd'], s['qid'])))} distinct quadrants (~{0.75 * len(set(zip(s['field'], s['ccd'], s['qid'])) ):.1f} deg2)")
        s[["name", "mode", "filter", "epochs", "depth_est", "n_pass", "n_known"]].pprint(max_lines=40, max_width=200)
    coverage.sky_map(a.out)
    print(f"map -> {a.out}")


def _prune_failed(failed_file, done_file):
    """Drop entries from a batch's .failed file for units that have since finished (retried OK)."""
    if not (failed_file.exists() and done_file.exists()):
        return
    done = set(done_file.read_text().split())
    keep = [ln for ln in failed_file.read_text().splitlines() if ln and ln.split("\t")[0] not in done]
    if keep:
        failed_file.write_text("\n".join(keep) + "\n")
    else:
        failed_file.unlink()


def cmd_batch(a):
    """Run the top units of a plan. Downloads for unit k+1 run while unit k is on the GPU."""
    from concurrent.futures import ThreadPoolExecutor
    p = Table.read(a.plan)
    mode, filt = p.meta.get("mode", a.mode), p.meta.get("filter", a.filter)
    done_file = Path(a.plan).with_suffix(".done")
    failed_file = Path(a.plan).with_suffix(".failed")
    done = set(done_file.read_text().split()) if done_file.exists() else set()
    todo = [r for r in p[: a.top] if f"{r['field']}_{r['ccd']}_{r['qid']}_{r['night']}" not in done]
    pool = ThreadPoolExecutor(1)
    nxt = pool.submit(_prefetch, todo[0], mode, filt, a.max_seeing) if todo else None
    for k, row in enumerate(todo):
        key = f"{row['field']}_{row['ccd']}_{row['qid']}_{row['night']}"
        if nxt is not None:
            nxt.result()                       # this unit's data is (mostly) on disk now
        nxt = pool.submit(_prefetch, todo[k + 1], mode, filt, a.max_seeing) if k + 1 < len(todo) else None
        _, jd0, jd1 = _unit_where(row, mode, filt, a.max_seeing)
        try:
            run_unit(mode, int(row["field"]), int(row["ccd"]), int(row["qid"]), jd0, jd1, filt, a)
        except ztf.IrsaOutage as e:
            print(f"!! IRSA unavailable ({e}); stopping. Re-run the same batch command later: "
                  f"finished units are skipped, {key} and the rest are retried.", flush=True)
            pool.shutdown(wait=False, cancel_futures=True)
            sys.exit(3)
        except Exception as e:  # keep going overnight; not marked done, so retried next time
            print(f"!! {key} failed: {e!r}", flush=True)
            with open(failed_file, "a") as f:
                f.write(f"{key}\t{e!r}\n")
            continue
        with open(done_file, "a") as f:
            f.write(key + "\n")
    pool.shutdown()
    _prune_failed(failed_file, done_file)
    print(f"batch finished: {len(todo)} units attempted; failures (if any) in {failed_file}", flush=True)


# ------------------------------------------------------------------ DECam campaigns
DECAM_BAD_CCDS = {2, 31, 61}      # 61 dead, 2 failed for years, 31 has an unstable gain
SEQUENCES = Path("/data/decam/sequences.json")


def cmd_decam_plan(a):
    """Plan of DECam single-night sequences (from the cached sequence list: no archive request)."""
    from . import coverage
    seq = json.loads(Path(a.sequences).read_text())
    from astropy.coordinates import SkyCoord
    rows = [r for r in seq if r["n"] >= a.min_n and abs(r.get("beta", 0)) <= a.max_beta
            and (not a.years or int(r["night"][:4]) in a.years)
            and (not a.proposal or r["proposal"] == a.proposal)]
    if rows:   # crowded Milky Way fields: most of every CCD ends up masked around stars
        gb = SkyCoord([r["ra"] for r in rows], [r["dec"] for r in rows], unit="deg").galactic.b.deg
        rows = [r for r, b in zip(rows, gb) if abs(b) >= a.min_gal_b]
    done = set()
    led = coverage.load()
    if led is not None and "survey" in led.colnames:
        for r in led[led["survey"] == "decam"]:
            done.add(str(r["name"]))
    rows.sort(key=lambda r: (abs(r.get("beta", 0)) > 5, -r["n"]))   # near the ecliptic first, then deepest
    t = Table(rows=[(r["night"], float(r["ra"]), float(r["dec"]), r["proposal"], int(r["n"]),
                     float(r.get("beta", np.nan)), ",".join(f.strip() for f in r["filters"]))
                    for r in rows],
              names=("night", "ra", "dec", "proposal", "n", "beta", "filters"))
    t.meta.update(survey="decam", min_n=a.min_n, max_beta=a.max_beta, min_gal_b=a.min_gal_b)
    out = Path(a.out or f"/data/plans/decam_n{a.min_n}_b{a.max_beta:g}.ecsv")
    out.parent.mkdir(parents=True, exist_ok=True)
    t.write(out, overwrite=True)
    print(f"{len(t)} sequences -> {out}")
    if len(t):
        t[:20].pprint(max_width=200)


def _parse_ccds(spec):
    if spec in ("all", ""):
        return [c for c in range(1, 63) if c not in DECAM_BAD_CCDS]
    out = []
    for part in spec.split(","):
        if "-" in part:
            lo, hi = map(int, part.split("-"))
            out += list(range(lo, hi + 1))
        else:
            out.append(int(part))
    return [c for c in out if c not in DECAM_BAD_CCDS]


def _decam_unit_opts(a, mode):
    o = argparse.Namespace(**{k: v for k, v in vars(a).items() if k != "func"})
    if mode == "mba":   # fast movers: no grouping of exposures (trailing), so a subset of the sequence
        o.vmin_arcsec_h, o.vmax_arcsec_h, o.max_exposures = a.mba_vmin, a.mba_vmax, a.mba_max_exposures
    else:
        o.vmin_arcsec_h, o.vmax_arcsec_h, o.max_exposures = a.vmin_arcsec_h, a.vmax_arcsec_h, 0
    return o


def _decam_prefetch(row, ccd):
    from . import decam as D
    ex = D.one_filter(D.usable(D.find_exposures(row["night"], row["proposal"], float(row["ra"]), float(row["dec"]))))
    if len(ex) < D.MIN_EXPOSURES:
        return
    D.fetch(ex, ccd, log=lambda m: print(f"   [prefetch c{ccd:02d}] {m}", flush=True))


def cmd_decam_batch(a):
    """Every (sequence, CCD) unit of a DECam plan, resumable. The next unit downloads while this one is on the
    GPU; downloads stay polite (one unit at a time, the archive client's connection/interval limits)."""
    from concurrent.futures import ThreadPoolExecutor
    from . import decam as D
    p = Table.read(a.plan)
    ccds = _parse_ccds(a.ccds)
    modes = [m.strip() for m in a.modes.split(",") if m.strip()]
    done_file = Path(a.plan).with_suffix(".done")
    failed_file = Path(a.plan).with_suffix(".failed")
    done = set(done_file.read_text().split()) if done_file.exists() else set()
    units = [(r, c) for r in p[: a.top] for c in ccds]
    key = lambda r, c: f"{r['night']}_{float(r['ra']):.1f}_{float(r['dec']):+.1f}_c{c:02d}"
    todo = [(r, c) for r, c in units if key(r, c) not in done]
    print(f"DECam batch: {len(p[: a.top])} sequences x {len(ccds)} CCDs = {len(units)} units, "
          f"{len(units) - len(todo)} already done; modes {modes}", flush=True)
    pool = ThreadPoolExecutor(1)
    nxt = pool.submit(_decam_prefetch, *todo[0]) if todo else None
    for k, (row, ccd) in enumerate(todo):
        kk = key(row, ccd)
        try:
            if nxt is not None:
                nxt.result()
        except D.ArchiveDown as e:
            print(f"!! NOIRLab archive unavailable ({e}); stopping. Re-run the same command later.", flush=True)
            pool.shutdown(wait=False, cancel_futures=True)
            sys.exit(3)
        except Exception as e:      # prefetch problems surface again (and are handled) in the run itself
            print(f"   prefetch for {kk} had a problem: {e!r}", flush=True)
        nxt = pool.submit(_decam_prefetch, *todo[k + 1]) if k + 1 < len(todo) else None
        print(f"=== unit {k + 1}/{len(todo)}: {kk}", flush=True)
        ok = True
        for mode in modes:
            o = _decam_unit_opts(a, mode)
            name = f"decam_{row['night']}_{float(row['ra']):.1f}_{float(row['dec']):+.1f}_c{ccd:02d}" + \
                   ("_mba" if mode == "mba" else "")
            try:
                run_decam(row["night"], float(row["ra"]), float(row["dec"]), ccd, o, row["proposal"], name)
            except D.ArchiveDown as e:
                print(f"!! NOIRLab archive unavailable ({e}); stopping. Re-run the same command later: "
                      f"finished units are skipped.", flush=True)
                pool.shutdown(wait=False, cancel_futures=True)
                sys.exit(3)
            except Exception as e:  # keep going; not marked done, so retried next time
                ok = False
                print(f"!! {kk} {mode} failed: {e!r}", flush=True)
                with open(failed_file, "a") as f:
                    f.write(f"{kk}\t{mode}\t{e!r}\n")
        if ok:
            with open(done_file, "a") as f:
                f.write(kk + "\n")
    pool.shutdown()
    _prune_failed(failed_file, done_file)
    print(f"DECam batch finished: {len(todo)} units attempted; failures (if any) in {failed_file}; "
          f"archive usage {D.usage()}", flush=True)
    if todo and not a.no_link:     # cross-night linking over all real DECam runs (local files only)
        from . import link as L
        print("=== linking candidates across nights (all DECam runs)", flush=True)
        try:
            L.run_link(None, log=lambda *x: print(*x, flush=True))
        except Exception as e:
            print(f"!! link failed: {e!r}; run 'link' by hand", flush=True)
    if todo:        # refresh the read-only public copy (/data/site; a host timer copies it to the web server)
        try:
            from . import export
            export.export("/data/site", log=lambda *x: print(*x, flush=True))
        except Exception as e:
            print(f"!! export-site failed: {e!r}", flush=True)


def night_run_names(night, ra, dec, ccds, modes=("tno", "mba"), suffix=""):
    """Run folder names of a whole-night unit (same as decam-batch): decam_<night>_<ra>_<dec>_cNN[_mba]<suffix>."""
    return [f"decam_{night}_{float(ra):.1f}_{float(dec):+.1f}_c{int(c):02d}" + ("_mba" if m == "mba" else "") + suffix
            for c in ccds for m in modes]


def _finished(name):
    from .bundle import finished
    return finished(RUNS / name)


def _backup_run(name, why="redo"):
    """Before a run is searched again: move the old folder to runs_superseded/<date>_<why>/ (never deleted)."""
    from .bundle import set_aside
    if not (RUNS / name).exists():
        return None
    dest = set_aside(RUNS / name, why)
    print(f"   old {name} kept in {dest}", flush=True)
    return dest


def cmd_decam_night(a):
    """One night, several CCDs, both speed ranges: the work-server unit (user, 2026-12-15: one machine downloads a
    night once, all CCDs of an exposure in one pass for the tape archive). Same searches as decam-batch."""
    from . import decam as D
    ccds = _parse_ccds(a.ccds)
    modes = [m.strip() for m in a.modes.split(",") if m.strip()]
    row = dict(night=a.night, ra=a.ra, dec=a.dec, proposal=a.proposal)
    todo = [c for c in ccds if a.redo or not all(_finished(n) for n in
                                                 night_run_names(a.night, a.ra, a.dec, [c], modes, a.suffix))]
    if len(todo) < len(ccds):
        print(f"already searched: CCD(s) {sorted(set(ccds) - set(todo))}; searching {todo}", flush=True)
    if not todo:
        print("night done: nothing left to search", flush=True)
        return
    ccds = todo
    if not a.offline:              # all CCDs exposure by exposure, before the searches
        try:
            ex = D.one_filter(D.usable(D.find_exposures(a.night, a.proposal, a.ra, a.dec)))
            if len(ex) >= D.MIN_EXPOSURES:
                D.fetch_ccds(ex, ccds, log=lambda m: print(m, flush=True))
        except D.ArchiveDown as e:
            print(f"!! NOIRLab archive unavailable ({e}); stopping.", flush=True)
            sys.exit(3)
    failed, empty = [], []
    for ccd in ccds:
        for mode in modes:
            if ccd in empty:
                continue
            o = _decam_unit_opts(a, mode)
            name = night_run_names(a.night, a.ra, a.dec, [ccd], [mode], a.suffix)[0]
            print(f"=== {name}", flush=True)
            if not a.redo and _finished(name):     # restarted after a shutdown: keep what is done
                print(f"   already searched ({name}); skipping (--redo searches again)", flush=True)
                continue
            if a.redo:
                _backup_run(name)
            elif (RUNS / name / "candidates.ecsv").exists():      # cut off after it wrote its list: keep that list
                _backup_run(name, "unfinished")
            try:
                run_decam(a.night, a.ra, a.dec, ccd, o, a.proposal, name)
            except D.ArchiveDown as e:
                print(f"!! NOIRLab archive unavailable ({e}); stopping.", flush=True)
                sys.exit(3)
            except D.NoCalibration as e:         # the same for every detector, and next time: a finished answer, so
                print(f"night not searched: {e}", flush=True)       # no other computer downloads the night again
                return
            except D.EmptyImages as e:           # this detector only, at any speed; also a finished answer
                print(f"detector {ccd} not searched: {e}", flush=True)
                empty.append(ccd)
            except (Exception, SystemExit) as e:      # e.g. too few exposures on this CCD: the others go on
                failed.append(name)
                print(f"!! {name} failed: {e!r}", flush=True)
    if empty and len(empty) == len(ccds):
        print("night not searched: the images of every detector are empty", flush=True)
        return
    n = (len(ccds) - len(empty)) * len(modes)
    print(f"night done: {n - len(failed)} of {n} searches" + (f"; failed: {failed}" if failed else "")
          + (f"; detectors without usable images: {empty}" if empty else ""), flush=True)
    if failed:         # also when only some failed: the night is tried again, and what is finished is kept
        sys.exit(1)


def cmd_link(a):
    from . import link as L
    L.run_link(a.runs or None, lh_low=a.lh_low, out=a.out, max_gap_slow_d=a.max_gap_slow,
               max_gap_fast_d=a.max_gap_fast)


def cmd_decam_recover(a):
    from . import recover as R
    from .gpulock import gpu_lock      # CPU-only, but heavy on memory: don't overlap with a search
    run = a.run
    log = _log_to(RUNS / run / "recover_log.txt")
    kw = dict(ids=a.ids or None, nights=a.nights or None, days=a.days, ccd=a.ccd, log=log,
              filters=a.filters or None, max_exp=a.max_exp, out_name=a.out)
    R.recover(run, fetch_only=True, **kw)     # downloads first, without holding the GPU lock
    with gpu_lock(f"recover {run}", log):
        R.recover(run, **kw)


def cmd_decam_followup(a):
    from . import followup as F
    log = _log_to(RUNS / a.run / "followup_log.txt")
    F.run_followup(a.run, nights=a.nights or None, days=a.days, max_groups=a.max_groups, max_exp=a.max_exp,
                   include_known=not a.no_known, min_lh=a.min_lh, log=log)


def cmd_photcal(a):
    from . import decam as D
    for run in a.runs:
        d = RUNS / run
        info = json.loads((d / "run.json").read_text())
        if info.get("survey") != "decam":
            print(f"{run}: only DECam runs")
            continue
        ex = json.loads((d / "exposures.json").read_text())
        paths = D.fetch(ex, int(info["ccdnum"]), log=print)      # cached from the run
        _photcal(d, paths, int(info["ccdnum"]), ex[0]["filter"], print)


def cmd_views(a):
    from . import views
    for r in a.runs:
        views.make_for_run(r)


def cmd_colour_image(a):
    from . import colour as K
    K.colour_image(a.run, a.id, night=a.night, table=a.table, max_exp=a.max_exp)


def cmd_decam_autofollow(a):
    """Automatic two-stage follow-up (hunt/followup.py auto) of one or more runs; a run that fails is recorded
    (run.json followup_auto.error) so the autopilot does not retry it forever; the job then fails."""
    from . import followup as F
    from .decam import ArchiveDown
    failed = []
    for run in a.runs:
        log = _log_to(RUNS / run / "followup_log.txt")
        try:
            F.auto(run, log=log, notify=not a.no_notify)
        except ArchiveDown as e:
            print(f"!! NOIRLab unavailable ({e}); stopping (not marked, retried later)", flush=True)
            sys.exit(3)
        except Exception as e:
            import traceback
            traceback.print_exc()
            failed.append(run)
            p = RUNS / run / "run.json"
            info = json.loads(p.read_text())
            info["followup_auto"] = dict(time=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), error=repr(e)[:300])
            p.write_text(json.dumps(info, indent=1, default=str))
    if failed:
        raise SystemExit(f"auto follow-up failed for {failed}")


def _stop_now():
    """For the small follow-up jobs: a function that says whether to stop after the current piece."""
    from . import autopilot as A
    from .gpulock import paused

    def stop():
        """Pause GPU on this machine, or the autopilot paused/off: stop after the current piece."""
        from datetime import datetime, timezone
        from . import budget
        if paused() or not A.config().get("enabled", True):
            return True
        try:
            until = budget.pause_until(json.loads(A.STATE.read_text()))
            return bool(until) and datetime.now(timezone.utc) < datetime.fromisoformat(until)
        except (OSError, ValueError):
            return False
    return stop


def cmd_followup_next(a):
    """FIFO follow-up worker: do the oldest item of /data/followup/queue.json (hunt/fuqueue.py)."""
    from . import fuqueue as Q
    from .decam import ArchiveDown
    from . import autopilot as A
    cfg, stop = A.config(), _stop_now()
    try:
        # pieces whose images are already on disk run back to back (followup_chain_min); one that downloads ends the job
        Q.run_chain(minutes=float(cfg.get("followup_chain_min", 20)), log=print, stop=stop)
    except ArchiveDown as e:
        print(f"!! NOIRLab unavailable ({e}); item stays queued", flush=True)
        sys.exit(3)


def cmd_filter_check(a):
    """Unknown leads in the other colour filters of their own night (hunt/filtercheck.py)."""
    from . import autopilot as A, filtercheck
    from .decam import ArchiveDown
    cfg = A.config()
    if a.list:
        for p in filtercheck.pieces(filtercheck.load()):
            print(f"{p['run']} {p['filter']}: {len(p['ids'])} lead(s), {p['files']} file(s) to download"
                  + (f", for {p['object']}" if p["object"] else ""), flush=True)
        return
    try:
        _, failed = filtercheck.run(a.minutes, a.offline, int(cfg.get("filter_objects_per_day", 5)), stop=_stop_now())
    except ArchiveDown as e:
        print(f"!! NOIRLab unavailable ({e}); the piece stays on the list", flush=True)
        sys.exit(3)
    if failed:
        sys.exit(1)


def cmd_followup_queue(a):
    from . import fuqueue as Q
    for run in a.add:
        Q.enqueue_run(run)
    Q.status()


def cmd_followup_recheck(a):
    """MPC duplicate check again (mid-exposure times) for the other-night looks of named leads. Reads only; never
    submits; no alerts or drafts."""
    from . import followup as F
    s = F.recheck_leads(a.members, dry=a.dry_run)
    print(("dry run, nothing sent: " if a.dry_run else "") +
          f"{s['leads']} lead(s) in {s['runs']} run(s): {s['looks']} look(s), {s['positions']} position(s), "
          f"{s['requests']} MPC request(s)" + ("" if a.dry_run else
          f"; answered {s['answered']}, of which with an earlier report by others {s['reported']}"), flush=True)
    for x in s["skipped"]:
        print(f"skipped: {x}", flush=True)
    if s["failed"]:
        print(f"!! the MPC did not answer for {len(s['failed'])} run(s); they stay 'not checked'", flush=True)
        sys.exit(1)


def cmd_cfht_index(a):
    from . import cfht as C
    C.fetch_index(years=[int(y) for y in a.years] or None, refresh=a.refresh)


def cmd_cfht_sequences(a):
    from . import cfht as C
    seqs = C.build_sequences(min_n=a.min_n)
    C.summary(seqs, top=a.top)


def cmd_status_page(a):
    import json
    from . import autopilot as A, status
    s = status.write(A._api("/jobs"), A.config(), A._load(A.STATE, {}))
    if s is None:
        print("no exported site yet (run export-site first)")
    elif a.print:
        print(json.dumps(s, indent=1))


def cmd_flags(a):
    from . import sanity
    runs = a.runs or sorted(d.name for d in RUNS.iterdir() if (d / "run.json").exists())
    for r in runs:
        print(f"== {r}")
        try:
            sanity.update(r)
        except Exception as e:
            print(f"   failed: {e!r}")


def cmd_mpc_check(a):
    from . import mpc
    if a.next:
        from . import idcheck
        if a.runs or a.ids:
            raise SystemExit("--next chooses the leads itself: no runs or --ids with it")
        idcheck.run_next()            # 'no answer' is not a failed job: it comes back by itself
        return
    if not a.runs:
        raise SystemExit("name at least one run, or use --next")
    if a.ids and len(a.runs) != 1:
        raise SystemExit("--ids needs exactly one run")
    for r in a.runs:
        log = _log_to(RUNS / r / "mpc_check_log.txt")
        if a.ids:
            if mpc.check_run(r, log=log, ids=a.ids) is None:
                print("!! the identity check of the chosen candidates did not complete: nothing changed", flush=True)
                sys.exit(1)
        else:
            mpc.check_run(r, log=log)


def _loader_opts(o):
    """Image-cleaning options (A/B tests, 2026-12-15); only what differs from the default is passed."""
    out = {}
    if getattr(o, "bkg_mesh", None) is not None:
        out["bkg_mesh"] = int(o.bkg_mesh)
    if getattr(o, "mask_grow", 0):
        out["mask_grow"] = int(o.mask_grow)
    if getattr(o, "drop_noisy", 0):     # missing in older runs' settings: those were made without it
        out["drop_noisy"] = float(o.drop_noisy)
    if getattr(o, "cloud_check", False):
        out["cloud_check"] = True
    if getattr(o, "keep_movers", False):
        out["keep_movers"] = True
    return out


DROP_NOISY_DEFAULT = 0.2   # = decam.DROP_NOISY (a test checks); literal so the CLI does not import decam


def _search_opts(p):
    g = p.add_argument_group("search")
    g.add_argument("--dmin", type=float, default=30.0, help="TNO: min distance hypothesis (AU)")
    g.add_argument("--dmax", type=float, default=150.0)
    g.add_argument("--vfac", type=float, default=1.6, help="TNO: max own motion = vfac x circular rate")
    g.add_argument("--vmin-mba", type=float, default=100.0, help="MBA: min rate (px/day)")
    g.add_argument("--vmax-mba", type=float, default=1500.0, help="MBA: max rate (px/day)")
    g.add_argument("--tol", type=float, default=2.0, help="max leftover parallax curvature between distances (px)")
    g.add_argument("--tol-coarse", type=float, default=3.0, help="coarse velocity spacing: trail error over baseline (native px)")
    g.add_argument("--lh-coarse", type=float, default=6.0)
    g.add_argument("--n-refine", type=int, default=3000, help="coarse candidates refined per hypothesis")
    g.add_argument("--coarse-bin", type=int, default=None,
                   help="binning of the coarse GPU search (refine stays native). Default: 4 for DECam searches with vmin >= 6\"/h (validated: same candidates and depth, ~14x faster), else 2")
    g.add_argument("--lh-min", type=float, default=10.0,
                   help="final likelihood cut (calibrated: 0 false positives on a real 18-epoch quadrant, no depth loss vs 7)")
    g.add_argument("--lh-report", type=float, default=6.0)
    g.add_argument("--max-report", type=int, default=400)
    g.add_argument("--near-mask-max", type=float, default=None,
                   help="max fraction of epochs with masked pixels within 4 px (default 0.25; DECam tracks above it can pass with S/N>=5 away from masks)")
    g.add_argument("--min-obs-frac", type=float, default=0.5)
    g.add_argument("--max-seeing", type=float, default=3.5)
    g.add_argument("--bkg-mesh", type=int, default=None, help="DECam: background-fit cell size in px (default 64, 0 = off)")
    g.add_argument("--mask-grow", type=int, default=0, help="DECam: widen static-source masks by this many px")
    g.add_argument("--drop-noisy", type=float, default=DROP_NOISY_DEFAULT,
                   help="DECam: leave out this fraction of the noisiest exposures (default %(default)s since 2026-12-16, "
                        "the A/B winner; 0 = keep all, the 'standard' cleaning of older runs)")
    g.add_argument("--cloud-check", action="store_true",
                   help="DECam: also leave out exposures that look cloudy (light or stars lost, bright or patchy sky; "
                        "being A/B tested, off by default)")
    g.add_argument("--keep-movers", action=argparse.BooleanOptionalAction, default=None,
                   help="DECam: don't mask the smear a slow, bright moving object leaves in the night's median as if it "
                        "were a star (default: on for single-night DECam searches since 2026-12-30, off for the others)")
    g.add_argument("--mid-start", action=argparse.BooleanOptionalAction, default=None,
                   help="try tracks that are on the detector at the MIDDLE of the sequence instead of at its first image: "
                        "also finds objects that come in later (default: on for single-night DECam searches since "
                        "2026-12-30, off for the others)")
    g.add_argument("--dot-check", action=argparse.BooleanOptionalAction, default=None,
                   help="reject leads without dark sky around them: stripes, edges, uneven sky (default: on for "
                        "single-night DECam searches since 2026-12-27, off for the others, where it is not tested)")
    g.add_argument("--clear-dot", action=argparse.BooleanOptionalAction, default=None,
                   help="a clear, strong dot with dark sky around it may pass with fewer images than normal or beside masked "
                        "pixels (default: on for single-night DECam searches since 2027-01-01, off for the others)")
    g.add_argument("--max-epochs", type=int, default=0)
    g.add_argument("--inject", type=int, default=0, help="inject N synthetic objects (recovery test)")
    g.add_argument("--inject-mag", type=float, nargs=2, default=[18.5, 22.5])
    g.add_argument("--inject-trailed", action="store_true",
                   help="fakes smeared along their motion during each exposure (use for fast searches)")
    g.add_argument("--inject-raw", action="store_true",
                   help="DECam: plant the fakes in the images before the night's median and star mask are made (slower "
                        "objects can get lost there; without this the test does not see it)")
    g.add_argument("--inject-anywhere", action="store_true",
                   help="fakes may also come onto the detector after the first image (without this they all start on it)")
    g.add_argument("--offline", action="store_true", help="cached images only (ZTF: don't contact IRSA; DECam: stop instead of downloading)")
    g.add_argument("--scramble", action="store_true", help="shuffle image order: false-positive calibration run")
    g.add_argument("--no-mpc-check", action="store_true", help="skip the automatic JPL/MPC identity check")
    g.add_argument("--seed", type=int, default=1)
    g.add_argument("--views", action="store_true",
                   help="also save pictures of what the search saw (runs/<run>/views/; about a minute; private)")


def cmd_orbit(a):
    """Orbit fit with Find_Orb (`fo`, built into the image) for one object's ADES PSV file(s)."""
    from . import orbit
    if not orbit.available():
        raise SystemExit("Find_Orb ('fo') not found: rebuild the image (docker compose build)")
    o = orbit.fit([Path(f).read_text() for f in a.files], save=a.save)
    if not o:
        raise SystemExit("Find_Orb produced no orbit")
    print(o["text"])
    print(f"-> {orbit.kind(o)}" + (" (poorly constrained)" if (o.get("U") or 0) >= 9 else ""))
    if a.save:
        print(f"Find_Orb output files -> {a.save}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="hunt")
    sub = p.add_subparsers(dest="cmd", required=True)

    q = sub.add_parser("plan")
    q.add_argument("--mode", choices=["tno", "mba"], default="tno")
    q.add_argument("--start", required=True, help="ISO date or JD")
    q.add_argument("--days", type=float, default=15)
    q.add_argument("--filter", default="zr")
    q.add_argument("--box", type=float, nargs=4, metavar=("RA1", "RA2", "DEC1", "DEC2"))
    q.add_argument("--min-epochs", type=int, default=12)
    q.add_argument("--min-nights", type=int, default=5)
    q.add_argument("--show", type=int, default=15)
    q.add_argument("--out")
    q.add_argument("--include-searched", action="store_true", help="don't skip units in the coverage ledger")
    q.set_defaults(func=cmd_plan)

    cv = sub.add_parser("coverage", help="sky map + summary of everything searched so far")
    cv.add_argument("--out", default="/data/coverage/coverage.png")
    cv.set_defaults(func=cmd_coverage)

    fu = sub.add_parser("decam-followup", help="look for a run's asteroid leads on the other nights, on whichever CCD "
                                               "they moved to (known asteroids as controls)")
    fu.add_argument("run")
    fu.add_argument("--nights", nargs="*")
    fu.add_argument("--days", type=int, default=2)
    fu.add_argument("--max-groups", type=int, default=6, help="at most this many (night, CCD) downloads")
    fu.add_argument("--max-exp", type=int, default=20, help="exposures per night and CCD (spread over the night)")
    fu.add_argument("--min-lh", type=float, default=0.0)
    fu.add_argument("--no-known", action="store_true", help="skip the known-asteroid controls")
    fu.set_defaults(func=cmd_decam_followup)
    af = sub.add_parser("decam-autofollow", help="automatic follow-up of runs' unknown leads: other nights +-3 d; "
                                                 "for leads found again also +-7 d, other filters, colours, MPC check")
    af.add_argument("runs", nargs="+")
    af.add_argument("--no-notify", action="store_true")
    af.set_defaults(func=cmd_decam_autofollow)
    fn = sub.add_parser("followup-next", help="FIFO follow-up worker: do the oldest item of the follow-up queue")
    fn.set_defaults(func=cmd_followup_next)
    fc = sub.add_parser("filter-check", help="look for unknown leads in the other colour filters of the same night")
    fc.add_argument("--offline", action="store_true", help="only images that are already on disk")
    fc.add_argument("--minutes", type=float, default=20, help="stop starting new pieces after this long")
    fc.add_argument("--list", action="store_true", help="only show what is left to do")
    fc.set_defaults(func=cmd_filter_check)
    fr = sub.add_parser("followup-recheck", help="MPC duplicate check again, at mid-exposure times, for the "
                        "other-night looks of named leads (run#id ...); reads only, never submits")
    fr.add_argument("members", nargs="+", help="run#id of each lead")
    fr.add_argument("--dry-run", action="store_true", help="count leads, looks and MPC requests; send nothing")
    fr.set_defaults(func=cmd_followup_recheck)

    fq = sub.add_parser("followup-queue", help="show the follow-up queue; --add RUN puts a run's follow-up at the end")
    fq.add_argument("--add", nargs="*", default=[])
    fq.set_defaults(func=cmd_followup_queue)

    ci = sub.add_parser("cfht-index", help="CFHT MegaCam: cache the CADC image metadata (one query per year)")
    ci.add_argument("years", nargs="*")
    ci.add_argument("--refresh", action="store_true", help="re-fetch the current and last year")
    ci.set_defaults(func=cmd_cfht_index)
    cs = sub.add_parser("cfht-sequences", help="CFHT MegaCam: single-night sequences from the cached index (offline)")
    cs.add_argument("--min-n", type=int, default=8)
    cs.add_argument("--top", type=int, default=25)
    cs.set_defaults(func=cmd_cfht_sequences)

    r = sub.add_parser("run")
    r.add_argument("--mode", choices=["tno", "mba"], default="tno")
    r.add_argument("--field", type=int, required=True)
    r.add_argument("--ccd", type=int, required=True)
    r.add_argument("--qid", type=int, required=True)
    r.add_argument("--start", required=True, help="ISO date or JD (MBA: the night's date, evening UT)")
    r.add_argument("--days", type=float, default=15)
    r.add_argument("--filter", default="zr")
    r.add_argument("--name")
    _search_opts(r)
    r.set_defaults(func=cmd_run)

    d = sub.add_parser("ades", help="nightly-stack astrometry + ADES PSV for candidates (never submits)")
    d.add_argument("run", help="run directory or name under /data/runs")
    d.add_argument("--ids", type=int, nargs="+", required=True)
    d.add_argument("--header", default="/work/config/ades_header.yaml")
    d.add_argument("--min-snr", type=float, default=5.0)
    d.add_argument("--segments", type=int, default=3, help="DECam single night: positions per night")
    d.add_argument("--rms-floor", type=float, default=0.05,
                   help="minimum position uncertainty in arcsec (use ~0.15 for faint, S/N < 10 detections)")
    d.add_argument("--trksub", help="tracklet id to use (same value for the nights of one linked object)")
    d.add_argument("--horizons", help="compare with a known object (Horizons id) to check astrometric accuracy")
    d.set_defaults(func=cmd_ades)

    rv = sub.add_parser("revet", help="re-apply the cuts to a finished run from its saved search results (no re-search)")
    rv.add_argument("run")
    rv.add_argument("--lh-min", type=float)
    rv.add_argument("--lh-report", type=float)
    rv.add_argument("--max-report", type=int)
    rv.add_argument("--dot-check", action=argparse.BooleanOptionalAction, default=None,
                    help="also reject leads that are no dot (default: as the run was made)")
    rv.add_argument("--views", action="store_true", help="also save pictures of what the search saw")
    rv.set_defaults(func=cmd_revet)

    dp = sub.add_parser("decam-pointings", help="DECam: pointings with many exposures on one night (one small query)")
    dp.add_argument("--night", required=True, help="caldat YYYY-MM-DD (local date at the start of the night)")
    dp.add_argument("--proposal")
    dp.add_argument("--min-n", type=int, default=10)
    dp.set_defaults(func=cmd_decam_pointings)

    dr = sub.add_parser("decam-run", help="DECam: search one CCD of one night's sequence")
    dr.add_argument("--night", required=True)
    dr.add_argument("--ra", type=float, required=True)
    dr.add_argument("--dec", type=float, required=True)
    dr.add_argument("--ccd", type=int, default=28, help="CCDNUM (28 = S4, near the centre)")
    dr.add_argument("--proposal")
    dr.add_argument("--name")
    dr.add_argument("--exposures", help="image list to use (a run's exposures.json) instead of asking the archive")
    dr.add_argument("--vmin-arcsec-h", type=float, default=1.0,
                    help="slower objects are (partly) absorbed by the nightly median; 1\"/h ~ beyond 150 AU at opposition")
    dr.add_argument("--vmax-arcsec-h", type=float, default=6.0, help="6\"/h covers TNOs and slow Centaurs")
    dr.add_argument("--max-exposures", type=int, default=0)
    dr.add_argument("--max-epochs-decam", type=int, default=40, help="consecutive exposures are grouped to this many epochs")
    dr.add_argument("--prototype", action="store_true",
                    help="new search kind being validated: write the run ARCHIVED (not on the site, not followed up)")
    _search_opts(dr)
    dr.set_defaults(func=cmd_decam_run)

    cr = sub.add_parser("cfht-run", help="CFHT MegaCam: search one CCD of one night's sequence (from cfht-sequences)")
    cr.add_argument("--night", required=True)
    cr.add_argument("--ra", type=float, required=True)
    cr.add_argument("--dec", type=float, required=True)
    cr.add_argument("--ccd", type=int, default=13, help="MegaCam ccd00-ccd39 (13: near the centre)")
    cr.add_argument("--name")
    cr.add_argument("--vmin-arcsec-h", type=float, default=1.0)
    cr.add_argument("--vmax-arcsec-h", type=float, default=6.0)
    cr.add_argument("--max-exposures", type=int, default=0)
    cr.add_argument("--max-epochs-decam", type=int, default=40, help="consecutive exposures are grouped to this many epochs")
    _search_opts(cr)
    cr.set_defaults(func=cmd_cfht_run)

    dpl = sub.add_parser("decam-plan", help="DECam: plan of single-night sequences (no archive request)")
    dpl.add_argument("--sequences", default=str(SEQUENCES))
    dpl.add_argument("--min-n", type=int, default=30, help="minimum exposures in the night's sequence")
    dpl.add_argument("--max-beta", type=float, default=15.0, help="max |ecliptic latitude| (deg)")
    dpl.add_argument("--min-gal-b", type=float, default=15.0, help="min |galactic latitude| (deg): skip crowded fields")
    dpl.add_argument("--years", type=int, nargs="*")
    dpl.add_argument("--proposal")
    dpl.add_argument("--out")
    dpl.set_defaults(func=cmd_decam_plan)

    db = sub.add_parser("decam-batch", help="DECam: run (sequence x CCD) units of a plan, resumable")
    dn = sub.add_parser("decam-night", help="DECam: one night, several CCDs, both speed ranges (work-server unit)")
    dn.add_argument("--night", required=True)
    dn.add_argument("--ra", type=float, required=True)
    dn.add_argument("--dec", type=float, required=True)
    dn.add_argument("--proposal")
    dn.add_argument("--ccds", default="28")
    dn.add_argument("--modes", default="tno,mba")
    dn.add_argument("--suffix", default="", help="appended to every run name (tests)")
    dn.add_argument("--prototype", action="store_true", help="write the runs ARCHIVED (tests)")
    dn.add_argument("--redo", action="store_true", help="search again even where a finished run exists")
    dn.add_argument("--vmin-arcsec-h", type=float, default=1.0)
    dn.add_argument("--vmax-arcsec-h", type=float, default=6.0)
    dn.add_argument("--mba-vmin", type=float, default=6.0)
    dn.add_argument("--mba-vmax", type=float, default=60.0)
    dn.add_argument("--mba-max-exposures", type=int, default=40)
    dn.add_argument("--max-epochs-decam", type=int, default=40)
    _search_opts(dn)
    dn.set_defaults(func=cmd_decam_night)

    db.add_argument("plan")
    db.add_argument("--top", type=int, default=1, help="first N sequences of the plan")
    db.add_argument("--ccds", default="28", help="'all', or e.g. '28,35' or '25-36' (dead CCDs are skipped)")
    db.add_argument("--modes", default="tno,mba", help="tno (1-6\"/h, ~1.5 min per CCD) and/or mba (6-60\"/h, ~2-4 min)")
    db.add_argument("--no-link", action="store_true", help="don't link candidates across nights at the end")
    db.add_argument("--vmin-arcsec-h", type=float, default=1.0)
    db.add_argument("--vmax-arcsec-h", type=float, default=6.0)
    db.add_argument("--mba-vmin", type=float, default=6.0)
    db.add_argument("--mba-vmax", type=float, default=60.0)
    db.add_argument("--mba-max-exposures", type=int, default=40)
    db.add_argument("--max-epochs-decam", type=int, default=40)
    _search_opts(db)
    db.set_defaults(func=cmd_decam_batch)

    lk = sub.add_parser("link", help="link candidates of different nights (same object seen again)")
    lk.add_argument("runs", nargs="*", help="run names (default: every real DECam run)")
    lk.add_argument("--lh-low", type=float, default=8.0, help="below-cut tracks with lh >= this may complete a link")
    lk.add_argument("--max-gap-slow", type=float, default=10.0, help="max days between nights, rates <= 6\"/h")
    lk.add_argument("--max-gap-fast", type=float, default=3.0, help="max days between nights, faster movers")
    lk.add_argument("--out")
    lk.set_defaults(func=cmd_link)

    rc = sub.add_parser("decam-recover", help="DECam: look for a run's candidates on other nights (forced stack)")
    rc.add_argument("run")
    rc.add_argument("--ids", type=int, nargs="*", help="candidate ids (default: all passing + known)")
    rc.add_argument("--nights", nargs="*", help="caldat YYYY-MM-DD (default: +-DAYS around the run's night)")
    rc.add_argument("--days", type=int, default=2)
    rc.add_argument("--ccd", type=int)
    rc.add_argument("--filters", nargs="*", help="also look in these filters (e.g. r i), on the discovery night "
                    "and the --nights given; colour + independent detection")
    rc.add_argument("--max-exp", type=int, help="at most this many exposures per night and filter, spread in "
                    "time (limits downloads)")
    rc.add_argument("--out", help="result file name in the run directory (default: recovery.ecsv, or "
                    "recovery_filters.ecsv when only other filters are looked at)")
    rc.set_defaults(func=cmd_decam_recover)

    pc = sub.add_parser("photcal", help="PS1 zero-point check of finished DECam runs (run.json photcal + flag)")
    pc.add_argument("runs", nargs="+")
    pc.set_defaults(func=cmd_photcal)
    vw = sub.add_parser("views", help="pictures of what the search saw for finished DECam runs (cached images "
                                       "only, never downloads; private dashboard only)")
    vw.add_argument("runs", nargs="+")
    vw.set_defaults(func=cmd_views)
    ci = sub.add_parser("colour-image", help="colour picture + calibrated colours of a recovered object "
                        "(needs a decam-recover --filters g r i --out recovery_colours.ecsv result)")
    ci.add_argument("run")
    ci.add_argument("id", type=int)
    ci.add_argument("--night", help="default: the run's night")
    ci.add_argument("--table", default="recovery_colours.ecsv")
    ci.add_argument("--max-exp", type=int, default=30)
    ci.set_defaults(func=cmd_colour_image)
    mc = sub.add_parser("mpc-check", help="JPL catalogue + MPC published-observation check of a run's candidates")
    mc.add_argument("runs", nargs="*")
    mc.add_argument("--next", action="store_true", help="the next small batch of leads without an answer from both "
                    "services (hunt/idcheck.py; queued by the notify tick)")
    mc.add_argument("--ids", type=int, nargs="+", help="check only these candidates (one run; also beyond the "
                    "strongest 200); every other row stays as it is")
    mc.set_defaults(func=cmd_mpc_check)

    ex = sub.add_parser("export-site", help="read-only static copy of the results (for a public web server)")
    ex.add_argument("--out", default="/data/site")
    ex.set_defaults(func=lambda a: __import__("hunt.export", fromlist=["export"]).export(a.out))

    __import__("hunt.again", fromlist=["add_parser"]).add_parser(sub)
    __import__("hunt.multinight", fromlist=["add_parser"]).add_parser(sub, _search_opts)

    sp = sub.add_parser("status-page", help="write the public status page now (site/status.html + status.json); "
                        "the notify timer does this every 5 minutes")
    sp.add_argument("--print", action="store_true", help="also print the snapshot (allow-listed fields only)")
    sp.set_defaults(func=cmd_status_page)

    al = sub.add_parser("ades-link", help="ADES draft + orbit for one linked object (all its nights; never submits)")
    al.add_argument("members", nargs="+", help="run#id of each night")
    al.add_argument("--trksub")
    al.add_argument("--min-snr", type=float, default=5.0)
    al.add_argument("--segments", type=int, default=3)
    al.add_argument("--rms-floor", type=float, default=0.15)
    al.add_argument("--even-if-identified", action="store_true",
                    help="draft even if a member was identified (KNOWN/REPORTED) after linking")
    al.add_argument("--expect-generations", nargs="+", metavar="GEN",
                    help="(autopilot) each member's candidate-list fingerprint when it was linked: no draft if a "
                         "run was searched again since")
    al.set_defaults(func=cmd_ades_link)

    ob = sub.add_parser("orbit", help="orbit fit with Find_Orb for one object's ADES PSV file(s) (nights of one link)")
    ob.add_argument("files", nargs="+")
    ob.add_argument("--save", help="folder to keep Find_Orb's output files in")
    ob.set_defaults(func=cmd_orbit)

    ap = sub.add_parser("autopilot", help="keep searching TNO-friendly multi-night fields (daily budget; host timer)")
    ap.add_argument("action", choices=["tick", "status", "dry", "notify"],
                    help="tick = one step (timer); dry = tick without queueing; notify = notifications only")
    ap.set_defaults(func=lambda a: (lambda A: A.status() if a.action == "status" else A.notify_tick()
                                    if a.action == "notify" else A.tick(dry=a.action == "dry"))(
        __import__("hunt.autopilot", fromlist=["tick"])))

    fl = sub.add_parser("flags", help="(re)compute the sanity flags of runs (default: all runs); local files only")
    fl.add_argument("runs", nargs="*")
    fl.set_defaults(func=cmd_flags)

    b = sub.add_parser("batch")
    b.add_argument("plan")
    b.add_argument("--top", type=int, default=5)
    b.add_argument("--mode", default="tno")
    b.add_argument("--filter", default="zr")
    _search_opts(b)
    b.set_defaults(func=cmd_batch)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    sys.exit(main())
