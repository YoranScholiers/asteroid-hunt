# The `hunt` package: pipeline and commands

`hunt/` is mounted into the container, so code changes need no rebuild. Run it with
`docker compose run --rm kbmod python -m hunt <command>`.

```bash
# 1. Plan: rank ZTF quadrants with many epochs near opposition (queries IRSA, about 1 min)
python -m hunt plan --mode tno --start 2021-03-20 --days 15          # -> /data/plans/*.ecsv
python -m hunt plan --mode mba --start 2021-03-20 --days 3 --min-epochs 8   # single-night units

# 2. Run one unit, or the top N of a plan (downloads for the next unit run while the GPU searches)
python -m hunt run --mode tno --field 626 --ccd 2 --qid 1 --start 2021-03-20 --days 16
python -m hunt batch /data/plans/<plan>.ecsv --top 10
#   resumable: finished units are listed in <plan>.done and skipped; failed units go to <plan>.failed
#   and are retried on the next invocation. If IRSA goes down the batch stops (exit code 3) without
#   marking anything; run the same command again later. Online runs never fall back to a partial
#   cache, and a unit with < 90% of its images downloaded is aborted rather than searched.

# Re-apply cuts to a finished run without searching again (about 1 min, uses search_results.npz)
python -m hunt revet <run-name> --lh-min 9

# 3. Calibration runs
python -m hunt run ... --inject 200 --inject-mag 19 23     # recovery vs magnitude (depth)
python -m hunt run ... --scramble                         # shuffled times -> false-positive rate

# 4. Astrometry + ADES file for chosen candidates (never submits)
python -m hunt ades <run-name> --ids 3 7 [--horizons <id>]   # --horizons: accuracy check vs a known object
```

Output for each run goes to `$DATA_DIR/runs/<name>/`: `index.html` (browse this),
`candidates.ecsv`, `cands/NNNN.png` (stamps), `cands/NNNN_astrometry.csv`, `log.txt`, `run.json`
(settings, timings, known objects recovered), `images.ecsv`, plus `injection.ecsv` and `ades/` when used.

## Pipeline stages

| Stage | What it does | Optimisation |
|---|---|---|
| plan | IRSA region query, groups images into quadrant×window units, ranks them by depth gain | one query per sky region instead of one per position |
| fetch | full-quadrant difference images (7.7 MB) and empirical PSFs | parallel (3 connections, backoff for IRSA's 503s), cached in `/data/ztf`; metadata queries cached too; batch prefetches the next unit |
| stack | reproject to a common grid, zero point 26, noise, mask residuals that recur at the same pixel (stars, bad columns) | 12 processes in parallel; `stack.reproject_bilinear` evaluates the WCS on a 32 px grid and spline-interpolates the mapping (≤ 1e-4 px error, checked per image, exact fallback): ~10–15× faster than `reproject_interp`, same pixels |
| search (TNO) | parallax correction for a **grid of distances** spaced so leftover curvature is ≤ tol/2; own motion limited to 1.6× the circular orbital rate | correction done as a per-epoch shift (one reprojection total); **2×2 binned coarse KBMOD search**; velocity region is a disc plus a 1-D drift ("stadium"), not a big disc |
| search (MBA) | single night, no parallax, 100–1500 px/day | the short time span allows a coarse velocity grid; DECam asteroid rates use a **4×4 binned** coarse search (`--coarse-bin`, cost ∝ 1/bin⁴) |
| refine | the best ~3000 coarse candidates per distance are re-scored at full resolution with the empirical PSF and KBMOD-style sigma-G clipping | torch on the GPU |
| dedupe | track-overlap suppression: a duplicate is within 4 px of a stronger track in ≥30% of epochs | GPU; stops bright objects flooding the results |
| vet | PSF shape, flux consistency, mean/median coadd, **split-half test**, SkyBoT known-object match | single-mosaic plots |

Each epoch also has a 10 px margin masked along its data edge, because difference images are noisy there.
