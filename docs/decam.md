# DECam (NOIRLab Astro Data Archive)

Public DECam images (4 m Blanco telescope, CTIO, MPC station W84) from the NOIRLab Astro Data Archive. Many programs
(DEEP and others) took 100+ exposures of one field in a single night: about 4 magnitudes deeper than ZTF, in one night.

## How it works

Everything is one CCD of one night (one *unit*):
1. `find_exposures`: one cached metadata query per night (and proposal). Images still under the proprietary period
   (release date in the future) are never requested.
2. `fetch`: one CCD per exposure (`retrieve/<md5>/?hdus=0,<ccd>`, ~5 MB) plus the mask file. Polite by design:
   2 connections (up to 5 with the shared download permit, `hunt/budget.py`), ≥ 1 s between requests, backoff 20/40/80/160 s on errors, and a stop (`ArchiveDown`,
   batch exit code 3) after 5 failures in a row. Everything is cached under `/data/decam/cache`; re-runs and
   revets download nothing. The archive is slow (~10–25 s per CCD request on their side), so downloads are the
   bottleneck: ~15 min for a 115-exposure CCD.
3. `load_sequence`: sky-subtract, scale to ZP 26, reproject onto one CCD grid; the night's median is the template.
   Stars and galaxies found in the median are masked (15–20% of a CCD). CP mask value 7 ("transient") is kept:
   it flags exactly the moving objects. Each difference epoch then gets a smooth 64-px background fit
   (`BKG_MESH`); the log reports the residuals on 64-px scales before/after (1 = pure noise).
   - **Exposures without MAGZERO** (the CP calibration failed, e.g. in cloud; half of some 2013 nights) are not
     dropped: they are registered to a template of the calibrated exposures with an affine star fit (their WCS
     is not star-fitted either: SCAMPNUM missing) and put on the flux scale with the stars (aperture ratios).
     Dropped only if the fit is worse than 0.3 px or the zero point is > 1.5 mag below the median.
     Tested by distorting calibrated DEEP frames: 14.6 px shift + rotation corrected to < 0.07 px, zero points
     to 0.04 mag rms.
   - **Cloud check** (`--cloud-check`, 2026-12-21, being A/B tested, off by default; `hunt/clouds.py`): besides the
     noisiest 20%, exposures that look cloudy compared with the rest of the night are left out: starlight lost
     (> 0.3 mag) or most stars missing, or two weaker signs (some light lost, stars missing, bright sky, patchy sky). A
     clear night loses none. The noisiest go first, as long as they hold at most 5% of the night's signal together.
     Nights with only a few cloudy exposures (less than a third) are not touched. `run.json` `cleaning` records it with the version of the rules.
     A/B (version 3, 2026-12-22; 21 asteroid-speed searches on 4 cloudy nights, same fakes both ways): scrambled false
     alarms 37 -> 16; fakes found only without / only with it 172 / 381; every expected known asteroid found by v3
     (one search had no working lookup). But not
     on every night: 2019-07-08 gains ~0.3 mag and 2013-08-06 a little, 2019-07-06 is even, 2019-07-07 loses (52 / 15).
     An object that needs many images can also fall below the minimum number of images. So it stays off by default.
     `scripts/cloud_ab.py` shows which cached exposures look cloudy and compares searches with and without it.
4. Search in single-night mode (velocity annulus in ″/h), vetting as for ZTF plus DECam-specific rules:
   - **mask rule**: tracks that pass near masks in > 25% of epochs must also show the source at S/N ≥ 5 in ≥ 5
     epochs away from masks (DECam masks so much that a fixed limit rejected real objects);
   - **aliases**: a weaker track that runs within 6 px of a much stronger one in ≥ 25% of epochs is marked `DUP`.
   - **clear dot** (`vet.clear_dot`, default since 2027-01-01, `--no-clear-dot` = off; single DECam nights only): a track rejected only because it has few usable images or runs beside a blanked-out star passes after all when it is a strong, round dot with dark sky around it.
   - **dot check** (`vet.beside_light`, default since 2026-12-27, `--no-dot-check` = off; not for CFHT and multi-night searches, where it is untested): a dot has dark sky around it. The
     light in 12 spots around the lead (3.5 PSF sigmas out, beyond the ends of a streak) is measured like the lead
     itself; the second brightest may have at most half of the lead's light. Column `beside` in `candidates.ecsv` is
     always written (~0 = dot, ~1 = stripe, edge, uneven sky; nan = can't tell); run.json `settings.dot_check` says whether it was a cut. Reason:
     on 2019-07-05 thick clouds left stripes of sky light along the detector edges, and tracks along them passed every
     other cut (CCD 27: 713 leads, with the check 20). Tests (`scripts/dot_ab.py`, no network, writes only
     /data/validation/dot_check.ecsv): 12 depth tests on other nights keep 1642 of 1643 fakes; on the cloudy night itself
     172 of 178 (the six lie on a stripe). Leads of 20 ordinary searches 1621 -> 230, nearly all from that night.
     2019-07-05 CCD 28: leads 149 -> 23, scrambled false alarms 79 -> 11, expected known asteroids 5/5. The cloud check
     (version 3) on the same images: 149 -> 9, 79 -> 2, 5/5, fakes 178 -> 171.

## Commands

```bash
python -m hunt decam-plan                                   # plan from the cached sequence list (no archive request)
python -m hunt decam-batch /data/plans/decam_n30_b15.ecsv --top 1 --ccds 28     # resumable, like batch
python -m hunt decam-run --night 2022-08-23 --ra 357.5 --dec -2.7 --proposal 2019A-0337 --ccd 28   # one unit
python -m hunt link                                         # link candidates across nights
python -m hunt decam-recover <run> --nights 2022-08-21 2022-08-22   # forced search on other nights
python -m hunt ades <run> --ids 4 [--horizons <id>]         # DECam: 3 positions per night (--segments)
python -m hunt mpc-check <run> [<run> ...]                  # JPL catalogue + MPC published observations
```

`decam-batch` runs `tno` (1–6″/h, all exposures grouped to ≤ 40 epochs, ~30 s GPU per CCD) and `mba` (6–60″/h,
40 exposures without grouping to avoid trailing, ~2 min per CCD with the 4×4 binned coarse search) per unit; the next unit downloads while the
current one is on the GPU. A full DECam field (59 working CCDs) is ~36 GB and ~15 h of downloads per night: start
with a few CCDs (`--ccds 25-36`), and tell NOIRLab before large campaigns.

## Calibration

Field: DEEP, 2022-08-23, RA 357.5 Dec −2.7, VR, 115 × 120 s, seeing 1.2″.

| | asteroids (CCD 28, 40 exposures, 10–60″/h) | TNOs (1–6″/h, 115 exposures → 40 epochs) |
|---|---|---|
| known objects recovered | 3/3 expected (+ 2022 QD95, partly on the CCD) | 3/3: 2019 QE112 (V 23.8), QY110 (24.9), QV110 (25.5) |
| 50% injection completeness | ~26.1 mag (94–100% to 25.5, 83% at 25.5–26.0) with 4×4 coarse binning; ~25.9 with 2×2 | ~26.6 mag (90–100% to 26.5); ~26.2 before the refine limit became adaptive |
| false positives (scrambled order) | 0 (both binnings, with and without the background fit) | 0, 0, 0 (3 seeds); 0 with the background fit |
| time per CCD (stack + search) | ~28 s + ~100 s with 4×4 (was 65 s + 1700 s) | ~65 s + ~30 s (was 170 s + 25 s) |

### Ordinary nights (2026-12-14)

The same tests on the 10 non-DEEP nights (CCD 28, both speed ranges, 300 fakes each; outputs in
`$DATA_DIR/validation/`, scripts in `scripts/`):

- **Depth.** The 50% injection depth is the single-image depth (`maglim_median`) **+1.12 mag** for asteroid
  searches (scatter 0.17, n = 10) and **+1.15 mag** for TNO searches (scatter 0.28). DEEP fits the same rule.
  Bright fakes are found 94–100% of the time on clean nights. Busy or cloudy nights find fewer: 2019-07-06/08 78–87%,
  and 2013-08-06 (Neptune and clouds) 65–69%.
- **Astrometry** (`scripts/validate_known_astrometry.py`): known objects measured like a new find (3 segments per
  night) and compared with JPL Horizons. 107 positions of 38 objects: median offset **0.10″**, 90% within 0.23″,
  mean −0.07″ in RA·cosDec and +0.03″ in Dec. At S/N < 10 the reported errors match the scatter (χ ≈ 1). At high S/N
  the scatter (~0.1″, which includes the objects' own orbit uncertainty) is much larger than the formal error. That
  is why ADES drafts use `--rms-floor 0.15`.
- **TNO direction test** (`scripts/tno_direction_check.py`): at 20–200 AU the apparent motion must point in a narrow
  range set mostly by Earth's reflex motion. Known objects: 21/21 possible. Scrambled false alarms: 1/7 possible.
  Unknown real leads: 24/77 possible. So about two thirds of the slow leads cannot be distant objects. The test is
  not yet a cut in the pipeline.

## Search limits

The coarse search keeps up to 2 M results (paged, sorted by likelihood) and refines up to
10 × `--n-refine` (30,000) distinct tracks. A run that still hits a limit logs a `WARNING` and records it in
`run.json` (`search_caps`): in such a field faint objects can be lost. Seen in a cloudy DECaLS night with
Neptune on the CCD (2013-08-06, RA 336.4, CCD 28): there the old fixed limits (400k / 3000) were full, and 8 of 9
"passing" TNO candidates were background residuals that vanished with the background fit (the scrambled
test cannot catch those: it destroys motion, not structure in the images).

## Notes

4×4 vs 2×2 on the real CCD 28 asteroid run (`decam_c28_mba_bin4` vs `…_c28_mba`): the same 18 unknown/reported
tracks and 3/3 known objects with identical lh (refinement is at native resolution either way). 2×2 was slightly
*less* complete in the injection test because bright fakes filled its 400k coarse-result cap.

Astrometry: `ades … --ids 1 --horizons "2007 TO274"` gives O−C −0.055″ (RA·cosDec) and +0.006″ (Dec), scatter
0.01″, over 3 segment positions at S/N 96–124. Recovery on another night: 2019 QE112 found on 2022-08-21 with
3 exposures at S/N 15.0 (expected 16.4, flux ratio 1.00, 3.4″ from the linear prediction over 2.1 days).

Magnitudes are on the pipeline scale, ~0.3 mag fainter than catalogue V. Scrambling cannot imitate slow, smooth
artefacts (e.g. residuals that drift with refraction during the night), so for TNO speeds it is a lower bound:
faint single-night TNO candidates need `decam-recover` on another night or a cross-night `link`.

## Sanity flags

(`hunt/sanity.py`, automatic after every search and identity check; `flags [runs]` recomputes,
also for old runs). Plain-language warnings in `run.json["flags"]`, shown on the dashboard (run list column
"checks", "Checks" box on the run page): search limit reached, unclean background (> 3x noise on 64 px), many
exposures unusable, few epochs, expected known objects missed, more unknown candidates than expected per CCD /
quadrant (heuristic: DECam > 5 at TNO speeds, > 40 at asteroid speeds; ZTF > 3 / > 15), candidates moving in
directions unlike the known asteroids in the field, pile-up at the edge of the speed range, identity check
missing or failed. Flags never change candidates; they say where to look before trusting a run.
`decam-batch` also runs `link` over all DECam runs at the end (`--no-link` to skip).

## Public read-only site

(`python -m hunt export-site`, automatic at the end of every `decam-batch`): JSON data + candidate images +
a few pages that draw the data in the browser (`hunt/site_app.js`), in `/data/site` (host: `$DATA_DIR/site`).
Still plain files on a static web server: no server code. Leaves out the
positions/times/directions of unconfirmed candidates (so nobody can report them first), review notes, logs,
settings and archived runs. A user systemd timer (`asteroid-site-sync.timer` -> `scripts/sync_site.sh`)
copies it every 10 min to a network share, only when that share is mounted; a small nginx container behind a
TLS reverse proxy serves it (templates in `deploy/`). The live dashboard stays on 127.0.0.1.

Data (2026-12-14): `data/site.json` (finds, totals, nights, multi-night objects), `data/leads.json` (every lead:
brightness, speed, score, status; never a position or time), `data/nights/<night>.json`, `data/objects/<key>-<id>.json`.
Runs appear under a salted key (salt in `/data/autopilot/site_salt`, not published), never by name: run names hold
the field centre. Before writing, `export.leaks()` checks every text file for the RA and Dec of each unconfirmed lead
(4 decimals) and for run names, and refuses the whole export if it finds one (the web copy keeps the last good
version). Only files whose content changed are rewritten, so the sync copies little. Tests: `tests/test_export.py`.

Pages: Results (finds, totals, a sortable table of nights, and every lead with search, status/night filters and
sorting; the filters are kept in the address so a view can be shared), `night.html?d=<night>` (each search with its
known objects and lead thumbnails), `object.html?k=<key>&id=<id>` (every sighting of one lead; every lead has one),
Method and Testing (injection depth, scrambled runs, TNO direction test from
`$DATA_DIR/validation/`). Reruns of the same night, detector and speed range show only the newest run.
Status page (`status.html` + `status.json`): rewritten every 5 minutes by the notify timer (`autopilot notify`,
or by hand: `python -m hunt status-page --print`) and copied by the same sync. It shows what is running (what kind
of job, its current step such as "downloading images", image progress, minutes), the waiting jobs, the last finished
ones, the follow-up list and the autopilot. Privacy: `hunt/status.py` builds it from an allow-list of fields only;
log lines are matched against fixed patterns and only our own step names and plain numbers come out. Job labels,
arguments (except a `--night` date), run names, paths, host names and config values are never copied, and a test
(`tests/test_status.py`) feeds it a log full of positions and paths to check that none of them appear. A tiny inline
script only shows times in the reader's time zone, says how old the snapshot is and reloads every 2 minutes.
`status.json` has an `updated` time and an `ok` field for an uptime monitor.

The "Finds" section is written by hand in `$DATA_DIR/finds.json`; never put positions in it:

```json
[{"title": "Main-belt asteroid, about 360 m", "text": "Seen on two nights ...",
  "status": "reported", "status_text": "Reported to the Minor Planet Center · 12 Dec 2026 · awaiting review",
  "image": {"run": "decam_2019-08-31_348.7_-6.0_c28_mba", "id": 118}}]
```

`status` is `reported`, `confirmed`, `candidate` or `dropped`. It sets the opening sentence and the colour.

## Identity checks

(`mpc-check`, automatic after every real search with passing candidates; 2 small queries,
nothing is submitted, no personal data sent):
- **JPL Small-Body Identification API** (`sb_ident`, two-pass = numerically integrated positions) lists every
  catalogued object (JPL SBDB, i.e. the MPC's numbered and unnumbered orbits, updated daily) in the field at the
  run's mid time from the run's station. A candidate within 15″ with matching motion becomes `KNOWN`; 15–60″ is
  shown as "possible" without changing the status. MPChecker itself has no API (its form refuses scripts); this
  is the scriptable equivalent and catches objects SkyBoT misses (e.g. 2022 QM186 in the test field).
- **MPC Check Near-Duplicates API** (`/api/cnd`): every epoch position as an obs80 record against all published
  MPC observations (≤ 60 s, ≤ 5″). A match means someone already reported detections from the same exposures
  (often the survey team, under their own tracklet IDs): status `REPORTED`.
- In the test field this turned 4 of the 18 "unknown" asteroid candidates into 1 catalogued object + 3 already
  reported; 14 remain unknown to both services. Known objects matched at 0.1–5″.

- **SkyBoT fallback:** when SkyBoT fails (it errors server-side for some epochs, e.g. October 2025), the
  known-object list for the completeness check and the KNOWN labels comes from JPL `sb_ident` instead
  (`vet.known_from_jpl`, same cache as `mpc-check`). Only if both fail are candidates marked UNCHECKED.
- **SkyBoT's speeds** leave out the Earth's rotation (up to ~2″/h). Since 2026-12-29 we add it ourselves; before that,
  asteroids slower than about 6″/h could be found without getting their name.

## Recovery on other nights

(`decam-recover`): stacks the other night's exposures (even 2–6 are enough) along each candidate's
predicted path, differenced against the discovery night's median, over a box that allows for rate errors and
curvature. Verdicts compare the peak with the same statistic at 200 random places on the CCD ("control 99%").

