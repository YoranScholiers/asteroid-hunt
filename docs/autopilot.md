# Autopilot

`python -m hunt autopilot tick`, run hourly by a host systemd timer (`deploy/systemd/`), keeps a DECam TNO search
going without supervision:

- ranks fields from the cached list of DECam sequences: several nights within a few days, close to the ecliptic,
  away from the Milky Way, many exposures, red filters first (`/data/plans/autopilot_tno.ecsv`);
- queues whole fields on the dashboard's job queue, within a daily budget of nights (default 3) so the archive is
  never pushed hard;
- retries a failed identity check once, pauses a day when the archive is down, and skips units that failed twice;
- optionally sends a phone notification (ntfy) when an unknown object is linked over more than one night.

Settings live in `/data/autopilot/config.json` (`enabled`, `nights_per_day`, `ccds`, `ntfy_url`, `ntfy_token`, ...).
`autopilot status` shows the ranking and the budget; `autopilot dry` does a tick without queueing anything.

## Idle work (validation tests on saved images)

`hunt/idle.py`. The GPU is often free while the archive is slow or the day's budget of new nights is used. The
notify tick (every 5 minutes) then starts ONE validation test on images that are already on disk:

- **false-alarm test**: the same search with the image times shuffled (`--scramble`); every lead that still passes
  is a false alarm. Shown on the site's Testing page ("Scrambled time order").
- **depth test**: 300 fake moving objects added (`--inject 300`, magnitudes from the night's single-image depth
  -0.5 to +2.5, the protocol of the ordinary-night tests); `scripts/injection_summary.py` is rerun afterwards, so
  the Testing page's depth table updates.

Tasks: every non-archived DECam search with standard settings that has no such test yet (same night, CCD and speed
range), runs with the most leads first, all false-alarm tests before depth tests. Each runs as
`decam-run ... --offline`, which stops instead of downloading, and is only started if all its images and the
image list are cached. Rules: one at a time; only when no other job waits, a lane is free and the GPU lock is free;
at most `idle_per_day` (config, default 48) a day; `idle_work: false` turns it off; a task that fails twice is
skipped. Labels start with `[autopilot] [idle]`; the autopilot's hourly tick does not count idle jobs as busy.

### Prototype search kinds (validated on cached images first)

Before the tests above, the idle list runs two new search kinds on every cached night. Their runs are written
ARCHIVED (`decam-run --prototype`, and always for `decam-multinight`): not on the site, not followed up, no MPC
check, until they are validated:

- **Fast movers** (40-150"/h, e.g. near-Earth asteroids): `decam-run --vmin-arcsec-h 40 --vmax-arcsec-h 150`
  (4x4 binned coarse search, ~590k velocities, ~9 min per CCD), each with a false-alarm test and a depth test with
  TRAILED fakes (`--inject-trailed`: a fake is smeared along its motion during each exposure; at 150"/h a 120-s
  image trails 5"). First field (DEEP 2022-08-23 c28): 50% of trailed fakes pass at ~25.3, 0 false alarms. The
  PSF-shape cuts rejected part of the trailed fakes (found 83% vs passed 61% at 25.0-25.5). Since 2026-12-15 the
  shape check also compares with the PSF smeared along the track's own motion during one exposure (`vet.trail_corr`,
  column `trail_px`): re-vetted on 3 fast-mover fields, passed fakes rose by 2-10 points per magnitude bin (DEEP
  25.0-25.5: 61% -> 69%; 2019-08-31 c28: now every found fake passes), scrambled false alarms 0/7/6 -> 0/7/7, real
  runs 22/40 -> 22/42 passing; asteroid-speed runs unchanged (DEEP c28 depth, known 3/3, 0 false alarms; 2019-09-01).
  What is left is the search itself: it scores a point-source PSF, so a faint streak loses S/N before vetting. The point-source depth of the 6-60"/h search also ignores trailing (2" at 60"/h).
- **Multi-night distant objects** (`decam-multinight RUN1 RUN2 ...`, `hunt/multinight.py`): the cached images of
  single-night TNO runs of one field and CCD within 4 days, aligned to one grid, each night differenced against its
  own median, all epochs (20 per night) in one stack, searched in `tno` mode (parallax correction at trial
  distances, then a linear search). 2019-08-31 + 09-01 c28: Nereid found at lh 2356 (single nights 323 and 2266:
  as expected for the combined S/N); depth m50 ~25.2 vs 24.5 / 25.0 single nights; scrambled 5 false alarms (lh <=
  12.4) vs 6 unknown leads, one at lh 22 (near the CCD edge in a bad-background night: unconvincing).
  2025-10-11 + 10-13 c28 (VR): with 100 fakes, m50 ~26.6 vs 26.1 / 26.2 single nights (+0.4, about the sqrt(2)
  expected); the first test with 300 fakes showed no gain (too many fakes crowd one CCD). 0 false alarms.
  2019-07-06/07/08 c28: the search hits its result cap (2,000,000 raw) even with 100 fakes, so its depth (~23.3) is
  not valid: noisy nights flood the raw list. Needs a per-night weight or rejecting bad nights before stacking.
