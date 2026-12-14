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
at most `idle_per_day` (config, default 12) a day; `idle_work: false` turns it off; a task that fails twice is
skipped. Labels start with `[autopilot] [idle]`; the autopilot's hourly tick does not count idle jobs as busy.
