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
