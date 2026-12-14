# Deployment templates

- `systemd/`: host user units (copy to `~/.config/systemd/user/`, adjust paths; `%h` = home directory):
  the autopilot tick (hourly), notifications (`autopilot notify`, every 5 min: finished jobs with a short summary,
  new multi-night objects, via ntfy) and the site sync (`scripts/sync_site.sh`, every 10 min; set `SITE_DEST` in `.env`).
- `site/`: serving the read-only public site (`python -m hunt export-site`) with nginx in Docker
  (`compose.yaml` + `site.conf`), plus an example Caddy block for TLS in front of it.

Secrets are never stored in the repository: `.env` (Jupyter/dashboard token) and `/data/autopilot/config.json`
(optional ntfy URL/token). Machine-specific copies of these files belong in `deploy/local/`, which is gitignored.

## Escalation (optional)
`asteroid-escalate.{service,timer}`: every 10 min, `scripts/escalate.sh` lets Claude Code (the `claude` CLI on the
host, the user's own login) look into failed jobs and write a short report-only analysis, pushed via ntfy. Read-only
tools, 15 min per report, at most 2 per day (`MAX_PER_DAY`). Install like the other user units:
`systemctl --user enable --now asteroid-escalate.timer`.
