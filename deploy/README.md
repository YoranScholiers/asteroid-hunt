# Deployment templates

- `systemd/`: host user units (copy to `~/.config/systemd/user/`, adjust paths; `%h` = home directory):
  the autopilot tick (hourly), notifications (`autopilot notify`, every 5 min: finished jobs with a short summary,
  new multi-night objects, via ntfy) and the site sync (`scripts/sync_site.sh`, every 10 min; set `SITE_DEST` in `.env`).
- `site/`: serving the read-only public site (`python -m hunt export-site`) with nginx in Docker
  (`compose.yaml` + `site.conf`), plus an example Caddy block for TLS in front of it.

Secrets are never stored in the repository: `.env` (Jupyter/dashboard token) and `/data/autopilot/config.json`
(optional ntfy URL/token). Machine-specific copies of these files belong in `deploy/local/`, which is gitignored.
