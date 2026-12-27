# Deployment templates

- `systemd/`: host user units (copy to `~/.config/systemd/user/`, adjust paths; `%h` = home directory):
  the autopilot tick (hourly), notifications (`autopilot notify`, every 5 min: finished jobs with a short summary,
  new multi-night objects, via ntfy) and the site sync (`scripts/sync_site.sh`, every 10 min; set `SITE_DEST` in `.env`).
- `site/`: serving the read-only public site (`python -m hunt export-site`) with nginx in Docker
  (`compose.yaml` + `site.conf`), plus an example Caddy block for TLS in front of it.

Secrets are never stored in the repository: `.env` (Jupyter/dashboard token) and `/data/autopilot/config.json`
(optional ntfy URL/token). Machine-specific copies of these files belong in `deploy/local/`, which is gitignored.

## Ask Claude button (optional)
Failed jobs are handled without any AI: `hunt/failures.py` knows the usual causes, tries again where that helps and
sends a phone message when you can do something. Nothing starts Claude by itself. If you want the button **Ask Claude**
on the page of a failed job to work, install `asteroid-ask-claude.{service,timer}` like the other user units
(`systemctl --user enable --now asteroid-ask-claude.timer`). It looks once a minute whether the button was pressed;
`scripts/ask_claude.sh` then lets Claude Code (the `claude` program on the host, your own login) read the log and write
a short report: read-only tools, 15 min at most. Without the units or the program everything else works the same.

## Library update check (optional)
`asteroid-update-check.{service,timer}`: daily at 03:40, `scripts/update_check.sh` does real work only when the last
check is at least 28 days old. It builds candidate images with the newest library versions (the normal images keep
the exact versions in `requirements-worker.lock`), runs the tests and two reference searches on cached images in both
images, and writes a report to `$DATA_DIR/updates/<date>/report.md`. It never adopts an update and never restarts a
container: a passing update is proposed (one ntfy message); `scripts/update_check.sh --adopt <dir>` then copies its
versions into the repo, and `scripts/update.sh` rebuilds once no job is running.
Install: `systemctl --user enable --now asteroid-update-check.timer`.

## Work server + worker (first version, not in use yet)
`workserver/compose.yaml`: the work server (`hunt/server.py` + `hunt/ledger.py`, standard library, ~20 MB RAM,
capped at 128 MB) for a home server. `workserver/worker.service`: the PC side (`hunt/worker.py`), which only connects
outward. The server hands out work descriptions and download permits (one download per archive over all PCs); the
worker checks every unit against its own rules (fixed list of kinds, plain-word arguments, no output-file flags),
queues it in the local dashboard and reports fixed fields back (status, exit code, duration), never log text.
A PC that sleeps past its hold (work 3 h, download permit 30 min) learns this from its first heartbeat after waking and
stops the job; admins can look up who had a unit and when with `/api/history`. The server and the workers can be
updated in any order, but the fix only works when both are new.

Two images from one Dockerfile, built and tagged together by `scripts/build_images.sh` (tag = git version):
- `asteroid-hunt/server` (target `server`, ~17 MB compressed, Python standard library only): the work server and
  the small worker agent. No GPU or astronomy libraries, so it suits a NAS with little memory.
- `asteroid-hunt/kbmod` (target `worker`, the default): the dashboard and everything that searches images (GPU).

Setups:
- Server on a NAS, worker on the PC: `scripts/save_server_image.sh` -> copy the file -> `docker load` on the NAS,
  start `workserver/compose.yaml` there; on the PC `docker compose --profile worker up -d worker`
  (worker config: `"server": "http://<NAS LAN address>:8891"`).
- Everything on one PC: `docker compose --profile server --profile worker up -d workserver worker`
  (needs `$DATA_DIR/workserver/tokens.json`; worker config `"server": "http://workserver:8891"`).
The worker container shares the dashboard's network (`network_mode: service:dashboard`), so it reaches the
dashboard on 127.0.0.1 and nothing listens for it. After a dashboard restart it stops after 5 failed steps and
docker restarts it into the new network. Running the worker on the host (`workserver/worker.service`) still works.
