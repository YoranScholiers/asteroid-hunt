# Running a worker on a Windows PC (e.g. a laptop with an RTX 50xx)

The Windows PC runs the same two containers as the main PC (the dashboard with the GPU search, and the small worker
agent), inside Docker Desktop's Linux VM (WSL 2). It takes searches from the work server, downloads the images it
needs (with a download permit from the server, so the archives never see more traffic), searches them on its own
GPU and sends the results back to the server. Nothing on the PC listens for the server.

## Why a separate Linux (Ubuntu, Debian, Arch, ...) inside WSL?

Docker Desktop brings its own small Linux ("docker-desktop"), but that one only runs Docker's engine: typing
`docker` there gives "invoking the docker CLI from the docker-desktop WSL2 distribution is not supported". You
need a normal Linux next to it, with Docker Desktop's WSL integration switched on for it, because:
- the worker refuses a config file that others can read (`chmod 600`); Windows folders can't express that;
- building and searching read thousands of files, which is much faster on WSL's own disk than in a Windows folder.
Any distribution works; Ubuntu has the smoothest Docker Desktop integration.

## One-time setup

1. **NVIDIA driver**: install the current Game Ready / Studio driver for Windows. It includes GPU support for WSL 2;
   don't install a driver inside Linux.
2. **WSL 2**: in PowerShell as administrator: `wsl --install -d Ubuntu-24.04`, restart, create the Linux user.
   `wsl -l -v` lists what is installed (you will also see `docker-desktop`: leave that one alone).
3. **Docker Desktop**: install it, and in Settings > General tick "Use the WSL 2 based engine"; in
   Settings > Resources > WSL integration turn on Ubuntu-24.04 (Apply & restart).
   Open Ubuntu from the Start menu or with `wsl -d Ubuntu-24.04`: the prompt ends in `$` (a `#` prompt
   named after `docker-desktop` is the wrong one).
   If `docker` says "permission denied while trying to connect to the docker API": run
   `sudo usermod -aG docker $USER`, close Ubuntu, run `wsl --shutdown` in PowerShell and open Ubuntu again
   (`docker ps` must then work without sudo).
   Check the GPU works: `docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi`.
4. **The code and sign-up**, inside Ubuntu. Ask the server's owner for a one-time code (valid 30 minutes, once):
   ```bash
   git clone https://github.com/YoranScholiers/asteroid-hunt.git ~/asteroid-hunt
   cd ~/asteroid-hunt
   scripts/join.sh http://<server address>:8891 <one-time code>
   ```
   It writes `.env` (a new local dashboard password, data in `~/asteroid-data`, the right CUDA settings for this
   GPU, e.g. CUDA 12.8 + chip family 120 for an RTX 50xx) and `~/.config/asteroid-hunt/worker.json` (chmod 600)
   with the worker token the server hands out. Nothing needs to be copied between machines.
   (The owner makes a code on the home PC: `docker compose exec dashboard python -m hunt.collect --enroll-code <name>`.)
5. **Build** (20-40 min the first time; KBMOD is compiled for this GPU):
   ```bash
   docker compose -f docker-compose.yml -f deploy/windows/compose.windows.yaml build dashboard
   docker build --target server -t asteroid-hunt/server:latest .
   ```

## Start / stop

```bash
cd ~/asteroid-hunt
docker compose -f docker-compose.yml -f deploy/windows/compose.windows.yaml --profile worker up -d dashboard worker
docker logs -f asteroid-hunt-worker        # what the worker is doing
docker compose -f docker-compose.yml -f deploy/windows/compose.windows.yaml --profile worker stop
```

Open the local dashboard (this machine only) with `scripts/open-dashboard.sh`: it opens the Windows browser
already logged in; after that, `http://127.0.0.1:8890` keeps working (login cookie, one year).
The work server must be reachable from the laptop (same home network, or the VPN).

## Updating

```bash
cd ~/asteroid-hunt && git pull && scripts/update.sh
```
It rebuilds only what changed, waits for running jobs, then restarts the dashboard and the worker in the right order
(restarting only the dashboard cuts the worker off: "Network unreachable").

## Checks before trusting it

A new GPU or CUDA version is a new setup: before its results count, run one search on a field with known objects
and compare with the main PC's run of the same field (same candidates, known objects found).
