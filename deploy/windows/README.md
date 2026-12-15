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
   Check the GPU works: `docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi`.
4. **The code**, inside Ubuntu (faster than a Windows folder):
   ```bash
   git clone https://github.com/YoranScholiers/asteroid-hunt.git ~/asteroid-hunt
   mkdir -p ~/asteroid-data/runs ~/.config/asteroid-hunt
   ```
5. **Settings**: `~/asteroid-hunt/.env` (from the main PC's owner: JUPYTER_TOKEN, DATA_DIR, WORKER_CONFIG, and for an
   RTX 50xx `CUDA_IMAGE=nvidia/cuda:12.8.1-devel-ubuntu24.04`, `CUDA_ARCH=120`), and the worker's config at
   `~/.config/asteroid-hunt/worker.json` with its own worker token (`chmod 600` it). The worker config's
   `dashboard_token` must equal JUPYTER_TOKEN in `.env`.
6. **Build** (20-40 min the first time; KBMOD is compiled for this GPU):
   ```bash
   cd ~/asteroid-hunt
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

The local dashboard is at `http://127.0.0.1:8890/?token=<JUPYTER_TOKEN>` (this laptop only).
The work server must be reachable from the laptop (same home network, or the VPN).

## Checks before trusting it

A new GPU or CUDA version is a new setup: before its results count, run one search on a field with known objects
and compare with the main PC's run of the same field (same candidates, known objects found).
