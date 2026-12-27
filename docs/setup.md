# Setup and operation

## GPU access

**Current setup (no sudo needed).** `docker-compose.yml` passes the `/dev/nvidia*` devices
into the container and bind-mounts the host driver libraries (`libcuda`, `libnvidia-ml`, …)
read-only. This is the same thing the NVIDIA Container Toolkit does. If you update the
driver, set `NVIDIA_DRIVER_VERSION` in `.env` to the new version (`libnvidia-gpucomp`'s
file name includes it) and recreate the container.

**Optional, cleaner setup (needs sudo).** Install the toolkit, then swap in the commented
`deploy:` block in `docker-compose.yml`:

```bash
# install the NVIDIA Container Toolkit with your distribution's package manager, then:
sudo nvidia-ctk runtime configure --runtime=docker   # writes /etc/docker/daemon.json
sudo systemctl restart docker                        # stops running containers
docker run --rm --gpus all nvidia/cuda:12.6.3-base-ubuntu24.04 nvidia-smi   # check
```

## Start / stop

```bash
cd ~/projects/asteroid-hunt
docker compose up -d --build      # build (first time ~10-20 min) and start
docker compose logs -f            # watch logs
docker compose down               # stop
```

JupyterLab runs at http://127.0.0.1:8888 (localhost only). The token is in `.env`,
or open `http://127.0.0.1:8888/lab?token=$(grep TOKEN .env | cut -d= -f2)`.

## Other GPUs

Used on an RTX 3080 (10 GB) and on an RTX 50 card. For another NVIDIA card:

- Set the CUDA architecture KBMOD is compiled for: `docker compose build --build-arg CUDA_ARCH=89` (the default 86
  is RTX 30xx; 75 = RTX 20xx, 89 = RTX 40xx, 80 = A100). Check yours with
  `nvidia-smi --query-gpu=compute_cap --format=csv` (8.6 -> 86).
- RTX 50xx (architecture 120) needs a newer CUDA base image than the 12.6 in the `Dockerfile` (12.8 or later).
- With less than 10 GB of VRAM, lower the search sizes (`--n-refine`, fewer exposures per stack); with more, it
  just works.
- AMD and Apple GPUs are not supported: KBMOD needs CUDA.

## Dashboard (web UI)

```bash
docker compose up -d dashboard                 # starts with Docker after a reboot (restart: unless-stopped)
xdg-open "http://127.0.0.1:8890/?token=$(grep ^JUPYTER_TOKEN= .env | cut -d= -f2)"   # once; a cookie keeps you logged in
```

| Page | What you get |
|---|---|
| Overview | IRSA status (a "Check now" button sends one tiny query, at most once a minute), GPU load and which job holds it, free disk, searched area, running jobs, and candidates waiting for review |
| Runs | every run, with its state, depth, passing count and known objects found or missed. A run's page has its stats, injection recovery, candidate table with stamps, live log, the SkyBoT list and ADES files |
| Candidate | stamps and metrics; label it (interesting / artefact / known / follow-up / reported) with a note; queue an astrometry + ADES draft |
| Jobs | start `run`, `revet`, `plan`, `batch` or `ades` from a form, with a preview of the exact command; queue, history, live logs, cancel |
| Plans | progress per plan (done/failed) and "run top N" |
| Sky | the coverage map |

- **Jobs:** they run one at a time in the dashboard container, so restarting the dashboard stops a running job
  ("interrupted"). Batch jobs just pick up where they stopped.
- **One run per GPU:** every search, from the CLI or the dashboard, holds a GPU lock (`/data/.gpu.lock`), so runs wait
  for each other instead of sharing the GPU.
- **Archive:** archiving a run only hides it from the review list and the default run list. Nothing is deleted.
- **Security:** the port is published on 127.0.0.1 only and every request needs the token.
  - The cookie is SameSite=Strict, so other websites can't send commands.
  - Host headers other than localhost are refused.
  - Files are served only from `/data`.
  - Jobs can only be `python -m hunt` subcommands from a fixed list, and nothing runs through a shell.

To get a shell or run a script without Jupyter:

```bash
docker compose exec kbmod bash
docker compose run --rm kbmod python scripts/synthetic_test.py
```

## Folders

| Host | Container | Purpose |
|---|---|---|
| `./notebooks` | `/work/notebooks` | your notebooks |
| `./scripts` | `/work/scripts` | scripts (`synthetic_test.py` = GPU self-test) |
| `$DATA_DIR` (set in `.env`) | `/data` | images, runs, caches (hundreds of GB) |

Docker refuses to start the containers if `DATA_DIR` doesn't exist, so put it on a drive with plenty of space and
make sure that drive is mounted.


## Tests

Fast unit tests (no GPU, network or data), using only the standard library:

```bash
docker compose run --rm --no-deps -T -v "$PWD/tests:/work/tests:ro" dashboard \
    sh -c "cd /work && python -m unittest discover -s tests -v"
```

## GPU self-test

`scripts/synthetic_test.py` builds 10 synthetic 512x512 frames and injects a moving
object (x=40, y=60, vx=10.7, vy=15.3 px/day). It searches 441 velocities from every
pixel on the GPU and passes if the top candidate matches the injected one.

KBMOD is built from a pinned commit on `main` (see `KBMOD_REF` in the Dockerfile).
The GitHub "releases" are years old. To update, change the hash and rebuild.
