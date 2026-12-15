# asteroid-hunt

A GPU search for faint asteroids and trans-Neptunian objects (TNOs) in public archival survey images, mainly DECam
(NOIRLab Astro Data Archive), with CFHT MegaCam (CADC) and ZTF (IRSA) for validation.

Objects too faint to see in any single image can still be found by **shift-and-stack**: add up dozens of exposures
along every possible direction and speed of motion, so a moving object's light piles up while noise averages out.
The search is KBMOD-style and runs on one consumer GPU (RTX 3080).

## How it works

1. **Pick a field:** patches of sky near the ecliptic, imaged many times in one or a few nights.
2. **Download** one CCD of each exposure, slowly and politely (see below), and cache everything.
3. **Subtract** the static sky: each exposure minus the night's median, so only things that move or change remain.
4. **Search** millions of straight-line tracks on the GPU, at asteroid speeds (6–60″/h) and TNO speeds (1–6″/h).
5. **Vet** the candidates: PSF shape, consistent brightness, a split-half test, masks and duplicate tracks.
6. **Calibrate** the brightness against Pan-STARRS stars (the archive's zero points are not always right).
7. **Identify** them against known objects (JPL, SkyBoT) and reports by other observers (MPC near-duplicate check).
8. **Follow up** every unknown candidate on the other nights of the field, on whichever CCD it moved to, and in other
   filters (colours), one small job at a time. A candidate seen again on another night is checked against the MPC
   at that night's positions too.
9. **Report:** draft ADES files for the Minor Planet Center. These are drafts only: a person checks and submits by hand.

An autopilot picks fields, queues the work and sends phone notifications: quiet ones for routine results, loud ones
only for an object seen on two nights that passed every identity check.

## Results so far

Validated on the DEEP survey field (DECam, 2022-08-23, 115 × 120 s exposures):

| | asteroid speeds | TNO speeds |
|---|---|---|
| known objects recovered | 3 / 3 | 3 / 3 |
| depth (50% of injected fakes found) | ~26.1 mag | ~26.6 mag |
| false detections in time-scrambled tests | 0 | 0 |
| position accuracy vs JPL | ~0.06″ | |

Across 16 ordinary runs, 40 of the 41 known objects expected in the searched images and speed range were found.
The one miss was at the night's detection limit. On ZTF, the pilot recovered Makemake blind, and the depth was
~21.8 mag with no false detections. On CFHT MegaCam, a known TNO (V 23.3) was found blind at the right speed.
CFHT positions are tied to Gaia DR3 stars: known asteroids land within 0.13″ (star-rich field) to 0.32″ (sparse field)
of their JPL positions.

First reports: one main-belt asteroid seen on two nights (2019-08-31 and 09-01, about 200 m across) was submitted to
the MPC by hand and awaits the review that archival DECam data needs. Several more two-night objects from the same
field are unmatched so far; others turned out to be already reported by other observers, which the checks catch.

## Quick start

Requirements: Linux, Docker, an NVIDIA GPU (≥ 10 GB VRAM) and a data drive with a few hundred GB free.

```bash
cp .env.example .env              # set JUPYTER_TOKEN and DATA_DIR
docker compose up -d --build      # first build takes 10-20 min
xdg-open "http://127.0.0.1:8890/?token=$(grep ^JUPYTER_TOKEN= .env | cut -d= -f2)"   # dashboard
```

Main commands (run inside the container with `python -m hunt <command>`, or from the dashboard's job form):

```bash
decam-plan                                      # rank DECam fields from the cached sequence list
decam-batch <plan.ecsv> --top 1 --ccds 28       # download, search, vet, identify, link + preliminary orbits (resumable)
mpc-check <run>                                 # identify candidates against JPL and the MPC
ades <run> --ids 4 7                            # draft ADES report for chosen candidates (never submits)
ades-link <run>#<id> <run2>#<id2>               # one draft + orbit for an object seen on several nights (DECam or CFHT)
orbit <draft.psv> [<draft2.psv>]                # orbit fit with Find_Orb on measured astrometry (built into the image)
decam-recover <run> --filters r i --nights <night>  # look for candidates in other filters / on other nights
followup-queue [--add <run>]                    # the follow-up list (every candidate, other nights + filters)
photcal <run>                                   # check / fix the brightness zero point against Pan-STARRS
colour-image <run> <id>                         # colour picture of a candidate seen in g, r and i
autopilot status                                # what the unattended search will do next
```

## Images and machines

One Dockerfile builds two images, tagged with the same version by `scripts/build_images.sh`:

- **worker** (`asteroid-hunt/kbmod`, the default target): the dashboard and everything that searches images (GPU,
  KBMOD, astronomy libraries, Find_Orb).
- **server** (`asteroid-hunt/server`, ~17 MB): the work server (job list, download permits for all machines) and the
  small worker agent. Python standard library only, so it fits a small home server.

The worker agent only connects outward (to the work server and to its own PC's dashboard); nothing on the PC listens
for the server. Run the work server on another machine (`deploy/workserver/compose.yaml`) and start the agent with
`docker compose --profile worker up -d --no-deps worker`, or run both on one PC with
`docker compose --profile server --profile worker up -d --no-deps workserver worker`. See `deploy/README.md`.

**Updating a machine:** `scripts/update.sh`. It pulls the code, rebuilds only the images whose inputs changed, waits
until the dashboard has no running job, restarts it and re-creates the worker (which shares the dashboard's network).
`--check` only says what it would do. RTX 50 cards (CUDA_ARCH 120) get a PyTorch build with CUDA 12.8 automatically.

## Being polite to the archives

The archives are shared, free and often slow. Downloads use at most 2 connections and at least 1 s between requests,
back off on errors and stop after repeated failures. Everything is cached and never fetched twice, and only the
needed CCD is requested (~5 MB instead of a 318 MB exposure). The autopilot downloads at most a few nights per day.
Please ask the archive before running anything large.

## Documentation

- [docs/setup.md](docs/setup.md): GPU access, dashboard, folders, self-test
- [docs/pipeline.md](docs/pipeline.md): the `hunt` package, commands and pipeline stages
- [docs/decam.md](docs/decam.md): DECam processing, calibration, identity checks, recovery, sanity flags
- [docs/ztf.md](docs/ztf.md): ZTF pilot (Makemake) and calibration
- [docs/autopilot.md](docs/autopilot.md): the unattended search
- [docs/mpc.md](docs/mpc.md): ADES drafts and the rules before submitting to the MPC

## Roadmap

**Now**
- Split follow-up work into download and compute jobs so the GPU works while the (tape-backed) archive is slow.
- A/B tests of image-cleaning options on fields where the search hits its limits.

**Done recently**
- Two images (small server, big worker) and a work server on a home server that hands out work and download permits;
  PCs only connect outward.
- CFHT: nights are linked like DECam, and objects get draft reports with Gaia-tied positions.

- A public status page (`status.html` on the site): what is running, its step and progress, the queue, the
  follow-up list and the autopilot, built only from an allow-list of safe fields.

- Idle work: while the graphics card is free, it runs false-alarm tests (scrambled image times) and depth tests
  (fake objects) on saved images of every search that has none yet. These never download anything.

**Next**
- A track record: every submission, the MPC's verdict and how far our positions are from the MPC's orbits. The goal
  is "N accepted, 0 false" before asking experienced observers to review the method.
- Multi-night stacking for TNOs: correct each image for Earth's motion at a few trial distances, then search all
  nights of a field together (inspired by heliostack, arXiv 2604.16731). Validated with known TNOs, injected fakes
  and scrambled controls before use.
- Cache-aware job kinds (a job whose images are all saved counts as local work).
- Health checks (heartbeats to an uptime monitor).

**Later**
- A one-step installer for new worker machines (Windows: checks WSL, Docker and the GPU, fixes permissions, signs
  up with the code, builds and starts), learned from setting up the first laptop.
- Graphics-memory-aware work: every search records its peak graphics memory; each machine tells the work server
  how much it has, and only gets jobs that fit (measured on test runs first).
- A shared image cache on the NAS (network folder on its NVMe, size cap with oldest-first cleanup, safe writes
  from several machines: write to a temporary name, then rename), so a night downloaded once serves every machine
  and follow-ups can run anywhere; peer-to-peer sharing only if machines end up in different places.
- Longer arcs: find two-night objects again weeks later via images covering the predicted path (CADC SSOIS).
- Faster-motion searches (60–150″/h) and a streak search for near-Earth objects.
- More CCDs per field once the archive agrees to more traffic.

**Dream**
- A central work server with volunteer clients, BOINC-style: the server downloads each campaign once, clients run
  the searches, every work unit is run twice and contains hidden test objects, and results count only when they agree.

## How this was made

Built by Yoran Scholiers with the help of an AI coding assistant (Anthropic's Claude). Because of that, nothing is
trusted until it has been validated against known objects, injected fake objects and time-scrambled control runs
(numbers above). Nothing is ever submitted to the Minor Planet Center automatically: the software only writes draft
reports, and only objects seen on more than one night and checked by eye are submitted, by hand.

Licensed under the MIT License (see `LICENSE`).
