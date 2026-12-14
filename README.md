# asteroid-hunt

A GPU search for faint asteroids and trans-Neptunian objects (TNOs) in public archival survey images, mainly DECam
(NOIRLab Astro Data Archive) and ZTF (IRSA).

Objects too faint to see in any single image can still be found by **shift-and-stack**: add up dozens of exposures
along every possible direction and speed of motion, so a moving object's light piles up while noise averages out.
The search is KBMOD-style and runs on one consumer GPU (RTX 3080).

## How it works

1. **Pick a field:** patches of sky near the ecliptic, imaged many times in one or a few nights.
2. **Download** one CCD of each exposure, slowly and politely (see below), and cache everything.
3. **Subtract** the static sky: each exposure minus the night's median, so only things that move or change remain.
4. **Search** millions of straight-line tracks on the GPU, at asteroid speeds (6–60″/h) and TNO speeds (1–6″/h).
5. **Vet** the candidates: PSF shape, consistent brightness, a split-half test, masks and duplicate tracks.
6. **Identify** them against known objects (JPL, MPC, SkyBoT) and **link** candidates across nights.
7. **Report:** draft ADES files for the Minor Planet Center. These are drafts only: a person checks and submits by hand.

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
~21.8 mag with no false detections.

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
orbit <draft.psv> [<draft2.psv>]                # orbit fit with Find_Orb on measured astrometry (built into the image)
decam-recover <run> --filters r i --nights <night>  # look for candidates in other filters / on other nights
autopilot status                                # what the unattended TNO search will do next
```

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

## Ideas for later

- Precovery in other archives for linked objects.
- Faster-motion searches (60–150″/h) and a streak search for near-Earth objects.
- More CCDs per field once the archive agrees to more traffic.

## How this was made

Built by Yoran Scholiers with the help of an AI coding assistant (Anthropic's Claude). Because of that, nothing is
trusted until it has been validated against known objects, injected fake objects and time-scrambled control runs
(numbers above). Nothing is ever submitted to the Minor Planet Center automatically: the software only writes draft
reports, and only objects seen on more than one night and checked by eye are submitted, by hand.

Licensed under the MIT License (see `LICENSE`).
