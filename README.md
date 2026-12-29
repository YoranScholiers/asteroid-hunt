# asteroid-hunt

A GPU search for faint asteroids and trans-Neptunian objects (TNOs) in public archival survey images, mainly DECam
(NOIRLab Astro Data Archive), with CFHT MegaCam (CADC) and ZTF (IRSA) for validation.

Objects too faint to see in any single image can still be found by **shift-and-stack**: add up dozens of exposures
along every possible direction and speed of motion, so a moving object's light piles up while noise averages out.
The search uses [KBMOD](https://github.com/dirac-institute/kbmod) and runs on ordinary
consumer graphics cards. Several computers can [share the work](#several-computers-at-the-same-time).

This is a one-person hobby project.

- **Results:** [asteroids.yoran-scholiers.be](https://asteroids.yoran-scholiers.be) (read-only; positions of unconfirmed
  objects are left out)
- **Want to check our work?** One command [repeats one of our searches](docs/reproduce.md) from the public images, on
  known asteroids, and compares the answer with ours and with JPL. No graphics card needed.
- **Do you run an archive we download from?** See [how we download](#being-polite-to-the-archives). To ask us to slow
  down, change something or stop, please [open an issue](https://github.com/YoranScholiers/asteroid-hunt/issues).

## How it works

1. **Pick a field:** patches of sky near the ecliptic, imaged many times in one or a few nights.
2. **Download** only the CCDs we search (now 8 of about 60 per exposure), slowly and politely (see below), and
   cache everything.
3. **Subtract** the static sky: each exposure minus the night's median, so only things that move or change remain.
4. **Search** millions of straight-line tracks on the GPU, at asteroid speeds (6–60″/h) and TNO speeds (1–6″/h).
5. **Vet** the candidates: PSF shape, consistent brightness, a split-half test, masks, duplicate tracks, and light
   beside the track that shows it is not a point source.
6. **Calibrate** the brightness against Pan-STARRS stars (the archive's zero points are not always right).
7. **Identify** them against known objects (JPL, SkyBoT) and reports by other observers (MPC near-duplicate check).
8. **Follow up** every unknown candidate on the other nights of the field, on whichever CCD it moved to, and in other
   filters (colours), one small job at a time. A candidate seen again on another night is checked against the MPC
   at that night's positions too.
9. **Report:** draft ADES files for the Minor Planet Center. These are drafts only: a person checks and submits by hand.

An autopilot picks fields, queues the work and sends phone notifications: quiet ones for routine results, loud ones
only for an object seen on two nights that passed every identity check.

## Results so far

As of 23 December 2026, on DECam: 23 nights and 165 combinations of night and CCD searched.

**Finds**
- **Reported:** one main-belt asteroid seen on two nights (2019-08-31 and 09-01), submitted to the MPC by hand on
  12 December. It is still in the MPC's queue, without a designation.
- **Unconfirmed:** 23 unknown objects seen on two or more nights. 14 of them involve the same two 2019 nights, where
  the tests below do give false alarms, so some may not be real.
- Three more turned out to be already reported by other observers, which the checks are there to catch.

**Known objects:** 479 different known objects were found again (all telescopes), and 22 that we expected to see were missed.
Measured positions are typically 0.10″ from JPL's (median of 107 measurements of 38 objects).

**Depth:** half of the fake objects we plant are still found at magnitude ~26.1 (asteroid speeds) and ~26.6 (TNO speeds)
on our best test field (DEEP survey, 2022-08-23, 115 × 120 s). On ordinary nights the limit is about 1.1 magnitudes
fainter than a single image.

**False alarms:** we repeat searches with the image times shuffled, so that everything still found is false. This
depends strongly on the field. Of 118 such tests on DECam, 78 gave none, including all 10 on the DEEP field. Busy or
cloudy fields do worse: up to 21 false alarms in one search in July 2019, and 27 on 2019-09-01. This is why a detection on one
night is never enough. (Not counted: a search for faster objects, still a prototype, which gives more false alarms.)

**Other telescopes:** on ZTF, the dwarf planet Makemake was found without using its known position (depth ~21.8 mag).
On CFHT MegaCam, a known TNO (V 23.3) was found the same way.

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

## Several computers at the same time

Jobs can run on several computers at once. A small **work server** keeps the list of work; each computer with a
graphics card (a **worker**) fetches jobs from it.

- **One job = one night of images:** 8 CCDs, each searched at asteroid and at TNO speeds. Every worker takes a different
  night, downloads the images, searches them on its own graphics card and sends the results back.
- **One shared download limit.** The server hands out one NOIRLab download permit at a time, so one computer downloads
  while others search images they already have. More computers never means more load on the archive.
- **Lost work is repeated.** If a worker crashes or goes to sleep, its job goes back on the list. After two failed tries
  a person has to look.
- **One place for results.** Linking detections between nights, follow-up and draft reports happen on one main computer,
  with the results of all workers together. Workers send back tables and small pictures, never the full images.
- **Two jobs per computer:** on each computer, one job can download while another uses the graphics card.

So far two computers with different graphics cards have done searches this way. As a check, both searched the same CCD of
one night: they gave the same candidates with the same scores, and the same four known asteroids.

### Setting it up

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

The archives are shared, free and often slow. This is what the software does today, with the numbers for the NOIRLab
Astro Data Archive, our main source:

- **Public data only.** Images whose release date is still in the future are never requested.
- **Only the parts we need.** One CCD at a time through the archive's retrieve API (`hdus` option): about 5 MB per
  image and 0.2 MB per mask, instead of about 318 MB for a whole exposure.
- **Few connections.** 2 at a time by default, with at least 1 second between requests. NOIRLab allowed this project 8
  in total (December 2026). Our computers take turns: a work server hands out one download permit at a time, whose holder
  may be set to use up to 5 connections (`noirlab_connections`); a computer that can't reach the work server uses at
  most 2. (CFHT: 1 connection, 2 s. ZTF: 2 connections, 0.5 s.)
- **Slowing down.** When an answer takes longer than 30 s, or fails, it drops to 1 connection with 10 to 20 s between
  requests. After an error it also waits 20 s, then 40 s, 80 s and 160 s. A job stops after at most 5
  errors in a row. Then nothing is downloaded from that archive for 24 hours, on any of our computers.
- **A daily limit.** The autopilot starts at most 6 new nights per day. Smaller follow-up downloads come on top.
- **Caching.** Downloaded images are kept and reused, so repeating a search or a test downloads nothing.

**How much is that?** From 11 to 22 December 2026 we kept about 8 GB on a median day and 15 GB on the busiest day. Six
new nights would typically be about 20 GB, and about 45 GB if all six were as large as our largest so far.

Each computer has its own cache, so a night searched on one computer and followed up on another is downloaded twice.

Requests identify themselves as `asteroid-hunt/0.1 (python-requests)`; JPL also gets this page's address as contact (its rules ask for one). If you use this software yourself, please ask the
archive before running anything large.

## Documentation

- [docs/reproduce.md](docs/reproduce.md): repeat one of our results on your own computer
- [docs/setup.md](docs/setup.md): GPU access, dashboard, folders, self-test
- [docs/pipeline.md](docs/pipeline.md): the `hunt` package, commands and pipeline stages
- [docs/decam.md](docs/decam.md): DECam processing, calibration, identity checks, recovery, sanity flags
- [docs/ztf.md](docs/ztf.md): ZTF pilot (Makemake) and calibration
- [docs/autopilot.md](docs/autopilot.md): the unattended search
- [docs/mpc.md](docs/mpc.md): ADES drafts and the rules before submitting to the MPC

## Roadmap

- **Now:** fewer false alarms, by handling cloudy images and noise near bright stars better.
- **Next:** more examples that others can repeat, a public track record of every submission and the MPC's verdict, and more objects seen on three nights.
- **Later:** new search methods (difference imaging, multi-night stacking for TNOs, faster-moving objects), each tested
  against known objects, planted fakes and shuffled image times before it is trusted.
- **Someday:** letting other people's computers join in.

## How this was made

Built by Yoran Scholiers with the help of an AI coding assistant (Anthropic's Claude). Because of that, nothing is
trusted until it has been validated against known objects, injected fake objects and time-scrambled control runs
(numbers above). Nothing is ever submitted to the Minor Planet Center automatically: the software only writes draft
reports, and only objects seen on more than one night and checked by eye are submitted, by hand.

## Data credits

This research draws upon DECam data as distributed by the Astro Data Archive at NSF NOIRLab. NOIRLab is managed by the
Association of Universities for Research in Astronomy (AURA) under a cooperative agreement with the U.S. National
Science Foundation. The full DECam acknowledgement, with the observing programs we used, is on the
results site's Method page.

ZTF images come from IRSA and CFHT images from the CADC.

## License

Licensed under the MIT License (see `LICENSE`).
