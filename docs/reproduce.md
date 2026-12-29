# Repeat one of our results

This lets anyone repeat one of our searches from the public images, with one command, and see whether they get the same
answer. It is a small example on purpose: one detector (CCD 35) of the Dark Energy Camera, for one hour on the night of
10 February 2015, with five **known** asteroids in it.

## What you need

- Linux, or Windows with WSL 2 and Docker Desktop, on an ordinary (x86-64) PC
- [Docker](https://docs.docker.com/engine/install/)
- about 30 GB of free disk space and 8 GB of memory
- an NVIDIA graphics card is faster, but **not needed**

No account, password or settings file is needed.

## Do it

```bash
git clone https://github.com/YoranScholiers/asteroid-hunt.git
cd asteroid-hunt
scripts/reproduce.sh --tests
```

The first time, two things happen before the search:

- It builds the software: 6 minutes on our PC with the base system already downloaded. Allow 10 to 40 minutes.
- It downloads 46 small files (123 MB) from the NOIRLab Astro Data Archive, slowly on purpose, to be polite to the archive.
  Allow 5 to 30 minutes: it depends on how busy the archive is. If it stops halfway, run the command again: it keeps what
  it already has.

After that, on our PC:

| | Time |
|---|---|
| Graphics card (RTX 3080), with `--tests` | 2 minutes |
| Processor (20 threads), with `--tests` | 10 minutes |
| Processor (20 threads), without | 4 to 5 minutes |

The last lines say `SAME RESULT` or `DIFFERENT`, with a line for each thing that was compared. They are also saved in
`~/asteroid-hunt-reproduce/reproduce/report.txt`. Two warnings on the way are normal: "Only 18 of 23 exposures could be used"
(the search leaves out the noisiest fifth on purpose) and, without a graphics card, "The NVIDIA Driver was not detected".

| Option | What it does |
|---|---|
| `--tests` | also repeats the two control tests below (leave it out for a quicker run) |
| `--cpu` | uses the processor instead of the graphics card (automatic when there is no NVIDIA card) |
| `--ask-jpl` | asks JPL for the asteroids' positions now, so you don't have to trust the ones stored here |

Images and results go to `~/asteroid-hunt-reproduce`. To clean up: delete that folder and run
`docker image rm asteroid-hunt/reproduce`.

## What it does

1. **Same images.** `examples/known-asteroids-2015-02-10/exposures.json` lists the 23 exposures and their masks by the
   archive's own file ids. Each download is compared with a checksum of the pixels and calibration values we used.
2. **Same search.** The normal search, with the settings in `expected.json`. It is not told where the asteroids are, or
   how many there are: names are only added at the end.
3. **Same measurements.** Each object is measured the way we would for a report to the Minor Planet Center: the images
   stacked along its motion, up to three positions for the night.
4. **Compare**, with our result and with JPL Horizons.

With `--tests`, two control tests on the same images:

- **False alarms:** the image times are shuffled, so real objects no longer line up, and any unknown track that still passes is false.
- **Missed objects:** 200 fake asteroids (magnitude 21 to 24.5) are planted, to count how many are found again.

## What we get

| Asteroid | Score | Magnitude (g, not corrected) | Positions | Distance from JPL (typical) |
|---|---|---|---|---|
| 1981 EF32 | 270 | 20.0 | 3 | 0.12″ |
| 2010 SF57 | 36 | 22.3 | 3 | 0.19″ |
| 2018 PR35 | 22 | 22.7 | 3 | 0.20″ |
| 2022 LS18 | 17 | 22.9 | 2 | 0.28″ |
| 2013 WH33 | 14 | 23.3 | 3 | 0.31″ |

- All five known asteroids are found, and nothing else passes the checks.
- Positions are typically 0.18″ from JPL's (median of 14). That includes the error of the images' own star
  calibration and of each asteroid's orbit. The faintest ones are up to 0.5″ off.
- Shuffled times: 0 false alarms. To be complete: one track did pass the cuts there. It is leftover light of the
  brightest asteroid (1981 EF32) and gets that name; it overlaps a stronger track that was rejected, so it is not counted.
- Planted fakes: 87% found again.
- Magnitudes in this example read about 0.16 too bright compared with Pan-STARRS stars. The search log says so, and our
  reports correct for it.

## Allowed differences

| | Graphics card | Processor |
|---|---|---|
| Images | identical | identical |
| Same track: place / speed | 1″ / 1″ per hour | 1″ / 3″ per hour |
| Score | 3% | 15% |
| Magnitude | 0.05 | 0.15 |
| Measured positions | 0.05″ | 0.3″ |
| False alarms (shuffled times) | 1 more or fewer | the same |
| Fakes found again | 3 percentage points | the same |

Why the processor gets more room: on a graphics card, the first rough search of
[KBMOD](https://github.com/dirac-institute/kbmod) ignores outliers; its processor version does not. The search can then
settle on a slightly different track. In our test that happened for one asteroid, 2022 LS18, which is partly behind masked
stars (0.2″ different). The other four were identical.

## What is fixed, and what is not

- **Fixed:** the images, the settings, the random numbers of the tests, and the versions of all Python libraries
  (`requirements-worker.lock`), KBMOD, Find_Orb and the base system image (`Dockerfile`).
- **Not fixed:** Ubuntu's own packages are the current ones at the time you build. Names of known asteroids come from
  live services (SkyBoT, or JPL when it is down) and the brightness check from VizieR; the comparison needs neither of them (tested
  without internet). When SkyBoT and JPL are both down, each search waits up to 7 minutes for them, then goes on without names.

## What we tested

On 28 December 2026 we followed these steps from a fresh copy in an empty folder, on one Linux PC: built the software without
any saved steps, and ran it on the processor and on the graphics card. Both said `SAME RESULT`. Four of the 46 files were
downloaded again and were identical; the other 42 came from our own earlier download. Not tested yet: this script on
Windows, on other graphics cards, or by anyone other than us.

## What this does not show

- It is one small, easy field. Our false-alarm and depth numbers over many nights are in the [README](../README.md#results-so-far)
  and [decam.md](decam.md). Busy or cloudy fields give many more false alarms than this one.
- Getting the same answer with our own code shows that the result can be repeated, not that the method is right. The
  comparison with JPL is the independent part.
- It covers one night. Finding an unknown object again on a second night is not part of it.
- No professional has reviewed the method yet.

We don't publish positions of unconfirmed objects. If you work for the Minor Planet Center and want to repeat one we
reported, please ask: we can send the list of exposures.

If you get `DIFFERENT`, or something in these steps does not work, please
[open an issue](https://github.com/YoranScholiers/asteroid-hunt/issues) with the report.
