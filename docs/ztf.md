# ZTF: pilot and calibration

## Pilot: recovering a known object in real ZTF data

`scripts/ztf_pilot.py` runs the whole chain on real data, using a known object as ground truth:

1. Gets the target's track from JPL Horizons (observatory I41, which is ZTF at Palomar).
2. Finds every public ZTF r-band image overlapping the track via IRSA IBE, and downloads
   **difference-image** cutouts. Stars are already subtracted in these and the background is about 0.
3. Scales each image to a common zero point, estimates the noise, mosaics quadrants from the same
   exposure, and reprojects everything onto one 1.012″/px TAN grid.
4. Runs KBMOD's GPU search **without using the ephemeris**: speeds of 20–100 px/day, directions within
   ±25° of the local ecliptic, on a grid fine enough for ≤1 px of trail error over the baseline.
5. Compares the top candidates with the Horizons track and identifies the best one with SkyBoT.

```bash
docker compose run --rm kbmod python scripts/ztf_pilot.py --days 7      # Makemake, March 2021, about 2 min
docker compose run --rm kbmod python scripts/ztf_pilot.py --days 16     # longer baseline, much bigger grid
```

Outputs go to `$DATA_DIR/pilot/<name>/`: `log.txt`, `results.json`, and
`candidate_stamps.png` (stamps along the best trajectory plus their coadd). The arguments `--hid`, `--start`,
`--days`, `--filter`, `--tol` (trail tolerance in px, default 1) and `--bary-dist`/`--bary-vmax` (parallax-corrected mode) select another target or grid. `scripts/ztf_survey_targets.py` ranks
candidate targets by ZTF coverage.

## Pilot results (Makemake, March–April 2021, ZTF r band, RTX 3080)

| Run | Exposures | Trajectories | GPU time | Top candidate |
|---|---|---|---|---|
| 7 days, 1 px tolerance | 9 (5 nights) | 1.2e11 | 40 s | **1.4 px** from Horizons. SkyBoT: Makemake at 1.3″ |
| 16 days, 1 px tolerance | 17 (13 nights)\* | 2.8e12 | 29 min | Makemake (SkyBoT 3.2″), fits only part of the track |
| 16 days, 2 px tolerance | 24 (13 nights) | 6.9e11 | 10 min | Makemake (SkyBoT 4.2″), within 3 px in 10–15 of 20 covered epochs |
| **16 days, parallax-corrected at 50 AU**, 1 px | 24 (13 nights) | 6.3e11 | 9 min | **PASS: 0.3 px**, within 3 px in 17/17 covered epochs. SkyBoT: Makemake at 0.3″ |

\* At that point a bug in the cutout downloader lost 7 images. It's fixed now.

In every run, all top-10 candidates were Makemake, with no false positives above it.

**Lesson: correct for Earth's parallax on long baselines.** Over 15 days, Makemake's apparent path
curves by about 8 px away from any straight line, because Earth's orbital motion bends it, and KBMOD
only searches straight lines. With `--bary-dist D` the script gives every image a WCS describing where its
pixels would appear *from the Sun* for an object at D AU (KBMOD's `fit_barycentric_wcs`, the "EBD" frame).
Earth's reflex motion disappears, the curvature dropped from 8.3 px to **0.4 px**, and the remaining
motion is the object's own slow orbital motion (about 12 px/day here), searched in all directions.
The assumed distance doesn't need to be exact: 50 AU worked for an object at 52.6 AU. A real
search runs a few distances (for example 30, 40, 50, 70 AU). Without `--bary-dist`, keep each search
to a few nights.

```bash
docker compose run --rm kbmod python scripts/ztf_pilot.py --days 16 --bary-dist 50
```

A 2 px tolerance instead of 1 px made the search about 4× cheaper per image and still found the object.
Makemake was in a ZTF CCD gap for 4 of the 24 exposures, so gaps in coverage are normal.

## Calibration (Makemake quadrant 626/c02/q1, zr, 18 epochs over 16 days, offline)

| Minimum score (`--lh-min`) | 7 | 8 | 9 | **10 (default)** |
|---|---|---|---|---|
| Unknown candidates passing, real images | 51 | 12 | 2 | **0** |

The field is at ecliptic latitude +29°, so the passing unknowns are treated as false detections. The real images gave
higher noise scores (up to 9.8) than the scrambled-time run (up to 8.3), so the cut is set from the real images.

Recovery of 150 injected TNOs (single-image depth median 20.9 mag):

| mag | 19.5–21.0 | 21.0–21.5 | 21.5–22.0 | 22.0–22.5 | 22.5–23.0 |
|---|---|---|---|---|---|
| found | 100% | 90% | 50% | 5% | 0% |
| passed all cuts, score ≥ 10 | 92–100% | 81% | 50% | 5% | 0% |

- **Depth:** 50% completeness at about 21.8 mag, about 0.9 mag deeper than a single image. The faint limit comes
  from the search itself, not the cuts.
- **Lessons learned:**
  - Masking the image edges removed an artefact that made up most of the false detections.
  - The split-half test compares each half with what a constant-brightness object would give at that half's depth.
    The first half of this data was taken around full moon. A fixed rule ("the weaker half has at least 25% of the
    score") rejected real objects there.

**Astrometry check:** Makemake positions from `hunt ades fix_real --ids 1 --horizons 136472` (9 nightly positions,
SNR 27–72) against JPL Horizons. O−C mean is +0.085″ in RA·cosDec and +0.023″ in Dec, with a night-to-night rms of
about 0.04″. That is well within typical MPC residuals for ZTF data (about 0.1–0.2″).

Re-check these numbers on other fields, especially crowded ones and data with fewer epochs: add `--scramble` and
`--inject` to a run.
