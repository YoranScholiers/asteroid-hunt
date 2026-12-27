# Reporting to the Minor Planet Center

The software never submits anything. `python -m hunt ades <run> --ids ...` writes a draft ADES PSV file; a person
checks it and submits it by hand.

## What the draft contains

Each night is stacked along the candidate's track and fitted with a PSF: one position per night (DECam: a few
segments per night) with its fit uncertainty (`rmsRA` includes cos(Dec), random errors only, as ADES specifies;
`--rms-floor` sets a minimum), plus magnitude, S/N, seeing and exposure time. Required fields (`trkSub` ≤ 8
characters, `mode`, `stn`, `obsTime`, `ra`, `dec`, `astCat`) are checked locally, and every free-text value is
kept to the MPC's 100-character limit. `--trksub` gives the nights of one linked object the same id.

The header comes from `config/ades_header.yaml` (ZTF) or `config/ades_header_decam.yaml` (DECam). Until every
`FILL_ME` is filled in, only `*_DRAFT_NOT_FOR_SUBMISSION.psv` files are written. For DECam, `observers: auto` and
`band: auto` are taken from the images.

MPC codes used (checked against the MPC's list of valid ADES values): `astCat` Gaia2, `photCat` PS1_DR1 (plain
`PS1` is rejected), DECam bands `Sg`/`Sr`/`Si`/`Sz` (plain `g`/`r` are deprecated).

## Before submitting

1. At least two nights, ideally three or more. A single night is never enough.
2. `mpc-check` finds no catalogued object (JPL) and no earlier report of the same detections (MPC).
3. Look at the stacked images yourself.
4. Judge the positions against an orbit fit, not a straight line (`python -m hunt orbit <psv files>` runs Find_Orb,
   built into the image, and prints the elements and the mean residual): Earth's rotation bends a track
   over one night by a few tenths of an arcsecond for a main-belt asteroid.
5. **Archival data:** since 11 December 2026 the MPC only processes observations from public archives (e.g. DECam, code
   W84) if it has verified the submitter. MPC staff do this themselves; approval by the archival committee (SARC) is no
   longer needed. The MPC asks to put observations of particular interest first and to explain briefly why they
   matter; other archival submissions can wait for months. Read the current rules first:
   https://docs.minorplanetcenter.net/mpc-ops-docs/archival-submissions/how-to-submit-archival-observations/
6. Validate with the official IAU tools (in the image): `psvtoxml.py draft.psv draft.xml && valsubmit.py draft.xml`
   should print "submit is OK".
7. Submit with the MPC's test form first (submit_psv_test), then the real one (submit_psv).
8. Follow the observations with WAMO (MPC "Where Are My Observations", web form or
   `https://data.minorplanetcenter.net/api/wamo` with the observation IDs).

## Positions from stacks, and the MPC's planned checks

Our positions are measured on **stacks** of several exposures. `obsTime` is the mean mid-exposure time of the images in
the stack, so it usually is not the mid-time of any single exposure, and an object this faint may not be visible in any
of them. Each position says so in its `remarks` ("Shift-and-stack of N ... images along fitted motion; mean epoch").

The MPC is [building automatic checks](https://docs.minorplanetcenter.net/mpc-ops-docs/archival-submissions/how-archival-observations-are-validated/)
for archival submissions. As described in December 2026 (most of it not built, none of it in use yet), they look for an
exposure at the reported time and measure the signal at that place in it. Stacked positions could fail such a check
even when the object is real. To check one of ours, stack the exposures along the motion instead; we can give the MPC
the list of exposures for any object we report.
