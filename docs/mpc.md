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
5. **Archival data:** measurements from public archives (e.g. DECam, code W84) need approval from the MPC's
   Singletons and Archival Observations Committee (SARC). Contact the SARC member listed for that archive *before*
   submitting: https://docs.minorplanetcenter.net/mpc-ops-docs/data-and-services/sarc/
6. Validate with the official IAU tools (in the image): `psvtoxml.py draft.psv draft.xml && valsubmit.py draft.xml`
   should print "submit is OK".
7. Submit with the MPC's test form first (submit_psv_test), then the real one (submit_psv).
8. Follow the observations with WAMO (MPC "Where Are My Observations", web form or
   `https://data.minorplanetcenter.net/api/wamo` with the observation IDs).
