# Autopilot

`python -m hunt autopilot tick`, run hourly by a host systemd timer (`deploy/systemd/`), keeps a DECam TNO search
going without supervision:

- ranks fields from the cached list of DECam sequences: several nights within a few days, close to the ecliptic,
  away from the Milky Way, many exposures, red filters first (`/data/plans/autopilot_tno.ecsv`);
- queues whole fields on the dashboard's job queue, within a daily budget of nights (default 3) so the archive is
  never pushed hard;
- keeps asking JPL and the MPC until every lead has an answer (below), pauses a day when the archive is down, and skips units that failed twice;
- optionally sends a phone notification (ntfy) when an unknown object is linked over more than one night.

Settings live in `/data/autopilot/config.json` (`enabled`, `nights_per_day`, `ccds`, `ntfy_url`, `ntfy_token`, ...).
`autopilot status` shows the ranking and the budget; `autopilot dry` does a tick without queueing anything.

## Every lead compared with known asteroids

`hunt/idcheck.py`. A search compares its 200 strongest candidates with JPL's catalogue and the MPC's published
observations. Leads beyond those, and leads of a search where a service did not answer, are done afterwards by
`mpc-check --next`: one search at a time, at most 2000 positions (20 MPC requests), `idcheck_gap_min` (30) minutes
apart, `idcheck_per_day` (40) times a day; objects seen on several nights first. No answer: again after 6, 12, 24, 48
and then every 72 hours, without end. A lead that has its answer is not asked about again. `idcheck: false` in the
config turns it off. The Automation page shows what is still open.

JPL can time out for images more than ten years old. Its documentation advises filters: such a question is split into
comets and numbered and unnumbered asteroids of three orbit sizes each, and a part that still times out into three finer
sizes the next time. Old nights and newer ones take turns. JPL allows one request at a time. Answered parts are kept for a week, so every try gets further.

## Other colour filters of the same night (`filter-check`, hunt/filtercheck.py)

Many nights were taken through several filters. An unknown lead found in one filter is looked for in the images of the others: a
flaw in one set of images does not come back at the right place in another set, a moving object does. Images that are on disk are
always used. Missing ones are downloaded only for unknown objects that the searches of two or more nights found, strongest first,
at most `filter_objects_per_day` (5) objects a day, one piece per job, within the usual archive limits. Results are rows of
`recovery_followup.ecsv`; the Review page shows them. Where g, r and i all show the lead, a colour picture is made.
It never counts as a second night.

How much proof it is (`scripts/filter_proof.py`, 2027-01-02; 60 searches, 8 nights, images on disk only):

| tracks | looks | seen | not seen | can't tell | seen in both other filters |
|---|---|---|---|---|---|
| named asteroids | 388 | 259 | 1 | 128 | 109 of 109 |
| unknown, linked with another night | 221 | 145 | 0 | 76 | 53 of 53 |
| unknown, one night | 2631 | 317 | 412 | 1902 | 124 of 208 |
| marked junk by hand | 1882 | 34 | 360 | 1488 | 8 of 94 |
| empty spots | 2647 | 2 | 1311 | 1334 | 0 of 417 |

"Seen" needs a peak above the noise control, a fitting brightness, and a spot within 3" of the prediction (that limit removed 9 of 11
chance finds at empty spots and kept 259 of 269 named asteroids; no empty spot of the 2023 nights passed at any limit). Most named
asteroids are brighter than the leads (only 27 looks fainter than magnitude 23 had a result), so "not seen" is a warning, not proof of
junk. "Can't tell": a star or a gap hides the spot, it lies outside the images, too faint, or no good noise control.

## Idle work (validation tests on saved images)

`hunt/idle.py`. The GPU is often free while the archive is slow or the day's budget of new nights is used. The
notify tick (every 5 minutes) then starts ONE validation test on images that are already on disk:

- **false-alarm test**: the same search with the image times shuffled (`--scramble`); every lead that still passes
  is a false alarm. Shown on the site's Testing page ("Scrambled time order").
- **depth test**: 300 fake moving objects added (`--inject 300`, magnitudes from the night's single-image depth
  -0.5 to +2.5, the protocol of the ordinary-night tests); `scripts/injection_summary.py` is rerun afterwards, so
  the Testing page's depth table updates.

Tasks: every non-archived DECam search with standard settings that has no such test yet (same night, CCD and speed
range), runs with the most leads first, all false-alarm tests before depth tests. Each runs as
`decam-run ... --offline`, which stops instead of downloading, and is only started if all its images and the
image list are cached. Rules: one at a time; only when no other job waits, a lane is free and the GPU lock is free;
at most `idle_per_day` (config, default 48) a day; `idle_work: false` turns it off; a task that fails twice is
skipped. Labels start with `[autopilot] [idle]`; the autopilot's hourly tick does not count idle jobs as busy.

### Repeating the old searches (`decam-again`, hunt/again.py)

Since 2026-12-30 a search also finds bright slow objects it used to hide, and objects that come onto the detector after the
first image. Every older single-night DECam search is repeated once with today's search, from the images on disk only.
It starts when no test is due and there are no new nights to search: the day's limit is used, the archive is out, or the
plan is empty (`again.no_new_nights`, set by the hourly tick). Slow-object searches go first. One job does up to 5 searches
and stops earlier when another job starts waiting. `reruns: false` in the config turns it off; a search that fails twice is
skipped.

The old search keeps its lead numbers, marks and follow-up. The repeat is written next to it as `<run>_again`, ARCHIVED.
Only leads that no old search of those images had are kept: per search in `/data/reruns/<run>.json`, all together in
`/data/reruns/new_leads.ecsv` (private: it holds positions). Everything after the search itself works from the saved tables, so
the comparison can be repeated without searching again (`decam-again --recompare`; records made with older rules are
redone by themselves).

- **The same object?** One rule in both directions (`again.relation`): within 5" in the middle of the time both tracks were seen,
  within 10" at both ends of it, and moving alike (30%, at least 1"/h). The limits come from 364 pairs of tracks of one named
  asteroid in two searches of the same images; all 81 asteroids that both searches named are recognised. Tracks that only cross, or where it can't be
  told, are kept: `crosses` names the old lead, `near_known` a known asteroid that comes within 30" (from the new, the old or
  another search of those images); such a lead is often a piece of its smear and comes last in the list.
  Tracks that were never seen at the same time are never called the same.
  "Seen" means images with data under the track, not the whole night: a track can enter the detector late, leave early or be
  masked. Searches since 2026-12-30 write this in candidates.ecsv (`mjd_first`, `mjd_last`); for older ones it is taken from the
  predicted places that lie on the detector, so masked images at the start or end still count there.
- **Reported:** a lead near a position somebody reported to the MPC stays in the list, at the very end, with the number of matching
  published positions (`reported`): the MPC compares places, not motion.
- **Checked:** the 40 strongest new leads per search are compared with JPL and the MPC. `checked` is true only when both answers are
  saved in the search's own tables; otherwise it is asked again after 20 hours, at most 3 times. Then the comparison is
  made again, so that a lead beside a newly named asteroid leaves the list.
- **What became of the old finds:** `known_confirmed` (same name again), `known_place_only` (something there that moves alike, without
  that name), `known_lost`, `known_gained`, and `leads_gone` (old leads not seen again).

New leads are not linked or followed up automatically; the daily summary counts them.

When nothing is left to start, the daily summary gets one line with how many of all old searches are really repeated, and
separately how many failed twice, miss images on disk, or were searched but not compared, and how many new leads have no answer from
JPL and the MPC yet. The names of the missing searches are in `/data/reruns/end_report.txt`. The line is sent again only when
it changes.

### Prototype search kinds (validated on cached images first)

Before the tests above, the idle list runs two new search kinds on every cached night. Their runs are written
ARCHIVED (`decam-run --prototype`, and always for `decam-multinight`): not on the site, not followed up, no MPC
check, until they are validated:

- **Fast movers** (40-150"/h, e.g. near-Earth asteroids): `decam-run --vmin-arcsec-h 40 --vmax-arcsec-h 150`
  (4x4 binned coarse search, ~590k velocities, ~9 min per CCD), each with a false-alarm test and a depth test with
  TRAILED fakes (`--inject-trailed`: a fake is smeared along its motion during each exposure; at 150"/h a 120-s
  image trails 5"). First field (DEEP 2022-08-23 c28): 50% of trailed fakes pass at ~25.3, 0 false alarms. The
  PSF-shape cuts rejected part of the trailed fakes (found 83% vs passed 61% at 25.0-25.5). Since 2026-12-15 the
  shape check also compares with the PSF smeared along the track's own motion during one exposure (`vet.trail_corr`,
  column `trail_px`): re-vetted on 3 fast-mover fields, passed fakes rose by 2-10 points per magnitude bin (DEEP
  25.0-25.5: 61% -> 69%; 2019-08-31 c28: now every found fake passes), scrambled false alarms 0/7/6 -> 0/7/7, real
  runs 22/40 -> 22/42 passing; asteroid-speed runs unchanged (DEEP c28 depth, known 3/3, 0 false alarms; 2019-09-01).
  What is left is the search itself: it scores a point-source PSF, so a faint streak loses S/N before vetting. The point-source depth of the 6-60"/h search also ignores trailing (2" at 60"/h).
- **Multi-night distant objects** (`decam-multinight RUN1 RUN2 ...`, `hunt/multinight.py`): the cached images of
  single-night TNO runs of one field and CCD within 4 days, aligned to one grid, each night differenced against its
  own median, all epochs (20 per night) in one stack, searched in `tno` mode (parallax correction at trial
  distances, then a linear search). 2019-08-31 + 09-01 c28: Nereid found at lh 2356 (single nights 323 and 2266:
  as expected for the combined S/N); depth m50 ~25.2 vs 24.5 / 25.0 single nights; scrambled 5 false alarms (lh <=
  12.4) vs 6 unknown leads, one at lh 22 (near the CCD edge in a bad-background night: unconvincing).
  2025-10-11 + 10-13 c28 (VR): with 100 fakes, m50 ~26.6 vs 26.1 / 26.2 single nights (+0.4, about the sqrt(2)
  expected); the first test with 300 fakes showed no gain (too many fakes crowd one CCD). 0 false alarms.
  2019-07-06/07/08 c28: the search hits its result cap (2,000,000 raw) even with 100 fakes, so its depth (~23.3) is
  not valid: noisy nights flood the raw list. Needs a per-night weight or rejecting bad nights before stacking.
  **Matched false-alarm comparison** (2026-12-21, `python -m hunt.mnreport [multi runs]`, read-only): a multi-night
  stack tries far more tracks, so noise reaches higher scores; each side is judged above the highest PASSING score of
  its own scrambled run (at least lh 10), depth m50 = 50% of its fakes pass above that. Single nights without a
  scrambled run are marked `*` (plain lh 10: not matched, no gain given). Until 2026-12-21 `decam-multinight` did
  not pass the image-cleaning options on (`--drop-noisy` default 0.2 was ignored; old runs used 'standard'); now each
  night is cleaned like a single-night run and run.json has `cleaning` (+ `dropped_per_night`).
  2019-08-31 + 09-01 c28 rerun with cleaning (`..._c28_clean`, `_clean_scr_scrambled`, `_clean_inj_inj300`, seed 1):
  scrambled false alarms 5 -> 0, real passing leads 6 -> 2, Nereid still found; m50 24.88 (old 24.76) vs single
  nights 24.25 / 24.91 (each above its own scrambled threshold): gain -0.03 mag, i.e. no deeper than the better
  night alone (theory for a night 0.6 mag shallower: only ~+0.16). Both passing leads are one-night tracks (all
  epochs from 31 Aug; the 1 Sep half expects lh ~2): a pass in a multi-night run is not multi-night evidence unless
  epochs of two nights carry it. 2019-07-06/07/08 (8 CCDs, old cleaning, search capped): scrambled thresholds
  10.7-37.2, m50 ~23.2 vs ~24.4 for 07-08 alone (plain cut): the capped 3-night search is worse than one good
  night. 2025-10-11/13 VR: m50 26.42 vs 26.03 / 26.17 (singles not scramble-matched). So far the method only
  helps when the nights are of similar depth and the search is not capped; it stays a prototype (ARCHIVED).
