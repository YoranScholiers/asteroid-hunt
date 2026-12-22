# Follow-up integrity review

This branch is for offline validation against cfadfdb. It does not change blind-link tolerances, search thresholds, chain construction or the accelerated-motion model. Keep the production checkout and data separate. Never run a live tick, submit observations or publish the experimental results as part of this comparison.

## Replaying a private snapshot

Use the same worker image for both checkouts. Mount a private copy of runs and ades_drafts under a read-only snapshot root. Use no production data mount, no network and an isolated temporary directory. From each checkout run the same copy of the replay script with the corresponding package on the import path.

```sh
python -B -m unittest discover -s tests
PYTHONPATH=. python -B scripts/replay_followup.py /snapshot
```

The script reads cached tables, counts distinct observing nights in DECam drafts, and tests the matched-filter stack with synthetic moving signals and fixed-seed time scrambles using cached exposure spacing. It does not call identity services, write results to the snapshot, or establish catalogue completeness. Do not compare the number of provisional leads as a discovery count.

## Snapshot results

| Check | cfadfdb | Review branch |
|---|---:|---:|
| Eligible DECam runs | 229 | 229 |
| Existing fast follow-up rows retained for evaluation | 1,488 | 1,431 |
| Fast candidates before prior-report and manual-mark checks | 39 | 39 |
| Fast candidates with accepted negative duplicate checks | 36 | 0 |
| Conflicting identity case admitted | 1 | 0 |
| Known recovery controls counted from stored measurements | 53/116 | 53/116 |
| Edge injection peaks at least 5 in stack units | 0/80 | 80/80 |
| Full-track injection peaks at least 5 | 80/80 | 80/80 |
| Scrambled peaks at least 5 | 0/160 | 0/160 |

The new zero for accepted negatives is intentional. Old negatives lack proof of a correctly timed query. The 39 candidates in each column need not be the same objects. There were 15 slow lead records eligible for verification in the simulated replay. One of 51 historical combined drafts has measurements from only one observing night. No draft was modified.

The synthetic test sets the signal in matched-filter space, with one trial velocity and a small offset box. It deliberately isolates image selection. It does not simulate the survey PSF, evaluate detection depth or measure the false-link rate of the blind search.

## Targeted cached-image checks

Both versions used the same cached CCDs and masks, seed 1 and at most 20 target exposures. The CPU runs held the exclusive stack lock, skipped PS1 catalogue lookup, used temporary outputs and ran without networking. The comparison covers recovery signal and displacement, not recalibrated magnitudes.

| Case | Baseline S/N | Revised S/N | Result |
|---|---:|---:|---|
| Detector-edge case | 6.15 | 5.43 | Recovered in both. The selected mean uses 19 epochs. Offset changed from 7.57 to 11.06 arcsec. |
| Crowded-field false association | 4.39 | 4.39 | Inconclusive in both, control p99 of 40.55 |
| 2019 QE112 | 14.96 | 14.96 | Recovered in both, offset 3.42 arcsec |

## Before any adoption

- Keep originals and the private snapshot. A legacy offset mismatch invalidates reuse. Agreement alone cannot certify a legacy row. Reconcile stale identifiers in historical notes, holds, prior reports and drafts independently. Do not remap by numerical proximity.
- New forced recoveries carry a track fingerprint. New link tables and follow-up queue entries record the source generation. Replan changed generations after review. Historical rows and already queued jobs lack these guarantees.
- Slow recoveries join the identity workflow on new runs. Historical runs marked complete are not automatically requeued. Do not mass-retry queries. Review the affected objects first and use cached answers where possible.
- Multiple successful measurements from one night stop automatic draft assembly pending human reconciliation. This can defer legitimate multi-filter or overlapping-detector data. A successful fit does not independently confirm identity.
- No external notification or identity service was exercised. Validate the public export, notification delivery, outstanding identity checks, failure recovery and capacity on isolated data before deployment. Link competition, curvature, brightness and orbit residual calibration belong to the subsequent scientific review.

## Follow-up queue fixes (2026-12-21, branch fix/phase3a-followup)

A review of this branch found four problems in the follow-up queue. All are fixed. The tests are in
tests/test_fuqueue_rounds.py and fail on the code before the fix.

- **Fingerprint.** `provenance.generation()` hashed the bytes of candidates.ecsv. The identity check rewrites
  that file (status, known, jpl_*, mpc_dup), so every run that was identity-checked again failed its follow-up
  for good: neither retry nor enqueue_run could restart it. Now the fingerprint covers exposures.json plus the
  sorted id, mjd_mid, ra_mid, dec_mid, ra_rate and dec_rate values (only the columns that exist). It survives an
  astropy read/write round trip and is cached per file (inode, mtime, size). If the candidates really changed,
  the run's unfinished pieces become `stale` (kept, never run), the run state becomes `stale`, one
  daily-summary line is written, and `enqueue_run` starts a new round. The autopilot does that by itself after
  a revet, because a revet drops `followup_auto` and `needs_auto` picks the run up again. There is no loop: the
  new round marks run.json again. `retry` refuses such a piece with a plain message.
- **Failed piece.** A piece that failed twice blocked the wrap-up of its stage forever (no MPC check, no stage
  B, no notification). Now only queued and running pieces are waited for. When the last piece is the one that
  fails for good, a queued wrap-up is added in the same locked update. That happens in `_execute`, and also when
  `kick` gives up on an abandoned `running` piece. There is never a second wrap-up, and a wrap-up waits while
  its run still has pieces to do. A failed wrap-up stays failed until Retry. The number of left-out pieces
  goes to run.json `followup_auto.failed_pieces`, the daily summary, the Automation page and the run page.
- **Rounds.** Every `enqueue_run` starts a numbered round. Pieces carry the round and the fingerprint. Only
  current-round pieces count for the wrap-up, the warning and Retry. A piece that finishes after its round was
  replaced plans nothing more. Queues written before rounds (no `round` key) keep working as one round.
- **Alerts.** A lead that ends 'checks incomplete' is now remembered too (`checked: false` in
  /data/followup/alerted.json; old entries count as checked). If it is seen again and still unchecked, it
  goes only to the daily summary. When it is later fully checked, it gets exactly one urgent alert. Two leads
  of one object in one wrap-up get one alert (fully checked leads are handled first). The memory is saved only
  after the notification went out, and only for pushes that ntfy accepted (`autopilot.notify` now returns
  False on a failed push). A push that failed is not remembered and gets a WARNING line in the daily summary;
  the next wrap-up of that run sends it. Nothing re-runs that wrap-up by itself, so the daily-summary line is
  the signal to look. A crash before the push sends it again on retry. A crash after the memory was saved does
  not repeat the alert and does not rename the lead "same object as" itself. Memory entries match on label AND
  position: after a re-search renumbers a run, a new object under an old number gets its own entry and alert.
- **Round guard.** A wrap-up takes minutes (MPC queries, pictures). Before every write (run state,
  run.json `followup_auto`, stage-B plan, notification), it checks under the queue lock that its round is
  still the run's current one, and otherwise stops without writing. A changed fingerprint seen by a piece of an
  older round marks only that piece stale, never the newer round.
- **Link members identified after linking** (2026-12-22, review finding). links.ecsv keeps each member's
  status/known from link time, and the fingerprint above ignores annotations on purpose. So before acting on a
  link, `provenance.link_identity` reads every member's CURRENT row in its run's candidates.ecsv: identified =
  status KNOWN/REPORTED, a non-empty `known` or `jpl_match`, or `mpc_dup` > 0 (`jpl_possible` alone does not
  count, as before); a missing run, file or row is 'unknown' and never read as fine. A 'low' member is judged the
  same way: being below the cut does not block, being identified does. Used in: the new-link check (no alert,
  no draft, not marked as notified; unknown is looked at again on the next tick), right before the ades-link job
  is queued, when the ades-link job starts (it may wait for hours: exit 5 = expected outcome, one daily-summary
  line, no FAILED push; by hand `--even-if-identified` drafts anyway; our own MPC report coming back as
  REPORTED/mpc_dup does not block a redraft of our own object, a designation does), the dashboard's Needs you
  (listed apart under "Identified after linking" with what it is now) and the site's "seen on several nights"
  label. An unreadable candidate list no longer stops the notify tick. Not covered: an identity found only under
  another run of the same detection (TNO-speed and asteroid-speed runs of one CCD, mpc-check per run) unless
  `link` put both runs' detections in the same link.
- **No private names in pushes** (2026-12-22, review finding). Run names hold the field centre and run#id leads
  point at unconfirmed objects, and ntfy may be a public server. `autopilot.notify` is the one place that posts
  to ntfy (a test checks it), and it sends title and text through `names.public_text` before cutting them:
  run names and leads become plain words ('31 Aug 2019, detector 28 #189'), and field keys, RA/Dec (decimal or
  sexagesimal) and host paths are removed. Magnitudes, speeds, dates, trkSubs, S/N and counts stay. If the
  filter fails or something is left over, only a generic text goes out. The full text stays in the private
  logs and in digest.jsonl (now kept up to 2000 characters, cut only when sent). A failed job's push never
  copies a log line or its label: it gives the job's plain title, one of a few fixed reasons (archive
  unavailable, out of memory, files not on disk, a linked candidate could not be read, timed out or
  interrupted, stopped with an error) and the job id. Nothing else reads digest.jsonl, and the status page
  and the site don't use notification text.
- Automatic ADES drafts and renumbered tracks (2026-12-22 review). A re-search can give an old candidate number
  to a different track while an `ades-link` job waits. The autopilot reads links.ecsv again just before it
  queues a job and passes each member's candidate-list fingerprint as `--expect-generations`. When the job
  starts, it checks those fingerprints first. Neither our own MPC report nor `--even-if-identified` overrides
  that check. Then it checks current identity and other observers' other-night reports. After measuring, it
  checks again and writes nothing if any input changed. Exit 6 (`STALE_NOW`) is an expected outcome. It drops
  the link's claim, so a fresh `link` run judges the link again. A job started by hand, without
  `--expect-generations`, still drafts as before, but it also refuses if a candidate list changed while it was
  measuring. On 2026-12-22 all 230 live links matched their stored fingerprints.
- Follow-up wrap-up and newer tables (2026-12-22 review). The MPC check of recovery_followup.ecsv runs with no
  lock held. Before the result is saved, the round, the run's fingerprint and the table's content are checked
  under the table lock (`followup.table_lock`, which pieces also take when they merge rows) and the queue
  lock, and the save happens in that same step. If there is a new round or a new candidate list, the wrap-up
  ends and writes nothing. If only the table changed, it is checked again, up to 3 times. history/ copies are
  kept as before.
- Re-checking finished follow-ups (2026-12-22). Since Phase 3A, "2 nights · new?" needs the MPC duplicate check at
  the other-night position, done at mid-exposure times. Follow-ups finished before that rule read "checks
  incomplete". `followup-recheck run#id ... [--dry-run]` runs the same check (`mpc_other_night`) again, for named
  leads only. It covers their looks in recovery_followup.ecsv and recovery.ecsv, with one MPC CND call per run,
  2 s apart, and it stops after 2 failures in a row. Only rows that got an answer change (`mpc_dup_other`,
  `cnd_midpoint`). The save is under the table lock, only if the table and the candidate list are unchanged, and
  history/ keeps the old copy. It sends no alerts, makes no drafts or follow-up pieces, and leaves run.json
  alone. Same-CCD looks of slow leads (recovery.ecsv) are never "too far apart".
- Identity check of chosen candidates (2026-12-22). By default `mpc-check` checks only the 200 strongest
  candidates of a run. `mpc-check RUN --ids N ...` checks the named ones as well, even beyond that limit, and
  changes only their rows in candidates.ecsv and mpc_check.ecsv. The run's own `mpc_check` record stays as it
  was, and the partial check is added under `mpc_check_partial`. If JPL or the MPC doesn't answer, nothing is
  written. Unknown ids give an error. The candidate fingerprint stays the same, because only annotations change.
