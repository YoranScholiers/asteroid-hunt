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
