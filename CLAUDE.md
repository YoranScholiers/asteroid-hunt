# asteroid-hunt: notes for Claude

Read README.md and docs/ first: they document the pipeline, commands, calibration and DECam results. This file covers how
to operate the project and the rules that are not in the README. Private/infra notes: CLAUDE.local.md.

## Rules from the user (always apply)
- **Be polite to data archives** (IRSA, NOIRLab, JPL, MPC): minimal requests, cache everything, never flood.
  Limits live in `hunt/ztf.py` / `hunt/decam.py` (`_request`: ≥1 s apart for NOIRLab, backoff,
  stop after 5 failures) and `hunt/budget.py` (NOIRLab connections). Don't raise them. The user should email IRSA/NOIRLab before big campaigns.
- **Never submit anything to the MPC.** ADES files are drafts; the user submits by hand. `mpc-check` only queries.
- **No personal data in external requests** (User-Agent is `asteroid-hunt/0.1 (python-requests)`). Only JPL's sb_ident also gets the
  public project page as contact, which its rules ask for (user, 2026-12-29).
- No passwordless sudo: explain anything that needs sudo and let the user run it.
- `pip install iau-ades` was refused by the permission classifier: don't work around it.
- Jupyter (8888) and the dashboard (8890) stay bound to 127.0.0.1.
- Git: PUBLIC repo github.com/YoranScholiers/asteroid-hunt (MIT). Commit when a piece of work is done; push it without
  asking once it works and is validated (tests pass + checked on real data; user, 2026-12-14). Untested or
  unvalidated work stays local (commit or branch) until it is; cleanups (removing private/machine-specific info): push those automatically, and squash/force-push
  history so no private info stays in it (user's OK, 2026-12-13). Never commit secrets, hostnames, IPs or home-network details in tracked files. Those go in `CLAUDE.local.md` / `deploy/local/` (gitignored).
- The user wants work carried through to the end without stopping to ask.
- **Tests: extend before you add** (user, 2026-12-23). First look for a test in `tests/` that already covers the
  same behaviour and add your case there; write a new test only for a new kind of bug or behaviour, and a new file
  only when no file fits. Set-up comes from `tests/helpers.py` (temp folder, patches, pretend run, follow-up queue,
  local server). Never inherit from a class that holds tests: they all run again. Don't drop a test that guards a
  bug that really happened.

## How to run things
- **NOIRLab budget** (`hunt/budget.py`, 2026-12-23; NOIRLab's Sean allowed 8 connections in total, over all computers):
  config.json `noirlab_connections` (default 2, capped at 5 = `FAIL_STOP`, so one hiccup gives at most 5 errors) counts
  only while the job is covered by the work server's single download permit; without it at most 2. So <= 7 in total. Jobs
  queued on the PC itself take a permit with the `workserver` token (order: 'noirlab' lock first, then permit; the permit
  is a file next to the locks, so the next job takes over what a killed job left). While a [worker] download job is
  queued/running here, other local jobs download on its permit with 2 connections. Outage: any `ArchiveDown` writes
  /data/.locks/noirlab.outage.json and tells the work server: 24 h no downloads on any computer; a unit that ended with
  rc 3 goes back on the list without losing an attempt. Dashboard Resume ends it everywhere. Tests that call
  `decam._request` must patch `budget` (else they would pause the real thing).
  Files that leave out a dead CCD: `decam._shifts` learns the extension from the mask (0.2 MB, fetched before the image).
- Code in `hunt/` is mounted into the containers (no rebuild needed). Data: `$DATA_DIR` (.env) on the host
  = `/data` in the containers (runs/, decam/cache/, plans/, jobs/, links/, coverage/).
- **Run jobs through the dashboard queue**, which runs up to 2 jobs side by side (since 2026-12-14): heavy parts
  take the GPU lock (one stack in memory), downloads take a per-archive lock (`hunt/locks.py`: 'noirlab', 'irsa';
  also 'links'), so one job downloads while the other computes and each archive sees one downloading job.
  Lock order: never wait for the GPU lock while holding an archive lock in the same thread. Queue:
  `T=$(grep JUPYTER_TOKEN .env|cut -d= -f2); curl -s -H "X-Token: $T" -H 'Content-Type: application/json'
  -d '{"cmd":"decam-run","args":[...],"label":"..."}' http://127.0.0.1:8890/api/jobs`.
  Allowed cmds: `ALLOWED_CMDS` in `hunt/dashboard.py`. Job kinds (2026-12-14, `JOB_KINDS`/`pick_next`): download / network / local per
  command (new commands must be listed there, a test checks it); while a download job runs, a free lane starts the
  first queued non-download job, else FIFO. Logs: `$DATA_DIR/jobs/<id>.log`, status in `<id>.json`.
  Job ids use UTC; the host clock shows CET (+1 h).
- Quick CPU/network commands: `docker compose exec -T dashboard python -m hunt <cmd>`; the `kbmod` service is
  for Jupyter and is often not running.
- `docker compose restart dashboard` is needed after editing `dashboard.py` or `ALLOWED_CMDS` (`dashboard.html` is re-read when it changes, since 2026-12-15).
  It **kills running jobs**, so check that the queue is idle first (`/api/jobs`).
- **Memory: 31 GB RAM, shared with the desktop.** A TNO-mode DECam stack of ~130 exposures takes ~14 GB, an asteroid
  run ~6 GB. Never load two stacks at once: scripts that call `decam.load_sequence` (validation scripts, ades) must
  wait until the job queue is idle, not run beside a job. Check `free -g` before starting heavy work.
- **Dashboard speed** (2026-12-23): the Overview re-read ~400 tables every 10 s (5 s, ~50 s with three requests at once). Now
  `hunt/tablecache.py` parses a table once and keeps it in memory until the file changes (shared: never modify what
  `table()` returns; `dashboard.read_table` gives copies). Use it for every table the dashboard reads repeatedly; a
  database could replace it there later (user's wish: SQLite one day; the files stay the record). `dashboard.Shared`:
  one Overview answer for all tabs, dropped at every POST. The page never asks again while an answer is under way.
  Folder sizes (`du`) hourly in the background. First load after a restart ~6 s, then ~0.4 s.
- GPU lock: fcntl flock on `/data/.gpu.lock` (JSON holder info). Searches, revets and recover take it
  (recover downloads first, then locks). ZTF `run_unit` still downloads inside the GPU lock (todo if ZTF is used more).
- A search gives the GPU back (and frees its images, `vet.free_images`) before the lookups, the report and the JPL/MPC check
  (2026-12-29; not with `--views`, which needs the images). SkyBoT is asked in the background while the search runs
  (`vet.KnownLookup`). Checked on 4 real searches: candidates, fakes and 1726
  pictures identical. Because reports can now overlap: named locks 'skybot', 'mpc', 'coverage' next to 'jpl'. SkyBoT
  answers are kept 7 days in mpc_cache; a service failure raises, an empty table really means "nothing there".
- Orbit fit: Find_Orb is built into the image (offline, DE440). Automatic: `link` (also at the end of every
  `decam-batch`) gives each object seen on >= 2 nights a PRELIMINARY orbit from its track fits (hunt/orbit.py;
  links.ecsv orbit_* columns, /data/links/orbits/). Class ends in "?" when Find_Orb's U >= 9 (barely constrained).
  Measured astrometry: `python -m hunt orbit <ades.psv> [...]`. Orbits of unconfirmed objects are never published.
- **Failed jobs, without Claude** (user, 2026-12-27: saves usage, and nothing may depend on Claude). NOTHING starts Claude
  by itself; don't add anything that does. `hunt/failures.py` names the cause from the end of the log (`CAUSES`, from the
  failures that really happened); `autopilot.handle_failure` plans new tries (state.json `retry_queue`, run by
  `run_retries` in the notify tick once `_ready`; jobs that a list already repeats, `failures.retried_by`, are left to
  that list) and pushes only what the user can act on: disk full, graphics driver, memory still short after the retry,
  and unknown failures (with `public_key_line`), each at most once a day (`trouble_pushed`). The rest: daily summary.
  Expected answers (`expected_outcome`: ades-link rc 4-6, `--offline` with images not cached): daily summary.
  New cause = an entry in CAUSES with words from a real log + a case in tests/test_failures.py.
  Job page: what went wrong, **Try again**, **Ask Claude** (`autopilot.ask_claude` writes escalations/asked/<job>.json;
  host timer `asteroid-ask-claude`, 1 min, `scripts/ask_claude.sh`: read-only `claude -p`, 15 min, report on the job page
  + push). The old automatic queue (escalations/queue/) is no longer read or written.
- **New nights for the junk checker's exam** (`hunt/newnights.py`, 2026-12-27): counted once a day at 08:00 by the notify
  tick (Automation page), one push when there are enough (>= 6 nights > 4 days from every used night, >= 150 known
  asteroids, and at least one test with planted fakes and one with shuffled times, as run_exam.py wants; rules in leadcheck/exam/frozen/RULES.txt). Counts only: the user decides whether the exam runs. Open:
  `idle.tasks` makes such tests only for decam-run/decam-batch searches, not for `decam-night`, so new nights get none.
- **Code review fixes** (user, 2026-12-30: mistakes 1-14 of the review; 15-20 and the speed items wait): a night can hold several
  fields: tell searches apart with `names.field_keys` / `names.same_field`, never by night + detector alone. "Is this search
  finished?" = `bundle.finished` (a run.json with status 'incomplete' never is), the one definition. An unfinished run folder that is
  replaced goes to runs_superseded/<date>_unfinished/. `decam-night` exits 1 when ANY search failed; the worker sends what is
  finished and the next try gets only the detectors left (`ledger._narrow`). The worker keeps sending results for up to 3 h.
  `collect` keeps what it can't fetch in its state file (`waiting`, hourly, 24 tries). `update.sh` notes the commit the
  dashboard was started with (.git/update-state).
- **Identity checks keep trying** (user, 2026-12-28; `hunt/idcheck.py`, docs/autopilot.md): `mpc-check --next`, queued by the notify
  tick, until every PASS/UNCHECKED lead of a non-archived run has an answer from JPL AND the MPC (`mpc.unanswered` is the one
  definition). State: /data/autopilot/idcheck.json. Leads with an answer are never asked about again. When a run's last lead is
  answered its run.json `mpc_check` becomes complete, so the autopilot may then start its follow-up (downloads, usual limits).
  JPL never answered for 2013-2016 nights (400 s limit): `mpc._ask_jpl` splits those questions (7 parts at once, a part that
  still times out into 3 finer ones at the next try). JPL's rules: one request at a time ('jpl' lock), no repeated retries.
  Old and newer nights take turns.
- A night without any brightness calibration (`decam.NoCalibration`, 2021-09-07) ends `decam-night` with rc 0 and the line
  "night not searched: ...", so the work server doesn't hand it (and its download) to another computer. A detector whose
  images are empty (`decam.EmptyImages`, depth nan) is left out the same way: "detector N not searched".
- Dashboard **Reports** page (`#/reports`): ADES drafts (multi-night from `ades-link` in /data/ades_drafts, single-night
  in runs/*/ades) with copy buttons and orbit; registered submissions (`hunt/submissions.py`, /data/submissions.json)
  with MPC WAMO status, looked up read-only at most once per 20 h (cache /data/mpc_cache/wamo.json; the button forces
  at most 1/h). New unidentified multi-night links auto-queue `ades-link` (draft only, never submitted).
- Dashboard **Needs you** (2026-12-15): each unknown multi-night object can be put "on hold" with a reason
  (/data/on_hold.json, key = its sorted members): it moves to a folded "On hold" line and comes back by itself when
  the link changes (new sighting). The 6 objects of 2019-08-31/09-01 are on hold: "waiting for SARC".
- Dashboard **Automation** page (`#/automation`, 2026-12-14): autopilot state (on/paused, nights today, last check) with
  "Run check now" (queues `autopilot tick` as a job) and Pause/Resume (state.json `pause_until`); the follow-up
  FIFO with "Do next piece now" (`fuqueue.kick(force=True)`: skips the gap only, still one piece at a time, budget
  and pause respected) and Retry for failed pieces (`fuqueue.retry`). Run page: "Add to follow-up". Job page:
  "Start next" (job `front` field, see `pick_next`; still 2 lanes, local-before-download still applies).
  Never show config secrets there (`AUTOPILOT_SHOWN` whitelist). mpc-check no longer blocks the hourly tick.
- **Idle work** (2026-12-14, `hunt/idle.py`, docs/autopilot.md): the notify tick starts ONE scramble/injection test
  (`decam-run --offline`: DECam now stops instead of downloading) on cached images when nothing waits, a lane and
  the GPU are free; <= `idle_per_day` (12); `[idle]` jobs never block the tick or the site export. Injection runs
  refresh /data/validation/injection_depth.ecsv. First result: 2019-09-01 c35 asteroid-speed scramble = 27 false
  alarms (base run 69 leads, background flag): CCD 35 leads are weak evidence.
  Before those, PROTOTYPE kinds (ARCHIVED runs, user 2026-12-14): fast movers 40-150"/h (`decam-run --prototype`,
  trailed fakes `--inject-trailed`) and multi-night distant objects (`decam-multinight`, hunt/multinight.py;
  dashboard cmd, kind local). Results in docs/autopilot.md. Don't un-archive them before reviewing the tests.
  ARCHIVED runs are never linked automatically (`link.load_candidates` without explicit runs skips them; `_new_links`
  ignores links with an archived run): on 2026-12-15 prototype runs got linked and sent 11 'object on several nights'
  pings. An idle task that finishes without writing a run (fast search on a night with only long exposures) is
  marked done and not queued again (it looped 34 times that night).
- **Old searches are repeated** (user, 2026-12-30; `hunt/again.py`, `decam-again`, docs/autopilot.md): once each, with today's
  search, cached images only, by the idle work and ONLY when there are no new nights (state.json `no_new_nights`). Repeats
  are `<run>_again`, ARCHIVED; old runs are never touched. New leads: /data/reruns/. Stack reuse: the user said no.
- **What the search saw** (2026-12-14, `hunt/views.py`, OFF by default, user's wish): `--views` on decam-run/cfht-run/run/
  revet, or `views <run>` afterwards (DECam, cached images only, GPU lock, ~30 s + stack load) -> runs/<run>/views/:
  difference images, signal map (best score over the trial velocities per start spot, 8x8 binned on asteroid
  runs, per-frame cap 5 sigma), per candidate a stack along its motion / wrong direction / not moving + 2 GIFs
  (frames, growing stack); <= 24 candidates incl. up to 6 known objects. Private: shows positions, so never export
  it (a test checks export.py does not mention views). Dashboard run page: "Show what the search saw" button.
- Archiving a run (dashboard) asks for a reason, stored in `runs/<run>/ARCHIVED` as `archived <time> (<reason>)`.
- **Lead/link names** (2026-12-18): run names can hold `+` (multi_<night>+1n_...). Build or cut `run#id` leads and
  `+`-joined link keys ONLY with `hunt/names.py` (join_members, split_members, parse_member, safe_filename, url_part);
  tests/test_names.py fails on a hand-written split("+") / split("#")[...] / partition("#") in hunt/.
- `revet <run>` re-applies the cuts from `search_results.npz` (no search, no download). Use it after changing
  vetting code. Re-run injection/scramble runs too, to check that the change doesn't hurt completeness or false positives.

- **DECam reductions** (2026-12-15): NOIRLab often holds several reductions of one exposure (file-name suffix v1/a1/vx/ls10...;
  the API has no version field). `decam.find_exposures` keeps ONE product per exposure (`_version_rank`: vN > aN > other > lsN);
  before this, some nights stacked every exposure twice (two images at the same time -> ~100 junk leads per night).
  Guards: `stack_from_res` refuses two epochs < 1 s apart; sanity flag `doubled_exposures`; autopilot skips links
  that involve such runs. Affected runs were redone; the old ones are in $DATA_DIR/runs_superseded/.
- **Pause GPU** (2026-12-15): dashboard header button / `POST /api/gpu {paused, hours}` writes /data/.gpu.pause;
  gpu_lock waits while it exists, the worker takes no new units, idle tests don't start. Running work finishes its
  current step. `gpu_lock` also frees torch's cached GPU memory when released (two searches in one job hit OOM).
- **Updating a machine**: `scripts/update.sh` (pull, rebuild only what changed, wait for an idle queue, restart the
  dashboard, then recreate the worker: the worker shares the dashboard's network, so it must come after).
  `--check` = dry run, `--now` = don't wait. RTX 50 cards get torch cu128 (sm_120) at build time.
- **Example others can repeat** (user, 2026-12-27, for the MPC and other astronomers): `scripts/reproduce.sh` -> `hunt/reproduce.py`,
  docs/reproduce.md, examples/known-asteroids-2015-02-10 (known asteroids ONLY: never an example with an unconfirmed object).
  When a change to the search alters its result on purpose (new default cut, new library versions): run it, and if it says
  DIFFERENT, make a new expected.json with `--write-expected` and update the table in docs/reproduce.md. `HUNT_DEVICE=cpu`
  = search on the processor, only when asked for: a broken driver must fail, not turn into hours of work.
- **Pinned versions + monthly update check** (user, 2026-12-16): the worker image installs exactly
  `requirements-worker.lock` (pip constraints; taken from the image that ran the validated searches) and KBMOD's build
  tools from `requirements-build.lock`; KBMOD by `KBMOD_REF`, base images (CUDA, ubuntu, python-alpine) by digest in
  the Dockerfile. Never edit the locks by hand. `scripts/update_check.sh` (host timer `asteroid-update-check`, daily
  03:40, works only when the last check is >= 28 days old; `--force`, `--full`, `--candidate IMG`, `--refs N`) builds
  `asteroid-hunt/kbmod:candidate-<date>` + `server:candidate-<date>` with the newest versions (never :latest, never
  restarts anything), runs the unit tests in both images and reference searches (`--offline --prototype --seed 1`,
  ARCHIVED, names `*_upd<stamp>_cur/_cand`; GPU lock like jobs) on 2019-07-08 c27 (asteroid speeds) and the
  2013-08-06 Neptune field c28 (distant speeds), compares them (`hunt/updatecheck.py`: identical / same within small
  tolerances / different) and writes `$DATA_DIR/updates/<date>/report.md`. Push (normal priority) ONLY when an update
  passed everything and waits for the user's yes; else one line in the quiet daily summary. Adopting (only after the
  user's yes): `scripts/update_check.sh --adopt $DATA_DIR/updates/<date>`, run tests, commit, push, `scripts/update.sh`.
  Candidate images are never deleted automatically (~23 GB each, mostly shared layers): mention old ones to the user.
- Dashboard job lists show plain words (`hunt/jobwords.py`: title = why it runs + what it does, where, what/why/result
  sentences per kind in `KINDS` (also the list "What do these jobs mean?" on the Jobs page), one sentence per option; follow-up pieces
  read from their first log lines); the exact command is on hover / under "exact command". New options: add words there.
- **Image cleaning default** (user, 2026-12-16): DECam searches leave out the noisiest 20% of a night's exposures
  (`decam.DROP_NOISY` = `--drop-noisy 0.2`; `--drop-noisy 0` = the old 'standard'). It won both A/B sets (asteroid and
  distant-object speeds: deeper, fewer scrambled false alarms, known objects kept). Every run records its cleaning in
  run.json `cleaning` (method name + options; missing = made before 2026-12-16, 'standard') and in the log
  ("image cleaning: ..."), so runs can be found and redone with another method. Checked: a default run of 2019-07-08
  c27_mba is identical to the A/B drop run. Rule (user): an A/B option becomes the default only after MANY tests with
  consistently fewer false alarms and the same or more finds, not after one win.
- **Keep movers** (`--keep-movers`, `decam.moving_pixels`): DEFAULT for new single-night DECam searches
  (user's yes, 2026-12-30; `--no-keep-movers` = off; not CFHT / multi-night: untested), recorded in `cleaning`. Older runs keep
  their own mask when reloaded, and idle tests search the way their run did (`idle._same_method`); the repeatable example is pinned to off. A slow bright
  asteroid leaves a smear in the night's median; the star mask then hides the asteroid itself (2017 HJ27, 2008 UK208 on
  2021-09-09: 100% of the path). The option spares smears that move between parts of the night. Fakes added after the cleaning
  never see this: test it with `--inject-raw` (fakes go in before it). A/B: `scripts/search_ab.py movers pick|run|table`.
  A/B 2026-12-30, 25 searches (17 slow, 8 fast; 7500 fakes): lost 35, gained 794, nearly all bright and slow (slow 52.6 -> 67.3%, fast
  78.0 -> 78.4%); false alarms 1 -> 1; +6 s per search. No loss for faint objects: 8 slow searches with only faint fakes lost 1,
  gained 3 of 2400 (the few faint ones lost in the first set were crowded out by its bright fakes). With today's code HJ27, UK208
  and 2008 SB160 are found AND named (`*_ab-finalmov`); 2011 VQ14 still too.
- **Cloud check** (`--cloud-check`, `hunt/clouds.py`, 2026-12-22): OFF by default, recorded in run.json `cleaning`
  (`cloud-check v3`). Leaves out cloudy exposures on nights where >= 1/3 look cloudy, at most 5% of the signal. A/B v3 on 4
  cloudy nights (21 searches, `scripts/cloud_ab.py`, runs `*_ab-now*` / `*_ab-cloud3*`; `*_ab-cloud_*`/`*_ab-cloud` = v2):
  false alarms 37 -> 16, fakes lost/gained 172/381, but 2019-07-07 loses depth (52/15), so not consistent enough for the
  default (user's rule). Known weak spots: real objects near the limit of 10 usable images (2015 KY108, 2019-07-06 c29 #40),
  and the signal left out on 2019-07-07 is ~7%, not 5%. The limits were tuned on these nights: judge it on NEW cloudy
  nights, don't tune further on the same ones. Not tested at distant-object speeds.
- **Other colour filters of the same night** (`filter-check`, `hunt/filtercheck.py`, user's yes, 2027-01-02; docs/autopilot.md): unknown
  leads looked for in the other filters of their own night; images on disk always, downloads only for unknown two-night objects, 5 a
  day (`filter_objects_per_day`). Never a second night, never hides or marks a lead ("not seen" can be too faint). Same-night looks count
  as seen only within 3" (`followup.SAME_NIGHT_ARCSEC`). Test: `scripts/filter_proof.py` (named asteroids 259 seen / 1 not, empty spots
  2 / 1311). State: /data/followup/filters.json; `filter-check --list` shows what is left.
- **Dot check** (`--dot-check`, `vet.dot_check`, 2026-12-27, user reported lead 2019-07-05 c27_mba #47): DEFAULT for new
  single-night DECam searches (user's yes, 2026-12-27; `--no-dot-check` = off; not CFHT / multi-night: untested; older runs keep
  their cuts in a revet, see `cli.dot_check_on`; run.json settings.dot_check = what was used). Rejects leads with light beside them (stripes at detector edges under cloud, uneven sky);
  column `beside` is always written, also when it is off. Numbers in docs/decam.md, `scripts/dot_ab.py
  run/table` compares finished searches; `revet <run> --dot-check` applies it to one (rewrites the run and renumbers
  leads: never on runs with the user's marks). The limit 0.5 was not tuned: 0.3 loses 2% of fakes at lh < 15.
- 2019-07-05 (cloudy, stripes; ~1430 junk marks by the user) is a new cloudy night for the cloud check: c28_mba A/B leads
  149 -> 9, false alarms 79 -> 2, fakes lost/gained 13/6. 
- **Known names from the JPL backup** (fixed 2026-12-27): when SkyBoT was down, `known_from_jpl` took the error of
  sb_ident's rough first pass (~4 degrees) as position uncertainty, so every lead within 10' moving alike became KNOWN.
  Now 20" (second-pass positions: 99% of 633 detections within 2.6"); a first-pass-only answer counts as "not checked".
  32 older searches repaired 2026-12-28 (user said yes): `scripts/repair_names.py list|look|apply` removed 3130 wrong names
  (dot check first; lead numbers and marks unchanged): 281 leads came back. Old names: run.json `names_repaired`,
  old files `*.bak-names`. With SkyBoT itself a large posunc
  still widens the radius to at most 10' (that uncertainty is real), but since 2027-01-01 (user) not for a lead whose track never touches
  a passing lead within 20" that has the name already: an asteroid is in one place. Old searches: `repair_names.py ... --elsewhere`.
- **Junk marks + quieter site** (user, 2026-12-16): the public site shows only leads seen on two or more nights or
  identified (`export.SHOWN`), plus leads named in finds.json; the rest is one "Not shown: N ..." line (site.json
  `hidden`), without object pages or pictures. The dashboard "junk" button (label 'artefact' in runs/<run>/notes.json,
  `hunt/marks.py`; click again = undo) hides a lead from the site and the follow-up queue but NEVER deletes it (needed
  to test later filter versions against these marks). Junk-marked leads are still linked: a link with one is called
  out ("marked junk by you: mistake?") in notifications and on Needs you. Dashboard **Review** page (`#/review`,
  `/api/review`): unlabelled unknown leads one by one, keys J junk / K keep / S skip / U undo.
- **One count of nights on the site** (user, 2026-12-27: 4 nights on the dashboard, never more than 2 on the site):
  `export._linked` + `_count_nights`: nights where a follow-up found it + nights whose own search found it (links.ecsv).
  Lead fields `nights`/`dates`, status "N nights · ...", groups on the front page sorted by most nights, "Seen on several nights"
  from the same list. Links not counted: with a junk-marked member, old lead numbers, two-night links with a member below
  the limit or an asteroid's name on only one night. Chance test (every night shifted a few arcmin, linked again, 18
  nights): unknown on 3+ nights 10 real vs 0.3 by chance; two clear nights 72 vs 6. A two-night link
  alone is weak evidence ('needs a closer look'). Trial exports: on a COPY of the data (export can write run.json).
- **Site design = the list** (user's choice 2026-12-27; previews in $DATA_DIR/mockups/2026-12-27): front page groups by
  `export._plain` (ours/new/check/seen/known), one row per object, clearest picture first (`_present`), plain words, own font
  (hunt/site_font.woff2, OFL: no outside requests). **Addresses must keep working** (user): object.html?k=&id=,
  night.html?d=#key-id, index.html#q=&n=&g=&s=, method.html#evidence, nights/*.html, objects/*.html, testing/status. Leads in
  submissions.json keep their page whatever their mark (`_own_keys`): the MPC has those addresses. The automatic "Finds"
  texts are gone; finds.json only feeds the reported asteroid (top row + "What we know" on its page) and one-night candidates.
- **Likely junk last on the Review list** (user, 2026-12-29, `hunt/leadsort.py`): the trained checker only ORDERS the list
  (stable sort, note on the lead); it never hides, marks or feeds anything else. It failed its exam on ten unseen nights
  (28 Dec: 5 of 307 known asteroids called junk, limit 1%; 17 of 21 certain false leads caught): don't let it hide leads
  without a new exam on new nights. Files in $DATA_DIR/leadcheck/sorter/ (private; made with the versions in
  requirements-worker.lock). Missing or unreadable after a library update: normal order, and the page says so.
  Marks made since then are not independent of the checker (its opinion is shown): never score it on them.
- **Second look at the marks** (user, 2026-12-31; `leadsort.second_look`, Review page `?pile=second`): J and K marks that the
  checker contradicts, or J marks on what now has an asteroid's name, strongest first; J marks scored below 0.5
  (`leadsort.SURE`) only behind a link. Changes nothing by itself; marked again =
  `again: true` in notes.json, not offered again. Marks from before the run's last search are left out. The checker learned from
  earlier marks, so a mark that is not in the list is not proven right; `again` marks saw its score: never score or train on them.
  A weaker lead with the same asteroid's name as a stronger KNOWN one in the same search, whose path comes within 10 px
  of it at some moment (`names.copies`, user, 2027-01-01; the name alone is not enough: one name can sit on separate objects), is shown as
  "copy of #N" on the run page and only named, not offered, in the second look. Marks and names are never changed by it.
- **Phone alerts for two-night leads** (user, 2026-12-16): one ntfy push per lead (`followup._lead_alert`): plain title,
  no run names, text with date/detector/mag/speed, and a tap link (ntfy `Click` header) to the lead's public object
  page, built from config `site_url` (private, in config.json) + the salted run key. No `site_url` = no link.
- **Site pictures** (user, 2026-12-16, display only): `vet.plot_site_sheet` writes cands/<id>_site.png (+ .json) next to
  the full sheet: the two stacks, partial stacks along the night when single images can't show the lead (each ~S/N 5),
  then (only when no partial stacks are needed) single images that are clear (<= 20% blanked within 4 px) and deep enough (expected S/N >= 4.5 from that
  image's maglim), one brightness scale in noise units. The site uses it (`export._site_sheet`; runs without it: only
  the two stacks). Other-night looks that are 'too shallow' or mostly blanked (recover `masked_frac`/`masked_centre`)
  show a grey "nothing usable" box (`export._usable_look`); verdicts and evidence unchanged. Full sheets stay on the
  dashboard. Old runs: `scripts/site_pictures.py <run...>` (kbmod service, cached images, GPU lock; writes ONLY
  cands/<id>_site.*), not a revet: a revet rewrites run.json and drops `followup_auto`, so the autopilot would redo
  the whole follow-up (downloads, pings). Done 2026-12-16 for the 11 runs with leads on the site.
- `decam-night` skips CCD/mode runs that already finished (`--redo` forces). `ades-link` exits 4 when a night is too
  faint to measure: that goes to the daily summary, not a FAILED push. New links are pushed as ONE grouped message.

## Validated numbers (don't regress)
- ZTF: lh_min 10, 0 false positives, 50% depth ~21.8 mag, astrometry O−C ~0.04″.
- DECam (2022-08-23 DEEP, CCD 28/40/47): known objects 3/3 MBA + 3/3 TNO. 50% depth ~25.9 (asteroid search)
  and ~26.6 (TNO search; was ~26.2 with the fixed refine limit). 0 false positives in scrambled runs (asteroid search + 3 TNO-search seeds). ADES
  O−C 0.06″. Recovery of 2019 QE112 on 2022-08-21 at S/N 15 (expected 16.4).
  Runs: `decam_2022-08-23_357.5_-2.7_c{28,40,47}`, `_c28_mba`, `decam_c28_{mba,tno}_inject_inj300`, `*_scramble*`.
- Speed (2026-12-12): `stack.reproject_bilinear` (coarse-grid WCS mapping, exact fallback) replaced `reproject_interp`
  in both loaders: ~10–15x faster per image, same pixels. DECam asteroid searches (vmin >= 6"/h) default to a 4x4
  binned coarse search: CCD 28 in ~2 min instead of ~29 (same 18 tracks, known 3/3, 0 FP, depth ~26.1 vs 25.9:
  `decam_c28_mba_bin4*`). TNO-rate and ZTF searches keep 2x2 (4x4 not validated there).
- `mpc-check` answers are cached for 7 days in `/data/mpc_cache` (revets don't re-query JPL/MPC); MPC CND is sent
  in chunks of 100 (a ~500-record GET body got HTTP 400); JPL read timeouts are not retried (server busy).
- DECam loader (2026-12-12): 64-px background fit per difference epoch; exposures without MAGZERO are registered
  (affine star fit) and scaled on the stars instead of dropped; search limits adaptive with a WARNING +
  `run.json` `search_caps` when still hit. Revalidated on DEEP c28 (`decam_c28_*_bkg*`): same candidates,
  known 3/3, 0 FP, TNO depth now ~26.6. Test field with Neptune + clouds: `decam_2013-08-06_336.4_-10.6_c28*_v3`.

- TNO speeds on ordinary (non-DEEP) nights: scrambled-time tests on 2019-08-31/09-01 c28 gave 4 and 2 false
  positives, all lh <= 13.75 (real runs: 12 and 11 unknown). Not a cut change (DEEP: 0 FP at lh 10, depth 26.6):
  info flag `weak_candidates` (lh < `sanity.WEAK_LH` = 14). Only a second night confirms them.
- ADES (2026-12-12): `fit_psf` flux/S/N now from a fixed-width PSF fit (the free-width error made faint S/N ~3x
  too low); positions unchanged. `ades --trksub` gives the nights of one linked object one id; DECam header
  `observers: auto` / `band: auto` are filled from the images. Header filled: Y. Scholiers (submitter, measurer).
- In-night rates are ~3% higher than the between-night motion for real asteroids too (link 2, a reported object):
  systematic, not a sign of a false link.
- Sanity flags (`hunt/sanity.py`) are written to run.json after every search/mpc-check and shown on the dashboard;
  check them first when looking at a run. `decam-batch` links all DECam runs at the end.

- Public read-only site: `export-site` -> /data/site -> a host timer copies it to the web server (see
  `deploy/`). Unconfirmed candidates' positions are withheld on purpose (user's choice): keep it that way.
  Never expose the live dashboard. Archived runs are left out (validation duplicates archived).
  Since 2026-12-14 the site is JSON data (`data/`) drawn by `hunt/site_app.js` (docs/decam.md): runs only appear
  under a salted key, and `export.leaks()` refuses an export that holds a lead's RA+Dec or a run name. New fields
  for leads must stay free of positions/times; extend tests/test_export.py when adding any.
  Evidence is worked out automatically since 2026-12-14 (`export._evidence`; Method page "How sure we are"): evidence
  strong/good/weak per lead from separate sightings (night x filter, S/N >= 7), clarity (S/N >= 10; >= 25 alone),
  independent detection by the other night's own search, and detector trust (scrambled-test false alarms >= 10 ->
  a sighting there only counts from S/N 20). Checked: known asteroids found again all strong/good; 1 Sep CCD 35 leads
  weak. finds.json now only adds hand-written text (reported/confirmed entries, overrides, single-night candidates).
- Public **status page** (2026-12-14, `hunt/status.py`): the notify tick writes site/status.html + status.json
  (`status-page --print` by hand). ALLOW-LIST only: never copy log text, labels, args (except a `--night` date), run
  names, paths, hosts or config into it; log lines only map to fixed step names (`STEPS`) + integers. New fields
  must be added to the snapshot explicitly and to the leak test (tests/test_status.py). New commands need words in
  `status.WHAT` (a test checks it).

- **Work server + worker** (2026-12-15, first version, NOT deployed): `hunt/ledger.py` (SQLite: units with claim
  expiry + 2 attempts, per-archive download permits over all workers, heartbeats), `hunt/server.py` (stdlib HTTP,
  per-worker tokens, POST only), `hunt/worker.py` (stdlib, runs on the host; OUTWARD connections only: server + local
  dashboard). The worker re-checks every unit (fixed kinds, plain-word args, no --out/--save/... flags), holds a
  permit for download kinds (not with --offline), sends back fixed fields only (job id, status, rc, seconds), never
  log text. Validated end-to-end on 2026-12-15 with real cached jobs (photcal, colour-image; a refused unit ran
  nothing). Templates: deploy/workserver/ (container ~14 MB RAM, capped 128 MB). Deploying it needs the user's OK.
  Two images (user, 2026-12-15): Dockerfile targets `server` (python:3.13-alpine, stdlib: server + worker agent,
  asteroid-hunt/server) and `worker` (default, asteroid-hunt/kbmod); `scripts/build_images.sh` tags both with the
  git version. docker-compose.yml services `workserver` / `worker` (profiles, off by default); the worker container
  uses `network_mode: service:dashboard` (dashboard on 127.0.0.1, Host check unchanged) and `--exit-after 5`.
  Tested locally 2026-12-15: server image + worker image ran a real photcal unit (job 20261215-092348-069, done).
  HUB (user, 2026-12-15: "clients work and feed the results back to the NAS"): after a decam-run/cfht-run unit
  (with --name) the worker uploads a result bundle (`hunt/bundle.py`: run.json, tables, cands/ tracks + stamps;
  never images, views/, logs; checked on both ends) to `/api/upload`; the server keeps it in <db dir>/results/.
  The home PC (admin token in config.json `workserver`) collects new bundles every notify tick (`hunt/collect.py`)
  into /data/runs (ORIGIN.json notes the worker; runs it already has are skipped), then queues `link`.
  `workserver.feed: true` makes the autopilot add new-field searches as units (decam:<night_ra_dec_cNN>:<tno|mba>)
  instead of a local decam-batch; failed units go to the plan's .failed (twice, so they're skipped).
  LOST WORK (2026-12-21): the heartbeat answers {units, permits} still held (older servers: {}); the worker stops the
  dashboard job when its unit is gone (step returns 'lost': no finish, no upload), and when only the permit is gone it
  asks a new one at once, else stops the job and starts it again with a permit. Hub out of reach for PERMIT_S also stops
  downloads. Ledger table `history` keeps claimed/resumed/expired/lost/done/failed/retry per unit (admin `/api/history`).
  Windows/Docker Desktop workers: deploy/windows/ (compose override with Docker's GPU access, RTX 50 = CUDA 12.8,
  sm_120; not tested on real hardware yet). New workers sign up with a one-time code (admin `/api/enroll-code`,
  `python -m hunt.collect --enroll-code <name>` on the home PC; `scripts/join.sh <server> <code>` on the worker
  writes .env + worker.json): no secrets are copied between machines.

- Autopilot (`hunt/autopilot.py`, 2026-12-12): host user timer `asteroid-autopilot.timer` runs
  `python -m hunt autopilot tick` hourly in the dashboard container. Config `/data/autopilot/config.json`
  (enabled, nights_per_day=3, ntfy_url, ntfy_token, ...; mode 600, never print or log the token), state
  `/data/autopilot/state.json`. Ranks fields for TNOs (multi-night within 10 d, |beta| <= 15, |b| >= 15, depth, filter VR > r > i > g) into `/data/plans/autopilot_tno.ecsv`, queues
  whole fields within the daily night budget, retries a failed identity check once, pauses 24 h on archive outage,
  skips units that failed twice; choice of nights (2026-12-25, tests/test_night_choice.py): nights with < 10 usable images
  in one filter are never picked but kept in plans/short_nights.json for tests when there is nothing else to do (user);
  nights given to the work server are remembered in state.json `fed` and not picked again; those still to download from
  an earlier day take a place of today, so a day never downloads more than nights_per_day new nights. Images that arrive
  but can't be read (`decam.is_broken`, cache/broken.json) are left alone for 30 days after 2 tries; so are images the archive gives only server errors for while other files arrive (`decam.FileRefused`, bug fix 2027-01-01: one such image was taken for an outage and stopped all downloads four days in a row); no new night searched for 2 days = one push per stall (`autopilot.check_stall`); only nights that still need archive files count against nights_per_day (2026-12-15, `_needs_download`). `autopilot status` shows the ranking; `autopilot dry` = tick without queueing.
  ENABLED 2026-12-13. Notifications: host timer `asteroid-notify.timer` runs `autopilot notify` every 5 min
  (finished manual jobs with a short summary, new multi-night objects): no need for Claude to watch jobs. Fields = nights within 4 days in total (one CCD is 9'x18': a TNO at ~3"/h stays on it,
  main-belt asteroids leave within a day, so they link only on consecutive nights).
  2025-10-11/13 VR pair (depth ~26.8): one weak TNO-speed candidate per night (lh ~10.8), not the same object;
  night-1 #26 absent on night 2 -> noise. No asteroid common to both nights (expected, see above).

- **SkyBoT's speeds** (bug fixed 2026-12-29): its positions are for the station but its speeds for the Earth's CENTRE, up to
  ~2"/h off, so slow asteroids that were found did not get their name (rule: max(30%, 1"/h)). `vet._with_rotation` adds the
  Earth's rotation; within 0.07"/h of JPL Horizons on 6 objects. JPL's own speeds (sb_ident, `mpc-check`) were always right.
- **Fair tests:** SkyBoT's `posunc` says nothing about a bad orbit (0.001" for 2005 GW210, whose place JPL can't tell at all).
  An asteroid that was missed is looked up in Horizons (`vet.orbit_uncertainty`, kept): 3-sigma error > 60" = not counted as missed.
  known_objects.ecsv: `orbit_poor`, and `usable` = share of its path that had data (low = hidden by a mask or a gap).
- **Linking two nights** (`link.link` method 'rotation', 2027-01-01; 'straight' = the old way): a night's speed includes the Earth's
  rotation (up to ~2"/h), so the old straight line was ~25" off after 1 day and ~90" after 2, against ~2" now (median of known
  asteroids): mean speed of both nights, 1/distance fitted (`link.misfit`). Settings chosen on 2019, checked on the other nights
  (`scripts/link_ab.py`, 20 shifts): known pairs linked 2019 84 -> 99 of 133, others 110 -> 133 of 153; chance links 109 -> 26 and 54 -> 17;
  9 pairs the old way had are lost (badly measured speeds). Different names are never linked.
- **Completeness, recounted 2026-12-30** (all non-archived single-night DECam searches; tables in
  /data/validation/completeness_recalc/). Faster than 6"/h: 859 expected - 8 (JPL error > 60") - 5 (JPL gives no error, no light at the
  predicted place) = 846 fair, 824 found (97.4%). Slower: 44 - 12 (Neptune and moons, no longer counted) - 2 (JPL error) = 30 fair,
  21 found (70%) + 1 found but rejected (2008 SB160, too few usable images). Fast misses (22): 15 masked or in a gap for > 70% of
  their path, 1 too faint, 6 below. Slow misses (8): 2 hidden by their own smear (--keep-movers), 2 behind a star, 4 too faint.
- **"Found" is not "would have been a lead"** (review, 2026-12-30): the numbers above count a known asteroid as found when the search saw
  it, also when its track fails the cuts (too few usable images, near a mask). known_objects.ecsv has `passed` since then
  and run.json `known_rejected`; an unknown asteroid with such a track is never shown. Say which of the two you quote.
- **MPC question at the time of an image** (review, 2026-12-30; `mpc.image_positions`): epochs of 2, 4 or more images added together have a
  mean time between images; the MPC compares within 60 s, so "not reported" meant nothing there (Nereid 2013-08-06: 0 matches before, 7
  now). 84 old searches are marked (`scripts/mpc_wrong_times.py`, mpc_check.ecsv meta `wrong_times`): their leads count as not
  asked, and the identity checks ask again at their usual pace.
- **Blind spot** (found 2026-12-30): the coarse search tries tracks that START on the detector, so an asteroid that comes in after
  the first image is never found, however bright: all 6 clearly visible, mostly unmasked misses (S/N 106-651) came in this way.
  `--mid-start` (DEFAULT for new single-night DECam searches since 2026-12-30, user's yes; run.json settings.mid_start; `--no-mid-start`
  = off; not CFHT / multi-night: untested) tries tracks that are on the detector at the MIDDLE image:
  a track seen in at least half of the images is there then, so nothing is left out, with the same number of trials. The fakes had
  the same blind spot (all started on the detector): test with `--inject-anywhere`.
  A/B (`scripts/search_ab.py mid`, 20 searches, 6000 fakes): fakes that come in later 9 -> 78 of 97; fakes that start on the detector
  4244 -> 4262 of 5903 (144 lost, 162 gained: other trial tracks near the limits); false alarms 19 -> 12 (without the cloudy
  2019-07-05: 4 -> 5); known asteroids +1 -1 (both at the limit); search time +2%. All 6 missed asteroids found and named.
- **Clear dot** (`--clear-dot`, `vet.clear_dot` + `vet.clear_sky`; DEFAULT for new single-night DECam searches since 2027-01-01, user's yes;
  run.json settings.clear_dot; `--no-clear-dot` = off; not CFHT / multi-night: untested): a track that fails ONLY on too few images or on
  running beside masks passes after all when it is strong (lh >= 12), round (psf_corr >= 0.7), above zero in 4 of 5 images, seen in at
  least 30% (and 6) of the images and has dark sky around it (beside <= 0.18). Column `clear_dot` in candidates.ecsv (`second` in the test
  runs); `passed` = the final verdict, also for known objects. Limits chosen on 622 saved searches, the sky limit after 25 extra
  false alarms on the cloudy 2019-07-05, then tested on 16 fresh fields (`scripts/cuts_ab.py`): known asteroids 37 -> 47 of 53, fakes 2981 ->
  3513 of 4800, false alarms 346 -> 348, unknown leads 546 -> 561. Slow objects: fakes up, known ones unchanged (of 46 sightings 14
  rejected, most at the strength limit). Tracks must still pass the coarse search (half of the images).
- **More than ~75 images in one fast search**: psi/phi are made after the coarse search and kept in 16 bits when they fill half of the
  card (`search.PsiPhi`, run.json `refine_bits`); same 22 of 22 passing tracks as in 32 bits, lh within 0.1%. Below that nothing changed.
- Validation with known objects (2026-12-13, all non-archived, non-calibration runs; local data only, summary in
  /data/validation_known.json): 48 known objects inside the image and searched speed range, 16 runs. Fair tests
  (discovered before the night): 41, found 40. The one miss (2008 VJ104, 2015-06-01) is fainter than its catalogue V:
  an object of the same V (2007 ES65) is clearly detected that night. The other 7 misses/exclusions were discovered
  after the night (orbit extrapolated: 2023 TW161 SkyBoT vs JPL 30 deg apart). `vet.discovered_after` now leaves such
  objects out of "expected"; `sanity.review(run, code, note)` marks a looked-into flag (dashboard: "explained").
  Forced measurement along SkyBoT tracks (ades.measure_nights) only works if the prediction is within ~1"; SkyBoT
  positions are often 2-3" off, so do not conclude "not there" from it alone (view the stacked image).

- Ordinary-night validation (2026-12-14, docs/decam.md "Ordinary nights"): 50% depth = maglim_median +1.12
  (asteroid) / +1.15 (TNO) mag over 10 nights each; astrometry vs Horizons median 0.10", p90 0.23" (107 positions,
  38 objects; high-S/N formal errors too small -> keep --rms-floor 0.15); TNO direction test: known 21/21, scrambled
  FP 1/7, unknown leads 24/77 possible. Since 2026-12-14 a warning flag (`impossible_motion`, hunt/motion.py), not a cut. JPL fallback for SkyBoT (vet.known_from_jpl, returns
  a QTable) fixed the 2025-10 runs: their 23 "leads" were mostly tracks of 10 known asteroids.

- Automatic follow-up (2026-12-14, `hunt/followup.py`, `decam-autofollow`): the autopilot queues it for finished
  searches with unknown, unflagged leads (step 3b, before new fields, max `followups_per_day`=6 runs/day, newest
  first; run.json `followup_auto` marks done/error). Stage A: other nights +-3 d, discovery filter, cross-CCD, <= 4
  CCD groups x 20 exposures; slow leads: plain recover on the same CCD. Stage B (found again + unknown): +-7 d, all
  broad-band filters incl. the discovery night, colour picture (g, r, i), MPC CND at the other-night positions
  (`mpc_dup_other`; CND time window max 60 s, 90 gave HTTP 400); ntfy for each "2 nights · new?". The site reads recovery.ecsv + recovery_followup.ecsv: one-line
  lead status, side-by-side pairs, a static page per followed-up lead (site/objects/). A follow-up peak that
  coincides (< 5") with the other night's own detection counts as found again (#118 = ah9j2ke5 case).
  Validated by hand on 2019-08-31 -> 09-01: controls 2/2, #19 position 0.4-0.7" from another observer's report.
- **Found-again checks** (user, 2026-12-19, after lead 2022-08-24 c28_mba #20 was 'found again' on a different object:
  draft ah6pthem's 08-27 sighting, 4.8" away, moving 11"/h differently, northward instead of southward).
  `followup.effective_verdict` (used by new_two_night, summary, the MPC check and the site) on top of the stored verdict:
  (1) **taken**: that night's own search has a real detection (not 'low') within `TAKEN_ARCSEC` 6" of the found spot
  that does not move like the lead (`rate_allow` = max(3, 0.1·v·gap_days + 0.5) "/h, as `link`), and none that does
  (a known control also matches by name) -> not found again, daily-summary line "conflict, needs a look";
  (2) a 'recovered' without a noise control (control_p99 NaN) is only 'inconclusive' (counts only if that night's own
  search found it); (3) in the discovery filter a 'recovered' > `recover.BRIGHT_MAX` 2.5x the lead's flux is only
  'inconclusive' (known controls: 0.40-1.56). recover itself: control boxes need >= 80% of the TARGET box's usable
  fraction (was a fixed 70%: in the crowded 2022-08-24/27 field every control was thrown away, the S/N was never
  scaled and every lead passed at S/N 5), `MIN_CONTROLS` 50, else no 'recovered'. Recomputed from cached images: #20
  S/N 11.2 -> 4.4 (controls p99 41), 2019-08-31 c28_mba 09-01 CCD 27 group (15 rows incl. 2015 TL436) unchanged.
  Crowded fields: controls p99 ~10-50, so faint leads there are 'can't tell' (known 2019 UT67: S/N 10.9 < p99 11.5).
- **Follow-up gap limit** (user, 2026-12-19): asteroid-speed (cross-CCD, recovery_followup.ecsv) looks only on nights
  at most `followup.MAX_GAP_DAYS_MBA` 1.5 days from the discovery night (config `followup_max_gap_days_mba` in
  autopilot/config.json). Why: re-measured 2022-08-24/27 field (3 days, cached images, real noise control): 0 of 25
  known asteroids found again (straight-line prediction 30-240" off, box 50-90"); 1-day gaps: 55 of 125 controls.
  1.5 separates adjacent nights (time gaps 0.8-1.25 d) from 2+ nights (>= 1.9 d). `plan` skips the far nights before
  any archive query (`followup_auto.too_far_nights`), queued pieces over the limit are skipped (status done, `note`),
  stored looks over the limit read as `FAR` 'too far apart' in `effective_verdict` (not found, not missed: no
  control count, no two-night, no MPC check, no link conflict; site: "<day> too far apart to check"). Wider gaps count
  only through both nights' own searches (`link`, unchanged). Slow (TNO-speed) leads on their own CCD keep their
  +-3 days: Earth-motion curvature ~7-11" at 25-40 AU over 3 days vs boxes 18-31"; control 2019 QE112 (2.6"/h)
  found again after 2.1 d, 3.4" off. Effect 2026-12-19: 2019-08-31/09-01 unchanged; 11 site leads lost a '2 nights'
  that rested only on a wide-gap look (2022-08-24/27, 2025-10-11/13); 5 alerts withdrawn.
  `link_conflicts`: before an ades-link draft, a member sighting that another lead's 'recovered' look also claims ->
  daily-summary line (only ah6pthem of 50 drafts). Old-numbering rows in re-searched 2019-08-31/09-01 runs make
  stale 'taken' rows (ids point at other leads now): part of the planned cleanup, not of this check.
- export.leaks: a lead's RA and Dec must be within `LEAK_NEAR` 30 characters (side by side); from 2026-12-18 on every
  export was refused because a 2019-08-31/09-01 lead's RA and Dec each appeared in DIFFERENT known-object rows.
- Follow-up FIFO (user, 2026-12-14, `hunt/fuqueue.py`): autopilot step 3b now only ADDS runs to /data/followup/queue.json
  (`followup-queue [--add RUN]` shows it); every unknown lead is followed up (weak/impossible-motion ones only get
  lower priority, #247 of 2019-08-31 at lh 11.3 was real), no per-run cap. Items: plan A -> one `group` per
  (night, filter, CCD) + `slow`; stage end -> MPC CND at other-night positions, plan B for found-again unknowns,
  colour pictures, notify. Worker: notify_tick -> `kick` queues ONE `followup-next` job at a time, >= followup_gap_min
  (10) apart, <= followup_items_per_day (48), not while paused. Failed item: retried once, then 'failed'. Since 2026-12-15 one followup-next job does pieces back to back while they
  download nothing (`fuqueue.run_chain`, config `followup_chain_min`=20); a piece that downloaded or finished a stage
  ends the job, and the gap applies again.
  `decam-autofollow` stays for manual use. Since 2026-12-15 (user: too many notifications) finished jobs, tests and follow-up results are NOT pushed: they go to /data/autopilot/digest.jsonl and ONE quiet 'daily summary' after 08:00 (config `timezone`); pushed at once are only failures the user can act on ("Failed jobs, without Claude"), multi-night objects, MPC status changes, disk full and reports the user asked Claude for. Notifications have ntfy priorities: URGENT only for a two-night object with
  every check answered (not our own submission), HIGH for incomplete checks / links / MPC status, QUIET for routine
  results (controls, leads identified on the other night = validation). Discovery-night rows in other filters never
  count as a second night (new_two_night night0).
- Photometry (2026-12-14, `hunt/photcal.py`): the DECam CP zero point (MAGZERO) is NOT always right: on 2019-08-31/09-01
  g it read 1.30-1.42 mag too bright vs PS1 DR1 stars (confirmed by known asteroids vs JPL V: -0.75 instead of ~+0.35);
  other nights agree with JPL. Every `decam-run` now ends with a PS1 check (run.json `photcal`, flag `zero_point_off`
  if |dm| > 0.3); `photcal <runs>` backfills; ADES adds dm. `recover` reports `mag_cal`/`zp_offset` per night+filter
  and the found position (`ra_rec`/`dec_rec`/`mjd_rec`: 0.4-0.7" from another observer's report of the same object).
  Catalogue: VizieR II/349/ps1 via the CfA mirror (CDS main CGI 404 on 2026-12-14), cached cones in /data/catalogs,
  'cds' lock, no retry loops. Colours: `decam-recover <run> --ids N --nights <night> --filters g r i --out
  recovery_colours.ecsv`, then `colour-image <run> N` (moving-frame stack per filter, Sun's colour = white).
  Filters taken hours apart mix colour with rotation: say so.
- `decam.stack_from_res` (generic loader tail shared with CFHT) validated 2026-12-14: `decam_c28_mba_bin4_refactor`
  is identical to `decam_c28_mba_bkg` (all 367 candidates, every number).
- CFHT (`cfht-run`, 2026-12-14): end-to-end on CLASSY 2022-08-22 ccd13 (49 x r, seeing 0.97", single-epoch depth 25.2,
  6.5 min). CLASSY runs are archived (validation only). Known TNO 2001 OK108 (JPL V 23.3, 3.0"/h) on ccd03:
  found (r 23.5, 2.98"/h, lh 87), 1/1 known, 0 unknown candidates (ccd13: 3 unknown, 2 impossible-motion, 2 weak).
  CCD download ~6 min per 49 cutouts. Next: a non-CLASSY field (M67 18BH33, CFHTLS D2/D4).
  MegaCam header-only request: `<id>.fits.fz?fhead=true` (image size in ZNAXIS1/2, not NAXIS).
  Linked across nights since 2026-12-15 (`link` surveys decam+cfht; orbit input uses station 568 for CFHT runs).
  M67 ccd13 12-07/08/09: 0 links, expected (no known object on that CCD on 2 nights): no positive control yet.
  ADES drafts for CFHT (2026-12-15): `ades`/`ades-link` read CFHT runs (config/ades_header_cfht.yaml, station 568;
  observers FILL_ME -> always a DRAFT file until filled by hand). Two fixes found on known objects:
  (1) nights of separate visits hours apart: the search's straight line was ~100 px off in one visit (2010 KQ72),
  so each segment first looks within 150 px for the same motion (`ades._refine_offset`: score = lower S/N of the two
  halves of the visit, so smeared static residuals lose; moves only if clearly better; only on CFHT nights with a
  > 1 h gap); (2) the CFHT reference WCS is refit on Gaia DR3 (`cfht.gaia_wcs`, VizieR I/355 cone cached in
  /data/catalogs, run.json `astrometry`). O-C vs Horizons: 2010 KQ72 (M67, 123 stars, fit rms 0.03") -0.09"/-0.13"
  (Elixir: -0.02"/-0.39"); 2001 OK108 (CLASSY, only 23 stars, rms 0.26") +0.15"/+0.32" (Elixir +0.08"/+0.45").
  Sparse fields stay worse than DECam (0.10" median). DECam drafts unchanged (ah9j2ke5 re-measured: same positions).
- DEEP comparison (2026-12-13): the 2022-08-23 field is DEEP's own (2019A-0337), a 2022 follow-up pointing (not in
  DEEP VI, which covers only the B1 field 2019-2021, arXiv 2310.03678).
  DEEP's designated TNOs are in the MPC catalogue, so SkyBoT/JPL compare against them: on c28/c40/c47 all 3 expected
  ones were found (2019 QE112 V 23.8, 2019 QY110 V 24.9, 2019 QV110 V 25.5; designated Aug 2019, 2-3 yr arcs: almost
  certainly DEEP discoveries). Our 3 unknown TNO candidates (c28 #1, #3, c47 #2; mag 26.1-26.3) are fainter than
  anything designated there; only the DEEP team could say whether they have them (unpublished 2022 data).
