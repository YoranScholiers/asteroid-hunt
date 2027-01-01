"""Idle work (user, 2026-12-14): use free graphics-card time for validation tests on images we already have.

While the archives are slow (or the daily budget of new nights is used), the GPU often sits idle. This module keeps a
list of local test tasks and lets the notify tick (every 5 minutes) start ONE of them at a time when nothing else
wants the GPU:

  scramble   the same search on the same images with the time order shuffled: nothing real can move in a straight
             line any more, so every lead that still passes is a false alarm (per-night false-alarm rate);
  inject     300 fake moving objects of known brightness added to the real images: the magnitude where half of
             them are found is the real depth of that night (protocol of the earlier ordinary-night tests:
             magnitudes from the night's single-image depth -0.5 to +2.5).

Tasks come from every real DECam search that has no such test yet, the runs with the most leads first (their
false-alarm rate matters most). They run as normal `decam-run --offline` jobs, so they never download images:
`--offline` stops the job if any file or the image list is not in the cache, and a task is only started if
everything is cached. The only network use is the one small known-object lookup (SkyBoT) that every search does.

Rules: one idle job at a time; only when no job is waiting, a lane is free and the GPU is not in use; at most
`idle_per_day` (config, default 48) per day; a task that fails twice is skipped. Labelled "[autopilot] [idle] ...",
and the autopilot does not count them as busy, so new nights and follow-up pieces are never held up by them.
"""
import json
import math
import subprocess
import time
from pathlib import Path

from . import names

DATA = Path("/data")
RUNS = DATA / "runs"
TAG = "[idle]"
MAX_ATTEMPTS = 2
INJECT_N = 300
MULTI_SPAN_DAYS = 4                 # nights of one field searched together (a TNO stays on one CCD that long)
FAST_RANGE = (40, 150)              # "/h, fast-mover search (overlaps the 6-60"/h asteroid search for controls)
# settings an idle test copies from its run; a run that used anything else non-default is left out (the tests are
# meant for the standard search)
COPIED = ("vmin_arcsec_h", "vmax_arcsec_h", "max_exposures", "max_epochs_decam", "coarse_bin")
STANDARD = dict(tol=2.0, tol_coarse=3.0, lh_coarse=6.0, n_refine=3000, lh_min=10.0, lh_report=6.0, max_report=400,
                near_mask_max=None, min_obs_frac=0.5, max_seeing=3.5, max_epochs=0)


def _same_method(s):
    """Options that make a test search the same way as the search it belongs to (its run.json settings)."""
    return ["--keep-movers" if s.get("keep_movers") else "--no-keep-movers",
            "--mid-start" if s.get("mid_start") else "--no-mid-start",
            "--clear-dot" if s.get("clear_dot") else "--no-clear-dot"]


WHAT = {"scramble": "false-alarm test (scrambled times)", "inject": "depth test (fake objects)",
        "multi": "multi-night distant-object search (prototype)",
        "multi-scramble": "multi-night false-alarm test (prototype)", "multi-inject": "multi-night depth test (prototype)",
        "fast": "fast-mover search (prototype)", "fast-scramble": "fast-mover false-alarm test (prototype)",
        "fast-inject": "fast-mover depth test, trailed fakes (prototype)",
        "ab": "cleaning A/B test: search", "ab-scramble": "cleaning A/B test: false alarms",
        "ab-inject": "cleaning A/B test: depth"}


def is_idle_job(j):
    return TAG in (j.get("label") or "")


def task_key(j):
    """The task an idle job ran (from the ' key=kind:run' at the end of its label), or None."""
    label = j.get("label") or ""
    return label.rsplit(" key=", 1)[1] if is_idle_job(j) and " key=" in label else None


def _runs(runs_dir=RUNS, cmds=("decam-run", "decam-batch")):
    out = []
    for d in runs_dir.iterdir():
        rj = d / "run.json"
        if not d.is_dir() or not rj.exists() or (d / "ARCHIVED").exists():
            continue
        try:
            i = json.loads(rj.read_text())
        except ValueError:
            continue
        s = i.get("settings")
        if not isinstance(s, dict) or s.get("cmd") not in cmds \
                or i.get("status") == "incomplete":
            continue
        i["_dir"], i["_mtime"] = d, rj.stat().st_mtime
        out.append(i)
    return out


def _has_depth(i):
    """A search of empty images has a depth of nan: no tests on those."""
    return math.isfinite(float(i.get("maglim_median") or math.nan))


def _key(i):
    s = i["settings"]
    return (str(i.get("night")), int(i.get("ccdnum") or 0), float(s.get("vmin_arcsec_h") or 0),
            float(s.get("vmax_arcsec_h") or 0))


def tasks(runs_dir=RUNS):
    """Test tasks still to do, best first: [dict(kind, base, name, args, key)]."""
    runs = _runs(runs_dir)
    have = {"scramble": set(), "inject": set()}
    real = {}
    for i, key in zip(runs, names.field_keys(runs, _key)):
        s = i["settings"]
        if s.get("scramble"):
            have["scramble"].add((key, bool(s.get("clear_dot"))))      # a test counts for searches with the same cuts
        elif s.get("inject"):
            have["inject"].add((key, bool(s.get("clear_dot"))))
        elif all(s.get(k, v) == v for k, v in STANDARD.items()) and _has_depth(i):
            k = key
            if k not in real or i["_mtime"] > real[k]["_mtime"]:      # reruns: the newest one
                real[k] = i
    out = []
    for kind in ("scramble", "inject"):
        for k, i in sorted(real.items(), key=lambda kv: (-(kv[1].get("n_pass") or 0), kv[0])):
            s = i["settings"]
            if (k, bool(s.get("clear_dot"))) in have[kind]:
                continue
            base = s.get("name") or i["_dir"].name
            name = f"{base}_scramble" if kind == "scramble" else f"{base}_inj"
            args = ["--night", str(i["night"]), "--ra", str(i["ra"]), "--dec", str(i["dec"]),
                    "--ccd", str(i["ccdnum"])]
            # the proposal the original search asked the archive for (decam-batch: the plan's; decam-run: --proposal),
            # so the image list comes from the same cached query
            proposal = i.get("proposal") if s["cmd"] == "decam-batch" else s.get("proposal")
            if proposal:
                args += ["--proposal", str(proposal)]
            for c in COPIED:
                if s.get(c) is not None:
                    args += ["--" + c.replace("_", "-"), str(s[c])]
            args += _same_method(s)
            args += ["--name", name, "--offline", "--no-mpc-check", "--seed", "1"]
            if kind == "scramble":
                args += ["--scramble"]
            else:
                lo = round(float(i["maglim_median"]) - 0.5, 1)
                args += ["--inject", str(INJECT_N), "--inject-mag", f"{lo:.1f}", f"{lo + 3.0:.1f}"]
            out.append(dict(kind=kind, base=i["_dir"].name, name=name, args=args,
                            key=f"{kind}:{i['_dir'].name}", night=str(i["night"]), ccd=int(i["ccdnum"]),
                            proposal=proposal))
    return out


def _done(runs_dir, name):
    """Finished: a search that was cut off (reboot) leaves a run.json with status 'incomplete'."""
    try:
        return json.loads((runs_dir / name / "run.json").read_text()).get("status") != "incomplete"
    except (OSError, ValueError):
        return False


def _real(runs_dir, vmin, vmax):
    """Newest standard real search per (night, CCD, field) with this speed range: {key: run info}."""
    out, runs = {}, _runs(runs_dir)
    for i, k in zip(runs, names.field_keys(runs, _key)):
        s = i["settings"]
        if s.get("scramble") or s.get("inject") or not _has_depth(i):
            continue
        if not all(s.get(k, v) == v for k, v in STANDARD.items()):
            continue
        if (float(s.get("vmin_arcsec_h") or 0), float(s.get("vmax_arcsec_h") or 0)) != (vmin, vmax):
            continue
        if k not in out or i["_mtime"] > out[k]["_mtime"]:
            out[k] = i
    return out


def _proposal(i):
    s = i["settings"]
    return i.get("proposal") if s["cmd"] == "decam-batch" else s.get("proposal")


def prototype_tasks(runs_dir=RUNS):
    """New search kinds being validated (user, 2026-12-14), all on cached images, runs written ARCHIVED:
    multi-night distant-object searches (nights of one field within MULTI_SPAN_DAYS, same CCD and filter) and
    fast-mover searches (FAST_RANGE "/h), each as the search itself + a false-alarm test + a depth test."""
    out = []
    tno = sorted(_real(runs_dir, 1.0, 6.0).values(), key=lambda i: str(i["night"]))
    groups = {}
    for i in tno:
        g = (int(i["ccdnum"]), round(float(i["ra"]), 1), round(float(i["dec"]), 1), str(i.get("filter")))
        groups.setdefault(g, []).append(i)
    for g, runs in groups.items():
        sets, cur = [], [runs[0]]
        for i in runs[1:]:
            from datetime import date
            span = (date.fromisoformat(str(i["night"])[:10]) - date.fromisoformat(str(cur[0]["night"])[:10])).days
            if span <= MULTI_SPAN_DAYS:
                cur.append(i)
            else:
                sets.append(cur)
                cur = [i]
        sets.append(cur)
        for rs in (x for x in sets if len(x) >= 2):
            names = [i["_dir"].name for i in rs]
            base = f"multi_{rs[0]['night']}+{len(rs) - 1}n_{float(rs[0]['ra']):.1f}_{float(rs[0]['dec']):+.1f}_c{g[0]:02d}"
            lo = round(max(float(i["maglim_median"]) for i in rs) - 0.4, 1)
            for kind, extra, final in (("multi", [], base),
                                       ("multi-scramble", ["--scramble"], base + "_scr_scrambled"),
                                       ("multi-inject", ["--inject", str(INJECT_N), "--inject-mag", f"{lo:.1f}",
                                                         f"{lo + 3.0:.1f}"], base + "_inj_inj300")):
                if _done(runs_dir, final):
                    continue
                name = base + ("_scr" if kind == "multi-scramble" else "_inj" if kind == "multi-inject" else "")
                out.append(dict(kind=kind, cmd="decam-multinight", base=names[0], bases=names, name=name,
                                args=names + ["--name", name] + extra, key=f"{kind}:{base}",
                                night=str(rs[0]["night"]), ccd=g[0], proposal=None))
    for i in sorted(_real(runs_dir, 6.0, 60.0).values(), key=lambda i: -(i.get("n_pass") or 0)):
        s = i["settings"]
        base = i["_dir"].name
        stem = base[:-4] if base.endswith("_mba") else base
        args = ["--night", str(i["night"]), "--ra", str(i["ra"]), "--dec", str(i["dec"]), "--ccd", str(i["ccdnum"])]
        if _proposal(i):
            args += ["--proposal", str(_proposal(i))]
        args += ["--vmin-arcsec-h", str(FAST_RANGE[0]), "--vmax-arcsec-h", str(FAST_RANGE[1]),
                 "--max-exposures", str(s.get("max_exposures") or 40), "--coarse-bin", "4",
                 "--no-clear-dot",             # not tested at these speeds
                 "--offline", "--no-mpc-check", "--prototype", "--seed", "1"]
        lo = round(float(i["maglim_median"]) - 1.0, 1)
        for kind, extra, name, final in (
                ("fast", [], stem + "_fast", stem + "_fast"),
                ("fast-scramble", ["--scramble"], stem + "_fast_scramble", stem + "_fast_scramble_scrambled"),
                ("fast-inject", ["--inject", str(INJECT_N), "--inject-mag", f"{lo:.1f}", f"{lo + 3.0:.1f}",
                                 "--inject-trailed"], stem + "_fast_inj", stem + "_fast_inj_inj300")):
            if _done(runs_dir, final):
                continue
            out.append(dict(kind=kind, cmd="decam-run", base=base, bases=[base], name=name,
                            args=args + ["--name", name] + extra, key=f"{kind}:{base}", night=str(i["night"]),
                            ccd=int(i["ccdnum"]), proposal=_proposal(i)))
    return out


# A/B tests of image-cleaning options on fields where the search hit its result limit (user, 2026-12-15). Each
# variant runs as search + false-alarm test + depth test on the same cached images, written ARCHIVED, so the
# variants can be compared on: known objects found, unknown leads, scrambled false alarms, depth, and whether the
# limit is still hit. "base" reruns today's standard settings as the reference.
AB_VARIANTS = {"base": [], "limit": ["--n-refine", "10000"], "bkg32": ["--bkg-mesh", "32"],
               "mask": ["--mask-grow", "3"], "drop": ["--drop-noisy", "0.2"]}
AB_MAX_RUNS = 2


def _flagged(i, code):
    return any(isinstance(f, dict) and f.get("code") == code for f in (i.get("flags") or []))


def ab_tasks(runs_dir=RUNS):
    """A/B variants for up to AB_MAX_RUNS real searches flagged search_limit (one TNO-speed, one asteroid-speed
    first; most leads first)."""
    cands = [i for i in list(_real(runs_dir, 1.0, 6.0).values()) + list(_real(runs_dir, 6.0, 60.0).values())
             if _flagged(i, "search_limit")]
    cands.sort(key=lambda i: (-(i.get("n_pass") or 0), i["_dir"].name))
    pick, speeds = [], set()
    for i in cands:                                   # one per speed range first
        sp = float(i["settings"].get("vmin_arcsec_h") or 0)
        if sp not in speeds:
            pick.append(i)
            speeds.add(sp)
    pick += [i for i in cands if i not in pick]
    return [t for i in pick[:AB_MAX_RUNS] for t in ab_variants(i, AB_VARIANTS, runs_dir)]


def ab_variants(i, variants, runs_dir=RUNS):
    """The A/B tasks still to do for one real search (run info from _runs): search + false-alarm test + depth test
    for each {name: extra decam-run options}, all on the same images and the same fakes."""
    out = []
    s = i["settings"]
    base = i["_dir"].name
    args = ["--night", str(i["night"]), "--ra", str(i["ra"]), "--dec", str(i["dec"]), "--ccd", str(i["ccdnum"])]
    if _proposal(i):
        args += ["--proposal", str(_proposal(i))]
    for c in COPIED:
        if s.get(c) is not None:
            args += ["--" + c.replace("_", "-"), str(s[c])]
    args += _same_method(s) + ["--offline", "--no-mpc-check", "--prototype", "--seed", "1"]
    lo = round(float(i["maglim_median"]) - 0.5, 1)
    kinds = (("ab", [], "", ""), ("ab-scramble", ["--scramble"], "_scramble", "_scramble_scrambled"),
             ("ab-inject", ["--inject", str(INJECT_N), "--inject-mag", f"{lo:.1f}", f"{lo + 3.0:.1f}"],
              "_inj", "_inj_inj300"))
    for kind, extra, suf, fsuf in kinds:          # every variant's search first: early feedback per option
        for v, vargs in variants.items():
            stem = f"{base}_ab-{v}"
            name, final = stem + suf, stem + fsuf
            if _done(runs_dir, final):
                continue
            out.append(dict(kind=kind, cmd="decam-run", base=base, bases=[base], name=name, variant=v,
                            args=args + vargs + ["--name", name] + extra, key=f"{kind}:{v}:{base}",
                            night=str(i["night"]), ccd=int(i["ccdnum"]), proposal=_proposal(i)))
    return out


def cached(task, runs_dir=RUNS):
    """True if the task's images and image list are all on disk (so `--offline` will not stop it)."""
    from . import decam as D
    if task.get("cmd", "decam-run") == "decam-run" and not D.query_cached(task["night"], task.get("proposal")):
        return False
    for b in task.get("bases") or [task["base"]]:
        ex_file = runs_dir / b / "exposures.json"
        if not ex_file.exists():
            return False
        ccd = int(json.loads((runs_dir / b / "run.json").read_text())["ccdnum"]) if (runs_dir / b / "run.json").exists() \
            else task["ccd"]
        if D.missing_files(json.loads(ex_file.read_text()), ccd):
            return False
    return True


def pending(state, runs_dir=RUNS):
    """True while idle tests are left that can run (cached, not failed twice)."""
    attempts = state.get("idle_attempts", {})
    return any(attempts.get(t["key"], 0) < MAX_ATTEMPTS and cached(t, runs_dir)
               for t in ab_tasks(runs_dir) + prototype_tasks(runs_dir) + tasks(runs_dir))


def kick(cfg, state, jobs, submit, log=print, runs_dir=RUNS, cache_check=cached, ignore_followup=False):
    """Start one idle test if the machine is free. Returns a short reason (logged).
    ignore_followup (config tests_first): follow-up pieces don't make the tests wait (they are not started then)."""
    if not cfg.get("idle_work", True):
        return "idle work is off"
    idle_jobs = [j for j in jobs if is_idle_job(j)]
    attempts = state.setdefault("idle_attempts", {})
    for j in idle_jobs:                               # count finished idle jobs once each
        if j["status"] in ("failed", "interrupted") and j["id"] not in state.setdefault("idle_failed_seen", []):
            k = task_key(j)
            if k:
                attempts[k] = attempts.get(k, 0) + 1
            state["idle_failed_seen"] = (state["idle_failed_seen"] + [j["id"]])[-200:]
        if j["status"] == "done" and (k := task_key(j)):
            attempts[k] = MAX_ATTEMPTS        # ran once: never again, even if it wrote no run (e.g. no short
                                              # exposures for a fast-mover search: it exits 0 without a run)
    if any(j["status"] in ("queued", "running") for j in idle_jobs):
        return "an idle test is already queued or running"
    fu = (lambda j: j.get("cmd") == "followup-next") if ignore_followup else (lambda j: False)
    if any(j["status"] == "queued" and not fu(j) for j in jobs):
        return "other jobs are waiting"
    if sum(j["status"] == "running" for j in jobs) >= 2:
        return "both lanes are busy"
    from .gpulock import holder, paused
    if paused():
        return "the GPU is paused on this machine"
    if holder() and not (ignore_followup and any(fu(j) and j["status"] == "running" for j in jobs)):
        return "the GPU is in use"
    today = time.strftime("%Y-%m-%d", time.gmtime())
    used = state.setdefault("idle_jobs", {}).get(today, 0)
    from . import again                               # no test due: repeat old searches, if there are no new nights
    if used >= cfg.get("idle_per_day", 48):
        return again.kick(cfg, state, submit, log) or "today's idle budget is used"
    for t in ab_tasks(runs_dir) + prototype_tasks(runs_dir) + tasks(runs_dir):
        if attempts.get(t["key"], 0) >= MAX_ATTEMPTS or not cache_check(t, runs_dir):
            continue
        what = WHAT.get(t["kind"], t["kind"]) + (f" ({t['variant']})" if t.get("variant") else "")
        submit(t.get("cmd", "decam-run"), t["args"], f"{TAG} {what} {t['base']} key={t['key']}")
        state["idle_jobs"][today] = used + 1
        state["idle_jobs"] = dict(sorted(state["idle_jobs"].items())[-30:])
        log(f"idle work: queued {t['key']}")
        return f"queued {t['key']}"
    return again.kick(cfg, state, submit, log) or "no idle tests left (or none fully cached)"


def summarise(jobs, state, log=print):
    """After new depth tests: refresh /data/validation/injection_depth.ecsv (local, a few seconds; the site's
    Testing page reads it)."""
    done = [j for j in jobs if is_idle_job(j) and j["status"] == "done" and "--inject" in (j.get("args") or [])]
    last = max((j.get("ended") or 0 for j in done), default=0)
    if last <= state.get("idle_summary_at", 0):
        return False
    r = subprocess.run(["python", "/work/scripts/injection_summary.py"], capture_output=True, text=True, timeout=600)
    state["idle_summary_at"] = last
    log("idle work: injection summary " + ("updated" if r.returncode == 0 else f"failed (rc {r.returncode})"))
    return r.returncode == 0
