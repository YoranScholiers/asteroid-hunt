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
`idle_per_day` (config, default 12) per day; a task that fails twice is skipped. Labelled "[autopilot] [idle] ...",
and the autopilot does not count them as busy, so new nights and follow-up pieces are never held up by them.
"""
import json
import subprocess
import time
from pathlib import Path

DATA = Path("/data")
RUNS = DATA / "runs"
TAG = "[idle]"
MAX_ATTEMPTS = 2
INJECT_N = 300
# settings an idle test copies from its run; a run that used anything else non-default is left out (the tests are
# meant for the standard search)
COPIED = ("vmin_arcsec_h", "vmax_arcsec_h", "max_exposures", "max_epochs_decam", "coarse_bin")
STANDARD = dict(tol=2.0, tol_coarse=3.0, lh_coarse=6.0, n_refine=3000, lh_min=10.0, lh_report=6.0, max_report=400,
                near_mask_max=None, min_obs_frac=0.5, max_seeing=3.5, max_epochs=0)


def is_idle_job(j):
    return TAG in (j.get("label") or "")


def task_key(j):
    """The task an idle job ran (from the ' key=kind:run' at the end of its label), or None."""
    label = j.get("label") or ""
    return label.rsplit(" key=", 1)[1] if is_idle_job(j) and " key=" in label else None


def _runs(runs_dir=RUNS):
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
        if not isinstance(s, dict) or s.get("cmd") not in ("decam-run", "decam-batch") \
                or i.get("status") == "incomplete":
            continue
        i["_dir"], i["_mtime"] = d, rj.stat().st_mtime
        out.append(i)
    return out


def _key(i):
    s = i["settings"]
    return (str(i.get("night")), int(i.get("ccdnum") or 0), float(s.get("vmin_arcsec_h") or 0),
            float(s.get("vmax_arcsec_h") or 0))


def tasks(runs_dir=RUNS):
    """Test tasks still to do, best first: [dict(kind, base, name, args, key)]."""
    runs = _runs(runs_dir)
    have = {"scramble": set(), "inject": set()}
    real = {}
    for i in runs:
        s = i["settings"]
        if s.get("scramble"):
            have["scramble"].add(_key(i))
        elif s.get("inject"):
            have["inject"].add(_key(i))
        elif all(s.get(k, v) == v for k, v in STANDARD.items()) and i.get("maglim_median"):
            k = _key(i)
            if k not in real or i["_mtime"] > real[k]["_mtime"]:      # reruns: the newest one
                real[k] = i
    out = []
    for kind in ("scramble", "inject"):
        for k, i in sorted(real.items(), key=lambda kv: (-(kv[1].get("n_pass") or 0), kv[0])):
            if k in have[kind]:
                continue
            s = i["settings"]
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


def cached(task, runs_dir=RUNS):
    """True if the task's images and image list are all on disk (so `--offline` will not stop it)."""
    from . import decam as D
    ex_file = runs_dir / task["base"] / "exposures.json"
    if not ex_file.exists() or not D.query_cached(task["night"], task.get("proposal")):
        return False
    return D.missing_files(json.loads(ex_file.read_text()), task["ccd"]) == 0


def kick(cfg, state, jobs, submit, log=print, runs_dir=RUNS, cache_check=cached):
    """Start one idle test if the machine is free. Returns a short reason (logged)."""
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
    if any(j["status"] in ("queued", "running") for j in idle_jobs):
        return "an idle test is already queued or running"
    if any(j["status"] == "queued" for j in jobs):
        return "other jobs are waiting"
    if sum(j["status"] == "running" for j in jobs) >= 2:
        return "both lanes are busy"
    from .gpulock import holder
    if holder():
        return "the GPU is in use"
    today = time.strftime("%Y-%m-%d", time.gmtime())
    used = state.setdefault("idle_jobs", {}).get(today, 0)
    if used >= cfg.get("idle_per_day", 12):
        return "today's idle budget is used"
    for t in tasks(runs_dir):
        if attempts.get(t["key"], 0) >= MAX_ATTEMPTS or not cache_check(t, runs_dir):
            continue
        what = "false-alarm test (scrambled times)" if t["kind"] == "scramble" else "depth test (fake objects)"
        submit("decam-run", t["args"], f"{TAG} {what} {t['base']} key={t['key']}")
        state["idle_jobs"][today] = used + 1
        state["idle_jobs"] = dict(sorted(state["idle_jobs"].items())[-30:])
        log(f"idle work: queued {t['key']}")
        return f"queued {t['key']}"
    return "no idle tests left (or none fully cached)"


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
