"""Extra test searches for the lead checker (hunt/leadcheck.py; user, 2026-12-22: "Give it more faint examples").

For every night with a finished standard DECam search and all its images on disk: one search with 150 FAINT fake
asteroids and one with shuffled image times (certain false leads), so real and false examples come from the same nights.
Cached images only (`--offline`), written ARCHIVED (`--prototype`): not on the site, not linked, not followed up, not on
the Review page. The dot check stays off (`--no-dot-check`): the checkers learned from searches without it. Name mark `_lcf`; the depth table (injection_summary.py, `_inj300`) does not read them.

Runs next to the dashboard (its network, JUPYTER_TOKEN set) and hands it ONE job at a time, only when no job waits, a
lane is free and nobody holds the GPU: real work always goes first.
  python scripts/leadcheck_faint.py list [--per-night 2]
  python scripts/leadcheck_faint.py run  [--per-night 2] [--hours 6] [--max 60] [--nights 2021-05-01 ...]
"""
import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hunt import idle                                   # noqa: E402
from hunt.gpulock import holder, paused                 # noqa: E402

N_FAKES = 150               # a report draws at most 150 leads: more fakes would push the faint ones out
MAG = (0.2, 1.4)            # below the single-image limit; half of the fakes are still found at about +1.1


SEARCHES = ("decam-run", "decam-batch", "decam-night")


def proposal(i, cached=idle.cached):
    """The proposal the search asked the archive for: the one whose image list and images are on disk; False = none."""
    s = i["settings"]
    for p in dict.fromkeys((i.get("proposal") if s["cmd"] == "decam-batch" else s.get("proposal"), i.get("proposal"), None)):
        if cached(dict(night=str(i["night"]), ccd=int(i["ccdnum"]), base=i["_dir"].name, proposal=p)):
            return p
    return False


def tasks(runs, per_night):
    """runs: real searches (run.json dicts of idle._real), best first. At most per_night detectors per night and speed."""
    out, n = [], {}
    for i in runs:
        s = i["settings"]
        fast = float(s.get("vmax_arcsec_h") or 0) > 10
        k = (str(i["night"]), fast)
        if n.get(k, 0) >= per_night:
            continue
        n[k] = n.get(k, 0) + 1
        base, prop = i["_dir"].name, i["_proposal"]
        args = ["--night", str(i["night"]), "--ra", str(i["ra"]), "--dec", str(i["dec"]), "--ccd", str(i["ccdnum"])]
        args += ["--proposal", str(prop)] if prop else []
        for c in idle.COPIED:
            if s.get(c) is not None:
                args += ["--" + c.replace("_", "-"), str(s[c])]
        args += ["--offline", "--no-mpc-check", "--prototype", "--no-dot-check", "--seed", "77"]
        lim = float(i["maglim_median"])
        fakes = ["--inject", str(N_FAKES), "--inject-mag", f"{lim + MAG[0]:.2f}", f"{lim + MAG[1]:.2f}"]
        for kind, extra, sfx in (("fakes", fakes + (["--inject-trailed"] if fast else []), f"_inj{N_FAKES}"),
                                 ("shuffled", ["--scramble"], "_scrambled")):
            name = f"{base}_lcf"
            out.append(dict(kind=kind, base=base, night=str(i["night"]), ccd=int(i["ccdnum"]), proposal=prop,
                            final=name + sfx, args=args + ["--name", name] + extra))
    # round after round over the nights, so that stopping early still leaves many different nights
    seen, order = {}, []
    for t in out:
        k = (t["night"], t["kind"])
        seen[k] = seen.get(k, 0) + 1
        order.append(seen[k])
    return [t for _, _, t in sorted(zip(order, range(len(out)), out), key=lambda q: q[:2])]


def todo(per_night, nights=None):
    real, runs = idle._runs, []
    idle._runs = lambda runs_dir=idle.RUNS: real(runs_dir, SEARCHES)       # idle's own tests leave decam-night out
    try:
        for lo, hi in ((6.0, 60.0), (1.0, 6.0)):
            runs += idle._real(idle.RUNS, lo, hi).values()
    finally:
        idle._runs = real
    runs = [i for i in runs if not nights or str(i["night"])[:10] in nights]
    for i in runs:
        i["_proposal"] = proposal(i)
    runs = sorted((i for i in runs if i["_proposal"] is not False), key=lambda i: (-(i.get("n_pass") or 0), i["_dir"].name))
    return [t for t in tasks(runs, per_night) if not (idle.RUNS / t["final"] / "run.json").exists()]


def api(path, body=None):
    rq = urllib.request.Request("http://127.0.0.1:8890" + path, json.dumps(body).encode() if body else None,
                                {"X-Token": os.environ["JUPYTER_TOKEN"], "Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(rq, timeout=60).read())


def free(jobs):
    return not (paused() or holder() or any(j["status"] == "queued" for j in jobs)
                or sum(j["status"] == "running" for j in jobs) >= 2)


def run(a):
    t0, done, tried = time.time(), 0, set()
    while time.time() - t0 < a.hours * 3600 and done < a.max:
        left = [t for t in todo(a.per_night, a.nights) if t["final"] not in tried]
        if not left:
            break
        while not free(api("/api/jobs")):
            if time.time() - t0 > a.hours * 3600:
                return
            time.sleep(60)
        t = left[0]
        tried.add(t["final"])
        j = api("/api/jobs", dict(cmd="decam-run", args=t["args"],
                                  label=f"{idle.TAG} lead checker training ({t['kind']}) {t['base']} key=lcf-{t['kind']}:{t['base']}"))
        while True:
            time.sleep(20)
            s = next((q["status"] for q in api("/api/jobs") if q["id"] == j["id"]), "gone")
            if s not in ("queued", "running"):
                break
        done += 1
        print(f"{time.strftime('%H:%M')} {done}: {t['final']} {s}; {len(left) - 1} left", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("cmd", choices=["list", "run"])
    p.add_argument("--per-night", type=int, default=2)
    p.add_argument("--nights", nargs="*", help="only these nights (YYYY-MM-DD)")
    p.add_argument("--hours", type=float, default=6)
    p.add_argument("--max", type=int, default=60)
    a = p.parse_args()
    if a.cmd == "run":
        run(a)
    else:
        q = todo(a.per_night, a.nights)
        print(f"{len(q)} searches on {len({t['night'] for t in q})} nights")
        for t in q:
            print(f"  {t['kind']:9s} {t['final']}")
