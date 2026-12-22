"""Cloud check (`--cloud-check`, hunt/clouds.py): look at cached nights and compare searches with and without it.

    python scripts/cloud_ab.py survey [RUN ...]   # which exposures look cloudy (CPU, one night in memory at a time)
    python scripts/cloud_ab.py run RUN [...]      # per run: search + false-alarm test + depth test, each both ways
    python scripts/cloud_ab.py table [RUN ...]    # the results side by side

RUN = a finished DECam search in /data/runs. Only cached images are read, never downloaded. The searches are written
ARCHIVED (names <run>_ab-now*, <run>_ab-cloud<VERSION>*; version 2 was plain "cloud"), wait for the GPU lock like any job, and skip what is already done.
Stops when less memory is free than --min-free-gb. Output of `survey`: /data/validation/clouds_v<VERSION>.ecsv.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from astropy.table import Table
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hunt import clouds, idle   # noqa: E402
from hunt import decam as D     # noqa: E402

DATA = Path("/data")
RUNS = DATA / "runs"
CLOUD = f"cloud{clouds.VERSION}"
VARIANTS = {"now": [], CLOUD: ["--cloud-check"]}          # "now" = today's default cleaning


def free_gb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 1e6
    return 0.0


def wait_for_memory(need, tries=20):
    for _ in range(tries):
        if free_gb() >= need:
            return
        time.sleep(30)
    raise SystemExit(f"only {free_gb():.1f} GB free, need {need}: stopping")


def _bases(names):
    """Real, finished, non-archived DECam searches, one per (night, CCD) when no names are given."""
    runs = {i["_dir"].name: i for i in idle._runs(RUNS, cmds=("decam-run", "decam-batch", "decam-night"))
            if not i["settings"].get("scramble") and not i["settings"].get("inject")}
    if names:
        missing = [n for n in names if n not in runs]
        if missing:
            raise SystemExit(f"not a finished DECam search: {', '.join(missing)}")
        return [runs[n] for n in names]
    out = {}
    for n in sorted(runs):          # the TNO-speed run of a night uses all its exposures: prefer it
        i = runs[n]
        k = (i["night"], i["ccdnum"])
        if k not in out or not n.endswith("_mba"):
            out[k] = i
    return list(out.values())


def _one(p, ccd, hdr, shape):
    r, q = D._load_one(p[0], p[1], ccd, hdr, shape, quality=True)
    return r[1:], q


def survey(names, jobs, need):
    rows = []
    for i in _bases(names):
        name, ccd = i["_dir"].name, int(i["ccdnum"])
        ex = json.loads((i["_dir"] / "exposures.json").read_text())
        if D.missing_files(ex, ccd):
            print(f"{name}: images not all cached, skipped")
            continue
        wait_for_memory(need)
        t0 = time.time()
        paths = D.fetch(ex, ccd, log=lambda *a: None)     # everything cached (checked): only the paths
        ok = [(e, p) for e, p in zip(ex, paths) if p is not None and D._file_ccdnum(p[0]) == ccd]
        hdr, shape = D.reference_grid(ok[len(ok) // 2][1][0])
        res = Parallel(n_jobs=jobs)(delayed(_one)(p, ccd, hdr, shape) for _, p in ok)
        good = [k for k, (r, _) in enumerate(res) if np.isfinite(r[3])]   # no zero point: only a search rescues those
        if len(good) < 10:
            print(f"{name}: only {len(good)} calibrated exposures, skipped")
            continue
        a = clouds.assess([res[k][1] for k in good], [res[k][0][3] for k in good], [res[k][0][2] for k in good])
        noise, signal = a["noise"], a["signal"]
        noisy = noise > np.quantile(noise, 1 - D.DROP_NOISY)
        out = clouds.leave_out(a, already=noisy)
        for j, k in enumerate(good):
            rows.append(dict(run=name, night=str(i["night"]), ccd=ccd, exposure=ok[k][0]["name"], mjd=res[k][0][0],
                             fwhm=res[k][0][1], noise=noise[j] / np.median(noise),
                             **{c: float(a[c][j]) for c in ("dim", "stars", "sky", "patchy")},
                             cloudy=bool(a["cloudy"][j]), noisy=bool(noisy[j]), extra=bool(out[j] and not noisy[j]),
                             why=a["why"][j] or "-"))
        print(f"{name}: {len(good)}/{len(ok)} calibrated | cloudy {int(a['cloudy'].sum())}, left out on top of the "
              f"noisiest {int((out & ~noisy).sum())} "
              f"({signal[out & ~noisy].sum() / signal[~noisy].sum():.1%} of the signal) | max: dim {np.nanmax(a['dim']):.2f} mag, stars down to "
              f"{np.nanmin(a['stars']):.0%}, sky {np.nanmax(a['sky']):.2f}x, patchiness {np.nanmedian(a['patchy']):.1f} "
              f"median {np.nanmax(a['patchy']):.1f} max | {time.time() - t0:.0f} s", flush=True)
    if rows:
        (DATA / "validation").mkdir(exist_ok=True)
        Table(rows=rows).write(DATA / "validation" / f"clouds_v{clouds.VERSION}.ecsv", overwrite=True)


def run(names, need):
    todo = [t for i in _bases(names) for t in idle.ab_variants(i, VARIANTS)]
    print(f"{len(todo)} searches to do", flush=True)
    for t in todo:
        if not idle.cached(t):
            print(f"{t['name']}: images not all cached, skipped", flush=True)
            continue
        wait_for_memory(need)
        t0 = time.time()
        r = subprocess.run([sys.executable, "-m", "hunt", "decam-run", *t["args"]], capture_output=True, text=True)
        print(f"{t['name']}: {'ok' if r.returncode == 0 else 'FAILED'} ({time.time() - t0:.0f} s)", flush=True)
        if r.returncode:
            print(r.stdout[-1500:], r.stderr[-1500:], flush=True)


def paired(a, b):
    """The same fakes in two depth tests: (in both, found only in a, found only in b). Every try of inject() uses the
    same random numbers, so a fake is recognised by its magnitude; a few exist in one test only (which exposures are
    there decides whether a fake counts as on the image), and those would blur a plain comparison of the totals."""
    if not (a / "injection.ecsv").exists() or not (b / "injection.ecsv").exists():
        return None
    x, y = ({round(float(r["mag"]), 6): bool(r["passed"]) for r in Table.read(d / "injection.ecsv")} for d in (a, b))
    both = x.keys() & y.keys()
    return len(both), sum(x[m] and not y[m] for m in both), sum(y[m] and not x[m] for m in both)


def table(names):
    stems = names or sorted({d.name.split("_ab-cloud")[0] for d in RUNS.glob(f"*_ab-{CLOUD}*")})
    rows, pairs = [], []
    for b in stems:
        for v in VARIANTS:
            def info(suffix):
                f = RUNS / f"{b}_ab-{v}{suffix}" / "run.json"
                return json.loads(f.read_text()) if f.exists() else {}
            # known asteroids that no service could name are counted as leads: say so
            s, x, d = info(""), info("_scramble_scrambled"), info("_inj_inj300")
            exp = s.get("known_expected")
            rows.append(dict(run=b, method=v, used=s.get("exposures_used", -1),
                             cloudy=(s.get("cleaning") or {}).get("cloudy", -1),
                             leads=s.get("n_pass", -1), false_alarms=x.get("n_pass", -1),
                             fakes_found=round((d.get("injection") or {}).get("passed", np.nan), 3),
                             known="no lookup" if s.get("known_check_ok") is False else "-" if exp is None else f"{len(exp) - len(s.get('known_missed') or [])}/{len(exp)}"))
        n = paired(*(RUNS / f"{b}_ab-{v}_inj_inj300" for v in VARIANTS))
        if n:
            pairs.append(dict(run=b, same_fakes=n[0], only_now=n[1], only_cloud=n[2]))
    if rows:
        if pairs:
            Table(rows=pairs).pprint(max_lines=-1, max_width=-1)
        Table(rows=rows).pprint(max_lines=-1, max_width=-1)
    else:
        print("no comparisons yet")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("survey", "run", "table"))
    p.add_argument("runs", nargs="*")
    p.add_argument("--jobs", type=int, default=4, help="survey: images read at the same time")
    p.add_argument("--min-free-gb", type=float, default=9.0)
    o = p.parse_args()
    if o.what == "survey":
        survey(o.runs, o.jobs, o.min_free_gb)
    elif o.what == "run":
        if not o.runs:
            p.error("run needs at least one search name")
        run(o.runs, o.min_free_gb)
    else:
        table(o.runs)
