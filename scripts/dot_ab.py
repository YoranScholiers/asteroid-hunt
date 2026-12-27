"""Dot check (`--dot-check`, vet.dot_check): what it would change in finished searches.

    python scripts/dot_ab.py run RUN [...]     # apply all cuts again to the saved search result, without and with it
    python scripts/dot_ab.py table             # the results so far, per kind of search

RUN = a finished DECam search in /data/runs (ordinary, --scramble or --inject). Nothing in /data/runs is written, no
archive or catalogue is asked: cached images, the run's own search_results.npz and its own list of known asteroids.
One row per run in /data/validation/dot_check.ecsv. Uses the GPU lock like any job, one stack in memory at a time.
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hunt import cli, inject, vet          # noqa: E402
from hunt import decam as D                # noqa: E402
from hunt.gpulock import gpu_lock          # noqa: E402

RUNS = Path("/data/runs")
KNOWN_SEP = 10.0         # arcsec: further off, the name was only given because the asteroid's position is uncertain
OUT = Path("/data/validation/dot_check.ecsv")


def free_gb():
    return next(int(x.split()[1]) / 1e6 for x in open("/proc/meminfo") if x.startswith("MemAvailable"))


def load(info, d):
    o = argparse.Namespace(**info["settings"])
    ex, ccd = json.loads((d / "exposures.json").read_text()), int(info["ccdnum"])
    if D.missing_files(ex, ccd):
        raise RuntimeError("images not all cached")
    paths = D.fetch(ex, ccd, log=lambda *a: None)          # all cached (checked): only the paths
    st = D.load_sequence(ex, paths, ccd, log=lambda *a: None, max_epochs=o.max_epochs_decam, **cli._loader_opts(o))
    truth = []
    if o.scramble:                                         # same order and same fakes as cli.process_stack
        p = np.random.default_rng(o.seed).permutation(len(st.times))
        st.sci, st.var, st.psf, st.sigma_psf = st.sci[p], st.var[p], [st.psf[i] for i in p], st.sigma_psf[p]
    if o.inject:
        truth = inject.inject(st, o.inject, info["mode"], mag_range=tuple(o.inject_mag), dist_range=(o.dmin, o.dmax),
                              vmax_mba=o.vmax_mba, seed=o.seed, vmin_frac=max(0.1, o.vmin_mba / max(o.vmax_mba, 1e-9)),
                              trailed=getattr(o, "inject_trailed", False))
    return o, st, truth


def one(name):
    d = RUNS / name
    info = json.loads((d / "run.json").read_text())
    o, st, truth = load(info, d)
    z = np.load(d / "search_results.npz")
    res = [(z[f"ref{k}"], z[f"shifts{k}"], None if np.isnan(float(z[f"dist{k}"])) else float(z[f"dist{k}"]))
           for k in range(int(z["n"]))]
    if res and res[0][1].shape[0] != len(st.times):
        raise RuntimeError(f"stack has {len(st.times)} images now, the search had {res[0][1].shape[0]}")
    cands = [c for c in vet.merge(res, st.zt) if c["lh"] >= o.lh_min
             and np.hypot(c["vx"], c["vy"]) >= 0.9 * o.vmin_mba]
    min_obs = max(4, int(np.ceil(o.min_obs_frac * len(st.times))))
    for c in cands:
        m, *_ = vet.metrics(st, c)
        c.update(m)
        vet.classify(c, o.lh_min, min_obs, far_snr_min=5.0)
        if c["pass"]:
            vet.dot_check(st, c)
    vet.mark_aliases(cands, log=lambda *a: None)
    ok = [c for c in cands if c["pass"]]
    # known asteroids: the names the run itself gave, looked up by brightness and position
    tab = Table.read(d / "candidates.ecsv")
    kn = [(float(r["lh"]), float(r["ra_mid"]), float(r["dec_mid"]), str(r["known"])) for r in tab
          if r["status"] == "KNOWN" and r["known_sep"] < KNOWN_SEP]
    mid = len(st.times) // 2
    for c in ok:
        s = vet.sky_positions(st, c)[mid]
        c["name"] = next((n for lh, ra, de, n in kn if abs(lh - c["lh"]) < 0.02 and abs(de - s.dec.deg) < 3e-4
                          and abs(ra - s.ra.deg) < 3e-4), "")
    keep = [c for c in ok if c["dot_ok"]]
    known, still = {c["name"] for c in ok} - {""}, {c["name"] for c in keep} - {""}
    row = dict(run=name, kind="scramble" if o.scramble else "inject" if o.inject else "real", n_pass_run=int(info.get("n_pass") or 0),
               before=sum(not c["name"] for c in ok), after=sum(not c["name"] for c in keep),
               known_before=len(known), known_after=len(still), known_lost=", ".join(sorted(known - still)) or "-",
               fakes=len(truth), fakes_before=0, fakes_after=0)
    if truth:
        a = inject.evaluate(truth, cands)
        for c in ok:
            c["pass"] = c["dot_ok"]
        b = inject.evaluate(truth, cands)
        row.update(fakes_before=sum(r["passed"] for r in a), fakes_after=sum(r["passed"] for r in b))
    return row


def run(names, need):
    rows = {r["run"]: dict(zip(r.colnames, r)) for r in Table.read(OUT)} if OUT.exists() else {}
    for n in names:
        if n in rows:
            continue
        t0 = time.time()
        with gpu_lock(f"dot check test {n}"):
            for _ in range(20):
                if free_gb() >= need:
                    break
                time.sleep(30)
            else:
                raise SystemExit(f"only {free_gb():.1f} GB free, need {need}: stopping")
            try:
                rows[n] = one(n)
            except Exception as e:      # noqa: BLE001 - one odd old run must not stop the rest
                print(f"{n}: skipped ({e!r})", flush=True)
                continue
        print({k: v for k, v in rows[n].items()}, f"{time.time() - t0:.0f} s", flush=True)
        Table(rows=list(rows.values())).write(OUT, overwrite=True)
        time.sleep(3)               # a waiting job gets the GPU first


def table():
    t = Table.read(OUT)
    t.pprint(max_lines=-1, max_width=-1)
    for k in ("real", "scramble", "inject"):
        s = t[t["kind"] == k]
        if len(s):
            print(f"{k}: {len(s)} searches | passing, not known {s['before'].sum()} -> {s['after'].sum()} | known asteroids "
                  f"{s['known_before'].sum()} -> {s['known_after'].sum()} | fakes {s['fakes_before'].sum()} -> {s['fakes_after'].sum()}")


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("run", "table"))
    p.add_argument("runs", nargs="*")
    p.add_argument("--min-free-gb", type=float, default=12.0)
    a = p.parse_args()
    run(a.runs, a.min_free_gb) if a.what == "run" else table()
