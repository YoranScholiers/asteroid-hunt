"""Make the public site's picture sheets (cands/<id>_site.png + .json, vet.plot_site_sheet) for finished DECam runs,
WITHOUT a revet: a revet rewrites run.json (drops `followup_auto`, so the autopilot would redo the whole follow-up)
and may renumber or re-status leads that junk marks, links and follow-up tables point to. This only reloads the
night's stack from cached images (never downloads), takes each lead's track from cands/<id>_astrometry.csv and
writes the two site files per lead; nothing else in the run changes.

Run in the GPU image (the stack loader uses torch), one run at a time under the GPU lock:
  docker compose run --rm --no-deps -T kbmod python /work/scripts/site_pictures.py <run> [<run> ...]
Options: --min-free-gb N (default 8 for asteroid runs, 16 for distant-object runs): stop if less memory is free.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from astropy.table import Table

sys.path.insert(0, "/work")
from hunt import decam as D          # noqa: E402
from hunt import vet as V            # noqa: E402
from hunt.cli import RUNS, _loader_opts   # noqa: E402
from hunt.gpulock import gpu_lock    # noqa: E402


def free_gb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 1e6
    return 0.0


def one(run, min_free=None):
    rd = RUNS / run
    info = json.loads((rd / "run.json").read_text())
    if (rd / "ARCHIVED").exists() or info.get("survey") != "decam":
        print(f"{run}: archived or not DECam, skipped")
        return 0
    o = argparse.Namespace(**info["settings"])
    if min_free is None:
        min_free = 8.0 if float(getattr(o, "vmin_arcsec_h", 0) or 0) >= 6 else 16.0
    ex = json.loads((rd / "exposures.json").read_text())
    ccd = int(info["ccdnum"])
    miss = D.missing_files(ex, ccd)
    if miss:
        print(f"{run}: {miss} image files are not cached: skipped (this script never downloads)")
        return 0
    paths = D.fetch(ex, ccd, log=lambda *a: None)        # everything cached (checked): only the paths
    mags = {int(r["id"]): float(r["mag"]) for r in Table.read(rd / "candidates.ecsv")}
    ids = sorted(int(p.stem) for p in (rd / "cands").glob("[0-9][0-9][0-9][0-9].png"))
    with gpu_lock(f"site pictures {run}"):
        if free_gb() < min_free:
            raise SystemExit(f"{run}: only {free_gb():.1f} GB free, need {min_free}: stopping")
        t0 = time.time()
        st = D.load_sequence(ex, paths, ccd, log=print, max_epochs=o.max_epochs_decam, **_loader_opts(o))
        n = 0
        for cid in ids:
            a = rd / "cands" / f"{cid:04d}_astrometry.csv"
            if not a.exists():
                continue
            tr = Table.read(a, format="csv")
            if len(tr) != len(st.times) or np.max(np.abs(np.asarray(tr["mjd"]) - st.times)) > 1e-6:
                print(f"{run} #{cid}: track epochs do not match the reloaded stack: skipped")
                continue
            c = dict(id=cid, track=np.c_[tr["x"], tr["y"]].astype(float), mag=mags.get(cid, np.nan))
            stamps = V.stamps(st, c["track"])          # the same stamps and stacks as vet.metrics
            with np.errstate(all="ignore"):
                mean, med = np.nanmean(stamps, 0), np.nanmedian(stamps, 0)
            V.plot_site_sheet(rd / "cands" / f"{cid:04d}_site.png", c, stamps, mean, med, st.maglim)
            n += 1
        del st
    print(f"{run}: {n} site sheets ({time.time() - t0:.0f} s)", flush=True)
    return n


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--min-free-gb", type=float, default=None)
    a = p.parse_args()
    for r in a.runs:
        one(r, a.min_free_gb)
