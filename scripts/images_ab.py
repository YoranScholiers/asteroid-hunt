"""Fast pass (6-60"/h) with 40 images of a night against all of them.

    python scripts/images_ab.py run|table [RUN ...]

RUN = a finished slow search (decam_<night>_<field>_c<ccd>): its image list has every image of the night. Per field and way: search
+ false-alarm test + depth test with 300 fakes planted in the raw images. Cached images only; written ARCHIVED (<run>_mba_ab-n40*,
<run>_mba_ab-all*). All images need up to ~15 GB of free memory.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cloud_ab import RUNS, free_gb   # noqa: E402
from hunt import idle   # noqa: E402
from hunt.newnights import _is_known   # noqa: E402

WAYS = {"n40": ["--max-exposures", "40"], "all": ["--max-exposures", "0", "--max-epochs-decam", "400"]}
KINDS = {"": ("", []), "_scramble": ("_scramble_scrambled", ["--scramble"]), "_inj": ("_inj_inj300", ["--inject", "300"])}


def run(names, need):
    for b in names:
        i = json.loads((RUNS / b / "run.json").read_text())
        m = float(i["maglim_median"])
        base = ["--night", str(i["night"]), "--ra", str(i["ra"]), "--dec", str(i["dec"]), "--ccd", str(i["ccdnum"]),
                "--exposures", str(RUNS / b / "exposures.json"), "--vmin-arcsec-h", "6", "--vmax-arcsec-h", "60", "--coarse-bin", "4",
                "--keep-movers", "--mid-start", "--offline", "--no-mpc-check", "--prototype", "--seed", "1"]
        for suf, (final, extra) in KINDS.items():
            for way, opts in WAYS.items():
                stem = f"{b}_mba_ab-{way}"
                if idle._done(RUNS, stem + final):
                    continue
                a = base + opts + extra + ["--name", stem + suf]
                if "--inject" in extra:
                    a += ["--inject-mag", f"{m - 0.8:.1f}", f"{m + 1.5:.1f}", "--inject-raw", "--inject-anywhere"]
                while free_gb() < need:
                    print(f"waiting: {free_gb():.0f} GB of memory free, need {need:.0f}", flush=True)
                    time.sleep(120)
                time.sleep(3)               # a waiting job gets the GPU first
                t0 = time.time()
                r = subprocess.run([sys.executable, "-m", "hunt", "decam-run", *a], capture_output=True, text=True)
                print(f"{stem + suf}: {'ok' if r.returncode == 0 else 'FAILED'} ({time.time() - t0:.0f} s)", flush=True)
                if r.returncode:
                    print(r.stdout[-800:], r.stderr[-1500:], flush=True)


def one(b, way):
    """Results of one way on one field, or None while it is not complete."""
    d = [RUNS / f"{b}_mba_ab-{way}{final}" for final, _ in KINDS.values()]
    if not all((x / "candidates.ecsv").exists() and (x / "run.json").exists() for x in d):
        return None
    info = json.loads((d[0] / "run.json").read_text())
    t, inj = Table.read(d[0] / "candidates.ecsv"), Table.read(d[2] / "injection.ecsv")
    names = {str(r["known"]) for r in t if _is_known(r["known"])} if len(t) else set()
    return dict(images=info["epochs"], known=names, leads=info["n_pass"], false=json.loads((d[1] / "run.json").read_text())["n_pass"],
                mag=np.array(inj["mag"], float), ok=np.array(inj["passed"], bool), s=info["timing_s"]["total"], limit=info["maglim_median"])


def half_depth(mag, ok):
    """Magnitude where half of the fakes still pass (logistic fit)."""
    from scipy.optimize import curve_fit
    try:
        p, _ = curve_fit(lambda x, a, m, w: a / (1 + np.exp((x - m) / w)), mag, ok.astype(float), p0=(0.9, np.median(mag), 0.2),
                         bounds=([0.1, mag.min() - 1, 0.02], [1, mag.max() + 1, 1]))
        return float(p[1])
    except RuntimeError:
        return np.nan


def table(names):
    stems = names or sorted({d.name.split("_mba_ab-all")[0] for d in RUNS.glob("*_mba_ab-all")})
    rows = []
    for b in stems:
        x, y = one(b, "n40"), one(b, "all")
        if x and y:
            dx, dy = half_depth(x["mag"], x["ok"]), half_depth(y["mag"], y["ok"])
            rows.append(dict(run=b[6:], images=f"{x['images']}->{y['images']}", known=f"{len(x['known'])}->{len(y['known'])}",
                             lost=len(x["known"] - y["known"]), leads=f"{x['leads']}->{y['leads']}", false=f"{x['false']}->{y['false']}",
                             fakes=f"{x['ok'].sum()}->{y['ok'].sum()}", depth=f"{dx:.2f}->{dy:.2f}", deeper=round(dy - dx, 2),
                             theory=round(1.25 * np.log10(y["images"] / x["images"]), 2), seconds=f"{x['s']:.0f}->{y['s']:.0f}"))
    if not rows:
        raise SystemExit("nothing finished yet")
    Table(rows=rows).pprint(max_lines=-1, max_width=-1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("run", "table"))
    p.add_argument("runs", nargs="*")
    p.add_argument("--min-free-gb", type=float, default=14.0)
    o = p.parse_args()
    run(o.runs, o.min_free_gb) if o.what == "run" else table(o.runs)
