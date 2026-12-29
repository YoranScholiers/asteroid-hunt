"""Star mask that spares moving objects (`--keep-movers`, decam.moving_pixels): compare searches with and without it.

    python scripts/movers_ab.py run [RUN ...]     # per search: search + false-alarm test + depth test, each both ways
    python scripts/movers_ab.py table [RUN ...]   # the results side by side

RUN = a finished DECam search in /data/runs (default: up to --slow slow and --fast fast ones, spread over the nights).
Cached images only. The fakes go into the images BEFORE the median and the star mask are made (--inject-raw), from 5 mag
brighter to 1.5 mag fainter than one image's limit. Searches are written ARCHIVED (<run>_ab-mask*, <run>_ab-movers*).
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
from cloud_ab import RUNS, _bases, paired, wait_for_memory   # noqa: E402
from hunt import idle   # noqa: E402

VARIANTS = {"mask": [], "movers": ["--keep-movers"]}


def pick(slow, fast):
    """Searches of different nights first, those with known asteroids to find first."""
    out = []
    for want, n in ((lambda s: s["vmin_arcsec_h"] < 6, slow), (lambda s: s["vmin_arcsec_h"] >= 6, fast)):
        rows = [i for i in idle._runs(RUNS, cmds=("decam-run", "decam-batch", "decam-night"))
                if want(i["settings"]) and not i["settings"].get("inject") and not i["settings"].get("scramble")
                and np.isfinite(i.get("maglim_median") or np.nan)]
        rows.sort(key=lambda i: (-len(i.get("known_expected") or []), i["_dir"].name))
        seen = {}
        for i in rows:
            i["_rank"] = seen[i["night"]] = seen.get(i["night"], -1) + 1
        rows.sort(key=lambda i: i["_rank"])
        ok = []
        for i in rows:
            t = idle.ab_variants(i, {"mask": []})
            if len(ok) < n and (not t or idle.cached(t[0])):
                ok.append(i["_dir"].name)
        out += ok
    return out


def run(names, need):
    todo = []
    for i in _bases(names):
        for t in idle.ab_variants(i, VARIANTS):
            a = t["args"]
            if "--inject" in a:
                k = a.index("--inject-mag")
                m = float(i["maglim_median"])
                a[k + 1:k + 3] = [f"{m - 5:.1f}", f"{m + 1.5:.1f}"]
                a.append("--inject-raw")
            todo.append(t)
    print(f"{len(todo)} searches to do", flush=True)
    for t in todo:
        if not idle.cached(t):
            print(f"{t['name']}: images not all cached, skipped", flush=True)
            continue
        wait_for_memory(need)
        time.sleep(3)               # a waiting job gets the GPU first
        t0 = time.time()
        r = subprocess.run([sys.executable, "-m", "hunt", "decam-run", *t["args"]], capture_output=True, text=True)
        print(f"{t['name']}: {'ok' if r.returncode == 0 else 'FAILED'} ({time.time() - t0:.0f} s)", flush=True)
        if r.returncode:
            print(r.stdout[-1500:], r.stderr[-1500:], flush=True)


def table(names):
    stems = names or sorted({d.name.split("_ab-movers")[0] for d in RUNS.glob("*_ab-movers*")})
    rows, tot = [], np.zeros(5, int)
    for b in stems:
        r = dict(run=b[6:])
        for v in VARIANTS:
            def info(suffix):
                f = RUNS / f"{b}_ab-{v}{suffix}" / "run.json"
                return json.loads(f.read_text()) if f.exists() else {}
            s, x = info(""), info("_scramble_scrambled")
            exp = s.get("known_expected")
            r.update({f"leads_{v}": s.get("n_pass", -1), f"false_{v}": x.get("n_pass", -1),
                      f"known_{v}": "-" if exp is None else f"{len(exp) - len(s.get('known_missed') or [])}/{len(exp)}"})
        n = paired(*(RUNS / f"{b}_ab-{v}_inj_inj300" for v in VARIANTS)) or (0, 0, 0)
        r.update(fakes=n[0], lost=n[1], gained=n[2])
        rows.append(r)
        if min(r["false_mask"], r["false_movers"]) >= 0:
            tot += (r["false_mask"], r["false_movers"], *n)
    Table(rows=rows).pprint(max_lines=-1, max_width=-1)
    print(f"total: false alarms {tot[0]} -> {tot[1]}; fakes compared {tot[2]}, lost {tot[3]}, gained {tot[4]}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("pick", "run", "table"))
    p.add_argument("runs", nargs="*")
    p.add_argument("--slow", type=int, default=16)
    p.add_argument("--fast", type=int, default=8)
    p.add_argument("--min-free-gb", type=float, default=9.0)
    o = p.parse_args()
    if o.what == "table":
        table(o.runs)
    else:
        names = o.runs or pick(o.slow, o.fast)
        print("\n".join(names) if o.what == "pick" else f"{len(names)} searches chosen", flush=True)
        if o.what == "run":
            run(names, o.min_free_gb)
