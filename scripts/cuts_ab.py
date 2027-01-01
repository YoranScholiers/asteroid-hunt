"""Test the clear-dot rule (--clear-dot: vet.clear_dot) on finished DECam searches: what it adds, and what it costs.

    python scripts/cuts_ab.py pick|run|table [RUN ...] [--slow N] [--fast N]

Only the junk checks differ, so ONE search shows both ways: tracks that pass only thanks to it have clear_dot = 1 (`second` in the
first tests).
Per field: search + false-alarm test (shuffled image times) + depth test (300 fakes planted in the raw images), with today's
search. By default fields that never had a false-alarm test: the limits were chosen on those that did. Cached images only;
searches are written ARCHIVED (<run>_ab-second2*).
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
from cloud_ab import RUNS, _bases, wait_for_memory   # noqa: E402
from hunt import idle   # noqa: E402
from hunt.newnights import _is_known   # noqa: E402

OPTIONS = {"second2": ["--keep-movers", "--mid-start", "--clear-dot"]}
WAY = "_ab-second2"      # "second" = the first test, without the limits on the sky around the dot (2026-12-31)


def place(i):
    return str(i["night"]), int(i["ccdnum"]), round(float(i["ra"]), 1), float(i["settings"]["vmin_arcsec_h"]) < 6


def pick(slow, fast):
    used = set()
    for f in RUNS.glob("*_scrambled/run.json"):
        try:
            i = json.loads(f.read_text())
            if "_ab-second" not in f.parent.name:
                used.add(place(i))
        except (ValueError, KeyError, TypeError):
            pass
    out = []
    for is_slow, n in ((True, slow), (False, fast)):
        rows = [i for i in idle._runs(RUNS, cmds=("decam-run", "decam-batch", "decam-night"))
                if not i["settings"].get("inject") and not i["settings"].get("scramble") and i.get("survey") == "decam"
                and np.isfinite(i.get("maglim_median") or np.nan) and not (i["_dir"] / "ARCHIVED").exists()
                and i["settings"].get("vmin_arcsec_h") and place(i)[3] == is_slow and place(i) not in used]
        rows.sort(key=lambda i: i["_dir"].name)
        seen = {}
        for i in rows:                                      # one of every night first
            i["_rank"] = seen[i["night"]] = seen.get(i["night"], -1) + 1
        ok = []
        for i in sorted(rows, key=lambda i: i["_rank"]):
            t = idle.ab_variants(i, OPTIONS)
            if len(ok) < n and (not t or idle.cached(t[0])):
                ok.append(i["_dir"].name)
        out += ok
    return out


def run(names, need):
    todo = []
    for i in _bases(names):
        for t in idle.ab_variants(i, OPTIONS):
            a = t["args"]
            if "--inject" in a:
                k, m = a.index("--inject-mag"), float(i["maglim_median"])
                a[k + 1:k + 3] = [f"{m - 2.0:.1f}", f"{m + 1.2:.1f}"]
                a += ["--inject-raw", "--inject-anywhere"]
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


def col(t):
    return "clear_dot" if "clear_dot" in t.colnames else "second"


def counts(d):
    """(known seen, known passing the normal checks, + clear dot; leads, + clear dot) of one search."""
    t = Table.read(d / "candidates.ecsv")
    if not len(t):
        return np.zeros(5, int)
    from hunt.vet import BESIDE_MAX
    info = json.loads((d / "run.json").read_text())
    alias = np.array(t["alias_of"]) > 0             # a named piece of a stronger track is no find of its own
    second = np.array(t[col(t)]) == 1
    # a known object's row says KNOWN, not whether it passed: the normal checks again, from the table
    half = np.all([(t[f"lh_half{k}"] >= t[f"exp_half{k}"] - 3) | (t[f"lh_half{k}"] >= 0.3 * t[f"exp_half{k}"]) for k in (1, 2)], 0)
    mask = (t["near_mask"] <= 0.25) | ((t["far_epochs"] >= 5) & (t["far_snr"] >= 5) & (t["far_ratio"] >= 0.5) & (t["far_ratio"] <= 2))
    dot = ~(np.nan_to_num(np.array(t["beside"], float), nan=0) > BESIDE_MAX)
    first = np.array((t["lh"] >= 10) & (t["nobs"] >= info["min_obs"]) & (t["psf_corr"] >= 0.5) & (t["frac_pos"] >= 0.6)
                     & (t["mean_med"] > 0.3) & (t["mean_med"] < 3) & half & mask & dot)
    first &= ~alias
    name = np.array(t["known"], str)
    names = {n for n in set(name) if _is_known(n)}       # an empty column reads back as 0
    a = {n for n in names if (first & (name == n)).any()}
    b = {n for n in names if (second & dot & ~alias & (name == n)).any()} - a
    lead = np.isin(np.array(t["status"], str), ["PASS", "UNCHECKED", "REPORTED"])
    return np.array([len(names), len(a), len(b), (lead & ~second).sum(), (lead & second).sum()])


def table(names):
    stems = names or sorted({d.name.split(WAY)[0] for d in RUNS.glob(f"*{WAY}")})
    rows = []
    for b in stems:
        d, x, j = (RUNS / f"{b}{WAY}{s}" for s in ("", "_scramble_scrambled", "_inj_inj300"))
        if not all((q / "run.json").exists() and (q / "candidates.ecsv").exists() for q in (d, x, j)):
            continue
        real, scr, inj = counts(d), counts(x), Table.read(j / "injection.ecsv")
        p, s = np.array(inj["passed"], bool), np.array(inj[col(inj)], bool)
        rows.append(dict(run=b[6:], slow=not b.endswith("_mba"), known=real[0], known_pass=real[1], known_more=real[2], leads=real[3],
                         leads_more=real[4], false=scr[3], false_more=scr[4], fakes=len(inj), fakes_pass=(p & ~s).sum(),
                         fakes_more=(p & s).sum()))
    if not rows:
        raise SystemExit("nothing finished yet")
    t = Table(rows=rows)
    t.pprint(max_lines=-1, max_width=-1)
    for what, m in (("slow", t["slow"]), ("fast", ~t["slow"])):
        s = {c: int(t[c][m].sum()) for c in t.colnames[2:]}
        print(f"{what}, {int(m.sum())} fields: known seen {s['known']}, pass {s['known_pass']} +{s['known_more']}; fakes {s['fakes_pass']} "
              f"+{s['fakes_more']} of {s['fakes']}; leads {s['leads']} +{s['leads_more']}; false alarms {s['false']} +{s['false_more']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("pick", "run", "table"))
    p.add_argument("runs", nargs="*")
    p.add_argument("--slow", type=int, default=20)
    p.add_argument("--fast", type=int, default=30)
    p.add_argument("--min-free-gb", type=float, default=9.0)
    o = p.parse_args()
    if o.what == "table":
        table(o.runs)
    else:
        got = o.runs or pick(o.slow, o.fast)
        print("\n".join(got) if o.what == "pick" else f"{len(got)} searches chosen", flush=True)
        if o.what == "run":
            run(got, o.min_free_gb)
