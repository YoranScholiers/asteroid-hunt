"""How much does the multi-night distant-object search (hunt/multinight.py) add? A read-only report.

For one multi-night field the idle list has already made three runs: the real search, a scrambled-time copy (the
same images, epoch times shuffled, so nothing real can line up) and an injection copy (fake moving objects). The
single-night runs it was built from usually have their own injection and scrambled copies too.

A fair comparison needs the same false-alarm rate on both sides. The search space of a multi-night stack is much
larger (more distances, finer velocities over a longer time), so plain noise reaches higher scores there. So:

  threshold  = the highest score among PASSING leads of that search's own scrambled run (at least the normal lh
               cut): above it, the scrambled test saw no false alarm;
  depth m50  = the magnitude where half of the injected fakes pass above that threshold (logistic fit);
  leads      = real passing leads above the threshold (before any other check: not yet candidates).

One scrambled run is one draw of the noise, so a threshold from it is rough; treat differences under ~0.2 mag as
equal. Nothing here writes to a run, downloads, or touches the queue.
"""
import json
import math
from pathlib import Path

import numpy as np

RUNS = Path("/data/runs")
LH_FLOOR = 10.0          # the normal lh cut of the TNO search (cli default)


def fa_threshold(scrambled_pass_lh, floor=LH_FLOOR):
    """Score above which the scrambled run had no passing lead (None: no scrambled run)."""
    if scrambled_pass_lh is None:
        return None
    vals = [float(v) for v in scrambled_pass_lh if np.isfinite(v)]
    return max([floor] + vals)


def m50(mags, ok, width_grid=np.linspace(0.05, 1.0, 20)):
    """Magnitude of 50% completeness from a logistic fit (maximum likelihood on a grid). None if undefined."""
    mags, ok = np.asarray(mags, float), np.asarray(ok, bool)
    good = np.isfinite(mags)
    mags, ok = mags[good], ok[good]
    if len(mags) < 10 or ok.all() or not ok.any():
        return None
    best = None
    for m0 in np.arange(mags.min(), mags.max() + 0.01, 0.01):
        for w in width_grid:
            p = 1.0 / (1.0 + np.exp((mags - m0) / w))
            p = np.clip(p, 1e-9, 1 - 1e-9)
            ll = float(np.sum(np.where(ok, np.log(p), np.log(1 - p))))
            if best is None or ll > best[0]:
                best = (ll, m0)
    return round(float(best[1]), 2)


def _read(name, table):
    from astropy.table import Table
    p = RUNS / name / table
    return Table.read(p) if p.exists() else None


def _pass_lh(name):
    t = _read(name, "candidates.ecsv")
    if t is None:
        return None
    return [float(r["lh"]) for r in t if str(r["status"]) == "PASS"]


def _depth(inj_name, threshold):
    t = _read(inj_name, "injection.ecsv")
    if t is None or threshold is None:
        return None, None
    ok = np.asarray(t["passed"], bool) & (np.nan_to_num(np.asarray(t["lh"], float)) > threshold)
    return m50(t["mag"], ok), len(t)


def _capped(name):
    p = RUNS / name / "run.json"
    return bool(json.loads(p.read_text()).get("search_caps")) if p.exists() else None


def _variants(name, kind):
    """Names of the scrambled / injection copies of a run (both naming styles in use)."""
    tails = {"scr": ("_scr_scrambled", "_scramble_scrambled"), "inj": ("_inj_inj300", "_inj100", "_inj_inj100")}[kind]
    return [name + t for t in tails if (RUNS / (name + t)).exists()]


def side(name):
    """Threshold, depth and leads for one search (real run + its copies)."""
    scr = _variants(name, "scr")
    thr = fa_threshold(_pass_lh(scr[0]) if scr else None)
    # no scrambled copy: the plain lh cut, flagged (then the false-alarm rate is NOT matched)
    out = dict(run=name, scrambled=bool(scr), threshold=LH_FLOOR if thr is None else thr, capped=_capped(name))
    thr = out["threshold"]
    depths = []
    for inj in _variants(name, "inj"):
        d, n = _depth(inj, thr)
        depths.append(dict(n=n, m50=d, capped=_capped(inj)))
    out["depth"] = depths
    real = _pass_lh(name) or []
    out["leads_above"] = None if thr is None else sum(1 for v in real if v > thr)
    out["leads_pass"] = len(real)
    return out


def field(multi_name):
    """The multi-night search next to its single nights."""
    info = json.loads((RUNS / multi_name / "run.json").read_text())
    known = dict(expected=len(info.get("known_expected") or []), recovered=len(info.get("known_recovered") or []))
    return dict(field=multi_name, nights=info.get("nights"), filter=info.get("filter"), known=known,
                multi=side(multi_name), singles=[side(r) for r in info.get("runs") or []])


def best_depth(s):
    """The depth of a side from its most trustworthy injection run: uncapped first, then more fakes kept apart
    (300 fakes crowd one CCD: CLAUDE.md docs/autopilot.md), i.e. the smaller set."""
    ds = [d for d in s["depth"] if d["m50"] is not None]
    if not ds:
        return None
    ds.sort(key=lambda d: (bool(d["capped"]), d["n"]))
    return ds[0]["m50"]


def gain(f):
    """Depth gain of the multi-night search over its best single night, at matched false-alarm rate (None when
    a side has no scrambled run: then the rates are not matched)."""
    if not f["multi"]["scrambled"] or not any(s["scrambled"] for s in f["singles"]):
        return None
    m = best_depth(f["multi"])
    singles = [best_depth(s) for s in f["singles"] if s["scrambled"]]
    singles = [s for s in singles if s is not None]
    if m is None or not singles:
        return None
    return round(m - max(singles), 2)


def all_fields():
    return sorted(p.parent.name for p in RUNS.glob("multi_*/run.json")
                  if not any(t in p.parent.name for t in ("_inj", "_scr")))


def report(names=None, log=print):
    rows = []
    for n in names or all_fields():
        try:
            f = field(n)
        except Exception as e:      # an odd old run: say so, keep going
            log(f"{n}: {e!r}")
            continue
        f["gain"] = gain(f)
        rows.append(f)
    return rows


def _fmt(x, nd=2):
    return "-" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def text(rows):
    lines = ["* = no scrambled run: plain lh cut, false-alarm rate not matched",
             "field | nights | known | multi: threshold, m50, leads above | singles: threshold, m50 | gain"]
    for f in rows:
        m = f["multi"]
        s = "; ".join(f"{_fmt(x['threshold'], 1)}{'' if x['scrambled'] else '*'}, {_fmt(best_depth(x))}"
                  for x in f["singles"])
        lines.append(f"{f['field']} | {len(f['nights'] or [])} | {f['known']['recovered']}/{f['known']['expected']} | "
                     f"{_fmt(m['threshold'], 1)}, {_fmt(best_depth(m))}, {_fmt(m['leads_above'])}/{m['leads_pass']}"
                     f"{' CAPPED' if m['capped'] else ''} | {s} | {_fmt(f['gain'])}")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    rows = report([a for a in sys.argv[1:] if not a.startswith("--")] or None)
    print(text(rows))
    if "--json" in sys.argv:
        print(json.dumps(rows, indent=1, default=lambda o: None if isinstance(o, float) and math.isnan(o) else str(o)))
