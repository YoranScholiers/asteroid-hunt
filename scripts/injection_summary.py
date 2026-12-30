"""Depth per run from injection tests: the magnitude where half of the injected fake objects pass all cuts.

Fits a logistic completeness curve  C(m) = c_max / (1 + exp((m - m50) / w))  to every run named *_inj_inj300
(or given on the command line), and compares m50 with the run's own estimated depth (run.json maglim_median),
so the estimate can be calibrated for runs without an injection test.

    docker compose exec -T dashboard python scripts/injection_summary.py
Output: /data/validation/injection_depth.ecsv (+ stdout). Local data only.
"""
import json
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table
from scipy.optimize import curve_fit

DATA = Path("/data")


def logistic(m, cmax, m50, w):
    return cmax / (1 + np.exp((m - m50) / w))


def fit(t, col="passed"):
    m = np.asarray(t["mag"], float)
    y = np.asarray(t[col], float)
    try:
        p, cov = curve_fit(logistic, m, y, p0=[0.95, np.median(m), 0.3],
                           bounds=([0.3, m.min() - 2, 0.05], [1.0, m.max() + 2, 2.0]))
        return p, np.sqrt(np.diag(cov))
    except Exception:
        return None, None


def mode_of(info, base):
    """'asteroid' or 'tno', from the speeds the run searched (runs without settings: from the name)."""
    v = (info.get("settings") or {}).get("vmin_arcsec_h")
    return "asteroid" if (float(v) >= 6 if v is not None else base.endswith("_mba")) else "tno"


def main(names):
    # archived runs (comparisons of two ways of searching, prototypes) only when asked for by name
    runs = [DATA / "runs" / n for n in names] if names else \
        [d for d in sorted((DATA / "runs").glob("*_inj_inj300")) if not (d / "ARCHIVED").exists()]
    rows = []
    for run in runs:
        f = run / "injection.ecsv"
        if not f.exists():
            continue
        t = Table.read(f)
        info = json.loads((run / "run.json").read_text())
        p, e = fit(t)
        if p is None:
            print(f"{run.name}: fit failed")
            continue
        base = run.name.replace("_inj_inj300", "")
        binfo = json.loads((DATA / "runs" / base / "run.json").read_text()) if (DATA / "runs" / base / "run.json").exists() else {}
        mode = mode_of(info, base)
        rows.append(dict(run=base, mode=mode, night=info.get("night"), filter=info.get("filter"),
                         exposures=len(info.get("exposures", [])) if isinstance(info.get("exposures"), list) else info.get("exposures"),
                         m50=round(float(p[1]), 2), m50_err=round(float(e[1]), 2), plateau=round(float(p[0]), 2),
                         width=round(float(p[2]), 2), est=round(float(info.get("maglim_median", np.nan)), 2),
                         n_pass_real=binfo.get("n_pass")))
    if not rows:
        print("no injection runs")
        return
    T = Table(rows=rows)
    T["m50_minus_est"] = np.round(T["m50"] - T["est"], 2)
    (DATA / "validation").mkdir(exist_ok=True)
    T.write(DATA / "validation" / "injection_depth.ecsv", overwrite=True)
    T.pprint(max_lines=-1, max_width=-1)
    for mode in ("asteroid", "tno"):
        s = T[T["mode"] == mode]
        if len(s):
            print(f"{mode}: depth = estimate {np.median(s['m50_minus_est']):+.2f} mag "
                  f"(scatter {np.std(s['m50_minus_est']):.2f}, n={len(s)})")


if __name__ == "__main__":
    main(sys.argv[1:])
