"""Mark the MPC answers that were asked for moments without an image (found 2026-12-30).

Searches that add 2, 4 or more images into one epoch asked the MPC about the mean time of the epoch, more than 60 s from the
middle of any image, so "nobody reported this" could not be wrong. Marked tables (mpc_check.ecsv meta `wrong_times`) count
as not asked: the identity checks (hunt/idcheck.py) ask again, with the right times, at their usual slow pace.
JPL's answers were right. Only mpc_check.ecsv changes; a copy stays next to it (*.bak-times).

  python scripts/mpc_wrong_times.py            show what would be marked
  python scripts/mpc_wrong_times.py apply
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table
from astropy.time import Time

from hunt import mpc

RUNS = Path("/data/runs")
SHARE = 1 / 3              # of the epochs more than 60 s from every image


def wrong(run):
    """Share of a track's epochs that the MPC could not compare with any image, or None."""
    f = next(iter(sorted((run / "cands").glob("*_astrometry.csv"))), None)
    if f is None:
        return None
    images = Time([e["date"].rstrip("Z") for e in json.loads((run / "exposures.json").read_text())]).mjd
    t = np.asarray(Table.read(f)["mjd"], float)
    return float(np.mean(np.min(np.abs(t[:, None] - images[None]), axis=1) * 86400 > 60)) if len(images) and len(t) else None


def main(apply=False, runs=RUNS):
    n = leads = positions = 0
    for d in sorted(p.parent for p in runs.glob("*/mpc_check.ecsv")):
        try:
            info = json.loads((d / "run.json").read_text())
            if info.get("survey") not in ("decam", "cfht") or (wrong(d) or 0) < SHARE:
                continue
            c, m = Table.read(d / "candidates.ecsv"), Table.read(d / "mpc_check.ecsv")
        except (OSError, ValueError, KeyError) as e:
            print(f"{d.name}: skipped ({e!r})")
            continue
        if m.meta.get("wrong_times") or m.meta.get("image_times"):
            continue
        before = set(mpc.unanswered(c, m))
        m.meta["wrong_times"] = True
        new = [i for i in mpc.unanswered(c, m) if i not in before]
        n += 1
        if not (d / "ARCHIVED").exists():
            leads += len(new)
            positions += sum(len(mpc.image_positions(d, Table.read(d / "cands" / f"{i:04d}_astrometry.csv"))) for i in new)
        if apply:
            shutil.copy2(d / "mpc_check.ecsv", d / "mpc_check.ecsv.bak-times")
            mpc._replace(m, d / "mpc_check.ecsv")
    print(f"{n} searches {'marked' if apply else 'to mark'}; {leads} leads of current searches to ask again, "
          f"{positions} positions = about {positions // mpc.CND_CHUNK + 1} questions to the MPC")


if __name__ == "__main__":
    main("apply" in sys.argv[1:])
