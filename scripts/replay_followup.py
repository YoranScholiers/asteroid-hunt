"""Offline, aggregate-only replay of stored DECam tables against a read-only snapshot.

Run with PYTHONPATH=. python scripts/replay_followup.py SNAPSHOT.
Use the same script with both checkouts. No catalogue calls or notifications.
A stored verdict is not a new image measurement.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from astropy.table import Table

from hunt import followup as F, recover as R


def replay(root):
    F.RUNS = root / "runs"
    stats = Counter()
    for p in (root / "ades_drafts").glob("*.psv"):
        measurements = F._ades_sightings_file(p)
        nights = {int(r["mjd"] - .5) for r in measurements}
        stats["combined drafts"] += 1
        stats["drafts under two observing nights"] += int(len(nights) < 2)
    for path in sorted(F.RUNS.glob("decam_*/run.json")):
        d = path.parent
        o = json.loads(path.read_text())
        st = o.get("settings", {})
        if (d / "ARCHIVED").exists() or st.get("inject") or st.get("scramble"):
            continue
        if not (d / "candidates.ecsv").exists():
            continue
        stats["runs"] += 1
        fast, slow = d / F.OUT, d / "recovery.ecsv"
        if not fast.exists() and not slow.exists():
            continue
        night, ccd = o["night"], int(o["ccdnum"])
        rates = F.lead_rates(d.name)
        filt = F.disc_filter(d.name)
        if slow.exists():
            t = Table.read(slow)
            for r in t:
                if "QE112" in str(r["known"]) and str(r["night"]) == "2022-08-21":
                    verdict = F.effective_verdict(r, t.colnames, rates[int(r["id"])], night, ccd, filt)[0]
                    stats["QE112 " + verdict] += 1
            if hasattr(F, "merge_slow"):
                # Simulate the automatic queue on existing slow measurements in memory.
                ids = {int(r["id"]) for r, k in F._leads(d.name, include_known=False, fast=False, auto=True)}
                t = t[np.isin(t["id"], list(ids))]
                if len(t) and "ra_rec" in t.colnames:
                    t = F.current_rows(d, t)
                    if len(t):
                        t["kind"], t["slow"], t["ccd"] = "lead", True, ccd
                        stats["slow candidates for checks"] += len(F.new_two_night(t, rates, night, filt))
        if not fast.exists():
            continue
        t = Table.read(fast)
        stats["fast input rows"] += len(t)
        if hasattr(F, "current_rows"):
            t = F.current_rows(d, t)
        stats["fast retained rows"] += len(t)
        new = F.new_two_night(t, rates, night, filt)
        stats["fast potential before prior reports and marks"] += len(new)
        stats["fast fully checked before prior reports and marks"] += sum(
            F.fully_checked(t, k, nights) for k, nights in new.items())
        if night == "2019-08-31" and ccd == 28 and d.name.endswith("_mba"):
            stats["mixed identity admitted"] += int(21 in new)
        if night == "2022-08-24" and ccd == 28 and d.name.endswith("_mba"):
            stats["false recovery admitted"] += int(20 in new)
        if {"known", "mag_disc", "kind"} <= set(t.colnames):
            score = F.control_score(t)
            if score:
                stats["stored known recovered"] += score[0]
                stats["stored known tested"] += score[1]
    return stats


def injection(root):
    """Use actual exposure cadence with synthetic matched-filter images. No FITS or GPU."""
    rng = np.random.default_rng(42)
    stats = Counter()
    for path in sorted((root / "runs").glob("decam_2019-08-31_*_mba/exposures.json")):
        if (path.parent / "ARCHIVED").exists():
            continue
        times = np.array([np.datetime64(e["date"].removesuffix("+00:00").removesuffix("Z")) for e in json.loads(path.read_text())][:20])
        if len(times) != 20:
            continue
        elapsed = (times - times[0]) / np.timedelta64(1, "h")
        for edge in (False, True):
            x = np.rint(elapsed * 24 / .263).astype(int) + (-15 if edge else 5)
            xy = np.column_stack((x, np.full_like(x, 4)))
            on = x > 2
            if on.sum() < 5:
                continue
            for _ in range(10):
                ps = rng.normal(size=(len(times), 9, int(max(x)) + 6))
                fs = np.ones_like(ps)
                ps[on, 4, x[on]] += 4
                for scrambled in (False, True):
                    order = rng.permutation(len(times)) if scrambled else np.arange(len(times))
                    p, f, track = ps[order], fs[order], xy[on]
                    if hasattr(R, "_select_epochs"):
                        p, f, track, _ = R._select_epochs(p, f, xy, times, on)
                    snr = R._box_stack(p, f, track, 1)[0]
                    case = ("edge" if edge else "full") + (" scrambled" if scrambled else " injected")
                    stats[case + " trials"] += 1
                    stats[case + " peak >= 5"] += int(np.nanmax(snr) >= 5)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    root = parser.parse_args().snapshot
    if not (root / "runs").is_dir():
        parser.error("snapshot must contain runs/")
    print(json.dumps(dict(**replay(root), **injection(root)), sort_keys=True, indent=2))
