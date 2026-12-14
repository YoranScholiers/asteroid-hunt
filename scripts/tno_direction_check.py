"""Is a slow (TNO-speed) candidate's motion physically possible for a distant solar-system object?

At TNO distances the apparent motion is dominated by Earth's own orbital motion (parallax): its direction and
size follow from the field's position and the date, plus a small own motion (circular orbit speed at that
distance, any inclination). Artefacts that drift slowly during a night (refraction, residuals of bright stars)
move in directions unrelated to that. This script computes, per run, the range of apparent motions of bound
objects at 20-200 AU and checks every TNO-speed candidate against it.

Validation: the known TNOs must pass; the false positives of time-scrambled runs show what fraction of noise
passes by chance.

    docker compose exec -T dashboard python scripts/tno_direction_check.py [run ...]
Output: /data/validation/tno_direction.ecsv and a summary on stdout. Local data only, no network.
"""
import json
import sys
from pathlib import Path

import numpy as np
from astropy.table import Table

DATA = Path("/data")
from hunt.motion import allowed_motions, check  # noqa: E402  (shared with the pipeline flag)


def tno_runs():
    out = []
    for p in sorted((DATA / "runs").glob("decam_*/run.json")):
        info = json.loads(p.read_text())
        s = info.get("settings", {})
        if info.get("archived") or not s.get("vmax_arcsec_h") or s["vmax_arcsec_h"] > 6.5:
            continue
        out.append(p.parent)
    return out


def main(names):
    runs = [DATA / "runs" / n for n in names] if names else tno_runs()
    rows = []
    for run in runs:
        if not (run / "candidates.ecsv").exists():
            continue
        t = Table.read(run / "candidates.ecsv")
        if len(t) == 0 or not {"mjd_mid", "ra_mid", "dec_mid", "ra_rate", "dec_rate"} <= set(t.colnames):
            continue
        info = json.loads((run / "run.json").read_text())
        kind = ("scramble" if "scramble" in run.name else "inject" if "inj" in run.name else "real")
        mjd = float(np.nanmedian(t["mjd_mid"]))
        allowed = allowed_motions(float(np.nanmedian(t["ra_mid"])), float(np.nanmedian(t["dec_mid"])), mjd)
        for c in t:
            st = str(c["status"])
            if st not in ("PASS", "KNOWN", "UNCHECKED", "REPORTED") or not np.isfinite(c["ra_rate"]):
                continue
            ok, dang = check((float(c["ra_rate"]), float(c["dec_rate"])), allowed)
            known = str(c["known"]) if c["known"] is not np.ma.masked and str(c["known"]) not in ("", "--") else ""
            rows.append(dict(run=run.name, kind=kind, id=int(c["id"]), status=st, known=known, lh=float(c["lh"]),
                             mag=float(c["mag"]), rate=float(np.hypot(c["ra_rate"], c["dec_rate"])),
                             physical=ok, off_deg=round(dang, 1)))
    if not rows:
        print("no candidates")
        return
    T = Table(rows=rows)
    (DATA / "validation").mkdir(exist_ok=True)
    T.write(DATA / "validation" / "tno_direction.ecsv", overwrite=True)
    for label, sel in [("known objects", (T["known"] != "") & (T["kind"] == "real")),
                       ("unknown candidates, real runs", (T["known"] == "") & (T["kind"] == "real")),
                       ("false positives, scrambled runs", T["kind"] == "scramble")]:
        s = T[sel]
        if len(s):
            print(f"{label}: {int(s['physical'].sum())}/{len(s)} physically possible")
    for r in T[(T["known"] != "") & (T["kind"] == "real")]:
        print(f"   known {r['known']} in {r['run']}: {'ok' if r['physical'] else 'NOT ok'} (off {r['off_deg']} deg)")
    for r in T[(T["known"] == "") & (T["kind"] == "real") & (T["lh"] >= 13)]:
        print(f"   candidate {r['run']} #{r['id']} lh {r['lh']:.1f} mag {r['mag']:.2f}: "
              f"{'possible' if r['physical'] else 'NOT possible'} (off {r['off_deg']} deg)")


if __name__ == "__main__":
    main(sys.argv[1:])
