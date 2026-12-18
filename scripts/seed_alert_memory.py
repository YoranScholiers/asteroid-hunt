"""One-off (2026-12-18): fill the follow-up alert memory (/data/followup/alerted.json, private) with every lead that
was already reported as a new two-night object (run.json followup_auto.new_checked), so a re-search that renumbers
leads does not alert them again. --before ISO-time: only follow-ups finished before then. Prints counts only."""
import argparse
import json
import warnings

from astropy.table import Table

import hunt.followup as F

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--before", default="9999")
ap.add_argument("--memory", default=str(F.ALERTED))
a = ap.parse_args()
F.ALERTED = F.Path(a.memory)
mem = F.alert_memory()
n = 0
for d in sorted(F.RUNS.glob("decam_*")):
    try:
        fa = json.loads((d / "run.json").read_text()).get("followup_auto") or {}
        if not fa.get("new_checked") or fa.get("time", "") >= a.before or not (d / F.OUT).exists():
            continue
        t = Table.read(d / F.OUT)
    except Exception:
        continue
    for cid in fa["new_checked"]:
        s, rate = F.sightings(d.name, int(cid), t)
        if s and not F.seen_before(s, rate, mem):
            F.remember(s, f"{d.name}#{int(cid)}", mem)
            n += 1
print(f"remembered {n} earlier alerted lead(s) in {F.ALERTED}")
