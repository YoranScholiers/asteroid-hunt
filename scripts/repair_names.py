"""Repair searches made before 2026-12-27 while SkyBoT was down: leads that got the name of an asteroid up to 10' away.

    python scripts/repair_names.py list                     # which searches and leads; reads tables only
    python scripts/repair_names.py look OUT                 # + dot check and pictures from the cached images -> OUT
    python scripts/repair_names.py apply OUT [--check]      # write the new labels (backups *.bak-names); --check = then
                                                            # ask JPL + the MPC about the leads that stay (mpc-check --ids)

    ... --elsewhere                                         # instead: names from an uncertain orbit (any search) on a lead
                                                            # > 20" away, while a passing lead within 20" has that name
                                                            # and the two tracks never touch (vet.match_known, 2027-01-01)

A wrong name (known_sep > 20") goes away and the lead gets the status it would have had without it: KNOWN under JPL's
name when JPL's precise position agrees (<= 15"), REPORTED, DUP, low (fails a cut, the dot check included) or PASS.
Lead numbers, marks (notes.json), scores and follow-up records stay as they are. Never touches ARCHIVED searches.
"""
import argparse
import json
import shutil
import sys
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hunt import names, sanity, vet          # noqa: E402

RUNS = Path("/data/runs")
FAR = 20.0
ELSEWHERE = False


def txt(v):
    s = str(v)
    return "" if s in ("--", "None", "nan") else s


def new_status(r, info, beside=np.nan):
    """(status, known name) of one wrongly named row."""
    jpl = txt(r["jpl_match"]) if "jpl_match" in r.colnames else ""
    if jpl:
        return "KNOWN", jpl
    if "mpc_dup" in r.colnames and int(r["mpc_dup"]) > 0:
        return "REPORTED", ""
    if int(r["alias_of"]) > 0:
        return "DUP", ""
    return ("PASS" if would_pass(r, info, beside) else "low"), ""


def would_pass(r, info, beside=np.nan):
    """Does the track of this row pass the cuts of its own search?"""
    s = info["settings"]
    c = dict(lh=r["lh"], nobs=r["nobs"], psf_corr=r["psf_corr"], frac_pos=r["frac_pos"], mean_med_ratio=r["mean_med"],
             near_mask=r["near_mask"], far_epochs=r["far_epochs"], far_snr=r["far_snr"], far_ratio=r["far_ratio"],
             lh_a=r["lh_half1"], lh_b=r["lh_half2"], exp_a=r["exp_half1"], exp_b=r["exp_half2"])
    nm = s.get("near_mask_max")
    vet.classify(c, s["lh_min"], info["min_obs"], near_mask_max=0.25 if nm is None else nm, far_snr_min=5.0)
    if s.get("clear_dot"):
        c["beside"] = beside if np.isfinite(beside) else float(r["beside"])
        vet.clear_sky(vet.clear_dot(c, info["epochs"], s["lh_min"]))
    return bool(c["pass"]) and not beside > vet.BESIDE_MAX


def track(d, cid):
    a = Table.read(d / "cands" / f"{int(cid):04d}_astrometry.csv")
    return np.column_stack([a["x"], a["y"]])


def elsewhere(d, info, t):
    """Rows named after an asteroid that another lead of this search, where it was predicted, already is."""
    named = [i for i, r in enumerate(t) if r["status"] == "KNOWN" and txt(r["known"])]
    far = [i for i in named if float(t["known_sep"][i]) > FAR]
    out = []
    for i in far:
        k = names.asteroid_key(t["known"][i])
        own = [j for j in named if names.asteroid_key(t["known"][j]) == k
               and names.is_owner(float(t["known_sep"][j]), float(t["lh"][j]), would_pass(t[j], info))]
        if own:
            best = max(own, key=lambda j: float(t["lh"][j]))
            try:
                if not names.touches(track(d, t["id"][i]), track(d, t["id"][best])):
                    out.append(i)
            except OSError:                                            # track not kept: leave the name
                pass
    return out


def affected():
    """[(folder, run.json, table, indices of the wrongly named rows)]"""
    out = []
    for f in sorted(RUNS.glob("decam_*/candidates.ecsv")):
        d = f.parent
        if (d / "ARCHIVED").exists() or not (d / "run.json").exists():
            continue
        # a revet writes its own log (2026-12-28: two searches of October 2025 were missed for that)
        if not ELSEWHERE and not any("SkyBoT fallback" in g.read_text() for g in (d / "log.txt", d / "revet_log.txt") if g.exists()):
            continue
        info = json.loads((d / "run.json").read_text())
        s = info.get("settings") or {}
        t = Table.read(f)
        if s.get("inject") or s.get("scramble") or "known_sep" not in t.colnames:
            continue
        if ELSEWHERE:
            rows = elsewhere(d, info, t)
        else:
            rows = [i for i, r in enumerate(t) if r["status"] == "KNOWN" and float(r["known_sep"]) > FAR]
        if rows:
            out.append((d, info, t, rows))
    return out


def look(out):
    """Dot check + pictures for the leads that would stay; /data/runs is only read."""
    from hunt import cli
    from hunt import decam as D
    from hunt.gpulock import gpu_lock
    out = Path(out)
    for d, info, t, rows in affected():
        todo = [i for i in rows if new_status(t[i], info)[0] == "PASS"]
        o = out / d.name
        if not todo or (o / "beside.json").exists():
            continue
        (o / "cands").mkdir(parents=True, exist_ok=True)
        ex, ccd = json.loads((d / "exposures.json").read_text()), int(info["ccdnum"])
        if D.missing_files(ex, ccd):
            print(f"{d.name}: images not all cached, skipped", flush=True)
            continue
        with gpu_lock(f"names repair {d.name}"):
            opts = SimpleNamespace(**info["settings"])
            st = D.load_sequence(ex, D.fetch(ex, ccd, log=lambda *a: None), ccd, log=lambda *a: None,
                                 max_epochs=opts.max_epochs_decam, **cli._loader_opts(opts))
            res = {}
            for i in todo:
                r, cid = t[i], int(t["id"][i])
                a = Table.read(d / "cands" / f"{cid:04d}_astrometry.csv")
                if len(a) != len(st.times):
                    raise RuntimeError(f"{d.name}: {len(st.times)} images now, {len(a)} then")
                c = dict(id=cid, track=np.column_stack([a["x"], a["y"]]), lh=float(r["lh"]), nobs=int(r["nobs"]), dist=0,
                         flux=10 ** (-0.4 * (float(r["mag"]) - vet.ZP_COMMON)), lh_a=float(r["lh_half1"]),
                         lh_b=float(r["lh_half2"]), exp_a=float(r["exp_half1"]), exp_b=float(r["exp_half2"]))
                m, stp, mean, med = vet.metrics(st, c)
                c.update(m, **{"pass": True})
                res[cid] = float(vet.dot_check(st, c)["beside"])
                if not c["dot_ok"]:
                    continue
                vet.plot_candidate(o / "cands" / f"{cid:04d}.png", st, c, stp, mean, med)
                vet.plot_site_sheet(o / "cands" / f"{cid:04d}_site.png", c, stp, mean, med, st.maglim)
            del st
        (o / "beside.json").write_text(json.dumps(res))
        print(f"{d.name}: {len(todo)} looked at, {sum(not v > vet.BESIDE_MAX for v in res.values())} stay", flush=True)
        time.sleep(3)


def apply(out, check):
    out = Path(out)
    for d, info, t, rows in affected():
        f = out / d.name / "beside.json"
        beside = {int(k): v for k, v in json.loads(f.read_text()).items()} if f.exists() else {}
        new = {i: new_status(t[i], info, beside.get(int(t["id"][i]), np.nan)) for i in rows}
        if any(s == "PASS" and int(t["id"][i]) not in beside for i, (s, _) in new.items()):
            print(f"{d.name}: not looked at yet, left as it is", flush=True)
            continue
        for g in ("candidates.ecsv", "run.json", "mpc_check.ecsv", "known_objects.ecsv"):
            if (d / g).exists() and not (d / f"{g}.bak-names").exists():
                shutil.copy2(d / g, d / f"{g}.bak-names")
        t["known"], t["status"] = t["known"].astype("U60"), t["status"].astype("U12")
        if "beside" not in t.colnames:
            t["beside"] = np.full(len(t), np.nan)
        old = {}
        for i, (s, name) in new.items():
            cid = int(t["id"][i])
            old[cid] = f"{t['known'][i]} ({float(t['known_sep'][i]):.0f}\")"
            t["status"][i], t["known"][i], t["known_sep"][i] = s, name, np.nan
            t["beside"][i] = beside.get(cid, np.nan)
        for g in (out / d.name / "cands").glob("*") if (out / d.name / "cands").exists() else []:
            if not (d / "cands" / g.name).exists():
                shutil.copyfile(g, d / "cands" / g.name)
        t.write(d / "candidates.ecsv", overwrite=True)
        found = {txt(k) for k, s in zip(t["known"], t["status"]) if s == "KNOWN"} - {""}
        info["known_recovered"] = sorted(found)
        info["known_missed"] = [n for n in info.get("known_expected") or [] if n not in found]
        info["n_pass"] = int(sum(s in ("PASS", "UNCHECKED") for s in t["status"]))
        left = [int(t["id"][i]) for i, (s, _) in new.items() if s == "PASS"]
        info["names_repaired"] = dict(time=time.time(), old_names=old, leads=left)
        (d / "run.json").write_text(json.dumps(info, indent=1, default=str))
        kf = d / "known_objects.ecsv"
        if kf.exists():
            k = Table.read(kf)
            k["found"] = [str(n) in found for n in k["name"]]
            k.write(kf, overwrite=True)
        sanity.update(d, log=lambda *a: None)
        print(f"{d.name}: {len(rows)} names removed, {len(left)} leads stay", flush=True)
    if check:
        from hunt import mpc
        for f in sorted(RUNS.glob("decam_*/run.json")):
            info = json.loads(f.read_text())
            ids = (info.get("names_repaired") or {}).get("leads")
            if ids and not any(set(ids) <= set(p["ids"]) for p in info.get("mpc_check_partial") or []):
                mpc.check_run(f.parent, ids=ids, log=lambda m: print("  ", m, flush=True))
                time.sleep(5)


def show():
    n = {}
    for d, info, t, rows in affected():
        c = {}
        for i in rows:
            s = new_status(t[i], info)[0]
            c[s] = c.get(s, 0) + 1
            if s == "PASS":
                c.setdefault("leads", []).append(int(t["id"][i]))
            n[s] = n.get(s, 0) + 1
        print(d.name, c)
    print("total (before the dot check):", n)


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("list", "look", "apply"))
    p.add_argument("out", nargs="?")
    p.add_argument("--check", action="store_true")
    p.add_argument("--elsewhere", action="store_true")
    a = p.parse_args()
    ELSEWHERE = a.elsewhere
    show() if a.what == "list" else look(a.out) if a.what == "look" else apply(a.out, a.check)
