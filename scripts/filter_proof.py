"""How much proof does another colour filter of the same night add? (user, 2027-01-02)

Looks (hunt/recover.py, other-filter mode) for five kinds of tracks, cached images only, never a download:
  known   asteroids with a name that the search found: how often are they seen again in the other filter?
  empty   the same tracks put at an empty place of the detector: how often does chance or a flaw look like one?
  junk    leads the user marked junk: a flaw of the detector can sit at the same place in every filter
  linked  unknown leads that are linked with another night; single: unknown leads of one night
Results go to <out>/looks.ecsv; the runs themselves are never written to.

  python scripts/filter_proof.py run [--out DIR] [--limit N]     (kbmod container; takes the GPU lock per group)
  python scripts/filter_proof.py table [--out DIR]
"""
import argparse
import collections
import contextlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from astropy.table import Table, vstack

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hunt import decam as D, followup as F, marks, recover as R          # noqa: E402

UNSURE = "can't tell"
OUT = Path("/data/validation/filter_proof")
TURN_S = 240        # hold the GPU lock this long at most before others get a turn
N_EMPTY, CLEAR_OF = 25, 15.0       # empty spots per detector and filter; arcsec they stay away from real detections


def no_network(*a, **k):
    raise RuntimeError("this test never asks an archive for anything")


def groups():
    """[(run, filter)] of finished single-night searches whose images in another filter of that night are all on disk."""
    linked = linked_ids()
    out = []
    for d in sorted(F.RUNS.glob("decam_*")):
        if (d / "ARCHIVED").exists() or not (d / "candidates.ecsv").exists():
            continue
        try:
            i = json.loads((d / "run.json").read_text())
            if i.get("status") == "incomplete" or (i.get("settings") or {}).get("inject") or (i.get("settings") or {}).get("scramble"):
                continue
            f0 = F.disc_filter(d.name)
            ex = D.find_exposures(i["night"], i.get("proposal"), i["ra"], i["dec"])
        except Exception:
            continue
        for f in F.BROAD:
            e = R._spread([x for x in ex if x["filter"] == f], F.AUTO_EXP)
            if f != f0 and len(e) >= R.MIN_SELF_TEMPLATE and D.missing_files(e, i["ccdnum"]) == 0:
                out.append((d.name, f, len(linked.get(d.name, ()))))
    return out


def linked_ids():
    from hunt.dashboard import needs_you
    n, out = needs_you(), {}
    for o in n["links"] + n["on_hold"]:
        for m in o["members"]:
            out.setdefault(m["run"], set()).add(int(m["id"]))
    return out


def tracks(run, linked, rng):
    """The candidates of this run to look for, with a column `kind`, and the empty spots added (ids from 90000)."""
    c = Table.read(F.RUNS / run / "candidates.ecsv")
    junk = marks.junk_ids(run)
    kind = {int(r["id"]): "known" for r, k in F._leads(run) if k == "known"}
    for r in c:
        cid = int(r["id"])
        if str(r["status"]) in ("PASS", "UNCHECKED") and float(r["rate_arcsec_h"]) >= F.MIN_RATE and cid not in kind:
            kind[cid] = "junk" if cid in junk else "linked" if cid in linked else \
                "single" if not (F._name(r, "known") or F._name(r, "jpl_match")) else None
    keep = c[[bool(kind.get(int(r["id"]))) for r in c]]
    if not len(keep):
        return None
    keep["kind"] = [kind[int(r["id"])] for r in keep]
    real = c[np.isin(np.asarray(c["status"]).astype(str), F.REAL_STATUS)]
    cosd = np.cos(np.radians(float(np.mean(keep["dec_mid"]))))
    spots, tries = [], 0
    source = [r for r in keep if r["kind"] != "junk"] or list(keep)
    while len(spots) < N_EMPTY and tries < 2000:
        tries += 1
        r = source[rng.integers(len(source))]
        a, s = rng.uniform(0, 2 * np.pi), rng.uniform(40, 200)
        ra, dec = float(r["ra_mid"]) + s * np.cos(a) / 3600 / cosd, float(r["dec_mid"]) + s * np.sin(a) / 3600
        sep = np.hypot((np.asarray(real["ra_mid"], float) - ra) * cosd, np.asarray(real["dec_mid"], float) - dec) * 3600
        if sep.min() > CLEAR_OF:
            spots.append((r.index, ra, dec))
    e = keep[[s[0] for s in spots]]
    e["id"], e["ra_mid"], e["dec_mid"] = 90000 + np.arange(len(e)), [s[1] for s in spots], [s[2] for s in spots]
    e["kind"] = ["empty"] * len(e)
    return vstack([keep, e], metadata_conflicts="silent")


def run(out, limit):
    from hunt.gpulock import gpu_lock
    D._request = no_network
    R._catalog, R._plot = (lambda *a: None), (lambda *a, **k: None)
    linked = linked_ids()
    todo = groups()
    print(f"{len(todo)} detector/filter pairs on disk", flush=True)
    (out / "parts").mkdir(parents=True, exist_ok=True)
    rng, held = np.random.default_rng(20270102), None
    for n, (name, f, _) in enumerate(todo[:limit]):
        part = out / "parts" / f"{name}_{f}.ecsv"
        if part.exists():
            continue
        t = tracks(name, linked.get(name, set()), rng)
        if t is None:
            continue
        tmp = out / "work" / f"{name}_{f}"
        tmp.mkdir(parents=True, exist_ok=True)
        for x in ("run.json", "exposures.json"):
            (tmp / x).write_bytes((F.RUNS / name / x).read_bytes())
        t.write(tmp / "candidates.ecsv", overwrite=True)
        i = json.loads((tmp / "run.json").read_text())
        try:
            if held is None:                       # a few pieces per turn, then the other jobs get theirs
                held = contextlib.ExitStack()
                held.enter_context(gpu_lock("filter test"))
                since = time.time()
            r = R.recover(str(tmp), ids=[int(x) for x in t["id"]], only=[(i["night"], f)], max_exp=F.AUTO_EXP,
                          own_template=True, log=lambda *a: None)
            if time.time() - since > TURN_S:
                held.close()
                held = None
                time.sleep(5)
        except Exception as e:
            print(f"{name} {f}: {e!r}", flush=True)
            continue
        if r is None or not len(r):
            continue
        kinds = dict(zip(t["id"], t["kind"]))
        r["kind"], r["run"], r["filter0"] = [kinds[x] for x in r["id"]], name, F.disc_filter(name)
        r["lh"] = [float(t["lh"][t["id"] == x][0]) for x in r["id"]]
        r.write(part, overwrite=True)
        print(f"{n + 1}/{len(todo)} {name} {f}", dict(collections.Counter(zip(r["kind"], r["verdict"]))), flush=True)


def table(out):
    t = vstack([Table.read(p) for p in sorted((out / "parts").glob("*.ecsv"))], metadata_conflicts="silent")
    t.write(out / "looks.ecsv", overwrite=True)
    print(len(t), "looks,", len(set(t["run"])), "searches,", len(set(t["night"])), "nights")
    from hunt.export import _look_doubt, _usable_look
    from hunt.filtercheck import _words

    def says(r):
        v = F.effective_verdict(r, t.colnames, None, str(r["night"]), filt0=str(r["filter0"]))[0]
        return _words(dict(filter=str(r["filter"]), verdict=v, snr=float(r["snr"]), png=None,
                           usable=_usable_look(r, t.colnames, v), doubt=_look_doubt(r, t.colnames, r["filter0"])))["verdict"]
    said = np.array([says(r) for r in t])
    leads = collections.defaultdict(list)
    for r, s in zip(t, said):
        leads[str(r["kind"]), str(r["run"]), int(r["id"])].append(s)
    print(f"{'':8s}{'looks':>7s}{'seen':>6s}{'not':>6s}{'no answer':>10s}   leads seen in both other filters / looked at in both")
    for k in ("known", "linked", "single", "junk", "empty"):
        v = collections.Counter(said[t["kind"] == k])
        both = [x for (kind, *_), x in leads.items() if kind == k and sum(s != UNSURE for s in x) >= 2]
        print(f"{k:8s}{sum(v.values()):7d}{v['seen']:6d}{v['not seen']:6d}{v[UNSURE]:10d}"
              f"   {sum(x.count('seen') >= 2 for x in both)} / {len(both)}")
    print("known asteroids 'not seen':", [(str(r["run"]), int(r["id"]), str(r["filter"]), float(r["mag_disc"]))
                                          for r, s in zip(t, said) if r["kind"] == "known" and s == "not seen"])
    print("marked junk, but seen in both:", sorted((run, i) for (kind, run, i), x in leads.items()
                                                     if kind == "junk" and x.count("seen") >= 2))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("what", choices=["run", "table"])
    a.add_argument("--out", type=Path, default=OUT)
    a.add_argument("--limit", type=int)
    a = a.parse_args()
    run(a.out, a.limit) if a.what == "run" else table(a.out)
