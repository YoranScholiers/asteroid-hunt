"""Old and new way of linking leads between nights, compared on the stored searches. Reads only, asks no service.

python scripts/link_ab.py [--shifts 20] [--show RUN#ID ...] [--out FILE.json]
known:  asteroids that got the same name on two nights: are the two linked?
wrong:  links between two different names.
chance: every night moved a few arcmin in its own direction, so nothing real can match: what is still linked?
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hunt import link  # noqa: E402

R = dict(method="rotation")
METHODS = {"old": dict(method="straight"),
           "A": dict(**R, rot_rate=0.25, rot_rate_weak=0.25, score=False, names_differ=True),     # first version
           "B": dict(**R, rot_rate=0.25, rot_rate_weak=0.25),
           "C": dict(**R, rot_rate=0.25, rot_rate_weak=0.25, rate_frac=0.05),
           "D": dict(**R, rot_rate=0.40, rot_rate_weak=0.15, rate_frac=0.05),
           "E": dict(**R, rot_rate=0.40, rot_rate_weak=0.25, rate_frac=0.05),
           "F": dict(**R, rot_rate=0.60, rot_rate_weak=0.15, rate_frac=0.05)}     # the default


def shifted(c, seed):
    c, rng = c.copy(), np.random.default_rng(seed)
    for n in sorted(set(c["night"])):
        m = np.asarray(c["night"]) == n
        r, a = rng.uniform(3, 7) / 60, rng.uniform(0, 2 * np.pi)
        c["dec_mid"][m] += r * np.sin(a)
        c["ra_mid"][m] += r * np.cos(a) / np.cos(np.radians(c["dec_mid"][m]))
    return c


def count(c, pairs):
    """Links by kind. 'clear' = two unknown leads that both pass the cuts."""
    k, p = np.asarray(c["known"]), np.asarray(c["primary"])
    out = dict(all=0, unknown=0, clear=0, wrong=0, one_name=0)
    for q in pairs:
        i, j = q["i"], q["j"]
        out["all"] += 1
        out["unknown"] += not k[i] and not k[j]
        out["clear"] += bool(not k[i] and not k[j] and p[i] and p[j])
        out["one_name"] += bool(k[i]) != bool(k[j])
        out["wrong"] += bool(k[i] and k[j] and k[i] != k[j])
    return out


def chance(args):
    c, seed = args
    s = shifted(c, seed)
    return {m: count(s, link.link(s, **kw)) for m, kw in METHODS.items()}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--shifts", type=int, default=20)
    a.add_argument("--jobs", type=int, default=6)
    a.add_argument("--show", nargs="*", default=[])
    a.add_argument("--nights", default="", help="only nights starting with this (2019), or not (^2019)")
    a.add_argument("--out")
    a = a.parse_args()
    c = link.load_candidates()
    if a.nights:
        no = a.nights.startswith("^")
        c = c[[str(x).startswith(a.nights.strip("^")) != no for x in c["night"]]]
    for n in ("mag", "ra_rate", "dec_rate"):
        c[n] = np.asarray(c[n], float)
    print(f"{len(c)} leads, {len(set(c['night']))} nights")
    known, night, t = np.asarray(c["known"]), np.asarray(c["night"]), np.asarray(c["mjd_mid"], float)
    v = np.hypot(c["ra_rate"], c["dec_rate"])
    rot = link.rotation(c)
    plain = {n: np.asarray(c[n], float) for n in ("mjd_mid", "ra_mid", "dec_mid", "ra_rate", "dec_rate")}
    # every asteroid x pair of nights that the rules allow (0.5 to 3 days, slow ones to 10)
    want = {}
    for name in sorted(set(known) - {""}):
        ix = np.nonzero(known == name)[0]
        for i in ix:
            for j in ix:
                d = t[j] - t[i]
                if c["run"][i] != c["run"][j] and 0.5 <= d <= (3 if v[i] + v[j] > 12 else 10) and (c["primary"][i] or c["primary"][j]):
                    want.setdefault((name, night[i], night[j]), []).append((int(i), int(j)))
    p = np.asarray(c["primary"], bool)
    clear = {k for k, q in want.items() if any(p[i] and p[j] for i, j in q)}        # both nights pass the cuts
    res = dict(leads=len(c), known_wanted=len(want), methods={}, gaps={})
    pairs = {m: link.link(c, **kw) for m, kw in METHODS.items()}
    with ProcessPoolExecutor(a.jobs) as ex:
        ch = list(ex.map(chance, [(c, s) for s in range(a.shifts)]))
    for m, ps in pairs.items():
        have = {frozenset((p["i"], p["j"])) for p in ps}
        got = {k for k, q in want.items() if any(frozenset(x) in have for x in q)}
        res["methods"][m] = dict(known=len(got), real=count(c, ps),
                                 chance={k: round(float(np.mean([x[m][k] for x in ch])), 2) for k in ch[0][m]},
                                 lost_vs_old=None)
        pairs[m] = (ps, have, got)
    for m, (ps, have, got) in pairs.items():
        r = res["methods"][m]
        r["lost_vs_old"], r["won_vs_old"] = len(pairs["old"][2] - got), len(got - pairs["old"][2])
        r["clear_known"] = len(got & clear)
        print(f"{m:4s} known {r['known']}/{len(want)}, clear {len(got & clear)}/{len(clear)} (lost {r['lost_vs_old']}, won {r['won_vs_old']})  real {r['real']}  chance {r['chance']}")
    # how far off is the prediction for the known ones (best pair of each), per gap and speed
    for lo, hi in ((0.5, 1.5), (1.5, 2.5), (2.5, 3.01), (3.01, 10)):
        for slow in (False, True):
            old, new, per_h, d_au = [], [], [], []
            for q in want.values():
                i, j = min(q, key=lambda x: link.misfit(plain, *x, rot)[0][0])
                d = t[j] - t[i]
                if lo <= d < hi and (v[i] + v[j] <= 12) == slow:
                    m, w = (float(x[0]) for x in link.misfit(plain, i, j, rot))
                    cd = np.cos(np.radians(c["dec_mid"][i]))
                    old.append(np.hypot(((c["ra_mid"][j] - c["ra_mid"][i] + 180) % 360 - 180) * cd * 3600 - c["ra_rate"][i] * d * 24,
                                        (c["dec_mid"][j] - c["dec_mid"][i]) * 3600 - c["dec_rate"][i] * d * 24))
                    new.append(m)
                    per_h.append(m / d / 24)
                    d_au.append(w)
            if new:
                pc = lambda x: [round(float(z), 2) for z in np.percentile(x, [50, 80, 90, 95])]  # noqa: E731
                res["gaps"][f"{lo}-{hi} d {'slow' if slow else 'fast'}"] = dict(n=len(new), old=pc(old), new=pc(new), new_per_hour=pc(per_h), inv_dist=pc(d_au))
                print(f"{lo}-{hi} d {'slow' if slow else 'fast'}: n {len(new)}  off by, old {pc(old)}  new {pc(new)} arcsec (50/80/90/95%); new per hour {pc(per_h)}; 1/AU {pc(d_au)}")
    # why the clear known pairs are missed: the first rule that says no, else another lead matched better
    mag = np.asarray(c["mag"], float)
    for m in [x for x in METHODS if x not in ("old", "A")]:
        kw, why = METHODS[m], {}
        for k in clear - pairs[m][2]:
            i, j = min((x for x in want[k] if p[x[0]] and p[x[1]]), key=lambda x: link.misfit(plain, *x, rot)[0][0])
            d, off = t[j] - t[i], float(link.misfit(plain, i, j, rot)[0][0])
            dv = float(np.hypot(c["ra_rate"][i] - c["ra_rate"][j], c["dec_rate"][i] - c["dec_rate"][j]))
            word = ("speed" if dv > kw.get("rate_frac", 0.1) * (v[i] + v[j]) / 2 * max(1, d) + 0.5 else
                    "brightness" if abs(mag[i] - mag[j]) > 1.5 else
                    "place" if off > 3 + kw["rot_rate"] * d * 24 else "another matched better")
            why.setdefault(word, []).append(f"{k[0]} {k[1]}/{k[2][5:]} off {off:.1f} dv {dv:.1f}" + (" OLD LINKED IT" if k in pairs["old"][2] else ""))
        print(f"{m}: clear known pairs missed:", {w: len(x) for w, x in why.items()})
        if m in ("D", "F"):
            for w, x in why.items():
                print("   ", w, x[:15])
    names = [f"{x}#{y}" for x, y in zip(c["run"], c["id"])]
    for s in a.show:
        i = names.index(s)
        print(s, {m: [(names[p["j"] if p["i"] == i else p["i"]], round(p["sep_arcsec"], 1), round(p["tol_arcsec"], 1))
                      for p in ps if i in (p["i"], p["j"])] for m, (ps, _, _) in pairs.items()})
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
