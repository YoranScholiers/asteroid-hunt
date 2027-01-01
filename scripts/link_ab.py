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

METHODS = {"old": dict(method="straight"), "new 0.10": dict(method="rotation", rot_rate=0.10),
           "new 0.15": dict(method="rotation", rot_rate=0.15), "new 0.25": dict(method="rotation", rot_rate=0.25),
           "new 0.40": dict(method="rotation", rot_rate=0.40)}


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
    a.add_argument("--out")
    a = a.parse_args()
    c = link.load_candidates()
    for n in ("mag", "ra_rate", "dec_rate"):
        c[n] = np.asarray(c[n], float)
    print(f"{len(c)} leads, {len(set(c['night']))} nights")
    known, night, t = np.asarray(c["known"]), np.asarray(c["night"]), np.asarray(c["mjd_mid"], float)
    v = np.hypot(c["ra_rate"], c["dec_rate"])
    rot = link.rotation(c)
    # every asteroid x pair of nights that the rules allow (0.5 to 3 days, slow ones to 10)
    want = {}
    for name in sorted(set(known) - {""}):
        ix = np.nonzero(known == name)[0]
        for i in ix:
            for j in ix:
                d = t[j] - t[i]
                if c["run"][i] != c["run"][j] and 0.5 <= d <= (3 if v[i] + v[j] > 12 else 10) and (c["primary"][i] or c["primary"][j]):
                    want.setdefault((name, night[i], night[j]), []).append((int(i), int(j)))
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
        print(f"{m:9s} known {r['known']}/{len(want)} (lost {r['lost_vs_old']}, won {r['won_vs_old']})  real {r['real']}  chance {r['chance']}")
    # how far off is the prediction for the known ones (best pair of each), per gap and speed
    for lo, hi in ((0.5, 1.5), (1.5, 2.5), (2.5, 3.01), (3.01, 10)):
        for slow in (False, True):
            old, new, per_h, d_au = [], [], [], []
            for q in want.values():
                i, j = min(q, key=lambda x: link.misfit(c, *x, rot)[0])
                d = t[j] - t[i]
                if lo <= d < hi and (v[i] + v[j] <= 12) == slow:
                    m, w = link.misfit(c, i, j, rot)
                    cd = np.cos(np.radians(c["dec_mid"][i]))
                    old.append(np.hypot(((c["ra_mid"][j] - c["ra_mid"][i] + 180) % 360 - 180) * cd * 3600 - c["ra_rate"][i] * d * 24,
                                        (c["dec_mid"][j] - c["dec_mid"][i]) * 3600 - c["dec_rate"][i] * d * 24))
                    new.append(m)
                    per_h.append(m / d / 24)
                    d_au.append(w)
            if new:
                p = lambda x: [round(float(z), 2) for z in np.percentile(x, [50, 80, 90, 95])]  # noqa: E731
                res["gaps"][f"{lo}-{hi} d {'slow' if slow else 'fast'}"] = dict(n=len(new), old=p(old), new=p(new), new_per_hour=p(per_h), inv_dist=p(d_au))
                print(f"{lo}-{hi} d {'slow' if slow else 'fast'}: n {len(new)}  off by, old {p(old)}  new {p(new)} arcsec (50/80/90/95%); new per hour {p(per_h)}; 1/AU {p(d_au)}")
    missed = [(k, round(min(link.misfit(c, *x, rot)[0] for x in q), 1)) for k, q in want.items() if k not in pairs["new 0.25"][2]]
    print("known pairs the new way (0.25) misses:", missed[:25], len(missed))
    names = [f"{x}#{y}" for x, y in zip(c["run"], c["id"])]
    for s in a.show:
        i = names.index(s)
        print(s, {m: [(names[p["j"] if p["i"] == i else p["i"]], round(p["sep_arcsec"], 1), round(p["tol_arcsec"], 1))
                      for p in ps if i in (p["i"], p["j"])] for m, (ps, _, _) in pairs.items()})
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
