"""Astrometric and photometric accuracy on known objects, from data we already have.

For every known object recovered by a DECam run (list: /data/validation_known.json, made by the known-object
validation), measure it the same way `hunt ades` does (3 segment positions per night, PSF fit on the stack
along the track) and compare with JPL Horizons. No image downloads (cache only); one small Horizons query per
object, cached in /data/validation/horizons_cache.json, at least 1 s apart.

Output: /data/validation/known_astrometry.ecsv (one row per segment) and known_astrometry_summary.json.

    docker compose exec -T dashboard python scripts/validate_known_astrometry.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from astropy.table import Table

sys.path.insert(0, "/work")
from hunt import ades as AD          # noqa: E402
from hunt import decam as D          # noqa: E402
from hunt.gpulock import gpu_lock    # noqa: E402

DATA = Path("/data")
OUT = DATA / "validation"
CACHE = OUT / "horizons_cache.json"
# Horizons ids for objects that are not small bodies; others are passed as their designation/name
HORIZONS_ID = {"Nereid": ("802", None)}
SKIP = {"Laomedeia"}            # faint moon next to Neptune: no catalogue V, glare-dominated


def log(*a):
    print(*a, flush=True)


def horizons(name, station, jds, cache):
    key = f"{name}|{station}|{','.join(f'{j:.6f}' for j in jds)}"
    if key in cache:
        return cache[key]
    from astroquery.jplhorizons import Horizons
    hid, id_type = HORIZONS_ID.get(name, (name, "smallbody"))
    time.sleep(1.0)
    kw = {} if id_type is None else {"id_type": id_type}
    e = Horizons(id=hid, location=station, epochs=list(jds), **kw).ephemerides()
    vcol = "V" if "V" in e.colnames else ("Tmag" if "Tmag" in e.colnames else None)
    res = dict(ra=[float(v) for v in e["RA"]], dec=[float(v) for v in e["DEC"]],
               V=[float(v) if vcol and np.isfinite(v) else None for v in (e[vcol] if vcol else [np.nan] * len(e))],
               rate_ra=[float(v) for v in e["RA_rate"]], rate_dec=[float(v) for v in e["DEC_rate"]])
    cache[key] = res
    CACHE.write_text(json.dumps(cache))
    return res


def main():
    OUT.mkdir(exist_ok=True)
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    rows = [r for r in json.loads((DATA / "validation_known.json").read_text())
            if r["found"] and r["survey"] == "decam" and r["name"] not in SKIP]
    by_run = {}
    for r in rows:
        by_run.setdefault(r["run"], []).append(r)
    out = []
    for run_name, objs in sorted(by_run.items()):
        run = DATA / "runs" / run_name
        info = json.loads((run / "run.json").read_text())
        ex = json.loads((run / "exposures.json").read_text())
        cands = Table.read(run / "candidates.ecsv")
        todo = []
        for r in objs:
            ids = [int(cands["id"][i]) for i in range(len(cands)) if r["name"] in str(cands["known"][i])]
            if ids:
                todo.append((r, min(ids)))
        if not todo:
            continue
        log(f"== {run_name}: {', '.join(f'{r['name']} #{c}' for r, c in todo)}")
        paths = D.fetch(ex, int(info["ccdnum"]), log=log)          # cache only: the run downloaded them
        with gpu_lock(f"validate astrometry {run_name}", log=log):
            st = D.load_sequence(ex, paths, int(info["ccdnum"]), log=log,
                                 max_epochs=info["settings"].get("max_epochs_decam", 40))
        groups = AD.segments(st.times, 3)
        filt = str(ex[0].get("filter", info.get("filter", "")))[:2].strip()
        for r, cid in todo:
            tr = Table.read(run / "cands" / f"{cid:04d}_astrometry.csv")
            meas = AD.measure_nights(st, np.column_stack([tr["x"], tr["y"]]), min_snr=5.0, groups=groups)
            if not meas:
                log(f"   {r['name']} #{cid}: no segment reached S/N 5")
                continue
            try:
                h = horizons(r["name"], st.mpc_code, [m["mjd"] + 2400000.5 for m in meas], cache)
            except Exception as e:     # one failed lookup must not stop the rest
                log(f"   {r['name']}: Horizons failed: {type(e).__name__}: {str(e)[:120]}")
                continue
            for k, m in enumerate(meas):
                dra = (m["ra"] - h["ra"][k]) * np.cos(np.radians(m["dec"])) * 3600
                ddec = (m["dec"] - h["dec"][k]) * 3600
                out.append(dict(run=run_name, object=r["name"], cand=cid, filter=filt, segment=k, mjd=m["mjd"],
                                snr=m["snr"], rms_ra=m["rms_ra"], rms_dec=m["rms_dec"], dra=dra, ddec=ddec,
                                mag=m["mag"], V=h["V"][k] if h["V"][k] is not None else np.nan,
                                rate=float(np.hypot(h["rate_ra"][k], h["rate_dec"][k]))))
            last = [o for o in out if o["object"] == r["name"] and o["run"] == run_name]
            log(f"   {r['name']} #{cid}: n={len(last)} S/N {min(o['snr'] for o in last):.0f}-"
                f"{max(o['snr'] for o in last):.0f}  O-C RA {np.mean([o['dra'] for o in last]):+.3f}\" "
                f"Dec {np.mean([o['ddec'] for o in last]):+.3f}\"  mag-V {np.nanmean([o['mag'] - o['V'] for o in last]):+.2f}")
    if not out:
        log("nothing measured")
        return
    t = Table(rows=out)
    t.write(OUT / "known_astrometry.ecsv", overwrite=True)

    def stats(sel):
        s = t[sel]
        tot = np.hypot(s["dra"], s["ddec"])
        sig = np.hypot(s["rms_ra"], s["rms_dec"])
        return dict(n=len(s), objects=len(set(zip(s["run"], s["object"]))),
                    mean_dra=round(float(np.mean(s["dra"])), 3), mean_ddec=round(float(np.mean(s["ddec"])), 3),
                    rms_dra=round(float(np.sqrt(np.mean(s["dra"] ** 2))), 3),
                    rms_ddec=round(float(np.sqrt(np.mean(s["ddec"] ** 2))), 3),
                    median_total=round(float(np.median(tot)), 3), p90_total=round(float(np.percentile(tot, 90)), 3),
                    median_claimed=round(float(np.median(sig)), 3),
                    chi_ra=round(float(np.sqrt(np.mean((s["dra"] / np.maximum(s["rms_ra"], 1e-3)) ** 2))), 2),
                    chi_dec=round(float(np.sqrt(np.mean((s["ddec"] / np.maximum(s["rms_dec"], 1e-3)) ** 2))), 2))
    snr = np.asarray(t["snr"])
    summary = dict(all=stats(np.ones(len(t), bool)),
                   snr_lt10=stats(snr < 10) if (snr < 10).any() else None,
                   snr_10_30=stats((snr >= 10) & (snr < 30)) if ((snr >= 10) & (snr < 30)).any() else None,
                   snr_ge30=stats(snr >= 30) if (snr >= 30).any() else None,
                   mag_minus_V={f: round(float(np.nanmedian(t["mag"][t["filter"] == f] - t["V"][t["filter"] == f])), 2)
                                for f in sorted(set(t["filter"]))})
    (OUT / "known_astrometry_summary.json").write_text(json.dumps(summary, indent=1))
    log(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
