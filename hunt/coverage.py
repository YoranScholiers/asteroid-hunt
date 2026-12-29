"""Ledger of what has been searched, so planning never repeats work; plus a sky-coverage map.

Ledger: /data/coverage/ledger.ecsv, one row per completed run (real searches only; injection and
scrambled calibration runs are recorded with kind='calibration' and never block planning).
"""
from pathlib import Path

import numpy as np
from astropy.table import Table, vstack

from . import locks

LEDGER = Path("/data/coverage/ledger.ecsv")


def record(info, stack, jd0, jd1, kind="search"):
    H, W = stack.shape
    corners = stack.wcs.pixel_to_world([0, W, W, 0], [0, 0, H, H])
    inj = info.get("injection") or {}
    row = dict(name=info["name"], kind=kind, mode=info["mode"], survey=info.get("survey", "ztf"),
               field=int(info.get("field", -1)), ccd=int(info.get("ccdnum", info.get("ccd", -1))),
               qid=int(info.get("qid", 0)), filter=info["filter"], jd0=float(jd0), jd1=float(jd1),
               mjd_first=float(stack.times[0]), mjd_last=float(stack.times[-1]), epochs=int(len(stack.times)),
               maglim_median=float(info.get("maglim_median", np.nan)),
               depth_est=float(info.get("maglim_median", np.nan) + 1.25 * np.log10(max(len(stack.times), 1))),
               dmin=float(info["settings"].get("dmin", 0)), dmax=float(info["settings"].get("dmax", 0)),
               ra_c=float(np.mean(corners.ra.deg)), dec_c=float(np.mean(corners.dec.deg)),
               corners_ra=",".join(f"{v:.4f}" for v in corners.ra.deg),
               corners_dec=",".join(f"{v:.4f}" for v in corners.dec.deg),
               n_pass=int(info.get("n_pass", -1)), n_known=len(info.get("known_recovered", [])),
               injection_found=float(inj.get("found", np.nan)))
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    t = Table(rows=[row])
    with locks.named("coverage", row["name"]):         # two searches can finish at the same time
        if LEDGER.exists():
            old = Table.read(LEDGER)
            old = old[old["name"] != row["name"]]          # re-running a unit replaces its entry
            t = vstack([old, t], metadata_conflicts="silent")
        t.write(LEDGER, overwrite=True)


def load():
    return Table.read(LEDGER) if LEDGER.exists() else None


def already_searched(plan, mode, filt, min_overlap=0.5):
    """Boolean mask over plan rows: same quadrant + filter + mode searched with >= min_overlap of the
    plan's time window covered by an earlier real search."""
    led = load()
    out = np.zeros(len(plan), bool)
    if led is None or len(plan) == 0:
        return out
    led = led[(led["kind"] == "search") & (led["mode"] == mode) & (led["filter"] == filt)]
    if "survey" in led.colnames:      # older ledgers have no survey column (all ZTF)
        led = led[np.array([str(x) in ("ztf", "--", "") for x in led["survey"]], bool)]
    for i, r in enumerate(plan):
        m = (led["field"] == r["field"]) & (led["ccd"] == r["ccd"]) & (led["qid"] == r["qid"])
        for l in led[m]:
            a0, a1 = float(r["jd0"]), float(r["jd1"])
            ov = max(0.0, min(a1, l["jd1"]) - max(a0, l["jd0"]))
            if ov >= min_overlap * max(a1 - a0, 1e-3):
                out[i] = True
                break
    return out


def sky_map(path, title="asteroid-hunt coverage"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon
    led = load()
    fig, ax = plt.subplots(figsize=(12, 6))
    if led is not None:
        led = led[led["kind"] == "search"]
        depth = np.array(led["depth_est"], float)
        norm = plt.Normalize(np.nanmin(depth) if len(depth) else 20, np.nanmax(depth) if len(depth) else 23)
        cmap = plt.get_cmap("viridis")
        for r, d in zip(led, depth):
            ra = np.array(r["corners_ra"].split(","), float)
            dec = np.array(r["corners_dec"].split(","), float)
            ax.add_patch(Polygon(np.column_stack([ra, dec]), closed=True, fc=cmap(norm(d)), ec="k", lw=0.3, alpha=0.8))
        sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        fig.colorbar(sm, ax=ax, label="estimated stack depth (mag)")
    # ecliptic and galactic plane for orientation
    from astropy.coordinates import SkyCoord, GeocentricTrueEcliptic, Galactic
    import astropy.units as u
    lon = np.linspace(0, 360, 721)
    for frame, lab, col in ((GeocentricTrueEcliptic(), "ecliptic", "orange"), (Galactic(), "galactic plane", "grey")):
        c = SkyCoord(lon * u.deg, np.zeros_like(lon) * u.deg, frame=frame).icrs
        o = np.argsort(c.ra.deg)
        ax.plot(c.ra.deg[o], c.dec.deg[o], ".", ms=1, color=col, label=lab)
    ax.set_xlim(360, 0)
    ax.set_ylim(-35, 90)
    ax.set_xlabel("RA (deg)")
    ax.set_ylabel("Dec (deg)")
    ax.set_title(title + (f" - {len(led)} units" if led is not None else " - nothing searched yet"))
    ax.legend(loc="lower left", markerscale=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
