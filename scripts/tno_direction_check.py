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
from astropy import units as u
from astropy.coordinates import SkyCoord, get_body_barycentric_posvel
from astropy.table import Table
from astropy.time import Time

DATA = Path("/data")
GM_SUN = 2.959122082855911e-4        # AU^3/day^2
DISTANCES = [20, 25, 30, 35, 40, 45, 50, 60, 80, 100, 150, 200]


def allowed_motions(ra, dec, mjd, n_dir=72, speed=(0.7, 1.3)):
    """Apparent motions (arcsec/h, RA*cosDec and Dec) of bound objects at the given position and time:
    heliocentric distance 20-200 AU, speed 0.7-1.3 x circular (eccentric orbits), any direction in the plane
    perpendicular to the Sun-object line (any inclination; radial motion adds little at these distances)."""
    t = Time(mjd, format="mjd", scale="utc")
    pe, ve = get_body_barycentric_posvel("earth", t)
    ps, _ = get_body_barycentric_posvel("sun", t)
    E = (pe - ps).xyz.to_value(u.AU)                     # heliocentric Earth position
    VE = ve.xyz.to_value(u.AU / u.day)
    los = SkyCoord(ra * u.deg, dec * u.deg).icrs.cartesian.xyz.value   # unit vector, ICRS ~ barycentric frame
    # local sky basis: east (RA increasing), north
    east = np.array([-np.sin(np.radians(ra)), np.cos(np.radians(ra)), 0.0])
    north = np.cross(los, east)
    out = []
    for r in DISTANCES:
        # distance delta along the line of sight such that |E + delta*los| = r
        b = 2 * E @ los
        c = E @ E - r * r
        delta = (-b + np.sqrt(b * b - 4 * c)) / 2
        P = E + delta * los
        rhat = P / np.linalg.norm(P)
        a1 = np.cross(rhat, [0, 0, 1.0])
        a1 /= np.linalg.norm(a1)
        a2 = np.cross(rhat, a1)
        vc = np.sqrt(GM_SUN / r)
        for f in speed:
            for ang in np.linspace(0, 2 * np.pi, n_dir, endpoint=False):
                v = f * vc * (np.cos(ang) * a1 + np.sin(ang) * a2)
                rel = v - VE
                rel_t = rel - (rel @ los) * los         # transverse part
                rate = rel_t / delta * 206264.806 / 24.0  # rad/day -> arcsec/h
                out.append((r, rate @ east, rate @ north))
    return np.array(out)


def check(motion, allowed, tol_deg=10.0, rate_tol=0.25):
    """motion (vra, vdec) passes if some allowed motion has nearly the same direction and speed."""
    v = np.hypot(*motion)
    av = np.hypot(allowed[:, 1], allowed[:, 2])
    dang = np.degrees(np.abs(np.angle(np.exp(1j * (np.arctan2(motion[1], motion[0])
                                                    - np.arctan2(allowed[:, 2], allowed[:, 1]))))))
    ok = (dang < tol_deg) & (np.abs(av - v) < rate_tol * av + 0.2)
    best = float(np.min(dang + 100 * ~(np.abs(av - v) < rate_tol * av + 0.2)))
    return bool(ok.any()), best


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
