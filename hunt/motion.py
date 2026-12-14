"""Which apparent motions are physically possible for a distant (20-200 AU) solar-system object?

At TNO distances the apparent motion is dominated by Earth's own orbital motion (parallax): its direction and size
follow from the field's position and the date, plus a small own motion (circular-orbit speed, any inclination).
Artefacts that drift slowly during a night move in unrelated directions. Validated 2026-12-14
(scripts/tno_direction_check.py): known TNOs 21/21 possible; scrambled-run false positives 1/7 possible.
Local computation only (astropy's built-in ephemeris).
"""
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord, get_body_barycentric_posvel
from astropy.time import Time

DISTANCES = [20, 25, 30, 35, 40, 45, 50, 60, 80, 100, 150, 200]
GM_SUN = 2.959122082855911e-4        # AU^3/day^2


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
