"""For a few known distant objects, find the ZTF field/CCD/quadrant with the most
public difference images in a window around opposition. Picks a pilot target."""
import io
import sys

import numpy as np
import requests
from astropy.table import Table
from astropy.time import Time
from astroquery.jplhorizons import Horizons

IBE = "https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci"

# (name, horizons id, window start, days)
TARGETS = [
    ("Makemake", "136472", "2022-03-20", 16),
    ("Haumea", "136108", "2022-04-10", 16),
    ("Eris", "136199", "2022-10-08", 16),
    ("Sedna", "90377", "2022-11-08", 16),
    ("Makemake", "136472", "2021-03-20", 16),
    ("Eris", "136199", "2021-10-08", 16),
]


def ephem(hid, start, days):
    t0 = Time(start)
    eph = Horizons(id=hid, location="I41", epochs={"start": t0.iso[:10], "stop": (t0 + days).iso[:10], "step": "1d"}).ephemerides()
    return eph


def query(ra, dec, jd0, jd1):
    r = requests.get(IBE, params={"POS": f"{ra},{dec}", "ct": "csv",
                                  "WHERE": f"obsjd>{jd0} AND obsjd<{jd1}"}, timeout=120)
    r.raise_for_status()
    return Table.read(r.text, format="ascii.csv") if r.text.count("\n") > 1 else None


for name, hid, start, days in TARGETS:
    eph = ephem(hid, start, days)
    mid = len(eph) // 2
    ra, dec = float(eph["RA"][mid]), float(eph["DEC"][mid])
    rate = np.hypot(np.diff(eph["RA"]) * np.cos(np.radians(dec)), np.diff(eph["DEC"])).mean() * 3600
    track = np.hypot((eph["RA"][-1] - eph["RA"][0]) * np.cos(np.radians(dec)), eph["DEC"][-1] - eph["DEC"][0]) * 3600
    jd0, jd1 = Time(start).jd, Time(start).jd + days
    t = query(ra, dec, jd0, jd1)
    print(f"\n{name} {start} +{days}d  RA={ra:.3f} Dec={dec:.3f}  V={float(eph['V'][mid]):.1f}  "
          f"rate={rate:.0f}\"/day  track={track:.0f}\"")
    if t is None:
        print("  no ZTF images")
        continue
    t = t[t["infobits"] == 0] if "infobits" in t.colnames else t
    keys = [f"{f}/c{c:02d}/q{q}/{fl}" for f, c, q, fl in zip(t["field"], t["ccdid"], t["qid"], t["filtercode"])]
    u, n = np.unique(keys, return_counts=True)
    order = np.argsort(-n)[:3]
    for i in order:
        sel = np.array(keys) == u[i]
        nights = len(np.unique(np.floor(t["obsjd"][sel] - 0.5)))
        print(f"  {u[i]:>18}: {n[i]:3d} images on {nights:2d} nights, median maglim {np.median(t['maglimit'][sel]):.2f}")
    sys.stdout.flush()
