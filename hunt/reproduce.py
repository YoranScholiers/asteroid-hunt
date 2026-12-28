"""Repeat one of our searches from the public images and compare it with our result (docs/reproduce.md).

    python -m hunt.reproduce [--tests] [--ask-jpl]        (normally started by scripts/reproduce.sh)

The example (examples/<name>/) holds only known asteroids:
  exposures.json   the exact images: NOIRLab file ids of every exposure and its mask
  expected.json    the search settings, a fingerprint of every image, and what we found with them:
                   each asteroid's track, its measured positions, and JPL's position for the same moments

Steps: download the images (cached), check their fingerprints, search them without telling the search where the
asteroids are, measure positions, compare with our numbers and with JPL. --tests also repeats the two control tests:
image times shuffled (everything found is false) and planted fake asteroids (how many are found again).
--ask-jpl asks JPL Horizons for the positions now, instead of using the ones stored with the example.
Exit code 0 = everything within the allowed differences, 1 = not.

    python -m hunt.reproduce --write-expected              (makes expected.json; only when the example changes)
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "known-asteroids-2015-02-10"
RUNS = Path("/data/runs")
OUT = Path("/data/reproduce")

# Allowed differences from our result
TRACK_ARCSEC = 1.0          # same track: place at mid-time within 1" ...
# rate: ... and speed within this ("/h); score: likelihood, as a fraction; mag: brightness; arcsec: each measured position.
# On the processor KBMOD's first, rough search has no outlier filter, so the refinement can start from another track and
# end at a neighbouring one. Seen for one of the five example asteroids (2022 LS18, partly behind masked stars: speed
# 2.6"/h, score 11%, 0.12 mag and up to 0.2" different); the other four were identical. Hence the wider limits there.
LIMITS = {"cuda": dict(rate=1.0, score=0.03, mag=0.05, arcsec=0.05), "cpu": dict(rate=3.0, score=0.15, mag=0.15, arcsec=0.3)}
TIME_S = 0.05               # ... at the same moment
FAKES_FRAC = 0.03           # share of planted fakes found again: within 3 percentage points
FALSE_ALARMS = 1            # false alarms with shuffled times: at most 1 more or fewer
# header values that go into the calculation, besides the pixels
CARDS = ("CCDNUM", "MAGZERO", "EXPTIME", "MJD-OBS", "SATURATE", "FWHM", "CRVAL1", "CRVAL2", "CRPIX1", "CRPIX2",
         "CD1_1", "CD1_2", "CD2_1", "CD2_2")


def fingerprint(path):
    """Short checksum of what the search uses from a one-CCD file: the pixels and the header values in CARDS. (The file
    itself may differ from download to download, for example in a date the archive adds.)"""
    from astropy.io import fits
    with fits.open(path) as f:
        ext = next(x for x in f[1:] if x.data is not None)
        data = np.ascontiguousarray(ext.data)
        h = hashlib.sha256(str(data.shape).encode())
        h.update(data.astype(data.dtype.newbyteorder("<")).tobytes())
        for c in CARDS:
            h.update(f"{c}={ext.header.get(c, f[0].header.get(c))}".encode())
    return h.hexdigest()[:16]


def fingerprints(ex, paths):
    return {e["name"]: [fingerprint(i), fingerprint(m)] for e, p in zip(ex, paths) if p for i, m in [p]}


# ------------------------------------------------------------------ the search and the measurements
def search(cfg, name, *extra):
    """One search with the pinned settings and image list; returns its run folder."""
    from . import cli
    s = cfg["search"]
    cli.main(["decam-run", "--night", s["night"], "--ra", str(s["ra"]), "--dec", str(s["dec"]), "--ccd", str(s["ccd"]),
              "--exposures", str(EXAMPLE / "exposures.json"), "--name", name, "--no-mpc-check", "--offline",
              *s["options"], *extra])
    d = next(p for p in (RUNS / name, *RUNS.glob(name + "_inj*")) if p.exists())     # tests get a suffix of their own
    if not json.loads((d / "run.json").read_text()).get("finished"):
        raise SystemExit(f"the search did not finish: see {d}/log.txt")
    return d


def tracks(run):
    """Every separate track that passed the cuts, known or not (duplicates of a stronger track left out).
    UNCHECKED = passed, but the services that name known asteroids did not answer."""
    from astropy.table import Table
    t = Table.read(run / "candidates.ecsv")
    keep = [r for r in t if r["status"] in ("PASS", "KNOWN", "UNCHECKED") and not int(r["alias_of"] or 0)]
    return [dict(id=int(r["id"]), name=str(r["known"] or ""),
                 **{k: float(r[k]) for k in ("lh", "mag", "ra_mid", "dec_mid", "mjd_mid", "ra_rate", "dec_rate")})
            for r in keep]


def measure(cfg, ex, paths, run, ids):
    """{id: measured positions}, the same way as for a report to the MPC (hunt/ades.py): the images stacked along the
    track in three parts of the night, each part fitted with the shape of a star."""
    from astropy.table import Table
    from . import ades, cli, decam
    from .gpulock import gpu_lock
    opts = argparse.Namespace(**json.loads((run / "run.json").read_text())["settings"])
    with gpu_lock("reproduce: measure positions"):
        st = decam.load_sequence(ex, paths, cfg["search"]["ccd"], max_epochs=opts.max_epochs_decam,
                                 **cli._loader_opts(opts))
    out = {}
    for i in ids:
        tr = Table.read(run / "cands" / f"{i:04d}_astrometry.csv")
        ms = ades.measure_nights(st, np.column_stack([tr["x"], tr["y"]]), min_snr=5.0, groups=ades.segments(st.times, 3))
        out[i] = [dict(mjd=m["mjd"], ra=m["ra"], dec=m["dec"], snr=m["snr"], images=m["n_img"]) for m in ms]
    return out


def jpl(name, mjds, station="W84"):
    """JPL Horizons positions of a known asteroid seen from the telescope at these moments (one small query)."""
    from astroquery.jplhorizons import Horizons
    time.sleep(1.0)
    e = Horizons(id=name, id_type="smallbody", location=station, epochs=[m + 2400000.5 for m in mjds]).ephemerides()
    return [dict(ra=float(r["RA"]), dec=float(r["DEC"])) for r in e]


# ------------------------------------------------------------------ comparing
def offset(ra, dec, ra0, dec0):
    """(east, north) in arcsec of (ra, dec) as seen from (ra0, dec0)."""
    return ((ra - ra0 + 180) % 360 - 180) * np.cos(np.radians(dec0)) * 3600, (dec - dec0) * 3600


def find(want, have, device="cuda"):
    """The track in `have` that is the expected one (place at the same moment + speed), or None."""
    best = None
    for t in have:
        dt = (want["mjd_mid"] - t["mjd_mid"]) * 24
        x, y = offset(t["ra_mid"], t["dec_mid"], want["ra_mid"], want["dec_mid"])
        d = float(np.hypot(x + t["ra_rate"] * dt, y + t["dec_rate"] * dt))
        v = float(np.hypot(t["ra_rate"] - want["ra_rate"], t["dec_rate"] - want["dec_rate"]))
        if d <= TRACK_ARCSEC and v <= LIMITS[device]["rate"] and (best is None or d < best[0]):
            best = (d, t)
    return best[1] if best else None


def compare(cfg, got, device="cuda"):
    """cfg = expected.json, got = the same facts from this repeat -> list of (ok, line)."""
    out, lim = [], LIMITS[device]
    n = len(cfg["images"])
    same = sum(got["images"].get(k) == v for k, v in cfg["images"].items())
    out.append((same == n, f"images: {same} of {n} identical to ours (pixels, masks and calibration values)"))
    matched = set()
    for w in cfg["objects"]:
        t = find(w, got["tracks"], device)
        if t is None:
            out.append((False, f"{w['name']}: NOT found"))
            continue
        matched.add(t["id"])
        ds, dm = t["lh"] / w["lh"] - 1, t["mag"] - w["mag"]
        out.append((abs(ds) <= lim["score"] and abs(dm) <= lim["mag"],
                    f"{w['name']}: found, score {t['lh']:.1f} (ours {w['lh']:.1f}), brightness {t['mag']:.2f} (ours {w['mag']:.2f})"))
        pos = got["positions"].get(t["id"], [])
        pairs = [(a, b) for a in w["positions"] for b in pos if abs(a["mjd"] - b["mjd"]) * 86400 <= TIME_S]
        far = max((float(np.hypot(*offset(b["ra"], b["dec"], a["ra"], a["dec"]))) for a, b in pairs), default=float("inf"))
        out.append((len(pairs) == len(w["positions"]) == len(pos) and far <= lim["arcsec"],
                    f"    {len(pairs)} of {len(w['positions'])} positions measured again, at most {far:.3f}\" from ours"))
    extra = [t for t in got["tracks"] if t["id"] not in matched]
    out.append((not extra, f"other tracks that passed all cuts: {len(extra)} (ours 0)"))
    for key, what in (("scrambled", "image times shuffled"), ("fakes", "planted fakes")):
        if key not in got:
            continue
        a, b = got[key], cfg[key]
        if key == "scrambled":
            out.append((abs(a - b) <= FALSE_ALARMS, f"{what}: {a} false alarms (ours {b})"))
        else:
            out.append((a["n"] == b["n"] and abs(a["found"] - b["found"]) <= FAKES_FRAC,
                        f"{what}: {a['found']:.0%} of {a['n']} found again (ours {b['found']:.0%})"))
    return out


def jpl_table(objects):
    """Lines 'measured minus JPL' per position, and the typical (median) distance."""
    lines, all_d = [], []
    for o in objects:
        for p in o["positions"]:
            x, y = offset(p["ra"], p["dec"], p["jpl"]["ra"], p["jpl"]["dec"])
            all_d.append(float(np.hypot(x, y)))
            lines.append(f"    {o['name']:12s} {p['mjd']:.5f}  signal/noise {p['snr']:5.1f}  {x:+.2f}\" east  {y:+.2f}\" north")
    return lines, float(np.median(all_d)) if all_d else float("nan")


# ------------------------------------------------------------------ run it
def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m hunt.reproduce", description="Repeat our example search and compare it with our result")
    p.add_argument("--tests", action="store_true", help="also repeat the shuffled-times and planted-fakes tests")
    p.add_argument("--ask-jpl", action="store_true", help="ask JPL Horizons for the asteroid positions now")
    p.add_argument("--write-expected", action="store_true", help=argparse.SUPPRESS)
    a = p.parse_args(argv)
    from . import decam
    from .gpulock import DEVICE
    cfg = json.loads((EXAMPLE / "expected.json").read_text())
    ex = json.loads((EXAMPLE / "exposures.json").read_text())
    tag = "reproduce_" + time.strftime("%Y%m%d-%H%M%S", time.gmtime())

    print(f"== 1. Images: {len(ex)} exposures of CCD {cfg['search']['ccd']}, night of {cfg['search']['night']}", flush=True)
    paths = decam.fetch(ex, cfg["search"]["ccd"])
    if None in paths:
        raise SystemExit("not every image could be downloaded: run this again later")
    got = dict(images=fingerprints(ex, paths))

    print("\n== 2. Search", flush=True)
    run = search(cfg, tag)
    got["tracks"] = tracks(run)
    if a.tests or a.write_expected:
        print("\n== Test: image times shuffled", flush=True)
        r = search(cfg, tag + "_scrambled", "--scramble")
        got["scrambled"] = len(tracks(r))
        print("\n== Test: planted fakes", flush=True)
        r = search(cfg, tag + "_fakes", *cfg["fakes_options"])
        inj = json.loads((r / "run.json").read_text())["injection"]
        got["fakes"] = dict(n=inj["n"], found=round(inj["found"], 3))

    print("\n== 3. Measure positions", flush=True)
    if a.write_expected:
        cfg["objects"] = [t for t in got["tracks"] if t["name"]]
    ids = [t["id"] for t in (find(w, got["tracks"], DEVICE) for w in cfg["objects"]) if t]
    got["positions"] = measure(cfg, ex, paths, run, ids)

    if a.write_expected:
        if len(cfg["objects"]) != len(got["tracks"]):
            raise SystemExit("this search has tracks that are not known asteroids: not usable as a public example")
        for o in cfg["objects"]:
            o["positions"] = got["positions"][o.pop("id")]
            for q, j in zip(o["positions"], jpl(o["name"], [q["mjd"] for q in o["positions"]])):
                q["jpl"] = j
        cfg.update({k: got[k] for k in ("images", "scrambled", "fakes")})
        out = OUT / "expected.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(cfg, indent=1) + "\n")
        print(f"wrote {out}")
        return 0

    mine = []
    for w in cfg["objects"]:
        t = find(w, got["tracks"], DEVICE)
        pos = got["positions"].get(t["id"], []) if t else []
        ref = jpl(w["name"], [q["mjd"] for q in pos]) if a.ask_jpl and pos else [q["jpl"] for q in w["positions"]]
        if len(ref) == len(pos):
            mine.append(dict(name=w["name"], positions=[dict(q, jpl=j) for q, j in zip(pos, ref)]))
    res = compare(cfg, got, DEVICE)
    ok = all(r[0] for r in res)
    lines, med = jpl_table(mine)
    _, ours = jpl_table(cfg["objects"])
    L = ["", "== Result", *(("ok    " if r[0] else "DIFF  ") + r[1] for r in res), "",
         f"Measured here, compared with JPL's positions ({'asked just now' if a.ask_jpl else 'stored with the example'}):",
         *lines, f"    typical distance from JPL (median): {med:.2f}\" (ours {ours:.2f}\")", "",
         ("SAME RESULT: everything is within the allowed differences." if ok else
          "DIFFERENT: see the lines marked DIFF. Please tell us: https://github.com/YoranScholiers/asteroid-hunt/issues"),
         f"Computed on: {'processor' if DEVICE == 'cpu' else 'graphics card'}. Pictures and tables: {run}"]
    print("\n".join(L), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.txt").write_text("\n".join(L).lstrip() + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
