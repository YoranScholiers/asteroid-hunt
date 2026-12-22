"""Sanity flags for a finished run: plain-language warnings about results that look suspicious.

Computed from the run's own files (run.json, candidates.ecsv), so they can be (re)computed for any run at any
time: automatically at the end of a search and after the JPL/MPC check, or by hand with `python -m hunt flags`.
Flags never change candidates; they say where to look before trusting a run. Thresholds are heuristics from
the validated runs (DEEP 2022-08-23 CCD 28: 2 TNO-speed and 18 asteroid-speed candidates per CCD at depth ~26).

Result: run.json["flags"] = [{"level": "warn" | "info", "code": ..., "msg": ...}, ...]  ([] = nothing odd).
"""
import json
from pathlib import Path

import numpy as np
from astropy.table import Table

RUNS = Path("/data/runs")
UNIT_AREA = {"decam": 0.045, "cfht": 0.026, "ztf": 0.75}          # deg^2: one DECam CCD, one ZTF quadrant
# Scrambled-time tests at TNO speeds on ordinary (non-DEEP) DECam nights, 2019-08-31/09-01 (CCD 28):
# 6 false positives, all with lh <= 13.75. Below WEAK_LH, a slow-search candidate is as likely noise as real.
WEAK_LH = 14.0
# unknown passing candidates per search unit above which a run is flagged (slow = TNO speeds)
MANY = {("decam", "slow"): 5, ("decam", "fast"): 40, ("cfht", "slow"): 5, ("cfht", "fast"): 40, ("ztf", "slow"): 3, ("ztf", "fast"): 15}
SLOW_MAX_ARCSEC_H = 10.0


# columns every reader may expect; a search that found nothing can write a table with no columns at all
CANDIDATE_COLUMNS = {"id": int, "status": "U12", "known": "U40", "mjd_mid": float, "ra_mid": float, "dec_mid": float,
                     "ra_rate": float, "dec_rate": float, "lh": float, "mag": float}


def read_candidates(path):
    """candidates.ecsv as a Table. A search that found nothing may have saved an empty table without columns
    (2015-02 RA 150 field, 2026-12-20): it reads as an empty list WITH the usual columns, so the run counts as
    searched with 0 candidates instead of breaking every reader. The file itself is not changed."""
    t = Table.read(path)
    if not len(t):
        for name, dtype in CANDIDATE_COLUMNS.items():
            if name not in t.colnames:
                t[name] = np.zeros(0, dtype=dtype)
    return t

def _speed_range(info):
    """Searched speed range in arcsec/h and its class ('slow' = TNO speeds)."""
    s = info.get("settings", {})
    if info.get("survey") in ("decam", "cfht"):
        lo, hi = s.get("vmin_arcsec_h"), s.get("vmax_arcsec_h")
    else:
        pix = 1.012
        lo = s.get("vmin_mba", 0) * pix / 24 if info.get("mode") != "tno" else None
        hi = s.get("vmax_mba", 0) * pix / 24 if info.get("mode") != "tno" else None
    if info.get("mode") == "tno" or (hi is not None and hi <= SLOW_MAX_ARCSEC_H):
        return lo, hi, "slow"
    return lo, hi, "fast"


def _circ_diff(a, b):
    return np.abs((a - b + 180) % 360 - 180)


def compute(run):
    run = Path(run if str(run).startswith("/") else RUNS / run)
    info = json.loads((run / "run.json").read_text())
    s = info.get("settings", {})
    calib = bool(s.get("inject") or s.get("scramble"))
    survey = info.get("survey", "ztf")
    flags = []

    def add(level, code, msg):
        flags.append(dict(level=level, code=code, msg=msg))

    try:
        ex = json.loads((run / "exposures.json").read_text())
        dates = [e.get("date") for e in ex]
        if len(dates) != len(set(dates)):
            add("warn", "doubled_exposures",
                f"{len(dates) - len(set(dates))} exposures were searched twice (two reductions of the same exposure, "
                "before the 2026-12-15 fix): noise can look like real sightings. Redo this search.")
    except (OSError, ValueError):
        pass
    if info.get("status") == "incomplete":
        add("warn", "incomplete", "The run did not finish (crashed or was stopped): results are missing or partial.")
        return flags, info

    # ---- data quality
    pc = info.get("photcal")
    if pc and abs(pc.get("dm", 0)) > 0.3:
        add("warn", "zero_point_off",
            f"The pipeline's zero point for these images is off by {pc['dm']:+.2f} mag compared with PS1 catalogue "
            f"stars ({pc.get('n_images')} images, spread {pc.get('spread')}): candidate magnitudes in this run read "
            f"{abs(pc['dm']):.2f} mag too {'bright' if pc['dm'] > 0 else 'faint'}. ADES drafts are corrected; the "
            f"detection limit and depth estimates of this run are off by the same amount.")
    caps = info.get("search_caps") or []
    if caps:
        c = caps[0]
        add("warn", "search_limit",
            f"The search hit its result limit ({c['raw']:,} rough hits, {c['refined']:,} refined): the weakest tracks were "
            f"not checked, so faint objects can be missing. Usually a sign of a messy field (bright planet, clouds, "
            f"bad background).")
    b = (info.get("bkg_block_scatter") or {}).get("after")
    if b is not None and b > 3.0:
        add("warn", "background",
            f"The difference images are not clean (leftover structure {b:.1f}x the noise on 64-px scales, 1 = clean): "
            f"expect artefacts among the candidates.")
    n_l, n_u = info.get("exposures_listed"), info.get("exposures_used")
    if n_l and n_u is not None and n_u < 0.8 * n_l:
        add("warn", "exposures_dropped",
            f"Only {n_u} of {n_l} exposures could be used (missing calibration, too much cloud, or failed downloads): "
            f"the search is shallower than planned.")
    if info.get("exposures_rescued"):
        add("info", "exposures_rescued",
            f"{info['exposures_rescued']} exposures had no archive calibration and were aligned/scaled on the stars instead.")
    ep = info.get("epochs")
    if ep is not None and ep < 15:
        add("warn", "few_epochs", f"Only {ep} epochs: tracks have few points, so noise passes as a track more easily.")
    if info.get("known_check_ok") is False:
        add("warn", "known_check_failed", "The known-object lookup (SkyBoT) failed: known objects are not marked.")
    missed = info.get("known_missed") or []
    if missed and not s.get("scramble"):        # scrambling destroys real motion: known objects can't be found
        add("warn", "known_missed",
            f"Expected known object(s) not found: {', '.join(missed)}. Either a detection problem or a poor catalogue "
            f"orbit (common for recently discovered objects in old data).")

    # ---- candidates
    cf = run / "candidates.ecsv"
    if cf.exists() and not calib:
        c = read_candidates(cf)
        status = np.asarray(c["status"]).astype(str)
        unk = c[np.isin(status, ["PASS", "UNCHECKED"])]
        n = len(unk)
        lo, hi, speed = _speed_range(info)
        many = MANY.get((survey, speed))
        if many is not None and n > many:
            area = UNIT_AREA.get(survey, 1.0)
            add("warn", "many_candidates",
                f"{n} unknown candidates pass the cuts: more than expected for one {'CCD' if survey == 'decam' else 'quadrant'} "
                f"({area:.3g} deg^2) at {'TNO' if speed == 'slow' else 'asteroid'} speeds (typically <= {many}). "
                f"Many are probably artefacts; trust only those confirmed on another night.")
        if n and {"ra_rate", "dec_rate"} <= set(c.colnames):
            known = c[status == "KNOWN"]
            if speed == "fast" and len(known) >= 3:
                kang = np.degrees(np.arctan2(np.asarray(known["dec_rate"], float), np.asarray(known["ra_rate"], float)))
                ref = float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(kang))))))
                spread = float(np.median(_circ_diff(kang, ref)))
                ang = np.degrees(np.arctan2(np.asarray(unk["dec_rate"], float), np.asarray(unk["ra_rate"], float)))
                odd = int(np.sum(_circ_diff(ang, ref) > max(60.0, 3 * spread)))
                if odd >= 5 and odd > 0.25 * n:
                    add("warn", "odd_directions",
                        f"{odd} of {n} unknown candidates move in directions unlike the {len(known)} known asteroid "
                        f"track(s) here (which move at {ref:.0f} deg): main-belt asteroids in one field move alike, so "
                        f"these are likely artefacts (near-Earth objects are the exception).")
        if n and speed == "slow" and survey in ("decam", "cfht") and "lh" in c.colnames:
            weak = int(np.sum(np.asarray(unk["lh"], float) < WEAK_LH))
            if weak:
                add("info", "weak_candidates",
                    f"{weak} of {n} unknown candidates score below {WEAK_LH:g} (lh). Scrambled-time tests at TNO speeds "
                    f"on ordinary nights gave false positives up to 13.8, so these are as likely noise as real; "
                    f"only a second night can tell.")
        if n and speed == "slow" and survey in ("decam", "cfht") and \
                {"mjd_mid", "ra_mid", "dec_mid", "ra_rate", "dec_rate"} <= set(c.colnames):
            from . import motion
            allowed = motion.allowed_motions(float(np.nanmedian(c["ra_mid"])), float(np.nanmedian(c["dec_mid"])),
                                             float(np.nanmedian(c["mjd_mid"])))
            bad = [int(r["id"]) for r in unk if np.isfinite(r["ra_rate"])
                   and not motion.check((float(r["ra_rate"]), float(r["dec_rate"])), allowed)[0]]
            if bad:
                add("warn", "impossible_motion",
                    f"{len(bad)} of {n} unknown candidates (#{', #'.join(map(str, bad[:30]))}"
                    f"{', ...' if len(bad) > 30 else ''}) move in a direction or at a speed no object at 20-200 AU can "
                    f"have in this field on this date: almost certainly artefacts. (Validated: all 21 known distant "
                    f"objects pass this test; 6 of 7 false alarms from scrambled runs fail it.)")
        if n >= 5 and lo is not None and hi is not None and hi > lo and "rate_arcsec_h" in c.colnames:
            r = np.asarray(unk["rate_arcsec_h"], float)
            top = np.mean(r > lo + 0.75 * (hi - lo))
            if top > 0.6:
                add("info", "rate_edge",
                    f"{top:.0%} of the candidates move near the fastest searched speed ({hi:g}\"/h): possibly faster "
                    f"objects caught at the edge of this search, or artefacts.")
        if n:
            mc = info.get("mpc_check")
            if mc is None and (run / "mpc_check.ecsv").exists():
                mc = dict(jpl_ok=True, cnd_ok=True)     # checked by a version that did not record the outcome
            if mc is None:
                add("info", "not_identity_checked", "Candidates are not yet checked against JPL/MPC (run mpc-check).")
            elif not (mc.get("jpl_ok") and mc.get("cnd_ok")):
                which = " and ".join(x for x, ok in (("JPL", mc.get("jpl_ok")), ("MPC", mc.get("cnd_ok"))) if not ok)
                add("info", "identity_check_incomplete",
                    f"The {which} check failed (service busy or down): run mpc-check again later.")
    # checks a person (or Claude) has looked into: kept, but as information with the explanation
    for f in flags:
        note = (info.get("flags_reviewed") or {}).get(f["code"])
        if note:
            f.update(level="info", reviewed=note)
    return flags, info


def review(run, code, note, log=print):
    """Mark a flag of a run as looked into (stored in run.json 'flags_reviewed'; survives recomputation)."""
    from pathlib import Path
    run = Path(run)
    rj = run / "run.json"
    info = json.loads(rj.read_text())
    info.setdefault("flags_reviewed", {})[code] = note
    rj.write_text(json.dumps(info, indent=1, default=str))
    return update(run, log)


def update(run, log=print):
    """Compute the flags and store them in run.json; logs each flag. Returns the list."""
    run = Path(run if str(run).startswith("/") else RUNS / run)
    flags, info = compute(run)
    info["flags"] = flags
    (run / "run.json").write_text(json.dumps(info, indent=1, default=str))
    if flags:
        for f in flags:
            log(f"FLAG [{f['level']}] {f['code']}: {f['msg']}")
    else:
        log("sanity flags: nothing unusual")
    return flags
