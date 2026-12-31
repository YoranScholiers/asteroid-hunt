"""Counts the new nights for the junk checker's exam, once a day, and tells the user when there are enough (user,
2026-12-27: counting and waiting is a script's work). It scores nothing and starts nothing: the user decides.

The rules were fixed on 2026-12-22, before any new night was looked at (leadcheck/exam/frozen/RULES.txt): finished
DECam searches on nights more than 4 days away from every night the checkers learned from, with at least 150 known
asteroids on at least 6 nights, plus searches with planted fakes and with shuffled times on such nights. A known asteroid counts once per search, when its track is strong enough to be a lead
if it were unknown and it has a picture. This repeats what the exam itself counts (leadcheck.rows_of_run); the exam
counts again before it scores. No exam folder, or an exam that is done: nothing to count.
"""
import json
import time
from datetime import date, datetime
from pathlib import Path

DATA = Path("/data")
MIN_NIGHTS, MIN_KNOWN, MIN_GAP_DAYS = 6, 150, 4
COUNT_HOUR = 8                      # local time, just before the daily summary


def _day(s):
    try:
        return date.fromisoformat(str(s)[:10]).toordinal()
    except ValueError:
        return None


def _is_known(x):
    return str(x).strip() not in ("", "--", "None", "0", "0.0", "nan")


def _strong(r, lh_min):
    """Would this track be a lead if it were unknown? The cuts of vet.classify that can be redone from the table."""
    if "passed" in r.colnames:              # searches since 2026-12-31 say it themselves
        return bool(r["passed"])
    from .vet import SPLIT_FRAC, SPLIT_NSIG
    half = all(float(r[f"lh_half{k}"]) >= min(float(r[f"exp_half{k}"]) - SPLIT_NSIG, SPLIT_FRAC * float(r[f"exp_half{k}"]))
               for k in (1, 2))
    return (float(r["lh"]) >= lh_min and float(r["psf_corr"]) >= 0.5 and float(r["frac_pos"]) >= 0.6
            and 0.3 < float(r["mean_med"]) < 3.0 and half)


def count_run(d, info):
    """(kind, number of rows) of one search: 'known', 'fakes' or 'shuffled'."""
    from .sanity import read_candidates
    st = info.get("settings") or {}
    if st.get("inject"):
        if st.get("scramble") or not (d / "injection.ecsv").exists():
            return "fakes", 0
        from astropy.table import Table
        t = Table.read(d / "injection.ecsv")
        return "fakes", sum(bool(r["found"]) and bool(r["passed"]) for r in t)
    t = read_candidates(d / "candidates.ecsv")
    if not len(t) or "psf_corr" not in t.colnames:
        return "known", 0
    picture = lambda r: (d / "cands" / f"{int(r['id']):04d}.png").exists()
    if st.get("scramble"):
        return "shuffled", sum(str(r["status"]) in ("PASS", "UNCHECKED") and picture(r) for r in t)
    if (d / "ARCHIVED").exists():
        return "known", 0
    best = {}
    for r in t:
        if _is_known(r["known"]) and (str(r["known"]) not in best or float(r["lh"]) > float(best[str(r["known"])]["lh"])):
            best[str(r["known"])] = r
    lh_min = float(st.get("lh_min") or 10)
    return "known", sum(_strong(r, lh_min) and picture(r) for r in best.values())


def count(data=None):
    """{nights, known, fakes, shuffled, enough, per_night, ...}, or None when there is no exam to count for."""
    data = data or DATA
    exam = data / "leadcheck" / "exam"
    cuts = exam / "frozen" / "cuts.json"
    if not cuts.exists() or (exam / "result.json").exists():
        return None
    used = [_day(n) for n in json.loads(cuts.read_text())["nights"]]
    n = dict(known=0, fakes=0, shuffled=0)
    per_night = {}
    for d in sorted((data / "runs").glob("decam_*")):
        o = _day(d.name[len("decam_"):])               # from the name first: only new nights are opened
        if o is None or min(abs(o - u) for u in used) <= MIN_GAP_DAYS or "_ab-" in d.name:
            continue
        try:
            info = json.loads((d / "run.json").read_text())
            if info.get("status") == "incomplete" or not (d / "candidates.ecsv").exists():
                continue
            kind, k = count_run(d, info)
        except (OSError, ValueError, KeyError):        # still being written, or broken: the exam would stumble too
            continue
        n[kind] += k
        if kind == "known" and k:
            per_night[d.name[6:16]] = per_night.get(d.name[6:16], 0) + k
    return dict(n, nights=len(per_night), per_night=per_night, need_nights=MIN_NIGHTS, need_known=MIN_KNOWN,
                enough=len(per_night) >= MIN_NIGHTS and n["known"] >= MIN_KNOWN and n["fakes"] > 0 and n["shuffled"] > 0)


def check(cfg, state, log=print, now=None):
    """From the notify tick: count once a day, and send one message, once, when there are enough."""
    from zoneinfo import ZoneInfo
    from . import autopilot as A
    now = time.time() if now is None else now
    lt = datetime.fromtimestamp(now, ZoneInfo(cfg.get("timezone") or "UTC"))
    today = lt.strftime("%Y-%m-%d")
    if state.get("exam_counted") == today or (lt.hour < COUNT_HOUR and "exam_counted" in state):
        return
    state["exam_counted"] = today
    c = count()
    if c is None:
        state.pop("exam", None)
        return
    state["exam"] = dict(c, at=now)
    log(f"new nights for the junk checker's exam: {c['nights']} of {MIN_NIGHTS}, known asteroids {c['known']} of {MIN_KNOWN}, "
        f"planted fakes {c['fakes']}, false leads from shuffled times {c['shuffled']}")
    if c["enough"] and not state.get("exam_told"):
        state["exam_told"] = A.notify(
            cfg, "asteroid-hunt: enough new nights for the junk checker's exam",
            f"There are {c['nights']} new nights with {c['known']} known asteroids. Nothing starts by itself: you decide "
            "whether the exam runs. The numbers are on the dashboard, Automation page.", log, A.NORMAL)
