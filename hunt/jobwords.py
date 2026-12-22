"""Plain-language descriptions of dashboard jobs (user, 2026-12-15: "the jobs need better names; the flags and
numbers mean things but not to me").

describe(job, log_head) -> {"title": one line, "detail": a few words on where/what, "notes": [plain sentences
explaining each option used]}. The raw command stays available on the job page. Dashboard only (it names runs
and nights): never use this on the public status page, which has its own allow-list (hunt/status.py).
"""
import re
from datetime import date

from .status import WHAT

# options of decam-run / cfht-run / decam-night and what they mean
OPTION_WORDS = {
    "--offline": "uses images already saved on this PC (no downloads)",
    "--no-mpc-check": "skips the comparison with known asteroids (not needed for a test)",
    "--prototype": "test version: kept apart and never mixed into the real results",
    "--scramble": "the exposure times are shuffled, so a real object cannot line up: everything it finds is a false alarm",
    "--views": "also makes pictures of what the search saw",
    "--redo": "searches again even if this was done before",
    "--drop-noisy": "leaves out the noisiest exposures of the night ({} of them)",
    "--cloud-check": "leaves out exposures taken through cloud (light or stars lost, bright or patchy sky)",
    "--mask-grow": "hides a wider ring around bright stars ({} pixels)",
    "--bkg-mesh": "fits the sky background in smaller patches ({} pixels)",
    "--n-refine": "lets the search keep more possible tracks ({})",
    "--coarse-bin": "first looks at a blurred, smaller copy of the images for speed (blocks of {}x{} pixels)",
    "--max-exposures": "uses at most {} exposures",
    "--seed": "fixed random seed {} (so a test can be repeated exactly)",
    "--even-if-identified": "makes the draft even though the object was identified after it was linked",
    "--ids": "only for the chosen candidates",
    "--dry-run": "only counts what it would ask, sends nothing",
    "--expect-generations": "makes no draft if one of the nights was searched again after the object was linked",
}
CLEANING = {"base": "today's standard cleaning (the reference)", "limit": "more possible tracks kept",
            "bkg32": "sky background in smaller patches", "mask": "wider masks around stars",
            "drop": "noisiest 20% of the exposures left out"}


def _day(s):
    try:
        d = date.fromisoformat(str(s)[:10])
        return f"{d.day} {d.strftime('%b')} {d.year}"
    except ValueError:
        return str(s)


def _opt(args, name, n=1):
    """Value(s) after an option, or None."""
    if name not in args:
        return None
    i = args.index(name)
    v = args[i + 1:i + 1 + n]
    return (v[0] if n == 1 else v) if len(v) == n else None


def _speed(args, label=""):
    vmin = _opt(args, "--vmin-arcsec-h")
    if "_mba" in label or (vmin is not None and float(vmin) >= 6):
        return "asteroid speeds"
    if vmin is not None or "--tno" in args:
        return "distant-object speeds"
    return ""


def _run_words(name):
    """'decam_2019-07-06_308.8_-19.2_c28_mba' -> '6 Jul 2019, detector 28, asteroid speeds'."""
    m = re.match(r"(decam|cfht)_(\d{4}-\d\d-\d\d)_[-\d.]+_[-\d.]+_c(\d+)(_mba)?", name or "")
    if not m:
        return name or ""
    return f"{_day(m.group(2))}, detector {int(m.group(3))}, " + \
        ("asteroid speeds" if m.group(4) else "distant-object speeds")


def _notes(args):
    out = []
    for o, words in OPTION_WORDS.items():
        if o not in args:
            continue
        if "{}" in words:
            v = _opt(args, o)
            if v is None or v in ("0", "0.0"):         # 0 = no limit / option off
                continue
            if o == "--drop-noisy":
                v = f"{round(float(v) * 100)}%"
            out.append(words.format(v, v) if words.count("{}") == 2 else words.format(v))
        else:
            out.append(words)
    inj = _opt(args, "--inject")
    if inj:
        mags = _opt(args, "--inject-mag", 2)
        out.append(f"plants {inj} fake asteroids" + (f" of brightness {mags[0]} to {mags[1]} mag" if mags else "")
                   + " and counts how many come back: that measures how faint we can see")
    return out


def _search(job):
    args, label = job.get("args") or [], job.get("label") or ""
    where = []
    night = _opt(args, "--night")
    if night:
        where.append(_day(night))
    ccd = _opt(args, "--ccd")
    ccds = _opt(args, "--ccds")
    if ccd:
        where.append(f"detector {ccd}")
    elif ccds:
        where.append(f"detector{'s' if ',' in ccds else ''} {ccds.replace(',', ', ')}")
    sp = _speed(args, _opt(args, "--name") or "")
    modes = _opt(args, "--modes")
    if modes:
        sp = " + ".join({"tno": "distant-object speeds", "mba": "asteroid speeds"}.get(m, m) for m in modes.split(","))
    if sp:
        where.append(sp)
    if "--scramble" in args:
        title = "False-alarm test"
    elif "--inject" in args:
        title = "Depth test"
    elif job["cmd"] == "decam-night":
        title = "Search a whole night"
    else:
        title = "Search for moving objects"
    m = re.search(r"cleaning A/B test: [\w ]+\((\w+)\)", label)
    if m:
        title += f" · cleaning compared: {CLEANING.get(m.group(1), m.group(1))}"
    elif "[idle]" in label or "--prototype" in args:
        title += " · test"
    return title, ", ".join(where)


def _followup(job, head):
    """A follow-up piece only knows what it does once it has started: read it from the first log lines."""
    m = re.search(r"^== recovery for (\S+): (\d+) candidates?, CCD (\d+), looking at (\d{4}-\d\d-\d\d) (\w+)", head, re.M)
    if m:
        return ("Follow-up: look for leads on another night",
                f"{m.group(2)} lead(s) from {_run_words(m.group(1))} · looking on {_day(m.group(4))}, "
                f"detector {m.group(3)}, filter {m.group(5)}")
    m = re.search(r"^follow-up item \d+: (\w+) (\S+)", head, re.M)
    if m:
        what = {"group": "look for leads on another night", "slow": "look again for slow leads",
                "plan": "plan where to look", "finish": "wrap up: compare with published observations"}
        return f"Follow-up: {what.get(m.group(1), m.group(1))}", _run_words(m.group(2))
    n = re.search(r"\((\d+) waiting\)", job.get("label") or "")
    return "Follow-up: next piece", (f"{n.group(1)} pieces waiting" if n else "")


def describe(job, log_head=""):
    cmd, args, label = job.get("cmd", ""), job.get("args") or [], job.get("label") or ""
    notes = []
    if cmd in ("decam-run", "cfht-run", "decam-night"):
        title, detail = _search(job)
        notes = _notes(args)
    elif cmd == "followup-next":
        title, detail = _followup(job, log_head or "")
    elif cmd in ("revet", "ades", "views", "colour-image", "photcal", "mpc-check", "flags") and args:
        title, detail = WHAT.get(cmd, cmd), _run_words(args[0])
    elif cmd == "ades-link":
        title, detail = WHAT[cmd], "an object seen on several nights (draft only, never sent)"
    elif cmd == "link":
        title, detail = WHAT[cmd], "matches detections from different nights into objects"
    elif cmd == "autopilot":
        title, detail = WHAT[cmd], " ".join(args[:1])
    else:
        title, detail = WHAT.get(cmd, cmd), ""
    who = []
    if "[autopilot]" in label:
        who.append("started by the autopilot")
    if "[idle]" in label:
        who.append("idle-time test: fills the graphics card when nothing else waits")
    return dict(title=title, detail=detail, notes=who + notes)
