"""Plain-language descriptions of dashboard jobs (user, 2026-12-15: "the jobs need better names; the flags and
numbers mean things but not to me").

describe(job, log_head) -> {"title": why it runs + what it does, "detail": night, detector, speed, "does", "why",
"result": one short sentence each (what it does, why it runs, what happens with the result), "notes": [plain sentences
explaining each option used]}. The raw command stays available on the job page. Titles also go into phone messages
(autopilot._failed_text): no text here may hold a run name, a position, a path or raw label text.
Dashboard only (it tells nights and lead numbers): never use this on the public status page, which has its own
allow-list (hunt/status.py).
KINDS holds the sentences once: for the job page and for "What do these jobs mean?" on the Jobs page (help_list()).
User, 2026-12-22: "I feel like they just repeat", "jobs could be clearer, or at least have a good description somewhere".
"""
import re
from datetime import date

from .names import parse_member
from .status import WHAT

# options of decam-run / cfht-run / decam-night and what they mean
OPTION_WORDS = {
    "--exposures": "uses a fixed list of images (to repeat an earlier search)",
    "--offline": "uses images already saved on this PC (no downloads)",
    "--next": "takes the next few leads that still lack an answer",
    "--no-mpc-check": "skips the comparison with known asteroids (not needed for a test)",
    "--prototype": "test version: kept apart and never mixed into the real results",
    "--scramble": "the exposure times are shuffled, so a real object cannot line up: everything it finds is a false alarm",
    "--views": "also makes pictures of what the search saw",
    "--redo": "searches again even if this was done before",
    "--drop-noisy": "leaves out the noisiest exposures of the night ({} of them)",
    "--dot-check": "rejects leads that are no dot with dark sky around it (stripes, detector edges, uneven sky)",
    "--no-dot-check": "keeps leads that are no dot with dark sky around it (normally these are rejected)",
    "--clear-dot": "keeps a clear, strong dot that has few usable images or lies beside a blanked-out star",
    "--no-clear-dot": "rejects every dot that has few usable images or lies beside a blanked-out star (the way it was before 1 January 2027)",
    "--cloud-check": "leaves out exposures taken through cloud (light or stars lost, bright or patchy sky)",
    "--mid-start": "also finds objects that come onto the detector after the first image",
    "--no-mid-start": "does not look for objects that come onto the detector after the first image (the way it was before 30 December 2026)",
    "--inject-anywhere": "the fakes may also come onto the detector after the first image",
    "--no-keep-movers": "hides the smear of bright, slow objects as if it were a star (the way it was before 30 December 2026)",
    "--keep-movers": "does not hide bright, slow objects that leave a smear in the night's average picture",
    "--inject-raw": "the fakes go into the images before they are cleaned, so the cleaning is tested too",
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
NOTHING = "Nothing for you to do."
# kind of job: (name in the list, what it does, why it runs, what happens with the result)
KINDS = {
    "new": ("New field: search a whole night",
            "Searches all chosen detectors of one night for moving objects, one after the other.",
            "To find asteroids and distant objects in a piece of sky we have not searched before.",
            "New leads are checked and followed up by themselves. " + NOTHING),
    "search": ("Search for moving objects",
               "Adds up the images of one night along every likely path, for one detector.",
               "To find objects that are too faint to see in a single image.",
               "Leads appear on the Runs page."),
    "lcf": ("Lead checker training",
            "Searches images we already have, either with planted fake asteroids or with shuffled image times.",
            "The lead checker learns to tell real leads from false ones. The fakes are its examples of real ones, the "
            "shuffled times give certainly false ones.",
            "Kept as training examples, apart from the real results. " + NOTHING),
    "depth": ("Check of our own search: planted fake asteroids",
              "Plants fake asteroids in real images and counts how many the search finds back.",
              "To know how faint an asteroid can be before we miss it.",
              "Kept apart from the real results. " + NOTHING),
    "false": ("Check of our own search: shuffled image times",
              "Shuffles the times of the images, so that no real object can line up, and searches them.",
              "Everything it finds is a false alarm. That tells how far we can trust a real lead.",
              "Kept apart from the real results. " + NOTHING),
    "ab": ("Check of our own search: compare ways to clean the images",
           "Searches the same images again with another way of cleaning them.",
           "To see which way finds more real objects and fewer false ones.",
           "The results are compared later. " + NOTHING),
    "fast": ("Check of our own search: fast movers",
             "Tries a search for objects that move faster than normal asteroids.",
             "This search is new, so it first has to prove that it works.",
             "Kept apart from the real results. " + NOTHING),
    "multi": ("Check of our own search: several nights together",
              "Adds up the images of several nights to look for very faint, distant objects.",
              "This search is new, so it first has to prove that it works.",
              "Kept apart from the real results. " + NOTHING),
    "test": ("Check of our own search: normal search",
             "Runs a search on images we already have.",
             "To test the search program itself.",
             "Kept apart from the real results. " + NOTHING),
    "again": ("Search old images again with the improved search",
              "Repeats a few old searches on images we already have, and lists only what the old ones did not find.",
              "The search now also finds asteroids it used to miss. It runs when there are no new nights to search.",
              "New leads are kept in a separate list; the old results stay as they are. " + NOTHING),
    "followup": ("Follow-up",
                 "Looks for our unknown leads in images of other nights, one small piece at a time.",
                 "A lead that is seen again on another night is much more likely to be real.",
                 "Leads that are found again get a closer look by themselves. " + NOTHING),
    "filters": ("Look in other colour filters",
                "Looks for our unknown leads in the images taken through other colour filters on the same night.",
                "A flaw in the images of one filter does not come back in another, so a lead that is seen twice is more "
                "likely to be real.",
                "The Review page shows in which colours a lead was seen. Seen in green, red and infrared: a colour picture."),
    "queue": ("Update the follow-up list",
              "Puts a search on the waiting list for follow-up, or shows the list.",
              "So that its leads are looked for on other nights.",
              "The follow-up starts by itself when it is its turn. " + NOTHING),
    "recheck": ("Check leads again against published observations",
                "Asks the Minor Planet Center once more whether somebody already reported these objects.",
                "To avoid calling something new that others have already seen.",
                "The answer is kept with the leads. It only looks things up and reports nothing."),
    "known": ("Compare candidates with known objects",
              "Looks up which leads are asteroids that are already known.",
              "To keep only the leads that nobody has a name for yet.",
              "Known ones are marked in the results. It only looks things up and reports nothing."),
    "link": ("Link detections across nights",
             "Looks for leads of different nights that can be the same object.",
             "An object seen on two nights is much stronger proof. It runs again each time new results come in.",
             "Matches appear on the Links page."),
    "drafts": ("Prepare a measurement draft and orbit",
               "Measures one object on all its nights and works out a rough orbit.",
               "So that a report is ready if you ever want to send one.",
               "A draft on the Reports page. Nothing is sent: only you can do that."),
    "draft": ("Prepare a measurement draft",
              "Measures the chosen leads and writes a draft report.",
              "So that a report is ready if you ever want to send one.",
              "A draft on the Reports page. Nothing is sent: only you can do that."),
    "orbit": ("Fit an orbit",
              "Works out which path around the Sun fits the measurements of one object.",
              "A sensible orbit is a sign that the object is real.",
              "Shown with the object. " + NOTHING),
    "revet": ("Re-check candidates",
              "Applies our checks to a finished search again, without searching again.",
              "Needed when a check was improved.",
              "The list of leads of that search is updated."),
    "flags": ("Run sanity checks",
              "Looks whether finished searches show signs of trouble, such as far too many leads.",
              "To warn about results that need a careful look.",
              "Warnings appear on the page of that search."),
    "colour": ("Make a colour picture",
               "Combines images taken through different colour filters.",
               "The colour says something about what an object is made of.",
               "The picture appears with the object. " + NOTHING),
    "bright": ("Calibrate brightness",
               "Compares stars in our images with a star catalogue.",
               "So that the brightness we give for an object is right.",
               "The correction is kept with the search. " + NOTHING),
    "pictures": ("Make pictures of a search",
                 "Makes pictures of what a finished search saw.",
                 "To make it easier to judge the leads by eye.",
                 "The pictures appear on the page of that search."),
    "site": ("Update the public website",
             "Makes a fresh copy of the results for the website.",
             "So that visitors see the latest progress. Places of unconfirmed objects are left out.",
             "The website updates by itself. " + NOTHING),
    "autopilot": ("Autopilot check",
                  "Looks whether there is new work: nights to search or leads to follow up.",
                  "So that the search goes on without anybody watching.",
                  "New jobs appear in this list. " + NOTHING),
    "plan": ("Plan new fields",
             "Looks in the archive lists for nights with enough images of the same piece of sky.",
             "Only such nights can show a moving object.",
             "A plan on the Plans page."),
    "index": ("Update the list of images in the archive",
              "Gets or sorts the list of images that a telescope archive has.",
              "Needed to plan which nights to search.",
              "The list is kept on this PC. " + NOTHING),
}
COMMANDS = {        # the kind of every dashboard command; the searches are told apart by purpose() below
    "run": "search", "decam-run": "search", "cfht-run": "search", "decam-night": "search", "batch": "search",
    "decam-batch": "search", "decam-multinight": "multi", "decam-again": "again",
    "followup-next": "followup", "decam-recover": "followup", "decam-followup": "followup", "decam-autofollow": "followup",
    "followup-queue": "queue", "followup-recheck": "recheck", "filter-check": "filters", "mpc-check": "known", "link": "link",
    "ades-link": "drafts", "ades": "draft", "orbit": "orbit", "revet": "revet", "flags": "flags",
    "colour-image": "colour", "photcal": "bright", "views": "pictures", "export-site": "site", "autopilot": "autopilot",
    "plan": "plan", "decam-plan": "plan", "decam-pointings": "index", "cfht-index": "index", "cfht-sequences": "index",
}
SEARCHES = {"run", "decam-run", "cfht-run", "decam-night", "batch", "decam-batch"}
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
    """'decam_2019-07-06_308.8_-19.2_c28_mba' -> '6 Jul 2019, detector 28, asteroid speeds'; '' for other names
    (a run name holds the position: never show it)."""
    return _runs_words([name])


def _runs_words(names):
    """Several searches in a few words, e.g. '7 Aug 2013, detectors 27, 28, asteroid speeds'."""
    groups, other = {}, 0
    for n in names:
        m = re.match(r"(decam|cfht)_(\d{4}-\d\d-\d\d)_[-+\d.]+_[-+\d.]+_c(\d+)(_mba)?", n or "")
        if m:
            c = groups.setdefault((m.group(2), bool(m.group(4))), [])
            if int(m.group(3)) not in c:
                c.append(int(m.group(3)))
        else:
            other += 1
    out = [f"{_day(night)}, detector{'s' if len(c) > 1 else ''} {', '.join(map(str, c))}, "
           + ("asteroid speeds" if mba else "distant-object speeds") for (night, mba), c in groups.items()]
    more = len(out) - 3 + other
    return " · ".join(out[:3]) + (f" · and {more} more" if out and more > 0 else "")


def _values(args):
    """The arguments before the first option."""
    n = next((k for k, a in enumerate(args) if a.startswith("--")), len(args))
    return args[:n]


def _leads(ids):
    return f"lead{'s' if len(ids) != 1 else ''} " + ", ".join(f"#{i}" for i in ids) if ids else ""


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


def purpose(job):
    """(kind, title) of a search: first why it runs, then what it does. Only what the label or the options say for
    certain; anything else gets a plain title."""
    cmd, args, label = job.get("cmd", ""), job.get("args") or [], job.get("label") or ""
    way = "false" if "--scramble" in args else "depth" if "--inject" in args else ""
    how = {"false": "shuffled image times", "depth": "planted fake asteroids"}.get(way, "")
    ours = "Check of our own search: "
    if "lead checker training" in label:
        return "lcf", "Lead checker training" + (f": {how}" if how else "")
    m = re.search(r"cleaning A/B test: [\w ]+\((\w+)\)", label)
    if m or "cleaning A/B test" in label:
        words = CLEANING.get(m.group(1)) if m else None
        return "ab", ours + "ways to clean the images" + (f" ({words})" if words else "") + (f", {how}" if how else "")
    if "fast-mover" in label:
        return "fast", ours + "fast movers" + (f", {how}" if how else "")
    if cmd == "decam-multinight":
        return "multi", ours + "several nights together" + (f", {how}" if how else "")
    if way:
        return way, ours + how
    if "[idle]" in label or "--prototype" in args:
        return "test", ours + "normal search"
    if "--offline" not in args and ("[worker]" in label or (cmd == "decam-batch" and "[autopilot]" in label)):
        return "new", "New field: " + {"decam-night": "search a whole night", "decam-batch": "search whole nights"}.get(
            cmd, "search for moving objects")
    return "search", {"decam-night": "Search a whole night", "decam-batch": "Search several nights",
                      "batch": "Search several fields (ZTF)", "run": "Search for moving objects (ZTF)"}.get(
                          cmd, "Search for moving objects")


def _where(job):
    args, label = job.get("args") or [], job.get("label") or ""
    if job.get("cmd") == "decam-multinight":
        return _runs_words(_values(args))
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
        sp = " + ".join({"tno": "distant-object speeds", "mba": "asteroid speeds"}.get(m, "") for m in modes.split(","))
    if "fast-mover" in label:
        sp = "faster than normal asteroids"
    if sp:
        where.append(sp)
    return ", ".join(where)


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
        return f"Follow-up: {what.get(m.group(1), 'next piece')}", _run_words(m.group(2))
    n = re.search(r"\((\d+) waiting\)", job.get("label") or "")
    return "Follow-up: next piece", (f"{n.group(1)} pieces waiting" if n else "")


def describe(job, log_head=""):
    cmd, args, label = job.get("cmd", ""), job.get("args") or [], job.get("label") or ""
    kind, title, detail, notes = COMMANDS.get(cmd), WHAT.get(cmd, cmd), "", []
    if cmd in SEARCHES or cmd == "decam-multinight":
        kind, title = purpose(job)
        detail, notes = _where(job), _notes(args)
    elif cmd == "followup-next":
        title, detail = _followup(job, log_head or "")
    elif cmd == "filter-check":
        m = re.search(r"^filter check: (\d+) lead\(s\) of (\S+) in filter (\w+)", log_head or "", re.M)
        detail = f"{m.group(1)} lead(s) from {_run_words(m.group(2))} · first in filter {m.group(3)}" if m else ""
    elif cmd == "mpc-check":
        runs = _values(args)
        if "--next" in args:
            title = "Compare open leads with known objects (keeps trying)"
        if "retry identity check" in label:
            title = "Second try: compare candidates with known objects"
            detail = f"{len(runs)} search{'es' if len(runs) != 1 else ''}: "
        ids = _values(args[args.index("--ids") + 1:]) if "--ids" in args else []
        detail += ", ".join(x for x in (_leads(ids), _runs_words(runs)) if x)
        notes = _notes(args)
    elif cmd in ("revet", "ades", "views", "colour-image", "photcal", "flags", "decam-recover", "decam-followup",
                 "decam-autofollow", "followup-queue"):
        ids = _values(args[args.index("--ids") + 1:]) if "--ids" in args else []
        detail = ", ".join(x for x in (_leads(ids), _runs_words([a for a in args if a.startswith(("decam_", "cfht_"))])) if x)
    elif cmd == "followup-recheck":
        n = len(_values(args))
        detail = f"{n} lead{'s' if n != 1 else ''}" if n else ""
    elif cmd == "ades-link":        # members are 'run#lead': without them a series of these looks like one job repeated
        seen = [parse_member(m) for m in _values(args) if "#" in m]
        detail = " + ".join(f"#{i} of {_run_words(r)}" for r, i in seen if _run_words(r)) or "an object seen on several nights"
    elif cmd == "link":
        n = re.search(r"\((\d+) new result", label)
        detail = f"{n.group(1)} new search results came in" if n else ""
    elif cmd == "export-site":
        title = KINDS["site"][0]
    who = []
    if "[autopilot]" in label:
        who.append("started by the autopilot")
    if "[worker]" in label:
        who.append("handed out by the work server")
    if "[idle]" in label:
        who.append("idle-time test: fills the graphics card when nothing else waits")
    _, does, why, result = KINDS.get(kind, ("", "", "", ""))
    return dict(title=title, detail=detail, does=does, why=why, result=result, notes=who + notes)


def help_list():
    """For "What do these jobs mean?" on the Jobs page: the same sentences, one entry per kind of job."""
    return [dict(title=t, does=d, why=w, result=r) for t, d, w, r in KINDS.values()]
