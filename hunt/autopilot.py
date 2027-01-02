"""Autopilot: keep the search going on TNO-friendly, multi-night DECam fields within a daily archive budget.

Runs inside the dashboard container, started by a host timer (`python -m hunt autopilot tick`, hourly).
Each tick:
  1. notifies (ntfy, optional) about new multi-night links of unknown objects and about failed jobs;
  2. does nothing else while a job is queued or a DECam download/search job is running (the queue runs two
     jobs side by side, so e.g. a manual recovery or a ZTF job doesn't hold the autopilot up);
  3. (identity checks that got no answer are repeated by notify_tick: hunt/idcheck.py);
  3b. puts finished searches with unknown leads into the follow-up FIFO (hunt/fuqueue.py: every lead, one small
     item at a time, paced by notify_tick: followup_gap_min, followup_items_per_day);
  4. queues the next field(s) of the ranked plan as a decam-batch job, up to `nights_per_day` nights per day.
Never submits anything to the MPC. Archive politeness: only queues work; the download limits in decam.py apply,
and an archive outage in any job, on any computer, pauses all of it for a day (hunt/budget.py).

Ranking ("good for TNOs"): fields near the ecliptic, outside the Milky Way, with several nights within
`max_gap` days (a second night is what confirms a slow candidate), many exposures per night (depth), and a
red/wide filter (TNOs are red; VR is DECam's widest band).
"""
import json
import re
import math
import os
import time
import urllib.request
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from . import names

DATA = Path("/data")
STATE = DATA / "autopilot" / "state.json"
CONFIG = DATA / "autopilot" / "config.json"
PLAN = DATA / "plans" / "autopilot_tno.ecsv"
BUSY_CMDS = {"decam-batch", "decam-run", "decam-recover", "decam-followup", "decam-autofollow"}   # running one of these: don't queue more
# (mpc-check left out 2026-12-14: a "network" job that only asks JPL/MPC; it held up the whole hourly tick)
SEQUENCES = DATA / "decam" / "sequences.json"
SHORT = DATA / "plans" / "short_nights.json"
API = "http://127.0.0.1:8890/api"

DEFAULTS = dict(enabled=False, nights_per_day=3, max_nights_per_field=3, ccds="28", ntfy_url="", ntfy_token="",
                min_n=30, max_beta=15.0, min_gal_b=15.0, max_gap_days=4, min_free_gb=50, followups_per_day=6,
                followup_gap_min=10, filter_objects_per_day=5, followup_items_per_day=48, followup_chain_min=20, idle_work=True, idle_per_day=48,
                idcheck=True, idcheck_gap_min=30, idcheck_per_day=40,       # hunt/idcheck.py
                tests_first=False)   # user 2026-12-14: tests before follow-up pieces while tests are left (config)
# max_gap_days 4: with one CCD (9x18 arcmin) a TNO at ~3"/h drifts ~5 arcmin in 4 days and stays on the chip;
# main-belt asteroids (~30"/h) leave it within a day, so only consecutive nights can link those.
# depth/usefulness bonus per filter for TNOs (mag-like): VR widest, TNOs are red (r/i better than g)
FILTER_BONUS = {"VR": 0.6, "r": 0.3, "i": 0.15, "g": 0.0, "z": -0.3, "Y": -1.0, "u": -1.0}


def _load(path, default):
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return default


def config():
    c = dict(DEFAULTS)
    c.update(_load(CONFIG, {}))
    return c


def _save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str))
    tmp.replace(path)


def _filters(r):
    """Broad-band filters of a sequence (narrow-band ones are useless for moving objects, see decam.BROADBAND)."""
    from .decam import BROADBAND
    return [f.strip() for f in r.get("filters", []) if f.strip() in BROADBAND]


def _narrowband_only(r):
    listed = [f.strip() for f in r.get("filters", []) if f.strip() and f.strip() != "?"]
    return bool(listed) and not _filters(r)


def _best_filter(r):
    fs = _filters(r)
    return max(fs, key=lambda f: FILTER_BONUS.get(f, -1.0)) if fs else "?"


def unit_key(night, ra, dec, ccd):
    """Same key as cmd_decam_batch uses in its .done/.failed files."""
    return f"{night}_{float(ra):.1f}_{float(dec):+.1f}_c{int(ccd):02d}"


def rank(cfg=None, exclude=()):
    """Campaigns (one field, nights within max_gap days of each other), best first.
    exclude: unit keys (ccd 28 style) to leave out (done or failing)."""
    from astropy.coordinates import SkyCoord
    cfg = cfg or config()
    seq = json.loads(SEQUENCES.read_text())
    rows = [r for r in seq if r["n"] >= cfg["min_n"] and abs(r.get("beta", 99)) <= cfg["max_beta"]
            and not _narrowband_only(r)]
    if not rows:
        return []
    gb = SkyCoord([r["ra"] for r in rows], [r["dec"] for r in rows], unit="deg").galactic.b.deg
    rows = [r for r, b in zip(rows, gb) if abs(b) >= cfg["min_gal_b"]]
    ccd = int(str(cfg["ccds"]).split(",")[0].split("-")[0])
    rows = [r for r in rows if unit_key(r["night"], r["ra"], r["dec"], ccd) not in set(exclude)]
    # fields: positions within 0.1 deg (DECam pointings of one field repeat to a few arcmin)
    fields = []
    for r in sorted(rows, key=lambda r: (r["night"], -r["n"])):     # deepest first per date: it is the one kept
        for f in fields:
            if abs(f[0]["dec"] - r["dec"]) < 0.1 and \
                    abs((f[0]["ra"] - r["ra"] + 180) % 360 - 180) * math.cos(math.radians(r["dec"])) < 0.1:
                f.append(r)
                break
        else:
            fields.append([r])
    camps = []
    for f in fields:          # split each field into campaigns: consecutive nights with gaps <= max_gap
        cur = [f[0]]
        for r in f[1:]:
            gap = (date.fromisoformat(r["night"]) - date.fromisoformat(cur[-1]["night"])).days
            span = (date.fromisoformat(r["night"]) - date.fromisoformat(cur[0]["night"])).days
            if span <= cfg["max_gap_days"] and r["night"] != cur[-1]["night"]:
                cur.append(r)          # whole campaign within max_gap_days: TNOs stay on the one CCD
            elif gap > 0:
                camps.append(cur)
                cur = [r]
        camps.append(cur)
    out = []
    for c in camps:
        # the deepest night per date, then up to max_nights spread over the campaign (longest arc)
        k = cfg["max_nights_per_field"]
        if len(c) > k:
            idx = np.unique(np.round(np.linspace(0, len(c) - 1, k)).astype(int))
            c = [c[i] for i in idx]
        nn = len(c)
        n_med = float(np.median([r["n"] for r in c]))
        filt = max((_best_filter(r) for r in c), key=lambda f: FILTER_BONUS.get(f, -1.0))
        beta = float(np.median([abs(r.get("beta", 0)) for r in c]))
        score = (1.5 * min(nn, 3) + 1.25 * math.log10(n_med) + FILTER_BONUS.get(filt, -1.0) - 0.05 * beta)
        out.append(dict(score=round(score, 2), nights=nn, n_med=n_med, filter=filt, beta=round(beta, 1),
                        ra=c[0]["ra"], dec=c[0]["dec"], rows=c))
    out.sort(key=lambda c: -c["score"])
    return out


def write_plan(camps, path=None):
    """Flattened plan in decam-batch format; campaigns stay contiguous, best first."""
    from astropy.table import Table
    rows = [(r["night"], float(r["ra"]), float(r["dec"]), r["proposal"], int(r["n"]), float(r.get("beta", np.nan)),
             ",".join(_filters(r)), i) for i, c in enumerate(camps) for r in c["rows"]]
    t = Table(rows=rows, names=("night", "ra", "dec", "proposal", "n", "beta", "filters", "campaign"))
    t.meta.update(survey="decam", note="autopilot TNO ranking: multi-night fields first")
    path = path or PLAN
    path.parent.mkdir(parents=True, exist_ok=True)
    t.write(path, overwrite=True)
    return t


def _keys_in(path):
    p = Path(path)
    return p.read_text().split() if p.exists() else []


def _all_done():
    """Units finished under any plan (decam-batch .done files) or present as a run directory."""
    from .bundle import finished
    done = set()
    for f in (DATA / "plans").glob("*.done"):
        done |= set(_keys_in(f))
    for d in (DATA / "runs").glob("decam_*_c[0-9][0-9]"):
        p = d.name.split("_")          # decam_<night>_<ra>_<dec>_cNN
        if len(p) == 5 and finished(d):
            # the sign is in the name since 2026-12: '+' + '+2.2' made finished northern nights look unfinished
            done.add(f"{p[1]}_{p[2]}_{p[3] if p[3][0] in '+-' else '+' + p[3]}_{p[4]}")
    return done


def _searchable(row):
    """The images a search of this night would use (broad band, one filter), or None when the image list is not cached:
    never a request just to find out."""
    from . import decam
    if not decam.query_cached(row["night"], row.get("proposal")):
        return None
    ex = decam.find_exposures(row["night"], row.get("proposal"), row["ra"], row["dec"])
    return decam.one_filter(decam.usable(ex, 6.0, log=lambda *a: None))     # as run_decam (TNO speeds: the widest set)


def _short_nights(ccds):
    """Nights with too few images to search, as unit keys: never picked. They are kept in SHORT for tests on short
    nights when there is nothing else to do (user, 2026-12-25)."""
    from . import decam
    first = int(str(ccds).split(",")[0].split("-")[0])
    keys, nights = set(), {}
    for r in _load(SEQUENCES, []):
        try:
            ex = _searchable(r)
        except Exception:              # unreadable list: the search itself will tell
            continue
        if ex is None or len(ex) >= decam.MIN_EXPOSURES:
            continue
        k = unit_key(r["night"], r["ra"], r["dec"], first)
        if k in keys:
            continue
        keys.add(k)
        nights[k.rsplit("_", 1)[0]] = dict(
            night=r["night"], ra=r["ra"], dec=r["dec"], proposal=r.get("proposal"), images=len(ex),
            filter=ex[0]["filter"] if ex else None, reason=f"fewer than {decam.MIN_EXPOSURES} images in one filter")
    if nights != _load(SHORT, {}):
        _save(SHORT, nights)
    return keys


def _skip(cfg, state):
    """Unit keys the plan leaves out: finished, failing, too short, or already given to the work server."""
    first = int(str(cfg["ccds"]).split(",")[0].split("-")[0])
    fed = {f"{k.split(':')[1]}_c{first:02d}" for k in state.get("fed", {})}
    return _all_done() | _failing() | _short_nights(cfg["ccds"]) | fed


def _unit_row(key, fed):
    night, ra, dec = key.split(":")[1].split("_")
    return dict(night=night, ra=float(ra), dec=float(dec), proposal=fed.get("proposal"))


def _still_to_download(cfg, state, over):
    """How many nights given to the work server earlier still have to be downloaded. They take a place on the day
    they are downloaded, so a slow day is never followed by more than nights_per_day. over: finished or failing keys."""
    from . import collect as W
    first, n = int(str(cfg["ccds"]).split(",")[0].split("-")[0]), 0
    for key, f in state.get("fed", {}).items():
        if f.get("over"):
            continue
        if f"{key.split(':')[1]}_c{first:02d}" in over or W.last_event(cfg, key) == "done":
            f["over"] = True
        elif _needs_download(_unit_row(key, f), cfg["ccds"]):
            n += 1
    return n


def _failing(plan=None, times=2):
    """Units that failed at least `times` times (e.g. proprietary data, broken files): skip them."""
    p = (plan or PLAN).with_suffix(".failed")
    if not p.exists():
        return set()
    from collections import Counter
    cnt = Counter(ln.split("\t")[0] for ln in p.read_text().splitlines() if ln.strip())
    return {k for k, n in cnt.items() if n >= times}


# ------------------------------------------------------------------ queue / notifications
def _api(path, body=None):
    req = urllib.request.Request(f"{API}{path}", headers={"X-Token": os.environ.get("JUPYTER_TOKEN", ""),
                                                         "Content-Type": "application/json"},
                                 data=json.dumps(body).encode() if body is not None else None)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def submit(cmd, args, label):
    return _api("/jobs", dict(cmd=cmd, args=args, label=f"[autopilot] {label}"))


# ntfy priorities (user, 2026-12-14): routine work quietly, possible discoveries loudly
QUIET, NORMAL, HIGH, URGENT = 2, 3, 4, 5      # 2 = no sound/vibration; 5 = urgent (sound, stays on screen)


def notify(cfg, title, msg, log=print, priority=NORMAL, click=None):
    """Push to ntfy. click = the page the phone opens when the message is tapped (ntfy 'Click' header).
    Returns False when the push failed (ntfy down), else True (also when no ntfy_url is configured: nothing to
    retry then)."""
    log(f"notify (p{priority}): {title}: {msg}" + (f" [tap: {click}]" if click else ""))   # full text: private log
    if not cfg.get("ntfy_url"):
        return True
    title, msg = _public(title, msg)
    try:
        h = {"Title": title, "Tags": "telescope", "Priority": str(int(priority))}
        if click:
            h["Click"] = click
        if cfg.get("ntfy_token"):          # a post-only ntfy account is enough
            h["Authorization"] = f"Bearer {cfg['ntfy_token']}"
        req = urllib.request.Request(cfg["ntfy_url"], data=msg.encode(), headers=h)
        urllib.request.urlopen(req, timeout=20).read()
        return True
    except Exception as e:
        log(f"ntfy failed: {e!r}")
        return False


TITLE_MAX, MSG_MAX = 120, 3500
GENERIC = ("asteroid-hunt: something new", "Details on the dashboard (this message could not be checked for "
           "private details, so its text is not sent).")


def _public(title, msg):
    """The last gate before a push leaves this computer (2026-12-22 review): run names, run#id leads, field keys,
    coordinates and host paths become plain words or are removed (names.public_text), BEFORE the length cuts;
    if that fails or anything is left, only a generic text is sent, never the original."""
    try:
        t = names.public_text(title)[:TITLE_MAX]
        m = names.public_text(msg)[:MSG_MAX]
        t, m = names.public_text(t), names.public_text(m)          # a cut can't leave a half name either
        if names.is_public(t) and names.is_public(m):
            return t, m
    except Exception:
        pass
    return GENERIC


# Daily digest (user, 2026-12-15: "too many useless notifs"): routine results (finished jobs, tests, follow-up
# pieces) are NOT pushed one by one; they are collected here and sent as ONE quiet message a day. Pushed at once
# are only things to act on: failures the user can do something about (handle_failure), objects on several nights,
# MPC status changes, disk full, reports the user asked Claude for.
DIGEST = DATA / "autopilot" / "digest.jsonl"
DIGEST_HOUR = 8                 # local time of the daily summary
DIGEST_LINES = 15


def digest(line, kind="job", log=print):
    """Add a line to the daily summary. False when it could not be saved."""
    log(f"digest: {line}")
    try:
        DIGEST.parent.mkdir(parents=True, exist_ok=True)
        with DIGEST.open("a") as f:
            f.write(json.dumps(dict(t=time.time(), kind=kind, line=line[:2000])) + "\n")   # private; cut when sent
    except OSError as e:
        log(f"digest write failed: {e!r}")
        return False
    return True


def send_digest(cfg, state, log=print, now=None):
    """Once a day after DIGEST_HOUR (local time): one quiet message with what finished since the last one."""
    from zoneinfo import ZoneInfo
    now = time.time() if now is None else now
    lt = datetime.fromtimestamp(now, ZoneInfo(cfg.get("timezone") or "UTC"))     # config: e.g. "Europe/Paris"
    today = lt.strftime("%Y-%m-%d")
    if lt.hour < DIGEST_HOUR or state.get("digest_sent") == today or not DIGEST.exists():
        return False
    items = []
    for ln in DIGEST.read_text(errors="replace").splitlines():
        try:
            i = json.loads(ln)
            items.append(dict(kind=str(i["kind"]), line=str(i["line"])))
        except (ValueError, KeyError, TypeError):
            if ln.strip():                    # half a line, from a stop or a full disk: the others still go out
                log("daily summary: a damaged line is left out")
    if not items:
        state["digest_sent"] = today
        return False
    counts = {}
    for i in items:
        counts[i["kind"]] = counts.get(i["kind"], 0) + 1
    kinds = dict(job="jobs finished", test="tests finished", followup="follow-up results", other="other notes")
    head = ", ".join(f"{n} {kinds.get(k, k)}" for k, n in sorted(counts.items()))
    lines = [names.public_text(i["line"])[:300] for i in items if i["kind"] != "test"][-DIGEST_LINES:]
    msg = head + ". Details on the dashboard." + ("\n- " + "\n- ".join(lines) if lines else "")
    if notify(cfg, "asteroid-hunt: daily summary", msg, log, QUIET) is False:
        return False                          # ntfy down: nothing is lost, the next tick tries again
    state["digest_sent"] = today
    DIGEST.write_text("")
    return True


def link_members(key):
    """'runA#1+runB#2' -> ['runA#1', 'runB#2']; run names may themselves hold '+' (see hunt/names.py)."""
    return names.split_members(key)


def _new_links(state):
    """Multi-night links without a known-object match that were not reported yet (no positions in messages)."""
    from astropy.table import Table
    f = DATA / "links" / "links.ecsv"
    if not f.exists():
        return []
    t = Table.read(f)
    seen = set(state.setdefault("links_notified", []))
    out = []
    for lid in sorted(set(t["link"])):
        g = t[t["link"] == lid]
        if any(str(k).strip() not in ("", "--", "None") for k in g["known"]):
            continue          # a known object
        if "REPORTED" in set(g["status"]) or not any(s in ("PASS", "UNCHECKED") for s in g["status"]):
            continue          # already reported to the MPC (by someone, or by us)
        key = names.join_members((r["run"], r["id"]) for r in g)
        if key in seen:
            continue
        from .provenance import link_conflict, link_identity, OK
        if link_conflict(DATA / "runs", g):
            continue
        # links.ecsv holds the identity AT LINK TIME: a member identified since (mpc-check) gets no alert and no
        # draft; one that can't be read is withheld and looked at again next tick. Neither is claimed.
        if link_identity(DATA / "runs", names.split_members(key))[0] != OK:
            continue
        seen.add(key)
        if any((DATA / "runs" / str(r) / "ARCHIVED").exists() for r in g["run"]):
            continue          # an archived run (prototype search) in it: not a result to act on
        if any(_doubled_exposures(str(r)) for r in g["run"]):
            continue          # searched before the one-reduction-per-exposure fix: redone later, judged then
        out.append((key, int(g["n_nights"][0]), float(np.median(g["mag"])),
                    float(np.median(np.hypot(g["ra_rate"], g["dec_rate"])))))
    state["links_notified"] = sorted(seen)
    return out


def _doubled_exposures(run):
    """A DECam run that searched two reductions of the same exposure (before 2026-12-15): its leads are unreliable."""
    try:
        ex = json.loads((DATA / "runs" / run / "exposures.json").read_text())
    except (OSError, ValueError):
        return False
    dates = [e.get("date") for e in ex]
    return len(dates) != len(set(dates))


def _links_message(links, queued_ok):
    """ONE message for all new multi-night links of a check (user, 2026-12-15: 12 separate pushes in one go).
    A link with a lead the user marked junk is called out: the mark may have been a mistake (user, 2026-12-16)."""
    from .marks import junk_members
    junk = [k for k, *_ in links if junk_members(names.split_members(k), DATA / "runs")]
    note = ("" if not junk else
            (" It includes a lead you marked junk: was that a mistake? Please look." if len(links) == 1 else
             f" {len(junk)} of them include a lead you marked junk: was that a mistake? Please look."))
    return _links_text(links, queued_ok) + note


def _links_text(links, queued_ok):
    if len(links) == 1:
        _, nn, mag, rate = links[0]
        return (f"Unknown object linked over {nn} nights (mag {mag:.1f}, {rate:.1f}\"/h)."
                + (" An ADES draft + orbit job is queued (Reports page when done)." if queued_ok else "")
                + " Check the dashboard / Links page.")
    mags = [m for _, _, m, _ in links]
    return (f"{len(links)} unknown objects linked over several nights (mag {min(mags):.1f}-{max(mags):.1f})."
            + (" ADES drafts + orbits are queued (Reports page when done)." if queued_ok else "")
            + " Check the dashboard / Links page.")


def _job_summary(j, limit=350):
    """A few plain lines about a finished job, from its log and outputs (never positions)."""
    import re
    lines = []
    try:
        tail = (DATA / j["log"]).read_text(errors="replace").splitlines()[-400:]
    except OSError:
        tail = []
    for ln in tail:
        ln = ln.strip()
        if ln.startswith("report:"):
            lines.append(re.sub(r"\s*->\s*\S+$", "", ln).replace("report: ", "") + "")
        elif ln.startswith(("MPC/JPL check:", "night not searched:", "FLAG [warn]")) or "linked objects" in ln:
            lines.append(ln.split(":")[0] if ln.startswith("FLAG") and len(ln) > 120 else ln)
    if j.get("cmd") == "decam-recover" and j.get("args"):
        from astropy.table import Table
        run = DATA / "runs" / j["args"][0]
        name = ("recovery_filters.ecsv" if "--filters" in j["args"] else "recovery.ecsv")
        try:
            t = Table.read(run / name)
            ids = [a for a in j["args"][j["args"].index("--ids") + 1:] if a.isdigit()] if "--ids" in j["args"] else []
            if ids:
                for r in t:
                    if str(r["id"]) in ids:
                        f = f" {r['filter']}" if "filter" in t.colnames else ""
                        lines.append(f"#{r['id']} {r['night']}{f}: {r['verdict']} (S/N {r['snr']}, expected {r['snr_exp']})")
            else:
                from collections import Counter
                lines.append("verdicts: " + ", ".join(f"{k} {v}" for k, v in Counter(t["verdict"]).most_common()))
        except Exception:
            pass
    msg = "\n".join(dict.fromkeys(lines))
    return msg[:limit] + ("..." if len(msg) > limit else "")


ESC = DATA / "autopilot" / "escalations"     # asked/ (the user's Ask Claude requests), reports/ (written by the host)


OFFLINE_MISSING = "files are not cached; not downloading"     # cli.py / multinight.py, --offline stop


def _log_tail(j, n=60):
    try:
        tail = (DATA / (j.get("log") or f"jobs/{j['id']}.log")).read_text(errors="replace").splitlines()[-n:]
    except OSError:
        tail = []
    return tail + ([j["error"]] if j.get("error") else [])         # why the job could not even start (dashboard.Jobs)


def expected_outcome(j):
    """A short daily-summary line when a 'failed' job is an expected answer, not a breakdown; else None.
    These never go to handle_failure (user, 2026-12-19)."""
    if j.get("cmd") == "ades-link" and j.get("rc") == NOT_MEASURABLE:
        return "one night too faint to measure (S/N < 5), no draft; the link is probably not real"
    if j.get("cmd") == "ades-link" and j.get("rc") == IDENTIFIED_NOW:
        return "a member was identified after linking (known or already reported), no draft"
    if j.get("cmd") == "ades-link" and j.get("rc") == STALE_NOW:
        return "a run was searched again after linking, no draft; the link is made again and judged afresh"
    miss = [ln for ln in _log_tail(j, 15) if OFFLINE_MISSING in ln] if j.get("status") == "failed" else []
    if miss:
        miss = miss[-1]
        return f"offline, nothing downloaded: {miss.split(':', 1)[-1].strip()[:80]} (expected; a later job fetches them)"
    return None


def _failed_text(j, tail):
    """(what the job did, the line of the log that says most) in words that may leave this computer."""
    from . import failures
    from .jobwords import describe
    try:
        what = describe(j)["title"]
    except Exception:
        what = "a job"
    return what, failures.public_key_line(tail)


def push_once(cfg, state, sig, title, msg, log=print, priority=NORMAL):
    """A push about trouble, at most once a day for the same trouble (sig). False: the user was told already."""
    told, now = state.setdefault("trouble_pushed", {}), time.time()
    for k in [k for k, t in told.items() if now - t > 86400]:
        del told[k]
    if sig in told:
        return False
    if notify(cfg, title, msg, log, priority):       # ntfy down: not told, so the next one tries again
        told[sig] = now
    return True


TRIES_KEPT_S = 7 * 86400          # failures of the same command longer ago than this don't count as earlier tries


def handle_failure(cfg, state, j, log=print):
    """A job failed: name the cause (hunt/failures.py), plan another try where that helps, and tell the user. A push
    only when they can do something; the rest is one line in the daily summary. Never starts Claude."""
    from . import failures as F
    if j["id"] in state.setdefault("failures_seen", []):
        return
    state["failures_seen"] = (state["failures_seen"] + [j["id"]])[-500:]
    tail = _log_tail(j)
    c = F.diagnose(j.get("rc"), tail)
    what, line = _failed_text(j, tail)
    now, tries = time.time(), state.setdefault("tries", {})
    for k in [k for k, v in tries.items() if now - v[-1] > TRIES_KEPT_S]:
        del tries[k]
    key = json.dumps([j.get("cmd"), j.get("args")])
    tries[key] = tries.get(key, []) + [now]
    n, other = len(tries[key]), F.retried_by(j)
    follow = j.get("cmd") in ("followup-next", "filter-check")         # every piece has the same command: its own list counts the tries
    if other:
        again, last = f"It is tried again by itself ({other}).", n > 1 and not follow
        if last:
            again = ""
    elif n <= len(c.retry):
        at = now + 3600 * c.retry[n - 1]
        state.setdefault("retry_queue", []).append(dict(job=j["id"], cmd=j["cmd"], args=j.get("args") or [],
                                                        label=j.get("label") or "", at=at, code=c.code))
        again, last = f"I'll try it again by myself (try {n + 1} of {len(c.retry) + 1}).", False
    else:
        again, last = ("It failed again, so I stopped trying." if c.retry else ""), True
    push = c.push == "now" or (c.push == "after" and last and "[idle]" not in (j.get("label") or ""))
    if push:
        msg = f"{what}: {c.say}" + (f" The log says: {line}." if c is F.UNKNOWN and line else "") + \
              f" {c.todo} {again}".rstrip() + f" On the dashboard: Jobs, job {j['id']}."
        if push_once(cfg, state, F.signature(c, j.get("cmd"), tail), f"asteroid-hunt: {c.title}", msg, log,
                     HIGH if c.push == "now" and c is not F.UNKNOWN else NORMAL):
            return
    digest(f"failed: {what}: {c.title}. {again}".rstrip() + f" (job {j['id']})", "job", log)


def _ready(code, cfg, state, now):
    """May a job that failed for this reason be tried again now?"""
    from . import budget, gpulock
    pause = budget.pause_until(state)
    if pause and datetime.fromtimestamp(now, timezone.utc) < datetime.fromisoformat(pause):
        return False
    if code == "disk":
        st = os.statvfs(str(DATA))
        return st.f_bavail * st.f_frsize / 1e9 >= cfg.get("min_free_gb", DEFAULTS["min_free_gb"])
    if code in ("gpu_memory", "gpu_driver"):
        return gpulock.paused() is None and not gpulock.holder()
    return True


def run_retries(cfg, state, jobs, log=print):
    """Put at most one failed job back in the queue, when its time has come and the reason is gone."""
    now, left, started = time.time(), [], False
    for r in state.get("retry_queue", []):
        if any(j["id"] != r["job"] and j.get("cmd") == r["cmd"] and (j.get("args") or []) == r["args"]
               and j["status"] in ("queued", "running", "done") and j["id"] > r["job"] for j in jobs):
            log(f"retry of {r['job']}: already done again, dropped")
        elif not started and now >= r["at"] and _ready(r["code"], cfg, state, now):
            _api("/jobs", dict(cmd=r["cmd"], args=r["args"], label=r["label"]))
            started = True
            log(f"retry of {r['job']} ({r['code']}) queued")
        else:
            left.append(r)
    state["retry_queue"] = left


def ask_claude(j):
    """The Ask Claude button (dashboard): leave a request for the host timer (scripts/ask_claude.sh). This is the ONLY
    thing that makes Claude look at a job, and it only runs when the user presses the button."""
    if j.get("status") != "failed":
        raise ValueError(f"job {j['id']} is {j.get('status')}, not failed")
    if (ESC / "reports" / f"{j['id']}.md").exists():
        raise ValueError("there is a report about this job already")
    q = ESC / "asked"
    q.mkdir(parents=True, exist_ok=True)
    f = q / f"{j['id']}.json"
    if not f.exists():
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(dict(id=j["id"], cmd=j.get("cmd"), args=j.get("args"), label=j.get("label"),
                                       rc=j.get("rc"), tail="\n".join(_log_tail(j))[-6000:],
                                       log=f"$DATA_DIR/jobs/{j['id']}.log", requested=time.time()), indent=1))
        tmp.replace(f)


def failure_info(j, state=None):
    """For the job page: the cause in plain words, the next try, and what Claude said if the user asked."""
    from . import failures as F
    tail = _log_tail(j)
    c = F.diagnose(j.get("rc"), tail)
    exp = expected_outcome(j)
    state = _load(STATE, {}) if state is None else state
    rep, req = ESC / "reports" / f"{j['id']}.md", ESC / "asked" / f"{j['id']}.json"
    return dict(known=c is not F.UNKNOWN or bool(exp), title=c.title, say=exp or c.say, todo="" if exp else c.todo,
                line=F.key_line(tail), retried_by=F.retried_by(j),
                retry_at=next((r["at"] for r in state.get("retry_queue", []) if r["job"] == j["id"]), None),
                report=rep.read_text(errors="replace") if rep.exists() else "",
                asked=req.stat().st_mtime if req.exists() else None)


def push_escalation_reports(cfg, state, log=print):
    """Send each new report (from the host script) once, shortened; the full text stays in the reports folder."""
    done = set(state.setdefault("escalations_pushed", []))
    for f in sorted((ESC / "reports").glob("*.md")) if (ESC / "reports").exists() else []:
        if f.name in done:
            continue
        txt = f.read_text(errors="replace").strip()
        head = next((ln.strip("# ").strip() for ln in txt.splitlines() if ln.strip()), "report")
        notify(cfg, f"asteroid-hunt: Claude looked into: {head}",       # notify cuts after removing private names
               txt[:900] + ("\n... (full report: autopilot/escalations/reports/" + f.name + ")" if len(txt) > 900 else ""),
               log, NORMAL)
        done.add(f.name)
    state["escalations_pushed"] = sorted(done)[-500:]


def notify_jobs(cfg, state, jobs, log=print):
    """Push a short note when a job that was NOT started by the autopilot finishes (autopilot jobs: see tick)."""
    now = time.time()
    since = state.get("notify_jobs_since")
    if since is None:                       # first use: don't announce the whole history
        state["notify_jobs_since"] = now
        return
    seen = set(state.setdefault("manual_jobs_notified", []))
    for j in jobs:
        if j["status"] == "interrupted" and j["id"] not in seen and _draft_again(j, jobs, log):
            seen.add(j["id"])
            continue
        auto = "[autopilot]" in (j.get("label") or "") and j.get("cmd") not in ("ades-link", "decam-recover")
        if auto or j["id"] in seen or j["status"] not in ("done", "failed"):
            continue
        if (j.get("ended") or 0) < since:
            continue
        seen.add(j["id"])
        what = j.get("label") or j["cmd"]
        exp = expected_outcome(j) if j["status"] == "failed" else None
        if exp:                      # an answer, not a breakdown (user, 2026-12-15 / 12-19: floods of FAILED pushes)
            _unclaim_stale_link(j, state, log)
            digest(f"{what}: {exp}", "job", log)
            continue
        if j["status"] == "done":                 # routine: daily summary only
            first = (_job_summary(j) or "").split("\n")[0]
            routine = any(w in what.lower() for w in ("test", "[worker]", "validation"))
            kind = "test" if routine and not first.startswith("night not searched") else "job"
            digest(f"{what}: {first}" if first else what, kind, log)
        else:
            handle_failure(cfg, state, j, log)
    state["manual_jobs_notified"] = sorted(seen)[-500:]


NOT_MEASURABLE = 4      # = cli.NOT_MEASURABLE (ades-link: too faint on one night)
IDENTIFIED_NOW = 5      # = cli.IDENTIFIED_NOW (ades-link: a member was identified after linking)
STALE_NOW = 6           # = cli.STALE_NOW (ades-link: a member's run was searched again since linking)


class _StateLock:
    """tick (hourly) and notify_tick (every few minutes) both rewrite state.json: one at a time."""
    def __enter__(self):
        import fcntl
        STATE.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(STATE.with_suffix(".lock"), "w")
        fcntl.flock(self.f, fcntl.LOCK_EX)
        return self

    def __exit__(self, *a):
        self.f.close()


def notify_tick(log=print):
    """Notifications only (cheap; a host timer runs it every few minutes): new multi-night objects, finished
    manual jobs."""
    with _StateLock():
        _notify_tick(log)


def _site_stale():
    """True if any run (or finds.json) changed after the last export (e.g. manual jobs, archived runs)."""
    from .export import MARKER
    marker = DATA / "site" / MARKER
    if not marker.exists():
        return False
    t0 = marker.stat().st_mtime
    paths = [DATA / "finds.json", DATA / "links" / "links.ecsv"]
    for d in (DATA / "runs").iterdir():
        paths += [d / "run.json", d / "candidates.ecsv", d / "ARCHIVED", d]
    return any(p.exists() and p.stat().st_mtime > t0 + 1 for p in paths)


def refresh_site(jobs, log=print):
    """Re-export the public site when results changed outside a batch (which exports itself), but only while the
    queue is idle (the export reads results that a running job may be writing)."""
    from .idle import is_idle_job      # idle tests only write calibration runs (finished run.json at the end)
    if any(j["status"] in ("queued", "running") and not is_idle_job(j) for j in jobs) or not _site_stale():
        return
    from . import export
    try:
        export.export(str(DATA / "site"), log=lambda *a: None)
        log("site re-exported (results changed)")
    except Exception as e:
        log(f"site export failed: {e!r}")


def _link_rows(key):
    """The rows of links.ecsv that make up the link with this member key now, or None if there is no such link."""
    from astropy.table import Table
    f = DATA / "links" / "links.ecsv"
    if not f.exists():
        return None
    t = Table.read(f)
    for lid in sorted(set(t["link"])):
        g = t[t["link"] == lid]
        if names.join_members((r["run"], r["id"]) for r in g) == key:
            return g
    return None


def _expected_generations(rows, members):
    """Each member's fingerprint as stored at link time (older links.ecsv without one: the run's fingerprint now)."""
    from .provenance import generation
    by = {names.member(r["run"], r["id"]): str(r["generation"]) for r in rows} if "generation" in rows.colnames else {}
    return [by.get(m) or generation(DATA / "runs" / names.parse_member(m)[0]) for m in members]


def _unclaim_stale_link(j, state, log):
    """An automatic ades-link that stopped because a run was searched again: forget the link's claim, so the link,
    once made afresh by `link`, is judged again (alert + draft) instead of staying silent for good."""
    if j.get("cmd") != "ades-link" or j.get("rc") != STALE_NOW or "[autopilot]" not in (j.get("label") or ""):
        return
    args = j.get("args") or []
    stop = args.index("--expect-generations") if "--expect-generations" in args else len(args)
    try:
        key = names.join_members(args[:stop])
    except ValueError:
        return
    claimed = state.setdefault("links_notified", [])
    if key in claimed:
        claimed.remove(key)
        log(f"link {key}: claim dropped after a stale draft job; judged again when linked afresh")


DRAFT_AGAIN_S = 2 * 86400        # an older interrupted draft job is left alone (its link was judged long ago)


def _draft_again(j, jobs, log):
    """An automatic ades-link cut off by a restart: queue the same job again (its link is claimed, so nothing else
    would). The user was already told about the object: no second alert. True when it was queued."""
    label = j.get("label") or ""
    if j.get("cmd") != "ades-link" or "[autopilot]" not in label or time.time() - (j.get("ended") or 0) > DRAFT_AGAIN_S \
            or any(k["id"] > j["id"] and k.get("cmd") == "ades-link" and k.get("args") == j.get("args") for k in jobs):
        return False
    try:
        submit("ades-link", j.get("args") or [], label.replace("[autopilot]", "").strip())
    except Exception as e:                    # tried again at the next tick
        log(f"draft job {j['id']} was interrupted and could not be queued again: {e!r}")
        return False
    log(f"draft job {j['id']} was interrupted: queued again")
    return True


def _dispatch_links(cfg, state, log):
    links = _new_links(state)
    queued = []
    for key, nn, mag, rate in links:
        try:     # measured astrometry (ADES draft, never submitted) + orbit, as a normal queued job
            members = link_members(key)
            from .followup import existing_draft, link_conflicts
            have = existing_draft(members)
            if have:          # same object as a draft we already have (renumbered after a re-search)
                digest(f"link {', '.join(members)}: same object as draft {have}; no new draft", "job", log)
                continue
            for c in link_conflicts(members):      # a sighting another lead's follow-up also claims (2026-12-19)
                digest(f"conflict, needs a look: {c}", "job", log)
            from .provenance import link_conflict, link_identity, OK
            rows = _link_rows(key)        # links.ecsv as it is NOW (a new `link` may have rewritten it)
            if rows is None or link_conflict(DATA / "runs", rows):
                state["links_notified"].remove(key)   # not claimed: judged again once the link is made afresh
                log(f"link {key}: not queued, its members changed since linking (new search or other-night report)")
                continue
            ident, why = link_identity(DATA / "runs", members)     # can change after _new_links read it
            if ident != OK:   # not claimed: an identified link stays quiet, an unreadable one is tried next tick
                state["links_notified"].remove(key)
                log(f"link {key}: not queued, member identity is {ident} now ({why})")
                continue
            # each member's candidate-list fingerprint at link time goes with the job: ades-link checks it again
            # when it starts and before it writes the draft (a re-search can renumber tracks while the job waits)
            submit("ades-link", members + ["--expect-generations"] + _expected_generations(rows, members),
                   f"ADES draft + orbit, object over {nn} nights")
            queued.append((key, nn, mag, rate))
        except Exception as e:
            state["links_notified"].remove(key)  # retry dispatch on the next notify tick
            log(f"could not queue ades-link: {e!r}")
    if queued:
        notify(cfg, "asteroid-hunt: object on several nights" if len(queued) == 1 else
               f"asteroid-hunt: {len(queued)} objects on several nights", _links_message(queued, True), log, HIGH)


STALL_S = 2 * 86400              # no new night searched for this long while there should be: one push


def check_stall(cfg, state, jobs, got=(), log=print, now=None):
    """One push when new nights should be searched but none was for STALL_S; again only after it worked in between (user,
    2027-01-01: from 28 December on nothing was searched and nobody was told). got = search results that came in just now from the
    work server; without one, a finished decam-batch counts. That a night's job ended well says nothing: it may have found no images."""
    now = time.time() if now is None else now
    pause = state.get("pause_until")
    why = (state.get("no_new_nights") or {}).get("why") or ""
    meant = not cfg.get("enabled") or pause and now < datetime.fromisoformat(pause).timestamp()
    last = max([state.get("new_night_at") or now] + [j.get("ended") or 0 for j in jobs if j.get("cmd") == "decam-batch"
                                                     and j.get("status") == "done"])
    if got or meant:                      # the user's own pause is no stall: counting starts afterwards
        last = now
    if last != state.get("new_night_at"):
        state["new_night_at"] = last
        state.pop("stall_told", None)
    if now - last < STALL_S or state.get("stall_told"):
        return
    state["stall_told"] = notify(
        cfg, "asteroid-hunt: no new nights searched", f"No new night was searched for {int((now - last) // 86400)} days"
        + (f" (reason now: {why})" if why else "") + ". You get this message once. The dashboard shows the last failed jobs.",
        log, NORMAL)


def _notify_tick(log):
    cfg = config()
    state = _load(STATE, {})
    got = []
    try:                                      # results that workers sent to the work server -> /data/runs
        from . import collect as W
        got = W.collect(cfg, log, plan_failed=PLAN.with_suffix(".failed"), tell=lambda m: digest(m, "other", log))
        if got:
            digest(f"{len(got)} search result(s) from the work server", "job", log)
            submit("link", [], f"link candidates across nights ({len(got)} new result(s) from the work server)")
    except Exception as e:
        log(f"work server collect: {e!r}")
    try:
        push_escalation_reports(cfg, state, log)
    except Exception as e:
        log(f"escalation reports: {e!r}")
    try:
        _dispatch_links(cfg, state, log)
    except Exception as e:
        log(f"links across nights: {e!r}")
    try:                                      # what the MPC did with our reports (one cached lookup per day)
        from . import submissions
        _, changes = submissions.check(log=log)
        by = {}
        for tsub, _obsid, old, new, desig in changes:
            by.setdefault(tsub, set()).add((old, new, desig if desig and desig != "hidden" else ""))
        for tsub, ch in by.items():
            txt = "; ".join(f"{o or 'new'} -> {n}" + (f" (designation {d})" if d else "")
                            for o, n, d in sorted(ch, key=str))
            notify(cfg, f"asteroid-hunt: MPC status changed for {tsub}", txt + ". See the dashboard, Reports.", log, HIGH)
    except Exception as e:
        log(f"MPC status lookup failed: {e!r}")
    try:
        jobs = _api("/jobs")
        from . import newnights
        for what, step in (("finished jobs", lambda: notify_jobs(cfg, state, jobs, log)),
                           ("retries", lambda: run_retries(cfg, state, jobs, log)),
                           ("new nights still coming", lambda: check_stall(cfg, state, jobs, got, log)),
                           ("count of new nights", lambda: newnights.check(cfg, state, log)),
                           ("daily summary", lambda: send_digest(cfg, state, log)),
                           ("site", lambda: refresh_site(jobs, log))):
            try:                              # one step that fails never stops the others
                step()
            except Exception as e:
                log(f"{what}: {e!r}")
        from . import idle
        tests_first = cfg.get("tests_first") and idle.pending(state)
        if not tests_first:
            try:
                from . import fuqueue
                fuqueue.kick(cfg, state, jobs, submit, log)
            except Exception as e:
                log(f"follow-up queue: {e!r}")
            try:                              # unknown leads in the other colour filters of their night (hunt/filtercheck.py)
                from . import filtercheck
                filtercheck.kick(cfg, state, _api("/jobs"), submit, log)
            except Exception as e:
                log(f"filter check: {e!r}")
        try:                                  # leads that JPL or the MPC gave no answer about yet (hunt/idcheck.py)
            from . import idcheck
            pause = state.get("pause_until")  # the user's pause; an outage of the image archive doesn't matter here
            if not (pause and datetime.now(timezone.utc) < datetime.fromisoformat(pause)):
                idcheck.kick(cfg, state, jobs, submit, log)
        except Exception as e:
            log(f"identity checks: {e!r}")
        try:                                  # free GPU time: one validation test on cached images (hunt/idle.py)
            jobs = _api("/jobs")              # again: the follow-up kick may just have queued a piece
            idle.kick(cfg, state, jobs, submit, log, ignore_followup=bool(tests_first))
            idle.summarise(jobs, state, log)
        except Exception as e:
            log(f"idle work: {e!r}")
        try:                                  # public status page (allow-listed fields only, see hunt/status.py)
            from . import status
            from . import budget
            status.write(jobs, cfg, dict(state, pause_until=budget.pause_until(state)))
        except Exception as e:
            log(f"status page: {e!r}")
    except Exception as e:
        log(f"dashboard not reachable: {e!r}")
    _save(STATE, state)


def tick(log=print, dry=False):
    with _StateLock():
        _tick(log, dry)


def _tick(log, dry):
    cfg = config()
    state = _load(STATE, {})
    if not dry:
        state["last_tick"] = time.time()           # shown on the dashboard's Automation page
    now = datetime.now(timezone.utc)
    today = now.date().isoformat()

    # Only the notification worker claims links and queues their drafts.
    try:
        jobs = _api("/jobs")
    except Exception as e:
        log(f"dashboard not reachable: {e!r}")
        _save(STATE, state)
        return
    notify_jobs(cfg, state, jobs, log)
    seen_jobs = set(state.setdefault("jobs_seen", []))
    for j in jobs:
        if j["status"] in ("failed", "done") and j["id"] not in seen_jobs and "[autopilot]" in (j.get("label") or ""):
            seen_jobs.add(j["id"])
            if j["status"] == "failed" or (j.get("rc") not in (0, None)):
                if expected_outcome(j):                 # an answer, not a breakdown: daily summary only
                    if j["id"] not in state.get("manual_jobs_notified", []):       # notify_jobs did it already
                        digest(f"{j.get('label')}: {expected_outcome(j)}", "job", log)
                else:
                    handle_failure(cfg, state, j, log)
    state["jobs_seen"] = sorted(seen_jobs)[-500:]

    if not cfg["enabled"]:
        log("autopilot disabled (config.json: enabled=false): notifications only")
        _save(STATE, state)
        return
    from .idle import is_idle_job      # idle tests (hunt/idle.py) never hold up new nights
    if any(not is_idle_job(j) and (j["status"] == "queued" or (j["status"] == "running" and j["cmd"] in BUSY_CMDS))
           for j in jobs):
        log("queue busy: nothing to do")
        _save(STATE, state)
        return
    from . import budget
    from .again import note_new_nights     # old searches are repeated while there are no new nights
    pause = budget.pause_until(state)      # by hand, or after an archive outage in any job on any computer
    if pause and now < datetime.fromisoformat(pause):
        log(f"paused until {pause}")
        if state.get("pause_until", "") < now.isoformat():   # the archive is out; the user's own pause also stops the repeats
            note_new_nights(state, "the archive is out")
        _save(STATE, state)
        return
    st = os.statvfs(str(DATA))
    if st.f_bavail * st.f_frsize / 1e9 < cfg["min_free_gb"]:
        push_once(cfg, state, "disk almost full", "asteroid-hunt: disk almost full",
                  f"Less than {cfg['min_free_gb']} GB is free on the data drive, so no new nights are searched. Please free "
                  "some space; it goes on by itself after that.", log, HIGH)
        _save(STATE, state)
        return

    # 3b. every finished search with unknown leads goes into the follow-up FIFO (hunt/fuqueue.py); the worker
    #     (kick, every 5 min from notify_tick) does one small item at a time beside the searches
    from . import followup as F
    from . import fuqueue as Q
    todo = [d.name for d in sorted((DATA / "runs").glob("decam_*"), key=lambda d: d.stat().st_mtime)
            if F.needs_auto(d)]
    for run in todo:
        if not dry:
            Q.enqueue_run(run, log)
    if todo:
        log(f"follow-up queue: added {todo}")

    # 4. next field(s) within today's budget
    from . import collect as W
    feeding = W.feeding(cfg)       # the work server hands the searches to any worker (this PC's too)
    queued = state.setdefault("nights_queued", {})
    if feeding and not dry and today not in queued:
        queued[today] = _still_to_download(cfg, state, _all_done() | _failing())
        if queued[today]:
            log(f"{queued[today]} night(s) of an earlier day still to download: they count for today")
    used = queued.get(today, 0)
    budget = cfg["nights_per_day"] - used
    if budget <= 0:
        log(f"daily budget used ({used} nights today)")
        note_new_nights(state, "today's nights are used")
        _save(STATE, state)
        return
    camps = rank(cfg, exclude=_skip(cfg, state))
    if not camps:
        log("nothing left in the plan")
        note_new_nights(state, "nothing left in the plan")
        _save(STATE, state)
        return
    t = write_plan(camps)
    # decam-batch runs the first --top rows that are not done: take whole campaigns that fit the budget
    # only nights that still need files from the archive count (user, 2026-12-15): a cached night costs nothing
    top, n, picked = 0, 0, []
    for c in camps:
        cost = sum(_needs_download(r, cfg["ccds"]) for r in c["rows"])
        if n + cost > budget and (n or used):     # never over the day's limit; the field waits for tomorrow
            break
        if top and top + c["nights"] > 2 * cfg["nights_per_day"]:
            break                      # cached nights are free, but one batch stays a normal size
        top += c["nights"]
        n += cost
        picked += c["rows"]
        if n >= budget:
            break
    if not top:
        log(f"{budget} place(s) left today, too few for the next field: it waits for tomorrow")
        note_new_nights(state, "today's nights are used")
        _save(STATE, state)
        return
    first = camps[0]
    label = (f"{top} night(s) ({n} to download): field RA {first['ra']:.1f} Dec {first['dec']:+.1f}, {first['nights']} night(s) "
             f"{first['filter']}, score {first['score']}")
    if not dry:
        if feeding:
            ccds, n, new = [int(c) for c in str(cfg["ccds"]).split(",")], 0, 0
            fed = state.setdefault("fed", {})
            for i, r in enumerate(picked):
                need = _needs_download(r, cfg["ccds"])
                key, added = W.feed_one(cfg, r, ccds, priority=-i)          # first field first
                new += added
                n += added and need        # on the list already (or twice in the plan): not one more night
                if key not in fed:
                    fed[key] = dict(day=today, proposal=r.get("proposal"),
                                    **({} if added or W.last_event(cfg, key) not in (None, "done") else dict(over=True)))
                queued[today] = used + n   # saved per night: a server that goes away halfway loses no count
                _save(STATE, state)
            log(f"work server: {new} new night(s) of {len(picked)}, {n} to download")
            label = "work server: " + label
        else:
            submit("decam-batch", [str(PLAN), "--top", str(top), "--ccds", str(cfg["ccds"])], label)
    if not dry:
        queued[today] = used + n
        note_new_nights(state, "")
    state["nights_queued"] = dict(sorted(state["nights_queued"].items())[-30:])
    log(f"queued decam-batch --top {top}: {label}")
    _save(STATE, state)


def _needs_download(row, ccds):
    """True if a night (plan row) would fetch anything from NOIRLab: its exposure query or any image/mask of the
    CCDs is not cached. When unsure (errors, 'all' CCDs), True: it counts against the daily budget."""
    try:
        from . import decam
        if str(ccds).strip() == "all" or (ex := _searchable(row)) is None:
            return True
        return len(ex) >= decam.MIN_EXPOSURES and any(decam.missing_files(ex, int(k)) for k in str(ccds).split(","))
    except Exception:
        return True


def status(log=print):
    cfg = config()
    state = _load(STATE, {})
    camps = rank(cfg, exclude=_skip(cfg, state))
    log(f"enabled: {cfg['enabled']}; {cfg['nights_per_day']} nights/day; ntfy: {'on' if cfg['ntfy_url'] else 'off'}")
    log(f"nights queued recently: {state.get('nights_queued', {})}")
    log(f"fields left: {len(camps)} ({sum(c['nights'] > 1 for c in camps)} with several nights)")
    for c in camps[:15]:
        log(f"  score {c['score']:5.2f}  {c['nights']} night(s)  {c['rows'][0]['night']}..{c['rows'][-1]['night']}  "
            f"RA {c['ra']:6.1f} Dec {c['dec']:+5.1f}  n~{c['n_med']:.0f}  {c['filter']:2s}  |beta| {c['beta']}")
