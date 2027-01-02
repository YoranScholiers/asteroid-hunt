"""Public status page (user, 2026-12-14): see what the pipeline is doing from anywhere, without private data.

`write()` runs at the end of every notify tick (host timer, every 5 minutes) and writes two files into the public
site folder, which the site timer copies to the web server:

  status.json   the snapshot (also usable by a monitor such as Uptime Kuma: check `updated` and `ok`)
  status.html   a page that shows it (no JavaScript needed; a little script only adds "x min ago" and reloads)

Privacy rule: everything here is built from an ALLOW-LIST of structured fields. Nothing is ever copied from a log
line, a job label, job arguments, a run name, a path, a host name or the config. Log lines are only *matched*
against fixed patterns (STEPS, PROGRESS): what comes out is one of our own fixed step names and plain integers.
So positions of unconfirmed objects, field coordinates, file paths and tokens can never reach this page.
"""
import html
import json
import re
import time
from pathlib import Path

DATA = Path("/data")
SCHEMA = 1
RECENT_HOURS = 48
RECENT_MAX = 10
LOG_TAIL = 64 * 1024                       # bytes read from the end of a running job's log

# command -> what it does, in plain words (unknown commands: "other task")
WHAT = {
    "decam-run": "Search one night of DECam images", "decam-night": "Search all detectors of one DECam night", "decam-batch": "Search several DECam nights",
    "cfht-run": "Search one night of CFHT images", "run": "Search ZTF images", "batch": "Search ZTF images",
    "decam-recover": "Look for candidates on other nights", "decam-followup": "Look for candidates on other nights",
    "decam-autofollow": "Follow up candidates on other nights", "followup-next": "Follow-up piece",
    "filter-check": "Look for candidates in other colour filters of the same night",
    "followup-queue": "Update the follow-up list", "followup-recheck": "Check leads again against published observations (MPC)", "mpc-check": "Compare candidates with known objects (JPL, MPC)",
    "revet": "Re-check candidates", "link": "Link detections across nights", "orbit": "Fit an orbit",
    "ades": "Prepare a measurement draft", "ades-link": "Prepare a measurement draft and orbit",
    "colour-image": "Make a colour picture", "photcal": "Calibrate brightness", "flags": "Run sanity checks",
    "export-site": "Update this website", "autopilot": "Autopilot check", "plan": "Plan new fields",
    "decam-plan": "Plan new fields", "decam-pointings": "Index DECam pointings", "cfht-index": "Index CFHT images",
    "cfht-sequences": "Index CFHT image sequences", "decam-multinight": "Search several nights together (distant objects)",
    "views": "Make pictures of a search", "decam-again": "Search old images again with the improved search",
}
STATES = {"queued", "running", "done", "failed", "cancelled", "interrupted", "stopped (IRSA down)"}
KINDS = {"download", "network", "local"}

# A running job's current step: the LAST log line that matches one of these patterns decides it.
# Only the label on the right is ever published.
STEPS = [
    (r"^follow-up item \d+:", "starting a follow-up piece"),
    (r"^stage B ", "planning a wider follow-up"),
    (r"^\s*(\[prefetch c\d+\]\s*)?DECam fetch: \d+ exposures(?: x \d+ CCD\(s\))?, 0 files to download", "reading saved images"),
    (r"^\s*(\[prefetch c\d+\]\s*)?DECam fetch:", "downloading images"),
    (r"^recovery downloads ready", "images ready"),
    (r"^=== linking ", "linking detections across nights"),
    (r"^Downloading |CADC fetch|CFHT fetch", "downloading images"),
    (r"^GPU busy", "waiting for the graphics card"),
    (r"^GPU free", "starting on the graphics card"),
    (r"^DECam: \d+ exposures of CCD \d+ aligned|^DECam: \d+ exposures -> ", "aligning images"),
    (r"^noise renormalisation|^stack: ", "stacking images"),
    (r"^\s*\[[\w-]+\] grid |^\s*NOTE \[[\w-]+\]", "searching for moving objects"),
    (r"^vetted \d+ tracks|^dropped \d+ tracks|^flagged \d+ otherwise", "checking candidates"),
    (r"^SkyBoT:|^JPL sb_ident|^known-object completeness", "comparing with known objects"),
    (r"^MPC CND|^MPC/JPL check", "comparing with published observations"),
    (r"^photometric check", "calibrating brightness"),
    (r"^report: ", "writing results"),
    (r"^injected \d+ synthetic", "injection test"),
    (r"^== recovery for ", "looking on another night"),
    (r"^\d{4}-\d\d-\d\d: \d+ exposures differenced", "measuring on another night"),
    (r"^recovery done", "follow-up piece done"),
    (r"^sanity flags", "sanity checks"),
    (r"^export-site:", "updating the website"),
]
STEPS = [(re.compile(p), s) for p, s in STEPS]
PROGRESS = re.compile(r"(?:^|\s)(\d{1,5})/(\d{1,5}) exposures ready")
UNIT = re.compile(r"^=== unit (\d{1,4})/(\d{1,4}):")
STRAINED = re.compile(r"^\s*archive strained \(")
RELAXED = re.compile(r"^\s*archive responsive again")


def _num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if x == x and abs(x) < 1e12 else None


def _iso(t):
    t = _num(t)
    return None if t is None else time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


def _tail(path):
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - LOG_TAIL))
            return f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return []


def read_log(lines):
    """Step name, image progress, batch-unit progress and archive pace of a running job, from its log lines.
    Returns only our own fixed strings and integers."""
    step, prog, unit, slow = None, None, None, False
    for ln in lines:
        for pat, label in STEPS:
            if pat.search(ln):
                if label != step:
                    prog = None                   # a new step: earlier progress belongs to the old one
                    slow = slow and label == "downloading images"
                step = label
                break
        m = PROGRESS.search(ln)
        if m and step == "downloading images":
            prog = dict(done=int(m[1]), total=int(m[2]), unit="images")
        m = UNIT.search(ln)
        if m:
            unit = dict(done=int(m[1]), total=int(m[2]))
        if STRAINED.search(ln):
            slow = True
        elif RELAXED.search(ln):
            slow = False
    return dict(step=step, progress=prog, unit=unit, archive_slow=slow)


def _night(j):
    a = j.get("args") or []
    for k, v in zip(a, a[1:]):
        if k == "--night" and re.fullmatch(r"\d{4}-\d\d-\d\d", str(v)):
            return v
    return None


def _job(j, now, data):
    cmd = j.get("cmd")
    st = j.get("status") if j.get("status") in STATES else "other"
    args = j.get("args") if isinstance(j.get("args"), list) else []
    what = WHAT.get(cmd, "Other task")
    if cmd in ("decam-run", "cfht-run", "run") and "--scramble" in args:      # flags only, nothing copied
        what = "False-alarm test (scrambled image times)"
    elif cmd in ("decam-run", "cfht-run", "run") and "--inject" in args:
        what = "Depth test (fake objects)"
    out = dict(what=what, kind=j.get("kind") if j.get("kind") in KINDS else None,
               status=st, night=_night(j), automatic=str(j.get("label", "")).startswith("[autopilot]"),
               queued=_iso(j.get("created")), started=_iso(j.get("started")), ended=_iso(j.get("ended")))
    if st == "running":
        t0 = _num(j.get("started"))
        out["minutes"] = None if t0 is None else round((now - t0) / 60)
        log = j.get("log")
        if isinstance(log, str) and re.fullmatch(r"jobs/[\w.-]+\.log", log):
            out.update(read_log(_tail(data / log)))
    elif st not in ("queued",):
        t0, t1 = _num(j.get("started")), _num(j.get("ended"))
        out["minutes"] = None if t0 is None or t1 is None else round((t1 - t0) / 60)
    return out


def _followup(data, cfg, state):
    p = data / "followup" / "queue.json"
    try:
        q = json.loads(p.read_text())
    except (OSError, ValueError):
        q = {}
    counts = {}
    for i in q.get("items") or []:
        s = i.get("status")
        if s in ("queued", "running", "done", "failed"):
            counts[s] = counts.get(s, 0) + 1
    today = time.strftime("%Y-%m-%d", time.gmtime())
    runs = q.get("runs") or {}
    return dict(waiting=counts.get("queued", 0), running=counts.get("running", 0), done=counts.get("done", 0),
                failed=counts.get("failed", 0),
                searches_in_progress=sum(1 for r in runs.values() if isinstance(r, dict) and r.get("state") != "done"),
                pieces_today=int(_num((state.get("followup_items") or {}).get(today)) or 0),
                pieces_per_day=int(_num(cfg.get("followup_items_per_day", 48)) or 0),
                minutes_between_pieces=int(_num(cfg.get("followup_gap_min", 10)) or 0),
                last_piece_queued=_iso(state.get("followup_last_kick")))


def _autopilot(cfg, state, now):
    from datetime import datetime
    pause = state.get("pause_until")
    try:
        paused = bool(pause) and datetime.fromisoformat(pause).timestamp() > now
    except (TypeError, ValueError):
        paused = False
    today = time.strftime("%Y-%m-%d", time.gmtime())
    return dict(on=bool(cfg.get("enabled")), paused=paused,
                paused_until=_iso(datetime.fromisoformat(pause).timestamp()) if paused else None,
                nights_today=int(_num((state.get("nights_queued") or {}).get(today)) or 0),
                nights_per_day=int(_num(cfg.get("nights_per_day")) or 0),
                last_check=_iso(state.get("last_tick")))


def _gpu_busy(data):
    try:
        return bool((data / ".gpu.lock").read_text().strip())      # holder info only while held; never published
    except OSError:
        return None


def snapshot(jobs, cfg, state, data=DATA, now=None):
    """The whole public snapshot (a dict of allow-listed fields)."""
    now = time.time() if now is None else now
    jobs = [j for j in jobs if isinstance(j, dict)]
    running = [_job(j, now, data) for j in jobs if j.get("status") == "running"]
    queued = [j for j in jobs if j.get("status") == "queued"]
    ended = sorted((j for j in jobs if j.get("status") not in ("queued", "running")
                    and (_num(j.get("ended")) or 0) > now - RECENT_HOURS * 3600),
                   key=lambda j: -(_num(j.get("ended")) or 0))[:RECENT_MAX]
    day = [j for j in jobs if (_num(j.get("ended")) or 0) > now - 86400]
    snap = dict(
        schema=SCHEMA, updated=_iso(now),
        running=running,
        queued=dict(count=len(queued), next=[_job(j, now, data) for j in queued[:5]]),
        recent=[_job(j, now, data) for j in ended],
        last_24h=dict(done=sum(j.get("status") == "done" for j in day),
                      failed=sum(j.get("status") == "failed" for j in day)),
        followup=_followup(data, cfg, state),
        autopilot=_autopilot(cfg, state, now),
        gpu_busy=_gpu_busy(data),
        archive_slow=any(r.get("archive_slow") for r in running),
    )
    # one-line health for monitors: nothing stuck in a way we can see from here
    snap["ok"] = not snap["autopilot"]["paused"] and not any(
        (r.get("minutes") or 0) > 24 * 60 for r in running)
    return snap


# ------------------------------------------------------------------ the page
def _e(x):
    return html.escape("" if x is None else str(x))


def _when(iso):
    return f'<time datetime="{_e(iso)}">{_e(iso.replace("T", " ").replace("Z", " UTC"))}</time>' if iso else ""


def _bar(p):
    if not p or not p.get("total"):
        return ""
    pct = max(0, min(100, round(100 * p["done"] / p["total"])))
    return (f'<div class=bar><i style="width:{pct}%"></i></div>'
            f'<span class=small>{p["done"]} of {p["total"]} {_e(p.get("unit", ""))}</span>')


def _desc(j):
    out = _e(j["what"]) + (f" · night of {_e(j['night'])}" if j.get("night") else "")
    return out + (" <span class=mute>(autopilot)</span>" if j.get("automatic") else "")


def _mins(m):
    return "" if m is None else ("&lt;1" if m < 1 else str(m))


STATUS_WORDS = {"done": "done", "failed": "failed", "cancelled": "cancelled", "interrupted": "interrupted",
                "stopped (IRSA down)": "stopped (archive down)"}


def page(s):
    from .export import _page
    run = ""
    for j in s["running"]:
        step = _e(j.get("step") or "starting")
        unit = f" · part {j['unit']['done']} of {j['unit']['total']}" if j.get("unit") else ""
        slow = " · <span class=red>archive is slow right now</span>" if j.get("archive_slow") else ""
        mins = f"{_mins(j.get('minutes'))} min"
        run += (f"<div class=job><h3>{_desc(j)}</h3><p class=st>{step}{unit} · running {mins}{slow}</p>"
                f"{_bar(j.get('progress'))}</div>")
    run = run or "<p class=mute>Nothing is running right now.</p>"
    q = s["queued"]
    nxt = "".join(f"<li>{_desc(j)}</li>" for j in q["next"])
    queued = (f"<p>{q['count']} job{'s' if q['count'] != 1 else ''} waiting.</p>" + (f"<ol>{nxt}</ol>" if nxt else "")
              if q["count"] else "<p class=mute>No jobs waiting.</p>")
    rows = "".join(f"<tr><td>{_when(j['ended'])}</td><td>{_desc(j)}</td>"
                   f"<td class={'red' if j['status'] == 'failed' else ''}>{_e(STATUS_WORDS.get(j['status'], j['status']))}</td>"
                   f"<td class=r>{_mins(j.get('minutes'))}</td></tr>"
                   for j in s["recent"])
    recent = (f"<table><tr><th>Finished</th><th>What</th><th>Result</th><th class=r>Minutes</th></tr>{rows}</table>"
              if rows else "<p class=mute>Nothing finished in the last two days.</p>")
    f, a = s["followup"], s["autopilot"]
    ap = ("paused until " + _when(a["paused_until"]) if a["paused"] else ("on" if a["on"] else "off"))
    body = f"""<h1>Status</h1>
<p class=mute>What the search computer is doing. Updated {_when(s['updated'])}<span id=ago></span>.
The page refreshes itself; the copy on this server can be up to about 15 minutes behind.</p>
<p id=stale class=red hidden>This status is more than 30 minutes old: the computer may be off or the updates stopped.</p>
<h2>Running now</h2>{run}
<h2>Waiting</h2>{queued}
<h2>Follow-up of candidates</h2>
<div class=nums><div><b>{f['waiting']}</b>pieces waiting</div><div><b>{f['done']}</b>pieces done</div>
<div><b>{f['pieces_today']}</b>of {f['pieces_per_day']} today</div><div><b>{f['searches_in_progress']}</b>searches being followed up</div></div>
<p class='small mute' style='margin-top:14px'>Each candidate is checked on other nights, one small piece at a time, at least
{f['minutes_between_pieces']} minutes apart so the image archives are not overloaded.{f' {f["failed"]} piece(s) failed and wait for a look.' if f['failed'] else ''}</p>
<h2>Autopilot</h2>
<dl><dt>State</dt><dd>{ap}</dd><dt>Nights started today</dt><dd>{a['nights_today']} of {a['nights_per_day']}</dd>
<dt>Last check</dt><dd>{_when(a['last_check']) or '–'}</dd>
<dt>Graphics card</dt><dd>{'busy' if s['gpu_busy'] else ('idle' if s['gpu_busy'] is not None else '–')}</dd>
<dt>Last 24 hours</dt><dd>{s['last_24h']['done']} jobs done, {s['last_24h']['failed']} failed</dd></dl>
<h2>Recently finished</h2>{recent}
<p class='small mute'>Only progress is shown here. Positions and details of unconfirmed detections are never
published. Machine-readable: <a href="status.json">status.json</a>.</p>
<script>
(function(){{var t=Date.parse("{_e(s['updated'])}"),m=Math.round((Date.now()-t)/60000);
if(m>=0)document.getElementById("ago").textContent=" ("+(m<1?"just now":m+" min ago")+")";
if(m>30)document.getElementById("stale").hidden=false;
document.querySelectorAll("time").forEach(function(e){{var d=new Date(e.getAttribute("datetime"));
if(!isNaN(d))e.textContent=d.toLocaleString([],{{dateStyle:"medium",timeStyle:"short"}});}});
setTimeout(function(){{location.reload()}},120000);}})();
</script>"""
    css = ("<style>.job{padding:14px 0;border-top:1px solid #e5e5e5}.job h3{margin:0 0 2px}"
           ".bar{height:6px;background:#eee;border-radius:3px;max-width:420px;margin:6px 0 2px}"
           ".bar i{display:block;height:100%;background:#111;border-radius:3px}ol{padding-left:20px}</style>")
    return _page("Status", css + body, on="status")


def write(jobs, cfg, state, out=None, data=DATA, now=None):
    """Write status.json + status.html into the public site folder (only if export-site made it)."""
    from .export import MARKER
    out = Path(out) if out else data / "site"
    if not (out / MARKER).exists():
        return None
    s = snapshot(jobs, cfg, state, data=data, now=now)
    for name, text in (("status.json", json.dumps(s, indent=1)), ("status.html", page(s))):
        tmp = out / f".{name}.tmp"
        tmp.write_text(text)
        tmp.replace(out / name)
    return s
