"""Local web dashboard:  python -m hunt.dashboard   (served on 127.0.0.1:8890 via docker compose)

Read-only views of runs, candidates, logs, plans, coverage, GPU/IRSA/disk status, plus a job queue
that starts `python -m hunt ...` commands one at a time. Standard library only.

Security: the port is published on localhost only. Every API/file request needs the token
(JUPYTER_TOKEN from .env), given once as /?token=... and then kept in a SameSite=Strict cookie,
so other websites open in the same browser can't drive it. Host headers other than localhost
are refused (DNS rebinding). Jobs are argv lists for `python -m hunt` with a whitelisted
subcommand; nothing goes through a shell.
"""
import errno
import hmac
import json
import re
import math
import os
import shutil
import signal
import subprocess
import threading
import time
import urllib.parse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DATA = Path("/data")
RUNS = DATA / "runs"
PLANS = DATA / "plans"
JOBS = DATA / "jobs"
COVER_PNG = DATA / "coverage" / "coverage.png"
PORT = int(os.environ.get("DASHBOARD_PORT", "8890"))
TOKEN = os.environ.get("DASHBOARD_TOKEN") or os.environ.get("JUPYTER_TOKEN") or ""
ALLOWED_CMDS = {"orbit", "run", "revet", "plan", "batch", "ades", "decam-pointings", "decam-run", "decam-plan",
                "decam-batch", "link", "decam-recover", "mpc-check", "flags", "export-site", "ades-link",
                "cfht-index", "cfht-sequences", "decam-followup", "decam-autofollow", "followup-next", "followup-queue", "followup-recheck", "filter-check", "cfht-run", "colour-image", "photcal",
                "autopilot", "decam-multinight", "views", "decam-night", "decam-again"}
# Job kinds (BOINC-style, user 2026-12-14): what a job may wait on. "download" = may fetch images from an archive
# (slow: NOIRLab is tape-backed), "network" = small lookups only (JPL/MPC/catalogues), "local" = data on disk only.
JOB_KINDS = {
    "download": {"run", "batch", "plan", "decam-pointings", "decam-run", "decam-night", "decam-plan", "decam-batch", "decam-recover",
                 "decam-followup", "decam-autofollow", "followup-next", "filter-check", "cfht-index", "cfht-run", "colour-image",
                 "photcal", "ades", "ades-link"},
    "network": {"mpc-check", "revet", "autopilot", "followup-recheck"},
    "local": {"orbit", "link", "flags", "export-site", "cfht-sequences", "followup-queue",
              "decam-multinight", "views", "decam-again"},       # cached images only (it refuses to download)
}


def _job_env(j):
    """A job of the worker agent is told so: the agent holds the download permit for it (hunt/budget.py)."""
    from .worker import LABEL_TAG
    env = {k: v for k, v in os.environ.items() if k != "HUNT_WORKER_JOB"}
    env["PYTHONUNBUFFERED"] = "1"
    if (j.get("label") or "").startswith(LABEL_TAG):
        env["HUNT_WORKER_JOB"] = "1"
    return env


def job_kind(cmd):
    return next((k for k, cmds in JOB_KINDS.items() if cmd in cmds), "download")     # unknown: assume the slow kind


def pick_next(jobs):
    """The job a free lane should start: first-in-first-out, except that while another lane runs a download job,
    the first queued NON-download job goes first (the GPU works while the archive is slow). Two download jobs may
    still run side by side when nothing else waits (downloads serialise on the per-archive lock)."""
    queued = [j for j in jobs if j["status"] == "queued"]
    if not queued:
        return None
    # "start next" (dashboard button) moves a job to the front; among those, the first one pressed goes first
    queued = sorted(queued, key=lambda j: (0, j["front"]) if j.get("front") else (1, 0))
    busy = any(j["status"] == "running" and job_kind(j["cmd"]) == "download" for j in jobs)
    if busy:
        other = next((j for j in queued if job_kind(j["cmd"]) != "download"), None)
        if other is not None:
            return other
    return queued[0]


ALLOWED_HOSTS = {"localhost", "127.0.0.1", "[::1]"}
IRSA_PROBE_URL = ("https://irsa.ipac.caltech.edu/ibe/search/ztf/products/sci?WHERE=field=626%20AND%20ccdid=2"
                  "%20AND%20qid=1%20AND%20obsjd%20BETWEEN%202459293.5%20AND%202459293.6&ct=csv&COLUMNS=obsjd")
IRSA_MIN_INTERVAL = 60          # s between manual probes (one tiny request each)
CTYPES = {".png": "image/png", ".gif": "image/gif", ".html": "text/html; charset=utf-8", ".json": "application/json",
          ".csv": "text/plain; charset=utf-8", ".ecsv": "text/plain; charset=utf-8",
          ".psv": "text/plain; charset=utf-8", ".txt": "text/plain; charset=utf-8",
          ".log": "text/plain; charset=utf-8", ".yaml": "text/plain; charset=utf-8"}


# ------------------------------------------------------------------ helpers
def clean(o):
    """JSON-safe: numpy scalars -> python, NaN/inf -> None, masked -> None."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if hasattr(o, "item") and not isinstance(o, (str, bytes)):
        try:
            o = o.item()
        except (ValueError, AttributeError):
            return str(o)
    if isinstance(o, float) and not math.isfinite(o):
        return None
    if isinstance(o, (str, int, float, bool)) or o is None:
        return o
    if type(o).__name__ in ("MaskedConstant",):
        return None
    return str(o)


def read_table(path):
    """(rows, meta) of a table file, parsed only when the file changed. The rows are copies: callers may add to them."""
    from .tablecache import cached
    rows, meta = cached(path, "rows", _parse_table)
    return [dict(r) for r in rows], dict(meta)


def _parse_table(path):
    from astropy.table import Table
    t = Table.read(path)
    rows = []
    for r in t:
        d = {}
        for c in t.colnames:
            v = r[c]
            d[c] = None if (hasattr(v, "mask") and bool(v.mask)) or v is None else v
        rows.append(d)
    return clean(rows), dict(t.meta)


def safe_path(rel):
    p = (DATA / rel.lstrip("/")).resolve()
    if p != DATA and DATA not in p.parents:
        raise PermissionError(rel)
    return p


def tail(path, offset):
    p = safe_path(path)
    if not p.exists():
        return dict(text="", offset=0, exists=False)
    size = p.stat().st_size
    if offset < 0 or offset > size:       # first request (or file was rewritten shorter)
        offset = max(0, size - 65536)
    with open(p, "rb") as f:
        f.seek(offset)
        data = f.read(size - offset)
    return dict(text=data.decode("utf-8", "replace"), offset=size, exists=True, mtime=p.stat().st_mtime)


# ------------------------------------------------------------------ status
_irsa = dict(checked=None, ok=None, detail="not checked yet")
_irsa_lock = threading.Lock()


def irsa_probe(force=False):
    import requests
    with _irsa_lock:
        if _irsa["checked"] and (not force or time.time() - _irsa["checked"] < IRSA_MIN_INTERVAL):
            return dict(_irsa)
        t0 = time.time()
        try:
            r = requests.get(IRSA_PROBE_URL, timeout=30, headers={"User-Agent": "asteroid-hunt/0.1 (python-requests)"})
            body = r.text[:400]
            ok = r.status_code == 200 and "obsjd" in body and "UsageFault" not in body
            detail = f"HTTP {r.status_code} in {time.time() - t0:.1f} s" + ("" if ok else f": {body[:160]!r}")
        except Exception as e:  # timeout, DNS, ...
            ok, detail = False, f"{type(e).__name__} after {time.time() - t0:.0f} s"
        _irsa.update(checked=time.time(), ok=ok, detail=detail)
        return dict(_irsa)


def gpu_status():
    from .gpulock import holder
    out = dict(holder=holder())
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,"
                            "power.draw,clocks.sm", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10).stdout.strip().split(", ")
        keys = ["name", "util", "mem_used", "mem_total", "temp", "power", "clock"]
        out.update(dict(zip(keys, q)))
    except Exception as e:
        out["error"] = repr(e)
    return out


def folder_sizes():
    """Bytes per data folder. Walks every file (hundreds of thousands), so only now and then: see disk_cached."""
    sizes = {}
    for d in ("ztf", "runs", "pilot", "plans", "jobs"):
        p = DATA / d
        if p.exists():
            try:
                r = subprocess.run(["du", "-sb", str(p)], capture_output=True, text=True, timeout=600)
                sizes[d] = int(r.stdout.split()[0]) if r.stdout else None
            except (OSError, ValueError, subprocess.SubprocessError):
                sizes[d] = None
    return sizes


FOLDER_SIZES_S = 3600           # the free space is always current; the sizes per folder are at most this old
_disk_cache = dict(t=0, v={})
_disk_lock = threading.Lock()


def disk_cached():
    """Free space now, plus the folder sizes counted at most once an hour in the background (no page waits for it)."""
    def count():
        _disk_cache["v"] = folder_sizes()
    with _disk_lock:
        if time.time() - _disk_cache["t"] > FOLDER_SIZES_S:
            _disk_cache["t"] = time.time()
            threading.Thread(target=count, daemon=True).start()
    u = shutil.disk_usage(DATA)
    return dict(total=u.total, free=u.free, used=u.used, dirs=dict(_disk_cache["v"]))


class Shared:
    """One answer for requests that come in together (several tabs, or a page that asks again while the first answer
    is still being made): one thread works, the others wait and get the same answer. An answer is used for at most
    max_age s, and never after reset() (every button press), so a page always shows what was just clicked."""

    def __init__(self, make, max_age):
        self.make, self.max_age = make, max_age
        self.lock, self.version, self.hit = threading.Lock(), 0, None

    def reset(self):
        self.version += 1

    def get(self):
        with self.lock:
            if self.hit and self.hit[0] == self.version and time.time() - self.hit[1] < self.max_age:
                return self.hit[2]
            version = self.version          # before the work: a click meanwhile makes this answer old
            value = self.make()
            self.hit = (version, time.time(), value)
            return value


# ------------------------------------------------------------------ runs
def run_state(d):
    log = d / "log.txt"
    rj = d / "run.json"
    rv = d / "revet_log.txt"
    now = time.time()
    newest_log = max((p.stat().st_mtime for p in (log, rv) if p.exists()), default=0)
    if rj.exists() and rj.stat().st_mtime >= newest_log - 5:
        return "done"
    if newest_log and now - newest_log < 180:
        return "running"
    return "incomplete" if not rj.exists() else "done"


def list_runs():
    out = []
    if not RUNS.exists():
        return out
    for d in sorted(RUNS.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not d.is_dir():
            continue
        info = {}
        if (d / "run.json").exists():
            try:
                info = json.loads((d / "run.json").read_text())
            except ValueError:
                pass
        s = info.get("settings", {})
        notes = _notes(d)
        # when the search ran: recorded since 2026-12-13; older runs: when the search results were saved
        ran = info.get("finished")
        if ran is None:
            for f in ("search_results.npz", "candidates.ecsv", "run.json"):
                if (d / f).exists():
                    ran = (d / f).stat().st_mtime
                    break
        out.append(dict(name=d.name, state=run_state(d), mtime=d.stat().st_mtime, ran=ran, mode=info.get("mode"),
                        survey=info.get("survey", "ztf" if info else None), night=info.get("night"),
                        ccdnum=info.get("ccdnum"), ra=info.get("ra"), dec=info.get("dec"),
                        field=info.get("field"), ccd=info.get("ccd"), qid=info.get("qid"),
                        filter=info.get("filter"), epochs=info.get("epochs"),
                        maglim=info.get("maglim_median"), n_pass=info.get("n_pass"),
                        known_recovered=info.get("known_recovered"), known_missed=info.get("known_missed"),
                        known_check_ok=info.get("known_check_ok"),
                        kind="calibration" if (s.get("inject") or s.get("scramble")) else "search",
                        total_s=(info.get("timing_s") or {}).get("total"), n_notes=len(notes),
                        archived=(d / "ARCHIVED").exists(), archive_reason=archive_reason(d),
                        revetable=(d / "search_results.npz").exists(),
                        flags=[dict(level=f.get("level"), code=f.get("code"), msg=f.get("msg")) for f in info.get("flags", [])]))
    return clean(out)


def write_json(path, obj):
    """All or nothing: a stop or a full disk halfway leaves the old file as it was."""
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(path)


def _notes(d):
    p = d / "notes.json"
    try:
        return json.loads(p.read_text()) if p.exists() else {}
    except ValueError:
        return {}


def _track(d, cid):
    """Pixel position of a lead in every image of its search (N, 2), None when it was not kept."""
    import numpy as np
    try:
        return np.loadtxt(d / "cands" / f"{int(cid):04d}_astrometry.csv", delimiter=",", skiprows=1, usecols=(3, 4), ndmin=2)
    except (OSError, ValueError, IndexError):
        return None


def run_detail(name):
    d = safe_path(f"runs/{name}")
    if not d.is_dir():
        raise FileNotFoundError(name)
    info = json.loads((d / "run.json").read_text()) if (d / "run.json").exists() else {}
    cands = read_table(d / "candidates.ecsv")[0] if (d / "candidates.ecsv").exists() else []
    from .names import copies
    double = copies([(c["id"], c.get("known") or "", c.get("status"), c.get("lh") or 0) for c in cands],
                    lambda cid: _track(d, cid))
    for c in cands:
        c["png"] = (d / "cands" / f"{c['id']:04d}.png").exists()
        c["copy_of"] = double.get(c["id"])
    known = read_table(d / "known_objects.ecsv")[0] if (d / "known_objects.ecsv").exists() else []
    inj = read_table(d / "injection.ecsv")[0] if (d / "injection.ecsv").exists() else []
    n_img = 0
    if (d / "images.ecsv").exists():
        n_img = sum(1 for ln in (d / "images.ecsv").read_text().splitlines() if ln and not ln.startswith("#")) - 1
    ades = sorted(str(p.relative_to(DATA)) for p in (d / "ades").glob("*")) if (d / "ades").exists() else []
    from .export import _followups
    recovery = []
    for looks in _followups(d, leads_only=False, dashboard=True).values():
        for look in looks:
            row = {k: None if getattr(v, "mask", False) else v for k, v in look["measurement"].items()}
            row.update({k: look[k] for k in ("night", "filter", "verdict", "snr", "same_as")})
            row["png"] = str(look["png"].relative_to(DATA)) if look["png"] else ""
            recovery.append(clean(row))
    links = []
    lf = DATA / "links" / "links.ecsv"
    if lf.exists():
        lt = read_table(lf)[0]
        mine = {r["link"] for r in lt if r.get("run") == name}
        links = [r for r in lt if r.get("link") in mine]
    views = {}
    if (d / "views" / "index.json").exists():      # pictures of what the search saw (private: never on the site)
        try:
            views = json.loads((d / "views" / "index.json").read_text())
        except ValueError:
            views = {}
    ran = info.get("finished") or next(((d / f).stat().st_mtime for f in ("search_results.npz", "candidates.ecsv")
                                         if (d / f).exists()), None)
    return clean(dict(name=name, state=run_state(d), info=info, ran=ran, candidates=cands, known=known, injection=inj,
                      recovery=recovery, links=links, views=views,
                      n_images=n_img, notes=_notes(d), ades=ades, has_index=(d / "index.html").exists(),
                      revetable=(d / "search_results.npz").exists(), archived=(d / "ARCHIVED").exists(),
                      archive_reason=archive_reason(d), has_revet_log=(d / "revet_log.txt").exists()))


_notes_lock = threading.Lock()


def save_note(name, cid, label, text, again=False):
    """again: the mark was looked at a second time (Review page, Second look), so it is not offered there once more."""
    d = safe_path(f"runs/{name}")
    if not d.is_dir():
        raise FileNotFoundError(name)
    if label not in ("", "interesting", "artefact", "known", "follow-up", "reported", "keep", "unsure"):
        raise ValueError("bad label")
    with _notes_lock:
        n = _notes(d)
        if not n and (d / "notes.json").exists() and (d / "notes.json").read_text().strip() != "{}":
            raise ValueError("the marks of this search can't be read (notes.json is damaged); nothing was changed, so "
                             "the old marks can still be saved from that file")
        if not label and not text:
            n.pop(str(cid), None)
        else:
            n[str(cid)] = dict(label=label, text=str(text)[:2000], time=time.time(), **(dict(again=True) if again else {}))
        write_json(d / "notes.json", n)
    return n


_helpers = dict(t=0.0, v=None)


def helpers_cached(max_age=60):
    """Work server (NAS) state for the Overview: each helper machine's last check-in and the shared list of search
    units by status. Names and times only (no addresses, no tokens); None when no work server is configured."""
    if time.time() - _helpers["t"] < max_age:
        return _helpers["v"]
    v = None
    try:
        cfg = json.loads((DATA / "autopilot" / "config.json").read_text()).get("workserver") or {}
        if cfg.get("url") and cfg.get("admin_token"):
            from .collect import _post
            s = _post(cfg, "summary", {}, timeout=5)
            v = dict(ok=True, feed=bool(cfg.get("feed")), units=s.get("units") or {},
                     workers=[dict(name=str(w["name"]), seen=w.get("seen")) for w in s.get("workers") or []])
    except Exception as e:
        v = dict(ok=False, error=type(e).__name__)
    _helpers.update(t=time.time(), v=v)
    return v


def eye_review(limit=200, pile="", weak=False):
    """Leads still to look at by eye (user, 2026-12-16; dashboard Review page): unknown leads (PASS/UNCHECKED, no known
    match) of non-archived runs (no test searches, user, 2026-12-22) that have a picture and no label yet; newest night first, strongest first. Positions
    are not sent (the page only shows the picture and a few numbers). What the checker calls likely junk comes last
    (user, 2026-12-29, hunt/leadsort.py): all of it stays in the list.
    pile "unsure": the leads marked "can't tell" instead (user, 2026-12-22). That mark only takes a lead off the list:
    it still counts for the site, the follow-up and the links, and never as an example of real or junk.
    pile "second": junk and keep marks that the checker or an asteroid's name contradicts (user, 2026-12-31,
    leadsort.second_look), until they are marked again there. Marks from before the run's last search are left out: that
    search may have renumbered its leads. weak: also the junk marks that the checker only doubts a little.
    A junk mark on a weaker copy of an asteroid that the same search also found better (names.copies) is right: those are
    only listed in `copies` (user, 2027-01-01)."""
    from . import leadsort
    from .names import copies
    from .tablecache import table
    todo, n, n_unsure, items, doubles = [], 0, 0, [], []
    for d in sorted(RUNS.iterdir(), key=lambda p: p.name):
        f = d / "candidates.ecsv"
        if not f.exists() or (d / "ARCHIVED").exists():
            continue
        try:
            info = json.loads((d / "run.json").read_text())
            t = table(f)
        except Exception:
            continue
        s = info.get("settings") or {}
        if s.get("inject") or s.get("scramble"):    # test search: planted fakes / shuffled times, nothing to review
            continue
        nts = _notes(d)
        labelled = {k for k, v in nts.items() if isinstance(v, dict) and v.get("label")}
        known = (lambda r: str(r["known"]).strip() not in ("", "--", "None", "0", "0.0", "nan")) \
            if "known" in t.colnames else (lambda r: False)
        searched = float(info.get("finished") or f.stat().st_mtime)
        double = copies([(r["id"], r["known"], r["status"], r["lh"]) for r in t if known(r)], lambda cid, d=d: _track(d, cid),
                        {int(k) for k, v in nts.items() if isinstance(v, dict) and v.get("label") == "artefact"}) \
            if pile == "second" else {}
        for r in t:
            cid = int(r["id"])
            note = nts.get(str(cid)) if isinstance(nts.get(str(cid)), dict) else {}
            mark, named = note.get("label"), known(r)
            unsure = mark == "unsure"
            if pile == "second":
                if mark not in ("artefact", "keep") or note.get("again") or float(note.get("time") or 0) < searched:
                    continue
                named = named and mark == "artefact"          # a keep mark on a known asteroid: nothing wrong
                if not named and (str(r["status"]) not in ("PASS", "UNCHECKED") or known(r)):
                    continue
            elif str(r["status"]) not in ("PASS", "UNCHECKED") or named or not (unsure or str(cid) not in labelled):
                continue
            if not (d / "cands" / f"{cid:04d}.png").exists():
                continue
            n_unsure += unsure
            if pile != "second" and unsure != (pile == "unsure"):
                continue
            n += 1
            if cid in double:
                doubles.append(dict(run=d.name, id=cid, of=double[cid], night=str(info.get("night", "")),
                                    ccd=info.get("ccdnum"), named=str(r["known"])))
                continue
            if pile != "unsure" and leadsort.applies(info, t.colnames):
                items.append((d.name, cid, d / "cands" / f"{cid:04d}.png", f.stat().st_mtime_ns,
                              leadsort.numbers(r, t.colnames, info)))
            todo.append(dict(run=d.name, id=cid, night=str(info.get("night", "")), ccd=info.get("ccdnum"),
                             mode=info.get("mode"), lh=float(r["lh"]),
                             mag=float(r["mag"]) if "mag" in t.colnames else None,
                             rate=float(r["rate_arcsec_h"]) if "rate_arcsec_h" in t.colnames else None,
                             text=str(note.get("text") or ""),                          # kept when marking
                             **(dict(mark=mark, named=str(r["known"]) if named else "") if pile == "second" else {})))
    todo.sort(key=lambda x: (x["night"], x["lh"]), reverse=True)
    if pile == "second":
        marks = n
        todo, hints, error = leadsort.second_look(todo, items, weak)
        return clean(dict(total=len(todo), marks=marks, hints=hints, copies=doubles, order=dict(error=error), leads=todo[:limit]))
    order = None if pile else leadsort.sort(todo, items)
    todo = todo[:limit]
    from . import filtercheck
    looks = {}                 # other colour filters of the same night (hunt/filtercheck.py): information only
    for x in todo:
        if x["run"] not in looks:
            try:
                looks[x["run"]] = filtercheck.words(x["run"])
            except Exception:                  # a table that is being written right now: shown next time
                looks[x["run"]] = {}
        x["filters"] = looks[x["run"]].get(x["id"])
    return clean(dict(total=n, unsure=n_unsure, order=order, leads=todo))


def archive_reason(d):
    """Reason stored in a run's ARCHIVED marker ('archived <time> (<reason>)' or free text), None if not archived."""
    f = d / "ARCHIVED"
    if not f.exists():
        return None
    t = f.read_text(errors="replace").strip()
    m = re.match(r"^archived \S+(?: \((.*)\))?$", t, re.S)
    return (m.group(1) or "") if m else t


def set_archived(name, archived, reason=""):
    """Archived runs stay on disk but leave the review queue and the default run lists."""
    d = safe_path(f"runs/{name}")
    if not d.is_dir():
        raise FileNotFoundError(name)
    f = d / "ARCHIVED"
    reason = " ".join(str(reason or "").split())[:300]
    if archived:
        f.write_text(f"archived {datetime.now().isoformat(timespec='seconds')}" + (f" ({reason})" if reason else "") + "\n")
    elif f.exists():
        f.unlink()
    return dict(name=name, archived=archived, archive_reason=reason if archived else None)


SUBMITTED = DATA / "submitted.json"     # candidates the user has reported to the MPC: {"run#id": "note"}


def needs_you():
    """The only things that need the user: unknown objects seen on several nights, not yet reported.
    (Single-night candidates and sanity checks are information, not to-dos.)"""
    lf = DATA / "links" / "links.ecsv"
    if not lf.exists():
        return dict(links=[], submitted=[], on_hold=[], identified=[])
    try:
        sub = json.loads(SUBMITTED.read_text()) if SUBMITTED.exists() else {}
    except Exception:
        sub = {}
    from .tablecache import table as shared_table
    from .provenance import link_conflict, link_identity, IDENTIFIED, UNKNOWN
    table = shared_table(lf)
    rows = read_table(lf)[0]
    out, done, hold, ident_now = [], [], [], []
    held = _held()
    for lid in sorted({r["link"] for r in rows}):
        g = [r for r in rows if r["link"] == lid]
        if any(str(r.get("known") or "").strip() not in ("", "--", "None") for r in g):
            continue
        keys = [f"{r['run']}#{r['id']}" for r in g]
        from .marks import junk_members
        jm = set(junk_members(keys, DATA / "runs"))
        item = dict(link=lid, nights=g[0]["n_nights"], members=[dict(run=r["run"], id=r["id"], night=r["night"],
                    status=r["status"], mag=r["mag"], junk=f"{r['run']}#{r['id']}" in jm) for r in g])
        if any(k in sub for k in keys):
            item["note"] = next(sub[k] for k in keys if k in sub)
            done.append(item)
        elif "REPORTED" in {r["status"] for r in g} or not any(r["status"] in ("PASS", "UNCHECKED") for r in g):
            continue                      # already reported by someone else
        else:
            # links.ecsv keeps the identity at link time: a member identified since (mpc-check) is not an
            # unknown object any more, so it is listed apart with what it is now (2026-12-22)
            ident, why = link_identity(DATA / "runs", keys)
            if why:
                from .names import parse_member
                item["identity"] = "; ".join(f"#{parse_member(k)[1]}: {', '.join(v)}" for k, v in why.items())
            if ident == IDENTIFIED:
                ident_now.append(item)
                continue
            item["conflict"] = ident == UNKNOWN or link_conflict(DATA / "runs", table[table["link"] == lid])
            item["key"] = hold_key(keys)
            if item["key"] in held:       # put on hold by the user: listed apart, back when the link changes
                item["hold"] = held[item["key"]]
                hold.append(item)
            else:
                out.append(item)
    return dict(links=out, submitted=done, on_hold=hold, identified=ident_now)


ON_HOLD = DATA / "on_hold.json"        # "Needs you" items the user put aside: {key: {"reason", "since"}} (2026-12-15)


def hold_key(keys):
    """One link = its members; a new night or member gives a new key, so the item comes back by itself."""
    return "+".join(sorted(keys))


def _held():
    try:
        return json.loads(ON_HOLD.read_text()) if ON_HOLD.exists() else {}
    except Exception:
        return {}


def set_hold(keys, on, reason=""):
    if not isinstance(keys, list) or not keys or not all(isinstance(k, str) and 0 < len(k) < 2000 for k in keys):
        raise ValueError("keys must be a list of item keys")
    h = _held()
    for k in keys:
        if on:
            h[k] = dict(reason=str(reason or "on hold")[:200], since=time.time())
        else:
            h.pop(k, None)
    tmp = ON_HOLD.with_suffix(".tmp")
    tmp.write_text(json.dumps(h, indent=1))
    tmp.replace(ON_HOLD)
    return dict(on_hold=len(h))


def review_queue(runs=None):
    """PASS/UNCHECKED candidates of search runs that have no note yet."""
    out = []
    for r in list_runs() if runs is None else runs:
        if r["kind"] != "search" or r["state"] != "done" or not r.get("n_pass") or r["archived"]:
            continue
        d = RUNS / r["name"]
        notes = _notes(d)
        try:
            rows, _ = read_table(d / "candidates.ecsv")
        except Exception:
            continue
        for c in rows:
            if c.get("status") in ("PASS", "UNCHECKED") and str(c["id"]) not in notes:
                out.append(dict(run=r["name"], id=c["id"], status=c["status"], lh=c.get("lh"), mag=c.get("mag")))
    return out


# ------------------------------------------------------------------ plans / coverage
def list_plans():
    out = []
    if not PLANS.exists():
        return out
    for p in sorted(PLANS.glob("*.ecsv"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            rows, meta = read_table(p)
        except Exception as e:
            out.append(dict(name=p.name, error=repr(e)))
            continue
        done = p.with_suffix(".done").read_text().split() if p.with_suffix(".done").exists() else []
        failed = [ln.split("\t", 1) for ln in p.with_suffix(".failed").read_text().splitlines()] \
            if p.with_suffix(".failed").exists() else []
        out.append(dict(name=p.name, path=str(p), units=len(rows), done=len(done), failed=len(failed),
                        failed_list=failed[-20:], meta=clean(meta), top=rows[:30], mtime=p.stat().st_mtime))
    return clean(out)


_cov_lock = threading.Lock()


def coverage_png():
    from . import coverage
    led = coverage.LEDGER
    with _cov_lock:
        if not COVER_PNG.exists() or (led.exists() and led.stat().st_mtime > COVER_PNG.stat().st_mtime):
            COVER_PNG.parent.mkdir(parents=True, exist_ok=True)
            coverage.sky_map(str(COVER_PNG))
    return COVER_PNG


def coverage_summary():
    from . import coverage
    led = coverage.load()
    if led is None:
        return dict(units=0, quadrants=0, deg2=0, calibration=0)
    s = led[led["kind"] == "search"]
    q = len(set(zip(s["field"], s["ccd"], s["qid"])))
    return dict(units=len(s), quadrants=q, deg2=round(0.75 * q, 1), calibration=len(led) - len(s))


# ------------------------------------------------------------------ jobs
class Jobs:
    """Persistent queue (FIFO, but see pick_next: job kinds); up to MAX_PARALLEL `python -m hunt ...` processes at a time.

    Running side by side is safe because the heavy parts serialise themselves: searches/recoveries/ADES take
    the GPU lock (so only one stack is ever in memory), and downloads take a per-archive lock (hunt/locks.py),
    so each archive still sees at most our usual few connections. In practice one job downloads while the
    other computes."""
    MAX_PARALLEL = 2
    FULL_DISK_S = 60                               # disk full: wait this long, then try again

    def __init__(self):
        JOBS.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.procs = {}                            # job id -> Popen
        for j in self.all():                       # dashboard restarted: running jobs died with it
            if j["status"] == "running":
                j.update(status="interrupted", ended=time.time())
                self._save(j)
        self.wake = threading.Event()
        for _ in range(self.MAX_PARALLEL):
            threading.Thread(target=self._worker, daemon=True).start()

    def _save(self, j):
        write_json(JOBS / f"{j['id']}.json", j)

    def _save_until(self, j):
        """Save how a job ended; when that fails (disk full), again every FULL_DISK_S. Only this lane waits."""
        while True:
            try:
                with self.lock:
                    self._save(j)
                    self.procs.pop(j["id"], None)
                return
            except OSError as e:
                print(f"job {j['id']}: could not save its state ({e!r}); trying again", flush=True)
                time.sleep(self.FULL_DISK_S)

    def all(self):
        out = []
        for p in sorted(JOBS.glob("*.json")):
            try:
                j = json.loads(p.read_text())
                j.setdefault("kind", job_kind(j.get("cmd", "")))     # jobs from before the kinds existed
                out.append(j)
            except ValueError:
                pass
        return out

    def get(self, jid):
        p = JOBS / f"{jid}.json"
        if not p.exists() or "/" in jid:
            raise FileNotFoundError(jid)
        return json.loads(p.read_text())

    def submit(self, cmd, args, label=""):
        if cmd not in ALLOWED_CMDS:
            raise ValueError(f"command must be one of {sorted(ALLOWED_CMDS)}")
        if not isinstance(args, list) or len(args) > 80 or \
                any(not isinstance(a, str) or len(a) > 300 or "\x00" in a for a in args):
            raise ValueError("bad arguments")
        with self.lock:
            jid = datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
            while (JOBS / f"{jid}.json").exists():
                time.sleep(0.002)
                jid = datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
            j = dict(id=jid, cmd=cmd, args=args, label=label[:200], kind=job_kind(cmd), status="queued",
                     created=time.time(),
                     started=None, ended=None, rc=None, log=f"jobs/{jid}.log")
            self._save(j)
        self.wake.set()
        return j

    def cancel(self, jid):
        with self.lock:
            j = self.get(jid)
            if j["status"] == "queued":
                j.update(status="cancelled", ended=time.time())
                self._save(j)
            elif j["status"] == "running" and jid in self.procs:
                os.killpg(self.procs[jid].pid, signal.SIGTERM)
                j["cancel_requested"] = True
                self._save(j)
            return j

    def front(self, jid):
        """Dashboard "start next": the job goes before the other queued jobs (still at most MAX_PARALLEL at a time,
        and while a download job runs a waiting local job still goes first, see pick_next)."""
        with self.lock:
            j = self.get(jid)
            if j["status"] != "queued":
                raise ValueError(f"job {jid} is {j['status']}, not queued")
            j["front"] = time.time()
            self._save(j)
        self.wake.set()
        return j

    def again(self, jid):
        """Dashboard "Try again": the same command as a new job. A job of the work server becomes an ordinary one: the
        worker agent holds no download permit for it, so it has to ask for its own (hunt/budget.py)."""
        from .worker import LABEL_TAG
        j = self.get(jid)
        if j["status"] not in ("failed", "interrupted", "cancelled"):
            raise ValueError(f"job {jid} is {j['status']}: nothing to try again")
        return self.submit(j["cmd"], j["args"], (j.get("label") or "").removeprefix(LABEL_TAG).strip())

    def _start(self, j):
        """Start a queued job. Returns (process, its log file)."""
        j.update(status="running", started=time.time())
        self._save(j)
        logf = open(DATA / j["log"], "ab")
        try:
            argv = ["python", "-m", "hunt", j["cmd"], *j["args"]]
            logf.write(f"$ {' '.join(argv)}\n".encode())
            logf.flush()
            proc = subprocess.Popen(argv, cwd="/work", stdout=logf, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, start_new_session=True, env=_job_env(j))
        except BaseException:
            try:
                logf.close()
            except OSError:
                pass
            raise
        self.procs[j["id"]] = proc
        return proc, logf

    def _worker(self):
        while True:
            try:
                started = self._lane_step()
            except Exception as e:             # whatever it is: a lane that dies takes no job ever again
                print(f"job queue: {e!r}", flush=True)
                time.sleep(self.FULL_DISK_S)
                continue
            if not started:
                self.wake.wait(5)
                self.wake.clear()

    def _lane_step(self):
        """Run the next job to its end. False when nothing waits."""
        error = None
        with self.lock:
            nxt = pick_next(self.all())
            if nxt is None:
                return False
            try:
                proc, logf = self._start(nxt)
            except Exception as e:
                error = e
        if error is not None:
            if getattr(error, "errno", None) in (errno.ENOSPC, errno.EDQUOT):     # not the job's fault: it waits
                print(f"job {nxt['id']} can't start, the disk is full; trying again", flush=True)
                self._save_until(dict(nxt, status="queued", started=None))
                time.sleep(self.FULL_DISK_S)
            else:
                self._save_until(dict(nxt, status="failed", ended=time.time(), error=f"could not start: {error!r}"[:300]))
            return True
        rc = proc.wait()
        try:
            logf.close()
        except OSError:
            pass
        j = self.get(nxt["id"])
        status = "cancelled" if j.get("cancel_requested") else ("done" if rc == 0 else "failed")
        if rc == 3 and j["cmd"] == "batch":
            status = "stopped (IRSA down)"
        self._save_until(dict(j, status=status, rc=rc, ended=time.time()))
        return True


JOBQ = None


# ------------------------------------------------------------------ automation (autopilot + follow-up queue)
AUTOPILOT_SHOWN = ("enabled", "nights_per_day", "followup_gap_min", "followup_items_per_day", "followup_chain_min")   # never the ntfy token


def gpu_state():
    """'Pause GPU' (this machine): no new GPU work, the search in progress finishes; also read by the worker agent,
    which then takes no new work from the work server."""
    from .gpulock import holder, paused
    p = paused()
    h = holder() or {}
    return dict(paused=bool(p is not None), until=(p or {}).get("until"), busy=h.get("what"))


def automation():
    """What the autopilot and the follow-up worker are doing (read-only)."""
    from . import autopilot as A, budget, fuqueue as Q, idcheck
    cfg = A.config()
    st = A._load(A.STATE, {})
    today = time.strftime("%Y-%m-%d", time.gmtime())
    pause = budget.pause_until(st)
    try:
        paused = bool(pause) and datetime.now().astimezone() < datetime.fromisoformat(pause)
    except ValueError:
        paused = False
    q = json.loads(Q.QUEUE.read_text()) if Q.QUEUE.exists() else {"items": [], "runs": {}}
    items = q.get("items", [])
    counts = {}
    for i in items:
        counts[i["status"]] = counts.get(i["status"], 0) + 1
    shown = [i for i in items if i["status"] != "done"] + [i for i in items if i["status"] == "done"][-20:]
    fields = ("key", "type", "run", "stage", "night", "filter", "ccd", "ids", "status", "attempts", "error",
              "last_error", "note", "round", "added", "started", "ended")
    gap = 60 * cfg.get("followup_gap_min", 10)
    return dict(
        autopilot=dict({k: cfg.get(k) for k in AUTOPILOT_SHOWN}, paused=paused, pause_until=pause if paused else None,
                       nights_today=st.get("nights_queued", {}).get(today, 0), last_tick=st.get("last_tick")),
        exam=st.get("exam"),               # new nights for the junk checker's exam (hunt/newnights.py)
        idcheck=idcheck.shown(),           # leads still to compare with the known asteroids (hunt/idcheck.py)
        followup=dict(counts=counts, items=[dict({k: i.get(k) for k in fields if k in i}, current=Q._current(q, i))
                                            for i in shown],
                      runs={r: v.get("state") for r, v in q.get("runs", {}).items()},
                      failed_by_run={r: n for r in q.get("runs", {}) if (n := Q.failed_pieces(q, r))},
                      items_today=st.get("followup_items", {}).get(today, 0),
                      last_kick=st.get("followup_last_kick"),
                      next_allowed=(st.get("followup_last_kick") or 0) + gap))


def automation_action(action, body):
    """Dashboard buttons. Each one does one small thing; nothing here talks to an archive itself."""
    from . import autopilot as A, fuqueue as Q
    from datetime import timedelta, timezone
    if action == "tick":                      # the hourly check, now (as a normal job, so it shows in Jobs)
        return dict(job=JOBQ.submit("autopilot", ["tick"], "[autopilot] check started by hand"))
    if action in ("pause", "resume", "next"):
        with A._StateLock():
            st = A._load(A.STATE, {})
            if action == "pause":
                hours = float(body.get("hours", 24))
                if not 0 < hours <= 24 * 14:
                    raise ValueError("hours must be between 0 and 336")
                st["pause_until"] = (datetime.now(timezone.utc) + timedelta(hours=hours)).isoformat()
                msg = f"paused for {hours:g} h"
            elif action == "resume":
                st.pop("pause_until", None)
                from . import budget
                msg = "resumed" if budget.clear_outage() else \
                    "resumed here, but the work server can't be reached: it may still hold back downloads"
            else:
                msg = Q.kick(A.config(), st, JOBQ.all(),
                             lambda c, a, l: JOBQ.submit(c, a, f"[autopilot] {l}"), log=lambda *a: None, force=True)
            A._save(A.STATE, st)
        return dict(message=msg)
    if action == "retry":
        Q.retry(str(body["key"]), log=lambda *a: None)
        return dict(message=f"item {body['key']} is back in the queue")
    raise FileNotFoundError(action)


def reports():
    """ADES drafts (combined multi-night ones in ades_drafts/, single-night ones in runs/*/ades/), their orbits,
    and the MPC status of what was submitted. Read-only."""
    from . import submissions
    subs = submissions.summary()
    sent = {s["trksub"]: s for s in subs["submissions"]}
    drafts = []
    for p in sorted((DATA / "ades_drafts").glob("*.psv"), key=lambda p: -p.stat().st_mtime):
        orbit = p.parent / f"{p.stem}.orbit.txt"
        mem = p.parent / f"{p.stem}.members.json"
        tsub = p.stem.split("_")[0]
        drafts.append(dict(name=p.name, kind="multi-night", trksub=tsub, psv=p.read_text(), mtime=p.stat().st_mtime,
                           orbit=orbit.read_text() if orbit.exists() else "",
                           members=json.loads(mem.read_text()) if mem.exists() else [],
                           submitted=tsub in sent))
    for p in sorted(RUNS.glob("*/ades/*.psv"), key=lambda p: -p.stat().st_mtime):
        tsub = p.stem.split("_")[1] if "_" in p.stem else p.stem
        drafts.append(dict(name=f"{p.parent.parent.name}/{p.name}", kind="single night", trksub=tsub,
                           psv=p.read_text(), mtime=p.stat().st_mtime, orbit="", members=[], submitted=tsub in sent))
    return dict(drafts=drafts, **subs)


# ------------------------------------------------------------------ HTTP
def with_about(job):
    """A copy of a job with plain-language words (hunt/jobwords.py) for the dashboard. A follow-up piece only says
    what it does in its first log lines, so those are read (2 KB) for that command only."""
    from . import jobwords
    head = ""
    if job.get("cmd") in ("followup-next", "filter-check") and job.get("log") and job.get("status") != "queued":
        try:
            with open(DATA / job["log"], "rb") as f:
                head = f.read(2048).decode("utf-8", "replace")
        except OSError:
            pass
    try:
        about = jobwords.describe(job, head)
    except Exception:              # words are a convenience: never break the job list over them
        about = dict(title=job.get("cmd", ""), detail="", notes=[])
    return dict(job, about=about)


def overview():
    runs = list_runs()
    jobs = JOBQ.all()
    return dict(
        irsa=dict(_irsa), gpu=gpu_status(), disk=disk_cached(), coverage=coverage_summary(),
        running_runs=[r for r in runs if r["state"] == "running"],
        latest_runs=[r for r in runs if not r["archived"]][:8],
        jobs_running=[with_about(j) for j in jobs if j["status"] == "running"],
        jobs_queued=[with_about(j) for j in jobs if j["status"] == "queued"],
        review=review_queue(runs)[:50], needs=needs_you(), helpers=helpers_cached(), now=time.time())


OVERVIEW = Shared(overview, max_age=5)       # the page asks every 10 s


class Handler(BaseHTTPRequestHandler):
    server_version = "asteroid-hunt-dashboard"

    def log_message(self, fmt, *a):      # quiet; errors still reach stderr via send_error
        pass

    # --- auth
    def _host_ok(self):
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0] if not (self.headers.get("Host") or "").startswith("[") \
            else (self.headers.get("Host") or "").split("]")[0] + "]"
        return host in ALLOWED_HOSTS

    def _authed(self):
        if not TOKEN:
            return False
        cand = self.headers.get("X-Token") or ""
        for part in (self.headers.get("Cookie") or "").split(";"):
            k, _, v = part.strip().partition("=")
            if k == "ah_token":
                cand = cand or v
        return hmac.compare_digest(cand.encode(), TOKEN.encode())

    def _send(self, code, body, ctype="application/json", extra=None):
        if self.command == "POST":        # a button may have changed what the Overview shows
            OVERVIEW.reset()
        if isinstance(body, (dict, list)):
            body = json.dumps(clean(body))
        if isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _err(self, code, msg):
        self._send(code, {"error": msg})

    def do_GET(self):
        if not self._host_ok():
            return self._err(403, "bad Host header")
        u = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(u.query)
        if u.path == "/":
            tok = (qs.get("token") or [""])[0]
            if tok and TOKEN and hmac.compare_digest(tok.encode(), TOKEN.encode()):
                self.send_response(303)
                self.send_header("Location", "/")
                self.send_header("Set-Cookie", f"ah_token={TOKEN}; Path=/; HttpOnly; SameSite=Strict; Max-Age=31536000")
                self.end_headers()
                return
            if not self._authed():
                return self._send(401, LOGIN_HTML, "text/html; charset=utf-8")
            return self._send(200, page_html(), "text/html; charset=utf-8")
        if not self._authed():
            return self._err(401, "not logged in: open /?token=<JUPYTER_TOKEN from .env>")
        try:
            return self._route_get(u.path, qs)
        except FileNotFoundError as e:
            return self._err(404, f"not found: {e}")
        except PermissionError:
            return self._err(403, "path outside /data")
        except Exception as e:
            return self._err(500, repr(e))

    def _route_get(self, path, qs):
        if path == "/api/overview":
            return self._send(200, OVERVIEW.get())
        if path == "/api/runs":
            return self._send(200, list_runs())
        if path.startswith("/api/run/"):
            return self._send(200, run_detail(urllib.parse.unquote(path[len("/api/run/"):])))
        if path == "/api/review":
            return self._send(200, eye_review(pile=(qs.get("pile") or [""])[0], weak="weak" in qs))
        if path == "/api/review/picture.png":
            from .reviewpic import picture
            p = safe_path(f"runs/{qs['run'][0]}/cands/{int(qs['id'][0]):04d}.png")
            if not p.is_file():
                raise FileNotFoundError(p.name)
            return self._send(200, picture(p), "image/png")
        if path == "/api/links":
            lf = DATA / "links" / "links.ecsv"
            return self._send(200, clean(read_table(lf)[0]) if lf.exists() else [])
        if path == "/api/jobs":
            return self._send(200, [with_about(j) for j in list(reversed(JOBQ.all()))[:200]])
        if path.startswith("/api/jobs/") and path.endswith("/failure"):
            from . import autopilot as A
            j = JOBQ.get(path.split("/")[3])
            return self._send(200, A.failure_info(j) if j["status"] == "failed" else {})
        if path == "/api/job-help":
            from .jobwords import help_list
            return self._send(200, help_list())
        if path == "/api/reports":
            return self._send(200, reports())
        if path == "/api/automation":
            return self._send(200, automation())
        if path == "/api/gpu":
            return self._send(200, gpu_state())
        if path == "/api/plans":
            return self._send(200, list_plans())
        if path == "/api/log":
            return self._send(200, tail(qs["path"][0], int((qs.get("offset") or ["-1"])[0])))
        if path == "/api/coverage.png":
            return self._file(coverage_png())
        if path.startswith("/files/"):
            return self._file(safe_path(urllib.parse.unquote(path[len("/files/"):])))
        return self._err(404, "no such endpoint")

    def _file(self, p):
        if not p.is_file():
            raise FileNotFoundError(p.name)
        ct = CTYPES.get(p.suffix.lower())
        if ct is None:
            return self._err(415, "file type not served")
        extra = {}
        if p.suffix.lower() == ".html":   # run reports: no scripts from elsewhere
            extra["Content-Security-Policy"] = "default-src 'self' 'unsafe-inline' data:"
        self._send(200, p.read_bytes(), ct, extra)

    def do_POST(self):
        if not self._host_ok():
            return self._err(403, "bad Host header")
        origin = self.headers.get("Origin")
        if origin and urllib.parse.urlparse(origin).hostname not in {"localhost", "127.0.0.1", "::1"}:
            return self._err(403, "cross-origin request refused")
        if not self._authed():
            return self._err(401, "not logged in")
        n = int(self.headers.get("Content-Length") or 0)
        if n > 100_000:
            return self._err(413, "too large")
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return self._err(400, "bad JSON")
        path = urllib.parse.urlparse(self.path).path
        try:
            if path == "/api/jobs":
                return self._send(200, JOBQ.submit(body.get("cmd"), body.get("args", []), body.get("label", "")))
            if path.startswith("/api/jobs/") and path.endswith("/cancel"):
                return self._send(200, JOBQ.cancel(path.split("/")[3]))
            if path.startswith("/api/jobs/") and path.endswith("/front"):
                return self._send(200, JOBQ.front(path.split("/")[3]))
            if path.startswith("/api/jobs/") and path.endswith("/again"):
                return self._send(200, JOBQ.again(path.split("/")[3]))
            if path.startswith("/api/jobs/") and path.endswith("/ask-claude"):
                from . import autopilot as A
                j = JOBQ.get(path.split("/")[3])
                A.ask_claude(j)
                return self._send(200, A.failure_info(j))
            if path == "/api/needs/hold":
                return self._send(200, set_hold(body.get("keys"), bool(body.get("on", True)), body.get("reason", "")))
            if path == "/api/gpu":
                from .gpulock import set_paused
                h = body.get("hours")
                if h is not None and not 0 < float(h) <= 24 * 14:
                    raise ValueError("hours must be between 0 and 336")
                set_paused(bool(body.get("paused")), h)
                return self._send(200, gpu_state())
            if path.startswith("/api/automation/"):
                return self._send(200, automation_action(path.split("/")[3], body))
            if path == "/api/reports/submitted":
                from . import submissions
                members = []
                mf = DATA / "ades_drafts" / f"{Path(body.get('draft', '')).stem}.members.json"
                if body.get("draft") and mf.exists():
                    members = json.loads(mf.read_text())
                return self._send(200, submissions.add(body["trksub"], ack_text=body.get("text", ""), members=members,
                                                       note=body.get("note", "")))
            if path == "/api/reports/check":
                from . import submissions      # the button can't hammer the MPC: at most once an hour
                c, ch = submissions.check(force=time.time() - submissions._load(submissions.CACHE, {}).get(
                    "checked", 0) > 3600)
                return self._send(200, dict(changes=len(ch), checked=c.get("checked")))
            if path == "/api/irsa_probe":
                return self._send(200, irsa_probe(force=True))
            if path.startswith("/api/run/") and path.endswith("/archive"):
                name = urllib.parse.unquote(path[len("/api/run/"):-len("/archive")])
                return self._send(200, set_archived(name, bool(body.get("archived", True)),
                                                             body.get("reason", "")))
            if path.startswith("/api/run/") and path.endswith("/note"):
                name = urllib.parse.unquote(path[len("/api/run/"):-len("/note")])
                return self._send(200, save_note(name, int(body["id"]), body.get("label", ""), body.get("text", ""),
                                                 again=body.get("again") is True))
        except (ValueError, KeyError) as e:
            return self._err(400, str(e))
        except FileNotFoundError as e:
            return self._err(404, f"not found: {e}")
        return self._err(404, "no such endpoint")


LOGIN_HTML = """<!doctype html><meta charset=utf-8><title>asteroid-hunt</title>
<body style="font-family:system-ui;background:#11151c;color:#dde;padding:3em">
<h2>asteroid-hunt dashboard</h2><p>Open <code>http://127.0.0.1:8890/?token=&lt;JUPYTER_TOKEN&gt;</code>
(the token is in <code>~/projects/asteroid-hunt/.env</code>). You stay logged in after that.</p>"""

PAGE_HTML = (Path(__file__).with_name("dashboard.html")).read_text() if \
    (Path(__file__).with_name("dashboard.html")).exists() else "<p>dashboard.html missing</p>"


_PAGE = {"mtime": None, "html": None}


def page_html():
    """dashboard.html, re-read when the file changes (page edits need no restart, 2026-12-15)."""
    f = Path(__file__).with_name("dashboard.html")
    try:
        m = f.stat().st_mtime
        if m != _PAGE["mtime"]:
            _PAGE.update(mtime=m, html=f.read_text())
    except OSError:
        if _PAGE["html"] is None:
            return PAGE_HTML
    return _PAGE["html"]


def main():
    global JOBQ, PAGE_HTML
    if not TOKEN:
        raise SystemExit("set JUPYTER_TOKEN (or DASHBOARD_TOKEN) in the environment")
    PAGE_HTML = Path(__file__).with_name("dashboard.html").read_text()
    JOBQ = Jobs()
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print(f"dashboard on port {PORT} (published on 127.0.0.1 only)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
