"""What did the MPC do with our reports? Read-only status lookups with the MPC's WAMO API.

WAMO ("Where Are My Observations", docs.minorplanetcenter.net/mpc-ops-docs/apis/wamo/): GET with a JSON list of
identifiers (observation IDs from the MPC's acknowledgement, or submission IDs); answers with a status per
observation (e.g. 'W' = waiting in the 'whatcode' queue for station-code approval, as W84 archival data does) and,
once published, the designation. Astrometry of unpublished observations is hidden by the MPC.

Politeness: one request per day at most (cached), only for submissions that are not final. Nothing is ever sent
except the identifiers the MPC gave us. Submitting stays a manual step (see docs/mpc.md).

Files: $DATA/submissions.json      our submissions (added by hand or from the dashboard: paste the MPC's
                                   acknowledgement, the IDs are extracted)
       $DATA/mpc_cache/wamo.json   last answer per observation ID + time of the last lookup
"""
import json
import re
import time
from pathlib import Path

DATA = Path("/data")
SUBS = DATA / "submissions.json"
CACHE = DATA / "mpc_cache" / "wamo.json"
URL = "https://data.minorplanetcenter.net/api/wamo"
UA = "asteroid-hunt/0.1 (python-requests)"
MIN_INTERVAL_S = 20 * 3600
OBSID_RE = re.compile(r"\b[A-Za-z0-9]{25}\b")
SUBID_RE = re.compile(r"\b\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}_[A-Za-z0-9]{8}\b")


def _load(p, default):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return default


def _save(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(p)


def load():
    return _load(SUBS, [])


def own_members():
    """'run#id' leads of our own MPC reports: registered submissions + the dashboard's 'submitted' marks."""
    out = {m for e in load() if isinstance(e, dict) for m in (e.get("members") or [])}
    marks = _load(DATA / "submitted.json", {})
    return out | (set(marks) if isinstance(marks, dict) else set())


def parse_ack(text):
    """Observation IDs and the submission ID from the MPC's acknowledgement (e-mail or web page text)."""
    sub = SUBID_RE.search(text)
    ids = list(dict.fromkeys(OBSID_RE.findall(text)))
    return dict(submission_id=sub.group(0) if sub else "", obsids=ids)


def add(trksub, ack_text="", obsids=(), submission_id="", members=(), note=""):
    """Register a submission (made by hand by the user). Returns the stored record."""
    p = parse_ack(ack_text) if ack_text else dict(submission_id="", obsids=[])
    rec = dict(trksub=trksub.strip(), submission_id=submission_id or p["submission_id"],
               obsids=list(dict.fromkeys(list(obsids) + p["obsids"])), members=list(members), note=note,
               added=time.strftime("%Y-%m-%d"))
    if not rec["trksub"] or not (rec["obsids"] or rec["submission_id"]):
        raise ValueError("need a trkSub and at least one observation ID or submission ID")
    subs = [s for s in load() if s["trksub"] != rec["trksub"]]
    subs.append(rec)
    _save(SUBS, subs)
    return rec


def _final(entry):
    """A designation (or a match to a known object) is final enough: no more daily lookups for it."""
    d = str(entry.get("iau_desig") or "")
    return bool(d) and d != "hidden"


def check(force=False, log=print, session=None):
    """Look up the status of all non-final observations (one request, at most once per MIN_INTERVAL_S unless
    force). Returns (cache, changes) with changes = [(trksub, obsid, old_status, new_status, desig)]."""
    cache = _load(CACHE, {"checked": 0, "obs": {}})
    subs = load()
    want = {}
    for s in subs:
        for o in s.get("obsids", []):
            if not _final(cache["obs"].get(o, {})):
                want[o] = s["trksub"]
    if not want or (not force and time.time() - cache.get("checked", 0) < MIN_INTERVAL_S):
        return cache, []
    import requests
    sess = session or requests
    r = sess.get(URL, json=sorted(want), headers={"User-Agent": UA, "Accept": "application/json"}, timeout=60)
    r.raise_for_status()
    ans = r.json()
    changes = []
    for block in ans.get("found", []):
        for obsid, entries in block.items():
            if not entries:
                continue
            e = entries[0]
            new = dict(status=e.get("status"), status_decoded=e.get("status_decoded"),
                       iau_desig=e.get("iau_desig"), submission_id=e.get("submission_id"))
            old = cache["obs"].get(obsid, {})
            if (old.get("status"), old.get("iau_desig")) != (new["status"], new["iau_desig"]):
                changes.append((want.get(obsid, "?"), obsid, old.get("status"), new["status"], new["iau_desig"]))
            cache["obs"][obsid] = dict(new, since=old.get("since") if old.get("status") == new["status"]
                                       else time.strftime("%Y-%m-%d"))
    for obsid in ans.get("not_found", []) or []:
        key = obsid if isinstance(obsid, str) else str(obsid)
        old = cache["obs"].get(key, {})
        if old.get("status") != "not found":
            changes.append((want.get(key, "?"), key, old.get("status"), "not found", None))
        cache["obs"][key] = dict(status="not found", status_decoded="The MPC does not know this ID (yet).",
                                 since=old.get("since") or time.strftime("%Y-%m-%d"))
    cache["checked"] = time.time()
    _save(CACHE, cache)
    log(f"MPC status (WAMO): {len(want)} observation(s) looked up, {len(changes)} change(s)")
    return cache, changes


def summary():
    """Per submission: the statuses of its observations (for the dashboard)."""
    cache = _load(CACHE, {"checked": 0, "obs": {}})
    out = []
    for s in load():
        obs = [dict(obsid=o, **cache["obs"].get(o, {"status": "not checked yet"})) for o in s.get("obsids", [])]
        desig = sorted({o.get("iau_desig") for o in obs if _final(o)})
        out.append(dict(s, observations=obs, designations=desig,
                        statuses=sorted({str(o.get("status")) for o in obs})))
    return dict(checked=cache.get("checked", 0), submissions=out)
