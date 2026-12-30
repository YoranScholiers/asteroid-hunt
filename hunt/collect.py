"""The home PC's side of the work server (user, 2026-12-15: "the clients need to work and feed the results back to
the NAS"): put new searches on the server's list, and collect what the workers sent back into /data/runs, so
linking, follow-up, notifications and the site see every machine's work.

Only OUTWARD connections (to the server). Config in /data/autopilot/config.json (mode 600):
  "workserver": {"url": "http://<server>:8891", "admin_token": "<token marked admin in the server's tokens.json>",
                 "feed": true}
feed: the autopilot adds new-field searches as units (one per night: all CCDs, both speed ranges) instead of a local
decam-batch job. Any worker (this PC's too) runs them; the download permit keeps one NOIRLab download at a time
over all machines.
"""
import json
import re
import time
import urllib.request
from pathlib import Path

DATA = Path("/data")
STATE = DATA / "workserver_client.json"
RUNS = DATA / "runs"
UNIT_KEY = re.compile(r"^night:(?P<nk>[0-9-]+_[0-9.]+_[+-][0-9.]+):(?P<ccds>[0-9,]+)$")


def _cfg(cfg):
    w = cfg.get("workserver") or {}
    return w if w.get("url") and w.get("admin_token") else None


def _post(w, path, body, raw=False, timeout=60):
    req = urllib.request.Request(f"{w['url'].rstrip('/')}/api/{path}", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "X-Token": w["admin_token"]})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read() if raw else json.loads(r.read() or b"{}")


def feeding(cfg):
    w = _cfg(cfg)
    return bool(w and w.get("feed"))


def units_for(rows, ccds):
    """One work unit per plan row (night): `decam-night` searches all the CCDs at both speed ranges, so one
    machine downloads the night once, every CCD of an exposure in one pass (the archive is tape-backed)."""
    out = []
    cc = ",".join(str(int(c)) for c in ccds)
    for i, row in enumerate(rows):
        nk = f"{row['night']}_{float(row['ra']):.1f}_{float(row['dec']):+.1f}"
        args = ["--night", str(row["night"]), "--ra", f"{float(row['ra'])}", "--dec", f"{float(row['dec'])}",
                "--ccds", cc]
        if row.get("proposal"):
            args += ["--proposal", str(row["proposal"])]
        out.append(dict(key=f"night:{nk}:{cc}", kind="decam-night", args=args,
                        label=f"search night {row['night']} RA {float(row['ra']):.1f} Dec {float(row['dec']):+.1f}, "
                              f"CCDs {cc}", priority=-i))            # first field first
    return out


def feed_one(cfg, row, ccds, priority=0):
    """Put one night on the server's list. (its key, True if it was not on the list yet)"""
    u = dict(units_for([row], ccds)[0], priority=priority)
    return u["key"], _post(_cfg(cfg), "add", {"units": [u]})["added"] == 1


def last_event(cfg, key):
    """What last happened to a unit on the server ('claimed', 'done', 'failed', ...), None = nothing yet."""
    h = _post(_cfg(cfg), "history", {"key": key})["history"]
    return h[-1]["event"] if h else None


RETRY_S = 3600                   # a result that could not be collected is tried again after this long ...
GIVE_UP = 24                     # ... and the user is told when it failed this often
BUSY_S = 6 * 3600                # an unfinished search here that changed this recently may still be running


def _changed(d):
    return max((p.stat().st_mtime for p in (d, *d.iterdir()) if p.exists()), default=0)


def _fetch(w, res, log):
    """One result bundle into /data/runs. False: not now (the same search may be running on this PC)."""
    from . import bundle
    run, ours = res["run"], RUNS / res["run"]
    if ours.exists() and bundle.finished(ours):
        log(f"work server: {run} (from {res['worker']}) is already here")
        return True
    if ours.exists() and time.time() - _changed(ours) < BUSY_S:
        log(f"work server: {run} (from {res['worker']}) waits: the same search may be running here")
        return False
    data = _post(w, "result", {"id": res["id"]}, raw=True, timeout=600)
    if bundle.check(data)[0] != run:
        raise bundle.BadBundle("another run than announced")
    if ours.exists():
        log(f"work server: our unfinished {run} moved to {bundle.set_aside(ours, 'unfinished')}")
    bundle.extract(data, RUNS, origin=dict(worker=res["worker"], unit=res["key"], result=res["id"]))
    log(f"work server: {run} collected from {res['worker']} ({len(data) // 1024} kB)")
    return True


def collect(cfg, log=print, plan_failed=None, tell=lambda msg: None):
    """Fetch new result bundles into /data/runs (skipping searches this PC already finished; an unfinished one of ours
    is moved aside). One that can't be collected waits in the state file and never holds up the others. Failed units are
    written to the plan's .failed file (so the autopilot skips them like failed decam-batch units). tell: called with
    a line for the daily summary. Returns the list of new run names (imported or already here)."""
    from . import bundle
    w = _cfg(cfg)
    if not w:
        return []
    st = json.loads(STATE.read_text()) if STATE.exists() else {}
    since, now = float(st.get("since", 0)), time.time()
    r = _post(w, "results", {"since": since})
    new, waiting = [], []
    for res in st.get("waiting", []) + r.get("results", []):
        since = max(since, float(res["added"]))
        if not bundle.RUN.match(res["run"]):
            continue
        if now < res.get("next", 0):
            waiting.append(res)
            continue
        tries = res.get("tries", 0)
        try:
            if _fetch(w, res, log):
                new.append(res["run"])
                continue
        except Exception as e:
            tries += 1
            log(f"work server: {res['run']} could not be collected (try {tries}): {e!r}")
            if tries >= GIVE_UP:
                tell(f"the result of a search from {res['worker']} could not be collected, I stopped trying: {res['run']}")
                continue
        waiting.append(dict(res, tries=tries, next=now + RETRY_S))
    for f in r.get("failed", []):
        m = UNIT_KEY.match(f.get("key", ""))
        if m and plan_failed is not None:
            with open(plan_failed, "a") as fh:     # the server already tried it twice: count it twice (_failing)
                for c in m["ccds"].split(","):
                    for _ in range(2):
                        fh.write(f"{m['nk']}_c{int(c):02d}\tnight\twork server: {(f.get('error') or '')[:200]}\n")
        log(f"work server: unit {f.get('key')} failed: {f.get('error')}")
        tell(f"work list: gave up on {f.get('key')} ({f.get('error') or 'no reason given'})")
        since = max(since, float(f.get("ended") or 0))
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(st, since=since, waiting=waiting)))
    tmp.replace(STATE)
    return sorted(set(new))


def enroll_code(cfg, name):
    """Ask the work server for a one-time sign-up code for a new worker (scripts/join.sh on that machine)."""
    return _post(_cfg(cfg), "enroll-code", {"name": name})


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="work server client of the home PC")
    ap.add_argument("--enroll-code", metavar="NAME", help="one-time sign-up code for a new worker called NAME")
    a = ap.parse_args()
    if a.enroll_code:
        c = json.loads((DATA / "autopilot" / "config.json").read_text())
        r = enroll_code(c, a.enroll_code)
        print(f"code for '{a.enroll_code}': {r['code']} (valid {r['expires_s'] // 60} min, once). On that machine: "
              f"scripts/join.sh {c['workserver']['url']} {r['code']}")
