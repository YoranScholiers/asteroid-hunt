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


def collect(cfg, log=print, plan_failed=None):
    """Fetch new result bundles into /data/runs (skipping runs this PC already has). Failed units are written to
    the plan's .failed file (so the autopilot skips them like failed decam-batch units). Returns the list of
    new run names (imported or already here)."""
    from . import bundle
    w = _cfg(cfg)
    if not w:
        return []
    st = json.loads(STATE.read_text()) if STATE.exists() else {}
    since = float(st.get("since", 0))
    r = _post(w, "results", {"since": since})
    new = []
    for res in r.get("results", []):
        run = res["run"]
        if not bundle.RUN.match(run):
            continue
        if (RUNS / run).exists():
            log(f"work server: {run} (from {res['worker']}) is already here")
        else:
            data = _post(w, "result", {"id": res["id"]}, raw=True, timeout=600)
            got = bundle.extract(data, RUNS, origin=dict(worker=res["worker"], unit=res["key"], result=res["id"]))
            log(f"work server: {run} collected from {res['worker']} ({len(data) // 1024} kB)" if got else
                f"work server: {run} appeared meanwhile; kept ours")
        new.append(run)
        since = max(since, float(res["added"]))
    for f in r.get("failed", []):
        m = UNIT_KEY.match(f.get("key", ""))
        if m and plan_failed is not None:
            with open(plan_failed, "a") as fh:     # the server already tried it twice: count it twice (_failing)
                for c in m["ccds"].split(","):
                    for _ in range(2):
                        fh.write(f"{m['nk']}_c{int(c):02d}\tnight\twork server: {(f.get('error') or '')[:200]}\n")
        log(f"work server: unit {f.get('key')} failed: {f.get('error')}")
        since = max(since, float(f.get("ended") or 0))
    st["since"] = since
    STATE.write_text(json.dumps(st))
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
