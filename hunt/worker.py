"""PC worker for the work server (user, 2026-12-15). Standard library only: runs on the host, no container needed.

    python3 -m hunt.worker --config ~/.config/asteroid-hunt/worker.json [--once]

The worker only makes OUTWARD connections: to the work server (to ask for work, report results, ask for a download
permit, say it is alive) and to this PC's own dashboard on 127.0.0.1 (to queue the job). Nothing listens for the
server, so the server can never reach into the PC.

What a unit can make this PC do is limited on the PC side, whatever the server says:
  - the kind must be in this worker's `kinds` (default: ledger.KINDS) and is used as the dashboard command
    (which has its own allow-list, ALLOWED_CMDS);
  - every argument must be a short plain word (letters, digits and . _ + - : = ,), no paths, no '..';
  - flags that name output files (--out, --save, ...) are refused.
A refused unit is reported back as failed ("refused by worker") and nothing runs.

Downloads: a unit whose kind fetches images (DOWNLOAD_ARCHIVE) waits for a permit from the server for that archive
before it is queued, and holds it (renewed by the heartbeat) until the job ends. The server hands out at most one
permit per archive over ALL workers, so more PCs never means more load on an archive. `--offline` runs need none.

Job reports sent back are fixed fields only (job status, exit code, duration, job id): never log text.

config (mode 600, never in git):
  {"server": "http://<server>:8891", "token": "<worker token>",
   "dashboard": "http://127.0.0.1:8890", "dashboard_token": "<JUPYTER_TOKEN>",
   "kinds": [...optional...], "poll_s": 60,
   "runs_dir": "/runs"}     (this PC's runs folder, read-only, to send search results back; host: <DATA_DIR>/runs)

Results: after a search (RESULT_KINDS) the run folder's result files (hunt/bundle.py: tables, tracks, stamps; never
images, pictures of what the search saw, or logs) are uploaded to the server, which keeps them for the home PC.
"""
import argparse
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from .ledger import KINDS

SAFE_ARG = re.compile(r"^[A-Za-z0-9_.+:=,-]{1,120}$")
REFUSED_FLAGS = {"--out", "--save", "--header", "--table", "--sequences"}     # flags that name files
# kinds whose job writes a run folder (named by --name): its results go back to the server as a bundle
RESULT_KINDS = {"decam-run", "cfht-run", "decam-night"}
MAX_ARGS = 60
# kind -> archive it downloads from (None: no images fetched). '--offline' turns a DECam run into a local one.
DOWNLOAD_ARCHIVE = {"decam-run": "noirlab", "decam-night": "noirlab", "followup-next": "noirlab", "colour-image": "noirlab", "cfht-run": "cadc"}
HEARTBEAT_S = 300
JOB_POLL_S = 30
LABEL_TAG = "[worker]"


def check_unit(unit, kinds=KINDS):
    """None if this PC may run the unit, else the reason it is refused."""
    if not isinstance(unit, dict) or unit.get("kind") not in kinds or unit.get("kind") not in KINDS:
        return "kind not allowed"
    args = unit.get("args")
    if not isinstance(args, list) or len(args) > MAX_ARGS:
        return "bad arguments"
    for a in args:
        if not isinstance(a, str) or not SAFE_ARG.match(a) or ".." in a:
            return "argument not allowed"
        if a.split("=")[0] in REFUSED_FLAGS:
            return "flag not allowed"
    return None


def needs_archive(unit):
    if "--offline" in unit.get("args", []):
        return None
    return DOWNLOAD_ARCHIVE.get(unit["kind"])


def _post(url, body, token, timeout=30):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json", "X-Token": token})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def _get(url, token, timeout=30):
    req = urllib.request.Request(url, headers={"X-Token": token})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"null")


class Server:
    def __init__(self, url, token):
        self.url, self.token = url.rstrip("/"), token

    def __call__(self, path, body=None):
        return _post(f"{self.url}/api/{path}", body or {}, self.token)

    def upload(self, key, data, timeout=600):
        url = f"{self.url}/api/upload?" + urllib.parse.urlencode({"key": key})
        req = urllib.request.Request(url, data=data, method="POST",
                                     headers={"Content-Type": "application/zip", "X-Token": self.token})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")


def _arg(a, flag, default=None):
    for i, x in enumerate(a):
        if x == flag and i + 1 < len(a):
            return a[i + 1]
        if x.startswith(flag + "="):
            return x.split("=", 1)[1]
    return default


def run_names(unit):
    """Run folders a unit writes: --name for decam-run/cfht-run; for decam-night the same names as
    cli.night_run_names (decam_<night>_<ra>_<dec>_cNN[_mba]<suffix>)."""
    a = unit.get("args") or []
    if unit.get("kind") != "decam-night":
        n = run_name(unit)
        return [n] if n else []
    try:
        night, ra, dec = _arg(a, "--night"), float(_arg(a, "--ra")), float(_arg(a, "--dec"))
        ccds = [int(c) for c in (_arg(a, "--ccds", "28")).split(",")]
    except (TypeError, ValueError):
        return []
    modes = [m for m in (_arg(a, "--modes", "tno,mba")).split(",") if m]
    sfx = _arg(a, "--suffix", "")
    return [f"decam_{night}_{ra:.1f}_{dec:+.1f}_c{c:02d}" + ("_mba" if m == "mba" else "") + sfx
            for c in ccds for m in modes]


def run_name(unit):
    a = unit.get("args") or []
    for i, x in enumerate(a):
        if x == "--name" and i + 1 < len(a):
            return a[i + 1]
        if x.startswith("--name="):
            return x.split("=", 1)[1]
    return None


class Dashboard:
    """This PC's own job queue (127.0.0.1)."""
    def __init__(self, url, token):
        self.url, self.token = url.rstrip("/"), token

    def submit(self, cmd, args, label):
        return _post(f"{self.url}/api/jobs", dict(cmd=cmd, args=args, label=label), self.token)["id"]

    def paused(self):
        """The owner pressed 'Pause GPU' on this machine's dashboard (older dashboards: never paused)."""
        try:
            return bool(_get(f"{self.url}/api/gpu", self.token).get("paused"))
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return False
            raise

    def status(self, jid):
        for j in _get(f"{self.url}/api/jobs", self.token):
            if j["id"] == jid:
                return j
        return None


class Worker:
    def __init__(self, server, dashboard, kinds=KINDS, now=time.time, sleep=time.sleep, log=print, runs_dir=None):
        self.server, self.dash, self.kinds = server, dashboard, set(kinds)
        self.runs_dir = Path(runs_dir) if runs_dir else None
        self.now, self.sleep, self.log = now, sleep, log
        self.claims, self.permits = [], []
        self.last_beat = 0
        self.state = "idle"

    def beat(self, force=False):
        if not force and self.now() - self.last_beat < HEARTBEAT_S:
            return
        try:
            self.server("heartbeat", dict(status=dict(state=self.state, units=len(self.claims)),
                                          renew=self.claims, permits=self.permits))
            self.last_beat = self.now()
        except (OSError, ValueError) as e:            # server away: keep working, the claim lasts 3 h
            self.log(f"heartbeat failed: {e.__class__.__name__}")

    def _wait_permit(self, archive):
        while True:
            r = self.server("permit", dict(archive=archive))
            if r.get("permit"):
                return r["permit"]
            self.state = f"waiting for {archive}"
            self.beat()
            self.sleep(max(5, min(300, int(r.get("wait") or 60))))

    def run_unit(self, unit):
        """Run one claimed unit through the dashboard queue and report it. Returns the status sent."""
        key = unit["key"]
        why = check_unit(unit, self.kinds)
        if why:
            self.log(f"refused {key}: {why}")
            return self.server("finish", dict(key=key, ok=False, error=f"refused by worker: {why}"))["status"]
        self.claims.append(key)
        permit = None
        try:
            arch = needs_archive(unit)
            if arch:
                permit = self._wait_permit(arch)
                self.permits.append(permit)
            t0 = self.now()
            label = f"{LABEL_TAG} {unit.get('label') or unit['kind']}"[:200]
            try:
                jid = self.dash.submit(unit["kind"], unit["args"], label)
            except urllib.error.HTTPError as e:      # the dashboard refused the job (e.g. it runs older code):
                if not 400 <= e.code < 500:          # report it, so the unit goes to another machine first
                    raise
                self.log(f"{key}: dashboard refused the job (HTTP {e.code})")
                return self.server("finish", dict(key=key, ok=False,
                                                  error=f"dashboard refused the job: HTTP {e.code}"))["status"]
            self.state = "running"
            self.log(f"{key}: job {jid}")
            self.beat(force=True)
            while True:
                j = self.dash.status(jid)
                st = j["status"] if j else "lost"
                if st not in ("queued", "running"):
                    break
                self.beat()
                self.sleep(JOB_POLL_S)
            ok = st == "done"
            result = dict(job=jid, status=st, rc=(j or {}).get("rc"), seconds=round(self.now() - t0))
            if ok:
                result["uploaded"] = self._upload(unit)
            return self.server("finish", dict(key=key, ok=ok, result=result,
                                              error=None if ok else f"job {st}"))["status"]
        finally:
            if permit:
                try:
                    self.server("release", dict(permit=permit))
                except (OSError, ValueError):
                    pass                                  # it expires by itself
                self.permits.remove(permit)
            self.claims.remove(key)
            self.state = "idle"

    def _upload(self, unit):
        """Send each run's results (bundle.make: result files only, never images or logs) to the server.
        Returns the run names sent ('' if there was nothing to send, e.g. too few exposures), or None if an upload
        failed (the run stays here; the unit still counts as done)."""
        from . import bundle
        if unit["kind"] not in RESULT_KINDS or self.runs_dir is None:
            return ""
        sent, ok = [], True
        for name in run_names(unit):
            d = self.runs_dir / name
            if not (d / "candidates.ecsv").is_file():
                continue
            try:
                data = bundle.make(d)
            except bundle.BadBundle as e:
                self.log(f"{unit['key']}: no bundle for {name} ({e})")
                ok = False
                continue
            for k in range(3):
                try:
                    self.server.upload(unit["key"], data)
                    self.log(f"{unit['key']}: results of {name} sent ({len(data) // 1024} kB)")
                    sent.append(name)
                    break
                except (OSError, ValueError) as e:
                    self.log(f"{unit['key']}: upload of {name} failed ({e.__class__.__name__}), try {k + 1}/3")
                    self.sleep(30)
            else:
                ok = False
        return ",".join(sent) if ok else None

    def step(self):
        """Claim and run at most one unit. Returns the unit's final status, or None if there was no work."""
        if getattr(self.dash, "paused", lambda: False)():
            if self.state != "paused":
                self.log("GPU paused on this machine: taking no new work until Resume")
            self.state = "paused"
            self.beat()
            return None
        if self.state == "paused":
            self.log("resumed: taking work again")
            self.state = "idle"
        self.beat()
        unit = self.server("claim", dict(kinds=sorted(self.kinds))).get("unit")
        if not unit:
            return None
        return self.run_unit(unit)


def load_config(path):
    p = Path(path).expanduser()
    if p.stat().st_mode & 0o077:
        raise SystemExit(f"{p} must be readable by you only (chmod 600)")
    c = json.loads(p.read_text())
    for k in ("server", "token", "dashboard_token"):
        if not c.get(k):
            raise SystemExit(f"config needs '{k}'")
    return c


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default=os.path.expanduser("~/.config/asteroid-hunt/worker.json"))
    ap.add_argument("--once", action="store_true", help="run at most one unit, then stop")
    ap.add_argument("--exit-after", type=int, default=0,
                    help="stop (exit code 1) after this many failed steps in a row, so a container restart policy "
                         "can rejoin a restarted dashboard's network (0 = never)")
    a = ap.parse_args(argv)
    c = load_config(a.config)
    w = Worker(Server(c["server"], c["token"]),
               Dashboard(c.get("dashboard", "http://127.0.0.1:8890"), c["dashboard_token"]),
               kinds=set(c.get("kinds") or KINDS) & KINDS, log=lambda m: print(m, flush=True),
               runs_dir=c.get("runs_dir", "/runs"))
    poll = max(30, int(c.get("poll_s", 60)))
    fails = 0
    while True:
        try:
            st = w.step()
            fails = 0
        except (OSError, ValueError) as e:            # server or dashboard unreachable: try again later
            print(f"step failed: {e.__class__.__name__}: {e}", flush=True)
            st = None
            fails += 1
            if a.exit_after and fails >= a.exit_after:
                raise SystemExit(f"{fails} failed steps in a row: stopping (the container restarts)")
        if a.once:
            return
        if st is None:
            time.sleep(poll)


if __name__ == "__main__":
    main()
