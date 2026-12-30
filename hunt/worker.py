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

Sleeping: a claim (3 h) or permit (30 min) runs out while this PC sleeps. The first heartbeat after it wakes tells
what it still holds: a job whose unit is gone is stopped and dropped (no upload, no report); one that only lost its
permit goes on if it gets a new permit at once, else it is stopped and started again when it has one.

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

from .ledger import CLAIM_S, DOWNLOAD_ARCHIVE, KINDS, PERMIT_S

SAFE_ARG = re.compile(r"^[A-Za-z0-9_.+:=,-]{1,120}$")
REFUSED_FLAGS = {"--exposures", "--out", "--save", "--header", "--table", "--sequences"}     # flags that name files
# kinds whose job writes a run folder (named by --name): its results go back to the server as a bundle
RESULT_KINDS = {"decam-run", "cfht-run", "decam-night"}
MAX_ARGS = 60
HEARTBEAT_S = 300
JOB_POLL_S = 30
UPLOAD_RETRY_S = 300               # results that could not be sent (server away): tried again after this long
STOP_POLL_S = 5                    # while waiting for a job we stopped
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


def _with_ccds(args, ccds):
    i = next((i for i, x in enumerate(args) if x == "--ccds"), None)
    return args[:i + 1] + [ccds] + args[i + 2:] if i is not None else [*args, "--ccds", ccds]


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

    def cancel(self, jid):
        return _post(f"{self.url}/api/jobs/{jid}/cancel", {}, self.token)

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
        self.permit_seen = 0               # when the server last confirmed our permit
        self.state = "idle"

    def beat(self, force=False):
        """Tell the server this worker is alive. Its answer says which units and permits are still ours; the others
        (they ran out while this machine slept) leave self.claims / self.permits, and run_unit stops their work."""
        t = self.now()
        if not force and t - self.last_beat < HEARTBEAT_S:
            return
        try:
            r = self.server("heartbeat", dict(status=dict(state=self.state, units=len(self.claims)),
                                              renew=self.claims, permits=self.permits))
        except (OSError, ValueError) as e:            # server away: keep working, the claim lasts 3 h
            self.log(f"heartbeat failed: {e.__class__.__name__}")
            return
        self.last_beat = self.permit_seen = t
        if "units" in r:                              # (a server from before 2026-12-21 answers {})
            self.claims = [k for k in self.claims if k in r["units"]]
            self.permits = [p for p in self.permits if p in r["permits"]]

    def _ask_permit(self, archive):
        """One request for a download permit. Returns None if we have it now, else the seconds to wait."""
        t = self.now()
        r = self.server("permit", dict(archive=archive))
        if not r.get("permit"):
            return max(5, min(300, int(r.get("wait") or 60)))
        self.permits, self.permit_seen = [r["permit"]], t
        return None

    def _wait_permit(self, key, archive):
        """Wait for a download permit. False if the unit itself was lost meanwhile."""
        while key in self.claims:
            wait = self._ask_permit(archive)
            if wait is None:
                return True
            self.state = f"waiting for {archive}"
            self.beat()
            self.sleep(wait)
        return False

    def _may_download(self, archive):
        """Do we hold a valid permit? A lost one is asked for again at once, so a job only stops when another
        worker is downloading. If the server can't be reached for PERMIT_S (e.g. a laptop away from home), the
        permit has run out there too: no more downloading."""
        if self.permits and self.now() - self.permit_seen < PERMIT_S:
            return True
        self.permits = []
        try:
            return self._ask_permit(archive) is None
        except (OSError, ValueError):
            return False

    def _watch(self, key, jid, archive):
        """Follow a job until it ends, and stop it when its unit or its download permit is lost.
        Returns (the job or None, what was lost: None, 'unit' or 'permit')."""
        lost = None
        while True:
            j = self.dash.status(jid)
            if not j or j["status"] not in ("queued", "running"):
                return j, lost
            if lost is None:
                self.beat()
                if key not in self.claims:
                    lost = "unit"
                elif archive and not self._may_download(archive):
                    lost = "permit"
                if lost:
                    self.log(f"{key}: this machine lost the {lost} (asleep or offline too long): stopping job {jid}")
            if lost:
                try:
                    self.dash.cancel(jid)
                except (OSError, ValueError) as e:        # tried again until the job has ended
                    self.log(f"{key}: could not stop job {jid} ({e.__class__.__name__})")
            self.sleep(STOP_POLL_S if lost else JOB_POLL_S)

    def _dropped(self, key):
        self.log(f"{key}: no longer this machine's unit, dropped")
        return "lost"

    def _finish(self, key, **report):
        try:
            return self.server("finish", dict(key=key, **report))["status"]
        except urllib.error.HTTPError as e:
            if e.code != 403:
                raise
            return self._dropped(key)                     # 403: another worker has it (or had it) by now

    def run_unit(self, unit):
        """Run one claimed unit through the dashboard queue and report it. Returns the status sent, or 'lost' if the
        unit was no longer ours (then nothing is reported or uploaded)."""
        key = unit["key"]
        why = check_unit(unit, self.kinds)
        if why:
            self.log(f"refused {key}: {why}")
            return self._finish(key, ok=False, error=f"refused by worker: {why}")
        self.claims = [key]
        try:
            arch = needs_archive(unit)
            t0 = None
            while True:                                   # again only after a job was stopped for a lost permit
                if arch and not self.permits and not self._wait_permit(key, arch):
                    return self._dropped(key)
                self.state = "running"
                self.beat(force=True)                     # never start a unit we lost while waiting
                if key not in self.claims:
                    return self._dropped(key)
                if arch and not self.permits:
                    continue
                t0 = t0 or self.now()
                label = f"{LABEL_TAG} {unit.get('label') or unit['kind']}"[:200]
                try:
                    jid = self.dash.submit(unit["kind"], unit["args"], label)
                except urllib.error.HTTPError as e:      # the dashboard refused the job (e.g. it runs older code):
                    if not 400 <= e.code < 500:          # report it, so the unit goes to another machine first
                        raise
                    self.log(f"{key}: dashboard refused the job (HTTP {e.code})")
                    return self._finish(key, ok=False, error=f"dashboard refused the job: HTTP {e.code}")
                self.log(f"{key}: job {jid}")
                j, lost = self._watch(key, jid, arch)
                st = j["status"] if j else "lost"
                if lost == "permit" and st == "cancelled":
                    continue                              # still our unit: new permit, then the job again
                break
            self.beat(force=True)                         # the machine may have slept while the job ended
            if key not in self.claims:
                return self._dropped(key)
            ok = st == "done"
            result = dict(job=jid, status=st, rc=(j or {}).get("rc"), seconds=round(self.now() - t0))
            error = None if ok else f"job {st}"
            if ok or (st == "failed" and unit["kind"] == "decam-night"):     # a night that failed in part: send what
                self._release()                                              # is finished, ask again for the rest
                sent = self._send_results(unit)
                if key not in self.claims:
                    return self._dropped(key)
                if sent is False:
                    ok, error = False, "the results could not be sent"
                elif ok:
                    result["uploaded"] = sent
                elif self._ccds_left(unit):
                    result["ccds"] = self._ccds_left(unit)
            return self._finish(key, ok=ok, result=result, error=error)
        finally:
            self._release()
            self.claims = []
            self.state = "idle"

    def _release(self):
        for permit in self.permits:
            try:
                self.server("release", dict(permit=permit))
            except (OSError, ValueError):
                pass                                      # it expires by itself
        self.permits = []

    def _ccds_left(self, unit):
        """The detectors of a night that don't have all their searches finished on this machine, as '28,29'."""
        from . import bundle
        ccds = _arg(unit["args"], "--ccds")
        if self.runs_dir is None or not ccds:
            return ""
        return ",".join(c for c in ccds.split(",") if not all(
            bundle.finished(self.runs_dir / n) for n in run_names(dict(unit, args=_with_ccds(unit["args"], c)))))

    def _send_results(self, unit):
        """_upload, again and again while the server can't be reached: a result that stays here is a result lost. The
        unit stays ours meanwhile (heartbeat). Returns what _upload returns, or False after CLAIM_S without success."""
        sent, t0 = [], self.now()
        self.state = "sending results"
        while True:
            r = self._upload(unit, sent)
            if r is not False or unit["key"] not in self.claims or self.now() - t0 > CLAIM_S:
                return r
            self.log(f"{unit['key']}: results not sent yet; trying again in {UPLOAD_RETRY_S // 60} min")
            self.sleep(UPLOAD_RETRY_S)
            self.beat()

    def _upload(self, unit, sent):
        """Send each finished run's results (bundle.make: result files only, never images or logs) to the server.
        sent: names sent before (extended here). Returns the run names sent ('' if there was nothing to send, e.g. too
        few exposures), None if a result can never be sent (not a proper bundle), False if the server didn't take
        one now."""
        from . import bundle
        if unit["kind"] not in RESULT_KINDS or self.runs_dir is None:
            return ""
        ok = True
        for name in run_names(unit):
            d = self.runs_dir / name
            if name in sent or not bundle.finished(d) or not (d / "candidates.ecsv").is_file():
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
                    if getattr(e, "code", None) in (400, 413):       # refused: the same answer next time
                        ok = False
                        break
                    self.sleep(30)
            else:
                return False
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
