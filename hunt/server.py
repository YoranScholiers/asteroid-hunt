"""Work server (user, 2026-12-15): the part that will run on the NAS. Standard library only.

    python -m hunt.server --db /srv/ledger.sqlite --tokens /srv/tokens.json [--host 0.0.0.0] [--port 8891]

tokens.json: {"<long random token>": "<worker name>", ...}. A worker is known by its token only, so one worker can
not claim, finish or renew another worker's work. Workers connect TO the server (outward from the PC); the server
never connects to a worker.

Endpoints (POST, JSON body <= 64 KB, header `X-Token`):
  /api/claim     {kinds?}                     -> {unit} or {unit: null}
  /api/finish    {key, ok, result?, error?}   -> {status}
  /api/permit    {archive}                    -> {permit} or {wait: seconds}
                                                 (during an outage also outage_until: unix time)
  /api/outage    {archive, clear?}            -> {}: the archive stopped answering, no permits or download units for a day;
                 clear=true ends that early (admin tokens only)
  /api/release   {permit}                     -> {}
  /api/heartbeat {status?, renew?, permits?}  -> {units, permits}: renews the claims / permits listed and answers which of
                 them the worker still holds; it must stop work on any that are missing
  /api/summary   {}                           -> counts (units by status, workers seen, active downloads)
  /api/upload?key=<unit key>   body: a result bundle (hunt/bundle.py zip, <= 100 MB), only from the worker of
                 that unit; checked (plain names, fixed file types) and kept in <db folder>/results/
Admin tokens only (the home PC that plans the work and collects the results):
  /api/add       {units: [{key, kind, args, label?, priority?}]}   -> {added}
  /api/results   {since}                      -> {results: [{id, key, worker, run, size, added}], failed: [...]}
  /api/result    {id}                         -> the bundle (application/zip)

  /api/history   {key}                        -> {history: [{worker, event, at}]}: who had a unit, and when
  /api/enroll-code {name}                     -> {code, expires_s}: a one-time code for a new worker
Without a token:
  /api/enroll    {code}                       -> {name, token}: a new worker signs itself up with the code (valid
                 30 min, once; wrong codes cost a second). The token is added to tokens.json.

tokens.json values: "<worker name>" or {"name": "<name>", "admin": true}.
Nothing here runs commands: the server only hands out unit descriptions; each worker maps the fixed set of kinds
(ledger.KINDS) to its own command builders.
"""
import argparse
import hmac
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import re
import shutil
import urllib.parse
import uuid

from . import bundle
from .ledger import Ledger

MAX_BODY = 64 * 1024
CHUNK = 1024 * 1024


def _who(v):
    return (v, False) if isinstance(v, str) else (str(v["name"]), bool(v.get("admin")))


CODE_CHARS = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"        # no 0/O, 1/I/L: easy to read out or type
CODE_S = 1800
WORKER_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{1,29}$")


def make_handler(ledger, tokens, results_dir=None, tokens_path=None):
    import hashlib
    import secrets
    import threading
    import time
    results_dir = Path(results_dir or Path(ledger.path).parent / "results")
    results_dir.mkdir(parents=True, exist_ok=True)
    codes, lock = {}, threading.Lock()          # sha256(code) -> (worker name, expires); in memory only

    def new_code(name):
        if not WORKER_NAME.match(name):
            raise ValueError("name: 2-30 lower-case letters, digits, '-'")
        if any(_who(v)[0] == name for v in tokens.values()):
            raise ValueError("a worker with that name exists")
        code = "-".join("".join(secrets.choice(CODE_CHARS) for _ in range(4)) for _ in range(3))
        with lock:
            now = time.time()
            for k in [k for k, (_, exp) in codes.items() if exp < now]:
                del codes[k]
            codes[hashlib.sha256(code.encode()).hexdigest()] = (name, now + CODE_S)
        return code

    def enroll(code):
        h = hashlib.sha256(str(code).strip().upper().encode()).hexdigest()
        with lock:
            name, exp = codes.pop(h, (None, 0))
            if name is None or exp < time.time():
                return None
            tok = secrets.token_hex(24)
            tokens[tok] = name
            if tokens_path:                       # keep it over restarts (atomic replace, owner-only)
                tmp = Path(str(tokens_path) + ".new")
                tmp.write_text(json.dumps(tokens))
                tmp.chmod(0o600)
                tmp.replace(tokens_path)
        return name, tok

    def worker_for(token):
        for t, v in tokens.items():
            if token and hmac.compare_digest(t, token):
                return _who(v)
        return None, False

    class H(BaseHTTPRequestHandler):
        server_version = "asteroid-hunt-work"
        sys_version = ""

        def log_message(self, fmt, *a):          # no request logging (tokens are in headers, not URLs, anyway)
            pass

        def _send(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            self._send(404, {"error": "not found"})

        def _upload(self, w, n):
            key = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query).get("key", [""])[0]
            if not key or n <= 0 or n > bundle.MAX_BYTES:
                return self._send(400 if n <= bundle.MAX_BYTES else 413, {"error": "bad upload"})
            if not ledger.may_upload(w, key):
                return self._send(403, {"error": "not your unit"})
            tmp = results_dir / f".up-{uuid.uuid4().hex}.zip"
            try:
                left = n
                with open(tmp, "wb") as f:                 # streamed: the server has little memory
                    while left:
                        b = self.rfile.read(min(CHUNK, left))
                        if not b:
                            raise ValueError("short upload")
                        f.write(b)
                        left -= len(b)
                run, _ = bundle.check(str(tmp))
                rid = ledger.add_result(w, key, run, n)
                tmp.rename(results_dir / f"{rid}.zip")
            except (bundle.BadBundle, ValueError) as e:
                tmp.unlink(missing_ok=True)
                return self._send(400, {"error": f"bad bundle: {str(e)[:100]}"})
            self._send(200, {"id": rid, "run": run})

        def _send_file(self, rid):
            if not re.fullmatch(r"[0-9a-f]{32}", rid) or not (results_dir / f"{rid}.zip").is_file():
                return self._send(404, {"error": "not found"})
            p = results_dir / f"{rid}.zip"
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Length", str(p.stat().st_size))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            with open(p, "rb") as f:
                shutil.copyfileobj(f, self.wfile, CHUNK)

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            if self.path.split("?")[0] == "/api/enroll":
                if n > 1024:
                    return self._send(413, {"error": "too large"})
                try:
                    r = enroll(json.loads(self.rfile.read(n) or b"{}").get("code", ""))
                except (ValueError, AttributeError):
                    r = None
                if r is None:
                    time.sleep(1)                 # slows guessing (12 chars of 31: ~10^18 codes anyway)
                    return self._send(403, {"error": "unknown or expired code"})
                return self._send(200, {"name": r[0], "token": r[1]})
            w, admin = worker_for(self.headers.get("X-Token", ""))
            if w is None:
                return self._send(401, {"error": "unauthorised"})
            if self.path.split("?")[0] == "/api/upload":
                return self._upload(w, n)
            if n > MAX_BODY:
                return self._send(413, {"error": "too large"})
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("body must be an object")
                path = self.path.split("?")[0]
                if path == "/api/claim":
                    kinds = body.get("kinds")
                    out = {"unit": ledger.claim(w, kinds if isinstance(kinds, list) else None)}
                elif path == "/api/finish":
                    out = {"status": ledger.finish(w, str(body["key"]), bool(body.get("ok")), body.get("result"),
                                                   body.get("error"))}
                elif path == "/api/permit":
                    pid, wait = ledger.permit(w, str(body["archive"]))
                    out = {"permit": pid} if pid else {"wait": wait}
                    down = None if pid else ledger.outage_until(str(body["archive"]))
                    if down:
                        out["outage_until"] = down
                elif path == "/api/outage":
                    if body.get("clear") and not admin:
                        return self._send(403, {"error": "admin token needed"})
                    ledger.clear_outage(str(body["archive"])) if body.get("clear") else \
                        ledger.outage(w, str(body["archive"]))
                    out = {}
                elif path == "/api/release":
                    ledger.release(w, str(body["permit"]))
                    out = {}
                elif path == "/api/heartbeat":
                    st = body.get("status") if isinstance(body.get("status"), dict) else None
                    renew = [str(k) for k in body.get("renew") or []][:50]
                    permits = [str(k) for k in body.get("permits") or []][:10]
                    out = ledger.heartbeat(w, st, renew, permits)
                elif path == "/api/summary":
                    out = ledger.summary()
                elif path in ("/api/add", "/api/results", "/api/result", "/api/history",
                              "/api/enroll-code") and not admin:
                    return self._send(403, {"error": "admin token needed"})
                elif path == "/api/enroll-code":
                    out = {"code": new_code(str(body.get("name", ""))), "expires_s": CODE_S}
                elif path == "/api/add":
                    if not isinstance(body.get("units"), list):
                        raise ValueError("units must be a list")
                    out = {"added": ledger.add_units(body["units"])}
                elif path == "/api/results":
                    res, failed = ledger.results(float(body.get("since") or 0))
                    out = {"results": res, "failed": failed}
                elif path == "/api/history":
                    out = {"history": ledger.history(str(body["key"]))}
                elif path == "/api/result":
                    return self._send_file(str(body.get("id", "")))
                else:
                    return self._send(404, {"error": "not found"})
            except PermissionError as e:
                return self._send(403, {"error": str(e)})
            except (KeyError, ValueError, TypeError) as e:
                return self._send(400, {"error": f"bad request: {e.__class__.__name__}"})
            self._send(200, out)
    return H


def serve(db, tokens_path, host="127.0.0.1", port=8891):
    tokens = json.loads(Path(tokens_path).read_text())
    if not tokens or any(len(t) < 32 for t in tokens) or not all(isinstance(v, (str, dict)) for v in tokens.values()):
        raise SystemExit("tokens.json needs at least one token of >= 32 characters")
    srv = ThreadingHTTPServer((host, port), make_handler(Ledger(db), tokens, tokens_path=tokens_path))
    print(f"work server on {host}:{port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--db", required=True)
    p.add_argument("--tokens", required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8891)
    a = p.parse_args()
    serve(a.db, a.tokens, a.host, a.port)
