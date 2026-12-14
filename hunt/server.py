"""Work server (user, 2026-12-15): the part that will run on the NAS. Standard library only.

    python -m hunt.server --db /srv/ledger.sqlite --tokens /srv/tokens.json [--host 0.0.0.0] [--port 8891]

tokens.json: {"<long random token>": "<worker name>", ...}. A worker is known by its token only, so one worker can
not claim, finish or renew another worker's work. Workers connect TO the server (outward from the PC); the server
never connects to a worker.

Endpoints (POST, JSON body <= 64 KB, header `X-Token`):
  /api/claim     {kinds?}                     -> {unit} or {unit: null}
  /api/finish    {key, ok, result?, error?}   -> {status}
  /api/permit    {archive}                    -> {permit} or {wait: seconds}
  /api/release   {permit}                     -> {}
  /api/heartbeat {status?, renew?, permits?}  -> {}   (renews the claims / permits listed)
  /api/summary   {}                           -> counts (units by status, workers seen, active downloads)
Nothing here runs commands: the server only hands out unit descriptions; each worker maps the fixed set of kinds
(ledger.KINDS) to its own command builders.
"""
import argparse
import hmac
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .ledger import Ledger

MAX_BODY = 64 * 1024


def make_handler(ledger, tokens):
    def worker_for(token):
        for t, name in tokens.items():
            if token and hmac.compare_digest(t, token):
                return name
        return None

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

        def do_POST(self):
            w = worker_for(self.headers.get("X-Token", ""))
            if w is None:
                return self._send(401, {"error": "unauthorised"})
            n = int(self.headers.get("Content-Length") or 0)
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
                elif path == "/api/release":
                    ledger.release(w, str(body["permit"]))
                    out = {}
                elif path == "/api/heartbeat":
                    st = body.get("status") if isinstance(body.get("status"), dict) else {}
                    renew = [str(k) for k in body.get("renew") or []][:50]
                    permits = [str(k) for k in body.get("permits") or []][:10]
                    ledger.heartbeat(w, st, renew, permits)
                    out = {}
                elif path == "/api/summary":
                    out = ledger.summary()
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
    if not tokens or any(len(t) < 32 for t in tokens):
        raise SystemExit("tokens.json needs at least one token of >= 32 characters")
    srv = ThreadingHTTPServer((host, port), make_handler(Ledger(db), tokens))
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
