#!/usr/bin/env bash
# Sign this machine up as a worker of a work server, with a one-time code from the server's owner:
#   scripts/join.sh http://<server>:8891 ABCD-EFGH-JKMN
# Writes (only if missing) .env with a fresh local JUPYTER_TOKEN, the data folders, the GPU build settings for this
# card, and ~/.config/asteroid-hunt/worker.json (chmod 600) with the token the server hands out. Nothing secret is
# printed. Then build and start as shown at the end.
set -euo pipefail
cd "$(dirname "$0")/.."
[ $# -eq 2 ] || { echo "usage: $0 <server url> <one-time code>"; exit 2; }
SERVER=${1%/}
CODE=$2
CONF_DIR="$HOME/.config/asteroid-hunt"
CONF="$CONF_DIR/worker.json"
DATA="$HOME/asteroid-data"
umask 077

# GPU: chip family -> CUDA base image + KBMOD build target (RTX 50xx = 12.0 needs CUDA >= 12.8)
cap=$( (nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null || /usr/lib/wsl/lib/nvidia-smi \
        --query-gpu=compute_cap --format=csv,noheader 2>/dev/null) | head -1 | tr -d ' ' || true)
if [ -z "$cap" ]; then echo "!! no NVIDIA GPU visible (nvidia-smi): check the driver / Docker Desktop GPU support"; exit 1; fi
arch=${cap/./}
if [ "${cap%%.*}" -ge 10 ]; then cuda=nvidia/cuda:12.8.1-devel-ubuntu24.04; else cuda=nvidia/cuda:12.6.3-devel-ubuntu24.04; fi
echo "GPU chip family $cap -> CUDA_ARCH=$arch, $cuda"

mkdir -p "$DATA/runs" "$CONF_DIR"
if [ -f .env ]; then
  echo ".env exists: left as it is"
else
  jt=$(python3 -c "import secrets; print(secrets.token_hex(24))")
  printf 'JUPYTER_TOKEN=%s\nDATA_DIR=%s\nWORKER_CONFIG=%s\nCUDA_IMAGE=%s\nCUDA_ARCH=%s\n' \
    "$jt" "$DATA" "$CONF" "$cuda" "$arch" > .env
  echo "wrote .env (new local dashboard token, data in $DATA)"
fi

if [ -f "$CONF" ]; then
  echo "$CONF exists: not signing up again (delete it first to re-join)"
else
  SERVER="$SERVER" CODE="$CODE" CONF="$CONF" python3 - <<'EOF'
import json, os, sys, urllib.error, urllib.request
env = dict(l.split("=", 1) for l in open(".env").read().split() if "=" in l)
req = urllib.request.Request(os.environ["SERVER"] + "/api/enroll", method="POST",
                             data=json.dumps({"code": os.environ["CODE"]}).encode(),
                             headers={"Content-Type": "application/json"})
try:
    r = json.loads(urllib.request.urlopen(req, timeout=30).read())
except urllib.error.HTTPError as e:
    sys.exit(f"!! the server refused the code ({e.code}): ask for a new one (they last 30 minutes, once)")
except OSError as e:
    sys.exit(f"!! cannot reach {os.environ['SERVER']}: {e}")
cfg = {"server": os.environ["SERVER"], "token": r["token"], "dashboard": "http://127.0.0.1:8890",
       "dashboard_token": env["JUPYTER_TOKEN"], "kinds": ["decam-night", "decam-run", "cfht-run"], "poll_s": 60, "runs_dir": "/runs"}
p = os.environ["CONF"]
with open(p, "w") as f:
    json.dump(cfg, f, indent=1)
os.chmod(p, 0o600)
print(f"signed up as worker '{r['name']}'; config in {p}")
EOF
fi

cat <<EOF

Next (20-40 min the first time):
  docker compose -f docker-compose.yml -f deploy/windows/compose.windows.yaml build dashboard
  docker build --target server -t asteroid-hunt/server:latest .
  docker compose -f docker-compose.yml -f deploy/windows/compose.windows.yaml --profile worker up -d dashboard worker
(On Linux with the host-library GPU setup of docker-compose.yml, leave out the -f ... lines.)
Then open the dashboard (logged in): scripts/open-dashboard.sh
EOF
