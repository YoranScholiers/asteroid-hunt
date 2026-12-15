#!/usr/bin/env bash
# Update this machine to the latest code, in the right order:
#   1. git pull
#   2. rebuild an image only if it is older than the last change to its inputs
#      (small image: the worker agent; big image: only when the Dockerfile or the dependencies changed)
#   3. if the dashboard runs older code: wait until it has no running or queued job (a restart stops them,
#      unless --now), then restart it
#   4. re-create the worker (it shares the dashboard's network, so a dashboard restart cuts it off)
# Usage: scripts/update.sh [--now | --check]   (--check: only say what would be done, without pulling)
#        (on Windows/WSL the Docker GPU override file is used automatically)
set -euo pipefail
cd "$(dirname "$0")/.."
now=0; check=0
case "${1:-}" in --now) now=1 ;; --check) check=1 ;; "") ;; *) echo "usage: $0 [--now | --check]"; exit 2 ;; esac

files=(-f docker-compose.yml)
if grep -qi microsoft /proc/version 2>/dev/null; then files+=(-f deploy/windows/compose.windows.yaml); fi
dc() { docker compose "${files[@]}" "$@"; }

if [ "$check" = 1 ]; then
  # dry run: print each step instead of doing it
  dc() { echo "would run: docker compose $*"; }
  docker() { if [ "$1" = build ]; then echo "would build: ${*: -2:1}"; else command docker "$@"; fi; }
  busy() { echo 0; }
else
  git pull --ff-only
fi
version=$(git describe --always --dirty 2>/dev/null || echo dev)

# true if the image was built after the last commit that changed these paths
current() {
  local img=$1; shift
  local created; created=$(docker image inspect "$img" --format '{{.Created}}' 2>/dev/null) || return 1
  local last; last=$(git log -1 --format=%ct -- "$@")
  [ -z "$last" ] || [ "$(date -d "$created" +%s)" -ge "$last" ]
}

if ! current asteroid-hunt/server:latest Dockerfile hunt/__init__.py hunt/ledger.py hunt/server.py \
     hunt/worker.py hunt/bundle.py; then
  echo "== small image (worker agent) -> $version"
  docker build -q --target server --build-arg VERSION="$version" \
    -t "asteroid-hunt/server:$version" -t asteroid-hunt/server:latest . >/dev/null
fi
big=0
if ! current asteroid-hunt/kbmod:latest Dockerfile $(git ls-files 'requirements*.txt' pyproject.toml); then
  echo "== big image (GPU, astronomy) -> $version: this takes a while"
  dc build --build-arg VERSION="$version" dashboard
  big=1
fi

# restart the dashboard if it started before the last change to the code it runs
started=$(date -d "$(docker inspect -f '{{.State.StartedAt}}' asteroid-hunt-dashboard 2>/dev/null || echo 1970-01-01)" +%s)
changed=$(git log -1 --format=%ct -- hunt config)
if [ "$big" = 1 ] || [ "${changed:-0}" -gt "$started" ]; then
  if [ "$now" = 0 ]; then
    token=$(grep -E '^JUPYTER_TOKEN=' .env | cut -d= -f2-)
    [ "$check" = 1 ] || busy() {
      curl -s -H "X-Token: $token" http://127.0.0.1:8890/api/jobs | python3 -c \
        "import json,sys;print(sum(j['status'] in ('running','queued') for j in json.load(sys.stdin)))" 2>/dev/null || echo 0
    }
    while [ "$(busy)" != "0" ]; do
      echo "$(date +%H:%M) waiting for running jobs to finish before restarting the dashboard (Ctrl-C to stop; --now skips) ..."
      sleep 60
    done
  fi
  echo "== restarting the dashboard"
  if [ "$big" = 1 ]; then dc up -d dashboard; else dc restart dashboard; fi
  sleep 5
else
  echo "dashboard already runs the latest code"
fi
if [ -n "$(docker ps -aq -f name='^asteroid-hunt-worker$')" ]; then
  echo "== re-creating the worker"
  dc --profile worker up -d --no-deps --force-recreate worker
fi
echo "up to date: $version"
