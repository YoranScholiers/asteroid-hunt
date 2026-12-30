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

# Each image remembers (in .git/, per clone) the last commit of its inputs it was built from; without that note,
# the image's creation time is compared with the commit time (a cached rebuild keeps the old time).
state=.git/update-state; touch "$state"
inputs_server=(Dockerfile hunt/__init__.py hunt/ledger.py hunt/server.py hunt/worker.py hunt/bundle.py)
inputs_big=(Dockerfile $(git ls-files 'requirements*.txt' 'requirements*.lock' pyproject.toml))
current() {
  local img=$1; shift
  local last; last=$(git log -1 --format=%H -- "$@")
  [ -z "$last" ] && return 0
  local noted; noted=$(grep "^$img " "$state" | cut -d' ' -f2)
  if [ -n "$noted" ]; then git merge-base --is-ancestor "$last" "$noted" 2>/dev/null; return; fi
  local created; created=$(docker image inspect "$img" --format '{{.Created}}' 2>/dev/null) || return 1
  [ "$(date -d "$created" +%s)" -ge "$(git log -1 --format=%ct "$last")" ]
}
note() { [ "$check" = 1 ] && return; grep -v "^$1 " "$state" > "$state.new" || true; echo "$1 $(git rev-parse HEAD)" >> "$state.new"; mv "$state.new" "$state"; }

if ! current asteroid-hunt/server:latest "${inputs_server[@]}"; then
  echo "== small image (worker agent) -> $version"
  docker build -q --target server --build-arg VERSION="$version" \
    -t "asteroid-hunt/server:$version" -t asteroid-hunt/server:latest . >/dev/null
  note asteroid-hunt/server:latest
fi
big=0
if ! current asteroid-hunt/kbmod:latest "${inputs_big[@]}"; then
  echo "== big image (GPU, astronomy) -> $version: this takes a while"
  dc build --build-arg VERSION="$version" dashboard
  note asteroid-hunt/kbmod:latest
  big=1
fi

# restart the dashboard if the code it runs changed since the commit it was last started with (noted like the images);
# without that note: if this clone got new commits after the dashboard started. (The time of a commit says nothing:
# yesterday's commit can be pulled today, long after the dashboard started.)
old_code() {
  local noted; noted=$(grep "^dashboard " "$state" | cut -d' ' -f2)
  if [ -n "$noted" ] && git cat-file -e "$noted^{commit}" 2>/dev/null; then ! git diff --quiet "$noted" HEAD -- hunt config; return; fi
  [ "$(stat -c %Y .git/logs/HEAD 2>/dev/null || date +%s)" -gt "$started" ]
}
started=$(date -d "$(docker inspect -f '{{.State.StartedAt}}' asteroid-hunt-dashboard 2>/dev/null || echo 1970-01-01)" +%s)
if [ "$big" = 1 ] || old_code; then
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
  note dashboard
  sleep 5
else
  note dashboard
  echo "dashboard already runs the latest code"
fi
if [ -n "$(docker ps -aq -f name='^asteroid-hunt-worker$')" ]; then
  echo "== re-creating the worker"
  dc --profile worker up -d --no-deps --force-recreate worker
fi
echo "up to date: $version"
