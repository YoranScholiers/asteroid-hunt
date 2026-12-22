#!/usr/bin/env bash
# Local vision LLM for the lead-checker comparison (hunt/leadcheck.py). Takes the GPU lock in short turns, so searches
# go on in between; the model is loaded for a turn and gone again after it. Nothing leaves the machine: the model
# server runs without any network, the client shares its loopback.
#   scripts/leadcheck_llm.sh <model.gguf> <mmproj.gguf> <tag> [extra leadcheck llm options]
# Env: LLAMA_IMAGE (llama.cpp CUDA server, by digest), TURN_MIN (10), GAP_S (60), NGL (99), CTX (16384),
#      SRV_ARGS (more llama-server options), ONCE=1 (one turn only, for a trial with --limit: the loop would
#      otherwise go on until every lead is done)
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=$(realpath "$1"); MMPROJ=$(realpath "$2"); TAG=$3; shift 3
: "${LLAMA_IMAGE:?set LLAMA_IMAGE to the llama.cpp server image (name@sha256:...)}"
DATA_DIR=${DATA_DIR:-$(grep ^DATA_DIR= .env | cut -d= -f2)}
[ "$(dirname "$MODEL")" = "$(dirname "$MMPROJ")" ] || { echo "model and mmproj must be in one folder"; exit 2; }
DRV=$(cat /sys/module/nvidia/version)
H=/usr/lib/nvidia-host
SRV=leadcheck-llm-$$
stop() { docker rm -f "$SRV" >/dev/null 2>&1 || true; }
trap stop EXIT

turn() {
  docker run -d --name "$SRV" --network none --memory 10g \
    --device /dev/nvidia0 --device /dev/nvidiactl --device /dev/nvidia-uvm --device /dev/nvidia-uvm-tools \
    -v /usr/lib/libcuda.so.1:$H/libcuda.so.1:ro -v /usr/lib/libnvidia-ml.so.1:$H/libnvidia-ml.so.1:ro \
    -v /usr/lib/libnvidia-ptxjitcompiler.so.1:$H/libnvidia-ptxjitcompiler.so.1:ro \
    -v /usr/lib/libnvidia-nvvm.so.4:$H/libnvidia-nvvm.so.4:ro \
    -v /usr/lib/libnvidia-gpucomp.so:$H/libnvidia-gpucomp.so."$DRV":ro \
    -e LD_LIBRARY_PATH=$H:/app -v "$(dirname "$MODEL")":/models:ro "$LLAMA_IMAGE" \
    -m "/models/$(basename "$MODEL")" --mmproj "/models/$(basename "$MMPROJ")" --host 127.0.0.1 --port 8080 \
    -ngl "${NGL:-99}" -c "${CTX:-16384}" -np 1 --jinja ${SRV_ARGS:-} >/dev/null
  client() { docker run --rm --network "container:$SRV" --cpus 2 -e PYTHONPATH=/work -v "$PWD/hunt":/work/hunt:ro \
    -v "$DATA_DIR":/data:ro -v "$DATA_DIR/leadcheck":/data/leadcheck -w /work asteroid-hunt/kbmod:latest python "$@"; }
  local ok=
  for _ in $(seq 60); do
    docker exec "$SRV" true 2>/dev/null || break
    docker logs "$SRV" 2>&1 | grep -E "server is listening|listening on http" >/dev/null && { ok=1; break; }
    sleep 3
  done
  [ -n "$ok" ] || { docker logs --tail 40 "$SRV"; echo "model server did not start"; return 3; }
  client -m hunt.leadcheck llm --tag "$TAG" --minutes "${TURN_MIN:-10}" "${@}" | tee /tmp/leadcheck_turn_$$
}

while :; do
  while [ -e "$DATA_DIR/.gpu.pause" ]; do sleep 30; done      # "Pause GPU" on the dashboard
  exec 9<"$DATA_DIR/.gpu.lock"
  flock 9                                                     # the lock every search takes (hunt/gpulock.py)
  rc=0; turn "$@" || rc=$?
  stop
  flock -u 9; exec 9<&-
  [ $rc -eq 0 ] || exit $rc
  grep -q "^0 leads left" /tmp/leadcheck_turn_$$ && break
  [ -z "${ONCE:-}" ] || break
  sleep "${GAP_S:-60}"
done
rm -f /tmp/leadcheck_turn_$$
