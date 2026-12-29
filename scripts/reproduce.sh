#!/usr/bin/env bash
# Repeat one of our searches on known asteroids and compare it with our result (docs/reproduce.md):
#   scripts/reproduce.sh [--cpu] [--tests] [--ask-jpl]
# Builds the software image if it is not there yet, downloads the example's images (123 MB, once), searches them and
# prints what is the same and what differs. Needs only Docker; an NVIDIA graphics card makes it faster.
#   --cpu      don't use a graphics card (chosen automatically when there is none)
#   --tests    also repeat the two control tests (image times shuffled, planted fakes)
#   --ask-jpl  ask JPL for the asteroids' positions now, instead of using the stored ones
# Settings: REPRODUCE_DATA = folder for images and results (default ~/asteroid-hunt-reproduce);
#           REPRODUCE_IMAGE = use this Docker image instead of building one.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${REPRODUCE_DATA:-$HOME/asteroid-hunt-reproduce}
IMAGE=${REPRODUCE_IMAGE:-asteroid-hunt/reproduce:latest}
CPU=0
ARGS=()
for a in "$@"; do
  case "$a" in
    --cpu) CPU=1 ;;
    -h|--help) sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) ARGS+=("$a") ;;
  esac
done
command -v docker >/dev/null || { echo "Docker is needed: https://docs.docker.com/engine/install/"; exit 2; }
mkdir -p "$DATA"

smi=$(command -v nvidia-smi || ls /usr/lib/wsl/lib/nvidia-smi 2>/dev/null || true)
cap=$([ -n "$smi" ] && "$smi" --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | awk 'NR == 1 {print $1}' || true)
if [ "$CPU" = 0 ] && [ -z "$cap" ]; then
  echo "No NVIDIA graphics card found: searching on the processor (slower, same steps)."
  CPU=1
fi

# How the container reaches the graphics card
GPU=()
if [ "$CPU" = 0 ]; then
  if [[ "$(docker info 2>/dev/null)" =~ (Runtimes:[^$'\n']*nvidia|nvidia\.com/gpu) ]] || [ -d /usr/lib/wsl/lib ]; then
    GPU=(--gpus all)                       # NVIDIA Container Toolkit, or Docker Desktop
  else                                     # plain Linux without the toolkit: hand over the driver's own files
    for d in /dev/nvidia0 /dev/nvidiactl /dev/nvidia-uvm; do
      [ -e "$d" ] || { echo "$d is missing: is the NVIDIA driver running? (or use --cpu)"; exit 2; }
      GPU+=(--device "$d")
    done
    for l in libcuda.so.1 libnvidia-ml.so.1 libnvidia-ptxjitcompiler.so.1 libnvidia-nvvm.so.4; do
      f=$(ldconfig -p | awk -v l="$l" '$1 == l && /x86-64/ && !n++ {print $NF}')
      [ -n "$f" ] && GPU+=(-v "$f:/usr/lib/nvidia-host/$l:ro")
    done
    # this one is loaded by its full name, which holds the driver version
    f=$(ldconfig -p | awk '$1 ~ /^libnvidia-gpucomp\.so/ && /x86-64/ && !n++ {print $NF}')
    [ -n "$f" ] && f=$(readlink -f "$f") && GPU+=(-v "$f:/usr/lib/nvidia-host/$(basename "$f"):ro")
    GPU+=(-e LD_LIBRARY_PATH=/usr/lib/nvidia-host)
  fi
else
  GPU=(-e HUNT_DEVICE=cpu)
fi

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "Building the software image: 10-40 minutes, about 23 GB on disk. Only the first time."
  BUILD=(--build-arg "UID=$(id -u)" --build-arg "GID=$(id -g)")
  if [ -n "$cap" ]; then BUILD+=(--build-arg "CUDA_ARCH=${cap/./}"); fi
  if [ -n "$cap" ] && [ "${cap%%.*}" -ge 10 ]; then       # RTX 50 cards need CUDA 12.8
    BUILD+=(--build-arg CUDA_IMAGE=nvidia/cuda:12.8.1-devel-ubuntu24.04)
  fi
  docker build --target worker "${BUILD[@]}" -t "$IMAGE" .
fi

exec docker run --rm --user "$(id -u):$(id -g)" --shm-size 2g -e HOME=/tmp -e PYTHONPATH=/work \
  -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 -e PYTHONWARNINGS=ignore::RuntimeWarning "${GPU[@]}" \
  -v "$PWD:/work:ro" -v "$DATA:/data" -w /work "$IMAGE" python -m hunt.reproduce "${ARGS[@]}"
