#!/usr/bin/env bash
# Build both images with the SAME version tag, so server and worker always match.
#   scripts/build_images.sh            -> asteroid-hunt/server:<version> + :latest, asteroid-hunt/kbmod:<version> + :latest
#   scripts/build_images.sh server     -> only the small server image (fast)
#   scripts/save_server_image.sh       -> a .tar.gz of the server image to load on another machine (docker load)
set -euo pipefail
cd "$(dirname "$0")/.."
VERSION=$(git describe --always --dirty 2>/dev/null || echo dev)
targets=${1:-server worker}
for t in $targets; do
  name=$([ "$t" = worker ] && echo kbmod || echo server)
  echo "== building $t -> asteroid-hunt/$name:$VERSION"
  docker build --target "$t" --build-arg VERSION="$VERSION" -t "asteroid-hunt/$name:$VERSION" -t "asteroid-hunt/$name:latest" .
done
echo "built version $VERSION"
