#!/usr/bin/env bash
# Write the small server image to a file, to copy to a machine without the repo (e.g. a NAS) and `docker load` there.
set -euo pipefail
cd "$(dirname "$0")/.."
VERSION=$(docker image inspect asteroid-hunt/server:latest --format '{{index .Config.Labels "org.opencontainers.image.version"}}')
out=${1:-asteroid-hunt-server-$VERSION.tar.gz}
docker save "asteroid-hunt/server:$VERSION" | gzip > "$out"
echo "$out ($(du -h "$out" | cut -f1)); on the other machine: gunzip -c $out | docker load"
