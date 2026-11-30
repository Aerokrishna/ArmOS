#!/bin/bash
# Usage: docker/thor/dev.sh build | up | shell | down
set -e
cd "$(dirname "$0")"
# HOST_GID: primary group from passwd, so it is right under `sg docker` too.
export HOST_UID=$(id -u) HOST_GID=$(id -g "$(id -un)") HOST_USER=$(id -un)
case "$1" in
  build) docker compose build ;;
  up)    docker compose up -d ;;
  shell) docker compose exec armos bash ;;
  down)  docker compose down ;;
  *) echo "usage: $0 build|up|shell|down"; exit 1 ;;
esac
