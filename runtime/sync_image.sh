#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-qwen38-gb10-engine:local}"
WORKER_SSH="${WORKER_SSH:-${Q38_WORKER_SSH:-gx10-02@192.168.100.11}}"
TAR_PATH="$(mktemp -p /tmp q38-engine-image.XXXXXX.tar)"
cleanup() { rm -f "${TAR_PATH}"; }
trap cleanup EXIT

echo "saving ${IMAGE} on head"
docker image inspect "${IMAGE}" >/dev/null
docker save "${IMAGE}" -o "${TAR_PATH}"
echo "loading ${IMAGE} on ${WORKER_SSH}"
scp -o BatchMode=yes -o ConnectTimeout=10 "${TAR_PATH}" "${WORKER_SSH}:/tmp/q38-engine-image.tar"
ssh -o BatchMode=yes -o ConnectTimeout=10 "${WORKER_SSH}" "docker load -i /tmp/q38-engine-image.tar && rm -f /tmp/q38-engine-image.tar"
echo "image synchronized: ${IMAGE}"
