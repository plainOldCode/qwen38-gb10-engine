#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BASE_IMAGE="${BASE_IMAGE:-qwen38-flashnext-dspark:local}"
IMAGE_TAG="${IMAGE_TAG:-qwen38-gb10-engine:local}"

cd "${REPO_ROOT}"
python3 runtime/verify_vendor.py --image "${BASE_IMAGE}"
exec docker build --pull=false --build-arg "BASE_IMAGE=${BASE_IMAGE}" --tag "${IMAGE_TAG}" --file runtime/Dockerfile .
