#!/usr/bin/env bash
set -euo pipefail

echo "== host NCCL libraries =="
for path in "${NCCL_HOST_DIR:-${HOME}/nccl-2.30.7}/libnccl.so.2.30.7" \
            "${NCCL_HOST_DIR:-${HOME}/nccl-2.30.7}/libnccl.so.2"; do
  if [[ -f "${path}" ]]; then
    sha256sum "${path}"
  else
    echo "missing ${path}"
  fi
done
echo "== running Qwen containers =="
docker ps --filter name=qwen38 --format 'table {{.Names}}\t{{.Status}}\t{{.Image}}' || true
for container in qwen38-flash-next-head qwen38-flash-next-worker; do
  if docker ps --format '{{.Names}}' | grep -qx "${container}"; then
    echo "-- ${container} --"
    docker exec "${container}" bash -lc 'python3 -c "import torch; print(\"torch_nccl=\", torch.cuda.nccl.version())"; grep -ao "libnccl.so[^ ]*" /proc/1/maps | sort -u' || true
  fi
done
