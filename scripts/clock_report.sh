#!/usr/bin/env bash
set -euo pipefail

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi is unavailable" >&2
  exit 2
fi
nvidia-smi --query-gpu=index,name,clocks.current.graphics,clocks.current.sm,clocks.applications.graphics,clocks.max.sm,power.draw,utilization.gpu,memory.used --format=csv,noheader,nounits
