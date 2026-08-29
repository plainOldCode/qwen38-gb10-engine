#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="/opt/q38-engine${PYTHONPATH:+:${PYTHONPATH}}"

# Keep credentials out of generated Docker/SSH argv.  Docker's ``-e
# Q38_API_KEY`` imports the operator's process environment and this wrapper
# turns it into the native SGLang flag only inside the container.  Explicit
# --api-key arguments (for a controlled diagnostic) remain authoritative.
if [[ "${Q38_API_KEY:-}" != "" ]]; then
  has_api_key=0
  for argument in "$@"; do
    if [[ "${argument}" == "--api-key" || "${argument}" == --api-key=* ]]; then
      has_api_key=1
      break
    fi
  done
  if (( has_api_key == 0 )); then
    set -- "$@" --api-key "${Q38_API_KEY}"
  fi
fi

exec "$@"
