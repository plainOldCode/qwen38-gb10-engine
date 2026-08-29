#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="/opt/q38-engine${PYTHONPATH:+:${PYTHONPATH}}"
exec "$@"
