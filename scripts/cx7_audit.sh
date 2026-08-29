#!/usr/bin/env bash
set -euo pipefail

WORKER_SSH="${WORKER_SSH:-spark2}"
HEAD_IF="${HEAD_CX7_IF:-enp1s0f1np1}"
WORKER_IF="${WORKER_CX7_IF:-enp1s0f0np0}"
echo "== head ${HEAD_IF} =="
ip -details link show dev "${HEAD_IF}"
echo "== worker ${WORKER_SSH} ${WORKER_IF} =="
ssh -o BatchMode=yes -o ConnectTimeout=10 "${WORKER_SSH}" "ip -details link show dev '${WORKER_IF}'"
