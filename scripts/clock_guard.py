#!/usr/bin/env python3
"""Read-only verification that both nodes respect the intentional 2000 MHz cap.

The default checks the current SM clock (the value that matters under load).
Use ``--check-applications-clock`` when the site uses an explicit application
clock lock; the hardware's ``clocks.max`` value is only its physical ceiling.
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.q38_gb10.hardware import clock_check, parse_nvidia_smi_csv


QUERY = (
    "nvidia-smi --query-gpu=index,name,clocks.current.sm,clocks.applications.graphics,clocks.max.sm,"
    "power.draw,utilization.gpu,memory.used --format=csv"
)


def _capture(command: list[str]) -> tuple[int, str, str]:
    try:
        result = subprocess.run(command, check=False, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 127, "", str(exc)
    return result.returncode, result.stdout, result.stderr


def _node_report(command: list[str], expected: float, *, enforce_applications: bool) -> dict[str, Any]:
    returncode, stdout, stderr = _capture(command)
    report = clock_check(parse_nvidia_smi_csv(stdout), expected, enforce_applications=enforce_applications)
    report.update({"returncode": returncode, "stderr": stderr[-1000:]})
    if returncode != 0:
        report["passed"] = False
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected", type=float, default=2000)
    parser.add_argument("--worker-ssh", help="optional SSH target for the second Spark")
    parser.add_argument("--check-applications-clock", action="store_true", help="also require the configured applications clock not to exceed the cap")
    args = parser.parse_args()
    head = _node_report(shlex.split(QUERY), args.expected, enforce_applications=args.check_applications_clock)
    document: dict[str, Any] = {"expected_max_mhz": args.expected, "head": head}
    if args.worker_ssh:
        worker_query = [
            "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", args.worker_ssh,
            "sh", "-lc", shlex.quote(QUERY),
        ]
        document["worker"] = _node_report(worker_query, args.expected, enforce_applications=args.check_applications_clock)
    else:
        document["worker"] = {"status": "not-provided", "passed": False}
    document["passed"] = bool(document["head"].get("passed")) and bool(document["worker"].get("passed"))
    print(json.dumps(document, indent=2, sort_keys=True))
    return 0 if document["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
