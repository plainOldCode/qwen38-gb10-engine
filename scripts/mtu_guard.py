#!/usr/bin/env python3
"""Read-only verification that both CX7 links support MTU 9000."""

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

from engine.q38_gb10.network import LinkSample, mtu_check, parse_mtu


def _capture(command: list[str]) -> tuple[int, str, str]:
    try:
        completed = subprocess.run(command, check=False, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 127, "", str(exc)
    return completed.returncode, completed.stdout, completed.stderr


def _node(command: list[str], interface: str, expected: int) -> dict[str, Any]:
    returncode, stdout, stderr = _capture(command)
    sample = parse_mtu(stdout, interface=interface, source="sysfs")
    result = mtu_check([sample], expected)
    result.update({"returncode": returncode, "stderr": stderr[-1000:]})
    if returncode != 0:
        result["passed"] = False
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected", type=int, default=9000)
    parser.add_argument("--head-interface", default="enp1s0f0np0")
    parser.add_argument("--worker-interface", default="enp1s0f0np0")
    parser.add_argument("--worker-ssh")
    args = parser.parse_args()
    head_command = ["cat", f"/sys/class/net/{args.head_interface}/mtu"]
    head = _node(head_command, args.head_interface, args.expected)
    document: dict[str, Any] = {"expected_min_mtu": args.expected, "head": head}
    if args.worker_ssh:
        worker_path = f"/sys/class/net/{args.worker_interface}/mtu"
        worker_command = [
            "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", args.worker_ssh,
            "sh", "-lc", shlex.quote(f"cat {shlex.quote(worker_path)}"),
        ]
        document["worker"] = _node(worker_command, args.worker_interface, args.expected)
    else:
        document["worker"] = {"status": "not-provided", "passed": False}
    document["passed"] = bool(document["head"].get("passed")) and bool(document["worker"].get("passed"))
    print(json.dumps(document, indent=2, sort_keys=True))
    return 0 if document["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
