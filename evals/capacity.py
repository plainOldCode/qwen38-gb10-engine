#!/usr/bin/env python3
"""Verify paired configured/effective request capacity from rank logs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.q38_gb10.capacity import read_capacity_logs
from engine.q38_gb10.evidence import write_artifact


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head-log", type=Path, required=True)
    parser.add_argument("--worker-log", type=Path, required=True)
    parser.add_argument("--required-concurrency", type=int, default=6)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    result = read_capacity_logs(
        args.head_log,
        args.worker_log,
        required_concurrency=args.required_concurrency,
    )
    if args.output_dir:
        write_artifact(args.output_dir, "capacity.json", result)
    else:
        print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
