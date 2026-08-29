#!/usr/bin/env python3
"""Evaluate saved correctness/performance evidence without contacting a server."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.q38_gb10.evidence import write_artifact
from engine.q38_gb10.gates import evaluate_correctness, evaluate_performance


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(value, dict) and isinstance(value.get("payload"), dict):
        value = value["payload"]
    if not isinstance(value, dict):
        raise ValueError(f"report must contain a JSON object: {path}")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bang", type=Path)
    parser.add_argument("--lifecycle", type=Path)
    parser.add_argument("--soak", type=Path)
    parser.add_argument("--throughput", type=Path)
    parser.add_argument("--required-cycles", type=int, default=100)
    parser.add_argument("--required-soak-seconds", type=int, default=8 * 60 * 60)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    correctness = evaluate_correctness(
        bang=_read(args.bang) if args.bang else None,
        lifecycle=_read(args.lifecycle) if args.lifecycle else None,
        soak=_read(args.soak) if args.soak else None,
        required_cycles=args.required_cycles,
        required_soak_seconds=args.required_soak_seconds,
    )
    performance = evaluate_performance(_read(args.throughput) if args.throughput else None)
    result = {"correctness": correctness, "performance": performance, "passed": correctness["passed"] and performance["passed"]}
    if args.output_dir:
        write_artifact(args.output_dir, "release-gate.json", result)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
