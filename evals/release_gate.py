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
    # ``collect_artifacts.py`` stores provenance as a file inside a bundle.
    # Accept that reviewed bundle directly instead of silently treating it as
    # a report with no runtime-equality fields.
    if isinstance(value, dict) and "runtime_equality" not in value and isinstance(value.get("files"), list):
        for entry in value["files"]:
            if not isinstance(entry, dict):
                continue
            relative = entry.get("path")
            if not isinstance(relative, str) or not relative.endswith("provenance.json"):
                continue
            candidate = path.parent / relative
            if candidate.is_file():
                nested = json.loads(candidate.read_text(encoding="utf-8"))
                if isinstance(nested, dict) and isinstance(nested.get("payload"), dict):
                    nested = nested["payload"]
                if isinstance(nested, dict):
                    value = nested
                break
    if not isinstance(value, dict):
        raise ValueError(f"report must contain a JSON object: {path}")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bang", type=Path)
    parser.add_argument("--lifecycle", type=Path)
    parser.add_argument("--soak", type=Path)
    parser.add_argument("--stream", type=Path)
    parser.add_argument("--tool", type=Path)
    parser.add_argument("--issue", type=Path, help="exact public issue-shaped regression artifact")
    parser.add_argument("--qsa", type=Path, help="optimized QSA numerical parity artifact")
    parser.add_argument("--jit", type=Path, help="post-ready paired JIT audit artifact")
    parser.add_argument("--warmup", type=Path)
    parser.add_argument("--provenance", type=Path)
    parser.add_argument("--restart", type=Path, help="M0 deterministic request restart-stability artifact")
    parser.add_argument("--graph-equivalence", type=Path, help="M2 eager/graph token-equivalence artifact")
    parser.add_argument("--capacity", type=Path, help="paired configured/effective state-capacity artifact")
    parser.add_argument("--throughput", type=Path)
    parser.add_argument("--required-cycles", type=int, default=100)
    parser.add_argument("--required-soak-seconds", type=int, default=8 * 60 * 60)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    correctness = evaluate_correctness(
        bang=_read(args.bang) if args.bang else None,
        lifecycle=_read(args.lifecycle) if args.lifecycle else None,
        soak=_read(args.soak) if args.soak else None,
        stream=_read(args.stream) if args.stream else None,
        tool=_read(args.tool) if args.tool else None,
        issue=_read(args.issue) if args.issue else None,
        qsa=_read(args.qsa) if args.qsa else None,
        jit=_read(args.jit) if args.jit else None,
        warmup=_read(args.warmup) if args.warmup else None,
        provenance=_read(args.provenance) if args.provenance else None,
        restart=_read(args.restart) if args.restart else None,
        graph_equivalence=_read(args.graph_equivalence) if args.graph_equivalence else None,
        required_cycles=args.required_cycles,
        required_soak_seconds=args.required_soak_seconds,
    )
    throughput = _read(args.throughput) if args.throughput else None
    if args.capacity:
        capacity = _read(args.capacity)
        throughput = dict(throughput or {})
        throughput["capacity"] = capacity
    performance = evaluate_performance(throughput)
    result = {"correctness": correctness, "performance": performance, "passed": correctness["passed"] and performance["passed"]}
    if args.output_dir:
        write_artifact(args.output_dir, "release-gate.json", result)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
