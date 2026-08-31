#!/usr/bin/env python3
"""Verify eager/graph token equivalence from saved run artifacts.

This module is a read-only M2 verifier.  It does not enable CUDA Graphs or
restart a service.  A producer records one eager and one graph report for the
same deterministic requests; this tool requires matching raw-token digests,
finite tensor checks, exact integer metadata, and the C1/C2/C4/effective-max
grow/shrink cases before declaring graph replay equivalent.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.q38_gb10.evidence import write_artifact


REQUIRED_CASES = frozenset({
    "c1-c2-c1",
    "c1-c4-c1",
    "c1-effective-max-c1",
})


def _unwrap(value: Any) -> Any:
    if isinstance(value, Mapping) and isinstance(value.get("payload"), Mapping):
        return value["payload"]
    return value


def _read(path: Path) -> dict[str, Any]:
    value = _unwrap(json.loads(path.read_text(encoding="utf-8")))
    if not isinstance(value, dict):
        raise ValueError(f"graph report must contain a JSON object: {path}")
    return value


def _check(name: str, passed: bool, observed: Any, required: Any) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "observed": observed, "required": required}


def _integer(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return default
    return default


def _digest(case: Mapping[str, Any]) -> str | None:
    value = case.get("token_ids_sha256", case.get("raw_token_ids_sha256"))
    if isinstance(value, str) and len(value) == 64:
        try:
            int(value, 16)
        except ValueError:
            return None
        return value
    return None


def _case_map(report: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    cases = report.get("cases", [])
    if not isinstance(cases, Sequence) or isinstance(cases, (str, bytes)):
        return {}
    return {
        str(case.get("name")): case
        for case in cases
        if isinstance(case, Mapping) and isinstance(case.get("name"), str)
    }


def _checks_pass(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(
        isinstance(item, Mapping)
        and item.get("passed") is True
        and item.get("nonfinite_values", 0) == 0
        and item.get("nonfinite_numeric_values", 0) == 0
        and not (isinstance(item.get("max_abs_error"), float) and not math.isfinite(item["max_abs_error"]))
        for item in value
    )


def _metadata(case: Mapping[str, Any]) -> Any:
    if "metadata" in case:
        return case["metadata"]
    return case.get("integer_metadata")


def compare_pair(eager: Mapping[str, Any], graph: Mapping[str, Any], *, label: str) -> dict[str, Any]:
    """Compare one eager-vs-graph pair and return an auditable report."""

    checks: list[dict[str, Any]] = []
    eager_cases = _case_map(eager)
    graph_cases = _case_map(graph)
    checks.extend(
        [
            _check(f"{label}-eager-status", eager.get("status") == "pass", eager.get("status"), "pass"),
            _check(f"{label}-graph-status", graph.get("status") == "pass", graph.get("status"), "pass"),
            _check(f"{label}-eager-no-graph", eager.get("graph_replayed") is False, eager.get("graph_replayed"), False),
            _check(f"{label}-graph-replayed", graph.get("graph_replayed") is True and _integer(graph.get("graph_replay_count", 0)) > 0, {"graph_replayed": graph.get("graph_replayed"), "count": graph.get("graph_replay_count")}, "true with count > 0"),
            _check(f"{label}-case-set", set(eager_cases) == set(graph_cases) and REQUIRED_CASES.issubset(set(graph_cases)), {"eager": sorted(eager_cases), "graph": sorted(graph_cases)}, sorted(REQUIRED_CASES)),
            _check(f"{label}-graph-fallbacks", _integer(graph.get("unexpected_eager_fallbacks", 0), default=1) == 0, graph.get("unexpected_eager_fallbacks"), 0),
        ]
    )
    for name in sorted(REQUIRED_CASES & set(eager_cases) & set(graph_cases)):
        left = eager_cases[name]
        right = graph_cases[name]
        prefix = f"{label}-{name}"
        left_digest, right_digest = _digest(left), _digest(right)
        left_metadata, right_metadata = _metadata(left), _metadata(right)
        tensor_checks = list(left.get("tensor_checks", [])) + list(right.get("tensor_checks", []))
        metadata_checks = list(left.get("metadata_checks", [])) + list(right.get("metadata_checks", []))
        checks.extend(
            [
                _check(f"{prefix}-request", isinstance(left.get("request_fingerprint"), str) and left.get("request_fingerprint") == right.get("request_fingerprint"), [left.get("request_fingerprint"), right.get("request_fingerprint")], "same request fingerprint"),
                _check(f"{prefix}-raw-token", left.get("raw_token_ids_observable") is True and right.get("raw_token_ids_observable") is True and left_digest is not None and left_digest == right_digest, [left_digest, right_digest], "same complete raw-token SHA-256"),
                _check(f"{prefix}-token-count", left.get("token_count_exact") is True and right.get("token_count_exact") is True and left.get("token_count") == right.get("token_count"), [left.get("token_count"), right.get("token_count")], "same exact completion count"),
                _check(f"{prefix}-nonfinite", left.get("nonfinite_numeric_values") == 0 and right.get("nonfinite_numeric_values") == 0, [left.get("nonfinite_numeric_values"), right.get("nonfinite_numeric_values")], [0, 0]),
                _check(f"{prefix}-tensor-checks", _checks_pass(tensor_checks), len(tensor_checks), "all eager/graph tensor checks pass"),
                _check(f"{prefix}-integer-metadata", left_metadata is not None and left_metadata == right_metadata and (_checks_pass(metadata_checks) if metadata_checks else True), [left_metadata, right_metadata], "bit-exact metadata and passing metadata checks"),
            ]
        )
    return {
        "label": label,
        "status": "pass" if checks and all(item["passed"] for item in checks) else "fail",
        "checks": checks,
        "eager_profile": eager.get("profile"),
        "graph_profile": graph.get("profile"),
    }


def compare_pairs(pairs: Sequence[tuple[Mapping[str, Any], Mapping[str, Any], str]]) -> dict[str, Any]:
    results = [compare_pair(eager, graph, label=label) for eager, graph, label in pairs]
    checks = [check for result in results for check in result["checks"]]
    return {
        "case": "M2-graph-eager-equivalence",
        "status": "pass" if results and all(result["status"] == "pass" for result in results) else "fail",
        "pairs": results,
        "checks": checks,
        "required_cases": sorted(REQUIRED_CASES),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", action="append", required=True, metavar="EAGER:GRAPH", help="saved eager.json:graph.json pair; repeat for A0/A2 and A1/A3")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    pairs: list[tuple[Mapping[str, Any], Mapping[str, Any], str]] = []
    try:
        for index, spec in enumerate(args.pair, 1):
            eager_path, separator, graph_path = spec.partition(":")
            if not separator or not eager_path or not graph_path:
                raise ValueError("--pair must be EAGER_JSON:GRAPH_JSON")
            pairs.append((_read(Path(eager_path)), _read(Path(graph_path)), f"pair-{index}"))
        result = compare_pairs(pairs)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        result = {"case": "M2-graph-eager-equivalence", "status": "fail", "pairs": [], "checks": [], "error": f"{type(exc).__name__}: {exc}"}
    if args.output_dir:
        write_artifact(args.output_dir, "graph-equivalence.json", result)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
