#!/usr/bin/env python3
"""Verify deterministic request stability across a clean restart.

The verifier is deliberately side-effect free: it consumes four saved
snapshots (head/worker, before/after) and never restarts a service itself.
Snapshots may be ordinary JSON or the redacted ``write_artifact`` envelope.
The request body is not stored; callers provide a rendered-prompt/request
fingerprint and a complete raw-token digest instead.

The resulting report is an M0 evidence artifact.  A missing fingerprint,
truncated token list, or absent paired source/kernel provenance is an explicit
failure rather than an inferred pass from matching decoded text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Mapping

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.q38_gb10.evidence import write_artifact


def _unwrap(value: Any) -> Any:
    if isinstance(value, Mapping) and isinstance(value.get("payload"), Mapping):
        return value["payload"]
    return value


def _read(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    value = _unwrap(value)
    if not isinstance(value, dict):
        raise ValueError(f"snapshot must contain a JSON object: {path}")
    return value


def _first(mapping: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        value = mapping.get(key)
        if value is not None:
            return value
    return None


def _token_digest(snapshot: Mapping[str, Any]) -> str | None:
    digest = _first(snapshot, "token_ids_sha256", "raw_token_ids_sha256", "completion_token_ids_sha256")
    if isinstance(digest, str) and len(digest) == 64:
        try:
            int(digest, 16)
        except ValueError:
            pass
        else:
            return digest
    token_ids = snapshot.get("token_ids")
    # ``write_artifact`` intentionally keeps only a bounded prefix.  Do not
    # hash that prefix as if it were the complete deterministic completion.
    if snapshot.get("token_ids_complete") is not True or not isinstance(token_ids, list):
        return None
    try:
        encoded = ",".join(str(int(token)) for token in token_ids).encode("ascii")
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(encoded).hexdigest()


def _request_fingerprint(snapshot: Mapping[str, Any]) -> str | None:
    value = _first(
        snapshot,
        "request_fingerprint",
        "rendered_prompt_sha256",
        "prompt_sha256",
        "input_sha256",
    )
    return value if isinstance(value, str) and len(value) == 64 else None


def _source_hashes(snapshot: Mapping[str, Any]) -> dict[str, str] | None:
    source = snapshot.get("source")
    source = source if isinstance(source, Mapping) else snapshot
    result: dict[str, str] = {}
    for key in ("inventory_sha256", "source_inventory_sha256", "diff_sha256", "kernel_hashes_sha256"):
        value = source.get(key)
        if isinstance(value, str) and value:
            result[key] = value
    kernel_hashes = source.get("kernel_hashes")
    if isinstance(kernel_hashes, Mapping):
        result["kernel_hashes"] = json.dumps(dict(kernel_hashes), sort_keys=True, separators=(",", ":"))
    return result or None


def _runtime_hashes(snapshot: Mapping[str, Any]) -> dict[str, str] | None:
    runtime = snapshot.get("runtime")
    runtime = runtime if isinstance(runtime, Mapping) else snapshot
    result: dict[str, str] = {}
    for key in ("image_id", "image_digest", "nccl_sha256", "runtime_nccl_sha256"):
        value = runtime.get(key)
        if isinstance(value, str) and value:
            result[key] = value
    return result or None


def _snapshot_summary(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "status": snapshot.get("status"),
        "request_fingerprint": _request_fingerprint(snapshot),
        "token_ids_sha256": _token_digest(snapshot),
        "token_count": snapshot.get("token_count", snapshot.get("completion_tokens")),
        "token_count_exact": snapshot.get("token_count_exact"),
        "raw_token_ids_observable": snapshot.get("raw_token_ids_observable"),
        "nonfinite_numeric_values": snapshot.get("nonfinite_numeric_values"),
        "source_hashes": _source_hashes(snapshot),
        "runtime_hashes": _runtime_hashes(snapshot),
    }


def _check(name: str, passed: bool, observed: Any, required: Any) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "observed": observed, "required": required}


def _pair_checks(before: Mapping[str, Any], after: Mapping[str, Any], label: str) -> list[dict[str, Any]]:
    before_summary = _snapshot_summary(before)
    after_summary = _snapshot_summary(after)
    checks: list[dict[str, Any]] = []
    checks.append(_check(f"{label}-status", before.get("status") == "pass" and after.get("status") == "pass", [before.get("status"), after.get("status")], ["pass", "pass"]))
    checks.append(_check(f"{label}-request-fingerprint", before_summary["request_fingerprint"] is not None and before_summary["request_fingerprint"] == after_summary["request_fingerprint"], [before_summary["request_fingerprint"], after_summary["request_fingerprint"]], "same 64-hex fingerprint"))
    checks.append(_check(f"{label}-raw-token-observable", before.get("raw_token_ids_observable") is True and after.get("raw_token_ids_observable") is True, [before.get("raw_token_ids_observable"), after.get("raw_token_ids_observable")], [True, True]))
    checks.append(_check(f"{label}-token-count-exact", before.get("token_count_exact") is True and after.get("token_count_exact") is True, [before.get("token_count_exact"), after.get("token_count_exact")], [True, True]))
    checks.append(_check(f"{label}-token-count", before_summary["token_count"] is not None and before_summary["token_count"] == after_summary["token_count"], [before_summary["token_count"], after_summary["token_count"]], "same completion token count"))
    checks.append(_check(f"{label}-token-digest", before_summary["token_ids_sha256"] is not None and before_summary["token_ids_sha256"] == after_summary["token_ids_sha256"], [before_summary["token_ids_sha256"], after_summary["token_ids_sha256"]], "same complete raw-token SHA-256"))
    checks.append(_check(f"{label}-nonfinite", before_summary["nonfinite_numeric_values"] == 0 and after_summary["nonfinite_numeric_values"] == 0, [before_summary["nonfinite_numeric_values"], after_summary["nonfinite_numeric_values"]], [0, 0]))
    checks.append(_check(f"{label}-source-hashes", before_summary["source_hashes"] is not None and before_summary["source_hashes"] == after_summary["source_hashes"], [before_summary["source_hashes"], after_summary["source_hashes"]], "same source/kernel hashes"))
    checks.append(_check(f"{label}-runtime-hashes", before_summary["runtime_hashes"] is not None and before_summary["runtime_hashes"] == after_summary["runtime_hashes"], [before_summary["runtime_hashes"], after_summary["runtime_hashes"]], "same image/runtime hashes"))
    return checks


def compare_snapshots(
    *,
    head_before: Mapping[str, Any],
    head_after: Mapping[str, Any],
    worker_before: Mapping[str, Any],
    worker_after: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare deterministic request and provenance snapshots."""

    checks = _pair_checks(head_before, head_after, "head-restart")
    checks.extend(_pair_checks(worker_before, worker_after, "worker-restart"))
    before_head = _snapshot_summary(head_before)
    before_worker = _snapshot_summary(worker_before)
    after_head = _snapshot_summary(head_after)
    after_worker = _snapshot_summary(worker_after)
    checks.extend(
        [
            _check("before-ranks-request", before_head["request_fingerprint"] is not None and before_head["request_fingerprint"] == before_worker["request_fingerprint"], [before_head["request_fingerprint"], before_worker["request_fingerprint"]], "same request fingerprint"),
            _check("after-ranks-request", after_head["request_fingerprint"] is not None and after_head["request_fingerprint"] == after_worker["request_fingerprint"], [after_head["request_fingerprint"], after_worker["request_fingerprint"]], "same request fingerprint"),
            _check("before-ranks-token-digest", before_head["token_ids_sha256"] is not None and before_head["token_ids_sha256"] == before_worker["token_ids_sha256"], [before_head["token_ids_sha256"], before_worker["token_ids_sha256"]], "same raw-token SHA-256"),
            _check("after-ranks-token-digest", after_head["token_ids_sha256"] is not None and after_head["token_ids_sha256"] == after_worker["token_ids_sha256"], [after_head["token_ids_sha256"], after_worker["token_ids_sha256"]], "same raw-token SHA-256"),
            _check("before-ranks-token-count", before_head["token_count"] is not None and before_head["token_count"] == before_worker["token_count"], [before_head["token_count"], before_worker["token_count"]], "same completion token count"),
            _check("after-ranks-token-count", after_head["token_count"] is not None and after_head["token_count"] == after_worker["token_count"], [after_head["token_count"], after_worker["token_count"]], "same completion token count"),
            _check("before-ranks-source-hashes", before_head["source_hashes"] is not None and before_head["source_hashes"] == before_worker["source_hashes"], [before_head["source_hashes"], before_worker["source_hashes"]], "same source/kernel hashes"),
            _check("after-ranks-source-hashes", after_head["source_hashes"] is not None and after_head["source_hashes"] == after_worker["source_hashes"], [after_head["source_hashes"], after_worker["source_hashes"]], "same source/kernel hashes"),
        ]
    )
    return {
        "case": "M0-restart-stability",
        "status": "pass" if checks and all(item["passed"] for item in checks) else "fail",
        "checks": checks,
        "snapshots": {
            "head_before": before_head,
            "head_after": after_head,
            "worker_before": before_worker,
            "worker_after": after_worker,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head-before", type=Path, required=True)
    parser.add_argument("--head-after", type=Path, required=True)
    parser.add_argument("--worker-before", type=Path, required=True)
    parser.add_argument("--worker-after", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    try:
        result = compare_snapshots(
            head_before=_read(args.head_before),
            head_after=_read(args.head_after),
            worker_before=_read(args.worker_before),
            worker_after=_read(args.worker_after),
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        result = {"case": "M0-restart-stability", "status": "fail", "checks": [], "error": f"{type(exc).__name__}: {exc}"}
    if args.output_dir:
        write_artifact(args.output_dir, "restart-stability.json", result)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
