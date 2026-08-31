#!/usr/bin/env python3
"""Fail-closed post-ready compiler-cache/JIT audit.

The warmup ladder is allowed to populate compiler caches.  Once readiness has
been established, this audit replays the same deterministic shape family and
requires that no new or modified cache entry appears unless its complete
path is explicitly documented with ``--allow-entry-prefix`` or belongs to the
narrow, shape-specialized ``triton-causal-conv1d`` family.  It checks both
Spark cache roots when ``--worker-ssh`` is supplied and records exact prompt
counts plus provider non-finite evidence.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterable, Mapping

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.q38_gb10.cache import CacheRoot, CacheSnapshot, postcondition, snapshot, snapshot_remote
from engine.q38_gb10.evidence import nonfinite_paths, write_artifact
from evals.throughput_energy import _benchmark_prompt
from scripts.warmup import _cache_path, request


DEFAULT_SHAPES = (128, 1024, 4096, 16384)
DEFAULT_CACHE_ROOTS = ("triton",)
# Causal-conv is shape-specialized by Triton.  A new hash directory for this
# family after readiness is therefore expected when a production shape was not
# in the bounded warmup ladder.  Keep the allow-list deliberately narrow: only
# the two known kernel entry points and their compiler artifacts are exempt.
# Any other new/changed entry (including a different Triton kernel) remains a
# fail-closed audit failure.
DEFAULT_ALLOWED_FAMILIES = (
    "triton-causal-conv1d",
)
_ALLOWED_FAMILY_PATTERNS = {
    "triton-causal-conv1d": re.compile(
        r"triton/[^/]+/(?:_causal_conv1d_(?:fwd|update)_kernel|"
        r"__grp___causal_conv1d_(?:fwd|update)_kernel)\."
        r"(?:cubin|json|llir|ptx|source|ttgir|ttir)$"
    ),
}


def _roots() -> list[CacheRoot]:
    """Resolve the same six durable cache roots used by the launcher."""

    return [
        CacheRoot("triton", _cache_path(q38_name="Q38_TRITON_CACHE", runtime_name="TRITON_CACHE_DIR", fallback=".cache/q38-engine/triton")),
        CacheRoot("flashinfer", _cache_path(q38_name="Q38_FLASHINFER_CACHE", runtime_name="FLASHINFER_CACHE_DIR", fallback=".cache/q38-engine/flashinfer")),
        CacheRoot("tilelang", _cache_path(q38_name="Q38_TILELANG_CACHE", runtime_name="TILELANG_CACHE_DIR", fallback=".cache/q38-engine/tilelang")),
        CacheRoot("cutlass", _cache_path(q38_name="Q38_CUTLASS_CACHE", runtime_name="CUTLASS_CACHE_DIR", fallback=".cache/q38-engine/cutlass")),
        CacheRoot("torch_extensions", _cache_path(q38_name="Q38_TORCH_EXTENSIONS_CACHE", runtime_name="TORCH_EXTENSIONS_DIR", fallback=".cache/q38-engine/torch_extensions")),
        CacheRoot("inductor", _cache_path(q38_name="Q38_INDUCTOR_CACHE", runtime_name="TORCHINDUCTOR_CACHE_DIR", fallback=".cache/q38-engine/inductor")),
    ]


def _health(base_url: str, api_key: str | None) -> dict[str, Any]:
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    request_obj = urllib.request.Request(root + "/health", method="GET")
    if api_key:
        request_obj.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(request_obj, timeout=10) as response:
            return {"available": True, "healthy": 200 <= response.status < 300, "http_status": response.status}
    except urllib.error.HTTPError as exc:
        return {"available": True, "healthy": False, "http_status": exc.code}
    except (OSError, urllib.error.URLError, TimeoutError) as exc:
        return {"available": False, "healthy": False, "error": f"{type(exc).__name__}: {exc}"}


def _allowed(path: str, prefixes: Iterable[str]) -> bool:
    return any(path.startswith(prefix) for prefix in prefixes)


def _allowed_family(path: str, families: Iterable[str]) -> str | None:
    """Return the documented family matching *path*, if any.

    Matching is by complete cache-entry path rather than a loose substring so
    an unrelated file cannot be smuggled through an allowed family name.
    """

    for family in families:
        key = str(family)
        pattern = _ALLOWED_FAMILY_PATTERNS.get(key)
        if pattern is not None and pattern.fullmatch(path):
            return key
    return None


def classify_post_ready_changes(
    result: Mapping[str, Any],
    *,
    allowed_prefixes: Iterable[str] = (),
    allowed_families: Iterable[str] = DEFAULT_ALLOWED_FAMILIES,
) -> dict[str, Any]:
    """Return bounded changed-entry evidence and fail-closed classification."""

    prefixes = tuple(str(prefix) for prefix in allowed_prefixes if str(prefix))
    families = tuple(
        str(family)
        for family in allowed_families
        if str(family) in _ALLOWED_FAMILY_PATTERNS
    )
    observed = sorted({
        str(entry)
        for key in ("new_entries", "changed_entries")
        for entry in (result.get(key, []) if isinstance(result.get(key, []), list) else [])
    })
    documented = {
        entry: ("prefix", next(prefix for prefix in prefixes if _allowed(entry, (prefix,))))
        for entry in observed
        if _allowed(entry, prefixes)
    }
    documented.update(
        {
            entry: ("family", _allowed_family(entry, families))
            for entry in observed
            if entry not in documented and _allowed_family(entry, families) is not None
        }
    )
    unexpected = [entry for entry in observed if entry not in documented]
    # ``cache.postcondition`` intentionally marks every new/changed entry as
    # unexpected when ``allow_new_entries=False``.  Re-evaluate that one
    # dimension here after applying the explicitly documented prefixes while
    # retaining the fail-closed required-root/error checks.
    missing = result.get("missing_required_roots", [])
    base_ok = not missing and not result.get("error")
    return {
        "observed_entries": observed,
        "allowed_prefixes": list(prefixes),
        "allowed_families": list(families),
        "documented_entries": [
            {"entry": entry, "kind": kind, "rule": rule}
            for entry, (kind, rule) in sorted(documented.items())
        ],
        "unexpected_entries": unexpected,
        "passed": base_ok and not unexpected,
    }


def _record_shape(
    *,
    base_url: str,
    model: str,
    shape: int,
    api_key: str | None,
    max_tokens: int,
) -> tuple[dict[str, Any], int]:
    prompt, prompt_tokens, exact = _benchmark_prompt(shape)
    started = time.monotonic()
    try:
        response = request(base_url, model, prompt, api_key=api_key, max_tokens=max_tokens)
    except Exception as exc:  # preserve all shape failures in the artifact
        return {
            "shape": shape,
            "prompt_tokens": prompt_tokens,
            "prompt_token_count_exact": exact,
            "elapsed_s": time.monotonic() - started,
            "error": f"{type(exc).__name__}: {exc}",
        }, 1
    numeric_errors = len(nonfinite_paths(response))
    return {
        "shape": shape,
        "prompt_tokens": prompt_tokens,
        "prompt_token_count_exact": exact,
        "elapsed_s": time.monotonic() - started,
        "usage": response.get("usage", {}),
        "nonfinite_numeric_values": numeric_errors,
    }, numeric_errors


def run_audit(
    *,
    base_url: str,
    model: str,
    shapes: Iterable[int],
    max_tokens: int,
    api_key: str | None,
    required_cache_roots: Iterable[str],
    worker_ssh: str | None,
    worker_cache_base: str | None,
    allowed_entry_prefixes: Iterable[str] = (),
    allowed_families: Iterable[str] = DEFAULT_ALLOWED_FAMILIES,
) -> dict[str, Any]:
    roots = _roots()
    required = tuple(str(name) for name in required_cache_roots if str(name))
    shape_values = tuple(int(shape) for shape in shapes)
    contracts = []
    for shape in shape_values:
        _prompt, count, exact = _benchmark_prompt(shape)
        contracts.append({"shape": shape, "prompt_tokens": count, "exact": exact})
    manifest: dict[str, Any] = {
        "case": "post-ready-jit-audit",
        "base_url": base_url,
        "model": model,
        "shapes": list(shape_values),
        "max_tokens": max_tokens,
        "required_cache_roots": list(required),
        "prompt_token_source": "deterministic target prompt; exact with Q38_TOKENIZER_PATH, otherwise four-character estimate",
        "shape_token_contracts": contracts,
        "worker_ssh": worker_ssh,
        "worker_cache_base": worker_cache_base,
        "cache_scope": "head+worker" if worker_ssh else "head-only",
        "allowed_entry_prefixes": [str(prefix) for prefix in allowed_entry_prefixes if str(prefix)],
        "allowed_families": [str(family) for family in allowed_families if str(family)],
    }
    api_before = _health(base_url, api_key)
    before_head = snapshot(roots)
    before_worker: CacheSnapshot | None = None
    worker_error: str | None = None
    worker_roots: list[CacheRoot] | None = None
    if worker_ssh:
        if not worker_cache_base:
            worker_error = "--worker-cache-base or Q38_WORKER_CACHE_DIR is required with --worker-ssh"
        else:
            worker_roots = [CacheRoot(root.name, Path(worker_cache_base) / root.name) for root in roots]
            try:
                before_worker = snapshot_remote(worker_ssh, worker_roots)
            except RuntimeError as exc:
                worker_error = str(exc)

    records: list[dict[str, Any]] = []
    request_errors: list[dict[str, Any]] = []
    nonfinite_numeric_values = 0
    for shape in shape_values:
        record, numeric_errors = _record_shape(
            base_url=base_url,
            model=model,
            shape=shape,
            api_key=api_key,
            max_tokens=max_tokens,
        )
        records.append(record)
        nonfinite_numeric_values += numeric_errors
        if record.get("error"):
            request_errors.append({"shape": shape, "error": record["error"]})
    after_head = snapshot(roots)
    head_postcondition = postcondition(
        before_head,
        after_head,
        required_roots=required,
        allow_new_entries=False,
    )
    head_changes = classify_post_ready_changes(
        head_postcondition,
        allowed_prefixes=allowed_entry_prefixes,
        allowed_families=allowed_families,
    )
    worker_postcondition: dict[str, Any] | None = None
    worker_changes: dict[str, Any] | None = None
    if worker_ssh:
        if worker_error:
            worker_postcondition = {"passed": False, "error": worker_error}
        else:
            try:
                after_worker = snapshot_remote(worker_ssh, worker_roots or ())
                worker_postcondition = postcondition(
                    before_worker or after_worker,
                    after_worker,
                    required_roots=required,
                    allow_new_entries=False,
                )
                worker_changes = classify_post_ready_changes(
                    worker_postcondition,
                    allowed_prefixes=allowed_entry_prefixes,
                    allowed_families=allowed_families,
                )
            except RuntimeError as exc:
                worker_postcondition = {"passed": False, "error": str(exc)}
    api_after = _health(base_url, api_key)
    worker_ok = worker_postcondition is None or bool(worker_changes and worker_changes.get("passed"))
    result: dict[str, Any] = {
        "manifest": manifest,
        "api_before": api_before,
        "api_after": api_after,
        "records": records,
        "request_errors": request_errors,
        "nonfinite_numeric_values": nonfinite_numeric_values,
        "cache_postcondition": head_postcondition,
        "post_ready_changes": head_changes,
        "worker_cache_postcondition": worker_postcondition,
        "worker_post_ready_changes": worker_changes,
    }
    result["status"] = (
        "pass"
        if api_before.get("healthy")
        and api_after.get("healthy")
        and not request_errors
        and nonfinite_numeric_values == 0
        and bool(head_changes.get("passed"))
        and worker_ok
        and all(record.get("prompt_token_count_exact") is True for record in records)
        else "fail"
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8888/v1")
    parser.add_argument("--model", default=os.environ.get("Q38_SERVED_MODEL_NAME", "Qwen3.8-Flash-Next-NVFP4"))
    parser.add_argument("--shapes", default=",".join(str(value) for value in DEFAULT_SHAPES))
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--required-cache-roots", default=",".join(DEFAULT_CACHE_ROOTS))
    parser.add_argument("--worker-ssh", default=os.environ.get("WORKER_SSH") or os.environ.get("Q38_WORKER_SSH"))
    parser.add_argument("--worker-cache-base", default=os.environ.get("Q38_WORKER_CACHE_DIR"))
    parser.add_argument("--allow-entry-prefix", action="append", default=[], help="documented cache-entry prefix allowed to change after readiness")
    parser.add_argument(
        "--allow-family",
        action="append",
        default=list(DEFAULT_ALLOWED_FAMILIES),
        help="documented unbounded compiler-cache family (repeatable; default: causal-conv1d)",
    )
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    try:
        shapes = tuple(int(value) for value in args.shapes.split(",") if value)
    except ValueError as exc:
        parser.error(f"--shapes must contain integers: {exc}")
    if not shapes or any(value < 1 for value in shapes):
        parser.error("--shapes must contain positive integers")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    if not args.execute:
        print(json.dumps({"mode": "dry-run", "case": "post-ready-jit-audit", "shapes": shapes, "worker_ssh": args.worker_ssh}, indent=2, sort_keys=True))
        return 0
    result = run_audit(
        base_url=args.base_url,
        model=args.model,
        shapes=shapes,
        max_tokens=args.max_tokens,
        api_key=args.api_key or os.environ.get("Q38_API_KEY"),
        required_cache_roots=tuple(value for value in args.required_cache_roots.split(",") if value),
        worker_ssh=args.worker_ssh,
        worker_cache_base=args.worker_cache_base,
        allowed_entry_prefixes=args.allow_entry_prefix,
        allowed_families=args.allow_family,
    )
    if args.output_dir:
        write_artifact(args.output_dir, "post-ready-jit-audit.json", result)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
