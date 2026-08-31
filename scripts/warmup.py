#!/usr/bin/env python3
"""Warm a bounded public shape ladder through the OpenAI API."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.q38_gb10.evidence import nonfinite_paths, write_artifact
from engine.q38_gb10.cache import CacheRoot, postcondition, snapshot, snapshot_remote
from evals.throughput_energy import _benchmark_prompt
from evals.issue_36537_regression import TOOL
from evals.tool_call_smoke import TOOL_NAME


WARMUP_MODES: dict[str, tuple[bool, bool]] = {
    "nonthinking": (False, False),
    "thinking": (True, False),
    "thinking-tools": (True, True),
}


def _cache_path(*, q38_name: str, runtime_name: str, fallback: str) -> Path:
    """Resolve a cache root consistently on host and inside the image.

    The direct launcher mounts persistent roots at the absolute paths exported
    by ``TRITON_CACHE_DIR``/friends.  A container's working directory is not
    the repository root, so using ``.cache/q38-engine/...`` unconditionally
    can inspect an empty shadow directory and falsely fail the warmup
    postcondition.  Keep the repository-relative fallback for host runs while
    preferring the runtime path when present.
    """

    return Path(os.environ.get(q38_name) or os.environ.get(runtime_name) or fallback)


def request(
    base_url: str,
    model: str,
    prompt: str,
    *,
    api_key: str | None,
    max_tokens: int,
    thinking: bool = False,
    tools: bool = False,
    reasoning_effort: str | None = None,
) -> dict:
    body: dict[str, object] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
        "enable_thinking": thinking,
        "chat_template_kwargs": {
            "enable_thinking": thinking,
            "preserve_thinking": thinking,
        },
    }
    if thinking and reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    if tools:
        body["tools"] = [TOOL]
        body["tool_choice"] = {"type": "function", "function": {"name": TOOL_NAME}}
    payload = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=payload,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    if api_key:
        req.add_header("Authorization", f"Bearer {api_key}")
    with urllib.request.urlopen(req, timeout=600) as response:
        return json.loads(response.read().decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8888/v1")
    parser.add_argument("--model", default=os.environ.get("Q38_SERVED_MODEL_NAME", "Qwen3.8-Flash-Next-NVFP4"))
    parser.add_argument("--shapes", default="128,1024,4096,16384")
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument(
        "--modes",
        default="nonthinking,thinking-tools",
        help="comma-separated warmup modes: nonthinking, thinking, thinking-tools",
    )
    parser.add_argument(
        "--reasoning-effort",
        default=os.environ.get("Q38_REASONING_EFFORT", "low"),
        help="reasoning_effort for thinking modes (empty disables it)",
    )
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--required-cache-roots", default="triton", help="comma-separated roots that must contain a compiled entry")
    parser.add_argument("--worker-ssh", default=os.environ.get("WORKER_SSH") or os.environ.get("Q38_WORKER_SSH"), help="optional SSH target for the second Spark cache")
    parser.add_argument("--worker-cache-base", default=os.environ.get("Q38_WORKER_CACHE_DIR"), help="worker cache base directory")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    shapes = [int(value) for value in args.shapes.split(",") if value]
    if not shapes or any(value < 1 for value in shapes):
        parser.error("--shapes must contain positive integers")
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    modes = [value.strip() for value in args.modes.split(",") if value.strip()]
    if not modes or any(value not in WARMUP_MODES for value in modes):
        parser.error(f"--modes must contain only: {', '.join(WARMUP_MODES)}")
    shape_token_contracts = []
    for shape in shapes:
        _prompt, count, exact = _benchmark_prompt(shape)
        shape_token_contracts.append({"shape": shape, "prompt_tokens": count, "exact": exact})
    manifest = {
        "shapes": shapes,
        "base_url": args.base_url,
        "model": args.model,
        "modes": [
            {
                "name": mode,
                "thinking": WARMUP_MODES[mode][0],
                "tools": WARMUP_MODES[mode][1],
            }
            for mode in modes
        ],
        "thinking": any(WARMUP_MODES[mode][0] for mode in modes),
        "tools": any(WARMUP_MODES[mode][1] for mode in modes),
        "reasoning_effort": args.reasoning_effort or None,
        "required_cache_roots": [value for value in args.required_cache_roots.split(",") if value],
        "worker_ssh": args.worker_ssh,
        "cache_scope": "head+worker" if args.worker_ssh else "head-only",
        "prompt_token_source": "deterministic target prompt; exact with Q38_TOKENIZER_PATH, otherwise four-character estimate",
        "shape_token_contracts": shape_token_contracts,
    }
    if not args.execute:
        print(json.dumps({"mode": "dry-run", "manifest": manifest}, indent=2, sort_keys=True))
        return 0
    roots = [
        CacheRoot("triton", _cache_path(q38_name="Q38_TRITON_CACHE", runtime_name="TRITON_CACHE_DIR", fallback=".cache/q38-engine/triton")),
        CacheRoot("flashinfer", _cache_path(q38_name="Q38_FLASHINFER_CACHE", runtime_name="FLASHINFER_CACHE_DIR", fallback=".cache/q38-engine/flashinfer")),
        CacheRoot("tilelang", _cache_path(q38_name="Q38_TILELANG_CACHE", runtime_name="TILELANG_CACHE_DIR", fallback=".cache/q38-engine/tilelang")),
        CacheRoot("cutlass", _cache_path(q38_name="Q38_CUTLASS_CACHE", runtime_name="CUTLASS_CACHE_DIR", fallback=".cache/q38-engine/cutlass")),
        CacheRoot("torch_extensions", _cache_path(q38_name="Q38_TORCH_EXTENSIONS_CACHE", runtime_name="TORCH_EXTENSIONS_DIR", fallback=".cache/q38-engine/torch_extensions")),
        CacheRoot("inductor", _cache_path(q38_name="Q38_INDUCTOR_CACHE", runtime_name="TORCHINDUCTOR_CACHE_DIR", fallback=".cache/q38-engine/inductor")),
    ]
    before_cache = snapshot(roots)
    worker_roots = None
    before_worker = None
    worker_error = None
    if args.worker_ssh:
        if not args.worker_cache_base:
            worker_error = "--worker-cache-base or Q38_WORKER_CACHE_DIR is required with --worker-ssh"
        else:
            worker_roots = [CacheRoot(root.name, Path(args.worker_cache_base) / root.name) for root in roots]
            try:
                before_worker = snapshot_remote(args.worker_ssh, worker_roots)
            except RuntimeError as exc:
                worker_error = str(exc)
    records = []
    request_errors: list[dict[str, str | int]] = []
    nonfinite_numeric_values = 0
    for mode in modes:
        thinking, tools = WARMUP_MODES[mode]
        for shape in shapes:
            prompt, prompt_tokens, prompt_exact = _benchmark_prompt(shape)
            started = time.monotonic()
            try:
                response = request(
                    args.base_url,
                    args.model,
                    prompt,
                    api_key=args.api_key or os.environ.get("Q38_API_KEY"),
                    max_tokens=args.max_tokens,
                    thinking=thinking,
                    tools=tools,
                    reasoning_effort=args.reasoning_effort or None,
                )
            except Exception as exc:  # preserve a complete failure artifact
                elapsed = time.monotonic() - started
                error = {"mode": mode, "shape": shape, "error": f"{type(exc).__name__}: {exc}"}
                records.append({"mode": mode, "shape": shape, "elapsed_s": elapsed, "error": error["error"]})
                request_errors.append(error)
                print(f"mode={mode} shape={shape} failed after {elapsed:.2f}s: {error['error']}", file=sys.stderr)
                break
            records.append({
                "mode": mode,
                "thinking": thinking,
                "tools": tools,
                "shape": shape,
                "prompt_tokens_requested": shape,
                "prompt_tokens": prompt_tokens,
                "prompt_token_count_exact": prompt_exact,
                "elapsed_s": time.monotonic() - started,
                "usage": response.get("usage", {}),
            })
            nonfinite_numeric_values += len(nonfinite_paths(response))
            print(f"mode={mode} shape={shape} elapsed={records[-1]['elapsed_s']:.2f}s")
        if request_errors:
            break
    after_cache = snapshot(roots)
    cache_result = postcondition(
        before_cache,
        after_cache,
        required_roots=manifest["required_cache_roots"],
    )
    worker_result = None
    if args.worker_ssh:
        if worker_error:
            worker_result = {"passed": False, "error": worker_error}
        else:
            try:
                after_worker = snapshot_remote(args.worker_ssh, worker_roots or ())
                worker_result = postcondition(
                    before_worker or after_worker,
                    after_worker,
                    required_roots=manifest["required_cache_roots"],
                )
            except RuntimeError as exc:
                worker_result = {"passed": False, "error": str(exc)}
    result = {
        "manifest": manifest,
        "records": records,
        "request_errors": request_errors,
        "cache_postcondition": cache_result,
        "worker_cache_postcondition": worker_result,
        "nonfinite_numeric_values": nonfinite_numeric_values,
    }
    passed = not request_errors and nonfinite_numeric_values == 0 and bool(cache_result["passed"]) and (worker_result is None or bool(worker_result.get("passed")))
    result["status"] = "pass" if passed else "fail"
    if args.output_dir:
        write_artifact(
            args.output_dir,
            "warmup.json",
            result,
        )
    else:
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
