#!/usr/bin/env python3
"""Run bounded mixed-traffic correctness soak with raw-token canary evidence."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Mapping

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.q38_gb10.canary import RawTokenCanary
from engine.q38_gb10.evidence import nonfinite_paths, observation_payload, write_artifact
from evals.bang_loop_repro import (
    NATIVE_CONTEXT_LENGTH,
    PROMPT_TOKEN_SAFETY_MARGIN,
    OpenAIStreamClient,
    Workload,
    _rendered_prompt_token_count,
    _response_token_count_exact,
    _token_count,
)
from evals.throughput_energy import _hardware_preflight


SOAK_TRAFFIC: tuple[dict[str, Any], ...] = (
    {
        "name": "native-256k-thinking-tools",
        "thinking": True,
        "tools": True,
        # Leave a small envelope for the system message and deterministic
        # suffix while still exercising the native 262,144-token boundary.
        "context_target": 260_000,
        "fresh_tail_target": 0,
    },
    {
        "name": "190k-prefix-extension",
        "thinking": True,
        "tools": True,
        "context_target": 190_000,
        "fresh_tail_target": 32_000,
    },
    {
        "name": "120k-thinking",
        "thinking": True,
        "tools": False,
        "context_target": 120_000,
        "fresh_tail_target": 0,
    },
    {
        "name": "32k-thinking",
        "thinking": True,
        "tools": False,
        "context_target": 32_000,
        "fresh_tail_target": 4_000,
    },
    {
        "name": "1k-nonthinking-control",
        "thinking": False,
        "tools": False,
        "context_target": 1_024,
        "fresh_tail_target": 256,
    },
    # The cache-growth sequence is deliberately separate from the native
    # context envelope: it catches length-dependent tracking/page shortcuts
    # while a previously warm prefix is extended in three steps.
    {
        "name": "40k-cache-growth",
        "thinking": True,
        "tools": True,
        "context_target": 40_000,
        "fresh_tail_target": 0,
    },
    {
        "name": "45k-cache-growth",
        "thinking": True,
        "tools": True,
        "context_target": 45_000,
        "fresh_tail_target": 0,
    },
    {
        "name": "50k-cache-growth",
        "thinking": True,
        "tools": True,
        "context_target": 50_000,
        "fresh_tail_target": 0,
    },
)


def soak_manifest(
    *,
    duration_seconds: int,
    concurrency: int,
    model: str,
    output_tokens: int = 128,
    request_timeout_seconds: float = 1800.0,
    worker_ssh: str | None = None,
    hardware_preflight_required: bool = True,
) -> dict[str, Any]:
    token_counts = []
    for item in SOAK_TRAFFIC:
        workload = Workload(
            context_target=int(item["context_target"]),
            fresh_tail_target=int(item["fresh_tail_target"]),
            output_tokens=output_tokens,
            thinking=bool(item["thinking"]),
            tools=bool(item["tools"]),
        )
        cached = workload.prompt(cycle=0, fresh=False)
        fresh = workload.prompt(cycle=0, fresh=True)
        cached_count, cached_exact = _rendered_prompt_token_count(
            cached,
            thinking=workload.thinking,
            tools=workload.tools,
        )
        fresh_count, fresh_exact = _rendered_prompt_token_count(
            fresh,
            thinking=workload.thinking,
            tools=workload.tools,
        )
        cached_user_count, cached_user_exact = _token_count(cached)
        fresh_user_count, fresh_user_exact = _token_count(fresh)
        token_counts.append(
            {
                "name": item["name"],
                "thinking": workload.thinking,
                "tools": workload.tools,
                "prompt_tokens": cached_count,
                "fresh_prompt_tokens": fresh_count,
                "user_content_tokens": cached_user_count,
                "fresh_user_content_tokens": fresh_user_count,
                "exact": cached_exact and fresh_exact,
                "user_content_exact": cached_user_exact and fresh_user_exact,
                "requested_cached_tokens": workload.context_target,
                "requested_fresh_tokens": workload.context_target + workload.fresh_tail_target,
                "native_input_budget": max(1, NATIVE_CONTEXT_LENGTH - workload.output_tokens),
                "fitted_prompt_budget": max(
                    1,
                    NATIVE_CONTEXT_LENGTH - workload.output_tokens - PROMPT_TOKEN_SAFETY_MARGIN,
                ),
                "within_native_context": (
                    cached_count + workload.output_tokens <= NATIVE_CONTEXT_LENGTH
                    and fresh_count + workload.output_tokens <= NATIVE_CONTEXT_LENGTH
                ),
            }
        )
    return {
        "case": "native-256k-mixed-traffic-soak",
        "duration_seconds": duration_seconds,
        "concurrency": concurrency,
        "output_tokens": output_tokens,
        "request_timeout_seconds": request_timeout_seconds,
        "model": model,
        "clock_mhz": 2000,
        "worker_ssh": worker_ssh,
        "hardware_preflight_required": hardware_preflight_required,
        "native_context_length": NATIVE_CONTEXT_LENGTH,
        "raw_token_transport": "non-stream return_token_ids=true",
        "traffic": [dict(item) for item in SOAK_TRAFFIC],
        "prompt_token_counts": token_counts,
        "token_count_exact": bool(token_counts) and all(item["exact"] for item in token_counts),
        "prompt_budget_ok": bool(token_counts)
        and all(
            item["within_native_context"]
            and item["prompt_tokens"] <= item["fitted_prompt_budget"]
            and item["fresh_prompt_tokens"] <= item["fitted_prompt_budget"]
            for item in token_counts
        ),
        "prompt_token_source": "rendered-chat-template"
        if bool(token_counts) and all(item["exact"] for item in token_counts)
        else "four-character-estimate",
        "prompt_token_safety_margin": PROMPT_TOKEN_SAFETY_MARGIN,
    }


def _load_hardware_preflight_report(path: Path) -> dict[str, Any]:
    """Load an externally captured paired preflight without trusting its shape."""

    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"passed": False, "error": f"invalid hardware preflight report: {type(exc).__name__}: {exc}"}
    if not isinstance(loaded, Mapping):
        return {"passed": False, "error": "hardware preflight report must be a JSON object"}
    return dict(loaded)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8888/v1")
    parser.add_argument("--model", default=os.environ.get("Q38_SERVED_MODEL_NAME", "Qwen3.8-Flash-Next-NVFP4"))
    parser.add_argument("--duration-seconds", type=int, default=8 * 60 * 60)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument(
        "--request-timeout-seconds",
        type=float,
        default=1800.0,
        help="per-request HTTP timeout; long native-context prefills need more than the legacy 600s default",
    )
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--worker-ssh", default=os.environ.get("WORKER_SSH") or os.environ.get("Q38_WORKER_SSH"), help="SSH target for paired clock/MTU checks")
    parser.add_argument("--skip-hardware-preflight", action="store_true", help="diagnostic only: skip paired clock/MTU checks")
    parser.add_argument(
        "--hardware-preflight-report",
        type=Path,
        help="read a paired clock/MTU JSON report captured outside the runtime container",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if (
        args.duration_seconds < 1
        or args.concurrency < 1
        or args.max_tokens < 1
        or args.request_timeout_seconds <= 0
    ):
        parser.error("duration, concurrency, max-tokens, and request-timeout-seconds must be positive")
    if args.skip_hardware_preflight and args.hardware_preflight_report:
        parser.error("--skip-hardware-preflight and --hardware-preflight-report are mutually exclusive")
    manifest = soak_manifest(
        duration_seconds=args.duration_seconds,
        concurrency=args.concurrency,
        model=args.model,
        output_tokens=args.max_tokens,
        request_timeout_seconds=args.request_timeout_seconds,
        worker_ssh=args.worker_ssh,
        hardware_preflight_required=not args.skip_hardware_preflight or args.hardware_preflight_report is not None,
    )
    if not args.execute:
        print(json.dumps({"mode": "dry-run", "manifest": manifest}, indent=2, sort_keys=True))
        return 0
    api_key = args.api_key or os.environ.get("Q38_API_KEY")
    hardware_preflight = None
    if args.hardware_preflight_report:
        hardware_preflight = _load_hardware_preflight_report(args.hardware_preflight_report)
        if not hardware_preflight.get("passed"):
            result = {"manifest": manifest, "hardware_preflight": hardware_preflight, "status": "preflight-failed", "elapsed_seconds": 0, "errors": 0, "raw_token_zero_detections": 0, "raw_token_observable_responses": 0}
            if args.output_dir:
                write_artifact(args.output_dir, "native-256k-soak-manifest.json", manifest)
                write_artifact(args.output_dir, "native-256k-soak.json", result)
            print(json.dumps(result, indent=2, sort_keys=True, default=str))
            return 2
    elif not args.skip_hardware_preflight:
        hardware_preflight = _hardware_preflight(args.worker_ssh)
        if not hardware_preflight.get("passed"):
            result = {"manifest": manifest, "hardware_preflight": hardware_preflight, "status": "preflight-failed", "elapsed_seconds": 0, "errors": 0, "raw_token_zero_detections": 0, "raw_token_observable_responses": 0}
            if args.output_dir:
                write_artifact(args.output_dir, "native-256k-soak-manifest.json", manifest)
                write_artifact(args.output_dir, "native-256k-soak.json", result)
            print(json.dumps(result, indent=2, sort_keys=True, default=str))
            return 2
    clients = [
        OpenAIStreamClient(
            args.base_url,
            model=args.model,
            api_key=api_key,
            timeout=args.request_timeout_seconds,
            raw_token_probe=True,
        )
        for _ in range(args.concurrency)
    ]
    workloads = [
        Workload(
            context_target=int(item["context_target"]),
            fresh_tail_target=int(item["fresh_tail_target"]),
            output_tokens=args.max_tokens,
            cycles=1,
            thinking=bool(item["thinking"]),
            tools=bool(item["tools"]),
        )
        for item in SOAK_TRAFFIC
    ]
    canary = RawTokenCanary()
    started = time.monotonic()
    deadline = started + args.duration_seconds
    cycles = 0
    errors = 0
    token_zero = 0
    observed = 0
    response_token_count_exact = True
    nonfinite_numeric_values = 0
    elapsed_samples: list[float] = []
    stop_reason: str | None = None
    first_failure: dict[str, Any] | None = None
    stop_requested = False

    def request_stop(signum: int, _frame: Any) -> None:
        nonlocal stop_requested, stop_reason
        stop_requested = True
        stop_reason = f"signal-{signum}"

    # A long soak must leave a bounded artifact even when an operator stops
    # it or a supervisor sends SIGTERM. The handler only asks the outer loop
    # to finish; in-flight requests are drained by the executor below.
    for signum in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(signum, request_stop)
        except (ValueError, OSError):
            # Non-main-thread callers and restricted test runners may not
            # allow signal registration; checkpointing still works there.
            continue

    def checkpoint(status: str) -> None:
        if not args.output_dir:
            return
        write_artifact(
            args.output_dir,
            "native-256k-soak-progress.json",
            {
                "manifest": manifest,
                "started_at": started,
                "updated_at": time.time(),
                "elapsed_seconds": time.monotonic() - started,
                "cycles": cycles,
                "errors": errors,
                "raw_token_zero_detections": token_zero,
                "raw_token_observable_responses": observed,
                "token_count_exact": bool(manifest.get("token_count_exact")) and response_token_count_exact,
                "response_token_count_exact": response_token_count_exact,
                "nonfinite_numeric_values": nonfinite_numeric_values,
                "cycle_elapsed_s": list(elapsed_samples[-8:]),
                "stop_reason": stop_reason,
                "first_failure": first_failure,
                "status": status,
            },
        )

    if args.output_dir:
        write_artifact(args.output_dir, "native-256k-soak-manifest.json", manifest)
        checkpoint("running")

    while not stop_requested and time.monotonic() < deadline:
        workload_index = cycles % len(workloads)
        workload = workloads[workload_index]
        # ``Workload`` is the transport-only value object and intentionally
        # has no display name.  Keep the manifest's traffic name alongside
        # the selected object so a request failure can be serialized without
        # raising a secondary AttributeError that masks the raw-token event.
        workload_name = str(SOAK_TRAFFIC[workload_index]["name"])
        messages = workload.messages(cycle=cycles, fresh=bool(cycles % 2))
        cycle_started = time.monotonic()
        cycle_failed = False
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            futures = {
                executor.submit(
                    clients[index].complete,
                    messages,
                    thinking=workload.thinking,
                    tools=workload.tools,
                    max_tokens=args.max_tokens,
                ): index
                for index in range(args.concurrency)
            }
            for future in as_completed(futures):
                index = futures[future]
                try:
                    response = future.result()
                    if cycle_failed:
                        # A canary/error already stopped this cycle.  The
                        # executor still drains in-flight requests, but no
                        # later result is allowed to mask the first failure.
                        continue
                    nonfinite_numeric_values += len(nonfinite_paths(response))
                    ids = response.get("token_ids", ())
                    observed += bool(ids)
                    response_token_count_exact = response_token_count_exact and _response_token_count_exact(response)
                    observation = canary.observe(f"soak:{cycles}:{index}", ids)
                    token_zero += int(observation.corrupted)
                    if observation.corrupted:
                        cycle_failed = True
                        stop_reason = "raw-token-zero"
                        first_failure = {
                            "kind": "raw-token-zero",
                            "cycle": cycles,
                            "request_index": index,
                            "workload": workload_name,
                            "observation": observation_payload(observation),
                        }
                        for pending in futures:
                            if pending is not future:
                                pending.cancel()
                except Exception as exc:
                    errors += 1
                    if first_failure is None:
                        stop_reason = "request-error"
                        first_failure = {
                            "kind": "request-error",
                            "cycle": cycles,
                            "request_index": index,
                            "workload": workload_name,
                            # HTTP bodies can contain useful canary details;
                            # cap them so a malformed provider response cannot
                            # turn the evidence artifact into an unbounded log.
                            "error": repr(exc)[:2000],
                        }
                    cycle_failed = True
                    for pending in futures:
                        if pending is not future:
                            pending.cancel()
        elapsed_samples.append(time.monotonic() - cycle_started)
        cycles += 1
        checkpoint("failed" if cycle_failed else "running")
        if cycle_failed:
            break
    result = {
        "manifest": manifest,
        "hardware_preflight": hardware_preflight,
        "started_at": started,
        "finished_at": time.time(),
        "elapsed_seconds": time.monotonic() - started,
        "cycles": cycles,
        "errors": errors,
        "raw_token_zero_detections": token_zero,
        "raw_token_observable_responses": observed,
        "token_count_exact": bool(manifest.get("token_count_exact")) and response_token_count_exact,
        "prompt_token_count_exact": manifest.get("token_count_exact"),
        "response_token_count_exact": response_token_count_exact,
        "nonfinite_numeric_values": nonfinite_numeric_values,
        "cycle_elapsed_s": elapsed_samples,
        "stop_reason": stop_reason,
        "first_failure": first_failure,
        "status": "pass"
        if (
            errors == 0
            and token_zero == 0
            and observed > 0
            and manifest.get("token_count_exact")
            and manifest.get("prompt_budget_ok")
            and response_token_count_exact
            and nonfinite_numeric_values == 0
        )
        else "fail",
    }
    if args.output_dir:
        checkpoint(result["status"])
        write_artifact(args.output_dir, "native-256k-soak.json", result)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
