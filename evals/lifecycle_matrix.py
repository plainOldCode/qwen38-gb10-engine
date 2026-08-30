#!/usr/bin/env python3
"""Lifecycle/recovery matrix for BANG-001.

The default mode is a side-effect-free contract listing. Execution is explicit
and refuses destructive cache operations unless ``--allow-destructive`` is
provided. Each case records its requested transition so the resulting run can
be audited alongside the raw-token evidence.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Mapping
import urllib.error
import urllib.request

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.q38_gb10.canary import RawTokenCanary
from engine.q38_gb10.evidence import nonfinite_paths, write_artifact
from runtime.control import post_control

from evals.bang_loop_repro import (
    LIFECYCLE_VARIANTS,
    OpenAIStreamClient,
    Workload,
    _response_token_count_exact,
)


CASE_ACTIONS: dict[str, dict[str, Any]] = {
    "normal-completion": {"controls": [], "description": "one validated request completion"},
    "disconnect": {"controls": [], "description": "client closes a streaming response mid-generation"},
    "abort": {"controls": ["abort-all"], "description": "abort an isolated request while it is active"},
    "retract": {"controls": ["pause(retract)", "continue"], "description": "pause/retract then resume"},
    "immediate-retry": {"controls": [], "description": "retry immediately after an aborted request"},
    # SGLang's ``in_place`` pause deliberately rejects a cache flush while a
    # request remains in the running batch.  ``retract`` moves that request
    # back to the waiting queue, which is the supported pause mode for a
    # flush-and-recompute cache-eviction recovery.
    "cache-eviction": {"controls": ["pause(retract)", "continue", "flush", "continue"], "description": "retract, drain, flush as an explicit cache-eviction recovery, then resume"},
    "c4-to-c1": {"controls": [], "description": "four-member batch shrinks to one"},
    "effective-max-to-c1": {"controls": [], "description": "effective state maximum shrinks to one"},
    "tracking-boundary": {"controls": [], "description": "prefix length crosses Mamba tracking interval"},
    "page-boundary": {"controls": [], "description": "prefix length crosses page-size 64 boundary"},
}


def _controls_succeeded(results: list[dict[str, Any]]) -> bool:
    """Require every lifecycle control to return a successful HTTP status."""

    return bool(results) and all(
        isinstance(item, dict) and isinstance(item.get("http_status"), int) and 200 <= item["http_status"] < 300
        for item in results
    )


def _recovery_succeeded(
    result: Mapping[str, Any],
    *,
    probe_completed: bool,
    control_error_key: str = "control_errors",
) -> bool:
    """Fail closed when a lifecycle control kills the API after HTTP 200."""

    health = result.get("health")
    return (
        not result.get(control_error_key)
        and probe_completed
        and isinstance(health, Mapping)
        and bool(health.get("healthy"))
        and _controls_succeeded(result.get("control_results", []))
    )


def _health_probe(base_url: str, api_key: str | None) -> dict[str, Any]:
    """Confirm the server is healthy after closing a streaming connection."""

    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    request = urllib.request.Request(root + "/health", method="GET")
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return {"available": True, "healthy": 200 <= response.status < 300, "http_status": response.status}
    except urllib.error.HTTPError as exc:
        return {"available": True, "healthy": False, "http_status": exc.code}
    except (OSError, urllib.error.URLError, TimeoutError) as exc:
        return {"available": False, "healthy": False, "error": f"{type(exc).__name__}: {exc}"}


def _classify_raw_tokens(request_id: str, responses: list[dict[str, Any]]) -> tuple[str, bool, bool]:
    """Classify raw IDs consistently across all non-stream lifecycle probes."""

    token_ids = [
        int(token)
        for response in responses
        for token in response.get("token_ids", ())
        if isinstance(token, int) and not isinstance(token, bool) and token >= 0
    ]
    observable = bool(token_ids)
    observation = RawTokenCanary().observe(request_id, token_ids)
    if observation.corrupted:
        return "token-zero", observable, True
    return ("pass" if observable else "unobservable"), observable, False


def _bounded_response(response: Mapping[str, Any]) -> dict[str, Any]:
    """Keep lifecycle artifacts at the raw-token boundary without full text."""

    return {
        "token_ids": list(response.get("token_ids", ()))[:64],
        "completion_tokens": response.get("completion_tokens"),
        "response_evidence": response.get("response_evidence", {}),
        "chunks": response.get("chunks"),
        "finish_reason": response.get("finish_reason"),
        "elapsed_s": response.get("elapsed_s"),
        "nonfinite_numeric_values": response.get("nonfinite_numeric_values", 0),
    }


def _record_response(result: dict[str, Any], response: Mapping[str, Any], *, key: str = "probe") -> None:
    """Attach bounded response evidence and exact/non-finite status."""

    result[key] = _bounded_response(response)
    result["response_token_count_exact"] = _response_token_count_exact(response)
    result["nonfinite_numeric_values"] = int(response.get("nonfinite_numeric_values", 0) or 0)


def manifest(*, base_url: str, model: str, cycles: int) -> dict[str, Any]:
    return {
        "case": "BANG-001-lifecycle-matrix",
        "base_url": base_url,
        "model": model,
        "cycles": cycles,
        "clock_mhz": 2000,
        "variants": [{"name": name, **CASE_ACTIONS[name]} for name in LIFECYCLE_VARIANTS],
    }


def _stream_disconnect(base_url: str, model: str, messages: list[dict[str, str]], api_key: str | None) -> dict[str, Any]:
    body = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": 128,
        "stream": True,
        "enable_thinking": True,
        "chat_template_kwargs": {
            "enable_thinking": True,
            "preserve_thinking": True,
        },
        "seed": 20260829,
    }).encode("utf-8")
    root = base_url.rstrip("/")
    if not root.endswith("/v1"):
        root += "/v1"
    request = urllib.request.Request(root + "/chat/completions", data=body, method="POST", headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    chunks = 0
    with urllib.request.urlopen(request, timeout=120) as response:
        for line in response:
            if line.startswith(b"data:"):
                chunks += 1
            if chunks >= 2:
                break
    return {"status": "client-disconnect", "chunks_read": chunks}


def execute_case(name: str, *, base_url: str, model: str, api_key: str | None, allow_destructive: bool) -> dict[str, Any]:
    case = CASE_ACTIONS[name]
    if any(control in {"flush", "abort-all"} for control in case["controls"]) and not allow_destructive:
        return {"name": name, "status": "skipped", "reason": "requires --allow-destructive"}
    result: dict[str, Any] = {"name": name, "controls": case["controls"], "started_at": time.time()}
    for control in case["controls"]:
        # Abort must happen while an isolated request is active; applying the
        # control before creating it would only test an idle server.
        if name in {"abort", "retract", "cache-eviction"}:
            continue
        if control.startswith("pause"):
            mode = control.split("(", 1)[1].rstrip(")")
            result.setdefault("control_results", []).append(post_control(base_url, "pause", api_key=api_key, payload={"mode": mode}))
        else:
            result.setdefault("control_results", []).append(post_control(base_url, control, api_key=api_key))
    boundary_target = 65 if name in {"tracking-boundary", "page-boundary"} else 1024
    workload = Workload(context_target=boundary_target, fresh_tail_target=1, cycles=1)
    messages = workload.messages(cycle=0)
    if name == "disconnect":
        result["probe"] = _stream_disconnect(base_url, model, messages, api_key)
        result["health"] = _health_probe(base_url, api_key)
        # Streaming responses intentionally do not expose SGLang raw token
        # IDs.  This case gates transport disconnect/lifecycle cleanup; the
        # non-stream companion cases gate the raw-token canary.
        result.update({
            "status": "pass" if result["health"].get("healthy") and result["probe"].get("chunks_read", 0) >= 2 else "fail",
            "raw_token_ids_observable": False,
            "correctness_scope": "stream-lifecycle-only",
        })
        return result
    if name == "abort":
        client = OpenAIStreamClient(base_url, model=model, api_key=api_key, raw_token_probe=False)
        with ThreadPoolExecutor(max_workers=1) as executor:
            long_messages = Workload(context_target=32_000, fresh_tail_target=0).messages(cycle=0)
            future = executor.submit(client.complete, long_messages, thinking=True, tools=True, max_tokens=256)
            time.sleep(0.2)
            try:
                result.setdefault("control_results", []).append(post_control(base_url, "abort-all", api_key=api_key))
            except Exception as exc:
                result["control_error"] = f"{type(exc).__name__}: {exc}"
            try:
                result["probe"] = future.result(timeout=120)
            except Exception as exc:  # the expected outcome is an aborted HTTP stream
                result["probe_error"] = type(exc).__name__
        if "probe" in result and isinstance(result["probe"], Mapping):
            _record_response(result, result["probe"])
        result["health"] = _health_probe(base_url, api_key)
        # SGLang may close the stream cleanly with ``finish_reason=abort``
        # instead of raising an HTTP/client exception.  Both forms prove the
        # request was actually aborted; a normal completion does not.
        probe = result.get("probe")
        aborted = result.get("probe_error") not in {None, "TimeoutError"} or (
            isinstance(probe, Mapping) and probe.get("finish_reason") == "abort"
        )
        result.update({
            "status": "pass" if aborted and _recovery_succeeded(result, probe_completed=True, control_error_key="control_error") else "fail",
            "raw_token_ids_observable": False,
            "abort_observed": aborted,
        })
        return result
    if name in {"retract", "cache-eviction"}:
        # These controls are meaningful only while a request owns a scheduler
        # slot.  Keep the stream active while issuing pause/flush/continue so
        # an idle-server control call cannot be mistaken for a lifecycle test.
        client = OpenAIStreamClient(base_url, model=model, api_key=api_key, raw_token_probe=False)
        with ThreadPoolExecutor(max_workers=1) as executor:
            long_messages = Workload(context_target=32_000, fresh_tail_target=0).messages(cycle=0)
            future = executor.submit(client.complete, long_messages, thinking=True, tools=True, max_tokens=256)
            time.sleep(0.2)
            # A retract leaves the request in SGLang's waiting queue.  The
            # flush endpoint intentionally rejects any waiting/running work,
            # so cache-eviction must resume and drain the probe before asking
            # for the destructive flush; the final continue verifies the
            # post-flush scheduler state.
            controls = case["controls"]
            pre_flush = controls if name == "retract" else controls[:2]
            post_flush = () if name == "retract" else controls[2:]
            for control in pre_flush:
                try:
                    if control.startswith("pause"):
                        mode = control.split("(", 1)[1].rstrip(")")
                        result.setdefault("control_results", []).append(
                            post_control(base_url, "pause", api_key=api_key, payload={"mode": mode})
                        )
                    else:
                        result.setdefault("control_results", []).append(post_control(base_url, control, api_key=api_key))
                except Exception as exc:
                    result.setdefault("control_errors", []).append(f"{type(exc).__name__}: {exc}")
            try:
                result["probe"] = future.result(timeout=120)
            except Exception as exc:
                result["probe_error"] = type(exc).__name__
            for control in post_flush:
                try:
                    if control.startswith("pause"):
                        mode = control.split("(", 1)[1].rstrip(")")
                        result.setdefault("control_results", []).append(
                            post_control(base_url, "pause", api_key=api_key, payload={"mode": mode})
                        )
                    else:
                        result.setdefault("control_results", []).append(post_control(base_url, control, api_key=api_key))
                except Exception as exc:
                    result.setdefault("control_errors", []).append(f"{type(exc).__name__}: {exc}")
            if "probe" in result and isinstance(result["probe"], Mapping):
                _record_response(result, result["probe"])
            # A control returning HTTP 200 is not sufficient evidence of a
            # safe recovery: the previous retract probe accepted its control
            # responses and then killed the scheduler asynchronously.  Probe
            # health after the stream and every follow-up control so a crash is
            # recorded as a lifecycle failure instead of a false pass.
            result["health"] = _health_probe(base_url, api_key)
            probe_completed = "probe" in result or result.get("probe_error") not in {None, "TimeoutError"}
            result["status"] = "pass" if _recovery_succeeded(result, probe_completed=probe_completed) else "fail"
        result["raw_token_ids_observable"] = False
        return result
    if name == "c4-to-c1":
        client = OpenAIStreamClient(base_url, model=model, api_key=api_key, raw_token_probe=True)
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(client.complete, messages, thinking=True, tools=True, max_tokens=16) for _ in range(4)]
            result["probe"] = [future.result() for future in futures]
        result["c1_after"] = client.complete(messages, thinking=True, tools=True, max_tokens=16)
        result["probe"] = [_bounded_response(response) for response in result["probe"]]
        result["c1_after"] = _bounded_response(result["c1_after"])
        status, observable, token_zero = _classify_raw_tokens(
            f"lifecycle:{name}", [*result["probe"], result["c1_after"]]
        )
        all_responses = [*result["probe"], result["c1_after"]]
        result.update({
            "status": status,
            "raw_token_ids_observable": observable,
            "raw_token_zero": token_zero,
            "response_token_count_exact": bool(all(_response_token_count_exact(response) for response in all_responses)),
            "nonfinite_numeric_values": sum(int(response.get("nonfinite_numeric_values", 0) or 0) for response in all_responses),
        })
        return result
    if name == "immediate-retry":
        client = OpenAIStreamClient(base_url, model=model, api_key=api_key, raw_token_probe=True)
        first = client.complete(messages, thinking=True, tools=True, max_tokens=16)
        second = client.complete(messages, thinking=True, tools=True, max_tokens=16)
        status, observable, token_zero = _classify_raw_tokens(f"lifecycle:{name}", [first, second])
        result.update({
            "status": status,
            "raw_token_ids_observable": observable,
            "raw_token_zero": token_zero,
            "probe": [_bounded_response(first), _bounded_response(second)],
            "response_token_count_exact": _response_token_count_exact(first) and _response_token_count_exact(second),
            "nonfinite_numeric_values": int(first.get("nonfinite_numeric_values", 0) or 0) + int(second.get("nonfinite_numeric_values", 0) or 0),
        })
        return result
    # A small deterministic request confirms the server can accept traffic
    # after each transition. Boundary-specific prompt construction belongs to
    # bang_loop_repro; this matrix owns lifecycle action ordering.
    client = OpenAIStreamClient(base_url, model=model, api_key=api_key, raw_token_probe=True)
    response = client.complete(
        messages,
        thinking=True,
        tools=True,
        max_tokens=16,
    )
    _record_response(result, response)
    observation = RawTokenCanary().observe(f"lifecycle:{name}", response.get("token_ids", ()))
    observable = bool(response.get("token_ids"))
    result.update({
        "status": "token-zero" if observation.corrupted else ("pass" if observable else "unobservable"),
        "raw_token_ids_observable": observable,
        "elapsed_s": response.get("elapsed_s"),
        "finish_reason": response.get("finish_reason"),
        "raw_token_zero": observation.corrupted,
    })
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8888/v1")
    parser.add_argument("--model", default=os.environ.get("Q38_SERVED_MODEL_NAME", "Qwen3.8-Flash-Next-NVFP4"))
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--variant", choices=LIFECYCLE_VARIANTS)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--allow-destructive", action="store_true")
    args = parser.parse_args(argv)
    if args.cycles < 1:
        parser.error("--cycles must be positive")
    document = manifest(base_url=args.base_url, model=args.model, cycles=args.cycles)
    if not args.execute:
        if args.variant:
            document["selected_variant"] = CASE_ACTIONS[args.variant]
        print(json.dumps({"mode": "dry-run", "manifest": document}, indent=2, sort_keys=True))
        return 0
    selected = [args.variant] if args.variant else list(LIFECYCLE_VARIANTS)
    results = []
    for cycle in range(args.cycles):
        for name in selected:
            try:
                item = execute_case(
                    name,
                    base_url=args.base_url,
                    model=args.model,
                    api_key=args.api_key or os.environ.get("Q38_API_KEY"),
                    allow_destructive=args.allow_destructive,
                )
            except Exception as exc:
                # Preserve a per-variant failure record rather than aborting
                # the matrix and losing the evidence for earlier cases.
                item = {
                    "name": name,
                    "status": "fail",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            item["cycle"] = cycle
            item["nonfinite_numeric_values"] = len(nonfinite_paths(item))
            results.append(item)
            print(json.dumps(results[-1], sort_keys=True))
    document["results"] = results
    if args.output_dir:
        write_artifact(args.output_dir, "bang-001-lifecycle.json", document)
    return 0 if all(item.get("status") in {"pass", "skipped"} for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
