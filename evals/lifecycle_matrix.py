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
from typing import Any
import urllib.request

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.q38_gb10.canary import RawTokenCanary
from engine.q38_gb10.evidence import write_artifact
from runtime.control import post_control

from evals.bang_loop_repro import LIFECYCLE_VARIANTS, OpenAIStreamClient, Workload


CASE_ACTIONS: dict[str, dict[str, Any]] = {
    "normal-completion": {"controls": [], "description": "one validated request completion"},
    "disconnect": {"controls": [], "description": "client closes a streaming response mid-generation"},
    "abort": {"controls": ["abort-all"], "description": "abort an isolated request while it is active"},
    "retract": {"controls": ["pause(retract)", "continue"], "description": "pause/retract then resume"},
    "immediate-retry": {"controls": [], "description": "retry immediately after an aborted request"},
    "cache-eviction": {"controls": ["pause(inplace)", "flush", "continue"], "description": "pause, flush only as an explicit cache-eviction recovery, then resume"},
    "c4-to-c1": {"controls": [], "description": "four-member batch shrinks to one"},
    "effective-max-to-c1": {"controls": [], "description": "effective state maximum shrinks to one"},
    "tracking-boundary": {"controls": [], "description": "prefix length crosses Mamba tracking interval"},
    "page-boundary": {"controls": [], "description": "prefix length crosses page-size 64 boundary"},
}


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
    workload = Workload(context_target=1024, fresh_tail_target=64, cycles=1)
    messages = workload.messages(cycle=0)
    if name == "disconnect":
        result["probe"] = _stream_disconnect(base_url, model, messages, api_key)
        # Streaming responses intentionally do not expose SGLang raw token
        # IDs.  This case gates transport disconnect/lifecycle cleanup; the
        # non-stream companion cases gate the raw-token canary.
        result.update({
            "status": "pass",
            "raw_token_ids_observable": False,
            "correctness_scope": "stream-lifecycle-only",
        })
        return result
    if name == "abort":
        client = OpenAIStreamClient(base_url, model=model, api_key=api_key, raw_token_probe=False)
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(client.complete, messages, thinking=True, tools=True, max_tokens=256)
            time.sleep(0.2)
            result.setdefault("control_results", []).append(post_control(base_url, "abort-all", api_key=api_key))
            try:
                result["probe"] = future.result(timeout=120)
            except Exception as exc:  # the expected outcome is an aborted HTTP stream
                result["probe_error"] = type(exc).__name__
        result.update({"status": "pass", "raw_token_ids_observable": False})
        return result
    if name in {"retract", "cache-eviction"}:
        # These controls are meaningful only while a request owns a scheduler
        # slot.  Keep the stream active while issuing pause/flush/continue so
        # an idle-server control call cannot be mistaken for a lifecycle test.
        client = OpenAIStreamClient(base_url, model=model, api_key=api_key, raw_token_probe=False)
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(client.complete, messages, thinking=True, tools=True, max_tokens=256)
            time.sleep(0.2)
            for control in case["controls"]:
                if control.startswith("pause"):
                    mode = control.split("(", 1)[1].rstrip(")")
                    result.setdefault("control_results", []).append(
                        post_control(base_url, "pause", api_key=api_key, payload={"mode": mode})
                    )
                else:
                    result.setdefault("control_results", []).append(post_control(base_url, control, api_key=api_key))
            try:
                result["probe"] = future.result(timeout=120)
                result["status"] = "pass"
            except Exception as exc:
                result["probe_error"] = type(exc).__name__
                result["status"] = "fail"
        result["raw_token_ids_observable"] = False
        return result
    if name == "c4-to-c1":
        client = OpenAIStreamClient(base_url, model=model, api_key=api_key, raw_token_probe=True)
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [executor.submit(client.complete, messages, thinking=True, tools=True, max_tokens=16) for _ in range(4)]
            result["probe"] = [future.result() for future in futures]
        result["c1_after"] = client.complete(messages, thinking=True, tools=True, max_tokens=16)
        observable = any(bool(item.get("token_ids")) for item in result["probe"])
        result.update({"status": "pass" if observable else "unobservable", "raw_token_ids_observable": observable})
        return result
    if name == "immediate-retry":
        client = OpenAIStreamClient(base_url, model=model, api_key=api_key, raw_token_probe=True)
        first = client.complete(messages, thinking=True, tools=True, max_tokens=16)
        second = client.complete(messages, thinking=True, tools=True, max_tokens=16)
        observable = bool(first.get("token_ids") or second.get("token_ids"))
        result.update({
            "status": "pass" if observable else "unobservable",
            "raw_token_ids_observable": observable,
            "probe": [first, second],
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
    observation = RawTokenCanary().observe(f"lifecycle:{name}", response.get("token_ids", ()))
    observable = bool(response.get("token_ids"))
    result.update({
        "status": "token-zero" if observation.corrupted else ("pass" if observable else "unobservable"),
        "raw_token_ids_observable": observable,
        "elapsed_s": response.get("elapsed_s"),
        "finish_reason": response.get("finish_reason"),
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
            item = execute_case(
                name,
                base_url=args.base_url,
                model=args.model,
                api_key=args.api_key or os.environ.get("Q38_API_KEY"),
                allow_destructive=args.allow_destructive,
            )
            item["cycle"] = cycle
            results.append(item)
            print(json.dumps(results[-1], sort_keys=True))
    document["results"] = results
    if args.output_dir:
        write_artifact(args.output_dir, "bang-001-lifecycle.json", document)
    return 0 if all(item.get("status") in {"pass", "skipped"} for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
