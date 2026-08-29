#!/usr/bin/env python3
"""Run bounded mixed-traffic correctness soak with raw-token canary evidence."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.q38_gb10.canary import RawTokenCanary
from engine.q38_gb10.evidence import write_artifact
from evals.bang_loop_repro import OpenAIStreamClient, Workload


def soak_manifest(*, duration_seconds: int, concurrency: int, model: str) -> dict[str, Any]:
    return {
        "case": "native-256k-mixed-traffic-soak",
        "duration_seconds": duration_seconds,
        "concurrency": concurrency,
        "model": model,
        "clock_mhz": 2000,
        "raw_token_transport": "non-stream return_token_ids=true",
        "traffic": [
            {"thinking": True, "tools": True, "context_target": 1024, "fresh_tail_target": 256},
            {"thinking": True, "tools": False, "context_target": 1024, "fresh_tail_target": 0},
            {"thinking": False, "tools": False, "context_target": 256, "fresh_tail_target": 64},
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8888/v1")
    parser.add_argument("--model", default=os.environ.get("Q38_SERVED_MODEL_NAME", "Qwen3.8-Flash-Next-NVFP4"))
    parser.add_argument("--duration-seconds", type=int, default=8 * 60 * 60)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.duration_seconds < 1 or args.concurrency < 1 or args.max_tokens < 1:
        parser.error("duration, concurrency, and max-tokens must be positive")
    manifest = soak_manifest(duration_seconds=args.duration_seconds, concurrency=args.concurrency, model=args.model)
    if not args.execute:
        print(json.dumps({"mode": "dry-run", "manifest": manifest}, indent=2, sort_keys=True))
        return 0
    api_key = args.api_key or os.environ.get("Q38_API_KEY")
    clients = [OpenAIStreamClient(args.base_url, model=args.model, api_key=api_key, raw_token_probe=True) for _ in range(args.concurrency)]
    workloads = [
        Workload(context_target=1024, fresh_tail_target=256, output_tokens=args.max_tokens, cycles=1, thinking=True, tools=True),
        Workload(context_target=1024, fresh_tail_target=0, output_tokens=args.max_tokens, cycles=1, thinking=True, tools=False),
        Workload(context_target=256, fresh_tail_target=64, output_tokens=args.max_tokens, cycles=1, thinking=False, tools=False),
    ]
    canary = RawTokenCanary()
    started = time.monotonic()
    deadline = started + args.duration_seconds
    cycles = 0
    errors = 0
    token_zero = 0
    observed = 0
    elapsed_samples: list[float] = []
    while time.monotonic() < deadline:
        workload = workloads[cycles % len(workloads)]
        messages = workload.messages(cycle=cycles, fresh=bool(cycles % 2))
        cycle_started = time.monotonic()
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            futures = [
                executor.submit(
                    clients[index].complete,
                    messages,
                    thinking=workload.thinking,
                    tools=workload.tools,
                    max_tokens=args.max_tokens,
                )
                for index in range(args.concurrency)
            ]
            for index, future in enumerate(as_completed(futures)):
                try:
                    response = future.result()
                    ids = response.get("token_ids", ())
                    observed += bool(ids)
                    observation = canary.observe(f"soak:{cycles}:{index}", ids)
                    token_zero += int(observation.corrupted)
                    if observation.corrupted:
                        break
                except Exception:
                    errors += 1
        elapsed_samples.append(time.monotonic() - cycle_started)
        cycles += 1
        if token_zero:
            break
    result = {
        "manifest": manifest,
        "started_at": started,
        "finished_at": time.time(),
        "elapsed_seconds": time.monotonic() - started,
        "cycles": cycles,
        "errors": errors,
        "raw_token_zero_detections": token_zero,
        "raw_token_observable_responses": observed,
        "cycle_elapsed_s": elapsed_samples,
        "status": "pass" if errors == 0 and token_zero == 0 and observed > 0 else "fail",
    }
    if args.output_dir:
        write_artifact(args.output_dir, "native-256k-soak.json", result)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
