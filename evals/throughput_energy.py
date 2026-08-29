#!/usr/bin/env python3
"""Run identical C1/C4/C6 OpenAI streaming trials and collect tokens/J.

This harness does not change GPU clocks. The caller must set the documented
2000 MHz cap on both nodes before execution and record that fact in the result
artifact. Power sampling uses ``nvidia-smi`` when available; without samples,
tokens/J is explicitly null rather than guessed.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

from engine.q38_gb10.evidence import write_artifact
from engine.q38_gb10.metrics import PowerSample, Trial, summarize_trials


def _request(base_url: str, model: str, prompt: str, output_tokens: int, api_key: str | None) -> dict[str, Any]:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "top_p": 1,
        "max_tokens": output_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "enable_thinking": False,
        "seed": 20260829,
    }).encode("utf-8")
    request = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=body, method="POST", headers={"Content-Type": "application/json"})
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    started = time.monotonic()
    first = None
    output = 0
    completion_tokens = None
    with urllib.request.urlopen(request, timeout=600) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                continue
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            if first is None:
                first = time.monotonic()
            usage = chunk.get("usage")
            if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
                completion_tokens = int(usage["completion_tokens"])
            for choice in chunk.get("choices", []):
                delta = choice.get("delta", {})
                output += len(delta.get("content", "") or "")
    elapsed = time.monotonic() - started
    return {
        "elapsed_s": elapsed,
        "ttft_s": (first - started) if first else None,
        "output_chars": output,
        "completion_tokens": completion_tokens,
    }


def _power_sample() -> PowerSample | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
        values = [float(line.strip()) for line in result.stdout.splitlines() if line.strip()]
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
    if not values:
        return None
    return PowerSample(time.time(), sum(values))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8888/v1")
    parser.add_argument("--model", default=os.environ.get("Q38_SERVED_MODEL_NAME", "Qwen3.8-Flash-Next-NVFP4"))
    parser.add_argument("--concurrency", default="1,4,6")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--input-tokens", type=int, default=256)
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    concurrencies = [int(value) for value in args.concurrency.split(",") if value]
    protocol = {
        "clock_mhz": 2000,
        "thinking": False,
        "input_tokens": args.input_tokens,
        "output_tokens": args.output_tokens,
        "seed": 20260829,
        "concurrencies": concurrencies,
        "trials": args.trials,
    }
    if not args.execute:
        print(json.dumps({"mode": "dry-run", "protocol": protocol}, indent=2, sort_keys=True))
        return 0
    rows: list[Trial] = []
    api_key = args.api_key or os.environ.get("Q38_API_KEY")
    for concurrency in concurrencies:
        for trial_number in range(args.trials):
            prompt = ("benchmark token=" + "x " * max(1, args.input_tokens // 2))[: args.input_tokens * 4]
            power_before = _power_sample()
            started = time.monotonic()
            with ThreadPoolExecutor(max_workers=concurrency) as executor:
                futures = [executor.submit(_request, args.base_url, args.model, prompt, args.output_tokens, api_key) for _ in range(concurrency)]
                responses = [future.result() for future in as_completed(futures)]
            elapsed = time.monotonic() - started
            power_after = _power_sample()
            power = [sample for sample in (power_before, power_after) if sample]
            observed_tokens = [response["completion_tokens"] for response in responses if response["completion_tokens"] is not None]
            output_tokens = sum(observed_tokens) if len(observed_tokens) == len(responses) else args.output_tokens * concurrency
            rows.append(Trial(
                concurrency=concurrency,
                prompt_tokens=args.input_tokens * concurrency,
                output_tokens=output_tokens,
                elapsed_s=elapsed,
                ttft_s=min((response["ttft_s"] for response in responses if response["ttft_s"] is not None), default=None),
                power=power,
            ))
            print(f"c={concurrency} trial={trial_number + 1}/{args.trials} aggregate={rows[-1].aggregate_tok_s:.2f} tok/s tokens/J={rows[-1].tokens_per_joule}")
    result = {
        "protocol": protocol,
        "trials": [
            asdict(trial)
            | {"aggregate_tok_s": trial.aggregate_tok_s, "stream_tok_s": trial.stream_tok_s, "tokens_per_joule": trial.tokens_per_joule}
            for trial in rows
        ],
        "summary": summarize_trials(rows),
    }
    if args.output_dir:
        write_artifact(args.output_dir, "throughput-energy.json", result)
    else:
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
