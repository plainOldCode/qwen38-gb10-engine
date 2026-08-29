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

from engine.q38_gb10.evidence import write_artifact
from engine.q38_gb10.cache import CacheRoot, postcondition, snapshot


def request(base_url: str, model: str, prompt: str, *, api_key: str | None, max_tokens: int) -> dict:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
        "enable_thinking": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=body,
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
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--required-cache-roots", default="triton", help="comma-separated roots that must contain a compiled entry")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    shapes = [int(value) for value in args.shapes.split(",") if value]
    manifest = {
        "shapes": shapes,
        "base_url": args.base_url,
        "model": args.model,
        "thinking": False,
        "required_cache_roots": [value for value in args.required_cache_roots.split(",") if value],
    }
    if not args.execute:
        print(json.dumps({"mode": "dry-run", "manifest": manifest}, indent=2, sort_keys=True))
        return 0
    roots = [
        CacheRoot("triton", Path(os.environ.get("Q38_TRITON_CACHE", ".cache/q38-engine/triton"))),
        CacheRoot("flashinfer", Path(os.environ.get("Q38_FLASHINFER_CACHE", ".cache/q38-engine/flashinfer"))),
        CacheRoot("tilelang", Path(os.environ.get("Q38_TILELANG_CACHE", ".cache/q38-engine/tilelang"))),
        CacheRoot("cutlass", Path(os.environ.get("Q38_CUTLASS_CACHE", ".cache/q38-engine/cutlass"))),
    ]
    before_cache = snapshot(roots)
    records = []
    for shape in shapes:
        prompt = ("warmup-shape=" + str(shape) + "\n") * max(1, shape // 16)
        started = time.monotonic()
        response = request(args.base_url, args.model, prompt, api_key=args.api_key or os.environ.get("Q38_API_KEY"), max_tokens=args.max_tokens)
        records.append({"shape": shape, "elapsed_s": time.monotonic() - started, "usage": response.get("usage", {})})
        print(f"shape={shape} elapsed={records[-1]['elapsed_s']:.2f}s")
    after_cache = snapshot(roots)
    cache_result = postcondition(
        before_cache,
        after_cache,
        required_roots=manifest["required_cache_roots"],
    )
    result = {
        "manifest": manifest,
        "records": records,
        "cache_postcondition": cache_result,
    }
    if args.output_dir:
        write_artifact(
            args.output_dir,
            "warmup.json",
            result,
        )
    else:
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if cache_result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
