#!/usr/bin/env python3
"""Verify OpenAI-compatible streaming semantics with a deterministic request."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.q38_gb10.evidence import nonfinite_paths, write_artifact


def validate_stream_result(*, chunks: int, done: bool, content: str, usage: Any, finish_reason: str | None) -> str:
    """Return a wire-contract status without inspecting detokenized corruption."""

    if not done or chunks < 1:
        return "fail"
    if not isinstance(usage, dict) or not isinstance(finish_reason, str):
        return "fail"
    return "pass" if content.strip() == "READY" else "unexpected-content"


def run(base_url: str, model: str, *, api_key: str | None, max_tokens: int, thinking: bool) -> dict[str, Any]:
    body = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": "Return a short deterministic health response."},
            {"role": "user", "content": "Say READY and nothing else."},
        ],
        "temperature": 0,
        "top_p": 1,
        "max_tokens": max_tokens,
        "stream": True,
        "enable_thinking": thinking,
        "preserve_thinking": thinking,
        "chat_template_kwargs": {
            "enable_thinking": thinking,
            "preserve_thinking": thinking,
        },
        "seed": 20260829,
        "stream_options": {"include_usage": True},
    }).encode("utf-8")
    url = base_url.rstrip("/")
    if not url.endswith("/v1"):
        url += "/v1"
    request = urllib.request.Request(url + "/chat/completions", data=body, method="POST", headers={"Content-Type": "application/json", "Accept": "text/event-stream"})
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    started = time.monotonic()
    chunks = 0
    done = False
    text = []
    reasoning = []
    usage = None
    finish_reason = None
    nonfinite_numeric_values = 0
    with urllib.request.urlopen(request, timeout=120) as response:
        for raw_line in response:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                continue
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            if not isinstance(chunk, dict):
                continue
            nonfinite_numeric_values += len(nonfinite_paths(chunk))
            chunks += 1
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices", []) if isinstance(chunk.get("choices"), list) else []:
                delta = choice.get("delta", {}) if isinstance(choice, dict) else {}
                if isinstance(delta.get("content"), str):
                    text.append(delta["content"])
                if isinstance(delta.get("reasoning_content"), str):
                    reasoning.append(delta["reasoning_content"])
                if isinstance(choice, dict) and choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
    status = validate_stream_result(chunks=chunks, done=done, content="".join(text), usage=usage, finish_reason=finish_reason)
    if nonfinite_numeric_values:
        status = "fail"
    return {
        "status": status,
        "chunks": chunks,
        "done_sentinel": done,
        "content": "".join(text),
        "reasoning_content": "".join(reasoning),
        "usage": usage,
        "finish_reason": finish_reason,
        "elapsed_s": time.monotonic() - started,
        "raw_token_ids_observable": False,
        "nonfinite_numeric_values": nonfinite_numeric_values,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8888/v1")
    parser.add_argument("--model", default=os.environ.get("Q38_SERVED_MODEL_NAME", "Qwen3.8-Flash-Next-NVFP4"))
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps({"mode": "dry-run", "stream": True, "raw_token_ids": False, "model": args.model}, indent=2, sort_keys=True))
        return 0
    try:
        result = run(args.base_url, args.model, api_key=args.api_key or os.environ.get("Q38_API_KEY"), max_tokens=args.max_tokens, thinking=not args.no_thinking)
    except (OSError, urllib.error.URLError, urllib.error.HTTPError) as exc:
        print(f"stream smoke failed: {exc}", file=sys.stderr)
        return 2
    if args.output_dir:
        write_artifact(args.output_dir, "stream-smoke.json", result)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
