#!/usr/bin/env python3
"""Check deterministic structured tool-call and raw-token boundaries."""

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

from engine.q38_gb10.canary import RawTokenCanary
from engine.q38_gb10.evidence import nonfinite_paths, write_artifact
from evals.bang_loop_repro import _completion_tokens, _extract_token_ids, _response_token_count_exact


TOOL_NAME = "lookup_release_note"
DEFAULT_REASONING_EFFORT = os.environ.get("Q38_REASONING_EFFORT", "low")


def validate_tool_response(payload: dict[str, Any]) -> dict[str, Any]:
    choices = payload.get("choices") if isinstance(payload.get("choices"), list) else []
    calls: list[dict[str, Any]] = []
    if choices and isinstance(choices[0], dict):
        message = choices[0].get("message")
        if isinstance(message, dict) and isinstance(message.get("tool_calls"), list):
            calls = [call for call in message["tool_calls"] if isinstance(call, dict)]
    names = []
    arguments = []
    for call in calls:
        function = call.get("function") if isinstance(call.get("function"), dict) else {}
        names.append(function.get("name"))
        raw_arguments = function.get("arguments", "")
        try:
            arguments.append(json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments)
        except json.JSONDecodeError:
            arguments.append({"_invalid_json": raw_arguments})
    exact = bool(calls) and names == [TOOL_NAME] and arguments == [{"component": "qwen38"}]
    return {
        "tool_call_count": len(calls),
        "tool_names": names,
        "tool_arguments": arguments,
        "exact_expected_call": exact,
        "token_ids": _extract_token_ids(payload),
        "usage": payload.get("usage", {}),
    }


def run(
    base_url: str,
    model: str,
    *,
    api_key: str | None,
    max_tokens: int,
    reasoning_effort: str | None = DEFAULT_REASONING_EFFORT,
) -> dict[str, Any]:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "Call lookup_release_note for component qwen38."}],
        "temperature": 0,
        "top_p": 1,
        "max_tokens": max_tokens,
        "stream": False,
        "enable_thinking": True,
        "preserve_thinking": True,
        "chat_template_kwargs": {
            "enable_thinking": True,
            "preserve_thinking": True,
        },
        "seed": 20260829,
        "tools": [{
            "type": "function",
            "function": {
                "name": TOOL_NAME,
                "description": "Return a release note.",
                "parameters": {
                    "type": "object",
                    "properties": {"component": {"type": "string"}},
                    "required": ["component"],
                    "additionalProperties": False,
                },
            },
        }],
        "tool_choice": {"type": "function", "function": {"name": TOOL_NAME}},
        "return_token_ids": True,
        "return_meta_info": True,
    }
    # Issue #36537's public reproducer includes the low reasoning-effort
    # branch. Keep it explicit in the deterministic smoke while allowing an
    # operator to omit it for a provider that does not implement the optional
    # OpenAI-compatible field.
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    started = time.monotonic()
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = json.loads(response.read().decode("utf-8", errors="replace"))
    if not isinstance(payload, dict):
        raise ValueError("tool-call response must be a JSON object")
    result = validate_tool_response(payload)
    nonfinite_numeric_values = len(nonfinite_paths(payload))
    token_ids = result.get("token_ids") or []
    completion_tokens = _completion_tokens(payload)
    observation = RawTokenCanary().observe("tool-call-smoke", token_ids)
    result.update({
        "elapsed_s": time.monotonic() - started,
        "raw_token_ids_observable": bool(token_ids),
        "raw_token_zero": observation.corrupted,
        "nonfinite_numeric_values": nonfinite_numeric_values,
        "completion_tokens": completion_tokens,
        "token_count_exact": _response_token_count_exact({"token_ids": token_ids, "completion_tokens": completion_tokens}),
        "reasoning_effort": reasoning_effort,
    })
    result["status"] = "pass" if result["exact_expected_call"] and token_ids and not observation.corrupted and nonfinite_numeric_values == 0 and result["token_count_exact"] else "fail"
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8888/v1")
    parser.add_argument("--model", default=os.environ.get("Q38_SERVED_MODEL_NAME", "Qwen3.8-Flash-Next-NVFP4"))
    # Thinking-enabled tool calls need room for the short reasoning prefix
    # before the JSON arguments.  A 64-token cap can truncate a valid call
    # (leaving an empty argument string) even when the engine is healthy.
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--api-key", default=None)
    parser.add_argument(
        "--reasoning-effort",
        default=DEFAULT_REASONING_EFFORT,
        help="Optional OpenAI-compatible reasoning effort (default: low; empty disables it)",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps({"mode": "dry-run", "model": args.model, "tool": TOOL_NAME, "raw_token_ids": True, "reasoning_effort": args.reasoning_effort or None}, indent=2, sort_keys=True))
        return 0
    try:
        result = run(
            args.base_url,
            args.model,
            api_key=args.api_key or os.environ.get("Q38_API_KEY"),
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort or None,
        )
    except (OSError, urllib.error.URLError, urllib.error.HTTPError, ValueError, json.JSONDecodeError) as exc:
        print(f"tool call smoke failed: {exc}", file=sys.stderr)
        return 2
    if args.output_dir:
        write_artifact(args.output_dir, "tool-call-smoke.json", result)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
