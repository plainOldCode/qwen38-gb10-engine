#!/usr/bin/env python3
"""Exercise the public SGLang #36537 thinking/tools token boundary.

The issue reports a repeated raw token-ID-0 stream when thinking, a
deterministic tool call, and the ``qwen3_coder`` parser are combined.  The
server-side parser is selected by the profile; this client makes the request
shape explicit and checks the response before detokenization.  A matching
non-thinking control is run by default so a parser-only failure is not
silently labelled a model failure.
"""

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
from evals.tool_call_smoke import TOOL_NAME, validate_tool_response


ISSUE_URL = "https://github.com/sgl-project/sglang/issues/36537"
DEFAULT_MODEL = os.environ.get("Q38_SERVED_MODEL_NAME", "Qwen3.8-Flash-Next-NVFP4")
TOOL = {
    "type": "function",
    "function": {
        "name": TOOL_NAME,
        "description": "Return a deterministic release note.",
        "parameters": {
            "type": "object",
            "properties": {"component": {"type": "string"}},
            "required": ["component"],
            "additionalProperties": False,
        },
    },
}


def request_body(
    model: str,
    *,
    thinking: bool,
    max_tokens: int,
    reasoning_effort: str | None,
) -> dict[str, Any]:
    """Build the deterministic issue-shaped request without a secret."""

    body: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": "Call lookup_release_note for component qwen38."}],
        "temperature": 0,
        "top_p": 1,
        "max_tokens": max_tokens,
        "stream": False,
        "enable_thinking": thinking,
        "preserve_thinking": thinking,
        "chat_template_kwargs": {
            "enable_thinking": thinking,
            "preserve_thinking": thinking,
        },
        "seed": 20260829,
        "tools": [TOOL],
        "tool_choice": {"type": "function", "function": {"name": TOOL_NAME}},
        "return_token_ids": True,
        "return_meta_info": True,
    }
    if thinking and reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    return body


def validate_response(payload: dict[str, Any], *, mode: str) -> dict[str, Any]:
    """Return a fail-closed raw-token and tool-call result for one request."""

    tool = validate_tool_response(payload)
    token_ids = _extract_token_ids(payload)
    completion_tokens = _completion_tokens(payload)
    observation = RawTokenCanary().observe(f"issue-36537-{mode}", token_ids)
    nonfinite = len(nonfinite_paths(payload))
    exact_count = _response_token_count_exact(
        {"token_ids": token_ids, "completion_tokens": completion_tokens}
    )
    passed = bool(
        token_ids
        and tool["exact_expected_call"]
        and not observation.corrupted
        and nonfinite == 0
        and exact_count
    )
    return {
        "mode": mode,
        "issue": ISSUE_URL,
        "server_tool_call_parser": "qwen3_coder (profile auto)",
        "exact_expected_call": tool["exact_expected_call"],
        "tool_call_count": tool["tool_call_count"],
        "tool_names": tool["tool_names"],
        "tool_arguments": tool["tool_arguments"],
        "token_ids": token_ids,
        "raw_token_ids_observable": bool(token_ids),
        "raw_token_zero": observation.corrupted,
        "nonfinite_numeric_values": nonfinite,
        "completion_tokens": completion_tokens,
        "token_count_exact": exact_count,
        "usage": payload.get("usage", {}),
        "status": "pass" if passed else "fail",
    }


def _post(base_url: str, body: dict[str, Any], *, api_key: str | None) -> dict[str, Any]:
    request = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = json.loads(response.read().decode("utf-8", errors="replace"))
    if not isinstance(payload, dict):
        raise ValueError("issue #36537 response must be a JSON object")
    return payload


def failure_result(
    exc: BaseException,
    *,
    model: str,
    reasoning_effort: str | None,
) -> dict[str, Any]:
    """Build a redaction-safe artifact when the provider rejects a request.

    A repeated-zero canary is deliberately returned as HTTP 400.  The
    failure must still leave an auditable artifact; otherwise the most
    important regression would only exist in an operator's terminal output.
    ``HTTPError.read`` is best-effort because some transports close the body
    while raising the exception.
    """

    detail: dict[str, Any] = {
        "type": type(exc).__name__,
        "message": str(exc),
    }
    if isinstance(exc, urllib.error.HTTPError):
        detail["status"] = exc.code
        try:
            body = exc.read(4096).decode("utf-8", errors="replace")
        except Exception as read_exc:  # pragma: no cover - transport-specific
            detail["body_read_error"] = f"{type(read_exc).__name__}: {read_exc}"
        else:
            if body:
                detail["body"] = body
    return {
        "issue": ISSUE_URL,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "cases": [],
        "status": "fail",
        "error": detail,
    }


def run(
    base_url: str,
    model: str,
    *,
    api_key: str | None,
    max_tokens: int,
    reasoning_effort: str | None,
    include_control: bool = True,
) -> dict[str, Any]:
    started = time.monotonic()
    cases = [("thinking-tools", True)]
    if include_control:
        cases.append(("nonthinking-control", False))
    results = []
    for mode, thinking in cases:
        body = request_body(
            model,
            thinking=thinking,
            max_tokens=max_tokens,
            reasoning_effort=reasoning_effort if thinking else None,
        )
        results.append(validate_response(_post(base_url, body, api_key=api_key), mode=mode))
    return {
        "issue": ISSUE_URL,
        "reasoning_effort": reasoning_effort,
        "cases": results,
        "elapsed_s": time.monotonic() - started,
        "status": "pass" if all(item["status"] == "pass" for item in results) else "fail",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8888/v1")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--reasoning-effort", default=os.environ.get("Q38_REASONING_EFFORT", "low"))
    parser.add_argument("--no-control", action="store_true", help="run only the thinking+tools issue-shaped case")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps({
            "mode": "dry-run",
            "issue": ISSUE_URL,
            "model": args.model,
            "thinking": True,
            "tools": True,
            "reasoning_effort": args.reasoning_effort or None,
            "server_tool_call_parser": "qwen3_coder (profile auto)",
            "raw_token_ids": True,
        }, indent=2, sort_keys=True))
        return 0
    try:
        result = run(
            args.base_url,
            args.model,
            api_key=args.api_key or os.environ.get("Q38_API_KEY"),
            max_tokens=args.max_tokens,
            reasoning_effort=args.reasoning_effort or None,
            include_control=not args.no_control,
        )
    except (OSError, urllib.error.URLError, urllib.error.HTTPError, ValueError, json.JSONDecodeError) as exc:
        result = failure_result(
            exc,
            model=args.model,
            reasoning_effort=args.reasoning_effort or None,
        )
        if args.output_dir:
            write_artifact(args.output_dir, "issue-36537-regression.json", result)
        print(f"issue #36537 regression failed: {exc}", file=sys.stderr)
        return 2
    if args.output_dir:
        write_artifact(args.output_dir, "issue-36537-regression.json", result)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
