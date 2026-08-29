"""Authenticated wrappers for SGLang lifecycle controls."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from engine.q38_gb10.errors import EngineError


def post_control(
    base_url: str,
    action: str,
    *,
    api_key: str | None = None,
    payload: dict[str, Any] | None = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    allowed = {
        "pause": ("/pause_generation", {"mode": "abort"}),
        "continue": ("/continue_generation", {}),
        "abort-all": ("/abort_request", {"rid": "", "abort_all": True}),
        "flush": ("/flush_cache", {}),
    }
    if action not in allowed:
        raise ValueError(f"unsupported lifecycle action: {action}")
    path, default_payload = allowed[action]
    body = json.dumps(payload if payload is not None else default_payload).encode("utf-8")
    normalized = base_url.rstrip("/")
    if normalized.endswith("/v1"):
        normalized = normalized[:-3]
    request = urllib.request.Request(normalized + path, data=body, method="POST")
    request.add_header("Content-Type", "application/json")
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            text = response.read().decode("utf-8", errors="replace")
            if text:
                try:
                    parsed: Any = json.loads(text)
                except json.JSONDecodeError:
                    # SGLang's /flush_cache endpoint returns a plain-text
                    # confirmation while the other lifecycle endpoints use
                    # JSON.  Preserve that successful response instead of
                    # turning HTTP 200 into a client-side failure.
                    parsed = {"text": text}
            else:
                parsed = {}
            return {"action": action, "http_status": response.status, "response": parsed}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:1000]
        raise EngineError(f"lifecycle action {action} failed with HTTP {exc.code}: {detail}") from exc
