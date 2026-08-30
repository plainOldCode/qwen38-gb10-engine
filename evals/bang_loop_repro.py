#!/usr/bin/env python3
"""Deterministic, privacy-safe BANG-001 API harness.

The harness is intentionally an external client. It never reaches into a
running container or flushes caches as part of correctness evidence. Use
``q38-engine repro bang-001`` for a dry-run workload manifest and add
``--execute`` only against a deliberately selected endpoint.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping

# Running ``python evals/bang_loop_repro.py`` must work without requiring the
# caller to pre-set PYTHONPATH (the container entrypoint uses this form).
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.q38_gb10.canary import RawTokenCanary
from engine.q38_gb10.evidence import Metrics, nonfinite_paths, observation_payload, sha256_text, write_artifact


DEFAULT_MODEL = os.environ.get("Q38_SERVED_MODEL_NAME", "Qwen3.8-Flash-Next-NVFP4")
# SGLang's native context gate is an input-plus-generation budget.  Keep the
# value here rather than duplicating it in each workload so an exact-token
# harness cannot accidentally manufacture an input that the server must
# reject before the model is exercised.
NATIVE_CONTEXT_LENGTH = 262_144
# The body is fitted once (cycle 0) and reused for every cycle.  Leave room for
# the fixed-width cycle/member suffix and tokenizer boundary effects when a
# later cycle is rendered.  This is deliberately small relative to the native
# gate, but makes the upper-bound contract fail closed instead of relying on a
# coincidental tokenization of the cycle marker.
PROMPT_TOKEN_SAFETY_MARGIN = 1_024
TOOL = {
    "type": "function",
    "function": {
        "name": "lookup_release_note",
        "description": "Return a deterministic release note for a named component.",
        "parameters": {
            "type": "object",
            "properties": {"component": {"type": "string"}},
            "required": ["component"],
            "additionalProperties": False,
        },
    },
}


@dataclass(frozen=True)
class Workload:
    context_target: int = 132_000
    fresh_tail_target: int = 33_000
    output_tokens: int = 128
    cycles: int = 100
    thinking: bool = True
    tools: bool = True
    raw_token_probe: bool = True

    def prompt(self, *, cycle: int, fresh: bool = False) -> str:
        # The repeated body is synthetic and public. A cycle marker prevents
        # accidental server-side prefix reuse for the fresh member.
        seed = (
            "You are evaluating a deterministic Qwen3.8 Flash engine. "
            "Reason about the supplied release-note records and call the tool "
            "only when the component is missing. Keep the final answer short.\n"
        )
        record = "component=engine; status=stable; owner=runtime; version=2026-08-29\n"
        cached_body: str | None = None
        if os.environ.get("Q38_TOKENIZER_PATH"):
            cached_body, fresh_body = _exact_workload_bodies(
                seed=seed,
                record=record,
                tail_record="component=fresh; status=staggered; owner=bang-001; version=2026-08-29\n",
                context_target=self.context_target,
                fresh_tail_target=self.fresh_tail_target,
                thinking=self.thinking,
                tools=self.tools,
                output_tokens=self.output_tokens,
            )
            if fresh and self.fresh_tail_target > 0:
                body = fresh_body
            else:
                body = cached_body
        else:
            cached_chars = max(1024, self.context_target * 4)
            cached_body = (record * ((cached_chars // len(record)) + 1))[:cached_chars]
            if fresh and self.fresh_tail_target > 0:
                tail_record = "component=fresh; status=staggered; owner=bang-001; version=2026-08-29\n"
                tail_chars = max(1024, self.fresh_tail_target * 4)
                body = cached_body + (tail_record * ((tail_chars // len(tail_record)) + 1))[:tail_chars]
            else:
                body = cached_body
        # The fresh member extends the exact cached prefix with a unique tail;
        # this models the observed >=99% prefix hit while still changing the
        # decode batch's prompt length.
        # ``body`` is fitted with the local tokenizer above when available;
        # hosts without the optional model dependencies retain the documented
        # four-character estimate and mark the manifest non-exact.
        # Keep the marker width stable across cycles.  The exact fitter uses
        # cycle 0 and reserves a safety margin, while fixed-width digits make
        # later renders comparable instead of occasionally adding a token at a
        # decimal-length boundary.
        suffix = f"\ncycle={cycle:08d}; member={'fresh' if fresh else 'cached'}; answer with READY."
        return seed + body + suffix

    def messages(self, *, cycle: int, fresh: bool = False) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": "You are a correctness test client."},
            {"role": "user", "content": self.prompt(cycle=cycle, fresh=fresh)},
        ]


LIFECYCLE_VARIANTS = (
    "normal-completion",
    "disconnect",
    "abort",
    "retract",
    "immediate-retry",
    "cache-eviction",
    "c4-to-c1",
    "effective-max-to-c1",
    "tracking-boundary",
    "page-boundary",
)


_TOKENIZER_CACHE: dict[str, Any] = {}
_EXACT_WORKLOAD_CACHE: dict[tuple[str, int, int, bool, bool, int], tuple[str, str]] = {}


def _fit_repeated_unit(
    *,
    prefix: str,
    unit: str,
    suffix: str,
    target_tokens: int,
    count_candidate: Callable[[str], tuple[int, bool]] | None = None,
) -> str | None:
    """Fit a deterministic repeated record to a tokenizer target.

    ``Workload`` used a four-character estimate before the runtime image was
    available.  Qwen's release-note record is denser than that estimate, so a
    132K request accidentally became ~197K tokens.  When the optional local
    tokenizer is present, choose the largest repeated-unit count that stays at
    or below the requested budget with a bounded binary search.  The caller may
    provide a rendered-chat-template counter; this is required for Qwen tool
    and thinking requests because the server counts the framed prompt, not the
    raw user content.  Returning ``None`` cleanly selects the original estimate
    on developer/CI hosts.
    """

    if target_tokens < 1 or not unit or not os.environ.get("Q38_TOKENIZER_PATH"):
        return None
    counter = count_candidate or _token_count
    base_count, exact = counter(prefix + suffix)
    if not exact:
        return None
    if base_count >= target_tokens:
        return ""
    counts: dict[int, int] = {0: base_count}

    def count_for(units: int) -> int:
        if units not in counts:
            count, available = counter(prefix + (unit * units) + suffix)
            if not available:
                raise RuntimeError("configured tokenizer became unavailable while fitting workload")
            counts[units] = count
        return counts[units]

    # Estimate the record's token density from a tiny probe before choosing
    # the binary-search upper bound.  Treating every record as one token can
    # allocate a multi-million-token temporary string (the old 132K target
    # produced a 3.3M-token warning in the runtime image).
    probe_units = min(32, max(1, target_tokens - base_count))
    probe_count = count_for(probe_units)
    tokens_per_unit = max(1.0, (probe_count - base_count) / probe_units)
    estimated_units = int(math.ceil((target_tokens - base_count) / tokens_per_unit * 1.25))
    high = max(1, estimated_units)
    while count_for(high) < target_tokens and high < target_tokens * 16 + 1024:
        high *= 2
    low = 0
    best_at_or_below = 0
    while low <= high:
        middle = (low + high) // 2
        if count_for(middle) <= target_tokens:
            best_at_or_below = middle
            low = middle + 1
        else:
            high = middle - 1
    return unit * best_at_or_below


def _tokenizer_for_path(model_path: str) -> Any | None:
    """Load and cache the exact local tokenizer used by the serving image."""

    if not model_path:
        return None
    tokenizer = _TOKENIZER_CACHE.get(model_path)
    if tokenizer is not None:
        return tokenizer
    try:
        from transformers import AutoTokenizer  # type: ignore

        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=True,
        )
    except Exception:
        return None
    _TOKENIZER_CACHE[model_path] = tokenizer
    return tokenizer


def _rendered_prompt_token_count(
    user_content: str,
    *,
    thinking: bool,
    tools: bool,
) -> tuple[int, bool]:
    """Count the prompt exactly as SGLang's OpenAI adapter does.

    SGLang renders Qwen's template first and then calls ``encode`` with
    ``add_special_tokens=False``.  Counting only ``user_content`` can look
    exact while still exceeding ``max_model_len`` once the system/tool frame
    and generation prompt are added.  Keep this helper deliberately aligned
    with ``serving_chat._process_messages`` and the request payload assembled
    by :class:`OpenAIStreamClient`.
    """

    model_path = os.environ.get("Q38_TOKENIZER_PATH", "")
    tokenizer = _tokenizer_for_path(model_path)
    if tokenizer is None:
        return max(1, len(user_content) // 4), False
    messages = [
        {"role": "system", "content": "You are a correctness test client."},
        {"role": "user", "content": user_content},
    ]
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
        "enable_thinking": thinking,
        "preserve_thinking": thinking,
    }
    if tools:
        kwargs["tools"] = [TOOL]
    try:
        rendered = tokenizer.apply_chat_template(messages, **kwargs)
        if not isinstance(rendered, str):
            return max(1, len(user_content) // 4), False
        # Match SGLang's explicit render-then-encode path.  In particular, do
        # not let the tokenizer add a second BOS token around the template.
        return _encoded_token_count(tokenizer, rendered), True
    except Exception:
        # Optional tokenizer dependencies/files may be incomplete on a host
        # used only for dry-run manifests.  Preserve the documented estimate
        # and let the correctness gate remain closed via ``exact=False``.
        return max(1, len(user_content) // 4), False


def _exact_workload_bodies(
    *,
    seed: str,
    record: str,
    tail_record: str,
    context_target: int,
    fresh_tail_target: int,
    thinking: bool,
    tools: bool,
    output_tokens: int,
) -> tuple[str, str]:
    """Return cached/fresh bodies sized to the requested token budgets."""

    tokenizer_path = os.environ.get("Q38_TOKENIZER_PATH", "")
    key = (tokenizer_path, context_target, fresh_tail_target, thinking, tools, output_tokens)
    cached = _EXACT_WORKLOAD_CACHE.get(key)
    if cached is not None:
        return cached
    # ``max_model_len`` covers prompt plus the requested completion.  Keep a
    # bounded safety margin because this helper is fitted with cycle 0's
    # suffix and reused for later cycle markers.
    max_prompt_tokens = max(
        1,
        NATIVE_CONTEXT_LENGTH - max(0, int(output_tokens)) - PROMPT_TOKEN_SAFETY_MARGIN,
    )
    count_rendered = lambda candidate: _rendered_prompt_token_count(  # noqa: E731
        candidate,
        thinking=thinking,
        tools=tools,
    )
    cached_suffix = "\ncycle=00000000; member=cached; answer with READY."
    cached_body = _fit_repeated_unit(
        prefix=seed,
        unit=record,
        suffix=cached_suffix,
        target_tokens=min(context_target, max_prompt_tokens),
        count_candidate=count_rendered,
    )
    if cached_body is None:
        # The caller only reaches this helper when a tokenizer path is set,
        # but it may still be unusable (missing optional dependencies/files).
        # Preserve the same fallback shape as the legacy path.
        cached_chars = max(1024, context_target * 4)
        cached_body = (record * ((cached_chars // len(record)) + 1))[:cached_chars]
    if fresh_tail_target > 0:
        fresh_suffix = "\ncycle=00000000; member=fresh; answer with READY."
        fresh_tail = _fit_repeated_unit(
            prefix=seed + cached_body,
            unit=tail_record,
            suffix=fresh_suffix,
            target_tokens=min(context_target + fresh_tail_target, max_prompt_tokens),
            count_candidate=count_rendered,
        )
        if fresh_tail is None:
            tail_chars = max(1024, fresh_tail_target * 4)
            fresh_body = cached_body + (tail_record * ((tail_chars // len(tail_record)) + 1))[:tail_chars]
        else:
            fresh_body = cached_body + fresh_tail
    else:
        fresh_body = cached_body
    _EXACT_WORKLOAD_CACHE[key] = (cached_body, fresh_body)
    return cached_body, fresh_body


def _integer_token_list(value: Any) -> list[int] | None:
    """Return a provider token list only when every element is a real int."""

    if not isinstance(value, list) or any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in value):
        return None
    return [int(item) for item in value]


def _completion_tokens(payload: Mapping[str, Any]) -> int | None:
    """Read the provider completion count from usage or SGLang meta_info."""

    for container_name in ("usage", "meta_info"):
        container = payload.get(container_name)
        if not isinstance(container, Mapping):
            continue
        value = container.get("completion_tokens")
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return int(value)
    return None


def _token_count(text: str) -> tuple[int, bool]:
    """Return exact count when a local tokenizer is available, estimate otherwise."""

    model_path = os.environ.get("Q38_TOKENIZER_PATH")
    if model_path:
        tokenizer = _tokenizer_for_path(model_path)
        if tokenizer is not None:
            try:
                return _encoded_token_count(tokenizer, text), True
            except Exception:
                pass
    return max(1, len(text) // 4), False


def _encoded_token_count(tokenizer: Any, text: str) -> int:
    """Count IDs without Transformers' advisory max-length warning.

    The fitting search intentionally probes a candidate just above the target
    to find the final at-or-below repeat count.  ``PreTrainedTokenizerBase``
    emits a scary ``Token indices sequence length`` warning for that probe even
    though the candidate is never sent to the server.  The Rust backend is the
    same tokenizer implementation and preserves added special tokens, while
    avoiding the advisory warning and its extra Python conversion.
    """

    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None:
        encoded = backend.encode(text, add_special_tokens=False)
        ids = getattr(encoded, "ids", None)
        if isinstance(ids, list):
            return len(ids)
    return len(tokenizer.encode(text, add_special_tokens=False))


def _iter_sse(response: Any) -> Iterator[dict[str, Any]]:
    event: list[str] = []
    for raw_line in response:
        line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
        if line.startswith("data:"):
            event.append(line[5:].lstrip())
        elif not line and event:
            data = "\n".join(event)
            event = []
            if data == "[DONE]":
                return
            try:
                value = json.loads(data)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                yield value
    if event:
        data = "\n".join(event)
        if data and data != "[DONE]":
            try:
                value = json.loads(data)
                if isinstance(value, dict):
                    yield value
            except json.JSONDecodeError:
                return


def _extract_token_ids(payload: Mapping[str, Any]) -> list[int]:
    """Accept provider extensions without assuming one non-standard wire shape."""

    for key in ("token_ids", "output_token_ids", "generated_token_ids"):
        value = _integer_token_list(payload.get(key))
        if value is not None:
            return value
    top_meta = payload.get("meta_info")
    if isinstance(top_meta, dict):
        for key in ("output_ids", "token_ids", "generated_token_ids"):
            value = _integer_token_list(top_meta.get(key))
            if value is not None:
                return value
    ids: list[int] = []
    for choice in payload.get("choices", []) if isinstance(payload.get("choices"), list) else []:
        if not isinstance(choice, dict):
            continue
        logprobs = choice.get("logprobs")
        direct_ids_found = False
        for key in ("token_ids", "output_ids"):
            value = _integer_token_list(choice.get(key))
            if value is not None:
                ids.extend(value)
                direct_ids_found = True
        meta_info = choice.get("meta_info")
        if not direct_ids_found and isinstance(meta_info, dict):
            value = meta_info.get("output_ids", meta_info.get("token_ids"))
            value = _integer_token_list(value)
            if value is not None:
                ids.extend(value)
        if isinstance(logprobs, dict):
            for item in logprobs.get("content", []) if isinstance(logprobs.get("content"), list) else []:
                if isinstance(item, dict):
                    token_id = item.get("token_id", item.get("id"))
                    if isinstance(token_id, int) and not isinstance(token_id, bool) and token_id >= 0:
                        ids.append(int(token_id))
    return ids


def _response_evidence(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Keep bounded logits/logprob and timing metadata at the raw boundary."""

    choices = payload.get("choices") if isinstance(payload.get("choices"), list) else []
    first = choices[0] if choices and isinstance(choices[0], dict) else {}
    logprobs = first.get("logprobs")
    if isinstance(logprobs, dict) and isinstance(logprobs.get("content"), list):
        logprobs = dict(logprobs)
        logprobs["content"] = logprobs["content"][:64]
    evidence: dict[str, Any] = {
        "finish_reason": first.get("finish_reason"),
        "logprobs": logprobs,
        "usage": payload.get("usage"),
    }
    meta = payload.get("meta_info")
    if isinstance(meta, dict):
        output_ids = meta.get("output_ids")
        if isinstance(output_ids, list):
            # Keep enough context to identify the first divergence without
            # embedding an entire private completion in every cycle artifact.
            output_ids = output_ids[:64]
        evidence["meta_info"] = {
            key: meta[key]
            for key in (
                "prompt_tokens",
                "completion_tokens",
                "cached_tokens",
                "cache_hit_tokens",
                "output_ids",
            )
            if key in meta
        }
        if "output_ids" in evidence["meta_info"]:
            evidence["meta_info"]["output_ids"] = output_ids
    return evidence


def _response_token_count_exact(response: Mapping[str, Any]) -> bool:
    """Require provider usage and raw generated IDs to describe the same output."""

    token_ids = response.get("token_ids")
    completion_tokens = response.get("completion_tokens")
    return (
        isinstance(token_ids, list)
        and all(isinstance(token, int) and not isinstance(token, bool) and token >= 0 for token in token_ids)
        and isinstance(completion_tokens, int)
        and not isinstance(completion_tokens, bool)
        and completion_tokens >= 0
        and len(token_ids) == completion_tokens
    )


class OpenAIStreamClient:
    def __init__(
        self,
        base_url: str,
        *,
        model: str = DEFAULT_MODEL,
        api_key: str | None = None,
        timeout: float = 600.0,
        raw_token_probe: bool = True,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.raw_token_probe = raw_token_probe

    def complete(self, messages: list[dict[str, str]], *, thinking: bool, tools: bool, max_tokens: int) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "top_p": 1,
            "max_tokens": max_tokens,
            "stream": not self.raw_token_probe,
            "logprobs": True,
            "top_logprobs": 0,
            "enable_thinking": thinking,
            "preserve_thinking": thinking,
            # Qwen3.8's chat template consumes these switches through the
            # template kwargs channel.  Keep the top-level fields for
            # OpenAI-compatible clients, but make the rendered prompt
            # contract explicit so ``enable_thinking=false`` is not silently
            # ignored by a provider adapter.
            "chat_template_kwargs": {
                "enable_thinking": thinking,
                "preserve_thinking": thinking,
            },
            "seed": 20260829,
        }
        if self.raw_token_probe:
            # SGLang intentionally rejects return_token_ids with streaming.
            # The non-stream debug request is the authoritative pre-parser
            # token boundary; a separate streaming smoke suite covers wire
            # streaming semantics.
            body["return_token_ids"] = True
            body["return_meta_info"] = True
        else:
            body["stream_options"] = {"include_usage": True}
        if tools:
            body["tools"] = [TOOL]
            body["tool_choice"] = "auto"
        encoded = json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=encoded,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json" if self.raw_token_probe else "text/event-stream",
            },
        )
        if self.api_key:
            request.add_header("Authorization", f"Bearer {self.api_key}")
        started = time.monotonic()
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        token_ids: list[int] = []
        chunks = 0
        finish_reason = None
        completion_tokens = None
        nonfinite_numeric_values = 0
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                if self.raw_token_probe:
                    payload = json.loads(response.read().decode("utf-8", errors="replace"))
                    nonfinite_numeric_values = len(nonfinite_paths(payload))
                    chunks = 1
                    token_ids.extend(_extract_token_ids(payload))
                    choices = payload.get("choices", []) if isinstance(payload, dict) else []
                    if choices and isinstance(choices[0], dict):
                        message = choices[0].get("message", {})
                        if isinstance(message, dict):
                            if isinstance(message.get("content"), str):
                                text_parts.append(message["content"])
                            if isinstance(message.get("reasoning_content"), str):
                                reasoning_parts.append(message["reasoning_content"])
                        finish_reason = choices[0].get("finish_reason")
                    completion_tokens = _completion_tokens(payload if isinstance(payload, dict) else {})
                    response_evidence = _response_evidence(payload if isinstance(payload, dict) else {})
                else:
                    response_evidence = {}
                    chunks_iter = _iter_sse(response)
                    for chunk in chunks_iter:
                        chunks += 1
                        nonfinite_numeric_values += len(nonfinite_paths(chunk))
                        token_ids.extend(_extract_token_ids(chunk))
                        completion_tokens = _completion_tokens(chunk if isinstance(chunk, dict) else {})
                        for choice in chunk.get("choices", []) if isinstance(chunk.get("choices"), list) else []:
                            if not isinstance(choice, dict):
                                continue
                            finish_reason = choice.get("finish_reason") or finish_reason
                            delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
                            if isinstance(delta.get("content"), str):
                                text_parts.append(delta["content"])
                            if isinstance(delta.get("reasoning_content"), str):
                                reasoning_parts.append(delta["reasoning_content"])
                        if isinstance(chunk, dict) and len(response_evidence) == 0:
                            response_evidence = _response_evidence(chunk)
        except urllib.error.HTTPError as exc:
            details = exc.read().decode("utf-8", errors="replace")[:1000]
            raise RuntimeError(f"HTTP {exc.code}: {details}") from exc
        elapsed = time.monotonic() - started
        return {
            "text": "".join(text_parts),
            "reasoning_content": "".join(reasoning_parts),
            "token_ids": token_ids,
            "chunks": chunks,
            "finish_reason": finish_reason,
            "completion_tokens": completion_tokens,
            "response_evidence": response_evidence,
            "nonfinite_numeric_values": nonfinite_numeric_values,
            "elapsed_s": elapsed,
        }


def workload_manifest(workload: Workload) -> dict[str, Any]:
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
    native_input_budget = max(1, NATIVE_CONTEXT_LENGTH - max(0, workload.output_tokens))
    fitted_prompt_budget = max(1, native_input_budget - PROMPT_TOKEN_SAFETY_MARGIN)
    return {
        "case": "BANG-001",
        "protocol": "synthetic-prefix-c1-c2-c1",
        "context_target": workload.context_target,
        "fresh_tail_target": workload.fresh_tail_target,
        "cached_prompt_tokens": cached_count,
        "fresh_prompt_tokens": fresh_count,
        "cached_user_content_tokens": cached_user_count,
        "fresh_user_content_tokens": fresh_user_count,
        "token_count_exact": cached_exact and fresh_exact,
        "prompt_token_source": "rendered-chat-template" if cached_exact and fresh_exact else "four-character-estimate",
        "native_context_length": NATIVE_CONTEXT_LENGTH,
        "native_input_budget": native_input_budget,
        "fitted_prompt_budget": fitted_prompt_budget,
        "prompt_budget_ok": (
            cached_count <= fitted_prompt_budget
            and fresh_count <= fitted_prompt_budget
            and cached_count + max(0, workload.output_tokens) <= NATIVE_CONTEXT_LENGTH
            and fresh_count + max(0, workload.output_tokens) <= NATIVE_CONTEXT_LENGTH
        ),
        "user_content_token_count_exact": cached_user_exact and fresh_user_exact,
        "cached_prompt_sha256": sha256_text(cached),
        "fresh_prompt_sha256": sha256_text(fresh),
        "cycles": workload.cycles,
        "thinking": workload.thinking,
        "tools": workload.tools,
        "seed": 20260829,
        "expected_sequence": ["C1", "C2", "C1"],
        "transport": "raw-token-probe-nonstream" if workload.raw_token_probe else "openai-streaming",
    }


def run(workload: Workload, *, client: OpenAIStreamClient, output_dir: Path | None) -> int:
    manifest = workload_manifest(workload)
    canary = RawTokenCanary(zero_token_id=0)
    metrics = Metrics()
    raw_token_ids_observable = False
    response_token_count_exact = True
    nonfinite_numeric_values = 0
    completed_cycles = 0

    def write_summary(status: str) -> None:
        if not output_dir:
            return
        write_artifact(
            output_dir,
            "bang-001-summary.json",
            {
                "manifest": manifest,
                "requested_cycles": workload.cycles,
                "completed_cycles": completed_cycles,
                "metrics": metrics.snapshot(),
                "detections": canary.detections,
                "raw_token_ids_observable": raw_token_ids_observable,
                "token_count_exact": bool(manifest.get("token_count_exact")) and response_token_count_exact,
                "prompt_token_count_exact": manifest.get("token_count_exact"),
                "prompt_budget_ok": manifest.get("prompt_budget_ok"),
                "response_token_count_exact": response_token_count_exact,
                "nonfinite_numeric_values": nonfinite_numeric_values,
                "status": status,
                "correctness_interpretation": "raw-token gate is unobservable" if not raw_token_ids_observable else "raw-token gate observed",
            },
        )
    if output_dir:
        write_artifact(output_dir, "bang-001-manifest.json", manifest)
    for cycle in range(workload.cycles):
        requests = {
            "c1-warm": (workload.messages(cycle=cycle, fresh=False), False),
            "c2-fresh": (workload.messages(cycle=cycle, fresh=True), True),
        }
        responses: dict[str, dict[str, Any]] = {}
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = {
                executor.submit(
                    client.complete,
                    messages,
                    thinking=workload.thinking,
                    tools=workload.tools,
                    max_tokens=workload.output_tokens,
                ): label
                for label, (messages, _fresh) in requests.items()
            }
            for future in as_completed(futures):
                label = futures[future]
                try:
                    response = future.result()
                except Exception as exc:
                    metrics.inc("request_errors")
                    if output_dir:
                        write_artifact(
                            output_dir,
                            f"bang-001-error-{cycle:04d}-{label}.json",
                            {"cycle": cycle, "member": label, "error": f"{type(exc).__name__}: {exc}"},
                        )
                    print(f"BANG-001 request failed at cycle={cycle} member={label}; stop", file=sys.stderr)
                    write_summary("fail")
                    return 1
                responses[label] = response
                raw_token_ids_observable = raw_token_ids_observable or bool(response.get("token_ids"))
                response_token_count_exact = response_token_count_exact and _response_token_count_exact(response)
                nonfinite_numeric_values += int(response.get("nonfinite_numeric_values", 0) or 0)
                observation = canary.observe(
                    f"bang-001:{cycle}:{label}",
                    response.get("token_ids", ()),
                    metadata={"cycle": cycle, "member": label, "response": response.get("response_evidence", {})},
                )
                if observation.corrupted:
                    metrics.inc("raw_token_zero_detections")
                    if output_dir:
                        write_artifact(output_dir, f"bang-001-divergence-{cycle:04d}.json", observation_payload(observation))
                    print(f"BANG-001 divergence at cycle={cycle} member={label}; stop", file=sys.stderr)
                    write_summary("fail")
                    return 1
        # The third C1 request is intentionally serialized after C2 completion
        # to exercise the C2 -> C1 compaction transition.
        try:
            c1_after = client.complete(
                workload.messages(cycle=cycle, fresh=False),
                thinking=workload.thinking,
                tools=workload.tools,
                max_tokens=workload.output_tokens,
            )
        except Exception as exc:
            metrics.inc("request_errors")
            if output_dir:
                write_artifact(
                    output_dir,
                    f"bang-001-error-{cycle:04d}-c1-after.json",
                    {"cycle": cycle, "member": "c1-after", "error": f"{type(exc).__name__}: {exc}"},
                )
            print(f"BANG-001 request failed at cycle={cycle} member=c1-after; stop", file=sys.stderr)
            write_summary("fail")
            return 1
        responses["c1-after"] = c1_after
        raw_token_ids_observable = raw_token_ids_observable or bool(c1_after.get("token_ids"))
        response_token_count_exact = response_token_count_exact and _response_token_count_exact(c1_after)
        nonfinite_numeric_values += int(c1_after.get("nonfinite_numeric_values", 0) or 0)
        observation = canary.observe(
            f"bang-001:{cycle}:c1-after",
            c1_after.get("token_ids", ()),
            metadata={"cycle": cycle, "member": "c1-after", "response": c1_after.get("response_evidence", {})},
        )
        if observation.corrupted:
            metrics.inc("raw_token_zero_detections")
            if output_dir:
                write_artifact(output_dir, f"bang-001-divergence-{cycle:04d}-after.json", observation_payload(observation))
            print(f"BANG-001 divergence at cycle={cycle} member=c1-after; stop", file=sys.stderr)
            write_summary("fail")
            return 1
        completed_cycles += 1
        metrics.observe("cycle_elapsed_s", time.monotonic() - started)
        if output_dir:
            write_artifact(
                output_dir,
                f"bang-001-cycle-{cycle:04d}.json",
                {
                    "cycle": cycle,
                    "responses": {
                        key: {k: v for k, v in value.items() if k not in {"text", "reasoning_content"}}
                        for key, value in responses.items()
                    },
                    "metrics": metrics.snapshot(),
                },
            )
        print(f"cycle={cycle + 1}/{workload.cycles} elapsed={metrics.samples['cycle_elapsed_s'][-1]:.2f}s")
    exact = bool(manifest.get("token_count_exact")) and response_token_count_exact
    if output_dir:
        write_summary(
            "pass"
            if raw_token_ids_observable
            and canary.detections == 0
            and exact
            and manifest.get("prompt_budget_ok")
            and nonfinite_numeric_values == 0
            else "unobservable"
        )
    if not raw_token_ids_observable:
        print("warning: endpoint exposed no raw token IDs; zero detections are not a correctness pass", file=sys.stderr)
        return 2
    if not exact:
        print("warning: prompt or provider output token counts are not exact; correctness gate remains closed", file=sys.stderr)
        return 2
    if not manifest.get("prompt_budget_ok"):
        print("warning: rendered prompt exceeds the native context budget; correctness gate remains closed", file=sys.stderr)
        return 2
    if nonfinite_numeric_values:
        print("warning: provider evidence contained NaN/Inf values; correctness gate remains closed", file=sys.stderr)
        return 2
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8888/v1")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--cycles", type=int, default=100)
    parser.add_argument("--context-target", type=int, default=132_000)
    parser.add_argument("--fresh-tail-target", type=int, default=33_000)
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--no-tools", action="store_true")
    parser.add_argument("--streaming", action="store_true", help="exercise streaming transport; raw token IDs are then provider-unobservable")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.cycles < 1:
        parser.error("--cycles must be positive")
    workload = Workload(
        context_target=args.context_target,
        fresh_tail_target=args.fresh_tail_target,
        output_tokens=args.output_tokens,
        cycles=args.cycles,
        thinking=not args.no_thinking,
        tools=not args.no_tools,
        raw_token_probe=not args.streaming,
    )
    manifest = workload_manifest(workload)
    if not args.execute:
        print(json.dumps({"mode": "dry-run", "manifest": manifest}, indent=2, sort_keys=True))
        return 0
    api_key = args.api_key or os.environ.get("Q38_API_KEY")
    client = OpenAIStreamClient(
        args.base_url,
        model=args.model,
        api_key=api_key,
        raw_token_probe=workload.raw_token_probe,
    )
    return run(workload, client=client, output_dir=args.output_dir)


if __name__ == "__main__":
    raise SystemExit(main())
