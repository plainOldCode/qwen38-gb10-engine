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
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

from engine.q38_gb10.canary import RawTokenCanary
from engine.q38_gb10.evidence import Metrics, observation_payload, sha256_text, write_artifact


DEFAULT_MODEL = os.environ.get("Q38_SERVED_MODEL_NAME", "Qwen3.8-Flash-Next-NVFP4")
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

    def prompt(self, *, cycle: int, fresh: bool = False) -> str:
        # The repeated body is synthetic and public. A cycle marker prevents
        # accidental server-side prefix reuse for the fresh member.
        seed = (
            "You are evaluating a deterministic Qwen3.8 Flash engine. "
            "Reason about the supplied release-note records and call the tool "
            "only when the component is missing. Keep the final answer short.\n"
        )
        record = "component=engine; status=stable; owner=runtime; version=2026-08-29\n"
        cached_chars = max(1024, self.context_target * 4)
        cached_body = (record * ((cached_chars // len(record)) + 1))[:cached_chars]
        # The fresh member extends the exact cached prefix with a unique tail;
        # this models the observed >=99% prefix hit while still changing the
        # decode batch's prompt length.
        if fresh:
            tail_record = "component=fresh; status=staggered; owner=bang-001; version=2026-08-29\n"
            tail_chars = max(1024, self.fresh_tail_target * 4)
            body = cached_body + (tail_record * ((tail_chars // len(tail_record)) + 1))[:tail_chars]
        else:
            body = cached_body
        suffix = f"\ncycle={cycle}; member={'fresh' if fresh else 'cached'}; answer with READY."
        return seed + body + suffix

    def messages(self, *, cycle: int, fresh: bool = False) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": "You are a correctness test client."},
            {"role": "user", "content": self.prompt(cycle=cycle, fresh=fresh)},
        ]


def _token_count(text: str) -> tuple[int, bool]:
    """Return exact count when a local tokenizer is available, estimate otherwise."""

    model_path = os.environ.get("Q38_TOKENIZER_PATH")
    if model_path:
        try:
            from transformers import AutoTokenizer  # type: ignore

            tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
            return len(tokenizer.encode(text, add_special_tokens=False)), True
        except Exception:
            pass
    return max(1, len(text) // 4), False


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
        value = payload.get(key)
        if isinstance(value, list) and all(isinstance(item, int) for item in value):
            return [int(item) for item in value]
    ids: list[int] = []
    for choice in payload.get("choices", []) if isinstance(payload.get("choices"), list) else []:
        if not isinstance(choice, dict):
            continue
        logprobs = choice.get("logprobs")
        if isinstance(logprobs, dict):
            for item in logprobs.get("content", []) if isinstance(logprobs.get("content"), list) else []:
                if isinstance(item, dict):
                    token_id = item.get("token_id", item.get("id"))
                    if isinstance(token_id, int):
                        ids.append(token_id)
    return ids


class OpenAIStreamClient:
    def __init__(self, base_url: str, *, model: str = DEFAULT_MODEL, api_key: str | None = None, timeout: float = 600.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def complete(self, messages: list[dict[str, str]], *, thinking: bool, tools: bool, max_tokens: int) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "top_p": 1,
            "max_tokens": max_tokens,
            "stream": True,
            "logprobs": True,
            "top_logprobs": 0,
            "enable_thinking": thinking,
            "preserve_thinking": thinking,
            "seed": 20260829,
        }
        if tools:
            body["tools"] = [TOOL]
            body["tool_choice"] = "auto"
        encoded = json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=encoded,
            method="POST",
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        )
        if self.api_key:
            request.add_header("Authorization", f"Bearer {self.api_key}")
        started = time.monotonic()
        text_parts: list[str] = []
        reasoning_parts: list[str] = []
        token_ids: list[int] = []
        chunks = 0
        finish_reason = None
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                for chunk in _iter_sse(response):
                    chunks += 1
                    token_ids.extend(_extract_token_ids(chunk))
                    for choice in chunk.get("choices", []) if isinstance(chunk.get("choices"), list) else []:
                        if not isinstance(choice, dict):
                            continue
                        finish_reason = choice.get("finish_reason") or finish_reason
                        delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
                        if isinstance(delta.get("content"), str):
                            text_parts.append(delta["content"])
                        if isinstance(delta.get("reasoning_content"), str):
                            reasoning_parts.append(delta["reasoning_content"])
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
            "elapsed_s": elapsed,
        }


def workload_manifest(workload: Workload) -> dict[str, Any]:
    cached = workload.prompt(cycle=0, fresh=False)
    fresh = workload.prompt(cycle=0, fresh=True)
    cached_count, cached_exact = _token_count(cached)
    fresh_count, fresh_exact = _token_count(fresh)
    return {
        "case": "BANG-001",
        "protocol": "synthetic-prefix-c1-c2-c1",
        "context_target": workload.context_target,
        "fresh_tail_target": workload.fresh_tail_target,
        "cached_prompt_tokens": cached_count,
        "fresh_prompt_tokens": fresh_count,
        "token_count_exact": cached_exact and fresh_exact,
        "cached_prompt_sha256": sha256_text(cached),
        "fresh_prompt_sha256": sha256_text(fresh),
        "cycles": workload.cycles,
        "thinking": workload.thinking,
        "tools": workload.tools,
        "seed": 20260829,
        "expected_sequence": ["C1", "C2", "C1"],
    }


def run(workload: Workload, *, client: OpenAIStreamClient, output_dir: Path | None) -> int:
    manifest = workload_manifest(workload)
    canary = RawTokenCanary(zero_token_id=0)
    metrics = Metrics()
    raw_token_ids_observable = False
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
                response = future.result()
                responses[label] = response
                raw_token_ids_observable = raw_token_ids_observable or bool(response.get("token_ids"))
                observation = canary.observe(
                    f"bang-001:{cycle}:{label}",
                    response.get("token_ids", ()),
                    metadata={"cycle": cycle, "member": label},
                )
                if observation.corrupted:
                    metrics.inc("raw_token_zero_detections")
                    if output_dir:
                        write_artifact(output_dir, f"bang-001-divergence-{cycle:04d}.json", observation_payload(observation))
                    print(f"BANG-001 divergence at cycle={cycle} member={label}; stop", file=sys.stderr)
                    return 1
        # The third C1 request is intentionally serialized after C2 completion
        # to exercise the C2 -> C1 compaction transition.
        c1_after = client.complete(
            workload.messages(cycle=cycle, fresh=False),
            thinking=workload.thinking,
            tools=workload.tools,
            max_tokens=workload.output_tokens,
        )
        responses["c1-after"] = c1_after
        raw_token_ids_observable = raw_token_ids_observable or bool(c1_after.get("token_ids"))
        observation = canary.observe(
            f"bang-001:{cycle}:c1-after",
            c1_after.get("token_ids", ()),
            metadata={"cycle": cycle, "member": "c1-after"},
        )
        if observation.corrupted:
            metrics.inc("raw_token_zero_detections")
            if output_dir:
                write_artifact(output_dir, f"bang-001-divergence-{cycle:04d}-after.json", observation_payload(observation))
            print(f"BANG-001 divergence at cycle={cycle} member=c1-after; stop", file=sys.stderr)
            return 1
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
    if output_dir:
        write_artifact(
            output_dir,
            "bang-001-summary.json",
            {
                "manifest": manifest,
                "metrics": metrics.snapshot(),
                "detections": canary.detections,
                "raw_token_ids_observable": raw_token_ids_observable,
                "correctness_interpretation": "raw-token gate is unobservable" if not raw_token_ids_observable else "raw-token gate observed",
            },
        )
    if not raw_token_ids_observable:
        print("warning: endpoint exposed no raw token IDs; zero detections are not a correctness pass", file=sys.stderr)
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
    )
    manifest = workload_manifest(workload)
    if not args.execute:
        print(json.dumps({"mode": "dry-run", "manifest": manifest}, indent=2, sort_keys=True))
        return 0
    api_key = args.api_key or os.environ.get("Q38_API_KEY")
    client = OpenAIStreamClient(args.base_url, model=args.model, api_key=api_key)
    return run(workload, client=client, output_dir=args.output_dir)


if __name__ == "__main__":
    raise SystemExit(main())
