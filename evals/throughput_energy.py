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
import re
import shlex
import sys
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.q38_gb10.evidence import nonfinite_paths, write_artifact
from engine.q38_gb10.hardware import parse_nvidia_smi_csv
from engine.q38_gb10.metrics import (
    AcceptanceSample,
    PowerSample,
    Trial,
    find_metric,
    parse_prometheus,
    prometheus_delta,
    summarize_trials,
)
from evals.bang_loop_repro import _completion_tokens, _token_count


def _benchmark_prompt(target_tokens: int) -> tuple[str, int, bool]:
    """Build one deterministic prompt with the requested token budget.

    A local tokenizer is used when ``Q38_TOKENIZER_PATH`` is configured.  The
    repeated single-word body makes the target reachable without embedding
    private data; on hosts without a tokenizer we still construct exactly the
    character-ratio estimate used by the manifest and mark it non-exact.
    """

    if target_tokens < 1:
        raise ValueError("target_tokens must be positive")
    # Keep a short prefix for tiny control requests so the four-character
    # fallback can represent a one-token prompt as well.
    prefix = "benchmark token=" if target_tokens >= 8 else "b="
    if os.environ.get("Q38_TOKENIZER_PATH"):
        # Most Qwen tokenizers encode the repeated ``x `` unit as one token.
        # Locate the target with logarithmic probes, then search only a small
        # neighborhood.  This keeps the 16K warmup shape practical while
        # remaining bounded for a tokenizer with unusual merges.
        prefix_count, tokenizer_available = _token_count(prefix)
        if tokenizer_available:
            counts: dict[int, int] = {0: prefix_count}

            def count_for(units: int) -> int:
                if units not in counts:
                    counts[units] = _token_count(prefix + ("x " * units))[0]
                return counts[units]

            high = max(1, target_tokens * 2)
            while count_for(high) < target_tokens and high < target_tokens * 16 + 1024:
                high *= 2
            low = 0
            while low <= high:
                middle = (low + high) // 2
                if count_for(middle) < target_tokens:
                    low = middle + 1
                else:
                    high = middle - 1
            first_at_or_above = low
            for units in range(max(0, first_at_or_above - 64), first_at_or_above + 65):
                count = count_for(units)
                if count == target_tokens:
                    return prefix + ("x " * units), count, True
    # The fallback is intentionally sized to the estimate's four characters
    # per token, rather than pretending that a character count is exact.
    desired_chars = max(len(prefix) + 1, target_tokens * 4)
    body_chars = desired_chars - len(prefix)
    prompt = prefix + (("x " * ((body_chars + 1) // 2))[:body_chars])
    return prompt, target_tokens, False


def _format_stream_error(error: Any) -> str:
    """Render an SSE error event without dropping its structured payload."""

    if isinstance(error, dict):
        message = error.get("message")
        code = error.get("code")
        error_type = error.get("type")
        if message is not None:
            suffix = []
            if error_type is not None:
                suffix.append(f"type={error_type}")
            if code is not None:
                suffix.append(f"code={code}")
            return str(message) + (f" ({', '.join(suffix)})" if suffix else "")
    return str(error)


def _validate_stream(stream_errors: list[Any], finish_reasons: list[str], stream_done: bool) -> str | None:
    """Fail closed on an HTTP-200 stream carrying an error or no terminator.

    SGLang/OpenAI-compatible streaming transports can send an error as an SSE
    JSON event after the HTTP headers have already been committed.  Treating
    that event as an ordinary empty chunk makes a failed request look like a
    successful throughput sample, so the benchmark must validate the stream
    itself rather than relying on the HTTP status alone.
    """

    if stream_errors:
        return "SSE error event: " + "; ".join(_format_stream_error(error) for error in stream_errors)
    if not finish_reasons:
        return "stream ended without finish_reason"
    if not stream_done:
        return "stream ended without [DONE]"
    return None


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
        "chat_template_kwargs": {
            "enable_thinking": False,
            "preserve_thinking": False,
        },
        "seed": 20260829,
    }).encode("utf-8")
    request = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=body, method="POST", headers={"Content-Type": "application/json"})
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    started = time.monotonic()
    first = None
    last_generated = None
    output = 0
    completion_tokens = None
    nonfinite_numeric_values = 0
    stream_errors: list[Any] = []
    finish_reasons: list[str] = []
    stream_done = False
    with urllib.request.urlopen(request, timeout=600) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                stream_done = True
                continue
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            if isinstance(chunk, dict) and chunk.get("error") is not None:
                stream_errors.append(chunk["error"])
                continue
            nonfinite_numeric_values += len(nonfinite_paths(chunk))
            observed_completion_tokens = _completion_tokens(chunk)
            if observed_completion_tokens is not None:
                completion_tokens = observed_completion_tokens
            for choice in chunk.get("choices", []):
                finish_reason = choice.get("finish_reason")
                if finish_reason is not None:
                    finish_reasons.append(str(finish_reason))
                delta = choice.get("delta", {})
                content = delta.get("content", "") or ""
                reasoning = delta.get("reasoning_content", "") or ""
                output += len(content)
                if content or reasoning:
                    # Ignore role-only/empty SSE frames.  TTFT is the time to
                    # the first generated text token, not merely to the first
                    # transport event.
                    if first is None:
                        first = time.monotonic()
                    last_generated = time.monotonic()
    elapsed = time.monotonic() - started
    prompt_elapsed = first - started if first else None
    itl = None
    if first and last_generated and isinstance(completion_tokens, int) and completion_tokens > 1:
        itl = max(0.0, (last_generated - first) / (completion_tokens - 1))
    stream_error = _validate_stream(stream_errors, finish_reasons, stream_done)
    return {
        "elapsed_s": elapsed,
        "ttft_s": prompt_elapsed,
        "prompt_elapsed_s": prompt_elapsed,
        "inter_token_latency_s": itl,
        "output_chars": output,
        "completion_tokens": completion_tokens,
        "nonfinite_numeric_values": nonfinite_numeric_values,
        "finish_reason": finish_reasons[-1] if finish_reasons else None,
        "finish_reasons": finish_reasons,
        "stream_done": stream_done,
        "sse_errors": stream_errors,
        "error": stream_error,
    }


NVIDIA_QUERY = (
    "nvidia-smi --query-gpu=index,name,clocks.current.sm,clocks.applications.graphics,"
    "power.draw,utilization.gpu,memory.used --format=csv"
)


def _capture_telemetry(command: list[str], *, node: str) -> tuple[list[dict[str, Any]], str | None]:
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        return [], f"{type(exc).__name__}: {exc}"
    if result.returncode != 0:
        return [], result.stderr.strip() or f"nvidia-smi exited {result.returncode}"
    parsed = parse_nvidia_smi_csv(result.stdout)
    return [{"node": node, **sample.as_dict()} for sample in parsed], None


def _telemetry_sample(worker_ssh: str | None = None) -> tuple[PowerSample | None, list[dict[str, Any]]]:
    telemetry, _ = _capture_telemetry(shlex.split(NVIDIA_QUERY), node="head")
    errors: list[dict[str, Any]] = []
    if not telemetry:
        errors.append({"node": "head", "error": "head nvidia-smi produced no samples"})
    if worker_ssh:
        worker_command = [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            worker_ssh,
            "sh",
            "-lc",
            shlex.quote(NVIDIA_QUERY),
        ]
        worker_rows, worker_error = _capture_telemetry(worker_command, node="worker")
        telemetry.extend(worker_rows)
        if worker_error:
            errors.append({"node": "worker", "error": worker_error})
    if errors:
        telemetry.extend(errors)
    timestamp = time.time()
    values = [row.get("power_w") for row in telemetry if isinstance(row.get("power_w"), (int, float))]
    return (PowerSample(timestamp, sum(values)) if values else None), telemetry


def _metrics_url(base_url: str) -> str:
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    return root + "/metrics"


def _metrics_sample(base_url: str, api_key: str | None) -> tuple[dict[str, float], str | None]:
    """Backward-compatible metrics probe returning parsed finite scalars."""

    values, error, _nonfinite = _metrics_sample_detailed(base_url, api_key)
    return values, error


_PROM_NONFINITE_RE = re.compile(r"^[+-]?(?:nan|inf|infinity)$", re.IGNORECASE)


def _count_nonfinite_prometheus(text: str) -> int:
    """Count non-finite scalar samples before the parser drops them."""

    count = 0
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        fields = stripped.split()
        # Prometheus samples are ``metric{labels} value [timestamp]``.  Label
        # values are contained in the first field, so field 1 is the value.
        if len(fields) >= 2 and _PROM_NONFINITE_RE.fullmatch(fields[1]):
            count += 1
    return count


def _metrics_sample_detailed(base_url: str, api_key: str | None) -> tuple[dict[str, float], str | None, int]:
    """Fetch metrics while retaining a finite-value audit count."""

    request = urllib.request.Request(_metrics_url(base_url), method="GET")
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            text = response.read().decode("utf-8", errors="replace")
            nonfinite = _count_nonfinite_prometheus(text)
            error = f"metrics endpoint exposed {nonfinite} non-finite sample(s)" if nonfinite else None
            return parse_prometheus(text), error, nonfinite
    except (OSError, urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
        return {}, f"{type(exc).__name__}: {exc}", 0


def _hardware_preflight(worker_ssh: str | None) -> dict[str, Any]:
    """Run paired read-only clock/MTU checks before a performance trial."""

    root = Path(__file__).resolve().parents[1]
    if not worker_ssh:
        return {"passed": False, "error": "--worker-ssh is required for a two-node performance trial"}
    reports: dict[str, Any] = {}
    commands = {
        "clock": [sys.executable, str(root / "scripts" / "clock_guard.py"), "--worker-ssh", worker_ssh],
        "mtu": [
            sys.executable,
            str(root / "scripts" / "mtu_guard.py"),
            "--worker-ssh",
            worker_ssh,
            "--head-interface",
            os.environ.get("HEAD_CX7_IF", "enp1s0f0np0"),
            "--worker-interface",
            os.environ.get("WORKER_CX7_IF", "enp1s0f0np0"),
        ],
    }
    for name, command in commands.items():
        try:
            completed = subprocess.run(command, check=False, capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.TimeoutExpired) as exc:
            reports[name] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
            continue
        try:
            report = json.loads(completed.stdout) if completed.stdout else {}
        except json.JSONDecodeError:
            report = {"passed": False, "raw": completed.stdout[-2000:]}
        report["returncode"] = completed.returncode
        if completed.returncode != 0:
            report["passed"] = False
            report["stderr"] = completed.stderr[-1000:]
        reports[name] = report
    reports["passed"] = bool(reports) and all(
        bool(value.get("passed")) for key, value in reports.items() if key in commands
    )
    return reports


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8888/v1")
    parser.add_argument("--model", default=os.environ.get("Q38_SERVED_MODEL_NAME", "Qwen3.8-Flash-Next-NVFP4"))
    parser.add_argument("--concurrency", default="1,2,4,6")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--input-tokens", type=int, default=256)
    parser.add_argument("--output-tokens", type=int, default=128)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--worker-ssh", default=os.environ.get("WORKER_SSH") or os.environ.get("Q38_WORKER_SSH"), help="SSH target for the second Spark GPU telemetry")
    parser.add_argument(
        "--capacity-report",
        type=Path,
        help="paired capacity.json produced by evals/capacity.py (required for a release claim)",
    )
    parser.add_argument(
        "--configured-request-ceiling",
        type=int,
        default=None,
        help="configured max-running-requests value when no paired report is supplied",
    )
    parser.add_argument(
        "--effective-state-capacity",
        type=int,
        default=None,
        help="measured effective Mamba/GDN state slots when no paired report is supplied",
    )
    parser.add_argument("--skip-hardware-preflight", action="store_true", help="diagnostic only: skip paired clock/MTU checks")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    concurrencies = [int(value) for value in args.concurrency.split(",") if value]
    if not concurrencies or any(value < 1 for value in concurrencies):
        parser.error("--concurrency must contain positive integers")
    if args.trials < 1 or args.input_tokens < 1 or args.output_tokens < 1:
        parser.error("trials, input-tokens, and output-tokens must be positive")
    protocol = {
        "clock_mhz": 2000,
        "thinking": False,
        "input_tokens": args.input_tokens,
        "output_tokens": args.output_tokens,
        "seed": 20260829,
        "concurrencies": concurrencies,
        "trials": args.trials,
        "prompt_token_source": "deterministic target prompt; exact with Q38_TOKENIZER_PATH, otherwise four-character estimate",
        "metrics_endpoint": _metrics_url(args.base_url),
        "worker_ssh": args.worker_ssh,
        "power_scope": "head+worker" if args.worker_ssh else "head-only",
        "hardware_preflight_required": not args.skip_hardware_preflight,
        "capacity_evidence_required": True,
    }
    capacity: dict[str, Any] = {
        "status": "unverified",
        "configured_request_ceiling": args.configured_request_ceiling,
        "effective_state_slot_capacity": args.effective_state_capacity,
        "observed": args.effective_state_capacity is not None,
        "source": "cli",
    }
    if args.capacity_report:
        try:
            loaded = json.loads(args.capacity_report.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and isinstance(loaded.get("payload"), dict):
                loaded = loaded["payload"]
            if isinstance(loaded, dict):
                capacity = dict(loaded)
                capacity.setdefault("source", f"artifact:{args.capacity_report}")
        except (OSError, json.JSONDecodeError) as exc:
            capacity = {"source": f"artifact:{args.capacity_report}", "error": str(exc), "observed": False}
    # A direct launch exports the configured ceiling in the environment.  Do
    # not use it as an effective-capacity claim; only an explicit measured
    # value or a paired log report may set ``observed``.
    if capacity.get("configured_request_ceiling") is None:
        raw_configured = os.environ.get("Q38_MAX_RUNNING_REQUESTS")
        if raw_configured:
            try:
                capacity["configured_request_ceiling"] = int(raw_configured)
            except ValueError:
                pass
    capacity.setdefault("observed", capacity.get("effective_state_slot_capacity") is not None)
    protocol["capacity_source"] = capacity.get("source")
    if not args.execute:
        print(json.dumps({"mode": "dry-run", "protocol": protocol, "capacity": capacity}, indent=2, sort_keys=True))
        return 0
    rows: list[Trial] = []
    metric_deltas: list[dict[str, float]] = []
    request_evidence: list[dict[str, Any]] = []
    metric_errors: list[str] = []
    gpu_telemetry: list[dict[str, Any]] = []
    nonfinite_numeric_values = 0
    metrics_nonfinite_total = 0
    api_key = args.api_key or os.environ.get("Q38_API_KEY")
    hardware_preflight = None
    if not args.skip_hardware_preflight:
        hardware_preflight = _hardware_preflight(args.worker_ssh)
        if not hardware_preflight.get("passed"):
            result = {"protocol": protocol, "capacity": capacity, "hardware_preflight": hardware_preflight, "trials": [], "summary": {}}
            if args.output_dir:
                write_artifact(args.output_dir, "throughput-energy.json", result)
            else:
                print(json.dumps(result, indent=2, sort_keys=True, default=str))
            return 2
    prompt, prompt_tokens_one, prompt_exact = _benchmark_prompt(args.input_tokens)
    for concurrency in concurrencies:
        for trial_number in range(args.trials):
            power_before, telemetry_before = _telemetry_sample(args.worker_ssh)
            metrics_before, metrics_error, metrics_nonfinite = _metrics_sample_detailed(args.base_url, api_key)
            nonfinite_numeric_values += metrics_nonfinite
            metrics_nonfinite_total += metrics_nonfinite
            if metrics_error:
                metric_errors.append(metrics_error)
            started = time.monotonic()
            with ThreadPoolExecutor(max_workers=concurrency) as executor:
                futures = [executor.submit(_request, args.base_url, args.model, prompt, args.output_tokens, api_key) for _ in range(concurrency)]
                responses = []
                errors = 0
                for future in as_completed(futures):
                    try:
                        responses.append(future.result())
                    except Exception as exc:  # retain a failed trial as evidence
                        responses.append({
                            "elapsed_s": None,
                            "ttft_s": None,
                            "prompt_elapsed_s": None,
                            "inter_token_latency_s": None,
                            "completion_tokens": None,
                            "nonfinite_numeric_values": 0,
                            "per_stream_tok_s": None,
                            "error": f"{type(exc).__name__}: {exc}",
                        })
                    response = responses[-1]
                    if response.get("error"):
                        errors += 1
                    nonfinite_numeric_values += int(response.get("nonfinite_numeric_values", 0) or 0)
            elapsed = time.monotonic() - started
            power_after, telemetry_after = _telemetry_sample(args.worker_ssh)
            gpu_telemetry.append({
                "concurrency": concurrency,
                "trial": trial_number + 1,
                "before": telemetry_before,
                "after": telemetry_after,
            })
            metrics_after, metrics_error, metrics_nonfinite = _metrics_sample_detailed(args.base_url, api_key)
            nonfinite_numeric_values += metrics_nonfinite
            metrics_nonfinite_total += metrics_nonfinite
            if metrics_error:
                metric_errors.append(metrics_error)
            provider_delta = prometheus_delta(metrics_before, metrics_after)
            metric_deltas.append(provider_delta)
            power = [sample for sample in (power_before, power_after) if sample]
            observed_tokens = [response["completion_tokens"] for response in responses if response["completion_tokens"] is not None]
            output_tokens = sum(observed_tokens) if len(observed_tokens) == len(responses) else sum(observed_tokens)
            if not observed_tokens:
                output_tokens = 0
            ttfts = [response["ttft_s"] for response in responses if response.get("ttft_s") is not None]
            prompt_elapsed_values = [response["prompt_elapsed_s"] for response in responses if response.get("prompt_elapsed_s") is not None]
            itl_values = [response["inter_token_latency_s"] for response in responses if response.get("inter_token_latency_s") is not None]
            stream_rates = [
                response["completion_tokens"] / response["elapsed_s"]
                for response in responses
                if isinstance(response.get("completion_tokens"), int) and response.get("elapsed_s") and response["elapsed_s"] > 0
            ]
            cache_hit = find_metric(provider_delta, "cache", "hit", "token")
            cache_prompt = find_metric(provider_delta, "cache", "prompt", "token")
            cache_ratio = find_metric(metrics_after, "cache", "hit", "rate")
            cache_kv_hit = find_metric(provider_delta, "cache", "kv", "hit", "token")
            cache_kv_prompt = find_metric(provider_delta, "cache", "kv", "prompt", "token")
            cache_kv_ratio = find_metric(metrics_after, "cache", "kv", "hit", "rate")
            cache_gdn_hit = find_metric(provider_delta, "cache", "gdn", "hit", "token")
            cache_gdn_prompt = find_metric(provider_delta, "cache", "gdn", "prompt", "token")
            cache_gdn_ratio = find_metric(metrics_after, "cache", "gdn", "hit", "rate")
            accepted = find_metric(provider_delta, "accept", "token")
            drafted = find_metric(provider_delta, "draft", "token")
            acceptance_ratio = find_metric(metrics_after, "spec", "accept", "rate")
            acceptance = []
            if accepted is not None and drafted is not None and drafted > 0 and 0 <= accepted <= drafted:
                acceptance.append(AcceptanceSample(accepted, drafted, accepted / drafted))
            response_errors = [response.get("error") for response in responses if response.get("error")]
            finish_reasons = [
                reason
                for response in responses
                for reason in response.get("finish_reasons", [])
            ]
            request_evidence.append({
                "concurrency": concurrency,
                "trial": trial_number + 1,
                "response_errors": response_errors,
                "finish_reasons": finish_reasons,
                "stream_done": all(response.get("stream_done", False) for response in responses),
            })
            rows.append(Trial(
                concurrency=concurrency,
                prompt_tokens=prompt_tokens_one * concurrency,
                output_tokens=output_tokens,
                elapsed_s=elapsed,
                ttft_s=min(ttfts, default=None),
                prompt_elapsed_s=max(prompt_elapsed_values, default=None),
                inter_token_latency_s=(sum(itl_values) / len(itl_values)) if itl_values else None,
                per_stream_tok_s=(sum(stream_rates) / len(stream_rates)) if stream_rates else None,
                queue_time_s=find_metric(provider_delta, "queue", "time"),
                cache_hit_tokens=int(cache_hit) if cache_hit is not None else 0,
                cache_prompt_tokens=int(cache_prompt) if cache_prompt is not None else 0,
                cache_hit_ratio_override=cache_ratio if cache_ratio is not None and 0 <= cache_ratio <= 1 else None,
                cache_kv_hit_tokens=int(cache_kv_hit) if cache_kv_hit is not None else 0,
                cache_kv_prompt_tokens=int(cache_kv_prompt) if cache_kv_prompt is not None else 0,
                cache_kv_hit_ratio_override=cache_kv_ratio if cache_kv_ratio is not None and 0 <= cache_kv_ratio <= 1 else None,
                cache_gdn_hit_tokens=int(cache_gdn_hit) if cache_gdn_hit is not None else 0,
                cache_gdn_prompt_tokens=int(cache_gdn_prompt) if cache_gdn_prompt is not None else 0,
                cache_gdn_hit_ratio_override=cache_gdn_ratio if cache_gdn_ratio is not None and 0 <= cache_gdn_ratio <= 1 else None,
                acceptance=acceptance,
                acceptance_rate_override=acceptance_ratio if acceptance_ratio is not None and 0 <= acceptance_ratio <= 1 else None,
                power=power,
                errors=errors,
                token_count_exact=prompt_exact and len(observed_tokens) == len(responses) and errors == 0,
            ))
            print(
                f"c={concurrency} trial={trial_number + 1}/{args.trials} "
                f"aggregate={rows[-1].aggregate_tok_s:.2f} tok/s "
                f"stream={rows[-1].stream_tok_s:.2f} tok/s "
                f"prompt={rows[-1].prompt_tok_s:.2f} tok/s "
                f"tokens/J={rows[-1].tokens_per_joule} errors={errors}"
            )
    result = {
        "protocol": protocol,
        "capacity": capacity,
        "prompt": {
            "token_count": prompt_tokens_one,
            "token_count_exact": prompt_exact,
            "length_chars": len(prompt),
        },
        "hardware_preflight": hardware_preflight,
        "trials": [
            asdict(trial)
            | {
                "aggregate_tok_s": trial.aggregate_tok_s,
                "stream_tok_s": trial.stream_tok_s,
                "prompt_tok_s": trial.prompt_tok_s,
                "cache_hit_ratio": trial.cache_hit_ratio,
                "cache_kv_hit_ratio": trial.cache_kv_hit_ratio,
                "cache_gdn_hit_ratio": trial.cache_gdn_hit_ratio,
                "acceptance_rate": trial.acceptance_rate,
                "tokens_per_joule": trial.tokens_per_joule,
                "provider_metrics_delta": metric_deltas[index] if index < len(metric_deltas) else {},
                **(request_evidence[index] if index < len(request_evidence) else {}),
            }
            for index, trial in enumerate(rows)
        ],
        "summary": summarize_trials(rows),
        "provider_metrics": {
            "deltas": metric_deltas,
            "errors": metric_errors,
            "observed": bool(metric_deltas and any(metric_deltas)),
            "nonfinite_numeric_values": metrics_nonfinite_total,
        },
        "nonfinite_numeric_values": nonfinite_numeric_values,
        "gpu_telemetry": gpu_telemetry,
    }
    result["status"] = (
        "pass"
        if rows
        and prompt_exact
        and not metric_errors
        and nonfinite_numeric_values == 0
        and all(trial.errors == 0 and trial.token_count_exact for trial in rows)
        and capacity.get("observed") is True
        and isinstance(capacity.get("effective_state_slot_capacity"), int)
        and capacity["effective_state_slot_capacity"] >= max(concurrencies)
        else "fail"
    )
    if args.output_dir:
        write_artifact(args.output_dir, "throughput-energy.json", result)
    else:
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
