"""Performance/energy aggregation independent of a particular metrics stack."""

from __future__ import annotations

import re
import math
from dataclasses import dataclass, field
from statistics import median
from typing import Iterable, Mapping, Sequence


@dataclass(frozen=True)
class AcceptanceSample:
    accepted_tokens: float
    drafted_tokens: float
    acceptance_rate: float
    batch_size: int | None = None
    step: int | None = None

    def __post_init__(self) -> None:
        values = (self.accepted_tokens, self.drafted_tokens, self.acceptance_rate)
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
            raise ValueError("acceptance samples must be numeric")
        if any(not math.isfinite(float(value)) for value in values):
            raise ValueError("acceptance samples must be finite")
        if self.accepted_tokens < 0 or self.drafted_tokens < 0 or self.accepted_tokens > self.drafted_tokens:
            raise ValueError("accepted tokens must be within drafted tokens")
        if not 0.0 <= self.acceptance_rate <= 1.0:
            raise ValueError("acceptance rate must be in [0, 1]")
        for name, value in (("batch_size", self.batch_size), ("step", self.step)):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
                raise ValueError(f"{name} must be a non-negative integer when present")


@dataclass(frozen=True)
class PowerSample:
    timestamp_s: float
    watts: float

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.timestamp_s)) or not math.isfinite(float(self.watts)):
            raise ValueError("power samples must be finite")
        if self.watts < 0:
            raise ValueError("power must be non-negative")


@dataclass
class Trial:
    concurrency: int
    prompt_tokens: int
    output_tokens: int
    elapsed_s: float
    ttft_s: float | None = None
    prompt_elapsed_s: float | None = None
    inter_token_latency_s: float | None = None
    queue_time_s: float | None = None
    per_stream_tok_s: float | None = None
    cache_hit_tokens: int = 0
    cache_prompt_tokens: int = 0
    cache_hit_ratio_override: float | None = None
    cache_kv_hit_tokens: int = 0
    cache_kv_prompt_tokens: int = 0
    cache_kv_hit_ratio_override: float | None = None
    cache_gdn_hit_tokens: int = 0
    cache_gdn_prompt_tokens: int = 0
    cache_gdn_hit_ratio_override: float | None = None
    acceptance: list[AcceptanceSample] = field(default_factory=list)
    acceptance_rate_override: float | None = None
    power: list[PowerSample] = field(default_factory=list)
    errors: int = 0
    token_count_exact: bool = False

    def __post_init__(self) -> None:
        for name, value in (
            ("concurrency", self.concurrency),
            ("prompt_tokens", self.prompt_tokens),
            ("output_tokens", self.output_tokens),
            ("elapsed_s", self.elapsed_s),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite and numeric")
        if self.concurrency < 1 or self.prompt_tokens < 0 or self.output_tokens < 0 or self.elapsed_s < 0:
            raise ValueError("trial dimensions and elapsed time must be non-negative")
        for name, value in (
            ("cache_hit_ratio_override", self.cache_hit_ratio_override),
            ("acceptance_rate_override", self.acceptance_rate_override),
            ("cache_kv_hit_ratio_override", self.cache_kv_hit_ratio_override),
            ("cache_gdn_hit_ratio_override", self.cache_gdn_hit_ratio_override),
        ):
            if value is not None and (not math.isfinite(float(value)) or not 0 <= value <= 1):
                raise ValueError(f"{name} must be in [0, 1]")
        for name, value in (
            ("ttft_s", self.ttft_s),
            ("prompt_elapsed_s", self.prompt_elapsed_s),
            ("inter_token_latency_s", self.inter_token_latency_s),
            ("queue_time_s", self.queue_time_s),
            ("per_stream_tok_s", self.per_stream_tok_s),
        ):
            if value is not None and (not math.isfinite(float(value)) or value < 0):
                raise ValueError(f"{name} must be finite and non-negative")
        if isinstance(self.errors, bool) or not isinstance(self.errors, int) or self.errors < 0:
            raise ValueError("errors must be a non-negative integer")
        for name, hit, prompt in (
            ("cache", self.cache_hit_tokens, self.cache_prompt_tokens),
            ("cache_kv", self.cache_kv_hit_tokens, self.cache_kv_prompt_tokens),
            ("cache_gdn", self.cache_gdn_hit_tokens, self.cache_gdn_prompt_tokens),
        ):
            if any(isinstance(value, bool) or not isinstance(value, int) for value in (hit, prompt)):
                raise ValueError(f"{name} hit tokens must be integers")
            if hit < 0 or prompt < 0 or hit > prompt:
                raise ValueError(f"{name} hit tokens must be within prompt tokens")

    @property
    def aggregate_tok_s(self) -> float:
        return self.output_tokens / self.elapsed_s if self.elapsed_s > 0 else 0.0

    @property
    def stream_tok_s(self) -> float:
        if self.per_stream_tok_s is not None:
            return self.per_stream_tok_s
        return self.aggregate_tok_s / max(1, self.concurrency)

    @property
    def prompt_tok_s(self) -> float:
        """Prompt throughput measured until the first generated token.

        A trial may not expose a separate prefill timestamp.  In that case the
        request wall time is deliberately used as a conservative fallback;
        the result is still labelled by the caller as an estimate.
        """

        elapsed = self.prompt_elapsed_s if self.prompt_elapsed_s is not None else self.elapsed_s
        return self.prompt_tokens / elapsed if elapsed > 0 else 0.0

    @property
    def cache_hit_ratio(self) -> float | None:
        """Return a ratio only when the provider supplied a cache denominator."""

        if self.cache_hit_ratio_override is not None:
            return self.cache_hit_ratio_override
        return self.cache_hit_tokens / self.cache_prompt_tokens if self.cache_prompt_tokens else None

    @staticmethod
    def _ratio(hit: int, prompt: int, override: float | None) -> float | None:
        if override is not None:
            return override
        return hit / prompt if prompt else None

    @property
    def cache_kv_hit_ratio(self) -> float | None:
        return self._ratio(self.cache_kv_hit_tokens, self.cache_kv_prompt_tokens, self.cache_kv_hit_ratio_override)

    @property
    def cache_gdn_hit_ratio(self) -> float | None:
        return self._ratio(self.cache_gdn_hit_tokens, self.cache_gdn_prompt_tokens, self.cache_gdn_hit_ratio_override)

    @property
    def tokens_per_joule(self) -> float | None:
        joules = integrate_power(self.power)
        return self.output_tokens / joules if joules > 0 else None

    @property
    def acceptance_rate(self) -> float | None:
        if self.acceptance_rate_override is not None:
            return self.acceptance_rate_override
        drafted = sum(sample.drafted_tokens for sample in self.acceptance)
        accepted = sum(sample.accepted_tokens for sample in self.acceptance)
        return accepted / drafted if drafted > 0 else None


def integrate_power(samples: Iterable[PowerSample]) -> float:
    """Trapezoid-integrate GPU-rail watts over monotonic timestamp samples."""

    ordered = []
    for sample in samples:
        timestamp = float(sample.timestamp_s)
        watts = float(sample.watts)
        if not math.isfinite(timestamp) or not math.isfinite(watts) or watts < 0:
            raise ValueError("power samples must be finite and non-negative")
        ordered.append(sample)
    ordered.sort(key=lambda sample: sample.timestamp_s)
    if len(ordered) < 2:
        return 0.0
    return sum(
        max(0.0, right.timestamp_s - left.timestamp_s) * (left.watts + right.watts) / 2.0
        for left, right in zip(ordered, ordered[1:])
    )


def percentile(values: Sequence[float], fraction: float) -> float | None:
    """Return a linearly interpolated percentile, or ``None`` if empty."""

    if not values:
        return None
    if not 0 <= fraction <= 1:
        raise ValueError("fraction must be in [0, 1]")
    ordered = []
    for value in values:
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError("percentile values must be finite")
        ordered.append(numeric)
    ordered.sort()
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * weight


_PROM_RE = re.compile(r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+(?P<value>[-+0-9.eE]+)$")


def parse_prometheus(text: str) -> dict[str, float]:
    """Parse scalar Prometheus samples, ignoring comments and histograms."""

    values: dict[str, float] = {}
    for line in text.splitlines():
        match = _PROM_RE.match(line.strip())
        if not match:
            continue
        try:
            value = float(match.group("value"))
        except ValueError:
            continue
        if math.isfinite(value):
            values[match.group("name")] = value
    return values


def prometheus_delta(before: Mapping[str, float], after: Mapping[str, float]) -> dict[str, float]:
    """Return non-negative counter deltas while retaining gauges that changed.

    A restart/reset is represented as the post-value rather than a negative
    sample, so an artifact never reports negative tokens or cache hits.
    """

    delta: dict[str, float] = {}
    for name in sorted(set(before) | set(after)):
        try:
            old = float(before.get(name, 0.0))
            new = float(after.get(name, 0.0))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(old) or not math.isfinite(new):
            continue
        delta[name] = new - old if new >= old else new
    return delta


def find_metric(values: Mapping[str, float], *fragments: str) -> float | None:
    """Find the first scalar whose name contains all requested fragments."""

    needles = tuple(fragment.lower() for fragment in fragments)
    for name, value in sorted(values.items()):
        lowered = name.lower()
        if all(needle in lowered for needle in needles):
            return float(value)
    return None


_ACCEPT_RE = re.compile(
    r"(?:accept(?:ed)?(?:_length)?|accepted)[^0-9]*(?P<accepted>[0-9]+(?:\.[0-9]+)?).*?"
    r"(?:draft(?:ed)?|draft)[^0-9]*(?P<drafted>[0-9]+(?:\.[0-9]+)?)",
    re.I,
)


def parse_acceptance_line(line: str) -> AcceptanceSample | None:
    """Parse common SGLang acceptance log forms such as ``accept2.05/35%``."""

    compact = re.search(r"accept\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*([0-9]+(?:\.[0-9]+)?)%", line, re.I)
    if compact:
        accepted = float(compact.group(1))
        rate = float(compact.group(2)) / 100.0
        drafted = accepted / rate if rate > 0 else accepted
        return AcceptanceSample(accepted, drafted, rate)
    match = _ACCEPT_RE.search(line)
    if not match:
        return None
    accepted = float(match.group("accepted"))
    drafted = float(match.group("drafted"))
    return AcceptanceSample(accepted, drafted, accepted / drafted if drafted else 0.0)


def summarize_trials(trials: Iterable[Trial]) -> dict[int, dict[str, float | None | int]]:
    """Group raw trials and publish both means and release-gate medians.

    Raw rows remain authoritative.  Medians are included here because the
    release gate compares median C1/C4/C6 output and energy; p95 is included
    for latency review without pretending it is a correctness gate.
    """

    grouped: dict[int, list[Trial]] = {}
    for trial in trials:
        grouped.setdefault(trial.concurrency, []).append(trial)
    summary: dict[int, dict[str, float | None | int]] = {}
    for concurrency, rows in grouped.items():
        mean = lambda values: sum(values) / len(values) if values else None
        med = lambda values: float(median(values)) if values else None
        p95 = lambda values: percentile(values, 0.95)
        energy_values = [row.tokens_per_joule for row in rows if row.tokens_per_joule is not None]
        acceptance_values = [row.acceptance_rate for row in rows if row.acceptance_rate is not None]
        aggregate_values = [row.aggregate_tok_s for row in rows]
        stream_values = [row.stream_tok_s for row in rows]
        prompt_values = [row.prompt_tok_s for row in rows]
        ttft_values = [row.ttft_s for row in rows if row.ttft_s is not None]
        itl_values = [row.inter_token_latency_s for row in rows if row.inter_token_latency_s is not None]
        queue_values = [row.queue_time_s for row in rows if row.queue_time_s is not None]
        summary[concurrency] = {
            "trials": len(rows),
            "errors_total": sum(row.errors for row in rows),
            "aggregate_tok_s_mean": mean(aggregate_values),
            "aggregate_tok_s_median": med(aggregate_values),
            "aggregate_tok_s_p95": p95(aggregate_values),
            "stream_tok_s_mean": mean(stream_values),
            "stream_tok_s_median": med(stream_values),
            "stream_tok_s_p95": p95(stream_values),
            "prompt_tok_s_mean": mean(prompt_values),
            "prompt_tok_s_median": med(prompt_values),
            "ttft_s_mean": mean(ttft_values),
            "ttft_s_median": med(ttft_values),
            "ttft_s_p95": p95(ttft_values),
            "inter_token_latency_s_mean": mean(itl_values),
            "inter_token_latency_s_median": med(itl_values),
            "inter_token_latency_s_p95": p95(itl_values),
            "queue_time_s_mean": mean(queue_values),
            "queue_time_s_median": med(queue_values),
            "queue_time_s_p95": p95(queue_values),
            "cache_hit_ratio_mean": mean([row.cache_hit_ratio for row in rows if row.cache_hit_ratio is not None]),
            "cache_hit_ratio_median": med([row.cache_hit_ratio for row in rows if row.cache_hit_ratio is not None]),
            "cache_kv_hit_ratio_mean": mean([row.cache_kv_hit_ratio for row in rows if row.cache_kv_hit_ratio is not None]),
            "cache_kv_hit_ratio_median": med([row.cache_kv_hit_ratio for row in rows if row.cache_kv_hit_ratio is not None]),
            "cache_gdn_hit_ratio_mean": mean([row.cache_gdn_hit_ratio for row in rows if row.cache_gdn_hit_ratio is not None]),
            "cache_gdn_hit_ratio_median": med([row.cache_gdn_hit_ratio for row in rows if row.cache_gdn_hit_ratio is not None]),
            "acceptance_rate_mean": mean(acceptance_values),
            "acceptance_rate_median": med(acceptance_values),
            "tokens_per_joule_mean": mean(energy_values),
            "tokens_per_joule_median": med(energy_values),
            "tokens_per_joule_p95": p95(energy_values),
        }
    return summary
