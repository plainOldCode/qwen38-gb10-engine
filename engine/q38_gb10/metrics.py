"""Performance/energy aggregation independent of a particular metrics stack."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping


@dataclass(frozen=True)
class AcceptanceSample:
    accepted_tokens: float
    drafted_tokens: float
    acceptance_rate: float
    batch_size: int | None = None
    step: int | None = None


@dataclass(frozen=True)
class PowerSample:
    timestamp_s: float
    watts: float


@dataclass
class Trial:
    concurrency: int
    prompt_tokens: int
    output_tokens: int
    elapsed_s: float
    ttft_s: float | None = None
    per_stream_tok_s: float | None = None
    cache_hit_tokens: int = 0
    cache_prompt_tokens: int = 0
    acceptance: list[AcceptanceSample] = field(default_factory=list)
    power: list[PowerSample] = field(default_factory=list)

    @property
    def aggregate_tok_s(self) -> float:
        return self.output_tokens / self.elapsed_s if self.elapsed_s > 0 else 0.0

    @property
    def stream_tok_s(self) -> float:
        if self.per_stream_tok_s is not None:
            return self.per_stream_tok_s
        return self.aggregate_tok_s / max(1, self.concurrency)

    @property
    def cache_hit_ratio(self) -> float:
        return self.cache_hit_tokens / self.cache_prompt_tokens if self.cache_prompt_tokens else 0.0

    @property
    def tokens_per_joule(self) -> float | None:
        joules = integrate_power(self.power)
        return self.output_tokens / joules if joules > 0 else None

    @property
    def acceptance_rate(self) -> float | None:
        drafted = sum(sample.drafted_tokens for sample in self.acceptance)
        accepted = sum(sample.accepted_tokens for sample in self.acceptance)
        return accepted / drafted if drafted > 0 else None


def integrate_power(samples: Iterable[PowerSample]) -> float:
    """Trapezoid-integrate GPU-rail watts over monotonic timestamp samples."""

    ordered = sorted(samples, key=lambda sample: sample.timestamp_s)
    if len(ordered) < 2:
        return 0.0
    return sum(
        max(0.0, right.timestamp_s - left.timestamp_s) * (left.watts + right.watts) / 2.0
        for left, right in zip(ordered, ordered[1:])
    )


_PROM_RE = re.compile(r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+(?P<value>[-+0-9.eE]+)$")


def parse_prometheus(text: str) -> dict[str, float]:
    """Parse scalar Prometheus samples, ignoring comments and histograms."""

    values: dict[str, float] = {}
    for line in text.splitlines():
        match = _PROM_RE.match(line.strip())
        if not match:
            continue
        try:
            values[match.group("name")] = float(match.group("value"))
        except ValueError:
            continue
    return values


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
    """Return median-independent raw means grouped by concurrency.

    Raw trial rows must be retained in artifacts; this summary is intentionally
    simple so a reviewer can recompute medians/percentiles from the rows.
    """

    grouped: dict[int, list[Trial]] = {}
    for trial in trials:
        grouped.setdefault(trial.concurrency, []).append(trial)
    summary: dict[int, dict[str, float | None | int]] = {}
    for concurrency, rows in grouped.items():
        mean = lambda values: sum(values) / len(values) if values else None
        energy_values = [row.tokens_per_joule for row in rows if row.tokens_per_joule is not None]
        acceptance_values = [row.acceptance_rate for row in rows if row.acceptance_rate is not None]
        summary[concurrency] = {
            "trials": len(rows),
            "aggregate_tok_s_mean": mean([row.aggregate_tok_s for row in rows]),
            "stream_tok_s_mean": mean([row.stream_tok_s for row in rows]),
            "ttft_s_mean": mean([row.ttft_s for row in rows if row.ttft_s is not None]),
            "cache_hit_ratio_mean": mean([row.cache_hit_ratio for row in rows]),
            "acceptance_rate_mean": mean(acceptance_values),
            "tokens_per_joule_mean": mean(energy_values),
        }
    return summary
