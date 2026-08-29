"""Fail-closed correctness and performance release-gate evaluation."""

from __future__ import annotations

from typing import Any, Mapping


DEEPSEEK_REFERENCE: dict[int, dict[str, float]] = {
    1: {"stream_tok_s": 72.9, "tokens_per_joule": 1.481},
    4: {"aggregate_tok_s": 142.4, "tokens_per_joule": 2.814},
    6: {"aggregate_tok_s": 177.3, "tokens_per_joule": 3.421},
}
EXPECTED_LIFECYCLE_VARIANTS = {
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
}


def _integer(value: Any, default: int = 0) -> int:
    """Coerce a report field without allowing malformed evidence to raise."""

    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return default
    return default


def _number(value: Any, default: float = 0.0) -> float:
    """Coerce a finite report number, returning a failing default otherwise."""

    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if number == number and abs(number) != float("inf") else default


def _check(name: str, passed: bool, observed: Any, required: Any) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "observed": observed, "required": required}


def evaluate_correctness(
    *,
    bang: Mapping[str, Any] | None,
    lifecycle: Mapping[str, Any] | None,
    soak: Mapping[str, Any] | None,
    required_cycles: int = 100,
    required_soak_seconds: int = 8 * 60 * 60,
) -> dict[str, Any]:
    """Evaluate M6 evidence; absent or unobservable evidence fails closed."""

    checks: list[dict[str, Any]] = []
    bang = bang or {}
    bang_detections = bang.get("detections", bang.get("raw_token_zero_detections", None))
    bang_cycles = bang.get("completed_cycles", bang.get("cycles", 0))
    if not bang_cycles and isinstance(bang.get("manifest"), Mapping):
        bang_cycles = bang["manifest"].get("completed_cycles", 0)
    bang_manifest = bang.get("manifest") if isinstance(bang.get("manifest"), Mapping) else bang
    checks.extend(
        [
            _check("bang-status", bang.get("status") == "pass", bang.get("status"), "pass"),
            _check("bang-raw-token-observable", bang.get("raw_token_ids_observable") is True, bang.get("raw_token_ids_observable"), True),
            _check("bang-token-zero", bang_detections == 0, bang_detections, 0),
            _check(
                "bang-token-count-exact",
                isinstance(bang_manifest, Mapping) and bang_manifest.get("token_count_exact") is True,
                bang_manifest.get("token_count_exact") if isinstance(bang_manifest, Mapping) else None,
                True,
            ),
            _check("bang-cycles", _integer(bang_cycles) >= required_cycles, bang_cycles, f">={required_cycles}"),
        ]
    )
    lifecycle = lifecycle or {}
    lifecycle_results = lifecycle.get("results", [])
    if not isinstance(lifecycle_results, (list, tuple)):
        lifecycle_results = []
    statuses = [item.get("status") for item in lifecycle_results if isinstance(item, Mapping)]
    checks.append(_check("lifecycle-results-present", bool(statuses), len(statuses), ">0"))
    names = {item.get("name") for item in lifecycle_results if isinstance(item, Mapping)}
    checks.append(
        _check(
            "lifecycle-variants-complete",
            names == EXPECTED_LIFECYCLE_VARIANTS and len(lifecycle_results) == len(EXPECTED_LIFECYCLE_VARIANTS),
            sorted(names),
            sorted(EXPECTED_LIFECYCLE_VARIANTS),
        )
    )
    checks.append(_check("lifecycle-statuses", bool(statuses) and all(status == "pass" for status in statuses), statuses, "pass only"))
    checks.append(_check("lifecycle-no-token-zero", bool(statuses) and "token-zero" not in statuses, statuses, "no token-zero"))
    soak = soak or {}
    soak_duration = soak.get("elapsed_seconds", 0)
    soak_manifest = soak.get("manifest") if isinstance(soak.get("manifest"), Mapping) else {}
    soak_traffic = soak_manifest.get("traffic", []) if isinstance(soak_manifest, Mapping) else []
    native_context = _integer(soak_manifest.get("native_context_length"), default=0)
    native_targets = [
        _integer(item.get("context_target"), default=0)
        for item in soak_traffic
        if isinstance(item, Mapping)
    ]
    checks.extend(
        [
            _check("soak-status", soak.get("status") == "pass", soak.get("status"), "pass"),
            _check("soak-duration", _number(soak_duration) >= required_soak_seconds, soak_duration, f">={required_soak_seconds}"),
            _check(
                "soak-native-context",
                native_context == 262_144 and any(target >= 260_000 for target in native_targets),
                {"native_context_length": native_context, "context_targets": native_targets},
                "262144 with a >=260000 traffic target",
            ),
            _check(
                "soak-token-count-exact",
                soak.get("token_count_exact") is True or soak_manifest.get("token_count_exact") is True,
                soak.get("token_count_exact", soak_manifest.get("token_count_exact")),
                True,
            ),
            _check("soak-raw-token-observable", _integer(soak.get("raw_token_observable_responses", 0)) > 0, soak.get("raw_token_observable_responses"), ">0"),
            _check("soak-token-zero", _integer(soak.get("raw_token_zero_detections", 1), default=1) == 0, soak.get("raw_token_zero_detections"), 0),
            _check("soak-errors", _integer(soak.get("errors", 1), default=1) == 0, soak.get("errors"), 0),
        ]
    )
    return {"passed": bool(checks) and all(item["passed"] for item in checks), "checks": checks}


def evaluate_performance(
    report: Mapping[str, Any] | None,
    *,
    references: Mapping[int, Mapping[str, float]] = DEEPSEEK_REFERENCE,
    hermes_c1_min_stream_tok_s: float = 40.0,
) -> dict[str, Any]:
    """Evaluate median output/energy values only after correctness evidence."""

    report = report or {}
    summary = report.get("summary", {}) if isinstance(report.get("summary"), Mapping) else {}
    checks: list[dict[str, Any]] = []
    protocol = report.get("protocol", {}) if isinstance(report.get("protocol"), Mapping) else {}
    hardware = report.get("hardware_preflight") if isinstance(report.get("hardware_preflight"), Mapping) else None
    checks.extend(
        [
            _check("protocol-clock", protocol.get("clock_mhz") == 2000, protocol.get("clock_mhz"), 2000),
            _check("protocol-input", protocol.get("input_tokens") == 256, protocol.get("input_tokens"), 256),
            _check("protocol-output", protocol.get("output_tokens") == 128, protocol.get("output_tokens"), 128),
            _check("protocol-power-scope", protocol.get("power_scope") == "head+worker", protocol.get("power_scope"), "head+worker"),
            _check("hardware-preflight", hardware is not None and hardware.get("passed") is True, hardware, "paired clock/MTU pass"),
        ]
    )
    trials = report.get("trials", [])
    if not isinstance(trials, (list, tuple)):
        trials = []
    exact = bool(trials) and all(isinstance(item, Mapping) and item.get("token_count_exact") is True for item in trials)
    checks.append(_check("token-counts-exact", exact, exact, True))
    observed_concurrencies = {
        int(item.get("concurrency"))
        for item in trials
        if isinstance(item, Mapping) and isinstance(item.get("concurrency"), int)
    }
    required_concurrencies = {1, 2, 4, 6}
    checks.append(
        _check(
            "required-concurrencies",
            required_concurrencies.issubset(observed_concurrencies),
            sorted(observed_concurrencies),
            sorted(required_concurrencies),
        )
    )
    provider = report.get("provider_metrics") if isinstance(report.get("provider_metrics"), Mapping) else {}
    checks.append(_check("provider-metrics-observed", provider.get("observed") is True, provider.get("observed"), True))
    for concurrency, reference in references.items():
        row = summary.get(concurrency, summary.get(str(concurrency), {}))
        row = row if isinstance(row, Mapping) else {}
        reference_speed_key = "stream_tok_s" if concurrency == 1 else "aggregate_tok_s"
        speed_key = reference_speed_key + "_median"
        speed = row.get(speed_key)
        energy = row.get("tokens_per_joule_median")
        checks.append(_check(f"c{concurrency}-{speed_key}", isinstance(speed, (int, float)) and float(speed) > reference[reference_speed_key], speed, f">{reference[reference_speed_key]}"))
        checks.append(_check(f"c{concurrency}-tokens-per-joule", isinstance(energy, (int, float)) and float(energy) > reference["tokens_per_joule"], energy, f">{reference['tokens_per_joule']}"))
        if concurrency == 1:
            checks.append(_check("hermes-c1-min", isinstance(speed, (int, float)) and float(speed) >= hermes_c1_min_stream_tok_s, speed, f">={hermes_c1_min_stream_tok_s}"))
        checks.append(_check(f"c{concurrency}-errors", _integer(row.get("errors_total", 1), default=1) == 0, row.get("errors_total"), 0))
    return {
        "passed": bool(checks) and all(item["passed"] for item in checks),
        "references": {str(key): dict(value) for key, value in references.items()},
        "checks": checks,
    }
