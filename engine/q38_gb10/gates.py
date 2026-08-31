"""Fail-closed correctness and performance release-gate evaluation."""

from __future__ import annotations

import math
from typing import Any, Mapping

from .capacity import capacity_from_mapping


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
# Control/transport cases intentionally use a streaming request or an
# interrupted request and therefore cannot expose provider raw IDs.  The
# deterministic completion/compaction cases must expose them or the canary
# gate is unobservable and cannot close correctness.
LIFECYCLE_RAW_TOKEN_REQUIRED = EXPECTED_LIFECYCLE_VARIANTS - {
    "disconnect",
    "abort",
    "retract",
    "cache-eviction",
}


def _integer(value: Any, default: int = 0) -> int:
    """Coerce a report field without allowing malformed evidence to raise."""

    if isinstance(value, bool):
        return default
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

    if isinstance(value, bool):
        return default
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if number == number and abs(number) != float("inf") else default


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _passed_checks(report: Mapping[str, Any], field: str = "checks") -> bool:
    """Return true only for a non-empty report whose checks all passed."""

    checks = report.get(field)
    if not isinstance(checks, (list, tuple)) or not checks:
        return False
    return all(isinstance(item, Mapping) and item.get("passed") is True for item in checks)


def _check(name: str, passed: bool, observed: Any, required: Any) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "observed": observed, "required": required}


def evaluate_correctness(
    *,
    bang: Mapping[str, Any] | None,
    lifecycle: Mapping[str, Any] | None,
    soak: Mapping[str, Any] | None,
    stream: Mapping[str, Any] | None = None,
    tool: Mapping[str, Any] | None = None,
    warmup: Mapping[str, Any] | None = None,
    provenance: Mapping[str, Any] | None = None,
    restart: Mapping[str, Any] | None = None,
    graph_equivalence: Mapping[str, Any] | None = None,
    issue: Mapping[str, Any] | None = None,
    qsa: Mapping[str, Any] | None = None,
    jit: Mapping[str, Any] | None = None,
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
                bang.get("token_count_exact") is True
                and isinstance(bang_manifest, Mapping)
                and bang_manifest.get("token_count_exact") is True,
                {
                    "summary": bang.get("token_count_exact"),
                    "manifest": bang_manifest.get("token_count_exact") if isinstance(bang_manifest, Mapping) else None,
                },
                True,
            ),
            _check("bang-nonfinite", _integer(bang.get("nonfinite_numeric_values", 1), default=1) == 0, bang.get("nonfinite_numeric_values"), 0),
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
            names == EXPECTED_LIFECYCLE_VARIANTS and len(lifecycle_results) >= len(EXPECTED_LIFECYCLE_VARIANTS),
            sorted(names),
            sorted(EXPECTED_LIFECYCLE_VARIANTS),
        )
    )
    checks.append(_check("lifecycle-statuses", bool(statuses) and all(status == "pass" for status in statuses), statuses, "pass only"))
    checks.append(_check("lifecycle-no-token-zero", bool(statuses) and "token-zero" not in statuses, statuses, "no token-zero"))
    lifecycle_raw_observable = [
        item.get("raw_token_ids_observable") is True
        for item in lifecycle_results
        if isinstance(item, Mapping) and item.get("name") in LIFECYCLE_RAW_TOKEN_REQUIRED
    ]
    checks.append(
        _check(
            "lifecycle-raw-token-observable",
            len(lifecycle_raw_observable) >= len(LIFECYCLE_RAW_TOKEN_REQUIRED) and all(lifecycle_raw_observable),
            lifecycle_raw_observable,
            f"raw IDs for {len(LIFECYCLE_RAW_TOKEN_REQUIRED)} deterministic variants",
        )
    )
    lifecycle_raw_zero = [
        item.get("raw_token_zero")
        for item in lifecycle_results
        if isinstance(item, Mapping) and "raw_token_zero" in item
    ]
    checks.append(
        _check(
            "lifecycle-raw-token-zero-flags",
            all(value is False for value in lifecycle_raw_zero),
            lifecycle_raw_zero,
            "false when present",
        )
    )
    lifecycle_nonfinite = [
        item.get("nonfinite_numeric_values", 1)
        for item in lifecycle_results
        if isinstance(item, Mapping)
    ]
    checks.append(_check("lifecycle-nonfinite", bool(lifecycle_nonfinite) and all(_integer(value, default=1) == 0 for value in lifecycle_nonfinite), lifecycle_nonfinite, "0 for every variant"))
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
                soak.get("token_count_exact") is True and soak_manifest.get("token_count_exact") is True,
                {
                    "summary": soak.get("token_count_exact"),
                    "manifest": soak_manifest.get("token_count_exact"),
                },
                True,
            ),
            _check("soak-raw-token-observable", _integer(soak.get("raw_token_observable_responses", 0)) > 0, soak.get("raw_token_observable_responses"), ">0"),
            _check("soak-token-zero", _integer(soak.get("raw_token_zero_detections", 1), default=1) == 0, soak.get("raw_token_zero_detections"), 0),
            _check("soak-nonfinite", _integer(soak.get("nonfinite_numeric_values", 1), default=1) == 0, soak.get("nonfinite_numeric_values"), 0),
            _check("soak-errors", _integer(soak.get("errors", 1), default=1) == 0, soak.get("errors"), 0),
        ]
    )
    stream = stream or {}
    checks.extend(
        [
            _check("stream-contract", stream.get("status") == "pass", stream.get("status"), "pass"),
            _check("stream-nonfinite", _integer(stream.get("nonfinite_numeric_values", 1), default=1) == 0, stream.get("nonfinite_numeric_values"), 0),
        ]
    )
    tool = tool or {}
    checks.extend(
        [
            _check("tool-contract", tool.get("status") == "pass", tool.get("status"), "pass"),
            _check("tool-call-exact", tool.get("exact_expected_call") is True, tool.get("exact_expected_call"), True),
            _check("tool-token-count-exact", tool.get("token_count_exact") is True, tool.get("token_count_exact"), True),
            _check("tool-token-zero", tool.get("raw_token_zero") is False, tool.get("raw_token_zero"), False),
            _check("tool-nonfinite", _integer(tool.get("nonfinite_numeric_values", 1), default=1) == 0, tool.get("nonfinite_numeric_values"), 0),
        ]
    )
    # These three reports are independent correctness gates in PLAN.md.  Do
    # not let a passing BANG/stream/tool run hide a missing numerical fixture,
    # JIT postcondition, or public issue-shaped regression artifact.
    issue = issue or {}
    issue_cases = issue.get("cases", [])
    if not isinstance(issue_cases, (list, tuple)):
        issue_cases = []
    issue_case_maps = [item for item in issue_cases if isinstance(item, Mapping)]
    issue_exact = bool(issue_case_maps) and all(item.get("token_count_exact") is True for item in issue_case_maps)
    issue_observable = bool(issue_case_maps) and all(item.get("raw_token_ids_observable") is True for item in issue_case_maps)
    issue_zero_free = bool(issue_case_maps) and all(item.get("raw_token_zero") is False for item in issue_case_maps)
    issue_nonfinite = bool(issue_case_maps) and all(_integer(item.get("nonfinite_numeric_values", 1), default=1) == 0 for item in issue_case_maps)
    checks.extend(
        [
            _check("issue-regression-status", issue.get("status") == "pass", issue.get("status"), "pass"),
            _check("issue-regression-cases", len(issue_case_maps) >= 2 and all(item.get("status") == "pass" for item in issue_case_maps), len(issue_case_maps), ">=2 passing cases"),
            _check("issue-regression-token-count-exact", issue_exact, issue_exact, True),
            _check("issue-regression-raw-token-observable", issue_observable, issue_observable, True),
            _check("issue-regression-token-zero", issue_zero_free, issue_zero_free, True),
            _check("issue-regression-nonfinite", issue_nonfinite, issue_nonfinite, True),
        ]
    )
    qsa = qsa or {}
    qsa_manifest = qsa.get("manifest") if isinstance(qsa.get("manifest"), Mapping) else {}
    qsa_phases = qsa_manifest.get("phases", []) if isinstance(qsa_manifest, Mapping) else []
    qsa_formats = qsa_manifest.get("kv_formats", []) if isinstance(qsa_manifest, Mapping) else []
    qsa_checks = qsa.get("checks", []) if isinstance(qsa.get("checks"), list) else []
    qsa_optimized = [item for item in qsa_checks if isinstance(item, Mapping) and item.get("kind") == "optimized"]
    qsa_executed_phases = {item.get("phase") for item in qsa_optimized}
    qsa_executed_formats = {item.get("kv_format") for item in qsa_optimized}
    qsa_nonfinite = [item.get("nonfinite_values", 1) for item in qsa_checks if isinstance(item, Mapping) and item.get("kind") == "optimized"]
    checks.extend(
        [
            _check("qsa-parity-status", qsa.get("status") == "pass", qsa.get("status"), "pass"),
            _check("qsa-parity-checks", _passed_checks(qsa), len(qsa_checks), "all checks pass"),
            _check("qsa-parity-phases", set(qsa_phases) >= {"prefill", "decode", "verify"}, qsa_phases, "prefill/decode/verify"),
            _check("qsa-parity-kv-formats", {"bf16", "fp8_e4m3"}.issubset(set(qsa_formats)), qsa_formats, "BF16 and FP8 E4M3"),
            _check("qsa-parity-optimized-checks", bool(qsa_optimized) and all(item.get("passed") is True for item in qsa_optimized), len(qsa_optimized), ">0 optimized checks"),
            _check("qsa-parity-optimized-phases", {"prefill", "decode", "verify"}.issubset(qsa_executed_phases), sorted(qsa_executed_phases), "optimized prefill/decode/verify"),
            _check("qsa-parity-optimized-kv-formats", {"bf16", "fp8_e4m3"}.issubset(qsa_executed_formats), sorted(qsa_executed_formats), "optimized BF16 and FP8 E4M3"),
            _check("qsa-parity-nonfinite", bool(qsa_nonfinite) and all(_integer(value, default=1) == 0 for value in qsa_nonfinite), qsa_nonfinite, 0),
        ]
    )
    jit = jit or {}
    jit_post = jit.get("post_ready_changes") if isinstance(jit.get("post_ready_changes"), Mapping) else {}
    jit_worker_post = jit.get("worker_post_ready_changes") if isinstance(jit.get("worker_post_ready_changes"), Mapping) else {}
    jit_cache = jit.get("cache_postcondition") if isinstance(jit.get("cache_postcondition"), Mapping) else {}
    jit_worker_cache = jit.get("worker_cache_postcondition") if isinstance(jit.get("worker_cache_postcondition"), Mapping) else {}
    checks.extend(
        [
            _check("jit-audit-status", jit.get("status") == "pass", jit.get("status"), "pass"),
            _check("jit-audit-post-ready", jit_post.get("passed") is True and jit_worker_post.get("passed") is True, {"head": jit_post.get("passed"), "worker": jit_worker_post.get("passed")}, "paired post-ready pass"),
            _check("jit-audit-cache-postcondition", jit_cache.get("passed") is True and jit_worker_cache.get("passed") is True, {"head": jit_cache.get("passed"), "worker": jit_worker_cache.get("passed")}, "paired cache postcondition pass"),
            _check("jit-audit-unexpected", not jit_post.get("unexpected_entries") and not jit_worker_post.get("unexpected_entries"), {"head": jit_post.get("unexpected_entries"), "worker": jit_worker_post.get("unexpected_entries")}, "none"),
            _check("jit-audit-nonfinite", _integer(jit.get("nonfinite_numeric_values", 1), default=1) == 0, jit.get("nonfinite_numeric_values"), 0),
        ]
    )
    warmup = warmup or {}
    worker_cache = warmup.get("worker_cache_postcondition")
    worker_cache_ok = isinstance(worker_cache, Mapping) and worker_cache.get("passed") is True
    checks.extend(
        [
            _check("warmup-status", warmup.get("status") == "pass", warmup.get("status"), "pass"),
            _check("warmup-request-errors", _integer(len(warmup.get("request_errors", [])) if isinstance(warmup.get("request_errors", []), list) else 1, default=1) == 0, warmup.get("request_errors"), []),
            _check("warmup-nonfinite", _integer(warmup.get("nonfinite_numeric_values", 1), default=1) == 0, warmup.get("nonfinite_numeric_values"), 0),
            _check("warmup-cache-postcondition", isinstance(warmup.get("cache_postcondition"), Mapping) and warmup["cache_postcondition"].get("passed") is True, warmup.get("cache_postcondition"), "passed"),
            _check("warmup-worker-cache-postcondition", worker_cache_ok, worker_cache, "paired worker cache postcondition passed"),
        ]
    )
    provenance = provenance or {}
    runtime_equality = provenance.get("runtime_equality") if isinstance(provenance.get("runtime_equality"), Mapping) else {}
    worker_equality = provenance.get("worker_equality") if isinstance(provenance.get("worker_equality"), Mapping) else {}
    checks.extend(
        [
            _check("provenance-present", bool(provenance), bool(provenance), True),
            _check("provenance-runtime-equality", runtime_equality.get("passed") is True, runtime_equality, "paired image/NCCL equal"),
            _check(
                "provenance-source-equality",
                worker_equality.get("status") == "equal",
                worker_equality,
                "equal paired source inventory",
            ),
        ]
    )
    # M0 is intentionally independent from the live BANG and soak reports.
    # A healthy restart or a matching image ID alone is not enough: the
    # deterministic request must expose the complete raw-token digest and
    # both ranks must carry the same source/kernel provenance before and after
    # the restart.  ``restart_stability.py`` emits the detailed checks.
    restart = restart or {}
    checks.extend(
        [
            _check("restart-stability-status", restart.get("status") == "pass", restart.get("status"), "pass"),
            _check("restart-stability-checks", _passed_checks(restart), len(restart.get("checks", [])) if isinstance(restart.get("checks"), list) else 0, "all checks pass"),
        ]
    )
    graph_equivalence = graph_equivalence or {}
    checks.extend(
        [
            _check("graph-equivalence-status", graph_equivalence.get("status") == "pass", graph_equivalence.get("status"), "pass"),
            _check("graph-equivalence-checks", _passed_checks(graph_equivalence), len(graph_equivalence.get("checks", [])) if isinstance(graph_equivalence.get("checks"), list) else 0, "all eager/graph checks pass"),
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
    prompt_contract = report.get("prompt") if isinstance(report.get("prompt"), Mapping) else {}
    hardware = report.get("hardware_preflight") if isinstance(report.get("hardware_preflight"), Mapping) else None
    checks.extend(
        [
            _check("protocol-clock", protocol.get("clock_mhz") == 2000, protocol.get("clock_mhz"), 2000),
            _check("protocol-thinking", protocol.get("thinking") is False, protocol.get("thinking"), False),
            _check("protocol-input", protocol.get("input_tokens") == 256, protocol.get("input_tokens"), 256),
            _check("protocol-output", protocol.get("output_tokens") == 128, protocol.get("output_tokens"), 128),
            _check("protocol-power-scope", protocol.get("power_scope") == "head+worker", protocol.get("power_scope"), "head+worker"),
            _check(
                "prompt-budget-observed",
                _integer(prompt_contract.get("token_count", 0), default=0) == 256
                and prompt_contract.get("token_count_exact") is True,
                prompt_contract,
                {"token_count": 256, "token_count_exact": True},
            ),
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
        if isinstance(item, Mapping) and isinstance(item.get("concurrency"), int) and not isinstance(item.get("concurrency"), bool)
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
    capacity = report.get("capacity") if isinstance(report.get("capacity"), Mapping) else None
    capacity_value = capacity_from_mapping(capacity)
    # A single operator-supplied integer is useful for a diagnostic but is
    # not paired evidence.  Only ``evals/capacity.py`` can emit the explicit
    # pass status required for a release comparison.
    capacity_status = isinstance(capacity, Mapping) and capacity.get("status") == "pass"
    capacity_observed = isinstance(capacity, Mapping) and capacity.get("observed") is True
    checks.extend(
        [
            _check(
                "capacity-configured-ceiling",
                capacity_status and capacity_value.configured_request_ceiling is not None and capacity_value.configured_request_ceiling >= 6,
                capacity_value.configured_request_ceiling,
                ">=6 configured request ceiling",
            ),
            _check(
                "capacity-effective-observed",
                capacity_status and capacity_observed and capacity_value.effective_state_slot_capacity is not None,
                {"value": capacity_value.effective_state_slot_capacity, "observed": capacity_observed},
                "paired observed effective capacity",
            ),
            _check(
                "capacity-effective-supports-c6",
                capacity_status and capacity_observed and capacity_value.effective_state_slot_capacity is not None and capacity_value.effective_state_slot_capacity >= 6,
                capacity_value.effective_state_slot_capacity,
                ">=6 effective state slots",
            ),
        ]
    )
    provider = report.get("provider_metrics") if isinstance(report.get("provider_metrics"), Mapping) else {}
    checks.append(_check("provider-metrics-observed", provider.get("observed") is True, provider.get("observed"), True))
    provider_errors = provider.get("errors", [])
    checks.append(
        _check(
            "provider-metrics-errors",
            isinstance(provider_errors, list) and not provider_errors,
            provider_errors,
            [],
        )
    )
    checks.append(
        _check(
            "provider-metrics-nonfinite",
            _integer(provider.get("nonfinite_numeric_values", 0), default=1) == 0,
            provider.get("nonfinite_numeric_values", 0),
            0,
        )
    )
    checks.append(_check("performance-nonfinite", _integer(report.get("nonfinite_numeric_values", 1), default=1) == 0, report.get("nonfinite_numeric_values"), 0))
    for concurrency, reference in references.items():
        row = summary.get(concurrency, summary.get(str(concurrency), {}))
        row = row if isinstance(row, Mapping) else {}
        reference_speed_key = "stream_tok_s" if concurrency == 1 else "aggregate_tok_s"
        speed_key = reference_speed_key + "_median"
        speed = row.get(speed_key)
        energy = row.get("tokens_per_joule_median")
        checks.append(_check(f"c{concurrency}-{speed_key}", _finite_number(speed) and float(speed) > reference[reference_speed_key], speed, f">{reference[reference_speed_key]}"))
        checks.append(_check(f"c{concurrency}-tokens-per-joule", _finite_number(energy) and float(energy) > reference["tokens_per_joule"], energy, f">{reference['tokens_per_joule']}"))
        if concurrency == 1:
            checks.append(_check("hermes-c1-min", _finite_number(speed) and float(speed) >= hermes_c1_min_stream_tok_s, speed, f">={hermes_c1_min_stream_tok_s}"))
        checks.append(_check(f"c{concurrency}-errors", _integer(row.get("errors_total", 1), default=1) == 0, row.get("errors_total"), 0))
    return {
        "passed": bool(checks) and all(item["passed"] for item in checks),
        "references": {str(key): dict(value) for key, value in references.items()},
        "checks": checks,
    }
