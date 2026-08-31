from __future__ import annotations

import unittest

from engine.q38_gb10.gates import evaluate_correctness, evaluate_performance
from engine.q38_gb10.gates import EXPECTED_LIFECYCLE_VARIANTS


class GateTests(unittest.TestCase):
    def test_missing_correctness_evidence_fails_closed(self):
        result = evaluate_correctness(bang=None, lifecycle=None, soak=None)
        self.assertFalse(result["passed"])

    def test_missing_advanced_correctness_artifacts_fail_closed(self):
        lifecycle = {
            "results": [
                {
                    "name": name,
                    "status": "pass",
                    "nonfinite_numeric_values": 0,
                    "raw_token_ids_observable": name not in {"disconnect", "abort", "retract", "cache-eviction"},
                }
                for name in sorted(EXPECTED_LIFECYCLE_VARIANTS)
            ]
        }
        result = evaluate_correctness(
            bang={"status": "pass", "raw_token_ids_observable": True, "detections": 0, "completed_cycles": 100, "token_count_exact": True, "nonfinite_numeric_values": 0, "manifest": {"token_count_exact": True}},
            lifecycle=lifecycle,
            soak={"status": "pass", "elapsed_seconds": 8 * 60 * 60, "token_count_exact": True, "raw_token_observable_responses": 1, "raw_token_zero_detections": 0, "errors": 0, "nonfinite_numeric_values": 0, "manifest": {"native_context_length": 262144, "token_count_exact": True, "traffic": [{"context_target": 260000}]}},
            stream={"status": "pass", "nonfinite_numeric_values": 0},
            tool={"status": "pass", "exact_expected_call": True, "token_count_exact": True, "raw_token_zero": False, "nonfinite_numeric_values": 0},
            warmup={"status": "pass", "request_errors": [], "nonfinite_numeric_values": 0, "cache_postcondition": {"passed": True}, "worker_cache_postcondition": {"passed": True}},
            provenance={"runtime_equality": {"passed": True}, "worker_equality": {"status": "equal"}},
        )
        self.assertFalse(result["passed"])
        names = {check["name"] for check in result["checks"] if not check["passed"]}
        self.assertTrue({"issue-regression-status", "qsa-parity-status", "jit-audit-status"}.issubset(names))

    def test_correctness_rejects_untokenized_or_malformed_evidence(self):
        result = evaluate_correctness(
            bang={
                "status": "pass",
                "raw_token_ids_observable": True,
                "detections": 0,
                "completed_cycles": "not-a-number",
                "manifest": {"token_count_exact": False},
            },
            lifecycle={"results": "not-a-list"},
            soak={"status": "pass", "elapsed_seconds": "bad", "errors": "bad"},
        )
        self.assertFalse(result["passed"])
        names = {check["name"] for check in result["checks"]}
        self.assertIn("bang-token-count-exact", names)
        self.assertIn("soak-duration", names)

    def test_performance_requires_strict_reference_exceedance(self):
        report = {
            "protocol": {"clock_mhz": 2000, "thinking": False, "input_tokens": 256, "output_tokens": 128},
            "prompt": {"token_count": 256, "token_count_exact": True},
            "hardware_preflight": {"passed": True},
            "provider_metrics": {"observed": True},
            "capacity": {
                "status": "pass",
                "configured_request_ceiling": 28,
                "effective_state_slot_capacity": 8,
                "observed": True,
            },
            "nonfinite_numeric_values": 0,
            "trials": [
                {"concurrency": 1, "token_count_exact": True},
                {"concurrency": 2, "token_count_exact": True},
                {"concurrency": 4, "token_count_exact": True},
                {"concurrency": 6, "token_count_exact": True},
            ],
            "summary": {
                "1": {"stream_tok_s_median": 80, "tokens_per_joule_median": 2, "errors_total": 0},
                "2": {"aggregate_tok_s_median": 120, "tokens_per_joule_median": 2.2, "errors_total": 0},
                "4": {"aggregate_tok_s_median": 150, "tokens_per_joule_median": 3, "errors_total": 0},
                "6": {"aggregate_tok_s_median": 180, "tokens_per_joule_median": 4, "errors_total": 0},
            }
        }
        report["protocol"]["power_scope"] = "head+worker"
        self.assertTrue(evaluate_performance(report)["passed"])
        report["summary"]["6"]["aggregate_tok_s_median"] = 177.3
        self.assertFalse(evaluate_performance(report)["passed"])

    def test_performance_requires_observed_effective_capacity(self):
        report = {
            "protocol": {
                "clock_mhz": 2000,
                "thinking": False,
                "input_tokens": 256,
                "output_tokens": 128,
                "power_scope": "head+worker",
            },
            "prompt": {"token_count": 256, "token_count_exact": True},
            "hardware_preflight": {"passed": True},
            "provider_metrics": {"observed": True, "errors": [], "nonfinite_numeric_values": 0},
            "nonfinite_numeric_values": 0,
            "trials": [{"concurrency": value, "token_count_exact": True} for value in (1, 2, 4, 6)],
            "summary": {
                "1": {"stream_tok_s_median": 80, "tokens_per_joule_median": 2, "errors_total": 0},
                "4": {"aggregate_tok_s_median": 150, "tokens_per_joule_median": 3, "errors_total": 0},
                "6": {"aggregate_tok_s_median": 180, "tokens_per_joule_median": 4, "errors_total": 0},
            },
        }
        result = evaluate_performance(report)
        self.assertFalse(result["passed"])
        self.assertIn(
            "capacity-effective-observed",
            {check["name"] for check in result["checks"] if not check["passed"]},
        )

    def test_single_capacity_value_is_not_paired_release_evidence(self):
        report = {
            "protocol": {
                "clock_mhz": 2000,
                "thinking": False,
                "input_tokens": 256,
                "output_tokens": 128,
                "power_scope": "head+worker",
            },
            "prompt": {"token_count": 256, "token_count_exact": True},
            "hardware_preflight": {"passed": True},
            "provider_metrics": {"observed": True, "errors": [], "nonfinite_numeric_values": 0},
            "capacity": {
                "status": "unverified",
                "configured_request_ceiling": 28,
                "effective_state_slot_capacity": 8,
                "observed": True,
            },
            "nonfinite_numeric_values": 0,
            "trials": [{"concurrency": value, "token_count_exact": True} for value in (1, 2, 4, 6)],
            "summary": {
                "1": {"stream_tok_s_median": 80, "tokens_per_joule_median": 2, "errors_total": 0},
                "4": {"aggregate_tok_s_median": 150, "tokens_per_joule_median": 3, "errors_total": 0},
                "6": {"aggregate_tok_s_median": 180, "tokens_per_joule_median": 4, "errors_total": 0},
            },
        }
        result = evaluate_performance(report)
        self.assertFalse(result["passed"])

    def test_performance_rejects_nonfinite_summary_values(self):
        report = {
            "protocol": {
                "clock_mhz": 2000,
                "thinking": False,
                "input_tokens": 256,
                "output_tokens": 128,
                "power_scope": "head+worker",
            },
            "prompt": {"token_count": 256, "token_count_exact": True},
            "hardware_preflight": {"passed": True},
            "provider_metrics": {"observed": True, "errors": [], "nonfinite_numeric_values": 0},
            "capacity": {
                "status": "pass",
                "configured_request_ceiling": 28,
                "effective_state_slot_capacity": 8,
                "observed": True,
            },
            "nonfinite_numeric_values": 0,
            "trials": [{"concurrency": value, "token_count_exact": True} for value in (1, 2, 4, 6)],
            "summary": {
                "1": {"stream_tok_s_median": float("inf"), "tokens_per_joule_median": 2, "errors_total": 0},
                "4": {"aggregate_tok_s_median": 150, "tokens_per_joule_median": 3, "errors_total": 0},
                "6": {"aggregate_tok_s_median": 180, "tokens_per_joule_median": 4, "errors_total": 0},
            },
        }
        self.assertFalse(evaluate_performance(report)["passed"])

    def test_correctness_requires_all_paired_contracts(self):
        lifecycle = {
            "results": [
                {
                    "name": name,
                    "status": "pass",
                    "nonfinite_numeric_values": 0,
                    "raw_token_ids_observable": name not in {"disconnect", "abort", "retract", "cache-eviction"},
                }
                for name in sorted(EXPECTED_LIFECYCLE_VARIANTS)
            ]
        }
        bang = {
            "status": "pass",
            "raw_token_ids_observable": True,
            "detections": 0,
            "completed_cycles": 100,
            "token_count_exact": True,
            "nonfinite_numeric_values": 0,
            "manifest": {"token_count_exact": True},
        }
        soak = {
            "status": "pass",
            "elapsed_seconds": 8 * 60 * 60,
            "token_count_exact": True,
            "raw_token_observable_responses": 1,
            "raw_token_zero_detections": 0,
            "errors": 0,
            "nonfinite_numeric_values": 0,
            "manifest": {
                "native_context_length": 262144,
                "token_count_exact": True,
                "traffic": [{"context_target": 260000}],
            },
        }
        result = evaluate_correctness(
            bang=bang,
            lifecycle=lifecycle,
            soak=soak,
            stream={"status": "pass", "nonfinite_numeric_values": 0},
            tool={"status": "pass", "exact_expected_call": True, "token_count_exact": True, "raw_token_zero": False, "nonfinite_numeric_values": 0},
            issue={
                "status": "pass",
                "cases": [
                    {"status": "pass", "token_count_exact": True, "raw_token_ids_observable": True, "raw_token_zero": False, "nonfinite_numeric_values": 0},
                    {"status": "pass", "token_count_exact": True, "raw_token_ids_observable": True, "raw_token_zero": False, "nonfinite_numeric_values": 0},
                ],
            },
            qsa={
                "status": "pass",
                "checks": [
                    {"passed": True, "nonfinite_values": 0, "kind": "optimized", "phase": phase, "kv_format": kv_format}
                    for phase in ("prefill", "decode", "verify")
                    for kv_format in ("bf16", "fp8_e4m3")
                ],
                "manifest": {"phases": ["prefill", "decode", "verify"], "kv_formats": ["bf16", "fp8_e4m3"]},
            },
            jit={
                "status": "pass",
                "post_ready_changes": {"passed": True, "unexpected_entries": []},
                "worker_post_ready_changes": {"passed": True, "unexpected_entries": []},
                "cache_postcondition": {"passed": True},
                "worker_cache_postcondition": {"passed": True},
                "nonfinite_numeric_values": 0,
            },
            warmup={
                "status": "pass",
                "request_errors": [],
                "nonfinite_numeric_values": 0,
                "cache_postcondition": {"passed": True},
                "worker_cache_postcondition": {"passed": True},
            },
            provenance={
                "runtime_equality": {"passed": True},
                "worker_equality": {"status": "equal"},
            },
            restart={
                "status": "pass",
                "checks": [{"name": "restart", "passed": True}],
            },
            graph_equivalence={
                "status": "pass",
                "checks": [{"name": "graph", "passed": True}],
            },
        )
        self.assertTrue(result["passed"])


if __name__ == "__main__":
    unittest.main()
