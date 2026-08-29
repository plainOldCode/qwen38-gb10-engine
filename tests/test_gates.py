from __future__ import annotations

import unittest

from engine.q38_gb10.gates import evaluate_correctness, evaluate_performance


class GateTests(unittest.TestCase):
    def test_missing_correctness_evidence_fails_closed(self):
        result = evaluate_correctness(bang=None, lifecycle=None, soak=None)
        self.assertFalse(result["passed"])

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
            "protocol": {"clock_mhz": 2000, "input_tokens": 256, "output_tokens": 128},
            "hardware_preflight": {"passed": True},
            "provider_metrics": {"observed": True},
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


if __name__ == "__main__":
    unittest.main()
