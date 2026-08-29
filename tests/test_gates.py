from __future__ import annotations

import unittest

from engine.q38_gb10.gates import evaluate_correctness, evaluate_performance


class GateTests(unittest.TestCase):
    def test_missing_correctness_evidence_fails_closed(self):
        result = evaluate_correctness(bang=None, lifecycle=None, soak=None)
        self.assertFalse(result["passed"])

    def test_performance_requires_strict_reference_exceedance(self):
        report = {
            "protocol": {"clock_mhz": 2000, "input_tokens": 256, "output_tokens": 128},
            "trials": [{"token_count_exact": True}],
            "summary": {
                "1": {"stream_tok_s_median": 80, "tokens_per_joule_median": 2, "errors_total": 0},
                "4": {"aggregate_tok_s_median": 150, "tokens_per_joule_median": 3, "errors_total": 0},
                "6": {"aggregate_tok_s_median": 180, "tokens_per_joule_median": 4, "errors_total": 0},
            }
        }
        self.assertTrue(evaluate_performance(report)["passed"])
        report["summary"]["6"]["aggregate_tok_s_median"] = 177.3
        self.assertFalse(evaluate_performance(report)["passed"])


if __name__ == "__main__":
    unittest.main()
