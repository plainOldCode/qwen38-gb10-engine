from __future__ import annotations

import unittest

from engine.q38_gb10.metrics import (
    AcceptanceSample,
    PowerSample,
    Trial,
    integrate_power,
    parse_acceptance_line,
    parse_prometheus,
    summarize_trials,
)


class MetricsTests(unittest.TestCase):
    def test_acceptance_log_is_parsed(self):
        sample = parse_acceptance_line("C2 decode full33600 accept2.05/35%")
        self.assertIsNotNone(sample)
        self.assertAlmostEqual(sample.accepted_tokens, 2.05)
        self.assertAlmostEqual(sample.acceptance_rate, 0.35)

    def test_power_is_trapezoid_integrated(self):
        joules = integrate_power([PowerSample(0, 100), PowerSample(1, 200), PowerSample(2, 100)])
        self.assertAlmostEqual(joules, 300)

    def test_trial_reports_energy_and_grouped_summary(self):
        trial = Trial(
            concurrency=1,
            prompt_tokens=256,
            output_tokens=100,
            elapsed_s=2,
            acceptance=[AcceptanceSample(2, 4, 0.5)],
            power=[PowerSample(0, 100), PowerSample(2, 100)],
        )
        self.assertAlmostEqual(trial.aggregate_tok_s, 50)
        self.assertAlmostEqual(trial.tokens_per_joule, 0.5)
        self.assertAlmostEqual(trial.acceptance_rate, 0.5)
        self.assertEqual(summarize_trials([trial])[1]["trials"], 1)

    def test_prometheus_scalar_parser(self):
        values = parse_prometheus("# HELP x\nsglang:cache_hit_tokens 42\nmetric{a=\"b\"} 2\n")
        self.assertEqual(values["sglang:cache_hit_tokens"], 42)
        self.assertEqual(values["metric"], 2)


if __name__ == "__main__":
    unittest.main()
