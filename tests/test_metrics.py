from __future__ import annotations

import os
import unittest
import math

from engine.q38_gb10.metrics import (
    AcceptanceSample,
    PowerSample,
    Trial,
    integrate_power,
    parse_acceptance_line,
    find_metric,
    parse_prometheus,
    prometheus_delta,
    summarize_trials,
)
from evals.throughput_energy import (
    _benchmark_prompt,
    _count_nonfinite_prometheus,
    _format_stream_error,
    _telemetry_sample,
    _validate_stream,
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
        summary = summarize_trials([trial])[1]
        self.assertEqual(summary["trials"], 1)
        self.assertAlmostEqual(summary["aggregate_tok_s_median"], 50)
        self.assertAlmostEqual(summary["prompt_tok_s_median"], 128)
        self.assertAlmostEqual(summary["tokens_per_joule_median"], 0.5)

    def test_percentiles_are_interpolated_and_unknown_cache_is_null(self):
        from engine.q38_gb10.metrics import percentile

        self.assertAlmostEqual(percentile([1, 2, 3, 4], 0.5), 2.5)
        self.assertIsNone(percentile([], 0.5))
        self.assertIsNone(Trial(1, 1, 1, 1).cache_hit_ratio)
        measured = Trial(1, 1, 1, 1, cache_hit_ratio_override=0.75, acceptance_rate_override=0.5)
        self.assertAlmostEqual(measured.cache_hit_ratio, 0.75)
        self.assertAlmostEqual(measured.acceptance_rate, 0.5)
        split = Trial(1, 1, 1, 1, cache_kv_hit_tokens=3, cache_kv_prompt_tokens=4, cache_gdn_hit_ratio_override=0.25)
        self.assertAlmostEqual(split.cache_kv_hit_ratio, 0.75)
        self.assertAlmostEqual(split.cache_gdn_hit_ratio, 0.25)

    def test_prometheus_scalar_parser(self):
        values = parse_prometheus("# HELP x\nsglang:cache_hit_tokens 42\nmetric{a=\"b\"} 2\nbad NaN\n")
        self.assertEqual(values["sglang:cache_hit_tokens"], 42)
        self.assertEqual(values["metric"], 2)
        self.assertNotIn("bad", values)

    def test_nonfinite_prometheus_samples_are_counted_before_drop(self):
        text = "metric_nan NaN\nmetric_inf +Inf\nmetric_ok 1\n# HELP ignored NaN\n"
        self.assertEqual(_count_nonfinite_prometheus(text), 2)

    def test_prometheus_delta_is_reset_safe_and_fragment_lookup_is_deterministic(self):
        self.assertEqual(prometheus_delta({"x": 10, "reset": 10}, {"x": 13, "reset": 2}), {"reset": 2, "x": 3})
        self.assertEqual(find_metric({"sglang:cache_hit_tokens_total": 4}, "cache", "hit"), 4)
        self.assertIsNone(find_metric({}, "cache"))

    def test_throughput_telemetry_helper_is_importable_without_worker(self):
        # The helper must remain a safe no-op on CI hosts without nvidia-smi.
        power, rows = _telemetry_sample(None)
        self.assertTrue(power is None or power.watts >= 0)
        self.assertIsInstance(rows, list)

    def test_benchmark_prompt_matches_estimated_input_budget(self):
        previous = os.environ.pop("Q38_TOKENIZER_PATH", None)
        try:
            prompt, count, exact = _benchmark_prompt(256)
        finally:
            if previous is not None:
                os.environ["Q38_TOKENIZER_PATH"] = previous
        self.assertEqual(count, 256)
        self.assertFalse(exact)
        self.assertTrue(prompt.startswith("benchmark token="))
        _tiny_prompt, tiny_count, tiny_exact = _benchmark_prompt(1)
        self.assertEqual((tiny_count, tiny_exact), (1, False))

    def test_nonfinite_trial_and_power_evidence_fails_closed(self):
        with self.assertRaises(ValueError):
            PowerSample(float("nan"), 10)
        with self.assertRaises(ValueError):
            Trial(concurrency=1, prompt_tokens=1, output_tokens=1, elapsed_s=math.inf)
        with self.assertRaises(ValueError):
            AcceptanceSample(accepted_tokens=1, drafted_tokens=1, acceptance_rate=math.nan)

    def test_stream_validation_catches_http_200_error_events(self):
        error = {"message": "raw token id 0", "type": "BAD_REQUEST", "code": 400}
        self.assertEqual(_format_stream_error(error), "raw token id 0 (type=BAD_REQUEST, code=400)")
        self.assertIn("SSE error event", _validate_stream([error], ["stop"], True))
        self.assertIn("without finish_reason", _validate_stream([], [], True))
        self.assertIn("without [DONE]", _validate_stream([], ["stop"], False))
        self.assertIsNone(_validate_stream([], ["stop"], True))

    def test_throughput_dry_run_exposes_capacity_contract(self):
        # Keep this as an import-level assertion: the executable path is
        # intentionally reserved for a paired Spark run.
        from evals import throughput_energy

        self.assertTrue(hasattr(throughput_energy, "main"))


if __name__ == "__main__":
    unittest.main()
