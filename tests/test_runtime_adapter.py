from __future__ import annotations

import unittest

from engine.q38_gb10.errors import StateError
from engine.q38_gb10.runtime import EngineRuntime


class RuntimeAdapterTests(unittest.TestCase):
    def test_raw_zero_quarantines_owned_lineage(self):
        runtime = EngineRuntime(state_capacity=1)
        runtime.begin_request("r1", prefix="p", prefix_length=1)
        observation = runtime.observe_raw_tokens("r1", [4, 0, 8], metadata={"bucket": 1})
        self.assertTrue(observation.corrupted)
        self.assertEqual(runtime.state.occupancy()["quarantined"], 1)
        with self.assertRaises(StateError):
            runtime.complete("r1")
        runtime.drain("r1")
        self.assertEqual(runtime.state.occupancy()["free"], 1)

    def test_graph_mismatch_is_counted_as_eager_fallback(self):
        runtime = EngineRuntime(state_capacity=1)
        metadata = runtime.publish_graph_metadata(capture_bucket=2, live_batch_size=1, state_epoch=3)
        with self.assertRaises(StateError):
            runtime.replay_graph(capture_bucket=2, state_epoch=4, metadata_version=metadata.metadata_version)
        self.assertEqual(runtime.metrics.counters["eager_fallbacks"], 1)

    def test_snapshot_selects_first_corrupt_observation(self):
        runtime = EngineRuntime(state_capacity=1)
        runtime.begin_request("r1", prefix="p", prefix_length=1)
        runtime.observe_raw_tokens("r1", [4, 8])
        runtime.observe_raw_tokens("r1", [7, 0, 9])
        self.assertEqual(runtime.snapshot()["canary"]["first_divergence"]["first_zero_index"], 1)

    def test_acceptance_counters_preserve_fractional_provider_values(self):
        runtime = EngineRuntime(state_capacity=1)
        runtime.record_acceptance(accepted_tokens=2.05, drafted_tokens=5.0)
        self.assertAlmostEqual(runtime.metrics.counters["speculative_accepted_tokens"], 2.05)
        self.assertIn("speculative_accepted_tokens_total 2.05", runtime.metrics.prometheus_text())

    def test_state_counters_are_exported_as_counters(self):
        runtime = EngineRuntime(state_capacity=1)
        runtime.begin_request("r1", prefix="p", prefix_length=1)
        text = runtime.metrics.prometheus_text()
        self.assertIn("q38_engine_state_acquires_total 1", text)


if __name__ == "__main__":
    unittest.main()
