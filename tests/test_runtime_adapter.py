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


if __name__ == "__main__":
    unittest.main()
