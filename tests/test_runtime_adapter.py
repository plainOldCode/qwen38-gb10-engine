from __future__ import annotations

import unittest
import json
import os
from types import SimpleNamespace
from unittest.mock import patch

from engine.q38_gb10.errors import StateError
from engine.q38_gb10.runtime import EngineRuntime
from runtime.launcher import endpoint_status
from runtime.sglang_adapter import Q38SGLangAdapter


class RuntimeAdapterTests(unittest.TestCase):
    def test_raw_zero_quarantines_owned_lineage(self):
        runtime = EngineRuntime(state_capacity=1)
        runtime.begin_request("r1", prefix="p", prefix_length=1)
        observation = runtime.observe_raw_tokens("r1", [4, 0, 0, 0, 8], metadata={"bucket": 1})
        self.assertTrue(observation.corrupted)
        self.assertEqual(runtime.state.occupancy()["quarantined"], 1)
        with self.assertRaises(StateError):
            runtime.complete("r1")
        runtime.drain("r1")
        self.assertEqual(runtime.state.occupancy()["free"], 1)

    def test_adapter_forces_future_radix_misses_after_canary(self):
        req = SimpleNamespace(rid="r1", origin_input_ids=[11, 12], set_finish_with_abort=lambda message: None)
        with patch.dict(
            "os.environ",
            {"Q38_FORCE_RADIX_MISS_ON_CANARY": "1"},
            clear=False,
        ):
            adapter = Q38SGLangAdapter(state_capacity=1)
            adapter.observe(req, [0, 0, 0], phase="decode")
            self.assertEqual(os.environ.get("SGLANG_RADIX_FORCE_MISS"), "1")
            self.assertEqual(os.environ.get("Q38_RADIX_FORCE_MISS"), "1")
            self.assertEqual(adapter.hook.runtime.metrics.snapshot()["gauges"]["radix_cache_force_miss"], 1.0)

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
        runtime.observe_raw_tokens("r1", [7, 0, 0, 0, 9])
        self.assertEqual(runtime.snapshot()["canary"]["first_divergence"]["first_zero_index"], 1)

    def test_snapshot_graph_payload_is_json_safe(self):
        runtime = EngineRuntime(state_capacity=1)
        runtime.publish_graph_metadata(capture_bucket=2, live_batch_size=0, state_epoch=1)
        json.dumps(runtime.snapshot())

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

    def test_capacity_snapshot_separates_configured_and_effective_values(self):
        runtime = EngineRuntime(
            state_capacity=8,
            configured_request_ceiling=28,
            effective_state_slot_capacity=8,
        )
        self.assertEqual(runtime.snapshot()["capacity"]["configured_request_ceiling"], 28.0)
        self.assertEqual(runtime.snapshot()["capacity"]["effective_state_slot_capacity"], 8.0)
        self.assertFalse(runtime.snapshot()["capacity"]["observed"])
        runtime.record_capacity(
            configured_request_ceiling=28,
            effective_state_slot_capacity=8,
            source="provider-startup",
        )
        capacity = runtime.snapshot()["capacity"]
        self.assertTrue(capacity["observed"])
        self.assertEqual(capacity["source"], "provider-startup")
        self.assertIn("q38_engine_configured_request_ceiling", runtime.metrics.prometheus_text())

    def test_endpoint_status_does_not_call_models_ready_when_health_is_503(self):
        class Response:
            def __init__(self, status=200, body=b"{}"):
                self.status = status
                self._body = body
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self):
                return self._body

        import urllib.error
        import io
        def fake_urlopen(request, timeout):
            if request.full_url.endswith("/v1/models"):
                return Response(200, b'{"data":[{"id":"qwen"}]}')
            if request.full_url.endswith("/health"):
                raise urllib.error.HTTPError(request.full_url, 503, "unhealthy", {}, io.BytesIO(b"detokenizer heartbeat"))
            if request.full_url.endswith("/metrics"):
                return Response(
                    200,
                    b"# TYPE sglang:mamba_available_tokens gauge\n"
                    b"sglang:mamba_available_tokens 5\n"
                    b"# TYPE sglang:num_running_reqs gauge\n"
                    b"sglang:num_running_reqs 2\n",
                )
            return Response(200, b"{}")

        with patch("runtime.launcher.urllib.request.urlopen", side_effect=fake_urlopen):
            result = endpoint_status(base_url="http://localhost:8888/v1")
        self.assertTrue(result["api_reachable"])
        self.assertFalse(result["ready"])
        self.assertEqual(result["health"]["http_status"], 503)
        self.assertEqual(result["metrics"]["selected"]["sglang:mamba_available_tokens"], 5.0)
        self.assertEqual(result["metrics"]["selected"]["sglang:num_running_reqs"], 2.0)
        self.assertFalse(result["metrics"]["capacity"]["observed"])


if __name__ == "__main__":
    unittest.main()
