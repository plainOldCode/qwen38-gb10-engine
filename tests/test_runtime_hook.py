from __future__ import annotations

import os
import unittest

from engine.q38_gb10.errors import StateError
from engine.q38_gb10.profiles import load_profile
from runtime.q38_plugin import HookConfig, Q38RuntimeHook, attach_runtime_hook


class RuntimeHookTests(unittest.TestCase):
    def test_callbacks_keep_state_keyed_by_request_not_compacted_row(self):
        hook = Q38RuntimeHook(HookConfig(profile="test", state_capacity=2))
        first = hook.request_start("r1", prefix=[1, 2], prefix_length=2)
        hook.draft_stage("r1", [3, 4], step=1)
        committed = hook.target_verify("r1", accepted_length=1, resulting_prefix=[1, 2, 3], drafted_tokens=2)
        self.assertEqual(committed["slot_id"], first.slot_id)
        lineage = hook.request_complete("r1")
        self.assertIsNotNone(lineage)
        second = hook.request_start("r2", prefix=[1, 2, 3], prefix_length=3, retained_lineage=lineage)
        restored = hook.request_restore(
            "r2",
            prefix=[1, 2, 3],
            prefix_length=3,
            commit_epoch=lineage.commit_epoch,
            state_epoch=lineage.state_epoch,
        )
        self.assertNotEqual(first.slot_generation, second.slot_generation)
        self.assertEqual(restored["slot_id"], second.slot_id)

    def test_raw_zero_is_quarantined_before_parser(self):
        hook = Q38RuntimeHook(HookConfig(profile="test", state_capacity=1))
        hook.request_start("r1", prefix="stable", prefix_length=1)
        result = hook.raw_token_ids("r1", [4, 0, 0, 0, 8], metadata={"graph_bucket": 2})
        self.assertTrue(result["corrupted"])
        self.assertEqual(hook.snapshot()["state"]["occupancy"]["quarantined"], 1)
        with self.assertRaises(StateError):
            hook.request_complete("r1")
        hook.request_drain("r1")

    def test_graph_callbacks_publish_fixed_bucket_metadata(self):
        hook = Q38RuntimeHook(HookConfig(profile="test", state_capacity=1))
        metadata = hook.graph_publish(
            capture_bucket=2,
            live_batch_size=1,
            state_epoch=7,
            request_slots=[0],
            qsa_cu_seqlens=[0, 1],
        )
        replay = hook.graph_replay(capture_bucket=2, state_epoch=7, metadata_version=metadata["metadata_version"])
        self.assertEqual(replay["request_slots"], (0, -1))
        with self.assertRaises(StateError):
            hook.graph_replay(capture_bucket=2, state_epoch=8, metadata_version=metadata["metadata_version"])

    def test_compacted_rows_resolve_to_stable_slots(self):
        hook = Q38RuntimeHook(HookConfig(profile="test", state_capacity=2))
        first = hook.request_start("r1", prefix=[1], prefix_length=1)
        second = hook.request_start("r2", prefix=[2], prefix_length=1)
        mapping = hook.compacted_row_map(["r2", "r1"])
        self.assertEqual(mapping["slot_ids"], [second.slot_id, first.slot_id])
        with self.assertRaises(StateError):
            hook.compacted_row_map(["r1", "r1"])

    def test_attach_only_adds_namespaced_owner_attribute(self):
        owner = object()
        hook = Q38RuntimeHook(HookConfig(profile="test", state_capacity=1))
        # object() has no writable __dict__, which makes accidental monkey
        # patching visible as a clear error rather than a silent no-op.
        with self.assertRaises(AttributeError):
            attach_runtime_hook(owner, hook)
        class Owner:
            pass
        writable = Owner()
        self.assertIs(attach_runtime_hook(writable, hook), hook)
        self.assertIs(writable._q38_runtime_hook, hook)

    def test_metrics_are_exportable_for_server_metrics_endpoint(self):
        hook = Q38RuntimeHook(HookConfig(profile="test", state_capacity=1))
        hook.cache_event("kv", hit_tokens=4, prompt_tokens=8)
        hook.cache_event("kv", hit_tokens=0, prompt_tokens=8)
        text = hook.metrics_text()
        self.assertIn("q38_engine_cache_kv_hit_tokens_total 4", text)
        self.assertIn("q38_engine_cache_kv_hit_ratio 0.25", text)

    def test_profile_hook_uses_effective_state_capacity(self):
        profile = load_profile("a5-production-fp8")
        hook = Q38RuntimeHook.from_profile(profile, state_capacity=3)
        self.assertEqual(hook.runtime.state.capacity, 3)

    def test_environment_effective_capacity_bounds_coordinator(self):
        old = {
            key: os.environ.get(key)
            for key in ("Q38_STATE_SLOT_CAPACITY", "Q38_MAX_RUNNING_REQUESTS", "Q38_EFFECTIVE_STATE_SLOT_CAPACITY")
        }
        try:
            os.environ["Q38_STATE_SLOT_CAPACITY"] = "28"
            os.environ["Q38_MAX_RUNNING_REQUESTS"] = "28"
            os.environ["Q38_EFFECTIVE_STATE_SLOT_CAPACITY"] = "8"
            hook = Q38RuntimeHook.from_environment(profile=load_profile("a5-production-fp8"))
            self.assertEqual(hook.runtime.state.capacity, 8)
            self.assertEqual(hook.runtime.snapshot()["capacity"]["effective_state_slot_capacity"], 8.0)
            self.assertTrue(hook.runtime.snapshot()["capacity"]["observed"])
        finally:
            for key, value in old.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def test_zero_speculative_acceptance_returns_to_active_target_state(self):
        hook = Q38RuntimeHook(HookConfig(profile="test", state_capacity=1))
        hook.request_start("r1", prefix=[1], prefix_length=1)
        hook.draft_stage("r1", [2, 3], step=1)
        state = hook.target_verify(
            "r1",
            accepted_length=0,
            resulting_prefix=[1],
            resulting_prefix_length=1,
            drafted_tokens=2,
        )
        self.assertEqual(state["lifecycle"], "active")
        self.assertEqual(hook.snapshot()["metrics"]["counters"]["speculative_drafted_tokens"], 2)


if __name__ == "__main__":
    unittest.main()
