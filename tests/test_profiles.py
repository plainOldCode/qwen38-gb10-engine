from __future__ import annotations

import unittest
from dataclasses import replace

from engine.q38_gb10.profiles import PROFILES, load_profile, resolve_profile
from engine.q38_gb10.errors import ProfileError


class ProfileTests(unittest.TestCase):
    def test_every_profile_loads_and_keeps_clock_cap(self):
        for name in PROFILES:
            profile = load_profile(name)
            self.assertEqual(profile.gpu_clock_mhz, 2000)
            self.assertEqual(profile.context_length, 262_144)
            self.assertEqual(profile.nnodes, 2)
            self.assertEqual(profile.tp_size, 2)
            self.assertEqual(profile.effective_state_slot_capacity, profile.max_running_requests)

    def test_oracle_does_not_invent_speculation_or_radix_flags(self):
        args = load_profile("a0-oracle").sglang_args()
        self.assertNotIn("--speculative-algorithm", args)
        self.assertIn("--disable-radix-cache", args)
        self.assertIn("--cuda-graph-backend-decode=disabled", args)

    def test_production_has_nextn_graph_and_fp8(self):
        profile = load_profile("a5-production-fp8")
        args = profile.sglang_args()
        self.assertIn("NEXTN", args)
        self.assertIn("--cuda-graph-bs-decode", args)
        self.assertIn("--speculative-accept-threshold-single", args)
        self.assertIn("--speculative-accept-threshold-acc", args)
        self.assertIn("fp8_e4m3", args)
        self.assertTrue(profile.radix_reuse)
        self.assertEqual(profile.mamba_radix_cache_strategy, "extra_buffer_lazy")
        self.assertIn("extra_buffer_lazy", args)
        self.assertEqual(profile.prefill_max_requests, 1)
        self.assertIn("--prefill-max-requests", args)
        self.assertEqual(profile.speculative_accept_threshold_single, 1.0)
        self.assertEqual(profile.effective_cuda_graph_buckets[-3:], (20, 24, 28))

    def test_eager_radix_strategy_is_explicit_comparison_arm(self):
        profile = load_profile("a4-nextn-radix-eager")
        self.assertEqual(profile.mamba_radix_cache_strategy, "extra_buffer")

    def test_default_radix_strategy_is_lazy(self):
        profile = load_profile("a5-production-fp8")
        self.assertEqual(profile.mamba_radix_cache_strategy, "extra_buffer_lazy")

    def test_graph_safe_production_falls_back_eager_above_c5(self):
        profile = load_profile("a7-production-graph-safe")
        self.assertTrue(profile.decode_graph)
        self.assertFalse(profile.effective_draft_decode_graph)
        self.assertTrue(profile.effective_target_verify_graph)
        self.assertFalse(profile.cuda_graph_extend_to_max)
        self.assertEqual(profile.effective_cuda_graph_buckets, (1, 2, 3, 4, 5))
        args = profile.sglang_args()
        graph_arg = args.index("--cuda-graph-bs-decode")
        self.assertEqual(args[graph_arg + 1 :], ["1", "2", "3", "4", "5"])

    def test_draft_eager_containment_keeps_target_graph(self):
        profile = load_profile("a8-nextn-draft-eager")
        self.assertTrue(profile.decode_graph)
        self.assertFalse(profile.effective_draft_decode_graph)
        self.assertTrue(profile.effective_target_verify_graph)
        self.assertEqual(profile.effective_cuda_graph_buckets, (1, 2, 3, 4, 5, 6, 7, 8))
        self.assertFalse(profile.radix_reuse)
        self.assertFalse(profile.metadata["release_candidate"])
        self.assertEqual(profile.prefill_max_requests, 1)

    def test_profile_rejects_invalid_graph_and_speculation_dimensions(self):
        profile = load_profile("a5-production-fp8")
        with self.assertRaises(ProfileError):
            replace(profile, cuda_graph_bs_decode=(4, 2)).validate()
        with self.assertRaises(ProfileError):
            replace(profile, speculative_attention_mode="invalid").validate()
        with self.assertRaises(ProfileError):
            replace(profile, draft_decode_graph=1).validate()
        with self.assertRaises(ProfileError):
            replace(profile, target_verify_graph=0).validate()
        with self.assertRaises(ProfileError):
            replace(profile, prefill_max_requests=0).validate()
        with self.assertRaises(ProfileError):
            replace(profile, prefill_max_requests=profile.max_running_requests + 1).validate()

    def test_profile_loader_rejects_implicitly_coerced_metadata(self):
        profile = load_profile("a5-production-fp8")
        with self.assertRaises(ProfileError):
            # JSON booleans/strings must not become graph bucket integers.
            replace(profile, cuda_graph_bs_decode=(True,)).validate()
        with self.assertRaises(ProfileError):
            # ``_coerce`` is exercised through a temporary JSON profile below.
            import json
            import tempfile
            from pathlib import Path

            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "a5-production-fp8.json"
                raw = json.loads((Path(__file__).parents[1] / "profiles" / "a5-production-fp8.json").read_text())
                raw["cuda_graph_bs_decode"] = ["4"]
                path.write_text(json.dumps(raw))
                from engine.q38_gb10.profiles import load_profile as load_from
                load_from("a5-production-fp8", directory)

    def test_nvfp4_is_quarantined_arm(self):
        profile = load_profile("a6-nvfp4-kv-experimental")
        self.assertTrue(profile.is_experimental)
        self.assertEqual(profile.target_kv_cache, "nvfp4")
        with self.assertRaises(ProfileError):
            replace(profile, name="custom-experiment").validate()

    def test_environment_only_changes_deployment_values_by_default(self):
        profile = resolve_profile(
            "a5-production-fp8",
            environ={"Q38_IMAGE": "test/image:pin", "Q38_CONTEXT_LENGTH": "123"},
        )
        self.assertEqual(profile.image, "test/image:pin")
        self.assertEqual(profile.context_length, 262_144)
        with self.assertRaises(ProfileError):
            resolve_profile(
                "a5-production-fp8",
                environ={"Q38_ALLOW_PROFILE_OVERRIDE": "1", "Q38_CONTEXT_LENGTH": "not-an-int"},
            )

    def test_context_override_requires_explicit_experiment_flag(self):
        profile = resolve_profile(
            "a5-production-fp8",
            environ={"Q38_ALLOW_PROFILE_OVERRIDE": "1", "Q38_CONTEXT_LENGTH": "123"},
        )
        self.assertEqual(profile.context_length, 123)


if __name__ == "__main__":
    unittest.main()
