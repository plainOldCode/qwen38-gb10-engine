from __future__ import annotations

import unittest

from engine.q38_gb10.profiles import load_profile
from runtime.direct_launcher import DirectLaunchOptions, build_direct_plan
from runtime.launcher import reference_environment


class DirectLauncherTests(unittest.TestCase):
    def test_a0_command_is_eager_without_spec_or_radix(self):
        plan = build_direct_plan(
            load_profile("a0-oracle"),
            DirectLaunchOptions(model_path="/models/qwen", worker_model_path="/worker/models/qwen"),
        )
        head = list(plan.head_command)
        self.assertIn("--disable-radix-cache", head)
        self.assertNotIn("--speculative-algorithm", head)
        self.assertIn("--cuda-graph-backend-decode=disabled", head)
        self.assertIn("/models/qwen:/model:ro", head)
        self.assertTrue(any(value.startswith("/home/") and value.endswith(":/root/.triton") for value in head))
        self.assertIn("--node-rank", head)

    def test_a3_command_has_graph_and_nextn(self):
        plan = build_direct_plan(load_profile("a3-nextn-graph"), DirectLaunchOptions(model_path="/models/qwen"))
        head = list(plan.head_command)
        self.assertIn("--speculative-algorithm", head)
        self.assertIn("NEXTN", head)
        self.assertIn("--cuda-graph-bs-decode", head)
        self.assertIn("--node-rank", list(plan.worker_command))
        self.assertEqual(plan.worker_ssh_command[0], "ssh")

    def test_reference_mapping_preserves_model_and_graph_buckets(self):
        profile = load_profile("a5-production-fp8")
        environment = reference_environment(profile, host="0.0.0.0", port=8888, dist_port=26400)
        self.assertEqual(environment["SERVED_MODEL_NAME"], profile.served_model_name)
        self.assertEqual(environment["CUDA_GRAPH_BS"], "1 2 3 4 5 6 7 8 10 12 14 16")
        self.assertEqual(environment["KV_CACHE_DTYPE"], "fp8_e4m3")


if __name__ == "__main__":
    unittest.main()
