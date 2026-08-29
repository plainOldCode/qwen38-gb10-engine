from __future__ import annotations

import unittest

from evals.soak import soak_manifest


class SoakTests(unittest.TestCase):
    def test_soak_manifest_declares_raw_token_and_clock_gates(self):
        manifest = soak_manifest(duration_seconds=10, concurrency=2, model="qwen", worker_ssh="worker")
        self.assertEqual(manifest["clock_mhz"], 2000)
        self.assertEqual(manifest["worker_ssh"], "worker")
        self.assertIn("return_token_ids", manifest["raw_token_transport"])
        self.assertEqual(len(manifest["traffic"]), 8)
        self.assertEqual(manifest["native_context_length"], 262_144)
        self.assertEqual(manifest["traffic"][0]["context_target"], 260_000)
        self.assertEqual([item["context_target"] for item in manifest["traffic"][-3:]], [40_000, 45_000, 50_000])


if __name__ == "__main__":
    unittest.main()
