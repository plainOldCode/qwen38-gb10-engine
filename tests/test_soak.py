from __future__ import annotations

import unittest

from evals.soak import soak_manifest


class SoakTests(unittest.TestCase):
    def test_soak_manifest_declares_raw_token_and_clock_gates(self):
        manifest = soak_manifest(duration_seconds=10, concurrency=2, model="qwen")
        self.assertEqual(manifest["clock_mhz"], 2000)
        self.assertIn("return_token_ids", manifest["raw_token_transport"])
        self.assertEqual(len(manifest["traffic"]), 3)


if __name__ == "__main__":
    unittest.main()

