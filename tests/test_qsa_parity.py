from __future__ import annotations

import unittest

from evals.qsa_parity import fixture_manifest


class QSAParityHarnessTests(unittest.TestCase):
    def test_manifest_covers_all_qsa_phases_and_boundaries(self):
        manifest = fixture_manifest()
        self.assertEqual(manifest["phases"], ["prefill", "decode", "verify"])
        self.assertIn("sparse_gqa_fwd_interface_triton", manifest["operators"])
        self.assertIn("qsa_sm121_varlen_attention", manifest["operators"])
        self.assertIn(256, manifest["boundaries"]["context_lengths"])
        self.assertTrue(manifest["boundaries"]["empty_selected_kv"])
        self.assertEqual(manifest["raw_token_gate"], "not applicable; numeric tensor parity only")


if __name__ == "__main__":
    unittest.main()
