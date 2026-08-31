from __future__ import annotations

import unittest

from evals.qsa_parity import _contract_boundary_checks, fixture_manifest


class QSAParityHarnessTests(unittest.TestCase):
    def test_manifest_covers_all_qsa_phases_and_boundaries(self):
        manifest = fixture_manifest()
        self.assertEqual(manifest["phases"], ["prefill", "decode", "verify"])
        self.assertIn("sparse_gqa_fwd_interface_triton", manifest["operators"])
        self.assertIn("qsa_sm121_varlen_attention", manifest["operators"])
        self.assertIn(256, manifest["boundaries"]["context_lengths"])
        self.assertTrue(manifest["boundaries"]["empty_selected_kv"])
        self.assertEqual(manifest["raw_token_gate"], "not applicable; numeric tensor parity only")

    def test_declared_layout_matrix_is_executable_contract(self):
        checks = _contract_boundary_checks()
        self.assertTrue(checks)
        self.assertTrue(all(item["kind"] == "contract" for item in checks))
        self.assertTrue(all(item["passed"] for item in checks))
        names = {item["name"] for item in checks}
        self.assertIn("contract-page-boundaries", names)
        self.assertIn("contract-phase-batch-transitions", names)


if __name__ == "__main__":
    unittest.main()
