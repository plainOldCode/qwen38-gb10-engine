from __future__ import annotations

import unittest

from kernels.sm121.reference import sparse_attention_reference, validate_qsa_metadata


class QSAReferenceTests(unittest.TestCase):
    def test_metadata_rejects_out_of_pool_rows(self):
        with self.assertRaises(ValueError):
            validate_qsa_metadata(cu_seqlens=[0, 1], seq_lens=[4], selected_indices=[[3, 5]], kv_rows=5)

    def test_sparse_reference_gathers_selected_rows(self):
        output = sparse_attention_reference(
            [[1.0, 0.0]],
            [[1.0, 0.0], [0.0, 1.0]],
            [[2.0, 0.0], [0.0, 4.0]],
            [[0]],
        )
        self.assertAlmostEqual(output[0][0], 2.0)
        self.assertAlmostEqual(output[0][1], 0.0)


if __name__ == "__main__":
    unittest.main()
