from __future__ import annotations

import unittest

from kernels.sm121.reference import sparse_attention_reference, validate_qsa_metadata

try:
    import torch
except ImportError:  # pragma: no cover - CI control plane has no torch
    torch = None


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

    @unittest.skipIf(torch is None, "torch is only available inside the runtime image")
    def test_torch_reference_supports_gqa(self):
        from kernels.sm121.torch_reference import sparse_attention_torch

        query = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]], dtype=torch.float32)
        key = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]]], dtype=torch.float32)
        value = torch.tensor([[[2.0, 0.0]], [[0.0, 4.0]]], dtype=torch.float32)
        indices = torch.tensor([[0]], dtype=torch.int32)
        output = sparse_attention_torch(query, key, value, indices)
        self.assertEqual(tuple(output.shape), (1, 2, 2))
        self.assertAlmostEqual(float(output[0, 0, 0]), 2.0)

    @unittest.skipIf(torch is None, "torch is only available inside the runtime image")
    def test_torch_reference_accepts_packed_prefill_boundaries(self):
        from kernels.sm121.torch_reference import sparse_attention_torch

        query = torch.tensor(
            [[[1.0, 0.0]], [[1.0, 0.0]], [[0.0, 1.0]]], dtype=torch.float32
        )
        key = torch.tensor([[[1.0, 0.0]], [[0.0, 1.0]]], dtype=torch.float32)
        value = torch.tensor([[[2.0, 0.0]], [[0.0, 4.0]]], dtype=torch.float32)
        indices = torch.tensor([[0], [0], [1]], dtype=torch.int32)
        output = sparse_attention_torch(
            query,
            key,
            value,
            indices,
            cu_seqlens_q=torch.tensor([0, 2, 3], dtype=torch.int32),
            cu_seqlens_k=torch.tensor([0, 2, 2], dtype=torch.int32),
            phase="prefill",
        )
        self.assertEqual(tuple(output.shape), (3, 1, 2))
        self.assertAlmostEqual(float(output[2, 0, 1]), 4.0)

    @unittest.skipIf(torch is None, "torch is only available inside the runtime image")
    def test_torch_reference_rejects_bad_prefill_terminal(self):
        from kernels.sm121.torch_reference import sparse_attention_torch

        query = torch.zeros((3, 1, 2), dtype=torch.float32)
        key = torch.zeros((2, 1, 2), dtype=torch.float32)
        indices = torch.zeros((3, 1), dtype=torch.int32)
        with self.assertRaises(ValueError):
            sparse_attention_torch(
                query,
                key,
                key,
                indices,
                cu_seqlens_q=torch.tensor([0, 2, 2], dtype=torch.int32),
                phase="prefill",
            )


if __name__ == "__main__":
    unittest.main()
