from __future__ import annotations

import unittest

from kernels.sm121.reference import QSAFixture, validate_qsa_layout, validate_qsa_metadata


class QSAContractTests(unittest.TestCase):
    def test_tracking_and_page_boundaries_are_valid_metadata(self):
        for length in (63, 64, 65, 127, 128, 129, 255, 256, 257):
            validate_qsa_metadata(
                cu_seqlens=[0, 1],
                seq_lens=[length],
                selected_indices=[[length % 8]],
                kv_rows=8,
            )
        validate_qsa_metadata(
            cu_seqlens=[0, 2, 3],
            seq_lens=[64, 128],
            selected_indices=[[0], [1], [2]],
            kv_rows=8,
            query_rows=3,
        )

    def test_nonmonotonic_boundaries_fail_closed(self):
        with self.assertRaises(ValueError):
            validate_qsa_metadata(
                cu_seqlens=[0, 2, 1],
                seq_lens=[1, 1],
                selected_indices=[[0], [1]],
                kv_rows=2,
            )

    def test_phase_fixtures_cover_prefill_decode_and_verify(self):
        for phase in ("prefill", "decode", "verify"):
            fixture = QSAFixture(
                phase=phase,
                batch_size=2,
                query_rows=2,
                kv_rows=8,
                selected_k=4,
                cu_seqlens=(0, 1, 2),
            )
            self.assertIs(fixture.validate(), fixture)
        with self.assertRaises(ValueError):
            QSAFixture("unknown", 1, 1, 1, 1, (0, 1)).validate()

    def test_layout_contract_covers_page_tracking_alignment_and_kv_format(self):
        layout = validate_qsa_layout(
            context_length=128,
            page_size=64,
            tracking_interval=64,
            pointer_alignment_bytes=32,
            kv_format="fp8_e4m3",
            capture_bucket=4,
            live_batch_size=2,
        )
        self.assertTrue(layout["at_page_boundary"])
        self.assertTrue(layout["at_tracking_boundary"])
        with self.assertRaises(ValueError):
            validate_qsa_layout(context_length=129, pointer_alignment_bytes=8)
        with self.assertRaises(ValueError):
            validate_qsa_layout(context_length=129, kv_format="int4")

    def test_layout_and_metadata_do_not_coerce_booleans_or_floats(self):
        with self.assertRaises(ValueError):
            validate_qsa_layout(context_length=True)
        with self.assertRaises(ValueError):
            validate_qsa_metadata(
                cu_seqlens=[0, 1],
                seq_lens=[1],
                selected_indices=[[1.0]],
                kv_rows=2,
            )


if __name__ == "__main__":
    unittest.main()
