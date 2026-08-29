from __future__ import annotations

import unittest

from kernels.sm121.reference import QSAFixture, validate_qsa_metadata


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


if __name__ == "__main__":
    unittest.main()
