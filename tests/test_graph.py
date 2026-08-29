from __future__ import annotations

import unittest

from engine.q38_gb10.graph import GraphMetadataMismatch, GraphMetadataStore


class GraphTests(unittest.TestCase):
    def test_metadata_is_padded_to_capture_bucket(self):
        store = GraphMetadataStore()
        metadata = store.publish(
            capture_bucket=4,
            live_batch_size=2,
            state_epoch=7,
            request_slots=[3, 4],
            qsa_cu_seqlens=[0, 1, 2],
            positions=[100, 101],
        )
        self.assertEqual(metadata.request_slots, (3, 4, -1, -1))
        self.assertEqual(metadata.qsa_cu_seqlens, (0, 1, 2, -1, -1))
        self.assertEqual(metadata.positions, (100, 101, -1, -1))
        self.assertEqual(metadata.header["live_batch_size"], 2)
        self.assertEqual(metadata.device_payload()["target_commit_lengths"], (-1, -1, -1, -1))
        replay = store.check_replay(capture_bucket=4, expected_state_epoch=7, metadata_version=metadata.metadata_version)
        self.assertEqual(replay, metadata)

    def test_qsa_padding_and_boundaries_fail_closed(self):
        store = GraphMetadataStore()
        with self.assertRaises(GraphMetadataMismatch):
            store.publish(capture_bucket=2, live_batch_size=1, state_epoch=0, qsa_cu_seqlens=[1, 2])
        with self.assertRaises(GraphMetadataMismatch):
            store.publish(capture_bucket=2, live_batch_size=1, state_epoch=0, qsa_cu_seqlens=[0, 1, 2])

    def test_invalid_publish_is_transactional(self):
        store = GraphMetadataStore()
        first = store.publish(capture_bucket=2, live_batch_size=1, state_epoch=1, request_slots=[0])
        with self.assertRaises(GraphMetadataMismatch):
            store.publish(capture_bucket=2, live_batch_size=3, state_epoch=2, request_slots=[0, 1, 2])
        self.assertEqual(store.current(), first)
        self.assertEqual(store.fallback_count(), 0)

    def test_epoch_mismatch_forces_fallback(self):
        store = GraphMetadataStore()
        metadata = store.publish(capture_bucket=2, live_batch_size=1, state_epoch=1)
        with self.assertRaises(GraphMetadataMismatch):
            store.check_replay(capture_bucket=2, expected_state_epoch=2, metadata_version=metadata.metadata_version)
        self.assertEqual(store.fallback_count(), 1)

    def test_live_rows_cannot_use_padding_sentinel(self):
        store = GraphMetadataStore()
        with self.assertRaises(GraphMetadataMismatch):
            store.publish(capture_bucket=2, live_batch_size=1, state_epoch=1, request_slots=[-1])
        with self.assertRaises(GraphMetadataMismatch):
            store.publish(capture_bucket=2, live_batch_size=1, state_epoch=1, qsa_cu_seqlens=[-1, 1])

    def test_integer_metadata_is_not_implicitly_coerced(self):
        store = GraphMetadataStore()
        with self.assertRaises(GraphMetadataMismatch):
            store.publish(capture_bucket=2, live_batch_size=1, state_epoch=1, request_slots=[True])
        with self.assertRaises(GraphMetadataMismatch):
            store.publish(capture_bucket=2, live_batch_size=1, state_epoch=1, positions=[1.5])


if __name__ == "__main__":
    unittest.main()
