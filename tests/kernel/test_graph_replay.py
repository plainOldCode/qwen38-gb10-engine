from __future__ import annotations

import unittest

from engine.q38_gb10.graph import GraphMetadataMismatch, GraphMetadataStore


class GraphReplayTests(unittest.TestCase):
    def test_grow_and_shrink_publish_new_epochs(self):
        store = GraphMetadataStore()
        grow = store.publish(capture_bucket=4, live_batch_size=4, state_epoch=1, request_slots=[0, 1, 2, 3])
        shrink = store.publish(capture_bucket=4, live_batch_size=1, state_epoch=2, request_slots=[0])
        self.assertGreater(shrink.metadata_version, grow.metadata_version)
        with self.assertRaises(GraphMetadataMismatch):
            store.check_replay(capture_bucket=4, expected_state_epoch=1, metadata_version=grow.metadata_version)
        self.assertEqual(store.check_replay(capture_bucket=4, expected_state_epoch=2, metadata_version=shrink.metadata_version), shrink)


if __name__ == "__main__":
    unittest.main()
