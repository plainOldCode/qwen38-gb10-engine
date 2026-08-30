from __future__ import annotations

import unittest

from engine.q38_gb10.errors import StateError
from engine.q38_gb10.state import (
    Lifecycle,
    RequestStateCoordinator,
    extend_prefix_fingerprint,
    prefix_fingerprint,
)


class StateTests(unittest.TestCase):
    def test_draft_is_not_visible_until_target_commit(self):
        coordinator = RequestStateCoordinator(1)
        handle = coordinator.acquire("r1", prefix="prefix", prefix_length=10)
        coordinator.stage_draft(handle, [10, 11, 12], step=3)
        coordinator.verify_target(handle, accepted_length=2)
        state = coordinator.commit(handle, prefix="prefix-extended")
        self.assertEqual(state.lifecycle, Lifecycle.COMMITTED)
        self.assertEqual(state.proposed_tokens, (10, 11))
        self.assertEqual(state.prefix_length, 12)
        self.assertEqual(coordinator.metrics()["commits"], 1)

    def test_committed_target_can_stage_the_next_speculative_round(self):
        coordinator = RequestStateCoordinator(1)
        handle = coordinator.acquire("r1", prefix=[1], prefix_length=1)
        coordinator.stage_draft(handle, [2], step=1)
        coordinator.verify_target(handle, accepted_length=1)
        coordinator.commit(handle, prefix=[1, 2], prefix_length=2)
        state = coordinator.stage_draft(handle, [3], step=2)
        self.assertEqual(state.lifecycle, Lifecycle.STAGED)
        self.assertEqual(state.speculative_step, 2)

    def test_duplicate_pending_draft_stage_is_idempotent(self):
        coordinator = RequestStateCoordinator(1)
        handle = coordinator.acquire("r1", prefix=[1], prefix_length=1)
        first = coordinator.stage_draft(handle, [2, 3], step=1)
        replay = coordinator.stage_draft(handle, [2, 3], step=1)
        self.assertEqual(replay, first)
        queued = coordinator.stage_draft(handle, [4, 5], step=1)
        self.assertEqual(queued.pending_drafts, ((1, (4, 5)),))

    def test_overlap_draft_queue_pairs_commits_in_fifo_order(self):
        coordinator = RequestStateCoordinator(1)
        handle = coordinator.acquire("r1", prefix=[1], prefix_length=1)
        coordinator.stage_draft(handle, [2, 3], step=1)
        coordinator.stage_draft(handle, [4, 5], step=1)
        coordinator.verify_target(handle, accepted_length=1)
        state = coordinator.commit(handle, prefix_extension=[2], prefix_length=2)
        self.assertEqual(state.lifecycle, Lifecycle.STAGED)
        self.assertEqual(state.proposed_tokens, (4, 5))
        coordinator.verify_target(handle, accepted_length=2)
        state = coordinator.commit(handle, prefix_extension=[4, 5], prefix_length=4)
        self.assertEqual(state.lifecycle, Lifecycle.COMMITTED)
        self.assertEqual(state.prefix_length, 4)

    def test_prefix_fingerprint_can_be_extended_without_rehashing_the_prefix(self):
        base = prefix_fingerprint([1, 2, 3])
        extended = prefix_fingerprint([1, 2, 3, 4, 5])
        self.assertEqual(extend_prefix_fingerprint(base, [4, 5]), extended)

    def test_commit_can_carry_uncommitted_prefill_ids_before_verified_suffix(self):
        coordinator = RequestStateCoordinator(1)
        handle = coordinator.acquire("r1", prefix=[1], prefix_length=1)
        coordinator.stage_draft(handle, [4, 5], step=1)
        coordinator.verify_target(handle, accepted_length=1)
        state = coordinator.commit(
            handle,
            prefix_extension=[2, 3, 4],
            prefix_length=4,
        )
        self.assertEqual(state.prefix_length, 4)
        self.assertEqual(state.proposed_tokens, (4,))

    def test_committed_lineage_can_be_restored_into_a_new_slot(self):
        coordinator = RequestStateCoordinator(1)
        first = coordinator.acquire("r1", prefix="prefix", prefix_length=10)
        coordinator.stage_draft(first, [10], step=1)
        coordinator.verify_target(first, accepted_length=1)
        committed = coordinator.commit(first, prefix="prefix-extended")
        lineage = coordinator.release(first)
        self.assertIsNotNone(lineage)
        second = coordinator.acquire(
            "r2",
            prefix="prefix-extended",
            prefix_length=11,
            retained_lineage=lineage,
        )
        restored = coordinator.restore(
            second,
            prefix="prefix-extended",
            prefix_length=committed.prefix_length,
            commit_epoch=committed.commit_epoch,
            state_epoch=committed.state_epoch,
        )
        self.assertEqual(restored.lifecycle, Lifecycle.ACTIVE)

    def test_stale_generation_cannot_touch_reused_slot(self):
        coordinator = RequestStateCoordinator(1)
        old = coordinator.acquire("old", prefix="a", prefix_length=1)
        coordinator.invalidate(old, reason="disconnect")
        coordinator.release(old)
        new = coordinator.acquire("new", prefix="b", prefix_length=1)
        self.assertNotEqual(old.slot_generation, new.slot_generation)
        with self.assertRaises(StateError):
            coordinator.stage_draft(old, [1], step=1)
        self.assertEqual(coordinator.metrics()["generation_mismatches"], 1)

    def test_quarantined_lineage_cannot_be_reacquired(self):
        coordinator = RequestStateCoordinator(1)
        handle = coordinator.acquire("r1", prefix="bad", prefix_length=1)
        fingerprint = prefix_fingerprint("bad")
        coordinator.quarantine(handle, reason="token-zero")
        coordinator.release(handle)
        self.assertIn(fingerprint, coordinator.quarantined_lineages())
        with self.assertRaises(StateError):
            coordinator.acquire("r2", prefix="bad", prefix_length=1)

    def test_capacity_is_explicit(self):
        coordinator = RequestStateCoordinator(1)
        coordinator.acquire("r1", prefix="a", prefix_length=1)
        with self.assertRaises(StateError):
            coordinator.acquire("r2", prefix="b", prefix_length=1)

    def test_commit_rejects_inconsistent_resulting_length(self):
        coordinator = RequestStateCoordinator(1)
        handle = coordinator.acquire("r1", prefix="a", prefix_length=1)
        coordinator.stage_draft(handle, [2, 3], step=1)
        coordinator.verify_target(handle, accepted_length=1)
        with self.assertRaises(StateError):
            coordinator.commit(handle, prefix="ab", prefix_length=99)

    def test_zero_acceptance_discards_draft_without_cache_commit(self):
        coordinator = RequestStateCoordinator(1)
        handle = coordinator.acquire("r1", prefix="a", prefix_length=1)
        coordinator.stage_draft(handle, [2, 3], step=1)
        coordinator.verify_target(handle, accepted_length=0)
        state = coordinator.reject_draft(handle)
        self.assertEqual(state.lifecycle, Lifecycle.ACTIVE)
        self.assertEqual(state.proposed_tokens, ())
        self.assertEqual(coordinator.metrics()["draft_rejections"], 1)

    def test_retained_lineage_requires_the_complete_stored_record(self):
        coordinator = RequestStateCoordinator(1)
        handle = coordinator.acquire("r1", prefix=[1], prefix_length=1)
        coordinator.stage_draft(handle, [2], step=1)
        coordinator.verify_target(handle, accepted_length=1)
        coordinator.commit(handle, prefix=[1, 2], prefix_length=2)
        lineage = coordinator.release(handle)
        self.assertIsNotNone(lineage)
        forged = type(lineage)(
            request_id=lineage.request_id,
            prefix_fingerprint=lineage.prefix_fingerprint,
            prefix_length=lineage.prefix_length,
            target_lineage="forged-target",
            draft_lineage=lineage.draft_lineage,
            commit_epoch=lineage.commit_epoch,
            state_epoch=lineage.state_epoch,
        )
        with self.assertRaises(StateError):
            coordinator.acquire("r2", prefix=[1, 2], prefix_length=2, retained_lineage=forged)

    def test_state_metadata_rejects_boolean_or_negative_dimensions(self):
        coordinator = RequestStateCoordinator(1)
        with self.assertRaises(StateError):
            coordinator.acquire("r1", prefix=[1], prefix_length=True)
        handle = coordinator.acquire("r1", prefix=[1], prefix_length=1)
        with self.assertRaises(StateError):
            coordinator.stage_draft(handle, [True], step=1)


if __name__ == "__main__":
    unittest.main()
