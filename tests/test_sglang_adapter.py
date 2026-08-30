from __future__ import annotations

import unittest
from array import array

from runtime.sglang_adapter import Q38SGLangAdapter


class _FakeReq:
    def __init__(self, rid: str = "r1"):
        self.rid = rid
        self.origin_input_ids = array("q", [11, 12, 13])
        self.finished_reason = None
        self.skip_radix_cache_insert = False

    def set_finish_with_abort(self, message: str):
        self.finished_reason = message


class SGLangAdapterTests(unittest.TestCase):
    def test_generated_ids_are_guarded_before_append(self):
        adapter = Q38SGLangAdapter(state_capacity=1)
        req = _FakeReq()
        result = adapter.observe(req, [5, 6], phase="decode", live_batch_size=1)
        self.assertFalse(result.corrupted)
        self.assertIsNone(req.finished_reason)
        adapter.finish(req)

    def test_zero_marks_request_abort_and_non_cacheable(self):
        adapter = Q38SGLangAdapter(state_capacity=1)
        req = _FakeReq()
        result = adapter.observe(req, [5, 0, 0, 0, 6], phase="decode", live_batch_size=1)
        self.assertTrue(result.corrupted)
        self.assertEqual(result.zero_positions, (1, 2, 3))
        self.assertEqual(result.anomaly_positions, (1, 2, 3))
        self.assertIsNotNone(req.finished_reason)
        self.assertTrue(req.skip_radix_cache_insert)
        adapter.finish(req)

    def test_single_exclamation_is_not_aborted(self):
        adapter = Q38SGLangAdapter(state_capacity=1)
        req = _FakeReq()
        result = adapter.observe(req, [5, 0, 6], phase="decode", live_batch_size=1)
        self.assertFalse(result.corrupted)
        self.assertEqual(result.zero_positions, (1,))
        self.assertEqual(result.anomaly_positions, ())
        self.assertIsNone(req.finished_reason)

    def test_state_slot_is_released_after_normal_completion(self):
        adapter = Q38SGLangAdapter(state_capacity=1)
        first = _FakeReq("r1")
        adapter.observe(first, [7], phase="prefill", live_batch_size=1)
        adapter.finish(first)
        second = _FakeReq("r2")
        result = adapter.observe(second, [8], phase="prefill", live_batch_size=1)
        self.assertFalse(result.corrupted)
        adapter.finish(second)

    def test_speculative_state_hooks_stage_and_commit_incrementally(self):
        adapter = Q38SGLangAdapter(state_capacity=1)
        req = _FakeReq()
        req.output_ids = array("q")
        self.assertTrue(adapter.speculative_draft_stage([req], [[7, 8, 9]], step=3))
        self.assertTrue(
            adapter.speculative_target_verify(
                [req],
                [[7, 8, 9]],
                [2],
                drafted_tokens=3,
            )
        )
        self.assertEqual(adapter.hook.snapshot()["state"]["occupancy"]["committed"], 1)
        # A request remains the owner for the next NEXTN round; no reacquire is
        # needed when SGLang keeps the same Req alive.
        self.assertTrue(adapter.speculative_draft_stage([req], [[10, 11, 12]], step=4))
        adapter.abort(req)

    def test_speculative_state_hook_uses_bounded_list_metadata(self):
        adapter = Q38SGLangAdapter(state_capacity=1)
        req = _FakeReq()
        self.assertTrue(adapter.speculative_draft_stage([req], [4, 5, 6], step=1))
        self.assertTrue(
            adapter.speculative_target_verify(
                [req],
                [4, 5, 6],
                [1],
                drafted_tokens=3,
            )
        )
        adapter.finish(req)

    def test_target_commit_accepts_provider_append_order(self):
        adapter = Q38SGLangAdapter(state_capacity=1)
        req = _FakeReq()
        req.output_ids = array("q")
        self.assertTrue(adapter.speculative_draft_stage([req], [[4, 5, 6]], step=1))
        req.output_ids.extend([4, 5, 6])
        self.assertTrue(
            adapter.speculative_target_verify(
                [req],
                [4, 5, 6],
                [3],
                drafted_tokens=3,
                output_already_appended=True,
            )
        )
        self.assertEqual(adapter.hook.snapshot()["state"]["occupancy"]["committed"], 1)
        adapter.finish(req)

    def test_disabled_guard_does_not_mutate_request(self):
        adapter = Q38SGLangAdapter(state_capacity=1, enabled=False)
        req = _FakeReq()
        result = adapter.observe(req, [0], phase="decode", live_batch_size=1)
        self.assertFalse(result.corrupted)
        self.assertIsNone(req.finished_reason)


if __name__ == "__main__":
    unittest.main()
