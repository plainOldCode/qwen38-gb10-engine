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

    def test_disabled_guard_does_not_mutate_request(self):
        adapter = Q38SGLangAdapter(state_capacity=1, enabled=False)
        req = _FakeReq()
        result = adapter.observe(req, [0], phase="decode", live_batch_size=1)
        self.assertFalse(result.corrupted)
        self.assertIsNone(req.finished_reason)


if __name__ == "__main__":
    unittest.main()
