from __future__ import annotations

import unittest

from evals.bang_loop_repro import LIFECYCLE_VARIANTS
from evals.lifecycle_matrix import CASE_ACTIONS, manifest


class LifecycleMatrixTests(unittest.TestCase):
    def test_all_plan_variants_have_an_action_contract(self):
        self.assertEqual(len(LIFECYCLE_VARIANTS), 10)
        self.assertEqual(set(LIFECYCLE_VARIANTS), set(CASE_ACTIONS))
        self.assertEqual(len(manifest(base_url="http://localhost:8888", model="qwen", cycles=1)["variants"]), 10)

    def test_flush_case_is_explicitly_destructive(self):
        self.assertIn("flush", CASE_ACTIONS["cache-eviction"]["controls"])


if __name__ == "__main__":
    unittest.main()
