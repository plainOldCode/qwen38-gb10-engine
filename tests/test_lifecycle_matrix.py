from __future__ import annotations

import unittest

from evals.bang_loop_repro import LIFECYCLE_VARIANTS
from evals.lifecycle_matrix import CASE_ACTIONS, _controls_succeeded, _recovery_succeeded, manifest


class LifecycleMatrixTests(unittest.TestCase):
    def test_all_plan_variants_have_an_action_contract(self):
        self.assertEqual(len(LIFECYCLE_VARIANTS), 10)
        self.assertEqual(set(LIFECYCLE_VARIANTS), set(CASE_ACTIONS))
        self.assertEqual(len(manifest(base_url="http://localhost:8888", model="qwen", cycles=1)["variants"]), 10)

    def test_flush_case_is_explicitly_destructive(self):
        self.assertIn("flush", CASE_ACTIONS["cache-eviction"]["controls"])

    def test_control_results_are_fail_closed(self):
        self.assertTrue(_controls_succeeded([{"http_status": 200}, {"http_status": 204}]))
        self.assertFalse(_controls_succeeded([]))
        self.assertFalse(_controls_succeeded([{"http_status": 500}]))

    def test_recovery_requires_post_control_health(self):
        base = {
            "control_results": [{"http_status": 200}],
            "health": {"healthy": True},
        }
        self.assertTrue(_recovery_succeeded(base, probe_completed=True))
        crashed = {**base, "health": {"healthy": False, "available": False}}
        self.assertFalse(_recovery_succeeded(crashed, probe_completed=True))
        self.assertFalse(_recovery_succeeded(base, probe_completed=False))


if __name__ == "__main__":
    unittest.main()
