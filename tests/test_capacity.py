from __future__ import annotations

import unittest

from engine.q38_gb10.capacity import parse_capacity_text, paired_capacity_report


class CapacityTests(unittest.TestCase):
    def test_allocator_cap_is_separate_from_configured_ceiling(self):
        observation = parse_capacity_text(
            "ServerArgs(max_running_requests=28)\n"
            "max_running_requests is capped to 8 by the mamba state cache "
            "(max_mamba_cache_size=32, 4 state slots per request)"
        )
        self.assertEqual(observation.configured_request_ceiling, 28)
        self.assertEqual(observation.effective_state_slot_capacity, 8)
        self.assertEqual(observation.source, "allocator-cap")

    def test_cache_and_slots_can_derive_effective_capacity(self):
        observation = parse_capacity_text(
            "ServerArgs(max_running_requests=28)\n"
            "Mamba Cache is allocated. max_mamba_cache_size: 35\n"
            "5 state slots per request"
        )
        self.assertEqual(observation.effective_state_slot_capacity, 7)
        self.assertEqual(observation.source, "derived-cache-slots")

    def test_paired_report_rejects_mismatch_and_insufficient_c6(self):
        head = "ServerArgs(max_running_requests=28)\nmax_running_requests is capped to 5 by the mamba state cache"
        worker = "ServerArgs(max_running_requests=28)\nmax_running_requests is capped to 5 by the mamba state cache"
        report = paired_capacity_report(head, worker)
        self.assertEqual(report["status"], "fail")
        names = {item["name"] for item in report["checks"] if not item["passed"]}
        self.assertIn("effective-state-capacity-supports-required-concurrency", names)

    def test_paired_report_rejects_effective_capacity_above_configured(self):
        text = "ServerArgs(max_running_requests=4)\nmax_running_requests is capped to 6 by the mamba state cache"
        report = paired_capacity_report(text, text, required_concurrency=4)
        self.assertEqual(report["status"], "fail")
        names = {item["name"] for item in report["checks"] if not item["passed"]}
        self.assertIn("effective-state-capacity-within-configured-ceiling", names)

    def test_missing_allocator_observation_fails_closed(self):
        report = paired_capacity_report("ServerArgs(max_running_requests=28)", "ServerArgs(max_running_requests=28)")
        self.assertEqual(report["status"], "fail")
        self.assertFalse(report["head"]["observed"])


if __name__ == "__main__":
    unittest.main()
