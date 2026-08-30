from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from engine.q38_gb10.canary import RawTokenCanary
from engine.q38_gb10.evidence import observation_payload, write_artifact


class CanaryTests(unittest.TestCase):
    def test_token_zero_is_seen_before_parser(self):
        seen = []
        canary = RawTokenCanary(on_detection=seen.append)
        observation = canary.observe("r1", [42, 0, 0, 0, 7], metadata={"graph_bucket": 4})
        self.assertTrue(observation.corrupted)
        self.assertEqual(observation.first_zero_index, 1)
        self.assertEqual(observation.first_anomaly_index, 1)
        self.assertEqual(observation.zero_run_lengths, (3,))
        self.assertEqual(canary.detections, 1)
        self.assertEqual(seen[0].request_id, "r1")

    def test_single_exclamation_token_is_observed_but_not_corrupt(self):
        canary = RawTokenCanary()
        observation = canary.observe("r1", [42, 0, 7])
        self.assertFalse(observation.corrupted)
        self.assertTrue(observation.has_zero_token)
        self.assertEqual(observation.zero_positions, (1,))
        self.assertEqual(observation.zero_run_lengths, (1,))
        self.assertEqual(canary.zero_observations, 1)
        self.assertEqual(canary.detections, 0)

    def test_artifact_is_atomic_and_redacted(self):
        canary = RawTokenCanary()
        payload = observation_payload(canary.observe("r1", [0]))
        with tempfile.TemporaryDirectory() as directory:
            path = write_artifact(Path(directory), "evidence.json", {"api_key": "secret", "observation": payload})
            text = path.read_text(encoding="utf-8")
            self.assertIn("<redacted>", text)
            self.assertNotIn("secret", text)
            self.assertIn("\"token_ids\": [\n        0\n      ]", text)

    def test_prompt_zero_is_ignored_when_generated_only(self):
        canary = RawTokenCanary()
        observation = canary.observe("r1", [0, 5, 6], prompt_length=1)
        self.assertFalse(observation.corrupted)
        self.assertEqual(observation.token_ids, (5, 6))
        self.assertEqual(observation.metadata["prompt_length"], 1)

    def test_malformed_token_ids_fail_closed(self):
        canary = RawTokenCanary()
        with self.assertRaises(ValueError):
            canary.observe("r1", [True, 2])
        with self.assertRaises(ValueError):
            canary.observe("r1", [-1])

    def test_zero_run_threshold_is_configurable(self):
        canary = RawTokenCanary(zero_run_threshold=2)
        self.assertFalse(canary.observe("r1", [0]).corrupted)
        self.assertTrue(canary.observe("r2", [0, 0]).corrupted)
        with self.assertRaises(ValueError):
            RawTokenCanary(zero_run_threshold=0)

    def test_zero_run_crosses_callback_boundaries(self):
        seen = []
        canary = RawTokenCanary(on_detection=seen.append)
        self.assertFalse(canary.observe("r1", [0]).corrupted)
        self.assertFalse(canary.observe("r1", [0]).corrupted)
        final = canary.observe("r1", [0])
        self.assertTrue(final.corrupted)
        self.assertEqual(final.zero_positions, (0,))
        self.assertEqual(final.anomaly_positions, (0,))
        self.assertEqual(final.metadata["prior_zero_run_length"], 2)
        self.assertEqual(len(seen), 1)

    def test_reset_prevents_reused_request_id_from_inheriting_run(self):
        canary = RawTokenCanary()
        canary.observe("r1", [0])
        canary.observe("r1", [0])
        canary.reset("r1")
        self.assertFalse(canary.observe("r1", [0]).corrupted)


if __name__ == "__main__":
    unittest.main()
