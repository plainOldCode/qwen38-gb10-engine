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
        observation = canary.observe("r1", [42, 0, 7], metadata={"graph_bucket": 4})
        self.assertTrue(observation.corrupted)
        self.assertEqual(observation.first_zero_index, 1)
        self.assertEqual(canary.detections, 1)
        self.assertEqual(seen[0].request_id, "r1")

    def test_artifact_is_atomic_and_redacted(self):
        canary = RawTokenCanary()
        payload = observation_payload(canary.observe("r1", [0]))
        with tempfile.TemporaryDirectory() as directory:
            path = write_artifact(Path(directory), "evidence.json", {"api_key": "secret", "observation": payload})
            text = path.read_text(encoding="utf-8")
            self.assertIn("<redacted>", text)
            self.assertNotIn("secret", text)
            self.assertIn("\"token_ids\": [\n        0\n      ]", text)


if __name__ == "__main__":
    unittest.main()
