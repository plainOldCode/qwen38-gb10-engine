from __future__ import annotations

import json
import unittest
from pathlib import Path


class UpstreamStatusTests(unittest.TestCase):
    def test_checkpoint_keeps_architecture_and_portability_separate(self):
        path = Path(__file__).resolve().parents[1] / "vendor" / "upstream-status.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        self.assertFalse(document["architecture_support"]["consumable_for_q38"])
        self.assertFalse(document["portability_proposal"]["consumable_for_q38"])
        self.assertTrue(document["portability_proposal"]["draft"])
        self.assertTrue(document["q38_consumption_policy"]["do_not_backport_blindly"])
        self.assertEqual(document["q38_consumption_policy"]["safe_profiles_until_graph_fix"], ["a0-oracle", "a1-nextn-eager"])

    def test_qualification_order_contains_native_soak_and_fixed_clock(self):
        path = Path(__file__).resolve().parents[1] / "vendor" / "upstream-status.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        order = document["q38_consumption_policy"]["qualification_order"]
        self.assertIn("native-262144-soak", order)
        self.assertIn("fixed-2000mhz-c1-c4-c6-throughput-and-tokens-per-joule", order)


if __name__ == "__main__":
    unittest.main()
