from __future__ import annotations

import unittest

from evals.bang_loop_repro import Workload, workload_manifest


class ReproTests(unittest.TestCase):
    def test_manifest_describes_prefix_extension(self):
        manifest = workload_manifest(Workload(context_target=100, fresh_tail_target=20, cycles=2))
        self.assertEqual(manifest["expected_sequence"], ["C1", "C2", "C1"])
        self.assertGreater(manifest["fresh_prompt_tokens"], manifest["cached_prompt_tokens"])
        self.assertEqual(manifest["cycles"], 2)


if __name__ == "__main__":
    unittest.main()
