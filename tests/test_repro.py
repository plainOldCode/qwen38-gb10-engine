from __future__ import annotations

import unittest
import tempfile
from pathlib import Path

from evals.bang_loop_repro import Workload, _extract_token_ids, _response_evidence, run, workload_manifest


class ReproTests(unittest.TestCase):
    def test_manifest_describes_prefix_extension(self):
        manifest = workload_manifest(Workload(context_target=100, fresh_tail_target=20, cycles=2))
        self.assertEqual(manifest["expected_sequence"], ["C1", "C2", "C1"])
        self.assertGreater(manifest["fresh_prompt_tokens"], manifest["cached_prompt_tokens"])
        self.assertEqual(manifest["cycles"], 2)
        self.assertEqual(manifest["transport"], "raw-token-probe-nonstream")

    def test_sglang_response_token_ids_are_extracted(self):
        payload = {"choices": [{"token_ids": [4, 0], "meta_info": {"output_ids": [4, 0]}}]}
        self.assertEqual(_extract_token_ids(payload), [4, 0])
        self.assertEqual(_extract_token_ids({"meta_info": {"output_ids": [9, 8]}}), [9, 8])

    def test_response_evidence_is_bounded_and_keeps_raw_boundary_fields(self):
        payload = {
            "choices": [{"finish_reason": "stop", "logprobs": {"content": [{"token_id": i} for i in range(100)]}}],
            "meta_info": {"prompt_tokens": 4, "output_ids": [5, 6]},
        }
        evidence = _response_evidence(payload)
        self.assertEqual(len(evidence["logprobs"]["content"]), 64)
        self.assertEqual(evidence["meta_info"]["output_ids"], [5, 6])

    def test_run_does_not_pass_when_raw_ids_are_unobservable(self):
        class FakeClient:
            def complete(self, messages, *, thinking, tools, max_tokens):
                return {"token_ids": [], "completion_tokens": 1, "elapsed_s": 0.01}

        with tempfile.TemporaryDirectory() as directory:
            result = run(
                Workload(context_target=8, fresh_tail_target=2, output_tokens=1, cycles=1),
                client=FakeClient(),
                output_dir=Path(directory),
            )
        self.assertEqual(result, 2)

    def test_early_divergence_writes_completed_cycle_count(self):
        class FakeClient:
            def complete(self, messages, *, thinking, tools, max_tokens):
                return {"token_ids": [0], "completion_tokens": 1, "elapsed_s": 0.01}

        with tempfile.TemporaryDirectory() as directory:
            result = run(
                Workload(context_target=8, fresh_tail_target=2, output_tokens=1, cycles=3),
                client=FakeClient(),
                output_dir=Path(directory),
            )
            self.assertEqual(result, 1)
            summaries = list(Path(directory).glob("**/bang-001-summary.json"))
            self.assertEqual(len(summaries), 1)
            import json
            payload = json.loads(summaries[0].read_text(encoding="utf-8"))["payload"]
            self.assertEqual(payload["completed_cycles"], 0)


if __name__ == "__main__":
    unittest.main()
