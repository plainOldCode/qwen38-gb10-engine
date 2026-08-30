from __future__ import annotations

import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

from evals.bang_loop_repro import (
    _EXACT_WORKLOAD_CACHE,
    _TOKENIZER_CACHE,
    Workload,
    _extract_token_ids,
    _fit_repeated_unit,
    _rendered_prompt_token_count,
    _response_evidence,
    _response_token_count_exact,
    run,
    workload_manifest,
)


class ReproTests(unittest.TestCase):
    def tearDown(self):
        # Tests below install a synthetic tokenizer through the same cache the
        # live exact-count path uses.  Never let that fixture leak into a later
        # test or a caller importing this module in-process.
        _TOKENIZER_CACHE.clear()
        _EXACT_WORKLOAD_CACHE.clear()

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
        self.assertEqual(_extract_token_ids({"meta_info": {"output_ids": [True, 8]}}), [])

    def test_response_evidence_is_bounded_and_keeps_raw_boundary_fields(self):
        payload = {
            "choices": [{"finish_reason": "stop", "logprobs": {"content": [{"token_id": i} for i in range(100)]}}],
            "meta_info": {"prompt_tokens": 4, "output_ids": [5, 6]},
        }
        evidence = _response_evidence(payload)
        self.assertEqual(len(evidence["logprobs"]["content"]), 64)
        self.assertEqual(evidence["meta_info"]["output_ids"], [5, 6])

    def test_response_token_count_requires_provider_and_raw_id_parity(self):
        self.assertTrue(_response_token_count_exact({"token_ids": [4, 5], "completion_tokens": 2}))
        self.assertFalse(_response_token_count_exact({"token_ids": [4], "completion_tokens": 2}))
        self.assertFalse(_response_token_count_exact({"token_ids": [4, 5]}))

    def test_repeated_unit_fitter_is_an_at_or_below_bound(self):
        with patch.dict("os.environ", {"Q38_TOKENIZER_PATH": "synthetic"}, clear=False):
            fitted = _fit_repeated_unit(
                prefix="",
                unit="x",
                suffix="",
                target_tokens=10,
                count_candidate=lambda value: (len(value), True),
            )
        self.assertEqual(fitted, "x" * 10)

    def test_rendered_counter_includes_qwen_template_options(self):
        class FakeTokenizer:
            def __init__(self):
                self.calls = []

            def apply_chat_template(self, messages, **kwargs):
                self.calls.append((messages, kwargs))
                return messages[0]["content"] + messages[1]["content"] + ("T" if kwargs.get("tools") else "")

            def encode(self, text, *, add_special_tokens):
                self.assert_add_special_tokens = add_special_tokens
                return list(text)

        tokenizer = FakeTokenizer()
        with patch.dict("os.environ", {"Q38_TOKENIZER_PATH": "synthetic"}, clear=False):
            _TOKENIZER_CACHE["synthetic"] = tokenizer
            count, exact = _rendered_prompt_token_count("abc", thinking=True, tools=True)
        self.assertTrue(exact)
        self.assertEqual(count, len("You are a correctness test client.abcT"))
        self.assertEqual(tokenizer.calls[0][1]["enable_thinking"], True)
        self.assertEqual(tokenizer.calls[0][1]["preserve_thinking"], True)
        self.assertEqual(tokenizer.calls[0][1]["add_generation_prompt"], True)
        self.assertEqual(tokenizer.calls[0][1]["tools"][0]["function"]["name"], "lookup_release_note")

    def test_exact_manifest_reports_rendered_budget_not_raw_content(self):
        class FakeTokenizer:
            def apply_chat_template(self, messages, **kwargs):
                # The fixed frame is intentionally large enough to make a raw
                # content-only count disagree with the rendered request.
                frame = "F" * (40 if kwargs.get("tools") else 20)
                return frame + messages[1]["content"]

            def encode(self, text, *, add_special_tokens):
                return list(text)

        with patch.dict("os.environ", {"Q38_TOKENIZER_PATH": "synthetic"}, clear=False):
            _TOKENIZER_CACHE["synthetic"] = FakeTokenizer()
            manifest = workload_manifest(
                Workload(context_target=1_200, fresh_tail_target=200, output_tokens=1, cycles=1)
            )
        self.assertTrue(manifest["token_count_exact"])
        self.assertEqual(manifest["prompt_token_source"], "rendered-chat-template")
        self.assertTrue(manifest["prompt_budget_ok"])
        self.assertLessEqual(manifest["cached_prompt_tokens"], manifest["fitted_prompt_budget"])
        self.assertLessEqual(manifest["fresh_prompt_tokens"], manifest["fitted_prompt_budget"])
        self.assertGreater(manifest["cached_prompt_tokens"], manifest["cached_user_content_tokens"])

    def test_completion_count_falls_back_to_sglang_meta_info(self):
        from evals.bang_loop_repro import _completion_tokens

        self.assertEqual(_completion_tokens({"meta_info": {"completion_tokens": 3}}), 3)
        self.assertEqual(_completion_tokens({"usage": {"completion_tokens": 2}, "meta_info": {"completion_tokens": 3}}), 2)
        self.assertIsNone(_completion_tokens({"meta_info": {"completion_tokens": True}}))

    def test_fresh_tail_zero_does_not_add_a_hidden_tail(self):
        workload = Workload(context_target=8, fresh_tail_target=0)
        cached = workload.prompt(cycle=3, fresh=False)
        fresh = workload.prompt(cycle=3, fresh=True)
        self.assertEqual(fresh.replace("member=fresh", "member=cached"), cached)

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
                return {"token_ids": [0, 0, 0], "completion_tokens": 3, "elapsed_s": 0.01}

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
