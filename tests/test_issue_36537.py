from __future__ import annotations

import unittest

from evals.issue_36537_regression import request_body, validate_response


class Issue36537RegressionTests(unittest.TestCase):
    def test_issue_shaped_thinking_request_is_explicit(self):
        body = request_body(
            "Qwen3.8-Flash-Next-NVFP4",
            thinking=True,
            max_tokens=256,
            reasoning_effort="low",
        )
        self.assertTrue(body["enable_thinking"])
        self.assertTrue(body["tools"])
        self.assertEqual(body["reasoning_effort"], "low")
        self.assertTrue(body["return_token_ids"])

    def test_nonthinking_control_omits_optional_effort(self):
        body = request_body(
            "Qwen3.8-Flash-Next-NVFP4",
            thinking=False,
            max_tokens=32,
            reasoning_effort=None,
        )
        self.assertFalse(body["enable_thinking"])
        self.assertNotIn("reasoning_effort", body)

    def test_repeated_zero_run_fails_before_parser(self):
        payload = {
            "choices": [{
                "message": {
                    "tool_calls": [{
                        "function": {
                            "name": "lookup_release_note",
                            "arguments": '{"component":"qwen38"}',
                        }
                    }]
                }
            }],
            "meta_info": {"output_ids": [0, 0, 0], "completion_tokens": 3},
        }
        result = validate_response(payload, mode="thinking-tools")
        self.assertEqual(result["status"], "fail")
        self.assertTrue(result["raw_token_zero"])

    def test_finite_exact_tool_response_passes(self):
        payload = {
            "choices": [{
                "message": {
                    "tool_calls": [{
                        "function": {
                            "name": "lookup_release_note",
                            "arguments": '{"component":"qwen38"}',
                        }
                    }]
                }
            }],
            "meta_info": {"output_ids": [4, 5], "completion_tokens": 2},
        }
        result = validate_response(payload, mode="thinking-tools")
        self.assertEqual(result["status"], "pass")
        self.assertTrue(result["token_count_exact"])


if __name__ == "__main__":
    unittest.main()
