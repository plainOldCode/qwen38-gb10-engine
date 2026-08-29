from __future__ import annotations

import unittest

from evals.tool_call_smoke import validate_tool_response


class ToolCallSmokeTests(unittest.TestCase):
    def test_exact_tool_call_is_required(self):
        payload = {
            "choices": [{
                "message": {
                    "tool_calls": [{"function": {"name": "lookup_release_note", "arguments": '{"component":"qwen38"}'}}]
                }
            }],
            "meta_info": {"output_ids": [4, 5]},
        }
        result = validate_tool_response(payload)
        self.assertTrue(result["exact_expected_call"])

    def test_wrong_arguments_fail(self):
        payload = {"choices": [{"message": {"tool_calls": [{"function": {"name": "lookup_release_note", "arguments": "{}"}}]}}]}
        self.assertFalse(validate_tool_response(payload)["exact_expected_call"])


if __name__ == "__main__":
    unittest.main()

