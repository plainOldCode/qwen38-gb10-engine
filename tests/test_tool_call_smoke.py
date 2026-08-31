from __future__ import annotations

import unittest
import json
from unittest.mock import patch

from evals.tool_call_smoke import run, validate_tool_response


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

    def test_issue_36537_reasoning_effort_is_explicit_and_optional(self):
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

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def read(self):
                return json.dumps(payload).encode("utf-8")

        requests = []

        def fake_urlopen(request, timeout):
            requests.append((request, timeout))
            return Response()

        with patch("evals.tool_call_smoke.urllib.request.urlopen", side_effect=fake_urlopen):
            result = run(
                "http://127.0.0.1:8888/v1",
                "Qwen3.8-Flash-Next-NVFP4",
                api_key=None,
                max_tokens=16,
                reasoning_effort="low",
            )
        body = json.loads(requests[0][0].data.decode("utf-8"))
        self.assertEqual(body["reasoning_effort"], "low")
        self.assertTrue(body["enable_thinking"])
        self.assertEqual(result["reasoning_effort"], "low")
        self.assertEqual(result["status"], "pass")

        with patch("evals.tool_call_smoke.urllib.request.urlopen", side_effect=fake_urlopen):
            result = run(
                "http://127.0.0.1:8888/v1",
                "Qwen3.8-Flash-Next-NVFP4",
                api_key=None,
                max_tokens=16,
                reasoning_effort=None,
            )
        body = json.loads(requests[-1][0].data.decode("utf-8"))
        self.assertNotIn("reasoning_effort", body)
        self.assertIsNone(result["reasoning_effort"])


if __name__ == "__main__":
    unittest.main()
