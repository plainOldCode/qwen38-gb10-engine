from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from scripts.warmup import WARMUP_MODES, request


class WarmupTests(unittest.TestCase):
    def test_mode_contract_covers_production_dimensions(self):
        self.assertEqual(WARMUP_MODES["nonthinking"], (False, False))
        self.assertEqual(WARMUP_MODES["thinking"], (True, False))
        self.assertEqual(WARMUP_MODES["thinking-tools"], (True, True))

    def test_request_includes_thinking_and_tool_contract(self):
        captured = {}

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return b'{"usage": {}}'

        def fake_urlopen(req, timeout):
            captured["body"] = json.loads(req.data.decode("utf-8"))
            captured["timeout"] = timeout
            return Response()

        with patch("scripts.warmup.urllib.request.urlopen", fake_urlopen):
            request(
                "http://localhost:8888/v1",
                "Qwen3.8-Flash-Next-NVFP4",
                "probe",
                api_key=None,
                max_tokens=8,
                thinking=True,
                tools=True,
                reasoning_effort="low",
            )

        body = captured["body"]
        self.assertTrue(body["enable_thinking"])
        self.assertTrue(body["chat_template_kwargs"]["preserve_thinking"])
        self.assertEqual(body["reasoning_effort"], "low")
        self.assertEqual(body["tools"][0]["function"]["name"], "lookup_release_note")
        self.assertEqual(body["tool_choice"]["function"]["name"], "lookup_release_note")

    def test_request_omits_optional_tool_and_effort_in_control(self):
        captured = {}

        class Response:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

            def read(self):
                return b'{}'

        def fake_urlopen(req, timeout):
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return Response()

        with patch("scripts.warmup.urllib.request.urlopen", fake_urlopen):
            request(
                "http://localhost:8888/v1",
                "model",
                "probe",
                api_key=None,
                max_tokens=8,
            )

        self.assertNotIn("tools", captured["body"])
        self.assertNotIn("reasoning_effort", captured["body"])
        self.assertFalse(captured["body"]["enable_thinking"])


if __name__ == "__main__":
    unittest.main()
