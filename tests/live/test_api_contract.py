"""Opt-in two-node API contract checks.

These tests are skipped by the repository unit suite.  Set ``Q38_LIVE_TEST=1``
and point ``Q38_BASE_URL`` at a reviewed endpoint before running them; they do
not pause, flush, abort, or restart a server.
"""

from __future__ import annotations

import json
import os
import urllib.request
import unittest


LIVE = os.environ.get("Q38_LIVE_TEST") == "1"


@unittest.skipUnless(LIVE, "set Q38_LIVE_TEST=1 to run live API checks")
class LiveApiContractTests(unittest.TestCase):
    base_url = os.environ.get("Q38_BASE_URL", "http://127.0.0.1:8888/v1").rstrip("/")
    model = os.environ.get("Q38_SERVED_MODEL_NAME", "Qwen3.8-Flash-Next-NVFP4")

    def _request(self, path: str, body: dict | None = None):
        data = json.dumps(body).encode("utf-8") if body is not None else None
        request = urllib.request.Request(self.base_url + path, data=data, method="POST" if data else "GET")
        request.add_header("Content-Type", "application/json")
        api_key = os.environ.get("Q38_API_KEY")
        if api_key:
            request.add_header("Authorization", f"Bearer {api_key}")
        return urllib.request.urlopen(request, timeout=30)

    def test_models_and_load_are_reachable(self):
        with self._request("/models") as response:
            self.assertEqual(response.status, 200)
            payload = json.loads(response.read().decode("utf-8"))
            self.assertTrue(payload.get("data"))
        root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        with self._request_root(root + "/get_load") as response:
            self.assertEqual(response.status, 200)

    def test_raw_token_debug_boundary_is_non_streaming(self):
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": "Reply with READY."}],
            "temperature": 0,
            "max_tokens": 4,
            "stream": False,
            "return_token_ids": True,
            "return_meta_info": True,
            "enable_thinking": False,
            "seed": 20260829,
        }
        with self._request("/chat/completions", body) as response:
            payload = json.loads(response.read().decode("utf-8"))
            choices = payload.get("choices", [])
            self.assertTrue(choices)
            token_ids = choices[0].get("token_ids") or choices[0].get("meta_info", {}).get("output_ids")
            self.assertIsInstance(token_ids, list)
            self.assertNotIn(0, token_ids)

    def _request_root(self, url: str):
        request = urllib.request.Request(url, method="GET")
        api_key = os.environ.get("Q38_API_KEY")
        if api_key:
            request.add_header("Authorization", f"Bearer {api_key}")
        return urllib.request.urlopen(request, timeout=10)

