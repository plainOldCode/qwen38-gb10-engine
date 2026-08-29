from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from engine.q38_gb10.artifacts import ArtifactBundle, redact_text
from engine.q38_gb10.evidence import nonfinite_paths


class ArtifactTests(unittest.TestCase):
    def test_bundle_redacts_credentials_and_writes_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = ArtifactBundle(directory, run_id="bang/001")
            bundle.add_command("probe", ["curl", "--api-key", "secret"], stdout="Authorization: Bearer secret\n")
            bundle.add_text("head.log", "api_key=secret\n", role="rank0")
            manifest = bundle.finalize()
            self.assertTrue(manifest.is_file())
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            text = "\n".join(path.read_text(encoding="utf-8") for path in manifest.parent.rglob("*") if path.is_file())
            self.assertNotIn("secret", text)
            self.assertIn("<redacted>", text)

    def test_redact_text_keeps_nonsecret_token_evidence(self):
        self.assertIn("token_ids=[0]", redact_text("token_ids=[0]"))
        self.assertIn("<redacted>", redact_text("--api-key secret"))

    def test_nonfinite_numeric_evidence_is_located(self):
        paths = nonfinite_paths({"usage": {"completion_tokens": float("nan")}, "logits": [float("inf")]})
        self.assertEqual(paths, ["usage.completion_tokens", "logits[0]"])


if __name__ == "__main__":
    unittest.main()
