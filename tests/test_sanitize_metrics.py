from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from patches.sanitize_metrics import BEFORE, MARKER, apply


class MetricsSanitizerTests(unittest.TestCase):
    def test_transform_is_atomic_and_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "python/sglang/srt/observability/metrics_collector.py"
            target.parent.mkdir(parents=True)
            target.write_text(BEFORE, encoding="utf-8")
            import patches.sanitize_metrics as sanitizer

            old_digest = sanitizer.EXPECTED_SHA256
            sanitizer.EXPECTED_SHA256 = hashlib.sha256(BEFORE.encode()).hexdigest()
            try:
                first = apply(root)
                second = apply(root)
            finally:
                sanitizer.EXPECTED_SHA256 = old_digest
            self.assertEqual(first["status"], "applied")
            self.assertEqual(second["status"], "already-applied")
            content = target.read_text(encoding="utf-8")
            self.assertIn(MARKER, content)
            self.assertIn("isfinite", content)

    def test_digest_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "python/sglang/srt/observability/metrics_collector.py"
            target.parent.mkdir(parents=True)
            target.write_text(BEFORE + "# changed\n", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                apply(root)


if __name__ == "__main__":
    unittest.main()
