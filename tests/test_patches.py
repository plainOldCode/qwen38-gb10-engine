from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path

from patches.queue import PatchSpec, apply_text_replacement


class PatchTests(unittest.TestCase):
    def test_replacement_is_atomic_and_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "module.py"
            target.write_text("before\n", encoding="utf-8")
            spec = PatchSpec(
                patch_id="000-test",
                kind="replace",
                target="module.py",
                expected_sha256=hashlib.sha256(b"before\n").hexdigest(),
                anchors=("before",),
                marker="# q38-engine:test",
                reason="unit test",
                profiles=("a0-oracle",),
                rollback="restore fixture",
            )
            first = apply_text_replacement(spec, root, before="before\n", after="# q38-engine:test\nafter\n")
            second = apply_text_replacement(spec, root, before="before\n", after="# q38-engine:test\nafter\n")
            self.assertEqual(first["status"], "applied")
            self.assertEqual(second["status"], "already-applied")
            self.assertEqual(target.read_text(encoding="utf-8"), "# q38-engine:test\nafter\n")


if __name__ == "__main__":
    unittest.main()
