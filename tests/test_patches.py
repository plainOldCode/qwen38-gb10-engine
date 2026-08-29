from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from patches.queue import PatchSpec, apply_text_replacement, apply_text_replacements, load_specs
from engine.q38_gb10.errors import PatchError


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

    def test_manifest_requires_immutable_input_digests(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.json"
            manifest.write_text(json.dumps({"queue": [{
                "id": "000-test", "kind": "assert", "target": "module.py",
                "expected_sha256": "", "anchors": [], "marker": "m",
            }]}), encoding="utf-8")
            with self.assertRaises(PatchError):
                load_specs(manifest)

    def test_multiple_replacements_share_one_postcondition(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "module.py"
            original = "header\nfirst\nsecond\n"
            updated = "header\n# q38-engine:aggregate\nfirst-new\nsecond-new\n"
            target.write_text(original, encoding="utf-8")
            spec = PatchSpec(
                patch_id="001-test",
                kind="replace",
                target="module.py",
                expected_sha256=hashlib.sha256(original.encode()).hexdigest(),
                post_sha256=hashlib.sha256(updated.encode()).hexdigest(),
                anchors=("first", "second"),
                marker="# q38-engine:aggregate",
                reason="unit test",
                profiles=("a0-oracle",),
                rollback="restore fixture",
            )
            replacements = (
                ("header\n", "header\n# q38-engine:aggregate\n"),
                ("first\n", "first-new\n"),
                ("second\n", "second-new\n"),
            )
            first = apply_text_replacements(spec, root, replacements=replacements)
            second = apply_text_replacements(spec, root, replacements=replacements)
            self.assertEqual(first["status"], "applied")
            self.assertEqual(second["status"], "already-applied")
            self.assertEqual(second["sha256"], spec.post_sha256)
            self.assertEqual(target.read_text(encoding="utf-8"), updated)


if __name__ == "__main__":
    unittest.main()
