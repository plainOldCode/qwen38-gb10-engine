from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from engine.q38_gb10.cache import CacheRoot, delta, postcondition, snapshot


class CacheTests(unittest.TestCase):
    def test_snapshot_and_postcondition_track_new_compiler_entries(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "triton"
            before = snapshot([CacheRoot("triton", root)])
            root.mkdir()
            (root / "kernel.ptx").write_bytes(b"x" * 4)
            after = snapshot([CacheRoot("triton", root)])
            self.assertEqual(delta(before, after)["triton"]["files_added"], 1)
            result = postcondition(before, after, required_roots=["triton"])
            self.assertTrue(result["passed"])
            strict = postcondition(before, after, allow_new_entries=False)
            self.assertFalse(strict["passed"])
            self.assertIn("triton/kernel.ptx", strict["unexpected_new_entries"])
            allowed = postcondition(
                before,
                after,
                allow_new_entries=False,
                expected_new_entries=["triton/kernel.ptx"],
            )
            self.assertTrue(allowed["passed"])
            changed = root / "kernel.ptx"
            changed.write_bytes(b"y" * 4)
            after_change = snapshot([CacheRoot("triton", root)])
            changed_result = postcondition(after, after_change, allow_new_entries=False)
            self.assertIn("triton/kernel.ptx", changed_result["changed_entries"])

    def test_remote_snapshot_symbol_is_available(self):
        from engine.q38_gb10.cache import snapshot_remote
        self.assertTrue(callable(snapshot_remote))


if __name__ == "__main__":
    unittest.main()
