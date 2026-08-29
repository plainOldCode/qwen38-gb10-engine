from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from vendor.inventory import inventory
from vendor.capture_manifest import _remote_runtime_compare


class InventoryTests(unittest.TestCase):
    def test_inventory_hashes_files_and_lists_git_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "module.py").write_text("print(1)\n", encoding="utf-8")
            result = inventory(root)
            self.assertEqual(result["file_count"], 1)
            self.assertEqual(result["files"][0]["path"], "module.py")
            self.assertEqual(len(result["files"][0]["sha256"]), 64)
            self.assertEqual(len(result["inventory_sha256"]), 64)

    def test_remote_runtime_compare_without_worker_is_explicit(self):
        result = _remote_runtime_compare(
            head_image={"Id": "sha256:head"},
            image_name="q38:test",
            worker_ssh=None,
            head_nccl=Path("/does/not/exist"),
            worker_nccl="/worker/libnccl.so.2.30.7",
        )
        self.assertEqual(result["status"], "not-provided")
        self.assertFalse(result["passed"])


if __name__ == "__main__":
    unittest.main()
