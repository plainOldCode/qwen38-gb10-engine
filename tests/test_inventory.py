from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from vendor.inventory import inventory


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


if __name__ == "__main__":
    unittest.main()
