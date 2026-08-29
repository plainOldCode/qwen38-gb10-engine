from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from vendor.inventory import inventory
from vendor.capture_manifest import (
    _image_source_probe_command,
    _image_source_compare,
    _parse_image_source_probe,
    _remote_runtime_compare,
)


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

    def test_image_source_probe_is_read_only_and_strictly_parsed(self):
        command = _image_source_probe_command("q38:test")
        self.assertEqual(command[:6], ["docker", "run", "--rm", "--entrypoint", "python3", "q38:test"])
        self.assertEqual(command[6], "-c")
        self.assertIn("/opt/q38-engine", command[7])
        digest = "a" * 64
        self.assertEqual(
            _parse_image_source_probe("noise\n" + '{"inventory_sha256":"' + digest + '","file_count":3}\n'),
            {"inventory_sha256": digest, "file_count": 3},
        )
        self.assertIsNone(_parse_image_source_probe('{"inventory_sha256":"bad","file_count":3}'))

    def test_image_source_compare_requires_matching_head_and_worker_payloads(self):
        digest = "b" * 64
        head_output = '{"inventory_sha256":"' + digest + '","file_count":9}\n'
        worker_output = head_output

        def fake_run(command, **kwargs):
            class Completed:
                returncode = 0
                stdout = head_output if command[0] == "docker" else worker_output
                stderr = ""

            return Completed()

        with patch("vendor.capture_manifest.subprocess.run", side_effect=fake_run):
            result = _image_source_compare(image_name="q38:test", worker_ssh="gx10-02@worker")
        self.assertEqual(result["status"], "equal")
        self.assertTrue(result["passed"])

    def test_image_source_compare_fails_closed_on_worker_mismatch(self):
        digest = "c" * 64

        def fake_run(command, **kwargs):
            class Completed:
                returncode = 0
                stdout = '{"inventory_sha256":"' + (digest if command[0] == "docker" else "d" * 64) + '","file_count":9}\n'
                stderr = ""

            return Completed()

        with patch("vendor.capture_manifest.subprocess.run", side_effect=fake_run):
            result = _image_source_compare(image_name="q38:test", worker_ssh="gx10-02@worker")
        self.assertEqual(result["status"], "mismatch")
        self.assertFalse(result["passed"])


if __name__ == "__main__":
    unittest.main()
