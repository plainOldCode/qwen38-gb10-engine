from __future__ import annotations

import unittest

from scripts.nccl_report import parse_container_report


class NcclReportTests(unittest.TestCase):
    def test_parser_distinguishes_public_torch_build_from_runtime_mapping(self):
        report = parse_container_report(
            "torch_nccl= (2, 29, 7)\n"
            "7f00 libnccl.so.2.30.7\n"
            "7f01 /nccl/libnccl.so.2.30.7\n"
        )
        self.assertTrue(report["runtime_version_observed"])
        self.assertIn("2.29.7", report["torch_cuda_nccl_versions"])
        self.assertEqual(len(report["mapped_libraries"]), 2)

    def test_parser_handles_missing_container(self):
        report = parse_container_report("")
        self.assertFalse(report["runtime_version_observed"])
        self.assertEqual(report["torch_cuda_nccl_versions"], [])


if __name__ == "__main__":
    unittest.main()

