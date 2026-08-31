from __future__ import annotations

import unittest
import json
import tempfile
from pathlib import Path

from evals.soak import SOAK_TRAFFIC, Workload, _load_hardware_preflight_report, soak_manifest


class SoakTests(unittest.TestCase):
    def test_soak_manifest_declares_raw_token_and_clock_gates(self):
        manifest = soak_manifest(
            duration_seconds=10,
            concurrency=2,
            model="qwen",
            output_tokens=256,
            worker_ssh="worker",
        )
        self.assertEqual(manifest["clock_mhz"], 2000)
        self.assertEqual(manifest["worker_ssh"], "worker")
        self.assertEqual(manifest["output_tokens"], 256)
        self.assertEqual(manifest["request_timeout_seconds"], 1800.0)
        self.assertIn("return_token_ids", manifest["raw_token_transport"])
        self.assertEqual(len(manifest["traffic"]), 8)
        self.assertEqual(manifest["native_context_length"], 262_144)
        self.assertEqual(manifest["traffic"][0]["context_target"], 260_000)
        self.assertEqual([item["context_target"] for item in manifest["traffic"][-3:]], [40_000, 45_000, 50_000])

    def test_soak_manifest_records_when_preflight_is_external(self):
        manifest = soak_manifest(
            duration_seconds=10,
            concurrency=2,
            model="qwen",
            output_tokens=64,
            worker_ssh="worker",
            hardware_preflight_required=True,
        )
        self.assertTrue(manifest["hardware_preflight_required"])
        diagnostic = soak_manifest(
            duration_seconds=10,
            concurrency=2,
            model="qwen",
            output_tokens=64,
            worker_ssh="worker",
            hardware_preflight_required=False,
        )
        self.assertFalse(diagnostic["hardware_preflight_required"])

    def test_external_preflight_report_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "preflight.json"
            path.write_text(json.dumps({"passed": True}))
            self.assertEqual(_load_hardware_preflight_report(path), {"passed": True})
            path.write_text("not-json")
            report = _load_hardware_preflight_report(path)
            self.assertFalse(report["passed"])
            path.write_text(json.dumps(["not", "an", "object"]))
            report = _load_hardware_preflight_report(path)
            self.assertFalse(report["passed"])

    def test_failure_record_uses_manifest_name_not_workload_attribute(self):
        """The first live failure must remain auditable after serialization."""

        selected = SOAK_TRAFFIC[0]
        workload = Workload(
            context_target=int(selected["context_target"]),
            fresh_tail_target=int(selected["fresh_tail_target"]),
        )
        # Workload is request shaping; its display name is owned by the
        # manifest entry used by soak.main.
        self.assertFalse(hasattr(workload, "name"))
        self.assertEqual(str(selected["name"]), "native-256k-thinking-tools")


if __name__ == "__main__":
    unittest.main()
