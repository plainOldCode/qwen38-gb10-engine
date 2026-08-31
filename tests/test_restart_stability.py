from __future__ import annotations

import unittest

from evals.restart_stability import compare_snapshots


def _snapshot(*, rank: str, phase: str, token_digest: str | None = None) -> dict[str, object]:
    return {
        "status": "pass",
        "rank": rank,
        "phase": phase,
        "request_fingerprint": "a" * 64,
        "token_ids_sha256": token_digest or ("b" * 64),
        "token_count": 128,
        "token_count_exact": True,
        "raw_token_ids_observable": True,
        "nonfinite_numeric_values": 0,
        "source": {
            "inventory_sha256": "c" * 64,
            "diff_sha256": "d" * 64,
            "kernel_hashes_sha256": "e" * 64,
        },
        "runtime": {
            "image_id": "sha256:" + "f" * 64,
            "nccl_sha256": "1" * 64,
        },
    }


class RestartStabilityTests(unittest.TestCase):
    def test_matching_four_snapshots_pass(self):
        result = compare_snapshots(
            head_before=_snapshot(rank="head", phase="before"),
            head_after=_snapshot(rank="head", phase="after"),
            worker_before=_snapshot(rank="worker", phase="before"),
            worker_after=_snapshot(rank="worker", phase="after"),
        )
        self.assertEqual(result["status"], "pass")
        self.assertTrue(all(item["passed"] for item in result["checks"]))

    def test_mismatched_raw_digest_fails_closed(self):
        result = compare_snapshots(
            head_before=_snapshot(rank="head", phase="before"),
            head_after=_snapshot(rank="head", phase="after", token_digest="1" * 64),
            worker_before=_snapshot(rank="worker", phase="before"),
            worker_after=_snapshot(rank="worker", phase="after"),
        )
        self.assertEqual(result["status"], "fail")
        failed = {item["name"] for item in result["checks"] if not item["passed"]}
        self.assertIn("head-restart-token-digest", failed)

    def test_truncated_prefix_is_not_hashed_as_complete(self):
        snapshot = _snapshot(rank="head", phase="before")
        snapshot.pop("token_ids_sha256")
        snapshot["token_ids"] = [1, 2, 3]
        # The helper's digest is only valid when the producer explicitly says
        # that the list is complete; write_artifact prefixes are not enough.
        result = compare_snapshots(
            head_before=snapshot,
            head_after=_snapshot(rank="head", phase="after"),
            worker_before=_snapshot(rank="worker", phase="before"),
            worker_after=_snapshot(rank="worker", phase="after"),
        )
        self.assertEqual(result["status"], "fail")
        self.assertFalse(next(item for item in result["checks"] if item["name"] == "head-restart-token-digest")["passed"])


if __name__ == "__main__":
    unittest.main()
