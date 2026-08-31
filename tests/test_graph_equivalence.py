from __future__ import annotations

import unittest

from evals.graph_equivalence import REQUIRED_CASES, compare_pair, compare_pairs


def _report(*, graph: bool, token_digest: str = "b" * 64) -> dict[str, object]:
    cases = []
    for name in sorted(REQUIRED_CASES):
        cases.append(
            {
                "name": name,
                "request_fingerprint": "a" * 64,
                "token_ids_sha256": token_digest,
                "token_count": 128,
                "token_count_exact": True,
                "raw_token_ids_observable": True,
                "nonfinite_numeric_values": 0,
                "metadata": {"capture_bucket": 4, "state_epoch": 9, "request_slots": [0, 1, 2, 3]},
                "metadata_checks": [{"passed": True}],
                "tensor_checks": [{"name": "logits", "passed": True, "max_abs_error": 0.01}],
            }
        )
    return {
        "status": "pass",
        "profile": "a2-target-graph" if graph else "a0-oracle",
        "graph_replayed": graph,
        "graph_replay_count": 3 if graph else 0,
        "unexpected_eager_fallbacks": 0,
        "cases": cases,
    }


class GraphEquivalenceTests(unittest.TestCase):
    def test_complete_eager_graph_pair_passes(self):
        result = compare_pair(_report(graph=False), _report(graph=True), label="a0-a2")
        self.assertEqual(result["status"], "pass")
        self.assertTrue(all(item["passed"] for item in result["checks"]))

    def test_changed_graph_token_digest_fails(self):
        result = compare_pair(_report(graph=False), _report(graph=True, token_digest="1" * 64), label="a0-a2")
        self.assertEqual(result["status"], "fail")
        self.assertFalse(next(item for item in result["checks"] if item["name"] == "a0-a2-c1-c2-c1-raw-token")["passed"])

    def test_aggregate_requires_each_pair_to_pass(self):
        result = compare_pairs([
            (_report(graph=False), _report(graph=True), "a0-a2"),
            (_report(graph=False), _report(graph=True, token_digest="1" * 64), "a1-a3"),
        ])
        self.assertEqual(result["status"], "fail")


if __name__ == "__main__":
    unittest.main()
