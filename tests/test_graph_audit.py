from __future__ import annotations

import unittest

from scripts.graph_audit import audit_logs, parse_log


class GraphAuditTests(unittest.TestCase):
    def test_replay_and_anomaly_are_correlated(self):
        lines = [
            "[2026-08-31 01:00:00 TP0] Decode graph replay: worker=target key_size=4 (bs) mode=decode raw_bs=2",
            "[2026-08-31 01:00:01 TP0] Decode batch, #running-req: 2, cuda graph: True, gen throughput (token/s): 1.0",
            "[2026-08-31 01:00:02 TP0] NaN detected in sampler: next_token_logits",
            "[2026-08-31 01:00:02 TP0] Q38 raw token canary detected repeated token id 0 loop",
        ]
        result = parse_log(lines, source="head.log")
        self.assertEqual(len(result["graph_replays"]), 1)
        self.assertEqual(result["graph_replays"][0]["key_size"], 4)
        self.assertEqual(len(result["anomalies"]), 2)
        self.assertEqual(result["anomalies"][0]["nearest_graph_replay"]["raw_batch_size"], 2)
        self.assertTrue(result["anomalies"][0]["nearest_decode_batch"]["cuda_graph"])

    def test_missing_replay_logging_is_unobservable_not_pass(self):
        result = audit_logs({"head.log": ["[x] Decode batch, #running-req: 1, cuda graph: True"]})
        self.assertEqual(result["status"], "unobservable")
        self.assertEqual(result["graph_replay_count"], 0)

    def test_clean_paired_logs_pass(self):
        result = audit_logs(
            {
                "head.log": [
                    "[x] Decode graph replay: worker=target key_size=1 (bs) mode=decode raw_bs=1"
                ],
                "worker.log": [
                    "[x] Decode graph replay: worker=target key_size=1 (bs) mode=decode raw_bs=1"
                ],
            }
        )
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["graph_workers"], {"target": 2})


if __name__ == "__main__":
    unittest.main()
