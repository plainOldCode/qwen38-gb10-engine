from __future__ import annotations

import unittest

from evals.stream_smoke import run, validate_stream_result


class StreamSmokeTests(unittest.TestCase):
    def test_run_symbol_is_available_without_network(self):
        self.assertTrue(callable(run))

    def test_wire_contract_requires_done_usage_finish_and_expected_content(self):
        self.assertEqual(validate_stream_result(chunks=2, done=True, content=" READY ", usage={}, finish_reason="stop"), "pass")
        self.assertEqual(validate_stream_result(chunks=2, done=True, content="!", usage={}, finish_reason="stop"), "unexpected-content")
        self.assertEqual(validate_stream_result(chunks=2, done=False, content="READY", usage={}, finish_reason="stop"), "fail")


if __name__ == "__main__":
    unittest.main()
