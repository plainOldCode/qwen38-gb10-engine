from __future__ import annotations

import unittest

from scripts.jit_audit import classify_post_ready_changes


class JitAuditTests(unittest.TestCase):
    def test_unexpected_new_entry_fails_closed(self):
        result = classify_post_ready_changes(
            {"passed": False, "new_entries": ["triton/new.cubin"], "changed_entries": []}
        )
        self.assertFalse(result["passed"])
        self.assertEqual(result["unexpected_entries"], ["triton/new.cubin"])

    def test_documented_prefix_is_allowed_but_base_postcondition_still_required(self):
        result = classify_post_ready_changes(
            {"passed": True, "new_entries": ["triton/family/new.cubin"], "changed_entries": []},
            allowed_prefixes=("triton/family/",),
        )
        self.assertTrue(result["passed"])
        self.assertEqual(result["unexpected_entries"], [])

    def test_allowed_entry_does_not_mask_missing_required_root(self):
        result = classify_post_ready_changes(
            {
                "passed": False,
                "new_entries": ["triton/family/new.cubin"],
                "changed_entries": [],
                "missing_required_roots": ["triton"],
            },
            allowed_prefixes=("triton/family/",),
        )
        self.assertFalse(result["passed"])


if __name__ == "__main__":
    unittest.main()
