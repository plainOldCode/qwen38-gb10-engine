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

    def test_documented_causal_conv_family_is_allowed(self):
        result = classify_post_ready_changes(
            {
                "passed": True,
                "new_entries": [
                    "triton/ERD5GKYUOV5ZM6CX7QTV5IP2VE5TUOQBGNSBUDA5AWPZPTDYPHQQ/_causal_conv1d_fwd_kernel.cubin",
                    "triton/ERD5GKYUOV5ZM6CX7QTV5IP2VE5TUOQBGNSBUDA5AWPZPTDYPHQQ/__grp___causal_conv1d_fwd_kernel.json",
                ],
                "changed_entries": [],
            }
        )
        self.assertTrue(result["passed"])
        self.assertEqual(result["unexpected_entries"], [])
        self.assertEqual(
            {item["kind"] for item in result["documented_entries"]},
            {"family"},
        )

    def test_causal_conv_family_does_not_allow_unrelated_file(self):
        result = classify_post_ready_changes(
            {
                "passed": True,
                "new_entries": [
                    "triton/ERD5GKYUOV5ZM6CX7QTV5IP2VE5TUOQBGNSBUDA5AWPZPTDYPHQQ/_qsa_graph_layout_kernel.cubin",
                ],
                "changed_entries": [],
            }
        )
        self.assertFalse(result["passed"])
        self.assertEqual(len(result["unexpected_entries"]), 1)


if __name__ == "__main__":
    unittest.main()
