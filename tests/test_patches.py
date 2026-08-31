from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from patches.queue import PatchSpec, apply_text_replacement, apply_text_replacements, load_specs
from engine.q38_gb10.errors import PatchError
from patches.apply_runtime import (
    DRAFT_WORKER_REPLACEMENTS,
    EAGLE_UTILS_REPLACEMENTS,
    EAGLE_COMMON_REPLACEMENTS,
    SPECULATIVE_TARGET_COMMIT_REPLACEMENTS,
    HYBRID_LINEAR_REPLACEMENTS,
    GRAPH_BUFFER_REPLACEMENTS,
    MAMBA_RADIX_REPLACEMENTS,
    QSA_PREFILL_REPLACEMENTS,
    QSA_VARLEN_REPLACEMENTS,
    KDA_QSA_REPLACEMENTS,
    SPEC_UTILS_REPLACEMENTS,
)
from patches.install_kda import install as install_kda_overlay


class PatchTests(unittest.TestCase):
    def test_replacement_is_atomic_and_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "module.py"
            target.write_text("before\n", encoding="utf-8")
            spec = PatchSpec(
                patch_id="000-test",
                kind="replace",
                target="module.py",
                expected_sha256=hashlib.sha256(b"before\n").hexdigest(),
                anchors=("before",),
                marker="# q38-engine:test",
                reason="unit test",
                profiles=("a0-oracle",),
                rollback="restore fixture",
            )
            first = apply_text_replacement(spec, root, before="before\n", after="# q38-engine:test\nafter\n")
            second = apply_text_replacement(spec, root, before="before\n", after="# q38-engine:test\nafter\n")
            self.assertEqual(first["status"], "applied")
            self.assertEqual(second["status"], "already-applied")
            self.assertEqual(target.read_text(encoding="utf-8"), "# q38-engine:test\nafter\n")

    def test_manifest_requires_immutable_input_digests(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.json"
            manifest.write_text(json.dumps({"queue": [{
                "id": "000-test", "kind": "assert", "target": "module.py",
                "expected_sha256": "", "anchors": [], "marker": "m",
            }]}), encoding="utf-8")
            with self.assertRaises(PatchError):
                load_specs(manifest)

    def test_multiple_replacements_share_one_postcondition(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "module.py"
            original = "header\nfirst\nsecond\n"
            updated = "header\n# q38-engine:aggregate\nfirst-new\nsecond-new\n"
            target.write_text(original, encoding="utf-8")
            spec = PatchSpec(
                patch_id="001-test",
                kind="replace",
                target="module.py",
                expected_sha256=hashlib.sha256(original.encode()).hexdigest(),
                post_sha256=hashlib.sha256(updated.encode()).hexdigest(),
                anchors=("first", "second"),
                marker="# q38-engine:aggregate",
                reason="unit test",
                profiles=("a0-oracle",),
                rollback="restore fixture",
            )
            replacements = (
                ("header\n", "header\n# q38-engine:aggregate\n"),
                ("first\n", "first-new\n"),
                ("second\n", "second-new\n"),
            )
            first = apply_text_replacements(spec, root, replacements=replacements)
            second = apply_text_replacements(spec, root, replacements=replacements)
            self.assertEqual(first["status"], "applied")
            self.assertEqual(second["status"], "already-applied")
            self.assertEqual(second["sha256"], spec.post_sha256)
            self.assertEqual(target.read_text(encoding="utf-8"), updated)

    def test_graph_mamba_none_source_clears_active_head(self):
        before, after = GRAPH_BUFFER_REPLACEMENTS[0]
        original = (
            "def fill_from():\n"
            "    # mamba_track_indices mamba_track_mask mamba_track_seqlens\n"
            + before
            + "                raw_n = slot._raw_n(raw_bs, raw_num_tokens)\n"
        )
        updated = original.replace(before, after, 1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "cuda_graph_buffer_registry.py"
            target.write_text(original, encoding="utf-8")
            spec = PatchSpec(
                patch_id="005-test-graph-mamba-reset",
                kind="replace",
                target=target.name,
                expected_sha256=hashlib.sha256(original.encode()).hexdigest(),
                post_sha256=hashlib.sha256(updated.encode()).hexdigest(),
                anchors=("def fill_from(", "mamba_track_indices", "mamba_track_mask", "mamba_track_seqlens"),
                marker="q38-engine:graph-mamba-track-reset",
                reason="unit test",
                profiles=("a7-production-graph-safe",),
                rollback="restore fixture",
            )
            result = apply_text_replacements(spec, root, replacements=GRAPH_BUFFER_REPLACEMENTS)
            self.assertEqual(result["status"], "applied")
            content = target.read_text(encoding="utf-8")
            self.assertIn("slot.buffer[:raw_n].zero_()", content)
            self.assertIn('slot.name in {', content)
            self.assertEqual(hashlib.sha256(content.encode()).hexdigest(), spec.post_sha256)

    def test_radix_quarantine_blocks_insert_and_match(self):
        original = (
            "    def cache_finished_req(\n"
            "        self, req: Req, is_insert: bool = True, *, kv_len_to_handle: int\n"
            "    ) -> None:\n"
            "        \"\"\"Cache request when it finishes.\"\"\"\n"
            "        if self.disable:\n"
            "        token_ids = req.get_fill_ids()\n"
            "        cache_len = (\n"
            "    def _match_pre_processor(self, params: MatchPrefixParams) -> Optional[RadixKey]:\n"
            "        \"\"\"Preprocess the key before matching.\"\"\"\n"
            "        key = params.key\n"
            "\n"
            "        if self.disable or len(key) == 0:\n"
        )
        updated = original
        for before, after in MAMBA_RADIX_REPLACEMENTS:
            updated = updated.replace(before, after, 1)
        self.assertIn("q38-engine:radix-quarantine-finished", updated)
        self.assertIn("q38-engine:radix-quarantine-unfinished", updated)
        self.assertIn("q38-engine:radix-quarantine-match", updated)
        self.assertIn('os.environ.get("Q38_RADIX_FORCE_MISS", "0")', updated)

    def test_qsa_empty_selected_kv_is_finite_and_marked(self):
        before, after = QSA_VARLEN_REPLACEMENTS[0]
        original = (
            "@triton.jit\n"
            "def kernel():\n"
            "    running_sum = 0.0\n"
            + before
            + "def qsa_sm121_varlen_attention():\n"
        )
        updated = original.replace(before, after, 1)
        self.assertIn("q38-engine:qsa-varlen-kernel", updated)
        self.assertIn("q38-engine:qsa-empty-kv-finite", updated)
        self.assertIn("valid = (kv_end > kv_start) & (running_sum > 0.0)", updated)
        self.assertIn("output = tl.where(finite & valid, output, 0.0)", updated)

    def test_qsa_prefill_zero_normalizer_is_finite_and_marked(self):
        before_dense, after_dense = QSA_PREFILL_REPLACEMENTS[0]
        before_chunk, after_chunk = QSA_PREFILL_REPLACEMENTS[1]
        original = (
            "@triton.jit\n"
            "def _sparse_gqa_prefill():\n"
            "    normalizer = tl.zeros([BLOCK_M], tl.float32)\n"
            + before_dense
            + "@triton.jit\n"
            "def _sparse_gqa_chunk_prefill():\n"
            "    normalizer = tl.zeros([BLOCK_M], tl.float32)\n"
            + before_chunk
        )
        updated = original
        self.assertEqual(updated.count(before_dense), 1)
        self.assertEqual(updated.count(before_chunk), 1)
        updated = updated.replace(before_dense, after_dense, 1)
        updated = updated.replace(before_chunk, after_chunk, 1)
        self.assertEqual(updated.count("q38-engine:qsa-prefill-finite"), 2)
        self.assertIn("valid = normalizer > 0.0", updated)
        self.assertIn("output = tl.where(valid[:, None] & finite, output, 0.0)", updated)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "sparse_attn.py"
            target.write_text(original, encoding="utf-8")
            spec = PatchSpec(
                patch_id="013-test-qsa-prefill-finite",
                kind="replace",
                target=target.name,
                expected_sha256=hashlib.sha256(original.encode()).hexdigest(),
                post_sha256=hashlib.sha256(updated.encode()).hexdigest(),
                anchors=(
                    "def _sparse_gqa_prefill",
                    "def _sparse_gqa_chunk_prefill",
                    "normalizer = tl.zeros([BLOCK_M], tl.float32)",
                ),
                marker="q38-engine:qsa-prefill-finite",
                reason="unit test",
                profiles=("a4-nextn-radix-eager",),
                rollback="restore fixture",
            )
            result = apply_text_replacements(
                spec, root, replacements=QSA_PREFILL_REPLACEMENTS
            )
            self.assertEqual(result["status"], "applied")
            self.assertEqual(
                hashlib.sha256(target.read_bytes()).hexdigest(), spec.post_sha256
            )

    def test_graph_isolation_replacements_are_explicit_and_idempotent(self):
        draft_original = "".join(before for before, _ in DRAFT_WORKER_REPLACEMENTS)
        draft_updated = draft_original
        for before, after in DRAFT_WORKER_REPLACEMENTS:
            self.assertEqual(draft_updated.count(before), 1)
            draft_updated = draft_updated.replace(before, after, 1)
        self.assertIn("q38-engine:forensic-draft-decode-graph-toggle", draft_updated)
        self.assertIn("Q38_DISABLE_DRAFT_DECODE_CUDA_GRAPH", draft_updated)

        eagle_original = "".join(before for before, _ in EAGLE_UTILS_REPLACEMENTS)
        eagle_updated = eagle_original
        for before, after in EAGLE_UTILS_REPLACEMENTS:
            self.assertEqual(eagle_updated.count(before), 1)
            eagle_updated = eagle_updated.replace(before, after, 1)
        self.assertIn("q38-engine:forensic-target-verify-graph-toggle", eagle_updated)
        self.assertIn("Q38_DISABLE_TARGET_VERIFY_CUDA_GRAPH", eagle_updated)

    def test_speculative_state_hook_replacements_are_explicit(self):
        original = "".join(before for before, _ in EAGLE_COMMON_REPLACEMENTS)
        updated = original
        for before, after in EAGLE_COMMON_REPLACEMENTS:
            self.assertEqual(updated.count(before), 1)
            updated = updated.replace(before, after, 1)
        self.assertIn("q38-engine:speculative-state-hooks", updated)
        self.assertIn("q38-engine:speculative-draft-stage", updated)
        # The target callback is deliberately injected in the result
        # processor, after SGLang appends the accepted run.  Keeping this
        # assertion separate makes the ordering contract explicit.
        target_original = "".join(
            before for before, _ in SPECULATIVE_TARGET_COMMIT_REPLACEMENTS
        )
        target_updated = target_original
        for before, after in SPECULATIVE_TARGET_COMMIT_REPLACEMENTS:
            target_updated = target_updated.replace(before, after, 1)
        self.assertIn("q38-engine:speculative-target-commit", target_updated)
        self.assertIn("q38_speculative_target_verify", target_updated)

    def test_target_commit_replacements_run_after_raw_token_append(self):
        original = "".join(before for before, _ in SPECULATIVE_TARGET_COMMIT_REPLACEMENTS)
        updated = original
        for before, after in SPECULATIVE_TARGET_COMMIT_REPLACEMENTS:
            self.assertEqual(updated.count(before), 1)
            updated = updated.replace(before, after, 1)
        self.assertIn("q38-engine:speculative-target-commit", updated)
        self.assertIn("output_already_appended=True", updated)

    def test_safe_mamba_commit_indices_drop_fused_cuda_fast_path(self):
        before, after = SPEC_UTILS_REPLACEMENTS[0]
        original = """def _verify_commit_step_indices():
    bs = accept_lens.shape[0]
    if accept_index.is_cuda:
        from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
            fused_commit_track_indices,
        )

        track_interval = (
            get_exec().mamba.mamba_track_interval
            if batch.mamba_track_indices is not None
            else 0
        )
        return fused_commit_track_indices(
            accept_index.contiguous(),
            accept_lens,
            batch.seq_lens if track_interval > 0 else None,
            draft_token_num,
            track_interval,
        )
    accept_indices_offset = torch.arange(0, 1)
"""
        self.assertEqual(original.count(before), 1)
        updated = original.replace(before, after, 1)
        self.assertIn("q38-engine:safe-mamba-commit-indices", updated)
        self.assertIn("accept_indices_offset = torch.arange", updated)
        self.assertNotIn("if accept_index.is_cuda", updated)
        self.assertNotIn("return fused_commit_track_indices", updated)

    def test_mtp_commit_rebinds_state_slots_to_verify_request_ids(self):
        before, after = HYBRID_LINEAR_REPLACEMENTS[0]
        original = "def update_mamba_state_after_mtp_verify():\n" + before
        updated = original.replace(before, after, 1)
        self.assertIn("q38-engine:stable-mamba-state-slot", updated)
        self.assertIn("req_pool.get_mamba_indices(", updated)
        self.assertIn("req_pool_indices[:request_number]", updated)
        self.assertIn("_translate_mamba_indices", updated)
        self.assertNotIn("del req_pool_indices", updated)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "hybrid_linear_attn_backend.py"
            target.write_text(original, encoding="utf-8")
            spec = PatchSpec(
                patch_id="012-test-stable-mamba-state-slot",
                kind="replace",
                target=target.name,
                expected_sha256=hashlib.sha256(original.encode()).hexdigest(),
                post_sha256=hashlib.sha256(updated.encode()).hexdigest(),
                anchors=(
                    "def update_mamba_state_after_mtp_verify(",
                    "del req_pool_indices",
                    "forward_metadata.mamba_cache_indices",
                ),
                marker="q38-engine:stable-mamba-state-slot",
                reason="unit test",
                profiles=("a4-nextn-radix-eager",),
                rollback="restore fixture",
            )
            result = apply_text_replacements(
                spec, root, replacements=HYBRID_LINEAR_REPLACEMENTS
            )
            self.assertEqual(result["status"], "applied")
            self.assertEqual(
                hashlib.sha256(target.read_bytes()).hexdigest(), spec.post_sha256
            )

    def test_kda_qsa_route_is_explicit_and_idempotent(self):
        original = (
            "import logging\nimport math\n"
            "def _resolve_flash_attn_varlen_func():\n"
            "    if is_sm121():\n"
            "        from sglang.srt.layers.attention.qsa.sm121_varlen import (\n"
            "            qsa_sm121_varlen_attention,\n"
            "        )\n\n"
            "        return qsa_sm121_varlen_attention\n"
        )
        updated = original
        for before, after in KDA_QSA_REPLACEMENTS:
            self.assertEqual(updated.count(before), 1)
            updated = updated.replace(before, after, 1)
        self.assertIn("q38-engine:kda-qsa-sm121-route", updated)
        self.assertIn("Q38_DISABLE_KDA_QSA", updated)
        self.assertIn("can_use_qwen38_qsa_sm121", updated)
        self.assertIn("qsa_sm121_varlen_attention(", updated)

    def test_kda_overlay_install_is_atomic_and_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = install_kda_overlay(root)
            second = install_kda_overlay(root)
            self.assertEqual(first[0]["status"], "installed")
            self.assertEqual(second[0]["status"], "already-present")
            self.assertTrue(
                (root / "python/sglang/kernels/kda_kernels/qwen38_qsa_sm121/kernel.py").is_file()
            )

    def test_kda_kernel_has_finite_output_guard(self):
        source = (Path(__file__).resolve().parents[1] / "vendor/sglang_kda_qsa_sm121/kernel.py").read_text(encoding="utf-8")
        self.assertGreaterEqual(source.count("finite = (output == output)"), 2)
        self.assertGreaterEqual(source.count("tl.where(valid[:, None] & finite, output, 0.0)"), 2)


if __name__ == "__main__":
    unittest.main()
