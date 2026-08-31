#!/usr/bin/env python3
"""Apply the explicit Q38 raw-token boundary to the pinned SGLang tree.

The source tree is part of the vendor image build, not a live serving
container. Every replacement is digest- and anchor-checked by
``patches.queue`` and is safe to re-run. Keeping the replacements here makes
the downstream integration reviewable without carrying a fork of all of
SGLang.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.q38_gb10.errors import PatchError
from patches.queue import apply_text_replacements, load_specs


TARGET = "python/sglang/srt/managers/scheduler_components/batch_result_processor.py"
SCHEDULER_TARGET = "python/sglang/srt/managers/scheduler.py"
GRAPH_BUFFER_TARGET = "python/sglang/srt/model_executor/cuda_graph_buffer_registry.py"
MAMBA_RADIX_TARGET = "python/sglang/srt/mem_cache/mamba_radix_cache.py"
QSA_VARLEN_TARGET = "python/sglang/srt/layers/attention/qsa/sm121_varlen.py"
QSA_SPARSE_TARGET = "python/sglang/srt/layers/attention/qsa/sparse_attn.py"
QSA_BACKEND_TARGET = "python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py"
DRAFT_WORKER_TARGET = "python/sglang/srt/speculative/eagle_worker_v2.py"
EAGLE_UTILS_TARGET = "python/sglang/srt/speculative/eagle_utils.py"
EAGLE_COMMON_TARGET = "python/sglang/srt/speculative/eagle_worker_common.py"
HYBRID_LINEAR_TARGET = "python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py"
SPEC_UTILS_TARGET = "python/sglang/srt/speculative/spec_utils.py"

# Patch 011 layers a post-append target commit on the same source file as
# patch 003.  The manifest records the final (003+011) digest; this is the
# intermediate digest produced while applying 003 on a pristine vendor tree.
RAW_TOKEN_INTERMEDIATE_POST = "93b52968e58d377a6ed893b0e300fcd5eb6a6cbbc19b3c4bb13b1cc387f72fae"


REPLACEMENTS: tuple[tuple[str, str], ...] = (
    (
        """from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer

if TYPE_CHECKING:
""",
        """from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer
# q38-engine:raw-token-adapter
from runtime.sglang_adapter import (
    abort_request as q38_abort_request,
    finish_request as q38_finish_request,
    guard_generated_tokens as q38_guard_generated_tokens,
)

if TYPE_CHECKING:
""",
    ),
    (
        """                if (
                    req.finished() and req.inflight_middle_chunks <= 0
                ) or req.is_retracted:
                    # Decode req in a mixed batch, or a retracted req. Keep an
                    # aborted middle chunk in the chunked branch long enough to
                    # drain its accounting without streaming it.
                    continue
""",
        """                if (
                    req.finished() and req.inflight_middle_chunks <= 0
                ) or req.is_retracted:
                    # Decode req in a mixed batch, or a retracted req. Keep an
                    # aborted middle chunk in the chunked branch long enough to
                    # drain its accounting without streaming it.
                    if req.is_retracted:
                        q38_abort_request(req, reason="retracted")
                    elif req.finished():
                        q38_abort_request(req, reason="finished-before-prefill")
                    continue
""",
    ),
    (
        """                    # req output_ids are set here
                    req.output_ids.append(next_token_id)

                    self._maybe_update_reasoning_tokens(req, next_token_id)
""",
        """                    # q38-engine:raw-token-prefill
                    # Validate the provider token before it reaches the request
                    # buffer, reasoning FSM, or tool parser. A corrupt ID is
                    # converted into a request-local abort and is never cached.
                    if not q38_guard_generated_tokens(
                        req,
                        [next_token_id],
                        phase="prefill",
                        live_batch_size=len(batch.reqs),
                        cached_tokens=getattr(req, "cached_tokens", None),
                    ):
                        req.update_finish_state(new_accepted_len=0)
                        req.skip_radix_cache_insert = True
                        release_kv_cache(req, self.tree_cache, is_insert=False)
                        req.time_stats.set_completion_time()
                        q38_finish_request(req)
                        continue

                    # req output_ids are set here
                    req.output_ids.append(next_token_id)

                    self._maybe_update_reasoning_tokens(req, next_token_id)
""",
    ),
    (
        """                        release_kv_cache(req, self.tree_cache)
                        req.time_stats.set_completion_time()
                    elif not batch.decoding_reqs or req not in batch.decoding_reqs:
""",
        """                        release_kv_cache(req, self.tree_cache)
                        req.time_stats.set_completion_time()
                        # q38-engine:raw-token-prefill-finish
                        q38_finish_request(req)
                    elif not batch.decoding_reqs or req not in batch.decoding_reqs:
""",
    ),
    (
        """            if (self.enable_overlap or self.enable_overlap_mlx) and (
                req.finished() or req.is_retracted
            ):
                # NOTE: This (req.finished() or req.is_retracted) should only happen when overlap scheduling is enabled.
                # And all the over-allocated tokens will be freed in `release_kv_cache`.
                continue
""",
        """            if (self.enable_overlap or self.enable_overlap_mlx) and (
                req.finished() or req.is_retracted
            ):
                # NOTE: This (req.finished() or req.is_retracted) should only happen when overlap scheduling is enabled.
                # And all the over-allocated tokens will be freed in `release_kv_cache`.
                if req.is_retracted:
                    q38_abort_request(req, reason="retracted")
                elif req.finished():
                    q38_abort_request(req, reason="finished-before-decode")
                continue
""",
    ),
    (
        """            is_spec = not batch.spec_algorithm.is_none()

            req.output_ids.extend(next_token_id)
            new_accept_len = len(next_token_id)
""",
        """            is_spec = not batch.spec_algorithm.is_none()

            # q38-engine:raw-token-decode
            # Speculative verification returns a per-request accepted run.
            # Inspect the whole run before committing any element to the
            # request buffer or parser.
            if not q38_guard_generated_tokens(
                req,
                next_token_id,
                phase="decode",
                live_batch_size=len(batch.reqs),
                cached_tokens=getattr(req, "cached_tokens", None),
            ):
                req.update_finish_state(new_accepted_len=0)
                self._handle_finish_state_updated_req(req, batch, result, i, logits_output)
                continue

            req.output_ids.extend(next_token_id)
            new_accept_len = len(next_token_id)
""",
    ),
    (
        """            req.time_stats.set_completion_time()

        self._maybe_collect_customized_info(i, req, logits_output)
""",
        """            req.time_stats.set_completion_time()
            # q38-engine:raw-token-decode-finish
            q38_finish_request(req)

        self._maybe_collect_customized_info(i, req, logits_output)
""",
    ),
)


SCHEDULER_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    (
        """from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
)
from sglang.srt.managers.scheduler_input_blocker import SchedulerInputBlocker
""",
        """from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
)
# q38-engine:runtime-lifecycle-abort
from runtime.sglang_adapter import abort_request as q38_abort_request
from sglang.srt.managers.scheduler_input_blocker import SchedulerInputBlocker
""",
    ),
    (
        """                logger.debug(f\"Abort running request. {req.rid=}\")
                req.to_finish = FINISH_ABORT()
""",
        """                logger.debug(f\"Abort running request. {req.rid=}\")
                q38_abort_request(req, reason=\"operator-abort\")
                req.to_finish = FINISH_ABORT()
""",
    ),
    (
        """        self.last_batch = None
        self.cur_batch_for_debug = None

        if retract_reqs:
""",
        """        # Retraction reboots from prefill; invalidate the owned Q38 lineage
        # before the request can be placed back in the waiting queue.
        for req in retract_reqs:
            if not req.finished():
                q38_abort_request(req, reason=\"retract\")

        self.last_batch = None
        self.cur_batch_for_debug = None

        if retract_reqs:
""",
    ),
    (
        """    def continue_generation(self, recv_req: ContinueGenerationReqInput):
        if recv_req.torch_empty_cache:
            before_mb = torch.cuda.memory_reserved() / (1024 * 1024)
            torch.cuda.empty_cache()
            after_mb = torch.cuda.memory_reserved() / (1024 * 1024)
            logger.info(
                f"[continue_generation] torch.cuda.empty_cache() called: "
                f"reserved {before_mb:.1f} MB -> {after_mb:.1f} MB "
                f"(freed {before_mb - after_mb:.1f} MB)"
            )
""",
        """    def continue_generation(self, recv_req: ContinueGenerationReqInput):
        if recv_req.torch_empty_cache:
            # Q38 retract resumes can have an overlap result-copy event and a
            # rebootstrap prefill queued on different CUDA streams. Calling
            # empty_cache here releases allocator blocks while that work is
            # still live and has reproduced an illegal-memory-access crash in
            # the next decode result. Keep the API flag observable, but make
            # the safe behavior the default; an explicitly documented forensic
            # run may opt back in before the scheduler process starts.
            if os.environ.get("Q38_ALLOW_CONTINUE_EMPTY_CACHE", "0") == "1":
                before_mb = torch.cuda.memory_reserved() / (1024 * 1024)
                torch.cuda.empty_cache()
                after_mb = torch.cuda.memory_reserved() / (1024 * 1024)
                logger.warning(
                    f"[continue_generation] Q38 forensic empty_cache allowed: "
                    f"reserved {before_mb:.1f} MB -> {after_mb:.1f} MB "
                    f"(freed {before_mb - after_mb:.1f} MB)"
                )
            else:
                logger.info(
                    "[continue_generation] Q38 skipped torch.cuda.empty_cache "
                    "while overlap/rebootstrap work may still be in flight"
                )
""",
    ),
)


GRAPH_BUFFER_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    (
        """            else:
                src = getattr(forward_batch, slot.name, None)
                if src is None:
                    continue
                if not isinstance(src, torch.Tensor):
""",
        """            else:
                src = getattr(forward_batch, slot.name, None)
                if src is None:
                    # q38-engine:graph-mamba-track-reset
                    # Graph replay buffers outlive a single ForwardBatch.
                    # A speculative verify/idle batch deliberately carries
                    # None for tracking fields; leaving the active prefix
                    # untouched replays the previous request's track mask or
                    # destination into a later graph launch.  The legacy
                    # input-buffer path clears these heads, so mirror that
                    # contract before skipping the copy.
                    if slot.name in {
                        "mamba_track_indices",
                        "mamba_track_mask",
                        "mamba_track_seqlens",
                    }:
                        raw_n = slot._raw_n(raw_bs, raw_num_tokens)
                        slot.buffer[:raw_n].zero_()
                    continue
                if not isinstance(src, torch.Tensor):
""",
    ),
)


MAMBA_RADIX_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    (
        "    def cache_finished_req(\n        self, req: Req, is_insert: bool = True, *, kv_len_to_handle: int\n    ) -> None:\n        \\\"\\\"\\\"Cache request when it finishes.\\\"\\\"\\\"\n        if self.disable:\n",
        "    def cache_finished_req(\n        self, req: Req, is_insert: bool = True, *, kv_len_to_handle: int\n    ) -> None:\n        \\\"\\\"\\\"Cache request when it finishes.\\\"\\\"\\\"\n        # q38-engine:radix-quarantine-finished\n        # A raw-token canary marks the request lineage non-cacheable before\n        # this release helper runs. Treat that marker as an explicit\n        # non-insert path so an invalid prefix can never be published by a\n        # later scheduler cleanup callback.\n        if getattr(req, \\\"skip_radix_cache_insert\\\", False):\n            is_insert = False\n        if self.disable:\n",
    ),
    (
        "        token_ids = req.get_fill_ids()\n        cache_len = (\n",
        "        # q38-engine:radix-quarantine-unfinished\n        # Chunked prefill may call this path before the request is finished.\n        # Preserve live prefix indices for scheduler accounting, but do not\n        # donate its Mamba/KV state to the shared radix tree after quarantine.\n        if getattr(req, \\\"skip_radix_cache_insert\\\", False):\n            kv_indices = self.req_to_token_pool.req_to_token[\n                req.req_pool_idx, : req.extend_range.end\n            ]\n            req.prefix_indices = kv_indices.to(dtype=torch.int64, copy=True)\n            return\n\n        token_ids = req.get_fill_ids()\n        cache_len = (\n",
    ),
    (
        "    def _match_pre_processor(self, params: MatchPrefixParams) -> Optional[RadixKey]:\n        \\\"\\\"\\\"Preprocess the key before matching.\\\"\\\"\\\"\n        key = params.key\n\n        if self.disable or len(key) == 0:\n",
        "    def _match_pre_processor(self, params: MatchPrefixParams) -> Optional[RadixKey]:\n        \\\"\\\"\\\"Preprocess the key before matching.\\\"\\\"\\\"\n        key = params.key\n\n        # q38-engine:radix-quarantine-match\n        # The adapter sets this process-local latch on the first repeated\n        # raw-token-zero event. SGLang's generic radix cache has no concept of\n        # Q38 lineage quarantine, so a normal matcher could revive the same\n        # corrupt prefix on the next request. Returning None is the existing\n        # fail-closed empty-match contract; the latch clears only on restart.\n        if os.environ.get(\\\"Q38_RADIX_FORCE_MISS\\\", \\\"0\\\") == \\\"1\\\":\n            return None\n\n        if self.disable or len(key) == 0:\n",
    ),
)

# The replacement literals above use escaped quotes so they remain readable
# inside this module. Normalize those escapes before handing the anchors to
# the transactional queue (the vendor source contains plain quote bytes).
MAMBA_RADIX_REPLACEMENTS = tuple(
    (old.replace(r'\"', '"'), new.replace(r'\"', '"'))
    for old, new in MAMBA_RADIX_REPLACEMENTS
)


QSA_VARLEN_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    (
        """    output = accumulator / tl.where(running_sum > 0.0, running_sum, 1.0)\n    tl.store(\n""",
        """    # q38-engine:qsa-varlen-kernel\n    # q38-engine:qsa-empty-kv-finite\n    # Empty selected-KV (or a 0 running_sum) must not divide through -inf\n    # softmax state: that yields NaN attention, NaN logits, then token id 0\n    # (`!`) until max_tokens and can poison later radix hits.\n    valid = (kv_end > kv_start) & (running_sum > 0.0)\n    output = accumulator / tl.where(valid, running_sum, 1.0)\n    finite = output == output\n    output = tl.where(finite & valid, output, 0.0)\n    tl.store(\n""",
    ),
)


QSA_PREFILL_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    (
        """    output = accumulator / normalizer[:, None]
    tl.store(
        out
        + query * so_m
        + (head_start + offs_h[:, None]) * so_h
        + offs_d[None, :] * so_d,
        output,
        mask=(offs_h < GROUP_SIZE)[:, None],
    )""",
        """    # q38-engine:qsa-prefill-finite
    # A stale/empty sparse row has no valid selected KV, so the online
    # softmax normalizer is zero.  Dividing the accumulator by zero creates
    # NaN attention and can turn into the repeated token-ID-0 (`!`) stream.
    # Keep this boundary finite and fail-closed for both dense and chunked
    # prefill; the indexer/scheduler must still be investigated upstream.
    valid = normalizer > 0.0
    output = accumulator / tl.where(valid[:, None], normalizer[:, None], 1.0)
    finite = (output == output) & (output != float(\"inf\")) & (output != -float(\"inf\"))
    output = tl.where(valid[:, None] & finite, output, 0.0)
    tl.store(
        out
        + query * so_m
        + (head_start + offs_h[:, None]) * so_h
        + offs_d[None, :] * so_d,
        output,
        mask=(offs_h < GROUP_SIZE)[:, None],
    )""",
    ),
    (
        """    output = accumulator / normalizer[:, None]
    tl.store(
        out
        + query * so_m
        + (group * GROUP_SIZE + offs_h[:, None]) * so_h
        + offs_d[None, :] * so_d,
        output,
        mask=(offs_h < GROUP_SIZE)[:, None],
    )""",
        """    # q38-engine:qsa-prefill-finite
    # A stale/empty sparse row has no valid selected KV, so the online
    # softmax normalizer is zero.  Dividing the accumulator by zero creates
    # NaN attention and can turn into the repeated token-ID-0 (`!`) stream.
    # Keep this boundary finite and fail-closed for both dense and chunked
    # prefill; the indexer/scheduler must still be investigated upstream.
    valid = normalizer > 0.0
    output = accumulator / tl.where(valid[:, None], normalizer[:, None], 1.0)
    finite = (output == output) & (output != float(\"inf\")) & (output != -float(\"inf\"))
    output = tl.where(valid[:, None] & finite, output, 0.0)
    tl.store(
        out
        + query * so_m
        + (group * GROUP_SIZE + offs_h[:, None]) * so_h
        + offs_d[None, :] * so_d,
        output,
        mask=(offs_h < GROUP_SIZE)[:, None],
    )""",
    ),
)


DRAFT_WORKER_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    (
        "import contextlib\nimport logging\nimport time\n",
        "import contextlib\nimport logging\nimport os\nimport time\n",
    ),
    (
        """        if self.speculative_num_steps > 1:
            tic = time.perf_counter()
""",
        """        if (
            self.speculative_num_steps > 1
            and os.environ.get("Q38_DISABLE_DRAFT_DECODE_CUDA_GRAPH", "0") != "1"
        ):
            tic = time.perf_counter()
""",
    ),
    (
        """            log_info_on_rank0(
                logger,
                "Capture draft decode CUDA graph end. "
                f"elapsed={capture_time:.2f} s, "
                f"mem usage={(before_mem - after_mem):.2f} GB, "
                f"avail mem={after_mem:.2f} GB.",
            )

        Device2ExtendCudaGraphRunner = {
""",
        """            log_info_on_rank0(
                logger,
                "Capture draft decode CUDA graph end. "
                f"elapsed={capture_time:.2f} s, "
                f"mem usage={(before_mem - after_mem):.2f} GB, "
                f"avail mem={after_mem:.2f} GB.",
            )
        elif self.speculative_num_steps > 1:
            # q38-engine:forensic-draft-decode-graph-toggle
            # Keep target-verify graphs available while an incident run
            # isolates the draft-decode graph/state transition.
            log_info_on_rank0(
                logger,
                "Q38 disabled draft decode CUDA graph by environment; "
                "draft steps will use the eager path",
            )

        Device2ExtendCudaGraphRunner = {
""",
    ),
)


EAGLE_UTILS_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    (
        "import logging\nimport math\n",
        "import logging\nimport math\nimport os\n",
    ),
    (
        """    can_run_cuda_graph = bool(
        target_worker.model_runner.decode_cuda_graph_runner
        and target_worker.model_runner.decode_cuda_graph_runner.can_run_graph(
            verify_forward_batch
        )
    )
    if can_run_cuda_graph:
""",
        """    can_run_cuda_graph = bool(
        target_worker.model_runner.decode_cuda_graph_runner
        and target_worker.model_runner.decode_cuda_graph_runner.can_run_graph(
            verify_forward_batch
        )
    )
    if can_run_cuda_graph and os.environ.get(
        "Q38_DISABLE_TARGET_VERIFY_CUDA_GRAPH", "0"
    ) == "1":
        # q38-engine:forensic-target-verify-graph-toggle
        # Keep the draft path/speculation intact while forcing target verify
        # through the eager metadata-init path for causal isolation.
        logger.warning(
            "Q38 disabled target verify CUDA graph by environment; "
            "verify will use eager execution"
        )
        can_run_cuda_graph = False
    if can_run_cuda_graph:
""",
    ),
)


EAGLE_COMMON_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    (
        "from sglang.srt.managers.utils import GenerationBatchResult\n",
        "from sglang.srt.managers.utils import GenerationBatchResult\n"
        "# q38-engine:speculative-state-hooks\n"
        "from runtime.sglang_adapter import (\n"
        "    speculative_draft_stage as q38_speculative_draft_stage,\n"
        ")\n",
    ),
    (
        "    # Batch 1: Target verify\n"
        "    # Prepare for target verify in a separate stream\n"
        "    with plan_stream_ctx:\n",
        "    # Batch 1: Target verify\n"
        "    # q38-engine:speculative-draft-stage\n"
        "    # Stage the exact provider proposal before target verification.  The\n"
        "    # adapter copies only this small token window to CPU; long prefixes remain\n"
        "    # represented by an incremental lineage digest.\n"
        "    if not batch.forward_mode.is_idle():\n"
        "        q38_speculative_draft_stage(\n"
        "            batch.reqs,\n"
        "            verify_input.draft_token,\n"
        "            step=verify_input.spec_steps,\n"
        "        )\n"
        "\n"
        "    # Prepare for target verify in a separate stream\n"
        "    with plan_stream_ctx:\n",
    ),
)


HYBRID_LINEAR_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    (
        """        \"\"\"Update mamba states after MTP verify via a fused gather-scatter kernel.

        ``req_pool_indices`` serves implementations that must re-derive the state
        slot ids instead of reusing this step's ``forward_metadata``; the scatter
        below reads the metadata it just planned.
        \"\"\"
        del req_pool_indices
        request_number = last_correct_step_indices.shape[0]

        # `mamba_track_indices` is VIRTUAL; the scatter writes physical views.
        if mamba_track_indices is not None:
            mamba_track_indices = self.linear_attn_backend._translate_mamba_indices(
                mamba_track_indices
            )

        state_indices_tensor = (
            self.linear_attn_backend.forward_metadata.mamba_cache_indices[
                :request_number
            ]
        )

        req_pool = self.linear_attn_backend.req_to_token_pool
""",
        """        \"\"\"Update mamba states after MTP verify via a fused gather-scatter kernel.

        The verify result may be committed after overlap scheduling has already
        planned another batch.  ``forward_metadata`` is mutable shared state, so
        it cannot own the result's Mamba slots; ``req_pool_indices`` is the stable
        request identity captured with this verify batch.
        \"\"\"
        request_number = last_correct_step_indices.shape[0]
        if req_pool_indices is None:
            raise RuntimeError(
                "Q38 MTP state commit requires stable req_pool_indices"
            )
        if req_pool_indices.shape[0] < request_number:
            raise RuntimeError(
                "Q38 MTP state commit received fewer request slots than results"
            )

        # `mamba_track_indices` is VIRTUAL; the scatter writes physical views.
        if mamba_track_indices is not None:
            mamba_track_indices = self.linear_attn_backend._translate_mamba_indices(
                mamba_track_indices
            )

        # q38-engine:stable-mamba-state-slot
        # Re-derive from the verify request IDs, then translate virtual IDs once.
        # Never read forward_metadata here: overlap may have replaced it with a
        # newer batch between the verify launch and this result-copy callback.
        req_pool = self.linear_attn_backend.req_to_token_pool
        state_indices_tensor = req_pool.get_mamba_indices(
            req_pool_indices[:request_number]
        )
        state_indices_tensor = self.linear_attn_backend._translate_mamba_indices(
            state_indices_tensor
        )
""",
    ),
)


SPECULATIVE_TARGET_COMMIT_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    (
        "from runtime.sglang_adapter import (\n"
        "    abort_request as q38_abort_request,\n"
        "    finish_request as q38_finish_request,\n"
        "    guard_generated_tokens as q38_guard_generated_tokens,\n"
        ")\n",
        "from runtime.sglang_adapter import (\n"
        "    abort_request as q38_abort_request,\n"
        "    finish_request as q38_finish_request,\n"
        "    guard_generated_tokens as q38_guard_generated_tokens,\n"
        "    speculative_target_verify as q38_speculative_target_verify,\n"
        ")\n",
    ),
    (
        "            req.output_ids.extend(next_token_id)\n"
        "            new_accept_len = len(next_token_id)\n",
        "            req.output_ids.extend(next_token_id)\n"
        "            new_accept_len = len(next_token_id)\n"
        "            # q38-engine:speculative-target-commit\n"
        "            # Commit after the raw-token guard and Req append so the\n"
        "            # lineage reflects exactly what the parser will consume.\n"
        "            if is_spec:\n"
        "                q38_speculative_target_verify(\n"
        "                    [req],\n"
        "                    next_token_id,\n"
        "                    [new_accept_len],\n"
        "                    drafted_tokens=int(\n"
        "                        result.speculative_num_draft_tokens or new_accept_len\n"
        "                    ),\n"
        "                    output_already_appended=True,\n"
        "                )\n",
    ),
)


KDA_QSA_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    (
        "import logging\nimport math\n",
        "import logging\nimport math\nimport os\n",
    ),
    (
        """    if is_sm121():
        from sglang.srt.layers.attention.qsa.sm121_varlen import (
            qsa_sm121_varlen_attention,
        )

        return qsa_sm121_varlen_attention
""",
        """    if is_sm121():
        # q38-engine:qsa-sm121-route (KDA downstream route)
        # q38-engine:kda-qsa-sm121-route
        # The generic FA4/TRT-LLM path is not numerically safe on SM121 at
        # long context. Use the KDA-generated packed QSA kernel for its
        # qualified shape, while preserving the existing Mia fallback for
        # unsupported shapes (or an explicitly disabled forensic run).
        from sglang.kernels.kda_kernels.qwen38_qsa_sm121 import (
            can_use_qwen38_qsa_sm121,
            qwen38_qsa_sm121,
        )
        from sglang.srt.layers.attention.qsa.sm121_varlen import (
            qsa_sm121_varlen_attention,
        )

        def qwen38_qsa_sm121_with_fallback(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            max_seqlen_q=1,
            max_seqlen_k=0,
            softmax_scale=1.0,
            causal=True,
            **kwargs,
        ):
            if (
                os.environ.get("Q38_DISABLE_KDA_QSA", "0") != "1"
                and max_seqlen_q == 1
                and can_use_qwen38_qsa_sm121(
                    q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_k
                )
            ):
                return qwen38_qsa_sm121(
                    q,
                    k,
                    v,
                    cu_seqlens_q,
                    cu_seqlens_k,
                    max_seqlen_k,
                    softmax_scale,
                )
            return qsa_sm121_varlen_attention(
                q=q,
                k=k,
                v=v,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                softmax_scale=softmax_scale,
                causal=causal,
                **kwargs,
            )

        return qwen38_qsa_sm121_with_fallback
""",
    ),
)


SPEC_UTILS_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    (
        """    bs = accept_lens.shape[0]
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
""",
        """    # q38-engine:safe-mamba-commit-indices
    # The fused CUDA helper was removed from current SGLang main after the
    # SM121 speculative-state fixes.  Keep this derivation on the explicit
    # torch index path: it is deterministic across eager/graph streams and
    # preserves the exact request-slot ownership used by the commit callback.
    # This is a correctness isolation switch; performance must be measured
    # separately before considering a narrowly scoped fused replacement.
    bs = accept_lens.shape[0]
""",
    ),
)


def apply(manifest: Path, source_root: Path) -> list[dict[str, object]]:
    specs = {spec.patch_id: spec for spec in load_specs(manifest)}
    patch_plan = (
        ("003-q38-raw-token-boundary", TARGET, REPLACEMENTS),
        ("004-q38-runtime-lifecycle", SCHEDULER_TARGET, SCHEDULER_REPLACEMENTS),
        ("005-q38-graph-mamba-reset", GRAPH_BUFFER_TARGET, GRAPH_BUFFER_REPLACEMENTS),
        ("006-q38-radix-quarantine", MAMBA_RADIX_TARGET, MAMBA_RADIX_REPLACEMENTS),
        ("007-q38-qsa-empty-kv-finite", QSA_VARLEN_TARGET, QSA_VARLEN_REPLACEMENTS),
        ("008-q38-draft-decode-graph-toggle", DRAFT_WORKER_TARGET, DRAFT_WORKER_REPLACEMENTS),
        ("009-q38-target-verify-graph-toggle", EAGLE_UTILS_TARGET, EAGLE_UTILS_REPLACEMENTS),
        ("010-q38-speculative-state-hooks", EAGLE_COMMON_TARGET, EAGLE_COMMON_REPLACEMENTS),
        ("011-q38-speculative-target-commit", TARGET, SPECULATIVE_TARGET_COMMIT_REPLACEMENTS),
        ("012-q38-stable-mamba-state-slot", HYBRID_LINEAR_TARGET, HYBRID_LINEAR_REPLACEMENTS),
        ("013-q38-qsa-prefill-finite", QSA_SPARSE_TARGET, QSA_PREFILL_REPLACEMENTS),
        ("014-q38-kda-qsa-sm121-route", QSA_BACKEND_TARGET, KDA_QSA_REPLACEMENTS),
        ("015-q38-safe-mamba-commit-indices", SPEC_UTILS_TARGET, SPEC_UTILS_REPLACEMENTS),
    )
    results: list[dict[str, object]] = []
    for patch_id, target, replacements in patch_plan:
        try:
            spec = specs[patch_id]
        except KeyError as exc:
            raise PatchError(f"runtime patch is missing from manifest: {patch_id}") from exc
        if spec.target != target:
            raise PatchError(f"runtime patch {patch_id} targets {spec.target}, expected {target}")
        # 003 is intentionally layered by 011 in the same file.  Keep the
        # manifest's postcondition at the final queue state, but use the
        # immutable intermediate digest for the first transaction on a clean
        # vendor tree.  A fully patched tree is still idempotent because the
        # final manifest digest is accepted on the second invocation.
        if patch_id == "003-q38-raw-token-boundary":
            target_path = source_root / target
            current_hash = None
            if target_path.is_file():
                from patches.queue import sha256_file

                current_hash = sha256_file(target_path)
            if current_hash != spec.post_sha256:
                spec = replace(spec, post_sha256=RAW_TOKEN_INTERMEDIATE_POST)
        results.append(
            apply_text_replacements(spec, source_root, replacements=replacements)
        )
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("manifest.json"))
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()
    results = apply(args.manifest, args.source_root)
    if args.as_json:
        print(json.dumps(results, indent=2, sort_keys=True))
    else:
        for result in results:
            print(f"[{result['status']}] {result['id']}: {result['target']}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, PatchError, ValueError) as exc:
        print(f"runtime patch queue: {exc}", file=sys.stderr)
        raise SystemExit(2)
