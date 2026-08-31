# SGLang upstream handoff: graph-resident Mamba tracking fields

This note separates the Qwen3.8/GB10 downstream containment patch from a
possible generic SGLang change. The running service is an immutable SGLang
image; the Q38 repository applies patch 005 during image construction.

## Known upstream route and kernel boundary

The public SGLang report for Qwen3.8-Flash-Next describes a deterministic
token-ID-0 loop when thinking, tools, and the `qwen3_coder` parser meet on the
SM121 path.  That report is useful provenance, but it is not by itself proof
that every Q38 `!!!!!!` event has the same cause:
<https://github.com/sgl-project/sglang/issues/36537>.

The deterministic tool smoke now carries the report's optional
`reasoning_effort=low` field and records it in its artifact.  Raw token IDs
remain the first boundary; the parser is not allowed to turn an unobservable
wire response into a correctness pass.  A paired `Q38_DISABLE_KDA_QSA=1`
launch is available only to classify the optimized-versus-original QSA route,
and is deliberately absent from release profiles.

Mia's recipe discussion distinguishes the unsafe SM121 TRT-LLM sparse-decode
route from the packed Triton route selected by SGLang #36806/#36845; it also
records that the TRT-LLM backport was intentionally not used on GB10/SM121:
<https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Dual-DGX-Sparks/pull/6>.
The Q38 vendor baseline therefore keeps the SM121 packed Triton route and
does not silently rebase onto a different engine image.

Mia's NVFP4-KV report separately identifies FP8 E4M3 KV as the safer
production setting for thinking plus tools:
<https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Dual-DGX-Sparks/issues/19>.
Q38 already pins FP8 KV for production, so a later repeated-zero event under
that setting must be investigated as a graph/state/metadata or numerical
boundary regression rather than being labelled “the NVFP4 bug.”

The current Q38 queue adds patch 007 to the SM121 packed varlen fallback.  It
closes an empty selected-KV boundary (`running_sum == 0` or an empty range)
before the result can become NaN and feed a token-ID-0 run.  This is a narrow
kernel-level candidate derived from the current Mia recipe, not a claim that
all scheduler or recurrent-state failures are fixed.  It is paired with a
post-digest check and the QSA numerical fixture; an upstream proposal still
needs the minimal kernel reproducer and the graph grow/shrink regression.

## Issue-thread operational findings

The follow-up comments on #36537 are useful because they separate several
failure modes that share the same rendered `!` symptom.  PR [#36556](https://github.com/sgl-project/sglang/pull/36556)
addresses the SM12x sparse-decode resolver/startup route, while the thread's
DGX-Spark reports still find a distinct speculative/concurrency-sensitive
failure after that resolver change.  In particular, a client disconnect can
leave a scheduler request alive after `TokenizerManager` has deleted its local
state; [#36876](https://github.com/sgl-project/sglang/issues/36876) documents
the resulting zombie decode and [#36418](https://github.com/sgl-project/sglang/pull/36418)
tracks the upstream cancellation fix.

Q38 therefore treats disconnect/abort as a state-ownership boundary, not as a
mere transport test.  The downstream lifecycle patch dispatches an abort
before dropping pending request state, the adapter drains the owned slot, and
the lifecycle harness keeps destructive abort/flush controls explicit.  A
future upstream regression must cover both the public thinking+tools shape and
a cancelled streaming request through the NEXTN batch-transition window; a
short successful request is not evidence that either path is fixed.

## Observed integration defect

In the pinned SGLang source (`python/sglang/srt/model_executor/cuda_graph_buffer_registry.py`, input SHA-256
`28fbde4e1e9f2824928b29283690fed9e7f38cac435d416f355fb92d8ea346fd`),
`CudaGraphBufferRegistry.fill_from()` skips a slot when
`getattr(forward_batch, slot.name, None)` is `None`. The registry buffer is
long-lived across CUDA Graph replays, so this leaves the previous request's
active prefix in `mamba_track_indices`, `mamba_track_mask`, or
`mamba_track_seqlens`. The legacy input-buffer path clears those heads.

The speculative verify path intentionally sets the Mamba mask and sequence
length fields to `None`. A later compacted C1 replay can therefore consume
stale tracking metadata from a previous C2 batch. On Qwen3.8/SM121 this was
observed before detokenization as a consecutive token-ID-0 run, rendered by
the tokenizer as `!!!!`. An isolated ID 0 is valid punctuation and is not the
failure condition.

## Downstream containment

Patch `005-q38-graph-mamba-reset` mirrors the legacy contract: when a tracked
slot receives `None`, it zeroes the active raw prefix before continuing. The
patch is anchor-checked, idempotent, and post-digest checked in
`patches/manifest.json`; it is applied by `patches/apply_runtime.py` to the
immutable image, never to a serving container.

## Minimal upstream regression fixture

An upstream test should allocate a registry with Mamba tracking enabled,
populate all three tracking slots for a C2 batch, then call `fill_from()` for
a C1/verify batch whose tracking fields are `None`. It should assert that the
active C1 prefix is zero and that the padded tail still obeys each slot's
padding policy. The fixture should then replay the C1 graph and verify that
the buffer contains no prior C2 tracking values. This test does not require a
Qwen checkpoint or token-level assertions.

The Q38 external reproducer remains useful as an integration check:

* A7 `tracking-boundary` passes after patch 005;
* exact-tokenizer thinking+tools BANG-001 passes 100/100 C1→C2→C1 cycles;
* decode logs show CUDA Graph replay with non-zero NEXTN acceptance and no
  repeated-zero detection.

Evidence is under
`.cache/q38-engine/triton/q38-evidence-v3/graph-mamba-reset-a7-tracking/` and
`.cache/q38-engine/triton/q38-evidence-v3/graph-mamba-reset-a7-bang100/`.

These results validate the downstream fix for the observed reproducer. They
do not by themselves prove every graph/state corruption has this cause. An
upstream PR should carry the minimal buffer-level test, the source-level
explanation, and a reproduction against the affected SGLang revision; the
Q38 image can keep patch 005 until the upstream change is released and the
same A7/lifecycle matrix passes without the downstream patch.

## Cache-lineage containment (Q38 downstream only)

The raw-token canary also exposed a separate ownership boundary: setting a
CPU-side `skip_radix_cache_insert` flag on a failed request did not, by itself,
stop the pinned Mamba radix cache from inserting a finished or chunked request.
Patch `006-q38-radix-quarantine` makes both release paths honor that marker and
latches `Q38_RADIX_FORCE_MISS=1` in the scheduler process after a repeated-zero
event. The matcher then returns the existing empty-match result until restart.
This is intentionally conservative and Q38-specific; it is not proposed as a
generic SGLang behavior without a separate request-lineage quarantine API and
an upstream test covering concurrent cache matching and insertion.

## Speculative graph isolation (2026-08-30)

The later short, non-thinking C6 matrix provides a smaller reproducer than a
full Hermes history, but it is not a production-safety result.
With FP8 E4M3 KV, SM121 packed Triton QSA, Mamba float32, radix reuse off, and
NEXTN 2/2, the all-graph arm reproduced `NaN detected in verify: target model
logits` and repeated raw token ID 0.  A target-verify-eager arm (draft graph
still enabled) and a draft-decode-eager arm (target graph still enabled) each
completed five C6 trials with zero request errors and zero non-finite values.
The artifacts are retained outside git at:

* `/tmp/q38-evidence-v3/graph-isolation-v1-steps2-draft-eager-c6/throughput-energy.json`
* `/tmp/q38-evidence-v3/graph-isolation-v1-steps2-target-eager-c6/throughput-energy.json`

The downstream queue exposes the two switches as patches 008 and 009 so the
matrix can be repeated against a future SGLang revision.  They are not
proposed as generic upstream behavior.  The upstream change should instead
make speculative draft/target graph capture and replay carry an explicit
metadata/state epoch, clear stale Mamba/QSA fields on C2→C1 compaction, and
fall back eager on a mismatch.  A regression test should run the same request
through C1→C2→C1 with NEXTN enabled, then assert finite target logits and
token-equivalent output against the eager arm.

The limitation was falsified against a longer workload on the rebuilt paired
`graph-isolation-v2` image. With the exact `a8-nextn-draft-eager` policy and a
120K-context, 33K-fresh-tail thinking/tools BANG, cycle 0 `c1-warm` was
rejected by the Q38 raw-token canary after a repeated token-ID-0 sequence:

```
Q38 raw token canary detected repeated token id 0 loop; refusing to append generated IDs
(phase=decode, positions=[0, 1, 2, 3])
```

See `/tmp/q38-evidence-v3/graph-isolation-v2-a8-bang3/` and the paired logs in
`/tmp/q38-evidence-v3/graph-isolation-v2-a8-transition/`. This means the
draft-eager switch isolates one short C6 path but does not fix the generic
state/graph defect. A4 is still the downstream correctness fallback; the
upstream regression must include long-context thinking/tools and C1→C2→C1
compaction rather than relying on the bounded C6 arm alone.

## Speculative mixed-prefill scheduler candidate (2026-08-30)

The long-context isolation run adds a second upstream candidate. A1 (NEXTN
eager, radix disabled, graphs off) stayed finite for a single 120K request but
reproduced the sampler NaN and raw ID-0 loop when the cached and fresh long
prefills overlapped. Restarting with only `--prefill-max-requests 1`
serialized admission and made A1 pass 1/1; the same guard made A8 (target
verify graph on, draft graph eager) pass 1/1. This points at shared
scheduler/GDN/QSA state during mixed-prefill assembly, but does not prove a
generic SGLang root cause by itself.

The Q38 repository therefore owns the profile-level admission guard,
fail-closed canary, quarantine, patch ordering, and evidence gates. SGLang
should own the eventual generic fix: isolate request state across concurrent
prefill assembly, carry an explicit state/graph epoch through NEXTN draft and
target verify, and reject or eagerly rebuild a batch when an epoch or lineage
does not match. A minimal upstream regression should run two long prefills
concurrently through C1→C2→C1, compare against serialized eager output, and
assert finite logits, valid raw token IDs, and no stale Mamba/QSA metadata.

## Stable MTP state-slot ownership candidate (patch 012)

The pinned SGLang source also contains a narrower ownership defect in
`HybridLinearAttnBackend.update_mamba_state_after_mtp_verify()`. The method
receives `req_pool_indices` from the verify batch, deletes it, and obtains
`state_indices_tensor` from the mutable
`linear_attn_backend.forward_metadata.mamba_cache_indices`. With overlap
enabled, that metadata can already describe a newer compacted batch when the
older verify result is committed. A stale slot write can corrupt a GDN/Mamba
state and later surface as non-finite target logits or a repeated raw token-ID
0 run; the parser and tokenizer remain downstream observers.

Q38 patch `012-q38-stable-mamba-state-slot` re-derives
`req_pool.get_mamba_indices(req_pool_indices[:request_number])` and applies the
pool's virtual-to-physical translation before the fused scatter. It rejects a
missing or undersized request-slot vector rather than silently falling back to
mutable metadata. The patch is intentionally kept in the downstream image
until an upstream implementation and regression test are available.

The minimal upstream test should launch two overlapping NEXTN verify batches,
mutate/replace `forward_metadata` between launch and commit, and assert that
the first result writes only the Mamba slots resolved from its captured
`req_pool_indices`. It should cover both the static and unified pools, virtual
slot translation, C1/C2 compaction, and the direct DFlash/DSpark callers. A
long-context thinking/tools BANG loop should then remain finite with radix
reuse enabled; a raw-token canary is useful integration evidence but is not a
substitute for the slot-level test.

## Cold-start async-assert boundary (2026-08-31)

The fresh-start A5 eight-hour attempt was deliberately run with
`SGLANG_ENABLE_ASYNC_ASSERT=1` and graph-replay logging enabled.  The image and
paired runtime were unchanged: `kda-v2`, FP8 E4M3 target/draft KV, NEXTN 3/1/4,
`prefill_max_requests=1`, native context 262,144, 2,000 MHz, CX7 MTU 9000, and
runtime NCCL 2.30.7.  The first cold 259,980-token thinking+tools request did
not reach a parser or Telegram response.  Rank 1 logged:

```
Decode graph replay: worker=target key_size=1 (bs) mode=TARGET_VERIFY raw_bs=1
Assertion `NaN detected! draft_extend_for_decode (cuda_graph=True)` failed.
torch.AcceleratorError: CUDA error: device-side assert triggered
```

The Python traceback reported `compute_spec_mrope_positions()` only after the
device assert had been queued, so that frame is an asynchronous observation,
not proof that MRoPE is the producer.  The head health endpoint became 503 and
the request was fail-closed before generated IDs were appended.  The preserved
rank logs and timestamps are in
`/tmp/q38-evidence-v7/a5-async-cold-c1/` (the earlier 8-hour canary bundle is
`/tmp/q38-evidence-v7/a5-kda-v2-soak8h-failed/`).

This boundary assigns ownership clearly:

* The generic correction belongs upstream in SGLang: the draft-extend/target-
  verify graph path must carry request/state epochs and exact token-row
  metadata, reject stale graph state, and keep logits finite across a cold
  native-context prefill.  The upstream change needs a small graph-vs-eager
  regression plus the long thinking/tools C1→C2→C1 integration case.
* This Q38 repository owns the downstream image pin, patch queue, profile
  switches (`Q38_DISABLE_*_CUDA_GRAPH`), raw-token canary/quarantine,
  fail-closed admission, and evidence/release gates.  A temporary downstream
  containment patch may remain here, but it is not called a generic SGLang fix
  until the source-level fixture and upstream review pass.
* A setting that is deployment policy rather than an engine invariant (for
  example the 2,000 MHz cap, MTU/NCCL preflight, or serialized prefill
  admission) remains a Q38 profile/operations change.

The async-assert result therefore strengthens the SGLang handoff; it does not
promote A5 or convert the canary's HTTP 400 containment into a correctness
pass.

The independent A8 isolation was also captured with async assertions.  It
kept the target-verify graph but forced the draft-decode graph eager and
disabled radix reuse.  SGLang's own startup warmup nevertheless raised
`NaN detected! draft_forward step 0`; the following Triton
`draft_topk1_postprocess` launch surfaced the device-side assert.  This means
disabling only draft CUDA-Graph replay is not a sufficient generic fix.  The
upstream reproducer should therefore include eager draft execution as well as
graph replay, and compare both against A0 (no speculation) before attributing
the producer to a particular QSA/GDN kernel.

## QSA prefill zero-normalizer candidate (patch 013, 2026-08-31)

Inspection of the pinned `qsa/sparse_attn.py` found that both the dense
`_sparse_gqa_prefill` Triton kernel and the chunked
`_sparse_gqa_chunk_prefill` kernel ended with an unconditional
`accumulator / normalizer[:, None]`. If a stale or invalid sparse-index row
contains no selected KV, its online-softmax `normalizer` is zero. The divide
then creates non-finite attention, which can propagate to target logits and
the repeated raw token-ID-0 stream rendered as `!!!!!!`.

Patch `013-q38-qsa-prefill-finite` adds a finite, fail-closed boundary to both
kernels: zero-normalizer rows use a denominator of one and store zero output;
rows whose result is NaN or infinity are also zeroed. The patch is anchored
and digest-checked (`3edcf41a...c7e0f6` to
`83a887a2...a894455`), and the repository fixture verifies that both kernel
sites are changed exactly once. This protects the downstream service while
preserving the existing canary/quarantine evidence path; it does not make an
empty sparse row semantically correct.

The generic fix belongs upstream in SGLang. The QSA indexer and scheduler
must prevent invalid rows, carry a request/state epoch through concurrent
prefill assembly and NEXTN verify, and reject or rebuild a batch when the
epoch/lineage is stale. The upstream regression should directly exercise
both prefill kernels with an invalid/empty row, assert finite output and an
explicit empty-row policy, then run two long thinking/tools prefills through
C1→C2→C1 compaction with radix reuse and compare against serialized eager
output. Q38 keeps patch 013 as downstream containment until that generic
implementation and regression land.

## Target/draft KV-format isolation (2026-08-31)

An A1 cold-start comparison kept target KV at FP8 E4M3 and changed only the
NEXTN draft KV format. With FP8 draft KV, SGLang warmup failed before
readiness at `NaN detected! draft_forward step 0`, followed by the Triton
`draft_topk1_postprocess` device-side assert. With BF16 draft KV, the same
image and native-context/eager/no-radix settings completed a thinking+tools
C1→C2→C1 BANG 3/3 with raw IDs, zero ID-0 detections, zero non-finite values,
and zero request errors. The prompt count was estimate-only, so this remains
a bounded isolation rather than an M6 pass. The reviewed result is
`results/2026-08-31-a1-kv-isolation.md`.

The target FP8 path is common to both arms; the evidence consequently narrows
the active boundary to SGLang's eager NEXTN draft integration, draft KV-format
handling, or a kernel invoked only by that path. This is not enough to name
one producer, and it is not evidence that BF16 draft KV is an FP8 fix. The
upstream regression should run both formats with identical rendered prompts,
assert finite draft logits before top-k, and then repeat the long
thinking/tools C1→C2→C1 transition. Q38 should retain the explicit format
selection, fail-closed canary/quarantine, and diagnostic BF16 arm until the
generic SGLang correction is reviewed and passes the same matrix.

## Lazy Mamba/GDN radix-state materialization (2026-08-31)

The latest investigation in [SGLang issue #36537](https://github.com/sgl-project/sglang/issues/36537)
corrects the failure model for the radix path. Eager `extra_buffer` can
materialize a recurrent state before NEXTN acceptance is known; when the LRU
recycles a state-bearing radix node, draft and target lineages can become
inconsistent and reject every proposed token. The runtime exposes
`--mamba-radix-cache-strategy extra_buffer_lazy`, which defers materialization
and keeps radix reuse enabled. Q38 now makes that the A5/A6/A7 policy while A4
explicitly preserves eager `extra_buffer` for a controlled comparison.

The fresh A5 lazy process passed the issue-shaped thinking/tools request,
non-thinking control, and retract recovery with exact raw-token evidence. It
still failed the separate full-graph C6 stress: target-verify logits became
non-finite and the Q38 canary rejected six requests per trial. This confirms
that lazy materialization addresses the eager LRU boundary but does not prove
that the remaining graph/C6 recurrence is fixed. The generic SGLang change
should therefore combine lazy state materialization with a state/graph epoch,
request-slot ownership, and an eager fallback when graph metadata or logits
are invalid. The Q38 repository owns the profile policy, canary/quarantine,
and evidence gates; it must not advertise this diagnostic as a complete
upstream fix.

## Fused Mamba commit-index isolation (patch 015, 2026-08-31)

The v6 native-256K soak still reached `NaN detected in sampler:
next_token_logits` during the 50K cache-growth phase after the KDA finite
guards, graph-buffer reset, and stable-slot patch were active. The pinned
`spec_utils._verify_commit_step_indices()` used the CUDA
`fused_commit_track_indices` helper for every CUDA verify result. Current
SGLang main has removed that fast path and keeps the explicit Torch index
derivation instead.

Patch `015-q38-safe-mamba-commit-indices` applies that narrow isolation to the
downstream image. The v7 A5 candidate passed the exact 100-cycle
C1→C2→C1 BANG and survived the former v6 failure boundary, but its native
mixed soak later failed at cycle 90/91 during `120k-thinking`: both ranks
logged sampler `next_token_logits` NaN and the canary rejected four repeated
ID-0 decode runs. The preserved failure bundle is
`/tmp/q38-evidence-v10/a5-v7-soak-failed-20260831/`. This demonstrates that
the fused-index path is not the only remaining trigger; it is evidence for a
useful isolation arm, not a generic fix. The patch deliberately trades a
potentially faster fused index calculation for deterministic request-slot/state
ownership while the SM121 implementation is reviewed.

An upstream regression should compare the fused and Torch implementations on
CUDA with identical `accept_index`, `accept_lens`, `seq_lens`, and tracking
intervals, then run concurrent long-prefill NEXTN verify with C1/C2 compaction.
It should assert identical integer indices, finite target logits, and no
cross-stream writes to another request's Mamba slot. Q38 keeps patch 015 as a
downstream candidate and does not silently restore the fused path for a
performance result.

## Upstream sync checkpoint (2026-08-31)

The current public SGLang tracker now contains two reports that overlap the
remaining Q38 boundary:

* [Issue #37111](https://github.com/sgl-project/sglang/issues/37111) reports
  silent semantic corruption on 2x GB10/SM121 TP2 when QSA + NEXTN decode
  graphs are enabled; its eager control passes the same qualification gates.
* [Issue #37052](https://github.com/sgl-project/sglang/issues/37052) reports
  dual-rank invalid-probability/NaN termination under the full decode graph;
  graph-off stress passes and the issue explicitly warns that the asynchronous
  traceback is not necessarily the producer.

These reports make the ownership boundary concrete: a generic graph/state or
finite-logit correction should be implemented and reviewed in SGLang. Q38
should contribute reproducible evidence and keep the raw-token canary,
quarantine, profile gating, provenance, and fixed-clock comparison locally.
The Q38 patches are containment/isolation arms, not a reason to claim an
upstream root cause.

[PR #37213](https://github.com/sgl-project/sglang/pull/37213) is a draft XPU
enablement PR for the already-defined Qwen3.8-Flash-Next architecture. It
stacks on the still-open generic support [PR #36497](https://github.com/sgl-project/sglang/pull/36497),
and its own description marks functional Stage 1 complete while Stage 2
performance work has not started. It incorporates the merged SM121 routing
work and adds XPU portability fixes; it is not a CUDA/GB10 decode-graph
correctness release. [PR #36644](https://github.com/sgl-project/sglang/pull/36644)
(FP8 QSA KV) and [PR #37110](https://github.com/sgl-project/sglang/pull/37110)
(EAGLE draft-extend row bounds) remain separate upstream dependencies.

When any of these changes reaches a consumable upstream base, rebase the
vendor image and rerun, in order: issue #37111/#36537 regression, exact
100-cycle BANG, two-mode warmup/JIT, QSA parity, native-256K soak, and the
fixed 2,000 MHz C1/C4/C6 tokens/J comparison. Do not enable the graph profile
for production merely because `/health` or a throughput probe succeeds.

## Machine-readable upstream checkpoint

The same review is recorded in
[`vendor/upstream-status.json`](../vendor/upstream-status.json) so a future
rebase can be compared without relying on a chat transcript. The current main
commit is `771e613d96de0ee89631bc308a2525aaeae9f13e`. The merged
`#37164` `ReqKvInfo` relocation is explicitly marked behavior-neutral and is
not treated as a graph/state fix. The draft `#37213` XPU proposal is likewise
not a CUDA/GB10 release candidate. A source update becomes consumable only
when it is based on the generic Qwen support branch and passes the full Q38
qualification order recorded in the JSON file.
