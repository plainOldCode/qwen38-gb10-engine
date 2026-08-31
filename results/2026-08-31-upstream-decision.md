# Upstream decision and next qualification order (2026-08-31)

## Decision

Stop speculative downstream kernel edits for the current pinned SGLang base.
The remaining failure is a generic Qwen3.8/GB10 CUDA-Graph, NEXTN, and
recurrent-state boundary. Q38 should preserve the containment image and
evidence while SGLang owns the source-level correction.

SGLang [PR #37213](https://github.com/sgl-project/sglang/pull/37213) is a draft
XPU enablement proposal. It is not a CUDA/GB10 correctness release and its
performance stage is not complete. Generic Qwen support [PR #36497](https://github.com/sgl-project/sglang/pull/36497)
is still the required base. The merged [PR #37164](https://github.com/sgl-project/sglang/pull/37164)
relocates Mamba/retraction state into `ReqKvInfo`, but its description calls it
a behavior-neutral relocation; it cannot be treated as proof that the graph
corruption is fixed. The exact state is mirrored in
[`vendor/upstream-status.json`](../vendor/upstream-status.json).

The matching open reports remain [#37111](https://github.com/sgl-project/sglang/issues/37111)
(semantic QSA/NEXTN graph corruption on GB10) and [#37052](https://github.com/sgl-project/sglang/issues/37052)
(full decode-graph invalid-probability/NaN termination). Until a consumable
upstream base addresses these reports, A0/A1 are the safe qualification arms;
A5/A7 are not production releases merely because health or short throughput
probes succeed.

## What is now implemented locally

* `evals/restart_stability.py` is the M0 side-effect-free verifier for the
  same deterministic request before/after restart on both ranks. It requires a
  complete raw-token digest, request fingerprint, source/kernel hashes, and
  image/NCCL hashes.
* `evals/graph_equivalence.py` is the M2 side-effect-free verifier for A0/A2
  and A1/A3. It requires raw-token equality, finite tensor checks, bit-exact
  integer metadata, and C1/C2/C4/effective-max grow/shrink cases with actual
  graph replay.
* `evals/qsa_parity.py` now emits explicit optimized phase/format labels and
  executable contract checks for page, tracking, pointer, and batch
  boundaries. The historical v8 artifact must be regenerated under this
  schema; it is not silently upgraded.
* `evals/release_gate.py` requires the M0 restart and M2 graph-equivalence
  artifacts in addition to the existing issue, QSA, JIT, warmup, lifecycle,
  soak, provenance, and performance evidence.

## Next run after an upstream update

1. Rebase the vendor image onto the generic Qwen support branch; do not apply
   #37164 or #37213 as isolated “fixes”.
2. Run the issue-shaped thinking/tools regression and the A0/A1 eager controls.
3. Capture M0 restart snapshots and A0/A2 plus A1/A3 graph-equivalence
   artifacts with the same rendered prompts and raw-token hashes.
4. Regenerate QSA parity, two-mode warmup, and post-ready JIT evidence.
5. Run exact 100-cycle BANG, then the approved native-262,144-token lifecycle
   matrix and eight-hour soak.
6. Only after correctness passes, repeat fixed-2,000-MHz C1/C2/C4/C6
   throughput and tokens/J against the DeepSeek references.

The current v8 run is therefore a preserved bounded qualification checkpoint,
not an M6 or M7 release. No container was restarted and no unsafe graph soak
was launched while making this decision.
