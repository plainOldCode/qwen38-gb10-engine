# SGLang upstream patch assessment

Date: 2026-08-31  
Scope: Qwen3.8-Flash-Next on 2x DGX Spark/GB10 (SM121), TP2

## Decision

An upstream patch is feasible, but only for source-level engine invariants
with a small, reproducible regression test. The Q38 repository should remain
the downstream integration and evidence layer while SGLang owns generic graph,
request-state, and finite-logit correctness.

The current public tracker supports this split: generic Qwen support is still
open in [PR #36497](https://github.com/sgl-project/sglang/pull/36497),
[PR #37213](https://github.com/sgl-project/sglang/pull/37213) is a draft XPU
portability change rather than a CUDA/GB10 correctness release, and
[issue #37111](https://github.com/sgl-project/sglang/issues/37111) and
[issue #37052](https://github.com/sgl-project/sglang/issues/37052) report the
remaining GB10 graph-corruption/invalid-logit boundary.

## Candidate split

| Area | Upstream disposition | Why |
| --- | --- | --- |
| Patch 005: clear graph-resident Mamba tracking heads when a slot is `None` | **Submit candidate** | Generic `CudaGraphBufferRegistry` contract; needs a buffer-level unit test and C1/C2/C1 replay regression. |
| Patch 012: bind MTP verify writes to captured request slots | **Submit candidate** | Generic request-slot ownership invariant; needs overlap/compaction coverage for static and unified pools. |
| Patch 007/013: finite empty-KV or zero-normalizer containment | **Review candidate, not sufficient alone** | The generic fix must prevent invalid sparse rows and define their empty-row policy; zeroing output is only downstream containment until that contract is tested. |
| Patches 006, 008, 009, 014, 015 | **Keep downstream** | Radix quarantine, forensic graph toggles, SM121 route selection, and fused-index isolation are Q38-specific policy or diagnostic arms. |
| Raw-token canary, quarantine, profile gates, 2,000 MHz cap, MTU/NCCL checks, serialized admission, evidence tooling | **Keep downstream** | Deployment safety and operations are not portable SGLang engine invariants. |

## What an upstream PR must contain

1. A minimal source diff against current SGLang main; do not include Q38
   profile flags, image plumbing, or operational policy.
2. A CPU/unit or deterministic CUDA fixture that proves the affected buffer,
   slot, or normalizer contract without requiring a Qwen checkpoint.
3. A current-main integration reproducer covering the long thinking/tools
   C1→C2→C1 transition, concurrent prefill, NEXTN verify, and graph/eager
   comparison. It must assert finite logits, exact integer metadata, and raw
   token equivalence—not only a successful HTTP response.
4. Separate evidence for FP8 and BF16 draft KV where the draft path is
   involved, plus the issue-shaped `!!!!!!` regression from #36537.
5. Maintainer-facing performance data only after correctness passes. The
   Q38 2,000 MHz cap and tokens/J comparison remain downstream qualification
   settings, not part of the generic patch.

## Recommended order

Submit 005 first with its minimal graph-buffer regression, then 012 with the
request-slot overlap regression. Discuss 007/013 as follow-up fixes only when
the upstream QSA indexer/scheduler contract is explicit. Keep the remaining
patches in this repository as reversible containment while upstream review is
pending.

After an upstream change is consumable, rebuild from that base and rerun the
qualification order recorded in `vendor/upstream-status.json`: issue
#37111/#36537 regression, exact BANG-001 100 cycles, warmup/JIT, QSA parity,
native 262,144-context soak, then fixed-2,000-MHz throughput and tokens/J.

This assessment does not claim that the current downstream image is an M6/M7
release pass; those gates remain open until the full matrix succeeds.
