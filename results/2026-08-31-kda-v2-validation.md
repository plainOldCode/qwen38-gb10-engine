# KDA v2 / A0-A5 validation (2026-08-31)

This report records the first paired validation of the downstream SM121 KDA
QSA overlay.  It is an operational result summary; model weights, raw prompt
payloads, and full rank logs remain outside git under `/tmp/q38-evidence-v7/`.

## Build and provenance

* Image: `qwen38-gb10-engine:kda-v2`, image ID
  `sha256:a107fb59f2df84cf44b466edc43fd7e2dee531694d5f80a9c3069365f2f857ca`,
  synchronized to `gx10-02`.
* Runtime: SGLang base `lmsysorg/sglang:qwen38flashnext` with the pinned
  downstream queue, NCCL runtime `2.30.7` on both ranks, FP8 E4M3 target and
  draft KV, and the intentional 2,000 MHz cap.
* KDA source hashes: wrapper
  `9c2d20610fff25822a66fc929dd8bf3d44632e59d5aae918ef67c776c7a2cf91`,
  kernel `7f8edc3c1404e171a43c47c77ade4de06717f4395905f477a0895eeaa565731a`.
  The build installer is hash-checked and idempotent; the Qwen SM121 decode
  resolver falls back to the original QSA route when the KDA shape predicate
  is not satisfied.

## Correctness evidence

The A0 eager/no-speculation/no-radix control on `kda-v1` passed the exact
native-256K bounded soak (1,247.84 s, four cycles, 16 responses, zero errors,
zero raw-token-zero detections, zero non-finite values).  The paired hardware
preflight observed 1,982 MHz on the head, 1,969 MHz on the worker, and MTU
9,000 on the selected CX7 link on both nodes.

The KDA v2 A2 target-graph arm then passed the same bounded soak (1,260.47 s,
six cycles, 24 responses, zero errors, zero raw-token-zero detections, zero
non-finite values).  This is a meaningful improvement over the earlier
target-graph reproducer, but it does not by itself prove that all graph/state
or QSA paths are fixed.

The A5 production profile (NEXTN 3/1/4, radix `extra_buffer`, target and
draft decode graphs, `prefill_max_requests=1`) passed:

* lifecycle matrix: normal completion, disconnect/health, retract/continue,
  immediate retry, C4-to-C1, effective-max-to-C1, tracking-boundary, and
  page-boundary; abort-all and cache-flush are explicitly destructive and
  remain skipped;
* exact-tokenizer BANG-001, 100/100 C1-to-C2-to-C1 cycles at 120K cached
  context plus a 30K fresh tail; zero bad responses, zero non-finite values,
  and zero repeated raw token-ID-0 runs;
* native-256K bounded mixed-traffic soak: 1,248.87 s, 26 cycles, 104 raw-token
  responses, zero errors, zero raw-token-zero detections, zero non-finite
  values, exact prompt/response counts, and `prompt_budget_ok=true` for the
  259,980-token rendered case (native input budget 262,016).

The exact artifacts and rank logs are retained in:

* `/tmp/q38-evidence-v7/a5-kda-v2-lifecycle/`;
* `/tmp/q38-evidence-v7/a5-kda-v2-bang100/`;
* `/tmp/q38-evidence-v7/a5-kda-v2-soak/`.

The fresh-start eight-hour A5 native-256K soak did **not** reach its duration
gate.  It stopped in cycle 0 after 151.963 s: the first
`native-256k-thinking-tools` batch was still draining a cold 259,980-token
prompt when the provider logged `NaN detected in sampler: next_token_logits`.
At the first target-verify graph replay (batch size 4), all four requests
produced the repeated raw token-ID-0 signature and were rejected with HTTP
400 by the fail-closed canary.  The result is therefore `status=fail`, with
`errors=4`, zero externally returned non-finite values, and zero canary
detections in the summary because the guard rejected the corrupt requests.
The preserved failure bundle is
`/tmp/q38-evidence-v7/a5-kda-v2-soak8h-failed/` (result SHA-256
`2cdfd582b63714797f44c785e43d7151dc2c5e7e720e5b3d2c3add00fc435bee`, head
log SHA-256 `e2c5838223f734c876bcb0799204b1605baed773b3a8a0667e9b91da1abf2fae`,
worker log SHA-256
`94e47343912a2fee59523c4189b5278c7b6e863032a505b7ddea5c88ad6165`).

To identify the producer without hiding it behind the canary, the same A5
launch was repeated with `SGLANG_ENABLE_ASYNC_ASSERT=1` and
`SGLANG_LOG_DECODE_GRAPH_KEY=1`.  Rank 1 reached the first target-verify
replay at `key_size=1` and then raised
`NaN detected! draft_extend_for_decode (cuda_graph=True)`; the next Python
frame (`compute_spec_mrope_positions`) was only where the asynchronous CUDA
assert surfaced.  The worker exited with a device-side assert and head
`/health` remained 503.  No generated IDs were appended.  This cold-start
diagnostic is preserved in `/tmp/q38-evidence-v7/a5-async-cold-c1/` (worker
log SHA-256
`7c9f0c0c143bf657e35b5d7a16ed212c96b17a40adedb237ca63e9ae283b9294`, head
log SHA-256
`4c01d02c4dd37b84a0d0fcca8822ef80a576c6968b7281105f02b20e31e9cde2`).

The ownership boundary is consequently explicit: a generic fix for the
draft-extend/target-verify graph, state epoch, and finite-logit contract is an
SGLang engine change.  This repository owns the immutable downstream image,
profile toggles, temporary containment, raw-token quarantine, and evidence
gates until that upstream change is released and passes the same matrix.  A
deployment policy such as the 2,000 MHz cap, MTU/NCCL preflight, or serialized
prefill admission remains a Q38 profile/operations change.

As a second isolation arm, A8 kept the target-verify graph but forced the
independent NEXTN draft-decode graph eager (`Q38_DISABLE_DRAFT_DECODE_CUDA_GRAPH=1`)
with radix reuse disabled.  The worker still failed during SGLang's startup
warmup, before an external request, at
`NaN detected! draft_forward step 0`; the next call was the Triton
`draft_topk1_postprocess` kernel and the worker terminated with a CUDA
device-side assert.  The paired logs are preserved under
`/tmp/q38-evidence-v7/a8-draft-eager-cold/` (head
`b285a1d390cb60e5cffff063a382d70f6f1b840206651bc5aa7a972b913cc2bf`, worker
`7a5ea06a1d2d7e12d51fddc8911ddd3c66b84603aea8e1660eec25fdaa1c89df`).  This
rules out “draft CUDA Graph replay alone” as a sufficient explanation, but it
does not yet distinguish the eager speculative SGLang path from a QSA/GDN
numerical producer.  A0 is the next control arm.

The follow-up A1 arm made the eager boundary explicit: target and draft decode
CUDA Graphs were both disabled, radix reuse was disabled, and the same FP8
KV/native-262K image was started with `SGLANG_ENABLE_ASYNC_ASSERT=1`.  After
both ranks loaded the model and SGLang's default warmup began, rank 0 and rank
1 both raised `NaN detected! draft_forward step 0` in
`sglang.srt.speculative.eagle_worker_v2.EAGLEWorkerV2`, followed by the
Triton `draft_topk1_postprocess` device-side assert.  The service never became
healthy for an external request.  This further localizes the failure to the
eager speculative Qwen/SGLang integration (or a kernel it invokes), rather
than CUDA-Graph replay alone; it still is not sufficient to name QSA/GDN as
the producer.  The complete cold-start logs and hashes are under
`/tmp/q38-evidence-v7/a1-nextn-eager-cold/`:

* head log: `b57aa37dbec9fc3f2b531797504a153d6a13fa4f3c62de8ec1c7ef874d5a4db6`;
* worker log: `58511b586a8e4f4b004d82a0b4fc78e39f72f21e371eaf3d61ae49957d22d818`.

The ownership split is unchanged and now applies to the eager boundary as
well: the generic `EAGLEWorkerV2`/NEXTN state, scheduler, finite-logit, or
model-kernel correction belongs upstream in SGLang; Q38 retains the pinned
image, profile toggles, fail-closed canary/quarantine, and evidence gates.

## Graph boundary and performance evidence

The first paired A5 throughput run used the production all-graph policy and
the required fail-closed stream validation.  It failed correctness in one C1
trial (1 request) and one C6 trial (5 requests).  The server logged
`NaN detected in verify: target model logits` before the raw-token canary
rejected the repeated ID-0 runs.  The artifact is
`/tmp/q38-evidence-v7/a5-kda-v2-throughput/throughput-energy.json`; its rows
are not release measurements.

For isolation, the same image/profile was restarted with only
`Q38_DISABLE_TARGET_VERIFY_CUDA_GRAPH=1`.  The exact paired throughput run
then passed all 12 trials with no errors, no non-finite values, exact 256-token
prompts, and valid 2,000 MHz/MTU preflight.  Its medians were:

| Concurrency | Aggregate tok/s | Stream tok/s | Tokens/J | Acceptance |
| ---: | ---: | ---: | ---: | ---: |
| C1 | 27.73 | 27.74 | 0.805 | 0.350 |
| C2 | 48.26 | 28.33 | 1.586 | 0.380 |
| C4 | 62.04 | 20.67 | 1.993 | 0.399 |
| C6 | 86.80 | 17.82 | 2.829 | 0.396 |

The exact artifact is
`/tmp/q38-evidence-v7/a5-target-eager-throughput-exact/throughput-energy.json`
(SHA-256 `30eadfccf13598f0cef4db00fda830caba1ef06aed6dbcfa6a053f9ae5ca60f3`).
These eager rows are a correctness isolation result, not the production M7
candidate.  They remain below the recorded DeepSeek references (C1 72.9
stream / 1.481 tokens/J, C4 142.4 aggregate / 2.814 tokens/J, C6 177.3
aggregate / 3.421 tokens/J), so the performance release gate is open.

## Interpretation and remaining gates

The KDA overlay is a downstream Q38 integration/containment mechanism.  The
remaining all-graph verify NaN is in the generic SGLang speculative
worker/graph/state path; the repository can select an eager safety profile,
guard and quarantine corrupted lineages, and preserve evidence, but it must
not claim that the canary or KDA wrapper is the upstream numerical fix.

M6 remains open because the eight-hour soak failed before its duration gate;
the post-ready JIT audit and approved destructive recovery cases are also
still open.  M7 remains open until a
passing production A5 path (without disabling the production graph workload)
exceeds every DeepSeek C1/C4/C6 throughput and tokens/J threshold while
retaining the native-256K correctness gates.
