# Q38 engine implementation-v7 candidate validation

Date: 2026-08-31 (Asia/Seoul)

This report records the v7 correctness-isolation candidate for the residual
SM121 speculative-state failure. The A5 service uses FP8 E4M3 target/draft KV,
`extra_buffer_lazy`, NEXTN 3/1/4, native 262,144 context, TP=2, NCCL 2.30.7,
CX7 MTU 9000, and the intentional 2000 MHz clock cap on both Sparks.

## Source and image

* image: `qwen38-gb10-engine:implementation-v7`
* image ID: `sha256:d93dcb2465c5c217495abe48c00f049da8fc5501bd4e2d791a7cd3df06fe7fdd`
* patch: `015-q38-safe-mamba-commit-indices`
* patched `spec_utils.py` SHA-256:
  `2e2ea0bbae33c25a4ef944cfac9706d036cb8a9346a45b10b7b6565931988b89`
* paired preflight SHA-256:
  `b0ad8ef605fde011dd22d88e6d367f4bec6f65c100adb12fe05f8df64d9e160c`

Patch 015 removes the fused CUDA `fused_commit_track_indices` fast path from
`_verify_commit_step_indices` and retains the explicit Torch index derivation.
Current SGLang main uses the same non-fused shape; this is a correctness
isolation candidate, not a performance claim.

## Completed bounded evidence

| Fixture | Result | Artifact/hash |
| --- | --- | --- |
| Public #36537 thinking+tools and non-thinking control | pass; exact raw IDs/tool call, no ID-0/NaN | `/tmp/q38-evidence-v10/a5-v7-validation-20260831/issue/issue-36537-regression.json` (`8923be6f3d962bf15353a4d05730fc87ab6908472cf2cd296be36646968a38a3`) |
| Paired warmup, nonthinking + thinking-tools, 128/1024/4096/16384 | pass; 8/8 and cache postconditions | `/tmp/q38-evidence-v10/a5-v7-validation-20260831/warmup/warmup.json` (`9dd878228024afada0eea5b5d14b0e2369d2e6cbc8fbd1247fa0494dd771567e`) |
| Exact post-ready JIT audit | pass; no new/changed entries | `/tmp/q38-evidence-v10/a5-v7-validation-20260831/jit/post-ready-jit-audit.json` (`ad9dcbcca7a163b497a270f53d40a9156d4362c0999c9d625db06c07a330dfd9`) |
| Exact BANG-001, 132K cached + 165K fresh, C1→C2→C1 | pass; 100/100, exact counts, raw IDs, ID-0/NaN 0 | `/tmp/q38-evidence-v10/a5-v7-validation-20260831/bang100/bang-001-summary.json` (`395337678c23a0d610360bce2ebc0773cd451aed41c90dc217ac74857f2af2bc`) |
| Lifecycle matrix | non-destructive cases pass; abort/cache-eviction explicitly skipped | `/tmp/q38-evidence-v10/a5-v7-validation-20260831/lifecycle/bang-001-lifecycle.json` (`d11eb34760c3238d8706dad5c83440b6141061f8aec930a5e52b448e8047f3c2`) |
| Thinking-disabled stream smoke | pass; READY/finish/usage/DONE | `/tmp/q38-evidence-v10/a5-v7-validation-20260831/stream/stream-smoke.json` (`27f086541c58aa3d51e52b269f25afaa6f06d16abd6e41069ce0d7d54e2170de`) |
| Thinking + structured tool smoke | pass; exact `lookup_release_note(qwen38)` | `/tmp/q38-evidence-v10/a5-v7-validation-20260831/tool/tool-call-smoke.json` (`d42e4c0e97fd99958b5922fe65130bffd7b3b6d4643870335532f4d75041914d`) |

## Native soak status

The exact-tokenizer, concurrency-four native-256K mixed soak was started from
the warmed v7 A5 service with an eight-hour duration. Its manifest reports
native context 262,144, exact prompt counts, and `prompt_budget_ok=true`. It
failed closed after 91 cycles / 360 raw-token responses and 4 request errors
at 4,141.8368 seconds. The first failure was cycle 90, workload
`120k-thinking`, request index 1. Both ranks logged a sampler
`next_token_logits` NaN; the four affected decode results were then rejected
by the raw-token canary before append/cache publication with HTTP 400. The
raw-token evidence is therefore `raw_token_zero_detections=0` and
`nonfinite_numeric_values=0` in the returned responses, but those are
containment postconditions, not a correctness pass.

The failure bundle (copied before any restart) is
`/tmp/q38-evidence-v10/a5-v7-soak-failed-20260831/`. Its progress and summary
are `status=fail`, `stop_reason=request-error`, `cycles=91`, and the first
failure records the repeated raw IDs at decode positions `[0, 1, 2, 3]`.
The v6 comparator failed after 16 cycles at `50k-cache-growth`; v7 survives
that earlier boundary but does not close the later 120K-thinking recurrence.

## Open gates

M6 still requires a new corrected eight-hour soak, full destructive recovery
authorization/evidence, and the complete optimized QSA/reference matrix. The
v7 pure-Torch commit-index isolation is not sufficient: the remaining fault
is still in the SGLang speculative graph/state or numerical path. M7 requires
a correctness-passing A5 performance run that strictly exceeds the DeepSeek
C1/C4/C6 throughput and tokens/J references at fixed 2000 MHz; no v7
performance claim is made here.
