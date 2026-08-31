# Q38 engine implementation-v6 validation

Date: 2026-08-31 (Asia/Seoul)

This report records the v6 image after adding the KDA QSA finite-output
containment and the production-mode warmup/JIT audit contracts. The live
service used the A5 profile, FP8 E4M3 target/draft KV, `extra_buffer_lazy`,
NEXTN 3/1/4, TP=2, NCCL 2.30.7, CX7 MTU 9000, and the intentional 2000 MHz
clock cap.

## Image and source

* image: `qwen38-gb10-engine:implementation-v6`
* image ID: `sha256:7fae486de272a26758fbd0a4ea8edc299112ba2ed099eb71cb4f78d1ade5c40a`
* KDA kernel source SHA-256: `2c134578b73e4562f046de261c2d4cdd7ddf35e8ca292ee0aeebe3ba75cbbebb`
* the paired image was synchronized to `gx10-02@192.168.100.11` before launch

## Completed evidence

| Fixture | Result | Artifact |
| --- | --- | --- |
| Public SGLang #36537 thinking+tools plus non-thinking control | pass; exact raw IDs, exact tool call, no ID-0 run/NaN | `/tmp/q38-evidence-v10/a5-v6-issue-20260831/issue-36537-regression.json` |
| Paired warmup, nonthinking + thinking-tools, 128/1024/4096/16384 | pass; 8/8 requests, head/worker cache postconditions pass | `/tmp/q38-evidence-v10/a5-v6-paired-warmup-20260831/warmup.json` |
| Exact post-ready JIT audit, four-shape ladder | pass; no new/changed entries | `/tmp/q38-evidence-v10/a5-v6-jit-20260831/post-ready-jit-audit.json` |
| BANG-001, 132K cached + 165K fresh, C1→C2→C1 | pass; 100/100, exact counts, raw IDs observable, ID-0/NaN 0 | `/tmp/q38-evidence-v10/a5-v6-bang100-20260831/bang-001-summary.json` |
| Lifecycle matrix | normal/retract/retry/compaction/boundaries pass; abort/flush destructive cases skipped | `/tmp/q38-evidence-v10/a5-v6-lifecycle-20260831/bang-001-lifecycle.json` |
| Thinking-disabled SSE stream | pass; READY, finish, usage, `[DONE]` | `/tmp/q38-evidence-v10/a5-v6-stream-20260831/stream-smoke.json` |
| Thinking + structured tool call | pass; exact `lookup_release_note(qwen38)` and raw IDs | `/tmp/q38-evidence-v10/a5-v6-tool-20260831/tool-call-smoke.json` |

The native-256K mixed-traffic soak was started with exact tokenizer contracts,
concurrency four, and the paired preflight artifact
`/tmp/q38-evidence-v10/a5-v6-hardware-preflight-20260831.json`. It stopped
fail-closed after 16 cycles and 747.6808 seconds. The first failure was request
3 of the `50k-cache-growth` workload: both ranks logged `NaN detected in
sampler: next_token_logits`, and the raw-token boundary returned HTTP 400 for
the repeated ID-0 canary (`phase=decode`, positions `[0, 1, 2, 3]`). The final
artifact reports `status=fail`, `errors=4`, `raw_token_zero_detections=0`, and
`nonfinite_numeric_values=0`; those zero external observations are containment
postconditions, not a correctness pass. The preserved bundle is
`/tmp/q38-evidence-v10/a5-v6-soak-failed-20260831/` (summary SHA-256
`40bbaed4c9d729f20f63a8f455a6deb56f61dc3730b975fe975598c1bfaff2a8`).

## Implementation notes

The KDA direct and split-merge output paths now mask invalid normalizers and
non-finite output values to a finite zero vector. This is a numerical
containment boundary, not a claim that stale speculative metadata is repaired;
the raw-token canary still aborts and quarantines a request if corruption
reaches the provider boundary.

`warmup.py` now exercises both non-thinking and thinking-with-tools modes by
default. `jit_audit.py` remains fail-closed for arbitrary cache growth, while
explicitly documenting only Triton's shape-specialized
`causal_conv1d_fwd/update_kernel` artifact family as unbounded. Any other
post-ready compiler entry remains an audit failure.

## Gates still open

M6 is not closed until a native-256K eight-hour soak passes without a sampler
NaN/canary failure, full destructive
recovery authorization/evidence, complete QSA reference matrix, and lifecycle
release evaluation are reviewed. M7 is not closed until fixed-2000MHz C1/C4/C6
throughput and output-tokens/J exceed the DeepSeek references; the bounded v5
and earlier A5 diagnostics were below those references and do not count as a
pass.
