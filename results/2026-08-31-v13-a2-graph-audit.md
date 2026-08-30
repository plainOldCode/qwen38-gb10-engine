# 2026-08-31 v13 A2 target-graph long-context audit

Status: diagnostic classification; M6 and M7 remain open.

The corrected rendered-prompt harness was rebuilt into
`qwen38-gb10-engine:scheduler-guard-v13` and synchronized to both Sparks.
The immutable image ID was
`sha256:88536a31e938d0573a23125956299be3b19a957954a8fb6b785b588981ec1b42`.
The direct launcher used profile `a2-target-graph` with native context
262,144, FP8 E4M3 KV, target decode CUDA Graphs, NEXTN/speculation disabled,
radix reuse disabled, 1,024-token chunked prefill, and the intentional
2,000 MHz clock cap. Runtime logs report NCCL 2.30.7. The run used
`--skip-hardware-preflight`, so it is not a paired clock/MTU gate result.

## Prompt contract

The first workload was an exact rendered Qwen chat-template prompt, not a raw
user-content estimate:

* rendered prompt: 259,980 tokens;
* raw user-content tokens: 259,657;
* fitted input budget: 260,992 tokens;
* completion reserve: 128 tokens, plus the 1,024-token safety margin;
* native input budget: 262,016 tokens; `prompt_budget_ok=true`.

The same exact-tokenizer manifest marked all eight traffic classes within the
native context. A server `/v1/tokenize` check returned 259,991 for the first
rendered prompt versus 259,980 in the harness; the 11-token difference is
inside the deliberate 1,024-token safety margin and is not treated as an
exact-count identity claim.

## Result

The 1,200-second diagnostic stopped after the first cycle at 592.77 seconds:

| Field | Value |
| --- | ---: |
| cycles / target duration | 1 / 1,200 s |
| request errors | 2 |
| first failing workload | `native-256k-thinking-tools` |
| first failing request | cycle 0, request index 1 |
| response/raw-ID observations | 0 / 0 |
| non-finite provider values | 0 (the requests were rejected before a response) |
| stop reason | HTTP 400 request error |

The server-side raw-token canary rejected repeated token ID 0 at decode
position 0 for both affected request IDs and returned HTTP 400 before the IDs
could be appended or detokenized. This is a contained correctness failure,
not a successful response containing a literal `!` token.

## Graph and numerical timeline

The paired rank logs contain 138 target decode-graph replay records each
(276 combined), all in `DECODE` mode. On each rank the observed bucket
sequence was key size 1 during warmup, key size 4 at the failing batch, then
key size 2 and key size 1 as requests were removed. All three logged decode
batches reported `cuda graph: True`; the server logged 34.04 token/s for the
two-request batch and 27.81 token/s after shrinking to one request. These
throughput lines are operational log observations only and are not M7
measurements.

The first sampler warning occurred during the long prefill at 22:08:03 UTC:
`NaN detected in sampler: next_token_logits`. The repeated-zero canaries
occurred later at 22:15:55 UTC, immediately around target key-size-4 graph
replay. The ordering is important: the audit shows a numerical anomaly before
the final graph/decode canary, so it does not establish that the key-size-4
replay caused the first NaN. `scripts/graph_audit.py` intentionally reports
the nearest captured replay as a correlation signal, not kernel root-cause
proof.

## Classification and ownership

This arm keeps target CUDA Graph replay while removing NEXTN/speculation and
radix reuse, yet reproduces the native-context NaN/ID-0 failure. Together with
the A0/A1/A8 isolation results, this makes the target graph/state or its
QSA/Mamba metadata handoff the strongest current trigger. It still does not
identify one kernel or prove a specific SGLang defect.

The Q38 repository owns the profile contract, rendered-token admission bound,
raw-token canary/quarantine, patch ordering, launch containment, and forensic
artifacts. A generic state/epoch, scheduler, CUDA-Graph replay, or QSA
semantic correction must be implemented and regression-tested in upstream
SGLang; a pinned downstream patch may be carried here until that fix lands.

## Artifacts

Raw soak JSON, exact manifest, paired rank logs, and the graph audit are
preserved under:

`/tmp/q38-evidence-v6/a2-v13-graph-audit/`

The service was stopped after artifact capture with the approved direct
lifecycle command. No M6 eight-hour soak or M7 tokens/J comparison is inferred
from this diagnostic.
