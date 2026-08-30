# Graph-path isolation summary (diagnostic, not a release pass)

This diagnostic holds FP8 E4M3 target/draft KV, SM121 packed Triton QSA,
Mamba float32, radix reuse off, TP=2, and the intentional 2000 MHz cap fixed.
Only the speculative graph path is changed. The service image was
`qwen38-gb10-engine:graph-isolation-v1`; the raw artifacts remain outside git
under `/tmp/q38-evidence-v3/`.

| arm | target verify graph | draft decode graph | NEXTN | C6 request errors | non-finite values |
| --- | --- | --- | --- | ---: | ---: |
| all graph (A3, 2/2) | on | on | on | reproduced | reproduced |
| draft eager (A8 equivalent, 2/2) | on | off | on | 0/5 trials | 0 |
| target eager (2/2) | off | on | on | 0/5 trials | 0 |

The draft-eager arm's *short, non-thinking diagnostic* C6 medians were 84.93 aggregate tok/s, 17.28 stream
tok/s, and 2.878 tokens/J. The target-eager arm's medians were 86.79 aggregate
tok/s, 17.26 stream tok/s, and 2.818 tokens/J. These were bounded diagnostics
with `--skip-hardware-preflight`; they are not M6/M7 performance evidence.

The all-graph logs contain `NaN detected in verify: target model logits` and
the repeated raw token-ID-0 canary. Both one-graph-off arms stayed finite. This
localizes the current incident to the NEXTN/graph state interaction, while
leaving the generic SGLang root cause open. Until an upstream regression fix is
released and validated, `a4-nextn-radix-eager` remains the correctness-first
operational fallback and `a8-nextn-draft-eager` remains diagnostic only.

## Long-context falsification of A8

The `a8-nextn-draft-eager` profile was then tested on the rebuilt paired
`qwen38-gb10-engine:graph-isolation-v2` image with the exact tokenizer, 120K
context target, 33K fresh tail, and thinking/tools BANG protocol. It failed at
cycle 0 (`c1-warm`) when the raw-token canary rejected a repeated ID-0 decode:

```
Q38 raw token canary detected repeated token id 0 loop; refusing to append generated IDs
(phase=decode, positions=[0, 1, 2, 3])
```

Artifact: `/tmp/q38-evidence-v3/graph-isolation-v2-a8-bang3/bang-001-summary.json`.
Paired logs: `/tmp/q38-evidence-v3/graph-isolation-v2-a8-transition/`.
The run completed zero cycles and is a correctness failure. Disabling only
the draft-decode graph is therefore insufficient for long thinking/tools
traffic; A8 remains diagnostic only and A4 remains the correctness-first
fallback while the generic SGLang graph/state fix is developed.

## A4 fallback recovery check

Following the A8 failure, the paired service was restarted on
`graph-isolation-v2` with `a4-nextn-radix-eager` (NEXTN 3/1/4, radix/GDN reuse,
all decode graphs off, FP8 E4M3 KV, native 262,144 context, 2000 MHz cap).
Streaming and deterministic structured tool-call smoke both passed with zero
non-finite values and no repeated ID-0 run. A fresh paired three-trial C6
diagnostic had zero request errors and zero non-finite values, with medians of
92.89 aggregate tok/s, 20.30 stream tok/s, and 3.225 output tokens/GPU-rail-J;
clock/MTU preflight also passed. The raw artifact is
`/tmp/q38-evidence-v3/graph-isolation-v2-a4-c6-exact/throughput-energy.json`.

The non-destructive `normal-completion` and `tracking-boundary` lifecycle
probes on the same A4 service also passed with raw IDs observable, no repeated
zero, and zero non-finite values; artifacts are under
`/tmp/q38-evidence-v3/graph-isolation-v2-a4-lifecycle-normal/` and
`/tmp/q38-evidence-v3/graph-isolation-v2-a4-lifecycle-tracking/`.

Using the tokenizer mounted in the head container, the same 120K context +
33K fresh tail thinking/tools workload passed after a cold `/flush_cache`
(1/1) and across the warm 3-cycle check.  The exact-tokenizer 100-cycle
C1→C2→C1 BANG run then passed 100/100 cycles with raw IDs observable,
`detections=0`, and `nonfinite_numeric_values=0`:
`/tmp/q38-evidence-v3/graph-isolation-v2-a4-bang100-thinking-tools/`.
This is a correctness fallback result, not the required eight-hour soak or a
DeepSeek-relative performance pass.

The harness intentionally marked the artifact non-release because the host
did not have the optional Transformers tokenizer (`token_count_exact=false`),
and the measured values remain below the DeepSeek C6 reference. This confirms
operational recovery only; it does not close M6 or M7.

## Speculative mixed-prefill isolation

A2 (target-only graph) passed the cold exact-tokenizer long-context BANG test.
A1 (NEXTN eager, radix disabled) reproduced the fault only when the two long
prefills overlapped: a sampler NaN preceded the ID-0 canary on the second
request, while a single 120K request remained finite.  Adding only
`--prefill-max-requests 1` serialized the prefill scheduler and made A1 pass
1/1; the same guard made A8 (target graph on, draft graph eager, radix off)
pass 1/1.  Artifacts are under
`/tmp/q38-evidence-v3/graph-isolation-v2-a1-cold-bang1/`,
`/tmp/q38-evidence-v3/graph-isolation-v2-a1-serial-cold-bang1/`, and
`/tmp/q38-evidence-v3/graph-isolation-v2-a8-serial-cold-bang1/`.

The result points to speculative mixed-prefill/state overlap as the next
SGLang scheduler regression candidate.  It is a containment diagnostic until
the production graph arm and the full lifecycle/soak matrix pass.

The same serialization guard on A5 made the cold long-context BANG request
pass, but a short C6 probe still returned five request errors and a target
verify NaN.  Thus this guard addresses one recurrence condition; it is not a
replacement for the C6 graph-state fix.  A7 is now stricter than the original
cap: target graphs remain only through C5, the independent NEXTN draft graph
is forced eager, and C6+ falls back to eager target execution.

## Rebuilt image and A4 recovery smoke

The scheduler-guard changes were built as
`qwen38-gb10-engine:scheduler-guard-v1`
(`sha256:6075d0bf606f8573e0a6a433dc9050e197422da912e8e7309d326ef68a1fd630`)
and synchronized to the worker. The direct launcher verified paired image
identity, NCCL 2.30.7 parity, the 2000 MHz cap, and MTU 9000 before starting
the Q38 containers. A4 is serving with native 262144 context and both
prefill/decode CUDA Graph paths disabled.

The rebuilt A4 exact-tokenizer thinking/tools BANG smoke (120K cached + 33K
fresh, cold flush) passed 1/1 with raw IDs, zero repeated-zero detections,
and zero non-finite values. Artifact:
`/tmp/q38-evidence-v3/graph-isolation-v3-a4-rebuild-cold-bang1/`.

A head-only diagnostic C6 run (no worker SSH key in the container, therefore
not a paired power result) had exact prompts, zero request errors, and zero
non-finite values: aggregate 24.17/42.27/56.13 tok/s and head-rail
1.747/2.365/3.172 tokens/J at concurrency 1/2/4. Artifact:
`/tmp/q38-evidence-v3/graph-isolation-v3-a4-rebuild-c6/`.

## A4 QSA parity and full lifecycle evidence

The rebuilt A4 runtime-image parity fixture passed all seven CUDA checks with
finite results: BF16 sparse-GQA prefill/chunk-prefill, FP8 E4M3
sparse-GQA prefill/chunk-prefill, the SM121 empty-selected-KV boundary, and
MQA prefill/decode. The fixture covered prefill/decode/verify phases, batch
1/2/4/6 transitions, page size 64, tracking interval 64, pointer alignments
16/32/64, and context boundaries 63/64/65, 127/128/129, and 255/256/257.
The largest sparse-GQA error was 0.015625; the empty-KV result was exactly
zero; and MQA errors were below 1e-6. Raw artifact:
`/tmp/q38-evidence-v3/graph-isolation-v3-a4-qsa-parity/qsa-parity.json`.

The same service passed the complete one-cycle lifecycle matrix (10/10):
normal completion, disconnect, abort-all, retract/continue, immediate retry,
cache eviction/flush, C4-to-C1, effective-max-to-C1, tracking boundary, and
page boundary. Every case reported `status=pass`, zero non-finite values, and
the service stayed healthy after each control. Raw IDs are intentionally not
observable after a client disconnect or an interrupted streaming control; the
matrix records that scope explicitly and verifies health/control semantics.
Raw artifact:
`/tmp/q38-evidence-v3/graph-isolation-v3-a4-lifecycle-full/bang-001-lifecycle.json`.

This is diagnostic A4 fallback evidence, not a release result: the native-256K
eight-hour soak and DeepSeek-relative throughput/energy gates remain open.
