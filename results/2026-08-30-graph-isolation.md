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
