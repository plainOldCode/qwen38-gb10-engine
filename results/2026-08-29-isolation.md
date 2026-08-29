# 2026-08-29 live isolation review

This is a reviewed, redacted summary of the profile isolation run on the
paired DGX Spark nodes.  It records raw-token observations only; no Hermes
conversation or credential is included.

## Common runtime

- image: `qwen38-gb10-engine:finite-metrics`
- paired image ID: `sha256:8ed63492d349033a350b971afc68836d75043bba27ecd95b9d432895a79789fd`
- NCCL runtime: `2.30.7`, SHA-256 `fc7ea66334edbc934aa25959b9907dbb2b91a1d2485beff18839afc45cbc08d0`
- model: `RadixArk/Qwen3.8-Flash-Next-NVFP4`, native context `262144`
- clock cap: `2000 MHz` on both nodes (preflight passed)
- CX7 MTU: `9000` on both links (preflight passed)
- target and draft KV: FP8 E4M3; the server still warns that no explicit
  scaling factors were supplied and defaults them to `1.0`

## Raw-token isolation probe

The probe used four concurrent thinking/no-tool requests with a 120K target,
`return_token_ids=true`, and 32 output tokens.  The host-side tokenizer was
not available for this ad-hoc probe, so it is diagnostic evidence rather than
an exact-count release artifact.  Every completed row below had 32 IDs,
`completion_tokens=32`, `nonfinite=0`, and no generated ID `0` unless noted.

| profile | graph | NEXTN | radix/GDN | result |
| --- | --- | --- | --- | --- |
| A0 oracle | off | off | off | all rows valid; no zero IDs |
| A1 eager | off | on | off | all 4 rows valid; no zero IDs |
| A2 target graph | on | off | off | all 4 rows valid; no zero IDs |
| A3 graph+NEXTN | on | on | off | all 4 rows valid; no zero IDs |
| A4 radix eager | off | on | on | all 4 rows valid; no zero IDs; repeated-prefix rows reported `cached_tokens=179200` |
| A5 production | on | on | on | **failed**: the prior finite-image probe returned 64 IDs all equal to `0` (`!`) for four 120K thinking/no-tool requests |

A5 also stopped the native-256K soak at cycle 11 after one raw zero
detection.  A0–A4 being clean while A5 is corrupt points at the combined
decode-graph plus radix/GDN state path **or** an A5 capacity-dependent state
mapping: A0–A4 use `max_running_requests=8`, whereas A5 uses the intended
`28`-request pool.  A capacity-matched combined arm is still required before
claiming a single component as the cause.

## Additional bounded evidence

- A4 BANG-001 three-cycle diagnostic: 3/3 cycles completed with the tokenizer
  loaded inside the runtime image (cycle times `78.07s`, `3.96s`, `3.52s`),
  exact prompt/provider counts, raw zero detections `0`, and nonfinite values
  `0`.  This is bounded evidence only; it is not the required 100-cycle or
  eight-hour release run.
- A5 previously completed BANG-001 100-cycle evidence, lifecycle matrix,
  stream/tool smoke, and warmup with finite provider metrics, but the native
  256K raw-token failure keeps M6 closed.
- Existing A5 throughput evidence remains below the recorded DeepSeek
  references; no DeepSeek-beating claim is made here.

## Current service state at the time of the finite-image run

The finite-image isolation run left the service on **A4 (`NEXTN + radix/GDN,
decode-graph off`)**. That historical state is superseded by the raw-canary
validation below; it is retained to preserve the original isolation evidence.

## 2026-08-29/30 raw-canary boundary validation

The two repository-owned containers were explicitly stopped and replaced with
the same `qwen38-engine:raw-canary2` image on both nodes:

- image ID: `sha256:43b083513734d72215513fe8870a465133c81b08014765244881d18c0b81ccc9`
- runtime patch postcondition SHA:
  `93b52968e58d377a6ed893b0e300fcd5eb6a6cbbc19b3c4bb13b1cc387f72fae`
- NCCL runtime: `2.30.7`, SHA-256
  `fc7ea66334edbc934aa25959b9907dbb2b91a1d2485beff18839afc45cbc08d0`
- profile: `a5-production-fp8`, requested `max_running_requests=28`, native
  context `262144`, FP8 E4M3 KV, clock cap `2000 MHz`

The exact-tokenizer 120K thinking/no-tool probe returned 4/4 successful
concurrent rows, 32 exact IDs per row, raw zero detections `0`, and
non-finite values `0`. The exact-tokenizer C1→C2→C1 BANG diagnostic then
completed 3/3 cycles: cached prompt `120000`, fresh prompt `150008`, exact
response counts, raw zero detections `0`, and non-finite values `0`. This
confirms the new pre-detokenization boundary is active on the live image; it
does not replace the required 100-cycle/native-256K or eight-hour soak. The
runtime allocator exposed graph buckets through batch 7 during this launch,
so no 28-request capacity claim is made.

The same image then completed the required bounded BANG-001 repetition at
100/100 cycles. The exact-tokenizer artifact recorded cached prompt `120000`,
fresh prompt `150008`, `token_count_exact=true`,
`raw_token_ids_observable=true`, `response_token_count_exact=true`,
`detections=0`, and `nonfinite_numeric_values=0`. Cycle elapsed times stayed
between 3.02 s and 3.87 s after the initial two warmup cycles. This closes the
100-cycle synthetic BANG gate for this workload shape; the native-256K and eight-hour
mixed-context gates are still separate requirements.

A bounded native-context probe on this image also completed 1/1 cycle with an
exact 256000-token prompt, exact response count, raw IDs observable, zero
detections, and zero non-finite values. The tokenizer fitting helper may emit
an intermediate >256K length warning while searching for the exact repeated
body; the submitted request and provider usage were 256000 tokens.

The one-cycle live lifecycle matrix also passed normal completion,
disconnect/health, retract/continue, immediate retry, C4→C1,
effective-max→C1, tracking-boundary, and page-boundary cases. Abort-all and
cache-flush cases were intentionally not invoked in this run because they are
destructive controls requiring a separate operator-approved experiment.
