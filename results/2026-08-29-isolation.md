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

## Current service state

The new engine is currently left running as **A4 (`NEXTN + radix/GDN,
decode-graph off`)** on `q38-engine-head` and `q38-engine-worker`.  `/health`
and `/v1/models` are reachable, the API is idle, and the legacy containers
`qwen38-flash-next-head`/`qwen38-flash-next-worker` remain untouched.  A5 is
not promoted until the combined graph+radix path has a fix and a fresh native
256K soak.
