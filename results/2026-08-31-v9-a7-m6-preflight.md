# 2026-08-31 v9 A7 M6 preflight slices

Status: preflight slices pass; native-256K eight-hour soak is still running.

On the fresh v9 A7 service (`sha256:505599d44c2c7759d623d41e9e7732f0498fb064c3b655b850d976c6fc7c3050`), the following current-image checks passed:

* paired warmup at 128/1,024/4,096/16,384 exact-token shapes;
* post-ready JIT audit with zero new or changed cache entries on both ranks;
* streaming SSE contract with thinking enabled;
* exact structured tool call with raw IDs and exact provider counts;
* complete ten-case lifecycle matrix, including the explicitly destructive
  abort and cache-eviction/flush controls;
* the bounded mixed-context soak recorded separately in
  `results/2026-08-31-v9-a7-bounded-soak.md`.

Artifacts are retained outside git under `/tmp/q38-evidence-v5/`:
`warmup-v9-paired2/`, `jit-audit-v9/`, `stream-v9/`, `tool-v9/`, and
`lifecycle-v9-full/`.

These slices do not close M6 until the native-256K soak reaches 28,800 seconds
with no errors/non-finite values/repeated raw token-ID-0 runs. M7 remains open
until the passing production A5 path exceeds the fixed DeepSeek C1/C4/C6
throughput and tokens/J references.
