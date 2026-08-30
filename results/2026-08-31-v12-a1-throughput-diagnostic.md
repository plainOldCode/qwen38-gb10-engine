# 2026-08-31 v12 A1 throughput diagnostic

Status: operational diagnostic only; not an M7 release result.

The paired `qwen38-gb10-engine:scheduler-guard-v12` A1 service was measured
with NEXTN 3/1/4, target/draft CUDA Graphs disabled, radix reuse disabled, FP8
E4M3 KV, native context 262,144, and the intentional 2,000 MHz cap. The
read-only preflight passed: head/worker SM clocks were 1,982/1,969 MHz and
both CX7 links reported MTU 9000. Three trials were run at each concurrency
with 256 input and 128 maximum output tokens.

| Concurrency | Median aggregate tok/s | Median stream tok/s | Median tokens/J | Median spec acceptance |
| ---: | ---: | ---: | ---: | ---: |
| C1 | 25.16 | 25.17 | 0.825 | 0.375 |
| C4 | 59.25 | 18.41 | 2.151 | 0.430 |
| C6 | 75.76 | 16.16 | 2.728 | 0.457 |

All requests returned without HTTP/SSE errors or non-finite metrics. The
host does not have the optional Transformers tokenizer dependency, so this
run used the documented four-character prompt estimate and is intentionally
marked `status=fail` by the harness; its raw artifact is
`/tmp/q38-evidence-v6/a1-throughput-diagnostic/throughput-energy.json`.
Consequently these numbers are a diagnostic baseline, not exact-token M7
evidence and not a DeepSeek comparison.
