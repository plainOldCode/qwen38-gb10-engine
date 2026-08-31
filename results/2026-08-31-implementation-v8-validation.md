# Q38 engine implementation-v8 validation

Date: 2026-08-31 (Asia/Seoul)

This report records the paired `implementation-v8` candidate after the
source/image provenance check. It is a downstream qualification result, not a
claim that the remaining SGLang speculative graph/state defect is fixed.

## Fixed runtime identity

* image: `qwen38-gb10-engine:implementation-v8`
* local and worker image ID:
  `sha256:8629b50e281d4f69554fbb10b6070038627ede795f44bc4e0721ee0a0a2cc8b7`
* model: `RadixArk/Qwen3.8-Flash-Next-NVFP4`
* context: native 262,144 tokens (Hermes soft cap 256K)
* target/draft KV: FP8 E4M3
* speculative configuration: NEXTN 3/1/4 (resolved by SGLang as EAGLE)
* Mamba state: float32; radix policy: `extra_buffer_lazy`
* TP: 2 across the two DGX Spark GB10/SM121 nodes
* observed clocks: head 1,982 MHz, worker 1,969 MHz; configured ceiling 2,000 MHz
* CX7 MTU: 9,000 on `enp1s0f0np0` on both nodes
* runtime NCCL: 2.30.7; paired library SHA-256:
  `fc7ea66334edbc934aa25959b9907dbb2b91a1d2485beff18839afc45cbc08d0`
* `/opt/q38-engine` inventory: 121 files, digest
  `638b931198b9904c8e88ce53ed32e0a99a9aae4267856330e20ed18318184bc2`

The strict provenance artifact is
`/tmp/q38-evidence-v10/a5-v8-provenance-20260831/provenance.json` (SHA-256
`18dba51fe7594011663a9da8da3ac4fab26b13691be491d55b5ed46a384f0ebd`). The
paired launch identity is retained in
`/tmp/q38-evidence-v10/a5-v8-relaunch-20260831/launch-a5-production-fp8.json`.

## Bounded correctness and operations evidence

| Gate | Result | Artifact (SHA-256) |
| --- | --- | --- |
| Issue #36537 thinking+tools and non-thinking control | pass; exact rendered counts, exact tool call, raw IDs, no ID-0/non-finite values | `/tmp/q38-evidence-v10/a5-v8-validation-20260831/issue/issue-36537-regression.json` (`283dbbb36471751c1324041caff7877877f976b9f32a84fea7612553e36a8b97`) |
| Two-mode shape warmup, 128/1,024/4,096/16,384 | pass; 8/8 exact prompt contracts, no request/non-finite errors, both cache postconditions unchanged | `/tmp/q38-evidence-v10/a5-v8-validation-20260831/warmup-exact/warmup.json` (`00e45c9d7c9170e3d1b407c58a00723e07e8e9ae1c60a07f08a48311fb69de45`) |
| Post-ready JIT audit | pass; exact shape ladder, no unexpected or changed cache entries on either rank | `/tmp/q38-evidence-v10/a5-v8-validation-20260831/jit-exact/post-ready-jit-audit.json` (`d6aa183e16dc5f7298b9ffaca989696be5f2bc95d8f765f3e54cb367907b43b1`) |
| QSA numerical parity | pass; BF16/FP8 GQA prefill/chunk, empty-selected-KV, MQA prefill/decode; finite outputs | `/tmp/q38-evidence-v10/a5-v8-validation-20260831/qsa-parity/qsa-parity.json` (`35461fd6152cdd35a68737b978ee589c84415655433d8b65fa849b914fbe9de8`) |
| BANG-001 | pass; 100/100 exact cycles, including former v7 cycle-90 boundary; raw IDs observable, ID-0/non-finite count 0 | `/tmp/q38-evidence-v10/a5-v8-validation-20260831/bang100-v8-pty/bang-001-summary.json` (`9cf600c59a77d09324080b0dda79abf942a161b48dd45eb29aa32ee5284262ef`) |
| Thinking-disabled stream contract | pass; READY, finish reason, usage, done sentinel | `/tmp/q38-evidence-v10/a5-v8-validation-20260831/stream-exact/stream-smoke.json` (`dc7d63bce520b670dd4d1aeb8106ae71011b47f7302084e016e70df13ad593f4`) |
| Thinking + structured tool contract | pass; exact `lookup_release_note({"component":"qwen38"})`, 53 exact IDs, no ID-0/non-finite values | `/tmp/q38-evidence-v10/a5-v8-validation-20260831/tool-exact/tool-call-smoke.json` (`6c8658b771378a2f77b3c9b5973607e8ef4ebbf91e7fa598349ebaf988686799`) |

The runtime log reports `max_mamba_cache_size=32` and four state slots per
request, so the effective request capacity is **8**, not the configured
admission ceiling of 28. C6 is therefore within the measured state capacity;
the profile value must not be reported as effective concurrency.

## Throughput and energy gate

The paired exact-tokenizer run used 256 input tokens, 128 output tokens, three
trials per concurrency, and the fixed 2,000 MHz cap. All 12 requests had exact
token counts, zero errors, zero non-finite values, and passed the hardware
preflight. The artifact is
`/tmp/q38-evidence-v10/a5-v8-validation-20260831/throughput-v8/throughput-energy.json`
(SHA-256 `02d557e3198a79a5777a5714215f6d40941bf9f7704d6e0355af723792645f01`).

| Concurrency | stream tok/s median | aggregate tok/s median | tokens/J median | acceptance median |
| ---: | ---: | ---: | ---: | ---: |
| C1 | 31.90 | 31.89 | 0.875 | 0.467 |
| C2 | 28.81 | 44.18 | 1.367 | 0.434 |
| C4 | 23.97 | 78.38 | 2.270 | 0.496 |
| C6 | 18.88 | 82.39 | 2.559 | 0.440 |

These rows are valid measurements, but they do not close M7. They are below
the recorded DeepSeek references (C1/C4/C6 aggregate 72.9/142.4/177.3 tok/s
and 1.481/2.814/3.421 tokens/J), and C1 is below the representative Hermes
40 tok/s requirement. No DeepSeek-beating performance claim is made.

The repository release-gate audit was run against the v8 BANG, stream, tool,
issue, QSA parity, JIT, warmup, provenance, and throughput artifacts. It
correctly returned `passed=false`: lifecycle and native-256K soak reports were
not supplied, and every DeepSeek-relative throughput/energy threshold plus the
Hermes C1 minimum remained unmet. The audit artifact is
`/tmp/q38-evidence-v10/a5-v8-validation-20260831/release-gate-v8-advanced/release-gate.json`
(SHA-256 `6a6998efb26c7c10b69ab2183afac0d7c761578290c42777612cb8b086eb24ba`).
All supplied issue/QSA/JIT checks pass; the failed correctness checks are
explicitly limited to the absent lifecycle and soak reports.

## What remains open

The v8 BANG and bounded fixtures prove that the containment and state-slot
changes survive the former short-cycle boundary. They do not prove long-run
stability: the required fresh native-256K mixed-traffic eight-hour soak was
not run to completion on v8. The previous v7 soak remains a preserved failure
at cycle 90/91 with sampler `next_token_logits` NaN on both ranks and four
fail-closed repeated-ID-0 responses. The pre-soak v8 service logs are retained
under `/tmp/q38-evidence-v10/a5-v8-validation-20260831/service-before-soak/`.

The upstream status is equally important. SGLang [issue #37111](https://github.com/sgl-project/sglang/issues/37111)
reports the same GB10 TP2 QSA+NEXTN decode-graph semantic corruption while
eager execution passes, and [issue #37052](https://github.com/sgl-project/sglang/issues/37052)
reports the dual-rank invalid-probability/NaN failure under the full decode
graph. The Q38 repository therefore keeps graph/state
containment, raw-token quarantine, profile gating, and evidence ownership;
the generic graph/state or numerical correction belongs upstream. The local
v8 patches remain isolation candidates and must not be presented as a generic
SGLang fix.

M6 remains open pending a successful native-256K soak and approved full
lifecycle/recovery evidence. M7 remains open pending a correctness-passing
run that exceeds the DeepSeek throughput and tokens/J references at 2,000 MHz.
