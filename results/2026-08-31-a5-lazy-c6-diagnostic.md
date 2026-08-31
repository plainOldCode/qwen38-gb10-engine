# 2026-08-31 A5 lazy-radix C6 diagnostic

Status: diagnostic classification; M6 and M7 remain open.

This run evaluates the profile-level mitigation derived from the latest
SGLang #36537 investigation. A5 keeps NEXTN and target/draft CUDA Graphs
enabled, radix reuse enabled, and changes only Mamba/GDN radix-state
materialization from eager `extra_buffer` to `extra_buffer_lazy`.

## Provenance and protocol

| Field | Value |
| --- | --- |
| Repository revision at launch | `cd1fb3118f10b62f628b04faeb8be8fb8c4fbecb` (working tree contained the lazy-profile edits) |
| Image | `qwen38-gb10-engine:implementation-v1`, `sha256:90e47e29a55be7101a18455ee77bf224a2588cd7413fb9526de345c8e736948b` |
| Model snapshot | `RadixArk/Qwen3.8-Flash-Next-NVFP4@7b719225242aacd3dbd3f9407468c2ee9a9d2594` |
| Target/draft KV | FP8 E4M3 / FP8 E4M3 |
| NEXTN | 3 steps, top-k 1, draft window 4; rejection sampling off |
| Mamba/GDN radix strategy | `extra_buffer_lazy` |
| Context / admission | native 262,144; `prefill_max_requests=1`; runtime state slots capped at 7 by available Mamba state memory |
| Clock / link | head 1,982 MHz; worker 1,969 MHz; CX7 MTU 9000 on both links |
| Power scope | summed head + worker GPU rail samples |
| Exact benchmark prompt | 256 rendered tokens; `token_count_exact=true` |

## Issue-shaped regression

The thinking+tools and non-thinking control from [SGLang issue
#36537](https://github.com/sgl-project/sglang/issues/36537) both passed with
the exact expected `lookup_release_note(component="qwen38")` call, observable
raw IDs, exact provider counts, zero raw-ID-0 runs, and zero non-finite values.
Artifact SHA-256: `2161e0e28f87bb726266244c6026bce5c6b9667a2433bcae761480a3b9902926`.

## C1/C4/C6 result

Three trials were run at identical 256-input/128-output, thinking-off settings.
The rows below are medians; C6 errors are included rather than discarded.

| C | Aggregate tok/s | Per-stream tok/s | TTFT (s) | ITL (s) | Cache-hit ratio | NEXTN acceptance | Tokens/J | Errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 | 31.07 | 31.09 | 0.129 | 0.0289 | 0.00 | 0.433 | 1.021 | 0 |
| C4 | 72.56 | 22.77 | 0.172 | 0.0387 | 0.00 | 0.413 | 2.351 | 0 |
| C6 | 83.95 | 14.22 | 0.415 | 0.0606 | 0.00 | 0.319 | 2.929 | 6/request trial |

The first C6 trial in the fresh process produced six HTTP 400 responses. The
same raw-token canary stopped all six requests in each of the three C6 trials;
the process stayed alive and `/health` remained available. The first server
signal was `NaN detected in verify: target model logits`, followed by the
fail-closed repeated raw token-ID-0 canary at decode positions `[0, 1, 2, 3]`.
No request with a canary was counted as a successful performance sample.

The raw performance artifact SHA-256 is
`7c6e726b13429847fcb80022de75f687ae1868f5d382966996f500666e959f38`.
Paired log SHA-256 values are head
`44f7b179918cbc64561b714fd3bbebab3de6bcd885f239fb947593580cb73541` and
worker `6dbad4f9ce68db15a07b3b4aa9bbaa840f8bf629ef4fb27dfa008ac02340af0f0`.
Raw files are retained under
`/tmp/q38-evidence-v10/a5-lazy-fresh/`.

## Interpretation

The lazy strategy is a valid containment improvement for the eager radix-state
materialization boundary: it passes the public issue-shaped request and keeps
the server healthy after a retract. It does not close the separate full
CUDA-Graph/speculative C6 boundary on this pinned image. The result is
consistent with the additional long-context/full-graph evidence in [SGLang
issue #37052](https://github.com/sgl-project/sglang/issues/37052), but does not
prove that issue is the sole producer here. A5 therefore remains a diagnostic
profile until the graph/state epoch and finite-logit regression passes; A4 is
still the correctness-first eager comparison arm and no DeepSeek-relative
performance claim is made.
