# A1 eager NEXTN KV-format isolation (2026-08-31)

Status: bounded diagnostic classification; M6 and M7 remain open.

This run isolates the all-FP8 eager NEXTN failure observed during cold
startup. It is not a release result: the host-side harness did not have the
model tokenizer, so its long prompt counts are the four-character estimate
and the BANG summary is deliberately `unobservable` even though raw IDs were
captured.

## Paired setup

* Image: `qwen38-gb10-engine:kda-v2`,
  `sha256:a107fb59f2df84cf44b466edc43fd7e2dee531694d5f80a9c3069365f2f857ca`.
* Hardware: two DGX Sparks, TP=2, SM121; both ranks used runtime NCCL
  2.30.7. This diagnostic intentionally skipped clock/MTU preflight.
* Context: native 262,144; chunked prefill 1,024; radix reuse disabled;
  target and draft decode graphs disabled; async CUDA assertions enabled.
* Speculation: NEXTN 3/1/4, `speculative-attention-mode=prefill`, acceptance
  thresholds 1.0/1.0.

## Isolation results

| Arm | Target KV | Draft KV | Startup / BANG result |
| --- | --- | --- | --- |
| all-FP8 | FP8 E4M3 | FP8 E4M3 | cold warmup failed before readiness: `NaN detected! draft_forward step 0`, followed by `draft_topk1_postprocess` device-side assert |
| mixed | FP8 E4M3 | BF16 | 3/3 BANG cycles completed; raw IDs observable, zero ID-0 detections, zero non-finite values, zero request errors |

The mixed BANG used thinking plus deterministic tools and the C1→C2→C1
protocol. Each cycle completed (383.30 s, 335.86 s, and 326.49 s); the
server logs show speculative acceptance rates from 0.69 to 0.78. The
rendered-prompt estimate was 132,059 cached tokens and 165,059 fresh tokens,
within the native budget, but was not marked exact. Response token counts
were exact and raw token IDs were returned by the diagnostic endpoint.

Artifacts (raw prompts and rank logs remain outside git):

* mixed summary and cycles: `/tmp/q38-evidence-v7/a1-mixed-eager-cold/bang/`;
* mixed head log SHA-256:
  `35df2886d427508250c453ac0b90e63c65226a4d4f8ec8f72cb2a0f9c95f1635`;
* mixed worker log SHA-256:
  `c55236a835d75872b38facb8963e46d78a690651f5cbabd3909e4980c509eb84`;
* all-FP8 cold logs: `/tmp/q38-evidence-v7/a1-nextn-eager-cold/`.

## Classification and ownership

The target FP8 QSA/KDA path is exercised in both arms. The clean mixed arm
and the all-FP8 failure therefore narrow the active boundary to the eager
NEXTN draft integration or its draft KV-format handling; they do not prove a
particular Triton kernel is the producer. The public SGLang report tracks a
closely related thinking+tools token-ID-0 loop and lists disabling speculation
as a workaround, so the generic correction belongs in SGLang's speculative
worker/KV/state implementation:
<https://github.com/sgl-project/sglang/issues/36537>.

The Q38 repository owns the downstream image pin, profile matrix, explicit
target/draft KV choice, fail-closed raw-token canary and quarantine, launch
containment, and release evidence. It may carry a temporary patch or use the
mixed BF16-draft arm as a diagnostic fallback, but it must not silently claim
that fallback is the FP8 production fix. A deployment-only setting such as
the 2,000 MHz cap, MTU/NCCL preflight, or serialized prefill admission also
remains Q38-owned.

The next upstream regression should compare all-FP8 and mixed-KV draft paths
at eager execution with the same rendered prompt, assert finite draft logits,
and run the long thinking/tools C1→C2→C1 workload before validating graphs or
radix reuse.
