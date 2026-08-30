# 2026-08-31 v11 A8/A0 long-context isolation

Status: diagnostic classification; M6 remains open.

The rebuilt paired image `qwen38-gb10-engine:scheduler-guard-v11`
(`sha256:7222b0c35e26221330d1d778021174304bbcd944f215ab6d45432b1f6336c0c5`)
was tested with the exact `/model` tokenizer, FP8 E4M3 KV cache, native
262,144 context, paired CX7 MTU 9000, and the intentional 2,000 MHz cap.

## A8: target graph + NEXTN, radix disabled

Profile: `a8-nextn-draft-eager`, with `prefill_max_requests=1`, target decode
and target-verify CUDA graphs enabled, draft decode eager, NEXTN 3/1/4, and
radix reuse disabled.

The identical native mixed soak failed during its first 260K thinking/tools
cycle with four concurrent requests:

* elapsed: 534.87 s; cycles: 1; responses: 0
* request errors: 1; first failure: request index 0, HTTP 400
* server log: `NaN detected in sampler: next_token_logits`
* server log: repeated raw token ID 0 at decode positions 0--3
* paired clock/MTU preflight: pass (1,982/1,969 MHz; MTU 9000/9000)

The canary rejected the corrupt IDs before appending or detokenizing them.
The full artifact and rank logs are retained under
`/tmp/q38-evidence-v5/a8-nextn-draft-eager-failure-20260830T194204Z/`.

As a length control, the same A8 process completed a one-cycle exact-token
120K C1→C2→C1 thinking/tools BANG with zero errors, zero non-finite values,
and zero repeated-zero detections. Its artifact is under
`/tmp/q38-evidence-v5/a8-bang120-pass-20260830T194540Z/`.

## A0: eager oracle

After a clean restart, `a0-oracle` disabled graphs, NEXTN, and radix reuse but
kept the same model, tokenizer, KV type, context, clocks, and four-request
soak. It completed two cycles (eight responses) in 999.12 s with exact prompt
and response counts, raw IDs observable, request errors 0, non-finite values
0, and repeated-zero detections 0. Artifact and rank logs:
`/tmp/q38-evidence-v5/a0-oracle-soak-20260830T201130Z/`.

## Classification

The paired A8 failure and A0 pass remove radix reuse as a sufficient
explanation and make a long-context NEXTN/graph state or QSA/Mamba metadata
transition the leading candidate. This is not proof that one individual
kernel is at fault. The Q38 repository owns the profile-level admission
guard, raw-token canary/quarantine, patch ordering, and reproducible evidence;
the permanent state/epoch, graph replay, scheduler, or QSA semantic fix
belongs in upstream SGLang with a minimal regression test. M6 cannot be
declared passing from either diagnostic arm.

## A2/A1 follow-up

The target-only graph arm A2 (NEXTN and radix disabled) independently failed
the same native 260K×4 first cycle after 570.45 s. The server logged sampler
NaN and the canary rejected two raw ID-0 responses. Artifact and rank logs:
`/tmp/q38-evidence-v5/a2-target-graph-failure-20260830T203116Z/`.

The graph-free NEXTN arm A1 produced no NaN or canary log, but its four
260K requests exceeded the 600 s client timeout while still processing. This
is a diagnostic timeout, not a correctness pass. A one-cycle exact-token 120K
C1→C2→C1 BANG on the same A1 process passed with zero detections and
non-finite values. Evidence is under
`/tmp/q38-evidence-v5/a1-nextn-eager-diagnostic-20260830T205541Z/`.

Together A0/A1 versus A2/A8 make the target CUDA Graph replay/state path the
strongest trigger currently observed; NEXTN remains a performance/correctness
interaction to retest after that path is fixed. This classification still
needs a minimal graph-buffer/epoch reproducer and a long soak after the
upstream change.
