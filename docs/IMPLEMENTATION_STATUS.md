# Implementation status

This branch implements the control-plane, integration-hook, and evidence
automation slice described by M0–M5:

* profiles are JSON, validated, normalized, and translated to argv without
  shell interpolation;
* vendor/image provenance is pinned in `vendor/manifest.json` and checked by
  `runtime/verify_vendor.py`;
* `patches/queue.py` supports ordered, anchor-checked, atomic replacements and
  the current queue verifies the required vendor QSA route;
* `RequestStateCoordinator` owns stable request slots, generations, draft
  staging, target verification, atomic commit, invalidation, and quarantine;
* `GraphMetadataStore` enforces capture-bucket/version/state-epoch checks;
* `RawTokenCanary` observes token IDs before detokenization and artifacts are
  redacted and atomically written;
* `evals/bang_loop_repro.py` provides a synthetic C1→C2→C1 external workload,
  retains exact-token-count provenance when a local tokenizer is available,
  and the release gate rejects estimate-only BANG evidence;
* `runtime/q38_plugin.py` exposes explicit scheduler callbacks for state,
  compacted-row ownership, NEXTN verify, graph metadata, cache/timing/GPU
  telemetry, and raw IDs; fully rejected drafts return to the active target
  lineage without becoming cache entries;
* `evals/qsa_parity.py` defines an isolated runtime-image fixture for the
  optimized SM121 Triton/TileLang QSA operators against the BF16/FP32 torch
  oracle across prefill, decode, verify, GQA, MQA, page, and batch boundaries;
* `runtime/sglang_adapter.py` is wired into the vendor
  `batch_result_processor.py` at the pre-detokenization prefill/decode
  boundaries. A repeated zero-token run or non-finite raw result is
  fail-closed: generated IDs are not appended, the request is aborted, and its
  radix-cache insertion is skipped. Isolated ID `0` is recorded but allowed
  because it is valid `!` punctuation in the pinned tokenizer. The patch is
  applied atomically and verified by post-image SHA.
* `evals/lifecycle_matrix.py`, `stream_smoke.py`, and `tool_call_smoke.py`
  cover the API/lifecycle/tool contracts without mutating a server by default;
* `throughput_energy.py` records C1/C2/C4/C6 raw rows, provider metric deltas,
  medians, TTFT/ITL, paired head+worker GPU-rail samples, and tokens/J; paired
  read-only clock/MTU preflight is required unless a diagnostic override is
  recorded;
* compiler-cache warmup inventories Triton, FlashInfer, TileLang, CUTLASS, and
  Python-extension roots on both ranks, while runtime status distinguishes an
  API-reachable but unhealthy server from a ready server;
* the direct launcher persists those roots at both legacy and canonical
  SGLang cache paths, and provenance can compare the `/opt/q38-engine` payload
  inside immutable head/worker images when a worker checkout is unavailable;
* warmup and soak prompts carry an explicit token-budget contract, with the
  soak covering native-256K, mixed context sizes, and the 40K→45K→50K cache
  growth sequence;
* all response/evidence harnesses count and reject non-finite numeric values;
* `scripts/clock_guard.py`, `mtu_guard.py`, `nccl_report.py`, and
  `collect_artifacts.py` provide read-only paired-node evidence with
  redaction, strict source/runtime parity, and preserved failure artifacts;
* `evals/restart_stability.py` verifies the M0 deterministic request across a
  clean restart on both ranks from complete raw-token, request-fingerprint,
  source/kernel, image, and NCCL hashes; it refuses the bounded token prefixes
  used by ordinary redacted artifacts and never restarts a serving process;
* `evals/graph_equivalence.py` provides the offline M2 eager-versus-graph
  verifier for raw-token equality, finite tensor/reference checks, exact
  integer metadata, and C1/C2/C4/effective-max grow/shrink transitions;
* `q38-engine serve --profile ... --direct` builds all A0–A8 two-node argv
  variants, preflights model/image/NCCL/paired image identity/clock/MTU state,
  keeps API keys out of generated SSH/Docker argv, and the compatibility
  wrapper refuses legacy mappings that cannot express their isolation.

The v8 QSA artifact passes its seven historical BF16/FP8/MQA checks. The
current harness additionally requires executable layout/batch contracts and
optimized prefill/decode/verify plus BF16/FP8 labels; the historical artifact
must be regenerated before it can satisfy that stricter gate. The complete
optimized-kernel/reference matrix, eight-hour soak, and performance/energy
release gates remain open milestones. The 100-cycle live evidence is closed
for the rebuilt image; a fresh-start native-256K soak is a separate gate and
is never inferred from the 100-cycle result.
No result is marked as a correctness or DeepSeek-beating pass by this
control-plane implementation alone.

## 2026-08-31 implementation-v12 control-plane checkpoint

The latest source was rebuilt as `qwen38-gb10-engine:implementation-v12`
(`sha256:f4f1cf946671342cbd0ff609b0b5538d11b0354487ee12b1c0e9307e41a87c80`)
with a 130-file `/opt/q38-engine` payload. The local and image-build suites
pass 217 tests with five expected live/CUDA skips. The new capacity boundary exports the
configured request ceiling separately from the measured effective Mamba/GDN
state pool; `evals/capacity.py` parses paired startup logs and the performance
gate refuses C6 without a paired, observed effective capacity of at least six.
The adapter also bounds its coordinator by a supplied effective pool, and the
paired report rejects effective values above the configured ceiling. The
preserved v8-style logs parse as 28 configured requests and eight effective
state slots on both ranks. This is an evidence/control-plane update, not an
M6/M7 release claim; no containers were started for this rebuild.

## 2026-08-31 implementation-v6 validation

The `implementation-v6` image (`sha256:7fae486de272a26758fbd0a4ea8edc299112ba2ed099eb71cb4f78d1ade5c40a`)
adds a finite-output guard to both direct and split-merge paths of the KDA
SM121 QSA overlay. The guard is numerical containment only: it masks invalid
normalizers/non-finite attention output to a finite zero vector, while the
raw-token canary remains the semantic fail-closed boundary.

The v6 A5 service passed the exact public #36537 thinking+tools regression and
non-thinking control, the expanded paired warmup (non-thinking and
thinking+tools across 128/1,024/4,096/16,384), the exact four-shape post-ready
JIT audit, exact BANG-001 100/100 cycles, non-destructive lifecycle matrix,
thinking-disabled SSE smoke, and exact structured tool-call smoke. The KDA
finite guard did not change the 100-cycle raw-token result: zero ID-0 runs,
zero non-finite values, and exact 131,980/164,995 rendered prompt counts.

The JIT audit now has one explicit unbounded-family rule for Triton's
shape-specialized `causal_conv1d_fwd/update_kernel` artifacts. It still rejects
every unrelated new or modified cache entry. The paired warmup and the
exact-tokenizer head audit are separate artifacts because the host Python
environment does not carry the model tokenizer.

The exact-tokenizer, concurrency-four native-256K mixed soak against v6 was
fail-closed after 16 cycles (747.6808 seconds). In the `50k-cache-growth`
phase, both ranks logged sampler `NaN` for `next_token_logits`; four requests
then hit the raw ID-0 canary and returned HTTP 400. The failure bundle is
`/tmp/q38-evidence-v10/a5-v6-soak-failed-20260831/`; its summary SHA-256 is
`40bbaed4c9d729f20f63a8f455a6deb56f61dc3730b975fe975598c1bfaff2a8`. The
zero external ID-0/non-finite counters are containment postconditions, not an
M6 pass. M7 throughput/tokens-per-joule trials remain blocked on a passing
correctness review and must still exceed the recorded DeepSeek C1/C4/C6
references at 2000 MHz.

## 2026-08-31 implementation-v7 candidate

The `implementation-v7` image adds patch `015-q38-safe-mamba-commit-indices`.
It removes the fused CUDA `fused_commit_track_indices` fast path from
`spec_utils._verify_commit_step_indices` and uses the explicit Torch index
derivation used by current SGLang main. This is a correctness-isolation
candidate for the SM121 speculative-state boundary, not a performance claim;
the image was built and verified with source digest
`2e2ea0bbae33c25a4ef944cfac9706d036cb8a9346a45b10b7b6565931988b89` and image
ID `sha256:d93dcb2465c5c217495abe48c00f049da8fc5501bd4e2d791a7cd3df06fe7fdd`.

The fresh v7 A5 service passed the exact #36537 thinking+tools and
non-thinking controls, paired mode warmup, and four-shape post-ready JIT audit.
The exact BANG-001 (132K cached/165K fresh, C1→C2→C1) passed 100/100 cycles
with exact rendered counts, raw IDs observable, `detections=0`, and
`nonfinite_numeric_values=0`. Its native-256K mixed soak then failed closed at
cycle 91 (4,141.8368 seconds): both ranks logged a sampler
`next_token_logits` NaN during the `120k-thinking` workload, and the four
affected decode responses were rejected by the raw-token canary as repeated
ID-0 runs before append/cache publication. The preserved failure bundle is
`/tmp/q38-evidence-v10/a5-v7-soak-failed-20260831/`. This is a later
speculative graph/state or numerical recurrence, not evidence that patch 015
closed the generic bug. M6 and M7 remain open until a corrected native soak and
the DeepSeek-relative performance/energy thresholds pass.

## 2026-08-31 implementation-v8 qualification checkpoint

The paired `qwen38-gb10-engine:implementation-v8` image is immutable and
equal on both nodes (`sha256:8629b50e281d4f69554fbb10b6070038627ede795f44bc4e0721ee0a0a2cc8b7`).
Strict provenance confirms an equal 121-file `/opt/q38-engine` payload,
runtime NCCL 2.30.7, FP8 E4M3 target/draft KV, native context 262,144, and
the intentional 2,000 MHz cap. The full checkpoint is recorded in
`results/2026-08-31-implementation-v8-validation.md`.

The exact-tokenizer issue #36537 regression, two-mode 128/1,024/4,096/16,384
warmup, post-ready JIT audit, seven-check BF16/FP8 QSA parity fixture,
thinking/tool and SSE stream contracts, and BANG-001 all pass. BANG-001 is
100/100 cycles and includes the prior v7 cycle-90 boundary with zero raw
token-zero detections and zero non-finite values. The startup log reports an
effective request capacity of 8 (Mamba cache 32 with four state slots per
request), so the configured ceiling of 28 is not used as a concurrency claim.

The fixed-protocol C1/C2/C4/C6 run also completed with exact counts and no
request/non-finite errors, but it remains a performance **fail** against the
release requirements: C1/C4/C6 aggregate medians were 31.89/78.38/82.39
tok/s and 0.875/2.270/2.559 tokens/J, below the recorded DeepSeek references
and below the Hermes C1 40 tok/s target. No M7 pass is inferred from valid
measurements.

The v8 native-256K eight-hour soak was intentionally held before launch when
the upstream status review identified the matching open SGLang GB10 graph
defects (#37111/#37052). The earlier v7 soak failure remains preserved as the
long-run failure boundary. This is an explicit qualification checkpoint, not an M6
correctness release: a fresh soak, approved destructive lifecycle evidence,
and upstream graph/state correction are still required. The Q38 repository
continues to own containment, profile gating, raw-token quarantine,
provenance, and evidence; the generic SGLang kernel/graph correction belongs
upstream.

The follow-up decision and requalification order are preserved in
`results/2026-08-31-upstream-decision.md`. The new M0/M2 verifiers are local
control-plane work; they do not change the v8 conclusion or convert missing
native-soak/performance evidence into a release pass.

## 2026-08-31 KDA v2 QSA overlay and A5 validation

The paired `qwen38-gb10-engine:kda-v2` image adds a hash-checked, idempotent
SM121 KDA QSA decode overlay.  Qualified Qwen3.8 shapes use the adapted KDA
kernel with an explicit FP8-to-BF16 load boundary; unsupported shapes retain
the pinned QSA resolver.  Both ranks report runtime NCCL 2.30.7, FP8 E4M3
target/draft KV, and the intentional 2,000 MHz cap.  The exact source/image
provenance and raw artifacts are summarized in
`results/2026-08-31-kda-v2-validation.md`.

The KDA v2 A2 target-graph bounded native-256K soak passed 1,260.47 seconds
and 24 responses with zero errors, raw token-ID-0 detections, or non-finite
values.  The A5 production profile then passed the lifecycle matrix's
non-destructive variants, exact-tokenizer BANG-001 100/100 cycles, and a
1,248.87-second native-256K mixed-traffic soak (26 cycles, 104 raw-token
responses) with exact prompt/response counts and zero error/non-finite/ID-0
events.  Abort-all and cache-flush remain explicitly destructive skips.

The first all-graph A5 no-thinking throughput run still reproduced the known
boundary: SGLang logged `NaN detected in verify: target model logits`, after
which the fail-closed raw-token canary rejected C1/C6 ID-0 loops.  Restarting
the same image with only target-verify CUDA Graph disabled made all 12 exact
throughput trials pass, localizing the safe isolation arm, but its C1/C4/C6
medians remain below the DeepSeek release references.  This confirms that the
KDA overlay improves the target-graph A2 bounded path but is not a generic
SGLang graph/state fix.

The fresh-start A5 production 8-hour native-256K soak under
`/tmp/q38-evidence-v7/a5-kda-v2-soak8h-failed/` failed in cycle 0 after
151.963 seconds.  During the first cold 259,980-token
`native-256k-thinking-tools` batch, both ranks logged a sampler NaN and the
first target-verify graph replay returned repeated raw token ID 0 for all four
requests; the fail-closed canary returned HTTP 400 and quarantined the
lineage.  The artifact reports `status=fail`, `errors=4`, and zero externally
returned non-finite values; those zeros are containment postconditions, not a
correctness pass.  M6 is therefore still open along with the post-ready JIT
audit and approved destructive recovery evidence.  M7 remains open pending a
passing production all-graph A5 performance run that exceeds every DeepSeek
throughput and tokens/J threshold.

For producer attribution, a follow-up A5 cold-start run enabled
`SGLANG_ENABLE_ASYNC_ASSERT=1` and graph-key logging.  Rank 1 reported
`Decode graph replay: worker=target key_size=1 mode=TARGET_VERIFY` followed by
`NaN detected! draft_extend_for_decode (cuda_graph=True)` and a CUDA
device-side assert.  The later `compute_spec_mrope_positions` traceback is an
asynchronous surfacing point, not a proven producer.  The worker stopped and
head health stayed 503 before any generated IDs were appended.  This makes the
remaining defect an SGLang speculative graph/state/finite-logit issue, while
the Q38 repository remains the owner of the image pin, profile isolation,
canary/quarantine, and release evidence.  The generic correction should be
upstreamed to SGLang; Q38 keeps any temporary containment until the upstream
regression matrix passes.  Full ownership notes and preserved hashes are in
`docs/UPSTREAM_HANDOFF.md` and `results/2026-08-31-kda-v2-validation.md`.

The A8 isolation (target verify graph on, draft-decode graph forced eager,
radix disabled) also failed in SGLang's startup warmup before any external
request: rank 1 raised `NaN detected! draft_forward step 0` and then the
Triton `draft_topk1_postprocess` path surfaced a CUDA device-side assert.
Thus disabling draft graph replay alone is not a sufficient fix; A0 is the
finite oracle and NEXTN's eager draft integration remains the active upstream
candidate.  The A8 logs are retained under
`/tmp/q38-evidence-v7/a8-draft-eager-cold/`.

## 2026-08-29/30 live isolation update

The two repository-owned containers were explicitly stopped and replaced on
both Sparks with the paired `qwen38-gb10-engine:raw-canary2` image
(`sha256:43b083513734d72215513fe8870a465133c81b08014765244881d18c0b81ccc9`).
That image contains the atomic raw-token boundary patch; the source target
postcondition SHA is
`93b52968e58d377a6ed893b0e300fcd5eb6a6cbbc19b3c4bb13b1cc387f72fae`.
It is retained here as historical evidence only.

On the live A5/max28 launch, the exact-tokenizer 120K thinking/no-tool probe
completed 4/4 concurrent rows with 32 exact IDs each, zero raw IDs, and no
non-finite values. The exact-tokenizer C1→C2→C1 BANG diagnostic completed
3/3 cycles (exact cached prompt 120000 and fresh prompt 150008) with zero
detections and zero non-finite values. `/health` and `/v1/models` are ready;
runtime NCCL remains 2.30.7, FP8 KV is selected, and the 2000 MHz cap is
unchanged. The allocator currently exposes graph buckets through batch 7
despite the requested state pool of 28, so this is diagnostic evidence rather
than a capacity claim.

The same workload then completed BANG-001 at 100/100 cycles with exact prompt
and response counts, raw IDs observable, zero detections, and zero non-finite
values on the rebuilt `raw-canary2` image. A bounded native-context probe at
exactly 256000 prompt tokens also completed with the same zero/non-finite
result. The one-cycle non-destructive lifecycle matrix also passed normal
completion, disconnect/health, retract/continue, immediate retry, C4→C1,
effective-max→C1, tracking-boundary, and page-boundary cases. Abort-all and
cache-flush controls were left for a separately approved destructive run.

The bounded matrix points at the combined decode-graph plus radix/GDN state
path, but A5 also uses a larger `max_running_requests=28` state pool while
A0–A4 use `8`; a capacity-matched combined arm is still needed before naming
one component as the cause.  A4 is not an M6 pass merely because its bounded
BANG run is clean: the full 100-cycle/native-256K evidence is still required.
The raw-token guard is now active in the running A5 path, but the service is
not promoted as a release pass: the prior finite-image A5/max28 run did
produce an all-zero completion, and the new image has only bounded BANG
evidence so far. A fresh exact-tokenizer 100-cycle/native-256K run, the
eight-hour mixed-context soak, QSA numerical parity fixtures, and the
DeepSeek-relative throughput/tokens-per-joule gates remain open.

The subsequent clean raw-canary6 native-256K soak did not reach its duration
gate.  Its first four-request `native-256k-thinking-tools` batch produced
provider token ID 0 during prefill at position 0; the raw-token guard correctly
rejected all four requests with HTTP 400 and quarantined the shared prefix
lineage.  The failure bundle is preserved under
`/tmp/q38-evidence-v3/raw-canary6-soak-failed-1788030451` and remains a
correctness failure, not a pass.  The soak harness also exposed and fixed a
secondary reporting bug that had attempted to read a nonexistent
`Workload.name` attribute while serializing the first failure; future runs now
retain the workload name, request index, and bounded canary observation.

The paired shape-ladder warmup completed on both cache roots with no request
errors or non-finite values. Its host-side prompt contracts were estimate-only
because the host does not contain the model tokenizer; the exact-tokenizer
soak is therefore executed inside the runtime image with `/model` mounted.
The native-256K mixed-traffic soak is currently an explicit background run and
will be promoted only after the full eight-hour duration and raw-token
postconditions are present in its artifact.

## 2026-08-30 raw-canary3 verification

After the historical raw-canary2 probes, both repository-owned containers were
stopped again with the operator's approval and relaunched from the rebuilt
`qwen38-gb10-engine:raw-canary3` image (`sha256:7be9861dbf2f6751fbed90e385337cff62fc60e60de201fdb7e0527ed155c26c`).
The worker was synchronized from the same image ID before launch.  The A5
profile is ready on `/health` and `/v1/models`, advertises native
`max_model_len=262144`, and keeps FP8 E4M3 KV, NEXTN 3/1/4, and the intentional
2000 MHz clock cap.

On this final candidate image, the exact-tokenizer BANG diagnostic completed
3/3 cycles with raw IDs observable, exact prompt/response counts, zero token
ID-0 detections, and zero non-finite values.  Tool-call smoke and the
thinking-disabled streaming contract also passed.  A native-256K mixed-traffic
soak is running inside the head container with exact tokenizer contracts,
concurrency four, and an eight-hour deadline; its artifact is not considered
until the process exits and `native-256k-soak.json` reports `status=pass`.

Read-only hardware checks taken after this relaunch passed on both nodes:
CX7 MTU 9000, current SM clocks 1982/1969 MHz (within the 2000 MHz cap), and
runtime NCCL 2.30.7 with equal paired-library SHA-256.  The runtime log reports
an effective `max_running_requests=7` because the Mamba state cache is 35
tokens with five state slots per request; the configured admission ceiling of
28 is therefore not a capacity claim.  QSA optimized numerical parity and the
DeepSeek-relative throughput/tokens-per-joule gates remain pending until the
soak is complete and the server can be isolated from model memory.

While this soak remains active, the parity harness was extended to execute the
FP8 E4M3 GQA prefill/chunk fixtures in addition to the BF16 oracle fixtures.
The resulting `raw-canary4` image (`sha256:d200aea022db60574233b54d76ae1284e22fed42ae630b26c8ad1207d9501640`)
passed the image self-tests and is synchronized to the worker, but is not
serving yet so the raw-canary3 soak evidence remains undisturbed.

## 2026-08-30 raw-canary5 verification

With explicit approval, both repository-owned raw-canary3 containers were
stopped after their in-progress soak state and recent rank logs were preserved
under the local evidence bundle.  The current source (including the runtime
state-pool gauges and FP8 QSA parity harness) was rebuilt as
`qwen38-gb10-engine:raw-canary5` with image ID
`sha256:08e80b6dd7029af4b09972cfd6c957b8d8142961133f33a4cb07fabd9f88b588`.
The same immutable ID is present on `gx10-02`; the legacy
`qwen38-flash-next-{head,worker}` containers remain stopped and untouched.

The A5 production profile is serving again with native `max_model_len=262144`,
FP8 E4M3 target/draft KV, NEXTN 3/1/4, QSA/GDN Triton routes, NCCL 2.30.7,
and the intentional 2000 MHz cap.  The runtime allocator reported an effective
`max_running_requests=6` on this restart (the configured ceiling remains 28),
so all concurrency claims must use the measured effective pool rather than the
profile value.

Final-image API evidence so far:

* exact-tokenizer BANG-001: 3/3 smoke and 100/100 cycles passed; raw IDs and
  provider counts agree, token-zero detections and non-finite values are zero;
* deterministic thinking-enabled tool-call, thinking-disabled SSE streaming,
  retract/continue, immediate retry, C4-to-C1, effective-max-to-C1, and
  tracking/page-boundary lifecycle probes passed; abort-all and cache flush stay
  explicitly skipped because they are destructive controls;
* the four-shape warmup had no request or non-finite errors and its paired
  Triton cache postcondition passed (other cache roots are mounted and retained
  but had no compiled entries to require in this run).

An exact-tokenizer native-256K mixed-traffic soak is now running inside
raw-canary5 (`/tmp/q38-native-soak-v5`, concurrency four, eight-hour deadline).
Its single artifact is intentionally not promoted until the process exits with
`status=pass`; QSA numerical execution and the identical DeepSeek C1/C4/C6
throughput/tokens-per-joule run remain queued until the serving GPU memory can
be isolated.

## 2026-08-30 raw-canary6 restart and isolated soak

The raw-canary5 soak produced a real fail-closed request error while mixed
warmup traffic was active: the server log contained `Q38 raw token canary
detected token id 0` and returned HTTP 400.  The failed run and both rank logs
are preserved under
`/tmp/q38-evidence-v3/raw-canary5-soak-failed-1788027892`; it is not valid
release evidence.  `evals/soak.py` now records the first request/canary
failure and terminates the outer loop immediately instead of continuing an
invalid run.

With the operator's explicit approval, both repository-owned containers were
stopped once more, without touching the stopped legacy DeepSeek/Qwen
containers, and relaunched from `qwen38-gb10-engine:raw-canary6`
(`sha256:e82cfef909b15f52fdb3b59395a3003224e6f73e472d66439e3e36d7f2a1ae37`).
The paired image IDs match.  The A5 profile is ready with native
`max_model_len=262144`, FP8 E4M3 target/draft KV, NEXTN 3/1/4, QSA/GDN Triton
routes, NCCL 2.30.7, CX7 MTU 9000, and the intentional 2000 MHz SM cap
(observed head/worker 1982/1969 MHz).  The fresh allocator reports effective
`max_running_requests=6` while the configured ceiling remains 28.

The clean restart's thinking+tool BANG smoke completed 3/3 cycles with exact
120000/150008 prompt counts, raw IDs and response counts exact, zero token-zero
detections, and zero non-finite values.  Thinking-enabled tool-call and
thinking-disabled SSE smoke also passed.  These artifacts are under
`/tmp/q38-evidence-v3/raw-canary6-bang3` and
`/tmp/q38-evidence-v3/raw-canary6-tool-stream`.

After that bounded API check, the service was restarted again to isolate cache
state and an exact-tokenizer native-256K mixed-traffic soak was started in the
head container at `/tmp/q38-native-soak-v6` (concurrency four, eight-hour
deadline, no concurrent warmup).  It must finish with `native-256k-soak.json`
`status=pass`, zero request errors/token-zero/non-finite values, and the full
duration before M6 can close.  QSA numerical execution and the identical
DeepSeek C1/C4/C6 throughput/tokens-per-joule comparison remain queued until
the soak is complete and serving memory can be isolated.

## 2026-08-30 raw-canary7 production validation

The operator approved stopping only the two repository-owned Q38 containers.
Both were replaced with the paired `qwen38-gb10-engine:raw-canary7` image
(`sha256:df0b4eb4b2db030c3d30caa456ff7fa0ee8de525b75e25c10a21dfbc4cfaea23`)
and the A5 production profile was brought back to ready state.  The legacy
DeepSeek and Mia Qwen containers remained stopped and untouched.  Runtime
NCCL is 2.30.7 with equal paired library hashes, CX7 MTU is 9000 on both
links, and observed SM clocks are 1982/1969 MHz under the intentional 2000
MHz cap.  The configured request ceiling is 28; the runtime Mamba allocator
reports an effective capacity of 7, so C6 is tested against the measured pool
and is not inferred from the configured value.

The rebuilt image passed the QSA numerical execution fixture for BF16 and FP8
E4M3 GQA prefill/chunk paths plus MQA prefill/decode (six checks, finite
outputs, declared tolerances).  The A0/A2/A3/A4 isolation arms also completed
their bounded exact-native-context probes.  A1 (NEXTN eager without graph or
radix reuse) produced one fail-closed raw-token-zero at prefill position 0 in
its bounded probe; this is retained as isolation evidence and is not treated
as a production pass.

On the running A5 path, exact-tokenizer evidence is now available under
`/tmp/q38-evidence-v3`:

* the first native-256K thinking+tools batch ran four concurrent 260,000-token
  requests with 4/4 raw-ID responses, exact counts, no token-zero detections,
  no request errors, and no non-finite values (153.48 seconds);
* BANG-001 completed 100/100 C1→C2→C1 cycles with exact prompt and response
  counts, raw IDs observable, zero detections, and zero non-finite values;
* the deterministic structured tool-call and thinking-disabled SSE stream
  contracts passed; the stream returned the required done sentinel and
  `READY` content;
* normal completion, disconnect/health, retract/continue, immediate retry,
  C4→C1, effective-max→C1, tracking-boundary, and page-boundary lifecycle
  cases passed.  Abort-all and cache-flush remain skipped because they are
  destructive controls and require a separate operator approval;
* the exact 128/1024/4096/16384 shape ladder passed with a persisted Triton
  cache postcondition and all four warm requests reporting their expected
  cached-token counts.

The paired 256-input/128-output, thinking-disabled performance run at 2000 MHz
completed three trials at each concurrency with no request or non-finite
errors.  Medians were C1 35.00 stream tok/s and 1.232 tokens/J, C4 97.94
aggregate tok/s and 2.936 tokens/J, and C6 121.70 aggregate tok/s and 3.694
tokens/J.  C4/C6 energy medians exceed the recorded DeepSeek references, but
throughput does not; C1 also remains below the 40 tok/s representative Hermes
target.  Therefore M7 is open and no DeepSeek-beating or release-performance
claim is made.

The required eight-hour mixed native-256K soak has not yet completed on this
image.  Until it reports the full duration with zero raw-token, request, and
non-finite failures, M6 remains open even though the bounded correctness and
100-cycle gates above pass.

## 2026-08-30 raw-canary8 prepared image

The source-only provenance and cache-path changes were built into
`qwen38-gb10-engine:raw-canary8` (`sha256:0ec5748380600d89a9ee3e28d188742718f3792b71b958340b1b58406387f1f6`)
and synchronized to `gx10-02`; both image IDs match. The running service was
not replaced while the raw-canary7 native-256K soak was active. The candidate
image passes the in-image unit suite (129 tests, two live tests skipped), and
its source payload inventory matches across both nodes. It will be promoted
only after the active soak is preserved and the new image receives its own
post-change correctness/performance evidence.

## 2026-08-30 raw-canary9 restart and corrected performance audit

With the operator's explicit approval, only the two repository-owned Q38
containers were stopped and relaunched from the rebuilt
`qwen38-gb10-engine:raw-canary9` image (`sha256:02cde4e44bcf7a5dca46e59c566a6069a312fbca66ee99ef46c5656f5f8d225e`).
The paired head/worker image IDs and source inventories match; the legacy
DeepSeek and Mia Qwen containers remain stopped and untouched. Readiness
checks report native `max_model_len=262144`, FP8 E4M3 target/draft KV,
NEXTN 3/1/4, QSA/GDN Triton routes, runtime NCCL 2.30.7, CX7 MTU 9000, and
the intentional 2000 MHz cap (observed 1982/1969 MHz).

The corrected streaming harness now treats an SSE `error` event after an HTTP
200 response as a failed request and requires both a `finish_reason` and the
`[DONE]` sentinel. Tool smoke, thinking-disabled stream smoke, three-cycle
BANG, four-shape warmup/cache postconditions, and the non-destructive lifecycle
matrix all pass on raw-canary9 (zero non-finite values). The first corrected
throughput run is **not** release evidence: it found explicit fail-closed
`Q38 raw token canary detected token id 0` SSE errors in C1 (1/3 trials), C2
(2/3), C4 (2/3), and C6 (3/3). The failed artifact and paired logs are kept
under `/tmp/q38-evidence-v3/raw-canary9-throughput-failure`.

The logs also show that after the first detection Q38 quarantines its CPU-side
prefix lineage while SGLang can still report the same 256-token radix hit to
subsequent requests. This is a containment gap, not a correctness pass: the
next work item is to make cache matching honor the quarantine and to isolate
the remaining cold/unique-prompt speculation failures. The runtime allocator
also caps effective `max_running_requests` at 6 despite the configured 28
because the current Mamba state pool reserves five float32 state slots per
request. M6 and M7 therefore remain open.

## 2026-08-30 raw-canary10 through raw-canary13 lifecycle correction

The tokenizer review changed the raw-token rule.  ID `0` maps to ordinary `!`
punctuation, and raw-canary10 forensic runs showed isolated zeros immediately
before `<|im_end|>` in otherwise valid completions.  `RawTokenCanary` now
records every zero position and run length, but quarantines only a consecutive
run of at least three (configurable with `Q38_ZERO_RUN_THRESHOLD`).  A5
raw-canary11 C6 then reproduced the real fault as a repeated zero run; with the
guard disabled, the same arm produced long `!!!!!!!!!!!!!!!!` output.  A0,
A1, and A4 guard-off isolation remained stable, narrowing the remaining issue
to the decode-graph/state interaction rather than treating punctuation as a
failure.

The graph-safe A7 profile (`a7-production-graph-safe`) was built with FP8 KV,
NEXTN 3/1/4, radix reuse, and decode graph buckets C1--C5 only.  Its C6
throughput and BANG probes were finite, but a tracking-boundary C1 request still
entered a repeated zero run while a CUDA graph was active.  The raw IDs were
captured at positions 0--3 and the request failed closed with HTTP 400 while
the server stayed healthy.  A4 (`a4-nextn-radix-eager`) was therefore selected
as the running fallback: its tracking-boundary probe and complete
non-destructive lifecycle matrix pass without decode graphs.  A7 remains a
diagnostic candidate, not a production release profile.

The raw-canary13 image (`sha256:6d26e1b70408ec89406230a6b9665ee7d488c4a697383d2869dda0176bd60d51`)
contains an additional lifecycle guard.  SGLang's `continue_generation`
allocator `torch.cuda.empty_cache()` is skipped by default while overlap or
rebootstrap work may still be in flight (`Q38_ALLOW_CONTINUE_EMPTY_CACHE=0`);
the old behavior is an explicit forensic opt-in only.  The lifecycle harness
now probes health after every control and rejects an HTTP-200 control if the
server subsequently dies.  This caught the raw-canary12 A7 retract crash
(CUDA illegal memory access on both ranks) and prevents a false lifecycle pass.
With raw-canary13, the A7 single-retract recovery stayed healthy, while the A4
full non-destructive matrix passed normal completion, disconnect, retract,
immediate retry, C4-to-C1, effective-max-to-C1, tracking, and page boundaries;
abort-all and cache-flush remain intentionally skipped.

The current A4 service is ready on both Sparks with the paired raw-canary13
image, native `max_model_len=262144`, FP8 E4M3 target/draft KV, runtime NCCL
2.30.7, CX7 MTU 9000, and the intentional 2000 MHz cap.  Exact live evidence
is recorded under `.cache/q38-engine/triton/q38-evidence-v3/` and includes:

* BANG-001 thinking+tools 3/3 cycles at exact 120000-token prompts, exact
  response counts, raw IDs observable, zero repeated-run detections, and zero
  non-finite values;
* deterministic thinking-enabled tool smoke (the expected
  `lookup_release_note(component=qwen38)` call, 81 completion tokens) and
  thinking-disabled SSE smoke (`READY`, finish `stop`, done sentinel) passing;
* the A4 non-destructive lifecycle artifact under
  `/tmp/q38-evidence-v3/raw-canary13-a4-lifecycle` with all enabled cases
  passing and post-control health retained.

The exact paired-node A4 throughput run is now complete at
`/tmp/q38-evidence-v3/raw-canary13-a4-throughput-exact-host/throughput-energy.json`.
The artifact is operationally valid (`status=pass`, exact 256-token prompt,
paired clock/MTU preflight passed, 12 trials, zero stream errors and
non-finite values), but it is not a performance gate pass.  Median aggregate
throughput / tokens-per-joule were:

* C1: 22.594 tok/s / 0.833 tokens/J (stream 22.607 tok/s);
* C2: 42.532 tok/s / 1.485 tokens/J (stream 26.162 tok/s);
* C4: 73.759 tok/s / 2.497 tokens/J (stream 19.901 tok/s);
* C6: 92.179 tok/s / 3.149 tokens/J (stream 19.014 tok/s).

These values remain below the recorded DeepSeek references (C1 72.9, C4
142.4, C6 177.3 tok/s; C1 1.481, C4 2.814, C6 3.421 tokens/J), and C1 is
below the Hermes 40 tok/s operational target.  The eight-hour native-256K
soak, complete QSA optimized/reference matrix, graph-on tracking-boundary
correctness, and DeepSeek-relative C1/C4/C6 gates remain open; M6 and M7 are
not closed.

Source inspection then identified a concrete graph-state integration defect:
SGLang's `CudaGraphBufferRegistry.fill_from()` skipped a `None`
`mamba_track_indices`, `mamba_track_mask`, or `mamba_track_seqlens` field
without clearing the active graph-buffer prefix.  The legacy input-buffer path
does clear those heads, while speculative verify intentionally sets the mask
and sequence-length fields to `None`.  Q38 patch 005 adds an anchor- and
post-digest-checked reset of those heads.  It is built as
`qwen38-gb10-engine:graph-mamba-reset` (`sha256:6bfc9ebd52240c7dc1c6842b42a38c56cd1a8b857d64a43a5210128726c22742`);
the paired A7 validation was rebuilt on both nodes from the same
`/opt/q38-engine` payload (`93e5f9b1eefb7255ecaa0f48af8765dfb96fc74a5cc5eac1898976e6ec4bfbf4`).
The independently built v2 images have different Docker image IDs, so launch
used the explicit diagnostic `Q38_ALLOW_IMAGE_ID_MISMATCH=1` mode while still
requiring payload parity and NCCL/clock/MTU parity.

The graph-enabled A7 `tracking-boundary` probe passed with exact 65-token
boundary input, a healthy API, and no repeated-zero IDs.  The exact-tokenizer
thinking+tools BANG-001 run then passed 3/3 C1→C2→C1 cycles at 120000-token
cached/fresh prompts with `detections=0`, raw IDs observable, no ID-0 runs,
and no non-finite values.  Server logs show the decode replays used
`cuda graph: True`, with acceptance around 0.62–0.68 rather than the previous
zero-token failure.  Evidence is retained at
`.cache/q38-engine/triton/q38-evidence-v3/graph-mamba-reset-a7-tracking/` and
`.cache/q38-engine/triton/q38-evidence-v3/graph-mamba-reset-a7-bang3/`.

This validates patch 005 for the observed graph/state reproducer, but does not
close M6/M7 or prove that every graph/state failure has the same cause.  The
full graph grow/shrink matrix, 100-cycle/native-256K and eight-hour soak,
optimized-kernel parity, and DeepSeek-relative performance gates remain open;
the corresponding generic SGLang fix should be proposed upstream only with a
minimal regression fixture and the same evidence.

## 2026-08-30 graph-mamba-reset release-gate progress

The rebuilt A7 candidate subsequently completed the long correctness probes:

* exact-tokenizer BANG-001 completed 100/100 C1→C2→C1 cycles at 120000-token
  cached/fresh prompts (`status=pass`, `detections=0`, raw IDs observable,
  response/prompt counts exact, non-finite values 0).  The summary is
  `.cache/q38-engine/triton/q38-evidence-v3/graph-mamba-reset-a7-bang100/bang-001-summary.json`;
* a bounded native-context request completed at exact 260000 prompt tokens
  (`cycles=1`, `status=pass`, raw-token observable, zero detections, errors 0,
  non-finite values 0) in
  `.cache/q38-engine/triton/q38-evidence-v3/graph-mamba-reset-a7-native256k/native-256k-soak.json`.
  This run intentionally used `--skip-hardware-preflight` after the worker
  SSH known-host check failed, so it is a context/correctness diagnostic and
  not the paired M6 soak gate;
* the isolated optimized/reference QSA fixture passed all six executable
  checks (BF16 and FP8 E4M3 sparse GQA prefill/chunk plus BF16 MQA prefill and
  decode), with no non-finite values.  The artifact is
  `/tmp/q38-evidence-v3/graph-mamba-reset-qsa-parity/qsa-parity.json`.

The paired hardware checks for the active q38 containers also pass: both
Sparks report the intentional current SM clock below 2000 MHz, CX7 MTU 9000,
and NCCL runtime 2.30.7 with identical SHA-256.  The NCCL report is
`/tmp/q38-evidence-v3/graph-mamba-reset-a7-hardware/nccl-q38.json`; the
reporter now defaults to the repository-owned `q38-engine-head/worker` names
instead of the exited legacy recipe containers.

The A7 graph-state fix therefore clears the observed `!!!!` reproducer under
both the tracking boundary and 100-cycle graph replay workload, and the
optimized kernels match the local torch reference for the current fixture.
The paired hardware-preflight native-256K run, eight-hour mixed-traffic soak,
full lifecycle matrix on A7, expanded QSA boundary/reference coverage, and
DeepSeek-relative throughput/tokens-per-joule gates are still required before
M6/M7 can close.

## 2026-08-30 radix-lineage quarantine containment

The canary containment path now also closes the cache-revival gap observed in
the raw-canary9 audit.  Patch `006-q38-radix-quarantine` is applied to the
immutable `mamba_radix_cache.py` source with input digest
`c90dd4f835b273673b9e2289624023469719041b6499b779818f3e5f4da455cb` and
post-write digest
`85794d701b998d55d0c0a187746dad36c87d305b86156d710ce8f550bac40bab`.
Finished and chunked-unfinished cache paths honor the request's
`skip_radix_cache_insert` marker, and the matcher returns its existing empty
match when the process-local `Q38_RADIX_FORCE_MISS=1` latch is set after a
repeated raw token-zero event.  `SGLANG_RADIX_FORCE_MISS=1` remains emitted as
a compatibility diagnostic for an upstream implementation that may expose
the generic name.

The candidate image `qwen38-gb10-engine:graph-mamba-reset-v3` passed the
in-image unit/patch queue (141 tests, two live tests skipped) and was
synchronized to the worker.  It was intentionally not promoted while the
graph-mamba-reset-v2 native-256K soak was active; that historical hold is now
superseded by the v4 validation below.

## 2026-08-30 graph-mamba-reset-v4 prepared

The latest source (including the `radix_cache_force_miss` diagnostic gauge)
was rebuilt as `qwen38-gb10-engine:graph-mamba-reset-v4` with immutable image
ID `sha256:0d780d196c2c8528d0e25385db8d279e7faef185bbb60306302231a3ada17121`.
The image passed the in-image 141-test suite, vendor verification, metrics
sanitizer, and all four runtime patch postconditions.  The v4 service
replacement and fresh paired evidence are recorded in the next section.

## 2026-08-30 graph-mamba-reset-v4 validation and C6 quarantine recurrence

The approved Q38-only service replacement was completed with the paired
`qwen38-gb10-engine:graph-mamba-reset-v4` image (head/worker image ID
`sha256:0d780d196c2c8528d0e25385db8d279e7faef185bbb60306302231a3ada17121`).
Both ranks reported runtime NCCL 2.30.7, FP8 E4M3 target/draft KV, NEXTN
3/1/4, and the intentional 2000 MHz cap.  A fresh provenance bundle records
equal image/NCCL hashes and equal immutable `/opt/q38-engine` inventories at
`/tmp/q38-evidence-v3/graph-mamba-reset-a7-v4-provenance/20260830T045134Z-incident/`.

The following v4 probes passed:

* exact-tokenizer BANG-001 100-cycle C1→C2→C1 (`detections=0`, raw IDs
  observable, exact counts, non-finite values 0) at
  `/tmp/q38-evidence-v3/graph-mamba-reset-a7-v4-bang100/`;
* bounded native-context diagnostic with four exact 260000-token requests,
  no errors or repeated zeros, at
  `/tmp/q38-evidence-v3/graph-mamba-reset-a7-v4-native256k-diag/`;
* deterministic tool-call, streaming, and non-destructive lifecycle probes
  (abort/cache-eviction remain intentionally skipped without
  `--allow-destructive`); and
* exact-tokenizer two-rank warmup with successful local and worker Triton
  cache postconditions at
  `/tmp/q38-evidence-v3/graph-mamba-reset-a7-v4-warmup-exact/`.

The earlier native-256K mixed soak still failed before its eight-hour target:
after 40 cycles and 1899.44 seconds, four requests in the 50K cache-growth
workload returned the repeated raw token-ID-0 signature.  The preserved
failure bundle is
`/tmp/q38-evidence-v3/graph-mamba-reset-a7-soak8h/failure-bundle/` and the
server stayed healthy.  This is a correctness failure, not a pass, and its
raw-token counter was zero only because the HTTP canary path rejected the
requests before the soak counter could observe generated IDs.

The paired v4 throughput protocol was exact (256 input / 128 output,
thinking disabled, C1/C2/C4/C6, clocks and MTU preflight passed), but the run
was not a release result.  C6 trial 2 produced three canary-rejected streams;
the raw errors and both-rank logs are preserved under
`/tmp/q38-evidence-v3/graph-mamba-reset-a7-v4-throughput/failure-bundle/`.
Medians from the non-failed rows were C1 33.19 stream tok/s and 0.975
tokens/J, C2 50.74 aggregate tok/s and 1.499 tokens/J, C4 74.81 aggregate
tok/s and 2.438 tokens/J, and C6 75.76 aggregate tok/s and 2.496 tokens/J.
The C6 errors make the aggregate median non-release evidence; all values also
remain below the recorded DeepSeek references.

Patch 006 successfully prevents a detected lineage from being inserted or
matched again: after the first three C6 detections, subsequent requests were
forced to cold prefixes and the server remained healthy.  However, the
recurrence happened in an eager C6 batch after the C1–C5 graph buckets had
been exercised, so patch 005/006 contain the symptom but do not establish the
remaining graph/eager batch-state root cause.  M6 (eight-hour native-256K
correctness and no recurrence) and M7 (Hermes C1 ≥40 tok/s plus DeepSeek-
beating C1/C4/C6 throughput and tokens/J) remain open.

After evidence capture, both Q38 v4 containers were restarted to clear the
process-local quarantine latch.  The clean service is again ready at
`/health`, advertises native `max_model_len=262144`, and passed the final
stream and exact structured-tool probes (the latter with a sufficient
128-token completion budget) under
`/tmp/q38-evidence-v3/graph-mamba-reset-a7-v4-final-stream/` and
`/tmp/q38-evidence-v3/graph-mamba-reset-a7-v4-final-tool128/`.  These are
readiness checks only; they do not convert the failed soak or throughput run
into release evidence.

The machine-readable fail-closed audit is preserved at
`/tmp/q38-evidence-v3/graph-mamba-reset-a7-v4-release-gate/release-gate.json`;
its correctness and performance sections remain `passed=false` for the
failures above.

## 2026-08-30 Mia-main kernel cross-check

The current Mia `main` recipe was compared read-only with the pinned Q38
vendor input.  It retains the SM121 packed Triton route and adds a finite
boundary around the QSA varlen softmax when the selected-KV range is empty or
its running sum is zero.  The guard prevents an invalid `-inf/0` attention
result from becoming NaN logits and, downstream, a repeated token-ID-0 run.
The Q38 tree records this as patch `007-q38-qsa-empty-kv-finite` with input
digest `cccb29e4e831c3ccb89da67814bd2f1f40984590f486a672b9c335bcd5c96a2a`
and postcondition
`edd48f3e4f7a9e889d4537374ad95ee9d5953384e2a4199056546e6bc6cceada`.
The patch is intentionally separate from the graph-Mamba and radix
containment patches so a future live result can attribute any change in the
C6 recurrence.  It has passed the repository patch fixture; the image rebuild,
QSA execution parity, and live A7/C6 probes remain required before treating it
as a fix.

The same comparison reinforces the ownership boundary: SGLang owns generic
QSA/scheduler/kernel behavior, while this repository owns the pinned route,
patch transaction, profile, canary, quarantine, and evidence gates.  The
public SGLang thinking+tools report and Mia's FP8-KV guidance remain incident
provenance, not a substitute for the Q38 native-256K release gate.

## 2026-08-30 graph-mamba-reset-v6 / QSA finite-boundary validation

The downstream queue now includes patch `007-q38-qsa-empty-kv-finite`, which
adds a finite-zero result for an empty selected-KV range or zero softmax running
sum in the SM121 packed varlen QSA fallback.  The v6 image was rebuilt from
the same pinned vendor input, synchronized to the worker, and promoted with
image digest
`sha256:6695b06e63efd69d50cf965ec12f83f3ff0f10a59373450b077198385783a334`.
Both ranks report the patched source digest
`edd48f3e4f7a9e889d4537374ad95ee9d5953384e2a4199056546e6bc6cceada`, runtime
NCCL 2.30.7, FP8 E4M3 target/draft KV, and the intentional 2000 MHz cap.

The exact-tokenizer v6 BANG-001 run completed 100/100 C1→C2→C1 cycles with
thinking and deterministic tools.  Its artifact is
`.cache/q38-engine/triton/q38-evidence-v3/graph-mamba-reset-v6-bang100-exact-container/bang-001-summary.json`;
it records `status=pass`, `detections=0`, raw IDs observable, exact prompt and
response counts, and `nonfinite_numeric_values=0`.

The QSA patch and provider-side `SGLANG_SANITIZE_NAN_LOGITS=1` backstop do not
close the C6 recurrence.  With A7 (C1–C5 graphs and eager C6), C6 trial 2 had
2/6 streams rejected by the raw-token canary after SGLang logged
`NaN detected in verify: target model logits`; the paired artifact is
`/tmp/q38-evidence-v3/graph-mamba-reset-v6-c6-env.M2gBLw/throughput-energy.json`.
An A5 candidate with graph buckets through 28 reproduced the same boundary
more strongly (6/6 trial-2 streams rejected), at
`/tmp/q38-evidence-v3/graph-mamba-reset-v6-a5-c6-env.HWHgNk/throughput-energy.json`.
This rules out “A7 eager fallback only” as a sufficient explanation.  The
sanitizer is deliberately retained as a diagnostic/backstop; it cannot turn a
NaN-producing verify into a correctness pass.  M6/M7 remain open pending the
speculation/state/QSA isolation matrix, lifecycle closure, and the eight-hour
native-256K soak.

## 2026-08-30 graph-path isolation and downstream containment

The next isolation pass held FP8 E4M3 KV, SM121 packed Triton QSA, Mamba
float32, radix reuse off, and the same C6 protocol constant while varying only
the speculative graph paths.  The results localize the recurrence to the
combination of NEXTN and CUDA-Graph state, but do not establish that either
individual graph implementation is the sole root cause:

| arm | target-verify graph | draft-decode graph | NEXTN | C6 result |
| --- | --- | --- | --- | --- |
| A0/A1 oracle/eager controls | off | off | off/on | 3/3 and 3/3, no errors |
| A2 target-only graph | on | n/a | off | 3/3, no errors |
| A3 graph + NEXTN (2/2) | on | on | on | recurrent target-logit NaN / ID-0 canary |
| A8 draft-eager isolation | on | **off** | on (2/2) | 5/5, no request errors or non-finite values |
| target-eager isolation | **off** | on | on (2/2) | 5/5, no request errors or non-finite values |

The A8-equivalent *short, non-thinking diagnostic* is recorded at
`/tmp/q38-evidence-v3/graph-isolation-v1-steps2-draft-eager-c6/throughput-energy.json`;
its diagnostic medians were 84.93 aggregate tok/s, 17.28 stream tok/s, and
2.878 tokens/J at C6.  The target-eager run is at
`/tmp/q38-evidence-v3/graph-isolation-v1-steps2-target-eager-c6/throughput-energy.json`;
with 86.79 aggregate tok/s, 17.26 stream tok/s, and 2.818 tokens/J.  Both
commands intentionally used `--skip-hardware-preflight`, so the harness
`status=fail` is an evidence classification and not a correctness failure;
the rows themselves had zero request errors and zero non-finite values.

The logs from the all-graph A3 arm contain
`NaN detected in verify: target model logits` followed by the repeated raw
token-ID-0 canary.  With the draft-decode graph disabled, or with target
verification forced eager, the same NEXTN C6 load remained finite.  This is
the current minimal causal boundary for an upstream reproducer.  It is not a
license to claim that either eager switch fixes the underlying SGLang bug.

Downstream ownership is now explicit in the profile schema.  The new
`a8-nextn-draft-eager` profile exports a versioned draft/target graph policy,
keeps target graphs for a performance diagnostic, disables radix reuse, and is
marked `metadata.release_candidate=false`.  `a4-nextn-radix-eager` remains the
correctness-first operational fallback.  The patch queue entries
`008-q38-draft-decode-graph-toggle` and
`009-q38-target-verify-graph-toggle` are forensic switches only; they are
anchor-checked, digest-checked, and never mutate an already-serving
container.

The generic fix belongs in SGLang's speculative worker/verify graph and
metadata lifecycle (with a minimal graph grow/shrink regression fixture).  The
Q38 repository owns the pinned image, patch queue, profile policy, raw-token
canary/quarantine, and evidence gates that contain the issue until an upstream
release passes the same matrix.  M6 and M7 remain open: no eight-hour native
256K soak or DeepSeek-relative performance claim is implied by this diagnostic
isolation result.

## 2026-08-30 A8 long-context falsification

The bounded C6 result above does not generalize to the real Hermes workload.
The rebuilt paired `graph-isolation-v2` image was launched with the exact
`a8-nextn-draft-eager` policy (target-verify graph on, draft-decode graph off,
NEXTN 3/1/4, radix reuse off, FP8 E4M3 KV) and exercised with the exact
tokenizer at a 120K context target, 33K fresh tail, thinking/tools BANG
protocol. It failed in cycle 0 (`c1-warm`) before a response was accepted:

```
Q38 raw token canary detected repeated token id 0 loop; refusing to append generated IDs
(phase=decode, positions=[0, 1, 2, 3])
```

The machine-readable failure is
`/tmp/q38-evidence-v3/graph-isolation-v2-a8-bang3/bang-001-summary.json` and
the paired rank logs are preserved under
`/tmp/q38-evidence-v3/graph-isolation-v2-a8-transition/`. The artifact records
`completed_cycles=0`, `status=fail`, and `raw_token_ids_observable=false`
because the HTTP canary rejected the generated IDs; the server also logged a
sanitized sampler NaN earlier in the run. Therefore A8 is a forensic
containment switch, not a production fix: disabling only the draft-decode
graph is insufficient for long thinking/tools traffic. A4 remains the
correctness-first operational fallback, and M6/M7 stay open until a generic
SGLang graph/state fix passes the native-256K lifecycle matrix.

## 2026-08-30 A4 fallback recovery check

After the A8 falsification, both Q38 containers were restarted from the same
paired `graph-isolation-v2` image under `a4-nextn-radix-eager`: NEXTN 3/1/4,
radix/GDN reuse on, all decode graphs off, FP8 E4M3 KV, native 262,144 context,
and the intentional 2000 MHz cap.  `/health` and `/v1/models` were ready on the
head, and the direct launcher reported both ranks reachable with equal image
and NCCL hashes.

The new streaming smoke and deterministic structured tool-call smoke both
passed with zero non-finite values and no repeated raw token-ID-0 run.  A
paired three-trial C6 diagnostic also had zero request errors and zero
non-finite values; its medians were 92.89 aggregate tok/s, 20.30 per-stream
tok/s, and 3.225 output tokens/GPU-rail-J.  Clock/MTU preflight passed and the
raw samples are in
`/tmp/q38-evidence-v3/graph-isolation-v2-a4-c6-exact/throughput-energy.json`.
The non-destructive `normal-completion` and `tracking-boundary` lifecycle
probes also passed with raw IDs observable, no repeated zero, and zero
non-finite values; their artifacts are under
`/tmp/q38-evidence-v3/graph-isolation-v2-a4-lifecycle-normal/` and
`/tmp/q38-evidence-v3/graph-isolation-v2-a4-lifecycle-tracking/`.

The exact-tokenizer BANG-001 workload was then rerun inside the head
container, where the model tokenizer is available.  A cold one-cycle run
after an explicit `/flush_cache` and a warm three-cycle run both passed with
exact prompt/response counts, raw IDs observable, zero detections, and zero
non-finite values.  The full 100-cycle C1→C2→C1 run under the same 120K
context target, 33K fresh tail, thinking/tools, and 2000 MHz cap also passed
100/100 cycles.  Its machine-readable artifact is
`/tmp/q38-evidence-v3/graph-isolation-v2-a4-bang100-thinking-tools/`;
the cold confirmation is under
`/tmp/q38-evidence-v3/graph-isolation-v2-a4-cold-bang1-thinking-tools/`.
This closes the bounded A4 fallback BANG requirement, but it is not the
eight-hour mixed soak and does not make A4 an M7 performance pass.

The harness marked that artifact non-release because this host run lacked the
optional local Transformers tokenizer (`token_count_exact=false`); the values
are therefore a recovery diagnostic, not an M7 comparison.  They also remain
below the recorded DeepSeek C6 reference, so the A4 fallback does not close
M7.

The final fail-closed audit combining the exact 100-cycle BANG evidence,
lifecycle bundle, native-256K soak, paired provenance, and DeepSeek comparison
is `/tmp/q38-evidence-v3/graph-isolation-v2-release-gate-audit/release-gate.json`.
It correctly reports `passed=false`: lifecycle has skipped destructive cases,
the soak ended after 1,899.44 seconds with four errors, and the performance
checks do not exceed the DeepSeek references. No release claim is made.

## 2026-08-30 speculative mixed-prefill isolation

The A2 target-only graph arm passed the cold long-context BANG workload, while
A1 (NEXTN eager, radix disabled) reproduced the failure when the two long
prefills were allowed to overlap: the rank logs recorded a sampler NaN and the
second request was stopped by the raw ID-0 canary.  A single 120K request on
the same A1 service was finite and completed normally.  This distinguishes
the incident from a target graph-only failure.

As a scheduler experiment, restarting A1 with `--prefill-max-requests 1`
serialized those prefills; the exact-tokenizer cold BANG then passed 1/1 with
raw IDs observable and no non-finite values.  Repeating the same serialized
prefill policy on A8 (target verify graph on, draft decode graph off, radix
disabled) also passed 1/1 under the 120K + 33K thinking/tools workload.  The
paired artifacts are under
`/tmp/q38-evidence-v3/graph-isolation-v2-a1-cold-bang1/`,
`/tmp/q38-evidence-v3/graph-isolation-v2-a1-serial-cold-bang1/`, and
`/tmp/q38-evidence-v3/graph-isolation-v2-a8-serial-cold-bang1/`.

This is a strong scheduler/state-overlap signal, not yet a generic SGLang
root-cause proof: the production graph arm and the full lifecycle/soak matrix
still need to be tested with the serialization guard before any performance
or release claim.

The serialized A5 production probe (both target and draft graphs plus radix)
passed the cold long-context BANG request, but a six-way short C6 throughput
probe still produced five request errors and a target-verify NaN.  Therefore
prefill serialization contains the long mixed-prefill recurrence but does not
repair the independent C6 graph-bucket failure.  The A7 policy is therefore
now stricter: it keeps target graphs only through C5, forces the independent
NEXTN draft-decode graph eager, and uses eager target execution above C5.
This follows the A8 long-context result and is the next production-safe
comparison arm.

## 2026-08-30 rebuilt image and A4 recovery smoke

The scheduler-guard changes were built and verified as
`qwen38-gb10-engine:scheduler-guard-v1` with immutable image ID
`sha256:6075d0bf606f8573e0a6a433dc9050e197422da912e8e7309d326ef68a1fd630`.
The paired worker received the same image and the direct launcher confirmed
matching NCCL `libnccl.so.2.30.7` hashes before launch. The image contract
reports the intentional 2000 MHz cap, native-262144 profile contract, and
FP8 target KV.

Only the approved Q38 containers were replaced. The running A4 fallback is
healthy on both ranks, with `/health` and `/v1/models` returning 200, model
`max_model_len=262144`, CX7 interfaces at MTU 9000, and startup logs showing
runtime NCCL 2.30.7. Its prefill and decode CUDA-Graph timings are both zero
by policy.

Inside the rebuilt head image, the exact-tokenizer thinking/tools BANG smoke
after `/flush_cache` passed 1/1 at 120,000 cached + 33,000 fresh tokens;
raw IDs were observable, repeated-zero detections were 0, and non-finite
numeric values were 0. The artifact is
`/tmp/q38-evidence-v3/graph-isolation-v3-a4-rebuild-cold-bang1/`.

A diagnostic head-only C6 probe (the container has no worker SSH key, so it
does not claim paired power) also had zero errors/non-finite values with exact
256-token prompts. It measured 24.17/42.27/56.13 aggregate tok/s at
concurrency 1/2/4 and 1.747/2.365/3.172 head-rail tokens/J; the raw artifact
is `/tmp/q38-evidence-v3/graph-isolation-v3-a4-rebuild-c6/`. These numbers
are operational evidence only; the paired DeepSeek-relative M7 gate remains
open.

## 2026-08-30 A4 QSA parity and complete lifecycle matrix

While the rebuilt A4 service remained healthy, the runtime-image QSA parity
fixture was executed on CUDA with the exact optimized operators. All seven
checks passed with finite outputs: BF16 sparse-GQA prefill and chunk-prefill,
FP8 E4M3 sparse-GQA prefill and chunk-prefill, the SM121 empty-selected-KV
boundary, and MQA prefill/decode. The fixture also exercised prefill/decode/
verify phases, batch transitions 1/2/4/6, page/tracking boundaries, pointer
alignments 16/32/64, and context boundaries 63/64/65 through 255/256/257.
Maximum absolute errors were 0.015625 or lower for sparse-GQA, exactly zero at
the empty-KV boundary, and below 1e-6 for MQA. The machine-readable artifact
is `/tmp/q38-evidence-v3/graph-isolation-v3-a4-qsa-parity/qsa-parity.json`.

The same A4 instance then ran the full one-cycle BANG-001 lifecycle matrix.
All ten variants passed with zero request errors and zero non-finite values:
normal completion, client disconnect, abort-all, retract/continue,
immediate retry, cache eviction/flush, C4-to-C1, effective-max-to-C1,
tracking-boundary, and page-boundary. The service remained healthy (HTTP 200)
after every control. Streaming disconnect/abort/retract/cache-eviction cases
cannot expose post-disconnect raw IDs by design, so their evidence is scoped to
the lifecycle control and health result; the remaining response cases include
exact raw-token observations. The artifact is
`/tmp/q38-evidence-v3/graph-isolation-v3-a4-lifecycle-full/bang-001-lifecycle.json`.

These runs close the current A4 numerical-parity and lifecycle evidence slice,
but they do not close M6 or M7. The native-256K eight-hour soak has not yet
returned a passing artifact, and the paired DeepSeek-relative performance run
still has to exceed all C1/C4/C6 throughput and tokens/J thresholds.

## 2026-08-30 scheduler-guard-v2 deployment and cross-callback canary smoke

The callback-boundary canary fix was rebuilt as
`qwen38-gb10-engine:scheduler-guard-v2` and synchronized to both Sparks. The
head and worker image IDs are identical:
`sha256:92754488e61602e93826125aebaa7e0fe2a700bcfa005670ccd9550da08410e3`.
The direct launcher replaced only the approved Q38 containers; the legacy
Qwen and DeepSeek containers remain stopped. The paired direct state records
matching image IDs and NCCL SHA-256 values, with CX7 MTU-9000 and the
intentional 2000 MHz cap preflights enabled.

The running A4 fallback reports native `max_model_len=262144`, FP8 E4M3 KV,
NEXTN 3/1/4, and both prefill/decode CUDA graphs disabled by policy. The
process log reports runtime NCCL 2.30.7; inside the image
`torch.cuda.nccl.version()` is `(2, 30, 7)` and `/proc/1/maps` resolves
`/nccl/libnccl.so.2.30.7`. The service returned HTTP 200 on `/health` after
startup and after the test.

An exact-tokenizer one-cycle BANG-001 run with 120,000 cached prompt tokens,
33,000 fresh-tail tokens, thinking and tools enabled, and 128 output tokens
passed in 89.70 seconds. Prompt and response counts were exact, raw IDs were
observable, repeated-zero detections were 0, and non-finite values were 0.
The raw bundle is
`/tmp/q38-evidence-v3/graph-isolation-v3-a4-v2-smoke/`.

The same service exposed a mean speculative acceptance length of 2.969 and an
acceptance rate of 0.656 for this smoke. These are diagnostic values only:
the A4 eager fallback is not a throughput release profile, and M6's native
256K soak plus M7's paired DeepSeek-relative C1/C4/C6 and tokens/J gates
remain open.

## 2026-08-30 speculative state ownership integration

The downstream adapter now reaches the real NEXTN boundaries in the pinned
SGLang tree. Patch 010 stages the provider's bounded draft-token rows before
target verification. Patch 011 commits the target-verified extension only
after the raw-token guard and `Req.output_ids` append, avoiding the earlier
pre-append prefix-length race. Prefix lineage uses a versioned composable
SHA-256 chain, so each verify callback extends only the newly accepted token
window instead of copying the native context. A committed request may stage
the next speculative round without releasing and reacquiring its stable slot.

The integration is covered by the local state/adapter/patch tests (163 tests,
5 skips). The `scheduler-guard-v5` image is the next deployment candidate;
native startup and one-cycle BANG smoke still need to pass before this slice
can be called live. The callbacks are downstream containment and evidence
hooks; the generic graph/state ownership fix remains an upstream SGLang change
candidate. M6's native-256K eight-hour soak and M7's paired DeepSeek-relative
C1/C4/C6 throughput and tokens/J gates remain open.

## 2026-08-30 scheduler-guard-v7 live overlap validation

The FIFO pending-draft state change was rebuilt as
`qwen38-gb10-engine:scheduler-guard-v7` with immutable image ID
`sha256:ba4dfd1e22468643f05554525c78cc03c08d33ea229d6308017493ed85616049`.
The identical image digest is running on head and worker. Both `/health` and
`/v1/models` return HTTP 200; the served model advertises
`max_model_len=262144`. Startup completed with runtime NCCL 2.30.7, the
intentional 2000 MHz clock cap, FP8 E4M3 KV, and the A4 NEXTN 3/1/4 profile.
No state-hook rejection, raw-token containment event, initialization failure,
traceback, or generic error appeared during startup or the smoke request.

An exact-tokenizer BANG-001 one-cycle run with thinking and tools enabled,
120,000 cached prompt tokens, 33,000 fresh-tail target (153,015 exact fresh
tokens), and 128 requested output tokens passed in 100.22 seconds. Raw token
IDs were observable, prompt/response counts were exact, repeated-zero
detections were 0, and non-finite numeric values were 0. The completion was
56 tokens in 2.17 seconds; the container artifact is
`/root/.triton/q38-v7-bang/bang-001-summary.json`.

This closes the native startup and one-cycle overlap validation for the
downstream containment slice. M6's native-256K eight-hour soak and M7's paired
DeepSeek-relative C1/C4/C6 throughput and tokens/J gates remain open.

## 2026-08-30 scheduler-guard-v8 stable MTP state-slot rebinding

The v7 100-cycle BANG run localized the remaining recurrence to the overlap
MTP commit boundary: it completed nine cycles and then recorded
`NaN detected in verify: target model logits`, followed by the fail-closed raw
ID-0 canary. The same A1 run with Mamba radix reuse disabled stayed finite for
the two cycles completed, which made radix/state-slot ownership the next
source-level candidate rather than an NVFP4-KV explanation.

Inspection of the pinned SGLang implementation found that
`HybridLinearAttnBackend.update_mamba_state_after_mtp_verify()` accepted
`req_pool_indices` but immediately discarded it, then read the mutable
`forward_metadata.mamba_cache_indices`. Overlap scheduling can replace that
metadata after verify launch and before the result-copy callback. Patch
`012-q38-stable-mamba-state-slot` now re-derives the physical Mamba slots from
the verify request IDs and translates virtual IDs exactly once; it fails closed
if the caller does not provide a complete request-slot vector. This is the
downstream integration patch in this repository. The generic ownership fix
belongs upstream in SGLang and should be proposed with a minimal overlap
regression fixture.

The immutable image `qwen38-gb10-engine:scheduler-guard-v8` has ID
`sha256:7095368c889293d3756ee9a9d80e33a04aad49b64df6fbb53eb849b221e18900`;
the same image and patched source digest (`8918212f...0bbde`) are present on
both Sparks. It reports runtime NCCL 2.30.7, FP8 E4M3 KV, native
`max_model_len=262144`, A4 NEXTN 3/1/4, and the intentional 2000 MHz cap.

With radix reuse enabled, the exact-tokenizer thinking/tools BANG workload
(132,000 cached + 33,000 fresh-tail target, 128 output tokens) passed 1/1,
10/10, and 100/100 cycles. The 100-cycle artifact reports exact prompt and
response counts, observable raw IDs, `detections=0`, and
`nonfinite_numeric_values=0`; it is retained at
`/tmp/q38-evidence-v4/bang-100-v8/`.

The ten-case lifecycle matrix, streaming smoke, and structured tool-call
smoke also passed on v8. Exact paired warmup at shapes 128/1,024/4,096/16,384
passed with no request/non-finite errors and both head and worker cache
postconditions; its artifact is
`/tmp/q38-evidence-v4/warmup-exact/warmup.json`. The native-256K mixed-traffic
8-hour soak has now been started as detached client `q38-v8-soak`; its
progress and final artifact are written below
`/tmp/q38-evidence-v4/soak-v8/`.

These results close the 100-cycle correctness and warmup slice for v8, but M6
remains open until the soak completes and the final post-ready/JIT and Hermes
C1 checks are recorded. M7 remains open until paired DeepSeek-relative C1/C4/C6
throughput and tokens/J exceed all release thresholds.

## 2026-08-31 scheduler-guard-v8 native-256K soak failure

The first native-256K mixed-traffic soak did not close M6. It stopped at cycle
33 after 1,562.47 seconds while four concurrent
`native-256k-thinking-tools` requests were active (cycle 32, request index 3).
The provider logged `NaN detected in sampler: next_token_logits`; the
fail-closed Q38 canary then observed a repeated raw token-ID-0 run at positions
0 through 3 and returned HTTP 400 for all four affected requests. The artifact
is `/tmp/q38-evidence-v4/soak-v8/native-256k-soak.json`; incident logs are
under `/tmp/q38-evidence-v4/soak-v8/failure/`.

The run recorded 128 raw-token-observable responses, exact prompt and response
counts, zero externally returned non-finite values, and zero canary detections
in the summary because the guard intentionally rejected the corrupt requests.
Those values do not make the run a pass: `errors=4` and `stop_reason=request-error`
keep M6 closed. The service remained healthy after containment and enabled the
process-local radix force-miss latch. This is a new high-concurrency native
prefill/verify reproducer for the upstream SGLang investigation; the v8 stable
Mamba-slot patch is necessary but not sufficient.

## 2026-08-31 QSA prefill finite-boundary containment (patch 013)

The source investigation following the v8 soak failure identified a second,
independent numerical boundary candidate in the pinned SGLang QSA
implementation. Both sparse prefill Triton kernels in `qsa/sparse_attn.py`
divided their online softmax accumulator by `normalizer[:, None]` without
checking for an empty or invalid selected-KV row. A zero normalizer is a
plausible direct path from stale QSA metadata to NaN attention, NaN target
logits, and the raw token-ID-0 (`!`) loop. The original source digest is
`3edcf41aefc3ae65df8ad616b1e03720fce2fdd8f9e4fed85d9d51f347c7e0f6`; the
patched digest is
`83a887a2c57ffd6ae78c18d2b7cfbb7e21aa19c56deefe62b06fd7b16a894455`.

Downstream patch `013-q38-qsa-prefill-finite` now guards both dense and
chunked prefill: invalid/zero-normalizer rows and non-finite output are stored
as finite zero vectors. The patch queue unit tests pass (165 tests, 5 skips),
Python bytecode compilation passes, and the patch is included in the next
immutable image build. This is a fail-closed containment measure, not proof
that the indexer or scheduler is correct; the generic ownership and upstream
regression requirements are recorded in `docs/UPSTREAM_HANDOFF.md`.

The A4 diagnostic process with `SGLANG_ENABLE_ASYNC_ASSERT=1` subsequently
failed at cycle 58 after 2,737.56 seconds (four request errors; first failure
was the `190k-prefix-extension` member). The worker log contained the expected
asynchronous `NaN detected! sampler: next_token_logits` device-side assertion.
This toggle changes detection timing only and is not a fix; the failure
artifact is `/tmp/q38-evidence-v4/diag-async/native-256k-soak-progress.json`.

## 2026-08-31 scheduler-guard-v9 A7 graph-safe validation

Patch 013 was included in `qwen38-gb10-engine:scheduler-guard-v9`, whose
immutable image ID is
`sha256:505599d44c2c7759d623d41e9e7732f0498fb064c3b655b850d976c6fc7c3050`.
The same ID is synchronized to head and worker. The image carries the QSA
finite-normalizer guard (source post-digest
`83a887a2c57ffd6ae78c18d2b7cfbb7e21aa19c56deefe62b06fd7b16a894455`), runtime
NCCL 2.30.7, FP8 E4M3 KV, native 262,144 context, and the intentional 2,000
MHz cap.

The A7 `a7-production-graph-safe` profile is serving with
`prefill_max_requests=1`, target CUDA-Graph decode buckets C1--C5, eager
draft decode, target-verify graph enabled, and eager fallback above C5. A
one-cycle exact-tokenizer BANG diagnostic completed without an error, raw
token-ID-0 run, or non-finite value. The exact 100-cycle C1→C2→C1 run then
completed 100/100 cycles: cached prompt 120,000 tokens, fresh prompt 153,015
tokens, exact provider response counts, raw IDs observable, repeated-zero
detections 0, and non-finite values 0. The artifact is preserved at
`/tmp/q38-evidence-v5/v9-a7-exact-bang100/artifacts/`.

This closes the bounded A7 BANG gate and passes the prior v8 cycle-58 failure
boundary, but it does not close M6: the native-256K mixed eight-hour soak,
full lifecycle/recovery matrix, post-ready JIT audit, and Hermes C1 check are
still required. M7 remains open until the identical DeepSeek C1/C4/C6
throughput and tokens/J thresholds are exceeded.

The first v9 A7 mixed-soak attempt then reproduced the incident at the second
traffic class. The initial 260K native thinking/tools cycle completed with
four finite responses; the following `190k-prefix-extension` cycle logged a
sampler `next_token_logits` NaN and four repeated raw token-ID-0 runs, which
the guard rejected with HTTP 400. The exact-tokenizer artifact and paired rank
logs are preserved under `/tmp/q38-evidence-v5/v9-a7-soak-failure/`. This
confirms that serialized prefill plus the QSA finite-normalizer guard contains
the bounded BANG workload but does not yet repair the longer native-context
state/graph transition. The soak harness now accepts an externally captured
paired clock/MTU report (`--hardware-preflight-report`) so future container
runs do not require mounting SSH credentials; the host report for this attempt
is `/tmp/q38-evidence-v5/v9-a7-host-preflight/paired-preflight.json`.

## 2026-08-31 scheduler-guard-v9 A7 bounded mixed-soak reproduction

The fresh v9 A7 process was rerun with the exact runtime tokenizer and an
externally captured paired clock/MTU preflight report. The eight traffic
classes covered native-256K thinking/tools, the 190K cached-prefix extension,
120K and 32K thinking, a 1K non-thinking control, and 40K→45K→50K cache growth.
Four requests were admitted per cycle with `prefill_max_requests=1` and 128
output tokens.

The bounded run completed 26 cycles (104 raw-token-observable responses) in
1,298.48 seconds. Prompt/response token counts were exact; request errors,
non-finite values, and repeated raw token-ID-0 detections were all zero. The
paired preflight passed with head/worker current SM clocks of 1,982/1,969 MHz
under the intentional 2,000 MHz cap and CX7 MTU 9000 on both links. The
artifact and both rank logs are preserved at
`/tmp/q38-evidence-v5/v9-a7-soak-repro2/` and the reviewed summary is
`results/2026-08-31-v9-a7-bounded-soak.md`.

This is a clean bounded reproduction after the earlier v9 mixed-soak failure,
but it is not an M6 pass: the required eight-hour native-256K soak,
lifecycle/recovery evidence, post-ready JIT audit, and Hermes C1 check remain
open. M7 remains blocked on those correctness gates and the paired
DeepSeek-relative throughput/tokens-per-joule comparison.

## 2026-08-31 v9 A7 current-image M6 preflight slices

After the bounded soak, the fresh v9 A7 process passed the paired exact-token
warmup ladder (128/1,024/4,096/16,384), a post-ready JIT audit with zero new or
changed cache entries on both ranks, the thinking-enabled streaming contract,
and the exact structured tool-call contract with observable raw IDs. The full
ten-case lifecycle matrix also passed with the explicitly destructive abort and
cache-eviction/flush controls enabled; the service remained healthy afterward.
The artifacts are retained under `/tmp/q38-evidence-v5/` in the
`warmup-v9-paired2`, `jit-audit-v9`, `stream-v9`, `tool-v9`, and
`lifecycle-v9-full` directories, with a reviewed index in
`results/2026-08-31-v9-a7-m6-preflight.md`.

The fresh native-256K eight-hour soak is now running in a separate tmux
session (`q38-v9-a7-soak-8h`) with exact tokenizer and external paired
clock/MTU preflight evidence. M6 remains open until its `elapsed_seconds`
reaches 28,800 with zero request errors, non-finite values, and repeated raw
token-ID-0 detections; M7 remains open pending the passing A5 performance and
tokens/J comparison.

## 2026-08-31 v11 A8/A0 long-context isolation

The required v9 A7 eight-hour attempt was stopped by the fail-closed canary at
cycle 9 (507.40 s): the `native-256k-thinking-tools` workload logged sampler
NaN and four raw token-ID-0 loops. The preserved failure bundle is
`/tmp/q38-evidence-v5/v9-a7-soak-8h-failure-20260831T0419/`; this keeps M6
closed despite the earlier bounded 26-cycle pass.

The paired v11 image (`sha256:7222b0c35e26221330d1d778021174304bbcd944f215ab6d45432b1f6336c0c5`)
was then used for a controlled isolation. A8 (target graph + NEXTN, draft
eager, radix disabled) reproduced the NaN/ID0 failure in its first 260K×4
cycle, while a 120K single C1→C2→C1 BANG passed. A0 (graphs, NEXTN, and radix
all disabled) passed the same native 260K×4 soak for two cycles/eight
responses with exact counts and no non-finite values. The reviewed comparison
is `results/2026-08-31-v11-a8-a0-long-context-isolation.md`.

This removes radix reuse as a sufficient explanation and prioritizes a
long-context NEXTN/graph state or QSA/Mamba metadata transition. The result
does not identify one kernel as the root cause: the repository continues to
own containment and evidence, while the generic state/epoch, scheduler, graph
replay, and QSA semantic fix belongs upstream in SGLang. A2 (target graph
without NEXTN) and A1/A3 follow-up arms remain required before changing the
release profile. M6 and M7 remain open.

The A2 follow-up independently failed the same 260K×4 first cycle after
570.45 s with sampler NaN and two raw ID-0 canary rejections, even though
NEXTN and radix were disabled. The graph-free A1 arm emitted no NaN/canary,
but its four long requests exceeded the 600 s client timeout; a separate
120K single C1→C2→C1 BANG on A1 passed with zero detections and non-finite
values. These results make target CUDA Graph replay/state the strongest
current trigger, not a proven single-kernel root cause. The complete A2/A1
comparison and artifacts are in
`results/2026-08-31-v11-a8-a0-long-context-isolation.md`; M6 remains open.

## 2026-08-31 scheduler-guard-v12 graph-audit instrumentation

The graph-forensics slice is now included in
`qwen38-gb10-engine:scheduler-guard-v12`
(`sha256:7515419348c7ecd0f2d14dceccae87b928c64707953673dbcbf0af7e4d0032ce`).
The immutable image ID is identical on head and worker. The opt-in
`SGLANG_LOG_DECODE_GRAPH_KEY=1` setting is propagated to both ranks, and
`scripts/graph_audit.py` parses replay keys, worker/mode/raw batch metadata,
legacy decode-batch graph state, sampler NaNs, and Q38 raw-token canaries.
Missing replay keys are reported as `unobservable`; a NaN or canary is a
failure, and a correlated replay record is explicitly treated as an upstream
handoff signal rather than proof of a particular kernel root cause.

The v12 A1 graph-free/NEXTN-eager service is healthy with native `262144`
context and FP8 KV. Both containers have the logging switch and audit utility;
thinking stream and structured tool-call smokes pass with exact tool output,
no non-finite values, and no repeated raw token zero. These are startup/API
and instrumentation checks only: A1 intentionally does not exercise target
CUDA-Graph replay, so the native-256K M6 soak and M7 throughput/tokens-per-joule
gates remain open.

## 2026-08-31 exact rendered-prompt budget contract

The first v12 A2 graph-audit attempt was stopped before a response completed.
Its client-side exact tokenizer fitter counted only the raw user content when
declaring a 260K prompt, while SGLang serves the rendered Qwen template with a
system frame, tool schema, thinking markers, and generation prompt.  The
resulting request was not valid native-context evidence and was discarded; the
two containers were then stopped with the approved direct lifecycle command.

The harness now counts the same render-then-`encode(add_special_tokens=False)`
path as SGLang, fits repeated records at or below the requested budget, reserves
the requested completion and a 1,024-token cycle-marker margin, and exposes
both rendered and raw user-content counts in the manifest.  The Rust tokenizer
backend is used for fitting probes so an intentionally over-target candidate
does not emit a misleading max-length warning.  `prompt_budget_ok` is now part
of both BANG and mixed-soak correctness gates.  Synthetic-tokenizer regression
fixtures cover the upper-bound and tool/thinking-template contracts; the full
suite passes with 177 tests and five expected skips.

An exact-tokenizer dry run inside the runtime image reports the corrected
native-256K thinking/tools case at 259,980 rendered prompt tokens (completion
reserve 128; fitted budget 260,992), with no over-length warning.  The updated
workload code was subsequently rebuilt into the v13 serving image and used by
the A2 graph-replay diagnostic documented below.  M6 and M7 remain open.

## 2026-08-31 scheduler-guard-v13 A2 rendered-prompt graph audit

The corrected harness was rebuilt and synchronized as
`qwen38-gb10-engine:scheduler-guard-v13`, immutable image ID
`sha256:88536a31e938d0573a23125956299be3b19a957954a8fb6b785b588981ec1b42`.
The A2 target-graph profile held native 262,144 context, FP8 E4M3 KV, target
decode graphs, NEXTN/speculation off, radix reuse off, and the intentional
2,000 MHz cap. Runtime logs report NCCL 2.30.7. Its exact rendered first
prompt was 259,980 tokens (raw user content 259,657), within the 260,992
fitted budget and the 262,016 native input budget; all manifest workloads
passed `prompt_budget_ok`.

The diagnostic used `--skip-hardware-preflight`, so no clock/MTU pass is
claimed. It failed after 592.77 seconds in cycle 1 with two HTTP 400 request
errors. The server-side canary observed repeated raw token ID 0 at decode
position 0 for two request IDs and rejected them before append/detokenization.
The paired logs contain 276 target decode-graph replays (138 per rank), with
key-size transitions 1 → 4 → 2 → 1; all three logged decode batches had
`cuda graph: True`. A sampler `next_token_logits` NaN was first logged at
22:08:03 UTC during long prefill, before the 22:15:55 UTC key-size-4 canary.
This ordering makes graph replay a strong correlated trigger in the combined
isolation matrix, but is not proof of a specific kernel root cause.

The reviewed summary and raw bundle are
`results/2026-08-31-v13-a2-graph-audit.md` and
`/tmp/q38-evidence-v6/a2-v13-graph-audit/`. The Q38 repository continues to
own admission bounds, fail-closed canary/quarantine, profile containment, and
evidence; the generic state/epoch, scheduler, graph replay, or QSA semantic
fix belongs upstream in SGLang. M6 and M7 remain open.

## 2026-08-31 A1 eager NEXTN boundary

The A1 diagnostic was launched from the immutable KDA-v2 image with native
262,144 context, FP8 target/draft KV, speculation enabled, radix reuse
disabled, both target and draft decode CUDA Graphs disabled, and
`SGLANG_ENABLE_ASYNC_ASSERT=1`.  Both ranks completed model loading, but the
default SGLang warmup failed before an external request: the async assertion
reported `NaN detected! draft_forward step 0` in
`EAGLEWorkerV2.draft_forward`, and the subsequent Triton
`draft_topk1_postprocess` call raised a CUDA device-side assert.  This rules
out CUDA-Graph replay as the sole trigger; it does not by itself identify the
QSA/GDN producer.

The preserved logs are `/tmp/q38-evidence-v7/a1-nextn-eager-cold/` (head
SHA-256 `b57aa37dbec9fc3f2b531797504a153d6a13fa4f3c62de8ec1c7ef874d5a4db6`,
worker SHA-256 `58511b586a8e4f4b004d82a0b4fc78e39f72f21e371eaf3d61ae49957d22d818`).
The result strengthens the upstream handoff: generic speculative state,
scheduler, finite-logit, or model-kernel changes belong in SGLang, while this
repository owns the downstream image pin, profile-level graph/radix
containment, canary/quarantine, and release evidence.  M6 and M7 remain
open.

## 2026-08-31 target/draft KV isolation

The next A1 isolation held the target side at FP8 E4M3 and compared the
in-checkpoint NEXTN draft with FP8 versus BF16 draft KV. Both arms used the
same `kda-v2` image, native 262,144 context, NEXTN 3/1/4, radix disabled,
target/draft decode graphs disabled, and async CUDA assertions. The all-FP8
arm failed during SGLang warmup at `NaN detected! draft_forward step 0`,
followed by the Triton `draft_topk1_postprocess` device-side assert. The
mixed FP8-target/BF16-draft arm completed the thinking+tools C1→C2→C1 BANG
3/3 with raw IDs observable, zero ID-0 detections, zero non-finite values,
and zero request errors; its host-side prompt count was estimate-only, so the
summary remains `unobservable` rather than a correctness pass. Decode logs
showed speculative acceptance rates from 0.69 to 0.78.

This is the cleanest current ownership boundary: the target FP8 QSA/KDA path
is common to both arms, while the failure follows the all-FP8 eager draft
integration. It is therefore an SGLang speculative-worker/KV/state or
invoked-kernel candidate, not a parser-created `!!!` event. Q38 owns the
profile's explicit KV formats, image pin, canary/quarantine, containment, and
evidence; a temporary BF16-draft diagnostic must not be advertised as the
FP8 production fix. The reviewed details and log hashes are in
`results/2026-08-31-a1-kv-isolation.md`.

## 2026-08-31 KDA-QSA route isolation

The direct launcher now propagates the diagnostic-only `Q38_DISABLE_KDA_QSA`
switch to both ranks. A paired A1 run with the switch set to `1` held the
all-FP8 target/draft KV, native 262,144 context, NEXTN 3/1/4, eager decode,
radix reuse off, and async CUDA assertions constant. Unlike the KDA-enabled
all-FP8 run, which failed during warmup at `draft_forward step 0` with NaN and
a Triton top-k device-side assert, the original-QSA route reached readiness.
The #36537-shaped thinking/tool request passed with exact structured output,
observable raw IDs, no repeated ID-0 run, no non-finite values, and exact
53-token provider parity. The short BANG request also had zero detections but
used estimate-only prompt counts and is therefore `unobservable`.

This is a strong route-classification result, not a kernel root-cause proof.
The optimized KDA path or a boundary reached only by it remains the leading
candidate; the next upstream regression must capture draft KV casts, draft
logits, and QSA output for both routes. The detailed report is
`results/2026-08-31-kda-off-a1.md`; M6 and M7 remain open.

## 2026-08-31 A5 lazy Mamba radix strategy (#36537)

The latest public investigation of [SGLang issue #36537](https://github.com/sgl-project/sglang/issues/36537)
identifies an eager radix-state boundary: `extra_buffer` can materialize
Mamba/GDN state before the accepted NEXTN prefix is known, and LRU recycling
can leave draft and target state on different lineages. The profile model now
defaults to `extra_buffer_lazy`; A4 explicitly retains eager `extra_buffer` as
the comparison arm. Direct launch plans export the strategy to both ranks,
and profile tests cover the default and the explicit A/B override.

A fresh A5 process (`qwen38-gb10-engine:implementation-v1`, image ID
`sha256:90e47e29a55be7101a18455ee77bf224a2588cd7413fb9526de345c8e736948b`)
passed the issue-shaped thinking/tools request and its non-thinking control
with exact token counts, structured tool output, observable raw IDs, and no
non-finite values. The same process passed `pause(retract) → continue` and all
non-destructive lifecycle cases. The paired preflight observed 1,982/1,969 MHz
and CX7 MTU 9000 on head/worker.

The exact 256-input/128-output performance slice recorded C1 median 31.07
stream tok/s and 1.021 tokens/J, C4 median 72.56 aggregate tok/s and 2.351
tokens/J, and C6 median 83.95 aggregate tok/s and 2.929 tokens/J. Every C6
trial produced six fail-closed HTTP 400 canary responses after the server
logged `NaN detected in verify: target model logits`; the process remained
healthy, but those rows cannot count toward M7. The reviewed details are in
`results/2026-08-31-a5-lazy-c6-diagnostic.md`, with raw evidence under
`/tmp/q38-evidence-v10/a5-lazy-fresh/`.

This closes the profile-policy implementation and confirms the public
eager-vs-lazy boundary, but it does not close the separate full-graph/C6
speculative state failure. M6 still requires native-256K lifecycle/soak and
post-ready JIT evidence; M7 remains open until a correctness-passing A5
exceeds the DeepSeek C1/C4/C6 throughput and tokens/J references.

## 2026-08-31 implementation-v4 rebuild and final A5 check

The rebuilt `qwen38-gb10-engine:implementation-v4` image was verified and
synced with equal image IDs on both Sparks. It booted the native-262,144 A5
profile with FP8 target/draft KV, NEXTN 3/1/4, lazy Mamba/GDN radix state,
2000-MHz caps, and MTU-9000 links. NCCL evidence again showed
`torch.cuda.nccl.version()`, the mapped library, and the paired head/worker
SHA all at 2.30.7.

The fresh public issue-shaped thinking/tools request reproduced the remaining
failure: target-verify logged non-finite logits, then the raw-token canary
observed the repeated ID-0 run at decode positions `[0, 1, 2, 3]` and returned
HTTP 400. This confirms that `extra_buffer_lazy` is applied and useful as a
profile containment, but is not a complete fix for the full graph/speculative
boundary. The service stayed healthy and was stopped after evidence capture;
the reviewed report is `results/2026-08-31-a5-v4-final.md`.

The post-ready JIT audit completed all four exact shape requests with finite
responses, but both ranks created a new causal-conv Triton cache family after
readiness. The fail-closed result is retained under
`/tmp/q38-evidence-v10/a5-final/jit/`; the warmup ladder must include this
family before an M6 release claim. Native-256K soak, complete lifecycle/
recovery evidence, and M7 performance/energy gates remain open.

The issue harness now writes a redacted `issue-36537-regression.json` even
when the server rejects the request with HTTP 400, preserving the error type,
status, and bounded response body for the canary audit. The change is included
in `qwen38-gb10-engine:implementation-v5`
(`sha256:0eec06e8181a04975c8f8f7a0a80854805ef27c6f3cbbe5455211cd1a3b2da7f`),
which was verified and synchronized with the same image ID on gx10-02. The
image build ran 189 repository tests successfully. The live A5 failure report
above remains v4 evidence; v5 was not relaunched solely to repeat an already
captured failing boundary.
