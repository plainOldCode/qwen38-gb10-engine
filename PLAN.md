# Qwen3.8 GB10 Engine Plan

Status: control-plane, integration hooks, harness, and evidence tooling implemented; live release gates open
Last updated: 2026-08-31
Initial target: Qwen3.8-Flash-Next on 2 x DGX Spark (GB10 / SM121), TP=2

## 1. Mission

Build a correctness-first downstream SGLang engine for Qwen3.8-Flash-Next on
two DGX Sparks. The engine must make request and recurrent-state ownership
explicit, make CUDA Graph replay auditable, preserve the working SM121 QSA
path, and then outperform the local DeepSeek V4 Flash 0731 deployment under
identical throughput and energy protocols.

The engine is not a ground-up inference runtime and is not a general SM121
framework in its first release. It is a pinned SGLang distribution with
independently maintained kernels, a fail-closed patch queue, deterministic
test fixtures, and operational audit tooling.

Correctness precedes speed. A profile that is fast but can silently emit a
repeated token-ID-0 run (the historical `!!!!!!!!` signature) is not a release
candidate. A single ID `0` is valid `!` punctuation for the pinned tokenizer
and must remain observable without being misclassified as corruption.

## 2. Fixed decisions

| Decision | Initial value |
| --- | --- |
| Runtime | SGLang downstream distribution |
| Model | `RadixArk/Qwen3.8-Flash-Next-NVFP4` |
| Hardware | 2 x DGX Spark, GB10 / SM121, TP=2 |
| First context gate | Native 262,144 tokens; Hermes soft cap 256K |
| Later context track | 1M static YaRN, only after native-context closure |
| Weight format | ModelOpt NVFP4 checkpoint |
| Production KV baseline | FP8 E4M3 |
| Mamba/GDN radix state | `extra_buffer_lazy` in production; eager `extra_buffer` only as an explicit A/B diagnostic |
| Speculation target | In-checkpoint NEXTN, 3/1/4 |
| First correctness oracle | Eager, no speculation, no radix reuse, FP8 KV |
| Primary workload | Text reasoning plus structured tool calling |
| API | OpenAI-compatible Chat Completions streaming |
| GPU clock | Intentional 2000 MHz cap on both nodes for every A/B |
| License for original work | Apache-2.0 |

Multimodal serving, vLLM support, a general SM121 abstraction, and production
NVFP4 KV are explicitly outside the first release. Their interfaces must not
be blocked, but they do not delay the native-256K text-and-tools release.

## 3. Problem statement and evidence

### 3.1 User-visible failure

Hermes agent requests can enter a loop that streams `!!!!!!!!` while the
server remains alive and returns HTTP 200. The Qwen tokenizer maps token ID 0
to `!`, so an isolated zero can be ordinary sentence punctuation. Inspection
of the incident established that the engine had already produced a consecutive
run of token IDs `0, 0, 0, ...` before reasoning or tool-call parsing. The
parser only places the corrupt text into `reasoning_content`; it does not
create the corruption.

Thinking plus tools stresses the affected path because it combines long
decode, QSA/GDN state retention, repeated NEXTN draft/target verification,
prefix reuse, and parser-visible streaming.

### 3.2 Known and partially closed causes

1. **Old SM121 sparse decode route.** FlashInfer's TRT-LLM sparse-decode path
   can be numerically correct on SM120 but silently return token ID 0 on SM121
   at long context. SGLang PRs #36806 and #36845 route SM121 to the packed
   one-query Triton QSA fallback. This path remains required.
2. **NVFP4 QSA KV risk.** The QSA-specific NVFP4 KV gather/dequant path is not
   trusted for production. Earlier thinking-and-tools failures disappeared
   when target KV changed to FP8. NVFP4 model weights and NVFP4 KV cache are
   independent choices.
3. **Empty selected-KV numerical boundary.** The current Mia SM121 packed
   varlen fallback can enter an empty selected-KV range with a zero softmax
   running sum. Q38 patch 007 closes that boundary to a finite zero output
   before NaN attention can reach logits. This is a narrow kernel candidate,
   not a claim that the remaining recurrence is purely numerical.
4. **Unresolved graph/state interaction.** On 2026-08-29 the loop recurred with
   FP8 KV, the SM121 Triton QSA fallback, speculative attention set to
   `prefill`, ReplaySSM speculation disabled, rejection sampling disabled, and
   Mamba state in float32. A cached continuation and new prefills were followed
   by a decode batch shrinking from C2 to C1. Acceptance fell from 1.59/20% to
   1.00/0% and stayed there for minutes. Aborting and flushing radix/GDN cache
   recovered the same loaded model without a restart.

The third event rules out an NVFP4-only explanation and weakens any explanation
based on damaged weights. The leading hypothesis is stale or mismatched dynamic
metadata/state where prefix reuse, request compaction, GDN/Mamba state slots,
NEXTN verification, QSA sequence tables, and CUDA Graph replay meet. This is a
hypothesis, not a root-cause claim.

The first source-level candidate is now narrowed to SGLang's graph-buffer
integration: `CudaGraphBufferRegistry.fill_from()` skipped a `None`
`mamba_track_*` field without clearing the active prefix, even though
speculative verify intentionally sets the mask/sequence fields to `None` and
the legacy input-buffer path clears them.  Q38 patch 005 mirrors that clear on
the immutable build input.  The paired A7 tracking-boundary and graph BANG
suites now pass after rebuild, validating this patch against the observed
reproducer.  It is not yet a blanket SGLang root-cause claim: the full graph
grow/shrink matrix, native-256K soak, and upstream regression fixture remain
required before proposing the generic fix upstream.

The v7 100-cycle run then isolated a second, narrower overlap boundary. At
cycle 9 the target verify path logged non-finite logits and the raw-token
canary stopped a repeated ID-0 stream. The pinned
`HybridLinearAttnBackend.update_mamba_state_after_mtp_verify()` accepted the
verify batch's `req_pool_indices` but discarded them and read mutable
`forward_metadata.mamba_cache_indices`, which can describe a newer compacted
batch by result-copy time. Q38 patch 012 re-derives the Mamba slots from the
captured request IDs and translates virtual IDs once, failing closed when the
identity vector is absent or undersized. The v8 A4 image passed the same
100-cycle BANG with radix reuse enabled; this strongly validates the candidate
against the observed recurrence but still requires the native soak and
upstream slot-level regression before it is considered a generic SGLang fix.

The latest public investigation of SGLang issue #36537 identifies a separate
radix-state materialization boundary: eager `extra_buffer` can materialize
Mamba/GDN state before the accepted speculative length is known. Under LRU
recycling, a state-bearing radix node can then be reused with a draft/target
lineage mismatch and reject every NEXTN token, surfacing as the same raw-ID-0
signature. The downstream production policy therefore uses
`extra_buffer_lazy`, which defers that materialization while keeping radix
reuse enabled. `extra_buffer` remains available only for a named comparison
arm (A4) so a result cannot silently mix the two policies. This is a profile
containment decision, not proof that all remaining graph/state failures share
that cause; see [SGLang #36537](https://github.com/sgl-project/sglang/issues/36537).

The v6 native-256K mixed soak still reached a sampler `next_token_logits` NaN
at the 50K cache-growth phase after the bounded KDA/graph checks passed. The
v7 candidate therefore adds patch 015, which removes SGLang's fused CUDA
`fused_commit_track_indices` fast path and keeps the explicit Torch index
derivation used by current SGLang main. This is a fail-closed isolation arm for
SM121 speculative state ownership, not a generic root-cause claim or a speed
optimization; its native soak and performance gates remain open.

The v7 eight-hour candidate run is now a preserved failure rather than a
partial pass. It reached 91 cycles (4,141.8368 seconds) before the
`120k-thinking` workload produced `next_token_logits` NaN on both ranks at
cycle 90. The raw-token boundary rejected four repeated ID-0 decode runs with
HTTP 400 before append/cache publication. This survives the earlier v6 50K
cache-growth failure but proves that patch 015 alone does not close the
speculative graph/state or numerical recurrence. The failure bundle is
`/tmp/q38-evidence-v10/a5-v7-soak-failed-20260831/`; a corrected image and a
fresh native soak are required before M6 can close.

### 3.2.1 Upstream checkpoint (2026-08-31)

The upstream search now has two public GB10 reports that overlap this plan's
remaining boundary: SGLang issue #37111 reports semantic corruption from the
QSA + NEXTN decode CUDA-graph path while the eager control passes, and issue
#37052 reports dual-rank invalid-probability/NaN termination under the full
decode graph while graph-off stress passes. These reports are not proof that
every incident has one cause, but they establish that the generic CUDA graph /
speculative-state defect is still an upstream SGLang concern.

SGLang PR #37213 is a draft XPU enablement of the already-defined Qwen3.8
architecture. It stacks on the still-open generic support PR #36497 and lists
functional Stage 1 as complete while Stage 2 performance work has not started.
It contains device-portability changes and incorporates the already-merged
SM121 QSA routing work; it is not a CUDA/GB10 graph-correctness release for
this engine. PR #36644 (FP8 QSA cache) and PR #37110 (EAGLE draft-extend row
bounds) remain separate open dependencies.

The implementation-v8 checkpoint therefore freezes the downstream image and
its evidence rather than adding another speculative kernel guess. Q38 owns
the pinned image, profile gates, raw-token canary/quarantine, cache/JIT
postconditions, provenance, and fixed 2,000 MHz comparison protocol. Generic
QSA/graph/Mamba/NEXTN numerical or state-ownership corrections should be
accepted from upstream, then consumed by a rebase and the same qualification
matrix. Until that checkpoint, only an eager/no-decode-graph profile is a
safe operational fallback; the graph profile is not promoted by a health or
throughput result alone.

The v8 exact qualification record is
`results/2026-08-31-implementation-v8-validation.md`. It closes the bounded
issue regression, two-mode warmup, post-ready JIT audit, QSA parity, stream /
tool contracts, and 100-cycle BANG evidence. It also records the measured
effective request capacity of 8 (not the configured ceiling of 28) and the
valid but DeepSeek-below C1/C2/C4/C6 throughput and tokens/J rows. M6's fresh
native-256K eight-hour soak and full lifecycle evidence, and M7's
DeepSeek-beating performance threshold, remain intentionally open.

### 3.3 DeepSeek design lessons to reuse

The local DeepSeek V4 Flash engine established several practices that transfer
even though its MLA/DSpark kernels do not:

- persistent recurrent/draft state is keyed by a stable request slot, never a
  transient compacted batch row;
- ragged mixed-prefill/decode shapes are represented explicitly;
- live-batch strides and length-dependent shortcuts cannot be baked into a
  larger CUDA Graph capture;
- runtime patches are ordered, idempotent, anchor-checked, atomic, and
  fail-closed;
- compiler caches persist on both ranks and warmup proves expected cache-entry
  postconditions;
- raw output, agent/tool behavior, long context, acceptance, throughput, and
  tokens/J are separate gates;
- both-rank logs and NCCL flight-recorder evidence are captured before restart.

No DeepSeek model-specific kernel is to be copied into the Qwen execution path.

## 4. Reproducible vendor baseline

The starting image is a vendor overlay, not a clean checkout of the recorded
SGLang commit. Provenance must therefore pin both the upstream source and the
overlay state.

| Component | Required pin |
| --- | --- |
| Public image tag | `lmsysorg/sglang:qwen38flashnext` |
| Underlying base image | `lmsysorg/sglang:nightly-dev-cu13-20260817-d91c3682` |
| Base digest | `sha256:fa8774dd128600a09fd6d46670b06fb69a55dac8a3881e50ccf0916a45eb39af` |
| SGLang commit | `d91c3682b0b429e4c70df63cd57f819588ce29b0` |
| Qwen overlay commits | `3ea3a37a1`, `12070370f` |
| Qwen overlay source | `Qiaolin-Yu/sglang-qwen-next#38` |
| Model snapshot | `7b719225242aacd3dbd3f9407468c2ee9a9d2594` |
| PyTorch / CUDA | `2.13.0+cu130` / CUDA 13.0 |
| NCCL | build helper and loaded runtime `2.30.7` |

Before importing engine code, create a machine-readable vendor manifest that
contains image/config digests, the complete source diff against SGLang
`d91c3682`, all untracked vendor files, Python/package versions, kernel hashes,
and both-node equality checks. A mutable tag alone is never sufficient.

When Qwen4Exp support lands in upstream SGLang, remove downstream patches only
after the upstream replacement passes the same regression matrix. Do not rebase
the working production path merely because a PR merged.

The current upstream review is also captured in
`vendor/upstream-status.json`. It keeps generic Qwen architecture support,
XPU portability work, merged state relocation, and open GB10 graph regressions
as separate records; none is consumable as a CUDA/GB10 correctness fix by
itself.

## 5. Engine architecture

### 5.1 Downstream source model

The repository will build a derivative runtime from the pinned image and apply
an ordered patch series. Each patch must declare:

- immutable input file digests or exact structural anchors;
- the upstream issue/PR or local incident it addresses;
- an idempotence marker;
- a post-write semantic self-check;
- affected profiles and rollback procedure;
- unit and live tests that must pass before the image is published.

Patch application is transactional. Any missing anchor, unexpected duplicate,
failed self-check, or partial write aborts the image build. Runtime mutation of
an already-serving container is forbidden outside an explicitly documented
forensics experiment.

### 5.2 Transactional request and recurrent state

Introduce a state coordinator keyed by stable request identity. A state slot
contains at minimum:

- stable request ID and monotonically increasing slot generation;
- prefix fingerprint and exact restored prefix length;
- target GDN/Mamba state and target KV lineage;
- draft GDN/Mamba state and draft KV lineage;
- current speculative step, proposed tokens, verified length, and commit epoch;
- lifecycle status: free, active, staged, committed, quarantined, or invalid.

The lifecycle is acquire/restore, stage draft, target verify, atomic commit of
the accepted prefix, then release or invalidate. Request compaction changes only
the row-to-slot map. It never changes ownership of persistent state.

Normal completion can retain a validated prefix lineage. Disconnect, abort,
retract, graph mismatch, repeated-zero detection, or failed verification invalidates
all staged draft state before the slot may be reused. Restores require matching
prefix fingerprint, length, slot generation, and state epoch.

### 5.3 CUDA Graph metadata contract

Every captured graph reads dynamic request metadata from fixed device buffers.
The metadata header carries capture bucket, live batch size, metadata version,
and state epoch. The live-batch stride must never substitute for the
capture-bucket stride.

The contract covers request-to-token rows, QSA `cu_seqlens`, positions,
sequence lengths, selected sparse indices, KV row IDs, Mamba slots, draft token
positions, and target commit lengths. Padding rows are filled with deterministic
sentinels in debug profiles. A version/epoch mismatch must fail or fall back to
eager execution; it must not replay stale data.

Branches depending on prefix length, alignment, empty work, or a short-context
shortcut must be decided outside capture or represented as graph-safe device
predicates. Graph capture is an optimization layer, never a source of semantic
state.

### 5.4 QSA kernels

Keep an SM121-specific QSA route with separate prefill, decode, and NEXTN verify
fixtures. The current packed one-query Triton varlen kernel is the first
candidate, not an unquestioned oracle.

The packed fallback must also define the empty selected-KV behavior: a zero
range or zero running softmax sum produces a finite zero output, never NaN or
Inf. This boundary is patch 007 in the downstream queue and is tested
separately from graph/state ownership.

The qualified v6 KDA-derived SM121 route applies the same finite-output
contract to its direct and split-merge normalizers. This is a containment
boundary, not an assertion that numerical masking repairs stale speculative
metadata; raw-token and state-lifecycle gates remain mandatory.

For each QSA kernel, provide a BF16/FP32 PyTorch reference and compare:

- sparse selected indices and gathered physical KV rows;
- GQA head mapping and `cu_seqlens` boundaries;
- eager execution, first graph capture, and repeated replay;
- C1/C2/C4/effective-max grow and shrink transitions;
- page, tracking-interval, and pointer-alignment boundaries;
- FP8 KV first and NVFP4 KV only in its isolated profile.

Integer metadata and ownership must be bit-exact. Floating-point tolerances are
declared per tensor; coherent-looking decoded output is not a numerical test.

### 5.5 KV and weight-format separation

ModelOpt NVFP4 weights do not imply NVFP4 KV. The first production profile uses
NVFP4 weights and FP8 E4M3 target/draft KV. BF16 KV is an oracle arm when memory
allows. NVFP4 KV remains quarantined until it passes the complete FP8 suite plus
format-specific dequant tests and a long soak.

The engine reports weight format, target KV format, draft KV format, pool token
capacity, and effective GDN state slots independently.

### 5.6 Raw-token canary and quarantine

Observe token IDs before detokenization and before reasoning/tool parsing. For
this exact tokenizer, a consecutive run of token ID 0 during normal
generation is the repeated-bang corruption canary. An isolated ID 0 is valid
punctuation and is recorded for provenance but does not quarantine the request.
On detection:

1. preserve the first divergent token, logits/logprobs when enabled, request
   metadata, cache lineage, graph bucket, and both-rank logs;
2. abort only the affected request when safe;
3. quarantine its recurrent/prefix lineage and state slot;
4. increment a dedicated metric and prevent the prefix from serving a hit;
5. escalate to pause-and-drain if multiple requests share the signature.

Acceptance `1.00/0%` for repeated intervals is a high-signal secondary trigger,
not proof by itself. It must be correlated with raw response tokens.

### 5.7 Compilation, warmup, and distributed diagnostics

Persist Triton, TileLang, FlashInfer, CUTLASS, and Python extension caches on
both nodes. Inventory compile-key dimensions and build a boot shape ladder for
prompt/tail length, batch bucket, graph bucket, NEXTN accepted length, sampling,
thinking, tools, and mixed prefill/decode.

Readiness requires observed compiler-cache postconditions on both ranks. Any
new JIT after readiness produces a warning and an artifact bundle. Enable NCCL
flight-recorder capture with paired-rank archival before any restart following a
stall or desynchronization.

## 6. Interfaces

### 6.1 User-facing API

Preserve OpenAI-compatible `/v1/chat/completions` behavior, including streaming,
`reasoning_content`, `finish_reason`, `usage`, structured `tool_calls`,
`enable_thinking`, and `preserve_thinking`. The engine must pass the model's
rendered template through a known parser profile, while correctness tests also
inspect the raw pre-parser token stream.

No incompatible wire extension is required for the first release. Optional
debug data is exposed through authenticated diagnostics or saved artifacts, not
mixed into ordinary client responses.

### 6.2 Operator CLI and configuration

The future package exposes one entry point:

```text
q38-engine serve --profile <name>
q38-engine stop
q38-engine status
q38-engine audit
q38-engine repro bang-001
```

Non-secret settings live in versioned profile files. Secrets remain in the
environment. Profile resolution is printed in normalized, redacted form before
launch. The initial profiles are `a0-oracle`, `a1-nextn-eager`,
`a2-target-graph`, `a3-nextn-graph`, `a4-nextn-radix-eager`,
`a5-production-fp8`, `a6-nvfp4-kv-experimental`, and the graph-safe
`a7-production-graph-safe` diagnostic. The non-release `a8-nextn-draft-eager`
arm keeps the target graph while forcing the independent NEXTN draft graph
eager for graph-path isolation. A7 keeps the production FP8/NEXTN/radix
settings, serializes speculative prefill admission, forces the independent
draft graph eager, limits target CUDA-Graph decode buckets, and uses eager
fallback above the validated boundary. It is not an operational release
fallback while the GB10 graph/state defects tracked in SGLang #37111/#37052
remain open; A0/A1 are the no-graph qualification arms.

SGLang's pause, continue, abort, flush, health, load, and metrics controls remain
available behind the operator interface. A paused server is reported separately
from a ready-and-serving server.

### 6.3 Required metrics

At minimum export:

- raw token-zero detections and quarantined lineages;
- speculative drafted/accepted tokens and per-position acceptance;
- request/state slot generation mismatches;
- graph metadata version/epoch mismatches and eager fallbacks;
- cache hit tokens split by KV and GDN state;
- configured request ceiling and effective state-slot capacity;
- TTFT, inter-token latency, prompt/output throughput, queue time, and errors;
- per-node clock, utilization, memory, and GPU-rail power samples.

The configured request ceiling and effective state-slot capacity are separate
facts. `evals/capacity.py` parses the allocator's paired-rank startup lines;
the performance gate requires an observed, rank-equal effective pool that can
support C6 rather than accepting `max_running_requests` as a proxy.

## 7. Planned repository layout

The control-plane and harness slice now follows this layout. Optimized
SGLang/Triton source remains in the pinned vendor image until its independent
reference fixtures and provenance entries are complete.

```text
engine/q38_gb10/       CLI, profiles, lifecycle and observability integration
kernels/sm121/         QSA/GDN/NEXTN kernels and reference implementations
patches/               Ordered fail-closed SGLang patch series and manifest
runtime/               Reproducible container build and two-node launcher
tests/reference/       Numerical and state-machine oracle tests
tests/kernel/          Eager/capture/replay kernel fixtures
tests/live/            Two-node API, lifecycle and failure-injection tests
evals/                 Agent, tool, long-context and performance suites
scripts/               Warmup, audit, capture and artifact utilities
vendor/                Immutable provenance manifests, hashes and notices
docs/incidents/        Sanitized incident records and reproduction contracts
results/               Reviewed summaries; raw/private artifacts stay ignored
```

## 8. Execution profiles and isolation matrix

Run in order; do not tune a later profile until the earlier comparison is
recorded.

| ID | Decode graph | NEXTN | Radix/GDN reuse | Target KV | Purpose |
| --- | --- | --- | --- | --- | --- |
| A0 | off | off | off | FP8 | Slow correctness oracle |
| A1 | off | on | off | FP8 | NEXTN math/state without graph/cache |
| A2 | on | off | off | FP8 | Target-only graph correctness |
| A3 | on | on | off | FP8 | Graph and NEXTN interaction |
| A4 | off | on | on | FP8 | Prefix/GDN lifetime without graph |
| A5 | on | on | on | FP8 | Intended production path |
| A6 | on | on | on | NVFP4 | KV-format experiment after A5 closes |
| A7 | target capped C1--C5; draft eager | on | on | FP8 | Non-release graph-limited diagnostic; eager above C5 |
| A8 | target graph | on (draft eager) | off | FP8 | Non-release draft/target graph isolation |

All arms keep weights, prompts, tokenized lengths, seed, sampling, topology,
clock, NCCL, and scheduling fixed unless that factor is the named variable.

## 9. Test specification

### 9.1 Primary corruption regression

`BANG-001` reproduces the observed prefix-reuse and batch-shrink pattern:

1. start from a drained server and flushed cache;
2. build a deterministic approximately 132K-token reasoning/tool conversation;
3. extend it with at least a 99% prefix hit;
4. stagger fresh approximately 33K requests so decode transitions C1 to C2 to
   C1 when one member completes;
5. repeat 100 cycles or stop at the first repeated-zero raw-token divergence.

Variants cover normal completion, disconnect, abort, retract, immediate retry,
cache eviction, C4-to-C1, effective-max-to-C1, and tracking/page boundaries.

The public SGLang thinking-plus-tools boundary is also available as the
standalone `evals/issue_36537_regression.py` fixture. It sends the reported
`reasoning_effort=low` request shape, checks raw IDs before parser processing,
and runs a non-thinking control by default. The server profile must expose the
`qwen3_coder` parser; the fixture records that contract but never treats
detokenized `!!!!` text as a substitute for raw-token evidence.

### 9.2 Required workload matrix

- thinking with no tools and thinking with deterministic tools;
- non-thinking controls using the model-card sampling profile;
- 1K, 32K, 120K, 190K, and native-256K prompts;
- growing 40K to 45K to 50K cached conversations;
- cold unique prefixes and verified warm-prefix continuations;
- NEXTN off/on with identical deterministic inputs;
- target-only and speculative graph bucket grow/shrink transitions;
- tool-call JSON with exact expected name and arguments;
- API disconnect, server abort, drain, flush, and resume behavior.

Synthetic prompts contain no private Hermes history. Save rendered prompt
SHA-256, tokenizer version, and exact token count for reproducibility.

### 9.3 Correctness gates

The native-256K release requires:

- zero-token anomaly output (a single ID `0` is valid `!` punctuation in the
  pinned tokenizer) and zero repeated-`!` loops;
- exact integer metadata/state ownership and no rank disagreement;
- expected structured tool calls with thinking enabled;
- no NaN/Inf or silent HTTP-200 corruption;
- all lifecycle and recovery variants passing;
- at least 100 `BANG-001` cycles and an eight-hour mixed-traffic soak;
- no unexpected post-ready JIT outside a documented unbounded family;
- cache flush used only as a tested operator recovery, not routine correctness.

### 9.4 Performance and energy gates

Correctness gates must pass before performance results count. At the fixed
2000 MHz clock cap, publish raw trials and medians for C1/C2/C4/C6 or effective
maximum, with TTFT, inter-token latency, aggregate/per-stream output tok/s,
prompt tok/s, cache-hit ratio, and summed GPU-rail tokens/J.

The representative Hermes workload must sustain at least 40 tok/s median C1.
The final performance release must beat the local DeepSeek reference under its
identical 256-input/128-output, thinking-off protocol:

| Concurrency | DeepSeek reference to exceed |
| --- | --- |
| C1 | 72.9 median stream tok/s; 1.481 output tokens/GPU-rail-J |
| C4 | 142.4 aggregate tok/s; 2.814 output tokens/GPU-rail-J |
| C6 | 177.3 aggregate tok/s; 3.421 output tokens/GPU-rail-J |

If the effective state pool cannot support C6, fixing capacity is part of the
performance milestone; silently comparing a lower concurrency is not a pass.

## 10. Milestones

### M0: Provenance and clean oracle

- capture the vendor diff and both-node manifest;
- implement the fail-closed patch transaction framework;
- create A0 with native 262,144 context and FP8 KV;
- expose raw token IDs/logprobs and reproducible artifact manifests.

The M0 verifier (`evals/restart_stability.py`) compares a complete raw-token
digest, rendered-request fingerprint, and source/kernel plus image/runtime
hashes before and after a clean restart on both ranks. It is side-effect free;
the operator performs the deliberate restart and captures the four snapshots.

Exit: the same deterministic request is stable across restart and both ranks
match all source/kernel hashes.

### M1: Automated incident harness

- implement `BANG-001` and lifecycle variants;
- capture first divergence before parser processing;
- implement selective abort, lineage quarantine, and paired-rank evidence.

Exit: the current production image either reproduces the defect or completes a
documented bounded non-reproduction run; the harness itself has deterministic
unit tests.

### M2: CUDA Graph isolation

- execute A0 through A3;
- instrument live/capture strides, graph metadata versions, QSA tables, draft
  positions, and state slot IDs;
- compare eager and repeated replay tensors.

`evals/graph_equivalence.py` is the offline gate for this comparison. It
requires A0/A2 and A1/A3 reports with complete raw-token digests, finite
tensor checks, bit-exact integer metadata, and C1/C2/C4/effective-max
grow/shrink cases. A graph replay log or HTTP success alone is not evidence of
token equivalence.

Exit: graph-on is token-equivalent to graph-off within declared numerical
tolerances across batch grow/shrink cases, or the first divergent component is
localized and fixed.

### M3: Transactional GDN/NEXTN state

- implement stable request slots and generation counters;
- separate draft staging from target commit;
- invalidate aborted/retracted lineages before reuse;
- execute A4 and A5 with prefix growth and compaction.

Exit: all state lifecycle tests and the 100-cycle incident gate pass.

### M4: Numerical kernel closure

- add QSA prefill/decode/verify reference fixtures;
- cover FP8 gather, page boundaries, alignments, ragged inputs, and graph replay;
- quantify GDN/Mamba and target-logit tolerances.

Exit: every optimized kernel has a passing reference fixture and no silent
fallback.

### M5: Deterministic warmup and operations

- persist compiler caches;
- implement the two-rank shape ladder and postconditions;
- add metrics, NCCL flight recorder, audit, and recovery runbooks.

Exit: no target-family JIT occurs during the soak and all failures produce a
complete artifact bundle.

### M6: Native-256K correctness release

- run all thinking/tool/context/lifecycle suites;
- complete the eight-hour soak;
- publish the reviewed result summary.

Exit: every correctness gate passes with FP8 KV. This release may precede the
final DeepSeek-beating performance milestone but must retain >=40 tok/s on the
representative Hermes C1 workload.

The first v8 native-256K mixed-traffic attempt remains a recorded failure, not
partial credit: four concurrent thinking/tool requests reached a sampler
`next_token_logits` NaN at cycle 32 and were rejected by the raw-token canary.
The later async diagnostic also failed at cycle 58.  A fresh v9 A7 process
with serialized prefill admission (`prefill_max_requests=1`), eager draft
decode, target C1--C5 graphs, and the QSA finite-normalizer containment patch
passed the exact-tokenizer 100-cycle BANG gate, including the former
cycle-58 boundary.  This is a bounded containment result; M6 still requires
the native-256K eight-hour soak, full lifecycle/recovery evidence, and the
post-ready JIT audit.

### M7: Performance and tokens/J release

- profile only the passing A5 path;
- optimize measured QSA indexer, verify, GDN movement, MoE, collectives, and
  scheduling bottlenecks;
- run identical DeepSeek comparison trials at 2000 MHz.

Exit: all C1/C4/C6 throughput and energy reference values are exceeded without
losing M6 correctness or context capacity.

### M8: Optional extensions

- enable and validate 1M static YaRN;
- execute A6 and decide whether NVFP4 KV can leave quarantine;
- add multimodal tests;
- replace downstream patches with upstream implementations one at a time.

Each extension has its own result report and cannot revise the M6/M7 evidence
retroactively.

## 11. Artifact and review policy

Every live run writes a manifest containing source/image/model hashes, redacted
resolved configuration, request hashes and token counts, cache state, graph
profile, response token evidence, both-rank logs, GPU samples, timing, and energy
calculation. Raw private prompts and credentials are never committed.

Reviewed result summaries may be committed under `results/`; raw traces,
profiler files, model weights, caches, and private logs remain ignored.

All imported Mia AI Lab or DeepSeek MIT-licensed code retains its original
copyright and MIT notice. All SGLang-derived source retains Apache-2.0 notices.
Before the first code import, add a third-party notice and source-provenance
inventory. Apache-2.0 applies only to original work in this repository and does
not erase upstream notices.

## 12. Definition of done

The engine project is successful when the pinned downstream build is
reproducible on both Sparks, raw-token and state ownership tests show no silent
corruption through native 256K, Hermes thinking/tool traffic survives the soak,
the effective concurrency is explicit, and the same hardware at 2000 MHz beats
the recorded DeepSeek throughput and tokens/J results without relying on an
unsafe KV format or disabling the production workload.
