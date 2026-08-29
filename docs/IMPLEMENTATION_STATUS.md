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
* `evals/lifecycle_matrix.py`, `stream_smoke.py`, and `tool_call_smoke.py`
  cover the API/lifecycle/tool contracts without mutating a server by default;
* `throughput_energy.py` records C1/C2/C4/C6 raw rows, provider metric deltas,
  medians, TTFT/ITL, paired head+worker GPU-rail samples, and tokens/J; paired
  read-only clock/MTU preflight is required unless a diagnostic override is
  recorded;
* compiler-cache warmup inventories Triton, FlashInfer, TileLang, CUTLASS, and
  Python-extension roots on both ranks, while runtime status distinguishes an
  API-reachable but unhealthy server from a ready server;
* warmup and soak prompts carry an explicit token-budget contract, with the
  soak covering native-256K, mixed context sizes, and the 40K→45K→50K cache
  growth sequence;
* all response/evidence harnesses count and reject non-finite numeric values;
* `scripts/clock_guard.py`, `mtu_guard.py`, `nccl_report.py`, and
  `collect_artifacts.py` provide read-only paired-node evidence with
  redaction, strict source/runtime parity, and preserved failure artifacts;
* `q38-engine serve --profile ... --direct` builds all A0–A6 two-node argv
  variants, preflights model/image/NCCL/paired image identity/clock/MTU state,
  keeps API keys out of generated SSH/Docker argv, and the compatibility
  wrapper refuses legacy mappings that cannot express their isolation.

The optimized vendor-kernel/reference parity, 100-cycle live evidence,
eight-hour soak, and performance/energy release gates remain open milestones.
No result is marked as a correctness or DeepSeek-beating pass by this
control-plane implementation alone.

## 2026-08-29 live isolation update

The finite-metrics image was launched on both Sparks after the two
repository-owned containers were explicitly stopped.  A0 through A4 each
returned valid raw token IDs for the bounded 120K thinking/no-tool probe.  The
earlier A5 production run still produced an all-zero raw completion and
stopped the native-256K soak at its first detected corruption.  The reviewed
summary is recorded in `results/2026-08-29-isolation.md`.

The bounded matrix points at the combined decode-graph plus radix/GDN state
path, but A5 also uses a larger `max_running_requests=28` state pool while
A0–A4 use `8`; a capacity-matched combined arm is still needed before naming
one component as the cause.  A4 is not an M6 pass merely because its bounded
BANG run is clean: the full 100-cycle/native-256K evidence is still required.
The service is intentionally left on A4 (NEXTN + radix/GDN, decode graph
disabled) while A5 remains quarantined pending the isolation fix and a fresh
exact-tokenizer native-256K soak.
