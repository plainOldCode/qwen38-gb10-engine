# Runtime

`build.sh` verifies the pinned vendor image, builds `qwen38-gb10-engine:local`,
and runs the patch queue against `/sgl-workspace/sglang` during the image
build. `launcher.py` wraps the tested two-node recipe for A5/A6; the
`direct_launcher.py` path is the complete argv builder for A0–A8 and is
selected with `q38-engine serve --direct`.

The derived image is local to the head after a build. Run
`WORKER_SSH=gx10-02@192.168.100.11 ./runtime/sync_image.sh` before a two-node launch unless the
same tag is already present on the worker.

For the two Sparks used by this project, copy the repository's
`.env.example` to `.env`, review the paths, and source it before invoking the
direct launcher. The example contains only topology and filesystem settings;
credentials remain process environment variables.

The direct path verifies the derived image against `vendor/manifest.json`,
checks that the worker has the same image ID and NCCL SHA-256, and assumes the
model snapshot and compiler caches already exist
on both nodes. Hugging Face snapshots are symlink trees, so the launcher mounts
the sibling `blobs/` directory at `/blobs` as well as the stable `/model`
snapshot path; a missing blob store fails closed. Download/rsync is kept
separate so a benchmark cannot silently change its weights or cache provenance.
It mounts the pinned host
`libnccl.so.2.30.7` both as `LD_PRELOAD` and over PyTorch's NCCL library path,
then runs read-only CX7 MTU-9000 and clock-cap preflights. Use `--skip-clock-preflight` or `--skip-mtu-preflight` only
for a documented diagnostic experiment. It also pins a paired-rank PyTorch
NCCL flight recorder (`TORCH_FR_BUFFER_SIZE=2000`, timeout dump and monitoring
enabled) and persists the dump stem in the mounted Triton cache. Archive both
`comm_lib_trace_rank_*` files before another dump or restart.

For graph/state forensics, set `SGLANG_LOG_DECODE_GRAPH_KEY=1` before a direct
launch. The launcher propagates the switch to both ranks; SGLang then records
the target/draft worker, graph capture key, forward mode, and raw batch size at
each replay. Keep it disabled for ordinary serving and feed the preserved logs
to `scripts/graph_audit.py` together with the first NaN/canary timestamp.

The KDA-derived SM121 packed QSA route is also explicit in both rank command
lines. Set `Q38_DISABLE_KDA_QSA=1` only for a paired forensic fallback against
the pinned original QSA route; the value is propagated to head and worker and
is not a release-profile override. A fallback result is diagnostic evidence,
not proof that the KDA route is the source of a token-ID-0 or non-finite event.

If the two nodes were built independently, Docker image IDs can differ even
when the Q38 source payload is identical. The strict default still rejects
that case. A controlled diagnostic may pass
`--allow-image-id-mismatch` (or `Q38_ALLOW_IMAGE_ID_MISMATCH=1`); the launcher
then runs the immutable `/opt/q38-engine` inventory probe on both images and
continues only when the payload digest, NCCL SHA-256, clock, and MTU checks all
match. This mode is recorded in `.runtime/direct.json` and is not a substitute
for publishing one reproducible image digest.

After both containers are started, the direct launcher waits for the paired
ranks and successful `/health` plus `/v1/models` responses before writing
ownership state. If the legacy `qwen38-flash-next-head` or
`qwen38-flash-next-worker` container is still running, launch fails closed and
asks the operator to stop it explicitly; no unrelated serving container is
removed implicitly.

`container-entrypoint.sh` imports `Q38_API_KEY` by environment name and adds
the native `--api-key` flag inside the container, so credentials do not appear
in generated dry-run plans or remote SSH command lines. `runtime/q38_plugin.py`
is the explicit downstream callback surface. The vendor overlay calls the
adapter at the pre-detokenization prefill/decode token boundaries, where the
fail-closed raw-token canary can prevent corrupt IDs from entering request
output or the radix cache. A canary sets `skip_radix_cache_insert` on the
affected request, and the Q38 Mamba radix patch honors that marker for both
finished and chunked-unfinished cache paths. It also latches
`Q38_RADIX_FORCE_MISS=1` in the scheduler process so future prefix matches
fail closed until restart (the generic `SGLANG_RADIX_FORCE_MISS` name is kept
as a compatibility diagnostic). `SGLANG_SANITIZE_NAN_LOGITS=1` is passed as a
second provider-side non-finite backstop when supported by the pinned tree;
the packed QSA and KDA finite-normalizer guards remain patch 007 plus the
hash-checked v6 overlay. Operator abort and
pause/retract paths also
drain the owned slot before SGLang reuses the request. The NEXTN draft boundary
and post-append target-commit boundary are now wired by patches 010 and 011;
they stage/commit only bounded token metadata and extend the owned prefix
lineage without copying the full context. Graph-metadata, compacted-row,
cache/timing, and GPU telemetry callbacks remain explicit adapter APIs; no
import-time monkey-patching is used. Run `evals/qsa_parity.py --execute`
inside an isolated runtime image (with the server stopped) before promoting an
optimized QSA path.

After readiness, run `scripts/jit_audit.py --execute` against both cache roots.
The audit allows only the documented Triton `causal_conv1d_fwd/update_kernel`
family to grow for an unseen shape; every other new or modified compiler entry
is an unexpected post-ready JIT and fails closed. If a new family is needed,
add its exact file pattern and a reviewed result before widening the allow-list.

The graph policy is versioned with each profile. `a8-nextn-draft-eager` keeps
target verification graphs but exports
`Q38_DISABLE_DRAFT_DECODE_CUDA_GRAPH=1` to contain the currently observed
NEXTN/draft-graph recurrence. It is a diagnostic arm (`release_candidate` is
false), not a claim that the generic SGLang graph implementation is fixed.
`a4-nextn-radix-eager` is an eager radix-materialization comparison arm only;
it is not a production fallback while the #36537 lineage boundary is open.
For a no-graph service experiment use `a0-oracle` or an exact-qualified
`a1-nextn-eager` run, and keep the raw-token canary enabled.

Radix reuse and recurrent-state materialization are separate profile
dimensions. Production profiles pass
`--mamba-radix-cache-strategy extra_buffer_lazy`; this defers Mamba/GDN state
materialization until the accepted speculative prefix is known and avoids the
LRU state-lineage mismatch described in [SGLang issue #36537](https://github.com/sgl-project/sglang/issues/36537).
The `a4-nextn-radix-eager` profile explicitly passes
`--mamba-radix-cache-strategy extra_buffer` as an eager A/B comparison arm.
Do not copy the eager setting into a production profile without recording the
resulting correctness and cache-occupancy evidence.

The production containment profiles (A5/A6/A7/A8) also set
`prefill_max_requests=1`, which the direct launcher emits as
`--prefill-max-requests 1`. This is an admission bound for long speculative
prefills, not a global concurrency limit: decode requests may still use the
configured `max_running_requests` slots. A4 intentionally leaves the option
unset so its historical single-stream/radix throughput remains comparable;
the mixed-prefill overlap experiment and its evidence are documented in
`docs/IMPLEMENTATION_STATUS.md`.

The Q38 adapter exports `configured_request_ceiling` and
`effective_state_slot_capacity` as separate gauges. The latter is marked
unobserved until SGLang's allocator decision is supplied through
`Q38_EFFECTIVE_STATE_SLOT_CAPACITY` or a `capacity_event` callback. Parse both
rank startup logs with `evals/capacity.py`; never infer effective concurrency
from the configured flag alone.

The compatibility wrapper refuses to launch a profile with this guard because
the legacy Mia `start.sh` has no corresponding argument; use `--direct` for
A5/A6/A7/A8 so the bound is actually applied.
