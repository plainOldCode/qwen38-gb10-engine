# Operations

All A/B comparisons keep both Sparks at the intentional 2000 MHz cap. The
production-first KV setting is FP8 E4M3; A6 is quarantined NVFP4 KV.

```bash
# local, side-effect-free checks
./tests/run.sh
./runtime/build.sh
PYTHONPATH=. python3 -m engine.q38_gb10.cli audit --image qwen38-gb10-engine:local

# load the non-secret two-Spark topology (review .env.example first)
set -a; source .env; set +a

# inspect a profile before launching
PYTHONPATH=. python3 -m engine.q38_gb10.cli serve --profile a5-production-fp8 --dry-run \
  --artifact-dir artifacts/plan

# run the correctness-first fallback with the standalone TP=2 Docker/SSH launcher
PYTHONPATH=. python3 -m engine.q38_gb10.cli serve --profile a4-nextn-radix-eager --direct --dry-run \
  --model-path /path/to/model-snapshot --worker-model-path /path/to/model-snapshot

# run an explicitly non-release graph-isolation diagnostic (target graph on,
# NEXTN draft graph eager, radix reuse off)
PYTHONPATH=. python3 -m engine.q38_gb10.cli serve --profile a8-nextn-draft-eager --direct --dry-run \
  --model-path /path/to/model-snapshot --worker-model-path /path/to/model-snapshot

# inspect another isolation arm with the standalone TP=2 Docker/SSH launcher
PYTHONPATH=. python3 -m engine.q38_gb10.cli serve --profile a0-oracle --direct --dry-run \
  --model-path /path/to/model-snapshot --worker-model-path /path/to/model-snapshot

# direct launch waits for both ranks and API readiness (default 900 s). The
# production profiles use lazy Mamba/GDN radix-state materialization; keep A4
# available as the explicit eager comparison/fallback until all release gates
# close.
Q38_API_KEY=... PYTHONPATH=. python3 -m engine.q38_gb10.cli serve \
  --profile a5-production-fp8 --direct --ready-timeout 900

# launch/observe/stop the repository-owned wrapper (A5 only after M6/M7 pass)
Q38_API_KEY=... PYTHONPATH=. python3 -m engine.q38_gb10.cli serve --profile a4-nextn-radix-eager
PYTHONPATH=. python3 -m engine.q38_gb10.cli status --base-url http://127.0.0.1:8888/v1
PYTHONPATH=. python3 -m engine.q38_gb10.cli stop

# fixed-protocol throughput/energy dry-run, then explicit --execute when ready
PYTHONPATH=. python3 evals/throughput_energy.py --concurrency 1,2,4,6 --worker-ssh gx10-02@192.168.100.11

# prove the allocator's effective state capacity before C6. The configured
# max-running-requests value and the Mamba/GDN pool are intentionally separate.
python3 evals/capacity.py --head-log artifacts/raw/head.log \
  --worker-log artifacts/raw/worker.log --required-concurrency 6 \
  --output-dir artifacts/raw/capacity
PYTHONPATH=. python3 evals/throughput_energy.py --execute \
  --concurrency 1,2,4,6 --worker-ssh gx10-02@192.168.100.11 \
  --capacity-report artifacts/raw/capacity/capacity.json \
  --output-dir artifacts/raw/throughput

# read-only two-node hardware/runtime evidence before an A/B run
python3 scripts/clock_guard.py --worker-ssh gx10-02@192.168.100.11
python3 scripts/mtu_guard.py --worker-ssh gx10-02@192.168.100.11 --head-interface enp1s0f0np0 --worker-interface enp1s0f0np0
python3 scripts/nccl_report.py --worker-ssh gx10-02@192.168.100.11

# collect redacted logs, source/image provenance and telemetry
# --strict also fails if a requested worker source/runtime parity check is not proven
python3 scripts/collect_artifacts.py --profile a5-production-fp8 \
  --source-root /home/gx10-01/Qwen3.8-Flash-Next-Dual-DGX-Sparks \
  --worker-ssh gx10-02@192.168.100.11 --capture-provenance --strict --output-dir artifacts/raw

# eight-hour mixed-traffic correctness soak (explicitly opt in)
python3 evals/soak.py --execute --worker-ssh gx10-02@192.168.100.11 \
  --output-dir artifacts/raw/soak

# two-rank compiler-cache warmup/postcondition
python3 scripts/warmup.py --execute --worker-ssh gx10-02@192.168.100.11 \
  --worker-cache-base /home/gx10-02/qwen38-gb10-engine/.cache/q38-engine \
  --required-cache-roots triton

# post-ready JIT audit: replay the warmed shape ladder and fail if either
# rank creates or changes an unapproved compiler-cache entry
python3 scripts/jit_audit.py --execute --worker-ssh gx10-02@192.168.100.11 \
  --worker-cache-base /home/gx10-02/qwen38-gb10-engine/.cache/q38-engine \
  --required-cache-roots triton

# M0: compare a deterministic request captured before/after a clean restart
# on both ranks. This verifier is side-effect free and requires complete raw
# token/provenance hashes; it never restarts a serving process itself.
python3 evals/restart_stability.py \
  --head-before artifacts/restart/before-head.json \
  --head-after artifacts/restart/after-head.json \
  --worker-before artifacts/restart/before-worker.json \
  --worker-after artifacts/restart/after-worker.json \
  --output-dir artifacts/restart/verified

# M2: compare A0/A2 and A1/A3 saved eager/graph runs. The input reports must
# expose complete raw-token digests, tensor checks, and integer metadata.
python3 evals/graph_equivalence.py \
  --pair artifacts/graph/a0-eager.json:artifacts/graph/a2-target.json \
  --pair artifacts/graph/a1-eager.json:artifacts/graph/a3-nextn.json \
  --output-dir artifacts/graph/verified

# The audit's default documented unbounded family is Triton causal-conv
# fwd/update artifacts.  A different new kernel remains an unexpected JIT;
# only add --allow-entry-prefix for a reviewed, exact cache path.

# optimized SM121 QSA parity (run in the runtime image with the server stopped)
docker exec -e PYTHONPATH=/opt/q38-engine q38-engine-head \
  python3 /opt/q38-engine/evals/qsa_parity.py --execute \
  --output-dir /tmp/q38-evidence/qsa-parity

# release gate (all listed reports are required for M6/M7)
python3 evals/release_gate.py --bang artifacts/raw/bang-001-summary.json \
  --lifecycle artifacts/raw/bang-001-lifecycle.json \
  --stream artifacts/raw/stream-smoke.json --tool artifacts/raw/tool-call-smoke.json \
  --issue artifacts/raw/issue-36537-regression.json \
  --restart artifacts/restart/verified/restart-stability.json \
  --graph-equivalence artifacts/graph/verified/graph-equivalence.json \
  --capacity artifacts/raw/capacity/capacity.json \
  --qsa artifacts/raw/qsa-parity.json --jit artifacts/raw/post-ready-jit-audit.json \
  --warmup artifacts/raw/warmup.json --soak artifacts/raw/native-256k-soak.json \
  --provenance artifacts/raw/<run>/manifest.json \
  --throughput artifacts/raw/throughput-energy.json
```

The wrapper passes the API key only to the child process; it is redacted from
state and evidence. The standalone `--direct` path expresses A0–A8, verifies
the pinned image labels, and runs a read-only CX7 MTU-9000 and 2000 MHz clock
preflight; `--skip-clock-preflight`
and `--skip-mtu-preflight` are reserved for a
documented diagnostic experiment. It also pins the paired-rank PyTorch NCCL
flight recorder (`TORCH_FR_BUFFER_SIZE=2000`, timeout dump/monitoring, and
`/root/.triton/comm_lib_trace_rank_`); archive both rank files before a second
dump or restart. The compatibility adapter intentionally refuses A0–A4 because
the old recipe always appends NEXTN and does not expose a true radix-disable
switch.

The direct launcher mounts each durable compiler-cache root at both its legacy
path and SGLang's canonical `~/.cache/sglang/` path. In particular,
FlashInfer autotune data is written below `~/.cache/sglang/flashinfer` by the
runtime even when `FLASHINFER_CACHE_DIR` is exported. The warmup inventory
tracks Triton, FlashInfer, TileLang, CUTLASS, Torch extensions, and Inductor
separately; a release run should pass the roots that its image is expected to
compile.

For a paired provenance artifact, `scripts/collect_artifacts.py` compares the
engine payload inside `/opt/q38-engine` in a throw-away container on each node
when no worker checkout is available. This content-level check is separate
from image-ID and NCCL-library equality and fails closed under `--strict` if
either probe is unavailable or differs.

On a repeated raw token-ID-0 run (the historical `!!!!!!!!` signature), stop
the workload, preserve the artifact and both rank logs, quarantine the prefix
lineage, then pause/drain and flush only as a documented recovery experiment.
An isolated ID `0` is valid `!` punctuation for the pinned tokenizer: record it
for provenance, but do not quarantine the request. Do not resume a quarantined
lineage as a valid cache hit. A run with no provider-exposed raw IDs is
`unobservable`, never a zero-detection correctness pass.

The Q38 lifecycle patch skips SGLang's `continue_generation` allocator flush by
default (`Q38_ALLOW_CONTINUE_EMPTY_CACHE=0`) because the flush can race pending
overlap/rebootstrap CUDA work. Set it to `1` only for an explicitly isolated
forensics run and retain both-rank logs; it is not a production recovery step.

The production radix-state policy is `extra_buffer_lazy`. It keeps prefix
reuse enabled but defers Mamba/GDN state materialization until NEXTN acceptance
is known, avoiding the eager LRU state-lineage boundary tracked in [SGLang
issue #36537](https://github.com/sgl-project/sglang/issues/36537). A4 sets
`extra_buffer` explicitly for A/B comparison only. If an experiment changes
this strategy, record the resolved profile, KV/cache occupancy, speculative
acceptance, and raw-token canary result in the run manifest; a faster trial
with unobservable raw IDs is not a correctness result.
