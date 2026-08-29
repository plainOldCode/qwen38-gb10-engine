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

# run an isolation arm with the standalone TP=2 Docker/SSH launcher
PYTHONPATH=. python3 -m engine.q38_gb10.cli serve --profile a0-oracle --direct --dry-run \
  --model-path /path/to/model-snapshot --worker-model-path /path/to/model-snapshot

# launch/observe/stop the repository-owned wrapper
Q38_API_KEY=... PYTHONPATH=. python3 -m engine.q38_gb10.cli serve --profile a5-production-fp8
PYTHONPATH=. python3 -m engine.q38_gb10.cli status --base-url http://127.0.0.1:8888/v1
PYTHONPATH=. python3 -m engine.q38_gb10.cli stop

# fixed-protocol throughput/energy dry-run, then explicit --execute when ready
PYTHONPATH=. python3 evals/throughput_energy.py --concurrency 1,4,6

# read-only two-node hardware/runtime evidence before an A/B run
python3 scripts/clock_guard.py --worker-ssh spark2
python3 scripts/mtu_guard.py --worker-ssh spark2 --head-interface enp1s0f0np0 --worker-interface enp1s0f0np0
python3 scripts/nccl_report.py --worker-ssh spark2

# collect redacted logs, source/image provenance and telemetry
python3 scripts/collect_artifacts.py --profile a5-production-fp8 \
  --source-root /home/gx10-01/Qwen3.8-Flash-Next-Dual-DGX-Sparks \
  --worker-ssh spark2 --capture-provenance --strict --output-dir artifacts/raw

# eight-hour mixed-traffic correctness soak (explicitly opt in)
python3 evals/soak.py --execute --output-dir artifacts/raw/soak
```

The wrapper passes the API key only to the child process; it is redacted from
state and evidence. The standalone `--direct` path expresses A0–A6 and runs a
read-only CX7 MTU-9000 and 2000 MHz clock preflight; `--skip-clock-preflight`
and `--skip-mtu-preflight` are reserved for a
documented diagnostic experiment. It also pins the paired-rank PyTorch NCCL
flight recorder (`TORCH_FR_BUFFER_SIZE=2000`, timeout dump/monitoring, and
`/root/.triton/comm_lib_trace_rank_`); archive both rank files before a second
dump or restart. The compatibility adapter intentionally refuses A0–A4 because
the old recipe always appends NEXTN and does not expose a true radix-disable
switch.

On a raw token-ID-0 event, stop the workload, preserve the artifact and both
rank logs, quarantine the prefix lineage, then pause/drain and flush only as a
documented recovery experiment. Do not resume the same lineage as a valid
cache hit. A run with no provider-exposed raw IDs is `unobservable`, never a
zero-detection correctness pass.
