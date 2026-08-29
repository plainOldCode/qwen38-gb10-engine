# Operations

All A/B comparisons keep both Sparks at the intentional 2000 MHz cap. The
production-first KV setting is FP8 E4M3; A6 is quarantined NVFP4 KV.

```bash
# local, side-effect-free checks
./tests/run.sh
./runtime/build.sh
PYTHONPATH=. python3 -m engine.q38_gb10.cli audit --image qwen38-flashnext-dspark:local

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
```

The wrapper passes the API key only to the child process; it is redacted from
state and evidence. A0–A4 are intentionally refused by the compatibility
adapter because the old recipe always appends NEXTN and does not expose a true
radix-disable switch. Implement the direct launcher before collecting those
arms.

On a raw token-ID-0 event, stop the workload, preserve the artifact and both
rank logs, quarantine the prefix lineage, then pause/drain and flush only as a
documented recovery experiment. Do not resume the same lineage as a valid
cache hit.
