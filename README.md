# qwen38-gb10-engine

Correctness-first downstream SGLang engine controls for
Qwen3.8-Flash-Next on 2 x DGX Spark (GB10 / SM121), TP=2.

The implementation contains typed execution profiles, a fail-closed vendor
verification queue, transactional request/state ownership, graph metadata
checks, a raw token-ID canary, explicit SGLang integration hooks, numerical
QSA references, reproducible lifecycle/performance/soak harnesses, and both
compatibility and direct two-node launch paths. The authoritative architecture,
incident evidence, validation matrix, and release gates remain in
[PLAN.md](PLAN.md).

The first release targets native 262,144-token text reasoning and structured
tool calling with ModelOpt NVFP4 weights, FP8 E4M3 KV, and an intentional
2000 MHz GPU clock cap. The design keeps SGLang pinned as a downstream runtime,
adds explicit request/state ownership and graph-safe metadata, and adopts the
fail-closed patching and audit discipline proven in the local DeepSeek recipe.

## Quick checks

```bash
./tests/run.sh
PYTHONPATH=. python3 -m engine.q38_gb10.cli serve --profile a5-production-fp8 --dry-run
PYTHONPATH=. python3 -m engine.q38_gb10.cli audit --image qwen38-gb10-engine:local
PYTHONPATH=. python3 -m engine.q38_gb10.cli repro bang-001 --cycles 1
PYTHONPATH=. python3 evals/throughput_energy.py --concurrency 1,2,4,6 --worker-ssh gx10-02@192.168.100.11
python3 evals/stream_smoke.py
python3 evals/tool_call_smoke.py
python3 evals/soak.py
python3 evals/capacity.py --head-log /path/to/head.log --worker-log /path/to/worker.log
python3 evals/restart_stability.py --head-before before-head.json --head-after after-head.json \
  --worker-before before-worker.json --worker-after after-worker.json
python3 evals/graph_equivalence.py --pair eager-a0.json:graph-a2.json \
  --pair eager-a1.json:graph-a3.json
python3 scripts/jit_audit.py
python3 scripts/graph_audit.py /path/to/head.log /path/to/worker.log
python3 evals/qsa_parity.py
python3 evals/release_gate.py
python3 scripts/clock_guard.py --worker-ssh gx10-02@192.168.100.11
python3 scripts/mtu_guard.py --worker-ssh gx10-02@192.168.100.11
python3 scripts/nccl_report.py --worker-ssh gx10-02@192.168.100.11
```

`serve --dry-run` is safe and prints the normalized, redacted launch plan.
The standalone `--direct` launcher now expresses all A0–A8 isolation
dimensions, verifies the model/image/NCCL paths, and (unless explicitly
skipped) checks the 2000 MHz cap on both nodes before starting. It also enables
the paired-rank PyTorch NCCL flight recorder and persists dump files in the
mounted compiler-cache directory. The
compatibility wrapper still refuses A0–A4 and A8 because the legacy recipe's
unconditional NEXTN/radix settings cannot be relabelled as an oracle. A5 is
the tested mapping and requires the pinned model snapshot, its sibling
Hugging Face `blobs/` store, and both-node weights. Set `Q38_API_KEY` only in
the environment; it is never persisted in
launcher state or artifacts. The direct container entrypoint converts that
environment value to SGLang's `--api-key` flag inside each container without
putting the secret in generated Docker/SSH argv.

The harness is intentionally external to SGLang. It does not flush caches or
restart a server, and it stops at the first provider-exposed repeated raw
token-ID-0 run. An isolated ID `0` is valid `!` punctuation for the pinned
tokenizer and is recorded rather than treated as corruption.
When the API does not expose token IDs, the artifact records that limitation
instead of treating detokenized `!` text as proof of a raw-token event.
Release evidence also requires exact prompt/provider token-count parity,
finite numeric telemetry, and paired worker cache/runtime provenance.

Until the generic SGLang speculative-graph/state fix is released and passes
the Q38 regression matrix, use the eager oracle (`a0-oracle`) or run the
no-graph arm (`a1-nextn-eager`) only after its exact qualification. The
`a4-nextn-radix-eager` profile is a radix-materialization comparison arm, not a
default production fallback. The intended A5 production profile now uses
`--mamba-radix-cache-strategy extra_buffer_lazy`, the profile-level mitigation
from [SGLang issue #36537](https://github.com/sgl-project/sglang/issues/36537);
it remains a release candidate only after the native-context and concurrency
gates pass. `a4-nextn-radix-eager` explicitly keeps the eager strategy for
comparison only. `a8-nextn-draft-eager` is a non-release diagnostic containment arm:
it keeps the target decode graph but forces the independent NEXTN draft graph
through the eager path. The graph policy is profile-owned and exported to the
container as `Q38_DISABLE_DRAFT_DECODE_CUDA_GRAPH` and
`Q38_DISABLE_TARGET_VERIFY_CUDA_GRAPH`; a shell variable cannot re-enable a
path that the profile disables.

Performance execution requires the paired clock/MTU preflight and sums GPU
rail power from both nodes; pass `--skip-hardware-preflight` only for a
documented diagnostic experiment.

Performance evidence carries two separate capacity values: the configured
`max_running_requests` ceiling and the measured effective Mamba/GDN state-slot
capacity. Use `evals/capacity.py` on both rank startup logs, then pass its
`capacity.json` to `evals/throughput_energy.py --capacity-report`. A configured
ceiling alone never makes C6 evidence valid; the release gate requires a
paired, observed effective capacity of at least six slots.

M0 restart evidence is a verifier, not an automated restart command. Capture
the same deterministic request before and after a deliberately clean operator
restart on both ranks, including the complete raw-token SHA-256, rendered
prompt/request fingerprint, source/kernel hashes, and image/NCCL hashes. The
verifier refuses bounded token prefixes and missing paired provenance, so a
matching decoded response cannot hide a raw-token or image mismatch.

M2 graph evidence is likewise offline verification: each pair contains the
same deterministic requests from eager and graph arms, tensor/reference
checks, and exact integer metadata. The verifier requires C1/C2/C4 and
effective-max grow/shrink cases plus actual graph replay; it does not infer
equivalence from a successful HTTP response.

## License

Original work in this repository is licensed under Apache-2.0. Future imports
from SGLang, Mia AI Lab, DeepSeek recipes, or other projects must retain their
original copyright, license, and attribution notices as specified in
[PLAN.md](PLAN.md#11-artifact-and-review-policy).
