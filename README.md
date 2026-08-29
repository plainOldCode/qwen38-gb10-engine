# qwen38-gb10-engine

Correctness-first downstream SGLang engine controls for
Qwen3.8-Flash-Next on 2 x DGX Spark (GB10 / SM121), TP=2.

The first implementation slice now contains typed execution profiles, a
fail-closed vendor verification queue, transactional request/state ownership,
graph metadata checks, a raw token-ID canary, a reproducible BANG-001 harness,
and a wrapper for the already-tested two-node Mia/SGLang recipe. The
authoritative architecture, incident evidence, validation matrix, and release
gates remain in [PLAN.md](PLAN.md).

The first release targets native 262,144-token text reasoning and structured
tool calling with ModelOpt NVFP4 weights, FP8 E4M3 KV, and an intentional
2000 MHz GPU clock cap. The design keeps SGLang pinned as a downstream runtime,
adds explicit request/state ownership and graph-safe metadata, and adopts the
fail-closed patching and audit discipline proven in the local DeepSeek recipe.

## Quick checks

```bash
./tests/run.sh
PYTHONPATH=. python3 -m engine.q38_gb10.cli serve --profile a5-production-fp8 --dry-run
PYTHONPATH=. python3 -m engine.q38_gb10.cli audit --image qwen38-flashnext-dspark:local
PYTHONPATH=. python3 -m engine.q38_gb10.cli repro bang-001 --cycles 1
PYTHONPATH=. python3 evals/throughput_energy.py --concurrency 1,4,6
```

`serve --dry-run` is safe and prints the normalized, redacted launch plan.
An actual launch is refused for A0–A4 until a direct launcher can express the
requested isolation dimensions; this prevents the legacy recipe's
unconditional NEXTN/radix settings from being mislabeled as an oracle. A5 is
the tested mapping and requires the pinned model snapshot and both-node
weights. Set `Q38_API_KEY` only in the environment; it is never persisted in
the launcher state or artifacts.

The harness is intentionally external to SGLang. It does not flush caches or
restart a server, and it stops at the first provider-exposed raw token ID 0.
When the API does not expose token IDs, the artifact records that limitation
instead of treating detokenized `!` text as proof of a raw-token event.

## License

Original work in this repository is licensed under Apache-2.0. Future imports
from SGLang, Mia AI Lab, DeepSeek recipes, or other projects must retain their
original copyright, license, and attribution notices as specified in
[PLAN.md](PLAN.md#11-artifact-and-review-policy).
