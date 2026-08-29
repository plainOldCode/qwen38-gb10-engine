# qwen38-gb10-engine

Correctness-first downstream SGLang engine design for
Qwen3.8-Flash-Next on 2 x DGX Spark (GB10 / SM121), TP=2.

This repository is currently **design only**. It contains no engine code,
runtime image, model weights, or deployment automation yet. The authoritative
architecture, incident evidence, implementation milestones, validation matrix,
and performance gates are in [PLAN.md](PLAN.md).

The first release targets native 262,144-token text reasoning and structured
tool calling with ModelOpt NVFP4 weights, FP8 E4M3 KV, and an intentional
2000 MHz GPU clock cap. The design keeps SGLang pinned as a downstream runtime,
adds explicit request/state ownership and graph-safe metadata, and adopts the
fail-closed patching and audit discipline proven in the local DeepSeek recipe.

No GitHub remote is configured during the planning phase.

## License

Original work in this repository is licensed under Apache-2.0. Future imports
from SGLang, Mia AI Lab, DeepSeek recipes, or other projects must retain their
original copyright, license, and attribution notices as specified in
[PLAN.md](PLAN.md#11-artifact-and-review-policy).
