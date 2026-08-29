# Runtime

`build.sh` verifies the pinned vendor image, builds `qwen38-gb10-engine:local`,
and runs the patch queue against `/sgl-workspace/sglang` during the image
build. `launcher.py` wraps the tested two-node recipe for A5/A6; the
`direct_launcher.py` path is the complete argv builder for A0–A6 and is
selected with `q38-engine serve --direct`.

The derived image is local to the head after a build. Run
`WORKER_SSH=spark2 ./runtime/sync_image.sh` before a two-node launch unless the
same tag is already present on the worker.

For the two Sparks used by this project, copy the repository's
`.env.example` to `.env`, review the paths, and source it before invoking the
direct launcher. The example contains only topology and filesystem settings;
credentials remain process environment variables.

The direct path assumes the model snapshot and compiler caches already exist
on both nodes. Download/rsync is kept separate so a benchmark cannot silently
change its weights or cache provenance. It mounts the pinned host
`libnccl.so.2.30.7` both as `LD_PRELOAD` and over PyTorch's NCCL library path,
then runs read-only CX7 MTU-9000 and clock-cap preflights. Use `--skip-clock-preflight` or `--skip-mtu-preflight` only
for a documented diagnostic experiment. It also pins a paired-rank PyTorch
NCCL flight recorder (`TORCH_FR_BUFFER_SIZE=2000`, timeout dump and monitoring
enabled) and persists the dump stem in the mounted Triton cache. Archive both
`comm_lib_trace_rank_*` files before another dump or restart.

`runtime/q38_plugin.py` is the explicit downstream callback surface. The
SGLang overlay calls it at request ownership, NEXTN draft/verify, graph
metadata, cache/timing/GPU telemetry, and pre-detokenization token boundaries;
it does not monkey-patch private classes at import time.
