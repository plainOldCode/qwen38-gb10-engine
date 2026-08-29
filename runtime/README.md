# Runtime

`build.sh` verifies the pinned vendor image, builds `qwen38-gb10-engine:local`,
and runs the patch queue against `/sgl-workspace/sglang` during the image
build. `launcher.py` wraps the tested two-node recipe for A5/A6; the
`direct_launcher.py` path is the complete argv builder for A0–A6 and is
selected with `q38-engine serve --direct`.

The derived image is local to the head after a build. Run
`WORKER_SSH=spark2 ./runtime/sync_image.sh` before a two-node launch unless the
same tag is already present on the worker.

The direct path assumes the model snapshot and compiler caches already exist
on both nodes. Download/rsync is kept separate so a benchmark cannot silently
change its weights or cache provenance.
