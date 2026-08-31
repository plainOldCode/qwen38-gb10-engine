# Q38 control-plane implementation-v11 (2026-08-31)

The final source snapshot was rebuilt as `qwen38-gb10-engine:implementation-v11`
from the pinned `qwen38-flashnext-dspark:local` base. The immutable image ID is
`sha256:13e201dfffc8c5583a4a0a919824594d96ba1090aec3678c6fbfa402eefaa468`.
The image contains 130 files under `/opt/q38-engine` with inventory SHA-256
`7c4f15ade3016fc431009f29e7689e15fa7e36febf4f7b2d32c744c6f37f6144`.

Vendor-label and patch-queue verification passed. The image contract remains
the intentional 2000 MHz cap, runtime NCCL 2.30.7, native 262,144 context,
and FP8 E4M3 KV as the production target. The local suite passes 215 tests
with five expected live/CUDA skips; bytecode compilation and `git diff --check`
also pass.

The capacity boundary is now explicit: preserved startup evidence reports
configured `max_running_requests=28` on both ranks and effective Mamba/GDN
state capacity `8` on both ranks (cache size `33`, four state slots/request).
The paired artifact is required before C6 throughput evidence can be treated as
release-grade.

This is a control-plane and evidence-tooling build, not an M6/M7 qualification.
No serving containers were started. The native-256K eight-hour soak, upstream
graph/state qualification, and DeepSeek-relative performance gates remain open.
