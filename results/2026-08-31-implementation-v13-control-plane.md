# Q38 control-plane implementation-v13 (2026-08-31)

The final source snapshot, including the launcher metric-name compatibility
fix, was rebuilt as `qwen38-gb10-engine:implementation-v13` from the pinned
`qwen38-flashnext-dspark:local` base. The immutable image ID is
`sha256:3a1d8ec59130061f9bea25515d635deac27bced0d930924b1ef0a1098cf4a663`.
The image contains 130 files under `/opt/q38-engine` with inventory SHA-256
`7c4f15ade3016fc431009f29e7689e15fa7e36febf4f7b2d32c744c6f37f6144`.

Vendor-label and patch-queue verification passed. The build contract remains
the intentional 2000 MHz cap, runtime NCCL 2.30.7, native 262,144 context,
and FP8 E4M3 KV as the production target. The local and image-build suites
pass 217 tests with five expected live/CUDA skips; bytecode compilation and
`git diff --check` pass as well.

The adapter and status path now keep configured `max_running_requests` and
measured effective Mamba/GDN state capacity distinct, and a measured effective
pool bounds the coordinator. Paired capacity reports reject rank mismatches,
insufficient C6 capacity, and effective values above the configured ceiling.

This remains a control-plane and evidence-tooling build, not an M6/M7
qualification. No serving containers were started. The native-256K eight-hour
soak, upstream graph/state qualification, and DeepSeek-relative performance
gates remain open.
