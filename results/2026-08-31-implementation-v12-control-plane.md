# Q38 control-plane implementation-v12 (2026-08-31)

After the final adapter boundary fix, the source was rebuilt as
`qwen38-gb10-engine:implementation-v12` from the pinned
`qwen38-flashnext-dspark:local` base. The immutable image ID is
`sha256:f4f1cf946671342cbd0ff609b0b5538d11b0354487ee12b1c0e9307e41a87c80`.
The image contains 130 files under `/opt/q38-engine` with inventory SHA-256
`7c4f15ade3016fc431009f29e7689e15fa7e36febf4f7b2d32c744c6f37f6144`.

Vendor-label and patch-queue verification passed. The build contract remains
the intentional 2000 MHz cap, runtime NCCL 2.30.7, native 262,144 context,
and FP8 E4M3 KV as the production target. The local suite passes 217 tests
with five expected live/CUDA skips; bytecode compilation and `git diff --check`
also pass.

The adapter now bounds its coordinator by an explicitly supplied effective
Mamba/GDN state pool, while preserving the configured request ceiling as a
separate metric. Paired capacity reports also reject effective values above
the configured ceiling and require both configured and effective pools to
support the requested concurrency.

This remains a control-plane and evidence-tooling build, not an M6/M7
qualification. No serving containers were started. The native-256K eight-hour
soak, upstream graph/state qualification, and DeepSeek-relative performance
gates remain open.
