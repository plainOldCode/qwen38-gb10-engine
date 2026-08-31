# Q38 engine implementation-v8 provenance

Date: 2026-08-31 (Asia/Seoul)

This record covers the immutable v8 image prepared for the next correctness
run. The running service was deliberately left on v7 while its native-256K
soak continued; this artifact is not a serving or release result.

## Paired image and source evidence

* image: `qwen38-gb10-engine:implementation-v8`
* local/worker image ID:
  `sha256:8629b50e281d4f69554fbb10b6070038627ede795f44bc4e0721ee0a0a2cc8b7`
* `/opt/q38-engine` source inventory on both ranks:
  `638b931198b9904c8e88ce53ed32e0a99a9aae4267856330e20ed18318184bc2`
* source files in each immutable image: `121`
* patched `spec_utils.py` SHA-256:
  `2e2ea0bbae33c25a4ef944cfac9706d036cb8a9346a45b10b7b6565931988b89`
* runtime NCCL: `2.30.7`
* NCCL library SHA-256 on both ranks:
  `fc7ea66334edbc934aa25959b9907dbb2b91a1d2485beff18839afc45cbc08d0`

`runtime/verify_vendor.py --require-engine-contract` passed for the v8 image.
`vendor/capture_manifest.py --strict` also passed: the local and worker image
IDs, NCCL hashes, and immutable `/opt/q38-engine` inventories are equal. The
raw manifest is retained at:

`/tmp/q38-evidence-v10/a5-v8-provenance-20260831/provenance.json`

The image embeds the previous v7 observed-image field in the vendor metadata;
that field is historical build input, not the runtime identity. The actual v8
ID above is authoritative for this candidate and is rechecked on both nodes
before launch.

## Validation boundary

The v8 container has not been launched yet. v7 remains the serving candidate
until its eight-hour native-256K soak exits and its progress, manifest, and
paired-rank logs are archived. No performance or correctness pass is inferred
from this provenance-only artifact.
