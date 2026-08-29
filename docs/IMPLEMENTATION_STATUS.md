# Implementation status

This branch implements the first control-plane slice described by M0/M1:

* profiles are JSON, validated, normalized, and translated to argv without
  shell interpolation;
* vendor/image provenance is pinned in `vendor/manifest.json` and checked by
  `runtime/verify_vendor.py`;
* `patches/queue.py` supports ordered, anchor-checked, atomic replacements and
  the current queue verifies the required vendor QSA route;
* `RequestStateCoordinator` owns stable request slots, generations, draft
  staging, target verification, atomic commit, invalidation, and quarantine;
* `GraphMetadataStore` enforces capture-bucket/version/state-epoch checks;
* `RawTokenCanary` observes token IDs before detokenization and artifacts are
  redacted and atomically written;
* `evals/bang_loop_repro.py` provides a synthetic C1→C2→C1 external workload;
* `q38-engine serve --profile a5-production-fp8` wraps the existing tested
  two-node recipe, while unsupported legacy mappings fail closed.

The optimized kernel/reference parity, direct standalone two-node launcher,
100-cycle live evidence, and performance/energy release gates remain open
milestones. No result is marked as a correctness or DeepSeek-beating pass by
this control-plane commit alone.
