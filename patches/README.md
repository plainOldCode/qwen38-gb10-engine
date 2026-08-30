# Patch queue

`manifest.json` is the ordered contract for the vendor image. It verifies the
exact SM121 QSA route, the packed varlen candidate, and the SGLang control
surface already present in the pinned Mia/SGLang overlay. The runtime queue
also applies the source-integrated raw-token boundary and request lifecycle
abort/retract drain, graph-resident Mamba tracking reset, and radix-lineage
quarantine. Patch 007 additionally hardens the packed SM121 varlen QSA
fallback against an empty selected-KV range producing non-finite attention;
it is kept as a separate candidate so its kernel-level effect can be measured
independently. Each replacement has immutable input and post-write digests. This
makes a changed vendor image fail at build time instead of silently falling
back to an unsafe kernel or stale state owner.

For a source edit, add an ordered entry with an immutable input digest and use
`apply_text_replacement()` from an explicit fixture or patch script. The
operation must be anchor-unique, idempotent, self-checked, and atomically
written. Never patch a live serving container.

```bash
python3 patches/apply.py --source-root /sgl-workspace/sglang --json
```
