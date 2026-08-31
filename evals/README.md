# Evaluation harnesses

`bang_loop_repro.py` is the first live harness. It creates only synthetic
public records, asks for thinking and deterministic tools by default, and stops
at the first repeated raw token-ID-0 run. The pinned tokenizer legitimately
maps an isolated ID `0` to `!`, so isolated zeros are recorded but do not fail
the request. The default correctness mode uses
SGLang's non-stream `return_token_ids=true` response because SGLang rejects
token IDs on streaming chat responses; pass `--streaming` to exercise the wire
path separately. It does not flush or restart a server. Exact token counts require
`Q38_TOKENIZER_PATH` pointing at the complete Hugging Face snapshot (including
its sibling `blobs/` directory); otherwise the manifest marks its
character-ratio count as an estimate.

For exact long-context cases the manifest counts the fully rendered Qwen chat
template (system frame, tool schema, thinking markers, and generation prompt)
using the same render-then-`encode(add_special_tokens=False)` contract as
SGLang.  The repeated-record fitter treats `context_target` as an upper bound,
reserves the requested completion plus a 1,024-token cycle-marker safety
margin, and records `prompt_token_source` and `prompt_budget_ok`.  A raw
user-content count is retained only as diagnostic context; it is not evidence
that the request fits `max_model_len`.

The other gates are intentionally separate:

* `stream_smoke.py` checks SSE framing, `reasoning_content`, `finish_reason`,
  and usage (streaming responses cannot carry SGLang raw token IDs).
* `tool_call_smoke.py` requires the exact deterministic function name and JSON
  arguments while retaining the non-stream raw-token boundary. It sends
  `reasoning_effort=low` by default to mirror the public SGLang
  [#36537](https://github.com/sgl-project/sglang/issues/36537) thinking+tools
  reproducer; pass an empty value when a provider does not implement that
  optional field.
* `issue_36537_regression.py` runs that public thinking+tools shape together
  with a non-thinking control and fails closed on a repeated raw token-ID-0
  run. The server profile must select `qwen3_coder`; the client records that
  parser contract but never treats detokenized `!!!!` text as proof.
* `lifecycle_matrix.py` lists and exercises disconnect, abort/retract, cache
  recovery, compaction, and page/tracking-boundary cases. Destructive controls
  require `--allow-destructive`.
* `throughput_energy.py` records raw C1/C2/C4/C6 trials, paired clock/MTU
  preflight, provider metric deltas, medians, TTFT/ITL, and summed two-node
  GPU-rail tokens/J at the fixed 2000 MHz cap. It also records the configured
  request ceiling separately from the observed effective Mamba/GDN state
  capacity; pass `--capacity-report` (from `capacity.py`) for release-grade
  C6 evidence. Use
  `--skip-hardware-preflight` only for a documented diagnostic run.
* `capacity.py` parses both rank startup logs and fails closed unless the
  configured ceiling and effective state-slot capacity agree across head and
  worker and the effective pool supports the requested concurrency.
* `soak.py --execute` runs the mixed thinking/tool/non-thinking traffic profile
  across native-256K, 190K, 120K, 32K, and 1K contexts plus the 40K→45K→50K
  cache-growth sequence (eight hours by default) and stops at the first
  raw-token canary event.
* `scripts/jit_audit.py` replays the warmed shape ladder after readiness and
  fails closed on any new or modified compiler-cache entry outside an
  explicitly documented prefix.  The only default unbounded family is
  Triton's shape-specialized `causal_conv1d_fwd/update_kernel` artifacts;
  unrelated new kernels still fail the audit and are preserved for review.
* `qsa_parity.py --execute` runs the optimized SM121 Triton/TileLang QSA
  prefill/decode/verify fixtures against the torch oracle. Run it inside the
  runtime image with the serving process stopped; unavailable vendor kernels
  are reported as unavailable rather than counted as a pass.
* `restart_stability.py` compares a deterministic request before and after a
  clean operator restart on both ranks. It requires a complete raw-token
  digest, request fingerprint, and equal source/kernel plus image/runtime
  hashes; it never performs the restart itself.
* `graph_equivalence.py` compares saved eager/graph arms for M2. It requires
  raw-token equality, finite tensor checks, bit-exact integer metadata, and
  actual C1/C2/C4/effective-max grow/shrink graph replays; it never launches
  or mutates CUDA Graphs.
* `release_gate.py` evaluates saved BANG/lifecycle/soak, stream/tool, warmup,
  provenance, and throughput reports against the M6/M7 thresholds without
  contacting or mutating a server; `--capacity` can attach a paired capacity
  artifact to an older throughput report. Missing evidence and non-finite
  numeric fields fail closed.
