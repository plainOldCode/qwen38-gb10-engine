# BANG-001: C1 → C2 → C1 token-zero loop

## Contract

Use only synthetic prompts from `evals/bang_loop_repro.py`. Start from a
drained server and a flushed cache, build a roughly 132K-token cached prefix,
extend one member with a roughly 33K-token tail, stagger a second member, and
serialize the final cached member after the first completes. The harness
defaults to thinking enabled and a deterministic tool schema.

The first evidence boundary is the raw generated token stream. For the pinned
Qwen tokenizer, token ID `0` maps to `!`; a provider that does not expose token
IDs must be recorded as **unobservable**, not converted into proof by looking
at detokenized text alone.

The artifact must also prove exact prompt/provider completion-token parity
(`Q38_TOKENIZER_PATH` plus raw IDs); estimate-only counts or NaN/Inf evidence do
not close the gate.

## Required artifact

Save the profile/image/model hashes, rendered-prompt hashes and token counts,
graph bucket and state epochs, acceptance statistics, both-rank logs, NCCL
runtime evidence, clock/power samples, and the first divergent token window.
Private Hermes history and credentials never enter the repository.

## Recovery

Abort only the affected request when ownership is unambiguous. Invalidate and
quarantine its target/draft lineage. If the signature is shared, pause and
drain the service before any cache flush. A successful post-flush request is a
recovery observation, not a correctness pass.
