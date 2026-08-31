# Reviewed results

Only reviewed summaries belong here. Raw prompts, completions, profiler
traces, power traces, model files, and credentials stay outside git (see
`.gitignore`). A result summary must include the exact profile/image/model
hashes, 2000 MHz clock evidence, C1/C2/C4/C6 trial rows, TTFT/ITL, cache-hit
tokens, acceptance, aggregate/per-stream tok/s, summed GPU-rail tokens/J, and
paired configured/effective state-capacity evidence.

The DeepSeek comparison references from the plan are the thresholds to exceed;
they are not a Qwen result. Do not label a run as a pass when raw token IDs are
unobservable or when the power sample count is insufficient for tokens/J.
