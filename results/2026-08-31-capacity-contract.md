# Capacity evidence contract (2026-08-31)

The engine now separates SGLang's configured `max_running_requests` admission
ceiling from the effective Mamba/GDN state-slot pool. `engine/q38_gb10/runtime.py`
exports both values and an explicit observed flag; `evals/capacity.py` parses
the allocator cap on both ranks and fails closed on a mismatch or an
unobservable effective value.

For the preserved v8-style startup lines, the parser reports:

| Value | Head | Worker |
| --- | ---: | ---: |
| configured request ceiling | 28 | 28 |
| effective state-slot capacity | 8 | 8 |
| Mamba cache size | 33 | 33 |
| state slots per request | 4 | 4 |

This supports C6 from a capacity perspective, but it is not a performance or
correctness pass. The throughput harness requires this evidence (or an
explicit measured equivalent) and the release gate still requires all M6/M7
correctness and DeepSeek-relative thresholds.
