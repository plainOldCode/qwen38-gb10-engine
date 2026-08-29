# Live tests

Live tests are opt-in. They require an explicitly selected endpoint and never
run during `tests/run.sh`. Use `evals/stream_smoke.py`,
`evals/bang_loop_repro.py`, `evals/lifecycle_matrix.py`, and
`evals/throughput_energy.py` with `--execute` after the server profile, clock,
and artifact directory have been reviewed.
