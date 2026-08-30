# 2026-08-31 scheduler-guard-v9 A7 bounded mixed-context soak

Status: bounded validation pass; M6 remains open.

The fresh `qwen38-gb10-engine:scheduler-guard-v9` A7 process was exercised
with the exact runtime tokenizer and the external paired hardware preflight
report. The run used four concurrent requests, 128 generated tokens, native
256K traffic, thinking/tools traffic, a 190K cached-prefix extension, 120K and
32K thinking requests, a non-thinking control, and the 40K→45K→50K cache-growth
sequence.

## Evidence

* elapsed: 1,298.48 s (requested bounded duration: 1,200 s)
* cycles: 26 (104 responses)
* prompt and response token counts: exact
* raw token IDs: observable on every response
* repeated raw token-ID-0 detections: 0
* non-finite numeric values: 0
* request errors: 0
* paired clock preflight: pass (head 1,982 MHz, worker 1,969 MHz; cap 2,000 MHz)
* paired CX7 MTU preflight: pass (9000 on both links)
* image: `sha256:505599d44c2c7759d623d41e9e7732f0498fb064c3b655b850d976c6fc7c3050`

The raw artifact and rank logs are retained outside git at
`/tmp/q38-evidence-v5/v9-a7-soak-repro2/`.

This run is stronger than the earlier v9 attempt, which failed at the second
traffic class, but it is still only a bounded 21.6-minute run. It does not
close the required eight-hour native-256K soak, lifecycle/recovery matrix,
post-ready JIT audit, Hermes C1 gate, or M7 performance/energy gates.
