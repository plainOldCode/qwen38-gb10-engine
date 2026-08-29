# Evaluation harnesses

`bang_loop_repro.py` is the first live harness. It creates only synthetic
public records, sends OpenAI-compatible streaming requests, asks for thinking
and deterministic tools by default, and stops at the first raw token-ID-0
observation. It does not flush or restart a server. Exact token counts require
`Q38_TOKENIZER_PATH`; otherwise the manifest marks its character-ratio count as
an estimate.
