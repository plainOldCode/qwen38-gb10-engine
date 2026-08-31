# Q38 control-plane implementation-v10 (2026-08-31)

The latest source was rebuilt into `qwen38-gb10-engine:implementation-v10`.
The image was derived from the pinned `qwen38-flashnext-dspark:local` base,
passed the vendor-label and patch-queue checks, and contains the current
130-file `/opt/q38-engine` payload (inventory SHA-256
`274882825fb0fed26d47cca9f1d01859f31382c5079454c473109ebe9b178927`). The
immutable image ID is
`sha256:fd740aa0a5badc6637c441696ca1153bdb7f6d6f76109d9b7c39f7c8d0db1343`.

The local suite passes 215 tests with five expected live/CUDA skips. The new
capacity contract reports the preserved startup evidence as configured
`max_running_requests=28` and paired effective Mamba/GDN capacity `8`; this is
now required as a separate artifact before C6 performance evidence can be
called release-grade.

This image build does not claim M6 or M7. No serving containers were started;
the native-256K eight-hour soak, upstream graph/state qualification, and
DeepSeek-relative performance gates remain open.
