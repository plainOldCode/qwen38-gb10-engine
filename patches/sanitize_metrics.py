#!/usr/bin/env python3
"""Apply the fail-closed finite Prometheus gauge overlay.

SGLang intentionally publishes ``sglang:fwd_occupancy NaN`` after an idle
window.  That is a useful internal sentinel, but it violates this engine's
operator-facing evidence contract and makes otherwise valid performance runs
unreviewable.  Convert only non-finite floating-point gauge values to zero at
the export boundary; request payloads and all finite metrics are untouched.

The transform is pinned to the vendor source digest and is atomic,
idempotent, and self-checking. It runs while building an image, never against
a serving container.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


TARGET = Path("python/sglang/srt/observability/metrics_collector.py")
EXPECTED_SHA256 = "9b2469b149e58d6e427dfafe82af073e61e04c825ff7d2b5dec138fd77b5c134"
MARKER = "q38-engine:finite-prometheus-gauge"

BEFORE = '''    def _log_gauge(self, gauge: Gauge, data: Union[int, float]) -> None:
        # Convenience function for logging a scalar to gauge.
        gauge.labels(**self.labels).set(data)
'''
AFTER = '''    def _log_gauge(self, gauge: Gauge, data: Union[int, float]) -> None:
        # Convenience function for logging a scalar to gauge.
        # q38-engine:finite-prometheus-gauge
        # SGLang uses NaN for an idle fwd-occupancy window. Keep the
        # operator-facing Prometheus contract finite without changing any
        # request payload or finite metric value.
        if isinstance(data, float) and not __import__("math").isfinite(data):
            data = 0.0
        gauge.labels(**self.labels).set(data)
'''


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def apply(source_root: Path) -> dict[str, Any]:
    target = (source_root / TARGET).resolve()
    root = source_root.resolve()
    if root not in target.parents or not target.is_file():
        raise RuntimeError(f"target does not exist below source root: {TARGET}")
    original = target.read_text(encoding="utf-8")
    if MARKER in original:
        if AFTER not in original:
            raise RuntimeError("finite-metrics marker is present without the postcondition")
        return {"target": TARGET.as_posix(), "status": "already-applied", "sha256": _sha256(target)}
    observed = _sha256(target)
    if observed != EXPECTED_SHA256:
        raise RuntimeError(
            f"vendor metrics digest mismatch: expected {EXPECTED_SHA256}, observed {observed}"
        )
    if original.count(BEFORE) != 1:
        raise RuntimeError("finite-metrics replacement anchor must occur exactly once")
    updated = original.replace(BEFORE, AFTER, 1)
    target_dir = target.parent
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=target_dir)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as stream:
            stream.write(updated)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_name, target)
    except OSError:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise
    final = target.read_text(encoding="utf-8")
    if MARKER not in final or AFTER not in final:
        raise RuntimeError("finite-metrics post-write self-check failed")
    return {"target": TARGET.as_posix(), "status": "applied", "sha256": _sha256(target)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = apply(args.source_root.resolve())
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
