"""Small, deterministic artifact and metric helpers used by operators/evals."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from dataclasses import asdict
from pathlib import Path
from threading import RLock
from typing import Any, Iterable, Mapping

from .canary import TokenObservation


# Do not redact ``token_ids``/``token_count``: those are the evidence boundary
# for BANG-001. Only secret-shaped field names are hidden.
_SECRET_KEY = re.compile(
    r"(?:^|[_-])(?:hf[_-]?token|api[_-]?key|authorization|cookie|secret|password)$",
    re.I,
)


def redact(value: Any, *, key: str = "") -> Any:
    if _SECRET_KEY.search(key):
        return "<redacted>"
    if isinstance(value, Mapping):
        return {str(k): redact(v, key=str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(item, key=key) for item in value]
    return value


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def nonfinite_paths(value: Any, *, _path: str = "", limit: int = 64) -> list[str]:
    """Return bounded paths to NaN/Inf values in provider evidence.

    JSON permits non-standard ``NaN``/``Infinity`` values in Python's parser;
    checking them before detokenization keeps a silent HTTP-200 corruption
    from being accepted as a valid release result.
    """

    found: list[str] = []

    def visit(item: Any, path: str) -> None:
        if len(found) >= limit:
            return
        if isinstance(item, float) and not math.isfinite(item):
            found.append(path or "$")
            return
        if isinstance(item, Mapping):
            for key, child in item.items():
                visit(child, f"{path}.{key}" if path else str(key))
                if len(found) >= limit:
                    return
        elif isinstance(item, (list, tuple)):
            for index, child in enumerate(item):
                visit(child, f"{path}[{index}]")
                if len(found) >= limit:
                    return

    visit(value, _path)
    return found


class Metrics:
    """Process-local counters/gauges; Prometheus export can wrap this later."""

    def __init__(self):
        self.counters: dict[str, int | float] = {}
        self.gauges: dict[str, float] = {}
        self.samples: dict[str, list[float]] = {}
        self._lock = RLock()

    def inc(self, name: str, value: int | float = 1) -> None:
        with self._lock:
            number = float(value)
            if not math.isfinite(number):
                raise ValueError("metric increment must be finite")
            total = float(self.counters.get(name, 0)) + number
            # Keep integral counters pleasant to read while preserving the
            # fractional acceptance values emitted by NEXTN diagnostics.
            self.counters[name] = int(total) if total.is_integer() else total

    def set(self, name: str, value: float) -> None:
        with self._lock:
            numeric = float(value)
            if not math.isfinite(numeric):
                raise ValueError("metric gauge must be finite")
            self.gauges[name] = numeric

    def set_counter(self, name: str, value: int | float) -> None:
        """Set an imported monotonically increasing counter exactly.

        Runtime adapters use this for counters owned by a scheduler/state
        coordinator.  ``inc`` remains the normal API for local events.
        """

        with self._lock:
            numeric = float(value)
            if not math.isfinite(numeric):
                raise ValueError("metric counter must be finite")
            self.counters[name] = int(numeric) if numeric.is_integer() else numeric

    def observe(self, name: str, value: float) -> None:
        with self._lock:
            numeric = float(value)
            if not math.isfinite(numeric):
                raise ValueError("metric sample must be finite")
            self.samples.setdefault(name, []).append(numeric)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "counters": dict(sorted(self.counters.items())),
                "gauges": dict(sorted(self.gauges.items())),
                "samples": {key: list(values) for key, values in sorted(self.samples.items())},
            }

    def prometheus_text(self, *, namespace: str = "q38_engine") -> str:
        """Render counters/gauges and sample summaries for an HTTP metrics hook."""

        def metric_name(name: str) -> str:
            return re.sub(r"[^a-zA-Z0-9_:]", "_", name)

        with self._lock:
            def format_number(value: int | float) -> str:
                numeric = float(value)
                return str(int(numeric)) if numeric.is_integer() else str(numeric)

            lines: list[str] = []
            for name, value in sorted(self.counters.items()):
                full = f"{namespace}_{metric_name(name)}_total"
                lines.extend((f"# TYPE {full} counter", f"{full} {format_number(value)}"))
            for name, value in sorted(self.gauges.items()):
                full = f"{namespace}_{metric_name(name)}"
                lines.extend((f"# TYPE {full} gauge", f"{full} {format_number(value)}"))
            for name, values in sorted(self.samples.items()):
                if not values:
                    continue
                full = f"{namespace}_{metric_name(name)}"
                lines.extend((
                    f"# TYPE {full}_last gauge",
                    f"{full}_last {values[-1]}",
                    f"# TYPE {full}_count counter",
                    f"{full}_count {len(values)}",
                ))
            return "\n".join(lines) + ("\n" if lines else "")


def write_artifact(directory: Path | str, name: str, payload: Mapping[str, Any]) -> Path:
    """Write an atomic, redacted JSON artifact and return its path."""

    target_dir = Path(directory)
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
    target = target_dir / safe_name
    temporary = target.with_suffix(target.suffix + ".tmp")
    document = {
        "schema": 1,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pid": os.getpid(),
        "payload": redact(payload),
    }
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(target)
    return target


def observation_payload(observation: TokenObservation) -> dict[str, Any]:
    payload = asdict(observation)
    payload["token_ids_sha256"] = hashlib.sha256(
        ",".join(str(token) for token in observation.token_ids).encode("ascii")
    ).hexdigest()
    # Keep IDs for the first divergent window, but do not persist a whole
    # private prompt or completion in a default artifact.
    payload["token_ids"] = list(observation.token_ids[:64])
    return payload
