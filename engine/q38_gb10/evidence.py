"""Small, deterministic artifact and metric helpers used by operators/evals."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import asdict
from pathlib import Path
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


class Metrics:
    """Process-local counters/gauges; Prometheus export can wrap this later."""

    def __init__(self):
        self.counters: dict[str, int] = {}
        self.gauges: dict[str, float] = {}
        self.samples: dict[str, list[float]] = {}

    def inc(self, name: str, value: int = 1) -> None:
        self.counters[name] = self.counters.get(name, 0) + int(value)

    def set(self, name: str, value: float) -> None:
        self.gauges[name] = float(value)

    def observe(self, name: str, value: float) -> None:
        self.samples.setdefault(name, []).append(float(value))

    def snapshot(self) -> dict[str, Any]:
        return {
            "counters": dict(sorted(self.counters.items())),
            "gauges": dict(sorted(self.gauges.items())),
            "samples": {key: list(values) for key, values in sorted(self.samples.items())},
        }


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
