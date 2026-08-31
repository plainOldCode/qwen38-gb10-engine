"""Explicit configured-versus-effective request-capacity evidence.

SGLang exposes ``max_running_requests`` as an admission ceiling, but the
Mamba/GDN state allocator may reduce that value after it sizes its cache.  A
throughput row must not silently call the former the latter.  This module
parses the startup lines that report the allocator decision and produces a
small paired-node report suitable for the release gate.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping


_INT = r"(?P<value>[0-9]+)"
_CONFIGURED_RE = re.compile(r"max_running_requests\s*=\s*" + _INT, re.IGNORECASE)
_CAPPED_RE = re.compile(
    r"max_running_requests\s+is\s+capped\s+to\s+" + _INT,
    re.IGNORECASE,
)
_EFFECTIVE_RE = re.compile(
    r"(?:effective(?:\s+state)?(?:\s+request)?\s+capacity|max_running_requests\s+effective)\s*[:=]\s*"
    + _INT,
    re.IGNORECASE,
)
_MAMBA_CACHE_RE = re.compile(r"max_mamba_cache_size\s*[:=]\s*" + _INT, re.IGNORECASE)
_SLOTS_PER_REQUEST_RE = re.compile(
    r"" + _INT + r"\s+state\s+slots?\s+per\s+request", re.IGNORECASE
)


def _positive_int(value: Any, *, name: str) -> int | None:
    if isinstance(value, bool):
        return None
    try:
        number = int(value)
    except (TypeError, ValueError):
        return None
    return number if number > 0 else None


@dataclass(frozen=True)
class CapacityObservation:
    """One rank's allocator decision.

    ``configured_request_ceiling`` comes from the server argument.  The
    effective value is considered observed only when the allocator emitted a
    cap or when enough information was present to derive it from its Mamba
    cache size and slots-per-request line.
    """

    configured_request_ceiling: int | None = None
    effective_state_slot_capacity: int | None = None
    max_mamba_cache_size: int | None = None
    state_slots_per_request: int | None = None
    source: str = "unobservable"

    @property
    def observed(self) -> bool:
        return self.effective_state_slot_capacity is not None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self) | {"observed": self.observed}


def parse_capacity_text(text: str) -> CapacityObservation:
    """Parse one rank's startup log without treating a configured cap as fact.

    The parser deliberately keeps the configured and effective values
    separate.  When a generic ``ServerArgs(max_running_requests=...)`` line is
    present alongside an allocator cap, the cap wins only for the effective
    field.  A cache-size/slots pair is a derived observation and is labelled
    as such in ``source``.
    """

    if not isinstance(text, str):
        raise TypeError("capacity log must be text")
    configured: int | None = None
    effective: int | None = None
    max_cache: int | None = None
    slots: int | None = None
    for line in text.splitlines():
        # Check the explicit cap first; its substring also contains the
        # configured field name and must not be mistaken for the request cap.
        capped = _CAPPED_RE.search(line)
        if capped:
            effective = _positive_int(capped.group("value"), name="effective")
        explicit = _EFFECTIVE_RE.search(line)
        if explicit:
            effective = _positive_int(explicit.group("value"), name="effective")
        cache = _MAMBA_CACHE_RE.search(line)
        if cache:
            max_cache = _positive_int(cache.group("value"), name="max_mamba_cache_size")
        slot_match = _SLOTS_PER_REQUEST_RE.search(line)
        if slot_match:
            slots = _positive_int(slot_match.group("value"), name="state_slots_per_request")
        if "capped" not in line.lower():
            match = _CONFIGURED_RE.search(line)
            if match and configured is None:
                configured = _positive_int(match.group("value"), name="configured")
    if effective is not None:
        source = "allocator-cap"
    elif max_cache is not None and slots is not None:
        effective = max_cache // slots
        source = "derived-cache-slots" if effective > 0 else "unobservable"
        if effective <= 0:
            effective = None
    else:
        source = "unobservable"
    return CapacityObservation(
        configured_request_ceiling=configured,
        effective_state_slot_capacity=effective,
        max_mamba_cache_size=max_cache,
        state_slots_per_request=slots,
        source=source,
    )


def _paired_check(name: str, left: Any, right: Any, *, required: str) -> dict[str, Any]:
    return {
        "name": name,
        "passed": left is not None and right is not None and left == right,
        "head": left,
        "worker": right,
        "required": required,
    }


def paired_capacity_report(
    head_text: str,
    worker_text: str,
    *,
    required_concurrency: int = 6,
) -> dict[str, Any]:
    """Build a fail-closed paired capacity report from rank logs."""

    required = _positive_int(required_concurrency, name="required_concurrency")
    if required is None:
        raise ValueError("required_concurrency must be positive")
    head = parse_capacity_text(head_text)
    worker = parse_capacity_text(worker_text)
    checks = [
        _paired_check(
            "configured-request-ceiling-equal",
            head.configured_request_ceiling,
            worker.configured_request_ceiling,
            required="paired configured request ceiling",
        ),
        _paired_check(
            "effective-state-capacity-equal",
            head.effective_state_slot_capacity,
            worker.effective_state_slot_capacity,
            required="paired effective state-slot capacity",
        ),
        {
            "name": "configured-request-ceiling-supports-required-concurrency",
            "passed": (
                head.configured_request_ceiling is not None
                and worker.configured_request_ceiling is not None
                and head.configured_request_ceiling >= required
                and worker.configured_request_ceiling >= required
            ),
            "head": head.configured_request_ceiling,
            "worker": worker.configured_request_ceiling,
            "required": f">={required}",
        },
        {
            "name": "effective-state-capacity-within-configured-ceiling",
            "passed": (
                head.configured_request_ceiling is not None
                and worker.configured_request_ceiling is not None
                and head.effective_state_slot_capacity is not None
                and worker.effective_state_slot_capacity is not None
                and head.effective_state_slot_capacity <= head.configured_request_ceiling
                and worker.effective_state_slot_capacity <= worker.configured_request_ceiling
            ),
            "head": {
                "configured": head.configured_request_ceiling,
                "effective": head.effective_state_slot_capacity,
            },
            "worker": {
                "configured": worker.configured_request_ceiling,
                "effective": worker.effective_state_slot_capacity,
            },
            "required": "effective <= configured",
        },
        {
            "name": "effective-state-capacity-observed",
            "passed": head.observed and worker.observed,
            "head": head.effective_state_slot_capacity,
            "worker": worker.effective_state_slot_capacity,
            "required": "both ranks observed",
        },
        {
            "name": "effective-state-capacity-supports-required-concurrency",
            "passed": (
                head.effective_state_slot_capacity is not None
                and worker.effective_state_slot_capacity is not None
                and head.effective_state_slot_capacity >= required
                and worker.effective_state_slot_capacity >= required
            ),
            "head": head.effective_state_slot_capacity,
            "worker": worker.effective_state_slot_capacity,
            "required": f">={required}",
        },
    ]
    return {
        "status": "pass" if all(item["passed"] for item in checks) else "fail",
        "required_concurrency": required,
        "configured_request_ceiling": (
            head.configured_request_ceiling
            if head.configured_request_ceiling == worker.configured_request_ceiling
            else None
        ),
        "effective_state_slot_capacity": (
            head.effective_state_slot_capacity
            if head.effective_state_slot_capacity == worker.effective_state_slot_capacity
            else None
        ),
        "observed": head.observed and worker.observed,
        "source": f"paired:{head.source},{worker.source}",
        "head": head.as_dict(),
        "worker": worker.as_dict(),
        "checks": checks,
    }


def read_capacity_logs(head_log: Path | str, worker_log: Path | str, *, required_concurrency: int = 6) -> dict[str, Any]:
    """Read two bounded text files and return :func:`paired_capacity_report`."""

    head = Path(head_log).read_text(encoding="utf-8", errors="replace")
    worker = Path(worker_log).read_text(encoding="utf-8", errors="replace")
    return paired_capacity_report(head, worker, required_concurrency=required_concurrency)


def capacity_from_mapping(value: Mapping[str, Any] | None) -> CapacityObservation:
    """Coerce a reviewed capacity section without accepting malformed values."""

    if not isinstance(value, Mapping):
        return CapacityObservation()
    return CapacityObservation(
        configured_request_ceiling=_positive_int(value.get("configured_request_ceiling"), name="configured"),
        effective_state_slot_capacity=_positive_int(value.get("effective_state_slot_capacity"), name="effective"),
        max_mamba_cache_size=_positive_int(value.get("max_mamba_cache_size"), name="max_mamba_cache_size"),
        state_slots_per_request=_positive_int(value.get("state_slots_per_request"), name="state_slots_per_request"),
        source=str(value.get("source", "artifact")),
    )
