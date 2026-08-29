"""Read-only CX7/RoCE link checks used by the two-node preflight."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class LinkSample:
    interface: str
    mtu: int | None
    source: str = "sysfs"

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_mtu(value: str, *, interface: str, source: str = "sysfs") -> LinkSample:
    """Parse a sysfs value or ``ip -details link`` text for one interface."""

    match = re.search(r"(?:^|\s)mtu\s+(\d+)(?:\s|$)", value, re.I)
    if match is None:
        match = re.search(r"^\s*(\d+)\s*$", value)
    return LinkSample(interface=interface, mtu=int(match.group(1)) if match else None, source=source)


def mtu_check(samples: Iterable[LinkSample], expected_mtu: int = 9000) -> dict[str, Any]:
    """Require every requested link to expose at least the jumbo MTU."""

    rows = list(samples)
    unknown = [sample.interface for sample in rows if sample.mtu is None]
    violations = [
        {"interface": sample.interface, "observed_mtu": sample.mtu, "expected_min_mtu": expected_mtu}
        for sample in rows
        if sample.mtu is not None and sample.mtu < expected_mtu
    ]
    return {
        "expected_min_mtu": expected_mtu,
        "links": [sample.as_dict() for sample in rows],
        "unknown_interfaces": unknown,
        "violations": violations,
        "passed": bool(rows) and not unknown and not violations,
    }
