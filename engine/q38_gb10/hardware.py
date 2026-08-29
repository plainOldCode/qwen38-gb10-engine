"""Read-only GPU telemetry parsing and clock-cap checks."""

from __future__ import annotations

import csv
import re
from dataclasses import asdict, dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class GpuSample:
    index: int
    name: str
    current_sm_mhz: float | None = None
    application_graphics_mhz: float | None = None
    max_sm_mhz: float | None = None
    power_w: float | None = None
    utilization_pct: float | None = None
    memory_mib: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _number(value: str | None) -> float | None:
    if value is None:
        return None
    match = re.search(r"[-+]?\d+(?:\.\d+)?", value)
    return float(match.group(0)) if match else None


def _field(row: dict[str, str], *names: str) -> str | None:
    normalized = {key.strip().lower(): value.strip() for key, value in row.items() if key is not None}
    for name in names:
        for key, value in normalized.items():
            if key == name or key.startswith(name + " ") or key.startswith(name + "["):
                return value
    return None


def parse_nvidia_smi_csv(text: str) -> list[GpuSample]:
    """Parse the headered CSV emitted by the telemetry query."""

    rows = []
    for row in csv.DictReader(line for line in text.splitlines() if line.strip()):
        index = _number(_field(row, "index"))
        if index is None:
            continue
        rows.append(
            GpuSample(
                index=int(index),
                name=_field(row, "name") or "unknown",
                current_sm_mhz=_number(_field(row, "clocks.current.sm", "clocks.current")),
                application_graphics_mhz=_number(_field(row, "clocks.applications.graphics", "clocks.applications")),
                max_sm_mhz=_number(_field(row, "clocks.max.sm", "clocks.max", "clocks.applications.max.sm")),
                power_w=_number(_field(row, "power.draw")),
                utilization_pct=_number(_field(row, "utilization.gpu")),
                memory_mib=_number(_field(row, "memory.used")),
            )
        )
    return rows


def clock_check(
    samples: Iterable[GpuSample],
    expected_mhz: float = 2000,
    *,
    enforce_applications: bool = False,
) -> dict[str, Any]:
    """Check that observed/current or configured maximum clocks do not exceed the cap.

    Idle GPUs may report a current clock below the cap, so a lower current
    value is valid.  The default is a read-only current-clock snapshot suitable
    for a preflight.  Sites that deliberately use an application-clock lock
    can request the stricter application setting check explicitly.
    """

    rows = list(samples)
    violations = []
    unknown = []
    for sample in rows:
        # ``clocks.max.sm`` is the board's physical ceiling, not the operator
        # cap. Prefer an application lock only when explicitly requested,
        # otherwise inspect the current SM clock.
        limit = (
            sample.application_graphics_mhz
            if enforce_applications and sample.application_graphics_mhz is not None
            else sample.current_sm_mhz
            if sample.current_sm_mhz is not None
            else sample.max_sm_mhz
        )
        if limit is None:
            unknown.append(sample.index)
        elif limit > expected_mhz:
            violations.append({"index": sample.index, "observed_mhz": limit, "expected_max_mhz": expected_mhz})
    mode = "applications-clock" if enforce_applications else "observed-current"
    return {
        "expected_max_mhz": expected_mhz,
        "mode": mode,
        "gpus": [sample.as_dict() for sample in rows],
        "unknown_indices": unknown,
        "violations": violations,
        "passed": bool(rows) and not violations and not unknown,
    }
