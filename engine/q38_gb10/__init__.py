"""Correctness-first Qwen3.8 Flash runtime controls for two GB10 nodes.

The package deliberately stays outside SGLang's import path.  It owns the
operator contract (profiles, provenance, lifecycle and evidence) while the
pinned SGLang image owns model execution.
"""

from .profiles import EngineProfile, load_profile, resolve_profile
from .runtime import EngineRuntime
from .state import RequestStateCoordinator
from .capacity import CapacityObservation, paired_capacity_report

__all__ = [
    "EngineProfile",
    "EngineRuntime",
    "RequestStateCoordinator",
    "CapacityObservation",
    "paired_capacity_report",
    "load_profile",
    "resolve_profile",
]

__version__ = "0.1.0"
