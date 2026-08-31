"""Narrow integration hooks for the pinned SGLang scheduler.

The engine deliberately does not monkey-patch private SGLang classes at
import time.  A downstream overlay calls these hooks at the request, draft,
target-verify, graph-metadata, and pre-detokenization boundaries.  Keeping the
adapter independent of SGLang's Python types makes the ownership contract
testable in this repository and keeps upgrades fail-closed when a boundary is
renamed.
"""

from __future__ import annotations

import os
import math
from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from engine.q38_gb10.errors import StateError
from engine.q38_gb10.profiles import EngineProfile, load_profile
from engine.q38_gb10.runtime import EngineRuntime
from engine.q38_gb10.state import RetainedLineage, StateHandle


@dataclass(frozen=True)
class HookConfig:
    """Configuration passed by a serving process or a test fixture."""

    profile: str = "a5-production-fp8"
    state_capacity: int = 28
    configured_request_ceiling: int | None = None
    effective_state_slot_capacity: int | None = None
    capacity_source: str = "control-plane"
    capacity_observed: bool = False
    zero_token_id: int = 0
    zero_run_threshold: int = 3


class Q38RuntimeHook:
    """SGLang-neutral callback surface for the Qwen38 downstream overlay.

    Each mutating callback accepts stable request identity, never a compacted
    batch row.  The return values are detached records suitable for copying to
    fixed device metadata buffers.  A graph mismatch raises ``StateError`` so
    the caller can take its eager fallback; it must not replay stale buffers.
    """

    def __init__(self, config: HookConfig | None = None, *, runtime: EngineRuntime | None = None):
        self.config = config or HookConfig()
        if self.config.state_capacity < 1:
            raise ValueError("state_capacity must be positive")
        self.runtime = runtime or EngineRuntime(
            state_capacity=self.config.state_capacity,
            configured_request_ceiling=self.config.configured_request_ceiling,
            effective_state_slot_capacity=self.config.effective_state_slot_capacity,
            capacity_source=self.config.capacity_source,
            capacity_observed=self.config.capacity_observed,
            zero_token_id=self.config.zero_token_id,
            zero_run_threshold=self.config.zero_run_threshold,
        )

    @classmethod
    def from_profile(cls, profile: EngineProfile, *, state_capacity: int | None = None) -> "Q38RuntimeHook":
        capacity = state_capacity if state_capacity is not None else profile.effective_state_slot_capacity
        return cls(
            HookConfig(
                profile=profile.name,
                state_capacity=capacity,
                configured_request_ceiling=profile.max_running_requests,
                effective_state_slot_capacity=capacity,
                capacity_source="profile-configured",
            )
        )

    @classmethod
    def from_environment(cls, *, profile: EngineProfile | None = None) -> "Q38RuntimeHook":
        selected = profile or load_profile(os.environ.get("Q38_PROFILE", "a5-production-fp8"))
        raw_capacity = os.environ.get("Q38_STATE_SLOT_CAPACITY")
        capacity = int(raw_capacity) if raw_capacity else selected.effective_state_slot_capacity
        raw_configured = os.environ.get("Q38_MAX_RUNNING_REQUESTS")
        configured = int(raw_configured) if raw_configured else selected.max_running_requests
        raw_effective = os.environ.get("Q38_EFFECTIVE_STATE_SLOT_CAPACITY")
        effective = int(raw_effective) if raw_effective else selected.effective_state_slot_capacity
        if raw_effective and effective > 0:
            # A measured provider pool is also the upper bound for the
            # request/state coordinator.  Otherwise the hook could admit more
            # persistent lineages than SGLang's Mamba allocator can back.
            capacity = min(max(capacity, 1), effective)
        zero_token_id = int(os.environ.get("Q38_ZERO_TOKEN_ID", "0"))
        zero_run_threshold = int(os.environ.get("Q38_ZERO_RUN_THRESHOLD", "3"))
        return cls(
            HookConfig(
                profile=selected.name,
                state_capacity=capacity,
                configured_request_ceiling=configured,
                effective_state_slot_capacity=effective,
                capacity_source="environment" if raw_effective else "profile-configured",
                capacity_observed=bool(raw_effective),
                zero_token_id=zero_token_id,
                zero_run_threshold=zero_run_threshold,
            )
        )

    def request_start(
        self,
        request_id: str,
        *,
        prefix: Iterable[int] | bytes | str,
        prefix_length: int,
        metadata: Mapping[str, Any] | None = None,
        retained_lineage: RetainedLineage | None = None,
    ) -> StateHandle:
        if retained_lineage is not None:
            return self.runtime.begin_request(
                request_id,
                prefix=prefix,
                prefix_length=prefix_length,
                retained_lineage=retained_lineage,
                metadata=dict(metadata or {}),
            )
        return self.runtime.begin_request(
            request_id,
            prefix=prefix,
            prefix_length=prefix_length,
            metadata=metadata,
        )

    def request_restore(
        self,
        request_id: str,
        *,
        prefix: Iterable[int] | bytes | str,
        prefix_length: int,
        commit_epoch: int,
        state_epoch: int,
    ) -> Mapping[str, Any]:
        state = self.runtime.restore_request(
            request_id,
            prefix=prefix,
            prefix_length=prefix_length,
            commit_epoch=commit_epoch,
            state_epoch=state_epoch,
        )
        return {
            "slot_id": state.handle.slot_id,
            "slot_generation": state.handle.slot_generation,
            "prefix_fingerprint": state.prefix_fingerprint,
            "prefix_length": state.prefix_length,
            "state_epoch": state.state_epoch,
            "commit_epoch": state.commit_epoch,
        }

    def draft_stage(self, request_id: str, proposed_tokens: Iterable[int], *, step: int) -> Mapping[str, Any]:
        self.runtime.stage_draft(request_id, proposed_tokens, step=step)
        return self._state_payload(request_id)

    def target_verify(
        self,
        request_id: str,
        *,
        accepted_length: int,
        resulting_prefix: Iterable[int] | bytes | str | None = None,
        prefix_extension: Iterable[int] | None = None,
        resulting_prefix_length: int | None = None,
        drafted_tokens: int | None = None,
    ) -> Mapping[str, Any]:
        if drafted_tokens is not None:
            if (
                isinstance(drafted_tokens, bool)
                or not isinstance(drafted_tokens, (int, float))
                or not math.isfinite(float(drafted_tokens))
                or float(drafted_tokens) < 0
            ):
                raise StateError("drafted_tokens must be a finite non-negative number")
            if isinstance(accepted_length, bool) or not isinstance(accepted_length, int) or accepted_length < 0 or accepted_length > drafted_tokens:
                raise StateError("accepted_length must be within the provider's drafted token count")
            self.runtime.record_acceptance(
                accepted_tokens=accepted_length,
                drafted_tokens=drafted_tokens,
            )
        self.runtime.verify_and_commit(
            request_id,
            accepted_length=accepted_length,
            prefix=resulting_prefix,
            prefix_extension=prefix_extension,
            prefix_length=resulting_prefix_length,
        )
        return self._state_payload(request_id)

    def graph_publish(self, **metadata: Any) -> Mapping[str, Any]:
        return self._graph_payload(self.runtime.publish_graph_metadata(**metadata))

    def graph_replay(self, *, capture_bucket: int, state_epoch: int, metadata_version: int) -> Mapping[str, Any]:
        return self._graph_payload(self.runtime.replay_graph(
            capture_bucket=capture_bucket,
            state_epoch=state_epoch,
            metadata_version=metadata_version,
        ))

    def compacted_row_map(self, request_ids: Iterable[str]) -> Mapping[str, Any]:
        """Expose the stable request-to-slot map after scheduler compaction."""

        ids = tuple(str(request_id) for request_id in request_ids)
        slots = self.runtime.compacted_row_map(ids)
        return {"request_ids": list(ids), "slot_ids": list(slots)}

    def raw_token_ids(
        self,
        request_id: str,
        token_ids: Iterable[int],
        *,
        metadata: Mapping[str, Any] | None = None,
        generated_only: bool = True,
        prompt_length: int = 0,
    ) -> Mapping[str, Any]:
        observation = self.runtime.observe_raw_tokens(
            request_id,
            token_ids,
            metadata=dict(metadata or {}),
            generated_only=generated_only,
            prompt_length=prompt_length,
        )
        return {
            "request_id": observation.request_id,
            "token_ids": list(observation.token_ids),
            "zero_positions": list(observation.zero_positions),
            "zero_run_lengths": list(observation.zero_run_lengths),
            "anomaly_positions": list(observation.anomaly_positions),
            "corrupted": observation.corrupted,
            "first_zero_index": observation.first_zero_index,
            "first_anomaly_index": observation.first_anomaly_index,
        }

    def request_complete(self, request_id: str, *, retain_lineage: bool = True) -> RetainedLineage | None:
        return self.runtime.complete(request_id, retain_lineage=retain_lineage)

    def request_abort(self, request_id: str, *, reason: str = "abort") -> None:
        self.runtime.abort(request_id, reason=reason)

    def request_drain(self, request_id: str) -> None:
        self.runtime.drain(request_id)

    def cache_event(self, kind: str, *, hit_tokens: int, prompt_tokens: int) -> None:
        self.runtime.record_cache(kind, hit_tokens=hit_tokens, prompt_tokens=prompt_tokens)

    def timing_event(self, **values: Any) -> None:
        self.runtime.record_timing(**values)

    def gpu_event(self, **values: Any) -> None:
        self.runtime.record_gpu_sample(**values)

    def capacity_event(
        self,
        *,
        configured_request_ceiling: int,
        effective_state_slot_capacity: int,
        source: str = "provider-startup",
    ) -> None:
        """Publish paired-provider capacity evidence at the adapter boundary."""

        self.runtime.record_capacity(
            configured_request_ceiling=configured_request_ceiling,
            effective_state_slot_capacity=effective_state_slot_capacity,
            source=source,
        )

    def snapshot(self) -> dict[str, Any]:
        return self.runtime.snapshot()

    def metrics_text(self) -> str:
        """Return Prometheus text for the host server's metrics endpoint."""

        return self.runtime.metrics.prometheus_text()

    def _handle(self, request_id: str) -> StateHandle:
        try:
            return self.runtime.handle_for(request_id)
        except KeyError as exc:
            raise StateError(f"request is not active: {request_id}") from exc

    def _state_payload(self, request_id: str) -> Mapping[str, Any]:
        state = self.runtime.state.snapshot(self._handle(request_id))
        return {
            "request_id": request_id,
            "slot_id": state.handle.slot_id,
            "slot_generation": state.handle.slot_generation,
            "lifecycle": state.lifecycle.value,
            "prefix_fingerprint": state.prefix_fingerprint,
            "prefix_length": state.prefix_length,
            "verified_length": state.verified_length,
            "commit_epoch": state.commit_epoch,
            "state_epoch": state.state_epoch,
        }

    @staticmethod
    def _graph_payload(metadata: Any) -> dict[str, Any]:
        payload = dict(metadata.__dict__)
        # Presence bookkeeping is host-side validation state, not a device
        # buffer and not part of the SGLang callback contract.
        payload.pop("provided_fields", None)
        return payload


def attach_runtime_hook(owner: Any, hook: Q38RuntimeHook) -> Q38RuntimeHook:
    """Attach a hook explicitly to a scheduler/tokenizer-manager owner.

    This function only sets a namespaced attribute; it never alters methods or
    imports private SGLang modules.  The downstream patch calls the hook at
    known boundaries and should fail its startup self-check if that callback
    wiring is absent.
    """

    setattr(owner, "_q38_runtime_hook", hook)
    return hook
