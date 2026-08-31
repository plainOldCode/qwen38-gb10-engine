"""Composition layer connecting state, graph metadata, canary and metrics."""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping

from .canary import RawTokenCanary, TokenObservation
from .errors import StateError
from .evidence import Metrics, observation_payload
from .graph import GraphMetadata, GraphMetadataStore
from .state import Lifecycle, RequestStateCoordinator, RetainedLineage, StateHandle


class EngineRuntime:
    """CPU-side safety adapter for the SGLang scheduler integration.

    SGLang remains responsible for tensors and scheduling. This adapter makes
    ownership decisions explicit at the boundary where a scheduler row can be
    compacted or a raw token can be observed.
    """

    def __init__(
        self,
        *,
        state_capacity: int,
        configured_request_ceiling: int | None = None,
        effective_state_slot_capacity: int | None = None,
        capacity_source: str = "control-plane",
        capacity_observed: bool = False,
        zero_token_id: int = 0,
        zero_run_threshold: int = 3,
    ):
        if (
            isinstance(state_capacity, bool)
            or not isinstance(state_capacity, int)
            or state_capacity < 1
        ):
            raise ValueError("state_capacity must be a positive integer")
        self.state = RequestStateCoordinator(state_capacity)
        self.graph = GraphMetadataStore()
        self.metrics = Metrics()
        self.canary = RawTokenCanary(
            zero_token_id=zero_token_id,
            zero_run_threshold=zero_run_threshold,
            on_detection=self._on_token_detection,
        )
        self._handles: dict[str, StateHandle] = {}
        configured = configured_request_ceiling if configured_request_ceiling is not None else state_capacity
        effective = effective_state_slot_capacity if effective_state_slot_capacity is not None else state_capacity
        self._capacity_source = str(capacity_source or "control-plane")
        self._capacity_observed = bool(capacity_observed)
        self._set_capacity_metrics(
            configured_request_ceiling=configured,
            effective_state_slot_capacity=effective,
            observed=self._capacity_observed,
        )

    @staticmethod
    def _validate_capacity(value: int, *, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise StateError(f"{name} must be a positive integer")
        return value

    def _set_capacity_metrics(
        self,
        *,
        configured_request_ceiling: int,
        effective_state_slot_capacity: int,
        observed: bool,
    ) -> None:
        configured = self._validate_capacity(configured_request_ceiling, name="configured_request_ceiling")
        effective = self._validate_capacity(effective_state_slot_capacity, name="effective_state_slot_capacity")
        if effective > configured:
            raise StateError("effective_state_slot_capacity cannot exceed configured_request_ceiling")
        self.metrics.set("configured_request_ceiling", configured)
        self.metrics.set("effective_state_slot_capacity", effective)
        # Keep the old name for dashboards created before the explicit
        # configured/effective split.  It represents the control-plane pool,
        # not a claim about the provider's allocator.
        self.metrics.set("state_slot_capacity", self.state.capacity)
        self.metrics.set("capacity_observed", 1 if observed else 0)

    def record_capacity(
        self,
        *,
        configured_request_ceiling: int,
        effective_state_slot_capacity: int,
        source: str = "provider-startup",
    ) -> None:
        """Record a measured paired-provider capacity decision.

        The state coordinator is deliberately not resized here: changing a
        live slot pool would invalidate handles.  Operators should publish
        this observation before admitting requests (or construct the hook
        with the measured capacity), while this method keeps the evidence and
        metrics unambiguous if the provider reports it after startup.
        """

        self._capacity_source = str(source or "provider-startup")
        self._capacity_observed = True
        self._set_capacity_metrics(
            configured_request_ceiling=configured_request_ceiling,
            effective_state_slot_capacity=effective_state_slot_capacity,
            observed=True,
        )

    def begin_request(
        self,
        request_id: str,
        *,
        prefix: Iterable[int] | bytes | str,
        prefix_length: int,
        metadata: Mapping[str, Any] | None = None,
        retained_lineage: RetainedLineage | None = None,
    ) -> StateHandle:
        handle = self.state.acquire(
            request_id,
            prefix=prefix,
            prefix_length=prefix_length,
            retained_lineage=retained_lineage,
            metadata=dict(metadata or {}),
        )
        self._handles[request_id] = handle
        self._update_slot_gauge()
        return handle

    def restore_request(
        self,
        request_id: str,
        *,
        prefix: Iterable[int] | bytes | str,
        prefix_length: int,
        commit_epoch: int,
        state_epoch: int,
    ) -> Any:
        """Validate a restored lineage through the public adapter boundary."""

        return self.state.restore(
            self._handle(request_id),
            prefix=prefix,
            prefix_length=prefix_length,
            commit_epoch=commit_epoch,
            state_epoch=state_epoch,
        )

    def handle_for(self, request_id: str) -> StateHandle:
        """Return the stable handle for an integration callback."""

        return self._handle(request_id)

    def stage_draft(self, request_id: str, proposed_tokens: Iterable[int], *, step: int) -> None:
        self.state.stage_draft(self._handle(request_id), proposed_tokens, step=step)
        self._update_slot_gauge()

    def verify_and_commit(
        self,
        request_id: str,
        *,
        accepted_length: int,
        prefix: Iterable[int] | bytes | str | None = None,
        prefix_extension: Iterable[int] | None = None,
        prefix_length: int | None = None,
    ) -> None:
        handle = self._handle(request_id)
        self.state.verify_target(handle, accepted_length=accepted_length)
        if accepted_length == 0:
            # A rejected draft must never become a cache lineage.  The target
            # path remains active and can publish its own next token.
            self.state.reject_draft(handle)
            self._update_slot_gauge()
            return
        self.state.commit(
            handle,
            prefix=prefix,
            prefix_extension=prefix_extension,
            prefix_length=prefix_length,
        )
        self.metrics.inc("speculative_commits")
        self._update_slot_gauge()

    def observe_raw_tokens(
        self,
        request_id: str,
        token_ids: Iterable[int],
        *,
        metadata: dict[str, Any] | None = None,
        generated_only: bool = True,
        prompt_length: int = 0,
    ) -> TokenObservation:
        observation = self.canary.observe(
            request_id,
            token_ids,
            metadata=metadata,
            generated_only=generated_only,
            prompt_length=prompt_length,
        )
        if observation.has_zero_token:
            self.metrics.inc("raw_token_zero_observations")
        if observation.corrupted:
            self.metrics.inc("raw_token_zero_detections")
        return observation

    def record_acceptance(
        self,
        *,
        accepted_tokens: float,
        drafted_tokens: float,
        position: int | None = None,
        batch_size: int | None = None,
    ) -> None:
        """Record NEXTN acceptance without coupling to SGLang log formats."""

        for name, value in (("accepted_tokens", accepted_tokens), ("drafted_tokens", drafted_tokens)):
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise StateError(f"{name} must be a finite number")
        accepted = float(accepted_tokens)
        drafted = float(drafted_tokens)
        if accepted < 0 or drafted < 0 or accepted > drafted:
            raise StateError("accepted_tokens must be within drafted_tokens")
        self.metrics.inc("speculative_drafted_tokens", drafted)
        self.metrics.inc("speculative_accepted_tokens", accepted)
        self.metrics.observe("speculative_drafted_tokens_exact", drafted)
        self.metrics.observe("speculative_accepted_tokens_exact", accepted)
        if drafted:
            self.metrics.observe("speculative_acceptance_rate", accepted / drafted)
        if position is not None:
            if isinstance(position, bool) or not isinstance(position, int) or position < 0:
                raise StateError("position must be a non-negative integer")
            self.metrics.observe(f"speculative_acceptance_position_{position}", accepted / drafted if drafted else 0.0)
        if batch_size is not None:
            if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
                raise StateError("batch_size must be a positive integer")
            self.metrics.set("speculative_last_batch_size", batch_size)

    def record_cache(
        self,
        kind: str,
        *,
        hit_tokens: int,
        prompt_tokens: int,
    ) -> None:
        """Record KV/GDN cache hits with separate counters and denominators."""

        normalized = str(kind).lower().replace("-", "_")
        if normalized not in {"kv", "gdn", "prefix"}:
            raise StateError("cache kind must be kv, gdn, or prefix")
        if hit_tokens < 0 or prompt_tokens < 0 or hit_tokens > prompt_tokens:
            raise StateError("cache hit tokens must be within prompt tokens")
        self.metrics.inc(f"cache_{normalized}_hit_tokens", hit_tokens)
        self.metrics.inc(f"cache_{normalized}_prompt_tokens", prompt_tokens)
        hit_total = float(self.metrics.counters.get(f"cache_{normalized}_hit_tokens", 0))
        prompt_total = float(self.metrics.counters.get(f"cache_{normalized}_prompt_tokens", 0))
        self.metrics.set(f"cache_{normalized}_hit_ratio", hit_total / prompt_total if prompt_total else 0.0)

    def record_timing(
        self,
        *,
        ttft_s: float | None = None,
        inter_token_latency_s: float | None = None,
        prompt_tok_s: float | None = None,
        queue_time_s: float | None = None,
        error: bool = False,
    ) -> None:
        """Publish request timing samples and an explicit error counter."""

        for name, value in (
            ("ttft_s", ttft_s),
            ("inter_token_latency_s", inter_token_latency_s),
            ("prompt_tok_s", prompt_tok_s),
            ("queue_time_s", queue_time_s),
        ):
            if value is not None:
                if value < 0 or not math.isfinite(float(value)):
                    raise StateError(f"{name} must be finite and non-negative")
                self.metrics.observe(name, value)
        if error:
            self.metrics.inc("request_errors")

    def record_gpu_sample(
        self,
        *,
        node: str,
        clock_mhz: float,
        utilization_pct: float | None = None,
        memory_mib: float | None = None,
        power_w: float | None = None,
    ) -> None:
        """Store per-node GPU telemetry in a stable, artifact-friendly shape."""

        if not node:
            raise StateError("node must not be empty")
        if clock_mhz < 0 or not math.isfinite(float(clock_mhz)):
            raise StateError("clock_mhz must be finite and non-negative")
        for name, value, upper in (
            ("utilization_pct", utilization_pct, 100.0),
            ("memory_mib", memory_mib, None),
            ("power_w", power_w, None),
        ):
            if value is None:
                continue
            if not math.isfinite(float(value)) or value < 0 or (upper is not None and value > upper):
                raise StateError(f"{name} must be finite and non-negative" + (" and <= 100" if upper else ""))
        prefix = f"gpu_{str(node)}_"
        self.metrics.set(prefix + "clock_mhz", clock_mhz)
        for suffix, value in (
            ("utilization_pct", utilization_pct),
            ("memory_mib", memory_mib),
            ("power_w", power_w),
        ):
            if value is not None:
                self.metrics.set(prefix + suffix, value)

    def publish_graph_metadata(self, **kwargs: Any) -> GraphMetadata:
        metadata = self.graph.publish(**kwargs)
        self.metrics.set("graph_metadata_version", metadata.metadata_version)
        return metadata

    def compacted_row_map(self, request_ids: Iterable[str]) -> tuple[int, ...]:
        """Resolve compacted scheduler rows to stable state-slot owners.

        This is deliberately a read-only map.  Reordering rows changes only
        the returned tuple; it never moves or reuses the underlying recurrent
        state, so a stale row cannot write into another request's lineage.
        """

        ids = tuple(str(request_id) for request_id in request_ids)
        if len(set(ids)) != len(ids):
            raise StateError("compacted request IDs must be unique")
        slots: list[int] = []
        for request_id in ids:
            slots.append(self._handle(request_id).slot_id)
        self.metrics.set("compacted_batch_size", len(slots))
        return tuple(slots)

    def replay_graph(self, *, capture_bucket: int, state_epoch: int, metadata_version: int) -> GraphMetadata:
        try:
            return self.graph.check_replay(
                capture_bucket=capture_bucket,
                expected_state_epoch=state_epoch,
                metadata_version=metadata_version,
            )
        except StateError:
            self.metrics.inc("graph_metadata_mismatches")
            self.metrics.inc("eager_fallbacks")
            raise

    def complete(self, request_id: str, *, retain_lineage: bool = True) -> RetainedLineage | None:
        handle = self._handle(request_id)
        current = self.state.snapshot(handle)
        if current.lifecycle in {Lifecycle.INVALID, Lifecycle.QUARANTINED}:
            raise StateError("quarantined or invalid request must be drained explicitly")
        lineage = self.state.release(handle, retain_lineage=retain_lineage)
        self._handles.pop(request_id, None)
        self.canary.reset(request_id)
        self._update_slot_gauge()
        return lineage

    def abort(self, request_id: str, *, reason: str = "abort") -> None:
        handle = self._handle(request_id)
        self.state.invalidate(handle, reason=reason)
        self.canary.reset(request_id)
        self._update_slot_gauge()

    def drain(self, request_id: str) -> None:
        """Release an invalid/quarantined slot after operator evidence capture."""

        handle = self._handle(request_id)
        current = self.state.snapshot(handle)
        if current.lifecycle not in {Lifecycle.INVALID, Lifecycle.QUARANTINED}:
            raise StateError("drain is reserved for invalid or quarantined requests")
        self.state.release(handle, retain_lineage=False)
        self._handles.pop(request_id, None)
        self.canary.reset(request_id)
        self._update_slot_gauge()

    def snapshot(self) -> dict[str, Any]:
        observations = self.canary.observations()
        first_divergence = next((observation for observation in observations if observation.corrupted), None)
        current_graph = self.graph.current()
        return {
            "state": {"occupancy": self.state.occupancy(), "metrics": self.state.metrics()},
            "capacity": {
                "configured_request_ceiling": self.metrics.gauges.get("configured_request_ceiling"),
                "effective_state_slot_capacity": self.metrics.gauges.get("effective_state_slot_capacity"),
                "state_slot_capacity": self.metrics.gauges.get("state_slot_capacity"),
                "observed": self._capacity_observed,
                "source": self._capacity_source,
            },
            # ``provided_fields`` is host-side validation bookkeeping and may
            # be a frozenset; expose only the JSON-safe device payload.
            "graph": {"current": current_graph.device_payload() if current_graph else None, "fallbacks": self.graph.fallback_count()},
            "metrics": self.metrics.snapshot(),
            "canary": {
                "detections": self.canary.detections,
                "zero_observations": self.canary.zero_observations,
                "affected_requests": sorted(self.canary.affected_requests),
                "first_divergence": observation_payload(first_divergence) if first_divergence else None,
                "observations": len(observations),
            },
        }

    def _handle(self, request_id: str) -> StateHandle:
        try:
            return self._handles[request_id]
        except KeyError as exc:
            raise StateError(f"request is not active: {request_id}") from exc

    def _on_token_detection(self, observation: TokenObservation) -> None:
        handle = self._handles.get(observation.request_id)
        if handle is None:
            return
        try:
            self.state.quarantine(handle, reason="raw-token-bang-loop")
            self.metrics.inc("quarantined_lineages")
            self._update_slot_gauge()
        except StateError:
            # The canary must not hide the original observation if an abort
            # raced with the callback; evidence remains authoritative.
            self.metrics.inc("canary_quarantine_races")

    def _update_slot_gauge(self) -> None:
        occupancy = self.state.occupancy()
        self.metrics.set("state_slots_used", self.state.capacity - occupancy[Lifecycle.FREE.value])
        for lifecycle, count in occupancy.items():
            self.metrics.set(f"state_slots_{lifecycle}", count)
        for name, value in self.state.metrics().items():
            self.metrics.set_counter(f"state_{name}", value)
