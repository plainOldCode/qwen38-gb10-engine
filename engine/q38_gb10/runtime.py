"""Composition layer connecting state, graph metadata, canary and metrics."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Iterable

from .canary import RawTokenCanary, TokenObservation
from .errors import StateError
from .evidence import Metrics
from .graph import GraphMetadata, GraphMetadataStore
from .state import Lifecycle, RequestStateCoordinator, StateHandle


class EngineRuntime:
    """CPU-side safety adapter for the SGLang scheduler integration.

    SGLang remains responsible for tensors and scheduling. This adapter makes
    ownership decisions explicit at the boundary where a scheduler row can be
    compacted or a raw token can be observed.
    """

    def __init__(self, *, state_capacity: int, zero_token_id: int = 0):
        self.state = RequestStateCoordinator(state_capacity)
        self.graph = GraphMetadataStore()
        self.metrics = Metrics()
        self.canary = RawTokenCanary(zero_token_id=zero_token_id, on_detection=self._on_token_detection)
        self._handles: dict[str, StateHandle] = {}
        self.metrics.set("state_slot_capacity", state_capacity)

    def begin_request(self, request_id: str, *, prefix: str, prefix_length: int) -> StateHandle:
        handle = self.state.acquire(request_id, prefix=prefix, prefix_length=prefix_length)
        self._handles[request_id] = handle
        self._update_slot_gauge()
        return handle

    def stage_draft(self, request_id: str, proposed_tokens: Iterable[int], *, step: int) -> None:
        self.state.stage_draft(self._handle(request_id), proposed_tokens, step=step)
        self._update_slot_gauge()

    def verify_and_commit(
        self,
        request_id: str,
        *,
        accepted_length: int,
        prefix: Iterable[int] | bytes | str,
        prefix_length: int | None = None,
    ) -> None:
        handle = self._handle(request_id)
        self.state.verify_target(handle, accepted_length=accepted_length)
        self.state.commit(handle, prefix=prefix, prefix_length=prefix_length)
        self.metrics.inc("speculative_commits")
        self._update_slot_gauge()

    def observe_raw_tokens(self, request_id: str, token_ids: Iterable[int], *, metadata: dict[str, Any] | None = None) -> TokenObservation:
        observation = self.canary.observe(request_id, token_ids, metadata=metadata)
        if observation.corrupted:
            self.metrics.inc("raw_token_zero_detections")
        return observation

    def publish_graph_metadata(self, **kwargs: Any) -> GraphMetadata:
        metadata = self.graph.publish(**kwargs)
        self.metrics.set("graph_metadata_version", metadata.metadata_version)
        return metadata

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

    def complete(self, request_id: str, *, retain_lineage: bool = True) -> None:
        handle = self._handle(request_id)
        current = self.state.snapshot(handle)
        if current.lifecycle in {Lifecycle.INVALID, Lifecycle.QUARANTINED}:
            raise StateError("quarantined or invalid request must be drained explicitly")
        self.state.release(handle, retain_lineage=retain_lineage)
        self._handles.pop(request_id, None)
        self._update_slot_gauge()

    def abort(self, request_id: str, *, reason: str = "abort") -> None:
        handle = self._handle(request_id)
        self.state.invalidate(handle, reason=reason)
        self._update_slot_gauge()

    def drain(self, request_id: str) -> None:
        """Release an invalid/quarantined slot after operator evidence capture."""

        handle = self._handle(request_id)
        current = self.state.snapshot(handle)
        if current.lifecycle not in {Lifecycle.INVALID, Lifecycle.QUARANTINED}:
            raise StateError("drain is reserved for invalid or quarantined requests")
        self.state.release(handle, retain_lineage=False)
        self._handles.pop(request_id, None)
        self._update_slot_gauge()

    def snapshot(self) -> dict[str, Any]:
        return {
            "state": {"occupancy": self.state.occupancy(), "metrics": self.state.metrics()},
            "graph": {"current": asdict(self.graph.current()) if self.graph.current() else None, "fallbacks": self.graph.fallback_count()},
            "metrics": self.metrics.snapshot(),
            "canary": {"detections": self.canary.detections, "affected_requests": sorted(self.canary.affected_requests)},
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
            self.state.quarantine(handle, reason="raw-token-zero")
            self._update_slot_gauge()
        except StateError:
            # The canary must not hide the original observation if an abort
            # raced with the callback; evidence remains authoritative.
            self.metrics.inc("canary_quarantine_races")

    def _update_slot_gauge(self) -> None:
        occupancy = self.state.occupancy()
        self.metrics.set("state_slots_used", self.state.capacity - occupancy[Lifecycle.FREE.value])
