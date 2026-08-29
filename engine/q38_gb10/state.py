"""Transactional ownership for target/draft recurrent state.

SGLang may compact a live batch row between decode steps.  A compacted row is
not an owner identity, so this coordinator gives every request a stable slot
and generation.  The implementation is intentionally small and CPU-only; the
runtime adapter can mirror these records into device metadata buffers.
"""

from __future__ import annotations

import hashlib
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable

from .errors import StateError


class Lifecycle(str, Enum):
    FREE = "free"
    ACTIVE = "active"
    STAGED = "staged"
    COMMITTED = "committed"
    QUARANTINED = "quarantined"
    INVALID = "invalid"


def prefix_fingerprint(tokens: Iterable[int] | bytes | str) -> str:
    """Return a stable, non-secret prefix identity for cache lineage."""

    if isinstance(tokens, str):
        payload = tokens.encode("utf-8")
    elif isinstance(tokens, bytes):
        payload = tokens
    else:
        normalized: list[str] = []
        for token in tokens:
            if isinstance(token, bool) or not isinstance(token, int) or token < 0:
                raise StateError("prefix token IDs must be non-negative integers")
            normalized.append(str(token))
        payload = ",".join(normalized).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class StateHandle:
    request_id: str
    slot_id: int
    slot_generation: int


@dataclass
class RequestState:
    handle: StateHandle
    prefix_fingerprint: str
    prefix_length: int
    target_lineage: str | None = None
    draft_lineage: str | None = None
    speculative_step: int = 0
    proposed_tokens: tuple[int, ...] = ()
    verified_length: int = 0
    commit_epoch: int = 0
    lifecycle: Lifecycle = Lifecycle.ACTIVE
    state_epoch: int = 0
    quarantine_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RetainedLineage:
    request_id: str
    prefix_fingerprint: str
    prefix_length: int
    target_lineage: str | None
    draft_lineage: str | None
    commit_epoch: int
    state_epoch: int
    quarantined: bool = False


class RequestStateCoordinator:
    """Thread-safe request-to-slot state machine.

    The coordinator does not perform GPU copies.  It supplies the ownership
    and epoch checks that must surround those copies.  Callers must pass the
    returned :class:`StateHandle` to every mutating operation; a stale compacted
    row can therefore never update a newly acquired slot by accident.
    """

    def __init__(self, capacity: int):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._slots: list[RequestState | None] = [None] * capacity
        self._generations = [0] * capacity
        self._by_request: dict[str, StateHandle] = {}
        self._lineages: dict[str, RetainedLineage] = {}
        self._quarantined: dict[str, str] = {}
        self._metrics = {
            "acquires": 0,
            "restores": 0,
            "commits": 0,
            "draft_rejections": 0,
            "releases": 0,
            "invalidations": 0,
            "quarantines": 0,
            "generation_mismatches": 0,
            "lineage_mismatches": 0,
        }
        self._lock = threading.RLock()

    def _state(self, handle: StateHandle) -> RequestState:
        if handle.slot_id < 0 or handle.slot_id >= self.capacity:
            self._metrics["generation_mismatches"] += 1
            raise StateError(f"invalid state slot {handle.slot_id}")
        state = self._slots[handle.slot_id]
        if (
            state is None
            or state.handle.request_id != handle.request_id
            or state.handle.slot_generation != handle.slot_generation
        ):
            self._metrics["generation_mismatches"] += 1
            raise StateError(
                f"stale state handle request={handle.request_id!r} slot={handle.slot_id} "
                f"generation={handle.slot_generation}"
            )
        return state

    def acquire(
        self,
        request_id: str,
        *,
        prefix: Iterable[int] | bytes | str,
        prefix_length: int,
        retained_lineage: RetainedLineage | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> StateHandle:
        """Acquire a free slot, rejecting duplicate ownership."""

        if not request_id:
            raise StateError("request_id must not be empty")
        if isinstance(prefix_length, bool) or not isinstance(prefix_length, int) or prefix_length < 0:
            raise StateError("prefix_length must not be negative")
        with self._lock:
            if request_id in self._by_request:
                raise StateError(f"request already owns a slot: {request_id}")
            fingerprint = prefix_fingerprint(prefix)
            if fingerprint in self._quarantined:
                raise StateError(f"prefix lineage is quarantined: {fingerprint}")
            if retained_lineage is not None:
                stored_lineage = self._lineages.get(fingerprint)
                if (
                    retained_lineage.quarantined
                    or retained_lineage.prefix_fingerprint != fingerprint
                    or retained_lineage.prefix_length != prefix_length
                    or stored_lineage is None
                    # A caller may hold a syntactically valid but stale or
                    # forged RetainedLineage object.  Compare the complete
                    # immutable record, not only its prefix fields, before
                    # restoring target/draft state into a new slot.
                    or retained_lineage != stored_lineage
                ):
                    self._metrics["lineage_mismatches"] += 1
                    raise StateError("retained lineage does not match the requested prefix")
            try:
                slot_id = next(index for index, state in enumerate(self._slots) if state is None)
            except StopIteration as exc:
                raise StateError("state-slot capacity exhausted") from exc
            self._generations[slot_id] += 1
            handle = StateHandle(request_id, slot_id, self._generations[slot_id])
            state = RequestState(
                handle=handle,
                prefix_fingerprint=fingerprint,
                prefix_length=prefix_length,
                target_lineage=(retained_lineage.target_lineage if retained_lineage else None)
                or f"target:{request_id}:{handle.slot_generation}",
                draft_lineage=(retained_lineage.draft_lineage if retained_lineage else None)
                or f"draft:{request_id}:{handle.slot_generation}",
                commit_epoch=retained_lineage.commit_epoch if retained_lineage else 0,
                state_epoch=retained_lineage.state_epoch if retained_lineage else 0,
                lifecycle=Lifecycle.COMMITTED if retained_lineage else Lifecycle.ACTIVE,
                metadata=dict(metadata or {}),
            )
            self._slots[slot_id] = state
            self._by_request[request_id] = handle
            self._metrics["acquires"] += 1
            return handle

    def restore(
        self,
        handle: StateHandle,
        *,
        prefix: Iterable[int] | bytes | str,
        prefix_length: int,
        commit_epoch: int,
        state_epoch: int,
    ) -> RequestState:
        """Validate a retained prefix before using it in a fresh request."""

        with self._lock:
            state = self._state(handle)
            expected = prefix_fingerprint(prefix)
            if (
                expected != state.prefix_fingerprint
                or prefix_length != state.prefix_length
                or commit_epoch != state.commit_epoch
                or state_epoch != state.state_epoch
                or expected in self._quarantined
            ):
                self._metrics["lineage_mismatches"] += 1
                state.lifecycle = Lifecycle.INVALID
                raise StateError("prefix/state epoch does not match the owned lineage")
            if state.lifecycle not in {Lifecycle.ACTIVE, Lifecycle.COMMITTED}:
                raise StateError(f"cannot restore state in lifecycle {state.lifecycle.value}")
            state.lifecycle = Lifecycle.ACTIVE
            self._metrics["restores"] += 1
            return self.snapshot(handle)

    def stage_draft(self, handle: StateHandle, proposed_tokens: Iterable[int], *, step: int) -> RequestState:
        with self._lock:
            state = self._state(handle)
            if state.lifecycle != Lifecycle.ACTIVE:
                raise StateError(f"draft stage requires active state, got {state.lifecycle.value}")
            tokens_list = []
            for token in proposed_tokens:
                if isinstance(token, bool) or not isinstance(token, int) or token < 0:
                    raise StateError("draft token IDs must be non-negative integers")
                tokens_list.append(int(token))
            tokens = tuple(tokens_list)
            if not tokens:
                raise StateError("draft proposal must contain at least one token")
            if isinstance(step, bool) or not isinstance(step, int) or step < 1:
                raise StateError("speculative step must be positive")
            state.proposed_tokens = tokens
            state.speculative_step = step
            state.verified_length = 0
            state.state_epoch += 1
            state.lifecycle = Lifecycle.STAGED
            return self.snapshot(handle)

    def verify_target(self, handle: StateHandle, *, accepted_length: int) -> RequestState:
        with self._lock:
            state = self._state(handle)
            if state.lifecycle != Lifecycle.STAGED:
                raise StateError(f"target verify requires staged state, got {state.lifecycle.value}")
            if isinstance(accepted_length, bool) or not isinstance(accepted_length, int) or accepted_length < 0 or accepted_length > len(state.proposed_tokens):
                raise StateError("accepted_length is outside the staged proposal")
            state.verified_length = accepted_length
            state.state_epoch += 1
            return self.snapshot(handle)

    def reject_draft(self, handle: StateHandle) -> RequestState:
        """Discard a fully rejected NEXTN proposal without publishing it.

        Zero accepted draft tokens are a valid speculative outcome.  They must
        return the request to the active target lineage, rather than being
        treated as a committed cache entry or raising an avoidable runtime
        error.
        """

        with self._lock:
            state = self._state(handle)
            if state.lifecycle != Lifecycle.STAGED:
                raise StateError(f"draft rejection requires staged state, got {state.lifecycle.value}")
            if state.verified_length != 0:
                raise StateError("draft rejection is only valid when no proposed token was accepted")
            state.proposed_tokens = ()
            state.speculative_step = 0
            state.state_epoch += 1
            state.lifecycle = Lifecycle.ACTIVE
            self._metrics["draft_rejections"] += 1
            return self.snapshot(handle)

    def commit(
        self,
        handle: StateHandle,
        *,
        prefix_length: int | None = None,
        prefix: Iterable[int] | bytes | str | None = None,
        new_prefix_fingerprint: str | None = None,
    ) -> RequestState:
        """Atomically publish only the target-verified prefix."""

        with self._lock:
            state = self._state(handle)
            if state.lifecycle != Lifecycle.STAGED:
                raise StateError(f"commit requires staged state, got {state.lifecycle.value}")
            if state.verified_length < 1:
                raise StateError("zero-length or unverified draft cannot be committed")
            if prefix is None and new_prefix_fingerprint is None:
                raise StateError("commit requires the resulting prefix for exact lineage identity")
            if prefix is not None:
                next_fingerprint = prefix_fingerprint(prefix)
            else:
                next_fingerprint = str(new_prefix_fingerprint)
                if len(next_fingerprint) != 64 or any(character not in "0123456789abcdef" for character in next_fingerprint):
                    raise StateError("new_prefix_fingerprint must be a lowercase SHA-256 hex digest")
            expected_prefix_length = state.prefix_length + state.verified_length
            if prefix_length is not None and (isinstance(prefix_length, bool) or not isinstance(prefix_length, int) or prefix_length != expected_prefix_length):
                raise StateError(
                    f"resulting prefix length {prefix_length} does not equal "
                    f"verified extension {expected_prefix_length}"
                )
            state.prefix_length = prefix_length if prefix_length is not None else expected_prefix_length
            state.prefix_fingerprint = next_fingerprint
            state.proposed_tokens = state.proposed_tokens[: state.verified_length]
            state.commit_epoch += 1
            state.state_epoch += 1
            state.lifecycle = Lifecycle.COMMITTED
            self._metrics["commits"] += 1
            return self.snapshot(handle)

    def release(self, handle: StateHandle, *, retain_lineage: bool = True) -> RetainedLineage | None:
        with self._lock:
            state = self._state(handle)
            if state.lifecycle in {Lifecycle.INVALID, Lifecycle.QUARANTINED}:
                retain_lineage = False
            if state.lifecycle == Lifecycle.STAGED:
                # Never expose unverified draft state as a cache hit.
                retain_lineage = False
            if state.lifecycle != Lifecycle.COMMITTED:
                # An active request has not completed a target commit yet.
                retain_lineage = False
            lineage = None
            if retain_lineage:
                lineage = RetainedLineage(
                    request_id=state.handle.request_id,
                    prefix_fingerprint=state.prefix_fingerprint,
                    prefix_length=state.prefix_length,
                    target_lineage=state.target_lineage,
                    draft_lineage=state.draft_lineage,
                    commit_epoch=state.commit_epoch,
                    state_epoch=state.state_epoch,
                )
                self._lineages[state.prefix_fingerprint] = lineage
            self._slots[state.handle.slot_id] = None
            self._by_request.pop(state.handle.request_id, None)
            self._metrics["releases"] += 1
            return lineage

    def invalidate(self, handle: StateHandle, *, reason: str) -> RequestState:
        with self._lock:
            state = self._state(handle)
            state.proposed_tokens = ()
            state.verified_length = 0
            state.state_epoch += 1
            state.lifecycle = Lifecycle.INVALID
            state.quarantine_reason = reason
            self._metrics["invalidations"] += 1
            return self.snapshot(handle)

    def quarantine(self, handle: StateHandle, *, reason: str) -> RequestState:
        with self._lock:
            state = self._state(handle)
            self._quarantined[state.prefix_fingerprint] = reason
            state.proposed_tokens = ()
            state.verified_length = 0
            state.state_epoch += 1
            state.lifecycle = Lifecycle.QUARANTINED
            state.quarantine_reason = reason
            self._metrics["quarantines"] += 1
            return self.snapshot(handle)

    def snapshot(self, handle: StateHandle) -> RequestState:
        """Return a detached copy suitable for device-metadata publication."""
        with self._lock:
            state = self._state(handle)
            return RequestState(
                handle=state.handle,
                prefix_fingerprint=state.prefix_fingerprint,
                prefix_length=state.prefix_length,
                target_lineage=state.target_lineage,
                draft_lineage=state.draft_lineage,
                speculative_step=state.speculative_step,
                proposed_tokens=tuple(state.proposed_tokens),
                verified_length=state.verified_length,
                commit_epoch=state.commit_epoch,
                lifecycle=state.lifecycle,
                state_epoch=state.state_epoch,
                quarantine_reason=state.quarantine_reason,
                metadata=dict(state.metadata),
            )

    def metrics(self) -> dict[str, int]:
        with self._lock:
            return dict(self._metrics)

    def occupancy(self) -> dict[str, int]:
        with self._lock:
            counts = {lifecycle.value: 0 for lifecycle in Lifecycle}
            for state in self._slots:
                counts[Lifecycle.FREE.value if state is None else state.lifecycle.value] += 1
            return counts

    def retained_lineage(self, fingerprint: str) -> RetainedLineage | None:
        with self._lock:
            if fingerprint in self._quarantined:
                return None
            return self._lineages.get(fingerprint)

    def quarantined_lineages(self) -> dict[str, str]:
        with self._lock:
            return dict(self._quarantined)
