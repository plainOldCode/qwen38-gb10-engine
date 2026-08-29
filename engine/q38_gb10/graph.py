"""Device-metadata contract for CUDA Graph capture and replay."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from threading import RLock
from typing import Any, Iterable

from .errors import StateError


class GraphMetadataMismatch(StateError):
    """Raised when a replay would consume metadata from another epoch/bucket."""


@dataclass(frozen=True)
class GraphMetadata:
    capture_bucket: int
    live_batch_size: int
    metadata_version: int
    state_epoch: int
    request_slots: tuple[int, ...] = ()
    qsa_cu_seqlens: tuple[int, ...] = ()
    positions: tuple[int, ...] = ()
    kv_row_ids: tuple[int, ...] = ()
    mamba_slots: tuple[int, ...] = ()
    draft_positions: tuple[int, ...] = ()
    target_commit_lengths: tuple[int, ...] = ()
    sentinel: int = -1
    # Padding is materialized for every device buffer, including optional
    # metadata that the caller did not provide.  Keep presence separately so
    # validation does not mistake an intentionally absent buffer (all
    # sentinels) for a corrupt live row.
    provided_fields: frozenset[str] = field(default_factory=frozenset, repr=False, compare=False)

    @property
    def header(self) -> dict[str, int]:
        """Fixed-width header copied alongside the graph input buffers."""

        return {
            "capture_bucket": self.capture_bucket,
            "live_batch_size": self.live_batch_size,
            "metadata_version": self.metadata_version,
            "state_epoch": self.state_epoch,
        }

    def device_payload(self) -> dict[str, Any]:
        """Return the complete padded payload expected by a device adapter."""

        return {
            "header": self.header,
            "request_slots": self.request_slots,
            "qsa_cu_seqlens": self.qsa_cu_seqlens,
            "positions": self.positions,
            "kv_row_ids": self.kv_row_ids,
            "mamba_slots": self.mamba_slots,
            "draft_positions": self.draft_positions,
            "target_commit_lengths": self.target_commit_lengths,
            "sentinel": self.sentinel,
        }

    def validate(self) -> "GraphMetadata":
        integer_fields = {
            "capture_bucket": self.capture_bucket,
            "live_batch_size": self.live_batch_size,
            "metadata_version": self.metadata_version,
            "state_epoch": self.state_epoch,
            "sentinel": self.sentinel,
        }
        if any(isinstance(value, bool) or not isinstance(value, int) for value in integer_fields.values()):
            raise GraphMetadataMismatch("graph header and sentinel fields must be integers")
        if self.capture_bucket < 1:
            raise GraphMetadataMismatch("capture bucket must be positive")
        if self.live_batch_size < 0 or self.live_batch_size > self.capture_bucket:
            raise GraphMetadataMismatch("live batch must fit the captured bucket")
        if self.metadata_version < 1 or self.state_epoch < 0:
            raise GraphMetadataMismatch("metadata version/epoch is invalid")
        if self.request_slots and len(self.request_slots) != self.capture_bucket:
            raise GraphMetadataMismatch("request_slots must be padded to capture bucket")
        if self.qsa_cu_seqlens and len(self.qsa_cu_seqlens) != self.capture_bucket + 1:
            raise GraphMetadataMismatch("qsa_cu_seqlens must be padded to capture bucket + 1 boundaries")
        for name in (
            "request_slots",
            "qsa_cu_seqlens",
            "positions",
            "kv_row_ids",
            "mamba_slots",
            "draft_positions",
            "target_commit_lengths",
        ):
            values = getattr(self, name)
            if any(isinstance(value, bool) or not isinstance(value, int) for value in values):
                raise GraphMetadataMismatch(f"{name} must contain only integers")
        for name in (
            "positions",
            "kv_row_ids",
            "mamba_slots",
            "draft_positions",
            "target_commit_lengths",
        ):
            values = getattr(self, name)
            if values and len(values) != self.capture_bucket:
                raise GraphMetadataMismatch(f"{name} must be padded to capture bucket")
            provided = name in self.provided_fields or any(value != self.sentinel for value in values)
            if provided and any(value < 0 for value in values[: self.live_batch_size]):
                raise GraphMetadataMismatch(f"{name} live rows must not contain negative ownership metadata")
            if provided and any(value == self.sentinel for value in values[: self.live_batch_size]):
                raise GraphMetadataMismatch(f"{name} live rows must not contain the padding sentinel")
        request_slots_provided = "request_slots" in self.provided_fields or any(value != self.sentinel for value in self.request_slots)
        if request_slots_provided and any(value < 0 for value in self.request_slots[: self.live_batch_size]):
            raise GraphMetadataMismatch("request_slots live rows must be non-negative")
        if request_slots_provided and any(value == self.sentinel for value in self.request_slots[: self.live_batch_size]):
            raise GraphMetadataMismatch("request_slots live rows must not contain the padding sentinel")
        qsa_provided = "qsa_cu_seqlens" in self.provided_fields or any(value != self.sentinel for value in self.qsa_cu_seqlens)
        if qsa_provided:
            live_boundaries = self.qsa_cu_seqlens[: self.live_batch_size + 1]
            if self.live_batch_size:
                if not live_boundaries or live_boundaries[0] != 0:
                    raise GraphMetadataMismatch("qsa_cu_seqlens must start at zero")
                if any(value < 0 or value == self.sentinel for value in live_boundaries):
                    raise GraphMetadataMismatch("qsa_cu_seqlens live boundaries must not contain padding sentinels")
                if any(left > right for left, right in zip(live_boundaries, live_boundaries[1:])):
                    raise GraphMetadataMismatch("qsa_cu_seqlens live boundaries must be monotonic")
            if any(value != self.sentinel for value in self.qsa_cu_seqlens[self.live_batch_size + 1 :]):
                raise GraphMetadataMismatch("qsa_cu_seqlens padding must use the sentinel")
        return self


class GraphMetadataStore:
    """Versioned host-side mirror of the fixed device metadata header."""

    def __init__(self):
        self._version = 0
        self._metadata: GraphMetadata | None = None
        self._lock = RLock()
        self._fallbacks = 0

    @staticmethod
    def _materialize(values: Iterable[int], *, name: str) -> tuple[int, ...]:
        try:
            data = tuple(values)
        except TypeError as exc:
            raise GraphMetadataMismatch(f"{name} metadata must be iterable") from exc
        if any(isinstance(value, bool) or not isinstance(value, int) for value in data):
            raise GraphMetadataMismatch(f"{name} metadata must contain only integers")
        return data

    @classmethod
    def _pad(cls, values: Iterable[int], bucket: int, sentinel: int, *, name: str = "metadata") -> tuple[int, ...]:
        if isinstance(bucket, bool) or not isinstance(bucket, int) or bucket < 1:
            raise GraphMetadataMismatch("capture bucket must be a positive integer")
        if isinstance(sentinel, bool) or not isinstance(sentinel, int):
            raise GraphMetadataMismatch("metadata sentinel must be an integer")
        data = cls._materialize(values, name=name)
        if len(data) > bucket:
            raise GraphMetadataMismatch("metadata payload is larger than capture bucket")
        return data + (sentinel,) * (bucket - len(data))

    @classmethod
    def _pad_boundaries(cls, values: Iterable[int], bucket: int, sentinel: int) -> tuple[int, ...]:
        if isinstance(bucket, bool) or not isinstance(bucket, int) or bucket < 1:
            raise GraphMetadataMismatch("capture bucket must be a positive integer")
        if isinstance(sentinel, bool) or not isinstance(sentinel, int):
            raise GraphMetadataMismatch("metadata sentinel must be an integer")
        data = cls._materialize(values, name="QSA boundary")
        if len(data) > bucket + 1:
            raise GraphMetadataMismatch("QSA boundary metadata is larger than capture bucket + 1")
        return data + (sentinel,) * (bucket + 1 - len(data))

    def publish(
        self,
        *,
        capture_bucket: int,
        live_batch_size: int,
        state_epoch: int,
        request_slots: Iterable[int] = (),
        qsa_cu_seqlens: Iterable[int] = (),
        positions: Iterable[int] = (),
        kv_row_ids: Iterable[int] = (),
        mamba_slots: Iterable[int] = (),
        draft_positions: Iterable[int] = (),
        target_commit_lengths: Iterable[int] = (),
        sentinel: int = -1,
    ) -> GraphMetadata:
        with self._lock:
            # Build and validate the complete payload before publishing it.
            # A malformed update must not consume a version number or leave a
            # caller observing a partially advanced epoch.
            next_version = self._version + 1
            fields = {
                name: self._materialize(values, name=name)
                for name, values in {
                    "request_slots": request_slots,
                    "qsa_cu_seqlens": qsa_cu_seqlens,
                    "positions": positions,
                    "kv_row_ids": kv_row_ids,
                    "mamba_slots": mamba_slots,
                    "draft_positions": draft_positions,
                    "target_commit_lengths": target_commit_lengths,
                }.items()
            }
            metadata = GraphMetadata(
                capture_bucket=capture_bucket,
                live_batch_size=live_batch_size,
                metadata_version=next_version,
                state_epoch=state_epoch,
                request_slots=self._pad(fields["request_slots"], capture_bucket, sentinel),
                qsa_cu_seqlens=self._pad_boundaries(fields["qsa_cu_seqlens"], capture_bucket, sentinel),
                positions=self._pad(fields["positions"], capture_bucket, sentinel),
                kv_row_ids=self._pad(fields["kv_row_ids"], capture_bucket, sentinel),
                mamba_slots=self._pad(fields["mamba_slots"], capture_bucket, sentinel),
                draft_positions=self._pad(fields["draft_positions"], capture_bucket, sentinel),
                target_commit_lengths=self._pad(fields["target_commit_lengths"], capture_bucket, sentinel),
                sentinel=sentinel,
                provided_fields=frozenset(name for name, values in fields.items() if values),
            ).validate()
            self._version = next_version
            self._metadata = metadata
            return metadata

    def check_replay(self, *, capture_bucket: int, expected_state_epoch: int, metadata_version: int) -> GraphMetadata:
        with self._lock:
            metadata = self._metadata
            if metadata is None:
                self._fallbacks += 1
                raise GraphMetadataMismatch("graph metadata has not been published")
            if (
                metadata.capture_bucket != capture_bucket
                or metadata.metadata_version != metadata_version
                or metadata.state_epoch != expected_state_epoch
            ):
                self._fallbacks += 1
                raise GraphMetadataMismatch(
                    "capture bucket, metadata version, or state epoch changed; use eager fallback"
                )
            return metadata

    def current(self) -> GraphMetadata | None:
        with self._lock:
            return replace(self._metadata) if self._metadata is not None else None

    def fallback_count(self) -> int:
        with self._lock:
            return self._fallbacks
