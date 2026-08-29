"""Raw generated-token corruption canary and quarantine signal."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from threading import RLock
from typing import Any, Callable, Iterable


@dataclass(frozen=True)
class TokenObservation:
    request_id: str
    token_ids: tuple[int, ...]
    zero_positions: tuple[int, ...]
    first_zero_index: int | None
    detected_at: float
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def corrupted(self) -> bool:
        return self.first_zero_index is not None


class RawTokenCanary:
    """Inspect token IDs before detokenization/parser processing.

    Token ID zero is configurable because the rule is tokenizer-specific.  For
    the pinned Qwen tokenizer the production default is zero, which maps to
    ``!`` and was the observed silent-corruption signature.
    """

    def __init__(self, *, zero_token_id: int = 0, on_detection: Callable[[TokenObservation], None] | None = None):
        if isinstance(zero_token_id, bool) or not isinstance(zero_token_id, int) or zero_token_id < 0:
            raise ValueError("zero_token_id must be a non-negative integer")
        self.zero_token_id = int(zero_token_id)
        self.on_detection = on_detection
        self._detections = 0
        self._requests: set[str] = set()
        self._observations: list[TokenObservation] = []
        self._lock = RLock()

    def observe(
        self,
        request_id: str,
        token_ids: Iterable[int],
        *,
        metadata: dict[str, Any] | None = None,
        generated_only: bool = True,
        prompt_length: int = 0,
    ) -> TokenObservation:
        all_ids_list = []
        for token_id in token_ids:
            if isinstance(token_id, bool) or not isinstance(token_id, int) or token_id < 0:
                raise ValueError("token_ids must contain non-negative integers")
            all_ids_list.append(int(token_id))
        all_ids = tuple(all_ids_list)
        if isinstance(prompt_length, bool) or not isinstance(prompt_length, int) or prompt_length < 0 or prompt_length > len(all_ids):
            raise ValueError("prompt_length is outside the observed token sequence")
        offset = prompt_length if generated_only else 0
        ids = all_ids[offset:]
        observation_metadata = dict(metadata or {})
        observation_metadata.setdefault("generated_only", generated_only)
        observation_metadata.setdefault("prompt_length", prompt_length if generated_only else 0)
        positions = tuple(index for index, token_id in enumerate(ids) if token_id == self.zero_token_id)
        observation = TokenObservation(
            request_id=request_id,
            token_ids=ids,
            zero_positions=positions,
            first_zero_index=positions[0] if positions else None,
            detected_at=time.time(),
            metadata=observation_metadata,
        )
        with self._lock:
            self._observations.append(observation)
            if observation.corrupted:
                self._detections += 1
                self._requests.add(request_id)
        if observation.corrupted and self.on_detection is not None:
            self.on_detection(observation)
        return observation

    @property
    def detections(self) -> int:
        with self._lock:
            return self._detections

    @property
    def affected_requests(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._requests)

    def observations(self) -> tuple[TokenObservation, ...]:
        with self._lock:
            return tuple(self._observations)
