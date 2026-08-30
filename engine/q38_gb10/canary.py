"""Raw generated-token corruption canary and quarantine signal.

The pinned tokenizer assigns ID ``0`` to the ordinary ``!`` token.  The
canary therefore records every zero occurrence but only quarantines a
consecutive zero run, avoiding false positives on sentence-ending
punctuation while preserving the historical repeated-bang safety signal.
"""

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
    zero_run_lengths: tuple[int, ...]
    anomaly_positions: tuple[int, ...]
    first_zero_index: int | None
    first_anomaly_index: int | None
    detected_at: float
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def corrupted(self) -> bool:
        """Whether the zero-token stream contains a repeated-bang anomaly.

        ID zero is the ordinary ``!`` token in the pinned Qwen tokenizer, so a
        single occurrence is valid prose (often immediately before
        ``<|im_end|>``).  The safety signal is a configured consecutive run,
        which is the signature of the historical ``!!!!!!`` failure.
        """

        return self.first_anomaly_index is not None

    @property
    def has_zero_token(self) -> bool:
        """Return whether any zero token was observed, including valid prose."""

        return self.first_zero_index is not None


class RawTokenCanary:
    """Inspect token IDs before detokenization/parser processing.

    Token ID zero is configurable because the rule is tokenizer-specific.  For
    the pinned Qwen tokenizer the production default is zero, which maps to
    ``!``.  A single zero is valid prose; the production default of three
    consecutive zeros detects the observed silent-corruption signature.
    """

    def __init__(
        self,
        *,
        zero_token_id: int = 0,
        zero_run_threshold: int = 3,
        on_detection: Callable[[TokenObservation], None] | None = None,
    ):
        if isinstance(zero_token_id, bool) or not isinstance(zero_token_id, int) or zero_token_id < 0:
            raise ValueError("zero_token_id must be a non-negative integer")
        if (
            isinstance(zero_run_threshold, bool)
            or not isinstance(zero_run_threshold, int)
            or zero_run_threshold < 1
        ):
            raise ValueError("zero_run_threshold must be a positive integer")
        self.zero_token_id = int(zero_token_id)
        self.zero_run_threshold = int(zero_run_threshold)
        self.on_detection = on_detection
        self._detections = 0
        self._zero_observations = 0
        self._requests: set[str] = set()
        self._observations: list[TokenObservation] = []
        # SGLang may call the result processor once per generated token (the
        # non-speculative prefill path does exactly that).  Keep only the
        # trailing zero-run length per request so a run split across callback
        # boundaries is still detected before the next token is appended.
        self._trailing_zero_runs: dict[str, int] = {}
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
        with self._lock:
            prior_trailing_zero_run = self._trailing_zero_runs.get(request_id, 0)
        if prior_trailing_zero_run:
            observation_metadata.setdefault("prior_zero_run_length", prior_trailing_zero_run)
        positions = tuple(index for index, token_id in enumerate(ids) if token_id == self.zero_token_id)
        runs: list[tuple[int, int]] = []
        run_start: int | None = None
        for index, token_id in enumerate(ids):
            if token_id == self.zero_token_id:
                if run_start is None:
                    run_start = index
                continue
            if run_start is not None:
                runs.append((run_start, index - run_start))
                run_start = None
        if run_start is not None:
            runs.append((run_start, len(ids) - run_start))
        zero_run_lengths = tuple(length for _, length in runs)
        anomaly_indices: list[int] = []
        for run_index, (start, length) in enumerate(runs):
            # Only the leading run can continue a previous callback.  Later
            # runs are wholly contained in this observation and use their
            # local length as before.
            effective_length = length + prior_trailing_zero_run if run_index == 0 and start == 0 else length
            if effective_length < self.zero_run_threshold:
                continue
            anomaly_indices.extend(range(start, start + length))
        anomaly_positions = tuple(anomaly_indices)
        observation = TokenObservation(
            request_id=request_id,
            token_ids=ids,
            zero_positions=positions,
            zero_run_lengths=zero_run_lengths,
            anomaly_positions=anomaly_positions,
            first_zero_index=positions[0] if positions else None,
            first_anomaly_index=anomaly_positions[0] if anomaly_positions else None,
            detected_at=time.time(),
            metadata=observation_metadata,
        )
        with self._lock:
            self._observations.append(observation)
            if ids and ids[-1] == self.zero_token_id:
                trailing = 0
                for token_id in reversed(ids):
                    if token_id != self.zero_token_id:
                        break
                    trailing += 1
                self._trailing_zero_runs[request_id] = (
                    prior_trailing_zero_run + trailing
                    if trailing == len(ids)
                    else trailing
                )
            else:
                self._trailing_zero_runs.pop(request_id, None)
            if observation.has_zero_token:
                self._zero_observations += 1
            if observation.corrupted:
                self._detections += 1
                self._requests.add(request_id)
        if observation.corrupted and self.on_detection is not None:
            self.on_detection(observation)
        return observation

    def reset(self, request_id: str) -> None:
        """Forget callback-continuation state after request lifecycle end.

        Observations remain available for evidence, but a reused request ID
        must not inherit a zero run from an earlier request.
        """

        with self._lock:
            self._trailing_zero_runs.pop(str(request_id), None)

    @property
    def detections(self) -> int:
        with self._lock:
            return self._detections

    @property
    def zero_observations(self) -> int:
        """Number of responses containing at least one zero token."""

        with self._lock:
            return self._zero_observations

    @property
    def affected_requests(self) -> frozenset[str]:
        with self._lock:
            return frozenset(self._requests)

    def observations(self) -> tuple[TokenObservation, ...]:
        with self._lock:
            return tuple(self._observations)
