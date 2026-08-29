"""Explicit SGLang result-boundary adapter for Qwen38 safety hooks.

The pinned SGLang tree owns tensors, scheduling, and request objects.  This
module is the deliberately small bridge from that tree to the engine control
plane.  It is called by the downstream result processor immediately before a
generated ID is appended to ``Req.output_ids``; it never monkey-patches a
SGLang class at import time.

The adapter keeps a process-local hook because the scheduler and tokenizer
manager are separate processes.  A request can still be observed if the
diagnostic state pool is temporarily exhausted: the raw-token canary remains
active and the request is failed closed, while a capacity warning is logged.
"""

from __future__ import annotations

import logging
import os
import threading
from array import array
from dataclasses import dataclass
from typing import Any, Iterable

from engine.q38_gb10.canary import RawTokenCanary
from engine.q38_gb10.errors import StateError
from runtime.q38_plugin import HookConfig, Q38RuntimeHook


logger = logging.getLogger(__name__)


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _request_id(req: Any) -> str:
    rid = getattr(req, "rid", None)
    if rid is None:
        rid = getattr(req, "request_id", None)
    if rid is None or not str(rid):
        raise ValueError("SGLang request has no stable rid")
    return str(rid)


def _prefix_bytes(req: Any) -> tuple[bytes | str, int]:
    """Return a compact prefix identity without copying a Python int list."""

    origin = getattr(req, "origin_input_ids", ())
    try:
        length = len(origin)
    except TypeError:
        origin = ()
        length = 0
    if isinstance(origin, (bytes, str)):
        return origin, length
    # ``array('q')`` is the normal Req representation.  A byte identity keeps
    # hashing O(n) but avoids building another 256K-element Python list.
    if isinstance(origin, array):
        return origin.tobytes(), length
    try:
        return tuple(int(token) for token in origin), length
    except TypeError:
        return (), 0


@dataclass(frozen=True)
class GuardResult:
    request_id: str
    phase: str
    token_ids: tuple[int, ...]
    corrupted: bool
    zero_positions: tuple[int, ...]


class Q38SGLangAdapter:
    """Bridge SGLang request/result callbacks to the Q38 runtime hook."""

    def __init__(self, *, state_capacity: int, zero_token_id: int = 0, enabled: bool = True):
        if state_capacity < 1:
            raise ValueError("state_capacity must be positive")
        self.enabled = bool(enabled)
        self.hook = Q38RuntimeHook(
            HookConfig(
                profile=os.environ.get("Q38_PROFILE", "a5-production-fp8"),
                state_capacity=state_capacity,
                zero_token_id=zero_token_id,
            )
        )
        self.fallback_canary = RawTokenCanary(zero_token_id=zero_token_id)
        self._started: dict[str, bool] = {}
        self._lock = threading.RLock()
        self.capacity_warnings = 0

    @classmethod
    def from_environment(cls) -> "Q38SGLangAdapter":
        raw_capacity = os.environ.get("Q38_STATE_SLOT_CAPACITY")
        try:
            capacity = int(raw_capacity) if raw_capacity else int(os.environ.get("Q38_MAX_RUNNING_REQUESTS", "28"))
        except ValueError:
            capacity = 28
        try:
            zero_token_id = int(os.environ.get("Q38_ZERO_TOKEN_ID", "0"))
        except ValueError:
            zero_token_id = 0
        return cls(
            state_capacity=max(capacity, 1),
            zero_token_id=max(zero_token_id, 0),
            enabled=_env_bool("Q38_RAW_TOKEN_CANARY", True),
        )

    def _ensure_started(self, req: Any, rid: str, metadata: dict[str, Any]) -> bool:
        with self._lock:
            if rid in self._started:
                return self._started[rid]
        prefix, prefix_length = _prefix_bytes(req)
        try:
            self.hook.request_start(
                rid,
                prefix=prefix,
                prefix_length=prefix_length,
                metadata=metadata,
            )
            started = True
        except (StateError, ValueError) as exc:
            # Raw-token observation is safety-critical even if a diagnostic
            # state slot cannot be allocated.  Keep a fallback canary active,
            # and make the capacity mismatch visible in the rank log.
            started = False
            with self._lock:
                self.capacity_warnings += 1
            logger.warning("Q38 state hook unavailable for rid=%s; raw canary fallback active: %s", rid, exc)
        with self._lock:
            self._started[rid] = started
        return started

    def observe(
        self,
        req: Any,
        token_ids: Iterable[int],
        *,
        phase: str,
        graph_bucket: int | None = None,
        live_batch_size: int | None = None,
        cached_tokens: int | None = None,
    ) -> GuardResult:
        rid = _request_id(req)
        # Preserve the provider's integer values for the canary's strict type
        # checks; coercing booleans or negative sentinels here would hide a
        # malformed scheduler result.
        ids = tuple(token_ids)
        metadata: dict[str, Any] = {"phase": str(phase)}
        if graph_bucket is not None:
            metadata["graph_bucket"] = int(graph_bucket)
        if live_batch_size is not None:
            metadata["live_batch_size"] = int(live_batch_size)
        if cached_tokens is not None:
            metadata["cached_tokens"] = int(cached_tokens)

        if not self.enabled:
            return GuardResult(rid, str(phase), ids, False, ())

        started = self._ensure_started(req, rid, metadata)
        if started:
            result = self.hook.raw_token_ids(rid, ids, metadata=metadata)
            corrupted = bool(result["corrupted"])
            zero_positions = tuple(int(value) for value in result["zero_positions"])
        else:
            observation = self.fallback_canary.observe(rid, ids, metadata=metadata)
            corrupted = observation.corrupted
            zero_positions = observation.zero_positions

        if corrupted:
            message = (
                "Q38 raw token canary detected token id "
                f"{self.hook.runtime.canary.zero_token_id}; refusing to append generated IDs "
                f"(phase={phase}, positions={list(zero_positions)})"
            )
            setter = getattr(req, "set_finish_with_abort", None)
            if callable(setter):
                setter(message)
                # The affected prefix/state lineage must not be published by
                # SGLang's normal finish path while the request is being
                # quarantined.  This attribute is a no-op on test fixtures
                # and is honored by the pinned radix-cache release helper.
                try:
                    setattr(req, "skip_radix_cache_insert", True)
                except (AttributeError, TypeError):
                    logger.warning("unable to mark quarantined rid=%s as non-cacheable", rid)
            else:
                # This should never happen for a real SGLang Req.  Raising is
                # safer than allowing an unvalidated ID into the parser.
                raise RuntimeError(message)
            logger.error("%s rid=%s", message, rid)
        return GuardResult(rid, str(phase), ids, corrupted, zero_positions)

    def finish(self, req: Any) -> None:
        rid = _request_id(req)
        with self._lock:
            started = self._started.pop(rid, None)
        if not started:
            return
        try:
            self.hook.request_complete(rid)
        except StateError:
            # A canary quarantine or an operator abort must be drained rather
            # than retained as a reusable prefix lineage.
            try:
                self.hook.request_drain(rid)
            except StateError:
                logger.debug("Q38 state cleanup raced with scheduler removal rid=%s", rid, exc_info=True)

    def abort(self, req: Any, *, reason: str = "abort") -> None:
        rid = _request_id(req)
        with self._lock:
            started = self._started.pop(rid, None)
        if not started:
            return
        try:
            self.hook.request_abort(rid, reason=reason)
            self.hook.request_drain(rid)
        except StateError:
            logger.debug("Q38 state abort raced with scheduler removal rid=%s", rid, exc_info=True)


_ADAPTER: Q38SGLangAdapter | None = None
_ADAPTER_LOCK = threading.Lock()


def get_adapter() -> Q38SGLangAdapter:
    global _ADAPTER
    if _ADAPTER is None:
        with _ADAPTER_LOCK:
            if _ADAPTER is None:
                _ADAPTER = Q38SGLangAdapter.from_environment()
    return _ADAPTER


def guard_generated_tokens(req: Any, token_ids: Iterable[int], **kwargs: Any) -> bool:
    """Return whether generated IDs may be appended to an SGLang request."""

    return not get_adapter().observe(req, token_ids, **kwargs).corrupted


def finish_request(req: Any) -> None:
    get_adapter().finish(req)


def abort_request(req: Any, *, reason: str = "abort") -> None:
    get_adapter().abort(req, reason=reason)


def reset_for_tests() -> None:
    """Reset the process-local singleton for adapter unit tests."""

    global _ADAPTER
    with _ADAPTER_LOCK:
        _ADAPTER = None
