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
    anomaly_positions: tuple[int, ...]


class Q38SGLangAdapter:
    """Bridge SGLang request/result callbacks to the Q38 runtime hook."""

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
        enabled: bool = True,
    ):
        if state_capacity < 1:
            raise ValueError("state_capacity must be positive")
        self.enabled = bool(enabled)
        self.hook = Q38RuntimeHook(
            HookConfig(
                profile=os.environ.get("Q38_PROFILE", "a5-production-fp8"),
                state_capacity=state_capacity,
                configured_request_ceiling=configured_request_ceiling,
                effective_state_slot_capacity=effective_state_slot_capacity,
                capacity_source=capacity_source,
                capacity_observed=capacity_observed,
                zero_token_id=zero_token_id,
                zero_run_threshold=zero_run_threshold,
            )
        )
        self.fallback_canary = RawTokenCanary(
            zero_token_id=zero_token_id,
            zero_run_threshold=zero_run_threshold,
        )
        self._started: dict[str, bool] = {}
        self._lock = threading.RLock()
        self.capacity_warnings = 0
        # The state callbacks are part of the downstream contract.  A
        # diagnostic image may disable them explicitly when comparing raw
        # provider behavior against an uninstrumented vendor process; the
        # production default keeps ownership checks active.
        self.state_hooks_enabled = _env_bool("Q38_STATE_HOOKS", True)
        self.state_hook_errors = 0
        # SGLang's radix matcher reads this environment-backed kill switch on
        # every match.  Once a raw token canary fires, forcing future matches to
        # miss closes the gap between the CPU-side lineage quarantine and the
        # provider's cache tree.  It is deliberately opt-out for forensic
        # experiments only; production keeps the safe default.
        self.force_radix_miss_on_canary = _env_bool(
            "Q38_FORCE_RADIX_MISS_ON_CANARY", True
        )
        self._radix_miss_forced = False

    @classmethod
    def from_environment(cls) -> "Q38SGLangAdapter":
        raw_capacity = os.environ.get("Q38_STATE_SLOT_CAPACITY")
        try:
            capacity = int(raw_capacity) if raw_capacity else int(os.environ.get("Q38_MAX_RUNNING_REQUESTS", "28"))
        except ValueError:
            capacity = 28
        try:
            configured = int(os.environ.get("Q38_MAX_RUNNING_REQUESTS", "28"))
        except ValueError:
            configured = 28
        raw_effective = os.environ.get("Q38_EFFECTIVE_STATE_SLOT_CAPACITY")
        try:
            effective = int(raw_effective) if raw_effective else capacity
        except ValueError:
            effective = capacity
        if raw_effective and effective > 0:
            # Once an operator supplies the provider's measured pool, use it
            # for the control-plane coordinator as well.  This prevents the
            # safety hook from advertising a larger slot pool than SGLang can
            # actually back, while the configured admission ceiling remains a
            # separate metric.
            capacity = min(max(capacity, 1), effective)
        try:
            zero_token_id = int(os.environ.get("Q38_ZERO_TOKEN_ID", "0"))
        except ValueError:
            zero_token_id = 0
        try:
            zero_run_threshold = int(os.environ.get("Q38_ZERO_RUN_THRESHOLD", "3"))
        except ValueError:
            zero_run_threshold = 3
        return cls(
            state_capacity=max(capacity, 1),
            configured_request_ceiling=max(configured, 1),
            effective_state_slot_capacity=max(effective, 1),
            capacity_source="environment" if raw_effective else "control-plane",
            capacity_observed=bool(raw_effective),
            zero_token_id=max(zero_token_id, 0),
            zero_run_threshold=max(zero_run_threshold, 1),
            enabled=_env_bool("Q38_RAW_TOKEN_CANARY", True),
        )

    def capacity_event(
        self,
        *,
        configured_request_ceiling: int,
        effective_state_slot_capacity: int,
        source: str = "provider-startup",
    ) -> None:
        """Record an allocator decision reported by the SGLang process."""

        self.hook.capacity_event(
            configured_request_ceiling=configured_request_ceiling,
            effective_state_slot_capacity=effective_state_slot_capacity,
            source=source,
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

    @staticmethod
    def _tensor_rows(values: Any, batch_size: int) -> list[tuple[int, ...]]:
        """Detach a tiny speculative-token tensor without retaining GPU data.

        NEXTN proposals/accepted paths are only a few IDs wide.  Copying this
        metadata to CPU is intentional and bounded; the long prompt/prefix is
        represented by the incremental lineage fingerprint instead of being
        copied for every verify callback.
        """

        if batch_size < 0:
            raise ValueError("batch_size must be non-negative")
        if hasattr(values, "detach"):
            detached = values.detach()
            if hasattr(detached, "reshape"):
                detached = detached.reshape(batch_size, -1)
            if hasattr(detached, "to"):
                detached = detached.to("cpu")
            rows = detached.tolist()
        else:
            rows = values
            if batch_size == 0:
                return []
            if not isinstance(rows, (list, tuple)):
                rows = list(rows)
            if rows and not isinstance(rows[0], (list, tuple)):
                width = len(rows) // batch_size
                if width * batch_size != len(rows):
                    raise ValueError("speculative token buffer is not batch-shaped")
                rows = [rows[offset : offset + width] for offset in range(0, len(rows), width)]
        if len(rows) != batch_size:
            raise ValueError("speculative token buffer batch size mismatch")
        normalized: list[tuple[int, ...]] = []
        for row in rows:
            normalized.append(tuple(int(token) for token in row))
        return normalized

    @staticmethod
    def _req_finished(req: Any) -> bool:
        finished = getattr(req, "finished", None)
        return bool(finished()) if callable(finished) else bool(getattr(req, "finished_reason", None))

    def _state_hook_failure(self, req: Any, exc: BaseException, *, phase: str) -> None:
        """Fail closed when an ownership callback rejects provider metadata."""

        with self._lock:
            self.state_hook_errors += 1
        try:
            self.hook.runtime.metrics.inc("state_hook_errors")
        except Exception:
            logger.debug("unable to update Q38 state-hook error metric", exc_info=True)
        rid = _request_id(req)
        message = f"Q38 state hook rejected {phase} metadata: {exc}"
        setter = getattr(req, "set_finish_with_abort", None)
        if callable(setter):
            setter(message)
            try:
                setattr(req, "skip_radix_cache_insert", True)
            except (AttributeError, TypeError):
                logger.warning("unable to mark state-hook failure rid=%s as non-cacheable", rid)
        logger.error("%s rid=%s", message, rid)

    def speculative_draft_stage(
        self,
        reqs: Iterable[Any],
        proposed_tokens: Any,
        *,
        step: int,
    ) -> bool:
        """Record the per-request NEXTN proposal before target verification."""

        if not self.enabled or not self.state_hooks_enabled:
            return True
        requests = tuple(reqs)
        if not requests:
            return True
        try:
            rows = self._tensor_rows(proposed_tokens, len(requests))
            if any(not row for row in rows):
                raise ValueError("draft proposal must contain at least one token per request")
        except (TypeError, ValueError, RuntimeError) as exc:
            for req in requests:
                self._state_hook_failure(req, exc, phase="draft-stage")
            return False
        ok = True
        for req, row in zip(requests, rows):
            if self._req_finished(req):
                continue
            rid = _request_id(req)
            metadata = {"phase": "draft", "live_batch_size": len(requests)}
            try:
                if self._ensure_started(req, rid, metadata):
                    self.hook.draft_stage(rid, row, step=step)
            except (StateError, ValueError, TypeError, RuntimeError) as exc:
                self._state_hook_failure(req, exc, phase="draft-stage")
                ok = False
        return ok

    def speculative_target_verify(
        self,
        reqs: Iterable[Any],
        accepted_tokens: Any,
        accepted_lengths: Any,
        *,
        drafted_tokens: int,
        output_already_appended: bool = False,
    ) -> bool:
        """Commit only the target-verified token extension for each request."""

        if not self.enabled or not self.state_hooks_enabled:
            return True
        requests = tuple(reqs)
        if not requests:
            return True
        try:
            token_rows = self._tensor_rows(accepted_tokens, len(requests))
            lengths = self._tensor_rows(accepted_lengths, len(requests))
            accepted = tuple(int(row[0]) for row in lengths)
        except (TypeError, ValueError, RuntimeError, IndexError) as exc:
            for req in requests:
                self._state_hook_failure(req, exc, phase="target-verify")
            return False
        ok = True
        for req, row, accepted_length in zip(requests, token_rows, accepted):
            if self._req_finished(req):
                continue
            rid = _request_id(req)
            try:
                if not self._ensure_started(req, rid, {"phase": "verify", "live_batch_size": len(requests)}):
                    continue
                if accepted_length < 0 or accepted_length > len(row):
                    raise StateError("accepted length is outside the provider verify row")
                output_ids = getattr(req, "output_ids", ())
                origin_ids = getattr(req, "origin_input_ids", ())
                state = self.hook.runtime.state.snapshot(
                    self.hook.runtime.handle_for(rid)
                )
                current_length = len(origin_ids) + len(output_ids)
                if state.prefix_length < len(origin_ids) or state.prefix_length > current_length:
                    raise StateError(
                        "request output length is outside the owned prefix lineage"
                    )
                # A first prefill token may already be present in SGLang's
                # output_ids while the Q38 state still owns the prompt-only
                # prefix. Carry those committed IDs forward, then append the
                # newly target-verified path in one exact chain update.
                carried = tuple(
                    int(token)
                    for token in output_ids[state.prefix_length - len(origin_ids) :]
                )
                if output_already_appended:
                    # The result processor invokes this callback after the
                    # accepted run has been appended to Req.output_ids.  The
                    # carried slice therefore already includes the current
                    # verified tokens and must not be appended twice.
                    extension = carried
                    resulting_length = current_length
                else:
                    extension = carried + row[:accepted_length]
                    resulting_length = current_length + accepted_length
                self.hook.target_verify(
                    rid,
                    accepted_length=accepted_length,
                    prefix_extension=extension,
                    resulting_prefix_length=resulting_length,
                    drafted_tokens=drafted_tokens,
                )
            except (StateError, ValueError, TypeError, RuntimeError) as exc:
                self._state_hook_failure(req, exc, phase="target-verify")
                ok = False
        return ok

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
            return GuardResult(rid, str(phase), ids, False, (), ())

        started = self._ensure_started(req, rid, metadata)
        if started:
            result = self.hook.raw_token_ids(rid, ids, metadata=metadata)
            corrupted = bool(result["corrupted"])
            zero_positions = tuple(int(value) for value in result["zero_positions"])
            anomaly_positions = tuple(int(value) for value in result.get("anomaly_positions", ()))
        else:
            observation = self.fallback_canary.observe(rid, ids, metadata=metadata)
            corrupted = observation.corrupted
            zero_positions = observation.zero_positions
            anomaly_positions = observation.anomaly_positions

        if corrupted:
            self._force_radix_miss_after_canary()
            message = (
                "Q38 raw token canary detected repeated token id "
                f"{self.hook.runtime.canary.zero_token_id} loop; refusing to append generated IDs "
                f"(phase={phase}, positions={list(anomaly_positions)})"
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
        return GuardResult(rid, str(phase), ids, corrupted, zero_positions, anomaly_positions)

    def _force_radix_miss_after_canary(self) -> None:
        """Disable future radix hits after the first raw-token divergence.

        ``SGLANG_RADIX_FORCE_MISS`` is a dynamic ``EnvBool`` in the pinned
        SGLang tree, so changing it here affects the scheduler process without
        requiring a restart.  The operation is idempotent and process-local;
        each tensor-parallel scheduler rank independently enters the same safe
        mode when it observes the corrupted result.
        """

        if not self.force_radix_miss_on_canary:
            return
        with self._lock:
            if self._radix_miss_forced:
                return
            os.environ["SGLANG_RADIX_FORCE_MISS"] = "1"
            # Q38's downstream Mamba radix matcher consumes this namespaced
            # latch directly. Keep the generic SGLang name as a diagnostic
            # compatibility signal for trees that implement it upstream.
            os.environ["Q38_RADIX_FORCE_MISS"] = "1"
            self.hook.runtime.metrics.set("radix_cache_force_miss", 1)
            self._radix_miss_forced = True
        logger.critical(
            "Q38 raw-token containment enabled SGLANG_RADIX_FORCE_MISS=1; "
            "future radix prefix matches are disabled until process restart"
        )

    def finish(self, req: Any) -> None:
        rid = _request_id(req)
        with self._lock:
            started = self._started.pop(rid, None)
        # Clear callback-continuation state even when the diagnostic slot was
        # unavailable and the fallback canary was used.
        self.fallback_canary.reset(rid)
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
        self.fallback_canary.reset(rid)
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


def speculative_draft_stage(reqs: Iterable[Any], proposed_tokens: Any, *, step: int) -> bool:
    return get_adapter().speculative_draft_stage(reqs, proposed_tokens, step=step)


def speculative_target_verify(
    reqs: Iterable[Any],
    accepted_tokens: Any,
    accepted_lengths: Any,
    *,
    drafted_tokens: int,
    output_already_appended: bool = False,
) -> bool:
    return get_adapter().speculative_target_verify(
        reqs,
        accepted_tokens,
        accepted_lengths,
        drafted_tokens=drafted_tokens,
        output_already_appended=output_already_appended,
    )


def reset_for_tests() -> None:
    """Reset the process-local singleton for adapter unit tests."""

    global _ADAPTER
    with _ADAPTER_LOCK:
        _ADAPTER = None
