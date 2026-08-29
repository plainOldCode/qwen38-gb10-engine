"""PyTorch BF16/FP32/FP8 reference for packed SM121 QSA calls."""

from __future__ import annotations

from typing import Any


def _validate_cu_seqlens(values: Any, *, name: str, terminal: int, batch: int | None = None) -> None:
    """Validate packed cumulative lengths without assuming one query/request.

    Decode and NEXTN verify commonly have one query row per request, while a
    prefill can contain multiple packed rows per request.  The old reference
    accidentally required ``batch + 1 == total_q + 1`` and therefore could not
    serve as a prefill oracle.  Both forms are valid as long as the boundaries
    are monotonic and cover the packed rows.
    """

    import torch

    if values.ndim != 1 or values.dtype != torch.int32:
        raise ValueError(f"{name} must be a one-dimensional int32 tensor")
    if values.numel() < 2:
        raise ValueError(f"{name} must contain at least one sequence boundary pair")
    if int(values[0]) != 0 or int(values[-1]) != int(terminal):
        raise ValueError(f"{name} must start at zero and end at {terminal}")
    if torch.any(values[1:] < values[:-1]):
        raise ValueError(f"{name} must be monotonic")
    if batch is not None and values.numel() != batch + 1:
        raise ValueError(f"{name} must have batch + 1 entries")


def sparse_attention_torch(
    query: Any,
    key: Any,
    value: Any,
    selected_indices: Any,
    *,
    cu_seqlens_q: Any | None = None,
    cu_seqlens_k: Any | None = None,
    scale: float = 1.0,
    causal: bool = False,
    phase: str = "decode",
    kv_format: str = "fp32",
    pointer_alignment_bytes: int = 16,
) -> Any:
    """Reference sparse GQA attention.

    ``query`` is ``[total_q, q_heads, d]`` and key/value are
    ``[total_kv, kv_heads, d]``. ``selected_indices`` is
    ``[total_q, selected_k]`` and addresses physical KV rows. The optional
    cumulative lengths are checked for packed one-query ownership; they do not
    change the gather semantics.
    """

    import torch

    if kv_format not in {"bf16", "fp32", "fp8_e4m3", "nvfp4"}:
        raise ValueError(f"unsupported QSA KV format: {kv_format}")
    if pointer_alignment_bytes < 1 or pointer_alignment_bytes % 16:
        raise ValueError("pointer_alignment_bytes must be a positive multiple of 16")

    if phase not in {"prefill", "decode", "verify"}:
        raise ValueError("phase must be prefill, decode, or verify")

    if query.ndim != 3 or key.ndim != 3 or value.ndim != 3:
        raise ValueError("query/key/value must be 3-D")
    if key.shape != value.shape:
        raise ValueError("key/value shapes must match")
    if query.shape[2] != key.shape[2]:
        raise ValueError("head dimensions differ")
    if query.shape[1] % key.shape[1] != 0:
        raise ValueError("query heads must be divisible by KV heads")
    if selected_indices.ndim != 2 or selected_indices.shape[0] != query.shape[0]:
        raise ValueError("selected_indices must be [total_q, selected_k]")
    if selected_indices.shape[1] < 1:
        raise ValueError("selected_indices must contain at least one KV row")
    if selected_indices.dtype not in (torch.int32, torch.int64):
        raise TypeError("selected_indices must be an integer tensor")
    if selected_indices.numel() and (selected_indices.min() < 0 or selected_indices.max() >= key.shape[0]):
        raise ValueError("selected KV row is outside the physical pool")
    batch = None
    if cu_seqlens_q is not None:
        _validate_cu_seqlens(cu_seqlens_q, name="cu_seqlens_q", terminal=query.shape[0])
        batch = int(cu_seqlens_q.numel() - 1)
    if cu_seqlens_k is not None:
        if cu_seqlens_q is None:
            _validate_cu_seqlens(cu_seqlens_k, name="cu_seqlens_k", terminal=key.shape[0])
        else:
            # K boundaries are per the same packed request batch.  Their
            # terminal can be smaller than the physical KV pool because QSA
            # selected_indices may address a paged/global pool.
            _validate_cu_seqlens(cu_seqlens_k, name="cu_seqlens_k", terminal=int(cu_seqlens_k[-1]), batch=batch)
            if int(cu_seqlens_k[-1]) > key.shape[0]:
                raise ValueError("cu_seqlens_k terminal exceeds the physical KV pool")
    if causal:
        # QSA selected indices are already causal-filtered by the scheduler;
        # the reference cannot infer positions from physical rows alone.
        raise ValueError("causal=True requires position metadata at the caller")

    q = query.float()
    k = key.float()
    v = value.float()
    q_per_kv = query.shape[1] // key.shape[1]
    gathered_k = k[selected_indices.long()]  # [q, topk, kvh, d]
    gathered_v = v[selected_indices.long()]
    q_heads = q.shape[1]
    outputs = []
    for head in range(q_heads):
        kv_head = head // q_per_kv
        scores_head = (q[:, head, None, :] * gathered_k[:, :, kv_head, :]).sum(dim=-1) * float(scale)
        weights = torch.softmax(scores_head, dim=-1)
        outputs.append((weights[..., None] * gathered_v[:, :, kv_head, :]).sum(dim=1))
    return torch.stack(outputs, dim=1).to(query.dtype)
