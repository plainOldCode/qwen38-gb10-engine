"""Dependency-light QSA reference used for metadata and small tensor tests."""

from __future__ import annotations

import math
from typing import Iterable, Sequence


def validate_qsa_metadata(
    *,
    cu_seqlens: Sequence[int],
    seq_lens: Sequence[int],
    selected_indices: Sequence[Sequence[int]],
    kv_rows: int,
) -> None:
    """Validate integer ownership/boundary metadata before a kernel call."""

    if not cu_seqlens or cu_seqlens[0] != 0:
        raise ValueError("cu_seqlens must start at zero")
    if any(int(a) > int(b) for a, b in zip(cu_seqlens, cu_seqlens[1:])):
        raise ValueError("cu_seqlens must be monotonic")
    if len(seq_lens) != len(selected_indices):
        raise ValueError("seq_lens and selected_indices batch lengths differ")
    if cu_seqlens[-1] != len(seq_lens):
        raise ValueError("cu_seqlens terminal value must equal live batch size")
    for length, indices in zip(seq_lens, selected_indices):
        if length < 0:
            raise ValueError("sequence length must not be negative")
        if any(index < 0 or index >= kv_rows for index in indices):
            raise ValueError("selected KV row is outside the physical pool")


def _softmax(values: Sequence[float]) -> list[float]:
    if not values:
        return []
    maximum = max(values)
    exps = [math.exp(value - maximum) for value in values]
    total = sum(exps)
    return [value / total for value in exps]


def sparse_attention_reference(
    query: Sequence[Sequence[float]],
    key: Sequence[Sequence[float]],
    value: Sequence[Sequence[float]],
    selected_indices: Sequence[Sequence[int]],
    *,
    scale: float = 1.0,
) -> list[list[float]]:
    """Compute a tiny single-head sparse attention reference in Python."""

    if len(key) != len(value):
        raise ValueError("key/value row count differs")
    if not query or len(query) != len(selected_indices):
        raise ValueError("query/index batch count differs")
    dimension = len(query[0])
    if any(len(row) != dimension for row in query) or any(len(row) != dimension for row in list(key) + list(value)):
        raise ValueError("all rows must have the same head dimension")
    outputs: list[list[float]] = []
    for q_row, indices in zip(query, selected_indices):
        if not indices:
            outputs.append([0.0] * dimension)
            continue
        scores = [sum(float(a) * float(b) for a, b in zip(q_row, key[index])) * scale for index in indices]
        weights = _softmax(scores)
        outputs.append([
            sum(weight * float(value[index][column]) for weight, index in zip(weights, indices))
            for column in range(dimension)
        ])
    return outputs
