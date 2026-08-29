"""Dependency-light QSA reference used for metadata and small tensor tests."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class QSAFixture:
    """Small phase fixture shared by prefill/decode/NEXTN verification tests."""

    phase: str
    batch_size: int
    query_rows: int
    kv_rows: int
    selected_k: int
    cu_seqlens: tuple[int, ...]

    def validate(self) -> "QSAFixture":
        if self.phase not in {"prefill", "decode", "verify"}:
            raise ValueError("phase must be prefill, decode, or verify")
        if min(self.batch_size, self.query_rows, self.kv_rows, self.selected_k) < 1:
            raise ValueError("QSA fixture dimensions must be positive")
        if len(self.cu_seqlens) != self.batch_size + 1:
            raise ValueError("fixture cu_seqlens must have batch_size + 1 entries")
        if self.cu_seqlens[0] != 0 or self.cu_seqlens[-1] != self.query_rows:
            raise ValueError("fixture cu_seqlens must cover all query rows")
        if any(left > right for left, right in zip(self.cu_seqlens, self.cu_seqlens[1:])):
            raise ValueError("fixture cu_seqlens must be monotonic")
        return self


def validate_qsa_metadata(
    *,
    cu_seqlens: Sequence[int],
    seq_lens: Sequence[int],
    selected_indices: Sequence[Sequence[int]],
    kv_rows: int,
    query_rows: int | None = None,
) -> None:
    """Validate integer ownership/boundary metadata before a kernel call."""

    if not cu_seqlens or cu_seqlens[0] != 0:
        raise ValueError("cu_seqlens must start at zero")
    if any(int(a) > int(b) for a, b in zip(cu_seqlens, cu_seqlens[1:])):
        raise ValueError("cu_seqlens must be monotonic")
    expected_query_rows = len(seq_lens) if query_rows is None else int(query_rows)
    if expected_query_rows < 1:
        raise ValueError("query_rows must be positive")
    if len(selected_indices) != expected_query_rows:
        raise ValueError("selected_indices must contain one row per packed query")
    batch = len(cu_seqlens) - 1
    if query_rows is None and batch != len(seq_lens):
        raise ValueError("cu_seqlens must contain one boundary pair per query")
    if query_rows is not None and len(seq_lens) not in {batch, expected_query_rows}:
        raise ValueError("seq_lens must describe either packed queries or request batch")
    if cu_seqlens[-1] != expected_query_rows:
        raise ValueError("cu_seqlens terminal value must equal the packed query-row count")
    for length in seq_lens:
        if length < 0:
            raise ValueError("sequence length must not be negative")
    for indices in selected_indices:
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
