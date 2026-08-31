#!/usr/bin/env python3
"""Compare the pinned SM121 QSA operators with the local torch oracle.

The repository cannot import the vendor SGLang tree on a normal development
host.  This harness therefore keeps the import and CUDA execution behind an
explicit ``--execute`` flag and records an ``unavailable`` result instead of
turning a missing optimized operator into a false pass.  It is intended to be
run inside the runtime image while the server is stopped (the parity fixtures
need a small amount of free device memory).
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.q38_gb10.evidence import write_artifact


def fixture_manifest(*, device: str = "cuda", seed: int = 20260830) -> dict[str, Any]:
    """Return the deterministic parity contract without importing torch."""

    return {
        "case": "sm121-qsa-optimized-parity",
        "device": device,
        "seed": seed,
        "kv_formats": ["bf16", "fp8_e4m3"],
        "phases": ["prefill", "decode", "verify"],
        "operators": [
            "sparse_gqa_fwd_interface_triton",
            "sparse_gqa_fwd_interface_triton_ck",
            "qsa_sm121_varlen_attention",
            "qsa_mqa_prefill",
            "qsa_mqa_decode",
        ],
        "boundaries": {
            "context_lengths": [63, 64, 65, 127, 128, 129, 255, 256, 257],
            "page_size": 64,
            "tracking_interval": 64,
            "pointer_alignments": [16, 32, 64],
            "batch_transitions": [1, 2, 4, 6],
            "empty_selected_kv": True,
        },
        "executable_matrix": {
            "optimized_phases": ["prefill", "decode", "verify"],
            "optimized_kv_formats": ["bf16", "fp8_e4m3"],
            "contract_only": [
                "context_lengths",
                "page_size",
                "tracking_interval",
                "pointer_alignments",
                "batch_transitions",
            ],
        },
        "tolerance": {"atol": 0.20, "rtol": 0.20},
        "raw_token_gate": "not applicable; numeric tensor parity only",
    }


def _source_digest(function: Callable[..., Any]) -> str | None:
    try:
        source = inspect.getsource(function).encode("utf-8")
    except (OSError, TypeError):
        return None
    return hashlib.sha256(source).hexdigest()


def _finite_max_abs(actual: Any, expected: Any) -> tuple[float, float, int]:
    import torch

    a = actual.float()
    b = expected.float()
    finite = torch.isfinite(a) & torch.isfinite(b)
    # Padded/causal QSA logits intentionally use matching ``-inf`` values.
    # They are valid metadata masking, not a non-finite numerical failure.
    same_nonfinite = (~torch.isfinite(a)) & (~torch.isfinite(b)) & (a == b)
    nonfinite = int(((~finite) & (~same_nonfinite)).sum().item())
    if not bool(finite.any()):
        return 0.0 if nonfinite == 0 else float("inf"), 0.0, nonfinite
    delta = (a - b).abs().masked_fill(~finite, 0.0)
    scale = b.abs().masked_fill(~finite, 0.0)
    return float(delta.max().item()), float(scale.max().item()), nonfinite


def _assert_close(
    name: str,
    actual: Any,
    expected: Any,
    *,
    atol: float,
    rtol: float,
    phase: str,
    kv_format: str,
    operator: str,
) -> dict[str, Any]:
    max_abs, max_expected, nonfinite = _finite_max_abs(actual, expected)
    import torch

    passed = nonfinite == 0 and bool(torch.allclose(actual.float(), expected.float(), atol=atol, rtol=rtol))
    return {
        "name": name,
        "passed": passed,
        "max_abs_error": max_abs,
        "max_expected_abs": max_expected,
        "nonfinite_values": nonfinite,
        "atol": atol,
        "rtol": rtol,
        "shape": list(actual.shape),
        "kind": "optimized",
        "phase": phase,
        "kv_format": kv_format,
        "operator": operator,
    }


def _contract_boundary_checks() -> list[dict[str, Any]]:
    """Validate every declared layout boundary without claiming kernel parity.

    These checks run on a normal development host and make the fixture's
    integer metadata coverage executable.  Optimized-kernel checks below still
    require the runtime image and CUDA; a passing contract check is never
    substituted for a vendor-kernel result.
    """

    from kernels.sm121.reference import QSAFixture, validate_qsa_layout, validate_qsa_metadata

    manifest = fixture_manifest(device="contract")
    boundaries = manifest["boundaries"]
    checks: list[dict[str, Any]] = []

    def add(name: str, passed: bool, observed: Any, required: Any) -> None:
        checks.append({"name": name, "passed": bool(passed), "kind": "contract", "observed": observed, "required": required})

    contexts = list(boundaries["context_lengths"])
    layouts = []
    try:
        for context in contexts:
            layouts.append(validate_qsa_layout(context_length=context, page_size=boundaries["page_size"], tracking_interval=boundaries["tracking_interval"], pointer_alignment_bytes=16, kv_format="fp8_e4m3"))
        add("contract-context-boundaries", len(layouts) == len(contexts), len(layouts), len(contexts))
        add("contract-page-boundaries", {bool(item["at_page_boundary"]) for item in layouts} == {True, False}, [item["context_length"] for item in layouts if item["at_page_boundary"]], "both sides of page boundary")
        add("contract-tracking-boundaries", {bool(item["at_tracking_boundary"]) for item in layouts} == {True, False}, [item["context_length"] for item in layouts if item["at_tracking_boundary"]], "both sides of tracking boundary")
        alignment_results = [validate_qsa_layout(context_length=65, pointer_alignment_bytes=alignment, kv_format="fp8_e4m3") for alignment in boundaries["pointer_alignments"]]
        add("contract-pointer-alignments", [item["pointer_alignment_bytes"] for item in alignment_results] == boundaries["pointer_alignments"], [item["pointer_alignment_bytes"] for item in alignment_results], boundaries["pointer_alignments"])
        phase_results = []
        for phase in manifest["phases"]:
            for batch in boundaries["batch_transitions"]:
                fixture = QSAFixture(phase=phase, batch_size=batch, query_rows=batch, kv_rows=max(8, batch), selected_k=1, cu_seqlens=tuple(range(batch + 1)), context_length=65, capture_bucket=batch, live_batch_size=batch)
                fixture.validate()
                phase_results.append((phase, batch))
        add("contract-phase-batch-transitions", len(phase_results) == len(manifest["phases"]) * len(boundaries["batch_transitions"]), phase_results, "all phases x C1/C2/C4/C6")
        validate_qsa_metadata(cu_seqlens=[0, 1, 2], seq_lens=[64, 65], selected_indices=[[0], [1]], kv_rows=2, query_rows=2)
        add("contract-integer-metadata", True, "int32-equivalent metadata accepted", True)
    except (TypeError, ValueError) as exc:
        add("contract-boundaries", False, f"{type(exc).__name__}: {exc}", "all declared boundaries valid")
    return checks


def _kv_cast(torch: Any, values: Any, *, kv_format: str) -> Any:
    """Materialize the requested KV representation for a parity fixture."""

    if kv_format == "bf16":
        return values.to(torch.bfloat16)
    if kv_format == "fp8_e4m3":
        # The SM121 Triton path must load FP8 E4M3 KV and widen before dot;
        # keeping the conversion here (rather than in the kernel wrapper)
        # makes the dtype boundary part of the numerical test.
        dtype = getattr(torch, "float8_e4m3fn", None)
        if dtype is None:
            raise ImportError("this PyTorch build has no float8_e4m3fn dtype")
        try:
            return values.to(dtype)
        except (RuntimeError, TypeError) as exc:
            raise RuntimeError(f"FP8 E4M3 fixture allocation failed: {exc}") from exc
    raise ValueError(f"unsupported executable GQA KV format: {kv_format}")


def _gqa_fixture(torch: Any, *, device: str, kv_format: str) -> dict[str, Any]:
    from kernels.sm121.torch_reference import sparse_attention_torch
    from sglang.srt.layers.attention.qsa.sparse_attn import (
        sparse_gqa_fwd_interface_triton,
    )

    rows, kv_rows, q_heads, kv_heads, head_dim, topk = 8, 32, 8, 1, 64, 8
    q = torch.randn((rows, q_heads, head_dim), device=device, dtype=torch.bfloat16)
    k = _kv_cast(torch, torch.randn((kv_rows, kv_heads, head_dim), device=device), kv_format=kv_format)
    v = _kv_cast(torch, torch.randn((kv_rows, kv_heads, head_dim), device=device), kv_format=kv_format)
    indices = torch.empty((rows, topk), device=device, dtype=torch.int32)
    for row in range(rows):
        # The packed Triton contract uses -1 sentinels for causal positions
        # outside the row's visible prefix.  Supplying a physical row there
        # would make the optimized kernel attend to future tokens while the
        # torch oracle (correctly) masks them.
        width = min(topk, row + 1)
        indices[row].fill_(-1)
        indices[row, :width] = torch.tensor(
            [(row * 3 + column * 5) % kv_rows for column in range(width)],
            device=device,
            dtype=torch.int32,
        )
    cu = torch.tensor([0, rows], device=device, dtype=torch.int32)
    scale = 1.0 / (head_dim**0.5)
    actual = sparse_gqa_fwd_interface_triton(q, k, v, kv_rows, indices, cu, scale)
    expected_rows = []
    for row in range(rows):
        width = min(topk, row + 1)
        expected_rows.append(
            sparse_attention_torch(
                q[row : row + 1],
                k,
                v,
                indices[row : row + 1, :width],
                cu_seqlens_q=torch.tensor([0, 1], device=device, dtype=torch.int32),
                phase="prefill",
                scale=scale,
                kv_format=kv_format,
            )[0]
        )
    expected = torch.stack(expected_rows, dim=0)
    return {"actual": actual, "expected": expected, "name": f"sparse-gqa-prefill-{kv_format}"}


def _gqa_chunk_fixture(torch: Any, *, device: str, kv_format: str) -> dict[str, Any]:
    from kernels.sm121.torch_reference import sparse_attention_torch
    from sglang.srt.layers.attention.qsa.sparse_attn import (
        sparse_gqa_fwd_interface_triton_ck,
    )

    # Two requests: the first has a two-token extension after a four-token
    # prefix, the second a one-token extension after a six-token prefix.  The
    # indices are relative to each request's packed K/V segment.
    q_lens = [2, 1]
    kv_lens = [6, 7]
    rows, q_heads, kv_heads, head_dim, topk = sum(q_lens), 8, 1, 64, 8
    total_kv = sum(kv_lens)
    q = torch.randn((rows, q_heads, head_dim), device=device, dtype=torch.bfloat16)
    k = _kv_cast(torch, torch.randn((total_kv, kv_heads, head_dim), device=device), kv_format=kv_format)
    v = _kv_cast(torch, torch.randn((total_kv, kv_heads, head_dim), device=device), kv_format=kv_format)
    indices = torch.empty((rows, topk), device=device, dtype=torch.int32)
    row = 0
    expected_rows = []
    scale = 1.0 / (head_dim**0.5)
    kv_offset = 0
    for q_len, kv_len in zip(q_lens, kv_lens):
        cu_q_start = row
        for relative in range(q_len):
            visible = kv_len - q_len + relative + 1
            width = min(topk, visible)
            values = [(relative * 5 + column * 3) % kv_len for column in range(width)]
            # Unused causal slots are sentinel-padded; the Triton kernel
            # masks them with ``token >= 0`` before gathering K/V.
            indices[row].fill_(-1)
            indices[row, :width] = torch.tensor(values, device=device, dtype=torch.int32)
            expected_rows.append(
                sparse_attention_torch(
                    q[row : row + 1],
                    k[kv_offset : kv_offset + kv_len],
                    v[kv_offset : kv_offset + kv_len],
                    indices[row : row + 1, :width],
                    cu_seqlens_q=torch.tensor([0, 1], device=device, dtype=torch.int32),
                    phase="verify",
                    scale=scale,
                    kv_format=kv_format,
                )[0]
            )
            row += 1
        kv_offset += kv_len
    cu_q = torch.tensor([0, 2, 3], device=device, dtype=torch.int32)
    cu_k = torch.tensor([0, 6, 13], device=device, dtype=torch.int32)
    lengths = torch.tensor(kv_lens, device=device, dtype=torch.int32)
    actual = sparse_gqa_fwd_interface_triton_ck(q, k, v, indices, cu_q, cu_k, lengths, scale)
    expected = torch.stack(expected_rows, dim=0)
    return {"actual": actual, "expected": expected, "name": f"sparse-gqa-chunk-prefill-{kv_format}"}


def _gqa_decode_fixture(torch: Any, *, device: str, kv_format: str) -> dict[str, Any]:
    """Exercise the dense packed interface with one query per request."""

    from kernels.sm121.torch_reference import sparse_attention_torch
    from sglang.srt.layers.attention.qsa.sparse_attn import sparse_gqa_fwd_interface_triton

    rows, kv_rows, q_heads, kv_heads, head_dim, topk = 4, 32, 8, 1, 64, 8
    q = torch.randn((rows, q_heads, head_dim), device=device, dtype=torch.bfloat16)
    k = _kv_cast(torch, torch.randn((kv_rows, kv_heads, head_dim), device=device), kv_format=kv_format)
    v = _kv_cast(torch, torch.randn((kv_rows, kv_heads, head_dim), device=device), kv_format=kv_format)
    indices = torch.empty((rows, topk), device=device, dtype=torch.int32)
    expected_rows = []
    scale = 1.0 / (head_dim**0.5)
    for row in range(rows):
        width = min(topk, row + 1)
        indices[row].fill_(-1)
        indices[row, :width] = torch.tensor(
            [(row * 7 + column * 3) % kv_rows for column in range(width)],
            device=device,
            dtype=torch.int32,
        )
        expected_rows.append(
            sparse_attention_torch(
                q[row : row + 1],
                k,
                v,
                indices[row : row + 1, :width],
                cu_seqlens_q=torch.tensor([0, 1], device=device, dtype=torch.int32),
                phase="decode",
                scale=scale,
                kv_format=kv_format,
            )[0]
        )
    cu = torch.arange(rows + 1, device=device, dtype=torch.int32)
    actual = sparse_gqa_fwd_interface_triton(q, k, v, kv_rows, indices, cu, scale)
    return {"actual": actual, "expected": torch.stack(expected_rows, dim=0), "name": f"sparse-gqa-decode-{kv_format}"}


def _sm121_empty_kv_fixture(torch: Any, *, device: str) -> dict[str, Any]:
    """Exercise the packed varlen kernel's empty selected-KV contract.

    A zero-width selected range is legal during a graph/eager transition when
    a request has no visible sparse rows yet.  The optimized kernel must
    return finite zeros rather than propagating ``-inf / 0`` into logits.
    """

    from sglang.srt.layers.attention.qsa.sm121_varlen import qsa_sm121_varlen_attention

    q = torch.randn((1, 8, 64), device=device, dtype=torch.bfloat16)
    k = torch.empty((0, 1, 64), device=device, dtype=torch.bfloat16)
    v = torch.empty((0, 1, 64), device=device, dtype=torch.bfloat16)
    cu_q = torch.tensor([0, 1], device=device, dtype=torch.int32)
    cu_k = torch.tensor([0, 0], device=device, dtype=torch.int32)
    actual = qsa_sm121_varlen_attention(
        q,
        k,
        v,
        cu_q,
        cu_k,
        max_seqlen_q=1,
        max_seqlen_k=0,
        softmax_scale=1.0 / (64**0.5),
    )
    expected = torch.zeros_like(q)
    return {"actual": actual, "expected": expected, "name": "sm121-varlen-empty-selected-kv"}


def _mqa_prefill_fixture(torch: Any, *, device: str) -> dict[str, Any]:
    from sglang.srt.layers.attention.qsa.mqa import (
        HAS_TILELANG,
        qsa_mqa_prefill,
        torch_qsa_mqa_prefill,
    )

    if not HAS_TILELANG:
        raise ImportError("TileLang is unavailable; MQA optimized parity is unobservable")

    rows, heads, dim, keys = 4, 4, 64, 128
    q = torch.randn((rows, heads, dim), device=device, dtype=torch.bfloat16)
    k = torch.randn((keys, 1, dim), device=device, dtype=torch.bfloat16)
    starts = torch.tensor([0, 17, 33, 64], device=device, dtype=torch.int32)
    ends = torch.tensor([64, 96, 128, 128], device=device, dtype=torch.int32)
    actual = qsa_mqa_prefill(q, k, starts, ends)
    expected = torch_qsa_mqa_prefill(q, k, starts, ends)
    return {"actual": actual, "expected": expected, "name": "mqa-prefill"}


def _mqa_decode_fixture(torch: Any, *, device: str) -> dict[str, Any]:
    from sglang.srt.layers.attention.qsa.mqa import (
        HAS_TILELANG,
        qsa_mqa_decode,
        torch_qsa_mqa_decode,
    )

    if not HAS_TILELANG:
        raise ImportError("TileLang is unavailable; MQA optimized parity is unobservable")

    batch, heads, dim, page_size, pages, max_pages, max_len = 2, 4, 64, 64, 4, 2, 128
    q = torch.randn((batch, heads, dim), device=device, dtype=torch.bfloat16)
    cache = torch.randn((pages, page_size, 1, dim), device=device, dtype=torch.bfloat16)
    table = torch.tensor([[0, 1], [2, 3]], device=device, dtype=torch.int32)
    lengths = torch.tensor([96, 128], device=device, dtype=torch.int32)
    actual = qsa_mqa_decode(q, cache, table, lengths, max_len)
    expected = torch_qsa_mqa_decode(q, cache, table, lengths, max_len)
    return {"actual": actual, "expected": expected, "name": "mqa-decode"}


def run(*, device: str = "cuda", seed: int = 20260830) -> dict[str, Any]:
    manifest = fixture_manifest(device=device, seed=seed)
    try:
        import torch

        if not torch.cuda.is_available() and device.startswith("cuda"):
            return {"manifest": manifest, "status": "unavailable", "reason": "CUDA is unavailable", "checks": []}
        torch.manual_seed(seed)
        if device.startswith("cuda"):
            torch.cuda.manual_seed_all(seed)
        checks = _contract_boundary_checks()
        # The sparse SM121 GQA operators are the production FP8 boundary and
        # must be checked in both the BF16 oracle arm and the FP8 E4M3 arm.
        for kv_format in ("bf16", "fp8_e4m3"):
            for fixture, phase, operator in (
                (_gqa_fixture, "prefill", "sparse_gqa_fwd_interface_triton"),
                (_gqa_chunk_fixture, "verify", "sparse_gqa_fwd_interface_triton_ck"),
                (_gqa_decode_fixture, "decode", "sparse_gqa_fwd_interface_triton"),
            ):
                item = fixture(torch, device=device, kv_format=kv_format)
                checks.append(_assert_close(item["name"], item["actual"], item["expected"], atol=0.20, rtol=0.20, phase=phase, kv_format=kv_format, operator=operator))
        item = _sm121_empty_kv_fixture(torch, device=device)
        checks.append(_assert_close(item["name"], item["actual"], item["expected"], atol=0.0, rtol=0.0, phase="decode", kv_format="bf16", operator="qsa_sm121_varlen_attention"))
        # TileLang MQA currently has a BF16 executable path; its FP8 KV
        # support is not silently inferred from the GQA fixtures.
        for fixture, phase, operator in (
            (_mqa_prefill_fixture, "prefill", "qsa_mqa_prefill"),
            (_mqa_decode_fixture, "decode", "qsa_mqa_decode"),
        ):
            item = fixture(torch, device=device)
            checks.append(_assert_close(item["name"], item["actual"], item["expected"], atol=0.20, rtol=0.20, phase=phase, kv_format="bf16", operator=operator))
        return {"manifest": manifest, "status": "pass" if all(item["passed"] for item in checks) else "fail", "checks": checks}
    except (ImportError, RuntimeError, ValueError, TypeError) as exc:
        return {
            "manifest": manifest,
            "status": "unavailable" if isinstance(exc, ImportError) else "fail",
            "reason": f"{type(exc).__name__}: {exc}",
            "checks": [],
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=20260830)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    manifest = fixture_manifest(device=args.device, seed=args.seed)
    if not args.execute:
        print(json.dumps({"mode": "dry-run", "manifest": manifest}, indent=2, sort_keys=True))
        return 0
    result = run(device=args.device, seed=args.seed)
    if args.output_dir:
        write_artifact(args.output_dir, "qsa-parity.json", result)
    else:
        print(json.dumps(result, indent=2, sort_keys=True, default=str))
    return 0 if result["status"] == "pass" else 2 if result["status"] == "unavailable" else 1


if __name__ == "__main__":
    raise SystemExit(main())
