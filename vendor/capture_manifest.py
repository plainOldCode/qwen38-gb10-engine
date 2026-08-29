#!/usr/bin/env python3
"""Capture source/image/package provenance for a reproducible engine run."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vendor.inventory import inventory


def _software_report() -> dict[str, Any]:
    """Capture versions without making optional runtime packages mandatory."""

    packages: dict[str, str | None] = {}
    for name in ("torch", "sglang", "flashinfer", "triton", "tilelang", "transformers"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    report: dict[str, Any] = {"python": platform.python_version(), "packages": packages}
    try:
        import torch  # type: ignore

        report["torch_version"] = getattr(torch, "__version__", None)
        report["cuda_version"] = getattr(getattr(torch, "version", None), "cuda", None)
        nccl = getattr(getattr(torch, "cuda", None), "nccl", None)
        report["torch_cuda_nccl_build"] = str(nccl.version()) if nccl is not None else None
    except Exception as exc:  # pragma: no cover - depends on the host image
        report["torch_probe_error"] = f"{type(exc).__name__}: {exc}"
    return report


def _kernel_hashes(root: Path) -> dict[str, str]:
    """Name hashes for QSA/SM121-related source, separate from full inventory."""

    candidates = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or any(part in {".git", "__pycache__", ".cache"} for part in path.parts):
            continue
        lowered = "/".join(path.parts).lower()
        if any(term in lowered for term in ("qsa", "sparse_attn", "sm121")):
            candidates.append(path)
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in candidates
    }


def _docker_inspect(image: str) -> dict[str, Any]:
    completed = subprocess.run(["docker", "image", "inspect", image], check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or f"image not found: {image}")
    return json.loads(completed.stdout)[0]


def _git_diff(root: Path) -> tuple[str, list[str]]:
    diff = subprocess.run(["git", "-C", str(root), "diff", "--no-ext-diff", "--binary"], check=False, capture_output=True, text=True)
    untracked = subprocess.run(["git", "-C", str(root), "ls-files", "--others", "--exclude-standard"], check=False, capture_output=True, text=True)
    return diff.stdout if diff.returncode == 0 else "", untracked.stdout.splitlines() if untracked.returncode == 0 else []


def _worker_compare(head: dict[str, Any], worker_path: Path | None) -> dict[str, Any]:
    if worker_path is None:
        return {"status": "not-provided"}
    if not worker_path.exists():
        return {"status": "missing", "worker_root": str(worker_path.resolve())}
    worker = inventory(worker_path.resolve())
    head_files = {entry["path"]: entry["sha256"] for entry in head["files"]}
    worker_files = {entry["path"]: entry["sha256"] for entry in worker["files"]}
    mismatches = sorted(
        path
        for path in set(head_files) | set(worker_files)
        if head_files.get(path) != worker_files.get(path)
    )
    return {
        "status": "equal" if not mismatches else "mismatch",
        "mismatches": mismatches,
        "worker_root": str(worker_path.resolve()),
        "head_inventory_sha256": head.get("inventory_sha256"),
        "worker_inventory_sha256": worker.get("inventory_sha256"),
        "inventory_equal": head.get("inventory_sha256") == worker.get("inventory_sha256"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker-source-root", type=Path)
    parser.add_argument("--diff-output", type=Path)
    args = parser.parse_args()
    source_root = args.source_root.resolve()
    source = inventory(source_root)
    diff, untracked = _git_diff(source_root)
    image = _docker_inspect(args.image)
    labels = image.get("Config", {}).get("Labels", {}) or {}
    document = {
        "schema": 2,
        "host": {"hostname": platform.node(), "platform": platform.platform(), "python": sys.version},
        "image": {
            "name": args.image,
            "id": image.get("Id"),
            "repo_digests": image.get("RepoDigests", []),
            "labels": labels,
        },
        "source": source,
        "git_diff_sha256": hashlib.sha256(diff.encode("utf-8")).hexdigest(),
        "untracked_vendor_files": untracked,
        "software": _software_report(),
        "kernel_hashes": _kernel_hashes(source_root),
        "worker_equality": _worker_compare(source, args.worker_source_root),
    }
    if args.diff_output:
        args.diff_output.parent.mkdir(parents=True, exist_ok=True)
        args.diff_output.write_text(diff, encoding="utf-8")
        document["git_diff_path"] = str(args.diff_output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps({"output": str(args.output), "source_files": source["file_count"], "worker_equality": document["worker_equality"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, KeyError, json.JSONDecodeError) as exc:
        print(f"capture_manifest: {exc}", file=sys.stderr)
        raise SystemExit(2)
