#!/usr/bin/env python3
"""Capture source/image/package provenance for a reproducible engine run."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import platform
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vendor.inventory import inventory


def _file_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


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


def _remote_runtime_compare(
    *,
    head_image: dict[str, Any],
    image_name: str,
    worker_ssh: str | None,
    head_nccl: Path,
    worker_nccl: str,
) -> dict[str, Any]:
    """Compare immutable image/NCCL inputs on the second node.

    A worker source checkout is optional in the deployment workflow.  The
    derived image and pinned NCCL library are still concrete paired-rank
    inputs, so capture their IDs and hashes over read-only SSH when available.
    """

    head_id = head_image.get("Id")
    head_nccl_sha = _file_sha256(head_nccl)
    result: dict[str, Any] = {
        "status": "not-provided" if not worker_ssh else "unavailable",
        "passed": False,
        "worker_ssh": worker_ssh,
        "head_image_id": head_id,
        "worker_image_id": None,
        "head_nccl_sha256": head_nccl_sha,
        "worker_nccl_sha256": None,
        "returncode": None,
        "stderr": "",
    }
    if not worker_ssh:
        return result
    script = (
        f"docker image inspect {shlex.quote(image_name)} --format '{{{{.Id}}}}' 2>/dev/null || true; "
        f"sha256sum {shlex.quote(worker_nccl)} 2>/dev/null || true"
    )
    try:
        completed = subprocess.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=10",
                worker_ssh,
                "sh",
                "-lc",
                shlex.quote(script),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        result["stderr"] = str(exc)
        return result
    result["returncode"] = completed.returncode
    result["stderr"] = completed.stderr[-2000:]
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    for line in lines:
        if line.startswith("sha256:") and result["worker_image_id"] is None:
            result["worker_image_id"] = line
        match = re.match(r"(?P<sha>[0-9a-f]{64})\s+", line)
        if match:
            result["worker_nccl_sha256"] = match.group("sha")
    image_equal = bool(head_id and result["worker_image_id"] and head_id == result["worker_image_id"])
    nccl_equal = bool(head_nccl_sha and result["worker_nccl_sha256"] and head_nccl_sha == result["worker_nccl_sha256"])
    result["image_equal"] = image_equal
    result["nccl_equal"] = nccl_equal
    result["status"] = "equal" if image_equal and nccl_equal else "mismatch"
    result["passed"] = result["status"] == "equal"
    return result


_IMAGE_SOURCE_PROBE = (
    "import json,sys;"
    "from pathlib import Path;"
    "sys.path.insert(0, '/opt/q38-engine');"
    "from vendor.inventory import inventory;"
    "value=inventory(Path('/opt/q38-engine'));"
    "print(json.dumps({'inventory_sha256':value.get('inventory_sha256'),"
    "'file_count':value.get('file_count')}))"
)


def _image_source_probe_command(image_name: str) -> list[str]:
    """Build a read-only command that inventories the engine payload in an image."""

    return [
        "docker",
        "run",
        "--rm",
        "--entrypoint",
        "python3",
        image_name,
        "-c",
        _IMAGE_SOURCE_PROBE,
    ]


def _parse_image_source_probe(stdout: str) -> dict[str, Any] | None:
    """Parse the final JSON line from an image inventory probe."""

    for line in reversed(stdout.splitlines()):
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(value, dict):
            continue
        digest = value.get("inventory_sha256")
        count = value.get("file_count")
        if isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest) and isinstance(count, int):
            return {"inventory_sha256": digest, "file_count": count}
    return None


def _image_source_compare(*, image_name: str, worker_ssh: str | None) -> dict[str, Any]:
    """Compare the immutable engine payload baked into both rank images.

    A worker checkout is not required by the direct deployment workflow: the
    runtime source is copied into the image at build time.  This probe makes
    that fact auditable without treating a matching image ID alone as a
    substitute for source contents.  It is deliberately read-only and uses a
    throw-away container with no GPU or host mounts.
    """

    result: dict[str, Any] = {
        "status": "not-provided" if not worker_ssh else "unavailable",
        "passed": False,
        "basis": "immutable-image:/opt/q38-engine",
        "head": None,
        "worker": None,
        "stderr": "",
    }
    if not worker_ssh:
        return result
    try:
        head = subprocess.run(
            _image_source_probe_command(image_name),
            check=False,
            capture_output=True,
            text=True,
            timeout=180,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        result["stderr"] = f"head probe: {type(exc).__name__}: {exc}"
        return result
    result["head"] = _parse_image_source_probe(head.stdout)
    if head.returncode != 0 or result["head"] is None:
        result["stderr"] = f"head probe exited {head.returncode}: {head.stderr[-1000:]}"
        return result
    remote_script = shlex.join(_image_source_probe_command(image_name))
    try:
        worker = subprocess.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=10",
                worker_ssh,
                "sh",
                "-lc",
                shlex.quote(remote_script),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=220,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        result["stderr"] = f"worker probe: {type(exc).__name__}: {exc}"
        return result
    result["worker"] = _parse_image_source_probe(worker.stdout)
    result["stderr"] = worker.stderr[-2000:]
    equal = (
        worker.returncode == 0
        and result["worker"] is not None
        and result["head"] == result["worker"]
    )
    result["status"] = "equal" if equal else "mismatch"
    result["passed"] = equal
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker-source-root", type=Path)
    parser.add_argument("--worker-ssh", help="optional SSH target for read-only image/NCCL parity")
    parser.add_argument("--head-nccl", type=Path, default=Path.home() / "nccl-2.30.7")
    parser.add_argument("--worker-nccl", default=None)
    parser.add_argument("--diff-output", type=Path)
    parser.add_argument("--strict", action="store_true", help="fail when requested source/runtime parity is not proven")
    args = parser.parse_args()
    source_root = args.source_root.resolve()
    source = inventory(source_root)
    diff, untracked = _git_diff(source_root)
    image = _docker_inspect(args.image)
    labels = image.get("Config", {}).get("Labels", {}) or {}
    worker_user = "gx10-02"
    worker_nccl = args.worker_nccl or f"/home/{worker_user}/nccl-2.30.7/libnccl.so.2.30.7"
    head_nccl = args.head_nccl
    if head_nccl.is_dir():
        head_nccl = head_nccl / "libnccl.so.2.30.7"
    runtime_equality = _remote_runtime_compare(
        head_image=image,
        image_name=args.image,
        worker_ssh=args.worker_ssh,
        head_nccl=head_nccl,
        worker_nccl=worker_nccl,
    )
    worker_equality = _worker_compare(source, args.worker_source_root)
    if args.worker_source_root is None and args.worker_ssh:
        # Prefer content-level image parity for direct deployments where the
        # worker does not carry a source checkout.  A failed probe remains
        # explicit and fail-closed under --strict.
        worker_equality = _image_source_compare(image_name=args.image, worker_ssh=args.worker_ssh)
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
        "worker_equality": worker_equality,
        "runtime_equality": runtime_equality,
    }
    if args.diff_output:
        args.diff_output.parent.mkdir(parents=True, exist_ok=True)
        args.diff_output.write_text(diff, encoding="utf-8")
        document["git_diff_path"] = str(args.diff_output)
    strict_failures: list[str] = []
    if args.strict and args.worker_ssh and not document["worker_equality"].get("passed", document["worker_equality"].get("status") == "equal"):
        strict_failures.append("worker source inventory differs")
    if args.strict and args.worker_ssh and not document["runtime_equality"].get("passed"):
        strict_failures.append("worker image/NCCL runtime differs or is unavailable")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps({"output": str(args.output), "source_files": source["file_count"], "worker_equality": document["worker_equality"]}, sort_keys=True))
    if strict_failures:
        print("capture_manifest: " + "; ".join(strict_failures), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, KeyError, json.JSONDecodeError) as exc:
        print(f"capture_manifest: {exc}", file=sys.stderr)
        raise SystemExit(2)
