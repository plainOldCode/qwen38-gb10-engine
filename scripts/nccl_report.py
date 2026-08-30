#!/usr/bin/env python3
"""Collect paired-rank NCCL runtime evidence without changing a process."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any, Sequence


RUNTIME_VERSION = "2.30.7"
PUBLIC_BUILD_VERSION = "2.29.7"
CONTAINER_REPORT = (
    "python3 -c 'import torch; print(\"torch_nccl=\", torch.cuda.nccl.version())' "
    "; grep -ao 'libnccl.so[^ ]*' /proc/1/maps | sort -u"
)


def _sha256(path: Path) -> str | None:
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


def parse_container_report(text: str) -> dict[str, Any]:
    """Extract build/runtime hints from the small docker-exec report."""

    versions = re.findall(r"torch_nccl=\s*\(?\s*([0-9]+)[,.\s]+([0-9]+)[,.\s]+([0-9]+)\s*\)?", text)
    versions = [".".join(parts) for parts in versions]
    mappings = sorted(set(line.strip() for line in text.splitlines() if "libnccl.so" in line))
    return {
        "torch_cuda_nccl_versions": versions,
        "mapped_libraries": mappings,
        "runtime_version_observed": any(RUNTIME_VERSION in value for value in mappings),
        "raw": text[-4000:],
    }


def _run(command: Sequence[str], *, timeout: float = 15.0) -> tuple[int, str, str]:
    try:
        result = subprocess.run(command, check=False, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 127, "", str(exc)
    return result.returncode, result.stdout, result.stderr


def _node_report(
    *,
    node: str,
    nccl_dir: str,
    containers: Sequence[str],
    worker_ssh: str | None = None,
) -> dict[str, Any]:
    if worker_ssh:
        command: list[str] = [
            "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", worker_ssh,
            "sh", "-lc", shlex.quote(
                " ".join(("sha256sum", shlex.quote(f"{nccl_dir}/libnccl.so.2.30.7"), "2>/dev/null || true"))
            ),
        ]
        rc, out, err = _run(command)
        container_reports: dict[str, Any] = {}
        for container in containers:
            remote = (
                "docker exec " + shlex.quote(container) + " sh -lc " + shlex.quote(CONTAINER_REPORT)
            )
            crc, cout, cerr = _run([
                "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", worker_ssh, "sh", "-lc", shlex.quote(remote),
            ])
            container_reports[container] = {"returncode": crc, **parse_container_report(cout), "stderr": cerr[-1000:]}
    else:
        path = Path(nccl_dir) / "libnccl.so.2.30.7"
        rc, out, err = _run(["sha256sum", str(path)])
        container_reports = {}
        for container in containers:
            crc, cout, cerr = _run(["docker", "exec", container, "sh", "-lc", CONTAINER_REPORT])
            container_reports[container] = {"returncode": crc, **parse_container_report(cout), "stderr": cerr[-1000:]}
    digest = None
    match = re.match(r"([0-9a-f]{64})\s+", out.strip())
    if match:
        digest = match.group(1)
    return {
        "node": node,
        "nccl_dir": nccl_dir,
        "runtime_library": str(Path(nccl_dir) / "libnccl.so.2.30.7"),
        "runtime_library_sha256": digest if digest else (None if worker_ssh else _sha256(Path(nccl_dir) / "libnccl.so.2.30.7")),
        "sha256_returncode": rc,
        "sha256_stderr": err[-1000:],
        "containers": container_reports,
        "expected_runtime_version": RUNTIME_VERSION,
        "public_build_version": PUBLIC_BUILD_VERSION,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-ssh", default=os.environ.get("WORKER_SSH") or os.environ.get("Q38_WORKER_SSH"))
    parser.add_argument("--head-nccl-dir", default=os.environ.get("NCCL_HOST_DIR", str(Path.home() / "nccl-2.30.7")))
    worker_user = os.environ.get("WORKER_USER", "gx10-02")
    parser.add_argument("--worker-nccl-dir", default=os.environ.get("WORKER_NCCL_HOST_DIR", f"/home/{worker_user}/nccl-2.30.7"))
    parser.add_argument("--head-container", action="append", default=[])
    parser.add_argument("--worker-container", action="append", default=[])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    # The downstream engine owns the q38-* names.  Keep the container names
    # overridable for historical recipes, but do not silently inspect an
    # exited legacy container when the new engine is the active deployment.
    head_containers = args.head_container or [os.environ.get("Q38_HEAD_CONTAINER", "q38-engine-head")]
    worker_containers = args.worker_container or [os.environ.get("Q38_WORKER_CONTAINER", "q38-engine-worker")]
    document: dict[str, Any] = {
        "schema": 1,
        "captured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "head": _node_report(node="head", nccl_dir=args.head_nccl_dir, containers=head_containers),
        "worker": _node_report(node="worker", nccl_dir=args.worker_nccl_dir, containers=worker_containers, worker_ssh=args.worker_ssh),
    }
    document["paired_rank"] = {
        "head_sha256": document["head"]["runtime_library_sha256"],
        "worker_sha256": document["worker"]["runtime_library_sha256"],
        "head_container_observed": any(
            int(value.get("returncode", 127)) == 0 for value in document["head"]["containers"].values()
        ),
        "worker_container_observed": any(
            int(value.get("returncode", 127)) == 0 for value in document["worker"]["containers"].values()
        ),
    }
    document["paired_rank"]["equal"] = bool(
        document["paired_rank"]["head_container_observed"]
        and document["paired_rank"]["worker_container_observed"]
        and document["head"]["runtime_library_sha256"]
        and document["head"]["runtime_library_sha256"] == document["worker"]["runtime_library_sha256"]
    )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        temporary.replace(args.output)
    print(json.dumps(document, indent=2, sort_keys=True))
    return 0 if document["paired_rank"]["equal"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
