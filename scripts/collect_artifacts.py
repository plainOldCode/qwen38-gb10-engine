#!/usr/bin/env python3
"""Collect a sanitized local/rank evidence bundle after a run or incident."""

from __future__ import annotations

import argparse
import json
import hashlib
import os
import sys
import tempfile
from pathlib import Path

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.q38_gb10.artifacts import ArtifactBundle, run_command
from engine.q38_gb10.capacity import paired_capacity_report
from engine.q38_gb10.profiles import load_profile


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/raw"))
    parser.add_argument("--run-id", default="incident")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--head-log", type=Path)
    parser.add_argument("--worker-log", type=Path)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--worker-source-root", type=Path)
    parser.add_argument("--worker-ssh", default=os.environ.get("WORKER_SSH") or os.environ.get("Q38_WORKER_SSH"))
    parser.add_argument("--capture-provenance", action="store_true")
    parser.add_argument("--strict", action="store_true", help="fail when required telemetry/provenance commands fail")
    parser.add_argument("--image", default=os.environ.get("Q38_IMAGE", "qwen38-gb10-engine:local"))
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    bundle = ArtifactBundle(args.output_dir, run_id=args.run_id)
    if args.profile:
        bundle.update({"profile": load_profile(args.profile).normalized()})
    bundle.update({"image": args.image, "clock_mhz": 2000, "host": os.uname().nodename})
    manifest_path = repo_root / "vendor" / "manifest.json"
    try:
        vendor_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        vendor_manifest = None
    if vendor_manifest is not None:
        bundle.update({
            "vendor_manifest": vendor_manifest,
            "vendor_manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        })
    for name, path in (("head", args.head_log), ("worker", args.worker_log)):
        if path:
            bundle.add_file(path, name=f"{name}.log", role=name)
    command_failures: list[str] = []
    if args.head_log and args.worker_log:
        try:
            capacity = paired_capacity_report(
                args.head_log.read_text(encoding="utf-8", errors="replace"),
                args.worker_log.read_text(encoding="utf-8", errors="replace"),
            )
        except (OSError, TypeError, ValueError) as exc:
            capacity = {"status": "fail", "error": f"{type(exc).__name__}: {exc}", "checks": []}
        bundle.update({"capacity": capacity})
        bundle.add_text(
            "capacity.json",
            json.dumps(capacity, indent=2, sort_keys=True) + "\n",
            role="metrics",
        )
        if capacity.get("status") != "pass":
            command_failures.append("capacity")
    elif args.head_log or args.worker_log:
        bundle.update({
            "capacity": {
                "status": "fail",
                "reason": "paired head and worker logs are required",
                "checks": [],
            }
        })
        bundle.add_text(
            "capacity.json",
            '{"status":"fail","reason":"paired head and worker logs are required"}\n',
            role="metrics",
        )
        command_failures.append("capacity")
    if args.source_root:
        inventory_command = ["python3", str(repo_root / "vendor" / "inventory.py"), str(args.source_root.resolve())]
        rc, out, err = run_command(inventory_command, timeout=120)
        bundle.add_command("source-inventory", inventory_command, returncode=rc, stdout=out, stderr=err)
        if rc != 0:
            command_failures.append("source-inventory")
        if args.capture_provenance:
            with tempfile.NamedTemporaryFile(prefix="q38-provenance-", suffix=".json", delete=False) as temporary:
                provenance_path = Path(temporary.name)
            with tempfile.NamedTemporaryFile(prefix="q38-source-diff-", suffix=".patch", delete=False) as temporary:
                diff_path = Path(temporary.name)
            provenance_command = [
                "python3", str(repo_root / "vendor" / "capture_manifest.py"),
                "--source-root", str(args.source_root.resolve()),
                "--image", args.image,
                "--output", str(provenance_path),
                "--diff-output", str(diff_path),
            ]
            if args.strict:
                provenance_command.append("--strict")
            if args.worker_source_root:
                provenance_command += ["--worker-source-root", str(args.worker_source_root.resolve())]
            if args.worker_ssh:
                provenance_command += ["--worker-ssh", args.worker_ssh]
            if os.environ.get("NCCL_HOST_DIR"):
                provenance_command += ["--head-nccl", os.environ["NCCL_HOST_DIR"]]
            if os.environ.get("WORKER_NCCL_HOST_DIR"):
                provenance_command += ["--worker-nccl", os.environ["WORKER_NCCL_HOST_DIR"] + "/libnccl.so.2.30.7"]
            rc, out, err = run_command(provenance_command, timeout=180)
            bundle.add_command("vendor-provenance", provenance_command, returncode=rc, stdout=out, stderr=err)
            if rc != 0:
                command_failures.append("vendor-provenance")
            # Keep the diagnostic document even when strict parity rejects the
            # run; the mismatch details are part of the evidence bundle.
            if provenance_path.is_file():
                bundle.add_file(provenance_path, name="provenance.json", role="provenance")
            if diff_path.is_file():
                bundle.add_file(diff_path, name="source-diff.patch", role="provenance")
            try:
                provenance_path.unlink()
            except FileNotFoundError:
                pass
            try:
                diff_path.unlink()
            except FileNotFoundError:
                pass
    for name, command in {
        "clock": ["python3", str(repo_root / "scripts" / "clock_guard.py")],
        "mtu": [
            "python3",
            str(repo_root / "scripts" / "mtu_guard.py"),
            "--head-interface",
            os.environ.get("HEAD_CX7_IF", "enp1s0f0np0"),
            "--worker-interface",
            os.environ.get("WORKER_CX7_IF", "enp1s0f0np0"),
        ],
        "nccl": ["python3", str(repo_root / "scripts" / "nccl_report.py")],
    }.items():
        if name in {"clock", "mtu"} and args.worker_ssh:
            command += ["--worker-ssh", args.worker_ssh]
        if name == "nccl" and args.worker_ssh:
            command += ["--worker-ssh", args.worker_ssh]
        rc, out, err = run_command(command)
        bundle.add_command(name, command, returncode=rc, stdout=out, stderr=err)
        if rc != 0:
            command_failures.append(name)
    bundle.update({"collection_passed": not command_failures, "command_failures": command_failures})
    manifest = bundle.finalize()
    print(manifest)
    return 1 if args.strict and command_failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
