"""The q38-engine operator CLI."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from importlib.resources import files as resource_files

from engine.q38_gb10.errors import EngineError
from engine.q38_gb10.evidence import write_artifact
from engine.q38_gb10.profiles import PROFILES, load_profile, resolve_profile
from runtime.launcher import (
    DEFAULT_REFERENCE_RECIPE,
    audit_artifact,
    build_launch_plan,
    start,
    status,
    stop,
)
from runtime.control import post_control
from runtime.direct_launcher import (
    DirectLaunchOptions,
    build_direct_plan,
    start_direct,
    status_direct,
    stop_direct,
)


REPO_ROOT = Path(__file__).resolve().parents[2]


def _package_file(package: str, name: str, fallback: Path) -> Path:
    if fallback.is_file():
        return fallback
    try:
        candidate = Path(str(resource_files(package).joinpath(name)))
        if candidate.is_file():
            return candidate
    except (ModuleNotFoundError, TypeError):
        pass
    return fallback


MANIFEST = _package_file("vendor", "manifest.json", REPO_ROOT / "vendor" / "manifest.json")
PATCH_MANIFEST = _package_file("patches", "manifest.json", REPO_ROOT / "patches" / "manifest.json")


def _json_print(payload: Any) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))


def _profile(args: argparse.Namespace):
    return resolve_profile(args.profile, environ=os.environ)


def cmd_serve(args: argparse.Namespace) -> int:
    profile = _profile(args)
    if not args.dry_run:
        # Make the immutable isolation dimensions auditable before any
        # process/container is started; this is intentionally redacted and
        # contains no API key or other secret.
        _json_print({"resolved_profile": profile.normalized(redact=True), "mode": "direct" if args.direct else "reference"})
    if args.direct:
        option_values = {
            key: value
            for key, value in {
                "model_path": args.model_path,
                "worker_model_path": args.worker_model_path,
                "worker_ssh": args.worker_ssh,
                "head_cx7_ip": args.head_cx7_ip,
                "worker_cx7_ip": args.worker_cx7_ip,
                "head_cx7_if": args.head_cx7_if,
                "worker_cx7_if": args.worker_cx7_if,
                "head_cx7_ib": args.head_cx7_ib,
                "worker_cx7_ib": args.worker_cx7_ib,
                "port": args.port,
                "dist_port": args.dist_port,
                "host": args.host,
                "head_container": args.head_container,
                "worker_container": args.worker_container,
                "head_cache_dir": args.head_cache_dir,
                "worker_cache_dir": args.worker_cache_dir,
                "head_nccl_dir": args.head_nccl_dir,
                "worker_nccl_dir": args.worker_nccl_dir,
                "allow_image_id_mismatch": args.allow_image_id_mismatch,
                "skip_clock_preflight": args.skip_clock_preflight,
                "skip_mtu_preflight": args.skip_mtu_preflight,
            }.items()
            if value is not None
        }
        plan = build_direct_plan(profile, DirectLaunchOptions(**option_values))
        if not args.dry_run:
            start_direct(plan, ready_timeout_s=args.ready_timeout)
    else:
        plan = start(
            profile,
            reference_recipe=args.reference_recipe,
            host=args.host,
            port=args.port,
            dist_port=args.dist_port,
            dry_run=args.dry_run,
            allow_incompatible=args.allow_incompatible,
        )
    if args.dry_run:
        _json_print({"profile": profile.normalized(), "plan": json.loads(plan.json())})
    else:
        print(f"q38-engine started profile={profile.name} using pid state in .runtime/launcher.json")
    if args.artifact_dir:
        artifact = audit_artifact(profile, plan=plan, output_dir=args.artifact_dir)
        if artifact:
            print(f"artifact={artifact}")
    return 0


def cmd_stop(args: argparse.Namespace) -> int:
    if args.direct:
        _json_print(stop_direct(dry_run=args.dry_run))
    else:
        _json_print(stop(dry_run=args.dry_run))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    payload = status(base_url=args.base_url, api_key=os.environ.get("Q38_API_KEY"), log_file=args.log_file)
    payload["direct_launcher"] = status_direct()
    _json_print(payload)
    return 0


def cmd_control(args: argparse.Namespace) -> int:
    payload = {"mode": args.mode} if args.action == "pause" else None
    if args.action == "abort-all":
        payload = {"rid": "", "abort_all": True}
    _json_print(
        post_control(
            args.base_url,
            args.action,
            api_key=os.environ.get("Q38_API_KEY"),
            payload=payload,
        )
    )
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    profiles = [args.profile] if args.profile else list(PROFILES)
    resolved = [load_profile(name).normalized() for name in profiles]
    image = args.image or os.environ.get("Q38_IMAGE", "qwen38-gb10-engine:local")
    payload: dict[str, Any] = {
        "repo": str(REPO_ROOT),
        "vendor_manifest": str(MANIFEST),
        "patch_manifest": str(PATCH_MANIFEST),
        "profiles": resolved,
        "image": image,
    }
    vendor_command = [
        sys.executable,
        "-m",
        "runtime.verify_vendor",
        "--image",
        image,
        "--manifest",
        str(MANIFEST),
        "--require-engine-contract",
    ]
    vendor_result = subprocess.run(vendor_command, cwd=REPO_ROOT, text=True, capture_output=True)
    payload["vendor_check"] = {
        "returncode": vendor_result.returncode,
        "stdout": vendor_result.stdout,
        "stderr": vendor_result.stderr,
    }
    if vendor_result.returncode != 0:
        _json_print(payload)
        return vendor_result.returncode
    if args.source_root:
        command = [sys.executable, "-m", "patches.apply", "--manifest", str(PATCH_MANIFEST), "--source-root", str(args.source_root), "--json"]
        completed = subprocess.run(command, cwd=REPO_ROOT, text=True, capture_output=True)
        payload["patch_queue"] = {
            "returncode": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }
        if completed.returncode != 0:
            _json_print(payload)
            return completed.returncode
    if args.artifact_dir:
        artifact = write_artifact(args.artifact_dir, "audit.json", payload)
        payload["artifact"] = str(artifact)
    _json_print(payload)
    return 0


def cmd_repro(args: argparse.Namespace) -> int:
    if args.case != "bang-001":
        raise EngineError(f"unknown reproduction case {args.case}")
    command = [
        sys.executable,
        "-m", "evals.bang_loop_repro",
        "--base-url", args.base_url,
        "--cycles", str(args.cycles),
    ]
    if args.execute:
        command.append("--execute")
    else:
        command.append("--dry-run")
    if args.output_dir:
        command += ["--output-dir", str(args.output_dir)]
    command += ["--context-target", str(args.context_target), "--fresh-tail-target", str(args.fresh_tail_target)]
    command += ["--output-tokens", str(args.output_tokens)]
    if args.no_thinking:
        command.append("--no-thinking")
    if args.no_tools:
        command.append("--no-tools")
    if args.streaming:
        command.append("--streaming")
    completed = subprocess.run(command, cwd=REPO_ROOT, text=True)
    return completed.returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="q38-engine", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve_parser = subparsers.add_parser("serve", help="resolve a profile and launch the pinned two-node recipe")
    serve_parser.add_argument("--profile", choices=PROFILES, required=True)
    serve_parser.add_argument("--reference-recipe", type=Path, default=DEFAULT_REFERENCE_RECIPE)
    serve_parser.add_argument("--host", default="0.0.0.0")
    serve_parser.add_argument("--port", type=int, default=8888)
    serve_parser.add_argument("--dist-port", type=int, default=26400)
    serve_parser.add_argument("--dry-run", action="store_true")
    serve_parser.add_argument("--allow-incompatible", action="store_true")
    serve_parser.add_argument("--artifact-dir", type=Path)
    serve_parser.add_argument("--direct", action="store_true", help="use the standalone two-node Docker/SSH launcher")
    serve_parser.add_argument("--model-path")
    serve_parser.add_argument("--worker-model-path")
    serve_parser.add_argument("--worker-ssh")
    serve_parser.add_argument("--head-cx7-ip")
    serve_parser.add_argument("--worker-cx7-ip")
    serve_parser.add_argument("--head-cx7-if")
    serve_parser.add_argument("--worker-cx7-if")
    serve_parser.add_argument("--head-cx7-ib")
    serve_parser.add_argument("--worker-cx7-ib")
    serve_parser.add_argument("--head-container")
    serve_parser.add_argument("--worker-container")
    serve_parser.add_argument("--head-cache-dir")
    serve_parser.add_argument("--worker-cache-dir")
    serve_parser.add_argument("--head-nccl-dir")
    serve_parser.add_argument("--worker-nccl-dir")
    serve_parser.add_argument(
        "--allow-image-id-mismatch",
        action="store_true",
        help="diagnostic only: accept separately built image IDs after /opt/q38-engine payload parity",
    )
    serve_parser.add_argument("--skip-clock-preflight", action="store_true", help="explicitly skip read-only 2000 MHz cap verification")
    serve_parser.add_argument("--skip-mtu-preflight", action="store_true", help="explicitly skip read-only CX7 MTU 9000 verification")
    serve_parser.add_argument("--ready-timeout", type=float, default=900.0, help="seconds to wait for both ranks and /health after a direct launch")
    serve_parser.set_defaults(func=cmd_serve)

    stop_parser = subparsers.add_parser("stop", help="stop the launcher process owned by this repository")
    stop_parser.add_argument("--dry-run", action="store_true")
    stop_parser.add_argument("--direct", action="store_true", help="stop containers owned by the direct launcher")
    stop_parser.set_defaults(func=cmd_stop)

    status_parser = subparsers.add_parser("status", help="show launcher and OpenAI endpoint status")
    status_parser.add_argument("--base-url", default="http://127.0.0.1:8888/v1")
    status_parser.add_argument("--log-file", type=Path)
    status_parser.set_defaults(func=cmd_status)

    control_parser = subparsers.add_parser("control", help="call an explicit SGLang pause/continue/abort/flush control")
    control_parser.add_argument("action", choices=("pause", "continue", "abort-all", "flush"))
    control_parser.add_argument("--base-url", default="http://127.0.0.1:8888")
    control_parser.add_argument("--mode", choices=("abort", "retract", "inplace"), default="abort")
    control_parser.set_defaults(func=cmd_control)

    audit_parser = subparsers.add_parser("audit", help="validate profiles and optionally a vendor source tree")
    audit_parser.add_argument("--profile", choices=PROFILES)
    audit_parser.add_argument("--image")
    audit_parser.add_argument("--source-root", type=Path)
    audit_parser.add_argument("--artifact-dir", type=Path)
    audit_parser.set_defaults(func=cmd_audit)

    repro_parser = subparsers.add_parser("repro", help="run a deterministic incident harness")
    repro_parser.add_argument("case", choices=("bang-001",))
    repro_parser.add_argument("--base-url", default="http://127.0.0.1:8888/v1")
    repro_parser.add_argument("--cycles", type=int, default=100)
    repro_parser.add_argument("--execute", action="store_true")
    repro_parser.add_argument("--output-dir", type=Path)
    repro_parser.add_argument("--context-target", type=int, default=132_000)
    repro_parser.add_argument("--fresh-tail-target", type=int, default=33_000)
    repro_parser.add_argument("--output-tokens", type=int, default=128)
    repro_parser.add_argument("--no-thinking", action="store_true")
    repro_parser.add_argument("--no-tools", action="store_true")
    repro_parser.add_argument("--streaming", action="store_true")
    repro_parser.set_defaults(func=cmd_repro)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except EngineError as exc:
        print(f"q38-engine: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
