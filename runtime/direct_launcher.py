"""Standalone two-node Docker/SSH launcher for every isolation profile.

Unlike the compatibility wrapper, this module builds the SGLang argv directly,
so A0 can really be eager/no-spec/no-radix and A2 can really be target-graph
only. Weight download and rsync are deliberately separate operations: an
execution requires a verified snapshot already present on both nodes.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

from engine.q38_gb10.errors import EngineError
from engine.q38_gb10.evidence import redact
from engine.q38_gb10.profiles import EngineProfile


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIR = REPO_ROOT / ".runtime"
DIRECT_STATE_FILE = RUNTIME_DIR / "direct.json"


@dataclass(frozen=True)
class DirectLaunchOptions:
    model_path: str = "/home/gx10-01/.cache/huggingface/hub/models--RadixArk--Qwen3.8-Flash-Next-NVFP4/snapshots/7b719225242aacd3dbd3f9407468c2ee9a9d2594"
    worker_model_path: str = ""
    worker_ssh: str = "spark2"
    head_cx7_ip: str = "10.0.22.1"
    worker_cx7_ip: str = "10.0.22.2"
    head_cx7_if: str = "enp1s0f1np1"
    worker_cx7_if: str = "enp1s0f0np0"
    head_cx7_ib: str = "rocep1s0f1"
    worker_cx7_ib: str = "rocep1s0f0"
    port: int = 8888
    dist_port: int = 26400
    host: str = "0.0.0.0"
    head_container: str = "q38-engine-head"
    worker_container: str = "q38-engine-worker"
    head_cache_dir: str = ".cache/q38-engine"
    worker_cache_dir: str = ".cache/q38-engine"
    head_nccl_dir: str = ""
    worker_nccl_dir: str = ""
    cpuset: str = "5-9,15-19"
    nccl_debug: str = "WARN"
    nccl_cross_nic: str = "0"

    def resolved(self) -> "DirectLaunchOptions":
        env = os.environ
        values = {
            "model_path": env.get("Q38_MODEL_PATH", self.model_path),
            "worker_model_path": env.get("Q38_WORKER_MODEL_PATH", self.worker_model_path),
            "worker_ssh": env.get("Q38_WORKER_SSH", self.worker_ssh),
            "head_cx7_ip": env.get("HEAD_CX7_IP", self.head_cx7_ip),
            "worker_cx7_ip": env.get("WORKER_CX7_IP", self.worker_cx7_ip),
            "head_cx7_if": env.get("HEAD_CX7_IF", self.head_cx7_if),
            "worker_cx7_if": env.get("WORKER_CX7_IF", self.worker_cx7_if),
            "head_cx7_ib": env.get("HEAD_CX7_IB", self.head_cx7_ib),
            "worker_cx7_ib": env.get("WORKER_CX7_IB", self.worker_cx7_ib),
            "port": int(env.get("PORT", self.port)),
            "dist_port": int(env.get("DIST_PORT", self.dist_port)),
            "host": env.get("HOST_BIND", self.host),
            "head_container": env.get("Q38_HEAD_CONTAINER", self.head_container),
            "worker_container": env.get("Q38_WORKER_CONTAINER", self.worker_container),
            "head_cache_dir": env.get("Q38_HEAD_CACHE_DIR", self.head_cache_dir),
            "worker_cache_dir": env.get("Q38_WORKER_CACHE_DIR", self.worker_cache_dir),
            "head_nccl_dir": env.get("NCCL_HOST_DIR", self.head_nccl_dir),
            "worker_nccl_dir": env.get("WORKER_NCCL_HOST_DIR", self.worker_nccl_dir),
            "cpuset": env.get("CPUSET", self.cpuset),
            "nccl_debug": env.get("NCCL_DEBUG", self.nccl_debug),
            "nccl_cross_nic": env.get("NCCL_CROSS_NIC", self.nccl_cross_nic),
        }
        if not values["worker_model_path"]:
            values["worker_model_path"] = values["model_path"]
        if not values["head_nccl_dir"]:
            values["head_nccl_dir"] = str(Path.home() / "nccl-2.30.7")
        if not values["worker_nccl_dir"]:
            # Keep this absolute in the generated remote shell command. A
            # shlex-quoted ``~/...`` is literal text and Docker would then
            # mount the wrong path; operators on a different remote home set
            # WORKER_NCCL_HOST_DIR explicitly.
            values["worker_nccl_dir"] = "/home/gx10-01/nccl-2.30.7"
        if not Path(values["head_cache_dir"]).is_absolute():
            values["head_cache_dir"] = str((REPO_ROOT / values["head_cache_dir"]).resolve())
        if not Path(values["worker_cache_dir"]).is_absolute():
            values["worker_cache_dir"] = f"/home/gx10-01/qwen38-gb10-engine/{values['worker_cache_dir']}"
        return DirectLaunchOptions(**values)


@dataclass(frozen=True)
class DirectLaunchPlan:
    profile: dict[str, Any]
    options: dict[str, Any]
    common_environment: dict[str, str]
    head_environment: dict[str, str]
    worker_environment: dict[str, str]
    head_command: tuple[str, ...]
    worker_command: tuple[str, ...]
    worker_ssh_command: tuple[str, ...]
    notes: tuple[str, ...] = ()

    def json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True) + "\n"


def _common_env(options: DirectLaunchOptions) -> dict[str, str]:
    return {
        "NCCL_IB_DISABLE": "0",
        "NCCL_IB_ROCE_VERSION_NUM": "2",
        "NCCL_IB_GID_INDEX": "3",
        "NCCL_NET": "IB",
        "NCCL_NET_PLUGIN": "none",
        "NCCL_NVLS_ENABLE": "0",
        "NCCL_CUMEM_ENABLE": "0",
        "NCCL_CROSS_NIC": options.nccl_cross_nic,
        "NCCL_IGNORE_CPU_AFFINITY": "1",
        "NCCL_DEBUG": options.nccl_debug,
        "TORCH_CUDA_ARCH_LIST": "12.1a",
        "FLASHINFER_CUDA_ARCH_LIST": "12.1a",
        "HF_HOME": "/root/.cache/huggingface",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "TRITON_CACHE_DIR": "/root/.triton",
        "Q38_PROFILE": "",
    }


def _docker_command(
    profile: EngineProfile,
    options: DirectLaunchOptions,
    *,
    rank: int,
    container: str,
    model_path: str,
    cache_dir: str,
    node_env: Mapping[str, str],
) -> tuple[str, ...]:
    environment = _common_env(options)
    environment.update(node_env)
    environment["Q38_PROFILE"] = profile.name
    args = profile.sglang_args(model_path="/model", host=options.host, port=options.port)
    args += ["--nnodes", "2", "--node-rank", str(rank), "--dist-init-addr", f"{options.head_cx7_ip}:{options.dist_port}"]
    command: list[str] = [
        "docker", "run", "-d", "--name", container,
        "--network", "host", "--ipc", "host", "--gpus", "all",
        "--shm-size", "32g", "--device", "/dev/infiniband", "--cap-add", "IPC_LOCK",
        "--ulimit", "memlock=-1", "--ulimit", "stack=67108864",
    ]
    if options.cpuset:
        command += ["--cpuset-cpus", options.cpuset]
    command += [
        "-v", f"{model_path}:/model:ro",
        "-v", f"{cache_dir}:/root/.triton",
        *sum((["-e", f"{key}={value}"] for key, value in environment.items()), []),
        profile.image,
        "python3", "-m", "sglang.launch_server", *args,
    ]
    nccl_dir = options.head_nccl_dir if rank == 0 else options.worker_nccl_dir
    if nccl_dir:
        command[command.index(profile.image):command.index(profile.image)] = [
            "-v", f"{nccl_dir}:/nccl:ro", "-e", "LD_PRELOAD=/nccl/libnccl.so.2.30.7",
        ]
    return tuple(command)


def build_direct_plan(profile: EngineProfile, options: DirectLaunchOptions | None = None) -> DirectLaunchPlan:
    opts = (options or DirectLaunchOptions()).resolved()
    common = _common_env(opts)
    head_env = {
        "SGLANG_HOST_IP": opts.head_cx7_ip,
        "NCCL_SOCKET_IFNAME": opts.head_cx7_if,
        "GLOO_SOCKET_IFNAME": opts.head_cx7_if,
        "TP_SOCKET_IFNAME": opts.head_cx7_if,
        "NCCL_IB_HCA": opts.head_cx7_ib,
    }
    worker_env = {
        "SGLANG_HOST_IP": opts.worker_cx7_ip,
        "NCCL_SOCKET_IFNAME": opts.worker_cx7_if,
        "GLOO_SOCKET_IFNAME": opts.worker_cx7_if,
        "TP_SOCKET_IFNAME": opts.worker_cx7_if,
        "NCCL_IB_HCA": opts.worker_cx7_ib,
    }
    head = _docker_command(profile, opts, rank=0, container=opts.head_container, model_path=opts.model_path, cache_dir=opts.head_cache_dir, node_env=head_env)
    worker = _docker_command(profile, opts, rank=1, container=opts.worker_container, model_path=opts.worker_model_path, cache_dir=opts.worker_cache_dir, node_env=worker_env)
    remote = ("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", opts.worker_ssh, "sh", "-lc", shlex.join(worker))
    notes = []
    if not Path(opts.model_path).exists():
        notes.append("head model path is not present on this host (execution will fail closed)")
    if profile.is_experimental:
        notes.append("NVFP4 KV is quarantined; do not compare it to production results")
    return DirectLaunchPlan(
        profile=profile.normalized(),
        options=asdict(opts),
        common_environment=common,
        head_environment=head_env,
        worker_environment=worker_env,
        head_command=head,
        worker_command=worker,
        worker_ssh_command=remote,
        notes=tuple(notes),
    )


def _run(command: tuple[str, ...], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=check, text=True, capture_output=True)


def _remove_stale(name: str, *, remote: str | None = None) -> None:
    command = ("docker", "rm", "-f", name)
    if remote:
        ssh = ("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", remote, "sh", "-lc", shlex.join(command))
        _run(ssh, check=False)
    else:
        _run(command, check=False)


def _remote_test(worker_ssh: str, expression: str) -> bool:
    command = (
        "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", worker_ssh,
        "sh", "-lc", expression,
    )
    return _run(command, check=False).returncode == 0


def profile_image(plan: DirectLaunchPlan) -> str:
    return str(plan.profile["image"])


def start_direct(plan: DirectLaunchPlan, *, dry_run: bool = False, wait_s: float = 5.0) -> DirectLaunchPlan:
    if dry_run:
        return plan
    options = DirectLaunchOptions(**plan.options)
    if not Path(options.model_path).is_dir():
        raise EngineError(f"head model path does not exist: {options.model_path}")
    image_check = _run(("docker", "image", "inspect", profile_image(plan)), check=False)
    if image_check.returncode != 0:
        raise EngineError(f"head image is not present: {profile_image(plan)} (build runtime/build.sh first)")
    if not _remote_test(options.worker_ssh, f"test -d {shlex.quote(options.worker_model_path)}"):
        raise EngineError(f"worker model path does not exist on {options.worker_ssh}: {options.worker_model_path}")
    if not _remote_test(options.worker_ssh, f"docker image inspect {shlex.quote(profile_image(plan))} >/dev/null 2>&1"):
        raise EngineError(
            f"worker image is not present: {profile_image(plan)}; run runtime/sync_image.sh first"
        )
    nccl_path = Path(options.head_nccl_dir) / "libnccl.so.2.30.7"
    if not nccl_path.is_file():
        raise EngineError(f"required head NCCL runtime is missing: {nccl_path}")
    if not _remote_test(
        options.worker_ssh,
        f"test -f {shlex.quote(options.worker_nccl_dir + '/libnccl.so.2.30.7')}",
    ):
        raise EngineError(
            f"required worker NCCL runtime is missing: {options.worker_nccl_dir}/libnccl.so.2.30.7"
        )
    Path(options.head_cache_dir).mkdir(parents=True, exist_ok=True)
    _remove_stale(options.worker_container, remote=options.worker_ssh)
    _remove_stale(options.head_container)
    worker = _run(plan.worker_ssh_command, check=False)
    if worker.returncode != 0:
        raise EngineError(f"worker launch failed: {worker.stderr[-1000:]}")
    time.sleep(wait_s)
    head = _run(plan.head_command, check=False)
    if head.returncode != 0:
        _remove_stale(options.worker_container, remote=options.worker_ssh)
        raise EngineError(f"head launch failed: {head.stderr[-1000:]}")
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    DIRECT_STATE_FILE.write_text(
        json.dumps(redact({"profile": plan.profile, "options": plan.options, "started_at": time.time()}), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return plan


def stop_direct(*, dry_run: bool = False) -> dict[str, Any]:
    try:
        state = json.loads(DIRECT_STATE_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {"status": "not-running"}
    options = DirectLaunchOptions(**state["options"])
    if dry_run:
        return {"status": "would-stop", "containers": [options.head_container, options.worker_container]}
    _remove_stale(options.head_container)
    _remove_stale(options.worker_container, remote=options.worker_ssh)
    try:
        DIRECT_STATE_FILE.unlink()
    except FileNotFoundError:
        pass
    return {"status": "stopped", "containers": [options.head_container, options.worker_container]}
