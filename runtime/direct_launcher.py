"""Standalone two-node Docker/SSH launcher for every isolation profile.

Unlike the compatibility wrapper, this module builds the SGLang argv directly,
so A0 can really be eager/no-spec/no-radix and A2 can really be target-graph
only. Weight download and rsync are deliberately separate operations: an
execution requires a verified snapshot already present on both nodes.
"""

from __future__ import annotations

import json
import hashlib
import math
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

# Keep direct invocation (`python runtime/direct_launcher.py`) equivalent to
# module invocation from the repository root.
if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.q38_gb10.errors import EngineError
from engine.q38_gb10.evidence import redact
from engine.q38_gb10.profiles import EngineProfile


REPO_ROOT = Path(__file__).resolve().parents[1]
RUNTIME_DIR = REPO_ROOT / ".runtime"
DIRECT_STATE_FILE = RUNTIME_DIR / "direct.json"
NCCL_SO_NAME = "libnccl.so.2.30.7"
TORCH_NCCL_SO_PATH = "/usr/local/lib/python3.12/dist-packages/nvidia/nccl/lib/libnccl.so.2"
CACHE_MOUNTS = (
    ("triton", "/root/.triton"),
    ("flashinfer", "/root/.cache/flashinfer"),
    # SGLang's FlashInfer integration resolves its autotune database below
    # ``~/.cache/sglang`` even when FLASHINFER_CACHE_DIR is set.  Mount the
    # same durable host root at both locations so a provider upgrade cannot
    # silently turn warmup into a per-container JIT.
    ("flashinfer", "/root/.cache/sglang/flashinfer"),
    ("tilelang", "/root/.cache/tilelang"),
    ("tilelang", "/root/.cache/sglang/tilelang"),
    ("cutlass", "/root/.cache/cutlass"),
    ("cutlass", "/root/.cache/sglang/cutlass"),
    ("torch_extensions", "/root/.cache/torch_extensions"),
    ("torch_extensions", "/root/.cache/sglang/torch_extensions"),
    ("inductor", "/root/.cache/sglang/inductor"),
)
# The previous Mia recipe uses these names.  A host-network launch with the
# same API/distributed ports must never silently coexist with it: doing so can
# bind the wrong server or consume the same two GPUs.  We only detect these
# names here; removal remains an explicit operator action.
LEGACY_CONTAINER_NAMES = ("qwen38-flash-next-head", "qwen38-flash-next-worker")


@dataclass(frozen=True)
class DirectLaunchOptions:
    model_path: str = "/home/gx10-01/.cache/huggingface/hub/models--RadixArk--Qwen3.8-Flash-Next-NVFP4/snapshots/7b719225242aacd3dbd3f9407468c2ee9a9d2594"
    worker_model_path: str = ""
    worker_user: str = "gx10-02"
    worker_ssh: str = "gx10-02@192.168.100.11"
    head_cx7_ip: str = "192.168.100.10"
    worker_cx7_ip: str = "192.168.100.11"
    head_cx7_if: str = "enp1s0f0np0"
    worker_cx7_if: str = "enp1s0f0np0"
    head_cx7_ib: str = "rocep1s0f0"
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
    # Docker image IDs include builder-local config/layer metadata.  Keep
    # strict ID parity as the default; a controlled diagnostic may allow
    # separately built images only after their immutable /opt/q38-engine
    # payloads compare byte-for-byte.
    allow_image_id_mismatch: bool = False
    skip_clock_preflight: bool = False
    skip_mtu_preflight: bool = False

    def resolved(self) -> "DirectLaunchOptions":
        env = os.environ
        def env_int(name: str, default: int) -> int:
            raw = env.get(name)
            if raw is None or raw == "":
                return default
            try:
                return int(raw)
            except (TypeError, ValueError) as exc:
                raise EngineError(f"{name} must be an integer") from exc

        values = {
            "model_path": env.get("Q38_MODEL_PATH", self.model_path),
            "worker_model_path": env.get("Q38_WORKER_MODEL_PATH", self.worker_model_path),
            "worker_user": env.get("WORKER_USER", self.worker_user),
            "worker_ssh": env.get("Q38_WORKER_SSH", env.get("WORKER_SSH", self.worker_ssh)),
            "head_cx7_ip": env.get("HEAD_CX7_IP", self.head_cx7_ip),
            "worker_cx7_ip": env.get("WORKER_CX7_IP", self.worker_cx7_ip),
            "head_cx7_if": env.get("HEAD_CX7_IF", self.head_cx7_if),
            "worker_cx7_if": env.get("WORKER_CX7_IF", self.worker_cx7_if),
            "head_cx7_ib": env.get("HEAD_CX7_IB", self.head_cx7_ib),
            "worker_cx7_ib": env.get("WORKER_CX7_IB", self.worker_cx7_ib),
            "port": env_int("PORT", self.port),
            "dist_port": env_int("DIST_PORT", self.dist_port),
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
            "allow_image_id_mismatch": env.get("Q38_ALLOW_IMAGE_ID_MISMATCH", "0") == "1" or self.allow_image_id_mismatch,
            "skip_clock_preflight": env.get("Q38_SKIP_CLOCK_PREFLIGHT", "0") == "1" or self.skip_clock_preflight,
            "skip_mtu_preflight": env.get("Q38_SKIP_MTU_PREFLIGHT", "0") == "1" or self.skip_mtu_preflight,
        }
        if not values["worker_model_path"]:
            if values["model_path"] == type(self).model_path:
                values["worker_model_path"] = f"/home/{values['worker_user']}/.cache/huggingface/hub/models--RadixArk--Qwen3.8-Flash-Next-NVFP4/snapshots/7b719225242aacd3dbd3f9407468c2ee9a9d2594"
            else:
                values["worker_model_path"] = values["model_path"]
        if not values["head_nccl_dir"]:
            values["head_nccl_dir"] = str(Path.home() / "nccl-2.30.7")
        if not values["worker_nccl_dir"]:
            # Keep this absolute in the generated remote shell command. A
            # shlex-quoted ``~/...`` is literal text and Docker would then
            # mount the wrong path; operators on a different remote home set
            # WORKER_NCCL_HOST_DIR explicitly.
            values["worker_nccl_dir"] = f"/home/{values['worker_user']}/nccl-2.30.7"
        if not Path(values["head_cache_dir"]).is_absolute():
            values["head_cache_dir"] = str((REPO_ROOT / values["head_cache_dir"]).resolve())
        if not Path(values["worker_cache_dir"]).is_absolute():
            values["worker_cache_dir"] = f"/home/{values['worker_user']}/qwen38-gb10-engine/{values['worker_cache_dir']}"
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
        "FLASHINFER_CACHE_DIR": "/root/.cache/sglang/flashinfer",
        "TILELANG_CACHE_DIR": "/root/.cache/sglang/tilelang",
        "CUTLASS_CACHE_DIR": "/root/.cache/sglang/cutlass",
        "TORCH_EXTENSIONS_DIR": "/root/.cache/sglang/torch_extensions",
        "TORCHINDUCTOR_CACHE_DIR": "/root/.cache/sglang/inductor",
        # PyTorch ProcessGroupNCCL flight-recorder settings.  The pinned
        # runtime uses TORCH_FR_BUFFER_SIZE; keep the older spelling too so a
        # diagnostic image still records its ring buffer.
        "TORCH_FR_BUFFER_SIZE": "2000",
        "TORCH_NCCL_TRACE_BUFFER_SIZE": "2000",
        "TORCH_NCCL_DUMP_ON_TIMEOUT": "1",
        "TORCH_NCCL_ENABLE_MONITORING": "1",
        "TORCH_FR_DUMP_TEMP_FILE": "/root/.triton/comm_lib_trace_rank_",
        "TORCH_NCCL_DEBUG_INFO_TEMP_FILE": "/root/.triton/comm_lib_trace_rank_",
        "TORCH_NCCL_DEBUG_INFO_PIPE_FILE": "/tmp/fr_dump_pipe_",
        "Q38_PROFILE": "",
        # Keep the configured admission ceiling visible to the Q38 adapter;
        # the provider's effective state capacity is a separate startup
        # observation and may be supplied as Q38_EFFECTIVE_STATE_SLOT_CAPACITY
        # for a measured launch.
        "Q38_MAX_RUNNING_REQUESTS": os.environ.get("Q38_MAX_RUNNING_REQUESTS", ""),
        "Q38_EFFECTIVE_STATE_SLOT_CAPACITY": os.environ.get("Q38_EFFECTIVE_STATE_SLOT_CAPACITY", ""),
        # These controls are intentionally explicit in the generated launch
        # plan.  The raw-token guard remains enabled by default; operators may
        # disable it only for a documented, isolated forensics run so the
        # unfiltered provider token stream can be compared with the guard.
        "Q38_RAW_TOKEN_CANARY": os.environ.get("Q38_RAW_TOKEN_CANARY", "1"),
        "Q38_ZERO_TOKEN_ID": os.environ.get("Q38_ZERO_TOKEN_ID", "0"),
        # ID 0 is a valid ``!`` token in the pinned tokenizer.  Only a
        # consecutive run is treated as the historical repeated-bang fault;
        # isolated sentence-ending punctuation is recorded but allowed.
        "Q38_ZERO_RUN_THRESHOLD": os.environ.get("Q38_ZERO_RUN_THRESHOLD", "3"),
        # A token-zero detection invalidates the affected lineage.  The
        # scheduler's dynamic radix kill switch is enabled by default so a
        # quarantined CPU-side prefix can never continue to serve a stale hit.
        "Q38_FORCE_RADIX_MISS_ON_CANARY": os.environ.get(
            "Q38_FORCE_RADIX_MISS_ON_CANARY", "1"
        ),
        # SGLang's continue endpoint requests an allocator flush by default.
        # The Q38 lifecycle patch skips that flush while overlap/rebootstrap
        # CUDA work may still be in flight; opt-in is reserved for a forensic
        # run and is intentionally not enabled by production launches.
        "Q38_ALLOW_CONTINUE_EMPTY_CACHE": os.environ.get(
            "Q38_ALLOW_CONTINUE_EMPTY_CACHE", "0"
        ),
        # Keep the provider-side non-finite logits guard enabled when the
        # pinned SGLang tree exposes it. Patch 007 remains the QSA-specific
        # finite boundary; this env is an additional fail-closed backstop.
        "SGLANG_SANITIZE_NAN_LOGITS": os.environ.get(
            "SGLANG_SANITIZE_NAN_LOGITS", "1"
        ),
        # The async invariant probe is normally disabled for serving.  Allow
        # an explicitly requested diagnostic launch to surface the first
        # device-side NaN at its originating synchronization boundary instead
        # of reducing it to the sampler's token-ID-0 containment signal.
        "SGLANG_ENABLE_ASYNC_ASSERT": os.environ.get(
            "SGLANG_ENABLE_ASYNC_ASSERT", "0"
        ),
        # SGLang's bounded graph-replay log records the target/draft worker,
        # capture key, forward mode, and raw batch size.  Keep it opt-in for
        # ordinary serving, but propagate the same value to both ranks so a
        # forensic run is reproducible and can be correlated with the first
        # NaN/canary event by scripts/graph_audit.py.
        "SGLANG_LOG_DECODE_GRAPH_KEY": os.environ.get(
            "SGLANG_LOG_DECODE_GRAPH_KEY", "0"
        ),
        # Forensic graph-isolation switches. They are off for normal serving;
        # a diagnostic run may enable one to separate target-verify and
        # draft-decode graph paths without changing a production profile.
        "Q38_DISABLE_DRAFT_DECODE_CUDA_GRAPH": os.environ.get(
            "Q38_DISABLE_DRAFT_DECODE_CUDA_GRAPH", "0"
        ),
        "Q38_DISABLE_TARGET_VERIFY_CUDA_GRAPH": os.environ.get(
            "Q38_DISABLE_TARGET_VERIFY_CUDA_GRAPH", "0"
        ),
        # The KDA-derived SM121 QSA route is the production path. Preserve an
        # explicit paired-rank escape hatch for source-level forensics so a
        # fallback comparison cannot accidentally run with only one rank on
        # the optimized route. This is never enabled by a release profile.
        "Q38_DISABLE_KDA_QSA": os.environ.get("Q38_DISABLE_KDA_QSA", "0"),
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
    environment["Q38_MAX_RUNNING_REQUESTS"] = str(profile.max_running_requests)
    environment["Q38_STATE_SLOT_CAPACITY"] = str(profile.effective_state_slot_capacity)
    # The profile owns the graph safety policy.  An explicit forensic
    # environment value of ``1`` is still honored so an operator can isolate
    # one graph path without changing a versioned profile; a profile cannot
    # re-enable a graph that it marks unsafe.
    environment["Q38_DISABLE_DRAFT_DECODE_CUDA_GRAPH"] = (
        "1"
        if not profile.effective_draft_decode_graph
        or os.environ.get("Q38_DISABLE_DRAFT_DECODE_CUDA_GRAPH", "0") == "1"
        else "0"
    )
    environment["Q38_DISABLE_TARGET_VERIFY_CUDA_GRAPH"] = (
        "1"
        if not profile.effective_target_verify_graph
        or os.environ.get("Q38_DISABLE_TARGET_VERIFY_CUDA_GRAPH", "0") == "1"
        else "0"
    )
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
    command += ["-v", f"{model_path}:/model:ro"]
    # Hugging Face snapshots are directories of symlinks into the sibling
    # ``blobs`` directory (``../../blobs/<sha>``).  Mounting only the snapshot
    # leaves those links dangling inside ``/model`` and makes an otherwise
    # verified model fail at container startup.  Keep the convenient stable
    # ``/model`` path, and mount the sibling blob store at the path the links
    # resolve to.  Custom model directories with regular files need no second
    # mount and continue to work unchanged.
    blob_dir = _snapshot_blob_dir(model_path)
    if blob_dir is not None:
        command += ["-v", f"{blob_dir}:/blobs:ro"]
    for source, destination in CACHE_MOUNTS:
        command += ["-v", f"{Path(cache_dir) / source}:{destination}"]
    command += [
        # Pass the secret by environment name only.  The image entrypoint
        # appends --api-key inside the container, so dry-run plans and the
        # remote SSH command never contain the credential value.
        "-e", "Q38_API_KEY",
        *sum((["-e", f"{key}={value}"] for key, value in environment.items()), []),
        profile.image,
        "/opt/q38-engine/runtime/container-entrypoint.sh",
        "python3", "-m", "sglang.launch_server", *args,
    ]
    nccl_dir = options.head_nccl_dir if rank == 0 else options.worker_nccl_dir
    if nccl_dir:
        command[command.index(profile.image):command.index(profile.image)] = [
            "-v", f"{nccl_dir}:/nccl:ro",
            "-v", f"{nccl_dir}/{NCCL_SO_NAME}:{TORCH_NCCL_SO_PATH}:ro",
            "-e", f"LD_PRELOAD=/nccl/{NCCL_SO_NAME}",
        ]
    return tuple(command)


def _snapshot_blob_dir(model_path: str | Path, *, require_exists: bool = False) -> Path | None:
    """Return a Hugging Face snapshot's sibling blob directory.

    Snapshot files use relative links such as ``../../blobs/<sha>``.  The
    helper intentionally recognizes only the standard ``.../snapshots/<id>``
    layout; arbitrary model directories are treated as self-contained mounts.
    ``require_exists`` is used by local preflight validation; command
    construction leaves the path unresolved so a worker-only path can still be
    mounted into the remote Docker invocation.
    """

    snapshot = Path(model_path)
    if snapshot.parent.name != "snapshots":
        return None
    blob_dir = snapshot.parent.parent / "blobs"
    return blob_dir if not require_exists or blob_dir.is_dir() else None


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
    # ``ssh`` concatenates command arguments before sending them to the
    # remote login shell.  Quote the complete Docker command so ``sh -lc``
    # receives it as its command string; without this extra layer only the
    # first token (``docker``) is executed and the worker silently never
    # starts.
    remote = (
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=10",
        opts.worker_ssh,
        "sh",
        "-lc",
        shlex.quote(shlex.join(worker)),
    )
    notes = []
    if not Path(opts.model_path).exists():
        notes.append("head model path is not present on this host (execution will fail closed)")
    elif Path(opts.model_path).parent.name == "snapshots" and _snapshot_blob_dir(opts.model_path, require_exists=True) is None:
        notes.append("head Hugging Face snapshot has no sibling blobs directory (execution will fail closed)")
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


def _sha256_file(path: Path) -> str | None:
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


def _remote_runtime_parity(
    *,
    worker_ssh: str,
    image: str,
    worker_nccl: str,
) -> tuple[bool, dict[str, str | None], str]:
    """Read worker image/NCCL identities for a fail-closed launch preflight."""

    script = (
        f"docker image inspect {shlex.quote(image)} --format '{{{{.Id}}}}' && "
        f"sha256sum {shlex.quote(worker_nccl)}"
    )
    completed = _run(
        (
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            worker_ssh,
            "sh",
            "-lc",
            shlex.quote(script),
        ),
        check=False,
    )
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    worker_image_id = next((line for line in lines if line.startswith("sha256:")), None)
    worker_nccl_sha = None
    for line in lines:
        match = re.match(r"(?P<sha>[0-9a-f]{64})\s+", line)
        if match:
            worker_nccl_sha = match.group("sha")
            break
    identity = {"worker_image_id": worker_image_id, "worker_nccl_sha256": worker_nccl_sha}
    detail = completed.stderr[-1000:] if completed.returncode else ""
    return completed.returncode == 0 and worker_image_id is not None and worker_nccl_sha is not None, identity, detail


_ENGINE_PAYLOAD_PROBE = (
    "import sys;"
    "from pathlib import Path;"
    "sys.path.insert(0, '/opt/q38-engine');"
    "from vendor.inventory import inventory;"
    "print(inventory(Path('/opt/q38-engine'))['inventory_sha256'])"
)


def _engine_payload_digest(image: str, *, worker_ssh: str | None = None) -> str | None:
    """Return the immutable Q38 payload digest from a local or worker image."""

    command = ("docker", "run", "--rm", "--entrypoint", "python3", image, "-c", _ENGINE_PAYLOAD_PROBE)
    if worker_ssh:
        command = (
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            worker_ssh,
            "sh",
            "-lc",
            shlex.quote(shlex.join(command)),
        )
    completed = _run(command, check=False)
    for line in reversed(completed.stdout.splitlines()):
        value = line.strip()
        if re.fullmatch(r"[0-9a-f]{64}", value):
            return value
    return None


def _remove_stale(name: str, *, remote: str | None = None) -> None:
    command = ("docker", "rm", "-f", name)
    if remote:
        # As with the worker launch command, the complete script must be one
        # quoted argument to ``sh -lc``.  Otherwise SSH executes only
        # ``docker`` and a stopped target remains to cause the next
        # name-collision failure.
        ssh = (
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            remote,
            "sh",
            "-lc",
            shlex.quote(shlex.join(command)),
        )
        _run(ssh, check=False)
    else:
        _run(command, check=False)


def _remote_test(worker_ssh: str, expression: str) -> bool:
    command = (
        "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", worker_ssh,
        "sh", "-lc", shlex.quote(expression),
    )
    return _run(command, check=False).returncode == 0


def _running_container_names(*, worker_ssh: str | None = None) -> tuple[set[str], set[str]]:
    """Return local/remote running container names for collision preflight."""

    local = _run(("docker", "ps", "--format", "{{.Names}}"), check=False)
    local_names = {line.strip() for line in local.stdout.splitlines() if line.strip()}
    remote_names: set[str] = set()
    if worker_ssh:
        remote = _run(
            (
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=10",
                worker_ssh,
                "sh",
                "-lc",
                shlex.quote("docker ps --format '{{.Names}}'"),
            ),
            check=False,
        )
        remote_names = {line.strip() for line in remote.stdout.splitlines() if line.strip()}
    return local_names, remote_names


def _assert_no_legacy_collision(options: DirectLaunchOptions) -> None:
    """Fail before any mutation when the legacy recipe still owns the ports."""

    local_names, remote_names = _running_container_names(worker_ssh=options.worker_ssh)
    local_conflicts = sorted(local_names.intersection({LEGACY_CONTAINER_NAMES[0]}))
    remote_conflicts = sorted(remote_names.intersection({LEGACY_CONTAINER_NAMES[1]}))
    if local_conflicts or remote_conflicts:
        conflicts = ", ".join(
            [*(f"head:{name}" for name in local_conflicts), *(f"worker:{name}" for name in remote_conflicts)]
        )
        raise EngineError(
            "legacy Qwen containers are still running (" + conflicts + "); "
            "stop them explicitly before launching q38-engine"
        )


def _container_running(name: str, *, remote: str | None = None) -> bool:
    """Return whether a named container is currently running.

    A successful ``docker inspect`` for a stopped container is deliberately
    not treated as running.  The launcher may remove a stopped container with
    its own target name before a new launch, but it must never kill a live
    target implicitly.
    """

    inspect = ("docker", "inspect", "--format", "{{.State.Running}}", name)
    if remote:
        command = (
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            remote,
            "sh",
            "-lc",
            shlex.quote(shlex.join(inspect)),
        )
    else:
        command = inspect
    completed = _run(command, check=False)
    return completed.returncode == 0 and completed.stdout.strip().lower() == "true"


def _assert_launch_targets_stopped(options: DirectLaunchOptions) -> None:
    """Refuse to replace a live q38-engine process without an explicit stop."""

    if _container_running(options.head_container):
        raise EngineError(
            f"head container {options.head_container!r} is already running; "
            "run q38-engine stop explicitly before relaunching"
        )
    if _container_running(options.worker_container, remote=options.worker_ssh):
        raise EngineError(
            f"worker container {options.worker_container!r} is already running on "
            f"{options.worker_ssh}; run q38-engine stop explicitly before relaunching"
        )


def _http_ready(url: str, *, api_key: str | None, timeout: float = 2.0) -> bool:
    """Return true only for a successful, finite readiness response."""

    request = urllib.request.Request(url, method="GET")
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return 200 <= response.status < 300
    except (OSError, urllib.error.URLError, urllib.error.HTTPError, TimeoutError):
        return False


def _wait_for_ready(options: DirectLaunchOptions, *, timeout_s: float = 900.0) -> None:
    """Wait for both ranks and the API health/models contract after launch."""

    if (
        not isinstance(timeout_s, (int, float))
        or isinstance(timeout_s, bool)
        or not math.isfinite(float(timeout_s))
        or timeout_s <= 0
    ):
        raise EngineError("ready timeout must be a positive number")
    endpoint_host = options.host
    if endpoint_host in {"0.0.0.0", "::", "[::]"}:
        endpoint_host = "127.0.0.1"
    base = f"http://{endpoint_host}:{options.port}"
    api_key = os.environ.get("Q38_API_KEY")
    deadline = time.monotonic() + float(timeout_s)
    while time.monotonic() < deadline:
        head_running = _run(
            ("docker", "inspect", "--format", "{{.State.Running}}", options.head_container),
            check=False,
        )
        worker_running = _remote_test(
            options.worker_ssh,
            f"test \"$(docker inspect --format '{{{{.State.Running}}}}' {shlex.quote(options.worker_container)} 2>/dev/null)\" = true",
        )
        if head_running.returncode == 0 and head_running.stdout.strip().lower() == "true" and worker_running:
            if _http_ready(base + "/health", api_key=api_key) and _http_ready(base + "/v1/models", api_key=api_key):
                return
        time.sleep(min(2.0, max(0.1, deadline - time.monotonic())))
    raise EngineError(
        f"q38-engine containers did not become healthy within {float(timeout_s):.0f}s; "
        "inspect both rank logs before retrying"
    )


def _write_direct_state(values: Mapping[str, Any]) -> None:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    temporary = DIRECT_STATE_FILE.with_suffix(".tmp")
    temporary.write_text(json.dumps(redact(dict(values)), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(DIRECT_STATE_FILE)


def profile_image(plan: DirectLaunchPlan) -> str:
    return str(plan.profile["image"])


def read_direct_state() -> dict[str, Any] | None:
    """Read direct-launch ownership state without probing any host."""

    try:
        value = json.loads(DIRECT_STATE_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None
    return value if isinstance(value, dict) else None


def status_direct() -> dict[str, Any]:
    """Report direct-launch container ownership and rank reachability."""

    state = read_direct_state()
    if not state:
        return {"status": "not-owned"}
    try:
        options = DirectLaunchOptions(**state["options"])
    except (KeyError, TypeError, ValueError) as exc:
        return {"status": "invalid-state", "error": str(exc)}
    head_running = _container_running(options.head_container)
    worker_running = _container_running(options.worker_container, remote=options.worker_ssh)
    return {
        "status": "running" if head_running and worker_running else "degraded",
        "profile": state.get("profile", {}).get("name") if isinstance(state.get("profile"), dict) else state.get("profile"),
        "head_container": options.head_container,
        "worker_container": options.worker_container,
        "head_reachable": head_running,
        "worker_reachable": worker_running,
    }


def start_direct(
    plan: DirectLaunchPlan,
    *,
    dry_run: bool = False,
    wait_s: float = 5.0,
    ready_timeout_s: float = 900.0,
) -> DirectLaunchPlan:
    if dry_run:
        return plan
    options = DirectLaunchOptions(**plan.options)
    if not Path(options.model_path).is_dir():
        raise EngineError(f"head model path does not exist: {options.model_path}")
    if Path(options.model_path).parent.name == "snapshots" and _snapshot_blob_dir(options.model_path, require_exists=True) is None:
        raise EngineError(
            "head Hugging Face snapshot has no sibling blobs directory; "
            "mount the complete cache repo or provide a self-contained model directory"
        )
    image_check = _run(("docker", "image", "inspect", profile_image(plan)), check=False)
    if image_check.returncode != 0:
        raise EngineError(f"head image is not present: {profile_image(plan)} (build runtime/build.sh first)")
    try:
        head_image_id = json.loads(image_check.stdout)[0]["Id"]
    except (json.JSONDecodeError, IndexError, KeyError, TypeError) as exc:
        raise EngineError(f"head image inspect returned no immutable image ID: {profile_image(plan)}") from exc
    provenance_check = _run(
        (
            sys.executable,
            "-m",
            "runtime.verify_vendor",
            "--image",
            profile_image(plan),
            "--manifest",
            str(REPO_ROOT / "vendor" / "manifest.json"),
            "--require-engine-contract",
        ),
        check=False,
    )
    if provenance_check.returncode != 0:
        raise EngineError(
            f"image provenance verification failed for {profile_image(plan)}: "
            f"{provenance_check.stderr[-1000:] or provenance_check.stdout[-1000:]}"
        )
    if not _remote_test(options.worker_ssh, f"test -d {shlex.quote(options.worker_model_path)}"):
        raise EngineError(f"worker model path does not exist on {options.worker_ssh}: {options.worker_model_path}")
    if Path(options.worker_model_path).parent.name == "snapshots":
        worker_blob_dir = str(Path(options.worker_model_path).parent.parent / "blobs")
        if not _remote_test(options.worker_ssh, f"test -d {shlex.quote(worker_blob_dir)}"):
            raise EngineError(
                f"worker Hugging Face snapshot has no sibling blobs directory on {options.worker_ssh}: {worker_blob_dir}"
            )
    if not _remote_test(options.worker_ssh, f"docker image inspect {shlex.quote(profile_image(plan))} >/dev/null 2>&1"):
        raise EngineError(
            f"worker image is not present: {profile_image(plan)}; run runtime/sync_image.sh first"
        )
    _assert_no_legacy_collision(options)
    _assert_launch_targets_stopped(options)
    nccl_path = Path(options.head_nccl_dir) / NCCL_SO_NAME
    if not nccl_path.is_file():
        raise EngineError(f"required head NCCL runtime is missing: {nccl_path}")
    if not _remote_test(
        options.worker_ssh,
        f"test -f {shlex.quote(options.worker_nccl_dir + '/' + NCCL_SO_NAME)}",
    ):
        raise EngineError(
            f"required worker NCCL runtime is missing: {options.worker_nccl_dir}/{NCCL_SO_NAME}"
        )
    head_nccl_sha = _sha256_file(nccl_path)
    parity_ok, worker_identity, parity_error = _remote_runtime_parity(
        worker_ssh=options.worker_ssh,
        image=profile_image(plan),
        worker_nccl=options.worker_nccl_dir + "/" + NCCL_SO_NAME,
    )
    if not parity_ok:
        raise EngineError(
            "paired image/NCCL identity preflight failed; "
            f"head_image={head_image_id} worker_image={worker_identity.get('worker_image_id')}; "
            f"head_nccl={head_nccl_sha} worker_nccl={worker_identity.get('worker_nccl_sha256')} "
            f"{parity_error}"
        )
    image_id_match = worker_identity["worker_image_id"] == head_image_id
    engine_payload_sha256 = None
    if not image_id_match and options.allow_image_id_mismatch:
        head_payload = _engine_payload_digest(profile_image(plan))
        worker_payload = _engine_payload_digest(profile_image(plan), worker_ssh=options.worker_ssh)
        if not head_payload or not worker_payload or head_payload != worker_payload:
            raise EngineError(
                "paired image IDs differ and diagnostic payload parity failed: "
                f"head_payload={head_payload} worker_payload={worker_payload}"
            )
        engine_payload_sha256 = head_payload
    if not image_id_match and not options.allow_image_id_mismatch:
        raise EngineError(
            f"worker image ID differs from head: {head_image_id} != {worker_identity['worker_image_id']}"
        )
    if not head_nccl_sha or head_nccl_sha != worker_identity["worker_nccl_sha256"]:
        raise EngineError(
            "worker NCCL runtime differs from head: "
            f"{head_nccl_sha} != {worker_identity['worker_nccl_sha256']}"
        )
    if not options.skip_clock_preflight:
        guard = REPO_ROOT / "scripts" / "clock_guard.py"
        clock = _run((sys.executable, str(guard), "--worker-ssh", options.worker_ssh), check=False)
        if clock.returncode != 0:
            raise EngineError(
                "2000 MHz clock preflight failed; inspect scripts/clock_guard.py output "
                f"before launching (details: {clock.stdout[-1000:]} {clock.stderr[-500:]})"
            )
    if not options.skip_mtu_preflight:
        guard = REPO_ROOT / "scripts" / "mtu_guard.py"
        mtu = _run(
            (
                sys.executable,
                str(guard),
                "--head-interface",
                options.head_cx7_if,
                "--worker-interface",
                options.worker_cx7_if,
                "--worker-ssh",
                options.worker_ssh,
            ),
            check=False,
        )
        if mtu.returncode != 0:
            raise EngineError(
                "CX7 MTU 9000 preflight failed; inspect scripts/mtu_guard.py output "
                f"before launching (details: {mtu.stdout[-1000:]} {mtu.stderr[-500:]})"
            )
    for source, _destination in CACHE_MOUNTS:
        Path(options.head_cache_dir, source).mkdir(parents=True, exist_ok=True)
    if not _remote_test(
        options.worker_ssh,
        "mkdir -p " + " ".join(shlex.quote(str(Path(options.worker_cache_dir, source))) for source, _ in CACHE_MOUNTS),
    ):
        raise EngineError(f"worker cache directories cannot be created on {options.worker_ssh}: {options.worker_cache_dir}")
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
    try:
        _wait_for_ready(options, timeout_s=ready_timeout_s)
    except EngineError:
        _remove_stale(options.head_container)
        _remove_stale(options.worker_container, remote=options.worker_ssh)
        raise
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    _write_direct_state(
        {
            "profile": plan.profile,
            "options": plan.options,
            "started_at": time.time(),
            "paired_identity": {
                "head_image_id": head_image_id,
                "worker_image_id": worker_identity["worker_image_id"],
                "image_id_match": image_id_match,
                "image_id_mismatch_allowed": options.allow_image_id_mismatch,
                "engine_payload_sha256": engine_payload_sha256,
                "head_nccl_sha256": head_nccl_sha,
                "worker_nccl_sha256": worker_identity["worker_nccl_sha256"],
            },
        }
    )
    return plan


def stop_direct(*, dry_run: bool = False) -> dict[str, Any]:
    try:
        state = json.loads(DIRECT_STATE_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {"status": "not-running"}
    try:
        options = DirectLaunchOptions(**state["options"])
    except (KeyError, TypeError, ValueError) as exc:
        return {"status": "invalid-state", "error": str(exc)}
    if dry_run:
        return {"status": "would-stop", "containers": [options.head_container, options.worker_container]}
    _remove_stale(options.head_container)
    _remove_stale(options.worker_container, remote=options.worker_ssh)
    try:
        DIRECT_STATE_FILE.unlink()
    except FileNotFoundError:
        pass
    return {"status": "stopped", "containers": [options.head_container, options.worker_container]}
