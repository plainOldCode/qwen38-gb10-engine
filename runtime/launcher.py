"""Operator-facing launch plan and process wrapper.

The current vendor recipe already owns tested two-node weight/cache/NCCL
plumbing.  This adapter supplies a typed profile and refuses to claim an
isolation arm that the legacy recipe cannot express.  A future direct launcher
can consume the same :class:`LaunchPlan` without changing profile semantics.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

from engine.q38_gb10.evidence import redact, sha256_text, write_artifact
from engine.q38_gb10.errors import EngineError
from engine.q38_gb10.metrics import find_metric, parse_prometheus
from engine.q38_gb10.profiles import EngineProfile


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE_RECIPE = Path("/home/gx10-01/Qwen3.8-Flash-Next-Dual-DGX-Sparks/start.sh")
RUNTIME_DIR = REPO_ROOT / ".runtime"
STATE_FILE = RUNTIME_DIR / "launcher.json"


@dataclass(frozen=True)
class LaunchPlan:
    profile: dict[str, Any]
    reference_recipe: str
    reference_compatible: bool
    compatibility_note: str
    environment: dict[str, str]
    command: tuple[str, ...]

    def json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True) + "\n"


def _reference_compatibility(profile: EngineProfile) -> tuple[bool, str]:
    # The current legacy start.sh always appends NEXTN and does not expose a
    # disable-radix or prefill-admission switch. A profile that relies on the
    # latter must use the direct launcher, otherwise its containment policy
    # would be silently ignored by the legacy shell script.
    if profile.prefill_max_requests is not None:
        return False, (
            "the legacy recipe cannot express --prefill-max-requests; use the "
            "direct launcher so speculative prefill admission is enforced"
        )
    if profile.name == "a5-production-fp8":
        return True, "profile dimensions map one-to-one to the pinned recipe"
    if profile.name == "a6-nvfp4-kv-experimental":
        return True, "experimental NVFP4 mapping is preserved for A6"
    return False, (
        "the legacy recipe unconditionally enables NEXTN and/or radix reuse; "
        "use the direct launcher implementation before running this arm"
    )


def reference_environment(profile: EngineProfile, *, host: str, port: int, dist_port: int) -> dict[str, str]:
    """Translate only settings understood by the existing recipe."""

    return {
        "IMAGE": profile.image,
        "SERVED_MODEL_NAME": profile.served_model_name,
        "PORT": str(port),
        "HOST_BIND": host,
        "DIST_PORT": str(dist_port),
        "CONTEXT_LENGTH": str(profile.context_length),
        "MAX_RUNNING_REQUESTS": str(profile.max_running_requests),
        "Q38_STATE_SLOT_CAPACITY": str(profile.effective_state_slot_capacity),
        "MEM_FRACTION_STATIC": str(profile.mem_fraction_static),
        "CHUNKED_PREFILL_SIZE": str(profile.chunked_prefill_size),
        "PREFILL_MAX_REQUESTS": "" if profile.prefill_max_requests is None else str(profile.prefill_max_requests),
        "ATTENTION_BACKEND": profile.attention_backend,
        "SAMPLING_BACKEND": profile.sampling_backend,
        "REASONING_PARSER": profile.reasoning_parser,
        "TOOL_CALL_PARSER": profile.tool_call_parser,
        "SPEC_STEPS": str(profile.speculative_num_steps),
        "SPEC_TOPK": str(profile.speculative_eagle_topk),
        "SPEC_DRAFT": str(profile.speculative_num_draft_tokens),
        "SPECULATIVE_ATTENTION_MODE": profile.speculative_attention_mode,
        "SPEC_ACCEPT_THRESHOLD_SINGLE": str(profile.speculative_accept_threshold_single),
        "SPEC_ACCEPT_THRESHOLD_ACC": str(profile.speculative_accept_threshold_acc),
        "SPEC_USE_REJECTION_SAMPLING": "1" if profile.speculative_rejection_sampling else "0",
        "ENABLE_DECODE_GRAPHS": "1" if profile.decode_graph else "0",
        "CUDA_GRAPH_BS": " ".join(str(value) for value in profile.effective_cuda_graph_buckets),
        # These names are consumed by the Q38 patch queue.  They are derived
        # from the profile so a launch cannot accidentally re-enable a graph
        # path that has been marked unsafe by the containment policy.
        "Q38_DISABLE_DRAFT_DECODE_CUDA_GRAPH": "0" if profile.effective_draft_decode_graph else "1",
        "Q38_DISABLE_TARGET_VERIFY_CUDA_GRAPH": "0" if profile.effective_target_verify_graph else "1",
        "MAMBA_RADIX_CACHE_STRATEGY": profile.mamba_radix_cache_strategy if profile.radix_reuse else "no_buffer",
        "MAMBA_SSM_DTYPE": profile.mamba_ssm_dtype,
        "MAMBA_TRACK_INTERVAL": str(profile.mamba_track_interval),
        "MAMBA_FULL_MEMORY_RATIO": "" if profile.mamba_full_memory_ratio is None else str(profile.mamba_full_memory_ratio),
        "NVFP4_KV_CACHE": "1" if profile.target_kv_cache == "nvfp4" else "0",
        "KV_CACHE_DTYPE": "" if profile.target_kv_cache == "nvfp4" else profile.target_kv_cache,
        "USE_HOST_NCCL": "1",
        "KERNEL_PATCH": "1",
        "Q38_PROFILE": profile.name,
    }


def build_launch_plan(
    profile: EngineProfile,
    *,
    reference_recipe: Path | str = DEFAULT_REFERENCE_RECIPE,
    host: str = "0.0.0.0",
    port: int = 8888,
    dist_port: int = 26400,
) -> LaunchPlan:
    recipe = Path(reference_recipe).expanduser()
    compatible, note = _reference_compatibility(profile)
    return LaunchPlan(
        profile=profile.normalized(redact=True),
        reference_recipe=str(recipe),
        reference_compatible=compatible,
        compatibility_note=note,
        environment=reference_environment(profile, host=host, port=port, dist_port=dist_port),
        command=("bash", str(recipe), "serve"),
    )


def _write_state(payload: Mapping[str, Any]) -> None:
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    temporary = STATE_FILE.with_suffix(".tmp")
    temporary.write_text(json.dumps(redact(dict(payload)), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(STATE_FILE)


def read_state() -> dict[str, Any] | None:
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return None


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def start(
    profile: EngineProfile,
    *,
    reference_recipe: Path | str = DEFAULT_REFERENCE_RECIPE,
    host: str = "0.0.0.0",
    port: int = 8888,
    dist_port: int = 26400,
    dry_run: bool = False,
    allow_incompatible: bool = False,
) -> LaunchPlan:
    plan = build_launch_plan(
        profile,
        reference_recipe=reference_recipe,
        host=host,
        port=port,
        dist_port=dist_port,
    )
    if dry_run:
        return plan
    if not plan.reference_compatible and not allow_incompatible:
        raise EngineError(f"refusing unsafe profile mapping: {plan.compatibility_note}")
    recipe = Path(plan.reference_recipe)
    if not recipe.is_file():
        raise EngineError(f"reference recipe not found: {recipe}; use --dry-run or --reference-recipe")
    state = read_state()
    if state and isinstance(state.get("pid"), int) and _pid_alive(state["pid"]):
        raise EngineError(f"q38-engine already owns a live launcher process ({state['pid']})")
    environment = os.environ.copy()
    environment.update(plan.environment)
    process = subprocess.Popen(
        list(plan.command),
        cwd=str(recipe.parent),
        env=environment,
        start_new_session=True,
    )
    _write_state(
        {
            "pid": process.pid,
            "mode": "reference",
            "started_at": time.time(),
            "profile": profile.name,
            "command": list(plan.command),
            "environment": plan.environment,
            "reference_compatible": plan.reference_compatible,
        }
    )
    try:
        returncode = process.wait()
    except KeyboardInterrupt:
        process.terminate()
        process.wait(timeout=10)
        raise
    if returncode != 0:
        try:
            STATE_FILE.unlink()
        except FileNotFoundError:
            pass
        raise EngineError(f"reference recipe exited with status {returncode}")
    # start.sh returns after both containers are ready. Keep ownership state so
    # a later `q38-engine stop` can still call its explicit stop subcommand.
    _write_state(
        {
            "pid": None,
            "mode": "reference",
            "status": "ready",
            "started_at": time.time(),
            "profile": profile.name,
            "command": list(plan.command),
            "environment": plan.environment,
            "reference_recipe": plan.reference_recipe,
            "reference_compatible": plan.reference_compatible,
        }
    )
    return plan


def stop(*, timeout: float = 20.0, dry_run: bool = False) -> dict[str, Any]:
    state = read_state()
    if not state:
        return {"status": "not-running", "reason": "no q38-engine launcher state"}
    pid = state.get("pid")
    if state.get("mode") == "reference" and state.get("reference_recipe"):
        if dry_run:
            return {"status": "would-stop", "mode": "reference", "profile": state.get("profile")}
        if isinstance(pid, int) and _pid_alive(pid):
            os.killpg(pid, signal.SIGTERM)
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline and _pid_alive(pid):
                time.sleep(0.1)
        recipe = Path(str(state["reference_recipe"]))
        if not recipe.is_file():
            raise EngineError(f"reference recipe not found while stopping: {recipe}")
        completed = subprocess.run(["bash", str(recipe), "stop"], cwd=str(recipe.parent), text=True, capture_output=True)
        try:
            STATE_FILE.unlink()
        except FileNotFoundError:
            pass
        if completed.returncode != 0:
            raise EngineError(f"reference stop failed: {completed.stderr[-1000:]}")
        return {"status": "stopped", "mode": "reference", "profile": state.get("profile"), "output": completed.stdout[-2000:]}
    if not isinstance(pid, int) or not _pid_alive(pid):
        try:
            STATE_FILE.unlink()
        except FileNotFoundError:
            pass
        return {"status": "stale-state", "pid": pid}
    if dry_run:
        return {"status": "would-stop", "pid": pid, "profile": state.get("profile")}
    os.killpg(pid, signal.SIGTERM)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and _pid_alive(pid):
        time.sleep(0.1)
    if _pid_alive(pid):
        os.killpg(pid, signal.SIGKILL)
    try:
        STATE_FILE.unlink()
    except FileNotFoundError:
        pass
    return {"status": "stopped", "pid": pid, "profile": state.get("profile")}


def endpoint_status(*, base_url: str, api_key: str | None = None, timeout: float = 3.0) -> dict[str, Any]:
    normalized = base_url.rstrip("/")
    url = normalized + ("/models" if normalized.endswith("/v1") else "/v1/models")
    request = urllib.request.Request(url, method="GET")
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8", errors="replace")
            data = json.loads(body) if body else {}
            load = _load_status(base_url=base_url, api_key=api_key, timeout=timeout)
            metrics = _metrics_status(base_url=base_url, api_key=api_key, timeout=timeout)
            health = _health_status(base_url=base_url, api_key=api_key, timeout=timeout)
            return {
                "ready": bool(health.get("healthy")),
                "api_reachable": True,
                "http_status": response.status,
                "models": data.get("data", []),
                "load": load,
                "metrics": metrics,
                "health": health,
            }
    except urllib.error.HTTPError as exc:
        return {"ready": False, "http_status": exc.code, "error": str(exc)}
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
        return {"ready": False, "error": str(exc)}


def _load_status(*, base_url: str, api_key: str | None, timeout: float) -> Any:
    normalized = base_url.rstrip("/")
    root = normalized[:-3] if normalized.endswith("/v1") else normalized
    request = urllib.request.Request(root + "/get_load", method="GET")
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            value = json.loads(response.read().decode("utf-8", errors="replace"))
            return value
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError):
        return None


def _metrics_status(*, base_url: str, api_key: str | None, timeout: float) -> dict[str, Any]:
    """Fetch a bounded scalar view of the provider metrics endpoint."""

    normalized = base_url.rstrip("/")
    root = normalized[:-3] if normalized.endswith("/v1") else normalized
    request = urllib.request.Request(root + "/metrics", method="GET")
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            text = response.read().decode("utf-8", errors="replace")
        values = parse_prometheus(text)
        selected = {
            name: value
            for name, value in values.items()
            if any(fragment in name.lower() for fragment in (
                "token_zero", "quarantine", "accept", "cache_hit", "eager_fallback", "state_slot",
                # Mamba metrics expose the runtime state-pool occupancy.  The
                # configured request ceiling can be larger than the effective
                # cap after SGLang sizes the recurrent cache, so surface these
                # gauges in status instead of reporting only profile intent.
                "mamba", "num_running_reqs", "max_running_requests",
                "queue", "ttft",
            ))
        }
        configured = find_metric(values, "max_running_requests")
        if configured is None:
            # The Q38 adapter exports the semantically clearer gauge name;
            # retain compatibility with SGLang/provider spellings above.
            configured = find_metric(values, "configured", "request", "ceiling")
        effective = find_metric(values, "effective", "state", "slot")
        return {
            "available": True,
            "sample_count": len(values),
            "selected": selected,
            "capacity": {
                "configured_request_ceiling": int(configured) if configured is not None and configured.is_integer() else None,
                "effective_state_slot_capacity": int(effective) if effective is not None and effective.is_integer() else None,
                "observed": effective is not None,
                "source": "provider-metrics" if effective is not None else "provider-metrics-unobservable",
            },
            "text_sha256": sha256_text(text),
        }
    except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, OSError) as exc:
        return {"available": False, "error": str(exc)}


def _health_status(*, base_url: str, api_key: str | None, timeout: float) -> dict[str, Any]:
    """Probe the runtime health endpoint, including non-2xx heartbeat failures."""

    normalized = base_url.rstrip("/")
    root = normalized[:-3] if normalized.endswith("/v1") else normalized
    request = urllib.request.Request(root + "/health", method="GET")
    if api_key:
        request.add_header("Authorization", f"Bearer {api_key}")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8", errors="replace")[:1000]
            return {"available": True, "healthy": 200 <= response.status < 300, "http_status": response.status, "body": body}
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:1000]
        return {"available": True, "healthy": False, "http_status": exc.code, "error": detail or str(exc)}
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return {"available": False, "healthy": False, "error": str(exc)}


def infer_generation_state(log_file: Path | str | None = None) -> str:
    """Infer pause/continue from an operator log without equating idle with paused."""

    path = Path(log_file) if log_file else DEFAULT_REFERENCE_RECIPE.parent / ".sglang.log"
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return "unknown"
    for line in reversed(lines):
        if "POST /pause_generation" in line:
            return "paused"
        if "POST /continue_generation" in line:
            return "serving"
    return "unknown"


def status(*, base_url: str = "http://127.0.0.1:8888/v1", api_key: str | None = None, log_file: Path | str | None = None) -> dict[str, Any]:
    state = read_state()
    payload: dict[str, Any] = {
        "launcher": state or {"status": "not-owned"},
        "process_alive": bool(state and isinstance(state.get("pid"), int) and _pid_alive(state["pid"])),
    }
    payload["api"] = endpoint_status(base_url=base_url, api_key=api_key)
    payload["generation_state"] = infer_generation_state(log_file)
    if payload["api"].get("ready"):
        payload["serving_state"] = "paused" if payload["generation_state"] == "paused" else "ready"
    elif payload["api"].get("api_reachable"):
        payload["serving_state"] = "degraded"
    elif payload["process_alive"]:
        payload["serving_state"] = "starting-or-paused"
    else:
        payload["serving_state"] = "stopped"
    return payload


def audit_artifact(profile: EngineProfile, *, plan: LaunchPlan, output_dir: Path | str | None = None) -> Path | None:
    if output_dir is None:
        return None
    return write_artifact(output_dir, f"launch-{profile.name}.json", {"profile": profile.normalized(), "plan": asdict(plan)})
