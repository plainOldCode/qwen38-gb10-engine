"""Typed profile resolution and safe translation to SGLang arguments.

Profiles are JSON so they can be reviewed and hashed without introducing a
configuration dependency into the runtime image.  Environment variables may
override only deployment values (image, model path, endpoint, API key); the
isolation dimensions remain profile-owned unless ``Q38_ALLOW_PROFILE_OVERRIDE``
is explicitly set by an operator during a local experiment.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, replace
from importlib.resources import files as resource_files
from pathlib import Path
from typing import Any, Mapping, Sequence

from .errors import ProfileError


REPO_ROOT = Path(__file__).resolve().parents[2]
_SOURCE_PROFILE_DIR = REPO_ROOT / "profiles"
try:
    _PACKAGED_PROFILE_DIR = Path(str(resource_files("profiles")))
except (ModuleNotFoundError, TypeError):  # source checkout without package metadata
    _PACKAGED_PROFILE_DIR = _SOURCE_PROFILE_DIR
DEFAULT_PROFILE_DIR = _SOURCE_PROFILE_DIR if _SOURCE_PROFILE_DIR.exists() else _PACKAGED_PROFILE_DIR
NATIVE_CONTEXT = 262_144
PROFILES = (
    "a0-oracle",
    "a1-nextn-eager",
    "a2-target-graph",
    "a3-nextn-graph",
    "a4-nextn-radix-eager",
    "a5-production-fp8",
    "a6-nvfp4-kv-experimental",
)


@dataclass(frozen=True)
class EngineProfile:
    """A fully resolved, validated serving configuration."""

    name: str
    description: str
    image: str
    model_id: str
    model_path: str
    served_model_name: str
    context_length: int
    max_running_requests: int
    mem_fraction_static: float
    chunked_prefill_size: int
    decode_graph: bool
    speculative: bool
    radix_reuse: bool
    target_kv_cache: str
    draft_kv_cache: str
    state_slot_capacity: int | None = None
    speculative_num_steps: int = 3
    speculative_eagle_topk: int = 1
    speculative_num_draft_tokens: int = 4
    speculative_attention_mode: str = "prefill"
    speculative_rejection_sampling: bool = False
    # Mia's production recipe keeps both NEXTN acceptance thresholds at 1.0.
    # They are profile-owned so an A/B run cannot inherit a stale shell value.
    speculative_accept_threshold_single: float = 1.0
    speculative_accept_threshold_acc: float = 1.0
    attention_backend: str = "flashinfer"
    sampling_backend: str = "flashinfer"
    reasoning_parser: str = "auto"
    tool_call_parser: str = "auto"
    mamba_ssm_dtype: str = "float32"
    mamba_radix_cache_strategy: str = "extra_buffer"
    mamba_track_interval: int = 64
    mamba_full_memory_ratio: float | None = 0.30
    cuda_graph_bs_decode: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16)
    allow_auto_truncate: bool = False
    enable_metrics: bool = True
    enable_cache_report: bool = True
    gpu_clock_mhz: int = 2000
    nnodes: int = 2
    tp_size: int = 2
    extra_args: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def is_experimental(self) -> bool:
        return self.name == "a6-nvfp4-kv-experimental" or self.target_kv_cache == "nvfp4"

    @property
    def native_context(self) -> bool:
        return self.context_length <= NATIVE_CONTEXT

    @property
    def effective_state_slot_capacity(self) -> int:
        """Capacity reserved for persistent GDN/draft state.

        A profile may reserve fewer slots than the admission ceiling when a
        future runtime has a separate state-pool limit.  The initial profiles
        intentionally use the request ceiling until measured capacity is
        available.
        """

        return self.state_slot_capacity if self.state_slot_capacity is not None else self.max_running_requests

    def validate(self) -> "EngineProfile":
        if not self.name:
            raise ProfileError("profile name must not be empty")
        if self.context_length < 1 or self.context_length > 1_048_576:
            raise ProfileError("context_length must be in [1, 1048576]")
        if self.context_length > NATIVE_CONTEXT and not self.metadata.get("allow_yarn", False):
            raise ProfileError(
                f"{self.name}: context above native {NATIVE_CONTEXT} requires allow_yarn metadata"
            )
        if not 0.1 <= self.mem_fraction_static <= 0.99:
            raise ProfileError("mem_fraction_static must be in [0.1, 0.99]")
        if self.max_running_requests < 1:
            raise ProfileError("max_running_requests must be positive")
        if self.state_slot_capacity is not None and not 1 <= self.state_slot_capacity <= self.max_running_requests:
            raise ProfileError("state_slot_capacity must be in [1, max_running_requests]")
        if self.nnodes != 2 or self.tp_size != 2:
            raise ProfileError("the first engine release is fixed to TP=2 across two nodes")
        if self.gpu_clock_mhz != 2000:
            raise ProfileError("all comparison profiles must keep the intentional 2000 MHz cap")
        if self.target_kv_cache not in {"fp8_e4m3", "bf16", "nvfp4"}:
            raise ProfileError(f"unsupported target KV format: {self.target_kv_cache}")
        if self.draft_kv_cache not in {"fp8_e4m3", "bf16", "nvfp4"}:
            raise ProfileError(f"unsupported draft KV format: {self.draft_kv_cache}")
        if self.target_kv_cache == "nvfp4" and not self.is_experimental:
            raise ProfileError("NVFP4 KV is quarantined and may only be used by A6")
        if self.speculative_num_steps < 1 or self.speculative_num_draft_tokens < 1:
            raise ProfileError("speculative step/token counts must be positive")
        if self.speculative_eagle_topk != 1:
            raise ProfileError("Qwen NEXTN production path currently supports eagle topk=1")
        for name, value in (
            ("speculative_accept_threshold_single", self.speculative_accept_threshold_single),
            ("speculative_accept_threshold_acc", self.speculative_accept_threshold_acc),
        ):
            if not 0.0 <= value <= 1.0:
                raise ProfileError(f"{name} must be in [0, 1]")
        if self.speculative and self.speculative_num_draft_tokens < self.speculative_num_steps:
            raise ProfileError("draft token capacity must cover speculative steps")
        if not self.decode_graph and self.cuda_graph_bs_decode:
            # Keeping the bucket list in a graph-off profile is harmless but
            # makes normalized output misleading and hides accidental enables.
            object.__setattr__(self, "cuda_graph_bs_decode", ())
        return self

    def normalized(self, *, redact: bool = True) -> dict[str, Any]:
        """Return deterministic JSON-safe settings for logs and manifests."""

        data = {
            "name": self.name,
            "description": self.description,
            "image": self.image,
            "model_id": self.model_id,
            "model_path": self.model_path,
            "served_model_name": self.served_model_name,
            "context_length": self.context_length,
            "max_running_requests": self.max_running_requests,
            "state_slot_capacity": self.effective_state_slot_capacity,
            "mem_fraction_static": self.mem_fraction_static,
            "chunked_prefill_size": self.chunked_prefill_size,
            "decode_graph": self.decode_graph,
            "speculative": self.speculative,
            "radix_reuse": self.radix_reuse,
            "target_kv_cache": self.target_kv_cache,
            "draft_kv_cache": self.draft_kv_cache,
            "speculative_num_steps": self.speculative_num_steps if self.speculative else 0,
            "speculative_eagle_topk": self.speculative_eagle_topk if self.speculative else 0,
            "speculative_num_draft_tokens": self.speculative_num_draft_tokens if self.speculative else 0,
            "speculative_attention_mode": self.speculative_attention_mode if self.speculative else "off",
            "speculative_rejection_sampling": self.speculative_rejection_sampling if self.speculative else False,
            "speculative_accept_threshold_single": self.speculative_accept_threshold_single if self.speculative else 0.0,
            "speculative_accept_threshold_acc": self.speculative_accept_threshold_acc if self.speculative else 0.0,
            "attention_backend": self.attention_backend,
            "sampling_backend": self.sampling_backend,
            "reasoning_parser": self.reasoning_parser,
            "tool_call_parser": self.tool_call_parser,
            "mamba_ssm_dtype": self.mamba_ssm_dtype,
            "mamba_radix_cache_strategy": self.mamba_radix_cache_strategy if self.radix_reuse else "disabled",
            "mamba_track_interval": self.mamba_track_interval,
            "mamba_full_memory_ratio": self.mamba_full_memory_ratio,
            "cuda_graph_bs_decode": list(self.cuda_graph_bs_decode),
            "allow_auto_truncate": self.allow_auto_truncate,
            "enable_metrics": self.enable_metrics,
            "enable_cache_report": self.enable_cache_report,
            "gpu_clock_mhz": self.gpu_clock_mhz,
            "nnodes": self.nnodes,
            "tp_size": self.tp_size,
            "extra_args": list(self.extra_args),
            "metadata": dict(self.metadata),
        }
        if redact:
            # The profile schema never contains credentials, but this protects
            # future additions from leaking obvious secret-shaped keys.
            for key in list(data):
                if any(word in key.lower() for word in ("token", "secret", "password", "api_key")):
                    if key == "speculative_num_draft_tokens":
                        continue
                    data[key] = "<redacted>"
        return data

    def sglang_args(self, *, model_path: str | None = None, host: str = "0.0.0.0", port: int = 8888) -> list[str]:
        """Build an argv list, never a shell string, for ``launch_server``."""

        path = model_path or self.model_path
        args = [
            "--model-path", path,
            "--served-model-name", self.served_model_name,
            "--trust-remote-code",
            "--tp-size", str(self.tp_size),
            "--quantization", "modelopt_fp4",
            "--attention-backend", self.attention_backend,
            "--page-size", "64",
            "--mamba-ssm-dtype", self.mamba_ssm_dtype,
            "--mamba-track-interval", str(self.mamba_track_interval),
            "--mem-fraction-static", str(self.mem_fraction_static),
            "--chunked-prefill-size", str(self.chunked_prefill_size),
            "--max-running-requests", str(self.max_running_requests),
            "--context-length", str(self.context_length),
            "--sampling-backend", self.sampling_backend,
            "--reasoning-parser", self.reasoning_parser,
            "--tool-call-parser", self.tool_call_parser,
            "--disable-prefill-cuda-graph",
            "--host", host,
            "--port", str(port),
        ]
        if self.enable_metrics:
            args.append("--enable-metrics")
        if self.enable_cache_report:
            args.append("--enable-cache-report")
        if self.target_kv_cache == "nvfp4":
            args += ["--kv-cache-dtype", "nvfp4"]
        else:
            args += ["--kv-cache-dtype", self.target_kv_cache]
        if self.speculative:
            args += [
                "--speculative-algorithm", "NEXTN",
                "--speculative-num-steps", str(self.speculative_num_steps),
                "--speculative-eagle-topk", str(self.speculative_eagle_topk),
                "--speculative-num-draft-tokens", str(self.speculative_num_draft_tokens),
                "--speculative-attention-mode", self.speculative_attention_mode,
                "--speculative-accept-threshold-single", str(self.speculative_accept_threshold_single),
                "--speculative-accept-threshold-acc", str(self.speculative_accept_threshold_acc),
            ]
            if self.speculative_rejection_sampling:
                args.append("--speculative-use-rejection-sampling")
            if self.draft_kv_cache != self.target_kv_cache:
                args += ["--speculative-draft-kv-cache-dtype", self.draft_kv_cache]
        # Omission, rather than a made-up sentinel such as ``NONE``, is the
        # SGLang contract for a target-only run.
        if self.radix_reuse:
            args += ["--mamba-radix-cache-strategy", self.mamba_radix_cache_strategy]
        else:
            args += ["--disable-radix-cache"]
        if self.mamba_full_memory_ratio is not None:
            args += ["--mamba-full-memory-ratio", str(self.mamba_full_memory_ratio)]
        if self.decode_graph:
            args += ["--cuda-graph-bs-decode", *map(str, self.cuda_graph_bs_decode)]
        else:
            args += ["--cuda-graph-backend-decode=disabled"]
        if self.allow_auto_truncate:
            args.append("--allow-auto-truncate")
        args.extend(self.extra_args)
        return args


def _coerce(raw: Mapping[str, Any], *, profile_dir: Path) -> EngineProfile:
    allowed = {field.name for field in EngineProfile.__dataclass_fields__.values()}
    unknown = set(raw) - allowed
    if unknown:
        raise ProfileError(f"unknown profile keys: {', '.join(sorted(unknown))}")
    values = dict(raw)
    default_graph_buckets = EngineProfile.__dataclass_fields__["cuda_graph_bs_decode"].default
    values["cuda_graph_bs_decode"] = tuple(
        int(x) for x in values.get("cuda_graph_bs_decode", default_graph_buckets)
    )
    values["extra_args"] = tuple(str(x) for x in values.get("extra_args", ()))
    values.setdefault("model_path", "/root/.cache/huggingface/hub/models--RadixArk--Qwen3.8-Flash-Next-NVFP4/snapshots/7b719225242aacd3dbd3f9407468c2ee9a9d2594")
    # Environment deployment overrides are applied only by ``resolve_profile``;
    # loading a versioned JSON profile must remain deterministic.
    values.setdefault("image", "qwen38-gb10-engine:local")
    values.setdefault("model_id", "RadixArk/Qwen3.8-Flash-Next-NVFP4")
    values.setdefault("served_model_name", "Qwen3.8-Flash-Next-NVFP4")
    values.setdefault("nnodes", 2)
    values.setdefault("tp_size", 2)
    values.setdefault("gpu_clock_mhz", 2000)
    profile = EngineProfile(**values).validate()
    return profile


def load_profile(name: str, profile_dir: Path | str | None = None) -> EngineProfile:
    """Load and validate a named JSON profile."""

    if name not in PROFILES:
        raise ProfileError(f"unknown profile {name!r}; choose one of {', '.join(PROFILES)}")
    directory = Path(profile_dir) if profile_dir is not None else DEFAULT_PROFILE_DIR
    path = directory / f"{name}.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ProfileError(f"profile file missing: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ProfileError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ProfileError(f"profile root must be an object: {path}")
    return _coerce(raw, profile_dir=directory)


def resolve_profile(name: str, *, profile_dir: Path | str | None = None, environ: Mapping[str, str] | None = None) -> EngineProfile:
    """Resolve deployment-only environment overrides and revalidate.

    Isolation knobs are intentionally not environment-overridable by default.
    This prevents a production launch from silently changing graph/KV/spec
    behavior because an old shell exported a tuning variable.
    """

    env = dict(os.environ if environ is None else environ)
    profile = load_profile(name, profile_dir)
    overrides = {
        "image": env.get("Q38_IMAGE"),
        "model_path": env.get("Q38_MODEL_PATH"),
        "served_model_name": env.get("Q38_SERVED_MODEL_NAME"),
    }
    overrides = {key: value for key, value in overrides.items() if value}
    if env.get("Q38_ALLOW_PROFILE_OVERRIDE") == "1":
        if "Q38_CONTEXT_LENGTH" in env:
            overrides["context_length"] = int(env["Q38_CONTEXT_LENGTH"])
        if "Q38_MAX_RUNNING_REQUESTS" in env:
            overrides["max_running_requests"] = int(env["Q38_MAX_RUNNING_REQUESTS"])
    return replace(profile, **overrides).validate()


def profile_names() -> Sequence[str]:
    return PROFILES
