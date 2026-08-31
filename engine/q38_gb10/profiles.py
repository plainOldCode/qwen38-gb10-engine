"""Typed profile resolution and safe translation to SGLang arguments.

Profiles are JSON so they can be reviewed and hashed without introducing a
configuration dependency into the runtime image.  Environment variables may
override only deployment values (image, model path, endpoint, API key); the
isolation dimensions remain profile-owned unless ``Q38_ALLOW_PROFILE_OVERRIDE``
is explicitly set by an operator during a local experiment.
"""

from __future__ import annotations

import json
import math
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
    "a7-production-graph-safe",
    "a8-nextn-draft-eager",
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
    # Long speculative prefills can share mutable GDN/QSA state while the
    # scheduler is still assembling the next request.  A value of ``None``
    # preserves SGLang's default batching; a positive value is an explicit
    # admission bound used by containment profiles.
    prefill_max_requests: int | None = None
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
    # Qwen NEXTN must not eagerly materialize a Mamba/GDN checkpoint before
    # the target knows how many draft tokens were accepted.  Under LRU
    # pressure the eager strategy can recycle a state-bearing radix node and
    # leave the draft/target pair desynchronized (the token-ID-0 failure
    # reported in SGLang #36537).  Keep the safer lazy strategy as the default;
    # the eager strategy remains available only for an explicit A/B arm.
    mamba_radix_cache_strategy: str = "extra_buffer_lazy"
    mamba_track_interval: int = 64
    mamba_full_memory_ratio: float | None = 0.30
    cuda_graph_bs_decode: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16)
    cuda_graph_extend_to_max: bool = True
    allow_auto_truncate: bool = False
    enable_metrics: bool = True
    enable_cache_report: bool = True
    gpu_clock_mhz: int = 2000
    nnodes: int = 2
    tp_size: int = 2
    # CUDA Graph ownership is split because Qwen NEXTN has an independent
    # draft-decode capture in addition to the target verify graph.  The
    # profile, rather than a shell variable, owns this safety decision.  The
    # defaults preserve the vendor behavior; a containment profile can keep
    # target graphs while forcing draft decode eager until upstream repairs
    # the generic graph/state interaction.
    draft_decode_graph: bool = True
    target_verify_graph: bool = True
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

    @property
    def effective_cuda_graph_buckets(self) -> tuple[int, ...]:
        """Return graph buckets covering the configured admission ceiling.

        The vendor recipe starts with a memory-safe ladder through 16 and
        extends it at 20/24/28/... when ``max_running_requests`` is larger.
        Keeping that extension in the typed profile prevents C17+ requests
        from silently falling back to eager decode in the production arm.
        """

        if not self.decode_graph:
            return ()
        buckets = list(dict.fromkeys(int(value) for value in self.cuda_graph_bs_decode if int(value) > 0))
        if self.cuda_graph_extend_to_max:
            top = max(buckets, default=0)
            for candidate in (20, 24, 28, 32, 40, 48):
                if top < candidate < self.max_running_requests:
                    buckets.append(candidate)
            if self.max_running_requests > top:
                buckets.append(self.max_running_requests)
        return tuple(dict.fromkeys(sorted(buckets)))

    def validate(self) -> "EngineProfile":
        if not isinstance(self.name, str) or not self.name:
            raise ProfileError("profile name must not be empty")
        for field_name in ("description", "image", "model_id", "model_path", "served_model_name"):
            if not isinstance(getattr(self, field_name), str) or not getattr(self, field_name):
                raise ProfileError(f"{field_name} must be a non-empty string")
        if not isinstance(self.metadata, Mapping):
            raise ProfileError("metadata must be an object")
        if isinstance(self.context_length, bool) or not isinstance(self.context_length, int):
            raise ProfileError("context_length must be an integer")
        if self.context_length < 1 or self.context_length > 1_048_576:
            raise ProfileError("context_length must be in [1, 1048576]")
        if self.context_length > NATIVE_CONTEXT and not self.metadata.get("allow_yarn", False):
            raise ProfileError(
                f"{self.name}: context above native {NATIVE_CONTEXT} requires allow_yarn metadata"
            )
        if not isinstance(self.mem_fraction_static, (int, float)) or isinstance(self.mem_fraction_static, bool) or not math.isfinite(float(self.mem_fraction_static)) or not 0.1 <= self.mem_fraction_static <= 0.99:
            raise ProfileError("mem_fraction_static must be in [0.1, 0.99]")
        if isinstance(self.chunked_prefill_size, bool) or not isinstance(self.chunked_prefill_size, int) or self.chunked_prefill_size < 1:
            raise ProfileError("chunked_prefill_size must be positive")
        if self.prefill_max_requests is not None and (
            isinstance(self.prefill_max_requests, bool)
            or not isinstance(self.prefill_max_requests, int)
            or self.prefill_max_requests < 1
            or self.prefill_max_requests > self.max_running_requests
        ):
            raise ProfileError("prefill_max_requests must be in [1, max_running_requests] when set")
        if not isinstance(self.cuda_graph_extend_to_max, bool):
            raise ProfileError("cuda_graph_extend_to_max must be a boolean")
        if isinstance(self.max_running_requests, bool) or not isinstance(self.max_running_requests, int) or self.max_running_requests < 1:
            raise ProfileError("max_running_requests must be positive")
        if self.state_slot_capacity is not None and (
            isinstance(self.state_slot_capacity, bool)
            or not isinstance(self.state_slot_capacity, int)
            or not 1 <= self.state_slot_capacity <= self.max_running_requests
        ):
            raise ProfileError("state_slot_capacity must be in [1, max_running_requests]")
        if (
            isinstance(self.nnodes, bool)
            or not isinstance(self.nnodes, int)
            or isinstance(self.tp_size, bool)
            or not isinstance(self.tp_size, int)
            or self.nnodes != 2
            or self.tp_size != 2
        ):
            raise ProfileError("the first engine release is fixed to TP=2 across two nodes")
        if isinstance(self.gpu_clock_mhz, bool) or not isinstance(self.gpu_clock_mhz, int) or self.gpu_clock_mhz != 2000:
            raise ProfileError("all comparison profiles must keep the intentional 2000 MHz cap")
        if not isinstance(self.draft_decode_graph, bool):
            raise ProfileError("draft_decode_graph must be a boolean")
        if not isinstance(self.target_verify_graph, bool):
            raise ProfileError("target_verify_graph must be a boolean")
        if self.target_kv_cache not in {"fp8_e4m3", "bf16", "nvfp4"}:
            raise ProfileError(f"unsupported target KV format: {self.target_kv_cache}")
        if self.draft_kv_cache not in {"fp8_e4m3", "bf16", "nvfp4"}:
            raise ProfileError(f"unsupported draft KV format: {self.draft_kv_cache}")
        if self.speculative_attention_mode not in {"prefill", "decode"}:
            raise ProfileError("speculative_attention_mode must be prefill or decode")
        if isinstance(self.mamba_track_interval, bool) or not isinstance(self.mamba_track_interval, int) or self.mamba_track_interval < 1:
            raise ProfileError("mamba_track_interval must be positive")
        if self.mamba_full_memory_ratio is not None and (
            not math.isfinite(float(self.mamba_full_memory_ratio))
            or not 0.0 < float(self.mamba_full_memory_ratio) <= 1.0
        ):
            raise ProfileError("mamba_full_memory_ratio must be in (0, 1]")
        if self.mamba_radix_cache_strategy not in {"auto", "no_buffer", "extra_buffer", "extra_buffer_lazy"}:
            raise ProfileError("unsupported mamba_radix_cache_strategy")
        if self.target_kv_cache == "nvfp4" and self.name != "a6-nvfp4-kv-experimental":
            raise ProfileError("NVFP4 KV is quarantined and may only be used by A6")
        if self.name == "a6-nvfp4-kv-experimental" and self.target_kv_cache != "nvfp4":
            raise ProfileError("A6 is reserved for the quarantined NVFP4 KV experiment")
        if isinstance(self.speculative_num_steps, bool) or not isinstance(self.speculative_num_steps, int) or isinstance(self.speculative_num_draft_tokens, bool) or not isinstance(self.speculative_num_draft_tokens, int) or self.speculative_num_steps < 1 or self.speculative_num_draft_tokens < 1:
            raise ProfileError("speculative step/token counts must be positive")
        if isinstance(self.speculative_eagle_topk, bool) or not isinstance(self.speculative_eagle_topk, int) or self.speculative_eagle_topk != 1:
            raise ProfileError("Qwen NEXTN production path currently supports eagle topk=1")
        for name, value in (
            ("speculative_accept_threshold_single", self.speculative_accept_threshold_single),
            ("speculative_accept_threshold_acc", self.speculative_accept_threshold_acc),
        ):
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(float(value)) or not 0.0 <= value <= 1.0:
                raise ProfileError(f"{name} must be in [0, 1]")
        if self.speculative and self.speculative_num_draft_tokens < self.speculative_num_steps:
            raise ProfileError("draft token capacity must cover speculative steps")
        try:
            graph_buckets = tuple(
                value if isinstance(value, int) and not isinstance(value, bool) else int(value)
                for value in self.cuda_graph_bs_decode
            )
        except (TypeError, ValueError) as exc:
            raise ProfileError("cuda_graph_bs_decode must contain integers") from exc
        if any(isinstance(value, bool) or not isinstance(value, int) for value in self.cuda_graph_bs_decode):
            raise ProfileError("cuda_graph_bs_decode must contain integers")
        if any(value < 1 for value in graph_buckets) or len(set(graph_buckets)) != len(graph_buckets):
            raise ProfileError("cuda_graph_bs_decode must contain unique positive buckets")
        if tuple(sorted(graph_buckets)) != graph_buckets:
            raise ProfileError("cuda_graph_bs_decode must be sorted")
        object.__setattr__(self, "cuda_graph_bs_decode", graph_buckets)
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
            "prefill_max_requests": self.prefill_max_requests,
            "decode_graph": self.decode_graph,
            "draft_decode_graph": self.effective_draft_decode_graph,
            "target_verify_graph": self.effective_target_verify_graph,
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
            "cuda_graph_bs_decode": list(self.effective_cuda_graph_buckets),
            "cuda_graph_extend_to_max": self.cuda_graph_extend_to_max,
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

    @property
    def effective_draft_decode_graph(self) -> bool:
        """Whether the profile permits the independent NEXTN draft graph."""

        return bool(self.decode_graph and self.speculative and self.draft_decode_graph)

    @property
    def effective_target_verify_graph(self) -> bool:
        """Whether the profile permits the target verify CUDA Graph."""

        return bool(self.decode_graph and self.target_verify_graph)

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
        if self.prefill_max_requests is not None:
            args += ["--prefill-max-requests", str(self.prefill_max_requests)]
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
            args += ["--cuda-graph-bs-decode", *map(str, self.effective_cuda_graph_buckets)]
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
    raw_graph_buckets = values.get("cuda_graph_bs_decode", default_graph_buckets)
    if raw_graph_buckets is None:
        raw_graph_buckets = default_graph_buckets
    if isinstance(raw_graph_buckets, (str, bytes)):
        raise ProfileError("cuda_graph_bs_decode must be a sequence of integers")
    try:
        raw_graph_buckets = tuple(raw_graph_buckets)
    except TypeError as exc:
        raise ProfileError("cuda_graph_bs_decode must be a sequence of integers") from exc
    if any(isinstance(value, bool) or not isinstance(value, int) for value in raw_graph_buckets):
        raise ProfileError("cuda_graph_bs_decode must contain integers")
    values["cuda_graph_bs_decode"] = raw_graph_buckets
    raw_extra_args = values.get("extra_args", ())
    if raw_extra_args is None:
        raw_extra_args = ()
    if isinstance(raw_extra_args, (str, bytes)):
        raise ProfileError("extra_args must be a sequence of strings")
    try:
        raw_extra_args = tuple(raw_extra_args)
    except TypeError as exc:
        raise ProfileError("extra_args must be a sequence of strings") from exc
    if any(not isinstance(value, str) for value in raw_extra_args):
        raise ProfileError("extra_args must contain strings")
    values["extra_args"] = raw_extra_args
    if values.get("metadata") is None:
        values["metadata"] = {}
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
        for env_name, field_name in (("Q38_CONTEXT_LENGTH", "context_length"), ("Q38_MAX_RUNNING_REQUESTS", "max_running_requests")):
            if env_name not in env:
                continue
            try:
                overrides[field_name] = int(env[env_name])
            except (TypeError, ValueError) as exc:
                raise ProfileError(f"{env_name} must be an integer") from exc
    return replace(profile, **overrides).validate()


def profile_names() -> Sequence[str]:
    return PROFILES
