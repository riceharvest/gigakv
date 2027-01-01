"""vLLM V1 out-of-tree registration for GigaKV (and compat ManifoldKV) KV-cache dtypes.

Goal: on **stock** vLLM, `pip install 'gigakv[vllm]'` is enough to turn on a
GigaKV KV cache -- no vLLM fork, no source patch, no rebuild::

    gigakv-serve Qwen/Qwen3-30B-A3B-Instruct-2507 --kv-cache-dtype giga_5b5b --profile enterprise

How registration works
----------------------
vLLM loads every entry point in the `vllm.general_plugins` group at import time
(see `vllm.plugins.load_general_plugins`).  `pyproject.toml` in this repo points
that entry point at :func:`register`, so an install alone is enough.  `register()`
then tries, in order:

1. an **upstream pluggable `kv_cache_dtype` hook** -- a
   `register_kv_cache_dtype(...)` callable exported by `vllm.config.cache`,
   `vllm.utils.torch_utils` or `vllm.v1.kv_cache_interface` (namespacing of the
   hook has moved between vLLM releases, so all three are probed and its call
   convention -- `(name, handler)`, `(name) -> decorator`, or `(handler)` -- is
   detected with :mod:`inspect`).  When the release also exposes
   `KVQuantMode.CUSTOM`, the handler is tagged with `kv_quant_mode`;
2. a **documented fallback** -- teach `STR_DTYPE_TO_TORCH_DTYPE` about the
   `manifold_*` names so `--kv-cache-dtype manifold_4b2b` is accepted by
   `CacheConfig` instead of `KeyError`-ing, and keep the handlers in
   :func:`handlers`.  The packed pages then still need the ManifoldKV attention
   implementation (shipped in-tree by
   `vllm-project/vllm#72859`), which this package's `vllm_backend` module
   exposes;
3. **nothing at all** -- with no vLLM installed `register()` is a no-op that
   returns a :class:`RegistrationResult` carrying an install hint.  Importing this
   module never raises because vLLM is missing.

Byte accounting is never re-derived here: every advertised number is
`manifold_kv.layout.PRESETS[dtype]` (v2 `B=64` wire format, K and V combined per
head per token).  For `D=128`: BF16 K+V is 512 B/head/token, `manifold_4b2b` is
108.0 B/head/token = 3.375 bpw = 4.7407x.
"""
from __future__ import annotations

import copy
import dataclasses
import importlib
import importlib.util
import inspect
import logging
import math
import os
import sys
import types
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import torch

from .layout import PRESETS, ManifoldKVConfig
from .vllm_backend import (
    HAVE_VLLM,
    ManifoldKVDTypeHandler,
    handler_for,
    page_geometry,
)

_LOG = logging.getLogger("manifold_kv")

#: Legacy prefix kept for backward compatibility; see :data:`DTYPE_PREFIXES`.
DTYPE_PREFIX = "manifold_"

#: Supported prefixes for GigaKV primary and backward-compatible ManifoldKV dtypes.
DTYPE_PREFIXES: Tuple[str, ...] = ("giga_", "manifold_")

#: Accepted spellings that are not the canonical preset name.
DTYPE_ALIASES: Mapping[str, str] = {
    "gkv_": "giga_",  # gkv_4b4b -> giga_4b4b
    "gigakv_": "giga_",
    "giga-": "giga_",
    "mkv_": "manifold_",  # mkv_4b2b -> manifold_4b2b
    "manifoldkv_": "manifold_",
    "manifold-": "manifold_",
}

#: Environment variable read by `gigakv-serve` / `manifold-kv-serve`; also the in-tree knob.
DTYPE_ENV_VAR = "MANIFOLD_KV"

#: One-flag daily-driver serving profiles (env + canonical KV cache dtype).
PROFILES: Mapping[str, Mapping[str, Any]] = {
    "enterprise": {
        "description": (
            "Enterprise H100/B200 production serving: giga_5b5b default (or "
            "--kv-cache-dtype giga_4b4b for maximum density), FULL CUDA graphs ON "
            "(AUTO_DEMOTE=0), and guarded model-load R_v absorption on unquantized "
            "BF16/FP16 layers with safe online fallback on quantized weights."
        ),
        "kv_cache_dtype": "giga_5b5b",
        "env": {
            "GIGAKV_DTYPE": "giga_5b5b",
            "MANIFOLD_KV": "giga_5b5b",
            "VLLM_MANIFOLD_AUTO_DEMOTE": "0",
            "GIGAKV_AUTO_ABSORB_RV": "1",
        },
    },
    "agent-parallel-longctx": {
        "description": (
            "Parallel long-context (64K-900K, 100+ turns) agentic stack: "
            "manifold_4b_s4d2b + P=16 APC Anchor-Pages + Value-Coherence + "
            "hybrid-safe L0 key skip + FP64-reanchored Dual-Band DC + "
            "automatic KV-pressure Nested Demotion (K4V4->K4V2->K2V2)."
        ),
        "kv_cache_dtype": "manifold_4b_s4d2b",
        "env": {
            "GIGAKV_DTYPE": "manifold_4b_s4d2b",
            "MANIFOLD_KV": "manifold_4b_s4d2b",
            "VLLM_MANIFOLD_ANCHOR_PAGE_16": "1",
            "VLLM_MANIFOLD_VALUE_COHERENCE": "1",
            "MANIFOLD_KV_SKIP_L0_KEYS": "1",
            "VLLM_MANIFOLD_DUAL_BAND_DC": "1",
            "VLLM_MANIFOLD_AUTO_DEMOTE": "1",
            "VLLM_MANIFOLD_DEMOTE_HIGH_WATER": "0.85",
            "VLLM_MANIFOLD_DEMOTE_CRITICAL_WATER": "0.95",
            "VLLM_MANIFOLD_MAX_DEMOTE_TIER": "k4v2",
            "VLLM_MANIFOLD_ALLOW_K2_DEMOTE": "0",
            "VLLM_MANIFOLD_PROTECTED_RECENT_TURNS": "8",
            "VLLM_MANIFOLD_PROTECTED_RECENT_PAGES": "32",
        },
    },
}


def available_profiles() -> Tuple[str, ...]:
    """Return every supported 1-flag daily-driver profile name."""
    return tuple(PROFILES)


def apply_profile(
    profile_name: str,
    *,
    environ: Optional[MutableMapping[str, str]] = None,
    overwrite: bool = True,
    kv_cache_dtype_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Apply a named ManifoldKV serving profile to `os.environ` (or a supplied mapping).

    Returns a dictionary containing the canonical `profile`, `kv_cache_dtype`, and
    the exact `env` variables applied.
    """
    key = str(profile_name).strip().lower().replace("_", "-")
    if key not in PROFILES:
        raise ValueError(
            "unknown ManifoldKV profile %r; expected one of %s"
            % (profile_name, ", ".join(sorted(PROFILES)))
        )
    spec = PROFILES[key]
    target_env: MutableMapping[str, str] = os.environ if environ is None else environ
    applied: Dict[str, str] = {}
    for k, v in spec["env"].items():
        if overwrite or k not in target_env:
            target_env[k] = str(v)
            applied[k] = str(v)
        else:
            applied[k] = str(target_env[k])
    dtype = str(spec["kv_cache_dtype"])
    if kv_cache_dtype_override is not None:
        dtype = preset_name_for_dtype(kv_cache_dtype_override)
        target_env[DTYPE_ENV_VAR] = dtype
        applied[DTYPE_ENV_VAR] = dtype
        if "GIGAKV_DTYPE" in spec["env"] or "GIGAKV_DTYPE" in target_env:
            target_env["GIGAKV_DTYPE"] = dtype
            applied["GIGAKV_DTYPE"] = dtype
    return {
        "profile": key,
        "description": str(spec["description"]),
        "kv_cache_dtype": dtype,
        "env": applied,
    }


def kv_capacity_report(
    dtype: str,
    *,
    num_layers: int = 32,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    kv_budget_gib: float = 16.0,
    shared_prefix_tokens: int = 8192,
    context_lengths: Sequence[int] = (65536, 131072, 262144, 900000),
) -> Dict[str, Any]:
    """Compute exact counted KV capacity & parallel-agent concurrency headroom."""
    canon = preset_name_for_dtype(dtype)
    h = handler_for_dtype(canon)
    b_h_t = float(h.bytes_per_head_per_token())
    bf16_b_h_t = 4.0 * float(head_dim)
    # Adjust proportionally if caller passes non-default head_dim
    if int(head_dim) != int(h.cfg.head_dim):
        b_h_t = (
            float((head_dim * h.num_bits_key) // 8)
            + float((head_dim * h.num_bits_value) // 8)
            + 4.0
            + (4.0 * float(head_dim)) / 64.0
        )
    bytes_per_tok_all_layers = b_h_t * float(num_kv_heads) * float(num_layers)
    bf16_bytes_per_tok = bf16_b_h_t * float(num_kv_heads) * float(num_layers)
    budget_bytes = max(0.0, float(kv_budget_gib)) * (1024.0 ** 3)
    max_tokens = int(budget_bytes // bytes_per_tok_all_layers) if bytes_per_tok_all_layers > 0 else 0
    bf16_max_tokens = int(budget_bytes // bf16_bytes_per_tok) if bf16_bytes_per_tok > 0 else 0
    # Nested demotion (K2V2 = 76 B/h/t at D=128) emergency headroom ratio
    k2v2_b_h_t = float((head_dim * 2) // 8 * 2 + 4 + (4 * head_dim) // 64)
    k2v2_bytes_per_tok = k2v2_b_h_t * float(num_kv_heads) * float(num_layers)
    max_tokens_demoted = (
        int(budget_bytes // k2v2_bytes_per_tok) if k2v2_bytes_per_tok > 0 else 0
    )

    concurrency: Dict[int, Dict[str, int]] = {}
    for ctx in context_lengths:
        c = int(ctx)
        if c <= 0:
            continue
        unique_per_agent = max(1, c - max(0, int(shared_prefix_tokens)))
        no_apc = max_tokens // c
        with_apc = (
            max(0, max_tokens - int(shared_prefix_tokens)) // unique_per_agent
            if max_tokens >= int(shared_prefix_tokens)
            else 0
        )
        with_apc_demote = (
            max(0, max_tokens_demoted - int(shared_prefix_tokens)) // unique_per_agent
            if max_tokens_demoted >= int(shared_prefix_tokens)
            else 0
        )
        bf16_no_apc = bf16_max_tokens // c
        concurrency[c] = {
            "bf16_agents": int(bf16_no_apc),
            "manifold_agents": int(no_apc),
            "manifold_agents_with_apc": int(with_apc),
            "manifold_agents_with_apc_and_auto_demote": int(with_apc_demote),
        }
    return {
        "dtype": canon,
        "num_layers": int(num_layers),
        "num_kv_heads": int(num_kv_heads),
        "head_dim": int(head_dim),
        "kv_budget_gib": float(kv_budget_gib),
        "bytes_per_head_per_token": b_h_t,
        "bytes_per_token_all_layers": bytes_per_tok_all_layers,
        "compression_ratio": bf16_b_h_t / b_h_t if b_h_t > 0 else 1.0,
        "max_total_kv_tokens": max_tokens,
        "bf16_max_total_kv_tokens": bf16_max_tokens,
        "max_total_kv_tokens_demoted_k2v2": max_tokens_demoted,
        "shared_prefix_tokens": int(shared_prefix_tokens),
        "concurrency": concurrency,
    }


def format_kv_capacity_report(
    report: Mapping[str, Any],
    *,
    profile: Optional[str] = None,
    env: Optional[Mapping[str, str]] = None,
) -> str:
    """Render a compact, plain-text KV capacity & concurrency headroom summary."""
    lines: List[str] = []
    hdr = "ManifoldKV v4 capacity (%s, %.1f B/h/t, %.2fx vs BF16)" % (
        report["dtype"],
        float(report["bytes_per_head_per_token"]),
        float(report["compression_ratio"]),
    )
    if profile:
        hdr += " [profile=%s]" % profile
    lines.append(hdr)
    lines.append(
        "  geometry: L=%d Hk=%d D=%d | KV budget=%.1f GiB | max tokens=%d (BF16=%d, K2V2-demote=%d)"
        % (
            int(report["num_layers"]),
            int(report["num_kv_heads"]),
            int(report["head_dim"]),
            float(report["kv_budget_gib"]),
            int(report["max_total_kv_tokens"]),
            int(report["bf16_max_total_kv_tokens"]),
            int(report["max_total_kv_tokens_demoted_k2v2"]),
        )
    )
    if env:
        active = [
            f"{k}={v}"
            for k, v in env.items()
            if k.startswith(("GIGAKV_", "VLLM_MANIFOLD_", "MANIFOLD_KV_"))
        ]
        if active:
            lines.append("  active v4 knobs: " + " ".join(active))
    conc_parts: List[str] = []
    for ctx, info in report["concurrency"].items():
        label = "%dK" % (int(ctx) // 1024) if int(ctx) % 1024 == 0 else "%dK" % round(int(ctx) / 1000)
        conc_parts.append(
            "%s: %d agents (BF16=%d, +APC=%d, +AutoDemote=%d)"
            % (
                label,
                int(info["manifold_agents"]),
                int(info["bf16_agents"]),
                int(info["manifold_agents_with_apc"]),
                int(info["manifold_agents_with_apc_and_auto_demote"]),
            )
        )
    if conc_parts:
        lines.append("  concurrency headroom: " + " | ".join(conc_parts))
    return "\n".join(lines)


def absorb_value_rotation_into_model(*args: Any, **kwargs: Any) -> int:
    """Absorb `R_v`/`R_v^T` into `W_V`/`W_O` for zero online V/O rotation GEMMs."""
    from .vllm_ops import absorb_value_rotation_into_model as _absorb

    return _absorb(*args, **kwargs)

#: Modules probed for an upstream `register_kv_cache_dtype` hook, in priority order.
_HOOK_PROBE_PATHS: Tuple[str, ...] = (
    "vllm.config.cache",
    "vllm.utils.torch_utils",
    "vllm.v1.kv_cache_interface",
    "vllm.quantization.utils",
)

#: Modules that may hold `STR_DTYPE_TO_TORCH_DTYPE` for the fallback path.
_STR_DTYPE_MAP_PATHS: Tuple[str, ...] = (
    "vllm.utils",
    "vllm.config.cache",
)

INSTALL_HINT = (
    "vLLM is not installed, so no GigaKV kv_cache_dtype was registered. "
    "Install it with:  pip install 'gigakv[vllm]'"
)


# --------------------------------------------------------------------------
# dtype string handling
# --------------------------------------------------------------------------
def normalize_dtype(dtype: str) -> str:
    """Canonicalise a user-supplied `kv_cache_dtype` string.

    Case, surrounding whitespace, hyphens and the `mkv_`/`manifold-kv_` short
    spellings all normalise to the canonical preset name::

        >>> normalize_dtype("MKV-4b2b")
        'manifold_4b2b'
    """
    if not isinstance(dtype, str):
        raise TypeError("kv_cache_dtype must be a string, got %r" % (type(dtype).__name__,))
    s = dtype.strip().lower().replace("-", "_")
    for alias, canonical in DTYPE_ALIASES.items():
        alias = alias.replace("-", "_")
        if s.startswith(alias) and not s.startswith(canonical):
            s = canonical + s[len(alias) :]
            break
    if s == "manifold_5b5b":
        s = "manifold_5b5b_fp16"
    return s


def is_giga_dtype(dtype: str) -> bool:
    """True if `dtype` names a GigaKV (`giga_*`) or compat `manifold_*` preset."""
    return is_manifold_dtype(dtype)


def is_manifold_dtype(dtype: str) -> bool:
    """True if `dtype` names a ManifoldKV preset (aliases included)."""
    try:
        return normalize_dtype(dtype) in PRESETS
    except TypeError:
        return False


def supported_dtypes() -> Tuple[str, ...]:
    """Every `kv_cache_dtype` string this package registers, in preset order."""
    return tuple(PRESETS)


def config_for_dtype(dtype: str) -> ManifoldKVConfig:
    """Resolve a `kv_cache_dtype` string to its frozen layout config."""
    name = normalize_dtype(dtype)
    if name not in PRESETS:
        raise ValueError(
            "unknown ManifoldKV kv_cache_dtype %r; expected one of %s"
            % (dtype, ", ".join(sorted(PRESETS)))
        )
    return PRESETS[name]


def preset_name_for_dtype(dtype: str) -> str:
    """Canonical preset name for `dtype` (raises `ValueError` when unknown)."""
    config_for_dtype(dtype)  # validates
    return normalize_dtype(dtype)


def handler_for_dtype(dtype: str) -> ManifoldKVDTypeHandler:
    """Handler object for `dtype`; usable with no vLLM installed."""
    return handler_for(normalize_dtype(dtype))


def handlers() -> Dict[str, ManifoldKVDTypeHandler]:
    """The local registry: one handler per preset, keyed by canonical dtype string.

    This is what the plugin would hand to vLLM.  It is populated regardless of
    whether vLLM is importable, so byte accounting stays testable on a laptop.
    """
    return {name: ManifoldKVDTypeHandler(dtype=name, cfg=cfg) for name, cfg in PRESETS.items()}


def describe_dtypes(num_kv_heads: int = 0) -> List[Dict[str, Any]]:
    """Byte accounting the plugin advertises, one row per `kv_cache_dtype`."""
    return [h.describe(num_kv_heads=num_kv_heads) for _, h in handlers().items()]


def bytes_per_head_per_token(dtype: str) -> float:
    """Advertised K+V bytes per (head, token) for `dtype`."""
    return handler_for_dtype(dtype).bytes_per_head_per_token()


def bytes_per_token(dtype: str, num_kv_heads: int) -> float:
    """Advertised K+V bytes per token at `num_kv_heads` KV heads."""
    return handler_for_dtype(dtype).bytes_per_token(num_kv_heads)


def compression_ratio(dtype: str) -> float:
    """ManifoldKV vs BF16-for-the-same-head-dim compression ratio."""
    return handler_for_dtype(dtype).compression_ratio


# --------------------------------------------------------------------------
# vLLM probing and registration
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class RegistrationResult:
    """Outcome of :func:`register`, i.e. exactly what the plugin told vLLM about."""

    vllm_available: bool
    hook: Optional[str]
    registered: Tuple[str, ...]
    reason: str
    errors: Tuple[str, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        """True when at least one ManifoldKV dtype reached vLLM."""
        return bool(self.registered)

    def __bool__(self) -> bool:  # so `if register():` reads naturally
        return self.ok


_REGISTRATION: Optional[RegistrationResult] = None


def have_vllm() -> bool:
    """True when vLLM is importable (probed without importing it)."""
    if HAVE_VLLM:
        return True
    try:
        return importlib.util.find_spec("vllm") is not None
    except (ImportError, ValueError):  # broken/partial install
        return False


def _find_hook() -> Tuple[Optional[str], Optional[Callable[..., Any]], Optional[Any], List[str]]:
    """Locate an upstream `register_kv_cache_dtype` hook.

    Returns `(module_path, callable, kv_quant_mode_custom, errors)`.
    """
    errors: List[str] = []
    hook_mod_path: Optional[str] = None
    hook: Optional[Callable[..., Any]] = None
    for mod_path in _HOOK_PROBE_PATHS:
        try:
            mod = importlib.import_module(mod_path)
        except Exception as exc:  # noqa: BLE001 - a missing module is expected
            errors.append("%s: %s" % (mod_path, exc))
            continue
        candidate = getattr(mod, "register_kv_cache_dtype", None)
        if callable(candidate):
            hook_mod_path, hook = mod_path, candidate
            break

    custom_mode = None
    for mod_path in ("vllm.config.cache", "vllm.v1.kv_cache_interface"):
        try:
            mod = importlib.import_module(mod_path)
        except Exception:  # noqa: BLE001
            continue
        mode_cls = getattr(mod, "KVQuantMode", None)
        custom_mode = getattr(mode_cls, "CUSTOM", None) if mode_cls is not None else None
        if custom_mode is not None:
            break
    return hook_mod_path, hook, custom_mode, errors


def _call_hook(
    hook: Callable[..., Any],
    name: str,
    handler: ManifoldKVDTypeHandler,
    kv_quant_mode_custom: Optional[Any],
) -> None:
    """Call `hook` using whichever call convention its signature declares.

    Upstream releases have shipped `register_kv_cache_dtype(name, handler)`,
    `register_kv_cache_dtype(name)`-returning-a-decorator, and a single
    `register_kv_cache_dtype(handler)`.  The arity is read from the signature and
    the decorator form is handled explicitly.
    """
    if kv_quant_mode_custom is not None and not hasattr(handler, "kv_quant_mode"):
        object.__setattr__(handler, "kv_quant_mode", kv_quant_mode_custom)

    try:
        sig = inspect.signature(hook)
        positional = [
            p
            for p in sig.parameters.values()
            if p.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        n_positional = len(positional)
    except (ValueError, TypeError):  # builtins / C callables
        n_positional = 2

    if n_positional >= 2:
        hook(name, handler)
        return
    # One positional: either hook(name) -> decorator, or hook(handler).  The
    # parameter name breaks the tie; the retry covers anonymous signatures.
    single_param = positional[0].name.lower() if positional else ""
    if any(hint in single_param for hint in ("handler", "spec", "cls")):
        hook(handler)
        return
    try:
        result = hook(name)
    except Exception:
        hook(handler)  # single-argument form that wants the handler object
        return
    if callable(result):  # decorator form: hook(name) -> decorator
        result(handler)


def _fallback_str_dtype_map(custom_dtypes: Sequence[str]) -> Tuple[str, List[str]]:
    """Teach vLLM's `STR_DTYPE_TO_TORCH_DTYPE` the `manifold_*` names.

    Documented fallback for vLLM releases without a pluggable `kv_cache_dtype`
    hook: it makes `--kv-cache-dtype manifold_4b2b` resolve to `torch.uint8`
    instead of raising `KeyError` inside `CacheConfig`.
    """
    patched: List[str] = []
    for mod_path in _STR_DTYPE_MAP_PATHS:
        try:
            mod = importlib.import_module(mod_path)
        except Exception:  # noqa: BLE001
            continue
        table = getattr(mod, "STR_DTYPE_TO_TORCH_DTYPE", None)
        if not isinstance(table, dict):
            continue
        for name in custom_dtypes:
            table.setdefault(name, torch.uint8)
        patched.append(mod_path)
    return ("str_dtype_map_fallback" if patched else ""), patched


def _has_in_tree_manifold() -> bool:
    """True when the installed vLLM build already ships native in-tree
    ManifoldKV support (PR #72859), which must not be overwritten with
    `KVQuantMode.CUSTOM` handlers."""
    try:
        reg_mod = importlib.import_module("vllm.v1.attention.backends.registry")
        enum_cls = getattr(reg_mod, "AttentionBackendEnum", None)
        if enum_cls is not None and hasattr(enum_cls, "MANIFOLD_KV"):
            return True
    except Exception:  # noqa: BLE001
        pass
    try:
        kv_mod = importlib.import_module("vllm.v1.kv_cache_interface")
        qmode_cls = getattr(kv_mod, "KVQuantMode", None)
        if qmode_cls is not None and hasattr(qmode_cls, "MANIFOLD_2B2B"):
            return True
    except Exception:  # noqa: BLE001
        pass
    return False


def _has_vllm_backend_registry() -> bool:
    try:
        reg_mod = importlib.import_module("vllm.v1.attention.backends.registry")
        enum_cls = getattr(reg_mod, "AttentionBackendEnum", None)
        return enum_cls is not None and hasattr(enum_cls, "register")
    except Exception:  # noqa: BLE001
        return False


def register(force: bool = False) -> RegistrationResult:
    """Register every ManifoldKV `kv_cache_dtype` with vLLM.  Safe to call twice.

    Called by vLLM's `vllm.general_plugins` entry point at import time, and by
    `manifold_kv.plugin` as a plain function.  Never raises because vLLM is
    absent or because an upstream hook moved.
    """
    global _REGISTRATION
    if _REGISTRATION is not None and not force:
        return _REGISTRATION

    env_profile = (
        os.environ.get("GIGAKV_PROFILE", "").strip()
        or os.environ.get("MANIFOLD_KV_PROFILE", "").strip()
    )
    if env_profile:
        try:
            apply_profile(env_profile, overwrite=False)
        except ValueError as exc:
            _LOG.warning(
                "GigaKV: ignoring invalid GIGAKV_PROFILE/MANIFOLD_KV_PROFILE=%r (%s)",
                env_profile,
                exc,
            )

    registry = handlers()
    dtypes = tuple(registry)

    if not have_vllm():
        result = RegistrationResult(
            vllm_available=False,
            hook=None,
            registered=(),
            reason=INSTALL_HINT,
        )
        _REGISTRATION = result
        _LOG.info("ManifoldKV: %s", INSTALL_HINT)
        return result

    if _has_in_tree_manifold():
        native = tuple(k for k in _BACKEND_ENUM_MAP if k in registry)
        reason = (
            "in-tree vLLM ManifoldKV support detected; skipping out-of-tree "
            "dtype/backend override to preserve native KVQuantMode.is_manifold"
        )
        result = RegistrationResult(
            vllm_available=True,
            hook="in_tree",
            registered=native,
            reason=reason,
        )
        _REGISTRATION = result
        _LOG.info("ManifoldKV: %s", reason)
        return result

    # When running against real vLLM with AttentionBackendEnum.register, only
    # expose presets backed by out-of-tree attention backends so unsupported
    # research presets cannot pass CLI validation and fail backend selection.
    if _has_vllm_backend_registry():
        reg_items = {k: v for k, v in registry.items() if k in _BACKEND_ENUM_MAP}
    else:
        reg_items = dict(registry)
    reg_dtypes = tuple(reg_items)

    hook_path, hook, custom_mode, errors = _find_hook()
    if hook is None:
        used, patched = _fallback_str_dtype_map(reg_dtypes)
        backend_notes = _install_vllm_backend_and_hooks()
        reason = (
            "no pluggable kv_cache_dtype hook found in vLLM; taught %s about %d ManifoldKV "
            "dtypes (%s) so --kv-cache-dtype manifold_* resolves to torch.uint8. "
            "Packed pages additionally need the ManifoldKV attention backend "
            "(vllm-project/vllm#72859), exposed as manifold_kv.vllm_backend.%s"
            % (
                ", ".join(patched) if patched else "no module",
                len(reg_dtypes),
                ", ".join(reg_dtypes),
                ("; " + "; ".join(backend_notes)) if backend_notes else "",
            )
        )
        result = RegistrationResult(
            vllm_available=True,
            hook=used or None,
            # The fallback only extends the dtype table; the local registry is what
            # carries the handlers, so advertise them either way.
            registered=reg_dtypes,
            reason=reason,
            errors=tuple(errors),
        )
        _REGISTRATION = result
        _LOG.warning("ManifoldKV: %s", reason)
        return result

    registered: List[str] = []
    hook_errors: List[str] = list(errors)
    for name, handler in reg_items.items():
        try:
            _call_hook(hook, name, handler, custom_mode)
            registered.append(name)
        except Exception as exc:  # noqa: BLE001 - one dtype must not kill the rest
            hook_errors.append("%s: %s" % (name, exc))

    if registered:
        backend_notes = _install_vllm_backend_and_hooks()
        reason = "registered %d ManifoldKV kv_cache_dtype(s) via %s.register_kv_cache_dtype%s%s" % (
            len(registered),
            hook_path,
            " with KVQuantMode.CUSTOM" if custom_mode is not None else "",
            ("; " + "; ".join(backend_notes)) if backend_notes else "",
        )
        _LOG.info("ManifoldKV: %s", reason)
    else:
        reason = "vLLM exposed register_kv_cache_dtype at %s but every registration failed" % (
            hook_path,
        )
        _LOG.error("ManifoldKV: %s (%s)", reason, "; ".join(hook_errors))

    result = RegistrationResult(
        vllm_available=True,
        hook=hook_path,
        registered=tuple(registered),
        reason=reason,
        errors=tuple(hook_errors),
    )
    _REGISTRATION = result
    return result


#: Out-of-tree vLLM backend enum names per production GigaKV & compat ManifoldKV preset.
_ALL_BACKEND_ENUM_MAP: Mapping[str, Tuple[str, str]] = {
    "giga_2b2b": (
        "GIGA_2B2B",
        "gigakv.vllm_attn_backend.Giga2B2BBackend",
    ),
    "giga_s4d_2b2b": (
        "GIGA_S4D_2B2B",
        "gigakv.vllm_attn_backend.GigaS4D2B2BBackend",
    ),
    "giga_3b2b": (
        "GIGA_3B2B",
        "gigakv.vllm_attn_backend.Giga3B2BBackend",
    ),
    "giga_3b3b": (
        "GIGA_3B3B",
        "gigakv.vllm_attn_backend.Giga3B3BBackend",
    ),
    "giga_4b2b": (
        "GIGA_4B2B",
        "gigakv.vllm_attn_backend.Giga4B2BBackend",
    ),
    "giga_4b_s4d2b": (
        "GIGA_4B_S4D2B",
        "gigakv.vllm_attn_backend.Giga4BS4D2BBackend",
    ),
    "giga_4b3b": (
        "GIGA_4B3B",
        "gigakv.vllm_attn_backend.Giga4B3BBackend",
    ),
    "giga_4b4b": (
        "GIGA_4B4B",
        "gigakv.vllm_attn_backend.Giga4B4BBackend",
    ),
    "giga_5b4b_fp16": (
        "GIGA_5B4B_FP16",
        "gigakv.vllm_attn_backend.Giga5B4BFP16Backend",
    ),
    "giga_5b5b": (
        "GIGA_5B5B",
        "gigakv.vllm_attn_backend.Giga5B5BBackend",
    ),
    "giga_5b5b_fp16": (
        "GIGA_5B5B_FP16",
        "gigakv.vllm_attn_backend.Giga5B5BFP16Backend",
    ),
    "manifold_2b2b": (
        "MANIFOLD_2B2B",
        "gigakv.vllm_attn_backend.Manifold2B2BBackend",
    ),
    "manifold_s4d_2b2b": (
        "MANIFOLD_S4D_2B2B",
        "gigakv.vllm_attn_backend.ManifoldS4D2B2BBackend",
    ),
    "manifold_3b2b": (
        "MANIFOLD_3B2B",
        "gigakv.vllm_attn_backend.Manifold3B2BBackend",
    ),
    "manifold_3b3b": (
        "MANIFOLD_3B3B",
        "gigakv.vllm_attn_backend.Manifold3B3BBackend",
    ),
    "manifold_4b2b": (
        "MANIFOLD_4B2B",
        "gigakv.vllm_attn_backend.Manifold4B2BBackend",
    ),
    "manifold_4b_s4d2b": (
        "MANIFOLD_4B_S4D2B",
        "gigakv.vllm_attn_backend.Manifold4BS4D2BBackend",
    ),
    "manifold_4b3b": (
        "MANIFOLD_4B3B",
        "gigakv.vllm_attn_backend.Manifold4B3BBackend",
    ),
    "manifold_4b4b": (
        "MANIFOLD_4B4B",
        "gigakv.vllm_attn_backend.Manifold4B4BBackend",
    ),
    "manifold_5b4b_fp16": (
        "MANIFOLD_5B4B_FP16",
        "gigakv.vllm_attn_backend.Manifold5B4BFP16Backend",
    ),
    "manifold_5b5b_fp16": (
        "MANIFOLD_5B5B_FP16",
        "gigakv.vllm_attn_backend.Manifold5B5BFP16Backend",
    ),
}
_BACKEND_ENUM_MAP: Mapping[str, Tuple[str, str]] = {
    k: v for k, v in _ALL_BACKEND_ENUM_MAP.items() if k in PRESETS
}
_ALLOWED_MANIFOLD_ENUMS: Mapping[str, str] = {
    enum_name: cls_path for enum_name, cls_path in _ALL_BACKEND_ENUM_MAP.values()
}

_MKV_LAYER_ATTRS: Tuple[str, ...] = (
    "_mkv_qk_norm",
    "_mkv_qk_norm_neox",
    "_mkv_is_hybrid",
    "_mkv_rope_params",
    "_mkv_dual_band_carrier",
    "_mkv_dual_band_source",
    "_mkv_absorbed_rv",
    "_mkv_skip_l0_keys",
)


def _install_enum_reduce_hook(enum_cls: Any) -> None:
    """Make dynamically registered ManifoldKV `AttentionBackendEnum` members
    unpickle cleanly in spawned child processes (EngineCoreProc / WorkerProc /
    Ray) before `vllm.plugins.load_general_plugins()` executes.
    """
    if getattr(enum_cls, "_mkv_reduce_patched", False):
        return
    orig_reduce_ex = getattr(enum_cls, "__reduce_ex__", None)
    if orig_reduce_ex is None:
        return

    def _mkv_enum_reduce_ex(self: Any, proto: int) -> Any:
        name = getattr(self, "_name_", None)
        val = getattr(self, "_value_", None)
        if isinstance(name, str) and _ALLOWED_MANIFOLD_ENUMS.get(name) == val:
            return (_unpickle_manifold_backend_enum, (name, val))
        return orig_reduce_ex(self, proto)

    try:
        enum_cls.__reduce_ex__ = _mkv_enum_reduce_ex
        enum_cls._mkv_reduce_patched = True
    except Exception:  # noqa: BLE001
        pass


def _unpickle_manifold_backend_enum(enum_name: str, cls_path: str) -> Any:
    """Reconstruct an allowlisted ManifoldKV `AttentionBackendEnum` member
    during `multiprocessing.spawn` unpickling without importing `torch.cuda`
    or any vLLM platform modules.
    """
    expected = _ALLOWED_MANIFOLD_ENUMS.get(enum_name)
    if expected is None or expected != cls_path:
        raise ValueError(
            "refusing to unpickle non-ManifoldKV AttentionBackendEnum %r -> %r"
            % (enum_name, cls_path)
        )
    reg_mod = importlib.import_module("vllm.v1.attention.backends.registry")
    enum_cls = reg_mod.AttentionBackendEnum
    member = getattr(enum_cls, enum_name, None)
    if member is None:
        member = enum_cls.register(enum_name, cls_path)
    _install_enum_reduce_hook(enum_cls)
    return member


def _is_manifold_attn_module(attn: Any) -> bool:
    """True if `attn` is a GigaKV / ManifoldKV attention layer (or a bare unit-test mock
    with no `kv_cache_dtype`/`impl` attributes). Rejects vision encoders, MLA attention
    modules, `--kv-cache-dtype-skip-layers` layers, and non-GigaKV drafter layers.
    """
    cls_u = type(attn).__name__.upper()
    if "ENCODER" in cls_u or "MLA" in cls_u or bool(getattr(attn, "use_mla", False)):
        return False
    impl = getattr(attn, "impl", None)
    if impl is not None and "MLA" in type(impl).__name__.upper():
        return False
    kv_dtype = getattr(attn, "kv_cache_dtype", None)
    if isinstance(kv_dtype, str):
        return kv_dtype.startswith(DTYPE_PREFIXES)
    if impl is not None:
        impl_dtype = getattr(impl, "kv_cache_dtype", None)
        if isinstance(impl_dtype, str):
            return impl_dtype.startswith(DTYPE_PREFIXES)
        return type(impl).__name__ in ("ManifoldAttentionImpl", "GigaAttentionImpl")
    return True


def _is_non_causal_native_enabled() -> bool:
    """True when GigaKV serves non-causal attention (e.g. DFlash / DSpark drafters)
    natively in compressed GigaKV KV cache (default ON; set `GIGAKV_NON_CAUSAL_NATIVE=0`
    to force non-causal layers to fall back to `kv_cache_dtype="auto"`).
    """
    raw = os.environ.get("GIGAKV_NON_CAUSAL_NATIVE", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _is_dflash_non_causal(hf_config: Any) -> bool:
    if hf_config is None:
        return False
    try:
        q3d_mod = importlib.import_module("vllm.model_executor.models.qwen3_dflash")
        fn = getattr(q3d_mod, "dflash_has_any_non_causal", None)
        if callable(fn):
            return bool(fn(hf_config))
    except Exception:  # noqa: BLE001
        pass
    return False


def _is_non_causal_drafter(hf_config: Any, spec_cfg: Any = None) -> bool:
    if _is_dflash_non_causal(hf_config):
        return True
    method = str(getattr(spec_cfg, "method", "") or "").lower()
    if any(tok in method for tok in ("dspark", "dflash", "dspine", "xpress")):
        return True
    if hf_config is not None:
        if getattr(hf_config, "is_causal", True) is False:
            return True
        mtype = str(getattr(hf_config, "model_type", "") or "").lower()
        archs = [str(a).lower() for a in (getattr(hf_config, "architectures", None) or ())]
        if any(tok in mtype for tok in ("dspark", "dflash", "dspine", "xpress")) or any(
            any(tok in a for tok in ("dspark", "dflash", "dspine", "xpress"))
            for a in archs
        ):
            return True
    return False


def _install_non_causal_drafter_hooks() -> None:
    """Hook DFlash / DSpark draft loading so when `GIGAKV_NON_CAUSAL_NATIVE=0`,
    non-causal drafters cleanly default to `cache_dtype="auto"` when the target
    uses `giga_*`/`manifold_*` and the user did not specify
    `speculative_config.kv_cache_dtype`. When `GIGAKV_NON_CAUSAL_NATIVE=1`
    (default), drafters natively use GigaKV's compressed non-causal backend so
    target & draft pages share exact `slot_size` with zero unified-page padding waste.
    """
    def _maybe_auto_draft_vllm_config(vllm_config: Any) -> Any:
        if _is_non_causal_native_enabled():
            return vllm_config
        spec_cfg = getattr(vllm_config, "speculative_config", None)
        cache_cfg = getattr(vllm_config, "cache_config", None)
        cache_dtype = getattr(cache_cfg, "cache_dtype", None)
        if (
            spec_cfg is None
            or cache_cfg is None
            or getattr(spec_cfg, "kv_cache_dtype", None) is not None
            or not (isinstance(cache_dtype, str) and cache_dtype in _ALL_BACKEND_ENUM_MAP)
        ):
            return vllm_config
        draft_model_cfg = getattr(spec_cfg, "draft_model_config", None)
        draft_hf_cfg = getattr(draft_model_cfg, "hf_config", None)
        if not _is_non_causal_drafter(draft_hf_cfg, spec_cfg):
            return vllm_config
        cfg_copy = copy.copy(vllm_config)
        cache_copy = copy.copy(cache_cfg)
        cache_copy.cache_dtype = "auto"
        cfg_copy.cache_config = cache_copy
        _LOG.info(
            "GigaKV: non-causal drafter defaulting to kv_cache_dtype='auto' "
            "(GIGAKV_NON_CAUSAL_NATIVE=0, target uses %s; pass speculative_config.kv_cache_dtype to override).",
            cache_dtype,
        )
        return cfg_copy

    for utils_path, fn_name, spec_path in (
        (
            "vllm.v1.worker.gpu.spec_decode.dflash.utils",
            "load_dflash_model",
            "vllm.v1.worker.gpu.spec_decode.dflash.speculator",
        ),
        (
            "vllm.v1.worker.gpu.spec_decode.dflash2.utils",
            "load_dflash_model",
            "vllm.v1.worker.gpu.spec_decode.dflash2.speculator",
        ),
        (
            "vllm.v1.worker.gpu.spec_decode.dspark.utils",
            "load_dspark_model",
            "vllm.v1.worker.gpu.spec_decode.dspark.speculator",
        ),
        (
            "vllm.v1.worker.gpu.spec_decode.dspine.utils",
            "load_dspine_model",
            "vllm.v1.worker.gpu.spec_decode.dspine.speculator",
        ),
        (
            "vllm.v1.worker.gpu.spec_decode.xpress.utils",
            "load_xpress_model",
            "vllm.v1.worker.gpu.spec_decode.xpress.speculator",
        ),
    ):
        try:
            mod = importlib.import_module(utils_path)
            orig_load = getattr(mod, fn_name, None)
            if callable(orig_load) and not getattr(
                orig_load, "_mkv_plugin_patched", False
            ):
                def _make_load_wrapper(_orig):
                    def _mkv_load_draft(target_model, vllm_config, *args, **kwargs):
                        vllm_config = _maybe_auto_draft_vllm_config(vllm_config)
                        return _orig(target_model, vllm_config, *args, **kwargs)
                    _mkv_load_draft._mkv_plugin_patched = True  # type: ignore[attr-defined]
                    return _mkv_load_draft

                wrapped = _make_load_wrapper(orig_load)
                setattr(mod, fn_name, wrapped)
                spec_mod = sys.modules.get(spec_path)
                if spec_mod is not None and getattr(spec_mod, fn_name, None) is orig_load:
                    setattr(spec_mod, fn_name, wrapped)
        except Exception:  # noqa: BLE001
            pass

    for spec_path, cls_name in (
        ("vllm.v1.worker.gpu.spec_decode.dflash.speculator", "DFlashSpeculator"),
        ("vllm.v1.worker.gpu.spec_decode.dflash2.speculator", "DFlash2Speculator"),
        ("vllm.v1.worker.gpu.spec_decode.dspark.speculator", "DSparkSpeculator"),
        ("vllm.v1.worker.gpu.spec_decode.dspine.speculator", "DSpineSpeculator"),
        ("vllm.v1.worker.gpu.spec_decode.xpress.speculator", "XPressSpeculator"),
    ):
        try:
            spec_mod = importlib.import_module(spec_path)
            spec_cls = getattr(spec_mod, cls_name, None)
            if (
                spec_cls is not None
                and hasattr(spec_cls, "load_draft_model")
                and not getattr(spec_cls, "_mkv_dflash_patched", False)
            ):
                orig_load_draft = spec_cls.load_draft_model

                def _make_spec_wrapper(_orig):
                    def _mkv_load_draft_model(
                        self, target_model, target_attn_layer_names, *args, **kwargs
                    ):
                        orig_vc = getattr(self, "vllm_config", None)
                        new_vc = (
                            _maybe_auto_draft_vllm_config(orig_vc)
                            if orig_vc is not None
                            else orig_vc
                        )
                        if new_vc is orig_vc:
                            return _orig(
                                self, target_model, target_attn_layer_names, *args, **kwargs
                            )
                        self.vllm_config = new_vc
                        try:
                            return _orig(
                                self, target_model, target_attn_layer_names, *args, **kwargs
                            )
                        finally:
                            self.vllm_config = orig_vc
                    return _mkv_load_draft_model

                spec_cls.load_draft_model = _make_spec_wrapper(orig_load_draft)
                spec_cls._mkv_dflash_patched = True
        except Exception:  # noqa: BLE001
            pass


_install_dflash_non_causal_hook = _install_non_causal_drafter_hooks


def _install_attention_layer_fallback_hook() -> None:
    """Universal safety net on `Attention.__init__` and `MLAAttention.__init__`: if a
    layer inherits a GigaKV/ManifoldKV `cache_dtype` but uses a feature GigaKV declines
    (MLA, encoder/cross-attention, `logits_soft_cap`, `alibi_slopes`, unsupported
    `head_size`, `use_mm_prefix`, `use_adaptive_verification`, or non-causal when
    `GIGAKV_NON_CAUSAL_NATIVE=0`), cleanly downgrade that layer's `cache_dtype` to
    `"auto"` before `get_attn_backend()` runs.
    """
    def _patch_mla_cls(mla_cls: Any) -> None:
        if mla_cls is None or getattr(mla_cls, "_mkv_layer_fallback_patched", False):
            return
        orig_mla_init = mla_cls.__init__
        try:
            mla_sig: Optional[inspect.Signature] = inspect.signature(orig_mla_init)
        except (ValueError, TypeError):
            mla_sig = None

        def _mkv_mla_attention_init(self, *args, **kwargs):
            bound = None
            if mla_sig is not None:
                try:
                    bound = mla_sig.bind_partial(self, *args, **kwargs)
                except TypeError:
                    bound = None
            arg_map: Dict[str, Any] = dict(kwargs)
            if bound is not None:
                for k_b, v_b in bound.arguments.items():
                    if k_b == "self":
                        continue
                    if (
                        mla_sig is not None
                        and k_b in mla_sig.parameters
                        and mla_sig.parameters[k_b].kind == inspect.Parameter.VAR_KEYWORD
                        and isinstance(v_b, dict)
                    ):
                        arg_map.update(v_b)
                    else:
                        arg_map[k_b] = v_b
            cache_cfg = arg_map.get("cache_config", None)
            kv_dtype = (
                getattr(cache_cfg, "cache_dtype", None) if cache_cfg is not None else None
            )
            direct_kv_dtype = arg_map.get("kv_cache_dtype", None)
            downgraded = False
            if isinstance(kv_dtype, str) and kv_dtype in _ALL_BACKEND_ENUM_MAP:
                cache_copy = copy.copy(cache_cfg)
                cache_copy.cache_dtype = "auto"
                _LOG.warning(
                    "GigaKV: MLAAttention does not support compressed kv_cache_dtype=%r; "
                    "falling back to kv_cache_dtype='auto'.",
                    kv_dtype,
                )
                if bound is not None and "cache_config" in bound.arguments:
                    bound.arguments["cache_config"] = cache_copy
                    downgraded = True
                else:
                    kwargs["cache_config"] = cache_copy
            if isinstance(direct_kv_dtype, str) and direct_kv_dtype in _ALL_BACKEND_ENUM_MAP:
                if bound is not None and "kv_cache_dtype" in bound.arguments:
                    bound.arguments["kv_cache_dtype"] = "auto"
                    downgraded = True
                else:
                    kwargs["kv_cache_dtype"] = "auto"
            if downgraded and bound is not None:
                return orig_mla_init(*bound.args, **bound.kwargs)
            return orig_mla_init(self, *args, **kwargs)

        mla_cls.__init__ = _mkv_mla_attention_init
        mla_cls._mkv_layer_fallback_patched = True

    attn_mod = None
    try:
        attn_mod = importlib.import_module("vllm.attention.layer")
    except Exception:  # noqa: BLE001
        attn_mod = None
    if attn_mod is not None:
        attn_cls = getattr(attn_mod, "Attention", None)
        if attn_cls is not None and not getattr(attn_cls, "_mkv_layer_fallback_patched", False):
            orig_init = attn_cls.__init__
            try:
                orig_sig: Optional[inspect.Signature] = inspect.signature(orig_init)
            except (ValueError, TypeError):
                orig_sig = None

            def _mkv_attention_init(self, *args, **kwargs):
                bound = None
                if orig_sig is not None:
                    try:
                        bound = orig_sig.bind_partial(self, *args, **kwargs)
                    except TypeError:
                        bound = None
                arg_map: Dict[str, Any] = dict(kwargs)
                if bound is not None:
                    for k_b, v_b in bound.arguments.items():
                        if k_b == "self":
                            continue
                        if (
                            orig_sig is not None
                            and k_b in orig_sig.parameters
                            and orig_sig.parameters[k_b].kind == inspect.Parameter.VAR_KEYWORD
                            and isinstance(v_b, dict)
                        ):
                            arg_map.update(v_b)
                        else:
                            arg_map[k_b] = v_b
                cache_cfg = arg_map.get("cache_config", None)
                kv_dtype = getattr(cache_cfg, "cache_dtype", None) if cache_cfg is not None else None
                if isinstance(kv_dtype, str) and kv_dtype in _ALL_BACKEND_ENUM_MAP:
                    head_size = arg_map.get("head_size", args[1] if len(args) > 1 else None)
                    attn_type = arg_map.get("attn_type", None)
                    atype_u = (
                        str(getattr(attn_type, "value", attn_type)).upper()
                        if attn_type is not None
                        else ""
                    )
                    logits_soft_cap = arg_map.get("logits_soft_cap", None)
                    alibi_slopes = arg_map.get("alibi_slopes", None)
                    use_mla = bool(arg_map.get("use_mla", False))
                    use_mm_prefix = bool(arg_map.get("use_mm_prefix", False))
                    use_adaptive = bool(arg_map.get("use_adaptive_verification", False))
                    is_non_causal = bool(arg_map.get("use_non_causal", False)) or (
                        arg_map.get("causal", True) is False
                    )
                    bad_head = isinstance(head_size, int) and head_size not in (64, 128, 256, 512)
                    should_downgrade = (
                        use_mla
                        or "ENCODER" in atype_u
                        or "CROSS" in atype_u
                        or logits_soft_cap is not None
                        or alibi_slopes is not None
                        or bad_head
                        or use_mm_prefix
                        or use_adaptive
                        or (is_non_causal and not _is_non_causal_native_enabled())
                    )
                    if should_downgrade:
                        cache_copy = copy.copy(cache_cfg)
                        cache_copy.cache_dtype = "auto"
                        _LOG.info(
                            "GigaKV: layer fallback to kv_cache_dtype='auto' (attn_type=%s, head_size=%s, "
                            "use_mla=%s, soft_cap=%s, alibi=%s, non_causal=%s).",
                            atype_u or "DECODER",
                            head_size,
                            use_mla,
                            logits_soft_cap is not None,
                            alibi_slopes is not None,
                            is_non_causal,
                        )
                        if bound is not None and "cache_config" in bound.arguments:
                            bound.arguments["cache_config"] = cache_copy
                            return orig_init(*bound.args, **bound.kwargs)
                        kwargs["cache_config"] = cache_copy
                return orig_init(self, *args, **kwargs)

            attn_cls.__init__ = _mkv_attention_init
            attn_cls._mkv_layer_fallback_patched = True
        _patch_mla_cls(getattr(attn_mod, "MLAAttention", None))

    try:
        mla_mod = importlib.import_module("vllm.model_executor.layers.attention.mla_attention")
        _patch_mla_cls(getattr(mla_mod, "MLAAttention", None))
    except Exception:  # noqa: BLE001
        pass


def _install_metadata_builder_dtype_hook() -> None:
    """Lazily hook `AttentionGroup.create_metadata_builders` so coexisting
    non-Manifold backends (e.g. FlashInfer `fp8` drafter, FlashAttention FA3
    `auto` drafter or `--kv-cache-dtype-skip-layers`) see their own per-layer
    `cache_dtype` instead of the engine-wide `manifold_*` target dtype.

    Preserves `kv_cache_layout` and all other engine-resolved `cache_config`
    state via shallow copy (`copy.copy`).
    """
    try:
        worker_utils = importlib.import_module("vllm.v1.worker.utils")
    except Exception:  # noqa: BLE001
        return
    attn_group_cls = getattr(worker_utils, "AttentionGroup", None)
    if (
        attn_group_cls is None
        or not hasattr(attn_group_cls, "create_metadata_builders")
        or getattr(attn_group_cls, "_mkv_dtype_iso_patched", False)
    ):
        return

    orig_create = attn_group_cls.create_metadata_builders

    def _mkv_create_metadata_builders(self, vllm_config, device, *args, **kwargs):
        cache_cfg = getattr(vllm_config, "cache_config", None)
        cache_dtype = getattr(cache_cfg, "cache_dtype", None)
        backend = getattr(self, "backend", None)
        if (
            cache_cfg is not None
            and isinstance(cache_dtype, str)
            and cache_dtype in _ALL_BACKEND_ENUM_MAP
            and backend is not None
        ):
            is_ssm = False
            try:
                is_ssm_fn = getattr(backend, "is_ssm", None)
                is_ssm = bool(is_ssm_fn()) if callable(is_ssm_fn) else False
            except Exception:  # noqa: BLE001
                is_ssm = False

            bname = ""
            try:
                gname = getattr(backend, "get_name", None)
                bname = str(gname() if callable(gname) else getattr(backend, "__name__", ""))
            except Exception:  # noqa: BLE001
                bname = str(getattr(backend, "__name__", ""))
            is_manifold_backend = bname.upper().startswith(("MANIFOLD_", "GIGA_")) or (
                isinstance(backend, type)
                and any(c.__name__ == "ManifoldAttentionBackend" for c in backend.__mro__)
            )

            if not is_ssm and not is_manifold_backend:
                layer_dtype: Optional[str] = None
                layer_names = getattr(self, "layer_names", None) or []
                if layer_names:
                    try:
                        backends_utils = importlib.import_module(
                            "vllm.v1.attention.backends.utils"
                        )
                        get_layer_dtype = getattr(
                            backends_utils, "get_kv_cache_dtype_from_layers", None
                        )
                        if callable(get_layer_dtype):
                            resolved = get_layer_dtype(vllm_config, list(layer_names))
                            if isinstance(resolved, str) and resolved:
                                layer_dtype = resolved
                    except Exception:  # noqa: BLE001
                        layer_dtype = None
                if layer_dtype is None:
                    qmode = getattr(
                        getattr(self, "kv_cache_spec", None), "kv_quant_mode", None
                    )
                    qname = str(getattr(qmode, "name", "") or "").upper()
                    if qname == "NONE":
                        layer_dtype = "auto"
                    elif qname == "FP8_E5M2":
                        layer_dtype = "fp8_e5m2"
                    elif qname.startswith("FP8"):
                        layer_dtype = "fp8_e4m3"
                if layer_dtype is None or layer_dtype in _ALL_BACKEND_ENUM_MAP:
                    layer_dtype = "auto"
                if layer_dtype != cache_dtype:
                    cfg_copy = copy.copy(vllm_config)
                    cache_copy = copy.copy(cache_cfg)
                    cache_copy.cache_dtype = layer_dtype
                    cfg_copy.cache_config = cache_copy
                    vllm_config = cfg_copy
        return orig_create(self, vllm_config, device, *args, **kwargs)

    attn_group_cls.create_metadata_builders = _mkv_create_metadata_builders
    attn_group_cls._mkv_dtype_iso_patched = True


def _compute_hybrid_effective_page_size(
    vllm_config: Any,
    cache_dtype: str,
    mkv_cls: Any,
) -> Optional[int]:
    """Compute the 1-token page size for hybrid attention/Mamba AND heterogeneous
    head-dim (e.g. Gemma-4 `D=256` SWA + `D=512` Global) + external drafter alignment.

    Avoids vLLM's coprime `lcm(...)` blowup (e.g. Gemma-4 `lcm(2208, 2192) = 137x` or
    target `D=256` + draft `D=128` `70-140x`) by enumerating every distinct target
    `(num_kv_heads, head_size)` group plus any external drafter's real KV dtype and
    folding pairwise via the bounded-LCM `B_max` policy (`lcm` if `lcm <= 4 * max`
    else `max`).
    """
    model_config = getattr(vllm_config, "model_config", None)
    parallel_config = getattr(vllm_config, "parallel_config", None)
    if model_config is None or parallel_config is None:
        return None

    spec_config = getattr(vllm_config, "speculative_config", None)
    draft_config = (
        getattr(spec_config, "draft_model_config", None)
        if spec_config is not None
        else None
    )
    if draft_config is not None and getattr(draft_config, "use_mla", False):
        draft_config = None

    # Enumerate distinct target (num_kv_heads, head_size) geometries (captures
    # heterogeneous architectures like Gemma-4 D=256 SWA + D=512 Global).
    tp_size = max(1, int(getattr(parallel_config, "tensor_parallel_size", 1) or 1))
    base_nkv = int(model_config.get_num_kv_heads(parallel_config))
    base_hs = int(model_config.get_head_size())
    target_geoms: List[Tuple[int, int]] = [(base_nkv, base_hs)]
    hf_cfg = getattr(model_config, "hf_text_config", None) or getattr(
        model_config, "hf_config", None
    )
    if hf_cfg is not None:
        text_cfg = getattr(hf_cfg, "text_config", None) or hf_cfg
        glob_hs = getattr(text_cfg, "global_head_dim", None)
        if isinstance(glob_hs, int) and glob_hs > 0:
            raw_glob_nkv = getattr(text_cfg, "num_global_key_value_heads", None)
            if isinstance(raw_glob_nkv, int) and raw_glob_nkv > 0:
                glob_nkv = max(1, raw_glob_nkv // tp_size)
            else:
                glob_nkv = base_nkv
            if (glob_nkv, int(glob_hs)) not in target_geoms:
                target_geoms.append((glob_nkv, int(glob_hs)))

    if draft_config is None and len(target_geoms) <= 1:
        return None

    try:
        from vllm.config.vllm import set_current_vllm_config
        from vllm.utils.torch_utils import STR_DTYPE_TO_TORCH_DTYPE
        from vllm.v1.kv_cache_interface import AttentionSpec, get_kv_quant_mode
        from gigakv.vllm_attn_backend import MANIFOLD_BACKEND_CLASSES
    except Exception:  # noqa: BLE001
        return None

    draft_parallel_config = (
        (getattr(spec_config, "draft_parallel_config", None) or parallel_config)
        if spec_config is not None
        else parallel_config
    )
    page_sizes: List[int] = []
    with set_current_vllm_config(vllm_config):
        t_qmode = get_kv_quant_mode(cache_dtype)
        for nkv_i, hs_i in target_geoms:
            t_spec = AttentionSpec(
                block_size=1,
                num_kv_heads=nkv_i,
                head_size=hs_i,
                dtype=torch.uint8,
                kv_quant_mode=t_qmode,
            )
            p_i = int(mkv_cls.customize_spec(t_spec).page_size_bytes)
            if p_i > 0:
                page_sizes.append(p_i)

        if draft_config is not None:
            spec_draft_dtype = getattr(spec_config, "kv_cache_dtype", None)
            if spec_draft_dtype is not None:
                eff_draft_dtype = str(spec_draft_dtype)
            elif (
                _is_non_causal_drafter(getattr(draft_config, "hf_config", None), spec_config)
                and not _is_non_causal_native_enabled()
            ):
                eff_draft_dtype = "auto"
            else:
                eff_draft_dtype = cache_dtype

            d_nkv = draft_config.get_num_kv_heads(draft_parallel_config)
            d_hs = draft_config.get_head_size()
            d_qmode = get_kv_quant_mode(eff_draft_dtype)
            if eff_draft_dtype in _ALL_BACKEND_ENUM_MAP:
                d_mkv_cls = MANIFOLD_BACKEND_CLASSES.get(eff_draft_dtype, mkv_cls)
                d_spec = AttentionSpec(
                    block_size=1,
                    num_kv_heads=d_nkv,
                    head_size=d_hs,
                    dtype=torch.uint8,
                    kv_quant_mode=d_qmode,
                )
                d_1_real = int(d_mkv_cls.customize_spec(d_spec).page_size_bytes)
            else:
                draft_model_dtype = getattr(draft_config, "dtype", model_config.dtype)
                d_torch_dtype = (
                    draft_model_dtype
                    if eff_draft_dtype == "auto"
                    else STR_DTYPE_TO_TORCH_DTYPE.get(eff_draft_dtype, draft_model_dtype)
                )
                d_spec = AttentionSpec(
                    block_size=1,
                    num_kv_heads=d_nkv,
                    head_size=d_hs,
                    dtype=d_torch_dtype,
                    kv_quant_mode=d_qmode,
                )
                d_1_real = int(d_spec.page_size_bytes)
            if d_1_real > 0:
                page_sizes.append(d_1_real)

    if len(page_sizes) < 2:
        return None
    eff = page_sizes[0]
    for p_i in page_sizes[1:]:
        pair_max = max(eff, p_i)
        pair_lcm = math.lcm(eff, p_i)
        eff = pair_lcm if pair_lcm <= 4 * pair_max else pair_max
    return eff


def _make_fixed_page_backend_proxy(mkv_cls: Any, fixed_1tok_bytes: int) -> Any:
    """Thin subclass of `mkv_cls` whose `customize_spec` reports `fixed_1tok_bytes`
    for 1-token hybrid alignment probes without triggering `page_size_padded < unpadded`.
    """
    class _HybridAlignBackendProxy(mkv_cls):  # type: ignore[misc, valid-type]
        @classmethod
        def customize_spec(cls, spec: Any) -> Any:
            if (
                dataclasses.is_dataclass(spec)
                and hasattr(spec, "num_head_slots")
                and hasattr(spec, "state_content_bytes")
            ):
                return dataclasses.replace(
                    spec,
                    num_head_slots=1,
                    state_content_bytes=int(fixed_1tok_bytes),
                    page_size_padded=None,
                )
            return types.SimpleNamespace(
                state_content_bytes=int(fixed_1tok_bytes),
                page_size_bytes=int(fixed_1tok_bytes),
            )

    return _HybridAlignBackendProxy


def _install_vllm_backend_and_hooks() -> List[str]:
    """Register the out-of-tree ManifoldKV attention backends and lightweight
    platform / model-loader hooks on stock (unpatched) vLLM.

    No-op when vLLM's attention backend registry is unavailable (e.g. in
    lightweight mock tests) or when in-tree PR #72859 already provides
    `AttentionBackendEnum.MANIFOLD_KV`.
    """
    notes: List[str] = []
    try:
        reg_mod = importlib.import_module("vllm.v1.attention.backends.registry")
    except Exception:  # noqa: BLE001
        return notes
    enum_cls = getattr(reg_mod, "AttentionBackendEnum", None)
    if enum_cls is None or not hasattr(enum_cls, "register"):
        return notes

    # If in-tree PR #72859 is already present, do not shadow its routing.
    if hasattr(enum_cls, "MANIFOLD_KV"):
        return notes

    registered_enums: Dict[str, Any] = {}
    for dtype, (enum_name, cls_path) in _BACKEND_ENUM_MAP.items():
        if hasattr(enum_cls, enum_name):
            registered_enums[dtype] = getattr(enum_cls, enum_name)
        else:
            try:
                registered_enums[dtype] = enum_cls.register(enum_name, cls_path)
            except Exception as exc:  # noqa: BLE001
                _LOG.debug("ManifoldKV: skipped backend enum %s (%s)", enum_name, exc)

    if not registered_enums:
        return notes
    _install_enum_reduce_hook(enum_cls)
    notes.append("registered %d out-of-tree attention backends" % len(registered_enums))

    def _should_route_to_manifold(
        selected_backend: Any,
        kv_dtype: Any,
        attn_selector_config: Any,
    ) -> bool:
        """True when a `giga_*`/`manifold_*` KV dtype should route to its ManifoldAttentionBackend.

        Routes when `selected_backend is None` OR when a model config (e.g. Gemma-4 /
        EmbeddingGemma2 on non-FA4 GPUs) auto-forced `TRITON_ATTN`, which never
        supports `giga_*`/`manifold_*` KV dtypes. Rejects MLA, encoder/cross-attention,
        `use_mm_prefix`, `use_adaptive_verification`, unsupported `head_size`, and
        `use_non_causal` (when `GIGAKV_NON_CAUSAL_NATIVE=0`).
        """
        if kv_dtype not in registered_enums:
            return False
        if getattr(attn_selector_config, "use_mla", False):
            return False
        if getattr(attn_selector_config, "use_mm_prefix", False):
            return False
        if getattr(attn_selector_config, "use_adaptive_verification", False):
            return False
        if getattr(attn_selector_config, "logits_soft_cap", None) is not None:
            return False
        if getattr(attn_selector_config, "alibi_slopes", None) is not None:
            return False
        if getattr(attn_selector_config, "use_non_causal", False) and (
            not _is_non_causal_native_enabled()
        ):
            return False
        hs = getattr(attn_selector_config, "head_size", None)
        if isinstance(hs, int) and hs not in (64, 128, 256, 512):
            return False
        attn_type = getattr(attn_selector_config, "attn_type", None)
        if attn_type is not None:
            atype_u = str(getattr(attn_type, "value", attn_type)).upper()
            if "ENCODER" in atype_u or "CROSS" in atype_u:
                return False
        if selected_backend is None:
            return True
        if selected_backend in registered_enums.values():
            return False
        bname = getattr(selected_backend, "name", None)
        if not isinstance(bname, str):
            bname = str(selected_backend)
        bname_u = bname.upper()
        if bname_u.startswith(("MANIFOLD_", "GIGA_")):
            return False
        if bname_u == "TRITON_ATTN" or bname_u.endswith(".TRITON_ATTN"):
            _LOG.info(
                "ManifoldKV: overriding forced TRITON_ATTN backend with %s for kv_cache_dtype=%s",
                registered_enums[kv_dtype],
                kv_dtype,
            )
            return True
        return False

    def _fallback_selector_config(attn_selector_config: Any, kv_dtype: Any) -> Any:
        """Universal safety net: when GigaKV declines a layer whose `kv_cache_dtype`
        is a registered `giga_*`/`manifold_*` dtype (e.g. encoder, MLA, mm_prefix,
        adaptive verification, non-causal with native disabled), downgrade the
        selector's `kv_cache_dtype` to `"auto"` so stock vLLM selects FA/FlashInfer
        instead of crashing with `No valid attention backend found`.
        """
        if kv_dtype not in registered_enums:
            return attn_selector_config
        try:
            if dataclasses.is_dataclass(attn_selector_config):
                return dataclasses.replace(attn_selector_config, kv_cache_dtype="auto")
        except Exception:  # noqa: BLE001
            pass
        try:
            cfg_copy = copy.copy(attn_selector_config)
            cfg_copy.kv_cache_dtype = "auto"
            return cfg_copy
        except Exception:  # noqa: BLE001
            return attn_selector_config

    # 1. CUDA platform backend routing for manifold_* dtypes (only if CUDA is
    # active or already imported, so we never drag in unnecessary platforms).
    want_cuda = "vllm.platforms.cuda" in sys.modules or torch.cuda.is_available()
    if want_cuda:
        try:
            cuda_mod = importlib.import_module("vllm.platforms.cuda")
            cuda_targets: List[Any] = []
            for cname in ("CudaPlatformBase", "CudaPlatform"):
                cobj = getattr(cuda_mod, cname, None)
                if (
                    cobj is not None
                    and "get_attn_backend_cls" in cobj.__dict__
                    and not getattr(cobj, "_mkv_plugin_patched", False)
                ):
                    cuda_targets.append(cobj)
            if not cuda_targets:
                cobj = getattr(cuda_mod, "CudaPlatformBase", None) or getattr(
                    cuda_mod, "CudaPlatform", None
                )
                if cobj is not None and not getattr(cobj, "_mkv_plugin_patched", False):
                    cuda_targets.append(cobj)
            for cuda_cls in cuda_targets:
                orig_cuda_get = cuda_cls.get_attn_backend_cls.__func__

                def _make_cuda_get(_orig):
                    @classmethod  # type: ignore[misc]
                    def _mkv_cuda_get_attn_backend_cls(
                        cls, selected_backend, attn_selector_config, *args, **kwargs
                    ):
                        kv_dtype = getattr(attn_selector_config, "kv_cache_dtype", None)
                        if _should_route_to_manifold(
                            selected_backend, kv_dtype, attn_selector_config
                        ):
                            selected_backend = registered_enums[kv_dtype]
                        elif (
                            kv_dtype in registered_enums
                            and selected_backend not in registered_enums.values()
                        ):
                            attn_selector_config = _fallback_selector_config(
                                attn_selector_config, kv_dtype
                            )
                        return _orig(
                            cls, selected_backend, attn_selector_config, *args, **kwargs
                        )
                    return _mkv_cuda_get_attn_backend_cls

                cuda_cls.get_attn_backend_cls = _make_cuda_get(orig_cuda_get)
                cuda_cls._mkv_plugin_patched = True
                notes.append("hooked %s" % cuda_cls.__name__)
        except Exception:  # noqa: BLE001
            pass

    # 2. Intel XPU platform backend routing for manifold_* dtypes.
    # Never unconditionally import `vllm.platforms.xpu` on CUDA hosts because
    # its top-level import overrides `torch.accelerator.get_memory_info` and
    # `FLASH_ATTN_MLA` when `vllm_xpu_kernels` is installed.
    has_xpu = hasattr(torch, "xpu") and bool(torch.xpu.is_available())
    if "vllm.platforms.xpu" in sys.modules or has_xpu:
        try:
            xpu_mod = importlib.import_module("vllm.platforms.xpu")
            xpu_targets: List[Any] = []
            for cname in ("XPUPlatformBase", "XPUPlatform"):
                cobj = getattr(xpu_mod, cname, None)
                if (
                    cobj is not None
                    and "get_attn_backend_cls" in cobj.__dict__
                    and not getattr(cobj, "_mkv_plugin_patched", False)
                ):
                    xpu_targets.append(cobj)
            if not xpu_targets:
                cobj = getattr(xpu_mod, "XPUPlatformBase", None) or getattr(
                    xpu_mod, "XPUPlatform", None
                )
                if cobj is not None and not getattr(cobj, "_mkv_plugin_patched", False):
                    xpu_targets.append(cobj)
            for xpu_cls in xpu_targets:
                orig_xpu_get = xpu_cls.get_attn_backend_cls.__func__

                def _make_xpu_get(_orig):
                    @classmethod  # type: ignore[misc]
                    def _mkv_xpu_get_attn_backend_cls(
                        cls, selected_backend, attn_selector_config, *args, **kwargs
                    ):
                        kv_dtype = getattr(attn_selector_config, "kv_cache_dtype", None)
                        if _should_route_to_manifold(
                            selected_backend, kv_dtype, attn_selector_config
                        ):
                            return registered_enums[kv_dtype].get_path()
                        attn_type = getattr(attn_selector_config, "attn_type", None)
                        atype_x = (
                            str(getattr(attn_type, "value", attn_type)).upper()
                            if attn_type is not None
                            else ""
                        )
                        is_encoder = "ENCODER" in atype_x or "CROSS" in atype_x
                        hs = getattr(attn_selector_config, "head_size", None)
                        bad_hs = isinstance(hs, int) and hs not in (64, 128, 256, 512)
                        bad_non_causal = bool(
                            getattr(attn_selector_config, "use_non_causal", False)
                        ) and (not _is_non_causal_native_enabled())
                        if (
                            selected_backend in registered_enums.values()
                            and kv_dtype in registered_enums
                            and selected_backend == registered_enums[kv_dtype]
                            and not getattr(attn_selector_config, "use_mla", False)
                            and not getattr(attn_selector_config, "use_mm_prefix", False)
                            and not getattr(
                                attn_selector_config, "use_adaptive_verification", False
                            )
                            and getattr(attn_selector_config, "logits_soft_cap", None) is None
                            and getattr(attn_selector_config, "alibi_slopes", None) is None
                            and not bad_non_causal
                            and not bad_hs
                            and not is_encoder
                        ):
                            return selected_backend.get_path()
                        if (
                            kv_dtype in registered_enums
                            and selected_backend not in registered_enums.values()
                        ):
                            attn_selector_config = _fallback_selector_config(
                                attn_selector_config, kv_dtype
                            )
                        return _orig(
                            cls, selected_backend, attn_selector_config, *args, **kwargs
                        )
                    return _mkv_xpu_get_attn_backend_cls

                xpu_cls.get_attn_backend_cls = _make_xpu_get(orig_xpu_get)
                xpu_cls._mkv_plugin_patched = True
                notes.append("hooked %s" % xpu_cls.__name__)
        except Exception:  # noqa: BLE001
            pass

    # Install metadata-builder dtype isolation, non-causal drafter hooks, and
    # Attention-layer universal fallback eagerly so custom model loaders or
    # drafter loaders that bypass BaseModelLoader are always covered.
    _install_metadata_builder_dtype_hook()
    _install_non_causal_drafter_hooks()
    _install_attention_layer_fallback_hook()

    # 3. Hybrid + heterogeneous skip-layers block-size alignment hooks on stock vLLM
    try:
        plat_iface = importlib.import_module("vllm.platforms.interface")
        plat_cls = getattr(plat_iface, "Platform", None)
        if (
            plat_cls is not None
            and hasattr(plat_cls, "_align_hybrid_block_size")
            and not getattr(plat_cls, "_mkv_hybrid_patched", False)
        ):
            orig_align_hybrid = plat_cls._align_hybrid_block_size.__func__

            @classmethod  # type: ignore[misc]
            def _mkv_align_hybrid_block_size(cls, vllm_config, backend_cls):
                cache_dtype = getattr(
                    getattr(vllm_config, "cache_config", None), "cache_dtype", ""
                )
                if (
                    isinstance(cache_dtype, str)
                    and cache_dtype in _ALL_BACKEND_ENUM_MAP
                    and not getattr(vllm_config.model_config, "use_mla", False)
                ):
                    from gigakv.vllm_attn_backend import MANIFOLD_BACKEND_CLASSES
                    from gigakv.vllm_ops import compute_safe_l0_skip_config

                    mkv_cls = MANIFOLD_BACKEND_CLASSES.get(cache_dtype)
                    if mkv_cls is not None:
                        eff_a1 = _compute_hybrid_effective_page_size(
                            vllm_config, cache_dtype, mkv_cls
                        )
                        if eff_a1 is not None and eff_a1 > 0:
                            backend_cls = _make_fixed_page_backend_proxy(mkv_cls, eff_a1)
                        else:
                            backend_cls = mkv_cls
                    # Guard against vLLM #75841 LCM page-size blowup when L0 skip is requested
                    skip_l0, sep_grp, reason = compute_safe_l0_skip_config(
                        is_hybrid=True,
                        attn_block_size=int(
                            getattr(
                                getattr(vllm_config, "cache_config", None),
                                "block_size",
                                64,
                            )
                            or 64
                        ),
                        has_separate_page_groups=bool(
                            getattr(
                                getattr(vllm_config, "cache_config", None),
                                "enable_separate_page_groups",
                                False,
                            )
                        ),
                    )
                    if not skip_l0 and reason.startswith("blocked_hybrid"):
                        _LOG.warning(
                            "ManifoldKV: %s — keeping Layer-0 quantized on hybrid model to avoid LCM block-size blowup.",
                            reason,
                        )
                return orig_align_hybrid(cls, vllm_config, backend_cls)

            plat_cls._align_hybrid_block_size = _mkv_align_hybrid_block_size
            plat_cls._mkv_hybrid_patched = True
            notes.append("hooked Platform._align_hybrid_block_size")

        if (
            plat_cls is not None
            and hasattr(plat_cls, "_align_heterogeneous_kv_block_size")
            and not getattr(plat_cls, "_mkv_hetero_patched", False)
        ):
            orig_align_hetero = plat_cls._align_heterogeneous_kv_block_size.__func__

            @classmethod  # type: ignore[misc]
            def _mkv_align_heterogeneous_kv_block_size(cls, vllm_config, backend_cls):
                cache_dtype = getattr(
                    getattr(vllm_config, "cache_config", None), "cache_dtype", ""
                )
                if (
                    isinstance(cache_dtype, str)
                    and cache_dtype in _ALL_BACKEND_ENUM_MAP
                    and not getattr(vllm_config.model_config, "use_mla", False)
                ):
                    from gigakv.vllm_attn_backend import MANIFOLD_BACKEND_CLASSES

                    mkv_cls = MANIFOLD_BACKEND_CLASSES.get(cache_dtype)
                    if mkv_cls is not None:
                        eff_a1 = _compute_hybrid_effective_page_size(
                            vllm_config, cache_dtype, mkv_cls
                        )
                        if eff_a1 is not None and eff_a1 > 0:
                            backend_cls = _make_fixed_page_backend_proxy(mkv_cls, eff_a1)
                        else:
                            backend_cls = mkv_cls
                return orig_align_hetero(cls, vllm_config, backend_cls)

            plat_cls._align_heterogeneous_kv_block_size = (
                _mkv_align_heterogeneous_kv_block_size
            )
            plat_cls._mkv_hetero_patched = True
            notes.append("hooked Platform._align_heterogeneous_kv_block_size")
    except Exception:  # noqa: BLE001
        pass

    # 4. Post-load QK-norm Cauchy-Schwarz preconditioning attachment across
    # BaseModelLoader and subclasses that override load_model without super().
    def _wrap_load_model(orig_fn):
        def _mkv_load_model(self, vllm_config, model_config, *args, **kwargs):
            cache_dtype = getattr(
                getattr(vllm_config, "cache_config", None), "cache_dtype", ""
            )
            spec_kv_dtype = getattr(
                getattr(vllm_config, "speculative_config", None), "kv_cache_dtype", ""
            )
            is_mkv_active = (
                isinstance(cache_dtype, str) and cache_dtype.startswith(DTYPE_PREFIXES)
            ) or (
                isinstance(spec_kv_dtype, str) and spec_kv_dtype.startswith(DTYPE_PREFIXES)
            )
            if is_mkv_active:
                # Install worker-only lazy hooks strictly BEFORE model instantiation
                # so Attention / MLAAttention fallback and metadata-builder dtype
                # isolation are active from the very first layer constructed.
                _install_metadata_builder_dtype_hook()
                _install_attention_layer_fallback_hook()
                if getattr(vllm_config, "speculative_config", None) is not None:
                    _install_non_causal_drafter_hooks()

            model = orig_fn(self, vllm_config, model_config, *args, **kwargs)
            is_mla_model = bool(
                getattr(model_config, "use_mla", False)
                or getattr(getattr(vllm_config, "model_config", None), "use_mla", False)
            )
            if is_mkv_active and is_mla_model:
                _LOG.warning(
                    "GigaKV: skipping compressed KV attachment/absorption for MLA model "
                    "(use_mla=True); layers run on native MLA backend with kv_cache_dtype='auto'."
                )
                return model
            if is_mkv_active:

                from gigakv.vllm_ops import (
                    _detect_hybrid_attention_model,
                    absorb_value_rotation_into_model as _absorb_rv,
                    attach_manifold_dual_band_carriers,
                    attach_manifold_qk_norm_weights,
                    is_auto_absorb_rv_enabled,
                    is_dual_band_dc_enabled,
                    should_skip_layer0_keys,
                )

                non_mkv_preexisting: Dict[int, set[str]] = {}
                non_mkv_attns: List[Any] = []
                for _, mod in model.named_modules():
                    attn = getattr(mod, "attn", None)
                    if attn is not None and not _is_manifold_attn_module(attn):
                        aid = id(attn)
                        if aid not in non_mkv_preexisting:
                            pre_attrs = {
                                attr for attr in _MKV_LAYER_ATTRS if hasattr(attn, attr)
                            }
                            pre_attrs.update(
                                k for k in getattr(attn, "__dict__", ()) if k.startswith("_mkv_")
                            )
                            non_mkv_preexisting[aid] = pre_attrs
                            non_mkv_attns.append(attn)

                n_qk = attach_manifold_qk_norm_weights(model)
                n_db = attach_manifold_dual_band_carriers(
                    model,
                    block_size=int(
                        getattr(getattr(vllm_config, "cache_config", None), "block_size", 64)
                        or 64
                    ),
                    attach_carrier=is_dual_band_dc_enabled(),
                )
                for attn in non_mkv_attns:
                    pre = non_mkv_preexisting.get(id(attn), set())
                    strip_attrs = set(_MKV_LAYER_ATTRS)
                    strip_attrs.update(
                        k for k in list(getattr(attn, "__dict__", ())) if k.startswith("_mkv_")
                    )
                    for attr in strip_attrs:
                        if attr not in pre and hasattr(attn, attr):
                            try:
                                delattr(attn, attr)
                            except Exception:  # noqa: BLE001
                                pass

                is_hybrid = _detect_hybrid_attention_model(model)
                blk_sz = int(
                    getattr(getattr(vllm_config, "cache_config", None), "block_size", 64)
                    or 64
                )
                sep_grp = bool(
                    getattr(
                        getattr(vllm_config, "cache_config", None),
                        "enable_separate_page_groups",
                        False,
                    )
                )
                n_rv_absorbed = 0
                has_lora = getattr(vllm_config, "lora_config", None) is not None
                m_cls_l = type(model).__name__.lower()
                is_spec_draft = (
                    hasattr(model, "precompute_and_store_context_kv")
                    or hasattr(model, "dspark_layers")
                    or any(
                        tok in m_cls_l
                        for tok in ("dflash", "dspark", "dspine", "xpress", "speculator")
                    )
                )
                if (
                    is_auto_absorb_rv_enabled()
                    and not has_lora
                    and not is_spec_draft
                    and not getattr(model, "absorbed_manifold_rv", False)
                ):
                    n_rv_absorbed = _absorb_rv(model)
                    if n_rv_absorbed > 0:
                        _LOG.info(
                            "GigaKV plugin absorbed R_v into %d unquantized attention layer(s).",
                            n_rv_absorbed,
                        )

                for mod_name, mod in model.named_modules():
                    attn = getattr(mod, "attn", None)
                    if attn is not None and _is_manifold_attn_module(attn):
                        is_kv_share_attn = (
                            getattr(attn, "kv_sharing_target_layer_name", None) is not None
                            or getattr(
                                getattr(attn, "impl", None),
                                "kv_sharing_target_layer_name",
                                None,
                            )
                            is not None
                        )
                        mod_flag = getattr(mod, "_mkv_absorbed_rv", None)
                        if is_kv_share_attn:
                            attn._mkv_absorbed_rv = False
                        elif mod_flag is not None:
                            attn._mkv_absorbed_rv = bool(mod_flag)
                        if should_skip_layer0_keys(
                            layer_name=mod_name,
                            is_hybrid=is_hybrid,
                            attn_block_size=blk_sz,
                            has_separate_page_groups=sep_grp,
                        ):
                            attn._mkv_skip_l0_keys = True
                if n_qk > 0:
                    _LOG.info(
                        "ManifoldKV plugin attached post-RoPE Cauchy-Schwarz "
                        "preconditioning to %d QK-norm attention layers.",
                        n_qk,
                    )
                if n_db > 0:
                    _LOG.info(
                        "ManifoldKV plugin attached Dual-Band DC k_proj.bias carriers "
                        "to %d attention layers.",
                        n_db,
                    )
            return model

        return _mkv_load_model

    for loader_mod_path, loader_cls_name in (
        ("vllm.model_executor.model_loader.base_loader", "BaseModelLoader"),
        (
            "vllm.model_executor.model_loader.weight_cache.ipc_loader",
            "IpcModelLoader",
        ),
        (
            "vllm.model_executor.model_loader.weight_cache.weight_seed.loader",
            "PeerModelLoader",
        ),
        (
            "vllm.model_executor.model_loader.ipc_weight_cache_loader",
            "IpcWeightCacheLoader",
        ),
        (
            "vllm.model_executor.model_loader.modelexpress_loader",
            "ModelExpressModelLoader",
        ),
        (
            "vllm.model_executor.model_loader.tensorizer_loader",
            "TensorizerLoader",
        ),
    ):
        try:
            loader_mod = importlib.import_module(loader_mod_path)
            loader_cls = getattr(loader_mod, loader_cls_name, None)
            if (
                loader_cls is not None
                and "load_model" in loader_cls.__dict__
                and not getattr(loader_cls, "_mkv_plugin_patched", False)
            ):
                loader_cls.load_model = _wrap_load_model(loader_cls.load_model)
                loader_cls._mkv_plugin_patched = True
                notes.append("hooked %s" % loader_cls_name)
        except Exception:  # noqa: BLE001
            pass

    return notes


def registered_dtypes() -> Tuple[str, ...]:
    """dtypes that actually reached vLLM (empty without vLLM, by design)."""
    return register().registered


def reset_registration() -> None:
    """Forget the cached :func:`register` result (tests, re-registration)."""
    global _REGISTRATION
    _REGISTRATION = None


def preset_from_env() -> Optional[str]:
    """Read `GIGAKV_DTYPE` / `GIGA_KV` / `MANIFOLD_KV`, validated against the presets."""
    raw = (
        os.environ.get("GIGAKV_DTYPE", "").strip()
        or os.environ.get("GIGA_KV", "").strip()
        or os.environ.get(DTYPE_ENV_VAR, "").strip()
    )
    if not raw:
        return None
    return preset_name_for_dtype(raw)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """`python -m manifold_kv.plugin` -- print what this install would register."""
    import argparse
    import json

    parser = argparse.ArgumentParser(
        prog="python -m gigakv.plugin",
        description="Show the ManifoldKV kv_cache_dtype table and registration status.",
    )
    parser.add_argument("--json", action="store_true", help="emit JSON instead of text")
    parser.add_argument("--num-kv-heads", type=int, default=8, help="KV heads for bytes/token")
    args = parser.parse_args(list(argv) if argv is not None else None)

    result = register()
    rows = describe_dtypes(num_kv_heads=args.num_kv_heads)
    if args.json:
        print(
            json.dumps(
                {
                    "vllm_available": result.vllm_available,
                    "hook": result.hook,
                    "registered": list(result.registered),
                    "reason": result.reason,
                    "dtypes": rows,
                },
                indent=2,
            )
        )
        return 0

    print("ManifoldKV kv_cache_dtype table (v2 B=64 wire format, K+V per head per token)")
    print(
        "%-24s %5s %5s %8s %9s %8s %12s"
        % ("dtype", "K", "V", "bpw-coord", "B/head/tok", "ratio", "B/tok@H")
    )
    for row in rows:
        print(
            "%-24s %5d %5d %9.3f %10.1f %8.3fx %11.0f"
            % (
                row["dtype"],
                row["k_bits"],
                row["v_bits"],
                row["bits_per_coordinate"],
                row["bytes_per_head_per_token"],
                row["compression_ratio"],
                row.get("bytes_per_token", float("nan")),
            )
        )
    print()
    print("vllm available: %s" % result.vllm_available)
    print("registration:   %s" % result.reason)
    return 0


__all__ = [
    "DTYPE_PREFIX",
    "DTYPE_PREFIXES",
    "DTYPE_ALIASES",
    "DTYPE_ENV_VAR",
    "PROFILES",
    "INSTALL_HINT",
    "RegistrationResult",
    "ManifoldKVDTypeHandler",
    "available_profiles",
    "apply_profile",
    "kv_capacity_report",
    "format_kv_capacity_report",
    "absorb_value_rotation_into_model",
    "register",
    "registered_dtypes",
    "reset_registration",
    "have_vllm",
    "handlers",
    "describe_dtypes",
    "normalize_dtype",
    "is_giga_dtype",
    "is_manifold_dtype",
    "supported_dtypes",
    "config_for_dtype",
    "preset_name_for_dtype",
    "handler_for_dtype",
    "bytes_per_head_per_token",
    "bytes_per_token",
    "compression_ratio",
    "page_geometry",
    "preset_from_env",
]

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
