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

import contextlib
import copy
import dataclasses
import difflib
import hashlib
import importlib
import importlib.util
import inspect
import logging
import math
import os
import sys
import threading
import types
import weakref
from collections.abc import Iterable as _AbcIterable, Iterator as _AbcIterator
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import torch

from .layout import PRESETS, ManifoldKVConfig

try:
    HAVE_VLLM: bool = importlib.util.find_spec("vllm") is not None
except (ImportError, ValueError):
    HAVE_VLLM = False


def _vllm_backend_mod() -> Any:
    """Lazily import `.vllm_backend` so importing `gigakv.plugin` never eagerly imports vLLM."""
    return importlib.import_module(f"{__package__}.vllm_backend")


def __getattr__(name: str) -> Any:
    if name in ("ManifoldKVDTypeHandler", "handler_for", "page_geometry"):
        return getattr(_vllm_backend_mod(), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

_LOG = logging.getLogger("manifold_kv")

#: Legacy prefix kept for backward compatibility; see :data:`DTYPE_PREFIXES`.
DTYPE_PREFIX = "manifold_"

#: Supported prefixes for GigaKV primary and backward-compatible ManifoldKV dtypes.
DTYPE_PREFIXES: Tuple[str, ...] = ("giga_", "manifold_")

#: Accepted spellings that are not the canonical preset name.
DTYPE_ALIASES: Mapping[str, str] = {
    "gkv_": "giga_",  # gkv_4b4b -> giga_4b4b
    "gigakv_": "giga_",
    "giga_kv_": "giga_",
    "giga-": "giga_",
    "mkv_": "manifold_",  # mkv_4b2b -> manifold_4b2b
    "manifoldkv_": "manifold_",
    "manifold_kv_": "manifold_",
    "manifold-": "manifold_",
}

#: Canonical registry of recognized GigaKV / ManifoldKV environment variables (#208 P1-2, #299).
KNOWN_ENV_VARS: frozenset[str] = frozenset({
    "GIGAKV_2B_CODEBOOK",
    "GIGAKV_4B_CODEBOOK",
    "GIGAKV_5B_FP8_MMA",
    "GIGAKV_ABSORBED_RV",
    "GIGAKV_AUTO_ABSORB_RV",
    "GIGAKV_DISABLE_FP8_MMA",
    "GIGAKV_DTYPE",
    "GIGAKV_FP8_MMA",
    "GIGAKV_NON_CAUSAL_NATIVE",
    "GIGAKV_PROFILE",
    "GIGAKV_RHT2",
    "GIGAKV_V_PROJ_EXACT",
    "GIGA_KV",
    "MANIFOLD_KV",
    "MANIFOLD_KV_ABSORBED_RV",
    "MANIFOLD_KV_PAGE_SIZE",
    "MANIFOLD_KV_PROFILE",
    "MANIFOLD_KV_SKIP_L0_FORCE_HYBRID",
    "MANIFOLD_KV_SKIP_L0_KEYS",
    "VLLM_MANIFOLD_ALLOW_K2_DEMOTE",
    "VLLM_MANIFOLD_ALLOW_PREABSORBED_TENSORIZER",
    "VLLM_MANIFOLD_ANCHOR_PAGE_16",
    "VLLM_MANIFOLD_AUTO_ABSORB_RV",
    "VLLM_MANIFOLD_AUTO_DEMOTE",
    "VLLM_MANIFOLD_BP_TAIL",
    "VLLM_MANIFOLD_CUDAGRAPH_NEVER",
    "VLLM_MANIFOLD_DEMOTE_CRITICAL_WATER",
    "VLLM_MANIFOLD_DEMOTE_HIGH_WATER",
    "VLLM_MANIFOLD_DEQUANT_SLAB_MIB",
    "VLLM_MANIFOLD_DEQUANT_SLAB_TOKENS",
    "VLLM_MANIFOLD_DISABLE_FP8_MMA",
    "VLLM_MANIFOLD_DUAL_BAND_DC",
    "VLLM_MANIFOLD_FP8_MMA",
    "VLLM_MANIFOLD_LOCAL_TAIL",
    "VLLM_MANIFOLD_LOCAL_TAIL_SLOTS",
    "VLLM_MANIFOLD_MAX_DEMOTE_TIER",
    "VLLM_MANIFOLD_PROTECTED_RECENT_PAGES",
    "VLLM_MANIFOLD_PROTECTED_RECENT_TURNS",
    "VLLM_MANIFOLD_RHT2",
    "VLLM_MANIFOLD_ROTATION",
    "VLLM_MANIFOLD_SINK_MAP_CAP",
    "VLLM_MANIFOLD_SINK_SLOTS",
    "VLLM_MANIFOLD_SKIP_L0_KEYS",
    "VLLM_MANIFOLD_TAIL_DTYPE",
    "VLLM_MANIFOLD_USE_SCRATCH_PREFILL",
    "VLLM_MANIFOLD_VALUE_COHERENCE",
    "VLLM_MANIFOLD_VALUE_SCALE",
})

_REGISTER_LOCK = threading.RLock()
_LOAD_MODEL_LOCAL = threading.local()
_RAY_ENV_PREFIXES: Tuple[str, ...] = ("GIGAKV_", "MANIFOLD_KV", "GIGA_KV")


def _ensure_ray_env_var_prefixes() -> None:
    """Ensure Ray multi-node workers copy GigaKV/ManifoldKV env vars (#214 P0-1)."""
    cur = os.environ.get("VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY", "")
    existing = [p.strip() for p in cur.split(",") if p.strip()]
    changed = False
    for pfx in _RAY_ENV_PREFIXES:
        if pfx not in existing:
            existing.append(pfx)
            changed = True
    if changed:
        os.environ["VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY"] = ",".join(existing)
    try:
        ray_env = importlib.import_module("vllm.ray.ray_env")
        dflt = getattr(ray_env, "DEFAULT_ENV_VAR_PREFIXES", None)
        if isinstance(dflt, set):
            dflt.update(_RAY_ENV_PREFIXES)
        elif isinstance(dflt, list):
            for pfx in _RAY_ENV_PREFIXES:
                if pfx not in dflt:
                    dflt.append(pfx)
    except Exception:  # noqa: BLE001
        pass


def _warn_unknown_env_vars(environ: Optional[Mapping[str, str]] = None) -> List[str]:
    """Warn on unrecognized/typo `GIGAKV_*`/`VLLM_MANIFOLD_*`/`MANIFOLD_KV*` env vars (#208 P1-2)."""
    env_map = os.environ if environ is None else environ
    unknown: List[str] = []
    for k in sorted(env_map):
        if k.startswith(("GIGAKV_", "VLLM_MANIFOLD_", "MANIFOLD_KV")) and k not in KNOWN_ENV_VARS:
            unknown.append(k)
            matches = difflib.get_close_matches(k, sorted(KNOWN_ENV_VARS), n=2, cutoff=0.6)
            hint = (" Did you mean: %s?" % ", ".join(matches)) if matches else ""
            _LOG.warning(
                "GigaKV: unrecognized environment variable %s=%r (ignored).%s",
                k,
                env_map.get(k, ""),
                hint,
            )
    return unknown


def _parse_bool_env(*names: str, default: bool = False) -> bool:
    for nm in names:
        raw = os.environ.get(nm)
        if raw is not None and raw.strip() != "":
            val = raw.strip().lower()
            if val in ("1", "true", "yes", "on"):
                return True
            if val in ("0", "false", "no", "off"):
                return False
    return bool(default)


def gigakv_wire_fingerprint(vllm_config: Any = None) -> str:
    """Deterministic wire-format fingerprint covering preset, canonical runtime
    rotation basis, codebook, and encoding options so NIXL/Mooncake PD-disaggregation
    never pairs incompatible Prefill and Decode workers (#210 P0-5, #340 P1-3).
    """
    cache_cfg = getattr(vllm_config, "cache_config", None) if vllm_config is not None else None
    raw_dt = getattr(cache_cfg, "cache_dtype", "") if cache_cfg is not None else ""
    canon_dt = normalize_dtype(raw_dt) if (isinstance(raw_dt, str) and is_manifold_dtype(raw_dt)) else str(raw_dt)
    if canon_dt.startswith("manifold_"):
        _g_equiv = "giga_" + canon_dt[len("manifold_") :]
        if _g_equiv in PRESETS:
            canon_dt = _g_equiv

    # Hash canonical runtime booleans rather than raw alias env strings (#340 P1-3, #367 P1-3)
    try:
        from gigakv import vllm_ops as _vops

        rht2_on = bool(_vops.is_rht2_enabled())
        dual_band_on = bool(_vops.is_dual_band_dc_enabled())
        skip_l0_on = bool(_vops.compute_safe_l0_skip_config(is_hybrid=False)[0])
        fp8_5b_on = bool(getattr(_vops, "_is_5b_fp8_mma_enabled", lambda: False)())
        v_proj_exact_on = (
            bool(_vops.get_manifold_preset(canon_dt).v_use_proj_exact)
            if canon_dt in PRESETS
            else _parse_bool_env("GIGAKV_V_PROJ_EXACT", default=False)
        )
        cb2_lm = bool(getattr(_vops, "_is_2b_lm2_codebook_enabled")())
        cb4_lm = bool(getattr(_vops, "_is_4b_lm4_codebook_enabled")())
    except Exception:  # noqa: BLE001
        rot_raw = os.environ.get("VLLM_MANIFOLD_ROTATION", "").strip().lower()
        if rot_raw in ("rht2", "fwht", "fwht2"):
            rht2_on = True
        elif rot_raw in ("haar", "qr", "ortho"):
            rht2_on = False
        else:
            rht2_on = _parse_bool_env("GIGAKV_RHT2", "VLLM_MANIFOLD_RHT2", default=False)
        dual_band_on = _parse_bool_env("VLLM_MANIFOLD_DUAL_BAND_DC", default=False)
        skip_l0_on = _parse_bool_env("MANIFOLD_KV_SKIP_L0_KEYS", "VLLM_MANIFOLD_SKIP_L0_KEYS", default=False)
        fp8_5b_on = _parse_bool_env("GIGAKV_5B_FP8_MMA", default=False)
        v_proj_exact_on = _parse_bool_env("GIGAKV_V_PROJ_EXACT", default=False)
        cb2_raw = os.environ.get("GIGAKV_2B_CODEBOOK", "dp2").strip().lower()
        cb4_raw = os.environ.get("GIGAKV_4B_CODEBOOK", "dp4").strip().lower()
        cb2_lm = cb2_raw in ("lm2", "lm", "continuous", "max1960", "legacy")
        cb4_lm = cb4_raw in ("lm4", "lm", "continuous", "max1960", "legacy")

    factors = {
        "preset": canon_dt,
        "rht2": "1" if rht2_on else "0",
        "cb2": "lm2" if cb2_lm else "dp2",
        "cb4": "lm4" if cb4_lm else "dp4",
        "fp8_5b": "1" if fp8_5b_on else "0",
        "v_proj_exact": "1" if v_proj_exact_on else "0",
        "dual_band": "1" if dual_band_on else "0",
        "skip_l0": "1" if skip_l0_on else "0",
        "block_size": int(getattr(cache_cfg, "block_size", 0) or 0) if cache_cfg is not None else 0,
    }
    payload = "|".join(f"{k}={v}" for k, v in sorted(factors.items()))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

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
            "manifold_4b_s4d2b + P=16 APC Anchor-Pages + "
            "hybrid-safe L0 key skip + FP64-reanchored Dual-Band DC + "
            "automatic KV-pressure Nested Demotion (K4V4->K4V2->K2V2)."
        ),
        "kv_cache_dtype": "manifold_4b_s4d2b",
        "env": {
            "GIGAKV_DTYPE": "manifold_4b_s4d2b",
            "MANIFOLD_KV": "manifold_4b_s4d2b",
            "VLLM_MANIFOLD_ANCHOR_PAGE_16": "1",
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


#: Env-var alias groups checked when `apply_profile(..., overwrite=False)` runs so
#: profile defaults never override a user-supplied legacy alias (`MANIFOLD_KV`, etc.).
_ENV_ALIAS_GROUPS: Tuple[Tuple[str, ...], ...] = (
    ("GIGAKV_DTYPE", "GIGA_KV", "MANIFOLD_KV"),
    ("GIGAKV_AUTO_ABSORB_RV", "VLLM_MANIFOLD_AUTO_ABSORB_RV"),
    ("GIGAKV_PROFILE", "MANIFOLD_KV_PROFILE"),
)

_ALL_PROFILE_ENV_KEYS: frozenset[str] = frozenset(
    k for _spec in PROFILES.values() for k in _spec["env"].keys()
)


def _alias_group_has_value(
    env: Mapping[str, str], key: str
) -> Optional[Tuple[str, str]]:
    for grp in _ENV_ALIAS_GROUPS:
        if key in grp:
            for alias in grp:
                val = env.get(alias)
                if val is not None and str(val).strip() != "":
                    return alias, str(val)
            return None
    val = env.get(key)
    if val is not None and str(val).strip() != "":
        return key, str(val)
    return None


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
    # Validate kv_cache_dtype_override BEFORE mutating target_env (#274 P1-2)
    resolved_override: Optional[str] = None
    if kv_cache_dtype_override is not None:
        resolved_override = preset_name_for_dtype(kv_cache_dtype_override)

    spec = PROFILES[key]
    target_env: MutableMapping[str, str] = os.environ if environ is None else environ
    applied: Dict[str, str] = {}
    if overwrite:
        # Clear knobs belonging only to OTHER profiles and legacy aliases so switching
        # profiles leaves no stale flags behind (#274 P1-2).
        for stale_k in _ALL_PROFILE_ENV_KEYS:
            if stale_k not in spec["env"] and stale_k in target_env:
                del target_env[stale_k]
        for legacy_k in (
            "GIGA_KV",
            "VLLM_MANIFOLD_AUTO_ABSORB_RV",
            "MANIFOLD_KV_PAGE_SIZE",
        ):
            if legacy_k not in spec["env"]:
                target_env.pop(legacy_k, None)
        target_env["GIGAKV_PROFILE"] = key
        if "MANIFOLD_KV_PROFILE" in target_env:
            target_env["MANIFOLD_KV_PROFILE"] = key
    for k, v in spec["env"].items():
        if overwrite:
            target_env[k] = str(v)
            applied[k] = str(v)
        else:
            existing = _alias_group_has_value(target_env, k)
            if existing is None:
                target_env[k] = str(v)
                applied[k] = str(v)
            else:
                applied[k] = existing[1]
    dtype = str(spec["kv_cache_dtype"])
    if resolved_override is not None:
        dtype = resolved_override
        target_env[DTYPE_ENV_VAR] = dtype
        applied[DTYPE_ENV_VAR] = dtype
        target_env.pop("GIGA_KV", None)
        if "GIGAKV_DTYPE" in spec["env"] or "GIGAKV_DTYPE" in target_env:
            target_env["GIGAKV_DTYPE"] = dtype
            applied["GIGAKV_DTYPE"] = dtype
    elif not overwrite:
        preserved = _alias_group_has_value(target_env, "GIGAKV_DTYPE")
        if preserved is not None and is_manifold_dtype(preserved[1]):
            dtype = normalize_dtype(preserved[1])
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
    p16: Optional[bool] = None,
) -> Dict[str, Any]:
    """Compute exact counted KV capacity & parallel-agent concurrency headroom."""
    canon = preset_name_for_dtype(dtype)
    h = handler_for_dtype(canon)
    if p16 is None:
        p16_env = os.environ.get("VLLM_MANIFOLD_ANCHOR_PAGE_16", "").strip().lower()
        ps_env = os.environ.get("MANIFOLD_KV_PAGE_SIZE", "").strip()
        p16_active = p16_env in ("1", "true", "yes", "on") or ps_env == "16"
    else:
        p16_active = bool(p16)
    bf16_b_h_t = 4.0 * float(head_dim)
    if p16_active:
        # P=16 Anchor-Page pool accounting: payload + per-page DC slab budget (4*D/16) (#279 P2-1)
        b_h_t = (
            float((head_dim * h.num_bits_key) // 8)
            + float((head_dim * h.num_bits_value) // 8)
            + 4.0
            + (4.0 * float(head_dim)) / 16.0
        )
    else:
        b_h_t = float(h.bytes_per_head_per_token())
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
        eff_shared = min(max(0, int(shared_prefix_tokens)), c)
        unique_per_agent = max(1, c - eff_shared)
        no_apc = max_tokens // c
        with_apc = (
            max(0, max_tokens - eff_shared) // unique_per_agent
            if max_tokens >= eff_shared
            else 0
        )
        with_apc_demote = (
            max(0, max_tokens_demoted - eff_shared) // unique_per_agent
            if max_tokens_demoted >= eff_shared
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
        "p16_active": p16_active,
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
            if k in KNOWN_ENV_VARS
        ]
        unknown = [
            f"{k}={v}"
            for k, v in env.items()
            if k.startswith(("GIGAKV_", "VLLM_MANIFOLD_", "MANIFOLD_KV")) and k not in KNOWN_ENV_VARS
        ]
        if active:
            lines.append("  active v4 knobs: " + " ".join(active))
        if unknown:
            lines.append("  unknown/ignored knobs: " + " ".join(unknown))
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
    "vllm.utils.torch_utils",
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
    for alias, canonical in sorted(DTYPE_ALIASES.items(), key=lambda kv: -len(kv[0])):
        alias_n = alias.replace("-", "_")
        if alias_n != canonical and s.startswith(alias_n):
            s = canonical + s[len(alias_n) :]
            break
    if s == "manifold_5b5b":
        s = "manifold_5b5b_fp16"
    elif s == "giga_5b4b":
        s = "giga_5b4b_fp16"
    elif s == "manifold_5b4b":
        s = "manifold_5b4b_fp16"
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
    """Every `kv_cache_dtype` string this package declares, in preset order."""
    return tuple(PRESETS)


def servable_dtypes() -> Tuple[str, ...]:
    """Every `kv_cache_dtype` backed by a live out-of-tree vLLM attention backend."""
    return tuple(_BACKEND_ENUM_MAP)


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


def handler_for_dtype(dtype: str) -> Any:
    """Handler object for `dtype`; usable with no vLLM installed."""
    return _vllm_backend_mod().handler_for(normalize_dtype(dtype))


def handlers() -> Dict[str, Any]:
    """The local registry: one handler per preset, keyed by canonical dtype string.

    This is what the plugin would hand to vLLM.  It is populated regardless of
    whether vLLM is importable, so byte accounting stays testable on a laptop.
    """
    handler_cls = _vllm_backend_mod().ManifoldKVDTypeHandler
    return {name: handler_cls(dtype=name, cfg=cfg) for name, cfg in PRESETS.items()}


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
    handler: Any,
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
        has_var_pos = any(
            p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
        )
    except (ValueError, TypeError):  # builtins / C callables
        positional = []
        n_positional = 2
        has_var_pos = False

    if n_positional >= 2:
        hook(name, handler)
        return
    if has_var_pos and n_positional == 0:
        try:
            result = hook(name, handler)
            if callable(result):
                result(handler)
            return
        except TypeError:
            result = hook(name)
            if callable(result):
                result(handler)
            return
    # One positional: either hook(name) -> decorator, or hook(handler).  The
    # parameter name breaks the tie; the TypeError retry covers anonymous signatures.
    single_param = positional[0].name.lower() if positional else ""
    if any(hint in single_param for hint in ("handler", "spec", "cls")):
        hook(handler)
        return
    try:
        result = hook(name)
    except TypeError:
        hook(handler)  # single-argument form that wants the handler object
        return
    if callable(result):  # decorator form: hook(name) -> decorator
        result(handler)


def _fallback_str_dtype_map(custom_dtypes: Sequence[str]) -> Tuple[str, List[str]]:
    """Teach vLLM's `STR_DTYPE_TO_TORCH_DTYPE`, `KV_CACHE_DTYPES`, and
    `QUANTIZED_KV_CACHE_DTYPES` (#268 P0-3) the GigaKV / ManifoldKV names
    (including the `manifold_5b5b` compatibility alias, #338 P1-6).
    """
    eff_dtypes = list(custom_dtypes)
    if "manifold_5b5b_fp16" in eff_dtypes and "manifold_5b5b" not in eff_dtypes:
        eff_dtypes.append("manifold_5b5b")
    patched: List[str] = []
    probe_paths = tuple(_STR_DTYPE_MAP_PATHS) + ("vllm.v1.kv_cache_interface",)
    for mod_path in probe_paths:
        try:
            mod = importlib.import_module(mod_path)
        except Exception:  # noqa: BLE001
            continue
        touched = False
        table = getattr(mod, "STR_DTYPE_TO_TORCH_DTYPE", None)
        if isinstance(table, dict):
            for name in eff_dtypes:
                table.setdefault(name, torch.uint8)
            touched = True
        kv_list = getattr(mod, "KV_CACHE_DTYPES", None)
        if isinstance(kv_list, list):
            for name in eff_dtypes:
                if name not in kv_list:
                    kv_list.append(name)
            touched = True
        q_dtypes = getattr(mod, "QUANTIZED_KV_CACHE_DTYPES", None)
        if isinstance(q_dtypes, set):
            q_dtypes.update(eff_dtypes)
            touched = True
        elif isinstance(q_dtypes, list):
            for name in eff_dtypes:
                if name not in q_dtypes:
                    q_dtypes.append(name)
            touched = True
        elif isinstance(q_dtypes, tuple):
            missing = tuple(n for n in eff_dtypes if n not in q_dtypes)
            if missing:
                try:
                    setattr(mod, "QUANTIZED_KV_CACHE_DTYPES", q_dtypes + missing)
                    touched = True
                except Exception:  # noqa: BLE001
                    pass
        # Mirror compat alias `manifold_5b5b` handler into vLLM's `_KV_CACHE_DTYPE_HANDLERS`
        # so `get_kv_quant_mode("manifold_5b5b")` resolves to `KVQuantMode.CUSTOM` (not NONE)
        # while keeping canonical `result.registered` / `register_kv_cache_dtype` unchanged (#486 P0-1, #492).
        h_map = getattr(mod, "_KV_CACHE_DTYPE_HANDLERS", None)
        if (
            isinstance(h_map, dict)
            and "manifold_5b5b_fp16" in h_map
            and "manifold_5b5b" not in h_map
        ):
            h_map["manifold_5b5b"] = h_map["manifold_5b5b_fp16"]
            touched = True
        if touched:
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
    with _REGISTER_LOCK:
        if _REGISTRATION is not None and not force:
            # Re-run idempotent platform hook installation if active platform appeared post-fork
            if _REGISTRATION.vllm_available:
                try:
                    _install_vllm_backend_and_hooks()
                except Exception:  # noqa: BLE001
                    pass
            return _REGISTRATION

        _ensure_ray_env_var_prefixes()
        _warn_unknown_env_vars()
        if os.environ.get("VLLM_USE_V1", "").strip() == "0":
            _LOG.warning(
                "GigaKV: VLLM_USE_V1=0 is set, but GigaKV requires vLLM V1; "
                "unset VLLM_USE_V1 or set VLLM_USE_V1=1."
            )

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
            # Report only actually-registered in-tree dtypes when inspectable (#272 P1-3)
            in_tree_found: List[str] = []
            for mod_path in _STR_DTYPE_MAP_PATHS:
                try:
                    mod = importlib.import_module(mod_path)
                    tbl = getattr(mod, "STR_DTYPE_TO_TORCH_DTYPE", None)
                    if isinstance(tbl, dict):
                        for k in _BACKEND_ENUM_MAP:
                            if k in tbl and k not in in_tree_found:
                                in_tree_found.append(k)
                except Exception:  # noqa: BLE001
                    pass
            try:
                kv_mod = importlib.import_module("vllm.v1.kv_cache_interface")
                qmode_cls = getattr(kv_mod, "KVQuantMode", None)
                if qmode_cls is not None:
                    for k in _BACKEND_ENUM_MAP:
                        if hasattr(qmode_cls, k.upper()) and k not in in_tree_found:
                            in_tree_found.append(k)
            except Exception:  # noqa: BLE001
                pass
            native = (
                tuple(in_tree_found)
                if in_tree_found
                else tuple(k for k in _BACKEND_ENUM_MAP if k in registry)
            )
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
            did_register = bool(patched or backend_notes)
            if backend_notes:
                reason = (
                    "registered %d GigaKV/ManifoldKV dtypes via %s%s"
                    % (
                        len(reg_dtypes),
                        ", ".join(patched) if patched else "out-of-tree backend registry",
                        ("; " + "; ".join(backend_notes)),
                    )
                )
                _LOG.info("GigaKV: %s", reason)
            else:
                reason = (
                    "no pluggable kv_cache_dtype hook found in vLLM; taught %s about %d ManifoldKV "
                    "dtypes (%s) so --kv-cache-dtype resolves to torch.uint8."
                    % (
                        ", ".join(patched) if patched else "no module",
                        len(reg_dtypes),
                        ", ".join(reg_dtypes),
                    )
                )
                _LOG.warning("GigaKV: %s", reason)
            result = RegistrationResult(
                vllm_available=True,
                hook=used or ("out_of_tree_backend" if backend_notes else None),
                registered=reg_dtypes if did_register else (),
                reason=reason,
                errors=tuple(errors),
            )
            _REGISTRATION = result
            return result

        # Check existing handler getter so register(force=True) avoids duplicate overwrite warnings
        existing_getter = None
        if hook_path:
            try:
                _hm = importlib.import_module(hook_path)
                existing_getter = getattr(_hm, "get_kv_cache_dtype_handler", None)
            except Exception:  # noqa: BLE001
                existing_getter = None

        registered: List[str] = []
        hook_errors: List[str] = list(errors)
        for name, handler in reg_items.items():
            try:
                already_ours = False
                if callable(existing_getter):
                    try:
                        prev_h = existing_getter(name)
                        if prev_h is not None and type(prev_h).__name__ == type(handler).__name__:
                            already_ours = True
                    except Exception:  # noqa: BLE001
                        already_ours = False
                if not already_ours:
                    _call_hook(hook, name, handler, custom_mode)
                registered.append(name)
            except Exception as exc:  # noqa: BLE001 - one dtype must not kill the rest
                hook_errors.append("%s: %s" % (name, exc))

        if registered:
            # Always also populate STR_DTYPE_TO_TORCH_DTYPE for KVConnectors (#210 P0-4)
            _fallback_str_dtype_map(registered)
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
    "manifold_5b5b": (
        "MANIFOLD_5B5B_FP16",
        "gigakv.vllm_attn_backend.Manifold5B5BFP16Backend",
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
    "_mkv_qk_norm_rope_layout",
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


def _iter_child_attns(mod: Any) -> List[Any]:
    """Expand `mod.attn` into leaf attention modules (handling `nn.ModuleList` in looped
    transformers like `LoopCoderAttention` and `DoryAttention`, #284 P0-1).
    """
    attn = getattr(mod, "attn", None)
    if attn is None:
        return []
    if isinstance(attn, (torch.nn.ModuleList, list, tuple)):
        return [a for a in attn if a is not None]
    return [attn]


def _is_manifold_attn_module(attn: Any) -> bool:
    """True if `attn` is a GigaKV / ManifoldKV decoder attention layer (or a bare
    unit-test mock with no `kv_cache_dtype`/`impl` attributes). Rejects containers
    (`nn.ModuleList`), vision/audio encoders, cross-attention, MLA,
    `--kv-cache-dtype-skip-layers`, and non-GigaKV layers.
    """
    if isinstance(attn, (torch.nn.ModuleList, list, tuple)):
        return False
    cls_u = type(attn).__name__.upper()
    if (
        "ENCODER" in cls_u
        or "CROSS" in cls_u
        or "MLA" in cls_u
        or "RSWA" in cls_u
        or "STATICSINK" in cls_u
        or "SDSA" in cls_u
        or bool(getattr(attn, "use_mla", False))
    ):
        return False
    atype = getattr(attn, "attn_type", None)
    if atype is not None:
        atype_u = str(getattr(atype, "value", atype)).upper()
        if atype_u and atype_u != "DECODER" and not atype_u.endswith(".DECODER"):
            return False
    impl = getattr(attn, "impl", None)
    if impl is not None:
        impl_u = type(impl).__name__.upper()
        if "MLA" in impl_u or "SDSA" in impl_u:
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


def _is_non_causal_drafter(
    hf_config: Any, spec_cfg: Any = None, speculator_obj: Any = None
) -> bool:
    if _is_dflash_non_causal(hf_config):
        return True
    # Structural SpeculatorConfig / Speculator capability flags (#269 P0-1)
    for obj in (spec_cfg, speculator_obj):
        if obj is None:
            continue
        for flag in (
            "parallel_drafting",
            "projects_context_kv",
            "draft_kv_depends_on_lookahead",
            "requires_non_causal",
        ):
            if bool(getattr(obj, flag, False)):
                return True
        sub_cfg = getattr(obj, "speculator_config", None)
        if sub_cfg is not None:
            for flag in (
                "parallel_drafting",
                "projects_context_kv",
                "draft_kv_depends_on_lookahead",
                "requires_non_causal",
            ):
                if bool(getattr(sub_cfg, flag, False)):
                    return True
    method = str(getattr(spec_cfg, "method", "") or "").lower()
    if any(tok in method for tok in ("dspark", "dflash", "dspine", "xpress", "lilicorr", "dfly")):
        return True
    if hf_config is not None:
        if getattr(hf_config, "is_causal", True) is False:
            return True
        mtype = str(getattr(hf_config, "model_type", "") or "").lower()
        archs = [str(a).lower() for a in (getattr(hf_config, "architectures", None) or ())]
        if any(tok in mtype for tok in ("dspark", "dflash", "dspine", "xpress", "lilicorr", "dfly")) or any(
            any(tok in a for tok in ("dspark", "dflash", "dspine", "xpress", "lilicorr", "dfly"))
            for a in archs
        ):
            return True
    return False


def _install_non_causal_drafter_hooks() -> None:
    """Hook DFlash / DSpark / base `DraftModelSpeculator` draft loading so when
    `GIGAKV_NON_CAUSAL_NATIVE=0`, non-causal drafters cleanly default to
    `cache_dtype="auto"` when the target uses `giga_*`/`manifold_*` and the user
    did not specify `speculative_config.kv_cache_dtype`. When
    `GIGAKV_NON_CAUSAL_NATIVE=1` (default), drafters natively use GigaKV's
    compressed non-causal backend so target & draft pages share exact `slot_size`
    with zero unified-page padding waste.
    """
    def _maybe_auto_draft_vllm_config(
        vllm_config: Any, speculator_obj: Any = None
    ) -> Any:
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
        if not _is_non_causal_drafter(draft_hf_cfg, spec_cfg, speculator_obj):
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

    # Single structural base hook: DraftModelSpeculator.load_model covers ALL
    # built-in (LiLiCorr, DFly, DFlash, DSpark) and custom @register_speculative_method
    # drafters (#269 P0-1).
    try:
        base_spec_mod = importlib.import_module(
            "vllm.v1.worker.gpu.spec_decode.speculator"
        )
        base_spec_cls = getattr(base_spec_mod, "DraftModelSpeculator", None)
        if (
            base_spec_cls is not None
            and "load_model" in base_spec_cls.__dict__
            and not getattr(base_spec_cls.__dict__["load_model"], "_mkv_plugin_patched", False)
        ):
            orig_base_load = base_spec_cls.__dict__["load_model"]

            def _mkv_base_spec_load_model(self, *args, **kwargs):
                orig_vc = getattr(self, "vllm_config", None)
                new_vc = (
                    _maybe_auto_draft_vllm_config(orig_vc, speculator_obj=self)
                    if orig_vc is not None
                    else orig_vc
                )
                if new_vc is orig_vc:
                    return orig_base_load(self, *args, **kwargs)
                self.vllm_config = new_vc
                try:
                    return orig_base_load(self, *args, **kwargs)
                finally:
                    self.vllm_config = orig_vc

            _mkv_base_spec_load_model._mkv_plugin_patched = True  # type: ignore[attr-defined]
            base_spec_cls.load_model = _mkv_base_spec_load_model
            base_spec_cls._mkv_dflash_patched = True
    except Exception:  # noqa: BLE001
        pass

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
                for _rebind_mod_path in (
                    spec_path,
                    "vllm.v1.worker.gpu.spec_decode.xpress.speculator",
                ):
                    spec_mod = sys.modules.get(_rebind_mod_path)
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
                and "load_draft_model" in spec_cls.__dict__
                and not getattr(spec_cls.__dict__["load_draft_model"], "_mkv_plugin_patched", False)
            ):
                orig_load_draft = spec_cls.__dict__["load_draft_model"]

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
                    _mkv_load_draft_model._mkv_plugin_patched = True  # type: ignore[attr-defined]
                    return _mkv_load_draft_model

                spec_cls.load_draft_model = _make_spec_wrapper(orig_load_draft)
                spec_cls._mkv_dflash_patched = True
        except Exception:  # noqa: BLE001
            pass


_install_dflash_non_causal_hook = _install_non_causal_drafter_hooks


def _install_attention_layer_fallback_hook() -> None:
    """Universal safety net on vLLM attention classes (`Attention`, `MLAAttention`,
    `ChunkedLocalAttention`, `EncoderOnlyAttention`, `CrossAttention`,
    `MMEncoderAttention` across both `vllm.attention.layer` and
    `vllm.model_executor.layers.attention.*`): if a layer inherits a GigaKV/ManifoldKV
    `cache_dtype` (explicitly or via `get_current_vllm_config()` when
    `cache_config=None`) and uses a feature GigaKV declines, cleanly downgrade that
    layer's `cache_dtype` to `"auto"` before `get_attn_backend()` runs.
    """

    def _current_vllm_cfg() -> Any:
        try:
            cfg_mod = importlib.import_module("vllm.config")
            getter = getattr(cfg_mod, "get_current_vllm_config", None)
            if callable(getter):
                return getter()
        except Exception:  # noqa: BLE001
            pass
        return None

    def _extract_args(sig: Optional[inspect.Signature], self_obj: Any, args: Any, kwargs: Any):
        bound = None
        var_kw_name: Optional[str] = None
        if sig is not None:
            for p_name, param in sig.parameters.items():
                if param.kind == inspect.Parameter.VAR_KEYWORD:
                    var_kw_name = p_name
                    break
            try:
                bound = sig.bind_partial(self_obj, *args, **kwargs)
            except TypeError:
                bound = None
        arg_map: Dict[str, Any] = dict(kwargs)
        if bound is not None:
            for k_b, v_b in bound.arguments.items():
                if k_b == "self":
                    continue
                if k_b == var_kw_name and isinstance(v_b, dict):
                    arg_map.update(v_b)
                else:
                    arg_map[k_b] = v_b
        return bound, var_kw_name, arg_map

    def _inject_arg(
        sig: Optional[inspect.Signature],
        bound: Any,
        var_kw_name: Optional[str],
        kwargs: Dict[str, Any],
        key: str,
        value: Any,
    ) -> bool:
        """Mutate `bound` (or `kwargs`) cleanly, including `VAR_KEYWORD` dicts.
        Never injects an unknown kwarg when `sig` rejects `key` and has no `**kwargs` (#274 P0-1).
        """
        if bound is not None and sig is not None:
            if key in sig.parameters and sig.parameters[key].kind != inspect.Parameter.VAR_KEYWORD:
                bound.arguments[key] = value
                return True
            if var_kw_name is not None:
                kw_dict = dict(bound.arguments.get(var_kw_name) or {})
                kw_dict[key] = value
                bound.arguments[var_kw_name] = kw_dict
                return True
            return False
        if sig is not None and key not in sig.parameters and var_kw_name is None:
            return False
        kwargs[key] = value
        return False

    def _patch_always_fallback_cls(cls_obj: Any, label: str) -> None:
        if cls_obj is None or cls_obj.__dict__.get("_mkv_layer_fallback_patched", False):
            return
        orig_cls_init = cls_obj.__init__
        try:
            cls_sig: Optional[inspect.Signature] = inspect.signature(orig_cls_init)
        except (ValueError, TypeError):
            cls_sig = None

        def _mkv_always_fallback_init(self, *args, **kwargs):
            bound, var_kw_name, arg_map = _extract_args(cls_sig, self, args, kwargs)
            cache_cfg = arg_map.get("cache_config", None)
            if cache_cfg is None:
                cur_vc = _current_vllm_cfg()
                cache_cfg = getattr(cur_vc, "cache_config", None) if cur_vc is not None else None
            kv_dtype = (
                getattr(cache_cfg, "cache_dtype", None) if cache_cfg is not None else None
            )
            direct_kv_dtype = arg_map.get("kv_cache_dtype", None)
            use_bound = False
            if isinstance(kv_dtype, str) and kv_dtype in _ALL_BACKEND_ENUM_MAP:
                cache_copy = copy.copy(cache_cfg)
                cache_copy.cache_dtype = "auto"
                _LOG.warning(
                    "GigaKV: %s does not support compressed kv_cache_dtype=%r; "
                    "falling back to kv_cache_dtype='auto'.",
                    label,
                    kv_dtype,
                )
                if _inject_arg(cls_sig, bound, var_kw_name, kwargs, "cache_config", cache_copy):
                    use_bound = True
            if isinstance(direct_kv_dtype, str) and direct_kv_dtype in _ALL_BACKEND_ENUM_MAP:
                if _inject_arg(cls_sig, bound, var_kw_name, kwargs, "kv_cache_dtype", "auto"):
                    use_bound = True
            if use_bound and bound is not None:
                return orig_cls_init(*bound.args, **bound.kwargs)
            return orig_cls_init(self, *args, **kwargs)

        cls_obj.__init__ = _mkv_always_fallback_init
        cls_obj._mkv_layer_fallback_patched = True

    def _is_manifold_backend_obj(be: Any) -> bool:
        if be is None:
            return False
        eb_name = str(
            getattr(be, "name", None)
            or getattr(be, "__name__", None)
            or be
        ).upper()
        if "MANIFOLD" in eb_name or "GIGA" in eb_name:
            return True
        if isinstance(be, type) and any(
            c.__name__ == "ManifoldAttentionBackend" for c in be.__mro__
        ):
            return True
        return False

    def _eval_layer_downgrade(
        arg_map: Mapping[str, Any],
        args: Tuple[Any, ...],
        cur_vc: Any,
        *,
        is_non_causal: bool,
    ) -> Tuple[bool, Dict[str, Any]]:
        head_size = arg_map.get("head_size", args[1] if len(args) > 1 else None)
        head_size_v = arg_map.get("head_size_v", arg_map.get("v_head_dim", None))
        attn_type = arg_map.get("attn_type", None)
        atype_u = (
            str(getattr(attn_type, "value", attn_type)).upper()
            if attn_type is not None
            else ""
        )
        logits_soft_cap = arg_map.get("logits_soft_cap", None)
        has_soft_cap = logits_soft_cap is not None and float(logits_soft_cap) > 0.0
        alibi_slopes = arg_map.get("alibi_slopes", None)
        use_mla = bool(arg_map.get("use_mla", False))
        raw_use_mm_prefix = arg_map.get("use_mm_prefix", None)
        if cur_vc is None:
            cur_vc = _current_vllm_cfg()
        cur_mc = getattr(cur_vc, "model_config", None) if cur_vc is not None else None
        cur_pc = getattr(cur_vc, "parallel_config", None) if cur_vc is not None else None
        cur_sc = getattr(cur_vc, "speculative_config", None) if cur_vc is not None else None
        cur_ac = getattr(cur_vc, "attention_config", None) if cur_vc is not None else None
        mc_mm_prefix = (
            getattr(cur_mc, "is_mm_prefix_lm", None) if cur_mc is not None else None
        )
        # In vLLM v0.36+, Gemma4Attention passes `use_mm_prefix=self.is_sliding or
        # full_attention_mm_prefix` unconditionally even when multimodal inputs are
        # disabled (`model_config.is_mm_prefix_lm is False`, e.g. `--language-model-only`
        # or `--limit-mm-per-prompt '{"image":0,"audio":0,"video":0}'`). Inside vLLM's
        # Attention.__init__, `is_mm_prefix_lm=False` disables mm_prefix for all layers;
        # when `is_mm_prefix_lm=True`, layers with explicit `use_mm_prefix=False`
        # (Gemma-4 full-attention layers) still opt out cleanly.
        if mc_mm_prefix is False:
            use_mm_prefix = False
        elif raw_use_mm_prefix is not None:
            use_mm_prefix = bool(raw_use_mm_prefix)
        else:
            use_mm_prefix = bool(mc_mm_prefix)
        use_diffusion = (
            bool(arg_map.get("is_diffusion", False))
            or bool(arg_map.get("use_diffusion", False))
            or (cur_mc is not None and bool(getattr(cur_mc, "is_diffusion", False)))
            or (cur_vc is not None and getattr(cur_vc, "diffusion_config", None) is not None)
        )
        use_dcp = bool(arg_map.get("use_dcp", False)) or (
            cur_pc is not None and int(getattr(cur_pc, "decode_context_parallel_size", 1) or 1) > 1
        )
        use_pcp = bool(arg_map.get("use_pcp", False)) or (
            cur_pc is not None and int(getattr(cur_pc, "prefill_context_parallel_size", 1) or 1) > 1
        )
        use_adaptive = bool(arg_map.get("use_adaptive_verification", False)) or (
            cur_sc is not None and bool(getattr(cur_sc, "enable_adaptive_verification", False))
        )
        use_sparse = (
            bool(arg_map.get("use_sparse", False))
            or bool(arg_map.get("use_hisparse", False))
            or (cur_ac is not None and getattr(cur_ac, "hisparse_config", None) is not None)
        )
        use_rswa = (
            bool(arg_map.get("use_rswa", False))
            or (arg_map.get("rswa_window", None) is not None)
            or (cur_mc is not None and getattr(cur_mc, "rswa_window", None) is not None)
        )
        use_batch_inv = bool(arg_map.get("use_batch_invariant", False))
        if not use_batch_inv:
            try:
                _envs_mod = sys.modules.get("vllm.envs") or importlib.import_module("vllm.envs")
                use_batch_inv = bool(getattr(_envs_mod, "VLLM_BATCH_INVARIANT", False))
            except Exception:  # noqa: BLE001
                use_batch_inv = _parse_bool_env("VLLM_BATCH_INVARIANT", default=False)
        _qc_obj = arg_map.get("quant_config", None)
        _qc_kv_scheme = (
            getattr(_qc_obj, "kv_cache_scheme", None)
            if _qc_obj is not None
            else None
        )
        use_per_head_qscales = bool(
            arg_map.get("use_per_head_quant_scales", False)
        ) or (
            isinstance(_qc_kv_scheme, Mapping)
            and str(_qc_kv_scheme.get("strategy", "") or "").strip().lower()
            == "attn_head"
        )
        use_extra_unsup = (
            bool(arg_map.get("use_alibi_sqrt", False))
            or (arg_map.get("chunk_lookback", None) is not None)
            or use_per_head_qscales
            or use_batch_inv
        )
        attn_chunk_sz = arg_map.get("attention_chunk_size", None)
        use_chunked_local = bool(arg_map.get("use_chunked_local_attention", False)) or (
            attn_chunk_sz is not None
        )
        explicit_backend = arg_map.get("attn_backend", None)
        has_explicit_non_mkv_backend = (
            explicit_backend is not None and not _is_manifold_backend_obj(explicit_backend)
        )
        bad_head = isinstance(head_size, int) and head_size not in (64, 128, 256, 512)
        asym_head_v = (
            isinstance(head_size_v, int)
            and isinstance(head_size, int)
            and head_size_v != head_size
        )
        should_downgrade = (
            use_mla
            or use_diffusion
            or "ENCODER" in atype_u
            or "CROSS" in atype_u
            or has_soft_cap
            or alibi_slopes is not None
            or bad_head
            or asym_head_v
            or use_mm_prefix
            or use_adaptive
            or use_sparse
            or use_rswa
            or use_dcp
            or use_pcp
            or use_extra_unsup
            or use_chunked_local
            or has_explicit_non_mkv_backend
            or (is_non_causal and not _is_non_causal_native_enabled())
        )
        info = {
            "cur_vc": cur_vc,
            "atype_u": atype_u,
            "head_size": head_size,
            "head_size_v": head_size_v,
            "use_mla": use_mla,
            "has_soft_cap": has_soft_cap,
            "alibi_slopes": alibi_slopes,
            "use_mm_prefix": use_mm_prefix,
            "use_chunked_local": use_chunked_local,
            "use_sparse": use_sparse,
            "use_rswa": use_rswa,
            "use_dcp": use_dcp,
            "use_pcp": use_pcp,
            "explicit_backend": explicit_backend,
        }
        return should_downgrade, info

    def _patch_decoder_attn_cls(attn_cls: Any) -> None:
        if attn_cls is None or attn_cls.__dict__.get("_mkv_layer_fallback_patched", False):
            return
        orig_init = attn_cls.__init__
        try:
            orig_sig: Optional[inspect.Signature] = inspect.signature(orig_init)
        except (ValueError, TypeError):
            orig_sig = None

        def _mkv_attention_init(self, *args, **kwargs):
            bound, var_kw_name, arg_map = _extract_args(orig_sig, self, args, kwargs)
            cur_vc = None
            cache_cfg = arg_map.get("cache_config", None)
            if cache_cfg is None:
                cur_vc = _current_vllm_cfg()
                cache_cfg = getattr(cur_vc, "cache_config", None) if cur_vc is not None else None
            kv_dtype = getattr(cache_cfg, "cache_dtype", None) if cache_cfg is not None else None
            use_nc_flag = bool(arg_map.get("use_non_causal", False))
            explicit_non_causal = (
                (arg_map.get("causal", True) is False)
                or (arg_map.get("is_causal", True) is False)
            )
            is_non_causal = use_nc_flag or explicit_non_causal
            if isinstance(kv_dtype, str) and kv_dtype in _ALL_BACKEND_ENUM_MAP:
                should_downgrade, info = _eval_layer_downgrade(
                    arg_map, args, cur_vc, is_non_causal=is_non_causal
                )
                cur_vc = info["cur_vc"]
                # KV-sharing producer/consumer layout parity check (#268 P0-3)
                kv_share_target_name = arg_map.get("kv_sharing_target_layer_name", None)
                if kv_share_target_name is not None and cur_vc is not None:
                    comp_cfg = getattr(cur_vc, "compilation_config", None)
                    sfc = getattr(comp_cfg, "static_forward_context", None) if comp_cfg is not None else None
                    if isinstance(sfc, Mapping) and kv_share_target_name in sfc:
                        target_layer = sfc[kv_share_target_name]
                        target_is_mkv = _is_manifold_attn_module(target_layer)
                        if not target_is_mkv:
                            should_downgrade = True
                        elif should_downgrade:
                            raise ValueError(
                                "GigaKV: KV-sharing consumer layer cannot downgrade to 'auto' "
                                "while its producer %r uses ManifoldKV compressed layout."
                                % (kv_share_target_name,)
                            )
                if should_downgrade:
                    cache_copy = copy.copy(cache_cfg)
                    cache_copy.cache_dtype = "auto"
                    _LOG.info(
                        "GigaKV: layer fallback to kv_cache_dtype='auto' (attn_type=%s, head_size=%s, "
                        "head_size_v=%s, use_mla=%s, soft_cap=%s, alibi=%s, mm_prefix=%s, "
                        "chunked_local=%s, sparse=%s, rswa=%s, dcp=%s, pcp=%s, non_causal=%s).",
                        info["atype_u"] or "DECODER",
                        info["head_size"],
                        info["head_size_v"],
                        info["use_mla"],
                        info["has_soft_cap"],
                        info["alibi_slopes"] is not None,
                        info["use_mm_prefix"],
                        info["use_chunked_local"],
                        info["use_sparse"],
                        info["use_rswa"],
                        info["use_dcp"],
                        info["use_pcp"],
                        is_non_causal,
                    )
                    injected = _inject_arg(
                        orig_sig, bound, var_kw_name, kwargs, "cache_config", cache_copy
                    )
                    # Clear explicit Manifold/Giga attn_backend wrapper (e.g. EncoderOnlyAttention_Giga*)
                    # on downgrade so Attention.__init__ never pairs 'auto' with ManifoldAttentionImpl (#466 P1-2).
                    exp_be = info["explicit_backend"]
                    if exp_be is not None and _is_manifold_backend_obj(exp_be):
                        if _inject_arg(orig_sig, bound, var_kw_name, kwargs, "attn_backend", None):
                            injected = True
                    if injected and bound is not None:
                        return orig_init(*bound.args, **bound.kwargs)
                    return orig_init(self, *args, **kwargs)
            res = orig_init(self, *args, **kwargs)
            if is_non_causal and _is_non_causal_native_enabled():
                if not hasattr(self, "use_non_causal"):
                    try:
                        self.use_non_causal = True
                    except Exception:  # noqa: BLE001
                        pass
                # Only force self.is_causal = False when explicitly non-causal per-layer;
                # do NOT clobber mixed causal/non-causal drafters that set use_non_causal=True
                # as a backend-capability flag (#284 P1-1).
                if explicit_non_causal and getattr(self, "is_causal", True) is not False:
                    try:
                        self.is_causal = False
                    except Exception:  # noqa: BLE001
                        pass
            return res

        attn_cls.__init__ = _mkv_attention_init
        attn_cls._mkv_layer_fallback_patched = True

    for mod_path, cls_name in (
        ("vllm.attention.layer", "Attention"),
        ("vllm.model_executor.layers.attention.attention", "Attention"),
    ):
        try:
            mod = importlib.import_module(mod_path)
            _patch_decoder_attn_cls(getattr(mod, cls_name, None))
        except Exception:  # noqa: BLE001
            pass

    for mod_path, cls_name in (
        ("vllm.attention.layer", "MLAAttention"),
        ("vllm.model_executor.layers.attention.mla_attention", "MLAAttention"),
        ("vllm.model_executor.layers.attention.chunked_local_attention", "ChunkedLocalAttention"),
        ("vllm.model_executor.layers.attention.encoder_only_attention", "EncoderOnlyAttention"),
        ("vllm.model_executor.layers.attention.cross_attention", "CrossAttention"),
        ("vllm.model_executor.layers.attention.rswa_attention", "RSWAAttention"),
        ("vllm.model_executor.layers.attention.static_sink_attention", "StaticSinkAttention"),
        ("vllm.model_executor.models.whisper_causal", "WhisperCausalAttentionWithBlockPooling"),
    ):
        try:
            mod = importlib.import_module(mod_path)
            _patch_always_fallback_cls(getattr(mod, cls_name, None), cls_name)
        except Exception:  # noqa: BLE001
            pass

    # PrefillPrefixLMAttention: downgrade before get_attn_backend when GIGAKV_NON_CAUSAL_NATIVE=0
    # OR when any layer-level unsupported feature holds (#211 P1-1, #466 P1-2), else mark is_causal=False.
    try:
        pplm_mod = importlib.import_module("vllm.model_executor.layers.attention.prefill_prefix_lm_attention")
        pplm_cls = getattr(pplm_mod, "PrefillPrefixLMAttention", None)
        if pplm_cls is not None and not pplm_cls.__dict__.get("_mkv_layer_fallback_patched", False):
            orig_pplm_init = pplm_cls.__init__
            try:
                pplm_sig: Optional[inspect.Signature] = inspect.signature(orig_pplm_init)
            except (ValueError, TypeError):
                pplm_sig = None

            def _mkv_pplm_init(self, *args, **kwargs):
                bound, var_kw_name, arg_map = _extract_args(pplm_sig, self, args, kwargs)
                cur_vc = None
                cache_cfg = arg_map.get("cache_config", None)
                if cache_cfg is None:
                    cur_vc = _current_vllm_cfg()
                    cache_cfg = getattr(cur_vc, "cache_config", None) if cur_vc is not None else None
                kv_dtype = getattr(cache_cfg, "cache_dtype", None) if cache_cfg is not None else None
                if isinstance(kv_dtype, str) and kv_dtype in _ALL_BACKEND_ENUM_MAP:
                    should_dg, _ = _eval_layer_downgrade(
                        arg_map, args, cur_vc, is_non_causal=True
                    )
                    if should_dg or not _is_non_causal_native_enabled():
                        cache_copy = copy.copy(cache_cfg)
                        cache_copy.cache_dtype = "auto"
                        if _inject_arg(pplm_sig, bound, var_kw_name, kwargs, "cache_config", cache_copy):
                            return orig_pplm_init(*bound.args, **bound.kwargs)
                        return orig_pplm_init(self, *args, **kwargs)
                res = orig_pplm_init(self, *args, **kwargs)
                if _is_non_causal_native_enabled():
                    try:
                        self.is_causal = False
                        self.use_non_causal = True
                    except Exception:  # noqa: BLE001
                        pass
                return res

            pplm_cls.__init__ = _mkv_pplm_init
            pplm_cls._mkv_layer_fallback_patched = True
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
        res = orig_create(self, vllm_config, device, *args, **kwargs)
        # When upstream copy_with_new_block_size(kernel_bs) narrows block_size (e.g. 64->16)
        # without scaling page_size_padded, record ratio and normalize builder/layer spec_pad (#465 P1-2).
        try:
            mgr_spec = getattr(self, "kv_cache_spec", None)
            mgr_bs = getattr(mgr_spec, "block_size", None)
            mgr_pad = getattr(mgr_spec, "page_size_padded", None)
            builders = getattr(self, "metadata_builders", None) or ()
            if isinstance(mgr_bs, int) and mgr_bs > 0 and builders:
                for bld in builders:
                    bld_spec = getattr(bld, "kv_cache_spec", None)
                    bld_bs = getattr(bld_spec, "block_size", None)
                    if (
                        isinstance(bld_bs, int)
                        and mgr_bs > bld_bs > 0
                        and (mgr_bs % bld_bs) == 0
                    ):
                        ratio = mgr_bs // bld_bs
                        bld._mkv_mgr_block_size = mgr_bs
                        bld._mkv_block_ratio = ratio
                        if (
                            isinstance(mgr_pad, int)
                            and mgr_pad > 0
                            and getattr(bld_spec, "page_size_padded", None) == mgr_pad
                            and (mgr_pad % ratio) == 0
                        ):
                            scaled_pad = mgr_pad // ratio
                            if dataclasses.is_dataclass(bld_spec):
                                bld.kv_cache_spec = dataclasses.replace(
                                    bld_spec, page_size_padded=scaled_pad
                                )
                            else:
                                bld_spec.page_size_padded = scaled_pad
                            comp_cfg = getattr(vllm_config, "compilation_config", None)
                            sfc = getattr(comp_cfg, "static_forward_context", None) if comp_cfg is not None else None
                            if isinstance(sfc, Mapping):
                                for ln in getattr(self, "layer_names", None) or ():
                                    lyr = sfc.get(ln)
                                    if lyr is not None:
                                        lyr._mkv_p16_spec_pad = scaled_pad
                                        lyr._mkv_p16_block_ratio = ratio
                                        lyr._mkv_p16_kernel_ratio = ratio
        except Exception:  # noqa: BLE001
            pass
        return res

    attn_group_cls.create_metadata_builders = _mkv_create_metadata_builders
    attn_group_cls._mkv_dtype_iso_patched = True


def _enumerate_model_kv_geometries(
    model_config: Any, parallel_config: Any
) -> List[Tuple[int, int]]:
    """Enumerate distinct `(num_kv_heads, head_size)` pairs for a model config,
    capturing Gemma-4 `global_head_dim`, sliding/full head-dim splits, DP-Attention
    (`enable_dp_attention=True` -> `attn_tp=1`), and per-layer lists / `block_configs`
    (DeciLM, OpenELM, Nemotron-3, Gemma-3n).
    """
    tp_size = max(1, int(getattr(parallel_config, "tensor_parallel_size", 1) or 1))
    attn_tp = 1 if bool(getattr(parallel_config, "enable_dp_attention", False)) else tp_size
    base_nkv = int(model_config.get_num_kv_heads(parallel_config))
    base_hs = int(model_config.get_head_size())
    geoms: List[Tuple[int, int]] = [(base_nkv, base_hs)]
    hf_cfg = getattr(model_config, "hf_text_config", None) or getattr(
        model_config, "hf_config", None
    )
    if hf_cfg is None:
        return geoms
    text_cfg = getattr(hf_cfg, "text_config", None) or hf_cfg

    def _add(raw_nkv: Any, raw_hs: Any) -> None:
        if not (isinstance(raw_hs, int) and raw_hs > 0):
            return
        if isinstance(raw_nkv, int) and raw_nkv > 0:
            nkv_i = max(1, raw_nkv // attn_tp)
        else:
            nkv_i = base_nkv
        pair = (nkv_i, int(raw_hs))
        if pair not in geoms:
            geoms.append(pair)

    _add(
        getattr(text_cfg, "num_global_key_value_heads", None),
        getattr(text_cfg, "global_head_dim", None),
    )
    _add(None, getattr(text_cfg, "sliding_window_head_dim", None))
    _add(None, getattr(text_cfg, "full_attention_head_dim", None))

    hs_list = getattr(text_cfg, "head_dim_per_layer", None)
    if not isinstance(hs_list, (list, tuple)):
        raw_hd = getattr(text_cfg, "head_dim", None)
        if isinstance(raw_hd, (list, tuple)):
            hs_list = raw_hd
    nkv_list = getattr(text_cfg, "num_key_value_heads_per_layer", None)
    if not isinstance(nkv_list, (list, tuple)):
        raw_nkv_attr = getattr(text_cfg, "num_key_value_heads", None)
        if isinstance(raw_nkv_attr, (list, tuple)):
            nkv_list = raw_nkv_attr
    if isinstance(hs_list, (list, tuple)) and hs_list:
        for idx, hs_val in enumerate(hs_list):
            nkv_val = (
                nkv_list[idx]
                if isinstance(nkv_list, (list, tuple)) and idx < len(nkv_list)
                else None
            )
            _add(nkv_val, hs_val)
    elif isinstance(nkv_list, (list, tuple)) and nkv_list:
        for nkv_val in nkv_list:
            _add(nkv_val, base_hs)

    # DeciLM / Nemotron-3 block_configs per-layer attention overrides (#217 P1-1)
    blk_cfgs = getattr(text_cfg, "block_configs", None)
    if isinstance(blk_cfgs, (list, tuple)):
        n_q_heads = int(getattr(text_cfg, "num_attention_heads", 0) or 0)
        for bcfg in blk_cfgs:
            attn_cfg = getattr(bcfg, "attention", bcfg) if not isinstance(bcfg, dict) else bcfg.get("attention", bcfg)
            if attn_cfg is None:
                continue
            no_op = attn_cfg.get("no_op", False) if isinstance(attn_cfg, dict) else getattr(attn_cfg, "no_op", False)
            if no_op:
                continue
            n_in_g = (
                attn_cfg.get("n_heads_in_group", None)
                if isinstance(attn_cfg, dict)
                else getattr(attn_cfg, "n_heads_in_group", None)
            )
            b_nkv = (
                attn_cfg.get("num_key_value_heads", None)
                if isinstance(attn_cfg, dict)
                else getattr(attn_cfg, "num_key_value_heads", None)
            )
            if b_nkv is None and isinstance(n_in_g, int) and n_in_g > 0 and n_q_heads > 0:
                b_nkv = max(1, n_q_heads // n_in_g)
            b_hs = (
                attn_cfg.get("head_dim", None)
                if isinstance(attn_cfg, dict)
                else getattr(attn_cfg, "head_dim", None)
            )
            _add(b_nkv, b_hs if isinstance(b_hs, int) and b_hs > 0 else base_hs)

    # Gemma-4 per_layer_config (#270 P1-1)
    plc = getattr(text_cfg, "per_layer_config", None)
    if isinstance(plc, Mapping):
        plc_iter = plc.values()
    elif isinstance(plc, (list, tuple)):
        plc_iter = plc
    else:
        plc_iter = ()
    for lcfg in plc_iter:
        if lcfg is None:
            continue
        p_nkv = lcfg.get("num_key_value_heads", None) if isinstance(lcfg, dict) else getattr(lcfg, "num_key_value_heads", None)
        p_hs = lcfg.get("head_dim", None) if isinstance(lcfg, dict) else getattr(lcfg, "head_dim", None)
        if p_nkv is not None or p_hs is not None:
            _add(p_nkv, p_hs if isinstance(p_hs, int) and p_hs > 0 else base_hs)

    # Nemotron-H Puzzle get_nemotron_h_config_for_layer(i) (#270 P1-1)
    get_nh = getattr(text_cfg, "get_nemotron_h_config_for_layer", None)
    if callable(get_nh):
        n_layers = int(getattr(text_cfg, "num_hidden_layers", 0) or 0)
        for li in range(n_layers):
            try:
                nh_cfg = get_nh(li)
            except Exception:  # noqa: BLE001
                continue
            if nh_cfg is None:
                continue
            nh_nkv = nh_cfg.get("num_key_value_heads", None) if isinstance(nh_cfg, dict) else getattr(nh_cfg, "num_key_value_heads", None)
            nh_hs = nh_cfg.get("head_dim", None) if isinstance(nh_cfg, dict) else getattr(nh_cfg, "head_dim", None)
            if nh_nkv is not None or nh_hs is not None:
                _add(nh_nkv, nh_hs if isinstance(nh_hs, int) and nh_hs > 0 else base_hs)
    return geoms


def _compute_hybrid_effective_page_size(
    vllm_config: Any,
    cache_dtype: str,
    mkv_cls: Any,
    *,
    is_mamba_hybrid: bool = False,
) -> Optional[int]:
    """Compute the 1-token page size for hybrid attention/Mamba AND heterogeneous
    head-dim (e.g. Gemma-4 `D=256` SWA + `D=512` Global) + skipped BF16 layers +
    external drafter alignment.

    Avoids vLLM's coprime `lcm(...)` blowup by enumerating every distinct target
    `(num_kv_heads, head_size)` group, any skipped BF16 layers, and any external
    drafter's real KV dtype, folding pairwise via the bounded-LCM `B_max` policy
    (`lcm` if `lcm <= 4 * max` else `max`). When `is_mamba_hybrid=True` and P=16
    anchor-page is enabled, probes `block_size=64` inline-DC (`page_size_bytes // 64`)
    because hybrid Mamba/GDN/ShortConv alignment forces `block_size > 16`.
    """
    model_config = getattr(vllm_config, "model_config", None)
    parallel_config = getattr(vllm_config, "parallel_config", None)
    cache_config = getattr(vllm_config, "cache_config", None)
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

    target_geoms = _enumerate_model_kv_geometries(model_config, parallel_config)
    skip_layers = getattr(cache_config, "kv_cache_dtype_skip_layers", None) if cache_config is not None else None
    hf_cfg = getattr(model_config, "hf_text_config", None) or getattr(
        model_config, "hf_config", None
    )
    text_cfg = getattr(hf_cfg, "text_config", None) or hf_cfg if hf_cfg is not None else None
    has_chunked_local = bool(
        text_cfg is not None and getattr(text_cfg, "attention_chunk_size", None) is not None
    )
    has_asym_v_dim = bool(
        text_cfg is not None
        and isinstance(getattr(text_cfg, "v_head_dim", None), int)
        and int(getattr(text_cfg, "v_head_dim")) != int(model_config.get_head_size())
    )
    if has_chunked_local:
        _LOG.info(
            "GigaKV: model defines attention_chunk_size (ChunkedLocalAttention layers fall back "
            "to BF16 'auto'); accounting for mixed BF16/GigaKV page-size alignment."
        )
    has_bf16_skip = bool(skip_layers) or has_chunked_local or has_asym_v_dim
    try:
        from gigakv.vllm_ops import is_anchor_page_16_enabled
        p16_active = bool(is_anchor_page_16_enabled())
    except Exception:  # noqa: BLE001
        p16_active = False

    if (
        draft_config is None
        and len(target_geoms) <= 1
        and not has_bf16_skip
        and not (is_mamba_hybrid and p16_active)
    ):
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
    probe_bs = 64 if (is_mamba_hybrid and p16_active) else 1
    with set_current_vllm_config(vllm_config):
        t_qmode = get_kv_quant_mode(cache_dtype)
        for nkv_i, hs_i in target_geoms:
            t_spec = AttentionSpec(
                block_size=probe_bs,
                num_kv_heads=nkv_i,
                head_size=hs_i,
                dtype=torch.uint8,
                kv_quant_mode=t_qmode,
            )
            p_i = int(mkv_cls.customize_spec(t_spec).page_size_bytes) // probe_bs
            if p_i > 0:
                page_sizes.append(p_i)

        if has_bf16_skip:
            model_dt = getattr(model_config, "dtype", torch.bfloat16)
            elem_sz = int(getattr(model_dt, "itemsize", 2) or 2)
            for nkv_i, hs_i in target_geoms:
                bf16_1tok = 2 * nkv_i * hs_i * elem_sz
                if bf16_1tok > 0:
                    page_sizes.append(bf16_1tok)

        if draft_config is not None:
            spec_draft_dtype = getattr(spec_config, "kv_cache_dtype", None)
            if spec_draft_dtype is not None:
                raw_dd = str(spec_draft_dtype)
                eff_draft_dtype = (
                    normalize_dtype(raw_dd) if is_manifold_dtype(raw_dd) else raw_dd
                )
            elif (
                _is_non_causal_drafter(getattr(draft_config, "hf_config", None), spec_config)
                and not _is_non_causal_native_enabled()
            ):
                eff_draft_dtype = "auto"
            else:
                eff_draft_dtype = cache_dtype

            draft_geoms = _enumerate_model_kv_geometries(draft_config, draft_parallel_config)
            d_qmode = get_kv_quant_mode(eff_draft_dtype)
            for d_nkv, d_hs in draft_geoms:
                if eff_draft_dtype in _ALL_BACKEND_ENUM_MAP:
                    d_mkv_cls = MANIFOLD_BACKEND_CLASSES.get(eff_draft_dtype, mkv_cls)
                    d_spec = AttentionSpec(
                        block_size=probe_bs,
                        num_kv_heads=d_nkv,
                        head_size=d_hs,
                        dtype=torch.uint8,
                        kv_quant_mode=d_qmode,
                    )
                    d_1_real = int(d_mkv_cls.customize_spec(d_spec).page_size_bytes) // probe_bs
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

    if not page_sizes:
        return None
    if len(page_sizes) == 1:
        return page_sizes[0] if (is_mamba_hybrid and p16_active) else None
    eff = page_sizes[0]
    for p_i in page_sizes[1:]:
        pair_max = max(eff, p_i)
        pair_lcm = math.lcm(eff, p_i)
        eff = pair_lcm if pair_lcm <= 4 * pair_max else pair_max
    return eff


def _make_fixed_page_backend_proxy(
    mkv_cls: Any,
    fixed_1tok_bytes: Optional[int] = None,
    *,
    kernel_block_multiple: Optional[int] = None,
) -> Any:
    """Thin subclass of `mkv_cls` whose `customize_spec` reports `fixed_1tok_bytes`
    (scaled by `spec.block_size`) for quantized `uint8` specs (when provided), while
    returning unquantized `"auto"` skip-layer specs unchanged (#213 P0-3). When
    `kernel_block_multiple` is set (e.g. `64` for hybrid Mamba/GDN alignment,
    #338 P1-3), also overrides `get_supported_kernel_block_sizes` to return
    `[MultipleOf(kernel_block_multiple)]`.
    """
    class _HybridAlignBackendProxy(mkv_cls):  # type: ignore[misc, valid-type]
        @classmethod
        def get_supported_kernel_block_sizes(cls, kv_cache_spec: Any = None) -> List[Any]:
            if kernel_block_multiple is not None and int(kernel_block_multiple) > 0:
                base = int(kernel_block_multiple)
                try:
                    from vllm.v1.attention.backend import MultipleOf

                    return [MultipleOf(base)]
                except Exception:  # noqa: BLE001
                    return [types.SimpleNamespace(base=base)]
            parent_fn = getattr(mkv_cls, "get_supported_kernel_block_sizes", None)
            if not callable(parent_fn):
                return []
            try:
                return parent_fn(kv_cache_spec)
            except TypeError:
                return parent_fn()

        @classmethod
        def customize_spec(cls, spec: Any) -> Any:
            if fixed_1tok_bytes is None:
                return mkv_cls.customize_spec(spec)
            # Never overwrite unquantized skip-layer ("auto") specs (#213 P0-3)
            spec_dt = getattr(spec, "dtype", None)
            if spec_dt is not None and spec_dt != torch.uint8:
                return spec
            qmode = getattr(spec, "kv_quant_mode", None)
            if qmode is not None and str(getattr(qmode, "name", qmode)).upper() == "NONE":
                return spec
            bs = max(1, int(getattr(spec, "block_size", 1) or 1))
            if dataclasses.is_dataclass(spec):
                fnames = {f.name for f in dataclasses.fields(spec)}
                upd: Dict[str, Any] = {}
                if "num_head_slots" in fnames and "state_content_bytes" in fnames:
                    upd["num_head_slots"] = 1
                    upd["state_content_bytes"] = int(fixed_1tok_bytes)
                    if "page_size_padded" in fnames:
                        upd["page_size_padded"] = None
                    return dataclasses.replace(spec, **upd)
                if "num_kv_heads" in fnames and "state_content_bytes" in fnames:
                    upd["num_kv_heads"] = 1
                    upd["state_content_bytes"] = int(fixed_1tok_bytes)
                    if "page_size_padded" in fnames:
                        upd["page_size_padded"] = None
                    return dataclasses.replace(spec, **upd)
            return types.SimpleNamespace(
                block_size=bs,
                state_content_bytes=int(fixed_1tok_bytes),
                page_size_bytes=int(fixed_1tok_bytes) * bs,
            )

    return _HybridAlignBackendProxy


def _reconcile_xpu_gdn_block_size(vllm_config: Any) -> bool:
    """Reconcile XPU hybrid GDN block-size rounding (`16 -> 64`) after
    `XPUPlatform.update_block_size_for_backend` runs.

    When `VLLM_MANIFOLD_ANCHOR_PAGE_16=1` is set on XPU with a GDN hybrid model,
    XPU rounds `cache_config.block_size` from `16` to `64` while scaling
    `mamba_page_size_padded` from the smaller `P=16` `anchor_page_slot_size`.
    At `block_size >= 64`, `customize_spec` switches to B=64 inline-DC (which is
    larger by 4 B/h/t), so `mamba_page_size_padded` must be lifted to match the
    real `block_size=64` inline-DC page size.
    """
    cache_cfg = getattr(vllm_config, "cache_config", None)
    model_cfg = getattr(vllm_config, "model_config", None)
    parallel_cfg = getattr(vllm_config, "parallel_config", None)
    if cache_cfg is None or model_cfg is None or parallel_cfg is None:
        return False
    cache_dtype = getattr(cache_cfg, "cache_dtype", "")
    if not (isinstance(cache_dtype, str) and cache_dtype in _ALL_BACKEND_ENUM_MAP):
        return False
    bs = int(getattr(cache_cfg, "block_size", 0) or 0)
    if bs < 64:
        return False
    mamba_pad = getattr(cache_cfg, "mamba_page_size_padded", None)
    if mamba_pad is None:
        return False
    try:
        from gigakv.vllm_ops import get_manifold_preset, slot_size as _vllm_slot_size
    except Exception:  # noqa: BLE001
        return False
    preset = get_manifold_preset(cache_dtype)
    geoms = _enumerate_model_kv_geometries(model_cfg, parallel_cfg)
    max_b64_page = 0
    for nkv_i, hs_i in geoms:
        ss = int(_vllm_slot_size(hs_i, preset, block_size=bs))
        max_b64_page = max(max_b64_page, bs * nkv_i * ss)
    if max_b64_page > int(mamba_pad):
        cache_cfg.mamba_page_size_padded = int(max_b64_page)
        _LOG.info(
            "GigaKV: reconciled XPU GDN mamba_page_size_padded %d -> %d for block_size=%d (%s).",
            int(mamba_pad),
            int(max_b64_page),
            bs,
            cache_dtype,
        )
        return True
    return False


def _get_vllm_attn_backend() -> Any:
    """Resolve `gigakv.vllm_attn_backend` via `sys.modules` first so test stubs and
    module replacement work even after an earlier test imported the real backend (#312).
    """
    if "gigakv.vllm_attn_backend" in sys.modules:
        mod = sys.modules["gigakv.vllm_attn_backend"]
        if mod is None:
            raise ImportError("gigakv.vllm_attn_backend disabled in sys.modules")
        return mod
    return importlib.import_module("gigakv.vllm_attn_backend")


def cleanup_gigakv_runtime_state(
    model: Any = None,
    *,
    clear_scratch: bool = True,
    clear_sidecars: bool = True,
    clear_demote: bool = True,
    zero_gpu_tensors: bool = True,
    drop_p16_alias: bool = False,
    clear_device_caches_flag: bool = False,
    preserve_cg_ptrs: bool = False,
) -> int:
    """Release GigaKV scratch buffers and clear stale sidecar/demotion/builder state on
    vLLM `sleep()`, `wake_up()`, or `reset_prefix_cache()`.

    Delegates directly to `vllm_attn_backend.reset_sidecars_for_cache_reset(...)` so
    real `_ACTIVE_LAYERS`, `_ACTIVE_BUILDERS`, `_mkv_nested_controller`,
    `_mkv_dual_band_source == "block0"`, `_mkv_ready_sig`, `_mkv_prefill_rot`, and
    fixed-length `_mkv_sink_owner` lists are always reset consistently without
    touching unmapped VMM pages during `sleep()` (#209 P0-2, #257 P0-1, #262 P0-4).

    Returns the number of attention layers cleaned.
    """
    if clear_scratch:
        try:
            _vab_sc = _get_vllm_attn_backend()
            clear_scratch_kv = getattr(_vab_sc, "clear_scratch_kv", None)
            if callable(clear_scratch_kv):
                clear_scratch_kv()
        except ImportError:
            pass
        except Exception as exc:  # noqa: BLE001
            _LOG.warning("GigaKV: clear_scratch_kv() failed during cleanup: %s", exc)

    if clear_device_caches_flag and not preserve_cg_ptrs:
        for _mod_name in ("gigakv.codec", "gigakv.kernels", "gigakv.kernels_hopper", "gigakv.vllm_ops"):
            try:
                _m = sys.modules.get(_mod_name)
                _fn = getattr(_m, "clear_device_caches", None) if _m is not None else None
                if callable(_fn):
                    _fn()
            except Exception as exc:  # noqa: BLE001
                _LOG.warning("GigaKV: %s.clear_device_caches() failed: %s", _mod_name, exc)

    layers_to_clean: List[Any] = []
    seen_ids: set[int] = set()

    def _collect(obj: Any) -> None:
        if obj is None or id(obj) in seen_ids:
            return
        seen_ids.add(id(obj))
        layers_to_clean.append(obj)

    if model is not None and hasattr(model, "named_modules"):
        for _, mod in model.named_modules():
            attn = getattr(mod, "attn", None)
            if attn is not None:
                _collect(attn)
            if any(
                hasattr(mod, a)
                for a in (
                    "_mkv_blk_to_sink_map",
                    "_mkv_blk_to_sink",
                    "_mkv_local_tail_kv",
                    "_mkv_anchor_dc_slab",
                    "_mkv_nested_controller",
                    "_mkv_nested_ctrl",
                    "_mkv_dual_band_carrier",
                    "_mkv_ready_sig",
                )
            ):
                _collect(mod)

    delegated = False
    delegated_count = 0
    if clear_sidecars or clear_demote:
        try:
            _vab = _get_vllm_attn_backend()

            reset_fn = getattr(_vab, "reset_sidecars_for_cache_reset", None)
            if callable(reset_fn):
                # Merge backend _ACTIVE_LAYERS with any explicit model layers
                active_lyrs = getattr(_vab, "_ACTIVE_LAYERS", None)
                if active_lyrs is not None:
                    for lyr in list(active_lyrs):
                        _collect(lyr)
                try:
                    sig = inspect.signature(reset_fn)
                    kw: Dict[str, Any] = {}
                    if "layers" in sig.parameters:
                        kw["layers"] = layers_to_clean if layers_to_clean else None
                    if "zero_gpu_tensors" in sig.parameters:
                        kw["zero_gpu_tensors"] = bool(zero_gpu_tensors)
                    if "drop_p16_alias" in sig.parameters:
                        kw["drop_p16_alias"] = bool(drop_p16_alias)
                    if "clear_device_caches_flag" in sig.parameters:
                        kw["clear_device_caches_flag"] = bool(clear_device_caches_flag)
                    if "preserve_cg_ptrs" in sig.parameters:
                        kw["preserve_cg_ptrs"] = bool(preserve_cg_ptrs)
                    if "reset_builders" in sig.parameters:
                        kw["reset_builders"] = True
                    res = reset_fn(**kw)
                except TypeError:
                    res = reset_fn(layers_to_clean if layers_to_clean else None)
                delegated = True
                if isinstance(res, int):
                    delegated_count = res
                else:
                    delegated_count = len(layers_to_clean)

            # Unlock CUDA-graph workspaces on reset unless sleep/discard preserves live CG pointers (#263 P1-1, #370 P0-1)
            unlock_fn = getattr(_vab, "unlock_cudagraph_workspaces", None)
            if callable(unlock_fn) and not preserve_cg_ptrs and (drop_p16_alias or clear_sidecars):
                try:
                    unlock_fn()
                except Exception as exc:  # noqa: BLE001
                    _LOG.warning("GigaKV: unlock_cudagraph_workspaces failed: %s", exc)

            # Always ensure _ACTIVE_BUILDERS local-tail caches & free lists are restored (#337 P1-4)
            active_blds = getattr(_vab, "_ACTIVE_BUILDERS", None)
            if active_blds is not None:
                for bld in list(active_blds):
                    for attr in ("_local_tail_lru", "_local_tail_owner", "_local_tail_pending_free"):
                        cont = getattr(bld, attr, None)
                        if hasattr(cont, "clear"):
                            cont.clear()
                    cap = int(getattr(bld, "_local_tail_cap", 0) or 0)
                    if cap > 0 and hasattr(bld, "_local_tail_free"):
                        bld._local_tail_free = list(range(cap, 0, -1))
                    if hasattr(bld, "_local_tail_dec_cache_r"):
                        bld._local_tail_dec_cache_r = 0
                    if hasattr(bld, "_bp_tail_high_water"):
                        bld._bp_tail_high_water = 0
                    if hasattr(bld, "_local_tail_dec_cache_key"):
                        bld._local_tail_dec_cache_key = None
                    if hasattr(bld, "_local_tail_dec_prev_sl"):
                        bld._local_tail_dec_prev_sl = None
        except ImportError:
            pass
        except Exception as exc:  # noqa: BLE001
            _LOG.warning("GigaKV: reset_sidecars_for_cache_reset failed: %s", exc)

    if delegated and layers_to_clean:
        # Also ensure any caller-passed non-registered test/custom layer attrs are clean (#312, #334 P0-3)
        for lyr in layers_to_clean:
            if clear_sidecars:
                if getattr(lyr, "_mkv_dual_band_source", None) in ("block0", "case_b"):
                    lyr._mkv_dual_band_carrier = None
                sown = getattr(lyr, "_mkv_sink_owner", None)
                if isinstance(sown, dict):
                    sown.clear()
            if clear_device_caches_flag:
                cg_locked = bool(getattr(lyr, "_mkv_cg_locked", False))
                if not (preserve_cg_ptrs and cg_locked):
                    if hasattr(lyr, "_tq_cached"):
                        try:
                            delattr(lyr, "_tq_cached")
                        except Exception:  # noqa: BLE001
                            lyr._tq_cached = False
                    for _rot_a in ("_tq_PiT", "_mkv_R_k", "_mkv_R_q", "_mkv_ready_sig"):
                        if hasattr(lyr, _rot_a):
                            setattr(lyr, _rot_a, None)
                elif hasattr(lyr, "_mkv_ready_sig"):
                    lyr._mkv_ready_sig = None
            if clear_demote:
                ctrl_alias = getattr(lyr, "_mkv_nested_ctrl", None)
                if ctrl_alias is not None:
                    reset_c = getattr(ctrl_alias, "reset", None)
                    if callable(reset_c):
                        reset_c()
                    else:
                        for attr in ("_pages", "_active_seq_pages", "_seq_turn_starts", "_registered_pages", "tiers"):
                            cont = getattr(ctrl_alias, attr, None)
                            if hasattr(cont, "clear"):
                                cont.clear()
                        if hasattr(ctrl_alias, "num_demoted_pages"):
                            ctrl_alias.num_demoted_pages = 0
                        notify = getattr(ctrl_alias, "_notify_demotion_state", None)
                        if callable(notify):
                            notify()
        return max(delegated_count, len(layers_to_clean))
    if delegated:
        return delegated_count

    cleaned = 0
    for lyr in layers_to_clean:
        touched = False
        if clear_sidecars:
            smap = getattr(lyr, "_mkv_blk_to_sink_map", None)
            if hasattr(smap, "clear"):
                smap.clear()
                touched = True
            sown = getattr(lyr, "_mkv_sink_owner", None)
            if isinstance(sown, list):
                for _i in range(len(sown)):
                    sown[_i] = -1
                touched = True
            elif hasattr(sown, "clear"):
                sown.clear()
                touched = True
            if hasattr(lyr, "_mkv_sink_free") and isinstance(lyr._mkv_sink_free, list):
                n_slots = len(sown) if isinstance(sown, list) else 0
                lyr._mkv_sink_free[:] = list(range(n_slots)) if n_slots > 0 else []
                touched = True
            if hasattr(lyr, "_mkv_sink_cursor"):
                lyr._mkv_sink_cursor = 0
                touched = True
            if hasattr(lyr, "_mkv_ready_sig"):
                lyr._mkv_ready_sig = None
                touched = True
            if hasattr(lyr, "_mkv_prefill_rot"):
                lyr._mkv_prefill_rot = None
                touched = True
            if clear_device_caches_flag:
                cg_locked = bool(getattr(lyr, "_mkv_cg_locked", False))
                if not (preserve_cg_ptrs and cg_locked):
                    if hasattr(lyr, "_tq_cached"):
                        try:
                            delattr(lyr, "_tq_cached")
                        except Exception:  # noqa: BLE001
                            lyr._tq_cached = False
                        touched = True
                    for _rot_a in ("_tq_PiT", "_mkv_R_k", "_mkv_R_q"):
                        if hasattr(lyr, _rot_a):
                            setattr(lyr, _rot_a, None)
                            touched = True
            if zero_gpu_tensors:
                b2s = getattr(lyr, "_mkv_blk_to_sink", None)
                if isinstance(b2s, torch.Tensor):
                    b2s.fill_(-1)
                    touched = True
                for _buf_attr in ("_mkv_anchor_dc_slab", "_mkv_local_tail_kv", "_mkv_sink_k", "_mkv_sink_v"):
                    _buf = getattr(lyr, _buf_attr, None)
                    if isinstance(_buf, torch.Tensor):
                        _buf.zero_()
                        touched = True
            if drop_p16_alias and hasattr(lyr, "_mkv_anchor_dc_slab"):
                if not (preserve_cg_ptrs and bool(getattr(lyr, "_mkv_cg_locked", False))):
                    lyr._mkv_anchor_dc_slab = None
                    touched = True
            lru = getattr(lyr, "_local_tail_lru", None)
            if hasattr(lru, "clear"):
                lru.clear()
                touched = True
            if getattr(lyr, "_mkv_dual_band_source", None) in ("block0", "case_b"):
                lyr._mkv_dual_band_carrier = None
                touched = True
        if clear_demote:
            ctrl = getattr(lyr, "_mkv_nested_controller", None) or getattr(lyr, "_mkv_nested_ctrl", None)
            if ctrl is not None:
                reset_c = getattr(ctrl, "reset", None)
                if callable(reset_c):
                    reset_c()
                    touched = True
                else:
                    for attr in ("_pages", "_active_seq_pages", "_seq_turn_starts", "_registered_pages", "tiers"):
                        cont = getattr(ctrl, attr, None)
                        if hasattr(cont, "clear"):
                            cont.clear()
                            touched = True
                    if hasattr(ctrl, "num_demoted_pages"):
                        ctrl.num_demoted_pages = 0
                        touched = True
                    notify = getattr(ctrl, "_notify_demotion_state", None)
                    if callable(notify):
                        notify()
        if touched:
            cleaned += 1
    return cleaned


def _model_has_attn_impl(model: Any) -> bool:
    """True if any attention module in `model` exposes a non-None `.impl` backend
    (distinguishes real vLLM models from bare synthetic unit-test mocks, #397 P1-2).
    """
    if model is None or not hasattr(model, "named_modules"):
        return False
    for _, m_sub in model.named_modules():
        for a_sub in _iter_child_attns(m_sub):
            if getattr(a_sub, "impl", None) is not None:
                return True
        if getattr(m_sub, "impl", None) is not None and (
            hasattr(m_sub, "kv_cache_dtype")
            or "ATTN" in type(m_sub).__name__.upper()
            or "ATTENTION" in type(m_sub).__name__.upper()
        ):
            return True
    return False


def _install_block_cow_and_zero_hooks() -> None:
    """Hook vLLM block copy-on-write (`copy_kv_cache_blocks_inplace`) and prefix-cache
    block zeroing (`KVBlockZeroer.zero_block_ids`) so GigaKV sidecars stay coherent
    when blocks are copied or wiped (#265 P0-1, #274 P0-3, #396 P1-2, #400 P0-1).
    """
    try:
        wu_mod = importlib.import_module("vllm.v1.worker.utils")
    except Exception:  # noqa: BLE001
        wu_mod = None

    def _infer_block_stride_info(kv_caches: Any, num_blocks: Any) -> Tuple[Dict[Any, int], int]:
        """Return ``(layer_strides, scalar_fallback_stride)``.

        When heterogeneous GigaKV ``uint8`` groups have differing strides (e.g.
        Gemma-4 SWA ``stride=2`` + Global ``stride=1``), ``scalar_fallback_stride``
        stays ``1`` so callers rely on ``layer_strides`` / ``num_blocks`` per layer
        instead of broadcasting ``max`` across unrelated ``stride=1`` groups (#400 P0-1).
        """
        layer_strides: Dict[Any, int] = {}
        if not isinstance(num_blocks, int) or num_blocks <= 0 or kv_caches is None:
            return layer_strides, 1
        u8_strides: set[int] = set()
        any_strides: set[int] = set()
        if isinstance(kv_caches, Mapping):
            items = list(kv_caches.items())
        elif isinstance(kv_caches, torch.Tensor):
            items = [(None, kv_caches)]
        elif isinstance(kv_caches, _AbcIterable) and not isinstance(kv_caches, (str, bytes)):
            items = [(None, x) for x in kv_caches]
        else:
            items = [(None, kv_caches)]
        for key, item in items:
            tensors = item if isinstance(item, (list, tuple)) else (item,)
            k_u8 = 0
            k_any = 0
            for t in tensors:
                if isinstance(t, torch.Tensor) and t.dim() >= 1 and t.shape[0] >= num_blocks:
                    if (int(t.shape[0]) % num_blocks) == 0:
                        stride_i = max(1, int(t.shape[0]) // num_blocks)
                        if t.dtype == torch.uint8:
                            u8_strides.add(stride_i)
                            k_u8 = max(k_u8, stride_i)
                        any_strides.add(stride_i)
                        k_any = max(k_any, stride_i)
            if key is not None and (k_u8 > 0 or k_any > 0):
                layer_strides[key] = k_u8 if k_u8 > 0 else k_any
        if len(u8_strides) == 1:
            scalar = next(iter(u8_strides))
        elif len(u8_strides) > 1:
            scalar = 1
        elif len(any_strides) == 1:
            scalar = next(iter(any_strides))
        else:
            scalar = 1
        return layer_strides, scalar

    def _infer_zeroer_block_stride_info(
        attn_groups: Any,
        static_forward_context: Any,
        num_blocks: Any,
        kernel_block_sizes: Any = None,
        runner_only_attn_layers: Any = None,
    ) -> Tuple[Dict[Any, int], int]:
        layer_strides: Dict[Any, int] = {}
        if not isinstance(num_blocks, int) or num_blocks <= 0 or attn_groups is None:
            return layer_strides, 1
        skip_layers = set(runner_only_attn_layers) if runner_only_attn_layers is not None else set()
        try:
            _kci = sys.modules.get("vllm.v1.kv_cache_interface")
            attn_spec_cls = getattr(_kci, "AttentionSpec", None) if _kci is not None else None
        except Exception:  # noqa: BLE001
            attn_spec_cls = None
        u8_strides: set[int] = set()
        any_strides: set[int] = set()
        spec_strides: set[int] = set()
        for group in attn_groups:
            spec = getattr(group, "kv_cache_spec", None)
            if spec is not None:
                if attn_spec_cls is not None and isinstance(spec, attn_spec_cls):
                    pass
                elif "Mamba" in type(spec).__name__ or (
                    attn_spec_cls is not None and "Attention" not in type(spec).__name__
                ):
                    continue
            spec_stride = 0
            gid = getattr(group, "kv_cache_group_id", None)
            if (
                spec is not None
                and isinstance(gid, int)
                and isinstance(kernel_block_sizes, (list, tuple))
                and 0 <= gid < len(kernel_block_sizes)
            ):
                kbs = kernel_block_sizes[gid]
                sbs = getattr(spec, "block_size", None)
                if isinstance(sbs, int) and isinstance(kbs, int) and kbs > 0 and (sbs % kbs) == 0:
                    spec_stride = max(1, sbs // kbs)
                    spec_strides.add(spec_stride)
            g_kstride = getattr(group, "kernel_block_stride", None)
            g_kstride_i = int(g_kstride) if isinstance(g_kstride, int) and g_kstride > 1 else 0
            layer_names = getattr(group, "layer_names", None) or ()
            for lname in layer_names:
                if lname in skip_layers:
                    continue
                ctx_obj = (
                    static_forward_context.get(lname)
                    if isinstance(static_forward_context, Mapping)
                    else None
                )
                kv = getattr(ctx_obj, "kv_cache", None) if ctx_obj is not None else None
                tensors = kv if isinstance(kv, (list, tuple)) else (kv,)
                l_u8 = 0
                l_any = 0
                for t in tensors:
                    if not isinstance(t, torch.Tensor) or t.dim() < 1:
                        continue
                    stride_i = 0
                    if t.shape[0] >= num_blocks and (int(t.shape[0]) % num_blocks) == 0:
                        stride_i = max(1, int(t.shape[0]) // num_blocks)
                    if g_kstride_i > stride_i:
                        stride_i = g_kstride_i
                    if stride_i > 0:
                        if t.dtype == torch.uint8:
                            u8_strides.add(stride_i)
                            l_u8 = max(l_u8, stride_i)
                        any_strides.add(stride_i)
                        l_any = max(l_any, stride_i)
                eff_l_stride = l_u8 if l_u8 > 0 else (l_any if l_any > 0 else (g_kstride_i or spec_stride))
                if eff_l_stride > 0:
                    layer_strides[lname] = eff_l_stride
                    if ctx_obj is not None:
                        layer_strides[id(ctx_obj)] = eff_l_stride
                        c_attn = getattr(ctx_obj, "attn", None)
                        if c_attn is not None:
                            layer_strides[id(c_attn)] = eff_l_stride
        if len(u8_strides) == 1:
            scalar = next(iter(u8_strides))
        elif len(u8_strides) > 1:
            scalar = 1
        elif len(any_strides) == 1:
            scalar = next(iter(any_strides))
        elif len(any_strides) > 1:
            scalar = 1
        elif len(spec_strides) == 1:
            scalar = next(iter(spec_strides))
        else:
            scalar = 1
        return layer_strides, scalar

    if wu_mod is not None:
        orig_copy = getattr(wu_mod, "copy_kv_cache_blocks_inplace", None)
        if callable(orig_copy) and not getattr(orig_copy, "_mkv_cow_patched", False):
            def _mkv_copy_kv_cache_blocks_inplace(*args, **kwargs):
                # Materialize one-shot generator/iterator kv_caches BEFORE orig_copy exhausts it (#376 P1-2a).
                # Real vLLM V1 signature: (kv_caches, num_blocks, kv_cache_block_copies)
                # Keep 1-arg (src_to_dsts,) compatibility for unit tests (#335 P0-4, #370 P1-5, #400 P0-1).
                call_args = args
                call_kwargs = kwargs
                if "kv_caches" in kwargs:
                    kv_caches_arg = kwargs["kv_caches"]
                    if isinstance(kv_caches_arg, _AbcIterator):
                        kv_caches_arg = list(kv_caches_arg)
                        call_kwargs = dict(kwargs)
                        call_kwargs["kv_caches"] = kv_caches_arg
                elif len(args) >= 3 or (
                    len(args) >= 1 and ("kv_cache_block_copies" in kwargs or "num_blocks" in kwargs)
                ):
                    kv_caches_arg = args[0]
                    if isinstance(kv_caches_arg, _AbcIterator):
                        kv_caches_arg = list(kv_caches_arg)
                        call_args = (kv_caches_arg, *args[1:])
                else:
                    kv_caches_arg = None

                res = orig_copy(*call_args, **call_kwargs)
                if "num_blocks" in call_kwargs:
                    num_blocks_arg = call_kwargs["num_blocks"]
                elif "kv_caches" not in call_kwargs and len(call_args) >= 2 and (
                    len(call_args) >= 3 or "kv_cache_block_copies" in call_kwargs
                ):
                    num_blocks_arg = call_args[1]
                else:
                    num_blocks_arg = None
                if "kv_cache_block_copies" in call_kwargs:
                    copies_arg = call_kwargs["kv_cache_block_copies"]
                elif len(call_args) >= 3:
                    copies_arg = call_args[2]
                elif "src_to_dsts" in call_kwargs:
                    copies_arg = call_kwargs["src_to_dsts"]
                elif len(call_args) == 1:
                    copies_arg = call_args[0]
                else:
                    copies_arg = None
                if copies_arg is not None:
                    l_strides, b_stride = _infer_block_stride_info(kv_caches_arg, num_blocks_arg)
                    try:
                        _vab = _get_vllm_attn_backend()

                        sync_fn = getattr(_vab, "sync_sidecars_on_block_copy", None)
                        if callable(sync_fn):
                            try:
                                _sync_params = inspect.signature(sync_fn).parameters
                            except (ValueError, TypeError):
                                _sync_params = {}
                            _kw: Dict[str, Any] = {}
                            if "layer_strides" in _sync_params and l_strides:
                                _kw["layer_strides"] = l_strides
                            if (
                                "num_blocks" in _sync_params
                                and isinstance(num_blocks_arg, int)
                                and num_blocks_arg > 0
                            ):
                                _kw["num_blocks"] = num_blocks_arg
                            if "block_stride" in _sync_params or (b_stride > 1 and not _kw):
                                _kw["block_stride"] = b_stride
                            if _kw:
                                sync_fn(copies_arg, **_kw)
                            else:
                                sync_fn(copies_arg)
                    except Exception as exc:  # noqa: BLE001
                        _LOG.warning("GigaKV: sync_sidecars_on_block_copy failed: %s", exc)
                return res

            _mkv_copy_kv_cache_blocks_inplace._mkv_cow_patched = True  # type: ignore[attr-defined]
            wu_mod.copy_kv_cache_blocks_inplace = _mkv_copy_kv_cache_blocks_inplace
            # Rebind by-value imports on model runners (#335 P0-4)
            for _rebind_path in (
                "vllm.v1.worker.gpu.model_runner",
                "vllm.v1.worker.gpu_model_runner",
                "vllm.v1.worker.cpu.standalone_model_runner",
                "vllm.v1.worker.hisparse.worker",
            ):
                _rmod = sys.modules.get(_rebind_path)
                if _rmod is not None and getattr(_rmod, "copy_kv_cache_blocks_inplace", None) is orig_copy:
                    try:
                        setattr(_rmod, "copy_kv_cache_blocks_inplace", _mkv_copy_kv_cache_blocks_inplace)
                    except Exception:  # noqa: BLE001
                        pass

    for zmod_path in (
        "vllm.v1.worker.utils",
        "vllm.v1.worker.gpu_model_runner",
        "vllm.v1.worker.gpu.model_runner",
        "vllm.v1.worker.block_table",
    ):
        try:
            zmod = importlib.import_module(zmod_path)
            zcls = getattr(zmod, "KVBlockZeroer", None)
        except Exception:  # noqa: BLE001
            continue
        if zcls is None or zcls.__dict__.get("_mkv_zeroer_patched", False):
            continue
        orig_zero = getattr(zcls, "zero_block_ids", None)
        if not callable(orig_zero):
            continue

        def _make_zero_wrap(_orig):
            def _mkv_zero_block_ids(self, block_ids, *args, **kwargs):
                res = _orig(self, block_ids, *args, **kwargs)
                l_strides = getattr(self, "_mkv_layer_strides", None)
                n_blks = getattr(self, "_mkv_num_blocks", None)
                if not (isinstance(n_blks, int) and n_blks > 0):
                    n_blks = getattr(self, "num_blocks", None)
                b_stride = 1
                for _s_attr in ("_mkv_block_stride", "kernel_block_stride", "block_ratio", "ratio"):
                    _sv = getattr(self, _s_attr, None)
                    if isinstance(_sv, int) and _sv > 1:
                        b_stride = _sv
                        break
                if b_stride == 1 and not l_strides:
                    l_fb, b_stride = _infer_block_stride_info(
                        getattr(self, "kv_caches", None),
                        n_blks,
                    )
                    if l_fb:
                        l_strides = l_fb
                try:
                    _vab = _get_vllm_attn_backend()

                    inv_fn = getattr(_vab, "invalidate_sidecars_on_block_zero", None)
                    if callable(inv_fn):
                        try:
                            _inv_params = inspect.signature(inv_fn).parameters
                        except (ValueError, TypeError):
                            _inv_params = {}
                        _kw: Dict[str, Any] = {}
                        if "layer_strides" in _inv_params and l_strides:
                            _kw["layer_strides"] = l_strides
                        if (
                            "num_blocks" in _inv_params
                            and isinstance(n_blks, int)
                            and n_blks > 0
                        ):
                            _kw["num_blocks"] = n_blks
                        if "block_stride" in _inv_params or (b_stride > 1 and not _kw):
                            _kw["block_stride"] = b_stride
                        if _kw:
                            inv_fn(block_ids, **_kw)
                        else:
                            inv_fn(block_ids)
                except Exception as exc:  # noqa: BLE001
                    _LOG.warning("GigaKV: invalidate_sidecars_on_block_zero failed: %s", exc)
                return res

            return _mkv_zero_block_ids

        def _make_zeroer_init_wrap(_orig_init):
            try:
                _init_sig = inspect.signature(_orig_init)
            except (ValueError, TypeError):
                _init_sig = None

            def _mkv_zeroer_init(self, *args, **kwargs):
                call_args = args
                call_kwargs = kwargs
                groups_list = None
                static_fc = None
                num_blocks = None
                kernel_block_sizes = None
                runner_only = None

                bound_ok = False
                if _init_sig is not None and (args or kwargs):
                    try:
                        ba = _init_sig.bind_partial(self, *args, **kwargs)
                        if any(
                            k in ba.arguments
                            for k in ("attn_groups_iter", "static_forward_context", "num_blocks")
                        ):
                            bound_ok = True
                            ag = ba.arguments.get("attn_groups_iter")
                            if isinstance(ag, _AbcIterator):
                                groups_list = list(ag)
                                ba.arguments["attn_groups_iter"] = groups_list
                            elif isinstance(ag, _AbcIterable) and not isinstance(ag, (str, bytes)):
                                groups_list = list(ag)
                            static_fc = ba.arguments.get("static_forward_context")
                            num_blocks = ba.arguments.get("num_blocks")
                            kernel_block_sizes = ba.arguments.get("kernel_block_sizes")
                            runner_only = ba.arguments.get("runner_only_attn_layers")
                            call_args = ba.args[1:]
                            call_kwargs = ba.kwargs
                    except TypeError:
                        bound_ok = False

                if not bound_ok and (args or kwargs):
                    if "attn_groups_iter" in kwargs:
                        ag = kwargs["attn_groups_iter"]
                        if isinstance(ag, _AbcIterator):
                            groups_list = list(ag)
                            call_kwargs = dict(kwargs)
                            call_kwargs["attn_groups_iter"] = groups_list
                        elif isinstance(ag, _AbcIterable) and not isinstance(ag, (str, bytes)):
                            groups_list = list(ag)
                    elif len(args) >= 2:
                        ag = args[1]
                        if isinstance(ag, _AbcIterator):
                            groups_list = list(ag)
                            call_args = (args[0], groups_list, *args[2:])
                        elif isinstance(ag, _AbcIterable) and not isinstance(ag, (str, bytes)):
                            groups_list = list(ag)
                    kernel_block_sizes = call_kwargs.get(
                        "kernel_block_sizes", call_args[2] if len(call_args) >= 3 else None
                    )
                    static_fc = call_kwargs.get(
                        "static_forward_context", call_args[3] if len(call_args) >= 4 else None
                    )
                    num_blocks = call_kwargs.get(
                        "num_blocks", call_args[4] if len(call_args) >= 5 else None
                    )
                    runner_only = call_kwargs.get(
                        "runner_only_attn_layers", call_args[5] if len(call_args) >= 6 else None
                    )

                _orig_init(self, *call_args, **call_kwargs)
                inferred_map, inferred_scalar = _infer_zeroer_block_stride_info(
                    groups_list,
                    static_fc,
                    num_blocks,
                    kernel_block_sizes=kernel_block_sizes,
                    runner_only_attn_layers=runner_only,
                )
                if inferred_map:
                    self._mkv_layer_strides = inferred_map
                if isinstance(num_blocks, int) and num_blocks > 0:
                    self._mkv_num_blocks = num_blocks
                if inferred_scalar > 1 or not hasattr(self, "_mkv_block_stride"):
                    self._mkv_block_stride = inferred_scalar

            _mkv_zeroer_init._mkv_zeroer_init_patched = True  # type: ignore[attr-defined]
            return _mkv_zeroer_init

        try:
            orig_init = getattr(zcls, "__init__", None)
            if callable(orig_init) and not getattr(orig_init, "_mkv_zeroer_init_patched", False):
                zcls.__init__ = _make_zeroer_init_wrap(orig_init)
            zcls.zero_block_ids = _make_zero_wrap(orig_zero)
            zcls._mkv_zeroer_patched = True
        except Exception:  # noqa: BLE001
            pass


def _install_worker_lifecycle_hooks() -> None:
    """Hook vLLM worker `sleep`, `wake_up`, `discard`, `reset_prefix_cache`, and RLHF
    `on_target_weights_replaced` so GigaKV scratch buffers, sidecar maps, and
    weight-derived rotations stay valid across sleep/wake, cache resets, and
    in-place RLHF weight updates (#209 P0-1/P0-2, #257 P0-1, #262 P0-4, #274 P0-3).
    """
    cur_plat_obj = (
        getattr(sys.modules["vllm.platforms"], "current_platform", None)
        if "vllm.platforms" in sys.modules
        else None
    )
    allow_xpu = (
        "vllm.platforms.xpu" in sys.modules
        or "vllm.v1.worker.xpu_worker" in sys.modules
        or "vllm.v1.worker.xpu_model_runner" in sys.modules
        or bool(
            cur_plat_obj is not None
            and callable(getattr(cur_plat_obj, "is_xpu", None))
            and cur_plat_obj.is_xpu()
        )
    )
    worker_targets: List[Tuple[str, str]] = [
        ("vllm.v1.worker.gpu_worker", "Worker"),
        ("vllm.v1.worker.gpu_model_runner", "GPUModelRunner"),
        ("vllm.v1.worker.gpu.model_runner", "GPUModelRunner"),
    ]
    if allow_xpu:
        worker_targets.extend([
            ("vllm.v1.worker.xpu_worker", "XPUWorker"),
            ("vllm.v1.worker.xpu_model_runner", "XPUModelRunner"),
        ])

    def _cleanup_cg_profiling_state(*, call_empty_cache: bool = True) -> None:
        """Drop P=16 aliased `_mkv_anchor_dc_slab` views, reset sidecars, unlock
        CG workspaces, and release allocator blocks so `profile_cudagraph_memory()`
        never pins the minimal profiling KV cache across `determine_available_memory()`
        (#422 P0-2).
        """
        try:
            _vab = _get_vllm_attn_backend()
            reset_fn = getattr(_vab, "reset_sidecars_for_cache_reset", None)
            if callable(reset_fn):
                try:
                    _rparams = inspect.signature(reset_fn).parameters
                except (ValueError, TypeError):
                    _rparams = {}
                _rkw: Dict[str, Any] = {}
                for _k, _v in (
                    ("drop_p16_alias", True),
                    ("zero_gpu_tensors", False),
                    ("preserve_cg_ptrs", False),
                ):
                    if _k in _rparams:
                        _rkw[_k] = _v
                if _rkw:
                    reset_fn(**_rkw)
                else:
                    reset_fn()
            unlock_fn = getattr(_vab, "unlock_cudagraph_workspaces", None)
            if callable(unlock_fn):
                unlock_fn()
        except Exception:  # noqa: BLE001
            pass
        if call_empty_cache:
            try:
                _acc = getattr(torch, "accelerator", None)
                _ec = getattr(_acc, "empty_cache", None) if _acc is not None else None
                if callable(_ec):
                    _ec()
                elif torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:  # noqa: BLE001
                pass

    for mod_path, cls_name in worker_targets:
        try:
            mod = importlib.import_module(mod_path)
            cls_obj = getattr(mod, cls_name, None)
        except Exception:  # noqa: BLE001
            continue
        if cls_obj is None or cls_obj.__dict__.get("_mkv_lifecycle_patched", False):
            continue

        def _get_model(inst: Any) -> Any:
            m = getattr(inst, "model", None)
            if m is None:
                runner = getattr(inst, "model_runner", None)
                m = getattr(runner, "model", None) if runner is not None else None
            return m

        for method_name in (
            "sleep",
            "wake_up",
            "discard",
            "reset_prefix_cache",
            "extend_kv_cache",
            "clear_cudagraph_cache",
            "release_graphs",
            "profile_cudagraph_memory",
            "_teardown_profiling_state",
        ):
            orig_m = getattr(cls_obj, method_name, None)
            if not callable(orig_m):
                continue

            def _make_wrap(_orig, _mname):
                def _wrapped(self, *args, **kwargs):
                    if _mname == "extend_kv_cache":
                        res = _orig(self, *args, **kwargs)
                        num_blks = kwargs.get("num_blocks", args[0] if args else None)
                        runner_obj = getattr(self, "model_runner", self)
                        kv_caches_obj = (
                            getattr(runner_obj, "kv_caches_by_layer", None)
                            or getattr(runner_obj, "kv_caches", None)
                        )
                        try:
                            _vab = _get_vllm_attn_backend()
                            narrow_fn = getattr(_vab, "narrow_p16_aliased_anchor_dc_slabs", None)
                            if callable(narrow_fn):
                                narrow_fn(
                                    num_committed_blocks=(
                                        int(num_blks)
                                        if isinstance(num_blks, int) and num_blks > 0
                                        else None
                                    ),
                                    kv_caches=kv_caches_obj,
                                    is_extensible=True,
                                )
                        except Exception:  # noqa: BLE001
                            pass
                        return res
                    if _mname in (
                        "profile_cudagraph_memory",
                        "_teardown_profiling_state",
                    ):
                        try:
                            return _orig(self, *args, **kwargs)
                        finally:
                            _cleanup_cg_profiling_state(call_empty_cache=True)
                    if _mname in (
                        "clear_cudagraph_cache",
                        "release_graphs",
                    ):
                        try:
                            return _orig(self, *args, **kwargs)
                        finally:
                            try:
                                _vab = _get_vllm_attn_backend()

                                unlock_fn = getattr(_vab, "unlock_cudagraph_workspaces", None)
                                if callable(unlock_fn):
                                    unlock_fn()
                            except Exception:  # noqa: BLE001
                                pass
                    if _mname == "discard":
                        tags = kwargs.get("tags", args[0] if args else None)
                        kv_discarded = (tags is None) or ("kv_cache" in tags)
                        if kv_discarded:
                            cleanup_gigakv_runtime_state(
                                _get_model(self),
                                clear_scratch=True,
                                clear_sidecars=True,
                                clear_demote=True,
                                zero_gpu_tensors=False,
                                drop_p16_alias=True,
                                preserve_cg_ptrs=True,
                            )
                        return _orig(self, *args, **kwargs)
                    if _mname == "sleep":
                        level = kwargs.get("level", args[0] if args else 1)
                        try:
                            lvl_i = int(level)
                        except Exception:  # noqa: BLE001
                            lvl_i = 1
                        # Never zero GPU sidecars or drop CG-captured pointers during sleep() (#209 P0-2, #370 P0-1)
                        cleanup_gigakv_runtime_state(
                            _get_model(self),
                            clear_scratch=True,
                            clear_sidecars=True,
                            clear_demote=True,
                            zero_gpu_tensors=False,
                            drop_p16_alias=True,
                            clear_device_caches_flag=(lvl_i >= 2),
                            preserve_cg_ptrs=True,
                        )
                        return _orig(self, *args, **kwargs)
                    res = _orig(self, *args, **kwargs)
                    if _mname == "wake_up":
                        tags = kwargs.get("tags", args[0] if args else None)
                        kv_woken = (tags is None) or ("kv_cache" in tags)
                        cleanup_gigakv_runtime_state(
                            _get_model(self),
                            clear_scratch=False,
                            clear_sidecars=True,
                            clear_demote=True,
                            zero_gpu_tensors=bool(kv_woken),
                            drop_p16_alias=False,
                            preserve_cg_ptrs=True,
                        )
                    else:  # reset_prefix_cache
                        cleanup_gigakv_runtime_state(
                            _get_model(self),
                            clear_scratch=False,
                            clear_sidecars=True,
                            clear_demote=True,
                            zero_gpu_tensors=True,
                            drop_p16_alias=False,
                            preserve_cg_ptrs=True,
                        )
                    return res

                return _wrapped

            try:
                setattr(cls_obj, method_name, _make_wrap(orig_m, method_name))
            except Exception:  # noqa: BLE001
                pass

        # Hook RLHF WeightTransferEngine / reload_weights -> on_target_weights_replaced (#209 P0-1, #397 P1-2, #400 P0-2)
        orig_rep = getattr(cls_obj, "on_target_weights_replaced", None)
        if callable(orig_rep):
            def _make_rep_wrap(_orig):
                def _wrapped_rep(self, *args, **kwargs):
                    res = _orig(self, *args, **kwargs)
                    mdl = _get_model(self)
                    if mdl is not None:
                        try:
                            from gigakv import vllm_ops as _vops

                            # Scope RLHF refresh to language model on VLMs (#397 P1-2)
                            get_lm = getattr(mdl, "get_language_model", None)
                            target_mdl = get_lm() if callable(get_lm) else mdl
                            if target_mdl is None:
                                target_mdl = mdl
                            if (
                                target_mdl is not mdl
                                and getattr(mdl, "_mkv_rv_absorbed_ever", False)
                                and not getattr(target_mdl, "_mkv_rv_absorbed_ever", False)
                            ):
                                try:
                                    target_mdl._mkv_rv_absorbed_ever = True
                                except Exception:  # noqa: BLE001
                                    pass

                            refresher = getattr(_vops, "refresh_weight_derived_state", None)
                            if callable(refresher):
                                refresher(target_mdl)
                            else:
                                # Re-absorb R_v in-place ONLY for invalidated layers (never pass
                                # force_reabsorb=True blindly over untouched layers on partial
                                # load_weights, #400 P0-2 & #397 P1-2).
                                absorb_fn = getattr(_vops, "absorb_value_rotation_into_model", None)
                                had_absorbed = bool(
                                    getattr(mdl, "absorbed_manifold_rv", False)
                                    or getattr(mdl, "_mkv_rv_absorbed_ever", False)
                                    or getattr(target_mdl, "absorbed_manifold_rv", False)
                                    or getattr(target_mdl, "_mkv_rv_absorbed_ever", False)
                                    or any(
                                        getattr(m_sub, "_mkv_absorbed_rv", None) is True
                                        or getattr(m_sub, "_mkv_rv_absorbed_ever", False)
                                        for _, m_sub in target_mdl.named_modules()
                                    )
                                )
                                if callable(absorb_fn) and had_absorbed:
                                    req_mkv = _model_has_attn_impl(target_mdl)
                                    try:
                                        _abs_params = inspect.signature(absorb_fn).parameters
                                    except (ValueError, TypeError):
                                        _abs_params = {}
                                    _akw: Dict[str, Any] = {}
                                    if "force_reabsorb" in _abs_params:
                                        _akw["force_reabsorb"] = False
                                    if "require_manifold_attn" in _abs_params:
                                        _akw["require_manifold_attn"] = req_mkv
                                    absorb_fn(target_mdl, **_akw)
                            if target_mdl is not mdl and getattr(target_mdl, "absorbed_manifold_rv", False):
                                try:
                                    mdl.absorbed_manifold_rv = True
                                except Exception:  # noqa: BLE001
                                    pass
                            for _m_clr in (mdl, target_mdl):
                                if getattr(_m_clr, "_mkv_last_load_weights_partial", False):
                                    try:
                                        _m_clr._mkv_last_load_weights_partial = False
                                    except Exception:  # noqa: BLE001
                                        pass
                        except Exception as exc:  # noqa: BLE001
                            _LOG.warning(
                                "GigaKV: RLHF weight-derived state refresh failed: %s", exc
                            )
                    return res

                return _wrapped_rep

            try:
                setattr(cls_obj, "on_target_weights_replaced", _make_rep_wrap(orig_rep))
            except Exception:  # noqa: BLE001
                pass

        # Hook RLHF in-place draft weight updates: start_draft_weight_update -> finish_weight_update (#545 P1)
        orig_fwu = getattr(cls_obj, "finish_weight_update", None)
        if callable(orig_fwu):
            def _make_fwu_wrap(_orig_fwu):
                def _wrapped_fwu(self, *args, **kwargs):
                    was_draft = bool(getattr(self, "_weight_update_is_draft", False))
                    res = _orig_fwu(self, *args, **kwargs)
                    if was_draft:
                        draft_mdl = None
                        get_dm = getattr(self, "get_draft_model", None)
                        if callable(get_dm):
                            try:
                                draft_mdl = get_dm()
                            except Exception:  # noqa: BLE001
                                draft_mdl = None
                        if draft_mdl is None:
                            runner = getattr(self, "model_runner", None)
                            get_dm_r = (
                                getattr(runner, "get_draft_model", None)
                                if runner is not None
                                else None
                            )
                            if callable(get_dm_r):
                                try:
                                    draft_mdl = get_dm_r()
                                except Exception:  # noqa: BLE001
                                    draft_mdl = None
                            if draft_mdl is None and runner is not None:
                                draft_mdl = getattr(runner, "draft_model", None)
                        if draft_mdl is not None:
                            try:
                                from gigakv import vllm_ops as _vops

                                get_lm = getattr(draft_mdl, "get_language_model", None)
                                target_dm = get_lm() if callable(get_lm) else draft_mdl
                                if target_dm is None:
                                    target_dm = draft_mdl
                                refresher = getattr(_vops, "refresh_weight_derived_state", None)
                                if callable(refresher):
                                    refresher(target_dm)
                            except Exception as exc:  # noqa: BLE001
                                _LOG.warning(
                                    "GigaKV: RLHF draft weight-derived state refresh failed: %s",
                                    exc,
                                )
                    return res

                return _wrapped_fwu

            try:
                setattr(cls_obj, "finish_weight_update", _make_fwu_wrap(orig_fwu))
            except Exception:  # noqa: BLE001
                pass

        try:
            cls_obj._mkv_lifecycle_patched = True
        except Exception:  # noqa: BLE001
            pass

    # Hook CudaGraphManager.release_graphs & (Breakable)CUDAGraphWrapper.clear_all_graphs
    # so profile_cudagraph_memory() & Elastic EP unlock _mkv_cg_locked (#335 P0-2, #345).
    for cg_mod_path, cg_cls_name, cg_meth in (
        ("vllm.v1.worker.gpu.cudagraph_utils", "CudaGraphManager", "release_graphs"),
        ("vllm.v1.worker.gpu.cudagraph_utils", "CUDAGraphWrapper", "clear_all_graphs"),
        ("vllm.v1.worker.gpu.cudagraph_utils", "BreakableCUDAGraphWrapper", "clear_all_graphs"),
        ("vllm.compilation.cuda_graph", "CUDAGraphWrapper", "clear_all_graphs"),
        ("vllm.compilation.cuda_graph", "BreakableCUDAGraphWrapper", "clear_all_graphs"),
        ("vllm.compilation.breakable_cudagraph", "BreakableCUDAGraphWrapper", "clear_all_graphs"),
    ):
        try:
            cg_mod = importlib.import_module(cg_mod_path)
            cg_cls = getattr(cg_mod, cg_cls_name, None)
        except Exception:  # noqa: BLE001
            continue
        if cg_cls is None or cg_cls.__dict__.get("_mkv_cg_unlock_patched", False):
            continue
        raw_attr = inspect.getattr_static(cg_cls, cg_meth, None)
        if raw_attr is None:
            continue

        def _make_cg_unlock_fn(_fn):
            def _wrapped_cg(*args, **kwargs):
                try:
                    return _fn(*args, **kwargs)
                finally:
                    try:
                        _vab = _get_vllm_attn_backend()
                        unlock_fn = getattr(_vab, "unlock_cudagraph_workspaces", None)
                        if callable(unlock_fn):
                            unlock_fn()
                    except Exception:  # noqa: BLE001
                        pass

            return _wrapped_cg

        if isinstance(raw_attr, classmethod):
            wrapped_desc: Any = classmethod(_make_cg_unlock_fn(raw_attr.__func__))
        elif isinstance(raw_attr, staticmethod):
            wrapped_desc = staticmethod(_make_cg_unlock_fn(raw_attr.__func__))
        elif callable(raw_attr):
            wrapped_desc = _make_cg_unlock_fn(raw_attr)
        else:
            continue

        try:
            setattr(cg_cls, cg_meth, wrapped_desc)
            cg_cls._mkv_cg_unlock_patched = True
        except Exception:  # noqa: BLE001
            pass

    # Also hook module-level `vllm.v1.worker.gpu.cudagraph_utils._teardown_profiling_state`
    # so P=16 aliased slabs are dropped BEFORE its own `gc.collect()`/`empty_cache()` (#422 P0-2).
    try:
        _cgu_mod = importlib.import_module("vllm.v1.worker.gpu.cudagraph_utils")
        _orig_td = getattr(_cgu_mod, "_teardown_profiling_state", None)
        if callable(_orig_td) and not getattr(_orig_td, "_mkv_td_patched", False):
            def _mkv_teardown_profiling_state(*td_args, **td_kwargs):
                _cleanup_cg_profiling_state(call_empty_cache=False)
                return _orig_td(*td_args, **td_kwargs)

            _mkv_teardown_profiling_state._mkv_td_patched = True  # type: ignore[attr-defined]
            _cgu_mod._teardown_profiling_state = _mkv_teardown_profiling_state
    except Exception:  # noqa: BLE001
        pass

    # Hook ExtensibleKVCache.commit & module-level extensible_kv_cache.extend_kv_cache
    # so P=16 aliased _mkv_anchor_dc_slab tracks committed blocks & narrows without changing
    # base GPU pointer (#444 P0-1).
    try:
        _ekv_mod = importlib.import_module("vllm.v1.worker.extensible_kv_cache")
        _ekv_cls = getattr(_ekv_mod, "ExtensibleKVCache", None)
        if _ekv_cls is not None and not _ekv_cls.__dict__.get("_mkv_ekv_patched", False):
            _orig_commit = getattr(_ekv_cls, "commit", None)
            if callable(_orig_commit):
                def _make_ekv_commit_wrap(_oc):
                    def _mkv_ekv_commit(self, *c_args, **c_kwargs):
                        res = _oc(self, *c_args, **c_kwargs)
                        committed = getattr(self, "num_committed_blocks", None)
                        if not isinstance(committed, int) or committed <= 0:
                            nb_arg = c_kwargs.get("num_blocks", c_args[0] if c_args else None)
                            committed = int(nb_arg) if isinstance(nb_arg, int) and nb_arg > 0 else None
                        try:
                            _vab = _get_vllm_attn_backend()
                            narrow_fn = getattr(_vab, "narrow_p16_aliased_anchor_dc_slabs", None)
                            if callable(narrow_fn):
                                narrow_fn(
                                    num_committed_blocks=committed,
                                    kv_caches=None,
                                    is_extensible=True,
                                )
                        except Exception:  # noqa: BLE001
                            pass
                        return res

                    return _mkv_ekv_commit

                _ekv_cls.commit = _make_ekv_commit_wrap(_orig_commit)
                _ekv_cls._mkv_ekv_patched = True

        _orig_ekv_ext = getattr(_ekv_mod, "extend_kv_cache", None)
        if callable(_orig_ekv_ext) and not getattr(_orig_ekv_ext, "_mkv_ekv_ext_patched", False):
            def _mkv_ekv_extend(runner, kv_cache_config, num_blocks, *e_args, **e_kwargs):
                res = _orig_ekv_ext(runner, kv_cache_config, num_blocks, *e_args, **e_kwargs)
                kv_caches_obj = (
                    getattr(runner, "kv_caches_by_layer", None)
                    or getattr(runner, "kv_caches", None)
                )
                try:
                    _vab = _get_vllm_attn_backend()
                    narrow_fn = getattr(_vab, "narrow_p16_aliased_anchor_dc_slabs", None)
                    if callable(narrow_fn):
                        narrow_fn(
                            num_committed_blocks=(
                                int(num_blocks)
                                if isinstance(num_blocks, int) and num_blocks > 0
                                else None
                            ),
                            kv_caches=kv_caches_obj,
                            is_extensible=True,
                        )
                except Exception:  # noqa: BLE001
                    pass
                return res

            _mkv_ekv_extend._mkv_ekv_ext_patched = True  # type: ignore[attr-defined]
            _ekv_mod.extend_kv_cache = _mkv_ekv_extend
            # Rebind by-value imports on gpu_worker / xpu_worker (#463 P1-1)
            for _gw_path in ("vllm.v1.worker.gpu_worker", "vllm.v1.worker.xpu_worker"):
                _gw_m = sys.modules.get(_gw_path)
                if _gw_m is not None and getattr(_gw_m, "extend_kv_cache", None) is _orig_ekv_ext:
                    try:
                        setattr(_gw_m, "extend_kv_cache", _mkv_ekv_extend)
                    except Exception:  # noqa: BLE001
                        pass
    except Exception:  # noqa: BLE001
        pass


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
    # Alias manifold_5b5b -> MANIFOLD_5B5B_FP16 for routing parity (#338 P1-6)
    if "manifold_5b5b_fp16" in registered_enums:
        registered_enums.setdefault("manifold_5b5b", registered_enums["manifold_5b5b_fp16"])

    if not registered_enums:
        return notes
    _install_enum_reduce_hook(enum_cls)
    notes.append("registered %d out-of-tree attention backends" % len(registered_enums))

    def _selector_supports_manifold(attn_selector_config: Any) -> bool:
        """True if `attn_selector_config` is compatible with GigaKV/ManifoldKV."""
        if getattr(attn_selector_config, "use_mla", False):
            return False
        if getattr(attn_selector_config, "is_diffusion", False) or getattr(
            attn_selector_config, "use_diffusion", False
        ):
            return False
        try:
            _vcm_sel = sys.modules.get("vllm.config")
            _get_vc_sel = getattr(_vcm_sel, "get_current_vllm_config", None) if _vcm_sel is not None else None
            _cur_vc_sel = _get_vc_sel() if callable(_get_vc_sel) else None
            if _cur_vc_sel is not None and (
                getattr(_cur_vc_sel, "diffusion_config", None) is not None
                or bool(getattr(getattr(_cur_vc_sel, "model_config", None), "is_diffusion", False))
            ):
                return False
        except Exception:  # noqa: BLE001
            pass
        if getattr(attn_selector_config, "use_mm_prefix", False):
            return False
        if getattr(attn_selector_config, "use_adaptive_verification", False):
            return False
        if getattr(attn_selector_config, "use_sparse", False) or getattr(
            attn_selector_config, "use_hisparse", False
        ):
            return False
        if getattr(attn_selector_config, "use_dcp", False) or getattr(
            attn_selector_config, "use_pcp", False
        ):
            return False
        if getattr(attn_selector_config, "use_rswa", False) or (
            getattr(attn_selector_config, "rswa_window", None) is not None
        ):
            return False
        if getattr(attn_selector_config, "use_batch_invariant", False):
            return False
        if getattr(attn_selector_config, "use_per_head_quant_scales", False):
            return False
        if getattr(attn_selector_config, "use_alibi_sqrt", False) or (
            getattr(attn_selector_config, "chunk_lookback", None) is not None
        ):
            return False
        if getattr(attn_selector_config, "use_chunked_local_attention", False):
            return False
        if getattr(attn_selector_config, "attention_chunk_size", None) is not None:
            return False
        lsc = getattr(attn_selector_config, "logits_soft_cap", None)
        if lsc is not None and float(lsc) > 0.0:
            return False
        if getattr(attn_selector_config, "alibi_slopes", None) is not None:
            return False
        if (
            getattr(attn_selector_config, "use_non_causal", False)
            or getattr(attn_selector_config, "is_causal", True) is False
        ) and (not _is_non_causal_native_enabled()):
            return False
        # Fail-closed scan of unknown `use_*` True booleans on future vLLM releases (#269 P0-2, #370 P0-2)
        _SAFE_USE_FLAGS = frozenset({
            "use_non_causal",
            "use_sinks",
            "use_output",
            "use_cuda_graph",
            "use_kv_connector",
        })
        if dataclasses.is_dataclass(attn_selector_config):
            cfg_attrs = {f.name: getattr(attn_selector_config, f.name) for f in dataclasses.fields(attn_selector_config)}
        elif hasattr(attn_selector_config, "_fields"):
            cfg_attrs = {fn: getattr(attn_selector_config, fn) for fn in getattr(attn_selector_config, "_fields", ())}
        elif hasattr(attn_selector_config, "__dict__"):
            cfg_attrs = vars(attn_selector_config)
        else:
            cfg_attrs = {}
        for attr_k, attr_v in cfg_attrs.items():
            if attr_k.startswith("use_") and attr_k not in _SAFE_USE_FLAGS and attr_v is True:
                return False
        dt = getattr(attn_selector_config, "dtype", None)
        if isinstance(dt, torch.dtype) and dt not in (torch.bfloat16, torch.float16):
            return False
        bs = getattr(attn_selector_config, "block_size", None)
        if isinstance(bs, int) and bs > 0 and (bs % 16) != 0:
            return False
        hs = getattr(attn_selector_config, "head_size", None)
        if isinstance(hs, int) and hs not in (64, 128, 256, 512):
            return False
        hs_v = getattr(
            attn_selector_config,
            "head_size_v",
            getattr(attn_selector_config, "v_head_dim", None),
        )
        if isinstance(hs_v, int) and isinstance(hs, int) and hs_v != hs:
            return False
        attn_type = getattr(attn_selector_config, "attn_type", None)
        if attn_type is not None:
            atype_u = str(getattr(attn_type, "value", attn_type)).upper()
            if "ENCODER" in atype_u or "CROSS" in atype_u:
                return False
        return True

    def _should_route_to_manifold(
        selected_backend: Any,
        kv_dtype: Any,
        attn_selector_config: Any,
    ) -> bool:
        """True when a `giga_*`/`manifold_*` KV dtype should route to its ManifoldAttentionBackend.

        Routes when `selected_backend is None` OR when vLLM pre-selected a standard
        attention backend (`TRITON_ATTN`, `ROCM_ATTN`, `ROCM_AITER_FA`,
        `ROCM_AITER_UNIFIED_ATTN`, `FLASH_ATTN`, `FLASHINFER`, `FLEX_ATTENTION`, or
        any non-MLA/non-DIFFKV/non-SPARSE backend whose `supports_kv_cache_dtype(kv_dtype)`
        is False, #264 P2-1 & #269 P0-2).
        """
        if kv_dtype not in registered_enums:
            return False
        if not _selector_supports_manifold(attn_selector_config):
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
        # Never override specialized incompatible backends (MLA, DIFFKV, SPARSE)
        if any(tok in bname_u for tok in ("MLA", "DIFFKV", "SPARSE")):
            return False
        short_bname = bname_u.rsplit(".", 1)[-1]
        if short_bname in (
            "TRITON_ATTN",
            "ROCM_ATTN",
            "ROCM_AITER_FA",
            "ROCM_AITER_UNIFIED_ATTN",
        ):
            _LOG.info(
                "ManifoldKV: overriding pre-selected %s backend with %s for kv_cache_dtype=%s",
                short_bname,
                registered_enums[kv_dtype],
                kv_dtype,
            )
            return True
        get_cls = getattr(selected_backend, "get_class", None)
        if callable(get_cls):
            try:
                bcls = get_cls()
                supp_fn = getattr(bcls, "supports_kv_cache_dtype", None)
                if callable(supp_fn) and not supp_fn(kv_dtype):
                    _LOG.info(
                        "ManifoldKV: overriding %s (does not support %s) with %s",
                        short_bname,
                        kv_dtype,
                        registered_enums[kv_dtype],
                    )
                    return True
            except Exception:  # noqa: BLE001
                pass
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
        # NamedTuple (real vLLM AttentionSelectorConfig) uses _replace() (#370 P0-2)
        replace_nt = getattr(attn_selector_config, "_replace", None)
        if callable(replace_nt):
            try:
                return replace_nt(kv_cache_dtype="auto")
            except Exception:  # noqa: BLE001
                pass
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

    def _patch_standard_platform_cls(plat_cls: Any) -> bool:
        if plat_cls is None or plat_cls.__dict__.get("_mkv_plugin_patched", False):
            return False
        orig_meth = getattr(plat_cls, "get_attn_backend_cls", None)
        if orig_meth is None:
            return False
        orig_get = getattr(orig_meth, "__func__", orig_meth)

        def _make_plat_get(_orig):
            @classmethod  # type: ignore[misc]
            def _mkv_plat_get_attn_backend_cls(
                cls, selected_backend, attn_selector_config, *args, **kwargs
            ):
                kv_dtype = getattr(attn_selector_config, "kv_cache_dtype", None)
                if _should_route_to_manifold(
                    selected_backend, kv_dtype, attn_selector_config
                ):
                    selected_backend = registered_enums[kv_dtype]
                elif kv_dtype in registered_enums:
                    if selected_backend in registered_enums.values():
                        if not _selector_supports_manifold(attn_selector_config):
                            selected_backend = None
                            attn_selector_config = _fallback_selector_config(
                                attn_selector_config, kv_dtype
                            )
                    else:
                        attn_selector_config = _fallback_selector_config(
                            attn_selector_config, kv_dtype
                        )
                elif selected_backend in registered_enums.values():
                    # Explicit --attention-backend GIGA_*/MANIFOLD_* on a non-compressed
                    # layer ("auto"/"fp8" skip layer, VLM encoder, draft, or downgraded layer):
                    # clear selected_backend so upstream selects a valid backend (#486 P1-2).
                    selected_backend = None
                return _orig(
                    cls, selected_backend, attn_selector_config, *args, **kwargs
                )

            return _mkv_plat_get_attn_backend_cls

        plat_cls.get_attn_backend_cls = _make_plat_get(orig_get)
        plat_cls._mkv_plugin_patched = True
        notes.append("hooked %s" % plat_cls.__name__)
        return True

    # 1. Stateless platform detection (NEVER calls torch.cuda.is_available() /
    # torch.xpu.is_available() in Process 0 before forkserver/Ray fork, #213 P1-1 & #214 P0-6).
    is_rocm = getattr(torch.version, "hip", None) is not None
    cur_plat_obj = None
    if "vllm.platforms" in sys.modules:
        try:
            cur_plat_obj = getattr(sys.modules["vllm.platforms"], "current_platform", None)
        except Exception:  # noqa: BLE001
            cur_plat_obj = None
    plat_is_cuda = bool(
        cur_plat_obj is not None
        and callable(getattr(cur_plat_obj, "is_cuda", None))
        and cur_plat_obj.is_cuda()
    )
    plat_is_rocm = bool(
        cur_plat_obj is not None
        and callable(getattr(cur_plat_obj, "is_rocm", None))
        and cur_plat_obj.is_rocm()
    )
    plat_is_xpu = bool(
        cur_plat_obj is not None
        and callable(getattr(cur_plat_obj, "is_xpu", None))
        and cur_plat_obj.is_xpu()
    )
    want_cuda = (
        ("vllm.platforms.cuda" in sys.modules)
        or plat_is_cuda
        or (bool(getattr(torch.version, "cuda", None)) and not is_rocm)
    )
    if want_cuda:
        try:
            cuda_mod = importlib.import_module("vllm.platforms.cuda")
            cuda_targets: List[Any] = []
            for cname in ("CudaPlatformBase", "CudaPlatform"):
                cobj = getattr(cuda_mod, cname, None)
                if (
                    cobj is not None
                    and "get_attn_backend_cls" in cobj.__dict__
                    and not cobj.__dict__.get("_mkv_plugin_patched", False)
                ):
                    cuda_targets.append(cobj)
            if not cuda_targets:
                cobj = getattr(cuda_mod, "CudaPlatformBase", None) or getattr(
                    cuda_mod, "CudaPlatform", None
                )
                if cobj is not None and not cobj.__dict__.get("_mkv_plugin_patched", False):
                    cuda_targets.append(cobj)
            for cuda_cls in cuda_targets:
                _patch_standard_platform_cls(cuda_cls)
        except Exception:  # noqa: BLE001
            pass

    # 1b. AMD ROCm platform backend routing when ROCm is active or loaded.
    if "vllm.platforms.rocm" in sys.modules or is_rocm or plat_is_rocm:
        try:
            rocm_mod = importlib.import_module("vllm.platforms.rocm")
            rocm_targets: List[Any] = []
            for cname in ("RocmPlatformBase", "RocmPlatform"):
                cobj = getattr(rocm_mod, cname, None)
                if (
                    cobj is not None
                    and "get_attn_backend_cls" in cobj.__dict__
                    and not cobj.__dict__.get("_mkv_plugin_patched", False)
                ):
                    rocm_targets.append(cobj)
            if not rocm_targets:
                cobj = getattr(rocm_mod, "RocmPlatformBase", None) or getattr(
                    rocm_mod, "RocmPlatform", None
                )
                if cobj is not None and not cobj.__dict__.get("_mkv_plugin_patched", False):
                    rocm_targets.append(cobj)
            for rocm_cls in rocm_targets:
                _patch_standard_platform_cls(rocm_cls)
        except Exception:  # noqa: BLE001
            pass

    # 2. Intel XPU platform backend routing & GDN block-size reconciliation.
    # Never unconditionally import `vllm.platforms.xpu` on CUDA hosts.
    if "vllm.platforms.xpu" in sys.modules or plat_is_xpu:
        # Work around Intel Battlemage IGC EmitPass::emitInsert SIGFPE on <N x i1>
        # vectorized selects before Level-Zero builds the first Triton module.
        os.environ.setdefault("IGC_VectorizerAllowSelect", "0")
        try:
            xpu_mod = importlib.import_module("vllm.platforms.xpu")
            xpu_targets: List[Any] = []
            for cname in ("XPUPlatformBase", "XPUPlatform"):
                cobj = getattr(xpu_mod, cname, None)
                if (
                    cobj is not None
                    and "get_attn_backend_cls" in cobj.__dict__
                    and not cobj.__dict__.get("_mkv_plugin_patched", False)
                ):
                    xpu_targets.append(cobj)
            if not xpu_targets:
                cobj = getattr(xpu_mod, "XPUPlatformBase", None) or getattr(
                    xpu_mod, "XPUPlatform", None
                )
                if cobj is not None and not cobj.__dict__.get("_mkv_plugin_patched", False):
                    xpu_targets.append(cobj)

            def _validate_xpu_manifold_config(
                kv_dtype: str, attn_selector_config: Any
            ) -> bool:
                try:
                    from gigakv.vllm_attn_backend import MANIFOLD_BACKEND_CLASSES

                    bcls = MANIFOLD_BACKEND_CLASSES.get(kv_dtype)
                    val_fn = (
                        getattr(bcls, "validate_configuration", None)
                        if bcls is not None
                        else None
                    )
                    if callable(val_fn):
                        sig = inspect.signature(val_fn)
                        params = [
                            p
                            for p in sig.parameters.values()
                            if p.kind
                            in (
                                inspect.Parameter.POSITIONAL_ONLY,
                                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                                inspect.Parameter.KEYWORD_ONLY,
                            )
                        ]
                        res: Any = None
                        if len(params) == 1 and params[0].name in (
                            "attn_selector_config",
                            "selector_config",
                            "config",
                            "cfg",
                        ):
                            res = val_fn(attn_selector_config)
                        else:
                            kw: Dict[str, Any] = {}
                            _MISSING = object()
                            can_call = True
                            for p in params:
                                attr_val = getattr(
                                    attn_selector_config, p.name, _MISSING
                                )
                                if attr_val is _MISSING and p.name == "device_capability":
                                    attr_val = None
                                if attr_val is _MISSING and p.name == "has_sliding_window":
                                    sw = getattr(
                                        attn_selector_config, "sliding_window", None
                                    )
                                    attr_val = bool(sw is not None and int(sw) > 0)
                                if attr_val is _MISSING and p.name == "has_sink":
                                    attr_val = bool(
                                        getattr(attn_selector_config, "use_sinks", False)
                                    )
                                if attr_val is not _MISSING:
                                    kw[p.name] = attr_val
                                elif p.default is inspect.Parameter.empty:
                                    can_call = False
                                    break
                            if can_call and kw:
                                res = val_fn(**kw)
                        if res is False:
                            return False
                        if isinstance(res, (list, tuple)) and len(res) > 0:
                            return False
                except ValueError:
                    return False
                except Exception:  # noqa: BLE001
                    pass
                return True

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
                            if _validate_xpu_manifold_config(kv_dtype, attn_selector_config):
                                return registered_enums[kv_dtype].get_path()
                            selected_backend = None
                            attn_selector_config = _fallback_selector_config(
                                attn_selector_config, kv_dtype
                            )
                            return _orig(
                                cls, selected_backend, attn_selector_config, *args, **kwargs
                            )
                        if (
                            selected_backend in registered_enums.values()
                            and kv_dtype in registered_enums
                            and selected_backend == registered_enums[kv_dtype]
                            and _selector_supports_manifold(attn_selector_config)
                            and _validate_xpu_manifold_config(kv_dtype, attn_selector_config)
                        ):
                            return selected_backend.get_path()
                        if kv_dtype in registered_enums:
                            if selected_backend in registered_enums.values():
                                selected_backend = None
                            attn_selector_config = _fallback_selector_config(
                                attn_selector_config, kv_dtype
                            )
                        elif selected_backend in registered_enums.values():
                            selected_backend = None
                        return _orig(
                            cls, selected_backend, attn_selector_config, *args, **kwargs
                        )
                    return _mkv_xpu_get_attn_backend_cls

                xpu_cls.get_attn_backend_cls = _make_xpu_get(orig_xpu_get)
                xpu_cls._mkv_plugin_patched = True
                notes.append("hooked %s" % xpu_cls.__name__)

            # Hook XPUPlatform.update_block_size_for_backend to reconcile GDN 16->64 rounding
            xpu_plat_cls = getattr(xpu_mod, "XPUPlatform", None)
            if (
                xpu_plat_cls is not None
                and hasattr(xpu_plat_cls, "update_block_size_for_backend")
                and not getattr(xpu_plat_cls, "_mkv_xpu_gdn_patched", False)
            ):
                orig_xpu_upd = getattr(
                    xpu_plat_cls.update_block_size_for_backend,
                    "__func__",
                    xpu_plat_cls.update_block_size_for_backend,
                )

                @classmethod  # type: ignore[misc]
                def _mkv_xpu_update_block_size(cls, vllm_config, *args, **kwargs):
                    res = orig_xpu_upd(cls, vllm_config, *args, **kwargs)
                    _reconcile_xpu_gdn_block_size(vllm_config)
                    return res

                xpu_plat_cls.update_block_size_for_backend = _mkv_xpu_update_block_size
                xpu_plat_cls._mkv_xpu_gdn_patched = True
                notes.append("hooked XPUPlatform.update_block_size_for_backend")
        except Exception:  # noqa: BLE001
            pass

    # 2b. Custom / third-party platform plugins (`vllm.platforms.current_platform`)
    if "vllm.platforms" in sys.modules:
        try:
            plats_mod = sys.modules["vllm.platforms"]
            cur_plat = getattr(plats_mod, "current_platform", None)
            if cur_plat is not None:
                _patch_standard_platform_cls(type(cur_plat))
        except Exception:  # noqa: BLE001
            pass

    # Install metadata-builder dtype isolation, non-causal drafter hooks, and
    # Attention-layer universal fallback eagerly. Worker lifecycle & block COW/zero
    # hooks stay lazy in `_mkv_load_model` so Process 0 never imports gpu/xpu_worker (#274 P0-3).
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
                            vllm_config, cache_dtype, mkv_cls, is_mamba_hybrid=True
                        )
                        # Always enforce MultipleOf(64) on hybrid models via proxy
                        # get_supported_kernel_block_sizes so vLLM never rounds back to
                        # MultipleOf(16) (80/96/112, #279 P0-5 & #338 P1-3).
                        backend_cls = _make_fixed_page_backend_proxy(
                            mkv_cls,
                            eff_a1 if (eff_a1 is not None and eff_a1 > 0) else None,
                            kernel_block_multiple=64,
                        )
                    # Align hybrid block_size up to MultipleOf(64) (>= 64) to avoid
                    # dc_subblock_size dropping to 16/32 (+5..33% bloat, #279 P0-5)
                    cache_cfg = getattr(vllm_config, "cache_config", None)
                    if cache_cfg is not None:
                        cur_bs = int(getattr(cache_cfg, "block_size", 0) or 0)
                        if 0 < cur_bs < 64 or (cur_bs > 64 and (cur_bs % 64) != 0):
                            lifted_bs = ((cur_bs + 63) // 64) * 64
                            cache_cfg.block_size = lifted_bs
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
                # Ensure get_current_vllm_config() is bound inside _align_hybrid_block_size (#210 P1-1)
                _vc_ctx = contextlib.nullcontext()
                try:
                    _vcm = importlib.import_module("vllm.config.vllm")
                    _setter = getattr(_vcm, "set_current_vllm_config", None)
                    if callable(_setter):
                        _vc_ctx = _setter(vllm_config)
                except Exception:  # noqa: BLE001
                    pass
                with _vc_ctx:
                    res = orig_align_hybrid(cls, vllm_config, backend_cls)
                _reconcile_xpu_gdn_block_size(vllm_config)
                return res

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
                cache_cfg = getattr(vllm_config, "cache_config", None)
                cache_dtype = getattr(cache_cfg, "cache_dtype", "") if cache_cfg is not None else ""
                if (
                    isinstance(cache_dtype, str)
                    and cache_dtype in _ALL_BACKEND_ENUM_MAP
                    and not getattr(vllm_config.model_config, "use_mla", False)
                ):
                    from gigakv.vllm_attn_backend import MANIFOLD_BACKEND_CLASSES

                    mkv_cls = MANIFOLD_BACKEND_CLASSES.get(cache_dtype)
                    if mkv_cls is not None:
                        skip_layers = getattr(cache_cfg, "kv_cache_dtype_skip_layers", None)
                        raw_p16_env = os.environ.get("VLLM_MANIFOLD_ANCHOR_PAGE_16", "").strip().lower()
                        explicit_p16_off = raw_p16_env in ("0", "false", "no", "off")
                        try:
                            from gigakv.vllm_ops import is_anchor_page_16_enabled
                            p16_active = bool(is_anchor_page_16_enabled())
                        except Exception:  # noqa: BLE001
                            p16_active = raw_p16_env in ("1", "true", "yes", "on")
                        cur_bs = int(getattr(cache_cfg, "block_size", 0) or 0)
                        if bool(skip_layers) and (p16_active or (cur_bs == 16 and not explicit_p16_off)):
                            # Against BF16/FP16 skip layers with P=16 enabled (env or auto block_size=16),
                            # lift cache_cfg.block_size to >= 64 and proxy customize_spec(block_size=1)
                            # to B=64 inline-DC bytes while keeping get_supported_kernel_block_sizes ->
                            # [MultipleOf(16)] so required_page/mamba_page_size_padded never blow up 4x (#444 P1-3, #463 P1-2).
                            if cache_cfg is not None and cur_bs < 64:
                                try:
                                    cache_cfg.block_size = 64
                                except Exception:  # noqa: BLE001
                                    pass

                            class _HeteroB64InlineDCProxy(mkv_cls):  # type: ignore[misc, valid-type]
                                @classmethod
                                def get_supported_kernel_block_sizes(
                                    cls, kv_cache_spec: Any = None
                                ) -> List[Any]:
                                    try:
                                        from vllm.v1.attention.backend import MultipleOf

                                        return [MultipleOf(16)]
                                    except Exception:  # noqa: BLE001
                                        return [types.SimpleNamespace(base=16)]

                                @classmethod
                                def customize_spec(cls, spec: Any) -> Any:
                                    spec_dt = getattr(spec, "dtype", None)
                                    if spec_dt is not None and spec_dt != torch.uint8:
                                        return spec
                                    qmode = getattr(spec, "kv_quant_mode", None)
                                    if (
                                        qmode is not None
                                        and str(getattr(qmode, "name", qmode)).upper() == "NONE"
                                    ):
                                        return spec
                                    bs = max(1, int(getattr(spec, "block_size", 1) or 1))
                                    if bs == 1 and dataclasses.is_dataclass(spec):
                                        b64_res = mkv_cls.customize_spec(
                                            dataclasses.replace(spec, block_size=64)
                                        )
                                        ss_b64 = getattr(b64_res, "state_content_bytes", None)
                                        if ss_b64 is not None:
                                            fnames = {f.name for f in dataclasses.fields(spec)}
                                            upd: Dict[str, Any] = {
                                                "state_content_bytes": int(ss_b64)
                                            }
                                            if "page_size_padded" in fnames:
                                                upd["page_size_padded"] = None
                                            return dataclasses.replace(spec, **upd)
                                    return mkv_cls.customize_spec(spec)

                            backend_cls = _HeteroB64InlineDCProxy
                        else:
                            # Pass real unproxied mkv_cls so upstream _align_heterogeneous_kv_block_size
                            # sees the true compressed primary_page (never spoofed to BF16/LCM, #370 P0-3).
                            backend_cls = mkv_cls
                _vc_ctx = contextlib.nullcontext()
                try:
                    _vcm = importlib.import_module("vllm.config.vllm")
                    _setter = getattr(_vcm, "set_current_vllm_config", None)
                    if callable(_setter):
                        _vc_ctx = _setter(vllm_config)
                except Exception:  # noqa: BLE001
                    pass
                with _vc_ctx:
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
    _SHARED_IPC_LOADERS = frozenset(
        {"IpcModelLoader", "IpcWeightCacheLoader", "PeerModelLoader", "load_peer_model"}
    )
    _LOAD_MODEL_LOCAL = threading.local()
    _RV_WEIGHT_TOKENS = (
        "v_proj",
        "qkv_proj",
        "o_proj",
        "c_attn",
        "c_proj",
        "out_proj",
        "query_key_value",
        ".dense.",
        "_dense.",
        ".wo.",
        ".wv.",
        "_wo.",
        "_wv.",
    )

    def _run_post_load_gigakv(
        model: Any,
        vllm_config: Any,
        model_config: Any,
        *,
        loader_obj: Any = None,
        loader_cls_name: str = "",
    ) -> Any:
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
        if not is_mkv_active:
            return model

        from gigakv.vllm_ops import (
            _detect_hybrid_attention_model,
            absorb_value_rotation_into_model as _absorb_rv,
            attach_manifold_dual_band_carriers,
            attach_manifold_qk_norm_weights,
            is_anchor_page_16_enabled,
            is_auto_absorb_rv_enabled,
            is_dual_band_dc_enabled,
            should_skip_layer0_keys,
        )

        has_lora = getattr(vllm_config, "lora_config", None) is not None
        _env_pre_absorbed = (
            os.environ.get("GIGAKV_ABSORBED_RV", "").strip().lower() in ("1", "true", "yes", "on")
            or os.environ.get("MANIFOLD_KV_ABSORBED_RV", "").strip().lower() in ("1", "true", "yes", "on")
        )
        if has_lora and (getattr(model, "absorbed_manifold_rv", False) or _env_pre_absorbed):
            raise ValueError(
                "GigaKV: pre-absorbed R_v checkpoint (model.absorbed_manifold_rv=True or "
                "GIGAKV_ABSORBED_RV=1) is incompatible with --enable-lora (LoRA delta outputs "
                "are unrotated). Load an unabsorbed checkpoint when LoRA is enabled."
            )

        kv_xfer_cfg = getattr(vllm_config, "kv_transfer_config", None)
        has_kv_transfer = kv_xfer_cfg is not None
        if has_kv_transfer:
            conn_name = str(getattr(kv_xfer_cfg, "kv_connector", "") or "")
            if conn_name and any(
                tok in conn_name.lower() for tok in ("mooncake", "lmcache", "p2pnccl")
            ):
                _LOG.warning(
                    "GigaKV: kv_connector=%r may not validate GigaKV wire-format metadata; "
                    "ensure prefill & decode workers share identical gigakv_wire_fingerprint().",
                    conn_name,
                )
            if is_anchor_page_16_enabled():
                _LOG.warning(
                    "GigaKV: kv_transfer_config (PD-disaggregation) detected with "
                    "VLLM_MANIFOLD_ANCHOR_PAGE_16=1; P=16 tail-aliased anchor_dc_slab is "
                    "not transferred per block by KVConnector. Disabling sidecar tails/Case-B "
                    "and flagging kv_transfer_active so backend falls back to self-contained B=64."
                )
            eff_dt = (
                cache_dtype
                if isinstance(cache_dtype, str) and cache_dtype in PRESETS
                else ""
            )
            if eff_dt and (PRESETS[eff_dt].k_bits <= 2 or PRESETS[eff_dt].v_bits <= 2):
                _LOG.warning(
                    "GigaKV: kv_transfer_config active with %s (<=2-bit); exact sink "
                    "sidecar buffers are not transferred by KVConnector to decode workers.",
                    eff_dt,
                )

        # Scope post-load attachment & absorption to language model on VLMs (#269 P1-3)
        get_lm = getattr(model, "get_language_model", None)
        target_model = get_lm() if callable(get_lm) else model
        if target_model is None:
            target_model = model

        non_mkv_preexisting: Dict[int, set[str]] = {}
        non_mkv_attns: List[Any] = []
        for _, mod in target_model.named_modules():
            for attn in _iter_child_attns(mod):
                if not _is_manifold_attn_module(attn):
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

        n_qk = attach_manifold_qk_norm_weights(target_model)
        n_db = attach_manifold_dual_band_carriers(
            target_model,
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

        is_hybrid = _detect_hybrid_attention_model(target_model)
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
        m_cls_l = type(model).__name__.lower()
        spec_cfg = getattr(vllm_config, "speculative_config", None)
        target_mc = getattr(vllm_config, "model_config", None)
        draft_mc = (
            getattr(spec_cfg, "draft_model_config", None)
            if spec_cfg is not None
            else None
        )
        is_spec_draft = (
            (
                spec_cfg is not None
                and (
                    (draft_mc is not None and model_config is draft_mc)
                    or (target_mc is not None and model_config is not target_mc)
                )
            )
            or hasattr(model, "precompute_and_store_context_kv")
            or hasattr(model, "dspark_layers")
            or any(
                tok in m_cls_l
                for tok in (
                    "dflash",
                    "dspark",
                    "dspine",
                    "xpress",
                    "lilicorr",
                    "dfly",
                    "speculator",
                    "assistant",
                    "eagle",
                    "medusa",
                    "mtp",
                    "draft",
                )
            )
        )
        if is_spec_draft:
            try:
                model._mkv_is_spec_draft = True
            except Exception:  # noqa: BLE001
                pass
        loader_type_name = type(loader_obj).__name__ if loader_obj is not None else ""
        ext_mem_bytes = 0
        if loader_obj is not None:
            get_ext = getattr(loader_obj, "get_external_weight_memory", None)
            if callable(get_ext):
                try:
                    ext_mem_bytes = int(get_ext(vllm_config) or 0)
                except Exception:  # noqa: BLE001
                    ext_mem_bytes = 0
        is_shared_ipc_loader = (
            loader_cls_name in _SHARED_IPC_LOADERS
            or loader_type_name in _SHARED_IPC_LOADERS
            or ext_mem_bytes > 0
        )
        is_tensorizer_loader = (
            loader_cls_name == "TensorizerLoader"
            or loader_type_name == "TensorizerLoader"
        )
        allow_preabs_tensorizer = os.environ.get(
            "VLLM_MANIFOLD_ALLOW_PREABSORBED_TENSORIZER", ""
        ).strip().lower() in ("1", "true", "yes", "on")
        if is_tensorizer_loader and not allow_preabs_tensorizer:
            _LOG.info(
                "GigaKV: skipping in-place R_v absorption on TensorizerLoader to avoid "
                "double-rotating pre-serialized weights (set VLLM_MANIFOLD_ALLOW_PREABSORBED_TENSORIZER=1 to override)."
            )
        can_absorb_rv = (
            is_auto_absorb_rv_enabled()
            and not has_lora
            and not is_spec_draft
            and not is_shared_ipc_loader
            and not (is_tensorizer_loader and not allow_preabs_tensorizer)
            and not getattr(model, "absorbed_manifold_rv", False)
        )
        if can_absorb_rv:
            # Skip absorption on modules with mixed Manifold/non-Manifold ModuleList attns (#284 P0-1),
            # and enforce require_manifold_attn=True on real vLLM models exposing `.impl` (#397 P1-2).
            req_mkv_init = _model_has_attn_impl(target_model)
            try:
                _init_abs_params = inspect.signature(_absorb_rv).parameters
            except (ValueError, TypeError):
                _init_abs_params = {}
            if "require_manifold_attn" in _init_abs_params:
                n_rv_absorbed = _absorb_rv(target_model, require_manifold_attn=req_mkv_init)
            else:
                n_rv_absorbed = _absorb_rv(target_model)
            if target_model is not model and getattr(target_model, "absorbed_manifold_rv", False):
                try:
                    model.absorbed_manifold_rv = True
                except Exception:  # noqa: BLE001
                    pass
            if n_rv_absorbed > 0:
                # Persistent marker never cleared by _mkv_invalidating_load_weights so
                # reload_weights() -> on_target_weights_replaced() always re-absorbs
                # even after load_weights() clears absorbed_manifold_rv (#340 P0-1, #345).
                try:
                    model._mkv_rv_absorbed_ever = True
                except Exception:  # noqa: BLE001
                    pass
                if target_model is not model:
                    try:
                        target_model._mkv_rv_absorbed_ever = True
                    except Exception:  # noqa: BLE001
                        pass
                for _, m_sub in target_model.named_modules():
                    if getattr(m_sub, "_mkv_absorbed_rv", None) is True:
                        try:
                            m_sub._mkv_rv_absorbed_ever = True
                        except Exception:  # noqa: BLE001
                            pass
                _LOG.info(
                    "GigaKV plugin absorbed R_v into %d unquantized attention layer(s).",
                    n_rv_absorbed,
                )
                # Invalidate _mkv_absorbed_rv if RLHF / sleep-wake reloads raw weights.
                # Uses weakref.ref(model) + unbound orig_func so model is NEVER pinned
                # in a strong reference cycle (#261 P0-1) and selectively invalidates
                # only layers whose V/O weights were reloaded (#274 P0-2).
                orig_lw = getattr(model, "load_weights", None)
                if callable(orig_lw) and not getattr(
                    model, "_mkv_load_weights_wrapped", False
                ):
                    orig_func = getattr(orig_lw, "__func__", orig_lw)
                    is_bound_method = getattr(orig_lw, "__self__", None) is model
                    model_ref = weakref.ref(model)

                    def _mkv_invalidating_load_weights(*lw_args, **lw_kwargs):
                        mdl = model_ref()
                        if mdl is None:
                            raise RuntimeError(
                                "GigaKV: load_weights called on garbage-collected model"
                            )
                        lw_res = (
                            orig_func(mdl, *lw_args, **lw_kwargs)
                            if is_bound_method
                            else orig_func(*lw_args, **lw_kwargs)
                        )
                        reloaded_names: Optional[List[str]] = None
                        if isinstance(lw_res, (set, frozenset, list, tuple)) and len(lw_res) > 0:
                            if all(isinstance(x, str) for x in lw_res):
                                reloaded_names = list(lw_res)

                        if reloaded_names is None:
                            try:
                                mdl.absorbed_manifold_rv = False
                                mdl._mkv_last_load_weights_partial = False
                            except Exception:  # noqa: BLE001
                                pass
                            for _, m_sub in mdl.named_modules():
                                if getattr(m_sub, "_mkv_absorbed_rv", None) is True:
                                    m_sub._mkv_absorbed_rv = False
                                for a_sub in _iter_child_attns(m_sub):
                                    if _is_manifold_attn_module(a_sub):
                                        a_sub._mkv_absorbed_rv = False
                        else:
                            try:
                                mdl._mkv_last_load_weights_partial = True
                            except Exception:  # noqa: BLE001
                                pass
                            any_invalidated = False
                            for m_name, m_sub in mdl.named_modules():
                                child_attns = _iter_child_attns(m_sub)
                                has_abs = (
                                    getattr(m_sub, "_mkv_absorbed_rv", None) is True
                                    or any(getattr(a_sub, "_mkv_absorbed_rv", None) is True for a_sub in child_attns)
                                )
                                if not has_abs:
                                    continue
                                prefix = (m_name + ".") if m_name else ""
                                hit = False
                                for wname in reloaded_names:
                                    if prefix and not wname.startswith(prefix):
                                        continue
                                    tail = wname[len(prefix):] if prefix else wname
                                    tail_l = "." + tail.lower() + "."
                                    if any(tok in tail_l for tok in _RV_WEIGHT_TOKENS):
                                        hit = True
                                        break
                                if hit:
                                    any_invalidated = True
                                    if getattr(m_sub, "_mkv_absorbed_rv", None) is True:
                                        m_sub._mkv_absorbed_rv = False
                                    for a_sub in child_attns:
                                        if _is_manifold_attn_module(a_sub):
                                            a_sub._mkv_absorbed_rv = False
                            if any_invalidated:
                                try:
                                    mdl.absorbed_manifold_rv = False
                                except Exception:  # noqa: BLE001
                                    pass
                        return lw_res

                    try:
                        model.load_weights = _mkv_invalidating_load_weights
                        model._mkv_load_weights_wrapped = True
                    except Exception:  # noqa: BLE001
                        pass
            else:
                _LOG.info(
                    "GigaKV: R_v absorption enabled but 0 attention layers were eligible "
                    "(quantized weights, output gates, or unsupported topology); using online R_v."
                )

        for mod_name, mod in target_model.named_modules():
            child_attns = _iter_child_attns(mod)
            if not child_attns:
                continue
            all_children_mkv = all(_is_manifold_attn_module(a) for a in child_attns)
            for attn in child_attns:
                if not _is_manifold_attn_module(attn):
                    continue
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
                if (
                    has_lora
                    or is_spec_draft
                    or is_shared_ipc_loader
                    or (is_tensorizer_loader and not allow_preabs_tensorizer)
                    or is_kv_share_attn
                    or not all_children_mkv
                ):
                    attn._mkv_absorbed_rv = False
                elif mod_flag is not None:
                    attn._mkv_absorbed_rv = bool(mod_flag)
                if has_kv_transfer:
                    attn._mkv_kv_transfer_active = True
                    attn._mkv_disable_case_b_dual_band = True
                if should_skip_layer0_keys(
                    layer_name=mod_name,
                    is_hybrid=is_hybrid,
                    attn_block_size=blk_sz,
                    has_separate_page_groups=sep_grp,
                ):
                    attn._mkv_skip_l0_keys = True
                # Propagate parent-level QK-norm / Dual-Band attachments to ModuleList children (#284 P0-1, #369 P1-4)
                if len(child_attns) > 1:
                    for _p_attr in ("_mkv_qk_norm", "_mkv_qk_norm_neox", "_mkv_qk_norm_rope_layout", "_mkv_rope_params", "_mkv_dual_band_carrier", "_mkv_dual_band_source"):
                        if not hasattr(attn, _p_attr) and hasattr(mod, _p_attr):
                            setattr(attn, _p_attr, getattr(mod, _p_attr))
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

    _CUSTOM_SPARSE_ARCH_TOKENS: Tuple[str, ...] = (
        "deepseek_v4",
        "deepseek_v41",
        "kimi_k3",
        "minimax_m3",
        "qwen4_exp",
        "step5",
        "inkling",
        "inkling2",
        "flint",
    )

    def _is_direct_attn_base_unsup_model(mc: Any, vc: Any = None) -> bool:
        if vc is not None and getattr(vc, "diffusion_config", None) is not None:
            return True
        if mc is None:
            return False
        if bool(getattr(mc, "use_mla", False)) or bool(getattr(mc, "is_diffusion", False)):
            return True
        hf = getattr(mc, "hf_config", None)
        if hf is None:
            return False
        mtype = str(getattr(hf, "model_type", "") or "").lower().replace("-", "_")
        archs = [str(a).lower().replace("-", "_") for a in (getattr(hf, "architectures", None) or ())]
        if any(tok in mtype for tok in _CUSTOM_SPARSE_ARCH_TOKENS):
            return True
        return any(any(tok in a for tok in _CUSTOM_SPARSE_ARCH_TOKENS) for a in archs)

    def _wrap_load_model(orig_fn, loader_cls_name: str = ""):
        def _mkv_load_model(self, vllm_config, model_config, *args, **kwargs):
            cache_cfg = getattr(vllm_config, "cache_config", None)
            cache_dtype = getattr(cache_cfg, "cache_dtype", "") if cache_cfg is not None else ""
            spec_kv_dtype = getattr(
                getattr(vllm_config, "speculative_config", None), "kv_cache_dtype", ""
            )
            is_mkv_active = (
                isinstance(cache_dtype, str) and cache_dtype.startswith(DTYPE_PREFIXES)
            ) or (
                isinstance(spec_kv_dtype, str) and spec_kv_dtype.startswith(DTYPE_PREFIXES)
            )
            eff_vc = vllm_config
            if (
                is_mkv_active
                and cache_cfg is not None
                and isinstance(cache_dtype, str)
                and cache_dtype.startswith(DTYPE_PREFIXES)
                and (
                    _is_direct_attn_base_unsup_model(model_config, vllm_config)
                    or _is_direct_attn_base_unsup_model(getattr(vllm_config, "model_config", None), vllm_config)
                )
            ):
                target_mc_pre = getattr(vllm_config, "model_config", None)
                if model_config is target_mc_pre or target_mc_pre is None:
                    # Target model itself is MLA / custom-sparse (e.g. Inkling FA4):
                    # mutate live cache_config.cache_dtype in-place so post-load JIT
                    # warmup hooks do not resolve "giga_*" -> torch.uint8 (#397 P1-3).
                    try:
                        cache_cfg.cache_dtype = "auto"
                    except Exception:  # noqa: BLE001
                        eff_vc = copy.copy(vllm_config)
                        cc_copy = copy.copy(cache_cfg)
                        cc_copy.cache_dtype = "auto"
                        eff_vc.cache_config = cc_copy
                else:
                    # Separate draft model_config: downgrade only a shallow copy so
                    # the target model retains GigaKV cache_dtype.
                    eff_vc = copy.copy(vllm_config)
                    cc_copy = copy.copy(cache_cfg)
                    cc_copy.cache_dtype = "auto"
                    eff_vc.cache_config = cc_copy
                _LOG.warning(
                    "GigaKV: pre-downgrading cache_dtype=%r -> 'auto' before model load for "
                    "MLA / custom-sparse AttentionLayerBase model (#270 P0-2, #397 P1-3).",
                    cache_dtype,
                )
            depth = int(getattr(_LOAD_MODEL_LOCAL, "depth", 0))
            _LOAD_MODEL_LOCAL.depth = depth + 1
            try:
                if depth == 0 and is_mkv_active:
                    # Install worker-only lazy hooks strictly BEFORE model instantiation
                    # so Attention / MLAAttention fallback, block COW/zeroing, and
                    # metadata-builder dtype isolation are active from layer 0.
                    _install_metadata_builder_dtype_hook()
                    _install_attention_layer_fallback_hook()
                    _install_worker_lifecycle_hooks()
                    _install_block_cow_and_zero_hooks()
                    if getattr(vllm_config, "speculative_config", None) is not None:
                        _install_non_causal_drafter_hooks()

                model = orig_fn(self, eff_vc, model_config, *args, **kwargs)
                if depth == 0:
                    model = _run_post_load_gigakv(
                        model,
                        eff_vc,
                        model_config,
                        loader_obj=self,
                        loader_cls_name=loader_cls_name,
                    )
                return model
            finally:
                _LOAD_MODEL_LOCAL.depth = max(0, int(getattr(_LOAD_MODEL_LOCAL, "depth", 1)) - 1)

        return _mkv_load_model

    # Structural fallback: wrap get_model_loader so @register_model_loader custom
    # loaders are automatically intercepted even if they override load_model (#269 P0-3).
    try:
        ml_pkg = importlib.import_module("vllm.model_executor.model_loader")
        orig_get_loader = getattr(ml_pkg, "get_model_loader", None)
        if callable(orig_get_loader) and not getattr(orig_get_loader, "_mkv_plugin_patched", False):
            def _mkv_get_model_loader(*gl_args, **gl_kwargs):
                loader = orig_get_loader(*gl_args, **gl_kwargs)
                if loader is not None:
                    lcls = type(loader)
                    if (
                        "load_model" in lcls.__dict__
                        and not lcls.__dict__.get("_mkv_plugin_patched", False)
                    ):
                        lcls.load_model = _wrap_load_model(
                            lcls.load_model, loader_cls_name=lcls.__name__
                        )
                        lcls._mkv_plugin_patched = True
                return loader

            _mkv_get_model_loader._mkv_plugin_patched = True  # type: ignore[attr-defined]
            ml_pkg.get_model_loader = _mkv_get_model_loader
            notes.append("hooked get_model_loader")
    except Exception:  # noqa: BLE001
        pass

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
                and not loader_cls.__dict__.get("_mkv_plugin_patched", False)
            ):
                loader_cls.load_model = _wrap_load_model(
                    loader_cls.load_model, loader_cls_name=loader_cls_name
                )
                loader_cls._mkv_plugin_patched = True
                notes.append("hooked %s" % loader_cls_name)
        except Exception:  # noqa: BLE001
            pass

    # Also wrap module-level weight_seed.loader.load_peer_model (#213 P0-6)
    try:
        ws_mod = importlib.import_module(
            "vllm.model_executor.model_loader.weight_cache.weight_seed.loader"
        )
        orig_peer = getattr(ws_mod, "load_peer_model", None)
        if callable(orig_peer) and not getattr(orig_peer, "_mkv_plugin_patched", False):
            def _mkv_load_peer_model(vllm_config, model_config=None, *args, **kwargs):
                mc = model_config if model_config is not None else getattr(vllm_config, "model_config", None)
                depth = int(getattr(_LOAD_MODEL_LOCAL, "depth", 0))
                _LOAD_MODEL_LOCAL.depth = depth + 1
                try:
                    model = orig_peer(vllm_config, model_config, *args, **kwargs) if model_config is not None else orig_peer(vllm_config, *args, **kwargs)
                    if depth == 0:
                        model = _run_post_load_gigakv(
                            model,
                            vllm_config,
                            mc,
                            loader_obj=None,
                            loader_cls_name="load_peer_model",
                        )
                    return model
                finally:
                    _LOAD_MODEL_LOCAL.depth = max(0, int(getattr(_LOAD_MODEL_LOCAL, "depth", 1)) - 1)

            _mkv_load_peer_model._mkv_plugin_patched = True  # type: ignore[attr-defined]
            ws_mod.load_peer_model = _mkv_load_peer_model
            notes.append("hooked load_peer_model")
    except Exception:  # noqa: BLE001
        pass

    # 5. Quantization KV-cache scale method hooks (#216 P1-2): short-circuit cleanly
    # for giga_*/manifold_* layers so FP8/compressed-tensors calibration never rejects
    # GigaKV dtypes or installs mismatched KV scales.
    for kv_mod_path, kv_cls_name in (
        ("vllm.model_executor.layers.quantization.kv_cache", "BaseKVCacheMethod"),
        (
            "vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors",
            "CompressedTensorsKVCacheMethod",
        ),
    ):
        try:
            kv_mod = importlib.import_module(kv_mod_path)
            kv_cls = getattr(kv_mod, kv_cls_name, None)
            if (
                kv_cls is not None
                and "process_weights_after_loading" in kv_cls.__dict__
                and not kv_cls.__dict__.get("_mkv_kv_method_patched", False)
            ):
                orig_pw = kv_cls.process_weights_after_loading

                def _make_pw_wrap(_orig):
                    def _mkv_process_weights_after_loading(self, layer, *args, **kwargs):
                        ldt = getattr(layer, "kv_cache_dtype", None)
                        if isinstance(ldt, str) and ldt.startswith(DTYPE_PREFIXES):
                            for sc_attr in ("_k_scale", "_v_scale", "_q_scale"):
                                cur_v = getattr(layer, sc_attr, None)
                                if isinstance(cur_v, torch.Tensor):
                                    cur_v.fill_(1.0)
                                elif hasattr(layer, sc_attr):
                                    setattr(layer, sc_attr, 1.0)
                            for sc_f in ("_k_scale_float", "_v_scale_float", "_q_scale_float"):
                                if hasattr(layer, sc_f):
                                    setattr(layer, sc_f, 1.0)
                            return None
                        return _orig(self, layer, *args, **kwargs)

                    return _mkv_process_weights_after_loading

                kv_cls.process_weights_after_loading = _make_pw_wrap(orig_pw)
                kv_cls._mkv_kv_method_patched = True
                notes.append("hooked %s.process_weights_after_loading" % kv_cls_name)
        except Exception:  # noqa: BLE001
            pass

    # 6. NIXL compatibility hash hook (#210 P0-5): mix gigakv_wire_fingerprint into
    # NIXL PD handshake metadata so mismatched codebooks / rotations / bit-widths
    # fail loudly instead of silently transferring incompatible bytes.
    for nixl_mod_path in (
        "vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata",
        "vllm.distributed.kv_transfer.kv_connector.v1.nixl_connector",
    ):
        try:
            nixl_mod = importlib.import_module(nixl_mod_path)
            orig_hash_fn = getattr(nixl_mod, "compute_nixl_compatibility_hash", None)
            if callable(orig_hash_fn) and not getattr(
                orig_hash_fn, "_mkv_plugin_patched", False
            ):
                def _make_nixl_hash_wrap(_orig):
                    def _mkv_compute_nixl_hash(vllm_config, *args, **kwargs):
                        cache_cfg = getattr(vllm_config, "cache_config", None)
                        raw_dt = getattr(cache_cfg, "cache_dtype", None)
                        eff_cfg = vllm_config
                        fp_tag = ""
                        if isinstance(raw_dt, str) and raw_dt.startswith(DTYPE_PREFIXES):
                            norm_dt = normalize_dtype(raw_dt)
                            if norm_dt.startswith("manifold_"):
                                _g_equiv = "giga_" + norm_dt[len("manifold_") :]
                                if _g_equiv in PRESETS:
                                    norm_dt = _g_equiv
                            if norm_dt != raw_dt:
                                eff_cfg = copy.copy(vllm_config)
                                cc_copy = copy.copy(cache_cfg)
                                cc_copy.cache_dtype = norm_dt
                                eff_cfg.cache_config = cc_copy
                            fp_tag = gigakv_wire_fingerprint(eff_cfg)
                        base_h = _orig(eff_cfg, *args, **kwargs)
                        if not fp_tag:
                            return base_h
                        if isinstance(base_h, (bytes, bytearray)):
                            return hashlib.sha256(bytes(base_h) + fp_tag.encode("ascii")).digest()
                        return hashlib.sha256(
                            ("%s|%s" % (base_h, fp_tag)).encode("ascii")
                        ).hexdigest()[: len(str(base_h)) or 32]

                    _mkv_compute_nixl_hash._mkv_plugin_patched = True  # type: ignore[attr-defined]
                    return _mkv_compute_nixl_hash

                wrapped_nixl = _make_nixl_hash_wrap(orig_hash_fn)
                nixl_mod.compute_nixl_compatibility_hash = wrapped_nixl
                # Rebind by-value import in nixl.base_worker if already loaded (#370 P1-6)
                _bw_mod = sys.modules.get(
                    "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker"
                )
                if _bw_mod is not None and getattr(_bw_mod, "compute_nixl_compatibility_hash", None) is orig_hash_fn:
                    try:
                        _bw_mod.compute_nixl_compatibility_hash = wrapped_nixl
                    except Exception:  # noqa: BLE001
                        pass
                notes.append("hooked compute_nixl_compatibility_hash")
                break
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


if hasattr(os, "register_at_fork"):
    try:
        os.register_at_fork(after_in_child=reset_registration)
    except Exception:  # noqa: BLE001
        pass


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
    servable_set = set(servable_dtypes())
    rows = describe_dtypes(num_kv_heads=args.num_kv_heads)
    for row in rows:
        row["servable"] = row["dtype"] in servable_set
    if args.json:
        print(
            json.dumps(
                {
                    "vllm_available": result.vllm_available,
                    "hook": result.hook,
                    "registered": list(result.registered),
                    "servable": list(servable_dtypes()),
                    "reason": result.reason,
                    "dtypes": rows,
                },
                indent=2,
            )
        )
        return 0

    print(
        "ManifoldKV kv_cache_dtype table (v2 B=64 wire format, D=128, K+V per head per token)"
    )
    print(
        "%-24s %5s %5s %8s %9s %8s %12s %8s"
        % (
            "dtype",
            "K",
            "V",
            "bpw-coord",
            "B/head/tok",
            "ratio",
            "B/tok@H=%d" % args.num_kv_heads,
            "servable",
        )
    )
    for row in rows:
        print(
            "%-24s %5d %5d %9.3f %10.1f %8.3fx %11.0f %8s"
            % (
                row["dtype"],
                row["k_bits"],
                row["v_bits"],
                row["bits_per_coordinate"],
                row["bytes_per_head_per_token"],
                row["compression_ratio"],
                row.get("bytes_per_token", float("nan")),
                "yes" if row["servable"] else "no",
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
    "servable_dtypes",
    "cleanup_gigakv_runtime_state",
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
