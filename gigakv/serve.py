"""`gigakv-serve` (compat alias `manifold-kv-serve`) -- pick a GigaKV KV-cache dtype and hand off to vLLM.

Thirty seconds on stock vLLM::

    pip install 'gigakv[vllm]'
    gigakv-serve Qwen/Qwen3-30B-A3B-Instruct-2507 --kv-cache-dtype giga_5b5b --profile enterprise

This launcher is deliberately thin: it validates `--kv-cache-dtype` against the
presets that ship in :mod:`manifold_kv.layout`, exports `MANIFOLD_KV=<preset>`
(the knob the in-tree backend reads), then execs vLLM's own CLI -- see
:func:`main`.  Nothing about model loading, batching or the HTTP server is
reimplemented here.

``--help`, `--list-kv-cache-dtypes` and `--dry-run` all work with **no vLLM
installed**; a real launch without vLLM prints an install hint and exits 2
instead of raising `ModuleNotFoundError`.
"""
from __future__ import annotations

import argparse
import difflib
import json
import math
import os
import platform
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from . import __version__
from .plugin import (
    DTYPE_ENV_VAR,
    INSTALL_HINT,
    PROFILES,
    apply_profile,
    available_profiles,
    describe_dtypes,
    format_kv_capacity_report,
    have_vllm,
    kv_capacity_report,
    normalize_dtype,
    preset_name_for_dtype,
    supported_dtypes,
)

PROG = "gigakv-serve"

DEFAULT_DTYPE = "giga_5b5b"

#: Where vLLM's console entry point lives, in preference order.
_VLLM_CLI_MODULES = ("vllm.entrypoints.cli.main",)

_EPILOG_TEMPLATE = """\
examples:
  gigakv-serve Qwen/Qwen3-30B-A3B-Instruct-2507 --profile enterprise
  gigakv-serve Qwen/Qwen3-30B-A3B-Instruct-2507 --kv-cache-dtype giga_5b5b --profile enterprise
  gigakv-serve Qwen/Qwen3-30B-A3B-Instruct-2507 --kv-cache-dtype giga_4b4b --port 8000
  gigakv-serve --list-kv-cache-dtypes
  gigakv-serve --dry-run Qwen/Qwen3-30B-A3B-Instruct-2507 --kv-cache-dtype giga_2b2b

profiles: %s
presets: %s
"""

_KNOWN_VLLM_BOOL_FLAGS = frozenset(
    {
        "--allow-credentials",
        "--async-scheduling",
        "--calculate-kv-scales",
        "--data-parallel-hybrid-lb",
        "--headless",
        "--multi-step-stream-outputs",
        "--return-tokens-as-token-ids",
        "--skip-tokenizer-init",
        "--use-tqdm-on-load",
    }
)

_KNOWN_VLLM_MULTI_VAL_FLAGS = frozenset(
    {
        "--allowed-headers",
        "--allowed-methods",
        "--allowed-origins",
        "--api-key",
        "--lora-modules",
        "--prompt-adapters",
        "--served-model-name",
    }
)

_KNOWN_GIGAKV_ENV_VARS = frozenset(
    {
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
    }
)


def _resolve_prog() -> str:
    base = os.path.basename(sys.argv[0]) if sys.argv else ""
    if base in ("gigakv-serve", "manifold-kv-serve"):
        return base
    return PROG


def _warn_unknown_env_vars(env: Any) -> None:
    """Warn on likely typos in `GIGAKV_*` / `VLLM_MANIFOLD_*` / `MANIFOLD_KV_*` env vars."""
    known_sorted = sorted(_KNOWN_GIGAKV_ENV_VARS)
    for key in sorted(env):
        if not key.startswith(("GIGAKV_", "VLLM_MANIFOLD_", "MANIFOLD_KV_")):
            continue
        if key in _KNOWN_GIGAKV_ENV_VARS:
            continue
        # First check exact suffix match across prefixes (e.g. GIGAKV_AUTO_DEMOTE -> VLLM_MANIFOLD_AUTO_DEMOTE)
        matches: List[str] = []
        for pref in ("GIGAKV_", "VLLM_MANIFOLD_", "MANIFOLD_KV_"):
            if key.startswith(pref):
                suffix = key[len(pref) :]
                for alt_pref in ("GIGAKV_", "VLLM_MANIFOLD_", "MANIFOLD_KV_"):
                    cand = alt_pref + suffix
                    if cand in _KNOWN_GIGAKV_ENV_VARS and cand not in matches:
                        matches.append(cand)
                break
        for m in difflib.get_close_matches(key, known_sorted, n=2, cutoff=0.6):
            if m not in matches:
                matches.append(m)
        matches = matches[:2]
        hint = f" (did you mean: {', '.join(matches)}?)" if matches else ""
        print(f"warning: unrecognized GigaKV env var {key!r}{hint}", file=sys.stderr)


def _extract_int_flag_from_passthrough(
    passthrough: Sequence[str], names: Tuple[str, ...]
) -> int:
    """Extract a positive integer flag (e.g. `-tp`/`--tensor-parallel-size`) from passthrough."""
    for i, tok in enumerate(passthrough):
        if tok in names and i + 1 < len(passthrough):
            try:
                return max(1, int(passthrough[i + 1]))
            except ValueError:
                return 1
        for name in names:
            pref = name + "="
            if tok.startswith(pref):
                try:
                    return max(1, int(tok[len(pref) :]))
                except ValueError:
                    return 1
    return 1


def _extract_tp_from_passthrough(passthrough: Sequence[str]) -> int:
    """Extract `--tensor-parallel-size` / `-tp` integer from passthrough flags if present."""
    return _extract_int_flag_from_passthrough(passthrough, ("-tp", "--tensor-parallel-size"))


def _extract_pp_from_passthrough(passthrough: Sequence[str]) -> int:
    """Extract `--pipeline-parallel-size` / `-pp` integer from passthrough flags if present."""
    return _extract_int_flag_from_passthrough(passthrough, ("-pp", "--pipeline-parallel-size"))


_RAY_EXTRA_PREFIXES: Tuple[str, ...] = ("GIGAKV_", "MANIFOLD_KV", "GIGA_KV")


def _ensure_ray_env_var_prefixes(environ: Optional[Any] = None) -> str:
    """Ensure vLLM multi-node Ray workers forward `GIGAKV_*`, `MANIFOLD_KV*`, and `GIGA_KV`.

    Appends missing prefixes to `VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY` (preserving
    any existing user entries) and updates `vllm.ray.ray_env.DEFAULT_ENV_VAR_PREFIXES`
    when importable so multi-node NVL72 `DP+EP`/`TP`/`PP` workers never silently drop
    GigaKV env vars.
    """
    env = os.environ if environ is None else environ
    raw = str(env.get("VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY", "") or "")
    items = [p.strip() for p in raw.split(",") if p.strip()]
    for pref in _RAY_EXTRA_PREFIXES:
        if pref not in items:
            items.append(pref)
    joined = ",".join(items)
    env["VLLM_RAY_EXTRA_ENV_VAR_PREFIXES_TO_COPY"] = joined
    try:
        import importlib

        ray_env = importlib.import_module("vllm.ray.ray_env")
        default_prefixes = getattr(ray_env, "DEFAULT_ENV_VAR_PREFIXES", None)
        if isinstance(default_prefixes, set):
            default_prefixes.update(_RAY_EXTRA_PREFIXES)
        elif isinstance(default_prefixes, list):
            for pref in _RAY_EXTRA_PREFIXES:
                if pref not in default_prefixes:
                    default_prefixes.append(pref)
    except Exception:  # noqa: BLE001 - optional vllm.ray dependency
        pass
    return joined


def _has_conflicting_kv_dtype_flag(passthrough: Sequence[str]) -> bool:
    for tok in passthrough:
        if tok == "--kv-cache-dtype" or tok.startswith("--kv-cache-dtype="):
            return True
    return False


def _servable_dtypes() -> Tuple[str, ...]:
    """Return presets backed by a vLLM attention backend (excludes research-only 1b1b/2b1b)."""
    from . import plugin as _plugin

    backed = getattr(_plugin, "_BACKEND_ENUM_MAP", None)
    if backed:
        return tuple(d for d in supported_dtypes() if d in backed)
    return tuple(
        row["dtype"]
        for row in describe_dtypes()
        if int(row["k_bits"]) >= 2 and int(row["v_bits"]) >= 2
    )


def _env_nonempty(env: Any, *keys: str) -> Optional[str]:
    """Return the first stripped non-empty value for `keys` in `env`."""
    for k in keys:
        raw = env.get(k)
        if raw is not None:
            s = str(raw).strip()
            if s:
                return s
    return None


def _is_known_vllm_bool_flag(flag: str) -> bool:
    return flag in _KNOWN_VLLM_BOOL_FLAGS or flag.startswith(
        ("--enable-", "--disable-", "--no-", "--enforce-", "--trust-")
    )


def _extract_model_and_passthrough(
    unknown_pre: Sequence[str],
    model_opt: Optional[str],
    post_sep: Sequence[str],
) -> Tuple[Optional[str], List[str]]:
    """Extract `MODEL` without stealing values of unknown/multi-value vLLM flags."""
    if model_opt is not None:
        return model_opt, [*unknown_pre, *post_sep]
    # Fast path: MODEL given first before any unknown vLLM flags
    if unknown_pre and not unknown_pre[0].startswith("-"):
        return unknown_pre[0], [*unknown_pre[1:], *post_sep]
    # Prefer plain (non-variadic) free positional candidates first (so `--port 8000 MODEL
    # --served-model-name alias1 alias2` picks MODEL, not alias2); only fall back to the
    # last trailing token of a known multi-value flag (`--served-model-name a b MODEL`)
    # when no plain candidate exists.
    plain_candidates: List[int] = []
    variadic_candidates: List[int] = []
    cur_flag: Optional[str] = None
    for i, tok in enumerate(unknown_pre):
        if tok.startswith("-"):
            cur_flag = None if ("=" in tok or _is_known_vllm_bool_flag(tok)) else tok
            continue
        if (
            i == 0
            or not unknown_pre[i - 1].startswith("-")
            or "=" in unknown_pre[i - 1]
            or _is_known_vllm_bool_flag(unknown_pre[i - 1])
        ):
            if cur_flag in _KNOWN_VLLM_MULTI_VAL_FLAGS:
                variadic_candidates.append(i)
            else:
                plain_candidates.append(i)
    chosen_idx: Optional[int] = None
    if plain_candidates:
        chosen_idx = plain_candidates[0]
    elif variadic_candidates:
        chosen_idx = variadic_candidates[-1]
    if chosen_idx is not None:
        passthrough = [*unknown_pre[:chosen_idx], *unknown_pre[chosen_idx + 1 :], *post_sep]
        return unknown_pre[chosen_idx], passthrough
    if post_sep and not post_sep[0].startswith("-"):
        return post_sep[0], [*unknown_pre, *post_sep[1:]]
    return None, [*unknown_pre, *post_sep]


def _coerce_exit_code(code: Any) -> int:
    """Convert `SystemExit.code` (int, None, or str) to a valid int process exit code."""
    if code is None:
        return 0
    if isinstance(code, bool):
        return int(code)
    if isinstance(code, int):
        return code
    print(str(code), file=sys.stderr)
    return 1


def build_parser() -> argparse.ArgumentParser:
    """Argument parser; every unknown flag is pass-through to `vllm serve`."""
    prog = _resolve_prog()
    epilog = _EPILOG_TEMPLATE % (
        ", ".join(available_profiles()),
        ", ".join(_servable_dtypes()),
    )
    parser = argparse.ArgumentParser(
        prog=prog,
        usage="%(prog)s [options] MODEL [-- vllm_args...]",
        description="Launch vLLM with a GigaKV / ManifoldKV KV cache (out-of-tree plugin).",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        add_help=True,
        allow_abbrev=False,
    )
    parser.add_argument(
        "--version", action="version", version="%s %s" % (prog, __version__)
    )
    parser.add_argument(
        "-m",
        "--model",
        dest="model_opt",
        default=None,
        metavar="MODEL",
        help="model path or Hugging Face repo id (also accepted positionally)",
    )
    parser.add_argument(
        "--profile",
        choices=available_profiles(),
        default=None,
        help="1-flag serving profile (e.g. enterprise, agent-parallel-longctx)",
    )
    parser.add_argument(
        "--kv-cache-dtype",
        dest="kv_cache_dtype",
        default=None,
        metavar="DTYPE",
        help="GigaKV/ManifoldKV preset to store K/V in (default: %s; env %s)"
        % (DEFAULT_DTYPE, DTYPE_ENV_VAR),
    )
    parser.add_argument(
        "--list-kv-cache-dtypes",
        action="store_true",
        help="print the GigaKV/ManifoldKV presets and their byte accounting, then exit",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the vLLM command line that would run, then exit (works without vLLM)",
    )
    parser.add_argument(
        "--anchor-page-16",
        action="store_true",
        help="enable APC-safe P=16 Causal Anchor-Page mode (M=4, 4x smaller tail)",
    )
    parser.add_argument(
        "--skip-l0-keys",
        action="store_true",
        help="keep Layer-0 keys unquantized (guarded against hybrid LCM blowup)",
    )
    parser.add_argument(
        "--value-coherence",
        action="store_true",
        help="enable online per-block Value-coherence scaling c_b* (Prop. 1(3))",
    )
    parser.add_argument(
        "--dual-band-dc",
        action="store_true",
        help="enable FP64-reanchored Dual-Band DC fast-band pre-RoPE carrier",
    )
    parser.add_argument(
        "--auto-demote",
        action="store_true",
        help="enable automatic KV-pressure ManifoldNestedDemotionController (K4V4->K4V2->K2V2)",
    )
    parser.add_argument(
        "--demote-high-water",
        type=float,
        default=None,
        help="KV occupancy high-water mark for automatic demotion (default: 0.85)",
    )
    parser.add_argument(
        "--protected-recent-turns",
        type=int,
        default=None,
        help="recent turns strictly kept at K4V4 under auto-demotion (default: 8)",
    )
    parser.add_argument(
        "--protected-recent-pages",
        type=int,
        default=None,
        help="recent pages strictly kept at K4V4 under auto-demotion (default: 32)",
    )
    parser.add_argument(
        "--max-demote-tier",
        choices=("k4v2", "k2v2"),
        default=None,
        help="deepest auto-demotion tier: k4v2 (default, keeps Keys at 4-bit) or k2v2 (emergency 2-bit Keys)",
    )
    parser.add_argument(
        "--absorbed-rv",
        action="store_true",
        help="skip online V/O rotation GEMMs when R_v/R_v^T is pre-absorbed into W_V/W_O (e.g. Frank)",
    )
    parser.add_argument(
        "--kv-budget-gib",
        type=float,
        default=None,
        help="KV-cache VRAM budget (GiB) for capacity/concurrency headroom printout",
    )
    parser.add_argument(
        "--rotation",
        choices=("haar", "rht2"),
        default=None,
        help="rotation transform: dense Haar (default) or fast O(D log D) RHT2",
    )
    return parser


_DRM_ROOT = Path("/sys/class/drm")
_PROC_MEMINFO = Path("/proc/meminfo")

_NON_KV_LAYER_TOKENS: Tuple[str, ...] = (
    "linear",
    "mamba",
    "gdn",
    "delta",
    "ssm",
    "recurrent",
    "conv",
    "rwkv",
    "gla",
    "noop",
    "no_op",
    "mlp",
)
_SWA_LAYER_TOKENS: Tuple[str, ...] = ("sliding", "local", "swa", "chunk")


def _coerce_pos_int(val: Any, default: int) -> int:
    """Coerce an int or list-of-ints HF config field to a positive int."""
    if isinstance(val, bool) or val is None:
        return default
    if isinstance(val, (int, float)):
        v = int(val)
        return v if v > 0 else default
    if isinstance(val, (list, tuple)):
        nums = [int(x) for x in val if isinstance(x, (int, float)) and not isinstance(x, bool) and int(x) > 0]
        if nums:
            return max(1, round(sum(nums) / len(nums)))
    return default


def _probe_model_kv_geometry_detail(model: str) -> Dict[str, Any]:
    """Best-effort local `config.json` probe distinguishing full/global, SWA, and
    non-KV (GDN/Mamba/linear-attention) layers plus Gemma-4 `global_head_dim` /
    `num_global_key_value_heads`.
    """
    default_detail: Dict[str, Any] = {
        "num_hidden_layers": 32,
        "num_full_attn_layers": 32,
        "num_swa_layers": 0,
        "num_non_kv_layers": 0,
        "global_kv_heads": 8,
        "global_head_dim": 128,
        "swa_kv_heads": 8,
        "swa_head_dim": 128,
        "sliding_window": None,
        "effective_layers": 32,
        "effective_kv_heads": 8,
        "effective_head_dim": 128,
    }
    cfg_path: Optional[Path] = None
    p = Path(model)
    if p.is_dir() and (p / "config.json").is_file():
        cfg_path = p / "config.json"
    elif p.is_file() and p.name == "config.json":
        cfg_path = p
    if cfg_path is None:
        return default_detail
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        text_cfg = (
            cfg.get("text_config")
            or cfg.get("llm_config")
            or cfg.get("language_config")
        )
        src = text_cfg if isinstance(text_cfg, dict) else cfg

        def _pick(*keys: str, default: Any = None) -> Any:
            for k in keys:
                if src.get(k) is not None:
                    return src[k]
            for k in keys:
                if cfg.get(k) is not None:
                    return cfg[k]
            return default

        n_layers = _coerce_pos_int(_pick("num_hidden_layers", "n_layer"), 32)
        n_heads = _coerce_pos_int(_pick("num_attention_heads", "n_head"), 32)
        n_kv = _coerce_pos_int(_pick("num_key_value_heads"), n_heads)
        hidden = _coerce_pos_int(_pick("hidden_size", "n_embd"), 4096)
        head_dim = _coerce_pos_int(_pick("head_dim"), max(1, hidden // max(1, n_heads)))

        raw_global_nkv = _pick("num_global_key_value_heads")
        raw_global_hd = _pick("global_head_dim", "full_attention_head_dim")
        raw_swa_hd = _pick("sliding_window_head_dim")
        raw_sw = _pick("sliding_window")
        sliding_window = (
            int(raw_sw)
            if isinstance(raw_sw, (int, float)) and not isinstance(raw_sw, bool) and int(raw_sw) > 0
            else None
        )

        global_nkv = _coerce_pos_int(raw_global_nkv, n_kv)
        global_hd = _coerce_pos_int(raw_global_hd, head_dim)
        swa_nkv = n_kv
        swa_hd = _coerce_pos_int(raw_swa_hd, head_dim)

        n_full = n_layers
        n_swa = 0
        n_non_kv = 0

        layer_types = _pick("layer_types")
        hybrid_pat = _pick("hybrid_override_pattern")
        sw_pattern = _pick("sliding_window_pattern")

        if isinstance(layer_types, list) and layer_types:
            c_full = 0
            c_swa = 0
            c_non_kv = 0
            for lt in layer_types:
                s = str(lt).strip().lower()
                if any(tok in s for tok in _NON_KV_LAYER_TOKENS):
                    c_non_kv += 1
                elif any(tok in s for tok in _SWA_LAYER_TOKENS):
                    c_swa += 1
                else:
                    c_full += 1
            if c_full + c_swa > 0:
                n_full, n_swa, n_non_kv = c_full, c_swa, c_non_kv
        elif isinstance(hybrid_pat, str) and "*" in hybrid_pat:
            c_full = hybrid_pat.count("*")
            c_non_kv = max(0, len(hybrid_pat) - c_full)
            n_full, n_swa, n_non_kv = c_full, 0, c_non_kv
        elif isinstance(sw_pattern, int) and not isinstance(sw_pattern, bool) and sw_pattern > 1:
            n_full = max(1, n_layers // sw_pattern)
            n_swa = max(0, n_layers - n_full)

        # Effective asymptotic KV geometry for long-context capacity estimation:
        # - Non-KV recurrent/GDN/Mamba layers do not consume paged attention KV cache.
        # - When both full/global and sliding-window layers exist (e.g. Gemma-4/Gemma-3),
        #   SWA layers are window-capped while global layers drive long-context KV growth.
        if n_full > 0:
            eff_layers = n_full
            eff_nkv = global_nkv
            eff_hd = global_hd
        elif n_swa > 0:
            eff_layers = n_swa
            eff_nkv = swa_nkv
            eff_hd = swa_hd
        else:
            eff_layers = n_layers
            eff_nkv = n_kv
            eff_hd = head_dim

        return {
            "num_hidden_layers": n_layers,
            "num_full_attn_layers": n_full,
            "num_swa_layers": n_swa,
            "num_non_kv_layers": n_non_kv,
            "global_kv_heads": global_nkv,
            "global_head_dim": global_hd,
            "swa_kv_heads": swa_nkv,
            "swa_head_dim": swa_hd,
            "sliding_window": sliding_window,
            "effective_layers": eff_layers,
            "effective_kv_heads": eff_nkv,
            "effective_head_dim": eff_hd,
        }
    except Exception:
        return default_detail


def _probe_model_kv_geometry(model: str) -> Tuple[int, int, int]:
    """Best-effort local `config.json` probe returning `(num_layers, num_kv_heads, head_dim)`."""
    detail = _probe_model_kv_geometry_detail(model)
    return (
        int(detail["effective_layers"]),
        int(detail["effective_kv_heads"]),
        int(detail["effective_head_dim"]),
    )


def _first_visible_device_index(*env_vars: str) -> int:
    for var in env_vars:
        raw = os.environ.get(var, "").strip()
        if not raw:
            continue
        for tok in raw.split(","):
            t = tok.strip()
            if not t:
                continue
            head = t.split(".")[0].strip()
            if head.isdigit():
                return int(head)
            return 0
    return 0


def _probe_rocm_vram_gib() -> Optional[float]:
    """Best-effort AMD ROCm VRAM probe (`amdsmi` first, then Linux DRM sysfs `0x1002`)
    without initializing a PyTorch HIP/CUDA context in process 0.
    """
    dev_idx = _first_visible_device_index(
        "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"
    )
    try:
        import amdsmi  # type: ignore[import-untyped]

        amdsmi.amdsmi_init()
        try:
            handles = amdsmi.amdsmi_get_processor_handles()
            if handles:
                handle = handles[dev_idx] if 0 <= dev_idx < len(handles) else handles[0]
                mem_enum = getattr(amdsmi, "AmdSmiMemoryType", None)
                vram_type = getattr(mem_enum, "VRAM", None) if mem_enum is not None else None
                if vram_type is not None:
                    total_bytes = int(amdsmi.amdsmi_get_gpu_memory_total(handle, vram_type))
                else:
                    total_bytes = int(amdsmi.amdsmi_get_gpu_memory_total(handle))
                used_bytes = 0
                get_usage = getattr(amdsmi, "amdsmi_get_gpu_memory_usage", None)
                if callable(get_usage):
                    try:
                        used_bytes = int(
                            get_usage(handle, vram_type)
                            if vram_type is not None
                            else get_usage(handle)
                        )
                    except Exception:
                        used_bytes = 0
                avail_bytes = (
                    total_bytes - used_bytes
                    if 0 <= used_bytes < total_bytes
                    else total_bytes
                )
                if avail_bytes > 0:
                    return max(1.0, round(0.75 * float(avail_bytes) / (1024.0 ** 3), 2))
        finally:
            amdsmi.amdsmi_shut_down()
    except Exception:
        pass

    drm_root = _DRM_ROOT
    if not drm_root.is_dir():
        return None
    amd_cards: List[Path] = []
    for card in sorted(drm_root.glob("card[0-9]*")):
        if "-" in card.name:
            continue
        vendor_p = card / "device" / "vendor"
        try:
            if vendor_p.is_file() and vendor_p.read_text(encoding="utf-8").strip().lower() == "0x1002":
                amd_cards.append(card)
        except OSError:
            continue
    if not amd_cards:
        return None
    card = amd_cards[dev_idx] if 0 <= dev_idx < len(amd_cards) else amd_cards[0]
    total_p = card / "device" / "mem_info_vram_total"
    used_p = card / "device" / "mem_info_vram_used"
    try:
        if total_p.is_file():
            total_bytes = int(total_p.read_text(encoding="utf-8").strip())
            if total_bytes > 0:
                used_bytes = 0
                if used_p.is_file():
                    try:
                        used_bytes = int(used_p.read_text(encoding="utf-8").strip())
                    except (OSError, ValueError):
                        used_bytes = 0
                avail_bytes = (
                    total_bytes - used_bytes
                    if 0 <= used_bytes < total_bytes
                    else total_bytes
                )
                return max(1.0, round(0.75 * float(avail_bytes) / (1024.0 ** 3), 2))
    except (OSError, ValueError):
        pass
    return None


def _probe_unified_mem_gib() -> Optional[float]:
    """Stateless unified-memory fallback for integrated NVIDIA SoCs (ARM64
    Grace-Blackwell GB10 / DGX Spark `sm_121`, Jetson Thor `sm_110`) where
    `nvmlDeviceGetMemoryInfo` raises `NVMLError_NotSupported`.
    """
    try:
        from vllm.utils.platform_utils import cuda_get_device_properties

        props = cuda_get_device_properties(0, ("total_memory",))
        if props and int(props[0]) > 0:
            return max(1.0, round(0.75 * float(int(props[0])) / (1024.0 ** 3), 2))
    except Exception:
        pass
    if platform.machine().lower() in ("aarch64", "arm64") and _PROC_MEMINFO.is_file():
        try:
            avail_kb: Optional[int] = None
            total_kb: Optional[int] = None
            for line in _PROC_MEMINFO.read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        avail_kb = int(parts[1])
                elif line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        total_kb = int(parts[1])
            chosen_kb = avail_kb if (avail_kb is not None and avail_kb > 0) else total_kb
            if chosen_kb is not None and chosen_kb > 0:
                return max(1.0, round(0.75 * float(chosen_kb) / (1024.0 ** 2), 2))
        except OSError:
            pass
    return None


def _probe_xpu_vram_gib() -> Optional[float]:
    """Best-effort Intel XPU VRAM probe via Linux DRM sysfs without initializing a GPU context."""
    drm_root = _DRM_ROOT
    if not drm_root.is_dir():
        return None
    intel_cards: List[Path] = []
    for card in sorted(drm_root.glob("card[0-9]*")):
        if "-" in card.name:
            continue
        vendor_p = card / "device" / "vendor"
        try:
            if vendor_p.is_file() and vendor_p.read_text(encoding="utf-8").strip().lower() == "0x8086":
                intel_cards.append(card)
        except OSError:
            continue
    if not intel_cards:
        return None
    dev_idx = _first_visible_device_index("ZE_AFFINITY_MASK")
    card = intel_cards[dev_idx] if 0 <= dev_idx < len(intel_cards) else intel_cards[0]
    for rel in ("device/mem_info_vram_total", "lmem_total_bytes"):
        p = card / rel
        try:
            if p.is_file():
                total_bytes = int(p.read_text(encoding="utf-8").strip())
                if total_bytes > 0:
                    return max(1.0, round(0.75 * float(total_bytes) / (1024.0 ** 3), 2))
        except (OSError, ValueError):
            continue
    return None


def _default_kv_budget_gib(explicit_gib: Optional[float]) -> float:
    """Query free GPU VRAM without initializing a PyTorch CUDA/ROCm/XPU context in process 0
    (which would force `spawn` multiprocessing and waste ~300-500 MB VRAM).
    """
    if explicit_gib is not None and explicit_gib > 0:
        return float(explicit_gib)
    nvml_handle_ok = False
    try:
        import pynvml  # type: ignore[import-untyped]

        pynvml.nvmlInit()
        try:
            vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
            first = ""
            if vis:
                for tok in vis.split(","):
                    t = tok.strip()
                    if t:
                        first = t
                        break
            if first and first.upper().startswith(("GPU-", "MIG-")):
                try:
                    handle = pynvml.nvmlDeviceGetHandleByUUID(first)
                except TypeError:
                    handle = pynvml.nvmlDeviceGetHandleByUUID(first.encode("utf-8"))
            else:
                dev_idx = int(first) if first.isdigit() else 0
                handle = pynvml.nvmlDeviceGetHandleByIndex(dev_idx)
            nvml_handle_ok = True
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            return max(1.0, round(0.75 * float(mem.free) / (1024.0 ** 3), 2))
        finally:
            pynvml.nvmlShutdown()
    except Exception:
        if nvml_handle_ok:
            unified_gib = _probe_unified_mem_gib()
            if unified_gib is not None:
                return unified_gib
    rocm_gib = _probe_rocm_vram_gib()
    if rocm_gib is not None:
        return rocm_gib
    xpu_gib = _probe_xpu_vram_gib()
    if xpu_gib is not None:
        return xpu_gib
    return 16.0


def build_vllm_argv(model: str, dtype: str, extra: Sequence[str]) -> List[str]:
    """The argv handed to vLLM's CLI (without the executable)."""
    return ["serve", model, "--kv-cache-dtype", dtype, *extra]


def _print_dtype_table() -> int:
    servable = set(_servable_dtypes())
    rows = describe_dtypes()
    servable_rows = [r for r in rows if r["dtype"] in servable]
    research_rows = [r for r in rows if r["dtype"] not in servable]

    print("GigaKV / ManifoldKV kv_cache_dtypes (v2 B=64 wire format, D=128; K+V bytes per head/token)")
    print(
        "%-24s %3s %3s %10s %14s %10s"
        % ("dtype", "K", "V", "bpw/coord", "B/head/token", "vs BF16")
    )
    for row in servable_rows:
        print(
            "%-24s %3d %3d %10.3f %14.1f %9.3fx"
            % (
                row["dtype"],
                row["k_bits"],
                row["v_bits"],
                row["bits_per_coordinate"],
                row["bytes_per_head_per_token"],
                row["compression_ratio"],
            )
        )
    if research_rows:
        print("\nResearch-only presets (codec/layout only; no vLLM backend — not servable via gigakv-serve):")
        for row in research_rows:
            print(
                "%-24s %3d %3d %10.3f %14.1f %9.3fx  [research-only]"
                % (
                    row["dtype"],
                    row["k_bits"],
                    row["v_bits"],
                    row["bits_per_coordinate"],
                    row["bytes_per_head_per_token"],
                    row["compression_ratio"],
                )
            )
    return 0


def _is_missing_target_module(exc: ModuleNotFoundError, target: str) -> bool:
    """True when `ModuleNotFoundError` indicates `target` (or a parent pkg) is absent,
    False when a transitive dependency inside an installed `vllm` failed to import.
    """
    missing = getattr(exc, "name", None)
    if not missing:
        return True
    return target == missing or target.startswith(missing + ".")


def _launch(argv: List[str], dtype: str) -> int:
    """Run vLLM's CLI with `argv`; returns a process exit status, never tracebacks."""
    os.environ["GIGAKV_DTYPE"] = dtype
    os.environ[DTYPE_ENV_VAR] = dtype
    os.environ.pop("GIGA_KV", None)
    if (
        str(os.environ.get("VLLM_TARGET_DEVICE", "")).strip().lower() == "xpu"
        or "ZE_AFFINITY_MASK" in os.environ
        or _probe_xpu_vram_gib() is not None
    ):
        os.environ.setdefault("IGC_VectorizerAllowSelect", "0")
    _ensure_ray_env_var_prefixes(os.environ)

    # 1. Preferred: call vLLM's CLI in-process so the plugin entry point and any
    #    --kv-cache-dtype validation happen exactly as in `vllm serve`.
    for mod_path in _VLLM_CLI_MODULES:
        try:
            import importlib
            import inspect

            cli = importlib.import_module(mod_path)
        except ModuleNotFoundError as exc:
            if not _is_missing_target_module(exc, mod_path):
                raise
            continue
        entry = getattr(cli, "main", None)
        if callable(entry):
            takes_argv = False
            try:
                sig = inspect.signature(entry)
                takes_argv = any(
                    p.kind
                    in (
                        inspect.Parameter.POSITIONAL_ONLY,
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        inspect.Parameter.VAR_POSITIONAL,
                    )
                    for p in sig.parameters.values()
                )
            except (TypeError, ValueError):
                takes_argv = True
            old_argv = sys.argv
            try:
                if takes_argv:
                    rc = entry(argv)
                else:
                    sys.argv = ["vllm", *argv]
                    rc = entry()
            except SystemExit as exc:  # argparse inside vLLM
                return _coerce_exit_code(exc.code)
            except TypeError:
                # Fallback if signature inspection missed a 0-arg C/wrapped entry
                if takes_argv:
                    try:
                        sys.argv = ["vllm", *argv]
                        rc = entry()
                    except SystemExit as exc:
                        return _coerce_exit_code(exc.code)
                    finally:
                        sys.argv = old_argv
                    return _coerce_exit_code(rc)
                raise
            finally:
                sys.argv = old_argv
            return _coerce_exit_code(rc)

    # 2. Fall back to the `vllm` console script if it is on PATH.
    exe = shutil.which("vllm")
    if exe:
        os.execv(exe, [exe, *argv])  # pragma: no cover - replaces this process

    # 3. Last resort: the module form.
    try:
        import vllm.entrypoints.cli.main  # noqa: F401
    except ModuleNotFoundError as exc:
        if not _is_missing_target_module(exc, "vllm.entrypoints.cli.main"):
            raise
        print("%s (%s)" % (INSTALL_HINT, exc), file=sys.stderr)
        print(
            "hint: pip install 'gigakv[vllm]'  (or: uv pip install 'gigakv[vllm]')",
            file=sys.stderr,
        )
        return 2
    os.execv(  # pragma: no cover - replaces this process
        sys.executable, [sys.executable, "-m", "vllm.entrypoints.cli.main", *argv]
    )
    return 2  # unreachable


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point for both `gigakv-serve` and `python -m gigakv.serve` / `manifold_kv.serve`."""
    args = list(sys.argv[1:] if argv is None else argv)

    # Preserve POSIX `--` end-of-options forwarding: everything after the first `--`
    # is forwarded verbatim to `vllm serve` without being parsed by `gigakv-serve`.
    if "--" in args:
        sep_idx = args.index("--")
        pre_sep = args[:sep_idx]
        post_sep = args[sep_idx + 1 :]
    else:
        pre_sep = args
        post_sep = []

    parser = build_parser()
    ns, unknown_pre = parser.parse_known_args(pre_sep)

    if ns.list_kv_cache_dtypes:
        return _print_dtype_table()

    model, vllm_passthrough = _extract_model_and_passthrough(
        unknown_pre, ns.model_opt, post_sep
    )

    if _has_conflicting_kv_dtype_flag(vllm_passthrough):
        print(
            "error: pass --kv-cache-dtype before `--` (conflicting --kv-cache-dtype in passthrough)",
            file=sys.stderr,
        )
        return 2

    # Validate numeric CLI flags up front (reject NaN/Inf/out-of-range values cleanly)
    if ns.demote_high_water is not None:
        if not math.isfinite(ns.demote_high_water) or not (0.0 < ns.demote_high_water < 1.0):
            print(
                "error: --demote-high-water must be a finite float in (0, 1), got %r"
                % (ns.demote_high_water,),
                file=sys.stderr,
            )
            return 2
    if ns.protected_recent_turns is not None and ns.protected_recent_turns < 0:
        print(
            "error: --protected-recent-turns must be >= 0, got %r"
            % (ns.protected_recent_turns,),
            file=sys.stderr,
        )
        return 2
    if ns.protected_recent_pages is not None and ns.protected_recent_pages < 0:
        print(
            "error: --protected-recent-pages must be >= 0, got %r"
            % (ns.protected_recent_pages,),
            file=sys.stderr,
        )
        return 2
    if ns.kv_budget_gib is not None:
        if not math.isfinite(ns.kv_budget_gib) or ns.kv_budget_gib <= 0.0:
            print(
                "error: --kv-budget-gib must be a finite positive float, got %r"
                % (ns.kv_budget_gib,),
                file=sys.stderr,
            )
            return 2

    target_env: dict[str, str] | os._Environ[str] = (
        dict(os.environ) if ns.dry_run else os.environ
    )
    _warn_unknown_env_vars(target_env)

    # Strip whitespace-only dtype/profile env vars in working env so fallback resolution works cleanly
    env_dtype = _env_nonempty(target_env, "GIGAKV_DTYPE", "GIGA_KV", DTYPE_ENV_VAR)
    env_profile = _env_nonempty(target_env, "GIGAKV_PROFILE", "MANIFOLD_KV_PROFILE")
    cli_dtype = ns.kv_cache_dtype.strip() if ns.kv_cache_dtype is not None else None
    if ns.kv_cache_dtype is not None and not cli_dtype:
        print("error: empty --kv-cache-dtype value", file=sys.stderr)
        print("presets: %s" % ", ".join(_servable_dtypes()), file=sys.stderr)
        return 2

    profile_info: Optional[dict[str, Any]] = None
    if ns.profile is not None:
        # Strict precedence: CLI > GIGAKV_* > legacy MANIFOLD_KV*/VLLM_MANIFOLD_* > profile > default
        dtype_override = cli_dtype or env_dtype
        # Clear mutually-exclusive knobs belonging only to OTHER profiles when switching
        # profiles explicitly via CLI `--profile` (e.g. agent-parallel-longctx -> enterprise).
        chosen_key = str(ns.profile).strip().lower().replace("_", "-")
        if chosen_key in PROFILES:
            chosen_env_keys = set(PROFILES[chosen_key]["env"])
            for other_k, other_spec in PROFILES.items():
                if other_k == chosen_key:
                    continue
                for k_stale in other_spec["env"]:
                    if k_stale not in chosen_env_keys:
                        target_env.pop(k_stale, None)
        try:
            profile_info = apply_profile(
                ns.profile,
                environ=target_env,
                overwrite=True,
                kv_cache_dtype_override=dtype_override,
            )
        except ValueError as exc:
            print("error: %s" % exc, file=sys.stderr)
            print("presets: %s" % ", ".join(_servable_dtypes()), file=sys.stderr)
            return 2
        # Update GIGAKV_PROFILE & clear stale legacy profile/dtype aliases so plugin.register()
        # does not re-apply an old profile (e.g. Docker ENV GIGAKV_PROFILE=agent-parallel-longctx).
        target_env["GIGAKV_PROFILE"] = str(profile_info["profile"])
        target_env.pop("MANIFOLD_KV_PROFILE", None)
        target_env.pop("GIGA_KV", None)
        profile_info["env"]["GIGAKV_PROFILE"] = str(profile_info["profile"])
        raw_dtype = str(profile_info["kv_cache_dtype"])
    elif env_profile is not None:
        dtype_override = cli_dtype or env_dtype
        # Preserve legacy VLLM_MANIFOLD_AUTO_ABSORB_RV when GIGAKV_AUTO_ABSORB_RV is unset
        legacy_absorb = _env_nonempty(target_env, "VLLM_MANIFOLD_AUTO_ABSORB_RV")
        primary_absorb = _env_nonempty(target_env, "GIGAKV_AUTO_ABSORB_RV")
        # Clear whitespace-only profile keys so overwrite=False populates defaults
        for k_chk in ("GIGAKV_DTYPE", DTYPE_ENV_VAR, "GIGAKV_AUTO_ABSORB_RV"):
            if k_chk in target_env and not str(target_env[k_chk]).strip():
                target_env.pop(k_chk, None)
        try:
            profile_info = apply_profile(
                env_profile,
                environ=target_env,
                overwrite=False,
                kv_cache_dtype_override=dtype_override,
            )
        except ValueError as exc:
            print("error: %s" % exc, file=sys.stderr)
            print("profiles: %s" % ", ".join(available_profiles()), file=sys.stderr)
            return 2
        if primary_absorb is None and legacy_absorb is not None:
            target_env["GIGAKV_AUTO_ABSORB_RV"] = legacy_absorb
            profile_info["env"]["GIGAKV_AUTO_ABSORB_RV"] = legacy_absorb
        raw_dtype = str(profile_info["kv_cache_dtype"])
    else:
        raw_dtype = cli_dtype or env_dtype or DEFAULT_DTYPE

    try:
        dtype = preset_name_for_dtype(raw_dtype)
    except ValueError as exc:
        print("error: %s" % exc, file=sys.stderr)
        print("presets: %s" % ", ".join(_servable_dtypes()), file=sys.stderr)
        return 2

    servable = _servable_dtypes()
    if dtype not in servable:
        print(
            "error: %r is a research-only codec preset with no vLLM attention backend" % dtype,
            file=sys.stderr,
        )
        print("servable presets: %s" % ", ".join(servable), file=sys.stderr)
        return 2

    if not model:
        parser.error("MODEL is required unless --list-kv-cache-dtypes is used")
    assert model is not None

    cli_overrides: dict[str, str] = {}

    def _set_override(env_k: str, env_v: str) -> None:
        target_env[env_k] = env_v
        cli_overrides[env_k] = env_v
        if profile_info is not None:
            profile_info["env"][env_k] = env_v

    if ns.anchor_page_16:
        _set_override("VLLM_MANIFOLD_ANCHOR_PAGE_16", "1")
    if ns.skip_l0_keys:
        _set_override("MANIFOLD_KV_SKIP_L0_KEYS", "1")
    if ns.value_coherence:
        _set_override("VLLM_MANIFOLD_VALUE_COHERENCE", "1")
    if ns.dual_band_dc:
        _set_override("VLLM_MANIFOLD_DUAL_BAND_DC", "1")
    if ns.auto_demote:
        _set_override("VLLM_MANIFOLD_AUTO_DEMOTE", "1")
    if ns.demote_high_water is not None:
        _set_override("VLLM_MANIFOLD_DEMOTE_HIGH_WATER", str(ns.demote_high_water))
    if ns.protected_recent_turns is not None:
        _set_override("VLLM_MANIFOLD_PROTECTED_RECENT_TURNS", str(ns.protected_recent_turns))
    if ns.protected_recent_pages is not None:
        _set_override("VLLM_MANIFOLD_PROTECTED_RECENT_PAGES", str(ns.protected_recent_pages))
    if ns.max_demote_tier is not None:
        _set_override("VLLM_MANIFOLD_MAX_DEMOTE_TIER", ns.max_demote_tier)
        _set_override(
            "VLLM_MANIFOLD_ALLOW_K2_DEMOTE",
            "1" if ns.max_demote_tier == "k2v2" else "0",
        )
    if ns.absorbed_rv:
        _set_override("GIGAKV_ABSORBED_RV", "1")
        _set_override("MANIFOLD_KV_ABSORBED_RV", "1")
    if ns.rotation is not None:
        _set_override("VLLM_MANIFOLD_ROTATION", ns.rotation)

    tp_size = _extract_tp_from_passthrough(vllm_passthrough)
    pp_size = _extract_pp_from_passthrough(vllm_passthrough)
    cluster_gpus = tp_size * pp_size
    vllm_argv = build_vllm_argv(model, dtype, vllm_passthrough)
    if ns.dry_run:
        if profile_info is not None:
            n_layers, n_kv_heads, head_dim = _probe_model_kv_geometry(model)
            per_gpu_gib = _default_kv_budget_gib(ns.kv_budget_gib)
            budget_gib = per_gpu_gib if ns.kv_budget_gib is not None else round(per_gpu_gib * cluster_gpus, 2)
            rep = kv_capacity_report(
                dtype,
                num_layers=n_layers,
                num_kv_heads=n_kv_heads,
                head_dim=head_dim,
                kv_budget_gib=budget_gib,
            )
            print(
                format_kv_capacity_report(
                    rep, profile=profile_info["profile"], env=target_env
                )
            )
            env_prefix = " ".join(
                "%s=%s" % (k, _shell_quote(str(v)))
                for k, v in profile_info["env"].items()
            )
        else:
            env_pairs = [(DTYPE_ENV_VAR, dtype), *cli_overrides.items()]
            env_prefix = " ".join(
                "%s=%s" % (k, _shell_quote(str(v))) for k, v in env_pairs
            )
        print(
            "%s vllm %s"
            % (env_prefix, " ".join(_shell_quote(a) for a in vllm_argv))
        )
        return 0

    if not have_vllm():
        print(INSTALL_HINT, file=sys.stderr)
        print("presets: %s" % ", ".join(servable), file=sys.stderr)
        return 2

    n_layers, n_kv_heads, head_dim = _probe_model_kv_geometry(model)
    per_gpu_gib = _default_kv_budget_gib(ns.kv_budget_gib)
    budget_gib = per_gpu_gib if ns.kv_budget_gib is not None else round(per_gpu_gib * cluster_gpus, 2)
    rep = kv_capacity_report(
        dtype,
        num_layers=n_layers,
        num_kv_heads=n_kv_heads,
        head_dim=head_dim,
        kv_budget_gib=budget_gib,
    )
    print(
        format_kv_capacity_report(
            rep,
            profile=profile_info["profile"] if profile_info is not None else None,
            env=os.environ,
        )
    )

    return _launch(vllm_argv, dtype)


def _shell_quote(arg: str) -> str:
    """Quote `arg` for display only."""
    if arg and all(c.isalnum() or c in "-_/=.:,@" for c in arg):
        return arg
    return "'%s'" % arg.replace("'", "'\\''")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
