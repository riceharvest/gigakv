# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ManifoldKV-v2 format, BlockPool tail ring, store, unpack, and split-K decode ops.

Planar head-major sub-block layout `(num_blocks, n_sub, Hk, sub_bytes)`:
  [ k_codes (sub_blk * pack_d) | v_codes (sub_blk * pack_d)
  | k_sc (sub_blk * 2 B: bit 15 = DC gate, bits 0..14 = FP16 scale)
  | v_sc (sub_blk * 2 B) | k_mu (2*D B fp16) | v_mu (2*D B fp16) | pad ]
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import os
import re
import threading
import weakref
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except Exception:
    HAVE_TRITON = False

NUM_EXACT_SINKS = 4
TAIL_SUB_BLK = 64
ANCHOR_PAGE_SIZE = 16
ANCHOR_MACRO_PERIOD = 4
MAX_BP_TAIL_BLOCKS = 8
MAX_BP_SPEC_TAIL_BLOCKS = 16
DEFAULT_DEQUANT_SLAB_TOKENS = 2048
MAX_DEQUANT_SLAB_TOKENS = 4096
DEFAULT_DEQUANT_SLAB_BYTES = 16 * 1024 * 1024  # 16 MiB K+V BF16 combined
MAX_DEQUANT_SLAB_BYTES = 32 * 1024 * 1024      # 32 MiB absolute hard ceiling


def resolve_dequant_slab_bytes(max_slab_bytes: int | None = None) -> int:
    """Return the strictly bounded byte budget for the single shared BF16 prefill slab.

    Defaults to 16 MiB (4096 tokens for Hk=8, D=128) and is strictly capped at <= 32 MiB
    regardless of `max_model_len` or hostile env values.
    """
    cap = MAX_DEQUANT_SLAB_BYTES
    if max_slab_bytes is not None and int(max_slab_bytes) > 0:
        cap = min(cap, int(max_slab_bytes))
    env_mib = os.environ.get("VLLM_MANIFOLD_DEQUANT_SLAB_MIB", "").strip()
    if env_mib:
        try:
            f_mib = float(env_mib)
            if math.isfinite(f_mib) and f_mib > 0.0:
                mib = int(f_mib)
                if mib > 0:
                    return min(max(1024 * 1024, mib * 1024 * 1024), cap)
        except (ValueError, OverflowError):
            pass
    return min(DEFAULT_DEQUANT_SLAB_BYTES, cap)


def resolve_dequant_slab_tokens(
    max_num_batched_tokens: int | None = None,
    *,
    block_size: int = 64,
    requested: int | None = None,
    num_kv_heads: int | None = None,
    head_size: int | None = None,
    max_slab_bytes: int | None = None,
) -> int:
    """Return a strictly bounded dequant slab size (in tokens), ALWAYS <= 4096,
    capped to `max_num_batched_tokens` when provided, and capped to <= 16-32 MiB
    total BF16 K+V bytes when `(num_kv_heads, head_size)` are provided.
    Never scales with `max_model_len`."""
    cap = MAX_DEQUANT_SLAB_TOKENS
    if max_num_batched_tokens is not None and int(max_num_batched_tokens) > 0:
        cap = min(cap, int(max_num_batched_tokens))
    bs = max(1, int(block_size))
    if (
        num_kv_heads is not None
        and head_size is not None
        and int(num_kv_heads) > 0
        and int(head_size) > 0
    ):
        byte_cap = resolve_dequant_slab_bytes(max_slab_bytes)
        bytes_per_tok = 2 * int(num_kv_heads) * int(head_size) * 2  # K + V BF16
        tok_by_bytes = max(1, byte_cap // max(1, bytes_per_tok))
        if tok_by_bytes >= bs:
            tok_by_bytes = (tok_by_bytes // bs) * bs
        cap = min(cap, tok_by_bytes)
    env_raw = os.environ.get("VLLM_MANIFOLD_DEQUANT_SLAB_TOKENS", "").strip()
    if env_raw.isascii() and env_raw.isdigit() and int(env_raw) > 0:
        target = min(int(env_raw), cap)
    elif requested is not None and int(requested) > 0:
        target = min(int(requested), cap)
    elif max_num_batched_tokens is not None and int(max_num_batched_tokens) > 0:
        target = cap
    elif num_kv_heads is not None and head_size is not None:
        target = cap
    else:
        target = min(DEFAULT_DEQUANT_SLAB_TOKENS, cap)
    if target >= bs:
        target = (target // bs) * bs
    return max(1, min(target, cap, MAX_DEQUANT_SLAB_TOKENS))
LM_DELTA: dict[int, float] = {
    2: 0.11748021,
    3: 0.03454184,
    4: 0.00949700,
    5: 0.00250467,
}
S4D_DELTA: float = 0.0986
S4D_DEBIASED_GAIN: float = 1.0 / (1.0 - S4D_DELTA)
TIER_K4V4: int = 0
TIER_K4V2: int = 1
TIER_K2V2: int = 2

# Positive halves of symmetric N(0, 1) Lloyd-Max centroids:
# - 2b, 3b, 5b (default FP16-MMA): exact continuous Max-1960 centroids.
# - 4b (unified across CPU/FP16-MMA/FP8-MMA): provably DP-optimal float8_e4m3fn grid
#   with zero-op scale folding `alpha_4 = 1.0915` (all 8 levels exact in E4M3FN, FP16,
#   BF16, FP32; -0.030 dB vs continuous LM vs -0.202 dB naive E4M3 rounding).
_POS_CB: dict[int, tuple[float, ...]] = {
    2: (0.375, 1.25),
    3: (0.24509416, 0.75600525, 1.34390927, 2.15194567),
    4: (0.140625, 0.40625, 0.6875, 1.0, 1.375, 1.75, 2.25, 3.0),
    5: (
        0.0658897,
        0.1980518,
        0.3313783,
        0.4666995,
        0.6049336,
        0.7471357,
        0.8945651,
        1.0487833,
        1.2118044,
        1.3863403,
        1.5762281,
        1.7872332,
        2.0287284,
        2.3177394,
        2.6911196,
        3.2607325,
    ),
}
_POS_CB_ALPHA: dict[int, float] = {2: 0.8275857, 3: 1.0, 4: 1.0915, 5: 1.0}

# Continuous Max-1960 2-bit centroids (opt-in via GIGAKV_2B_CODEBOOK=lm2).
_POS_CB_2B_LM: tuple[float, ...] = (0.45278004, 1.51041761)

# Continuous Max-1960 4-bit centroids (opt-in via GIGAKV_4B_CODEBOOK=lm4 for A/B).
_POS_CB_4B_LM: tuple[float, ...] = (
    0.1283978,
    0.3880492,
    0.6567580,
    0.9423438,
    1.2561598,
    1.6180494,
    2.0690169,
    2.7325926,
)

# DP-optimal 5-bit float8_e4m3fn codebook (used atomically for both encode & decode
# when GIGAKV_5B_FP8_MMA=1; cuts 5b E4M3 codebook penalty 5.4x vs naive rounding).
_POS_CB_5B_E4M3: tuple[float, ...] = (
    0.0859375,
    0.25,
    0.4375,
    0.625,
    0.8125,
    1.0,
    1.25,
    1.5,
    1.75,
    2.0,
    2.25,
    2.5,
    2.75,
    3.25,
    3.75,
    4.5,
)
_POS_CB_5B_E4M3_ALPHA: float = 1.3930

_LM_CACHE: dict[tuple[int, str, bool], tuple[torch.Tensor, torch.Tensor]] = {}
_CB_FP16_CACHE: dict[tuple[int, str, bool], torch.Tensor] = {}
_CB_BF16_CACHE: dict[tuple[int, str, bool], torch.Tensor] = {}
_CB_FP8_CACHE: dict[tuple[int, str, bool], torch.Tensor] = {}
_UNPACK_CB5_CACHE: dict[tuple[str, int | None, bool], torch.Tensor] = {}
_S4D_SHAPES_CACHE: dict[str, torch.Tensor] = {}
_S4D_LUT_F32_CACHE: dict[str, torch.Tensor] = {}
_S4D_LUT_FP16_CACHE: dict[str, torch.Tensor] = {}
_S4D_LUT_FP8_CACHE: dict[str, torch.Tensor] = {}
_S4D_SWAR_FP8_CACHE: dict[str, torch.Tensor] = {}
_S4D_SWAR_FP16_CACHE: dict[str, torch.Tensor] = {}
_S4D_SWAR_F32_CACHE: dict[str, torch.Tensor] = {}
_RHT2_SIGNS_CACHE: dict[tuple[int, str, int], tuple[torch.Tensor, torch.Tensor]] = {}
_SM_COUNT_CACHE: dict[int, int] = {}
_SM_MAJOR_CACHE: dict[int, int] = {}
_SM_SMEM_OPTIN_CACHE: dict[int, int] = {}
_FP8_MMA_CAP_CACHE: dict[int, bool] = {}

# Optional constant scale factor `alpha` folded into FP8-E4M3FN LUT centroids (and
# cancelled via `1/alpha` in `_manifold_paged_decode_fp8mma_kernel` at zero inner-loop cost).
_CB_FP8_SCALE: dict[int, float] = {2: 1.0, 3: 1.0, 4: 1.0, 5: 1.0}

# Signed-4D 16-Shape (S4D-2b) positive-orthant codebook (exact 2.00 bpw):
#   byte = (sign_bits << 4) | shape_idx, bit (4+j)=1 iff coord j < 0.
_S4D_PARAMS: tuple[float, ...] = (
    0.3606643,  # a0: orbit 0 (1)
    0.4364638,  # b0: orbit 1 low
    1.1860672,  # b1: orbit 1 spike (4)
    0.5284678,  # c0: orbit 2 low
    1.4812199,  # c1: orbit 2 double spike (6)
    0.5920911,  # d0: orbit 3 low
    2.3034594,  # d1: orbit 3 tall spike (4)
    1.4932555,  # e0: orbit 4 outer shell (1)
)
_R_CAST_CACHE: dict[
    tuple[int, str, torch.dtype],
    tuple[weakref.ReferenceType[torch.Tensor], int, torch.Tensor],
] = {}
_R_T_CAST_CACHE: dict[
    tuple[int, str, torch.dtype],
    tuple[weakref.ReferenceType[torch.Tensor], int, torch.Tensor],
] = {}
_R_KV_PAIR_CACHE: dict[
    tuple[int, int, str, torch.dtype],
    tuple[
        weakref.ReferenceType[torch.Tensor],
        weakref.ReferenceType[torch.Tensor],
        int,
        int,
        torch.Tensor,
    ],
] = {}
# Weakref-backed registry of live cast/pair buffers derived from each R tensor so
# multi-step RLHF refreshes update CUDA-graph-captured buffers in-place even after
# `_R_CAST_CACHE`/`_R_KV_PAIR_CACHE` have been cleared (#398 #2).
_R_DERIVED_BUFS: dict[
    int,
    tuple[
        weakref.ReferenceType[torch.Tensor],
        list[tuple[weakref.ReferenceType[torch.Tensor], str]],
    ],
] = {}
_DUAL_BAND_QAB_CACHE: dict[
    tuple[object, ...],
    tuple[object, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
] = {}


_RHT_MATRIX_CACHE: dict[tuple[int, str, int, bool], torch.Tensor] = {}
_CACHE_LOCK = threading.RLock()


def _parse_env_bool(*names: str, default: bool = False) -> bool:
    """Parse boolean env vars in precedence order (first non-empty valid value wins).

    Accepts `1/true/yes/on` -> True and `0/false/no/off` -> False consistently across
    `vllm_ops.py`, `plugin.py`, `vllm_attn_backend.py`, and `codec.py`.
    """
    for name in names:
        raw = os.environ.get(name, "").strip().lower()
        if not raw:
            continue
        if raw in ("1", "true", "yes", "on"):
            return True
        if raw in ("0", "false", "no", "off"):
            return False
    return bool(default)


def _rocm_gcn_arch(device: torch.device | str | None = None) -> str:
    if not _is_rocm_hip():
        return ""
    try:
        dev = _canon_device(device) if device is not None else torch.device("cuda", torch.cuda.current_device())
        if dev.type != "cuda":
            return ""
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        return str(getattr(props, "gcnArchName", "") or "").lower()
    except Exception:
        return ""


def _is_rocm_fnuz(device: torch.device | str | None = None) -> bool:
    """True on AMD ROCm CDNA3 (MI300X/MI325X `gfx94*`) whose FP8 format is `e4m3fnuz`."""
    if not _is_rocm_hip():
        return False
    arch = _rocm_gcn_arch(device)
    if "gfx94" in arch:
        return True
    if "gfx95" in arch or "gfx12" in arch:
        return False
    # Fallback via device capability if gcnArchName is absent on older PyTorch builds
    try:
        dev = _canon_device(device) if device is not None else torch.device("cuda", torch.cuda.current_device())
        if dev.type == "cuda":
            idx = dev.index if dev.index is not None else torch.cuda.current_device()
            cap = torch.cuda.get_device_capability(idx)
            return cap == (9, 4)
    except Exception:
        pass
    return False


def platform_fp8_dtype(
    device: torch.device | str | None = None,
) -> tuple[torch.dtype, float]:
    """Return `(fp8_dtype, fp8_max)` for the active device (`float8_e4m3fnuz, 240.0` on
    AMD MI300X/MI325X `gfx94*`; OCP `float8_e4m3fn, 448.0` on CUDA/CPU/`gfx95*`/`gfx12*`)."""
    if _is_rocm_fnuz(device) and hasattr(torch, "float8_e4m3fnuz"):
        return torch.float8_e4m3fnuz, 240.0
    return torch.float8_e4m3fn, 448.0


def _rocm_triton_extra(
    device: torch.device,
    *,
    block_m: int = 16,
    head_dim: int = 128,
    uses_dot: bool = True,
) -> dict[str, object]:
    """Return AMD ROCm CDNA3/4 safe Triton launch options (`num_stages` + `matrix_instr_nonkdim`)."""
    if not _is_rocm_hip() or device.type != "cuda":
        return {}
    arch = _rocm_gcn_arch(device)
    is_cdna4 = "gfx95" in arch
    extra: dict[str, object] = {
        "num_stages": (2 if (is_cdna4 and head_dim <= 256) else 1)
    }
    if uses_dot and block_m <= 16 and (not arch or "gfx9" in arch):
        extra["matrix_instr_nonkdim"] = 16
    return extra


def _triton_launch_extra(
    device: torch.device,
    *,
    num_stages: int | None = None,
    num_warps: int | None = None,
    block_m: int = 16,
    head_dim: int = 128,
    uses_dot: bool = True,
) -> dict[str, object]:
    """Merge default launch options with ROCm overrides without duplicate kwargs."""
    extra: dict[str, object] = {}
    if num_warps is not None:
        extra["num_warps"] = num_warps
    if num_stages is not None:
        extra["num_stages"] = num_stages
    extra.update(
        _rocm_triton_extra(
            device, block_m=block_m, head_dim=head_dim, uses_dot=uses_dot
        )
    )
    return extra


def _sanitize_tail_cast(x: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
    """Sanitize NaN/Inf to 0.0 and clamp finite values to FP16 range when targeting FP16."""
    xf = torch.nan_to_num(x.float(), nan=0.0, posinf=0.0, neginf=0.0)
    if target_dtype == torch.float16:
        xf = xf.clamp(-65504.0, 65504.0)
    return xf.to(target_dtype)


_NULL_CTX = contextlib.nullcontext()


def _ensure_triton_driver_for_device(dev: torch.device) -> None:
    """Ensure Intel XPU IGC workaround & Triton active driver match `dev.type`.

    1. On Intel XPU (Battlemage/Arc IGC), `libigc.so` auto-vectorizer packs 8 scalar
       `i1` predicates into `<8 x i1>` for `select <8 x i1>`, which divides by
       `sizeof(i1) == 0` (`SIGFPE` / `ZE_RESULT_ERROR_MODULE_BUILD_FAILURE`) in
       `IGC::EmitPass::emitInsert`. Disabling only `VectorizerAllowSelect` keeps full
       `-O2` optimization and non-select vectorization intact.
    2. On hybrid multi-vendor workstations (e.g. NVIDIA + Intel Arc B70), Triton's
       default driver discovery raises `RuntimeError: 2 active drivers`; lazily bind
       the matching driver for `dev.type` only when `_active` is unset.
    """
    if not HAVE_TRITON:
        return
    if dev.type == "xpu":
        os.environ.setdefault("IGC_VectorizerAllowSelect", "0")
    try:
        drv = triton.runtime.driver
        if getattr(drv, "_active", None) is not None:
            return
        try:
            _ = drv.active
            return
        except RuntimeError as exc:
            if "active drivers" not in str(exc):
                raise
        if dev.type == "xpu":
            from triton.backends.intel.driver import XPUDriver

            drv.set_active(XPUDriver())
        elif dev.type == "cuda":
            if _is_rocm_hip():
                from triton.backends.amd.driver import HIPDriver

                drv.set_active(HIPDriver())
            else:
                from triton.backends.nvidia.driver import CudaDriver

                drv.set_active(CudaDriver())
    except Exception:  # noqa: BLE001
        pass


def _device_ctx(device: torch.device | str) -> contextlib.AbstractContextManager[object]:
    """Return a zero-overhead device context manager for Triton kernel launches
    when `device` differs from the active CUDA/XPU current device."""
    if isinstance(device, torch.device):
        dev = device
    else:
        dev = _canon_device(device)
    _ensure_triton_driver_for_device(dev)
    if dev.type == "cuda":
        idx = dev.index
        if idx is not None and idx != torch.cuda.current_device():
            return torch.cuda.device(idx)
    elif dev.type == "xpu":
        xpu_mod = getattr(torch, "xpu", None)
        if xpu_mod is not None and xpu_mod.is_available():
            idx = dev.index if dev.index is not None else 0
            if idx != xpu_mod.current_device():
                return xpu_mod.device(idx)
    return _NULL_CTX


def clear_device_caches(device: torch.device | str | None = None) -> None:
    """Clear global GPU/CPU caches in `vllm_ops` (optionally scoped to one device)."""
    dev_str = str(_canon_device(device)) if device is not None else None
    dev_idx = _canon_device(device).index if device is not None else None
    with _CACHE_LOCK:
        for d in (
            _LM_CACHE,
            _CB_FP16_CACHE,
            _CB_BF16_CACHE,
            _CB_FP8_CACHE,
            _RHT2_SIGNS_CACHE,
            _RHT_MATRIX_CACHE,
            _R_CAST_CACHE,
            _R_T_CAST_CACHE,
            _R_KV_PAIR_CACHE,
            _DUAL_BAND_QAB_CACHE,
        ):
            if dev_str is None:
                d.clear()
            else:
                for k in [k for k in d if dev_str in k]:
                    d.pop(k, None)
        for d_str in (
            _S4D_SHAPES_CACHE,
            _S4D_LUT_F32_CACHE,
            _S4D_LUT_FP16_CACHE,
            _S4D_LUT_FP8_CACHE,
            _S4D_SWAR_FP8_CACHE,
            _S4D_SWAR_FP16_CACHE,
            _S4D_SWAR_F32_CACHE,
        ):
            if dev_str is None:
                d_str.clear()
            else:
                d_str.pop(dev_str, None)
        if dev_str is None:
            _R_DERIVED_BUFS.clear()
            _UNPACK_CB5_CACHE.clear()
            _SM_COUNT_CACHE.clear()
            _SM_MAJOR_CACHE.clear()
            _SM_SMEM_OPTIN_CACHE.clear()
            _FP8_MMA_CAP_CACHE.clear()
            _DEFAULT_16BIT_CACHE.clear()
        else:
            dev_t = _canon_device(device) if device is not None else None
            if dev_t is not None:
                for k in [k for k in _UNPACK_CB5_CACHE if k[0] == dev_t.type and k[1] == dev_t.index]:
                    _UNPACK_CB5_CACHE.pop(k, None)
                if dev_t.index is not None:
                    _DEFAULT_16BIT_CACHE.pop((dev_t.type, dev_t.index), None)
            if dev_idx is not None:
                _SM_COUNT_CACHE.pop(dev_idx, None)
                _SM_MAJOR_CACHE.pop(dev_idx, None)
                _SM_SMEM_OPTIN_CACHE.pop(dev_idx, None)
                _FP8_MMA_CAP_CACHE.pop(dev_idx, None)


def _reset_caches_after_fork() -> None:
    global _CACHE_LOCK
    _CACHE_LOCK = threading.RLock()
    clear_device_caches(None)
    _ABSORBED_STORAGE_REFS.clear()


if hasattr(os, "register_at_fork"):
    try:
        os.register_at_fork(after_in_child=_reset_caches_after_fork)
    except Exception:
        pass


def _canon_device(device: torch.device | str) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cuda", 0)
    if dev.type == "xpu" and dev.index is None:
        xpu_mod = getattr(torch, "xpu", None)
        if xpu_mod is not None and xpu_mod.is_available():
            return torch.device("xpu", xpu_mod.current_device())
        return torch.device("xpu", 0)
    return dev


def _canon_device_key(device: torch.device | str) -> str:
    return str(_canon_device(device))


def _device_supports_fp64(device: torch.device | str) -> bool:
    dev = _canon_device(device)
    if dev.type == "mps":
        return False
    if dev.type != "xpu":
        return True
    xpu_mod = getattr(torch, "xpu", None)
    if xpu_mod is None or not xpu_mod.is_available():
        return False
    try:
        idx = dev.index if dev.index is not None else xpu_mod.current_device()
        props = xpu_mod.get_device_properties(idx)
        return bool(getattr(props, "has_fp64", False))
    except Exception:
        return False


def _tensor_version(t: torch.Tensor) -> int:
    """Safely read `t._version` without raising on `torch.inference_mode()` tensors."""
    if t.is_inference():
        return -1
    try:
        return int(getattr(t, "_version", 0))
    except Exception:
        return -1


def _inplace_copy_weight(dst: torch.Tensor, src: torch.Tensor) -> None:
    """In-place copy `src` into `dst`, matching `dst.is_inference()` so both normal
    and `torch.inference_mode()` model weights/buffers update safely without RuntimeError."""
    if dst.is_inference():
        with torch.inference_mode(True):
            dst.copy_(src.detach().to(device=dst.device, dtype=dst.dtype))
    else:
        with torch.inference_mode(False), torch.no_grad():
            dst.copy_(src.detach().to(device=dst.device, dtype=dst.dtype))


_DEFAULT_16BIT_CACHE: dict[tuple[str, int], torch.dtype] = {}


def _default_16bit_dtype(device: torch.device | str) -> torch.dtype:
    """Return `torch.float16` on GPUs without native BF16 (`sm_70`/`sm_75`, non-BF16 ROCm, A770), else `bfloat16`."""
    dev = device if isinstance(device, torch.device) else _canon_device(device)
    if dev.type == "cuda":
        idx = (
            dev.index
            if dev.index is not None
            else (torch.cuda.current_device() if torch.cuda.is_available() else 0)
        )
        key = ("cuda", idx)
        dt = _DEFAULT_16BIT_CACHE.get(key)
        if dt is not None:
            return dt
        if _is_rocm_hip():
            fn = getattr(torch.cuda, "is_bf16_supported", None)
            dt = torch.bfloat16
            if callable(fn):
                try:
                    if not fn():
                        dt = torch.float16
                except Exception:
                    pass
        else:
            maj = _get_sm_major(torch.device("cuda", idx))
            dt = torch.float16 if (0 < maj < 8) else torch.bfloat16
        _DEFAULT_16BIT_CACHE[key] = dt
        return dt
    if dev.type == "xpu":
        xpu_mod = getattr(torch, "xpu", None)
        idx = (
            dev.index
            if dev.index is not None
            else (xpu_mod.current_device() if (xpu_mod is not None and xpu_mod.is_available()) else 0)
        )
        key = ("xpu", idx)
        dt = _DEFAULT_16BIT_CACHE.get(key)
        if dt is not None:
            return dt
        dt = torch.bfloat16
        if xpu_mod is not None:
            fn = getattr(xpu_mod, "is_bf16_supported", None)
            if callable(fn):
                try:
                    if not fn():
                        dt = torch.float16
                except Exception:
                    pass
            if dt == torch.bfloat16:
                try:
                    # Client Arc A770 has known BF16 accuracy issues (mirrors vLLM XPUPlatform)
                    if "a770" in str(xpu_mod.get_device_name(idx)).lower():
                        dt = torch.float16
                except Exception:
                    pass
        _DEFAULT_16BIT_CACHE[key] = dt
        return dt
    return torch.bfloat16


def _is_graph_capturing(device: torch.device) -> bool:
    dev = _canon_device(device)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            return False
        cur = torch.cuda.current_device()
        if dev.index is not None and dev.index != cur:
            with torch.cuda.device(dev.index):
                return bool(torch.cuda.is_current_stream_capturing())
        return bool(torch.cuda.is_current_stream_capturing())
    if dev.type == "xpu":
        xpu_mod = getattr(torch, "xpu", None)
        fn = getattr(xpu_mod, "is_current_stream_capturing", None)
        if fn is None:
            return False
        cur = xpu_mod.current_device() if xpu_mod is not None and xpu_mod.is_available() else None
        if dev.index is not None and cur is not None and dev.index != cur:
            with xpu_mod.device(dev.index):
                return bool(fn())
        return bool(fn())
    return False


def _register_r_derived_buf(R: torch.Tensor, out: torch.Tensor, kind: str) -> None:
    """Record a weakref to `out` under `R` (caller holds `_CACHE_LOCK`)."""
    rid = id(R)
    entry = _R_DERIVED_BUFS.get(rid)
    if entry is not None and entry[0]() is R:
        ref_r, bufs = entry
        alive: list[tuple[weakref.ReferenceType[torch.Tensor], str]] = []
        seen = False
        for br, bk in bufs:
            b = br()
            if b is None:
                continue
            if b is out and bk == kind:
                seen = True
            alive.append((br, bk))
        if not seen:
            alive.append((weakref.ref(out), kind))
        if len(alive) > 32:
            alive = alive[-32:]
        _R_DERIVED_BUFS[rid] = (ref_r, alive)
        return
    if len(_R_DERIVED_BUFS) >= 512:
        dead = [k for k, (rr, _) in _R_DERIVED_BUFS.items() if rr() is None]
        for k in dead:
            _R_DERIVED_BUFS.pop(k, None)
        while len(_R_DERIVED_BUFS) >= 512:
            _R_DERIVED_BUFS.pop(next(iter(_R_DERIVED_BUFS)))

    def _cleanup_rd(_r: object, _k: int = rid) -> None:
        with _CACHE_LOCK:
            cur = _R_DERIVED_BUFS.get(_k)
            if cur is not None and cur[0] is _r:
                _R_DERIVED_BUFS.pop(_k, None)

    _R_DERIVED_BUFS[rid] = (weakref.ref(R, _cleanup_rd), [(weakref.ref(out), kind)])


def _cast_r(R: torch.Tensor, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    dev = _canon_device(device)
    if _canon_device(R.device) == dev and R.dtype == dtype and R.is_contiguous():
        return R
    key = (id(R), str(dev), dtype)
    r_ver = _tensor_version(R)
    with _CACHE_LOCK:
        entry = _R_CAST_CACHE.get(key)
        if entry is not None and entry[0]() is R:
            ref, saved_ver, cached_out = entry
            if saved_ver == r_ver:
                return cached_out
            # In-place update on R._version change preserves CUDA-graph pointer stability!
            _inplace_copy_weight(cached_out, R)
            _R_CAST_CACHE[key] = (ref, r_ver, cached_out)
            return cached_out
    with torch.inference_mode(False), torch.no_grad():
        out = R.detach().to(device=dev, dtype=dtype).contiguous()
    if _is_graph_capturing(dev):
        return out
    with _CACHE_LOCK:
        if len(_R_CAST_CACHE) >= 256:
            dead = [k for k, (ref, _, _) in _R_CAST_CACHE.items() if ref() is None]
            for k in dead:
                _R_CAST_CACHE.pop(k, None)
            while len(_R_CAST_CACHE) >= 256:
                _R_CAST_CACHE.pop(next(iter(_R_CAST_CACHE)))

        def _cleanup_r(_r: object, _k: tuple[int, str, torch.dtype] = key) -> None:
            with _CACHE_LOCK:
                cur = _R_CAST_CACHE.get(_k)
                if cur is not None and cur[0] is _r:
                    _R_CAST_CACHE.pop(_k, None)

        _R_CAST_CACHE[key] = (weakref.ref(R, _cleanup_r), r_ver, out)
        _register_r_derived_buf(R, out, "cast")
    return out


def _cast_r_t(
    R: torch.Tensor, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    dev = _canon_device(device)
    key = (id(R), str(dev), dtype)
    r_ver = _tensor_version(R)
    with _CACHE_LOCK:
        entry = _R_T_CAST_CACHE.get(key)
        if entry is not None and entry[0]() is R:
            ref, saved_ver, cached_out = entry
            if saved_ver == r_ver:
                return cached_out
            _inplace_copy_weight(cached_out, R.detach().T)
            _R_T_CAST_CACHE[key] = (ref, r_ver, cached_out)
            return cached_out
    with torch.inference_mode(False), torch.no_grad():
        out = R.detach().to(device=dev, dtype=dtype).T.contiguous()
    if _is_graph_capturing(dev):
        return out
    with _CACHE_LOCK:
        if len(_R_T_CAST_CACHE) >= 256:
            dead = [k for k, (ref, _, _) in _R_T_CAST_CACHE.items() if ref() is None]
            for k in dead:
                _R_T_CAST_CACHE.pop(k, None)
            while len(_R_T_CAST_CACHE) >= 256:
                _R_T_CAST_CACHE.pop(next(iter(_R_T_CAST_CACHE)))

        def _cleanup_rt(_r: object, _k: tuple[int, str, torch.dtype] = key) -> None:
            with _CACHE_LOCK:
                cur = _R_T_CAST_CACHE.get(_k)
                if cur is not None and cur[0] is _r:
                    _R_T_CAST_CACHE.pop(_k, None)

        _R_T_CAST_CACHE[key] = (weakref.ref(R, _cleanup_rt), r_ver, out)
        _register_r_derived_buf(R, out, "cast_t")
    return out


def _cast_r_kv_pair(
    R_k: torch.Tensor,
    R_v: torch.Tensor,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return cached `[2, D, D]` stacked `(R_k, R_v)` for single-launch bmm rotation."""
    dev = _canon_device(device)
    key = (id(R_k), id(R_v), str(dev), dtype)
    rk_ver = _tensor_version(R_k)
    rv_ver = _tensor_version(R_v)
    with _CACHE_LOCK:
        entry = _R_KV_PAIR_CACHE.get(key)
        if entry is not None and entry[0]() is R_k and entry[1]() is R_v:
            r1, r2, sv1, sv2, cached_out = entry
            if sv1 == rk_ver and sv2 == rv_ver:
                return cached_out
            rk_u = _cast_r(R_k, dev, dtype)
            rv_u = _cast_r(R_v, dev, dtype)
            _inplace_copy_weight(cached_out[0], rk_u)
            _inplace_copy_weight(cached_out[1], rv_u)
            _R_KV_PAIR_CACHE[key] = (r1, r2, rk_ver, rv_ver, cached_out)
            return cached_out
    rk = _cast_r(R_k, dev, dtype)
    rv = _cast_r(R_v, dev, dtype)
    with torch.inference_mode(False), torch.no_grad():
        out = torch.stack([rk, rv], dim=0).contiguous()
    if _is_graph_capturing(dev):
        return out
    with _CACHE_LOCK:
        if len(_R_KV_PAIR_CACHE) >= 256:
            dead = [
                k
                for k, (r1, r2, _, _, _) in _R_KV_PAIR_CACHE.items()
                if r1() is None or r2() is None
            ]
            for k in dead:
                _R_KV_PAIR_CACHE.pop(k, None)
            while len(_R_KV_PAIR_CACHE) >= 256:
                _R_KV_PAIR_CACHE.pop(next(iter(_R_KV_PAIR_CACHE)))

        def _cleanup_kv(_r: object, _k: tuple[int, int, str, torch.dtype] = key) -> None:
            with _CACHE_LOCK:
                cur = _R_KV_PAIR_CACHE.get(_k)
                if cur is not None and (cur[0] is _r or cur[1] is _r):
                    _R_KV_PAIR_CACHE.pop(_k, None)

        _R_KV_PAIR_CACHE[key] = (
            weakref.ref(R_k, _cleanup_kv),
            weakref.ref(R_v, _cleanup_kv),
            rk_ver,
            rv_ver,
            out,
        )
        _register_r_derived_buf(R_k, out, "pair0")
        _register_r_derived_buf(R_v, out, "pair1")
    return out


def _rotate_kv_pair(
    key: torch.Tensor,
    value: torch.Tensor,
    R_k: torch.Tensor,
    R_v: torch.Tensor,
    work_dtype: torch.dtype,
    *,
    absorbed_rv: bool = False,
    sanitize_v: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate `(key, value)` in ONE batched GEMM launch instead of two standalone GEMMs.

    When `absorbed_rv=True` (`R_v` already absorbed into `W_V`), skips the V rotation GEMM
    completely (and skips extra `v` `nan_to_num`/copy kernels when `sanitize_v=False` since
    Triton store kernels run `_sanitize_f32` in-register!).
    """
    dev = key.device
    k_raw = key if key.dtype == work_dtype else key.to(work_dtype)
    v_raw = value if value.dtype == work_dtype else value.to(work_dtype)
    orig_shape = k_raw.shape
    M = k_raw.numel() // orig_shape[-1]
    D = orig_shape[-1]
    if M == 0:
        return k_raw.contiguous(), v_raw.contiguous()
    # Fast fused Triton sanitize+rotate for GPU (eliminates 2 eager PyTorch kernels
    # `nan_to_num` + `clamp` + 2 intermediate HBM copies per layer while preserving
    # bit-exact NaN/Inf/1e38 clamping).
    on_gpu = dev.type in ("cuda", "xpu")
    can_fused_rot = (
        HAVE_TRITON
        and on_gpu
        and work_dtype in (torch.bfloat16, torch.float16)
        and D in (64, 128)
        and M <= 4096
        and not _is_rocm_hip()
    )
    clamp_lim = 65504.0 if work_dtype == torch.float16 else 1e15

    def _sanitize_tensor(x: torch.Tensor) -> torch.Tensor:
        if HAVE_TRITON and on_gpu and x.is_contiguous() and x.numel() > 0:
            out_s = torch.empty_like(x)
            n_el = x.numel()
            blk = 1024
            with _device_ctx(dev):
                _fused_sanitize_clamp_kernel[(triton.cdiv(n_el, blk),)](
                    x,
                    out_s,
                    n_el,
                    CLAMP_LIM=clamp_lim,
                    BLOCK_N=blk,
                )
            return out_s
        return torch.nan_to_num(
            x, nan=0.0, posinf=65504.0, neginf=-65504.0
        ).clamp(-clamp_lim, clamp_lim)

    def _fused_rot_2d(x_2d: torch.Tensor, r_mat: torch.Tensor) -> torch.Tensor:
        x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
        r_c = r_mat if r_mat.is_contiguous() else r_mat.contiguous()
        out_r = torch.empty((M, D), device=dev, dtype=work_dtype)
        bm = 32 if M >= 64 else 16
        with _device_ctx(dev):
            _fused_sanitize_rotate_kernel[(triton.cdiv(M, bm),)](
                x_c,
                r_c,
                out_r,
                M,
                x_c.stride(0),
                out_r.stride(0),
                HEAD_DIM=D,
                BLOCK_M=bm,
                CLAMP_LIM=clamp_lim,
                num_warps=4,
            )
        return out_r

    if absorbed_rv:
        R_k_mat = _cast_r(R_k, dev, work_dtype)
        if can_fused_rot:
            k_rot = _fused_rot_2d(k_raw.reshape(M, D), R_k_mat).reshape(orig_shape)
        else:
            k_in = _sanitize_tensor(k_raw)
            k_rot = torch.matmul(k_in.reshape(M, D), R_k_mat).reshape(orig_shape).contiguous()
        if not sanitize_v:
            return k_rot, (v_raw if v_raw.stride(-1) == 1 else v_raw.contiguous())
        v_in = _sanitize_tensor(v_raw)
        return k_rot, v_in.contiguous()
    if R_k is R_v or (
        R_k.data_ptr() == R_v.data_ptr()
        and R_k.shape == R_v.shape
        and R_k.stride() == R_v.stride()
        and R_k.dtype == R_v.dtype
    ):
        R_mat = _cast_r(R_v, dev, work_dtype)
        if can_fused_rot:
            k_rot = _fused_rot_2d(k_raw.reshape(M, D), R_mat).reshape(orig_shape)
            v_rot = _fused_rot_2d(v_raw.reshape(M, D), R_mat).reshape(orig_shape)
            return k_rot, v_rot
        k_in = _sanitize_tensor(k_raw)
        v_in = _sanitize_tensor(v_raw)
        # For large prefill chunks (M >= 4096), avoid the 3x peak memory pileup of
        # `cat(2M) + matmul(2M) + split.contiguous(2M)`; two direct matmuls keep peak at 2M.
        if M >= 4096:
            k_rot = torch.matmul(k_in.reshape(M, D), R_mat).reshape(orig_shape)
            v_rot = torch.matmul(v_in.reshape(M, D), R_mat).reshape(orig_shape)
            return k_rot, v_rot
        kv_cat = torch.cat([k_in.reshape(M, D), v_in.reshape(M, D)], dim=0)
        kv_rot = torch.matmul(kv_cat, R_mat)
        del kv_cat
        return (
            kv_rot[:M].reshape(orig_shape).contiguous(),
            kv_rot[M:].reshape(orig_shape).contiguous(),
        )
    if can_fused_rot:
        R_k_mat = _cast_r(R_k, dev, work_dtype)
        R_v_mat = _cast_r(R_v, dev, work_dtype)
        k_rot = _fused_rot_2d(k_raw.reshape(M, D), R_k_mat).reshape(orig_shape)
        v_rot = _fused_rot_2d(v_raw.reshape(M, D), R_v_mat).reshape(orig_shape)
        return k_rot, v_rot
    k_in = _sanitize_tensor(k_raw)
    v_in = _sanitize_tensor(v_raw)
    if M >= 4096:
        R_k_mat = _cast_r(R_k, dev, work_dtype)
        R_v_mat = _cast_r(R_v, dev, work_dtype)
        k_rot = torch.matmul(k_in.reshape(M, D), R_k_mat).reshape(orig_shape)
        v_rot = torch.matmul(v_in.reshape(M, D), R_v_mat).reshape(orig_shape)
        return k_rot, v_rot
    R_pair = _cast_r_kv_pair(R_k, R_v, dev, work_dtype)
    kv_pair = torch.stack([k_in.reshape(M, D), v_in.reshape(M, D)], dim=0)
    kv_rot = torch.bmm(kv_pair, R_pair)
    del kv_pair
    return (
        kv_rot[0].reshape(orig_shape).contiguous(),
        kv_rot[1].reshape(orig_shape).contiguous(),
    )


def is_rht2_enabled() -> bool:
    """True when fast 2-stage Randomized Walsh-Hadamard (`RHT2`) rotation is enabled."""
    rot_env = os.environ.get("VLLM_MANIFOLD_ROTATION", "").strip().lower()
    if rot_env:
        return rot_env in ("rht2", "fwht", "fwht2")
    return _parse_env_bool("GIGAKV_RHT2", "VLLM_MANIFOLD_RHT2", default=False)


def build_rht2_signs(
    head_dim: int, device: torch.device | str, seed: int = 1337
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic Rademacher diagonals `(d1, d2)` in `{-1, +1}^D` for RHT2 = D1 H D2 H."""
    if head_dim <= 0 or (head_dim & (head_dim - 1)) != 0:
        raise ValueError(f"RHT2 requires power-of-two head_dim, got {head_dim}")
    dev = _canon_device(device)
    key = (head_dim, str(dev), int(seed))
    with _CACHE_LOCK:
        cached = _RHT2_SIGNS_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.inference_mode(False), torch.no_grad():
        g = torch.Generator(device="cpu").manual_seed(int(seed) * 31 + head_dim)
        s1 = (torch.randint(0, 2, (head_dim,), generator=g) * 2 - 1).to(
            device=dev, dtype=torch.float32
        ).contiguous()
        s2 = (torch.randint(0, 2, (head_dim,), generator=g) * 2 - 1).to(
            device=dev, dtype=torch.float32
        ).contiguous()
    if not _is_graph_capturing(dev):
        with _CACHE_LOCK:
            if len(_RHT2_SIGNS_CACHE) >= 32:
                _RHT2_SIGNS_CACHE.pop(next(iter(_RHT2_SIGNS_CACHE)))
            _RHT2_SIGNS_CACHE[key] = (s1, s2)
    return s1, s2


def fwht_last_dim(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal Fast Walsh-Hadamard Transform along the last dimension (`O(D log D)`).

    Chunks outer rows in `<= 4096`-row slabs to bound peak FP32 temporary memory.
    """
    D = x.shape[-1]
    if D <= 0 or (D & (D - 1)) != 0:
        raise ValueError(f"FWHT requires power-of-two last dim, got {D}")
    orig_shape = x.shape
    x2 = x.reshape(-1, D)
    M = int(x2.shape[0])
    if M == 0:
        return torch.empty(orig_shape, device=x.device, dtype=torch.float32)
    scale = D ** -0.5
    if M <= 4096:
        y = x2.float()
        h = 1
        while h < D:
            y = y.reshape(-1, D // (2 * h), 2, h)
            a = y[:, :, 0, :]
            b = y[:, :, 1, :]
            y = torch.stack([a + b, a - b], dim=2).reshape(-1, D)
            h *= 2
        return (y * scale).reshape(orig_shape)
    out = torch.empty((M, D), device=x.device, dtype=torch.float32)
    for r0 in range(0, M, 4096):
        r1 = min(r0 + 4096, M)
        y = x2[r0:r1].float()
        h = 1
        while h < D:
            y = y.reshape(-1, D // (2 * h), 2, h)
            a = y[:, :, 0, :]
            b = y[:, :, 1, :]
            y = torch.stack([a + b, a - b], dim=2).reshape(-1, D)
            h *= 2
        out[r0:r1] = y * scale
    return out.reshape(orig_shape)


def rht2_forward(
    x: torch.Tensor, d1: torch.Tensor, d2: torch.Tensor
) -> torch.Tensor:
    """Apply 2-stage Randomized Hadamard `y = H(d2 * H(d1 * x))` (exact orthogonal)."""
    dev = x.device
    s1 = d1.to(device=dev, dtype=torch.float32)
    s2 = d2.to(device=dev, dtype=torch.float32)
    return fwht_last_dim(fwht_last_dim(x.float() * s1) * s2)


def rht2_inverse(
    y: torch.Tensor, d1: torch.Tensor, d2: torch.Tensor
) -> torch.Tensor:
    """Exact inverse of `rht2_forward`: `x = d1 * H(d2 * H(y))`."""
    dev = y.device
    s1 = d1.to(device=dev, dtype=torch.float32)
    s2 = d2.to(device=dev, dtype=torch.float32)
    return fwht_last_dim(fwht_last_dim(y.float()) * s2) * s1


def build_rht2_matrix(
    head_dim: int, device: torch.device | str, seed: int = 1337
) -> torch.Tensor:
    """Materialize the exact orthogonal `D x D` RHT2 matrix `M` (`x @ M == rht2_forward(x)`)."""
    dev = _canon_device(device)
    key = (int(head_dim), str(dev), int(seed), True)
    with _CACHE_LOCK:
        cached = _RHT_MATRIX_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.inference_mode(False), torch.no_grad():
        d1, d2 = build_rht2_signs(head_dim, dev, seed=seed)
        eye = torch.eye(head_dim, device=dev, dtype=torch.float32)
        mat = rht2_forward(eye, d1, d2).contiguous()
    if not _is_graph_capturing(dev):
        with _CACHE_LOCK:
            if len(_RHT_MATRIX_CACHE) >= 32:
                _RHT_MATRIX_CACHE.pop(next(iter(_RHT_MATRIX_CACHE)))
            _RHT_MATRIX_CACHE[key] = mat
    return mat


def is_anchor_page_16_enabled() -> bool:
    """True when APC-safe `P=16` Causal Anchor-Page mode (`M=4`) is explicitly enabled."""
    raw = os.environ.get("VLLM_MANIFOLD_ANCHOR_PAGE_16", "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return os.environ.get("MANIFOLD_KV_PAGE_SIZE", "").strip() == "16"


def is_dual_band_dc_enabled() -> bool:
    """True when live Dual-Band DC (fast-band pre-RoPE carrier + FP64 re-anchoring) is enabled."""
    return _parse_env_bool("VLLM_MANIFOLD_DUAL_BAND_DC", default=False)


def is_auto_demote_enabled() -> bool:
    """True when automatic KV-pressure `ManifoldNestedDemotionController` is enabled."""
    return _parse_env_bool("VLLM_MANIFOLD_AUTO_DEMOTE", default=False)


def get_auto_demote_config() -> dict[str, float | int]:
    """Read automatic KV-pressure demotion watermarks and protection windows from env."""
    def _env_float(name: str, default: float, lo: float = 0.01, hi: float = 0.995) -> float:
        raw = os.environ.get(name, "").strip()
        if not raw:
            return default
        try:
            val = float(raw)
            if not math.isfinite(val):
                return default
            return max(lo, min(hi, val))
        except ValueError:
            return default

    def _env_int(name: str, default: int, lo: int = 0) -> int:
        raw = os.environ.get(name, "").strip()
        if not raw:
            return default
        try:
            return max(lo, int(raw))
        except ValueError:
            return default

    hwm = _env_float("VLLM_MANIFOLD_DEMOTE_HIGH_WATER", 0.85)
    cwm = _env_float("VLLM_MANIFOLD_DEMOTE_CRITICAL_WATER", 0.95)
    if cwm < hwm:
        cwm = min(0.995, hwm + 0.05)
    allow_k2 = _parse_env_bool("VLLM_MANIFOLD_ALLOW_K2_DEMOTE", default=False)
    raw_tier = os.environ.get("VLLM_MANIFOLD_MAX_DEMOTE_TIER", "").strip().lower()
    if raw_tier in ("k2v2", "2", "tier_k2v2"):
        max_tier = TIER_K2V2
    elif raw_tier in ("k4v2", "1", "tier_k4v2"):
        max_tier = TIER_K4V2
    elif raw_tier in ("k4v4", "0", "tier_k4v4"):
        max_tier = TIER_K4V4
    else:
        max_tier = TIER_K2V2 if allow_k2 else TIER_K4V2
    if allow_k2 and max_tier < TIER_K2V2 and not raw_tier:
        max_tier = TIER_K2V2
    return {
        "high_water_mark": hwm,
        "critical_water_mark": cwm,
        "protected_recent_turns": _env_int("VLLM_MANIFOLD_PROTECTED_RECENT_TURNS", 8),
        "protected_recent_pages": _env_int("VLLM_MANIFOLD_PROTECTED_RECENT_PAGES", 32),
        "max_demote_tier": max_tier,
    }


def is_auto_absorb_rv_enabled() -> bool:
    """True when guarded model-load `R_v` absorption is enabled (e.g. `--profile enterprise`)."""
    return _parse_env_bool("GIGAKV_AUTO_ABSORB_RV", "VLLM_MANIFOLD_AUTO_ABSORB_RV", default=False)


def is_absorbed_rv_enabled(layer: object | None = None) -> bool:
    """True when `R_v`/`R_v^T` is already absorbed into `W_V`/`W_O` (0 online V/O rotation GEMMs)."""
    if layer is not None:
        # KV-sharing consumers have an o_proj without matching v_proj and NEVER absorb R_v.
        if getattr(layer, "kv_sharing_target_layer_name", None) is not None:
            return False
        impl = getattr(layer, "impl", None)
        if impl is not None and getattr(impl, "kv_sharing_target_layer_name", None) is not None:
            return False
        flag = getattr(layer, "_mkv_absorbed_rv", None)
        if flag is not None:
            return bool(flag)
    return _parse_env_bool("GIGAKV_ABSORBED_RV", "MANIFOLD_KV_ABSORBED_RV", default=False)


_LAYER_IDX_RE = re.compile(r"(?:^|[._/])(?:layers?|l)[._/]?(\d+)(?:$|[._/])", re.IGNORECASE)


def parse_layer_index(layer_name: str | None) -> int | None:
    """Extract integer layer index from a vLLM/HF layer name (e.g. `model.layers.0.self_attn`)."""
    if not layer_name:
        return None
    m = _LAYER_IDX_RE.search(layer_name)
    if m is not None:
        return int(m.group(1))
    return None


def compute_safe_l0_skip_config(
    *,
    is_hybrid: bool = False,
    attn_block_size: int = 64,
    mamba_block_size: int | None = None,
    has_separate_page_groups: bool = False,
    force_hybrid: bool | None = None,
) -> tuple[bool, bool, str]:
    """Evaluate `MANIFOLD_KV_SKIP_L0_KEYS` safely against vLLM #75841 hybrid LCM blowup.

    Returns `(skip_l0, use_separate_group, reason)`.
    """
    enabled = _parse_env_bool(
        "MANIFOLD_KV_SKIP_L0_KEYS", "VLLM_MANIFOLD_SKIP_L0_KEYS", default=False
    )
    if not enabled:
        return False, False, "disabled"
    if not is_hybrid:
        return True, True, "dense_model_l0_skip"
    if has_separate_page_groups:
        return True, True, "hybrid_separate_homogeneous_group"
    if force_hybrid is None:
        force_hybrid = _parse_env_bool("MANIFOLD_KV_SKIP_L0_FORCE_HYBRID", default=False)
    if mamba_block_size is not None and mamba_block_size > 0 and attn_block_size > 0:
        lcm_val = math.lcm(int(attn_block_size), int(mamba_block_size))
        if lcm_val > max(int(attn_block_size), int(mamba_block_size)) * 2 and not force_hybrid:
            return False, False, "blocked_hybrid_lcm_blowup_vllm_75841"
    if not force_hybrid:
        return False, False, "blocked_hybrid_no_separate_page_groups_vllm_75841"
    return True, False, "hybrid_forced_l0_skip"


_L0_EXCLUDE_RE = re.compile(
    r"(?:^|[._/])(?:mtp|draft|speculator|eagle|vision|visual|encoder|audio)(?:$|[._/0-9])",
    re.IGNORECASE,
)


def should_skip_layer0_keys(
    layer_idx: int | None = None,
    *,
    layer_name: str | None = None,
    is_hybrid: bool = False,
    attn_block_size: int = 64,
    mamba_block_size: int | None = None,
    has_separate_page_groups: bool = False,
) -> bool:
    """True iff Layer-0 keys should stay unquantized under `MANIFOLD_KV_SKIP_L0_KEYS`."""
    if layer_name and _L0_EXCLUDE_RE.search(layer_name):
        return False
    idx = layer_idx if layer_idx is not None else parse_layer_index(layer_name)
    if idx != 0:
        return False
    skip, _, _ = compute_safe_l0_skip_config(
        is_hybrid=is_hybrid,
        attn_block_size=attn_block_size,
        mamba_block_size=mamba_block_size,
        has_separate_page_groups=has_separate_page_groups,
    )
    return skip


_ATTN_LAYER_TYPES = frozenset(
    {"full_attention", "attention", "sliding_attention", "swa"}
)


@dataclass(frozen=True)
class ManifoldPreset:
    name: str
    k_bits: int
    v_bits: int
    v_use_proj_exact: bool = False
    use_s4d: bool = False
    k_use_s4d: bool | None = None
    v_use_s4d: bool | None = None
    v_use_coherence: bool = False

    def __post_init__(self) -> None:
        if self.k_use_s4d is None:
            object.__setattr__(self, "k_use_s4d", self.use_s4d)
        if self.v_use_s4d is None:
            object.__setattr__(self, "v_use_s4d", self.use_s4d)

    @property
    def is_s4d_k(self) -> bool:
        return bool(self.k_use_s4d)

    @property
    def is_s4d_v(self) -> bool:
        return bool(self.v_use_s4d)

    @property
    def is_asymmetric(self) -> bool:
        return (self.k_bits != self.v_bits) or (self.is_s4d_k != self.is_s4d_v)


MANIFOLD_PRESETS: dict[str, ManifoldPreset] = {
    "giga_2b2b": ManifoldPreset("giga_2b2b", k_bits=2, v_bits=2),
    "giga_s4d_2b2b": ManifoldPreset(
        "giga_s4d_2b2b", k_bits=2, v_bits=2, use_s4d=True
    ),
    "giga_3b2b": ManifoldPreset("giga_3b2b", k_bits=3, v_bits=2),
    "giga_3b3b": ManifoldPreset("giga_3b3b", k_bits=3, v_bits=3),
    "giga_4b2b": ManifoldPreset("giga_4b2b", k_bits=4, v_bits=2),
    "giga_4b_s4d2b": ManifoldPreset(
        "giga_4b_s4d2b",
        k_bits=4,
        v_bits=2,
        use_s4d=False,
        k_use_s4d=False,
        v_use_s4d=True,
    ),
    "giga_4b3b": ManifoldPreset("giga_4b3b", k_bits=4, v_bits=3),
    "giga_4b4b": ManifoldPreset("giga_4b4b", k_bits=4, v_bits=4),
    "giga_5b4b_fp16": ManifoldPreset("giga_5b4b_fp16", k_bits=5, v_bits=4),
    "giga_5b5b": ManifoldPreset("giga_5b5b", k_bits=5, v_bits=5),
    "giga_5b5b_fp16": ManifoldPreset("giga_5b5b_fp16", k_bits=5, v_bits=5),
    "manifold_2b2b": ManifoldPreset("manifold_2b2b", k_bits=2, v_bits=2),
    "manifold_s4d_2b2b": ManifoldPreset(
        "manifold_s4d_2b2b", k_bits=2, v_bits=2, use_s4d=True
    ),
    "manifold_3b2b": ManifoldPreset("manifold_3b2b", k_bits=3, v_bits=2),
    "manifold_3b3b": ManifoldPreset("manifold_3b3b", k_bits=3, v_bits=3),
    "manifold_4b2b": ManifoldPreset("manifold_4b2b", k_bits=4, v_bits=2),
    "manifold_4b_s4d2b": ManifoldPreset(
        "manifold_4b_s4d2b",
        k_bits=4,
        v_bits=2,
        use_s4d=False,
        k_use_s4d=False,
        v_use_s4d=True,
    ),
    "manifold_4b3b": ManifoldPreset("manifold_4b3b", k_bits=4, v_bits=3),
    "manifold_4b4b": ManifoldPreset("manifold_4b4b", k_bits=4, v_bits=4),
    "manifold_5b4b_fp16": ManifoldPreset("manifold_5b4b_fp16", k_bits=5, v_bits=4),
    "manifold_5b5b": ManifoldPreset("manifold_5b5b", k_bits=5, v_bits=5),
    "manifold_5b5b_fp16": ManifoldPreset("manifold_5b5b_fp16", k_bits=5, v_bits=5),
}
GIGA_PRESETS = MANIFOLD_PRESETS


def get_manifold_preset(
    kv_cache_dtype: str, *, is_hybrid: bool = False
) -> ManifoldPreset:
    key = kv_cache_dtype.lower().strip().replace("-", "_")
    for prefix, canonical in (
        ("giga_kv_", "giga_"),
        ("gkv_", "giga_"),
        ("gigakv_", "giga_"),
        ("manifold_kv_", "manifold_"),
        ("mkv_", "manifold_"),
        ("manifoldkv_", "manifold_"),
    ):
        if key.startswith(prefix):
            key = canonical + key[len(prefix) :]
            break
    if key == "giga_5b4b":
        key = "giga_5b4b_fp16"
    elif key == "manifold_5b4b":
        key = "manifold_5b4b_fp16"
    if key not in MANIFOLD_PRESETS:
        raise ValueError(
            f"Unknown GigaKV/ManifoldKV dtype {kv_cache_dtype!r}. "
            f"Valid presets: {list(MANIFOLD_PRESETS)}"
        )
    preset = MANIFOLD_PRESETS[key]
    v_mode = os.environ.get("VLLM_MANIFOLD_VALUE_SCALE", "auto").strip().lower()
    coh_env = _parse_env_bool("VLLM_MANIFOLD_VALUE_COHERENCE", default=False)
    v_proj_env = _parse_env_bool("GIGAKV_V_PROJ_EXACT", default=False)
    # Explicit VLLM_MANIFOLD_VALUE_SCALE != "auto" takes precedence over VLLM_MANIFOLD_VALUE_COHERENCE
    if v_mode in ("proj", "proj_exact", "s_star"):
        return replace(preset, v_use_proj_exact=True, v_use_coherence=False)
    if v_mode in ("ols", "mse", "default"):
        return replace(preset, v_use_proj_exact=False, v_use_coherence=False)
    if v_mode in ("coherence", "online", "cb_star"):
        return replace(
            preset,
            v_use_proj_exact=False,
            v_use_coherence=(not is_anchor_page_16_enabled()),
        )
    if v_mode == "auto":
        if v_proj_env:
            return replace(preset, v_use_proj_exact=True, v_use_coherence=False)
        if coh_env and not is_anchor_page_16_enabled():
            return replace(preset, v_use_proj_exact=False, v_use_coherence=True)
        if is_hybrid:
            return replace(preset, v_use_proj_exact=True, v_use_coherence=False)
        if coh_env:
            # P=16 Anchor-Page does not support sub-block coherence; preserve exact parity
            return replace(preset, v_use_proj_exact=False, v_use_coherence=False)
    return preset


def anchor_page_layout(
    head_dim: int, preset: ManifoldPreset, page_size: int = ANCHOR_PAGE_SIZE
) -> dict[str, tuple[int, int]]:
    """Byte `[start, end)` layout of one homogeneous `P=16` Causal Anchor-Page payload.

    DC means `(k_mu, v_mu)` live in the separate anchor DC sideband slab
    `anchor_dc_slab[phys_anc, Hk, 2, D]` (amortized over `M=4` pages = `4 B/h/t`).
    """
    if head_dim <= 0 or head_dim % 8 != 0:
        raise ValueError(f"ManifoldKV requires head_dim > 0 and head_dim % 8 == 0, got {head_dim}")
    if page_size <= 0:
        raise ValueError(f"ManifoldKV requires page_size > 0, got {page_size}")
    kp, vp = (head_dim * preset.k_bits) // 8, (head_dim * preset.v_bits) // 8
    o = 0
    out: dict[str, tuple[int, int]] = {}
    for name, sz in (
        ("k_codes", page_size * kp),
        ("v_codes", page_size * vp),
        ("k_sc", page_size * 2),
        ("v_sc", page_size * 2),
    ):
        out[name] = (o, o + sz)
        o += sz
    out["total"] = (0, o)
    return out


def anchor_page_slot_size(
    head_dim: int,
    preset: ManifoldPreset | str,
    page_size: int = ANCHOR_PAGE_SIZE,
) -> int:
    """Per-(token, head) bytes inside a `P=16` Causal Anchor-Page (4-byte aligned)."""
    if isinstance(preset, str):
        preset = get_manifold_preset(preset)
    if page_size <= 0:
        raise ValueError(f"ManifoldKV requires page_size > 0, got {page_size}")
    raw = anchor_page_layout(head_dim, preset, page_size=page_size)["total"][1]
    return (((raw + page_size - 1) // page_size + 3) // 4) * 4


def anchor_page_amortized_bytes_per_head_per_token(
    head_dim: int,
    preset: ManifoldPreset | str,
    page_size: int = ANCHOR_PAGE_SIZE,
    macro_period: int = ANCHOR_MACRO_PERIOD,
) -> float:
    """Total amortized wire rate (payload + anchor DC sideband) for `P=16, M=4`."""
    if isinstance(preset, str):
        preset = get_manifold_preset(preset)
    payload_per_tok = (head_dim * preset.k_bits) // 8 + (head_dim * preset.v_bits) // 8 + 4
    dc_per_tok = (4.0 * head_dim) / float(page_size * macro_period)
    return float(payload_per_tok) + dc_per_tok


def dc_subblock_size(block_size: int) -> int:
    bs = int(block_size)
    if bs <= 0:
        raise ValueError(f"ManifoldKV requires block_size > 0, got {block_size}")
    for cand in (64, 32, 16):
        if bs >= cand and bs % cand == 0:
            return cand
    return bs


def subblock_layout(
    head_dim: int, preset: ManifoldPreset, sub_blk: int = 64
) -> dict[str, tuple[int, int]]:
    if head_dim <= 0 or head_dim % 8 != 0:
        raise ValueError(f"ManifoldKV requires head_dim > 0 and head_dim % 8 == 0, got {head_dim}")
    if sub_blk <= 0:
        raise ValueError(f"ManifoldKV requires sub_blk > 0, got {sub_blk}")
    kp, vp = (head_dim * preset.k_bits) // 8, (head_dim * preset.v_bits) // 8
    o = 0
    out: dict[str, tuple[int, int]] = {}
    for name, sz in (
        ("k_codes", sub_blk * kp),
        ("v_codes", sub_blk * vp),
        ("k_sc", sub_blk * 2),
        ("v_sc", sub_blk * 2),
        ("k_mu", head_dim * 2),
        ("v_mu", head_dim * 2),
    ):
        out[name] = (o, o + sz)
        o += sz
    return out


def slot_size(head_dim: int, preset: ManifoldPreset | str, block_size: int = 64) -> int:
    if isinstance(preset, str):
        preset = get_manifold_preset(preset)
    sub_blk = dc_subblock_size(block_size)
    raw = subblock_layout(head_dim, preset, sub_blk=sub_blk)["v_mu"][1]
    return (((raw + sub_blk - 1) // sub_blk + 3) // 4) * 4


def pack_scale_gate_u16(sc: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    sc_f16 = (
        torch.nan_to_num(sc.float().abs(), nan=0.0, posinf=65504.0, neginf=65504.0)
        .clamp(0.0, 65504.0)
        .to(torch.float16)
        .contiguous()
    )
    sc_i32 = sc_f16.view(torch.int16).to(torch.int32) & 0x7FFF
    return (sc_i32 | (gate.to(torch.int32) << 15)).to(torch.int16).view(torch.uint16)


def unpack_scale_gate_u16(u16: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    ui = u16.contiguous().view(torch.int16).to(torch.int32)
    gate = ((ui >> 15) & 1).to(torch.float32)
    return (ui & 0x7FFF).to(torch.int16).view(torch.float16).float(), gate


def _is_2b_lm2_codebook_enabled() -> bool:
    """True when continuous Max-1960 2-bit codebook is requested via `GIGAKV_2B_CODEBOOK=lm2|lm`
    (default `dp2` uses exact E4M3FN-aligned DP2 `(0.375, 1.25)` with `alpha_2=0.8275857`)."""
    return os.environ.get("GIGAKV_2B_CODEBOOK", "dp2").strip().lower() in (
        "lm2",
        "lm",
        "continuous",
        "max1960",
        "legacy",
    )


def _is_4b_lm4_codebook_enabled() -> bool:
    """True when continuous Max-1960 4-bit codebook is requested via `GIGAKV_4B_CODEBOOK=lm4|lm`
    (default `dp4` uses exact E4M3FN-aligned DP4 `(0.140625..3.0)` with `alpha_4=1.0915`)."""
    return os.environ.get("GIGAKV_4B_CODEBOOK", "dp4").strip().lower() in (
        "lm4",
        "lm",
        "continuous",
        "max1960",
        "legacy",
    )


def _cb_cache_variant(bits: int) -> bool:
    if bits == 5:
        return _is_5b_fp8_mma_enabled()
    if bits == 4:
        return _is_4b_lm4_codebook_enabled()
    if bits == 2:
        return _is_2b_lm2_codebook_enabled()
    return False


def get_lloyd_max_codebook(
    bits: int, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor]:
    dev = _canon_device(device)
    variant = _cb_cache_variant(bits)
    key = (bits, str(dev), variant)
    with _CACHE_LOCK:
        cached = _LM_CACHE.get(key)
    if cached is not None:
        return cached
    if bits not in _POS_CB:
        raise ValueError(f"Unsupported ManifoldKV bit-width {bits}; expected 2, 3, 4, 5")
    if bits == 5 and variant:
        pos = _POS_CB_5B_E4M3
        alpha = _POS_CB_5B_E4M3_ALPHA
    elif bits == 4 and variant:
        pos = _POS_CB_4B_LM
        alpha = 1.0
    elif bits == 2 and variant:
        pos = _POS_CB_2B_LM
        alpha = 1.0
    else:
        pos = _POS_CB[bits]
        alpha = _POS_CB_ALPHA.get(bits, 1.0)
    vals = tuple(-x for x in reversed(pos)) + pos
    with torch.inference_mode(False), torch.no_grad():
        c = torch.tensor(vals, device=dev, dtype=torch.float32)
        thr = (0.5 * (c[:-1] + c[1:])) / float(alpha)
        res = (c, thr.contiguous())
    if not _is_graph_capturing(dev):
        with _CACHE_LOCK:
            _LM_CACHE[key] = res
    return res


def get_lloyd_max_5b_pos(
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    cb, thr = get_lloyd_max_codebook(5, device)
    cb_pos = cb[16:].contiguous()
    # Slice positive thresholds directly so /alpha_5 is preserved identically under GIGAKV_5B_FP8_MMA=1
    return cb_pos, thr[16:].contiguous()


def _get_unpack_cb_f32(bits: int, device: torch.device) -> torch.Tensor:
    dev = _canon_device(device)
    if bits != 5:
        return get_lloyd_max_codebook(bits, dev)[0]
    use_5b_e4m3 = _is_5b_fp8_mma_enabled()
    key = (dev.type, dev.index, use_5b_e4m3)
    with _CACHE_LOCK:
        cb = _UNPACK_CB5_CACHE.get(key)
    if cb is None:
        with torch.inference_mode(False), torch.no_grad():
            cb_pos, _ = get_lloyd_max_5b_pos(dev)
            cb = torch.cat([cb_pos, -cb_pos], dim=0).contiguous()
        if not _is_graph_capturing(dev):
            with _CACHE_LOCK:
                _UNPACK_CB5_CACHE[key] = cb
    return cb


def _get_cb_fp16(bits: int, device: torch.device) -> torch.Tensor:
    dev = _canon_device(device)
    variant = _cb_cache_variant(bits)
    key = (bits, str(dev), variant)
    with _CACHE_LOCK:
        t = _CB_FP16_CACHE.get(key)
    if t is None:
        with torch.inference_mode(False), torch.no_grad():
            t = _get_unpack_cb_f32(bits, dev).to(torch.float16).contiguous()
        if not _is_graph_capturing(dev):
            with _CACHE_LOCK:
                _CB_FP16_CACHE[key] = t
    return t


def _get_cb_bf16(bits: int, device: torch.device) -> torch.Tensor:
    dev = _canon_device(device)
    variant = _cb_cache_variant(bits)
    key = (bits, str(dev), variant)
    with _CACHE_LOCK:
        t = _CB_BF16_CACHE.get(key)
    if t is None:
        with torch.inference_mode(False), torch.no_grad():
            t = _get_unpack_cb_f32(bits, dev).to(torch.bfloat16).contiguous()
        if not _is_graph_capturing(dev):
            with _CACHE_LOCK:
                _CB_BF16_CACHE[key] = t
    return t


def _get_cb_fp8_scale(bits: int, is_s4d: bool = False) -> float:
    if is_s4d:
        return 1.0
    return float(_CB_FP8_SCALE.get(int(bits), 1.0))


def _get_cb_fp8(bits: int, device: torch.device) -> torch.Tensor:
    dev = _canon_device(device)
    variant = _cb_cache_variant(bits)
    key = (bits, str(dev), variant)
    with _CACHE_LOCK:
        t = _CB_FP8_CACHE.get(key)
    if t is None:
        with torch.inference_mode(False), torch.no_grad():
            alpha = _get_cb_fp8_scale(bits)
            base = _get_unpack_cb_f32(bits, dev)
            scaled = base * alpha if alpha != 1.0 else base
            fp8_dt, _ = platform_fp8_dtype(dev)
            t = scaled.to(fp8_dt).contiguous()
        if not _is_graph_capturing(dev):
            with _CACHE_LOCK:
                _CB_FP8_CACHE[key] = t
    return t


def _get_s4d_shapes_f32(device: torch.device) -> torch.Tensor:
    dev = _canon_device(device)
    key = str(dev)
    with _CACHE_LOCK:
        t = _S4D_SHAPES_CACHE.get(key)
    if t is None:
        a0, b0, b1, c0, c1, d0, d1, e0 = _S4D_PARAMS
        with torch.inference_mode(False), torch.no_grad():
            t = torch.tensor(
                [
                    [a0, a0, a0, a0],
                    [b1, b0, b0, b0],
                    [b0, b1, b0, b0],
                    [b0, b0, b1, b0],
                    [b0, b0, b0, b1],
                    [c1, c1, c0, c0],
                    [c1, c0, c1, c0],
                    [c1, c0, c0, c1],
                    [c0, c1, c1, c0],
                    [c0, c1, c0, c1],
                    [c0, c0, c1, c1],
                    [d1, d0, d0, d0],
                    [d0, d1, d0, d0],
                    [d0, d0, d1, d0],
                    [d0, d0, d0, d1],
                    [e0, e0, e0, e0],
                ],
                device=dev,
                dtype=torch.float32,
            ).contiguous()
        if not _is_graph_capturing(dev):
            with _CACHE_LOCK:
                _S4D_SHAPES_CACHE[key] = t
    return t


def _get_s4d_lut_f32(device: torch.device) -> torch.Tensor:
    dev = _canon_device(device)
    key = str(dev)
    with _CACHE_LOCK:
        t = _S4D_LUT_F32_CACHE.get(key)
    if t is None:
        with torch.inference_mode(False), torch.no_grad():
            shapes = _get_s4d_shapes_f32(dev)
            b = torch.arange(256, device=dev, dtype=torch.int64)
            shape_idx = b & 15
            sgn = torch.stack(
                [
                    torch.where(((b >> (4 + j)) & 1) == 1, -1.0, 1.0)
                    for j in range(4)
                ],
                dim=-1,
            )
            t = (sgn * shapes[shape_idx]).contiguous()
        if not _is_graph_capturing(dev):
            with _CACHE_LOCK:
                _S4D_LUT_F32_CACHE[key] = t
    return t


def _get_s4d_lut_fp16(device: torch.device) -> torch.Tensor:
    dev = _canon_device(device)
    key = str(dev)
    with _CACHE_LOCK:
        t = _S4D_LUT_FP16_CACHE.get(key)
    if t is None:
        with torch.inference_mode(False), torch.no_grad():
            t = _get_s4d_lut_f32(dev).to(torch.float16).contiguous()
        if not _is_graph_capturing(dev):
            with _CACHE_LOCK:
                _S4D_LUT_FP16_CACHE[key] = t
    return t


def _get_s4d_lut_fp8(device: torch.device) -> torch.Tensor:
    dev = _canon_device(device)
    key = str(dev)
    with _CACHE_LOCK:
        t = _S4D_LUT_FP8_CACHE.get(key)
    if t is None:
        with torch.inference_mode(False), torch.no_grad():
            fp8_dt, _ = platform_fp8_dtype(dev)
            t = _get_s4d_lut_f32(dev).to(fp8_dt).contiguous()
        if not _is_graph_capturing(dev):
            with _CACHE_LOCK:
                _S4D_LUT_FP8_CACHE[key] = t
    return t


def _get_s4d_swar_fp8(device: torch.device) -> torch.Tensor:
    """16-shape packed FP8x4 SWAR table (`int32[16]`, 64 bytes = 1 L1 cache line)."""
    dev = _canon_device(device)
    key = str(dev)
    with _CACHE_LOCK:
        t = _S4D_SWAR_FP8_CACHE.get(key)
    if t is None:
        with torch.inference_mode(False), torch.no_grad():
            fp8_dt, _ = platform_fp8_dtype(dev)
            shapes_fp8 = _get_s4d_shapes_f32(dev).to(fp8_dt).contiguous()
            b = shapes_fp8.view(torch.uint8).to(torch.int64)
            packed = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16) | (b[:, 3] << 24)
            t = packed.to(torch.int32).contiguous()
        if not _is_graph_capturing(dev):
            with _CACHE_LOCK:
                _S4D_SWAR_FP8_CACHE[key] = t
    return t


def _get_s4d_swar_fp16(device: torch.device) -> torch.Tensor:
    """16-shape packed FP16x2 SWAR table (`int32[16, 2]`, 128 bytes = 1 L1 cache line)."""
    dev = _canon_device(device)
    key = str(dev)
    with _CACHE_LOCK:
        t = _S4D_SWAR_FP16_CACHE.get(key)
    if t is None:
        with torch.inference_mode(False), torch.no_grad():
            shapes_f16 = _get_s4d_shapes_f32(dev).to(torch.float16).contiguous()
            u16 = shapes_f16.view(torch.int16).to(torch.int64) & 0xFFFF
            w01 = u16[:, 0] | (u16[:, 1] << 16)
            w23 = u16[:, 2] | (u16[:, 3] << 16)
            t = torch.stack([w01, w23], dim=-1).to(torch.int32).contiguous()
        if not _is_graph_capturing(dev):
            with _CACHE_LOCK:
                _S4D_SWAR_FP16_CACHE[key] = t
    return t


def _get_s4d_swar_f32(device: torch.device) -> torch.Tensor:
    """16-shape positive FP32 bit-pattern SWAR table (`int32[16, 4]`, 256 bytes)."""
    dev = _canon_device(device)
    key = str(dev)
    with _CACHE_LOCK:
        t = _S4D_SWAR_F32_CACHE.get(key)
    if t is None:
        with torch.inference_mode(False), torch.no_grad():
            t = _get_s4d_shapes_f32(dev).contiguous().view(torch.int32).contiguous()
        if not _is_graph_capturing(dev):
            with _CACHE_LOCK:
                _S4D_SWAR_F32_CACHE[key] = t
    return t


def s4d_decode_swar_fp8_torch(packed: torch.Tensor) -> torch.Tensor:
    """Exact 16-shape SWAR sign-XOR S4D-2b decode -> `(..., D)` platform FP8 (`e4m3fn` / `e4m3fnuz`)."""
    dev = packed.device
    fp8_dt, _ = platform_fp8_dtype(dev)
    shapes_u32 = _get_s4d_swar_fp8(dev).to(torch.int64) & 0xFFFFFFFF
    raw = packed.to(torch.int64) & 0xFF
    shape_w = shapes_u32[raw & 0xF]
    sgn = (raw >> 4) & 0xF
    sign_w = ((sgn * 0x00204081) & 0x01010101) << 7
    fp8x4 = shape_w ^ sign_w
    bytes_4 = torch.stack(
        [
            (fp8x4 & 0xFF).to(torch.uint8),
            ((fp8x4 >> 8) & 0xFF).to(torch.uint8),
            ((fp8x4 >> 16) & 0xFF).to(torch.uint8),
            ((fp8x4 >> 24) & 0xFF).to(torch.uint8),
        ],
        dim=-1,
    )
    return (
        bytes_4.reshape(*packed.shape[:-1], packed.shape[-1] * 4)
        .contiguous()
        .view(fp8_dt)
    )


def prewarm_manifold_device_caches(
    device: torch.device,
    preset: ManifoldPreset,
    R_v: torch.Tensor,
    R_k: torch.Tensor | None = None,
    R_q: torch.Tensor | None = None,
    active_dtype: torch.dtype | None = None,
) -> None:
    """Eagerly populate global codebook/SWAR-LUT and rotation-cast caches before
    CUDA/XPU graph capture so cold capture misses never bake uninitialized
    tensors into module-level caches."""
    if _is_graph_capturing(device):
        return
    if preset.is_s4d_k or preset.is_s4d_v:
        _get_s4d_shapes_f32(device)
        _get_s4d_swar_f32(device)
        _get_s4d_swar_fp16(device)
        _get_s4d_lut_f32(device)
        _get_s4d_lut_fp16(device)
        if _supports_fp8_mma(device):
            _get_s4d_swar_fp8(device)
            _get_s4d_lut_fp8(device)
    for bits, is_s4d in (
        (preset.k_bits, preset.is_s4d_k),
        (preset.v_bits, preset.is_s4d_v),
    ):
        if not is_s4d:
            get_lloyd_max_codebook(bits, device)
            _get_unpack_cb_f32(bits, device)
            _get_cb_fp16(bits, device)
            if (
                bits in (4, 5)
                and _canon_device(device).type != "xpu"
                and _default_16bit_dtype(device) == torch.bfloat16
            ):
                _get_cb_bf16(bits, device)
            if (
                bits in (2, 3, 4) or (bits == 5 and _is_5b_fp8_mma_enabled())
            ) and _supports_fp8_mma(device):
                _get_cb_fp8(bits, device)
    _cast_r_t(R_v, device, torch.float32)
    if active_dtype in (torch.bfloat16, torch.float16):
        warm_dtypes: tuple[torch.dtype, ...] = (active_dtype, torch.float32)
    else:
        warm_dtypes = (torch.bfloat16, torch.float16, torch.float32)
    distinct_rk = R_k is not None and R_k is not R_v
    for dt in warm_dtypes:
        _cast_r(R_v, device, dt)
        _cast_r_t(R_v, device, dt)
        if distinct_rk:
            assert R_k is not None
            _cast_r(R_k, device, dt)
            _cast_r_kv_pair(R_k, R_v, device, dt)
        if R_q is not None and R_q is not R_v:
            _cast_r(R_q, device, dt)


def s4d_encode_4d(x_norm: torch.Tensor) -> torch.Tensor:
    """Encode `(..., D)` unit-RMS tensor into `(..., D // 4)` uint8 S4D-2b codes."""
    *lead, D = x_norm.shape
    xf = torch.nan_to_num(
        x_norm.float(), nan=0.0, posinf=65504.0, neginf=-65504.0
    ).reshape(*lead, D // 4, 4)
    shapes = _get_s4d_shapes_f32(xf.device)
    shapes_sq = shapes.square().sum(dim=-1)
    dist = shapes_sq - 2.0 * torch.matmul(xf.abs(), shapes.T)
    shape_idx = dist.argmin(dim=-1)
    neg = (xf < 0.0).to(torch.int64)
    sign_bits = (
        neg[..., 0] | (neg[..., 1] << 1) | (neg[..., 2] << 2) | (neg[..., 3] << 3)
    )
    return ((sign_bits << 4) | shape_idx).to(torch.uint8).contiguous()


def s4d_decode_4d(packed: torch.Tensor) -> torch.Tensor:
    """Decode `(..., D // 4)` uint8 S4D-2b codes into `(..., D)` float32."""
    lut = _get_s4d_lut_f32(packed.device)
    vals = lut[packed.to(torch.int64)]
    return vals.reshape(*packed.shape[:-1], packed.shape[-1] * 4)


def _is_rocm_hip() -> bool:
    return getattr(torch.version, "hip", None) is not None


def _get_num_sms(device: torch.device) -> int:
    if device.type != "cuda":
        return 0
    idx = device.index if device.index is not None else torch.cuda.current_device()
    sms = _SM_COUNT_CACHE.get(idx)
    if sms is None:
        sms = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT_CACHE[idx] = sms
    return sms


def _get_sm_major(device: torch.device) -> int:
    if device.type != "cuda" or _is_rocm_hip():
        return 0
    idx = device.index if device.index is not None else torch.cuda.current_device()
    maj = _SM_MAJOR_CACHE.get(idx)
    if maj is None:
        maj = int(torch.cuda.get_device_capability(idx)[0])
        _SM_MAJOR_CACHE[idx] = maj
    return maj


def _get_smem_optin_bytes(device: torch.device) -> int:
    if device.type != "cuda":
        return 0
    idx = device.index if device.index is not None else torch.cuda.current_device()
    smem = _SM_SMEM_OPTIN_CACHE.get(idx)
    if smem is None:
        props = torch.cuda.get_device_properties(idx)
        if _is_rocm_hip():
            arch = _rocm_gcn_arch(device)
            smem = 163840 if "gfx95" in arch else 65536
        else:
            smem = int(getattr(props, "shared_memory_per_block_optin", 0) or 0)
            if smem <= 49152 and HAVE_TRITON:
                try:
                    t_props = triton.runtime.driver.active.utils.get_device_properties(idx)
                    smem = max(smem, int(t_props.get("max_shared_mem", 0) or 0))
                except Exception:
                    pass
            if smem <= 49152:
                cap = tuple(torch.cuda.get_device_capability(idx))
                cap_map = {
                    (9, 0): 232448,
                    (10, 0): 232448,
                    (10, 1): 232448,
                    (10, 3): 232448,
                    (8, 0): 166912,
                    (8, 7): 166912,
                    (8, 6): 101376,
                    (8, 9): 101376,
                    (11, 0): 101376,
                    (12, 0): 101376,
                    (12, 1): 101376,
                    (7, 0): 98304,
                    (7, 5): 65536,
                }
                fb = cap_map.get(cap, 0)
                if fb == 0:
                    if cap[0] in (9, 10):
                        fb = 232448
                    elif cap[0] >= 11 or cap[0] == 8:
                        fb = 101376
                    elif cap[0] == 7:
                        fb = 65536
                smem = max(smem, fb)
            if smem <= 0:
                smem = int(getattr(props, "shared_memory_per_block", 0) or 0)
        _SM_SMEM_OPTIN_CACHE[idx] = smem
    return smem


def _is_5b_fp8_mma_enabled() -> bool:
    """True when 5-bit FP8-MMA decode is enabled via `GIGAKV_5B_FP8_MMA=1|true|yes|on`."""
    return _parse_env_bool("GIGAKV_5B_FP8_MMA", default=False)


def _supports_fp8_mma(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    if _parse_env_bool("GIGAKV_DISABLE_FP8_MMA", "VLLM_MANIFOLD_DISABLE_FP8_MMA", default=False):
        return False
    for en_env in ("GIGAKV_FP8_MMA", "VLLM_MANIFOLD_FP8_MMA"):
        raw = os.environ.get(en_env, "").strip().lower()
        if raw:
            if raw in ("0", "false", "no", "off"):
                return False
            break
    if _is_rocm_hip():
        # CDNA4 MI355X (gfx95*) uses OCP float8_e4m3fn; CDNA3 MI300X/MI325X (gfx94*) uses e4m3fnuz.
        return ("gfx95" in _rocm_gcn_arch(device)) and hasattr(torch, "float8_e4m3fn")
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cap = _FP8_MMA_CAP_CACHE.get(idx)
    if cap is None:
        major, minor = torch.cuda.get_device_capability(idx)
        cap = (major, minor) >= (8, 9) and hasattr(torch, "float8_e4m3fn")
        _FP8_MMA_CAP_CACHE[idx] = cap
    return cap


def _should_use_fp8_mma(
    preset: ManifoldPreset,
    device: torch.device,
    *,
    tile_t: int,
    m_act: int = 1,
    supports_fp8_hw: bool | None = None,
    head_dim: int = 0,
    is_sym_fast: bool | None = None,
) -> bool:
    """Decide whether `_launch_splitk` dispatches to native FP8-MMA Tensor Core decode.

    Preserves `m_act >= 32` auto-dispatch gate for `giga_4b4b` (`is_sym_fast`) so HBM-bound
    single-token decode stays on the fast `IS_SYM_FAST` FP16-MMA path while keeping DP4
    (`alpha_4=1.0915`) active at 0 overhead. Users can opt into FP8-MMA at any `m_act` via
    `GIGAKV_FP8_MMA=1` / `VLLM_MANIFOLD_FP8_MMA=1` (strictly `GIGAKV_* > VLLM_MANIFOLD_*`).
    `5b` (`giga_5b5b` / `giga_5b5b_fp16`) remains gated behind `GIGAKV_5B_FP8_MMA=1` (default `0`).
    """
    if tile_t < 32:
        return False
    # Strictly fail-closed on ROCm CDNA3 e4m3fnuz (even if caller passed supports_fp8_hw=True)
    if _is_rocm_fnuz(device):
        return False
    if _parse_env_bool("GIGAKV_DISABLE_FP8_MMA", "VLLM_MANIFOLD_DISABLE_FP8_MMA", default=False):
        return False
    force_fp8 = False
    for en_env in ("GIGAKV_FP8_MMA", "VLLM_MANIFOLD_FP8_MMA"):
        raw = os.environ.get(en_env, "").strip().lower()
        if raw:
            if raw in ("0", "false", "no", "off"):
                return False
            if raw in ("1", "true", "yes", "on"):
                force_fp8 = True
            break
    hw_ok = _supports_fp8_mma(device) if supports_fp8_hw is None else bool(supports_fp8_hw)
    if not hw_ok:
        return False
    if preset.k_bits not in (2, 3, 4, 5) or preset.v_bits not in (2, 3, 4, 5):
        return False
    is_5b = (preset.k_bits == 5) or (preset.v_bits == 5)
    if is_5b and not _is_5b_fp8_mma_enabled():
        return False
    # Non-E4M3-exact codebooks (`3b`, `s4d`, `lm4`, `lm2`) suffer +2.6%..+3.96% or -17.2%
    # encode-vs-decode Proj-Exact bias under E4M3FN MMA, so ALWAYS keep them on FP16-MMA.
    if preset.is_s4d_k or preset.is_s4d_v:
        return False
    if preset.k_bits == 3 or preset.v_bits == 3:
        return False
    if (preset.k_bits == 4 or preset.v_bits == 4) and _is_4b_lm4_codebook_enabled():
        return False
    if (preset.k_bits == 2 or preset.v_bits == 2) and _is_2b_lm2_codebook_enabled():
        return False
    # Avoid FP8-MMA on D >= 512 (register/SMEM spill pressure), including 5b5b opt-in
    if head_dim >= 512:
        return False
    if is_5b:
        return True
    if force_fp8:
        return True
    # Asymmetric / P=16 paths (is_sym_fast=False) benefit from FP8-MMA earlier (m_act >= 16)
    if is_sym_fast is False:
        return int(m_act) >= 16
    return int(m_act) >= 32


def build_rht_matrix(
    head_dim: int, device: torch.device | str, seed: int = 1337
) -> torch.Tensor:
    if head_dim <= 0 or (head_dim & (head_dim - 1)) != 0:
        raise ValueError(f"ManifoldKV requires power-of-two head_dim, got {head_dim}")
    dev = _canon_device(device)
    key = (int(head_dim), str(dev), int(seed), False)
    with _CACHE_LOCK:
        cached = _RHT_MATRIX_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.inference_mode(False), torch.no_grad():
        g = torch.Generator(device="cpu").manual_seed(seed + head_dim)
        Q, R = torch.linalg.qr(
            torch.randn((head_dim, head_dim), generator=g, dtype=torch.float64)
        )
        signs = torch.sign(torch.diag(R))
        signs[signs == 0] = 1.0
        mat = (Q * signs.unsqueeze(0)).to(device=dev, dtype=torch.float32).contiguous()
    if not _is_graph_capturing(dev):
        with _CACHE_LOCK:
            if len(_RHT_MATRIX_CACHE) >= 32:
                _RHT_MATRIX_CACHE.pop(next(iter(_RHT_MATRIX_CACHE)))
            _RHT_MATRIX_CACHE[key] = mat
    return mat


def _rope_pair_rms(
    g: torch.Tensor,
    rotary_dim: int,
    is_neox_style: bool = True,
    *,
    active_pairs: int | None = None,
    rope_dim_offset: int = 0,
) -> torch.Tensor:
    gf = torch.nan_to_num(
        g.detach().float(), nan=0.0, posinf=0.0, neginf=0.0
    )
    if gf.ndim == 0:
        gf = gf.reshape(1)
    out = gf.abs().clone()
    D = gf.shape[-1]
    off = min(max(int(rope_dim_offset), 0), D)
    off -= off & 1
    rdim = min(max(int(rotary_dim), 0), D - off)
    rdim -= rdim & 1
    if rdim > 0:
        inv_sqrt2 = 0.7071067811865476
        if is_neox_style:
            half = rdim // 2
            n_act = half if active_pairs is None else min(max(int(active_pairs), 0), half)
            if n_act > 0:
                bar = torch.hypot(
                    gf[..., off : off + n_act],
                    gf[..., off + half : off + half + n_act],
                ) * inv_sqrt2
                out[..., off : off + n_act] = bar
                out[..., off + half : off + half + n_act] = bar
        else:
            n_pairs = rdim // 2
            n_act = n_pairs if active_pairs is None else min(max(int(active_pairs), 0), n_pairs)
            end_i = off + 2 * n_act
            if n_act > 0:
                even = gf[..., off:end_i:2]
                odd = gf[..., off + 1 : end_i : 2]
                bar = torch.hypot(even, odd) * inv_sqrt2
                out[..., off:end_i:2] = bar
                out[..., off + 1 : end_i : 2] = bar
    return out


def compute_postrope_cs_precond(
    k_norm_w: torch.Tensor,
    q_norm_w: torch.Tensor,
    rotary_dim: int,
    is_neox_style: bool = True,
    *,
    active_pairs: int | None = None,
    rope_dim_offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    bar_gk = _rope_pair_rms(
        k_norm_w,
        rotary_dim,
        is_neox_style=is_neox_style,
        active_pairs=active_pairs,
        rope_dim_offset=rope_dim_offset,
    )
    bar_gq = _rope_pair_rms(
        q_norm_w,
        rotary_dim,
        is_neox_style=is_neox_style,
        active_pairs=active_pairs,
        rope_dim_offset=rope_dim_offset,
    ).to(bar_gk.device)
    valid = (bar_gk > 1e-8) & (bar_gq > 1e-8)
    ratio = torch.sqrt(bar_gk.clamp_min(1e-8) / bar_gq.clamp_min(1e-8)).clamp(0.25, 4.0)
    d_q = torch.where(valid, ratio, torch.ones_like(ratio))
    # d_q is strictly in [0.25, 4.0], so 1.0 / d_q is bounded in [0.25, 4.0] and
    # ALWAYS preserves exact inner-product invariance <q R_q, k R_k> == <q, k>.
    return d_q, 1.0 / d_q


def compute_weight_cs_precond(
    w_k: torch.Tensor,
    w_q: torch.Tensor,
    rotary_dim: int,
    *,
    k_norm_w: torch.Tensor | None = None,
    q_norm_w: torch.Tensor | None = None,
    is_neox_style: bool = True,
    active_pairs: int | None = None,
    rope_dim_offset: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-calibration Weight-CS++ preconditioning combining projection row norms + QK-norm.

    Supports both 2D `(D, d_in)` and 3D GQA/MHA `(H_kv, D, d_in)` / `(H_q, D, d_in)` weights
    (RMS-pooling `w_q` across `G = H_q // H_kv` GQA groups to match `H_kv`).
    """
    wk_f = torch.nan_to_num(w_k.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
    wq_f = torch.nan_to_num(w_q.detach().float(), nan=0.0, posinf=0.0, neginf=0.0).to(
        wk_f.device
    )
    if wk_f.numel() > 0 and wq_f.numel() > 0:
        w_amax = torch.maximum(wk_f.abs().amax(), wq_f.abs().amax())
        if float(w_amax.item()) > 1e12:
            w_inv = 1.0 / w_amax.clamp_min(1.0)
            wk_f = wk_f * w_inv
            wq_f = wq_f * w_inv
    wk_norm = torch.linalg.vector_norm(wk_f, dim=-1)
    wq_norm = torch.linalg.vector_norm(wq_f, dim=-1)
    if k_norm_w is not None:
        kn = torch.nan_to_num(
            k_norm_w.detach().float(), nan=0.0, posinf=0.0, neginf=0.0
        ).abs().to(wk_norm.device)
        if kn.ndim == 1 and wk_norm.ndim == 2:
            kn = kn.unsqueeze(0)
        wk_norm = torch.nan_to_num(wk_norm * kn, nan=0.0, posinf=0.0, neginf=0.0)
    # Apply (D,) or (H_q, D) q_norm_w BEFORE GQA pooling; defer (H_kv, D) q_norm_w until AFTER pooling (#280 P1-1 / #399 #3)
    q_norm_after_pool: torch.Tensor | None = None
    if q_norm_w is not None:
        qn = torch.nan_to_num(
            q_norm_w.detach().float(), nan=0.0, posinf=0.0, neginf=0.0
        ).abs().to(wq_norm.device)
        if qn.ndim == 1 and wq_norm.ndim == 2:
            qn = qn.unsqueeze(0)
        if (
            wk_norm.ndim == 2
            and wq_norm.ndim == 2
            and qn.ndim == 2
            and qn.shape[0] == wk_norm.shape[0]
            and qn.shape[0] != wq_norm.shape[0]
        ):
            q_norm_after_pool = qn
        else:
            wq_norm = torch.nan_to_num(wq_norm * qn, nan=0.0, posinf=0.0, neginf=0.0)
    if wk_norm.ndim == 2 and wq_norm.ndim == 2 and wq_norm.shape[0] != wk_norm.shape[0]:
        Hk, Hq = wk_norm.shape[0], wq_norm.shape[0]
        if Hk > 0 and Hq % Hk == 0:
            G = Hq // Hk
            wq_norm = (
                torch.linalg.vector_norm(
                    wq_norm.reshape(Hk, G, wq_norm.shape[-1]), dim=1
                )
                / math.sqrt(float(G))
            )
    if q_norm_after_pool is not None:
        wq_norm = torch.nan_to_num(
            wq_norm * q_norm_after_pool, nan=0.0, posinf=0.0, neginf=0.0
        )
    return compute_postrope_cs_precond(
        wk_norm,
        wq_norm,
        rotary_dim,
        is_neox_style=is_neox_style,
        active_pairs=active_pairs,
        rope_dim_offset=rope_dim_offset,
    )


def compute_online_v_coherence_scale(
    y: torch.Tensor, y_hat_ols: torch.Tensor
) -> torch.Tensor:
    """Online per-block Value-coherence optimal multiplier `c_b*` (Prop. 1(3)).

    Args:
        y: `[B, ..., D]` centered rotated Value residuals.
        y_hat_ols: `[B, ..., D]` OLS reconstructions `s_ols * q_t`.

    Returns:
        `c_b*` tensor of shape `y.shape[1:-1]` (one scalar per head) in `[1, 1/(1-delta_b)]`.
    """
    yf = torch.nan_to_num(y.float(), nan=0.0, posinf=0.0, neginf=0.0)
    yhf = torch.nan_to_num(y_hat_ols.float(), nan=0.0, posinf=0.0, neginf=0.0)
    # Rescale per head by amax before squaring so large FP32/BF16 inputs (>= 1e19)
    # cannot overflow to Inf/NaN (#280 P1-1 / #399 #3).
    h_amax = torch.maximum(yf.abs().amax(dim=(0, -1)), yhf.abs().amax(dim=(0, -1)))
    h_scale = h_amax.clamp_min(1e-12).unsqueeze(0).unsqueeze(-1)
    h_pos = h_amax.unsqueeze(0).unsqueeze(-1) > 0.0
    yf = torch.where(h_pos, yf / h_scale, torch.zeros_like(yf))
    yhf = torch.where(h_pos, yhf / h_scale, torch.zeros_like(yhf))
    tot_y_sq = yf.square().sum(dim=(0, -1))
    err_sq = (yf - yhf).square().sum(dim=(0, -1))
    delta_b = (err_sq / tot_y_sq.clamp_min(1e-12)).clamp(0.0, 0.5)
    one_m_d = (1.0 - delta_b).clamp_min(1e-3)
    sum_y = yf.sum(dim=0)
    rho_v = sum_y.square().sum(dim=-1) / tot_y_sq.clamp_min(1e-12)
    eta = yhf - one_m_d.unsqueeze(0).unsqueeze(-1) * yf
    tot_eta_sq = eta.square().sum(dim=(0, -1))
    rho_eta = torch.where(
        tot_eta_sq > 1e-12,
        eta.sum(dim=0).square().sum(dim=-1) / tot_eta_sq.clamp_min(1e-12),
        torch.zeros_like(tot_eta_sq),
    )
    denom = one_m_d + delta_b * (rho_eta / rho_v.clamp_min(1.0))
    c_star = (1.0 / denom.clamp_min(1e-3)).clamp(min=1.0)
    c_star = torch.minimum(c_star, 1.0 / one_m_d)
    # Only apply c* > 1 when genuine positive residual coherence exists (rho_v > 1.0)
    # and c_star is finite.
    return torch.where(
        (tot_y_sq > 1e-12) & (rho_v > 1.0) & torch.isfinite(c_star),
        c_star,
        torch.ones_like(c_star),
    )


def _is_unit_offset_norm(norm_mod: object, w: torch.Tensor | None) -> bool:
    if getattr(norm_mod, "add_unit_offset", False):
        return True
    if getattr(norm_mod, "scale_shift", 0.0) == 1.0:
        return True
    if w is not None and getattr(w, "dummy_weight_value", None) == 0.0:
        return True
    cls_name = type(norm_mod).__name__.lower()
    return any(tok in cls_name for tok in ("gemma", "qwen3_5", "qwen3next"))


def _effective_qk_norm_weight(norm_mod: object, D: int) -> torch.Tensor | None:
    """Return effective per-channel affine gain `g` of a Q/K norm module.

    Handles standard RMSNorm/LayerNorm (`g = weight`), zero-centered
    Gemma/Qwen3-Next/Qwen3.5 RMSNorm (`g = 1.0 + weight`), per-head/full-width
    RMSNorm (`w.numel() == H * D` RMS-pooled across `H` to `(D,)`, excluding
    mean-subtracting LayerNorm), and weightless norms (`has_weight=False` -> `g = 1.0`).
    """
    w = getattr(norm_mod, "weight", None)
    unit_hint = _is_unit_offset_norm(norm_mod, w)
    if w is not None and w.numel() != D:
        # Support per-head / full-width RMSNorm weights (Command-A/R, OLMo-Hybrid,
        # MiniMax-M2, K2-Horizon) where w.numel() == H * D (never mean-subtracting LayerNorm).
        cls_low = type(norm_mod).__name__.lower()
        has_bias = getattr(norm_mod, "bias", None) is not None
        is_mean_ln = isinstance(norm_mod, torch.nn.LayerNorm) or (
            "layernorm" in cls_low and "rms" not in cls_low
        )
        if (
            D > 0
            and w.numel() > D
            and (w.numel() % D) == 0
            and w.device.type != "meta"
            and (not is_mean_ln)
            and (not has_bias)
        ):
            wf = w.detach().float().reshape(-1, D)
            if not torch.isfinite(wf).all():
                return None
            if unit_hint:
                wf = wf + 1.0
            return wf.square().mean(dim=0).sqrt()
        return None
    if w is None and not callable(norm_mod):
        return None

    eps = float(
        getattr(norm_mod, "variance_epsilon", getattr(norm_mod, "eps", 0.0)) or 0.0
    )
    # Never invoke live forward() on TP-collective norms (e.g. MiniMaxText01RMSNormTP)
    # during model loading, as their forward triggers tensor_model_parallel_all_reduce.
    is_tp_collective = (
        "tp" in type(norm_mod).__name__.lower()
        or hasattr(norm_mod, "weight_shard_world_size")
        or hasattr(norm_mod, "tp_group")
    )

    if (
        callable(norm_mod)
        and not is_tp_collective
        and D >= 2
        and (D % 2 == 0)
        and (w is None or w.device.type != "meta")
    ):
        dev = w.device if w is not None else torch.device("cpu")
        dt = w.dtype if (w is not None and w.is_floating_point()) else torch.float32
        try:
            with torch.no_grad():
                v = torch.empty((1, D), device=dev, dtype=dt)
                v[0, 0::2] = 1.0
                v[0, 1::2] = -1.0
                y_pos = norm_mod(v.clone())
                if isinstance(y_pos, tuple):
                    y_pos = y_pos[0]
                y_neg = norm_mod((-v).clone())
                if isinstance(y_neg, tuple):
                    y_neg = y_neg[0]
                if y_pos.numel() == D and y_neg.numel() == D:
                    g_probe = (
                        0.5
                        * (y_pos.float() - y_neg.float()).reshape(D)
                        * v.float().reshape(D)
                        * ((1.0 + eps) ** 0.5)
                    )
                    if torch.isfinite(g_probe).all():
                        if w is None:
                            return g_probe.detach()
                        wf = w.detach().float().reshape(D)
                        if not torch.isfinite(wf).all():
                            return None
                        err_direct = (
                            ((g_probe - wf).abs() / wf.abs().clamp_min(1.0))
                            .median()
                            .item()
                        )
                        err_unit = (
                            (
                                (g_probe - (wf + 1.0)).abs()
                                / (wf + 1.0).abs().clamp_min(1.0)
                            )
                            .median()
                            .item()
                        )
                        if abs(err_unit - err_direct) < 1e-4:
                            return wf + 1.0 if unit_hint else wf
                        if err_unit < 0.05 and err_unit < err_direct:
                            return wf + 1.0
                        if err_direct < 0.05:
                            return wf
                        return g_probe.detach()
        except Exception:
            pass

    if w is None:
        return None
    wf = w.detach().float().reshape(D)
    if not torch.isfinite(wf).all():
        return None
    return wf + 1.0 if unit_hint else wf


def _resolve_text_config(model: torch.nn.Module) -> object | None:
    """Return the language/text config for both pure-LLM and multimodal VLM wrappers.

    Multimodal wrappers such as `Qwen3_5ForConditionalGeneration` keep `layer_types`,
    `partial_rotary_factor`, `rope_parameters`, `head_dim`, etc. inside
    `model.config.text_config` (or `get_text_config()`), not on the top-level config.
    """
    cfg = getattr(model, "config", None)
    if cfg is not None:
        tc = getattr(cfg, "text_config", None)
        if tc is not None:
            return tc
        get_tc = getattr(cfg, "get_text_config", None)
        if callable(get_tc):
            try:
                tc = get_tc()
                if tc is not None:
                    return tc
            except Exception:
                pass
        return cfg
    get_lm = getattr(model, "get_language_model", None)
    if callable(get_lm):
        try:
            lm = get_lm()
            if lm is not None:
                lm_cfg = getattr(lm, "config", None)
                if lm_cfg is not None:
                    return lm_cfg
        except Exception:
            pass
    inner = getattr(model, "model", None)
    if inner is not None:
        return getattr(inner, "config", None)
    return None


def _detect_hybrid_attention_model(model: torch.nn.Module) -> bool:
    raw_cfg = getattr(model, "config", None)
    text_cfg = _resolve_text_config(model)
    for cfg in (text_cfg, raw_cfg):
        if cfg is None:
            continue
        for attr in ("layer_types", "layers_block_type", "block_types"):
            layer_types = getattr(cfg, attr, None)
            if isinstance(layer_types, (list, tuple)) and layer_types:
                uniq = {str(t).lower() for t in layer_types}
                if any(t in _ATTN_LAYER_TYPES for t in uniq) and any(
                    t not in _ATTN_LAYER_TYPES for t in uniq
                ):
                    return True
        if getattr(cfg, "hybrid_override_pattern", None):
            return True
        n_layers = getattr(cfg, "num_hidden_layers", None)
        for idx_attr in ("full_attn_idxs", "attn_layer_indices"):
            idxs = getattr(cfg, idx_attr, None)
            if isinstance(idxs, (list, tuple, set)) and len(idxs) > 0:
                if not isinstance(n_layers, int) or len(idxs) < n_layers:
                    return True
        period = getattr(cfg, "attn_layer_period", None)
        if isinstance(period, int) and period > 1:
            return True
        for ssm_attr in ("mamba_num_heads", "mamba_d_ssm", "linear_num_key_heads"):
            v = getattr(cfg, ssm_attr, None)
            if isinstance(v, int) and v > 0:
                return True
    return False


def _iter_child_attns(mod: object) -> list[object]:
    """Return leaf attention module(s) owned by `mod`, expanding `nn.ModuleList`
    containers used by looped/recurrent transformers (`IQuestLoopCoder`, `Dory`)."""
    raw = getattr(mod, "attn", None)
    if raw is None:
        return []
    if isinstance(raw, (torch.nn.ModuleList, list, tuple)):
        return [a for a in raw if a is not None and not isinstance(a, (torch.nn.ModuleList, list, tuple))]
    return [raw]


def _find_qk_norms(mod: object) -> tuple[object | None, object | None]:
    for q_attr, k_attr in (
        ("q_norm", "k_norm"),
        ("q_layernorm", "k_layernorm"),
        ("query_layernorm", "key_layernorm"),
    ):
        qn = getattr(mod, q_attr, None)
        kn = getattr(mod, k_attr, None)
        if qn is not None and kn is not None:
            return qn, kn
    return None, None


def _extract_rope_layout_hints(
    mod: torch.nn.Module, model: torch.nn.Module, head_dim: int
) -> tuple[int | None, int]:
    """Return `(active_pairs, rope_dim_offset)` for proportional/suffix/permuted RoPE."""
    # Suffix RoPE (DeepSeek-V2/V3 non-MLA, MiniCPM3): rotates [qk_nope_head_dim : ]
    nope_d = int(getattr(mod, "qk_nope_head_dim", 0) or 0)
    rope_d = int(getattr(mod, "qk_rope_head_dim", 0) or 0)
    if nope_d > 0 and rope_d > 0 and nope_d + rope_d <= head_dim:
        return rope_d // 2, nope_d
    # K2Horizon unfolded partial RoPE: rotates NeoX pairs (m, m + D//2) for m < rope_head_dim // 2
    if (
        hasattr(mod, "fold_rope_weights")
        and (not getattr(mod, "fold_rope_weights", True))
        and isinstance(getattr(mod, "rope_head_dim", None), int)
        and 0 < int(getattr(mod, "rope_head_dim")) < head_dim
    ):
        return int(getattr(mod, "rope_head_dim")) // 2, 0
    # Gemma-4 proportional RoPE (`rotary_emb.rope_angles`)
    rot_emb = getattr(mod, "rotary_emb", None) or getattr(model, "rotary_emb", None)
    if rot_emb is not None:
        ra = getattr(rot_emb, "rope_angles", None)
        if isinstance(ra, int) and ra > 0:
            return int(ra), 0
        if isinstance(ra, torch.Tensor) and ra.numel() > 0:
            return int(ra.numel()), 0
    return None, 0


def attach_manifold_qk_norm_weights(
    model: torch.nn.Module,
    *,
    require_manifold_attn: bool = False,
) -> int:
    is_hybrid = _detect_hybrid_attention_model(model)
    attached = 0
    for mod_name, mod in model.named_modules():
        if _is_mm_encoder_subpath(mod_name):
            continue
        attns = [
            a
            for a in _iter_child_attns(mod)
            if not _is_non_manifold_attn(a, require_manifold_attn=require_manifold_attn)
        ]
        if not attns:
            continue
        if is_hybrid:
            for a in attns:
                a._mkv_is_hybrid = True
        q_norm, k_norm = _find_qk_norms(mod)
        if k_norm is None or q_norm is None:
            continue
        kw_raw = getattr(k_norm, "weight", None)
        D = (
            getattr(attns[0], "head_size", None)
            or getattr(mod, "head_dim", None)
            or (kw_raw.numel() if kw_raw is not None else 0)
        )
        if not isinstance(D, int) or D <= 0:
            continue
        kw = _effective_qk_norm_weight(k_norm, D)
        qw = _effective_qk_norm_weight(q_norm, D)
        if kw is None or qw is None:
            continue
        rot_dim, _, is_neox, _ = _extract_rope_info(mod, model, D)
        act_pairs, rope_off = _extract_rope_layout_hints(mod, model, D)
        # For K2Horizon unfolded partial RoPE, pairs are (m, m + D//2) so rot_dim=D with active_pairs=rope_head_dim//2
        if (
            hasattr(mod, "fold_rope_weights")
            and (not getattr(mod, "fold_rope_weights", True))
            and act_pairs is not None
        ):
            rot_dim = D
        for a in attns:
            a._mkv_qk_norm = (kw.detach(), qw.detach(), int(rot_dim))
            a._mkv_qk_norm_neox = bool(is_neox)
            a._mkv_qk_norm_rope_layout = (act_pairs, int(rope_off))
        attached += 1
    return attached


def _extract_rope_info(
    mod: torch.nn.Module, model: torch.nn.Module, head_dim: int
) -> tuple[int, float, bool, bool]:
    """Extract `(rotary_dim, rope_base, is_neox_style, is_standard_rope)` from an attention module.

    Handles all enterprise NoPE patterns (Nemotron-H/3, Granite-4.0-H, Command-A/R7B,
    Cohere2-MoE, EXAONE-4, OLMo-Hybrid, AFMoE), suffix/permuted partial RoPE (DeepSeek-V2/V3
    non-MLA, MiniCPM3, K2-Horizon), Gemma-4 proportional RoPE, HF unified `RotaryEmbedding`
    (`rope_type`, `attention_scaling`, `long_inv_freq`), nested `rope_parameters` dicts,
    and meta-device weights.
    """
    cfg = _resolve_text_config(model)
    # 1. Explicit & conditional module/config NoPE detection BEFORE model.rotary_emb fallback
    mod_rd = getattr(mod, "rotary_dim", None)
    mod_sw = getattr(mod, "sliding_window", None)
    if mod_sw is None:
        child_attns = _iter_child_attns(mod)
        if child_attns:
            mod_sw = getattr(child_attns[0], "sliding_window", None)
    if (
        getattr(mod, "is_nope", False)
        or getattr(mod, "nope", False)
        or getattr(mod, "use_rope", True) is False
        or getattr(mod, "_use_rope", True) is False
        or (isinstance(mod_rd, int) and mod_rd == 0)
        or (
            cfg is not None
            and str(getattr(cfg, "position_embedding_type", "") or "").lower() == "nope"
        )
        # Conditional-RoPE global NoPE layers with non-None self.rotary_emb:
        # Command-A / Command-R7B (`v1=False` & global `sliding_window is None`)
        or (hasattr(mod, "v1") and (not getattr(mod, "v1")) and mod_sw is None)
        # Cohere2-MoE (`force_rope=False` & global `sliding_window is None`)
        or (hasattr(mod, "force_rope") and (not getattr(mod, "force_rope")) and mod_sw is None)
        # EXAONE-4 (`apply_rope_all_layers=False` & global `sliding_window is None`)
        or (
            hasattr(mod, "apply_rope_all_layers")
            and (not getattr(mod, "apply_rope_all_layers"))
            and mod_sw is None
        )
        # AFMoE (`is_local_attention=False` & `rotary_emb is None`)
        or (
            hasattr(mod, "is_local_attention")
            and (not getattr(mod, "is_local_attention"))
            and getattr(mod, "rotary_emb", None) is None
        )
        # Module explicitly defines `self.rotary_emb = None` (Granite-4.0-H, OLMo-Hybrid, AFMoE)
        or (hasattr(mod, "rotary_emb") and getattr(mod, "rotary_emb") is None)
    ):
        return 0, 10000.0, True, False

    rot_emb = getattr(mod, "rotary_emb", None)
    if rot_emb is None:
        rot_emb = getattr(model, "rotary_emb", None)
    if rot_emb is None:
        inner = getattr(model, "model", None)
        if inner is not None:
            rot_emb = getattr(inner, "rotary_emb", None)
    if rot_emb is None:
        get_lm = getattr(model, "get_language_model", None)
        if callable(get_lm):
            try:
                lm = get_lm()
                if lm is not None:
                    rot_emb = getattr(lm, "rotary_emb", None)
                    if rot_emb is None:
                        lm_inner = getattr(lm, "model", None)
                        if lm_inner is not None:
                            rot_emb = getattr(lm_inner, "rotary_emb", None)
            except Exception:
                pass

    # Absent `rotary_emb` everywhere + no `rope_theta`/`rope_parameters` on a real
    # model config (e.g. NemotronHAttention / Nemotron-3 NoPE) or explicit Nemotron/NoPE class.
    if rot_emb is None:
        mod_cls_l = type(mod).__name__.lower()
        model_cls_l = type(model).__name__.lower()
        explicit_nope_cls = ("nemotron" in mod_cls_l) or ("nope" in mod_cls_l) or ("nemotron" in model_cls_l)
        has_cfg_rope = cfg is not None and (
            getattr(cfg, "rope_theta", None) is not None
            or getattr(cfg, "rope_parameters", None) is not None
            or getattr(cfg, "rope_scaling", None) is not None
        )
        if (explicit_nope_cls or cfg is not None) and (not has_cfg_rope) and not (isinstance(mod_rd, int) and mod_rd > 0):
            return 0, 10000.0, True, False

    is_standard = True
    # Suffix RoPE (`DeepseekV2Attention`, `MiniCPM3Attention`) and unfolded partial RoPE (`K2HorizonAttention`)
    if (
        int(getattr(mod, "qk_nope_head_dim", 0) or 0) > 0
        and int(getattr(mod, "qk_rope_head_dim", 0) or 0) > 0
    ):
        is_standard = False
    if (
        hasattr(mod, "fold_rope_weights")
        and (not getattr(mod, "fold_rope_weights", True))
        and int(getattr(mod, "rope_head_dim", head_dim) or head_dim) < head_dim
    ):
        is_standard = False

    if rot_emb is not None:
        raw_rd = getattr(rot_emb, "rotary_dim", None)
        if isinstance(raw_rd, int):
            rot_dim = int(raw_rd)
        elif isinstance(mod_rd, int):
            rot_dim = int(mod_rd)
        else:
            rot_dim = int(head_dim)
        if rot_dim <= 0:
            return 0, 10000.0, True, False
        is_neox = bool(getattr(rot_emb, "is_neox_style", True))
        base = getattr(rot_emb, "base", None)
        if base is None:
            base = getattr(rot_emb, "rope_theta", None)
        cls_name = type(rot_emb).__name__.lower()
        for tag in (
            "mrope",
            "yarn",
            "llama3",
            "dynamic",
            "linear",
            "longrope",
            "su",
            "ntk",
            "scaled",
            "fope",
            "vision",
            "ernie",
            "gemma4",
        ):
            if tag in cls_name:
                is_standard = False
                break
        if (
            getattr(rot_emb, "rope_angles", None) is not None
            or getattr(rot_emb, "nope_angles", None) is not None
        ):
            is_standard = False
        # HF Transformers >= 4.45 unified RotaryEmbedding (`rope_type`, `attention_scaling`, `long_inv_freq`)
        hf_rt = str(getattr(rot_emb, "rope_type", "default") or "default").lower()
        if hf_rt not in ("default", "none", ""):
            is_standard = False
        if float(getattr(rot_emb, "attention_scaling", 1.0) or 1.0) != 1.0:
            is_standard = False
        if getattr(rot_emb, "long_inv_freq", None) is not None:
            is_standard = False
        if float(getattr(rot_emb, "mscale", 1.0) or 1.0) != 1.0:
            is_standard = False
        if float(getattr(rot_emb, "scaling_factor", 1.0) or 1.0) != 1.0:
            is_standard = False
        if getattr(rot_emb, "mrope_section", None) is not None:
            is_standard = False
    else:
        p_rot = getattr(cfg, "partial_rotary_factor", None) if cfg is not None else None
        if isinstance(mod_rd, int) and mod_rd > 0:
            rot_dim = mod_rd
        elif isinstance(p_rot, (int, float)) and 0.0 < float(p_rot) < 1.0:
            rot_dim = int(round(head_dim * float(p_rot)))
        else:
            rot_dim = int(head_dim)
        is_neox = bool(getattr(mod, "is_neox_style", True))
        base = None

    if cfg is not None:
        rs = getattr(cfg, "rope_scaling", None)
        if isinstance(rs, dict):
            rtype = str(rs.get("rope_type", rs.get("type", "default")) or "default").lower()
            if rtype not in ("default", "none", ""):
                is_standard = False
            if rs.get("mrope_section") is not None:
                is_standard = False
        if base is None:
            base = getattr(cfg, "rope_theta", None)
        rp = getattr(cfg, "rope_parameters", None)
        if isinstance(rp, dict):
            rp_rt = str(rp.get("rope_type", rp.get("type", "default")) or "default").lower()
            if rp_rt not in ("default", "none", ""):
                is_standard = False
            if rp.get("mrope_section") is not None or rp.get("mrope_interleaved"):
                is_standard = False
            if base is None:
                base = rp.get("rope_theta")
            is_swa = mod_sw is not None
            sub_key = "sliding_attention" if is_swa else "full_attention"
            sub_rp = rp.get(sub_key)
            if not isinstance(sub_rp, dict):
                sub_rp = next((v for v in rp.values() if isinstance(v, dict)), None)
            if isinstance(sub_rp, dict):
                if base is None:
                    base = sub_rp.get("rope_theta")
                sub_rt = str(sub_rp.get("rope_type", sub_rp.get("type", "default")) or "default").lower()
                if sub_rt not in ("default", "none", ""):
                    is_standard = False
                if sub_rp.get("mrope_section") is not None or sub_rp.get("mrope_interleaved"):
                    is_standard = False

    rope_base = float(base) if base is not None else 10000.0
    if rot_emb is not None and is_standard and rot_dim > 0:
        inv_freq = getattr(rot_emb, "inv_freq", None)
        if (
            isinstance(inv_freq, torch.Tensor)
            and inv_freq.device.type != "meta"
            and inv_freq.ndim == 1
            and inv_freq.numel() > 0
        ):
            if inv_freq.numel() != rot_dim // 2:
                is_standard = False
            else:
                from gigakv.codec import rope_inv_freq

                # Always compare inv_freq in FP64 on CPU so Intel Arc XPU (has_fp64=False)
                # never allocates torch.float64 on the accelerator during model load.
                expected = rope_inv_freq(rot_dim, base=rope_base, device="cpu")
                actual = inv_freq.detach().to(device="cpu", dtype=torch.float64)
                rel_err = ((actual - expected).abs() / expected.abs().clamp_min(1e-12)).max().item()
                if rel_err > 1e-3:
                    is_standard = False
        else:
            # Verify cos_sin_cache at multiple positions (1, 17, 1024) when inv_freq is absent
            csc = getattr(rot_emb, "cos_sin_cache", None)
            if (
                isinstance(csc, torch.Tensor)
                and csc.device.type != "meta"
                and csc.ndim == 2
                and csc.shape[0] > 1
                and csc.shape[1] == rot_dim
            ):
                from gigakv.codec import rope_inv_freq

                expected = rope_inv_freq(rot_dim, base=rope_base, device="cpu").to(torch.float64)
                half = rot_dim // 2
                max_p = int(csc.shape[0]) - 1
                probe_ps = sorted({1, min(17, max_p), min(1024, max_p)})
                for p_chk in probe_ps:
                    c_p = csc[p_chk, :half].detach().to(device="cpu", dtype=torch.float64)
                    s_p = csc[p_chk, half:].detach().to(device="cpu", dtype=torch.float64)
                    ang = expected * float(p_chk)
                    err_c = (c_p - torch.cos(ang)).abs().max().item()
                    err_s = (s_p - torch.sin(ang)).abs().max().item()
                    if max(err_c, err_s) > 1e-2:
                        is_standard = False
                        break
    return int(rot_dim), rope_base, bool(is_neox), bool(is_standard)


def _extract_rope_params(
    mod: torch.nn.Module, model: torch.nn.Module, head_dim: int
) -> tuple[int, float, bool]:
    """Extract `(rotary_dim, rope_base, is_neox_style)` from an attention module or model config."""
    rot_dim, rope_base, is_neox, _ = _extract_rope_info(mod, model, head_dim)
    return rot_dim, rope_base, is_neox


def _refresh_dual_band_carrier_inplace(
    old_carrier: object, new_carrier: object
) -> bool:
    """Update a matching-shape Case-A `DualBandCarrier` and any cached GPU buffers
    (`_DUAL_BAND_QAB_CACHE` and `DualBandCarrier._dev_cache`) in-place via `.copy_()`.

    Preserves GPU tensor pointers across RLHF weight reloads while FULL CUDA Graphs
    remain live. Returns `True` if updated in-place, `False` if shapes/layout differ
    and the caller must replace the carrier object.
    """
    if old_carrier is None or new_carrier is None or old_carrier is new_carrier:
        return old_carrier is new_carrier and old_carrier is not None
    old_cf = getattr(old_carrier, "c_fast", None)
    new_cf = getattr(new_carrier, "c_fast", None)
    old_am = getattr(old_carrier, "active_mask", None)
    new_am = getattr(new_carrier, "active_mask", None)
    old_idx = getattr(old_carrier, "fast_pair_indices", None)
    new_idx = getattr(new_carrier, "fast_pair_indices", None)
    old_om = getattr(old_carrier, "omega_fast", None)
    new_om = getattr(new_carrier, "omega_fast", None)
    if not (
        isinstance(old_cf, torch.Tensor)
        and isinstance(new_cf, torch.Tensor)
        and isinstance(old_am, torch.Tensor)
        and isinstance(new_am, torch.Tensor)
        and isinstance(old_idx, torch.Tensor)
        and isinstance(new_idx, torch.Tensor)
        and isinstance(old_om, torch.Tensor)
        and isinstance(new_om, torch.Tensor)
    ):
        return False
    if (
        old_cf.shape != new_cf.shape
        or old_am.shape != new_am.shape
        or old_idx.shape != new_idx.shape
        or old_om.shape != new_om.shape
        or int(getattr(old_carrier, "rotary_dim", -1))
        != int(getattr(new_carrier, "rotary_dim", -2))
        or bool(getattr(old_carrier, "is_neox_style", True))
        != bool(getattr(new_carrier, "is_neox_style", True))
    ):
        return False
    if old_idx.numel() > 0 and not torch.equal(
        old_idx.detach().cpu(), new_idx.detach().cpu()
    ):
        return False
    if old_om.numel() > 0 and not torch.allclose(
        old_om.detach().cpu().double(),
        new_om.detach().cpu().double(),
        rtol=1e-6,
        atol=1e-12,
    ):
        return False

    with torch.inference_mode(old_cf.is_inference()), torch.no_grad():
        old_cf.copy_(new_cf.detach().to(device=old_cf.device, dtype=old_cf.dtype))
    with torch.inference_mode(old_am.is_inference()), torch.no_grad():
        old_am.copy_(new_am.detach().to(device=old_am.device, dtype=old_am.dtype))

    if hasattr(old_carrier, "_mkv_any_active"):
        try:
            delattr(old_carrier, "_mkv_any_active")
        except Exception:
            try:
                object.__setattr__(old_carrier, "_mkv_any_active", None)
            except Exception:
                pass

    new_cf_ver = _tensor_version(old_cf)
    new_mk_ver = _tensor_version(old_am)
    new_om_ver = _tensor_version(old_om)

    # Update DualBandCarrier._dev_cache (`cf_masked` used by `_strip_dual_band_keys`)
    # in-place and re-key to bumped tensor versions so CG-captured store pointers stay valid.
    dev_cache = getattr(old_carrier, "_dev_cache", None)
    if isinstance(dev_cache, dict) and dev_cache:
        for dk in list(dev_cache.keys()):
            d_entry = dev_cache.pop(dk, None)
            if not (isinstance(d_entry, tuple) and len(d_entry) == 4):
                continue
            cf_masked_old, omega_dev, idx_dev, omega_cpu_f64 = d_entry
            if not isinstance(cf_masked_old, torch.Tensor):
                continue
            dev_t = cf_masked_old.device
            with torch.inference_mode(cf_masked_old.is_inference()), torch.no_grad():
                cf_d = old_cf.detach().to(device=dev_t, dtype=torch.float32)
                mk_d = old_am.detach().to(device=dev_t).view(-1, 1, 1)
                cf_m_new = torch.where(mk_d, cf_d, torch.zeros_like(cf_d)).contiguous()
                if (
                    cf_masked_old.shape == cf_m_new.shape
                    and cf_masked_old.dtype == cf_m_new.dtype
                ):
                    cf_masked_old.copy_(cf_m_new)
                    new_dk = (
                        (dk[0], new_cf_ver, new_mk_ver, new_om_ver, *dk[4:])
                        if len(dk) >= 4
                        else (dk[0], new_cf_ver, new_mk_ver)
                    )
                    dev_cache[new_dk] = (
                        cf_masked_old,
                        omega_dev,
                        idx_dev,
                        omega_cpu_f64,
                    )

    # Update all live `_DUAL_BAND_QAB_CACHE` `(c_re_q, c_im_q)` GPU buffers in-place
    # so captured FULL CUDA Graphs stay pointer-valid across RLHF weight reload.
    cid = id(old_carrier)
    Hk_c = int(old_cf.shape[0])
    with _CACHE_LOCK:
        matching_keys = [
            k for k in _DUAL_BAND_QAB_CACHE if len(k) >= 5 and k[0] == cid
        ]
        for k in matching_keys:
            entry = _DUAL_BAND_QAB_CACHE.get(k)
            if entry is None:
                continue
            ref, c_re_q, c_im_q, omega_dev, pair_idx_dev = entry
            is_same = (
                isinstance(ref, weakref.ReferenceType) and ref() is old_carrier
            ) or (ref is old_carrier)
            if not is_same:
                continue
            dev_str = k[1]
            Hq = int(k[2])
            if Hk_c <= 0 or Hq % Hk_c != 0:
                _DUAL_BAND_QAB_CACHE.pop(k, None)
                continue
            num_kv_groups = Hq // Hk_c
            dev_t = c_re_q.device
            with torch.inference_mode(False), torch.no_grad():
                cf_d = old_cf.detach().to(device=dev_t, dtype=torch.float32)
                mk_d = old_am.detach().to(device=dev_t).view(-1, 1, 1)
                cf_d = torch.where(mk_d, cf_d, torch.zeros_like(cf_d))
                cf_q = cf_d.repeat_interleave(num_kv_groups, dim=0)
                c_re_new = cf_q[:, :, 0].contiguous()
                c_im_new = cf_q[:, :, 1].contiguous()
            if (
                c_re_q.shape == c_re_new.shape
                and c_im_q.shape == c_im_new.shape
                and c_re_q.dtype == c_re_new.dtype
                and c_im_q.dtype == c_im_new.dtype
            ):
                with torch.inference_mode(c_re_q.is_inference()), torch.no_grad():
                    c_re_q.copy_(c_re_new)
                with torch.inference_mode(c_im_q.is_inference()), torch.no_grad():
                    c_im_q.copy_(c_im_new)
                _DUAL_BAND_QAB_CACHE.pop(k, None)
                new_k = (cid, dev_str, Hq, new_cf_ver, new_mk_ver)
                try:
                    new_ref: object = weakref.ref(
                        old_carrier,
                        lambda _r, _k=new_k: _DUAL_BAND_QAB_CACHE.pop(_k, None)
                        if (_DUAL_BAND_QAB_CACHE.get(_k) or (None,))[0] is _r
                        else None,
                    )
                except TypeError:
                    new_ref = old_carrier
                _DUAL_BAND_QAB_CACHE[new_k] = (
                    new_ref,
                    c_re_q,
                    c_im_q,
                    omega_dev,
                    pair_idx_dev,
                )
            else:
                _DUAL_BAND_QAB_CACHE.pop(k, None)
    return True


def attach_manifold_dual_band_carriers(
    model: torch.nn.Module,
    *,
    block_size: int = 64,
    max_fast_pairs: int = 16,
    attach_carrier: bool | None = None,
) -> int:
    """Attach RoPE/absorbed-R_v metadata to every attention layer, and (only when
    `attach_carrier` is enabled, defaulting to `is_dual_band_dc_enabled()`) attach
    Case-A Dual-Band DC `c_fast` carriers from `k_proj.bias` / `qkv_proj.bias`.

    Skips Case-A attachment when `k_norm`/`k_layernorm`/`key_layernorm`/`use_qk_norm` is
    present, RoPE is non-standard/scaled/NoPE, gated `qkv_proj.bias` has unknown slicing,
    or the bias head count disagrees with the layer's local KV head count (TP sharding).
    """
    from gigakv.codec import estimate_fast_carrier_from_bias

    do_attach = is_dual_band_dc_enabled() if attach_carrier is None else bool(attach_carrier)
    model._mkv_dual_band_block_size = int(block_size)
    model._mkv_dual_band_max_fast_pairs = int(max_fast_pairs)
    cfg = _resolve_text_config(model)
    frank_biases = getattr(model, "k_proj_biases", None)
    attached = 0
    layer_idx = 0
    for mod_name, mod in model.named_modules():
        if _is_mm_encoder_subpath(mod_name):
            continue
        raw_attns = _iter_child_attns(mod)
        valid_attns = [a for a in raw_attns if not _is_non_manifold_attn(a)]
        if raw_attns and not valid_attns:
            continue
        qkv_cand = getattr(mod, "qkv_proj", None) or getattr(mod, "query_key_value", None)
        has_proj = getattr(mod, "k_proj", None) is not None or qkv_cand is not None
        if not valid_attns and not has_proj:
            continue
        targets = valid_attns if valid_attns else [mod]
        target = targets[0]
        D = getattr(target, "head_size", None) or getattr(mod, "head_dim", None)
        if D is None and cfg is not None:
            D = getattr(cfg, "head_dim", None)
            if D is None:
                hs = getattr(cfg, "hidden_size", None)
                nh = getattr(cfg, "num_attention_heads", None)
                if hs and nh:
                    D = int(hs) // int(nh)
        if not isinstance(D, int) or D <= 0:
            continue
        Hk_local = (
            getattr(target, "num_kv_heads", None)
            or getattr(mod, "num_kv_heads", None)
            or getattr(mod, "num_key_value_heads", None)
        )
        Hk = (
            Hk_local
            or (getattr(cfg, "num_key_value_heads", None) if cfg is not None else None)
            or (getattr(cfg, "num_attention_heads", None) if cfg is not None else None)
        )
        Hq = (
            getattr(target, "num_heads", None)
            or getattr(mod, "num_heads", None)
            or (getattr(cfg, "num_attention_heads", None) if cfg is not None else None)
            or Hk
        )
        rot_dim, rope_base, is_neox, is_standard_rope = _extract_rope_info(mod, model, D)
        for t_att in targets:
            t_att._mkv_rope_params = (rot_dim, rope_base, is_neox)
            t_att._mkv_rope_is_standard = bool(is_standard_rope)
            # Propagate Frank absorbed R_v metadata if present on model or module,
            # unless target was explicitly marked unabsorbed (e.g. Multi-LoRA / KV-sharing).
            if getattr(t_att, "_mkv_absorbed_rv", None) is not False and (
                getattr(model, "absorbed_manifold_rv", False)
                or getattr(mod, "_mkv_absorbed_rv", False)
            ):
                t_att._mkv_absorbed_rv = True

        if not do_attach:
            layer_idx += 1
            continue
        if rot_dim <= 0 or not is_standard_rope:
            layer_idx += 1
            continue
        # Post-projection k_norm / k_layernorm / key_layernorm / use_qk_norm invalidates
        # raw k_proj.bias as a pre-RoPE carrier.
        qkn_attr = getattr(mod, "qk_norm", None)
        has_qkn = isinstance(qkn_attr, torch.nn.Module) or bool(qkn_attr) or bool(
            getattr(mod, "use_qk_norm", False)
        )
        if (
            getattr(mod, "k_norm", None) is not None
            or getattr(mod, "k_layernorm", None) is not None
            or getattr(mod, "key_layernorm", None) is not None
            or has_qkn
            or any(getattr(t_att, "_mkv_qk_norm", None) is not None for t_att in targets)
        ):
            layer_idx += 1
            continue

        k_bias: torch.Tensor | None = None
        k_proj = getattr(mod, "k_proj", None)
        if k_proj is not None and getattr(k_proj, "bias", None) is not None:
            k_bias = k_proj.bias
        elif qkv_cand is not None:
            qkv = qkv_cand
            b = getattr(qkv, "bias", None)
            shard_ids = getattr(qkv, "shard_ids", None)
            shard_ok = shard_ids is None or tuple(shard_ids) == ("q", "k", "v")
            if b is not None and shard_ok:
                part_sizes = getattr(qkv, "output_partition_sizes", None)
                out_sizes = getattr(qkv, "output_sizes", None)
                if part_sizes is not None and len(part_sizes) == 3:
                    q_sz, k_sz = int(part_sizes[0]), int(part_sizes[1])
                    if b.numel() >= q_sz + k_sz:
                        k_bias = b[q_sz : q_sz + k_sz]
                elif out_sizes is not None and len(out_sizes) == 3:
                    q_sz, k_sz, v_sz = int(out_sizes[0]), int(out_sizes[1]), int(out_sizes[2])
                    tp_sz = int(getattr(qkv, "tp_size", 1) or 1)
                    if q_sz + k_sz + v_sz == b.numel():
                        k_bias = b[q_sz : q_sz + k_sz]
                    elif (
                        tp_sz > 1
                        and (q_sz + k_sz + v_sz) == b.numel() * tp_sz
                        and q_sz % tp_sz == 0
                        and k_sz % tp_sz == 0
                    ):
                        q_l, k_l = q_sz // tp_sz, k_sz // tp_sz
                        k_bias = b[q_l : q_l + k_l]
                elif (
                    Hq is not None
                    and Hk is not None
                    and (not getattr(mod, "gated", False))
                    and (not getattr(mod, "attn_output_gate", False))
                ):
                    q_sz, k_sz = int(Hq) * D, int(Hk) * D
                    # Exact un-gated size match ONLY (never `>=`, which mis-slices MiniCPM5 gate bias!)
                    if b.numel() == (int(Hq) + 2 * int(Hk)) * D:
                        k_bias = b[q_sz : q_sz + k_sz]
        if k_bias is None and isinstance(frank_biases, dict):
            k_bias = frank_biases.get(mod_name)
            if k_bias is None:
                parsed_idx = parse_layer_index(mod_name)
                if parsed_idx is not None:
                    k_bias = frank_biases.get(parsed_idx)
            if k_bias is None:
                k_bias = frank_biases.get(layer_idx)
        if k_bias is None and getattr(mod, "k_proj_bias", None) is not None:
            k_bias = mod.k_proj_bias

        if k_bias is not None and k_bias.numel() > 0 and k_bias.numel() % D == 0:
            n_kh = k_bias.numel() // D
            if Hk_local is not None and n_kh != int(Hk_local):
                layer_idx += 1
                continue
            kb_dev = k_bias.detach().reshape(n_kh, D)
            with torch.inference_mode(False), torch.no_grad():
                carrier = estimate_fast_carrier_from_bias(
                    kb_dev,
                    rotary_dim=rot_dim,
                    block_size=block_size,
                    base=rope_base,
                    max_fast_pairs=max_fast_pairs,
                    is_neox_style=is_neox,
                )
            refreshed_ids: set[int] = set()
            for t_att in targets:
                old_c = getattr(t_att, "_mkv_dual_band_carrier", None)
                old_src = getattr(t_att, "_mkv_dual_band_source", None)
                can_inplace = (
                    old_c is not None and old_src not in ("block0", "case_b")
                )
                if can_inplace and (
                    id(old_c) in refreshed_ids
                    or _refresh_dual_band_carrier_inplace(old_c, carrier)
                ):
                    refreshed_ids.add(id(old_c))
                    t_att._mkv_dual_band_source = "bias"
                else:
                    t_att._mkv_dual_band_carrier = carrier
                    t_att._mkv_dual_band_source = "bias"
                t_att._mkv_dual_band_block_size = int(block_size)
                t_att._mkv_dual_band_max_fast_pairs = int(max_fast_pairs)
                t_att._mkv_dual_band_carrier_ever = True
            attached += 1
        layer_idx += 1
    return attached


_QUANTIZED_LINEAR_ATTRS: tuple[str, ...] = (
    "weight_scale",
    "weight_scale_inv",
    "input_scale",
    "qweight",
    "qzeros",
    "scales",
    "g_idx",
    "weight_zero_point",
    "w_q",
    "weight_packed",
    "weight_shape",
    "marlin_qweight",
    "quant_state",
    "base_layer",
    "lora_a_stacked",
    "lora_b_stacked",
    "punica_wrapper",
)


_VLLM_UNQUANT_PARAM_TYPES = frozenset(
    {
        "BasevLLMParameter",
        "ModelWeightParameter",
        "RowvLLMParameter",
        "_ColumnvLLMParameter",
    }
)


def _is_plain_float_tensor(t: object) -> bool:
    if not isinstance(t, torch.Tensor):
        return False
    if t.device.type == "meta":
        return False
    if t.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    # Exact type match ONLY (no MRO walk so quantized subclasses like PackedColumnParameter(BasevLLMParameter) are rejected!).
    is_known_type = (
        type(t) in (torch.Tensor, torch.nn.Parameter)
        or type(t).__name__ in _VLLM_UNQUANT_PARAM_TYPES
    )
    if not is_known_type:
        return False
    # Strictly reject TorchAO / quantized tensor subclasses (`__torch_dispatch__`, `__tensor_flatten__`)
    # and bitsandbytes Params4bit/Int8Params (`quant_state`, `CB`, `SCB`, `has_fp16_weights`).
    if type(t).__torch_dispatch__ is not torch.Tensor.__torch_dispatch__:
        return False
    if hasattr(t, "__tensor_flatten__"):
        return False
    raw_data = t.data
    if type(raw_data) is not torch.Tensor or hasattr(raw_data, "__tensor_flatten__"):
        return False
    for bnb_attr in ("quant_state", "CB", "SCB", "has_fp16_weights", "bnb_quantized"):
        if getattr(t, bnb_attr, None) is not None:
            return False
    return True


def _is_unquantized_float_linear(proj: object | None) -> bool:
    """Strictly verify `proj` is an unquantized dense BF16/FP16/FP32 linear layer.

    Allows vLLM's `ModelWeightParameter`/`BasevLLMParameter` while strictly rejecting
    FP8, INT8, AWQ, GPTQ, Marlin, compressed-tensors, bitsandbytes, TorchAO tensor
    subclasses (`__torch_dispatch__`), CPU-offloaded shadow linears (`cpu_linear`),
    meta tensors, LoRA wrappers, and non-`UnquantizedLinearMethod`.
    """
    if proj is None:
        return False
    if getattr(proj, "cpu_linear", None) is not None:
        return False
    w = getattr(proj, "weight", None)
    if not _is_plain_float_tensor(w) or w.ndim != 2:  # type: ignore[union-attr]
        return False
    qmethod = getattr(proj, "quant_method", None)
    if qmethod is not None and type(qmethod).__name__ != "UnquantizedLinearMethod":
        return False
    if getattr(proj, "quant_config", None) is not None:
        return False
    for attr in _QUANTIZED_LINEAR_ATTRS:
        if getattr(proj, attr, None) is not None:
            return False
    if isinstance(proj, torch.nn.Module):
        for pname, pval in proj.named_parameters(recurse=False):
            if pval is not None and (
                pname in _QUANTIZED_LINEAR_ATTRS or "scale" in pname or "qweight" in pname
            ):
                return False
        for bname, bval in proj.named_buffers(recurse=False):
            if bval is not None and (
                bname in _QUANTIZED_LINEAR_ATTRS or "scale" in bname or "qweight" in bname
            ):
                return False
    bias = getattr(proj, "bias", None)
    if bias is not None and (not _is_plain_float_tensor(bias) or bias.ndim != 1):  # type: ignore[union-attr]
        return False
    return True


def _has_weighted_v_norm(mod: object) -> bool:
    """True if `mod` applies a Value norm (weighted/biased RMSNorm or LayerNorm)
    that does not commute with general orthogonal `R_v`."""
    for attr in ("v_norm", "value_norm", "v_layernorm", "value_layernorm"):
        vn = getattr(mod, attr, None)
        if vn is None:
            continue
        if getattr(vn, "weight", None) is not None or getattr(vn, "bias", None) is not None:
            return True
        # Weightless LayerNorm subtracts coordinate mean along D, which does NOT commute
        # with orthogonal R_v; only weightless unbiased RMSNorm (pure L2 scaling) commutes.
        cls_name = type(vn).__name__.lower()
        if "rms" not in cls_name:
            return True
    return False


def _resolve_qkv_v_slice(
    qkv_proj: object,
    attn: object | None,
    mod: object,
    cfg: object | None,
    Hq_local: int,
    D: int,
) -> tuple[int, int] | None:
    """Resolve `(v_start, v_sz)` on a local TP-sharded `qkv_proj.weight` fail-safely.

    Prefers `qkv_proj.output_partition_sizes` (local shard sizes on vLLM `QKVParallelLinear`
    for all TP sizes, including `TP > H_kv` with `num_kv_head_replicas > 1`), falling back
    to `output_sizes` (local or `/ tp_size`) and then strict `attn.num_kv_heads` validation.
    Rejects non-QKV shard orders (`shard_ids`), padded QKV projections (`padding_size > 0`),
    and fused gate+QKV (`len != 3`).
    """
    wqkv = getattr(qkv_proj, "weight", None)
    if not isinstance(wqkv, torch.Tensor) or wqkv.ndim != 2:
        return None
    if int(getattr(qkv_proj, "padding_size", 0) or 0) > 0:
        return None
    shard_ids = getattr(qkv_proj, "shard_ids", None)
    if shard_ids is not None and tuple(shard_ids) != ("q", "k", "v"):
        return None
    total_rows = int(wqkv.shape[0])
    attn_hk = getattr(attn, "num_kv_heads", None)
    if not isinstance(attn_hk, int) or attn_hk <= 0:
        attn_hk = None

    def _validate_triple(q_sz: int, k_sz: int, v_sz: int) -> tuple[int, int] | None:
        if (
            q_sz == Hq_local * D
            and k_sz == v_sz
            and v_sz > 0
            and v_sz % D == 0
            and q_sz + k_sz + v_sz == total_rows
        ):
            hk_out = v_sz // D
            if attn_hk is not None and hk_out != attn_hk:
                return None
            if Hq_local % hk_out != 0:
                return None
            return (q_sz + k_sz, v_sz)
        return None

    part_sizes = getattr(qkv_proj, "output_partition_sizes", None)
    if part_sizes is not None:
        if len(part_sizes) != 3:
            return None
        return _validate_triple(int(part_sizes[0]), int(part_sizes[1]), int(part_sizes[2]))

    out_sizes = getattr(qkv_proj, "output_sizes", None)
    if out_sizes is not None:
        if len(out_sizes) != 3:
            return None
        q_sz, k_sz, v_sz = int(out_sizes[0]), int(out_sizes[1]), int(out_sizes[2])
        res = _validate_triple(q_sz, k_sz, v_sz)
        if res is not None:
            return res
        tp_sz = int(getattr(qkv_proj, "tp_size", 0) or 0)
        if tp_sz <= 1 and (q_sz + k_sz + v_sz) > total_rows and total_rows > 0:
            if (q_sz + k_sz + v_sz) % total_rows == 0:
                tp_sz = (q_sz + k_sz + v_sz) // total_rows
        if (
            tp_sz > 1
            and (q_sz + k_sz + v_sz) == total_rows * tp_sz
            and q_sz % tp_sz == 0
            and k_sz % tp_sz == 0
            and v_sz % tp_sz == 0
        ):
            res = _validate_triple(q_sz // tp_sz, k_sz // tp_sz, v_sz // tp_sz)
            if res is not None:
                return res
        return None

    # No output_sizes: infer local Hk from local attn/qkv_proj shard metadata ONLY,
    # strictly cross-checked against `total_rows == (Hq_local + 2 * Hk_local) * D`.
    rem = total_rows - Hq_local * D
    if rem <= 0 or rem % (2 * D) != 0:
        return None
    hk_inferred = rem // (2 * D)
    if hk_inferred <= 0 or Hq_local % hk_inferred != 0:
        return None

    local_hk: int | None = attn_hk
    if local_hk is None:
        cand = getattr(qkv_proj, "num_kv_heads", None)
        if isinstance(cand, int) and cand > 0:
            local_hk = cand
    if local_hk is None:
        for attr in ("num_kv_heads", "num_key_value_heads"):
            cand = getattr(mod, attr, None)
            if isinstance(cand, int) and cand > 0:
                local_hk = cand
                break
    if local_hk is None and cfg is not None:
        cfg_hq = getattr(cfg, "num_attention_heads", None)
        cfg_hk = getattr(cfg, "num_key_value_heads", None)
        if (
            isinstance(cfg_hq, int)
            and isinstance(cfg_hk, int)
            and cfg_hq > 0
            and cfg_hk > 0
            and cfg_hq % Hq_local == 0
        ):
            tp_size = cfg_hq // Hq_local
            if cfg_hk % tp_size == 0:
                local_hk = cfg_hk // tp_size
            elif tp_size > cfg_hk and tp_size % cfg_hk == 0:
                local_hk = 1

    if local_hk is None or local_hk != hk_inferred:
        return None

    v_sz = local_hk * D
    v_start = total_rows - v_sz
    if v_start != Hq_local * D + v_sz:
        return None
    return (v_start, v_sz)


def _has_non_commuting_output_gate(
    mod: object,
    attn: object | None,
    *,
    hq_local: int = 0,
    head_dim: int = 0,
) -> bool:
    """True if `mod` applies a per-channel (non-scalar) gate/norm/scale between attention
    output and `o_proj` that does NOT commute with orthogonal `R_v`."""
    if (
        getattr(mod, "attn_output_gate", False)
        or getattr(mod, "gated", False)
        or getattr(mod, "use_gated_attention", False)
        or getattr(mod, "use_output_gate", False)
        or getattr(mod, "gated_attention_proj_granularity_type", None) is not None
        or getattr(mod, "qkg_proj", None) is not None
        or getattr(mod, "qg_proj", None) is not None
    ):
        return True
    for norm_attr in (
        "o_norm",
        "out_norm",
        "o_layernorm",
        "o_proj_norm",
        "sub_norm",
        "attn_sub_norm",
        "inner_attn_ln",
        "attn_output_norm",
        "head_norm",
    ):
        if getattr(mod, norm_attr, None) is not None:
            return True
    # Non-scalar per-channel v_scale does NOT commute with R_v
    v_sc = getattr(mod, "v_scale", None)
    if isinstance(v_sc, torch.Tensor) and v_sc.numel() > 1:
        return True
    # Prefer LOCAL num_heads (never global total_num_heads on TP >= 2!)
    n_heads = int(
        hq_local
        or getattr(attn, "num_heads", 0)
        or getattr(mod, "num_heads", 0)
        or getattr(mod, "total_num_heads", 0)
        or 0
    )
    # Separate fused Q+gate q_proj (`weight.shape[0] > Hq_local * D`)
    q_proj = getattr(mod, "q_proj", None)
    if q_proj is not None and n_heads > 0 and head_dim > 0:
        qw = getattr(q_proj, "weight", None)
        if isinstance(qw, torch.Tensor) and qw.ndim >= 1 and int(qw.shape[0]) > n_heads * head_dim:
            return True
    gate_attrs: list[object] = []
    for gate_attr in (
        "output_gate_proj",
        "g_proj",
        "o_gate",
        "output_gate",
        "attn_gate",
        "gate_proj",
    ):
        gp = getattr(mod, gate_attr, None)
        if gp is not None:
            gate_attrs.append(gp)
    if isinstance(mod, torch.nn.Module):
        for cname, cmod in mod.named_children():
            if "gate" in cname.lower() and cmod not in gate_attrs:
                gate_attrs.append(cmod)
    for gate_proj in gate_attrs:
        gw = getattr(gate_proj, "weight", None)
        g_out = int(gw.shape[0]) if isinstance(gw, torch.Tensor) and gw.ndim >= 1 else int(
            getattr(gate_proj, "output_size", 0) or 0
        )
        # Scalar per-head gate (output_size == num_heads, e.g. Lfm3Attention) commutes;
        # per-channel D-dim gate (output_size > num_heads) does NOT.
        if g_out <= 0 or n_heads <= 0 or g_out > n_heads:
            return True
    return False


def _is_dflash_or_dspark_object(obj: object) -> bool:
    """True for DFlash/DSpark/XPress/LiLiCorr/DFly or any speculative draft model
    whose fused context-KV buffers or parallel drafting projections must not have
    `W_V`/`W_O` mutated in-place by `absorb_value_rotation_into_model`."""
    if getattr(obj, "_mkv_is_spec_draft", False):
        return True
    attrs = (
        "precompute_and_store_context_kv",
        "_fused_kv_weight",
        "_fused_k_weight",
        "_context_kv_proj",
        "projects_context_kv",
        "parallel_drafting",
    )
    if any(getattr(obj, a, None) for a in attrs):
        return True
    cfg_o = getattr(obj, "config", None)
    if cfg_o is not None and (
        getattr(cfg_o, "projects_context_kv", False)
        or getattr(cfg_o, "parallel_drafting", False)
        or getattr(cfg_o, "is_causal", True) is False
    ):
        return True
    cls_low = type(obj).__name__.lower()
    if any(tok in cls_low for tok in ("dflash", "dspark", "dspine", "xpress", "lilicorr", "dfly")):
        return True
    if isinstance(obj, torch.nn.Module):
        for sub in obj.modules():
            if sub is obj:
                continue
            if getattr(sub, "_mkv_is_spec_draft", False) or any(getattr(sub, a, None) for a in attrs):
                return True
            sub_low = type(sub).__name__.lower()
            if any(tok in sub_low for tok in ("dflash", "dspark", "dspine", "xpress", "lilicorr", "dfly")):
                return True
    return False


_MM_ENCODER_SUBPATH_RE = re.compile(
    r"(?:^|\.)(?:vision_tower|vision_model|vision_encoder|vision|visual|vpm|audio_tower|audio_model|audio_encoder|multi_modal_projector|mm_projector)(?:\.|$)",
    re.IGNORECASE,
)


def _is_mm_encoder_subpath(mod_name: str) -> bool:
    return bool(mod_name and _MM_ENCODER_SUBPATH_RE.search(mod_name))


def _model_has_attn_impl(model: torch.nn.Module) -> bool:
    for mod_name, mod in model.named_modules():
        if _is_mm_encoder_subpath(mod_name):
            continue
        for a in _iter_child_attns(mod):
            if getattr(a, "impl", None) is not None:
                return True
        if getattr(mod, "impl", None) is not None and (
            hasattr(mod, "head_size")
            or hasattr(mod, "kv_cache_dtype")
            or hasattr(mod, "attn_type")
            or "attention" in type(mod).__name__.lower()
        ):
            return True
    return False


def _is_non_manifold_attn(attn: object | None, *, require_manifold_attn: bool = False) -> bool:
    if attn is None:
        return bool(require_manifold_attn)
    if isinstance(attn, (torch.nn.ModuleList, list, tuple)):
        return True
    cls_up = type(attn).__name__.upper()
    for bad_tag in (
        "ENCODER",
        "CROSS",
        "PREFIXLM",
        "CHUNKEDLOCAL",
        "RSWA",
        "LINEAR",
        "MAMBA",
        "MLA",
        "SDSA",
    ):
        if bad_tag in cls_up:
            return True
    attn_type = getattr(attn, "attn_type", None)
    if attn_type is not None:
        at_str = str(attn_type).upper()
        if "DECODER" not in at_str or "ENCODER" in at_str or "CROSS" in at_str:
            return True
    kv_dt = getattr(attn, "kv_cache_dtype", None)
    if isinstance(kv_dt, str) and kv_dt:
        if not kv_dt.lower().startswith(("giga_", "manifold_")):
            return True
    impl = getattr(attn, "impl", None)
    if impl is not None:
        impl_cls = type(impl).__name__
        if require_manifold_attn and "Manifold" not in impl_cls:
            return True
        impl_dt = getattr(impl, "kv_cache_dtype", None)
        if isinstance(impl_dt, str) and impl_dt:
            if not impl_dt.lower().startswith(("giga_", "manifold_")):
                return True
    elif require_manifold_attn:
        if not (isinstance(kv_dt, str) and kv_dt.lower().startswith(("giga_", "manifold_"))):
            return True
    return False


# Weakref-backed storage tracking prevents ABA pointer-reuse bugs when an old model
# is garbage-collected and a new model allocates weights at the same CUDA/CPU address.
_ABSORBED_STORAGE_REFS: dict[
    tuple[int, int, int, int],
    tuple[weakref.ReferenceType[torch.Tensor], int, bool, int, tuple[object, ...] | None],
] = {}


def _tensor_storage_key(t: torch.Tensor) -> tuple[int, int, int, int]:
    st = t.untyped_storage()
    return (int(st.data_ptr()), int(t.storage_offset()), int(t.numel()), int(t.element_size()))


def _weight_fingerprint(t: torch.Tensor) -> tuple[int, tuple[int, ...], bytes, float, bool]:
    """Lightweight content fingerprint for detecting in-place weight reloads
    (`param.copy_()`, `param.data.copy_()`, or NCCL direct-buffer transfer)."""
    u = t.detach()
    if u.numel() == 0 or u.device.type == "meta":
        return (0, tuple(u.shape), b"", 0.0, False)
    flat = u.reshape(-1)
    n = int(flat.numel())
    step = max(1, n // 4096)
    samp = flat[::step].detach().to(device="cpu", copy=True).contiguous()
    digest = hashlib.blake2b(
        samp.view(torch.uint8).numpy().tobytes(), digest_size=16
    ).digest()
    sum_dt = torch.float64 if _device_supports_fp64(u.device) else torch.float32
    total = float(u.sum(dtype=sum_dt).item())
    is_nan = math.isnan(total)
    return (n, tuple(u.shape), digest, 0.0 if is_nan else total, is_nan)


def _storage_is_absorbed_live(
    skey: tuple[int, int, int, int],
    seed: int,
    rht2_flag: bool,
    custom_r_id: int = 0,
    cur_fp: tuple[object, ...] | None = None,
) -> bool:
    entry = _ABSORBED_STORAGE_REFS.get(skey)
    if entry is None:
        return False
    ref, saved_seed, saved_rht2, saved_rid, saved_fp = entry
    alive = ref()
    if alive is None:
        _ABSORBED_STORAGE_REFS.pop(skey, None)
        return False
    try:
        a_st = alive.untyped_storage()
        a_ptr = int(a_st.data_ptr())
        a_off = int(alive.storage_offset())
        a_numel = int(alive.numel())
        a_esize = int(alive.element_size())
        if (
            a_ptr == 0
            or a_ptr != skey[0]
            or a_esize != skey[3]
            or skey[1] < a_off
            or (skey[1] + skey[2]) > (a_off + a_numel)
            or (skey[1] + skey[2]) * a_esize > int(a_st.nbytes())
        ):
            _ABSORBED_STORAGE_REFS.pop(skey, None)
            return False
    except Exception:
        _ABSORBED_STORAGE_REFS.pop(skey, None)
        return False
    if (saved_seed != seed) or (saved_rht2 != rht2_flag) or (saved_rid != custom_r_id):
        return False
    if cur_fp is not None and saved_fp is not None and saved_fp != cur_fp:
        return False
    return True


def _mark_storage_absorbed(
    t: torch.Tensor,
    skey: tuple[int, int, int, int],
    seed: int,
    rht2_flag: bool,
    custom_r_id: int = 0,
    fp: tuple[object, ...] | None = None,
) -> None:
    try:
        def _cleanup_abs(_r: object, _k: tuple[int, int, int, int] = skey) -> None:
            cur = _ABSORBED_STORAGE_REFS.get(_k)
            if cur is not None and cur[0] is _r:
                _ABSORBED_STORAGE_REFS.pop(_k, None)

        ref = weakref.ref(t, _cleanup_abs)
        _ABSORBED_STORAGE_REFS[skey] = (ref, int(seed), bool(rht2_flag), int(custom_r_id), fp)
    except TypeError:
        pass


def absorb_value_rotation_into_model(
    model: torch.nn.Module,
    *,
    head_dim: int | None = None,
    rotation_matrix: torch.Tensor | None = None,
    seed: int = 1337,
    use_rht2: bool | None = None,
    force_reabsorb: bool = False,
    require_manifold_attn: bool = False,
) -> int:
    """Absorb RoPE-free orthogonal `R_v` / `R_v^T` directly into unquantized BF16/FP16
    `W_V` (`v_proj` or `qkv_proj` V-slice) and `W_O` (`o_proj`) so `ManifoldAttentionImpl`
    skips BOTH online V/O rotation GEMMs automatically.

    Exact identity per head (under GQA and TP sharding):
      `W_{V,h}' = R_v^T @ W_{V,h}`, `b_{V,h}' = b_{V,h} @ R_v`  =>  `v' = v @ R_v`
      `W_{O,h}' = W_{O,h} @ R_v`                               =>  `o_rot @ (W_O')^T = (o_rot @ R_v^T) @ W_O^T`

    Safety guarantees:
      - Strictly guards on unquantized BF16/FP16/FP32 linear layers (`UnquantizedLinearMethod`,
        no `weight_scale`/`qweight`/quant params/LoRA/TorchAO subclasses). Quantized layers are
        never mutated and are explicitly marked `_mkv_absorbed_rv = False`.
      - Never mutates DFlash/DSpark models, KV-sharing consumer layers, per-channel output-gated
        attention, non-commuting `v_norm`, weight-tied/shared storages (`k_eq_v`, IPC shared
        storages), or non-GigaKV/encoder layers.
      - Resolves local TP-sharded `Hk` from `output_partition_sizes` / `output_sizes` /
        `attn.num_kv_heads` and uses `_resolve_text_config(model)` for multimodal VLMs.
      - Handles mixed-device `--cpu-offload-gb` (`v_proj.bias` on different device than `weight`)
        and chunks `W_O @ R_v` to avoid peak VRAM spikes.
      - Idempotent: skips layers already tagged `_mkv_absorbed_rv = True` or already-absorbed
        underlying storage pointers.
    """
    if _is_dflash_or_dspark_object(model):
        model.absorbed_manifold_rv = False  # type: ignore[attr-defined]
        return 0
    rht2_flag = is_rht2_enabled() if use_rht2 is None else bool(use_rht2)
    is_custom_r = (
        rotation_matrix is not None
        or int(seed) != 1337
        or (use_rht2 is not None and bool(use_rht2) != is_rht2_enabled())
    )
    cfg = _resolve_text_config(model)
    absorbed = 0
    already_absorbed = 0
    total_candidates = 0
    r_cache: dict[tuple[int, str], torch.Tensor] = {}

    # Pre-scan all module parameters across the model to detect weight-tying / shared
    # storage aliasing (e.g. k_eq_v `v_proj is k_proj`, MobileLLM/Zamba tied layers).
    storage_ref_counts: dict[int, int] = {}
    for m_scan in model.modules():
        for _, p_scan in m_scan.named_parameters(recurse=False):
            if isinstance(p_scan, torch.Tensor) and p_scan.numel() > 0:
                try:
                    ptr = int(p_scan.untyped_storage().data_ptr())
                except Exception:
                    continue
                if ptr != 0:
                    storage_ref_counts[ptr] = storage_ref_counts.get(ptr, 0) + 1

    def _is_shared_storage(t: torch.Tensor | None) -> bool:
        if t is None or t.numel() == 0:
            return False
        try:
            ptr = int(t.untyped_storage().data_ptr())
        except Exception:
            return False
        return ptr != 0 and storage_ref_counts.get(ptr, 0) > 1

    def _get_R(D: int, dev: torch.device) -> torch.Tensor:
        cdev = _canon_device(dev)
        if rotation_matrix is not None:
            mat = rotation_matrix.to(device=cdev, dtype=torch.float32)
            return mat.clone() if mat.is_inference() else mat
        key = (D, str(cdev))
        mat = r_cache.get(key)
        if mat is None:
            # Build on CPU first so we never cache a GPU tensor allocated inside
            # vLLM's CuMemAllocator("weights") pool into global _RHT_MATRIX_CACHE
            # (which would be zeroed across sleep(level=2) -> wake_up()).
            cpu_mat = (
                build_rht2_matrix(D, "cpu", seed=seed)
                if rht2_flag
                else build_rht_matrix(D, "cpu", seed=seed)
            )
            mat = cpu_mat.to(device=cdev, dtype=torch.float32)
            r_cache[key] = mat
        return mat

    def _mark_skipped(m: object, attns_list: list[object]) -> None:
        m._mkv_absorbed_rv = False  # type: ignore[attr-defined]
        for a in attns_list:
            a._mkv_absorbed_rv = False  # type: ignore[attr-defined]

    custom_r_id = id(rotation_matrix) if rotation_matrix is not None else 0

    with torch.inference_mode(False), torch.no_grad():
        for mod_name, mod in model.named_modules():
            if _is_mm_encoder_subpath(mod_name):
                continue
            prev_abs_state = getattr(mod, "_mkv_rv_abs_state", None)
            if (
                (not force_reabsorb)
                and getattr(mod, "_mkv_absorbed_rv", None) is True
                and prev_abs_state is None
            ):
                continue
            o_proj = (
                getattr(mod, "o_proj", None)
                or getattr(mod, "out_proj", None)
                or getattr(mod, "dense", None)
            )
            v_proj = getattr(mod, "v_proj", None)
            qkv_proj = getattr(mod, "qkv_proj", None) or getattr(mod, "query_key_value", None)
            child_attns = _iter_child_attns(mod)
            attn = child_attns[0] if child_attns else None
            if child_attns:
                # For looped transformers (`self.attn = nn.ModuleList([...])`), absorb ONLY if
                # EVERY child Attention sharing `qkv_proj`/`o_proj` is a GigaKV layer!
                if any(
                    _is_non_manifold_attn(a, require_manifold_attn=require_manifold_attn)
                    for a in child_attns
                ):
                    if any(
                        not _is_non_manifold_attn(a, require_manifold_attn=False)
                        for a in child_attns
                    ):
                        total_candidates += 1
                        _mark_skipped(mod, child_attns)
                    continue
            elif require_manifold_attn:
                continue
            kv_sharing_target = next(
                (
                    getattr(a, "kv_sharing_target_layer_name", None)
                    or getattr(getattr(a, "impl", None), "kv_sharing_target_layer_name", None)
                    for a in child_attns
                    if getattr(a, "kv_sharing_target_layer_name", None) is not None
                    or getattr(getattr(a, "impl", None), "kv_sharing_target_layer_name", None) is not None
                ),
                None,
            )
            if o_proj is None or (v_proj is None and qkv_proj is None):
                if child_attns or kv_sharing_target is not None:
                    total_candidates += 1
                    _mark_skipped(mod, child_attns)
                continue
            total_candidates += 1

            if (
                kv_sharing_target is not None
                or _is_dflash_or_dspark_object(mod)
                or _has_weighted_v_norm(mod)
                or _has_non_commuting_output_gate(mod, attn)
            ):
                _mark_skipped(mod, child_attns)
                continue
            if not _is_unquantized_float_linear(o_proj):
                _mark_skipped(mod, child_attns)
                continue
            src_proj = v_proj if v_proj is not None else qkv_proj
            if not _is_unquantized_float_linear(src_proj):
                _mark_skipped(mod, child_attns)
                continue

            # Guard against k_eq_v (`v_proj is k_proj`) or weight-tied shared storages.
            wo = o_proj.weight
            ws = src_proj.weight
            bs = getattr(src_proj, "bias", None)
            if (
                (v_proj is not None and v_proj is getattr(mod, "k_proj", None))
                or _is_shared_storage(wo)
                or _is_shared_storage(ws)
                or _is_shared_storage(bs)
            ):
                _mark_skipped(mod, child_attns)
                continue

            D = (
                head_dim
                or getattr(attn, "head_size", None)
                or getattr(mod, "head_dim", None)
                or (getattr(cfg, "head_dim", None) if cfg is not None else None)
            )
            if D is None and cfg is not None:
                hs = getattr(cfg, "hidden_size", None)
                nh = getattr(cfg, "num_attention_heads", None)
                if hs and nh:
                    D = int(hs) // int(nh)
            if not isinstance(D, int) or D <= 0 or (D & (D - 1)) != 0:
                _mark_skipped(mod, child_attns)
                continue
            if rotation_matrix is not None and tuple(rotation_matrix.shape) != (D, D):
                _mark_skipped(mod, child_attns)
                continue
            if wo.shape[1] % D != 0:
                _mark_skipped(mod, child_attns)
                continue
            Hq_local = int(wo.shape[1]) // D
            if Hq_local <= 0:
                _mark_skipped(mod, child_attns)
                continue
            if _has_non_commuting_output_gate(mod, attn, hq_local=Hq_local, head_dim=D):
                _mark_skipped(mod, child_attns)
                continue

            attn_hq = getattr(attn, "num_heads", None)
            if isinstance(attn_hq, int) and attn_hq > 0 and attn_hq != Hq_local:
                _mark_skipped(mod, child_attns)
                continue

            # Validate V-side geometry AND bias shape atomically BEFORE mutating either weight
            if v_proj is not None:
                wv = v_proj.weight
                if wv.shape[0] % D != 0 or wv.shape[0] <= 0:
                    _mark_skipped(mod, child_attns)
                    continue
                Hk = int(wv.shape[0]) // D
                attn_hk = getattr(attn, "num_kv_heads", None)
                if isinstance(attn_hk, int) and attn_hk > 0 and attn_hk != Hk:
                    _mark_skipped(mod, child_attns)
                    continue
                if Hq_local % Hk != 0:
                    _mark_skipped(mod, child_attns)
                    continue
                bv_chk = getattr(v_proj, "bias", None)
                if bv_chk is not None and int(bv_chk.numel()) != Hk * D:
                    _mark_skipped(mod, child_attns)
                    continue
                v_slice: tuple[int, int] | None = None
                ws_view = wv
                bs_view = bv_chk
            else:
                v_slice = _resolve_qkv_v_slice(qkv_proj, attn, mod, cfg, Hq_local, D)
                if v_slice is None:
                    _mark_skipped(mod, child_attns)
                    continue
                bq_chk = getattr(qkv_proj, "bias", None)
                if bq_chk is not None and int(bq_chk.numel()) < v_slice[0] + v_slice[1]:
                    _mark_skipped(mod, child_attns)
                    continue
                ws_view = qkv_proj.weight[v_slice[0] : v_slice[0] + v_slice[1]]
                bs_view = (
                    bq_chk[v_slice[0] : v_slice[0] + v_slice[1]]
                    if bq_chk is not None
                    else None
                )

            wo_skey = _tensor_storage_key(wo)
            ws_skey = _tensor_storage_key(ws_view)
            bs_skey = _tensor_storage_key(bs_view) if bs_view is not None else None
            do_rotate_v = True
            do_rotate_bv = bs_view is not None
            do_rotate_o = True

            # Partial-reload & direct-buffer WeightTransferEngine guard (#400 #2):
            # When this layer was previously absorbed with the same (seed, rht2, custom_r),
            # check per-weight storage key + content fingerprint so untouched matrices are
            # NEVER double-rotated, while direct-buffer in-place reloads (`copy_`/`data.copy_`
            # /NCCL broadcast) or V-only / O-only partial reloads rotate ONLY the mutated
            # matrix(es) and keep V and O consistently paired.
            if (
                (not force_reabsorb)
                and isinstance(prev_abs_state, tuple)
                and len(prev_abs_state) == 9
                and prev_abs_state[6] == int(seed)
                and prev_abs_state[7] == bool(rht2_flag)
                and prev_abs_state[8] == int(custom_r_id)
            ):
                (
                    saved_wo_skey,
                    saved_wo_fp,
                    saved_ws_skey,
                    saved_ws_fp,
                    saved_bs_skey,
                    saved_bs_fp,
                    _,
                    _,
                    _,
                ) = prev_abs_state
                cur_wo_fp = _weight_fingerprint(wo)
                cur_ws_fp = _weight_fingerprint(ws_view)
                cur_bs_fp = _weight_fingerprint(bs_view) if bs_view is not None else None
                wo_changed = (wo_skey != saved_wo_skey) or (cur_wo_fp != saved_wo_fp)
                ws_changed = (ws_skey != saved_ws_skey) or (cur_ws_fp != saved_ws_fp)
                bs_changed = (bs_view is not None) and (
                    (bs_skey != saved_bs_skey) or (cur_bs_fp != saved_bs_fp)
                )
                if (not wo_changed) and (not ws_changed) and (not bs_changed):
                    mod._mkv_absorbed_rv = True
                    R_shared = _get_R(D, wo.device) if is_custom_r else None
                    for a in child_attns:
                        a._mkv_absorbed_rv = True
                        if is_custom_r and R_shared is not None:
                            a._mkv_R_v_override = R_shared.detach().clone()
                    already_absorbed += 1
                    continue
                do_rotate_v = ws_changed
                do_rotate_bv = bs_changed
                do_rotate_o = wo_changed
            elif not force_reabsorb:
                # Weakref-backed IPC shared-storage double-rotation guard (no ABA on freed models;
                # bypassed on explicit `force_reabsorb=True`).
                cur_wo_fp = _weight_fingerprint(wo)
                cur_ws_fp = _weight_fingerprint(ws_view)
                wo_seen = _storage_is_absorbed_live(
                    wo_skey, int(seed), rht2_flag, custom_r_id, cur_wo_fp
                )
                ws_seen = _storage_is_absorbed_live(
                    ws_skey, int(seed), rht2_flag, custom_r_id, cur_ws_fp
                )
                if wo_seen and ws_seen:
                    mod._mkv_absorbed_rv = True
                    R_shared = _get_R(D, wo.device) if is_custom_r else None
                    for a in child_attns:
                        a._mkv_absorbed_rv = True
                        if is_custom_r and R_shared is not None:
                            a._mkv_R_v_override = R_shared.detach().clone()
                    absorbed += 1
                    continue
                if wo_seen or ws_seen:
                    _mark_skipped(mod, child_attns)
                    continue

            R = _get_R(D, wo.device)

            # 1. Absorb R_v^T into W_V (and R_v into b_V, respecting per-tensor devices)
            if v_proj is not None:
                wv = v_proj.weight
                Hk = int(wv.shape[0]) // D
                d_in = int(wv.shape[1])
                if do_rotate_v:
                    R_v_dev = _get_R(D, wv.device)
                    RT_v = R_v_dev.T.contiguous()
                    wv_3d = wv.float().reshape(Hk, D, d_in)
                    wv_new = torch.matmul(RT_v.unsqueeze(0), wv_3d).reshape(Hk * D, d_in)
                    _inplace_copy_weight(wv, wv_new)
                    del wv_3d, wv_new
                if do_rotate_bv and getattr(v_proj, "bias", None) is not None and v_proj.bias is not None:
                    bv = v_proj.bias
                    R_bv = _get_R(D, bv.device)
                    bv_new = torch.matmul(bv.float().reshape(Hk, D), R_bv).reshape(Hk * D)
                    _inplace_copy_weight(bv, bv_new)
            else:
                assert qkv_proj is not None and v_slice is not None
                v_start, v_sz = v_slice
                wqkv = qkv_proj.weight
                Hk = v_sz // D
                d_in = int(wqkv.shape[1])
                if do_rotate_v:
                    R_v_dev = _get_R(D, wqkv.device)
                    RT_v = R_v_dev.T.contiguous()
                    wv_3d = wqkv[v_start : v_start + v_sz].float().reshape(Hk, D, d_in)
                    wv_new = torch.matmul(RT_v.unsqueeze(0), wv_3d).reshape(v_sz, d_in)
                    _inplace_copy_weight(wqkv[v_start : v_start + v_sz], wv_new)
                    del wv_3d, wv_new
                if do_rotate_bv and getattr(qkv_proj, "bias", None) is not None and qkv_proj.bias is not None:
                    bqkv = qkv_proj.bias
                    R_bv = _get_R(D, bqkv.device)
                    bv_new = torch.matmul(
                        bqkv[v_start : v_start + v_sz].float().reshape(Hk, D), R_bv
                    ).reshape(v_sz)
                    _inplace_copy_weight(bqkv[v_start : v_start + v_sz], bv_new)

            # 2. Absorb R_v into W_O in bounded row chunks to avoid 2.5x peak VRAM spike
            if do_rotate_o:
                d_out = int(wo.shape[0])
                row_chunk = 1024
                for r0 in range(0, d_out, row_chunk):
                    r1 = min(r0 + row_chunk, d_out)
                    wo_c = wo[r0:r1].float().reshape(r1 - r0, Hq_local, D)
                    wo_new_c = torch.matmul(wo_c, R).reshape(r1 - r0, Hq_local * D)
                    _inplace_copy_weight(wo[r0:r1], wo_new_c)
                    del wo_c, wo_new_c

            wo_fp_new = _weight_fingerprint(wo)
            ws_fp_new = _weight_fingerprint(ws_view)
            bs_fp_new = _weight_fingerprint(bs_view) if bs_view is not None else None
            _mark_storage_absorbed(wo, wo_skey, int(seed), rht2_flag, custom_r_id, wo_fp_new)
            _mark_storage_absorbed(ws, ws_skey, int(seed), rht2_flag, custom_r_id, ws_fp_new)
            mod._mkv_rv_abs_state = (
                wo_skey,
                wo_fp_new,
                ws_skey,
                ws_fp_new,
                bs_skey,
                bs_fp_new,
                int(seed),
                bool(rht2_flag),
                int(custom_r_id),
            )
            mod._mkv_absorbed_rv = True
            mod._mkv_rv_absorbed_ever = True
            for a in child_attns:
                a._mkv_absorbed_rv = True
                a._mkv_rv_absorbed_ever = True
                if is_custom_r:
                    a._mkv_R_v_override = R.detach().clone()
            absorbed += 1

    # Only set model-level absorbed_manifold_rv if EVERY candidate attention layer was absorbed.
    # On mixed-precision or quantized models, per-layer `_mkv_absorbed_rv` governs dispatch.
    total_absorbed_now = absorbed + already_absorbed
    if total_absorbed_now > 0:
        model._mkv_rv_absorbed_ever = True
        model._mkv_rv_absorb_cfg = (int(seed), bool(rht2_flag))
        if total_absorbed_now == total_candidates:
            model.absorbed_manifold_rv = True
        elif total_candidates > 0:
            model.absorbed_manifold_rv = False
    elif total_candidates > 0:
        model.absorbed_manifold_rv = False
    return absorbed


def _refresh_r_cast_caches_inplace_for_tensor(R_src: torch.Tensor) -> None:
    """In-place update any live `_R_CAST_CACHE` / `_R_T_CAST_CACHE` / `_R_KV_PAIR_CACHE`
    AND weakref-tracked derived GPU buffers backed by `R_src` (without clearing live cache
    entries), so already-captured FULL CUDA graphs holding those buffer pointers stay alive
    and immediately see updated post-RLHF values across arbitrarily many RLHF weight updates."""
    r_ver = _tensor_version(R_src)
    updated_ids: set[tuple[int, str]] = set()
    with _CACHE_LOCK:
        for k, (ref, _ver, cached_out) in list(_R_CAST_CACHE.items()):
            if ref() is R_src:
                try:
                    _inplace_copy_weight(cached_out, R_src)
                    _R_CAST_CACHE[k] = (ref, r_ver, cached_out)
                    updated_ids.add((id(cached_out), "cast"))
                except Exception:
                    pass
        for k, (ref, _ver, cached_out) in list(_R_T_CAST_CACHE.items()):
            if ref() is R_src:
                try:
                    _inplace_copy_weight(cached_out, R_src.detach().T)
                    _R_T_CAST_CACHE[k] = (ref, r_ver, cached_out)
                    updated_ids.add((id(cached_out), "cast_t"))
                except Exception:
                    pass
        for k, (r1, r2, sv1, sv2, cached_out) in list(_R_KV_PAIR_CACHE.items()):
            m1 = r1() is R_src
            m2 = r2() is R_src
            if m1 or m2:
                try:
                    if m1:
                        _inplace_copy_weight(cached_out[0], R_src)
                        sv1 = r_ver
                        updated_ids.add((id(cached_out), "pair0"))
                    if m2:
                        _inplace_copy_weight(cached_out[1], R_src)
                        sv2 = r_ver
                        updated_ids.add((id(cached_out), "pair1"))
                    _R_KV_PAIR_CACHE[k] = (r1, r2, sv1, sv2, cached_out)
                except Exception:
                    pass
        rd_entry = _R_DERIVED_BUFS.get(id(R_src))
        if rd_entry is not None and rd_entry[0]() is R_src:
            ref_r, bufs = rd_entry
            alive: list[tuple[weakref.ReferenceType[torch.Tensor], str]] = []
            for br, bk in bufs:
                b = br()
                if b is None:
                    continue
                alive.append((br, bk))
                if (id(b), bk) in updated_ids:
                    continue
                try:
                    if bk == "cast":
                        _inplace_copy_weight(b, R_src)
                    elif bk == "cast_t":
                        _inplace_copy_weight(b, R_src.detach().T)
                    elif bk == "pair0":
                        _inplace_copy_weight(b[0], R_src)
                    elif bk == "pair1":
                        _inplace_copy_weight(b[1], R_src)
                except Exception:
                    pass
            _R_DERIVED_BUFS[id(R_src)] = (ref_r, alive)


def refresh_weight_derived_state(
    model: torch.nn.Module,
    *,
    seed: int | None = None,
    use_rht2: bool | None = None,
) -> dict[str, int]:
    """Refresh all weight-derived GigaKV state after in-place weight reload (RLHF / sleep-wake).

    Handles both 100%-absorbed and partially-absorbed models (e.g. Gemma-4 KV-sharing,
    hybrid GDN/Mamba, mixed-quant), scopes VLMs via `get_language_model()`, never
    double-rotates untouched layers on partial `load_weights`, and immediately refreshes
    GPU `_mkv_R_k`/`_mkv_R_q`/`_mkv_R_k_bf16`/`_mkv_R_q_bf16` and `_mkv_sinks_f32`
    in-place so live FULL CUDA graphs stay pointer-valid and reflect reloaded weights.
    """
    target_model = model
    get_lm = getattr(model, "get_language_model", None)
    if callable(get_lm):
        try:
            lm = get_lm()
            if isinstance(lm, torch.nn.Module):
                target_model = lm
        except Exception:
            pass

    want_rv = bool(
        getattr(model, "absorbed_manifold_rv", False)
        or getattr(model, "_mkv_rv_absorbed_ever", False)
        or getattr(target_model, "absorbed_manifold_rv", False)
        or getattr(target_model, "_mkv_rv_absorbed_ever", False)
    )
    saved_cfg = getattr(target_model, "_mkv_rv_absorb_cfg", None) or getattr(
        model, "_mkv_rv_absorb_cfg", None
    )
    saved_db_bs = getattr(target_model, "_mkv_dual_band_block_size", None)
    if saved_db_bs is None:
        saved_db_bs = getattr(model, "_mkv_dual_band_block_size", None)
    saved_db_max_fp = getattr(target_model, "_mkv_dual_band_max_fast_pairs", None)
    if saved_db_max_fp is None:
        saved_db_max_fp = getattr(model, "_mkv_dual_band_max_fast_pairs", None)
    want_qk = False
    want_db = False
    layers_invalidated = 0
    for mod_name, mod in target_model.named_modules():
        if _is_mm_encoder_subpath(mod_name):
            continue
        if (
            getattr(mod, "_mkv_absorbed_rv", False)
            or getattr(mod, "_mkv_rv_absorbed_ever", False)
        ):
            want_rv = True
        if saved_cfg is None:
            saved_cfg = getattr(mod, "_mkv_rv_absorb_cfg", None)
        if saved_db_bs is None:
            saved_db_bs = getattr(mod, "_mkv_dual_band_block_size", None)
        if saved_db_max_fp is None:
            saved_db_max_fp = getattr(mod, "_mkv_dual_band_max_fast_pairs", None)
        if getattr(mod, "_mkv_qk_norm", None) is not None or getattr(
            mod, "_mkv_qk_norm_ever", False
        ):
            want_qk = True
            mod._mkv_qk_norm_ever = True
        db_src = getattr(mod, "_mkv_dual_band_source", None)
        if db_src in ("block0", "case_b"):
            mod._mkv_dual_band_carrier = None
            mod._mkv_dual_band_source = None
        elif (
            getattr(mod, "_mkv_dual_band_carrier", None) is not None
            or getattr(mod, "_mkv_dual_band_k_bias_ever", False)
            or getattr(mod, "_mkv_dual_band_carrier_ever", False)
        ):
            want_db = True
            mod._mkv_dual_band_carrier_ever = True
        if hasattr(mod, "_mkv_ready_sig") or hasattr(mod, "_tq_cached"):
            mod._mkv_ready_sig = None
            if hasattr(mod, "_tq_cached") and not bool(
                getattr(mod, "_mkv_cg_locked", False)
            ):
                try:
                    delattr(mod, "_tq_cached")
                except Exception:
                    mod._tq_cached = False
            layers_invalidated += 1

    eff_seed = int(seed) if seed is not None else (int(saved_cfg[0]) if saved_cfg is not None else 1337)
    eff_rht2 = use_rht2 if use_rht2 is not None else (bool(saved_cfg[1]) if saved_cfg is not None else None)
    eff_db_bs = int(saved_db_bs) if saved_db_bs is not None else 64
    eff_db_max_fp = int(saved_db_max_fp) if saved_db_max_fp is not None else 16
    has_attn_impl = _model_has_attn_impl(target_model)

    rv_reabsorbed = 0
    if want_rv:
        rv_reabsorbed = absorb_value_rotation_into_model(
            target_model,
            seed=eff_seed,
            use_rht2=eff_rht2,
            force_reabsorb=False,
            require_manifold_attn=has_attn_impl,
        )
        if target_model is not model and hasattr(target_model, "absorbed_manifold_rv"):
            try:
                model.absorbed_manifold_rv = target_model.absorbed_manifold_rv  # type: ignore[attr-defined]
            except Exception:
                pass
    qk_refreshed = 0
    if want_qk:
        qk_refreshed = attach_manifold_qk_norm_weights(
            target_model, require_manifold_attn=has_attn_impl
        )
    db_refreshed = 0
    if want_db:
        db_refreshed = attach_manifold_dual_band_carriers(
            target_model,
            block_size=eff_db_bs,
            max_fast_pairs=eff_db_max_fp,
            attach_carrier=True,
        )

    # Immediately refresh existing GPU QK-norm rotations (`_mkv_R_k`, `_mkv_R_q`,
    # `_mkv_R_k_bf16`, `_mkv_R_q_bf16`) and learned sinks (`_mkv_sinks_f32`) in-place
    # so live FULL CUDA graphs see reloaded weights on the very next replay (#398 #2).
    qk_rot_gpu_refreshed = 0
    sinks_refreshed = 0
    rht2_eff_flag = is_rht2_enabled() if eff_rht2 is None else bool(eff_rht2)
    seen_gpu_refresh_ids: set[int] = set()

    def _refresh_layer_gpu_inplace(obj: object, parent_mod: object | None = None) -> None:
        nonlocal qk_rot_gpu_refreshed, sinks_refreshed
        oid = id(obj)
        if oid in seen_gpu_refresh_ids:
            return
        seen_gpu_refresh_ids.add(oid)
        rk_cur = getattr(obj, "_mkv_R_k", None)
        rq_cur = getattr(obj, "_mkv_R_q", None)
        qk_norm = getattr(obj, "_mkv_qk_norm", None)
        if (
            qk_norm is not None
            and isinstance(rk_cur, torch.Tensor)
            and isinstance(rq_cur, torch.Tensor)
            and rk_cur.ndim == 2
            and rq_cur.ndim == 2
            and rk_cur.shape == rq_cur.shape
        ):
            dev = rk_cur.device
            D_r = int(rk_cur.shape[0])
            R_base = getattr(obj, "_tq_PiT", None)
            if not isinstance(R_base, torch.Tensor) or tuple(R_base.shape) != (D_r, D_r):
                R_base = getattr(obj, "_tq_Pi", None)
            if not isinstance(R_base, torch.Tensor) or tuple(R_base.shape) != (D_r, D_r):
                cpu_r = (
                    build_rht2_matrix(D_r, "cpu", seed=eff_seed)
                    if rht2_eff_flag
                    else build_rht_matrix(D_r, "cpu", seed=eff_seed)
                )
                R_base = cpu_r.to(device=dev, dtype=torch.float32)
            else:
                R_base = R_base.detach().to(device=dev, dtype=torch.float32)
            is_neox = bool(getattr(obj, "_mkv_qk_norm_neox", True))
            if len(qk_norm) >= 4:
                kw, qw, rotary_dim, is_neox = qk_norm[:4]
            else:
                kw, qw, rotary_dim = qk_norm
            rope_layout = getattr(obj, "_mkv_qk_norm_rope_layout", None)
            act_pairs = (
                rope_layout[0]
                if (isinstance(rope_layout, (tuple, list)) and len(rope_layout) >= 1)
                else None
            )
            rope_off = (
                int(rope_layout[1])
                if (
                    isinstance(rope_layout, (tuple, list))
                    and len(rope_layout) >= 2
                    and rope_layout[1] is not None
                )
                else 0
            )
            d_q, d_k_inv = compute_postrope_cs_precond(
                kw.to(dev),
                qw.to(dev),
                int(rotary_dim),
                is_neox_style=bool(is_neox),
                active_pairs=act_pairs,
                rope_dim_offset=rope_off,
            )
            new_rk = (d_k_inv.unsqueeze(1) * R_base).contiguous()
            new_rq = (d_q.unsqueeze(1) * R_base).contiguous()
            orig_pi = getattr(obj, "_tq_PiT", None)
            if rk_cur is not orig_pi:
                _inplace_copy_weight(rk_cur, new_rk)
            if rq_cur is not orig_pi and rq_cur is not rk_cur:
                _inplace_copy_weight(rq_cur, new_rq)
            rk_bf16 = getattr(obj, "_mkv_R_k_bf16", None)
            rq_bf16 = getattr(obj, "_mkv_R_q_bf16", None)
            rv_bf16 = getattr(obj, "_mkv_R_v_bf16", None)
            if (
                isinstance(rk_bf16, torch.Tensor)
                and rk_bf16.shape == new_rk.shape
                and rk_bf16 is not rv_bf16
            ):
                _inplace_copy_weight(rk_bf16, new_rk)
            if (
                isinstance(rq_bf16, torch.Tensor)
                and rq_bf16.shape == new_rq.shape
                and rq_bf16 is not rv_bf16
                and rq_bf16 is not rk_bf16
            ):
                _inplace_copy_weight(rq_bf16, new_rq)
            _refresh_r_cast_caches_inplace_for_tensor(rk_cur)
            _refresh_r_cast_caches_inplace_for_tensor(rq_cur)
            qk_rot_gpu_refreshed += 1

        cached_sinks = getattr(obj, "_mkv_sinks_f32", None)
        if isinstance(cached_sinks, torch.Tensor):
            sinks_src = getattr(obj, "sinks", None)
            if not isinstance(sinks_src, torch.Tensor):
                sinks_src = getattr(getattr(obj, "impl", None), "sinks", None)
            if not isinstance(sinks_src, torch.Tensor) and parent_mod is not None:
                sinks_src = getattr(parent_mod, "sinks", None)
            if isinstance(sinks_src, torch.Tensor):
                s_new = (
                    sinks_src.detach()
                    .to(device=cached_sinks.device, dtype=torch.float32)
                    .contiguous()
                )
                if s_new.is_inference():
                    s_new = s_new.clone()
                cur_meta = (
                    int(sinks_src.data_ptr()),
                    _tensor_version(sinks_src),
                    _canon_device(cached_sinks.device),
                )
                if cached_sinks.shape == s_new.shape and cached_sinks.is_contiguous():
                    _inplace_copy_weight(cached_sinks, s_new)
                else:
                    obj._mkv_sinks_f32 = s_new  # type: ignore[attr-defined]
                obj._mkv_sinks_f32_meta = cur_meta  # type: ignore[attr-defined]
                sinks_refreshed += 1

    with torch.inference_mode(False), torch.no_grad():
        for mod_name, mod in target_model.named_modules():
            if _is_mm_encoder_subpath(mod_name):
                continue
            for child_a in _iter_child_attns(mod):
                _refresh_layer_gpu_inplace(child_a, parent_mod=mod)
            _refresh_layer_gpu_inplace(mod, parent_mod=None)

    # Prune only dead weakrefs; NEVER clear live cache entries whose GPU buffers
    # may still be pinned by live FULL CUDA Graphs (already updated in-place above).
    if want_qk or qk_rot_gpu_refreshed > 0:
        with _CACHE_LOCK:
            for k in [k for k, (ref, _, _) in _R_CAST_CACHE.items() if ref() is None]:
                _R_CAST_CACHE.pop(k, None)
            for k in [k for k, (ref, _, _) in _R_T_CAST_CACHE.items() if ref() is None]:
                _R_T_CAST_CACHE.pop(k, None)
            for k in [
                k
                for k, (r1, r2, _, _, _) in _R_KV_PAIR_CACHE.items()
                if r1() is None or r2() is None
            ]:
                _R_KV_PAIR_CACHE.pop(k, None)

    return {
        "rv_reabsorbed": int(rv_reabsorbed),
        "qk_norm_refreshed": int(qk_refreshed),
        "dual_band_refreshed": int(db_refreshed),
        "layers_invalidated": int(layers_invalidated),
        "qk_rot_gpu_refreshed": int(qk_rot_gpu_refreshed),
        "sinks_refreshed": int(sinks_refreshed),
    }


def pack_bits(codes: torch.Tensor, bits: int) -> torch.Tensor:
    c = codes.to(torch.uint8)
    *lead, D = c.shape
    if bits == 2:
        g = c.reshape(*lead, D // 4, 4)
        return (
            g[..., 0] | (g[..., 1] << 2) | (g[..., 2] << 4) | (g[..., 3] << 6)
        ).contiguous()
    if bits == 3:
        g = (c & 7).reshape(*lead, D // 8, 8)
        b0 = g[..., 0] | (g[..., 1] << 3) | ((g[..., 2] & 3) << 6)
        b1 = (g[..., 2] >> 2) | (g[..., 3] << 1) | (g[..., 4] << 4) | ((g[..., 5] & 1) << 7)
        b2 = (g[..., 5] >> 1) | (g[..., 6] << 2) | (g[..., 7] << 5)
        return torch.stack([b0, b1, b2], dim=-1).reshape(*lead, (D * 3) // 8).contiguous()
    if bits == 4:
        g = c.reshape(*lead, D // 2, 2)
        return (g[..., 0] | (g[..., 1] << 4)).contiguous()
    if bits == 5:
        is_neg = c < 16
        mag = torch.where(is_neg, 15 - c, c - 16).to(torch.uint8)
        mg = mag.reshape(*lead, D // 2, 2)
        mag4 = (mg[..., 0] | (mg[..., 1] << 4)).contiguous()
        sg = is_neg.to(torch.uint8).reshape(*lead, D // 8, 8)
        sgn1 = torch.zeros_like(sg[..., 0])
        for i in range(8):
            sgn1 |= sg[..., i] << i
        return torch.cat([mag4, sgn1], dim=-1).contiguous()
    raise ValueError(f"Unsupported bit-width {bits}; expected 2, 3, 4, or 5")


def unpack_bits(packed: torch.Tensor, bits: int, D: int) -> torch.Tensor:
    p = packed.to(torch.uint8)
    *lead, _ = p.shape
    if bits == 2:
        return (
            torch.stack([(p >> (2 * i)) & 3 for i in range(4)], dim=-1)
            .reshape(*lead, D)
            .to(torch.long)
        )
    if bits == 3:
        g = p.reshape(*lead, D // 8, 3)
        b0, b1, b2 = g[..., 0], g[..., 1], g[..., 2]
        c0 = b0 & 7
        c1 = (b0 >> 3) & 7
        c2 = ((b0 >> 6) & 3) | ((b1 & 1) << 2)
        c3 = (b1 >> 1) & 7
        c4 = (b1 >> 4) & 7
        c5 = ((b1 >> 7) & 1) | ((b2 & 3) << 1)
        c6 = (b2 >> 2) & 7
        c7 = (b2 >> 5) & 7
        return (
            torch.stack([c0, c1, c2, c3, c4, c5, c6, c7], dim=-1)
            .reshape(*lead, D)
            .to(torch.long)
        )
    if bits == 4:
        return (
            torch.stack([p & 0x0F, (p >> 4) & 0x0F], dim=-1)
            .reshape(*lead, D)
            .to(torch.long)
        )
    if bits == 5:
        half_d = D // 2
        mag4, sgn1 = p[..., :half_d], p[..., half_d : half_d + (D // 8)]
        mag = (
            torch.stack([mag4 & 0x0F, (mag4 >> 4) & 0x0F], dim=-1)
            .reshape(*lead, D)
            .to(torch.long)
        )
        is_neg = (
            torch.stack([(sgn1 >> i) & 1 for i in range(8)], dim=-1)
            .reshape(*lead, D)
            .to(torch.bool)
        )
        return torch.where(is_neg, 15 - mag, 16 + mag)
    raise ValueError(f"Unsupported bit-width {bits}; expected 2, 3, 4, or 5")


def compute_bp_tail_layout(
    block_size: int,
    slot_bytes: int,
    head_dim: int,
    tail_sub_blk: int = TAIL_SUB_BLK,
    tail_ring_pages: int = 1,
) -> tuple[int, int]:
    if block_size < tail_sub_blk or slot_bytes <= 0 or head_dim <= 0 or tail_sub_blk <= 0:
        return 0, 0
    toks_per_blk = (int(block_size) * int(slot_bytes)) // (4 * int(head_dim))
    if toks_per_blk <= 0:
        return 0, 0
    total_tail_toks = int(tail_sub_blk) * max(1, int(tail_ring_pages))
    k_tail = (total_tail_toks + toks_per_blk - 1) // toks_per_blk
    max_blks = MAX_BP_SPEC_TAIL_BLOCKS if tail_ring_pages > 1 else MAX_BP_TAIL_BLOCKS
    if k_tail > max_blks:
        return 0, 0
    return k_tail, toks_per_blk


def _kv_as_bf16_blocks(
    kv_cache: torch.Tensor, dtype: torch.dtype | None = None
) -> torch.Tensor:
    """View `(num_blocks, block_size, Hk, ss)` 1-byte uint8/int8 (including padded hybrid
    inter-block `stride(0)`) as 2D `(num_blocks, blk_bytes // 2)` 16-bit floats."""
    if kv_cache.element_size() != 1:
        raise ValueError(
            f"ManifoldKV requires 1-byte uint8/int8 kv_cache, got dtype={kv_cache.dtype}"
        )
    kv_u8 = kv_cache if kv_cache.dtype == torch.uint8 else kv_cache.view(torch.uint8)
    eff_dt = _default_16bit_dtype(kv_u8.device) if dtype is None else dtype
    num_blocks, block_size, Hk, ss = kv_u8.shape
    blk_bytes = block_size * Hk * ss
    if (blk_bytes & 1) != 0 or (kv_u8.storage_offset() & 1) != 0:
        raise ValueError(
            f"ManifoldKV 16-bit tail block view requires 2-byte aligned offset & size, "
            f"got storage_offset={kv_u8.storage_offset()}, blk_bytes={blk_bytes}"
        )
    if num_blocks > 1 and (kv_u8.stride(0) & 1) != 0:
        raise ValueError(
            f"ManifoldKV 16-bit tail block view requires even stride(0), got {kv_u8.stride(0)}"
        )
    return torch.as_strided(
        kv_u8,
        size=(num_blocks, blk_bytes),
        stride=(kv_u8.stride(0) if num_blocks > 1 else blk_bytes, 1),
    ).view(eff_dt)


def _bp_tail_copy(
    kv_cache: torch.Tensor,
    tail_blk_row: torch.Tensor,
    start_t: int,
    n: int,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    toks_per_blk: int,
    write: bool,
    tail_kv_buf: torch.Tensor | None = None,
) -> bool:
    if start_t < 0 or n <= 0 or toks_per_blk <= 0:
        return False
    Hk, D = k_buf.shape[1], k_buf.shape[2]
    if tail_kv_buf is not None:
        kv_flat = (
            tail_kv_buf.reshape(tail_kv_buf.shape[0], -1)
            if tail_kv_buf.ndim > 2
            else tail_kv_buf
        )
        num_blocks = kv_flat.shape[0]
    else:
        num_blocks = kv_cache.shape[0]
        kv_flat = _kv_as_bf16_blocks(kv_cache)
    blks = tail_blk_row.tolist()
    tok_elems = 2 * Hk * D
    row_cap = int(kv_flat.shape[1]) if kv_flat.ndim >= 2 else 0
    # Pre-validate ALL spans BEFORE copying any slice so `False` never partially mutates caller buffers!
    spans: list[tuple[int, int, int, int]] = []
    cur = 0
    while cur < n:
        t = start_t + cur
        bi, off = divmod(t, toks_per_blk)
        if bi < 0 or bi >= len(blks):
            return False
        phys = int(blks[bi])
        if phys <= 0 or phys >= num_blocks:
            return False
        take = min(n - cur, toks_per_blk - off)
        if (off + take) * tok_elems > row_cap:
            return False
        spans.append((cur, take, phys, off))
        cur += take
    for cur_i, take, phys, off in spans:
        view = kv_flat[phys, off * tok_elems : (off + take) * tok_elems].view(
            take, 2, Hk, D
        )
        if write:
            view[:, 0].copy_(k_buf[cur_i : cur_i + take])
            view[:, 1].copy_(v_buf[cur_i : cur_i + take])
        else:
            k_buf[cur_i : cur_i + take].copy_(view[:, 0])
            v_buf[cur_i : cur_i + take].copy_(view[:, 1])
    return True


def bp_tail_write_slice(
    kv_cache: torch.Tensor,
    tail_blk_row: torch.Tensor,
    start_t: int,
    k_slice: torch.Tensor,
    v_slice: torch.Tensor,
    toks_per_blk: int,
    tail_kv_buf: torch.Tensor | None = None,
) -> None:
    _bp_tail_copy(
        kv_cache,
        tail_blk_row,
        start_t,
        k_slice.shape[0],
        k_slice,
        v_slice,
        toks_per_blk,
        True,
        tail_kv_buf=tail_kv_buf,
    )


def bp_tail_read_slice(
    kv_cache: torch.Tensor,
    tail_blk_row: torch.Tensor,
    start_t: int,
    end_t: int,
    k_dst: torch.Tensor,
    v_dst: torch.Tensor,
    toks_per_blk: int,
    tail_kv_buf: torch.Tensor | None = None,
) -> bool:
    return _bp_tail_copy(
        kv_cache,
        tail_blk_row,
        start_t,
        end_t - start_t,
        k_dst,
        v_dst,
        toks_per_blk,
        False,
        tail_kv_buf=tail_kv_buf,
    )


def _validate_gqa(Hq: int, Hk: int) -> int:
    if Hk <= 0 or Hq <= 0 or (Hq % Hk) != 0:
        raise ValueError(
            f"Invalid GQA head configuration: num_q_heads={Hq} must be a positive "
            f"integer multiple of num_kv_heads={Hk}"
        )
    return Hq // Hk


def as_planar_subblocks(kv_cache: torch.Tensor, sub_blk: int) -> torch.Tensor:
    if kv_cache.element_size() != 1:
        raise ValueError(
            f"ManifoldKV requires 1-byte uint8/int8 kv_cache, got dtype={kv_cache.dtype}"
        )
    kv_u8 = kv_cache if kv_cache.dtype == torch.uint8 else kv_cache.view(torch.uint8)
    num_blocks, block_size, Hk, ss = kv_u8.shape
    if sub_blk <= 0 or block_size <= 0 or (block_size % sub_blk) != 0:
        raise ValueError(
            f"ManifoldKV requires block_size={block_size} divisible by sub_blk={sub_blk} (> 0)"
        )
    dense_blk_bytes = block_size * Hk * ss
    if num_blocks > 1 and kv_u8.stride(0) < dense_blk_bytes:
        raise ValueError(
            f"ManifoldKV block stride {kv_u8.stride(0)} < dense page {dense_blk_bytes}"
        )
    n_sub = block_size // sub_blk
    sub_bytes = sub_blk * ss
    s0 = kv_u8.stride(0) if num_blocks > 1 else dense_blk_bytes
    # NHD layout: (num_blocks, block_size, Hk, ss) with strides (*, Hk*ss, ss, 1)
    # Relax size-1 dim stride checks (block_size == 1 or Hk == 1 can legally have stride 0/1).
    if (
        (ss == 1 or kv_u8.stride(3) == 1)
        and (Hk == 1 or kv_u8.stride(2) == ss)
        and (block_size == 1 or kv_u8.stride(1) == Hk * ss)
    ):
        return torch.as_strided(
            kv_u8,
            size=(num_blocks, n_sub, Hk, sub_bytes),
            stride=(s0, Hk * sub_bytes, sub_bytes, 1),
        )
    # HND layout (vLLM --kv-cache-memory-layout HND transposed to NHD view):
    # strides (*, ss, block_size*ss, 1) -> contiguous within each (head, sub_blk)
    if (
        (ss == 1 or kv_u8.stride(3) == 1)
        and (block_size == 1 or kv_u8.stride(1) == ss)
        and (Hk == 1 or kv_u8.stride(2) == block_size * ss)
    ):
        return torch.as_strided(
            kv_u8,
            size=(num_blocks, n_sub, Hk, sub_bytes),
            stride=(s0, sub_bytes, n_sub * sub_bytes, 1),
        )
    raise ValueError(
        f"ManifoldKV requires block-local contiguous NHD or HND layout, "
        f"got shape={tuple(kv_u8.shape)} strides={kv_u8.stride()}"
    )


def _choose_num_splits(
    B: int,
    Hk: int,
    max_seq_len: int,
    tile_t: int,
    is_xpu: bool = False,
    num_sms: int = 0,
    num_m_tiles: int = 1,
    q_len: int = 1,
    num_q_heads: int = 0,
    head_dim: int = 0,
    max_mid_o_bytes: int = 32 << 20,
) -> int:
    n_tiles = max(1, (max_seq_len + tile_t - 1) // tile_t)
    if n_tiles <= 2:
        return 1
    base_ctas = max(1, int(B) * max(1, int(num_m_tiles)) * max(1, int(Hk)))
    if is_xpu:
        target = 512
    elif num_sms > 0:
        # Smooth wave-occupancy target (eliminates B=4->5 2x cliff and B=17 tail-wave cliff):
        if base_ctas < num_sms:
            target = max(256, 4 * num_sms)
        elif base_ctas < 2 * num_sms:
            target = max(128, 3 * num_sms)
        else:
            target = max(64, 2 * num_sms)
    else:
        target = 256 if base_ctas <= 32 else 128
    # Tail-wave mitigation: if base_ctas barely exceeds 1 full wave (1.0 < base/SM <= 1.35)
    # on a long context (n_tiles >= 64), splitting ns=2 doubles active SM utilization.
    if base_ctas >= target:
        if num_sms > 0 and n_tiles >= 64 and num_sms < base_ctas <= int(1.35 * num_sms):
            return 2
        return 1
    if num_sms > 0 and base_ctas < num_sms:
        cap = min(128, max(1, n_tiles // 2))
    elif max_seq_len >= 65536:
        cap = 64
    elif max_seq_len >= 16384:
        cap = 32
    elif max_seq_len > 4096:
        cap = 16
    else:
        cap = 8
    if num_q_heads > 0 and head_dim > 0 and max_mid_o_bytes > 0:
        bytes_per_split = max(1, int(B) * max(1, int(q_len)) * int(num_q_heads) * int(head_dim) * 4)
        max_ns_vram = max(1, int(max_mid_o_bytes) // bytes_per_split)
        cap = min(cap, max_ns_vram)
    ns = min(cap, max(1, target // base_ctas), n_tiles)
    if ns <= 1:
        return 1
    return 1 << (ns.bit_length() - 1)


if HAVE_TRITON:

    @triton.jit
    def _fused_sanitize_clamp_kernel(
        x_ptr,
        out_ptr,
        n_elements,
        CLAMP_LIM: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        mask = offs < n_elements
        xr = tl.load(x_ptr + offs, mask=mask, other=0.0)
        xf = xr.to(tl.float32)
        is_inf = tl.abs(xf) == float("inf")
        xc = tl.where(
            xf == xf,
            tl.where(
                is_inf,
                tl.where(xf > 0.0, 65504.0, -65504.0),
                tl.minimum(tl.maximum(xf, -CLAMP_LIM), CLAMP_LIM),
            ),
            0.0,
        )
        tl.store(out_ptr + offs, xc.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _fused_sanitize_rotate_kernel(
        x_ptr,
        r_ptr,
        out_ptr,
        M,
        stride_xm,
        stride_om,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        CLAMP_LIM: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        offs_d = tl.arange(0, HEAD_DIM).to(tl.int64)
        m_mask = offs_m < M
        xr = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_d[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        xf = xr.to(tl.float32)
        is_inf = tl.abs(xf) == float("inf")
        xc = tl.where(
            xf == xf,
            tl.where(
                is_inf,
                tl.where(xf > 0.0, 65504.0, -65504.0),
                tl.minimum(tl.maximum(xf, -CLAMP_LIM), CLAMP_LIM),
            ),
            0.0,
        ).to(r_ptr.dtype.element_ty)
        r_mat = tl.load(r_ptr + offs_d[:, None] * HEAD_DIM + offs_d[None, :])
        out = tl.dot(xc, r_mat, out_dtype=tl.float32).to(out_ptr.dtype.element_ty)
        tl.store(
            out_ptr + offs_m[:, None] * stride_om + offs_d[None, :],
            out,
            mask=m_mask[:, None],
        )

    @triton.jit
    def _sanitize_f32(x):
        return tl.where(x == x, tl.minimum(tl.maximum(x, -65504.0), 65504.0), 0.0)

    @triton.jit
    def _pack_sc_gate_i16(sc_f32, gate_u8):
        sc_clean = tl.where(sc_f32 == sc_f32, sc_f32, 0.0)
        sc_pos = tl.minimum(tl.maximum(sc_clean, 0.0), 65504.0).to(tl.float16)
        sc_bits = sc_pos.to(tl.int16, bitcast=True).to(tl.int32) & 0x7FFF
        return (sc_bits | ((gate_u8.to(tl.int32) & 1) << 15)).to(tl.int16)

    @triton.jit
    def _decode_sc_gate_i16(raw_i16):
        ui = raw_i16.to(tl.int32)
        gate = ((ui >> 15) & 1).to(tl.float32)
        return (ui & 0x7FFF).to(tl.int16).to(tl.float16, bitcast=True).to(
            tl.float32
        ), gate

    @triton.jit
    def _bsearch_3b(z, thr_ptr):
        t0, t1, t2, t3 = (
            tl.load(thr_ptr + 0),
            tl.load(thr_ptr + 1),
            tl.load(thr_ptr + 2),
            tl.load(thr_ptr + 3),
        )
        t4, t5, t6 = (
            tl.load(thr_ptr + 4),
            tl.load(thr_ptr + 5),
            tl.load(thr_ptr + 6),
        )
        r2 = z >= t3
        idx = tl.where(r2, 4, 0)
        r1 = z >= tl.where(r2, t5, t1)
        idx = idx + tl.where(r1, 2, 0)
        t_leaf = tl.where(r2, tl.where(r1, t6, t4), tl.where(r1, t2, t0))
        return idx + tl.where(z >= t_leaf, 1, 0)

    @triton.jit
    def _bsearch_4b(z, thr_ptr):
        t0, t1, t2, t3 = (
            tl.load(thr_ptr + 0),
            tl.load(thr_ptr + 1),
            tl.load(thr_ptr + 2),
            tl.load(thr_ptr + 3),
        )
        t4, t5, t6, t7 = (
            tl.load(thr_ptr + 4),
            tl.load(thr_ptr + 5),
            tl.load(thr_ptr + 6),
            tl.load(thr_ptr + 7),
        )
        t8, t9, t10, t11 = (
            tl.load(thr_ptr + 8),
            tl.load(thr_ptr + 9),
            tl.load(thr_ptr + 10),
            tl.load(thr_ptr + 11),
        )
        t12, t13, t14 = (
            tl.load(thr_ptr + 12),
            tl.load(thr_ptr + 13),
            tl.load(thr_ptr + 14),
        )
        r3 = z >= t7
        idx = tl.where(r3, 8, 0)
        r2 = z >= tl.where(r3, t11, t3)
        idx = idx + tl.where(r2, 4, 0)
        r1 = z >= tl.where(r3, tl.where(r2, t13, t9), tl.where(r2, t5, t1))
        idx = idx + tl.where(r1, 2, 0)
        t_leaf = tl.where(
            r3,
            tl.where(r2, tl.where(r1, t14, t12), tl.where(r1, t10, t8)),
            tl.where(r2, tl.where(r1, t6, t4), tl.where(r1, t2, t0)),
        )
        return idx + tl.where(z >= t_leaf, 1, 0)

    @triton.jit
    def _q2b_elem(u, inv_rms, t0, t1, t2, c0, c1, c2, c3):
        z = u * inv_rms
        q = (z >= t0).to(tl.uint32) + (z >= t1).to(tl.uint32) + (z >= t2).to(tl.uint32)
        return q, tl.where(q == 0, c0, tl.where(q == 1, c1, tl.where(q == 2, c2, c3)))

    @triton.jit
    def _s4d_quant_4(u0, u1, u2, u3, inv_rms, shapes_ptr):
        """Exact 16-shape S4D-2b encoder: 4 coords -> uint8 byte + reconstructed coords.

        Byte layout: `(sign_bits << 4) | shape_idx` (bit 4+j = 1 iff coord j < 0).
        """
        z0, z1 = u0 * inv_rms, u1 * inv_rms
        z2, z3 = u2 * inv_rms, u3 * inv_rms
        n0, n1 = z0 < 0.0, z1 < 0.0
        n2, n3 = z2 < 0.0, z3 < 0.0
        a0, a1, a2, a3 = tl.abs(z0), tl.abs(z1), tl.abs(z2), tl.abs(z3)
        best_s = tl.zeros_like(u0).to(tl.uint32)
        best_d = tl.full(u0.shape, 1e30, dtype=tl.float32)
        best_c0 = tl.zeros_like(u0)
        best_c1 = tl.zeros_like(u0)
        best_c2 = tl.zeros_like(u0)
        best_c3 = tl.zeros_like(u0)
        for s in tl.static_range(16):
            s0 = tl.load(shapes_ptr + s * 4 + 0)
            s1 = tl.load(shapes_ptr + s * 4 + 1)
            s2 = tl.load(shapes_ptr + s * 4 + 2)
            s3 = tl.load(shapes_ptr + s * 4 + 3)
            d = (
                s0 * s0
                + s1 * s1
                + s2 * s2
                + s3 * s3
                - 2.0 * (a0 * s0 + a1 * s1 + a2 * s2 + a3 * s3)
            )
            better = d < best_d
            best_d = tl.where(better, d, best_d)
            best_s = tl.where(better, s, best_s)
            best_c0 = tl.where(better, s0, best_c0)
            best_c1 = tl.where(better, s1, best_c1)
            best_c2 = tl.where(better, s2, best_c2)
            best_c3 = tl.where(better, s3, best_c3)
        sgn = (
            n0.to(tl.uint32)
            | (n1.to(tl.uint32) << 1)
            | (n2.to(tl.uint32) << 2)
            | (n3.to(tl.uint32) << 3)
        )
        code = ((sgn << 4) | best_s).to(tl.uint8)
        qv0 = tl.where(n0, -best_c0, best_c0)
        qv1 = tl.where(n1, -best_c1, best_c1)
        qv2 = tl.where(n2, -best_c2, best_c2)
        qv3 = tl.where(n3, -best_c3, best_c3)
        return code, qv0, qv1, qv2, qv3

    @triton.jit
    def _s4d_quant_4_best(u0, u1, u2, u3, inv_rms, shapes_ptr, AXIS: tl.constexpr):
        """3-point cosine-optimal radial gain search (0.90, 1.00, 1.12) for S4D-2b.

        Maximizes cos^2(u, q) = max(<u, q>, 0)^2 / ||q||^2 across radial gains with
        0 wire-format change, 0 decode overhead, and minimal register footprint.
        """
        c_b, q0, q1, q2, q3 = _s4d_quant_4(u0, u1, u2, u3, inv_rms, shapes_ptr)
        num_b = tl.sum(u0 * q0 + u1 * q1 + u2 * q2 + u3 * q3, axis=AXIS)
        den_b = tl.sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3, axis=AXIS) + 1e-12
        sc_b = tl.where(num_b > 0.0, (num_b * num_b) / den_b, 0.0)

        c1, q0, q1, q2, q3 = _s4d_quant_4(
            u0, u1, u2, u3, inv_rms * 1.1111111111111112, shapes_ptr
        )
        num1 = tl.sum(u0 * q0 + u1 * q1 + u2 * q2 + u3 * q3, axis=AXIS)
        den1 = tl.sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3, axis=AXIS) + 1e-12
        sc1 = tl.where(num1 > 0.0, (num1 * num1) / den1, 0.0)
        b1 = sc1 > sc_b
        c_b = tl.where(b1[:, None] if AXIS == 1 else b1, c1, c_b)
        num_b = tl.where(b1, num1, num_b)
        den_b = tl.where(b1, den1, den_b)
        sc_b = tl.where(b1, sc1, sc_b)

        c2, q0, q1, q2, q3 = _s4d_quant_4(
            u0, u1, u2, u3, inv_rms * 0.8928571428571429, shapes_ptr
        )
        num2 = tl.sum(u0 * q0 + u1 * q1 + u2 * q2 + u3 * q3, axis=AXIS)
        den2 = tl.sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3, axis=AXIS) + 1e-12
        sc2 = tl.where(num2 > 0.0, (num2 * num2) / den2, 0.0)
        b2 = sc2 > sc_b
        c_b = tl.where(b2[:, None] if AXIS == 1 else b2, c2, c_b)
        num_b = tl.where(b2, num2, num_b)
        den_b = tl.where(b2, den2, den_b)
        return c_b, num_b, den_b

    @triton.jit
    def _pack_u8_1d(v, OUT_D: tl.constexpr, W: tl.constexpr):
        a, b = tl.split(tl.reshape(v, ((OUT_D * (8 // W)) // 2, 2)))
        r = a | (b << W)
        if W <= 2:
            a, b = tl.split(tl.reshape(r, ((OUT_D * (4 // W)) // 2, 2)))
            r = a | (b << (2 * W))
        if W == 1:
            a, b = tl.split(tl.reshape(r, (OUT_D, 2)))
            r = a | (b << 4)
        return r.to(tl.uint8)

    @triton.jit
    def _quant_pack_2d(
        x_ptr,
        tok_idx,
        stride_n,
        pid_h,
        stride_h,
        mu_f16,
        sub_base,
        offs_t,
        cb_ptr,
        thr_ptr,
        CODES_OFF: tl.constexpr,
        SC_OFF: tl.constexpr,
        TILE_T: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        USE_PROJ_EXACT: tl.constexpr,
        BP_TAIL_MODE: tl.constexpr = False,
        TAIL_BLK_PTR=None,
        PID_B=0,
        STRIDE_TBT=8,
        TOKS_PER_BLK=1,
        STRIDE_TS=0,
        STRIDE_TT=0,
        STRIDE_TH=0,
        V_OFFSET=0,
        IS_S4D: tl.constexpr = False,
        N_TAIL_BLKS=0,
        HAS_LAST_TOK: tl.constexpr = False,
        last_tok=None,
        LAST_TOK_POS: tl.constexpr = 63,
    ):
        if BP_TAIL_MODE:
            tb_i = offs_t // TOKS_PER_BLK
            tb_off = offs_t - tb_i * TOKS_PER_BLK
            tb_in_range = tb_i < STRIDE_TBT
            t_phys = tl.load(
                TAIL_BLK_PTR + PID_B * STRIDE_TBT + tb_i, mask=tb_in_range, other=0
            ).to(tl.int64)
            t_ok = tb_in_range & (t_phys > 0) & (t_phys < N_TAIL_BLKS)
            t_phys_safe = tl.where(t_ok, t_phys, 0)
            load_ok = (t_ok & (offs_t < LAST_TOK_POS)) if HAS_LAST_TOK else t_ok
            row_base = (
                x_ptr
                + t_phys_safe[:, None] * STRIDE_TS
                + tb_off[:, None] * STRIDE_TT
                + pid_h * STRIDE_TH
                + V_OFFSET
            )
        else:
            row_base = x_ptr + tok_idx[:, None] * stride_n + pid_h * stride_h

        mu_f32 = mu_f16.to(tl.float32)
        if BITS == 2:
            PACK2: tl.constexpr = HEAD_DIM // 4
            op = tl.arange(0, PACK2)
            if BP_TAIL_MODE:
                lm2 = load_ok[:, None]
                x0 = tl.load(row_base + op[None, :] * 4 + 0, mask=lm2, other=0.0).to(
                    tl.float32
                )
                x1 = tl.load(row_base + op[None, :] * 4 + 1, mask=lm2, other=0.0).to(
                    tl.float32
                )
                x2 = tl.load(row_base + op[None, :] * 4 + 2, mask=lm2, other=0.0).to(
                    tl.float32
                )
                x3 = tl.load(row_base + op[None, :] * 4 + 3, mask=lm2, other=0.0).to(
                    tl.float32
                )
                if HAS_LAST_TOK:
                    l_ev, l_od = tl.split(
                        tl.reshape(last_tok.to(tl.float32), (PACK2 * 2, 2))
                    )
                    lx0, lx2 = tl.split(tl.reshape(l_ev, (PACK2, 2)))
                    lx1, lx3 = tl.split(tl.reshape(l_od, (PACK2, 2)))
                    is_last = (offs_t == LAST_TOK_POS)[:, None]
                    x0 = tl.where(is_last, lx0[None, :], x0)
                    x1 = tl.where(is_last, lx1[None, :], x1)
                    x2 = tl.where(is_last, lx2[None, :], x2)
                    x3 = tl.where(is_last, lx3[None, :], x3)
            else:
                x0 = tl.load(row_base + op[None, :] * 4 + 0).to(tl.float32)
                x1 = tl.load(row_base + op[None, :] * 4 + 1).to(tl.float32)
                x2 = tl.load(row_base + op[None, :] * 4 + 2).to(tl.float32)
                x3 = tl.load(row_base + op[None, :] * 4 + 3).to(tl.float32)
            x0 = _sanitize_f32(x0)
            x1 = _sanitize_f32(x1)
            x2 = _sanitize_f32(x2)
            x3 = _sanitize_f32(x3)
            x_sq = tl.sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3, axis=1)
            m_ev, m_od = tl.split(tl.reshape(mu_f32, (PACK2 * 2, 2)))
            mu0, mu2 = tl.split(tl.reshape(m_ev, (PACK2, 2)))
            mu1, mu3 = tl.split(tl.reshape(m_od, (PACK2, 2)))
            d0 = x0 - mu0[None, :]
            d1 = x1 - mu1[None, :]
            d2 = x2 - mu2[None, :]
            d3 = x3 - mu3[None, :]
            d_sq = tl.sum(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3, axis=1)
            g = d_sq < x_sq
            u0, u1 = tl.where(g[:, None], d0, x0), tl.where(g[:, None], d1, x1)
            u2, u3 = tl.where(g[:, None], d2, x2), tl.where(g[:, None], d3, x3)
            u_sq = tl.where(g, d_sq, x_sq)
            inv_rms = (1.0 / tl.maximum(tl.sqrt(u_sq / HEAD_DIM), 1e-12))[:, None]
            if IS_S4D:
                packed_b, num, den = _s4d_quant_4_best(
                    u0, u1, u2, u3, inv_rms, cb_ptr, 1
                )
            else:
                t0, t1, t2 = (
                    tl.load(thr_ptr + 0),
                    tl.load(thr_ptr + 1),
                    tl.load(thr_ptr + 2),
                )
                c0, c1, c2, c3 = (
                    tl.load(cb_ptr + 0),
                    tl.load(cb_ptr + 1),
                    tl.load(cb_ptr + 2),
                    tl.load(cb_ptr + 3),
                )
                q0, qv0 = _q2b_elem(u0, inv_rms, t0, t1, t2, c0, c1, c2, c3)
                q1, qv1 = _q2b_elem(u1, inv_rms, t0, t1, t2, c0, c1, c2, c3)
                q2, qv2 = _q2b_elem(u2, inv_rms, t0, t1, t2, c0, c1, c2, c3)
                q3, qv3 = _q2b_elem(u3, inv_rms, t0, t1, t2, c0, c1, c2, c3)
                packed_b = (q0 | (q1 << 2) | (q2 << 4) | (q3 << 6)).to(tl.uint8)
                num = tl.sum(u0 * qv0 + u1 * qv1 + u2 * qv2 + u3 * qv3, axis=1)
                den = (
                    tl.sum(qv0 * qv0 + qv1 * qv1 + qv2 * qv2 + qv3 * qv3, axis=1)
                    + 1e-12
                )
            if USE_PROJ_EXACT:
                sc = tl.where(num > 1e-12, u_sq / (num + 1e-12), 0.0)
            else:
                sc = tl.maximum(num, 0.0) / den
            tl.store(
                sub_base + CODES_OFF + offs_t[:, None] * PACK2 + op[None, :],
                packed_b,
            )
        elif BITS == 3:
            N_GRP8: tl.constexpr = HEAD_DIM // 8
            PACK3: tl.constexpr = (HEAD_DIM * 3) // 8
            op = tl.arange(0, N_GRP8)
            if BP_TAIL_MODE:
                lm3 = load_ok[:, None]
                x0 = tl.load(row_base + op[None, :] * 8 + 0, mask=lm3, other=0.0).to(tl.float32)
                x1 = tl.load(row_base + op[None, :] * 8 + 1, mask=lm3, other=0.0).to(tl.float32)
                x2 = tl.load(row_base + op[None, :] * 8 + 2, mask=lm3, other=0.0).to(tl.float32)
                x3 = tl.load(row_base + op[None, :] * 8 + 3, mask=lm3, other=0.0).to(tl.float32)
                x4 = tl.load(row_base + op[None, :] * 8 + 4, mask=lm3, other=0.0).to(tl.float32)
                x5 = tl.load(row_base + op[None, :] * 8 + 5, mask=lm3, other=0.0).to(tl.float32)
                x6 = tl.load(row_base + op[None, :] * 8 + 6, mask=lm3, other=0.0).to(tl.float32)
                x7 = tl.load(row_base + op[None, :] * 8 + 7, mask=lm3, other=0.0).to(tl.float32)
                if HAS_LAST_TOK:
                    l_e, l_o = tl.split(tl.reshape(last_tok.to(tl.float32), (N_GRP8 * 4, 2)))
                    l_ee, l_eo = tl.split(tl.reshape(l_e, (N_GRP8 * 2, 2)))
                    l_oe, l_oo = tl.split(tl.reshape(l_o, (N_GRP8 * 2, 2)))
                    lx0, lx4 = tl.split(tl.reshape(l_ee, (N_GRP8, 2)))
                    lx2, lx6 = tl.split(tl.reshape(l_eo, (N_GRP8, 2)))
                    lx1, lx5 = tl.split(tl.reshape(l_oe, (N_GRP8, 2)))
                    lx3, lx7 = tl.split(tl.reshape(l_oo, (N_GRP8, 2)))
                    is_last = (offs_t == LAST_TOK_POS)[:, None]
                    x0 = tl.where(is_last, lx0[None, :], x0)
                    x1 = tl.where(is_last, lx1[None, :], x1)
                    x2 = tl.where(is_last, lx2[None, :], x2)
                    x3 = tl.where(is_last, lx3[None, :], x3)
                    x4 = tl.where(is_last, lx4[None, :], x4)
                    x5 = tl.where(is_last, lx5[None, :], x5)
                    x6 = tl.where(is_last, lx6[None, :], x6)
                    x7 = tl.where(is_last, lx7[None, :], x7)
            else:
                x0 = tl.load(row_base + op[None, :] * 8 + 0).to(tl.float32)
                x1 = tl.load(row_base + op[None, :] * 8 + 1).to(tl.float32)
                x2 = tl.load(row_base + op[None, :] * 8 + 2).to(tl.float32)
                x3 = tl.load(row_base + op[None, :] * 8 + 3).to(tl.float32)
                x4 = tl.load(row_base + op[None, :] * 8 + 4).to(tl.float32)
                x5 = tl.load(row_base + op[None, :] * 8 + 5).to(tl.float32)
                x6 = tl.load(row_base + op[None, :] * 8 + 6).to(tl.float32)
                x7 = tl.load(row_base + op[None, :] * 8 + 7).to(tl.float32)
            x0, x1 = _sanitize_f32(x0), _sanitize_f32(x1)
            x2, x3 = _sanitize_f32(x2), _sanitize_f32(x3)
            x4, x5 = _sanitize_f32(x4), _sanitize_f32(x5)
            x6, x7 = _sanitize_f32(x6), _sanitize_f32(x7)
            x_sq = tl.sum(
                x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3
                + x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7,
                axis=1,
            )
            m_e, m_o = tl.split(tl.reshape(mu_f32, (N_GRP8 * 4, 2)))
            m_ee, m_eo = tl.split(tl.reshape(m_e, (N_GRP8 * 2, 2)))
            m_oe, m_oo = tl.split(tl.reshape(m_o, (N_GRP8 * 2, 2)))
            mu0, mu4 = tl.split(tl.reshape(m_ee, (N_GRP8, 2)))
            mu2, mu6 = tl.split(tl.reshape(m_eo, (N_GRP8, 2)))
            mu1, mu5 = tl.split(tl.reshape(m_oe, (N_GRP8, 2)))
            mu3, mu7 = tl.split(tl.reshape(m_oo, (N_GRP8, 2)))
            d0, d1 = x0 - mu0[None, :], x1 - mu1[None, :]
            d2, d3 = x2 - mu2[None, :], x3 - mu3[None, :]
            d4, d5 = x4 - mu4[None, :], x5 - mu5[None, :]
            d6, d7 = x6 - mu6[None, :], x7 - mu7[None, :]
            d_sq = tl.sum(
                d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
                + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7,
                axis=1,
            )
            g = d_sq < x_sq
            u0, u1 = tl.where(g[:, None], d0, x0), tl.where(g[:, None], d1, x1)
            u2, u3 = tl.where(g[:, None], d2, x2), tl.where(g[:, None], d3, x3)
            u4, u5 = tl.where(g[:, None], d4, x4), tl.where(g[:, None], d5, x5)
            u6, u7 = tl.where(g[:, None], d6, x6), tl.where(g[:, None], d7, x7)
            u_sq = tl.where(g, d_sq, x_sq)
            inv_rms = (1.0 / tl.maximum(tl.sqrt(u_sq / HEAD_DIM), 1e-12))[:, None]
            q0 = _bsearch_3b(u0 * inv_rms, thr_ptr).to(tl.uint32)
            q1 = _bsearch_3b(u1 * inv_rms, thr_ptr).to(tl.uint32)
            q2 = _bsearch_3b(u2 * inv_rms, thr_ptr).to(tl.uint32)
            q3 = _bsearch_3b(u3 * inv_rms, thr_ptr).to(tl.uint32)
            q4 = _bsearch_3b(u4 * inv_rms, thr_ptr).to(tl.uint32)
            q5 = _bsearch_3b(u5 * inv_rms, thr_ptr).to(tl.uint32)
            q6 = _bsearch_3b(u6 * inv_rms, thr_ptr).to(tl.uint32)
            q7 = _bsearch_3b(u7 * inv_rms, thr_ptr).to(tl.uint32)
            qv0, qv1 = tl.load(cb_ptr + q0), tl.load(cb_ptr + q1)
            qv2, qv3 = tl.load(cb_ptr + q2), tl.load(cb_ptr + q3)
            qv4, qv5 = tl.load(cb_ptr + q4), tl.load(cb_ptr + q5)
            qv6, qv7 = tl.load(cb_ptr + q6), tl.load(cb_ptr + q7)
            b0 = (q0 | (q1 << 3) | ((q2 & 3) << 6)).to(tl.uint8)
            b1 = ((q2 >> 2) | (q3 << 1) | (q4 << 4) | ((q5 & 1) << 7)).to(tl.uint8)
            b2 = ((q5 >> 1) | (q6 << 2) | (q7 << 5)).to(tl.uint8)
            dst3 = sub_base + CODES_OFF + offs_t[:, None] * PACK3
            tl.store(dst3 + op[None, :] * 3 + 0, b0)
            tl.store(dst3 + op[None, :] * 3 + 1, b1)
            tl.store(dst3 + op[None, :] * 3 + 2, b2)
            num = tl.sum(
                u0 * qv0 + u1 * qv1 + u2 * qv2 + u3 * qv3
                + u4 * qv4 + u5 * qv5 + u6 * qv6 + u7 * qv7,
                axis=1,
            )
            if USE_PROJ_EXACT:
                sc = tl.where(num > 1e-12, u_sq / (num + 1e-12), 0.0)
            else:
                den = (
                    tl.sum(
                        qv0 * qv0 + qv1 * qv1 + qv2 * qv2 + qv3 * qv3
                        + qv4 * qv4 + qv5 * qv5 + qv6 * qv6 + qv7 * qv7,
                        axis=1,
                    )
                    + 1e-12
                )
                sc = tl.maximum(num, 0.0) / den
        else:
            HALF_D: tl.constexpr = HEAD_DIM // 2
            op = tl.arange(0, HALF_D)
            if BP_TAIL_MODE:
                lm2 = load_ok[:, None]
                x0 = tl.load(row_base + op[None, :] * 2 + 0, mask=lm2, other=0.0).to(
                    tl.float32
                )
                x1 = tl.load(row_base + op[None, :] * 2 + 1, mask=lm2, other=0.0).to(
                    tl.float32
                )
                if HAS_LAST_TOK:
                    lx0, lx1 = tl.split(
                        tl.reshape(last_tok.to(tl.float32), (HALF_D, 2))
                    )
                    is_last = (offs_t == LAST_TOK_POS)[:, None]
                    x0 = tl.where(is_last, lx0[None, :], x0)
                    x1 = tl.where(is_last, lx1[None, :], x1)
            else:
                x0 = tl.load(row_base + op[None, :] * 2 + 0).to(tl.float32)
                x1 = tl.load(row_base + op[None, :] * 2 + 1).to(tl.float32)
            x0 = _sanitize_f32(x0)
            x1 = _sanitize_f32(x1)
            x_sq = tl.sum(x0 * x0 + x1 * x1, axis=1)
            mu0, mu1 = tl.split(tl.reshape(mu_f32, (HALF_D, 2)))
            d0 = x0 - mu0[None, :]
            d1 = x1 - mu1[None, :]
            d_sq = tl.sum(d0 * d0 + d1 * d1, axis=1)
            g = d_sq < x_sq
            u0, u1 = tl.where(g[:, None], d0, x0), tl.where(g[:, None], d1, x1)
            u_sq = tl.where(g, d_sq, x_sq)
            inv_rms = (1.0 / tl.maximum(tl.sqrt(u_sq / HEAD_DIM), 1e-12))[:, None]
            if BITS == 4:
                q0 = _bsearch_4b(u0 * inv_rms, thr_ptr).to(tl.uint32)
                q1 = _bsearch_4b(u1 * inv_rms, thr_ptr).to(tl.uint32)
                qv0, qv1 = tl.load(cb_ptr + q0), tl.load(cb_ptr + q1)
                tl.store(
                    sub_base + CODES_OFF + offs_t[:, None] * HALF_D + op[None, :],
                    (q0 | (q1 << 4)).to(tl.uint8),
                )
            else:
                N_GRP: tl.constexpr = HEAD_DIM // 8
                PACK5: tl.constexpr = (HEAD_DIM * 5) // 8
                s0, s1 = (u0 < 0.0).to(tl.uint32), (u1 < 0.0).to(tl.uint32)
                m0 = _bsearch_4b(tl.abs(u0) * inv_rms, thr_ptr).to(tl.uint32)
                m1 = _bsearch_4b(tl.abs(u1) * inv_rms, thr_ptr).to(tl.uint32)
                qv0 = tl.where(s0 != 0, -tl.load(cb_ptr + m0), tl.load(cb_ptr + m0))
                qv1 = tl.where(s1 != 0, -tl.load(cb_ptr + m1), tl.load(cb_ptr + m1))
                dst = sub_base + CODES_OFF + offs_t[:, None] * PACK5
                tl.store(dst + op[None, :], (m0 | (m1 << 4)).to(tl.uint8))
                sa, sb = tl.split(tl.reshape(s0 | (s1 << 1), (TILE_T, N_GRP * 2, 2)))
                sc_, sd_ = tl.split(tl.reshape(sa | (sb << 2), (TILE_T, N_GRP, 2)))
                tl.store(
                    dst + HALF_D + tl.arange(0, N_GRP)[None, :],
                    (sc_ | (sd_ << 4)).to(tl.uint8),
                )
            num = tl.sum(u0 * qv0 + u1 * qv1, axis=1)
            sc = (
                tl.where(num > 1e-12, u_sq / (num + 1e-12), 0.0)
                if USE_PROJ_EXACT
                else tl.maximum(num, 0.0) / (tl.sum(qv0 * qv0 + qv1 * qv1, axis=1) + 1e-12)
            )
        tl.store(
            (sub_base + SC_OFF).to(tl.pointer_type(tl.int16)) + offs_t,
            _pack_sc_gate_i16(sc, g.to(tl.uint8)),
        )

    @triton.jit
    def _quant_pack_1d(
        x_ptr,
        row_off,
        g_u8,
        sub_base,
        off_t,
        cb_ptr,
        thr_ptr,
        CODES_OFF: tl.constexpr,
        SC_OFF: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        USE_PROJ_EXACT: tl.constexpr,
        IS_S4D: tl.constexpr = False,
    ):
        PACK2: tl.constexpr = HEAD_DIM // 4
        if BITS == 2 and IS_S4D:
            op = tl.arange(0, PACK2)
            x0 = _sanitize_f32(tl.load(x_ptr + row_off + op * 4 + 0).to(tl.float32))
            x1 = _sanitize_f32(tl.load(x_ptr + row_off + op * 4 + 1).to(tl.float32))
            x2 = _sanitize_f32(tl.load(x_ptr + row_off + op * 4 + 2).to(tl.float32))
            x3 = _sanitize_f32(tl.load(x_ptr + row_off + op * 4 + 3).to(tl.float32))
            x_sq = tl.sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3, axis=0)
            inv_rms = 1.0 / tl.maximum(tl.sqrt(x_sq / HEAD_DIM), 1e-12)
            packed_b, num, den = _s4d_quant_4_best(
                x0, x1, x2, x3, inv_rms, cb_ptr, 0
            )
            tl.store(sub_base + CODES_OFF + off_t * PACK2 + op, packed_b)
            sc = (
                tl.where(num > 1e-12, x_sq / (num + 1e-12), 0.0)
                if USE_PROJ_EXACT
                else tl.maximum(num, 0.0) / den
            )
            tl.store(
                (sub_base + SC_OFF + off_t * 2).to(tl.pointer_type(tl.int16)),
                _pack_sc_gate_i16(sc, g_u8),
            )
        elif BITS == 3:
            N_GRP8: tl.constexpr = HEAD_DIM // 8
            PACK3: tl.constexpr = (HEAD_DIM * 3) // 8
            op = tl.arange(0, N_GRP8)
            x0 = _sanitize_f32(tl.load(x_ptr + row_off + op * 8 + 0).to(tl.float32))
            x1 = _sanitize_f32(tl.load(x_ptr + row_off + op * 8 + 1).to(tl.float32))
            x2 = _sanitize_f32(tl.load(x_ptr + row_off + op * 8 + 2).to(tl.float32))
            x3 = _sanitize_f32(tl.load(x_ptr + row_off + op * 8 + 3).to(tl.float32))
            x4 = _sanitize_f32(tl.load(x_ptr + row_off + op * 8 + 4).to(tl.float32))
            x5 = _sanitize_f32(tl.load(x_ptr + row_off + op * 8 + 5).to(tl.float32))
            x6 = _sanitize_f32(tl.load(x_ptr + row_off + op * 8 + 6).to(tl.float32))
            x7 = _sanitize_f32(tl.load(x_ptr + row_off + op * 8 + 7).to(tl.float32))
            x_sq = tl.sum(
                x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3
                + x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7,
                axis=0,
            )
            inv_rms = 1.0 / tl.maximum(tl.sqrt(x_sq / HEAD_DIM), 1e-12)
            q0 = _bsearch_3b(x0 * inv_rms, thr_ptr).to(tl.uint32)
            q1 = _bsearch_3b(x1 * inv_rms, thr_ptr).to(tl.uint32)
            q2 = _bsearch_3b(x2 * inv_rms, thr_ptr).to(tl.uint32)
            q3 = _bsearch_3b(x3 * inv_rms, thr_ptr).to(tl.uint32)
            q4 = _bsearch_3b(x4 * inv_rms, thr_ptr).to(tl.uint32)
            q5 = _bsearch_3b(x5 * inv_rms, thr_ptr).to(tl.uint32)
            q6 = _bsearch_3b(x6 * inv_rms, thr_ptr).to(tl.uint32)
            q7 = _bsearch_3b(x7 * inv_rms, thr_ptr).to(tl.uint32)
            qv0, qv1 = tl.load(cb_ptr + q0), tl.load(cb_ptr + q1)
            qv2, qv3 = tl.load(cb_ptr + q2), tl.load(cb_ptr + q3)
            qv4, qv5 = tl.load(cb_ptr + q4), tl.load(cb_ptr + q5)
            qv6, qv7 = tl.load(cb_ptr + q6), tl.load(cb_ptr + q7)
            b0 = (q0 | (q1 << 3) | ((q2 & 3) << 6)).to(tl.uint8)
            b1 = ((q2 >> 2) | (q3 << 1) | (q4 << 4) | ((q5 & 1) << 7)).to(tl.uint8)
            b2 = ((q5 >> 1) | (q6 << 2) | (q7 << 5)).to(tl.uint8)
            dst3 = sub_base + CODES_OFF + off_t * PACK3
            tl.store(dst3 + op * 3 + 0, b0)
            tl.store(dst3 + op * 3 + 1, b1)
            tl.store(dst3 + op * 3 + 2, b2)
            num = tl.sum(
                x0 * qv0 + x1 * qv1 + x2 * qv2 + x3 * qv3
                + x4 * qv4 + x5 * qv5 + x6 * qv6 + x7 * qv7,
                axis=0,
            )
            sc = (
                tl.where(num > 1e-12, x_sq / (num + 1e-12), 0.0)
                if USE_PROJ_EXACT
                else tl.maximum(num, 0.0)
                / (
                    tl.sum(
                        qv0 * qv0 + qv1 * qv1 + qv2 * qv2 + qv3 * qv3
                        + qv4 * qv4 + qv5 * qv5 + qv6 * qv6 + qv7 * qv7,
                        axis=0,
                    )
                    + 1e-12
                )
            )
            tl.store(
                (sub_base + SC_OFF + off_t * 2).to(tl.pointer_type(tl.int16)),
                _pack_sc_gate_i16(sc, g_u8),
            )
        else:
            x = _sanitize_f32(tl.load(x_ptr + row_off + tl.arange(0, HEAD_DIM)).to(tl.float32))
            x_sq = tl.sum(x * x, axis=0)
            inv_rms = 1.0 / tl.maximum(tl.sqrt(x_sq / HEAD_DIM), 1e-12)
            if BITS == 2:
                t0, t1, t2 = (
                    tl.load(thr_ptr + 0),
                    tl.load(thr_ptr + 1),
                    tl.load(thr_ptr + 2),
                )
                c0, c1, c2, c3 = (
                    tl.load(cb_ptr + 0),
                    tl.load(cb_ptr + 1),
                    tl.load(cb_ptr + 2),
                    tl.load(cb_ptr + 3),
                )
                q, qv = _q2b_elem(x, inv_rms, t0, t1, t2, c0, c1, c2, c3)
                tl.store(
                    sub_base + CODES_OFF + off_t * PACK2 + tl.arange(0, PACK2),
                    _pack_u8_1d(q, PACK2, 2),
                )
            elif BITS == 4:
                q = _bsearch_4b(x * inv_rms, thr_ptr).to(tl.uint32)
                qv = tl.load(cb_ptr + q)
                PACK4: tl.constexpr = HEAD_DIM // 2
                tl.store(
                    sub_base + CODES_OFF + off_t * PACK4 + tl.arange(0, PACK4),
                    _pack_u8_1d(q, PACK4, 4),
                )
            else:
                s = (x < 0.0).to(tl.uint32)
                m = _bsearch_4b(tl.abs(x) * inv_rms, thr_ptr).to(tl.uint32)
                qv_abs = tl.load(cb_ptr + m)
                qv = tl.where(s != 0, -qv_abs, qv_abs)
                HALF_D: tl.constexpr = HEAD_DIM // 2
                N_GRP: tl.constexpr = HEAD_DIM // 8
                PACK5: tl.constexpr = (HEAD_DIM * 5) // 8
                dst = sub_base + CODES_OFF + off_t * PACK5
                tl.store(dst + tl.arange(0, HALF_D), _pack_u8_1d(m, HALF_D, 4))
                tl.store(dst + HALF_D + tl.arange(0, N_GRP), _pack_u8_1d(s, N_GRP, 1))
            num = tl.sum(x * qv, axis=0)
            sc = (
                tl.where(num > 1e-12, x_sq / (num + 1e-12), 0.0)
                if USE_PROJ_EXACT
                else tl.maximum(num, 0.0) / (tl.sum(qv * qv, axis=0) + 1e-12)
            )
            tl.store(
                (sub_base + SC_OFF + off_t * 2).to(tl.pointer_type(tl.int16)),
                _pack_sc_gate_i16(sc, g_u8),
            )

    @triton.jit
    def _unpack_codes_2d(
        sub_base,
        CODES_OFF: tl.constexpr,
        sub_off0,
        offs_t,
        valid,
        cb_ptr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        IS_S4D: tl.constexpr = False,
    ):
        PACK2: tl.constexpr = HEAD_DIM // 4
        if BITS == 2 and IS_S4D:
            # 16-shape SWAR sign-XOR (cb_ptr is int32[16, 4] positive float32 bit patterns)
            b = tl.load(
                sub_base
                + CODES_OFF
                + (sub_off0 + offs_t[:, None]) * PACK2
                + tl.arange(0, PACK2)[None, :],
                mask=valid[:, None],
                other=0,
            ).to(tl.int32)
            s_idx = (b & 15) * 4
            v0 = (
                tl.load(cb_ptr + s_idx + 0).to(tl.uint32)
                ^ (((b >> 4) & 1).to(tl.uint32) << 31)
            ).to(tl.float32, bitcast=True)
            v1 = (
                tl.load(cb_ptr + s_idx + 1).to(tl.uint32)
                ^ (((b >> 5) & 1).to(tl.uint32) << 31)
            ).to(tl.float32, bitcast=True)
            v2 = (
                tl.load(cb_ptr + s_idx + 2).to(tl.uint32)
                ^ (((b >> 6) & 1).to(tl.uint32) << 31)
            ).to(tl.float32, bitcast=True)
            v3 = (
                tl.load(cb_ptr + s_idx + 3).to(tl.uint32)
                ^ (((b >> 7) & 1).to(tl.uint32) << 31)
            ).to(tl.float32, bitcast=True)
            return tl.interleave(tl.interleave(v0, v2), tl.interleave(v1, v3))
        elif BITS == 2:
            c0, c1, c2, c3 = (
                tl.load(cb_ptr + 0),
                tl.load(cb_ptr + 1),
                tl.load(cb_ptr + 2),
                tl.load(cb_ptr + 3),
            )
            b = tl.load(
                sub_base
                + CODES_OFF
                + (sub_off0 + offs_t[:, None]) * PACK2
                + tl.arange(0, PACK2)[None, :],
                mask=valid[:, None],
                other=0,
            ).to(tl.int32)
            q0, q1, q2, q3 = b & 3, (b >> 2) & 3, (b >> 4) & 3, (b >> 6) & 3
            v0 = tl.where(q0 == 0, c0, tl.where(q0 == 1, c1, tl.where(q0 == 2, c2, c3)))
            v1 = tl.where(q1 == 0, c0, tl.where(q1 == 1, c1, tl.where(q1 == 2, c2, c3)))
            v2 = tl.where(q2 == 0, c0, tl.where(q2 == 1, c1, tl.where(q2 == 2, c2, c3)))
            v3 = tl.where(q3 == 0, c0, tl.where(q3 == 1, c1, tl.where(q3 == 2, c2, c3)))
            return tl.interleave(tl.interleave(v0, v2), tl.interleave(v1, v3))
        elif BITS == 3:
            N_GRP8: tl.constexpr = HEAD_DIM // 8
            PACK3: tl.constexpr = (HEAD_DIM * 3) // 8
            op = tl.arange(0, N_GRP8)
            tbase = sub_base + CODES_OFF + (sub_off0 + offs_t[:, None]) * PACK3
            b0 = tl.load(tbase + op[None, :] * 3 + 0, mask=valid[:, None], other=0).to(tl.int32)
            b1 = tl.load(tbase + op[None, :] * 3 + 1, mask=valid[:, None], other=0).to(tl.int32)
            b2 = tl.load(tbase + op[None, :] * 3 + 2, mask=valid[:, None], other=0).to(tl.int32)
            v0 = tl.load(cb_ptr + (b0 & 7))
            v1 = tl.load(cb_ptr + ((b0 >> 3) & 7))
            v2 = tl.load(cb_ptr + (((b0 >> 6) & 3) | ((b1 & 1) << 2)))
            v3 = tl.load(cb_ptr + ((b1 >> 1) & 7))
            v4 = tl.load(cb_ptr + ((b1 >> 4) & 7))
            v5 = tl.load(cb_ptr + (((b1 >> 7) & 1) | ((b2 & 3) << 1)))
            v6 = tl.load(cb_ptr + ((b2 >> 2) & 7))
            v7 = tl.load(cb_ptr + ((b2 >> 5) & 7))
            a0246 = tl.interleave(tl.interleave(v0, v4), tl.interleave(v2, v6))
            a1357 = tl.interleave(tl.interleave(v1, v5), tl.interleave(v3, v7))
            return tl.interleave(a0246, a1357)
        elif BITS == 4:
            PACK4: tl.constexpr = HEAD_DIM // 2
            b = tl.load(
                sub_base
                + CODES_OFF
                + (sub_off0 + offs_t[:, None]) * PACK4
                + tl.arange(0, PACK4)[None, :],
                mask=valid[:, None],
                other=0,
            ).to(tl.int32)
            return tl.interleave(
                tl.load(cb_ptr + (b & 0x0F)), tl.load(cb_ptr + ((b >> 4) & 0x0F))
            )
        else:
            HALF_D: tl.constexpr = HEAD_DIM // 2
            PACK5: tl.constexpr = (HEAD_DIM * 5) // 8
            op = tl.arange(0, HALF_D)
            tbase = sub_base + CODES_OFF + (sub_off0 + offs_t[:, None]) * PACK5
            b = tl.load(tbase + op[None, :], mask=valid[:, None], other=0).to(tl.int32)
            sb = tl.load(
                tbase + HALF_D + (op >> 2)[None, :], mask=valid[:, None], other=0
            ).to(tl.int32)
            sbit0 = (op & 3) * 2
            v0 = tl.load(cb_ptr + ((((sb >> sbit0[None, :]) & 1) << 4) | (b & 0x0F)))
            v1 = tl.load(
                cb_ptr + ((((sb >> (sbit0[None, :] + 1)) & 1) << 4) | ((b >> 4) & 0x0F))
            )
            return tl.interleave(v0, v1)

    @triton.jit
    def _to_fp16_clamped(x_f32):
        x_clean = tl.where(x_f32 == x_f32, x_f32, 0.0)
        return tl.minimum(tl.maximum(x_clean, -65504.0), 65504.0).to(tl.float16)

    @triton.jit
    def _cast_out_clamped(x_f32, out_dtype: tl.constexpr):
        if out_dtype == tl.float16:
            x_c = tl.where(x_f32 == x_f32, x_f32, 0.0)
            return tl.minimum(tl.maximum(x_c, -65504.0), 65504.0).to(tl.float16)
        return x_f32.to(out_dtype)

    @triton.jit
    def _dc_compute_mu_contig(
        k_ptr,
        v_ptr,
        sink_mask_ptr,
        sub_base,
        tok_start,
        stride_kn,
        stride_kh,
        stride_vn,
        stride_vh,
        pid_h,
        KMU_OFF: tl.constexpr,
        VMU_OFF: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HAS_SINK_MASK: tl.constexpr,
    ):
        offs_d = tl.arange(0, HEAD_DIM)
        USE_LOOP: tl.constexpr = (HEAD_DIM >= 256) and (SUB_BLK >= 16)
        USE_SPLIT: tl.constexpr = False
        if USE_LOOP:
            TILE_M: tl.constexpr = 8 if HEAD_DIM >= 512 else 16
            offs_s = tl.arange(0, SUB_BLK)
            offs_m = tl.arange(0, TILE_M)
            kn_all = tl.zeros((SUB_BLK,), dtype=tl.float32)
            vn_all = tl.zeros((SUB_BLK,), dtype=tl.float32)
            ok_k_all = tl.zeros((SUB_BLK,), dtype=tl.int32)
            ok_v_all = tl.zeros((SUB_BLK,), dtype=tl.int32)
            k_sum_all = tl.zeros((HEAD_DIM,), dtype=tl.float32)
            v_sum_all = tl.zeros((HEAD_DIM,), dtype=tl.float32)
            cnt_k_all = 0.0
            cnt_v_all = 0.0
            # Pass 1: single HBM read caches per-token norms + computes fallback sum_all
            for tb in range(0, SUB_BLK, TILE_M):
                sub_idx_t = tb + offs_m
                tok = (tok_start + sub_idx_t).to(tl.int64)
                kt = tl.load(
                    k_ptr
                    + tok[:, None] * stride_kn
                    + pid_h * stride_kh
                    + offs_d[None, :]
                ).to(tl.float32)
                vt = tl.load(
                    v_ptr
                    + tok[:, None] * stride_vn
                    + pid_h * stride_vh
                    + offs_d[None, :]
                ).to(tl.float32)
                bm = (tl.load(sink_mask_ptr + tok) == 0) if HAS_SINK_MASK else (tok >= 0)
                kn = tl.sqrt(tl.maximum(tl.sum(kt * kt, axis=1), 1e-12))
                vn = tl.sqrt(tl.maximum(tl.sum(vt * vt, axis=1), 1e-12))
                kn_ok = bm & (kn == kn) & (kn < 1e30)
                vn_ok = bm & (vn == vn) & (vn < 1e30)
                cnt_k_all += tl.sum(kn_ok.to(tl.float32))
                cnt_v_all += tl.sum(vn_ok.to(tl.float32))
                k_sum_all += tl.sum(tl.where(kn_ok[:, None], kt, 0.0), axis=0)
                v_sum_all += tl.sum(tl.where(vn_ok[:, None], vt, 0.0), axis=0)
                pm = offs_s[:, None] == sub_idx_t[None, :]
                kn_all += tl.sum(tl.where(pm, tl.where(kn_ok, kn, 0.0)[None, :], 0.0), axis=1)
                vn_all += tl.sum(tl.where(pm, tl.where(vn_ok, vn, 0.0)[None, :], 0.0), axis=1)
                ok_k_all += tl.sum(tl.where(pm, kn_ok.to(tl.int32)[None, :], 0), axis=1)
                ok_v_all += tl.sum(tl.where(pm, vn_ok.to(tl.int32)[None, :], 0), axis=1)
            # Zero-HBM in-register 2-pass outlier threshold (bit-exact with 3-pass)
            ok_k = ok_k_all != 0
            ok_v = ok_v_all != 0
            thr_k0 = 2.0 * tl.maximum(
                tl.sum(tl.where(ok_k, kn_all, 0.0)) / tl.maximum(cnt_k_all, 1.0), 1e-6
            )
            thr_v0 = 2.0 * tl.maximum(
                tl.sum(tl.where(ok_v, vn_all, 0.0)) / tl.maximum(cnt_v_all, 1.0), 1e-6
            )
            mk0 = ok_k & (kn_all <= thr_k0)
            mv0 = ok_v & (vn_all <= thr_v0)
            thr_k1 = 3.0 * tl.maximum(
                tl.sum(tl.where(mk0, kn_all, 0.0))
                / tl.maximum(tl.sum(mk0.to(tl.float32)), 1.0),
                1e-6,
            )
            thr_v1 = 3.0 * tl.maximum(
                tl.sum(tl.where(mv0, vn_all, 0.0))
                / tl.maximum(tl.sum(mv0.to(tl.float32)), 1.0),
                1e-6,
            )
            mk_all = ok_k & (kn_all <= thr_k1)
            mv_all = ok_v & (vn_all <= thr_v1)
            cnt_k = tl.sum(mk_all.to(tl.float32))
            cnt_v = tl.sum(mv_all.to(tl.float32))
            k_sum = tl.zeros((HEAD_DIM,), dtype=tl.float32)
            v_sum = tl.zeros((HEAD_DIM,), dtype=tl.float32)
            # Pass 2: masked accumulation using cached in-register masks (0 norm recompute)
            for tb in range(0, SUB_BLK, TILE_M):
                sub_idx_t = tb + offs_m
                tok = (tok_start + sub_idx_t).to(tl.int64)
                pm_t = sub_idx_t[:, None] == offs_s[None, :]
                mk = tl.sum(tl.where(pm_t, mk_all.to(tl.int32)[None, :], 0), axis=1) != 0
                mv = tl.sum(tl.where(pm_t, mv_all.to(tl.int32)[None, :], 0), axis=1) != 0
                kt = tl.load(
                    k_ptr
                    + tok[:, None] * stride_kn
                    + pid_h * stride_kh
                    + offs_d[None, :],
                    mask=mk[:, None],
                    other=0.0,
                ).to(tl.float32)
                vt = tl.load(
                    v_ptr
                    + tok[:, None] * stride_vn
                    + pid_h * stride_vh
                    + offs_d[None, :],
                    mask=mv[:, None],
                    other=0.0,
                ).to(tl.float32)
                k_sum += tl.sum(tl.where(mk[:, None], kt, 0.0), axis=0)
                v_sum += tl.sum(tl.where(mv[:, None], vt, 0.0), axis=0)
            km_f32 = tl.where(
                cnt_k > 0.0,
                k_sum / tl.maximum(cnt_k, 1.0),
                k_sum_all / tl.maximum(cnt_k_all, 1.0),
            )
            vm_f32 = tl.where(
                cnt_v > 0.0,
                v_sum / tl.maximum(cnt_v, 1.0),
                v_sum_all / tl.maximum(cnt_v_all, 1.0),
            )
        elif not USE_SPLIT:
            tok = (tok_start + tl.arange(0, SUB_BLK)).to(tl.int64)
            k = tl.load(
                k_ptr + tok[:, None] * stride_kn + pid_h * stride_kh + offs_d[None, :]
            ).to(tl.float32)
            bm = (tl.load(sink_mask_ptr + tok) == 0) if HAS_SINK_MASK else (tok >= 0)
            kn = tl.sqrt(tl.maximum(tl.sum(k * k, axis=1), 1e-12))
            kn_ok = bm & (kn == kn) & (kn < 1e30)
            base_k_cnt = tl.maximum(tl.sum(kn_ok.to(tl.float32)), 1.0)
            mk0 = kn_ok & (kn <= 2.0 * tl.maximum(tl.sum(tl.where(kn_ok, kn, 0.0)) / base_k_cnt, 1e-6))
            km1 = tl.sum(tl.where(mk0, kn, 0.0)) / tl.maximum(
                tl.sum(mk0.to(tl.float32)), 1.0
            )
            mk_in = kn_ok & (kn <= 3.0 * tl.maximum(km1, 1e-6))
            mk = tl.where(tl.sum(mk_in.to(tl.float32)) > 0.0, mk_in, kn_ok)
            cnt_k = tl.maximum(tl.sum(mk.to(tl.float32)), 1.0)
            km_f32 = tl.sum(tl.where(mk[:, None], k, 0.0), axis=0) / cnt_k
            v = tl.load(
                v_ptr + tok[:, None] * stride_vn + pid_h * stride_vh + offs_d[None, :]
            ).to(tl.float32)
            vn = tl.sqrt(tl.maximum(tl.sum(v * v, axis=1), 1e-12))
            vn_ok = bm & (vn == vn) & (vn < 1e30)
            base_v_cnt = tl.maximum(tl.sum(vn_ok.to(tl.float32)), 1.0)
            mv0 = vn_ok & (vn <= 2.0 * tl.maximum(tl.sum(tl.where(vn_ok, vn, 0.0)) / base_v_cnt, 1e-6))
            vm1 = tl.sum(tl.where(mv0, vn, 0.0)) / tl.maximum(
                tl.sum(mv0.to(tl.float32)), 1.0
            )
            mv_in = vn_ok & (vn <= 3.0 * tl.maximum(vm1, 1e-6))
            mv = tl.where(tl.sum(mv_in.to(tl.float32)) > 0.0, mv_in, vn_ok)
            cnt_v = tl.maximum(tl.sum(mv.to(tl.float32)), 1.0)
            vm_f32 = tl.sum(tl.where(mv[:, None], v, 0.0), axis=0) / cnt_v
        else:
            HALF_T: tl.constexpr = SUB_BLK // 2
            oh = tl.arange(0, HALF_T)
            t0, t1 = (
                (tok_start + oh).to(tl.int64),
                (tok_start + HALF_T + oh).to(tl.int64),
            )
            k0 = tl.load(
                k_ptr + t0[:, None] * stride_kn + pid_h * stride_kh + offs_d[None, :]
            ).to(tl.float32)
            k1 = tl.load(
                k_ptr + t1[:, None] * stride_kn + pid_h * stride_kh + offs_d[None, :]
            ).to(tl.float32)
            bm0 = (tl.load(sink_mask_ptr + t0) == 0) if HAS_SINK_MASK else (t0 >= 0)
            bm1 = (tl.load(sink_mask_ptr + t1) == 0) if HAS_SINK_MASK else (t1 >= 0)
            kn0 = tl.sqrt(tl.maximum(tl.sum(k0 * k0, axis=1), 1e-12))
            kn1 = tl.sqrt(tl.maximum(tl.sum(k1 * k1, axis=1), 1e-12))
            ok0 = bm0 & (kn0 == kn0) & (kn0 < 1e30)
            ok1 = bm1 & (kn1 == kn1) & (kn1 < 1e30)
            base_c = tl.maximum(
                tl.sum(ok0.to(tl.float32)) + tl.sum(ok1.to(tl.float32)), 1.0
            )
            thr0 = 2.0 * tl.maximum(
                (tl.sum(tl.where(ok0, kn0, 0.0)) + tl.sum(tl.where(ok1, kn1, 0.0)))
                / base_c,
                1e-6,
            )
            m0l, m0h = ok0 & (kn0 <= thr0), ok1 & (kn1 <= thr0)
            c0 = tl.maximum(
                tl.sum(m0l.to(tl.float32)) + tl.sum(m0h.to(tl.float32)), 1.0
            )
            thr1 = 3.0 * tl.maximum(
                (tl.sum(tl.where(m0l, kn0, 0.0)) + tl.sum(tl.where(m0h, kn1, 0.0)))
                / c0,
                1e-6,
            )
            in_lo, in_hi = ok0 & (kn0 <= thr1), ok1 & (kn1 <= thr1)
            has_in = (tl.sum(in_lo.to(tl.float32)) + tl.sum(in_hi.to(tl.float32))) > 0.0
            m_lo = tl.where(has_in, in_lo, ok0)
            m_hi = tl.where(has_in, in_hi, ok1)
            cnt = tl.maximum(
                tl.sum(m_lo.to(tl.float32)) + tl.sum(m_hi.to(tl.float32)), 1.0
            )
            km_f32 = (
                tl.sum(tl.where(m_lo[:, None], k0, 0.0), axis=0)
                + tl.sum(tl.where(m_hi[:, None], k1, 0.0), axis=0)
            ) / cnt
            v0 = tl.load(
                v_ptr + t0[:, None] * stride_vn + pid_h * stride_vh + offs_d[None, :]
            ).to(tl.float32)
            v1 = tl.load(
                v_ptr + t1[:, None] * stride_vn + pid_h * stride_vh + offs_d[None, :]
            ).to(tl.float32)
            v_ok0 = m_lo[:, None] & (v0 == v0) & (tl.abs(v0) < 1e30)
            v_ok1 = m_hi[:, None] & (v1 == v1) & (tl.abs(v1) < 1e30)
            v_cnt = tl.maximum(
                tl.sum(v_ok0.to(tl.float32), axis=0) + tl.sum(v_ok1.to(tl.float32), axis=0),
                1.0,
            )
            vm_f32 = (
                tl.sum(tl.where(v_ok0, v0, 0.0), axis=0)
                + tl.sum(tl.where(v_ok1, v1, 0.0), axis=0)
            ) / v_cnt
        k_mu_f16 = tl.where(
            km_f32 == km_f32, tl.maximum(tl.minimum(km_f32, 65504.0), -65504.0), 0.0
        ).to(tl.float16)
        v_mu_f16 = tl.where(
            vm_f32 == vm_f32, tl.maximum(tl.minimum(vm_f32, 65504.0), -65504.0), 0.0
        ).to(tl.float16)
        tl.store(
            (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d, k_mu_f16
        )
        tl.store(
            (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d, v_mu_f16
        )
        return k_mu_f16, v_mu_f16

    @triton.jit
    def _fused_store_side(
        src_ptr,
        stride_n,
        stride_h,
        tok_start,
        pid_h,
        sub_base,
        mu_f16,
        cb_ptr,
        thr_ptr,
        CODES_OFF: tl.constexpr,
        SC_OFF: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        USE_PROJ_EXACT: tl.constexpr,
        IS_S4D: tl.constexpr = False,
    ):
        TILE_T: tl.constexpr = (
            4
            if (HEAD_DIM >= 512 and SUB_BLK >= 4)
            else (
                8
                if (HEAD_DIM >= 256 and SUB_BLK >= 8)
                else (16 if SUB_BLK >= 16 else SUB_BLK)
            )
        )
        for tb in range(0, SUB_BLK, TILE_T):
            offs_t = tb + tl.arange(0, TILE_T)
            tok_idx = (tok_start + offs_t).to(tl.int64)
            _quant_pack_2d(
                src_ptr,
                tok_idx,
                stride_n,
                pid_h,
                stride_h,
                mu_f16,
                sub_base,
                offs_t,
                cb_ptr,
                thr_ptr,
                CODES_OFF,
                SC_OFF,
                TILE_T,
                HEAD_DIM,
                BITS,
                USE_PROJ_EXACT,
                IS_S4D=IS_S4D,
            )

    @triton.jit
    def _apply_online_v_coherence_subblock(
        v_ptr,
        sink_mask_ptr,
        tok_start,
        stride_vn,
        stride_vh,
        pid_h,
        sub_base,
        v_mu_f16,
        cb_v_unpack_ptr,
        V_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        V_BITS: tl.constexpr,
        IS_S4D_V: tl.constexpr,
        HAS_SINK_MASK: tl.constexpr = False,
    ):
        """Online per-block Value-coherence scale c_b* (Prop. 1(3)) folded into stored v_sc."""
        offs_d = tl.arange(0, HEAD_DIM)
        v_mu = v_mu_f16.to(tl.float32)
        TILE_T: tl.constexpr = (
            8 if (HEAD_DIM >= 256 and SUB_BLK >= 8) else (16 if SUB_BLK >= 16 else SUB_BLK)
        )
        sum_y = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        sum_yh = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        tot_y_sq = 0.0
        tot_yh_sq = 0.0
        tot_y_yh = 0.0
        tot_err_sq = 0.0
        for tb in range(0, SUB_BLK, TILE_T):
            offs_t = tl.arange(0, TILE_T)
            sub_t = tb + offs_t
            tok = (tok_start + sub_t).to(tl.int64)
            valid = sub_t < SUB_BLK
            if HAS_SINK_MASK:
                valid = valid & (tl.load(sink_mask_ptr + tok, mask=(sub_t < SUB_BLK), other=1) == 0)
            v_raw = _sanitize_f32(
                tl.load(
                    v_ptr + tok[:, None] * stride_vn + pid_h * stride_vh + offs_d[None, :],
                    mask=valid[:, None],
                    other=0.0,
                ).to(tl.float32)
            )
            sc, gate = _decode_sc_gate_i16(
                tl.load(
                    (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16)) + sub_t,
                    mask=valid,
                    other=0,
                )
            )
            y = tl.where(
                valid[:, None],
                v_raw - tl.where(gate[:, None] > 0.0, v_mu[None, :], 0.0),
                0.0,
            )
            q_vals = _unpack_codes_2d(
                sub_base,
                V_OFF,
                tb,
                offs_t,
                valid,
                cb_v_unpack_ptr,
                HEAD_DIM,
                V_BITS,
                IS_S4D=IS_S4D_V,
            ).to(tl.float32)
            y_hat = q_vals * sc[:, None]
            diff = y - y_hat
            sum_y += tl.sum(y, axis=0)
            sum_yh += tl.sum(y_hat, axis=0)
            tot_y_sq += tl.sum(y * y)
            tot_yh_sq += tl.sum(y_hat * y_hat)
            tot_y_yh += tl.sum(y * y_hat)
            tot_err_sq += tl.sum(diff * diff)
        if tot_y_sq > 1e-12:
            delta_b = tl.minimum(tl.maximum(tot_err_sq / tot_y_sq, 0.0), 0.5)
            one_m_d = tl.maximum(1.0 - delta_b, 1e-3)
            rho_v = tl.sum(sum_y * sum_y) / tot_y_sq
            sum_eta = sum_yh - one_m_d * sum_y
            tot_eta_sq = tl.maximum(
                tot_yh_sq - 2.0 * one_m_d * tot_y_yh + one_m_d * one_m_d * tot_y_sq,
                1e-12,
            )
            rho_eta = tl.sum(sum_eta * sum_eta) / tot_eta_sq
            c_star = 1.0 / tl.maximum(
                one_m_d + delta_b * (rho_eta / tl.maximum(rho_v, 1.0)), 1e-3
            )
            c_star = tl.minimum(tl.maximum(c_star, 1.0), 1.0 / one_m_d)
            c_star = tl.where(rho_v > 1.0, c_star, 1.0)
            offs_all = tl.arange(0, SUB_BLK)
            raw_i16 = tl.load(
                (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16)) + offs_all
            )
            sc_old, g_old = _decode_sc_gate_i16(raw_i16)
            tl.store(
                (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16)) + offs_all,
                _pack_sc_gate_i16(sc_old * c_star, (g_old > 0.0).to(tl.uint8)),
            )

    @triton.jit
    def _manifold_store_fused_subblock_kernel(
        k_rot_ptr,
        v_rot_ptr,
        kv_sub_ptr,
        sub_ids_ptr,
        tok_starts_ptr,
        sink_mask_ptr,
        cb_k_ptr,
        thr_k_ptr,
        cb_v_ptr,
        thr_v_ptr,
        cb_v_unpack_ptr,
        num_kv_blks,
        stride_kn,
        stride_kh,
        stride_vn,
        stride_vh,
        stride_cb,
        stride_cs,
        stride_ch,
        N_SUB: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        V_USE_PROJ_EXACT: tl.constexpr,
        HAS_SINK_MASK: tl.constexpr,
        IS_S4D_K: tl.constexpr = False,
        IS_S4D_V: tl.constexpr = False,
        V_USE_COHERENCE: tl.constexpr = False,
    ):
        K_PACK: tl.constexpr = (HEAD_DIM * K_BITS) // 8
        V_PACK: tl.constexpr = (HEAD_DIM * V_BITS) // 8
        V_OFF: tl.constexpr = SUB_BLK * K_PACK
        KSC_OFF: tl.constexpr = V_OFF + SUB_BLK * V_PACK
        VSC_OFF: tl.constexpr = KSC_OFF + SUB_BLK * 2
        KMU_OFF: tl.constexpr = VSC_OFF + SUB_BLK * 2
        VMU_OFF: tl.constexpr = KMU_OFF + HEAD_DIM * 2
        pid_m, pid_h = tl.program_id(0), tl.program_id(1)
        sub_id = tl.load(sub_ids_ptr + pid_m).to(tl.int64)
        tok_start = tl.load(tok_starts_ptr + pid_m).to(tl.int64)
        if sub_id < 0:
            return
        blk = sub_id // N_SUB
        if blk >= num_kv_blks:
            return
        sub_base = (
            kv_sub_ptr
            + blk * stride_cb
            + (sub_id - blk * N_SUB) * stride_cs
            + pid_h * stride_ch
        )
        k_mu_f16, v_mu_f16 = _dc_compute_mu_contig(
            k_rot_ptr,
            v_rot_ptr,
            sink_mask_ptr,
            sub_base,
            tok_start,
            stride_kn,
            stride_kh,
            stride_vn,
            stride_vh,
            pid_h,
            KMU_OFF,
            VMU_OFF,
            SUB_BLK,
            HEAD_DIM,
            HAS_SINK_MASK,
        )
        _fused_store_side(
            k_rot_ptr,
            stride_kn,
            stride_kh,
            tok_start,
            pid_h,
            sub_base,
            k_mu_f16,
            cb_k_ptr,
            thr_k_ptr,
            0,
            KSC_OFF,
            SUB_BLK,
            HEAD_DIM,
            K_BITS,
            True,
            IS_S4D=IS_S4D_K,
        )
        _fused_store_side(
            v_rot_ptr,
            stride_vn,
            stride_vh,
            tok_start,
            pid_h,
            sub_base,
            v_mu_f16,
            cb_v_ptr,
            thr_v_ptr,
            V_OFF,
            VSC_OFF,
            SUB_BLK,
            HEAD_DIM,
            V_BITS,
            V_USE_PROJ_EXACT,
            IS_S4D=IS_S4D_V,
        )
        if V_USE_COHERENCE:
            tl.debug_barrier()
            _apply_online_v_coherence_subblock(
                v_rot_ptr,
                sink_mask_ptr,
                tok_start,
                stride_vn,
                stride_vh,
                pid_h,
                sub_base,
                v_mu_f16,
                cb_v_unpack_ptr,
                V_OFF,
                VSC_OFF,
                SUB_BLK,
                HEAD_DIM,
                V_BITS,
                IS_S4D_V,
                HAS_SINK_MASK=HAS_SINK_MASK,
            )

    @triton.jit
    def _quant_pack_1d_anchor(
        x_ptr,
        row_off,
        mu_ptr,
        anc_ok,
        sub_base,
        off_t,
        cb_ptr,
        thr_ptr,
        CODES_OFF: tl.constexpr,
        SC_OFF: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        USE_PROJ_EXACT: tl.constexpr,
        IS_S4D: tl.constexpr = False,
    ):
        """Fused anchor-DC residual + gate decision + quantize + bit-pack for 1 token."""
        PACK2: tl.constexpr = HEAD_DIM // 4
        if BITS == 2 and IS_S4D:
            op = tl.arange(0, PACK2)
            am = (op < PACK2) & anc_ok
            x0 = _sanitize_f32(tl.load(x_ptr + row_off + op * 4 + 0).to(tl.float32))
            x1 = _sanitize_f32(tl.load(x_ptr + row_off + op * 4 + 1).to(tl.float32))
            x2 = _sanitize_f32(tl.load(x_ptr + row_off + op * 4 + 2).to(tl.float32))
            x3 = _sanitize_f32(tl.load(x_ptr + row_off + op * 4 + 3).to(tl.float32))
            m0 = tl.load(mu_ptr + op * 4 + 0, mask=am, other=0.0).to(tl.float32)
            m1 = tl.load(mu_ptr + op * 4 + 1, mask=am, other=0.0).to(tl.float32)
            m2 = tl.load(mu_ptr + op * 4 + 2, mask=am, other=0.0).to(tl.float32)
            m3 = tl.load(mu_ptr + op * 4 + 3, mask=am, other=0.0).to(tl.float32)
            d0, d1, d2, d3 = x0 - m0, x1 - m1, x2 - m2, x3 - m3
            x_sq = tl.sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3, axis=0)
            d_sq = tl.sum(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3, axis=0)
            g = d_sq < x_sq
            u0 = tl.where(g, d0, x0)
            u1 = tl.where(g, d1, x1)
            u2 = tl.where(g, d2, x2)
            u3 = tl.where(g, d3, x3)
            u_sq = tl.where(g, d_sq, x_sq)
            inv_rms = 1.0 / tl.maximum(tl.sqrt(u_sq / HEAD_DIM), 1e-12)
            packed_b, num, den = _s4d_quant_4_best(
                u0, u1, u2, u3, inv_rms, cb_ptr, 0
            )
            tl.store(sub_base + CODES_OFF + off_t * PACK2 + op, packed_b)
            sc = (
                tl.where(num > 1e-12, u_sq / (num + 1e-12), 0.0)
                if USE_PROJ_EXACT
                else tl.maximum(num, 0.0) / den
            )
            tl.store(
                (sub_base + SC_OFF + off_t * 2).to(tl.pointer_type(tl.int16)),
                _pack_sc_gate_i16(sc, g.to(tl.uint8)),
            )
        elif BITS == 3:
            N_GRP8: tl.constexpr = HEAD_DIM // 8
            PACK3: tl.constexpr = (HEAD_DIM * 3) // 8
            op = tl.arange(0, N_GRP8)
            am = (op < N_GRP8) & anc_ok
            x0 = _sanitize_f32(tl.load(x_ptr + row_off + op * 8 + 0).to(tl.float32))
            x1 = _sanitize_f32(tl.load(x_ptr + row_off + op * 8 + 1).to(tl.float32))
            x2 = _sanitize_f32(tl.load(x_ptr + row_off + op * 8 + 2).to(tl.float32))
            x3 = _sanitize_f32(tl.load(x_ptr + row_off + op * 8 + 3).to(tl.float32))
            x4 = _sanitize_f32(tl.load(x_ptr + row_off + op * 8 + 4).to(tl.float32))
            x5 = _sanitize_f32(tl.load(x_ptr + row_off + op * 8 + 5).to(tl.float32))
            x6 = _sanitize_f32(tl.load(x_ptr + row_off + op * 8 + 6).to(tl.float32))
            x7 = _sanitize_f32(tl.load(x_ptr + row_off + op * 8 + 7).to(tl.float32))
            m0 = tl.load(mu_ptr + op * 8 + 0, mask=am, other=0.0).to(tl.float32)
            m1 = tl.load(mu_ptr + op * 8 + 1, mask=am, other=0.0).to(tl.float32)
            m2 = tl.load(mu_ptr + op * 8 + 2, mask=am, other=0.0).to(tl.float32)
            m3 = tl.load(mu_ptr + op * 8 + 3, mask=am, other=0.0).to(tl.float32)
            m4 = tl.load(mu_ptr + op * 8 + 4, mask=am, other=0.0).to(tl.float32)
            m5 = tl.load(mu_ptr + op * 8 + 5, mask=am, other=0.0).to(tl.float32)
            m6 = tl.load(mu_ptr + op * 8 + 6, mask=am, other=0.0).to(tl.float32)
            m7 = tl.load(mu_ptr + op * 8 + 7, mask=am, other=0.0).to(tl.float32)
            d0, d1, d2, d3 = x0 - m0, x1 - m1, x2 - m2, x3 - m3
            d4, d5, d6, d7 = x4 - m4, x5 - m5, x6 - m6, x7 - m7
            x_sq = tl.sum(
                x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3
                + x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7,
                axis=0,
            )
            d_sq = tl.sum(
                d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
                + d4 * d4 + d5 * d5 + d6 * d6 + d7 * d7,
                axis=0,
            )
            g = d_sq < x_sq
            u0, u1 = tl.where(g, d0, x0), tl.where(g, d1, x1)
            u2, u3 = tl.where(g, d2, x2), tl.where(g, d3, x3)
            u4, u5 = tl.where(g, d4, x4), tl.where(g, d5, x5)
            u6, u7 = tl.where(g, d6, x6), tl.where(g, d7, x7)
            u_sq = tl.where(g, d_sq, x_sq)
            inv_rms = 1.0 / tl.maximum(tl.sqrt(u_sq / HEAD_DIM), 1e-12)
            q0 = _bsearch_3b(u0 * inv_rms, thr_ptr).to(tl.uint32)
            q1 = _bsearch_3b(u1 * inv_rms, thr_ptr).to(tl.uint32)
            q2 = _bsearch_3b(u2 * inv_rms, thr_ptr).to(tl.uint32)
            q3 = _bsearch_3b(u3 * inv_rms, thr_ptr).to(tl.uint32)
            q4 = _bsearch_3b(u4 * inv_rms, thr_ptr).to(tl.uint32)
            q5 = _bsearch_3b(u5 * inv_rms, thr_ptr).to(tl.uint32)
            q6 = _bsearch_3b(u6 * inv_rms, thr_ptr).to(tl.uint32)
            q7 = _bsearch_3b(u7 * inv_rms, thr_ptr).to(tl.uint32)
            qv0, qv1 = tl.load(cb_ptr + q0), tl.load(cb_ptr + q1)
            qv2, qv3 = tl.load(cb_ptr + q2), tl.load(cb_ptr + q3)
            qv4, qv5 = tl.load(cb_ptr + q4), tl.load(cb_ptr + q5)
            qv6, qv7 = tl.load(cb_ptr + q6), tl.load(cb_ptr + q7)
            b0 = (q0 | (q1 << 3) | ((q2 & 3) << 6)).to(tl.uint8)
            b1 = ((q2 >> 2) | (q3 << 1) | (q4 << 4) | ((q5 & 1) << 7)).to(tl.uint8)
            b2 = ((q5 >> 1) | (q6 << 2) | (q7 << 5)).to(tl.uint8)
            dst3 = sub_base + CODES_OFF + off_t * PACK3
            tl.store(dst3 + op * 3 + 0, b0)
            tl.store(dst3 + op * 3 + 1, b1)
            tl.store(dst3 + op * 3 + 2, b2)
            num = tl.sum(
                u0 * qv0 + u1 * qv1 + u2 * qv2 + u3 * qv3
                + u4 * qv4 + u5 * qv5 + u6 * qv6 + u7 * qv7,
                axis=0,
            )
            sc = (
                tl.where(num > 1e-12, u_sq / (num + 1e-12), 0.0)
                if USE_PROJ_EXACT
                else tl.maximum(num, 0.0)
                / (
                    tl.sum(
                        qv0 * qv0 + qv1 * qv1 + qv2 * qv2 + qv3 * qv3
                        + qv4 * qv4 + qv5 * qv5 + qv6 * qv6 + qv7 * qv7,
                        axis=0,
                    )
                    + 1e-12
                )
            )
            tl.store(
                (sub_base + SC_OFF + off_t * 2).to(tl.pointer_type(tl.int16)),
                _pack_sc_gate_i16(sc, g.to(tl.uint8)),
            )
        else:
            offs_d = tl.arange(0, HEAD_DIM)
            am = (offs_d < HEAD_DIM) & anc_ok
            x = _sanitize_f32(tl.load(x_ptr + row_off + offs_d).to(tl.float32))
            mu = tl.load(mu_ptr + offs_d, mask=am, other=0.0).to(tl.float32)
            d = x - mu
            x_sq = tl.sum(x * x, axis=0)
            d_sq = tl.sum(d * d, axis=0)
            g = d_sq < x_sq
            u = tl.where(g, d, x)
            u_sq = tl.where(g, d_sq, x_sq)
            inv_rms = 1.0 / tl.maximum(tl.sqrt(u_sq / HEAD_DIM), 1e-12)
            if BITS == 2:
                t0, t1, t2 = (
                    tl.load(thr_ptr + 0),
                    tl.load(thr_ptr + 1),
                    tl.load(thr_ptr + 2),
                )
                c0, c1, c2, c3 = (
                    tl.load(cb_ptr + 0),
                    tl.load(cb_ptr + 1),
                    tl.load(cb_ptr + 2),
                    tl.load(cb_ptr + 3),
                )
                q, qv = _q2b_elem(u, inv_rms, t0, t1, t2, c0, c1, c2, c3)
                tl.store(
                    sub_base + CODES_OFF + off_t * PACK2 + tl.arange(0, PACK2),
                    _pack_u8_1d(q, PACK2, 2),
                )
            elif BITS == 4:
                q = _bsearch_4b(u * inv_rms, thr_ptr).to(tl.uint32)
                qv = tl.load(cb_ptr + q)
                PACK4: tl.constexpr = HEAD_DIM // 2
                tl.store(
                    sub_base + CODES_OFF + off_t * PACK4 + tl.arange(0, PACK4),
                    _pack_u8_1d(q, PACK4, 4),
                )
            else:
                s = (u < 0.0).to(tl.uint32)
                m = _bsearch_4b(tl.abs(u) * inv_rms, thr_ptr).to(tl.uint32)
                qv_abs = tl.load(cb_ptr + m)
                qv = tl.where(s != 0, -qv_abs, qv_abs)
                HALF_D: tl.constexpr = HEAD_DIM // 2
                N_GRP: tl.constexpr = HEAD_DIM // 8
                PACK5: tl.constexpr = (HEAD_DIM * 5) // 8
                dst = sub_base + CODES_OFF + off_t * PACK5
                tl.store(dst + tl.arange(0, HALF_D), _pack_u8_1d(m, HALF_D, 4))
                tl.store(dst + HALF_D + tl.arange(0, N_GRP), _pack_u8_1d(s, N_GRP, 1))
            num = tl.sum(u * qv, axis=0)
            sc = (
                tl.where(num > 1e-12, u_sq / (num + 1e-12), 0.0)
                if USE_PROJ_EXACT
                else tl.maximum(num, 0.0) / (tl.sum(qv * qv, axis=0) + 1e-12)
            )
            tl.store(
                (sub_base + SC_OFF + off_t * 2).to(tl.pointer_type(tl.int16)),
                _pack_sc_gate_i16(sc, g.to(tl.uint8)),
            )

    @triton.jit
    def _write_exact_sink_inline(
        k_rot_ptr,
        v_rot_ptr,
        pid_n,
        pid_h,
        stride_kn,
        stride_kh,
        stride_vn,
        stride_vh,
        block_table_ptr,
        req_idx,
        stride_btb,
        max_bt_cols,
        blk_to_sink_ptr,
        sink_k_ptr,
        sink_v_ptr,
        b2s_len,
        n_sink_slots,
        stride_sks,
        stride_skt,
        stride_skh,
        pos,
        seq_len,
        HEAD_DIM: tl.constexpr,
    ):
        if (pos >= 0) and (pos < 4) and (max_bt_cols > 0):
            blk0 = tl.load(block_table_ptr + req_idx * stride_btb).to(tl.int64)
            if (blk0 >= 0) and (blk0 < b2s_len):
                s_slot = tl.load(blk_to_sink_ptr + blk0).to(tl.int64)
                if (s_slot >= 0) and (s_slot < n_sink_slots):
                    offs_d = tl.arange(0, HEAD_DIM)
                    kv = tl.load(
                        k_rot_ptr + pid_n * stride_kn + pid_h * stride_kh + offs_d
                    ).to(tl.float32)
                    vv = tl.load(
                        v_rot_ptr + pid_n * stride_vn + pid_h * stride_vh + offs_d
                    ).to(tl.float32)
                    kv = tl.where((kv == kv) & (tl.abs(kv) < 1e38), kv, 0.0)
                    vv = tl.where((vv == vv) & (tl.abs(vv) < 1e38), vv, 0.0)
                    sk_base = s_slot * stride_sks + pid_h * stride_skh
                    tl.store(
                        sink_k_ptr + sk_base + pos * stride_skt + offs_d,
                        _cast_out_clamped(kv, sink_k_ptr.dtype.element_ty),
                    )
                    tl.store(
                        sink_v_ptr + sk_base + pos * stride_skt + offs_d,
                        _cast_out_clamped(vv, sink_v_ptr.dtype.element_ty),
                    )
                    # On pos == 0 (new request on recycled blk0), zero stale sink slots
                    # st in {1, 2, 3} beyond current seq_len (race-free for Q_LEN >= 1).
                    if pos == 0:
                        zk = tl.zeros((HEAD_DIM,), dtype=sink_k_ptr.dtype.element_ty)
                        zv = tl.zeros((HEAD_DIM,), dtype=sink_v_ptr.dtype.element_ty)
                        for st_z in tl.static_range(1, 4):
                            if st_z >= seq_len:
                                tl.store(sink_k_ptr + sk_base + st_z * stride_skt + offs_d, zk)
                                tl.store(sink_v_ptr + sk_base + st_z * stride_skt + offs_d, zv)

    @triton.jit
    def _compute_anchor_page_dc_inline(
        kv_sub_ptr,
        anchor_dc_ptr,
        src_phys_blk,
        src_phys_anc,
        has_src_anc,
        dst_phys_blk,
        pid_h,
        cb_k_unpack_ptr,
        cb_v_unpack_ptr,
        stride_cb,
        stride_ch,
        stride_adb,
        stride_adh,
        stride_ads,
        skip4,
        CHECK_ZERO_DST: tl.constexpr,
        V_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        IS_S4D_K: tl.constexpr = False,
        IS_S4D_V: tl.constexpr = False,
        SKIP_SINKS_BLK0: tl.constexpr = True,
        V_OLS_INV: tl.constexpr = 1.0,
    ):
        offs_d = tl.arange(0, HEAD_DIM)
        dst_base = anchor_dc_ptr + dst_phys_blk * stride_adb + pid_h * stride_adh
        if CHECK_ZERO_DST:
            cur_kmu = tl.load(dst_base + offs_d).to(tl.float32)
            cur_vmu = tl.load(dst_base + stride_ads + offs_d).to(tl.float32)
            max_cur = tl.maximum(
                tl.max(tl.where(cur_kmu == cur_kmu, tl.abs(cur_kmu), 0.0), axis=0),
                tl.max(tl.where(cur_vmu == cur_vmu, tl.abs(cur_vmu), 0.0), axis=0),
            )
            if max_cur > 0.0:
                return

        sub_base = kv_sub_ptr + src_phys_blk * stride_cb + pid_h * stride_ch
        offs_t = tl.arange(0, BLOCK_SIZE)
        if SKIP_SINKS_BLK0 and (BLOCK_SIZE > 4):
            valid = tl.where(skip4, offs_t >= 4, offs_t >= 0)
        else:
            valid = offs_t >= 0

        if has_src_anc:
            src_adc = anchor_dc_ptr + src_phys_anc * stride_adb + pid_h * stride_adh
            src_kmu = tl.load(src_adc + offs_d).to(tl.float32)
            src_vmu = tl.load(src_adc + stride_ads + offs_d).to(tl.float32)
            src_kmu = tl.where(src_kmu == src_kmu, src_kmu, 0.0)
            src_vmu = tl.where(src_vmu == src_vmu, src_vmu, 0.0)
        else:
            src_kmu = tl.zeros((HEAD_DIM,), dtype=tl.float32)
            src_vmu = tl.zeros((HEAD_DIM,), dtype=tl.float32)

        k_sc, g_k = _decode_sc_gate_i16(
            tl.load(
                (sub_base + KSC_OFF).to(tl.pointer_type(tl.int16)) + offs_t,
                mask=valid,
                other=0,
            )
        )
        k_q = _unpack_codes_2d(
            sub_base,
            0,
            0,
            offs_t,
            valid,
            cb_k_unpack_ptr,
            HEAD_DIM,
            K_BITS,
            IS_S4D=IS_S4D_K,
        ).to(tl.float32)
        k_vals = tl.where(
            valid[:, None],
            k_q * k_sc[:, None] + tl.where(g_k[:, None] > 0.0, src_kmu[None, :], 0.0),
            0.0,
        )
        kn = tl.sqrt(tl.sum(k_vals * k_vals, axis=1))
        kn_fin = valid & (kn == kn) & (kn < 1e30)
        kn_fin_cnt = tl.sum(kn_fin.to(tl.float32), axis=0)
        kn_m1 = tl.sum(tl.where(kn_fin, kn, 0.0), axis=0) / tl.maximum(kn_fin_cnt, 1.0)
        in1 = kn_fin & (kn <= 2.0 * tl.maximum(kn_m1, 1e-6))
        kn_m2 = tl.sum(tl.where(in1, kn, 0.0), axis=0) / tl.maximum(
            tl.sum(in1.to(tl.float32), axis=0), 1.0
        )
        in2 = kn_fin & (kn <= 3.0 * tl.maximum(kn_m2, 1e-6))
        n_in = tl.sum(in2.to(tl.float32), axis=0)
        use_m = tl.where(n_in >= 1.0, in2, kn_fin)
        eff_denom = tl.maximum(tl.where(n_in >= 1.0, n_in, kn_fin_cnt), 1.0)
        k_mu = tl.sum(tl.where(use_m[:, None], k_vals, 0.0), axis=0) / eff_denom
        if not CHECK_ZERO_DST:
            src_k_sq = tl.sum(src_kmu * src_kmu, axis=0)
            diff_k_sq = tl.sum((k_mu - src_kmu) * (k_mu - src_kmu), axis=0)
            use_fresh_k = (~has_src_anc) | (src_k_sq <= 1e-12) | (diff_k_sq > 0.0625 * src_k_sq)
            k_mu = tl.where(use_fresh_k, k_mu, src_kmu)
        k_mu_f16 = tl.where(
            k_mu == k_mu, tl.minimum(tl.maximum(k_mu, -65504.0), 65504.0), 0.0
        ).to(anchor_dc_ptr.dtype.element_ty)

        v_sc, g_v = _decode_sc_gate_i16(
            tl.load(
                (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16)) + offs_t,
                mask=valid,
                other=0,
            )
        )
        v_q = _unpack_codes_2d(
            sub_base,
            V_OFF,
            0,
            offs_t,
            valid,
            cb_v_unpack_ptr,
            HEAD_DIM,
            V_BITS,
            IS_S4D=IS_S4D_V,
        ).to(tl.float32)
        v_vals = tl.where(
            valid[:, None],
            v_q * (v_sc * V_OLS_INV)[:, None]
            + tl.where(g_v[:, None] > 0.0, src_vmu[None, :], 0.0),
            0.0,
        )
        vn = tl.sqrt(tl.sum(v_vals * v_vals, axis=1))
        vn_fin = valid & (vn == vn) & (vn < 1e30)
        vn_fin_cnt = tl.sum(vn_fin.to(tl.float32), axis=0)
        vn_m1 = tl.sum(tl.where(vn_fin, vn, 0.0), axis=0) / tl.maximum(vn_fin_cnt, 1.0)
        vin1 = vn_fin & (vn <= 2.0 * tl.maximum(vn_m1, 1e-6))
        vn_m2 = tl.sum(tl.where(vin1, vn, 0.0), axis=0) / tl.maximum(
            tl.sum(vin1.to(tl.float32), axis=0), 1.0
        )
        vin2 = vn_fin & (vn <= 3.0 * tl.maximum(vn_m2, 1e-6))
        n_vin = tl.sum(vin2.to(tl.float32), axis=0)
        use_vm = tl.where(n_vin >= 1.0, vin2, vn_fin)
        eff_v_denom = tl.maximum(tl.where(n_vin >= 1.0, n_vin, vn_fin_cnt), 1.0)
        v_mu = tl.sum(tl.where(use_vm[:, None], v_vals, 0.0), axis=0) / eff_v_denom
        if not CHECK_ZERO_DST:
            src_v_sq = tl.sum(src_vmu * src_vmu, axis=0)
            diff_v_sq = tl.sum((v_mu - src_vmu) * (v_mu - src_vmu), axis=0)
            use_fresh_v = (~has_src_anc) | (src_v_sq <= 1e-12) | (diff_v_sq > 0.0625 * src_v_sq)
            v_mu = tl.where(use_fresh_v, v_mu, src_vmu)
        v_mu_f16 = tl.where(
            v_mu == v_mu, tl.minimum(tl.maximum(v_mu, -65504.0), 65504.0), 0.0
        ).to(anchor_dc_ptr.dtype.element_ty)

        tl.store(dst_base + offs_d, k_mu_f16)
        tl.store(dst_base + stride_ads + offs_d, v_mu_f16)

    @triton.jit
    def _manifold_anchor_store_planar_kernel(
        k_rot_ptr,
        v_rot_ptr,
        kv_sub_ptr,
        slot_mapping_ptr,
        block_table_ptr,
        seq_lens_ptr,
        phys_ancs_ptr,
        anchor_dc_ptr,
        cb_k_ptr,
        thr_k_ptr,
        cb_v_ptr,
        thr_v_ptr,
        blk_to_sink_ptr,
        sink_k_ptr,
        sink_v_ptr,
        cb_k_unpack_ptr,
        cb_v_unpack_ptr,
        num_kv_blks,
        num_adc_blks,
        max_bt_cols,
        num_reqs,
        b2s_len,
        n_sink_slots,
        stride_kn,
        stride_kh,
        stride_vn,
        stride_vh,
        stride_cb,
        stride_cs,
        stride_ch,
        stride_btb,
        stride_adb,
        stride_adh,
        stride_ads,
        stride_sks,
        stride_skt,
        stride_skh,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        V_USE_PROJ_EXACT: tl.constexpr,
        IS_S4D_K: tl.constexpr = False,
        IS_S4D_V: tl.constexpr = False,
        Q_LEN: tl.constexpr = 1,
        ANCHOR_MACRO_MASK: tl.constexpr = 3,
        USE_PHYS_ANCS: tl.constexpr = False,
        ANCHOR_MODE: tl.constexpr = 0,
        IS_SWA: tl.constexpr = False,
        HAS_EXACT_SINKS: tl.constexpr = False,
        FUSE_FINALIZE_DC: tl.constexpr = False,
        SKIP_SINKS_BLK0: tl.constexpr = True,
        FRESH_CAUSAL_DC: tl.constexpr = False,
        V_OLS_INV: tl.constexpr = 1.0,
    ):
        """Pure-GPU P=16 Anchor-Page store kernel (zero host syncs, CUDA/XPU-graph safe).

        ANCHOR_MODE:
          0 = prefill / explicit `phys_ancs` (`phys_anc < 0` forces gate=0)
          1 = decode `q_len == 1` (fresh causal DC from predecessor page on anchor
              `blk_idx >= M, off_t == 0`; zeroes `anchor_dc_slab[phys_blk]` on
              `blk_idx == 0, off_t == 0`; followers read `anchor_dc_slab[phys_anc]`)
          2 = verify Phase 1 (`ANCHOR_ONLY`, or `blk_idx == first_blk` when `M == 1` SWA)
          3 = verify Phase 3 (`FOLLOWER_ONLY`, or `blk_idx > first_blk` when `M == 1`)
          4 = prefill chunk Phase 1 (`phys_anc < 0` only, gate=0)
          5 = prefill chunk Phase 3 (`phys_anc >= 0` only, reading finalized DC)
        """
        K_PACK: tl.constexpr = (HEAD_DIM * K_BITS) // 8
        V_PACK: tl.constexpr = (HEAD_DIM * V_BITS) // 8
        V_OFF: tl.constexpr = BLOCK_SIZE * K_PACK
        KSC_OFF: tl.constexpr = V_OFF + BLOCK_SIZE * V_PACK
        VSC_OFF: tl.constexpr = KSC_OFF + BLOCK_SIZE * 2
        MACRO_PERIOD: tl.constexpr = ANCHOR_MACRO_MASK + 1
        pid_n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        z64 = tl.zeros((), dtype=tl.int64)
        num_kv_blks_i64 = z64 + num_kv_blks
        num_adc_blks_i64 = z64 + num_adc_blks
        slot = tl.load(slot_mapping_ptr + pid_n).to(tl.int64)
        if (slot < 0) or (slot >= num_kv_blks_i64 * BLOCK_SIZE):
            return
        phys_blk = slot // BLOCK_SIZE
        off_t = slot - phys_blk * BLOCK_SIZE
        is_anchor = tl.zeros((), dtype=tl.int1)
        blk_idx = z64
        if USE_PHYS_ANCS:
            phys_anc = tl.load(phys_ancs_ptr + pid_n).to(tl.int64)
            if ANCHOR_MODE == 4:
                if phys_anc >= 0:
                    return
            elif ANCHOR_MODE == 5:
                if phys_anc < 0:
                    return
        else:
            req_idx = pid_n // Q_LEN
            if req_idx >= num_reqs:
                return
            q_idx = pid_n - req_idx * Q_LEN
            seq_len = tl.load(seq_lens_ptr + req_idx).to(tl.int64)
            if seq_len <= 0:
                return
            pos = seq_len - Q_LEN + q_idx
            if pos < 0:
                return
            blk_idx = pos // BLOCK_SIZE
            first_blk = tl.maximum(z64, seq_len - Q_LEN) // BLOCK_SIZE
            is_anchor = (blk_idx & ANCHOR_MACRO_MASK) == 0
            blk0_anc = tl.load(
                block_table_ptr + req_idx * stride_btb,
                mask=(max_bt_cols > 0),
                other=-1,
            ).to(tl.int64)
            if ANCHOR_MODE == 2:
                if ANCHOR_MACRO_MASK == 0:
                    if blk_idx != first_blk:
                        return
                elif not is_anchor:
                    return
                in_new_anc = off_t <= q_idx
                slot_off0_safe = tl.where(in_new_anc & (off_t > 0), pid_n - off_t, pid_n)
                slot_off0 = tl.load(slot_mapping_ptr + slot_off0_safe).to(tl.int64)
                off0_valid = (off_t == 0) | (
                    (slot_off0 == (slot - off_t))
                    & (slot_off0 >= 0)
                    & (slot_off0 < num_kv_blks_i64 * BLOCK_SIZE)
                )
                need_prev = in_new_anc & off0_valid & (blk_idx >= MACRO_PERIOD)
                prev_anc_lp = tl.maximum(blk_idx - MACRO_PERIOD, z64)
                prev_lp_ok = need_prev & (prev_anc_lp < max_bt_cols)
                prev_lp_safe = tl.where(prev_lp_ok, prev_anc_lp, z64)
                prev_phys_anc = tl.load(
                    block_table_ptr + req_idx * stride_btb + prev_lp_safe,
                    mask=prev_lp_ok,
                    other=-1,
                ).to(tl.int64)
                is_null_prev_anc = ((prev_phys_anc == 0) & (blk0_anc == 0) & (prev_anc_lp > 0)) | (
                    IS_SWA & (prev_phys_anc == 0)
                )
                prev_anc_valid = (
                    prev_lp_ok
                    & (prev_phys_anc >= 0)
                    & (prev_phys_anc < num_adc_blks_i64)
                    & (~is_null_prev_anc)
                )
                if (off_t == 0) and (phys_blk < num_adc_blks_i64):
                    is_self_anc = prev_anc_valid & (prev_phys_anc == phys_blk)
                    if not is_self_anc:
                        offs_dz = tl.arange(0, HEAD_DIM)
                        prev_safe = tl.where(prev_anc_valid, prev_phys_anc, z64)
                        prev_base = (
                            anchor_dc_ptr
                            + prev_safe * stride_adb
                            + pid_h * stride_adh
                        )
                        pm = (offs_dz < HEAD_DIM) & prev_anc_valid
                        km_cp = tl.load(
                            prev_base + offs_dz, mask=pm, other=0.0
                        ).to(anchor_dc_ptr.dtype.element_ty)
                        vm_cp = tl.load(
                            prev_base + stride_ads + offs_dz, mask=pm, other=0.0
                        ).to(anchor_dc_ptr.dtype.element_ty)
                        adc_z = (
                            anchor_dc_ptr
                            + phys_blk * stride_adb
                            + pid_h * stride_adh
                        )
                        tl.store(adc_z + offs_dz, km_cp)
                        tl.store(adc_z + stride_ads + offs_dz, vm_cp)
                phys_anc = tl.where(
                    in_new_anc,
                    tl.where(off0_valid & prev_anc_valid, prev_phys_anc, -1),
                    phys_blk,
                )
            elif ANCHOR_MODE == 3:
                if ANCHOR_MACRO_MASK == 0:
                    if blk_idx <= first_blk:
                        return
                    in_new_anc = off_t <= q_idx
                    slot_off0_safe = tl.where(in_new_anc & (off_t > 0), pid_n - off_t, pid_n)
                    slot_off0 = tl.load(slot_mapping_ptr + slot_off0_safe).to(tl.int64)
                    off0_valid = (off_t == 0) | (
                        (slot_off0 == (slot - off_t))
                        & (slot_off0 >= 0)
                        & (slot_off0 < num_kv_blks_i64 * BLOCK_SIZE)
                    )
                    need_prev = in_new_anc & off0_valid & (blk_idx >= MACRO_PERIOD)
                    prev_anc_lp = tl.maximum(blk_idx - MACRO_PERIOD, z64)
                    prev_lp_ok = need_prev & (prev_anc_lp < max_bt_cols)
                    prev_lp_safe = tl.where(prev_lp_ok, prev_anc_lp, z64)
                    prev_phys_anc = tl.load(
                        block_table_ptr + req_idx * stride_btb + prev_lp_safe,
                        mask=prev_lp_ok,
                        other=-1,
                    ).to(tl.int64)
                    is_null_prev_anc = (
                        (prev_phys_anc == 0) & (blk0_anc == 0) & (prev_anc_lp > 0)
                    ) | (IS_SWA & (prev_phys_anc == 0))
                    prev_anc_valid = (
                        prev_lp_ok
                        & (prev_phys_anc >= 0)
                        & (prev_phys_anc < num_adc_blks_i64)
                        & (~is_null_prev_anc)
                    )
                    if (off_t == 0) and (phys_blk < num_adc_blks_i64):
                        is_self_anc = prev_anc_valid & (prev_phys_anc == phys_blk)
                        if not is_self_anc:
                            offs_dz = tl.arange(0, HEAD_DIM)
                            prev_safe = tl.where(prev_anc_valid, prev_phys_anc, z64)
                            prev_base = (
                                anchor_dc_ptr
                                + prev_safe * stride_adb
                                + pid_h * stride_adh
                            )
                            pm = (offs_dz < HEAD_DIM) & prev_anc_valid
                            km_cp = tl.load(
                                prev_base + offs_dz, mask=pm, other=0.0
                            ).to(anchor_dc_ptr.dtype.element_ty)
                            vm_cp = tl.load(
                                prev_base + stride_ads + offs_dz, mask=pm, other=0.0
                            ).to(anchor_dc_ptr.dtype.element_ty)
                            adc_z = (
                                anchor_dc_ptr
                                + phys_blk * stride_adb
                                + pid_h * stride_adh
                            )
                            tl.store(adc_z + offs_dz, km_cp)
                            tl.store(adc_z + stride_ads + offs_dz, vm_cp)
                    phys_anc = tl.where(
                        in_new_anc,
                        tl.where(off0_valid & prev_anc_valid, prev_phys_anc, -1),
                        phys_blk,
                    )
                else:
                    if is_anchor:
                        return
                    anc_lp_raw = blk_idx & (~ANCHOR_MACRO_MASK)
                    anc_lp_ok = (anc_lp_raw >= 0) & (anc_lp_raw < max_bt_cols)
                    anc_lp_safe = tl.where(anc_lp_ok, anc_lp_raw, z64)
                    cand_anc = tl.load(
                        block_table_ptr + req_idx * stride_btb + anc_lp_safe,
                        mask=anc_lp_ok,
                        other=-1,
                    ).to(tl.int64)
                    is_null_anc = (
                        (cand_anc == 0) & (blk0_anc == 0) & (anc_lp_raw > 0)
                    ) | (IS_SWA & (cand_anc == 0))
                    phys_anc = tl.where(anc_lp_ok & (~is_null_anc), cand_anc, -1)
            elif ANCHOR_MODE == 1:
                in_new_anc = off_t <= q_idx
                slot_off0_safe = tl.where(in_new_anc & (off_t > 0), pid_n - off_t, pid_n)
                slot_off0 = tl.load(slot_mapping_ptr + slot_off0_safe).to(tl.int64)
                off0_valid = (off_t == 0) | (
                    (slot_off0 == (slot - off_t))
                    & (slot_off0 >= 0)
                    & (slot_off0 < num_kv_blks_i64 * BLOCK_SIZE)
                )
                need_prev = is_anchor & in_new_anc & off0_valid & (blk_idx >= MACRO_PERIOD)
                prev_anc_lp = tl.maximum(blk_idx - MACRO_PERIOD, z64)
                prev_lp_ok = need_prev & (prev_anc_lp < max_bt_cols)
                prev_lp_safe = tl.where(prev_lp_ok, prev_anc_lp, z64)
                prev_phys_anc = tl.load(
                    block_table_ptr + req_idx * stride_btb + prev_lp_safe,
                    mask=prev_lp_ok,
                    other=-1,
                ).to(tl.int64)
                is_null_prev_anc = ((prev_phys_anc == 0) & (blk0_anc == 0) & (prev_anc_lp > 0)) | (
                    IS_SWA & (prev_phys_anc == 0)
                )
                prev_anc_valid = (
                    prev_lp_ok
                    & (prev_phys_anc >= 0)
                    & (prev_phys_anc < num_adc_blks_i64)
                    & (~is_null_prev_anc)
                )
                did_fresh_dc = tl.zeros((), dtype=tl.int1)
                if is_anchor and (off_t == 0) and (phys_blk < num_adc_blks_i64):
                    if FRESH_CAUSAL_DC and (Q_LEN == 1) and (blk_idx >= MACRO_PERIOD):
                        prev_pg_lp = blk_idx - 1
                        prev_pg_in_bt = (prev_pg_lp >= 0) & (prev_pg_lp < max_bt_cols)
                        prev_pg_safe = tl.where(prev_pg_in_bt, prev_pg_lp, z64)
                        prev_pg_phys = tl.load(
                            block_table_ptr + req_idx * stride_btb + prev_pg_safe,
                            mask=prev_pg_in_bt,
                            other=-1,
                        ).to(tl.int64)
                        is_null_pg = (
                            (prev_pg_phys == 0) & (blk0_anc == 0) & (prev_pg_lp > 0)
                        ) | (IS_SWA & (prev_pg_phys == 0))
                        prev_pg_ok = (
                            prev_pg_in_bt
                            & (prev_pg_phys >= 0)
                            & (prev_pg_phys < num_kv_blks_i64)
                            & (~is_null_pg)
                            & (prev_pg_phys != phys_blk)
                        )
                        if prev_pg_ok:
                            _compute_anchor_page_dc_inline(
                                kv_sub_ptr,
                                anchor_dc_ptr,
                                prev_pg_phys,
                                tl.where(prev_anc_valid, prev_phys_anc, z64),
                                prev_anc_valid,
                                phys_blk,
                                pid_h,
                                cb_k_unpack_ptr,
                                cb_v_unpack_ptr,
                                stride_cb,
                                stride_ch,
                                stride_adb,
                                stride_adh,
                                stride_ads,
                                prev_pg_lp == 0,
                                False,
                                V_OFF,
                                KSC_OFF,
                                VSC_OFF,
                                BLOCK_SIZE,
                                HEAD_DIM,
                                K_BITS,
                                V_BITS,
                                IS_S4D_K=IS_S4D_K,
                                IS_S4D_V=IS_S4D_V,
                                SKIP_SINKS_BLK0=SKIP_SINKS_BLK0,
                                V_OLS_INV=V_OLS_INV,
                            )
                            tl.debug_barrier()
                            did_fresh_dc = tl.full((), True, dtype=tl.int1)
                    if not did_fresh_dc:
                        is_self_anc = prev_anc_valid & (prev_phys_anc == phys_blk)
                        if not is_self_anc:
                            offs_dz = tl.arange(0, HEAD_DIM)
                            prev_safe = tl.where(prev_anc_valid, prev_phys_anc, z64)
                            prev_base = (
                                anchor_dc_ptr
                                + prev_safe * stride_adb
                                + pid_h * stride_adh
                            )
                            pm = (offs_dz < HEAD_DIM) & prev_anc_valid
                            km_cp = tl.load(
                                prev_base + offs_dz, mask=pm, other=0.0
                            ).to(anchor_dc_ptr.dtype.element_ty)
                            vm_cp = tl.load(
                                prev_base + stride_ads + offs_dz, mask=pm, other=0.0
                            ).to(anchor_dc_ptr.dtype.element_ty)
                            adc_z = (
                                anchor_dc_ptr
                                + phys_blk * stride_adb
                                + pid_h * stride_adh
                            )
                            tl.store(adc_z + offs_dz, km_cp)
                            tl.store(adc_z + stride_ads + offs_dz, vm_cp)
                anc_lp_raw = blk_idx & (~ANCHOR_MACRO_MASK)
                anc_lp_ok = (~is_anchor) & (anc_lp_raw >= 0) & (anc_lp_raw < max_bt_cols)
                anc_lp_safe = tl.where(anc_lp_ok, anc_lp_raw, z64)
                cand_fol = tl.load(
                    block_table_ptr + req_idx * stride_btb + anc_lp_safe,
                    mask=anc_lp_ok,
                    other=-1,
                ).to(tl.int64)
                is_null_fol = (
                    (cand_fol == 0) & (blk0_anc == 0) & (anc_lp_raw > 0)
                ) | (IS_SWA & (cand_fol == 0))
                fol_phys_anc = tl.where(anc_lp_ok & (~is_null_fol), cand_fol, -1)
                anc_self_or_prev = tl.where(
                    in_new_anc,
                    tl.where(
                        did_fresh_dc,
                        phys_blk,
                        tl.where(off0_valid & prev_anc_valid, prev_phys_anc, -1),
                    ),
                    phys_blk,
                )
                phys_anc = tl.where(is_anchor, anc_self_or_prev, fol_phys_anc)
            else:
                anc_lp_raw = blk_idx & (~ANCHOR_MACRO_MASK)
                anc_lp_ok = (anc_lp_raw >= 0) & (anc_lp_raw < max_bt_cols)
                anc_lp_safe = tl.where(anc_lp_ok, anc_lp_raw, z64)
                cand_anc = tl.load(
                    block_table_ptr + req_idx * stride_btb + anc_lp_safe,
                    mask=anc_lp_ok,
                    other=-1,
                ).to(tl.int64)
                is_null_anc = (
                    (cand_anc == 0) & (blk0_anc == 0) & (anc_lp_raw > 0)
                ) | (IS_SWA & (cand_anc == 0))
                phys_anc = tl.where(anc_lp_ok & (~is_null_anc), cand_anc, -1)
            if HAS_EXACT_SINKS:
                _write_exact_sink_inline(
                    k_rot_ptr,
                    v_rot_ptr,
                    pid_n,
                    pid_h,
                    stride_kn,
                    stride_kh,
                    stride_vn,
                    stride_vh,
                    block_table_ptr,
                    req_idx,
                    stride_btb,
                    max_bt_cols,
                    blk_to_sink_ptr,
                    sink_k_ptr,
                    sink_v_ptr,
                    b2s_len,
                    n_sink_slots,
                    stride_sks,
                    stride_skt,
                    stride_skh,
                    pos,
                    seq_len,
                    HEAD_DIM,
                )
        anc_ok = (phys_anc >= 0) & (phys_anc < num_adc_blks_i64)
        phys_anc_safe = tl.where(anc_ok, phys_anc, z64)
        adc_base = anchor_dc_ptr + phys_anc_safe * stride_adb + pid_h * stride_adh
        sub_base = kv_sub_ptr + phys_blk * stride_cb + pid_h * stride_ch
        _quant_pack_1d_anchor(
            k_rot_ptr,
            pid_n * stride_kn + pid_h * stride_kh,
            adc_base,
            anc_ok,
            sub_base,
            off_t,
            cb_k_ptr,
            thr_k_ptr,
            0,
            KSC_OFF,
            HEAD_DIM,
            K_BITS,
            True,
            IS_S4D=IS_S4D_K,
        )
        _quant_pack_1d_anchor(
            v_rot_ptr,
            pid_n * stride_vn + pid_h * stride_vh,
            adc_base + stride_ads,
            anc_ok,
            sub_base,
            off_t,
            cb_v_ptr,
            thr_v_ptr,
            V_OFF,
            VSC_OFF,
            HEAD_DIM,
            V_BITS,
            V_USE_PROJ_EXACT,
            IS_S4D=IS_S4D_V,
        )
        if FUSE_FINALIZE_DC and (not USE_PHYS_ANCS) and (Q_LEN == 1):  # noqa: SIM102
            if is_anchor and (off_t == (BLOCK_SIZE - 1)) and (phys_blk < num_adc_blks_i64):
                tl.debug_barrier()
                _compute_anchor_page_dc_inline(
                    kv_sub_ptr,
                    anchor_dc_ptr,
                    phys_blk,
                    z64,
                    False,
                    phys_blk,
                    pid_h,
                    cb_k_unpack_ptr,
                    cb_v_unpack_ptr,
                    stride_cb,
                    stride_ch,
                    stride_adb,
                    stride_adh,
                    stride_ads,
                    blk_idx == 0,
                    True,
                    V_OFF,
                    KSC_OFF,
                    VSC_OFF,
                    BLOCK_SIZE,
                    HEAD_DIM,
                    K_BITS,
                    V_BITS,
                    IS_S4D_K=IS_S4D_K,
                    IS_S4D_V=IS_S4D_V,
                    SKIP_SINKS_BLK0=SKIP_SINKS_BLK0,
                    V_OLS_INV=V_OLS_INV,
                )

    @triton.jit
    def _manifold_anchor_finalize_dc_kernel(
        kv_sub_ptr,
        slot_mapping_ptr,
        seq_lens_ptr,
        phys_list_ptr,
        skip4_list_ptr,
        anchor_dc_ptr,
        cb_k_unpack_ptr,
        cb_v_unpack_ptr,
        num_kv_blks,
        num_adc_blks,
        num_reqs,
        stride_cb,
        stride_ch,
        stride_adb,
        stride_adh,
        stride_ads,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        IS_S4D_K: tl.constexpr = False,
        IS_S4D_V: tl.constexpr = False,
        Q_LEN: tl.constexpr = 1,
        ANCHOR_MACRO_MASK: tl.constexpr = 3,
        SKIP_SINKS_BLK0: tl.constexpr = True,
        USE_PHYS_LIST: tl.constexpr = False,
        V_OLS_INV: tl.constexpr = 1.0,
    ):
        """Populate `anchor_dc_slab[phys_blk]` when an all-zero-DC anchor page
        reaches its final token (`off_t == BLOCK_SIZE - 1`).

        CRITICAL GUARD: checks `max_abs(anchor_dc_slab[phys_blk]) == 0.0` before
        writing. Only populates when currently all-zero (meaning all tokens `0..15`
        were encoded with `gate == 0`), so it NEVER overwrites an already-populated
        anchor DC (e.g. from partial-prefill exact DC or causal carry-forward).
        """
        K_PACK: tl.constexpr = (HEAD_DIM * K_BITS) // 8
        V_PACK: tl.constexpr = (HEAD_DIM * V_BITS) // 8
        V_OFF: tl.constexpr = BLOCK_SIZE * K_PACK
        KSC_OFF: tl.constexpr = V_OFF + BLOCK_SIZE * V_PACK
        VSC_OFF: tl.constexpr = KSC_OFF + BLOCK_SIZE * 2
        pid_n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        z64 = tl.zeros((), dtype=tl.int64)
        num_kv_blks_i64 = z64 + num_kv_blks
        num_adc_blks_i64 = z64 + num_adc_blks
        if USE_PHYS_LIST:
            phys_blk = tl.load(phys_list_ptr + pid_n).to(tl.int64)
            if (phys_blk < 0) or (phys_blk >= num_kv_blks_i64) or (phys_blk >= num_adc_blks_i64):
                return
            skip4 = (tl.load(skip4_list_ptr + pid_n).to(tl.int32) != 0) if (SKIP_SINKS_BLK0 and (BLOCK_SIZE > 4)) else False
        else:
            slot = tl.load(slot_mapping_ptr + pid_n).to(tl.int64)
            if (slot < 0) or (slot >= num_kv_blks_i64 * BLOCK_SIZE):
                return
            phys_blk = slot // BLOCK_SIZE
            off_t = slot - phys_blk * BLOCK_SIZE
            if (off_t != (BLOCK_SIZE - 1)) or (phys_blk >= num_adc_blks_i64):
                return
            req_idx = pid_n // Q_LEN
            if req_idx >= num_reqs:
                return
            q_idx = pid_n - req_idx * Q_LEN
            seq_len = tl.load(seq_lens_ptr + req_idx).to(tl.int64)
            if seq_len <= 0:
                return
            pos = seq_len - Q_LEN + q_idx
            if pos < 0:
                return
            blk_idx = pos // BLOCK_SIZE
            if ANCHOR_MACRO_MASK == 0 and (Q_LEN > 1):
                first_blk = tl.maximum(z64, seq_len - Q_LEN) // BLOCK_SIZE
                if blk_idx != first_blk:
                    return
            elif (blk_idx & ANCHOR_MACRO_MASK) != 0:
                return
            skip4 = (blk_idx == 0) if (SKIP_SINKS_BLK0 and (BLOCK_SIZE > 4)) else False

        _compute_anchor_page_dc_inline(
            kv_sub_ptr,
            anchor_dc_ptr,
            phys_blk,
            z64,
            False,
            phys_blk,
            pid_h,
            cb_k_unpack_ptr,
            cb_v_unpack_ptr,
            stride_cb,
            stride_ch,
            stride_adb,
            stride_adh,
            stride_ads,
            skip4,
            True,
            V_OFF,
            KSC_OFF,
            VSC_OFF,
            BLOCK_SIZE,
            HEAD_DIM,
            K_BITS,
            V_BITS,
            IS_S4D_K=IS_S4D_K,
            IS_S4D_V=IS_S4D_V,
            SKIP_SINKS_BLK0=SKIP_SINKS_BLK0,
            V_OLS_INV=V_OLS_INV,
        )

    @triton.jit
    def _manifold_update_existing_sinks_kernel(
        k_rot_ptr,
        v_rot_ptr,
        slot_mapping_ptr,
        block_table_ptr,
        seq_lens_ptr,
        blk_to_sink_ptr,
        sink_k_ptr,
        sink_v_ptr,
        num_reqs,
        max_bt_cols,
        b2s_len,
        n_sink_slots,
        stride_kn,
        stride_kh,
        stride_vn,
        stride_vh,
        stride_btb,
        stride_sks,
        stride_skt,
        stride_skh,
        Q_LEN: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """Drift-free pure-GPU update of existing exact BF16 sink slots for `pos < 4`.

        Never mutates `blk_to_sink` (preventing Python/GPU sink_map drift during CG replay).
        Exits immediately after 1 load whenever `pos >= 4`.
        """
        pid_n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        if max_bt_cols <= 0:
            return
        slot = tl.load(slot_mapping_ptr + pid_n).to(tl.int64)
        if slot < 0:
            return
        req_idx = pid_n // Q_LEN
        if req_idx >= num_reqs:
            return
        q_idx = pid_n - req_idx * Q_LEN
        seq_len = tl.load(seq_lens_ptr + req_idx).to(tl.int64)
        if seq_len <= 0:
            return
        pos = seq_len - Q_LEN + q_idx
        if (pos < 0) or (pos >= 4):
            return
        blk0 = tl.load(block_table_ptr + req_idx * stride_btb).to(tl.int64)
        if (blk0 < 0) or (blk0 >= b2s_len):
            return
        s_slot = tl.load(blk_to_sink_ptr + blk0).to(tl.int64)
        if (s_slot < 0) or (s_slot >= n_sink_slots):
            return
        offs_d = tl.arange(0, HEAD_DIM)
        kv = tl.load(k_rot_ptr + pid_n * stride_kn + pid_h * stride_kh + offs_d).to(tl.float32)
        vv = tl.load(v_rot_ptr + pid_n * stride_vn + pid_h * stride_vh + offs_d).to(tl.float32)
        kv = tl.where((kv == kv) & (tl.abs(kv) < 1e38), kv, 0.0)
        vv = tl.where((vv == vv) & (tl.abs(vv) < 1e38), vv, 0.0)
        sk_base = s_slot * stride_sks + pid_h * stride_skh
        tl.store(
            sink_k_ptr + sk_base + pos * stride_skt + offs_d,
            _cast_out_clamped(kv, sink_k_ptr.dtype.element_ty),
        )
        tl.store(
            sink_v_ptr + sk_base + pos * stride_skt + offs_d,
            _cast_out_clamped(vv, sink_v_ptr.dtype.element_ty),
        )
        if pos == 0:
            zk = tl.zeros((HEAD_DIM,), dtype=sink_k_ptr.dtype.element_ty)
            zv = tl.zeros((HEAD_DIM,), dtype=sink_v_ptr.dtype.element_ty)
            for st_z in tl.static_range(1, 4):
                if st_z >= seq_len:
                    tl.store(sink_k_ptr + sk_base + st_z * stride_skt + offs_d, zk)
                    tl.store(sink_v_ptr + sk_base + st_z * stride_skt + offs_d, zv)

    @triton.jit
    def _compute_subblock_dc_planar(
        src_sub_base,
        dst_sub_base,
        cb_k_unpack_ptr,
        cb_v_unpack_ptr,
        skip4,
        V_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        KMU_OFF: tl.constexpr,
        VMU_OFF: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        IS_S4D_K: tl.constexpr = False,
        IS_S4D_V: tl.constexpr = False,
        SKIP_SINKS_BLK0: tl.constexpr = True,
        CHECK_ZERO_DST: tl.constexpr = True,
        SRC_HAS_MU: tl.constexpr = False,
        V_OLS_INV: tl.constexpr = 1.0,
    ):
        offs_d = tl.arange(0, HEAD_DIM)
        if CHECK_ZERO_DST:
            cur_kmu = tl.load(
                (dst_sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d
            ).to(tl.float32)
            cur_vmu = tl.load(
                (dst_sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d
            ).to(tl.float32)
            max_cur = tl.maximum(
                tl.max(tl.where(cur_kmu == cur_kmu, tl.abs(cur_kmu), 0.0), axis=0),
                tl.max(tl.where(cur_vmu == cur_vmu, tl.abs(cur_vmu), 0.0), axis=0),
            )
            if max_cur > 0.0:
                return
        if SRC_HAS_MU:
            src_kmu = tl.load(
                (src_sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d
            ).to(tl.float32)
            src_vmu = tl.load(
                (src_sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d
            ).to(tl.float32)
            src_kmu = tl.where(src_kmu == src_kmu, src_kmu, 0.0)
            src_vmu = tl.where(src_vmu == src_vmu, src_vmu, 0.0)
        else:
            src_kmu = tl.zeros((HEAD_DIM,), dtype=tl.float32)
            src_vmu = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        if SKIP_SINKS_BLK0 and (SUB_BLK > 4):
            min_t = tl.where(skip4, 4, 0)
        else:
            min_t = 0
        TILE_T: tl.constexpr = (
            8
            if (HEAD_DIM >= 256 and SUB_BLK >= 8)
            else (16 if SUB_BLK >= 16 else SUB_BLK)
        )
        kn_sum1 = tl.zeros((), dtype=tl.float32)
        kn_cnt1 = tl.zeros((), dtype=tl.float32)
        vn_sum1 = tl.zeros((), dtype=tl.float32)
        vn_cnt1 = tl.zeros((), dtype=tl.float32)
        for tb in range(0, SUB_BLK, TILE_T):
            offs_t = tl.arange(0, TILE_T)
            sub_t = tb + offs_t
            valid = (sub_t >= min_t) & (sub_t < SUB_BLK)
            k_sc, g_k = _decode_sc_gate_i16(
                tl.load(
                    (src_sub_base + KSC_OFF).to(tl.pointer_type(tl.int16)) + sub_t,
                    mask=valid,
                    other=0,
                )
            )
            k_q = _unpack_codes_2d(
                src_sub_base,
                0,
                tb,
                offs_t,
                valid,
                cb_k_unpack_ptr,
                HEAD_DIM,
                K_BITS,
                IS_S4D=IS_S4D_K,
            ).to(tl.float32)
            kv_t = tl.where(
                valid[:, None],
                k_q * k_sc[:, None]
                + (tl.where(g_k[:, None] > 0.0, src_kmu[None, :], 0.0) if SRC_HAS_MU else 0.0),
                0.0,
            )
            kn_t = tl.sqrt(tl.sum(kv_t * kv_t, axis=1))
            fk_t = valid & (kn_t == kn_t) & (kn_t < 1e30)
            kn_sum1 += tl.sum(tl.where(fk_t, kn_t, 0.0), axis=0)
            kn_cnt1 += tl.sum(fk_t.to(tl.float32), axis=0)
            v_sc, g_v = _decode_sc_gate_i16(
                tl.load(
                    (src_sub_base + VSC_OFF).to(tl.pointer_type(tl.int16)) + sub_t,
                    mask=valid,
                    other=0,
                )
            )
            v_q = _unpack_codes_2d(
                src_sub_base,
                V_OFF,
                tb,
                offs_t,
                valid,
                cb_v_unpack_ptr,
                HEAD_DIM,
                V_BITS,
                IS_S4D=IS_S4D_V,
            ).to(tl.float32)
            vv_t = tl.where(
                valid[:, None],
                v_q * (v_sc * V_OLS_INV)[:, None]
                + (tl.where(g_v[:, None] > 0.0, src_vmu[None, :], 0.0) if SRC_HAS_MU else 0.0),
                0.0,
            )
            vn_t = tl.sqrt(tl.sum(vv_t * vv_t, axis=1))
            fv_t = valid & (vn_t == vn_t) & (vn_t < 1e30)
            vn_sum1 += tl.sum(tl.where(fv_t, vn_t, 0.0), axis=0)
            vn_cnt1 += tl.sum(fv_t.to(tl.float32), axis=0)
        thr_k1 = 2.0 * tl.maximum(kn_sum1 / tl.maximum(kn_cnt1, 1.0), 1e-6)
        thr_v1 = 2.0 * tl.maximum(vn_sum1 / tl.maximum(vn_cnt1, 1.0), 1e-6)
        kn_sum2 = tl.zeros((), dtype=tl.float32)
        kn_cnt2 = tl.zeros((), dtype=tl.float32)
        vn_sum2 = tl.zeros((), dtype=tl.float32)
        vn_cnt2 = tl.zeros((), dtype=tl.float32)
        for tb in range(0, SUB_BLK, TILE_T):
            offs_t = tl.arange(0, TILE_T)
            sub_t = tb + offs_t
            valid = (sub_t >= min_t) & (sub_t < SUB_BLK)
            k_sc, g_k = _decode_sc_gate_i16(
                tl.load(
                    (src_sub_base + KSC_OFF).to(tl.pointer_type(tl.int16)) + sub_t,
                    mask=valid,
                    other=0,
                )
            )
            k_q = _unpack_codes_2d(
                src_sub_base,
                0,
                tb,
                offs_t,
                valid,
                cb_k_unpack_ptr,
                HEAD_DIM,
                K_BITS,
                IS_S4D=IS_S4D_K,
            ).to(tl.float32)
            kv_t = tl.where(
                valid[:, None],
                k_q * k_sc[:, None]
                + (tl.where(g_k[:, None] > 0.0, src_kmu[None, :], 0.0) if SRC_HAS_MU else 0.0),
                0.0,
            )
            kn_t = tl.sqrt(tl.sum(kv_t * kv_t, axis=1))
            fk2 = valid & (kn_t == kn_t) & (kn_t <= thr_k1)
            kn_sum2 += tl.sum(tl.where(fk2, kn_t, 0.0), axis=0)
            kn_cnt2 += tl.sum(fk2.to(tl.float32), axis=0)
            v_sc, g_v = _decode_sc_gate_i16(
                tl.load(
                    (src_sub_base + VSC_OFF).to(tl.pointer_type(tl.int16)) + sub_t,
                    mask=valid,
                    other=0,
                )
            )
            v_q = _unpack_codes_2d(
                src_sub_base,
                V_OFF,
                tb,
                offs_t,
                valid,
                cb_v_unpack_ptr,
                HEAD_DIM,
                V_BITS,
                IS_S4D=IS_S4D_V,
            ).to(tl.float32)
            vv_t = tl.where(
                valid[:, None],
                v_q * (v_sc * V_OLS_INV)[:, None]
                + (tl.where(g_v[:, None] > 0.0, src_vmu[None, :], 0.0) if SRC_HAS_MU else 0.0),
                0.0,
            )
            vn_t = tl.sqrt(tl.sum(vv_t * vv_t, axis=1))
            fv2 = valid & (vn_t == vn_t) & (vn_t <= thr_v1)
            vn_sum2 += tl.sum(tl.where(fv2, vn_t, 0.0), axis=0)
            vn_cnt2 += tl.sum(fv2.to(tl.float32), axis=0)
        thr_k_fin = 3.0 * tl.maximum(
            tl.where(kn_cnt2 >= 1.0, kn_sum2 / tl.maximum(kn_cnt2, 1.0), kn_sum1 / tl.maximum(kn_cnt1, 1.0)),
            1e-6,
        )
        thr_v_fin = 3.0 * tl.maximum(
            tl.where(vn_cnt2 >= 1.0, vn_sum2 / tl.maximum(vn_cnt2, 1.0), vn_sum1 / tl.maximum(vn_cnt1, 1.0)),
            1e-6,
        )
        k_sum = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        v_sum = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        k_sum_all = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        v_sum_all = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        in_k_cnt = tl.zeros((), dtype=tl.float32)
        in_v_cnt = tl.zeros((), dtype=tl.float32)
        all_k_cnt = tl.zeros((), dtype=tl.float32)
        all_v_cnt = tl.zeros((), dtype=tl.float32)
        for tb in range(0, SUB_BLK, TILE_T):
            offs_t = tl.arange(0, TILE_T)
            sub_t = tb + offs_t
            valid = (sub_t >= min_t) & (sub_t < SUB_BLK)
            k_sc, g_k = _decode_sc_gate_i16(
                tl.load(
                    (src_sub_base + KSC_OFF).to(tl.pointer_type(tl.int16)) + sub_t,
                    mask=valid,
                    other=0,
                )
            )
            k_q = _unpack_codes_2d(
                src_sub_base,
                0,
                tb,
                offs_t,
                valid,
                cb_k_unpack_ptr,
                HEAD_DIM,
                K_BITS,
                IS_S4D=IS_S4D_K,
            ).to(tl.float32)
            kv_t = tl.where(
                valid[:, None],
                k_q * k_sc[:, None]
                + (tl.where(g_k[:, None] > 0.0, src_kmu[None, :], 0.0) if SRC_HAS_MU else 0.0),
                0.0,
            )
            kn_t = tl.sqrt(tl.sum(kv_t * kv_t, axis=1))
            fk_all = valid & (kn_t == kn_t) & (kn_t < 1e30)
            in_k = fk_all & (kn_t <= thr_k_fin)
            k_sum += tl.sum(tl.where(in_k[:, None], kv_t, 0.0), axis=0)
            k_sum_all += tl.sum(tl.where(fk_all[:, None], kv_t, 0.0), axis=0)
            in_k_cnt += tl.sum(in_k.to(tl.float32), axis=0)
            all_k_cnt += tl.sum(fk_all.to(tl.float32), axis=0)
            v_sc, g_v = _decode_sc_gate_i16(
                tl.load(
                    (src_sub_base + VSC_OFF).to(tl.pointer_type(tl.int16)) + sub_t,
                    mask=valid,
                    other=0,
                )
            )
            v_q = _unpack_codes_2d(
                src_sub_base,
                V_OFF,
                tb,
                offs_t,
                valid,
                cb_v_unpack_ptr,
                HEAD_DIM,
                V_BITS,
                IS_S4D=IS_S4D_V,
            ).to(tl.float32)
            vv_t = tl.where(
                valid[:, None],
                v_q * (v_sc * V_OLS_INV)[:, None]
                + (tl.where(g_v[:, None] > 0.0, src_vmu[None, :], 0.0) if SRC_HAS_MU else 0.0),
                0.0,
            )
            vn_t = tl.sqrt(tl.sum(vv_t * vv_t, axis=1))
            fv_all = valid & (vn_t == vn_t) & (vn_t < 1e30)
            in_v = fv_all & (vn_t <= thr_v_fin)
            v_sum += tl.sum(tl.where(in_v[:, None], vv_t, 0.0), axis=0)
            v_sum_all += tl.sum(tl.where(fv_all[:, None], vv_t, 0.0), axis=0)
            in_v_cnt += tl.sum(in_v.to(tl.float32), axis=0)
            all_v_cnt += tl.sum(fv_all.to(tl.float32), axis=0)
        k_mu = tl.where(
            in_k_cnt >= 1.0,
            k_sum / tl.maximum(in_k_cnt, 1.0),
            k_sum_all / tl.maximum(all_k_cnt, 1.0),
        )
        v_mu = tl.where(
            in_v_cnt >= 1.0,
            v_sum / tl.maximum(in_v_cnt, 1.0),
            v_sum_all / tl.maximum(all_v_cnt, 1.0),
        )
        if (not CHECK_ZERO_DST) and SRC_HAS_MU:
            src_k_sq = tl.sum(src_kmu * src_kmu, axis=0)
            diff_k_sq = tl.sum((k_mu - src_kmu) * (k_mu - src_kmu), axis=0)
            k_mu = tl.where((src_k_sq <= 1e-12) | (diff_k_sq > 0.0625 * src_k_sq), k_mu, src_kmu)
            src_v_sq = tl.sum(src_vmu * src_vmu, axis=0)
            diff_v_sq = tl.sum((v_mu - src_vmu) * (v_mu - src_vmu), axis=0)
            v_mu = tl.where((src_v_sq <= 1e-12) | (diff_v_sq > 0.0625 * src_v_sq), v_mu, src_vmu)
        k_mu_f16 = tl.where(
            k_mu == k_mu, tl.minimum(tl.maximum(k_mu, -65504.0), 65504.0), 0.0
        ).to(tl.float16)
        v_mu_f16 = tl.where(
            v_mu == v_mu, tl.minimum(tl.maximum(v_mu, -65504.0), 65504.0), 0.0
        ).to(tl.float16)
        tl.store((dst_sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d, k_mu_f16)
        tl.store((dst_sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d, v_mu_f16)

    @triton.jit
    def _finalize_subblock_dc_inline(
        sub_base,
        cb_k_unpack_ptr,
        cb_v_unpack_ptr,
        skip4,
        V_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        KMU_OFF: tl.constexpr,
        VMU_OFF: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        IS_S4D_K: tl.constexpr = False,
        IS_S4D_V: tl.constexpr = False,
        SKIP_SINKS_BLK0: tl.constexpr = True,
        V_OLS_INV: tl.constexpr = 1.0,
    ):
        _compute_subblock_dc_planar(
            sub_base,
            sub_base,
            cb_k_unpack_ptr,
            cb_v_unpack_ptr,
            skip4,
            V_OFF,
            KSC_OFF,
            VSC_OFF,
            KMU_OFF,
            VMU_OFF,
            SUB_BLK,
            HEAD_DIM,
            K_BITS,
            V_BITS,
            IS_S4D_K=IS_S4D_K,
            IS_S4D_V=IS_S4D_V,
            SKIP_SINKS_BLK0=SKIP_SINKS_BLK0,
            CHECK_ZERO_DST=True,
            SRC_HAS_MU=False,
            V_OLS_INV=V_OLS_INV,
        )

    @triton.jit
    def _manifold_store_planar_kernel(
        k_rot_ptr,
        v_rot_ptr,
        k_gate_ptr,
        v_gate_ptr,
        kv_sub_ptr,
        slot_mapping_ptr,
        block_table_ptr,
        seq_lens_ptr,
        cb_k_ptr,
        thr_k_ptr,
        cb_v_ptr,
        thr_v_ptr,
        blk_to_sink_ptr,
        sink_k_ptr,
        sink_v_ptr,
        cb_k_unpack_ptr,
        cb_v_unpack_ptr,
        num_kv_blks,
        max_bt_cols,
        num_reqs,
        b2s_len,
        n_sink_slots,
        stride_kn,
        stride_kh,
        stride_vn,
        stride_vh,
        stride_gn,
        stride_gh,
        stride_cb,
        stride_cs,
        stride_ch,
        stride_btb,
        stride_sks,
        stride_skt,
        stride_skh,
        BLOCK_SIZE: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        V_USE_PROJ_EXACT: tl.constexpr,
        HAS_GATES: tl.constexpr,
        IS_S4D_K: tl.constexpr = False,
        IS_S4D_V: tl.constexpr = False,
        USE_CAUSAL_DC: tl.constexpr = False,
        Q_LEN: tl.constexpr = 1,
        PHASE_MODE: tl.constexpr = 0,
        IS_SWA: tl.constexpr = False,
        HAS_EXACT_SINKS: tl.constexpr = False,
        FUSE_FINALIZE_DC: tl.constexpr = False,
        SKIP_SINKS_BLK0: tl.constexpr = True,
        FRESH_CAUSAL_DC: tl.constexpr = False,
        V_OLS_INV: tl.constexpr = 1.0,
    ):
        K_PACK: tl.constexpr = (HEAD_DIM * K_BITS) // 8
        V_PACK: tl.constexpr = (HEAD_DIM * V_BITS) // 8
        V_OFF: tl.constexpr = SUB_BLK * K_PACK
        KSC_OFF: tl.constexpr = V_OFF + SUB_BLK * V_PACK
        VSC_OFF: tl.constexpr = KSC_OFF + SUB_BLK * 2
        KMU_OFF: tl.constexpr = VSC_OFF + SUB_BLK * 2
        VMU_OFF: tl.constexpr = KMU_OFF + HEAD_DIM * 2
        N_SUB: tl.constexpr = BLOCK_SIZE // SUB_BLK
        pid_n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        z64 = tl.zeros((), dtype=tl.int64)
        num_kv_blks_i64 = z64 + num_kv_blks
        slot = tl.load(slot_mapping_ptr + pid_n).to(tl.int64)
        if (slot < 0) or (slot >= num_kv_blks_i64 * BLOCK_SIZE):
            return
        phys_blk = slot // BLOCK_SIZE
        rem = slot - phys_blk * BLOCK_SIZE
        sub_in_blk = rem // SUB_BLK
        off_t = rem - sub_in_blk * SUB_BLK
        sub_base = (
            kv_sub_ptr
            + phys_blk * stride_cb
            + sub_in_blk * stride_cs
            + pid_h * stride_ch
        )
        if USE_CAUSAL_DC and (not HAS_GATES):
            req_idx = pid_n // Q_LEN
            if req_idx >= num_reqs:
                return
            q_idx = pid_n - req_idx * Q_LEN
            seq_len = tl.load(seq_lens_ptr + req_idx).to(tl.int64)
            if seq_len <= 0:
                return
            pos = seq_len - Q_LEN + q_idx
            if pos < 0:
                return
            s_idx = pos // SUB_BLK
            if PHASE_MODE == 1:
                if s_idx != 0:
                    return
            elif PHASE_MODE == 2:
                if s_idx == 0:
                    return
            if HAS_EXACT_SINKS:
                _write_exact_sink_inline(
                    k_rot_ptr,
                    v_rot_ptr,
                    pid_n,
                    pid_h,
                    stride_kn,
                    stride_kh,
                    stride_vn,
                    stride_vh,
                    block_table_ptr,
                    req_idx,
                    stride_btb,
                    max_bt_cols,
                    blk_to_sink_ptr,
                    sink_k_ptr,
                    sink_v_ptr,
                    b2s_len,
                    n_sink_slots,
                    stride_sks,
                    stride_skt,
                    stride_skh,
                    pos,
                    seq_len,
                    HEAD_DIM,
                )
            in_new_sub = off_t <= q_idx
            slot_off0_safe = tl.where(in_new_sub & (off_t > 0), pid_n - off_t, pid_n)
            slot_off0 = tl.load(slot_mapping_ptr + slot_off0_safe).to(tl.int64)
            off0_valid = (off_t == 0) | (
                (slot_off0 == (slot - off_t))
                & (slot_off0 >= 0)
                & (slot_off0 < num_kv_blks_i64 * BLOCK_SIZE)
            )
            prev_s = tl.maximum(s_idx - 1, z64)
            prev_blk_idx = prev_s // N_SUB
            prev_sub_in_blk = prev_s - prev_blk_idx * N_SUB
            need_prev = in_new_sub & off0_valid & (s_idx > 0)
            prev_blk_valid = (
                need_prev & (prev_blk_idx >= 0) & (prev_blk_idx < max_bt_cols)
            )
            prev_blk_safe = tl.where(prev_blk_valid, prev_blk_idx, z64)
            prev_phys = tl.load(
                block_table_ptr + req_idx * stride_btb + prev_blk_safe,
                mask=prev_blk_valid,
                other=-1,
            ).to(tl.int64)
            blk0_sb = tl.load(
                block_table_ptr + req_idx * stride_btb,
                mask=(max_bt_cols > 0),
                other=-1,
            ).to(tl.int64)
            is_null_prev_sb = ((prev_phys == 0) & (blk0_sb == 0) & (prev_blk_idx > 0)) | (
                IS_SWA & (prev_phys == 0)
            )
            prev_ok = (
                prev_blk_valid
                & (prev_phys >= 0)
                & (prev_phys < num_kv_blks_i64)
                & (~is_null_prev_sb)
            )
            mu_ok = (~in_new_sub) | (off0_valid & prev_ok)
            src_pb = tl.where(
                in_new_sub, tl.where(off0_valid & prev_ok, prev_phys, phys_blk), phys_blk
            )
            src_sb = tl.where(
                in_new_sub,
                tl.where(off0_valid & prev_ok, prev_sub_in_blk, sub_in_blk),
                sub_in_blk,
            )
            mu_sub_base = (
                kv_sub_ptr
                + src_pb * stride_cb
                + src_sb * stride_cs
                + pid_h * stride_ch
            )
            did_fresh_sub_dc = tl.zeros((), dtype=tl.int1)
            if off_t == 0:
                is_self = (
                    prev_ok
                    & (prev_phys == phys_blk)
                    & (prev_sub_in_blk == sub_in_blk)
                )
                if not is_self:
                    if FRESH_CAUSAL_DC and (Q_LEN == 1) and prev_ok:
                        _compute_subblock_dc_planar(
                            mu_sub_base,
                            sub_base,
                            cb_k_unpack_ptr,
                            cb_v_unpack_ptr,
                            prev_s == 0,
                            V_OFF,
                            KSC_OFF,
                            VSC_OFF,
                            KMU_OFF,
                            VMU_OFF,
                            SUB_BLK,
                            HEAD_DIM,
                            K_BITS,
                            V_BITS,
                            IS_S4D_K=IS_S4D_K,
                            IS_S4D_V=IS_S4D_V,
                            SKIP_SINKS_BLK0=SKIP_SINKS_BLK0,
                            CHECK_ZERO_DST=False,
                            SRC_HAS_MU=True,
                            V_OLS_INV=V_OLS_INV,
                        )
                        tl.debug_barrier()
                        did_fresh_sub_dc = tl.full((), True, dtype=tl.int1)
                    else:
                        offs_d = tl.arange(0, HEAD_DIM)
                        pm = (offs_d < HEAD_DIM) & prev_ok
                        kmu_cp = tl.load(
                            (mu_sub_base + KMU_OFF).to(tl.pointer_type(tl.float16))
                            + offs_d,
                            mask=pm,
                            other=0.0,
                        ).to(tl.float16)
                        vmu_cp = tl.load(
                            (mu_sub_base + VMU_OFF).to(tl.pointer_type(tl.float16))
                            + offs_d,
                            mask=pm,
                            other=0.0,
                        ).to(tl.float16)
                        tl.store(
                            (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d,
                            kmu_cp,
                        )
                        tl.store(
                            (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d,
                            vmu_cp,
                        )
            enc_pb = tl.where(did_fresh_sub_dc, phys_blk, src_pb)
            enc_sb = tl.where(did_fresh_sub_dc, sub_in_blk, src_sb)
            enc_mu_base = (
                kv_sub_ptr
                + enc_pb * stride_cb
                + enc_sb * stride_cs
                + pid_h * stride_ch
            )
            _quant_pack_1d_anchor(
                k_rot_ptr,
                pid_n * stride_kn + pid_h * stride_kh,
                (enc_mu_base + KMU_OFF).to(tl.pointer_type(tl.float16)),
                mu_ok,
                sub_base,
                off_t,
                cb_k_ptr,
                thr_k_ptr,
                0,
                KSC_OFF,
                HEAD_DIM,
                K_BITS,
                True,
                IS_S4D=IS_S4D_K,
            )
            _quant_pack_1d_anchor(
                v_rot_ptr,
                pid_n * stride_vn + pid_h * stride_vh,
                (enc_mu_base + VMU_OFF).to(tl.pointer_type(tl.float16)),
                mu_ok,
                sub_base,
                off_t,
                cb_v_ptr,
                thr_v_ptr,
                V_OFF,
                VSC_OFF,
                HEAD_DIM,
                V_BITS,
                V_USE_PROJ_EXACT,
                IS_S4D=IS_S4D_V,
            )
            if FUSE_FINALIZE_DC and (Q_LEN == 1):  # noqa: SIM102
                if (off_t == (SUB_BLK - 1)) and (s_idx == 0):
                    tl.debug_barrier()
                    _finalize_subblock_dc_inline(
                        sub_base,
                        cb_k_unpack_ptr,
                        cb_v_unpack_ptr,
                        True,
                        V_OFF,
                        KSC_OFF,
                        VSC_OFF,
                        KMU_OFF,
                        VMU_OFF,
                        SUB_BLK,
                        HEAD_DIM,
                        K_BITS,
                        V_BITS,
                        IS_S4D_K=IS_S4D_K,
                        IS_S4D_V=IS_S4D_V,
                        SKIP_SINKS_BLK0=SKIP_SINKS_BLK0,
                        V_OLS_INV=V_OLS_INV,
                    )
            return

        if HAS_GATES:
            gk_raw = tl.load(k_gate_ptr + pid_n * stride_gn + pid_h * stride_gh)
            gk = gk_raw & 1
            is_full_sub = (gk_raw >> 1) & 1
            gv = tl.load(v_gate_ptr + pid_n * stride_gn + pid_h * stride_gh) & 1
        else:
            gk = 0
            is_full_sub = 0
            gv = 0
        if (is_full_sub == 0) and (off_t == 0):
            offs_d = tl.arange(0, HEAD_DIM)
            z = tl.zeros((HEAD_DIM,), dtype=tl.float16)
            tl.store((sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d, z)
            tl.store((sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d, z)
        _quant_pack_1d(
            k_rot_ptr,
            pid_n * stride_kn + pid_h * stride_kh,
            gk,
            sub_base,
            off_t,
            cb_k_ptr,
            thr_k_ptr,
            0,
            KSC_OFF,
            HEAD_DIM,
            K_BITS,
            True,
            IS_S4D=IS_S4D_K,
        )
        _quant_pack_1d(
            v_rot_ptr,
            pid_n * stride_vn + pid_h * stride_vh,
            gv,
            sub_base,
            off_t,
            cb_v_ptr,
            thr_v_ptr,
            V_OFF,
            VSC_OFF,
            HEAD_DIM,
            V_BITS,
            V_USE_PROJ_EXACT,
            IS_S4D=IS_S4D_V,
        )

    @triton.jit
    def _manifold_subblock_finalize_dc_kernel(
        kv_sub_ptr,
        slot_mapping_ptr,
        seq_lens_ptr,
        sub_list_ptr,
        skip4_list_ptr,
        cb_k_unpack_ptr,
        cb_v_unpack_ptr,
        num_kv_blks,
        num_reqs,
        stride_cb,
        stride_cs,
        stride_ch,
        BLOCK_SIZE: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        IS_S4D_K: tl.constexpr = False,
        IS_S4D_V: tl.constexpr = False,
        Q_LEN: tl.constexpr = 1,
        SKIP_SINKS_BLK0: tl.constexpr = True,
        USE_SUB_LIST: tl.constexpr = False,
        V_OLS_INV: tl.constexpr = 1.0,
    ):
        """CG-safe finalizer for short-prompt (`<=4` tok) all-zero-DC `s_idx == 0`
        sub-blocks when reaching `off_t == SUB_BLK - 1`.

        CRITICAL GUARD: checks `max_abs(KMU_OFF, VMU_OFF) == 0.0` before writing, so
        it NEVER mutates an already-populated `KMU_OFF/VMU_OFF`.
        """
        K_PACK: tl.constexpr = (HEAD_DIM * K_BITS) // 8
        V_PACK: tl.constexpr = (HEAD_DIM * V_BITS) // 8
        V_OFF: tl.constexpr = SUB_BLK * K_PACK
        KSC_OFF: tl.constexpr = V_OFF + SUB_BLK * V_PACK
        VSC_OFF: tl.constexpr = KSC_OFF + SUB_BLK * 2
        KMU_OFF: tl.constexpr = VSC_OFF + SUB_BLK * 2
        VMU_OFF: tl.constexpr = KMU_OFF + HEAD_DIM * 2
        N_SUB: tl.constexpr = BLOCK_SIZE // SUB_BLK
        pid_n = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        z64 = tl.zeros((), dtype=tl.int64)
        num_kv_blks_i64 = z64 + num_kv_blks
        if USE_SUB_LIST:
            sub_id = tl.load(sub_list_ptr + pid_n).to(tl.int64)
            if sub_id < 0:
                return
            phys_blk = sub_id // N_SUB
            sub_in_blk = sub_id - phys_blk * N_SUB
            if phys_blk >= num_kv_blks_i64:
                return
            s_idx = z64  # unused in USE_SUB_LIST
        else:
            slot = tl.load(slot_mapping_ptr + pid_n).to(tl.int64)
            if (slot < 0) or (slot >= num_kv_blks_i64 * BLOCK_SIZE):
                return
            phys_blk = slot // BLOCK_SIZE
            rem = slot - phys_blk * BLOCK_SIZE
            sub_in_blk = rem // SUB_BLK
            off_t = rem - sub_in_blk * SUB_BLK
            if off_t != (SUB_BLK - 1):
                return
            req_idx = pid_n // Q_LEN
            if req_idx >= num_reqs:
                return
            q_idx = pid_n - req_idx * Q_LEN
            seq_len = tl.load(seq_lens_ptr + req_idx).to(tl.int64)
            if seq_len <= 0:
                return
            pos = seq_len - Q_LEN + q_idx
            if pos < 0:
                return
            s_idx = pos // SUB_BLK
            if s_idx != 0:
                return

        sub_base = (
            kv_sub_ptr
            + phys_blk * stride_cb
            + sub_in_blk * stride_cs
            + pid_h * stride_ch
        )
        if USE_SUB_LIST:
            skip4 = tl.load(skip4_list_ptr + pid_n).to(tl.int32) != 0
        else:
            skip4 = s_idx == 0
        _finalize_subblock_dc_inline(
            sub_base,
            cb_k_unpack_ptr,
            cb_v_unpack_ptr,
            skip4,
            V_OFF,
            KSC_OFF,
            VSC_OFF,
            KMU_OFF,
            VMU_OFF,
            SUB_BLK,
            HEAD_DIM,
            K_BITS,
            V_BITS,
            IS_S4D_K=IS_S4D_K,
            IS_S4D_V=IS_S4D_V,
            SKIP_SINKS_BLK0=SKIP_SINKS_BLK0,
            V_OLS_INV=V_OLS_INV,
        )

    @triton.jit
    def _unpack_side_to_bf16(
        sub_base,
        cb_ptr,
        out_ptr,
        mu_ptr,
        mu_valid,
        pos0,
        start_pos,
        end_pos,
        pid_h,
        stride_ot,
        stride_oh,
        CODES_OFF: tl.constexpr,
        SC_OFF: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        IS_S4D: tl.constexpr = False,
    ):
        offs_d = tl.arange(0, HEAD_DIM)
        if mu_ptr.dtype.element_ty == tl.uint8:
            mu = tl.load(
                mu_ptr.to(tl.pointer_type(tl.float16)) + offs_d,
                mask=mu_valid,
                other=0.0,
            ).to(tl.float32)
        else:
            mu = tl.load(
                mu_ptr + offs_d,
                mask=mu_valid,
                other=0.0,
            ).to(tl.float32)
        TILE_T: tl.constexpr = (
            16
            if (HEAD_DIM >= 512 and SUB_BLK >= 16)
            else (32 if (HEAD_DIM >= 256 and SUB_BLK >= 32) else SUB_BLK)
        )
        for tb in tl.static_range(0, SUB_BLK, TILE_T):
            offs_t = tl.arange(0, TILE_T)
            sub_t = tb + offs_t
            pos = pos0 + sub_t
            valid = (sub_t < SUB_BLK) & (pos >= start_pos) & (pos < end_pos)
            sc, gate = _decode_sc_gate_i16(
                tl.load(
                    (sub_base + SC_OFF).to(tl.pointer_type(tl.int16)) + sub_t,
                    mask=valid,
                    other=0,
                )
            )
            vals = _unpack_codes_2d(
                sub_base,
                CODES_OFF,
                tb,
                offs_t,
                valid,
                cb_ptr,
                HEAD_DIM,
                BITS,
                IS_S4D=IS_S4D,
            ).to(tl.float32)
            out = vals * sc[:, None] + tl.where(gate[:, None] > 0.0, mu[None, :], 0.0)
            if out_ptr.dtype.element_ty == tl.float16:
                out = tl.where(
                    out == out, tl.minimum(tl.maximum(out, -65504.0), 65504.0), 0.0
                )
            out_pos = (pos - start_pos).to(tl.int64)
            tl.store(
                out_ptr
                + out_pos[:, None] * stride_ot
                + pid_h * stride_oh
                + offs_d[None, :],
                out.to(out_ptr.dtype.element_ty),
                mask=valid[:, None],
            )

    @triton.jit
    def _manifold_unpack_paged_planar_kernel(
        kv_sub_ptr,
        block_table_ptr,
        cb_k_ptr,
        cb_v_ptr,
        anchor_dc_ptr,
        k_out_ptr,
        v_out_ptr,
        start_pos,
        end_pos,
        first_sub,
        max_bt_cols,
        num_kv_blks,
        num_adc_blks,
        stride_cb,
        stride_cs,
        stride_ch,
        stride_adb,
        stride_adh,
        stride_ads,
        stride_kot,
        stride_koh,
        stride_vot,
        stride_voh,
        BLOCK_SIZE: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        IS_S4D_K: tl.constexpr = False,
        IS_S4D_V: tl.constexpr = False,
        HAS_ANCHOR_DC: tl.constexpr = False,
        ANCHOR_MACRO_MASK: tl.constexpr = 3,
    ):
        K_PACK: tl.constexpr = (HEAD_DIM * K_BITS) // 8
        V_PACK: tl.constexpr = (HEAD_DIM * V_BITS) // 8
        V_OFF: tl.constexpr = SUB_BLK * K_PACK
        KSC_OFF: tl.constexpr = V_OFF + SUB_BLK * V_PACK
        VSC_OFF: tl.constexpr = KSC_OFF + SUB_BLK * 2
        KMU_OFF: tl.constexpr = VSC_OFF + SUB_BLK * 2
        VMU_OFF: tl.constexpr = KMU_OFF + HEAD_DIM * 2
        pid_sub = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        pos0 = (tl.zeros((), dtype=tl.int64) + first_sub + pid_sub) * SUB_BLK
        blk_idx = pos0 // BLOCK_SIZE
        sub_in_blk = (pos0 - blk_idx * BLOCK_SIZE) // SUB_BLK
        blk_in_bt = (blk_idx >= 0) & (blk_idx < max_bt_cols)
        blk_idx_safe = tl.where(blk_in_bt, blk_idx, 0)
        phys_blk = tl.load(
            block_table_ptr + blk_idx_safe, mask=blk_in_bt, other=-1
        ).to(tl.int64)
        if (not blk_in_bt) or (phys_blk < 0) or (phys_blk >= num_kv_blks):
            # Explicitly zero k_out/v_out so reused _SCRATCH_KV never exposes stale data
            offs_d = tl.arange(0, HEAD_DIM)
            TILE_Z: tl.constexpr = (
                16
                if (HEAD_DIM >= 512 and SUB_BLK >= 16)
                else (32 if (HEAD_DIM >= 256 and SUB_BLK >= 32) else SUB_BLK)
            )
            zk = tl.zeros((TILE_Z, HEAD_DIM), dtype=k_out_ptr.dtype.element_ty)
            zv = tl.zeros((TILE_Z, HEAD_DIM), dtype=v_out_ptr.dtype.element_ty)
            for tb in tl.static_range(0, SUB_BLK, TILE_Z):
                pos = pos0 + tb + tl.arange(0, TILE_Z)
                valid = (pos >= start_pos) & (pos < end_pos)
                out_pos = (pos - start_pos).to(tl.int64)
                tl.store(
                    k_out_ptr
                    + out_pos[:, None] * stride_kot
                    + pid_h * stride_koh
                    + offs_d[None, :],
                    zk,
                    mask=valid[:, None],
                )
                tl.store(
                    v_out_ptr
                    + out_pos[:, None] * stride_vot
                    + pid_h * stride_voh
                    + offs_d[None, :],
                    zv,
                    mask=valid[:, None],
                )
            return
        sub_base = (
            kv_sub_ptr
            + phys_blk * stride_cb
            + sub_in_blk * stride_cs
            + pid_h * stride_ch
        )
        if HAS_ANCHOR_DC:
            anc_blk_idx = blk_idx & (~ANCHOR_MACRO_MASK)
            anc_in_bt = (anc_blk_idx >= 0) & (anc_blk_idx < max_bt_cols)
            anc_idx_safe = tl.where(anc_in_bt, anc_blk_idx, 0)
            phys_anc = tl.load(
                block_table_ptr + anc_idx_safe, mask=anc_in_bt, other=-1
            ).to(tl.int64)
            mu_valid = anc_in_bt & (phys_anc >= 0) & (phys_anc < num_adc_blks)
            phys_anc_safe = tl.where(mu_valid, phys_anc, 0)
            k_mu_ptr = (
                anchor_dc_ptr + phys_anc_safe * stride_adb + pid_h * stride_adh
            )
            v_mu_ptr = k_mu_ptr + stride_ads
        else:
            mu_valid = True
            k_mu_ptr = sub_base + KMU_OFF
            v_mu_ptr = sub_base + VMU_OFF
        _unpack_side_to_bf16(
            sub_base,
            cb_k_ptr,
            k_out_ptr,
            k_mu_ptr,
            mu_valid,
            pos0,
            start_pos,
            end_pos,
            pid_h,
            stride_kot,
            stride_koh,
            0,
            KSC_OFF,
            SUB_BLK,
            HEAD_DIM,
            K_BITS,
            IS_S4D=IS_S4D_K,
        )
        _unpack_side_to_bf16(
            sub_base,
            cb_v_ptr,
            v_out_ptr,
            v_mu_ptr,
            mu_valid,
            pos0,
            start_pos,
            end_pos,
            pid_h,
            stride_vot,
            stride_voh,
            V_OFF,
            VSC_OFF,
            SUB_BLK,
            HEAD_DIM,
            V_BITS,
            IS_S4D=IS_S4D_V,
        )

    @triton.jit
    def _online_softmax_merge_kernel(
        out_acc_ptr,
        lse_acc_ptr,
        o_j_ptr,
        lse_j_ptr,
        stride_oa_q,
        stride_oa_h,
        stride_la_q,
        stride_la_h,
        stride_oj_q,
        stride_oj_h,
        stride_lj_q,
        stride_lj_h,
        q_len,
        HEAD_DIM: tl.constexpr,
        Q_BLK: tl.constexpr,
        IS_FIRST: tl.constexpr,
    ):
        """Fused in-place online-softmax LSE merge across bounded FlashAttention slabs."""
        pid_q = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        offs_q = pid_q * Q_BLK + tl.arange(0, Q_BLK).to(tl.int64)
        q_mask = offs_q < q_len
        offs_d = tl.arange(0, HEAD_DIM)
        oj_ptrs = (
            o_j_ptr
            + offs_q[:, None] * stride_oj_q
            + pid_h * stride_oj_h
            + offs_d[None, :]
        )
        oa_ptrs = (
            out_acc_ptr
            + offs_q[:, None] * stride_oa_q
            + pid_h * stride_oa_h
            + offs_d[None, :]
        )
        lj_ptrs = lse_j_ptr + offs_q * stride_lj_q + pid_h * stride_lj_h
        la_ptrs = lse_acc_ptr + offs_q * stride_la_q + pid_h * stride_la_h

        oj = tl.load(oj_ptrs, mask=q_mask[:, None], other=0.0).to(tl.float32)
        lj_raw = tl.load(lj_ptrs, mask=q_mask, other=-float("inf")).to(tl.float32)
        # FlashAttention-2 returns +inf (not -inf) for fully-masked rows; normalize to -inf
        # and sanitize oj on masked rows so IS_FIRST / merge never propagates NaN or +inf.
        lj = tl.where((lj_raw == float("inf")) | (lj_raw != lj_raw), -float("inf"), lj_raw)
        oj_clean = tl.where((lj[:, None] > -1e30) & (oj == oj), oj, 0.0)
        if IS_FIRST:
            tl.store(oa_ptrs, oj_clean, mask=q_mask[:, None])
            tl.store(la_ptrs, lj, mask=q_mask)
            return

        oa = tl.load(oa_ptrs, mask=q_mask[:, None], other=0.0).to(tl.float32)
        la_raw = tl.load(la_ptrs, mask=q_mask, other=-float("inf")).to(tl.float32)
        la = tl.where((la_raw == float("inf")) | (la_raw != la_raw), -float("inf"), la_raw)
        m_new = tl.maximum(la, lj)
        fin = (m_new > -1e30) & (m_new < 1e30)
        w_old = tl.where(fin & (la > -1e30), tl.exp(la - m_new), 0.0)
        w_new = tl.where(fin & (lj > -1e30), tl.exp(lj - m_new), 0.0)
        denom = w_old + w_new
        inv_d = 1.0 / tl.maximum(denom, 1e-12)
        o_old = tl.where(w_old[:, None] > 0.0, oa * w_old[:, None], 0.0)
        o_new = tl.where(w_new[:, None] > 0.0, oj_clean * w_new[:, None], 0.0)
        o_merged = (o_old + o_new) * inv_d[:, None]
        l_merged = tl.where(fin, m_new + tl.log(tl.maximum(denom, 1e-38)), -float("inf"))
        tl.store(oa_ptrs, o_merged, mask=q_mask[:, None])
        tl.store(la_ptrs, l_merged, mask=q_mask)

    @triton.jit
    def _manifold_tail_write_verify_kernel(
        k_rot_ptr,
        v_rot_ptr,
        block_table_ptr,
        seq_lens_ptr,
        blk_to_sink_ptr,
        sink_k_ptr,
        sink_v_ptr,
        kv_bf16_ptr,
        tail_blk_table_ptr,
        slot_mapping_ptr,
        max_bt_cols,
        b2s_len,
        n_sink_slots,
        n_tail_blks,
        stride_kb,
        stride_kq,
        stride_kh,
        stride_vb,
        stride_vq,
        stride_vh,
        stride_btb,
        stride_sks,
        stride_skt,
        stride_skh,
        stride_ts,
        stride_tt,
        stride_th,
        Q_LEN: tl.constexpr,
        TAIL_SUB_BLK_C: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HAS_EXACT_SINKS: tl.constexpr,
        TOKS_PER_BLK: tl.constexpr,
        STRIDE_TBT: tl.constexpr,
        HK_CONST: tl.constexpr,
        TAIL_RING_PAGES: tl.constexpr = 2,
        HAS_SLOT_MAP: tl.constexpr = False,
    ):
        """Stage-1 graph-safe batched `(B, q_len)` verify write to commit tail ring.

        Writes candidate tokens `[past_len .. seq_len)` into tail ring slots
        `[(past_len % P) .. (past_len % P) + q_len)` WITHOUT flushing any uncommitted page.
        """
        pid_bq = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        if HAS_SLOT_MAP:
            slot_v = tl.load(slot_mapping_ptr + pid_bq).to(tl.int64)
            if slot_v < 0:
                return
        pid_b = pid_bq // Q_LEN
        q_i = pid_bq - pid_b * Q_LEN
        seq_len = tl.load(seq_lens_ptr + pid_b).to(tl.int64)
        past_len = seq_len - Q_LEN
        if seq_len <= 0 or past_len < 0:
            return
        pos = past_len + q_i
        tail_start = (past_len // TAIL_SUB_BLK_C) * TAIL_SUB_BLK_C
        slot_in_ring = pos - tail_start
        if slot_in_ring < 0 or slot_in_ring >= (TAIL_RING_PAGES * TAIL_SUB_BLK_C):
            return
        tb_i = slot_in_ring // TOKS_PER_BLK
        if tb_i >= STRIDE_TBT:
            return
        tb_off = slot_in_ring - tb_i * TOKS_PER_BLK
        t_phys = tl.load(tail_blk_table_ptr + pid_b * STRIDE_TBT + tb_i).to(tl.int64)
        # Validate live tail slot BEFORE touching exact sinks so CG-padded rows
        # (tail_blk_table[pad] == 0) can NEVER overwrite live request sinks!
        if (t_phys <= 0) or (t_phys >= n_tail_blks):
            return
        offs_d = tl.arange(0, HEAD_DIM)
        kv_f = tl.load(
            k_rot_ptr + pid_b * stride_kb + q_i * stride_kq + pid_h * stride_kh + offs_d
        ).to(tl.float32)
        vv_f = tl.load(
            v_rot_ptr + pid_b * stride_vb + q_i * stride_vq + pid_h * stride_vh + offs_d
        ).to(tl.float32)
        kv_c = tl.where((kv_f == kv_f) & (tl.abs(kv_f) < 1e38), kv_f, 0.0)
        vv_c = tl.where((vv_f == vv_f) & (tl.abs(vv_f) < 1e38), vv_f, 0.0)
        kv = _cast_out_clamped(kv_c, kv_bf16_ptr.dtype.element_ty)
        vv = _cast_out_clamped(vv_c, kv_bf16_ptr.dtype.element_ty)
        if HAS_EXACT_SINKS and pos < 4 and (max_bt_cols > 0):
            blk0 = tl.load(block_table_ptr + pid_b * stride_btb).to(tl.int64)
            valid_b0 = (blk0 >= 0) & (blk0 < b2s_len)
            s_slot = tl.load(blk_to_sink_ptr + blk0, mask=valid_b0, other=-1).to(tl.int64)
            if (s_slot >= 0) and (s_slot < n_sink_slots):
                sk_base = s_slot * stride_sks + pid_h * stride_skh
                tl.store(
                    sink_k_ptr + sk_base + pos * stride_skt + offs_d,
                    _cast_out_clamped(kv_c, sink_k_ptr.dtype.element_ty),
                )
                tl.store(
                    sink_v_ptr + sk_base + pos * stride_skt + offs_d,
                    _cast_out_clamped(vv_c, sink_v_ptr.dtype.element_ty),
                )
                if pos == 0:
                    zk = tl.zeros((HEAD_DIM,), dtype=sink_k_ptr.dtype.element_ty)
                    zv = tl.zeros((HEAD_DIM,), dtype=sink_v_ptr.dtype.element_ty)
                    for st_z in tl.static_range(1, 4):
                        if st_z >= seq_len:
                            tl.store(sink_k_ptr + sk_base + st_z * stride_skt + offs_d, zk)
                            tl.store(sink_v_ptr + sk_base + st_z * stride_skt + offs_d, zv)
        kt_a = kv_bf16_ptr + t_phys * stride_ts + tb_off * stride_tt + pid_h * stride_th
        tl.store(kt_a + offs_d, kv)
        tl.store(kt_a + HK_CONST * HEAD_DIM + offs_d, vv)

    @triton.jit
    def _manifold_tail_update_and_flush_kernel(
        k_rot_ptr,
        v_rot_ptr,
        block_table_ptr,
        seq_lens_ptr,
        blk_to_sink_ptr,
        sink_k_ptr,
        sink_v_ptr,
        kv_bf16_ptr,
        tail_blk_table_ptr,
        kv_sub_ptr,
        cb_k_ptr,
        thr_k_ptr,
        cb_v_ptr,
        thr_v_ptr,
        slot_mapping_ptr,
        max_bt_cols,
        b2s_len,
        n_sink_slots,
        n_tail_blks,
        num_kv_blks,
        stride_kb,
        stride_kh,
        stride_vb,
        stride_vh,
        stride_btb,
        stride_sks,
        stride_skt,
        stride_skh,
        stride_ts,
        stride_tt,
        stride_th,
        stride_cb,
        stride_cs,
        stride_ch,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        V_USE_PROJ_EXACT: tl.constexpr,
        DO_APPEND: tl.constexpr,
        HAS_EXACT_SINKS: tl.constexpr,
        TOKS_PER_BLK: tl.constexpr,
        STRIDE_TBT: tl.constexpr,
        HK_CONST: tl.constexpr,
        IS_S4D_K: tl.constexpr = False,
        IS_S4D_V: tl.constexpr = False,
        TAIL_SUB_BLK_C: tl.constexpr = 64,
        HAS_SLOT_MAP: tl.constexpr = False,
        SKIP_SINKS_BLK0: tl.constexpr = True,
    ):
        """Fused single-launch BlockPool tail append + conditional sub-block DC flush."""
        pid_b = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        if DO_APPEND and HAS_SLOT_MAP:
            slot_v = tl.load(slot_mapping_ptr + pid_b).to(tl.int64)
            if slot_v < 0:
                return
        seq_len = tl.load(seq_lens_ptr + pid_b).to(tl.int64)
        if seq_len <= 0:
            return
        SUB_MASK: tl.constexpr = TAIL_SUB_BLK_C - 1
        offs_d = tl.arange(0, HEAD_DIM)
        kv = tl.zeros((HEAD_DIM,), dtype=kv_bf16_ptr.dtype.element_ty)
        vv = tl.zeros((HEAD_DIM,), dtype=kv_bf16_ptr.dtype.element_ty)
        if DO_APPEND:
            pos = seq_len - 1
            off = pos & SUB_MASK
            tb_i0 = off // TOKS_PER_BLK
            if tb_i0 >= STRIDE_TBT:
                return
            tb_off0 = off - tb_i0 * TOKS_PER_BLK
            t_phys0 = tl.load(tail_blk_table_ptr + pid_b * STRIDE_TBT + tb_i0).to(
                tl.int64
            )
            # Validate live tail slot BEFORE touching exact sinks so CG-padded rows
            # (tail_blk_table[pad] == 0) can NEVER overwrite live request sinks!
            if (t_phys0 <= 0) or (t_phys0 >= n_tail_blks):
                return
            kv_f = tl.load(k_rot_ptr + pid_b * stride_kb + pid_h * stride_kh + offs_d).to(
                tl.float32
            )
            vv_f = tl.load(v_rot_ptr + pid_b * stride_vb + pid_h * stride_vh + offs_d).to(
                tl.float32
            )
            kv_c = tl.where((kv_f == kv_f) & (tl.abs(kv_f) < 1e38), kv_f, 0.0)
            vv_c = tl.where((vv_f == vv_f) & (tl.abs(vv_f) < 1e38), vv_f, 0.0)
            kv = _cast_out_clamped(kv_c, kv_bf16_ptr.dtype.element_ty)
            vv = _cast_out_clamped(vv_c, kv_bf16_ptr.dtype.element_ty)
            if HAS_EXACT_SINKS and pos < 4 and (max_bt_cols > 0):
                blk0 = tl.load(block_table_ptr + pid_b * stride_btb).to(tl.int64)
                valid_b0 = (blk0 >= 0) & (blk0 < b2s_len)
                s_slot = tl.load(blk_to_sink_ptr + blk0, mask=valid_b0, other=-1).to(tl.int64)
                if (s_slot >= 0) and (s_slot < n_sink_slots):
                    sk_base = s_slot * stride_sks + pid_h * stride_skh
                    tl.store(
                        sink_k_ptr + sk_base + pos * stride_skt + offs_d,
                        _cast_out_clamped(kv_c, sink_k_ptr.dtype.element_ty),
                    )
                    tl.store(
                        sink_v_ptr + sk_base + pos * stride_skt + offs_d,
                        _cast_out_clamped(vv_c, sink_v_ptr.dtype.element_ty),
                    )
                    if pos == 0:
                        zk = tl.zeros((HEAD_DIM,), dtype=sink_k_ptr.dtype.element_ty)
                        zv = tl.zeros((HEAD_DIM,), dtype=sink_v_ptr.dtype.element_ty)
                        for st_z in tl.static_range(1, 4):
                            if st_z >= seq_len:
                                tl.store(sink_k_ptr + sk_base + st_z * stride_skt + offs_d, zk)
                                tl.store(sink_v_ptr + sk_base + st_z * stride_skt + offs_d, zv)
            kt_a = (
                kv_bf16_ptr
                + t_phys0 * stride_ts
                + tb_off0 * stride_tt
                + pid_h * stride_th
            )
            tl.store(kt_a + offs_d, kv)
            tl.store(kt_a + HK_CONST * HEAD_DIM + offs_d, vv)
            if (seq_len & SUB_MASK) != 0:
                return
        else:
            if (seq_len & SUB_MASK) != 0:
                return
            if STRIDE_TBT <= 0:
                return
            t0 = tl.load(tail_blk_table_ptr + pid_b * STRIDE_TBT).to(tl.int64)
            if (t0 <= 0) or (t0 >= n_tail_blks):
                return

        K_PACK: tl.constexpr = (HEAD_DIM * K_BITS) // 8
        V_PACK: tl.constexpr = (HEAD_DIM * V_BITS) // 8
        V_OFF: tl.constexpr = TAIL_SUB_BLK_C * K_PACK
        KSC_OFF: tl.constexpr = V_OFF + TAIL_SUB_BLK_C * V_PACK
        VSC_OFF: tl.constexpr = KSC_OFF + TAIL_SUB_BLK_C * 2
        KMU_OFF: tl.constexpr = VSC_OFF + TAIL_SUB_BLK_C * 2
        VMU_OFF: tl.constexpr = KMU_OFF + HEAD_DIM * 2
        pos_last = seq_len - 1
        sub_idx = pos_last // TAIL_SUB_BLK_C
        blk_idx = pos_last // BLOCK_SIZE
        sub_in_blk = (pos_last - blk_idx * BLOCK_SIZE) // TAIL_SUB_BLK_C
        if (blk_idx < 0) or (blk_idx >= max_bt_cols):
            return
        phys_blk = tl.load(block_table_ptr + pid_b * stride_btb + blk_idx).to(tl.int64)
        if (phys_blk < 0) or (phys_blk >= num_kv_blks):
            return
        sub_base = (
            kv_sub_ptr
            + phys_blk * stride_cb
            + sub_in_blk * stride_cs
            + pid_h * stride_ch
        )
        is_sub0 = (sub_idx == 0) if SKIP_SINKS_BLK0 else False
        SUB0_CNT: tl.constexpr = TAIL_SUB_BLK_C - 4
        inv_cnt = tl.where(is_sub0, 1.0 / SUB0_CNT, 1.0 / TAIL_SUB_BLK_C)
        TILE_T: tl.constexpr = (
            4 if HEAD_DIM >= 512 else (8 if HEAD_DIM >= 256 else 16)
        )
        # 2-pass independent K & V norm outlier filter on completed decode tail flush
        # (prevents QK-norm V-outliers & multi-outlier masking from poisoning k_mu / v_mu).
        kn_sum1 = tl.zeros((), dtype=tl.float32)
        kn_cnt1 = tl.zeros((), dtype=tl.float32)
        vn_sum1 = tl.zeros((), dtype=tl.float32)
        vn_cnt1 = tl.zeros((), dtype=tl.float32)
        for tb in range(0, TAIL_SUB_BLK_C, TILE_T):
            offs_t = tb + tl.arange(0, TILE_T)
            m_use = (not is_sub0) | (offs_t >= 4)
            tb_i = offs_t // TOKS_PER_BLK
            tb_off = offs_t - tb_i * TOKS_PER_BLK
            tb_in_range = tb_i < STRIDE_TBT
            t_phys = tl.load(
                tail_blk_table_ptr + pid_b * STRIDE_TBT + tb_i,
                mask=tb_in_range,
                other=0,
            ).to(tl.int64)
            t_ok = tb_in_range & (t_phys > 0) & (t_phys < n_tail_blks)
            t_phys_safe = tl.where(t_ok, t_phys, 0)
            load_m = (
                (m_use & t_ok & (offs_t < (TAIL_SUB_BLK_C - 1)))
                if DO_APPEND
                else (m_use & t_ok)
            )
            kt = (
                kv_bf16_ptr
                + t_phys_safe[:, None] * stride_ts
                + tb_off[:, None] * stride_tt
                + pid_h * stride_th
            )
            k_blk = tl.load(kt + offs_d[None, :], mask=load_m[:, None], other=0.0).to(
                tl.float32
            )
            v_blk = tl.load(
                kt + HK_CONST * HEAD_DIM + offs_d[None, :],
                mask=load_m[:, None],
                other=0.0,
            ).to(tl.float32)
            kn_b = tl.sqrt(tl.sum(k_blk * k_blk, axis=1))
            vn_b = tl.sqrt(tl.sum(v_blk * v_blk, axis=1))
            fk_b = load_m & (kn_b == kn_b) & (kn_b < 1e30)
            fv_b = load_m & (vn_b == vn_b) & (vn_b < 1e30)
            kn_sum1 += tl.sum(tl.where(fk_b, kn_b, 0.0), axis=0)
            kn_cnt1 += tl.sum(fk_b.to(tl.float32), axis=0)
            vn_sum1 += tl.sum(tl.where(fv_b, vn_b, 0.0), axis=0)
            vn_cnt1 += tl.sum(fv_b.to(tl.float32), axis=0)
        if DO_APPEND:
            kv_f32 = kv.to(tl.float32)
            vv_f32 = vv.to(tl.float32)
            kn_app = tl.sqrt(tl.sum(kv_f32 * kv_f32, axis=0))
            vn_app = tl.sqrt(tl.sum(vv_f32 * vv_f32, axis=0))
            fk_app = (kn_app == kn_app) & (kn_app < 1e30)
            fv_app = (vn_app == vn_app) & (vn_app < 1e30)
            kn_sum1 += tl.where(fk_app, kn_app, 0.0)
            kn_cnt1 += tl.where(fk_app, 1.0, 0.0)
            vn_sum1 += tl.where(fv_app, vn_app, 0.0)
            vn_cnt1 += tl.where(fv_app, 1.0, 0.0)
        thr_k1 = 2.0 * tl.maximum(kn_sum1 / tl.maximum(kn_cnt1, 1.0), 1e-6)
        thr_v1 = 2.0 * tl.maximum(vn_sum1 / tl.maximum(vn_cnt1, 1.0), 1e-6)
        kn_sum2 = tl.zeros((), dtype=tl.float32)
        kn_cnt2 = tl.zeros((), dtype=tl.float32)
        vn_sum2 = tl.zeros((), dtype=tl.float32)
        vn_cnt2 = tl.zeros((), dtype=tl.float32)
        for tb in range(0, TAIL_SUB_BLK_C, TILE_T):
            offs_t = tb + tl.arange(0, TILE_T)
            m_use = (not is_sub0) | (offs_t >= 4)
            tb_i = offs_t // TOKS_PER_BLK
            tb_off = offs_t - tb_i * TOKS_PER_BLK
            tb_in_range = tb_i < STRIDE_TBT
            t_phys = tl.load(
                tail_blk_table_ptr + pid_b * STRIDE_TBT + tb_i,
                mask=tb_in_range,
                other=0,
            ).to(tl.int64)
            t_ok = tb_in_range & (t_phys > 0) & (t_phys < n_tail_blks)
            t_phys_safe = tl.where(t_ok, t_phys, 0)
            load_m = (
                (m_use & t_ok & (offs_t < (TAIL_SUB_BLK_C - 1)))
                if DO_APPEND
                else (m_use & t_ok)
            )
            kt = (
                kv_bf16_ptr
                + t_phys_safe[:, None] * stride_ts
                + tb_off[:, None] * stride_tt
                + pid_h * stride_th
            )
            k_blk = tl.load(kt + offs_d[None, :], mask=load_m[:, None], other=0.0).to(
                tl.float32
            )
            v_blk = tl.load(
                kt + HK_CONST * HEAD_DIM + offs_d[None, :],
                mask=load_m[:, None],
                other=0.0,
            ).to(tl.float32)
            kn_b = tl.sqrt(tl.sum(k_blk * k_blk, axis=1))
            vn_b = tl.sqrt(tl.sum(v_blk * v_blk, axis=1))
            fk2 = load_m & (kn_b == kn_b) & (kn_b <= thr_k1)
            fv2 = load_m & (vn_b == vn_b) & (vn_b <= thr_v1)
            kn_sum2 += tl.sum(tl.where(fk2, kn_b, 0.0), axis=0)
            kn_cnt2 += tl.sum(fk2.to(tl.float32), axis=0)
            vn_sum2 += tl.sum(tl.where(fv2, vn_b, 0.0), axis=0)
            vn_cnt2 += tl.sum(fv2.to(tl.float32), axis=0)
        if DO_APPEND:
            kv_f32 = kv.to(tl.float32)
            vv_f32 = vv.to(tl.float32)
            kn_app = tl.sqrt(tl.sum(kv_f32 * kv_f32, axis=0))
            vn_app = tl.sqrt(tl.sum(vv_f32 * vv_f32, axis=0))
            fk2_app = (kn_app == kn_app) & (kn_app <= thr_k1)
            fv2_app = (vn_app == vn_app) & (vn_app <= thr_v1)
            kn_sum2 += tl.where(fk2_app, kn_app, 0.0)
            kn_cnt2 += tl.where(fk2_app, 1.0, 0.0)
            vn_sum2 += tl.where(fv2_app, vn_app, 0.0)
            vn_cnt2 += tl.where(fv2_app, 1.0, 0.0)
        thr_k_tail = 3.0 * tl.maximum(
            tl.where(kn_cnt2 >= 1.0, kn_sum2 / tl.maximum(kn_cnt2, 1.0), kn_sum1 / tl.maximum(kn_cnt1, 1.0)),
            1e-6,
        )
        thr_v_tail = 3.0 * tl.maximum(
            tl.where(vn_cnt2 >= 1.0, vn_sum2 / tl.maximum(vn_cnt2, 1.0), vn_sum1 / tl.maximum(vn_cnt1, 1.0)),
            1e-6,
        )

        k_sum = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        v_sum = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        k_sum_all = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        v_sum_all = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        in_k_cnt = tl.zeros((), dtype=tl.float32)
        in_v_cnt = tl.zeros((), dtype=tl.float32)
        all_k_cnt = tl.zeros((), dtype=tl.float32)
        all_v_cnt = tl.zeros((), dtype=tl.float32)
        for tb in range(0, TAIL_SUB_BLK_C, TILE_T):
            offs_t = tb + tl.arange(0, TILE_T)
            m_use = (not is_sub0) | (offs_t >= 4)
            tb_i = offs_t // TOKS_PER_BLK
            tb_off = offs_t - tb_i * TOKS_PER_BLK
            tb_in_range = tb_i < STRIDE_TBT
            t_phys = tl.load(
                tail_blk_table_ptr + pid_b * STRIDE_TBT + tb_i,
                mask=tb_in_range,
                other=0,
            ).to(tl.int64)
            t_ok = tb_in_range & (t_phys > 0) & (t_phys < n_tail_blks)
            t_phys_safe = tl.where(t_ok, t_phys, 0)
            load_m = (
                (m_use & t_ok & (offs_t < (TAIL_SUB_BLK_C - 1)))
                if DO_APPEND
                else (m_use & t_ok)
            )
            kt = (
                kv_bf16_ptr
                + t_phys_safe[:, None] * stride_ts
                + tb_off[:, None] * stride_tt
                + pid_h * stride_th
            )
            k_blk = tl.load(kt + offs_d[None, :], mask=load_m[:, None], other=0.0).to(
                tl.float32
            )
            v_blk = tl.load(
                kt + HK_CONST * HEAD_DIM + offs_d[None, :],
                mask=load_m[:, None],
                other=0.0,
            ).to(tl.float32)
            kn_b = tl.sqrt(tl.sum(k_blk * k_blk, axis=1))
            vn_b = tl.sqrt(tl.sum(v_blk * v_blk, axis=1))
            in_k = load_m & (kn_b == kn_b) & (kn_b <= thr_k_tail)
            in_v = load_m & (vn_b == vn_b) & (vn_b <= thr_v_tail)
            all_k = load_m & (kn_b == kn_b) & (kn_b < 1e30)
            all_v = load_m & (vn_b == vn_b) & (vn_b < 1e30)
            k_sum += tl.sum(tl.where(in_k[:, None], k_blk, 0.0), axis=0)
            v_sum += tl.sum(tl.where(in_v[:, None], v_blk, 0.0), axis=0)
            k_sum_all += tl.sum(tl.where(all_k[:, None], k_blk, 0.0), axis=0)
            v_sum_all += tl.sum(tl.where(all_v[:, None], v_blk, 0.0), axis=0)
            in_k_cnt += tl.sum(in_k.to(tl.float32), axis=0)
            in_v_cnt += tl.sum(in_v.to(tl.float32), axis=0)
            all_k_cnt += tl.sum(all_k.to(tl.float32), axis=0)
            all_v_cnt += tl.sum(all_v.to(tl.float32), axis=0)
        if DO_APPEND:
            kv_f32 = kv.to(tl.float32)
            vv_f32 = vv.to(tl.float32)
            kn_app = tl.sqrt(tl.sum(kv_f32 * kv_f32, axis=0))
            vn_app = tl.sqrt(tl.sum(vv_f32 * vv_f32, axis=0))
            in_k_app = (kn_app == kn_app) & (kn_app <= thr_k_tail)
            in_v_app = (vn_app == vn_app) & (vn_app <= thr_v_tail)
            all_k_app = (kn_app == kn_app) & (kn_app < 1e30)
            all_v_app = (vn_app == vn_app) & (vn_app < 1e30)
            k_sum += tl.where(in_k_app, kv_f32, 0.0)
            v_sum += tl.where(in_v_app, vv_f32, 0.0)
            k_sum_all += tl.where(all_k_app, kv_f32, 0.0)
            v_sum_all += tl.where(all_v_app, vv_f32, 0.0)
            in_k_cnt += tl.where(in_k_app, 1.0, 0.0)
            in_v_cnt += tl.where(in_v_app, 1.0, 0.0)
            all_k_cnt += tl.where(all_k_app, 1.0, 0.0)
            all_v_cnt += tl.where(all_v_app, 1.0, 0.0)
        km_f32 = tl.where(
            in_k_cnt >= 1.0,
            k_sum / tl.maximum(in_k_cnt, 1.0),
            k_sum_all / tl.maximum(all_k_cnt, 1.0),
        )
        vm_f32 = tl.where(
            in_v_cnt >= 1.0,
            v_sum / tl.maximum(in_v_cnt, 1.0),
            v_sum_all / tl.maximum(all_v_cnt, 1.0),
        )
        k_mu_f16 = tl.where(
            km_f32 == km_f32, tl.maximum(tl.minimum(km_f32, 65504.0), -65504.0), 0.0
        ).to(tl.float16)
        v_mu_f16 = tl.where(
            vm_f32 == vm_f32, tl.maximum(tl.minimum(vm_f32, 65504.0), -65504.0), 0.0
        ).to(tl.float16)
        kmu_ptr = (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16))
        vmu_ptr = (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16))
        tl.store(kmu_ptr + offs_d, k_mu_f16)
        tl.store(vmu_ptr + offs_d, v_mu_f16)
        for tb in range(0, TAIL_SUB_BLK_C, TILE_T):
            offs_t = tb + tl.arange(0, TILE_T)
            _quant_pack_2d(
                kv_bf16_ptr,
                offs_t,
                0,
                pid_h,
                0,
                k_mu_f16,
                sub_base,
                offs_t,
                cb_k_ptr,
                thr_k_ptr,
                0,
                KSC_OFF,
                TILE_T,
                HEAD_DIM,
                K_BITS,
                True,
                True,
                tail_blk_table_ptr,
                pid_b,
                STRIDE_TBT,
                TOKS_PER_BLK,
                stride_ts,
                stride_tt,
                stride_th,
                0,
                IS_S4D=IS_S4D_K,
                N_TAIL_BLKS=n_tail_blks,
                HAS_LAST_TOK=DO_APPEND,
                last_tok=kv,
                LAST_TOK_POS=TAIL_SUB_BLK_C - 1,
            )
            _quant_pack_2d(
                kv_bf16_ptr,
                offs_t,
                0,
                pid_h,
                0,
                v_mu_f16,
                sub_base,
                offs_t,
                cb_v_ptr,
                thr_v_ptr,
                V_OFF,
                VSC_OFF,
                TILE_T,
                HEAD_DIM,
                V_BITS,
                V_USE_PROJ_EXACT,
                True,
                tail_blk_table_ptr,
                pid_b,
                STRIDE_TBT,
                TOKS_PER_BLK,
                stride_ts,
                stride_tt,
                stride_th,
                HK_CONST * HEAD_DIM,
                IS_S4D=IS_S4D_V,
                N_TAIL_BLKS=n_tail_blks,
                HAS_LAST_TOK=DO_APPEND,
                last_tok=vv,
                LAST_TOK_POS=TAIL_SUB_BLK_C - 1,
            )

    @triton.jit
    def _manifold_splitk_combine_kernel(
        mid_o_ptr,
        mid_lse_ptr,
        sinks_ptr,
        out_rot_ptr,
        stride_moq,
        stride_moh,
        stride_mos,
        stride_lq,
        stride_lh,
        stride_oq,
        stride_oh,
        NUM_SPLITS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HAS_SINKS: tl.constexpr,
    ):
        pid_bq = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        offs_s, offs_d = tl.arange(0, NUM_SPLITS), tl.arange(0, HEAD_DIM)
        lse_base = mid_lse_ptr + pid_bq * stride_lq + pid_h * stride_lh
        lse = tl.load(lse_base + offs_s)
        max_lse = tl.max(lse, axis=0)
        if HAS_SINKS:
            sink_v = tl.load(sinks_ptr + pid_h).to(tl.float32)
            max_lse = tl.maximum(max_lse, sink_v)
        valid_any = (max_lse > -1e30) & (max_lse < 1e30)
        ex = tl.where(valid_any & (lse > -1e30) & (lse < 1e30), tl.exp(lse - max_lse), 0.0)
        denom = tl.sum(ex, axis=0)
        if HAS_SINKS:
            denom = denom + tl.where(
                valid_any & (sink_v > -1e30) & (sink_v < 1e30),
                tl.exp(sink_v - max_lse),
                0.0,
            )
        inv_denom = tl.where(denom > 0.0, 1.0 / tl.maximum(denom, 1e-30), 0.0)
        mo_base = mid_o_ptr + pid_bq * stride_moq + pid_h * stride_moh
        S_TILE: tl.constexpr = (
            16
            if (HEAD_DIM >= 256 and NUM_SPLITS >= 16)
            else (32 if NUM_SPLITS >= 32 else NUM_SPLITS)
        )
        acc = tl.zeros((HEAD_DIM,), dtype=tl.float32)
        for s0 in range(0, NUM_SPLITS, S_TILE):
            offs_st = s0 + tl.arange(0, S_TILE)
            lse_s = tl.load(lse_base + offs_st)
            ex_s = tl.where(
                valid_any & (lse_s > -1e30) & (lse_s < 1e30),
                tl.exp(lse_s - max_lse),
                0.0,
            )
            w_s = ex_s * inv_denom
            mo_s = tl.load(
                mo_base + offs_st[:, None].to(tl.int64) * stride_mos + offs_d[None, :]
            ).to(tl.float32)
            acc += tl.sum(tl.where(w_s[:, None] > 0.0, w_s[:, None] * mo_s, 0.0), axis=0)
        tl.store(
            out_rot_ptr + pid_bq * stride_oq + pid_h * stride_oh + offs_d,
            _cast_out_clamped(acc, out_rot_ptr.dtype.element_ty),
        )

    @triton.jit
    def _online_softmax_step(
        raw_logits,
        valid,
        pos,
        past_len,
        q_step,
        m_i,
        l_i,
        IS_MULTI_Q: tl.constexpr,
        HAS_SW: tl.constexpr,
        sw,
        CAUSAL: tl.constexpr = True,
    ):
        if IS_MULTI_Q:
            pv = valid[None, :]
            q_pos = past_len + q_step[:, None]
            if CAUSAL:
                pv = pv & (pos[None, :] <= q_pos)
                if HAS_SW:
                    pv = pv & (pos[None, :] >= (q_pos - sw + 1))
            elif HAS_SW:
                pv = pv & (pos[None, :] >= (q_pos - sw + 1)) & (pos[None, :] <= (q_pos + sw - 1))
            logits = tl.where(pv, raw_logits, -float("inf"))
        else:
            logits = tl.where(valid[None, :], raw_logits, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(logits, axis=1))
        m_ok = (m_new > -1e30) & (m_new < 1e30)
        log2e: tl.constexpr = 1.4426950408889634
        alpha = tl.where(m_ok, tl.exp2((m_i - m_new) * log2e), 0.0)
        p = tl.where(
            m_ok[:, None], tl.exp2((logits - m_new[:, None]) * log2e), 0.0
        )
        return p, alpha, m_new, l_i * alpha + tl.sum(p, axis=1)

    @triton.jit
    def _sink_softmax(
        dot_s,
        st,
        past_len,
        q_step,
        m_i,
        l_i,
        IS_MULTI_Q: tl.constexpr,
        HAS_SW: tl.constexpr,
        sw,
        CAUSAL: tl.constexpr = True,
    ):
        if IS_MULTI_Q:
            q_pos = past_len + q_step
            if CAUSAL:
                sv_m = st <= q_pos
                if HAS_SW:
                    sv_m = sv_m & (st >= (q_pos - sw + 1))
                dot_s = tl.where(sv_m, dot_s, -float("inf"))
            elif HAS_SW:
                sv_m = (st >= (q_pos - sw + 1)) & (st <= (q_pos + sw - 1))
                dot_s = tl.where(sv_m, dot_s, -float("inf"))
        m_new = tl.maximum(m_i, dot_s)
        m_ok = (m_new > -1e30) & (m_new < 1e30)
        log2e: tl.constexpr = 1.4426950408889634
        alpha = tl.where(m_ok, tl.exp2((m_i - m_new) * log2e), 0.0)
        ps = tl.where(m_ok, tl.exp2((dot_s - m_new) * log2e), 0.0)
        return alpha, ps, m_new, l_i * alpha + ps

    @triton.jit
    def _tail_addrs(
        tail_off,
        offs_t,
        tail_start,
        tail_rem,
        start_all,
        seq_len,
        has_seq_sink,
        tail_blk_table_ptr,
        kv_bf16_ptr,
        pid_b,
        pid_kv,
        n_tail_blks,
        stride_ts,
        stride_tt,
        stride_th,
        HAS_EXACT_SINKS: tl.constexpr,
        toks_per_blk,
        stride_tbt,
        max_tbt_idx,
        IS_SINGLE_TAIL_BLK: tl.constexpr = False,
    ):
        t_idx = tail_off + offs_t
        pos_t = tail_start + t_idx
        valid_t = (t_idx < tail_rem) & (pos_t >= start_all) & (pos_t < seq_len)
        if HAS_EXACT_SINKS:  # noqa: SIM102
            if has_seq_sink:
                valid_t = valid_t & (pos_t >= 4)
        if IS_SINGLE_TAIL_BLK:
            t_phys = tl.load(tail_blk_table_ptr + pid_b * stride_tbt).to(tl.int64)
            t_phys_ok = (t_phys > 0) & (t_phys < n_tail_blks)
            valid_t = valid_t & t_phys_ok & (t_idx < toks_per_blk)
            t_phys_safe = tl.where(t_phys_ok, t_phys, 0)
            tk_b = (
                kv_bf16_ptr
                + t_phys_safe * stride_ts
                + t_idx[:, None] * stride_tt
                + pid_kv * stride_th
            )
            return pos_t, valid_t, tk_b
        tb_i_raw = t_idx // toks_per_blk
        valid_t = valid_t & (tb_i_raw <= max_tbt_idx)
        tb_i = tl.minimum(tb_i_raw, max_tbt_idx)
        tb_off = t_idx - tb_i * toks_per_blk
        t_phys = tl.load(
            tail_blk_table_ptr + pid_b * stride_tbt + tb_i, mask=valid_t, other=0
        ).to(tl.int64)
        t_ok = (t_phys > 0) & (t_phys < n_tail_blks)
        valid_t = valid_t & t_ok
        t_phys_safe = tl.where(t_ok, t_phys, 0)
        tk_b = (
            kv_bf16_ptr
            + t_phys_safe[:, None] * stride_ts
            + tb_off[:, None] * stride_tt
            + pid_kv * stride_th
        )
        return pos_t, valid_t, tk_b

    @triton.jit
    def _quant_tile_meta(
        tile_idx,
        offs_t,
        start_all,
        quant_end,
        has_seq_sink,
        bt_row_ptr,
        kv_h_ptr,
        max_bt_cols,
        num_kv_blks,
        stride_cb,
        stride_cs,
        TILE_T: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HAS_EXACT_SINKS: tl.constexpr,
        HAS_SW: tl.constexpr = True,
    ):
        pos0 = tile_idx * TILE_T
        pos = pos0 + offs_t
        if HAS_SW:
            valid = (pos >= start_all) & (pos < quant_end)
        else:
            valid = pos < quant_end
        if HAS_EXACT_SINKS:  # noqa: SIM102
            if has_seq_sink:
                valid = valid & (pos >= 4)
        blk_idx = pos0 // BLOCK_SIZE
        blk_off0 = pos0 - blk_idx * BLOCK_SIZE
        blk_in_bt = (blk_idx >= 0) & (blk_idx < max_bt_cols)
        blk_idx_safe = tl.where(blk_in_bt, blk_idx, 0)
        phys_blk = tl.load(
            bt_row_ptr + blk_idx_safe,
            mask=blk_in_bt,
            other=-1,
        ).to(tl.int64)
        blk_ok = blk_in_bt & (phys_blk >= 0) & (phys_blk < num_kv_blks)
        valid = valid & blk_ok
        phys_blk_safe = tl.where(blk_ok, phys_blk, 0).to(tl.int64)
        if BLOCK_SIZE == SUB_BLK:
            sub_off0 = blk_off0
            sub_base = kv_h_ptr + phys_blk_safe * stride_cb
        else:
            sub_in_blk = blk_off0 // SUB_BLK
            sub_off0 = blk_off0 - sub_in_blk * SUB_BLK
            sub_base = (
                kv_h_ptr
                + phys_blk_safe * stride_cb
                + sub_in_blk.to(tl.int64) * stride_cs
            )
        return pos, valid, sub_off0, sub_base, blk_ok

    @triton.jit
    def _unpack_2way(
        sub_base,
        CODES_OFF: tl.constexpr,
        sub_off0,
        offs_t,
        offs_p,
        valid,
        cb_ptr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
    ):
        if BITS == 4:
            PACK4: tl.constexpr = HEAD_DIM // 2
            b = tl.load(
                sub_base
                + CODES_OFF
                + (sub_off0 + offs_t[:, None]) * PACK4
                + offs_p[None, :],
                mask=valid[:, None],
                other=0,
            ).to(tl.int32)
            return tl.load(cb_ptr + (b & 0x0F)), tl.load(cb_ptr + ((b >> 4) & 0x0F))
        HALF_D: tl.constexpr = HEAD_DIM // 2
        PACK5: tl.constexpr = (HEAD_DIM * 5) // 8
        tbase = sub_base + CODES_OFF + (sub_off0 + offs_t[:, None]) * PACK5
        b = tl.load(tbase + offs_p[None, :], mask=valid[:, None], other=0).to(tl.int32)
        sb = tl.load(
            tbase + HALF_D + (offs_p >> 2)[None, :], mask=valid[:, None], other=0
        ).to(tl.int32)
        sbit0 = (offs_p & 3) * 2
        v0 = tl.load(cb_ptr + ((((sb >> sbit0[None, :]) & 1) << 4) | (b & 0x0F)))
        v1 = tl.load(
            cb_ptr + ((((sb >> (sbit0[None, :] + 1)) & 1) << 4) | ((b >> 4) & 0x0F))
        )
        return v0, v1

    @triton.jit
    def _unpack_4way_2b(
        sub_base,
        CODES_OFF: tl.constexpr,
        sub_off0,
        offs_t,
        offs_p,
        valid,
        c0,
        c1,
        c2,
        c3,
        HEAD_DIM: tl.constexpr,
    ):
        PACK2: tl.constexpr = HEAD_DIM // 4
        b = tl.load(
            sub_base
            + CODES_OFF
            + (sub_off0 + offs_t[:, None]) * PACK2
            + offs_p[None, :],
            mask=valid[:, None],
            other=0,
        ).to(tl.int32)
        q0, q1, q2, q3 = b & 3, (b >> 2) & 3, (b >> 4) & 3, (b >> 6) & 3
        v0 = tl.where(q0 == 0, c0, tl.where(q0 == 1, c1, tl.where(q0 == 2, c2, c3)))
        v1 = tl.where(q1 == 0, c0, tl.where(q1 == 1, c1, tl.where(q1 == 2, c2, c3)))
        v2 = tl.where(q2 == 0, c0, tl.where(q2 == 1, c1, tl.where(q2 == 2, c2, c3)))
        v3 = tl.where(q3 == 0, c0, tl.where(q3 == 1, c1, tl.where(q3 == 2, c2, c3)))
        return v0, v1, v2, v3

    @triton.jit
    def _unpack_4way_s4d_2b_swar_fp16(
        sub_base,
        CODES_OFF: tl.constexpr,
        sub_off0,
        offs_t,
        offs_p,
        valid,
        s4d_swar_fp16_ptr,
        HEAD_DIM: tl.constexpr,
    ):
        """16-shape (128-B L1 line) SWAR sign-XOR S4D-2b unpack -> 4 x [TILE_T, D//4] fp16."""
        PACK2: tl.constexpr = HEAD_DIM // 4
        b = tl.load(
            sub_base
            + CODES_OFF
            + (sub_off0 + offs_t[:, None]) * PACK2
            + offs_p[None, :],
            mask=valid[:, None],
            other=0,
        ).to(tl.int32)
        s_idx = (b & 15) * 2
        w01 = tl.load(s4d_swar_fp16_ptr + s_idx + 0).to(tl.uint32)
        w23 = tl.load(s4d_swar_fp16_ptr + s_idx + 1).to(tl.uint32)
        s01 = ((((b >> 4) & 1).to(tl.uint32)) << 15) | (
            (((b >> 5) & 1).to(tl.uint32)) << 31
        )
        s23 = ((((b >> 6) & 1).to(tl.uint32)) << 15) | (
            (((b >> 7) & 1).to(tl.uint32)) << 31
        )
        v01 = w01 ^ s01
        v23 = w23 ^ s23
        v0 = (v01 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
        v1 = ((v01 >> 16) & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
        v2 = (v23 & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
        v3 = ((v23 >> 16) & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True)
        return v0, v1, v2, v3

    @triton.jit
    def _unpack_side_fp16_tile(
        sub_base,
        CODES_OFF: tl.constexpr,
        sub_off0,
        offs_t,
        valid,
        cb_ptr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        IS_S4D: tl.constexpr = False,
    ):
        """Unified full-width [TILE_T, HEAD_DIM] fp16 unpack for any BITS in {2,3,4,5} / SWAR S4D."""
        if BITS == 2 and IS_S4D:
            PACK2: tl.constexpr = HEAD_DIM // 4
            op = tl.arange(0, PACK2)
            v0, v1, v2, v3 = _unpack_4way_s4d_2b_swar_fp16(
                sub_base, CODES_OFF, sub_off0, offs_t, op, valid, cb_ptr, HEAD_DIM
            )
            return tl.interleave(tl.interleave(v0, v2), tl.interleave(v1, v3))
        elif BITS == 2:
            PACK2: tl.constexpr = HEAD_DIM // 4
            op = tl.arange(0, PACK2)
            c0, c1 = tl.load(cb_ptr + 0), tl.load(cb_ptr + 1)
            c2, c3 = tl.load(cb_ptr + 2), tl.load(cb_ptr + 3)
            v0, v1, v2, v3 = _unpack_4way_2b(
                sub_base, CODES_OFF, sub_off0, offs_t, op, valid, c0, c1, c2, c3, HEAD_DIM
            )
            return tl.interleave(tl.interleave(v0, v2), tl.interleave(v1, v3))
        elif BITS == 3:
            N_GRP8: tl.constexpr = HEAD_DIM // 8
            PACK3: tl.constexpr = (HEAD_DIM * 3) // 8
            op = tl.arange(0, N_GRP8)
            tbase = sub_base + CODES_OFF + (sub_off0 + offs_t[:, None]) * PACK3
            b0 = tl.load(tbase + op[None, :] * 3 + 0, mask=valid[:, None], other=0).to(tl.int32)
            b1 = tl.load(tbase + op[None, :] * 3 + 1, mask=valid[:, None], other=0).to(tl.int32)
            b2 = tl.load(tbase + op[None, :] * 3 + 2, mask=valid[:, None], other=0).to(tl.int32)
            v0 = tl.load(cb_ptr + (b0 & 7))
            v1 = tl.load(cb_ptr + ((b0 >> 3) & 7))
            v2 = tl.load(cb_ptr + (((b0 >> 6) & 3) | ((b1 & 1) << 2)))
            v3 = tl.load(cb_ptr + ((b1 >> 1) & 7))
            v4 = tl.load(cb_ptr + ((b1 >> 4) & 7))
            v5 = tl.load(cb_ptr + (((b1 >> 7) & 1) | ((b2 & 3) << 1)))
            v6 = tl.load(cb_ptr + ((b2 >> 2) & 7))
            v7 = tl.load(cb_ptr + ((b2 >> 5) & 7))
            a0246 = tl.interleave(tl.interleave(v0, v4), tl.interleave(v2, v6))
            a1357 = tl.interleave(tl.interleave(v1, v5), tl.interleave(v3, v7))
            return tl.interleave(a0246, a1357)
        else:
            HALF_D: tl.constexpr = HEAD_DIM // 2
            op = tl.arange(0, HALF_D)
            v0, v1 = _unpack_2way(
                sub_base, CODES_OFF, sub_off0, offs_t, op, valid, cb_ptr, HEAD_DIM, BITS
            )
            return tl.interleave(v0, v1)

    @triton.jit
    def _pv_dot_side_fp16(
        pv,
        pv_sc,
        inv_pv_sc,
        acc,
        alpha,
        sub_base,
        CODES_OFF: tl.constexpr,
        sub_off0,
        offs_t,
        valid,
        cb_ptr,
        HEAD_DIM: tl.constexpr,
        BITS: tl.constexpr,
        TILE_T: tl.constexpr,
        IS_S4D: tl.constexpr = False,
    ):
        """Compute `acc * alpha[:, None] + (pv * pv_sc[:, None]) @ V_tile` safely across all Triton versions.

        Triton 3.8.0 miscompiles `tl.dot((BM, 16), tl.interleave(...))` (doubling output 2x)
        when the reduction axis `TILE_T == 16` and RHS carries an interleaved MMA layout.
        For `TILE_T < 32`, run Tensor-Core `tl.dot` on the pre-interleaved slices and
        interleave the FP32 accumulators (or use FP32 IEEE dot for 3-bit), which is bit-exact
        on Triton 3.8/3.9+ and all `HEAD_DIM in {64, 128, 256, 512}`.
        """
        if TILE_T >= 32:
            v_tile = _unpack_side_fp16_tile(
                sub_base,
                CODES_OFF,
                sub_off0,
                offs_t,
                valid,
                cb_ptr,
                HEAD_DIM,
                BITS,
                IS_S4D=IS_S4D,
            )
            return (
                tl.dot(
                    pv,
                    v_tile,
                    acc * (alpha * inv_pv_sc)[:, None],
                    out_dtype=tl.float32,
                )
                * pv_sc[:, None]
            )
        if BITS == 2 and IS_S4D:
            PACK2: tl.constexpr = HEAD_DIM // 4
            op = tl.arange(0, PACK2)
            v0, v1, v2, v3 = _unpack_4way_s4d_2b_swar_fp16(
                sub_base, CODES_OFF, sub_off0, offs_t, op, valid, cb_ptr, HEAD_DIM
            )
            a0 = tl.dot(pv, v0, out_dtype=tl.float32)
            a1 = tl.dot(pv, v1, out_dtype=tl.float32)
            a2 = tl.dot(pv, v2, out_dtype=tl.float32)
            a3 = tl.dot(pv, v3, out_dtype=tl.float32)
            dv = tl.interleave(tl.interleave(a0, a2), tl.interleave(a1, a3))
            return acc * alpha[:, None] + dv * pv_sc[:, None]
        elif BITS == 2:
            PACK2: tl.constexpr = HEAD_DIM // 4
            op = tl.arange(0, PACK2)
            c0, c1 = tl.load(cb_ptr + 0), tl.load(cb_ptr + 1)
            c2, c3 = tl.load(cb_ptr + 2), tl.load(cb_ptr + 3)
            v0, v1, v2, v3 = _unpack_4way_2b(
                sub_base, CODES_OFF, sub_off0, offs_t, op, valid, c0, c1, c2, c3, HEAD_DIM
            )
            a0 = tl.dot(pv, v0, out_dtype=tl.float32)
            a1 = tl.dot(pv, v1, out_dtype=tl.float32)
            a2 = tl.dot(pv, v2, out_dtype=tl.float32)
            a3 = tl.dot(pv, v3, out_dtype=tl.float32)
            dv = tl.interleave(tl.interleave(a0, a2), tl.interleave(a1, a3))
            return acc * alpha[:, None] + dv * pv_sc[:, None]
        elif BITS == 3:
            v_tile = _unpack_side_fp16_tile(
                sub_base,
                CODES_OFF,
                sub_off0,
                offs_t,
                valid,
                cb_ptr,
                HEAD_DIM,
                BITS,
                IS_S4D=IS_S4D,
            )
            return acc * alpha[:, None] + (
                tl.dot(
                    pv.to(tl.float32),
                    v_tile.to(tl.float32),
                    out_dtype=tl.float32,
                    input_precision="ieee",
                )
                * pv_sc[:, None]
            )
        else:
            HALF_D: tl.constexpr = HEAD_DIM // 2
            op = tl.arange(0, HALF_D)
            v0, v1 = _unpack_2way(
                sub_base, CODES_OFF, sub_off0, offs_t, op, valid, cb_ptr, HEAD_DIM, BITS
            )
            a0 = tl.dot(pv, v0, out_dtype=tl.float32)
            a1 = tl.dot(pv, v1, out_dtype=tl.float32)
            return acc * alpha[:, None] + tl.interleave(a0, a1) * pv_sc[:, None]

    @triton.jit
    def _unpack_3b_lut_fp8_tile(
        sub_base,
        CODES_OFF: tl.constexpr,
        sub_off0,
        offs_t,
        valid,
        cb_fp8_ptr,
        HEAD_DIM: tl.constexpr,
    ):
        """8-byte L1 FP8 LUT 3-bit unpack -> [TILE_T, HEAD_DIM] float8e4nv."""
        N_GRP8: tl.constexpr = HEAD_DIM // 8
        PACK3: tl.constexpr = (HEAD_DIM * 3) // 8
        op = tl.arange(0, N_GRP8)
        tbase = sub_base + CODES_OFF + (sub_off0 + offs_t[:, None]) * PACK3
        b0 = tl.load(tbase + op[None, :] * 3 + 0, mask=valid[:, None], other=0).to(tl.int32)
        b1 = tl.load(tbase + op[None, :] * 3 + 1, mask=valid[:, None], other=0).to(tl.int32)
        b2 = tl.load(tbase + op[None, :] * 3 + 2, mask=valid[:, None], other=0).to(tl.int32)
        v0 = tl.load(cb_fp8_ptr + (b0 & 7))
        v1 = tl.load(cb_fp8_ptr + ((b0 >> 3) & 7))
        v2 = tl.load(cb_fp8_ptr + (((b0 >> 6) & 3) | ((b1 & 1) << 2)))
        v3 = tl.load(cb_fp8_ptr + ((b1 >> 1) & 7))
        v4 = tl.load(cb_fp8_ptr + ((b1 >> 4) & 7))
        v5 = tl.load(cb_fp8_ptr + (((b1 >> 7) & 1) | ((b2 & 3) << 1)))
        v6 = tl.load(cb_fp8_ptr + ((b2 >> 2) & 7))
        v7 = tl.load(cb_fp8_ptr + ((b2 >> 5) & 7))
        a0246 = tl.interleave(tl.interleave(v0, v4), tl.interleave(v2, v6))
        a1357 = tl.interleave(tl.interleave(v1, v5), tl.interleave(v3, v7))
        return tl.interleave(a0246, a1357)

    @triton.jit
    def _unpack_2b_alg_fp8_tile(
        sub_base,
        CODES_OFF: tl.constexpr,
        sub_off0,
        offs_t,
        offs_d2,
        valid,
        TILE_T: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """Zero-LUT algebraic 2-bit unpack -> [TILE_T, HEAD_DIM] float8e4nv."""
        PACK2: tl.constexpr = HEAD_DIM // 4
        raw = tl.load(
            sub_base
            + CODES_OFF
            + (sub_off0 + offs_t[:, None]) * PACK2
            + offs_d2[None, :],
            mask=valid[:, None],
            other=0,
        )
        c0 = raw & 3
        c1 = (raw >> 2) & 3
        c2 = (raw >> 4) & 3
        c3 = (raw >> 6) & 3
        codes = tl.reshape(
            tl.join(tl.join(c0, c2), tl.join(c1, c3)), (TILE_T, HEAD_DIM)
        )
        b1 = (codes >> 1) & 1
        b0 = codes & 1
        sign = tl.where(b1 == 1, 1.0, -1.0)
        large = tl.where(b1 == b0, 1.0, 0.0)
        return (sign * (0.375 + 0.875 * large)).to(tl.float8e4nv)

    @triton.jit
    def _unpack_4b_lut_fp8_tile(
        sub_base,
        CODES_OFF: tl.constexpr,
        sub_off0,
        offs_t,
        offs_d4,
        valid,
        cb_fp8_ptr,
        TILE_T: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """16-byte L1 FP8 LUT 4-bit unpack -> [TILE_T, HEAD_DIM] float8e4nv."""
        PACK4: tl.constexpr = HEAD_DIM // 2
        raw = tl.load(
            sub_base
            + CODES_OFF
            + (sub_off0 + offs_t[:, None]) * PACK4
            + offs_d4[None, :],
            mask=valid[:, None],
            other=0,
        )
        codes = tl.reshape(tl.join(raw & 15, (raw >> 4) & 15), (TILE_T, HEAD_DIM))
        return tl.load(cb_fp8_ptr + codes.to(tl.int32))

    @triton.jit
    def _unpack_5b_lut_fp8_tile(
        sub_base,
        CODES_OFF: tl.constexpr,
        sub_off0,
        offs_t,
        offs_d4,
        valid,
        cb_fp8_ptr,
        TILE_T: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """32-byte L1 FP8 LUT 5-bit unpack (mag4 | sgn1) -> [TILE_T, HEAD_DIM] float8e4nv."""
        HALF_D: tl.constexpr = HEAD_DIM // 2
        PACK5: tl.constexpr = (HEAD_DIM * 5) // 8
        tbase = sub_base + CODES_OFF + (sub_off0 + offs_t[:, None]) * PACK5
        b = tl.load(tbase + offs_d4[None, :], mask=valid[:, None], other=0).to(tl.int32)
        sb = tl.load(
            tbase + HALF_D + (offs_d4 >> 2)[None, :], mask=valid[:, None], other=0
        ).to(tl.int32)
        sbit0 = (offs_d4 & 3) * 2
        idx0 = (((sb >> sbit0[None, :]) & 1) << 4) | (b & 0x0F)
        idx1 = (((sb >> (sbit0[None, :] + 1)) & 1) << 4) | ((b >> 4) & 0x0F)
        codes = tl.reshape(tl.join(idx0, idx1), (TILE_T, HEAD_DIM))
        return tl.load(cb_fp8_ptr + codes)

    @triton.jit
    def _unpack_s4d_2b_swar_fp8_tile(
        sub_base,
        CODES_OFF: tl.constexpr,
        sub_off0,
        offs_t,
        offs_d2,
        valid,
        s4d_swar_fp8_ptr,
        TILE_T: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """16-shape (64-B L1 cache line) SWAR sign-XOR S4D-2b unpack -> [TILE_T, HEAD_DIM] float8e4nv."""
        PACK2: tl.constexpr = HEAD_DIM // 4
        raw = tl.load(
            sub_base
            + CODES_OFF
            + (sub_off0 + offs_t[:, None]) * PACK2
            + offs_d2[None, :],
            mask=valid[:, None],
            other=0,
        ).to(tl.int32)
        shape_u32 = tl.load(s4d_swar_fp8_ptr + (raw & 15)).to(tl.uint32)
        sgn = ((raw >> 4) & 15).to(tl.uint32)
        sign_u32 = ((sgn * 0x00204081) & 0x01010101) << 7
        fp8x4 = shape_u32 ^ sign_u32
        b0 = (fp8x4 & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True)
        b1 = ((fp8x4 >> 8) & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True)
        b2 = ((fp8x4 >> 16) & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True)
        b3 = ((fp8x4 >> 24) & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True)
        return tl.interleave(tl.interleave(b0, b2), tl.interleave(b1, b3))

    @triton.jit
    def _online_softmax_exp2_step(
        raw_logits,
        valid,
        pos,
        past_len,
        q_step,
        m_i,
        l_i,
        IS_MULTI_Q: tl.constexpr,
        HAS_SW: tl.constexpr,
        sw,
        CAUSAL: tl.constexpr = True,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        if IS_MULTI_Q:
            pv = valid[None, :]
            q_pos = past_len + q_step[:, None]
            if CAUSAL:
                pv = pv & (pos[None, :] <= q_pos)
                if HAS_SW:
                    pv = pv & (pos[None, :] >= (q_pos - sw + 1))
            elif HAS_SW:
                pv = pv & (pos[None, :] >= (q_pos - sw + 1)) & (pos[None, :] <= (q_pos + sw - 1))
            logits = tl.where(pv, raw_logits, -float("inf"))
        else:
            logits = tl.where(valid[None, :], raw_logits, -float("inf"))
        m_new = tl.maximum(m_i, tl.max(logits, axis=1))
        m_ok = (m_new > -1e30) & (m_new < 1e30)
        alpha = tl.where(m_ok, tl.math.exp2((m_i - m_new) * LOG2E), 0.0)
        p = tl.where(
            m_ok[:, None],
            tl.math.exp2((logits - m_new[:, None]) * LOG2E),
            0.0,
        )
        return p, alpha, m_new, l_i * alpha + tl.sum(p, axis=1)

    @triton.jit
    def _sink_softmax_exp2(
        dot_s,
        st,
        past_len,
        q_step,
        m_i,
        l_i,
        IS_MULTI_Q: tl.constexpr,
        HAS_SW: tl.constexpr,
        sw,
        CAUSAL: tl.constexpr = True,
    ):
        LOG2E: tl.constexpr = 1.4426950408889634
        if IS_MULTI_Q:
            q_pos = past_len + q_step
            if CAUSAL:
                sv_m = st <= q_pos
                if HAS_SW:
                    sv_m = sv_m & (st >= (q_pos - sw + 1))
                dot_s = tl.where(sv_m, dot_s, -float("inf"))
            elif HAS_SW:
                sv_m = (st >= (q_pos - sw + 1)) & (st <= (q_pos + sw - 1))
                dot_s = tl.where(sv_m, dot_s, -float("inf"))
        m_new = tl.maximum(m_i, dot_s)
        m_ok = (m_new > -1e30) & (m_new < 1e30)
        alpha = tl.where(m_ok, tl.math.exp2((m_i - m_new) * LOG2E), 0.0)
        ps = tl.where(m_ok, tl.math.exp2((dot_s - m_new) * LOG2E), 0.0)
        return alpha, ps, m_new, l_i * alpha + ps

    @triton.jit
    def _row_fp16_scale(amax):
        return tl.where(
            (amax > 16384.0) | ((amax > 0.0) & (amax < 1e-2)),
            tl.maximum(amax / 16384.0, 1e-30),
            1.0,
        )

    @triton.jit
    def _ld16(base, op, mul: tl.constexpr, k: tl.constexpr, mask):
        v = tl.load(base + op[None, :] * mul + k, mask=mask, other=0.0).to(tl.float32)
        return _to_fp16_clamped(v)

    @triton.jit
    def _ld_bf16(base, op, mul: tl.constexpr, k: tl.constexpr, mask):
        v = tl.load(base + op[None, :] * mul + k, mask=mask, other=0.0).to(tl.float32)
        return tl.where((v == v) & (tl.abs(v) < 1e30), v, 0.0).to(tl.bfloat16)

    @triton.jit
    def _ld32(base, op, mul: tl.constexpr, k: tl.constexpr):
        return tl.load(base + op * mul + k).to(tl.float32)[None, :]

    @triton.jit
    def _ld32_m(base, op, mul: tl.constexpr, k: tl.constexpr, mask):
        return tl.load(base + op * mul + k, mask=mask, other=0.0).to(tl.float32)[None, :]

    @triton.jit
    def _dual_band_tile_addback(
        a_m,         # [BM, 16] fp32 (already multiplied by scale)
        b_m,         # [BM, 16] fp32 (already multiplied by scale)
        omega_f64,   # [16] fp64
        pos_t,       # [TILE_T] int32/int64
        pos_offset,  # scalar int64
    ):
        TWO_PI_F64: tl.constexpr = 6.28318530717958647692
        INV_TWO_PI_F64: tl.constexpr = 0.15915494309189533577
        theta_raw = (pos_t.to(tl.int64) + pos_offset).to(tl.float64)[None, :] * omega_f64[:, None]
        cycles = tl.floor(theta_raw * INV_TWO_PI_F64)
        theta = (theta_raw - cycles * TWO_PI_F64).to(tl.float32)
        u = tl.cos(theta)
        v = tl.sin(theta)
        return tl.dot(a_m, u, out_dtype=tl.float32, input_precision="ieee") + tl.dot(
            b_m, v, out_dtype=tl.float32, input_precision="ieee"
        )

    @triton.jit
    def _dual_band_pos_addback(
        a_m,         # [BM, 16] fp32 (already multiplied by scale)
        b_m,         # [BM, 16] fp32 (already multiplied by scale)
        omega_f64,   # [16] fp64
        pos_scalar,  # scalar int
        pos_offset,  # scalar int64
    ):
        TWO_PI_F64: tl.constexpr = 6.28318530717958647692
        INV_TWO_PI_F64: tl.constexpr = 0.15915494309189533577
        theta_raw = (pos_offset + pos_scalar).to(tl.float64) * omega_f64
        cycles = tl.floor(theta_raw * INV_TWO_PI_F64)
        theta = (theta_raw - cycles * TWO_PI_F64).to(tl.float32)
        u = tl.cos(theta)
        v = tl.sin(theta)
        return tl.sum(a_m * u[None, :] + b_m * v[None, :], axis=1)

    @triton.jit
    def _manifold_paged_decode_splitk_kernel(
        q_rot_ptr,
        kv_sub_ptr,
        block_table_ptr,
        seq_lens_ptr,
        cb_k_ptr,
        cb_v_ptr,
        sink_k_ptr,
        sink_v_ptr,
        blk_to_sink_ptr,
        kv_bf16_ptr,
        tail_blk_table_ptr,
        anchor_dc_ptr,
        db_a_ptr,
        db_b_ptr,
        db_omega_ptr,
        mid_o_ptr,
        mid_lse_ptr,
        scale,
        pos_offset,
        b2s_len,
        n_sink_slots,
        max_bt_cols,
        n_tail_blks,
        num_kv_blks,
        num_adc_blks,
        q_len_rt,
        num_m_tiles_rt,
        num_splits_rt,
        sw_rt,
        toks_per_blk_rt,
        stride_tbt_rt,
        hk_rt,
        max_tbt_idx_rt,
        stride_qb,
        stride_qq,
        stride_qh,
        stride_cb,
        stride_cs,
        stride_ch,
        stride_btb,
        stride_sks,
        stride_skt,
        stride_skh,
        stride_ts,
        stride_tt,
        stride_th,
        stride_adb,
        stride_adh,
        stride_ads,
        stride_dbb,
        stride_dbq,
        stride_dbh,
        stride_mob,
        stride_moq,
        stride_moh,
        stride_mos,
        stride_lb,
        stride_lq,
        stride_lh,
        NUM_KV_GROUPS: tl.constexpr,
        IS_MULTI_Q: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        HAS_SW: tl.constexpr,
        TILE_T: tl.constexpr,
        HAS_EXACT_SINKS: tl.constexpr,
        HAS_EXACT_TAIL: tl.constexpr,
        IS_S4D_K: tl.constexpr = False,
        IS_S4D_V: tl.constexpr = False,
        WRITE_LSE: tl.constexpr = True,
        TAIL_SUB_BLK_C: tl.constexpr = 64,
        TAIL_RING_PAGES: tl.constexpr = 1,
        HAS_ANCHOR_DC: tl.constexpr = False,
        ANCHOR_MACRO_MASK: tl.constexpr = 3,
        HAS_DUAL_BAND: tl.constexpr = False,
        CAUSAL: tl.constexpr = True,
        IS_SINGLE_TAIL_BLK: tl.constexpr = False,
    ):
        K_PACK: tl.constexpr = (HEAD_DIM * K_BITS) // 8
        V_PACK: tl.constexpr = (HEAD_DIM * V_BITS) // 8
        V_OFF: tl.constexpr = SUB_BLK * K_PACK
        KSC_OFF: tl.constexpr = V_OFF + SUB_BLK * V_PACK
        VSC_OFF: tl.constexpr = KSC_OFF + SUB_BLK * 2
        KMU_OFF: tl.constexpr = VSC_OFF + SUB_BLK * 2
        VMU_OFF: tl.constexpr = KMU_OFF + HEAD_DIM * 2

        SINGLE_M_TILE: tl.constexpr = (not IS_MULTI_Q) and (NUM_KV_GROUPS <= BLOCK_M)
        pid_bm = tl.program_id(0).to(tl.int64)
        if SINGLE_M_TILE:
            pid_b = pid_bm
            offs_m = tl.arange(0, BLOCK_M)
            m_valid = offs_m < NUM_KV_GROUPS
            q_step = tl.zeros((BLOCK_M,), dtype=tl.int32)
            offs_g = tl.minimum(offs_m, NUM_KV_GROUPS - 1)
        else:
            pid_b = pid_bm // num_m_tiles_rt
            pid_m = pid_bm - pid_b * num_m_tiles_rt
            m_act = (q_len_rt * NUM_KV_GROUPS) if IS_MULTI_Q else NUM_KV_GROUPS
            offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
            m_valid = offs_m < m_act
            q_step = (
                tl.minimum(offs_m // NUM_KV_GROUPS, q_len_rt - 1).to(tl.int32)
                if IS_MULTI_Q
                else tl.zeros((BLOCK_M,), dtype=tl.int32)
            )
            offs_g = tl.minimum(
                offs_m - (offs_m // NUM_KV_GROUPS) * NUM_KV_GROUPS, NUM_KV_GROUPS - 1
            )
        pid_kv = tl.program_id(1).to(tl.int64)
        pid_s = tl.program_id(2).to(tl.int64) if WRITE_LSE else tl.zeros((), dtype=tl.int64)
        q_heads = (pid_kv * NUM_KV_GROUPS + offs_g).to(tl.int64)

        seq_len = tl.load(seq_lens_ptr + pid_b).to(tl.int32)
        z32 = tl.zeros((), dtype=tl.int32)
        past_len = seq_len - (q_len_rt if IS_MULTI_Q else 1)
        start_all = tl.maximum(z32, past_len - sw_rt + 1) if HAS_SW else z32
        eff_len = tl.maximum(z32, seq_len - start_all)

        use_tail, tail_start, tail_rem, quant_end = False, seq_len, z32, seq_len
        if HAS_EXACT_TAIL and (SUB_BLK == TAIL_SUB_BLK_C):  # noqa: SIM102
            if eff_len > 0:
                if TAIL_RING_PAGES > 1 and IS_MULTI_Q:
                    cur_sub = tl.maximum(z32, past_len) // TAIL_SUB_BLK_C
                    t_rem = seq_len - cur_sub * TAIL_SUB_BLK_C
                    t0 = tl.load(tail_blk_table_ptr + pid_b * stride_tbt_rt).to(tl.int64)
                    if (
                        (t_rem > 0)
                        and (t_rem <= TAIL_RING_PAGES * TAIL_SUB_BLK_C)
                        and (t0 > 0)
                        and (t0 < n_tail_blks)
                    ):
                        use_tail, tail_start, tail_rem, quant_end = (
                            True,
                            cur_sub * TAIL_SUB_BLK_C,
                            t_rem,
                            cur_sub * TAIL_SUB_BLK_C,
                        )
                else:
                    cur_sub = (seq_len - 1) // TAIL_SUB_BLK_C
                    t_rem = seq_len - cur_sub * TAIL_SUB_BLK_C
                    t0 = tl.load(tail_blk_table_ptr + pid_b * stride_tbt_rt).to(tl.int64)
                    if (t_rem < TAIL_SUB_BLK_C) and (t0 > 0) and (t0 < n_tail_blks):
                        use_tail, tail_start, tail_rem, quant_end = (
                            True,
                            cur_sub * TAIL_SUB_BLK_C,
                            t_rem,
                            cur_sub * TAIL_SUB_BLK_C,
                        )

        HOIST_DC: tl.constexpr = (TILE_T < SUB_BLK) and (not HAS_ANCHOR_DC)
        TILES_PER_SUB: tl.constexpr = (SUB_BLK // TILE_T) if HOIST_DC else 1
        if HOIST_DC:
            s_start_all = start_all // SUB_BLK
            s_end_all = (quant_end + SUB_BLK - 1) // SUB_BLK
            if WRITE_LSE:
                n_subs = tl.maximum(z32, s_end_all - s_start_all)
                subs_per_split = (n_subs + num_splits_rt - 1) // num_splits_rt
                sub_lo = s_start_all + pid_s.to(tl.int32) * subs_per_split
                sub_hi = tl.minimum(s_end_all, sub_lo + subs_per_split)
            else:
                sub_lo = s_start_all
                sub_hi = s_end_all
            if eff_len <= 0:
                sub_hi = sub_lo
        else:
            t_start_all = start_all // TILE_T
            t_end_all = (quant_end + TILE_T - 1) // TILE_T
            if WRITE_LSE:
                n_tiles = tl.maximum(z32, t_end_all - t_start_all)
                tiles_per_split = (n_tiles + num_splits_rt - 1) // num_splits_rt
                tile_lo = t_start_all + pid_s.to(tl.int32) * tiles_per_split
                tile_hi = tl.minimum(t_end_all, tile_lo + tiles_per_split)
            else:
                tile_lo = t_start_all
                tile_hi = t_end_all
            if eff_len <= 0:
                tile_hi = tile_lo

        offs_t = tl.arange(0, TILE_T)
        if SINGLE_M_TILE:
            q_base = q_rot_ptr + pid_b * stride_qb + q_heads[:, None] * stride_qh
        else:
            q_base = (
                q_rot_ptr
                + pid_b * stride_qb
                + q_step.to(tl.int64)[:, None] * stride_qq
                + q_heads[:, None] * stride_qh
            )
        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)

        bt_row_ptr = block_table_ptr + pid_b * stride_btb
        kv_h_ptr = kv_sub_ptr + pid_kv * stride_ch
        has_seq_sink = False
        sink_slot = tl.zeros((), dtype=tl.int64) - 1
        if HAS_EXACT_SINKS:  # noqa: SIM102
            if (eff_len > 0) and (max_bt_cols > 0):
                blk0 = tl.load(bt_row_ptr).to(tl.int64)
                valid_b0 = (blk0 >= 0) & (blk0 < b2s_len)
                sink_slot = tl.load(
                    blk_to_sink_ptr + blk0, mask=valid_b0, other=-1
                ).to(tl.int64)
                has_seq_sink = (sink_slot >= 0) & (sink_slot < n_sink_slots) & (start_all < 4)

        if SINGLE_M_TILE and (not WRITE_LSE):
            mo_base = mid_o_ptr + pid_b * stride_mob + q_heads[:, None] * stride_moh
        elif SINGLE_M_TILE:
            mo_base = (
                mid_o_ptr
                + pid_b * stride_mob
                + q_heads[:, None] * stride_moh
                + pid_s * stride_mos
            )
        else:
            mo_base = (
                mid_o_ptr
                + pid_b * stride_mob
                + q_step.to(tl.int64)[:, None] * stride_moq
                + q_heads[:, None] * stride_moh
                + pid_s * stride_mos
            )
        mv2 = m_valid[:, None]
        IS_SYM_FAST: tl.constexpr = (
            (K_BITS == V_BITS)
            and (IS_S4D_K == IS_S4D_V)
            and (K_BITS != 3)
            and (not HAS_ANCHOR_DC)
            and (not HAS_DUAL_BAND)
        )

        if IS_SYM_FAST and (K_BITS == 2):
            PACK2: tl.constexpr = HEAD_DIM // 4
            op = tl.arange(0, PACK2)
            if not IS_S4D_K:
                c0, c1 = tl.load(cb_k_ptr + 0), tl.load(cb_k_ptr + 1)
                c2, c3 = tl.load(cb_k_ptr + 2), tl.load(cb_k_ptr + 3)
            q0_f = tl.load(q_base + op[None, :] * 4 + 0, mask=mv2, other=0.0).to(tl.float32)
            q1_f = tl.load(q_base + op[None, :] * 4 + 1, mask=mv2, other=0.0).to(tl.float32)
            q2_f = tl.load(q_base + op[None, :] * 4 + 2, mask=mv2, other=0.0).to(tl.float32)
            q3_f = tl.load(q_base + op[None, :] * 4 + 3, mask=mv2, other=0.0).to(tl.float32)
            q0_f = tl.where((q0_f == q0_f) & (tl.abs(q0_f) < 1e30), q0_f, 0.0)
            q1_f = tl.where((q1_f == q1_f) & (tl.abs(q1_f) < 1e30), q1_f, 0.0)
            q2_f = tl.where((q2_f == q2_f) & (tl.abs(q2_f) < 1e30), q2_f, 0.0)
            q3_f = tl.where((q3_f == q3_f) & (tl.abs(q3_f) < 1e30), q3_f, 0.0)
            q_amax = tl.maximum(
                tl.maximum(tl.max(tl.abs(q0_f), axis=1), tl.max(tl.abs(q1_f), axis=1)),
                tl.maximum(tl.max(tl.abs(q2_f), axis=1), tl.max(tl.abs(q3_f), axis=1)),
            )
            q_sc = _row_fp16_scale(q_amax)
            inv_q_sc = (1.0 / q_sc)[:, None]
            q0 = (q0_f * inv_q_sc).to(tl.float16)
            q1 = (q1_f * inv_q_sc).to(tl.float16)
            q2 = (q2_f * inv_q_sc).to(tl.float16)
            q3 = (q3_f * inv_q_sc).to(tl.float16)
            eff_scale = (scale * q_sc)[:, None]
            acc0 = tl.zeros((BLOCK_M, PACK2), dtype=tl.float32)
            acc1 = tl.zeros((BLOCK_M, PACK2), dtype=tl.float32)
            acc2 = tl.zeros((BLOCK_M, PACK2), dtype=tl.float32)
            acc3 = tl.zeros((BLOCK_M, PACK2), dtype=tl.float32)

            if HAS_EXACT_SINKS and pid_s == 0:  # noqa: SIM102
                if has_seq_sink:
                    for st in tl.static_range(4):
                        if (st >= start_all) and (st < seq_len):
                            so = (
                                sink_slot * stride_sks
                                + st * stride_skt
                                + pid_kv * stride_skh
                            )
                            skp, svp = sink_k_ptr + so, sink_v_ptr + so
                            dot_s = (scale * q_sc) * tl.sum(
                                q0.to(tl.float32) * _ld32(skp, op, 4, 0)
                                + q1.to(tl.float32) * _ld32(skp, op, 4, 1)
                                + q2.to(tl.float32) * _ld32(skp, op, 4, 2)
                                + q3.to(tl.float32) * _ld32(skp, op, 4, 3),
                                axis=1,
                            )
                            alpha, ps, m_i, l_i = _sink_softmax(
                                dot_s,
                                st,
                                past_len,
                                q_step,
                                m_i,
                                l_i,
                                IS_MULTI_Q,
                                HAS_SW,
                                sw_rt,
                                CAUSAL,
                            )
                            a2, p2 = alpha[:, None], ps[:, None]
                            acc0 = acc0 * a2 + p2 * _ld32(svp, op, 4, 0)
                            acc1 = acc1 * a2 + p2 * _ld32(svp, op, 4, 1)
                            acc2 = acc2 * a2 + p2 * _ld32(svp, op, 4, 2)
                            acc3 = acc3 * a2 + p2 * _ld32(svp, op, 4, 3)

            if HAS_EXACT_TAIL and (SUB_BLK == TAIL_SUB_BLK_C) and pid_s == 0:  # noqa: SIM102
                if use_tail:
                    for tail_off in tl.static_range(
                        0, TAIL_RING_PAGES * TAIL_SUB_BLK_C, TILE_T
                    ):
                        if tail_off < tail_rem:
                            pos_t, valid_t, tk_b = _tail_addrs(
                                tail_off,
                                offs_t,
                                tail_start,
                                tail_rem,
                                start_all,
                                seq_len,
                                has_seq_sink,
                                tail_blk_table_ptr,
                                kv_bf16_ptr,
                                pid_b,
                                pid_kv,
                                n_tail_blks,
                                stride_ts,
                                stride_tt,
                                stride_th,
                                HAS_EXACT_SINKS,
                                toks_per_blk_rt,
                                stride_tbt_rt,
                                max_tbt_idx_rt,
                                IS_SINGLE_TAIL_BLK,
                            )
                            vt2 = valid_t[:, None]
                            dt = tl.dot(q0, tl.trans(_ld16(tk_b, op, 4, 0, vt2)))
                            dt = tl.dot(q1, tl.trans(_ld16(tk_b, op, 4, 1, vt2)), dt)
                            dt = tl.dot(q2, tl.trans(_ld16(tk_b, op, 4, 2, vt2)), dt)
                            dt = tl.dot(q3, tl.trans(_ld16(tk_b, op, 4, 3, vt2)), dt)
                            pt, alpha, m_i, l_i = _online_softmax_step(
                                eff_scale * dt,
                                valid_t,
                                pos_t,
                                past_len,
                                q_step,
                                m_i,
                                l_i,
                                IS_MULTI_Q,
                                HAS_SW,
                                sw_rt,
                                CAUSAL,
                            )
                            pt16, a2 = pt.to(tl.float16), alpha[:, None]
                            tv_b = tk_b + hk_rt * HEAD_DIM
                            acc0 = tl.dot(pt16, _ld16(tv_b, op, 4, 0, vt2), acc0 * a2)
                            acc1 = tl.dot(pt16, _ld16(tv_b, op, 4, 1, vt2), acc1 * a2)
                            acc2 = tl.dot(pt16, _ld16(tv_b, op, 4, 2, vt2), acc2 * a2)
                            acc3 = tl.dot(pt16, _ld16(tv_b, op, 4, 3, vt2), acc3 * a2)

            if HOIST_DC:
                for sub_idx in range(sub_lo, sub_hi):
                    sub_pos0 = sub_idx * SUB_BLK
                    blk_idx = sub_pos0 // BLOCK_SIZE
                    sub_in_blk = (sub_pos0 - blk_idx * BLOCK_SIZE) // SUB_BLK
                    blk_in_bt = (blk_idx >= 0) & (blk_idx < max_bt_cols)
                    blk_idx_safe = tl.where(blk_in_bt, blk_idx, 0)
                    phys_blk = tl.load(
                        block_table_ptr + pid_b * stride_btb + blk_idx_safe,
                        mask=blk_in_bt,
                        other=-1,
                    ).to(tl.int64)
                    blk_ok = blk_in_bt & (phys_blk >= 0) & (phys_blk < num_kv_blks)
                    phys_blk_safe = tl.where(blk_ok, phys_blk, 0)
                    sub_base = (
                        kv_sub_ptr
                        + phys_blk_safe * stride_cb
                        + sub_in_blk * stride_cs
                        + pid_kv * stride_ch
                    )
                    kmu_p = (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16))
                    q_dot_kmu = tl.sum(
                        q0.to(tl.float32) * _ld32_m(kmu_p, op, 4, 0, blk_ok)
                        + q1.to(tl.float32) * _ld32_m(kmu_p, op, 4, 1, blk_ok)
                        + q2.to(tl.float32) * _ld32_m(kmu_p, op, 4, 2, blk_ok)
                        + q3.to(tl.float32) * _ld32_m(kmu_p, op, 4, 3, blk_ok),
                        axis=1,
                    )
                    pgs_sub = tl.zeros((BLOCK_M,), dtype=tl.float32)
                    for ti in range(0, TILES_PER_SUB):
                        sub_off0 = ti * TILE_T
                        pos = sub_pos0 + sub_off0 + offs_t
                        valid = (pos >= start_all) & (pos < quant_end) & blk_ok
                        if HAS_EXACT_SINKS:  # noqa: SIM102
                            if has_seq_sink:
                                valid = valid & (pos >= 4)
                        k_sc, g_k = _decode_sc_gate_i16(
                            tl.load(
                                (sub_base + KSC_OFF).to(tl.pointer_type(tl.int16))
                                + sub_off0
                                + offs_t,
                                mask=valid,
                                other=0,
                            )
                        )
                        if IS_S4D_K:
                            kv0, kv1, kv2, kv3 = _unpack_4way_s4d_2b_swar_fp16(
                                sub_base, 0, sub_off0, offs_t, op, valid, cb_k_ptr, HEAD_DIM
                            )
                        else:
                            kv0, kv1, kv2, kv3 = _unpack_4way_2b(
                                sub_base,
                                0,
                                sub_off0,
                                offs_t,
                                op,
                                valid,
                                c0,
                                c1,
                                c2,
                                c3,
                                HEAD_DIM,
                            )
                        dz = tl.dot(q0, tl.trans(kv0))
                        dz = tl.dot(q1, tl.trans(kv1), dz)
                        dz = tl.dot(q2, tl.trans(kv2), dz)
                        dz = tl.dot(q3, tl.trans(kv3), dz)
                        p, alpha, m_i, l_i = _online_softmax_step(
                            eff_scale
                            * (
                                dz * k_sc[None, :]
                                + tl.where(g_k[None, :] > 0.0, q_dot_kmu[:, None], 0.0)
                            ),
                            valid,
                            pos,
                            past_len,
                            q_step,
                            m_i,
                            l_i,
                            IS_MULTI_Q,
                            HAS_SW,
                            sw_rt,
                            CAUSAL,
                        )
                        v_sc, g_v = _decode_sc_gate_i16(
                            tl.load(
                                (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16))
                                + sub_off0
                                + offs_t,
                                mask=valid,
                                other=0,
                            )
                        )
                        pw = p * v_sc[None, :]
                        pw_max = tl.max(pw, axis=1)
                        pv_sc = tl.where(
                            (pw_max > 0.0) & (pw_max < 1e-2),
                            tl.maximum(pw_max / 16384.0, 1e-10),
                            1.0,
                        )
                        inv_pv_sc = 1.0 / pv_sc
                        pv = (pw * inv_pv_sc[:, None]).to(tl.float16)
                        a2s = (alpha * inv_pv_sc)[:, None]
                        if IS_S4D_V:
                            vv0, vv1, vv2, vv3 = _unpack_4way_s4d_2b_swar_fp16(
                                sub_base, V_OFF, sub_off0, offs_t, op, valid, cb_v_ptr, HEAD_DIM
                            )
                        else:
                            vv0, vv1, vv2, vv3 = _unpack_4way_2b(
                                sub_base,
                                V_OFF,
                                sub_off0,
                                offs_t,
                                op,
                                valid,
                                c0,
                                c1,
                                c2,
                                c3,
                                HEAD_DIM,
                            )
                        acc0 = tl.dot(pv, vv0, acc0 * a2s) * pv_sc[:, None]
                        acc1 = tl.dot(pv, vv1, acc1 * a2s) * pv_sc[:, None]
                        acc2 = tl.dot(pv, vv2, acc2 * a2s) * pv_sc[:, None]
                        acc3 = tl.dot(pv, vv3, acc3 * a2s) * pv_sc[:, None]
                        pgs_sub = pgs_sub * alpha + tl.sum(p * g_v[None, :], axis=1)
                    pgs = pgs_sub[:, None]
                    vmu_p = (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16))
                    acc0 += tl.where(pgs > 0.0, pgs * _ld32_m(vmu_p, op, 4, 0, blk_ok), 0.0)
                    acc1 += tl.where(pgs > 0.0, pgs * _ld32_m(vmu_p, op, 4, 1, blk_ok), 0.0)
                    acc2 += tl.where(pgs > 0.0, pgs * _ld32_m(vmu_p, op, 4, 2, blk_ok), 0.0)
                    acc3 += tl.where(pgs > 0.0, pgs * _ld32_m(vmu_p, op, 4, 3, blk_ok), 0.0)
            else:
                for tile_idx in range(tile_lo, tile_hi):
                    pos, valid, sub_off0, sub_base, blk_ok = _quant_tile_meta(
                        tile_idx,
                        offs_t,
                        start_all,
                        quant_end,
                        has_seq_sink,
                        bt_row_ptr,
                        kv_h_ptr,
                        max_bt_cols,
                        num_kv_blks,
                        stride_cb,
                        stride_cs,
                        TILE_T,
                        BLOCK_SIZE,
                        SUB_BLK,
                        HAS_EXACT_SINKS,
                        HAS_SW,
                    )
                    kmu_p = (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16))
                    q_dot_kmu = tl.sum(
                        q0.to(tl.float32) * _ld32_m(kmu_p, op, 4, 0, blk_ok)
                        + q1.to(tl.float32) * _ld32_m(kmu_p, op, 4, 1, blk_ok)
                        + q2.to(tl.float32) * _ld32_m(kmu_p, op, 4, 2, blk_ok)
                        + q3.to(tl.float32) * _ld32_m(kmu_p, op, 4, 3, blk_ok),
                        axis=1,
                    )
                    k_sc, g_k = _decode_sc_gate_i16(
                        tl.load(
                            (sub_base + KSC_OFF).to(tl.pointer_type(tl.int16))
                            + sub_off0
                            + offs_t,
                            mask=valid,
                            other=0,
                        )
                    )
                    if IS_S4D_K:
                        kv0, kv1, kv2, kv3 = _unpack_4way_s4d_2b_swar_fp16(
                            sub_base, 0, sub_off0, offs_t, op, valid, cb_k_ptr, HEAD_DIM
                        )
                    else:
                        kv0, kv1, kv2, kv3 = _unpack_4way_2b(
                            sub_base,
                            0,
                            sub_off0,
                            offs_t,
                            op,
                            valid,
                            c0,
                            c1,
                            c2,
                            c3,
                            HEAD_DIM,
                        )
                    dz = tl.dot(q0, tl.trans(kv0))
                    dz = tl.dot(q1, tl.trans(kv1), dz)
                    dz = tl.dot(q2, tl.trans(kv2), dz)
                    dz = tl.dot(q3, tl.trans(kv3), dz)
                    p, alpha, m_i, l_i = _online_softmax_step(
                        eff_scale
                        * (
                            dz * k_sc[None, :]
                            + tl.where(g_k[None, :] > 0.0, q_dot_kmu[:, None], 0.0)
                        ),
                        valid,
                        pos,
                        past_len,
                        q_step,
                        m_i,
                        l_i,
                        IS_MULTI_Q,
                        HAS_SW,
                        sw_rt,
                        CAUSAL,
                    )
                    v_sc, g_v = _decode_sc_gate_i16(
                        tl.load(
                            (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16))
                            + sub_off0
                            + offs_t,
                            mask=valid,
                            other=0,
                        )
                    )
                    pw = p * v_sc[None, :]
                    pw_max = tl.max(pw, axis=1)
                    pv_sc = tl.where(
                        (pw_max > 0.0) & (pw_max < 1e-2),
                        tl.maximum(pw_max / 16384.0, 1e-10),
                        1.0,
                    )
                    inv_pv_sc = 1.0 / pv_sc
                    pv = (pw * inv_pv_sc[:, None]).to(tl.float16)
                    a2s = (alpha * inv_pv_sc)[:, None]
                    if IS_S4D_V:
                        vv0, vv1, vv2, vv3 = _unpack_4way_s4d_2b_swar_fp16(
                            sub_base, V_OFF, sub_off0, offs_t, op, valid, cb_v_ptr, HEAD_DIM
                        )
                    else:
                        vv0, vv1, vv2, vv3 = _unpack_4way_2b(
                            sub_base,
                            V_OFF,
                            sub_off0,
                            offs_t,
                            op,
                            valid,
                            c0,
                            c1,
                            c2,
                            c3,
                            HEAD_DIM,
                        )
                    acc0 = tl.dot(pv, vv0, acc0 * a2s) * pv_sc[:, None]
                    acc1 = tl.dot(pv, vv1, acc1 * a2s) * pv_sc[:, None]
                    acc2 = tl.dot(pv, vv2, acc2 * a2s) * pv_sc[:, None]
                    acc3 = tl.dot(pv, vv3, acc3 * a2s) * pv_sc[:, None]
                    pgs = tl.sum(p * g_v[None, :], axis=1)[:, None]
                    vmu_p = (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16))
                    acc0 += tl.where(pgs > 0.0, pgs * _ld32_m(vmu_p, op, 4, 0, blk_ok), 0.0)
                    acc1 += tl.where(pgs > 0.0, pgs * _ld32_m(vmu_p, op, 4, 1, blk_ok), 0.0)
                    acc2 += tl.where(pgs > 0.0, pgs * _ld32_m(vmu_p, op, 4, 2, blk_ok), 0.0)
                    acc3 += tl.where(pgs > 0.0, pgs * _ld32_m(vmu_p, op, 4, 3, blk_ok), 0.0)

            inv_l = (1.0 / tl.maximum(l_i, 1e-12))[:, None]
            mo_dt: tl.constexpr = mid_o_ptr.dtype.element_ty
            tl.store(mo_base + op[None, :] * 4 + 0, _cast_out_clamped(acc0 * inv_l, mo_dt), mask=mv2)
            tl.store(mo_base + op[None, :] * 4 + 1, _cast_out_clamped(acc1 * inv_l, mo_dt), mask=mv2)
            tl.store(mo_base + op[None, :] * 4 + 2, _cast_out_clamped(acc2 * inv_l, mo_dt), mask=mv2)
            tl.store(mo_base + op[None, :] * 4 + 3, _cast_out_clamped(acc3 * inv_l, mo_dt), mask=mv2)
        elif IS_SYM_FAST:
            HALF_D: tl.constexpr = HEAD_DIM // 2
            MM_DT: tl.constexpr = cb_k_ptr.dtype.element_ty
            USE_BF16_MM: tl.constexpr = MM_DT == tl.bfloat16
            op = tl.arange(0, HALF_D)
            q0_f = tl.load(q_base + op[None, :] * 2 + 0, mask=mv2, other=0.0).to(tl.float32)
            q1_f = tl.load(q_base + op[None, :] * 2 + 1, mask=mv2, other=0.0).to(tl.float32)
            if USE_BF16_MM:
                q0 = (
                    tl.where((q0_f == q0_f) & (tl.abs(q0_f) < 1e30), q0_f, 0.0) * scale
                ).to(tl.bfloat16)
                q1 = (
                    tl.where((q1_f == q1_f) & (tl.abs(q1_f) < 1e30), q1_f, 0.0) * scale
                ).to(tl.bfloat16)
            else:
                q0_f = tl.where((q0_f == q0_f) & (tl.abs(q0_f) < 1e30), q0_f * scale, 0.0)
                q1_f = tl.where((q1_f == q1_f) & (tl.abs(q1_f) < 1e30), q1_f * scale, 0.0)
                q_amax = tl.maximum(
                    tl.max(tl.abs(q0_f), axis=1), tl.max(tl.abs(q1_f), axis=1)
                )
                q_sc = _row_fp16_scale(q_amax)
                inv_q_sc = (1.0 / q_sc)[:, None]
                q0 = (q0_f * inv_q_sc).to(tl.float16)
                q1 = (q1_f * inv_q_sc).to(tl.float16)
                eff_scale_1d = q_sc
                eff_scale = q_sc[:, None]
            acc0 = tl.zeros((BLOCK_M, HALF_D), dtype=tl.float32)
            acc1 = tl.zeros((BLOCK_M, HALF_D), dtype=tl.float32)

            if HAS_EXACT_SINKS and pid_s == 0:  # noqa: SIM102
                if has_seq_sink:
                    for st in tl.static_range(4):
                        if (st >= start_all) and (st < seq_len):
                            so = (
                                sink_slot * stride_sks
                                + st * stride_skt
                                + pid_kv * stride_skh
                            )
                            skp, svp = sink_k_ptr + so, sink_v_ptr + so
                            dot_s = tl.sum(
                                q0.to(tl.float32) * _ld32(skp, op, 2, 0)
                                + q1.to(tl.float32) * _ld32(skp, op, 2, 1),
                                axis=1,
                            )
                            if not USE_BF16_MM:
                                dot_s = eff_scale_1d * dot_s
                            alpha, ps, m_i, l_i = _sink_softmax(
                                dot_s,
                                st,
                                past_len,
                                q_step,
                                m_i,
                                l_i,
                                IS_MULTI_Q,
                                HAS_SW,
                                sw_rt,
                                CAUSAL,
                            )
                            a2, p2 = alpha[:, None], ps[:, None]
                            acc0 = acc0 * a2 + p2 * _ld32(svp, op, 2, 0)
                            acc1 = acc1 * a2 + p2 * _ld32(svp, op, 2, 1)

            if HAS_EXACT_TAIL and (SUB_BLK == TAIL_SUB_BLK_C) and pid_s == 0:  # noqa: SIM102
                if use_tail:
                    for tail_off in tl.static_range(
                        0, TAIL_RING_PAGES * TAIL_SUB_BLK_C, TILE_T
                    ):
                        if tail_off < tail_rem:
                            pos_t, valid_t, tk_b = _tail_addrs(
                                tail_off,
                                offs_t,
                                tail_start,
                                tail_rem,
                                start_all,
                                seq_len,
                                has_seq_sink,
                                tail_blk_table_ptr,
                                kv_bf16_ptr,
                                pid_b,
                                pid_kv,
                                n_tail_blks,
                                stride_ts,
                                stride_tt,
                                stride_th,
                                HAS_EXACT_SINKS,
                                toks_per_blk_rt,
                                stride_tbt_rt,
                                max_tbt_idx_rt,
                                IS_SINGLE_TAIL_BLK,
                            )
                            vt2 = valid_t[:, None]
                            if USE_BF16_MM:
                                dt = tl.dot(
                                    q1,
                                    tl.trans(_ld_bf16(tk_b, op, 2, 1, vt2)),
                                    tl.dot(q0, tl.trans(_ld_bf16(tk_b, op, 2, 0, vt2))),
                                )
                            else:
                                dt = tl.dot(
                                    q1,
                                    tl.trans(_ld16(tk_b, op, 2, 1, vt2)),
                                    tl.dot(q0, tl.trans(_ld16(tk_b, op, 2, 0, vt2))),
                                )
                            dt_s = dt if USE_BF16_MM else (eff_scale * dt)
                            pt, alpha, m_i, l_i = _online_softmax_step(
                                dt_s,
                                valid_t,
                                pos_t,
                                past_len,
                                q_step,
                                m_i,
                                l_i,
                                IS_MULTI_Q,
                                HAS_SW,
                                sw_rt,
                                CAUSAL,
                            )
                            a2 = alpha[:, None]
                            tv_b = tk_b + hk_rt * HEAD_DIM
                            if USE_BF16_MM:
                                pt16 = pt.to(tl.bfloat16)
                                acc0 = tl.dot(pt16, _ld_bf16(tv_b, op, 2, 0, vt2), acc0 * a2)
                                acc1 = tl.dot(pt16, _ld_bf16(tv_b, op, 2, 1, vt2), acc1 * a2)
                            else:
                                pt16 = pt.to(tl.float16)
                                acc0 = tl.dot(pt16, _ld16(tv_b, op, 2, 0, vt2), acc0 * a2)
                                acc1 = tl.dot(pt16, _ld16(tv_b, op, 2, 1, vt2), acc1 * a2)

            if HOIST_DC:
                for sub_idx in range(sub_lo, sub_hi):
                    sub_pos0 = sub_idx * SUB_BLK
                    blk_idx = sub_pos0 // BLOCK_SIZE
                    sub_in_blk = (sub_pos0 - blk_idx * BLOCK_SIZE) // SUB_BLK
                    blk_in_bt = (blk_idx >= 0) & (blk_idx < max_bt_cols)
                    blk_idx_safe = tl.where(blk_in_bt, blk_idx, 0)
                    phys_blk = tl.load(
                        block_table_ptr + pid_b * stride_btb + blk_idx_safe,
                        mask=blk_in_bt,
                        other=-1,
                    ).to(tl.int64)
                    blk_ok = blk_in_bt & (phys_blk >= 0) & (phys_blk < num_kv_blks)
                    phys_blk_safe = tl.where(blk_ok, phys_blk, 0)
                    sub_base = (
                        kv_sub_ptr
                        + phys_blk_safe * stride_cb
                        + sub_in_blk * stride_cs
                        + pid_kv * stride_ch
                    )
                    kmu_p = (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16))
                    q_dot_kmu = tl.sum(
                        q0.to(tl.float32) * _ld32(kmu_p, op, 2, 0)
                        + q1.to(tl.float32) * _ld32(kmu_p, op, 2, 1),
                        axis=1,
                    )
                    pgs_sub = tl.zeros((BLOCK_M,), dtype=tl.float32)
                    for ti in range(0, TILES_PER_SUB):
                        sub_off0 = ti * TILE_T
                        pos = sub_pos0 + sub_off0 + offs_t
                        valid = (pos >= start_all) & (pos < quant_end) & blk_ok
                        if HAS_EXACT_SINKS:  # noqa: SIM102
                            if has_seq_sink:
                                valid = valid & (pos >= 4)
                        k_sc, g_k = _decode_sc_gate_i16(
                            tl.load(
                                (sub_base + KSC_OFF).to(tl.pointer_type(tl.int16))
                                + sub_off0
                                + offs_t,
                                mask=valid,
                                other=0,
                            )
                        )
                        kv0, kv1 = _unpack_2way(
                            sub_base, 0, sub_off0, offs_t, op, valid, cb_k_ptr, HEAD_DIM, K_BITS
                        )
                        dz = tl.dot(q1, tl.trans(kv1), tl.dot(q0, tl.trans(kv0)))
                        logits_h = dz * k_sc[None, :] + tl.where(
                            g_k[None, :] > 0.0, q_dot_kmu[:, None], 0.0
                        )
                        if not USE_BF16_MM:
                            logits_h = eff_scale * logits_h
                        p, alpha, m_i, l_i = _online_softmax_step(
                            logits_h,
                            valid,
                            pos,
                            past_len,
                            q_step,
                            m_i,
                            l_i,
                            IS_MULTI_Q,
                            HAS_SW,
                            sw_rt,
                            CAUSAL,
                        )
                        v_sc, g_v = _decode_sc_gate_i16(
                            tl.load(
                                (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16))
                                + sub_off0
                                + offs_t,
                                mask=valid,
                                other=0,
                            )
                        )
                        vv0, vv1 = _unpack_2way(
                            sub_base, V_OFF, sub_off0, offs_t, op, valid, cb_k_ptr, HEAD_DIM, V_BITS
                        )
                        if USE_BF16_MM:
                            pv, a2 = (p * v_sc[None, :]).to(tl.bfloat16), alpha[:, None]
                            acc0 = tl.dot(pv, vv0, acc0 * a2)
                            acc1 = tl.dot(pv, vv1, acc1 * a2)
                        else:
                            pw = p * v_sc[None, :]
                            pw_max = tl.max(pw, axis=1)
                            pv_sc = tl.where(
                                (pw_max > 0.0) & (pw_max < 1e-2),
                                tl.maximum(pw_max / 16384.0, 1e-10),
                                1.0,
                            )
                            inv_pv_sc = 1.0 / pv_sc
                            pv = (pw * inv_pv_sc[:, None]).to(tl.float16)
                            a2s = (alpha * inv_pv_sc)[:, None]
                            acc0 = tl.dot(pv, vv0, acc0 * a2s) * pv_sc[:, None]
                            acc1 = tl.dot(pv, vv1, acc1 * a2s) * pv_sc[:, None]
                        pgs_sub = pgs_sub * alpha + tl.sum(p * g_v[None, :], axis=1)
                    pgs = pgs_sub[:, None]
                    vmu_p = (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16))
                    acc0 += tl.where(pgs > 0.0, pgs * _ld32_m(vmu_p, op, 2, 0, blk_ok), 0.0)
                    acc1 += tl.where(pgs > 0.0, pgs * _ld32_m(vmu_p, op, 2, 1, blk_ok), 0.0)
            else:
                for tile_idx in range(tile_lo, tile_hi):
                    pos, valid, sub_off0, sub_base, blk_ok = _quant_tile_meta(
                        tile_idx,
                        offs_t,
                        start_all,
                        quant_end,
                        has_seq_sink,
                        bt_row_ptr,
                        kv_h_ptr,
                        max_bt_cols,
                        num_kv_blks,
                        stride_cb,
                        stride_cs,
                        TILE_T,
                        BLOCK_SIZE,
                        SUB_BLK,
                        HAS_EXACT_SINKS,
                        HAS_SW,
                    )
                    kmu_p = (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16))
                    q_dot_kmu = tl.sum(
                        q0.to(tl.float32) * _ld32(kmu_p, op, 2, 0)
                        + q1.to(tl.float32) * _ld32(kmu_p, op, 2, 1),
                        axis=1,
                    )
                    k_sc, g_k = _decode_sc_gate_i16(
                        tl.load(
                            (sub_base + KSC_OFF).to(tl.pointer_type(tl.int16))
                            + sub_off0
                            + offs_t,
                            mask=valid,
                            other=0,
                        )
                    )
                    kv0, kv1 = _unpack_2way(
                        sub_base, 0, sub_off0, offs_t, op, valid, cb_k_ptr, HEAD_DIM, K_BITS
                    )
                    dz = tl.dot(q1, tl.trans(kv1), tl.dot(q0, tl.trans(kv0)))
                    logits_t = dz * k_sc[None, :] + tl.where(
                        g_k[None, :] > 0.0, q_dot_kmu[:, None], 0.0
                    )
                    if not USE_BF16_MM:
                        logits_t = eff_scale * logits_t
                    p, alpha, m_i, l_i = _online_softmax_step(
                        logits_t,
                        valid,
                        pos,
                        past_len,
                        q_step,
                        m_i,
                        l_i,
                        IS_MULTI_Q,
                        HAS_SW,
                        sw_rt,
                        CAUSAL,
                    )
                    v_sc, g_v = _decode_sc_gate_i16(
                        tl.load(
                            (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16))
                            + sub_off0
                            + offs_t,
                            mask=valid,
                            other=0,
                        )
                    )
                    if USE_BF16_MM:
                        pv, a2 = (p * v_sc[None, :]).to(tl.bfloat16), alpha[:, None]
                        vv0, vv1 = _unpack_2way(
                            sub_base, V_OFF, sub_off0, offs_t, op, valid, cb_k_ptr, HEAD_DIM, V_BITS
                        )
                        acc0 = tl.dot(pv, vv0, acc0 * a2)
                        acc1 = tl.dot(pv, vv1, acc1 * a2)
                        pgs = tl.sum(p * g_v[None, :], axis=1)[:, None]
                    else:
                        pgs = tl.sum(p * g_v[None, :], axis=1)[:, None]
                        pw = p * v_sc[None, :]
                        pw_max = tl.max(pw, axis=1)
                        pv_sc = tl.where(
                            (pw_max > 0.0) & (pw_max < 1e-2),
                            tl.maximum(pw_max / 16384.0, 1e-10),
                            1.0,
                        )
                        inv_pv_sc = 1.0 / pv_sc
                        pv = (pw * inv_pv_sc[:, None]).to(tl.float16)
                        a2s = (alpha * inv_pv_sc)[:, None]
                        vv0, vv1 = _unpack_2way(
                            sub_base, V_OFF, sub_off0, offs_t, op, valid, cb_k_ptr, HEAD_DIM, V_BITS
                        )
                        acc0 = tl.dot(pv, vv0, acc0 * a2s) * pv_sc[:, None]
                        acc1 = tl.dot(pv, vv1, acc1 * a2s) * pv_sc[:, None]
                    vmu_p = (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16))
                    acc0 += tl.where(pgs > 0.0, pgs * _ld32(vmu_p, op, 2, 0), 0.0)
                    acc1 += tl.where(pgs > 0.0, pgs * _ld32(vmu_p, op, 2, 1), 0.0)

            inv_l = (1.0 / tl.maximum(l_i, 1e-12))[:, None]
            mo_dt: tl.constexpr = mid_o_ptr.dtype.element_ty
            tl.store(mo_base + op[None, :] * 2 + 0, _cast_out_clamped(acc0 * inv_l, mo_dt), mask=mv2)
            tl.store(mo_base + op[None, :] * 2 + 1, _cast_out_clamped(acc1 * inv_l, mo_dt), mask=mv2)
        else:
            # Unified full-width FP16 path: asymmetric K/V (4b2b, 4b_s4d2b, 3b2b, 4b3b, 5b4b)
            # + 3-bit + Causal Anchor-Page P=16 DC mode + FP64-reanchored Dual-Band DC
            offs_d = tl.arange(0, HEAD_DIM)
            q_raw = tl.load(q_base + offs_d[None, :], mask=mv2, other=0.0).to(tl.float32)
            q_raw = tl.where((q_raw == q_raw) & (tl.abs(q_raw) < 1e30), q_raw, 0.0)
            q_sc = _row_fp16_scale(tl.max(tl.abs(q_raw), axis=1))
            q_f16 = (q_raw / q_sc[:, None]).to(tl.float16)
            eff_scale = (scale * q_sc)[:, None]
            acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
            if HAS_DUAL_BAND:
                offs_db = tl.arange(0, 16)
                db_base = (
                    pid_b * stride_dbb
                    + q_step[:, None] * stride_dbq
                    + q_heads[:, None] * stride_dbh
                )
                db_a = tl.load(db_a_ptr + db_base + offs_db[None, :], mask=mv2, other=0.0).to(tl.float32)
                db_b = tl.load(db_b_ptr + db_base + offs_db[None, :], mask=mv2, other=0.0).to(tl.float32)
                db_w64 = tl.load(db_omega_ptr + offs_db).to(tl.float64)

            if HAS_EXACT_SINKS and pid_s == 0:  # noqa: SIM102
                if has_seq_sink:
                    for st in tl.static_range(4):
                        if (st >= start_all) and (st < seq_len):
                            so = (
                                sink_slot * stride_sks
                                + st * stride_skt
                                + pid_kv * stride_skh
                            )
                            sk_v = tl.load(sink_k_ptr + so + offs_d).to(tl.float32)
                            sv_v = tl.load(sink_v_ptr + so + offs_d).to(tl.float32)
                            dot_s = (scale * q_sc) * tl.sum(
                                q_f16.to(tl.float32) * sk_v[None, :], axis=1
                            )
                            if HAS_DUAL_BAND:
                                dot_s = dot_s + _dual_band_pos_addback(
                                    db_a, db_b, db_w64, st, pos_offset
                                )
                            alpha, ps, m_i, l_i = _sink_softmax(
                                dot_s,
                                st,
                                past_len,
                                q_step,
                                m_i,
                                l_i,
                                IS_MULTI_Q,
                                HAS_SW,
                                sw_rt,
                                CAUSAL,
                            )
                            acc = acc * alpha[:, None] + ps[:, None] * sv_v[None, :]

            if HAS_EXACT_TAIL and (SUB_BLK == TAIL_SUB_BLK_C) and pid_s == 0:  # noqa: SIM102
                if use_tail:
                    for tail_off in tl.static_range(
                        0, TAIL_RING_PAGES * TAIL_SUB_BLK_C, TILE_T
                    ):
                        if tail_off < tail_rem:
                            pos_t, valid_t, tk_b = _tail_addrs(
                                tail_off,
                                offs_t,
                                tail_start,
                                tail_rem,
                                start_all,
                                seq_len,
                                has_seq_sink,
                                tail_blk_table_ptr,
                                kv_bf16_ptr,
                                pid_b,
                                pid_kv,
                                n_tail_blks,
                                stride_ts,
                                stride_tt,
                                stride_th,
                                HAS_EXACT_SINKS,
                                toks_per_blk_rt,
                                stride_tbt_rt,
                                max_tbt_idx_rt,
                                IS_SINGLE_TAIL_BLK,
                            )
                            vt2 = valid_t[:, None]
                            tk_raw = tl.load(
                                tk_b + offs_d[None, :], mask=vt2, other=0.0
                            ).to(tl.float32)
                            tk_raw = tl.where((tk_raw == tk_raw) & (tl.abs(tk_raw) < 1e30), tk_raw, 0.0)
                            tk_sc = _row_fp16_scale(tl.max(tl.abs(tk_raw)))
                            tk_16 = (tk_raw / tk_sc).to(tl.float16)
                            dt = (eff_scale * tk_sc) * tl.dot(
                                q_f16, tl.trans(tk_16), out_dtype=tl.float32
                            )
                            if HAS_DUAL_BAND:
                                dt = dt + _dual_band_tile_addback(
                                    db_a, db_b, db_w64, pos_t, pos_offset
                                )
                            pt, alpha, m_i, l_i = _online_softmax_step(
                                dt,
                                valid_t,
                                pos_t,
                                past_len,
                                q_step,
                                m_i,
                                l_i,
                                IS_MULTI_Q,
                                HAS_SW,
                                sw_rt,
                                CAUSAL,
                            )
                            tv_b = tk_b + hk_rt * HEAD_DIM
                            tv_raw = tl.load(
                                tv_b + offs_d[None, :], mask=vt2, other=0.0
                            ).to(tl.float32)
                            tv_raw = tl.where((tv_raw == tv_raw) & (tl.abs(tv_raw) < 1e30), tv_raw, 0.0)
                            tv_sc = _row_fp16_scale(tl.max(tl.abs(tv_raw)))
                            tv_16 = (tv_raw / tv_sc).to(tl.float16)
                            acc = acc * alpha[:, None] + (
                                tl.dot(pt.to(tl.float16), tv_16, out_dtype=tl.float32)
                                * tv_sc
                            )

            if HOIST_DC:
                for sub_idx in range(sub_lo, sub_hi):
                    sub_pos0 = sub_idx * SUB_BLK
                    blk_idx = sub_pos0 // BLOCK_SIZE
                    sub_in_blk = (sub_pos0 - blk_idx * BLOCK_SIZE) // SUB_BLK
                    blk_in_bt = (blk_idx >= 0) & (blk_idx < max_bt_cols)
                    blk_idx_safe = tl.where(blk_in_bt, blk_idx, 0)
                    phys_blk = tl.load(
                        block_table_ptr + pid_b * stride_btb + blk_idx_safe,
                        mask=blk_in_bt,
                        other=-1,
                    ).to(tl.int64)
                    blk_ok = blk_in_bt & (phys_blk >= 0) & (phys_blk < num_kv_blks)
                    phys_blk_safe = tl.where(blk_ok, phys_blk, 0)
                    sub_base = (
                        kv_sub_ptr
                        + phys_blk_safe * stride_cb
                        + sub_in_blk * stride_cs
                        + pid_kv * stride_ch
                    )
                    k_mu = tl.load(
                        (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d,
                        mask=blk_ok,
                        other=0.0,
                    ).to(tl.float32)
                    q_dot_kmu = tl.sum(q_f16.to(tl.float32) * k_mu[None, :], axis=1)
                    pgs_sub = tl.zeros((BLOCK_M,), dtype=tl.float32)
                    for ti in range(0, TILES_PER_SUB):
                        sub_off0 = ti * TILE_T
                        pos = sub_pos0 + sub_off0 + offs_t
                        valid = (pos >= start_all) & (pos < quant_end) & blk_ok
                        if HAS_EXACT_SINKS:  # noqa: SIM102
                            if has_seq_sink:
                                valid = valid & (pos >= 4)
                        k_sc, g_k = _decode_sc_gate_i16(
                            tl.load(
                                (sub_base + KSC_OFF).to(tl.pointer_type(tl.int16))
                                + sub_off0
                                + offs_t,
                                mask=valid,
                                other=0,
                            )
                        )
                        k_tile = _unpack_side_fp16_tile(
                            sub_base,
                            0,
                            sub_off0,
                            offs_t,
                            valid,
                            cb_k_ptr,
                            HEAD_DIM,
                            K_BITS,
                            IS_S4D=IS_S4D_K,
                        )
                        dz = tl.dot(q_f16, tl.trans(k_tile), out_dtype=tl.float32)
                        tile_logits = eff_scale * (
                            dz * k_sc[None, :]
                            + tl.where(g_k[None, :] > 0.0, q_dot_kmu[:, None], 0.0)
                        )
                        if HAS_DUAL_BAND:
                            tile_logits = tile_logits + _dual_band_tile_addback(
                                db_a, db_b, db_w64, pos, pos_offset
                            )
                        p, alpha, m_i, l_i = _online_softmax_step(
                            tile_logits,
                            valid,
                            pos,
                            past_len,
                            q_step,
                            m_i,
                            l_i,
                            IS_MULTI_Q,
                            HAS_SW,
                            sw_rt,
                            CAUSAL,
                        )
                        v_sc, g_v = _decode_sc_gate_i16(
                            tl.load(
                                (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16))
                                + sub_off0
                                + offs_t,
                                mask=valid,
                                other=0,
                            )
                        )
                        pw = p * v_sc[None, :]
                        pw_max = tl.max(pw, axis=1)
                        pv_sc = tl.where(
                            (pw_max > 0.0) & (pw_max < 1e-2),
                            tl.maximum(pw_max / 16384.0, 1e-10),
                            1.0,
                        )
                        inv_pv_sc = 1.0 / pv_sc
                        pv = (pw * inv_pv_sc[:, None]).to(tl.float16)
                        acc = _pv_dot_side_fp16(
                            pv,
                            pv_sc,
                            inv_pv_sc,
                            acc,
                            alpha,
                            sub_base,
                            V_OFF,
                            sub_off0,
                            offs_t,
                            valid,
                            cb_v_ptr,
                            HEAD_DIM,
                            V_BITS,
                            TILE_T,
                            IS_S4D=IS_S4D_V,
                        )
                        pgs_sub = pgs_sub * alpha + tl.sum(p * g_v[None, :], axis=1)
                    pgs = pgs_sub[:, None]
                    v_mu = tl.load(
                        (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d,
                        mask=blk_ok,
                        other=0.0,
                    ).to(tl.float32)
                    acc += tl.where(pgs > 0.0, pgs * v_mu[None, :], 0.0)
            else:
                for tile_idx in range(tile_lo, tile_hi):
                    pos, valid, sub_off0, sub_base, blk_ok = _quant_tile_meta(
                        tile_idx,
                        offs_t,
                        start_all,
                        quant_end,
                        has_seq_sink,
                        bt_row_ptr,
                        kv_h_ptr,
                        max_bt_cols,
                        num_kv_blks,
                        stride_cb,
                        stride_cs,
                        TILE_T,
                        BLOCK_SIZE,
                        SUB_BLK,
                        HAS_EXACT_SINKS,
                        HAS_SW,
                    )
                    if HAS_ANCHOR_DC:
                        anc_blk_idx = (tile_idx * TILE_T // BLOCK_SIZE) & (~ANCHOR_MACRO_MASK)
                        anc_in_bt = (anc_blk_idx >= 0) & (anc_blk_idx < max_bt_cols)
                        anc_idx_safe = tl.where(anc_in_bt, anc_blk_idx, 0)
                        phys_anc = tl.load(
                            block_table_ptr + pid_b * stride_btb + anc_idx_safe,
                            mask=anc_in_bt,
                            other=-1,
                        ).to(tl.int64)
                        anc_ok = anc_in_bt & (phys_anc >= 0) & (phys_anc < num_adc_blks)
                        phys_anc_safe = tl.where(anc_ok, phys_anc, 0)
                        k_mu = tl.load(
                            anchor_dc_ptr
                            + phys_anc_safe * stride_adb
                            + pid_kv * stride_adh
                            + offs_d,
                            mask=anc_ok,
                            other=0.0,
                        ).to(tl.float32)
                    else:
                        k_mu = tl.load(
                            (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d,
                            mask=blk_ok,
                            other=0.0,
                        ).to(tl.float32)
                    q_dot_kmu = tl.sum(q_f16.to(tl.float32) * k_mu[None, :], axis=1)
                    k_sc, g_k = _decode_sc_gate_i16(
                        tl.load(
                            (sub_base + KSC_OFF).to(tl.pointer_type(tl.int16))
                            + sub_off0
                            + offs_t,
                            mask=valid,
                            other=0,
                        )
                    )
                    k_tile = _unpack_side_fp16_tile(
                        sub_base,
                        0,
                        sub_off0,
                        offs_t,
                        valid,
                        cb_k_ptr,
                        HEAD_DIM,
                        K_BITS,
                        IS_S4D=IS_S4D_K,
                    )
                    dz = tl.dot(q_f16, tl.trans(k_tile), out_dtype=tl.float32)
                    tile_logits = eff_scale * (
                        dz * k_sc[None, :]
                        + tl.where(g_k[None, :] > 0.0, q_dot_kmu[:, None], 0.0)
                    )
                    if HAS_DUAL_BAND:
                        tile_logits = tile_logits + _dual_band_tile_addback(
                            db_a, db_b, db_w64, pos, pos_offset
                        )
                    p, alpha, m_i, l_i = _online_softmax_step(
                        tile_logits,
                        valid,
                        pos,
                        past_len,
                        q_step,
                        m_i,
                        l_i,
                        IS_MULTI_Q,
                        HAS_SW,
                        sw_rt,
                        CAUSAL,
                    )
                    v_sc, g_v = _decode_sc_gate_i16(
                        tl.load(
                            (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16))
                            + sub_off0
                            + offs_t,
                            mask=valid,
                            other=0,
                        )
                    )
                    pw = p * v_sc[None, :]
                    pw_max = tl.max(pw, axis=1)
                    pv_sc = tl.where(
                        (pw_max > 0.0) & (pw_max < 1e-2),
                        tl.maximum(pw_max / 16384.0, 1e-10),
                        1.0,
                    )
                    inv_pv_sc = 1.0 / pv_sc
                    pv = (pw * inv_pv_sc[:, None]).to(tl.float16)
                    acc = _pv_dot_side_fp16(
                        pv,
                        pv_sc,
                        inv_pv_sc,
                        acc,
                        alpha,
                        sub_base,
                        V_OFF,
                        sub_off0,
                        offs_t,
                        valid,
                        cb_v_ptr,
                        HEAD_DIM,
                        V_BITS,
                        TILE_T,
                        IS_S4D=IS_S4D_V,
                    )
                    pgs = tl.sum(p * g_v[None, :], axis=1)[:, None]
                    if HAS_ANCHOR_DC:
                        v_mu = tl.load(
                            anchor_dc_ptr
                            + phys_anc_safe * stride_adb
                            + pid_kv * stride_adh
                            + stride_ads
                            + offs_d,
                            mask=anc_ok,
                            other=0.0,
                        ).to(tl.float32)
                    else:
                        v_mu = tl.load(
                            (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d,
                            mask=blk_ok,
                            other=0.0,
                        ).to(tl.float32)
                    acc += tl.where(pgs > 0.0, pgs * v_mu[None, :], 0.0)

            inv_l = (1.0 / tl.maximum(l_i, 1e-12))[:, None]
            tl.store(
                mo_base + offs_d[None, :],
                _cast_out_clamped(acc * inv_l, mid_o_ptr.dtype.element_ty),
                mask=mv2,
            )

        if WRITE_LSE:
            tl.store(
                mid_lse_ptr
                + pid_b * stride_lb
                + q_step.to(tl.int64) * stride_lq
                + q_heads * stride_lh
                + pid_s,
                tl.where(
                    l_i > 0.0, m_i + tl.log(tl.maximum(l_i, 1e-30)), -float("inf")
                ),
                mask=m_valid,
            )

    @triton.jit
    def _manifold_paged_decode_fp8mma_kernel(
        q_rot_ptr,
        kv_sub_ptr,
        block_table_ptr,
        seq_lens_ptr,
        cb_k_fp8_ptr,
        cb_v_fp8_ptr,
        sink_k_ptr,
        sink_v_ptr,
        blk_to_sink_ptr,
        kv_bf16_ptr,
        tail_blk_table_ptr,
        anchor_dc_ptr,
        db_a_ptr,
        db_b_ptr,
        db_omega_ptr,
        mid_o_ptr,
        mid_lse_ptr,
        scale,
        pos_offset,
        b2s_len,
        n_sink_slots,
        max_bt_cols,
        n_tail_blks,
        num_kv_blks,
        num_adc_blks,
        q_len_rt,
        num_m_tiles_rt,
        num_splits_rt,
        sw_rt,
        toks_per_blk_rt,
        stride_tbt_rt,
        hk_rt,
        max_tbt_idx_rt,
        cb_k_inv_alpha,
        cb_v_inv_alpha,
        stride_qb,
        stride_qq,
        stride_qh,
        stride_cb,
        stride_cs,
        stride_ch,
        stride_btb,
        stride_sks,
        stride_skt,
        stride_skh,
        stride_ts,
        stride_tt,
        stride_th,
        stride_adb,
        stride_adh,
        stride_ads,
        stride_dbb,
        stride_dbq,
        stride_dbh,
        stride_mob,
        stride_moq,
        stride_moh,
        stride_mos,
        stride_lb,
        stride_lq,
        stride_lh,
        NUM_KV_GROUPS: tl.constexpr,
        IS_MULTI_Q: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        HAS_SW: tl.constexpr,
        TILE_T: tl.constexpr,
        HAS_EXACT_SINKS: tl.constexpr,
        HAS_EXACT_TAIL: tl.constexpr,
        IS_S4D_K: tl.constexpr = False,
        IS_S4D_V: tl.constexpr = False,
        WRITE_LSE: tl.constexpr = True,
        TAIL_SUB_BLK_C: tl.constexpr = 64,
        TAIL_RING_PAGES: tl.constexpr = 1,
        HAS_ANCHOR_DC: tl.constexpr = False,
        ANCHOR_MACRO_MASK: tl.constexpr = 3,
        HAS_DUAL_BAND: tl.constexpr = False,
        CAUSAL: tl.constexpr = True,
        IS_SINGLE_TAIL_BLK: tl.constexpr = False,
    ):
        """Native sm_89+ (Ada/Hopper/Blackwell) asymmetric FP8-MMA Tensor Core paged decode.

        Supports independent K/V bit-widths (2, 3, 4, 5) and 16-shape (64-B) SWAR sign-XOR
        for S4D-2b, 2-page speculative commit tail rings, and P=16 Causal Anchor-Page DC.
        """
        K_PACK: tl.constexpr = (HEAD_DIM * K_BITS) // 8
        V_PACK: tl.constexpr = (HEAD_DIM * V_BITS) // 8
        V_OFF: tl.constexpr = SUB_BLK * K_PACK
        KSC_OFF: tl.constexpr = V_OFF + SUB_BLK * V_PACK
        VSC_OFF: tl.constexpr = KSC_OFF + SUB_BLK * 2
        KMU_OFF: tl.constexpr = VSC_OFF + SUB_BLK * 2
        VMU_OFF: tl.constexpr = KMU_OFF + HEAD_DIM * 2
        SINGLE_M_TILE: tl.constexpr = (not IS_MULTI_Q) and (NUM_KV_GROUPS <= BLOCK_M)

        pid_bm = tl.program_id(0).to(tl.int64)
        pid_b = pid_bm // num_m_tiles_rt
        pid_m = pid_bm - pid_b * num_m_tiles_rt
        pid_kv = tl.program_id(1).to(tl.int64)
        pid_s = tl.program_id(2).to(tl.int64)

        m_act = q_len_rt * NUM_KV_GROUPS
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        m_valid = offs_m < m_act
        q_step = tl.minimum(offs_m // NUM_KV_GROUPS, q_len_rt - 1).to(tl.int64)
        offs_g = tl.minimum(
            offs_m - (offs_m // NUM_KV_GROUPS) * NUM_KV_GROUPS, NUM_KV_GROUPS - 1
        )
        q_heads = (pid_kv * NUM_KV_GROUPS + offs_g).to(tl.int64)

        seq_len = tl.load(seq_lens_ptr + pid_b).to(tl.int64)
        z64 = tl.zeros((), dtype=tl.int64)
        past_len = seq_len - q_len_rt
        start_all = tl.maximum(z64, past_len - sw_rt + 1) if HAS_SW else z64
        eff_len = tl.maximum(z64, seq_len - start_all)

        use_tail, tail_start, tail_rem, quant_end = False, seq_len, z64, seq_len
        if HAS_EXACT_TAIL and (SUB_BLK == TAIL_SUB_BLK_C):  # noqa: SIM102
            if eff_len > 0:
                if TAIL_RING_PAGES > 1 and IS_MULTI_Q:
                    cur_sub = tl.maximum(z64, past_len) // TAIL_SUB_BLK_C
                    t_rem = seq_len - cur_sub * TAIL_SUB_BLK_C
                    t0 = tl.load(tail_blk_table_ptr + pid_b * stride_tbt_rt).to(tl.int64)
                    if (
                        (t_rem > 0)
                        and (t_rem <= TAIL_RING_PAGES * TAIL_SUB_BLK_C)
                        and (t0 > 0)
                        and (t0 < n_tail_blks)
                    ):
                        use_tail, tail_start, tail_rem, quant_end = (
                            True,
                            cur_sub * TAIL_SUB_BLK_C,
                            t_rem,
                            cur_sub * TAIL_SUB_BLK_C,
                        )
                else:
                    cur_sub = (seq_len - 1) // TAIL_SUB_BLK_C
                    t_rem = seq_len - cur_sub * TAIL_SUB_BLK_C
                    t0 = tl.load(tail_blk_table_ptr + pid_b * stride_tbt_rt).to(tl.int64)
                    if (t_rem < TAIL_SUB_BLK_C) and (t0 > 0) and (t0 < n_tail_blks):
                        use_tail, tail_start, tail_rem, quant_end = (
                            True,
                            cur_sub * TAIL_SUB_BLK_C,
                            t_rem,
                            cur_sub * TAIL_SUB_BLK_C,
                        )

        t_start_all = start_all // TILE_T
        t_end_all = (quant_end + TILE_T - 1) // TILE_T
        n_tiles = tl.maximum(0, t_end_all - t_start_all)
        tiles_per_split = (n_tiles + num_splits_rt - 1) // num_splits_rt
        tile_lo = t_start_all + pid_s * tiles_per_split
        tile_hi = tl.minimum(t_end_all, tile_lo + tiles_per_split)
        if eff_len <= 0:
            tile_hi = tile_lo

        offs_t = tl.arange(0, TILE_T)
        offs_d = tl.arange(0, HEAD_DIM)
        offs_d2 = tl.arange(0, HEAD_DIM // 4)
        offs_d4 = tl.arange(0, HEAD_DIM // 2)
        mv2 = m_valid[:, None]

        q_base = (
            q_rot_ptr
            + pid_b * stride_qb
            + q_step[:, None] * stride_qq
            + q_heads[:, None] * stride_qh
        )
        # Sanitize q before amax (prevents Inf/Inf=NaN & BF16 overflow; full FP32 range)
        q_raw = tl.load(q_base + offs_d[None, :], mask=mv2, other=0.0).to(tl.float32)
        q_raw = tl.where((q_raw == q_raw) & (tl.abs(q_raw) < 1e30), q_raw, 0.0)
        q_amax = tl.max(tl.abs(q_raw), axis=1)
        q_sc = tl.maximum(q_amax / 448.0, 1e-30)
        q_fp8 = (q_raw / q_sc[:, None]).to(tl.float8e4nv)
        q_sc_k = q_sc * cb_k_inv_alpha

        m_i = tl.full((BLOCK_M,), -float("inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
        if HAS_DUAL_BAND:
            offs_db = tl.arange(0, 16)
            db_base = (
                pid_b * stride_dbb
                + q_step[:, None] * stride_dbq
                + q_heads[:, None] * stride_dbh
            )
            db_a = tl.load(db_a_ptr + db_base + offs_db[None, :], mask=mv2, other=0.0).to(tl.float32)
            db_b = tl.load(db_b_ptr + db_base + offs_db[None, :], mask=mv2, other=0.0).to(tl.float32)
            db_w64 = tl.load(db_omega_ptr + offs_db).to(tl.float64)

        bt_row_ptr = block_table_ptr + pid_b * stride_btb
        kv_h_ptr = kv_sub_ptr + pid_kv * stride_ch
        has_seq_sink = False
        sink_slot = tl.zeros((), dtype=tl.int64) - 1
        if HAS_EXACT_SINKS:  # noqa: SIM102
            if (eff_len > 0) and (max_bt_cols > 0):
                blk0 = tl.load(bt_row_ptr).to(tl.int64)
                valid_b0 = (blk0 >= 0) & (blk0 < b2s_len)
                sink_slot = tl.load(
                    blk_to_sink_ptr + blk0, mask=valid_b0, other=-1
                ).to(tl.int64)
                has_seq_sink = (sink_slot >= 0) & (sink_slot < n_sink_slots) & (start_all < 4)

        if HAS_EXACT_SINKS and pid_s == 0:  # noqa: SIM102
            if has_seq_sink:
                for st in tl.static_range(4):
                    if (st >= start_all) and (st < seq_len):
                        so = (
                            sink_slot * stride_sks
                            + st * stride_skt
                            + pid_kv * stride_skh
                        )
                        sk_v = tl.load(sink_k_ptr + so + offs_d).to(tl.float32)
                        sv_v = tl.load(sink_v_ptr + so + offs_d).to(tl.float32)
                        dot_s = scale * tl.sum(q_raw * sk_v[None, :], axis=1)
                        if HAS_DUAL_BAND:
                            dot_s = dot_s + _dual_band_pos_addback(
                                db_a, db_b, db_w64, st, pos_offset
                            )
                        alpha, ps, m_i, l_i = _sink_softmax_exp2(
                            dot_s,
                            st,
                            past_len,
                            q_step,
                            m_i,
                            l_i,
                            IS_MULTI_Q,
                            HAS_SW,
                            sw_rt,
                            CAUSAL,
                        )
                        acc = acc * alpha[:, None] + ps[:, None] * sv_v[None, :]

        if HAS_EXACT_TAIL and (SUB_BLK == TAIL_SUB_BLK_C) and pid_s == 0:  # noqa: SIM102
            if use_tail:
                q_t_sc = _row_fp16_scale(q_amax)
                q_f16 = (q_raw / q_t_sc[:, None]).to(tl.float16)
                eff_scale_t = (scale * q_t_sc)[:, None]
                for tail_off in tl.static_range(
                    0, TAIL_RING_PAGES * TAIL_SUB_BLK_C, TILE_T
                ):
                    if tail_off < tail_rem:
                        pos_t, valid_t, tk_b = _tail_addrs(
                            tail_off,
                            offs_t,
                            tail_start,
                            tail_rem,
                            start_all,
                            seq_len,
                            has_seq_sink,
                            tail_blk_table_ptr,
                            kv_bf16_ptr,
                            pid_b,
                            pid_kv,
                            n_tail_blks,
                            stride_ts,
                            stride_tt,
                            stride_th,
                            HAS_EXACT_SINKS,
                            toks_per_blk_rt,
                            stride_tbt_rt,
                            max_tbt_idx_rt,
                            IS_SINGLE_TAIL_BLK,
                        )
                        vt2 = valid_t[:, None]
                        tk_raw = tl.load(
                            tk_b + offs_d[None, :], mask=vt2, other=0.0
                        ).to(tl.float32)
                        tk_raw = tl.where((tk_raw == tk_raw) & (tl.abs(tk_raw) < 1e30), tk_raw, 0.0)
                        tk_sc = _row_fp16_scale(tl.max(tl.abs(tk_raw)))
                        tk_16 = (tk_raw / tk_sc).to(tl.float16)
                        dt = (eff_scale_t * tk_sc) * tl.dot(
                            q_f16, tl.trans(tk_16), out_dtype=tl.float32
                        )
                        if HAS_DUAL_BAND:
                            dt = dt + _dual_band_tile_addback(
                                db_a, db_b, db_w64, pos_t, pos_offset
                            )
                        pt, alpha, m_i, l_i = _online_softmax_exp2_step(
                            dt,
                            valid_t,
                            pos_t,
                            past_len,
                            q_step,
                            m_i,
                            l_i,
                            IS_MULTI_Q,
                            HAS_SW,
                            sw_rt,
                            CAUSAL,
                        )
                        tv_b = tk_b + hk_rt * HEAD_DIM
                        tv_raw = tl.load(
                            tv_b + offs_d[None, :], mask=vt2, other=0.0
                        ).to(tl.float32)
                        tv_raw = tl.where((tv_raw == tv_raw) & (tl.abs(tv_raw) < 1e30), tv_raw, 0.0)
                        tv_sc = _row_fp16_scale(tl.max(tl.abs(tv_raw)))
                        tv_16 = (tv_raw / tv_sc).to(tl.float16)
                        acc = acc * alpha[:, None] + (
                            tl.dot(pt.to(tl.float16), tv_16, out_dtype=tl.float32) * tv_sc
                        )

        for tile_idx in range(tile_lo, tile_hi):
            pos, valid, sub_off0, sub_base, blk_ok = _quant_tile_meta(
                tile_idx,
                offs_t,
                start_all,
                quant_end,
                has_seq_sink,
                bt_row_ptr,
                kv_h_ptr,
                max_bt_cols,
                num_kv_blks,
                stride_cb,
                stride_cs,
                TILE_T,
                BLOCK_SIZE,
                SUB_BLK,
                HAS_EXACT_SINKS,
            )
            if HAS_ANCHOR_DC:
                anc_blk_idx = (tile_idx * TILE_T // BLOCK_SIZE) & (~ANCHOR_MACRO_MASK)
                anc_in_bt = (anc_blk_idx >= 0) & (anc_blk_idx < max_bt_cols)
                anc_idx_safe = tl.where(anc_in_bt, anc_blk_idx, 0)
                phys_anc = tl.load(
                    block_table_ptr + pid_b * stride_btb + anc_idx_safe,
                    mask=anc_in_bt,
                    other=-1,
                ).to(tl.int64)
                anc_ok = anc_in_bt & (phys_anc >= 0) & (phys_anc < num_adc_blks)
                phys_anc_safe = tl.where(anc_ok, phys_anc, 0)
                k_mu = tl.load(
                    anchor_dc_ptr
                    + phys_anc_safe * stride_adb
                    + pid_kv * stride_adh
                    + offs_d,
                    mask=anc_ok,
                    other=0.0,
                ).to(tl.float32)
            else:
                k_mu = tl.load(
                    (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d,
                    mask=blk_ok,
                    other=0.0,
                ).to(tl.float32)
            q_ex = tl.load(q_base + offs_d[None, :], mask=mv2, other=0.0).to(tl.float32)
            q_ex = tl.where((q_ex == q_ex) & (tl.abs(q_ex) < 1e30), q_ex, 0.0)
            q_dot_kmu = tl.sum(q_ex * k_mu[None, :], axis=1)
            k_sc, g_k = _decode_sc_gate_i16(
                tl.load(
                    (sub_base + KSC_OFF).to(tl.pointer_type(tl.int16))
                    + sub_off0
                    + offs_t,
                    mask=valid,
                    other=0,
                )
            )
            if IS_S4D_K:
                k_fp8 = _unpack_s4d_2b_swar_fp8_tile(
                    sub_base,
                    0,
                    sub_off0,
                    offs_t,
                    offs_d2,
                    valid,
                    cb_k_fp8_ptr,
                    TILE_T,
                    HEAD_DIM,
                )
            elif K_BITS == 2:
                k_fp8 = _unpack_2b_alg_fp8_tile(
                    sub_base, 0, sub_off0, offs_t, offs_d2, valid, TILE_T, HEAD_DIM
                )
            elif K_BITS == 3:
                k_fp8 = _unpack_3b_lut_fp8_tile(
                    sub_base, 0, sub_off0, offs_t, valid, cb_k_fp8_ptr, HEAD_DIM
                )
            elif K_BITS == 5:
                k_fp8 = _unpack_5b_lut_fp8_tile(
                    sub_base,
                    0,
                    sub_off0,
                    offs_t,
                    offs_d4,
                    valid,
                    cb_k_fp8_ptr,
                    TILE_T,
                    HEAD_DIM,
                )
            else:
                k_fp8 = _unpack_4b_lut_fp8_tile(
                    sub_base,
                    0,
                    sub_off0,
                    offs_t,
                    offs_d4,
                    valid,
                    cb_k_fp8_ptr,
                    TILE_T,
                    HEAD_DIM,
                )
            dz = tl.dot(q_fp8, tl.trans(k_fp8), out_dtype=tl.float32) * q_sc_k[:, None]
            tile_logits_fp8 = scale * (
                dz * k_sc[None, :]
                + tl.where(g_k[None, :] > 0.0, q_dot_kmu[:, None], 0.0)
            )
            if HAS_DUAL_BAND:
                tile_logits_fp8 = tile_logits_fp8 + _dual_band_tile_addback(
                    db_a, db_b, db_w64, pos, pos_offset
                )
            p, alpha, m_i, l_i = _online_softmax_exp2_step(
                tile_logits_fp8,
                valid,
                pos,
                past_len,
                q_step,
                m_i,
                l_i,
                IS_MULTI_Q,
                HAS_SW,
                sw_rt,
                CAUSAL,
            )
            v_sc, g_v = _decode_sc_gate_i16(
                tl.load(
                    (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16))
                    + sub_off0
                    + offs_t,
                    mask=valid,
                    other=0,
                )
            )
            if IS_S4D_V:
                v_fp8 = _unpack_s4d_2b_swar_fp8_tile(
                    sub_base,
                    V_OFF,
                    sub_off0,
                    offs_t,
                    offs_d2,
                    valid,
                    cb_v_fp8_ptr,
                    TILE_T,
                    HEAD_DIM,
                )
            elif V_BITS == 2:
                v_fp8 = _unpack_2b_alg_fp8_tile(
                    sub_base, V_OFF, sub_off0, offs_t, offs_d2, valid, TILE_T, HEAD_DIM
                )
            elif V_BITS == 3:
                v_fp8 = _unpack_3b_lut_fp8_tile(
                    sub_base, V_OFF, sub_off0, offs_t, valid, cb_v_fp8_ptr, HEAD_DIM
                )
            elif V_BITS == 5:
                v_fp8 = _unpack_5b_lut_fp8_tile(
                    sub_base,
                    V_OFF,
                    sub_off0,
                    offs_t,
                    offs_d4,
                    valid,
                    cb_v_fp8_ptr,
                    TILE_T,
                    HEAD_DIM,
                )
            else:
                v_fp8 = _unpack_4b_lut_fp8_tile(
                    sub_base,
                    V_OFF,
                    sub_off0,
                    offs_t,
                    offs_d4,
                    valid,
                    cb_v_fp8_ptr,
                    TILE_T,
                    HEAD_DIM,
                )
            acc = acc * alpha[:, None]
            pw = p * v_sc[None, :]
            pw_amax = tl.max(pw, axis=1)
            pw_sc = tl.maximum(pw_amax / 448.0, 1e-30)
            pw_fp8 = (pw / pw_sc[:, None]).to(tl.float8e4nv)
            acc += (
                tl.dot(pw_fp8, v_fp8, out_dtype=tl.float32)
                * (pw_sc * cb_v_inv_alpha)[:, None]
            )
            pgs = tl.sum(p * g_v[None, :], axis=1)[:, None]
            if HAS_ANCHOR_DC:
                v_mu = tl.load(
                    anchor_dc_ptr
                    + phys_anc_safe * stride_adb
                    + pid_kv * stride_adh
                    + stride_ads
                    + offs_d,
                    mask=anc_ok,
                    other=0.0,
                ).to(tl.float32)
            else:
                v_mu = tl.load(
                    (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d,
                    mask=blk_ok,
                    other=0.0,
                ).to(tl.float32)
            acc += tl.where(pgs > 0.0, pgs * v_mu[None, :], 0.0)

        inv_l = (1.0 / tl.maximum(l_i, 1e-12))[:, None]
        if SINGLE_M_TILE and (not WRITE_LSE):
            mo_base = mid_o_ptr + pid_b * stride_mob + q_heads[:, None] * stride_moh
        elif SINGLE_M_TILE:
            mo_base = (
                mid_o_ptr
                + pid_b * stride_mob
                + q_heads[:, None] * stride_moh
                + pid_s * stride_mos
            )
        else:
            mo_base = (
                mid_o_ptr
                + pid_b * stride_mob
                + q_step.to(tl.int64)[:, None] * stride_moq
                + q_heads[:, None] * stride_moh
                + pid_s * stride_mos
            )
        tl.store(
            mo_base + offs_d[None, :],
            _cast_out_clamped(acc * inv_l, mid_o_ptr.dtype.element_ty),
            mask=mv2,
        )
        if WRITE_LSE:
            tl.store(
                mid_lse_ptr
                + pid_b * stride_lb
                + q_step.to(tl.int64) * stride_lq
                + q_heads * stride_lh
                + pid_s,
                tl.where(
                    l_i > 0.0, m_i + tl.log(tl.maximum(l_i, 1e-30)), -float("inf")
                ),
                mask=m_valid,
            )

    @triton.jit
    def _manifold_compressed_prefill_kernel(
        q_rot_ptr,
        k_cur_rot_ptr,
        v_cur_rot_ptr,
        kv_sub_ptr,
        block_table_ptr,
        cb_k_ptr,
        cb_v_ptr,
        sink_k_ptr,
        sink_v_ptr,
        blk_to_sink_ptr,
        kv_bf16_ptr,
        tail_blk_row_ptr,
        anchor_dc_ptr,
        db_a_ptr,
        db_b_ptr,
        db_omega_ptr,
        sinks_ptr,
        out_rot_ptr,
        scale,
        pos_offset,
        q_len,
        cached_len,
        q_start_pos,
        cur_kv_len,
        b2s_len,
        n_sink_slots,
        max_bt_cols,
        n_tail_blks,
        num_kv_blks,
        num_adc_blks,
        sw_rt,
        toks_per_blk_rt,
        hk_rt,
        max_tbt_idx_rt,
        stride_qq,
        stride_qh,
        stride_kq,
        stride_kh,
        stride_vq,
        stride_vh,
        stride_cb,
        stride_cs,
        stride_ch,
        stride_sks,
        stride_skt,
        stride_skh,
        stride_ts,
        stride_tt,
        stride_th,
        stride_adb,
        stride_adh,
        stride_ads,
        stride_dbq,
        stride_dbh,
        stride_oq,
        stride_oh,
        NUM_KV_GROUPS: tl.constexpr,
        Q_TILE: tl.constexpr,
        G_PACK: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        HAS_SW: tl.constexpr,
        TILE_T: tl.constexpr,
        HAS_EXACT_SINKS: tl.constexpr,
        HAS_ATTN_SINKS: tl.constexpr,
        HAS_EXACT_TAIL: tl.constexpr,
        IS_S4D_K: tl.constexpr = False,
        IS_S4D_V: tl.constexpr = False,
        TAIL_SUB_BLK_C: tl.constexpr = 64,
        HAS_ANCHOR_DC: tl.constexpr = False,
        ANCHOR_MACRO_MASK: tl.constexpr = 3,
        HAS_DUAL_BAND: tl.constexpr = False,
        HOIST_DC: tl.constexpr = False,
    ):
        """Direct compressed-history prefill/append attention (zero BF16 HBM scratch unpack).

        Tiles `(G_PACK, Q_TILE)` across GQA groups sharing 1 KV load per CTA, supports
        `HOIST_DC` per-sub-block DC amortization and exact `q_len > kv_len` causal masking.
        """
        K_PACK: tl.constexpr = (HEAD_DIM * K_BITS) // 8
        V_PACK: tl.constexpr = (HEAD_DIM * V_BITS) // 8
        V_OFF: tl.constexpr = SUB_BLK * K_PACK
        KSC_OFF: tl.constexpr = V_OFF + SUB_BLK * V_PACK
        VSC_OFF: tl.constexpr = KSC_OFF + SUB_BLK * 2
        KMU_OFF: tl.constexpr = VSC_OFF + SUB_BLK * 2
        VMU_OFF: tl.constexpr = KMU_OFF + HEAD_DIM * 2
        M_BLK: tl.constexpr = Q_TILE * G_PACK

        pid_q = tl.program_id(0).to(tl.int64)
        pid_kv = tl.program_id(1).to(tl.int64)
        pid_g = tl.program_id(2).to(tl.int64)

        z64 = tl.zeros((), dtype=tl.int64)
        q_len_i64 = z64 + q_len
        cached_len_i64 = z64 + cached_len
        q_start_i64 = z64 + q_start_pos
        cur_kv_len_i64 = z64 + cur_kv_len
        num_kv_blks_i64 = z64 + num_kv_blks
        num_adc_blks_i64 = z64 + num_adc_blks

        offs_m = tl.arange(0, M_BLK).to(tl.int64)
        q_local = offs_m // G_PACK
        g_local = offs_m - q_local * G_PACK
        offs_q = pid_q * Q_TILE + q_local
        g_idx = pid_g * G_PACK + g_local
        q_head = pid_kv * NUM_KV_GROUPS + g_idx
        q_valid = (offs_q < q_len_i64) & (g_idx < NUM_KV_GROUPS)
        q_pos = q_start_i64 + offs_q
        offs_d = tl.arange(0, HEAD_DIM)
        offs_t = tl.arange(0, TILE_T)

        q_raw = tl.load(
            q_rot_ptr + offs_q[:, None] * stride_qq + q_head[:, None] * stride_qh + offs_d[None, :],
            mask=q_valid[:, None],
            other=0.0,
        ).to(tl.float32)
        q_raw = tl.where((q_raw == q_raw) & (tl.abs(q_raw) < 1e30), q_raw, 0.0)
        q_sc = _row_fp16_scale(tl.max(tl.abs(q_raw), axis=1))
        q_f16 = (q_raw / q_sc[:, None]).to(tl.float16)
        eff_scale = (scale * q_sc)[:, None]
        if HAS_DUAL_BAND:
            offs_db = tl.arange(0, 16)
            db_base_p = offs_q[:, None] * stride_dbq + q_head[:, None] * stride_dbh
            db_a = tl.load(db_a_ptr + db_base_p + offs_db[None, :], mask=q_valid[:, None], other=0.0).to(tl.float32)
            db_b = tl.load(db_b_ptr + db_base_p + offs_db[None, :], mask=q_valid[:, None], other=0.0).to(tl.float32)
            db_w64 = tl.load(db_omega_ptr + offs_db).to(tl.float64)

        if HAS_ATTN_SINKS:
            m_i = tl.load(sinks_ptr + q_head, mask=q_valid, other=-float("inf")).to(tl.float32)
            l_i = tl.where(q_valid, 1.0, 0.0)
        else:
            m_i = tl.full((M_BLK,), -float("inf"), dtype=tl.float32)
            l_i = tl.zeros((M_BLK,), dtype=tl.float32)
        acc = tl.zeros((M_BLK, HEAD_DIM), dtype=tl.float32)
        LOG2E: tl.constexpr = 1.4426950408889634

        min_q_pos = q_start_i64 + pid_q * Q_TILE
        max_q_pos = tl.minimum(q_start_i64 + q_len_i64 - 1, min_q_pos + Q_TILE - 1)
        start_all = tl.maximum(z64, min_q_pos - sw_rt + 1) if HAS_SW else z64

        use_tail, tail_start, tail_rem, quant_end = False, cached_len_i64, z64, cached_len_i64
        if HAS_EXACT_TAIL and (SUB_BLK == TAIL_SUB_BLK_C) and (cached_len_i64 > 0):
            cur_sub = (cached_len_i64 - 1) // TAIL_SUB_BLK_C
            t_rem = cached_len_i64 - cur_sub * TAIL_SUB_BLK_C
            t0 = tl.load(tail_blk_row_ptr).to(tl.int64)
            if (t_rem < TAIL_SUB_BLK_C) and (t0 > 0) and (t0 < n_tail_blks):
                use_tail = True
                tail_start = cur_sub * TAIL_SUB_BLK_C
                tail_rem = t_rem
                quant_end = cur_sub * TAIL_SUB_BLK_C

        has_seq_sink = False
        sink_slot = z64 - 1
        if HAS_EXACT_SINKS and (cached_len_i64 > 0) and (max_bt_cols > 0):
            blk0 = tl.load(block_table_ptr).to(tl.int64)
            valid_b0 = (blk0 >= 0) & (blk0 < b2s_len)
            sink_slot = tl.load(blk_to_sink_ptr + blk0, mask=valid_b0, other=-1).to(tl.int64)
            has_seq_sink = (sink_slot >= 0) & (sink_slot < n_sink_slots) & (start_all < 4)

        # 1. Exact sinks [0..min(4, cached_len))
        if HAS_EXACT_SINKS:  # noqa: SIM102
            if has_seq_sink:
                for st in tl.static_range(4):
                    if (st >= start_all) and (st < cached_len_i64) and (st <= max_q_pos):
                        so = sink_slot * stride_sks + st * stride_skt + pid_kv * stride_skh
                        sk_v = tl.load(sink_k_ptr + so + offs_d).to(tl.float32)
                        sv_v = tl.load(sink_v_ptr + so + offs_d).to(tl.float32)
                        dot_s = (scale * q_sc) * tl.sum(q_f16.to(tl.float32) * sk_v[None, :], axis=1)
                        if HAS_DUAL_BAND:
                            dot_s = dot_s + _dual_band_pos_addback(
                                db_a, db_b, db_w64, st, pos_offset
                            )
                        sv_m = q_valid & (st <= q_pos)
                        if HAS_SW:
                            sv_m = sv_m & (st >= (q_pos - sw_rt + 1))
                        dot_s = tl.where(sv_m, dot_s, -float("inf"))
                        m_new = tl.maximum(m_i, dot_s)
                        m_ok = (m_new > -1e30) & (m_new < 1e30)
                        alpha = tl.where(m_ok, tl.exp2((m_i - m_new) * LOG2E), 0.0)
                        ps = tl.where(m_ok, tl.exp2((dot_s - m_new) * LOG2E), 0.0)
                        m_i = m_new
                        l_i = l_i * alpha + ps
                        acc = acc * alpha[:, None] + ps[:, None] * sv_v[None, :]

        # 2. Compressed paged history [start_all .. min(quant_end, max_q_pos + 1))
        hist_end = tl.minimum(quant_end, tl.maximum(z64, max_q_pos + 1))
        if HOIST_DC and (TILE_T < SUB_BLK) and (not HAS_ANCHOR_DC):
            TILES_PER_SUB: tl.constexpr = SUB_BLK // TILE_T
            N_SUB_B: tl.constexpr = BLOCK_SIZE // SUB_BLK
            sub_lo = start_all // SUB_BLK
            sub_hi = (hist_end + SUB_BLK - 1) // SUB_BLK
            for sub_idx in range(sub_lo, sub_hi):
                blk_idx = sub_idx // N_SUB_B
                sub_in_blk = sub_idx - blk_idx * N_SUB_B
                blk_in_bt = (blk_idx >= 0) & (blk_idx < max_bt_cols)
                blk_idx_safe = tl.where(blk_in_bt, blk_idx, z64)
                phys_blk = tl.load(
                    block_table_ptr + blk_idx_safe, mask=blk_in_bt, other=-1
                ).to(tl.int64)
                blk_ok = blk_in_bt & (phys_blk >= 0) & (phys_blk < num_kv_blks_i64)
                phys_blk_safe = tl.where(blk_ok, phys_blk, z64)
                sub_base = (
                    kv_sub_ptr
                    + phys_blk_safe * stride_cb
                    + sub_in_blk * stride_cs
                    + pid_kv * stride_ch
                )
                k_mu = tl.load(
                    (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d,
                    mask=blk_ok,
                    other=0.0,
                ).to(tl.float32)
                q_dot_kmu = tl.sum(q_f16.to(tl.float32) * k_mu[None, :], axis=1)
                pgs_sub = tl.zeros((M_BLK,), dtype=tl.float32)
                for sub_t_step in range(0, TILES_PER_SUB):
                    sub_off0 = sub_t_step * TILE_T
                    pos = sub_idx * SUB_BLK + sub_off0 + offs_t
                    valid = blk_ok & (pos >= start_all) & (pos < hist_end)
                    if HAS_EXACT_SINKS:  # noqa: SIM102
                        if has_seq_sink:
                            valid = valid & (pos >= 4)
                    k_sc, g_k = _decode_sc_gate_i16(
                        tl.load(
                            (sub_base + KSC_OFF).to(tl.pointer_type(tl.int16))
                            + sub_off0
                            + offs_t,
                            mask=valid,
                            other=0,
                        )
                    )
                    k_tile = _unpack_side_fp16_tile(
                        sub_base,
                        0,
                        sub_off0,
                        offs_t,
                        valid,
                        cb_k_ptr,
                        HEAD_DIM,
                        K_BITS,
                        IS_S4D=IS_S4D_K,
                    )
                    dz = tl.dot(q_f16, tl.trans(k_tile), out_dtype=tl.float32)
                    raw_logits = eff_scale * (
                        dz * k_sc[None, :]
                        + tl.where(g_k[None, :] > 0.0, q_dot_kmu[:, None], 0.0)
                    )
                    if HAS_DUAL_BAND:
                        raw_logits = raw_logits + _dual_band_tile_addback(
                            db_a, db_b, db_w64, pos, pos_offset
                        )
                    pv_m = valid[None, :] & q_valid[:, None] & (pos[None, :] <= q_pos[:, None])
                    if HAS_SW:
                        pv_m = pv_m & (pos[None, :] >= (q_pos[:, None] - sw_rt + 1))
                    logits = tl.where(pv_m, raw_logits, -float("inf"))
                    m_new = tl.maximum(m_i, tl.max(logits, axis=1))
                    m_ok = (m_new > -1e30) & (m_new < 1e30)
                    alpha = tl.where(m_ok, tl.exp2((m_i - m_new) * LOG2E), 0.0)
                    p = tl.where(
                        m_ok[:, None], tl.exp2((logits - m_new[:, None]) * LOG2E), 0.0
                    )
                    m_i = m_new
                    l_i = l_i * alpha + tl.sum(p, axis=1)
                    v_sc, g_v = _decode_sc_gate_i16(
                        tl.load(
                            (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16))
                            + sub_off0
                            + offs_t,
                            mask=valid,
                            other=0,
                        )
                    )
                    pw = p * v_sc[None, :]
                    pw_max = tl.max(pw, axis=1)
                    pv_sc = tl.where(
                        (pw_max > 0.0) & (pw_max < 1e-2),
                        tl.maximum(pw_max / 16384.0, 1e-10),
                        1.0,
                    )
                    inv_pv_sc = 1.0 / pv_sc
                    pv = (pw * inv_pv_sc[:, None]).to(tl.float16)
                    acc = _pv_dot_side_fp16(
                        pv,
                        pv_sc,
                        inv_pv_sc,
                        acc,
                        alpha,
                        sub_base,
                        V_OFF,
                        sub_off0,
                        offs_t,
                        valid,
                        cb_v_ptr,
                        HEAD_DIM,
                        V_BITS,
                        TILE_T,
                        IS_S4D=IS_S4D_V,
                    )
                    pgs_sub = pgs_sub * alpha + tl.sum(p * g_v[None, :], axis=1)
                v_mu = tl.load(
                    (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d,
                    mask=blk_ok,
                    other=0.0,
                ).to(tl.float32)
                pgs_col = pgs_sub[:, None]
                acc += tl.where(pgs_col > 0.0, pgs_col * v_mu[None, :], 0.0)
        else:
            t_start_all = start_all // TILE_T
            t_end_all = (hist_end + TILE_T - 1) // TILE_T
            for tile_idx in range(t_start_all, t_end_all):
                pos0 = tile_idx * TILE_T
                pos = pos0 + offs_t
                valid = (pos >= start_all) & (pos < hist_end)
                if HAS_EXACT_SINKS:  # noqa: SIM102
                    if has_seq_sink:
                        valid = valid & (pos >= 4)
                blk_idx = pos0 // BLOCK_SIZE
                blk_off0 = pos0 - blk_idx * BLOCK_SIZE
                sub_in_blk = blk_off0 // SUB_BLK
                sub_off0 = blk_off0 - sub_in_blk * SUB_BLK
                blk_in_bt = (blk_idx >= 0) & (blk_idx < max_bt_cols)
                blk_idx_safe = tl.where(blk_in_bt, blk_idx, z64)
                phys_blk = tl.load(
                    block_table_ptr + blk_idx_safe, mask=blk_in_bt, other=-1
                ).to(tl.int64)
                blk_ok = blk_in_bt & (phys_blk >= 0) & (phys_blk < num_kv_blks_i64)
                valid = valid & blk_ok
                phys_blk_safe = tl.where(blk_ok, phys_blk, z64)
                sub_base = (
                    kv_sub_ptr
                    + phys_blk_safe * stride_cb
                    + sub_in_blk * stride_cs
                    + pid_kv * stride_ch
                )
                if HAS_ANCHOR_DC:
                    anc_blk_idx = blk_idx & (~ANCHOR_MACRO_MASK)
                    anc_in_bt = (anc_blk_idx >= 0) & (anc_blk_idx < max_bt_cols)
                    anc_idx_safe = tl.where(anc_in_bt, anc_blk_idx, z64)
                    phys_anc = tl.load(
                        block_table_ptr + anc_idx_safe, mask=anc_in_bt, other=-1
                    ).to(tl.int64)
                    anc_ok = anc_in_bt & (phys_anc >= 0) & (phys_anc < num_adc_blks_i64)
                    phys_anc_safe = tl.where(anc_ok, phys_anc, z64)
                    k_mu = tl.load(
                        anchor_dc_ptr
                        + phys_anc_safe * stride_adb
                        + pid_kv * stride_adh
                        + offs_d,
                        mask=anc_ok,
                        other=0.0,
                    ).to(tl.float32)
                else:
                    k_mu = tl.load(
                        (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d,
                        mask=blk_ok,
                        other=0.0,
                    ).to(tl.float32)
                q_dot_kmu = tl.sum(q_f16.to(tl.float32) * k_mu[None, :], axis=1)
                k_sc, g_k = _decode_sc_gate_i16(
                    tl.load(
                        (sub_base + KSC_OFF).to(tl.pointer_type(tl.int16)) + sub_off0 + offs_t,
                        mask=valid,
                        other=0,
                    )
                )
                k_tile = _unpack_side_fp16_tile(
                    sub_base,
                    0,
                    sub_off0,
                    offs_t,
                    valid,
                    cb_k_ptr,
                    HEAD_DIM,
                    K_BITS,
                    IS_S4D=IS_S4D_K,
                )
                dz = tl.dot(q_f16, tl.trans(k_tile), out_dtype=tl.float32)
                raw_logits = eff_scale * (
                    dz * k_sc[None, :] + tl.where(g_k[None, :] > 0.0, q_dot_kmu[:, None], 0.0)
                )
                if HAS_DUAL_BAND:
                    raw_logits = raw_logits + _dual_band_tile_addback(
                        db_a, db_b, db_w64, pos, pos_offset
                    )
                pv_m = valid[None, :] & q_valid[:, None] & (pos[None, :] <= q_pos[:, None])
                if HAS_SW:
                    pv_m = pv_m & (pos[None, :] >= (q_pos[:, None] - sw_rt + 1))
                logits = tl.where(pv_m, raw_logits, -float("inf"))
                m_new = tl.maximum(m_i, tl.max(logits, axis=1))
                m_ok = (m_new > -1e30) & (m_new < 1e30)
                alpha = tl.where(m_ok, tl.exp2((m_i - m_new) * LOG2E), 0.0)
                p = tl.where(m_ok[:, None], tl.exp2((logits - m_new[:, None]) * LOG2E), 0.0)
                m_i = m_new
                l_i = l_i * alpha + tl.sum(p, axis=1)

                v_sc, g_v = _decode_sc_gate_i16(
                    tl.load(
                        (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16)) + sub_off0 + offs_t,
                        mask=valid,
                        other=0,
                    )
                )
                pw = p * v_sc[None, :]
                pw_max = tl.max(pw, axis=1)
                pv_sc = tl.where(
                    (pw_max > 0.0) & (pw_max < 1e-2),
                    tl.maximum(pw_max / 16384.0, 1e-10),
                    1.0,
                )
                inv_pv_sc = 1.0 / pv_sc
                pv = (pw * inv_pv_sc[:, None]).to(tl.float16)
                acc = _pv_dot_side_fp16(
                    pv,
                    pv_sc,
                    inv_pv_sc,
                    acc,
                    alpha,
                    sub_base,
                    V_OFF,
                    sub_off0,
                    offs_t,
                    valid,
                    cb_v_ptr,
                    HEAD_DIM,
                    V_BITS,
                    TILE_T,
                    IS_S4D=IS_S4D_V,
                )
                pgs = tl.sum(p * g_v[None, :], axis=1)[:, None]
                if HAS_ANCHOR_DC:
                    v_mu = tl.load(
                        anchor_dc_ptr
                        + phys_anc_safe * stride_adb
                        + pid_kv * stride_adh
                        + stride_ads
                        + offs_d,
                        mask=anc_ok,
                        other=0.0,
                    ).to(tl.float32)
                else:
                    v_mu = tl.load(
                        (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d,
                        mask=blk_ok,
                        other=0.0,
                    ).to(tl.float32)
                acc += tl.where(pgs > 0.0, pgs * v_mu[None, :], 0.0)

        # 3. Unsealed exact tail inside [quant_end .. cached_len)
        if HAS_EXACT_TAIL and (SUB_BLK == TAIL_SUB_BLK_C):  # noqa: SIM102
            if use_tail:
                for tail_off in tl.static_range(0, TAIL_SUB_BLK_C, TILE_T):
                    if tail_off < tail_rem:
                        t_idx = tail_off + offs_t
                        pos_t = tail_start + t_idx
                        valid_t = (
                            (t_idx < tail_rem)
                            & (pos_t >= start_all)
                            & (pos_t < cached_len_i64)
                        )
                        if HAS_EXACT_SINKS:  # noqa: SIM102
                            if has_seq_sink:
                                valid_t = valid_t & (pos_t >= 4)
                        tb_i_raw = t_idx // toks_per_blk_rt
                        valid_t = valid_t & (tb_i_raw <= max_tbt_idx_rt)
                        tb_i = tl.minimum(tb_i_raw, max_tbt_idx_rt)
                        tb_off = t_idx - tb_i * toks_per_blk_rt
                        t_phys = tl.load(tail_blk_row_ptr + tb_i, mask=valid_t, other=0).to(
                            tl.int64
                        )
                        t_ok = (t_phys > 0) & (t_phys < n_tail_blks)
                        valid_t = valid_t & t_ok
                        t_phys_safe = tl.where(t_ok, t_phys, z64)
                        tk_b = (
                            kv_bf16_ptr
                            + t_phys_safe[:, None] * stride_ts
                            + tb_off[:, None] * stride_tt
                            + pid_kv * stride_th
                        )
                        vt2 = valid_t[:, None]
                        tk_raw = tl.load(tk_b + offs_d[None, :], mask=vt2, other=0.0).to(tl.float32)
                        tk_raw = tl.where((tk_raw == tk_raw) & (tl.abs(tk_raw) < 1e30), tk_raw, 0.0)
                        tk_sc = _row_fp16_scale(tl.max(tl.abs(tk_raw)))
                        tk_16 = (tk_raw / tk_sc).to(tl.float16)
                        dt = (eff_scale * tk_sc) * tl.dot(q_f16, tl.trans(tk_16), out_dtype=tl.float32)
                        if HAS_DUAL_BAND:
                            dt = dt + _dual_band_tile_addback(
                                db_a, db_b, db_w64, pos_t, pos_offset
                            )
                        pv_m = valid_t[None, :] & q_valid[:, None] & (pos_t[None, :] <= q_pos[:, None])
                        if HAS_SW:
                            pv_m = pv_m & (pos_t[None, :] >= (q_pos[:, None] - sw_rt + 1))
                        logits = tl.where(pv_m, dt, -float("inf"))
                        m_new = tl.maximum(m_i, tl.max(logits, axis=1))
                        m_ok = (m_new > -1e30) & (m_new < 1e30)
                        alpha = tl.where(m_ok, tl.exp2((m_i - m_new) * LOG2E), 0.0)
                        pt = tl.where(
                            m_ok[:, None],
                            tl.exp2((logits - m_new[:, None]) * LOG2E),
                            0.0,
                        )
                        m_i = m_new
                        l_i = l_i * alpha + tl.sum(pt, axis=1)
                        tv_b = tk_b + hk_rt * HEAD_DIM
                        tv_raw = tl.load(tv_b + offs_d[None, :], mask=vt2, other=0.0).to(tl.float32)
                        tv_raw = tl.where((tv_raw == tv_raw) & (tl.abs(tv_raw) < 1e30), tv_raw, 0.0)
                        tv_sc = _row_fp16_scale(tl.max(tl.abs(tv_raw)))
                        tv_16 = (tv_raw / tv_sc).to(tl.float16)
                        acc = acc * alpha[:, None] + (
                            tl.dot(pt.to(tl.float16), tv_16, out_dtype=tl.float32) * tv_sc
                        )

        # 4. Exact current chunk [0 .. min(cur_kv_len, max_q_pos + 1 - cached_len))
        cur_end = tl.minimum(cur_kv_len_i64, tl.maximum(z64, max_q_pos + 1 - cached_len_i64))
        cur_start = (
            tl.maximum(z64, min_q_pos - sw_rt + 1 - cached_len_i64)
            if HAS_SW
            else z64
        )
        cur_t0 = (cur_start // TILE_T) * TILE_T
        for k_base in range(cur_t0, cur_end, TILE_T):
            k_loc = (k_base + offs_t).to(tl.int64)
            k_valid = k_loc < cur_end
            k_abs = cached_len_i64 + k_loc
            kc_raw = tl.load(
                k_cur_rot_ptr + k_loc[:, None] * stride_kq + pid_kv * stride_kh + offs_d[None, :],
                mask=k_valid[:, None],
                other=0.0,
            ).to(tl.float32)
            kc_raw = tl.where((kc_raw == kc_raw) & (tl.abs(kc_raw) < 1e30), kc_raw, 0.0)
            kc_sc = _row_fp16_scale(tl.max(tl.abs(kc_raw)))
            kc = (kc_raw / kc_sc).to(tl.float16)
            dc = (eff_scale * kc_sc) * tl.dot(q_f16, tl.trans(kc), out_dtype=tl.float32)
            if HAS_DUAL_BAND:
                dc = dc + _dual_band_tile_addback(
                    db_a, db_b, db_w64, k_abs, pos_offset
                )
            pv_m = k_valid[None, :] & q_valid[:, None] & (k_abs[None, :] <= q_pos[:, None])
            if HAS_SW:
                pv_m = pv_m & (k_abs[None, :] >= (q_pos[:, None] - sw_rt + 1))
            logits = tl.where(pv_m, dc, -float("inf"))
            m_new = tl.maximum(m_i, tl.max(logits, axis=1))
            m_ok = (m_new > -1e30) & (m_new < 1e30)
            alpha = tl.where(m_ok, tl.exp2((m_i - m_new) * LOG2E), 0.0)
            pc = tl.where(
                m_ok[:, None], tl.exp2((logits - m_new[:, None]) * LOG2E), 0.0
            )
            m_i = m_new
            l_i = l_i * alpha + tl.sum(pc, axis=1)
            vc_raw = tl.load(
                v_cur_rot_ptr + k_loc[:, None] * stride_vq + pid_kv * stride_vh + offs_d[None, :],
                mask=k_valid[:, None],
                other=0.0,
            ).to(tl.float32)
            vc_raw = tl.where((vc_raw == vc_raw) & (tl.abs(vc_raw) < 1e30), vc_raw, 0.0)
            vc_sc = _row_fp16_scale(tl.max(tl.abs(vc_raw)))
            vc = (vc_raw / vc_sc).to(tl.float16)
            acc = acc * alpha[:, None] + (
                tl.dot(pc.to(tl.float16), vc, out_dtype=tl.float32) * vc_sc
            )

        inv_l = (1.0 / tl.maximum(l_i, 1e-12))[:, None]
        tl.store(
            out_rot_ptr + offs_q[:, None] * stride_oq + q_head[:, None] * stride_oh + offs_d[None, :],
            _cast_out_clamped(acc * inv_l, out_rot_ptr.dtype.element_ty),
            mask=q_valid[:, None],
        )


def _get_encode_cb_thr(
    bits: int, is_s4d: bool, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    if is_s4d:
        cb = _get_s4d_shapes_f32(device)
        return cb, cb
    if bits == 5:
        return get_lloyd_max_5b_pos(device)
    return get_lloyd_max_codebook(bits, device)


def _get_decode_cb_fp16(bits: int, is_s4d: bool, device: torch.device) -> torch.Tensor:
    if is_s4d:
        return _get_s4d_swar_fp16(device)
    return _get_cb_fp16(bits, device)


def _get_decode_cb_fp8(bits: int, is_s4d: bool, device: torch.device) -> torch.Tensor:
    if is_s4d:
        return _get_s4d_swar_fp8(device)
    return _get_cb_fp8(bits, device)


def _get_unpack_cb_f32_side(
    bits: int, is_s4d: bool, device: torch.device
) -> torch.Tensor:
    if is_s4d:
        return _get_s4d_swar_f32(device)
    return _get_unpack_cb_f32(bits, device)


def _v_ols_deshrink_factor(
    v_bits: int, is_s4d_v: bool, v_use_proj_exact: bool
) -> float:
    """Closed-form OLS de-shrinkage 1/(1 - delta_v) for finalized V DC means."""
    if v_use_proj_exact:
        return 1.0
    if is_s4d_v:
        return 1.0 / (1.0 - 0.0986)
    return {
        2: 1.0 / (1.0 - 0.11748021),
        3: 1.0 / (1.0 - 0.03454184),
        4: 1.0 / (1.0 - 0.009497),
        5: 1.0 / (1.0 - 0.00250467),
    }.get(int(v_bits), 1.0)


def s4d_encode_4d_cosine_optimal(
    y: torch.Tensor,
    gain_grid: tuple[float, ...] = (0.85, 0.93, 1.00, 1.08, 1.18),
    coord_descent_steps: int = 2,
) -> torch.Tensor:
    """Cosine-optimal S4D-2b++ radial gain search + coordinate-descent polish."""
    D = y.shape[-1]
    if y.numel() == 0:
        return torch.empty((*y.shape[:-1], D // 4), dtype=torch.uint8, device=y.device)
    yf = torch.nan_to_num(y.float(), nan=0.0, posinf=0.0, neginf=0.0)
    lead = yf.shape[:-1]
    flat = yf.reshape(-1, D)
    amax = flat.abs().amax(dim=-1, keepdim=True)
    u = flat / amax.clamp_min(1e-12)
    u_rms = u.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
    y_norm = torch.where(amax > 0.0, u / u_rms, torch.zeros_like(u))

    best_codes = torch.zeros((flat.shape[0], D // 4), dtype=torch.uint8, device=yf.device)
    best_score = torch.full((flat.shape[0],), -1.0, dtype=torch.float32, device=yf.device)

    def _eval_and_keep(inv_lam: torch.Tensor) -> None:
        nonlocal best_codes, best_score
        codes = s4d_encode_4d(y_norm * inv_lam)
        q = s4d_decode_4d(codes)
        qy = (q * y_norm).sum(dim=-1)
        q2 = q.square().sum(dim=-1).clamp_min(1e-12)
        score = torch.where(qy > 0.0, (qy * qy) / q2, torch.zeros_like(qy))
        better = score > best_score
        best_codes = torch.where(better.unsqueeze(-1), codes, best_codes)
        best_score = torch.where(better, score, best_score)

    for lam in (gain_grid if len(gain_grid) > 0 else (1.0,)):
        inv_l = torch.full((flat.shape[0], 1), 1.0 / max(float(lam), 1e-6), device=yf.device)
        _eval_and_keep(inv_l)
    for _ in range(max(0, int(coord_descent_steps))):
        q_best = s4d_decode_4d(best_codes)
        qy = (q_best * y_norm).sum(dim=-1, keepdim=True)
        q2 = q_best.square().sum(dim=-1, keepdim=True).clamp_min(1e-12)
        lam_opt = (qy / q2).clamp(0.25, 4.0)
        _eval_and_keep(1.0 / lam_opt)
    return best_codes.reshape(*lead, D // 4).contiguous()


def _prepare_sink_buffers_inplace(
    sink_k: torch.Tensor, sink_v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Return `(sk_p, sv_p, need_copy_back)` preserving in-place Triton writes.

    When `sink_k` and `sink_v` share identical strides and have unit inner stride
    (including contiguous tensors and paired slices `buf[:, 0]`/`buf[:, 1]`), returns
    them directly so Triton writes in-place with zero copy. Otherwise stages into
    contiguous copies that the caller copies back after launch.
    """
    if (
        sink_k.stride(-1) == 1
        and sink_v.stride(-1) == 1
        and sink_k.stride() == sink_v.stride()
    ):
        return sink_k, sink_v, False
    return sink_k.contiguous(), sink_v.contiguous(), True


def _quantize_rotated_tensor_cpu(
    x_rot: torch.Tensor,
    bits: int,
    preset: ManifoldPreset,
    gate: torch.Tensor | None = None,
    is_value: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    xf = torch.nan_to_num(
        x_rot.float(), nan=0.0, posinf=65504.0, neginf=-65504.0
    ).clamp(-65504.0, 65504.0)
    x_sq = xf.pow(2).sum(dim=-1, keepdim=True)
    rms = (x_sq / float(xf.shape[-1])).sqrt().clamp_min(1e-12)
    is_s4d = preset.is_s4d_v if is_value else preset.is_s4d_k
    if is_s4d:
        packed = s4d_encode_4d_cosine_optimal(xf)
        q_z = s4d_decode_4d(packed)
    else:
        cb, thr = get_lloyd_max_codebook(bits, xf.device)
        codes = torch.bucketize((xf / rms).contiguous(), thr, right=True)
        q_z = cb[codes]
        packed = pack_bits(codes, bits)
    num = (xf * q_z).sum(dim=-1, keepdim=True)
    use_proj = preset.v_use_proj_exact if is_value else True
    sc = (
        torch.where(num > 1e-12, x_sq / num.clamp_min(1e-12), torch.zeros_like(x_sq))
        if use_proj
        else num.clamp_min(0.0) / q_z.pow(2).sum(dim=-1, keepdim=True).add(1e-12)
    )
    g_t = (
        gate
        if gate is not None
        else torch.zeros(xf.shape[:2], device=xf.device, dtype=torch.uint8)
    )
    sc_u16 = pack_scale_gate_u16(sc.squeeze(-1), g_t)
    return packed, sc_u16.view(torch.uint8).reshape(*xf.shape[:2], 2)


def _subblock_finalize_dc_cpu(
    kv_sub4d: torch.Tensor,
    phys_blk: int,
    sub_in_blk: int,
    head_dim: int,
    sub_blk: int,
    preset: ManifoldPreset,
    layout: dict[str, tuple[int, int]],
    *,
    skip4: bool = False,
    src_phys_blk: int | None = None,
    src_sub_in_blk: int | None = None,
    check_zero_dst: bool = True,
    src_has_mu: bool = False,
) -> None:
    """CPU/fallback helper: compute `(k_mu, v_mu)` from a completed sub-block.

    When `check_zero_dst=True` (default), NEVER overwrites heads whose `k_mu`/`v_mu`
    is already non-zero. Supports fresh causal predecessor refresh (`src_phys_blk`,
    `src_sub_in_blk`, `src_has_mu=True`, `check_zero_dst=False`) and OLS V de-shrinkage.
    """
    spb = phys_blk if src_phys_blk is None else int(src_phys_blk)
    ssb = sub_in_blk if src_sub_in_blk is None else int(src_sub_in_blk)
    if (
        phys_blk < 0
        or phys_blk >= kv_sub4d.shape[0]
        or sub_in_blk < 0
        or sub_in_blk >= kv_sub4d.shape[1]
        or spb < 0
        or spb >= kv_sub4d.shape[0]
        or ssb < 0
        or ssb >= kv_sub4d.shape[1]
    ):
        return
    kmu0, kmu1 = layout["k_mu"]
    vmu0, vmu1 = layout["v_mu"]
    dst_raw = kv_sub4d[phys_blk, sub_in_blk]  # [Hk, sub_bytes]
    cur_kmu = dst_raw[:, kmu0:kmu1].contiguous().view(torch.float16)
    cur_vmu = dst_raw[:, vmu0:vmu1].contiguous().view(torch.float16)
    if check_zero_dst:
        zero_heads = (cur_kmu == 0.0).all(dim=-1) & (cur_vmu == 0.0).all(dim=-1)
        if not bool(zero_heads.any()):
            return
    else:
        zero_heads = torch.ones((kv_sub4d.shape[2],), device=kv_sub4d.device, dtype=torch.bool)
    raw = kv_sub4d[spb, ssb]
    Hk = kv_sub4d.shape[2]
    kp, vp = (head_dim * preset.k_bits) // 8, (head_dim * preset.v_bits) // 8
    k_raw = raw[:, layout["k_codes"][0] : layout["k_codes"][1]].reshape(Hk, sub_blk, kp)
    v_raw = raw[:, layout["v_codes"][0] : layout["v_codes"][1]].reshape(Hk, sub_blk, vp)
    if preset.is_s4d_k:
        k_q = s4d_decode_4d(k_raw)
    else:
        cb_k = get_lloyd_max_codebook(preset.k_bits, kv_sub4d.device)[0]
        k_q = cb_k[unpack_bits(k_raw, preset.k_bits, head_dim)]
    if preset.is_s4d_v:
        v_q = s4d_decode_4d(v_raw)
    else:
        cb_v = get_lloyd_max_codebook(preset.v_bits, kv_sub4d.device)[0]
        v_q = cb_v[unpack_bits(v_raw, preset.v_bits, head_dim)]
    k_sc, g_k = unpack_scale_gate_u16(
        raw[:, layout["k_sc"][0] : layout["k_sc"][1]]
        .contiguous()
        .view(torch.uint16)
        .reshape(Hk, sub_blk)
    )
    v_sc, g_v = unpack_scale_gate_u16(
        raw[:, layout["v_sc"][0] : layout["v_sc"][1]]
        .contiguous()
        .view(torch.uint16)
        .reshape(Hk, sub_blk)
    )
    v_ols_inv = _v_ols_deshrink_factor(
        preset.v_bits, preset.is_s4d_v, preset.v_use_proj_exact
    )
    k_vals = k_q * k_sc.unsqueeze(-1)
    v_vals = v_q * (v_sc * v_ols_inv).unsqueeze(-1)
    if src_has_mu:
        src_kmu = torch.nan_to_num(
            raw[:, kmu0:kmu1].contiguous().view(torch.float16).float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        src_vmu = torch.nan_to_num(
            raw[:, vmu0:vmu1].contiguous().view(torch.float16).float(),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        k_vals = k_vals + torch.where(g_k.unsqueeze(-1) > 0.0, src_kmu.unsqueeze(1), 0.0)
        v_vals = v_vals + torch.where(g_v.unsqueeze(-1) > 0.0, src_vmu.unsqueeze(1), 0.0)
    if skip4 and sub_blk > NUM_EXACT_SINKS:
        kv_use = k_vals[:, NUM_EXACT_SINKS:, :]
        vv_use = v_vals[:, NUM_EXACT_SINKS:, :]
    else:
        kv_use = k_vals
        vv_use = v_vals
    kn_u = kv_use.square().sum(dim=-1).sqrt()
    fk_u = torch.isfinite(kn_u)
    kn_nan = kn_u.masked_fill(~fk_u, float("nan"))
    kn_med = torch.nanmedian(kn_nan, dim=1, keepdim=True).values
    kn_med = torch.where(torch.isfinite(kn_med), kn_med, torch.ones_like(kn_med)).clamp_min(1e-6)
    in_km = (fk_u & (kn_u <= 3.0 * kn_med)).unsqueeze(-1)
    in_k_eff = torch.where(in_km.any(dim=1, keepdim=True), in_km, fk_u.unsqueeze(-1))
    k_mu = torch.where(in_k_eff, kv_use, 0.0).sum(dim=1) / in_k_eff.float().sum(dim=1).clamp_min(1.0)
    vn_u = vv_use.square().sum(dim=-1).sqrt()
    fv_u = torch.isfinite(vn_u)
    vn_nan = vn_u.masked_fill(~fv_u, float("nan"))
    vn_med = torch.nanmedian(vn_nan, dim=1, keepdim=True).values
    vn_med = torch.where(torch.isfinite(vn_med), vn_med, torch.ones_like(vn_med)).clamp_min(1e-6)
    in_vm = (fv_u & (vn_u <= 3.0 * vn_med)).unsqueeze(-1)
    in_v_eff = torch.where(in_vm.any(dim=1, keepdim=True), in_vm, fv_u.unsqueeze(-1))
    v_mu = torch.where(in_v_eff, vv_use, 0.0).sum(dim=1) / in_v_eff.float().sum(dim=1).clamp_min(1.0)
    if (not check_zero_dst) and src_has_mu:
        src_k_sq = src_kmu.square().sum(dim=-1, keepdim=True)
        diff_k_sq = (k_mu - src_kmu).square().sum(dim=-1, keepdim=True)
        k_mu = torch.where((src_k_sq <= 1e-12) | (diff_k_sq > 0.0625 * src_k_sq), k_mu, src_kmu)
        src_v_sq = src_vmu.square().sum(dim=-1, keepdim=True)
        diff_v_sq = (v_mu - src_vmu).square().sum(dim=-1, keepdim=True)
        v_mu = torch.where((src_v_sq <= 1e-12) | (diff_v_sq > 0.0625 * src_v_sq), v_mu, src_vmu)
    k_mu_f16 = (
        torch.nan_to_num(k_mu, nan=0.0, posinf=65504.0, neginf=-65504.0)
        .clamp(-65504.0, 65504.0)
        .to(torch.float16)
    ).contiguous()
    v_mu_f16 = (
        torch.nan_to_num(v_mu, nan=0.0, posinf=65504.0, neginf=-65504.0)
        .clamp(-65504.0, 65504.0)
        .to(torch.float16)
    ).contiguous()
    if bool(zero_heads.all()):
        dst_raw[:, kmu0:kmu1] = k_mu_f16.view(torch.uint8)
        dst_raw[:, vmu0:vmu1] = v_mu_f16.view(torch.uint8)
    else:
        zh = zero_heads.unsqueeze(-1)
        dst_raw[:, kmu0:kmu1] = (
            torch.where(zh, k_mu_f16, cur_kmu).contiguous().view(torch.uint8)
        )
        dst_raw[:, vmu0:vmu1] = (
            torch.where(zh, v_mu_f16, cur_vmu).contiguous().view(torch.uint8)
        )


def _compute_full_subblock_dc(
    k_rot: torch.Tensor,
    v_rot: torch.Tensor,
    kv_sub4d: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_size: int,
    sub_blk: int,
    layout: dict[str, tuple[int, int]],
    sink_token_mask: torch.Tensor | None = None,
    *,
    copy_sub_src: torch.Tensor | None = None,
    copy_sub_dst: torch.Tensor | None = None,
    defer_copy_subs: bool = False,
    dropped_idx_out: list[torch.Tensor] | None = None,
    deferred_dst_subs_out: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Compute exact DC for full sub-blocks, Rule-A partial `off_t==0` sub-blocks
    (`>= 4` non-sink tokens), `copy_sub_src -> copy_sub_dst` carry-forward sub-blocks,
    and `off_t > 0` continuation sub-blocks reading existing immutable `KMU/VMU`.

    Returns `(k_gate, v_gate, completing_subs)` where `completing_subs` (int64 1D or None)
    are continuation (`off_t > 0`) sub-blocks reaching `off_t == sub_blk - 1`.
    """
    N, Hk, D = k_rot.shape
    device = k_rot.device
    n_sub = block_size // sub_blk
    num_kv_blks = int(kv_sub4d.shape[0])
    slot_mapping = slot_mapping[:N]
    valid = (slot_mapping >= 0) & (slot_mapping < num_kv_blks * block_size)
    if not bool(valid.any()):
        return None, None, None
    valid_idx = valid.nonzero(as_tuple=False).squeeze(-1)
    sm_v = slot_mapping[valid_idx]
    # Deduplicate duplicate slot_mapping entries (last-write-wins) so duplicate slots
    # never inflate `counts == sub_blk`, double-count tokens in DC means, or race in store.
    if sm_v.numel() > 1:
        order_sm = torch.argsort(sm_v, stable=True)
        sm_sorted = sm_v[order_sm]
        is_last = torch.ones_like(sm_sorted, dtype=torch.bool)
        is_last[:-1] = sm_sorted[:-1] != sm_sorted[1:]
        if not bool(is_last.all()):
            if dropped_idx_out is not None:
                dropped_idx_out.append(valid_idx[order_sm[~is_last]])
            keep_pos = order_sm[is_last]
            keep_pos, _ = torch.sort(keep_pos)
            valid_idx = valid_idx[keep_pos]
            sm_v = slot_mapping[valid_idx]
    sub_v = sm_v // sub_blk
    off_v = sm_v - sub_v * sub_blk
    uniq_subs, inv, counts = torch.unique(
        sub_v, return_inverse=True, return_counts=True
    )
    U = int(uniq_subs.numel())
    has_off0_cnt = torch.zeros(U, device=device, dtype=torch.int32)
    has_off0_cnt.index_add_(0, inv, (off_v == 0).to(torch.int32))
    has_off0_u = has_off0_cnt > 0

    has_end_cnt = torch.zeros(U, device=device, dtype=torch.int32)
    has_end_cnt.index_add_(0, inv, (off_v == (sub_blk - 1)).to(torch.int32))
    has_end_u = has_end_cnt > 0

    if sink_token_mask is not None:
        non_sink_v = ~sink_token_mask[valid_idx].to(torch.bool)
    else:
        non_sink_v = torch.ones_like(valid_idx, dtype=torch.bool)
    ns_cnt = torch.zeros(U, device=device, dtype=torch.int32)
    ns_cnt.index_add_(0, inv, non_sink_v.to(torch.int32))

    full_u = counts == sub_blk
    copy_dst_u = torch.zeros(U, device=device, dtype=torch.bool)
    if (
        copy_sub_src is not None
        and copy_sub_dst is not None
        and copy_sub_src.numel() > 0
        and copy_sub_dst.numel() > 0
    ):
        dst_chk = copy_sub_dst.to(device=device, dtype=torch.int64)
        src_chk = copy_sub_src.to(device=device, dtype=torch.int64)
        n_chk = min(int(src_chk.shape[0]), int(dst_chk.shape[0]))
        max_sid = num_kv_blks * n_sub
        v_chk = (
            (src_chk[:n_chk] >= 0)
            & (src_chk[:n_chk] < max_sid)
            & (dst_chk[:n_chk] >= 0)
            & (dst_chk[:n_chk] < max_sid)
            & (src_chk[:n_chk] != dst_chk[:n_chk])
        )
        if bool(v_chk.any()):
            copy_dst_u = torch.isin(uniq_subs, dst_chk[:n_chk][v_chk])
    # Only freeze a partial exact mean on sub-blocks that do NOT have a lower-variance
    # carry-forward donor (`~copy_dst_u`) and meet the non-sink count threshold.
    partial_exact_u = (counts < sub_blk) & has_off0_u & (ns_cnt >= 4) & (~copy_dst_u)
    cont_u = (counts < sub_blk) & (~has_off0_u)
    # Record ONLY sub-blocks genuinely deferred to Call 2 (`copy_dst_u & (~full_u) & has_off0_u`),
    # strictly excluding already-processed full sub-blocks (Step A) and continuations (Step D) (#399 #1).
    if defer_copy_subs and deferred_dst_subs_out is not None:
        deferred_u = copy_dst_u & (~full_u) & has_off0_u
        if bool(deferred_u.any()):
            deferred_dst_subs_out.append(uniq_subs[deferred_u].contiguous())
    comp_mask = cont_u & has_end_u
    completing_subs = (
        uniq_subs[comp_mask].contiguous() if bool(comp_mask.any()) else None
    )

    kmu0, kmu1 = layout["k_mu"]
    vmu0, vmu1 = layout["v_mu"]
    k_gate: torch.Tensor | None = None
    v_gate: torch.Tensor | None = None

    def _ensure_gates() -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal k_gate, v_gate
        if k_gate is None:
            k_gate = torch.zeros((N, Hk), device=device, dtype=torch.uint8)
            v_gate = torch.zeros((N, Hk), device=device, dtype=torch.uint8)
        assert v_gate is not None
        return k_gate, v_gate

    # Step A: Full sub-blocks (count == sub_blk) with independent K & V outlier filters
    if bool(full_u.any()):
        M = int(full_u.sum().item())
        full_v_pos = full_u[inv].nonzero(as_tuple=False).squeeze(-1)
        full_tok_idx = valid_idx[full_v_pos]
        full_sub_of_tok = sub_v[full_v_pos]
        order = torch.argsort(full_sub_of_tok, stable=True)
        sorted_idx = full_tok_idx[order].view(M, sub_blk)
        sorted_subs = full_sub_of_tok[order].view(M, sub_blk)[:, 0]

        k_grp, v_grp = k_rot[sorted_idx].float(), v_rot[sorted_idx].float()
        k_norm = k_grp.square().sum(dim=-1).sqrt()
        v_norm = v_grp.square().sum(dim=-1).sqrt()
        fk_all = torch.isfinite(k_norm)
        fv_all = torch.isfinite(v_norm)
        if sink_token_mask is not None:
            ns_2d = ~sink_token_mask[sorted_idx].to(torch.bool)  # [M, sub_blk]
            ns_m = ns_2d.unsqueeze(-1).unsqueeze(-1)
            fk_ns = fk_all & ns_2d.unsqueeze(-1)
            fv_ns = fv_all & ns_2d.unsqueeze(-1)
            kn_masked = k_norm.masked_fill(~fk_ns, float("nan"))
            med_k_ns = torch.nanmedian(kn_masked, dim=1, keepdim=True).values
            med_k_fb = torch.nanmedian(k_norm.masked_fill(~fk_all, float("nan")), dim=1, keepdim=True).values
            med_k = torch.where(
                torch.isfinite(med_k_ns), med_k_ns, torch.where(torch.isfinite(med_k_fb), med_k_fb, torch.ones_like(med_k_ns))
            ).clamp_min(1e-6)
            mk_both = (fk_ns & (k_norm <= 3.0 * med_k)).unsqueeze(-1)
            mk = torch.where(mk_both.any(dim=1, keepdim=True), mk_both, fk_ns.unsqueeze(-1))
            vn_masked = v_norm.masked_fill(~fv_ns, float("nan"))
            med_v_ns = torch.nanmedian(vn_masked, dim=1, keepdim=True).values
            med_v_fb = torch.nanmedian(v_norm.masked_fill(~fv_all, float("nan")), dim=1, keepdim=True).values
            med_v = torch.where(
                torch.isfinite(med_v_ns), med_v_ns, torch.where(torch.isfinite(med_v_fb), med_v_fb, torch.ones_like(med_v_ns))
            ).clamp_min(1e-6)
            mv_both = (fv_ns & (v_norm <= 3.0 * med_v)).unsqueeze(-1)
            mv = torch.where(mv_both.any(dim=1, keepdim=True), mv_both, fv_ns.unsqueeze(-1))
        else:
            med_k_raw = torch.nanmedian(k_norm.masked_fill(~fk_all, float("nan")), dim=1, keepdim=True).values
            med_k = torch.where(torch.isfinite(med_k_raw), med_k_raw, torch.ones_like(med_k_raw)).clamp_min(1e-6)
            mk_in = (fk_all & (k_norm <= 3.0 * med_k)).unsqueeze(-1)
            mk = torch.where(mk_in.any(dim=1, keepdim=True), mk_in, fk_all.unsqueeze(-1))
            med_v_raw = torch.nanmedian(v_norm.masked_fill(~fv_all, float("nan")), dim=1, keepdim=True).values
            med_v = torch.where(torch.isfinite(med_v_raw), med_v_raw, torch.ones_like(med_v_raw)).clamp_min(1e-6)
            mv_in = (fv_all & (v_norm <= 3.0 * med_v)).unsqueeze(-1)
            mv = torch.where(mv_in.any(dim=1, keepdim=True), mv_in, fv_all.unsqueeze(-1))
        cnt_k = mk.float().sum(dim=1).clamp_min(1.0)
        cnt_v = mv.float().sum(dim=1).clamp_min(1.0)
        k_mu_fp16 = (
            torch.nan_to_num(
                torch.where(mk, k_grp, 0.0).sum(dim=1) / cnt_k,
                nan=0.0,
                posinf=65504.0,
                neginf=-65504.0,
            )
            .clamp(-65504.0, 65504.0)
            .to(torch.float16)
        ).contiguous()
        v_mu_fp16 = (
            torch.nan_to_num(
                torch.where(mv, v_grp, 0.0).sum(dim=1) / cnt_v,
                nan=0.0,
                posinf=65504.0,
                neginf=-65504.0,
            )
            .clamp(-65504.0, 65504.0)
            .to(torch.float16)
        ).contiguous()
        sb, ss_ = sorted_subs // n_sub, sorted_subs % n_sub
        kv_sub4d[sb, ss_, :, kmu0:kmu1] = k_mu_fp16.view(torch.uint8)
        kv_sub4d[sb, ss_, :, vmu0:vmu1] = v_mu_fp16.view(torch.uint8)

        kd = k_grp - k_mu_fp16.float().unsqueeze(1)
        vd = v_grp - v_mu_fp16.float().unsqueeze(1)
        gk = kd.square().sum(dim=-1) < k_grp.square().sum(dim=-1)
        gv = vd.square().sum(dim=-1) < v_grp.square().sum(dim=-1)
        kg, vg = _ensure_gates()
        flat_idx = sorted_idx.reshape(-1)
        k_rot[flat_idx] = (
            torch.where(gk.unsqueeze(-1), kd, k_grp).reshape(-1, Hk, D).to(k_rot.dtype)
        )
        v_rot[flat_idx] = (
            torch.where(gv.unsqueeze(-1), vd, v_grp).reshape(-1, Hk, D).to(v_rot.dtype)
        )
        kg[flat_idx] = (gk.reshape(-1, Hk).to(torch.uint8) & 1) | 2
        vg[flat_idx] = gv.reshape(-1, Hk).to(torch.uint8) & 1

    # Step B: Partial prefill sub-blocks starting at off_t == 0 (without carry-forward donor)
    # Uses exact per-group median (robust even at ns_cnt == 4 where 3*mean allows 9x outliers)
    # AND independent K & V outlier filtering (protects QK-norm models from V-outliers).
    if bool(partial_exact_u.any()):
        pe_subs_idx = partial_exact_u.nonzero(as_tuple=False).squeeze(-1)
        P_e = int(pe_subs_idx.numel())
        u_to_pe = torch.full((U,), -1, device=device, dtype=torch.int64)
        u_to_pe[pe_subs_idx] = torch.arange(P_e, device=device, dtype=torch.int64)
        pe_v_pos = partial_exact_u[inv].nonzero(as_tuple=False).squeeze(-1)
        pe_tok_idx = valid_idx[pe_v_pos]
        pe_grp = u_to_pe[inv[pe_v_pos]]
        pe_ns = non_sink_v[pe_v_pos]

        kf_pe = k_rot[pe_tok_idx].float()
        vf_pe = v_rot[pe_tok_idx].float()
        pe_off = off_v[pe_v_pos]
        ns_pos = pe_ns.nonzero(as_tuple=False).squeeze(-1)
        grp_ns = pe_grp[ns_pos]
        off_ns = pe_off[ns_pos].clamp(0, max(0, sub_blk - 1))
        kf_ns = kf_pe[ns_pos]
        vf_ns = vf_pe[ns_pos]
        kn_ns = kf_ns.square().sum(dim=-1).sqrt()  # [N_ns, Hk]
        vn_ns = vf_ns.square().sum(dim=-1).sqrt()
        # Vectorized chunked scatter into [G_c, sub_blk, Hk, D] (0 Python group loops,
        # 0 per-group `.any()` syncs, exact 50% median breakdown even at ns_cnt == 4).
        k_mu_pe = torch.zeros((P_e, Hk, D), device=device, dtype=torch.float32)
        v_mu_pe = torch.zeros((P_e, Hk, D), device=device, dtype=torch.float32)
        g_chunk = 256
        for g0 in range(0, P_e, g_chunk):
            g1 = min(g0 + g_chunk, P_e)
            gc = g1 - g0
            in_c = (grp_ns >= g0) & (grp_ns < g1)
            c_idx = in_c.nonzero(as_tuple=False).squeeze(-1)
            if c_idx.numel() == 0:
                continue
            lg = grp_ns[c_idx] - g0
            lo = off_ns[c_idx]
            k_grid = torch.zeros((gc, sub_blk, Hk, D), device=device, dtype=torch.float32)
            v_grid = torch.zeros((gc, sub_blk, Hk, D), device=device, dtype=torch.float32)
            kn_grid = torch.full((gc, sub_blk, Hk), float("nan"), device=device, dtype=torch.float32)
            vn_grid = torch.full((gc, sub_blk, Hk), float("nan"), device=device, dtype=torch.float32)
            k_grid[lg, lo] = kf_ns[c_idx]
            v_grid[lg, lo] = vf_ns[c_idx]
            kn_c = kn_ns[c_idx]
            vn_c = vn_ns[c_idx]
            kn_grid[lg, lo] = torch.where(torch.isfinite(kn_c), kn_c, torch.full_like(kn_c, float("nan")))
            vn_grid[lg, lo] = torch.where(torch.isfinite(vn_c), vn_c, torch.full_like(vn_c, float("nan")))
            fk_g = torch.isfinite(kn_grid)
            fv_g = torch.isfinite(vn_grid)
            k_med = torch.nanmedian(kn_grid, dim=1, keepdim=True).values.clamp_min(1e-6)
            v_med = torch.nanmedian(vn_grid, dim=1, keepdim=True).values.clamp_min(1e-6)
            ik = fk_g & (kn_grid <= 3.0 * k_med)
            iv = fv_g & (vn_grid <= 3.0 * v_med)
            ik_eff = torch.where(ik.any(dim=1, keepdim=True), ik, fk_g)
            iv_eff = torch.where(iv.any(dim=1, keepdim=True), iv, fv_g)
            k_mu_pe[g0:g1] = (
                torch.where(ik_eff.unsqueeze(-1), k_grid, 0.0).sum(dim=1)
                / ik_eff.float().sum(dim=1).clamp_min(1.0).unsqueeze(-1)
            )
            v_mu_pe[g0:g1] = (
                torch.where(iv_eff.unsqueeze(-1), v_grid, 0.0).sum(dim=1)
                / iv_eff.float().sum(dim=1).clamp_min(1.0).unsqueeze(-1)
            )
        k_mu_pe_f16 = (
            torch.nan_to_num(k_mu_pe, nan=0.0, posinf=65504.0, neginf=-65504.0)
            .clamp(-65504.0, 65504.0)
            .to(torch.float16)
        ).contiguous()
        v_mu_pe_f16 = (
            torch.nan_to_num(v_mu_pe, nan=0.0, posinf=65504.0, neginf=-65504.0)
            .clamp(-65504.0, 65504.0)
            .to(torch.float16)
        ).contiguous()
        pe_sub_ids = uniq_subs[pe_subs_idx]
        sb_pe, ss_pe = pe_sub_ids // n_sub, pe_sub_ids % n_sub
        kv_sub4d[sb_pe, ss_pe, :, kmu0:kmu1] = k_mu_pe_f16.view(torch.uint8)
        kv_sub4d[sb_pe, ss_pe, :, vmu0:vmu1] = v_mu_pe_f16.view(torch.uint8)

        kd_pe = kf_pe - k_mu_pe_f16[pe_grp].float()
        vd_pe = vf_pe - v_mu_pe_f16[pe_grp].float()
        gk_pe = kd_pe.square().sum(dim=-1) < kf_pe.square().sum(dim=-1)
        gv_pe = vd_pe.square().sum(dim=-1) < vf_pe.square().sum(dim=-1)
        kg, vg = _ensure_gates()
        k_rot[pe_tok_idx] = torch.where(gk_pe.unsqueeze(-1), kd_pe, kf_pe).to(k_rot.dtype)
        v_rot[pe_tok_idx] = torch.where(gv_pe.unsqueeze(-1), vd_pe, vf_pe).to(v_rot.dtype)
        kg[pe_tok_idx] = (gk_pe.to(torch.uint8) & 1) | 2
        vg[pe_tok_idx] = gv_pe.to(torch.uint8) & 1

    # Step C: Causal carry-forward copy (`copy_sub_src -> copy_sub_dst`) for `< 4`-tok
    # partial sub-blocks with `s_idx > 0` (skipped when `defer_copy_subs=True` so 3-phase
    # store can finalize completing sub-blocks BEFORE copying their finalized DC!).
    copied_dst_u = torch.zeros(U, device=device, dtype=torch.bool)
    if (
        (not defer_copy_subs)
        and copy_sub_src is not None
        and copy_sub_dst is not None
        and copy_sub_src.numel() > 0
        and copy_sub_dst.numel() > 0
    ):
        src_s = copy_sub_src.to(device=device, dtype=torch.int64)
        dst_s = copy_sub_dst.to(device=device, dtype=torch.int64)
        n_cp = min(int(src_s.shape[0]), int(dst_s.shape[0]))
        src_s, dst_s = src_s[:n_cp], dst_s[:n_cp]
        max_sub_id = num_kv_blks * n_sub
        v_cp = (
            (src_s >= 0)
            & (src_s < max_sub_id)
            & (dst_s >= 0)
            & (dst_s < max_sub_id)
            & (src_s != dst_s)
        )
        exact_computed_subs = uniq_subs[full_u | partial_exact_u]
        if exact_computed_subs.numel() > 0:
            v_cp = v_cp & (~torch.isin(dst_s, exact_computed_subs))
        if bool(v_cp.any()):
            src_s, dst_s = src_s[v_cp], dst_s[v_cp]
            spb, ssb = src_s // n_sub, src_s % n_sub
            dpb, dsb = dst_s // n_sub, dst_s % n_sub
            kv_sub4d[dpb, dsb, :, kmu0:kmu1] = kv_sub4d[spb, ssb, :, kmu0:kmu1]
            kv_sub4d[dpb, dsb, :, vmu0:vmu1] = kv_sub4d[spb, ssb, :, vmu0:vmu1]
            copied_dst_u = torch.isin(uniq_subs, dst_s)

    # Step D: Continuation sub-blocks (`off_t > 0`, `has_off0 == False`) AND copied `< 4`-tok
    # carry-forward sub-blocks read their existing immutable `KMU/VMU` and encode with `g_t`.
    read_existing_u = cont_u | (
        (counts < sub_blk) & has_off0_u & (~partial_exact_u) & copied_dst_u
    )
    if bool(read_existing_u.any()):
        re_subs_idx = read_existing_u.nonzero(as_tuple=False).squeeze(-1)
        R_e = int(re_subs_idx.numel())
        u_to_re = torch.full((U,), -1, device=device, dtype=torch.int64)
        u_to_re[re_subs_idx] = torch.arange(R_e, device=device, dtype=torch.int64)
        re_v_pos = read_existing_u[inv].nonzero(as_tuple=False).squeeze(-1)
        re_tok_idx = valid_idx[re_v_pos]
        re_grp = u_to_re[inv[re_v_pos]]

        re_sub_ids = uniq_subs[re_subs_idx]
        sb_re, ss_re = re_sub_ids // n_sub, re_sub_ids % n_sub
        k_mu_re = kv_sub4d[sb_re, ss_re, :, kmu0:kmu1].contiguous().view(torch.float16).float()
        v_mu_re = kv_sub4d[sb_re, ss_re, :, vmu0:vmu1].contiguous().view(torch.float16).float()
        kf_re = k_rot[re_tok_idx].float()
        vf_re = v_rot[re_tok_idx].float()
        kd_re = kf_re - k_mu_re[re_grp]
        vd_re = vf_re - v_mu_re[re_grp]
        gk_re = kd_re.square().sum(dim=-1) < kf_re.square().sum(dim=-1)
        gv_re = vd_re.square().sum(dim=-1) < vf_re.square().sum(dim=-1)
        kg, vg = _ensure_gates()
        k_rot[re_tok_idx] = torch.where(gk_re.unsqueeze(-1), kd_re, kf_re).to(k_rot.dtype)
        v_rot[re_tok_idx] = torch.where(gv_re.unsqueeze(-1), vd_re, vf_re).to(v_rot.dtype)
        kg[re_tok_idx] = (gk_re.to(torch.uint8) & 1) | 2
        vg[re_tok_idx] = gv_re.to(torch.uint8) & 1

    return k_gate, v_gate, completing_subs


def _launch_planar_store(
    k_rot: torch.Tensor,
    v_rot: torch.Tensor,
    kv_sub4d: torch.Tensor,
    sm: torch.Tensor,
    cb_k: torch.Tensor,
    thr_k: torch.Tensor,
    cb_v: torch.Tensor,
    thr_v: torch.Tensor,
    block_size: int,
    sub_blk: int,
    preset: ManifoldPreset,
    k_gate: torch.Tensor | None = None,
    v_gate: torch.Tensor | None = None,
    *,
    block_table: torch.Tensor | None = None,
    seq_lens: torch.Tensor | None = None,
    q_len: int = 1,
    phase_mode: int = 0,
    is_swa: bool = False,
    blk_to_sink: torch.Tensor | None = None,
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
    fuse_finalize_dc: bool = False,
    skip_sinks_blk0: bool = True,
) -> None:
    N = min(int(k_rot.shape[0]), int(sm.shape[0]))
    if N <= 0:
        return
    if k_rot.stride(-1) != 1:
        k_rot = k_rot.contiguous()
    if v_rot.stride(-1) != 1:
        v_rot = v_rot.contiguous()
    Hk, D = int(k_rot.shape[1]), int(k_rot.shape[2])
    has_gates = k_gate is not None and v_gate is not None
    use_causal = (not has_gates) and (block_table is not None) and (seq_lens is not None)
    dg = k_gate if k_gate is not None else kv_sub4d
    dvg = v_gate if v_gate is not None else kv_sub4d
    if use_causal:
        assert block_table is not None and seq_lens is not None
        bt_p = (
            block_table
            if block_table.dtype == torch.int32 and block_table.is_contiguous()
            else block_table.to(torch.int32).contiguous()
        )
        sl_p = (
            seq_lens
            if seq_lens.dtype == torch.int32 and seq_lens.is_contiguous()
            else seq_lens.to(torch.int32).contiguous()
        )
        bt_stride0 = bt_p.stride(0)
        max_bt_cols = int(bt_p.shape[1])
        num_reqs = int(sl_p.shape[0])
    else:
        bt_p = sm
        sl_p = sm
        bt_stride0 = 1
        max_bt_cols = 0
        num_reqs = 0
    has_exact_sinks = (
        use_causal
        and blk_to_sink is not None
        and sink_k is not None
        and sink_v is not None
    )
    need_sink_copyback = False
    if has_exact_sinks:
        assert blk_to_sink is not None and sink_k is not None and sink_v is not None
        b2s_p = (
            blk_to_sink
            if blk_to_sink.dtype == torch.int32 and blk_to_sink.is_contiguous()
            else blk_to_sink.to(torch.int32).contiguous()
        )
        sk_p, sv_p, need_sink_copyback = _prepare_sink_buffers_inplace(sink_k, sink_v)
        b2s_len = int(b2s_p.numel())
        n_sink_slots = int(sk_p.shape[0])
        sk_s0, sk_s1, sk_s2 = sk_p.stride(0), sk_p.stride(1), sk_p.stride(2)
    else:
        b2s_p = sm
        sk_p = k_rot
        sv_p = v_rot
        b2s_len = 0
        n_sink_slots = 0
        sk_s0 = sk_s1 = sk_s2 = 0
    eff_q_c = max(1, int(q_len))
    do_fuse_fin = bool(fuse_finalize_dc and use_causal and eff_q_c == 1)
    do_fresh_dc = bool(use_causal and eff_q_c == 1)
    if do_fuse_fin or do_fresh_dc:
        cb_k_u = _get_unpack_cb_f32_side(preset.k_bits, preset.is_s4d_k, k_rot.device)
        cb_v_u = _get_unpack_cb_f32_side(preset.v_bits, preset.is_s4d_v, k_rot.device)
    else:
        cb_k_u = cb_k
        cb_v_u = cb_v
    v_ols_inv = _v_ols_deshrink_factor(
        preset.v_bits, preset.is_s4d_v, preset.v_use_proj_exact
    )
    sm_maj = _get_sm_major(k_rot.device)
    n_stages = 1 if ((0 < sm_maj < 8) or _is_rocm_hip()) else 2
    n_warps = 2 if D <= 128 else 4
    launch_extra = _triton_launch_extra(
        k_rot.device, num_stages=n_stages, num_warps=n_warps, head_dim=D, uses_dot=False
    )
    with _device_ctx(k_rot.device):
        _manifold_store_planar_kernel[(N, Hk)](
            k_rot,
            v_rot,
            dg,
            dvg,
            kv_sub4d,
            sm,
            bt_p,
            sl_p,
            cb_k,
            thr_k,
            cb_v,
            thr_v,
            b2s_p,
            sk_p,
            sv_p,
            cb_k_u,
            cb_v_u,
            int(kv_sub4d.shape[0]),
            max_bt_cols,
            num_reqs,
            b2s_len,
            n_sink_slots,
            k_rot.stride(0),
            k_rot.stride(1),
            v_rot.stride(0),
            v_rot.stride(1),
            dg.stride(0) if has_gates else 0,
            dg.stride(1) if has_gates else 0,
            kv_sub4d.stride(0),
            kv_sub4d.stride(1),
            kv_sub4d.stride(2),
            bt_stride0,
            sk_s0,
            sk_s1,
            sk_s2,
            BLOCK_SIZE=block_size,
            SUB_BLK=sub_blk,
            HEAD_DIM=D,
            K_BITS=preset.k_bits,
            V_BITS=preset.v_bits,
            V_USE_PROJ_EXACT=preset.v_use_proj_exact,
            HAS_GATES=has_gates,
            IS_S4D_K=preset.is_s4d_k,
            IS_S4D_V=preset.is_s4d_v,
            USE_CAUSAL_DC=use_causal,
            Q_LEN=eff_q_c,
            PHASE_MODE=int(phase_mode),
            IS_SWA=bool(is_swa),
            HAS_EXACT_SINKS=has_exact_sinks,
            FUSE_FINALIZE_DC=do_fuse_fin,
            SKIP_SINKS_BLK0=bool(skip_sinks_blk0),
            FRESH_CAUSAL_DC=do_fresh_dc,
            V_OLS_INV=v_ols_inv,
            **launch_extra,
        )
    if need_sink_copyback and sink_k is not None and sink_v is not None:
        sink_k.copy_(sk_p)
        sink_v.copy_(sv_p)


def find_contiguous_full_subblocks(
    sm: torch.Tensor, sub_blk: int, *, max_slots: int | None = None
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, bool]:
    """Identify all contiguous aligned `sub_blk`-token runs in `slot_mapping`.

    Returns `(tok_starts, sub_ids, rem_idx, rem_has_full)` where:
      - `tok_starts` (int64, shape `(M,)`) are start offsets in `sm` for each full
        contiguous subblock (non-overlapping because `sm[i] % sub_blk == 0`).
      - `sub_ids` (int64, shape `(M,)`) are `sm[tok_starts] // sub_blk`.
      - `rem_idx` (int64 or None) are remaining valid token indices (`sm >= 0`) not
        covered by `tok_starts`, or `None` when every token is covered.
      - `rem_has_full` is True iff any non-contiguous subblock in `rem_idx` still
        accumulates `sub_blk` tokens (scattered/permuted slots).
    Returns `(None, None, None, True)` when no contiguous full subblocks exist.
    """
    N = sm.shape[0]
    if sub_blk < 2 or N < sub_blk or (sub_blk & (sub_blk - 1)) != 0:
        return None, None, None, True
    sm64 = (
        sm
        if sm.dtype == torch.int64 and sm.is_contiguous()
        else sm.to(torch.int64).contiguous()
    )
    is_step = (sm64[1:] == (sm64[:-1] + 1)) & (sm64[:-1] >= 0)
    if max_slots is not None:
        is_step = is_step & (sm64[1:] < max_slots)
    cs = torch.empty(N, device=sm64.device, dtype=torch.int32)
    cs[0] = 0
    torch.cumsum(is_step, dim=0, dtype=torch.int32, out=cs[1:])
    m_cand = N - sub_blk + 1
    starts_cand = sm64[:m_cand]
    full_mask = (
        (starts_cand >= 0)
        & ((starts_cand & (sub_blk - 1)) == 0)
        & ((cs[sub_blk - 1 :] - cs[:m_cand]) == (sub_blk - 1))
    )
    if max_slots is not None:
        full_mask = full_mask & ((starts_cand + sub_blk) <= max_slots)
    tok_starts = full_mask.nonzero(as_tuple=False).squeeze(-1)
    m_full = int(tok_starts.numel())
    if m_full == 0:
        return None, None, None, True
    sub_ids = (sm64[tok_starts] // sub_blk).contiguous()
    if m_full * sub_blk == N:
        return tok_starts.contiguous(), sub_ids, None, False
    covered = torch.zeros(N, device=sm64.device, dtype=torch.bool)
    ar = torch.arange(sub_blk, device=sm64.device, dtype=torch.int64)
    covered[(tok_starts[:, None] + ar[None, :]).reshape(-1)] = True
    valid_rem = sm64 >= 0
    if max_slots is not None:
        valid_rem = valid_rem & (sm64 < max_slots)
    rem_idx = (~covered & valid_rem).nonzero(as_tuple=False).squeeze(-1)
    if rem_idx.numel() == 0:
        return tok_starts.contiguous(), sub_ids, None, False
    rem_has_full = False
    if rem_idx.numel() >= sub_blk:
        _, cnts = torch.unique(sm64[rem_idx] // sub_blk, return_counts=True)
        rem_has_full = bool((cnts == sub_blk).any())
    return tok_starts.contiguous(), sub_ids, rem_idx.contiguous(), rem_has_full


def _is_dual_band_active(carrier: object | None) -> bool:
    if carrier is None:
        return False
    cached = getattr(carrier, "_mkv_any_active", None)
    if cached is not None:
        return bool(cached)
    n_fast = int(getattr(carrier, "num_fast_pairs", 0))
    if n_fast <= 0:
        return False
    mask = getattr(carrier, "active_mask", None)
    if mask is None:
        res = True
    elif isinstance(mask, torch.Tensor):
        if _is_graph_capturing(mask.device):
            return True
        res = bool(mask.any().item())
    else:
        res = bool(mask)
    try:
        object.__setattr__(carrier, "_mkv_any_active", res)
    except Exception:
        pass
    return res


def _prune_dual_band_cache() -> None:
    if len(_DUAL_BAND_QAB_CACHE) < 256:
        return
    dead = [
        k
        for k, entry in _DUAL_BAND_QAB_CACHE.items()
        if isinstance(entry[0], weakref.ReferenceType) and entry[0]() is None
    ]
    for k in dead:
        _DUAL_BAND_QAB_CACHE.pop(k, None)
    while len(_DUAL_BAND_QAB_CACHE) >= 256:
        _DUAL_BAND_QAB_CACHE.pop(next(iter(_DUAL_BAND_QAB_CACHE)))


def prewarm_dual_band_carrier(
    carrier: object | None, device: torch.device, num_heads: int
) -> None:
    """Cache GPU-resident Dual-Band carrier tensors before CUDA graph capture (zero H2D syncs)."""
    dev = _canon_device(device)
    if carrier is None or _is_graph_capturing(dev):
        return
    if not _is_dual_band_active(carrier):
        return
    M = int(getattr(carrier, "num_fast_pairs", 0))
    if M <= 0 or M > 16:
        return
    Hk_c = int(carrier.c_fast.shape[0])  # type: ignore[attr-defined]
    num_kv_groups = _validate_gqa(int(num_heads), Hk_c)
    cf_ver = _tensor_version(carrier.c_fast)  # type: ignore[attr-defined]
    mk_ver = _tensor_version(carrier.active_mask)  # type: ignore[attr-defined]
    key = (id(carrier), str(dev), int(num_heads), cf_ver, mk_ver)
    with _CACHE_LOCK:
        entry = _DUAL_BAND_QAB_CACHE.get(key)
        if entry is not None:
            ref = entry[0]
            if (isinstance(ref, weakref.ReferenceType) and ref() is carrier) or ref is carrier:
                return
    with torch.inference_mode(False), torch.no_grad():
        cf = carrier.c_fast.detach().to(device=dev, dtype=torch.float32)  # type: ignore[attr-defined]
        mask = carrier.active_mask.detach().to(device=dev).view(-1, 1, 1)  # type: ignore[attr-defined]
        cf = torch.where(mask, cf, torch.zeros_like(cf))
        cf_q = cf.repeat_interleave(num_kv_groups, dim=0)
        c_re_q = cf_q[:, :, 0].contiguous()
        c_im_q = cf_q[:, :, 1].contiguous()
        omega_dt = torch.float64 if _device_supports_fp64(dev) else torch.float32
        omega_dev = torch.zeros((16,), device=dev, dtype=omega_dt)
        omega_dev[:M] = carrier.omega_fast.detach().to(device=dev, dtype=omega_dt)  # type: ignore[attr-defined]
        omega_dev = omega_dev.contiguous()
        pair_idx_dev = carrier.fast_pair_indices.detach().to(device=dev).clone()  # type: ignore[attr-defined]
    with _CACHE_LOCK:
        _prune_dual_band_cache()
        prefix = (id(carrier), str(dev), int(num_heads))
        for stale_k in [k for k in _DUAL_BAND_QAB_CACHE if k[:3] == prefix and k != key]:
            _DUAL_BAND_QAB_CACHE.pop(stale_k, None)
        try:
            ref_obj: object = weakref.ref(
                carrier,
                lambda _r, _k=key: _DUAL_BAND_QAB_CACHE.pop(_k, None)
                if (_DUAL_BAND_QAB_CACHE.get(_k) or (None,))[0] is _r
                else None,
            )
        except TypeError:
            ref_obj = carrier
        _DUAL_BAND_QAB_CACHE[key] = (ref_obj, c_re_q, c_im_q, omega_dev, pair_idx_dev)


def _strip_dual_band_keys(
    key: torch.Tensor,
    positions: torch.Tensor,
    carrier: object | None,
) -> torch.Tensor:
    """Subtract fast-band pre-RoPE carrier `R(omega * t) c_fast` from post-RoPE keys `(N, Hk, D)`."""
    if not _is_dual_band_active(carrier) or key.shape[0] == 0:
        return key
    from gigakv.codec import subtract_fast_carrier_post_rope

    return subtract_fast_carrier_post_rope(key, positions, carrier).to(key.dtype)  # type: ignore[arg-type]


def _prepare_dual_band_q_ab(
    query: torch.Tensor,
    carrier: object | None,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Precompute `(db_a, db_b, omega_f64)` padded to `M_PAD=16` for Triton Dual-Band kernels.

    `query` has shape `(*lead, Hq, D)`. Returns `(db_a, db_b)` of shape `(*lead, Hq, 16)`
    already multiplied by `scale`, and `omega_f64` of shape `(16,)` in float64 (or float32
    on non-FP64 XPU, where Triton Dual-Band is bypassed in favor of CPU-reanchored fallback).
    """
    if not _is_dual_band_active(carrier):
        return None
    from gigakv.codec import _extract_rope_pairs

    dev = _canon_device(query.device)
    M = int(carrier.num_fast_pairs)  # type: ignore[attr-defined]
    if M <= 0 or M > 16:
        return None
    Hq = int(query.shape[-2])
    Hk_c = int(carrier.c_fast.shape[0])  # type: ignore[attr-defined]
    num_kv_groups = _validate_gqa(Hq, Hk_c)
    cf_ver = _tensor_version(carrier.c_fast)  # type: ignore[attr-defined]
    mk_ver = _tensor_version(carrier.active_mask)  # type: ignore[attr-defined]
    key = (id(carrier), str(dev), int(Hq), cf_ver, mk_ver)
    cached_ok = False
    with _CACHE_LOCK:
        entry = _DUAL_BAND_QAB_CACHE.get(key)
        if entry is not None:
            ref = entry[0]
            if (isinstance(ref, weakref.ReferenceType) and ref() is carrier) or ref is carrier:
                cached_ok = True
                _, c_re_q, c_im_q, omega_f64, pair_idx = entry
    if not cached_ok:
        with torch.inference_mode(False), torch.no_grad():
            cf = carrier.c_fast.detach().to(device=dev, dtype=torch.float32)  # type: ignore[attr-defined]
            mask = carrier.active_mask.detach().to(device=dev).view(-1, 1, 1)  # type: ignore[attr-defined]
            cf = torch.where(mask, cf, torch.zeros_like(cf))
            cf_q = cf.repeat_interleave(num_kv_groups, dim=0)
            c_re_q = cf_q[:, :, 0].contiguous()
            c_im_q = cf_q[:, :, 1].contiguous()
            omega_dt = torch.float64 if _device_supports_fp64(dev) else torch.float32
            omega_f64 = torch.zeros((16,), device=dev, dtype=omega_dt)
            omega_f64[:M] = carrier.omega_fast.detach().to(device=dev, dtype=omega_dt)  # type: ignore[attr-defined]
            omega_f64 = omega_f64.contiguous()
            pair_idx = carrier.fast_pair_indices.detach().to(device=dev).clone()  # type: ignore[attr-defined]
        if not _is_graph_capturing(dev):
            with _CACHE_LOCK:
                _prune_dual_band_cache()
                try:
                    ref_obj: object = weakref.ref(
                        carrier,
                        lambda _r, _k=key: _DUAL_BAND_QAB_CACHE.pop(_k, None)
                        if (_DUAL_BAND_QAB_CACHE.get(_k) or (None,))[0] is _r
                        else None,
                    )
                except TypeError:
                    ref_obj = carrier
                _DUAL_BAND_QAB_CACHE[key] = (ref_obj, c_re_q, c_im_q, omega_f64, pair_idx)
    # Extract ONLY the 2*M <= 32 RoPE pairs BEFORE casting to FP32 (16x less VRAM!)
    q_re_raw, q_im_raw = _extract_rope_pairs(
        query,
        pair_idx,
        carrier.rotary_dim,  # type: ignore[attr-defined]
        is_neox_style=carrier.is_neox_style,  # type: ignore[attr-defined]
    )  # (*lead, Hq, M)
    q_re = torch.nan_to_num(q_re_raw.float(), nan=0.0, posinf=0.0, neginf=0.0)
    q_im = torch.nan_to_num(q_im_raw.float(), nan=0.0, posinf=0.0, neginf=0.0)
    lead_ones = (1,) * (query.ndim - 2)
    c_re = c_re_q.view(*lead_ones, Hq, M)
    c_im = c_im_q.view(*lead_ones, Hq, M)
    a_raw = (q_re * c_re + q_im * c_im) * float(scale)
    b_raw = (-q_re * c_im + q_im * c_re) * float(scale)
    if M == 16:
        return a_raw.contiguous(), b_raw.contiguous(), omega_f64
    db_a = torch.zeros((*query.shape[:-1], 16), device=dev, dtype=torch.float32)
    db_b = torch.zeros_like(db_a)
    db_a[..., :M] = a_raw
    db_b[..., :M] = b_raw
    return db_a.contiguous(), db_b.contiguous(), omega_f64


def dual_band_carrier_logit_addback_heads(
    query: torch.Tensor,
    carrier: object,
    pos_base: int,
    n_steps: int,
) -> torch.Tensor:
    """Multi-head GQA FP64-reanchored fast-band carrier logit add-back over `[pos_base..pos_base+n_steps)`.

    Chunks in `<= 64`-token sub-blocks and calls `dual_band_carrier_logit_addback` /
    `dual_band_phase_reanchored` per chunk so phase error stays `< 1e-6` even at `pos_base=900_000+`.

    Args:
        query: `(..., Hq, D)` post-RoPE query tensor.
        carrier: `DualBandCarrier` with `(Hk, M_fast, 2)` `c_fast`.
        pos_base: starting logical token position.
        n_steps: number of contiguous key positions.

    Returns:
        `(..., Hq, n_steps)` float32 unscaled carrier dot-product contribution `Delta z_t`.
    """
    dev = query.device
    if n_steps <= 0 or not _is_dual_band_active(carrier):
        return torch.zeros((*query.shape[:-1], max(0, n_steps)), device=dev, dtype=torch.float32)
    from gigakv.codec import _extract_rope_pairs

    Hq = int(query.shape[-2])
    cf = carrier.c_fast.to(device=dev, dtype=torch.float32)  # (Hk, M, 2)
    Hk = int(cf.shape[0])
    num_kv_groups = _validate_gqa(Hq, Hk)
    q_re_raw, q_im_raw = _extract_rope_pairs(
        query,
        carrier.fast_pair_indices.to(device=dev),  # type: ignore[attr-defined]
        carrier.rotary_dim,  # type: ignore[attr-defined]
        is_neox_style=carrier.is_neox_style,  # type: ignore[attr-defined]
    )  # (*lead, Hq, M)
    q_re = torch.nan_to_num(q_re_raw.float(), nan=0.0, posinf=0.0, neginf=0.0)
    q_im = torch.nan_to_num(q_im_raw.float(), nan=0.0, posinf=0.0, neginf=0.0)
    M = q_re.shape[-1]
    mask = carrier.active_mask.to(device=dev).view(-1, 1, 1)  # type: ignore[attr-defined]
    cf = torch.where(mask, cf, torch.zeros_like(cf))
    cf_q = cf.repeat_interleave(num_kv_groups, dim=0)  # (Hq, M, 2)
    lead_ones = (1,) * (query.ndim - 2)
    c_re = cf_q[:, :, 0].view(*lead_ones, Hq, M)
    c_im = cf_q[:, :, 1].view(*lead_ones, Hq, M)
    a_q = q_re * c_re + q_im * c_im
    b_q = -q_re * c_im + q_im * c_re
    omega = (
        carrier.omega_fast.detach().to(device=dev, dtype=torch.float64)  # type: ignore[attr-defined]
        if _device_supports_fp64(dev)
        else carrier.omega_fast  # type: ignore[attr-defined]
    )
    out = torch.empty((*query.shape[:-1], n_steps), device=dev, dtype=torch.float32)
    for off in range(0, n_steps, 64):
        chunk = min(64, n_steps - off)
        u, v = dual_band_phase_reanchored(
            int(pos_base) + off, chunk, omega, out_device=dev
        )
        out[..., off : off + chunk] = torch.matmul(a_q, u.T) + torch.matmul(b_q, v.T)
    return out


def manifold_store(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    R_k_mat: torch.Tensor | None = None,
    sink_token_mask: torch.Tensor | None = None,
    contig_hint: bool | None = None,
    return_rotated: bool = False,
    subblock_plan: tuple[
        torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, bool
    ]
    | None = None,
    *,
    dual_band_carrier: object | None = None,
    positions: torch.Tensor | None = None,
    absorbed_rv: bool = False,
    block_table: torch.Tensor | None = None,
    seq_lens: torch.Tensor | None = None,
    q_len: int = 1,
    skip_sinks_blk0: bool = True,
    copy_sub_src: torch.Tensor | None = None,
    copy_sub_dst: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
    is_swa: bool = False,
    zero_sync: bool = False,
    sanitize_v_return: bool = True,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    N_raw, Hk, D = key.shape
    N = min(int(N_raw), int(slot_mapping.shape[0]))
    if N == 0:
        return (key[:0], value[:0]) if return_rotated else None
    if N < N_raw:
        key = key[:N]
        value = value[:N]
        if sink_token_mask is not None:
            sink_token_mask = sink_token_mask[:N]
        if positions is not None:
            positions = positions[..., :N]
    _, block_size, _, ss = kv_cache.shape
    sub_blk = dc_subblock_size(block_size)
    expected_ss = slot_size(D, preset, block_size=block_size)
    if ss < expected_ss:
        raise ValueError(
            f"kv_cache slot_size={ss} < expected {expected_ss} for {preset.name} "
            f"(block_size={block_size})"
        )
    kv_sub4d = as_planar_subblocks(kv_cache, sub_blk)
    layout = subblock_layout(D, preset, sub_blk=sub_blk)
    on_gpu = key.is_cuda or getattr(key, "is_xpu", False)
    eff_q = max(1, int(q_len))
    work_dtype = (
        key.dtype if key.dtype in (torch.bfloat16, torch.float16) else torch.float32
    )
    key_eff = (
        _strip_dual_band_keys(key, positions, dual_band_carrier)
        if (_is_dual_band_active(dual_band_carrier) and positions is not None)
        else key
    )
    R_k_eff = R_k_mat if R_k_mat is not None else R_mat
    k_rot, v_rot = _rotate_kv_pair(
        key_eff,
        value,
        R_k_eff,
        R_mat,
        work_dtype,
        absorbed_rv=absorbed_rv,
        sanitize_v=(not absorbed_rv) or (return_rotated and sanitize_v_return),
    )
    sm_slice = slot_mapping[:N]
    sm = (
        sm_slice
        if sm_slice.dtype == torch.int64 and sm_slice.is_contiguous()
        else sm_slice.to(torch.int64).contiguous()
    )
    can_triton = (
        HAVE_TRITON
        and on_gpu
        and (D & (D - 1)) == 0
        and sub_blk > 0
        and (sub_blk & (sub_blk - 1)) == 0
    )
    in_cg_cap = _is_graph_capturing(key.device) or bool(zero_sync)
    # Rule B pure-GPU zero-host-sync fast path for uniform decode (`q_len == 1`) &
    # uniform spec-verify (`2 <= q_len < sub_blk`). Never bypass `eff_q < sub_blk`
    # during CG capture: `eff_q >= sub_blk` spans multiple sub-block boundaries in
    # parallel and would race on `KMU_OFF`/`VMU_OFF`. Also require exact
    # `N == num_reqs * eff_q` so a caller passing `block_table`/`seq_lens` for
    # multi-token prefill with default `q_len=1` NEVER silently drops tokens `1..N-1`!
    use_causal_fast = (
        block_table is not None
        and seq_lens is not None
        and eff_q < sub_blk
        and int(seq_lens.shape[0]) > 0
        and int(block_table.shape[0]) >= int(seq_lens.shape[0])
        and N == int(seq_lens.shape[0]) * eff_q
    )

    if use_causal_fast:
        assert block_table is not None and seq_lens is not None
        if can_triton:
            cb_k, thr_k = _get_encode_cb_thr(preset.k_bits, preset.is_s4d_k, key.device)
            cb_v, thr_v = _get_encode_cb_thr(preset.v_bits, preset.is_s4d_v, key.device)
            cb_k_u = _get_unpack_cb_f32_side(preset.k_bits, preset.is_s4d_k, key.device)
            cb_v_u = _get_unpack_cb_f32_side(preset.v_bits, preset.is_s4d_v, key.device)
            bt_p = (
                block_table
                if block_table.dtype == torch.int32 and block_table.is_contiguous()
                else block_table.to(torch.int32).contiguous()
            )
            sl_p = (
                seq_lens
                if seq_lens.dtype == torch.int32 and seq_lens.is_contiguous()
                else seq_lens.to(torch.int32).contiguous()
            )
            n_warps = 2 if D <= 128 else 4
            if eff_q == 1:
                # OPT-7: Fuse store + exact sink update + conditional subblock finalize_dc
                # into a SINGLE Triton launch for uniform q_len=1 decode!
                _launch_planar_store(
                    k_rot,
                    v_rot,
                    kv_sub4d,
                    sm,
                    cb_k,
                    thr_k,
                    cb_v,
                    thr_v,
                    block_size,
                    sub_blk,
                    preset,
                    block_table=bt_p,
                    seq_lens=sl_p,
                    q_len=1,
                    phase_mode=0,
                    is_swa=is_swa,
                    blk_to_sink=blk_to_sink,
                    sink_k=sink_k,
                    sink_v=sink_v,
                    fuse_finalize_dc=True,
                    skip_sinks_blk0=skip_sinks_blk0,
                )
            else:
                # 3-phase race-free verify: S0_ONLY (+ inline sinks) -> finalize_dc -> NON_S0_ONLY
                _launch_planar_store(
                    k_rot,
                    v_rot,
                    kv_sub4d,
                    sm,
                    cb_k,
                    thr_k,
                    cb_v,
                    thr_v,
                    block_size,
                    sub_blk,
                    preset,
                    block_table=bt_p,
                    seq_lens=sl_p,
                    q_len=eff_q,
                    phase_mode=1,
                    is_swa=is_swa,
                    blk_to_sink=blk_to_sink,
                    sink_k=sink_k,
                    sink_v=sink_v,
                )
                n_grid = min(N, int(sm.shape[0]))
                v_ols_inv = _v_ols_deshrink_factor(
                    preset.v_bits, preset.is_s4d_v, preset.v_use_proj_exact
                )
                with _device_ctx(key.device):
                    _manifold_subblock_finalize_dc_kernel[(n_grid, Hk)](
                        kv_sub4d,
                        sm,
                        sl_p,
                        sl_p,
                        sl_p,
                        cb_k_u,
                        cb_v_u,
                        int(kv_sub4d.shape[0]),
                        int(sl_p.shape[0]),
                        kv_sub4d.stride(0),
                        kv_sub4d.stride(1),
                        kv_sub4d.stride(2),
                        BLOCK_SIZE=block_size,
                        SUB_BLK=sub_blk,
                        HEAD_DIM=D,
                        K_BITS=preset.k_bits,
                        V_BITS=preset.v_bits,
                        IS_S4D_K=preset.is_s4d_k,
                        IS_S4D_V=preset.is_s4d_v,
                        Q_LEN=eff_q,
                        SKIP_SINKS_BLK0=bool(skip_sinks_blk0),
                        USE_SUB_LIST=False,
                        V_OLS_INV=v_ols_inv,
                        **_triton_launch_extra(
                            key.device, num_warps=n_warps, head_dim=D, uses_dot=False
                        ),
                    )
                _launch_planar_store(
                    k_rot,
                    v_rot,
                    kv_sub4d,
                    sm,
                    cb_k,
                    thr_k,
                    cb_v,
                    thr_v,
                    block_size,
                    sub_blk,
                    preset,
                    block_table=bt_p,
                    seq_lens=sl_p,
                    q_len=eff_q,
                    phase_mode=2,
                    is_swa=is_swa,
                )
            return (k_rot, v_rot) if return_rotated else None

        # CPU / non-Triton fallback mirroring exact Rule B causal DC carry-forward + finalize
        n_sub = block_size // sub_blk
        num_kv_blks = int(kv_sub4d.shape[0])
        B_fb = int(seq_lens.shape[0])
        max_bt_cols = int(block_table.shape[1])
        kp, vp = (D * preset.k_bits) // 8, (D * preset.v_bits) // 8
        k0, v0 = layout["k_codes"][0], layout["v_codes"][0]
        ksc0, vsc0 = layout["k_sc"][0], layout["v_sc"][0]
        kmu0, kmu1 = layout["k_mu"]
        vmu0, vmu1 = layout["v_mu"]

        def _cpu_causal_phase(phase_mode: int) -> list[tuple[int, int]]:
            fin_list: list[tuple[int, int]] = []
            tok_meta: list[
                tuple[int, int, int, int, torch.Tensor | None, torch.Tensor | None]
            ] = []
            copy_ops: list[tuple[int, int, int, int]] = []
            zero_ops: list[tuple[int, int]] = []
            for gi in range(min(N, int(sm.shape[0]))):
                s_i = int(sm[gi].item())
                if s_i < 0 or s_i >= num_kv_blks * block_size:
                    continue
                req_i = gi // eff_q
                if req_i >= B_fb:
                    continue
                sl_i = int(seq_lens[req_i].item())
                if sl_i <= 0:
                    continue
                q_i = gi - req_i * eff_q
                pos_i = sl_i - eff_q + q_i
                if pos_i < 0:
                    continue
                s_idx = pos_i // sub_blk
                if phase_mode == 1 and s_idx != 0:
                    continue
                if phase_mode == 2 and s_idx == 0:
                    continue
                pb, rem = divmod(s_i, block_size)
                sb, ot = divmod(rem, sub_blk)
                k_mu_t: torch.Tensor | None = None
                v_mu_t: torch.Tensor | None = None
                if ot <= q_i:
                    off0_valid = (ot == 0) or (
                        gi - ot >= 0
                        and int(sm[gi - ot].item()) == (s_i - ot)
                        and 0 <= int(sm[gi - ot].item()) < num_kv_blks * block_size
                    )
                    if off0_valid and s_idx > 0:
                        prev_s = s_idx - 1
                        prev_blk_idx, prev_sb = divmod(prev_s, n_sub)
                        prev_pb = (
                            int(block_table[req_i, prev_blk_idx].item())
                            if 0 <= prev_blk_idx < max_bt_cols
                            else -1
                        )
                        blk0_i = int(block_table[req_i, 0].item()) if max_bt_cols > 0 else -1
                        is_null_prev = (
                            (prev_pb == 0 and blk0_i == 0 and prev_blk_idx > 0)
                            or (bool(is_swa) and prev_pb == 0)
                        )
                        if 0 <= prev_pb < num_kv_blks and not is_null_prev:
                            if ot == 0 and eff_q == 1 and not (prev_pb == pb and prev_sb == sb):
                                _subblock_finalize_dc_cpu(
                                    kv_sub4d,
                                    pb,
                                    sb,
                                    D,
                                    sub_blk,
                                    preset,
                                    layout,
                                    skip4=bool(skip_sinks_blk0 and prev_s == 0),
                                    src_phys_blk=prev_pb,
                                    src_sub_in_blk=prev_sb,
                                    check_zero_dst=False,
                                    src_has_mu=True,
                                )
                                k_mu_t = (
                                    kv_sub4d[pb, sb, :, kmu0:kmu1]
                                    .contiguous()
                                    .view(torch.float16)
                                    .float()
                                )
                                v_mu_t = (
                                    kv_sub4d[pb, sb, :, vmu0:vmu1]
                                    .contiguous()
                                    .view(torch.float16)
                                    .float()
                                )
                            else:
                                k_mu_t = (
                                    kv_sub4d[prev_pb, prev_sb, :, kmu0:kmu1]
                                    .contiguous()
                                    .view(torch.float16)
                                    .float()
                                )
                                v_mu_t = (
                                    kv_sub4d[prev_pb, prev_sb, :, vmu0:vmu1]
                                    .contiguous()
                                    .view(torch.float16)
                                    .float()
                                )
                                if ot == 0 and not (prev_pb == pb and prev_sb == sb):
                                    copy_ops.append((prev_pb, prev_sb, pb, sb))
                        elif ot == 0:
                            zero_ops.append((pb, sb))
                    elif ot == 0:
                        zero_ops.append((pb, sb))
                else:
                    k_mu_t = (
                        kv_sub4d[pb, sb, :, kmu0:kmu1]
                        .contiguous()
                        .view(torch.float16)
                        .float()
                    )
                    v_mu_t = (
                        kv_sub4d[pb, sb, :, vmu0:vmu1]
                        .contiguous()
                        .view(torch.float16)
                        .float()
                    )
                tok_meta.append((gi, pb, sb, ot, k_mu_t, v_mu_t))
                if s_idx == 0 and ot == sub_blk - 1:
                    fin_list.append((pb, sb))
            if (
                phase_mode in (0, 1)
                and blk_to_sink is not None
                and sink_k is not None
                and sink_v is not None
            ):
                manifold_update_existing_sinks(
                    k_rot,
                    v_rot,
                    sm,
                    block_table,
                    seq_lens,
                    blk_to_sink,
                    sink_k,
                    sink_v,
                    q_len=eff_q,
                    block_size=block_size,
                )

            for pb_z, sb_z in zero_ops:
                kv_sub4d[pb_z, sb_z, :, kmu0:kmu1] = 0
                kv_sub4d[pb_z, sb_z, :, vmu0:vmu1] = 0
            for spb, ssb, dpb, dsb in copy_ops:
                kv_sub4d[dpb, dsb, :, kmu0:kmu1] = kv_sub4d[spb, ssb, :, kmu0:kmu1]
                kv_sub4d[dpb, dsb, :, vmu0:vmu1] = kv_sub4d[spb, ssb, :, vmu0:vmu1]

            if tok_meta:
                sel_idx = torch.tensor(
                    [t[0] for t in tok_meta], device=key.device, dtype=torch.int64
                )
                kf = k_rot.index_select(0, sel_idx).float()
                vf = v_rot.index_select(0, sel_idx).float()
                k_res = kf.clone()
                v_res = vf.clone()
                gk = torch.zeros((len(tok_meta), Hk), device=key.device, dtype=torch.uint8)
                gv = torch.zeros((len(tok_meta), Hk), device=key.device, dtype=torch.uint8)
                for row_i, (_, _, _, _, km_t, vm_t) in enumerate(tok_meta):
                    if km_t is not None and vm_t is not None:
                        kd = kf[row_i] - km_t
                        vd = vf[row_i] - vm_t
                        gkr = kd.square().sum(dim=-1) < kf[row_i].square().sum(dim=-1)
                        gvr = vd.square().sum(dim=-1) < vf[row_i].square().sum(dim=-1)
                        k_res[row_i] = torch.where(gkr.unsqueeze(-1), kd, kf[row_i])
                        v_res[row_i] = torch.where(gvr.unsqueeze(-1), vd, vf[row_i])
                        gk[row_i] = gkr.to(torch.uint8)
                        gv[row_i] = gvr.to(torch.uint8)
                k_codes, k_sc_b = _quantize_rotated_tensor_cpu(
                    k_res, preset.k_bits, preset, gate=gk, is_value=False
                )
                v_codes, v_sc_b = _quantize_rotated_tensor_cpu(
                    v_res, preset.v_bits, preset, gate=gv, is_value=True
                )
                for row_i, (_, pb, sb, ot, _, _) in enumerate(tok_meta):
                    kv_sub4d[pb, sb, :, k0 + ot * kp : k0 + (ot + 1) * kp] = k_codes[row_i]
                    kv_sub4d[pb, sb, :, v0 + ot * vp : v0 + (ot + 1) * vp] = v_codes[row_i]
                    kv_sub4d[pb, sb, :, ksc0 + ot * 2 : ksc0 + (ot + 1) * 2] = k_sc_b[row_i]
                    kv_sub4d[pb, sb, :, vsc0 + ot * 2 : vsc0 + (ot + 1) * 2] = v_sc_b[row_i]
            return fin_list

        if eff_q == 1:
            fin_s0 = _cpu_causal_phase(0)
            for pb_f, sb_f in fin_s0:
                _subblock_finalize_dc_cpu(
                    kv_sub4d,
                    pb_f,
                    sb_f,
                    D,
                    sub_blk,
                    preset,
                    layout,
                    skip4=bool(skip_sinks_blk0),
                )
        else:
            fin_s0 = _cpu_causal_phase(1)
            for pb_f, sb_f in fin_s0:
                _subblock_finalize_dc_cpu(
                    kv_sub4d,
                    pb_f,
                    sb_f,
                    D,
                    sub_blk,
                    preset,
                    layout,
                    skip4=bool(skip_sinks_blk0),
                )
            _cpu_causal_phase(2)
        return (k_rot, v_rot) if return_rotated else None

    def _derive_copy_subs_from_bt(
        sel_orig_idx: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if copy_sub_src is not None and copy_sub_dst is not None:
            return copy_sub_src, copy_sub_dst
        if block_table is None or seq_lens is None:
            return None, None
        B_d = int(seq_lens.shape[0])
        if B_d <= 0 or N != B_d * eff_q:
            return None, None
        n_sub_d = block_size // sub_blk
        max_bt_d = int(block_table.shape[1])
        max_slots_d = int(kv_sub4d.shape[0]) * block_size
        idx_iter = (
            sel_orig_idx.tolist() if sel_orig_idx is not None else list(range(N))
        )
        # Count distinct valid slot offsets per sub-block so full sub-blocks
        # (`counts == sub_blk`) are NEVER emitted as carry-forward copy destinations (#399 #1).
        sub_offs: dict[int, set[int]] = {}
        for orig_i in idx_iter:
            s_val = int(sm[orig_i].item())
            if 0 <= s_val < max_slots_d:
                sid = s_val // sub_blk
                s_set = sub_offs.get(sid)
                if s_set is None:
                    sub_offs[sid] = {s_val - sid * sub_blk}
                else:
                    s_set.add(s_val - sid * sub_blk)
        src_l: list[int] = []
        dst_l: list[int] = []
        seen_dst: set[int] = set()
        for orig_i in idx_iter:
            s_val = int(sm[orig_i].item())
            if s_val < 0 or s_val >= max_slots_d or (s_val % sub_blk) != 0:
                continue
            cur_sub_id = s_val // sub_blk
            if len(sub_offs.get(cur_sub_id, ())) >= sub_blk:
                continue
            req_i = orig_i // eff_q
            if req_i >= B_d:
                continue
            sl_i = int(seq_lens[req_i].item())
            if sl_i <= 0:
                continue
            q_i = orig_i - req_i * eff_q
            pos_i = max(0, sl_i - eff_q + q_i)
            s_idx = pos_i // sub_blk
            if s_idx <= 0:
                continue
            prev_s = s_idx - 1
            prev_blk_idx, prev_sb = divmod(prev_s, n_sub_d)
            if prev_blk_idx >= max_bt_d:
                continue
            prev_pb = int(block_table[req_i, prev_blk_idx].item())
            if prev_pb < 0 or prev_pb >= kv_sub4d.shape[0]:
                continue
            blk0_i = int(block_table[req_i, 0].item()) if max_bt_d > 0 else -1
            is_null_prev = (
                (prev_pb == 0 and blk0_i == 0 and prev_blk_idx > 0)
                or (bool(is_swa) and prev_pb == 0)
            )
            if is_null_prev:
                continue
            prev_sub_id = prev_pb * n_sub_d + prev_sb
            if prev_sub_id == cur_sub_id or cur_sub_id in seen_dst:
                continue
            seen_dst.add(cur_sub_id)
            src_l.append(prev_sub_id)
            dst_l.append(cur_sub_id)
        if not src_l:
            return None, None
        return (
            torch.tensor(src_l, device=key.device, dtype=torch.int64),
            torch.tensor(dst_l, device=key.device, dtype=torch.int64),
        )

    def _finalize_completing_subs(
        comp_subs: torch.Tensor | None,
        sel_orig_idx: torch.Tensor | None = None,
    ) -> None:
        if comp_subs is None or comp_subs.numel() == 0:
            return
        n_sub_f = block_size // sub_blk
        if not skip_sinks_blk0:
            skip4_mask = torch.zeros(
                comp_subs.shape, device=key.device, dtype=torch.bool
            )
        else:
            sb_comp = comp_subs % n_sub_f
            is_s0 = sb_comp == 0
            if positions is not None:
                pos_1d = (positions[0] if positions.ndim == 2 else positions).to(
                    device=key.device, dtype=torch.int64
                )
                if sel_orig_idx is not None:
                    sm_c = sm[sel_orig_idx]
                    pos_c = pos_1d[sel_orig_idx]
                else:
                    sm_c = sm
                    pos_c = pos_1d
                s0_end = (
                    (sm_c >= 0)
                    & ((sm_c % sub_blk) == (sub_blk - 1))
                    & (pos_c >= 0)
                    & (pos_c < sub_blk)
                )
                if bool(s0_end.any()):
                    s0_subs = sm_c[s0_end] // sub_blk
                    is_s0 = is_s0 & torch.isin(comp_subs, s0_subs)
                else:
                    is_s0 = torch.zeros_like(is_s0)
            elif block_table is not None:
                if seq_lens is not None and int(seq_lens.shape[0]) > 0 and N == int(seq_lens.shape[0]) * eff_q:
                    orig_idx = (
                        sel_orig_idx
                        if sel_orig_idx is not None
                        else torch.arange(N, device=key.device, dtype=torch.int64)
                    )
                    sm_c = sm[orig_idx]
                    req_c = orig_idx // eff_q
                    B_c = int(seq_lens.shape[0])
                    valid_req = req_c < B_c
                    req_safe = req_c.clamp(0, max(0, B_c - 1))
                    sl_c = seq_lens.to(device=key.device, dtype=torch.int64)[req_safe]
                    q_c = orig_idx - req_c * eff_q
                    pos_c = sl_c - eff_q + q_c
                    s0_end = (
                        valid_req
                        & (sl_c > 0)
                        & (sm_c >= 0)
                        & ((sm_c % sub_blk) == (sub_blk - 1))
                        & (pos_c >= 0)
                        & (pos_c < sub_blk)
                    )
                    if bool(s0_end.any()):
                        s0_subs = sm_c[s0_end] // sub_blk
                        is_s0 = is_s0 & torch.isin(comp_subs, s0_subs)
                    else:
                        is_s0 = torch.zeros_like(is_s0)
                elif block_table.shape[1] > 0:
                    blk0s = block_table[:, 0].to(
                        device=key.device, dtype=torch.int64
                    )
                    valid_b0 = blk0s >= 0
                    if bool(valid_b0.any()):
                        pb_comp = comp_subs // n_sub_f
                        is_s0 = is_s0 & torch.isin(pb_comp, blk0s[valid_b0])
                    else:
                        is_s0 = torch.zeros_like(is_s0)
            else:
                is_s0 = torch.zeros_like(is_s0)
            skip4_mask = is_s0
        skip4_u8 = skip4_mask.to(torch.uint8)
        if can_triton:
            cb_k_u = _get_unpack_cb_f32_side(preset.k_bits, preset.is_s4d_k, key.device)
            cb_v_u = _get_unpack_cb_f32_side(preset.v_bits, preset.is_s4d_v, key.device)
            v_ols_inv = _v_ols_deshrink_factor(
                preset.v_bits, preset.is_s4d_v, preset.v_use_proj_exact
            )
            with _device_ctx(key.device):
                _manifold_subblock_finalize_dc_kernel[(int(comp_subs.shape[0]), Hk)](
                    kv_sub4d,
                    sm,
                    sm,
                    comp_subs,
                    skip4_u8,
                    cb_k_u,
                    cb_v_u,
                    int(kv_sub4d.shape[0]),
                    0,
                    kv_sub4d.stride(0),
                    kv_sub4d.stride(1),
                    kv_sub4d.stride(2),
                    BLOCK_SIZE=block_size,
                    SUB_BLK=sub_blk,
                    HEAD_DIM=D,
                    K_BITS=preset.k_bits,
                    V_BITS=preset.v_bits,
                    IS_S4D_K=preset.is_s4d_k,
                    IS_S4D_V=preset.is_s4d_v,
                    Q_LEN=1,
                    SKIP_SINKS_BLK0=bool(skip_sinks_blk0),
                    USE_SUB_LIST=True,
                    V_OLS_INV=v_ols_inv,
                    **_triton_launch_extra(
                        key.device,
                        num_warps=2 if D <= 128 else 4,
                        head_dim=D,
                        uses_dot=False,
                    ),
                )
        else:
            for sid, sk4 in zip(comp_subs.tolist(), skip4_mask.tolist()):
                pb_f, sb_f = divmod(int(sid), n_sub_f)
                _subblock_finalize_dc_cpu(
                    kv_sub4d,
                    pb_f,
                    sb_f,
                    D,
                    sub_blk,
                    preset,
                    layout,
                    skip4=bool(sk4),
                )

    if can_triton:
        cb_k, thr_k = _get_encode_cb_thr(preset.k_bits, preset.is_s4d_k, key.device)
        cb_v, thr_v = _get_encode_cb_thr(preset.v_bits, preset.is_s4d_v, key.device)
        cb_v_unpack = _get_unpack_cb_f32_side(preset.v_bits, preset.is_s4d_v, key.device)
        if (
            sub_blk <= N
            and (sub_blk & (sub_blk - 1)) == 0
            and not in_cg_cap
        ):
            tok_starts: torch.Tensor | None = None
            sub_ids: torch.Tensor | None = None
            rem_idx: torch.Tensor | None = None
            rem_has_full = False
            max_slots_cap = int(kv_sub4d.shape[0]) * block_size
            if subblock_plan is not None:
                tok_starts, sub_ids, rem_idx, rem_has_full = subblock_plan
            elif contig_hint is True:
                m_fast = N // sub_blk
                aligned_n = m_fast * sub_blk
                cand_starts = torch.arange(
                    0, aligned_n, sub_blk, device=key.device, dtype=torch.int64
                )
                cand_sm = sm[cand_starts]
                valid_c = (
                    (cand_sm >= 0)
                    & ((cand_sm & (sub_blk - 1)) == 0)
                    & ((cand_sm + sub_blk) <= max_slots_cap)
                )
                if bool(valid_c.all()):
                    tok_starts = cand_starts
                    sub_ids = (cand_sm // sub_blk).contiguous()
                    if aligned_n < N:
                        rem_idx = torch.arange(
                            aligned_n, N, device=key.device, dtype=torch.int64
                        )
                else:
                    tok_starts, sub_ids, rem_idx, rem_has_full = (
                        find_contiguous_full_subblocks(
                            sm, sub_blk, max_slots=max_slots_cap
                        )
                    )
            elif contig_hint is not False:
                tok_starts, sub_ids, rem_idx, rem_has_full = (
                    find_contiguous_full_subblocks(
                        sm, sub_blk, max_slots=max_slots_cap
                    )
                )

            if tok_starts is not None and sub_ids is not None and tok_starts.numel() > 0:
                has_sm = sink_token_mask is not None
                sm_u8 = (
                    sink_token_mask.to(torch.uint8).contiguous()
                    if sink_token_mask is not None
                    else kv_sub4d
                )
                k_fused = k_rot if k_rot.stride(-1) == 1 else k_rot.contiguous()
                v_fused = v_rot if v_rot.stride(-1) == 1 else v_rot.contiguous()
                with _device_ctx(key.device):
                    _manifold_store_fused_subblock_kernel[(tok_starts.shape[0], Hk)](
                        k_fused,
                        v_fused,
                        kv_sub4d,
                        sub_ids,
                        tok_starts,
                        sm_u8,
                        cb_k,
                        thr_k,
                        cb_v,
                        thr_v,
                        cb_v_unpack,
                        int(kv_sub4d.shape[0]),
                        k_fused.stride(0),
                        k_fused.stride(1),
                        v_fused.stride(0),
                        v_fused.stride(1),
                        kv_sub4d.stride(0),
                        kv_sub4d.stride(1),
                        kv_sub4d.stride(2),
                        N_SUB=block_size // sub_blk,
                        SUB_BLK=sub_blk,
                        HEAD_DIM=D,
                        K_BITS=preset.k_bits,
                        V_BITS=preset.v_bits,
                        V_USE_PROJ_EXACT=preset.v_use_proj_exact,
                        HAS_SINK_MASK=has_sm,
                        IS_S4D_K=preset.is_s4d_k,
                        IS_S4D_V=preset.is_s4d_v,
                        V_USE_COHERENCE=preset.v_use_coherence,
                        **_triton_launch_extra(
                            key.device,
                            num_stages=1 if (0 < _get_sm_major(key.device) < 8) else None,
                            head_dim=D,
                            uses_dot=False,
                        ),
                    )
                if rem_idx is not None and rem_idx.numel() > 0:
                    k_rem = k_rot[rem_idx].contiguous()
                    v_rem = v_rot[rem_idx].contiguous()
                    sm_rem = sm[rem_idx].contiguous()
                    cp_src_rem, cp_dst_rem = _derive_copy_subs_from_bt(rem_idx)
                    has_cp_rem = (
                        cp_src_rem is not None
                        and cp_dst_rem is not None
                        and cp_src_rem.numel() > 0
                        and cp_dst_rem.numel() > 0
                    )
                    dropped_rem: list[torch.Tensor] = []
                    deferred_rem: list[torch.Tensor] = []
                    kg_rem, vg_rem, comp_rem = _compute_full_subblock_dc(
                        k_rem,
                        v_rem,
                        kv_sub4d,
                        sm_rem,
                        block_size,
                        sub_blk,
                        layout,
                        sink_token_mask=(
                            sink_token_mask[rem_idx]
                            if sink_token_mask is not None
                            else None
                        ),
                        copy_sub_src=cp_src_rem,
                        copy_sub_dst=cp_dst_rem,
                        defer_copy_subs=has_cp_rem,
                        dropped_idx_out=dropped_rem,
                        deferred_dst_subs_out=deferred_rem,
                    )
                    if dropped_rem:
                        sm_rem = sm_rem.clone()
                        sm_rem[dropped_rem[0]] = -1
                    def_subs_rem = deferred_rem[0] if deferred_rem else None
                    has_def_rem = def_subs_rem is not None and def_subs_rem.numel() > 0
                    if has_def_rem and comp_rem is not None and comp_rem.numel() > 0:
                        # 3-phase ordering when both completing & deferred carry-forward subs exist:
                        # store non-dst tokens -> finalize completing -> copy -> store dst tokens
                        assert cp_src_rem is not None and cp_dst_rem is not None and def_subs_rem is not None
                        rem_subs = torch.where(sm_rem >= 0, sm_rem // sub_blk, -1)
                        is_dst_tok = (sm_rem >= 0) & torch.isin(
                            rem_subs, def_subs_rem.to(sm_rem.device)
                        )
                        p1_idx = (~is_dst_tok).nonzero(as_tuple=False).squeeze(-1)
                        p3_idx = is_dst_tok.nonzero(as_tuple=False).squeeze(-1)
                        if p1_idx.numel() > 0:
                            _launch_planar_store(
                                k_rem[p1_idx].contiguous(),
                                v_rem[p1_idx].contiguous(),
                                kv_sub4d,
                                sm_rem[p1_idx].contiguous(),
                                cb_k,
                                thr_k,
                                cb_v,
                                thr_v,
                                block_size,
                                sub_blk,
                                preset,
                                kg_rem[p1_idx].contiguous() if kg_rem is not None else None,
                                vg_rem[p1_idx].contiguous() if vg_rem is not None else None,
                            )
                        _finalize_completing_subs(comp_rem, rem_idx)
                        if p3_idx.numel() > 0:
                            k_p3 = k_rem[p3_idx].contiguous()
                            v_p3 = v_rem[p3_idx].contiguous()
                            sm_p3 = sm_rem[p3_idx].contiguous()
                            keep_cp = torch.isin(
                                cp_dst_rem.to(def_subs_rem.device), def_subs_rem
                            )
                            kg_p3, vg_p3, _ = _compute_full_subblock_dc(
                                k_p3,
                                v_p3,
                                kv_sub4d,
                                sm_p3,
                                block_size,
                                sub_blk,
                                layout,
                                copy_sub_src=cp_src_rem[keep_cp.to(cp_src_rem.device)],
                                copy_sub_dst=cp_dst_rem[keep_cp.to(cp_dst_rem.device)],
                            )
                            _launch_planar_store(
                                k_p3,
                                v_p3,
                                kv_sub4d,
                                sm_p3,
                                cb_k,
                                thr_k,
                                cb_v,
                                thr_v,
                                block_size,
                                sub_blk,
                                preset,
                                kg_p3,
                                vg_p3,
                            )
                    else:
                        if has_def_rem:
                            # Apply deferred carry-forward copy ONLY to p3_idx (strictly deferred
                            # partial sub-blocks, NEVER already-centered full/continuation subs!)
                            assert cp_src_rem is not None and cp_dst_rem is not None and def_subs_rem is not None
                            rem_subs = torch.where(sm_rem >= 0, sm_rem // sub_blk, -1)
                            is_dst_tok = (sm_rem >= 0) & torch.isin(
                                rem_subs, def_subs_rem.to(sm_rem.device)
                            )
                            p3_idx = is_dst_tok.nonzero(as_tuple=False).squeeze(-1)
                            if p3_idx.numel() > 0:
                                k_p3 = k_rem[p3_idx].contiguous()
                                v_p3 = v_rem[p3_idx].contiguous()
                                sm_p3 = sm_rem[p3_idx].contiguous()
                                keep_cp = torch.isin(
                                    cp_dst_rem.to(def_subs_rem.device), def_subs_rem
                                )
                                kg_p3, vg_p3, _ = _compute_full_subblock_dc(
                                    k_p3,
                                    v_p3,
                                    kv_sub4d,
                                    sm_p3,
                                    block_size,
                                    sub_blk,
                                    layout,
                                    copy_sub_src=cp_src_rem[keep_cp.to(cp_src_rem.device)],
                                    copy_sub_dst=cp_dst_rem[keep_cp.to(cp_dst_rem.device)],
                                    defer_copy_subs=False,
                                )
                                k_rem[p3_idx] = k_p3
                                v_rem[p3_idx] = v_p3
                                if kg_p3 is not None and vg_p3 is not None:
                                    if kg_rem is None:
                                        kg_rem = torch.zeros(
                                            (int(k_rem.shape[0]), Hk),
                                            device=k_rem.device,
                                            dtype=torch.uint8,
                                        )
                                        vg_rem = torch.zeros_like(kg_rem)
                                    assert vg_rem is not None
                                    kg_rem[p3_idx] = kg_p3
                                    vg_rem[p3_idx] = vg_p3
                        _launch_planar_store(
                            k_rem,
                            v_rem,
                            kv_sub4d,
                            sm_rem,
                            cb_k,
                            thr_k,
                            cb_v,
                            thr_v,
                            block_size,
                            sub_blk,
                            preset,
                            kg_rem,
                            vg_rem,
                        )
                        _finalize_completing_subs(comp_rem, rem_idx)
                return (k_rot, v_rot) if return_rotated else None

    k_gate: torch.Tensor | None = None
    v_gate: torch.Tensor | None = None
    comp_subs: torch.Tensor | None = None
    # Never allow _compute_full_subblock_dc to mutate caller-owned key/value tensors
    # in-place (or autograd-tracked tensors under inference_mode/grad).
    k_work = (
        k_rot.detach().clone()
        if (return_rotated or k_rot.data_ptr() == key.data_ptr() or k_rot.requires_grad)
        else k_rot.detach()
    )
    v_work = (
        v_rot.detach().clone()
        if (return_rotated or absorbed_rv or v_rot.data_ptr() == value.data_ptr() or v_rot.requires_grad)
        else v_rot.detach()
    )
    sm_run = sm
    cp_src: torch.Tensor | None = None
    cp_dst: torch.Tensor | None = None
    has_cp_fb = False
    def_subs_fb: torch.Tensor | None = None
    if not in_cg_cap:
        cp_src, cp_dst = _derive_copy_subs_from_bt(None)
        has_cp_fb = (
            cp_src is not None
            and cp_dst is not None
            and cp_src.numel() > 0
            and cp_dst.numel() > 0
        )
        dropped_fb: list[torch.Tensor] = []
        deferred_fb: list[torch.Tensor] = []
        k_gate, v_gate, comp_subs = _compute_full_subblock_dc(
            k_work,
            v_work,
            kv_sub4d,
            sm_run,
            block_size,
            sub_blk,
            layout,
            sink_token_mask=sink_token_mask,
            copy_sub_src=cp_src,
            copy_sub_dst=cp_dst,
            defer_copy_subs=has_cp_fb,
            dropped_idx_out=dropped_fb,
            deferred_dst_subs_out=deferred_fb,
        )
        if dropped_fb:
            sm_run = sm_run.clone()
            sm_run[dropped_fb[0]] = -1
        if deferred_fb:
            def_subs_fb = deferred_fb[0]
    has_def_fb = def_subs_fb is not None and def_subs_fb.numel() > 0

    def _store_cpu_subset(
        k_sub: torch.Tensor,
        v_sub: torch.Tensor,
        sm_sub: torch.Tensor,
        kg_sub: torch.Tensor | None,
        vg_sub: torch.Tensor | None,
        sink_mask_sub: torch.Tensor | None = None,
    ) -> None:
        kg_bits = (kg_sub & 1) if kg_sub is not None else None
        vg_bits = (vg_sub & 1) if vg_sub is not None else None
        k_codes, k_sc_b = _quantize_rotated_tensor_cpu(
            k_sub.float(), preset.k_bits, preset, gate=kg_bits, is_value=False
        )
        v_codes, v_sc_b = _quantize_rotated_tensor_cpu(
            v_sub.float(), preset.v_bits, preset, gate=vg_bits, is_value=True
        )
        v_idx_l = ((sm_sub >= 0) & (sm_sub < kv_sub4d.shape[0] * block_size)).nonzero(
            as_tuple=False
        ).squeeze(-1)
        # Apply v_use_coherence strictly per FULL sub-block (excluding sink tokens),
        # mirroring GPU `_apply_online_v_coherence_subblock` with zero cross-request leakage (#399 #2).
        if preset.v_use_coherence and v_idx_l.numel() >= sub_blk:
            sm_v_c = sm_sub[v_idx_l]
            sub_v_c = sm_v_c // sub_blk
            uniq_c, inv_c, cnt_c = torch.unique(
                sub_v_c, return_inverse=True, return_counts=True
            )
            full_c = cnt_c == sub_blk
            if bool(full_c.any()):
                cb_v_c = (
                    None
                    if preset.is_s4d_v
                    else get_lloyd_max_codebook(preset.v_bits, v_sub.device)[0]
                )
                for u_i in full_c.nonzero(as_tuple=False).squeeze(-1).tolist():
                    pos_u = (inv_c == u_i).nonzero(as_tuple=False).squeeze(-1)
                    idx_u = v_idx_l[pos_u]
                    if sink_mask_sub is not None:
                        ns_u = ~sink_mask_sub[idx_u].to(torch.bool)
                    else:
                        ns_u = torch.ones((idx_u.numel(),), device=v_sub.device, dtype=torch.bool)
                    if not bool(ns_u.any()):
                        continue
                    v_sc_u16 = (
                        v_sc_b[idx_u]
                        .contiguous()
                        .view(torch.uint16)
                        .reshape(sub_blk, Hk)
                    )
                    sc_old, g_old = unpack_scale_gate_u16(v_sc_u16)
                    if preset.is_s4d_v:
                        q_v_u = s4d_decode_4d(v_codes[idx_u])
                    else:
                        assert cb_v_c is not None
                        q_v_u = cb_v_c[unpack_bits(v_codes[idx_u], preset.v_bits, D)]
                    y_ns = torch.nan_to_num(
                        v_sub[idx_u][ns_u].float(),
                        nan=0.0,
                        posinf=65504.0,
                        neginf=-65504.0,
                    ).clamp(-65504.0, 65504.0)
                    yh_ns = q_v_u[ns_u] * sc_old[ns_u].unsqueeze(-1)
                    c_star = compute_online_v_coherence_scale(y_ns, yh_ns)
                    v_sc_new_u16 = pack_scale_gate_u16(
                        sc_old * c_star.unsqueeze(0), (g_old > 0.0).to(torch.uint8)
                    )
                    v_sc_b[idx_u] = v_sc_new_u16.view(torch.uint8).reshape(sub_blk, Hk, 2)
        kp_l, vp_l = (D * preset.k_bits) // 8, (D * preset.v_bits) // 8
        k0_l, v0_l = layout["k_codes"][0], layout["v_codes"][0]
        ksc0_l, vsc0_l = layout["k_sc"][0], layout["v_sc"][0]
        kmu0_l, kmu1_l = layout["k_mu"]
        vmu0_l, vmu1_l = layout["v_mu"]
        for i in range(v_idx_l.numel()):
            vi = int(v_idx_l[i].item())
            s_i = int(sm_sub[vi].item())
            pb, rem = divmod(s_i, block_size)
            sb, ot = divmod(rem, sub_blk)
            if ot == 0 and (kg_sub is None or (int(kg_sub[vi, 0].item()) & 2) == 0):
                kv_sub4d[pb, sb, :, kmu0_l:kmu1_l] = 0
                kv_sub4d[pb, sb, :, vmu0_l:vmu1_l] = 0
            kv_sub4d[pb, sb, :, k0_l + ot * kp_l : k0_l + (ot + 1) * kp_l] = k_codes[vi]
            kv_sub4d[pb, sb, :, v0_l + ot * vp_l : v0_l + (ot + 1) * vp_l] = v_codes[vi]
            kv_sub4d[pb, sb, :, ksc0_l + ot * 2 : ksc0_l + (ot + 1) * 2] = k_sc_b[vi]
            kv_sub4d[pb, sb, :, vsc0_l + ot * 2 : vsc0_l + (ot + 1) * 2] = v_sc_b[vi]

    if has_def_fb and comp_subs is not None and comp_subs.numel() > 0:
        assert cp_src is not None and cp_dst is not None and def_subs_fb is not None
        all_subs = torch.where(sm_run >= 0, sm_run // sub_blk, -1)
        is_dst_tok = (sm_run >= 0) & torch.isin(all_subs, def_subs_fb.to(sm_run.device))
        p1_idx = (~is_dst_tok).nonzero(as_tuple=False).squeeze(-1)
        p3_idx = is_dst_tok.nonzero(as_tuple=False).squeeze(-1)
        if p1_idx.numel() > 0:
            if can_triton:
                _launch_planar_store(
                    k_work[p1_idx].contiguous(),
                    v_work[p1_idx].contiguous(),
                    kv_sub4d,
                    sm_run[p1_idx].contiguous(),
                    cb_k,
                    thr_k,
                    cb_v,
                    thr_v,
                    block_size,
                    sub_blk,
                    preset,
                    k_gate[p1_idx].contiguous() if k_gate is not None else None,
                    v_gate[p1_idx].contiguous() if v_gate is not None else None,
                )
            else:
                _store_cpu_subset(
                    k_work[p1_idx],
                    v_work[p1_idx],
                    sm_run[p1_idx],
                    k_gate[p1_idx] if k_gate is not None else None,
                    v_gate[p1_idx] if v_gate is not None else None,
                    sink_mask_sub=(
                        sink_token_mask[p1_idx] if sink_token_mask is not None else None
                    ),
                )
        _finalize_completing_subs(comp_subs)
        if p3_idx.numel() > 0:
            k_p3 = k_work[p3_idx].contiguous()
            v_p3 = v_work[p3_idx].contiguous()
            sm_p3 = sm_run[p3_idx].contiguous()
            keep_cp = torch.isin(cp_dst.to(def_subs_fb.device), def_subs_fb)
            kg_p3, vg_p3, _ = _compute_full_subblock_dc(
                k_p3,
                v_p3,
                kv_sub4d,
                sm_p3,
                block_size,
                sub_blk,
                layout,
                copy_sub_src=cp_src[keep_cp.to(cp_src.device)],
                copy_sub_dst=cp_dst[keep_cp.to(cp_dst.device)],
                defer_copy_subs=False,
            )
            if can_triton:
                _launch_planar_store(
                    k_p3,
                    v_p3,
                    kv_sub4d,
                    sm_p3,
                    cb_k,
                    thr_k,
                    cb_v,
                    thr_v,
                    block_size,
                    sub_blk,
                    preset,
                    kg_p3,
                    vg_p3,
                )
            else:
                _store_cpu_subset(
                    k_p3,
                    v_p3,
                    sm_p3,
                    kg_p3,
                    vg_p3,
                    sink_mask_sub=(
                        sink_token_mask[p3_idx] if sink_token_mask is not None else None
                    ),
                )
        return (k_rot, v_rot) if return_rotated else None

    if has_def_fb:
        assert cp_src is not None and cp_dst is not None and def_subs_fb is not None
        all_subs = torch.where(sm_run >= 0, sm_run // sub_blk, -1)
        is_dst_tok = (sm_run >= 0) & torch.isin(all_subs, def_subs_fb.to(sm_run.device))
        p3_idx = is_dst_tok.nonzero(as_tuple=False).squeeze(-1)
        if p3_idx.numel() > 0:
            k_p3 = k_work[p3_idx].contiguous()
            v_p3 = v_work[p3_idx].contiguous()
            sm_p3 = sm_run[p3_idx].contiguous()
            keep_cp = torch.isin(cp_dst.to(def_subs_fb.device), def_subs_fb)
            kg_p3, vg_p3, _ = _compute_full_subblock_dc(
                k_p3,
                v_p3,
                kv_sub4d,
                sm_p3,
                block_size,
                sub_blk,
                layout,
                copy_sub_src=cp_src[keep_cp.to(cp_src.device)],
                copy_sub_dst=cp_dst[keep_cp.to(cp_dst.device)],
                defer_copy_subs=False,
            )
            k_work[p3_idx] = k_p3
            v_work[p3_idx] = v_p3
            if kg_p3 is not None and vg_p3 is not None:
                if k_gate is None:
                    k_gate = torch.zeros(
                        (int(k_work.shape[0]), Hk),
                        device=k_work.device,
                        dtype=torch.uint8,
                    )
                    v_gate = torch.zeros_like(k_gate)
                assert v_gate is not None
                k_gate[p3_idx] = kg_p3
                v_gate[p3_idx] = vg_p3

    if can_triton:
        _launch_planar_store(
            k_work,
            v_work,
            kv_sub4d,
            sm_run,
            cb_k,
            thr_k,
            cb_v,
            thr_v,
            block_size,
            sub_blk,
            preset,
            k_gate,
            v_gate,
        )
        _finalize_completing_subs(comp_subs)
        return (k_rot, v_rot) if return_rotated else None

    _store_cpu_subset(
        k_work,
        v_work,
        sm_run,
        k_gate,
        v_gate,
        sink_mask_sub=sink_token_mask,
    )
    _finalize_completing_subs(comp_subs)
    return (k_rot, v_rot) if return_rotated else None


def _dequant_planar_subblock(
    kv_sub_slice: torch.Tensor,
    head_dim: int,
    sub_blk: int,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    R_k_inv_mat: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    rotated_space: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    M, Hk, _ = kv_sub_slice.shape
    layout = subblock_layout(head_dim, preset, sub_blk=sub_blk)
    kp, vp = (head_dim * preset.k_bits) // 8, (head_dim * preset.v_bits) // 8
    k_raw = kv_sub_slice[:, :, layout["k_codes"][0] : layout["k_codes"][1]].reshape(
        M, Hk, sub_blk, kp
    )
    v_raw = kv_sub_slice[:, :, layout["v_codes"][0] : layout["v_codes"][1]].reshape(
        M, Hk, sub_blk, vp
    )
    if preset.is_s4d_k:
        k_q = s4d_decode_4d(k_raw)
    else:
        cb_k = get_lloyd_max_codebook(preset.k_bits, kv_sub_slice.device)[0]
        k_q = cb_k[unpack_bits(k_raw, preset.k_bits, head_dim)]
    if preset.is_s4d_v:
        v_q = s4d_decode_4d(v_raw)
    else:
        cb_v = get_lloyd_max_codebook(preset.v_bits, kv_sub_slice.device)[0]
        v_q = cb_v[unpack_bits(v_raw, preset.v_bits, head_dim)]
    k_sc, g_k = unpack_scale_gate_u16(
        kv_sub_slice[:, :, layout["k_sc"][0] : layout["k_sc"][1]]
        .contiguous()
        .view(torch.uint16)
        .reshape(M, Hk, sub_blk)
    )
    v_sc, g_v = unpack_scale_gate_u16(
        kv_sub_slice[:, :, layout["v_sc"][0] : layout["v_sc"][1]]
        .contiguous()
        .view(torch.uint16)
        .reshape(M, Hk, sub_blk)
    )
    k_mu = (
        kv_sub_slice[:, :, layout["k_mu"][0] : layout["k_mu"][1]]
        .contiguous()
        .view(torch.float16)
        .float()
    )
    v_mu = (
        kv_sub_slice[:, :, layout["v_mu"][0] : layout["v_mu"][1]]
        .contiguous()
        .view(torch.float16)
        .float()
    )
    k_rot = (
        (
            k_q * k_sc.unsqueeze(-1)
            + torch.where(g_k.unsqueeze(-1) > 0.0, k_mu.unsqueeze(2), 0.0)
        )
        .transpose(1, 2)
        .contiguous()
    )
    v_rot = (
        (
            v_q * v_sc.unsqueeze(-1)
            + torch.where(g_v.unsqueeze(-1) > 0.0, v_mu.unsqueeze(2), 0.0)
        )
        .transpose(1, 2)
        .contiguous()
    )
    if rotated_space:
        return k_rot.to(out_dtype), v_rot.to(out_dtype)
    R_T = R_mat.to(device=kv_sub_slice.device, dtype=torch.float32).T.contiguous()
    R_k_inv = (
        R_k_inv_mat.to(device=kv_sub_slice.device, dtype=torch.float32)
        if R_k_inv_mat is not None
        else R_T
    )
    return torch.matmul(k_rot, R_k_inv).to(out_dtype), torch.matmul(v_rot, R_T).to(
        out_dtype
    )


def manifold_dequant_kv(
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    head_dim: int,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    R_k_inv_mat: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    rotated_space: bool = False,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    _, block_size, Hk, _ = kv_cache.shape
    sub_blk = dc_subblock_size(block_size)
    n_sub = block_size // sub_blk
    kv_sub4d = as_planar_subblocks(kv_cache, sub_blk)
    R_T = R_mat.to(device=kv_cache.device, dtype=torch.float32).T.contiguous()
    R_k_inv = (
        R_k_inv_mat.to(device=kv_cache.device, dtype=torch.float32)
        if R_k_inv_mat is not None
        else R_T
    )
    ks: list[torch.Tensor] = []
    vs: list[torch.Tensor] = []
    for b in range(seq_lens.shape[0]):
        L = int(seq_lens[b].item())
        if L <= 0:
            empty = torch.empty(
                (0, Hk, head_dim), device=kv_cache.device, dtype=out_dtype
            )
            ks.append(empty)
            vs.append(empty.clone())
            continue
        bt_len = int(block_table.shape[1])
        num_kv_blks = int(kv_cache.shape[0])
        if num_kv_blks <= 0:
            z = torch.zeros((L, Hk, head_dim), device=kv_cache.device, dtype=out_dtype)
            ks.append(z)
            vs.append(z.clone())
            continue
        slab_tok = resolve_dequant_slab_tokens(
            block_size=block_size, requested=4096, num_kv_heads=Hk, head_size=head_dim
        )
        if L > slab_tok:
            k_out_b = torch.empty((L, Hk, head_dim), device=kv_cache.device, dtype=out_dtype)
            v_out_b = torch.empty_like(k_out_b)
            for s0 in range(0, L, slab_tok):
                s1 = min(s0 + slab_tok, L)
                k_sl, v_sl = manifold_dequant_kv_slice(
                    kv_cache,
                    block_table[b],
                    s0,
                    s1,
                    head_dim,
                    R_mat,
                    preset,
                    R_k_inv_mat=R_k_inv_mat,
                    out_dtype=out_dtype,
                    sink_k=sink_k,
                    sink_v=sink_v,
                    blk_to_sink=blk_to_sink,
                    rotated_space=rotated_space,
                )
                k_out_b[s0:s1].copy_(k_sl)
                v_out_b[s0:s1].copy_(v_sl)
            ks.append(k_out_b)
            vs.append(v_out_b)
            continue
        n_blk = (L + block_size - 1) // block_size
        n_subs_needed = (L + sub_blk - 1) // sub_blk
        sub_range = torch.arange(n_subs_needed, device=kv_cache.device, dtype=torch.int64)
        blk_pos = sub_range // n_sub
        s_idx = sub_range % n_sub
        bt_in = (blk_pos >= 0) & (blk_pos < bt_len)
        bp_safe = blk_pos.clamp(0, max(0, bt_len - 1))
        b_raw = (
            torch.where(bt_in, block_table[b, bp_safe].long(), torch.full_like(bp_safe, -1))
            if bt_len > 0
            else torch.full_like(bp_safe, -1)
        )
        b_ok = (b_raw >= 0) & (b_raw < num_kv_blks)
        b_idx = torch.where(b_ok, b_raw, torch.zeros_like(b_raw))
        kb, vb = _dequant_planar_subblock(
            kv_sub4d[b_idx, s_idx],
            head_dim,
            sub_blk,
            R_mat,
            preset,
            R_k_inv_mat=R_k_inv_mat,
            out_dtype=out_dtype,
            rotated_space=rotated_space,
        )
        if not bool(b_ok.all()):
            bm4 = b_ok.view(n_subs_needed, 1, 1, 1)
            kb = torch.where(bm4, kb, torch.zeros_like(kb))
            vb = torch.where(bm4, vb, torch.zeros_like(vb))
        kb = kb.reshape(n_subs_needed * sub_blk, Hk, head_dim)[:L]
        vb = vb.reshape(n_subs_needed * sub_blk, Hk, head_dim)[:L]
        if sink_k is not None and sink_v is not None and blk_to_sink is not None and bt_len > 0:
            blk0 = int(block_table[b, 0].item())
            s_slot = (
                int(blk_to_sink[blk0].item())
                if 0 <= blk0 < blk_to_sink.numel()
                else -1
            )
            if 0 <= s_slot < int(sink_k.shape[0]):
                ns = min(NUM_EXACT_SINKS, L)
                sk, sv = sink_k[s_slot, :ns].float(), sink_v[s_slot, :ns].float()
                if not rotated_space:
                    sk, sv = torch.matmul(sk, R_k_inv), torch.matmul(sv, R_T)
                kb[:ns], vb[:ns] = sk.to(out_dtype), sv.to(out_dtype)
        ks.append(kb)
        vs.append(vb)
    return ks, vs


def manifold_dequant_kv_slice(
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    start_pos: int,
    end_pos: int,
    head_dim: int,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    *,
    R_k_inv_mat: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    rotated_space: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize ONLY the bounded slice `[start_pos, end_pos)` for one sequence.

    Peak temporary memory scales strictly with `end_pos - start_pos`, never full `kv_len`.
    """
    num_kv_blks, block_size, Hk, _ = kv_cache.shape
    start_pos = max(0, int(start_pos))
    end_pos = max(start_pos, int(end_pos))
    n_tok = end_pos - start_pos
    if n_tok <= 0:
        empty = torch.empty((0, Hk, head_dim), device=kv_cache.device, dtype=out_dtype)
        return empty, empty.clone()
    if num_kv_blks <= 0:
        z = torch.zeros((n_tok, Hk, head_dim), device=kv_cache.device, dtype=out_dtype)
        return z, z.clone()
    sub_blk = dc_subblock_size(block_size)
    n_sub = block_size // sub_blk
    kv_sub4d = as_planar_subblocks(kv_cache, sub_blk)
    first_sub = start_pos // sub_blk
    last_sub = (end_pos + sub_blk - 1) // sub_blk
    bt_len = int(block_table_row.shape[0])
    sub_range = torch.arange(first_sub, last_sub, device=kv_cache.device, dtype=torch.int64)
    blk_idx = sub_range // n_sub
    s_idx = sub_range % n_sub
    bt_in = (blk_idx >= 0) & (blk_idx < bt_len)
    bi_safe = blk_idx.clamp(0, max(0, bt_len - 1))
    b_raw = (
        torch.where(bt_in, block_table_row[bi_safe].long(), torch.full_like(bi_safe, -1))
        if bt_len > 0
        else torch.full_like(bi_safe, -1)
    )
    b_ok = (b_raw >= 0) & (b_raw < num_kv_blks)
    b_idx = torch.where(b_ok, b_raw, torch.zeros_like(b_raw))
    kb, vb = _dequant_planar_subblock(
        kv_sub4d[b_idx, s_idx],
        head_dim,
        sub_blk,
        R_mat,
        preset,
        R_k_inv_mat=R_k_inv_mat,
        out_dtype=out_dtype,
        rotated_space=rotated_space,
    )
    if not bool(b_ok.all()):
        bm4 = b_ok.view(last_sub - first_sub, 1, 1, 1)
        kb = torch.where(bm4, kb, torch.zeros_like(kb))
        vb = torch.where(bm4, vb, torch.zeros_like(vb))
    local_lo = start_pos - first_sub * sub_blk
    local_hi = local_lo + n_tok
    kb = kb.reshape((last_sub - first_sub) * sub_blk, Hk, head_dim)[local_lo:local_hi].contiguous()
    vb = vb.reshape((last_sub - first_sub) * sub_blk, Hk, head_dim)[local_lo:local_hi].contiguous()
    if (
        start_pos < NUM_EXACT_SINKS
        and sink_k is not None
        and sink_v is not None
        and blk_to_sink is not None
        and block_table_row.numel() > 0
    ):
        blk0 = int(block_table_row[0].item())
        s_slot = (
            int(blk_to_sink[blk0].item())
            if 0 <= blk0 < blk_to_sink.numel()
            else -1
        )
        if 0 <= s_slot < int(sink_k.shape[0]):
            s_hi = min(NUM_EXACT_SINKS, end_pos)
            ns = s_hi - start_pos
            if ns > 0:
                sk = sink_k[s_slot, start_pos:s_hi].float()
                sv = sink_v[s_slot, start_pos:s_hi].float()
                if not rotated_space:
                    R_T = _cast_r_t(R_mat, kv_cache.device, torch.float32)
                    R_k_inv = (
                        R_k_inv_mat.to(device=kv_cache.device, dtype=torch.float32)
                        if R_k_inv_mat is not None
                        else R_T
                    )
                    sk, sv = torch.matmul(sk, R_k_inv), torch.matmul(sv, R_T)
                kb[:ns], vb[:ns] = sk.to(out_dtype), sv.to(out_dtype)
    return kb, vb


def manifold_unpack_paged_to_bf16(
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    kv_len: int,
    head_dim: int,
    preset: ManifoldPreset,
    k_out: torch.Tensor,
    v_out: torch.Tensor,
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    sink_slot: int | None = None,
    start_pos: int = 0,
    anchor_dc_slab: torch.Tensor | None = None,
    anchor_macro_period: int = ANCHOR_MACRO_PERIOD,
    *,
    macro_period: int | None = None,
) -> None:
    if kv_len <= 0:
        return
    eff_macro = int(macro_period) if macro_period is not None else int(anchor_macro_period)
    start_pos = max(0, int(start_pos))
    end_pos = start_pos + int(kv_len)
    num_kv_blks, block_size, Hk, _ = kv_cache.shape
    has_anchor_dc = anchor_dc_slab is not None
    sub_blk = block_size if has_anchor_dc else dc_subblock_size(block_size)
    kv_sub4d = as_planar_subblocks(kv_cache, sub_blk)
    if kv_cache.shape[0] == 0:
        # Guard unmasked _ld32(kmu/vmu) from dereferencing NULL when kv_cache has 0 blocks
        # while still passing num_kv_blks=0 to the kernel so blk_ok remains False everywhere.
        kv_sub4d = torch.zeros(
            (1, int(kv_sub4d.shape[1]), Hk, int(kv_sub4d.shape[3])),
            device=kv_cache.device,
            dtype=torch.uint8,
        )
    bt = (
        block_table_row
        if block_table_row.dtype == torch.int32 and block_table_row.is_contiguous()
        else block_table_row.to(torch.int32).contiguous()
    )
    on_gpu = kv_cache.is_cuda or getattr(kv_cache, "is_xpu", False)
    can_triton = (
        HAVE_TRITON
        and on_gpu
        and (head_dim & (head_dim - 1)) == 0
        and sub_blk > 0
        and (sub_blk & (sub_blk - 1)) == 0
        and k_out.stride(-1) == 1
        and v_out.stride(-1) == 1
    )
    if can_triton:
        cb_k_unpack = _get_unpack_cb_f32_side(
            preset.k_bits, preset.is_s4d_k, kv_cache.device
        )
        cb_v_unpack = _get_unpack_cb_f32_side(
            preset.v_bits, preset.is_s4d_v, kv_cache.device
        )
        adc_p = (
            _prepare_anchor_dc_slab_readonly(anchor_dc_slab)
            if (has_anchor_dc and anchor_dc_slab is not None)
            else k_out
        )
        num_adc_blks = int(adc_p.shape[0]) if has_anchor_dc else 0
        first_sub = start_pos // sub_blk
        last_sub = (end_pos + sub_blk - 1) // sub_blk
        sm_maj = _get_sm_major(kv_cache.device)
        n_stages = 1 if ((0 < sm_maj < 8) or _is_rocm_hip()) else 2
        with _device_ctx(kv_cache.device):
            _manifold_unpack_paged_planar_kernel[(last_sub - first_sub, Hk)](
                kv_sub4d,
                bt,
                cb_k_unpack,
                cb_v_unpack,
                adc_p,
                k_out,
                v_out,
                start_pos,
                end_pos,
                first_sub,
                int(bt.numel()),
                num_kv_blks,
                num_adc_blks,
                kv_sub4d.stride(0),
                kv_sub4d.stride(1),
                kv_sub4d.stride(2),
                adc_p.stride(0) if has_anchor_dc else 0,
                adc_p.stride(1) if has_anchor_dc else 0,
                adc_p.stride(2) if has_anchor_dc else 0,
                k_out.stride(0),
                k_out.stride(1),
                v_out.stride(0),
                v_out.stride(1),
                BLOCK_SIZE=block_size,
                SUB_BLK=sub_blk,
                HEAD_DIM=head_dim,
                K_BITS=preset.k_bits,
                V_BITS=preset.v_bits,
                IS_S4D_K=preset.is_s4d_k,
                IS_S4D_V=preset.is_s4d_v,
                HAS_ANCHOR_DC=has_anchor_dc,
                ANCHOR_MACRO_MASK=max(0, eff_macro - 1),
                **_triton_launch_extra(
                    kv_cache.device,
                    num_warps=4,
                    num_stages=n_stages,
                    head_dim=head_dim,
                    uses_dot=False,
                ),
            )
    else:
        # Clean PyTorch CPU / non-Triton / non-pow2 fallback
        eye = torch.eye(head_dim, device=kv_cache.device, dtype=torch.float32)
        if has_anchor_dc and anchor_dc_slab is not None:
            k_dq, v_dq = manifold_anchor_page_dequant_slice(
                kv_cache,
                bt,
                start_pos,
                end_pos,
                head_dim,
                eye,
                preset,
                anchor_dc_slab,
                out_dtype=k_out.dtype,
                rotated_space=True,
                macro_period=eff_macro,
            )
        else:
            k_dq, v_dq = manifold_dequant_kv_slice(
                kv_cache,
                bt,
                start_pos,
                end_pos,
                head_dim,
                eye,
                preset,
                out_dtype=k_out.dtype,
                rotated_space=True,
            )
        k_out[:kv_len].copy_(k_dq.to(k_out.dtype))
        v_out[:kv_len].copy_(v_dq.to(v_out.dtype))
    if start_pos < NUM_EXACT_SINKS and sink_k is not None and sink_v is not None and kv_len > 0:
        if sink_slot is not None:
            s_slot = sink_slot
        elif blk_to_sink is not None and bt.numel() > 0:
            blk0 = int(bt[0].item())
            s_slot = (
                int(blk_to_sink[blk0].item())
                if 0 <= blk0 < blk_to_sink.numel()
                else -1
            )
        else:
            s_slot = -1
        if 0 <= s_slot < int(sink_k.shape[0]):
            s_hi = min(NUM_EXACT_SINKS, end_pos)
            ns = s_hi - start_pos
            if ns > 0:
                k_out[:ns].copy_(sink_k[s_slot, start_pos:s_hi].to(k_out.dtype))
                v_out[:ns].copy_(sink_v[s_slot, start_pos:s_hi].to(v_out.dtype))


def manifold_online_softmax_merge(
    out_acc: torch.Tensor,
    lse_acc: torch.Tensor,
    o_j: torch.Tensor,
    lse_j: torch.Tensor,
    *,
    is_first: bool = False,
) -> None:
    """In-place online-softmax LSE merge of `(o_j, lse_j)` into `(out_acc, lse_acc)`.

    FlashAttention returns head-major `lse_j` shaped `[Hq, q_len]` (or `[1, Hq, q_len]`);
    we check `(Hq, q_len)` FIRST so square `q_len == Hq` never transposes incorrectly.
    Normalizes FA2's `+inf` fully-masked LSE sentinel to `-inf` on both Triton & PyTorch paths.
    """
    q_len, Hq, D = o_j.shape
    if q_len == 0 or Hq == 0:
        return
    lj = lse_j.squeeze(0) if lse_j.ndim == 3 else lse_j
    if lj.shape == (Hq, q_len):
        s_lj_q, s_lj_h = lj.stride(1), lj.stride(0)
        lj_qh_transpose = True
    elif lj.shape == (q_len, Hq):
        s_lj_q, s_lj_h = lj.stride(0), lj.stride(1)
        lj_qh_transpose = False
    else:
        raise RuntimeError(
            f"Unexpected LSE shape {tuple(lse_j.shape)} for q_len={q_len}, Hq={Hq}"
        )

    on_gpu = o_j.is_cuda or getattr(o_j, "is_xpu", False)
    if (
        HAVE_TRITON
        and on_gpu
        and (D & (D - 1)) == 0
        and out_acc.stride(-1) == 1
        and o_j.stride(-1) == 1
    ):
        q_blk = 16 if D <= 128 else 8
        grid = (triton.cdiv(q_len, q_blk), Hq)
        with _device_ctx(o_j.device):
            _online_softmax_merge_kernel[grid](
                out_acc,
                lse_acc,
                o_j,
                lj,
                out_acc.stride(0),
                out_acc.stride(1),
                lse_acc.stride(0),
                lse_acc.stride(1),
                o_j.stride(0),
                o_j.stride(1),
                s_lj_q,
                s_lj_h,
                q_len,
                HEAD_DIM=D,
                Q_BLK=q_blk,
                IS_FIRST=is_first,
                **_triton_launch_extra(
                    o_j.device, num_warps=4, head_dim=D, uses_dot=False
                ),
            )
        return

    lj_raw = lj.float().transpose(0, 1) if lj_qh_transpose else lj.float()
    lj_f = torch.where(torch.isfinite(lj_raw) & (lj_raw > -1e30), lj_raw, torch.full_like(lj_raw, float("-inf")))
    oj_f = torch.nan_to_num(o_j.float(), nan=0.0, posinf=0.0, neginf=0.0)
    if is_first:
        out_acc.copy_(torch.where(torch.isfinite(lj_f).unsqueeze(-1), oj_f, torch.zeros_like(oj_f)))
        lse_acc.copy_(lj_f)
        return
    la_f = torch.where(torch.isfinite(lse_acc) & (lse_acc > -1e30), lse_acc, torch.full_like(lse_acc, float("-inf")))
    m_new = torch.maximum(la_f, lj_f)
    fin = torch.isfinite(m_new)
    w_old = torch.where(fin & torch.isfinite(la_f), torch.exp(la_f - torch.where(fin, m_new, 0.0)), torch.zeros_like(m_new))
    w_new = torch.where(fin & torch.isfinite(lj_f), torch.exp(lj_f - torch.where(fin, m_new, 0.0)), torch.zeros_like(m_new))
    denom = w_old + w_new
    num = torch.where(w_old.unsqueeze(-1) > 0.0, out_acc * w_old.unsqueeze(-1), 0.0) + torch.where(
        w_new.unsqueeze(-1) > 0.0, oj_f * w_new.unsqueeze(-1), 0.0
    )
    out_acc.copy_(torch.where((denom > 0.0).unsqueeze(-1), num / denom.clamp_min(1e-30).unsqueeze(-1), torch.zeros_like(num)))
    lse_acc.copy_(torch.where(fin & (denom > 0.0), m_new + torch.log(denom.clamp_min(1e-38)), torch.full_like(m_new, float("-inf"))))


def _launch_tail_op(
    kv_cache: torch.Tensor,
    bt: torch.Tensor,
    sl: torch.Tensor,
    tbt: torch.Tensor,
    head_dim: int,
    preset: ManifoldPreset,
    toks_per_blk: int,
    k_rot: torch.Tensor | None = None,
    v_rot: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
    tail_kv_buf: torch.Tensor | None = None,
    tail_sub_blk: int = TAIL_SUB_BLK,
    slot_mapping: torch.Tensor | None = None,
    skip_sinks_blk0: bool = True,
) -> None:
    _, block_size, Hk, ss = kv_cache.shape
    do_append = k_rot is not None and v_rot is not None
    B_grid = min(int(bt.shape[0]), int(sl.shape[0]), int(tbt.shape[0]))
    if do_append and k_rot is not None:
        B_grid = min(B_grid, int(k_rot.shape[0]))
    if slot_mapping is not None and do_append:
        B_grid = min(B_grid, int(slot_mapping.shape[0]))
    if B_grid <= 0:
        return
    if tail_kv_buf is not None and not tail_kv_buf.is_contiguous():
        raise ValueError("tail_kv_buf must be contiguous for in-place tail updates")
    if do_append and k_rot is not None and k_rot.stride(-1) != 1:
        k_rot = k_rot.contiguous()
    if do_append and v_rot is not None and v_rot.stride(-1) != 1:
        v_rot = v_rot.contiguous()
    kv_sub4d = as_planar_subblocks(kv_cache, tail_sub_blk)
    cb_k, thr_k = _get_encode_cb_thr(preset.k_bits, preset.is_s4d_k, kv_cache.device)
    cb_v, thr_v = _get_encode_cb_thr(preset.v_bits, preset.is_s4d_v, kv_cache.device)
    kr = k_rot if k_rot is not None else cb_k
    vr = v_rot if v_rot is not None else cb_v
    has_sinks = (
        do_append
        and blk_to_sink is not None
        and sink_k is not None
        and sink_v is not None
    )
    need_sink_copyback = False
    if has_sinks:
        assert blk_to_sink is not None and sink_k is not None and sink_v is not None
        b2s_p = (
            blk_to_sink
            if blk_to_sink.dtype == torch.int32 and blk_to_sink.is_contiguous()
            else blk_to_sink.to(torch.int32).contiguous()
        )
        sk_p, sv_p, need_sink_copyback = _prepare_sink_buffers_inplace(sink_k, sink_v)
    else:
        b2s_p = sl
        sk_p = kr
        sv_p = vr
    has_slot_map = do_append and slot_mapping is not None
    if has_slot_map and slot_mapping is not None:
        sm_p = (
            slot_mapping
            if slot_mapping.dtype == torch.int64 and slot_mapping.is_contiguous()
            else slot_mapping.to(torch.int64).contiguous()
        )
    else:
        sm_p = sl
    kv_bf16 = (
        tail_kv_buf if tail_kv_buf is not None else _kv_as_bf16_blocks(kv_cache)
    )
    max_bt_cols = int(bt.shape[1])
    b2s_len = int(b2s_p.numel()) if has_sinks else 0
    n_sink_slots = int(sk_p.shape[0]) if has_sinks else 0
    n_tail_blks = int(kv_bf16.shape[0])
    num_kv_blks = int(kv_sub4d.shape[0])
    sm_maj = _get_sm_major(kv_cache.device)
    n_stages = 1 if ((0 < sm_maj < 8) or _is_rocm_hip()) else 2
    with _device_ctx(kv_cache.device):
        _manifold_tail_update_and_flush_kernel[(B_grid, Hk)](
            kr,
            vr,
            bt,
            sl,
            b2s_p,
            sk_p,
            sv_p,
            kv_bf16,
            tbt,
            kv_sub4d,
            cb_k,
            thr_k,
            cb_v,
            thr_v,
            sm_p,
            max_bt_cols,
            b2s_len,
            n_sink_slots,
            n_tail_blks,
            num_kv_blks,
            kr.stride(0) if do_append else 0,
            kr.stride(1) if do_append else 0,
            vr.stride(0) if do_append else 0,
            vr.stride(1) if do_append else 0,
            bt.stride(0),
            sk_p.stride(0) if has_sinks else 0,
            sk_p.stride(1) if has_sinks else 0,
            sk_p.stride(2) if has_sinks else 0,
            kv_bf16.stride(0),
            2 * Hk * head_dim,
            head_dim,
            kv_sub4d.stride(0),
            kv_sub4d.stride(1),
            kv_sub4d.stride(2),
            BLOCK_SIZE=block_size,
            HEAD_DIM=head_dim,
            K_BITS=preset.k_bits,
            V_BITS=preset.v_bits,
            V_USE_PROJ_EXACT=preset.v_use_proj_exact,
            DO_APPEND=do_append,
            HAS_EXACT_SINKS=has_sinks,
            TOKS_PER_BLK=toks_per_blk,
            STRIDE_TBT=tbt.stride(0),
            HK_CONST=Hk,
            IS_S4D_K=preset.is_s4d_k,
            IS_S4D_V=preset.is_s4d_v,
            TAIL_SUB_BLK_C=tail_sub_blk,
            HAS_SLOT_MAP=has_slot_map,
            SKIP_SINKS_BLK0=bool(skip_sinks_blk0),
            **_triton_launch_extra(
                kv_cache.device,
                num_stages=n_stages,
                head_dim=head_dim,
                uses_dot=False,
            ),
        )
    if need_sink_copyback and sink_k is not None and sink_v is not None:
        sink_k.copy_(sk_p)
        sink_v.copy_(sv_p)


def manifold_tail_write_verify(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    R_v: torch.Tensor,
    R_k: torch.Tensor,
    tail_blk_table: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
    tail_kv_buf: torch.Tensor | None = None,
    tail_sub_blk: int = TAIL_SUB_BLK,
    tail_ring_pages: int = 2,
    *,
    dual_band_carrier: object | None = None,
    pos_offset: int = 0,
    absorbed_rv: bool = False,
    slot_mapping: torch.Tensor | None = None,
) -> None:
    """Stage-1 graph-safe speculative verify write into the commit tail ring.

    Writes `[B, q_len, Hk, D]` rotated candidates without flushing any uncommitted page.
    Guards `slot_in_ring < tail_ring_pages * tail_sub_blk` and live tail block slots
    before updating exact sinks so CG-padded rows cannot overwrite live sinks.
    """
    if tail_blk_table is None or key.numel() == 0:
        return
    if key.ndim == 3:
        key = key.unsqueeze(1)
        value = value.unsqueeze(1)
    B, q_len, Hk, D = key.shape
    B = min(B, int(block_table.shape[0]), int(seq_lens.shape[0]), int(tail_blk_table.shape[0]))
    if B <= 0 or q_len <= 0:
        return
    key = key[:B]
    value = value[:B]
    block_size, ss = kv_cache.shape[1], kv_cache.shape[3]
    eff_ring_pages = max(1, int(tail_ring_pages))
    if tail_kv_buf is not None:
        toks_per_blk = eff_ring_pages * tail_sub_blk
        k_tail = 1
    else:
        k_tail, toks_per_blk = compute_bp_tail_layout(
            block_size, ss, D, tail_sub_blk=tail_sub_blk, tail_ring_pages=eff_ring_pages
        )
    if k_tail <= 0 or toks_per_blk <= 0:
        return
    work_dtype = (
        key.dtype if key.dtype in (torch.bfloat16, torch.float16) else torch.float32
    )
    key_eff = key
    if _is_dual_band_active(dual_band_carrier):
        pos_ver = (
            seq_lens[:B].to(device=key.device, dtype=torch.int64)[:, None]
            - q_len
            + torch.arange(q_len, device=key.device, dtype=torch.int64)[None, :]
            + int(pos_offset)
        ).clamp_min(0)
        key_eff = _strip_dual_band_keys(
            key.reshape(B * q_len, Hk, D), pos_ver.reshape(B * q_len), dual_band_carrier
        ).reshape(B, q_len, Hk, D)
    if tail_kv_buf is not None and not tail_kv_buf.is_contiguous():
        raise ValueError("tail_kv_buf must be contiguous for in-place verify tail writes")
    k_rot, v_rot = _rotate_kv_pair(
        key_eff,
        value,
        R_k,
        R_v,
        work_dtype,
        absorbed_rv=absorbed_rv,
        sanitize_v=(not absorbed_rv),
    )
    tail_dt = (
        tail_kv_buf.dtype
        if tail_kv_buf is not None
        else _default_16bit_dtype(kv_cache.device)
    )
    k_rot_in = k_rot.contiguous()
    v_rot_in = v_rot.contiguous()
    on_gpu = key.is_cuda or getattr(key, "is_xpu", False)
    if HAVE_TRITON and on_gpu and (D & (D - 1)) == 0:
        bt = (
            block_table
            if block_table.dtype == torch.int32 and block_table.is_contiguous()
            else block_table.to(torch.int32).contiguous()
        )
        sl = (
            seq_lens
            if seq_lens.dtype == torch.int32 and seq_lens.is_contiguous()
            else seq_lens.to(torch.int32).contiguous()
        )
        tbt = (
            tail_blk_table
            if tail_blk_table.dtype == torch.int32 and tail_blk_table.is_contiguous()
            else tail_blk_table.to(torch.int32).contiguous()
        )
        kv_bf16 = (
            tail_kv_buf
            if tail_kv_buf is not None
            else _kv_as_bf16_blocks(kv_cache, dtype=tail_dt)
        )
        has_sinks = (
            blk_to_sink is not None and sink_k is not None and sink_v is not None
        )
        need_sink_copyback = False
        if has_sinks:
            assert blk_to_sink is not None and sink_k is not None and sink_v is not None
            b2s_p = (
                blk_to_sink
                if blk_to_sink.dtype == torch.int32 and blk_to_sink.is_contiguous()
                else blk_to_sink.to(torch.int32).contiguous()
            )
            sk_p, sv_p, need_sink_copyback = _prepare_sink_buffers_inplace(sink_k, sink_v)
        else:
            b2s_p = sl
            sk_p = k_rot_in
            sv_p = v_rot_in
        has_slot_map = slot_mapping is not None and int(slot_mapping.numel()) >= B * q_len
        if has_slot_map and slot_mapping is not None:
            sm_p = (
                slot_mapping.reshape(-1)
                if slot_mapping.dtype == torch.int64 and slot_mapping.is_contiguous()
                else slot_mapping.reshape(-1).to(torch.int64).contiguous()
            )
        else:
            sm_p = sl
        b2s_len = int(b2s_p.numel()) if has_sinks else 0
        n_sink_slots = int(sk_p.shape[0]) if has_sinks else 0
        with _device_ctx(key.device):
            _manifold_tail_write_verify_kernel[(B * q_len, Hk)](
                k_rot_in,
                v_rot_in,
                bt,
                sl,
                b2s_p,
                sk_p,
                sv_p,
                kv_bf16,
                tbt,
                sm_p,
                int(bt.shape[1]),
                b2s_len,
                n_sink_slots,
                int(kv_bf16.shape[0]),
                k_rot_in.stride(0),
                k_rot_in.stride(1),
                k_rot_in.stride(2),
                v_rot_in.stride(0),
                v_rot_in.stride(1),
                v_rot_in.stride(2),
                bt.stride(0),
                sk_p.stride(0) if has_sinks else 0,
                sk_p.stride(1) if has_sinks else 0,
                sk_p.stride(2) if has_sinks else 0,
                kv_bf16.stride(0),
                2 * Hk * D,
                D,
                Q_LEN=q_len,
                TAIL_SUB_BLK_C=tail_sub_blk,
                HEAD_DIM=D,
                HAS_EXACT_SINKS=has_sinks,
                TOKS_PER_BLK=toks_per_blk,
                STRIDE_TBT=tbt.stride(0),
                HK_CONST=Hk,
                TAIL_RING_PAGES=eff_ring_pages,
                HAS_SLOT_MAP=has_slot_map,
                **_triton_launch_extra(key.device, head_dim=D, uses_dot=False),
            )
        if need_sink_copyback and sink_k is not None and sink_v is not None:
            sink_k.copy_(sk_p)
            sink_v.copy_(sv_p)
        return

    # Pure PyTorch CPU / fallback path (including pos < 4 exact sink parity!)
    k_rot_bf16 = _sanitize_tail_cast(k_rot_in, tail_dt)
    v_rot_bf16 = _sanitize_tail_cast(v_rot_in, tail_dt)
    has_sinks = blk_to_sink is not None and sink_k is not None and sink_v is not None
    sm_flat = slot_mapping.reshape(-1) if slot_mapping is not None else None
    for b in range(B):
        sl_b = int(seq_lens[b].item())
        past_b = sl_b - q_len
        if sl_b <= 0 or past_b < 0:
            continue
        t_row = tail_blk_table[b]
        if t_row.numel() == 0 or int(t_row[0].item()) <= 0:
            continue
        tail_start = (past_b // tail_sub_blk) * tail_sub_blk
        slot0 = past_b - tail_start
        if slot0 + q_len <= eff_ring_pages * tail_sub_blk:
            for q_i in range(q_len):
                if sm_flat is not None and (b * q_len + q_i) < sm_flat.numel():
                    if int(sm_flat[b * q_len + q_i].item()) < 0:
                        continue
                bp_tail_write_slice(
                    kv_cache,
                    t_row,
                    slot0 + q_i,
                    k_rot_bf16[b, q_i : q_i + 1],
                    v_rot_bf16[b, q_i : q_i + 1],
                    toks_per_blk,
                    tail_kv_buf=tail_kv_buf,
                )
                pos = past_b + q_i
                if has_sinks and 0 <= pos < NUM_EXACT_SINKS and block_table.shape[1] > 0:
                    assert blk_to_sink is not None and sink_k is not None and sink_v is not None
                    blk0 = int(block_table[b, 0].item())
                    if 0 <= blk0 < blk_to_sink.numel():
                        s_slot = int(blk_to_sink[blk0].item())
                        if 0 <= s_slot < int(sink_k.shape[0]):
                            sink_k[s_slot, pos].copy_(
                                _sanitize_tail_cast(k_rot_in[b, q_i], sink_k.dtype)
                            )
                            sink_v[s_slot, pos].copy_(
                                _sanitize_tail_cast(v_rot_in[b, q_i], sink_v.dtype)
                            )
                            if pos == 0:
                                for st_z in range(max(1, sl_b), NUM_EXACT_SINKS):
                                    sink_k[s_slot, st_z].zero_()
                                    sink_v[s_slot, st_z].zero_()


def manifold_tail_update_and_flush(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    R_v: torch.Tensor,
    R_k: torch.Tensor,
    preset: ManifoldPreset,
    tail_blk_table: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
    tail_kv_buf: torch.Tensor | None = None,
    tail_sub_blk: int = TAIL_SUB_BLK,
    *,
    dual_band_carrier: object | None = None,
    pos_offset: int = 0,
    absorbed_rv: bool = False,
    slot_mapping: torch.Tensor | None = None,
    skip_sinks_blk0: bool = True,
    k_rot_pre: torch.Tensor | None = None,
    v_rot_pre: torch.Tensor | None = None,
) -> None:
    B, Hk, D = key.shape
    block_size, ss = kv_cache.shape[1], kv_cache.shape[3]
    if (
        tail_blk_table is None
        or B == 0
        or dc_subblock_size(block_size) < tail_sub_blk
        or block_size % tail_sub_blk != 0
    ):
        return
    if tail_kv_buf is not None:
        k_tail, toks_per_blk = 1, tail_sub_blk
    else:
        k_tail, toks_per_blk = compute_bp_tail_layout(
            block_size, ss, D, tail_sub_blk=tail_sub_blk
        )
    if k_tail <= 0 or toks_per_blk <= 0:
        return
    work_dtype = (
        key.dtype if key.dtype in (torch.bfloat16, torch.float16) else torch.float32
    )
    if k_rot_pre is not None and v_rot_pre is not None:
        k_rot = k_rot_pre if k_rot_pre.dtype == work_dtype else k_rot_pre.to(work_dtype)
        v_rot = v_rot_pre if v_rot_pre.dtype == work_dtype else v_rot_pre.to(work_dtype)
    else:
        key_eff = key
        if _is_dual_band_active(dual_band_carrier):
            pos_dec = (
                seq_lens[:B].to(device=key.device, dtype=torch.int64) - 1 + int(pos_offset)
            ).clamp_min(0)
            key_eff = _strip_dual_band_keys(key, pos_dec, dual_band_carrier)
        k_rot, v_rot = _rotate_kv_pair(
            key_eff,
            value,
            R_k,
            R_v,
            work_dtype,
            absorbed_rv=absorbed_rv,
            sanitize_v=(not absorbed_rv),
        )
    on_gpu = key.is_cuda or getattr(key, "is_xpu", False)
    if HAVE_TRITON and on_gpu and (D & (D - 1)) == 0:
        bt = (
            block_table
            if block_table.dtype == torch.int32 and block_table.is_contiguous()
            else block_table.to(torch.int32).contiguous()
        )
        sl = (
            seq_lens
            if seq_lens.dtype == torch.int32 and seq_lens.is_contiguous()
            else seq_lens.to(torch.int32).contiguous()
        )
        tbt = (
            tail_blk_table
            if tail_blk_table.dtype == torch.int32 and tail_blk_table.is_contiguous()
            else tail_blk_table.to(torch.int32).contiguous()
        )
        _launch_tail_op(
            kv_cache,
            bt,
            sl,
            tbt,
            D,
            preset,
            toks_per_blk,
            k_rot=k_rot,
            v_rot=v_rot,
            blk_to_sink=blk_to_sink,
            sink_k=sink_k,
            sink_v=sink_v,
            tail_kv_buf=tail_kv_buf,
            tail_sub_blk=tail_sub_blk,
            slot_mapping=slot_mapping,
            skip_sinks_blk0=skip_sinks_blk0,
        )
        return

    # Pure PyTorch CPU / non-Triton fallback (append + exact sink + completed subblock flush)
    tail_dt = tail_kv_buf.dtype if tail_kv_buf is not None else _default_16bit_dtype(kv_cache.device)
    has_sinks = blk_to_sink is not None and sink_k is not None and sink_v is not None
    B_eff = min(B, int(block_table.shape[0]), int(seq_lens.shape[0]), int(tail_blk_table.shape[0]))
    eye = torch.eye(D, device=kv_cache.device, dtype=torch.float32)
    for b in range(B_eff):
        if slot_mapping is not None and b < slot_mapping.numel() and int(slot_mapping[b].item()) < 0:
            continue
        sl_b = int(seq_lens[b].item())
        if sl_b <= 0:
            continue
        pos = sl_b - 1
        off = pos % tail_sub_blk
        t_row = tail_blk_table[b]
        if t_row.numel() == 0 or int(t_row[0].item()) <= 0:
            continue
        ok = _bp_tail_copy(
            kv_cache,
            t_row,
            off,
            1,
            _sanitize_tail_cast(k_rot[b : b + 1], tail_dt),
            _sanitize_tail_cast(v_rot[b : b + 1], tail_dt),
            toks_per_blk,
            True,
            tail_kv_buf=tail_kv_buf,
        )
        if not ok:
            continue
        if has_sinks and 0 <= pos < NUM_EXACT_SINKS and block_table.shape[1] > 0:
            assert blk_to_sink is not None and sink_k is not None and sink_v is not None
            blk0 = int(block_table[b, 0].item())
            if 0 <= blk0 < blk_to_sink.numel():
                s_slot = int(blk_to_sink[blk0].item())
                if 0 <= s_slot < int(sink_k.shape[0]):
                    kv_c = torch.nan_to_num(k_rot[b].float(), nan=0.0, posinf=0.0, neginf=0.0)
                    vv_c = torch.nan_to_num(v_rot[b].float(), nan=0.0, posinf=0.0, neginf=0.0)
                    if sink_k.dtype == torch.float16:
                        kv_c = kv_c.clamp(-65504.0, 65504.0)
                    if sink_v.dtype == torch.float16:
                        vv_c = vv_c.clamp(-65504.0, 65504.0)
                    sink_k[s_slot, pos].copy_(kv_c.to(sink_k.dtype))
                    sink_v[s_slot, pos].copy_(vv_c.to(sink_v.dtype))
                    if pos == 0:
                        for st_z in range(max(1, sl_b), NUM_EXACT_SINKS):
                            sink_k[s_slot, st_z].zero_()
                            sink_v[s_slot, st_z].zero_()
        if (sl_b % tail_sub_blk) == 0:
            blk_idx = pos // block_size
            if 0 <= blk_idx < block_table.shape[1]:
                phys_blk = int(block_table[b, blk_idx].item())
                if 0 <= phys_blk < kv_cache.shape[0]:
                    k_buf = torch.empty((tail_sub_blk, Hk, D), device=kv_cache.device, dtype=tail_dt)
                    v_buf = torch.empty_like(k_buf)
                    if bp_tail_read_slice(
                        kv_cache, t_row, 0, tail_sub_blk, k_buf, v_buf, toks_per_blk, tail_kv_buf=tail_kv_buf
                    ):
                        sub_in_blk = (pos - blk_idx * block_size) // tail_sub_blk
                        base_slot = phys_blk * block_size + sub_in_blk * tail_sub_blk
                        slots = torch.arange(base_slot, base_slot + tail_sub_blk, device=kv_cache.device, dtype=torch.int64)
                        sm_mask = None
                        if skip_sinks_blk0 and (pos // tail_sub_blk) == 0 and tail_sub_blk > NUM_EXACT_SINKS:
                            sm_mask = torch.zeros(tail_sub_blk, device=kv_cache.device, dtype=torch.bool)
                            sm_mask[:NUM_EXACT_SINKS] = True
                        manifold_store(
                            k_buf,
                            v_buf,
                            kv_cache,
                            slots,
                            eye,
                            preset,
                            sink_token_mask=sm_mask,
                        )


def manifold_tail_flush_subblock(
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    completed_seq_len: int,
    preset: ManifoldPreset,
    head_dim: int,
    tail_blk_row: torch.Tensor | None = None,
    tail_kv_buf: torch.Tensor | None = None,
    tail_sub_blk: int = TAIL_SUB_BLK,
    *,
    skip_sinks_blk0: bool = True,
) -> None:
    block_size, Hk, ss = kv_cache.shape[1], kv_cache.shape[2], kv_cache.shape[3]
    if (
        tail_blk_row is None
        or completed_seq_len <= 0
        or (completed_seq_len & (tail_sub_blk - 1)) != 0
        or block_size % tail_sub_blk != 0
    ):
        return
    if tail_kv_buf is not None:
        k_tail, toks_per_blk = 1, tail_sub_blk
    else:
        k_tail, toks_per_blk = compute_bp_tail_layout(
            block_size, ss, head_dim, tail_sub_blk=tail_sub_blk
        )
    if k_tail <= 0 or toks_per_blk <= 0:
        return
    on_gpu = kv_cache.is_cuda or getattr(kv_cache, "is_xpu", False)
    if HAVE_TRITON and on_gpu and (head_dim & (head_dim - 1)) == 0:
        _launch_tail_op(
            kv_cache,
            block_table_row.unsqueeze(0).to(torch.int32).contiguous(),
            torch.tensor([completed_seq_len], device=kv_cache.device, dtype=torch.int32),
            tail_blk_row.unsqueeze(0).to(torch.int32).contiguous(),
            head_dim,
            preset,
            toks_per_blk,
            tail_kv_buf=tail_kv_buf,
            tail_sub_blk=tail_sub_blk,
            skip_sinks_blk0=skip_sinks_blk0,
        )
        return
    pos_last = completed_seq_len - 1
    blk_idx = pos_last // block_size
    if not (0 <= blk_idx < block_table_row.shape[0]):
        return
    phys_blk = int(block_table_row[blk_idx].item())
    if not (0 <= phys_blk < kv_cache.shape[0]):
        return
    tail_dt = tail_kv_buf.dtype if tail_kv_buf is not None else _default_16bit_dtype(kv_cache.device)
    k_buf = torch.empty((tail_sub_blk, Hk, head_dim), device=kv_cache.device, dtype=tail_dt)
    v_buf = torch.empty_like(k_buf)
    if not bp_tail_read_slice(
        kv_cache, tail_blk_row, 0, tail_sub_blk, k_buf, v_buf, toks_per_blk, tail_kv_buf=tail_kv_buf
    ):
        return
    sub_in_blk = (pos_last - blk_idx * block_size) // tail_sub_blk
    base_slot = phys_blk * block_size + sub_in_blk * tail_sub_blk
    slots = torch.arange(base_slot, base_slot + tail_sub_blk, device=kv_cache.device, dtype=torch.int64)
    eye = torch.eye(head_dim, device=kv_cache.device, dtype=torch.float32)
    sm_mask = None
    if skip_sinks_blk0 and (pos_last // tail_sub_blk) == 0 and tail_sub_blk > NUM_EXACT_SINKS:
        sm_mask = torch.zeros(tail_sub_blk, device=kv_cache.device, dtype=torch.bool)
        sm_mask[:NUM_EXACT_SINKS] = True
    manifold_store(k_buf, v_buf, kv_cache, slots, eye, preset, sink_token_mask=sm_mask)


class TwoPageCommitTailRing:
    """Two-stage commit `BlockPool` tail ring for speculative decode / MTP.

    Holds up to `2 * page_size` exact 16-bit rotated tokens per request:
      - Stage 1 (`write_spec_candidates`): writes `q_len = K + 1 <= page_size`
        candidate tokens into slots `[rem .. rem + q_len)` WITHOUT flushing
        uncommitted pages (snapshots exact sinks `0..3` so `rollback()` restores them).
      - Stage 2 (`commit_accepted` / `rollback`): on step `t+1`, flushes any
        completed page with `page_end <= accepted_len` once into quantized
        `kv_cache`, shifts surviving committed tokens from page 1 -> page 0
        via `.clone()` (safe even when `surv > P`), and discards rejected tokens
        in O(1) without ever polluting quantized pages, DC means, or exact sinks.
    """

    def __init__(
        self,
        num_reqs: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int = ANCHOR_PAGE_SIZE,
        device: torch.device | str = "cpu",
    ) -> None:
        if page_size <= 0 or (page_size & (page_size - 1)) != 0:
            raise ValueError(f"page_size must be a power of two, got {page_size}")
        self.num_reqs = int(num_reqs)
        self.num_kv_heads = int(num_kv_heads)
        self.head_dim = int(head_dim)
        self.page_size = int(page_size)
        self.ring_cap = 2 * self.page_size
        self.device = _canon_device(device)
        # Slot 0 is reserved (sentinel 0 = invalid); active requests occupy 1..num_reqs
        self.tail_kv_buf = torch.zeros(
            (self.num_reqs + 1, self.ring_cap * 2 * self.num_kv_heads * self.head_dim),
            device=self.device,
            dtype=_default_16bit_dtype(self.device),
        )
        self.tail_blk_table = torch.zeros(
            (self.num_reqs, 1), device=self.device, dtype=torch.int32
        )
        if self.num_reqs > 0:
            self.tail_blk_table[:, 0] = torch.arange(
                1, self.num_reqs + 1, device=self.device, dtype=torch.int32
            )
        self.committed_lens = [0] * self.num_reqs
        self.sealed_lens = [0] * self.num_reqs
        self.pending_lens = [0] * self.num_reqs
        self.flushed_pages: list[int] = []
        self._sink_snapshots: dict[
            int, tuple[torch.Tensor, torch.Tensor, int, torch.Tensor, torch.Tensor]
        ] = {}

    def _ring_view(self, req_idx: int) -> torch.Tensor:
        slot = int(self.tail_blk_table[req_idx, 0].item())
        return self.tail_kv_buf[slot].view(
            self.ring_cap, 2, self.num_kv_heads, self.head_dim
        )

    def write_spec_candidates(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        R_v: torch.Tensor,
        R_k: torch.Tensor | None = None,
        *,
        blk_to_sink: torch.Tensor | None = None,
        sink_k: torch.Tensor | None = None,
        sink_v: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Stage 1: write `[B, q_len, Hk, D]` speculative candidates (NEVER flushes)."""
        if key.ndim == 3:
            key = key.unsqueeze(1)
            value = value.unsqueeze(1)
        B, q_len, _, _ = key.shape
        if q_len > self.page_size:
            raise ValueError(
                f"q_len={q_len} exceeds 2-page commit ring page_size={self.page_size}"
            )
        # Snapshot exact sinks for any request touching pos < NUM_EXACT_SINKS so
        # rollback() restores pre-speculation sinks bit-exact without pollution.
        if (
            blk_to_sink is not None
            and sink_k is not None
            and sink_v is not None
            and block_table.shape[1] > 0
        ):
            for b in range(B):
                if self.committed_lens[b] < NUM_EXACT_SINKS:
                    blk0 = int(block_table[b, 0].item())
                    if 0 <= blk0 < blk_to_sink.numel():
                        s_slot = int(blk_to_sink[blk0].item())
                        if 0 <= s_slot < int(sink_k.shape[0]):
                            self._sink_snapshots[b] = (
                                sink_k,
                                sink_v,
                                s_slot,
                                sink_k[s_slot].clone(),
                                sink_v[s_slot].clone(),
                            )
        seq_lens = torch.tensor(
            [self.committed_lens[b] + q_len for b in range(B)],
            device=key.device,
            dtype=torch.int32,
        )
        manifold_tail_write_verify(
            key=key,
            value=value,
            kv_cache=kv_cache,
            block_table=block_table[:B],
            seq_lens=seq_lens,
            R_v=R_v,
            R_k=R_k if R_k is not None else R_v,
            tail_blk_table=self.tail_blk_table[:B],
            blk_to_sink=blk_to_sink,
            sink_k=sink_k,
            sink_v=sink_v,
            tail_kv_buf=self.tail_kv_buf,
            tail_sub_blk=self.page_size,
        )
        for b in range(B):
            self.pending_lens[b] = self.committed_lens[b] + q_len
        return seq_lens

    def commit_accepted(
        self,
        req_idx: int,
        accepted_len: int,
        kv_cache: torch.Tensor,
        block_table_row: torch.Tensor,
        preset: ManifoldPreset,
        R_v: torch.Tensor,
        *,
        anchor_dc_slab: torch.Tensor | None = None,
    ) -> int:
        """Stage 2: commit `accepted_len`, flush completed pages once, O(1) rollback rest."""
        if accepted_len < self.sealed_lens[req_idx]:
            raise ValueError(
                f"accepted_len={accepted_len} < already sealed_len={self.sealed_lens[req_idx]}"
            )
        if accepted_len > self.pending_lens[req_idx]:
            raise ValueError(
                f"accepted_len={accepted_len} > pending_len={self.pending_lens[req_idx]}"
            )
        # Restore any rejected sink positions [accepted_len .. NUM_EXACT_SINKS)
        snap = self._sink_snapshots.pop(req_idx, None)
        if snap is not None and accepted_len < NUM_EXACT_SINKS:
            sk_ref, sv_ref, s_slot, sk_old, sv_old = snap
            sk_ref[s_slot, accepted_len:NUM_EXACT_SINKS].copy_(
                sk_old[accepted_len:NUM_EXACT_SINKS]
            )
            sv_ref[s_slot, accepted_len:NUM_EXACT_SINKS].copy_(
                sv_old[accepted_len:NUM_EXACT_SINKS]
            )
        P = self.page_size
        ring = self._ring_view(req_idx)
        flushed = 0
        while self.sealed_lens[req_idx] + P <= accepted_len:
            page_start = self.sealed_lens[req_idx]
            k_page = ring[:P, 0].clone()
            v_page = ring[:P, 1].clone()
            if anchor_dc_slab is not None and P == ANCHOR_PAGE_SIZE:
                # Directly encode rotated page into anchor-page cache
                _anchor_page_encode_rotated(
                    k_page,
                    v_page,
                    kv_cache,
                    block_table_row,
                    page_start,
                    preset,
                    anchor_dc_slab,
                )
            else:
                blk_size = kv_cache.shape[1]
                blk_idx = page_start // blk_size
                off_in_blk = page_start % blk_size
                phys_blk = int(block_table_row[blk_idx].item())
                slots = torch.arange(
                    phys_blk * blk_size + off_in_blk,
                    phys_blk * blk_size + off_in_blk + P,
                    device=kv_cache.device,
                    dtype=torch.int64,
                )
                eye = torch.eye(self.head_dim, device=kv_cache.device, dtype=torch.float32)
                sink_mask = None
                if page_start == 0:
                    sink_mask = torch.zeros(P, device=kv_cache.device, dtype=torch.bool)
                    sink_mask[: min(NUM_EXACT_SINKS, P)] = True
                manifold_store(
                    k_page,
                    v_page,
                    kv_cache,
                    slots,
                    eye,
                    preset,
                    sink_token_mask=sink_mask,
                )
            self.sealed_lens[req_idx] += P
            self.flushed_pages.append(page_start // P)
            if len(self.flushed_pages) > 4096:
                del self.flushed_pages[:-4096]
            flushed += 1
            # Shift surviving accepted tokens from page 1 -> page 0 safely (.clone() avoids overlap!)
            surv = accepted_len - self.sealed_lens[req_idx]
            if surv > 0:
                ring[:surv].copy_(ring[P : P + surv].clone())
        self.committed_lens[req_idx] = accepted_len
        self.pending_lens[req_idx] = accepted_len
        return flushed

    def rollback(self, req_idx: int) -> int:
        """O(1) rollback of all uncommitted speculative tokens back to `committed_lens`."""
        snap = self._sink_snapshots.pop(req_idx, None)
        if snap is not None:
            sk_ref, sv_ref, s_slot, sk_old, sv_old = snap
            sk_ref[s_slot].copy_(sk_old)
            sv_ref[s_slot].copy_(sv_old)
        reverted = self.pending_lens[req_idx] - self.committed_lens[req_idx]
        self.pending_lens[req_idx] = self.committed_lens[req_idx]
        return reverted


def _launch_splitk(
    q_rot: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    R_v: torch.Tensor,
    preset: ManifoldPreset,
    scale: float,
    sw: int,
    sinks: torch.Tensor | None,
    num_splits: int | None,
    max_seq_len: int | None,
    out_dtype: torch.dtype,
    exact_sink_k: torch.Tensor | None = None,
    exact_sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    tail_blk_table: torch.Tensor | None = None,
    tail_kv_buf: torch.Tensor | None = None,
    tail_sub_blk: int = TAIL_SUB_BLK,
    tail_ring_pages: int = 1,
    anchor_dc_slab: torch.Tensor | None = None,
    anchor_macro_period: int = ANCHOR_MACRO_PERIOD,
    dual_band_ab: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    pos_offset: int = 0,
    absorbed_rv: bool = False,
    causal: bool = True,
    out_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    B, q_len, Hq, D = q_rot.shape
    if q_rot.stride(-1) != 1:
        q_rot = q_rot.contiguous()
    _, block_size, Hk, ss = kv_cache.shape
    num_kv_groups = _validate_gqa(Hq, Hk)
    if tail_blk_table is not None and tail_blk_table.ndim == 1:
        tail_blk_table = tail_blk_table.unsqueeze(0)
    is_xpu = getattr(q_rot, "is_xpu", False)
    has_anchor_dc = anchor_dc_slab is not None
    if has_anchor_dc:
        mp_i = int(anchor_macro_period)
        if mp_i <= 0 or (mp_i & (mp_i - 1)) != 0:
            raise ValueError(
                f"anchor_macro_period must be a positive power of two, got {anchor_macro_period}"
            )
    sub_blk = block_size if has_anchor_dc else dc_subblock_size(block_size)
    kv_sub4d = as_planar_subblocks(kv_cache, sub_blk)
    if kv_cache.shape[0] == 0:
        # Guard unmasked _ld32(kmu/vmu) from dereferencing NULL when kv_cache has 0 blocks
        # while still passing num_kv_blks=0 to the kernel so blk_ok remains False everywhere.
        kv_sub4d = torch.zeros(
            (1, int(kv_sub4d.shape[1]), Hk, int(kv_sub4d.shape[3])),
            device=kv_cache.device,
            dtype=torch.uint8,
        )
    bt = (
        block_table
        if block_table.dtype == torch.int32 and block_table.is_contiguous()
        else block_table.to(torch.int32).contiguous()
    )
    sl = (
        seq_lens
        if seq_lens.dtype == torch.int32 and seq_lens.is_contiguous()
        else seq_lens.to(torch.int32).contiguous()
    )
    m_act = q_len * num_kv_groups
    has_dual_band = dual_band_ab is not None
    is_sym_fast = (
        (preset.k_bits == preset.v_bits)
        and (preset.is_s4d_k == preset.is_s4d_v)
        and (preset.k_bits != 3)
        and (not has_anchor_dc)
        and (not has_dual_band)
    )
    smem_optin = _get_smem_optin_bytes(q_rot.device)
    sm_major = _get_sm_major(q_rot.device)
    want_fp8_mma = _should_use_fp8_mma(
        preset,
        q_rot.device,
        tile_t=32,
        m_act=m_act,
        head_dim=D,
        is_sym_fast=is_sym_fast,
    )
    # OPT-2: On large-SMEM DC GPUs (>=160 KiB: A100/H100/B200/GB200), lift D>=512
    # FP16-MMA TILE_T from 16 -> 32 (2x fewer loop iterations & 2x wider MMA K/N),
    # while keeping TILE_T=16 on <=100 KiB GPUs (RTX 3060/4090/5090) where OPT-2 DC
    # hoisting already cuts DC traffic 4x without SMEM spill.
    if D >= 512:
        tile_t = min(sub_blk, 32 if (want_fp8_mma or (not is_xpu and smem_optin >= 163840)) else 16)
    elif D >= 256 or is_xpu:
        tile_t = min(sub_blk, 32)
    else:
        tile_t = min(sub_blk, 64)
    use_fp8_mma = want_fp8_mma and tile_t >= 32
    # OPT-6 / #271 P0-3: Wider BLOCK_M across m_act > 16 (eliminates 2x KV HBM reads
    # for m_act=17..31 and default giga_5b5b on 100 KiB sm_86/89/120 GPUs).
    if use_fp8_mma and m_act >= 64 and D <= 128 and (not is_xpu) and smem_optin >= 163840:
        block_m = 64
    elif m_act > 16 and (
        use_fp8_mma
        or (D <= 128 and (not is_xpu) and (sm_major >= 8 or smem_optin >= 163840))
    ):
        block_m = 32
    else:
        block_m = 16
    num_m_tiles = (m_act + block_m - 1) // block_m
    eff_max_seq = (
        int(max_seq_len)
        if max_seq_len is not None
        else max(1, int(bt.shape[1]) * block_size)
    )
    hoist_dc_active = (not use_fp8_mma) and (tile_t < sub_blk) and (not has_anchor_dc)
    eff_split_tile = sub_blk if hoist_dc_active else tile_t
    if num_splits is not None:
        ns = min(128, 1 << (max(1, num_splits).bit_length() - 1))
    else:
        ns = _choose_num_splits(
            B,
            Hk,
            eff_max_seq,
            eff_split_tile,
            is_xpu=is_xpu,
            num_sms=_get_num_sms(q_rot.device),
            num_m_tiles=num_m_tiles,
            q_len=q_len,
            num_q_heads=Hq,
            head_dim=D,
        )

    write_lse = (ns > 1) or (sinks is not None)
    direct_out = (ns == 1) and (sinks is None) and bool(absorbed_rv)
    # OPT-4: Write directly into caller-provided `out_buf` when direct_out + absorbed_rv
    # (zero extra output allocation & copy!). Keep `mid_o` FP32 for single-token non-absorbed
    # decode (`B * q_len < 16`) so precision & `test_gigakv_micro.py` stay intact.
    use_caller_out = (
        direct_out
        and out_buf is not None
        and out_buf.is_contiguous()
        and out_buf.dtype == out_dtype
        and tuple(out_buf.shape) == (B, q_len, Hq, D)
        and out_buf.device == q_rot.device
    )
    if use_caller_out and out_buf is not None:
        mid_o = out_buf.view(B, q_len, Hq, 1, D)
    else:
        mid_o = torch.empty(
            (B, q_len, Hq, ns, D),
            device=q_rot.device,
            dtype=(out_dtype if direct_out else torch.float32),
        )
    mid_lse = (
        torch.empty((B, q_len, Hq, ns), device=q_rot.device, dtype=torch.float32)
        if write_lse
        else mid_o
    )
    if use_fp8_mma:
        cb_k = _get_decode_cb_fp8(preset.k_bits, preset.is_s4d_k, q_rot.device)
        cb_v = _get_decode_cb_fp8(preset.v_bits, preset.is_s4d_v, q_rot.device)
    elif (
        is_sym_fast
        and preset.k_bits in (4, 5)
        and _default_16bit_dtype(q_rot.device) == torch.bfloat16
    ):
        # Native BF16 Tensor-Core / XMX DPAS path on sm_80+/CDNA3+/Battlemage XPU:
        # full FP32 exponent range [1e-38, 3e38] eliminates both cross-head Q skew
        # (1e10x) and subnormal p*v_sc flush-to-zero (1e-11) with zero extra scale regs.
        cb_k = _get_cb_bf16(preset.k_bits, q_rot.device)
        cb_v = cb_k
    else:
        cb_k = _get_decode_cb_fp16(preset.k_bits, preset.is_s4d_k, q_rot.device)
        cb_v = _get_decode_cb_fp16(preset.v_bits, preset.is_s4d_v, q_rot.device)

    # Exact BF16 KV sinks (positions 0..3) are orthogonal to learned attention-sink logits (`sinks`)!
    has_sinks = (
        exact_sink_k is not None
        and exact_sink_v is not None
        and blk_to_sink is not None
    )
    if has_sinks:
        assert exact_sink_k is not None and exact_sink_v is not None and blk_to_sink is not None
        b2s_p = (
            blk_to_sink
            if blk_to_sink.dtype == torch.int32 and blk_to_sink.is_contiguous()
            else blk_to_sink.to(torch.int32).contiguous()
        )
        sk_p = exact_sink_k if exact_sink_k.is_contiguous() else exact_sink_k.contiguous()
        sv_p = (
            exact_sink_v
            if (exact_sink_v.stride() == sk_p.stride())
            else exact_sink_v.contiguous()
        )
        b2s_len = int(b2s_p.numel())
        n_sink_slots = int(sk_p.shape[0])
    else:
        sk_p = q_rot
        sv_p = q_rot
        b2s_p = sl
        b2s_len = 0
        n_sink_slots = 0

    if tail_blk_table is not None and sub_blk == tail_sub_blk:
        if tail_kv_buf is not None:
            k_tail, toks_per_blk = 1, tail_ring_pages * tail_sub_blk
        else:
            k_tail, toks_per_blk = compute_bp_tail_layout(
                block_size,
                ss,
                D,
                tail_sub_blk=tail_sub_blk,
                tail_ring_pages=tail_ring_pages,
            )
    else:
        k_tail, toks_per_blk = (0, 1)
    has_tail = (
        k_tail > 0
        and toks_per_blk > 0
        and tail_blk_table is not None
        and int(tail_blk_table.shape[1]) >= k_tail
    )
    if has_tail and tail_blk_table is not None:
        kv_bf16 = (
            tail_kv_buf if tail_kv_buf is not None else _kv_as_bf16_blocks(kv_cache)
        )
        tbt = (
            tail_blk_table
            if tail_blk_table.dtype == torch.int32 and tail_blk_table.is_contiguous()
            else tail_blk_table.to(torch.int32).contiguous()
        )
        t_ss, t_st, t_sh = kv_bf16.stride(0), 2 * Hk * D, D
        stride_tbt = tbt.stride(0)
        max_tbt_idx = min(max(0, k_tail - 1), max(0, tbt.shape[1] - 1))
        n_tail_blks = int(kv_bf16.shape[0])
    else:
        kv_bf16, tbt = q_rot, sl
        t_ss = t_st = t_sh = 0
        stride_tbt, max_tbt_idx = 8, 7
        n_tail_blks = 0
    adc_p = (
        _prepare_anchor_dc_slab_readonly(anchor_dc_slab)
        if (has_anchor_dc and anchor_dc_slab is not None)
        else q_rot
    )
    num_adc_blks = int(adc_p.shape[0]) if has_anchor_dc else 0
    if has_dual_band and dual_band_ab is not None:
        db_a_p, db_b_p, db_w_p = dual_band_ab
        stride_dbb, stride_dbq, stride_dbh = (
            db_a_p.stride(0),
            db_a_p.stride(1),
            db_a_p.stride(2),
        )
    else:
        db_a_p = db_b_p = db_w_p = q_rot
        stride_dbb = stride_dbq = stride_dbh = 0

    decode_kernel = (
        _manifold_paged_decode_fp8mma_kernel
        if use_fp8_mma
        else _manifold_paged_decode_splitk_kernel
    )
    kernel_extra: dict[str, object] = {"num_warps": 4}
    # OPT-1 unified num_stages rule:
    # - FP8-MMA ALWAYS uses num_stages=2 (zero spills, 3 CTA/SM on sm_89/120).
    # - sm_70/75 or ROCm HIP uses num_stages=1 (no cp.async hardware pipeline).
    # - On <160 KiB GPUs (RTX 3060/4090/5090), set num_stages=2 for heavy SMEM configs
    #   (D >= 256, asymmetric/3b/P=16 unified path, or 5b) while leaving giga_4b4b D=128
    #   at Triton default (22.3 KiB SMEM = 4 CTA/SM, preserving test_gigakv_micro.py).
    # - On >=160 KiB sm_90/100/103 DC GPUs, use num_stages=3 for D <= 256 and 2 for D >= 512.
    if use_fp8_mma:
        kernel_extra["num_stages"] = 2
    elif (not is_xpu) and ((0 < sm_major < 8) or _is_rocm_hip()):
        kernel_extra["num_stages"] = 1
    elif (
        (not is_xpu)
        and D >= 512
        and (preset.k_bits == 2 or preset.v_bits == 2)
        and smem_optin < 163840
    ):
        # 4-way 2-bit split at D=512 exceeds 100 KiB SMEM at num_stages=2 on sm_86/89/120 (#397 #1)
        kernel_extra["num_stages"] = 1
    elif (not is_xpu) and D >= 512:
        kernel_extra["num_stages"] = 2
    elif (not is_xpu) and sm_major >= 9 and smem_optin >= 163840:
        kernel_extra["num_stages"] = 3
    elif (not is_xpu) and smem_optin < 163840 and (
        D >= 256 or (not is_sym_fast) or block_m >= 32
    ):
        kernel_extra["num_stages"] = 2
    # Restore 4 CTA/SM (<=128 regs, 0 spills) on CUDA sm_80+ for giga_4b4b D<=128 tail decode
    # (without tail, giga_4b4b naturally compiles to <=128 regs with 0 spills; forcing maxnreg
    # on WRITE_LSE=True no-tail split-K causes a 4B spill).
    if (
        has_tail
        and (not is_xpu)
        and (not _is_rocm_hip())
        and (not use_fp8_mma)
        and is_sym_fast
        and preset.k_bits == 4
        and D <= 128
        and block_m == 16
        and sm_major >= 8
    ):
        kernel_extra["maxnreg"] = 128
    kernel_extra.update(
        _rocm_triton_extra(
            q_rot.device, block_m=block_m, head_dim=D, uses_dot=True
        )
    )

    common_args = (
        q_rot,
        kv_sub4d,
        bt,
        sl,
        cb_k,
        cb_v,
        sk_p,
        sv_p,
        b2s_p,
        kv_bf16,
        tbt,
        adc_p,
        db_a_p,
        db_b_p,
        db_w_p,
        mid_o,
        mid_lse,
        scale,
        int(pos_offset),
        b2s_len,
        n_sink_slots,
        int(bt.shape[1]),
        n_tail_blks,
        int(kv_cache.shape[0]),
        num_adc_blks,
        int(q_len),
        int(num_m_tiles),
        int(ns),
        int(sw),
        int(toks_per_blk),
        int(stride_tbt),
        int(Hk),
        int(max_tbt_idx),
    )
    if use_fp8_mma:
        extra_rt_args = (
            1.0 / _get_cb_fp8_scale(preset.k_bits, preset.is_s4d_k),
            1.0 / _get_cb_fp8_scale(preset.v_bits, preset.is_s4d_v),
        )
    else:
        extra_rt_args = ()
    stride_args = (
        q_rot.stride(0),
        q_rot.stride(1),
        q_rot.stride(2),
        kv_sub4d.stride(0),
        kv_sub4d.stride(1),
        kv_sub4d.stride(2),
        bt.stride(0),
        sk_p.stride(0) if has_sinks else 0,
        sk_p.stride(1) if has_sinks else 0,
        sk_p.stride(2) if has_sinks else 0,
        t_ss,
        t_st,
        t_sh,
        adc_p.stride(0) if has_anchor_dc else 0,
        adc_p.stride(1) if has_anchor_dc else 0,
        adc_p.stride(2) if has_anchor_dc else 0,
        stride_dbb,
        stride_dbq,
        stride_dbh,
        mid_o.stride(0),
        mid_o.stride(1),
        mid_o.stride(2),
        mid_o.stride(3),
        mid_lse.stride(0) if write_lse else 0,
        mid_lse.stride(1) if write_lse else 0,
        mid_lse.stride(2) if write_lse else 0,
    )
    with _device_ctx(q_rot.device):
        decode_kernel[(B * num_m_tiles, Hk, ns)](
        *common_args,
        *extra_rt_args,
        *stride_args,
        NUM_KV_GROUPS=num_kv_groups,
        IS_MULTI_Q=(q_len > 1),
        BLOCK_M=block_m,
        BLOCK_SIZE=block_size,
        SUB_BLK=sub_blk,
        HEAD_DIM=D,
        K_BITS=preset.k_bits,
        V_BITS=preset.v_bits,
        HAS_SW=(sw > 0),
        TILE_T=tile_t,
        HAS_EXACT_SINKS=has_sinks,
        HAS_EXACT_TAIL=has_tail,
        IS_S4D_K=preset.is_s4d_k,
        IS_S4D_V=preset.is_s4d_v,
        WRITE_LSE=write_lse,
        TAIL_SUB_BLK_C=tail_sub_blk,
        TAIL_RING_PAGES=tail_ring_pages,
        HAS_ANCHOR_DC=has_anchor_dc,
        ANCHOR_MACRO_MASK=max(0, int(anchor_macro_period) - 1),
        HAS_DUAL_BAND=has_dual_band,
        CAUSAL=bool(causal),
        IS_SINGLE_TAIL_BLK=bool(has_tail and k_tail == 1 and max_tbt_idx == 0),
        **kernel_extra,
    )

    if ns == 1 and sinks is None:
        out_rot = mid_o.squeeze(3)
        del mid_o, mid_lse
    else:
        use_out_buf_comb = (
            bool(absorbed_rv)
            and out_buf is not None
            and out_buf.is_contiguous()
            and out_buf.dtype == out_dtype
            and tuple(out_buf.shape) == (B, q_len, Hq, D)
            and out_buf.device == q_rot.device
        )
        comb_dtype = (
            out_dtype
            if (use_out_buf_comb or (absorbed_rv and out_dtype in (torch.bfloat16, torch.float16)))
            else torch.float32
        )
        out_rot = (
            out_buf
            if (use_out_buf_comb and out_buf is not None)
            else torch.empty((B, q_len, Hq, D), device=q_rot.device, dtype=comb_dtype)
        )
        mo_f = mid_o.view(B * q_len, Hq, ns, D)
        ml_f = mid_lse.view(B * q_len, Hq, ns)
        or_f = out_rot.view(B * q_len, Hq, D)
        if sinks is not None:
            s_ptr = (
                sinks
                if (
                    sinks.device == q_rot.device
                    and sinks.dtype == torch.float32
                    and sinks.is_contiguous()
                )
                else sinks.to(device=q_rot.device, dtype=torch.float32).contiguous()
            )
        else:
            s_ptr = ml_f
        with _device_ctx(q_rot.device):
            _manifold_splitk_combine_kernel[(B * q_len, Hq)](
            mo_f,
            ml_f,
            s_ptr,
            or_f,
            mo_f.stride(0),
            mo_f.stride(1),
            mo_f.stride(2),
            ml_f.stride(0),
            ml_f.stride(1),
            or_f.stride(0),
            or_f.stride(1),
            NUM_SPLITS=ns,
            HEAD_DIM=D,
            HAS_SINKS=sinks is not None,
            **_triton_launch_extra(
                q_rot.device,
                num_warps=2 if D <= 128 else 4,
                head_dim=D,
                uses_dot=False,
            ),
        )
        del mid_o, mid_lse
    if absorbed_rv:
        if out_rot.dtype != out_dtype:
            out_rot = out_rot.to(out_dtype)
        if (not use_caller_out) and out_buf is not None and out_rot is not out_buf:
            out_buf.copy_(out_rot)
            return out_buf
        return out_rot
    # OPT-4 / #271 P0-4: Gate fast BF16/FP16 TC unrotation on actual GEMM rows B*q_len*Hq >= 32
    # (keeps tiny single-token micro-tests B=1,q_len=1,Hq=8 in FP32 while accelerating B>=1 Hq>=32).
    use_tc_unrot = (
        (B * q_len * Hq >= 32)
        and out_dtype in (torch.bfloat16, torch.float16)
        and (out_dtype != torch.bfloat16 or _default_16bit_dtype(q_rot.device) == torch.bfloat16)
    )
    can_out_matmul = (
        out_buf is not None
        and out_buf.is_contiguous()
        and out_buf.dtype == out_dtype
        and tuple(out_buf.shape) == (B, q_len, Hq, D)
        and out_buf.device == q_rot.device
    )
    if use_tc_unrot:
        R_vT = _cast_r_t(R_v, q_rot.device, out_dtype)
        src_u = out_rot if out_rot.dtype == out_dtype else out_rot.to(out_dtype)
        if can_out_matmul and out_buf is not None:
            torch.matmul(src_u, R_vT, out=out_buf)
            return out_buf
        res_out = torch.matmul(src_u, R_vT)
    else:
        R_vT = _cast_r_t(R_v, q_rot.device, torch.float32)
        src_u = out_rot if out_rot.dtype == torch.float32 else out_rot.float()
        res_out = torch.matmul(src_u, R_vT)
        if res_out.dtype != out_dtype:
            res_out = res_out.to(out_dtype)
    if out_buf is not None:
        out_buf.copy_(res_out)
        return out_buf
    return res_out


def _resolve_anchor_macro_period(
    macro_period: int | None,
    anchor_macro_period: int | None,
    sw: int,
) -> int:
    if macro_period is not None:
        return int(macro_period)
    if anchor_macro_period is not None:
        return int(anchor_macro_period)
    return 1 if sw > 0 else ANCHOR_MACRO_PERIOD


def manifold_paged_batched_verify_attention(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    scale: float,
    sliding_window: int | None = None,
    sinks: torch.Tensor | None = None,
    max_seq_len: int | None = None,
    R_q_mat: torch.Tensor | None = None,
    exact_sink_k: torch.Tensor | None = None,
    exact_sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    tail_blk_table: torch.Tensor | None = None,
    tail_kv_buf: torch.Tensor | None = None,
    tail_sub_blk: int = TAIL_SUB_BLK,
    tail_ring_pages: int = 2,
    anchor_dc_slab: torch.Tensor | None = None,
    anchor_macro_period: int | None = None,
    *,
    macro_period: int | None = None,
    dual_band_carrier: object | None = None,
    pos_offset: int = 0,
    absorbed_rv: bool = False,
    causal: bool = True,
    out_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single batched `(B, q_len)` MTP / speculative verify attention under `UNIFORM_BATCH`.

    Replaces the per-request Python loop for `q_len <= 16` with ONE CUDA-graph-safe
    `_launch_splitk` launch.
    """
    if query.ndim == 3:
        query = query.unsqueeze(0)
    B, q_len, Hq, D = query.shape
    if B == 0 or q_len == 0:
        res_z = torch.zeros_like(query)
        if out_buf is not None and tuple(out_buf.shape) == tuple(res_z.shape):
            out_buf.copy_(res_z)
            return out_buf
        return res_z
    if block_table.shape[0] < B or seq_lens.shape[0] < B:
        raise ValueError(
            f"Batched verify batch size mismatch: query B={B}, "
            f"block_table.shape[0]={block_table.shape[0]}, seq_lens.shape[0]={seq_lens.shape[0]}"
        )
    _, block_size, Hk, ss = kv_cache.shape
    _validate_gqa(Hq, Hk)
    sw = (
        int(sliding_window)
        if (sliding_window is not None and sliding_window > 0)
        else 0
    )
    eff_macro = _resolve_anchor_macro_period(macro_period, anchor_macro_period, sw)
    sub_blk = block_size if anchor_dc_slab is not None else dc_subblock_size(block_size)
    db_active = _is_dual_band_active(dual_band_carrier)
    db_triton_ok = (not db_active) or (
        int(getattr(dual_band_carrier, "num_fast_pairs", 0)) <= 16
        and _device_supports_fp64(query.device)
    )
    on_gpu = query.is_cuda or getattr(query, "is_xpu", False)
    if (
        HAVE_TRITON
        and on_gpu
        and db_triton_ok
        and D >= 64
        and (D & (D - 1)) == 0
        and sub_blk > 0
        and (sub_blk & (sub_blk - 1)) == 0
        and block_size % 16 == 0
    ):
        q_rot_dt = (
            query.dtype
            if (
                query.dtype in (torch.bfloat16, torch.float16)
                and (query.dtype != torch.bfloat16 or _default_16bit_dtype(query.device) == torch.bfloat16)
            )
            else torch.float32
        )
        R_q = _cast_r(
            R_q_mat if R_q_mat is not None else R_mat, query.device, q_rot_dt
        )
        q_in = query if query.dtype == q_rot_dt else query.to(q_rot_dt)
        eff_max_seq = (
            max_seq_len
            if max_seq_len is not None
            else (
                block_table.shape[1] * block_size
                if (
                    seq_lens.numel() == 0
                    or seq_lens.is_cuda
                    or getattr(seq_lens, "is_xpu", False)
                    or _is_graph_capturing(query.device)
                )
                else int(seq_lens[:B].max().item())
            )
        )
        db_ab = (
            _prepare_dual_band_q_ab(query, dual_band_carrier, scale)
            if db_active
            else None
        )
        out_4d = (
            out_buf
            if (
                out_buf is not None
                and out_buf.is_contiguous()
                and out_buf.dtype == query.dtype
                and tuple(out_buf.shape) == (B, q_len, Hq, D)
                and out_buf.device == query.device
            )
            else None
        )
        res_v = _launch_splitk(
            torch.matmul(q_in, R_q),
            kv_cache,
            block_table,
            seq_lens,
            R_mat,
            preset,
            scale,
            sw,
            sinks,
            None,
            eff_max_seq,
            query.dtype,
            exact_sink_k=exact_sink_k,
            exact_sink_v=exact_sink_v,
            blk_to_sink=blk_to_sink,
            tail_blk_table=tail_blk_table,
            tail_kv_buf=tail_kv_buf,
            tail_sub_blk=tail_sub_blk,
            tail_ring_pages=tail_ring_pages,
            anchor_dc_slab=anchor_dc_slab,
            anchor_macro_period=eff_macro,
            dual_band_ab=db_ab,
            pos_offset=pos_offset,
            absorbed_rv=absorbed_rv,
            causal=causal,
            out_buf=out_4d,
        )
        if out_buf is not None and res_v is not out_buf:
            out_buf.copy_(res_v)
            return out_buf
        return res_v

    out = torch.zeros_like(query)
    for b in range(B):
        kv_len_b = int(seq_lens[b].item())
        if kv_len_b <= 0:
            continue
        out[b] = manifold_paged_verify_attention(
            query=query[b],
            kv_cache=kv_cache,
            block_table_row=block_table[b],
            kv_len=kv_len_b,
            R_mat=R_mat,
            preset=preset,
            scale=scale,
            sliding_window=sliding_window,
            sinks=sinks,
            seq_len_tensor=seq_lens[b : b + 1],
            R_q_mat=R_q_mat,
            exact_sink_k=exact_sink_k,
            exact_sink_v=exact_sink_v,
            blk_to_sink=blk_to_sink,
            tail_blk_table=tail_blk_table[b : b + 1] if tail_blk_table is not None else None,
            tail_kv_buf=tail_kv_buf,
            tail_sub_blk=tail_sub_blk,
            tail_ring_pages=tail_ring_pages,
            anchor_dc_slab=anchor_dc_slab,
            anchor_macro_period=eff_macro,
            dual_band_carrier=dual_band_carrier,
            pos_offset=pos_offset,
            absorbed_rv=absorbed_rv,
            causal=causal,
        )
    if out_buf is not None:
        out_buf.copy_(out)
        return out_buf
    return out


def _pytorch_chunked_causal_attention(
    query: torch.Tensor,
    q_rot: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    kv_len: int,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    scale: float,
    *,
    cached_len: int | None = None,
    k_cur_rot: torch.Tensor | None = None,
    v_cur_rot: torch.Tensor | None = None,
    sw: int = 0,
    sinks: torch.Tensor | None = None,
    eff_sk: torch.Tensor | None = None,
    eff_sv: torch.Tensor | None = None,
    eff_b2s: torch.Tensor | None = None,
    tail_blk_row: torch.Tensor | None = None,
    tail_kv_buf: torch.Tensor | None = None,
    tail_sub_blk: int = TAIL_SUB_BLK,
    tail_ring_pages: int = 1,
    anchor_dc_slab: torch.Tensor | None = None,
    anchor_macro_period: int = ANCHOR_MACRO_PERIOD,
    dual_band_carrier: object | None = None,
    pos_offset: int = 0,
    absorbed_rv: bool = False,
    slab_tokens: int | None = None,
    causal: bool = True,
) -> torch.Tensor:
    """Bounded-memory online-softmax chunk-and-merge attention over compressed history slabs.

    Never materializes full `kv_len` (e.g. 1M ctx) in BF16/FP32: each slab is strictly capped
    to `<= resolve_dequant_slab_tokens(...)` (`<= 4096` tokens) and merged via exact online
    softmax `(m, l, acc)` in FP32.
    """
    q_len, Hq, D = query.shape
    if q_len <= 0 or kv_len <= 0:
        return torch.zeros_like(query)
    _, block_size, Hk, ss = kv_cache.shape
    num_kv_groups = _validate_gqa(Hq, Hk)
    dev = query.device
    hist_len = kv_len if cached_len is None else max(0, min(int(cached_len), kv_len))
    q_start_pos = kv_len - q_len
    slab = resolve_dequant_slab_tokens(
        block_size=block_size, requested=slab_tokens, num_kv_heads=Hq, head_size=D
    )
    q_chunk = 256
    db_active = _is_dual_band_active(dual_band_carrier)

    # Pre-check exact tail window inside [0, hist_len)
    tail_lo, tail_hi = 0, 0
    tail_sub_base = 0
    tail_t_row: torch.Tensor | None = None
    tail_toks_per_blk = 0
    eff_sub = block_size if anchor_dc_slab is not None else dc_subblock_size(block_size)
    if tail_blk_row is not None and eff_sub == tail_sub_blk and hist_len > 0:
        t_row = tail_blk_row.reshape(-1)
        if tail_kv_buf is not None:
            k_tail, toks_per_blk = 1, tail_ring_pages * tail_sub_blk
        else:
            k_tail, toks_per_blk = compute_bp_tail_layout(
                block_size,
                ss,
                D,
                tail_sub_blk=tail_sub_blk,
                tail_ring_pages=tail_ring_pages,
            )
        if k_tail > 0 and toks_per_blk > 0 and t_row.numel() > 0 and int(t_row[0].item()) > 0:
            if k_cur_rot is None and tail_ring_pages > 1 and q_len > 1:
                past_len = max(0, hist_len - q_len)
                cur_sub = past_len // tail_sub_blk
                t_start = cur_sub * tail_sub_blk
                t_rem = hist_len - t_start
                use_t = 0 < t_rem <= tail_ring_pages * tail_sub_blk
            else:
                cur_sub = (hist_len - 1) // tail_sub_blk
                t_start = cur_sub * tail_sub_blk
                t_rem = hist_len - t_start
                use_t = t_rem < tail_sub_blk
            if use_t:
                has_seq_sink = False
                if (
                    cur_sub == 0
                    and eff_sk is not None
                    and eff_sv is not None
                    and eff_b2s is not None
                    and block_table_row.numel() > 0
                ):
                    blk0 = int(block_table_row[0].item())
                    if 0 <= blk0 < eff_b2s.numel() and int(eff_b2s[blk0].item()) >= 0:
                        has_seq_sink = True
                c0 = 4 if has_seq_sink else 0
                if t_rem > c0:
                    tail_lo = t_start + c0
                    tail_hi = hist_len
                    tail_sub_base = t_start
                    tail_t_row = t_row
                    tail_toks_per_blk = toks_per_blk

    kv_start_global = max(0, q_start_pos - sw + 1) if sw > 0 else 0
    if sinks is not None:
        m_all = (
            sinks.to(device=dev, dtype=torch.float32)
            .view(Hq, 1)
            .expand(Hq, q_len)
            .clone()
        )
        l_all = torch.ones((Hq, q_len), device=dev, dtype=torch.float32)
    else:
        m_all = torch.full((Hq, q_len), float("-inf"), device=dev, dtype=torch.float32)
        l_all = torch.zeros((Hq, q_len), device=dev, dtype=torch.float32)
    acc_all = torch.zeros((Hq, q_len, D), device=dev, dtype=torch.float32)
    q_rot_h = q_rot.float().transpose(0, 1)  # [Hq, q_len, D]
    q_pos_all = torch.arange(q_start_pos, kv_len, device=dev)

    for ks in range(kv_start_global, kv_len, slab):
        ke = min(ks + slab, kv_len)
        h_hi = min(ke, hist_len)
        k_parts: list[torch.Tensor] = []
        v_parts: list[torch.Tensor] = []
        if ks < h_hi:
            if anchor_dc_slab is not None:
                kh_s, vh_s = manifold_anchor_page_dequant_slice(
                    kv_cache,
                    block_table_row,
                    ks,
                    h_hi,
                    D,
                    R_mat,
                    preset,
                    anchor_dc_slab,
                    out_dtype=torch.float32,
                    sink_k=eff_sk,
                    sink_v=eff_sv,
                    blk_to_sink=eff_b2s,
                    rotated_space=True,
                    macro_period=anchor_macro_period,
                )
            else:
                kh_s, vh_s = manifold_dequant_kv_slice(
                    kv_cache,
                    block_table_row,
                    ks,
                    h_hi,
                    D,
                    R_mat,
                    preset,
                    out_dtype=torch.float32,
                    sink_k=eff_sk,
                    sink_v=eff_sv,
                    blk_to_sink=eff_b2s,
                    rotated_space=True,
                )
            if tail_t_row is not None and h_hi > tail_lo and ks < tail_hi:
                ov_lo = max(ks, tail_lo)
                ov_hi = min(h_hi, tail_hi)
                r0 = ov_lo - tail_sub_base
                r1 = ov_hi - tail_sub_base
                tail_dt = (
                    tail_kv_buf.dtype
                    if tail_kv_buf is not None
                    else _default_16bit_dtype(dev)
                )
                kt = torch.empty((r1 - r0, Hk, D), device=dev, dtype=tail_dt)
                vt = torch.empty_like(kt)
                if bp_tail_read_slice(
                    kv_cache,
                    tail_t_row,
                    r0,
                    r1,
                    kt,
                    vt,
                    tail_toks_per_blk,
                    tail_kv_buf=tail_kv_buf,
                ):
                    kh_s[ov_lo - ks : ov_hi - ks] = kt.float()
                    vh_s[ov_lo - ks : ov_hi - ks] = vt.float()
            k_parts.append(kh_s)
            v_parts.append(vh_s)
        c_lo = max(ks, hist_len)
        if c_lo < ke and k_cur_rot is not None and v_cur_rot is not None:
            k_parts.append(k_cur_rot[c_lo - hist_len : ke - hist_len].float())
            v_parts.append(v_cur_rot[c_lo - hist_len : ke - hist_len].float())
        if not k_parts:
            continue
        k_slab = k_parts[0] if len(k_parts) == 1 else torch.cat(k_parts, dim=0)
        v_slab = v_parts[0] if len(v_parts) == 1 else torch.cat(v_parts, dim=0)
        kh = k_slab.transpose(0, 1).repeat_interleave(num_kv_groups, dim=0)
        vh = v_slab.transpose(0, 1).repeat_interleave(num_kv_groups, dim=0)
        k_pos = torch.arange(ks, ke, device=dev)

        for qs in range(0, q_len, q_chunk):
            qe = min(qs + q_chunk, q_len)
            if causal and q_start_pos + qe - 1 < ks:
                continue
            if sw > 0 and (ke - 1) < (q_start_pos + qs - sw + 1):
                continue
            if (not causal) and sw > 0 and ks > (q_start_pos + qe - 1 + sw - 1):
                continue
            logits = torch.bmm(q_rot_h[:, qs:qe, :], kh.transpose(1, 2)) * scale
            if db_active and dual_band_carrier is not None:
                dz_db = dual_band_carrier_logit_addback_heads(
                    query[qs:qe], dual_band_carrier, int(pos_offset) + ks, ke - ks
                ).transpose(0, 1)
                logits = logits + dz_db * scale
            if causal:
                if not (sw <= 0 and (ke - 1) <= (q_start_pos + qs)):
                    q_pos = q_pos_all[qs:qe]
                    mask = k_pos[None, :] <= q_pos[:, None]
                    if sw > 0:
                        mask = mask & (k_pos[None, :] >= (q_pos[:, None] - sw + 1))
                    logits = logits.masked_fill(~mask.unsqueeze(0), float("-inf"))
            elif sw > 0:
                q_pos = q_pos_all[qs:qe]
                mask = (k_pos[None, :] >= (q_pos[:, None] - sw + 1)) & (
                    k_pos[None, :] <= (q_pos[:, None] + sw - 1)
                )
                logits = logits.masked_fill(~mask.unsqueeze(0), float("-inf"))
            m_i = m_all[:, qs:qe]
            m_new = torch.maximum(m_i, logits.amax(dim=-1))
            fin = torch.isfinite(m_new)
            alpha = torch.where(fin, torch.exp(m_i - m_new), torch.zeros_like(m_i))
            p = torch.where(
                fin.unsqueeze(-1),
                torch.exp(logits - m_new.unsqueeze(-1)),
                torch.zeros_like(logits),
            )
            l_all[:, qs:qe] = l_all[:, qs:qe] * alpha + p.sum(dim=-1)
            acc_all[:, qs:qe, :] = (
                acc_all[:, qs:qe, :] * alpha.unsqueeze(-1) + torch.bmm(p, vh)
            )
            m_all[:, qs:qe] = m_new

    ob_rot = (acc_all / l_all.clamp(min=1e-12).unsqueeze(-1)).transpose(0, 1)
    if absorbed_rv:
        return ob_rot.to(query.dtype)
    return torch.matmul(ob_rot, _cast_r_t(R_mat, dev, torch.float32)).to(query.dtype)


def manifold_paged_verify_attention(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    kv_len: int,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    scale: float,
    sliding_window: int | None = None,
    sinks: torch.Tensor | None = None,
    seq_len_tensor: torch.Tensor | None = None,
    R_q_mat: torch.Tensor | None = None,
    exact_sink_k: torch.Tensor | None = None,
    exact_sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    tail_blk_table: torch.Tensor | None = None,
    tail_kv_buf: torch.Tensor | None = None,
    tail_sub_blk: int = TAIL_SUB_BLK,
    tail_ring_pages: int = 1,
    anchor_dc_slab: torch.Tensor | None = None,
    anchor_macro_period: int | None = None,
    *,
    macro_period: int | None = None,
    dual_band_carrier: object | None = None,
    pos_offset: int = 0,
    absorbed_rv: bool = False,
    causal: bool = True,
) -> torch.Tensor:
    q_len, Hq, D = query.shape
    if kv_len <= 0 or q_len <= 0:
        return torch.zeros_like(query)
    _, block_size, Hk, ss = kv_cache.shape
    _validate_gqa(Hq, Hk)
    sw = (
        int(sliding_window)
        if (sliding_window is not None and sliding_window > 0)
        else 0
    )
    eff_macro = _resolve_anchor_macro_period(macro_period, anchor_macro_period, sw)
    sub_blk = block_size if anchor_dc_slab is not None else dc_subblock_size(block_size)
    db_active = _is_dual_band_active(dual_band_carrier)
    db_triton_ok = (not db_active) or (
        int(getattr(dual_band_carrier, "num_fast_pairs", 0)) <= 16
        and _device_supports_fp64(query.device)
    )
    on_gpu = query.is_cuda or getattr(query, "is_xpu", False)
    if (
        HAVE_TRITON
        and on_gpu
        and db_triton_ok
        and D >= 64
        and (D & (D - 1)) == 0
        and sub_blk > 0
        and (sub_blk & (sub_blk - 1)) == 0
        and block_size % 16 == 0
    ):
        q_rot_dt = (
            query.dtype
            if (
                query.dtype in (torch.bfloat16, torch.float16)
                and (query.dtype != torch.bfloat16 or _default_16bit_dtype(query.device) == torch.bfloat16)
            )
            else torch.float32
        )
        R_q = _cast_r(
            R_q_mat if R_q_mat is not None else R_mat, query.device, q_rot_dt
        )
        q_in = query if query.dtype == q_rot_dt else query.to(q_rot_dt)
        sl = (
            seq_len_tensor
            if seq_len_tensor is not None
            else torch.tensor([kv_len], device=query.device, dtype=torch.int32)
        )
        db_ab = (
            _prepare_dual_band_q_ab(query.unsqueeze(0), dual_band_carrier, scale)
            if db_active
            else None
        )
        tbt_2d = (
            tail_blk_table.unsqueeze(0)
            if (tail_blk_table is not None and tail_blk_table.ndim == 1)
            else tail_blk_table
        )
        return _launch_splitk(
            torch.matmul(q_in, R_q).unsqueeze(0),
            kv_cache,
            block_table_row.unsqueeze(0),
            sl,
            R_mat,
            preset,
            scale,
            sw,
            sinks,
            None,
            kv_len,
            query.dtype,
            exact_sink_k=exact_sink_k,
            exact_sink_v=exact_sink_v,
            blk_to_sink=blk_to_sink,
            tail_blk_table=tbt_2d,
            tail_kv_buf=tail_kv_buf,
            tail_sub_blk=tail_sub_blk,
            tail_ring_pages=tail_ring_pages,
            anchor_dc_slab=anchor_dc_slab,
            anchor_macro_period=eff_macro,
            dual_band_ab=db_ab,
            pos_offset=pos_offset,
            absorbed_rv=absorbed_rv,
            causal=causal,
        ).squeeze(0)

    # PyTorch fallback for CPU / non-Triton / D < 64 (bounded-slab online-softmax)
    R_v = _cast_r(R_mat, query.device, torch.float32)
    R_q = (
        _cast_r(R_q_mat, query.device, torch.float32) if R_q_mat is not None else R_v
    )
    eff_sk = exact_sink_k
    eff_sv = exact_sink_v
    eff_b2s = blk_to_sink
    t_row = (
        tail_blk_table[0]
        if (tail_blk_table is not None and tail_blk_table.ndim == 2)
        else tail_blk_table
    )
    q_rot = torch.matmul(query.float(), R_q)
    return _pytorch_chunked_causal_attention(
        query=query,
        q_rot=q_rot,
        kv_cache=kv_cache,
        block_table_row=block_table_row,
        kv_len=kv_len,
        R_mat=R_mat,
        preset=preset,
        scale=scale,
        cached_len=kv_len,
        sw=sw,
        sinks=sinks,
        eff_sk=eff_sk,
        eff_sv=eff_sv,
        eff_b2s=eff_b2s,
        tail_blk_row=t_row,
        tail_kv_buf=tail_kv_buf,
        tail_sub_blk=tail_sub_blk,
        tail_ring_pages=tail_ring_pages,
        anchor_dc_slab=anchor_dc_slab,
        anchor_macro_period=eff_macro,
        dual_band_carrier=dual_band_carrier,
        pos_offset=pos_offset,
        absorbed_rv=absorbed_rv,
        causal=causal,
    )


def manifold_paged_decode_attention(
    query: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    scale: float,
    sliding_window: int | None = None,
    sinks: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    num_splits: int | None = None,
    max_seq_len: int | None = None,
    R_q_mat: torch.Tensor | None = None,
    exact_sink_k: torch.Tensor | None = None,
    exact_sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    tail_blk_table: torch.Tensor | None = None,
    tail_kv_buf: torch.Tensor | None = None,
    tail_sub_blk: int = TAIL_SUB_BLK,
    anchor_dc_slab: torch.Tensor | None = None,
    anchor_macro_period: int | None = None,
    *,
    macro_period: int | None = None,
    dual_band_carrier: object | None = None,
    pos_offset: int = 0,
    absorbed_rv: bool = False,
) -> torch.Tensor:
    B, Hq, D = query.shape
    if B == 0:
        res = torch.zeros_like(query)
        if out is not None:
            out.copy_(res)
            return out
        return res
    if block_table.shape[0] < B or seq_lens.shape[0] < B:
        raise ValueError(
            f"Decode batch size mismatch: query B={B}, "
            f"block_table.shape[0]={block_table.shape[0]}, seq_lens.shape[0]={seq_lens.shape[0]}"
        )
    _, block_size, Hk, ss = kv_cache.shape
    _validate_gqa(Hq, Hk)
    sw = (
        int(sliding_window)
        if (sliding_window is not None and sliding_window > 0)
        else 0
    )
    eff_macro = _resolve_anchor_macro_period(macro_period, anchor_macro_period, sw)
    sub_blk = block_size if anchor_dc_slab is not None else dc_subblock_size(block_size)
    db_active = _is_dual_band_active(dual_band_carrier)
    db_triton_ok = (not db_active) or (
        int(getattr(dual_band_carrier, "num_fast_pairs", 0)) <= 16
        and _device_supports_fp64(query.device)
    )
    on_gpu = query.is_cuda or getattr(query, "is_xpu", False)
    if (
        HAVE_TRITON
        and on_gpu
        and db_triton_ok
        and (D & (D - 1)) == 0
        and sub_blk > 0
        and (sub_blk & (sub_blk - 1)) == 0
        and (block_size % 16 == 0)
        and D >= 64
    ):
        q_rot_dt = (
            query.dtype
            if (
                query.dtype in (torch.bfloat16, torch.float16)
                and (query.dtype != torch.bfloat16 or _default_16bit_dtype(query.device) == torch.bfloat16)
            )
            else torch.float32
        )
        R_q = _cast_r(
            R_q_mat if R_q_mat is not None else R_mat, query.device, q_rot_dt
        )
        q_in = query if query.dtype == q_rot_dt else query.to(q_rot_dt)
        db_ab = (
            _prepare_dual_band_q_ab(query.unsqueeze(1), dual_band_carrier, scale)
            if db_active
            else None
        )
        out_4d = (
            out.unsqueeze(1)
            if (
                out is not None
                and out.is_contiguous()
                and out.dtype == query.dtype
                and tuple(out.shape) == (B, Hq, D)
                and out.device == query.device
            )
            else None
        )
        res_4d = _launch_splitk(
            torch.matmul(q_in, R_q).unsqueeze(1),
            kv_cache,
            block_table,
            seq_lens,
            R_mat,
            preset,
            scale,
            sw,
            sinks,
            num_splits,
            max_seq_len,
            query.dtype,
            exact_sink_k=exact_sink_k,
            exact_sink_v=exact_sink_v,
            blk_to_sink=blk_to_sink,
            tail_blk_table=tail_blk_table,
            tail_kv_buf=tail_kv_buf,
            tail_sub_blk=tail_sub_blk,
            tail_ring_pages=1,
            anchor_dc_slab=anchor_dc_slab,
            anchor_macro_period=eff_macro,
            dual_band_ab=db_ab,
            pos_offset=pos_offset,
            absorbed_rv=absorbed_rv,
            out_buf=out_4d,
        )
        if out_4d is not None and res_4d is out_4d and out is not None:
            return out
        res = res_4d.squeeze(1)
    else:
        R_v = _cast_r(R_mat, query.device, torch.float32)
        R_q = (
            _cast_r(R_q_mat, query.device, torch.float32)
            if R_q_mat is not None
            else R_v
        )
        eff_sk = exact_sink_k
        eff_sv = exact_sink_v
        eff_b2s = blk_to_sink
        # Single batched 3D query rotation (matches GPU Triton path & avoids B per-req matmuls)
        q_rot_all = torch.matmul(query.float(), R_q)
        res = torch.zeros((B, Hq, D), device=query.device, dtype=query.dtype)
        for b in range(B):
            L = int(seq_lens[b].item())
            if L <= 0:
                continue
            res[b] = _pytorch_chunked_causal_attention(
                query=query[b : b + 1],
                q_rot=q_rot_all[b : b + 1],
                kv_cache=kv_cache,
                block_table_row=block_table[b],
                kv_len=L,
                R_mat=R_mat,
                preset=preset,
                scale=scale,
                cached_len=L,
                sw=sw,
                sinks=sinks,
                eff_sk=eff_sk,
                eff_sv=eff_sv,
                eff_b2s=eff_b2s,
                tail_blk_row=(tail_blk_table[b] if tail_blk_table is not None else None),
                tail_kv_buf=tail_kv_buf,
                tail_sub_blk=tail_sub_blk,
                tail_ring_pages=1,
                anchor_dc_slab=anchor_dc_slab,
                anchor_macro_period=eff_macro,
                dual_band_carrier=dual_band_carrier,
                pos_offset=pos_offset,
                absorbed_rv=absorbed_rv,
            ).squeeze(0)
    if out is not None:
        out.copy_(res)
        return out
    return res


def manifold_paged_compressed_prefill_attention(
    query: torch.Tensor,
    key_cur: torch.Tensor,
    value_cur: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    kv_len: int,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    scale: float,
    *,
    sliding_window: int | None = None,
    sinks: torch.Tensor | None = None,
    R_q_mat: torch.Tensor | None = None,
    R_k_mat: torch.Tensor | None = None,
    exact_sink_k: torch.Tensor | None = None,
    exact_sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    tail_blk_row: torch.Tensor | None = None,
    tail_kv_buf: torch.Tensor | None = None,
    tail_sub_blk: int = TAIL_SUB_BLK,
    anchor_dc_slab: torch.Tensor | None = None,
    anchor_macro_period: int | None = None,
    macro_period: int | None = None,
    prefill_rot: tuple[torch.Tensor, torch.Tensor] | None = None,
    dual_band_carrier: object | None = None,
    pos_offset: int = 0,
    absorbed_rv: bool = False,
) -> torch.Tensor:
    """Direct compressed-history prefill/append attention (zero BF16 HBM scratch unpack).

    Attends `[q_len, Hq, D]` directly over compressed paged history `[0..cached_len)`
    plus current chunk `[cached_len..kv_len)` with clean PyTorch fallback if unsupported.
    """
    q_len, Hq, D = query.shape
    if q_len <= 0 or kv_len <= 0:
        return torch.zeros_like(query)
    cached_len = max(0, kv_len - q_len)
    q_start_pos = int(kv_len) - int(q_len)
    cur_kv_len = min(int(q_len), int(kv_len))
    _, block_size, Hk, ss = kv_cache.shape
    num_kv_groups = _validate_gqa(Hq, Hk)
    sw = (
        int(sliding_window)
        if (sliding_window is not None and sliding_window > 0)
        else 0
    )
    eff_macro = _resolve_anchor_macro_period(macro_period, anchor_macro_period, sw)
    sub_blk = block_size if anchor_dc_slab is not None else dc_subblock_size(block_size)
    db_active = _is_dual_band_active(dual_band_carrier)
    db_triton_ok = (not db_active) or (
        int(getattr(dual_band_carrier, "num_fast_pairs", 0)) <= 16
        and _device_supports_fp64(query.device)
    )
    on_gpu = query.is_cuda or getattr(query, "is_xpu", False)
    R_q = _cast_r(
        R_q_mat if R_q_mat is not None else R_mat, query.device, torch.float32
    )
    R_k_eff = R_k_mat if R_k_mat is not None else R_mat

    cur_rot_dt = (
        query.dtype
        if (
            query.dtype in (torch.bfloat16, torch.float16)
            and (query.dtype != torch.bfloat16 or _default_16bit_dtype(query.device) == torch.bfloat16)
        )
        else torch.float32
    )
    if prefill_rot is not None:
        k_cur_rot = prefill_rot[0].to(device=query.device, dtype=cur_rot_dt)
        v_cur_rot = prefill_rot[1].to(device=query.device, dtype=cur_rot_dt)
        if k_cur_rot.stride(-1) != 1:
            k_cur_rot = k_cur_rot.contiguous()
        if v_cur_rot.stride(-1) != 1:
            v_cur_rot = v_cur_rot.contiguous()
    else:
        key_cur_eff = key_cur
        if db_active:
            cur_pos = torch.arange(
                cached_len + int(pos_offset),
                cached_len + int(pos_offset) + int(key_cur.shape[0]),
                device=key_cur.device,
                dtype=torch.int64,
            )
            key_cur_eff = _strip_dual_band_keys(key_cur, cur_pos, dual_band_carrier)
        k_cur_rot, v_cur_rot = _rotate_kv_pair(
            key_cur_eff,
            value_cur,
            R_k_eff,
            R_mat,
            cur_rot_dt,
            absorbed_rv=absorbed_rv,
            sanitize_v=(not absorbed_rv),
        )
        if k_cur_rot.stride(-1) != 1:
            k_cur_rot = k_cur_rot.contiguous()
        if v_cur_rot.stride(-1) != 1:
            v_cur_rot = v_cur_rot.contiguous()

    if (
        HAVE_TRITON
        and on_gpu
        and db_triton_ok
        and D >= 64
        and (D & (D - 1)) == 0
        and sub_blk > 0
        and (sub_blk & (sub_blk - 1)) == 0
        and block_size % 16 == 0
    ):
        has_anchor_dc = anchor_dc_slab is not None
        kv_sub4d = as_planar_subblocks(kv_cache, sub_blk)
        bt = (
            block_table_row
            if block_table_row.dtype == torch.int32 and block_table_row.is_contiguous()
            else block_table_row.to(torch.int32).contiguous()
        )
        R_q_cur = _cast_r(
            R_q_mat if R_q_mat is not None else R_mat, query.device, cur_rot_dt
        )
        q_rot = torch.empty((q_len, Hq, D), device=query.device, dtype=cur_rot_dt)
        q_chunk_rot = 512 if (D >= 128 and q_len > 512) else q_len
        for qs in range(0, q_len, q_chunk_rot):
            qe = min(qs + q_chunk_rot, q_len)
            q_sl = query[qs:qe] if query.dtype == cur_rot_dt else query[qs:qe].to(cur_rot_dt)
            torch.matmul(q_sl, R_q_cur, out=q_rot[qs:qe])
        out_rot_dt = query.dtype if absorbed_rv else cur_rot_dt
        out_rot = torch.empty((q_len, Hq, D), device=query.device, dtype=out_rot_dt)
        cb_k = _get_decode_cb_fp16(preset.k_bits, preset.is_s4d_k, query.device)
        cb_v = _get_decode_cb_fp16(preset.v_bits, preset.is_s4d_v, query.device)
        has_exact_sinks = (
            exact_sink_k is not None
            and exact_sink_v is not None
            and blk_to_sink is not None
        )
        if has_exact_sinks:
            assert exact_sink_k is not None and exact_sink_v is not None and blk_to_sink is not None
            b2s_p = (
                blk_to_sink
                if blk_to_sink.dtype == torch.int32 and blk_to_sink.is_contiguous()
                else blk_to_sink.to(torch.int32).contiguous()
            )
            sk_p = exact_sink_k if exact_sink_k.is_contiguous() else exact_sink_k.contiguous()
            sv_p = exact_sink_v if (exact_sink_v.stride() == sk_p.stride()) else exact_sink_v.contiguous()
            b2s_len = int(b2s_p.numel())
            n_sink_slots = int(sk_p.shape[0])
        else:
            sk_p = q_rot
            sv_p = q_rot
            b2s_p = bt
            b2s_len = 0
            n_sink_slots = 0
        if tail_blk_row is not None and sub_blk == tail_sub_blk:
            if tail_kv_buf is not None:
                k_tail, toks_per_blk = 1, tail_sub_blk
            else:
                k_tail, toks_per_blk = compute_bp_tail_layout(
                    block_size, ss, D, tail_sub_blk=tail_sub_blk
                )
        else:
            k_tail, toks_per_blk = (0, 1)
        has_tail = (
            k_tail > 0
            and toks_per_blk > 0
            and tail_blk_row is not None
            and int(tail_blk_row.numel()) >= k_tail
        )
        if has_tail and tail_blk_row is not None:
            kv_bf16 = (
                tail_kv_buf if tail_kv_buf is not None else _kv_as_bf16_blocks(kv_cache)
            )
            tbr = (
                tail_blk_row.reshape(-1)
                if tail_blk_row.dtype == torch.int32 and tail_blk_row.is_contiguous()
                else tail_blk_row.reshape(-1).to(torch.int32).contiguous()
            )
            t_ss, t_st, t_sh = kv_bf16.stride(0), 2 * Hk * D, D
            max_tbt_idx = min(max(0, k_tail - 1), max(0, tbr.numel() - 1))
            n_tail_blks = int(kv_bf16.shape[0])
        else:
            kv_bf16, tbr = q_rot, bt
            t_ss = t_st = t_sh = 0
            max_tbt_idx = 0
            n_tail_blks = 0
        adc_p = (
            _prepare_anchor_dc_slab_readonly(anchor_dc_slab)
            if (has_anchor_dc and anchor_dc_slab is not None)
            else q_rot
        )
        num_adc_blks = int(adc_p.shape[0]) if has_anchor_dc else 0
        db_ab_p = (
            _prepare_dual_band_q_ab(query, dual_band_carrier, scale)
            if db_active
            else None
        )
        has_dual_band_p = db_ab_p is not None
        if has_dual_band_p and db_ab_p is not None:
            db_a_p, db_b_p, db_w_p = db_ab_p
            stride_dbq, stride_dbh = db_a_p.stride(0), db_a_p.stride(1)
        else:
            db_a_p = db_b_p = db_w_p = q_rot
            stride_dbq = stride_dbh = 0
        s_ptr = (
            sinks
            if (
                sinks is not None
                and sinks.device == query.device
                and sinks.dtype == torch.float32
                and sinks.is_contiguous()
            )
            else (
                sinks.to(device=query.device, dtype=torch.float32).contiguous()
                if sinks is not None
                else out_rot
            )
        )
        sm_maj = _get_sm_major(query.device)
        smem_optin = _get_smem_optin_bytes(query.device)
        is_xpu = getattr(query, "is_xpu", False)
        tile_t = min(
            sub_blk,
            32 if (D <= 256 or (not is_xpu and smem_optin >= 163840)) else 16,
        )
        hoist_dc = (tile_t < sub_blk) and (not has_anchor_dc)
        if D <= 128 and (not is_xpu) and smem_optin >= 163840:
            m_blk = 64
        elif D <= 256 or ((not is_xpu) and smem_optin >= 163840):
            m_blk = 32
        else:
            m_blk = 16
        max_g_pack = min(num_kv_groups, max(1, m_blk // 8))
        g_pack = 1 << (max_g_pack.bit_length() - 1) if max_g_pack >= 1 else 1
        q_tile = max(1, m_blk // g_pack)
        num_g_tiles = (num_kv_groups + g_pack - 1) // g_pack
        n_stages = (
            1
            if (
                (not is_xpu)
                and (
                    (0 < sm_maj < 8)
                    or _is_rocm_hip()
                    or (
                        D >= 512
                        and (preset.k_bits == 2 or preset.v_bits == 2)
                        and smem_optin < 163840
                    )
                )
            )
            else (2 if (is_xpu or smem_optin < 163840 or D >= 256) else 3)
        )
        grid = ((q_len + q_tile - 1) // q_tile, Hk, num_g_tiles)
        with _device_ctx(query.device):
            _manifold_compressed_prefill_kernel[grid](
                q_rot,
                k_cur_rot,
                v_cur_rot,
                kv_sub4d,
                bt,
                cb_k,
                cb_v,
                sk_p,
                sv_p,
                b2s_p,
                kv_bf16,
                tbr,
                adc_p,
                db_a_p,
                db_b_p,
                db_w_p,
                s_ptr,
                out_rot,
                scale,
                int(pos_offset),
                int(q_len),
                int(cached_len),
                int(q_start_pos),
                int(cur_kv_len),
                b2s_len,
                n_sink_slots,
                int(bt.numel()),
                n_tail_blks,
                int(kv_cache.shape[0]),
                num_adc_blks,
                int(sw),
                int(toks_per_blk),
                int(Hk),
                int(max_tbt_idx),
                q_rot.stride(0),
                q_rot.stride(1),
                k_cur_rot.stride(0),
                k_cur_rot.stride(1),
                v_cur_rot.stride(0),
                v_cur_rot.stride(1),
                kv_sub4d.stride(0),
                kv_sub4d.stride(1),
                kv_sub4d.stride(2),
                sk_p.stride(0) if has_exact_sinks else 0,
                sk_p.stride(1) if has_exact_sinks else 0,
                sk_p.stride(2) if has_exact_sinks else 0,
                t_ss,
                t_st,
                t_sh,
                adc_p.stride(0) if has_anchor_dc else 0,
                adc_p.stride(1) if has_anchor_dc else 0,
                adc_p.stride(2) if has_anchor_dc else 0,
                stride_dbq,
                stride_dbh,
                out_rot.stride(0),
                out_rot.stride(1),
                NUM_KV_GROUPS=num_kv_groups,
                Q_TILE=q_tile,
                G_PACK=g_pack,
                BLOCK_SIZE=block_size,
                SUB_BLK=sub_blk,
                HEAD_DIM=D,
                K_BITS=preset.k_bits,
                V_BITS=preset.v_bits,
                HAS_SW=(sw > 0),
                TILE_T=tile_t,
                HAS_EXACT_SINKS=has_exact_sinks,
                HAS_ATTN_SINKS=sinks is not None,
                HAS_EXACT_TAIL=has_tail,
                IS_S4D_K=preset.is_s4d_k,
                IS_S4D_V=preset.is_s4d_v,
                TAIL_SUB_BLK_C=tail_sub_blk,
                HAS_ANCHOR_DC=has_anchor_dc,
                ANCHOR_MACRO_MASK=max(0, eff_macro - 1),
                HAS_DUAL_BAND=has_dual_band_p,
                HOIST_DC=hoist_dc,
                **_triton_launch_extra(
                    query.device,
                    num_warps=4,
                    num_stages=n_stages,
                    block_m=q_tile * g_pack,
                    head_dim=D,
                    uses_dot=True,
                ),
            )
        if absorbed_rv:
            return out_rot
        R_vT_cur = _cast_r_t(R_mat, query.device, cur_rot_dt)
        if D >= 128 and q_len > 512:
            out_unrot = torch.empty((q_len, Hq, D), device=query.device, dtype=query.dtype)
            for qs in range(0, q_len, 512):
                qe = min(qs + 512, q_len)
                if query.dtype == cur_rot_dt:
                    torch.matmul(out_rot[qs:qe], R_vT_cur, out=out_unrot[qs:qe])
                else:
                    out_unrot[qs:qe] = torch.matmul(out_rot[qs:qe], R_vT_cur).to(query.dtype)
            return out_unrot
        res_u = torch.matmul(out_rot, R_vT_cur)
        return res_u if res_u.dtype == query.dtype else res_u.to(query.dtype)

    # Exact PyTorch bounded-slab online-softmax fallback for CPU / unsupported shapes
    eff_sk = exact_sink_k
    eff_sv = exact_sink_v
    eff_b2s = blk_to_sink
    q_rot = torch.matmul(query.float(), R_q)
    return _pytorch_chunked_causal_attention(
        query=query,
        q_rot=q_rot,
        kv_cache=kv_cache,
        block_table_row=block_table_row,
        kv_len=kv_len,
        R_mat=R_mat,
        preset=preset,
        scale=scale,
        cached_len=cached_len,
        k_cur_rot=k_cur_rot,
        v_cur_rot=v_cur_rot,
        sw=sw,
        sinks=sinks,
        eff_sk=eff_sk,
        eff_sv=eff_sv,
        eff_b2s=eff_b2s,
        tail_blk_row=tail_blk_row,
        tail_kv_buf=tail_kv_buf,
        tail_sub_blk=tail_sub_blk,
        tail_ring_pages=1,
        anchor_dc_slab=anchor_dc_slab,
        anchor_macro_period=eff_macro,
        dual_band_carrier=dual_band_carrier,
        pos_offset=pos_offset,
        absorbed_rv=absorbed_rv,
    )


def manifold_update_existing_sinks(
    k_rot: torch.Tensor,
    v_rot: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    blk_to_sink: torch.Tensor | None,
    sink_k: torch.Tensor | None,
    sink_v: torch.Tensor | None,
    *,
    q_len: int = 1,
    block_size: int = 64,
) -> None:
    """Drift-free GPU/CPU update of existing exact BF16 sink slots for `pos < 4`.

    When `slot >= 0`, `seq_len > 0`, `pos = seq_len - q_len + q_idx < NUM_EXACT_SINKS`,
    and `s_slot = blk_to_sink[block_table[req_idx, 0]] >= 0`, overwrites
    `sink_k[s_slot, pos]` and `sink_v[s_slot, pos]` with sanitized `(k_rot, v_rot)`.
    Never mutates `blk_to_sink`, keeping Python `sink_map` coherent across CG replays.
    """
    if (
        blk_to_sink is None
        or sink_k is None
        or sink_v is None
        or k_rot.numel() == 0
        or block_table.numel() == 0
        or block_table.shape[1] == 0
        or seq_lens.numel() == 0
    ):
        return
    if k_rot.ndim == 4:
        B_k, ql_k, Hk, D = k_rot.shape
        k_flat = k_rot.reshape(B_k * ql_k, Hk, D).contiguous()
        v_flat = v_rot.reshape(B_k * ql_k, Hk, D).contiguous()
        eff_q = int(ql_k)
    else:
        k_flat = k_rot if k_rot.is_contiguous() else k_rot.contiguous()
        v_flat = v_rot if v_rot.is_contiguous() else v_rot.contiguous()
        Hk, D = k_flat.shape[1], k_flat.shape[2]
        eff_q = max(1, int(q_len))
    sm_flat = slot_mapping.reshape(-1)
    N_tok = int(min(k_flat.shape[0], sm_flat.shape[0]))
    if N_tok <= 0:
        return
    num_reqs = int(min(seq_lens.shape[0], block_table.shape[0]))
    if num_reqs <= 0:
        return
    sm = (
        sm_flat[:N_tok]
        if sm_flat.dtype == torch.int64 and sm_flat.is_contiguous()
        else sm_flat[:N_tok].to(torch.int64).contiguous()
    )
    bt = (
        block_table[:num_reqs]
        if block_table.dtype == torch.int32 and block_table.is_contiguous()
        else block_table[:num_reqs].to(torch.int32).contiguous()
    )
    sl = (
        seq_lens[:num_reqs]
        if seq_lens.dtype == torch.int32 and seq_lens.is_contiguous()
        else seq_lens[:num_reqs].to(torch.int32).contiguous()
    )
    b2s = (
        blk_to_sink
        if blk_to_sink.dtype == torch.int32 and blk_to_sink.is_contiguous()
        else blk_to_sink.to(torch.int32).contiguous()
    )
    on_gpu = k_flat.is_cuda or getattr(k_flat, "is_xpu", False)
    if HAVE_TRITON and on_gpu and (D & (D - 1)) == 0:
        sk_p, sv_p, need_copyback = _prepare_sink_buffers_inplace(sink_k, sink_v)
        with _device_ctx(k_flat.device):
            _manifold_update_existing_sinks_kernel[(N_tok, Hk)](
                k_flat,
                v_flat,
                sm,
                bt,
                sl,
                b2s,
                sk_p,
                sv_p,
                num_reqs,
                int(bt.shape[1]),
                int(b2s.numel()),
                int(sk_p.shape[0]),
                k_flat.stride(0),
                k_flat.stride(1),
                v_flat.stride(0),
                v_flat.stride(1),
                bt.stride(0),
                sk_p.stride(0),
                sk_p.stride(1),
                sk_p.stride(2),
                Q_LEN=eff_q,
                HEAD_DIM=D,
                **_triton_launch_extra(
                    k_flat.device,
                    num_warps=2 if D <= 128 else 4,
                    head_dim=D,
                    uses_dot=False,
                ),
            )
        if need_copyback:
            sink_k.copy_(sk_p)
            sink_v.copy_(sv_p)
        return

    # Pure PyTorch CPU / fallback path
    b2s_len = int(b2s.numel())
    n_slots = int(sink_k.shape[0])
    for n_i in range(N_tok):
        if int(sm[n_i].item()) < 0:
            continue
        req_idx = n_i // eff_q
        if req_idx >= num_reqs:
            break
        q_idx = n_i - req_idx * eff_q
        sl_r = int(sl[req_idx].item())
        if sl_r <= 0:
            continue
        pos = sl_r - eff_q + q_idx
        if pos < 0 or pos >= NUM_EXACT_SINKS:
            continue
        blk0 = int(bt[req_idx, 0].item())
        if blk0 < 0 or blk0 >= b2s_len:
            continue
        s_slot = int(b2s[blk0].item())
        if s_slot < 0 or s_slot >= n_slots:
            continue
        kv_f = torch.nan_to_num(k_flat[n_i].float(), nan=0.0, posinf=0.0, neginf=0.0)
        vv_f = torch.nan_to_num(v_flat[n_i].float(), nan=0.0, posinf=0.0, neginf=0.0)
        if sink_k.dtype == torch.float16:
            kv_f = kv_f.clamp(-65504.0, 65504.0)
        if sink_v.dtype == torch.float16:
            vv_f = vv_f.clamp(-65504.0, 65504.0)
        sink_k[s_slot, pos].copy_(kv_f.to(sink_k.dtype))
        sink_v[s_slot, pos].copy_(vv_f.to(sink_v.dtype))
        if pos == 0:
            for st_z in range(max(1, sl_r), NUM_EXACT_SINKS):
                sink_k[s_slot, st_z].zero_()
                sink_v[s_slot, st_z].zero_()


def _is_anchor_dc_slab_inner_contiguous(anchor_dc_slab: torch.Tensor) -> bool:
    """Return True iff `anchor_dc_slab` is 4D `(num_blocks, Hk, 2, D)` with contiguous
    inner 3 dims `(Hk, 2, D)` and non-negative `dim=0` stride (supports strided per-block
    aliasing into vLLM V1 `L>=2` / `BLNHC` / `LBNHC` `page_size_padded` views, #398 #1)."""
    if anchor_dc_slab.ndim != 4:
        return False
    _, hk, two, d = anchor_dc_slab.shape
    if two != 2 or hk <= 0 or d <= 0:
        return False
    s0, s1, s2, s3 = anchor_dc_slab.stride()
    return (
        s0 >= 0
        and (d == 1 or s3 == 1)
        and s2 == d
        and (hk == 1 or s1 == 2 * d)
    )


def _validate_anchor_dc_slab_inplace(anchor_dc_slab: torch.Tensor) -> None:
    """Validate 4D `(num_blocks, Hk, 2, D)` `anchor_dc_slab` for in-place P=16 DC updates.

    Accepts any `dim=0` stride `>= Hk * 2 * D` (non-overlapping rows, zero-copy aliased
    into per-block `page_size_padded` padding) while requiring contiguous inner 3 dims.
    """
    if not _is_anchor_dc_slab_inner_contiguous(anchor_dc_slab):
        raise ValueError(
            "anchor_dc_slab must be 4D (num_blocks, Hk, 2, D) with contiguous inner 3 dims "
            f"(Hk, 2, D) for in-place P=16 anchor DC updates, got shape={tuple(anchor_dc_slab.shape)} "
            f"stride={tuple(anchor_dc_slab.stride())}"
        )
    nb, hk, _, d = anchor_dc_slab.shape
    if nb > 1 and anchor_dc_slab.stride(0) < hk * 2 * d:
        raise ValueError(
            f"anchor_dc_slab dim=0 stride ({anchor_dc_slab.stride(0)}) must be >= Hk*2*D "
            f"({hk * 2 * d}) for non-overlapping in-place P=16 anchor DC updates"
        )


def _prepare_anchor_dc_slab_readonly(anchor_dc_slab: torch.Tensor) -> torch.Tensor:
    """Return `anchor_dc_slab` zero-copy when its inner 3 dims `(Hk, 2, D)` are contiguous
    (preserving strided `dim=0` vLLM V1 views without allocating a contiguous copy); fall
    back to `.contiguous()` only when inner dims are non-contiguous."""
    if _is_anchor_dc_slab_inner_contiguous(anchor_dc_slab):
        return anchor_dc_slab
    return anchor_dc_slab.contiguous()


def _anchor_finalize_dc_cpu(
    kv_sub4d: torch.Tensor,
    phys_blk: int,
    head_dim: int,
    page_size: int,
    preset: ManifoldPreset,
    anchor_dc_slab: torch.Tensor,
    *,
    skip4: bool = False,
    src_phys_blk: int | None = None,
    src_phys_anc: int | None = None,
    check_zero_dst: bool = True,
) -> None:
    """CPU/fallback helper: compute `(k_mu, v_mu)` from a completed anchor/predecessor page.

    When `check_zero_dst=True` (default), NEVER overwrites heads whose `anchor_dc_slab[phys_blk]`
    is already non-zero. Supports fresh causal predecessor refresh (`src_phys_blk`,
    `src_phys_anc`, `check_zero_dst=False`) and OLS V de-shrinkage.
    """
    spb = phys_blk if src_phys_blk is None else int(src_phys_blk)
    if (
        phys_blk < 0
        or phys_blk >= anchor_dc_slab.shape[0]
        or spb < 0
        or spb >= kv_sub4d.shape[0]
    ):
        return
    cur_adc = anchor_dc_slab[phys_blk]  # [Hk, 2, D]
    if check_zero_dst:
        zero_heads = (cur_adc == 0.0).all(dim=(1, 2))  # [Hk]
        if not bool(zero_heads.any()):
            return
    else:
        zero_heads = torch.ones((kv_sub4d.shape[2],), device=kv_sub4d.device, dtype=torch.bool)
    Hk = kv_sub4d.shape[2]
    layout = anchor_page_layout(head_dim, preset, page_size=page_size)
    kp, vp = (head_dim * preset.k_bits) // 8, (head_dim * preset.v_bits) // 8
    raw = kv_sub4d[spb, 0]  # [Hk, sub_bytes]
    k_raw = raw[:, layout["k_codes"][0] : layout["k_codes"][1]].reshape(Hk, page_size, kp)
    v_raw = raw[:, layout["v_codes"][0] : layout["v_codes"][1]].reshape(Hk, page_size, vp)
    if preset.is_s4d_k:
        k_q = s4d_decode_4d(k_raw)
    else:
        cb_k = get_lloyd_max_codebook(preset.k_bits, kv_sub4d.device)[0]
        k_q = cb_k[unpack_bits(k_raw, preset.k_bits, head_dim)]
    if preset.is_s4d_v:
        v_q = s4d_decode_4d(v_raw)
    else:
        cb_v = get_lloyd_max_codebook(preset.v_bits, kv_sub4d.device)[0]
        v_q = cb_v[unpack_bits(v_raw, preset.v_bits, head_dim)]
    k_sc, g_k = unpack_scale_gate_u16(
        raw[:, layout["k_sc"][0] : layout["k_sc"][1]]
        .contiguous()
        .view(torch.uint16)
        .reshape(Hk, page_size)
    )
    v_sc, g_v = unpack_scale_gate_u16(
        raw[:, layout["v_sc"][0] : layout["v_sc"][1]]
        .contiguous()
        .view(torch.uint16)
        .reshape(Hk, page_size)
    )
    v_ols_inv = _v_ols_deshrink_factor(
        preset.v_bits, preset.is_s4d_v, preset.v_use_proj_exact
    )
    k_vals = k_q * k_sc.unsqueeze(-1)  # [Hk, P, D]
    v_vals = v_q * (v_sc * v_ols_inv).unsqueeze(-1)
    if src_phys_anc is not None and 0 <= int(src_phys_anc) < anchor_dc_slab.shape[0]:
        src_kmu = torch.nan_to_num(
            anchor_dc_slab[int(src_phys_anc), :, 0, :].float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        src_vmu = torch.nan_to_num(
            anchor_dc_slab[int(src_phys_anc), :, 1, :].float(), nan=0.0, posinf=0.0, neginf=0.0
        )
        k_vals = k_vals + torch.where(g_k.unsqueeze(-1) > 0.0, src_kmu.unsqueeze(1), 0.0)
        v_vals = v_vals + torch.where(g_v.unsqueeze(-1) > 0.0, src_vmu.unsqueeze(1), 0.0)
    if skip4 and page_size > NUM_EXACT_SINKS:
        kv_use = k_vals[:, NUM_EXACT_SINKS:, :]
        vv_use = v_vals[:, NUM_EXACT_SINKS:, :]
    else:
        kv_use = k_vals
        vv_use = v_vals
    kn_u = kv_use.square().sum(dim=-1).sqrt()
    fk_u = torch.isfinite(kn_u)
    kn_med = torch.nanmedian(kn_u.masked_fill(~fk_u, float("nan")), dim=1, keepdim=True).values
    kn_med = torch.where(torch.isfinite(kn_med), kn_med, torch.ones_like(kn_med)).clamp_min(1e-6)
    in_km = (fk_u & (kn_u <= 3.0 * kn_med)).unsqueeze(-1)
    in_k_eff = torch.where(in_km.any(dim=1, keepdim=True), in_km, fk_u.unsqueeze(-1))
    k_mu = torch.where(in_k_eff, kv_use, 0.0).sum(dim=1) / in_k_eff.float().sum(dim=1).clamp_min(1.0)
    vn_u = vv_use.square().sum(dim=-1).sqrt()
    fv_u = torch.isfinite(vn_u)
    vn_med = torch.nanmedian(vn_u.masked_fill(~fv_u, float("nan")), dim=1, keepdim=True).values
    vn_med = torch.where(torch.isfinite(vn_med), vn_med, torch.ones_like(vn_med)).clamp_min(1e-6)
    in_vm = (fv_u & (vn_u <= 3.0 * vn_med)).unsqueeze(-1)
    in_v_eff = torch.where(in_vm.any(dim=1, keepdim=True), in_vm, fv_u.unsqueeze(-1))
    v_mu = torch.where(in_v_eff, vv_use, 0.0).sum(dim=1) / in_v_eff.float().sum(dim=1).clamp_min(1.0)
    if (not check_zero_dst) and (
        src_phys_anc is not None and 0 <= int(src_phys_anc) < anchor_dc_slab.shape[0]
    ):
        src_k_sq = src_kmu.square().sum(dim=-1, keepdim=True)
        diff_k_sq = (k_mu - src_kmu).square().sum(dim=-1, keepdim=True)
        k_mu = torch.where((src_k_sq <= 1e-12) | (diff_k_sq > 0.0625 * src_k_sq), k_mu, src_kmu)
        src_v_sq = src_vmu.square().sum(dim=-1, keepdim=True)
        diff_v_sq = (v_mu - src_vmu).square().sum(dim=-1, keepdim=True)
        v_mu = torch.where((src_v_sq <= 1e-12) | (diff_v_sq > 0.0625 * src_v_sq), v_mu, src_vmu)
    k_mu_c = (
        torch.nan_to_num(k_mu, nan=0.0, posinf=65504.0, neginf=-65504.0)
        .clamp(-65504.0, 65504.0)
        .to(anchor_dc_slab.dtype)
    )
    v_mu_c = (
        torch.nan_to_num(v_mu, nan=0.0, posinf=65504.0, neginf=-65504.0)
        .clamp(-65504.0, 65504.0)
        .to(anchor_dc_slab.dtype)
    )
    if bool(zero_heads.all()):
        anchor_dc_slab[phys_blk, :, 0, :].copy_(k_mu_c)
        anchor_dc_slab[phys_blk, :, 1, :].copy_(v_mu_c)
    else:
        zh = zero_heads.unsqueeze(-1)
        anchor_dc_slab[phys_blk, :, 0, :].copy_(
            torch.where(zh, k_mu_c, anchor_dc_slab[phys_blk, :, 0, :])
        )
        anchor_dc_slab[phys_blk, :, 1, :].copy_(
            torch.where(zh, v_mu_c, anchor_dc_slab[phys_blk, :, 1, :])
        )


def _anchor_page_encode_rotated(
    k_rot: torch.Tensor,
    v_rot: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    start_pos: int,
    preset: ManifoldPreset,
    anchor_dc_slab: torch.Tensor,
    *,
    macro_period: int = ANCHOR_MACRO_PERIOD,
    skip_sinks_blk0: bool = True,
) -> None:
    """Encode already-rotated `[N, Hk, D]` K/V into `P=16` Causal Anchor-Pages."""
    N, Hk, D = k_rot.shape
    if N <= 0:
        return
    _validate_anchor_dc_slab_inplace(anchor_dc_slab)
    page_size = kv_cache.shape[1]
    layout = anchor_page_layout(D, preset, page_size=page_size)
    kp, vp = (D * preset.k_bits) // 8, (D * preset.v_bits) // 8
    kv_sub4d = as_planar_subblocks(kv_cache, page_size)
    k0, v0 = layout["k_codes"][0], layout["v_codes"][0]
    ksc0, vsc0 = layout["k_sc"][0], layout["v_sc"][0]
    eff_macro = max(1, int(macro_period))

    cur = 0
    while cur < N:
        abs_pos = start_pos + cur
        blk_idx = abs_pos // page_size
        off_in_page = abs_pos % page_size
        take = min(N - cur, page_size - off_in_page)
        if blk_idx >= block_table_row.shape[0]:
            break
        phys_blk = int(block_table_row[blk_idx].item())
        anc_idx = (blk_idx // eff_macro) * eff_macro
        phys_anc = int(block_table_row[anc_idx].item()) if anc_idx < block_table_row.shape[0] else -1
        if phys_blk < 0 or phys_blk >= kv_cache.shape[0]:
            cur += take
            continue
        kf = k_rot[cur : cur + take].float()
        vf = v_rot[cur : cur + take].float()

        is_anchor = (blk_idx % eff_macro) == 0
        anc_valid = 0 <= phys_anc < anchor_dc_slab.shape[0]
        skip4_here = bool(skip_sinks_blk0) and blk_idx == 0 and page_size > NUM_EXACT_SINKS
        non_sink_take = max(0, take - NUM_EXACT_SINKS) if skip4_here else take
        use_dc = False
        if is_anchor and off_in_page == 0 and (take == page_size or non_sink_take >= 4):
            if anc_valid:
                if skip4_here:
                    k_src = kf[NUM_EXACT_SINKS:]
                    v_src = vf[NUM_EXACT_SINKS:]
                else:
                    k_src = kf
                    v_src = vf
                kn_s = k_src.square().sum(dim=-1).sqrt()
                kn_med = kn_s.median(dim=0, keepdim=True).values.clamp_min(1e-6)
                in_k = (torch.isfinite(kn_s) & (kn_s <= 3.0 * kn_med)).unsqueeze(-1)
                in_k = torch.where(in_k.any(dim=0, keepdim=True), in_k, torch.ones_like(in_k))
                k_mean = torch.where(in_k, k_src, 0.0).sum(dim=0) / in_k.float().sum(dim=0).clamp_min(1.0)
                vn_s = v_src.square().sum(dim=-1).sqrt()
                vn_med = vn_s.median(dim=0, keepdim=True).values.clamp_min(1e-6)
                in_v = (torch.isfinite(vn_s) & (vn_s <= 3.0 * vn_med)).unsqueeze(-1)
                in_v = torch.where(in_v.any(dim=0, keepdim=True), in_v, torch.ones_like(in_v))
                v_mean = torch.where(in_v, v_src, 0.0).sum(dim=0) / in_v.float().sum(dim=0).clamp_min(1.0)
                k_mu = (
                    torch.nan_to_num(k_mean, nan=0.0, posinf=65504.0, neginf=-65504.0)
                    .clamp(-65504.0, 65504.0)
                    .to(torch.float16)
                )
                v_mu = (
                    torch.nan_to_num(v_mean, nan=0.0, posinf=65504.0, neginf=-65504.0)
                    .clamp(-65504.0, 65504.0)
                    .to(torch.float16)
                )
                anchor_dc_slab[phys_anc, :, 0, :].copy_(k_mu)
                anchor_dc_slab[phys_anc, :, 1, :].copy_(v_mu)
                use_dc = True
        elif is_anchor and off_in_page == 0:
            # Partial anchor start with < 4 non-sink tokens: carry forward from previous
            # anchor page if blk_idx >= eff_macro; otherwise zero slab (blk0 <= 4 toks).
            if blk_idx >= eff_macro and (blk_idx - eff_macro) < block_table_row.shape[0]:
                prev_phys_anc = int(block_table_row[blk_idx - eff_macro].item())
                if anc_valid and 0 <= prev_phys_anc < anchor_dc_slab.shape[0]:
                    if prev_phys_anc != phys_anc:
                        anchor_dc_slab[phys_anc].copy_(anchor_dc_slab[prev_phys_anc])
                    use_dc = True
                else:
                    if anc_valid:
                        anchor_dc_slab[phys_anc].zero_()
                    use_dc = False
            else:
                if anc_valid:
                    anchor_dc_slab[phys_anc].zero_()
                use_dc = False
        elif is_anchor:
            # Chunked continuation (off_in_page > 0): anchor_dc_slab[phys_anc] is already
            # populated (or all-zero if blk0 <= 4, in which case gate=0 naturally).
            use_dc = anc_valid
        else:
            use_dc = anc_valid

        if use_dc:
            k_mu_f = anchor_dc_slab[phys_anc, :, 0, :].float()
            v_mu_f = anchor_dc_slab[phys_anc, :, 1, :].float()
            kd = kf - k_mu_f.unsqueeze(0)
            vd = vf - v_mu_f.unsqueeze(0)
            gk = (kd.square().sum(dim=-1) < kf.square().sum(dim=-1)).to(torch.uint8)
            gv = (vd.square().sum(dim=-1) < vf.square().sum(dim=-1)).to(torch.uint8)
            k_res = torch.where(gk.unsqueeze(-1).bool(), kd, kf)
            v_res = torch.where(gv.unsqueeze(-1).bool(), vd, vf)
        else:
            gk = torch.zeros((take, Hk), device=k_rot.device, dtype=torch.uint8)
            gv = torch.zeros((take, Hk), device=k_rot.device, dtype=torch.uint8)
            k_res = kf
            v_res = vf
        k_codes, k_sc_b = _quantize_rotated_tensor_cpu(
            k_res, preset.k_bits, preset, gate=gk, is_value=False
        )
        v_codes, v_sc_b = _quantize_rotated_tensor_cpu(
            v_res, preset.v_bits, preset, gate=gv, is_value=True
        )
        ot_s = off_in_page
        ot_e = off_in_page + take
        kv_sub4d[phys_blk, 0, :, k0 + ot_s * kp : k0 + ot_e * kp] = (
            k_codes.transpose(0, 1).reshape(Hk, take * kp)
        )
        kv_sub4d[phys_blk, 0, :, v0 + ot_s * vp : v0 + ot_e * vp] = (
            v_codes.transpose(0, 1).reshape(Hk, take * vp)
        )
        kv_sub4d[phys_blk, 0, :, ksc0 + ot_s * 2 : ksc0 + ot_e * 2] = (
            k_sc_b.transpose(0, 1).reshape(Hk, take * 2)
        )
        kv_sub4d[phys_blk, 0, :, vsc0 + ot_s * 2 : vsc0 + ot_e * 2] = (
            v_sc_b.transpose(0, 1).reshape(Hk, take * 2)
        )
        # If an all-zero-DC chunked anchor page just reached its final token, finalize its DC
        # (_anchor_finalize_dc_cpu guards max_abs == 0.0 so non-zero DC is never clobbered!).
        if is_anchor and off_in_page > 0 and (off_in_page + take) == page_size and anc_valid:
            _anchor_finalize_dc_cpu(
                kv_sub4d,
                phys_blk,
                D,
                page_size,
                preset,
                anchor_dc_slab,
                skip4=(skip_sinks_blk0 and blk_idx == 0),
            )
        cur += take


def manifold_anchor_page_store_batch(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    phys_ancs: torch.Tensor | None,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    anchor_dc_slab: torch.Tensor,
    *,
    R_k_mat: torch.Tensor | None = None,
    dual_band_carrier: object | None = None,
    positions: torch.Tensor | None = None,
    absorbed_rv: bool = False,
    block_table: torch.Tensor | None = None,
    seq_lens: torch.Tensor | None = None,
    q_len: int = 1,
    macro_period: int | None = None,
    skip_sinks_blk0: bool = True,
    blk_to_sink: torch.Tensor | None = None,
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
    is_swa: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused zero-host-sync GPU batch store for `P=16` Causal Anchor-Page decode &
    speculative verify (`1 <= q_len <= 16`).

    Race-free, CUDA/XPU-graph safe, spec-rejection safe:
      - `q_len == 1`: single fused launch (fresh causal predecessor DC + inline sinks + finalize_dc).
      - `2 <= q_len <= 16`: `store(ANCHOR_ONLY)` -> `finalize_dc` (all-zero guard) -> `store(FOLLOWER_ONLY)`.
    """
    N_raw, Hk, D = key.shape
    N = min(int(N_raw), int(slot_mapping.shape[0]))
    if N <= 0:
        return key[:0], value[:0]
    if N < N_raw:
        key = key[:N]
        value = value[:N]
        if positions is not None:
            positions = positions[..., :N]
    _validate_anchor_dc_slab_inplace(anchor_dc_slab)
    num_blocks, page_size, _, _ = kv_cache.shape
    eff_macro = (
        max(1, int(macro_period))
        if macro_period is not None
        else (1 if is_swa else ANCHOR_MACRO_PERIOD)
    )
    eff_q = max(1, int(q_len))
    work_dtype = (
        key.dtype if key.dtype in (torch.float16, torch.bfloat16) else torch.float32
    )
    key_eff = (
        _strip_dual_band_keys(key, positions, dual_band_carrier)
        if (_is_dual_band_active(dual_band_carrier) and positions is not None)
        else key
    )
    R_k_eff = R_k_mat if R_k_mat is not None else R_mat
    k_rot, v_rot = _rotate_kv_pair(
        key_eff,
        value,
        R_k_eff,
        R_mat,
        work_dtype,
        absorbed_rv=absorbed_rv,
        sanitize_v=(not absorbed_rv),
    )
    if k_rot.stride(-1) != 1:
        k_rot = k_rot.contiguous()
    if v_rot.stride(-1) != 1:
        v_rot = v_rot.contiguous()
    sm_sl = slot_mapping[:N]
    sm = (
        sm_sl
        if sm_sl.dtype == torch.int64 and sm_sl.is_contiguous()
        else sm_sl.to(torch.int64).contiguous()
    )
    kv_sub4d = as_planar_subblocks(kv_cache, page_size)
    on_gpu = key.is_cuda or getattr(key, "is_xpu", False)
    use_pa = (block_table is None) or (seq_lens is None)
    n_grid = N
    v_ols_inv = _v_ols_deshrink_factor(
        preset.v_bits, preset.is_s4d_v, preset.v_use_proj_exact
    )
    if HAVE_TRITON and on_gpu and (D & (D - 1)) == 0 and (page_size & (page_size - 1)) == 0:
        cb_k, thr_k = _get_encode_cb_thr(preset.k_bits, preset.is_s4d_k, key.device)
        cb_v, thr_v = _get_encode_cb_thr(preset.v_bits, preset.is_s4d_v, key.device)
        cb_k_u = _get_unpack_cb_f32_side(preset.k_bits, preset.is_s4d_k, key.device)
        cb_v_u = _get_unpack_cb_f32_side(preset.v_bits, preset.is_s4d_v, key.device)
        sm_maj = _get_sm_major(key.device)
        n_stages = 1 if ((0 < sm_maj < 8) or _is_rocm_hip()) else 2
        n_warps = 2 if D <= 128 else 4
        anc_store_extra = _triton_launch_extra(
            key.device, num_stages=n_stages, num_warps=n_warps, head_dim=D, uses_dot=False
        )
        anc_fin_extra = _triton_launch_extra(
            key.device, num_warps=n_warps, head_dim=D, uses_dot=False
        )
        if use_pa:
            if phys_ancs is None:
                pa_p = torch.full(
                    (n_grid,), -1, device=key.device, dtype=torch.int64
                )
            else:
                pa_p = (
                    phys_ancs
                    if phys_ancs.dtype == torch.int64 and phys_ancs.is_contiguous()
                    else phys_ancs.to(torch.int64).contiguous()
                )
                n_grid = min(n_grid, int(pa_p.shape[0]))
            bt_p, sl_p = pa_p, pa_p
            bt_stride0, max_bt_cols = 1, 1
            with _device_ctx(key.device):
                _manifold_anchor_store_planar_kernel[(n_grid, Hk)](
                    k_rot,
                    v_rot,
                    kv_sub4d,
                    sm,
                    bt_p,
                    sl_p,
                    pa_p,
                    anchor_dc_slab,
                    cb_k,
                    thr_k,
                    cb_v,
                    thr_v,
                    pa_p,
                    k_rot,
                    v_rot,
                    cb_k_u,
                    cb_v_u,
                    int(num_blocks),
                    int(anchor_dc_slab.shape[0]),
                    max_bt_cols,
                    n_grid,
                    0,
                    0,
                    k_rot.stride(0),
                    k_rot.stride(1),
                    v_rot.stride(0),
                    v_rot.stride(1),
                    kv_sub4d.stride(0),
                    kv_sub4d.stride(1),
                    kv_sub4d.stride(2),
                    bt_stride0,
                    anchor_dc_slab.stride(0),
                    anchor_dc_slab.stride(1),
                    anchor_dc_slab.stride(2),
                    0,
                    0,
                    0,
                    BLOCK_SIZE=page_size,
                    HEAD_DIM=D,
                    K_BITS=preset.k_bits,
                    V_BITS=preset.v_bits,
                    V_USE_PROJ_EXACT=preset.v_use_proj_exact,
                    IS_S4D_K=preset.is_s4d_k,
                    IS_S4D_V=preset.is_s4d_v,
                    Q_LEN=eff_q,
                    ANCHOR_MACRO_MASK=max(0, eff_macro - 1),
                    USE_PHYS_ANCS=True,
                    ANCHOR_MODE=0,
                    IS_SWA=bool(is_swa),
                    HAS_EXACT_SINKS=False,
                    FUSE_FINALIZE_DC=False,
                    SKIP_SINKS_BLK0=bool(skip_sinks_blk0),
                    FRESH_CAUSAL_DC=False,
                    V_OLS_INV=v_ols_inv,
                    **anc_store_extra,
                )
            return k_rot, v_rot

        assert block_table is not None and seq_lens is not None
        bt_p = (
            block_table
            if block_table.dtype == torch.int32 and block_table.is_contiguous()
            else block_table.to(torch.int32).contiguous()
        )
        sl_p = (
            seq_lens
            if seq_lens.dtype == torch.int32 and seq_lens.is_contiguous()
            else seq_lens.to(torch.int32).contiguous()
        )
        pa_p = sl_p
        bt_stride0 = bt_p.stride(0)
        max_bt_cols = int(bt_p.shape[1])
        num_reqs = int(sl_p.shape[0])
        has_exact_sinks = (
            blk_to_sink is not None and sink_k is not None and sink_v is not None
        )
        need_sink_copyback = False
        if has_exact_sinks:
            assert blk_to_sink is not None and sink_k is not None and sink_v is not None
            b2s_p = (
                blk_to_sink
                if blk_to_sink.dtype == torch.int32 and blk_to_sink.is_contiguous()
                else blk_to_sink.to(torch.int32).contiguous()
            )
            sk_p, sv_p, need_sink_copyback = _prepare_sink_buffers_inplace(sink_k, sink_v)
            b2s_len, n_sink_slots = int(b2s_p.numel()), int(sk_p.shape[0])
            sk_s0, sk_s1, sk_s2 = sk_p.stride(0), sk_p.stride(1), sk_p.stride(2)
        else:
            b2s_p, sk_p, sv_p = sl_p, k_rot, v_rot
            b2s_len = n_sink_slots = sk_s0 = sk_s1 = sk_s2 = 0

        def _launch_anc_store(
            anchor_mode: int,
            q_len_c: int,
            with_sinks: bool,
            *,
            fuse_fin: bool = False,
            fresh_dc: bool = False,
        ) -> None:
            with _device_ctx(key.device):
                _manifold_anchor_store_planar_kernel[(n_grid, Hk)](
                    k_rot,
                    v_rot,
                    kv_sub4d,
                    sm,
                    bt_p,
                    sl_p,
                    pa_p,
                    anchor_dc_slab,
                    cb_k,
                    thr_k,
                    cb_v,
                    thr_v,
                    b2s_p,
                    sk_p,
                    sv_p,
                    cb_k_u,
                    cb_v_u,
                    int(num_blocks),
                    int(anchor_dc_slab.shape[0]),
                    max_bt_cols,
                    num_reqs,
                    b2s_len if with_sinks else 0,
                    n_sink_slots if with_sinks else 0,
                    k_rot.stride(0),
                    k_rot.stride(1),
                    v_rot.stride(0),
                    v_rot.stride(1),
                    kv_sub4d.stride(0),
                    kv_sub4d.stride(1),
                    kv_sub4d.stride(2),
                    bt_stride0,
                    anchor_dc_slab.stride(0),
                    anchor_dc_slab.stride(1),
                    anchor_dc_slab.stride(2),
                    sk_s0 if with_sinks else 0,
                    sk_s1 if with_sinks else 0,
                    sk_s2 if with_sinks else 0,
                    BLOCK_SIZE=page_size,
                    HEAD_DIM=D,
                    K_BITS=preset.k_bits,
                    V_BITS=preset.v_bits,
                    V_USE_PROJ_EXACT=preset.v_use_proj_exact,
                    IS_S4D_K=preset.is_s4d_k,
                    IS_S4D_V=preset.is_s4d_v,
                    Q_LEN=q_len_c,
                    ANCHOR_MACRO_MASK=max(0, eff_macro - 1),
                    USE_PHYS_ANCS=False,
                    ANCHOR_MODE=anchor_mode,
                    IS_SWA=bool(is_swa),
                    HAS_EXACT_SINKS=with_sinks,
                    FUSE_FINALIZE_DC=fuse_fin,
                    SKIP_SINKS_BLK0=bool(skip_sinks_blk0),
                    FRESH_CAUSAL_DC=fresh_dc,
                    V_OLS_INV=v_ols_inv,
                    **anc_store_extra,
                )

        if eff_q == 1:
            # Single fused launch: fresh causal predecessor DC + inline exact sinks + finalize_dc
            _launch_anc_store(1, 1, has_exact_sinks, fuse_fin=True, fresh_dc=True)
        else:
            # 3-phase race-free verify: ANCHOR_ONLY -> finalize_dc (all-zero guard) -> FOLLOWER_ONLY
            _launch_anc_store(2, eff_q, has_exact_sinks)
            with _device_ctx(key.device):
                _manifold_anchor_finalize_dc_kernel[(n_grid, Hk)](
                    kv_sub4d,
                    sm,
                    sl_p,
                    sl_p,
                    sl_p,
                    anchor_dc_slab,
                    cb_k_u,
                    cb_v_u,
                    int(num_blocks),
                    int(anchor_dc_slab.shape[0]),
                    num_reqs,
                    kv_sub4d.stride(0),
                    kv_sub4d.stride(2),
                    anchor_dc_slab.stride(0),
                    anchor_dc_slab.stride(1),
                    anchor_dc_slab.stride(2),
                    BLOCK_SIZE=page_size,
                    HEAD_DIM=D,
                    K_BITS=preset.k_bits,
                    V_BITS=preset.v_bits,
                    IS_S4D_K=preset.is_s4d_k,
                    IS_S4D_V=preset.is_s4d_v,
                    Q_LEN=eff_q,
                    ANCHOR_MACRO_MASK=max(0, eff_macro - 1),
                    SKIP_SINKS_BLK0=bool(skip_sinks_blk0),
                    USE_PHYS_LIST=False,
                    V_OLS_INV=v_ols_inv,
                    **anc_fin_extra,
                )
            _launch_anc_store(3, eff_q, False)
        if need_sink_copyback and sink_k is not None and sink_v is not None:
            sink_k.copy_(sk_p)
            sink_v.copy_(sv_p)
        return k_rot, v_rot

    # CPU / non-Triton fallback mirroring the exact same causal carry-forward + finalize semantics
    layout = anchor_page_layout(D, preset, page_size=page_size)
    kp, vp = (D * preset.k_bits) // 8, (D * preset.v_bits) // 8
    k0, v0 = layout["k_codes"][0], layout["v_codes"][0]
    ksc0, vsc0 = layout["k_sc"][0], layout["v_sc"][0]
    kv_k = kv_sub4d[:, 0, :, k0 : k0 + page_size * kp].view(num_blocks, Hk, page_size, kp)
    kv_v = kv_sub4d[:, 0, :, v0 : v0 + page_size * vp].view(num_blocks, Hk, page_size, vp)
    kv_ksc = kv_sub4d[:, 0, :, ksc0 : ksc0 + page_size * 2].view(num_blocks, Hk, page_size, 2)
    kv_vsc = kv_sub4d[:, 0, :, vsc0 : vsc0 + page_size * 2].view(num_blocks, Hk, page_size, 2)
    num_adc_blks = int(anchor_dc_slab.shape[0])

    def _cpu_store_indices(sel_idx: torch.Tensor, sel_pa: torch.Tensor) -> None:
        if sel_idx.numel() == 0:
            return
        sm_v = sm.index_select(0, sel_idx)
        kf = k_rot.index_select(0, sel_idx).float()
        vf = v_rot.index_select(0, sel_idx).float()
        phys_blks = sm_v // page_size
        offs = sm_v % page_size
        anc_ok = (sel_pa >= 0) & (sel_pa < num_adc_blks)
        pa_safe = torch.where(anc_ok, sel_pa, torch.zeros_like(sel_pa))
        anc_dc = anchor_dc_slab.index_select(0, pa_safe)
        anc_m = anc_ok.view(-1, 1, 1)
        k_mu_f = torch.where(anc_m, anc_dc[:, :, 0, :].float(), 0.0)
        v_mu_f = torch.where(anc_m, anc_dc[:, :, 1, :].float(), 0.0)
        kd = kf - k_mu_f
        vd = vf - v_mu_f
        gk = ((kd.square().sum(dim=-1) < kf.square().sum(dim=-1)) & anc_ok.unsqueeze(1)).to(torch.uint8)
        gv = ((vd.square().sum(dim=-1) < vf.square().sum(dim=-1)) & anc_ok.unsqueeze(1)).to(torch.uint8)
        k_res = torch.where(gk.unsqueeze(-1).bool(), kd, kf).contiguous()
        v_res = torch.where(gv.unsqueeze(-1).bool(), vd, vf).contiguous()
        k_codes, k_sc_b = _quantize_rotated_tensor_cpu(
            k_res, preset.k_bits, preset, gate=gk, is_value=False
        )
        v_codes, v_sc_b = _quantize_rotated_tensor_cpu(
            v_res, preset.v_bits, preset, gate=gv, is_value=True
        )
        kv_k[phys_blks, :, offs] = k_codes
        kv_v[phys_blks, :, offs] = v_codes
        kv_ksc[phys_blks, :, offs] = k_sc_b
        kv_vsc[phys_blks, :, offs] = v_sc_b

    valid = (sm[:n_grid] >= 0) & (sm[:n_grid] < num_blocks * page_size)
    idx_all = valid.nonzero(as_tuple=False).squeeze(-1)
    if idx_all.numel() == 0:
        return k_rot, v_rot

    if use_pa:
        if phys_ancs is None:
            pa_cpu = torch.full(
                (int(idx_all.shape[0]),), -1, device=key.device, dtype=torch.int64
            )
        else:
            pa_cpu = phys_ancs.index_select(0, idx_all).to(torch.int64)
        _cpu_store_indices(idx_all, pa_cpu)
        return k_rot, v_rot

    assert block_table is not None and seq_lens is not None
    B_fb = int(seq_lens.shape[0])
    max_bt_cols = int(block_table.shape[1])
    anc_idxs: list[int] = []
    anc_pas: list[int] = []
    anc_copy_ops: list[tuple[int, int]] = []
    anc_fresh_ops: list[tuple[int, int, int | None, bool]] = []
    anc_zero_ops: list[int] = []
    fol_idxs: list[int] = []
    fol_pas: list[int] = []
    fol_copy_ops: list[tuple[int, int]] = []
    fol_zero_ops: list[int] = []
    fin_list: list[tuple[int, bool]] = []
    for gi_t in idx_all.tolist():
        req_i = gi_t // eff_q
        if req_i >= B_fb:
            continue
        sl_i = int(seq_lens[req_i].item())
        if sl_i <= 0:
            continue
        q_i = gi_t - req_i * eff_q
        pos_i = sl_i - eff_q + q_i
        if pos_i < 0:
            continue
        blk_idx = pos_i // page_size
        first_blk_i = max(0, sl_i - eff_q) // page_size
        s_val = int(sm[gi_t].item())
        pb_i = s_val // page_size
        ot_i = s_val - pb_i * page_size
        blk0_i = int(block_table[req_i, 0].item()) if max_bt_cols > 0 else -1
        is_m1_next = (eff_macro == 1) and (eff_q > 1) and (blk_idx > first_blk_i)
        if (blk_idx % eff_macro) == 0:
            if ot_i <= q_i:
                off0_ok = (ot_i == 0) or (
                    gi_t - ot_i >= 0
                    and int(sm[gi_t - ot_i].item()) == (s_val - ot_i)
                    and 0 <= int(sm[gi_t - ot_i].item()) < num_blocks * page_size
                )
                prev_pa = -1
                if off0_ok and blk_idx >= eff_macro:
                    prev_lp = blk_idx - eff_macro
                    if 0 <= prev_lp < max_bt_cols:
                        cand_pa = int(block_table[req_i, prev_lp].item())
                        is_null_prev = (
                            (cand_pa == 0 and blk0_i == 0 and prev_lp > 0)
                            or (bool(is_swa) and cand_pa == 0)
                        )
                        if 0 <= cand_pa < num_adc_blks and not is_null_prev:
                            prev_pa = cand_pa
                did_fresh = False
                if ot_i == 0 and eff_q == 1 and blk_idx >= eff_macro and 0 <= pb_i < num_adc_blks:
                    prev_pg_lp = blk_idx - 1
                    if 0 <= prev_pg_lp < max_bt_cols:
                        prev_pg_phys = int(block_table[req_i, prev_pg_lp].item())
                        is_null_pg = (
                            (prev_pg_phys == 0 and blk0_i == 0 and prev_pg_lp > 0)
                            or (bool(is_swa) and prev_pg_phys == 0)
                        )
                        if 0 <= prev_pg_phys < num_blocks and not is_null_pg and prev_pg_phys != pb_i:
                            anc_fresh_ops.append(
                                (
                                    pb_i,
                                    prev_pg_phys,
                                    prev_pa if prev_pa >= 0 else None,
                                    bool(skip_sinks_blk0 and prev_pg_lp == 0),
                                )
                            )
                            did_fresh = True
                if is_m1_next:
                    fol_idxs.append(gi_t)
                    fol_pas.append(prev_pa)
                    if ot_i == 0 and 0 <= pb_i < num_adc_blks:
                        if prev_pa >= 0:
                            if prev_pa != pb_i:
                                fol_copy_ops.append((prev_pa, pb_i))
                        else:
                            fol_zero_ops.append(pb_i)
                else:
                    anc_idxs.append(gi_t)
                    anc_pas.append(pb_i if did_fresh else prev_pa)
                    if ot_i == 0 and (not did_fresh) and 0 <= pb_i < num_adc_blks:
                        if prev_pa >= 0:
                            if prev_pa != pb_i:
                                anc_copy_ops.append((prev_pa, pb_i))
                        else:
                            anc_zero_ops.append(pb_i)
            else:
                if is_m1_next:
                    fol_idxs.append(gi_t)
                    fol_pas.append(pb_i)
                else:
                    anc_idxs.append(gi_t)
                    anc_pas.append(pb_i)
            if ot_i == page_size - 1 and (not is_m1_next):
                fin_list.append((pb_i, bool(skip_sinks_blk0 and blk_idx == 0)))
        else:
            anc_lp = (blk_idx // eff_macro) * eff_macro
            if 0 <= anc_lp < max_bt_cols:
                cand_fol = int(block_table[req_i, anc_lp].item())
                is_null_fol = (
                    (cand_fol == 0 and blk0_i == 0 and anc_lp > 0)
                    or (bool(is_swa) and cand_fol == 0)
                )
                pa_i = cand_fol if (not is_null_fol) else -1
            else:
                pa_i = -1
            fol_idxs.append(gi_t)
            fol_pas.append(pa_i)
    if blk_to_sink is not None and sink_k is not None and sink_v is not None:
        manifold_update_existing_sinks(
            k_rot,
            v_rot,
            sm,
            block_table,
            seq_lens,
            blk_to_sink,
            sink_k,
            sink_v,
            q_len=eff_q,
            block_size=page_size,
        )

    for pb_z in anc_zero_ops:
        anchor_dc_slab[pb_z].zero_()
    for src_pa, dst_pa in anc_copy_ops:
        anchor_dc_slab[dst_pa].copy_(anchor_dc_slab[src_pa])
    for dst_pb, src_pg, src_anc, s4_p in anc_fresh_ops:
        _anchor_finalize_dc_cpu(
            kv_sub4d,
            dst_pb,
            D,
            page_size,
            preset,
            anchor_dc_slab,
            skip4=s4_p,
            src_phys_blk=src_pg,
            src_phys_anc=src_anc,
            check_zero_dst=False,
        )
    if anc_idxs:
        ai_t = torch.tensor(anc_idxs, device=key.device, dtype=torch.int64)
        ap_t = torch.tensor(anc_pas, device=key.device, dtype=torch.int64)
        _cpu_store_indices(ai_t, ap_t)
    for pb_f, s4_f in fin_list:
        _anchor_finalize_dc_cpu(
            kv_sub4d, pb_f, D, page_size, preset, anchor_dc_slab, skip4=s4_f
        )
    for pb_z in fol_zero_ops:
        anchor_dc_slab[pb_z].zero_()
    for src_pa, dst_pa in fol_copy_ops:
        anchor_dc_slab[dst_pa].copy_(anchor_dc_slab[src_pa])
    if fol_idxs:
        fi_t = torch.tensor(fol_idxs, device=key.device, dtype=torch.int64)
        fp_t = torch.tensor(fol_pas, device=key.device, dtype=torch.int64)
        _cpu_store_indices(fi_t, fp_t)
    return k_rot, v_rot


def manifold_anchor_page_store_prefill_batch(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    phys_ancs: torch.Tensor,
    full_anc_starts: torch.Tensor | None,
    full_anc_phys: torch.Tensor | None,
    full_anc_skip4: torch.Tensor | None,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    anchor_dc_slab: torch.Tensor,
    *,
    R_k_mat: torch.Tensor | None = None,
    dual_band_carrier: object | None = None,
    positions: torch.Tensor | None = None,
    absorbed_rv: bool = False,
    any_skip4: bool | None = None,
    partial_anc_zero_phys: torch.Tensor | None = None,
    completing_anc_phys: torch.Tensor | None = None,
    completing_anc_skip4: torch.Tensor | None = None,
    partial_anc_starts: torch.Tensor | None = None,
    partial_anc_lens: torch.Tensor | None = None,
    partial_anc_phys: torch.Tensor | None = None,
    partial_anc_skip4: torch.Tensor | None = None,
    copy_anc_src_phys: torch.Tensor | None = None,
    copy_anc_dst_phys: torch.Tensor | None = None,
    macro_period: int = ANCHOR_MACRO_PERIOD,
    skip_sinks_blk0: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused GPU batched prefill store for `P=16` Causal Anchor-Pages across ALL requests.

    Ordering:
      0. Zero `anchor_dc_slab[partial_anc_zero_phys]` (`blk0` with `<= 4` usable toks).
      1. Compute exact FP32 `(k_mu, v_mu)` for `full_anc_*` (16-tok anchor pages).
      2. Compute exact FP32 `(k_mu, v_mu)` for `partial_anc_*` (`off_in_p == 0`, `>= 4` non-sink toks).
      3. Copy `anchor_dc_slab[copy_anc_dst_phys] = anchor_dc_slab[copy_anc_src_phys]`
         (before store when no completing anchors; after Phase 2 `finalize_dc` when
         `completing_anc_phys` is non-empty so newly finalized anchors propagate cleanly).
      4. Quantize & pack all N tokens (1 launch normally; 3-phase when `completing_anc_phys`
         is non-empty, storing completing anchor tokens even when `phys_anc >= 0`).
    """
    N, Hk, D = key.shape
    if N <= 0:
        return key, value
    _validate_anchor_dc_slab_inplace(anchor_dc_slab)
    num_blocks, page_size, _, _ = kv_cache.shape
    num_adc_blks = int(anchor_dc_slab.shape[0])
    eff_macro = max(1, int(macro_period))
    work_dtype = (
        key.dtype if key.dtype in (torch.float16, torch.bfloat16) else torch.float32
    )
    key_eff = (
        _strip_dual_band_keys(key, positions, dual_band_carrier)
        if (_is_dual_band_active(dual_band_carrier) and positions is not None)
        else key
    )
    R_k_eff = R_k_mat if R_k_mat is not None else R_mat
    k_rot, v_rot = _rotate_kv_pair(
        key_eff,
        value,
        R_k_eff,
        R_mat,
        work_dtype,
        absorbed_rv=absorbed_rv,
        sanitize_v=(not absorbed_rv),
    )
    if k_rot.stride(-1) != 1:
        k_rot = k_rot.contiguous()
    if v_rot.stride(-1) != 1:
        v_rot = v_rot.contiguous()
    # 0. Zero anchor_dc_slab rows for partial-start blk0 anchor pages (<= 4 usable toks)
    if partial_anc_zero_phys is not None and partial_anc_zero_phys.numel() > 0:
        zp = partial_anc_zero_phys.to(device=anchor_dc_slab.device, dtype=torch.int64)
        zp = zp[(zp >= 0) & (zp < num_adc_blks)]
        if zp.numel() > 0:
            anchor_dc_slab.index_fill_(0, zp, 0.0)

    # 1. Compute and store (k_mu, v_mu) for every complete anchor page in one batched GPU op
    if (
        full_anc_starts is not None
        and full_anc_phys is not None
        and full_anc_starts.numel() > 0
    ):
        fa_phys = full_anc_phys.to(device=anchor_dc_slab.device, dtype=torch.int64)
        fa_ok = (fa_phys >= 0) & (fa_phys < num_adc_blks)
        if bool(fa_ok.any()):
            fa_starts = full_anc_starts.to(device=key.device, dtype=torch.int64)[fa_ok.to(key.device)]
            fa_phys = fa_phys[fa_ok]
            fa_skip4 = (
                full_anc_skip4.to(device=key.device, dtype=torch.bool)[fa_ok.to(key.device)]
                if full_anc_skip4 is not None
                else None
            )
            A = int(fa_starts.shape[0])
            offs_p = torch.arange(page_size, device=key.device, dtype=torch.int64)
            idx_2d = (fa_starts.unsqueeze(1) + offs_p.unsqueeze(0)).clamp(0, max(0, N - 1))  # [A, P]
            k_anc = k_rot.index_select(0, idx_2d.reshape(-1)).view(A, page_size, Hk, D).float()
            v_anc = v_rot.index_select(0, idx_2d.reshape(-1)).view(A, page_size, Hk, D).float()
            do_skip4 = (
                bool(skip_sinks_blk0)
                and fa_skip4 is not None
                and page_size > NUM_EXACT_SINKS
                and (bool(any_skip4) if any_skip4 is not None else bool(fa_skip4.any()))
            )
            kn_anc = k_anc.square().sum(dim=-1).sqrt()  # [A, P, Hk]
            vn_anc = v_anc.square().sum(dim=-1).sqrt()
            fk_anc = torch.isfinite(kn_anc)
            fv_anc = torch.isfinite(vn_anc)
            if do_skip4 and fa_skip4 is not None:
                tok_valid = torch.ones((A, page_size), device=key.device, dtype=torch.bool)
                tok_valid[:, :NUM_EXACT_SINKS] = ~fa_skip4.unsqueeze(1)
                tv3 = tok_valid.unsqueeze(-1)
                fk_ns = fk_anc & tv3
                fv_ns = fv_anc & tv3
                med_k = torch.nanmedian(kn_anc.masked_fill(~fk_ns, float("nan")), dim=1, keepdim=True).values
                med_k_fb = torch.nanmedian(kn_anc.masked_fill(~fk_anc, float("nan")), dim=1, keepdim=True).values
                med_k = torch.where(
                    torch.isfinite(med_k), med_k, torch.where(torch.isfinite(med_k_fb), med_k_fb, torch.ones_like(med_k))
                ).clamp_min(1e-6)
                in_k = fk_ns & (kn_anc <= 3.0 * med_k)
                eff_k = torch.where(in_k.any(dim=1, keepdim=True), in_k, fk_ns)
                med_v = torch.nanmedian(vn_anc.masked_fill(~fv_ns, float("nan")), dim=1, keepdim=True).values
                med_v_fb = torch.nanmedian(vn_anc.masked_fill(~fv_anc, float("nan")), dim=1, keepdim=True).values
                med_v = torch.where(
                    torch.isfinite(med_v), med_v, torch.where(torch.isfinite(med_v_fb), med_v_fb, torch.ones_like(med_v))
                ).clamp_min(1e-6)
                in_v = fv_ns & (vn_anc <= 3.0 * med_v)
                eff_v = torch.where(in_v.any(dim=1, keepdim=True), in_v, fv_ns)
            else:
                med_k_r = torch.nanmedian(kn_anc.masked_fill(~fk_anc, float("nan")), dim=1, keepdim=True).values
                med_k = torch.where(torch.isfinite(med_k_r), med_k_r, torch.ones_like(med_k_r)).clamp_min(1e-6)
                in_k = fk_anc & (kn_anc <= 3.0 * med_k)
                eff_k = torch.where(in_k.any(dim=1, keepdim=True), in_k, fk_anc)
                med_v_r = torch.nanmedian(vn_anc.masked_fill(~fv_anc, float("nan")), dim=1, keepdim=True).values
                med_v = torch.where(torch.isfinite(med_v_r), med_v_r, torch.ones_like(med_v_r)).clamp_min(1e-6)
                in_v = fv_anc & (vn_anc <= 3.0 * med_v)
                eff_v = torch.where(in_v.any(dim=1, keepdim=True), in_v, fv_anc)
            k_mu = torch.where(eff_k.unsqueeze(-1), k_anc, 0.0).sum(dim=1) / eff_k.to(torch.float32).sum(dim=1).clamp_min(1.0).unsqueeze(-1)
            v_mu = torch.where(eff_v.unsqueeze(-1), v_anc, 0.0).sum(dim=1) / eff_v.to(torch.float32).sum(dim=1).clamp_min(1.0).unsqueeze(-1)
            k_mu_c = (
                torch.nan_to_num(k_mu, nan=0.0, posinf=65504.0, neginf=-65504.0)
                .clamp(-65504.0, 65504.0)
                .to(anchor_dc_slab.dtype)
            )
            v_mu_c = (
                torch.nan_to_num(v_mu, nan=0.0, posinf=65504.0, neginf=-65504.0)
                .clamp(-65504.0, 65504.0)
                .to(anchor_dc_slab.dtype)
            )
            mu_pair = torch.stack([k_mu_c, v_mu_c], dim=2)  # [A, Hk, 2, D]
            anchor_dc_slab.index_copy_(0, fa_phys, mu_pair)

    # 2. Compute and store (k_mu, v_mu) for every partial-start anchor page (>= 4 non-sink toks)
    if (
        partial_anc_starts is not None
        and partial_anc_lens is not None
        and partial_anc_phys is not None
        and partial_anc_starts.numel() > 0
    ):
        pa_phys_all = partial_anc_phys.to(device=anchor_dc_slab.device, dtype=torch.int64)
        pa_ok = (pa_phys_all >= 0) & (pa_phys_all < num_adc_blks)
        if bool(pa_ok.any()):
            pa_ok_k = pa_ok.to(key.device)
            pa_starts = partial_anc_starts.to(device=key.device, dtype=torch.int64)[pa_ok_k]
            pa_lens = partial_anc_lens.to(device=key.device, dtype=torch.int64)[pa_ok_k].clamp(
                0, page_size
            )
            pa_phys = pa_phys_all[pa_ok]
            PA = int(pa_starts.shape[0])
            offs_p = torch.arange(page_size, device=key.device, dtype=torch.int64)
            tok_valid = offs_p.unsqueeze(0) < pa_lens.unsqueeze(1)  # [PA, P]
            if (
                bool(skip_sinks_blk0)
                and partial_anc_skip4 is not None
                and page_size > NUM_EXACT_SINKS
            ):
                s4 = partial_anc_skip4.to(device=key.device, dtype=torch.bool)[pa_ok_k].unsqueeze(1)
                tok_valid = tok_valid & (~(s4 & (offs_p.unsqueeze(0) < NUM_EXACT_SINKS)))
            idx_2d = (pa_starts.unsqueeze(1) + offs_p.unsqueeze(0)).clamp(0, max(0, N - 1))
            k_pa = k_rot.index_select(0, idx_2d.reshape(-1)).view(PA, page_size, Hk, D).float()
            v_pa = v_rot.index_select(0, idx_2d.reshape(-1)).view(PA, page_size, Hk, D).float()
            kn_pa = k_pa.square().sum(dim=-1).sqrt()  # [PA, P, Hk]
            vn_pa = v_pa.square().sum(dim=-1).sqrt()
            tv_pa = tok_valid.unsqueeze(-1)
            fk_pa = torch.isfinite(kn_pa) & tv_pa
            fv_pa = torch.isfinite(vn_pa) & tv_pa
            med_k_pa = torch.nanmedian(kn_pa.masked_fill(~fk_pa, float("nan")), dim=1, keepdim=True).values
            med_k_pa = torch.where(torch.isfinite(med_k_pa), med_k_pa, torch.ones_like(med_k_pa)).clamp_min(1e-6)
            in_k_pa = fk_pa & (kn_pa <= 3.0 * med_k_pa)
            eff_k_pa = torch.where(in_k_pa.any(dim=1, keepdim=True), in_k_pa, fk_pa)
            med_v_pa = torch.nanmedian(vn_pa.masked_fill(~fv_pa, float("nan")), dim=1, keepdim=True).values
            med_v_pa = torch.where(torch.isfinite(med_v_pa), med_v_pa, torch.ones_like(med_v_pa)).clamp_min(1e-6)
            in_v_pa = fv_pa & (vn_pa <= 3.0 * med_v_pa)
            eff_v_pa = torch.where(in_v_pa.any(dim=1, keepdim=True), in_v_pa, fv_pa)
            k_mu = torch.where(eff_k_pa.unsqueeze(-1), k_pa, 0.0).sum(dim=1) / eff_k_pa.to(torch.float32).sum(dim=1).clamp_min(1.0).unsqueeze(-1)
            v_mu = torch.where(eff_v_pa.unsqueeze(-1), v_pa, 0.0).sum(dim=1) / eff_v_pa.to(torch.float32).sum(dim=1).clamp_min(1.0).unsqueeze(-1)
            k_mu_c = (
                torch.nan_to_num(k_mu, nan=0.0, posinf=65504.0, neginf=-65504.0)
                .clamp(-65504.0, 65504.0)
                .to(anchor_dc_slab.dtype)
            )
            v_mu_c = (
                torch.nan_to_num(v_mu, nan=0.0, posinf=65504.0, neginf=-65504.0)
                .clamp(-65504.0, 65504.0)
                .to(anchor_dc_slab.dtype)
            )
            mu_pair = torch.stack([k_mu_c, v_mu_c], dim=2)  # [PA, Hk, 2, D]
            anchor_dc_slab.index_copy_(0, pa_phys, mu_pair)

    def _apply_copy_anc() -> None:
        if (
            copy_anc_src_phys is not None
            and copy_anc_dst_phys is not None
            and copy_anc_src_phys.numel() > 0
            and copy_anc_dst_phys.numel() > 0
        ):
            src_p = copy_anc_src_phys.to(device=anchor_dc_slab.device, dtype=torch.int64)
            dst_p = copy_anc_dst_phys.to(device=anchor_dc_slab.device, dtype=torch.int64)
            n_cp = min(int(src_p.shape[0]), int(dst_p.shape[0]))
            src_p, dst_p = src_p[:n_cp], dst_p[:n_cp]
            v_cp = (src_p >= 0) & (src_p < num_adc_blks) & (dst_p >= 0) & (dst_p < num_adc_blks)
            if bool(v_cp.any()):
                anchor_dc_slab.index_copy_(
                    0, dst_p[v_cp], anchor_dc_slab.index_select(0, src_p[v_cp])
                )

    # 3. Quantize & pack all N tokens (1 launch normally; 3-phase when chunked anchor completes)
    sm = (
        slot_mapping
        if slot_mapping.dtype == torch.int64 and slot_mapping.is_contiguous()
        else slot_mapping.to(torch.int64).contiguous()
    )
    pa_p = (
        phys_ancs
        if phys_ancs.dtype == torch.int64 and phys_ancs.is_contiguous()
        else phys_ancs.to(torch.int64).contiguous()
    )
    kv_sub4d = as_planar_subblocks(kv_cache, page_size)
    has_completing = (
        completing_anc_phys is not None and completing_anc_phys.numel() > 0
    )
    if not has_completing:
        _apply_copy_anc()

    on_gpu = key.is_cuda or getattr(key, "is_xpu", False)
    n_grid = min(N, int(sm.shape[0]), int(pa_p.shape[0]))
    if (
        HAVE_TRITON
        and on_gpu
        and n_grid > 0
        and (D & (D - 1)) == 0
        and (page_size & (page_size - 1)) == 0
    ):
        cb_k, thr_k = _get_encode_cb_thr(preset.k_bits, preset.is_s4d_k, key.device)
        cb_v, thr_v = _get_encode_cb_thr(preset.v_bits, preset.is_s4d_v, key.device)
        cb_k_u = _get_unpack_cb_f32_side(preset.k_bits, preset.is_s4d_k, key.device)
        cb_v_u = _get_unpack_cb_f32_side(preset.v_bits, preset.is_s4d_v, key.device)
        v_ols_inv = _v_ols_deshrink_factor(
            preset.v_bits, preset.is_s4d_v, preset.v_use_proj_exact
        )
        sm_maj = _get_sm_major(key.device)
        n_stages = 1 if ((0 < sm_maj < 8) or _is_rocm_hip()) else 2
        n_warps = 2 if D <= 128 else 4
        pf_store_extra = _triton_launch_extra(
            key.device, num_stages=n_stages, num_warps=n_warps, head_dim=D, uses_dot=False
        )
        pf_fin_extra = _triton_launch_extra(
            key.device, num_warps=n_warps, head_dim=D, uses_dot=False
        )

        def _launch_pf_store(sm_arg: torch.Tensor) -> None:
            with _device_ctx(key.device):
                _manifold_anchor_store_planar_kernel[(n_grid, Hk)](
                    k_rot,
                    v_rot,
                    kv_sub4d,
                    sm_arg,
                    pa_p,
                    pa_p,
                    pa_p,
                    anchor_dc_slab,
                    cb_k,
                    thr_k,
                    cb_v,
                    thr_v,
                    pa_p,
                    k_rot,
                    v_rot,
                    cb_k_u,
                    cb_v_u,
                    int(num_blocks),
                    num_adc_blks,
                    1,
                    n_grid,
                    0,
                    0,
                    k_rot.stride(0),
                    k_rot.stride(1),
                    v_rot.stride(0),
                    v_rot.stride(1),
                    kv_sub4d.stride(0),
                    kv_sub4d.stride(1),
                    kv_sub4d.stride(2),
                    1,
                    anchor_dc_slab.stride(0),
                    anchor_dc_slab.stride(1),
                    anchor_dc_slab.stride(2),
                    0,
                    0,
                    0,
                    BLOCK_SIZE=page_size,
                    HEAD_DIM=D,
                    K_BITS=preset.k_bits,
                    V_BITS=preset.v_bits,
                    V_USE_PROJ_EXACT=preset.v_use_proj_exact,
                    IS_S4D_K=preset.is_s4d_k,
                    IS_S4D_V=preset.is_s4d_v,
                    Q_LEN=1,
                    ANCHOR_MACRO_MASK=max(0, eff_macro - 1),
                    USE_PHYS_ANCS=True,
                    ANCHOR_MODE=0,
                    IS_SWA=False,
                    HAS_EXACT_SINKS=False,
                    FUSE_FINALIZE_DC=False,
                    SKIP_SINKS_BLK0=bool(skip_sinks_blk0),
                    FRESH_CAUSAL_DC=False,
                    V_OLS_INV=v_ols_inv,
                    **pf_store_extra,
                )

        if not has_completing:
            _launch_pf_store(sm)
        else:
            assert completing_anc_phys is not None
            cap_p = (
                completing_anc_phys
                if completing_anc_phys.dtype == torch.int64 and completing_anc_phys.is_contiguous()
                else completing_anc_phys.to(device=key.device, dtype=torch.int64).contiguous()
            )
            if completing_anc_skip4 is not None:
                cas4_p = (
                    completing_anc_skip4.to(device=key.device, dtype=torch.uint8).contiguous()
                )
            else:
                cas4_p = torch.zeros(cap_p.shape, device=key.device, dtype=torch.uint8)
            sm_n = sm[:n_grid]
            pa_n = pa_p[:n_grid]
            valid_sm = (sm_n >= 0) & (sm_n < num_blocks * page_size)
            pb_all = torch.where(valid_sm, sm_n // page_size, -1)
            is_comp_tok = valid_sm & (
                (pa_n < 0) | torch.isin(pb_all, cap_p)
            )
            sm_p1 = torch.where(is_comp_tok, sm_n, -1).contiguous()
            sm_p3 = torch.where(valid_sm & (~is_comp_tok), sm_n, -1).contiguous()
            # Phase 1: store completing anchor tokens (including phys_anc == phys_blk >= 0)
            _launch_pf_store(sm_p1)
            # Phase 2: finalize anchor_dc_slab for completed all-zero chunked anchor pages
            with _device_ctx(key.device):
                _manifold_anchor_finalize_dc_kernel[(int(cap_p.shape[0]), Hk)](
                    kv_sub4d,
                    sm_n,
                    pa_n,
                    cap_p,
                    cas4_p,
                    anchor_dc_slab,
                    cb_k_u,
                    cb_v_u,
                    int(num_blocks),
                    num_adc_blks,
                    0,
                    kv_sub4d.stride(0),
                    kv_sub4d.stride(2),
                    anchor_dc_slab.stride(0),
                    anchor_dc_slab.stride(1),
                    anchor_dc_slab.stride(2),
                    BLOCK_SIZE=page_size,
                    HEAD_DIM=D,
                    K_BITS=preset.k_bits,
                    V_BITS=preset.v_bits,
                    IS_S4D_K=preset.is_s4d_k,
                    IS_S4D_V=preset.is_s4d_v,
                    Q_LEN=1,
                    ANCHOR_MACRO_MASK=max(0, eff_macro - 1),
                    SKIP_SINKS_BLK0=bool(skip_sinks_blk0),
                    USE_PHYS_LIST=True,
                    V_OLS_INV=v_ols_inv,
                    **pf_fin_extra,
                )
            # Phase 2.5: copy causal carry-forward anchor DCs after finalize_dc
            _apply_copy_anc()
            # Phase 3: store all remaining tokens (full/partial/copy_anc_dst/followers)
            _launch_pf_store(sm_p3)
        return k_rot, v_rot

    # Fallback (CPU / non-Triton)
    if n_grid <= 0:
        return k_rot, v_rot
    sm_fb = sm[:n_grid]
    valid = (sm_fb >= 0) & (sm_fb < num_blocks * page_size)
    idx_all = valid.nonzero(as_tuple=False).squeeze(-1)
    if idx_all.numel() == 0:
        return k_rot, v_rot
    layout = anchor_page_layout(D, preset, page_size=page_size)
    kp, vp = (D * preset.k_bits) // 8, (D * preset.v_bits) // 8
    k0, v0 = layout["k_codes"][0], layout["v_codes"][0]
    ksc0, vsc0 = layout["k_sc"][0], layout["v_sc"][0]
    kv_k = kv_sub4d[:, 0, :, k0 : k0 + page_size * kp].view(num_blocks, Hk, page_size, kp)
    kv_v = kv_sub4d[:, 0, :, v0 : v0 + page_size * vp].view(num_blocks, Hk, page_size, vp)
    kv_ksc = kv_sub4d[:, 0, :, ksc0 : ksc0 + page_size * 2].view(num_blocks, Hk, page_size, 2)
    kv_vsc = kv_sub4d[:, 0, :, vsc0 : vsc0 + page_size * 2].view(num_blocks, Hk, page_size, 2)

    def _cpu_prefill_store(sub_idx: torch.Tensor) -> None:
        if sub_idx.numel() == 0:
            return
        sm_v = sm.index_select(0, sub_idx)
        pa_raw = pa_p.index_select(0, sub_idx)
        anc_ok = (pa_raw >= 0) & (pa_raw < num_adc_blks)
        pa_safe = torch.where(anc_ok, pa_raw, torch.zeros_like(pa_raw))
        kf = k_rot.index_select(0, sub_idx).float()
        vf = v_rot.index_select(0, sub_idx).float()
        phys_blks = sm_v // page_size
        offs = sm_v % page_size
        anc_dc = anchor_dc_slab.index_select(0, pa_safe)
        anc_m = anc_ok.view(-1, 1, 1)
        k_mu_f = torch.where(anc_m, anc_dc[:, :, 0, :].float(), 0.0)
        v_mu_f = torch.where(anc_m, anc_dc[:, :, 1, :].float(), 0.0)
        kd = kf - k_mu_f
        vd = vf - v_mu_f
        gk = ((kd.square().sum(dim=-1) < kf.square().sum(dim=-1)) & anc_ok.unsqueeze(1)).to(torch.uint8)
        gv = ((vd.square().sum(dim=-1) < vf.square().sum(dim=-1)) & anc_ok.unsqueeze(1)).to(torch.uint8)
        k_res = torch.where(gk.unsqueeze(-1).bool(), kd, kf).contiguous()
        v_res = torch.where(gv.unsqueeze(-1).bool(), vd, vf).contiguous()
        k_codes, k_sc_b = _quantize_rotated_tensor_cpu(k_res, preset.k_bits, preset, gate=gk, is_value=False)
        v_codes, v_sc_b = _quantize_rotated_tensor_cpu(v_res, preset.v_bits, preset, gate=gv, is_value=True)
        kv_k[phys_blks, :, offs] = k_codes
        kv_v[phys_blks, :, offs] = v_codes
        kv_ksc[phys_blks, :, offs] = k_sc_b
        kv_vsc[phys_blks, :, offs] = v_sc_b

    if not has_completing:
        _cpu_prefill_store(idx_all)
    else:
        assert completing_anc_phys is not None
        cap_p = completing_anc_phys.to(device=key.device, dtype=torch.int64)
        pa_all = pa_p.index_select(0, idx_all)
        pb_all = sm.index_select(0, idx_all) // page_size
        is_comp_all = (pa_all < 0) | torch.isin(pb_all, cap_p)
        _cpu_prefill_store(idx_all[is_comp_all])
        cap_list = cap_p.tolist()
        cas4_list = (
            [bool(x) for x in completing_anc_skip4.tolist()]
            if completing_anc_skip4 is not None
            else [False] * len(cap_list)
        )
        for pb_f, s4_f in zip(cap_list, cas4_list):
            _anchor_finalize_dc_cpu(
                kv_sub4d,
                int(pb_f),
                D,
                page_size,
                preset,
                anchor_dc_slab,
                skip4=(bool(skip_sinks_blk0) and s4_f),
            )
        _apply_copy_anc()
        _cpu_prefill_store(idx_all[~is_comp_all])
    return k_rot, v_rot


def manifold_anchor_page_store(
    key: torch.Tensor,
    value: torch.Tensor,
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    start_pos: int,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    anchor_dc_slab: torch.Tensor,
    *,
    R_k_mat: torch.Tensor | None = None,
    macro_period: int = ANCHOR_MACRO_PERIOD,
    dual_band_carrier: object | None = None,
    pos_offset: int = 0,
    absorbed_rv: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """APC-safe `P=16` Causal Anchor-Page store (`M=4` macro-period = 64 tokens).

    Page `4k + r` depends strictly on tokens `[64k .. 64k + 16*(r+1) - 1]`, guaranteeing
    100% bit-exact APC prefix sharing at 16-token granularity with zero wire bloat.
    """
    if key.shape[0] == 0:
        return key, value
    key_eff = key
    if _is_dual_band_active(dual_band_carrier):
        pos = torch.arange(
            int(start_pos) + int(pos_offset),
            int(start_pos) + int(pos_offset) + key.shape[0],
            device=key.device,
            dtype=torch.int64,
        )
        key_eff = _strip_dual_band_keys(key, pos, dual_band_carrier)
    R_k_eff = R_k_mat if R_k_mat is not None else R_mat
    k_rot, v_rot = _rotate_kv_pair(
        key_eff, value, R_k_eff, R_mat, torch.float32, absorbed_rv=absorbed_rv
    )
    _anchor_page_encode_rotated(
        k_rot,
        v_rot,
        kv_cache,
        block_table_row,
        start_pos,
        preset,
        anchor_dc_slab,
        macro_period=macro_period,
    )
    return k_rot, v_rot


def manifold_anchor_page_dequant_slice(
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    start_pos: int,
    end_pos: int,
    head_dim: int,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    anchor_dc_slab: torch.Tensor,
    *,
    R_k_inv_mat: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    rotated_space: bool = False,
    macro_period: int = ANCHOR_MACRO_PERIOD,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize ONLY the bounded slice `[start_pos, end_pos)` of a `P=16` Causal Anchor-Page
    sequence using `anchor_dc_slab`. Memory scales strictly with `end_pos - start_pos`."""
    _, page_size, Hk, _ = kv_cache.shape
    start_pos = max(0, int(start_pos))
    end_pos = max(start_pos, int(end_pos))
    n_tok = end_pos - start_pos
    if n_tok <= 0:
        empty = torch.empty((0, Hk, head_dim), device=kv_cache.device, dtype=out_dtype)
        return empty, empty.clone()
    if int(kv_cache.shape[0]) <= 0:
        z = torch.zeros((n_tok, Hk, head_dim), device=kv_cache.device, dtype=out_dtype)
        return z, z.clone()
    layout = anchor_page_layout(head_dim, preset, page_size=page_size)
    kp, vp = (head_dim * preset.k_bits) // 8, (head_dim * preset.v_bits) // 8
    kv_sub4d = as_planar_subblocks(kv_cache, page_size)
    eff_macro = max(1, int(macro_period))
    first_page = start_pos // page_size
    last_page = (end_pos + page_size - 1) // page_size
    n_pages = last_page - first_page
    bt_len = int(block_table_row.shape[0])
    num_kv_blks = int(kv_cache.shape[0])
    num_adc_blks = int(anchor_dc_slab.shape[0])
    page_range = torch.arange(first_page, last_page, device=kv_cache.device)
    bt_in = (page_range >= 0) & (page_range < bt_len)
    pr_safe = page_range.clamp(0, max(0, bt_len - 1))
    blks_raw = (
        torch.where(bt_in, block_table_row[pr_safe].long(), torch.full_like(pr_safe, -1))
        if bt_len > 0
        else torch.full_like(pr_safe, -1)
    )
    blk_ok = (blks_raw >= 0) & (blks_raw < num_kv_blks)
    blks = torch.where(blk_ok, blks_raw, torch.zeros_like(blks_raw))
    anc_logical = (page_range // eff_macro) * eff_macro
    anc_bt_in = (anc_logical >= 0) & (anc_logical < bt_len)
    al_safe = anc_logical.clamp(0, max(0, bt_len - 1))
    phys_ancs_raw = (
        torch.where(anc_bt_in, block_table_row[al_safe].long(), torch.full_like(al_safe, -1))
        if bt_len > 0
        else torch.full_like(al_safe, -1)
    )
    anc_ok = (phys_ancs_raw >= 0) & (phys_ancs_raw < num_adc_blks)
    phys_ancs = torch.where(anc_ok, phys_ancs_raw, torch.zeros_like(phys_ancs_raw))
    raw = kv_sub4d[blks, 0]  # [n_pages, Hk, sub_bytes]
    k_raw = raw[:, :, layout["k_codes"][0] : layout["k_codes"][1]].reshape(
        n_pages, Hk, page_size, kp
    )
    v_raw = raw[:, :, layout["v_codes"][0] : layout["v_codes"][1]].reshape(
        n_pages, Hk, page_size, vp
    )
    if preset.is_s4d_k:
        k_q = s4d_decode_4d(k_raw)
    else:
        cb_k = get_lloyd_max_codebook(preset.k_bits, kv_cache.device)[0]
        k_q = cb_k[unpack_bits(k_raw, preset.k_bits, head_dim)]
    if preset.is_s4d_v:
        v_q = s4d_decode_4d(v_raw)
    else:
        cb_v = get_lloyd_max_codebook(preset.v_bits, kv_cache.device)[0]
        v_q = cb_v[unpack_bits(v_raw, preset.v_bits, head_dim)]
    k_sc, g_k = unpack_scale_gate_u16(
        raw[:, :, layout["k_sc"][0] : layout["k_sc"][1]]
        .contiguous()
        .view(torch.uint16)
        .reshape(n_pages, Hk, page_size)
    )
    v_sc, g_v = unpack_scale_gate_u16(
        raw[:, :, layout["v_sc"][0] : layout["v_sc"][1]]
        .contiguous()
        .view(torch.uint16)
        .reshape(n_pages, Hk, page_size)
    )
    if num_adc_blks > 0:
        anc_m = anc_ok.view(n_pages, 1, 1)
        k_mu = torch.where(anc_m, anchor_dc_slab[phys_ancs, :, 0, :].float(), 0.0)
        v_mu = torch.where(anc_m, anchor_dc_slab[phys_ancs, :, 1, :].float(), 0.0)
    else:
        k_mu = torch.zeros((n_pages, Hk, head_dim), device=kv_cache.device, dtype=torch.float32)
        v_mu = torch.zeros((n_pages, Hk, head_dim), device=kv_cache.device, dtype=torch.float32)
    blk_m = blk_ok.view(n_pages, 1, 1, 1)
    local_lo = start_pos - first_page * page_size
    local_hi = local_lo + n_tok
    k_rot = (
        torch.where(
            blk_m,
            k_q * k_sc.unsqueeze(-1)
            + torch.where(g_k.unsqueeze(-1) > 0.0, k_mu.unsqueeze(2), 0.0),
            0.0,
        )
        .transpose(1, 2)
        .reshape(n_pages * page_size, Hk, head_dim)[local_lo:local_hi]
        .contiguous()
    )
    v_rot = (
        torch.where(
            blk_m,
            v_q * v_sc.unsqueeze(-1)
            + torch.where(g_v.unsqueeze(-1) > 0.0, v_mu.unsqueeze(2), 0.0),
            0.0,
        )
        .transpose(1, 2)
        .reshape(n_pages * page_size, Hk, head_dim)[local_lo:local_hi]
        .contiguous()
    )
    if (
        start_pos < NUM_EXACT_SINKS
        and sink_k is not None
        and sink_v is not None
        and blk_to_sink is not None
        and block_table_row.numel() > 0
    ):
        blk0 = int(block_table_row[0].item())
        s_slot = int(blk_to_sink[blk0].item()) if 0 <= blk0 < blk_to_sink.numel() else -1
        if 0 <= s_slot < int(sink_k.shape[0]):
            s_hi = min(NUM_EXACT_SINKS, end_pos)
            ns = s_hi - start_pos
            if ns > 0:
                k_rot[:ns] = sink_k[s_slot, start_pos:s_hi].float()
                v_rot[:ns] = sink_v[s_slot, start_pos:s_hi].float()
    if rotated_space:
        return k_rot.to(out_dtype), v_rot.to(out_dtype)
    R_T = _cast_r_t(R_mat, kv_cache.device, torch.float32)
    R_k_inv = (
        R_k_inv_mat.to(device=kv_cache.device, dtype=torch.float32)
        if R_k_inv_mat is not None
        else R_T
    )
    return torch.matmul(k_rot, R_k_inv).to(out_dtype), torch.matmul(v_rot, R_T).to(out_dtype)


def manifold_anchor_page_dequant(
    kv_cache: torch.Tensor,
    block_table_row: torch.Tensor,
    kv_len: int,
    head_dim: int,
    R_mat: torch.Tensor,
    preset: ManifoldPreset,
    anchor_dc_slab: torch.Tensor,
    *,
    R_k_inv_mat: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
    sink_k: torch.Tensor | None = None,
    sink_v: torch.Tensor | None = None,
    blk_to_sink: torch.Tensor | None = None,
    rotated_space: bool = False,
    macro_period: int = ANCHOR_MACRO_PERIOD,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize a `P=16` Causal Anchor-Page sequence using `anchor_dc_slab`."""
    _, page_size, Hk, _ = kv_cache.shape
    if kv_len <= 0:
        empty = torch.empty((0, Hk, head_dim), device=kv_cache.device, dtype=out_dtype)
        return empty, empty.clone()
    if int(kv_cache.shape[0]) <= 0:
        z = torch.zeros((kv_len, Hk, head_dim), device=kv_cache.device, dtype=out_dtype)
        return z, z.clone()
    slab_tok = resolve_dequant_slab_tokens(
        block_size=page_size, requested=4096, num_kv_heads=Hk, head_size=head_dim
    )
    if kv_len > slab_tok:
        k_out = torch.empty((kv_len, Hk, head_dim), device=kv_cache.device, dtype=out_dtype)
        v_out = torch.empty_like(k_out)
        for s0 in range(0, kv_len, slab_tok):
            s1 = min(s0 + slab_tok, kv_len)
            ks, vs = manifold_anchor_page_dequant_slice(
                kv_cache,
                block_table_row,
                s0,
                s1,
                head_dim,
                R_mat,
                preset,
                anchor_dc_slab,
                R_k_inv_mat=R_k_inv_mat,
                out_dtype=out_dtype,
                sink_k=sink_k,
                sink_v=sink_v,
                blk_to_sink=blk_to_sink,
                rotated_space=rotated_space,
                macro_period=macro_period,
            )
            k_out[s0:s1].copy_(ks)
            v_out[s0:s1].copy_(vs)
        return k_out, v_out
    layout = anchor_page_layout(head_dim, preset, page_size=page_size)
    kp, vp = (head_dim * preset.k_bits) // 8, (head_dim * preset.v_bits) // 8
    kv_sub4d = as_planar_subblocks(kv_cache, page_size)
    eff_macro = max(1, int(macro_period))
    n_pages = (kv_len + page_size - 1) // page_size
    bt_len = int(block_table_row.shape[0])
    num_kv_blks = int(kv_cache.shape[0])
    num_adc_blks = int(anchor_dc_slab.shape[0])
    page_range = torch.arange(n_pages, device=kv_cache.device)
    bt_in = page_range < bt_len
    pr_safe = page_range.clamp(0, max(0, bt_len - 1))
    blks_raw = (
        torch.where(bt_in, block_table_row[pr_safe].long(), torch.full_like(pr_safe, -1))
        if bt_len > 0
        else torch.full_like(pr_safe, -1)
    )
    blk_ok = (blks_raw >= 0) & (blks_raw < num_kv_blks)
    blks = torch.where(blk_ok, blks_raw, torch.zeros_like(blks_raw))
    anc_logical = (page_range // eff_macro) * eff_macro
    anc_bt_in = anc_logical < bt_len
    al_safe = anc_logical.clamp(0, max(0, bt_len - 1))
    phys_ancs_raw = (
        torch.where(anc_bt_in, block_table_row[al_safe].long(), torch.full_like(al_safe, -1))
        if bt_len > 0
        else torch.full_like(al_safe, -1)
    )
    anc_ok = (phys_ancs_raw >= 0) & (phys_ancs_raw < num_adc_blks)
    phys_ancs = torch.where(anc_ok, phys_ancs_raw, torch.zeros_like(phys_ancs_raw))
    raw = kv_sub4d[blks, 0]  # [n_pages, Hk, sub_bytes]
    k_raw = raw[:, :, layout["k_codes"][0] : layout["k_codes"][1]].reshape(
        n_pages, Hk, page_size, kp
    )
    v_raw = raw[:, :, layout["v_codes"][0] : layout["v_codes"][1]].reshape(
        n_pages, Hk, page_size, vp
    )
    if preset.is_s4d_k:
        k_q = s4d_decode_4d(k_raw)
    else:
        cb_k = get_lloyd_max_codebook(preset.k_bits, kv_cache.device)[0]
        k_q = cb_k[unpack_bits(k_raw, preset.k_bits, head_dim)]
    if preset.is_s4d_v:
        v_q = s4d_decode_4d(v_raw)
    else:
        cb_v = get_lloyd_max_codebook(preset.v_bits, kv_cache.device)[0]
        v_q = cb_v[unpack_bits(v_raw, preset.v_bits, head_dim)]
    k_sc, g_k = unpack_scale_gate_u16(
        raw[:, :, layout["k_sc"][0] : layout["k_sc"][1]]
        .contiguous()
        .view(torch.uint16)
        .reshape(n_pages, Hk, page_size)
    )
    v_sc, g_v = unpack_scale_gate_u16(
        raw[:, :, layout["v_sc"][0] : layout["v_sc"][1]]
        .contiguous()
        .view(torch.uint16)
        .reshape(n_pages, Hk, page_size)
    )
    if num_adc_blks > 0:
        anc_m = anc_ok.view(n_pages, 1, 1)
        k_mu = torch.where(anc_m, anchor_dc_slab[phys_ancs, :, 0, :].float(), 0.0)
        v_mu = torch.where(anc_m, anchor_dc_slab[phys_ancs, :, 1, :].float(), 0.0)
    else:
        k_mu = torch.zeros((n_pages, Hk, head_dim), device=kv_cache.device, dtype=torch.float32)
        v_mu = torch.zeros((n_pages, Hk, head_dim), device=kv_cache.device, dtype=torch.float32)
    blk_m = blk_ok.view(n_pages, 1, 1, 1)
    k_rot = (
        torch.where(
            blk_m,
            k_q * k_sc.unsqueeze(-1)
            + torch.where(g_k.unsqueeze(-1) > 0.0, k_mu.unsqueeze(2), 0.0),
            0.0,
        )
        .transpose(1, 2)
        .reshape(n_pages * page_size, Hk, head_dim)[:kv_len]
        .contiguous()
    )
    v_rot = (
        torch.where(
            blk_m,
            v_q * v_sc.unsqueeze(-1)
            + torch.where(g_v.unsqueeze(-1) > 0.0, v_mu.unsqueeze(2), 0.0),
            0.0,
        )
        .transpose(1, 2)
        .reshape(n_pages * page_size, Hk, head_dim)[:kv_len]
        .contiguous()
    )
    if sink_k is not None and sink_v is not None and blk_to_sink is not None and bt_len > 0:
        blk0 = int(block_table_row[0].item())
        s_slot = int(blk_to_sink[blk0].item()) if 0 <= blk0 < blk_to_sink.numel() else -1
        if 0 <= s_slot < int(sink_k.shape[0]):
            ns = min(NUM_EXACT_SINKS, kv_len)
            k_rot[:ns] = sink_k[s_slot, :ns].float()
            v_rot[:ns] = sink_v[s_slot, :ns].float()
    if rotated_space:
        return k_rot.to(out_dtype), v_rot.to(out_dtype)
    R_T = _cast_r_t(R_mat, kv_cache.device, torch.float32)
    R_k_inv = (
        R_k_inv_mat.to(device=kv_cache.device, dtype=torch.float32)
        if R_k_inv_mat is not None
        else R_T
    )
    return torch.matmul(k_rot, R_k_inv).to(out_dtype), torch.matmul(v_rot, R_T).to(out_dtype)


def _nested_encode_rotated_tensors(
    k_rot: torch.Tensor,
    v_rot: torch.Tensor,
    *,
    sink_mask: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Encode already-rotated `(k_rot, v_rot)` `[P, Hk, D]` into standalone 2-plane tensors."""
    P, Hk, D = k_rot.shape
    dev = k_rot.device
    if P == 0:
        empty_c = torch.empty((0, Hk, D // 4), device=dev, dtype=torch.uint8)
        empty_s16 = torch.empty((0, Hk), device=dev, dtype=torch.uint16)
        empty_f16 = torch.empty((0, Hk), device=dev, dtype=torch.float16)
        zero_mu = torch.zeros((Hk, D), device=dev, dtype=torch.float16)
        return (
            empty_c,
            empty_c.clone(),
            empty_s16,
            empty_s16.clone(),
            zero_mu,
            zero_mu.clone(),
            empty_c.clone(),
            empty_f16,
            empty_c.clone(),
            empty_f16.clone(),
        )
    k_rf = torch.nan_to_num(k_rot.float(), nan=0.0, posinf=65504.0, neginf=-65504.0)
    v_rf = torch.nan_to_num(v_rot.float(), nan=0.0, posinf=65504.0, neginf=-65504.0)
    # Compose ~sink_mask AND independent >3x K/V outlier filtering (fixes Block-0 if/elif bypass)
    kn = k_rf.square().sum(dim=-1).sqrt()
    vn = v_rf.square().sum(dim=-1).sqrt()
    if sink_mask is not None:
        ns_1d = ~sink_mask.to(device=dev, dtype=torch.bool)
        ns_2d = ns_1d.unsqueeze(-1).expand(P, Hk)
        kn_m = kn.masked_fill(~ns_2d, float("nan"))
        med_k = torch.nanmedian(kn_m, dim=0, keepdim=True).values
        med_k = torch.where(torch.isfinite(med_k), med_k, kn.median(dim=0, keepdim=True).values).clamp_min(1e-6)
        mk_in = ns_2d & torch.isfinite(kn) & (kn <= 3.0 * med_k)
        mk = torch.where(mk_in.any(dim=0, keepdim=True), mk_in, ns_2d).unsqueeze(-1)
        vn_m = vn.masked_fill(~ns_2d, float("nan"))
        med_v = torch.nanmedian(vn_m, dim=0, keepdim=True).values
        med_v = torch.where(torch.isfinite(med_v), med_v, vn.median(dim=0, keepdim=True).values).clamp_min(1e-6)
        mv_in = ns_2d & torch.isfinite(vn) & (vn <= 3.0 * med_v)
        mv = torch.where(mv_in.any(dim=0, keepdim=True), mv_in, ns_2d).unsqueeze(-1)
    else:
        med_k = kn.median(dim=0, keepdim=True).values.clamp_min(1e-6)
        mk_in = torch.isfinite(kn) & (kn <= 3.0 * med_k)
        mk = torch.where(mk_in.any(dim=0, keepdim=True), mk_in, torch.ones_like(mk_in)).unsqueeze(-1)
        med_v = vn.median(dim=0, keepdim=True).values.clamp_min(1e-6)
        mv_in = torch.isfinite(vn) & (vn <= 3.0 * med_v)
        mv = torch.where(mv_in.any(dim=0, keepdim=True), mv_in, torch.ones_like(mv_in)).unsqueeze(-1)
    cnt_k = mk.float().sum(dim=0).clamp_min(1.0)
    cnt_v = mv.float().sum(dim=0).clamp_min(1.0)
    k_mu = (
        torch.nan_to_num(torch.where(mk, k_rf, 0.0).sum(dim=0) / cnt_k, nan=0.0, posinf=65504.0, neginf=-65504.0)
        .clamp(-65504.0, 65504.0)
        .to(torch.float16)
        .contiguous()
    )
    v_mu = (
        torch.nan_to_num(torch.where(mv, v_rf, 0.0).sum(dim=0) / cnt_v, nan=0.0, posinf=65504.0, neginf=-65504.0)
        .clamp(-65504.0, 65504.0)
        .to(torch.float16)
        .contiguous()
    )
    kd, vd = k_rf - k_mu.float().unsqueeze(0), v_rf - v_mu.float().unsqueeze(0)
    gk = (kd.square().sum(dim=-1) < k_rf.square().sum(dim=-1)).to(torch.uint8)
    gv = (vd.square().sum(dim=-1) < v_rf.square().sum(dim=-1)).to(torch.uint8)
    yk = torch.where(gk.unsqueeze(-1).bool(), kd, k_rf)
    yv = torch.where(gv.unsqueeze(-1).bool(), vd, v_rf)

    def _enc_plane(y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        y_c = torch.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
        codes = s4d_encode_4d_cosine_optimal(y_c)
        q_z = s4d_decode_4d(codes)
        sc_ols = (y_c * q_z).sum(dim=-1, keepdim=True).clamp_min(0.0) / q_z.square().sum(dim=-1, keepdim=True).add(1e-12)
        return codes, sc_ols.squeeze(-1), q_z

    kc0, ksc0_ols, qk0 = _enc_plane(yk)
    vc0, vsc0_ols, qv0 = _enc_plane(yv)
    # Quantize Plane-0 scales to stored FP16 BEFORE computing Plane-1 residuals so
    # Plane-0 FP16 rounding/clamping error is absorbed into Plane 1 (parity with codec.py!).
    k_sc0_u16 = pack_scale_gate_u16(ksc0_ols, gk).contiguous()
    v_sc0_u16 = pack_scale_gate_u16(vsc0_ols, gv).contiguous()
    ksc0_eff, _ = unpack_scale_gate_u16(k_sc0_u16)
    vsc0_eff, _ = unpack_scale_gate_u16(v_sc0_u16)
    yk0 = qk0 * ksc0_eff.unsqueeze(-1)
    yv0 = qv0 * vsc0_eff.unsqueeze(-1)
    ek, ev = yk - yk0, yv - yv0
    kc1, ksc1_ols, qk1 = _enc_plane(ek)
    vc1, vsc1_ols, _ = _enc_plane(ev)

    # Apply Prop 1(1) exact projection correction on combined 4-bit key residual
    # matching codec.encode_nested_subblock's [0, 2*s1_ols] Proj-Exact clamp.
    yk_sq = yk.square().sum(dim=-1)
    yk_dot_yk0 = (yk * yk0).sum(dim=-1)
    yk_dot_qk1 = (yk * qk1).sum(dim=-1)
    ksc1_proj = torch.where(
        (yk_sq > 1e-12) & (yk_dot_qk1 > 1e-9),
        (yk_sq - yk_dot_yk0) / yk_dot_qk1.clamp_min(1e-12),
        ksc1_ols,
    )
    ksc1_adj = torch.clamp(ksc1_proj, min=torch.zeros_like(ksc1_ols), max=2.0 * ksc1_ols)

    ksc1_f16 = (
        torch.nan_to_num(ksc1_adj, nan=0.0, posinf=65504.0, neginf=0.0)
        .clamp(0.0, 65504.0)
        .to(torch.float16)
        .contiguous()
    )
    vsc1_f16 = (
        torch.nan_to_num(vsc1_ols, nan=0.0, posinf=65504.0, neginf=0.0)
        .clamp(0.0, 65504.0)
        .to(torch.float16)
        .contiguous()
    )
    return (
        kc0.contiguous(),
        vc0.contiguous(),
        k_sc0_u16,
        v_sc0_u16,
        k_mu,
        v_mu,
        kc1.contiguous(),
        ksc1_f16,
        vc1.contiguous(),
        vsc1_f16,
    )


def manifold_nested_encode_rotated_block(
    k_rot: torch.Tensor,
    v_rot: torch.Tensor,
    *,
    sink_mask: torch.Tensor | None = None,
) -> object:
    """Encode already-rotated `(k_rot, v_rot)` `[P, Hk, D]` directly into a 2-plane
    `NestedBlockEncoding` (zero extra rotation GEMMs on tail-flush / staging seals)."""
    from gigakv.codec import (
        NestedBlockEncoding,
        NestedPlane0Block,
        NestedPlane1Side,
    )
    from gigakv.layout import NestedLayoutConfig

    P, _, D = k_rot.shape
    (
        kc0,
        vc0,
        k_sc0_u16,
        v_sc0_u16,
        k_mu,
        v_mu,
        kc1,
        ksc1_f16,
        vc1,
        vsc1_f16,
    ) = _nested_encode_rotated_tensors(k_rot, v_rot, sink_mask=sink_mask)
    cfg = NestedLayoutConfig(head_dim=int(D), sub_block=int(P))
    p0 = NestedPlane0Block(
        k_codes0=kc0,
        v_codes0=vc0,
        k_sc0=k_sc0_u16,
        v_sc0=v_sc0_u16,
        k_mu=k_mu,
        v_mu=v_mu,
        length=int(P),
    )
    p1_k = NestedPlane1Side(codes1=kc1, sc1=ksc1_f16, length=int(P))
    p1_v = NestedPlane1Side(codes1=vc1, sc1=vsc1_f16, length=int(P))
    return NestedBlockEncoding(plane0=p0, plane1_k=p1_k, plane1_v=p1_v, config=cfg)


def manifold_nested_encode_page(
    k_page: torch.Tensor,
    v_page: torch.Tensor,
    R_mat: torch.Tensor,
    *,
    R_k_mat: torch.Tensor | None = None,
    sink_mask: torch.Tensor | None = None,
    dual_band_carrier: object | None = None,
    start_pos: int = 0,
    positions: torch.Tensor | None = None,
    absorbed_rv: bool = False,
    as_block: bool = False,
) -> dict[str, torch.Tensor] | object:
    """Encode one `[P, Hk, D]` page into 2-plane `Manifold-Nested` (`S4D-2b + S4D-2b`).

    Plane 0 (`76 B/h/t`): `k_codes0, v_codes0, k_sc0 (OLS + DC gate), v_sc0, k_mu, v_mu`.
    Plane 1-K (`34 B/h/t`): `k_codes1, k_sc1` (residual refinement, combined Prop 1(1) key scale).
    Plane 1-V (`34 B/h/t`): `v_codes1, v_sc1` (residual refinement).
    Aligned with `TIER_K4V4=0 (144 B)`, `TIER_K4V2=1 (110 B)`, `TIER_K2V2=2 (76 B)`.

    When `as_block=True`, returns a `NestedBlockEncoding` whose `plane1_v` and `plane1_k`
    slabs are physically separable GPU/CPU tensors directly compatible with
    `codec.decode_nested_subblock` and `codec.demote_nested_block`.
    """
    P, _, D = k_page.shape
    k_eff = k_page
    if _is_dual_band_active(dual_band_carrier):
        pos = (
            positions.to(device=k_page.device, dtype=torch.int64)
            if positions is not None
            else torch.arange(
                int(start_pos), int(start_pos) + P, device=k_page.device, dtype=torch.int64
            )
        )
        k_eff = _strip_dual_band_keys(k_page, pos, dual_band_carrier)
    R_k_eff = R_k_mat if R_k_mat is not None else R_mat
    k_rot, v_rot = _rotate_kv_pair(
        k_eff, v_page, R_k_eff, R_mat, torch.float32, absorbed_rv=absorbed_rv
    )
    if as_block:
        return manifold_nested_encode_rotated_block(k_rot, v_rot, sink_mask=sink_mask)
    (
        kc0,
        vc0,
        k_sc0_u16,
        v_sc0_u16,
        k_mu,
        v_mu,
        kc1,
        ksc1_f16,
        vc1,
        vsc1_f16,
    ) = _nested_encode_rotated_tensors(k_rot, v_rot, sink_mask=sink_mask)
    return {
        "k_codes0": kc0,
        "v_codes0": vc0,
        "k_sc0": k_sc0_u16,
        "v_sc0": v_sc0_u16,
        "k_mu": k_mu,
        "v_mu": v_mu,
        "k_codes1": kc1,
        "k_sc1": ksc1_f16.view(torch.uint16),
        "v_codes1": vc1,
        "v_sc1": vsc1_f16.view(torch.uint16),
    }


def manifold_nested_dequant_page(
    page: dict[str, torch.Tensor] | object,
    tier: int,
    R_mat: torch.Tensor,
    *,
    R_k_inv_mat: torch.Tensor | None = None,
    rotated_space: bool = False,
    out_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reconstruct one `Manifold-Nested` page (`NestedBlockEncoding` or `dict`) at
    `tier in {TIER_K4V4=0, TIER_K4V2=1, TIER_K2V2=2}`.

    Bit-exact with `codec.decode_nested_subblock` for `NestedBlockEncoding`.
    Applies exact closed-form debiasing multiplier `S4D_DEBIASED_GAIN = 1/(1-0.0986)`
    to Base-only Keys when Plane 1-K is absent (`tier == TIER_K2V2`).
    """
    if hasattr(page, "plane0"):
        p0 = page.plane0  # type: ignore[attr-defined]
        k_sc0, g_k = unpack_scale_gate_u16(p0.k_sc0)
        v_sc0, g_v = unpack_scale_gate_u16(p0.v_sc0)
        k_q0 = s4d_decode_4d(p0.k_codes0)
        v_q0 = s4d_decode_4d(p0.v_codes0)
        p1_k = getattr(page, "plane1_k", None)
        p1_v = getattr(page, "plane1_v", None)
        has_k1 = (tier in (TIER_K4V4, TIER_K4V2)) and (p1_k is not None)
        has_v1 = (tier == TIER_K4V4) and (p1_v is not None)
        if has_k1:
            k_res = k_q0 * k_sc0.unsqueeze(-1) + s4d_decode_4d(p1_k.codes1) * p1_k.sc1.float().unsqueeze(-1)
        else:
            k_res = k_q0 * (k_sc0 * S4D_DEBIASED_GAIN).unsqueeze(-1)
        if has_v1:
            v_res = v_q0 * v_sc0.unsqueeze(-1) + s4d_decode_4d(p1_v.codes1) * p1_v.sc1.float().unsqueeze(-1)
        else:
            v_res = v_q0 * v_sc0.unsqueeze(-1)
        k_mu = p0.k_mu
        v_mu = p0.v_mu
    else:
        assert isinstance(page, dict)
        k_sc0, g_k = unpack_scale_gate_u16(page["k_sc0"])
        v_sc0, g_v = unpack_scale_gate_u16(page["v_sc0"])
        k_q0 = s4d_decode_4d(page["k_codes0"])
        v_q0 = s4d_decode_4d(page["v_codes0"])
        has_k1 = (tier in (TIER_K4V4, TIER_K4V2)) and ("k_codes1" in page) and (page["k_codes1"] is not None)
        has_v1 = (tier == TIER_K4V4) and ("v_codes1" in page) and (page["v_codes1"] is not None)
        if has_k1:
            k_sc1_raw = page["k_sc1"]
            k_sc1 = k_sc1_raw.float() if k_sc1_raw.dtype == torch.float16 else unpack_scale_gate_u16(k_sc1_raw)[0]
            k_res = k_q0 * k_sc0.unsqueeze(-1) + s4d_decode_4d(page["k_codes1"]) * k_sc1.unsqueeze(-1)
        else:
            k_res = k_q0 * (k_sc0 * S4D_DEBIASED_GAIN).unsqueeze(-1)
        if has_v1:
            v_sc1_raw = page["v_sc1"]
            v_sc1 = v_sc1_raw.float() if v_sc1_raw.dtype == torch.float16 else unpack_scale_gate_u16(v_sc1_raw)[0]
            v_res = v_q0 * v_sc0.unsqueeze(-1) + s4d_decode_4d(page["v_codes1"]) * v_sc1.unsqueeze(-1)
        else:
            v_res = v_q0 * v_sc0.unsqueeze(-1)
        k_mu = page["k_mu"]
        v_mu = page["v_mu"]
    k_rot = k_res + torch.where(g_k.unsqueeze(-1) > 0.0, k_mu.float().unsqueeze(0), 0.0)
    v_rot = v_res + torch.where(g_v.unsqueeze(-1) > 0.0, v_mu.float().unsqueeze(0), 0.0)
    if rotated_space:
        return k_rot.to(out_dtype), v_rot.to(out_dtype)
    R_T = _cast_r_t(R_mat, k_rot.device, torch.float32)
    R_k_inv = (
        R_k_inv_mat.to(device=k_rot.device, dtype=torch.float32)
        if R_k_inv_mat is not None
        else R_T
    )
    return torch.matmul(k_rot, R_k_inv).to(out_dtype), torch.matmul(v_rot, R_T).to(out_dtype)


def manifold_nested_decode_attention(
    query: torch.Tensor,
    pages: list[dict[str, torch.Tensor] | object],
    page_tiers: list[int],
    R_mat: torch.Tensor,
    scale: float,
    *,
    R_q_mat: torch.Tensor | None = None,
    dual_band_carrier: object | None = None,
    pos_offset: int = 0,
    absorbed_rv: bool = False,
    kv_len: int | None = None,
    tail_k_rot: torch.Tensor | None = None,
    tail_v_rot: torch.Tensor | None = None,
    exact_sink_k: torch.Tensor | None = None,
    exact_sink_v: torch.Tensor | None = None,
    sliding_window: int | None = None,
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bounded-memory tiled online-softmax decode attention over mixed-tier
    `Manifold-Nested` pages (`K4V4`/`K4V2`/`K2V2`) with optional exact recent tail,
    exact BF16 sinks, Dual-Band DC, absorbed `R_v`, sliding window, and learned
    attention sink logits.

    Processes pages in strictly bounded `<= 16 MiB` slabs with GQA grouped matmul
    (zero `O(kv_len)` `torch.cat` and zero `repeat_interleave`!).
    """
    Hq, D = query.shape
    dev = query.device
    if len(pages) != len(page_tiers):
        raise ValueError(
            f"len(pages)={len(pages)} must equal len(page_tiers)={len(page_tiers)}"
        )
    if kv_len is not None and int(kv_len) <= 0:
        return torch.zeros_like(query)
    has_tail = tail_k_rot is not None and tail_v_rot is not None and tail_k_rot.shape[0] > 0
    if not pages and not has_tail:
        return torch.zeros_like(query)
    R_q = _cast_r(R_q_mat if R_q_mat is not None else R_mat, dev, torch.float32)
    q_rot = torch.matmul(query.float().unsqueeze(0), R_q).squeeze(0)  # [Hq, D]
    db_active = _is_dual_band_active(dual_band_carrier) and dual_band_carrier is not None

    # Determine page token lengths without materializing all pages at once
    page_lens: list[int] = []
    for p in pages:
        if hasattr(p, "plane0"):
            page_lens.append(int(p.plane0.k_codes0.shape[0]))  # type: ignore[attr-defined]
        else:
            page_lens.append(int(p["k_codes0"].shape[0]))  # type: ignore[index]
    tail_len = int(tail_k_rot.shape[0]) if (has_tail and tail_k_rot is not None) else 0
    total_avail = sum(page_lens) + tail_len
    eff_total = min(total_avail, int(kv_len)) if kv_len is not None else total_avail
    if eff_total <= 0:
        return torch.zeros_like(query)
    sw = int(sliding_window) if (sliding_window is not None and sliding_window > 0) else 0
    win_start = max(0, eff_total - sw) if sw > 0 else 0

    if sinks is not None:
        m_i = sinks.to(device=dev, dtype=torch.float32).reshape(Hq).clone()
        l_i = torch.ones((Hq,), device=dev, dtype=torch.float32)
    else:
        m_i = torch.full((Hq,), float("-inf"), device=dev, dtype=torch.float32)
        l_i = torch.zeros((Hq,), device=dev, dtype=torch.float32)
    acc = torch.zeros((Hq, D), device=dev, dtype=torch.float32)

    q_rot_g: torch.Tensor | None = None
    Hk_cached: int | None = None
    G_cached: int = 1

    def _attend_chunk(k_c: torch.Tensor, v_c: torch.Tensor, pos0: int) -> None:
        nonlocal m_i, l_i, acc, q_rot_g, Hk_cached, G_cached
        c_len = int(k_c.shape[0])
        if c_len <= 0:
            return
        # Apply exact BF16 sinks if this chunk overlaps [0 .. exact_sink_k.shape[0])
        if (
            exact_sink_k is not None
            and exact_sink_v is not None
            and pos0 < int(exact_sink_k.shape[0])
        ):
            s_hi = min(int(exact_sink_k.shape[0]), pos0 + c_len)
            ns = s_hi - pos0
            if ns > 0:
                k_c = k_c.clone()
                v_c = v_c.clone()
                k_c[:ns] = torch.nan_to_num(
                    exact_sink_k[pos0:s_hi].to(device=dev, dtype=torch.float32),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
                v_c[:ns] = torch.nan_to_num(
                    exact_sink_v[pos0:s_hi].to(device=dev, dtype=torch.float32),
                    nan=0.0,
                    posinf=0.0,
                    neginf=0.0,
                )
        Hk_c = int(k_c.shape[1])
        if Hk_cached is None:
            G_cached = _validate_gqa(Hq, Hk_c)
            Hk_cached = Hk_c
            q_rot_g = q_rot.view(Hk_c, G_cached, D)
        assert q_rot_g is not None
        # Zero-copy GQA grouped bmm: [Hk, G, D] @ [Hk, D, c_len] -> [Hk, G, c_len] -> [Hq, c_len]
        k_t = k_c.permute(1, 2, 0)  # [Hk, D, c_len]
        logits = torch.bmm(q_rot_g, k_t).reshape(Hq, c_len) * float(scale)
        if db_active and dual_band_carrier is not None:
            dz_db = dual_band_carrier_logit_addback_heads(
                query, dual_band_carrier, int(pos_offset) + pos0, c_len
            )
            logits = logits + dz_db * float(scale)
        m_new = torch.maximum(m_i, logits.amax(dim=-1))
        fin = torch.isfinite(m_new)
        alpha = torch.where(fin, torch.exp(m_i - torch.where(fin, m_new, 0.0)), torch.zeros_like(m_i))
        p = torch.where(
            fin.unsqueeze(-1),
            torch.exp(logits - torch.where(fin, m_new, 0.0).unsqueeze(-1)),
            torch.zeros_like(logits),
        )
        # Zero-copy GQA PV: [Hk, G, c_len] @ [Hk, c_len, D] -> [Hq, D]
        pv = torch.bmm(p.view(Hk_c, G_cached, c_len), v_c.transpose(0, 1)).reshape(Hq, D)
        l_i = l_i * alpha + p.sum(dim=-1)
        acc = acc * alpha.unsqueeze(-1) + pv
        m_i = m_new

    cur_pos = 0
    for page, tier, p_len in zip(pages, page_tiers, page_lens):
        p_end = cur_pos + p_len
        ov_lo = max(cur_pos, win_start)
        ov_hi = min(p_end, eff_total)
        if ov_lo < ov_hi:
            kp, vp = manifold_nested_dequant_page(
                page, tier, R_mat, rotated_space=True, out_dtype=torch.float32
            )
            _attend_chunk(kp[ov_lo - cur_pos : ov_hi - cur_pos], vp[ov_lo - cur_pos : ov_hi - cur_pos], ov_lo)
        cur_pos = p_end
        if cur_pos >= eff_total:
            break

    if has_tail and cur_pos < eff_total and tail_k_rot is not None and tail_v_rot is not None:
        t_end = cur_pos + tail_len
        ov_lo = max(cur_pos, win_start)
        ov_hi = min(t_end, eff_total)
        if ov_lo < ov_hi:
            kt = tail_k_rot[ov_lo - cur_pos : ov_hi - cur_pos].to(device=dev, dtype=torch.float32)
            vt = tail_v_rot[ov_lo - cur_pos : ov_hi - cur_pos].to(device=dev, dtype=torch.float32)
            _attend_chunk(kt, vt, ov_lo)

    ob_rot = acc / l_i.clamp_min(1e-12).unsqueeze(-1)
    if absorbed_rv:
        return ob_rot.to(query.dtype)
    R_vT = _cast_r_t(R_mat, dev, torch.float32)
    return torch.matmul(ob_rot, R_vT).to(query.dtype)


def dual_band_phase_reanchored(
    pos_base: int,
    n_steps: int,
    omega: torch.Tensor,
    out_device: torch.device | str | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP64 phase-reanchored `(cos(w*pos), sin(w*pos))` over `[pos_base .. pos_base+n_steps)`.

    Computes `((pos_base + step) * omega) mod 2pi` in FP64 (running on CPU when the
    target accelerator lacks native FP64, e.g. Intel Arc XPU or MPS, without moving
    `omega` to a non-FP64 device in FP64) so unit-circle drift stays `< 1e-6` for
    arbitrary `n_steps` (including `n_steps >= 1_048_576`) and `pos_base >= 2^23`.
    """
    out_dev = (
        _canon_device(out_device)
        if out_device is not None
        else _canon_device(omega.device)
    )
    M = int(omega.numel())
    if n_steps <= 0:
        empty = torch.empty((0, M), device=out_dev, dtype=torch.float32)
        return empty, empty.clone()
    calc_dev = out_dev if _device_supports_fp64(out_dev) else torch.device("cpu")
    w_src = omega.detach()
    if _canon_device(w_src.device) != calc_dev:
        w_src = w_src.to(device=calc_dev)
    if w_src.dtype != torch.float64:
        w_src = w_src.to(dtype=torch.float64)
    w64 = w_src.reshape(1, M)
    two_pi = 2.0 * math.pi
    us = torch.empty((n_steps, M), device=out_dev, dtype=torch.float32)
    vs = torch.empty((n_steps, M), device=out_dev, dtype=torch.float32)
    # Chunk in <= 4096-step blocks so memory stays O(1) even at n_steps = 1_048_576
    chunk = 4096
    for off in range(0, n_steps, chunk):
        cnt = min(chunk, n_steps - off)
        pos64 = (
            torch.arange(cnt, device=calc_dev, dtype=torch.float64)
            + float(pos_base + off)
        ).unsqueeze(1)
        theta = torch.remainder(pos64 * w64, two_pi)
        u_c = torch.cos(theta).to(torch.float32)
        v_c = torch.sin(theta).to(torch.float32)
        us[off : off + cnt].copy_(u_c.to(out_dev) if calc_dev != out_dev else u_c)
        vs[off : off + cnt].copy_(v_c.to(out_dev) if calc_dev != out_dev else v_c)
    return us, vs


def dual_band_carrier_logit_addback(
    q_postrope: torch.Tensor,
    c_fast: torch.Tensor,
    omega_fast: torch.Tensor,
    pos_base: int,
    n_steps: int,
) -> torch.Tensor:
    """Exact phase-reanchored fast-band carrier logit add-back over `[pos_base .. pos_base+n_steps)`.

    Args:
        q_postrope: `[..., 2 * M_fast]` post-RoPE query fast-band slice (interleaved pairs).
        c_fast: `[2 * M_fast]` canonical fast-band carrier vector.
        omega_fast: `[M_fast]` angular frequencies for the fast band.
        pos_base: absolute starting token position (safe up to 900K+ via FP64 re-anchoring).
        n_steps: tokens in this sub-block/page (`16` or `64`).

    Returns:
        `[..., n_steps]` float32 exact carrier dot-product contribution `Delta z_t`.
    """
    qf = q_postrope.float()
    cf = c_fast.float().to(qf.device)
    q0, q1 = qf[..., 0::2], qf[..., 1::2]
    c0, c1 = cf[0::2], cf[1::2]
    a_q = q0 * c0 + q1 * c1
    b_q = -q0 * c1 + q1 * c0
    u, v = dual_band_phase_reanchored(
        pos_base, n_steps, omega_fast, out_device=qf.device
    )
    return torch.matmul(a_q, u.T) + torch.matmul(b_q, v.T)
