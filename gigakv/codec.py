"""ManifoldKV **v2** codec: rotate, centre per sub-block, Lloyd-Max quantise.

This is the pure-PyTorch reference implementation of the v2 wire format declared in
:mod:`manifold_kv.layout`.  It is the arithmetic the Triton kernels in
:mod:`manifold_kv.kernels` must reproduce, and it is deliberately written to run on
CPU so parity tests do not need a GPU.

Encoder, in order, per ``(sub_block, kv_head)`` buffer
======================================================
Let ``x`` be one 64-token sub-block of rotated Key (or Value) rows, shape
``(B=64, D)``, in float32.

1. **Rotate.**  ``x_rot = x @ R`` with ``R`` the frozen Haar-orthogonal matrix
   ``build_rotation(D, seed)``.  ``R`` is derived, never stored: the decoder rebuilds
   it from ``(head_dim, rotation_seed)``, so it costs 0 bytes.
2. **Sub-block DC mean.**  ``mu_b = FP16(mean_{t in B, t not sink} x_rot[t])``, one
   vector per sub-block per head (``2*D`` B, i.e. ``4`` B/token at ``D=128,
   B=64``).  Tokens at positions 0..3 (attention sinks) and, when no mask is given,
   tokens with ``||x_rot|| > 3 * median||x_rot||`` are excluded from the mean so a
   massive activation cannot drag the block centre with it.
3. **0-byte DC gate.**  ``g_t = 1[ ||x_rot[t] - mu_b||^2 < ||x_rot[t]||^2 ]`` and the
   quantised residual is ``y = x_rot - g_t * mu_b``.  ``g_t`` is stored in bit 15 of
   the per-token FP16 scale, which is free because a magnitude scale is
   non-negative.
4. **Lloyd-Max quantisation.**  ``y`` is normalised by its own RMS, matched against
   the fixed ``N(0, 1)`` Lloyd-Max codebook and stored as a ``k_bits``/``v_bits``
   index (see :mod:`manifold_kv.layout` for the packing).
5. **Scale.**  One FP16 magnitude per token per head.  Two estimators, both 0 extra
   bits, selected by the preset:

   * *exact projection* (Keys): ``s_t* = ||y||^2 / <y, c>`` — the value that makes
     ``<q, s_t* c> = <q, y>`` for the query direction the block was encoded for.
   * *OLS / debiased* (Values): ``s_t = <y, c> / ||c||^2``, optionally divided by
     ``1 - delta_bits`` to undo Lloyd-Max MSE shrinkage.

Decode is the exact inverse::

    x_rot = codebook[code] * scale + gate * mu_b        # in rotated space
    x     = x_rot @ R.T                                 # unrotate

``mu_b`` is FP16 on the wire, and the encoder also uses the *rounded* value for the
gate decision and the residual, so encode/decode agree bit-for-bit.
"""
from __future__ import annotations
from collections import OrderedDict
import threading

from dataclasses import dataclass, field
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch

from .lattice import (
    S4D_DEBIASED_GAIN,
    S4D_DELTA,
    quantize_s4d_2b_pp_rows,
    quantize_s4d_2b_rows,
    s4d_decode,
    s4d_encode_cosine_optimal,
)
from .layout import (
    CausalAnchorConfig,
    DEFAULT_HEAD_DIM,
    MLALayoutConfig,
    ManifoldKVConfig,
    NestedLayoutConfig,
    SUB_BLOCK,
    StateTierLayoutConfig,
    TIER_K2V2,
    TIER_K4V2,
    TIER_K4V4,
    pack_indices,
    subblock_layout,
    unpack_indices,
)

__all__ = [
    "DP_E4M3_ALPHA",
    "DP_E4M3_CENTROIDS",
    "LLOYD_MAX_CENTROIDS",
    "LM_DELTA",
    "SubblockEncoding",
    "build_rotation",
    "dc_gate_decision",
    "dc_subblock_mean",
    "decode",
    "decode_subblock",
    "dequant_torch",
    "dequantize_lloyd_max",
    "encode",
    "encode_subblock",
    "lloyd_max_codebook",
    "get_codebook_centroids",
    "resolve_vllm_codebook_kind",
    "prewarm_dual_band_carrier_tensors",
    "pack_scale_with_gate",
    "quantize_lloyd_max",
    "rotate",
    "subblock_from_bytes",
    "subblock_to_bytes",
    "unpack_scale_with_gate",
    "unrotate",
    # v4 P0: CS++ & online Value-coherence & S4D-2b++
    "compute_weight_cs_precond",
    "build_cs_rotations",
    "compute_online_value_coherence_scale",
    # v4 P0: Frequency-Split APC-Safe Dual-Band DC
    "DualBandCarrier",
    "DualBandSubblockEncoding",
    "rope_inv_freq",
    "dirichlet_attenuation",
    "select_fast_rope_pairs",
    "estimate_fast_carrier_from_bias",
    "estimate_fast_carrier_from_block0",
    "subtract_fast_carrier_post_rope",
    "add_fast_carrier_post_rope",
    "phase_recurrence_carrier_logits",
    "encode_subblock_dual_band",
    "decode_subblock_dual_band",
    # v4 P1: Causal Anchor-Page DC (P=16, M=4)
    "CausalAnchorPageEncoding",
    "CausalAnchorSequence",
    "encode_causal_anchor_pages",
    "decode_causal_anchor_pages",
    "causal_anchor_page_to_bytes",
    "causal_anchor_page_from_bytes",
    # v4 P2: Native 2-plane Manifold-Nested (S4D-2b + S4D-2b)
    "NestedPlane0Block",
    "NestedPlane1Side",
    "NestedBlockEncoding",
    "encode_nested_subblock",
    "decode_nested_subblock",
    "demote_nested_block",
    "nested_selective_attention",
    # v4 P3: Weight-Absorbed ManifoldKV-MLA & StateTier INT8 GDN Checkpoints
    "absorb_mla_rotation_weights",
    "MLABlockEncoding",
    "encode_mla_subblock",
    "decode_mla_subblock",
    "mla_attention_reference",
    "StateTierCheckpoint",
    "quantize_recurrent_state_int8",
    "dequantize_recurrent_state_int8",
]

#: Symmetric ``N(0, 1)`` Lloyd-Max centroids, ascending, as ``2**bits`` floats.
#:
#: Widths 1-4 are bit-identical to the values the v2 reference and the upstream
#: portable kernels carry (the 2-bit pair ``+-1.51041761`` / ``+-0.45278003`` is also
#: the constant baked into the zero-LUT algebraic 2-bit reconstruction, so changing a
#: digit here silently breaks Triton parity).  The 5-bit table is the published
#: 32-level Max-1960 solution (``+-0.0658897 ... +-3.2607325``); the rounded
#: transcription in ``mkv_superopt/reference.py`` (``+-0.0150 ... +-3.2630``) is *not*
#: used because it is a hand-rounded copy whose near-zero levels are ~2.4x off and
#: measurably worse.
LLOYD_MAX_CENTROIDS: Dict[int, Tuple[float, ...]] = {
    1: (-0.79788456, 0.79788456),
    2: (-1.51041761, -0.45278003, 0.45278003, 1.51041761),
    3: (
        -2.15194567,
        -1.34390927,
        -0.75600525,
        -0.24509416,
        0.24509416,
        0.75600525,
        1.34390927,
        2.15194567,
    ),
    4: (
        -2.73257845,
        -2.06901715,
        -1.61804917,
        -1.25623596,
        -0.94234389,
        -0.65675776,
        -0.38804775,
        -0.12839784,
        0.12839784,
        0.38804775,
        0.65675776,
        0.94234389,
        1.25623596,
        1.61804917,
        2.06901715,
        2.73257845,
    ),
    5: (
        -3.2607325,
        -2.6911196,
        -2.3177394,
        -2.0287284,
        -1.7872332,
        -1.5762281,
        -1.3863403,
        -1.2118044,
        -1.0487833,
        -0.8945651,
        -0.7471357,
        -0.6049336,
        -0.4666995,
        -0.3313783,
        -0.1980518,
        -0.0658897,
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

#: ``delta_b = E[(Z - Q_b(Z))^2]`` for ``Z ~ N(0, 1)``: the MSE a b-bit Lloyd-Max
#: quantiser cannot avoid, i.e. the shrinkage factor the OLS scale must undo.
#: Provably DP-optimal symmetric ``float8_e4m3fn`` codebooks (exact in FP32, FP16,
#: BF16, and E4M3FN) with zero-op scale-folding factor ``alpha``.
DP_E4M3_CENTROIDS: Dict[int, Tuple[float, ...]] = {
    2: (-1.25, -0.375, 0.375, 1.25),
    4: (
        -3.0,
        -2.25,
        -1.75,
        -1.375,
        -1.0,
        -0.6875,
        -0.40625,
        -0.140625,
        0.140625,
        0.40625,
        0.6875,
        1.0,
        1.375,
        1.75,
        2.25,
        3.0,
    ),
    5: (
        -4.5,
        -3.75,
        -3.25,
        -2.75,
        -2.5,
        -2.25,
        -2.0,
        -1.75,
        -1.5,
        -1.25,
        -1.0,
        -0.8125,
        -0.625,
        -0.4375,
        -0.25,
        -0.0859375,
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
    ),
}
DP_E4M3_ALPHA: Dict[int, float] = {2: 0.8275857, 4: 1.0915, 5: 1.3930}

LM_DELTA: Dict[int, float] = {
    1: 0.36338023,
    2: 0.11748021,
    3: 0.03454184,
    4: 0.00949744,
    5: 0.00250467,
}

_CB_CACHE: Dict[Tuple[int, str, str], Tuple[torch.Tensor, torch.Tensor]] = {}
_ROT_CACHE: "OrderedDict[Tuple[int, int], torch.Tensor]" = OrderedDict()
_ROT_CACHE_MAX = 32
_CACHE_LOCK = threading.RLock()


def clear_device_caches(device: Optional[torch.device] = None) -> None:
    """Clear cached GPU/CPU codebook & rotation tensors (e.g. on engine teardown / sleep / fork)."""
    dev_key = None if device is None else _canon_device_key(device)
    with _CACHE_LOCK:
        if dev_key is None:
            _CB_CACHE.clear()
            _ROT_CACHE.clear()
        else:
            for k in [k for k in _CB_CACHE if k[2] == dev_key]:
                _CB_CACHE.pop(k, None)


def _reset_caches_after_fork() -> None:
    """Re-initialize RLock in child process before clearing caches to avoid fork deadlock (#337 P1-5)."""
    global _CACHE_LOCK
    _CACHE_LOCK = threading.RLock()
    clear_device_caches()


if hasattr(os, "register_at_fork"):
    try:
        os.register_at_fork(after_in_child=_reset_caches_after_fork)
    except Exception:
        pass

_SCALE_CLAMP = 65504.0  # max finite FP16
_FP16_MIN_SUBNORMAL = 2.0 ** -24  # 5.960464477539063e-8, smallest non-zero FP16


def _canon_device_key(device: Optional[torch.device]) -> str:
    if device is None:
        return "cpu"
    dev = torch.device(device)
    if dev.type == "cuda":
        idx = dev.index
        if idx is None and torch.cuda.is_available():
            idx = int(torch.cuda.current_device())
        return f"cuda:{0 if idx is None else idx}"
    if dev.type == "xpu":
        idx = dev.index
        if idx is None and hasattr(torch, "xpu") and torch.xpu.is_available():
            idx = int(torch.xpu.current_device())
        return f"xpu:{0 if idx is None else idx}"
    return str(dev)


def _is_graph_capturing(device: Optional[torch.device]) -> bool:
    if device is None:
        return False
    dev = torch.device(device)
    if dev.type == "cuda":
        try:
            if dev.index is not None:
                with torch.cuda.device(dev):
                    return bool(torch.cuda.is_current_stream_capturing())
            return bool(torch.cuda.is_current_stream_capturing())
        except Exception:
            return False
    if dev.type == "xpu":
        try:
            fn = getattr(torch.xpu, "is_current_stream_capturing", None)
            if not callable(fn):
                return False
            if dev.index is not None and hasattr(torch.xpu, "device"):
                with torch.xpu.device(dev):
                    return bool(fn())
            return bool(fn())
        except Exception:
            return False
    return False


def _device_supports_fp64(device: Optional[torch.device]) -> bool:
    """True when ``device`` supports native ``torch.float64`` ops (False on Intel Arc XPU without FP64)."""
    if device is None:
        return True
    dev = torch.device(device)
    if dev.type == "cpu":
        return True
    if dev.type == "mps":
        return False
    if dev.type == "xpu":
        try:
            idx = dev.index if dev.index is not None else int(torch.xpu.current_device())
            props = torch.xpu.get_device_properties(idx)
            return bool(getattr(props, "has_fp64", False))
        except Exception:
            return False
    return True


def resolve_vllm_codebook_kind(bits: int) -> str:
    """Resolve the active codebook variant (``'lm'`` vs ``'dp_e4m3'``) matching ``vllm_ops.py`` env knobs."""
    b = int(bits)
    if b == 2:
        raw = os.environ.get("GIGAKV_2B_CODEBOOK", "dp2").strip().lower()
        return "lm" if raw in ("lm2", "lm", "continuous", "max1960", "legacy") else "dp_e4m3"
    if b == 4:
        raw = os.environ.get("GIGAKV_4B_CODEBOOK", "dp4").strip().lower()
        return "lm" if raw in ("lm4", "lm", "continuous", "max1960", "legacy") else "dp_e4m3"
    if b == 5:
        raw = os.environ.get("GIGAKV_5B_FP8_MMA", "0").strip().lower()
        return "dp_e4m3" if raw in ("1", "true", "yes", "on") else "lm"
    return "lm"


def _normalize_codebook_kind(bits: int, codebook: str) -> str:
    ck = str(codebook).strip().lower()
    if ck in ("lm", "canonical", "max1960", "lloyd_max"):
        return "lm"
    if ck in ("dp_e4m3", "dp", "e4m3", "dp2", "dp4", "dp5"):
        return "dp_e4m3" if int(bits) in DP_E4M3_CENTROIDS else "lm"
    if ck in ("vllm", "auto"):
        return resolve_vllm_codebook_kind(bits)
    raise ValueError(f"unknown codebook kind {codebook!r}; expected 'lm', 'dp_e4m3', or 'vllm'")


def get_codebook_centroids(bits: int, codebook: str = "lm") -> Tuple[float, ...]:
    """Return the ascending centroid tuple for ``bits`` under ``codebook`` (``'lm'|'dp_e4m3'|'vllm'``)."""
    b = int(bits)
    if b not in LLOYD_MAX_CENTROIDS:
        raise ValueError(
            f"unsupported bit width {b}; expected {sorted(LLOYD_MAX_CENTROIDS)}"
        )
    kind = _normalize_codebook_kind(b, codebook)
    if kind == "dp_e4m3" and b in DP_E4M3_CENTROIDS:
        return DP_E4M3_CENTROIDS[b]
    return LLOYD_MAX_CENTROIDS[b]


# ------------------------------------------------------------------- codebooks
def lloyd_max_codebook(
    bits: int,
    device: Optional[torch.device] = None,
    *,
    codebook: str = "lm",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return ``(centroids, thresholds)`` for a ``bits``-wide quantiser.

    Args:
        bits: 1..5.
        device: target device of the returned float32 tensors.
        codebook: ``'lm'`` (canonical N(0,1) Lloyd-Max, default), ``'dp_e4m3'``
            (exact E4M3FN-aligned DP2/DP4/DP5 with ``thresholds / alpha`` matching
            ``vllm_ops.py`` bit-for-bit), or ``'vllm'`` (follows active env knobs).

    Returns:
        ``centroids`` of shape ``(2**bits,)``, ascending; ``thresholds`` of shape
        ``(2**bits - 1,)``, the midpoints between neighbours (divided by ``alpha``
        for ``'dp_e4m3'``).
    """
    bits = int(bits)
    if bits not in LLOYD_MAX_CENTROIDS:
        raise ValueError(
            f"unsupported bit width {bits}; expected {sorted(LLOYD_MAX_CENTROIDS)}"
        )
    kind = _normalize_codebook_kind(bits, codebook)
    dev = torch.device("cpu") if device is None else torch.device(device)
    key = (bits, kind, _canon_device_key(dev))
    with _CACHE_LOCK:
        cached = _CB_CACHE.get(key)
    if cached is not None:
        return cached
    if kind == "dp_e4m3" and bits in DP_E4M3_CENTROIDS:
        with torch.inference_mode(False), torch.no_grad():
            centroids = torch.tensor(DP_E4M3_CENTROIDS[bits], dtype=torch.float32, device=dev)
            alpha = float(DP_E4M3_ALPHA[bits])
            thresholds = (0.5 * (centroids[:-1] + centroids[1:])) / alpha
    else:
        with torch.inference_mode(False), torch.no_grad():
            centroids = torch.tensor(LLOYD_MAX_CENTROIDS[bits], dtype=torch.float32, device=dev)
            thresholds = 0.5 * (centroids[:-1] + centroids[1:])
    res = (centroids.contiguous(), thresholds.contiguous())
    if not _is_graph_capturing(dev):
        with _CACHE_LOCK:
            _CB_CACHE[key] = res
    return res


def platform_fp8_dtype(
    device: Optional[Union[torch.device, str]] = None,
) -> Tuple[torch.dtype, float]:
    """Return platform-native FP8 E4M3 dtype and max finite range (#264 P0-2).

    - AMD ROCm CDNA3 MI300X/MI325X (``gfx94*``): ``(torch.float8_e4m3fnuz, 240.0)``
    - NVIDIA CUDA / AMD CDNA4 MI355X (``gfx95*``) / XPU / CPU: ``(torch.float8_e4m3fn, 448.0)``
    """
    is_hip = getattr(torch.version, "hip", None) is not None
    if is_hip and hasattr(torch, "float8_e4m3fnuz"):
        try:
            dev = None if device is None else torch.device(device)
            if (dev is None or dev.type == "cuda") and torch.cuda.is_available():
                idx = (
                    dev.index
                    if (dev is not None and dev.index is not None)
                    else int(torch.cuda.current_device())
                )
                arch = str(
                    getattr(torch.cuda.get_device_properties(idx), "gcnArchName", "") or ""
                ).lower()
                if "gfx94" in arch:
                    return torch.float8_e4m3fnuz, 240.0
        except Exception:  # noqa: BLE001
            pass
    dt = getattr(torch, "float8_e4m3fn", torch.uint8)
    return dt, 448.0


def quantize_lloyd_max(
    values: torch.Tensor, bits: int, *, codebook: str = "lm"
) -> torch.Tensor:
    """Nearest-centroid code for ``values`` (any shape) in ``0..2**bits-1``.

    Uses ``right=True`` so exact ``0.0`` maps to the positive inner centroid, matching
    every Triton store kernel (``z >= t`` / ``u < 0.0``).
    """
    _, thr = lloyd_max_codebook(bits, values.device, codebook=codebook)
    return torch.bucketize(values.contiguous(), thr, right=True)


def dequantize_lloyd_max(
    codes: torch.Tensor, bits: int, *, codebook: str = "lm"
) -> torch.Tensor:
    """Reconstruct the centroid of each code."""
    cb, _ = lloyd_max_codebook(bits, codes.device, codebook=codebook)
    return cb[codes.long()]


# -------------------------------------------------------------------- rotation
def build_rotation(
    head_dim: int = DEFAULT_HEAD_DIM,
    seed: int = 1337,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Frozen Haar-orthogonal rotation ``R`` of shape ``(D, D)``, float32.

    Built once from a seeded float64 QR of a Gaussian matrix with the column signs
    fixed (so it is deterministic across BLAS/LAPACK builds), then cached.  Applying
    it costs ``2 * D**2`` flops per token per head on CPU; the GPU path fuses it into
    the codec kernels and 0 bytes are stored.

    Args:
        head_dim: power of two >= 8.
        seed: ``config.rotation_seed``; the decoder must use the same value.
        device: target device.
    """
    D = int(head_dim)
    if D < 8 or (D & (D - 1)) != 0:
        raise ValueError(f"head_dim must be a power of two >= 8, got {D}")
    key = (D, int(seed))
    with _CACHE_LOCK:
        cached = _ROT_CACHE.get(key)
        if cached is not None:
            _ROT_CACHE.move_to_end(key)
    if cached is None:
        with torch.inference_mode(False), torch.no_grad():
            gen = torch.Generator(device="cpu").manual_seed(int(seed) + D)
            m = torch.randn((D, D), generator=gen, dtype=torch.float64)
            q, r = torch.linalg.qr(m)
            signs = torch.sign(torch.diagonal(r))
            signs[signs == 0] = 1.0
            q = q * signs.unsqueeze(0)
            cached = q.to(torch.float32).contiguous()
        with _CACHE_LOCK:
            _ROT_CACHE[key] = cached
            while len(_ROT_CACHE) > _ROT_CACHE_MAX:
                _ROT_CACHE.popitem(last=False)
    dev = torch.device("cpu") if device is None else torch.device(device)
    return cached.to(dev)


def rotate(x: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
    """``x @ R`` — row-vector rotation into the codec basis (supports 2D ``(D, D)`` & 3D ``(H, D, D)``)."""
    xf = torch.nan_to_num(x.float(), nan=0.0, posinf=_SCALE_CLAMP, neginf=-_SCALE_CLAMP)
    rot = rotation.to(device=xf.device, dtype=torch.float32)
    if rot.dim() == 3:
        return torch.einsum("...hd,hde->...he", xf, rot)
    return torch.matmul(xf, rot)


def unrotate(x_rot: torch.Tensor, rotation: torch.Tensor) -> torch.Tensor:
    """``x_rot @ R.T`` — inverse of :func:`rotate` (supports 2D ``(D, D)`` & 3D ``(H, D, D)``)."""
    xf = torch.nan_to_num(x_rot.float(), nan=0.0, posinf=_SCALE_CLAMP, neginf=-_SCALE_CLAMP)
    rot = rotation.to(device=xf.device, dtype=torch.float32)
    if rot.dim() == 3:
        return torch.einsum("...hd,hed->...he", xf, rot)
    return torch.matmul(xf, rot.transpose(-1, -2))


# ---------------------------------------------------------------- DC mean / gate
def dc_subblock_mean(
    x_rot: torch.Tensor,
    sink_mask: Optional[torch.Tensor] = None,
    outlier_factor: Optional[float] = 3.0,
) -> torch.Tensor:
    """FP16 sub-block DC mean over ``dim=0`` of ``x_rot`` ``(B, H, D)`` -> ``(H, D)``.

    Args:
        x_rot: rotated sub-block rows, ``(B, H, D)`` float.
        sink_mask: optional bool ``(B,)``, True for attention-sink positions that must
            not contribute to the mean.
        outlier_factor: when no ``sink_mask`` is given, drop rows whose L2 norm
            exceeds ``outlier_factor * median`` norm (the reference's massive-activation
            guard).  ``None`` disables it.
    """
    if x_rot.dim() != 3:
        raise ValueError(f"expected (B, H, D), got {tuple(x_rot.shape)}")
    x = torch.nan_to_num(x_rot.float(), nan=0.0, posinf=_SCALE_CLAMP, neginf=-_SCALE_CLAMP)
    B = x.shape[0]
    if B == 0:
        return torch.zeros((x.shape[1], x.shape[2]), dtype=torch.float16, device=x.device)
    if sink_mask is not None:
        base_keep = (~sink_mask.to(x.device).bool()).view(B, 1)  # (B, 1)
    else:
        base_keep = torch.ones((B, 1), dtype=torch.bool, device=x.device)
    if outlier_factor:
        norms = torch.linalg.vector_norm(x, dim=-1)  # (B, H)
        if sink_mask is not None and bool(base_keep.any()):
            ns_norms = norms[base_keep.squeeze(1)]  # (N_ns, H)
            med = ns_norms.median(dim=0, keepdim=True).values.clamp_min(1e-6)
        else:
            med = norms.median(dim=0, keepdim=True).values.clamp_min(1e-6)
        inlier = norms <= float(outlier_factor) * med  # (B, H)
        keep_2d = base_keep & inlier
        # Fallback to base_keep per head if outlier filter drops every non-sink token
        empty_h = ~keep_2d.any(dim=0, keepdim=True)
        keep_2d = torch.where(empty_h, base_keep.expand_as(keep_2d), keep_2d)
        keep = keep_2d.unsqueeze(-1)  # (B, H, 1)
    else:
        keep = base_keep.unsqueeze(-1)  # (B, 1, 1)
    count = keep.float().sum(dim=0).clamp_min(1.0)  # (H, 1)
    mu = torch.where(keep, x, 0.0).sum(dim=0) / count
    return (
        torch.nan_to_num(mu, nan=0.0, posinf=_SCALE_CLAMP, neginf=-_SCALE_CLAMP)
        .clamp(-_SCALE_CLAMP, _SCALE_CLAMP)
        .to(torch.float16)
    )


def dc_gate_decision(x_rot: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
    """``g_t = 1[||x - mu||^2 < ||x||^2]`` as ``uint8``, shape ``x_rot.shape[:-1]``.

    The comparison is per token per head, exactly as in the v2 reference
    (Prop. 2): the DC mean only helps when removing it shrinks the residual.
    """
    x = x_rot.float()
    residual = x - mu.float()  # mu broadcasts (H, D) over the token dim
    use = residual.square().sum(dim=-1) < x.square().sum(dim=-1)
    return use.to(torch.uint8)


# ------------------------------------------------------------------ scale packing
def pack_scale_with_gate(
    scale: torch.Tensor, gate: Optional[torch.Tensor] = None
) -> torch.Tensor:
    """Pack a positive FP16 scale and a 1-bit gate into one ``uint16`` per token.

    Bit 15 carries the gate, bits 0..14 the FP16 magnitude.  Total cost: 0 extra
    bytes — this is what makes the per-token DC gate free.

    Args:
        scale: float tensor; only ``|scale|`` is stored (clamped to FP16 range).
        gate: 0/1 tensor broadcastable to ``scale``; ``None`` means all zero.
    """
    mag = (
        torch.nan_to_num(
            scale.detach().float().abs(), nan=0.0, posinf=_SCALE_CLAMP, neginf=0.0
        )
        .clamp(0.0, _SCALE_CLAMP)
        .to(torch.float16)
        .contiguous()
    ).view(torch.int16).to(torch.int32) & 0x7FFF
    if gate is None:
        packed = mag
    else:
        packed = mag | ((gate.to(device=mag.device, dtype=torch.int32) & 1) << 15)
    return packed.to(torch.int16).contiguous().view(torch.uint16)


def unpack_scale_with_gate(packed: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Inverse of :func:`pack_scale_with_gate` -> ``(float32 scale, float32 gate)``."""
    ui = packed.contiguous().view(torch.int16).to(torch.int32)
    gate = ((ui >> 15) & 1).to(torch.float32)
    magnitude = (ui & 0x7FFF).to(torch.int16).view(torch.float16).float()
    return magnitude, gate


# --------------------------------------------------------------------- quantiser
def _row_scale(
    residual: torch.Tensor,
    quantized: torch.Tensor,
    bits: int,
    use_proj_exact: bool,
    unbiased: bool,
) -> torch.Tensor:
    """Per-row (last-dim) reconstruction scale, shape ``residual.shape[:-1] + (1,)``."""
    energy = residual.square().sum(dim=-1, keepdim=True)
    inner = (residual * quantized).sum(dim=-1, keepdim=True)
    if use_proj_exact:
        return torch.where(
            inner > 1e-12, energy / inner.clamp_min(1e-12), torch.zeros_like(energy)
        )
    denom = quantized.square().sum(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = inner / denom
    if unbiased:
        scale = scale / (1.0 - LM_DELTA[bits])
    return scale


def _quantize_rows(
    residual: torch.Tensor,
    bits: int,
    use_proj_exact: bool,
    unbiased: bool,
    *,
    codebook: str = "lm",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Lloyd-Max/DP quantise ``(B, H, D)`` rows -> ``(codes (B,H,D) long, scale (B,H) f32)``."""
    cb, _ = lloyd_max_codebook(bits, residual.device, codebook=codebook)
    res_f = (
        torch.nan_to_num(
            residual.float(), nan=0.0, posinf=_SCALE_CLAMP, neginf=-_SCALE_CLAMP
        )
        .clamp(-_SCALE_CLAMP, _SCALE_CLAMP)
    )
    norm = torch.linalg.vector_norm(res_f, dim=-1, keepdim=True)
    rms = (norm / math.sqrt(float(res_f.shape[-1]))).clamp_min(1e-12)
    normalized = res_f / rms
    codes = quantize_lloyd_max(normalized, bits, codebook=codebook)
    scale = _row_scale(res_f, cb[codes], bits, use_proj_exact, unbiased)
    return codes, scale.squeeze(-1)


def dequant_torch(
    codes: torch.Tensor,
    scales: torch.Tensor,
    bits: Optional[int] = None,
    mu: Optional[torch.Tensor] = None,
    gates: Optional[torch.Tensor] = None,
    codebook: Optional[torch.Tensor] = None,
    *,
    codebook_kind: str = "lm",
) -> torch.Tensor:
    """Reconstruct rotated coordinates from codes, in float32.

    ``x_rot = codebook[codes] * scale + gate * mu`` — the arithmetic every decode
    kernel must match.  Unrotation is the caller's job (:func:`unrotate`).

    Args:
        codes: integer code tensor, last dim = head_dim.
        scales: per-row scale, shape ``codes.shape[:-1]``.
        bits: needed when ``codebook`` is not supplied.
        mu: optional FP16/F32 DC mean broadcast against ``codes`` (``(..., D)``).
        gates: optional 0/1 tensor shaped like ``scales``.
        codebook: optional pre-built centroid table (e.g. uploaded to a kernel).
        codebook_kind: ``'lm'``, ``'dp_e4m3'``, or ``'vllm'`` when ``codebook`` is None.
    """
    if codebook is None:
        if bits is None:
            raise ValueError("dequant_torch needs either bits or codebook")
        codebook, _ = lloyd_max_codebook(bits, codes.device, codebook=codebook_kind)
    out = codebook.to(codes.device)[codes.long()] * scales.to(torch.float32).unsqueeze(-1)
    if mu is not None and gates is not None:
        out = out + torch.where(
            gates.to(torch.float32).unsqueeze(-1) > 0.0, mu.to(torch.float32), 0.0
        )
    return out


# ---------------------------------------------------------------- sub-block codec
@dataclass
class SubblockEncoding:
    """One encoded ``(sub_block, kv_head)`` pair, in wire form.

    Attributes:
        k_codes / v_codes: ``(B, H, D*bits//8)`` uint8 packed indices.
        k_sc / v_sc: ``(B, H)`` uint16, FP16 magnitude + sign-bit gate.
        k_mu / v_mu: ``(H, D)`` float16 rotated DC means, shared by the whole block.
        length: tokens actually encoded (``B`` for every complete sub-block).
    """

    k_codes: torch.Tensor
    v_codes: torch.Tensor
    k_sc: torch.Tensor
    v_sc: torch.Tensor
    k_mu: torch.Tensor
    v_mu: torch.Tensor
    length: int = SUB_BLOCK

    @property
    def num_heads(self) -> int:
        return int(self.k_sc.shape[1])

    @property
    def byte_size(self) -> int:
        """Bytes this sub-block occupies per head (codes + scales + DC means)."""
        codes = (int(self.k_codes.numel()) + int(self.v_codes.numel())) // self.num_heads
        scales = 4 * int(self.k_sc.shape[0])  # k_sc + v_sc, 2 B each, uint16 per token
        dc = 4 * int(self.k_mu.shape[-1])  # k_mu + v_mu, 2 B each, FP16 per element
        return codes + scales + dc


def _sink_mask_for(
    sink_mask: Optional[torch.Tensor], length: int, device: torch.device
) -> Optional[torch.Tensor]:
    """Validate and move a caller-supplied sink mask."""
    if sink_mask is None:
        return None
    mask = sink_mask.to(device).bool().flatten()
    if mask.numel() != length:
        raise ValueError(f"sink_mask must have {length} entries, got {mask.numel()}")
    return mask


def encode_subblock(
    k_block: torch.Tensor,
    v_block: torch.Tensor,
    config: ManifoldKVConfig,
    rotation: Optional[torch.Tensor] = None,
    sink_mask: Optional[torch.Tensor] = None,
    *,
    use_s4d: Optional[bool] = None,
    s4d_cosine_search: bool = True,
    online_value_coherence: bool = False,
    codebook: str = "lm",
) -> SubblockEncoding:
    """Encode one sub-block of Keys and Values into the v2/v4 wire form.

    Args:
        k_block: ``(B, H, D)`` Keys in the serving layer's key basis (post-RoPE is
            fine: the codec rotation is applied on top of whatever arrives), any
            float dtype.
        v_block: ``(B, H, D)`` Values.
        config: preset; ``k_bits`` and ``v_bits`` may differ (e.g. ``manifold_4b2b``,
            ``manifold_4b_s4d2b``).
        rotation: optional pre-built ``(D, D)`` matrix; defaults to
            ``build_rotation(D, config.rotation_seed)``.
        sink_mask: optional bool ``(B,)`` of attention-sink rows to exclude from the
            DC mean.
        use_s4d: when ``None`` (default), automatically honors ``config.k_use_s4d``
            and ``config.v_use_s4d`` (so S4D presets encode S4D-2b while scalar presets
            stay bit-identical v2). Pass ``True`` to force S4D on 2-bit sides or
            ``False`` to force scalar Lloyd-Max.
        s4d_cosine_search: enable ``S4D-2b++`` cosine-optimal radial-scale encode search.
        online_value_coherence: enable online per-block Value-coherence scale ``c_b*``
            (folded into ``v_sc`` with 0 extra wire bytes).
        codebook: ``'lm'`` (default canonical Lloyd-Max), ``'dp_e4m3'``, or ``'vllm'``.

    Returns:
        A :class:`SubblockEncoding`.  Round trip through
        :func:`decode_subblock` reproduces the input up to quantizer error.
    """
    if k_block.shape != v_block.shape:
        raise ValueError(
            f"K and V shapes differ: {tuple(k_block.shape)} vs {tuple(v_block.shape)}"
        )
    if k_block.dim() != 3:
        raise ValueError(f"expected (B, H, D), got {tuple(k_block.shape)}")
    B, H, D = k_block.shape
    if B != config.sub_block:
        raise ValueError(
            f"sub-block must hold {config.sub_block} tokens, got {B}"
        )
    if D != config.head_dim:
        raise ValueError(f"config head_dim={config.head_dim} but tensors have D={D}")

    R = (
        build_rotation(D, config.rotation_seed, device=k_block.device)
        if rotation is None
        else rotation.to(k_block.device)
    )
    mask = _sink_mask_for(sink_mask, B, k_block.device)

    k_rot = rotate(k_block, R)
    v_rot = rotate(v_block, R)

    k_mu = dc_subblock_mean(k_rot, mask)
    v_mu = dc_subblock_mean(v_rot, mask)
    if config.use_dc_gate:
        k_gate = dc_gate_decision(k_rot, k_mu)
        v_gate = dc_gate_decision(v_rot, v_mu)
    else:
        k_gate = torch.zeros((B, H), dtype=torch.uint8, device=k_rot.device)
        v_gate = k_gate.clone()
    k_res = k_rot - k_gate.to(torch.float32).unsqueeze(-1) * k_mu.float()
    v_res = v_rot - v_gate.to(torch.float32).unsqueeze(-1) * v_mu.float()

    if use_s4d is None:
        s4d_k = bool(config.k_use_s4d)
        s4d_v = bool(config.v_use_s4d)
    elif bool(use_s4d):
        s4d_k = config.k_use_s4d or (not config.uses_s4d and config.k_bits == 2)
        s4d_v = config.v_use_s4d or (not config.uses_s4d and config.v_bits == 2)
    else:
        s4d_k = False
        s4d_v = False

    if s4d_k:
        if s4d_cosine_search:
            k_packed, k_scale_fp16, _ = quantize_s4d_2b_pp_rows(
                k_res, proj_exact=config.use_proj_exact
            )
        else:
            k_packed, k_scale_fp16, _ = quantize_s4d_2b_rows(
                k_res, proj_exact=config.use_proj_exact, cosine_search=False
            )
        k_scale = k_scale_fp16.float()
    else:
        k_codes, k_scale = _quantize_rows(
            k_res, config.k_bits, config.use_proj_exact, config.k_unbiased, codebook=codebook
        )
        k_packed = pack_indices(k_codes, config.k_bits)

    if s4d_v:
        if online_value_coherence:
            # First obtain OLS reconstruction to measure exact block coherence c_b*
            if s4d_cosine_search:
                v_packed, v_sc_ols_fp16, v_hat_ols = quantize_s4d_2b_pp_rows(
                    v_res, proj_exact=False
                )
            else:
                v_packed, v_sc_ols_fp16, v_hat_ols = quantize_s4d_2b_rows(
                    v_res, proj_exact=False, cosine_search=False
                )
            c_b_star = compute_online_value_coherence_scale(v_res, v_hat_ols)  # (H,)
            v_scale = v_sc_ols_fp16.float() * c_b_star.unsqueeze(0)
        else:
            if s4d_cosine_search:
                v_packed, v_sc_fp16, _ = quantize_s4d_2b_pp_rows(
                    v_res, proj_exact=config.v_use_proj_exact
                )
            else:
                v_packed, v_sc_fp16, _ = quantize_s4d_2b_rows(
                    v_res, proj_exact=config.v_use_proj_exact, cosine_search=False
                )
            v_scale = v_sc_fp16.float()
    else:
        if online_value_coherence:
            v_codes, v_sc_ols = _quantize_rows(
                v_res, config.v_bits, use_proj_exact=False, unbiased=False, codebook=codebook
            )
            cb_v, _ = lloyd_max_codebook(config.v_bits, v_res.device, codebook=codebook)
            v_hat_ols = cb_v[v_codes.long()] * v_sc_ols.unsqueeze(-1)
            c_b_star = compute_online_value_coherence_scale(v_res, v_hat_ols)  # (H,)
            v_scale = v_sc_ols * c_b_star.unsqueeze(0)
        else:
            v_codes, v_scale = _quantize_rows(
                v_res, config.v_bits, config.v_use_proj_exact, config.v_unbiased, codebook=codebook
            )
        v_packed = pack_indices(v_codes, config.v_bits)

    return SubblockEncoding(
        k_codes=k_packed,
        v_codes=v_packed,
        k_sc=pack_scale_with_gate(k_scale, k_gate),
        v_sc=pack_scale_with_gate(v_scale, v_gate),
        k_mu=k_mu,
        v_mu=v_mu,
        length=B,
    )


def decode_subblock(
    encoded: SubblockEncoding,
    config: ManifoldKVConfig,
    rotation: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.float32,
    *,
    use_s4d: Optional[bool] = None,
    codebook: str = "lm",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Inverse of :func:`encode_subblock` -> ``(K, V)`` each ``(B, H, D)``."""
    k_scale, k_gate = unpack_scale_with_gate(encoded.k_sc)
    v_scale, v_gate = unpack_scale_with_gate(encoded.v_sc)
    n = encoded.length
    if use_s4d is None:
        s4d_k = bool(config.k_use_s4d)
        s4d_v = bool(config.v_use_s4d)
    elif bool(use_s4d):
        s4d_k = config.k_use_s4d or (not config.uses_s4d and config.k_bits == 2)
        s4d_v = config.v_use_s4d or (not config.uses_s4d and config.v_bits == 2)
    else:
        s4d_k = False
        s4d_v = False
    if encoded.k_codes.shape[0] < n or encoded.v_codes.shape[0] < n:
        raise ValueError(
            f"sub-block holds {n} tokens but carries {encoded.k_codes.shape[0]}/"
            f"{encoded.v_codes.shape[0]} code rows"
        )
    k_codes_n = encoded.k_codes[:n]
    v_codes_n = encoded.v_codes[:n]
    k_scale = k_scale[:n]
    k_gate = k_gate[:n]
    v_scale = v_scale[:n]
    v_gate = v_gate[:n]
    if s4d_k:
        k_q = s4d_decode(k_codes_n).reshape(n, encoded.num_heads, config.head_dim)
        k_rot = k_q * k_scale.unsqueeze(-1) + torch.where(
            k_gate.unsqueeze(-1) > 0.0, encoded.k_mu.float().unsqueeze(0), 0.0
        )
    else:
        k_codes = unpack_indices(k_codes_n, config.k_bits, config.head_dim)
        k_rot = dequant_torch(
            k_codes, k_scale, config.k_bits, mu=encoded.k_mu, gates=k_gate, codebook_kind=codebook
        )
    if s4d_v:
        v_q = s4d_decode(v_codes_n).reshape(n, encoded.num_heads, config.head_dim)
        v_rot = v_q * v_scale.unsqueeze(-1) + torch.where(
            v_gate.unsqueeze(-1) > 0.0, encoded.v_mu.float().unsqueeze(0), 0.0
        )
    else:
        v_codes = unpack_indices(v_codes_n, config.v_bits, config.head_dim)
        v_rot = dequant_torch(
            v_codes, v_scale, config.v_bits, mu=encoded.v_mu, gates=v_gate, codebook_kind=codebook
        )
    R = (
        build_rotation(config.head_dim, config.rotation_seed, device=k_rot.device)
        if rotation is None
        else rotation.to(k_rot.device)
    )
    return unrotate(k_rot, R).to(out_dtype), unrotate(v_rot, R).to(out_dtype)


def encode(
    k: torch.Tensor,
    v: torch.Tensor,
    config: ManifoldKVConfig,
    rotation: Optional[torch.Tensor] = None,
    sink_mask: Optional[torch.Tensor] = None,
    *,
    use_s4d: Optional[bool] = None,
    s4d_cosine_search: bool = True,
    online_value_coherence: bool = False,
    codebook: str = "lm",
) -> List[SubblockEncoding]:
    """Encode a whole sequence ``(T, H, D)`` into ``T / sub_block`` sub-blocks.

    ``T`` must be a multiple of ``config.sub_block`` (64 by default); serving pads a
    partial block, and a sub-block that mixes padded zeros with real tokens would bias
    its DC mean.
    """
    if k.shape != v.shape:
        raise ValueError(f"K and V shapes differ: {tuple(k.shape)} vs {tuple(v.shape)}")
    if k.dim() != 3:
        raise ValueError(f"expected (T, H, D), got {tuple(k.shape)}")
    T, H, D = k.shape
    B = config.sub_block
    if T % B:
        raise ValueError(
            f"sequence length {T} is not a multiple of the sub-block size {B}; "
            "pad to a full sub-block (block_size) before encoding"
        )
    if D != config.head_dim:
        raise ValueError(f"config head_dim={config.head_dim} but tensors have D={D}")
    R = (
        build_rotation(D, config.rotation_seed, device=k.device)
        if rotation is None
        else rotation.to(k.device)
    )
    mask = _sink_mask_for(sink_mask, T, k.device)
    out: List[SubblockEncoding] = []
    for start in range(0, T, B):
        chunk_mask = None if mask is None else mask[start : start + B]
        out.append(
            encode_subblock(
                k[start : start + B],
                v[start : start + B],
                config,
                rotation=R,
                sink_mask=chunk_mask,
                use_s4d=use_s4d,
                s4d_cosine_search=s4d_cosine_search,
                online_value_coherence=online_value_coherence,
                codebook=codebook,
            )
        )
    return out


def decode(
    blocks: Sequence[SubblockEncoding],
    config: ManifoldKVConfig,
    rotation: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.float32,
    *,
    use_s4d: Optional[bool] = None,
    codebook: str = "lm",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Inverse of :func:`encode` -> ``(K, V)`` each ``(T, H, D)``."""
    if not blocks:
        empty = torch.zeros((0, 0, config.head_dim), dtype=out_dtype)
        return empty, empty.clone()
    R = (
        build_rotation(
            config.head_dim,
            config.rotation_seed,
            device=blocks[0].k_codes.device,
        )
        if rotation is None
        else rotation.to(blocks[0].k_codes.device)
    )
    ks: List[torch.Tensor] = []
    vs: List[torch.Tensor] = []
    for block in blocks:
        k_b, v_b = decode_subblock(
            block, config, rotation=R, out_dtype=out_dtype, use_s4d=use_s4d, codebook=codebook
        )
        ks.append(k_b[: block.length])
        vs.append(v_b[: block.length])
    return torch.cat(ks, dim=0), torch.cat(vs, dim=0)


def subblock_to_bytes(
    encoded: SubblockEncoding, config: ManifoldKVConfig
) -> torch.Tensor:
    """Serialise one sub-block to its exact planar wire bytes, ``(H, sub_bytes)``.

    Offsets come from :func:`manifold_kv.layout.subblock_layout`, so this is the
    executable statement of the byte layout: a decoder that reads those offsets must
    agree with it byte for byte.
    """
    D = config.head_dim
    B = config.sub_block
    layout = subblock_layout(D, config, sub_blk=B)
    buf = torch.zeros(
        (encoded.num_heads, layout["total"][1]),
        dtype=torch.uint8,
        device=encoded.k_codes.device,
    )
    n = encoded.num_heads

    def flat(tensor: torch.Tensor) -> torch.Tensor:
        """(token, head, ...) -> (head, token * ...) bytes, the wire order."""
        return tensor.permute(1, 0, *range(2, tensor.dim())).reshape(n, -1)

    fields = {
        "k_codes": flat(encoded.k_codes),
        "v_codes": flat(encoded.v_codes),
        "k_sc": flat(encoded.k_sc).contiguous().view(torch.uint8).reshape(n, -1),
        "v_sc": flat(encoded.v_sc).contiguous().view(torch.uint8).reshape(n, -1),
        "k_mu": encoded.k_mu.contiguous().view(torch.uint8).reshape(n, -1),
        "v_mu": encoded.v_mu.contiguous().view(torch.uint8).reshape(n, -1),
    }
    for name, data in fields.items():
        start, end = layout[name]
        if data.shape[-1] != end - start:
            raise ValueError(
                f"{name}: field is {data.shape[-1]} B but layout reserves {end - start} B"
            )
        buf[:, start:end] = data.to(torch.uint8)
    return buf


def subblock_from_bytes(
    buf: torch.Tensor, config: ManifoldKVConfig, length: Optional[int] = None
) -> SubblockEncoding:
    """Inverse of :func:`subblock_to_bytes` for one ``(H, sub_bytes)`` buffer."""
    D = config.head_dim
    full_B = config.sub_block
    req_len = full_B if length is None else int(length)
    if req_len < 0 or req_len > full_B:
        raise ValueError(f"length={req_len} out of range [0, {full_B}]")
    full_layout = subblock_layout(D, config, sub_blk=full_B)
    compact_layout = subblock_layout(D, config, sub_blk=req_len) if (0 < req_len < full_B) else full_layout
    if buf.shape[-1] >= full_layout["total"][1]:
        layout = full_layout
        stride_B = full_B
    elif 0 < req_len < full_B and buf.shape[-1] >= compact_layout["total"][1]:
        layout = compact_layout
        stride_B = req_len
    else:
        raise ValueError(
            f"buffer has {buf.shape[-1]} B, layout needs {full_layout['total'][1]} B"
        )
    k_pack = (D * config.k_bits) // 8
    v_pack = (D * config.v_bits) // 8
    H = buf.shape[0]

    def cut(name: str) -> torch.Tensor:
        start, end = layout[name]
        return buf[:, start:end].contiguous()

    return SubblockEncoding(
        k_codes=cut("k_codes").reshape(H, stride_B, k_pack).permute(1, 0, 2)[:req_len].contiguous(),
        v_codes=cut("v_codes").reshape(H, stride_B, v_pack).permute(1, 0, 2)[:req_len].contiguous(),
        k_sc=cut("k_sc").view(torch.uint16).reshape(H, stride_B).permute(1, 0)[:req_len].contiguous(),
        v_sc=cut("v_sc").view(torch.uint16).reshape(H, stride_B).permute(1, 0)[:req_len].contiguous(),
        k_mu=cut("k_mu").view(torch.float16).reshape(H, D),
        v_mu=cut("v_mu").view(torch.float16).reshape(H, D),
        length=req_len,
    )


# ===========================================================================
# ManifoldKV v4 P0: CS++ Weight-Norm Preconditioning & Online Value Coherence
# ===========================================================================


def _rope_pair_rms_vec(
    g: torch.Tensor,
    rotary_dim: int,
    is_neox_style: bool = True,
    *,
    active_pairs: Optional[int] = None,
    rope_dim_offset: int = 0,
) -> torch.Tensor:
    """Pairwise RMS over RoPE channel pairs along the last dimension ``(..., D)``.

    Uses ``torch.hypot(a, b) * sqrt(0.5)`` so large weights (``|g| >= 1.84e19``)
    cannot overflow FP32 via ``g.square()``.

    Args:
        g: gain/norm tensor of shape ``(..., D)``.
        rotary_dim: RoPE rotary span width (``half = rdim // 2`` for NeoX).
        is_neox_style: ``True`` for half-split ``(m, m + half)``, ``False`` for interleaved.
        active_pairs: optional number of actually-rotated pairs (e.g. Gemma-4 proportional
            RoPE has ``rotary_dim = D = 512`` with ``active_pairs = 64`` rotating only
            ``(0..63) <-> (256..319)``, leaving the remaining 384 NoPE dims un-averaged).
        rope_dim_offset: starting channel offset of the rotary slice (e.g. DeepSeek-V4
            suffix RoPE uses ``rope_dim_offset = D - rotary_dim``).
    """
    gf = torch.nan_to_num(g.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
    out = gf.abs().clone()
    D = gf.shape[-1]
    off = min(max(int(rope_dim_offset), 0), D)
    rdim = min(max(int(rotary_dim), 0), D - off)
    rdim -= rdim & 1
    inv_sqrt2 = 0.7071067811865476
    if rdim > 0:
        half = rdim // 2
        n_pairs = half if active_pairs is None else min(max(int(active_pairs), 0), half)
        if n_pairs > 0:
            if is_neox_style:
                a = gf[..., off : off + n_pairs]
                b = gf[..., off + half : off + half + n_pairs]
                bar = torch.hypot(a, b) * inv_sqrt2
                out[..., off : off + n_pairs] = bar
                out[..., off + half : off + half + n_pairs] = bar
            else:
                end = off + 2 * n_pairs
                even = gf[..., off:end:2]
                odd = gf[..., off + 1 : end : 2]
                bar = torch.hypot(even, odd) * inv_sqrt2
                out[..., off:end:2] = bar
                out[..., off + 1 : end : 2] = bar
    return out


def compute_weight_cs_precond(
    w_k: torch.Tensor,
    w_q: torch.Tensor,
    k_norm_w: Optional[torch.Tensor] = None,
    q_norm_w: Optional[torch.Tensor] = None,
    rotary_dim: Optional[int] = None,
    is_neox_style: bool = True,
    clamp_range: Tuple[float, float] = (0.25, 4.0),
    *,
    zero_inactive: bool = True,
    active_pairs: Optional[int] = None,
    rope_dim_offset: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``CS++`` zero-calibration weight-norm Cauchy-Schwarz preconditioning.

    Extends ManifoldKV's QK-norm Cauchy-Schwarz preconditioning to BOTH QK-norm
    and non-QK-norm architectures (e.g. Llama-3.1, Qwen2.5) by combining any
    RMSNorm gains with the exact row L2 norms of ``W_K`` and ``W_Q``, paired over
    RoPE pairs so ``diag(d)`` commutes identically with RoPE:

        g_k_eff(c) = rms_pair(g_k(c) * ||W_K[c, :]||_2)
        g_q_eff(c) = rms_pair(g_q(c) * ||W_Q[c, :]||_2)
        d_q(c)     = clip(sqrt(g_k_eff(c) / g_q_eff(c)), clamp_min, clamp_max)
        d_k(c)     = 1 / d_q(c)   (0 if g_k_eff(c) <= 1e-8 and zero_inactive=True)

    Args:
        w_k: ``(D, in_dim)`` or ``(H_kv, D, in_dim)`` Key projection weight matrix.
        w_q: ``(D, in_dim)`` or ``(H_q, D, in_dim)`` Query projection weight matrix
            (when ``H_q`` is a multiple of ``H_kv``, Query row norms are RMS-pooled
            across each GQA group ``G = H_q // H_kv``).
        k_norm_w: optional ``(D,)`` or ``(H_kv, D)`` K-norm affine weight.
        q_norm_w: optional ``(D,)`` or ``(H_q, D)`` or ``(H_kv, D)`` Q-norm affine weight.
        rotary_dim: number of RoPE-rotated dimensions (defaults to full ``D``).
        is_neox_style: ``True`` for half-split ``(m, m+rd/2)``, ``False`` for interleaved.
        clamp_range: ``(lo, hi)`` conditioning clamp (default ``(0.25, 4.0)``).
        zero_inactive: when ``False``, guarantees ``d_q * d_k == 1.0`` unconditionally
            (required for LayerNorm-with-bias / invertible ``R_k``).

    Returns:
        ``(d_q, d_k)`` float32 tensors of shape ``(D,)`` or ``(H_kv, D)`` satisfying
        ``d_q * d_k == 1`` on every active channel (and all channels when
        ``zero_inactive=False``).
    """
    wk = torch.nan_to_num(w_k.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
    wq = torch.nan_to_num(w_q.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
    if wk.dim() not in (2, 3) or wq.dim() not in (2, 3):
        raise ValueError(f"w_k/w_q must be 2D or 3D, got {tuple(wk.shape)} / {tuple(wq.shape)}")
    D = wk.shape[-2]
    if wq.shape[-2] != D:
        raise ValueError(f"head_dim mismatch: w_k has {D}, w_q has {wq.shape[-2]}")

    wk_norm = torch.linalg.vector_norm(wk, dim=-1)  # (D,) or (H_kv, D)
    wq_norm = torch.linalg.vector_norm(wq, dim=-1)  # (D,) or (H_q, D)

    lo, hi = float(clamp_range[0]), float(clamp_range[1])
    if not (math.isfinite(lo) and math.isfinite(hi) and 0.0 < lo <= hi):
        raise ValueError(f"clamp_range must satisfy 0 < lo <= hi, got {clamp_range!r}")

    if k_norm_w is not None:
        kn = torch.nan_to_num(k_norm_w.detach().float().to(wk.device), nan=0.0, posinf=0.0, neginf=0.0)
        wk_norm = torch.nan_to_num(wk_norm * kn.abs(), nan=0.0, posinf=0.0, neginf=0.0)

    # Apply (D,) or (H_q, D) q_norm_w BEFORE GQA pooling; defer (H_kv, D) q_norm_w until AFTER pooling (#280 P1-1)
    q_norm_after_pool = None
    if q_norm_w is not None:
        qn = torch.nan_to_num(q_norm_w.detach().float().to(wq.device), nan=0.0, posinf=0.0, neginf=0.0)
        if (
            wk_norm.dim() == 2
            and wq_norm.dim() == 2
            and qn.dim() == 2
            and qn.shape[0] == wk_norm.shape[0]
            and qn.shape[0] != wq_norm.shape[0]
        ):
            q_norm_after_pool = qn
        else:
            wq_norm = torch.nan_to_num(wq_norm * qn.abs(), nan=0.0, posinf=0.0, neginf=0.0)

    # Align GQA head dimensions if w_k is (H_kv, D) and w_q is (H_q, D)
    if wk_norm.dim() == 2 and wq_norm.dim() == 2:
        h_kv, h_q = wk_norm.shape[0], wq_norm.shape[0]
        if h_kv <= 0 or h_q <= 0:
            raise ValueError(f"H_kv={h_kv} and H_q={h_q} must be > 0")
        if h_q != h_kv:
            if h_q % h_kv != 0:
                raise ValueError(f"H_q={h_q} must be divisible by H_kv={h_kv}")
            g = h_q // h_kv
            wq_norm = torch.linalg.vector_norm(wq_norm.reshape(h_kv, g, D), dim=1) / math.sqrt(float(g))
        if q_norm_after_pool is not None:
            wq_norm = torch.nan_to_num(wq_norm * q_norm_after_pool.abs(), nan=0.0, posinf=0.0, neginf=0.0)
    elif wk_norm.dim() == 1 and wq_norm.dim() == 2:
        if wq_norm.shape[0] <= 0:
            raise ValueError(f"H_q={wq_norm.shape[0]} must be > 0")
        wq_norm = torch.linalg.vector_norm(wq_norm, dim=0) / math.sqrt(float(wq_norm.shape[0]))
    elif wk_norm.dim() == 2 and wq_norm.dim() == 1:
        if wk_norm.shape[0] <= 0:
            raise ValueError(f"H_kv={wk_norm.shape[0]} must be > 0")
        wq_norm = wq_norm.unsqueeze(0).expand_as(wk_norm)

    rdim = D if rotary_dim is None else int(rotary_dim)
    bar_gk = _rope_pair_rms_vec(
        wk_norm,
        rdim,
        is_neox_style=is_neox_style,
        active_pairs=active_pairs,
        rope_dim_offset=rope_dim_offset,
    )
    bar_gq = _rope_pair_rms_vec(
        wq_norm.to(bar_gk.device),
        rdim,
        is_neox_style=is_neox_style,
        active_pairs=active_pairs,
        rope_dim_offset=rope_dim_offset,
    )

    active_k = bar_gk > 1e-8
    active_both = active_k & (bar_gq > 1e-8)
    ratio = bar_gk.clamp_min(1e-8) / bar_gq.clamp_min(1e-8)
    d_q = torch.where(active_both, ratio.sqrt().clamp(lo, hi), torch.ones_like(bar_gk))
    if zero_inactive:
        d_k = torch.where(active_k, 1.0 / d_q, torch.zeros_like(d_q))
    else:
        d_k = 1.0 / d_q
    return d_q, d_k


def build_cs_rotations(
    head_dim: int,
    d_q: torch.Tensor,
    d_k: torch.Tensor,
    seed: int = 1337,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fold ``(d_q, d_k)`` into load-time ``R_q = diag(d_q) Q`` and ``R_k = diag(d_k) Q``.

    Supports both shared ``(D,)`` and per-head ``(H, D)`` diagonals, yielding
    ``(D, D)`` or ``(H, D, D)`` matrices satisfying ``<q R_q, k R_k> == <q, k>``
    at zero runtime FLOPs and zero extra wire bytes.
    """
    dev = d_q.device if device is None else torch.device(device)
    Q = build_rotation(head_dim, seed=seed, device=dev)  # (D, D)
    dq = d_q.to(dev, dtype=torch.float32)
    dk = d_k.to(dev, dtype=torch.float32)
    if dq.dim() == 1:
        return dq.unsqueeze(-1) * Q, dk.unsqueeze(-1) * Q
    if dq.dim() == 2:
        return dq.unsqueeze(-1) * Q.unsqueeze(0), dk.unsqueeze(-1) * Q.unsqueeze(0)
    raise ValueError(f"d_q must be 1D or 2D, got {tuple(dq.shape)}")


def compute_online_value_coherence_scale(
    y_v: torch.Tensor,
    y_hat_ols: torch.Tensor,
    *,
    return_stats: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, Dict[str, torch.Tensor]]]:
    """Online per-block Value-coherence scale ``c_b*`` (Prop. 1(3), 0 extra wire bytes).

    Estimates empirical per-head distortion ``delta_b``, signal coherence ``rho_V``,
    and OLS error coherence ``rho_eta`` directly from the sub-block's residuals
    ``y_v`` and OLS reconstructions ``y_hat_ols``, returning:

        c_b* = clip(1 / (1 - delta_b + delta_b * (rho_eta / max(rho_V, 1))),
                    1.0, 1 / (1 - delta_b))

    Removes the brittle ``is_hybrid``-only heuristic: dense models with decorrelated
    4D S4D-2b errors automatically benefit when ``rho_eta < rho_V``, while identical
    tokens (``rho_eta == rho_V``) automatically stay at pure OLS ``c_b* = 1.0``.

    Args:
        y_v: ``(B, H, D)`` or ``(B, D)`` rotated Value residuals.
        y_hat_ols: same shape as ``y_v``, OLS reconstructions.
        return_stats: if ``True``, also return ``{"delta_b", "rho_v", "rho_eta"}``.
    """
    if y_v.shape != y_hat_ols.shape:
        raise ValueError(f"shape mismatch: {tuple(y_v.shape)} vs {tuple(y_hat_ols.shape)}")
    squeeze_h = False
    if y_v.dim() == 2:
        yv = y_v.unsqueeze(1)
        yh = y_hat_ols.unsqueeze(1)
        squeeze_h = True
    elif y_v.dim() == 3:
        yv = y_v
        yh = y_hat_ols
    else:
        raise ValueError(f"expected (B, H, D) or (B, D), got {tuple(y_v.shape)}")

    yv = torch.nan_to_num(yv.float(), nan=0.0, posinf=0.0, neginf=0.0)
    yh = torch.nan_to_num(yh.float(), nan=0.0, posinf=0.0, neginf=0.0)
    # Rescale per head by amax before squaring so large BF16/FP32 inputs (>= 1e19) cannot overflow (#280 P1-1)
    h_amax = torch.maximum(yv.abs().amax(dim=(0, 2)), yh.abs().amax(dim=(0, 2)))
    h_scale = h_amax.clamp_min(1e-12).view(1, -1, 1)
    yv = torch.where(h_amax.view(1, -1, 1) > 0.0, yv / h_scale, torch.zeros_like(yv))
    yh = torch.where(h_amax.view(1, -1, 1) > 0.0, yh / h_scale, torch.zeros_like(yh))

    # Empirical block distortion delta_b in [0, 0.99] per head
    sig_energy = yv.square().sum(dim=(0, 2))  # (H,)
    err_energy = (yv - yh).square().sum(dim=(0, 2))  # (H,)
    valid = sig_energy > 1e-12
    delta_b = torch.where(
        valid, (err_energy / sig_energy.clamp_min(1e-12)).clamp(0.0, 0.99), torch.zeros_like(sig_energy)
    )

    # OLS error decomposition: eta_t = y_hat_ols - (1 - delta_b) * y_t
    eta = yh - (1.0 - delta_b).view(1, -1, 1) * yv
    eta_energy = eta.square().sum(dim=(0, 2))  # (H,)

    # Coherence ratios rho = ||sum_t x_t||^2 / sum_t ||x_t||^2  (in [0, B])
    rho_v = torch.where(
        valid,
        yv.sum(dim=0).square().sum(dim=-1) / sig_energy.clamp_min(1e-12),
        torch.ones_like(sig_energy),
    )
    rho_eta = torch.where(
        eta_energy > 1e-12,
        eta.sum(dim=0).square().sum(dim=-1) / eta_energy.clamp_min(1e-12),
        rho_v,
    )

    denom = (1.0 - delta_b) + delta_b * (rho_eta / rho_v.clamp_min(1.0))
    max_gain = 1.0 / (1.0 - delta_b).clamp_min(1e-2)
    c_star = torch.where(
        valid & (delta_b > 1e-9) & (rho_v > 1.0),
        (1.0 / denom.clamp_min(1e-6)).clamp(min=1.0),
        torch.ones_like(delta_b),
    )
    c_star = torch.minimum(c_star, max_gain)

    if squeeze_h:
        c_star = c_star.squeeze(0)
        delta_b = delta_b.squeeze(0)
        rho_v = rho_v.squeeze(0)
        rho_eta = rho_eta.squeeze(0)

    if return_stats:
        return c_star, {"delta_b": delta_b, "rho_v": rho_v, "rho_eta": rho_eta}
    return c_star


# ===========================================================================
# ManifoldKV v4 P0: Frequency-Split APC-Safe Dual-Band DC
# ===========================================================================


def rope_inv_freq(
    rotary_dim: int,
    base: float = 10000.0,
    device: Optional[torch.device] = None,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Standard RoPE angular frequencies ``omega_m = base^(-2m / rotary_dim)``, ``(rd//2,)``.

    Computes the FP64 exponentiation on CPU before moving to ``device`` so accelerators
    without native FP64 (e.g. Intel Arc XPU) never raise. Pass ``dtype=torch.float64``
    for long-context (``pos >= 2^20``) Dual-Band phase accuracy without FP32 truncation.
    """
    rd = int(rotary_dim)
    if rd < 0 or (rd % 2) != 0:
        raise ValueError(f"rotary_dim must be an even non-negative integer, got {rd}")
    b_val = float(base)
    if not math.isfinite(b_val) or b_val <= 0.0:
        raise ValueError(f"RoPE base must be finite and > 0, got {base!r}")
    out_dt = dtype
    if device is not None and out_dt == torch.float64 and not _device_supports_fp64(device):
        out_dt = torch.float32
    if rd == 0:
        return torch.empty((0,), dtype=out_dt, device=device)
    m = torch.arange(0, rd // 2, dtype=torch.float64, device="cpu")
    omega64 = b_val ** (-2.0 * m / float(rd))
    omega = omega64 if out_dt == torch.float64 else omega64.to(out_dt)
    return omega if device is None else omega.to(device=device)


def dirichlet_attenuation(
    omega: torch.Tensor, block_size: int = SUB_BLOCK
) -> torch.Tensor:
    """Exact Dirichlet kernel ``D_B(omega) = sin(B * omega / 2) / (B * sin(omega / 2))``."""
    bs = int(block_size)
    if bs <= 0:
        raise ValueError(f"block_size must be > 0, got {block_size!r}")
    B = float(bs)
    orig_dev = omega.device
    w = (
        omega.to(torch.float64)
        if _device_supports_fp64(orig_dev)
        else omega.detach().cpu().to(torch.float64)
    )
    half_w = 0.5 * w
    denom = B * torch.sin(half_w)
    num = torch.sin(B * half_w)
    # Handle omega -> 0 (or multiples of 2*pi) smoothly without 0/0 NaN
    small = torch.sin(half_w).abs() < 1e-12
    # Near multiples of 2*pi, cos(half_w) determines sign parity for even/odd B
    limit = torch.where(
        torch.cos(half_w) >= 0.0,
        torch.ones_like(w),
        torch.full_like(w, (-1.0) ** (int(block_size) - 1)),
    )
    out = torch.where(small, limit, num / torch.where(small, torch.ones_like(denom), denom))
    return out.to(device=orig_dev, dtype=omega.dtype)


def select_fast_rope_pairs(
    rotary_dim: int,
    block_size: int = SUB_BLOCK,
    base: float = 10000.0,
    max_fast_pairs: int = 16,
    threshold: float = math.pi / 2.0,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Select fast-band RoPE pair indices ``m`` where ``B * omega_m > threshold``, capped at ``max_fast_pairs``."""
    omega_cpu = rope_inv_freq(rotary_dim, base=base, device=torch.device("cpu"))
    fast_mask = (float(block_size) * omega_cpu) > float(threshold)
    idx = torch.nonzero(fast_mask, as_tuple=False).reshape(-1)
    if max_fast_pairs is not None and idx.numel() > int(max_fast_pairs):
        idx = idx[: int(max_fast_pairs)]
    idx = idx.to(torch.int64)
    return idx if device is None else idx.to(device=device)


@dataclass
class DualBandCarrier:
    """APC-canonical fast-band pre-RoPE positional carrier (``M_fast <= 16`` pairs).

    Attributes:
        c_fast: ``(H, M_fast, 2)`` FP16 pre-RoPE carrier pairs ``(c_re, c_im)``.
        fast_pair_indices: ``(M_fast,)`` int64 RoPE pair indices ``m``.
        omega_fast: ``(M_fast,)`` float32 angular frequencies ``omega_m``.
        active_mask: ``(H,)`` bool per-head norm-guard mask (``False`` => carrier disabled).
        rotary_dim: RoPE dimension ``D_rot``.
        is_neox_style: ``True`` for half-split ``(m, m + D_rot//2)``, ``False`` for interleaved ``(2m, 2m+1)``.
    """

    c_fast: torch.Tensor
    fast_pair_indices: torch.Tensor
    omega_fast: torch.Tensor
    active_mask: torch.Tensor
    rotary_dim: int
    is_neox_style: bool = True
    _dev_cache: Dict[
        Tuple[str, int, int],
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    ] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    @property
    def num_fast_pairs(self) -> int:
        return int(self.fast_pair_indices.numel())

    @property
    def state_bytes_per_head(self) -> int:
        """Per-head FP16 carrier storage: ``4 * M_fast`` bytes (<= 64 B for M_fast <= 16)."""
        return 4 * self.num_fast_pairs

    def invalidate_device_cache(self) -> None:
        """Drop all staged device copies (call after in-place ``c_fast``/``active_mask`` mutation)."""
        self._dev_cache.clear()
        if hasattr(self, "_mkv_any_active"):
            try:
                delattr(self, "_mkv_any_active")
            except Exception:
                pass

    def get_device_tensors(
        self, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(c_fast_masked_f32, omega_angle, fast_pair_indices_i64, omega_cpu_f64)``
        cached on ``device`` (keyed on tensor ``_version`` so in-place updates never go stale)
        so CUDA graph capture executes zero CPU->GPU H2D copies.
        """
        dev = torch.device(device)
        cf_ver = _tensor_version(self.c_fast)
        am_ver = _tensor_version(self.active_mask)
        om_ver = _tensor_version(self.omega_fast)
        dev_str = _canon_device_key(dev)
        key = (dev_str, cf_ver, am_ver, om_ver)
        cached = self._dev_cache.get(key)
        if cached is not None:
            return cached
        with torch.inference_mode(False), torch.no_grad():
            cf = _non_inference_copy(self.c_fast, device=dev, dtype=torch.float32)
            mask = _non_inference_copy(self.active_mask, device=dev).view(-1, 1, 1)
            cf_masked = torch.where(mask, cf, torch.zeros_like(cf)).contiguous()
            idx_dev = _non_inference_copy(self.fast_pair_indices, device=dev, dtype=torch.int64).contiguous()
            if _device_supports_fp64(dev):
                omega_dev = _non_inference_copy(self.omega_fast, device=dev, dtype=torch.float64).contiguous()
                omega_cpu_f64 = (
                    _non_inference_copy(self.omega_fast, device=torch.device("cpu"), dtype=torch.float64).contiguous()
                    if not _is_graph_capturing(dev)
                    else torch.empty((0,), dtype=torch.float64, device="cpu")
                )
            else:
                omega_dev = _non_inference_copy(self.omega_fast, device=dev, dtype=torch.float32).contiguous()
                omega_cpu_f64 = (
                    _non_inference_copy(self.omega_fast, device=torch.device("cpu"), dtype=torch.float64).contiguous()
                    if self.omega_fast.device.type == "cpu" or not _is_graph_capturing(dev)
                    else torch.zeros(self.omega_fast.shape, dtype=torch.float64, device="cpu")
                )
        entry = (cf_masked, omega_dev, idx_dev, omega_cpu_f64)
        if not _is_graph_capturing(dev):
            # Evict any older version entries for the same device so memory stays O(1)
            for old_k in [k for k in self._dev_cache if k[0] == dev_str]:
                self._dev_cache.pop(old_k, None)
            self._dev_cache[key] = entry
        return entry


def _tensor_version(t: Any) -> int:
    """Inference-mode-safe tensor version read (returns -1 for inference tensors
    instead of raising ``RuntimeError: Inference tensors do not track version counter``,
    #464 P0).
    """
    if t is None or not isinstance(t, torch.Tensor):
        return 0
    try:
        if t.is_inference():
            return -1
        return int(getattr(t, "_version", 0))
    except RuntimeError:
        return -1


def _non_inference_copy(
    t: torch.Tensor,
    *,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Move/cast tensor under ``inference_mode(False)``, cloning if still an inference tensor.

    Orders device vs dtype conversion so non-FP64 accelerators (XPU/MPS) never allocate
    an intermediate FP64 tensor in either direction (CPU float64 -> dev float32 casts on CPU
    first; dev -> CPU float64 moves to CPU first, #544 P1 & #549).
    """
    out = t.detach()
    if device is not None and out.device != device:
        if dtype is not None and out.dtype != dtype:
            if dtype == torch.float64 and device.type == "cpu":
                out = out.to(device=device).to(dtype=dtype)
            elif out.dtype == torch.float64 and dtype != torch.float64:
                out = out.to(dtype=dtype).to(device=device)
            else:
                out = out.to(device=device, dtype=dtype)
        else:
            out = out.to(device=device)
    elif dtype is not None and out.dtype != dtype:
        out = out.to(dtype=dtype)
    if out.is_inference():
        out = out.clone()
    return out


def prewarm_dual_band_carrier_tensors(
    carrier: DualBandCarrier, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pre-stage ``DualBandCarrier`` tensors onto ``device`` before CUDA graph capture."""
    return carrier.get_device_tensors(torch.device(device))


def _extract_rope_pairs(
    x: torch.Tensor,
    pair_indices: torch.Tensor,
    rotary_dim: int,
    is_neox_style: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract ``(x_re, x_im)`` for ``pair_indices`` along the last axis of ``x``."""
    idx = pair_indices.to(x.device, dtype=torch.int64)
    if is_neox_style:
        half = rotary_dim // 2
        re = x.index_select(-1, idx)
        im = x.index_select(-1, idx + half)
    else:
        re = x.index_select(-1, 2 * idx)
        im = x.index_select(-1, 2 * idx + 1)
    return re, im


def _scatter_add_rope_pairs(
    x: torch.Tensor,
    delta_re: torch.Tensor,
    delta_im: torch.Tensor,
    pair_indices: torch.Tensor,
    rotary_dim: int,
    is_neox_style: bool = True,
) -> torch.Tensor:
    """Return a copy of ``x`` with ``(delta_re, delta_im)`` added onto ``pair_indices``."""
    out = x.clone()
    if pair_indices.numel() == 0:
        return out
    idx = pair_indices.to(x.device, dtype=torch.int64)
    if is_neox_style:
        half = rotary_dim // 2
        out[..., idx] = out[..., idx] + delta_re
        out[..., idx + half] = out[..., idx + half] + delta_im
    else:
        out[..., 2 * idx] = out[..., 2 * idx] + delta_re
        out[..., 2 * idx + 1] = out[..., 2 * idx + 1] + delta_im
    return out


def estimate_fast_carrier_from_bias(
    k_bias: torch.Tensor,
    rotary_dim: int,
    block_size: int = SUB_BLOCK,
    base: float = 10000.0,
    max_fast_pairs: int = 16,
    is_neox_style: bool = True,
    threshold: float = math.pi / 2.0,
) -> DualBandCarrier:
    """Case A (Biased models e.g. Qwen2.5): extract APC-invariant ``c_fast`` from ``k_proj.bias``.

    Zero per-sequence state, 100% APC-invariant across all prompts.
    ``k_bias`` has shape ``(H, D)`` (or ``(D,)`` for a single head).
    """
    with torch.inference_mode(False), torch.no_grad():
        kb_src = _non_inference_copy(k_bias, dtype=torch.float32)
        kb = torch.nan_to_num(kb_src, nan=0.0, posinf=_SCALE_CLAMP, neginf=-_SCALE_CLAMP)
        if kb.dim() == 1:
            kb = kb.unsqueeze(0)
        if kb.dim() != 2:
            raise ValueError(f"k_bias must be (H, D) or (D,), got {tuple(kb.shape)}")
        H = kb.shape[0]
        idx = select_fast_rope_pairs(
            rotary_dim, block_size=block_size, base=base,
            max_fast_pairs=max_fast_pairs, threshold=threshold, device=kb.device,
        )
        fp64_on_dev = _device_supports_fp64(kb.device)
        omega_calc_dev = kb.device if fp64_on_dev else torch.device("cpu")
        omega_all = rope_inv_freq(
            rotary_dim, base=base, device=(kb.device if fp64_on_dev else None), dtype=torch.float64
        )
        idx_omega = idx.to(device=omega_calc_dev) if idx.device != omega_calc_dev else idx
        omega_fast = (
            omega_all[idx_omega]
            if idx.numel() > 0
            else torch.empty((0,), dtype=torch.float64, device=omega_calc_dev)
        )
        if idx.numel() == 0:
            c_fast = torch.zeros((H, 0, 2), dtype=torch.float16, device=kb.device)
            active = torch.zeros((H,), dtype=torch.bool, device=kb.device)
        else:
            re, im = _extract_rope_pairs(kb, idx, rotary_dim, is_neox_style=is_neox_style)
            c_fast = torch.stack([re, im], dim=-1).clamp(-_SCALE_CLAMP, _SCALE_CLAMP).to(torch.float16)
            active = c_fast.float().square().sum(dim=(1, 2)) > 1e-12
        return DualBandCarrier(
            c_fast=c_fast.contiguous(),
            fast_pair_indices=idx,
            omega_fast=omega_fast,
            active_mask=active,
            rotary_dim=int(rotary_dim),
            is_neox_style=bool(is_neox_style),
        )


def estimate_fast_carrier_from_block0(
    k_block0: torch.Tensor,
    positions0: Optional[torch.Tensor] = None,
    rotary_dim: Optional[int] = None,
    block_size: int = SUB_BLOCK,
    base: float = 10000.0,
    max_fast_pairs: int = 16,
    sink_count: int = 4,
    is_neox_style: bool = True,
    norm_guard_ratio: float = 0.95,
    threshold: float = math.pi / 2.0,
) -> DualBandCarrier:
    """Case B (Unbiased / QK-norm models): canonical Block-0 pre-RoPE fast-band carrier.

    Estimates ``c_fast = FP16(mean_{t >= sink_count} R_t^{-1} k_t|_{M_fast})`` strictly
    from Block 0 (the root of vLLM's APC prefix hash chain), guaranteeing 100% bit-exact
    APC sharing for all prompts sharing Block 0. Includes the per-head 0-cost norm guard:
    disables ``c_fast`` on head ``h`` if subtracting it fails to reduce Block-0 fast-band
    energy below ``norm_guard_ratio`` (default ``0.95``).

    Args:
        k_block0: ``(B0, H, D)`` post-RoPE keys of Block 0.
        positions0: optional ``(B0,)`` integer token positions (defaults to ``0..B0-1``).
        rotary_dim: RoPE dimension (defaults to ``D``).
    """
    if k_block0.dim() != 3:
        raise ValueError(f"expected (B0, H, D), got {tuple(k_block0.shape)}")
    with torch.inference_mode(False), torch.no_grad():
        B0, H, D = k_block0.shape
        rd = D if rotary_dim is None else int(rotary_dim)
        kf_src = _non_inference_copy(k_block0, dtype=torch.float32)
        kf = torch.nan_to_num(kf_src, nan=0.0, posinf=_SCALE_CLAMP, neginf=-_SCALE_CLAMP)
        dev = kf.device

        idx = select_fast_rope_pairs(
            rd, block_size=block_size, base=base,
            max_fast_pairs=max_fast_pairs, threshold=threshold, device=dev,
        )
        fp64_on_dev = _device_supports_fp64(dev)
        omega_calc_dev = dev if fp64_on_dev else torch.device("cpu")
        omega_all = rope_inv_freq(
            rd, base=base, device=(dev if fp64_on_dev else None), dtype=torch.float64
        )
        idx_omega = idx.to(device=omega_calc_dev) if idx.device != omega_calc_dev else idx
        omega_fast = (
            omega_all[idx_omega]
            if idx.numel() > 0
            else torch.empty((0,), dtype=torch.float64, device=omega_calc_dev)
        )
        sc_n = max(int(sink_count), 0)
        if idx.numel() == 0 or B0 <= sc_n:
            return DualBandCarrier(
                c_fast=torch.zeros((H, idx.numel(), 2), dtype=torch.float16, device=dev),
                fast_pair_indices=idx,
                omega_fast=omega_fast,
                active_mask=torch.zeros((H,), dtype=torch.bool, device=dev),
                rotary_dim=rd,
                is_neox_style=bool(is_neox_style),
            )

        start = sc_n
        k_use = kf[start:]  # (N, H, D)

        re, im = _extract_rope_pairs(k_use, idx, rd, is_neox_style=is_neox_style)  # (N, H, M)
        if _device_supports_fp64(dev):
            pos = (
                torch.arange(B0, device=dev, dtype=torch.float64)
                if positions0 is None
                else _non_inference_copy(positions0, device=dev, dtype=torch.float64).reshape(B0)
            )
            pos_use = pos[start:]  # (N,)
            theta = pos_use[:, None] * omega_fast.to(torch.float64)[None, :]  # (N, M)
            cos_t = torch.cos(theta).to(torch.float32).unsqueeze(1)  # (N, 1, M)
            sin_t = torch.sin(theta).to(torch.float32).unsqueeze(1)  # (N, 1, M)
        else:
            pos_cpu = (
                torch.arange(B0, device="cpu", dtype=torch.float64)
                if positions0 is None
                else _non_inference_copy(positions0, device=torch.device("cpu"), dtype=torch.float64).reshape(B0)
            )
            omega_cpu = omega_fast.detach().to(device="cpu", dtype=torch.float64)
            theta_cpu = pos_cpu[start:, None] * omega_cpu[None, :]
            cos_t = torch.cos(theta_cpu).to(torch.float32).to(dev).unsqueeze(1)
            sin_t = torch.sin(theta_cpu).to(torch.float32).to(dev).unsqueeze(1)

        # Inverse 2D rotation R(-theta) = [[cos, sin], [-sin, cos]]
        pre_re = re * cos_t + im * sin_t
        pre_im = -re * sin_t + im * cos_t
        c_re = pre_re.mean(dim=0)  # (H, M)
        c_im = pre_im.mean(dim=0)  # (H, M)
        c_fp16 = torch.stack([c_re, c_im], dim=-1).clamp(-_SCALE_CLAMP, _SCALE_CLAMP).to(torch.float16)

        # Norm guard: check energy reduction on the fast band using the FP16 carrier
        cf = c_fp16.float()
        rot_re = cf[..., 0].unsqueeze(0) * cos_t - cf[..., 1].unsqueeze(0) * sin_t
        rot_im = cf[..., 0].unsqueeze(0) * sin_t + cf[..., 1].unsqueeze(0) * cos_t
        orig_e = (re.square() + im.square()).sum(dim=(0, 2))  # (H,)
        res_e = ((re - rot_re).square() + (im - rot_im).square()).sum(dim=(0, 2))  # (H,)
        active = (orig_e > 1e-12) & (res_e < float(norm_guard_ratio) * orig_e)
        c_fp16 = torch.where(active[:, None, None], c_fp16, torch.zeros_like(c_fp16))

        return DualBandCarrier(
            c_fast=c_fp16.contiguous(),
            fast_pair_indices=idx,
            omega_fast=omega_fast,
            active_mask=active,
            rotary_dim=rd,
            is_neox_style=bool(is_neox_style),
        )


def _apply_fast_carrier_delta(
    k_post_rope: torch.Tensor,
    positions: torch.Tensor,
    carrier: DualBandCarrier,
    sign: float,
) -> torch.Tensor:
    """Add ``sign * R(omega * t) c_fast`` onto fast-band pairs of ``k_post_rope (T, H, D)``."""
    if carrier.num_fast_pairs == 0 or k_post_rope.shape[0] == 0:
        return k_post_rope.float().clone()
    kf = torch.nan_to_num(k_post_rope.float(), nan=0.0, posinf=_SCALE_CLAMP, neginf=-_SCALE_CLAMP)
    dev = kf.device
    T = kf.shape[0]
    cf, omega_dev, idx_dev, omega_cpu_f64 = carrier.get_device_tensors(dev)

    if _device_supports_fp64(dev):
        pos = positions.to(device=dev, dtype=torch.float64).reshape(T)
        theta = pos[:, None] * omega_dev[None, :]  # (T, M)
        cos_t = torch.cos(theta).to(torch.float32).unsqueeze(1)  # (T, 1, M)
        sin_t = torch.sin(theta).to(torch.float32).unsqueeze(1)  # (T, 1, M)
    else:
        pos_cpu = positions.detach().to(device="cpu", dtype=torch.float64).reshape(T)
        theta_cpu = pos_cpu[:, None] * omega_cpu_f64[None, :]
        cos_t = torch.cos(theta_cpu).to(torch.float32).to(dev).unsqueeze(1)
        sin_t = torch.sin(theta_cpu).to(torch.float32).to(dev).unsqueeze(1)

    c_re = cf[:, :, 0].unsqueeze(0)  # (1, H, M)
    c_im = cf[:, :, 1].unsqueeze(0)
    rot_re = (c_re * cos_t - c_im * sin_t) * float(sign)
    rot_im = (c_re * sin_t + c_im * cos_t) * float(sign)
    return _scatter_add_rope_pairs(
        kf, rot_re, rot_im, idx_dev, carrier.rotary_dim, carrier.is_neox_style
    )


def subtract_fast_carrier_post_rope(
    k_post_rope: torch.Tensor,
    positions: torch.Tensor,
    carrier: DualBandCarrier,
) -> torch.Tensor:
    """Subtract rotated fast-band carrier ``R_t c_fast`` from post-RoPE keys ``(T, H, D)``."""
    return _apply_fast_carrier_delta(k_post_rope, positions, carrier, sign=-1.0)


def add_fast_carrier_post_rope(
    k_post_rope: torch.Tensor,
    positions: torch.Tensor,
    carrier: DualBandCarrier,
) -> torch.Tensor:
    """Add back rotated fast-band carrier ``R_t c_fast`` to post-RoPE keys ``(T, H, D)``."""
    return _apply_fast_carrier_delta(k_post_rope, positions, carrier, sign=+1.0)


def phase_recurrence_carrier_logits(
    q_post_rope: torch.Tensor,
    start_pos: int,
    tile_len: int,
    carrier: DualBandCarrier,
) -> torch.Tensor:
    """Zero-unrotation 2-FMA unit-circle phase-recurrence decode add-back (zero SFU trig in loop).

    For post-RoPE queries ``q_post_rope`` of shape ``(..., H_kv, G, D)`` or ``(H_kv, D)``
    (last dim ``D``, second-to-last ``H_kv`` or ``G`` with ``H_kv`` matching ``carrier``),
    computes the exact fast-band carrier logit contribution across contiguous tile
    ``t = start_pos .. start_pos + tile_len - 1``:

        a_m(q) =  q_re * c_re + q_im * c_im
        b_m(q) = -q_re * c_im + q_im * c_re
        (u_m, v_m) initialized ONCE at t_0 = start_pos, stepped by 2-FMA recurrence:
            u' = u * cos(omega_m) - v * sin(omega_m)
            v' = u * sin(omega_m) + v * cos(omega_m)
        delta_z(t) = sum_{m in M_fast} (a_m(q) * u_{m,t} + b_m(q) * v_{m,t})

    Args:
        q_post_rope: ``(H_kv, D)`` or ``(H_kv, G, D)`` or ``(B, H_kv, G, D)`` float tensor.
        start_pos: starting token position ``t_0`` of the tile.
        tile_len: number of contiguous tokens ``T_tile``.
        carrier: :class:`DualBandCarrier`.

    Returns:
        float32 tensor of shape ``q_post_rope.shape[:-1] + (tile_len,)``.
    """
    if tile_len < 0:
        raise ValueError(f"tile_len must be >= 0, got {tile_len}")
    lead = q_post_rope.shape[:-1]
    dev = q_post_rope.device
    if tile_len == 0 or carrier.num_fast_pairs == 0:
        return torch.zeros((*lead, tile_len), dtype=torch.float32, device=dev)

    qf = torch.nan_to_num(q_post_rope.float(), nan=0.0, posinf=0.0, neginf=0.0)
    cf, omega_dev, idx_dev, omega_cpu_f64 = carrier.get_device_tensors(dev)
    q_re, q_im = _extract_rope_pairs(
        qf, idx_dev, carrier.rotary_dim, is_neox_style=carrier.is_neox_style
    )  # (*lead, M)
    H_kv, M, _ = cf.shape

    # Broadcast c_fast (H_kv, M) against q_re (*lead, M)
    if qf.dim() == 2:
        # (H_kv, D)
        c_re = cf[:, :, 0]
        c_im = cf[:, :, 1]
    elif qf.dim() == 3:
        # (H_kv, G, D)
        c_re = cf[:, None, :, 0]
        c_im = cf[:, None, :, 1]
    elif qf.dim() == 4:
        # (B, H_kv, G, D)
        c_re = cf[None, :, None, :, 0]
        c_im = cf[None, :, None, :, 1]
    else:
        raise ValueError(
            f"q_post_rope must be 2D (H,D), 3D (H,G,D), or 4D (B,H,G,D), got {tuple(qf.shape)}"
        )

    a_m = q_re * c_re + q_im * c_im        # (*lead, M)
    b_m = -q_re * c_im + q_im * c_re       # (*lead, M)

    # Single trig initialization at t_0 + single step constants (cos_w, sin_w),
    # re-anchored in FP64 every 64 steps so long tiles stay drift-free at pos >= 2^20.
    _REANCHOR = 64
    use_dev_f64 = _device_supports_fp64(dev)
    if use_dev_f64:
        omega = omega_dev
        cos_w = torch.cos(omega).to(torch.float32)
        sin_w = torch.sin(omega).to(torch.float32)
    else:
        cos_w = torch.cos(omega_cpu_f64).to(torch.float32).to(dev)
        sin_w = torch.sin(omega_cpu_f64).to(torch.float32).to(dev)

    u_steps = torch.empty((tile_len, M), dtype=torch.float32, device=dev)
    v_steps = torch.empty((tile_len, M), dtype=torch.float32, device=dev)
    u = torch.empty((M,), dtype=torch.float32, device=dev)
    v = torch.empty((M,), dtype=torch.float32, device=dev)
    for t in range(tile_len):
        if (t % _REANCHOR) == 0:
            pos_t = float(start_pos + t)
            if use_dev_f64:
                th = pos_t * omega
                u = torch.cos(th).to(torch.float32)
                v = torch.sin(th).to(torch.float32)
            else:
                th_cpu = pos_t * omega_cpu_f64
                u = torch.cos(th_cpu).to(torch.float32).to(dev)
                v = torch.sin(th_cpu).to(torch.float32).to(dev)
        u_steps[t] = u
        v_steps[t] = v
        u_next = u * cos_w - v * sin_w
        v_next = u * sin_w + v * cos_w
        u, v = u_next, v_next

    # Exact carrier logit contribution: sum_m (a_m * u_{t,m} + b_m * v_{t,m})
    return torch.einsum("...m,tm->...t", a_m, u_steps) + torch.einsum(
        "...m,tm->...t", b_m, v_steps
    )


@dataclass
class DualBandSubblockEncoding:
    """One sub-block encoded under Dual-Band DC (fast pre-RoPE carrier + slow/NoPE block DC)."""

    subblock: SubblockEncoding
    start_pos: int
    carrier: DualBandCarrier


def encode_subblock_dual_band(
    k_block: torch.Tensor,
    v_block: torch.Tensor,
    start_pos: int,
    config: ManifoldKVConfig,
    carrier: DualBandCarrier,
    rotation: Optional[torch.Tensor] = None,
    sink_mask: Optional[torch.Tensor] = None,
    *,
    use_s4d: Optional[bool] = None,
    s4d_cosine_search: bool = True,
    online_value_coherence: bool = True,
    codebook: str = "lm",
) -> DualBandSubblockEncoding:
    """Encode one sub-block with fast-band pre-RoPE carrier removal + gated post-RoPE DC."""
    B = k_block.shape[0]
    positions = torch.arange(start_pos, start_pos + B, device=k_block.device, dtype=torch.int64)
    k_stripped = subtract_fast_carrier_post_rope(k_block, positions, carrier)
    s4d_flag = config.uses_s4d if use_s4d is None else bool(use_s4d)
    sub = encode_subblock(
        k_stripped,
        v_block,
        config,
        rotation=rotation,
        sink_mask=sink_mask,
        use_s4d=s4d_flag,
        s4d_cosine_search=s4d_cosine_search,
        online_value_coherence=online_value_coherence,
        codebook=codebook,
    )
    return DualBandSubblockEncoding(subblock=sub, start_pos=int(start_pos), carrier=carrier)


def decode_subblock_dual_band(
    encoded: DualBandSubblockEncoding,
    config: ManifoldKVConfig,
    rotation: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.float32,
    *,
    use_s4d: Optional[bool] = None,
    codebook: str = "lm",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reconstruct ``(K, V)`` from a :class:`DualBandSubblockEncoding` including carrier add-back."""
    s4d_flag = config.uses_s4d if use_s4d is None else bool(use_s4d)
    k_stripped, v_hat = decode_subblock(
        encoded.subblock,
        config,
        rotation=rotation,
        out_dtype=torch.float32,
        use_s4d=s4d_flag,
        codebook=codebook,
    )
    B = k_stripped.shape[0]
    positions = torch.arange(
        encoded.start_pos, encoded.start_pos + B, device=k_stripped.device, dtype=torch.int64
    )
    k_full = add_fast_carrier_post_rope(k_stripped, positions, encoded.carrier)
    return k_full.to(out_dtype), v_hat.to(out_dtype)


# ===========================================================================
# ManifoldKV v4 P1: Causal Anchor-Page DC (P=16, Macro-Period M=4)
# ===========================================================================


@dataclass
class CausalAnchorPageEncoding:
    """One homogeneous physical page (``P=16`` tokens, no inline DC means)."""

    page_idx: int
    anchor_page_idx: int
    k_codes: torch.Tensor  # (P, H, D*k_bits//8) uint8
    v_codes: torch.Tensor  # (P, H, D*v_bits//8) uint8
    k_sc: torch.Tensor     # (P, H) uint16 (bit 15 = gate against anchor DC)
    v_sc: torch.Tensor     # (P, H) uint16
    length: int = 16

    @property
    def num_heads(self) -> int:
        return int(self.k_sc.shape[1])


@dataclass
class CausalAnchorSequence:
    """Encoded sequence using Causal Anchor-Page DC (``P=16, M=4`` -> 4 B/h/t amortized DC)."""

    pages: List[CausalAnchorPageEncoding]
    anchor_k_mu: Dict[int, torch.Tensor]  # anchor_page_idx -> (H, D) fp16
    anchor_v_mu: Dict[int, torch.Tensor]  # anchor_page_idx -> (H, D) fp16
    config: CausalAnchorConfig

    @property
    def total_tokens(self) -> int:
        return sum(p.length for p in self.pages)

    @property
    def num_anchors(self) -> int:
        return len(self.anchor_k_mu)


def encode_causal_anchor_pages(
    k: torch.Tensor,
    v: torch.Tensor,
    config: Union[CausalAnchorConfig, ManifoldKVConfig],
    rotation: Optional[torch.Tensor] = None,
    sink_count: int = 4,
    *,
    s4d_cosine_search: bool = True,
    online_value_coherence: bool = True,
    codebook: str = "lm",
) -> CausalAnchorSequence:
    """Encode ``(T, H, D)`` into homogeneous ``P=16`` pages with causal anchor DC (``M=4``).

    Every anchor page (``page_idx % M == 0``) computes its rotated FP16 DC mean strictly
    from its own non-sink tokens (excluding ``0..sink_count-1`` on page 0). Follower pages
    causally inherit their ancestor anchor page's DC mean gated by bit-15 ``g_t``.
    Because page ``p`` depends ONLY on tokens ``[0 .. (p+1)*P - 1]``, APC prefix sharing
    is 100% bit-exact at ``P``-token granularity!
    """
    anchor_cfg = (
        CausalAnchorConfig.from_preset(config)
        if isinstance(config, ManifoldKVConfig)
        else config
    )
    if k.shape != v.shape or k.dim() != 3:
        raise ValueError(f"expected matching (T, H, D) tensors, got {tuple(k.shape)} / {tuple(v.shape)}")
    T, H, D = k.shape
    P = anchor_cfg.page_size
    if D != anchor_cfg.head_dim:
        raise ValueError(f"head_dim={anchor_cfg.head_dim} mismatch with D={D}")
    if T % P != 0:
        raise ValueError(f"sequence length {T} must be a multiple of page_size {P}")

    R = (
        build_rotation(D, anchor_cfg.rotation_seed, device=k.device)
        if rotation is None
        else rotation.to(k.device)
    )
    pages: List[CausalAnchorPageEncoding] = []
    anchor_k_mu: Dict[int, torch.Tensor] = {}
    anchor_v_mu: Dict[int, torch.Tensor] = {}

    num_pages = T // P
    for p_idx in range(num_pages):
        s = p_idx * P
        k_rot = rotate(k[s : s + P], R)
        v_rot = rotate(v[s : s + P], R)
        anc_idx = anchor_cfg.anchor_page_index(p_idx)

        if anchor_cfg.is_anchor_page(p_idx):
            sink_mask = None
            if p_idx == 0 and sink_count > 0:
                sink_mask = torch.zeros(P, dtype=torch.bool, device=k.device)
                sink_mask[: min(int(sink_count), P)] = True
            k_mu = dc_subblock_mean(k_rot, sink_mask=sink_mask)
            v_mu = dc_subblock_mean(v_rot, sink_mask=sink_mask)
            anchor_k_mu[anc_idx] = k_mu
            anchor_v_mu[anc_idx] = v_mu
        else:
            k_mu = anchor_k_mu[anc_idx]
            v_mu = anchor_v_mu[anc_idx]

        if anchor_cfg.use_dc_gate:
            k_gate = dc_gate_decision(k_rot, k_mu)
            v_gate = dc_gate_decision(v_rot, v_mu)
        else:
            k_gate = torch.zeros((P, H), dtype=torch.uint8, device=k.device)
            v_gate = k_gate.clone()

        k_res = k_rot - k_gate.float().unsqueeze(-1) * k_mu.float()
        v_res = v_rot - v_gate.float().unsqueeze(-1) * v_mu.float()

        if anchor_cfg.k_use_s4d:
            if s4d_cosine_search:
                k_packed, k_sc_f16, _ = quantize_s4d_2b_pp_rows(
                    k_res, proj_exact=anchor_cfg.use_proj_exact
                )
            else:
                k_packed, k_sc_f16, _ = quantize_s4d_2b_rows(
                    k_res, proj_exact=anchor_cfg.use_proj_exact, cosine_search=False
                )
            k_sc = k_sc_f16.float()
        else:
            k_codes, k_sc = _quantize_rows(
                k_res, anchor_cfg.k_bits, anchor_cfg.use_proj_exact, unbiased=True, codebook=codebook
            )
            k_packed = pack_indices(k_codes, anchor_cfg.k_bits)

        if anchor_cfg.v_use_s4d:
            if online_value_coherence:
                if s4d_cosine_search:
                    v_packed, v_sc_ols_f16, v_hat_ols = quantize_s4d_2b_pp_rows(
                        v_res, proj_exact=False
                    )
                else:
                    v_packed, v_sc_ols_f16, v_hat_ols = quantize_s4d_2b_rows(
                        v_res, proj_exact=False, cosine_search=False
                    )
                c_b = compute_online_value_coherence_scale(v_res, v_hat_ols)
                v_sc = v_sc_ols_f16.float() * c_b.unsqueeze(0)
            else:
                if s4d_cosine_search:
                    v_packed, v_sc_f16, _ = quantize_s4d_2b_pp_rows(
                        v_res, proj_exact=anchor_cfg.v_use_proj_exact
                    )
                else:
                    v_packed, v_sc_f16, _ = quantize_s4d_2b_rows(
                        v_res, proj_exact=anchor_cfg.v_use_proj_exact, cosine_search=False
                    )
                v_sc = v_sc_f16.float()
        else:
            if online_value_coherence:
                v_codes, v_sc_ols = _quantize_rows(
                    v_res, anchor_cfg.v_bits, use_proj_exact=False, unbiased=False, codebook=codebook
                )
                cb_v, _ = lloyd_max_codebook(anchor_cfg.v_bits, v_res.device, codebook=codebook)
                v_hat_ols = cb_v[v_codes.long()] * v_sc_ols.unsqueeze(-1)
                c_b = compute_online_value_coherence_scale(v_res, v_hat_ols)
                v_sc = v_sc_ols * c_b.unsqueeze(0)
            else:
                v_codes, v_sc = _quantize_rows(
                    v_res, anchor_cfg.v_bits, anchor_cfg.v_use_proj_exact, unbiased=False, codebook=codebook
                )
            v_packed = pack_indices(v_codes, anchor_cfg.v_bits)

        pages.append(
            CausalAnchorPageEncoding(
                page_idx=p_idx,
                anchor_page_idx=anc_idx,
                k_codes=k_packed,
                v_codes=v_packed,
                k_sc=pack_scale_with_gate(k_sc, k_gate),
                v_sc=pack_scale_with_gate(v_sc, v_gate),
                length=P,
            )
        )

    return CausalAnchorSequence(
        pages=pages,
        anchor_k_mu=anchor_k_mu,
        anchor_v_mu=anchor_v_mu,
        config=anchor_cfg,
    )


def decode_causal_anchor_pages(
    seq: CausalAnchorSequence,
    rotation: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.float32,
    *,
    codebook: str = "lm",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Decode a :class:`CausalAnchorSequence` back to ``(K, V)`` of shape ``(T, H, D)``."""
    cfg = seq.config
    if not seq.pages:
        empty = torch.zeros((0, 0, cfg.head_dim), dtype=out_dtype)
        return empty, empty.clone()
    dev = seq.pages[0].k_codes.device
    R = (
        build_rotation(cfg.head_dim, cfg.rotation_seed, device=dev)
        if rotation is None
        else rotation.to(dev)
    )
    ks: List[torch.Tensor] = []
    vs: List[torch.Tensor] = []
    for page in seq.pages:
        k_sc, k_g = unpack_scale_with_gate(page.k_sc)
        v_sc, v_g = unpack_scale_with_gate(page.v_sc)
        k_mu = seq.anchor_k_mu[page.anchor_page_idx]
        v_mu = seq.anchor_v_mu[page.anchor_page_idx]
        P, H = page.length, page.num_heads
        if cfg.k_use_s4d:
            kq = s4d_decode(page.k_codes[:P]).reshape(P, H, cfg.head_dim)
            k_rot = kq * k_sc[:P].unsqueeze(-1) + torch.where(
                k_g[:P].unsqueeze(-1) > 0.0, k_mu.float().unsqueeze(0), 0.0
            )
        else:
            k_idx = unpack_indices(page.k_codes[:P], cfg.k_bits, cfg.head_dim)
            k_rot = dequant_torch(k_idx, k_sc[:P], cfg.k_bits, mu=k_mu, gates=k_g[:P], codebook_kind=codebook)
        if cfg.v_use_s4d:
            vq = s4d_decode(page.v_codes[:P]).reshape(P, H, cfg.head_dim)
            v_rot = vq * v_sc[:P].unsqueeze(-1) + torch.where(
                v_g[:P].unsqueeze(-1) > 0.0, v_mu.float().unsqueeze(0), 0.0
            )
        else:
            v_idx = unpack_indices(page.v_codes[:P], cfg.v_bits, cfg.head_dim)
            v_rot = dequant_torch(v_idx, v_sc[:P], cfg.v_bits, mu=v_mu, gates=v_g[:P], codebook_kind=codebook)
        ks.append(unrotate(k_rot, R).to(out_dtype))
        vs.append(unrotate(v_rot, R).to(out_dtype))
    return torch.cat(ks, dim=0), torch.cat(vs, dim=0)


def causal_anchor_page_to_bytes(
    page: CausalAnchorPageEncoding, anchor_cfg: CausalAnchorConfig
) -> torch.Tensor:
    """Serialize one homogeneous ``P=16`` physical page to ``(H, page_bytes)`` uint8."""
    offs = anchor_cfg.page_payload_layout()
    H = page.num_heads
    buf = torch.zeros((H, offs["total"][1]), dtype=torch.uint8, device=page.k_codes.device)

    def _flat(t: torch.Tensor) -> torch.Tensor:
        return t.permute(1, 0, *range(2, t.dim())).reshape(H, -1)

    for name, data in (
        ("k_codes", _flat(page.k_codes)),
        ("v_codes", _flat(page.v_codes)),
        ("k_sc", _flat(page.k_sc).contiguous().view(torch.uint8).reshape(H, -1)),
        ("v_sc", _flat(page.v_sc).contiguous().view(torch.uint8).reshape(H, -1)),
    ):
        s, e = offs[name]
        buf[:, s:e] = data.to(torch.uint8)
    return buf


def causal_anchor_page_from_bytes(
    buf: torch.Tensor,
    anchor_cfg: CausalAnchorConfig,
    page_idx: int,
    length: Optional[int] = None,
) -> CausalAnchorPageEncoding:
    """Deserialize one homogeneous ``(H, page_bytes)`` uint8 physical page."""
    offs = anchor_cfg.page_payload_layout()
    if buf.shape[-1] < offs["total"][1]:
        raise ValueError(f"buffer has {buf.shape[-1]} B, page needs {offs['total'][1]} B")
    H = buf.shape[0]
    full_P = anchor_cfg.page_size
    req_len = full_P if length is None else int(length)
    if req_len < 0 or req_len > full_P:
        raise ValueError(f"length={req_len} out of range [0, {full_P}]")

    def _cut(name: str) -> torch.Tensor:
        s, e = offs[name]
        return buf[:, s:e].contiguous()

    return CausalAnchorPageEncoding(
        page_idx=int(page_idx),
        anchor_page_idx=anchor_cfg.anchor_page_index(int(page_idx)),
        k_codes=_cut("k_codes").reshape(H, full_P, anchor_cfg.k_pack_bytes).permute(1, 0, 2)[:req_len].contiguous(),
        v_codes=_cut("v_codes").reshape(H, full_P, anchor_cfg.v_pack_bytes).permute(1, 0, 2)[:req_len].contiguous(),
        k_sc=_cut("k_sc").view(torch.uint16).reshape(H, full_P).permute(1, 0)[:req_len].contiguous(),
        v_sc=_cut("v_sc").view(torch.uint16).reshape(H, full_P).permute(1, 0)[:req_len].contiguous(),
        length=req_len,
    )


# ===========================================================================
# ManifoldKV v4 P2: Native 2-Plane Manifold-Nested (S4D-2b + S4D-2b, 144 B/h/t)
# ===========================================================================


@dataclass
class NestedPlane0Block:
    """Plane 0 (Base ``S4D-2b``, 76 B/h/t at ``D=128, B=64``) — OLS-scaled base plane."""

    k_codes0: torch.Tensor  # (B, H, D//4) uint8
    v_codes0: torch.Tensor  # (B, H, D//4) uint8
    k_sc0: torch.Tensor     # (B, H) uint16 (FP16 OLS scale + bit-15 DC gate)
    v_sc0: torch.Tensor     # (B, H) uint16
    k_mu: torch.Tensor      # (H, D) fp16
    v_mu: torch.Tensor      # (H, D) fp16
    length: int = SUB_BLOCK

    @property
    def num_heads(self) -> int:
        return int(self.k_sc0.shape[1])


@dataclass
class NestedPlane1Side:
    """Separable Plane-1 residual refinement slab for ONE side (K or V, 34 B/h/t)."""

    codes1: torch.Tensor  # (B, H, D//4) uint8
    sc1: torch.Tensor     # (B, H) float16 positive scale
    length: int = SUB_BLOCK


@dataclass
class NestedBlockEncoding:
    """Native 2-plane ``Manifold-Nested`` block supporting O(1) 3-tier demotion."""

    plane0: NestedPlane0Block
    plane1_k: Optional[NestedPlane1Side]
    plane1_v: Optional[NestedPlane1Side]
    config: NestedLayoutConfig

    @property
    def tier(self) -> int:
        if self.plane1_k is not None and self.plane1_v is not None:
            return TIER_K4V4
        if self.plane1_k is not None:
            return TIER_K4V2
        return TIER_K2V2

    @property
    def has_k1(self) -> bool:
        return self.plane1_k is not None

    @property
    def has_v1(self) -> bool:
        return self.plane1_v is not None

    @property
    def bytes_per_head_per_token(self) -> float:
        return self.config.bytes_per_head_per_token(self.tier)

    def plane0_to_bytes(self) -> torch.Tensor:
        """Serialize Plane 0 to ``(H, plane0_bytes)`` uint8."""
        offs = self.config.plane0_layout()
        p0 = self.plane0
        H = p0.num_heads
        buf = torch.zeros((H, offs["total"][1]), dtype=torch.uint8, device=p0.k_codes0.device)

        def _flat(t: torch.Tensor) -> torch.Tensor:
            return t.permute(1, 0, *range(2, t.dim())).reshape(H, -1)

        for name, data in (
            ("k_codes0", _flat(p0.k_codes0)),
            ("v_codes0", _flat(p0.v_codes0)),
            ("k_sc0", _flat(p0.k_sc0).contiguous().view(torch.uint8).reshape(H, -1)),
            ("v_sc0", _flat(p0.v_sc0).contiguous().view(torch.uint8).reshape(H, -1)),
            ("k_mu", p0.k_mu.contiguous().view(torch.uint8).reshape(H, -1)),
            ("v_mu", p0.v_mu.contiguous().view(torch.uint8).reshape(H, -1)),
        ):
            s, e = offs[name]
            buf[:, s:e] = data.to(torch.uint8)
        return buf

    def _side_to_bytes(self, side: Optional[NestedPlane1Side]) -> Optional[torch.Tensor]:
        if side is None:
            return None
        offs = self.config.plane1_side_layout()
        H = self.plane0.num_heads
        buf = torch.zeros((H, offs["total"][1]), dtype=torch.uint8, device=side.codes1.device)
        c_flat = side.codes1.permute(1, 0, 2).reshape(H, -1)
        s_flat = side.sc1.permute(1, 0).contiguous().view(torch.uint8).reshape(H, -1)
        buf[:, offs["codes1"][0] : offs["codes1"][1]] = c_flat
        buf[:, offs["sc1"][0] : offs["sc1"][1]] = s_flat
        return buf

    def plane1_k_to_bytes(self) -> Optional[torch.Tensor]:
        return self._side_to_bytes(self.plane1_k)

    def plane1_v_to_bytes(self) -> Optional[torch.Tensor]:
        return self._side_to_bytes(self.plane1_v)

    def __getitem__(self, key: str) -> Optional[torch.Tensor]:
        if key == "k_codes0":
            return self.plane0.k_codes0
        if key == "v_codes0":
            return self.plane0.v_codes0
        if key == "k_sc0":
            return self.plane0.k_sc0
        if key == "v_sc0":
            return self.plane0.v_sc0
        if key == "k_mu":
            return self.plane0.k_mu
        if key == "v_mu":
            return self.plane0.v_mu
        if key == "k_codes1":
            return None if self.plane1_k is None else self.plane1_k.codes1
        if key == "k_sc1":
            return None if self.plane1_k is None else self.plane1_k.sc1
        if key == "v_codes1":
            return None if self.plane1_v is None else self.plane1_v.codes1
        if key == "v_sc1":
            return None if self.plane1_v is None else self.plane1_v.sc1
        raise KeyError(key)

    def __contains__(self, key: object) -> bool:
        return key in (
            "k_codes0",
            "v_codes0",
            "k_sc0",
            "v_sc0",
            "k_mu",
            "v_mu",
            "k_codes1",
            "k_sc1",
            "v_codes1",
            "v_sc1",
        )

    def physical_bytes(self) -> int:
        """Exact resident tensor bytes (Plane 0 + live Plane 1-K + live Plane 1-V)."""
        p0 = self.plane0
        total = 0
        for t in (p0.k_codes0, p0.v_codes0, p0.k_sc0, p0.v_sc0, p0.k_mu, p0.v_mu):
            total += int(t.numel()) * int(t.element_size())
        if self.plane1_k is not None:
            total += int(self.plane1_k.codes1.numel()) * int(self.plane1_k.codes1.element_size())
            total += int(self.plane1_k.sc1.numel()) * int(self.plane1_k.sc1.element_size())
        if self.plane1_v is not None:
            total += int(self.plane1_v.codes1.numel()) * int(self.plane1_v.codes1.element_size())
            total += int(self.plane1_v.sc1.numel()) * int(self.plane1_v.sc1.element_size())
        return total


def encode_nested_subblock(
    k_block: torch.Tensor,
    v_block: torch.Tensor,
    config: Optional[NestedLayoutConfig] = None,
    rotation: Optional[torch.Tensor] = None,
    sink_mask: Optional[torch.Tensor] = None,
    *,
    s4d_cosine_search: bool = True,
    k_proj_exact_plane1: bool = True,
) -> NestedBlockEncoding:
    """Encode one sub-block into 2-plane ``Manifold-Nested`` (``S4D-2b + S4D-2b``, 144 B/h/t).

    Plane 0 stores OLS-scaled ``S4D-2b++`` residuals (minimizing residual error energy for
    Plane 1); when read in demoted 2-bit K mode (``TIER_K2V2``), the decoder applies the
    exact closed-form debiasing multiplier ``(1 - S4D_DELTA)^{-1} = 1.1094`` at 0 extra bytes.
    Plane 1-K and Plane 1-V independently encode the exact residual ``e = y - y_hat_0`` in
    physically separable slabs (34 B/h/t each).
    """
    if k_block.shape != v_block.shape or k_block.dim() != 3:
        raise ValueError(f"expected matching (B, H, D) tensors, got {tuple(k_block.shape)}")
    B, H, D = k_block.shape
    cfg = NestedLayoutConfig(head_dim=D, sub_block=B) if config is None else config
    if B != cfg.sub_block or D != cfg.head_dim:
        raise ValueError(f"tensor shape {(B, H, D)} does not match {cfg}")

    R = (
        build_rotation(D, cfg.rotation_seed, device=k_block.device)
        if rotation is None
        else rotation.to(k_block.device)
    )
    mask = _sink_mask_for(sink_mask, B, k_block.device)

    k_rot = rotate(k_block, R)
    v_rot = rotate(v_block, R)
    k_mu = dc_subblock_mean(k_rot, mask)
    v_mu = dc_subblock_mean(v_rot, mask)
    if cfg.use_dc_gate:
        k_gate = dc_gate_decision(k_rot, k_mu)
        v_gate = dc_gate_decision(v_rot, v_mu)
    else:
        k_gate = torch.zeros((B, H), dtype=torch.uint8, device=k_rot.device)
        v_gate = k_gate.clone()

    k_res = k_rot - k_gate.float().unsqueeze(-1) * k_mu.float()
    v_res = v_rot - v_gate.float().unsqueeze(-1) * v_mu.float()

    # Plane 0: OLS-scaled S4D-2b++
    qfn = quantize_s4d_2b_pp_rows if s4d_cosine_search else quantize_s4d_2b_rows
    k_c0, k_s0_f16, k_yhat0 = qfn(k_res, proj_exact=False)
    v_c0, v_s0_f16, v_yhat0 = qfn(v_res, proj_exact=False)

    # Exact Plane-0 residuals e = y - y_hat_0
    e_k = k_res - k_yhat0
    e_v = v_res - v_yhat0

    # Plane 1-K: encode e_k with S4D-2b++, optionally applying exact Prop 1(1) projection on
    # combined (y_hat_0 + s_1 * q_1) so <y_hat_0 + s_1 * q_1, k_res> == ||k_res||^2!
    if s4d_cosine_search:
        k_c1 = s4d_encode_cosine_optimal(e_k)
        v_c1, v_s1_f16, _ = quantize_s4d_2b_pp_rows(e_v, proj_exact=False)
    else:
        k_c1, _, _ = quantize_s4d_2b_rows(e_k, proj_exact=False)
        v_c1, v_s1_f16, _ = quantize_s4d_2b_rows(e_v, proj_exact=False)

    q_k1 = s4d_decode(k_c1).reshape_as(e_k)
    ek_norm2 = e_k.square().sum(dim=-1)
    qk1_norm2 = q_k1.square().sum(dim=-1).clamp_min(1e-12)
    qk1_ek = (q_k1 * e_k).sum(dim=-1)
    s1_ols = torch.where(
        (ek_norm2 > 1e-12) & (qk1_ek > 0.0),
        qk1_ek / qk1_norm2,
        torch.zeros_like(ek_norm2),
    )
    if k_proj_exact_plane1:
        # Since y_hat_0 is OLS on k_res, <y_hat_0, k_res> ≈ ||y_hat_0||^2 and
        # ||k_res||^2 - <y_hat_0, k_res> = <e_k, k_res>. Setting
        # s1* = <e_k, k_res> / <q_k1, k_res> gives exact <y_hat_0 + s1* q_k1, k_res> = ||k_res||^2.
        rem_inner = (k_res.square().sum(dim=-1) - (k_yhat0 * k_res).sum(dim=-1)).clamp_min(0.0)
        qk1_k = (q_k1 * k_res).sum(dim=-1)
        s1_proj = torch.where(
            (ek_norm2 > 1e-12) & (qk1_k > 1e-12),
            rem_inner / qk1_k.clamp_min(1e-12),
            s1_ols,
        )
        # Guard against pathological sign flip when q_k1 is near-orthogonal to k_res
        s1_k = torch.where(
            (s1_proj >= 0.0) & (s1_proj <= 2.0 * s1_ols.clamp_min(1e-6)),
            s1_proj,
            s1_ols,
        )
    else:
        s1_k = s1_ols
    k_s1_f16 = s1_k.clamp(0.0, _SCALE_CLAMP).to(torch.float16)

    p0 = NestedPlane0Block(
        k_codes0=k_c0,
        v_codes0=v_c0,
        k_sc0=pack_scale_with_gate(k_s0_f16.float(), k_gate),
        v_sc0=pack_scale_with_gate(v_s0_f16.float(), v_gate),
        k_mu=k_mu,
        v_mu=v_mu,
        length=B,
    )
    p1_k = NestedPlane1Side(codes1=k_c1, sc1=k_s1_f16, length=B)
    p1_v = NestedPlane1Side(codes1=v_c1, sc1=v_s1_f16, length=B)
    return NestedBlockEncoding(plane0=p0, plane1_k=p1_k, plane1_v=p1_v, config=cfg)


def demote_nested_block(
    block: NestedBlockEncoding, target_tier: int
) -> NestedBlockEncoding:
    """O(1) zero-copy in-place 3-tier demotion (``K4V4 -> K4V2 -> K2V2``).

    Drops Plane 1-V and/or Plane 1-K references immediately without touching,
    copying, or re-quantizing Plane 0.
    """
    if target_tier == TIER_K4V4:
        return NestedBlockEncoding(
            plane0=block.plane0,
            plane1_k=block.plane1_k,
            plane1_v=block.plane1_v,
            config=block.config,
        )
    if target_tier == TIER_K4V2:
        return NestedBlockEncoding(
            plane0=block.plane0,
            plane1_k=block.plane1_k,
            plane1_v=None,
            config=block.config,
        )
    if target_tier == TIER_K2V2:
        return NestedBlockEncoding(
            plane0=block.plane0,
            plane1_k=None,
            plane1_v=None,
            config=block.config,
        )
    raise ValueError(f"unknown target_tier {target_tier!r}; expected 0, 1, or 2")


def _decode_nested_rotated(
    block: NestedBlockEncoding,
    use_k1: bool,
    use_v1: bool,
    debias_demoted_k: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Decode ``(k_rot, v_rot)`` in rotated space for explicit Plane-1 flags."""
    p0 = block.plane0
    B, H, D = p0.length, p0.num_heads, block.config.head_dim
    k_sc0, k_g = unpack_scale_with_gate(p0.k_sc0)
    v_sc0, v_g = unpack_scale_with_gate(p0.v_sc0)

    kq0 = s4d_decode(p0.k_codes0).reshape(B, H, D)
    vq0 = s4d_decode(p0.v_codes0).reshape(B, H, D)

    k_has_p1 = bool(use_k1) and (block.plane1_k is not None)
    v_has_p1 = bool(use_v1) and (block.plane1_v is not None)

    if k_has_p1:
        assert block.plane1_k is not None
        kq1 = s4d_decode(block.plane1_k.codes1).reshape(B, H, D)
        k_res = kq0 * k_sc0.unsqueeze(-1) + kq1 * block.plane1_k.sc1.float().unsqueeze(-1)
    else:
        gain = S4D_DEBIASED_GAIN if debias_demoted_k else 1.0
        k_res = kq0 * (k_sc0 * gain).unsqueeze(-1)

    if v_has_p1:
        assert block.plane1_v is not None
        vq1 = s4d_decode(block.plane1_v.codes1).reshape(B, H, D)
        v_res = vq0 * v_sc0.unsqueeze(-1) + vq1 * block.plane1_v.sc1.float().unsqueeze(-1)
    else:
        v_res = vq0 * v_sc0.unsqueeze(-1)

    k_rot = k_res + torch.where(k_g.unsqueeze(-1) > 0.0, p0.k_mu.float().unsqueeze(0), 0.0)
    v_rot = v_res + torch.where(v_g.unsqueeze(-1) > 0.0, p0.v_mu.float().unsqueeze(0), 0.0)
    return k_rot, v_rot


def decode_nested_subblock(
    block: NestedBlockEncoding,
    tier: Optional[int] = None,
    rotation: Optional[torch.Tensor] = None,
    out_dtype: torch.dtype = torch.float32,
    *,
    debias_demoted_k: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Decode one :class:`NestedBlockEncoding` at its resident tier (or a requested lower tier)."""
    eff_tier = block.tier if tier is None else int(tier)
    if eff_tier not in (TIER_K4V4, TIER_K4V2, TIER_K2V2):
        raise ValueError(f"unknown tier {eff_tier!r}")
    use_k1 = eff_tier in (TIER_K4V4, TIER_K4V2)
    use_v1 = eff_tier == TIER_K4V4
    k_rot, v_rot = _decode_nested_rotated(
        block, use_k1=use_k1, use_v1=use_v1, debias_demoted_k=debias_demoted_k
    )
    R = (
        build_rotation(block.config.head_dim, block.config.rotation_seed, device=k_rot.device)
        if rotation is None
        else rotation.to(k_rot.device)
    )
    return unrotate(k_rot, R).to(out_dtype), unrotate(v_rot, R).to(out_dtype)


def nested_selective_attention(
    q: torch.Tensor,
    blocks: Sequence[NestedBlockEncoding],
    rotation: Optional[torch.Tensor] = None,
    *,
    margin: float = 6.0,
    scale: Optional[float] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """ZenMargin-style online selective Plane-1 refinement over ``Manifold-Nested`` blocks.

    Pass 1 scores all blocks using **Plane 0 only** (76 B/h/t traffic) to find the running
    max logit ``m_max`` per query head. Pass 2 selectively fetches Plane 1 (K + V) ONLY for
    blocks whose Plane-0 max logit lies within ``margin`` nats of ``m_max`` — achieving
    near-4-bit attention accuracy at ~2.1-bit effective HBM bandwidth.

    Args:
        q: ``(H_kv, D)`` or ``(H_kv, G, D)`` query tensor in original (unrotated) basis.
        blocks: sequence of :class:`NestedBlockEncoding`.
        rotation: optional ``(D, D)`` orthogonal rotation.
        margin: logit margin ``Delta`` below running max to trigger Plane-1 refinement.
        scale: softmax scale (defaults to ``1 / sqrt(D)``).

    Returns:
        ``(out, stats)`` where ``out`` has the same shape as ``q`` and ``stats`` reports
        ``blocks_total``, ``blocks_refined``, ``refine_fraction``, and
        ``effective_bytes_per_head_per_token``.
    """
    if not blocks:
        return torch.zeros_like(q), {
            "blocks_total": 0.0,
            "blocks_refined": 0.0,
            "refine_fraction": 0.0,
            "effective_bytes_per_head_per_token": 0.0,
        }
    cfg = blocks[0].config
    D = cfg.head_dim
    sc = (D ** -0.5) if scale is None else float(scale)
    dev = q.device
    R = (
        build_rotation(D, cfg.rotation_seed, device=dev)
        if rotation is None
        else rotation.to(dev)
    )

    squeeze_g = False
    if q.dim() == 2:
        qf = q.float().unsqueeze(1)  # (H, 1, D)
        squeeze_g = True
    elif q.dim() == 3:
        qf = q.float()  # (H, G, D)
    else:
        raise ValueError(f"q must be (H, D) or (H, G, D), got {tuple(q.shape)}")
    H, G, _ = qf.shape
    q_rot = torch.matmul(qf, R)  # (H, G, D)

    # Pass 1: score Plane 0 only for every block
    p0_logits_list: List[torch.Tensor] = []
    p0_v_list: List[torch.Tensor] = []
    blk_max = torch.full((len(blocks), H, G), -1e30, dtype=torch.float32, device=dev)

    for i, blk in enumerate(blocks):
        k_rot0, v_rot0 = _decode_nested_rotated(blk, use_k1=False, use_v1=False)
        # k_rot0: (B, H, D) -> logits (H, G, B)
        lg = torch.einsum("hgd,bhd->hgb", q_rot, k_rot0) * sc
        p0_logits_list.append(lg)
        p0_v_list.append(v_rot0)
        blk_max[i] = lg.max(dim=-1).values

    global_max = blk_max.max(dim=0).values  # (H, G)

    # Pass 2: refine only blocks within `margin` of global_max on any query head
    all_logits: List[torch.Tensor] = []
    all_v_rot: List[torch.Tensor] = []
    refined_count = 0
    total_bytes_per_tok = 0.0
    p0_rate = cfg.bytes_per_head_per_token(TIER_K2V2)
    p1_side_rate = float(cfg.plane1_side_bytes) / float(cfg.sub_block)

    for i, blk in enumerate(blocks):
        need_refine = bool(((global_max - blk_max[i]) <= float(margin)).any().item())
        if need_refine and (blk.has_k1 or blk.has_v1):
            refined_count += 1
            k_rot1, v_rot1 = _decode_nested_rotated(
                blk, use_k1=blk.has_k1, use_v1=blk.has_v1
            )
            lg = torch.einsum("hgd,bhd->hgb", q_rot, k_rot1) * sc
            all_logits.append(lg)
            all_v_rot.append(v_rot1)
            extra = (p1_side_rate if blk.has_k1 else 0.0) + (p1_side_rate if blk.has_v1 else 0.0)
            total_bytes_per_tok += p0_rate + extra
        else:
            all_logits.append(p0_logits_list[i])
            all_v_rot.append(p0_v_list[i])
            total_bytes_per_tok += p0_rate

    logits_cat = torch.cat(all_logits, dim=-1)  # (H, G, T)
    v_rot_cat = torch.cat(all_v_rot, dim=0)     # (T, H, D)
    probs = torch.softmax(logits_cat, dim=-1)
    out_rot = torch.einsum("hgt,thd->hgd", probs, v_rot_cat)
    out = torch.matmul(out_rot, R.T).to(q.dtype)
    if squeeze_g:
        out = out.squeeze(1)

    n_blks = len(blocks)
    return out, {
        "blocks_total": float(n_blks),
        "blocks_refined": float(refined_count),
        "refine_fraction": float(refined_count) / float(n_blks),
        "effective_bytes_per_head_per_token": total_bytes_per_tok / float(n_blks),
    }


# ===========================================================================
# ManifoldKV v4 P3: Weight-Absorbed ManifoldKV-MLA & StateTier INT8 Checkpoints
# ===========================================================================


def absorb_mla_rotation_weights(
    w_dkv: torch.Tensor,
    w_uk: torch.Tensor,
    w_uv: torch.Tensor,
    seed: int = 1337,
    *,
    kv_a_layernorm_weight: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fold orthogonal ``Q in O(D_c)`` directly into MLA projection matrices at load time.

    Because the shared MLA latent ``c_KV in R^{D_c}`` (e.g. ``D_c = 512``) has NO RoPE:
      - ``W_DKV' = W_DKV @ Q``  (maps hidden states directly into rotated latent basis)
      - ``W_UK'  = Q^T @ (diag(gamma) @ W_UK)`` (when ``kv_a_layernorm_weight`` ``gamma``
        is supplied, e.g. DeepSeek-V2/V3/R1; caller resets ``kv_a_layernorm.weight = 1``)
      - ``W_UV'  = Q^T @ (diag(gamma) @ W_UV)``

    At decode time, queries and outputs require **ZERO online rotation or unrotation**!

    Args:
        w_dkv: ``(d_model, D_c)`` down-projection weight.
        w_uk: ``(D_c, d_k)`` or ``(H, D_c, d_k)`` key up-projection weight.
        w_uv: ``(D_c, d_v)`` or ``(H, D_c, d_v)`` value up-projection weight.
        seed: Haar rotation seed.
        kv_a_layernorm_weight: optional ``(D_c,)`` RMSNorm gain ``gamma`` between
            ``W_DKV`` and ``W_UK``/``W_UV``; folded into ``W_UK``/``W_UV`` before
            left-multiplying by ``Q^T`` so unit-gain ``RMSNorm(u @ Q) == RMSNorm(u) @ Q``.

    Returns:
        ``(w_dkv_rot, w_uk_rot, w_uv_rot, Q)`` in the input weights' dtypes.
    """
    D_c = int(w_dkv.shape[-1])
    orig_dev = w_dkv.device
    use_cpu_f64 = not _device_supports_fp64(orig_dev)
    calc_dev = torch.device("cpu") if use_cpu_f64 else orig_dev
    Q = build_rotation(D_c, seed=seed, device=orig_dev)  # (D_c, D_c)
    Q64 = Q.to(device=calc_dev, dtype=torch.float64)

    gamma64: Optional[torch.Tensor] = None
    if kv_a_layernorm_weight is not None:
        g = kv_a_layernorm_weight.detach().to(device=calc_dev, dtype=torch.float64).reshape(-1)
        if g.numel() != D_c:
            raise ValueError(
                f"kv_a_layernorm_weight must have {D_c} elements, got {g.numel()}"
            )
        gamma64 = g

    w_dkv_rot = torch.matmul(
        w_dkv.to(device=calc_dev, dtype=torch.float64), Q64
    ).to(device=orig_dev, dtype=w_dkv.dtype)

    def _left_mul_qt(w: torch.Tensor) -> torch.Tensor:
        w_dev = w.device
        w64 = w.to(device=calc_dev, dtype=torch.float64)
        if w64.dim() == 2:
            if w64.shape[0] != D_c:
                raise ValueError(f"expected leading dim {D_c}, got {tuple(w.shape)}")
            if gamma64 is not None:
                w64 = gamma64.unsqueeze(-1) * w64
            return torch.matmul(Q64.T, w64).to(device=w_dev, dtype=w.dtype)
        if w64.dim() == 3:
            if w64.shape[1] != D_c:
                raise ValueError(f"expected dim 1 == {D_c}, got {tuple(w.shape)}")
            if gamma64 is not None:
                w64 = gamma64.view(1, D_c, 1) * w64
            return torch.einsum("cd,hdk->hck", Q64.T, w64).to(device=w_dev, dtype=w.dtype)
        raise ValueError(f"expected 2D or 3D up-projection weight, got {tuple(w.shape)}")

    return w_dkv_rot, _left_mul_qt(w_uk), _left_mul_qt(w_uv), Q


@dataclass
class MLABlockEncoding:
    """Encoded sub-block of weight-absorbed ``ManifoldKV-MLA`` shared latent + decoupled RoPE key."""

    c_codes: torch.Tensor              # (B, D_c*bits//8) uint8
    c_sc: torch.Tensor                 # (B,) uint16 (FP16 scalar scale + bit-15 DC gate)
    c_mu: torch.Tensor                 # (D_c,) fp16 (0 Dirichlet attenuation!)
    kr_codes: Optional[torch.Tensor]   # (B, D_r*bits//8) uint8 or (B, D_r) fp8
    kr_sc: Optional[torch.Tensor]      # (B,) uint16 or fp16
    kr_mu: Optional[torch.Tensor]      # (D_r,) fp16 or None (if FP8)
    config: MLALayoutConfig
    length: int = SUB_BLOCK


def encode_mla_subblock(
    c_kv_rot: torch.Tensor,
    k_rope: Optional[torch.Tensor] = None,
    config: Optional[MLALayoutConfig] = None,
    sink_mask: Optional[torch.Tensor] = None,
    *,
    s4d_cosine_search: bool = True,
) -> MLABlockEncoding:
    """Encode one sub-block of already-rotated shared MLA latents ``c_kv_rot (B, D_c)`` + ``k_rope (B, D_r)``.

    Uses ONE scalar FP16 scale ``s_t`` per token on ``c_kv_rot`` (100% compatible with BOTH
    ``QK^T`` channel contraction AND ``PV`` token contraction — zero AscMLA/NVFP4-MLA
    scale conflict!) and full-efficiency FP16 sub-block DC (``D_B(0) = 1.0``).
    """
    if c_kv_rot.dim() != 2:
        raise ValueError(f"c_kv_rot must be (B, D_c), got {tuple(c_kv_rot.shape)}")
    B, D_c = c_kv_rot.shape
    D_r = 0 if k_rope is None else int(k_rope.shape[-1])
    cfg = (
        MLALayoutConfig(latent_dim=D_c, rope_dim=D_r, sub_block=B)
        if config is None
        else config
    )
    if B != cfg.sub_block or D_c != cfg.latent_dim:
        raise ValueError(f"c_kv_rot shape {(B, D_c)} mismatches {cfg}")

    mask = _sink_mask_for(sink_mask, B, c_kv_rot.device)
    c_3d = torch.nan_to_num(c_kv_rot.float(), nan=0.0, posinf=_SCALE_CLAMP, neginf=-_SCALE_CLAMP).unsqueeze(1)
    c_mu = dc_subblock_mean(c_3d, mask).squeeze(0)  # (D_c,) fp16
    if cfg.use_dc_gate:
        c_gate = dc_gate_decision(c_3d, c_mu.unsqueeze(0)).squeeze(1)  # (B,) uint8
    else:
        c_gate = torch.zeros((B,), dtype=torch.uint8, device=c_kv_rot.device)
    c_res = c_3d.squeeze(1) - c_gate.float().unsqueeze(-1) * c_mu.float().unsqueeze(0)

    if cfg.latent_use_s4d:
        qfn = quantize_s4d_2b_pp_rows if s4d_cosine_search else quantize_s4d_2b_rows
        # OLS scale on shared latent balances QK^T and PV; proj_exact=False minimizes L2 error
        c_codes, c_sc_f16, _ = qfn(c_res, proj_exact=False)
        c_sc_u16 = pack_scale_with_gate(c_sc_f16.float(), c_gate)
    else:
        c_idx, c_sc = _quantize_rows(
            c_res.unsqueeze(1), cfg.latent_bits, use_proj_exact=False, unbiased=False
        )
        c_codes = pack_indices(c_idx.squeeze(1), cfg.latent_bits)
        c_sc_u16 = pack_scale_with_gate(c_sc.squeeze(1), c_gate)

    # Decoupled RoPE key k_R
    kr_codes: Optional[torch.Tensor] = None
    kr_sc: Optional[torch.Tensor] = None
    kr_mu: Optional[torch.Tensor] = None
    if cfg.rope_dim > 0:
        if k_rope is None or k_rope.shape != (B, cfg.rope_dim):
            raise ValueError(f"expected k_rope of shape {(B, cfg.rope_dim)}")
        krf = torch.nan_to_num(k_rope.float(), nan=0.0, posinf=_SCALE_CLAMP, neginf=-_SCALE_CLAMP)
        if cfg.rope_fp8:
            fp8_dt, fp8_max = platform_fp8_dtype(krf.device)
            amax = krf.abs().amax(dim=-1)
            sc_raw = amax / fp8_max
            sc = torch.where(
                amax > 0.0,
                sc_raw.clamp(_FP16_MIN_SUBNORMAL, _SCALE_CLAMP),
                torch.zeros_like(sc_raw),
            ).to(torch.float16)
            sc_f32 = sc.float()
            kr_codes = torch.where(
                (sc_f32 > 0.0).unsqueeze(-1),
                (krf / sc_f32.clamp_min(_FP16_MIN_SUBNORMAL).unsqueeze(-1)).clamp(-fp8_max, fp8_max),
                torch.zeros_like(krf),
            ).to(fp8_dt)
            kr_sc = sc
            kr_mu = None
        else:
            R_r = build_rotation(cfg.rope_dim, cfg.rotation_seed + 17, device=krf.device)
            kr_rot = rotate(krf, R_r).unsqueeze(1)
            kr_mu = dc_subblock_mean(kr_rot, mask).squeeze(0)
            kr_gate = (
                dc_gate_decision(kr_rot, kr_mu.unsqueeze(0)).squeeze(1)
                if cfg.use_dc_gate
                else torch.zeros((B,), dtype=torch.uint8, device=krf.device)
            )
            kr_res = kr_rot.squeeze(1) - kr_gate.float().unsqueeze(-1) * kr_mu.float().unsqueeze(0)
            kr_idx, kr_scale = _quantize_rows(
                kr_res.unsqueeze(1), cfg.rope_bits, use_proj_exact=True, unbiased=True
            )
            kr_codes = pack_indices(kr_idx.squeeze(1), cfg.rope_bits)
            kr_sc = pack_scale_with_gate(kr_scale.squeeze(1), kr_gate)

    return MLABlockEncoding(
        c_codes=c_codes,
        c_sc=c_sc_u16,
        c_mu=c_mu,
        kr_codes=kr_codes,
        kr_sc=kr_sc,
        kr_mu=kr_mu,
        config=cfg,
        length=B,
    )


def decode_mla_subblock(
    encoded: MLABlockEncoding,
    out_dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Decode an :class:`MLABlockEncoding` -> ``(c_kv_rot_hat (B, D_c), k_rope_hat (B, D_r)|None)``."""
    cfg = encoded.config
    B = encoded.length
    c_sc, c_gate = unpack_scale_with_gate(encoded.c_sc)
    if cfg.latent_use_s4d:
        c_q = s4d_decode(encoded.c_codes).reshape(B, cfg.latent_dim)
        c_hat = c_q * c_sc.unsqueeze(-1) + torch.where(
            c_gate.unsqueeze(-1) > 0.0, encoded.c_mu.float().unsqueeze(0), 0.0
        )
    else:
        c_idx = unpack_indices(encoded.c_codes, cfg.latent_bits, cfg.latent_dim)
        c_hat = dequant_torch(c_idx, c_sc, cfg.latent_bits, mu=encoded.c_mu, gates=c_gate)

    kr_hat: Optional[torch.Tensor] = None
    if cfg.rope_dim > 0 and encoded.kr_codes is not None and encoded.kr_sc is not None:
        if cfg.rope_fp8:
            kr_hat = encoded.kr_codes.float() * encoded.kr_sc.float().unsqueeze(-1)
        else:
            kr_sc, kr_gate = unpack_scale_with_gate(encoded.kr_sc)
            kr_idx = unpack_indices(encoded.kr_codes, cfg.rope_bits, cfg.rope_dim)
            kr_rot = dequant_torch(
                kr_idx, kr_sc, cfg.rope_bits, mu=encoded.kr_mu, gates=kr_gate
            )
            R_r = build_rotation(cfg.rope_dim, cfg.rotation_seed + 17, device=kr_rot.device)
            kr_hat = unrotate(kr_rot, R_r)
        kr_hat = kr_hat.to(out_dtype)

    return c_hat.to(out_dtype), kr_hat


def mla_attention_reference(
    q_nope_rot: torch.Tensor,
    q_rope: Optional[torch.Tensor],
    blocks: Sequence[MLABlockEncoding],
    scale: Optional[float] = None,
) -> torch.Tensor:
    """Zero-online-rotation weight-absorbed MLA decode attention using single shared ``s_t``.

    Args:
        q_nope_rot: ``(H_q, D_c)`` absorbed query already in the ``Q``-rotated latent basis
            (via ``W_UK' = Q^T W_UK``; zero online rotation!).
        q_rope: optional ``(H_q, D_r)`` decoupled RoPE query.
        blocks: sequence of :class:`MLABlockEncoding`.
        scale: softmax scale (defaults to ``1 / sqrt(D_c + D_r)``).

    Returns:
        ``out_latent_rot`` of shape ``(H_q, D_c)`` (contract directly with ``W_UV' = Q^T W_UV``!).
    """
    if not blocks:
        return torch.zeros_like(q_nope_rot)
    cfg = blocks[0].config
    D_c, D_r = cfg.latent_dim, cfg.rope_dim
    sc = ((D_c + D_r) ** -0.5) if scale is None else float(scale)

    c_list: List[torch.Tensor] = []
    kr_list: List[torch.Tensor] = []
    for blk in blocks:
        c_hat, kr_hat = decode_mla_subblock(blk, out_dtype=torch.float32)
        c_list.append(c_hat)
        if kr_hat is not None:
            kr_list.append(kr_hat)

    c_all = torch.cat(c_list, dim=0)  # (T, D_c)
    logits = torch.matmul(q_nope_rot.float(), c_all.T)  # (H_q, T)
    if D_r > 0 and q_rope is not None and kr_list:
        kr_all = torch.cat(kr_list, dim=0)  # (T, D_r)
        logits = logits + torch.matmul(q_rope.float(), kr_all.T)
    probs = torch.softmax(logits * sc, dim=-1)  # (H_q, T)
    out = torch.matmul(probs, c_all)  # (H_q, D_c)
    return out.to(q_nope_rot.dtype)


@dataclass
class StateTierCheckpoint:
    """Resting INT8 recurrent-state snapshot quantized along the value axis (``StateTier``)."""

    q_state: torch.Tensor       # (..., H, D_k, D_v) int8
    scales_fp16: torch.Tensor   # (..., H, 1, D_v) float16
    orig_dtype: torch.dtype
    config: StateTierLayoutConfig

    @property
    def nbytes(self) -> int:
        return int(self.q_state.numel() * self.q_state.element_size()) + int(
            self.scales_fp16.numel() * self.scales_fp16.element_size()
        )

    @property
    def compression_ratio(self) -> float:
        return self.config.compression_ratio


def quantize_recurrent_state_int8(state: torch.Tensor) -> StateTierCheckpoint:
    """``StateTier`` resting GDN/Mamba recurrent-state INT8 checkpoint along the value axis.

    Leaves active running states exact; compresses resting/APC-cached snapshots
    ``(..., H, D_k, D_v)`` by computing one FP16 scale per value column ``v`` across
    the key dimension ``D_k`` (dim ``-2``): ``scale[..., :, v] = max_k |S[..., k, v]| / 127``.
    """
    if state.dim() < 3:
        raise ValueError(f"expected (..., H, D_k, D_v) state tensor, got {tuple(state.shape)}")
    H, D_k, D_v = int(state.shape[-3]), int(state.shape[-2]), int(state.shape[-1])
    cfg = StateTierLayoutConfig(num_heads=H, key_dim=D_k, value_dim=D_v)

    sf = torch.nan_to_num(state.detach().float(), nan=0.0, posinf=_SCALE_CLAMP, neginf=-_SCALE_CLAMP)
    amax = sf.abs().amax(dim=-2, keepdim=True)  # (..., H, 1, D_v)
    sc_raw = amax / 127.0
    scales_fp16 = torch.where(
        amax > 0.0,
        sc_raw.clamp(_FP16_MIN_SUBNORMAL, _SCALE_CLAMP),
        torch.zeros_like(sc_raw),
    ).to(torch.float16)
    sc_f32 = scales_fp16.float()
    q = torch.where(
        sc_f32 > 0.0,
        torch.round(sf / sc_f32.clamp_min(_FP16_MIN_SUBNORMAL)).clamp(-127.0, 127.0),
        torch.zeros_like(sf),
    ).to(torch.int8)
    return StateTierCheckpoint(
        q_state=q.contiguous(),
        scales_fp16=scales_fp16.contiguous(),
        orig_dtype=state.dtype,
        config=cfg,
    )


def dequantize_recurrent_state_int8(
    ckpt: StateTierCheckpoint, out_dtype: Optional[torch.dtype] = None
) -> torch.Tensor:
    """Restore a resting :class:`StateTierCheckpoint` back to exact FP32/BF16 running state."""
    dt = ckpt.orig_dtype if out_dtype is None else out_dtype
    restored = ckpt.q_state.float() * ckpt.scales_fp16.float()
    return restored.to(dt)


# ===========================================================================
# ManifoldKV v5: Weight-Gram Preconditioning, KV-Kashin J=2 Sign-Frame 2-bit
# Codec, Dynamic Mid-Sequence Outlier/Delimiter Sink Sideband, CompactGDN
# ===========================================================================


def compute_weight_gram_precond(
    w_q: torch.Tensor,
    q_norm_w: Optional[torch.Tensor] = None,
    *,
    eps: float = 1e-4,
    num_groups: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-calibration Weight-Gram query preconditioner for NoPE layers.

    Computes ``M_q = (1 / (G * d)) * sum_g diag(g_q) W_{Q,g}^T W_{Q,g} diag(g_q)``
    (or head-space ``diag(g_q) W_{Q,g} W_{Q,g}^T diag(g_q)`` when ``w_q`` is
    ``[G, D, d_in]`` / ``[G*D, d_in]``) and returns ``(P, P_inv)`` where
    ``P = (M_q + eps I)^{1/2}`` and ``P_inv = (M_q + eps I)^{-1/2}`` so
    ``<q P^{-1}, k P> == <q, k>`` with zero calibration tokens.

    Args:
        w_q: Query projection weight ``(D, d_in)`` or ``(G, D, d_in)`` or ``(G*D, d_in)``.
        q_norm_w: Optional post-projection QK-norm weight ``(D,)`` or ``(G, D)``.
        eps: Diagonal ridge for numerical stability.
        num_groups: Optional group count ``G`` when ``w_q`` is 2D ``(G*D, d_in)``.
    """
    wf = torch.nan_to_num(w_q.detach().float(), nan=0.0, posinf=1e4, neginf=-1e4)
    if wf.dim() == 2:
        if num_groups is not None and int(num_groups) > 1:
            G = int(num_groups)
            if wf.shape[0] % G != 0:
                raise ValueError(f"w_q.shape[0]={wf.shape[0]} not divisible by num_groups={G}")
            D = wf.shape[0] // G
            wf = wf.view(G, D, wf.shape[1])
        else:
            wf = wf.unsqueeze(0)  # (1, D, d_in)
    elif wf.dim() != 3:
        raise ValueError(f"w_q must be 2D or 3D, got {tuple(w_q.shape)}")
    G, D, d_in = wf.shape
    if q_norm_w is not None:
        gn = torch.nan_to_num(
            q_norm_w.detach().to(device=wf.device, dtype=torch.float32),
            nan=1.0,
            posinf=1e4,
            neginf=-1e4,
        )
        if gn.dim() == 1:
            if gn.shape[0] != D:
                raise ValueError(f"q_norm_w shape {tuple(gn.shape)} != head_dim {D}")
            wf = wf * gn.view(1, D, 1)
        elif gn.dim() == 2:
            wf = wf * gn.view(G, D, 1)
        else:
            raise ValueError(f"q_norm_w must be 1D or 2D, got {tuple(gn.shape)}")
    # Head-space Gram M_q = (1 / (G * d_in)) * sum_g W_{Q,g} W_{Q,g}^T  [D, D]
    eps_val = float(eps)
    if not math.isfinite(eps_val) or eps_val < 0.0:
        raise ValueError(f"eps must be finite and >= 0, got {eps!r}")
    eps_safe = max(eps_val, 1e-12)
    gram = torch.einsum("gdi,gei->de", wf, wf) / float(max(1, G * d_in))
    gram = 0.5 * (gram + gram.T)
    eye = torch.eye(D, device=gram.device, dtype=torch.float32)
    evals, evecs = torch.linalg.eigh(gram + eps_safe * eye)
    evals = evals.clamp_min(eps_safe)
    sqrt_e = torch.sqrt(evals)
    inv_sqrt_e = 1.0 / sqrt_e
    P = (evecs * sqrt_e.unsqueeze(0)) @ evecs.T
    P_inv = (evecs * inv_sqrt_e.unsqueeze(0)) @ evecs.T
    return P.contiguous(), P_inv.contiguous()


def _pack_sign_bits_u8(signs_pm1: torch.Tensor) -> torch.Tensor:
    """Pack ``{-1, +1}`` sign tensor ``(..., D)`` (``D % 8 == 0``) into ``(..., D // 8)`` uint8."""
    D = int(signs_pm1.shape[-1])
    if D % 8 != 0:
        raise ValueError(f"head_dim must be a multiple of 8, got {D}")
    bits = (signs_pm1 > 0).to(torch.uint8).reshape(*signs_pm1.shape[:-1], D // 8, 8)
    shifts = torch.arange(8, device=signs_pm1.device, dtype=torch.uint8)
    return (bits << shifts).sum(dim=-1, dtype=torch.uint8).contiguous()


def _unpack_sign_bits_pm1(packed: torch.Tensor, head_dim: int) -> torch.Tensor:
    """Unpack ``(..., D // 8)`` uint8 sign bits into ``(..., D)`` float32 in ``{-1.0, +1.0}``."""
    shifts = torch.arange(8, device=packed.device, dtype=torch.uint8)
    bits = ((packed.unsqueeze(-1) >> shifts) & 1).reshape(*packed.shape[:-1], head_dim)
    return torch.where(bits > 0, 1.0, -1.0).to(torch.float32)


@dataclass
class KVKashinEncoding:
    """Codebook-free ``KV-Kashin`` (arXiv:2612.44913) ``J=2`` sign-frame 2-bit key encoding."""

    frame_bits: torch.Tensor    # (J, T, H, D // 8) uint8
    frame_scales: torch.Tensor  # (J, T, H) float16
    head_dim: int
    seed: int = 1337
    j_frames: int = 2

    @property
    def nbytes(self) -> int:
        return int(self.frame_bits.numel() * self.frame_bits.element_size()) + int(
            self.frame_scales.numel() * self.frame_scales.element_size()
        )


def encode_kv_kashin_2b(
    k: torch.Tensor,
    *,
    seed: int = 1337,
    j_frames: int = 2,
    is_key: bool = True,
) -> KVKashinEncoding:
    """Codebook-free ``KV-Kashin`` ``J``-frame orthogonal sign-frame 2-bit key codec.

    Uses ``J=2`` independent randomized orthogonal frames ``H_0, H_1`` (1 sign bit/coord
    per frame = 2 bits/coord total, zero LUT/codebook) with greedy residual projection:
      ``b_j = sign(r_j @ H_j)``, ``s_j = mean(|r_j @ H_j|)``, ``r_{j+1} = r_j - s_j b_j @ H_j^T``.
    When ``is_key=True``, applies Prop. 1 Proj-Exact scale restoration on the final frame
    so ``E[<q, k_hat><q, k>] / E[<q, k>^2] == 1`` (eliminating the -13.2% OLS shrinkage bias).
    """
    if k.dim() != 3:
        raise ValueError(f"expected k of shape (T, H, D), got {tuple(k.shape)}")
    T, H, D = k.shape
    if j_frames < 1:
        raise ValueError(f"j_frames must be >= 1, got {j_frames}")
    dev = k.device
    k0 = torch.nan_to_num(k.detach().float(), nan=0.0, posinf=_SCALE_CLAMP, neginf=-_SCALE_CLAMP)
    res = k0.clone()
    accum = torch.zeros_like(k0)
    bits_list: List[torch.Tensor] = []
    scales_list: List[torch.Tensor] = []
    n_frames = int(j_frames)
    for j in range(n_frames):
        H_j = build_rotation(D, seed=int(seed) + 997 * j, device=dev)
        y = torch.matmul(res, H_j)  # (T, H, D)
        sgn = torch.where(y >= 0.0, 1.0, -1.0)
        sc_ols = y.abs().mean(dim=-1)
        if is_key and j == n_frames - 1:
            # Final-frame Proj-Exact restoration:
            # s_{J-1} = (||k0||^2 - <k0, accum>) / <k0 @ H_j, sgn>, clamped to [0, 2*s_ols]
            k0_rot = torch.matmul(k0, H_j)
            denom = (k0_rot * sgn).sum(dim=-1)
            numer = (k0 * (k0 - accum)).sum(dim=-1)
            safe_den = torch.where(denom > 1e-12, denom, torch.ones_like(denom))
            sc_pe = torch.where(denom > 1e-12, numer / safe_den, sc_ols)
            sc_f = sc_pe.clamp(min=0.0)
            sc_f = torch.minimum(sc_f, 2.0 * sc_ols)
        else:
            sc_f = sc_ols
        sc = sc_f.clamp(0.0, _SCALE_CLAMP).to(torch.float16)
        bits_list.append(_pack_sign_bits_u8(sgn))
        scales_list.append(sc)
        delta = torch.matmul(sgn * sc.float().unsqueeze(-1), H_j.T)
        accum = accum + delta
        res = res - delta
    return KVKashinEncoding(
        frame_bits=torch.stack(bits_list, dim=0).contiguous(),
        frame_scales=torch.stack(scales_list, dim=0).contiguous(),
        head_dim=D,
        seed=int(seed),
        j_frames=n_frames,
    )


def decode_kv_kashin_2b(
    encoded: KVKashinEncoding,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reconstruct ``(T, H, D)`` keys from a codebook-free :class:`KVKashinEncoding`."""
    dev = encoded.frame_bits.device
    J, T, H, _ = encoded.frame_bits.shape
    D = encoded.head_dim
    out = torch.zeros((T, H, D), device=dev, dtype=torch.float32)
    for j in range(J):
        H_j = build_rotation(D, seed=encoded.seed + 997 * j, device=dev)
        sgn = _unpack_sign_bits_pm1(encoded.frame_bits[j], D)
        sc = encoded.frame_scales[j].float().unsqueeze(-1)
        out = out + torch.matmul(sgn * sc, H_j.T)
    return out.to(out_dtype)


@dataclass
class DynamicOutlierSinkEntry:
    """Sparse exact FP8/BF16 promoted tokens for a single page (per-page 16-bit bitmask)."""

    bitmask: int            # 16-bit mask of promoted offsets within the page (for P<=16; int mask for P<=64)
    offsets: List[int]      # sorted promoted token offsets within the page
    k_exact: torch.Tensor   # (M, H, D) bf16 or scaled fp8
    v_exact: torch.Tensor   # (M, H, D) bf16 or scaled fp8
    dtype_name: str = "bf16"
    k_scale: Optional[torch.Tensor] = None  # (M, H, 1) float32 scale when store_dtype=="fp8"
    v_scale: Optional[torch.Tensor] = None  # (M, H, 1) float32 scale when store_dtype=="fp8"

    @property
    def nbytes(self) -> int:
        extra = 0
        if self.k_scale is not None:
            extra += int(self.k_scale.numel() * self.k_scale.element_size())
        if self.v_scale is not None:
            extra += int(self.v_scale.numel() * self.v_scale.element_size())
        return (
            2
            + int(self.k_exact.numel() * self.k_exact.element_size())
            + int(self.v_exact.numel() * self.v_exact.element_size())
            + extra
        )


class DynamicOutlierSinkSideband:
    """ManifoldKV v5 Dynamic Mid-Sequence Outlier & Delimiter Sink Sideband.

    Beyond fixed tokens ``0..3``, promotes mid-sequence high-norm outlier tokens
    (``max_h(||k_{t,h}|| / median_h(||k||)) > norm_mult``, default ``3.5x``) and
    structural delimiter tokens (e.g. ``<|im_start|>``, ``</think>``, tool tags)
    per page into an exact BF16 or dynamically-scaled FP8 sparse sideband indexed
    by a per-page 16-bit promotion bitmask.
    """

    def __init__(
        self,
        *,
        norm_mult: float = 3.5,
        delimiter_token_ids: Optional[Sequence[int]] = None,
        store_dtype: str = "bf16",
        max_promoted_per_page: int = 4,
    ) -> None:
        self.norm_mult = float(norm_mult)
        self.delimiter_token_ids = frozenset(int(t) for t in (delimiter_token_ids or ()))
        self.store_dtype = store_dtype.strip().lower()
        if self.store_dtype not in ("bf16", "fp8"):
            raise ValueError(f"unsupported store_dtype {store_dtype!r}; expected 'bf16' or 'fp8'")
        self.max_promoted_per_page = max(1, int(max_promoted_per_page))
        self._entries: Dict[int, DynamicOutlierSinkEntry] = {}

    def _cast_store(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        xf = torch.nan_to_num(x.detach().float(), nan=0.0, posinf=1e30, neginf=-1e30)
        fp8_dt, fp8_max = platform_fp8_dtype(xf.device)
        if self.store_dtype == "fp8" and fp8_dt != torch.uint8:
            # Per-token/per-head dynamic FP8 scale so outliers > fp8_max never clip!
            amax = xf.abs().amax(dim=-1, keepdim=True)
            scale = (amax / fp8_max).clamp_min(1e-30)
            q_fp8 = (xf / scale).clamp(-fp8_max, fp8_max).to(fp8_dt).contiguous()
            return q_fp8, scale.contiguous()
        return xf.clamp(-65504.0, 65504.0).to(torch.bfloat16).contiguous(), None

    def promote_page(
        self,
        page_id: int,
        k_page: torch.Tensor,
        v_page: torch.Tensor,
        *,
        token_ids: Optional[Sequence[int]] = None,
        page_start_pos: int = 0,
    ) -> int:
        """Scan a page ``(P, H, D)`` and store promoted outlier/delimiter tokens. Returns bitmask."""
        P = int(k_page.shape[0])
        if P <= 0:
            return 0
        # Per-head norms (P, H); exclude sinks 0..3 when computing median so sinks never skew threshold
        norms_ph = torch.linalg.vector_norm(
            torch.nan_to_num(k_page.detach().float(), nan=0.0, posinf=0.0, neginf=0.0), dim=-1
        )  # (P, H)
        non_sink_offs = [off for off in range(P) if int(page_start_pos) + off >= 4]
        if non_sink_offs:
            ns_idx = torch.tensor(non_sink_offs, device=norms_ph.device, dtype=torch.int64)
            med_h = norms_ph.index_select(0, ns_idx).median(dim=0, keepdim=True).values.clamp_min(1e-6)
        else:
            med_h = norms_ph.median(dim=0, keepdim=True).values.clamp_min(1e-6)
        # Promote on per-head max ratio so a single-head 20x outlier is never diluted by H
        ratios = (norms_ph / med_h).amax(dim=-1)  # (P,)
        scored: List[Tuple[float, int]] = []
        for off in range(P):
            abs_pos = int(page_start_pos) + off
            if abs_pos < 4:
                continue  # positions 0..3 are already exact sinks
            is_delim = (
                token_ids is not None
                and off < len(token_ids)
                and int(token_ids[off]) in self.delimiter_token_ids
            )
            r_val = float(ratios[off].item())
            if is_delim:
                scored.append((float("inf"), off))
            elif r_val > self.norm_mult:
                scored.append((r_val, off))
        if not scored:
            self._entries.pop(int(page_id), None)
            return 0
        scored.sort(key=lambda x: (-x[0], x[1]))
        chosen = sorted(off for _, off in scored[: self.max_promoted_per_page])
        bitmask = 0
        for off in chosen:
            bitmask |= 1 << off
        idx_t = torch.tensor(chosen, device=k_page.device, dtype=torch.int64)
        k_q, k_sc = self._cast_store(k_page.index_select(0, idx_t))
        v_q, v_sc = self._cast_store(v_page.index_select(0, idx_t))
        self._entries[int(page_id)] = DynamicOutlierSinkEntry(
            bitmask=bitmask,
            offsets=chosen,
            k_exact=k_q,
            v_exact=v_q,
            dtype_name=self.store_dtype,
            k_scale=k_sc,
            v_scale=v_sc,
        )
        return bitmask

    def get_bitmask(self, page_id: int) -> int:
        ent = self._entries.get(int(page_id))
        return 0 if ent is None else int(ent.bitmask)

    def evict_page(self, page_id: int) -> None:
        self._entries.pop(int(page_id), None)

    def overlay_page(
        self, page_id: int, k_dequant: torch.Tensor, v_dequant: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Overlay exact promoted outlier/delimiter K/V onto a dequantized page ``(P, H, D)``."""
        ent = self._entries.get(int(page_id))
        if ent is None or not ent.offsets:
            return k_dequant, v_dequant
        k_out = k_dequant.clone()
        v_out = v_dequant.clone()
        valid_pairs = [(i, off) for i, off in enumerate(ent.offsets) if 0 <= off < k_out.shape[0]]
        if not valid_pairs:
            return k_out, v_out
        src_idx = torch.tensor([i for i, _ in valid_pairs], device=ent.k_exact.device, dtype=torch.int64)
        dst_idx = torch.tensor([off for _, off in valid_pairs], device=k_out.device, dtype=torch.int64)
        k_vals = ent.k_exact.index_select(0, src_idx).float()
        v_vals = ent.v_exact.index_select(0, src_idx).float()
        if ent.k_scale is not None:
            k_vals = k_vals * ent.k_scale.index_select(0, src_idx).float()
        if ent.v_scale is not None:
            v_vals = v_vals * ent.v_scale.index_select(0, src_idx).float()
        k_out.index_copy_(0, dst_idx, k_vals.to(device=k_out.device, dtype=k_out.dtype))
        v_out.index_copy_(0, dst_idx, v_vals.to(device=v_out.device, dtype=v_out.dtype))
        return k_out, v_out

    def physical_bytes(self) -> int:
        return sum(e.nbytes for e in self._entries.values())


@dataclass
class CompactGDNRank1Tuple:
    """``CompactGDN`` (arXiv:2612.43779) 257-float/head rank-1 rollback tuple."""

    k_t: torch.Tensor         # (..., H, D_k) float32
    v_delta: torch.Tensor     # (..., H, D_v) float32  (= beta_t * (v_t - S_{t-1}^T k_t))
    alpha_t: torch.Tensor     # (..., H, 1) float32    (decay scalar)
    snapshot: Optional[torch.Tensor] = None  # fallback exact state when |alpha_t| < eps or cond > limit
    prev_cum_inv_alpha: float = 1.0

    @property
    def floats_per_head(self) -> int:
        return int(self.k_t.shape[-1]) + int(self.v_delta.shape[-1]) + 1


class CompactGDNRollbackLog:
    """Exact O(1)-memory rank-1 GDN state rollback for speculative / tree verification.

    Forward step: ``S_t = alpha_t * S_{t-1} + outer(k_t, v_delta)`` where
    ``v_delta = beta_t * (v_t - S_{t-1}^T k_t)``.
    Reverse step: ``S_{t-1} = (S_t - outer(k_t, v_delta)) / alpha_t`` (or restores the
    fallback snapshot when ``|alpha_t| < min_alpha``, ``alpha_t`` is non-finite, or the
    cumulative inverse-decay amplification ``prod(1 / |alpha_j|)`` exceeds ``cond_limit``).
    """

    def __init__(self, *, min_alpha: float = 1e-4, cond_limit: Optional[float] = None) -> None:
        self.min_alpha = float(min_alpha)
        self._cond_limit_override = None if cond_limit is None else float(cond_limit)
        self._cum_inv_alpha: float = 1.0
        self._tuples: List[CompactGDNRank1Tuple] = []

    def __len__(self) -> int:
        return len(self._tuples)

    def step_forward(
        self,
        state: torch.Tensor,
        k_t: torch.Tensor,
        v_t: torch.Tensor,
        alpha_t: torch.Tensor,
        beta_t: torch.Tensor,
    ) -> torch.Tensor:
        """Apply one GDN update and record a 257-float/head rank-1 rollback tuple."""
        sf = state.float()
        kf = k_t.float()
        vf = v_t.float()
        af = alpha_t.float()
        bf = beta_t.float()
        # Explicit broadcast alignment for arbitrary leading batch dims (#280 P1-1)
        H_dim = sf.shape[-3]
        lead_ndim = sf.dim() - 3
        if af.shape == sf.shape[:-2]:
            af = af.unsqueeze(-1)
        elif af.dim() == 1 and af.shape[0] == H_dim:
            af = af.reshape(*([1] * lead_ndim), H_dim, 1)
        elif af.dim() == 0:
            af = af.reshape(*([1] * (sf.dim() - 1)))
        else:
            while af.dim() < sf.dim() - 1:
                af = af.unsqueeze(-1)
        if bf.shape == vf.shape[:-1]:
            bf = bf.unsqueeze(-1)
        elif bf.dim() == 1 and bf.shape[0] == H_dim:
            bf = bf.reshape(*([1] * lead_ndim), H_dim, 1)
        elif bf.dim() == 0:
            bf = bf.reshape(*([1] * vf.dim()))
        else:
            while bf.dim() < vf.dim():
                bf = bf.unsqueeze(-1)
        singular = bool(((~torch.isfinite(af)) | (af.abs() < self.min_alpha)).any().item())
        af_safe = torch.where(torch.isfinite(af), af, torch.zeros_like(af))
        bf_safe = torch.where(torch.isfinite(bf), bf, torch.zeros_like(bf))
        # Prediction S_{t-1}^T k_t -> (..., H, D_v)
        pred = torch.einsum("...hkv,...hk->...hv", sf, kf)
        v_delta = bf_safe * (vf - pred)
        outer = torch.einsum("...hk,...hv->...hkv", kf, v_delta)
        s_next = af_safe.unsqueeze(-1) * sf + outer
        cond_lim = (
            self._cond_limit_override
            if self._cond_limit_override is not None
            else (16.0 if state.dtype in (torch.bfloat16, torch.float16) else 1e3)
        )
        prev_cum = self._cum_inv_alpha
        need_snap = singular
        if not singular:
            min_abs_a = max(float(af.abs().min().item()), 1e-12)
            next_cum = prev_cum * (1.0 / min_abs_a)
            if not math.isfinite(next_cum) or next_cum > cond_lim:
                need_snap = True
                self._cum_inv_alpha = 1.0
            else:
                self._cum_inv_alpha = next_cum
        else:
            self._cum_inv_alpha = 1.0
        self._tuples.append(
            CompactGDNRank1Tuple(
                k_t=kf.detach().clone(),
                v_delta=v_delta.detach().clone(),
                alpha_t=af.detach().clone(),
                snapshot=sf.detach().clone() if need_snap else None,
                prev_cum_inv_alpha=prev_cum,
            )
        )
        return s_next.to(state.dtype)

    def rollback(self, state: torch.Tensor, num_steps: int) -> torch.Tensor:
        """Roll back the last ``num_steps`` GDN updates in reverse order."""
        n = min(max(0, int(num_steps)), len(self._tuples))
        sf = state.float()
        for _ in range(n):
            tup = self._tuples.pop()
            self._cum_inv_alpha = tup.prev_cum_inv_alpha
            if tup.snapshot is not None:
                sf = tup.snapshot.to(device=sf.device, dtype=torch.float32).clone()
            else:
                outer = torch.einsum("...hk,...hv->...hkv", tup.k_t.to(sf.device), tup.v_delta.to(sf.device))
                sf = (sf - outer) / tup.alpha_t.to(sf.device).unsqueeze(-1)
        return sf.to(state.dtype)

    def clear(self) -> None:
        self._tuples.clear()
        self._cum_inv_alpha = 1.0
