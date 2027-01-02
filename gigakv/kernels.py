"""ManifoldKV **v2** portable Triton decode kernels + pure-PyTorch reference paths.

This module ports the *existing* portable Triton v2 ManifoldKV decode from
``mkv_superopt/vllm_pr_portable_v2.py`` (plus the 4+1-bit-sliced 5-bit unpack from
``baselines/vllm_pr/{format,triton_decode}.py``) into a clean, importable library
module.  Nothing here is a new kernel design: no PTX, no ``mma``/``wgmma``, no
``cp.async`` and no SMEM micro-optimisation.  The three portable mechanisms that were
measured on the RTX 3060 are kept verbatim:

1. **Exact-GQA zero-padding** -- one program owns ``GPB`` query heads of a single KV
   head and reduces with register-wide ``tl.sum`` over the head dimension, so no
   ``BLOCK_M=16`` ``tl.dot`` dead rows are ever paid for;
2. **Zero-LUT algebraic 2-bit Lloyd-Max reconstruction** (``_deq_2b_alg_f32``);
3. **Pre-scaled Q * (scale * log2 e)** with native ``tl.math.exp2`` split-K
   FlashDecoding, a 2D-vectorised split combine and a fused ``out_rot @ R_v.T``
   unrotation.

What *is* new is only generality: the record geometry (``k_bits``/``v_bits``/
``head_dim``/``sub_blk``) and the GQA group size are compile-time parameters, so the
same kernel serves ``manifold_2b2b``, ``manifold_4b2b`` (asymmetric K/V),
``manifold_4b4b`` and the 5-bit presets.

v2 wire format (one planar ``(phys_sub, kv_head)`` record)
----------------------------------------------------------
Byte offsets, in order -- ``sub_blk`` = 64 tokens per sub-block, ``D`` = head_dim::

    k_codes   sub_blk * D * k_bits // 8 B   contiguous [sub_blk, D*k_bits/8]
    v_codes   sub_blk * D * v_bits // 8 B   contiguous [sub_blk, D*v_bits/8]
    k_sc      sub_blk * 2 B  uint16: bit 15 = 0-byte DC gate g_t^K, bits 0..14 = +FP16 scale
    v_sc      sub_blk * 2 B  uint16: bit 15 = 0-byte DC gate g_t^V, bits 0..14 = +FP16 scale
    k_mu      2 * D B        FP16 rotated sub-block DC mean  mu_{b,rot}^K
    v_mu      2 * D B        FP16 rotated sub-block DC mean  mu_{b,rot}^V

so ``manifold_4b2b`` costs ``64 + 32 + 2 + 2 + 8 = 108`` bytes per head per token at
``D=128`` (3.375 bpw, 4.7407x vs 512 B BF16) -- that asymmetry is the point of the
kernel parameterisation here: the K lane reads 4-bit codes, the V lane reads 2-bit
codes, and both share the same FP16-DC + bit-15-gate unpack.

Code bit-packing
----------------
``k_bits``/``v_bits`` in ``{1, 2, 4}`` are byte-aligned (``8 // bits`` codes per byte,
LSB first) and are bit-identical to the upstream ``pack_bits`` helpers.  Other widths
(``3``, ``5``, ``6``, ``7``) use one of two layouts:

* ``"bitstream"`` -- a contiguous little-endian bit stream along the head dimension,
  ``d`` occupying bits ``[d*bits, (d+1)*bits)`` of the token row; no wasted bits.
* ``"sliced5"`` -- the **shipped** 5-bit layout: ``D/2`` bytes of 4-bit magnitudes
  followed by ``D/8`` bytes of sign bits (the ``4+1`` bit-sliced form of
  ``format.pack_bits(codes, 5)``), decoded as ``code = 15 - mag`` when the sign bit is
  set else ``16 + mag`` so that it indexes the symmetric 32-entry Lloyd-Max table
  directly.

``pack_mode="auto"`` (the default) picks ``"sliced5"`` for 5-bit -- the shipped
layout of ``reference.py``, ``baselines/vllm_pr/format.py`` and
``manifold_kv.layout.pack_indices`` -- and ``"bitstream"`` otherwise, which is
byte-identical to ``layout.pack_indices`` for 1..4 bits.  ``tests/test_triton_parity.py``
cross-checks both against ``layout.pack_indices`` whenever that module is importable,
and ``record_layout`` raises if ``layout.subblock_layout`` ever reports different
offsets, so this module cannot drift from the format authority.

The Lloyd-Max table is FP32 by default (``codec.lloyd_max_codebook`` is FP32), which
makes the LUT path exactly equal to the zero-LUT algebraic 2-bit path; pass
``dtype=torch.float16`` for the upstream prototype's half-precision table.

Everything degrades gracefully: with no GPU and no Triton the module imports fine,
``HAVE_TRITON`` is ``False`` and every kernel entry point falls back to the
pure-PyTorch reference in this file.
"""
from __future__ import annotations

import contextlib
import math
import os
import threading
import types
import weakref
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch

try:  # pragma: no cover - exercised by the import-without-triton test
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except Exception:  # ImportError, or a triton build that cannot find a driver
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAVE_TRITON = False

# The v2 format authority lives in ``manifold_kv.layout`` / ``manifold_kv.codec``
# (owned by another worker).  Import them when present so codebooks, scale/gate
# packing and the record layout have exactly one definition, but never require them:
# this module must import and fall back cleanly on its own.
try:  # pragma: no cover - depends on sibling modules existing
    from . import codec as _codec
except Exception:  # pragma: no cover
    _codec = None  # type: ignore[assignment]
try:  # pragma: no cover
    from . import layout as _layout
except Exception:  # pragma: no cover
    _layout = None  # type: ignore[assignment]
try:  # pragma: no cover
    from . import lattice as _lattice
except Exception:  # pragma: no cover
    _lattice = None  # type: ignore[assignment]

LOG2E = 1.4426950408889634

#: Bytes of one FP16 per-token scale (the sign bit doubles as the DC gate).
SCALE_BYTES = 2
#: Bytes of one FP16 per-head DC mean element.
MU_BYTES = 2
#: Number of unpack lanes the decode kernel splits the head dimension into.  Fixed at
#: 4 so that K and V share one accumulator geometry regardless of bit width.
LANES = 4

__all__ = [
    "HAVE_TRITON",
    "LOG2E",
    "LANES",
    "RecordSpec",
    "record_layout",
    "unpack_scale_gate_torch",
    "default_codebook",
    "unpack_codes_torch",
    "unpack_subblock_codes_torch",
    "dequant_subblocks_torch",
    "decode_manifold_v2",
    "decode_manifold_v2_torch",
    "decode_manifold_dual_band",
    "decode_manifold_dual_band_torch",
    "decode_manifold_causal_anchor",
    "decode_manifold_causal_anchor_torch",
    "scatter_exact_tokens",
    "scatter_exact_tokens_torch",
    "apply_rope_single_head",
    "decode_manifold_torch",
    "triton_unpack_2bit",
    "triton_unpack_5bit",
]

# --------------------------------------------------------------------------------------
# Record geometry
# --------------------------------------------------------------------------------------


def _default_pack_mode(bits: int) -> str:
    return "sliced5" if bits == 5 else "bitstream"


@dataclass(frozen=True)
class RecordSpec:
    """Compile-time geometry of a v2 sub-block record.

    A record is one planar ``(phys_sub, kv_head)`` slab: ``sub_blk`` tokens of packed
    K codes, packed V codes, ``uint16`` scale+gate words each, then the two FP16
    per-head DC means.  ``block_size`` is the vLLM paged block size (tokens per
    physical block); ``sub_blk`` must divide it.
    """

    head_dim: int = 128
    k_bits: int = 2
    v_bits: int = 2
    sub_blk: int = 64
    block_size: int = 64
    k_pack: str = "auto"
    v_pack: str = "auto"
    k_use_s4d: bool = False
    v_use_s4d: bool = False

    # -- derived geometry -------------------------------------------------------------
    @property
    def k_row_bytes(self) -> int:
        return self.head_dim * self.k_bits // 8

    @property
    def v_row_bytes(self) -> int:
        return self.head_dim * self.v_bits // 8

    @property
    def n_sub(self) -> int:
        if self.block_size % self.sub_blk:
            raise ValueError(
                f"sub_blk={self.sub_blk} must divide block_size={self.block_size}"
            )
        return self.block_size // self.sub_blk

    @property
    def k_mode(self) -> str:
        return _default_pack_mode(self.k_bits) if self.k_pack == "auto" else self.k_pack

    @property
    def v_mode(self) -> str:
        return _default_pack_mode(self.v_bits) if self.v_pack == "auto" else self.v_pack

    @property
    def record_bytes(self) -> int:
        """Bytes of one ``(phys_sub, kv_head)`` record (codes + scales + DC means)."""
        return (
            self.sub_blk * self.k_row_bytes
            + self.sub_blk * self.v_row_bytes
            + 2 * self.sub_blk * SCALE_BYTES
            + 2 * self.head_dim * MU_BYTES
        )

    @property
    def bytes_per_head_per_token(self) -> float:
        """Amortised record cost of one token of one head."""
        return self.record_bytes / self.sub_blk

    # -- construction -----------------------------------------------------------------
    def validate(self) -> "RecordSpec":
        D = self.head_dim
        if D <= 0:
            raise ValueError(f"head_dim must be > 0, got {D}")
        if D % 8:
            raise ValueError(f"head_dim must be a multiple of 8, got {D}")
        if D % LANES:
            raise ValueError(f"head_dim must be a multiple of {LANES}, got {D}")
        if D & (D - 1):
            raise ValueError(
                f"head_dim must be a power of two (tl.arange over D/{LANES} lanes), got {D}"
            )
        for bits, pack in ((self.k_bits, self.k_pack), (self.v_bits, self.v_pack)):
            if not 1 <= bits <= 8:
                raise ValueError(f"bit width must be in 1..8, got {bits}")
            if pack not in ("auto", "bitstream", "sliced5"):
                raise ValueError(f"unknown pack mode {pack!r}")
            if pack == "sliced5" and bits != 5:
                raise ValueError(f"pack mode 'sliced5' is 5-bit only, got bits={bits}")
        if self.k_use_s4d and self.k_bits != 2:
            raise ValueError(f"k_use_s4d requires k_bits=2, got {self.k_bits}")
        if self.v_use_s4d and self.v_bits != 2:
            raise ValueError(f"v_use_s4d requires v_bits=2, got {self.v_bits}")
        if self.sub_blk <= 0 or self.sub_blk % 8:
            raise ValueError(f"sub_blk must be a positive multiple of 8, got {self.sub_blk}")
        if self.block_size <= 0 or (self.block_size % self.sub_blk) != 0:
            raise ValueError(
                f"block_size={self.block_size} must be a positive multiple of sub_blk={self.sub_blk}"
            )
        return self

    @classmethod
    def from_config(cls, cfg: object = None, **overrides) -> "RecordSpec":
        """Build a spec from a preset/ManifoldKVConfig object (duck-typed) or defaults.

        ``cfg`` may be a :class:`RecordSpec`, a ``manifold_kv.layout.ManifoldKVConfig``
        (anything exposing ``k_bits``/``v_bits`` and optionally ``head_dim``,
        ``block_size``/``sub_blk``), or a preset name such as ``"manifold_4b2b"`` or
        ``"manifold_4b_s4d2b"``.
        """
        if isinstance(cfg, RecordSpec):
            base: Dict[str, object] = {
                f: getattr(cfg, f)
                for f in (
                    "head_dim", "k_bits", "v_bits", "sub_blk", "block_size",
                    "k_pack", "v_pack", "k_use_s4d", "v_use_s4d",
                )
            }
        elif isinstance(cfg, str):
            base = cls._preset_kwargs(cfg)
        elif cfg is None:
            base = {}
        else:
            base = {}
            for name, attr in (
                ("k_bits", "k_bits"),
                ("v_bits", "v_bits"),
                ("head_dim", "head_dim"),
                ("sub_blk", "sub_blk"),
                ("sub_blk", "sub_block"),  # manifold_kv.layout.ManifoldKVConfig
                ("block_size", "block_size"),
                ("k_use_s4d", "k_use_s4d"),
                ("v_use_s4d", "v_use_s4d"),
            ):
                if hasattr(cfg, attr) and name not in base:
                    base[name] = getattr(cfg, attr)
            if "block_size" in base and "sub_blk" not in base:
                base["sub_blk"] = min(64, int(base["block_size"]))
            for name in ("k_pack", "v_pack"):
                if hasattr(cfg, name):
                    base[name] = getattr(cfg, name)
            if not base:
                raise TypeError(
                    "RecordSpec.from_config() needs a RecordSpec, a preset name or a "
                    f"config exposing k_bits/v_bits; got {type(cfg).__name__}"
                )
        base.update({k: v for k, v in overrides.items() if v is not None})
        if (
            overrides.get("block_size") is not None
            and overrides.get("sub_blk") is None
            and int(base["block_size"]) > 0
            and int(base["block_size"]) < int(base.get("sub_blk", 64))
        ):
            base["sub_blk"] = int(base["block_size"])
        return cls(**base).validate()  # type: ignore[arg-type]

    @staticmethod
    def _preset_kwargs(name: str) -> Dict[str, object]:
        """Parse ``giga_*`` / ``manifold_*`` (and ``gkv_``/``mkv_`` aliases) preset names."""
        if _layout is not None and hasattr(_layout, "normalize_preset_name"):
            raw = _layout.normalize_preset_name(name)
        else:
            raw = name.strip().lower().replace("-", "_")
            for alias, canon in (
                ("manifold_kv_", "manifold_"),
                ("manifoldkv_", "manifold_"),
                ("giga_kv_", "giga_"),
                ("gigakv_", "giga_"),
                ("gkv_", "giga_"),
                ("mkv_", "manifold_"),
            ):
                if raw.startswith(alias) and not raw.startswith(canon):
                    raw = canon + raw[len(alias) :]
                    break
            if raw == "manifold_5b5b":
                raw = "manifold_5b5b_fp16"
            elif raw == "giga_5b4b":
                raw = "giga_5b4b_fp16"
            elif raw == "manifold_5b4b":
                raw = "manifold_5b4b_fp16"
        if _layout is not None:
            presets = getattr(_layout, "PRESETS", None)
            if isinstance(presets, dict) and raw in presets:
                cfg = presets[raw]
                return {
                    "k_bits": int(cfg.k_bits),
                    "v_bits": int(cfg.v_bits),
                    "head_dim": int(cfg.head_dim),
                    "sub_blk": int(cfg.sub_block),
                    "k_use_s4d": bool(cfg.k_use_s4d),
                    "v_use_s4d": bool(cfg.v_use_s4d),
                }
        key = raw
        for prefix in ("giga_", "manifold_"):
            if key.startswith(prefix):
                key = key[len(prefix) :]
                break
        if key == "s4d_2b2b":
            return {"k_bits": 2, "v_bits": 2, "k_use_s4d": True, "v_use_s4d": True}
        if key == "4b_s4d2b":
            return {"k_bits": 4, "v_bits": 2, "k_use_s4d": False, "v_use_s4d": True}
        parts = key.split("_")
        if len(parts) > 2 or (len(parts) == 2 and parts[1] not in ("fp16", "fp8")):
            raise ValueError(f"cannot parse preset name {name!r}")
        core = parts[0]
        if not core.endswith("b") or core.count("b") != 2:
            raise ValueError(f"cannot parse preset name {name!r}")
        k_str, v_str = core[:-1].split("b", 1)
        if not (k_str.isdigit() and v_str.isdigit()):
            raise ValueError(f"cannot parse preset name {name!r}")
        return {"k_bits": int(k_str), "v_bits": int(v_str)}


def _local_layout(spec: RecordSpec) -> Dict[str, Tuple[int, int]]:
    """Compute the ``{field: (start, end)}`` offsets without any cross-check."""
    o = 0
    out: Dict[str, Tuple[int, int]] = {}
    sizes = (
        ("k_codes", spec.sub_blk * spec.k_row_bytes),
        ("v_codes", spec.sub_blk * spec.v_row_bytes),
        ("k_sc", spec.sub_blk * SCALE_BYTES),
        ("v_sc", spec.sub_blk * SCALE_BYTES),
        ("k_mu", spec.head_dim * MU_BYTES),
        ("v_mu", spec.head_dim * MU_BYTES),
    )
    for name, size in sizes:
        out[name] = (o, o + size)
        o += size
    return out


def record_layout(spec: RecordSpec) -> Dict[str, Tuple[int, int]]:
    """``{field: (start, end)}`` byte offsets inside one planar v2 record.

    Mirrors ``format.subblock_layout`` exactly; when ``manifold_kv.layout`` exposes its
    own ``subblock_layout`` the two are cross-checked so the package can never drift
    from the format authority.
    """
    spec.validate()
    out = _local_layout(spec)
    note = _crosscheck_layout(spec, out)
    if note is not None:
        raise ValueError(f"ManifoldKV record layout drift: {note}")
    return out


def _crosscheck_layout(spec: RecordSpec, ours: Optional[Dict[str, Tuple[int, int]]] = None) -> Optional[str]:
    """Return a human-readable mismatch note if ``manifold_kv.layout`` disagrees, else None.

    Keeps this module and the format authority (``layout.subblock_layout``) from
    drifting apart without importing it as a hard dependency.
    """
    mod = _layout
    fn = getattr(mod, "subblock_layout", None) if mod is not None else None
    if fn is None:
        return None
    if ours is None:
        ours = {k: v for k, v in _local_layout(spec).items()}
    else:
        ours = dict(ours)
    for call in (
        lambda: fn(
            spec.head_dim,
            types.SimpleNamespace(
                k_bits=spec.k_bits,
                v_bits=spec.v_bits,
                scale_bytes=SCALE_BYTES,
                mu_bytes=MU_BYTES,
            ),
            sub_blk=spec.sub_blk,
        ),
        lambda: fn(spec.head_dim, k_bits=spec.k_bits, v_bits=spec.v_bits, sub_blk=spec.sub_blk),
        lambda: fn(spec),
    ):
        try:
            theirs = call()
        except TypeError:
            continue
        theirs_clean = {k: v for k, v in dict(theirs).items() if k != "total"}
        if theirs_clean != ours:
            return f"layout mismatch: manifest={ours} authority={theirs_clean}"
        return None
    return None


# --------------------------------------------------------------------------------------
# Codebooks, scale+gate words (pure PyTorch)
# --------------------------------------------------------------------------------------

#: Exact symmetric N(0, 1) Lloyd-Max centroids, identical to the format authority.
_FALLBACK_CENTROIDS: Dict[int, Tuple[float, ...]] = {
    2: (-1.5104176, -0.4527800, 0.4527800, 1.5104176),
    4: (
        -2.7325926, -2.0690169, -1.6180494, -1.2561598,
        -0.9423438, -0.6567580, -0.3880492, -0.1283978,
        0.1283978, 0.3880492, 0.6567580, 0.9423438,
        1.2561598, 1.6180494, 2.0690169, 2.7325926,
    ),
    5: (
        -3.2607325, -2.6911196, -2.3177394, -2.0287284, -1.7872332, -1.5762281,
        -1.3863403, -1.2118044, -1.0487833, -0.8945651, -0.7471357, -0.6049336,
        -0.4666995, -0.3313783, -0.1980518, -0.0658897,
        0.0658897, 0.1980518, 0.3313783, 0.4666995, 0.6049336, 0.7471357,
        0.8945651, 1.0487833, 1.2118044, 1.3863403, 1.5762281, 1.7872332,
        2.0287284, 2.3177394, 2.6911196, 3.2607325,
    ),
}


def lloyd_max_centroids(bits: int) -> Tuple[float, ...]:
    """Centroids for ``bits`` (2/4/5 shipped) as an ascending symmetric tuple."""
    if bits in _FALLBACK_CENTROIDS:
        return _FALLBACK_CENTROIDS[bits]
    # 3-bit (and any other width) has no shipped table; use optimal Gaussian
    # Lloyd-Max by fixed-point iteration so the codec's table can replace it.
    return _gaussian_lloyd_max(bits)


def _gaussian_lloyd_max(bits: int, iters: int = 200) -> Tuple[float, ...]:
    """Unit-Gaussian Lloyd-Max centroids by fixed-point iteration (fallback only)."""
    n = 1 << bits
    pdf = lambda x: math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)  # noqa: E731
    cdf = lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))  # noqa: E731
    c = [(-4.0 + 8.0 * (i + 0.5) / n) for i in range(n)]
    for _ in range(iters):
        thr = [0.5 * (c[i] + c[i + 1]) for i in range(n - 1)]
        edges = [-math.inf] + thr + [math.inf]
        new = list(c)
        for i in range(n):
            a, b = edges[i], edges[i + 1]
            denom = cdf(b) - cdf(a)
            num = pdf(a) - pdf(b)
            new[i] = num / denom if denom > 1e-12 else 0.5 * (a + b)
        if max(abs(x - y) for x, y in zip(new, c)) < 1e-12:
            c = new
            break
        c = new
    return tuple(c)


def default_codebook(
    bits: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    *,
    codebook: str = "lm",
) -> torch.Tensor:
    """Lloyd-Max/DP lookup table ``[2**bits]`` for the v2 decode kernels.

    Prefers ``manifold_kv.codec.lloyd_max_codebook`` so the package has a single
    source of truth for the centroids, and defaults to **float32** canonical ``'lm'``
    (pass ``codebook='dp_e4m3'`` or ``codebook='vllm'`` to match DP2/DP4/DP5 wire
    buffers produced by ``vllm_ops.manifold_store``).
    """
    getter = getattr(_codec, "lloyd_max_codebook", None) if _codec is not None else None
    if callable(getter):
        try:
            cb = getter(bits, torch.device(device), codebook=codebook)
        except TypeError:
            try:
                cb = getter(bits, torch.device(device))
            except TypeError:
                cb = getter(bits)
        if cb is not None:
            cb = cb[0] if isinstance(cb, (tuple, list)) else cb
            return cb.to(device=device, dtype=dtype).contiguous().reshape(-1)
    table = getattr(_codec, "LLOYD_MAX_CENTROIDS", None) if _codec is not None else None
    if isinstance(table, dict) and bits in table:
        return torch.tensor(table[bits], device=device, dtype=dtype).contiguous()
    return torch.tensor(lloyd_max_centroids(bits), device=device, dtype=dtype).contiguous()


def unpack_scale_gate_torch(u16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """``uint16`` scale+gate word -> ``(positive FP32 scale, 0/1 gate)``.

    Bit 15 carries the 0-byte DC gate ``g_t``; bits 0..14 are the positive FP16
    magnitude of the per-token scale.
    """
    u = u16.to(torch.int32)
    gate = ((u >> 15) & 1).to(torch.float32)
    scale = (u & 0x7FFF).to(torch.int16).contiguous().view(torch.float16).to(torch.float32)
    return scale, gate


def pack_scale_gate_torch(scale: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`unpack_scale_gate_torch` (test/round-trip helper)."""
    mag = (
        torch.nan_to_num(scale.float().abs(), nan=0.0, posinf=65504.0, neginf=0.0)
        .clamp(0.0, 65504.0)
        .to(torch.float16)
        .contiguous()
        .view(torch.int16)
        .to(torch.int32)
    )
    packed = (mag & 0x7FFF) | ((gate.to(torch.int32) & 1) << 15)
    return packed.to(torch.int16).contiguous().view(torch.uint16)


# --------------------------------------------------------------------------------------
# Pure-PyTorch unpack / dequant reference
# --------------------------------------------------------------------------------------


def _resolve_mode(bits: int, mode: str) -> str:
    mode = _default_pack_mode(bits) if mode in (None, "auto") else mode
    if mode not in ("bitstream", "sliced5"):
        raise ValueError(f"unknown pack mode {mode!r}")
    if mode == "sliced5" and bits != 5:
        raise ValueError(f"pack mode 'sliced5' is 5-bit only, got bits={bits}")
    return mode


def unpack_codes_torch(
    packed: torch.Tensor, bits: int, head_dim: int, pack_mode: str = "auto"
) -> torch.Tensor:
    """Unpack ``[..., head_dim * bits // 8]`` uint8 rows into ``[..., head_dim]`` codes.

    Pure PyTorch reference for the bit extraction the decode kernel performs; see the
    module docstring for the two supported layouts.
    """
    mode = _resolve_mode(bits, pack_mode)
    row_bytes = head_dim * bits // 8
    p = packed if packed.dtype == torch.uint8 else packed.to(torch.uint8)
    p = p.contiguous()
    if p.shape[-1] != row_bytes:
        raise ValueError(f"expected {row_bytes} packed bytes per row, got {p.shape[-1]}")
    d = torch.arange(head_dim, device=p.device, dtype=torch.int64)
    if mode == "sliced5":
        half = head_dim // 2
        mag4 = p[..., :half]
        sgn1 = p[..., half : half + head_dim // 8]
        mag = (mag4[..., d // 2].to(torch.int32) >> ((d % 2) * 4)) & 0xF
        sign = (sgn1[..., d // 8].to(torch.int32) >> (d % 8)) & 1
        return torch.where(sign != 0, 15 - mag, 16 + mag).to(torch.int64)
    bit = d * bits
    byte = bit // 8
    shift = bit % 8
    lo = p[..., byte].to(torch.int32)
    hi = p[..., torch.clamp_max(byte + 1, row_bytes - 1)].to(torch.int32)
    code = ((lo | (hi << 8)) >> shift) & ((1 << bits) - 1)
    return code.to(torch.int64)


def _slice_bytes(block: torch.Tensor, span: Tuple[int, int], shape: Sequence[int]) -> torch.Tensor:
    """Contiguous ``[start:end)`` byte slice of the last axis, reshaped."""
    out = block[..., span[0] : span[1]].contiguous()
    return out.reshape(*shape)


def unpack_subblock_codes_torch(
    kv_sub: torch.Tensor, spec: RecordSpec
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split v2 records into ``(k_codes, v_codes, k_scale, k_gate, v_scale, v_gate)``.

    ``kv_sub`` is ``[..., n_heads, record_bytes]`` uint8.  Returned code tensors are
    ``[..., n_heads, sub_blk, head_dim]`` ``int64``; scales/gates are
    ``[..., n_heads, sub_blk]``.
    """
    spec = spec.validate()
    kv_sub = kv_sub.contiguous()
    if kv_sub.dtype != torch.uint8:
        kv_sub = kv_sub.view(torch.uint8) if kv_sub.element_size() == 1 else kv_sub.to(torch.uint8)
    if kv_sub.shape[-1] != spec.record_bytes:
        raise ValueError(
            f"record must be {spec.record_bytes} B for {spec}, got {kv_sub.shape[-1]}"
        )
    lead = kv_sub.shape[:-1]
    H = lead[-1] if len(lead) else 1
    off = record_layout(spec)
    k_codes = unpack_codes_torch(
        _slice_bytes(kv_sub, off["k_codes"], (*lead[:-1], H, spec.sub_blk, spec.k_row_bytes)),
        spec.k_bits,
        spec.head_dim,
        spec.k_mode,
    )
    v_codes = unpack_codes_torch(
        _slice_bytes(kv_sub, off["v_codes"], (*lead[:-1], H, spec.sub_blk, spec.v_row_bytes)),
        spec.v_bits,
        spec.head_dim,
        spec.v_mode,
    )
    k_sc, k_gate = unpack_scale_gate_torch(
        _slice_bytes(kv_sub, off["k_sc"], (*lead[:-1], H, spec.sub_blk, SCALE_BYTES)).view(torch.uint16)
        .reshape(*lead[:-1], H, spec.sub_blk)
    )
    v_sc, v_gate = unpack_scale_gate_torch(
        _slice_bytes(kv_sub, off["v_sc"], (*lead[:-1], H, spec.sub_blk, SCALE_BYTES)).view(torch.uint16)
        .reshape(*lead[:-1], H, spec.sub_blk)
    )
    return k_codes, v_codes, k_sc, k_gate, v_sc, v_gate


#: Exact fp32 centroids used by the zero-LUT algebraic 2-bit path (``_deq_2b_alg_f32``).
ALG_2B_MAG_INNER = 0.45278003
ALG_2B_MAG_OUTER = 1.51041761


def _deq_2b_alg_torch(codes: torch.Tensor) -> torch.Tensor:
    """PyTorch twin of the kernel's zero-LUT 2-bit Lloyd-Max reconstruction."""
    c = codes.to(torch.int64)
    is_inner = ((c ^ (c >> 1)) & 1) != 0
    mag = torch.where(is_inner, ALG_2B_MAG_INNER, ALG_2B_MAG_OUTER)
    return torch.where((c & 2) != 0, mag, -mag).float()


def _deq_s4d_2b_torch(raw_bytes: torch.Tensor, head_dim: int) -> torch.Tensor:
    """Decode ``[..., D//4]`` uint8 S4D-2b byte codes into ``[..., D]`` FP32 via 16-shape SWAR."""
    if _lattice is not None:
        return _lattice.s4d_decode(raw_bytes).reshape(*raw_bytes.shape[:-1], head_dim)
    raise RuntimeError("manifold_kv.lattice is required for S4D-2b decoding")


_S4D_SHAPES_CACHE: Dict[Tuple[str, Optional[int]], torch.Tensor] = {}
_DB_POWS_CACHE: Dict[Tuple[str, Optional[int]], torch.Tensor] = {}
_DB_CARRIER_POW_CACHE: Dict[
    Tuple[int, str, Optional[int], int, int, int],
    Tuple[Optional[weakref.ReferenceType], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
] = {}
_S4D_SHAPES_LOCK = threading.RLock()


def _dev_key(device: torch.device) -> Tuple[str, Optional[int]]:
    dev = torch.device(device)
    idx = (
        dev.index
        if dev.index is not None
        else (int(torch.cuda.current_device()) if dev.type == "cuda" and torch.cuda.is_available() else None)
    )
    return (dev.type, idx)


def clear_device_caches(device: Optional[torch.device] = None) -> None:
    """Clear cached GPU/CPU S4D & dual-band tables in ``gigakv.kernels``."""
    with _S4D_SHAPES_LOCK:
        if device is None:
            _S4D_SHAPES_CACHE.clear()
            _DB_POWS_CACHE.clear()
            _DB_CARRIER_POW_CACHE.clear()
        else:
            key = _dev_key(device)
            _S4D_SHAPES_CACHE.pop(key, None)
            _DB_POWS_CACHE.pop(key, None)
            for ck in [k for k in _DB_CARRIER_POW_CACHE if (k[1], k[2]) == key]:
                _DB_CARRIER_POW_CACHE.pop(ck, None)


def _reset_caches_after_fork() -> None:
    """Re-initialize RLock in child process before clearing caches to avoid fork deadlock (#337 P1-5)."""
    global _S4D_SHAPES_LOCK
    _S4D_SHAPES_LOCK = threading.RLock()
    clear_device_caches()


if hasattr(os, "register_at_fork"):
    try:
        os.register_at_fork(after_in_child=_reset_caches_after_fork)
    except Exception:
        pass


def _get_s4d_shapes_f32_u32(device: torch.device) -> torch.Tensor:
    dev = torch.device(device)
    key = _dev_key(dev)
    with _S4D_SHAPES_LOCK:
        cached = _S4D_SHAPES_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.inference_mode(False), torch.no_grad():
        if _lattice is not None:
            t = _lattice.s4d_shapes16_f32_u32(device=dev)
        else:
            t = torch.zeros((16, 4), dtype=torch.int32, device=dev)
    capturing = _is_graph_capturing(dev)
    if not capturing:
        with _S4D_SHAPES_LOCK:
            _S4D_SHAPES_CACHE[key] = t
    return t


def _get_dual_band_pows(device: torch.device) -> torch.Tensor:
    dev = torch.device(device)
    key = _dev_key(dev)
    with _S4D_SHAPES_LOCK:
        cached = _DB_POWS_CACHE.get(key)
    if cached is not None:
        return cached
    with torch.inference_mode(False), torch.no_grad():
        t = torch.tensor([1.0, 2.0, 4.0, 8.0, 16.0, 32.0], dtype=torch.float64, device=dev)
    if not _is_graph_capturing(dev):
        with _S4D_SHAPES_LOCK:
            _DB_POWS_CACHE[key] = t
    return t


def _tensor_version(t: Any) -> int:
    """Inference-mode-safe tensor version read (#464 P0)."""
    if t is None or not isinstance(t, torch.Tensor):
        return 0
    try:
        if t.is_inference():
            return -1
        return int(getattr(t, "_version", 0))
    except RuntimeError:
        return -1


def _get_dual_band_carrier_pow_tensors(
    carrier: object,
    M_fast: int,
    M_pad: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cached ``(omega_f64, cos_pow, sin_pow)`` on ``device`` (zero H2D during CG capture).

    Keyed on ``(id(carrier), dev_type, dev_idx, M_fast, M_pad, omega_ver)`` with a
    ``weakref.ref`` identity guard so reused object IDs or in-place ``omega_fast``
    mutations never return stale phase tables (#372 P1-3).
    """
    dev = torch.device(device)
    dk = _dev_key(dev)
    omega_attr = getattr(carrier, "omega_fast", None)
    omega_ver = _tensor_version(omega_attr)
    cid = id(carrier)
    ck = (cid, dk[0], dk[1], int(M_fast), int(M_pad), omega_ver)
    with _S4D_SHAPES_LOCK:
        cached = _DB_CARRIER_POW_CACHE.get(ck)
        if cached is not None:
            ref, entry = cached
            if ref is None or ref() is carrier:
                return entry
            _DB_CARRIER_POW_CACHE.pop(ck, None)
    with torch.inference_mode(False), torch.no_grad():
        get_dt = getattr(carrier, "get_device_tensors", None)
        if callable(get_dt):
            dt_res = get_dt(dev)
            omega_src = dt_res[1]
        else:
            omega_src = carrier.omega_fast.to(device=dev, dtype=torch.float64)
        omega_f64 = torch.zeros((M_pad,), dtype=torch.float64, device=dev)
        omega_f64[:M_fast] = omega_src.to(device=dev, dtype=torch.float64)
        pows = _get_dual_band_pows(dev)
        angles = pows[:, None] * omega_f64[None, :]
        cos_pow = torch.cos(angles).to(torch.float32).contiguous()
        sin_pow = torch.sin(angles).to(torch.float32).contiguous()
    out = (omega_f64, cos_pow, sin_pow)
    if not _is_graph_capturing(dev):
        def _evict(_ref, _cid=cid):
            with _S4D_SHAPES_LOCK:
                for k_old in [k for k in _DB_CARRIER_POW_CACHE if k[0] == _cid]:
                    _DB_CARRIER_POW_CACHE.pop(k_old, None)

        try:
            c_ref: Optional[weakref.ReferenceType] = weakref.ref(carrier, _evict)
        except TypeError:
            c_ref = None
        with _S4D_SHAPES_LOCK:
            # Prune stale versions for the same (cid, dev) before inserting
            for k_old in [k for k in _DB_CARRIER_POW_CACHE if k[0] == cid and k[1] == dk[0] and k[2] == dk[1] and k != ck]:
                _DB_CARRIER_POW_CACHE.pop(k_old, None)
            if len(_DB_CARRIER_POW_CACHE) > 256:
                _DB_CARRIER_POW_CACHE.clear()
            _DB_CARRIER_POW_CACHE[ck] = (c_ref, out)
    return out


def prewarm_dual_band_carrier_tensors(carrier: object, device: torch.device | str) -> None:
    """Pre-warm dual-band carrier device tensors & trig pow tables before CUDA Graph capture."""
    dev = torch.device(device)
    M_fast = int(getattr(carrier, "num_fast_pairs", 0))
    if M_fast <= 0:
        return
    M_pad = 1
    while M_pad < M_fast:
        M_pad *= 2
    get_dt = getattr(carrier, "get_device_tensors", None)
    if callable(get_dt):
        with torch.inference_mode(False), torch.no_grad():
            get_dt(dev)
    if _device_supports_fp64(dev):
        _get_dual_band_carrier_pow_tensors(carrier, M_fast, M_pad, dev)
    _get_s4d_shapes_f32_u32(dev)


def dequant_subblocks_torch(
    kv_sub: torch.Tensor,
    spec: RecordSpec,
    codebooks: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    alg_2b: bool = False,
    *,
    codebook_kind: str = "lm",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dequantise v2/v4 records to ``(k, v)`` in rotated space, ``[..., n_heads, sub_blk, D]``.

    Applies the FP16 sub-block DC mean only where the bit-15 gate is set, exactly as
    the decode kernel does, and returns FP32. Supports scalar 1..5-bit Lloyd-Max/DP
    and Signed-4D 16-shape ``S4D-2b`` (symmetric or asymmetric, e.g. ``manifold_4b_s4d2b``).
    """
    spec = spec.validate()
    cbk, cbv = codebooks if codebooks is not None else (None, None)
    device = kv_sub.device
    has_custom_cb = codebooks is not None or str(codebook_kind).strip().lower() != "lm"
    use_alg = bool(alg_2b) and not has_custom_cb
    if cbk is None:
        cbk = default_codebook(spec.k_bits, device, codebook=codebook_kind)
    if cbv is None:
        cbv = default_codebook(spec.v_bits, device, codebook=codebook_kind)
    off = record_layout(spec)
    lead = kv_sub.shape[:-1]
    H = lead[-1]
    kv8 = (
        kv_sub
        if (kv_sub.dtype == torch.uint8 and kv_sub.stride(-1) == 1)
        else kv_sub.contiguous().view(torch.uint8)
    )
    k_sc, k_gate = unpack_scale_gate_torch(
        _slice_bytes(kv8, off["k_sc"], (*lead[:-1], H, spec.sub_blk, SCALE_BYTES))
        .view(torch.uint16)
        .reshape(*lead[:-1], H, spec.sub_blk)
    )
    v_sc, v_gate = unpack_scale_gate_torch(
        _slice_bytes(kv8, off["v_sc"], (*lead[:-1], H, spec.sub_blk, SCALE_BYTES))
        .view(torch.uint16)
        .reshape(*lead[:-1], H, spec.sub_blk)
    )
    k_mu = _slice_bytes(
        kv8, off["k_mu"], (*lead[:-1], H, spec.head_dim, MU_BYTES)
    ).view(torch.float16).reshape(*lead[:-1], H, spec.head_dim).float()
    v_mu = _slice_bytes(
        kv8, off["v_mu"], (*lead[:-1], H, spec.head_dim, MU_BYTES)
    ).view(torch.float16).reshape(*lead[:-1], H, spec.head_dim).float()

    k_raw = _slice_bytes(kv8, off["k_codes"], (*lead[:-1], H, spec.sub_blk, spec.k_row_bytes))
    v_raw = _slice_bytes(kv8, off["v_codes"], (*lead[:-1], H, spec.sub_blk, spec.v_row_bytes))

    if spec.k_use_s4d:
        kv_codes = _deq_s4d_2b_torch(k_raw, spec.head_dim)
    else:
        k_codes = unpack_codes_torch(k_raw, spec.k_bits, spec.head_dim, spec.k_mode)
        kv_codes = _deq_2b_alg_torch(k_codes) if (use_alg and spec.k_bits == 2) else cbk.float()[k_codes]

    if spec.v_use_s4d:
        vv_codes = _deq_s4d_2b_torch(v_raw, spec.head_dim)
    else:
        v_codes = unpack_codes_torch(v_raw, spec.v_bits, spec.head_dim, spec.v_mode)
        vv_codes = _deq_2b_alg_torch(v_codes) if (use_alg and spec.v_bits == 2) else cbv.float()[v_codes]

    k = kv_codes * k_sc.unsqueeze(-1) + torch.where(
        k_gate.unsqueeze(-1) > 0.0, k_mu.unsqueeze(-2), 0.0
    )
    v = vv_codes * v_sc.unsqueeze(-1) + torch.where(
        v_gate.unsqueeze(-1) > 0.0, v_mu.unsqueeze(-2), 0.0
    )
    return k, v


# --------------------------------------------------------------------------------------
# Pure-PyTorch decode reference / fallback
# --------------------------------------------------------------------------------------


def _gqa_group(Hq: int, Hkv: int) -> int:
    if Hq <= 0 or Hkv <= 0 or Hq % Hkv:
        raise ValueError(f"Hq={Hq} must be a positive multiple of Hkv={Hkv} > 0")
    return Hq // Hkv


def _subs_to_tokens(per_sub: torch.Tensor) -> torch.Tensor:
    """``[..., n_heads, sub_blk, D]`` sub-block slab -> ``[T, n_heads, D]`` tokens.

    Sub-blocks inside one physical block are token-contiguous, so the token order is
    sub-major then in-sub-block index.
    """
    Hkv, sub_blk, D = per_sub.shape[-3], per_sub.shape[-2], per_sub.shape[-1]
    x = per_sub.reshape(-1, Hkv, sub_blk, D)
    return x.permute(0, 2, 1, 3).reshape(-1, Hkv, D)


def _tokens_from_blocks(
    per_sub: torch.Tensor,
    block_table: torch.Tensor,
    seq_len: int,
    spec: RecordSpec,
    *,
    return_valid: bool = False,
):
    """Gather ``[T, H, D]`` dequantised tokens for one sequence from its block table.

    ``per_sub`` is the ``[nsub_total, n_heads, sub_blk, D]`` dequantised record slab.
    Negative or OOB physical block IDs are masked cleanly to zeros (no negative-index wrap).
    When ``return_valid=True``, also returns a ``[T]`` bool mask of tokens backed by
    in-bounds non-negative physical blocks (#400 P1-5).
    """
    Hkv, sub_blk, D = per_sub.shape[-3], per_sub.shape[-2], per_sub.shape[-1]
    if seq_len <= 0:
        empty_tok = torch.empty((0, Hkv, D), device=per_sub.device, dtype=per_sub.dtype)
        if return_valid:
            return empty_tok, torch.empty((0,), device=per_sub.device, dtype=torch.bool)
        return empty_tok
    n_blocks = (seq_len + spec.block_size - 1) // spec.block_size
    num_sub_tot = int(per_sub.shape[0])
    num_phys_blks = num_sub_tot // max(1, spec.n_sub)
    bt_avail = int(block_table.shape[0]) if block_table.dim() >= 1 else 0
    if bt_avail <= 0 or num_phys_blks <= 0:
        z_tok = torch.zeros((seq_len, Hkv, D), device=per_sub.device, dtype=per_sub.dtype)
        if return_valid:
            return z_tok, torch.zeros((seq_len,), device=per_sub.device, dtype=torch.bool)
        return z_tok
    take = min(n_blocks, bt_avail)
    phys = torch.full((n_blocks,), -1, device=per_sub.device, dtype=torch.int64)
    phys[:take] = block_table[:take].to(device=per_sub.device, dtype=torch.int64)
    valid_blk = (phys >= 0) & (phys < num_phys_blks)
    phys_safe = torch.where(valid_blk, phys, torch.zeros_like(phys))
    subs = (phys_safe[:, None] * spec.n_sub + torch.arange(spec.n_sub, device=per_sub.device)).reshape(-1)
    gathered = per_sub.index_select(0, subs)
    valid_sub = valid_blk.repeat_interleave(spec.n_sub).view(-1, 1, 1, 1)
    gathered = torch.where(valid_sub, gathered, torch.zeros_like(gathered))
    toks = _subs_to_tokens(gathered)[:seq_len]
    if return_valid:
        valid_tok = valid_blk.repeat_interleave(spec.block_size)[:seq_len]
        return toks, valid_tok
    return toks


def _normalize_bt_and_sl(
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    B: int,
    device: torch.device,
    *,
    dtype: torch.dtype = torch.int32,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Normalize ``block_table`` (allowing 1D for ``B==1``) and ``seq_lens``; validate shapes."""
    bt = block_table
    if bt.dim() == 1 and B == 1:
        bt = bt.unsqueeze(0)
    if bt.dim() != 2:
        raise ValueError(f"block_table must be 2D [B, max_blocks] (or 1D when B==1), got shape {tuple(block_table.shape)}")
    if bt.shape[0] < B:
        raise ValueError(f"block_table batch dim {bt.shape[0]} < B={B}")
    sl = seq_lens.reshape(-1)
    if sl.numel() < B:
        raise ValueError(f"seq_lens numel {sl.numel()} < B={B}")
    bt_out = bt.to(device=device, dtype=dtype).contiguous()
    sl_out = sl.to(device=device, dtype=dtype).contiguous()
    return bt_out, sl_out, int(bt_out.shape[1])


def _gpb_and_groups(g: int) -> Tuple[int, int]:
    """Choose query-heads-per-CTA ``GPB`` in ``{1,2,4,8,16}`` and ``nq_groups = ceil(g / GPB)``."""
    gpb = min(16, 1 << max(0, int(g) - 1).bit_length())
    nq_groups = (int(g) + gpb - 1) // gpb
    return gpb, nq_groups


def _choose_splits_v2(
    B: int,
    Hkv: int,
    nq_groups: int,
    n_tiles: int,
    max_len: int,
    num_splits: Optional[int],
    device: torch.device,
    *,
    Hq: Optional[int] = None,
    head_dim: int = 128,
) -> int:
    """SM-, batch-, and VRAM-aware split-K heuristic (#271 P1-3)."""
    max_ns = min(1024, 1 << max(0, int(n_tiles)).bit_length())
    if num_splits is not None:
        ns = 1
        req = max(1, int(num_splits))
        while ns < req and ns < 1024:
            ns *= 2
        return max(1, min(ns, max_ns))

    num_sms = 32
    if device.type == "cuda":
        try:
            idx = device.index if device.index is not None else int(torch.cuda.current_device())
            num_sms = max(1, int(torch.cuda.get_device_properties(idx).multi_processor_count))
        except Exception:
            num_sms = 32
    base_blocks = max(1, int(B) * int(Hkv) * int(nq_groups))
    target_blocks = max(num_sms * 2, 128)
    sm_splits = max(1, target_blocks // base_blocks)
    # Only split across K when there are enough tiles to amortize combine overhead
    tile_cap = max(1, int(n_tiles) // 2) if int(n_tiles) >= 4 else 1
    req = min(sm_splits, tile_cap)
    # Cap mid_o workspace at ~64 MiB
    eff_hq = max(1, int(Hq if Hq is not None else Hkv * nq_groups))
    bytes_per_split = max(1, int(B) * eff_hq * max(1, int(head_dim)) * 4)
    vram_cap = max(1, (64 * 1024 * 1024) // bytes_per_split)
    req = min(req, vram_cap)
    if req <= 1:
        return 1
    ns = 1
    while (ns * 2) <= req and (ns * 2) <= max_ns:
        ns *= 2
    return max(1, min(ns, max_ns))


def decode_manifold_v2_torch(
    q_rot: torch.Tensor,
    kv_sub: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    spec: Optional[RecordSpec] = None,
    *,
    codebooks: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    codebook: str = "lm",
    rv_t: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    out_dtype: Optional[torch.dtype] = torch.bfloat16,
    alg_2b: bool = False,
) -> torch.Tensor:
    """Pure-PyTorch reference for :func:`decode_manifold_v2` (no Triton, any device).

    ``q_rot`` is ``[B, Hq, D]`` (already RoPE'd and in the rotated basis, pre-scaled by
    ``1/sqrt(D)`` unless ``scale`` is given); ``kv_sub`` is
    ``[num_blocks * n_sub, Hkv, record_bytes]`` uint8, the vLLM zero-copy view of the
    paged cache.  Returns ``[B, Hq, D]`` in ``out_dtype``.
    """
    spec = RecordSpec.from_config(spec)
    if q_rot.dim() == 4:
        if q_rot.shape[1] != 1:
            raise ValueError("q_rot must be [B, Hq, D] or [B, 1, Hq, D]")
        q_rot = q_rot[:, 0]
    B, Hq, D = q_rot.shape
    if D != spec.head_dim:
        raise ValueError(f"q_rot head_dim={D} does not match spec {spec.head_dim}")
    Hkv = kv_sub.shape[-2]
    g = _gqa_group(Hq, Hkv)
    if B == 0:
        out_empty = torch.empty((0, Hq, D), device=q_rot.device, dtype=torch.float32)
        return out_empty if out_dtype is None else out_empty.to(out_dtype)
    bt, sl, _ = _normalize_bt_and_sl(block_table, seq_lens, B, q_rot.device, dtype=torch.int64)
    sc = (1.0 / math.sqrt(D)) if scale is None else float(scale)
    # The kernel has one ALG_2B switch covering both planes, so it only fires when K
    # and V are both 2-bit; mirror that here so the two paths stay comparable.
    has_custom_cb = codebooks is not None or str(codebook).strip().lower() != "lm"
    alg = bool(alg_2b) and not has_custom_cb and spec.k_bits == 2 and spec.v_bits == 2
    k_all, v_all = dequant_subblocks_torch(kv_sub, spec, codebooks, alg_2b=alg, codebook_kind=codebook)
    sub_blk = k_all.shape[-2]
    k_all = k_all.reshape(-1, Hkv, sub_blk, D)  # [nsub_total, Hkv, sub_blk, D]
    v_all = v_all.reshape(-1, Hkv, sub_blk, D)
    qf = q_rot.float().reshape(B, Hkv, g, D)
    rv_f = rv_t.to(device=q_rot.device, dtype=torch.float32) if rv_t is not None else None
    outs = []
    for b in range(B):
        L = int(sl[b].item())
        if L <= 0:
            outs.append(torch.zeros(Hq, D, device=q_rot.device, dtype=torch.float32))
            continue
        k, valid_tok = _tokens_from_blocks(k_all, bt[b], L, spec, return_valid=True)
        v = _tokens_from_blocks(v_all, bt[b], L, spec)
        if not bool(valid_tok.any().item()):
            out_rot = torch.zeros(Hq, D, device=q_rot.device, dtype=torch.float32)
        else:
            logits = torch.einsum("hgd,thd->hgt", qf[b], k) * sc  # [Hkv, g, T]
            logits = logits.masked_fill(~valid_tok.view(1, 1, -1), float("-inf"))
            p = torch.softmax(logits, dim=-1)
            out_rot = torch.einsum("hgt,thd->hgd", p, v)  # [Hkv, g, D]
            out_rot = out_rot.reshape(Hq, D)
            if rv_f is not None:
                out_rot = out_rot @ rv_f
        outs.append(out_rot)
    out = torch.stack(outs, dim=0)
    return out if out_dtype is None else out.to(out_dtype)


def apply_rope_single_head(
    k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rotary_dim: Optional[int] = None
) -> torch.Tensor:
    """Apply half-split RoPE (full or partial ``rotary_dim``) to ``k [..., T, Hkv, D]``.

    Kept from the v1 module so old call sites keep importing; v2 codes are stored
    post-RoPE, so this only applies to exact (unquantised) sinks and tail tokens.
    """
    D = k.shape[-1]
    rd = D if rotary_dim is None else rotary_dim
    if rd == 0:
        return k.float()
    kf = k.float()
    k_rot = kf[..., :rd]
    half = rd // 2
    c = cos[..., :rd].float().unsqueeze(-2)
    s = sin[..., :rd].float().unsqueeze(-2)
    rot = torch.cat((-k_rot[..., half:], k_rot[..., :half]), dim=-1)
    out_rot = k_rot * c + rot * s
    if rd < D:
        return torch.cat((out_rot, kf[..., rd:]), dim=-1)
    return out_rot


def decode_manifold_torch(
    q: torch.Tensor,
    quant_subblocks: Optional[torch.Tensor],
    exact_k: torch.Tensor,
    exact_v: torch.Tensor,
    exact_pos: Optional[torch.Tensor],
    cfg: Optional[object] = None,
    sink_k: Optional[torch.Tensor] = None,
    sink_v: Optional[torch.Tensor] = None,
    cos_table: Optional[torch.Tensor] = None,
    sin_table: Optional[torch.Tensor] = None,
    k_norm_weight: Optional[torch.Tensor] = None,
    k_norm_eps: float = 1e-6,
    scale: Optional[float] = None,
    *,
    spec: Optional[RecordSpec] = None,
    rv_t: Optional[torch.Tensor] = None,
    codebooks: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    """Single-sequence v2 reference decode: packed sub-blocks + exact sinks + exact tail.

    Keeps the v1 call shape (``q``, packed sub-blocks, exact K/V/positions, sinks) but
    reads the **v2** record layout.  ``quant_subblocks`` is ``[M, block_size, Hkv,
    record_bytes]`` uint8 (one entry per paged block); ``q`` is ``[Hq, D]`` and is
    assumed already in the rotated basis.  ``cos_table``/``sin_table`` are applied to
    the exact (unquantised) regions only -- v2 stores quantised K post-RoPE.
    ``k_norm_weight``/``k_norm_eps`` are accepted and ignored for the same reason.
    """
    del k_norm_weight, k_norm_eps  # v2 stores post-norm, post-RoPE codes
    rspec = RecordSpec.from_config(spec if spec is not None else cfg)
    qq = q.float().reshape(-1, q.shape[-1])
    Hq, D = qq.shape
    if exact_k is not None and exact_k.numel():
        Hkv = int(exact_k.shape[1])
    elif sink_k is not None and sink_k.numel():
        Hkv = int(sink_k.shape[1])
    elif quant_subblocks is not None and quant_subblocks.numel():
        Hkv = int(quant_subblocks.shape[-2])
    elif exact_k is not None and exact_k.dim() >= 2:
        Hkv = int(exact_k.shape[1])
    else:
        Hkv = Hq
    g = _gqa_group(Hq, Hkv)
    sc = (1.0 / math.sqrt(D)) if scale is None else float(scale)
    qf = qq.reshape(Hkv, g, D)

    m_i = torch.full((Hkv, g, 1), -1e30, dtype=torch.float32, device=qq.device)
    l_i = torch.zeros((Hkv, g, 1), dtype=torch.float32, device=qq.device)
    acc = torch.zeros((Hkv, g, D), dtype=torch.float32, device=qq.device)

    def _update(scores: torch.Tensor, v_mat: torch.Tensor) -> None:
        nonlocal m_i, l_i, acc
        m_new = torch.maximum(m_i, scores.max(dim=-1, keepdim=True).values)
        alpha = torch.exp(m_i - m_new)
        p = torch.exp(scores - m_new)
        l_i = l_i * alpha + p.sum(dim=-1, keepdim=True)
        acc = acc * alpha + torch.bmm(p, v_mat)
        m_i = m_new

    if sink_k is not None and sink_v is not None and sink_k.shape[0]:
        sk = sink_k.float()
        if cos_table is not None and sin_table is not None:
            ns = sk.shape[0]
            sk = apply_rope_single_head(sk, cos_table[:ns], sin_table[:ns], rotary_dim=rspec.head_dim)
        scores = torch.einsum("hgd,thd->hgt", qf, sk) * sc
        _update(scores, sink_v.float().transpose(0, 1))

    if quant_subblocks is not None and quant_subblocks.numel():
        blocks = quant_subblocks.reshape(-1, rspec.n_sub, Hkv, rspec.record_bytes)
        subs = blocks.reshape(-1, Hkv, rspec.record_bytes)
        k_q, v_q = dequant_subblocks_torch(subs, rspec, codebooks)
        k_q = _subs_to_tokens(k_q)[: quant_subblocks.shape[0] * rspec.block_size]
        v_q = _subs_to_tokens(v_q)[: quant_subblocks.shape[0] * rspec.block_size]
        _update(torch.einsum("hgd,thd->hgt", qf, k_q) * sc, v_q.transpose(0, 1))

    if exact_k is not None and exact_k.numel():
        ek = exact_k.float()
        if cos_table is not None and sin_table is not None:
            ek = apply_rope_single_head(
                ek, cos_table[exact_pos], sin_table[exact_pos], rotary_dim=rspec.head_dim
            )
        scores = torch.einsum("hgd,thd->hgt", qf, ek) * sc
        _update(scores, exact_v.float().transpose(0, 1))

    out = acc / l_i.clamp_min(1e-12)
    out = out.reshape(Hq, D)
    if rv_t is not None:
        out = out @ rv_t.to(device=out.device, dtype=torch.float32)
    return out.to(q.dtype)


# --------------------------------------------------------------------------------------
# Triton kernels
# --------------------------------------------------------------------------------------

if HAVE_TRITON:

    @triton.jit
    def _decode_scale_gate(sc_i16):
        """Unpack the FP16 scale magnitude (bits 0..14) and the 0-byte DC gate (bit 15)."""
        u16 = sc_i16.to(tl.uint16, bitcast=True)
        gate = ((u16 >> 15) & 1).to(tl.float32)
        sc = (u16 & 0x7FFF).to(tl.float16, bitcast=True).to(tl.float32)
        return sc, gate

    @triton.jit
    def _deq_2b_alg_f32(c):
        """Pure portable Triton 2-bit symmetric Lloyd-Max reconstruction (zero LUT loads)."""
        is_inner = (c ^ (c >> 1)) & 1
        mag = tl.where(is_inner != 0, 0.45278003, 1.51041761)
        return tl.where((c & 2) != 0, mag, -mag)

    @triton.jit
    def _load_codes(
        base_ptr,
        offs_t,
        valid,
        offs_c,
        LANE: tl.constexpr,
        BITS: tl.constexpr,
        ROW_BYTES: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        PACK_MODE: tl.constexpr,
        HAS_HI: tl.constexpr,
    ):
        """Read one register lane of packed codes: dims ``d = 4*offs_c + LANE``.

        ``base_ptr`` addresses byte 0 of the sub-block's code plane for the token at
        ``sub_off0``; ``offs_t`` walks the token tile.  Returns ``[TILE_T, NC]`` int32
        codes.  Layout handling matches :func:`unpack_codes_torch` exactly.
        """
        d = offs_c * 4 + LANE
        row = offs_t[:, None] * ROW_BYTES
        if PACK_MODE == 1:
            # 4+1-bit-sliced 5-bit: D/2 bytes of magnitude nibbles, then D/8 sign bytes.
            HALF_D: tl.constexpr = HEAD_DIM // 2
            mag_byte = d // 2
            mag_shift = (d % 2) * 4
            mb = tl.load(base_ptr + row + mag_byte[None, :], mask=valid[:, None], other=0).to(tl.int32)
            mag = (mb >> mag_shift[None, :]) & 0x0F
            sg_byte = HALF_D + d // 8
            sg_bit = d % 8
            sb = tl.load(base_ptr + row + sg_byte[None, :], mask=valid[:, None], other=0).to(tl.int32)
            sign = (sb >> sg_bit[None, :]) & 1
            code = tl.where(sign != 0, 15 - mag, 16 + mag)
        else:
            bit = d * BITS
            byte = bit // 8
            shift = bit % 8
            lo = tl.load(base_ptr + row + byte[None, :], mask=valid[:, None], other=0).to(tl.int32)
            if HAS_HI:
                cross = (shift + BITS) > 8
                hi = tl.load(
                    base_ptr + row + byte[None, :] + 1,
                    mask=valid[:, None] & cross[None, :],
                    other=0,
                ).to(tl.int32)
                raw = lo | (hi << 8)
            else:
                raw = lo
            code = (raw >> shift[None, :]) & ((1 << BITS) - 1)
        return code

    @triton.jit
    def _load_s4d_lane_swar_f32(
        base_ptr,
        s4d_shapes_u32_ptr,  # [16, 4] int32 bit patterns of positive FP32 shapes (256 B)
        offs_t,
        valid,
        offs_c,
        LANE: tl.constexpr,
        ROW_BYTES: tl.constexpr,
    ):
        """16-shape SWAR sign-XOR unpack for S4D-2b lane ``d = 4*offs_c + LANE`` -> FP32."""
        raw = tl.load(
            base_ptr + offs_t[:, None] * ROW_BYTES + offs_c[None, :],
            mask=valid[:, None],
            other=0,
        ).to(tl.uint32)
        shape_idx = raw & 15
        mag_u32 = tl.load(s4d_shapes_u32_ptr + shape_idx * 4 + LANE).to(tl.uint32, bitcast=True)
        sign_u32 = ((raw >> (4 + LANE)) & 1) << 31
        return (mag_u32 ^ sign_u32).to(tl.float32, bitcast=True)

    @triton.jit
    def _key_group(
        q_ptr,
        k_base,
        cbk_ptr,
        s4d_shapes_ptr,
        kmu_p,
        valid,
        blk_ok,
        offs_t,
        offs_c,
        scale_log2,
        LANE: tl.constexpr,
        BITS: tl.constexpr,
        ROW_BYTES: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        PACK_MODE: tl.constexpr,
        HAS_HI: tl.constexpr,
        ALG_2B: tl.constexpr,
        IS_S4D: tl.constexpr,
    ):
        """One lane of QK^T: returns ``(q . c, q . mu_b)`` for ``logits = dot*s_t + mu*g_t``."""
        if IS_S4D == 1:
            kv = _load_s4d_lane_swar_f32(
                k_base, s4d_shapes_ptr, offs_t, valid, offs_c, LANE, ROW_BYTES
            )
        else:
            code = _load_codes(
                k_base, offs_t, valid, offs_c, LANE, BITS, ROW_BYTES, HEAD_DIM, PACK_MODE, HAS_HI
            )
            if ALG_2B == 1:
                kv = _deq_2b_alg_f32(code)
            else:
                kv = tl.load(cbk_ptr + code).to(tl.float32)
        d = offs_c * 4 + LANE
        q = tl.load(q_ptr + d[None, :]) * scale_log2
        mu = tl.load(kmu_p + d, mask=blk_ok, other=0.0).to(tl.float32)
        part = tl.sum(q[:, None, :] * kv[None, :, :], axis=2)
        return part, tl.sum(q * mu[None, :], axis=1)

    @triton.jit
    def _value_group(
        acc,
        p,
        alpha,
        v_sc,
        v_gate,
        cbv_ptr,
        s4d_shapes_ptr,
        vm_p,
        v_base,
        valid,
        blk_ok,
        offs_t,
        offs_c,
        LANE: tl.constexpr,
        BITS: tl.constexpr,
        ROW_BYTES: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        PACK_MODE: tl.constexpr,
        HAS_HI: tl.constexpr,
        ALG_2B: tl.constexpr,
        IS_S4D: tl.constexpr,
    ):
        """One lane of the PV term: ``p * s_t^V * c + (sum p) * g_t^V * mu_b``."""
        if IS_S4D == 1:
            vv = _load_s4d_lane_swar_f32(
                v_base, s4d_shapes_ptr, offs_t, valid, offs_c, LANE, ROW_BYTES
            )
        else:
            code = _load_codes(
                v_base, offs_t, valid, offs_c, LANE, BITS, ROW_BYTES, HEAD_DIM, PACK_MODE, HAS_HI
            )
            if ALG_2B == 1:
                vv = _deq_2b_alg_f32(code)
            else:
                vv = tl.load(cbv_ptr + code).to(tl.float32)
        pv = p * v_sc[None, :]
        acc = acc * alpha[:, None] + tl.sum(pv[:, :, None] * vv[None, :, :], axis=1)
        d = offs_c * 4 + LANE
        mu = tl.load(vm_p + d, mask=blk_ok, other=0.0).to(tl.float32)
        p_gate = tl.sum(p * v_gate[None, :], axis=1)
        return acc + tl.where(p_gate[:, None] > 0.0, p_gate[:, None] * mu[None, :], 0.0)

    @triton.jit
    def _mkv_v2_decode_kernel(
        q_rot_ptr,        # (B, Hq, D) fp32, rotated basis, unscaled q
        kv_sub_ptr,       # (nsub_total, Hk, record_bytes) uint8
        block_table_ptr,  # (B, max_num_blocks) int32
        seq_lens_ptr,     # (B,) int32
        cbk_ptr,          # (2**k_bits,) fp16/fp32 Lloyd-Max table
        cbv_ptr,          # (2**v_bits,) fp16/fp32 Lloyd-Max table
        s4d_shapes_ptr,   # (16, 4) int32 bit patterns of positive FP32 S4D-2b shapes
        mid_o_ptr,        # (B, Hq, NUM_SPLITS, D) fp32
        mid_lse_ptr,      # (B, Hq, NUM_SPLITS) fp32 (log2 domain)
        scale_log2,
        stride_qb, stride_qh,
        stride_cb, stride_cs, stride_ch,
        stride_btb,
        stride_mob, stride_moh, stride_mos,
        stride_lb, stride_lh,
        num_kv_blks,
        max_bt_cols,
        num_splits,
        K_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        KMU_OFF: tl.constexpr,
        VMU_OFF: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        TILE_T: tl.constexpr,
        GPB: tl.constexpr,
        G_PER_KV: tl.constexpr,
        NQ_GROUPS: tl.constexpr,
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        K_MODE: tl.constexpr,
        V_MODE: tl.constexpr,
        K_HAS_HI: tl.constexpr,
        V_HAS_HI: tl.constexpr,
        ALG_2B: tl.constexpr,
        K_IS_S4D: tl.constexpr,
        V_IS_S4D: tl.constexpr,
        EVICT_FIRST: tl.constexpr,
    ):
        """Split-K FlashDecoding over v2 records with exact-GQA zero padding."""
        NC: tl.constexpr = HEAD_DIM // 4
        K_ROW: tl.constexpr = HEAD_DIM * K_BITS // 8
        V_ROW: tl.constexpr = HEAD_DIM * V_BITS // 8

        pid_b = tl.program_id(0).to(tl.int64)
        pid_hg = tl.program_id(1).to(tl.int64)
        pid_s = tl.program_id(2).to(tl.int64)
        pid_kv = pid_hg // NQ_GROUPS
        pid_g = pid_hg % NQ_GROUPS

        seq_len = tl.load(seq_lens_ptr + pid_b)
        n_tiles_tot = (seq_len + TILE_T - 1) // TILE_T
        tiles_per_split = (n_tiles_tot + num_splits - 1) // num_splits
        tile_lo = pid_s.to(tl.int32) * tiles_per_split
        tile_hi = tl.minimum(tile_lo + tiles_per_split, n_tiles_tot)

        offs_c = tl.arange(0, NC)
        offs_t = tl.arange(0, TILE_T)
        g_local = pid_g * GPB + tl.arange(0, GPB)
        g_mask = g_local < G_PER_KV
        q_heads = (pid_kv * G_PER_KV + tl.minimum(g_local, G_PER_KV - 1)).to(tl.int64)

        m_i = tl.full((GPB,), -1.0e30, dtype=tl.float32)
        l_i = tl.zeros((GPB,), dtype=tl.float32)
        acc0 = tl.zeros((GPB, NC), dtype=tl.float32)
        acc1 = tl.zeros((GPB, NC), dtype=tl.float32)
        acc2 = tl.zeros((GPB, NC), dtype=tl.float32)
        acc3 = tl.zeros((GPB, NC), dtype=tl.float32)

        q_base = q_rot_ptr + pid_b * stride_qb + q_heads[:, None] * stride_qh
        nkv_i64 = tl.full((), 0, tl.int64) + num_kv_blks

        for tile_idx in range(tile_lo, tile_hi):
            pos0 = tile_idx * TILE_T
            pos = pos0 + offs_t
            valid = pos < seq_len

            blk_idx = pos0 // BLOCK_SIZE
            blk_off0 = pos0 - blk_idx * BLOCK_SIZE
            sub_in_blk = (blk_off0 // SUB_BLK).to(tl.int64)
            sub_off0 = blk_off0 - (blk_off0 // SUB_BLK) * SUB_BLK
            bt_ok = (blk_idx >= 0) & (blk_idx < max_bt_cols)
            phys_blk = tl.load(
                block_table_ptr + pid_b * stride_btb + blk_idx.to(tl.int64),
                mask=bt_ok,
                other=-1,
            ).to(tl.int64)
            blk_ok = bt_ok & (phys_blk >= 0) & (phys_blk < nkv_i64)
            valid = valid & blk_ok
            phys_blk_safe = tl.where(blk_ok, phys_blk, 0)
            sub_base = kv_sub_ptr + phys_blk_safe * stride_cb + sub_in_blk * stride_cs + pid_kv * stride_ch

            if EVICT_FIRST == 1:
                ksc_ptr = tl.load(
                    (sub_base + KSC_OFF).to(tl.pointer_type(tl.int16)) + sub_off0 + offs_t,
                    mask=valid,
                    other=0,
                    eviction_policy="evict_first",
                )
                vsc_ptr = tl.load(
                    (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16)) + sub_off0 + offs_t,
                    mask=valid,
                    other=0,
                    eviction_policy="evict_first",
                )
            else:
                ksc_ptr = tl.load(
                    (sub_base + KSC_OFF).to(tl.pointer_type(tl.int16)) + sub_off0 + offs_t,
                    mask=valid,
                    other=0,
                )
                vsc_ptr = tl.load(
                    (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16)) + sub_off0 + offs_t,
                    mask=valid,
                    other=0,
                )
            k_sc, k_gate = _decode_scale_gate(ksc_ptr)
            v_sc, v_gate = _decode_scale_gate(vsc_ptr)

            k_base = sub_base + K_OFF + sub_off0 * K_ROW
            kmu_p = (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16))

            dot0, mu0 = _key_group(q_base, k_base, cbk_ptr, s4d_shapes_ptr, kmu_p, valid, blk_ok, offs_t, offs_c,
                                   scale_log2, 0, K_BITS, K_ROW, HEAD_DIM, K_MODE, K_HAS_HI, ALG_2B, K_IS_S4D)
            dot1, mu1 = _key_group(q_base, k_base, cbk_ptr, s4d_shapes_ptr, kmu_p, valid, blk_ok, offs_t, offs_c,
                                   scale_log2, 1, K_BITS, K_ROW, HEAD_DIM, K_MODE, K_HAS_HI, ALG_2B, K_IS_S4D)
            dot2, mu2 = _key_group(q_base, k_base, cbk_ptr, s4d_shapes_ptr, kmu_p, valid, blk_ok, offs_t, offs_c,
                                   scale_log2, 2, K_BITS, K_ROW, HEAD_DIM, K_MODE, K_HAS_HI, ALG_2B, K_IS_S4D)
            dot3, mu3 = _key_group(q_base, k_base, cbk_ptr, s4d_shapes_ptr, kmu_p, valid, blk_ok, offs_t, offs_c,
                                   scale_log2, 3, K_BITS, K_ROW, HEAD_DIM, K_MODE, K_HAS_HI, ALG_2B, K_IS_S4D)
            dot_z = dot0 + dot1 + dot2 + dot3
            mu_z = mu0 + mu1 + mu2 + mu3
            logits = tl.where(
                valid[None, :],
                dot_z * k_sc[None, :] + tl.where(k_gate[None, :] > 0.0, mu_z[:, None], 0.0),
                -1.0e30,
            )

            m_new = tl.maximum(m_i, tl.max(logits, axis=1))
            alpha = tl.where((m_new > -1.0e29) & (m_new < 1.0e29), tl.math.exp2(m_i - m_new), 0.0)
            p = tl.where(
                valid[None, :] & (m_new[:, None] > -1.0e29) & (m_new[:, None] < 1.0e29),
                tl.math.exp2(logits - m_new[:, None]),
                0.0,
            )
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

            v_base = sub_base + V_OFF + sub_off0 * V_ROW
            vmu_p = (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16))
            acc0 = _value_group(acc0, p, alpha, v_sc, v_gate, cbv_ptr, s4d_shapes_ptr, vmu_p, v_base, valid, blk_ok,
                                offs_t, offs_c, 0, V_BITS, V_ROW, HEAD_DIM, V_MODE, V_HAS_HI, ALG_2B, V_IS_S4D)
            acc1 = _value_group(acc1, p, alpha, v_sc, v_gate, cbv_ptr, s4d_shapes_ptr, vmu_p, v_base, valid, blk_ok,
                                offs_t, offs_c, 1, V_BITS, V_ROW, HEAD_DIM, V_MODE, V_HAS_HI, ALG_2B, V_IS_S4D)
            acc2 = _value_group(acc2, p, alpha, v_sc, v_gate, cbv_ptr, s4d_shapes_ptr, vmu_p, v_base, valid, blk_ok,
                                offs_t, offs_c, 2, V_BITS, V_ROW, HEAD_DIM, V_MODE, V_HAS_HI, ALG_2B, V_IS_S4D)
            acc3 = _value_group(acc3, p, alpha, v_sc, v_gate, cbv_ptr, s4d_shapes_ptr, vmu_p, v_base, valid, blk_ok,
                                offs_t, offs_c, 3, V_BITS, V_ROW, HEAD_DIM, V_MODE, V_HAS_HI, ALG_2B, V_IS_S4D)

        inv_l = (1.0 / tl.maximum(l_i, 1e-12))[:, None]
        mo_base = mid_o_ptr + pid_b * stride_mob + q_heads[:, None] * stride_moh + pid_s * stride_mos
        tl.store(mo_base + (offs_c * 4 + 0)[None, :], acc0 * inv_l, mask=g_mask[:, None])
        tl.store(mo_base + (offs_c * 4 + 1)[None, :], acc1 * inv_l, mask=g_mask[:, None])
        tl.store(mo_base + (offs_c * 4 + 2)[None, :], acc2 * inv_l, mask=g_mask[:, None])
        tl.store(mo_base + (offs_c * 4 + 3)[None, :], acc3 * inv_l, mask=g_mask[:, None])
        lse_addrs = mid_lse_ptr + pid_b * stride_lb + q_heads * stride_lh + pid_s
        tl.store(
            lse_addrs,
            tl.where(l_i > 0.0, m_i + tl.math.log2(tl.maximum(l_i, 1e-30)), -1.0e30),
            mask=g_mask,
        )

    @triton.jit
    def _mkv_v2_combine_unrot_kernel(
        mid_o_ptr,     # (B, Hq, NUM_SPLITS, D) fp32
        mid_lse_ptr,   # (B, Hq, NUM_SPLITS) fp32 (log2 domain)
        rv_t_ptr,      # (D, D) fp16: multiplied on the right when APPLY_RV==1
        out_ptr,       # (B, Hq, D)
        stride_mob, stride_moh, stride_mos,
        stride_lb, stride_lh,
        stride_ob, stride_oh,
        NUM_SPLITS: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        OUT_MODE: tl.constexpr,  # 0=bf16, 1=fp32, 2=fp16
        APPLY_RV: tl.constexpr,
    ):
        """Single-head 2D-vectorised split-K combine + optional fused ``out_rot @ rv_t``."""
        pid_b = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        offs_s = tl.arange(0, NUM_SPLITS).to(tl.int64)
        offs_d = tl.arange(0, HEAD_DIM).to(tl.int64)

        lse = tl.load(mid_lse_ptr + pid_b * stride_lb + pid_h * stride_lh + offs_s)
        valid_s = (lse > -1e29) & (lse < 1e29)
        m_max = tl.max(tl.where(valid_s, lse, -1e30), axis=0)
        m_ok = (m_max > -1e29) & (m_max < 1e29)
        w = tl.where(valid_s & m_ok, tl.math.exp2(lse - m_max), 0.0)
        w = w / tl.maximum(tl.sum(w, axis=0), 1e-12)

        o_all = tl.load(
            mid_o_ptr
            + pid_b * stride_mob
            + pid_h * stride_moh
            + offs_s[:, None] * stride_mos
            + offs_d[None, :]
        )
        out_rot = tl.sum(tl.where(w[:, None] > 0.0, o_all * w[:, None], 0.0), axis=0)
        if APPLY_RV == 1:
            rv_t = tl.load(rv_t_ptr + offs_d[:, None] * HEAD_DIM + offs_d[None, :]).to(tl.float32)
            out = tl.sum(out_rot[:, None] * rv_t, axis=0)
        else:
            out = out_rot
        dst = out_ptr + pid_b * stride_ob + pid_h * stride_oh + offs_d
        if OUT_MODE == 1:
            tl.store(dst, out)
        elif OUT_MODE == 2:
            tl.store(dst, tl.maximum(tl.minimum(out, 65504.0), -65504.0).to(tl.float16))
        else:
            tl.store(dst, out.to(tl.bfloat16))

    @triton.jit
    def _mkv_v2_scatter_exact_kernel(
        src_k_ptr, src_v_ptr,
        dst_k_ptr, dst_v_ptr,
        positions_ptr, batch_ptr, block_table_ptr,
        stride_sk_t, stride_sk_h,
        stride_sv_t, stride_sv_h,
        stride_dk_b, stride_dk_t, stride_dk_h,
        stride_dv_b, stride_dv_t, stride_dv_h,
        stride_btb,
        batch_size,
        max_bt_cols,
        num_blocks,
        BLOCK_SIZE: tl.constexpr,
        HEAD_DIM: tl.constexpr,
    ):
        """Scatter exact BF16 sink/window tokens into the paged KV buffer (one row each)."""
        pid_t = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        pos = tl.load(positions_ptr + pid_t)
        pid_b = tl.load(batch_ptr + pid_t).to(tl.int64)
        if pos < 0 or pid_b < 0 or pid_b >= batch_size:
            return
        blk = pos // BLOCK_SIZE
        if blk < 0 or blk >= max_bt_cols:
            return
        off = (pos - blk * BLOCK_SIZE).to(tl.int64)
        phys = tl.load(block_table_ptr + pid_b * stride_btb + blk.to(tl.int64)).to(tl.int64)
        if phys < 0 or phys >= num_blocks:
            return
        d = tl.arange(0, HEAD_DIM).to(tl.int64)
        k = tl.load(src_k_ptr + pid_t * stride_sk_t + pid_h * stride_sk_h + d)
        tl.store(dst_k_ptr + phys * stride_dk_b + off * stride_dk_t + pid_h * stride_dk_h + d, k)
        v = tl.load(src_v_ptr + pid_t * stride_sv_t + pid_h * stride_sv_h + d)
        tl.store(dst_v_ptr + phys * stride_dv_b + off * stride_dv_t + pid_h * stride_dv_h + d, v)

    @triton.jit
    def _mkv_legacy_unpack_2bit_row(
        KC_PTR, KMU_PTR, KSC_PTR, CB_PTR, OUT_PTR,
        M_TOT,
        D: tl.constexpr,
        STRIDE_P: tl.constexpr,
        GATED: tl.constexpr,
        EVICT_FIRST: tl.constexpr,
    ):
        """v1-compatible 2-bit interleaved row unpack (kept for old call sites)."""
        pid = tl.program_id(0).to(tl.int64)
        if pid >= M_TOT:
            return
        offs = tl.arange(0, STRIDE_P).to(tl.int64)
        if EVICT_FIRST == 1:
            packed = tl.load(KC_PTR + pid * STRIDE_P + offs, eviction_policy="evict_first").to(tl.int32)
        else:
            packed = tl.load(KC_PTR + pid * STRIDE_P + offs).to(tl.int32)
        sc_i16 = tl.load(KSC_PTR + pid)
        sc, gate = _decode_scale_gate(sc_i16)
        if GATED == 0:
            gate = 1.0
        mu = tl.load(KMU_PTR + pid).to(tl.float32)
        for p in tl.static_range(4):
            idx = (packed >> (2 * p)) & 3
            val = tl.load(CB_PTR + idx).to(tl.float32) * sc + tl.where(gate > 0.0, mu, 0.0)
            tl.store(OUT_PTR + pid * D + p * STRIDE_P + offs, val)

    @triton.jit
    def _mkv_legacy_unpack_5bit_row(
        KC_PTR, KMU_PTR, KSC_PTR, CB_PTR, OUT_PTR,
        M_TOT,
        D: tl.constexpr,
        NG: tl.constexpr,
        GATED: tl.constexpr,
        EVICT_FIRST: tl.constexpr,
    ):
        """v1-compatible 5-bit contiguous-stream row unpack (kept for old call sites)."""
        pid = tl.program_id(0).to(tl.int64)
        if pid >= M_TOT:
            return
        g = tl.arange(0, NG).to(tl.int64)
        base = KC_PTR + pid * (NG * 5) + g * 5
        if EVICT_FIRST == 1:
            b0 = tl.load(base + 0, eviction_policy="evict_first").to(tl.int64)
            b1 = tl.load(base + 1, eviction_policy="evict_first").to(tl.int64)
            b2 = tl.load(base + 2, eviction_policy="evict_first").to(tl.int64)
            b3 = tl.load(base + 3, eviction_policy="evict_first").to(tl.int64)
            b4 = tl.load(base + 4, eviction_policy="evict_first").to(tl.int64)
        else:
            b0 = tl.load(base + 0).to(tl.int64)
            b1 = tl.load(base + 1).to(tl.int64)
            b2 = tl.load(base + 2).to(tl.int64)
            b3 = tl.load(base + 3).to(tl.int64)
            b4 = tl.load(base + 4).to(tl.int64)
        stream = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24) | (b4 << 32)
        sc_i16 = tl.load(KSC_PTR + pid)
        sc, gate = _decode_scale_gate(sc_i16)
        if GATED == 0:
            gate = 1.0
        mu = tl.load(KMU_PTR + pid).to(tl.float32)
        for i in tl.static_range(8):
            idx = ((stream >> (5 * i)) & 31).to(tl.int32)
            val = tl.load(CB_PTR + idx).to(tl.float32) * sc + tl.where(gate > 0.0, mu, 0.0)
            tl.store(OUT_PTR + pid * D + g * 8 + i, val)


# --------------------------------------------------------------------------------------
# Kernel launch helpers / public entry points
# --------------------------------------------------------------------------------------


def _mode_code(mode: str) -> int:
    return 1 if mode == "sliced5" else 0


def _needs_hi(bits: int) -> bool:
    """Whether a code can straddle a byte boundary in the ``bitstream`` layout."""
    return bits not in (1, 2, 4, 8)


def _is_xpu_device(device: torch.device) -> bool:
    return device.type == "xpu"


def _is_gpu_tensor(t: torch.Tensor) -> bool:
    return bool(t.is_cuda or getattr(t, "is_xpu", False))


def _is_rocm_hip() -> bool:
    return bool(getattr(torch.version, "hip", None))


def _ensure_triton_driver_for_device(device: torch.device) -> None:
    """Apply Intel IGC select-vectorizer workaround and resolve dual-GPU Triton driver."""
    if not HAVE_TRITON:
        return
    if device.type == "xpu":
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
        if device.type == "xpu":
            from triton.backends.intel.driver import XPUDriver

            drv.set_active(XPUDriver())
        elif device.type == "cuda":
            if _is_rocm_hip():
                from triton.backends.amd.driver import HIPDriver

                drv.set_active(HIPDriver())
            else:
                from triton.backends.nvidia.driver import CudaDriver

                drv.set_active(CudaDriver())
    except Exception:  # noqa: BLE001
        pass


def _device_ctx(device: torch.device):
    """Switch active CUDA/XPU device context only when ``device.index`` differs."""
    _ensure_triton_driver_for_device(device)
    if device.type == "cuda" and device.index is not None:
        try:
            if int(torch.cuda.current_device()) != int(device.index):
                return torch.cuda.device(device)
        except Exception:
            return torch.cuda.device(device)
    elif device.type == "xpu" and device.index is not None and hasattr(torch, "xpu"):
        try:
            if int(torch.xpu.current_device()) != int(device.index):
                return torch.xpu.device(device)
        except Exception:
            if hasattr(torch.xpu, "device"):
                return torch.xpu.device(device)
    return contextlib.nullcontext()


def _safe_num_stages(device: torch.device, requested: int) -> Optional[int]:
    """Return safe ``num_stages`` for ``device`` (None on XPU; 1 on Volta/Turing/ROCm)."""
    if _is_xpu_device(device):
        return None
    if _is_rocm_hip():
        return 1
    if device.type == "cuda":
        try:
            idx = device.index if device.index is not None else int(torch.cuda.current_device())
            major, _ = torch.cuda.get_device_capability(idx)
            if major < 8:
                return 1
        except Exception:
            pass
    return int(requested)


def _is_graph_capturing(device: torch.device) -> bool:
    if device.type == "cuda":
        try:
            with _device_ctx(device):
                return bool(torch.cuda.is_current_stream_capturing())
        except Exception:
            return False
    if device.type == "xpu":
        try:
            fn = getattr(torch.xpu, "is_current_stream_capturing", None)
            if not callable(fn):
                return False
            with _device_ctx(device):
                return bool(fn())
        except Exception:
            return False
    return False


def _device_supports_fp64(device: torch.device) -> bool:
    if _codec is not None and hasattr(_codec, "_device_supports_fp64"):
        return bool(_codec._device_supports_fp64(device))
    if device.type == "xpu":
        try:
            idx = device.index if device.index is not None else int(torch.xpu.current_device())
            return bool(getattr(torch.xpu.get_device_properties(idx), "has_fp64", False))
        except Exception:
            return False
    return device.type != "mps"


def triton_usable() -> bool:
    """True when a Triton kernel can actually be launched here (Triton + CUDA or XPU)."""
    if not HAVE_TRITON:
        return False
    try:
        if torch.cuda.is_available():
            return True
    except Exception:  # pragma: no cover - torch without CUDA bindings
        pass
    try:
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return True
    except Exception:  # pragma: no cover
        pass
    return False


def _resolve_out_dtype(out_dtype: Optional[torch.dtype]) -> Tuple[torch.dtype, int]:
    """Return ``(torch_dtype, OUT_MODE)`` where 0=bf16, 1=fp32, 2=fp16."""
    if out_dtype is None or out_dtype == torch.float32:
        return torch.float32, 1
    if out_dtype == torch.float16:
        return torch.float16, 2
    if out_dtype == torch.bfloat16:
        return torch.bfloat16, 0
    return torch.float32, 1


def _run_combine_and_unrot(
    mid_o: torch.Tensor,
    mid_lse: torch.Tensor,
    rv_t: Optional[torch.Tensor],
    out_dtype: Optional[torch.dtype],
    *,
    combine_warps: int = 4,
) -> torch.Tensor:
    """Combine split-K partial outputs and apply ``out_rot @ rv_t`` without ``[D, D]`` reg blowup at ``D >= 256``.

    Keeps ``rv_t`` in ``torch.float32`` (#219 P2-1) so orthogonal unrotation preserves
    ``~1e-7`` precision instead of FP16's ``~5e-4`` orthogonality degradation.
    """
    B, Hq, ns, D = mid_o.shape
    dev = mid_o.device
    target_dt, out_mode = _resolve_out_dtype(out_dtype)
    fuse_rv = (rv_t is not None) and (D <= 128)
    with _device_ctx(dev):
        if fuse_rv:
            rv = rv_t.reshape(D, D).to(device=dev, dtype=torch.float32).contiguous()
            out = torch.empty((B, Hq, D), device=dev, dtype=target_dt)
            _mkv_v2_combine_unrot_kernel[(B, Hq)](
                mid_o, mid_lse, rv, out,
                mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
                mid_lse.stride(0), mid_lse.stride(1),
                out.stride(0), out.stride(1),
                NUM_SPLITS=ns,
                HEAD_DIM=D,
                OUT_MODE=out_mode,
                APPLY_RV=1,
                num_warps=combine_warps,
            )
            return out if (out_dtype is None or out.dtype == out_dtype) else out.to(out_dtype)

        dummy_rv = mid_o
        if rv_t is None:
            out = torch.empty((B, Hq, D), device=dev, dtype=target_dt)
            _mkv_v2_combine_unrot_kernel[(B, Hq)](
                mid_o, mid_lse, dummy_rv, out,
                mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
                mid_lse.stride(0), mid_lse.stride(1),
                out.stride(0), out.stride(1),
                NUM_SPLITS=ns,
                HEAD_DIM=D,
                OUT_MODE=out_mode,
                APPLY_RV=0,
                num_warps=combine_warps,
            )
            return out if (out_dtype is None or out.dtype == out_dtype) else out.to(out_dtype)

        out_rot = torch.empty((B, Hq, D), device=dev, dtype=torch.float32)
        _mkv_v2_combine_unrot_kernel[(B, Hq)](
            mid_o, mid_lse, dummy_rv, out_rot,
            mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
            mid_lse.stride(0), mid_lse.stride(1),
            out_rot.stride(0), out_rot.stride(1),
            NUM_SPLITS=ns,
            HEAD_DIM=D,
            OUT_MODE=1,
            APPLY_RV=0,
            num_warps=combine_warps,
        )
    out = torch.matmul(out_rot, rv_t.reshape(D, D).to(device=dev, dtype=torch.float32))
    if out_dtype is None:
        return out
    if out_dtype == torch.float16:
        out = out.clamp(-65504.0, 65504.0)
    return out.to(out_dtype)


def _as_fp16(x: torch.Tensor) -> torch.Tensor:
    """Coerce a FP8/FP16/FP32/BF16 scale or mean tensor to contiguous FP16."""
    if x.dtype == torch.uint8:  # v1 FP8-E4M3 payloads
        try:
            return x.view(torch.float8_e4m3fn).to(torch.float16).contiguous()
        except Exception as exc:  # pragma: no cover - ancient torch
            raise TypeError(
                "cannot reinterpret uint8 FP8 scales on this torch build; "
                "pass FP16 scales (v2 always stores FP16)"
            ) from exc
    return x.to(torch.float16).contiguous()


def _as_lut(cb: torch.Tensor, device: Optional[torch.device] = None) -> torch.Tensor:
    """Keep a codebook in FP32 (exact) or FP16, contiguous and on ``device``."""
    cb = cb.reshape(-1)
    if device is not None and cb.device != torch.device(device):
        cb = cb.to(device=device)
    if cb.dtype not in (torch.float16, torch.float32):
        cb = cb.float()
    return cb.contiguous()


def _scale_word(x: torch.Tensor) -> Tuple[torch.Tensor, bool]:
    """Return ``(int16 view of the FP16 scale/gate word, already_gated)``."""
    if x.dtype in (torch.int16, torch.uint16):
        return x.contiguous().view(torch.int16), True
    return _as_fp16(x).view(torch.int16), False


def decode_manifold_v2(
    q_rot: torch.Tensor,
    kv_sub: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    cfg: Optional[object] = None,
    *,
    spec: Optional[RecordSpec] = None,
    codebooks: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    codebook: str = "lm",
    rv_t: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    tile_t: int = 64,
    num_splits: Optional[int] = None,
    num_warps: int = 4,
    num_stages: int = 2,
    combine_warps: int = 4,
    alg_2b: int = 1,
    evict_first: bool = True,
    out_dtype: Optional[torch.dtype] = torch.bfloat16,
    force_torch: bool = False,
    max_seq_len: Optional[int] = None,
) -> torch.Tensor:
    """Split-K FlashDecoding decode over v2 ManifoldKV records.

    This is the entry point the vLLM plugin calls for the **quantised region** of the
    cache; exact BF16 attention sinks and the recent window are written by
    :func:`scatter_exact_tokens` into their own buffers and composed by the caller.

    Args:
      q_rot: ``[B, Hq, D]`` (or ``[B, 1, Hq, D]``) FP32 query, already RoPE'd, in the
        rotated basis and **not** pre-scaled (``scale`` is applied inside).
      kv_sub: ``[num_blocks, n_sub, Hkv, record_bytes]`` or ``[num_blocks*n_sub, Hkv,
        record_bytes]`` uint8 -- the zero-copy view of the paged cache.
      block_table: ``[B, max_num_blocks]`` int tensor (physical block ids).
      seq_lens: ``[B]`` number of cached (quantised) tokens per sequence.
      cfg/spec: preset name, :class:`RecordSpec` or a ``ManifoldKVConfig``.
      codebooks: optional ``(cbk, cbv)`` Lloyd-Max tables (FP32 or FP16); defaults
        to :func:`default_codebook`, i.e. ``codec.lloyd_max_codebook`` in FP32.
      rv_t: optional ``[D, D]`` matrix multiplied on the right of the accumulated
        rotated-space output (``out = out_rot @ rv_t``); ``None`` means identity, which
        is what a Hadamard-basis V rotation needs.
      scale: softmax scale; defaults to ``1/sqrt(D)``.

    Returns:
      ``[B, Hq, D]`` in ``out_dtype`` (``None`` keeps FP32).  Falls back to
      :func:`decode_manifold_v2_torch` when Triton or CUDA is unavailable.
    """
    rspec = RecordSpec.from_config(spec if spec is not None else cfg)
    if q_rot.dim() == 4:
        if q_rot.shape[1] != 1:
            raise ValueError("q_rot must be [B, Hq, D] or [B, 1, Hq, D]")
        q_rot = q_rot[:, 0]
    if force_torch or not triton_usable() or not _is_gpu_tensor(q_rot):
        return decode_manifold_v2_torch(
            q_rot, kv_sub, block_table, seq_lens, rspec,
            codebooks=codebooks, codebook=codebook, rv_t=rv_t, scale=scale, out_dtype=out_dtype,
            alg_2b=bool(alg_2b) and codebooks is None and str(codebook).strip().lower() == "lm",
        )

    B, Hq, D = q_rot.shape
    if D != rspec.head_dim:
        raise ValueError(f"q_rot head_dim={D} does not match spec {rspec.head_dim}")
    Hkv = kv_sub.shape[-2]
    g = _gqa_group(Hq, Hkv)
    dev = q_rot.device
    is_xpu = _is_xpu_device(dev)

    kv8 = (
        kv_sub
        if (kv_sub.dtype == torch.uint8 and kv_sub.stride(-1) == 1)
        else kv_sub.contiguous().view(torch.uint8)
    )
    if kv8.shape[-1] != rspec.record_bytes:
        raise ValueError(
            f"record must be {rspec.record_bytes} B for {rspec}, got {kv8.shape[-1]}"
        )
    if kv8.dim() == 4:
        stride_cb, stride_cs, stride_ch = kv8.stride(0), kv8.stride(1), kv8.stride(2)
        num_kv_blks = int(kv8.shape[0])
    elif kv8.dim() == 3:
        s_sub, s_h = kv8.stride(0), kv8.stride(1)
        stride_cs, stride_cb, stride_ch = s_sub, s_sub * rspec.n_sub, s_h
        num_kv_blks = int(kv8.shape[0]) // max(1, rspec.n_sub)
    else:
        raise ValueError(f"kv_sub must be 3D or 4D uint8, got shape {tuple(kv8.shape)}")

    custom_cb = codebooks is not None or str(codebook).strip().lower() != "lm"
    cbk, cbv = codebooks if codebooks is not None else (None, None)
    if cbk is None:
        cbk = default_codebook(rspec.k_bits, dev, codebook=codebook)
    if cbv is None:
        cbv = default_codebook(rspec.v_bits, dev, codebook=codebook)
    cbk = _as_lut(cbk, device=dev)
    cbv = _as_lut(cbv, device=dev)
    if cbk.numel() < (1 << rspec.k_bits) or cbv.numel() < (1 << rspec.v_bits):
        raise ValueError("codebook shorter than 2**bits")

    target_dt, _ = _resolve_out_dtype(out_dtype)
    if B == 0:
        return torch.empty((0, Hq, D), device=dev, dtype=target_dt)

    qf = q_rot if q_rot.dtype == torch.float32 else q_rot.float()
    qf = qf.contiguous()
    bt, sl, max_bt_cols = _normalize_bt_and_sl(block_table, seq_lens, B, dev, dtype=torch.int32)

    if tile_t <= 0 or (tile_t & (tile_t - 1)):
        raise ValueError(f"tile_t must be a power of two (tl.arange), got {tile_t}")
    if tile_t > rspec.sub_blk and (rspec.sub_blk & (rspec.sub_blk - 1)) == 0:
        tile_t = rspec.sub_blk
    if rspec.sub_blk % tile_t:
        raise ValueError(
            f"tile_t={tile_t} must divide sub_blk={rspec.sub_blk} (a tile never straddles "
            "a sub-block boundary)"
        )
    if max_seq_len is not None:
        max_len = int(max_seq_len)
    elif _is_graph_capturing(dev):
        max_len = max_bt_cols * rspec.block_size
    else:
        max_len = int(sl.max().item()) if sl.numel() else 0
    n_tiles = max(1, (max_len + tile_t - 1) // tile_t)
    gpb, nq_groups = _gpb_and_groups(g)
    ns = _choose_splits_v2(
        B, Hkv, nq_groups, n_tiles, max_len, num_splits, dev, Hq=Hq, head_dim=D
    )

    mid_o = torch.empty((B, Hq, ns, D), device=dev, dtype=torch.float32)
    mid_lse = torch.empty((B, Hq, ns), device=dev, dtype=torch.float32)

    off = record_layout(rspec)
    sc = (1.0 / math.sqrt(D)) if scale is None else float(scale)
    k_mode, v_mode = _mode_code(rspec.k_mode), _mode_code(rspec.v_mode)

    s4d_shapes = _get_s4d_shapes_f32_u32(dev)
    launch_kw: Dict[str, object] = {"num_warps": num_warps}
    stg = _safe_num_stages(dev, num_stages)
    if stg is not None:
        launch_kw["num_stages"] = stg

    with _device_ctx(dev):
        _mkv_v2_decode_kernel[(B, Hkv * nq_groups, ns)](
            qf, kv8, bt, sl, cbk, cbv, s4d_shapes, mid_o, mid_lse,
            sc * LOG2E,
            qf.stride(0), qf.stride(1),
            stride_cb, stride_cs, stride_ch,
            bt.stride(0),
            mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
            mid_lse.stride(0), mid_lse.stride(1),
            num_kv_blks,
            max_bt_cols,
            ns,
            K_OFF=off["k_codes"][0],
            V_OFF=off["v_codes"][0],
            KSC_OFF=off["k_sc"][0],
            VSC_OFF=off["v_sc"][0],
            KMU_OFF=off["k_mu"][0],
            VMU_OFF=off["v_mu"][0],
            BLOCK_SIZE=rspec.block_size,
            SUB_BLK=rspec.sub_blk,
            HEAD_DIM=D,
            TILE_T=tile_t,
            GPB=gpb,
            G_PER_KV=g,
            NQ_GROUPS=nq_groups,
            K_BITS=rspec.k_bits,
            V_BITS=rspec.v_bits,
            K_MODE=k_mode,
            V_MODE=v_mode,
            K_HAS_HI=1 if _needs_hi(rspec.k_bits) and k_mode == 0 else 0,
            V_HAS_HI=1 if _needs_hi(rspec.v_bits) and v_mode == 0 else 0,
            ALG_2B=1 if (alg_2b and not custom_cb and rspec.k_bits == 2 and rspec.v_bits == 2 and not rspec.k_use_s4d and not rspec.v_use_s4d) else 0,
            K_IS_S4D=1 if rspec.k_use_s4d else 0,
            V_IS_S4D=1 if rspec.v_use_s4d else 0,
            EVICT_FIRST=1 if (evict_first and not is_xpu) else 0,
            **launch_kw,
        )
    return _run_combine_and_unrot(mid_o, mid_lse, rv_t, out_dtype, combine_warps=combine_warps)


def scatter_exact_tokens_torch(
    src_k: torch.Tensor,
    src_v: torch.Tensor,
    dst_k: torch.Tensor,
    dst_v: torch.Tensor,
    block_table: torch.Tensor,
    positions: torch.Tensor,
    batch_ids: Optional[torch.Tensor] = None,
    block_size: Optional[int] = None,
) -> None:
    """Pure-PyTorch reference for :func:`scatter_exact_tokens` (writes in place)."""
    dev = dst_k.device
    pos = positions.reshape(-1).to(device=dev, dtype=torch.int64)
    if pos.numel() == 0:
        return
    bs = dst_k.shape[1] if block_size is None else int(block_size)
    b = (
        torch.zeros_like(pos)
        if batch_ids is None
        else batch_ids.reshape(-1).to(device=dev, dtype=torch.int64)
    )
    n = min(int(src_k.shape[0]), int(src_v.shape[0]), int(pos.numel()), int(b.numel()))
    if n <= 0:
        return
    pos = pos[:n]
    b = b[:n]
    sk = src_k[:n].to(device=dev, dtype=dst_k.dtype)
    sv = src_v[:n].to(device=dev, dtype=dst_v.dtype)
    bt = block_table.to(device=dev, dtype=torch.int64)
    if bt.dim() == 1:
        bt = bt.unsqueeze(0)
    batch_size = int(bt.shape[0])
    max_bt_cols = int(bt.shape[1]) if bt.dim() >= 2 else 0
    num_blocks = min(int(dst_k.shape[0]), int(dst_v.shape[0]))
    blk = torch.div(pos, bs, rounding_mode="floor")
    off = pos - blk * bs
    valid = (pos >= 0) & (b >= 0) & (b < batch_size) & (blk >= 0) & (blk < max_bt_cols)
    if not bool(valid.any()):
        return
    b_safe = torch.where(valid, b, torch.zeros_like(b))
    blk_safe = torch.where(valid, blk, torch.zeros_like(blk))
    phys = bt[b_safe, blk_safe]
    valid = valid & (phys >= 0) & (phys < num_blocks)
    if not bool(valid.any()):
        return
    idx = torch.nonzero(valid, as_tuple=False).reshape(-1)
    dst_k[phys[idx], off[idx]] = sk[idx]
    dst_v[phys[idx], off[idx]] = sv[idx]


def scatter_exact_tokens(
    src_k: torch.Tensor,
    src_v: torch.Tensor,
    dst_k: torch.Tensor,
    dst_v: torch.Tensor,
    block_table: torch.Tensor,
    positions: torch.Tensor,
    batch_ids: Optional[torch.Tensor] = None,
    block_size: Optional[int] = None,
    *,
    force_torch: bool = False,
) -> None:
    """Scatter exact BF16 tokens (sinks / recent window) into a paged BF16 KV cache.

    ``src_k``/``src_v`` are ``[N, Hkv, D]``; ``dst_k``/``dst_v`` are
    ``[num_blocks, block_size, Hkv, D]``; ``positions``/``batch_ids`` are ``[N]``.
    Writes in place, with no return value.
    """
    pos = positions.reshape(-1)
    if pos.numel() == 0:
        return
    bs = dst_k.shape[1] if block_size is None else int(block_size)
    b = (
        torch.zeros_like(pos, dtype=torch.int32)
        if batch_ids is None
        else batch_ids.reshape(-1).to(torch.int32)
    )
    n = min(int(src_k.shape[0]), int(src_v.shape[0]), int(pos.numel()), int(b.numel()))
    Hkv, D = int(src_k.shape[1]), int(src_k.shape[2])
    if n == 0 or Hkv == 0:
        return
    pos = pos[:n]
    b = b[:n]
    if (
        force_torch
        or not triton_usable()
        or not _is_gpu_tensor(dst_k)
        or dst_k.stride(-1) != 1
        or dst_v.stride(-1) != 1
        or D <= 0
        or (D & (D - 1)) != 0
    ):
        scatter_exact_tokens_torch(src_k[:n], src_v[:n], dst_k, dst_v, block_table, pos, b, bs)
        return
    dev = dst_k.device
    bt = block_table.to(device=dev, dtype=torch.int32)
    if bt.dim() == 1:
        bt = bt.unsqueeze(0)
    bt = bt.contiguous()
    sk_c = src_k[:n].to(device=dev, dtype=dst_k.dtype).contiguous()
    sv_c = src_v[:n].to(device=dev, dtype=dst_v.dtype).contiguous()
    batch_size = int(bt.shape[0])
    max_bt_cols = int(bt.shape[1]) if bt.dim() >= 2 else 0
    num_blocks = min(int(dst_k.shape[0]), int(dst_v.shape[0]))
    if num_blocks == 0:
        return
    with _device_ctx(dev):
        _mkv_v2_scatter_exact_kernel[(n, Hkv)](
            sk_c, sv_c,
            dst_k, dst_v,
            pos.to(device=dev, dtype=torch.int32).contiguous(),
            b.to(device=dev, dtype=torch.int32).contiguous(),
            bt,
            sk_c.stride(0), sk_c.stride(1),
            sv_c.stride(0), sv_c.stride(1),
            dst_k.stride(0), dst_k.stride(1), dst_k.stride(2),
            dst_v.stride(0), dst_v.stride(1), dst_v.stride(2),
            bt.stride(0),
            batch_size,
            max_bt_cols,
            num_blocks,
            BLOCK_SIZE=bs,
            HEAD_DIM=D,
            num_warps=1,
            num_stages=1,
        )


# --------------------------------------------------------------------------------------
# Legacy (v1) entry points -- kept importable for the existing scripts
# --------------------------------------------------------------------------------------


def _legacy_inputs(
    kc_raw: torch.Tensor,
    k_mu: torch.Tensor,
    k_sc: torch.Tensor,
    cb: torch.Tensor,
    row_bytes: int,
    gated: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Tuple[int, ...], int, bool]:
    prefix = kc_raw.shape[:-1]
    if kc_raw.shape[-1] != row_bytes:
        raise ValueError(f"expected {row_bytes} packed bytes per row, got {kc_raw.shape[-1]}")
    dev = kc_raw.device
    m_tot = int(kc_raw.numel() // row_bytes)
    kc = kc_raw.contiguous().view(m_tot, row_bytes)
    mu_f16 = _as_fp16(k_mu.to(device=dev)).reshape(-1)
    sc_i16, already = _scale_word(k_sc.to(device=dev).reshape(-1))
    if mu_f16.numel() != m_tot or sc_i16.numel() != m_tot:
        raise ValueError(
            f"per-token mu/scale must hold {m_tot} values, got {mu_f16.numel()}/{sc_i16.numel()}"
        )
    cb_f = cb.to(device=dev).reshape(-1).float().contiguous()  # v1 passed an FP32 table
    return kc, mu_f16, sc_i16, cb_f, tuple(prefix), m_tot, (gated or already)


def triton_unpack_2bit(
    kc_raw: torch.Tensor,
    k_mu: torch.Tensor,
    k_sc: torch.Tensor,
    cb: torch.Tensor,
    *,
    gated: bool = False,
    evict_first: bool = True,
) -> torch.Tensor:
    """Dequantise v1-style 2-bit interleaved rows to ``[..., D]`` FP32.

    Kept for the existing call sites (``scripts/run_triton_parity.py``,
    ``scripts/bench_4models_gpu.py``), which use the **v1 bit-plane layout** of
    ``layout.py``: ``kc_raw`` is ``[..., D//4]`` uint8 and byte ``b`` carries the 2-bit
    lanes of dimensions ``d = p*(D//4) + b`` for ``p`` in ``0..3`` -- *not* the
    byte-major layout of the v2 records, which the v2 entry points use instead.
    ``k_mu``/``k_sc`` are one value per row (FP8-E4M3 ``uint8``, FP16 or FP32).  With
    ``gated=True`` -- automatically on when an ``int16`` scale word is passed -- bit 15
    of the scale is read as the v2 DC gate.
    """
    d_pack = kc_raw.shape[-1]
    D = d_pack * 4
    kc, mu, sc, cb_f, prefix, m_tot, use_gate = _legacy_inputs(
        kc_raw, k_mu, k_sc, cb, d_pack, gated
    )
    if m_tot == 0:
        return torch.empty((*prefix, D), dtype=torch.float32, device=kc_raw.device)
    if triton_usable() and _is_gpu_tensor(kc_raw):
        out = torch.empty((m_tot, D), dtype=torch.float32, device=kc_raw.device)
        is_xpu = _is_xpu_device(kc_raw.device)
        lkw: Dict[str, object] = {} if is_xpu else {"num_stages": 1}
        with _device_ctx(kc_raw.device):
            _mkv_legacy_unpack_2bit_row[(m_tot,)](
                kc, mu, sc, cb_f, out, m_tot,
                D=D, STRIDE_P=d_pack, GATED=1 if use_gate else 0,
                EVICT_FIRST=1 if (evict_first and not is_xpu) else 0,
                **lkw,
            )
    else:  # pure-PyTorch fallback: same bit-plane layout as the kernel
        p = kc.to(torch.int32)
        j = torch.arange(4, device=kc.device, dtype=torch.int32)
        idx = (p[..., None] >> (2 * j)) & 3  # [M, D/4] x 4 lanes
        codes = idx.transpose(1, 2).reshape(m_tot, D).to(torch.int64)  # d = lane*(D/4)+b
        sc_f, gate_f = unpack_scale_gate_torch(sc.view(torch.uint16))
        if not use_gate:
            gate_f = torch.ones_like(gate_f)
        out = cb_f.float()[codes] * sc_f[:, None] + gate_f[:, None] * mu.float()[:, None]
    return out.view(*prefix, D)


# --------------------------------------------------------------------------------------
# ManifoldKV v4 P0/P1 Decode Kernels:
#   - Dual-Band 2-FMA Phase-Recurrence Carrier Add-Back (FP64 tile-base re-anchored,
#     zero phase drift up to pos >= 900K, zero SFU trig inside recurrence)
#   - Causal Anchor-Page DC (P=16, M=4) Paged Decode
# --------------------------------------------------------------------------------------


if HAVE_TRITON:

    @triton.jit
    def _phase_tile_step(u, v, c_step, s_step, M_PAD: tl.constexpr, CUR_W: tl.constexpr):
        """MSB-first radix-2 complex-multiply doubling step (2 FMAs/elem, 0 SFU trig!)."""
        u_rot = u * c_step[:, None] - v * s_step[:, None]
        v_rot = u * s_step[:, None] + v * c_step[:, None]
        u_out = tl.reshape(tl.join(u, u_rot), (M_PAD, CUR_W * 2))
        v_out = tl.reshape(tl.join(v, v_rot), (M_PAD, CUR_W * 2))
        return u_out, v_out

    @triton.jit
    def _mkv_v4_dual_band_decode_kernel(
        q_rot_ptr,        # (B, Hq, D) fp32, rotated basis
        a_m_ptr,          # (B, Hq, M_PAD) fp32 precomputed a_m(q) * scale_log2
        b_m_ptr,          # (B, Hq, M_PAD) fp32 precomputed b_m(q) * scale_log2
        omega_f64_ptr,    # (M_PAD,) fp64 for drift-free pos_base * omega mod 2pi at pos >= 900K
        cos_pow_ptr,      # (6, M_PAD) fp32: cos(2^k * omega) for k = 0..5
        sin_pow_ptr,      # (6, M_PAD) fp32: sin(2^k * omega) for k = 0..5
        kv_sub_ptr,       # (nsub_total, Hk, record_bytes) uint8
        block_table_ptr,  # (B, max_num_blocks) int32
        seq_lens_ptr,     # (B,) int32
        pos_offsets_ptr,  # (B,) int64 starting RoPE position offset per sequence (default 0)
        cbk_ptr,
        cbv_ptr,
        s4d_shapes_ptr,
        mid_o_ptr,
        mid_lse_ptr,
        scale_log2,
        stride_qb, stride_qh,
        stride_ab, stride_ah,
        stride_cb, stride_cs, stride_ch,
        stride_btb,
        stride_mob, stride_moh, stride_mos,
        stride_lb, stride_lh,
        num_kv_blks,
        max_bt_cols,
        num_splits,
        K_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        KMU_OFF: tl.constexpr,
        VMU_OFF: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
        SUB_BLK: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        TILE_T: tl.constexpr,  # 16, 32, or 64
        M_PAD: tl.constexpr,   # power-of-two padded fast pairs (<= 16)
        GPB: tl.constexpr,
        G_PER_KV: tl.constexpr,
        NQ_GROUPS: tl.constexpr,
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        K_MODE: tl.constexpr,
        V_MODE: tl.constexpr,
        K_HAS_HI: tl.constexpr,
        V_HAS_HI: tl.constexpr,
        ALG_2B: tl.constexpr,
        K_IS_S4D: tl.constexpr,
        V_IS_S4D: tl.constexpr,
    ):
        """Fused Dual-Band Split-K Decode with FP64 tile-base phase re-anchoring."""
        NC: tl.constexpr = HEAD_DIM // 4
        K_ROW: tl.constexpr = HEAD_DIM * K_BITS // 8
        V_ROW: tl.constexpr = HEAD_DIM * V_BITS // 8
        TWO_PI_F64: tl.constexpr = 6.28318530717958647692
        INV_TWO_PI_F64: tl.constexpr = 0.15915494309189533577

        pid_b = tl.program_id(0).to(tl.int64)
        pid_hg = tl.program_id(1).to(tl.int64)
        pid_s = tl.program_id(2).to(tl.int64)
        pid_kv = pid_hg // NQ_GROUPS
        pid_g = pid_hg % NQ_GROUPS

        seq_len = tl.load(seq_lens_ptr + pid_b)
        pos_offset = tl.load(pos_offsets_ptr + pid_b).to(tl.int64)
        n_tiles_tot = (seq_len + TILE_T - 1) // TILE_T
        tiles_per_split = (n_tiles_tot + num_splits - 1) // num_splits
        tile_lo = pid_s.to(tl.int32) * tiles_per_split
        tile_hi = tl.minimum(tile_lo + tiles_per_split, n_tiles_tot)

        offs_c = tl.arange(0, NC)
        offs_t = tl.arange(0, TILE_T)
        offs_m = tl.arange(0, M_PAD)
        g_local = pid_g * GPB + tl.arange(0, GPB)
        g_mask = g_local < G_PER_KV
        q_heads = (pid_kv * G_PER_KV + tl.minimum(g_local, G_PER_KV - 1)).to(tl.int64)

        a_m = tl.load(a_m_ptr + pid_b * stride_ab + q_heads[:, None] * stride_ah + offs_m[None, :])
        b_m = tl.load(b_m_ptr + pid_b * stride_ab + q_heads[:, None] * stride_ah + offs_m[None, :])
        omega_f64 = tl.load(omega_f64_ptr + offs_m)
        c1 = tl.load(cos_pow_ptr + 0 * M_PAD + offs_m)
        s1 = tl.load(sin_pow_ptr + 0 * M_PAD + offs_m)
        c2 = tl.load(cos_pow_ptr + 1 * M_PAD + offs_m)
        s2 = tl.load(sin_pow_ptr + 1 * M_PAD + offs_m)
        c4 = tl.load(cos_pow_ptr + 2 * M_PAD + offs_m)
        s4 = tl.load(sin_pow_ptr + 2 * M_PAD + offs_m)
        c8 = tl.load(cos_pow_ptr + 3 * M_PAD + offs_m)
        s8 = tl.load(sin_pow_ptr + 3 * M_PAD + offs_m)
        c16 = tl.load(cos_pow_ptr + 4 * M_PAD + offs_m)
        s16 = tl.load(sin_pow_ptr + 4 * M_PAD + offs_m)
        c32 = tl.load(cos_pow_ptr + 5 * M_PAD + offs_m)
        s32 = tl.load(sin_pow_ptr + 5 * M_PAD + offs_m)

        m_i = tl.full((GPB,), -1.0e30, dtype=tl.float32)
        l_i = tl.zeros((GPB,), dtype=tl.float32)
        acc0 = tl.zeros((GPB, NC), dtype=tl.float32)
        acc1 = tl.zeros((GPB, NC), dtype=tl.float32)
        acc2 = tl.zeros((GPB, NC), dtype=tl.float32)
        acc3 = tl.zeros((GPB, NC), dtype=tl.float32)
        q_base = q_rot_ptr + pid_b * stride_qb + q_heads[:, None] * stride_qh
        nkv_i64 = tl.full((), 0, tl.int64) + num_kv_blks

        for tile_idx in range(tile_lo, tile_hi):
            pos0 = tile_idx * TILE_T
            pos = pos0 + offs_t
            valid = pos < seq_len

            blk_idx = pos0 // BLOCK_SIZE
            blk_off0 = pos0 - blk_idx * BLOCK_SIZE
            sub_in_blk = (blk_off0 // SUB_BLK).to(tl.int64)
            sub_off0 = blk_off0 - (blk_off0 // SUB_BLK) * SUB_BLK
            bt_ok = (blk_idx >= 0) & (blk_idx < max_bt_cols)
            phys_blk = tl.load(
                block_table_ptr + pid_b * stride_btb + blk_idx.to(tl.int64),
                mask=bt_ok,
                other=-1,
            ).to(tl.int64)
            blk_ok = bt_ok & (phys_blk >= 0) & (phys_blk < nkv_i64)
            valid = valid & blk_ok
            phys_blk_safe = tl.where(blk_ok, phys_blk, 0)
            sub_base = kv_sub_ptr + phys_blk_safe * stride_cb + sub_in_blk * stride_cs + pid_kv * stride_ch

            ksc_ptr = tl.load(
                (sub_base + KSC_OFF).to(tl.pointer_type(tl.int16)) + sub_off0 + offs_t,
                mask=valid,
                other=0,
            )
            vsc_ptr = tl.load(
                (sub_base + VSC_OFF).to(tl.pointer_type(tl.int16)) + sub_off0 + offs_t,
                mask=valid,
                other=0,
            )
            k_sc, k_gate = _decode_scale_gate(ksc_ptr)
            v_sc, v_gate = _decode_scale_gate(vsc_ptr)

            k_base = sub_base + K_OFF + sub_off0 * K_ROW
            kmu_p = (sub_base + KMU_OFF).to(tl.pointer_type(tl.float16))
            dot0, mu0 = _key_group(q_base, k_base, cbk_ptr, s4d_shapes_ptr, kmu_p, valid, blk_ok, offs_t, offs_c,
                                   scale_log2, 0, K_BITS, K_ROW, HEAD_DIM, K_MODE, K_HAS_HI, ALG_2B, K_IS_S4D)
            dot1, mu1 = _key_group(q_base, k_base, cbk_ptr, s4d_shapes_ptr, kmu_p, valid, blk_ok, offs_t, offs_c,
                                   scale_log2, 1, K_BITS, K_ROW, HEAD_DIM, K_MODE, K_HAS_HI, ALG_2B, K_IS_S4D)
            dot2, mu2 = _key_group(q_base, k_base, cbk_ptr, s4d_shapes_ptr, kmu_p, valid, blk_ok, offs_t, offs_c,
                                   scale_log2, 2, K_BITS, K_ROW, HEAD_DIM, K_MODE, K_HAS_HI, ALG_2B, K_IS_S4D)
            dot3, mu3 = _key_group(q_base, k_base, cbk_ptr, s4d_shapes_ptr, kmu_p, valid, blk_ok, offs_t, offs_c,
                                   scale_log2, 3, K_BITS, K_ROW, HEAD_DIM, K_MODE, K_HAS_HI, ALG_2B, K_IS_S4D)

            # Re-anchor phase in FP64 mod 2*pi at every tile base (0 drift even at pos = 900K+)
            abs_pos0_f64 = (pos_offset + pos0.to(tl.int64)).to(tl.float64)
            theta_raw = abs_pos0_f64 * omega_f64
            cycles = tl.floor(theta_raw * INV_TWO_PI_F64)
            theta0 = (theta_raw - cycles * TWO_PI_F64).to(tl.float32)
            u = tl.cos(theta0)[:, None]  # [M_PAD, 1]
            v = tl.sin(theta0)[:, None]  # [M_PAD, 1]
            if TILE_T == 64:
                u, v = _phase_tile_step(u, v, c32, s32, M_PAD, 1)
                u, v = _phase_tile_step(u, v, c16, s16, M_PAD, 2)
                u, v = _phase_tile_step(u, v, c8, s8, M_PAD, 4)
                u, v = _phase_tile_step(u, v, c4, s4, M_PAD, 8)
                u, v = _phase_tile_step(u, v, c2, s2, M_PAD, 16)
                u, v = _phase_tile_step(u, v, c1, s1, M_PAD, 32)
            elif TILE_T == 32:
                u, v = _phase_tile_step(u, v, c16, s16, M_PAD, 1)
                u, v = _phase_tile_step(u, v, c8, s8, M_PAD, 2)
                u, v = _phase_tile_step(u, v, c4, s4, M_PAD, 4)
                u, v = _phase_tile_step(u, v, c2, s2, M_PAD, 8)
                u, v = _phase_tile_step(u, v, c1, s1, M_PAD, 16)
            else:
                u, v = _phase_tile_step(u, v, c8, s8, M_PAD, 1)
                u, v = _phase_tile_step(u, v, c4, s4, M_PAD, 2)
                u, v = _phase_tile_step(u, v, c2, s2, M_PAD, 4)
                u, v = _phase_tile_step(u, v, c1, s1, M_PAD, 8)
            delta_z = tl.sum(
                a_m[:, :, None] * u[None, :, :] + b_m[:, :, None] * v[None, :, :],
                axis=1,
            )  # [GPB, TILE_T]

            dot_z = dot0 + dot1 + dot2 + dot3
            mu_z = mu0 + mu1 + mu2 + mu3
            logits = tl.where(
                valid[None, :],
                dot_z * k_sc[None, :]
                + tl.where(k_gate[None, :] > 0.0, mu_z[:, None], 0.0)
                + delta_z,
                -1.0e30,
            )

            m_new = tl.maximum(m_i, tl.max(logits, axis=1))
            alpha = tl.where((m_new > -1.0e29) & (m_new < 1.0e29), tl.math.exp2(m_i - m_new), 0.0)
            p = tl.where(
                valid[None, :] & (m_new[:, None] > -1.0e29) & (m_new[:, None] < 1.0e29),
                tl.math.exp2(logits - m_new[:, None]),
                0.0,
            )
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

            v_base = sub_base + V_OFF + sub_off0 * V_ROW
            vmu_p = (sub_base + VMU_OFF).to(tl.pointer_type(tl.float16))
            acc0 = _value_group(acc0, p, alpha, v_sc, v_gate, cbv_ptr, s4d_shapes_ptr, vmu_p, v_base, valid, blk_ok,
                                offs_t, offs_c, 0, V_BITS, V_ROW, HEAD_DIM, V_MODE, V_HAS_HI, ALG_2B, V_IS_S4D)
            acc1 = _value_group(acc1, p, alpha, v_sc, v_gate, cbv_ptr, s4d_shapes_ptr, vmu_p, v_base, valid, blk_ok,
                                offs_t, offs_c, 1, V_BITS, V_ROW, HEAD_DIM, V_MODE, V_HAS_HI, ALG_2B, V_IS_S4D)
            acc2 = _value_group(acc2, p, alpha, v_sc, v_gate, cbv_ptr, s4d_shapes_ptr, vmu_p, v_base, valid, blk_ok,
                                offs_t, offs_c, 2, V_BITS, V_ROW, HEAD_DIM, V_MODE, V_HAS_HI, ALG_2B, V_IS_S4D)
            acc3 = _value_group(acc3, p, alpha, v_sc, v_gate, cbv_ptr, s4d_shapes_ptr, vmu_p, v_base, valid, blk_ok,
                                offs_t, offs_c, 3, V_BITS, V_ROW, HEAD_DIM, V_MODE, V_HAS_HI, ALG_2B, V_IS_S4D)

        inv_l = (1.0 / tl.maximum(l_i, 1e-12))[:, None]
        mo_base = mid_o_ptr + pid_b * stride_mob + q_heads[:, None] * stride_moh + pid_s * stride_mos
        tl.store(mo_base + (offs_c * 4 + 0)[None, :], acc0 * inv_l, mask=g_mask[:, None])
        tl.store(mo_base + (offs_c * 4 + 1)[None, :], acc1 * inv_l, mask=g_mask[:, None])
        tl.store(mo_base + (offs_c * 4 + 2)[None, :], acc2 * inv_l, mask=g_mask[:, None])
        tl.store(mo_base + (offs_c * 4 + 3)[None, :], acc3 * inv_l, mask=g_mask[:, None])
        lse_addrs = mid_lse_ptr + pid_b * stride_lb + q_heads * stride_lh + pid_s
        tl.store(
            lse_addrs,
            tl.where(l_i > 0.0, m_i + tl.math.log2(tl.maximum(l_i, 1e-30)), -1.0e30),
            mask=g_mask,
        )

    @triton.jit
    def _mkv_v4_causal_anchor_decode_kernel(
        q_rot_ptr,        # (B, Hq, D) fp32
        kv_pages_ptr,     # (num_pages, Hk, page_bytes) uint8 (homogeneous P=16 pages)
        dc_slab_ptr,      # (num_pages, Hk, 2, D) fp16 (indexed by phys_anc = BT[b, anc_idx])
        block_table_ptr,  # (B, max_pages) int32
        seq_lens_ptr,     # (B,) int32
        cbk_ptr,
        cbv_ptr,
        s4d_shapes_ptr,
        mid_o_ptr,
        mid_lse_ptr,
        scale_log2,
        stride_qb, stride_qh,
        stride_pb, stride_ph,
        stride_db, stride_dh, stride_ds,
        stride_btb,
        stride_mob, stride_moh, stride_mos,
        stride_lb, stride_lh,
        num_pages,
        num_dc_pages,
        max_bt_cols,
        num_splits,
        K_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        PAGE_SIZE: tl.constexpr,
        MACRO_PERIOD: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        GPB: tl.constexpr,
        G_PER_KV: tl.constexpr,
        NQ_GROUPS: tl.constexpr,
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        K_MODE: tl.constexpr,
        V_MODE: tl.constexpr,
        K_HAS_HI: tl.constexpr,
        V_HAS_HI: tl.constexpr,
        ALG_2B: tl.constexpr,
        K_IS_S4D: tl.constexpr,
        V_IS_S4D: tl.constexpr,
    ):
        """P1 Causal Anchor-Page (P=16, M=4) Split-K Decode with causal ancestor DC inheritance."""
        NC: tl.constexpr = HEAD_DIM // 4
        K_ROW: tl.constexpr = HEAD_DIM * K_BITS // 8
        V_ROW: tl.constexpr = HEAD_DIM * V_BITS // 8

        pid_b = tl.program_id(0).to(tl.int64)
        pid_hg = tl.program_id(1).to(tl.int64)
        pid_s = tl.program_id(2).to(tl.int64)
        pid_kv = pid_hg // NQ_GROUPS
        pid_g = pid_hg % NQ_GROUPS

        seq_len = tl.load(seq_lens_ptr + pid_b)
        n_pages = (seq_len + PAGE_SIZE - 1) // PAGE_SIZE
        pages_per_split = (n_pages + num_splits - 1) // num_splits
        p_lo = pid_s.to(tl.int32) * pages_per_split
        p_hi = tl.minimum(p_lo + pages_per_split, n_pages)

        offs_c = tl.arange(0, NC)
        offs_t = tl.arange(0, PAGE_SIZE)
        g_local = pid_g * GPB + tl.arange(0, GPB)
        g_mask = g_local < G_PER_KV
        q_heads = (pid_kv * G_PER_KV + tl.minimum(g_local, G_PER_KV - 1)).to(tl.int64)

        m_i = tl.full((GPB,), -1.0e30, dtype=tl.float32)
        l_i = tl.zeros((GPB,), dtype=tl.float32)
        acc0 = tl.zeros((GPB, NC), dtype=tl.float32)
        acc1 = tl.zeros((GPB, NC), dtype=tl.float32)
        acc2 = tl.zeros((GPB, NC), dtype=tl.float32)
        acc3 = tl.zeros((GPB, NC), dtype=tl.float32)
        q_base = q_rot_ptr + pid_b * stride_qb + q_heads[:, None] * stride_qh
        np_i64 = tl.full((), 0, tl.int64) + num_pages
        ndc_i64 = tl.full((), 0, tl.int64) + num_dc_pages

        for page_idx in range(p_lo, p_hi):
            pos0 = page_idx * PAGE_SIZE
            pos = pos0 + offs_t
            valid = pos < seq_len

            bt_p_ok = (page_idx >= 0) & (page_idx < max_bt_cols)
            phys_page = tl.load(
                block_table_ptr + pid_b * stride_btb + page_idx.to(tl.int64),
                mask=bt_p_ok,
                other=-1,
            ).to(tl.int64)
            anc_idx = (page_idx // MACRO_PERIOD) * MACRO_PERIOD
            bt_a_ok = (anc_idx >= 0) & (anc_idx < max_bt_cols)
            phys_anc = tl.load(
                block_table_ptr + pid_b * stride_btb + anc_idx.to(tl.int64),
                mask=bt_a_ok,
                other=-1,
            ).to(tl.int64)
            page_ok = bt_p_ok & (phys_page >= 0) & (phys_page < np_i64)
            anc_ok = bt_a_ok & (phys_anc >= 0) & (phys_anc < ndc_i64)
            valid = valid & page_ok
            p_safe = tl.where(page_ok, phys_page, 0)
            a_safe = tl.where(anc_ok, phys_anc, 0)

            page_base = kv_pages_ptr + p_safe * stride_pb + pid_kv * stride_ph
            kmu_p = dc_slab_ptr + a_safe * stride_db + pid_kv * stride_dh + 0 * stride_ds
            vmu_p = dc_slab_ptr + a_safe * stride_db + pid_kv * stride_dh + 1 * stride_ds

            ksc_i16 = tl.load(
                (page_base + KSC_OFF).to(tl.pointer_type(tl.int16)) + offs_t,
                mask=valid,
                other=0,
            )
            vsc_i16 = tl.load(
                (page_base + VSC_OFF).to(tl.pointer_type(tl.int16)) + offs_t,
                mask=valid,
                other=0,
            )
            k_sc, k_gate = _decode_scale_gate(ksc_i16)
            v_sc, v_gate = _decode_scale_gate(vsc_i16)

            k_base = page_base + K_OFF
            dot0, mu0 = _key_group(q_base, k_base, cbk_ptr, s4d_shapes_ptr, kmu_p, valid, anc_ok, offs_t, offs_c,
                                   scale_log2, 0, K_BITS, K_ROW, HEAD_DIM, K_MODE, K_HAS_HI, ALG_2B, K_IS_S4D)
            dot1, mu1 = _key_group(q_base, k_base, cbk_ptr, s4d_shapes_ptr, kmu_p, valid, anc_ok, offs_t, offs_c,
                                   scale_log2, 1, K_BITS, K_ROW, HEAD_DIM, K_MODE, K_HAS_HI, ALG_2B, K_IS_S4D)
            dot2, mu2 = _key_group(q_base, k_base, cbk_ptr, s4d_shapes_ptr, kmu_p, valid, anc_ok, offs_t, offs_c,
                                   scale_log2, 2, K_BITS, K_ROW, HEAD_DIM, K_MODE, K_HAS_HI, ALG_2B, K_IS_S4D)
            dot3, mu3 = _key_group(q_base, k_base, cbk_ptr, s4d_shapes_ptr, kmu_p, valid, anc_ok, offs_t, offs_c,
                                   scale_log2, 3, K_BITS, K_ROW, HEAD_DIM, K_MODE, K_HAS_HI, ALG_2B, K_IS_S4D)
            dot_z = dot0 + dot1 + dot2 + dot3
            mu_z = mu0 + mu1 + mu2 + mu3
            logits = tl.where(
                valid[None, :],
                dot_z * k_sc[None, :] + tl.where(k_gate[None, :] > 0.0, mu_z[:, None], 0.0),
                -1.0e30,
            )

            m_new = tl.maximum(m_i, tl.max(logits, axis=1))
            alpha = tl.where((m_new > -1.0e29) & (m_new < 1.0e29), tl.math.exp2(m_i - m_new), 0.0)
            p = tl.where(
                valid[None, :] & (m_new[:, None] > -1.0e29) & (m_new[:, None] < 1.0e29),
                tl.math.exp2(logits - m_new[:, None]),
                0.0,
            )
            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

            v_base = page_base + V_OFF
            acc0 = _value_group(acc0, p, alpha, v_sc, v_gate, cbv_ptr, s4d_shapes_ptr, vmu_p, v_base, valid, anc_ok,
                                offs_t, offs_c, 0, V_BITS, V_ROW, HEAD_DIM, V_MODE, V_HAS_HI, ALG_2B, V_IS_S4D)
            acc1 = _value_group(acc1, p, alpha, v_sc, v_gate, cbv_ptr, s4d_shapes_ptr, vmu_p, v_base, valid, anc_ok,
                                offs_t, offs_c, 1, V_BITS, V_ROW, HEAD_DIM, V_MODE, V_HAS_HI, ALG_2B, V_IS_S4D)
            acc2 = _value_group(acc2, p, alpha, v_sc, v_gate, cbv_ptr, s4d_shapes_ptr, vmu_p, v_base, valid, anc_ok,
                                offs_t, offs_c, 2, V_BITS, V_ROW, HEAD_DIM, V_MODE, V_HAS_HI, ALG_2B, V_IS_S4D)
            acc3 = _value_group(acc3, p, alpha, v_sc, v_gate, cbv_ptr, s4d_shapes_ptr, vmu_p, v_base, valid, anc_ok,
                                offs_t, offs_c, 3, V_BITS, V_ROW, HEAD_DIM, V_MODE, V_HAS_HI, ALG_2B, V_IS_S4D)

        inv_l = (1.0 / tl.maximum(l_i, 1e-12))[:, None]
        mo_base = mid_o_ptr + pid_b * stride_mob + q_heads[:, None] * stride_moh + pid_s * stride_mos
        tl.store(mo_base + (offs_c * 4 + 0)[None, :], acc0 * inv_l, mask=g_mask[:, None])
        tl.store(mo_base + (offs_c * 4 + 1)[None, :], acc1 * inv_l, mask=g_mask[:, None])
        tl.store(mo_base + (offs_c * 4 + 2)[None, :], acc2 * inv_l, mask=g_mask[:, None])
        tl.store(mo_base + (offs_c * 4 + 3)[None, :], acc3 * inv_l, mask=g_mask[:, None])
        lse_addrs = mid_lse_ptr + pid_b * stride_lb + q_heads * stride_lh + pid_s
        tl.store(
            lse_addrs,
            tl.where(l_i > 0.0, m_i + tl.math.log2(tl.maximum(l_i, 1e-30)), -1.0e30),
            mask=g_mask,
        )


def decode_manifold_dual_band_torch(
    q_rot: torch.Tensor,
    q_post_rope: torch.Tensor,
    kv_sub: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    carrier: object,
    spec: Optional[RecordSpec] = None,
    *,
    pos_offsets: Optional[torch.Tensor] = None,
    codebooks: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    rv_t: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    out_dtype: Optional[torch.dtype] = torch.bfloat16,
    alg_2b: bool = False,
) -> torch.Tensor:
    """Pure-PyTorch reference for Dual-Band decode with FP64-anchored 2-FMA phase recurrence."""
    if _codec is None:
        raise RuntimeError("manifold_kv.codec is required for Dual-Band decode")
    rspec = RecordSpec.from_config(spec)
    if q_rot.dim() == 4:
        q_rot = q_rot[:, 0]
    if q_post_rope.dim() == 4:
        q_post_rope = q_post_rope[:, 0]
    B, Hq, D = q_rot.shape
    if D != rspec.head_dim:
        raise ValueError(f"q_rot head_dim={D} does not match spec {rspec.head_dim}")
    Hkv = kv_sub.shape[-2]
    g = _gqa_group(Hq, Hkv)
    if B == 0:
        out_e = torch.empty((0, Hq, D), device=q_rot.device, dtype=torch.float32)
        return out_e if out_dtype is None else out_e.to(out_dtype)
    bt, sl, _ = _normalize_bt_and_sl(block_table, seq_lens, B, q_rot.device, dtype=torch.int64)
    sc = (1.0 / math.sqrt(D)) if scale is None else float(scale)
    alg = bool(alg_2b) and rspec.k_bits == 2 and rspec.v_bits == 2 and not rspec.k_use_s4d and not rspec.v_use_s4d
    k_all, v_all = dequant_subblocks_torch(kv_sub, rspec, codebooks, alg_2b=alg)
    k_all = k_all.reshape(-1, Hkv, rspec.sub_blk, D)
    v_all = v_all.reshape(-1, Hkv, rspec.sub_blk, D)
    qf = q_rot.float().reshape(B, Hkv, g, D)
    q_pr = q_post_rope.float().reshape(B, Hkv, g, D)
    rv_f = rv_t.to(device=q_rot.device, dtype=torch.float32) if rv_t is not None else None

    outs = []
    for b in range(B):
        L = int(sl[b].item())
        if L <= 0:
            outs.append(torch.zeros(Hq, D, device=q_rot.device, dtype=torch.float32))
            continue
        base_off = 0 if pos_offsets is None else int(pos_offsets.reshape(-1)[b].item())
        k, valid_tok = _tokens_from_blocks(k_all, bt[b], L, rspec, return_valid=True)
        v = _tokens_from_blocks(v_all, bt[b], L, rspec)
        if not bool(valid_tok.any().item()):
            out_rot = torch.zeros(Hq, D, device=q_rot.device, dtype=torch.float32)
        else:
            logits = torch.einsum("hgd,thd->hgt", qf[b], k)
            # Re-anchor in FP64 at every sub-block base so recurrence steps only 0..sub_blk-1
            dz_chunks = []
            for pos0 in range(0, L, rspec.sub_blk):
                tlen = min(rspec.sub_blk, L - pos0)
                dz_chunks.append(
                    _codec.phase_recurrence_carrier_logits(q_pr[b], base_off + pos0, tlen, carrier)
                )
            delta_z = torch.cat(dz_chunks, dim=-1)  # [Hkv, g, L]
            tot_logits = (logits + delta_z) * sc
            tot_logits = tot_logits.masked_fill(~valid_tok.view(1, 1, -1), float("-inf"))
            p = torch.softmax(tot_logits, dim=-1)
            out_rot = torch.einsum("hgt,thd->hgd", p, v).reshape(Hq, D)
            if rv_f is not None:
                out_rot = out_rot @ rv_f
        outs.append(out_rot)
    out = torch.stack(outs, dim=0)
    return out if out_dtype is None else out.to(out_dtype)


def decode_manifold_dual_band(
    q_rot: torch.Tensor,
    q_post_rope: torch.Tensor,
    kv_sub: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    carrier: object,
    cfg: Optional[object] = None,
    *,
    spec: Optional[RecordSpec] = None,
    pos_offsets: Optional[torch.Tensor] = None,
    codebooks: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    rv_t: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    tile_t: int = 64,
    num_splits: Optional[int] = None,
    out_dtype: Optional[torch.dtype] = torch.bfloat16,
    force_torch: bool = False,
    max_seq_len: Optional[int] = None,
) -> torch.Tensor:
    """Fused Split-K Dual-Band decode (Triton GPU with FP64-anchored 2-FMA phase doubling or PyTorch)."""
    rspec = RecordSpec.from_config(spec if spec is not None else cfg)
    if q_rot.dim() == 4:
        q_rot = q_rot[:, 0]
    if q_post_rope.dim() == 4:
        q_post_rope = q_post_rope[:, 0]
    M_fast = int(getattr(carrier, "num_fast_pairs", 0))
    if M_fast == 0:
        return decode_manifold_v2(
            q_rot, kv_sub, block_table, seq_lens, spec=rspec,
            codebooks=codebooks, rv_t=rv_t, scale=scale, tile_t=tile_t,
            num_splits=num_splits, out_dtype=out_dtype, force_torch=force_torch,
            max_seq_len=max_seq_len,
        )
    if tile_t > rspec.sub_blk and rspec.sub_blk in (16, 32, 64):
        tile_t = rspec.sub_blk
    if (
        force_torch
        or not triton_usable()
        or not _is_gpu_tensor(q_rot)
        or not _device_supports_fp64(q_rot.device)
        or tile_t not in (16, 32, 64)
        or (rspec.sub_blk % tile_t) != 0
        or M_fast > 16
        or _codec is None
    ):
        return decode_manifold_dual_band_torch(
            q_rot, q_post_rope, kv_sub, block_table, seq_lens, carrier, rspec,
            pos_offsets=pos_offsets, codebooks=codebooks, rv_t=rv_t, scale=scale,
            out_dtype=out_dtype,
        )

    B, Hq, D = q_rot.shape
    if D != rspec.head_dim:
        raise ValueError(f"q_rot head_dim={D} does not match spec {rspec.head_dim}")
    Hkv = kv_sub.shape[-2]
    g = _gqa_group(Hq, Hkv)
    dev = q_rot.device
    is_xpu = _is_xpu_device(dev)
    target_dt, _ = _resolve_out_dtype(out_dtype)
    if B == 0:
        return torch.empty((0, Hq, D), device=dev, dtype=target_dt)

    kv8 = (
        kv_sub
        if (kv_sub.dtype == torch.uint8 and kv_sub.stride(-1) == 1)
        else kv_sub.contiguous().view(torch.uint8)
    )
    if kv8.shape[-1] != rspec.record_bytes:
        raise ValueError(
            f"record must be {rspec.record_bytes} B for {rspec}, got {kv8.shape[-1]}"
        )
    if kv8.dim() == 4:
        stride_cb, stride_cs, stride_ch = kv8.stride(0), kv8.stride(1), kv8.stride(2)
        num_kv_blks = int(kv8.shape[0])
    elif kv8.dim() == 3:
        s_sub, s_h = kv8.stride(0), kv8.stride(1)
        stride_cs, stride_cb, stride_ch = s_sub, s_sub * rspec.n_sub, s_h
        num_kv_blks = int(kv8.shape[0]) // max(1, rspec.n_sub)
    else:
        raise ValueError(f"kv_sub must be 3D or 4D uint8, got shape {tuple(kv8.shape)}")

    M_pad = 1
    while M_pad < M_fast:
        M_pad *= 2
    sc = (1.0 / math.sqrt(D)) if scale is None else float(scale)
    scale_log2 = sc * LOG2E

    q_pr = q_post_rope.float().reshape(B, Hkv, g, D)
    get_dt = getattr(carrier, "get_device_tensors", None)
    if callable(get_dt):
        cf_dev, _, idx_dev, _ = get_dt(dev)
        cf = cf_dev.to(dtype=torch.float32)
        pair_idx = idx_dev
    else:
        cf = carrier.c_fast.to(device=dev, dtype=torch.float32)
        active = carrier.active_mask.to(device=dev).view(-1, 1, 1)
        cf = torch.where(active, cf, torch.zeros_like(cf))
        pair_idx = carrier.fast_pair_indices
    q_re, q_im = _codec._extract_rope_pairs(
        q_pr, pair_idx, carrier.rotary_dim, is_neox_style=carrier.is_neox_style
    )
    c_re = cf[None, :, None, :, 0]
    c_im = cf[None, :, None, :, 1]

    a_m = torch.zeros((B, Hq, M_pad), dtype=torch.float32, device=dev)
    b_m = torch.zeros((B, Hq, M_pad), dtype=torch.float32, device=dev)
    a_m[:, :, :M_fast] = ((q_re * c_re + q_im * c_im) * scale_log2).reshape(B, Hq, M_fast)
    b_m[:, :, :M_fast] = ((-q_re * c_im + q_im * c_re) * scale_log2).reshape(B, Hq, M_fast)

    omega_f64, cos_pow, sin_pow = _get_dual_band_carrier_pow_tensors(carrier, M_fast, M_pad, dev)

    poff = (
        torch.zeros((B,), dtype=torch.int64, device=dev)
        if pos_offsets is None
        else pos_offsets.reshape(B).to(device=dev, dtype=torch.int64).contiguous()
    )

    custom_cb = codebooks is not None
    cbk, cbv = codebooks if codebooks is not None else (None, None)
    cbk = _as_lut(default_codebook(rspec.k_bits, dev) if cbk is None else cbk, device=dev)
    cbv = _as_lut(default_codebook(rspec.v_bits, dev) if cbv is None else cbv, device=dev)
    s4d_shapes = _get_s4d_shapes_f32_u32(dev)

    qf = q_rot.float().contiguous()
    bt, sl, max_bt_cols = _normalize_bt_and_sl(block_table, seq_lens, B, dev, dtype=torch.int32)
    if max_seq_len is not None:
        max_len = int(max_seq_len)
    elif _is_graph_capturing(dev):
        max_len = max_bt_cols * rspec.block_size
    else:
        max_len = int(sl.max().item()) if sl.numel() else 0
    n_tiles = max(1, (max_len + tile_t - 1) // tile_t)
    gpb, nq_groups = _gpb_and_groups(g)
    ns = _choose_splits_v2(
        B, Hkv, nq_groups, n_tiles, max_len, num_splits, dev, Hq=Hq, head_dim=D
    )
    mid_o = torch.empty((B, Hq, ns, D), device=dev, dtype=torch.float32)
    mid_lse = torch.empty((B, Hq, ns), device=dev, dtype=torch.float32)

    off = record_layout(rspec)
    k_mode, v_mode = _mode_code(rspec.k_mode), _mode_code(rspec.v_mode)
    launch_kw: Dict[str, object] = {"num_warps": 4}
    stg = _safe_num_stages(dev, 2)
    if stg is not None:
        launch_kw["num_stages"] = stg

    with _device_ctx(dev):
        _mkv_v4_dual_band_decode_kernel[(B, Hkv * nq_groups, ns)](
            qf, a_m, b_m, omega_f64, cos_pow, sin_pow, kv8, bt, sl, poff, cbk, cbv, s4d_shapes, mid_o, mid_lse,
            scale_log2,
            qf.stride(0), qf.stride(1),
            a_m.stride(0), a_m.stride(1),
            stride_cb, stride_cs, stride_ch,
            bt.stride(0),
            mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
            mid_lse.stride(0), mid_lse.stride(1),
            num_kv_blks,
            max_bt_cols,
            ns,
            K_OFF=off["k_codes"][0],
            V_OFF=off["v_codes"][0],
            KSC_OFF=off["k_sc"][0],
            VSC_OFF=off["v_sc"][0],
            KMU_OFF=off["k_mu"][0],
            VMU_OFF=off["v_mu"][0],
            BLOCK_SIZE=rspec.block_size,
            SUB_BLK=rspec.sub_blk,
            HEAD_DIM=D,
            TILE_T=tile_t,
            M_PAD=M_pad,
            GPB=gpb,
            G_PER_KV=g,
            NQ_GROUPS=nq_groups,
            K_BITS=rspec.k_bits,
            V_BITS=rspec.v_bits,
            K_MODE=k_mode,
            V_MODE=v_mode,
            K_HAS_HI=1 if _needs_hi(rspec.k_bits) and k_mode == 0 else 0,
            V_HAS_HI=1 if _needs_hi(rspec.v_bits) and v_mode == 0 else 0,
            ALG_2B=1 if (not custom_cb and rspec.k_bits == 2 and rspec.v_bits == 2 and not rspec.k_use_s4d and not rspec.v_use_s4d) else 0,
            K_IS_S4D=1 if rspec.k_use_s4d else 0,
            V_IS_S4D=1 if rspec.v_use_s4d else 0,
            **launch_kw,
        )
    return _run_combine_and_unrot(mid_o, mid_lse, rv_t, out_dtype, combine_warps=4)


def decode_manifold_causal_anchor_torch(
    q_rot: torch.Tensor,
    kv_pages: torch.Tensor,   # [num_pages, Hkv, page_bytes] uint8
    dc_slab: torch.Tensor,    # [num_pages, Hkv, 2, D] fp16
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    anchor_cfg: object,
    *,
    codebooks: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    rv_t: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    out_dtype: Optional[torch.dtype] = torch.bfloat16,
) -> torch.Tensor:
    """Pure-PyTorch reference for P1 Causal Anchor-Page (``P=16, M=4``) paged decode."""
    if q_rot.dim() == 4:
        q_rot = q_rot[:, 0]
    B, Hq, D = q_rot.shape
    if D != int(anchor_cfg.head_dim):
        raise ValueError(f"q_rot head_dim={D} does not match anchor_cfg.head_dim={anchor_cfg.head_dim}")
    if kv_pages.dim() != 3 or kv_pages.shape[-1] != int(anchor_cfg.page_bytes):
        raise ValueError(
            f"kv_pages must be [num_pages, Hkv, {anchor_cfg.page_bytes}], got {tuple(kv_pages.shape)}"
        )
    Hkv = kv_pages.shape[-2]
    g = _gqa_group(Hq, Hkv)
    if B == 0:
        out_e = torch.empty((0, Hq, D), device=q_rot.device, dtype=torch.float32)
        return out_e if out_dtype is None else out_e.to(out_dtype)
    P = int(anchor_cfg.page_size)
    M = int(anchor_cfg.macro_period)
    offs = anchor_cfg.page_payload_layout()
    sc = (1.0 / math.sqrt(D)) if scale is None else float(scale)
    num_phys_pages = int(kv_pages.shape[0])
    num_dc_pages = int(dc_slab.shape[0])
    bt, sl, max_bt_cols = _normalize_bt_and_sl(block_table, seq_lens, B, q_rot.device, dtype=torch.int64)

    cbk, cbv = codebooks if codebooks is not None else (None, None)
    if cbk is None:
        cbk = default_codebook(anchor_cfg.k_bits, q_rot.device)
    else:
        cbk = _as_lut(cbk, device=q_rot.device)
    if cbv is None:
        cbv = default_codebook(anchor_cfg.v_bits, q_rot.device)
    else:
        cbv = _as_lut(cbv, device=q_rot.device)
    k_mode = _default_pack_mode(anchor_cfg.k_bits)
    v_mode = _default_pack_mode(anchor_cfg.v_bits)

    qf = q_rot.float().reshape(B, Hkv, g, D)
    rv_f = rv_t.to(device=q_rot.device, dtype=torch.float32) if rv_t is not None else None
    outs = []
    for b in range(B):
        L = int(sl[b].item())
        if L <= 0:
            outs.append(torch.zeros(Hq, D, device=q_rot.device, dtype=torch.float32))
            continue
        n_pages = (L + P - 1) // P
        ks, vs, valids = [], [], []
        for p_idx in range(n_pages):
            phys_p = int(bt[b, p_idx].item()) if p_idx < max_bt_cols else -1
            if phys_p < 0 or phys_p >= num_phys_pages:
                ks.append(torch.zeros((P, Hkv, D), device=q_rot.device, dtype=torch.float32))
                vs.append(torch.zeros((P, Hkv, D), device=q_rot.device, dtype=torch.float32))
                valids.append(torch.zeros((P,), device=q_rot.device, dtype=torch.bool))
                continue
            anc_idx = (p_idx // M) * M
            phys_a = int(bt[b, anc_idx].item()) if anc_idx < max_bt_cols else -1
            raw_p = kv_pages[phys_p]  # [Hkv, page_bytes]
            k_raw = raw_p[:, offs["k_codes"][0] : offs["k_codes"][1]].reshape(Hkv, P, anchor_cfg.k_pack_bytes)
            v_raw = raw_p[:, offs["v_codes"][0] : offs["v_codes"][1]].reshape(Hkv, P, anchor_cfg.v_pack_bytes)
            k_sc, k_g = unpack_scale_gate_torch(
                raw_p[:, offs["k_sc"][0] : offs["k_sc"][1]].contiguous().view(torch.uint16).reshape(Hkv, P)
            )
            v_sc, v_g = unpack_scale_gate_torch(
                raw_p[:, offs["v_sc"][0] : offs["v_sc"][1]].contiguous().view(torch.uint16).reshape(Hkv, P)
            )
            if 0 <= phys_a < num_dc_pages:
                k_mu = dc_slab[phys_a, :, 0, :].to(device=q_rot.device, dtype=torch.float32)  # [Hkv, D]
                v_mu = dc_slab[phys_a, :, 1, :].to(device=q_rot.device, dtype=torch.float32)
            else:
                k_mu = torch.zeros((Hkv, D), device=q_rot.device, dtype=torch.float32)
                v_mu = torch.zeros((Hkv, D), device=q_rot.device, dtype=torch.float32)
            if anchor_cfg.k_use_s4d:
                kq = _deq_s4d_2b_torch(k_raw, D)
            else:
                kq = cbk.float()[unpack_codes_torch(k_raw, anchor_cfg.k_bits, D, k_mode)]
            if anchor_cfg.v_use_s4d:
                vq = _deq_s4d_2b_torch(v_raw, D)
            else:
                vq = cbv.float()[unpack_codes_torch(v_raw, anchor_cfg.v_bits, D, v_mode)]
            k_p = (kq * k_sc.unsqueeze(-1) + torch.where(k_g.unsqueeze(-1) > 0.0, k_mu.unsqueeze(1), 0.0)).transpose(0, 1)
            v_p = (vq * v_sc.unsqueeze(-1) + torch.where(v_g.unsqueeze(-1) > 0.0, v_mu.unsqueeze(1), 0.0)).transpose(0, 1)
            ks.append(k_p)
            vs.append(v_p)
            valids.append(torch.ones((P,), device=q_rot.device, dtype=torch.bool))
        valid_tok = torch.cat(valids, dim=0)[:L]  # [L] bool
        if not bool(valid_tok.any().item()):
            out_rot = torch.zeros(Hq, D, device=q_rot.device, dtype=torch.float32)
        else:
            k_tok = torch.cat(ks, dim=0)[:L]  # [L, Hkv, D]
            v_tok = torch.cat(vs, dim=0)[:L]
            logits = torch.einsum("hgd,thd->hgt", qf[b], k_tok) * sc
            logits = logits.masked_fill(~valid_tok.view(1, 1, -1), float("-inf"))
            p = torch.softmax(logits, dim=-1)
            out_rot = torch.einsum("hgt,thd->hgd", p, v_tok).reshape(Hq, D)
            if rv_f is not None:
                out_rot = out_rot @ rv_f
        outs.append(out_rot)
    out = torch.stack(outs, dim=0)
    return out if out_dtype is None else out.to(out_dtype)


def decode_manifold_causal_anchor(
    q_rot: torch.Tensor,
    kv_pages: torch.Tensor,
    dc_slab: torch.Tensor,
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    anchor_cfg: object,
    *,
    codebooks: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    rv_t: Optional[torch.Tensor] = None,
    scale: Optional[float] = None,
    num_splits: Optional[int] = None,
    out_dtype: Optional[torch.dtype] = torch.bfloat16,
    force_torch: bool = False,
    max_seq_len: Optional[int] = None,
) -> torch.Tensor:
    """P1 Causal Anchor-Page (``P=16, M=4``) Split-K Decode (Triton GPU or PyTorch fallback)."""
    if q_rot.dim() == 4:
        q_rot = q_rot[:, 0]
    if force_torch or not triton_usable() or not _is_gpu_tensor(q_rot):
        return decode_manifold_causal_anchor_torch(
            q_rot, kv_pages, dc_slab, block_table, seq_lens, anchor_cfg,
            codebooks=codebooks, rv_t=rv_t, scale=scale, out_dtype=out_dtype,
        )
    B, Hq, D = q_rot.shape
    if D != int(anchor_cfg.head_dim):
        raise ValueError(f"q_rot head_dim={D} does not match anchor_cfg.head_dim={anchor_cfg.head_dim}")
    if kv_pages.dim() != 3 or kv_pages.shape[-1] != int(anchor_cfg.page_bytes):
        raise ValueError(
            f"kv_pages must be [num_pages, Hkv, {anchor_cfg.page_bytes}], got {tuple(kv_pages.shape)}"
        )
    Hkv = kv_pages.shape[-2]
    g = _gqa_group(Hq, Hkv)
    dev = q_rot.device
    is_xpu = _is_xpu_device(dev)
    P = int(anchor_cfg.page_size)
    M = int(anchor_cfg.macro_period)
    target_dt, _ = _resolve_out_dtype(out_dtype)
    if B == 0:
        return torch.empty((0, Hq, D), device=dev, dtype=target_dt)

    kv8 = (
        kv_pages
        if (kv_pages.dtype == torch.uint8 and kv_pages.stride(-1) == 1)
        else kv_pages.contiguous().view(torch.uint8)
    )
    dc16 = dc_slab.to(device=dev, dtype=torch.float16).contiguous()
    custom_cb = codebooks is not None
    cbk, cbv = codebooks if codebooks is not None else (None, None)
    cbk = _as_lut(default_codebook(anchor_cfg.k_bits, dev) if cbk is None else cbk, device=dev)
    cbv = _as_lut(default_codebook(anchor_cfg.v_bits, dev) if cbv is None else cbv, device=dev)
    s4d_shapes = _get_s4d_shapes_f32_u32(dev)

    qf = q_rot.float().contiguous()
    bt, sl, max_bt_cols = _normalize_bt_and_sl(block_table, seq_lens, B, dev, dtype=torch.int32)
    num_pages = int(kv8.shape[0])
    num_dc_pages = int(dc16.shape[0])
    if max_seq_len is not None:
        max_len = int(max_seq_len)
    elif _is_graph_capturing(dev):
        max_len = max_bt_cols * P
    else:
        max_len = int(sl.max().item()) if sl.numel() else 0
    n_pages = max(1, (max_len + P - 1) // P)
    gpb, nq_groups = _gpb_and_groups(g)
    ns = _choose_splits_v2(
        B, Hkv, nq_groups, n_pages, max_len, num_splits, dev, Hq=Hq, head_dim=D
    )
    mid_o = torch.empty((B, Hq, ns, D), device=dev, dtype=torch.float32)
    mid_lse = torch.empty((B, Hq, ns), device=dev, dtype=torch.float32)

    offs = anchor_cfg.page_payload_layout()
    sc = (1.0 / math.sqrt(D)) if scale is None else float(scale)
    k_mode = _mode_code(_default_pack_mode(anchor_cfg.k_bits))
    v_mode = _mode_code(_default_pack_mode(anchor_cfg.v_bits))
    launch_kw: Dict[str, object] = {"num_warps": 4}
    stg = _safe_num_stages(dev, 2)
    if stg is not None:
        launch_kw["num_stages"] = stg

    with _device_ctx(dev):
        _mkv_v4_causal_anchor_decode_kernel[(B, Hkv * nq_groups, ns)](
            qf, kv8, dc16, bt, sl, cbk, cbv, s4d_shapes, mid_o, mid_lse,
            sc * LOG2E,
            qf.stride(0), qf.stride(1),
            kv8.stride(0), kv8.stride(1),
            dc16.stride(0), dc16.stride(1), dc16.stride(2),
            bt.stride(0),
            mid_o.stride(0), mid_o.stride(1), mid_o.stride(2),
            mid_lse.stride(0), mid_lse.stride(1),
            num_pages,
            num_dc_pages,
            max_bt_cols,
            ns,
            K_OFF=offs["k_codes"][0],
            V_OFF=offs["v_codes"][0],
            KSC_OFF=offs["k_sc"][0],
            VSC_OFF=offs["v_sc"][0],
            PAGE_SIZE=P,
            MACRO_PERIOD=M,
            HEAD_DIM=D,
            GPB=gpb,
            G_PER_KV=g,
            NQ_GROUPS=nq_groups,
            K_BITS=anchor_cfg.k_bits,
            V_BITS=anchor_cfg.v_bits,
            K_MODE=k_mode,
            V_MODE=v_mode,
            K_HAS_HI=1 if _needs_hi(anchor_cfg.k_bits) and k_mode == 0 else 0,
            V_HAS_HI=1 if _needs_hi(anchor_cfg.v_bits) and v_mode == 0 else 0,
            ALG_2B=1 if (not custom_cb and anchor_cfg.k_bits == 2 and anchor_cfg.v_bits == 2 and not anchor_cfg.k_use_s4d and not anchor_cfg.v_use_s4d) else 0,
            K_IS_S4D=1 if anchor_cfg.k_use_s4d else 0,
            V_IS_S4D=1 if anchor_cfg.v_use_s4d else 0,
            **launch_kw,
        )
    return _run_combine_and_unrot(mid_o, mid_lse, rv_t, out_dtype, combine_warps=4)


def triton_unpack_5bit(
    kc_raw: torch.Tensor,
    k_mu: torch.Tensor,
    k_sc: torch.Tensor,
    cb: torch.Tensor,
    fp16_scales: bool = True,
    *,
    gated: bool = False,
    evict_first: bool = True,
) -> torch.Tensor:
    """Dequantise v1-style 5-bit contiguous-stream rows to ``[..., D]`` FP32.

    ``kc_raw`` is ``[..., NG*5]`` uint8 with ``NG = D//8`` five-byte groups (values
    0..7 of each group packed little-endian at 5 bits each).  ``fp16_scales=False``
    reads the v1 FP8-E4M3 payloads; the parameter is otherwise ignored because v2
    stores FP16 scale words.
    """
    del fp16_scales  # v2 always stores FP16 scale words; FP8 payloads are converted
    pack = kc_raw.shape[-1]
    if pack % 5:
        raise ValueError(f"5-bit rows must be a multiple of 5 bytes, got {pack}")
    ng = pack // 5
    D = ng * 8
    kc, mu, sc, cb_f, prefix, m_tot, use_gate = _legacy_inputs(
        kc_raw, k_mu, k_sc, cb, pack, gated
    )
    if m_tot == 0:
        return torch.empty((*prefix, D), dtype=torch.float32, device=kc_raw.device)
    if triton_usable() and _is_gpu_tensor(kc_raw):
        out = torch.empty((m_tot, D), dtype=torch.float32, device=kc_raw.device)
        is_xpu = _is_xpu_device(kc_raw.device)
        lkw: Dict[str, object] = {} if is_xpu else {"num_stages": 1}
        with _device_ctx(kc_raw.device):
            _mkv_legacy_unpack_5bit_row[(m_tot,)](
                kc, mu, sc, cb_f, out, m_tot,
                D=D, NG=ng, GATED=1 if use_gate else 0,
                EVICT_FIRST=1 if (evict_first and not is_xpu) else 0,
                **lkw,
            )
    else:  # pure-PyTorch fallback: same little-endian 5-byte stream
        p = kc.reshape(m_tot, ng, 5).to(torch.int64)
        stream = (
            p[..., 0]
            | (p[..., 1] << 8)
            | (p[..., 2] << 16)
            | (p[..., 3] << 24)
            | (p[..., 4] << 32)
        )
        i = torch.arange(8, device=kc.device, dtype=torch.int64)
        codes = ((stream[..., None] >> (5 * i)) & 31).reshape(m_tot, D)
        sc_f, gate_f = unpack_scale_gate_torch(sc.view(torch.uint16))
        if not use_gate:
            gate_f = torch.ones_like(gate_f)
        out = cb_f.float()[codes] * sc_f[:, None] + gate_f[:, None] * mu.float()[:, None]
    return out.view(*prefix, D)

