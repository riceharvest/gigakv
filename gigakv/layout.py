"""ManifoldKV **v2** (B=64 sub-block) paged KV-cache layout, presets and bit-packing.

This module is the single source of truth for *where the bytes go*.  It contains no
quantiser math (that is :mod:`manifold_kv.codec`) and no GPU code (that is
:mod:`manifold_kv.kernels`).

Physical layout
===============
The vLLM KV cache is a ``uint8`` tensor of shape ``(num_blocks, block_size,
num_kv_heads, slot_size)``.  It is viewed zero-copy as ``(num_blocks * n_sub,
num_kv_heads, sub_bytes)`` with ``sub_block = 64`` (v2 always uses ``B = 64``) and
``sub_bytes = sub_block * slot_size``.  Every byte below is *per KV head*; the v2
layout is head-major and planar inside one ``(physical_sub_block, kv_head)``
buffer::

    offset 0                              field
    -------------------------------------------------------  -------------------------------
    k_codes : sub_block * (D * k_bits // 8) B    ``[sub_block, D*k_bits//8]`` uint8 code rows
    v_codes : sub_block * (D * v_bits // 8) B    ``[sub_block, D*v_bits//8]`` uint8 code rows
    k_sc    : sub_block * 2 B                    uint16 per token: bit 15 = DC gate g_t^K,
                                                 bits 0..14 = positive FP16 scale s_t^K
    v_sc    : sub_block * 2 B                    same, for V
    k_mu    : D * 2 B                            FP16 rotated sub-block DC mean mu_b^K
    v_mu    : D * 2 B                            FP16 rotated sub-block DC mean mu_b^V
    -------------------------------------------------------  -------------------------------
    total   : sub_block * (k_pack + v_pack + 4) + 4 * D bytes

Note what is *not* there, and why that is the whole point of v2:

* **No per-token mean.**  ``mu_b`` is one FP16 vector per 64-token sub-block, i.e.
  ``2*D/sub_block`` B per token per side instead of the 2 B (FP16) or 1 B (FP8) of a
  per-token mean.  At ``D=128, B=64`` that is 4 B/head/token per side.
* **No extra gate byte.**  The per-token 1-bit DC gate ``g_t`` rides in the sign bit
  of the FP16 scale, which is free because a magnitude scale is non-negative.  A
  reader that ignores bit 15 therefore sees ``|s_t|`` only and degrades gracefully.
* **No FP8 anything.**  Scales and DC means are FP16, which is what makes 5-bit
  presets feasible at all (FP8 E4M3 cannot represent the sub-0.01 scales of a
  5-bit Lloyd-Max residual).

Byte accounting (BF16 baseline is ``4 * D`` B per head per token = 512 B at D=128)::

    preset              D=128 B/head/tok   bpw     vs BF16   D=256 B/head/tok
    manifold_1b1b             44.0         1.375    11.636x         84.0
    manifold_2b1b             60.0         1.875     8.533x        116.0
    manifold_2b2b             76.0         2.375     6.737x        148.0
    manifold_3b2b             92.0         2.875     5.565x        180.0
    manifold_3b3b            108.0         3.375     4.741x        212.0
    manifold_4b2b            108.0         3.375     4.741x        212.0
    manifold_4b3b            124.0         3.875     4.129x        244.0
    manifold_4b4b            140.0         4.375     3.657x        276.0
    manifold_5b4b_fp16       156.0         4.875     3.282x        308.0
    manifold_5b5b_fp16       172.0         5.375     2.977x        340.0

``manifold_4b2b`` is the headline asymmetric preset: 4-bit Keys, 2-bit Values,
**108.0 B/head/token at D=128 = 3.375 bpw = 4.7407x** over BF16 KV.

Code packing
============
``k_codes`` / ``v_codes`` store Lloyd-Max indices (ascending codebook order,
``0 .. 2**bits - 1``) with **no wasted bits**:

* ``bits in {1, 2, 3, 4}``: contiguous LSB-first bit stream, code ``i`` occupies bits
  ``[i*bits, (i+1)*bits)`` of the row.  For 2 and 4 bits this is exactly the upstream
  nibble layout (``c0 | c1<<2 | c2<<4 | c3<<6`` and ``c0 | c1<<4``).
* ``bits == 5``: magnitude/sign split, ``mag4[D/2] | sgn1[D/8]``, where the low four
  bits of a code index are its magnitude *rank* and bit 4 is the sign
  (``c < 16`` negative, ``c >= 16`` positive).  Same byte count as the bit stream
  (``D*5/8``) but keeps 5-bit decode nibble-addressable, matching the upstream v2
  kernels.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Dict, Optional, Tuple

import torch

__all__ = [
    "CODEC_VERSION",
    "DEFAULT_HEAD_DIM",
    "DEFAULT_PRESET",
    "NUM_EXACT_SINKS",
    "SCALE_BYTES",
    "SUB_BLOCK",
    "TIER_K4V4",
    "TIER_K4V2",
    "TIER_K2V2",
    "CausalAnchorConfig",
    "GigaKVConfig",
    "MLALayoutConfig",
    "ManifoldKVConfig",
    "NestedLayoutConfig",
    "PRESETS",
    "StateTierLayoutConfig",
    "NoPEHighGainPolicy",
    "detect_nope_high_gain_sensitivity",
    "bytes_per_head_per_token",
    "dc_subblock_size",
    "get_preset",
    "is_symmetric",
    "pack_indices",
    "packed_bytes",
    "slot_size",
    "subblock_layout",
    "subblock_nbytes",
    "unpack_indices",
    # v1 spellings kept so older call sites keep importing; identical semantics for
    # 1..4-bit widths (see the module docstring for the 5-bit layout difference).
    "pack_codes",
    "unpack_codes",
]

CODEC_VERSION = "manifoldkv-v2"
SUB_BLOCK = 64          # v2 sub-block size: fixed, not a tuning knob
NUM_EXACT_SINKS = 4     # positions 0..3 stay exact BF16 in the serving layer
SCALE_BYTES = 2         # FP16 magnitude + 1 sign-bit DC gate
DEFAULT_HEAD_DIM = 128
SUPPORTED_BITS = (1, 2, 3, 4, 5)

# Manifold-Nested (2-plane S4D-2b + S4D-2b) precision tiers
TIER_K4V4 = 0  # Plane 0 + Plane 1-K + Plane 1-V (144 B/h/t at D=128)
TIER_K4V2 = 1  # Plane 0 + Plane 1-K             (110 B/h/t at D=128)
TIER_K2V2 = 2  # Plane 0 only                    ( 76 B/h/t at D=128)


@dataclass(frozen=True)
class ManifoldKVConfig:
    """One ManifoldKV v2 preset: bit widths, geometry and scale-estimator flags.

    The first three fields are positional so a preset reads like
    ``ManifoldKVConfig("manifold_4b2b", 4, 2)``.

    Attributes:
        name: preset / KV-cache dtype name, e.g. ``"manifold_4b2b"``.
        k_bits: Lloyd-Max bits per Key coordinate (1..5).
        v_bits: Lloyd-Max bits per Value coordinate (1..5); may differ from
            ``k_bits`` — that is what "asymmetric" means here.
        head_dim: attention head width ``D`` in elements.  Powers of two >= 8.
        sub_block: tokens per DC sub-block.  v2 fixes this at 64; smaller values
            only exist for unit tests with tiny blocks.
        num_exact_sinks: leading tokens kept in exact BF16 by the serving layer.
            Costs no bytes here, it is bookkeeping for the caller.
        use_dc_gate: store the 0-byte sign-bit DC gate ``g_t`` per token.
        use_proj_exact: Key scale from Prop. 1, ``s_t* = ||y||^2 / <q, y>``.
        v_use_proj_exact: Value scale from Prop. 3, ``<q, y> / ||q||^2`` (OLS).
        k_unbiased / v_unbiased: divide the OLS scale by ``1 - delta_bits`` to
            cancel Lloyd-Max MSE shrinkage.  Only consulted on the OLS branch —
            an exact projection scale needs no debiasing, so the default preset
            sets ``use_proj_exact=True`` *and* ``k_unbiased=True`` without the two
            interacting.
        rotation_seed: seed of the frozen Haar rotation; the decoder must agree.
    """

    name: str
    k_bits: int
    v_bits: int
    head_dim: int = DEFAULT_HEAD_DIM
    sub_block: int = SUB_BLOCK
    num_exact_sinks: int = NUM_EXACT_SINKS
    use_dc_gate: bool = True
    use_proj_exact: bool = True
    v_use_proj_exact: bool = False
    k_unbiased: bool = True
    v_unbiased: bool = False
    rotation_seed: int = 1337
    k_use_s4d: bool = False
    v_use_s4d: bool = False

    def __post_init__(self) -> None:
        for field_name, bits in (("k_bits", self.k_bits), ("v_bits", self.v_bits)):
            if bits not in SUPPORTED_BITS:
                raise ValueError(
                    f"{field_name}={bits} unsupported; ManifoldKV v2 supports "
                    f"{SUPPORTED_BITS}"
                )
        if self.k_use_s4d and self.k_bits != 2:
            raise ValueError(f"k_use_s4d requires k_bits=2, got {self.k_bits}")
        if self.v_use_s4d and self.v_bits != 2:
            raise ValueError(f"v_use_s4d requires v_bits=2, got {self.v_bits}")
        D = self.head_dim
        if D < 8 or (D & (D - 1)) != 0:
            raise ValueError(f"head_dim must be a power of two >= 8, got {D}")
        sb = self.sub_block
        if sb < 1 or (sb & (sb - 1)) != 0:
            raise ValueError(f"sub_block must be a power of two, got {sb}")
        if self.name != self.name.lower():
            raise ValueError(f"preset name must be lower case, got {self.name!r}")

    @property
    def uses_s4d(self) -> bool:
        """True if either Key or Value plane uses Signed-4D 16-shape (S4D-2b)."""
        return bool(self.k_use_s4d or self.v_use_s4d)

    # ---------------------------------------------------------------- geometry
    @property
    def k_pack_bytes(self) -> int:
        """Bytes of packed Key codes per token per head."""
        return (self.head_dim * self.k_bits) // 8

    @property
    def v_pack_bytes(self) -> int:
        """Bytes of packed Value codes per token per head."""
        return (self.head_dim * self.v_bits) // 8

    @property
    def dc_bytes_per_subblock(self) -> int:
        """4 * D: FP16 mu_b for K and V, one vector each per sub-block."""
        return 4 * self.head_dim

    @property
    def scale_bytes(self) -> int:
        """2 B per side per token: FP16 magnitude + sign-bit gate."""
        return SCALE_BYTES

    @property
    def bytes_per_head_per_token(self) -> float:
        """Grown bytes per KV head per token, DC means amortised over ``sub_block``.

        At ``head_dim=128, sub_block=64`` this is 108.0 for ``manifold_4b2b``.
        """
        return float(self.bytes_per_head_per_token_at(self.head_dim, self.sub_block))

    @property
    def bits_per_weight(self) -> float:
        """Payload bits per stored KV element (K and V together)."""
        return self.bytes_per_head_per_token * 8.0 / (2.0 * self.head_dim)

    @property
    def compression_ratio(self) -> float:
        """Bytes saved vs BF16 K+V (``4 * head_dim`` B) at this geometry."""
        return (4.0 * self.head_dim) / self.bytes_per_head_per_token

    @property
    def is_symmetric(self) -> bool:
        return self.k_bits == self.v_bits

    def bytes_per_head_per_token_at(
        self, head_dim: Optional[int] = None, sub_block: Optional[int] = None
    ) -> int:
        """Integer byte count at an explicit ``(D, B)`` geometry."""
        D = self.head_dim if head_dim is None else int(head_dim)
        B = self.sub_block if sub_block is None else int(sub_block)
        if D <= 0 or D % 8:
            raise ValueError(f"head_dim must be a positive multiple of 8, got {D}")
        if B <= 0:
            raise ValueError(f"sub_block must be > 0, got {B}")
        per_token = (
            (D * self.k_bits) // 8
            + (D * self.v_bits) // 8
            + 2 * self.scale_bytes
        )
        dc_per_token = -(-(4 * D) // B)  # ceil(4D / B): FP16 K and V DC means
        return per_token + dc_per_token

    def bytes_per_head_per_token_float(
        self, head_dim: Optional[int] = None, sub_block: Optional[int] = None
    ) -> float:
        """Same as :meth:`bytes_per_head_per_token_at` without the ceil on DC bytes."""
        D = self.head_dim if head_dim is None else int(head_dim)
        B = self.sub_block if sub_block is None else int(sub_block)
        if D <= 0 or D % 8:
            raise ValueError(f"head_dim must be a positive multiple of 8, got {D}")
        if B <= 0:
            raise ValueError(f"sub_block must be > 0, got {B}")
        per_token = (D * self.k_bits) // 8 + (D * self.v_bits) // 8 + 2 * self.scale_bytes
        return float(per_token) + 4.0 * D / B

    def subblock_bytes(
        self, head_dim: Optional[int] = None, sub_block: Optional[int] = None
    ) -> int:
        """Total bytes of one ``(physical_sub_block, kv_head)`` buffer."""
        layout = self.subblock_layout(head_dim=head_dim, sub_block=sub_block)
        return layout["total"][1]

    def subblock_layout(
        self, head_dim: Optional[int] = None, sub_block: Optional[int] = None
    ) -> Dict[str, Tuple[int, int]]:
        """Byte ``[start, end)`` of every field inside one planar sub-block buffer."""
        D = self.head_dim if head_dim is None else int(head_dim)
        B = self.sub_block if sub_block is None else int(sub_block)
        return subblock_layout(D, self, sub_blk=B)

    def slot_size(self, block_size: int = 256, head_dim: Optional[int] = None) -> int:
        """Per-(token, head) bytes a paged cache must reserve, 4-byte aligned."""
        return slot_size(self.head_dim if head_dim is None else head_dim, self, block_size)

    def with_geometry(
        self, head_dim: Optional[int] = None, sub_block: Optional[int] = None
    ) -> "ManifoldKVConfig":
        """Return a copy pinned to a concrete ``(D, B)`` geometry."""
        upd: Dict[str, int] = {}
        if head_dim is not None:
            upd["head_dim"] = int(head_dim)
        if sub_block is not None:
            upd["sub_block"] = int(sub_block)
        return replace(self, **upd) if upd else self


#: Canonical alias for :class:`ManifoldKVConfig`.
GigaKVConfig = ManifoldKVConfig

#: Clean default preset for GigaKV 0.5+.
DEFAULT_PRESET = "giga_5b5b"

#: Shipped presets.  Primary ``giga_*`` presets and 1:1 backward-compatible
#: ``manifold_*`` aliases are both accepted by the plugin and vLLM backend.
PRESETS: Dict[str, ManifoldKVConfig] = {
    "giga_2b2b": ManifoldKVConfig("giga_2b2b", 2, 2),
    "giga_s4d_2b2b": ManifoldKVConfig(
        "giga_s4d_2b2b", 2, 2, k_use_s4d=True, v_use_s4d=True
    ),
    "giga_3b2b": ManifoldKVConfig("giga_3b2b", 3, 2),
    "giga_3b3b": ManifoldKVConfig("giga_3b3b", 3, 3),
    "giga_4b2b": ManifoldKVConfig("giga_4b2b", 4, 2),
    "giga_4b_s4d2b": ManifoldKVConfig(
        "giga_4b_s4d2b", 4, 2, k_use_s4d=False, v_use_s4d=True
    ),
    "giga_4b3b": ManifoldKVConfig("giga_4b3b", 4, 3),
    "giga_4b4b": ManifoldKVConfig("giga_4b4b", 4, 4),
    "giga_5b4b_fp16": ManifoldKVConfig("giga_5b4b_fp16", 5, 4),
    "giga_5b5b": ManifoldKVConfig("giga_5b5b", 5, 5),
    "giga_5b5b_fp16": ManifoldKVConfig("giga_5b5b_fp16", 5, 5),
    "manifold_1b1b": ManifoldKVConfig("manifold_1b1b", 1, 1),
    "manifold_2b1b": ManifoldKVConfig("manifold_2b1b", 2, 1),
    "manifold_2b2b": ManifoldKVConfig("manifold_2b2b", 2, 2),
    "manifold_s4d_2b2b": ManifoldKVConfig(
        "manifold_s4d_2b2b", 2, 2, k_use_s4d=True, v_use_s4d=True
    ),
    "manifold_3b2b": ManifoldKVConfig("manifold_3b2b", 3, 2),
    "manifold_3b3b": ManifoldKVConfig("manifold_3b3b", 3, 3),
    "manifold_4b2b": ManifoldKVConfig("manifold_4b2b", 4, 2),
    "manifold_4b_s4d2b": ManifoldKVConfig(
        "manifold_4b_s4d2b", 4, 2, k_use_s4d=False, v_use_s4d=True
    ),
    "manifold_4b3b": ManifoldKVConfig("manifold_4b3b", 4, 3),
    "manifold_4b4b": ManifoldKVConfig("manifold_4b4b", 4, 4),
    "manifold_5b4b_fp16": ManifoldKVConfig("manifold_5b4b_fp16", 5, 4),
    "manifold_5b5b_fp16": ManifoldKVConfig("manifold_5b5b_fp16", 5, 5),
}


_PRESET_PREFIX_ALIASES: Tuple[Tuple[str, str], ...] = (
    ("manifold_kv_", "manifold_"),
    ("manifoldkv_", "manifold_"),
    ("giga_kv_", "giga_"),
    ("gigakv_", "giga_"),
    ("mkv_", "manifold_"),
    ("gkv_", "giga_"),
)

_PRESET_EXACT_ALIASES: Dict[str, str] = {
    "manifold_5b5b": "manifold_5b5b_fp16",
    "giga_5b4b": "giga_5b4b_fp16",
    "manifold_5b4b": "manifold_5b4b_fp16",
}


def normalize_preset_name(name: str) -> str:
    """Canonicalize any GigaKV / ManifoldKV preset alias (#269 P1-5, #272 P1-3, #286 P1-1)."""
    if not isinstance(name, str):
        raise TypeError(f"preset name must be str, got {type(name).__name__}")
    key = name.strip().lower().replace("-", "_")
    for alias, canon in _PRESET_PREFIX_ALIASES:
        if key.startswith(alias):
            key = canon + key[len(alias) :]
            break
    return _PRESET_EXACT_ALIASES.get(key, key)


def get_preset(name: str) -> ManifoldKVConfig:
    """Look up a preset by KV-cache dtype name (case- and alias-insensitive)."""
    key = normalize_preset_name(str(name))
    try:
        return PRESETS[key]
    except KeyError:
        raise ValueError(
            f"unknown ManifoldKV dtype {name!r}; valid presets: {sorted(PRESETS)}"
        ) from None


def is_symmetric(config: "ManifoldKVConfig | str") -> bool:
    """True when K and V use the same bit width."""
    cfg = get_preset(config) if isinstance(config, str) else config
    return cfg.k_bits == cfg.v_bits


# --------------------------------------------------------------------- geometry
def dc_subblock_size(block_size: int) -> int:
    """Largest v2 DC sub-block (<= 64) that divides ``block_size``.

    64 for every production block size (64, 128, 256, ...); 32/16 only for the tiny
    blocks used in unit tests.
    """
    bs = int(block_size)
    if bs <= 0:
        raise ValueError(f"block_size must be > 0, got {block_size}")
    for sb in (64, 32, 16):
        if bs >= sb and bs % sb == 0:
            return sb
    return bs


def subblock_layout(
    head_dim: int, config: "ManifoldKVConfig", sub_blk: int = SUB_BLOCK
) -> Dict[str, Tuple[int, int]]:
    """Byte ``[start, end)`` offsets inside ONE planar ``(phys_sub, kv_head)`` buffer.

    Field order is code-first so that a decode kernel reads four contiguous
    ``k_codes`` rows per stride; ``k_mu``/``v_mu`` come last because they are shared
    by all 64 tokens of the sub-block.
    """
    head_dim = int(head_dim)
    sub_blk = int(sub_blk)
    if head_dim <= 0 or head_dim % 8:
        raise ValueError(f"ManifoldKV requires positive head_dim % 8 == 0, got {head_dim}")
    if sub_blk <= 0:
        raise ValueError(f"ManifoldKV requires sub_blk > 0, got {sub_blk}")
    k_pack = (head_dim * config.k_bits) // 8
    v_pack = (head_dim * config.v_bits) // 8
    out: Dict[str, Tuple[int, int]] = {}
    offset = 0
    for field, size in (
        ("k_codes", sub_blk * k_pack),
        ("v_codes", sub_blk * v_pack),
        ("k_sc", sub_blk * config.scale_bytes),
        ("v_sc", sub_blk * config.scale_bytes),
        ("k_mu", 2 * head_dim),
        ("v_mu", 2 * head_dim),
    ):
        out[field] = (offset, offset + size)
        offset += size
    out["total"] = (0, offset)
    return out


def subblock_nbytes(
    head_dim: int, config: "ManifoldKVConfig", sub_blk: int = SUB_BLOCK
) -> int:
    """Bytes of one planar ``(phys_sub, kv_head)`` buffer, i.e. ``B * slot_size``."""
    return subblock_layout(head_dim, config, sub_blk=sub_blk)["total"][1]


def bytes_per_head_per_token(
    config: "ManifoldKVConfig",
    head_dim: Optional[int] = None,
    sub_block: Optional[int] = None,
) -> float:
    """Module-level form of :attr:`ManifoldKVConfig.bytes_per_head_per_token`."""
    return float(
        config.bytes_per_head_per_token_at(head_dim=head_dim, sub_block=sub_block)
    )


def slot_size(
    head_dim: int,
    config: "ManifoldKVConfig",
    block_size: int = 256,
) -> int:
    """Per-(token, head) byte reservation of a paged cache, rounded up to 4 B.

    ``block_size`` only selects the DC sub-block (``dc_subblock_size``); the v2
    layout itself is always ``B = 64`` for production block sizes.
    """
    sub_blk = dc_subblock_size(block_size)
    raw = subblock_layout(head_dim, config, sub_blk=sub_blk)["total"][1]
    per_token = -(-raw // sub_blk)
    return ((per_token + 3) // 4) * 4


# ------------------------------------------------------------------- bit packing
def packed_bytes(count: int, bits: int) -> int:
    """Byte length of ``count`` codes at ``bits`` each (``ceil(count*bits/8)``)."""
    return -(-(int(count) * int(bits)) // 8)


def _check_bits(bits: int) -> int:
    bits = int(bits)
    if bits not in SUPPORTED_BITS:
        raise ValueError(f"unsupported bit width {bits}; expected {SUPPORTED_BITS}")
    return bits


def _mag_sign_split(bits: int, count: int) -> Tuple[int, int]:
    """(magnitude nibble bytes, sign bit bytes) of the 5-bit split layout."""
    if bits != 5:
        return 0, 0
    if count % 8:
        raise ValueError(
            f"5-bit magnitude/sign packing needs count % 8 == 0, got {count}"
        )
    return count // 2, count // 8


def pack_indices(codes: torch.Tensor, bits: int) -> torch.Tensor:
    """Bit-pack integer codes ``[..., count]`` into ``[..., count*bits//8]`` uint8.

    No wasted bits, no padding bits for any ``count`` that is a multiple of 8 (which
    every ``head_dim`` here is).  Layout as documented in the module docstring:
    LSB-first contiguous for 1..4 bits, magnitude/sign split for 5 bits.

    Args:
        codes: integer tensor, values in ``0 .. 2**bits - 1``, last dim = ``count``.
        bits: 1..5.

    Returns:
        ``uint8`` tensor of shape ``codes.shape[:-1] + (packed_bytes(count, bits),)``.
    """
    bits = _check_bits(bits)
    if codes.shape[-1] == 0:
        return torch.zeros(
            (*codes.shape[:-1], 0), dtype=torch.uint8, device=codes.device
        )
    count = int(codes.shape[-1])
    if bits == 5 and count % 8:
        raise ValueError(
            f"5-bit magnitude/sign packing needs count % 8 == 0, got {count}"
        )
    mask = (1 << bits) - 1
    c = codes.to(torch.int64) & mask
    if bits == 5:
        # code index is ascending: c < 16 negative, c >= 16 positive. Re-express as
        # (rank, sign) so the sign nibble is byte-addressable.
        is_neg = c < 16
        mag = torch.where(is_neg, 15 - c, c - 16).to(torch.int64)
        mag_pairs = mag.reshape(*mag.shape[:-1], count // 2, 2)
        mag4 = (mag_pairs[..., 0] | (mag_pairs[..., 1] << 4)).to(torch.uint8)
        sign_groups = is_neg.to(torch.int64).reshape(*is_neg.shape[:-1], count // 8, 8)
        sgn1 = torch.zeros(
            (*sign_groups.shape[:-1],), dtype=torch.int64, device=codes.device
        )
        for i in range(8):
            sgn1 = sgn1 | (sign_groups[..., i] << i)
        return torch.cat([mag4, sgn1.to(torch.uint8)], dim=-1).contiguous()

    nbytes = packed_bytes(count, bits)
    out = torch.zeros((*c.shape[:-1], nbytes), dtype=torch.int64, device=codes.device)
    if out.numel() == 0:
        return out.to(torch.uint8)
    flat = out.reshape(-1, nbytes)  # view: in-place index_add_ writes through
    bit_pos = torch.arange(count, device=codes.device, dtype=torch.int64) * bits
    for j in range(bits):
        global_bit = bit_pos + j
        byte_idx = global_bit // 8
        value = ((c >> j) & 1).reshape(-1, count) << (global_bit % 8)
        flat.index_add_(1, byte_idx, value)
    return out.to(torch.uint8).contiguous()


def unpack_indices(
    packed: torch.Tensor, bits: int, count: Optional[int] = None
) -> torch.Tensor:
    """Inverse of :func:`pack_indices` -> ``[..., count]`` int64 codes.

    Args:
        packed: ``uint8`` tensor, last dim = ``count * bits // 8``.
        bits: 1..5.
        count: number of codes; defaults to ``packed.shape[-1] * 8 // bits``.
    """
    bits = _check_bits(bits)
    count = (int(packed.shape[-1]) * 8) // bits if count is None else int(count)
    if count == 0:
        return torch.zeros(
            (*packed.shape[:-1], 0), dtype=torch.int64, device=packed.device
        )
    p = packed.to(torch.int64)
    if bits == 5:
        mag_n, sgn_n = _mag_sign_split(bits, count)
        if p.shape[-1] < mag_n + sgn_n:
            raise ValueError(
                f"5-bit split needs {mag_n + sgn_n} bytes for {count} codes, "
                f"got {p.shape[-1]}"
            )
        mag4 = p[..., :mag_n]
        sgn1 = p[..., mag_n : mag_n + sgn_n]
        pairs = torch.stack((mag4 & 0x0F, (mag4 >> 4) & 0x0F), dim=-1)
        mag = pairs.reshape(*mag4.shape[:-1], count)
        sign_groups = torch.stack([(sgn1 >> i) & 1 for i in range(8)], dim=-1)
        is_neg = sign_groups.reshape(*sgn1.shape[:-1], count).to(torch.bool)
        return torch.where(is_neg, 15 - mag, 16 + mag)

    nbytes = packed_bytes(count, bits)
    if p.shape[-1] < nbytes:
        raise ValueError(
            f"{bits}-bit stream needs {nbytes} bytes for {count} codes, "
            f"got {p.shape[-1]}"
        )
    bit_pos = torch.arange(count, device=p.device, dtype=torch.int64) * bits
    out = torch.zeros((*p.shape[:-1], count), dtype=torch.int64, device=p.device)
    for j in range(bits):
        global_bit = bit_pos + j
        byte_idx = global_bit // 8
        shift = global_bit % 8
        gathered = p.index_select(-1, byte_idx.clamp_(max=p.shape[-1] - 1))
        out = out | (((gathered >> shift) & 1) << j)
    return out


# v1 spellings, same semantics for 1..4-bit widths; `unpack_codes` keeps the old
# (buf, bits, head_dim) argument order.
pack_codes = pack_indices


def unpack_codes(buf: torch.Tensor, bits: int, head_dim: int = DEFAULT_HEAD_DIM) -> torch.Tensor:
    """Deprecated alias of :func:`unpack_indices` with the v1 argument order."""
    return unpack_indices(buf, bits, count=int(head_dim))


# ---------------------------------------------------------------------------
# ManifoldKV v4 Layouts: Causal Anchor-Page (P=16), Manifold-Nested (2-Plane),
# Weight-Absorbed MLA, and StateTier INT8 Recurrent Checkpoints
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CausalAnchorConfig:
    """P1 Causal Anchor-Page DC geometry (default ``P=16, M=4``).

    Every physical page in the KV pool is 100% homogeneous and stores ONLY
    ``(k_codes, v_codes, k_sc, v_sc)`` for ``page_size`` tokens. Every
    ``macro_period``-th logical page (``page_idx % macro_period == 0``) is an
    *anchor page* whose rotated FP16 DC mean ``(k_mu, v_mu)`` is computed
    strictly from its own non-sink tokens and stored in a tiny fixed DC sideband
    slab (``4 * D`` B per anchor page). Follower pages causally inherit the
    anchor DC mean gated by bit-15 ``g_t``, achieving exact ``4 * D / (P * M)``
    DC amortization (4 B/h/t at ``D=128, P=16, M=4``) and 100% APC prefix
    invariance at ``P``-token granularity.
    """

    head_dim: int = DEFAULT_HEAD_DIM
    k_bits: int = 2
    v_bits: int = 2
    page_size: int = 16
    macro_period: int = 4
    k_use_s4d: bool = False
    v_use_s4d: bool = False
    num_exact_sinks: int = NUM_EXACT_SINKS
    use_dc_gate: bool = True
    use_proj_exact: bool = True
    v_use_proj_exact: bool = False
    rotation_seed: int = 1337

    def __post_init__(self) -> None:
        for fname, bits in (("k_bits", self.k_bits), ("v_bits", self.v_bits)):
            if bits not in SUPPORTED_BITS:
                raise ValueError(f"{fname}={bits} unsupported; expected {SUPPORTED_BITS}")
        if self.k_use_s4d and self.k_bits != 2:
            raise ValueError(f"k_use_s4d requires k_bits=2, got {self.k_bits}")
        if self.v_use_s4d and self.v_bits != 2:
            raise ValueError(f"v_use_s4d requires v_bits=2, got {self.v_bits}")
        if self.head_dim < 8 or (self.head_dim & (self.head_dim - 1)) != 0:
            raise ValueError(f"head_dim must be a power of two >= 8, got {self.head_dim}")
        if self.page_size < 1 or (self.page_size & (self.page_size - 1)) != 0:
            raise ValueError(f"page_size must be a power of two, got {self.page_size}")
        if self.macro_period < 1:
            raise ValueError(f"macro_period must be >= 1, got {self.macro_period}")
        if (self.page_size * (self.k_pack_bytes + self.v_pack_bytes)) % 2 != 0:
            raise ValueError(
                f"CausalAnchorConfig requires 2-byte aligned scale offsets "
                f"(page_size={self.page_size}, k_pack={self.k_pack_bytes}, v_pack={self.v_pack_bytes})"
            )

    @classmethod
    def from_preset(
        cls,
        preset: "ManifoldKVConfig | str",
        page_size: int = 16,
        macro_period: int = 4,
    ) -> "CausalAnchorConfig":
        cfg = get_preset(preset) if isinstance(preset, str) else preset
        return cls(
            head_dim=cfg.head_dim,
            k_bits=cfg.k_bits,
            v_bits=cfg.v_bits,
            page_size=page_size,
            macro_period=macro_period,
            k_use_s4d=cfg.k_use_s4d,
            v_use_s4d=cfg.v_use_s4d,
            num_exact_sinks=cfg.num_exact_sinks,
            use_dc_gate=cfg.use_dc_gate,
            use_proj_exact=cfg.use_proj_exact,
            v_use_proj_exact=cfg.v_use_proj_exact,
            rotation_seed=cfg.rotation_seed,
        )

    @property
    def k_pack_bytes(self) -> int:
        return (self.head_dim * self.k_bits) // 8

    @property
    def v_pack_bytes(self) -> int:
        return (self.head_dim * self.v_bits) // 8

    @property
    def dc_slab_bytes(self) -> int:
        """Bytes of one anchor DC entry per head (FP16 ``k_mu`` + ``v_mu``)."""
        return 4 * self.head_dim

    def page_payload_layout(self) -> Dict[str, Tuple[int, int]]:
        """Byte ``[start, end)`` offsets inside ONE homogeneous ``(phys_page, kv_head)`` buffer."""
        P = self.page_size
        o = 0
        out: Dict[str, Tuple[int, int]] = {}
        for name, sz in (
            ("k_codes", P * self.k_pack_bytes),
            ("v_codes", P * self.v_pack_bytes),
            ("k_sc", P * SCALE_BYTES),
            ("v_sc", P * SCALE_BYTES),
        ):
            out[name] = (o, o + sz)
            o += sz
        out["total"] = (0, o)
        return out

    @property
    def page_bytes(self) -> int:
        """Bytes per head of one homogeneous physical page (excluding anchor DC slab)."""
        return self.page_payload_layout()["total"][1]

    @property
    def bytes_per_head_per_token(self) -> float:
        """Exact amortized wire rate including the anchor DC slab."""
        per_tok = self.k_pack_bytes + self.v_pack_bytes + 2 * SCALE_BYTES
        dc_amort = float(self.dc_slab_bytes) / float(self.page_size * self.macro_period)
        return float(per_tok) + dc_amort

    @property
    def compression_ratio(self) -> float:
        return (4.0 * self.head_dim) / self.bytes_per_head_per_token

    def anchor_page_index(self, logical_page_idx: int) -> int:
        """Causal ancestor anchor page index ``<= logical_page_idx``."""
        if logical_page_idx < 0:
            raise ValueError(f"logical_page_idx must be >= 0, got {logical_page_idx}")
        return (logical_page_idx // self.macro_period) * self.macro_period

    def is_anchor_page(self, logical_page_idx: int) -> bool:
        """True iff ``logical_page_idx`` owns an anchor DC entry."""
        if logical_page_idx < 0:
            raise ValueError(f"logical_page_idx must be >= 0, got {logical_page_idx}")
        return (logical_page_idx % self.macro_period) == 0


@dataclass(frozen=True)
class NestedLayoutConfig:
    """P2 Native 2-plane ``Manifold-Nested`` (``S4D-2b + S4D-2b``) layout.

    Plane 0 is wire-identical to ``manifold_s4d_2b2b`` (76 B/h/t at ``D=128, B=64``).
    Plane 1-K and Plane 1-V live in physically separable buffers (34 B/h/t each),
    enabling O(1) in-place 3-tier demotion:
      - ``TIER_K4V4 (0)``: 144 B/h/t (3.556x)
      - ``TIER_K4V2 (1)``: 110 B/h/t (4.655x, frees Plane 1-V)
      - ``TIER_K2V2 (2)``:  76 B/h/t (6.737x, frees Plane 1-K & 1-V)
    """

    head_dim: int = DEFAULT_HEAD_DIM
    sub_block: int = SUB_BLOCK
    num_exact_sinks: int = NUM_EXACT_SINKS
    use_dc_gate: bool = True
    rotation_seed: int = 1337

    def __post_init__(self) -> None:
        if self.head_dim < 8 or (self.head_dim & (self.head_dim - 1)) != 0:
            raise ValueError(f"head_dim must be a power of two >= 8, got {self.head_dim}")
        if self.sub_block < 1:
            raise ValueError(f"sub_block must be >= 1, got {self.sub_block}")

    @property
    def s4d_row_bytes(self) -> int:
        return self.head_dim // 4

    def plane0_layout(self) -> Dict[str, Tuple[int, int]]:
        """Byte offsets inside one Plane-0 ``(sub_block, head)`` buffer."""
        B = self.sub_block
        D = self.head_dim
        row = self.s4d_row_bytes
        o = 0
        out: Dict[str, Tuple[int, int]] = {}
        for name, sz in (
            ("k_codes0", B * row),
            ("v_codes0", B * row),
            ("k_sc0", B * SCALE_BYTES),
            ("v_sc0", B * SCALE_BYTES),
            ("k_mu", 2 * D),
            ("v_mu", 2 * D),
        ):
            out[name] = (o, o + sz)
            o += sz
        out["total"] = (0, o)
        return out

    def plane1_side_layout(self) -> Dict[str, Tuple[int, int]]:
        """Byte offsets inside one separable Plane-1-K or Plane-1-V buffer."""
        B = self.sub_block
        row = self.s4d_row_bytes
        o = 0
        out: Dict[str, Tuple[int, int]] = {}
        for name, sz in (
            ("codes1", B * row),
            ("sc1", B * SCALE_BYTES),
        ):
            out[name] = (o, o + sz)
            o += sz
        out["total"] = (0, o)
        return out

    @property
    def plane0_bytes(self) -> int:
        return self.plane0_layout()["total"][1]

    @property
    def plane1_side_bytes(self) -> int:
        return self.plane1_side_layout()["total"][1]

    def bytes_per_head_per_token(self, tier: int = TIER_K4V4) -> float:
        """Exact wire rate at the given precision tier (``0=K4V4, 1=K4V2, 2=K2V2``)."""
        p0 = float(self.plane0_bytes) / float(self.sub_block)
        p1 = float(self.plane1_side_bytes) / float(self.sub_block)
        if tier == TIER_K4V4:
            return p0 + 2.0 * p1
        if tier == TIER_K4V2:
            return p0 + p1
        if tier == TIER_K2V2:
            return p0
        raise ValueError(f"unknown nested tier {tier!r}; expected 0 (K4V4), 1 (K4V2), or 2 (K2V2)")

    def compression_ratio(self, tier: int = TIER_K4V4) -> float:
        return (4.0 * self.head_dim) / self.bytes_per_head_per_token(tier)


@dataclass(frozen=True)
class MLALayoutConfig:
    """P3 Weight-Absorbed ``ManifoldKV-MLA`` layout for shared NoPE latent + decoupled RoPE key.

    Default geometry matches DeepSeek-V3/R1/V4 & Kimi-K3:
      - Shared latent ``c_KV`` in ``R^512`` (NoPE -> 0 online rotation when absorbed into
        ``W_DKV, W_UK, W_UV``; 0 Dirichlet attenuation; single per-token FP16 scale ``s_t``
        compatible with both ``QK^T`` and ``PV``).
      - Decoupled RoPE key ``k_R`` in ``R^64`` (4-bit ManifoldKV or FP8 E4M3).
    """

    latent_dim: int = 512
    rope_dim: int = 64
    latent_bits: int = 2
    rope_bits: int = 4
    sub_block: int = SUB_BLOCK
    latent_use_s4d: bool = True
    rope_fp8: bool = False
    use_dc_gate: bool = True
    rotation_seed: int = 1337

    def __post_init__(self) -> None:
        if self.latent_dim < 8 or (self.latent_dim & (self.latent_dim - 1)) != 0:
            raise ValueError(f"latent_dim must be a power of two >= 8, got {self.latent_dim}")
        if self.rope_dim < 0 or (self.rope_dim > 0 and self.rope_dim % 8 != 0):
            raise ValueError(f"rope_dim must be 0 or a multiple of 8, got {self.rope_dim}")
        if self.rope_dim > 0 and not self.rope_fp8 and (self.rope_dim & (self.rope_dim - 1)) != 0:
            raise ValueError(
                f"MLALayoutConfig with rope_fp8=False requires power-of-two rope_dim for rotation, got {self.rope_dim}"
            )
        if self.latent_bits not in SUPPORTED_BITS:
            raise ValueError(f"latent_bits={self.latent_bits} unsupported")
        if self.latent_use_s4d and self.latent_bits != 2:
            raise ValueError("latent_use_s4d requires latent_bits=2")
        if not self.rope_fp8 and self.rope_bits not in SUPPORTED_BITS:
            raise ValueError(f"rope_bits={self.rope_bits} unsupported")
        if self.sub_block < 1 or (self.sub_block & (self.sub_block - 1)) != 0:
            raise ValueError(f"sub_block must be a power of two, got {self.sub_block}")

    @property
    def latent_bytes_per_token(self) -> float:
        codes = (self.latent_dim * self.latent_bits) // 8
        dc = (2.0 * self.latent_dim) / float(self.sub_block)
        return float(codes + SCALE_BYTES) + dc

    @property
    def rope_bytes_per_token(self) -> float:
        if self.rope_dim == 0:
            return 0.0
        if self.rope_fp8:
            # FP8 E4M3 payload + 1 FP16 per-token scale
            return float(self.rope_dim + SCALE_BYTES)
        codes = (self.rope_dim * self.rope_bits) // 8
        dc = (2.0 * self.rope_dim) / float(self.sub_block)
        return float(codes + SCALE_BYTES) + dc

    @property
    def bytes_per_token(self) -> float:
        """Total compressed MLA KV cache bytes per token across ALL heads."""
        return self.latent_bytes_per_token + self.rope_bytes_per_token

    @property
    def bf16_bytes_per_token(self) -> float:
        return float(2 * (self.latent_dim + self.rope_dim))

    @property
    def compression_ratio(self) -> float:
        return self.bf16_bytes_per_token / self.bytes_per_token


@dataclass(frozen=True)
class StateTierLayoutConfig:
    """P3 ``StateTier`` (arXiv:2612.07603) resting INT8 GDN/Mamba recurrent-state checkpoint.

    Active running recurrent states remain in exact FP32/BF16; resting/APC-cached
    snapshots quantize along the **value axis** to INT8 with per-value-channel FP16
    scales (``H * D_v * 2`` B), achieving ~4x compression vs FP32 state checkpoints.
    """

    num_heads: int
    key_dim: int
    value_dim: int

    def __post_init__(self) -> None:
        if self.num_heads < 1 or self.key_dim < 1 or self.value_dim < 1:
            raise ValueError(
                f"num_heads/key_dim/value_dim must be >= 1, got "
                f"({self.num_heads}, {self.key_dim}, {self.value_dim})"
            )

    @property
    def fp32_bytes(self) -> int:
        return 4 * self.num_heads * self.key_dim * self.value_dim

    @property
    def checkpoint_bytes(self) -> int:
        """INT8 state payload + FP16 per-value-channel scales."""
        return self.num_heads * self.key_dim * self.value_dim + 2 * self.num_heads * self.value_dim

    @property
    def compression_ratio(self) -> float:
        return float(self.fp32_bytes) / float(self.checkpoint_bytes)


@dataclass(frozen=True)
class NoPEHighGainPolicy:
    """ManifoldKV v5 NoPE / High-Gain Erasure-Zeroing Guard policy.

    On NoPE layers (``rope_theta == 0``) or high post-QK-norm gain layers
    (``gain_index = qk_scale_factor^2 * (gqa_ratio / 8) * (128 / head_dim) > 4.0``,
    e.g., ``Glimmer-1.5-30B`` at ``30x``):
      - skips fast-band RoPE phase ALU on NoPE layers (``skip_fast_band_phase_alu=True``),
      - enforces exact erasure-zeroing scales ``s_t*`` / ``c_b*`` (``BitsAreCheap``),
      - locks global NoPE / high-gain Keys at ``>= 4`` bits (``min_key_bits=4``).
    """

    is_nope: bool
    is_high_gain: bool
    gain_index: float
    skip_fast_band_phase_alu: bool
    enforce_erasure_zeroing: bool
    min_key_bits: int
    max_demote_tier: int


def detect_nope_high_gain_sensitivity(
    rope_theta: Optional[float],
    qk_scale_factor: float = 1.0,
    gqa_ratio: float = 8.0,
    head_dim: int = DEFAULT_HEAD_DIM,
    *,
    high_gain_threshold: float = 4.0,
) -> NoPEHighGainPolicy:
    """Compute the ManifoldKV v5 NoPE / High-Gain Erasure-Zeroing policy for a layer.

    ``gain_index = gamma^2 * (gqa_ratio / 8.0) * (128.0 / head_dim)``.
    Non-finite inputs fail closed (``is_high_gain=True``) so NaN/Inf cannot silently
    disable high-gain key protection.
    """
    raw_hd = float(head_dim)
    gamma = float(qk_scale_factor)
    raw_gqa = float(gqa_ratio)
    thresh = float(high_gain_threshold)
    rope_finite = (rope_theta is None) or math.isfinite(float(rope_theta))
    is_nope = (
        rope_theta is not None
        and rope_finite
        and float(rope_theta) == 0.0
    )
    inputs_finite = (
        rope_finite
        and math.isfinite(raw_hd)
        and raw_hd > 0.0
        and math.isfinite(gamma)
        and gamma > 0.0
        and math.isfinite(raw_gqa)
        and raw_gqa > 0.0
        and math.isfinite(thresh)
    )
    if not inputs_finite:
        gain_index = float("inf")
        is_high_gain = True
    else:
        hd = max(1.0, raw_hd)
        gqa = max(1.0, raw_gqa)
        gain_index = (gamma * gamma) * (gqa / 8.0) * (128.0 / hd)
        is_high_gain = (not math.isfinite(gain_index)) or (gain_index > thresh)
    protect_keys = is_nope or is_high_gain
    return NoPEHighGainPolicy(
        is_nope=is_nope,
        is_high_gain=is_high_gain,
        gain_index=gain_index,
        skip_fast_band_phase_alu=is_nope,
        enforce_erasure_zeroing=protect_keys,
        min_key_bits=4 if protect_keys else 2,
        max_demote_tier=TIER_K4V2 if protect_keys else TIER_K2V2,
    )
