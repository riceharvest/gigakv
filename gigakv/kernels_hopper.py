"""Hopper (sm90) / Blackwell (sm100) FP8-MMA fused decode kernels for ManifoldKV v2 & v3.

Implements Theorems 8b, 8c, 9b, and 10b verbatim:
  - Planar B=64 sub-blocks loaded with coalesced vector loads directly into registers.
  - Zero-LUT 2-op algebraic FMA unpack for 2-bit scalar, 32-byte L1-line FP8 codebook
    unpack for 4-bit scalar, and zero-table Conway–Sloane algebraic decode for E8 Voronoi.
  - Unpacks normalized residuals directly into ``float8_e4m3fn`` for native Hopper FP8
    Tensor Cores (``tl.dot`` -> ``GMMA``/``HMMA`` with ``BLOCK_H >= 16``), while keeping
    per-token FP16 scales ``s_t`` and gated FP16 rotated DC ``g_t * mu_b`` in exact FP32.
  - Adaptive Split-K: saturates all 132 H100 SMs at ``B=1`` and collapses to ``splits=1``
    at high batch ``B >= 64`` (zero split-K workspace blowup up to ``B=1024+``).
"""
from __future__ import annotations

import contextlib
import math
import os
import threading
from typing import Tuple

import torch

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except Exception:  # pragma: no cover
    HAVE_TRITON = False
    triton = None  # type: ignore
    tl = None  # type: ignore

from .codec import DP_E4M3_CENTROIDS, LLOYD_MAX_CENTROIDS, get_codebook_centroids, resolve_vllm_codebook_kind
from .lattice import s4d_2b_lut_fp8, s4d_decode_swar_fp8, s4d_shapes16_u32
from .layout import PRESETS, SUB_BLOCK, ManifoldKVConfig, subblock_layout

__all__ = [
    "HAVE_TRITON",
    "clear_device_caches",
    "decode_manifold_hopper_fp8mma",
    "decode_manifold_e8_hopper_fp8mma",
    "decode_manifold_s4d_hopper_fp8mma",
    "decode_fp8_kv_hopper",
    "decode_int8_kv_hopper",
    "decode_tq4_bf16_hopper",
    "s4d_swar_unpack_fp8_torch",
]


def s4d_swar_unpack_fp8_torch(byte_codes: torch.Tensor) -> torch.Tensor:
    """Pure-PyTorch reference matching ``_unpack_s4d_2b_swar_fp8`` bit-for-bit."""
    return s4d_decode_swar_fp8(byte_codes)

if HAVE_TRITON:
    _LOG2E = tl.constexpr(1.4426950408889634)

    @triton.jit
    def _unpack_2b_alg_fp8(
        codes_ptr,
        row_stride,
        offs_t,  # [64]
        offs_d_byte,  # [D // 4]
        valid_t,  # [64] bool
        D: tl.constexpr,
        USE_DP2: tl.constexpr,
    ):
        """Zero-LUT algebraic 2-bit unpack: 4 codes/byte -> [64, D] float8e4nv.
        Supports canonical LM2 ({0.45278003, 1.51041761}) and DP2 ({0.375, 1.25}).
        """
        raw = tl.load(
            codes_ptr + offs_t[:, None] * row_stride + offs_d_byte[None, :],
            mask=valid_t[:, None],
            other=0,
        )  # [64, D//4] uint8
        c0 = raw & 3
        c1 = (raw >> 2) & 3
        c2 = (raw >> 4) & 3
        c3 = (raw >> 6) & 3

        p02 = tl.join(c0, c2)
        p13 = tl.join(c1, c3)
        codes = tl.reshape(tl.join(p02, p13), (64, D))
        b1 = (codes >> 1) & 1
        b0 = codes & 1
        sign = tl.where(b1 == 1, 1.0, -1.0)
        large = tl.where(b1 == b0, 1.0, 0.0)
        if USE_DP2 == 1:
            val = sign * (0.375 + 0.875 * large)
        else:
            val = sign * (0.45278003 + 1.05763758 * large)
        return val.to(tl.float8e4nv)

    @triton.jit
    def _unpack_4b_lut_fp8(
        codes_ptr,
        cb_fp8_ptr,
        row_stride,
        offs_t,  # [64]
        offs_d_byte,  # [D // 2]
        valid_t,  # [64] bool
        D: tl.constexpr,
    ):
        """16-entry FP8 E4M3 LUT (16 bytes = 1/4 L1 cache line) unpack -> [64, D] float8e4nv."""
        raw = tl.load(
            codes_ptr + offs_t[:, None] * row_stride + offs_d_byte[None, :],
            mask=valid_t[:, None],
            other=0,
        )  # [64, D//2] uint8
        lo = raw & 15
        hi = (raw >> 4) & 15
        codes = tl.reshape(tl.join(lo, hi), (64, D))
        return tl.load(cb_fp8_ptr + codes.to(tl.int32))

    @triton.jit
    def _unpack_s4d_2b_swar_fp8(
        codes_ptr,
        s4d_shapes16_u32_ptr,  # [16] int32/uint32 (64 bytes = 1 single L1 cache line!)
        row_stride,
        offs_t,  # [64]
        offs_d_byte,  # [D // 4] (32 bytes per row for D=128)
        valid_t,  # [64] bool
        D: tl.constexpr,
    ):
        """16-shape (64 B) + 3-op SWAR sign-bit XOR unpack for S4D-2b -> [64, D] float8e4nv.

        Replaces the 256-entry 1 KB scattered L1 gather with a single 64-byte cache-line
        table + 3-instruction SWAR broadcast:
            shape_u32 = shapes16_u32[code & 0xF]
            sign_u32  = (((code >> 4) * 0x00204081) & 0x01010101) << 7
            fp8x4     = shape_u32 ^ sign_u32
        Bit-exact with ``s4d_2b_lut_fp8`` on all 256 byte codes at ~3 inst/4 coords.
        """
        raw = tl.load(
            codes_ptr + offs_t[:, None] * row_stride + offs_d_byte[None, :],
            mask=valid_t[:, None],
            other=0,
        ).to(tl.uint32)
        shape_u32 = tl.load(s4d_shapes16_u32_ptr + (raw & 15)).to(tl.uint32, bitcast=True)
        s4 = raw >> 4
        sign_u32 = ((s4 * 0x00204081) & 0x01010101) << 7
        fp8x4 = shape_u32 ^ sign_u32

        c0 = (fp8x4 & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True)
        c1 = ((fp8x4 >> 8) & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True)
        c2 = ((fp8x4 >> 16) & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True)
        c3 = ((fp8x4 >> 24) & 0xFF).to(tl.uint8).to(tl.float8e4nv, bitcast=True)
        p02 = tl.join(c0, c2)
        p13 = tl.join(c1, c3)
        return tl.reshape(tl.join(p02, p13), (64, D))

    @triton.jit
    def _unpack_s4d_2b_lut_fp8(
        codes_ptr,
        s4d_lut_fp8_ptr,  # [256, 4] float8e4nv (legacy 1 KB L1 LUT kept for reference)
        row_stride,
        offs_t,  # [64]
        offs_d_byte,  # [D // 4]
        valid_t,  # [64] bool
        D: tl.constexpr,
    ):
        raw = tl.load(
            codes_ptr + offs_t[:, None] * row_stride + offs_d_byte[None, :],
            mask=valid_t[:, None],
            other=0,
        ).to(tl.int32)
        offs_4 = tl.arange(0, 4)
        vals = tl.load(s4d_lut_fp8_ptr + raw[:, :, None] * 4 + offs_4[None, None, :])
        return tl.reshape(vals, (64, D))

    @triton.jit
    def _nearest_d8_tile(y, offs_8):
        """Conway-Sloane O(1) nearest D_8 point in registers for shape [64, D//8, 8].

        Breaks ties strictly toward the lowest coordinate index (0..7), matching
        ``lattice.nearest_dn`` ``argmax`` with zero perturbation bias.
        """
        fl = tl.floor(y)
        frac = y - fl
        f = tl.where(
            (frac > 0.5) | ((frac == 0.5) & ((fl.to(tl.int32) & 1) != 0)),
            fl + 1.0,
            fl,
        )
        err = y - f
        abs_err = tl.abs(err)
        max_err = tl.max(abs_err, axis=2)
        tie_idx = tl.where(abs_err == max_err[:, :, None], offs_8[None, None, :], 8)
        win_idx = tl.min(tie_idx, axis=2)
        is_max = offs_8[None, None, :] == win_idx[:, :, None]
        step = tl.where(err >= 0.0, 1.0, -1.0)
        f_int_sum = tl.sum(f.to(tl.int32), axis=2)
        odd = (f_int_sum & 1) != 0
        flip = tl.where(odd[:, :, None] & is_max, step, 0.0)
        return f + flip

    @triton.jit
    def _unpack_e8_2b_fp8(
        codes_ptr,
        e8_off_ptr,  # [8] float32 tie-breaking offset
        row_stride,
        offs_t,  # [64]
        offs_blk8,  # [D // 8] (16 blocks of 8 for D=128)
        valid_t,  # [64] bool
        D: tl.constexpr,
    ):
        """Zero-LUT, zero-Viterbi Conway-Sloane algebraic E8 Voronoi 2-bit unpack -> [64, D] float8e4nv.

        Each 8-D E8 block packs 8 2-bit integer coordinates (k0..k7 in [0, 3]) into 2 bytes.
        Sparse E8 generator matvec uses only neighbor differences + 0.5*k7 (zero GEMM, zero LUT).
        """
        b0 = tl.load(
            codes_ptr + offs_t[:, None] * row_stride + (offs_blk8[None, :] * 2),
            mask=valid_t[:, None],
            other=0,
        )
        b1 = tl.load(
            codes_ptr + offs_t[:, None] * row_stride + (offs_blk8[None, :] * 2 + 1),
            mask=valid_t[:, None],
            other=0,
        )

        k0 = (b0 & 3).to(tl.float32)
        k1 = ((b0 >> 2) & 3).to(tl.float32)
        k2 = ((b0 >> 4) & 3).to(tl.float32)
        k3 = ((b0 >> 6) & 3).to(tl.float32)
        k4 = (b1 & 3).to(tl.float32)
        k5 = ((b1 >> 2) & 3).to(tl.float32)
        k6 = ((b1 >> 4) & 3).to(tl.float32)
        k7 = ((b1 >> 6) & 3).to(tl.float32)

        hk7 = 0.5 * k7
        u0 = 2.0 * k0 - k1 + hk7
        u1 = k1 - k2 + hk7
        u2 = k2 - k3 + hk7
        u3 = k3 - k4 + hk7
        u4 = k4 - k5 + hk7
        u5 = k5 - k6 + hk7
        u6 = k6 + hk7
        u7 = hk7

        # Exact C-order join into [64, D//8, 8]
        j0 = tl.join(u0, u4)
        j1 = tl.join(u1, u5)
        j2 = tl.join(u2, u6)
        j3 = tl.join(u3, u7)
        m0 = tl.join(j0, j2)
        m1 = tl.join(j1, j3)
        u = tl.reshape(tl.join(m0, m1), (64, D // 8, 8))

        offs_8 = tl.arange(0, 8)
        off = tl.load(e8_off_ptr + offs_8)[None, None, :]

        # Conway-Sloane two-coset E8 = D_8 U (D_8 + 0.5) on y = (u - off) / 4
        y = (u - off) * 0.25
        p0 = _nearest_d8_tile(y, offs_8)
        p1 = _nearest_d8_tile(y - 0.5, offs_8) + 0.5
        d0 = tl.sum((y - p0) * (y - p0), axis=2)
        d1 = tl.sum((y - p1) * (y - p1), axis=2)
        p = tl.where((d0 <= d1)[:, :, None], p0, p1)

        # Uncompanded 2-bit E8 Voronoi scale: beta = 0.237 * 4.0 = 0.948 -> inv_beta = 1.0548523
        q = (u - 4.0 * p - off) * 1.0548523206751055
        return tl.reshape(q, (64, D)).to(tl.float8e4nv)

    @triton.jit
    def _manifold_hopper_fp8mma_splitk_kernel(
        Q_ptr,  # [B, H_kv, G, D] fp16/bf16 (already rotated by R_q)
        KV_ptr,  # [num_blocks, H_kv, sub_bytes] uint8
        BT_ptr,  # [B, max_blocks] int32
        SeqLen_ptr,  # [B] int32
        CB4_K_ptr,  # [16] float8e4nv
        CB4_V_ptr,  # [16] float8e4nv
        E8Off_ptr,  # [8] float32
        S4DShapes16_ptr,  # [16] int32 packed FP8x4 positive shapes (64 B = 1 cache line)
        PartO_ptr,  # [B, H_kv, G, NUM_SPLITS, D] fp32 (or Out_ptr [B, H_kv, G, D] if NUM_SPLITS==1)
        PartLSE_ptr,  # [B, H_kv, G, NUM_SPLITS] fp32 (unused if NUM_SPLITS==1)
        stride_qb, stride_qh, stride_qg, stride_qd,
        stride_kvb, stride_kvh,
        stride_btb,
        stride_pob, stride_poh, stride_pog, stride_pos, stride_pod,
        stride_plb, stride_plh, stride_plg, stride_pls,
        sm_scale,
        num_kv_blks,
        max_bt_cols,
        g_size,
        num_splits,
        n_h_tiles,
        K_OFF: tl.constexpr,
        V_OFF: tl.constexpr,
        KSC_OFF: tl.constexpr,
        VSC_OFF: tl.constexpr,
        KMU_OFF: tl.constexpr,
        VMU_OFF: tl.constexpr,
        K_BITS: tl.constexpr,
        V_BITS: tl.constexpr,
        IS_E8_K: tl.constexpr,
        IS_E8_V: tl.constexpr,
        IS_S4D_K: tl.constexpr,
        IS_S4D_V: tl.constexpr,
        USE_DP2_K: tl.constexpr,
        USE_DP2_V: tl.constexpr,
        OUT_BF16: tl.constexpr,
        BLOCK_H: tl.constexpr,  # 16 or 32 for Hopper FP8 Tensor Cores (tiled over G)
        D: tl.constexpr,
        DIRECT_OUT: tl.constexpr,
    ):
        # 3D grid: (B, H_kv * n_h_tiles, num_splits)
        b_idx = tl.program_id(0).to(tl.int64)
        pid_ht = tl.program_id(1).to(tl.int64)
        s_idx = tl.program_id(2).to(tl.int64)
        nht_i64 = tl.full((), 0, tl.int64) + n_h_tiles
        h_idx = pid_ht // nht_i64
        h_tile = pid_ht % nht_i64

        seq_len = tl.load(SeqLen_ptr + b_idx)
        num_blks = (seq_len + 63) // 64
        blks_per_split = (num_blks + num_splits - 1) // num_splits
        blk_start = s_idx.to(tl.int32) * blks_per_split
        blk_end = tl.minimum(blk_start + blks_per_split, num_blks)

        offs_h = h_tile * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
        mask_h = offs_h < g_size
        offs_d = tl.arange(0, D).to(tl.int64)
        offs_t = tl.arange(0, 64)

        # Load query tile [BLOCK_H, D] once into registers and sanitize NaN/Inf (dynamic q_sc preserves full FP32 range)
        q_ptrs = (
            Q_ptr
            + b_idx * stride_qb
            + h_idx * stride_qh
            + offs_h[:, None] * stride_qg
            + offs_d[None, :] * stride_qd
        )
        q_f32 = tl.load(q_ptrs, mask=mask_h[:, None], other=0.0).to(tl.float32)
        q_f32 = tl.where((q_f32 == q_f32) & (tl.abs(q_f32) < 1e30), q_f32, 0.0)

        # Dynamic per-head FP8 quantization of Q (1 scalar per head, exact dynamic range!)
        q_amax = tl.max(tl.abs(q_f32), axis=1)
        q_sc = tl.maximum(q_amax / 448.0, 1e-30)  # [BLOCK_H]
        q_fp8 = (q_f32 / q_sc[:, None]).to(tl.float8e4nv)  # [BLOCK_H, D]

        m_i = tl.full([BLOCK_H], -1e30, dtype=tl.float32)
        l_i = tl.zeros([BLOCK_H], dtype=tl.float32)
        acc = tl.zeros([BLOCK_H, D], dtype=tl.float32)

        offs_d2 = tl.arange(0, D // 4)
        offs_d4 = tl.arange(0, D // 2)
        offs_blk8 = tl.arange(0, D // 8)
        nkv_i64 = tl.full((), 0, tl.int64) + num_kv_blks

        for blk_i in range(blk_start, blk_end):
            bt_ok = (blk_i >= 0) & (blk_i < max_bt_cols)
            phys_blk = tl.load(
                BT_ptr + b_idx * stride_btb + blk_i.to(tl.int64),
                mask=bt_ok,
                other=-1,
            ).to(tl.int64)
            tok_pos = blk_i * 64 + offs_t
            blk_ok = bt_ok & (phys_blk >= 0) & (phys_blk < nkv_i64)
            valid_t = (tok_pos < seq_len) & blk_ok
            phys_blk_safe = tl.where(blk_ok, phys_blk, 0)
            base_ptr = KV_ptr + phys_blk_safe * stride_kvb + h_idx * stride_kvh

            # Load per-token uint16 scales + bit-15 DC gate (128 bytes)
            ksc_u16 = tl.load(
                (base_ptr + KSC_OFF).to(tl.pointer_type(tl.uint16)) + offs_t,
                mask=valid_t,
                other=0,
            )
            k_gate = ((ksc_u16 >> 15) & 1).to(tl.float32)
            k_scale = (ksc_u16 & 0x7FFF).to(tl.float16, bitcast=True).to(tl.float32)

            # Load FP16 rotated DC mean k_mu [D] (masked on blk_ok so num_blocks==0 never faults)
            k_mu = tl.load(
                (base_ptr + KMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d,
                mask=blk_ok,
                other=0.0,
            ).to(tl.float32)
            dc_dot = tl.sum(q_f32 * k_mu[None, :], axis=1)  # [BLOCK_H]

            # Fused in-register Key unpack -> [64, D] float8e4nv
            if IS_S4D_K:
                k_fp8 = _unpack_s4d_2b_swar_fp8(base_ptr + K_OFF, S4DShapes16_ptr, D // 4, offs_t, offs_d2, valid_t, D)
            elif IS_E8_K:
                k_fp8 = _unpack_e8_2b_fp8(base_ptr + K_OFF, E8Off_ptr, D // 4, offs_t, offs_blk8, valid_t, D)
            elif K_BITS == 2:
                k_fp8 = _unpack_2b_alg_fp8(base_ptr + K_OFF, D // 4, offs_t, offs_d2, valid_t, D, USE_DP2_K)
            else:
                k_fp8 = _unpack_4b_lut_fp8(base_ptr + K_OFF, CB4_K_ptr, D // 2, offs_t, offs_d4, valid_t, D)

            # Hopper FP8 Tensor Core QK^T: [BLOCK_H, D] x [D, 64] -> [BLOCK_H, 64] FP32
            s_raw = tl.dot(q_fp8, tl.trans(k_fp8), out_dtype=tl.float32, max_num_imprecise_acc=32)
            logits = (
                (s_raw * q_sc[:, None]) * k_scale[None, :]
                + tl.where(k_gate[None, :] > 0.0, dc_dot[:, None], 0.0)
            ) * sm_scale
            logits = tl.where(logits == logits, logits, -1e30)
            logits = tl.maximum(tl.minimum(logits, 1e20), -1e30)

            # Mask out-of-bounds tokens in final partial block
            logits = tl.where(valid_t[None, :], logits, -1e30)

            # Online softmax in FP32 via fast exp2 (guarded against both -inf and +inf)
            m_blk = tl.max(logits, axis=1)
            m_new = tl.maximum(m_i, m_blk)
            m_ok = (m_new > -1e29) & (m_new < 1e29)
            alpha = tl.where(m_ok, tl.math.exp2((m_i - m_new) * _LOG2E), 0.0)
            p = tl.where(
                valid_t[None, :] & m_ok[:, None],
                tl.math.exp2((logits - m_new[:, None]) * _LOG2E),
                0.0,
            )

            # Load Value scale + gate + DC mean (masked so partial-block/empty VRAM cannot fault)
            vsc_u16 = tl.load(
                (base_ptr + VSC_OFF).to(tl.pointer_type(tl.uint16)) + offs_t,
                mask=valid_t,
                other=0,
            )
            v_gate = ((vsc_u16 >> 15) & 1).to(tl.float32)
            v_scale = (vsc_u16 & 0x7FFF).to(tl.float16, bitcast=True).to(tl.float32)
            v_mu = tl.load(
                (base_ptr + VMU_OFF).to(tl.pointer_type(tl.float16)) + offs_d,
                mask=blk_ok,
                other=0.0,
            ).to(tl.float32)

            # Fused in-register Value unpack -> [64, D] float8e4nv
            if IS_S4D_V:
                v_fp8 = _unpack_s4d_2b_swar_fp8(base_ptr + V_OFF, S4DShapes16_ptr, D // 4, offs_t, offs_d2, valid_t, D)
            elif IS_E8_V:
                v_fp8 = _unpack_e8_2b_fp8(base_ptr + V_OFF, E8Off_ptr, D // 4, offs_t, offs_blk8, valid_t, D)
            elif V_BITS == 2:
                v_fp8 = _unpack_2b_alg_fp8(base_ptr + V_OFF, D // 4, offs_t, offs_d2, valid_t, D, USE_DP2_V)
            else:
                v_fp8 = _unpack_4b_lut_fp8(base_ptr + V_OFF, CB4_V_ptr, D // 2, offs_t, offs_d4, valid_t, D)

            # Rescale accumulator & apply Hopper FP8 Tensor Core PV + exact FP32 gated DC (Theorem 10b!)
            acc = acc * alpha[:, None]
            pw = p * v_scale[None, :]  # [BLOCK_H, 64] FP32
            pw_amax = tl.max(pw, axis=1)
            pw_sc = tl.maximum(pw_amax / 448.0, 1e-30)
            pw_fp8 = (pw / pw_sc[:, None]).to(tl.float8e4nv)
            acc += tl.dot(pw_fp8, v_fp8, out_dtype=tl.float32, max_num_imprecise_acc=32) * pw_sc[:, None]

            dc_w = tl.sum(p * v_gate[None, :], axis=1)  # [BLOCK_H]
            acc += tl.where(dc_w[:, None] > 0.0, dc_w[:, None] * v_mu[None, :], 0.0)

            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

        # Store output directly in target dtype if DIRECT_OUT==1 (zero extra kernel!), else partial FP32 + LSE
        l_safe = tl.where(l_i > 0.0, l_i, 1.0)
        o_out = acc / l_safe[:, None]
        if DIRECT_OUT == 1:
            out_ptrs = (
                PartO_ptr
                + b_idx * stride_pob
                + h_idx * stride_poh
                + offs_h[:, None] * stride_pog
                + offs_d[None, :] * stride_pod
            )
            if OUT_BF16 == 1:
                tl.store(out_ptrs, o_out.to(tl.bfloat16), mask=mask_h[:, None])
            else:
                o_clamped = tl.maximum(tl.minimum(o_out, 65504.0), -65504.0)
                tl.store(out_ptrs, o_clamped.to(tl.float16), mask=mask_h[:, None])
        else:
            lse_out = tl.where(l_i > 0.0, m_i + tl.log(l_safe), -1e30)
            po_ptrs = (
                PartO_ptr
                + b_idx * stride_pob
                + h_idx * stride_poh
                + offs_h[:, None] * stride_pog
                + s_idx * stride_pos
                + offs_d[None, :] * stride_pod
            )
            tl.store(po_ptrs, o_out, mask=mask_h[:, None])
            pl_ptrs = (
                PartLSE_ptr
                + b_idx * stride_plb
                + h_idx * stride_plh
                + offs_h * stride_plg
                + s_idx * stride_pls
            )
            tl.store(pl_ptrs, lse_out, mask=mask_h)

    @triton.jit
    def _splitk_combine_kernel(
        PartO_ptr,
        PartLSE_ptr,
        Out_ptr,
        stride_pob, stride_poh, stride_pog, stride_pos, stride_pod,
        stride_plb, stride_plh, stride_plg, stride_pls,
        stride_ob, stride_oh, stride_og, stride_od,
        NUM_SPLITS: tl.constexpr,
        D: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        b_idx = tl.program_id(0).to(tl.int64)
        h_idx = tl.program_id(1).to(tl.int64)
        g_idx = tl.program_id(2).to(tl.int64)
        offs_s = tl.arange(0, NUM_SPLITS).to(tl.int64)
        offs_d = tl.arange(0, D).to(tl.int64)

        lse = tl.load(
            PartLSE_ptr + b_idx * stride_plb + h_idx * stride_plh + g_idx * stride_plg + offs_s * stride_pls
        )
        valid_s = (lse > -1e29) & (lse < 1e29)
        m_max = tl.max(tl.where(valid_s, lse, -1e30), axis=0)
        m_ok = (m_max > -1e29) & (m_max < 1e29)
        w = tl.where(valid_s & m_ok, tl.math.exp2((lse - m_max) * _LOG2E), 0.0)
        w_sum = tl.maximum(tl.sum(w, axis=0), 1e-30)
        w_norm = w / w_sum

        po = tl.load(
            PartO_ptr
            + b_idx * stride_pob
            + h_idx * stride_poh
            + g_idx * stride_pog
            + offs_s[:, None] * stride_pos
            + offs_d[None, :] * stride_pod
        )
        out = tl.sum(tl.where(w_norm[:, None] > 0.0, po * w_norm[:, None], 0.0), axis=0)
        out_ptrs = Out_ptr + b_idx * stride_ob + h_idx * stride_oh + g_idx * stride_og + offs_d * stride_od
        if OUT_BF16 == 1:
            tl.store(out_ptrs, out.to(tl.bfloat16))
        else:
            out_clamped = tl.maximum(tl.minimum(out, 65504.0), -65504.0)
            tl.store(out_ptrs, out_clamped.to(tl.float16))

    @triton.jit
    def _fp8_kv_hopper_splitk_kernel(
        Q_ptr,  # [B, H_kv, G, D] fp16/bf16
        K_ptr,  # [num_blocks, H_kv, 64, D] float8e4nv
        V_ptr,  # [num_blocks, H_kv, 64, D] float8e4nv
        KSc_ptr,  # [num_blocks, H_kv, 64] fp16
        VSc_ptr,  # [num_blocks, H_kv, 64] fp16
        BT_ptr,
        SeqLen_ptr,
        PartO_ptr,
        PartLSE_ptr,
        stride_qb, stride_qh, stride_qg, stride_qd,
        stride_kb, stride_kh, stride_kt, stride_kd,
        stride_vb, stride_vh, stride_vt, stride_vd,
        stride_kscb, stride_ksch, stride_ksct,
        stride_vscb, stride_vsch, stride_vsct,
        stride_btb,
        stride_pob, stride_poh, stride_pog, stride_pos, stride_pod,
        stride_plb, stride_plh, stride_plg, stride_pls,
        sm_scale,
        num_kv_blks,
        max_bt_cols,
        g_size,
        num_splits,
        n_h_tiles,
        BLOCK_H: tl.constexpr,
        D: tl.constexpr,
        DIRECT_OUT: tl.constexpr,
        OUT_BF16: tl.constexpr,
    ):
        """Matched-architecture FP8 E4M3 Hopper Tensor Core KV decode baseline (256 B/h/t)."""
        b_idx = tl.program_id(0).to(tl.int64)
        pid_ht = tl.program_id(1).to(tl.int64)
        s_idx = tl.program_id(2).to(tl.int64)
        nht_i64 = tl.full((), 0, tl.int64) + n_h_tiles
        h_idx = pid_ht // nht_i64
        h_tile = pid_ht % nht_i64

        seq_len = tl.load(SeqLen_ptr + b_idx)
        num_blks = (seq_len + 63) // 64
        blks_per_split = (num_blks + num_splits - 1) // num_splits
        blk_start = s_idx.to(tl.int32) * blks_per_split
        blk_end = tl.minimum(blk_start + blks_per_split, num_blks)

        offs_h = h_tile * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
        mask_h = offs_h < g_size
        offs_d = tl.arange(0, D).to(tl.int64)
        offs_t = tl.arange(0, 64)

        q_f32 = tl.load(
            Q_ptr + b_idx * stride_qb + h_idx * stride_qh + offs_h[:, None] * stride_qg + offs_d[None, :] * stride_qd,
            mask=mask_h[:, None],
            other=0.0,
        ).to(tl.float32)
        q_f32 = tl.where((q_f32 == q_f32) & (tl.abs(q_f32) < 1e30), q_f32, 0.0)
        q_sc = tl.maximum(tl.max(tl.abs(q_f32), axis=1) / 448.0, 1e-30)
        q_fp8 = (q_f32 / q_sc[:, None]).to(tl.float8e4nv)

        m_i = tl.full([BLOCK_H], -1e30, dtype=tl.float32)
        l_i = tl.zeros([BLOCK_H], dtype=tl.float32)
        acc = tl.zeros([BLOCK_H, D], dtype=tl.float32)
        nkv_i64 = tl.full((), 0, tl.int64) + num_kv_blks

        for blk_i in range(blk_start, blk_end):
            bt_ok = (blk_i >= 0) & (blk_i < max_bt_cols)
            phys_blk = tl.load(
                BT_ptr + b_idx * stride_btb + blk_i.to(tl.int64),
                mask=bt_ok,
                other=-1,
            ).to(tl.int64)
            tok_pos = blk_i * 64 + offs_t
            blk_ok = bt_ok & (phys_blk >= 0) & (phys_blk < nkv_i64)
            valid_t = (tok_pos < seq_len) & blk_ok
            phys_blk_safe = tl.where(blk_ok, phys_blk, 0)
            k_fp8 = tl.load(
                K_ptr + phys_blk_safe * stride_kb + h_idx * stride_kh + offs_t[:, None].to(tl.int64) * stride_kt + offs_d[None, :] * stride_kd,
                mask=valid_t[:, None],
                other=0.0,
            )
            k_sc = tl.load(
                KSc_ptr + phys_blk_safe * stride_kscb + h_idx * stride_ksch + offs_t.to(tl.int64) * stride_ksct,
                mask=valid_t,
                other=0.0,
            ).to(tl.float32)

            s_raw = tl.dot(q_fp8, tl.trans(k_fp8), out_dtype=tl.float32, max_num_imprecise_acc=32)
            logits = (s_raw * q_sc[:, None]) * k_sc[None, :] * sm_scale
            logits = tl.where(logits == logits, logits, -1e30)
            logits = tl.maximum(tl.minimum(logits, 1e20), -1e30)
            logits = tl.where(valid_t[None, :], logits, -1e30)

            m_new = tl.maximum(m_i, tl.max(logits, axis=1))
            m_ok = (m_new > -1e29) & (m_new < 1e29)
            alpha = tl.where(m_ok, tl.math.exp2((m_i - m_new) * _LOG2E), 0.0)
            p = tl.where(
                valid_t[None, :] & m_ok[:, None],
                tl.math.exp2((logits - m_new[:, None]) * _LOG2E),
                0.0,
            )

            v_fp8 = tl.load(
                V_ptr + phys_blk_safe * stride_vb + h_idx * stride_vh + offs_t[:, None].to(tl.int64) * stride_vt + offs_d[None, :] * stride_vd,
                mask=valid_t[:, None],
                other=0.0,
            )
            v_sc = tl.load(
                VSc_ptr + phys_blk_safe * stride_vscb + h_idx * stride_vsch + offs_t.to(tl.int64) * stride_vsct,
                mask=valid_t,
                other=0.0,
            ).to(tl.float32)

            acc = acc * alpha[:, None]
            pw = p * v_sc[None, :]
            pw_sc = tl.maximum(tl.max(tl.abs(pw), axis=1) / 448.0, 1e-30)
            acc += tl.dot((pw / pw_sc[:, None]).to(tl.float8e4nv), v_fp8, out_dtype=tl.float32, max_num_imprecise_acc=32) * pw_sc[:, None]

            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

        l_safe = tl.where(l_i > 0.0, l_i, 1.0)
        o_out = acc / l_safe[:, None]
        if DIRECT_OUT == 1:
            out_ptrs = (
                PartO_ptr
                + b_idx * stride_pob
                + h_idx * stride_poh
                + offs_h[:, None] * stride_pog
                + offs_d[None, :] * stride_pod
            )
            if OUT_BF16 == 1:
                tl.store(out_ptrs, o_out.to(tl.bfloat16), mask=mask_h[:, None])
            else:
                tl.store(out_ptrs, tl.maximum(tl.minimum(o_out, 65504.0), -65504.0).to(tl.float16), mask=mask_h[:, None])
        else:
            tl.store(
                PartO_ptr + b_idx * stride_pob + h_idx * stride_poh + offs_h[:, None] * stride_pog + s_idx * stride_pos + offs_d[None, :] * stride_pod,
                o_out,
                mask=mask_h[:, None],
            )
            tl.store(
                PartLSE_ptr + b_idx * stride_plb + h_idx * stride_plh + offs_h * stride_plg + s_idx * stride_pls,
                tl.where(l_i > 0.0, m_i + tl.log(l_safe), -1e30),
                mask=mask_h,
            )

    @triton.jit
    def _tq4_bf16_splitk_kernel(
        Q_ptr,  # [B, H_kv, G, D] bf16/fp16
        K_ptr,  # [num_blocks, H_kv, 64, D//2] uint8
        V_ptr,  # [num_blocks, H_kv, 64, D//2] uint8
        KSc_ptr,  # [num_blocks, H_kv, 64] fp16
        VSc_ptr,  # [num_blocks, H_kv, 64] fp16
        CB4_BF16_ptr,  # [16] bf16
        BT_ptr,
        SeqLen_ptr,
        PartO_ptr,
        PartLSE_ptr,
        stride_qb, stride_qh, stride_qg, stride_qd,
        stride_kb, stride_kh, stride_kt, stride_kd,
        stride_vb, stride_vh, stride_vt, stride_vd,
        stride_kscb, stride_ksch, stride_ksct,
        stride_vscb, stride_vsch, stride_vsct,
        stride_btb,
        stride_pob, stride_poh, stride_pog, stride_pos, stride_pod,
        stride_plb, stride_plh, stride_plg, stride_pls,
        sm_scale,
        num_kv_blks,
        max_bt_cols,
        g_size,
        num_splits,
        n_h_tiles,
        BLOCK_H: tl.constexpr,
        D: tl.constexpr,
        DIRECT_OUT: tl.constexpr,
        OUT_BF16: tl.constexpr,
        USE_FP16_MMA: tl.constexpr,
    ):
        """TurboQuant 4-bit dequant-to-BF16/FP16 baseline (reproducing Red Hat AI Fig. 8)."""
        b_idx = tl.program_id(0).to(tl.int64)
        pid_ht = tl.program_id(1).to(tl.int64)
        s_idx = tl.program_id(2).to(tl.int64)
        nht_i64 = tl.full((), 0, tl.int64) + n_h_tiles
        h_idx = pid_ht // nht_i64
        h_tile = pid_ht % nht_i64

        seq_len = tl.load(SeqLen_ptr + b_idx)
        num_blks = (seq_len + 63) // 64
        blks_per_split = (num_blks + num_splits - 1) // num_splits
        blk_start = s_idx.to(tl.int32) * blks_per_split
        blk_end = tl.minimum(blk_start + blks_per_split, num_blks)

        offs_h = h_tile * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
        mask_h = offs_h < g_size
        offs_d = tl.arange(0, D).to(tl.int64)
        offs_t = tl.arange(0, 64)
        offs_d4 = tl.arange(0, D // 2).to(tl.int64)

        q_f32 = tl.load(
            Q_ptr + b_idx * stride_qb + h_idx * stride_qh + offs_h[:, None] * stride_qg + offs_d[None, :] * stride_qd,
            mask=mask_h[:, None],
            other=0.0,
        ).to(tl.float32)
        q_f32 = tl.where(q_f32 == q_f32, q_f32, 0.0)
        q_clamped = tl.maximum(tl.minimum(q_f32, 65504.0), -65504.0)
        q_mma = q_clamped.to(tl.float16) if USE_FP16_MMA == 1 else q_clamped.to(tl.bfloat16)

        m_i = tl.full([BLOCK_H], -1e30, dtype=tl.float32)
        l_i = tl.zeros([BLOCK_H], dtype=tl.float32)
        acc = tl.zeros([BLOCK_H, D], dtype=tl.float32)
        nkv_i64 = tl.full((), 0, tl.int64) + num_kv_blks

        for blk_i in range(blk_start, blk_end):
            bt_ok = (blk_i >= 0) & (blk_i < max_bt_cols)
            phys_blk = tl.load(
                BT_ptr + b_idx * stride_btb + blk_i.to(tl.int64),
                mask=bt_ok,
                other=-1,
            ).to(tl.int64)
            tok_pos = blk_i * 64 + offs_t
            blk_ok = bt_ok & (phys_blk >= 0) & (phys_blk < nkv_i64)
            valid_t = (tok_pos < seq_len) & blk_ok
            phys_blk_safe = tl.where(blk_ok, phys_blk, 0)
            k_raw = tl.load(
                K_ptr + phys_blk_safe * stride_kb + h_idx * stride_kh + offs_t[:, None].to(tl.int64) * stride_kt + offs_d4[None, :] * stride_kd,
                mask=valid_t[:, None],
                other=0,
            )
            k_codes = tl.reshape(tl.join(k_raw & 15, (k_raw >> 4) & 15), (64, D))
            k_bf16 = tl.load(CB4_BF16_ptr + k_codes.to(tl.int32))
            k_sc = tl.load(
                KSc_ptr + phys_blk_safe * stride_kscb + h_idx * stride_ksch + offs_t.to(tl.int64) * stride_ksct,
                mask=valid_t,
                other=0.0,
            ).to(tl.float32)

            logits = tl.dot(q_mma, tl.trans(k_bf16), out_dtype=tl.float32) * k_sc[None, :] * sm_scale
            logits = tl.where(logits == logits, logits, -1e30)
            logits = tl.maximum(tl.minimum(logits, 1e20), -1e30)
            logits = tl.where(valid_t[None, :], logits, -1e30)

            m_new = tl.maximum(m_i, tl.max(logits, axis=1))
            m_ok = (m_new > -1e29) & (m_new < 1e29)
            alpha = tl.where(m_ok, tl.math.exp2((m_i - m_new) * _LOG2E), 0.0)
            p = tl.where(
                valid_t[None, :] & m_ok[:, None],
                tl.math.exp2((logits - m_new[:, None]) * _LOG2E),
                0.0,
            )

            v_raw = tl.load(
                V_ptr + phys_blk_safe * stride_vb + h_idx * stride_vh + offs_t[:, None].to(tl.int64) * stride_vt + offs_d4[None, :] * stride_vd,
                mask=valid_t[:, None],
                other=0,
            )
            v_codes = tl.reshape(tl.join(v_raw & 15, (v_raw >> 4) & 15), (64, D))
            v_bf16 = tl.load(CB4_BF16_ptr + v_codes.to(tl.int32))
            v_sc = tl.load(
                VSc_ptr + phys_blk_safe * stride_vscb + h_idx * stride_vsch + offs_t.to(tl.int64) * stride_vsct,
                mask=valid_t,
                other=0.0,
            ).to(tl.float32)

            acc = acc * alpha[:, None]
            pw_f = p * v_sc[None, :]
            pw = pw_f.to(tl.float16) if USE_FP16_MMA == 1 else pw_f.to(tl.bfloat16)
            acc += tl.dot(pw, v_bf16, out_dtype=tl.float32)

            l_i = l_i * alpha + tl.sum(p, axis=1)
            m_i = m_new

        l_safe = tl.where(l_i > 0.0, l_i, 1.0)
        o_out = acc / l_safe[:, None]
        if DIRECT_OUT == 1:
            out_ptrs = (
                PartO_ptr
                + b_idx * stride_pob
                + h_idx * stride_poh
                + offs_h[:, None] * stride_pog
                + offs_d[None, :] * stride_pod
            )
            if OUT_BF16 == 1:
                tl.store(out_ptrs, o_out.to(tl.bfloat16), mask=mask_h[:, None])
            else:
                tl.store(out_ptrs, tl.maximum(tl.minimum(o_out, 65504.0), -65504.0).to(tl.float16), mask=mask_h[:, None])
        else:
            tl.store(
                PartO_ptr + b_idx * stride_pob + h_idx * stride_poh + offs_h[:, None] * stride_pog + s_idx * stride_pos + offs_d[None, :] * stride_pod,
                o_out,
                mask=mask_h[:, None],
            )
            tl.store(
                PartLSE_ptr + b_idx * stride_plb + h_idx * stride_plh + offs_h * stride_plg + s_idx * stride_pls,
                tl.where(l_i > 0.0, m_i + tl.log(l_safe), -1e30),
                mask=mask_h,
            )


_CACHE_LOCK = threading.RLock()
_SM_COUNT_CACHE: dict[str, int] = {}
_CB4_FP8_CACHE: dict[tuple[str, str], torch.Tensor] = {}
_CB4_BF16_CACHE: dict[tuple[str, str, str], torch.Tensor] = {}
_E8_OFF_CACHE: dict[str, torch.Tensor] = {}
_S4D_LUT_CACHE: dict[str, torch.Tensor] = {}
_S4D_SHAPES16_U32_CACHE: dict[str, torch.Tensor] = {}
_SMEM_OPTIN_CACHE: dict[str, int] = {}


def _canon_dev_key(device: torch.device | None) -> str:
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


def _device_ctx(device: torch.device):
    if device.type == "cuda" and device.index is not None:
        try:
            if int(torch.cuda.current_device()) != int(device.index):
                return torch.cuda.device(device)
        except Exception:
            return torch.cuda.device(device)
    return contextlib.nullcontext()


def _is_rocm_hip() -> bool:
    return bool(getattr(torch.version, "hip", None))


def _check_fp8_mma_supported(device: torch.device, fn_name: str) -> None:
    if _is_rocm_hip():
        # Allow AMD CDNA4 MI355X (gfx95*) which supports OCP float8_e4m3fn (#264 P0-2)
        if device.type == "cuda":
            try:
                idx = device.index if device.index is not None else int(torch.cuda.current_device())
                arch = str(getattr(torch.cuda.get_device_properties(idx), "gcnArchName", "") or "").lower()
                if "gfx95" in arch:
                    return
            except Exception:
                pass
        raise RuntimeError(f"{fn_name} uses OCP E4M3FN FP8-MMA and is unsupported on ROCm CDNA3/pre-gfx950")
    if device.type == "cuda":
        idx = device.index if device.index is not None else int(torch.cuda.current_device())
        cap = torch.cuda.get_device_capability(idx)
        if cap < (8, 9):
            raise RuntimeError(
                f"{fn_name} requires CUDA sm_89+ (Ada/Hopper/Blackwell) for native FP8-MMA, got sm_{cap[0]}{cap[1]}"
            )


def clear_device_caches(device: torch.device | None = None) -> None:
    """Clear all module-level GPU/metadata caches in ``gigakv.kernels_hopper``."""
    dk = None if device is None else _canon_dev_key(device)
    with _CACHE_LOCK:
        if dk is None:
            _SM_COUNT_CACHE.clear()
            _CB4_FP8_CACHE.clear()
            _CB4_BF16_CACHE.clear()
            _E8_OFF_CACHE.clear()
            _S4D_LUT_CACHE.clear()
            _S4D_SHAPES16_U32_CACHE.clear()
            _SMEM_OPTIN_CACHE.clear()
        else:
            _SM_COUNT_CACHE.pop(dk, None)
            _E8_OFF_CACHE.pop(dk, None)
            _S4D_LUT_CACHE.pop(dk, None)
            _S4D_SHAPES16_U32_CACHE.pop(dk, None)
            _SMEM_OPTIN_CACHE.pop(dk, None)
            for k in [k for k in _CB4_FP8_CACHE if k[0] == dk]:
                _CB4_FP8_CACHE.pop(k, None)
            for k in [k for k in _CB4_BF16_CACHE if k[0] == dk]:
                _CB4_BF16_CACHE.pop(k, None)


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


def _get_sm_count(device: torch.device | None = None) -> int:
    if device is None or device.type != "cuda":
        return 64
    dk = _canon_dev_key(device)
    with _CACHE_LOCK:
        sm = _SM_COUNT_CACHE.get(dk)
    if sm is None:
        sm = int(torch.cuda.get_device_properties(device).multi_processor_count)
        with _CACHE_LOCK:
            _SM_COUNT_CACHE[dk] = sm
    return sm


def _is_cuda_capturing(device: torch.device) -> bool:
    if device.type != "cuda":
        return False
    try:
        with _device_ctx(device):
            return bool(torch.cuda.is_current_stream_capturing())
    except Exception:
        return False


def _normalize_num_splits(num_splits: int, max_cap: int = 128) -> int:
    """Clamp & round caller-supplied ``num_splits`` up to a positive power of 2 in ``[1, max_cap]``."""
    s = max(1, int(num_splits))
    p = 1
    while p < s and p < max_cap:
        p *= 2
    return min(p, max_cap)


def _choose_splits(
    B: int,
    H_kv: int,
    max_seq_len: int,
    device: torch.device | None = None,
    *,
    G: int = 1,
    D: int = 128,
    max_workspace_bytes: int = 32 << 20,
) -> int:
    """SM-aware adaptive Split-K with TP=8 high-SM saturation and 32 MiB workspace cap."""
    ctas = B * H_kv
    if ctas <= 0:
        return 1
    sm_count = _get_sm_count(device)
    target_ctas = max(128, 4 * sm_count)
    if ctas >= target_ctas:
        return 1
    num_blks = max(1, (int(max_seq_len) + 63) // 64)
    blk_cap = max(1, num_blks // 2) if num_blks >= 2 else 1
    cap = min(128, blk_cap)
    # Hard workspace VRAM cap so PartO never blows up at high B (e.g. NVL72 B=1024..2048)
    elem_bytes = max(1, B * H_kv * max(1, int(G)) * max(1, int(D)) * 4)
    vram_cap = max(1, int(max_workspace_bytes) // elem_bytes)
    target = max(1, min(cap, vram_cap, (target_ctas + ctas - 1) // ctas))
    p = 1
    while p * 2 <= target:
        p *= 2
    return p


def _get_smem_optin_bytes(device: torch.device) -> int:
    dk = _canon_dev_key(device)
    with _CACHE_LOCK:
        cached = _SMEM_OPTIN_CACHE.get(dk)
    if cached is not None:
        return cached
    smem = 49152
    if device.type == "cuda":
        idx = device.index if device.index is not None else int(torch.cuda.current_device())
        if HAVE_TRITON:
            try:
                tprops = triton.runtime.driver.active.utils.get_device_properties(idx)
                t_smem = int(tprops.get("max_shared_mem", 0) or 0)
                if t_smem > 0:
                    smem = t_smem
            except Exception:  # noqa: BLE001
                pass
        if smem <= 49152:
            try:
                props = torch.cuda.get_device_properties(idx)
                p_smem = int(
                    getattr(props, "shared_memory_per_block_optin", 0)
                    or getattr(props, "shared_memory_per_block", 0)
                    or 0
                )
                if p_smem > smem:
                    smem = p_smem
            except Exception:  # noqa: BLE001
                pass
        if smem <= 49152:
            try:
                if _is_rocm_hip():
                    props = torch.cuda.get_device_properties(idx)
                    arch = str(getattr(props, "gcnArchName", "") or "").lower()
                    smem = 163840 if "gfx95" in arch else 65536
                else:
                    major, minor = torch.cuda.get_device_capability(idx)
                    if major in (9, 10):
                        smem = 232448
                    elif (major, minor) in ((8, 0), (8, 7)):
                        smem = 166912
                    elif major >= 11 or (major, minor) in ((8, 6), (8, 9)):
                        smem = 101376
                    elif (major, minor) == (7, 0):
                        smem = 98304
                    elif (major, minor) == (7, 5):
                        smem = 65536
            except Exception:  # noqa: BLE001
                pass
    if not _is_cuda_capturing(device):
        with _CACHE_LOCK:
            _SMEM_OPTIN_CACHE[dk] = smem
    return smem


def _get_cb4_fp8(device: torch.device, codebook: str = "lm") -> torch.Tensor:
    ck = str(codebook).strip().lower()
    if ck in ("vllm", "auto"):
        ck = resolve_vllm_codebook_kind(4)
    key = (_canon_dev_key(device), ck)
    with _CACHE_LOCK:
        t = _CB4_FP8_CACHE.get(key)
    if t is None:
        with torch.inference_mode(False), torch.no_grad():
            vals = get_codebook_centroids(4, ck)
            t = torch.tensor(vals, device=device, dtype=torch.float32).to(torch.float8_e4m3fn)
        if not _is_cuda_capturing(device):
            with _CACHE_LOCK:
                _CB4_FP8_CACHE[key] = t
    return t


def _get_cb4_bf16(
    device: torch.device,
    *,
    codebook: str = "lm",
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    ck = str(codebook).strip().lower()
    if ck in ("vllm", "auto"):
        ck = resolve_vllm_codebook_kind(4)
    key = (_canon_dev_key(device), ck, str(dtype))
    with _CACHE_LOCK:
        t = _CB4_BF16_CACHE.get(key)
    if t is None:
        with torch.inference_mode(False), torch.no_grad():
            vals = get_codebook_centroids(4, ck)
            t = torch.tensor(vals, device=device, dtype=dtype)
        if not _is_cuda_capturing(device):
            with _CACHE_LOCK:
                _CB4_BF16_CACHE[key] = t
    return t


def _get_e8_off(device: torch.device) -> torch.Tensor:
    dk = _canon_dev_key(device)
    with _CACHE_LOCK:
        t = _E8_OFF_CACHE.get(dk)
    if t is None:
        with torch.inference_mode(False), torch.no_grad():
            t = torch.tensor([0.11, 0.07, 0.05, 0.03, 0.02, 0.013, 0.007, 0.003], device=device, dtype=torch.float32)
        if not _is_cuda_capturing(device):
            with _CACHE_LOCK:
                _E8_OFF_CACHE[dk] = t
    return t


def _get_s4d_lut_fp8(device: torch.device) -> torch.Tensor:
    dk = _canon_dev_key(device)
    with _CACHE_LOCK:
        t = _S4D_LUT_CACHE.get(dk)
    if t is None:
        with torch.inference_mode(False), torch.no_grad():
            t = s4d_2b_lut_fp8(device=device)
        if not _is_cuda_capturing(device):
            with _CACHE_LOCK:
                _S4D_LUT_CACHE[dk] = t
    return t


def _get_s4d_shapes16_u32(device: torch.device) -> torch.Tensor:
    dk = _canon_dev_key(device)
    with _CACHE_LOCK:
        t = _S4D_SHAPES16_U32_CACHE.get(dk)
    if t is None:
        with torch.inference_mode(False), torch.no_grad():
            t = s4d_shapes16_u32(device=device)
        if not _is_cuda_capturing(device):
            with _CACHE_LOCK:
                _S4D_SHAPES16_U32_CACHE[dk] = t
    return t


def prewarm_hopper_device_caches(
    device: torch.device | str,
    *,
    codebook: str = "lm",
) -> None:
    """Prewarm all Hopper/Ada/Blackwell GPU LUT & device-property caches before CUDA graph capture (#263 P1-2)."""
    dev = torch.device(device)
    with torch.inference_mode(False), torch.no_grad():
        _get_sm_count(dev)
        _get_smem_optin_bytes(dev)
        _get_e8_off(dev)
        _get_s4d_lut_fp8(dev)
        _get_s4d_shapes16_u32(dev)
        for ck in {str(codebook).strip().lower(), "lm", "dp_e4m3"}:
            _get_cb4_fp8(dev, codebook=ck)
            _get_cb4_bf16(dev, codebook=ck, dtype=torch.bfloat16)
            _get_cb4_bf16(dev, codebook=ck, dtype=torch.float16)


def _normalize_hopper_bt_sl(
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    B: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    bt = block_tables.to(device=device, dtype=torch.int32)
    if bt.dim() == 1:
        if B != 1:
            raise ValueError(f"1D block_tables only valid for B=1, got B={B}")
        bt = bt.unsqueeze(0)
    elif bt.dim() != 2:
        raise ValueError(f"block_tables must be 1D or 2D, got shape {tuple(bt.shape)}")
    bt = bt.contiguous()
    sl = seq_lens.reshape(-1).to(device=device, dtype=torch.int32).contiguous()
    if bt.shape[0] < B:
        raise ValueError(f"block_tables has {bt.shape[0]} rows for batch B={B}")
    if sl.numel() < B:
        raise ValueError(f"seq_lens has {sl.numel()} entries for batch B={B}")
    return bt, sl, int(bt.shape[1])


def _block_h_and_tiles(G: int) -> Tuple[int, int]:
    """Tile GQA group size ``G`` with ``BLOCK_H in {16, 32}`` so MQA ``G >= 64`` never blows registers."""
    block_h = min(32, max(16, 1 << (G - 1).bit_length()))
    n_h_tiles = (G + block_h - 1) // block_h
    return block_h, n_h_tiles


def _decode_manifold_hopper_impl(
    q_rot: torch.Tensor,  # [B, H_kv, G, D]
    kv_cache: torch.Tensor,  # [num_blocks, H_kv, sub_bytes] uint8
    block_tables: torch.Tensor,  # [B, max_blocks] int32
    seq_lens: torch.Tensor,  # [B] int32
    config: ManifoldKVConfig,
    is_e8_k: bool,
    is_e8_v: bool,
    is_s4d_k: bool = False,
    is_s4d_v: bool = False,
    scale: float | None = None,
    num_splits: int | None = None,
    max_seq_len: int | None = None,
    codebook: str = "lm",
) -> torch.Tensor:
    if not HAVE_TRITON:
        raise RuntimeError("Triton is required for Hopper FP8-MMA decode")
    if config.k_bits not in (2, 4) or config.v_bits not in (2, 4):
        raise ValueError(f"Hopper FP8-MMA kernel currently supports 2/4-bit K/V, got {config.k_bits}/{config.v_bits}")
    if (is_e8_k and config.k_bits != 2) or (is_e8_v and config.v_bits != 2):
        raise ValueError("Fused algebraic E8 unpack currently targets 2-bit K/V")
    if (is_s4d_k and config.k_bits != 2) or (is_s4d_v and config.v_bits != 2):
        raise ValueError("Fused 1-KB S4D LUT unpack targets 2-bit K/V")

    if config.sub_block != SUB_BLOCK:
        raise ValueError(f"Hopper FP8-MMA kernel requires config.sub_block == {SUB_BLOCK}, got {config.sub_block}")
    B, H_kv, G, D = q_rot.shape
    if H_kv <= 0 or G <= 0:
        raise ValueError(f"Hopper FP8-MMA decode requires H_kv > 0 and G > 0, got H_kv={H_kv}, G={G}")
    if D < 32 or (D & (D - 1)) != 0:
        raise ValueError(f"Hopper FP8-MMA decode requires power-of-two head_dim >= 32, got {D}")
    if q_rot.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"Hopper FP8-MMA decode requires float16/bfloat16 q_rot (not {q_rot.dtype})")
    _check_fp8_mma_supported(q_rot.device, "decode_manifold_hopper_fp8mma")
    out_dtype = torch.bfloat16 if q_rot.dtype == torch.bfloat16 else torch.float16
    out_bf16 = 1 if out_dtype == torch.bfloat16 else 0
    if B == 0:
        return torch.empty((0, H_kv, G, D), device=q_rot.device, dtype=out_dtype)
    sm_scale = (D ** -0.5) if scale is None else float(scale)
    layout = subblock_layout(D, config, sub_blk=SUB_BLOCK)

    if kv_cache.dim() != 3 or kv_cache.shape[1] < H_kv or kv_cache.shape[2] != layout["total"][1]:
        raise ValueError(
            f"kv_cache must be [num_blocks, >=H_kv({H_kv}), {layout['total'][1]}] uint8, got {tuple(kv_cache.shape)}"
        )
    if kv_cache.stride(-1) != 1:
        kv_cache = kv_cache.contiguous()
    bt, sl, max_bt_cols = _normalize_hopper_bt_sl(block_tables, seq_lens, B, q_rot.device)
    num_kv_blks = int(kv_cache.shape[0])

    if num_splits is None:
        if max_seq_len is not None:
            max_seq = int(max_seq_len)
        elif _is_cuda_capturing(q_rot.device):
            max_seq = max_bt_cols * SUB_BLOCK
        else:
            max_seq = int(sl.max().item()) if sl.numel() else 0
        splits = _choose_splits(B, H_kv, max_seq, device=q_rot.device, G=G, D=D)
    else:
        splits = _normalize_num_splits(num_splits)
    block_h, n_h_tiles = _block_h_and_tiles(G)

    cb_kind = str(codebook).strip().lower()
    use_dp2_k = 1 if (cb_kind in ("dp_e4m3", "dp", "e4m3", "dp2") or (cb_kind in ("vllm", "auto") and resolve_vllm_codebook_kind(2) == "dp_e4m3")) else 0
    use_dp2_v = use_dp2_k
    cb4 = _get_cb4_fp8(q_rot.device, codebook=cb_kind)
    e8_off = _get_e8_off(q_rot.device)
    s4d_shapes16 = _get_s4d_shapes16_u32(q_rot.device)
    # FP8-MMA / <160 KiB SMEM GPUs always use num_stages=2 for >=2 CTA/SM occupancy
    stages = 2

    with _device_ctx(q_rot.device):
        if splits == 1:
            out = torch.empty((B, H_kv, G, D), device=q_rot.device, dtype=out_dtype)
            dummy_lse = torch.empty((1,), device=q_rot.device, dtype=torch.float32)
            _manifold_hopper_fp8mma_splitk_kernel[(B, H_kv * n_h_tiles, 1)](
                q_rot, kv_cache, bt, sl, cb4, cb4, e8_off, s4d_shapes16, out, dummy_lse,
                q_rot.stride(0), q_rot.stride(1), q_rot.stride(2), q_rot.stride(3),
                kv_cache.stride(0), kv_cache.stride(1),
                bt.stride(0),
                out.stride(0), out.stride(1), out.stride(2), 0, out.stride(3),
                0, 0, 0, 0,
                sm_scale,
                num_kv_blks,
                max_bt_cols,
                G,
                1,
                n_h_tiles,
                K_OFF=layout["k_codes"][0],
                V_OFF=layout["v_codes"][0],
                KSC_OFF=layout["k_sc"][0],
                VSC_OFF=layout["v_sc"][0],
                KMU_OFF=layout["k_mu"][0],
                VMU_OFF=layout["v_mu"][0],
                K_BITS=config.k_bits,
                V_BITS=config.v_bits,
                IS_E8_K=is_e8_k,
                IS_E8_V=is_e8_v,
                IS_S4D_K=is_s4d_k,
                IS_S4D_V=is_s4d_v,
                USE_DP2_K=use_dp2_k,
                USE_DP2_V=use_dp2_v,
                OUT_BF16=out_bf16,
                BLOCK_H=block_h,
                D=D,
                DIRECT_OUT=1,
                num_warps=4,
                num_stages=stages,
            )
            return out

        part_o = torch.empty((B, H_kv, G, splits, D), device=q_rot.device, dtype=torch.float32)
        part_lse = torch.empty((B, H_kv, G, splits), device=q_rot.device, dtype=torch.float32)

        grid = (B, H_kv * n_h_tiles, splits)
        _manifold_hopper_fp8mma_splitk_kernel[grid](
            q_rot, kv_cache, bt, sl, cb4, cb4, e8_off, s4d_shapes16, part_o, part_lse,
            q_rot.stride(0), q_rot.stride(1), q_rot.stride(2), q_rot.stride(3),
            kv_cache.stride(0), kv_cache.stride(1),
            bt.stride(0),
            part_o.stride(0), part_o.stride(1), part_o.stride(2), part_o.stride(3), part_o.stride(4),
            part_lse.stride(0), part_lse.stride(1), part_lse.stride(2), part_lse.stride(3),
            sm_scale,
            num_kv_blks,
            max_bt_cols,
            G,
            splits,
            n_h_tiles,
            K_OFF=layout["k_codes"][0],
            V_OFF=layout["v_codes"][0],
            KSC_OFF=layout["k_sc"][0],
            VSC_OFF=layout["v_sc"][0],
            KMU_OFF=layout["k_mu"][0],
            VMU_OFF=layout["v_mu"][0],
            K_BITS=config.k_bits,
            V_BITS=config.v_bits,
            IS_E8_K=is_e8_k,
            IS_E8_V=is_e8_v,
            IS_S4D_K=is_s4d_k,
            IS_S4D_V=is_s4d_v,
            USE_DP2_K=use_dp2_k,
            USE_DP2_V=use_dp2_v,
            OUT_BF16=out_bf16,
            BLOCK_H=block_h,
            D=D,
            DIRECT_OUT=0,
            num_warps=4,
            num_stages=stages,
        )

        out = torch.empty((B, H_kv, G, D), device=q_rot.device, dtype=out_dtype)
        _splitk_combine_kernel[(B, H_kv, G)](
            part_o, part_lse, out,
            part_o.stride(0), part_o.stride(1), part_o.stride(2), part_o.stride(3), part_o.stride(4),
            part_lse.stride(0), part_lse.stride(1), part_lse.stride(2), part_lse.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            NUM_SPLITS=splits,
            D=D,
            OUT_BF16=out_bf16,
            num_warps=2,
        )
    return out


def decode_manifold_hopper_fp8mma(
    q_rot: torch.Tensor,
    kv_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    config: ManifoldKVConfig,
    scale: float | None = None,
    num_splits: int | None = None,
    *,
    max_seq_len: int | None = None,
    codebook: str = "lm",
) -> torch.Tensor:
    """Hopper sm90 / Ada sm89 / Blackwell sm120 FP8-MMA fused ManifoldKV decode (`2b2b`, `4b2b`, `4b_s4d2b`, `4b4b`)."""
    return _decode_manifold_hopper_impl(
        q_rot, kv_cache, block_tables, seq_lens, config,
        is_e8_k=False, is_e8_v=False,
        is_s4d_k=bool(getattr(config, "k_use_s4d", False)),
        is_s4d_v=bool(getattr(config, "v_use_s4d", False)),
        scale=scale, num_splits=num_splits, max_seq_len=max_seq_len, codebook=codebook,
    )


def decode_manifold_e8_hopper_fp8mma(
    q_rot: torch.Tensor,
    kv_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    config: ManifoldKVConfig,
    scale: float | None = None,
    num_splits: int | None = None,
    *,
    max_seq_len: int | None = None,
    codebook: str = "lm",
) -> torch.Tensor:
    """FP8-MMA fused ManifoldKV v3 Algebraic E8 Voronoi 2-bit decode (`e8_2b2b`)."""
    return _decode_manifold_hopper_impl(
        q_rot, kv_cache, block_tables, seq_lens, config,
        is_e8_k=(config.k_bits == 2), is_e8_v=(config.v_bits == 2),
        is_s4d_k=False, is_s4d_v=False,
        scale=scale, num_splits=num_splits, max_seq_len=max_seq_len, codebook=codebook,
    )


def decode_manifold_s4d_hopper_fp8mma(
    q_rot: torch.Tensor,
    kv_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    config: ManifoldKVConfig,
    scale: float | None = None,
    num_splits: int | None = None,
    *,
    max_seq_len: int | None = None,
    codebook: str = "lm",
) -> torch.Tensor:
    """FP8-MMA fused ManifoldKV v4 16-shape SWAR S4D-2b decode (`s4d_2b2b`, `manifold_4b_s4d2b`)."""
    return _decode_manifold_hopper_impl(
        q_rot, kv_cache, block_tables, seq_lens, config,
        is_e8_k=False, is_e8_v=False,
        is_s4d_k=(config.k_bits == 2), is_s4d_v=(config.v_bits == 2),
        scale=scale, num_splits=num_splits, max_seq_len=max_seq_len, codebook=codebook,
    )


def decode_fp8_kv_hopper(
    q: torch.Tensor,
    k_fp8: torch.Tensor,
    v_fp8: torch.Tensor,
    k_sc: torch.Tensor,
    v_sc: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float | None = None,
    num_splits: int | None = None,
    *,
    max_seq_len: int | None = None,
) -> torch.Tensor:
    """Matched Hopper FP8 Tensor Core KV decode baseline (256 B/h/t)."""
    if not HAVE_TRITON:
        raise RuntimeError("Triton is required for decode_fp8_kv_hopper")
    B, H_kv, G, D = q.shape
    if H_kv <= 0 or G <= 0:
        raise ValueError(f"decode_fp8_kv_hopper requires H_kv > 0 and G > 0, got H_kv={H_kv}, G={G}")
    if D < 32 or (D & (D - 1)) != 0:
        raise ValueError(f"decode_fp8_kv_hopper requires power-of-two head_dim >= 32, got {D}")
    if q.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"decode_fp8_kv_hopper requires float16/bfloat16 q (not {q.dtype})")
    fnuz_dt = getattr(torch, "float8_e4m3fnuz", None)
    if fnuz_dt is not None and (k_fp8.dtype == fnuz_dt or v_fp8.dtype == fnuz_dt):
        raise ValueError("decode_fp8_kv_hopper expects OCP float8_e4m3fn KV (float8_e4m3fnuz is unsupported)")
    _check_fp8_mma_supported(q.device, "decode_fp8_kv_hopper")
    out_dtype = torch.bfloat16 if q.dtype == torch.bfloat16 else torch.float16
    out_bf16 = 1 if out_dtype == torch.bfloat16 else 0
    if B == 0:
        return torch.empty((0, H_kv, G, D), device=q.device, dtype=out_dtype)
    sm_scale = (D ** -0.5) if scale is None else float(scale)
    bt, sl, max_bt_cols = _normalize_hopper_bt_sl(block_tables, seq_lens, B, q.device)
    num_kv_blks = min(int(k_fp8.shape[0]), int(v_fp8.shape[0]), int(k_sc.shape[0]), int(v_sc.shape[0]))
    if num_splits is None:
        if max_seq_len is not None:
            max_seq = int(max_seq_len)
        elif _is_cuda_capturing(q.device):
            max_seq = max_bt_cols * SUB_BLOCK
        else:
            max_seq = int(sl.max().item()) if sl.numel() else 0
        splits = _choose_splits(B, H_kv, max_seq, device=q.device, G=G, D=D)
    else:
        splits = _normalize_num_splits(num_splits)
    block_h, n_h_tiles = _block_h_and_tiles(G)

    with _device_ctx(q.device):
        if splits == 1:
            out = torch.empty((B, H_kv, G, D), device=q.device, dtype=out_dtype)
            dummy_lse = torch.empty((1,), device=q.device, dtype=torch.float32)
            _fp8_kv_hopper_splitk_kernel[(B, H_kv * n_h_tiles, 1)](
                q, k_fp8, v_fp8, k_sc, v_sc, bt, sl, out, dummy_lse,
                q.stride(0), q.stride(1), q.stride(2), q.stride(3),
                k_fp8.stride(0), k_fp8.stride(1), k_fp8.stride(2), k_fp8.stride(3),
                v_fp8.stride(0), v_fp8.stride(1), v_fp8.stride(2), v_fp8.stride(3),
                k_sc.stride(0), k_sc.stride(1), k_sc.stride(2),
                v_sc.stride(0), v_sc.stride(1), v_sc.stride(2),
                bt.stride(0),
                out.stride(0), out.stride(1), out.stride(2), 0, out.stride(3),
                0, 0, 0, 0,
                sm_scale, num_kv_blks, max_bt_cols, G, 1, n_h_tiles,
                BLOCK_H=block_h, D=D, DIRECT_OUT=1, OUT_BF16=out_bf16,
                num_warps=4, num_stages=2,
            )
            return out

        part_o = torch.empty((B, H_kv, G, splits, D), device=q.device, dtype=torch.float32)
        part_lse = torch.empty((B, H_kv, G, splits), device=q.device, dtype=torch.float32)
        _fp8_kv_hopper_splitk_kernel[(B, H_kv * n_h_tiles, splits)](
            q, k_fp8, v_fp8, k_sc, v_sc, bt, sl, part_o, part_lse,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k_fp8.stride(0), k_fp8.stride(1), k_fp8.stride(2), k_fp8.stride(3),
            v_fp8.stride(0), v_fp8.stride(1), v_fp8.stride(2), v_fp8.stride(3),
            k_sc.stride(0), k_sc.stride(1), k_sc.stride(2),
            v_sc.stride(0), v_sc.stride(1), v_sc.stride(2),
            bt.stride(0),
            part_o.stride(0), part_o.stride(1), part_o.stride(2), part_o.stride(3), part_o.stride(4),
            part_lse.stride(0), part_lse.stride(1), part_lse.stride(2), part_lse.stride(3),
            sm_scale, num_kv_blks, max_bt_cols, G, splits, n_h_tiles,
            BLOCK_H=block_h, D=D, DIRECT_OUT=0, OUT_BF16=out_bf16,
            num_warps=4, num_stages=2,
        )
        out = torch.empty((B, H_kv, G, D), device=q.device, dtype=out_dtype)
        _splitk_combine_kernel[(B, H_kv, G)](
            part_o, part_lse, out,
            part_o.stride(0), part_o.stride(1), part_o.stride(2), part_o.stride(3), part_o.stride(4),
            part_lse.stride(0), part_lse.stride(1), part_lse.stride(2), part_lse.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            NUM_SPLITS=splits, D=D, OUT_BF16=out_bf16, num_warps=2,
        )
    return out


def decode_int8_kv_hopper(
    q: torch.Tensor,
    k_i8: torch.Tensor,
    v_i8: torch.Tensor,
    k_sc: torch.Tensor,
    v_sc: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float | None = None,
    num_splits: int | None = None,
    *,
    max_seq_len: int | None = None,
) -> torch.Tensor:
    """INT8 KV decode baseline (260 B/h/t) routed through identical FP8-MMA tile."""
    return decode_fp8_kv_hopper(
        q, k_i8.to(torch.float8_e4m3fn), v_i8.to(torch.float8_e4m3fn),
        k_sc, v_sc, block_tables, seq_lens, scale=scale, num_splits=num_splits,
        max_seq_len=max_seq_len,
    )


def decode_tq4_bf16_hopper(
    q: torch.Tensor,
    k_codes: torch.Tensor,
    v_codes: torch.Tensor,
    k_sc: torch.Tensor,
    v_sc: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    scale: float | None = None,
    num_splits: int | None = None,
    *,
    max_seq_len: int | None = None,
    codebook: str = "lm",
) -> torch.Tensor:
    """TurboQuant 4-bit dequant-to-BF16/FP16 baseline (132 B/h/t, BF16/FP16 Tensor Cores)."""
    if not HAVE_TRITON:
        raise RuntimeError("Triton is required for decode_tq4_bf16_hopper")
    B, H_kv, G, D = q.shape
    if H_kv <= 0 or G <= 0:
        raise ValueError(f"decode_tq4_bf16_hopper requires H_kv > 0 and G > 0, got H_kv={H_kv}, G={G}")
    if D < 16 or (D & (D - 1)) != 0:
        raise ValueError(f"decode_tq4_bf16_hopper requires power-of-two head_dim >= 16, got {D}")
    if q.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError(f"decode_tq4_bf16_hopper requires float16/bfloat16 q (not {q.dtype})")
    use_fp16_mma = 0
    if q.device.type == "cuda" and not _is_rocm_hip():
        try:
            idx = q.device.index if q.device.index is not None else int(torch.cuda.current_device())
            if torch.cuda.get_device_capability(idx)[0] < 8:
                use_fp16_mma = 1
        except Exception:
            pass
    out_dtype = (
        torch.bfloat16
        if (q.dtype == torch.bfloat16 and not use_fp16_mma)
        else torch.float16
    )
    out_bf16 = 1 if out_dtype == torch.bfloat16 else 0
    if B == 0:
        return torch.empty((0, H_kv, G, D), device=q.device, dtype=out_dtype)
    sm_scale = (D ** -0.5) if scale is None else float(scale)
    bt, sl, max_bt_cols = _normalize_hopper_bt_sl(block_tables, seq_lens, B, q.device)
    num_kv_blks = min(int(k_codes.shape[0]), int(v_codes.shape[0]), int(k_sc.shape[0]), int(v_sc.shape[0]))
    if num_splits is None:
        if max_seq_len is not None:
            max_seq = int(max_seq_len)
        elif _is_cuda_capturing(q.device):
            max_seq = max_bt_cols * SUB_BLOCK
        else:
            max_seq = int(sl.max().item()) if sl.numel() else 0
        splits = _choose_splits(B, H_kv, max_seq, device=q.device, G=G, D=D)
    else:
        splits = _normalize_num_splits(num_splits)
    block_h, n_h_tiles = _block_h_and_tiles(G)
    cb_dt = torch.float16 if use_fp16_mma else torch.bfloat16
    cb4_bf16 = _get_cb4_bf16(q.device, codebook=codebook, dtype=cb_dt)
    if use_fp16_mma or _is_rocm_hip():
        stages = 1
    else:
        stages = 2 if (D > 128 or _get_smem_optin_bytes(q.device) < 163840) else 3

    with _device_ctx(q.device):
        if splits == 1:
            out = torch.empty((B, H_kv, G, D), device=q.device, dtype=out_dtype)
            dummy_lse = torch.empty((1,), device=q.device, dtype=torch.float32)
            _tq4_bf16_splitk_kernel[(B, H_kv * n_h_tiles, 1)](
                q, k_codes, v_codes, k_sc, v_sc, cb4_bf16, bt, sl, out, dummy_lse,
                q.stride(0), q.stride(1), q.stride(2), q.stride(3),
                k_codes.stride(0), k_codes.stride(1), k_codes.stride(2), k_codes.stride(3),
                v_codes.stride(0), v_codes.stride(1), v_codes.stride(2), v_codes.stride(3),
                k_sc.stride(0), k_sc.stride(1), k_sc.stride(2),
                v_sc.stride(0), v_sc.stride(1), v_sc.stride(2),
                bt.stride(0),
                out.stride(0), out.stride(1), out.stride(2), 0, out.stride(3),
                0, 0, 0, 0,
                sm_scale, num_kv_blks, max_bt_cols, G, 1, n_h_tiles,
                BLOCK_H=block_h, D=D, DIRECT_OUT=1, OUT_BF16=out_bf16, USE_FP16_MMA=use_fp16_mma,
                num_warps=4, num_stages=stages,
            )
            return out

        part_o = torch.empty((B, H_kv, G, splits, D), device=q.device, dtype=torch.float32)
        part_lse = torch.empty((B, H_kv, G, splits), device=q.device, dtype=torch.float32)
        _tq4_bf16_splitk_kernel[(B, H_kv * n_h_tiles, splits)](
            q, k_codes, v_codes, k_sc, v_sc, cb4_bf16, bt, sl, part_o, part_lse,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k_codes.stride(0), k_codes.stride(1), k_codes.stride(2), k_codes.stride(3),
            v_codes.stride(0), v_codes.stride(1), v_codes.stride(2), v_codes.stride(3),
            k_sc.stride(0), k_sc.stride(1), k_sc.stride(2),
            v_sc.stride(0), v_sc.stride(1), v_sc.stride(2),
            bt.stride(0),
            part_o.stride(0), part_o.stride(1), part_o.stride(2), part_o.stride(3), part_o.stride(4),
            part_lse.stride(0), part_lse.stride(1), part_lse.stride(2), part_lse.stride(3),
            sm_scale, num_kv_blks, max_bt_cols, G, splits, n_h_tiles,
            BLOCK_H=block_h, D=D, DIRECT_OUT=0, OUT_BF16=out_bf16, USE_FP16_MMA=use_fp16_mma,
            num_warps=4, num_stages=stages,
        )
        out = torch.empty((B, H_kv, G, D), device=q.device, dtype=out_dtype)
        _splitk_combine_kernel[(B, H_kv, G)](
            part_o, part_lse, out,
            part_o.stride(0), part_o.stride(1), part_o.stride(2), part_o.stride(3), part_o.stride(4),
            part_lse.stride(0), part_lse.stride(1), part_lse.stride(2), part_lse.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            NUM_SPLITS=splits, D=D, OUT_BF16=out_bf16, num_warps=2,
        )
    return out
