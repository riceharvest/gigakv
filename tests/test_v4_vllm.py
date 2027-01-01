"""Comprehensive & adversarial tests for ManifoldKV v4 vLLM ops, backend, and plugin.

Covers:
1. Asymmetric K/V end-to-end (`manifold_4b2b`, `manifold_4b_s4d2b`, `manifold_3b2b`,
   `manifold_3b3b`, `manifold_4b3b`, `manifold_5b4b_fp16`) on GPU Triton & CPU PyTorch.
2. 16-shape SWAR sign-XOR `S4D-2b` exact 256/256 bit parity vs LUT, fast `RHT2`,
   single-launch `_rotate_kv_pair`, Weight-CS++, and online per-block Value-coherence `c_b*`.
3. Layer-0 key skip (`MANIFOLD_KV_SKIP_L0_KEYS`) + hybrid LCM blowup guard (vLLM #75841).
4. Direct compressed-history prefill (`q_len > 16`, zero BF16 HBM scratch unpack) parity.
5. Unified MTP / speculative verify fast path (`q_len in {1,2,4,8,16}`), 2-page commit
   `BlockPool` tail ring, O(1) rollback with poisoned draft tokens, and CUDA graph safety.
6. APC-safe `P=16` Causal Anchor-Page mode (`M=4`, 4x smaller tail `k_tail: 8 -> 2`),
   multi-turn APC append invariance, `Manifold-Nested` runtime demotion (`K4V4->K4V2->K2V2`)
   protecting recent tool-call turns, FP64-reanchored Dual-Band DC phase at `pos=900_000`,
   and extreme-value needle retrieval at `pos=900_000`.
7. Hostile / degenerate edge cases (`NaN`, `Inf`, `0xFF`, `0-len`, `B=0`, bias `+316`).
"""
from __future__ import annotations

import math
import sys
import types

import pytest
import torch
import torch.nn.functional as F

import manifold_kv.plugin as plugin
import manifold_kv.serve as serve
import manifold_kv.vllm_backend as vllm_backend
from manifold_kv.layout import PRESETS, pack_indices, unpack_indices
from manifold_kv.vllm_ops import (
    ANCHOR_MACRO_PERIOD,
    ANCHOR_PAGE_SIZE,
    NUM_EXACT_SINKS,
    S4D_DEBIASED_GAIN,
    TIER_K2V2,
    TIER_K4V2,
    TIER_K4V4,
    TwoPageCommitTailRing,
    _get_s4d_lut_f32,
    _get_s4d_lut_fp8,
    _get_s4d_lut_fp16,
    _get_s4d_swar_f32,
    _get_s4d_swar_fp8,
    _get_s4d_swar_fp16,
    _rotate_kv_pair,
    anchor_page_amortized_bytes_per_head_per_token,
    anchor_page_slot_size,
    bp_tail_write_slice,
    build_rht2_matrix,
    build_rht2_signs,
    build_rht_matrix,
    compute_bp_tail_layout,
    compute_online_v_coherence_scale,
    compute_safe_l0_skip_config,
    compute_weight_cs_precond,
    dual_band_carrier_logit_addback,
    dual_band_phase_reanchored,
    get_manifold_preset,
    manifold_anchor_page_dequant,
    manifold_anchor_page_store,
    manifold_dequant_kv,
    manifold_nested_decode_attention,
    manifold_nested_dequant_page,
    manifold_nested_encode_page,
    manifold_paged_batched_verify_attention,
    manifold_paged_compressed_prefill_attention,
    manifold_paged_decode_attention,
    manifold_paged_verify_attention,
    manifold_store,
    manifold_tail_update_and_flush,
    manifold_tail_write_verify,
    manifold_unpack_paged_to_bf16,
    pack_bits,
    parse_layer_index,
    rht2_forward,
    rht2_inverse,
    s4d_decode_swar_fp8_torch,
    should_skip_layer0_keys,
    slot_size,
    unpack_bits,
)


def _device() -> torch.device:
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def _ref_causal_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scale: float,
    *,
    cached_len: int,
    sliding_window: int = 0,
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact FP32 reference causal attention over `[q_len, Hq, D]` vs `[kv_len, Hk, D]`."""
    q_len, Hq, D = q.shape
    kv_len, Hk, _ = k.shape
    G = Hq // Hk
    kh = k.float().transpose(0, 1).repeat_interleave(G, dim=0)
    vh = v.float().transpose(0, 1).repeat_interleave(G, dim=0)
    qh = q.float().transpose(0, 1)
    logits = torch.bmm(qh, kh.transpose(1, 2)) * scale
    q_pos = torch.arange(cached_len, cached_len + q_len, device=q.device)[:, None]
    k_pos = torch.arange(kv_len, device=q.device)[None, :]
    mask = k_pos <= q_pos
    if sliding_window > 0:
        mask = mask & (k_pos >= (q_pos - sliding_window + 1))
    logits = logits.masked_fill(~mask.unsqueeze(0), float("-inf"))
    if sinks is not None:
        sc = sinks.to(device=q.device, dtype=torch.float32).view(Hq, 1, 1).expand(Hq, q_len, 1)
        probs = F.softmax(torch.cat([logits, sc], dim=-1), dim=-1)[..., :-1]
    else:
        probs = F.softmax(logits, dim=-1)
    return torch.bmm(probs, vh).transpose(0, 1)


# ---------------------------------------------------------------------------
# 1. Asymmetric K/V end-to-end (Triton GPU + PyTorch CPU) & 3-bit packing
# ---------------------------------------------------------------------------
def test_3bit_pack_unpack_exact_layout_parity():
    torch.manual_seed(7)
    for D in (64, 128, 256):
        codes = torch.randint(0, 8, (5, 4, D), dtype=torch.long)
        p_ops = pack_bits(codes, 3)
        p_lay = pack_indices(codes, 3)
        assert torch.equal(p_ops, p_lay)
        assert torch.equal(unpack_bits(p_ops, 3, D), codes)
        assert torch.equal(unpack_indices(p_ops, 3, D), codes)
    # Boundary patterns: all-0, all-7, alternating
    for val in (0, 7):
        c = torch.full((2, 64), val, dtype=torch.long)
        assert torch.equal(unpack_bits(pack_bits(c, 3), 3, 64), c)


@pytest.mark.parametrize(
    "preset_name",
    [
        "manifold_4b2b",
        "manifold_4b_s4d2b",
        "manifold_3b2b",
        "manifold_3b3b",
        "manifold_4b3b",
        "manifold_5b4b_fp16",
    ],
)
@pytest.mark.parametrize("head_dim", [64, 128])
def test_asymmetric_kv_store_unpack_decode_and_tail_flush_parity(
    preset_name: str, head_dim: int
):
    dev = _device()
    torch.manual_seed(42)
    preset = get_manifold_preset(preset_name)
    Hk, Hq, block_size, L = 2, 8, 64, 96
    ss = slot_size(head_dim, preset, block_size=block_size)
    R = build_rht_matrix(head_dim, dev)

    kv_cache = torch.full((6, block_size, Hk, ss), 0xFF, device=dev, dtype=torch.uint8)
    k = torch.randn((L, Hk, head_dim), device=dev, dtype=torch.bfloat16) + 0.5
    v = torch.randn((L, Hk, head_dim), device=dev, dtype=torch.bfloat16) - 0.3
    slots = torch.arange(L, device=dev, dtype=torch.int64)
    manifold_store(k, v, kv_cache, slots, R, preset)

    bt = torch.tensor([[0, 1]], device=dev, dtype=torch.int32)
    sl = torch.tensor([L], device=dev, dtype=torch.int32)
    ks, vs = manifold_dequant_kv(kv_cache, bt, sl, head_dim, R, preset)
    assert torch.isfinite(ks[0]).all() and torch.isfinite(vs[0]).all()

    # Relative reconstruction sanity: K at 4b/5b should be sharp (<0.15), 3b (<0.26)
    rel_k = (ks[0].float() - k.float()).norm() / k.float().norm()
    rel_v = (vs[0].float() - v.float()).norm() / v.float().norm()
    assert rel_k.item() < (0.28 if preset.k_bits == 3 else 0.16)
    assert rel_v.item() < (0.45 if preset.v_bits == 2 else 0.28)

    # Decode attention parity vs exact dequantized KV reference
    q = torch.randn((1, Hq, head_dim), device=dev, dtype=torch.bfloat16)
    scale = 1.0 / math.sqrt(head_dim)
    out_dec = manifold_paged_decode_attention(q, kv_cache, bt, sl, R, preset, scale)
    ref_dec = _ref_causal_attention(
        q, ks[0], vs[0], scale, cached_len=L - 1
    )
    assert torch.isfinite(out_dec).all()
    assert torch.allclose(out_dec.float(), ref_dec.float(), atol=3e-2, rtol=3e-2)

    if dev.type == "cuda":
        # Triton unpack parity against manifold_dequant_kv (rotated space)
        ks_rot, vs_rot = manifold_dequant_kv(
            kv_cache, bt, sl, head_dim, R, preset, rotated_space=True
        )
        k_u = torch.empty((L, Hk, head_dim), device=dev, dtype=torch.bfloat16)
        v_u = torch.empty_like(k_u)
        manifold_unpack_paged_to_bf16(kv_cache, bt[0], L, head_dim, preset, k_u, v_u)
        assert torch.allclose(k_u.float(), ks_rot[0].float(), atol=2e-2, rtol=2e-2)
        assert torch.allclose(v_u.float(), vs_rot[0].float(), atol=2e-2, rtol=2e-2)

        # Tail update + online flush at token 63 for asymmetric preset!
        tail_kv_buf = torch.zeros(
            (3, 64 * 2 * Hk * head_dim), device=dev, dtype=torch.bfloat16
        )
        tbt = torch.tensor([[1, 0]], device=dev, dtype=torch.int32)
        k64 = torch.randn((64, Hk, head_dim), device=dev, dtype=torch.bfloat16) + 1.0
        v64 = torch.randn((64, Hk, head_dim), device=dev, dtype=torch.bfloat16) - 0.5
        bp_tail_write_slice(
            kv_cache,
            tbt[0, :1],
            0,
            torch.matmul(k64[:63].float(), R).to(torch.bfloat16),
            torch.matmul(v64[:63].float(), R).to(torch.bfloat16),
            64,
            tail_kv_buf=tail_kv_buf,
        )
        bt_f = torch.tensor([[3]], device=dev, dtype=torch.int32)
        manifold_tail_update_and_flush(
            key=k64[63:64],
            value=v64[63:64],
            kv_cache=kv_cache,
            block_table=bt_f,
            seq_lens=torch.tensor([64], device=dev, dtype=torch.int32),
            R_v=R,
            R_k=R,
            preset=preset,
            tail_blk_table=tbt,
            tail_kv_buf=tail_kv_buf,
        )
        ks_f, vs_f = manifold_dequant_kv(
            kv_cache, bt_f, torch.tensor([64], device=dev, dtype=torch.int32), head_dim, R, preset
        )
        assert torch.isfinite(ks_f[0]).all() and torch.isfinite(vs_f[0]).all()
        rel_k63 = (ks_f[0][63].float() - k64[63].float()).norm() / k64[63].float().norm()
        assert rel_k63.item() < (0.35 if preset.k_bits == 3 else 0.18)


# ---------------------------------------------------------------------------
# 2. 16-shape SWAR sign-XOR S4D-2b, RHT2, batched KV rotate, Weight-CS++, c_b*
# ---------------------------------------------------------------------------
def test_s4d_swar_16_shape_exact_256_entry_bit_parity():
    dev = _device()
    all_bytes = torch.arange(256, device=dev, dtype=torch.uint8).unsqueeze(-1)
    # 1. FP8 SWAR (64 bytes = 1 L1 line) vs 256-entry FP8 LUT
    swar_fp8 = s4d_decode_swar_fp8_torch(all_bytes)  # [256, 4] float8_e4m3fn
    lut_fp8 = _get_s4d_lut_fp8(dev)
    assert _get_s4d_swar_fp8(dev).numel() == 16
    assert _get_s4d_swar_fp8(dev).element_size() * _get_s4d_swar_fp8(dev).numel() == 64
    assert torch.equal(swar_fp8.view(torch.uint8), lut_fp8.view(torch.uint8))

    # 2. FP16 SWAR (128 bytes = 1 L1 line) vs 256-entry FP16 LUT
    swar_fp16_tbl = _get_s4d_swar_fp16(dev).to(torch.int64) & 0xFFFFFFFF
    assert _get_s4d_swar_fp16(dev).numel() * 4 == 128
    raw = torch.arange(256, device=dev, dtype=torch.int64)
    w01 = swar_fp16_tbl[raw & 15, 0]
    w23 = swar_fp16_tbl[raw & 15, 1]
    s01 = (((raw >> 4) & 1) << 15) | (((raw >> 5) & 1) << 31)
    s23 = (((raw >> 6) & 1) << 15) | (((raw >> 7) & 1) << 31)
    v01, v23 = w01 ^ s01, w23 ^ s23
    dec_fp16 = torch.stack(
        [
            (v01 & 0xFFFF).to(torch.int16).view(torch.float16),
            ((v01 >> 16) & 0xFFFF).to(torch.int16).view(torch.float16),
            (v23 & 0xFFFF).to(torch.int16).view(torch.float16),
            ((v23 >> 16) & 0xFFFF).to(torch.int16).view(torch.float16),
        ],
        dim=-1,
    )
    assert torch.equal(dec_fp16.view(torch.uint16), _get_s4d_lut_fp16(dev).view(torch.uint16))

    # 3. FP32 SWAR (256 bytes) vs 256-entry FP32 LUT
    swar_f32_tbl = _get_s4d_swar_f32(dev).to(torch.int64) & 0xFFFFFFFF
    dec_f32 = torch.stack(
        [
            (swar_f32_tbl[raw & 15, j] ^ (((raw >> (4 + j)) & 1) << 31))
            .to(torch.int32)
            .view(torch.float32)
            for j in range(4)
        ],
        dim=-1,
    )
    assert torch.equal(dec_f32.view(torch.int32), _get_s4d_lut_f32(dev).view(torch.int32))


def test_rht2_orthogonality_batched_rotate_and_weight_cs():
    dev = _device()
    torch.manual_seed(11)
    for D in (64, 128, 256):
        d1, d2 = build_rht2_signs(D, dev, seed=1337)
        x = torch.randn((7, 4, D), device=dev, dtype=torch.float32)
        y = rht2_forward(x, d1, d2)
        x_rec = rht2_inverse(y, d1, d2)
        assert torch.allclose(x_rec, x, atol=1e-5, rtol=1e-5)
        M = build_rht2_matrix(D, dev, seed=1337)
        assert torch.allclose(M.T @ M, torch.eye(D, device=dev), atol=1e-5)
        assert torch.allclose(torch.matmul(x, M), y, atol=1e-4)

    # _rotate_kv_pair matches two standalone GEMMs for both shared R and distinct (R_k, R_v)
    R1 = build_rht_matrix(128, dev, seed=1)
    R2 = build_rht_matrix(128, dev, seed=2)
    k = torch.randn((16, 4, 128), device=dev, dtype=torch.bfloat16)
    v = torch.randn((16, 4, 128), device=dev, dtype=torch.bfloat16)
    kr_s, vr_s = _rotate_kv_pair(k, v, R1, R1, torch.bfloat16)
    assert torch.allclose(kr_s.float(), torch.matmul(k, R1.bfloat16()).float(), atol=1e-2)
    assert torch.allclose(vr_s.float(), torch.matmul(v, R1.bfloat16()).float(), atol=1e-2)
    kr_d, vr_d = _rotate_kv_pair(k, v, R1, R2, torch.bfloat16)
    assert torch.allclose(kr_d.float(), torch.matmul(k, R1.bfloat16()).float(), atol=1e-2)
    assert torch.allclose(vr_d.float(), torch.matmul(v, R2.bfloat16()).float(), atol=1e-2)

    # Weight-CS++ preconditioning
    wk = torch.randn((128, 256), device=dev) * torch.linspace(0.5, 4.0, 128, device=dev)[:, None]
    wq = torch.randn((128, 256), device=dev)
    dq, dkinv = compute_weight_cs_precond(wk, wq, rotary_dim=128)
    assert (dq >= 0.25).all() and (dq <= 4.0).all()
    assert torch.allclose(dq * dkinv, torch.ones(128, device=dev), atol=1e-5)


def test_online_value_coherence_cb_star_cpu_and_gpu(monkeypatch):
    dev = _device()
    torch.manual_seed(99)
    # Coherent block of values: shared signal + independent noise
    shared = torch.randn((1, 2, 128), device=dev) * 2.0
    y = shared.expand(64, 2, 128) + 0.5 * torch.randn((64, 2, 128), device=dev)
    # Simulate 2-bit OLS shrinkage ~ (1 - 0.10) * y + uncorrelated quantization error
    y_hat = 0.90 * y + 0.30 * torch.randn_like(y)
    c_star = compute_online_v_coherence_scale(y, y_hat)
    assert c_star.shape == (2,)
    assert torch.isfinite(c_star).all()
    assert (c_star > 1.01).all() and (c_star <= 2.0).all()

    # Degenerate zero & NaN inputs must stay finite >= 1.0
    c_zero = compute_online_v_coherence_scale(torch.zeros_like(y), torch.zeros_like(y))
    assert torch.equal(c_zero, torch.ones_like(c_zero))
    y_nan = y.clone()
    y_nan[0, 0, 0] = float("nan")
    assert torch.isfinite(compute_online_v_coherence_scale(y_nan, y_hat)).all()

    # End-to-end store with VLLM_MANIFOLD_VALUE_COHERENCE=1 on S4D-2b
    monkeypatch.setenv("VLLM_MANIFOLD_VALUE_COHERENCE", "1")
    preset_coh = get_manifold_preset("manifold_4b_s4d2b")
    assert preset_coh.v_use_coherence is True
    R = build_rht_matrix(128, dev)
    ss = slot_size(128, preset_coh, block_size=64)
    kv = torch.zeros((2, 64, 2, ss), device=dev, dtype=torch.uint8)
    k_in = torch.randn((64, 2, 128), device=dev, dtype=torch.bfloat16)
    v_in = (shared.expand(64, 2, 128) + 0.3 * torch.randn((64, 2, 128), device=dev)).to(torch.bfloat16)
    manifold_store(k_in, v_in, kv, torch.arange(64, device=dev, dtype=torch.int64), R, preset_coh)
    ks, vs = manifold_dequant_kv(
        kv,
        torch.tensor([[0]], device=dev, dtype=torch.int32),
        torch.tensor([64], device=dev, dtype=torch.int32),
        128,
        R,
        preset_coh,
    )
    assert torch.isfinite(ks[0]).all() and torch.isfinite(vs[0]).all()


# ---------------------------------------------------------------------------
# 3. Layer-0 key skip (MANIFOLD_KV_SKIP_L0_KEYS) + hybrid LCM blowup guard
# ---------------------------------------------------------------------------
def test_layer0_key_skip_and_hybrid_lcm_guard(monkeypatch):
    # Layer name parsing edge cases (must NOT false-match layers 10, 100, etc.)
    assert parse_layer_index("model.layers.0.self_attn.attn") == 0
    assert parse_layer_index("layers.0.attn") == 0
    assert parse_layer_index("l0") == 0
    assert parse_layer_index("model.layers.10.self_attn.attn") == 10
    assert parse_layer_index("model.layers.100.self_attn") == 100
    assert parse_layer_index("") is None
    assert parse_layer_index(None) is None

    # Disabled by default
    monkeypatch.delenv("MANIFOLD_KV_SKIP_L0_KEYS", raising=False)
    assert should_skip_layer0_keys(layer_name="model.layers.0.self_attn") is False

    # Enabled on dense model: only layer 0 skips
    monkeypatch.setenv("MANIFOLD_KV_SKIP_L0_KEYS", "1")
    assert should_skip_layer0_keys(layer_name="model.layers.0.self_attn", is_hybrid=False) is True
    assert should_skip_layer0_keys(layer_name="model.layers.1.self_attn", is_hybrid=False) is False
    assert should_skip_layer0_keys(layer_name="model.layers.10.self_attn", is_hybrid=False) is False

    # Hybrid model without separate page groups MUST block to prevent vLLM #75841 LCM blowup
    skip_hyb, sep_hyb, reason = compute_safe_l0_skip_config(
        is_hybrid=True,
        attn_block_size=64,
        mamba_block_size=1984,
        has_separate_page_groups=False,
    )
    assert skip_hyb is False and sep_hyb is False
    assert "blocked_hybrid" in reason
    assert should_skip_layer0_keys(layer_idx=0, is_hybrid=True, mamba_block_size=1984) is False

    # Hybrid model WITH separate homogeneous page groups safely allows L0 skip
    skip_sep, sep_ok, reason_sep = compute_safe_l0_skip_config(
        is_hybrid=True,
        attn_block_size=16,
        mamba_block_size=1984,
        has_separate_page_groups=True,
    )
    assert skip_sep is True and sep_ok is True
    assert reason_sep == "hybrid_separate_homogeneous_group"


# ---------------------------------------------------------------------------
# 4. Compressed-history prefill (q_len > 16, zero BF16 HBM scratch unpack)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("preset_name", ["manifold_2b2b", "manifold_4b2b", "manifold_4b_s4d2b", "manifold_3b2b"])
@pytest.mark.parametrize("q_len,cached_len", [(24, 64), (37, 150)])
def test_compressed_prefill_parity_vs_reference(
    preset_name: str, q_len: int, cached_len: int
):
    dev = _device()
    torch.manual_seed(2026)
    preset = get_manifold_preset(preset_name)
    Hk, Hq, D, block_size = 2, 8, 128, 64
    ss = slot_size(D, preset, block_size=block_size)
    R = build_rht_matrix(D, dev)
    kv_len = cached_len + q_len
    n_blks = (kv_len + block_size - 1) // block_size + 2

    kv_cache = torch.zeros((n_blks, block_size, Hk, ss), device=dev, dtype=torch.uint8)
    k_hist = torch.randn((cached_len, Hk, D), device=dev, dtype=torch.bfloat16) + 0.4
    v_hist = torch.randn((cached_len, Hk, D), device=dev, dtype=torch.bfloat16) - 0.2
    manifold_store(
        k_hist, v_hist, kv_cache, torch.arange(cached_len, device=dev, dtype=torch.int64), R, preset
    )

    bt_row = torch.arange(n_blks, device=dev, dtype=torch.int32)
    q_cur = torch.randn((q_len, Hq, D), device=dev, dtype=torch.bfloat16)
    k_cur = torch.randn((q_len, Hk, D), device=dev, dtype=torch.bfloat16)
    v_cur = torch.randn((q_len, Hk, D), device=dev, dtype=torch.bfloat16)
    scale = 1.0 / math.sqrt(D)

    # Exact sinks for positions 0..3
    sink_k = torch.zeros((2, NUM_EXACT_SINKS, Hk, D), device=dev, dtype=torch.bfloat16)
    sink_v = torch.zeros_like(sink_k)
    sink_k[0].copy_(torch.matmul(k_hist[:4].float(), R).to(torch.bfloat16))
    sink_v[0].copy_(torch.matmul(v_hist[:4].float(), R).to(torch.bfloat16))
    b2s = torch.full((n_blks,), -1, device=dev, dtype=torch.int32)
    b2s[0] = 0

    out_cmp = manifold_paged_compressed_prefill_attention(
        query=q_cur,
        key_cur=k_cur,
        value_cur=v_cur,
        kv_cache=kv_cache,
        block_table_row=bt_row,
        kv_len=kv_len,
        R_mat=R,
        preset=preset,
        scale=scale,
        exact_sink_k=sink_k,
        exact_sink_v=sink_v,
        blk_to_sink=b2s,
    )
    # Build exact reference from dequantized history (with sinks) + exact current chunk
    ks_dq, vs_dq = manifold_dequant_kv(
        kv_cache,
        bt_row.unsqueeze(0),
        torch.tensor([cached_len], device=dev, dtype=torch.int32),
        D,
        R,
        preset,
        out_dtype=torch.float32,
        sink_k=sink_k,
        sink_v=sink_v,
        blk_to_sink=b2s,
    )
    k_ref = torch.cat([ks_dq[0], k_cur.float()], dim=0)
    v_ref = torch.cat([vs_dq[0], v_cur.float()], dim=0)
    out_ref = _ref_causal_attention(q_cur, k_ref, v_ref, scale, cached_len=cached_len)
    assert torch.isfinite(out_cmp).all()
    assert torch.allclose(out_cmp.float(), out_ref.float(), atol=3.5e-2, rtol=3.5e-2)


def test_compressed_prefill_with_attn_sinks_and_sliding_window():
    """Regression test for _manifold_compressed_prefill_kernel with HAS_ATTN_SINKS=True."""
    dev = _device()
    torch.manual_seed(2027)
    preset = get_manifold_preset("manifold_4b_s4d2b")
    Hk, Hq, D, block_size = 2, 8, 128, 64
    cached_len, q_len = 80, 24
    kv_len = cached_len + q_len
    n_blks = (kv_len + block_size - 1) // block_size + 1
    ss = slot_size(D, preset, block_size=block_size)
    R = build_rht_matrix(D, dev)

    kv_cache = torch.zeros((n_blks, block_size, Hk, ss), device=dev, dtype=torch.uint8)
    k_hist = torch.randn((cached_len, Hk, D), device=dev, dtype=torch.bfloat16)
    v_hist = torch.randn((cached_len, Hk, D), device=dev, dtype=torch.bfloat16)
    manifold_store(
        k_hist, v_hist, kv_cache, torch.arange(cached_len, device=dev, dtype=torch.int64), R, preset
    )
    bt_row = torch.arange(n_blks, device=dev, dtype=torch.int32)
    q_cur = torch.randn((q_len, Hq, D), device=dev, dtype=torch.bfloat16)
    k_cur = torch.randn((q_len, Hk, D), device=dev, dtype=torch.bfloat16)
    v_cur = torch.randn((q_len, Hk, D), device=dev, dtype=torch.bfloat16)
    sinks = torch.randn((Hq,), device=dev, dtype=torch.float32) * 0.5
    scale = 1.0 / math.sqrt(D)

    ks_dq, vs_dq = manifold_dequant_kv(
        kv_cache,
        bt_row.unsqueeze(0),
        torch.tensor([cached_len], device=dev, dtype=torch.int32),
        D,
        R,
        preset,
        out_dtype=torch.float32,
    )
    k_ref = torch.cat([ks_dq[0], k_cur.float()], dim=0)
    v_ref = torch.cat([vs_dq[0], v_cur.float()], dim=0)

    for sw in (None, 48):
        out_cmp = manifold_paged_compressed_prefill_attention(
            query=q_cur,
            key_cur=k_cur,
            value_cur=v_cur,
            kv_cache=kv_cache,
            block_table_row=bt_row,
            kv_len=kv_len,
            R_mat=R,
            preset=preset,
            scale=scale,
            sliding_window=sw,
            sinks=sinks,
        )
        out_ref = _ref_causal_attention(
            q_cur, k_ref, v_ref, scale, cached_len=cached_len, sliding_window=sw or 0, sinks=sinks
        )
        assert torch.isfinite(out_cmp).all()
        assert torch.allclose(out_cmp.float(), out_ref.float(), atol=3.5e-2, rtol=3.5e-2)


# ---------------------------------------------------------------------------
# 5. Unified MTP / speculative verify (q_len in {1,2,4,8,16}), 2-page commit
#    tail ring rollback, and CUDA graph safety
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("q_len", [1, 2, 4, 8, 16])
def test_batched_mtp_verify_parity_and_causal_mask(q_len: int):
    dev = _device()
    torch.manual_seed(100 + q_len)
    preset = get_manifold_preset("manifold_4b_s4d2b")
    B, Hk, Hq, D, block_size = 3, 2, 8, 128, 64
    ss = slot_size(D, preset, block_size=block_size)
    R = build_rht_matrix(D, dev)
    n_blks_per_req = 3
    kv_cache = torch.zeros((B * n_blks_per_req + 2, block_size, Hk, ss), device=dev, dtype=torch.uint8)
    bt = torch.zeros((B, n_blks_per_req), device=dev, dtype=torch.int32)
    seq_lens_list = [64 + q_len, 80 + q_len, 128 + q_len]
    ks_ref_list, vs_ref_list = [], []
    for b in range(B):
        L = seq_lens_list[b]
        blks = list(range(b * n_blks_per_req + 1, (b + 1) * n_blks_per_req + 1))
        bt[b] = torch.tensor(blks, device=dev, dtype=torch.int32)
        kb = torch.randn((L, Hk, D), device=dev, dtype=torch.bfloat16)
        vb = torch.randn((L, Hk, D), device=dev, dtype=torch.bfloat16)
        slots = torch.cat(
            [
                torch.arange(blk * block_size, (blk + 1) * block_size, device=dev, dtype=torch.int64)
                for blk in blks
            ]
        )[:L]
        manifold_store(kb, vb, kv_cache, slots, R, preset)
        kdq, vdq = manifold_dequant_kv(
            kv_cache, bt[b : b + 1], torch.tensor([L], device=dev, dtype=torch.int32), D, R, preset
        )
        ks_ref_list.append(kdq[0])
        vs_ref_list.append(vdq[0])

    sl = torch.tensor(seq_lens_list, device=dev, dtype=torch.int32)
    q = torch.randn((B, q_len, Hq, D), device=dev, dtype=torch.bfloat16)
    scale = 1.0 / math.sqrt(D)
    out_batched = manifold_paged_batched_verify_attention(
        q, kv_cache, bt, sl, R, preset, scale, tail_ring_pages=1
    )
    assert out_batched.shape == (B, q_len, Hq, D)
    assert torch.isfinite(out_batched).all()
    for b in range(B):
        ref_b = _ref_causal_attention(
            q[b], ks_ref_list[b], vs_ref_list[b], scale, cached_len=seq_lens_list[b] - q_len
        )
        assert torch.allclose(out_batched[b].float(), ref_b.float(), atol=3e-2, rtol=3e-2)


def test_two_page_commit_tail_ring_rollback_and_zero_poisoning():
    """Adversarial speculative decode rollback test across page boundary (P=16):
    1. Start with 14 committed tokens in Page 0 (slots 0..13).
    2. Stage-1 verify 4 POISONED draft tokens (+1000.0) at positions 14..17 (crossing P=16!):
       - Must NEVER flush Page 0!
       - Batched verify must read all 18 tokens causally from the 2-page tail ring.
    3. Rollback & accept only 14 (0 draft accepted), then verify 4 CLEAN tokens at 14..17
       and commit accepted_len=18:
       - Page 0 (0..15) flushes ONCE cleanly with ZERO poison contamination!
       - Surviving accepted tokens (16..17) shift to ring slots 0..1 cleanly!
    """
    dev = _device()
    torch.manual_seed(321)
    preset = get_manifold_preset("manifold_4b2b")
    Hk, Hq, D, P = 2, 8, 128, 16
    ss = anchor_page_slot_size(D, preset, page_size=P)
    kv_cache = torch.zeros((8, P, Hk, ss), device=dev, dtype=torch.uint8)
    anchor_dc = torch.zeros((8, Hk, 2, D), device=dev, dtype=torch.float16)
    R = build_rht_matrix(D, dev)
    bt = torch.tensor([[1, 2, 3, 4]], device=dev, dtype=torch.int32)

    ring = TwoPageCommitTailRing(num_reqs=1, num_kv_heads=Hk, head_dim=D, page_size=P, device=dev)

    # Seed 14 committed tokens into ring (Stage 1 + commit without crossing P=16)
    k_init = torch.randn((1, 14, Hk, D), device=dev, dtype=torch.bfloat16)
    v_init = torch.randn((1, 14, Hk, D), device=dev, dtype=torch.bfloat16)
    ring.write_spec_candidates(k_init, v_init, kv_cache, bt, R)
    assert ring.commit_accepted(0, 14, kv_cache, bt[0], preset, R, anchor_dc_slab=anchor_dc) == 0
    assert ring.sealed_lens == [0]
    assert kv_cache.sum().item() == 0  # Nothing flushed yet

    # Stage 1: verify 4 POISONED draft tokens crossing page boundary (14..17 -> spans page 0 & page 1!)
    k_poison = torch.full((1, 4, Hk, D), 1000.0, device=dev, dtype=torch.bfloat16)
    v_poison = torch.full((1, 4, Hk, D), -1000.0, device=dev, dtype=torch.bfloat16)
    seq_lens_spec = ring.write_spec_candidates(k_poison, v_poison, kv_cache, bt, R)
    assert int(seq_lens_spec[0].item()) == 18
    # Uncommitted page MUST NOT be flushed during verify!
    assert ring.flushed_pages == []
    assert kv_cache.sum().item() == 0

    q_ver = torch.randn((1, 4, Hq, D), device=dev, dtype=torch.bfloat16)
    out_ver = manifold_paged_batched_verify_attention(
        q_ver,
        kv_cache,
        bt,
        seq_lens_spec,
        R,
        preset,
        1.0 / math.sqrt(D),
        tail_blk_table=ring.tail_blk_table,
        tail_kv_buf=ring.tail_kv_buf,
        tail_sub_blk=P,
        tail_ring_pages=2,
        anchor_dc_slab=anchor_dc,
    )
    assert torch.isfinite(out_ver).all()

    # Rollback poisoned candidates in O(1)
    assert ring.rollback(0) == 4
    assert ring.committed_lens == [14] and ring.pending_lens == [14]

    # Now verify 4 CLEAN tokens at positions 14..17 and commit all 18!
    k_clean = torch.randn((1, 4, Hk, D), device=dev, dtype=torch.bfloat16)
    v_clean = torch.randn((1, 4, Hk, D), device=dev, dtype=torch.bfloat16)
    ring.write_spec_candidates(k_clean, v_clean, kv_cache, bt, R)
    n_flushed = ring.commit_accepted(0, 18, kv_cache, bt[0], preset, R, anchor_dc_slab=anchor_dc)
    assert n_flushed == 1
    assert ring.sealed_lens == [16] and ring.committed_lens == [18]

    # Dequantize sealed Page 0 (positions 0..15): must match k_init + k_clean[:2], ZERO poison!
    k_dq, v_dq = manifold_anchor_page_dequant(
        kv_cache, bt[0], 16, D, R, preset, anchor_dc
    )
    k_gold = torch.cat([k_init[0], k_clean[0, :2]], dim=0)
    assert k_dq.abs().max().item() < 20.0  # Poison (+1000) completely absent!
    rel_err = (k_dq.float() - k_gold.float()).norm() / k_gold.float().norm()
    assert rel_err.item() < 0.20

    # Surviving tokens 16..17 shifted cleanly to ring slots 0..1
    ring_k = ring._ring_view(0)[:2, 0]
    expected_surv = torch.matmul(k_clean[0, 2:4].float(), R).to(torch.bfloat16)
    assert torch.allclose(ring_k.float(), expected_surv.float(), atol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mtp_batched_verify_cuda_graph_capture_and_replay():
    """Verify batched `(B, q_len=4)` MTP verify + Stage-1 tail write captures & replays in CUDA graph."""
    dev = torch.device("cuda")
    torch.manual_seed(55)
    preset = get_manifold_preset("manifold_4b_s4d2b")
    B, q_len, Hk, Hq, D, P = 2, 4, 2, 8, 128, 64
    ss = slot_size(D, preset, block_size=P)
    R = build_rht_matrix(D, dev)
    kv_cache = torch.zeros((8, P, Hk, ss), device=dev, dtype=torch.uint8)
    bt = torch.tensor([[1, 2], [3, 4]], device=dev, dtype=torch.int32)
    sl = torch.tensor([64 + q_len, 64 + q_len], device=dev, dtype=torch.int32)
    # Seed sealed block 0 for both requests
    for b in range(B):
        k0 = torch.randn((P, Hk, D), device=dev, dtype=torch.bfloat16)
        v0 = torch.randn((P, Hk, D), device=dev, dtype=torch.bfloat16)
        blk = int(bt[b, 0].item())
        manifold_store(
            k0, v0, kv_cache, torch.arange(blk * P, (blk + 1) * P, device=dev, dtype=torch.int64), R, preset
        )
    ring = TwoPageCommitTailRing(B, Hk, D, page_size=P, device=dev)
    q = torch.randn((B, q_len, Hq, D), device=dev, dtype=torch.bfloat16)
    k_cand = torch.randn((B, q_len, Hk, D), device=dev, dtype=torch.bfloat16)
    v_cand = torch.randn((B, q_len, Hk, D), device=dev, dtype=torch.bfloat16)
    scale = 1.0 / math.sqrt(D)

    # Warmup (populates caches & compiles Triton kernels)
    for _ in range(2):
        manifold_tail_write_verify(
            k_cand, v_cand, kv_cache, bt, sl, R, R,
            tail_blk_table=ring.tail_blk_table, tail_kv_buf=ring.tail_kv_buf, tail_sub_blk=P,
        )
        ref = manifold_paged_batched_verify_attention(
            q, kv_cache, bt, sl, R, preset, scale,
            max_seq_len=128, tail_blk_table=ring.tail_blk_table, tail_kv_buf=ring.tail_kv_buf,
            tail_sub_blk=P, tail_ring_pages=2,
        )
    torch.cuda.synchronize()

    # Capture CUDA graph
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        manifold_tail_write_verify(
            k_cand, v_cand, kv_cache, bt, sl, R, R,
            tail_blk_table=ring.tail_blk_table, tail_kv_buf=ring.tail_kv_buf, tail_sub_blk=P,
        )
        out_cg = manifold_paged_batched_verify_attention(
            q, kv_cache, bt, sl, R, preset, scale,
            max_seq_len=128, tail_blk_table=ring.tail_blk_table, tail_kv_buf=ring.tail_kv_buf,
            tail_sub_blk=P, tail_ring_pages=2,
        )
    g.replay()
    torch.cuda.synchronize()
    assert torch.isfinite(out_cg).all()
    assert torch.allclose(out_cg.float(), ref.float(), atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# 6. APC-safe P=16 Causal Anchor-Page, Manifold-Nested demotion, & 900K agentic tests
# ---------------------------------------------------------------------------
def test_anchor_page_16_wire_rate_tail_reduction_and_multi_turn_apc_invariance():
    dev = _device()
    # Wire rate & 4x tail reduction checks
    for dtype, expected_b in (
        ("manifold_2b2b", 76.0),
        ("manifold_s4d_2b2b", 76.0),
        ("manifold_4b2b", 108.0),
        ("manifold_4b_s4d2b", 108.0),
        ("manifold_4b4b", 140.0),
    ):
        assert anchor_page_amortized_bytes_per_head_per_token(128, dtype) == pytest.approx(expected_b)
        g = vllm_backend.anchor_page_geometry(8, dtype, page_size=16, macro_period=4)
        assert g["amortized_bytes_per_head_per_token"] == pytest.approx(expected_b)
        assert g["tail_memory_reduction"] == pytest.approx(4.0)
    # Exact k_tail: 8 -> 2 on 2b2b, 4 -> 1 on 4b4b
    assert vllm_backend.tail_blocks_per_seq("manifold_2b2b", block_size=64, exact_tail=64) == 8
    assert vllm_backend.tail_blocks_per_seq("manifold_2b2b", block_size=64, exact_tail=16) == 2
    assert vllm_backend.tail_blocks_per_seq("manifold_4b4b", block_size=64, exact_tail=64) == 4
    assert vllm_backend.tail_blocks_per_seq("manifold_4b4b", block_size=64, exact_tail=16) == 1
    assert compute_bp_tail_layout(64, 76, 128, tail_sub_blk=64)[0] == 8
    assert compute_bp_tail_layout(64, 76, 128, tail_sub_blk=16)[0] == 2

    # Multi-turn APC P=16 bit-exact prefix invariance:
    # Prompt A and Prompt B share prefix of length 48 (3 pages: anchor 0 + followers 1,2),
    # then diverge wildly at page 3 (with +500.0 outlier spikes in B!).
    torch.manual_seed(77)
    preset = get_manifold_preset("manifold_4b_s4d2b")
    Hk, Hq, D, P = 2, 8, 128, 16
    ss = anchor_page_slot_size(D, preset, page_size=P)
    R = build_rht_matrix(D, dev)
    k_shared = torch.randn((48, Hk, D), device=dev, dtype=torch.bfloat16) + 1.2
    v_shared = torch.randn((48, Hk, D), device=dev, dtype=torch.bfloat16) - 0.7
    k_a = torch.cat([k_shared, torch.randn((32, Hk, D), device=dev, dtype=torch.bfloat16)], dim=0)
    v_a = torch.cat([v_shared, torch.randn((32, Hk, D), device=dev, dtype=torch.bfloat16)], dim=0)
    k_b = torch.cat([k_shared, torch.full((32, Hk, D), 500.0, device=dev, dtype=torch.bfloat16)], dim=0)
    v_b = torch.cat([v_shared, torch.full((32, Hk, D), -500.0, device=dev, dtype=torch.bfloat16)], dim=0)

    kv_a = torch.zeros((8, P, Hk, ss), device=dev, dtype=torch.uint8)
    dc_a = torch.zeros((8, Hk, 2, D), device=dev, dtype=torch.float16)
    bt_a = torch.arange(8, device=dev, dtype=torch.int32)
    # Multi-turn incremental append for A (turn 1: 16, turn 2: 16, turn 3: 16, turn 4: 32)
    for s_pos, e_pos in ((0, 16), (16, 32), (32, 48), (48, 80)):
        manifold_anchor_page_store(k_a[s_pos:e_pos], v_a[s_pos:e_pos], kv_a, bt_a, s_pos, R, preset, dc_a)

    kv_b = torch.zeros((8, P, Hk, ss), device=dev, dtype=torch.uint8)
    dc_b = torch.zeros((8, Hk, 2, D), device=dev, dtype=torch.float16)
    bt_b = torch.arange(8, device=dev, dtype=torch.int32)
    # Single-shot encode for B
    manifold_anchor_page_store(k_b, v_b, kv_b, bt_b, 0, R, preset, dc_b)

    # Shared prefix pages 0, 1, 2 and anchor DC slab[0] MUST be 100% bit-for-bit identical!
    assert torch.equal(kv_a[:3], kv_b[:3])
    assert torch.equal(dc_a[0], dc_b[0])

    # Triton GPU + CPU decode attention over P=16 Anchor-Page cache matches dequant reference
    q = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16)
    scale = 1.0 / math.sqrt(D)
    out_dec = manifold_paged_decode_attention(
        q, kv_a, bt_a.unsqueeze(0), torch.tensor([80], device=dev, dtype=torch.int32),
        R, preset, scale, anchor_dc_slab=dc_a,
    )
    k_dq, v_dq = manifold_anchor_page_dequant(kv_a, bt_a, 80, D, R, preset, dc_a)
    ref_dec = _ref_causal_attention(q, k_dq, v_dq, scale, cached_len=79)
    assert torch.allclose(out_dec.float(), ref_dec.float(), atol=3e-2, rtol=3e-2)


def test_dual_band_fp64_phase_reanchor_and_needle_at_900k():
    """Verify FP64-reanchored Dual-Band DC phase & extreme-value needle retrieval at pos=900_000."""
    dev = _device()
    torch.manual_seed(900)
    pos_base = 900_000
    n_steps = 64
    M_fast = 16
    theta = 1_000_000.0
    omega = theta ** (-2.0 * torch.arange(M_fast, device=dev, dtype=torch.float64) / 128.0)

    # 1. Zero phase drift at pos=900_000 vs exact FP64 trig
    u, v = dual_band_phase_reanchored(pos_base, n_steps, omega)
    t_abs = pos_base + torch.arange(n_steps, device=dev, dtype=torch.float64)[:, None]
    u_exact = torch.cos(t_abs * omega[None, :]).float()
    v_exact = torch.sin(t_abs * omega[None, :]).float()
    assert (u - u_exact).abs().max().item() < 1e-5
    assert (v - v_exact).abs().max().item() < 1e-5

    # 2. Exact carrier logit add-back parity at pos=900_000
    q_fast = torch.randn((4, 2 * M_fast), device=dev, dtype=torch.float32)
    c_fast = torch.randn((2 * M_fast,), device=dev, dtype=torch.float32) * 5.0
    dz = dual_band_carrier_logit_addback(q_fast, c_fast, omega, pos_base, n_steps)
    # Reference: apply exact FP64 RoPE(pos_base + t) to c_fast and dot with q_fast
    c0, c1 = c_fast[0::2].double(), c_fast[1::2].double()
    ang = t_abs * omega[None, :]
    rc0 = c0[None, :] * torch.cos(ang) - c1[None, :] * torch.sin(ang)
    rc1 = c0[None, :] * torch.sin(ang) + c1[None, :] * torch.cos(ang)
    rc = torch.stack([rc0, rc1], dim=-1).reshape(n_steps, 2 * M_fast).float()
    dz_exact = torch.matmul(q_fast, rc.T)
    assert (dz - dz_exact).abs().max().item() < 1e-3

    # 3. Extreme-value needle retrieval at logical pos = 900_000 (with P=16 Anchor-Page 4b_s4d2b)
    preset = get_manifold_preset("manifold_4b_s4d2b")
    Hk, Hq, D, P = 2, 8, 128, 16
    ss = anchor_page_slot_size(D, preset, page_size=P)
    R = build_rht_matrix(D, dev)
    n_pages = 8  # window of 128 tokens anchored around logical pos=900_000
    L = n_pages * P
    k_win = torch.randn((L, Hk, D), device=dev, dtype=torch.bfloat16)
    v_win = torch.randn((L, Hk, D), device=dev, dtype=torch.bfloat16)
    needle_idx = 73  # represents logical pos = 900_000 + 73
    needle_dir = F.normalize(torch.randn((Hk, D), device=dev), dim=-1)
    needle_val = torch.randn((Hk, D), device=dev) * 4.0
    k_win[needle_idx] = (needle_dir * 8.0).to(torch.bfloat16)
    v_win[needle_idx] = needle_val.to(torch.bfloat16)

    kv_cache = torch.zeros((n_pages, P, Hk, ss), device=dev, dtype=torch.uint8)
    dc_slab = torch.zeros((n_pages, Hk, 2, D), device=dev, dtype=torch.float16)
    bt_row = torch.arange(n_pages, device=dev, dtype=torch.int32)
    manifold_anchor_page_store(k_win, v_win, kv_cache, bt_row, 0, R, preset, dc_slab)

    q_needle = needle_dir.repeat_interleave(Hq // Hk, dim=0).unsqueeze(0).to(torch.bfloat16) * 2.0
    scale = 1.0 / math.sqrt(D)
    k_dq, v_dq = manifold_anchor_page_dequant(kv_cache, bt_row, L, D, R, preset, dc_slab)
    logits_exact = torch.einsum("hd,thd->ht", q_needle[0, ::4].float(), k_win.float()) * scale
    logits_dq = torch.einsum("hd,thd->ht", q_needle[0, ::4].float(), k_dq.float()) * scale
    # Top-1 retrieved token MUST be exact needle_idx
    assert (logits_dq.argmax(dim=-1) == needle_idx).all()
    p_exact = F.softmax(logits_exact, dim=-1)
    p_dq = F.softmax(logits_dq, dim=-1)
    kl = (p_exact * (p_exact.clamp_min(1e-9).log() - p_dq.clamp_min(1e-9).log())).sum(dim=-1).mean()
    assert kl.item() < 0.02


def test_manifold_nested_demotion_protects_recent_tool_call_turns():
    """Verify O(1) K4V4 -> K4V2 -> K2V2 demotion reclaims Plane-1 blocks on old turns
    without corrupting recent tool-call turns."""
    dev = _device()
    torch.manual_seed(404)
    Hk, Hq, D, P = 2, 8, 128, 32
    R = build_rht_matrix(D, dev)
    ctrl = vllm_backend.ManifoldNestedDemotionController(max_pages=16, device=dev)

    # Wire-rate verification: 144 / 110 / 76 B/h/t
    assert vllm_backend.nested_page_geometry(8, 128, 64, TIER_K4V4)["bytes_per_head_per_token"] == 144.0
    assert vllm_backend.nested_page_geometry(8, 128, 64, TIER_K4V2)["bytes_per_head_per_token"] == 110.0
    assert vllm_backend.nested_page_geometry(8, 128, 64, TIER_K2V2)["bytes_per_head_per_token"] == 76.0

    # Encode 8 turns (pages 0..7); turns 6..7 contain exact tool-call needle keys/values
    # Pick a needle direction orthogonal to the +0.3 constant bias so softmax cleanly selects it
    needle_dir = torch.tensor(
        [1.0 if i % 2 == 0 else -1.0 for i in range(D)], device=dev, dtype=torch.float32
    )
    needle_dir = F.normalize(needle_dir, dim=-1)
    pages = []
    raw_ks, raw_vs = [], []
    for p_idx in range(8):
        kp = torch.randn((P, Hk, D), device=dev, dtype=torch.float32) + 0.3
        vp = torch.randn((P, Hk, D), device=dev, dtype=torch.float32) - 0.2
        if p_idx == 7:
            kp[10] = needle_dir.unsqueeze(0).expand(Hk, D) * 16.0
            vp[10] = torch.linspace(-2.0, 2.0, D, device=dev).unsqueeze(0).expand(Hk, D)
        raw_ks.append(kp)
        raw_vs.append(vp)
        enc = manifold_nested_encode_page(kp, vp, R)
        pages.append(enc)
        ctrl.register_page(p_idx, enc, k1_blk_id=100 + p_idx, v1_blk_id=200 + p_idx, tier=TIER_K4V4)

    # Snapshot recent turn 7 before demotion
    k7_before, v7_before = manifold_nested_dequant_page(pages[7], ctrl.get_tier(7), R)

    # Pressure drops below 5% -> demote old turns 0..5 to K2V2, protecting recent turns 6..7!
    freed = ctrl.demote_under_pressure(
        list(range(8)), free_ratio=0.03, protect_recent_pages=2
    )
    assert len(freed) == 12  # 6 Plane-1-V + 6 Plane-1-K blocks reclaimed in O(1)
    for p_idx in range(6):
        assert ctrl.get_tier(p_idx) == TIER_K2V2
        assert pages[p_idx]["k_codes1"] is None and pages[p_idx]["v_codes1"] is None
    for p_idx in (6, 7):
        assert ctrl.get_tier(p_idx) == TIER_K4V4
        assert pages[p_idx]["k_codes1"] is not None and pages[p_idx]["v_codes1"] is not None

    # Recent tool-call turn 7 MUST be 100% bit-for-bit identical after old-turn demotion!
    k7_after, v7_after = manifold_nested_dequant_page(pages[7], ctrl.get_tier(7), R)
    assert torch.equal(k7_before, k7_after)
    assert torch.equal(v7_before, v7_after)

    # Demoted old turn 0 keys must stay unbiased (~unit gain via S4D_DEBIASED_GAIN, not -10.9% shrunk!)
    k0_k2, _ = manifold_nested_dequant_page(pages[0], TIER_K2V2, R)
    k0_norm_ratio = k0_k2.norm() / raw_ks[0].norm()
    assert 0.90 < k0_norm_ratio.item() < 1.15
    assert S4D_DEBIASED_GAIN == pytest.approx(1.0 / (1.0 - 0.0986))

    # Unified mixed-tier decode attention retrieves recent tool-call token accurately
    q_tool = needle_dir.unsqueeze(0).expand(Hq, D) * 8.0
    tiers = [ctrl.get_tier(i) for i in range(8)]
    out_nested = manifold_nested_decode_attention(q_tool, pages, tiers, R, 1.0 / math.sqrt(D))
    assert torch.isfinite(out_nested).all()
    target_v = raw_vs[7][10].repeat_interleave(Hq // Hk, dim=0)
    assert (out_nested - target_v).norm() / target_v.norm() < 0.15

    # Interop with @mkv-codec's NestedBlockEncoding via ManifoldNestedDemotionController
    from manifold_kv import codec as mkv_codec

    if hasattr(mkv_codec, "encode_nested_subblock") and hasattr(mkv_codec, "demote_nested_block"):
        k64 = torch.randn((64, Hk, D), device=dev, dtype=torch.float32)
        v64 = torch.randn((64, Hk, D), device=dev, dtype=torch.float32)
        blk_enc = mkv_codec.encode_nested_subblock(k64, v64)
        ctrl_codec = vllm_backend.ManifoldNestedDemotionController(max_pages=4, device=dev)
        ctrl_codec.register_page(0, blk_enc, k1_blk_id=10, v1_blk_id=20, tier=TIER_K4V4)
        freed_c1 = ctrl_codec.demote_pages([0], TIER_K4V2)
        assert freed_c1 == [20] and ctrl_codec.get_tier(0) == TIER_K4V2
        assert ctrl_codec.get_page(0).tier == TIER_K4V2
        freed_c2 = ctrl_codec.demote_pages([0], TIER_K2V2)
        assert freed_c2 == [10] and ctrl_codec.get_tier(0) == TIER_K2V2
        assert ctrl_codec.get_page(0).tier == TIER_K2V2


# ---------------------------------------------------------------------------
# 7. Hostile / degenerate edge cases (NaN, Inf, 0-len, B=0, bias=+316) & serve CLI
# ---------------------------------------------------------------------------
def test_hostile_nan_inf_empty_and_bias_316_edge_cases():
    dev = _device()
    preset = get_manifold_preset("manifold_4b_s4d2b")
    Hk, Hq, D, block_size = 2, 4, 64, 64
    ss = slot_size(D, preset, block_size=block_size)
    R = build_rht_matrix(D, dev)
    kv_cache = torch.full((4, block_size, Hk, ss), 0xFF, device=dev, dtype=torch.uint8)

    # Empty / 0-len inputs must return cleanly without crashing
    empty_k = torch.empty((0, Hk, D), device=dev, dtype=torch.bfloat16)
    empty_v = torch.empty((0, Hk, D), device=dev, dtype=torch.bfloat16)
    manifold_store(empty_k, empty_v, kv_cache, torch.empty((0,), device=dev, dtype=torch.int64), R, preset)
    out_b0 = manifold_paged_decode_attention(
        torch.empty((0, Hq, D), device=dev, dtype=torch.bfloat16),
        kv_cache,
        torch.empty((0, 2), device=dev, dtype=torch.int32),
        torch.empty((0,), device=dev, dtype=torch.int32),
        R,
        preset,
        1.0 / 8.0,
    )
    assert out_b0.shape == (0, Hq, D)
    out_q0 = manifold_paged_batched_verify_attention(
        torch.empty((2, 0, Hq, D), device=dev, dtype=torch.bfloat16),
        kv_cache,
        torch.zeros((2, 2), device=dev, dtype=torch.int32),
        torch.zeros((2,), device=dev, dtype=torch.int32),
        R,
        preset,
        1.0 / 8.0,
    )
    assert out_q0.shape == (2, 0, Hq, D)
    out_p0 = manifold_paged_compressed_prefill_attention(
        torch.empty((0, Hq, D), device=dev, dtype=torch.bfloat16),
        empty_k,
        empty_v,
        kv_cache,
        torch.zeros((2,), device=dev, dtype=torch.int32),
        0,
        R,
        preset,
        1.0 / 8.0,
    )
    assert out_p0.shape == (0, Hq, D)

    # Hostile NaN / +Inf / -Inf in sink tokens 0..3 + extreme Qwen2.5 bias=+316.0 on tokens 4..63
    k_hostile = torch.randn((64, Hk, D), device=dev, dtype=torch.bfloat16) + 316.0
    v_hostile = torch.randn((64, Hk, D), device=dev, dtype=torch.bfloat16) - 120.0
    k_hostile[0, 0, 0] = float("nan")
    k_hostile[1, 1, 3] = float("inf")
    v_hostile[2, 0, 5] = float("-inf")
    sink_mask = torch.zeros(64, device=dev, dtype=torch.bool)
    sink_mask[:4] = True
    manifold_store(
        k_hostile, v_hostile, kv_cache, torch.arange(64, device=dev, dtype=torch.int64),
        R, preset, sink_token_mask=sink_mask,
    )
    bt = torch.tensor([[0]], device=dev, dtype=torch.int32)
    sl = torch.tensor([64], device=dev, dtype=torch.int32)
    ks, vs = manifold_dequant_kv(kv_cache, bt, sl, D, R, preset)
    assert torch.isfinite(ks[0][4:]).all() and torch.isfinite(vs[0][4:]).all()
    # Bias=+316.0 must be captured accurately by FP16 rotated DC mean (<1% relative error!)
    rel_bias = (ks[0][4:].float() - k_hostile[4:].float()).norm() / k_hostile[4:].float().norm()
    assert rel_bias.item() < 0.01

    q = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16)
    out = manifold_paged_decode_attention(q, kv_cache, bt, sl, R, preset, 1.0 / 8.0)
    assert torch.isfinite(out).all()


def test_serve_cli_v4_flags_and_plugin_asymmetric_registration(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "vllm", None)
    monkeypatch.setattr(plugin, "HAVE_VLLM", False)
    monkeypatch.setattr(vllm_backend, "HAVE_VLLM", False)
    plugin.reset_registration()

    rc = serve.main(
        [
            "--dry-run",
            "Qwen/Qwen3-4B",
            "--kv-cache-dtype",
            "manifold_4b2b",
            "--anchor-page-16",
            "--skip-l0-keys",
            "--value-coherence",
            "--rotation",
            "rht2",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "--kv-cache-dtype manifold_4b2b" in out
    assert plugin._ALL_BACKEND_ENUM_MAP["manifold_4b2b"][0] == "MANIFOLD_4B2B"
    assert plugin._ALL_BACKEND_ENUM_MAP["manifold_4b_s4d2b"][0] == "MANIFOLD_4B_S4D2B"
    assert plugin._ALL_BACKEND_ENUM_MAP["manifold_3b2b"][0] == "MANIFOLD_3B2B"
    assert "manifold_4b_s4d2b" in PRESETS
    assert "manifold_4b_s4d2b" in plugin._BACKEND_ENUM_MAP


def test_vllm_attn_backend_uniform_batch_p16_and_asymmetric_specs(monkeypatch):
    """Test ManifoldAttentionBackend & ManifoldAttentionMetadataBuilder with stubbed vLLM
    (verifies UNIFORM_BATCH CUDA graphs under spec decode, 2-page commit tail allocation,
    P=16 get_preferred_block_size, and asymmetric 4b2b/4b_s4d2b specs)."""
    import importlib
    from dataclasses import dataclass

    class _FakeCGSupport:
        UNIFORM_SINGLE_TOKEN_DECODE = "UNIFORM_SINGLE_TOKEN_DECODE"
        UNIFORM_BATCH = "UNIFORM_BATCH"

    class _FakeAttentionType:
        DECODER = "DECODER"

    @dataclass(frozen=True)
    class _FakeAttentionSpec:
        block_size: int
        num_kv_heads: int
        head_size: int
        dtype: torch.dtype
        state_content_bytes: int | None = None
        extra_blocks_per_req: int = 0
        kv_quant_mode: object | None = None

    class _FakeTQBackend:
        pass

    class _FakeTQImpl:
        pass

    @dataclass
    class _FakeTQMeta:
        seq_lens: torch.Tensor
        slot_mapping: torch.Tensor
        block_table: torch.Tensor
        query_start_loc: torch.Tensor
        num_actual_tokens: int
        max_query_len: int
        max_seq_len: int
        is_prefill: bool = False
        num_decodes: int = 0
        num_decode_tokens: int = 0
        query_start_loc_cpu: torch.Tensor | None = None
        seq_lens_cpu: torch.Tensor | None = None

    class _FakeTQBuilder:
        _cudagraph_support = _FakeCGSupport.UNIFORM_SINGLE_TOKEN_DECODE

        def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
            self.kv_cache_spec = kv_cache_spec
            self.layer_names = layer_names
            self.vllm_config = vllm_config
            self.device = device
            self.reorder_batch_threshold = 1

    def _pkg(name):
        m = types.ModuleType(name)
        m.__path__ = []
        return m

    fake_cfg = types.SimpleNamespace(speculative_config=types.SimpleNamespace(num_speculative_tokens=3))
    mods = {
        "vllm": _pkg("vllm"),
        "vllm.config": _pkg("vllm.config"),
        "vllm.config.cache": types.ModuleType("vllm.config.cache"),
        "vllm.forward_context": types.ModuleType("vllm.forward_context"),
        "vllm.logger": types.ModuleType("vllm.logger"),
        "vllm.v1": _pkg("vllm.v1"),
        "vllm.v1.attention": _pkg("vllm.v1.attention"),
        "vllm.v1.attention.backend": types.ModuleType("vllm.v1.attention.backend"),
        "vllm.v1.attention.backends": _pkg("vllm.v1.attention.backends"),
        "vllm.v1.attention.backends.fa_utils": types.ModuleType("vllm.v1.attention.backends.fa_utils"),
        "vllm.v1.attention.backends.turboquant_attn": types.ModuleType("vllm.v1.attention.backends.turboquant_attn"),
        "vllm.v1.attention.backends.utils": types.ModuleType("vllm.v1.attention.backends.utils"),
        "vllm.v1.kv_cache_interface": types.ModuleType("vllm.v1.kv_cache_interface"),
    }
    mods["vllm.config"].get_current_vllm_config = lambda: fake_cfg
    mods["vllm.config.cache"].CacheDType = str
    mods["vllm.forward_context"].get_forward_context = lambda: None
    mods["vllm.logger"].init_logger = lambda name: types.SimpleNamespace(warning=lambda *a, **k: None, info=lambda *a, **k: None)
    mods["vllm.v1.attention.backend"].AttentionCGSupport = _FakeCGSupport
    mods["vllm.v1.attention.backend"].AttentionType = _FakeAttentionType
    mods["vllm.v1.attention.backend"].CommonAttentionMetadata = object
    mods["vllm.v1.attention.backend"].MultipleOf = lambda x: x
    mods["vllm.v1.attention.backends.fa_utils"].flash_attn_varlen_func = None
    mods["vllm.v1.attention.backends.fa_utils"].get_flash_attn_version = lambda head_size=128: None
    mods["vllm.v1.attention.backends.fa_utils"].is_flash_attn_varlen_func_available = lambda: False
    mods["vllm.v1.attention.backends.turboquant_attn"]._HAS_FLASH_ATTN = False
    mods["vllm.v1.attention.backends.turboquant_attn"].TurboQuantAttentionBackend = _FakeTQBackend
    mods["vllm.v1.attention.backends.turboquant_attn"].TurboQuantAttentionImpl = _FakeTQImpl
    mods["vllm.v1.attention.backends.turboquant_attn"].TurboQuantMetadata = _FakeTQMeta
    mods["vllm.v1.attention.backends.turboquant_attn"].TurboQuantMetadataBuilder = _FakeTQBuilder
    mods["vllm.v1.attention.backends.utils"].split_decodes_and_prefills = lambda cam, decode_threshold=1: (0, 1, 0, cam.num_actual_tokens)
    mods["vllm.v1.kv_cache_interface"].AttentionSpec = _FakeAttentionSpec
    mods["vllm.v1.kv_cache_interface"].KVCacheSpec = object

    import gigakv as _gkv_pkg
    import manifold_kv as _mkv_pkg

    had_vab_attr = hasattr(_mkv_pkg, "vllm_attn_backend")
    had_gkv_vab_attr = hasattr(_gkv_pkg, "vllm_attn_backend")
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    monkeypatch.delitem(sys.modules, "gigakv.vllm_attn_backend", raising=False)
    monkeypatch.setitem(sys.modules, "gigakv.vllm_attn_backend", None)
    sys.modules.pop("gigakv.vllm_attn_backend", None)
    monkeypatch.delitem(sys.modules, "manifold_kv.vllm_attn_backend", raising=False)
    monkeypatch.setitem(sys.modules, "manifold_kv.vllm_attn_backend", None)
    sys.modules.pop("manifold_kv.vllm_attn_backend", None)
    if not had_gkv_vab_attr:
        monkeypatch.setattr(_gkv_pkg, "vllm_attn_backend", None, raising=False)
    if not had_vab_attr:
        monkeypatch.setattr(_mkv_pkg, "vllm_attn_backend", None, raising=False)
    vab = importlib.import_module("manifold_kv.vllm_attn_backend")

    # 1. P=16 Anchor-Page get_preferred_block_size
    monkeypatch.delenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", raising=False)
    monkeypatch.delenv("MANIFOLD_KV_PAGE_SIZE", raising=False)
    assert vab.Manifold4BS4D2BBackend.get_preferred_block_size(16) == 64
    monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "1")
    assert vab.Manifold4BS4D2BBackend.get_preferred_block_size(16) == 16

    # 2. Asymmetric 4b_s4d2b customize_spec under P=16 & spec decode allocates 0 extra tail blocks
    #    (P=16 stores directly via anchor_dc_slab; stock spec-decode avoids unhooked tail split-brain).
    spec16 = _FakeAttentionSpec(block_size=16, num_kv_heads=4, head_size=128, dtype=torch.uint8)
    out16 = vab.Manifold4BS4D2BBackend.customize_spec(spec16)
    assert out16.state_content_bytes == anchor_page_slot_size(128, "manifold_4b_s4d2b", page_size=16)
    assert out16.extra_blocks_per_req == 0

    # 3. Speculative decode CUDA graph support upgraded to UNIFORM_BATCH!
    cg_sup = vab.ManifoldAttentionMetadataBuilder.get_cudagraph_support(fake_cfg, out16)
    assert cg_sup == _FakeCGSupport.UNIFORM_BATCH

    # 4. Metadata builder disables local tail under spec decode / P=16 (zero split-brain)
    vllm_cfg = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(max_num_seqs=16, enable_chunked_prefill=False),
        cache_config=types.SimpleNamespace(enable_prefix_caching=True, block_size=16),
        model_config=types.SimpleNamespace(max_model_len=4096),
        compilation_config=types.SimpleNamespace(max_cudagraph_capture_size=64, cudagraph_capture_sizes=[64]),
        speculative_config=types.SimpleNamespace(num_speculative_tokens=3),
    )
    kv_spec_local = types.SimpleNamespace(block_size=16, num_kv_heads=4, head_size=128, extra_blocks_per_req=0)
    builder = vab.ManifoldAttentionMetadataBuilder(kv_spec_local, ["l0"], vllm_cfg, torch.device("cpu"))
    assert builder._has_spec_decode is True
    assert builder._use_local_tail is False
    assert builder._tail_sub_blk == 16
    assert builder._tail_ring_pages == 1
    assert builder._use_anchor_page_16 is True

    # 5. All asymmetric backend classes registered
    for dt in ("manifold_4b2b", "manifold_4b_s4d2b", "manifold_3b2b", "manifold_3b3b", "manifold_4b3b", "manifold_5b4b_fp16"):
        assert dt in vab.MANIFOLD_BACKEND_CLASSES
        assert vab.MANIFOLD_BACKEND_CLASSES[dt].supports_kv_cache_dtype(dt) is True


@pytest.mark.parametrize("head_dim", [64, 128, 256, 512])
def test_v4_v5_head_dims_64_128_256_512_anchor16_nested_dual_band(head_dim: int):
    """KIndex / release-gate regression (#113): verify zero hidden D=128 assumptions across
    D in {64, 128, 256, 512} (Qwen3.8/Qwen4 D=256, Gemma-4-31B D=512) through
    manifold_4b_s4d2b + P=16 Anchor-Page + NestedBlockEncoding + Dual-Band DC."""
    from manifold_kv import codec as mkv_codec

    dev = _device()
    torch.manual_seed(700 + head_dim)
    preset = get_manifold_preset("manifold_4b_s4d2b")
    Hq, Hk, P = 8, 4, 16
    G = Hq // Hk
    scale = head_dim ** -0.5
    R = build_rht_matrix(head_dim, dev)

    # 1. P=16 Anchor-Page store + dequant + decode + verify parity
    L = 40
    ss = anchor_page_slot_size(head_dim, preset, page_size=P)
    kv_cache = torch.zeros((8, P, Hk, ss), device=dev, dtype=torch.uint8)
    dc_slab = torch.zeros((8, Hk, 2, head_dim), device=dev, dtype=torch.float16)
    bt_row = torch.arange(8, device=dev, dtype=torch.int32)
    k = torch.randn((L, Hk, head_dim), device=dev, dtype=torch.bfloat16) + 1.2
    v = torch.randn((L, Hk, head_dim), device=dev, dtype=torch.bfloat16)
    carrier = mkv_codec.estimate_fast_carrier_from_block0(
        k[:P], positions0=torch.arange(P, device=dev), rotary_dim=head_dim, block_size=P
    )
    manifold_anchor_page_store(
        k, v, kv_cache, bt_row, 0, R, preset, dc_slab, dual_band_carrier=carrier
    )
    kdq, vdq = manifold_anchor_page_dequant(
        kv_cache, bt_row, L, head_dim, R, preset, dc_slab, out_dtype=torch.float32
    )
    assert torch.isfinite(kdq).all() and torch.isfinite(vdq).all()
    q = torch.randn((1, Hq, head_dim), device=dev, dtype=torch.bfloat16)
    out = manifold_paged_decode_attention(
        q,
        kv_cache,
        bt_row.unsqueeze(0),
        torch.tensor([L], device=dev, dtype=torch.int32),
        R,
        preset,
        scale,
        anchor_dc_slab=dc_slab,
        dual_band_carrier=carrier,
    )
    assert out.shape == (1, Hq, head_dim) and torch.isfinite(out).all()
    kh = k.float().transpose(0, 1).repeat_interleave(G, dim=0)
    vh = v.float().transpose(0, 1).repeat_interleave(G, dim=0)
    ref = torch.einsum(
        "bht,htd->bhd",
        torch.softmax(torch.einsum("bhd,htd->bht", q.float(), kh) * scale, dim=-1),
        vh,
    )
    assert F.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item() > 0.90
    # Also verify tight kernel-vs-dequant parity (<0.02 max err) without carrier
    kv_nc = torch.zeros_like(kv_cache)
    dc_nc = torch.zeros_like(dc_slab)
    manifold_anchor_page_store(k, v, kv_nc, bt_row, 0, R, preset, dc_nc)
    kdq_nc, vdq_nc = manifold_anchor_page_dequant(
        kv_nc, bt_row, L, head_dim, R, preset, dc_nc, out_dtype=torch.float32
    )
    out_nc = manifold_paged_decode_attention(
        q, kv_nc, bt_row.unsqueeze(0), torch.tensor([L], device=dev, dtype=torch.int32),
        R, preset, scale, anchor_dc_slab=dc_nc,
    )
    ref_nc = torch.einsum(
        "bht,htd->bhd",
        torch.softmax(
            torch.einsum("bhd,htd->bht", q.float(), kdq_nc.transpose(0, 1).repeat_interleave(G, dim=0)) * scale,
            dim=-1,
        ),
        vdq_nc.transpose(0, 1).repeat_interleave(G, dim=0),
    )
    assert (out_nc.float() - ref_nc).abs().max().item() < 0.02

    # 2. NestedBlockEncoding K4V4 -> K4V2 physical demotion at this head_dim
    enc = manifold_nested_encode_page(k[:P], v[:P], R, as_block=True)
    b_k4v4 = enc.physical_bytes()
    enc_k4v2 = mkv_codec.demote_nested_block(enc, TIER_K4V2)
    assert enc_k4v2.plane1_v is None and enc_k4v2.plane1_k is not None
    assert enc_k4v2.physical_bytes() < b_k4v4

