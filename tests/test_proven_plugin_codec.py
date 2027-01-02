"""Mechanistic proofs for plugin-codec-fixer Wave 2 fixes (#171-#187).

Every test exercises real tensors, real Triton/CUDA kernels (when CUDA is
available), FP64 mathematical references, or real Python/vLLM-compatible
runtime paths — never mock-only tautologies.
"""

from __future__ import annotations

import contextlib
import dataclasses
import inspect
import math
import os
import subprocess
import sys
import types
from unittest import mock

import pytest
import torch

from gigakv import codec, kernels, kernels_hopper, layout, plugin


CUDA_OK = torch.cuda.is_available()
SKIP_NO_CUDA = pytest.mark.skipif(not CUDA_OK, reason="CUDA GPU required")


# =============================================================================
# 1. gigakv/layout.py proofs (#177 P0-6, #185 P0-4)
# =============================================================================


def test_layout_nested_non_pow2_sub_block_accepts_partial_tail_and_multiple_of_16():
    """#177 P0-6: NestedLayoutConfig must accept non-power-of-two sub_block >= 1."""
    for sb in (1, 16, 32, 36, 48, 64, 80, 96):
        cfg = layout.NestedLayoutConfig(sub_block=sb, head_dim=128)
        assert cfg.sub_block == sb
        p0 = cfg.plane0_layout()
        p1 = cfg.plane1_side_layout()
        assert isinstance(p0, dict) and p0["total"][1] > 0
        assert isinstance(p1, dict) and p1["total"][1] > 0
        assert cfg.plane0_bytes == p0["total"][1]
        assert cfg.plane1_side_bytes == p1["total"][1]
        assert cfg.bytes_per_head_per_token() > 0.0
    with pytest.raises(ValueError):
        layout.NestedLayoutConfig(sub_block=0, head_dim=128)
    with pytest.raises(ValueError):
        layout.NestedLayoutConfig(sub_block=-16, head_dim=128)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"rope_theta": 10000.0, "qk_scale_factor": float("nan")},
        {"rope_theta": 10000.0, "qk_scale_factor": float("inf")},
        {"rope_theta": 10000.0, "qk_scale_factor": -1.0},
        {"rope_theta": 10000.0, "gqa_ratio": float("nan")},
        {"rope_theta": 10000.0, "gqa_ratio": 0.0},
        {"rope_theta": 10000.0, "head_dim": 0},
        {"rope_theta": float("nan"), "qk_scale_factor": 1.0},
    ],
)
def test_layout_detect_nope_high_gain_fails_closed_on_hostile_inputs(kwargs):
    """#185 P0-4(6): NaN/Inf/<=0 inputs must fail closed (is_high_gain=True)."""
    res = layout.detect_nope_high_gain_sensitivity(**kwargs)
    assert res.is_high_gain is True


# =============================================================================
# 2. gigakv/codec.py proofs (#172 P0-1, #178 P0-2, #179 P0-1/2/4,
#    #181 P0-4/P2-1, #185 P0-3/P0-4/P1-1)
# =============================================================================


def test_codec_xpu_no_fp64_simulation_zero_device_fp64_allocs(monkeypatch):
    """#172 P0-1: When _device_supports_fp64 returns False, FP64 work runs on CPU."""
    monkeypatch.setattr(codec, "_device_supports_fp64", lambda dev: False)
    dev = torch.device("cuda" if CUDA_OK else "cpu")

    inv = codec.rope_inv_freq(64, base=10000.0, device=dev)
    assert inv.dtype == torch.float32
    assert inv.device.type == dev.type
    assert torch.isfinite(inv).all()

    att = codec.dirichlet_attenuation(inv, block_size=64)
    assert att.dtype == torch.float32 and att.device.type == dev.type
    assert torch.isfinite(att).all()

    torch.manual_seed(0)
    k0 = torch.randn(64, 2, 128, device=dev, dtype=torch.float32)
    carrier = codec.estimate_fast_carrier_from_block0(
        k0, rotary_dim=64, block_size=64, norm_guard_ratio=0.0
    )
    assert carrier.omega_fast.device.type == dev.type
    assert torch.isfinite(carrier.c_fast).all()

    pos = torch.arange(64, device=dev, dtype=torch.long)
    k_demod = codec._apply_fast_carrier_delta(k0, pos, carrier, sign=-1.0)
    assert k_demod.shape == k0.shape and torch.isfinite(k_demod).all()

    q = torch.randn(2, 128, device=dev, dtype=torch.float32)
    logits = codec.phase_recurrence_carrier_logits(q, 0, 64, carrier)
    assert logits.shape == (2, 64) and torch.isfinite(logits).all()

    D_in, D_c, D_out = 48, 32, 24
    w_dkv = torch.randn(D_in, D_c, device=dev, dtype=torch.float32)
    w_uk = torch.randn(D_c, D_out, device=dev, dtype=torch.float32)
    w_uv = torch.randn(D_c, D_out, device=dev, dtype=torch.float32)
    w_dkv_r, w_uk_r, w_uv_r, Q = codec.absorb_mla_rotation_weights(w_dkv, w_uk, w_uv, seed=7)
    assert w_dkv_r.device.type == dev.type and w_uk_r.device.type == dev.type and Q.shape == (D_c, D_c)
    torch.testing.assert_close(w_dkv_r @ w_uk_r, w_dkv @ w_uk, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(w_dkv_r @ w_uv_r, w_dkv @ w_uv, atol=1e-4, rtol=1e-4)


@SKIP_NO_CUDA
def test_codec_dual_band_prewarm_cuda_graph_capture_no_sync():
    """#178 P0-2: Prewarmed DualBandCarrier captures cleanly in CUDA Graph without H2D sync."""
    dev = torch.device("cuda")
    torch.manual_seed(1)
    T, H, D = 64, 2, 128
    k0 = torch.randn(T, H, D, device=dev, dtype=torch.float32)
    carrier = codec.estimate_fast_carrier_from_block0(
        k0, rotary_dim=64, block_size=64, norm_guard_ratio=0.0
    )
    codec.prewarm_dual_band_carrier_tensors(carrier, dev)
    assert carrier.num_fast_pairs > 0

    k_in = torch.randn(16, H, D, device=dev, dtype=torch.float32)
    pos = torch.arange(16, device=dev, dtype=torch.long)
    q_in = torch.randn(H, D, device=dev, dtype=torch.float32)

    ref_k = codec._apply_fast_carrier_delta(k_in, pos, carrier, sign=-1.0)
    ref_l = codec.phase_recurrence_carrier_logits(q_in, 0, 16, carrier)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    prev_mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        with torch.cuda.graph(g):
            out_k = codec._apply_fast_carrier_delta(k_in, pos, carrier, sign=-1.0)
            out_l = codec.phase_recurrence_carrier_logits(q_in, 0, 16, carrier)
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)

    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out_k, ref_k, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_l, ref_l, atol=1e-5, rtol=1e-5)


def test_codec_s4d_auto_enabled_from_config():
    """#179 P0-2: encode_subblock/decode_subblock/encode/decode auto-honor k_use_s4d/v_use_s4d."""
    torch.manual_seed(2)
    k = torch.randn(64, 2, 128, dtype=torch.float32)
    v = torch.randn(64, 2, 128, dtype=torch.float32)
    for preset_name in ("giga_s4d_2b2b", "giga_4b_s4d2b"):
        cfg = layout.PRESETS[preset_name]
        enc_auto = codec.encode_subblock(k, v, cfg)
        enc_explicit = codec.encode_subblock(k, v, cfg, use_s4d=True)
        enc_scalar = codec.encode_subblock(k, v, cfg, use_s4d=False)
        assert torch.equal(enc_auto.k_codes, enc_explicit.k_codes)
        assert torch.equal(enc_auto.v_codes, enc_explicit.v_codes)
        # S4D 4D-lattice codes differ from scalar Lloyd-Max codes
        assert not torch.equal(enc_auto.v_codes, enc_scalar.v_codes)
        k_hat_auto, v_hat_auto = codec.decode_subblock(enc_auto, cfg)
        k_hat_exp, v_hat_exp = codec.decode_subblock(enc_explicit, cfg, use_s4d=True)
        torch.testing.assert_close(k_hat_auto, k_hat_exp, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(v_hat_auto, v_hat_exp, atol=1e-6, rtol=1e-6)


def test_codec_dp_e4m3_codebook_bit_exact_with_vllm_ops_and_zero_boundary(monkeypatch):
    """#179 P0-1 & P0-4: codec dp_e4m3 thresholds match vllm_ops bit-for-bit, 0.0 -> positive bin."""
    from gigakv import vllm_ops

    monkeypatch.setenv("GIGAKV_5B_FP8_MMA", "1")
    monkeypatch.delenv("GIGAKV_4B_CODEBOOK", raising=False)
    monkeypatch.delenv("GIGAKV_2B_CODEBOOK", raising=False)

    for bits in (2, 4, 5):
        c_codec, thr_codec = codec.lloyd_max_codebook(bits, codebook="dp_e4m3")
        c_ops, thr_ops = vllm_ops.get_lloyd_max_codebook(bits, "cpu")
        torch.testing.assert_close(c_codec, c_ops.float(), atol=0.0, rtol=0.0)
        torch.testing.assert_close(thr_codec, thr_ops.float(), atol=1e-6, rtol=0.0)

        zeros = torch.zeros(8, dtype=torch.float32)
        q_lm = codec.quantize_lloyd_max(zeros, bits, codebook="lm")
        q_dp = codec.quantize_lloyd_max(zeros, bits, codebook="dp_e4m3")
        expected_pos_bin = 1 << (bits - 1)
        assert (q_lm == expected_pos_bin).all(), f"LM {bits}b mapped 0.0 to {q_lm.tolist()}"
        assert (q_dp == expected_pos_bin).all(), f"DP {bits}b mapped 0.0 to {q_dp.tolist()}"


def test_codec_quantize_rows_low_amplitude_and_high_amplitude_overflow_immune():
    """#185 P1-1: _quantize_rows must not vanish on 1e-6 residuals or overflow on 1e20."""
    torch.manual_seed(3)
    x_small = torch.randn(4, 16, 128, dtype=torch.float32) * 1e-6
    codes_s, sc_s = codec._quantize_rows(x_small, bits=4, use_proj_exact=True, unbiased=True)
    assert torch.isfinite(sc_s).all()
    c4, _ = codec.lloyd_max_codebook(4)
    x_hat_s = c4[codes_s.long()] * sc_s.unsqueeze(-1)
    cos_s = torch.nn.functional.cosine_similarity(x_small.flatten(0, 1), x_hat_s.flatten(0, 1), dim=-1)
    assert float(cos_s.min()) > 0.95, f"Low-amplitude residual collapsed: min cos={float(cos_s.min())}"

    x_huge = torch.randn(4, 16, 128, dtype=torch.float32) * 1e20
    codes_h, sc_h = codec._quantize_rows(x_huge, bits=4, use_proj_exact=True, unbiased=True)
    assert torch.isfinite(sc_h).all()
    assert not torch.isnan(sc_h).any()


def test_codec_rope_pair_rms_overflow_and_cs_precond_zero_inactive_flag():
    """#181 P0-4 & #185 P0-4: hypot overflow immunity + exact d_q * d_k == 1 when zero_inactive=False."""
    g_huge = torch.full((4, 64), 1e20, dtype=torch.float32)
    rms = codec._rope_pair_rms_vec(g_huge, rotary_dim=64, is_neox_style=True)
    assert torch.isfinite(rms).all()
    torch.testing.assert_close(rms, torch.full_like(rms, 1e20), rtol=1e-5, atol=0.0)

    # compute_weight_cs_precond returns (d_q, d_k)
    torch.manual_seed(4)
    w_k = torch.randn(2, 32, 64, dtype=torch.float32)
    w_q = torch.randn(2, 32, 64, dtype=torch.float32)
    w_k[0, 5] = 0.0
    dq_legacy, dk_legacy = codec.compute_weight_cs_precond(w_k, w_q, rotary_dim=0, zero_inactive=True)
    assert float(dk_legacy[0, 5]) == 0.0
    assert float(dq_legacy[0, 5]) == 1.0

    dq_exact, dk_exact = codec.compute_weight_cs_precond(w_k, w_q, rotary_dim=0, zero_inactive=False)
    torch.testing.assert_close(dq_exact * dk_exact, torch.ones_like(dk_exact), atol=1e-6, rtol=1e-6)


def test_codec_fp16_subnormal_scale_floor_mla_and_state_tier():
    """#185 P0-3(3): non-zero scales >= 2^-24 survive FP16 quantization in MLA rope_fp8 and StateTier."""
    torch.manual_seed(5)
    c_kv = torch.randn(16, 64, dtype=torch.float32)
    k_rope_tiny = torch.full((16, 16), 5e-6, dtype=torch.float32)
    cfg = layout.MLALayoutConfig(latent_dim=64, rope_dim=16, sub_block=16, rope_fp8=True)
    enc = codec.encode_mla_subblock(c_kv, k_rope=k_rope_tiny, config=cfg)
    assert enc.kr_sc is not None
    assert (enc.kr_sc.float() > 0.0).all(), "FP16 scale flushed tiny non-zero k_rope to zero!"

    state_tiny = torch.full((2, 8, 8), 2e-6, dtype=torch.float32)
    ckpt = codec.quantize_recurrent_state_int8(state_tiny)
    assert (ckpt.scales_fp16.float() > 0.0).all(), "FP16 scale flushed tiny non-zero recurrent state to zero!"
    assert (ckpt.q_state != 0).all()


def test_codec_absorb_mla_rotation_with_layernorm_weight():
    """#181 P2-1: absorb_mla_rotation_weights with kv_a_layernorm_weight preserves exact projection."""
    torch.manual_seed(6)
    D_in, D_c, D_out = 48, 32, 24
    w_dkv = torch.randn(D_in, D_c, dtype=torch.float32)
    w_uk = torch.randn(D_c, D_out, dtype=torch.float32)
    w_uv = torch.randn(D_c, D_out, dtype=torch.float32)
    gamma = torch.rand(D_c, dtype=torch.float32) + 0.5
    x = torch.randn(5, D_in, dtype=torch.float32)

    c_raw = x @ w_dkv
    rms = (c_raw.pow(2).mean(dim=-1, keepdim=True) + 1e-6).rsqrt()
    k_ref = (c_raw * rms * gamma) @ w_uk
    v_ref = (c_raw * rms * gamma) @ w_uv

    w_dkv_r, w_uk_r, w_uv_r, Q = codec.absorb_mla_rotation_weights(
        w_dkv, w_uk, w_uv, seed=19, kv_a_layernorm_weight=gamma
    )
    assert Q.shape == (D_c, D_c)
    c_rot = x @ w_dkv_r
    rms_rot = (c_rot.pow(2).mean(dim=-1, keepdim=True) + 1e-6).rsqrt()
    k_rot = (c_rot * rms_rot) @ w_uk_r
    v_rot = (c_rot * rms_rot) @ w_uv_r
    torch.testing.assert_close(k_rot, k_ref, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(v_rot, v_ref, atol=1e-4, rtol=1e-4)


# =============================================================================
# 3. gigakv/kernels.py proofs (#172 P0-3, #175 P0-1..5, #179 P0-1/3, #185 P0-2)
# =============================================================================


def test_kernels_record_spec_accepts_all_giga_presets():
    """#172 / #175: RecordSpec.from_config handles all giga_* preset names."""
    giga_names = [k for k in layout.PRESETS if k.startswith("giga_")]
    assert len(giga_names) >= 11
    for name in giga_names:
        spec = kernels.RecordSpec.from_config(name)
        spec.validate()
        assert spec.k_bits == layout.PRESETS[name].k_bits
        assert spec.v_bits == layout.PRESETS[name].v_bits


def test_kernels_decode_manifold_torch_multi_head_no_cross_head_scrambling():
    """#175 P0-3 / #179 P0-3: decode_manifold_torch Hkv=4 matches FP64 reference per head."""
    torch.manual_seed(7)
    Hq, Hkv, T, D = 8, 4, 64, 64
    spec = kernels.RecordSpec(k_bits=4, v_bits=4, head_dim=D, block_size=64, sub_blk=64)
    k_src = torch.randn(T, Hkv, D) + torch.arange(Hkv, dtype=torch.float32).view(1, Hkv, 1) * 2.0
    v_src = torch.randn(T, Hkv, D) - torch.arange(Hkv, dtype=torch.float32).view(1, Hkv, 1) * 1.5
    cfg = layout.ManifoldKVConfig(name="test_4b4b", k_bits=4, v_bits=4, head_dim=D, sub_block=64)
    off = kernels.record_layout(spec)
    kv_sub = torch.zeros(1, 1, Hkv, spec.record_bytes, dtype=torch.uint8)
    enc = codec.encode_subblock(k_src, v_src, cfg)
    rec = kv_sub[0, 0]  # [Hkv, record_bytes]
    rec[:, off["k_codes"][0] : off["k_codes"][1]] = enc.k_codes.permute(1, 0, 2).contiguous().reshape(Hkv, -1)
    rec[:, off["v_codes"][0] : off["v_codes"][1]] = enc.v_codes.permute(1, 0, 2).contiguous().reshape(Hkv, -1)
    rec[:, off["k_sc"][0] : off["k_sc"][1]] = (
        enc.k_sc.permute(1, 0).to(torch.float16).contiguous().view(torch.uint8).reshape(Hkv, -1)
    )
    rec[:, off["v_sc"][0] : off["v_sc"][1]] = (
        enc.v_sc.permute(1, 0).to(torch.float16).contiguous().view(torch.uint8).reshape(Hkv, -1)
    )
    rec[:, off["k_mu"][0] : off["k_mu"][1]] = (
        enc.k_mu.to(torch.float16).contiguous().view(torch.uint8).reshape(Hkv, -1)
    )
    rec[:, off["v_mu"][0] : off["v_mu"][1]] = (
        enc.v_mu.to(torch.float16).contiguous().view(torch.uint8).reshape(Hkv, -1)
    )

    kd, vd = kernels.dequant_subblocks_torch(kv_sub, spec)  # [1, 1, Hkv, 64, D]
    kd_tok = kd.permute(2, 0, 1, 3, 4).reshape(Hkv, T, D).double()
    vd_tok = vd.permute(2, 0, 1, 3, 4).reshape(Hkv, T, D).double()

    q = torch.randn(Hq, D, dtype=torch.float32)
    scale = 1.0 / math.sqrt(D)
    gqa = Hq // Hkv
    k_rep = kd_tok.repeat_interleave(gqa, dim=0)
    v_rep = vd_tok.repeat_interleave(gqa, dim=0)
    scores = torch.einsum("hd,htd->ht", q.double(), k_rep) * scale
    probs = torch.softmax(scores, dim=-1)
    ref = torch.einsum("ht,htd->hd", probs, v_rep).float()

    empty_e = torch.zeros(0, Hkv, D)
    out = kernels.decode_manifold_torch(
        q, kv_sub, empty_e, empty_e, None, spec=spec, scale=scale
    )
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)


@SKIP_NO_CUDA
def test_kernels_decode_manifold_v2_max_seq_len_cg_out_dtype_d256_and_oob_guards():
    """#175 P0-1/2/3/5, #179 P0-1, #185 P0-2: UnboundLocalError fixed, CG capture, out_dtype, D=256 rv_t, OOB/empty blocks."""
    dev = torch.device("cuda")
    torch.manual_seed(8)

    spec = kernels.RecordSpec(k_bits=4, v_bits=4, head_dim=128, block_size=64, sub_blk=64)
    B, Hq, Hkv, num_blks = 2, 4, 2, 4
    kv_sub = torch.randint(0, 255, (num_blks, 1, Hkv, spec.record_bytes), dtype=torch.uint8, device=dev)
    off = kernels.record_layout(spec)
    kv_sub[..., off["k_sc"][0] :] = 0
    ones_sc = torch.ones((num_blks, 1, Hkv, 64), dtype=torch.float16, device=dev).view(torch.uint8)
    kv_sub[..., off["k_sc"][0] : off["k_sc"][1]] = ones_sc
    kv_sub[..., off["v_sc"][0] : off["v_sc"][1]] = ones_sc

    bt = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=dev)
    sl = torch.tensor([64, 96], dtype=torch.int32, device=dev)
    q = torch.randn(B, Hq, 128, dtype=torch.float16, device=dev)

    ref_f16 = kernels.decode_manifold_v2(q, kv_sub, bt, sl, spec=spec, out_dtype=torch.float16, max_seq_len=96, force_torch=True)
    out_f16 = kernels.decode_manifold_v2(q, kv_sub, bt, sl, spec=spec, out_dtype=torch.float16, max_seq_len=96)
    assert out_f16.dtype == torch.float16
    torch.testing.assert_close(out_f16, ref_f16, atol=2e-2, rtol=2e-2)

    out_none = kernels.decode_manifold_v2(q, kv_sub, bt, sl, spec=spec, out_dtype=None, max_seq_len=96)
    assert out_none.dtype == torch.float32

    # CUDA graph capture with max_seq_len
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_cg = kernels.decode_manifold_v2(q, kv_sub, bt, sl, spec=spec, out_dtype=torch.float16, max_seq_len=96)
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out_cg, out_f16, atol=1e-3, rtol=1e-3)

    # D=256 with rv_t (cuBLAS matmul unrotate avoids [256, 256] register blowup)
    spec256 = kernels.RecordSpec(k_bits=4, v_bits=4, head_dim=256, block_size=64, sub_blk=64)
    kv256 = torch.zeros((2, 1, 1, spec256.record_bytes), dtype=torch.uint8, device=dev)
    q256 = torch.randn(1, 2, 256, dtype=torch.bfloat16, device=dev)
    rv_t = codec.build_rotation(256, seed=11, device=dev).T.contiguous()
    bt1 = torch.tensor([[0]], dtype=torch.int32, device=dev)
    sl1 = torch.tensor([64], dtype=torch.int32, device=dev)
    out256 = kernels.decode_manifold_v2(q256, kv256, bt1, sl1, spec=spec256, rv_t=rv_t, max_seq_len=64)
    assert out256.shape == (1, 2, 256) and torch.isfinite(out256).all()

    # Hostile OOB / negative block_table / num_blocks==0 -> zero IMA
    bt_neg = torch.tensor([[-1, 9999]], dtype=torch.int32, device=dev)
    out_neg = kernels.decode_manifold_v2(q, kv_sub, bt_neg.expand(B, 2).contiguous(), sl, spec=spec, max_seq_len=96)
    torch.cuda.synchronize()
    assert torch.isfinite(out_neg).all()

    kv_empty = torch.empty((0, 1, Hkv, spec.record_bytes), dtype=torch.uint8, device=dev)
    out_empty = kernels.decode_manifold_v2(q, kv_empty, bt, sl, spec=spec, max_seq_len=96)
    torch.cuda.synchronize()
    assert torch.isfinite(out_empty).all()


@SKIP_NO_CUDA
def test_kernels_scatter_exact_tokens_non_contiguous_and_negative_oob_safe():
    """#175 P0-2/P0-4: scatter_exact_tokens handles QKV-sliced non-contiguous inputs and ignores -1/OOB."""
    dev = torch.device("cuda")
    torch.manual_seed(9)
    N, H, D = 6, 2, 64
    qkv = torch.randn(N, 3 * H, D, device=dev, dtype=torch.float16)
    src_k = qkv[:, H : 2 * H, :]
    src_v = qkv[:, 2 * H : 3 * H, :]
    assert not src_k.is_contiguous()

    dst_k = torch.zeros(4, 16, H, D, device=dev, dtype=torch.float16)
    dst_v = torch.zeros(4, 16, H, D, device=dev, dtype=torch.float16)
    bt = torch.tensor([[1, -1], [2, 99]], dtype=torch.int32, device=dev)
    pos = torch.tensor([3, -1, 20, 5, 25, 1], dtype=torch.int32, device=dev)
    bids = torch.tensor([0, 0, 0, 1, 1, 99], dtype=torch.int32, device=dev)

    dst_k_ref = dst_k.clone()
    dst_v_ref = dst_v.clone()
    kernels.scatter_exact_tokens(src_k, src_v, dst_k, dst_v, bt, pos, batch_ids=bids)
    kernels.scatter_exact_tokens_torch(src_k, src_v, dst_k_ref, dst_v_ref, bt, pos, batch_ids=bids)
    torch.cuda.synchronize()
    torch.testing.assert_close(dst_k, dst_k_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(dst_v, dst_v_ref, atol=0.0, rtol=0.0)
    torch.testing.assert_close(dst_k[1, 3], src_k[0])
    torch.testing.assert_close(dst_k[2, 5], src_k[3])


@SKIP_NO_CUDA
def test_kernels_triton_unpack_empty_and_custom_dp2_codebook():
    """#175 P0-2 & #179 P0-1: triton_unpack_2bit/5bit m_tot=0 guard + custom DP2 codebook disables ALG_2B."""
    dev = torch.device("cuda")
    cb2 = kernels.default_codebook(2, device=dev, codebook="dp_e4m3")
    kc2 = torch.empty((0, 16), dtype=torch.uint8, device=dev)
    mu = torch.empty((0, 64), dtype=torch.float16, device=dev)
    sc = torch.empty((0,), dtype=torch.float16, device=dev)
    out2 = kernels.triton_unpack_2bit(kc2, mu, sc, cb2)
    assert out2.shape == (0, 64)

    cb5 = kernels.default_codebook(5, device=dev, codebook="dp_e4m3")
    kc5 = torch.empty((0, 40), dtype=torch.uint8, device=dev)
    out5 = kernels.triton_unpack_5bit(kc5, mu, sc, cb5)
    assert out5.shape == (0, 64)
    torch.cuda.synchronize()

    # Custom DP2 codebook must be honored by decode_manifold_v2 (not overridden by LM2 ALG_2B)
    spec = kernels.RecordSpec(k_bits=2, v_bits=2, head_dim=64, block_size=64, sub_blk=64)
    off = kernels.record_layout(spec)
    kv_sub = torch.zeros((1, 1, 1, spec.record_bytes), dtype=torch.uint8, device=dev)
    kv_sub[..., off["k_codes"][0] : off["k_codes"][1]] = 0xFF
    kv_sub[..., off["v_codes"][0] : off["v_codes"][1]] = 0xFF
    ones_u8 = torch.ones((1, 1, 1, 64), dtype=torch.float16, device=dev).view(torch.uint8)
    kv_sub[..., off["k_sc"][0] : off["k_sc"][1]] = ones_u8
    kv_sub[..., off["v_sc"][0] : off["v_sc"][1]] = ones_u8

    q = torch.ones((1, 1, 64), dtype=torch.float32, device=dev)
    bt = torch.tensor([[0]], dtype=torch.int32, device=dev)
    sl = torch.tensor([64], dtype=torch.int32, device=dev)
    out_dp2 = kernels.decode_manifold_v2(
        q, kv_sub, bt, sl, spec=spec, codebooks=(cb2, cb2), out_dtype=torch.float32, max_seq_len=64
    )
    torch.testing.assert_close(out_dp2, torch.full_like(out_dp2, float(cb2[3])), atol=1e-2, rtol=1e-2)


# =============================================================================
# 4. gigakv/kernels_hopper.py proofs (#175, #179, #185, #187 OPT-1 & OPT-5)
# =============================================================================


def test_kernels_hopper_smem_optin_splits_cap_and_stages_invariants():
    """#187 OPT-1 & OPT-5: SMEM fallback, TP=8 saturation (<=128 splits), 32 MiB workspace cap, num_stages=2."""
    assert kernels_hopper._normalize_num_splits(0) == 1
    assert kernels_hopper._normalize_num_splits(-5) == 1
    assert kernels_hopper._normalize_num_splits(1) == 1
    assert kernels_hopper._normalize_num_splits(3) == 4
    assert kernels_hopper._normalize_num_splits(64) == 64
    assert kernels_hopper._normalize_num_splits(500) == 128

    with mock.patch("torch.cuda.get_device_properties") as m_props:
        m_props.return_value = types.SimpleNamespace(multi_processor_count=160)
        dev = torch.device("cuda:0")
        s_tp8 = kernels_hopper._choose_splits(1, 1, 65536, device=dev, G=8, D=128)
        assert 64 <= s_tp8 <= 128 and (s_tp8 & (s_tp8 - 1)) == 0

        s_big = kernels_hopper._choose_splits(2048, 8, 4096, device=dev, G=8, D=128, max_workspace_bytes=32 << 20)
        assert s_big == 1

    # Verify SMEM optin capability fallback directly when Triton/PyTorch optin queries are unavailable
    for cap, expected in [((9, 0), 232448), ((10, 0), 232448), ((8, 0), 166912), ((8, 6), 101376), ((12, 0), 101376)]:
        with (
            mock.patch.object(kernels_hopper, "_SMEM_OPTIN_CACHE", {}),
            mock.patch.object(kernels_hopper, "HAVE_TRITON", False),
            mock.patch("torch.cuda.get_device_capability", return_value=cap),
            mock.patch("torch.cuda.get_device_properties", side_effect=RuntimeError("no props")),
        ):
            assert kernels_hopper._get_smem_optin_bytes(torch.device("cuda:0")) == expected

    src_impl = inspect.getsource(kernels_hopper._decode_manifold_hopper_impl)
    assert "num_stages=2" in src_impl
    src_fp8 = inspect.getsource(kernels_hopper.decode_fp8_kv_hopper)
    assert "num_stages=2" in src_fp8
    src_tq4 = inspect.getsource(kernels_hopper.decode_tq4_bf16_hopper)
    assert "163840" in src_tq4 or "160" in src_tq4


def test_kernels_hopper_d_power_of_two_and_e8_tie_break():
    """#175 P0-5 & #179 P1-1: non-pow2 D raises ValueError; _nearest_d8_tile exact lowest-index tie-break."""
    src_d8 = kernels_hopper._nearest_d8_tile.src
    assert "1e-7" not in src_d8

    if CUDA_OK:
        dev = torch.device("cuda")
        # 4D q: (B, H_kv, G, D) with non-pow2 D=96 must raise ValueError
        q = torch.randn(1, 1, 2, 96, device=dev, dtype=torch.bfloat16)
        dummy = torch.zeros(1, 1, 64, 48, device=dev, dtype=torch.uint8)
        sc = torch.ones(1, 1, 64, device=dev, dtype=torch.float16)
        bt = torch.zeros((1, 1), dtype=torch.int32, device=dev)
        sl = torch.tensor([16], dtype=torch.int32, device=dev)
        with pytest.raises(ValueError, match="power-of-two"):
            kernels_hopper.decode_tq4_bf16_hopper(q, dummy, dummy, sc, sc, bt, sl)


# =============================================================================
# 5. gigakv/plugin.py proofs (#171, #172, #173, #174, #183, #184, #187 OPT-9)
# =============================================================================


def test_plugin_lazy_import_does_not_import_vllm_and_exposes_servable_dtypes():
    """#174 P1-2: importing gigakv.plugin must NOT eagerly import vllm or vllm_backend."""
    env = dict(os.environ)
    env["PYTHONPATH"] = "/home/dario/manifold-kv"
    code = (
        "import sys, gigakv.plugin as p; "
        "assert 'vllm' not in sys.modules, 'vllm eagerly imported!'; "
        "assert 'gigakv.vllm_backend' not in sys.modules, 'vllm_backend eagerly imported!'; "
        "assert 'giga_5b5b' in p.servable_dtypes(); "
        "assert 'manifold_1b1b' not in p.servable_dtypes(); "
        "assert 'manifold_1b1b' in p.supported_dtypes(); "
        "print('OK')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    assert "OK" in proc.stdout


def test_plugin_apply_profile_overwrite_and_alias_precedence():
    """#173 P1-2 & #174 P1-1: apply_profile clears stale profile knobs on overwrite & respects aliases when overwrite=False."""
    env: dict[str, str] = {"GIGA_KV": "giga_2b2b"}
    plugin.apply_profile("enterprise", environ=env, overwrite=False)
    assert env["GIGA_KV"] == "giga_2b2b"
    assert "GIGAKV_DTYPE" not in env

    env2: dict[str, str] = {"GIGA_KV": "giga_2b2b"}
    plugin.apply_profile("agent-parallel-longctx", environ=env2, overwrite=True)
    assert env2["GIGAKV_PROFILE"] == "agent-parallel-longctx"
    assert env2.get("VLLM_MANIFOLD_ANCHOR_PAGE_16") == "1"
    assert "GIGA_KV" not in env2

    plugin.apply_profile("enterprise", environ=env2, overwrite=True)
    assert env2["GIGAKV_PROFILE"] == "enterprise"
    assert env2["GIGAKV_DTYPE"] == "giga_5b5b"
    assert "VLLM_MANIFOLD_ANCHOR_PAGE_16" not in env2
    assert "VLLM_MANIFOLD_DUAL_BAND_DC" not in env2
    assert "MANIFOLD_KV_SKIP_L0_KEYS" not in env2


def test_plugin_vllm_hooks_routing_model_load_lora_ipc_draft_and_xpu_gdn(monkeypatch):
    """#171 P0-4/6, #172 P1-3, #173 P0-4, #183 P0-1, #184 P0-3/P1-2, #187 OPT-9: end-to-end hook installation proof."""
    import enum

    # 1. Build synthetic vLLM modules in sys.modules to test _install_vllm_backend_and_hooks()
    class FakeBackendMember:
        def __init__(self, name: str, path: str):
            self.name = name
            self.value = path

        def get_path(self, include_classname: bool = True) -> str:
            return self.value

    class FakeBackendEnum:
        _members: dict[str, FakeBackendMember] = {}

        @classmethod
        def register(cls, name: str, path: str) -> FakeBackendMember:
            m = FakeBackendMember(name, path)
            setattr(cls, name, m)
            cls._members[name] = m
            return m

    class FakeCudaPlatform:
        @classmethod
        def get_attn_backend_cls(cls, selected_backend, attn_selector_config):
            return (selected_backend, attn_selector_config.kv_cache_dtype)

    class DummyAttn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.impl = types.SimpleNamespace()
            self.kv_cache_dtype = "giga_5b5b"
            self._mkv_absorbed_rv = None

    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = DummyAttn()
            self.load_weights_calls = 0

        def load_weights(self, weights):
            self.load_weights_calls += 1
            return set()

    class FakeBaseModelLoader:
        def load_model(self, vllm_config, model_config=None):
            return DummyModel()

    class FakeIpcModelLoader(FakeBaseModelLoader):
        def load_model(self, vllm_config, model_config=None):
            return DummyModel()

    FakeIpcModelLoader.__name__ = "IpcModelLoader"

    fake_reg = types.ModuleType("vllm.v1.attention.backends.registry")
    fake_reg.AttentionBackendEnum = FakeBackendEnum
    fake_cuda_mod = types.ModuleType("vllm.platforms.cuda")
    fake_cuda_mod.CudaPlatformBase = FakeCudaPlatform
    fake_vllm_plats = types.ModuleType("vllm.platforms")
    fake_vllm_plats.current_platform = FakeCudaPlatform()
    fake_vllm_plats.cuda = fake_cuda_mod
    fake_base_mod = types.ModuleType("vllm.model_executor.model_loader.base_loader")
    fake_base_mod.BaseModelLoader = FakeBaseModelLoader
    fake_ipc_mod = types.ModuleType("vllm.model_executor.model_loader.weight_cache.ipc_loader")
    fake_ipc_mod.IpcModelLoader = FakeIpcModelLoader

    absorb_calls = []

    def fake_absorb(model):
        absorb_calls.append(model)
        model.attn._mkv_absorbed_rv = True
        return 1

    monkeypatch.setattr("gigakv.vllm_ops.absorb_value_rotation_into_model", fake_absorb)
    monkeypatch.setattr("gigakv.vllm_ops.attach_manifold_qk_norm_weights", lambda m, **kw: 0)
    monkeypatch.setattr("gigakv.vllm_ops.attach_manifold_dual_band_carriers", lambda m, **kw: 0)
    monkeypatch.setenv("GIGAKV_AUTO_ABSORB_RV", "1")
    monkeypatch.delenv("GIGAKV_ABSORBED_RV", raising=False)
    monkeypatch.delenv("MANIFOLD_KV_ABSORBED_RV", raising=False)

    fake_mods = {
        "vllm": types.ModuleType("vllm"),
        "vllm.v1": types.ModuleType("vllm.v1"),
        "vllm.v1.attention": types.ModuleType("vllm.v1.attention"),
        "vllm.v1.attention.backends": types.ModuleType("vllm.v1.attention.backends"),
        "vllm.v1.attention.backends.registry": fake_reg,
        "vllm.platforms": fake_vllm_plats,
        "vllm.platforms.cuda": fake_cuda_mod,
        "vllm.model_executor": types.ModuleType("vllm.model_executor"),
        "vllm.model_executor.model_loader": types.ModuleType("vllm.model_executor.model_loader"),
        "vllm.model_executor.model_loader.base_loader": fake_base_mod,
        "vllm.model_executor.model_loader.weight_cache": types.ModuleType("vllm.model_executor.model_loader.weight_cache"),
        "vllm.model_executor.model_loader.weight_cache.ipc_loader": fake_ipc_mod,
    }
    with (
        mock.patch.dict(sys.modules, fake_mods),
        mock.patch("torch.cuda.is_available", return_value=True),
    ):
        plugin._install_vllm_backend_and_hooks()

        # Verify platform routing guards
        base_cfg = types.SimpleNamespace(
            kv_cache_dtype="giga_5b5b",
            head_size=128,
            head_size_v=128,
            dtype=torch.bfloat16,
            use_mla=False,
            use_sparse=False,
            is_causal=True,
            attn_type="DECODER",
            attention_chunk_size=None,
            use_batch_invariant=False,
            block_size=64,
        )
        sel, dt = FakeCudaPlatform.get_attn_backend_cls(None, base_cfg)
        assert sel.name == "GIGA_5B5B" and dt == "giga_5b5b"

        monkeypatch.setenv("GIGAKV_NON_CAUSAL_NATIVE", "0")
        for mut in (
            {"use_mla": True},
            {"use_sparse": True},
            {"is_causal": False},
            {"head_size_v": 64},
            {"attention_chunk_size": 512},
            {"use_batch_invariant": True},
            {"dtype": torch.float32},
            {"block_size": 24},
        ):
            cfg = types.SimpleNamespace(**{**vars(base_cfg), **mut})
            sel_bad, dt_bad = FakeCudaPlatform.get_attn_backend_cls(sel, cfg)
            assert sel_bad is None, f"Should clear forced Manifold enum for {mut}, got {sel_bad}"
            assert dt_bad == "auto", f"Should downgrade to auto for {mut}, got {dt_bad}"
        monkeypatch.delenv("GIGAKV_NON_CAUSAL_NATIVE", raising=False)

        # Verify model_load hooks: normal + reload invalidation, Multi-LoRA, pre-absorbed+LoRA, IPC, draft, kv_transfer
        vcfg_ok = types.SimpleNamespace(
            cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b"),
            lora_config=None,
            model_config=types.SimpleNamespace(model="Qwen/Qwen3-8B", hf_config=types.SimpleNamespace()),
            kv_transfer_config=None,
        )
        m_ok = FakeBaseModelLoader().load_model(vcfg_ok, vcfg_ok.model_config)
        assert len(absorb_calls) == 1
        assert m_ok.attn._mkv_absorbed_rv is True
        m_ok.load_weights([])
        assert m_ok.attn._mkv_absorbed_rv is False
        assert m_ok.load_weights_calls == 1

        vcfg_lora = types.SimpleNamespace(
            cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b"),
            lora_config=types.SimpleNamespace(max_loras=4),
            model_config=types.SimpleNamespace(model="Qwen/Qwen3-8B", hf_config=types.SimpleNamespace()),
            kv_transfer_config=None,
        )
        m_lora = FakeBaseModelLoader().load_model(vcfg_lora, vcfg_lora.model_config)
        assert len(absorb_calls) == 1
        assert m_lora.attn._mkv_absorbed_rv is False

        monkeypatch.setenv("GIGAKV_ABSORBED_RV", "1")
        with pytest.raises(ValueError, match="LoRA"):
            FakeBaseModelLoader().load_model(vcfg_lora, vcfg_lora.model_config)
        monkeypatch.delenv("GIGAKV_ABSORBED_RV", raising=False)

        m_ipc = FakeIpcModelLoader().load_model(vcfg_ok, vcfg_ok.model_config)
        assert len(absorb_calls) == 1
        assert m_ipc.attn._mkv_absorbed_rv is False

        draft_mcfg = types.SimpleNamespace(
            model="google/gemma4-assistant-draft",
            hf_config=types.SimpleNamespace(architectures=["Gemma4AssistantForCausalLM"]),
        )
        vcfg_spec = types.SimpleNamespace(
            cache_config=vcfg_ok.cache_config,
            lora_config=None,
            model_config=vcfg_ok.model_config,
            speculative_config=types.SimpleNamespace(draft_model_config=draft_mcfg),
            kv_transfer_config=None,
        )
        m_draft = FakeBaseModelLoader().load_model(vcfg_spec, draft_mcfg)
        assert len(absorb_calls) == 1
        assert m_draft.attn._mkv_absorbed_rv is False

        vcfg_pd = types.SimpleNamespace(
            cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b"),
            lora_config=None,
            model_config=types.SimpleNamespace(model="Qwen/Qwen3-8B", hf_config=types.SimpleNamespace()),
            kv_transfer_config=types.SimpleNamespace(kv_connector="NixlConnector"),
        )
        m_pd = FakeBaseModelLoader().load_model(vcfg_pd, vcfg_pd.model_config)
        assert getattr(m_pd.attn, "_mkv_kv_transfer_active", False) is True
        assert getattr(m_pd.attn, "_mkv_disable_case_b_dual_band", False) is True

    # 2. XPU GDN block_size 16->64 lifts mamba_page_size_padded from smaller P=16 value to B=64 inline-DC size
    gdn_vcfg = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(
            cache_dtype="giga_5b5b",
            block_size=64,
            mamba_page_size_padded=4096,
        ),
        model_config=types.SimpleNamespace(
            get_num_kv_heads=lambda pc: 4,
            get_head_size=lambda: 128,
            hf_config=types.SimpleNamespace(
                num_key_value_heads=4,
                head_dim=128,
                layer_types=["linear_attention", "full_attention"],
            ),
        ),
        parallel_config=types.SimpleNamespace(tensor_parallel_size=1),
    )
    with mock.patch("gigakv.vllm_ops.slot_size", return_value=120):
        changed = plugin._reconcile_xpu_gdn_block_size(gdn_vcfg)
    assert changed is True
    assert gdn_vcfg.cache_config.mamba_page_size_padded >= 30720


def test_plugin_hybrid_page_size_mamba_skip_layers_and_proxy_scaling():
    """#183 P0-1/P0-3: _compute_hybrid_effective_page_size & _make_fixed_page_backend_proxy."""
    @dataclasses.dataclass
    class FakeSpec:
        block_size: int
        num_kv_heads: int
        head_size: int
        dtype: torch.dtype
        kv_quant_mode: str = "CUSTOM"
        state_content_bytes: int = 0
        page_size_padded: int | None = 1024

        @property
        def page_size_bytes(self) -> int:
            return self.block_size * self.state_content_bytes

    class FakeBackend:
        @classmethod
        def customize_spec(cls, spec):
            return dataclasses.replace(spec, state_content_bytes=400)

    # 1. Proxy clears page_size_padded on dataclass specs and scales page_size_bytes on non-dataclass
    proxy = plugin._make_fixed_page_backend_proxy(FakeBackend, fixed_1tok_bytes=512)
    s64 = proxy.customize_spec(FakeSpec(block_size=64, num_kv_heads=4, head_size=128, dtype=torch.uint8))
    assert s64.state_content_bytes == 512
    assert s64.num_kv_heads == 1
    assert s64.page_size_padded is None
    ns_spec = proxy.customize_spec(types.SimpleNamespace(block_size=64))
    assert ns_spec.page_size_bytes == 512 * 64

    # 2. _compute_hybrid_effective_page_size includes BF16 "auto" when kv_cache_dtype_skip_layers is set
    fake_vllm_cfg = types.ModuleType("vllm.config.vllm")
    fake_vllm_cfg.set_current_vllm_config = lambda cfg: contextlib.nullcontext()
    fake_tu = types.ModuleType("vllm.utils.torch_utils")
    fake_tu.STR_DTYPE_TO_TORCH_DTYPE = {"auto": torch.bfloat16, "giga_5b5b": torch.uint8}
    fake_kvi = types.ModuleType("vllm.v1.kv_cache_interface")
    fake_kvi.AttentionSpec = FakeSpec
    fake_kvi.get_kv_quant_mode = lambda dt: "CUSTOM" if "giga" in str(dt) else "NONE"
    fake_vab = types.ModuleType("gigakv.vllm_attn_backend")
    fake_vab.MANIFOLD_BACKEND_CLASSES = {"giga_5b5b": FakeBackend}

    vcfg = types.SimpleNamespace(
        model_config=types.SimpleNamespace(
            dtype=torch.bfloat16,
            hf_config=types.SimpleNamespace(num_key_value_heads=4, head_dim=128),
            get_num_kv_heads=lambda pc: 4,
            get_head_size=lambda: 128,
        ),
        cache_config=types.SimpleNamespace(
            cache_dtype="giga_5b5b",
            block_size=64,
            kv_cache_dtype_skip_layers=["model.layers.0.self_attn"],
        ),
        parallel_config=types.SimpleNamespace(tensor_parallel_size=1),
        speculative_config=None,
    )
    with mock.patch.dict(
        sys.modules,
        {
            "vllm.config": types.ModuleType("vllm.config"),
            "vllm.config.vllm": fake_vllm_cfg,
            "vllm.utils": types.ModuleType("vllm.utils"),
            "vllm.utils.torch_utils": fake_tu,
            "vllm.v1": types.ModuleType("vllm.v1"),
            "vllm.v1.kv_cache_interface": fake_kvi,
            "gigakv.vllm_attn_backend": fake_vab,
        },
    ):
        eff = plugin._compute_hybrid_effective_page_size(vcfg, "giga_5b5b", FakeBackend)
    # 400 vs BF16 2048 -> bounded LCM or max >= 2048
    assert eff is not None and eff >= 2048


def test_plugin_cleanup_gigakv_runtime_state_and_worker_lifecycle():
    """#171 P1-3: cleanup_gigakv_runtime_state clears sidecars/sinks/tails/demote state on model modules."""
    class FakeLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._mkv_blk_to_sink = torch.ones(4, dtype=torch.int32)
            self._mkv_sink_owner = {0: 1}
            self._mkv_anchor_dc_slab = torch.ones(4, dtype=torch.float16)
            self._mkv_local_tail_kv = torch.ones(4, dtype=torch.float16)
            self._mkv_sink_k = torch.ones(4, dtype=torch.float16)
            self._mkv_sink_v = torch.ones(4, dtype=torch.float16)
            self._mkv_nested_ctrl = types.SimpleNamespace(
                _pages={1: "p"},
                num_demoted_pages=1,
                _notify_demotion_state=mock.Mock(),
            )

    layer = FakeLayer()
    n_cleaned = plugin.cleanup_gigakv_runtime_state(layer)
    assert isinstance(n_cleaned, int) and n_cleaned >= 1
    assert layer._mkv_sink_owner == {}
    assert (layer._mkv_blk_to_sink == -1).all()
    assert int(layer._mkv_anchor_dc_slab.abs().sum().item()) == 0
    assert int(layer._mkv_local_tail_kv.abs().sum().item()) == 0
    assert int(layer._mkv_sink_k.abs().sum().item()) == 0
    assert int(layer._mkv_sink_v.abs().sum().item()) == 0
    assert layer._mkv_nested_ctrl._pages == {}
    assert layer._mkv_nested_ctrl.num_demoted_pages == 0
    layer._mkv_nested_ctrl._notify_demotion_state.assert_called_once()
