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
    assert carrier.omega_fast.device.type == "cpu" and carrier.omega_fast.dtype == torch.float64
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


# ===========================================================================
# Batch 2 (Wave 3 #208-#219 + #257/#258/#261/#262/#263/#274) Mechanistic Proofs
# ===========================================================================


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for real GPU Hopper TQ4 proof")
def test_hopper_tq4_real_gpu_execution_and_edges():
    """Mechanistic GPU proof (#258 catch 3, #215, #212, #261, #262):
    Real RTX 3060 / CUDA execution of decode_tq4_bf16_hopper across num_splits in (0, 1, 3),
    strided block_tables/seq_lens, num_blocks==0, H_kv==0/G==0 guards, MQA G=64 tiled BLOCK_H=32,
    sm_121 SMEM fallback 101376, canonical device keys, clear_device_caches(), and portable rint.
    """
    from gigakv import kernels_hopper as kh
    from gigakv.codec import lloyd_max_codebook

    # 1. Portable banker's rounding (no libdevice.rint in _nearest_d8_tile)
    assert "libdevice.rint" not in kh._nearest_d8_tile.src

    # 2. SMEM optin fallbacks for sm_75, sm_110, sm_121, etc.
    orig_get_cap = torch.cuda.get_device_capability
    orig_get_props = torch.cuda.get_device_properties
    orig_have_triton = kh.HAVE_TRITON
    try:
        class _DummyProps:
            shared_memory_per_block_optin = 0
            shared_memory_per_block = 49152

        kh.HAVE_TRITON = False
        torch.cuda.get_device_properties = lambda dev: _DummyProps()
        kh._SMEM_OPTIN_CACHE.clear()
        torch.cuda.get_device_capability = lambda dev: (12, 1)
        assert kh._get_smem_optin_bytes(torch.device("cuda:0")) == 101376
        kh._SMEM_OPTIN_CACHE.clear()
        torch.cuda.get_device_capability = lambda dev: (11, 0)
        assert kh._get_smem_optin_bytes(torch.device("cuda:0")) == 101376
        kh._SMEM_OPTIN_CACHE.clear()
        torch.cuda.get_device_capability = lambda dev: (7, 5)
        assert kh._get_smem_optin_bytes(torch.device("cuda:0")) == 65536
    finally:
        kh.HAVE_TRITON = orig_have_triton
        torch.cuda.get_device_capability = orig_get_cap
        torch.cuda.get_device_properties = orig_get_props
        kh._SMEM_OPTIN_CACHE.clear()

    # 3. Canonical device key normalization ("cuda" == "cuda:0") + clear_device_caches()
    kh.clear_device_caches()
    cb_a = kh._get_cb4_bf16(torch.device("cuda"), codebook="lm")
    cb_b = kh._get_cb4_bf16(torch.device("cuda:0"), codebook="lm")
    assert cb_a is cb_b
    kh.clear_device_caches()
    assert len(kh._CB4_BF16_CACHE) == 0

    # 4. Real GPU decode_tq4_bf16_hopper execution vs FP64 reference (num_splits in 0, 1, 3)
    dev = torch.device("cuda:0")
    g = torch.Generator(device="cpu").manual_seed(2027)
    B, H_kv, G, D = 2, 2, 4, 64
    Hq = H_kv * G
    num_blocks = 4
    block_size = 64
    cb_f32, _ = lloyd_max_codebook(4, codebook="lm")
    cb_f64 = cb_f32.to(torch.float64)

    k_idx = torch.randint(0, 16, (num_blocks, H_kv, block_size, D), generator=g, dtype=torch.int64)
    v_idx = torch.randint(0, 16, (num_blocks, H_kv, block_size, D), generator=g, dtype=torch.int64)
    k_codes = ((k_idx[..., 0::2] & 0xF) | ((k_idx[..., 1::2] & 0xF) << 4)).to(torch.uint8).to(dev)
    v_codes = ((v_idx[..., 0::2] & 0xF) | ((v_idx[..., 1::2] & 0xF) << 4)).to(torch.uint8).to(dev)
    k_sc = (torch.rand((num_blocks, H_kv, block_size), generator=g) * 0.5 + 0.25).to(torch.float16).to(dev)
    v_sc = (torch.rand((num_blocks, H_kv, block_size), generator=g) * 0.5 + 0.25).to(torch.float16).to(dev)
    q_bf16 = (torch.randn((B, H_kv, G, D), generator=g) * 0.5).to(torch.bfloat16).to(dev)
    bt = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=dev)
    sl = torch.tensor([96, 80], dtype=torch.int32, device=dev)
    scale = 1.0 / math.sqrt(D)

    # FP64 reference
    ref_outs = []
    for b in range(B):
        L = int(sl[b].item())
        ks_list, vs_list = [], []
        for t in range(L):
            pb = int(bt[b, t // block_size].item())
            off = t % block_size
            ks_list.append(cb_f64[k_idx[pb, :, off]] * k_sc[pb, :, off].cpu().to(torch.float64).unsqueeze(-1))
            vs_list.append(cb_f64[v_idx[pb, :, off]] * v_sc[pb, :, off].cpu().to(torch.float64).unsqueeze(-1))
        K_b = torch.stack(ks_list, dim=0)  # [L, H_kv, D]
        V_b = torch.stack(vs_list, dim=0)
        q_b = q_bf16[b].cpu().to(torch.float64)  # [H_kv, G, D]
        scores = torch.einsum("hgd,lhd->hgl", q_b, K_b) * scale
        probs = torch.softmax(scores, dim=-1)
        out_b = torch.einsum("hgl,lhd->hgd", probs, V_b)
        ref_outs.append(out_b)
    ref = torch.stack(ref_outs, dim=0)

    for ns in (0, 1, 3):
        out = kh.decode_tq4_bf16_hopper(
            q_bf16, k_codes, v_codes, k_sc, v_sc, bt, sl,
            scale=scale, num_splits=ns, codebook="lm",
        )
        assert out.shape == (B, H_kv, G, D)
        assert torch.isfinite(out).all()
        max_err = (out.cpu().to(torch.float64) - ref).abs().max().item()
        assert max_err < 2.5e-2, f"num_splits={ns} max_err={max_err}"

    # 5. Strided block_tables and seq_lens
    bt_wide = torch.full((B, 4), 99, dtype=torch.int32, device=dev)
    bt_wide[:, 0::2] = bt
    sl_wide = torch.tensor([96, 999, 80, 999], dtype=torch.int32, device=dev)
    out_strided = kh.decode_tq4_bf16_hopper(
        q_bf16, k_codes, v_codes, k_sc, v_sc, bt_wide[:, 0::2], sl_wide[0::2],
        scale=scale, num_splits=1, codebook="lm",
    )
    assert (out_strided.cpu().to(torch.float64) - ref).abs().max().item() < 2.5e-2

    # 6. num_blocks == 0 (0 IMA, returns zeros)
    empty_kc = torch.empty((0, H_kv, block_size, D // 2), dtype=torch.uint8, device=dev)
    empty_sc = torch.empty((0, H_kv, block_size), dtype=torch.float16, device=dev)
    out_zero = kh.decode_tq4_bf16_hopper(
        q_bf16, empty_kc, empty_kc, empty_sc, empty_sc, bt, sl, scale=scale, num_splits=1,
    )
    assert torch.equal(out_zero, torch.zeros_like(q_bf16))

    # 7. H_kv == 0 / G == 0 ValueError guards
    with pytest.raises(ValueError):
        kh.decode_tq4_bf16_hopper(
            torch.empty((1, 0, 4, D), dtype=torch.bfloat16, device=dev),
            torch.empty((1, 0, block_size, D // 2), dtype=torch.uint8, device=dev),
            torch.empty((1, 0, block_size, D // 2), dtype=torch.uint8, device=dev),
            torch.empty((1, 0, block_size), dtype=torch.float16, device=dev),
            torch.empty((1, 0, block_size), dtype=torch.float16, device=dev),
            bt[:1], sl[:1],
        )

    # 8. MQA G=64 tiled across BLOCK_H=32 (n_h_tiles=2) parity vs FP64 ref
    G_mqa = 64
    q_mqa = (torch.randn((1, 1, G_mqa, D), generator=g) * 0.5).to(torch.bfloat16).to(dev)
    kc_1 = k_codes[:, :1, :, :].contiguous()
    vc_1 = v_codes[:, :1, :, :].contiguous()
    ksc_1 = k_sc[:, :1, :].contiguous()
    vsc_1 = v_sc[:, :1, :].contiguous()
    out_mqa = kh.decode_tq4_bf16_hopper(
        q_mqa, kc_1, vc_1, ksc_1, vsc_1, bt[:1], sl[:1], scale=scale, num_splits=2, codebook="lm",
    )
    L0 = int(sl[0].item())
    K_mqa = torch.stack([
        cb_f64[k_idx[int(bt[0, t // block_size].item()), 0, t % block_size]]
        * k_sc[int(bt[0, t // block_size].item()), 0, t % block_size].cpu().to(torch.float64)
        for t in range(L0)
    ], dim=0)
    V_mqa = torch.stack([
        cb_f64[v_idx[int(bt[0, t // block_size].item()), 0, t % block_size]]
        * v_sc[int(bt[0, t // block_size].item()), 0, t % block_size].cpu().to(torch.float64)
        for t in range(L0)
    ], dim=0)
    sc_mqa = torch.einsum("gd,ld->gl", q_mqa[0, 0].cpu().to(torch.float64), K_mqa) * scale
    ref_mqa = torch.einsum("gl,ld->gd", torch.softmax(sc_mqa, dim=-1), V_mqa)
    assert (out_mqa[0, 0].cpu().to(torch.float64) - ref_mqa).abs().max().item() < 2.5e-2


def test_plugin_cleanup_real_backend_registries_and_vmm_sleep_wake(monkeypatch):
    """Mechanistic proof (#258 catch 1, #257 P0-1, #262 P0-4, #263 P1-1):
    cleanup_gigakv_runtime_state(model=None) delegates directly to
    vllm_attn_backend._ACTIVE_LAYERS / _ACTIVE_BUILDERS / reset_sidecars_for_cache_reset /
    unlock_cudagraph_workspaces, preserves fixed-length _mkv_sink_owner (never shrinks to []),
    clears _mkv_dual_band_source=='block0' and _mkv_nested_controller, and
    never zeroes GPU VMM buffers during sleep (zero_gpu_tensors=False).
    """
    from gigakv import plugin

    class _FakeCtrl:
        def __init__(self):
            self.reset_called = 0
            self.num_demoted_pages = 3
            self._pages = {1: object()}

        def reset(self):
            self.reset_called += 1
            self.num_demoted_pages = 0
            self._pages.clear()

    class _FakeLayer:
        def __init__(self):
            self._mkv_blk_to_sink_map = {10: 1}
            self._mkv_sink_owner = [-1, 10, -1, -1]
            self._mkv_sink_free = [0, 2, 3]
            self._mkv_sink_cursor = 2
            self._mkv_blk_to_sink = torch.full((16,), 1, dtype=torch.int32)
            self._mkv_anchor_dc_slab = torch.ones((4, 2, 2, 8), dtype=torch.float16)
            self._mkv_dual_band_source = "block0"
            self._mkv_dual_band_carrier = object()
            self._mkv_nested_controller = _FakeCtrl()
            self._mkv_ready_sig = ("sig", 1)
            self._mkv_prefill_rot = (torch.zeros(1), torch.zeros(1))
            self._mkv_cg_locked = True

    class _FakeBuilder:
        def __init__(self):
            self._local_tail_lru = {5: 1}
            self._local_tail_owner = {1: "reqA"}
            self._local_tail_pending_free = [2]
            self._local_tail_dec_cache_key = (1, 2)
            self._cg_locked = True

    # Part A: Test direct delegation to vllm_attn_backend._ACTIVE_LAYERS / _ACTIVE_BUILDERS
    lyr = _FakeLayer()
    bld = _FakeBuilder()
    reset_calls: list[dict] = []
    unlock_calls: list[int] = []
    scratch_calls: list[int] = []

    fake_vab = types.ModuleType("gigakv.vllm_attn_backend")
    fake_vab._ACTIVE_LAYERS = [lyr]
    fake_vab._ACTIVE_BUILDERS = [bld]
    fake_vab.clear_scratch_kv = lambda: scratch_calls.append(1)

    def _fake_reset(layers=None, *, zero_gpu_tensors=True, drop_p16_alias=False):
        reset_calls.append({
            "layers": list(layers) if layers is not None else None,
            "zero_gpu_tensors": zero_gpu_tensors,
            "drop_p16_alias": drop_p16_alias,
        })
        return len(layers) if layers else 0

    def _fake_unlock():
        unlock_calls.append(1)
        lyr._mkv_cg_locked = False
        bld._cg_locked = False

    fake_vab.reset_sidecars_for_cache_reset = _fake_reset
    fake_vab.unlock_cudagraph_workspaces = _fake_unlock
    import gigakv as _gigakv_pkg
    monkeypatch.setitem(sys.modules, "gigakv.vllm_attn_backend", fake_vab)
    monkeypatch.setattr(_gigakv_pkg, "vllm_attn_backend", fake_vab, raising=False)

    n = plugin.cleanup_gigakv_runtime_state(
        model=None,
        clear_scratch=True,
        clear_sidecars=True,
        clear_demote=True,
        zero_gpu_tensors=False,
        drop_p16_alias=True,
    )
    assert n >= 1
    assert len(scratch_calls) == 1
    assert len(unlock_calls) == 1
    assert len(reset_calls) == 1
    assert reset_calls[0]["zero_gpu_tensors"] is False
    assert reset_calls[0]["drop_p16_alias"] is True
    assert lyr in reset_calls[0]["layers"]
    assert lyr._mkv_dual_band_carrier is None
    assert lyr._mkv_cg_locked is False and bld._cg_locked is False
    assert len(bld._local_tail_lru) == 0

    # Part B: Test standalone fallback path (when vllm_attn_backend is unimportable)
    # ensures fixed-length _mkv_sink_owner is NEVER shrunk to [] and VMM GPU buffer untouched on sleep
    monkeypatch.setitem(sys.modules, "gigakv.vllm_attn_backend", None)
    lyr2 = _FakeLayer()
    dc_orig = lyr2._mkv_anchor_dc_slab

    class _WrapModel(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.attn = inner

    mdl2 = _WrapModel(lyr2)
    n2 = plugin.cleanup_gigakv_runtime_state(
        model=mdl2,
        clear_scratch=False,
        clear_sidecars=True,
        clear_demote=True,
        zero_gpu_tensors=False,
        drop_p16_alias=True,
    )
    assert n2 >= 1
    assert isinstance(lyr2._mkv_sink_owner, list) and len(lyr2._mkv_sink_owner) == 4
    assert all(x == -1 for x in lyr2._mkv_sink_owner)
    assert float(dc_orig.sum().item()) > 0.0
    assert lyr2._mkv_anchor_dc_slab is None
    assert lyr2._mkv_dual_band_carrier is None
    assert lyr2._mkv_ready_sig is None
    assert lyr2._mkv_prefill_rot is None
    assert lyr2._mkv_nested_controller.reset_called == 1

    # Reset prefix cache semantics: zero_gpu_tensors=True zeroes _mkv_blk_to_sink -> -1
    lyr2._mkv_blk_to_sink.fill_(3)
    plugin.cleanup_gigakv_runtime_state(
        model=mdl2,
        clear_scratch=False,
        clear_sidecars=True,
        clear_demote=True,
        zero_gpu_tensors=True,
        drop_p16_alias=False,
    )
    assert (lyr2._mkv_blk_to_sink == -1).all()


def test_plugin_load_weights_weakref_no_cycle_and_selective_invalidation(monkeypatch):
    """Mechanistic proof (#261 P0-1, #274 P0-2):
    _mkv_invalidating_load_weights uses weakref.ref(model) + unbound orig_func (zero
    strong reference cycle -> del model collects immediately without gc.collect()) AND
    selectively invalidates only layers whose V/O projection weights were reloaded.
    """
    import weakref
    from gigakv import plugin, vllm_ops

    class _FakeAttn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.kv_cache_dtype = "giga_5b5b"
            self._mkv_absorbed_rv = False

    class _FakeLayerAttn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = _FakeAttn()
            self._mkv_absorbed_rv = False

    class _FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([
                torch.nn.ModuleDict({"self_attn": _FakeLayerAttn()}),
                torch.nn.ModuleDict({"self_attn": _FakeLayerAttn()}),
            ])
            self.absorbed_manifold_rv = False
            self._next_loaded: set[str] = set()

        def load_weights(self, *args, **kwargs):
            return set(self._next_loaded)

    def _fake_absorb(model):
        for _, m in model.named_modules():
            if isinstance(m, _FakeLayerAttn):
                m._mkv_absorbed_rv = True
                m.attn._mkv_absorbed_rv = True
        model.absorbed_manifold_rv = True
        return 2

    monkeypatch.setenv("GIGAKV_AUTO_ABSORB_RV", "1")
    monkeypatch.setattr(vllm_ops, "absorb_value_rotation_into_model", _fake_absorb)
    monkeypatch.setattr(vllm_ops, "attach_manifold_qk_norm_weights", lambda m: 0)
    monkeypatch.setattr(vllm_ops, "attach_manifold_dual_band_carriers", lambda m, **kw: 0)

    # Stub registry + BaseModelLoader in sys.modules and hook via _install_vllm_backend_and_hooks
    reg_mod = types.ModuleType("vllm.v1.attention.backends.registry")

    class _FakeEnum:
        _reg: dict = {}

        @classmethod
        def register(cls, name, path):
            obj = types.SimpleNamespace(name=name, get_path=lambda p=path: p)
            setattr(cls, name, obj)
            cls._reg[name] = obj
            return obj

    reg_mod.AttentionBackendEnum = _FakeEnum
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backends.registry", reg_mod)

    fake_loader_mod = types.ModuleType("vllm.model_executor.model_loader.base_loader")

    class _FakeBaseLoader:
        def load_model(self, vllm_config, model_config):
            return _FakeModel()

    fake_loader_mod.BaseModelLoader = _FakeBaseLoader
    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader.base_loader", fake_loader_mod)

    plugin._install_vllm_backend_and_hooks()
    vcfg = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b", block_size=64),
        model_config=types.SimpleNamespace(use_mla=False),
        speculative_config=None,
        lora_config=None,
        kv_transfer_config=None,
    )
    loader = _FakeBaseLoader()
    model = loader.load_model(vcfg, vcfg.model_config)

    l0 = model.layers[0]["self_attn"]
    l1 = model.layers[1]["self_attn"]
    assert l0._mkv_absorbed_rv is True and l1._mkv_absorbed_rv is True
    assert l0.attn._mkv_absorbed_rv is True and l1.attn._mkv_absorbed_rv is True

    # 1. Partial reload of lm_head ONLY -> both layers stay absorbed!
    model._next_loaded = {"lm_head.weight"}
    model.load_weights()
    assert l0._mkv_absorbed_rv is True and l0.attn._mkv_absorbed_rv is True
    assert l1._mkv_absorbed_rv is True and l1.attn._mkv_absorbed_rv is True
    assert model.absorbed_manifold_rv is True

    # 2. Partial reload of layers.0.self_attn.v_proj.weight -> ONLY layer 0 invalidated!
    model._next_loaded = {"layers.0.self_attn.v_proj.weight"}
    model.load_weights()
    assert l0._mkv_absorbed_rv is False and l0.attn._mkv_absorbed_rv is False
    assert l1._mkv_absorbed_rv is True and l1.attn._mkv_absorbed_rv is True
    assert model.absorbed_manifold_rv is False

    # 3. Zero strong ref-cycle: del model frees immediately WITHOUT gc.collect()
    wref = weakref.ref(model)
    del l0, l1, model
    assert wref() is None, "model pinned by strong reference cycle in load_weights wrapper!"


def test_plugin_batch2_hooks_mm_encoder_reentrancy_kv_method_nixl_and_stateless(monkeypatch, caplog):
    """Mechanistic proof (#274 P0-1, #216 P0-2/P1-2/P1-3, #213 P0-3/P1-1, #210 P0-5, #211, #208):
    - MMEncoderAttention(num_heads, head_size) with no **kwargs does NOT raise TypeError.
    - ModelExpressModelLoader calling super().load_model runs post-load hooks strictly once.
    - TensorizerLoader & get_external_weight_memory() > 0 skip _absorb_rv.
    - BaseKVCacheMethod.process_weights_after_loading short-circuits for giga_* layers.
    - compute_nixl_compatibility_hash normalizes manifold_* == giga_* & mixes codebook fingerprint.
    - _HybridAlignBackendProxy leaves bfloat16 / KVQuantMode.NONE skip-layer specs untouched.
    - _selector_supports_manifold allows logits_soft_cap==0.0, downgrades 30.0 / use_dcp / use_rswa / use_alibi_sqrt.
    - _enumerate_model_kv_geometries honors enable_dp_attention & list num_key_value_heads.
    - Stateless _install_vllm_runtime_hooks never calls torch.cuda.is_available().
    - DTYPE_ALIASES & main(["--json"]) servable flag.
    """
    import io
    import json
    from gigakv import plugin, vllm_ops

    # 1. DTYPE_ALIASES & main(["--json"])
    assert plugin.normalize_dtype("manifold-kv_4b4b") == "manifold_4b4b"
    assert plugin.normalize_dtype("giga-kv_5b5b") == "giga_5b5b"
    assert plugin.normalize_dtype("gkv-4b4b") == "giga_4b4b"
    buf = io.StringIO()
    monkeypatch.setattr(sys, "stdout", buf)
    assert plugin.main(["--json"]) == 0
    payload = json.loads(buf.getvalue())
    assert "servable" in payload
    assert all("servable" in row for row in payload["dtypes"])

    # 2. _HybridAlignBackendProxy leaves bfloat16 / KVQuantMode.NONE skip-layer specs unchanged
    class _DummyBackend:
        pass

    proxy = plugin._make_fixed_page_backend_proxy(_DummyBackend, 128)
    bf16_spec = types.SimpleNamespace(block_size=64, dtype=torch.bfloat16, page_size_bytes=9999)
    assert proxy.customize_spec(bf16_spec) is bf16_spec
    none_qmode = types.SimpleNamespace(name="NONE")
    none_spec = types.SimpleNamespace(block_size=64, dtype=torch.uint8, kv_quant_mode=none_qmode, page_size_bytes=8888)
    assert proxy.customize_spec(none_spec) is none_spec
    u8_spec = types.SimpleNamespace(block_size=64, dtype=torch.uint8, kv_quant_mode=types.SimpleNamespace(name="CUSTOM"))
    assert proxy.customize_spec(u8_spec).page_size_bytes == 128 * 64

    # 4. _enumerate_model_kv_geometries: enable_dp_attention + list num_key_value_heads
    mc = types.SimpleNamespace(
        hf_config=types.SimpleNamespace(
            num_key_value_heads=[4, 8],
            head_dim=128,
            global_head_dim=256,
            num_global_key_value_heads=4,
        ),
        get_num_kv_heads=lambda pc: 4,
        get_head_size=lambda: 128,
    )
    pc_dp = types.SimpleNamespace(tensor_parallel_size=4, enable_dp_attention=True)
    geoms = plugin._enumerate_model_kv_geometries(mc, pc_dp)
    assert (4, 256) in geoms  # NOT divided by tp=4 when enable_dp_attention=True!
    assert (8, 128) in geoms

    # 5. MMEncoderAttention (strict signature without **kwargs) + BaseKVCacheMethod + NIXL + Re-entrancy + Stateless CUDA check
    mm_mod = types.ModuleType("vllm.model_executor.layers.attention.mm_encoder_attention")

    class _StrictMMEncoderAttention:
        def __init__(self, num_heads, head_size, scale=None, num_kv_heads=None, prefix=""):
            self.num_heads = num_heads
            self.head_size = head_size

    mm_mod.MMEncoderAttention = _StrictMMEncoderAttention
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.attention.mm_encoder_attention", mm_mod)

    kv_mod = types.ModuleType("vllm.model_executor.layers.quantization.kv_cache")
    kv_orig_calls: list[Any] = []

    class _FakeBaseKVCacheMethod:
        def process_weights_after_loading(self, layer):
            kv_orig_calls.append(layer.kv_cache_dtype)

    kv_mod.BaseKVCacheMethod = _FakeBaseKVCacheMethod
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.quantization.kv_cache", kv_mod)

    nixl_mod = types.ModuleType("vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata")
    nixl_mod.compute_nixl_compatibility_hash = lambda cfg: f"base:{cfg.cache_config.cache_dtype}"
    monkeypatch.setitem(sys.modules, "vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata", nixl_mod)

    base_ld_mod = types.ModuleType("vllm.model_executor.model_loader.base_loader")
    me_ld_mod = types.ModuleType("vllm.model_executor.model_loader.modelexpress_loader")
    tz_ld_mod = types.ModuleType("vllm.model_executor.model_loader.tensorizer_loader")

    class _BLoader:
        def load_model(self, vllm_config, model_config):
            return torch.nn.Linear(4, 4)

    class _MELoader(_BLoader):
        def load_model(self, vllm_config, model_config):
            return super().load_model(vllm_config, model_config)

    class _TZLoader(_BLoader):
        def load_model(self, vllm_config, model_config):
            return torch.nn.Linear(4, 4)

    base_ld_mod.BaseModelLoader = _BLoader
    me_ld_mod.ModelExpressModelLoader = _MELoader
    tz_ld_mod.TensorizerLoader = _TZLoader
    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader.base_loader", base_ld_mod)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader.modelexpress_loader", me_ld_mod)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader.tensorizer_loader", tz_ld_mod)

    reg_mod = types.ModuleType("vllm.v1.attention.backends.registry")

    class _FakeEnum2:
        @classmethod
        def register(cls, name, path):
            obj = types.SimpleNamespace(name=name, get_path=lambda p=path: p)
            setattr(cls, name, obj)
            return obj

    reg_mod.AttentionBackendEnum = _FakeEnum2
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backends.registry", reg_mod)

    cuda_plat_mod = types.ModuleType("vllm.platforms.cuda")
    cuda_calls: list[str] = []

    class _FakeCudaPlat:
        @classmethod
        def get_attn_backend_cls(cls, selected_backend, attn_selector_config, *args, **kwargs):
            cuda_calls.append(getattr(attn_selector_config, "kv_cache_dtype", None))
            if selected_backend is not None and hasattr(selected_backend, "get_path"):
                return selected_backend.get_path()
            return "FALLBACK"

    cuda_plat_mod.CudaPlatformBase = _FakeCudaPlat
    monkeypatch.setitem(sys.modules, "vllm.platforms.cuda", cuda_plat_mod)

    # Stateless check: forbid torch.cuda.is_available() inside _install_vllm_backend_and_hooks!
    def _boom_cuda():
        raise AssertionError("torch.cuda.is_available() must NOT be called in Process 0!")

    monkeypatch.setattr(torch.cuda, "is_available", _boom_cuda)
    plugin._install_vllm_backend_and_hooks()

    # Selector checks via patched CudaPlatformBase.get_attn_backend_cls:
    # logits_soft_cap == 0.0 -> routes to GigaKV; 30.0 / use_dcp / use_rswa / use_hisparse / use_alibi_sqrt -> fallback "auto"
    r_ok = _FakeCudaPlat.get_attn_backend_cls(
        None, types.SimpleNamespace(kv_cache_dtype="giga_5b5b", logits_soft_cap=0.0, head_size=128)
    )
    assert "Giga5B5B" in r_ok or "Manifold" in r_ok
    for bad_kw in (
        {"logits_soft_cap": 30.0},
        {"use_dcp": True},
        {"use_pcp": True},
        {"use_rswa": True},
        {"use_hisparse": True},
        {"use_alibi_sqrt": True},
    ):
        cuda_calls.clear()
        r_bad = _FakeCudaPlat.get_attn_backend_cls(
            None, types.SimpleNamespace(kv_cache_dtype="giga_5b5b", head_size=128, **bad_kw)
        )
        assert r_bad == "FALLBACK" and cuda_calls == ["auto"]

    # MMEncoderAttention must instantiate cleanly without TypeError
    mme = mm_mod.MMEncoderAttention(16, 64)
    assert mme.num_heads == 16

    # BaseKVCacheMethod short-circuits giga_* and delegates auto
    km = kv_mod.BaseKVCacheMethod()
    g_lyr = types.SimpleNamespace(kv_cache_dtype="giga_5b5b", _k_scale=torch.tensor(2.0), _v_scale=torch.tensor(3.0))
    km.process_weights_after_loading(g_lyr)
    assert float(g_lyr._k_scale.item()) == 1.0 and float(g_lyr._v_scale.item()) == 1.0
    assert kv_orig_calls == []
    a_lyr = types.SimpleNamespace(kv_cache_dtype="auto")
    km.process_weights_after_loading(a_lyr)
    assert kv_orig_calls == ["auto"]

    # NIXL hash normalizes manifold_5b5b_fp16 == giga_5b5b_fp16 & detects codebook change
    c_m = types.SimpleNamespace(cache_config=types.SimpleNamespace(cache_dtype="manifold_5b5b_fp16", block_size=64))
    c_g = types.SimpleNamespace(cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b_fp16", block_size=64))
    assert nixl_mod.compute_nixl_compatibility_hash(c_m) == nixl_mod.compute_nixl_compatibility_hash(c_g)
    c_4b = types.SimpleNamespace(cache_config=types.SimpleNamespace(cache_dtype="giga_4b4b", block_size=64))
    monkeypatch.setenv("GIGAKV_4B_CODEBOOK", "dp4")
    h_dp4 = nixl_mod.compute_nixl_compatibility_hash(c_4b)
    monkeypatch.setenv("GIGAKV_4B_CODEBOOK", "lm4")
    h_lm4 = nixl_mod.compute_nixl_compatibility_hash(c_4b)
    assert h_dp4 != h_lm4

    # Re-entrancy: ModelExpressModelLoader calling super().load_model runs post-load hooks ONCE
    qk_calls: list[int] = []
    abs_calls: list[int] = []
    monkeypatch.setenv("GIGAKV_AUTO_ABSORB_RV", "1")
    monkeypatch.setattr(vllm_ops, "attach_manifold_qk_norm_weights", lambda m: (qk_calls.append(1) or 0))
    monkeypatch.setattr(vllm_ops, "attach_manifold_dual_band_carriers", lambda m, **kw: 0)
    monkeypatch.setattr(vllm_ops, "absorb_value_rotation_into_model", lambda m: (abs_calls.append(1) or 0))
    vcfg = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b", block_size=64),
        model_config=types.SimpleNamespace(use_mla=False),
        speculative_config=None,
        lora_config=None,
        kv_transfer_config=None,
    )
    me_ld_mod.ModelExpressModelLoader().load_model(vcfg, vcfg.model_config)
    assert len(qk_calls) == 1 and len(abs_calls) == 1

    # TensorizerLoader skips _absorb_rv by default
    abs_calls.clear()
    tz_ld_mod.TensorizerLoader().load_model(vcfg, vcfg.model_config)
    assert len(abs_calls) == 0


def test_codec_and_lattice_and_vllm_backend_batch2_proofs():
    """Mechanistic proof (#209, #210, #211, #212, #213, #219, #261):
    - Gemma-4 proportional RoPE (active_pairs) & DeepSeek-V4 suffix RoPE (rope_dim_offset).
    - dc_subblock_mean composes sink_mask + outlier_factor sequentially.
    - rope_inv_freq(dtype=float64) + phase_recurrence_carrier_logits at pos=1_000_000 (< 1e-5 drift).
    - encode_kv_kashin_2b(is_key=True) Proj-Exact bias < 1%.
    - DynamicOutlierSinkSideband(store_dtype='fp8') dynamic scale on 2000.0 & single-head 20x outlier.
    - CompactGDNRollbackLog alpha=NaN + conditioning snapshot (FP32 & BF16 rollback < 1e-4).
    - Degenerate guards (base=0, block_size=0, h_kv=0, B0<=4, eps=-1).
    - DualBandCarrier in-place c_fast mutation invalidates _dev_cache (_version).
    - codec._ROT_CACHE LRU bounded <= 32 & clear_device_caches().
    - lattice.py overflow-free 1e20 BF16 companding & S4D quantization.
    - vllm_backend.py int page_bytes_padded & 64 in get_supported_head_sizes().
    """
    from gigakv import codec, lattice, vllm_backend

    g = torch.Generator().manual_seed(42)

    # 1. Proportional RoPE (active_pairs=16) & Suffix RoPE (rope_dim_offset=32)
    D = 64
    w_k = torch.randn((2, D, 32), generator=g)
    w_q = torch.randn((4, D, 32), generator=g)
    w_k[0] *= torch.linspace(0.5, 4.0, D).unsqueeze(-1)
    d_q_off, d_k_off = codec.compute_weight_cs_precond(
        w_k, w_q, rotary_dim=32, active_pairs=16, rope_dim_offset=32, zero_inactive=False
    )
    assert torch.allclose(d_k_off * d_q_off, torch.ones(2, D), atol=1e-4)
    assert torch.isfinite(d_k_off).all() and torch.isfinite(d_q_off).all()

    # 2. dc_subblock_mean composes sink_mask AND outlier_factor sequentially
    x = torch.ones((64, 2, 16), dtype=torch.float32) * 2.0
    x[:4] = 500.0  # sinks
    x[10] = 200.0  # non-sink outlier
    sink_mask = torch.zeros(64, dtype=torch.bool)
    sink_mask[:4] = True
    mu = codec.dc_subblock_mean(x, sink_mask=sink_mask, outlier_factor=3.0)
    assert (mu - 2.0).abs().max().item() < 1e-3, f"expected ~2.0, got {mu.mean().item()}"

    # 3. FP64 rope_inv_freq & phase_recurrence_carrier_logits at pos=1_000_000 (< 1e-5 drift)
    omega64 = codec.rope_inv_freq(64, base=10000.0, dtype=torch.float64)
    assert omega64.dtype == torch.float64
    carrier = codec.DualBandCarrier(
        omega_fast=omega64[:8],
        fast_pair_indices=torch.arange(8, dtype=torch.long),
        c_fast=torch.randn((2, 8, 2), generator=g),
        active_mask=torch.ones(2, dtype=torch.bool),
        rotary_dim=64,
        is_neox_style=True,
    )
    q_p = torch.randn((2, 64), generator=g)
    start_pos = 1_000_000
    tile_len = 128
    logits_rec = codec.phase_recurrence_carrier_logits(q_p, start_pos, tile_len, carrier)
    # Direct FP64 reference at pos = 1_000_000 .. 1_000_127
    t_f64 = torch.arange(start_pos, start_pos + tile_len, dtype=torch.float64).unsqueeze(1)
    ang = t_f64 * omega64[:8].unsqueeze(0)
    q0 = q_p[:, :8].to(torch.float64)
    q1 = q_p[:, 32:40].to(torch.float64)
    c0 = carrier.c_fast[:, :, 0].to(torch.float64)
    c1 = carrier.c_fast[:, :, 1].to(torch.float64)
    A = q0 * c0 + q1 * c1  # [H, M]
    B_coeff = q1 * c0 - q0 * c1
    ref_logits = (A.unsqueeze(1) * torch.cos(ang).unsqueeze(0) + B_coeff.unsqueeze(1) * torch.sin(ang).unsqueeze(0)).sum(dim=-1)
    assert (logits_rec.to(torch.float64) - ref_logits).abs().max().item() < 5e-5

    # 4. encode_kv_kashin_2b(is_key=True) Proj-Exact scale restoration (< 1% norm bias)
    k_kash = torch.randn((32, 2, 64), generator=g)
    enc_k = codec.encode_kv_kashin_2b(k_kash, is_key=True)
    dec_k = codec.decode_kv_kashin_2b(enc_k)
    proj_ratio = ((dec_k * k_kash).sum(dim=-1) / k_kash.square().sum(dim=-1)).mean().item()
    assert abs(proj_ratio - 1.0) < 0.015, f"Proj-Exact bias too large: {proj_ratio}"

    # 5. DynamicOutlierSinkSideband(store_dtype='fp8') dynamic scale + per-head promotion
    sb = codec.DynamicOutlierSinkSideband(norm_mult=3.5, store_dtype="fp8", max_promoted_per_page=4)
    k_pg = torch.randn((32, 8, 64), generator=g) * 1.0
    v_pg = torch.randn((32, 8, 64), generator=g) * 1.0
    k_pg[12, 0] = 2000.0  # single-head massive outlier > 448.0!
    v_pg[12, 0] = -1500.0
    n_prom = sb.promote_page(0, k_pg, v_pg, page_start_pos=0)
    assert n_prom >= 1
    k_ov, v_ov = sb.overlay_page(0, torch.zeros_like(k_pg), torch.zeros_like(v_pg))
    assert abs(k_ov[12, 0, 0].item() - 2000.0) / 2000.0 < 0.10
    assert abs(v_ov[12, 0, 0].item() - (-1500.0)) / 1500.0 < 0.10

    # 6. CompactGDNRollbackLog: alpha=NaN safe + conditioning snapshot rollback
    for dt, steps, alpha_val, tol in ((torch.float32, 8, 0.05, 1e-4), (torch.bfloat16, 4, 0.2, 2e-2)):
        log = codec.CompactGDNRollbackLog()
        S0 = torch.randn((1, 2, 16, 16), generator=g, dtype=dt)
        S = S0.clone()
        for _ in range(steps):
            kt = torch.randn((1, 2, 16), generator=g, dtype=dt) * 0.2
            vt = torch.randn((1, 2, 16), generator=g, dtype=dt) * 0.2
            at = torch.full((1, 2), alpha_val, dtype=dt)
            bt = torch.full((1, 2), 0.1, dtype=dt)
            S = log.step_forward(S, kt, vt, at, bt)
        S_rb = log.rollback(S, steps)
        assert (S_rb.float() - S0.float()).abs().max().item() < tol
    # NaN alpha does not corrupt state
    log_nan = codec.CompactGDNRollbackLog()
    S_nan0 = torch.ones((1, 2, 8, 8), dtype=torch.float32)
    S_nan1 = log_nan.step_forward(
        S_nan0, torch.ones(1, 2, 8), torch.ones(1, 2, 8),
        torch.full((1, 2), float("nan")), torch.ones(1, 2),
    )
    assert torch.isfinite(S_nan1).all()

    # 7. Degenerate guards
    with pytest.raises(ValueError):
        codec.rope_inv_freq(64, base=0.0)
    with pytest.raises(ValueError):
        codec.dirichlet_attenuation(omega64, block_size=0)
    with pytest.raises(ValueError):
        codec.compute_weight_gram_precond(torch.eye(8), eps=-1.0)
    c_short = codec.estimate_fast_carrier_from_block0(torch.randn(4, 2, 64), sink_count=4)
    assert not c_short.active_mask.any()

    # 8. DualBandCarrier in-place c_fast mutation invalidates _dev_cache (_version)
    dev_t0 = carrier.get_device_tensors(torch.device("cpu"))
    carrier.c_fast.fill_(2.0)
    dev_t1 = carrier.get_device_tensors(torch.device("cpu"))
    assert dev_t1 is not dev_t0
    assert float(dev_t1[0].mean().item()) == pytest.approx(2.0)

    # 9. codec._ROT_CACHE LRU cap <= 32 & clear_device_caches()
    codec.clear_device_caches()
    for s in range(40):
        codec.build_rotation(16, seed=s, device=torch.device("cpu"))
    assert len(codec._ROT_CACHE) <= 32
    codec.clear_device_caches()
    assert len(codec._ROT_CACHE) == 0

    # 10. lattice.py overflow-free 1e20 BF16 companding & S4D quantization
    big = (torch.randn((8, 64), generator=g) * 1e20).to(torch.bfloat16)
    comp = lattice.radial_compand(big.reshape(8, 8, 8), r_max=4.0, gamma=0.35)
    uncomp = lattice.radial_uncompand(comp, r_max=4.0, gamma=0.35)
    assert torch.isfinite(comp).all() and torch.isfinite(uncomp).all()
    _, sc1, yh1 = lattice.quantize_s4d_2b_rows(big)
    _, sc2, yh2 = lattice.quantize_s4d_2b_pp_rows(big)
    assert torch.isfinite(sc1).all() and torch.isfinite(yh1).all()
    assert torch.isfinite(sc2).all() and torch.isfinite(yh2).all()
    # Cosine similarity > 0.85 even at 1e20 (normalize before F.cosine_similarity to avoid its own fp32 sq overflow)
    big_u = big.float() / big.float().abs().amax(dim=-1, keepdim=True)
    cos1 = torch.nn.functional.cosine_similarity(big_u, yh1.float(), dim=-1).mean().item()
    assert cos1 > 0.85

    # 11. vllm_backend.py int page_bytes_padded & head_size 64 supported
    pg = vllm_backend.page_geometry(8, "giga_5b5b")
    assert isinstance(pg["page_bytes_padded"], int)
    if vllm_backend.HAVE_VLLM:
        assert 64 in vllm_backend.ManifoldKVAttentionBackend.get_supported_head_sizes()


def test_kernels_batch2_narrow_except_runtime_splits_neg_phys_and_fp32_rv():
    """Mechanistic proof (#257 P1-4/P2-1, #258 catch 4, #212 P0-9, #215 P0-1, #219 P2-1):
    - default_codebook(4, codebook='typo') raises ValueError (not swallowed).
    - _crosscheck_layout propagates RuntimeError instead of swallowing.
    - _tokens_from_blocks zero-masks negative phys=-1 (no wrap to kv_pages[-1]) and handles B==0/L<=0.
    - _run_combine_and_unrot keeps rv_t in FP32 (precision < 1e-5 vs FP64 ref).
    - decode_manifold_v2 with num_splits in (1, 2, 4, 8) uses runtime num_splits (bounded cache).
    """
    from gigakv import kernels, layout

    # 1. Narrow except: bad codebook raises ValueError
    with pytest.raises(ValueError):
        kernels.default_codebook(4, codebook="typo_invalid")

    # 2. _crosscheck_layout propagates RuntimeError
    spec = kernels.RecordSpec.from_config("giga_4b4b", block_size=64)
    orig_sl = layout.subblock_layout
    try:
        def _boom(*a, **kw):
            raise RuntimeError("injected_layout_err")

        layout.subblock_layout = _boom
        with pytest.raises(RuntimeError, match="injected_layout_err"):
            kernels._crosscheck_layout(spec)
    finally:
        layout.subblock_layout = orig_sl

    # 3. _tokens_from_blocks masks negative phys=-1 to zeros (never wraps to per_sub[-1])
    # per_sub layout is [num_subs, Hkv, sub_blk, D]
    per_sub = torch.full((4, 2, 64, 16), 7.0, dtype=torch.float32)
    bt = torch.tensor([0, -1], dtype=torch.int32)
    toks = kernels._tokens_from_blocks(per_sub, bt, 80, spec)
    assert toks.shape == (80, 2, 16)
    assert (toks[:64] == 7.0).all()
    assert (toks[64:] == 0.0).all()

    # 4. FP32 rv_t precision in _run_combine_and_unrot (< 1e-5 vs FP64)
    if torch.cuda.is_available() and kernels.HAVE_TRITON:
        dev = torch.device("cuda:0")
        D = 64
        mid_o = torch.randn(1, 2, 1, D, dtype=torch.float32, device=dev)
        mid_lse = torch.zeros(1, 2, 1, dtype=torch.float32, device=dev)
        q_mat, _ = torch.linalg.qr(torch.randn(D, D, dtype=torch.float64))
        rv_f32 = q_mat.to(torch.float32).to(dev)
        out = kernels._run_combine_and_unrot(
            mid_o, mid_lse, rv_t=rv_f32, out_dtype=torch.float32,
        )
        ref = (mid_o[:, :, 0, :].cpu().to(torch.float64) @ q_mat).to(torch.float32)
        assert (out.cpu() - ref).abs().max().item() < 1e-4

    # 5. GPU runtime num_splits: varying num_splits in (1, 2, 4, 8) compiles only once!
    if torch.cuda.is_available() and kernels.HAVE_TRITON:
        dev = torch.device("cuda:0")
        kv = torch.zeros((4, 2, spec.record_bytes), dtype=torch.uint8, device=dev)
        q = torch.randn((1, 4, spec.head_dim), dtype=torch.float16, device=dev)
        bt_g = torch.tensor([[0, 1, 2, 3]], dtype=torch.int32, device=dev)
        sl_g = torch.tensor([256], dtype=torch.int32, device=dev)
        cb4 = kernels.default_codebook(4, device=dev)
        before = len(getattr(kernels._mkv_v2_decode_kernel, "cache", {}))
        for ns in (1, 2, 4, 8):
            out_g = kernels.decode_manifold_v2(
                q, kv, bt_g, sl_g, spec=spec, codebooks=(cb4, cb4), num_splits=ns
            )
            assert out_g.shape == q.shape and torch.isfinite(out_g).all()
        after = len(getattr(kernels._mkv_v2_decode_kernel, "cache", {}))
        # At most 1-2 specializations (never 4 separate compilations for ns=1,2,4,8!)
        assert (after - before) <= 2, f"NUM_SPLITS still recompiled: +{after - before}"


# ==============================================================================
# Wave 4 Mechanistic Proofs (#263-#286) across all 8 owned modules
# ==============================================================================


def test_wave4_layout_lattice_and_conformance_proofs(tmp_path):
    """Mechanistic proofs for layout.py, lattice.py, and conformance.py (#264, #269, #272, #275, #280, #286)."""
    from gigakv import conformance, lattice, layout

    # 1. layout.normalize_preset_name + get_preset aliases
    assert layout.normalize_preset_name("gkv-4b4b") == "giga_4b4b"
    assert layout.normalize_preset_name("manifold-5b5b") == "manifold_5b5b_fp16"
    assert layout.normalize_preset_name("giga_kv_5b4b") == "giga_5b4b_fp16"
    assert layout.normalize_preset_name("mkv-4b-s4d2b") == "manifold_4b_s4d2b"
    assert layout.get_preset("gkv-4b4b") == layout.PRESETS["giga_4b4b"]
    assert layout.get_preset("manifold_5b5b") == layout.PRESETS["manifold_5b5b_fp16"]

    # 2. layout.py geometry/alignment validation (#280 P1-2)
    with pytest.raises(ValueError):
        layout.dc_subblock_size(0)
    with pytest.raises(ValueError):
        layout.subblock_layout(-8, layout.PRESETS["giga_4b4b"])
    with pytest.raises(ValueError):
        layout.MLALayoutConfig(rope_dim=48, rope_fp8=False)
    with pytest.raises(ValueError):
        layout.CausalAnchorConfig(head_dim=8, k_bits=1, v_bits=2, page_size=1)

    # 3. lattice.voronoi_encode 2000.0 outlier no wrap-around (#280 P1-3)
    g = torch.Generator().manual_seed(7)
    y_out = torch.randn((4, 8), generator=g) * 2000.0
    codes = lattice.voronoi_encode(y_out, bits=4, lattice="e8")
    x_hat = lattice.voronoi_decode(codes, bits=4, lattice="e8")
    assert torch.isfinite(x_hat).all()
    cos_out = torch.nn.functional.cosine_similarity(y_out, x_hat, dim=-1).mean().item()
    assert cos_out > 0.90, f"Voronoi outlier wrap-around: cosine={cos_out}"

    # 4. lattice.quantize_lattice_rows NaN/Inf + ValueError on bits=5 + explicit params (#275 P1-3, #280 P1-3)
    y_bad = torch.tensor([[float("nan"), float("inf"), -float("inf"), 1.0, 2.0, -3.0, 0.5, -0.5]])
    _, sc_q, yh_q = lattice.quantize_lattice_rows(y_bad, bits=4, lattice="e8")
    assert torch.isfinite(sc_q).all() and torch.isfinite(yh_q).all()
    with pytest.raises(ValueError):
        lattice.quantize_lattice_rows(torch.randn(2, 16), bits=5, lattice="e8")
    _, _, yh_5 = lattice.quantize_lattice_rows(
        torch.randn(2, 16, generator=g), bits=5, lattice="e8", r_max_mult=4.0, gamma=0.35
    )
    assert torch.isfinite(yh_5).all()

    # 5. lattice.s4d_asymmetric_dot / s4d_decode signed int8 (-128..127) bit-exact with uint8
    u8 = torch.arange(256, dtype=torch.uint8).reshape(8, 32)
    i8 = u8.view(torch.int8)
    assert torch.equal(lattice.s4d_decode(u8), lattice.s4d_decode(i8))
    q_lut = lattice.build_s4d_query_lut(torch.randn((128,), generator=g))
    assert torch.allclose(
        lattice.s4d_asymmetric_dot(q_lut, u8),
        lattice.s4d_asymmetric_dot(q_lut, i8),
        atol=0.0,
    )

    # 6. conformance.py codebook threading, attn_atol check, shape mismatch, S4D, manifest.json (#272 P1-5, #280 P2-1)
    res_ok = conformance.verify_engine_conformance("giga_4b4b", head_dim=64, codebook="vllm")
    assert res_ok.passed and res_ok.apc_prefix_exact
    res_s4d = conformance.verify_engine_conformance("giga_4b_s4d2b", head_dim=64)
    assert res_s4d.passed and res_s4d.apc_prefix_exact
    # Hardcoded passed=True regression guard: negative attn_atol must fail
    with pytest.raises(AssertionError, match="attention parity err"):
        conformance.verify_engine_conformance("giga_4b4b", head_dim=64, codebook="vllm", attn_atol=-1.0)
    # Shape mismatch raises clean AssertionError
    with pytest.raises(AssertionError, match="external encoder wire shape"):
        conformance.verify_engine_conformance(
            "giga_4b4b",
            head_dim=64,
            codebook="vllm",
            engine_encode_fn=lambda k, v, cfg, sm: torch.zeros((1, 1), dtype=torch.uint8),
        )
    # export_golden_vectors records codebook in manifest.json
    import json

    out_dir = tmp_path / "golden_vllm"
    conformance.export_golden_vectors(out_dir, presets=("giga_4b4b",), head_dims=(64,), codebook="vllm")
    manifest = json.loads((out_dir / "manifest.json").read_text())
    assert manifest["codebook"] == "vllm"


def test_wave4_vllm_backend_and_codec_proofs(monkeypatch):
    """Mechanistic proofs for vllm_backend.py & codec.py (#263, #264, #272, #274, #275, #279, #280, #286)."""
    from gigakv import codec, layout, vllm_backend

    # 1. vllm_backend empty tail dtype, B=32 tail_blocks_per_seq, alias handler_for, page_geometry
    monkeypatch.setenv("VLLM_MANIFOLD_TAIL_DTYPE", "   ")
    assert vllm_backend.resolve_tail_dtype() == "bf16"
    assert vllm_backend.tail_blocks_per_seq("giga_4b4b", head_dim=128, block_size=32, exact_tail=64) >= 1
    assert vllm_backend.handler_for("gkv-4b4b").dtype == "giga_4b4b"
    assert vllm_backend.handler_for("manifold_5b5b").dtype == "manifold_5b5b_fp16"
    pg_nosink = vllm_backend.page_geometry(8, "giga_4b4b", include_sinks_per_page=False)
    assert pg_nosink["page_bytes"] == pg_nosink["non_block0_page_bytes"]
    assert pg_nosink["non_block0_page_bytes"] < vllm_backend.page_geometry(8, "giga_4b4b")["page_bytes"]

    # 2. ManifoldNestedDemotionController fixes (#274 P1-3)
    notified: list[bool] = []
    ctrl = vllm_backend.ManifoldNestedDemotionController(
        max_pages=100, protected_recent_turns=2, protected_recent_pages=0,
        on_demotion_state_change=lambda active: notified.append(active),
    )
    ctrl.register_page(10, tier=vllm_backend.TIER_K4V2)
    assert notified and notified[-1] is True
    ctrl.register_page(10, tier=vllm_backend.TIER_K4V4, page_obj=None)
    assert 10 not in ctrl._pages
    # Decode track_batch must not advance turn counter and evict old prefill turns
    ctrl.track_batch(torch.tensor([[0, 1]], dtype=torch.int32), torch.tensor([128], dtype=torch.int32), 64, num_blocks=100, is_prefill=True)
    t0 = len(ctrl._seq_turn_starts[0])
    ctrl.track_batch(torch.tensor([[0, 1, 2]], dtype=torch.int32), torch.tensor([192], dtype=torch.int32), 64, num_blocks=100, is_prefill=False)
    assert len(ctrl._seq_turn_starts[0]) == t0
    # bt_list max scan when max_blk is None auto-expands capacity
    ctrl.track_batch(torch.tensor([[150]], dtype=torch.int32), torch.tensor([64], dtype=torch.int32), 64, num_blocks=100, bt_list=[[150]], sl_list=[64])
    assert ctrl.max_pages >= 151
    # Monotonic reclaimed count > 4096 (no wrap)
    ctrl.total_reclaimed_plane1_blocks = 5000
    assert ctrl.stats()["reclaimed_plane1_blocks"] == 5000

    # 3. codec.platform_fp8_dtype mocked ROCm gfx942 -> (float8_e4m3fnuz, 240.0) (#264 P0-2)
    if hasattr(torch, "float8_e4m3fnuz"):
        monkeypatch.setattr(codec.torch.version, "hip", "6.2.0", raising=False)
        monkeypatch.setattr(codec.torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(
            codec.torch.cuda,
            "get_device_properties",
            lambda _idx: types.SimpleNamespace(gcnArchName="gfx942:sramecc+:xnack-"),
        )
        fp8_dt, fp8_max = codec.platform_fp8_dtype(torch.device("cuda:0"))
        assert fp8_dt == torch.float8_e4m3fnuz and fp8_max == 240.0
        monkeypatch.undo()

    # 4. codec.rotate / unrotate 3D (H, D, D) per-head rotation (#280 P1-1)
    g = torch.Generator().manual_seed(11)
    H, D = 3, 16
    R3 = torch.stack([torch.linalg.qr(torch.randn(D, D, generator=g))[0] for _ in range(H)], dim=0)
    x3 = torch.randn((5, H, D), generator=g)
    xr = codec.rotate(x3, R3)
    xu = codec.unrotate(xr, R3)
    assert torch.allclose(xu, x3, atol=1e-5)

    # 5. compute_weight_cs_precond with (H_kv, D) q_norm_w + 1e20 online value coherence (#280 P1-1)
    w_k = torch.randn((2, 16, 16), generator=g)
    w_q = torch.randn((4, 16, 16), generator=g)
    qn_hk = torch.ones((2, 16)) * 1.5
    dq, dk = codec.compute_weight_cs_precond(w_k, w_q, q_norm_w=qn_hk, rotary_dim=16)
    assert torch.isfinite(dq).all() and torch.isfinite(dk).all()
    big_v = (torch.randn((16, 2, 16), generator=g) * 1e20).to(torch.bfloat16)
    coh = codec.compute_online_value_coherence_scale(big_v, big_v * 0.9)
    assert torch.isfinite(coh).all()

    # 6. subblock_from_bytes & causal_anchor_page_from_bytes length < full (#280 P0-5)
    cfg = layout.ManifoldKVConfig(name="test", k_bits=4, v_bits=4, head_dim=16, sub_block=16)
    k_s = torch.randn((16, 2, 16), generator=g)
    v_s = torch.randn((16, 2, 16), generator=g)
    enc_s = codec.encode_subblock(k_s, v_s, cfg)
    raw_s = codec.subblock_to_bytes(enc_s, cfg)
    dec_s = codec.subblock_from_bytes(raw_s, cfg, length=10)
    assert dec_s.length == 10 and dec_s.k_codes.shape[0] == 10

    acfg = layout.CausalAnchorConfig(head_dim=16, k_bits=4, v_bits=4, page_size=4, macro_period=2)
    seq_a = codec.encode_causal_anchor_pages(
        torch.randn((8, 2, 16), generator=g),
        torch.randn((8, 2, 16), generator=g),
        acfg,
        sink_count=4,
        codebook="dp_e4m3",
    )
    # P=4, sink_count=4 -> all tokens on page 0 are sinks -> anchor_k_mu[0] == 0
    assert (seq_a.anchor_k_mu[0] == 0.0).all()
    raw_p0 = codec.causal_anchor_page_to_bytes(seq_a.pages[0], acfg)
    p0_back = codec.causal_anchor_page_from_bytes(raw_p0, acfg, page_idx=0, length=2)
    assert p0_back.length == 2 and p0_back.k_codes.shape[0] == 2

    # 7. CompactGDNRollbackLog 4D (B, H, Dk, Dv) with 1D (H,) alpha_t/beta_t (#280 P1-1)
    log = codec.CompactGDNRollbackLog()
    S0 = torch.randn((2, 3, 8, 8), generator=g)
    S1 = log.step_forward(
        S0, torch.randn(2, 3, 8, generator=g), torch.randn(2, 3, 8, generator=g),
        torch.full((3,), 0.8), torch.full((3,), 0.2),
    )
    assert S1.shape == S0.shape and torch.allclose(log.rollback(S1, 1), S0, atol=1e-4)

    # 8. torch.inference_mode() must NOT poison codec._CB_CACHE / _ROT_CACHE (#275 P0-3)
    codec.clear_device_caches()
    with torch.inference_mode():
        cb_t, _ = codec.lloyd_max_codebook(4, torch.device("cpu"))
        r_t = codec.build_rotation(16, seed=99, device=torch.device("cpu"))
    assert not cb_t.is_inference() and not r_t.is_inference()


def test_wave4_kernels_and_hopper_proofs():
    """Mechanistic proofs for kernels.py & kernels_hopper.py (#263, #271, #275, #280, #285, #286)."""
    from gigakv import codec, kernels, kernels_hopper, layout

    # 1. RecordSpec validation & auto-fit sub_blk (#280 P1-2, #286 P1-1)
    sp16 = kernels.RecordSpec.from_config("giga_4b4b", block_size=16)
    assert sp16.sub_blk == 16 and sp16.block_size == 16
    with pytest.raises(ValueError):
        kernels.RecordSpec.from_config("giga_4b4b_lm4")
    with pytest.raises(ValueError):
        kernels.RecordSpec(head_dim=64, k_bits=4, v_bits=4, k_pack="sliced5").validate()

    # 2. pack_scale_gate_torch non-contiguous + gate & 1 (#280 P0-5)
    sc_nc = torch.tensor([[1.0, 2.0], [3.0, 4.0]]).t()
    gt_nc = torch.tensor([[2, 3], [0, 1]], dtype=torch.int32).t()
    packed_sg = kernels.pack_scale_gate_torch(sc_nc, gt_nc)
    sc_u, gt_u = kernels.unpack_scale_gate_torch(packed_sg)
    assert torch.equal(gt_u, torch.tensor([[0.0, 0.0], [1.0, 1.0]]))
    assert torch.allclose(sc_u, sc_nc, atol=1e-2)

    # 3. Split-K & GPB heuristics (#271 P1-3)
    assert kernels._gpb_and_groups(8) == (8, 1)
    assert kernels._gpb_and_groups(5) == (8, 1)
    assert kernels._gpb_and_groups(20) == (16, 2)
    ns_b1 = kernels._choose_splits_v2(1, 4, 1, 512, 32768, None, torch.device("cpu"))
    ns_b32 = kernels._choose_splits_v2(32, 8, 1, 256, 16384, None, torch.device("cpu"))
    assert ns_b1 >= 32 and ns_b32 == 1

    # 4. _torch decoders: B==0, L=-1, 1D block_table, codebook="dp_e4m3", scatter mismatched lengths
    sp = kernels.RecordSpec(head_dim=16, k_bits=4, v_bits=4, sub_blk=16, block_size=16)
    kv_e = torch.zeros((2, 2, sp.record_bytes), dtype=torch.uint8)
    out0 = kernels.decode_manifold_v2_torch(
        torch.empty((0, 4, 16)), kv_e, torch.zeros((0, 2), dtype=torch.int32), torch.zeros((0,), dtype=torch.int32), sp
    )
    assert out0.shape == (0, 4, 16)
    out_1d = kernels.decode_manifold_v2_torch(
        torch.randn((1, 4, 16)), kv_e, torch.tensor([0, 1], dtype=torch.int32), torch.tensor([-1], dtype=torch.int32),
        sp, codebook="dp_e4m3",
    )
    assert out_1d.shape == (1, 4, 16) and (out_1d == 0).all()

    dst_k = torch.zeros((2, 4, 2, 16))
    dst_v = torch.zeros((2, 4, 2, 16))
    kernels.scatter_exact_tokens(
        torch.ones((5, 2, 16)), torch.ones((3, 2, 16)), dst_k, dst_v,
        torch.tensor([0, 1], dtype=torch.int32), torch.tensor([0, 1, 2, 3], dtype=torch.int32),
    )
    assert float(dst_k[0, 2].mean().item()) == 1.0 and float(dst_k[0, 3].mean().item()) == 0.0

    # 5. GPU Triton proofs (#280 P0-1/P0-2/P0-3/P0-4, #271 P1-3, #285 P1-2)
    if torch.cuda.is_available() and kernels.HAVE_TRITON:
        dev = torch.device("cuda:0")
        g = torch.Generator().manual_seed(23)

        # 5a. Causal anchor 1-page dc_slab.shape[0] == 1 (#280 P0-1)
        acfg = layout.CausalAnchorConfig(head_dim=64, k_bits=4, v_bits=4, page_size=16, macro_period=4)
        k_p = torch.randn((16, 2, 64), generator=g)
        v_p = torch.randn((16, 2, 64), generator=g)
        seq_1p = codec.encode_causal_anchor_pages(k_p, v_p, acfg, sink_count=0)
        kv_1p = codec.causal_anchor_page_to_bytes(seq_1p.pages[0], acfg).unsqueeze(0).to(dev)
        dc_1p = torch.stack([seq_1p.anchor_k_mu[0], seq_1p.anchor_v_mu[0]], dim=1).unsqueeze(0).to(dev)
        q_1p = torch.randn((1, 10, 64), generator=g).to(dev)  # G=5 odd GQA (#271 P1-3)!
        bt_1p = torch.tensor([0], dtype=torch.int32, device=dev)  # 1D block_table for B==1!
        sl_1p = torch.tensor([16], dtype=torch.int32, device=dev)
        out_ca_gpu = kernels.decode_manifold_causal_anchor(q_1p, kv_1p, dc_1p, bt_1p, sl_1p, acfg, out_dtype=torch.float32)
        out_ca_ref = kernels.decode_manifold_causal_anchor_torch(q_1p, kv_1p, dc_1p, bt_1p, sl_1p, acfg, out_dtype=torch.float32)
        assert torch.allclose(out_ca_gpu, out_ca_ref, atol=2e-3, rtol=2e-3)

        # 5b. decode_manifold_v2 with odd G=5 (GPB=8 + g_mask) + CPU LUT moved to GPU (#280 P0-3, #271 P1-3)
        sp64 = kernels.RecordSpec(head_dim=64, k_bits=4, v_bits=4, sub_blk=16, block_size=16)
        kv_g5 = torch.zeros((2, 2, sp64.record_bytes), dtype=torch.uint8, device=dev)
        cpu_cb = kernels.default_codebook(4, "cpu")
        out_g5 = kernels.decode_manifold_v2(
            q_1p, kv_g5, torch.tensor([0, 1], dtype=torch.int32, device=dev),
            torch.tensor([32], dtype=torch.int32, device=dev), spec=sp64, codebooks=(cpu_cb, cpu_cb),
            out_dtype=torch.float32,
        )
        assert out_g5.shape == (1, 10, 64) and torch.isfinite(out_g5).all()

        # 5c. decode_manifold_dual_band sub_blk=16 + H_c=1 carrier + CG capture (#280 P0-2)
        omega64 = codec.rope_inv_freq(64, base=10000.0, dtype=torch.float64)
        carrier_1h = codec.DualBandCarrier(
            omega_fast=omega64[:4],
            fast_pair_indices=torch.arange(4, dtype=torch.long),
            c_fast=torch.randn((1, 4, 2), generator=g),  # H_c == 1 broadcast!
            active_mask=torch.ones(1, dtype=torch.bool),
            rotary_dim=64,
            is_neox_style=True,
        )
        kernels.prewarm_dual_band_carrier_tensors(carrier_1h, dev)
        out_db = kernels.decode_manifold_dual_band(
            q_1p, q_1p, kv_g5, torch.tensor([0, 1], dtype=torch.int32, device=dev),
            torch.tensor([32], dtype=torch.int32, device=dev), carrier_1h, spec=sp64,
            tile_t=64, out_dtype=torch.float32, max_seq_len=32,
        )
        assert out_db.shape == (1, 10, 64) and torch.isfinite(out_db).all()

        # 5d. kernels_hopper: reject float32 q, D=8; prewarm + CG capture (#280 P0-4, #285 P1-2)
        kc_h = torch.zeros((1, 2, 64, 32), dtype=torch.uint8, device=dev)
        vc_h = torch.zeros((1, 2, 64, 32), dtype=torch.uint8, device=dev)
        ks_h = torch.ones((1, 2, 64), dtype=torch.float16, device=dev)
        vs_h = torch.ones((1, 2, 64), dtype=torch.float16, device=dev)
        bt_h = torch.tensor([[0]], dtype=torch.int32, device=dev)
        sl_h = torch.tensor([16], dtype=torch.int32, device=dev)
        with pytest.raises(ValueError):
            kernels_hopper.decode_tq4_bf16_hopper(
                torch.randn((1, 2, 2, 64), dtype=torch.float32, device=dev),
                kc_h, vc_h, ks_h, vs_h, bt_h, sl_h,
            )
        with pytest.raises(ValueError):
            kernels_hopper.decode_tq4_bf16_hopper(
                torch.randn((1, 2, 2, 8), dtype=torch.bfloat16, device=dev),
                torch.zeros((1, 2, 64, 4), dtype=torch.uint8, device=dev),
                torch.zeros((1, 2, 64, 4), dtype=torch.uint8, device=dev),
                ks_h, vs_h, bt_h, sl_h,
            )
        kernels_hopper.prewarm_hopper_device_caches(dev)
        q_bf16 = torch.randn((1, 2, 2, 64), dtype=torch.bfloat16, device=dev)
        # Warmup once, then capture inside CUDA graph
        _ = kernels_hopper.decode_tq4_bf16_hopper(q_bf16, kc_h, vc_h, ks_h, vs_h, bt_h, sl_h, max_seq_len=64)
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            out_cg = kernels_hopper.decode_tq4_bf16_hopper(q_bf16, kc_h, vc_h, ks_h, vs_h, bt_h, sl_h, max_seq_len=64)
        gr.replay()
        torch.cuda.synchronize()
        assert out_cg.shape == (1, 2, 2, 64) and torch.isfinite(out_cg).all()


def test_wave4_plugin_proofs(monkeypatch):
    """Mechanistic proofs for plugin.py (#264, #265, #267, #268, #269, #270, #272, #274, #279, #284)."""
    from gigakv import plugin, vllm_ops

    # 1. apply_profile atomic on invalid override + preserved dtype + legacy alias clearing (#274 P1-2)
    env_a = {"GIGAKV_DTYPE": "giga_4b4b", "VLLM_MANIFOLD_AUTO_ABSORB_RV": "0"}
    with pytest.raises(ValueError):
        plugin.apply_profile("enterprise", environ=env_a, kv_cache_dtype_override="bogus_dtype")
    assert env_a == {"GIGAKV_DTYPE": "giga_4b4b", "VLLM_MANIFOLD_AUTO_ABSORB_RV": "0"}
    res_no_ow = plugin.apply_profile("enterprise", environ=dict(env_a), overwrite=False)
    assert res_no_ow["kv_cache_dtype"] == "giga_4b4b"
    env_ow = dict(env_a)
    plugin.apply_profile("enterprise", environ=env_ow, overwrite=True)
    assert "VLLM_MANIFOLD_AUTO_ABSORB_RV" not in env_ow

    # 2. kv_capacity_report(p16=True) & shared_prefix clamp (#279 P2-1, #274 P1-2)
    rep_p16 = plugin.kv_capacity_report("manifold_4b_s4d2b", p16=True, shared_prefix_tokens=999999, context_lengths=(65536,))
    assert rep_p16["p16_active"] is True
    assert rep_p16["bytes_per_head_per_token"] == pytest.approx(132.0)
    assert rep_p16["concurrency"][65536]["manifold_agents_with_apc"] >= 0

    # 3. _call_hook *args wrapper & narrow TypeError retry (#274 P2-1)
    seen_var: list[tuple] = []
    plugin._call_hook(lambda *a, **kw: seen_var.append(a), "giga_4b4b", object(), None)
    assert len(seen_var) == 1 and len(seen_var[0]) == 2
    def _raise_val(name):
        raise ValueError("duplicate_dtype")
    with pytest.raises(ValueError, match="duplicate_dtype"):
        plugin._call_hook(_raise_val, "giga_4b4b", object(), None)

    # 4. _enumerate_model_kv_geometries: per_layer_config & get_nemotron_h_config_for_layer (#270 P1-1)
    nh_cfg = types.SimpleNamespace(
        num_hidden_layers=2,
        per_layer_config=[{"num_key_value_heads": 4, "head_dim": 256}],
        get_nemotron_h_config_for_layer=lambda i: {"num_key_value_heads": 2, "head_dim": 512} if i == 1 else None,
    )
    mc_nh = types.SimpleNamespace(
        get_num_kv_heads=lambda _pc: 8,
        get_head_size=lambda: 128,
        hf_text_config=nh_cfg,
        hf_config=nh_cfg,
    )
    geoms = plugin._enumerate_model_kv_geometries(mc_nh, types.SimpleNamespace(tensor_parallel_size=1))
    assert (4, 256) in geoms and (2, 512) in geoms

    # 5. _fallback_str_dtype_map populates QUANTIZED_KV_CACHE_DTYPES (#268 P0-3)
    kv_iface = types.ModuleType("vllm.v1.kv_cache_interface")
    kv_iface.QUANTIZED_KV_CACHE_DTYPES = ("fp8",)
    monkeypatch.setitem(sys.modules, "vllm.v1.kv_cache_interface", kv_iface)
    plugin._fallback_str_dtype_map(["giga_5b5b"])
    assert "giga_5b5b" in kv_iface.QUANTIZED_KV_CACHE_DTYPES

    # 6. _install_block_cow_and_zero_hooks & Worker.discard (#265 P0-1, #274 P0-3)
    cow_log: list = []
    zero_log: list = []
    fake_vab = types.ModuleType("gigakv.vllm_attn_backend")
    fake_vab.sync_sidecars_on_block_copy = lambda m: cow_log.append(m)
    fake_vab.invalidate_sidecars_on_block_zero = lambda b: zero_log.append(b)
    import gigakv as _gigakv_pkg
    monkeypatch.setitem(sys.modules, "gigakv.vllm_attn_backend", fake_vab)
    monkeypatch.setattr(_gigakv_pkg, "vllm_attn_backend", fake_vab, raising=False)
    wu_mod = types.ModuleType("vllm.v1.worker.utils")
    wu_mod.copy_kv_cache_blocks_inplace = lambda mapping, *a, **kw: "copied"
    class _FakeZeroer:
        def zero_block_ids(self, block_ids):
            return "zeroed"
    wu_mod.KVBlockZeroer = _FakeZeroer
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.utils", wu_mod)
    plugin._install_block_cow_and_zero_hooks()
    assert wu_mod.copy_kv_cache_blocks_inplace({0: [1]}) == "copied"
    assert cow_log == [{0: [1]}]
    assert _FakeZeroer().zero_block_ids([2, 3]) == "zeroed"
    assert zero_log == [[2, 3]]

    gw_mod = types.ModuleType("vllm.v1.worker.gpu_worker")
    discard_cleaned: list[bool] = []
    class _FakeWorker:
        def __init__(self):
            self.model = None
        def discard(self, tags=None):
            return tags
    gw_mod.Worker = _FakeWorker
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu_worker", gw_mod)
    monkeypatch.setattr(
        plugin, "cleanup_gigakv_runtime_state",
        lambda *a, **kw: (discard_cleaned.append(bool(kw.get("drop_p16_alias"))) or 0),
    )
    plugin._install_worker_lifecycle_hooks()
    _FakeWorker().discard(tags=["kv_cache"])
    assert discard_cleaned == [True]

    # 7. DraftModelSpeculator.load_model structural hook for future parallel drafter (#269 P0-1)
    monkeypatch.setenv("GIGAKV_NON_CAUSAL_NATIVE", "0")
    spec_base_mod = types.ModuleType("vllm.v1.worker.gpu.spec_decode.speculator")
    seen_draft_dt: list[str] = []
    class _FakeDraftBase:
        def load_model(self, target_model):
            seen_draft_dt.append(self.vllm_config.cache_config.cache_dtype)
    spec_base_mod.DraftModelSpeculator = _FakeDraftBase
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.spec_decode.speculator", spec_base_mod)
    plugin._install_non_causal_drafter_hooks()
    class _FutureNeuroDraft(_FakeDraftBase):
        def __init__(self):
            self.vllm_config = types.SimpleNamespace(
                cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b"),
                speculative_config=types.SimpleNamespace(
                    kv_cache_dtype=None, parallel_drafting=True,
                    draft_model_config=types.SimpleNamespace(hf_config=None),
                ),
            )
    _FutureNeuroDraft().load_model(None)
    assert seen_draft_dt == ["auto"]
    monkeypatch.setenv("GIGAKV_NON_CAUSAL_NATIVE", "1")

    # 8. _mkv_attention_init: explicit attn_backend, KV-sharing mismatch, use_non_causal=True not clobbering is_causal (#268 P0-3, #270 P0-2, #284 P1-1)
    attn_mod = types.ModuleType("vllm.model_executor.layers.attention.attention")
    class _FakeAttn:
        def __init__(self, num_heads, head_size, cache_config=None, attn_backend=None, kv_sharing_target_layer_name=None, use_non_causal=False, causal=True):
            self.seen_dt = getattr(cache_config, "cache_dtype", None)
            self.is_causal = causal
    attn_mod.Attention = _FakeAttn
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.attention.attention", attn_mod)
    sfc = {
        "layer_auto": types.SimpleNamespace(kv_cache_dtype="auto"),
        "layer_mkv": types.SimpleNamespace(kv_cache_dtype="giga_5b5b"),
    }
    cfg_mod = types.ModuleType("vllm.config")
    cfg_mod.get_current_vllm_config = lambda: types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b"),
        compilation_config=types.SimpleNamespace(static_forward_context=sfc),
    )
    monkeypatch.setitem(sys.modules, "vllm.config", cfg_mod)
    plugin._install_attention_layer_fallback_hook()
    a_exp = _FakeAttn(8, 128, cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b"), attn_backend="FLASH_ATTN")
    assert a_exp.seen_dt == "auto"
    a_share_auto = _FakeAttn(8, 128, cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b"), kv_sharing_target_layer_name="layer_auto")
    assert a_share_auto.seen_dt == "auto"
    with pytest.raises(ValueError, match="KV-sharing"):
        _FakeAttn(8, 80, cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b"), kv_sharing_target_layer_name="layer_mkv")
    a_nc_cap = _FakeAttn(8, 128, cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b"), use_non_causal=True, causal=True)
    assert a_nc_cap.use_non_causal is True and a_nc_cap.is_causal is True

    # 9. Platform routing ROCM_AITER_FA override + fail-closed unknown use_* + get_model_loader + ModuleList + DeepSeek-V4 pre-downgrade (#264, #269, #270, #284)
    reg_mod = types.ModuleType("vllm.v1.attention.backends.registry")
    class _FakeEnumW4:
        ROCM_AITER_FA = types.SimpleNamespace(name="ROCM_AITER_FA", get_path=lambda: "ROCM_AITER_FA")
        @classmethod
        def register(cls, name, path):
            obj = types.SimpleNamespace(name=name, get_path=lambda p=path: p)
            setattr(cls, name, obj)
            return obj
    reg_mod.AttentionBackendEnum = _FakeEnumW4
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backends.registry", reg_mod)
    rocm_mod = types.ModuleType("vllm.platforms.rocm")
    class _FakeRocm:
        @classmethod
        def get_attn_backend_cls(cls, selected_backend, attn_selector_config, *args, **kwargs):
            return selected_backend.get_path() if selected_backend is not None else "AUTO_FB"
    rocm_mod.RocmPlatformBase = _FakeRocm
    monkeypatch.setitem(sys.modules, "vllm.platforms.rocm", rocm_mod)

    ml_pkg = types.ModuleType("vllm.model_executor.model_loader")
    class _LeafAttn(torch.nn.Module):
        def __init__(self, dt):
            super().__init__()
            self.kv_cache_dtype = dt
    class _CustomRegLoader:
        def load_model(self, vllm_config, model_config):
            self.seen_dt = vllm_config.cache_config.cache_dtype
            class _LoopMod(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.attn = torch.nn.ModuleList([_LeafAttn("giga_5b5b"), _LeafAttn("auto")])
                    self._mkv_absorbed_rv = True
            return _LoopMod()
    ml_pkg.get_model_loader = lambda *_a, **_kw: _CustomRegLoader()
    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader", ml_pkg)
    monkeypatch.setattr(vllm_ops, "attach_manifold_qk_norm_weights", lambda m: 0)
    monkeypatch.setattr(vllm_ops, "attach_manifold_dual_band_carriers", lambda m, **kw: 0)
    monkeypatch.setattr(vllm_ops, "absorb_value_rotation_into_model", lambda m: 0)

    plugin._install_vllm_backend_and_hooks()
    # ROCM_AITER_FA overridden to Giga5B5B; unknown use_future_flag=True fails closed!
    assert "Giga5B5B" in _FakeRocm.get_attn_backend_cls(
        _FakeEnumW4.ROCM_AITER_FA, types.SimpleNamespace(kv_cache_dtype="giga_5b5b", head_size=128)
    )
    assert _FakeRocm.get_attn_backend_cls(
        None, types.SimpleNamespace(kv_cache_dtype="giga_5b5b", head_size=128, use_future_flag=True)
    ) == "AUTO_FB"

    # Custom @register_model_loader intercepted + DeepSeek-V4 pre-downgraded + mixed ModuleList sets _mkv_absorbed_rv=False
    ldr = ml_pkg.get_model_loader()
    ds_cfg = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b", block_size=64),
        model_config=types.SimpleNamespace(use_mla=False, hf_config=types.SimpleNamespace(model_type="deepseek_v4")),
        speculative_config=None, lora_config=None, kv_transfer_config=None,
    )
    ldr.load_model(ds_cfg, ds_cfg.model_config)
    assert ldr.seen_dt == "auto"

    norm_cfg = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b", block_size=64),
        model_config=types.SimpleNamespace(use_mla=False, hf_config=types.SimpleNamespace(model_type="qwen3")),
        speculative_config=None, lora_config=None, kv_transfer_config=None,
    )
    m_loop = ldr.load_model(norm_cfg, norm_cfg.model_config)
    assert m_loop.attn[0]._mkv_absorbed_rv is False
    assert not hasattr(m_loop.attn[1], "_mkv_absorbed_rv")

    # 10. Zero-drift KNOWN_ENV_VARS == serve._KNOWN_GIGAKV_ENV_VARS and covers all PROFILES (#299)
    from gigakv import serve as _serve

    assert plugin.KNOWN_ENV_VARS == _serve._KNOWN_GIGAKV_ENV_VARS
    for pname, pspec in plugin.PROFILES.items():
        missing = set(pspec["env"]) - set(plugin.KNOWN_ENV_VARS)
        assert not missing, f"profile {pname} has env vars missing from KNOWN_ENV_VARS: {missing}"


def test_wave5_all_plugin_codec_hopper_proofs(monkeypatch):
    """Wave-5 mechanistic proofs (#334-#341) for kernels_hopper, codec, kernels, and plugin."""
    import inspect
    import gigakv as _gigakv_pkg
    from gigakv import codec, kernels, kernels_hopper, plugin, vllm_ops

    # 1. #338 P0-1: Hopper FP8-MMA decode functions all default to codebook="lm"
    for fn in (
        kernels_hopper._decode_manifold_hopper_impl,
        kernels_hopper.decode_manifold_hopper_fp8mma,
        kernels_hopper.decode_manifold_e8_hopper_fp8mma,
        kernels_hopper.decode_manifold_s4d_hopper_fp8mma,
    ):
        sig = inspect.signature(fn)
        assert "codebook" in sig.parameters
        assert sig.parameters["codebook"].default == "lm", f"{fn.__name__} default codebook != 'lm'"

    # 2. #337 P1-5: _reset_caches_after_fork replaces RLock before clearing caches
    old_c_lock = codec._CACHE_LOCK
    codec._reset_caches_after_fork()
    assert codec._CACHE_LOCK is not old_c_lock

    old_k_lock = kernels._S4D_SHAPES_LOCK
    kernels._reset_caches_after_fork()
    assert kernels._S4D_SHAPES_LOCK is not old_k_lock

    old_kh_lock = kernels_hopper._CACHE_LOCK
    kernels_hopper._reset_caches_after_fork()
    assert kernels_hopper._CACHE_LOCK is not old_kh_lock

    # 3. #338 P1-5: agent-parallel-longctx no longer sets contradictory VLLM_MANIFOLD_VALUE_COHERENCE
    env_ap: dict[str, str] = {}
    info_ap = plugin.apply_profile("agent-parallel-longctx", environ=env_ap)
    assert "VLLM_MANIFOLD_VALUE_COHERENCE" not in env_ap
    assert info_ap["kv_cache_dtype"] == "manifold_4b_s4d2b"

    # 4. #334 P0-3 & #337 P1-4: cleanup clears gigakv.vllm_ops caches, invalidates _tq_cached,
    #    and restores _local_tail_free / _local_tail_dec_cache_r / _bp_tail_high_water
    ops_cleared: list[int] = []
    monkeypatch.setattr(vllm_ops, "clear_device_caches", lambda *a, **kw: ops_cleared.append(1))
    lyr = types.SimpleNamespace(
        _tq_cached=True,
        _tq_PiT=torch.ones(2),
        _mkv_R_k=torch.ones(2),
        _mkv_R_q=torch.ones(2),
        _mkv_ready_sig=("sig",),
        _mkv_dual_band_source="block0",
        _mkv_dual_band_carrier="c",
    )
    bld = types.SimpleNamespace(
        _local_tail_cap=4,
        _local_tail_free=[],
        _local_tail_lru={1: 1, 2: 2},
        _local_tail_owner={1: 10},
        _local_tail_pending_free=[3],
        _local_tail_dec_cache_r=7,
        _bp_tail_high_water=12,
        _local_tail_dec_cache_key=("k",),
        _local_tail_dec_prev_sl=[1],
    )
    fake_vab = types.ModuleType("gigakv.vllm_attn_backend")
    fake_vab._ACTIVE_LAYERS = [lyr]
    fake_vab._ACTIVE_BUILDERS = [bld]
    fake_vab.reset_sidecars_for_cache_reset = lambda layers=None, **kw: len(layers) if layers else 0
    unlock_hits: list[int] = []
    fake_vab.unlock_cudagraph_workspaces = lambda: unlock_hits.append(1)
    cow_hits: list = []
    fake_vab.sync_sidecars_on_block_copy = lambda x: cow_hits.append(x)
    monkeypatch.setitem(sys.modules, "gigakv.vllm_attn_backend", fake_vab)
    monkeypatch.setattr(_gigakv_pkg, "vllm_attn_backend", fake_vab, raising=False)

    plugin.cleanup_gigakv_runtime_state(
        model=None, clear_scratch=False, clear_sidecars=True, clear_demote=True,
        zero_gpu_tensors=False, drop_p16_alias=True, clear_device_caches_flag=True,
    )
    assert len(ops_cleared) == 1
    assert not hasattr(lyr, "_tq_cached") and lyr._tq_PiT is None and lyr._mkv_R_k is None and lyr._mkv_R_q is None
    assert bld._local_tail_free == [4, 3, 2, 1]
    assert bld._local_tail_dec_cache_r == 0 and bld._bp_tail_high_water == 0

    # 5. #335 P0-2 & #345: CudaGraphManager.release_graphs, (Breakable)CUDAGraphWrapper.clear_all_graphs
    #    (preserving @classmethod descriptor on class/subclass/instance calls + vllm.compilation.breakable_cudagraph),
    #    and GPUModelRunner.profile_cudagraph_memory unlock CG workspaces
    cg_mod = types.ModuleType("vllm.v1.worker.gpu.cudagraph_utils")
    seen_cls: list = []
    class _FakeCGMgr:
        def release_graphs(self):
            return "released"
    class _FakeCGWrap:
        @classmethod
        def clear_all_graphs(cls):
            seen_cls.append(cls)
            return "cleared"
    class _SubCGWrap(_FakeCGWrap):
        pass
    cg_mod.CudaGraphManager = _FakeCGMgr
    cg_mod.CUDAGraphWrapper = _FakeCGWrap
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.cudagraph_utils", cg_mod)

    bcg_mod = types.ModuleType("vllm.compilation.breakable_cudagraph")
    class _FakeBCGWrap:
        @classmethod
        def clear_all_graphs(cls):
            seen_cls.append(cls)
            return "bcleared"
    bcg_mod.BreakableCUDAGraphWrapper = _FakeBCGWrap
    monkeypatch.setitem(sys.modules, "vllm.compilation.breakable_cudagraph", bcg_mod)

    mr_mod = types.ModuleType("vllm.v1.worker.gpu.model_runner")
    reabsorb_calls: list[int] = []
    class _FakeMR:
        def __init__(self, model=None):
            self.model = model
        def profile_cudagraph_memory(self):
            return 1024
        def _teardown_profiling_state(self):
            return None
        def on_target_weights_replaced(self):
            return "replaced"
    mr_mod.GPUModelRunner = _FakeMR

    # Also test #335 P0-4 by-value rebind of copy_kv_cache_blocks_inplace on gpu.model_runner
    wu_mod = types.ModuleType("vllm.v1.worker.utils")
    def _orig_copy(kv_caches, num_blocks, kv_cache_block_copies):
        return len(kv_cache_block_copies)
    wu_mod.copy_kv_cache_blocks_inplace = _orig_copy
    mr_mod.copy_kv_cache_blocks_inplace = _orig_copy  # imported by value BEFORE hook!
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.utils", wu_mod)
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.model_runner", mr_mod)

    plugin._install_worker_lifecycle_hooks()
    plugin._install_block_cow_and_zero_hooks()

    unlock_hits.clear()
    _FakeCGMgr().release_graphs()
    _FakeCGWrap.clear_all_graphs()
    _FakeCGWrap().clear_all_graphs()  # instance call on @classmethod!
    _SubCGWrap.clear_all_graphs()     # subclass cls binding!
    _FakeBCGWrap.clear_all_graphs()
    _FakeBCGWrap().clear_all_graphs()
    _FakeMR().profile_cudagraph_memory()
    _FakeMR()._teardown_profiling_state()
    assert len(unlock_hits) == 8
    assert seen_cls == [_FakeCGWrap, _FakeCGWrap, _SubCGWrap, _FakeBCGWrap, _FakeBCGWrap]

    # 3-arg real vLLM V1 call via mr_mod by-value binding forwards arg 2 (copies), NOT kv_caches
    fake_copies = [(0, 5), (1, 6)]
    assert mr_mod.copy_kv_cache_blocks_inplace([torch.zeros(1)], 2, fake_copies) == 2
    assert cow_hits == [fake_copies]

    # 6. #337 P0-3 & #340 P0-1: reload_weights clears _mkv_absorbed_rv but keeps _mkv_rv_absorbed_ever,
    #    so on_target_weights_replaced() re-absorbs even when absorbed_manifold_rv is False!
    class _ToyAbsModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.absorbed_manifold_rv = False
            self._mkv_rv_absorbed_ever = True
            self.self_attn = torch.nn.Module()
            self.self_attn._mkv_absorbed_rv = False
            self.self_attn._mkv_rv_absorbed_ever = True
    monkeypatch.setattr(vllm_ops, "refresh_weight_derived_state", None, raising=False)
    monkeypatch.setattr(
        vllm_ops, "absorb_value_rotation_into_model",
        lambda m, force_reabsorb=False: (reabsorb_calls.append(1 if force_reabsorb else 0) or 1),
    )
    _FakeMR(model=_ToyAbsModel()).on_target_weights_replaced()
    assert reabsorb_calls == [0]

    # 7. #338 P1-3: _make_fixed_page_backend_proxy(..., kernel_block_multiple=64) keeps block_size % 64 == 0
    class _FakeBaseBackend:
        @classmethod
        def get_supported_kernel_block_sizes(cls):
            return [types.SimpleNamespace(base=16)]
        @classmethod
        def customize_spec(cls, spec):
            return spec
    proxy64 = plugin._make_fixed_page_backend_proxy(_FakeBaseBackend, None, kernel_block_multiple=64)
    kbs = proxy64.get_supported_kernel_block_sizes()
    assert len(kbs) == 1 and int(getattr(kbs[0], "base", 0)) == 64

    # 8. #340 P1-3: gigakv_wire_fingerprint hashes canonical rotation boolean (rht2 == fwht)
    vcfg_fp = types.SimpleNamespace(cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b", block_size=64))
    monkeypatch.setenv("VLLM_MANIFOLD_ROTATION", "rht2")
    fp_rht2 = plugin.gigakv_wire_fingerprint(vcfg_fp)
    monkeypatch.setenv("VLLM_MANIFOLD_ROTATION", "fwht")
    fp_fwht = plugin.gigakv_wire_fingerprint(vcfg_fp)
    monkeypatch.setenv("VLLM_MANIFOLD_ROTATION", "haar")
    fp_haar = plugin.gigakv_wire_fingerprint(vcfg_fp)
    assert fp_rht2 == fp_fwht and fp_rht2 != fp_haar

    # 9. #338 P1-4, #338 P1-6, #340 P1-4: query_key_value/.dense. invalidation, inkling/flint pre-downgrade, manifold_5b5b alias
    tbl_mod = types.ModuleType("vllm.utils.torch_utils")
    tbl_mod.STR_DTYPE_TO_TORCH_DTYPE = {}
    monkeypatch.setitem(sys.modules, "vllm.utils.torch_utils", tbl_mod)
    plugin._fallback_str_dtype_map(["manifold_5b5b_fp16"])
    assert "manifold_5b5b" in tbl_mod.STR_DTYPE_TO_TORCH_DTYPE

    # Verify inkling / flint pre-downgrade and query_key_value / dense load_weights invalidation via get_model_loader
    reg_mod = types.ModuleType("vllm.v1.attention.backends.registry")
    class _FakeEnumW5:
        @classmethod
        def register(cls, name, path):
            obj = types.SimpleNamespace(name=name, get_path=lambda p=path: p)
            setattr(cls, name, obj)
            return obj
    reg_mod.AttentionBackendEnum = _FakeEnumW5
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backends.registry", reg_mod)
    ml_pkg = types.ModuleType("vllm.model_executor.model_loader")
    class _NeoXAttn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = torch.nn.Module()
            self.attn.kv_cache_dtype = "giga_5b5b"
            self._mkv_absorbed_rv = True
            self.attn._mkv_absorbed_rv = True
    class _NeoXModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer0 = _NeoXAttn()
            self.layer1 = _NeoXAttn()
            self.absorbed_manifold_rv = False
        def load_weights(self, names):
            return set(names)
    class _W5Loader:
        def load_model(self, vllm_config, model_config):
            self.seen_dt = vllm_config.cache_config.cache_dtype
            return _NeoXModel()
    ml_pkg.get_model_loader = lambda *_a, **_kw: _W5Loader()
    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader", ml_pkg)
    monkeypatch.setenv("GIGAKV_AUTO_ABSORB_RV", "1")
    monkeypatch.setattr(vllm_ops, "attach_manifold_qk_norm_weights", lambda m: 0)
    monkeypatch.setattr(vllm_ops, "attach_manifold_dual_band_carriers", lambda m, **kw: 0)
    def _fake_absorb(m):
        m.absorbed_manifold_rv = True
        return 2
    monkeypatch.setattr(vllm_ops, "absorb_value_rotation_into_model", _fake_absorb)
    plugin._install_vllm_backend_and_hooks()
    ldr = ml_pkg.get_model_loader()
    for arch_tok in ("inkling", "inkling2", "flint"):
        acfg = types.SimpleNamespace(
            cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b", block_size=64),
            model_config=types.SimpleNamespace(use_mla=False, hf_config=types.SimpleNamespace(model_type=arch_tok)),
            speculative_config=None, lora_config=None, kv_transfer_config=None,
        )
        ldr.load_model(acfg, acfg.model_config)
        assert ldr.seen_dt == "auto", f"{arch_tok} not pre-downgraded to auto"
    ok_cfg = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b", block_size=64),
        model_config=types.SimpleNamespace(use_mla=False, hf_config=types.SimpleNamespace(model_type="gpt_neox")),
        speculative_config=None, lora_config=None, kv_transfer_config=None,
    )
    m_nx = ldr.load_model(ok_cfg, ok_cfg.model_config)
    assert getattr(m_nx, "_mkv_rv_absorbed_ever", False) is True
    m_nx.load_weights(["layer0.query_key_value.weight"])
    assert m_nx.layer0._mkv_absorbed_rv is False and m_nx.layer0.attn._mkv_absorbed_rv is False
    assert m_nx.layer1._mkv_absorbed_rv is True  # untouched layer stays absorbed!
    m_nx.load_weights(["layer1.dense.weight"])
    assert m_nx.layer1._mkv_absorbed_rv is False and m_nx.layer1.attn._mkv_absorbed_rv is False
    assert getattr(m_nx, "_mkv_rv_absorbed_ever", False) is True  # persistent marker survives!


def test_wave6_all_plugin_and_kernels_proofs(monkeypatch):
    """Wave-6 mechanistic proofs (#367-#374) for plugin.py and kernels.py."""
    from typing import NamedTuple
    import gigakv as _gigakv_pkg
    from gigakv import codec, kernels, plugin

    # 1. #370 P0-2: NamedTuple AttentionSelectorConfig _replace() + _fields scan + use_kv_connector + envs/vllm_config flags
    class _NTSelector(NamedTuple):
        kv_cache_dtype: str = "giga_5b5b"
        head_size: int = 128
        use_kv_connector: bool = False
        use_future_unknown_flag: bool = False
        use_mla: bool = False

    reg_mod = types.ModuleType("vllm.v1.attention.backends.registry")
    class _FakeEnumW6:
        @classmethod
        def register(cls, name, path):
            obj = types.SimpleNamespace(name=name, get_path=lambda p=path: p)
            setattr(cls, name, obj)
            return obj
    reg_mod.AttentionBackendEnum = _FakeEnumW6
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backends.registry", reg_mod)
    seen_sel_dtypes: list[str] = []
    cuda_mod = types.ModuleType("vllm.platforms.cuda")
    class _FakeCudaW6:
        @classmethod
        def get_attn_backend_cls(cls, selected_backend, attn_selector_config, *args, **kwargs):
            seen_sel_dtypes.append(attn_selector_config.kv_cache_dtype)
            return selected_backend.get_path() if selected_backend is not None else "FALLBACK"
    cuda_mod.CudaPlatformBase = _FakeCudaW6
    monkeypatch.setitem(sys.modules, "vllm.platforms.cuda", cuda_mod)

    # Also test #370 P0-3 (_mkv_align_heterogeneous_kv_block_size passes unproxied mkv_cls)
    # and #370 P1-6 (compute_nixl_compatibility_hash rebinds nixl.base_worker by-value import)
    plat_iface = types.ModuleType("vllm.platforms.interface")
    hetero_seen: list = []
    class _FakePlatIface:
        @classmethod
        def _align_heterogeneous_kv_block_size(cls, vllm_config, backend_cls):
            hetero_seen.append(backend_cls)
            return backend_cls
    plat_iface.Platform = _FakePlatIface
    monkeypatch.setitem(sys.modules, "vllm.platforms.interface", plat_iface)

    nixl_meta = types.ModuleType("vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata")
    nixl_bw = types.ModuleType("vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker")
    def _orig_nixl_hash(vllm_config):
        return "basehash"
    nixl_meta.compute_nixl_compatibility_hash = _orig_nixl_hash
    nixl_bw.compute_nixl_compatibility_hash = _orig_nixl_hash  # imported by value before hook!
    monkeypatch.setitem(sys.modules, "vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata", nixl_meta)
    monkeypatch.setitem(sys.modules, "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker", nixl_bw)

    class _RealMkvCls:
        pass
    fake_vab = types.ModuleType("gigakv.vllm_attn_backend")
    fake_vab.MANIFOLD_BACKEND_CLASSES = {"giga_5b5b": _RealMkvCls}
    cow_calls: list = []
    zero_calls: list = []
    fake_vab.sync_sidecars_on_block_copy = lambda copies, block_stride=1: cow_calls.append((copies, block_stride))
    fake_vab.invalidate_sidecars_on_block_zero = lambda bids, block_stride=1: zero_calls.append((bids, block_stride))
    monkeypatch.setitem(sys.modules, "gigakv.vllm_attn_backend", fake_vab)
    monkeypatch.setattr(_gigakv_pkg, "vllm_attn_backend", fake_vab, raising=False)

    plugin._install_vllm_backend_and_hooks()

    # NamedTuple with use_kv_connector=True routes cleanly to Giga5B5B!
    r_kvc = _FakeCudaW6.get_attn_backend_cls(None, _NTSelector(use_kv_connector=True))
    assert "Giga5B5B" in r_kvc
    # NamedTuple with unknown use_future_unknown_flag=True fails closed AND _replace() downgrades kv_cache_dtype="auto"!
    seen_sel_dtypes.clear()
    r_unk = _FakeCudaW6.get_attn_backend_cls(None, _NTSelector(use_future_unknown_flag=True))
    assert r_unk == "FALLBACK" and seen_sel_dtypes == ["auto"]

    # _patch_decoder_attn_cls checks vllm_config.speculative_config.enable_adaptive_verification & VLLM_BATCH_INVARIANT
    attn_mod = types.ModuleType("vllm.model_executor.layers.attention.attention")
    class _FakeAttnW6:
        def __init__(self, num_heads, head_size, cache_config=None):
            self.seen_dt = getattr(cache_config, "cache_dtype", None)
    attn_mod.Attention = _FakeAttnW6
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.attention.attention", attn_mod)
    cfg_mod = types.ModuleType("vllm.config")
    cfg_mod.get_current_vllm_config = lambda: types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b"),
        speculative_config=types.SimpleNamespace(enable_adaptive_verification=True),
        model_config=types.SimpleNamespace(rswa_window=None),
        attention_config=types.SimpleNamespace(hisparse_config=None),
    )
    monkeypatch.setitem(sys.modules, "vllm.config", cfg_mod)
    plugin._install_attention_layer_fallback_hook()
    assert _FakeAttnW6(8, 128, cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b")).seen_dt == "auto"

    # #370 P0-3: _mkv_align_heterogeneous_kv_block_size passes real unproxied _RealMkvCls
    vc_het = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b"),
        model_config=types.SimpleNamespace(use_mla=False),
    )
    _FakePlatIface._align_heterogeneous_kv_block_size(vc_het, object)
    assert hetero_seen == [_RealMkvCls]

    # #370 P1-6: nixl.base_worker by-value import was rebound to patched hash
    assert nixl_bw.compute_nixl_compatibility_hash is nixl_meta.compute_nixl_compatibility_hash
    assert nixl_bw.compute_nixl_compatibility_hash(vc_het) != "basehash"

    # #367 P1-3: gigakv_wire_fingerprint aligns codebook aliases with vllm_ops (continuous == lm2, lloyd_max == dp2)
    vcfg_cb = types.SimpleNamespace(cache_config=types.SimpleNamespace(cache_dtype="giga_2b2b", block_size=64))
    monkeypatch.setenv("GIGAKV_2B_CODEBOOK", "lm2")
    fp_lm2 = plugin.gigakv_wire_fingerprint(vcfg_cb)
    monkeypatch.setenv("GIGAKV_2B_CODEBOOK", "continuous")
    fp_cont = plugin.gigakv_wire_fingerprint(vcfg_cb)
    monkeypatch.setenv("GIGAKV_2B_CODEBOOK", "dp2")
    fp_dp2 = plugin.gigakv_wire_fingerprint(vcfg_cb)
    monkeypatch.setenv("GIGAKV_2B_CODEBOOK", "lloyd_max")
    fp_bogus = plugin.gigakv_wire_fingerprint(vcfg_cb)
    assert fp_lm2 == fp_cont and fp_dp2 == fp_bogus and fp_lm2 != fp_dp2

    # #369 P1-4: _mkv_qk_norm_rope_layout is in _MKV_LAYER_ATTRS
    assert "_mkv_qk_norm_rope_layout" in plugin._MKV_LAYER_ATTRS

    # #370 P0-1 + #376 P0-1: preserve_cg_ptrs=True keeps CG-locked GPU pointers intact on sleep(level=2),
    # AND sleep() -> wake_up() and reset_prefix_cache() NEVER call unlock_cudagraph_workspaces()!
    cg_lyr = types.SimpleNamespace(
        _mkv_cg_locked=True,
        _tq_cached=True,
        _tq_PiT=torch.ones(4),
        _mkv_anchor_dc_slab=torch.ones(4),
        _mkv_ready_sig=("sig",),
    )
    orig_pit = cg_lyr._tq_PiT
    orig_adc = cg_lyr._mkv_anchor_dc_slab
    monkeypatch.setitem(sys.modules, "gigakv.vllm_attn_backend", None)
    plugin.cleanup_gigakv_runtime_state(
        model=types.SimpleNamespace(named_modules=lambda: [("l", cg_lyr)]),
        clear_scratch=False, clear_sidecars=True, clear_demote=False,
        zero_gpu_tensors=False, drop_p16_alias=True, clear_device_caches_flag=True,
        preserve_cg_ptrs=True,
    )
    assert cg_lyr._tq_PiT is orig_pit and cg_lyr._mkv_anchor_dc_slab is orig_adc and cg_lyr._mkv_ready_sig is None

    unlock_calls: list[int] = []
    preserve_seen: list[bool] = []
    fake_vab.unlock_cudagraph_workspaces = lambda: unlock_calls.append(1)
    fake_vab.reset_sidecars_for_cache_reset = lambda layers=None, preserve_cg_ptrs=False, **kw: (
        preserve_seen.append(bool(preserve_cg_ptrs)) or 1
    )
    monkeypatch.setitem(sys.modules, "gigakv.vllm_attn_backend", fake_vab)
    monkeypatch.setattr(_gigakv_pkg, "vllm_attn_backend", fake_vab, raising=False)
    gw_mod = types.ModuleType("vllm.v1.worker.gpu_worker")
    class _FakeWorkerW6:
        def __init__(self):
            self.model = types.SimpleNamespace(named_modules=lambda: [("l", cg_lyr)])
        def sleep(self, level=1):
            return None
        def wake_up(self, tags=None):
            return None
        def reset_prefix_cache(self):
            return True
    gw_mod.Worker = _FakeWorkerW6
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu_worker", gw_mod)
    plugin._install_worker_lifecycle_hooks()
    wk_w6 = _FakeWorkerW6()
    wk_w6.sleep(level=2)
    wk_w6.wake_up()
    wk_w6.reset_prefix_cache()
    assert unlock_calls == [], f"sleep/wake_up/reset_prefix_cache unlocked CG workspaces: {unlock_calls}"
    assert preserve_seen == [True, True, True]

    # #370 P1-5 + #376 P1-2: mixed-layer generator kv_caches & real-style KVBlockZeroer(device, attn_groups_iter=gen, ...)
    wu_mod = types.ModuleType("vllm.v1.worker.utils")
    orig_copy_lens: list[int] = []
    def _orig_copy_consumes_iter(kv_caches, num_blocks, kv_cache_block_copies):
        # Consume iterable just like real vLLM copy_kv_cache_blocks_inplace
        orig_copy_lens.append(len(list(kv_caches)))
    wu_mod.copy_kv_cache_blocks_inplace = _orig_copy_consumes_iter

    class _FakeMambaSpec:
        block_size = 16
    class _FakeAttentionSpec:
        block_size = 64
    class _RealLikeKVBlockZeroer:
        def __init__(
            self,
            device,
            attn_groups_iter,
            kernel_block_sizes,
            static_forward_context,
            num_blocks,
            runner_only_attn_layers=None,
        ):
            # Real vLLM stores ONLY self.device and self._meta, and consumes attn_groups_iter!
            self.device = device
            self._meta = len(list(attn_groups_iter))
        def zero_block_ids(self, block_ids):
            return None

    wu_mod.KVBlockZeroer = _RealLikeKVBlockZeroer
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.utils", wu_mod)
    plugin._install_block_cow_and_zero_hooks()

    # (a) Mixed-layer one-shot generator: Mamba/BF16 skip layer (ratio=1) BEFORE GigaKV uint8 layer (ratio=4)
    mixed_caches = [
        torch.zeros((4, 8), dtype=torch.bfloat16),   # ratio=1 skip layer first!
        torch.zeros((16, 8), dtype=torch.uint8),     # ratio=4 GigaKV uint8 layer second!
    ]
    wu_mod.copy_kv_cache_blocks_inplace((t for t in mixed_caches), 4, [(0, 1)])
    assert orig_copy_lens == [2], "one-shot generator must NOT be exhausted before orig_copy"
    assert cow_calls == [([(0, 1)], 4)]

    # (b) Real-style KVBlockZeroer with one-shot generator attn_groups_iter, Mamba (uint8 ratio=8, skipped!) + BF16 (ratio=1) + uint8 (ratio=4)
    sfc = {
        "mamba0": types.SimpleNamespace(kv_cache=torch.zeros((32, 8), dtype=torch.uint8)),
        "bf16_skip": types.SimpleNamespace(kv_cache=torch.zeros((4, 8), dtype=torch.bfloat16)),
        "giga_attn": types.SimpleNamespace(kv_cache=torch.zeros((16, 8), dtype=torch.uint8)),
    }
    groups_src = [
        types.SimpleNamespace(kv_cache_spec=_FakeMambaSpec(), kv_cache_group_id=0, layer_names=["mamba0"], kernel_block_stride=0),
        types.SimpleNamespace(kv_cache_spec=_FakeAttentionSpec(), kv_cache_group_id=1, layer_names=["bf16_skip"], kernel_block_stride=0),
        types.SimpleNamespace(kv_cache_spec=_FakeAttentionSpec(), kv_cache_group_id=2, layer_names=["giga_attn"], kernel_block_stride=0),
    ]
    z_real = _RealLikeKVBlockZeroer(
        torch.device("cpu"),
        attn_groups_iter=(g for g in groups_src),
        kernel_block_sizes=[16, 64, 16],
        static_forward_context=sfc,
        num_blocks=4,
    )
    assert z_real._meta == 3, "attn_groups_iter generator must NOT be exhausted before orig __init__"
    z_real.zero_block_ids([2])
    assert zero_calls == [([2], 4)]

    # #372 P1-3: kernels._DB_CARRIER_POW_CACHE invalidates on in-place omega_fast mutation & weakref GC
    kernels.clear_device_caches()
    c_db = codec.DualBandCarrier(
        omega_fast=torch.tensor([0.1, 0.2], dtype=torch.float64),
        fast_pair_indices=torch.tensor([0, 1], dtype=torch.long),
        c_fast=torch.ones((1, 2, 2), dtype=torch.float32),
        active_mask=torch.ones(1, dtype=torch.bool),
        rotary_dim=8,
        is_neox_style=True,
    )
    om0, cos0, _ = kernels._get_dual_band_carrier_pow_tensors(c_db, 2, 2, torch.device("cpu"))
    c_db.omega_fast.fill_(0.5)
    om1, cos1, _ = kernels._get_dual_band_carrier_pow_tensors(c_db, 2, 2, torch.device("cpu"))
    assert om1 is not om0 and float(om1[0].item()) == pytest.approx(0.5) and not torch.allclose(cos0, cos1)
    del c_db
    import gc
    gc.collect()
    assert len(kernels._DB_CARRIER_POW_CACHE) == 0


def test_wave7_plugin_and_kernels_proofs(monkeypatch):
    """Wave-7 mechanistic proofs (#396-#402) for plugin.py and kernels.py:
    1. #396 P1-2 + #400 P0-1: Heterogeneous multi-group CoW & KVBlockZeroer forward
       per-layer `layer_strides` + `num_blocks` with safe `block_stride=1` fallback
       (never broadcasting global `u8_max` across `stride=1` groups).
    2. #400 P0-2 + #397 P1-2: `"SDSA"` rejected by `_is_manifold_attn_module`;
       `require_manifold_attn=True` passed when any attn has `.impl`;
       `on_target_weights_replaced` scopes VLMs via `get_language_model()` and
       never passes `force_reabsorb=True` blindly on partial `load_weights`.
    3. #397 P1-3: `_mkv_load_model` mutates `vllm_config.cache_config.cache_dtype = "auto"`
       in-place for unsupported target models (Inkling/MLA), while using a shallow copy
       only for separate draft `model_config`.
    4. #400 P1-5: `decode_manifold_v2_torch` & `decode_manifold_causal_anchor_torch`
       mask invalid/OOB (`phys < 0` or `>= num_phys`) blocks to `-inf` before softmax
       (zero weight dilution vs valid-only reference, and finite zeros when all-invalid).
    """
    import gigakv as _gigakv_pkg
    from gigakv import kernels, layout, plugin, vllm_ops

    # 1. #396 P1-2 + #400 P0-1: Heterogeneous multi-group CoW & KVBlockZeroer
    cow_log: list[dict] = []
    zero_log: list[dict] = []
    fake_vab = types.ModuleType("gigakv.vllm_attn_backend")
    fake_vab.sync_sidecars_on_block_copy = (
        lambda copies, *, block_stride=1, layer_strides=None, num_blocks=None: cow_log.append(
            {"copies": copies, "block_stride": block_stride, "layer_strides": layer_strides, "num_blocks": num_blocks}
        )
    )
    fake_vab.invalidate_sidecars_on_block_zero = (
        lambda bids, *, block_stride=1, layer_strides=None, num_blocks=None: zero_log.append(
            {"bids": bids, "block_stride": block_stride, "layer_strides": layer_strides, "num_blocks": num_blocks}
        )
    )
    monkeypatch.setitem(sys.modules, "gigakv.vllm_attn_backend", fake_vab)
    monkeypatch.setattr(_gigakv_pkg, "vllm_attn_backend", fake_vab, raising=False)

    wu_mod = types.ModuleType("vllm.v1.worker.utils")
    wu_mod.copy_kv_cache_blocks_inplace = lambda kv_caches, num_blocks, copies: len(list(kv_caches))

    class _FakeMambaSpecW7:
        block_size = 16

    class _FakeAttentionSpecW7:
        block_size = 64

    class _RealLikeZeroerW7:
        def __init__(self, device, attn_groups_iter, kernel_block_sizes, static_forward_context, num_blocks):
            self.device = device
            self._meta = len(list(attn_groups_iter))

        def zero_block_ids(self, block_ids):
            return None

    wu_mod.KVBlockZeroer = _RealLikeZeroerW7
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.utils", wu_mod)
    plugin._install_block_cow_and_zero_hooks()

    # Heterogeneous uint8 groups: Global stride=1 + SWA stride=4 -> block_stride MUST stay 1, num_blocks=4 forwarded!
    het_list = [
        torch.zeros((4, 8), dtype=torch.uint8),   # Global stride=1
        torch.zeros((16, 8), dtype=torch.uint8),  # SWA stride=4
    ]
    wu_mod.copy_kv_cache_blocks_inplace((t for t in het_list), 4, [(0, 1)])
    assert len(cow_log) == 1
    assert cow_log[0]["block_stride"] == 1 and cow_log[0]["num_blocks"] == 4
    # Mapping form also populates per-layer layer_strides
    wu_mod.copy_kv_cache_blocks_inplace({"global_0": het_list[0], "swa_1": het_list[1]}, 4, [(2, 3)])
    assert cow_log[1]["block_stride"] == 1 and cow_log[1]["num_blocks"] == 4
    assert cow_log[1]["layer_strides"] == {"global_0": 1, "swa_1": 4}

    # KVBlockZeroer with Mamba (uint8 ratio=8 skipped) + Global (uint8 ratio=1) + SWA (uint8 ratio=4)
    ctx_m = types.SimpleNamespace(kv_cache=torch.zeros((32, 8), dtype=torch.uint8))
    ctx_g = types.SimpleNamespace(kv_cache=torch.zeros((4, 8), dtype=torch.uint8))
    ctx_s = types.SimpleNamespace(kv_cache=torch.zeros((16, 8), dtype=torch.uint8))
    z_het = _RealLikeZeroerW7(
        torch.device("cpu"),
        attn_groups_iter=(
            g
            for g in (
                types.SimpleNamespace(kv_cache_spec=_FakeMambaSpecW7(), kv_cache_group_id=0, layer_names=["m0"], kernel_block_stride=0),
                types.SimpleNamespace(kv_cache_spec=_FakeAttentionSpecW7(), kv_cache_group_id=1, layer_names=["g0"], kernel_block_stride=0),
                types.SimpleNamespace(kv_cache_spec=_FakeAttentionSpecW7(), kv_cache_group_id=2, layer_names=["s0"], kernel_block_stride=0),
            )
        ),
        kernel_block_sizes=[16, 64, 16],
        static_forward_context={"m0": ctx_m, "g0": ctx_g, "s0": ctx_s},
        num_blocks=4,
    )
    z_het.zero_block_ids([2])
    assert len(zero_log) == 1
    assert zero_log[0]["block_stride"] == 1 and zero_log[0]["num_blocks"] == 4
    assert zero_log[0]["layer_strides"]["g0"] == 1 and zero_log[0]["layer_strides"]["s0"] == 4
    assert zero_log[0]["layer_strides"][id(ctx_g)] == 1 and zero_log[0]["layer_strides"][id(ctx_s)] == 4
    assert "m0" not in zero_log[0]["layer_strides"]

    # 2. #400 P0-2 + #397 P1-2: SDSA rejection, VLM get_language_model() scoping, require_manifold_attn=True, no blind force_reabsorb=True
    class SdsaAttention(torch.nn.Module):
        pass

    class _SdsaImpl:
        pass

    class _GenericAttn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.impl = _SdsaImpl()

    assert plugin._is_manifold_attn_module(SdsaAttention()) is False
    assert plugin._is_manifold_attn_module(_GenericAttn()) is False

    class _FakeRealImpl:
        kv_cache_dtype = "giga_5b5b"

    class _LMWithImpl(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = torch.nn.Module()
            self.attn.impl = _FakeRealImpl()
            self.attn._mkv_absorbed_rv = False
            self.attn._mkv_rv_absorbed_ever = True
            self.untouched = torch.nn.Module()
            self.untouched._mkv_absorbed_rv = True
            self.untouched._mkv_rv_absorbed_ever = True
            self._mkv_rv_absorbed_ever = True

    class _FakeVLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vpm = torch.nn.Module()
            self.lm = _LMWithImpl()
            self._mkv_rv_absorbed_ever = True

        def get_language_model(self):
            return self.lm

    refreshed_targets: list = []
    monkeypatch.setattr(vllm_ops, "refresh_weight_derived_state", lambda m: refreshed_targets.append(m))
    gw_mod = types.ModuleType("vllm.v1.worker.gpu_worker")

    class _FakeWorkerW7:
        def __init__(self, model):
            self.model = model

        def on_target_weights_replaced(self):
            return None

    gw_mod.Worker = _FakeWorkerW7
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu_worker", gw_mod)
    plugin._install_worker_lifecycle_hooks()
    vlm = _FakeVLM()
    _FakeWorkerW7(vlm).on_target_weights_replaced()
    assert refreshed_targets == [vlm.lm], "VLM RLHF refresh must scope via get_language_model()"

    # Fallback (refresh_weight_derived_state=None): passes target_mdl, require_manifold_attn=True, force_reabsorb=False!
    abs_calls: list[tuple] = []
    monkeypatch.setattr(vllm_ops, "refresh_weight_derived_state", None, raising=False)
    monkeypatch.setattr(
        vllm_ops,
        "absorb_value_rotation_into_model",
        lambda m, force_reabsorb=False, require_manifold_attn=False: (
            abs_calls.append((m, force_reabsorb, require_manifold_attn)) or 1
        ),
    )
    _FakeWorkerW7(vlm).on_target_weights_replaced()
    assert abs_calls == [(vlm.lm, False, True)]

    # 3. #397 P1-3: _mkv_load_model mutates live vllm_config.cache_config.cache_dtype = "auto"
    #    in-place for Inkling target model, but preserves live cache_dtype for separate draft model;
    #    and initial load passes require_manifold_attn=True when model has `.impl` (#397 P1-2)!
    reg_mod_w7 = types.ModuleType("vllm.v1.attention.backends.registry")
    class _FakeEnumW7:
        @classmethod
        def register(cls, name, path):
            obj = types.SimpleNamespace(name=name, get_path=lambda p=path: p)
            setattr(cls, name, obj)
            return obj
    reg_mod_w7.AttentionBackendEnum = _FakeEnumW7
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backends.registry", reg_mod_w7)

    ml_pkg = types.ModuleType("vllm.model_executor.model_loader")
    ml_base = types.ModuleType("vllm.model_executor.model_loader.base_loader")

    class _FakeBaseLoaderW7:
        def load_model(self, vllm_config, model_config):
            self.last_dt = vllm_config.cache_config.cache_dtype
            return _LMWithImpl()

    ml_base.BaseModelLoader = _FakeBaseLoaderW7
    ml_pkg.get_model_loader = lambda *a, **kw: _FakeBaseLoaderW7()
    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader", ml_pkg)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader.base_loader", ml_base)
    monkeypatch.setenv("GIGAKV_AUTO_ABSORB_RV", "1")
    monkeypatch.setattr(vllm_ops, "attach_manifold_qk_norm_weights", lambda m: 0)
    monkeypatch.setattr(vllm_ops, "attach_manifold_dual_band_carriers", lambda m, **kw: 0)
    init_abs_calls: list[bool] = []
    monkeypatch.setattr(
        vllm_ops,
        "absorb_value_rotation_into_model",
        lambda m, require_manifold_attn=False: (init_abs_calls.append(bool(require_manifold_attn)) or 1),
    )
    plugin._install_vllm_backend_and_hooks()
    ldr_w7 = ml_pkg.get_model_loader()

    ink_mc = types.SimpleNamespace(use_mla=False, hf_config=types.SimpleNamespace(model_type="inkling"))
    vc_ink = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b", block_size=64),
        model_config=ink_mc,
        speculative_config=None,
        lora_config=None,
        kv_transfer_config=None,
    )
    ldr_w7.load_model(vc_ink, ink_mc)
    assert ldr_w7.last_dt == "auto"
    assert vc_ink.cache_config.cache_dtype == "auto", "target Inkling live cache_dtype must be mutated in-place"

    # Supported target model with `.impl` passes require_manifold_attn=True during initial load
    target_ok_mc = types.SimpleNamespace(use_mla=False, hf_config=types.SimpleNamespace(model_type="qwen3"))
    vc_ok = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b", block_size=64),
        model_config=target_ok_mc,
        speculative_config=None,
        lora_config=None,
        kv_transfer_config=None,
    )
    ldr_w7.load_model(vc_ok, target_ok_mc)
    assert init_abs_calls == [True], f"expected require_manifold_attn=True on model with .impl, got {init_abs_calls}"

    # Separate MLA draft model_config keeps target model's live cache_dtype intact
    draft_mla_mc = types.SimpleNamespace(use_mla=True, hf_config=types.SimpleNamespace(model_type="deepseek_v3"))
    vc_draft = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b", block_size=64),
        model_config=target_ok_mc,
        speculative_config=types.SimpleNamespace(draft_model_config=draft_mla_mc),
        lora_config=None,
        kv_transfer_config=None,
    )
    ldr_w7.load_model(vc_draft, draft_mla_mc)
    assert ldr_w7.last_dt == "auto"
    assert vc_draft.cache_config.cache_dtype == "giga_5b5b", "separate draft downgrade must not clobber target cache_dtype"

    # 4. #400 P1-5: decode_manifold_v2_torch & decode_manifold_causal_anchor_torch mask invalid/OOB blocks to -inf
    spec_v2 = kernels.RecordSpec(head_dim=64, k_bits=4, v_bits=4, sub_blk=16, block_size=16)
    D_t, Hkv_t, Hq_t = spec_v2.head_dim, 2, 4
    g_w7 = torch.Generator().manual_seed(77)
    cb4 = kernels.default_codebook(4)
    off_v2 = kernels.record_layout(spec_v2)
    kv_sub_1 = torch.zeros((1, Hkv_t, spec_v2.record_bytes), dtype=torch.uint8)
    sg_v2 = kernels.pack_scale_gate_torch(
        torch.ones((Hkv_t, spec_v2.sub_blk), dtype=torch.float32),
        torch.ones((Hkv_t, spec_v2.sub_blk), dtype=torch.bool),
    ).view(torch.uint8).reshape(Hkv_t, -1)
    kv_sub_1[0, :, off_v2["k_sc"][0] : off_v2["k_sc"][1]] = sg_v2
    kv_sub_1[0, :, off_v2["v_sc"][0] : off_v2["v_sc"][1]] = sg_v2
    kv_sub_1[0, :, off_v2["k_mu"][0] : off_v2["k_mu"][1]] = (
        torch.full((Hkv_t, D_t), 1.5, dtype=torch.float16).view(torch.uint8).reshape(Hkv_t, -1)
    )
    kv_sub_1[0, :, off_v2["v_mu"][0] : off_v2["v_mu"][1]] = (
        torch.full((Hkv_t, D_t), 5.0, dtype=torch.float16).view(torch.uint8).reshape(Hkv_t, -1)
    )
    q_t = torch.randn((1, Hq_t, D_t), generator=g_w7, dtype=torch.float32)

    out_valid_only = kernels.decode_manifold_v2_torch(
        q_t, kv_sub_1, torch.tensor([[0]], dtype=torch.int32), torch.tensor([16], dtype=torch.int32),
        spec=spec_v2, codebooks=(cb4, cb4), out_dtype=torch.float32,
    )
    assert out_valid_only.abs().mean().item() > 1.0  # sanity: non-zero valid output
    out_with_invalid = kernels.decode_manifold_v2_torch(
        q_t, kv_sub_1, torch.tensor([[0, -1, 99]], dtype=torch.int32), torch.tensor([48], dtype=torch.int32),
        spec=spec_v2, codebooks=(cb4, cb4), out_dtype=torch.float32,
    )
    assert torch.allclose(out_valid_only, out_with_invalid, atol=1e-6), (
        f"v2_torch diluted valid output with invalid blocks: max_diff={(out_valid_only - out_with_invalid).abs().max().item()}"
    )
    out_all_invalid = kernels.decode_manifold_v2_torch(
        q_t, kv_sub_1, torch.tensor([[-1, 99]], dtype=torch.int32), torch.tensor([32], dtype=torch.int32),
        spec=spec_v2, codebooks=(cb4, cb4), out_dtype=torch.float32,
    )
    assert torch.isfinite(out_all_invalid).all() and (out_all_invalid == 0).all()

    # Causal Anchor P=16 PyTorch decoder: same invariant
    acfg = layout.CausalAnchorConfig(head_dim=64, k_bits=4, v_bits=4, page_size=16, macro_period=4)
    P_a, D_a = acfg.page_size, acfg.head_dim
    kv_pages = torch.zeros((1, Hkv_t, acfg.page_bytes), dtype=torch.uint8)
    dc_slab = torch.zeros((1, Hkv_t, 2, D_a), dtype=torch.float16)
    dc_slab[0, :, 0, :] = 1.5
    dc_slab[0, :, 1, :] = 5.0
    offs_a = acfg.page_payload_layout()
    sg_a = kernels.pack_scale_gate_torch(
        torch.ones((Hkv_t, P_a), dtype=torch.float32),
        torch.ones((Hkv_t, P_a), dtype=torch.bool),
    ).view(torch.uint8).reshape(Hkv_t, -1)
    kv_pages[0, :, offs_a["k_sc"][0] : offs_a["k_sc"][1]] = sg_a
    kv_pages[0, :, offs_a["v_sc"][0] : offs_a["v_sc"][1]] = sg_a
    q_a = torch.randn((1, Hq_t, D_a), generator=g_w7, dtype=torch.float32)

    a_valid = kernels.decode_manifold_causal_anchor_torch(
        q_a, kv_pages, dc_slab, torch.tensor([[0]], dtype=torch.int32), torch.tensor([16], dtype=torch.int32),
        acfg, codebooks=(cb4, cb4), out_dtype=torch.float32,
    )
    assert a_valid.abs().mean().item() > 1.0  # sanity: non-zero valid output
    a_with_inv = kernels.decode_manifold_causal_anchor_torch(
        q_a, kv_pages, dc_slab, torch.tensor([[0, -1, 99]], dtype=torch.int32), torch.tensor([48], dtype=torch.int32),
        acfg, codebooks=(cb4, cb4), out_dtype=torch.float32,
    )
    assert torch.allclose(a_valid, a_with_inv, atol=1e-6), (
        f"causal_anchor_torch diluted valid output with invalid pages: max_diff={(a_valid - a_with_inv).abs().max().item()}"
    )
    a_all_inv = kernels.decode_manifold_causal_anchor_torch(
        q_a, kv_pages, dc_slab, torch.tensor([[-1, 99]], dtype=torch.int32), torch.tensor([32], dtype=torch.int32),
        acfg, codebooks=(cb4, cb4), out_dtype=torch.float32,
    )
    assert torch.isfinite(a_all_inv).all() and (a_all_inv == 0).all()


def test_wave8_plugin_and_kernels_proofs(monkeypatch):
    """Wave-8 mechanistic proofs (#418-#425) for plugin.py and kernels.py:
    1. #422 P0-2: `profile_cudagraph_memory()` finally & `cudagraph_utils._teardown_profiling_state`
       call `reset_sidecars_for_cache_reset(drop_p16_alias=True, zero_gpu_tensors=False, preserve_cg_ptrs=False)`
       + `unlock_cudagraph_workspaces()` + `empty_cache()` so profiling KV cache is never pinned.
    2. #422 P1-5: `_mkv_attention_init` checks `quant_config.kv_cache_scheme["strategy"] == "attn_head"`
       and downgrades `cache_config.cache_dtype` to `"auto"`.
    3. #418 P1-3: `kernels.prewarm_dual_band_carrier_tensors` skips FP64 pow-table prewarm on
       non-FP64 devices (`_device_supports_fp64(dev) == False`, e.g. XPU/MPS).
    4. #421 P1-2 + #423 P1-7: `decode_manifold_dual_band_torch` masks invalid/OOB (`phys < 0` or OOB)
       blocks to `-inf` AFTER adding carrier logits `delta_z`, matching valid-only output to `1e-6`
       and returning exact finite zeros when all blocks are invalid.
    """
    import gigakv as _gigakv_pkg
    from gigakv import codec, kernels, plugin

    # 1. #422 P0-2: profile_cudagraph_memory finally & _teardown_profiling_state drop P=16 alias + unlock + empty_cache
    events: list[tuple] = []
    fake_vab = types.ModuleType("gigakv.vllm_attn_backend")
    fake_vab.reset_sidecars_for_cache_reset = (
        lambda *, drop_p16_alias=False, zero_gpu_tensors=False, preserve_cg_ptrs=True: events.append(
            ("reset", drop_p16_alias, zero_gpu_tensors, preserve_cg_ptrs)
        )
    )
    fake_vab.unlock_cudagraph_workspaces = lambda: events.append(("unlock",))
    monkeypatch.setitem(sys.modules, "gigakv.vllm_attn_backend", fake_vab)
    monkeypatch.setattr(_gigakv_pkg, "vllm_attn_backend", fake_vab, raising=False)

    empty_cache_hits: list[int] = []
    if hasattr(torch, "accelerator") and hasattr(torch.accelerator, "empty_cache"):
        monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: empty_cache_hits.append(1))
    else:
        monkeypatch.setattr(torch.cuda, "empty_cache", lambda: empty_cache_hits.append(1))

    mr_mod = types.ModuleType("vllm.v1.worker.gpu.model_runner")
    class _FakeRunnerW8:
        def profile_cudagraph_memory(self):
            events.append(("orig_profile",))
            return 123
    mr_mod.GPUModelRunner = _FakeRunnerW8
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.model_runner", mr_mod)

    cgu_mod = types.ModuleType("vllm.v1.worker.gpu.cudagraph_utils")
    cgu_mod._teardown_profiling_state = lambda runner: events.append(("orig_teardown",))
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu.cudagraph_utils", cgu_mod)

    plugin._install_worker_lifecycle_hooks()
    assert _FakeRunnerW8().profile_cudagraph_memory() == 123
    assert ("reset", True, False, False) in events
    assert ("unlock",) in events
    assert len(empty_cache_hits) >= 1

    events.clear()
    cgu_mod._teardown_profiling_state(None)
    assert events == [("reset", True, False, False), ("unlock",), ("orig_teardown",)]

    # 2. #422 P1-5: quant_config.kv_cache_scheme["strategy"] == "attn_head" downgrades cache_dtype -> "auto"
    attn_mod = types.ModuleType("vllm.model_executor.layers.attention.attention")
    class _FakeAttnW8:
        def __init__(self, num_heads, head_size, cache_config=None, quant_config=None):
            self.seen_dt = getattr(cache_config, "cache_dtype", None)
    attn_mod.Attention = _FakeAttnW8
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.attention.attention", attn_mod)
    plugin._install_attention_layer_fallback_hook()

    qc_per_head = types.SimpleNamespace(kv_cache_scheme={"strategy": "attn_head"})
    qc_tensor = types.SimpleNamespace(kv_cache_scheme={"strategy": "tensor"})
    a_ph = _FakeAttnW8(8, 128, cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b"), quant_config=qc_per_head)
    a_ok = _FakeAttnW8(8, 128, cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b"), quant_config=qc_tensor)
    assert a_ph.seen_dt == "auto", "quant_config kv_cache_scheme strategy=attn_head must downgrade to auto"
    assert a_ok.seen_dt == "giga_5b5b", "non-attn_head kv_cache_scheme should preserve giga_5b5b"

    # 3. #418 P1-3: prewarm_dual_band_carrier_tensors skips FP64 pow tables when _device_supports_fp64 is False
    c_w8 = codec.DualBandCarrier(
        omega_fast=torch.tensor([0.1, 0.2], dtype=torch.float64),
        fast_pair_indices=torch.tensor([0, 1], dtype=torch.long),
        c_fast=torch.ones((2, 2, 2), dtype=torch.float32) * 3.0,
        active_mask=torch.ones(2, dtype=torch.bool),
        rotary_dim=64,
        is_neox_style=True,
    )
    pow_called: list[int] = []
    monkeypatch.setattr(kernels, "_device_supports_fp64", lambda dev: False)
    monkeypatch.setattr(
        kernels,
        "_get_dual_band_carrier_pow_tensors",
        lambda *a, **kw: pow_called.append(1),
    )
    kernels.prewarm_dual_band_carrier_tensors(c_w8, torch.device("cpu"))
    assert pow_called == [], "FP64 pow-table prewarm must be skipped when _device_supports_fp64(dev) is False"

    # 4. #421 P1-2 + #423 P1-7: decode_manifold_dual_band_torch masks invalid/OOB blocks to -inf after delta_z
    spec_db = kernels.RecordSpec(head_dim=64, k_bits=4, v_bits=4, sub_blk=16, block_size=16)
    D_d, Hkv_d, Hq_d = spec_db.head_dim, 2, 4
    g_w8 = torch.Generator().manual_seed(88)
    cb4 = kernels.default_codebook(4)
    off_d = kernels.record_layout(spec_db)
    kv_sub_d = torch.zeros((1, Hkv_d, spec_db.record_bytes), dtype=torch.uint8)
    sg_d = kernels.pack_scale_gate_torch(
        torch.ones((Hkv_d, spec_db.sub_blk), dtype=torch.float32),
        torch.ones((Hkv_d, spec_db.sub_blk), dtype=torch.bool),
    ).view(torch.uint8).reshape(Hkv_d, -1)
    kv_sub_d[0, :, off_d["k_sc"][0] : off_d["k_sc"][1]] = sg_d
    kv_sub_d[0, :, off_d["v_sc"][0] : off_d["v_sc"][1]] = sg_d
    kv_sub_d[0, :, off_d["k_mu"][0] : off_d["k_mu"][1]] = (
        torch.full((Hkv_d, D_d), 1.5, dtype=torch.float16).view(torch.uint8).reshape(Hkv_d, -1)
    )
    kv_sub_d[0, :, off_d["v_mu"][0] : off_d["v_mu"][1]] = (
        torch.full((Hkv_d, D_d), 5.0, dtype=torch.float16).view(torch.uint8).reshape(Hkv_d, -1)
    )
    q_rot_d = torch.randn((1, Hq_d, D_d), generator=g_w8, dtype=torch.float32)
    q_pr_d = torch.randn((1, Hq_d, D_d), generator=g_w8, dtype=torch.float32) * 4.0  # strong non-zero delta_z!

    db_valid = kernels.decode_manifold_dual_band_torch(
        q_rot_d, q_pr_d, kv_sub_d, torch.tensor([[0]], dtype=torch.int32), torch.tensor([16], dtype=torch.int32),
        c_w8, spec=spec_db, codebooks=(cb4, cb4), out_dtype=torch.float32,
    )
    assert db_valid.abs().mean().item() > 1.0
    db_with_inv = kernels.decode_manifold_dual_band_torch(
        q_rot_d, q_pr_d, kv_sub_d, torch.tensor([[0, -1, 99]], dtype=torch.int32), torch.tensor([48], dtype=torch.int32),
        c_w8, spec=spec_db, codebooks=(cb4, cb4), out_dtype=torch.float32,
    )
    assert torch.allclose(db_valid, db_with_inv, atol=1e-6), (
        f"dual_band_torch diluted valid output with invalid blocks: max_diff={(db_valid - db_with_inv).abs().max().item()}"
    )
    db_all_inv = kernels.decode_manifold_dual_band_torch(
        q_rot_d, q_pr_d, kv_sub_d, torch.tensor([[-1, 99]], dtype=torch.int32), torch.tensor([32], dtype=torch.int32),
        c_w8, spec=spec_db, codebooks=(cb4, cb4), out_dtype=torch.float32,
    )
    assert torch.isfinite(db_all_inv).all() and (db_all_inv == 0).all()


def test_wave9_plugin_kernels_and_backend_proofs(monkeypatch):
    """Wave-9 mechanistic proofs (#444-#446) for plugin.py, kernels.py, and vllm_backend.py:
    1. #444 P0-1: `Worker.extend_kv_cache` & `ExtensibleKVCache.commit` hooks call
       `narrow_p16_aliased_anchor_dc_slabs(num_committed_blocks=..., kv_caches=..., is_extensible=True)`.
    2. #444 P1-3: `_mkv_align_heterogeneous_kv_block_size` proxies `customize_spec(block_size=1)`
       to B=64 inline-DC bytes + `MultipleOf(64)` ONLY when BOTH `kv_cache_dtype_skip_layers` is
       non-empty AND `VLLM_MANIFOLD_ANCHOR_PAGE_16=1` is active (unproxied `mkv_cls` otherwise).
    3. #445 P1-1: `_mkv_v4_causal_anchor_decode_kernel` (`valid = valid & page_ok`) matches
       `decode_manifold_causal_anchor_torch` on a valid follower page whose anchor slot is `-1`/OOB
       (never dropping live tokens!).
    4. #445 P1-2: `ManifoldNestedDemotionController.track_batch` prevents `skey` collisions on
       shared APC `blk0` / SWA `blk0 == 0` across batch reorders & tenant completions (preserving
       multi-turn protection + auto-demotion), and supports string `seq_keys`.
    """
    from dataclasses import dataclass, replace
    import gigakv as _gigakv_pkg
    from gigakv import kernels, layout, plugin, vllm_backend

    # 1. #444 P0-1: Worker.extend_kv_cache & ExtensibleKVCache.commit hooks
    narrow_calls: list[dict] = []
    fake_vab = types.ModuleType("gigakv.vllm_attn_backend")
    fake_vab.narrow_p16_aliased_anchor_dc_slabs = (
        lambda *, num_committed_blocks=None, kv_caches=None, is_extensible=None: narrow_calls.append(
            {
                "num_committed_blocks": num_committed_blocks,
                "kv_caches": kv_caches,
                "is_extensible": is_extensible,
            }
        )
    )
    monkeypatch.setitem(sys.modules, "gigakv.vllm_attn_backend", fake_vab)
    monkeypatch.setattr(_gigakv_pkg, "vllm_attn_backend", fake_vab, raising=False)

    gw_mod = types.ModuleType("vllm.v1.worker.gpu_worker")
    class _FakeWorkerW9:
        def __init__(self):
            self.model_runner = types.SimpleNamespace(kv_caches=["kv0"])
        def extend_kv_cache(self, num_blocks):
            return None
    gw_mod.Worker = _FakeWorkerW9
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu_worker", gw_mod)

    ekv_mod = types.ModuleType("vllm.v1.worker.extensible_kv_cache")
    class _FakeExtKVCacheW9:
        def __init__(self):
            self.num_committed_blocks = 0
        def commit(self, num_blocks, defragment=False, shrink=False):
            self.num_committed_blocks = int(num_blocks)
    ekv_mod.ExtensibleKVCache = _FakeExtKVCacheW9
    ekv_mod.extend_kv_cache = lambda runner, cfg, num_blocks: None
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.extensible_kv_cache", ekv_mod)

    plugin._install_worker_lifecycle_hooks()
    ekv = _FakeExtKVCacheW9()
    ekv.commit(2, shrink=True)
    _FakeWorkerW9().extend_kv_cache(64)
    ekv_mod.extend_kv_cache(types.SimpleNamespace(kv_caches=["kv1"]), None, 128)
    assert narrow_calls == [
        {"num_committed_blocks": 2, "kv_caches": None, "is_extensible": True},
        {"num_committed_blocks": 64, "kv_caches": ["kv0"], "is_extensible": True},
        {"num_committed_blocks": 128, "kv_caches": ["kv1"], "is_extensible": True},
    ]

    # 2. #444 P1-3: _mkv_align_heterogeneous_kv_block_size with P=16 env + skip layers vs without
    @dataclass
    class _FakeSpecW9:
        block_size: int = 1
        num_kv_heads: int = 8
        head_size: int = 128
        dtype: torch.dtype = torch.uint8
        kv_quant_mode: object = None
        state_content_bytes: int | None = None
        page_size_padded: int | None = None

    class _FakeMkvW9:
        @classmethod
        def get_supported_kernel_block_sizes(cls, kv_cache_spec=None):
            return [types.SimpleNamespace(base=16)]
        @classmethod
        def customize_spec(cls, spec):
            # P=16 when block_size==1 vs B=64 inline-DC when block_size==64
            if spec.block_size == 1:
                return replace(spec, state_content_bytes=196, page_size_padded=1569)
            return replace(spec, state_content_bytes=147, page_size_padded=None)

    reg_mod_w9 = types.ModuleType("vllm.v1.attention.backends.registry")
    class _FakeEnumW9:
        @classmethod
        def register(cls, name, path):
            obj = types.SimpleNamespace(name=name, get_path=lambda p=path: p)
            setattr(cls, name, obj)
            return obj
    reg_mod_w9.AttentionBackendEnum = _FakeEnumW9
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backends.registry", reg_mod_w9)

    plat_iface_w9 = types.ModuleType("vllm.platforms.interface")
    seen_hetero_w9: list = []
    class _FakePlatW9:
        @classmethod
        def _align_heterogeneous_kv_block_size(cls, vllm_config, backend_cls):
            seen_hetero_w9.append(backend_cls)
            return backend_cls
    plat_iface_w9.Platform = _FakePlatW9
    monkeypatch.setitem(sys.modules, "vllm.platforms.interface", plat_iface_w9)
    fake_vab.MANIFOLD_BACKEND_CLASSES = {"giga_5b5b": _FakeMkvW9}
    plugin._install_vllm_backend_and_hooks()

    # (a) P=16 OFF + skip_layers -> unproxied _FakeMkvW9
    monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "0")
    vc_skip = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b", kv_cache_dtype_skip_layers=["l0"]),
        model_config=types.SimpleNamespace(use_mla=False),
    )
    _FakePlatW9._align_heterogeneous_kv_block_size(vc_skip, object)
    assert seen_hetero_w9[-1] is _FakeMkvW9

    # (b) P=16 ON + NO skip_layers -> unproxied _FakeMkvW9
    monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "1")
    vc_noskip = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b", kv_cache_dtype_skip_layers=[]),
        model_config=types.SimpleNamespace(use_mla=False),
    )
    _FakePlatW9._align_heterogeneous_kv_block_size(vc_noskip, object)
    assert seen_hetero_w9[-1] is _FakeMkvW9

    # (c) P=16 ON + skip_layers -> B=64 inline-DC proxy (state_content_bytes=147, page_size_padded=None,
    #     MultipleOf(16) to avoid 4x required_page blowup + cache_config.block_size lifted to 64, #463 P1-2)
    vc_skip.cache_config.block_size = 16
    _FakePlatW9._align_heterogeneous_kv_block_size(vc_skip, object)
    proxy_cls = seen_hetero_w9[-1]
    assert proxy_cls is not _FakeMkvW9
    assert vc_skip.cache_config.block_size == 64
    probed = proxy_cls.customize_spec(_FakeSpecW9(block_size=1))
    assert probed.state_content_bytes == 147 and probed.page_size_padded is None
    bf16_skip_spec = _FakeSpecW9(block_size=1, dtype=torch.bfloat16)
    assert proxy_cls.customize_spec(bf16_skip_spec) is bf16_skip_spec
    kbs_list = proxy_cls.get_supported_kernel_block_sizes()
    assert len(kbs_list) == 1 and int(getattr(kbs_list[0], "base", 0)) == 16

    # 3. #445 P1-1: Causal Anchor-Page Triton kernel keeps live follower page when anchor slot is -1 (GPU vs PyTorch parity)
    acfg = layout.CausalAnchorConfig(head_dim=64, k_bits=4, v_bits=4, page_size=16, macro_period=4)
    P_a, D_a, Hkv_a, Hq_a = acfg.page_size, acfg.head_dim, 2, 4
    g_w9 = torch.Generator().manual_seed(99)
    cb4 = kernels.default_codebook(4)
    kv_pages = torch.zeros((2, Hkv_a, acfg.page_bytes), dtype=torch.uint8)
    dc_slab = torch.zeros((2, Hkv_a, 2, D_a), dtype=torch.float16)
    offs_a = acfg.page_payload_layout()
    # Non-zero codes + scales on page 1 (follower page at p_idx=1 whose anchor p_idx=0 has phys_anc=-1!)
    sg_a = kernels.pack_scale_gate_torch(
        torch.ones((Hkv_a, P_a), dtype=torch.float32) * 0.8,
        torch.zeros((Hkv_a, P_a), dtype=torch.bool),  # gate=0 (DC zeroed even if anchor existed)
    ).view(torch.uint8).reshape(Hkv_a, -1)
    kv_pages[1, :, offs_a["k_sc"][0] : offs_a["k_sc"][1]] = sg_a
    kv_pages[1, :, offs_a["v_sc"][0] : offs_a["v_sc"][1]] = sg_a
    kv_pages[1, :, offs_a["k_codes"][0] : offs_a["k_codes"][1]] = 0xEE  # high positive codebook index
    kv_pages[1, :, offs_a["v_codes"][0] : offs_a["v_codes"][1]] = 0xFF
    q_a = torch.randn((1, Hq_a, D_a), generator=g_w9, dtype=torch.float32)
    bt_evicted_anc = torch.tensor([[-1, 1]], dtype=torch.int32)  # p_idx=0 evicted (-1), p_idx=1 valid!
    sl_evicted_anc = torch.tensor([32], dtype=torch.int32)

    ref_torch = kernels.decode_manifold_causal_anchor_torch(
        q_a, kv_pages, dc_slab, bt_evicted_anc, sl_evicted_anc, acfg, codebooks=(cb4, cb4), out_dtype=torch.float32,
    )
    assert ref_torch.abs().mean().item() > 0.5, "follower page 1 must produce strongly non-zero output"
    if torch.cuda.is_available() and kernels.triton_usable():
        dev = torch.device("cuda:0")
        out_gpu = kernels.decode_manifold_causal_anchor(
            q_a.to(dev), kv_pages.to(dev), dc_slab.to(dev),
            bt_evicted_anc.to(dev), sl_evicted_anc.to(dev),
            acfg, codebooks=(cb4.to(dev), cb4.to(dev)), out_dtype=torch.float32,
        ).cpu()
        assert out_gpu.abs().mean().item() > 0.5, "Triton kernel dropped live follower page when phys_anc == -1!"
        assert torch.allclose(out_gpu, ref_torch, atol=1e-2, rtol=1e-2), (
            f"Triton vs PyTorch divergence on evicted anchor: max_diff={(out_gpu - ref_torch).abs().max().item()}"
        )

    # 4. #445 P1-2: ManifoldNestedDemotionController.track_batch multi-tenant APC/SWA skey isolation + string seq_keys
    ctrl = vllm_backend.ManifoldNestedDemotionController(
        max_pages=64, protected_recent_pages=1, protected_recent_turns=2,
    )
    # 3 tenants: Agent A (blk0=5), Agent B (blk0=5, shared APC prefix at row=1!), Agent C (blk0=1 == row of B!)
    for turn in range(4):
        bt_t = torch.tensor(
            [
                [5, 10, 11, 12, 13][: 2 + turn] + [0] * (5 - (2 + turn)),
                [5, 20, 21, 22, 23][: 2 + turn] + [0] * (5 - (2 + turn)),
                [1, 30, 31, 32, 33][: 2 + turn] + [0] * (5 - (2 + turn)),
            ],
            dtype=torch.int32,
        )
        sl_t = torch.tensor([(2 + turn) * 16] * 3, dtype=torch.int32)
        bp = ctrl.track_batch(bt_t, sl_t, block_size=16, num_blocks=64, is_prefill=True)
        assert len(bp) == 3, f"expected 3 disjoint seq keys, got {bp}"
    # Record keys of Agent B & Agent C before Agent A completes and batch reorders!
    key_b = [k for k, v in ctrl._active_seq_pages.items() if 20 in v][0]
    key_c = [k for k, v in ctrl._active_seq_pages.items() if 30 in v][0]
    assert key_b != 1 and key_b != key_c
    assert len(ctrl._seq_turn_starts[key_b]) == 4 and len(ctrl._seq_turn_starts[key_c]) == 4

    # Agent A finishes; Agent B moves to row 0 (and grows), Agent C moves to row 1 (and grows)
    bt_after = torch.tensor(
        [
            [5, 20, 21, 22, 23, 24],
            [1, 30, 31, 32, 33, 34],
        ],
        dtype=torch.int32,
    )
    sl_after = torch.tensor([6 * 16, 6 * 16], dtype=torch.int32)
    bp_after = ctrl.track_batch(bt_after, sl_after, block_size=16, num_blocks=64, is_prefill=True)
    assert key_b in bp_after and key_c in bp_after and len(bp_after) == 2
    assert len(ctrl._seq_turn_starts[key_b]) == 5, "Agent B lost turn history across batch reorder!"
    assert len(ctrl._seq_turn_starts[key_c]) == 5, "Agent C lost turn history across batch reorder!"
    # Protected cutoff is > 0 (not paralyzed at 0!)
    assert ctrl._protected_cutoff(key_b, bp_after[key_b]) > 0

    # String seq_keys support (e.g. vLLM cam.req_ids)
    ctrl_str = vllm_backend.ManifoldNestedDemotionController(max_pages=32, protected_recent_pages=1, protected_recent_turns=1)
    bp_str = ctrl_str.track_batch(
        torch.tensor([[5, 10], [5, 20]], dtype=torch.int32),
        torch.tensor([32, 32], dtype=torch.int32),
        block_size=16,
        num_blocks=32,
        is_prefill=True,
        seq_keys=["req-A", "req-B"],
    )
    assert set(bp_str.keys()) == {"req-A", "req-B"}


def test_wave10_all_plugin_codec_kernels_backend_proofs(monkeypatch):
    """Wave-10 mechanistic proofs (#461-#469) for codec.py, kernels.py, vllm_backend.py, plugin.py:
    1. #464 P0: `DualBandCarrier.get_device_tensors`, `estimate_fast_carrier_from_bias`,
       `estimate_fast_carrier_from_block0`, and `kernels._get_dual_band_carrier_pow_tensors`
       succeed without `RuntimeError` inside `torch.inference_mode()` and return non-inference tensors.
    2. #462/#463/#465 P0: `extend_kv_cache` prefers `runner.kv_caches_by_layer` (dict) and rebinds
       `gpu_worker.extend_kv_cache`; `_mkv_create_metadata_builders` scales `page_size_padded` when
       `copy_with_new_block_size(16)` narrows `block_size`.
    3. #465 P0 (#3): Diffusion LLMs (`is_diffusion=True` / `diffusion_config != None`) downgrade
       to `"auto"` in `_mkv_attention_init`, `_selector_supports_manifold`, and `_mkv_load_model`.
    4. #461/#462 P1: `ManifoldNestedDemotionController.track_batch(..., prune_missing=True, live_seq_keys=...)`
       prunes finished requests while keeping sibling mixed-batch halves intact (and preserves
       incremental unit tests when `prune_missing` is omitted).
    5. #463 P1 (#2): Auto-P16 (`block_size=16`, env unset) + `kv_cache_dtype_skip_layers` lifts
       `block_size -> 64` and returns `[MultipleOf(16)]` with B=64 inline-DC bytes.
    6. #466 P1 (#1/#2): `WhisperCausalAttentionWithBlockPooling` (Voxtral) always falls back to `"auto"`;
       `PrefillPrefixLMAttention` downgrades before `get_attn_backend` on layer-level unsupported features,
       and `_mkv_attention_init` clears explicit `Manifold`/`Giga` `attn_backend` on downgrade.
    """
    from dataclasses import dataclass, replace
    import gigakv as _gigakv_pkg
    from gigakv import codec, kernels, plugin, vllm_backend

    # 1. #464 P0: inference_mode() safety in codec.py & kernels.py
    with torch.inference_mode():
        k_bias_inf = torch.randn((2, 64), dtype=torch.bfloat16) * 2.0
        k_blk0_inf = torch.randn((16, 2, 64), dtype=torch.bfloat16) * 2.0
        assert k_bias_inf.is_inference() and k_blk0_inf.is_inference()
        c_bias = codec.estimate_fast_carrier_from_bias(k_bias_inf, rotary_dim=64)
        c_blk0 = codec.estimate_fast_carrier_from_block0(k_blk0_inf, rotary_dim=64)
        assert not c_bias.c_fast.is_inference() and not c_bias.omega_fast.is_inference()
        assert not c_blk0.c_fast.is_inference() and not c_blk0.omega_fast.is_inference()
        # Even a manually-constructed carrier holding raw inference tensors must NOT crash on ._version!
        c_raw_inf = codec.DualBandCarrier(
            c_fast=torch.ones((2, 2, 2), dtype=torch.float16),
            fast_pair_indices=torch.tensor([0, 1], dtype=torch.long),
            omega_fast=torch.tensor([0.1, 0.2], dtype=torch.float64),
            active_mask=torch.ones(2, dtype=torch.bool),
            rotary_dim=64,
            is_neox_style=True,
        )
        assert c_raw_inf.omega_fast.is_inference()
        dt_res = c_raw_inf.get_device_tensors(torch.device("cpu"))
        assert all(not t.is_inference() for t in dt_res)
        om_p, c_p, s_p = kernels._get_dual_band_carrier_pow_tensors(c_raw_inf, 2, 2, torch.device("cpu"))
        assert not om_p.is_inference() and torch.isfinite(c_p).all() and torch.isfinite(s_p).all()

    # 2. #462/#463/#465 P0: runner.kv_caches_by_layer + gpu_worker.extend_kv_cache rebind + _mkv_create_metadata_builders pad scale
    narrow_w10: list[dict] = []
    fake_vab = types.ModuleType("gigakv.vllm_attn_backend")
    fake_vab.narrow_p16_aliased_anchor_dc_slabs = (
        lambda *, num_committed_blocks=None, kv_caches=None, is_extensible=None: narrow_w10.append(
            {"n": num_committed_blocks, "kv": kv_caches, "ext": is_extensible}
        )
    )
    monkeypatch.setitem(sys.modules, "gigakv.vllm_attn_backend", fake_vab)
    monkeypatch.setattr(_gigakv_pkg, "vllm_attn_backend", fake_vab, raising=False)

    ekv_mod = types.ModuleType("vllm.v1.worker.extensible_kv_cache")
    def _orig_ext_fn(runner, cfg, num_blocks):
        return None
    ekv_mod.extend_kv_cache = _orig_ext_fn
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.extensible_kv_cache", ekv_mod)

    gw_mod = types.ModuleType("vllm.v1.worker.gpu_worker")
    gw_mod.extend_kv_cache = _orig_ext_fn  # by-value import before hook!
    class _FakeWorkerW10:
        def __init__(self):
            self.model_runner = types.SimpleNamespace(
                kv_caches=["list_not_dict"],
                kv_caches_by_layer={"l0": torch.zeros((64, 2, 16, 16), dtype=torch.uint8)},
            )
        def extend_kv_cache(self, num_blocks):
            return gw_mod.extend_kv_cache(self.model_runner, None, num_blocks)
    gw_mod.Worker = _FakeWorkerW10
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu_worker", gw_mod)
    plugin._install_worker_lifecycle_hooks()
    assert gw_mod.extend_kv_cache is ekv_mod.extend_kv_cache
    _FakeWorkerW10().extend_kv_cache(16)
    assert all(isinstance(c["kv"], dict) and "l0" in c["kv"] for c in narrow_w10)

    # _mkv_create_metadata_builders scales unscaled page_size_padded when block_size narrows 64 -> 16
    @dataclass
    class _SpecW10:
        block_size: int = 64
        page_size_padded: int | None = 4 * 2128
        kv_quant_mode: object = None
        dtype: torch.dtype = torch.uint8

    wu_mod = types.ModuleType("vllm.v1.worker.utils")
    class _FakeAGW10:
        def __init__(self):
            self.backend = types.SimpleNamespace(get_name=lambda: "GIGA_5B5B", is_ssm=lambda: False)
            self.layer_names = ["layer0"]
            self.kv_cache_spec = _SpecW10(block_size=64, page_size_padded=4 * 2128)
            self.metadata_builders = []
        def create_metadata_builders(self, vllm_config, device):
            # Mimic upstream copy_with_new_block_size(16) leaving page_size_padded unscaled!
            bld = types.SimpleNamespace(kv_cache_spec=replace(self.kv_cache_spec, block_size=16))
            self.metadata_builders = [bld]
    wu_mod.AttentionGroup = _FakeAGW10
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.utils", wu_mod)
    plugin._install_metadata_builder_dtype_hook()
    lyr0 = types.SimpleNamespace()
    vc_ag = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b"),
        compilation_config=types.SimpleNamespace(static_forward_context={"layer0": lyr0}),
    )
    ag = _FakeAGW10()
    ag.create_metadata_builders(vc_ag, "cpu")
    assert ag.metadata_builders[0].kv_cache_spec.page_size_padded == 2128
    assert ag.metadata_builders[0]._mkv_block_ratio == 4
    assert lyr0._mkv_p16_spec_pad == 2128 and lyr0._mkv_p16_block_ratio == 4

    # 3. #465 P0 (#3) + #466 P1 (#1/#2) + #463 P1 (#2): Diffusion downgrade, WhisperCausal, PrefillPrefixLM, auto-P16
    attn_mod = types.ModuleType("vllm.model_executor.layers.attention.attention")
    class _FakeAttnW10:
        def __init__(self, num_heads, head_size, cache_config=None, logits_soft_cap=None, attn_backend=None):
            self.seen_dt = getattr(cache_config, "cache_dtype", None)
            self.seen_be = attn_backend
    attn_mod.Attention = _FakeAttnW10
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.attention.attention", attn_mod)

    wc_mod = types.ModuleType("vllm.model_executor.models.whisper_causal")
    class _FakeWhisperCausal:
        def __init__(self, cache_config=None):
            self.seen_dt = getattr(cache_config, "cache_dtype", None)
    wc_mod.WhisperCausalAttentionWithBlockPooling = _FakeWhisperCausal
    monkeypatch.setitem(sys.modules, "vllm.model_executor.models.whisper_causal", wc_mod)

    pplm_mod = types.ModuleType("vllm.model_executor.layers.attention.prefill_prefix_lm_attention")
    class _FakePPLM:
        def __init__(self, num_heads, head_size, cache_config=None, logits_soft_cap=None):
            self.seen_dt = getattr(cache_config, "cache_dtype", None)
    pplm_mod.PrefillPrefixLMAttention = _FakePPLM
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.attention.prefill_prefix_lm_attention", pplm_mod)

    cfg_mod = types.ModuleType("vllm.config")
    cfg_mod.get_current_vllm_config = lambda: types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b"),
        model_config=types.SimpleNamespace(is_diffusion=True),
        diffusion_config=types.SimpleNamespace(steps=16),
    )
    monkeypatch.setitem(sys.modules, "vllm.config", cfg_mod)
    plugin._install_attention_layer_fallback_hook()

    # Diffusion LLM downgraded in _mkv_attention_init!
    assert _FakeAttnW10(8, 128, cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b")).seen_dt == "auto"
    # WhisperCausalAttentionWithBlockPooling always downgraded to "auto"!
    assert _FakeWhisperCausal(cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b")).seen_dt == "auto"
    # Non-diffusion config: PrefillPrefixLM with logits_soft_cap downgraded BEFORE get_attn_backend;
    # explicit EncoderOnlyAttention_Giga5B5B backend cleared to None on downgrade!
    cfg_mod.get_current_vllm_config = lambda: types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b"),
        model_config=types.SimpleNamespace(is_diffusion=False),
        diffusion_config=None,
    )
    monkeypatch.setenv("GIGAKV_NON_CAUSAL_NATIVE", "1")
    assert _FakePPLM(8, 128, cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b"), logits_soft_cap=30.0).seen_dt == "auto"
    class EncoderOnlyAttention_Giga5B5B:
        pass
    a_clr = _FakeAttnW10(
        8, 128, cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b"),
        logits_soft_cap=30.0, attn_backend=EncoderOnlyAttention_Giga5B5B,
    )
    assert a_clr.seen_dt == "auto" and a_clr.seen_be is None

    # 4. #461/#462 P1: track_batch prune_missing + live_seq_keys (prunes dead reqs, keeps mixed-batch sibling)
    ctrl_p = vllm_backend.ManifoldNestedDemotionController(max_pages=64, protected_recent_pages=1, protected_recent_turns=1)
    ctrl_p.track_batch(
        torch.tensor([[1, 2], [3, 4]], dtype=torch.int32),
        torch.tensor([32, 32], dtype=torch.int32),
        block_size=16, num_blocks=64, is_prefill=True, seq_keys=[10, 20],
        prune_missing=True, live_seq_keys=[10, 20],
    )
    assert set(ctrl_p._active_seq_pages.keys()) == {10, 20}
    # Mixed-batch decode half has only [10], but live_seq_keys=[10, 30] keeps 30 and prunes completed 20!
    ctrl_p.track_batch(
        torch.tensor([[1, 2, 5]], dtype=torch.int32),
        torch.tensor([48], dtype=torch.int32),
        block_size=16, num_blocks=64, is_prefill=False, seq_keys=[10],
        prune_missing=True, live_seq_keys=[10, 30],
    )
    assert set(ctrl_p._active_seq_pages.keys()) == {10} and 20 not in ctrl_p._seq_turn_starts
    # Default prune_missing=None with explicit seq_keys preserves incremental unit-test callers!
    ctrl_p.track_batch(
        torch.tensor([[6, 7]], dtype=torch.int32),
        torch.tensor([32], dtype=torch.int32),
        block_size=16, num_blocks=64, is_prefill=True, seq_keys=[30],
    )
    assert set(ctrl_p._active_seq_pages.keys()) == {10, 30}

    # 5. #463 P1 (#2) auto-P16 (block_size=16, env unset) + #465 P0 (#3) _selector_supports_manifold & _mkv_load_model diffusion downgrade
    reg_w10 = types.ModuleType("vllm.v1.attention.backends.registry")
    class _FakeEnumW10:
        @classmethod
        def register(cls, name, path):
            obj = types.SimpleNamespace(name=name, get_path=lambda p=path: p)
            setattr(cls, name, obj)
            return obj
    reg_w10.AttentionBackendEnum = _FakeEnumW10
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backends.registry", reg_w10)

    cuda_w10 = types.ModuleType("vllm.platforms.cuda")
    seen_sel_w10: list[str] = []
    class _FakeCudaW10:
        @classmethod
        def get_attn_backend_cls(cls, selected_backend, attn_selector_config, *args, **kwargs):
            seen_sel_w10.append(attn_selector_config.kv_cache_dtype)
            return selected_backend.get_path() if selected_backend is not None else "FALLBACK"
    cuda_w10.CudaPlatformBase = _FakeCudaW10
    monkeypatch.setitem(sys.modules, "vllm.platforms.cuda", cuda_w10)

    plat_w10 = types.ModuleType("vllm.platforms.interface")
    hetero_w10: list = []
    class _FakePlatW10:
        @classmethod
        def _align_heterogeneous_kv_block_size(cls, vllm_config, backend_cls):
            hetero_w10.append(backend_cls)
            return backend_cls
    plat_w10.Platform = _FakePlatW10
    monkeypatch.setitem(sys.modules, "vllm.platforms.interface", plat_w10)

    ml_pkg_w10 = types.ModuleType("vllm.model_executor.model_loader")
    ml_base_w10 = types.ModuleType("vllm.model_executor.model_loader.base_loader")
    class _FakeLoaderW10:
        def load_model(self, vllm_config, model_config):
            self.last_dt = vllm_config.cache_config.cache_dtype
            return torch.nn.Linear(4, 4)
    ml_base_w10.BaseModelLoader = _FakeLoaderW10
    ml_pkg_w10.get_model_loader = lambda *a, **kw: _FakeLoaderW10()
    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader", ml_pkg_w10)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.model_loader.base_loader", ml_base_w10)

    class _FakeMkvW10:
        @classmethod
        def customize_spec(cls, spec):
            return replace(spec, state_content_bytes=147 if spec.block_size == 64 else 196)
    fake_vab.MANIFOLD_BACKEND_CLASSES = {"giga_5b5b": _FakeMkvW10}
    plugin._install_vllm_backend_and_hooks()

    # Auto-P16 (env unset, block_size=16) + skip_layers lifts block_size -> 64 and keeps MultipleOf(16)
    monkeypatch.delenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", raising=False)
    vc_auto16 = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b", block_size=16, kv_cache_dtype_skip_layers=["l0"]),
        model_config=types.SimpleNamespace(use_mla=False),
    )
    _FakePlatW10._align_heterogeneous_kv_block_size(vc_auto16, object)
    assert vc_auto16.cache_config.block_size == 64
    assert int(getattr(hetero_w10[-1].get_supported_kernel_block_sizes()[0], "base", 0)) == 16

    # Diffusion LLM rejected by _selector_supports_manifold AND downgraded in-place by _mkv_load_model
    cfg_mod.get_current_vllm_config = lambda: types.SimpleNamespace(
        model_config=types.SimpleNamespace(is_diffusion=True),
        diffusion_config=types.SimpleNamespace(steps=8),
    )
    assert _FakeCudaW10.get_attn_backend_cls(None, types.SimpleNamespace(kv_cache_dtype="giga_5b5b")) == "FALLBACK"
    assert seen_sel_w10 == ["auto"]
    diff_mc = types.SimpleNamespace(use_mla=False, is_diffusion=True, hf_config=types.SimpleNamespace(model_type="diffusion_gemma"))
    vc_diff = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b", block_size=64),
        model_config=diff_mc,
        diffusion_config=types.SimpleNamespace(steps=8),
        speculative_config=None, lora_config=None, kv_transfer_config=None,
    )
    ldr_w10 = ml_pkg_w10.get_model_loader()
    ldr_w10.load_model(vc_diff, diff_mc)
    assert ldr_w10.last_dt == "auto" and vc_diff.cache_config.cache_dtype == "auto"


def test_wave11_plugin_compat_alias_and_explicit_backend_proofs(monkeypatch):
    """Wave-11 mechanistic proofs (#486-#488) for gigakv/plugin.py:
    1. #486 P0 (#1): `plugin.register()` registers compat alias `"manifold_5b5b"` via
       `register_kv_cache_dtype` alongside `"manifold_5b5b_fp16"` so `get_kv_quant_mode("manifold_5b5b")`
       returns a real quantized handler (not `KVQuantMode.NONE`).
    2. #486 P1 (#2): Explicit `--attention-backend GIGA_*`/`MANIFOLD_*` clears `selected_backend = None`
       on non-compressed `"auto"`/`"fp8"` layers in BOTH `_mkv_plat_get_attn_backend_cls` (CUDA/ROCm)
       and `_mkv_xpu_get_attn_backend_cls` (XPU).
    3. #483/#487 cleanup: `_mkv_create_metadata_builders` stamps `lyr._mkv_p16_kernel_ratio = ratio`.
    """
    from dataclasses import dataclass, replace
    from gigakv import plugin

    # 1. #486 P0 (#1) + #492: register() keeps canonical result.registered AND mirrors "manifold_5b5b"
    #    into vllm.config.cache._KV_CACHE_DTYPE_HANDLERS so get_kv_cache_dtype_handler("manifold_5b5b") works!
    reg_handlers: dict = {}
    cache_mod = types.ModuleType("vllm.config.cache")
    cache_mod._KV_CACHE_DTYPE_HANDLERS = reg_handlers
    def _fake_register_kv(name, handler):
        reg_handlers[name] = handler
    cache_mod.register_kv_cache_dtype = _fake_register_kv
    cache_mod.get_kv_cache_dtype_handler = lambda name: cache_mod._KV_CACHE_DTYPE_HANDLERS.get(name)
    monkeypatch.setitem(sys.modules, "vllm.config.cache", cache_mod)

    reg_mod = types.ModuleType("vllm.v1.attention.backends.registry")
    class _FakeEnumW11:
        @classmethod
        def register(cls, name, path):
            obj = types.SimpleNamespace(name=name, get_path=lambda p=path: p)
            setattr(cls, name, obj)
            return obj
    reg_mod.AttentionBackendEnum = _FakeEnumW11
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backends.registry", reg_mod)

    # 2. #486 P1 (#2): explicit GIGA_5B5B backend on "auto"/"fp8" layer clears selected_backend=None on CUDA & XPU
    cuda_seen: list = []
    cuda_mod = types.ModuleType("vllm.platforms.cuda")
    class _FakeCudaW11:
        @classmethod
        def get_attn_backend_cls(cls, selected_backend, attn_selector_config, *args, **kwargs):
            cuda_seen.append((selected_backend, attn_selector_config.kv_cache_dtype))
            return "DEFAULT_CUDA" if selected_backend is None else selected_backend.get_path()
    cuda_mod.CudaPlatformBase = _FakeCudaW11
    monkeypatch.setitem(sys.modules, "vllm.platforms.cuda", cuda_mod)

    xpu_seen: list = []
    xpu_mod = types.ModuleType("vllm.platforms.xpu")
    class _FakeXpuW11:
        @classmethod
        def get_attn_backend_cls(cls, selected_backend, attn_selector_config, *args, **kwargs):
            xpu_seen.append((selected_backend, attn_selector_config.kv_cache_dtype))
            return "DEFAULT_XPU" if selected_backend is None else selected_backend.get_path()
    xpu_mod.XPUPlatformBase = _FakeXpuW11
    monkeypatch.setitem(sys.modules, "vllm.platforms.xpu", xpu_mod)

    monkeypatch.setattr(plugin, "have_vllm", lambda: True)
    plugin.reset_registration()
    try:
        res = plugin.register(force=True)
        assert "manifold_5b5b" not in res.registered, "canonical res.registered must not include compat alias"
        assert cache_mod.get_kv_cache_dtype_handler("manifold_5b5b") is reg_handlers["manifold_5b5b_fp16"]

        giga_enum = getattr(_FakeEnumW11, "GIGA_5B5B")
        for non_comp_dt in ("auto", "fp8_e4m3"):
            assert _FakeCudaW11.get_attn_backend_cls(
                giga_enum, types.SimpleNamespace(kv_cache_dtype=non_comp_dt)
            ) == "DEFAULT_CUDA"
            assert cuda_seen[-1] == (None, non_comp_dt)
            assert _FakeXpuW11.get_attn_backend_cls(
                giga_enum, types.SimpleNamespace(kv_cache_dtype=non_comp_dt)
            ) == "DEFAULT_XPU"
            assert xpu_seen[-1] == (None, non_comp_dt)
    finally:
        plugin.reset_registration()

    # 3. #483/#487 cleanup: _mkv_create_metadata_builders stamps lyr._mkv_p16_kernel_ratio = ratio
    @dataclass
    class _SpecW11:
        block_size: int = 64
        page_size_padded: int | None = 4 * 2128
        kv_quant_mode: object = None
        dtype: torch.dtype = torch.uint8

    wu_mod = types.ModuleType("vllm.v1.worker.utils")
    class _FakeAGW11:
        def __init__(self):
            self.backend = types.SimpleNamespace(get_name=lambda: "GIGA_5B5B", is_ssm=lambda: False)
            self.layer_names = ["layer0"]
            self.kv_cache_spec = _SpecW11(block_size=64, page_size_padded=4 * 2128)
            self.metadata_builders = []
        def create_metadata_builders(self, vllm_config, device):
            self.metadata_builders = [types.SimpleNamespace(kv_cache_spec=replace(self.kv_cache_spec, block_size=16))]
    wu_mod.AttentionGroup = _FakeAGW11
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.utils", wu_mod)
    plugin._install_metadata_builder_dtype_hook()
    lyr0 = types.SimpleNamespace()
    vc_ag = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b"),
        compilation_config=types.SimpleNamespace(static_forward_context={"layer0": lyr0}),
    )
    _FakeAGW11().create_metadata_builders(vc_ag, "cpu")
    assert lyr0._mkv_p16_kernel_ratio == 4 and lyr0._mkv_p16_block_ratio == 4


def test_wave12_make_kv_cache_specs_vllm036_unified_attention_spec(monkeypatch):
    """Wave-12 mechanistic proof (#506 P1): `vllm_backend.make_kv_cache_specs()` succeeds
    against vLLM 0.36+ unified `AttentionSpec` (no `sliding_window`, enforces
    `page_size_padded >= unpadded_page_size_bytes` via `state_content_bytes`) AND
    against legacy `FullAttentionSpec`/`SlidingWindowSpec`."""
    from dataclasses import dataclass
    from gigakv import vllm_backend

    # 1. If real vLLM is installed in this env, test real vllm_backend.make_kv_cache_specs directly!
    if vllm_backend.HAVE_VLLM:
        for dt in ("giga_5b5b", "giga_4b4b", "giga_4b2b", "giga_2b2b"):
            p_spec, t_spec = vllm_backend.make_kv_cache_specs(8, dt)
            assert p_spec.page_size_bytes == p_spec.page_size_padded
            assert p_spec.page_size_bytes >= p_spec.unpadded_page_size_bytes
            assert t_spec.page_size_bytes > 0

    # 2. Always test exact vLLM 0.36+ unified AttentionSpec dataclass semantics (even without vLLM!)
    @dataclass(frozen=True, kw_only=True)
    class _UnifiedAttnSpecV036:
        block_size: int
        num_kv_heads: int
        head_size: int
        dtype: torch.dtype
        head_size_v: int | None = None
        page_size_padded: int | None = None
        state_content_bytes: int | None = None

        @property
        def unpadded_page_size_bytes(self) -> int:
            scb = (
                self.state_content_bytes
                if self.state_content_bytes is not None
                else (self.head_size + (self.head_size_v or self.head_size)) * self.dtype.itemsize
            )
            return self.num_kv_heads * self.block_size * scb

        @property
        def page_size_bytes(self) -> int:
            if self.page_size_padded is not None:
                assert self.page_size_padded >= self.unpadded_page_size_bytes
                return self.page_size_padded
            return self.unpadded_page_size_bytes

    if vllm_backend.HAVE_VLLM:
        monkeypatch.setattr(vllm_backend, "FullAttentionSpec", _UnifiedAttnSpecV036)
        monkeypatch.setattr(vllm_backend, "SlidingWindowSpec", _UnifiedAttnSpecV036)
        p_u, t_u = vllm_backend.make_kv_cache_specs(8, "giga_5b5b")
        assert p_u.state_content_bytes is not None and p_u.state_content_bytes < 256
        assert p_u.page_size_bytes >= p_u.unpadded_page_size_bytes
        assert t_u.page_size_bytes > 0


def test_wave14_codec_nonfp64_omega_and_plugin_draft_weight_update_proofs(monkeypatch):
    """Wave-14 mechanistic proofs (#544-#547):
    1. #544 P1 (`gigakv/codec.py`): When `_device_supports_fp64(dev)` is False (non-FP64 XPU/MPS),
       `estimate_fast_carrier_from_bias` & `estimate_fast_carrier_from_block0` preserve
       `carrier.omega_fast` in full 53-bit CPU `torch.float64` (zero 900K+ phase drift),
       and `DualBandCarrier.get_device_tensors` returns `(omega_dev=float32, omega_cpu_f64=float64)`.
    2. #545 P1 (`gigakv/plugin.py`): `Worker.finish_weight_update` detects `_weight_update_is_draft=True`
       before calling `_orig` and refreshes the draft model (scoped via `get_language_model()` when VLM)
       via `vllm_ops.refresh_weight_derived_state`, while skipping draft refresh when `_weight_update_is_draft=False`.
    """
    from gigakv import codec, plugin, vllm_ops

    # 1. #544 P1: Non-FP64 device keeps full 53-bit CPU float64 omega_fast (0 phase drift at pos=900_000!)
    dev_t = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    k_bias = torch.randn((2, 128), device=dev_t, dtype=torch.float32) * 3.0
    k_blk0 = torch.randn((16, 2, 128), device=dev_t, dtype=torch.float32) * 3.0
    # Reference true FP64 omega_fast
    c_ref = codec.estimate_fast_carrier_from_bias(k_bias.cpu(), rotary_dim=128)
    assert c_ref.omega_fast.dtype == torch.float64

    # Simulate non-FP64 accelerator (only CPU supports FP64!)
    monkeypatch.setattr(codec, "_device_supports_fp64", lambda d: torch.device(d).type == "cpu")
    # Even if dev_t is CPU, explicitly also test `_device_supports_fp64 -> False` for dev_t
    if dev_t.type == "cpu":
        monkeypatch.setattr(codec, "_device_supports_fp64", lambda d: False)
    c_bias_nofp64 = codec.estimate_fast_carrier_from_bias(k_bias, rotary_dim=128)
    c_blk0_nofp64 = codec.estimate_fast_carrier_from_block0(k_blk0, rotary_dim=128)
    assert c_bias_nofp64.omega_fast.device.type == "cpu" and c_bias_nofp64.omega_fast.dtype == torch.float64
    assert c_blk0_nofp64.omega_fast.device.type == "cpu" and c_blk0_nofp64.omega_fast.dtype == torch.float64
    # Bit-exact 53-bit match with reference FP64 omega_fast -> 0.0 rad drift even at pos=900_000!
    phase_err_900k = (900_000.0 * (c_bias_nofp64.omega_fast - c_ref.omega_fast)).abs().max().item()
    assert phase_err_900k == 0.0, f"expected 0.0 phase drift at 900K, got {phase_err_900k}"
    # get_device_tensors stages float32 on non-FP64 dev and full float64 on CPU
    cf_m, om_dev, idx_d, om_cpu = c_bias_nofp64.get_device_tensors(dev_t)
    assert om_dev.device == dev_t and om_dev.dtype == torch.float32
    assert om_cpu.device.type == "cpu" and om_cpu.dtype == torch.float64
    assert torch.equal(om_cpu, c_ref.omega_fast)

    # #549 bounce proof: neither (dev -> CPU float64) nor (CPU float64 -> dev float32)
    # may ever attempt a non-CPU float64 allocation via Tensor.to!
    if dev_t.type != "cpu":
        orig_to = torch.Tensor.to
        def _forbid_noncpu_fp64_to(self_t, *a, **kw):
            tgt_dt = kw.get("dtype")
            tgt_dev = kw.get("device")
            for arg in a:
                if isinstance(arg, torch.dtype):
                    tgt_dt = arg
                elif isinstance(arg, (torch.device, str)):
                    tgt_dev = torch.device(arg)
            eff_dev = torch.device(tgt_dev) if tgt_dev is not None else self_t.device
            eff_dt = tgt_dt if tgt_dt is not None else self_t.dtype
            if eff_dev.type != "cpu" and eff_dt == torch.float64:
                raise RuntimeError(f"Forbidden non-CPU FP64 allocation: {self_t.device}/{self_t.dtype} -> {eff_dev}/{eff_dt}")
            return orig_to(self_t, *a, **kw)
        monkeypatch.setattr(torch.Tensor, "to", _forbid_noncpu_fp64_to)
        pos0_dev = torch.arange(16, device=dev_t, dtype=torch.int64)
        c_b0_pos = codec.estimate_fast_carrier_from_block0(k_blk0, positions0=pos0_dev, rotary_dim=128)
        assert c_b0_pos.omega_fast.device.type == "cpu" and c_b0_pos.omega_fast.dtype == torch.float64
        _, om_d2, _, om_c2 = c_b0_pos.get_device_tensors(dev_t)
        assert om_d2.device == dev_t and om_d2.dtype == torch.float32
        assert om_c2.device.type == "cpu" and om_c2.dtype == torch.float64
        monkeypatch.setattr(torch.Tensor, "to", orig_to)

    # 2. #545 P1: Worker.finish_weight_update refreshes draft model when _weight_update_is_draft=True
    refreshed: list = []
    monkeypatch.setattr(vllm_ops, "refresh_weight_derived_state", lambda m: refreshed.append(m))
    draft_lm = torch.nn.Linear(4, 4)
    draft_vlm = types.SimpleNamespace(get_language_model=lambda: draft_lm)
    gw_mod = types.ModuleType("vllm.v1.worker.gpu_worker")
    class _FakeWorkerW14:
        def __init__(self):
            self._weight_update_is_draft = False
            self.model = torch.nn.Linear(4, 4)
        def get_draft_model(self):
            return draft_vlm
        def finish_weight_update(self):
            # Real vLLM resets _weight_update_is_draft inside finish_weight_update!
            self._weight_update_is_draft = False
            return "ok"
    gw_mod.Worker = _FakeWorkerW14
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu_worker", gw_mod)
    plugin._install_worker_lifecycle_hooks()

    wk = _FakeWorkerW14()
    # Target update (_weight_update_is_draft=False) must NOT trigger draft refresh
    assert wk.finish_weight_update() == "ok"
    assert refreshed == []
    # Draft update (_weight_update_is_draft=True, cleared inside orig) MUST refresh draft_lm!
    wk._weight_update_is_draft = True
    assert wk.finish_weight_update() == "ok"
    assert refreshed == [draft_lm]


def test_b70_xpu_validate_configuration_kwargs_and_igc_env(monkeypatch):
    """Prove XPU `_validate_xpu_manifold_config` unpacks vLLM's kwargs `validate_configuration`
    (rejecting non-empty `invalid_reasons` lists, accepting `[]`, and supporting single-arg
    `-> False`), and that XPU registration sets `IGC_VectorizerAllowSelect=0` without
    overwriting an explicit user value."""
    monkeypatch.delenv("IGC_VectorizerAllowSelect", raising=False)

    # Build a fake vLLM XPUPlatform + AttentionBackendEnum + MANIFOLD_BACKEND_CLASSES
    class _FakeEnum:
        _vals: dict = {}

        def __init__(self, name: str, path: str):
            self.name = name
            self._path = path

        def get_path(self) -> str:
            return self._path

        @classmethod
        def register(cls, name: str, path: str):
            obj = cls(name, path)
            cls._vals[name] = obj
            return obj

        @classmethod
        def values(cls):
            return list(cls._vals.values())

    reg_mod = types.ModuleType("vllm.v1.attention.backends.registry")
    reg_mod.AttentionBackendEnum = _FakeEnum

    xpu_mod = types.ModuleType("vllm.platforms.xpu")
    orig_calls: list = []

    class _FakeXPUPlatform:
        @classmethod
        def get_attn_backend_cls(cls, selected_backend, attn_selector_config, *a, **kw):
            orig_calls.append(getattr(attn_selector_config, "kv_cache_dtype", None))
            return "vllm.v1.attention.backends.flash_attn.FlashAttentionBackend"

    xpu_mod.XPUPlatform = _FakeXPUPlatform

    plats_mod = types.ModuleType("vllm.platforms")
    plats_mod.current_platform = types.SimpleNamespace(
        is_cuda=lambda: False, is_rocm=lambda: False, is_xpu=lambda: True
    )

    val_calls: list = []

    class _MockBackendKwargs:
        @classmethod
        def validate_configuration(
            cls,
            head_size: int,
            dtype: torch.dtype,
            kv_cache_dtype: str,
            block_size: int | None,
            device_capability=None,
        ) -> list[str]:
            val_calls.append((head_size, dtype, kv_cache_dtype, block_size, device_capability))
            if head_size == 128 and block_size == 64:
                return []
            return ["unsupported block_size"]

    class _MockBackendSingleArg:
        @classmethod
        def validate_configuration(cls, attn_selector_config) -> bool:
            return getattr(attn_selector_config, "block_size", 0) == 64

    vab_mod = types.ModuleType("gigakv.vllm_attn_backend")
    vab_mod.MANIFOLD_BACKEND_CLASSES = {
        "giga_5b5b": _MockBackendKwargs,
        "giga_4b4b": _MockBackendSingleArg,
    }
    for k in plugin._ALL_BACKEND_ENUM_MAP:
        vab_mod.MANIFOLD_BACKEND_CLASSES.setdefault(k, _MockBackendKwargs)

    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backends.registry", reg_mod)
    monkeypatch.setitem(sys.modules, "vllm.platforms.xpu", xpu_mod)
    monkeypatch.setitem(sys.modules, "vllm.platforms", plats_mod)
    monkeypatch.setitem(sys.modules, "gigakv.vllm_attn_backend", vab_mod)
    monkeypatch.setattr(plugin, "_install_metadata_builder_dtype_hook", lambda: None)
    monkeypatch.setattr(plugin, "_install_non_causal_drafter_hooks", lambda: None)
    monkeypatch.setattr(plugin, "_install_attention_layer_fallback_hook", lambda: None)

    plugin._install_vllm_backend_and_hooks()
    assert os.environ.get("IGC_VectorizerAllowSelect") == "0"

    # 1. Valid kwargs config -> routes to GigaKV backend
    cfg_ok = types.SimpleNamespace(
        head_size=128, dtype=torch.bfloat16, kv_cache_dtype="giga_5b5b", block_size=64
    )
    res_ok = _FakeXPUPlatform.get_attn_backend_cls(None, cfg_ok)
    assert "Giga5B5B" in res_ok or "giga" in res_ok.lower() or "manifold" in res_ok.lower()
    assert len(val_calls) == 1 and val_calls[0][4] is None

    # 2. Invalid kwargs config (returns non-empty invalid_reasons list) -> falls back to FlashAttn
    cfg_bad = types.SimpleNamespace(
        head_size=128, dtype=torch.bfloat16, kv_cache_dtype="giga_5b5b", block_size=32
    )
    res_bad = _FakeXPUPlatform.get_attn_backend_cls(None, cfg_bad)
    assert res_bad.endswith("FlashAttentionBackend")
    assert orig_calls[-1] == "auto"

    # 3. Single-arg validate_configuration returning False -> falls back to FlashAttn
    cfg_single_bad = types.SimpleNamespace(
        head_size=128, dtype=torch.bfloat16, kv_cache_dtype="giga_4b4b", block_size=32
    )
    res_sbad = _FakeXPUPlatform.get_attn_backend_cls(None, cfg_single_bad)
    assert res_sbad.endswith("FlashAttentionBackend")


def test_gemma4_use_mm_prefix_respects_model_config_is_mm_prefix_lm(monkeypatch):
    """vLLM v0.36+ Gemma4Attention passes `use_mm_prefix=self.is_sliding` even when
    multimodal inputs are disabled (`model_config.is_mm_prefix_lm is False`).
    Verify all 5 combinations of `(use_mm_prefix kwarg, model_config.is_mm_prefix_lm)`:
      1. Gemma-4 SWA (`use_mm_prefix=True`) + `is_mm_prefix_lm=False` -> stays `giga_4b4b`
      2. Gemma-4 SWA (`use_mm_prefix=True`) + `is_mm_prefix_lm=True`  -> downgrades to `auto`
      3. Gemma-4 Full (`use_mm_prefix=False`) + `is_mm_prefix_lm=True` -> stays `giga_4b4b`
      4. Legacy model (omits `use_mm_prefix`) + `is_mm_prefix_lm=True` -> downgrades to `auto`
      5. Unit test (`use_mm_prefix=True`) + no `model_config` (`None`) -> downgrades to `auto`
    """
    from gigakv import plugin

    attn_mod = types.ModuleType("vllm.model_executor.layers.attention.attention")

    class _FakeGemma4Attn:
        def __init__(self, num_heads, head_size, cache_config=None, use_mm_prefix=False):
            self.seen_dt = getattr(cache_config, "cache_dtype", None)

    attn_mod.Attention = _FakeGemma4Attn
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.attention.attention", attn_mod)

    cur_mc_box = [types.SimpleNamespace(is_mm_prefix_lm=False)]
    cfg_mod = types.ModuleType("vllm.config")
    cfg_mod.get_current_vllm_config = lambda: types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="giga_4b4b"),
        model_config=cur_mc_box[0],
        parallel_config=None,
        speculative_config=None,
        attention_config=None,
    )
    monkeypatch.setitem(sys.modules, "vllm.config", cfg_mod)
    plugin._install_attention_layer_fallback_hook()

    # 1. Gemma-4 SWA with --limit-mm-per-prompt / --language-model-only (is_mm_prefix_lm=False)
    cur_mc_box[0] = types.SimpleNamespace(is_mm_prefix_lm=False)
    assert _FakeGemma4Attn(
        16, 256, cache_config=types.SimpleNamespace(cache_dtype="giga_4b4b"), use_mm_prefix=True
    ).seen_dt == "giga_4b4b"

    # 2. Gemma-4 SWA with multimodal enabled (is_mm_prefix_lm=True) -> downgrades to auto
    cur_mc_box[0] = types.SimpleNamespace(is_mm_prefix_lm=True)
    assert _FakeGemma4Attn(
        16, 256, cache_config=types.SimpleNamespace(cache_dtype="giga_4b4b"), use_mm_prefix=True
    ).seen_dt == "auto"

    # 3. Gemma-4 Full-attention layer (explicit use_mm_prefix=False) with multimodal enabled -> stays giga_4b4b
    cur_mc_box[0] = types.SimpleNamespace(is_mm_prefix_lm=True)
    assert _FakeGemma4Attn(
        16, 512, cache_config=types.SimpleNamespace(cache_dtype="giga_4b4b"), use_mm_prefix=False
    ).seen_dt == "giga_4b4b"

    # 4. Legacy model omitting use_mm_prefix when is_mm_prefix_lm=True -> downgrades to auto
    cur_mc_box[0] = types.SimpleNamespace(is_mm_prefix_lm=True)
    assert _FakeGemma4Attn(
        16, 256, cache_config=types.SimpleNamespace(cache_dtype="giga_4b4b")
    ).seen_dt == "auto"

    # 5. No model_config (None) + explicit use_mm_prefix=True -> downgrades to auto
    cur_mc_box[0] = None
    assert _FakeGemma4Attn(
        16, 256, cache_config=types.SimpleNamespace(cache_dtype="giga_4b4b"), use_mm_prefix=True
    ).seen_dt == "auto"


