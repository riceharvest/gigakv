"""Fast micro-scale adversarial test suite for GigaKV 0.5.x (<15s, T<=256, D=128).

Covers:
1. Primary `giga_*` presets (`giga_4b4b`, `giga_5b5b`, `giga_5b5b_fp16`, `giga_2b2b`)
   and 1:1 backward-compatible `manifold_*` aliases + `manifold_kv` compat shim.
2. DP-optimal `float8_e4m3fn` codebooks (`4b` unified, `5b` atomic `GIGAKV_5B_FP8_MMA=1`
   toggle) SQNR/KL verification, zero E4M3FN centroid rounding error, `/alpha` threshold
   preservation, and `rho_v <= 1.0` coherence-scale tightening.
3. FP8-MMA dispatch at `m_act=8` (fixes `G=8` single-token decode starvation), `5b`
   FP8-MMA gating, direct `out_dtype` emission on `ns == 1` (`absorbed_rv=True`), and
   `num_stages=3` on `sm >= 90`.
4. Adversarial `absorb_value_rotation_into_model()` tests: BF16/FP32 GQA logit parity,
   TP=2 / TP=4 / KV-replicated sharding (with & without `output_sizes`), zero corruption
   on mock FP8/INT8/AWQ/GPTQ/mixed-precision/weighted-`v_norm`/heterogeneous-`D` layers,
   and strict per-layer `_mkv_absorbed_rv` fallback.
5. `--profile enterprise` (`AUTO_DEMOTE=0`, `GIGAKV_AUTO_ABSORB_RV=1`), FULL CUDA graph
   support, and clean decoupling from `TurboQuantAttentionBackend` on vLLM V1.
"""
from __future__ import annotations

import importlib
import math
import sys
import types
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import gigakv
import manifold_kv
from gigakv import codec, layout, plugin, serve, vllm_ops


# ---------------------------------------------------------------------------
# 1. Primary `giga_*` presets & 1:1 `manifold_*` alias parity
# ---------------------------------------------------------------------------


def test_giga_primary_presets_and_manifold_alias_parity():
    assert gigakv.vllm_ops is manifold_kv.vllm_ops
    assert gigakv.plugin is manifold_kv.plugin
    assert gigakv.layout is manifold_kv.layout
    assert gigakv.codec is manifold_kv.codec
    assert layout.DEFAULT_PRESET == "giga_5b5b"
    assert serve.DEFAULT_DTYPE == "giga_5b5b"
    assert "pip install 'gigakv[vllm]'" in plugin.INSTALL_HINT

    pairs = [
        ("giga_4b4b", "manifold_4b4b", 140.0),
        ("giga_5b5b", "manifold_5b5b_fp16", 172.0),
        ("giga_5b5b_fp16", "manifold_5b5b_fp16", 172.0),
        ("giga_2b2b", "manifold_2b2b", 76.0),
    ]
    for giga_name, mkv_name, expected_bht in pairs:
        assert giga_name in layout.PRESETS
        assert mkv_name in layout.PRESETS
        assert giga_name in vllm_ops.MANIFOLD_PRESETS
        assert mkv_name in vllm_ops.MANIFOLD_PRESETS
        assert giga_name in plugin.supported_dtypes()
        assert mkv_name in plugin.supported_dtypes()
        assert giga_name in plugin._ALL_BACKEND_ENUM_MAP
        assert mkv_name in plugin._ALL_BACKEND_ENUM_MAP

        g_cfg = layout.get_preset(giga_name)
        m_cfg = layout.get_preset(mkv_name)
        assert g_cfg.bytes_per_head_per_token == expected_bht
        assert m_cfg.bytes_per_head_per_token == expected_bht
        assert g_cfg.k_bits == m_cfg.k_bits
        assert g_cfg.v_bits == m_cfg.v_bits
        assert vllm_ops.slot_size(128, giga_name) == vllm_ops.slot_size(128, mkv_name)

    # Alias normalization
    assert plugin.normalize_dtype("GKV-4b4b") == "giga_4b4b"
    assert plugin.normalize_dtype("gigakv_5b5b") == "giga_5b5b"
    assert plugin.normalize_dtype("giga-2b2b") == "giga_2b2b"
    assert plugin.normalize_dtype("MKV-4b4b") == "manifold_4b4b"
    assert plugin.normalize_dtype("manifold_5b5b") == "manifold_5b5b_fp16"
    assert plugin.is_giga_dtype("giga_4b4b") is True
    assert plugin.is_giga_dtype("manifold_4b4b") is True
    assert vllm_ops.get_manifold_preset("giga-5b5b").k_bits == 5
    assert vllm_ops.get_manifold_preset("manifold_5b5b").v_bits == 5


# ---------------------------------------------------------------------------
# 2. DP-optimal E4M3FN codebooks (4b unified + 5b atomic toggle) & coherence c*
# ---------------------------------------------------------------------------


def _quantize_eval_sqnr(
    x: torch.Tensor, cb: torch.Tensor, thr: torch.Tensor, *, fp8_decode: bool
) -> float:
    rms = (x.square().mean(dim=-1, keepdim=True) + 1e-12).sqrt()
    codes = torch.bucketize((x / rms).contiguous(), thr)
    cb_dec = cb.to(torch.float8_e4m3fn).float() if fp8_decode else cb.float()
    q_z = cb_dec[codes]
    # Exact projection scale s_t* = ||x||^2 / <x, q_z>
    x_sq = x.square().sum(dim=-1, keepdim=True)
    dot = (x * q_z).sum(dim=-1, keepdim=True)
    sc = torch.where(dot.abs() > 1e-12, x_sq / dot.clamp_min(1e-12), torch.zeros_like(dot))
    x_hat = q_z * sc
    mse = (x - x_hat).square().mean().item()
    sig = x.square().mean().item()
    return 10.0 * math.log10(sig / max(mse, 1e-18))


def test_dp_e4m3fn_4b_codebook_exact_and_beats_naive_e4m3():
    cb4, thr4 = vllm_ops.get_lloyd_max_codebook(4, "cpu")
    assert cb4.shape == (16,)
    assert thr4.shape == (15,)
    # Every 4-bit centroid must be BIT-EXACT in float8_e4m3fn (0.0 rounding error)
    cb4_rt = cb4.to(torch.float8_e4m3fn).float()
    assert torch.equal(cb4, cb4_rt), f"non-exact E4M3FN 4b centroid: {cb4 - cb4_rt}"
    # Thresholds must preserve /alpha_4 = 1.0915
    expected_thr = (0.5 * (cb4[:-1] + cb4[1:])) / 1.0915
    assert torch.allclose(thr4, expected_thr, atol=1e-6)
    assert torch.allclose(cb4, torch.tensor(codec.DP_E4M3_CENTROIDS[4]))

    # Compare SQNR under FP8 decode vs naive Max-1960 4-bit codebook
    naive_cb4, naive_thr4 = codec.lloyd_max_codebook(4)
    g = torch.Generator().manual_seed(42)
    T, D = 256, 128
    R = vllm_ops.build_rht_matrix(D, "cpu")

    # (a) Standard Gaussian
    x_gauss = torch.randn((T, D), generator=g) @ R
    sqnr_dp = _quantize_eval_sqnr(x_gauss, cb4, thr4, fp8_decode=True)
    sqnr_naive = _quantize_eval_sqnr(x_gauss, naive_cb4, naive_thr4, fp8_decode=True)
    assert sqnr_dp > sqnr_naive + 0.10, f"DP4 ({sqnr_dp:.3f} dB) must beat naive ({sqnr_naive:.3f} dB)"

    # (b) Heavy-tailed Student-t (df=2.5) after rotation
    z_t = torch.randn((T, D), generator=g)
    chi2 = torch.randn((T, D, 3), generator=g).square().sum(dim=-1) / 3.0
    x_heavy = (z_t / chi2.clamp_min(0.1).sqrt()) @ R
    sqnr_dp_h = _quantize_eval_sqnr(x_heavy, cb4, thr4, fp8_decode=True)
    sqnr_naive_h = _quantize_eval_sqnr(x_heavy, naive_cb4, naive_thr4, fp8_decode=True)
    assert sqnr_dp_h > sqnr_naive_h, f"DP4 heavy-tail ({sqnr_dp_h:.3f}) vs naive ({sqnr_naive_h:.3f})"


def test_dp_e4m3fn_5b_atomic_toggle_and_cache_isolation(monkeypatch):
    # Default GIGAKV_5B_FP8_MMA=0: continuous Max-1960 5-bit codebook
    monkeypatch.delenv("GIGAKV_5B_FP8_MMA", raising=False)
    cb5_cont, thr5_cont = vllm_ops.get_lloyd_max_codebook(5, "cpu")
    pos5_cont, posthr5_cont = vllm_ops.get_lloyd_max_5b_pos("cpu")
    assert math.isclose(float(pos5_cont[0].item()), 0.0658897, rel_tol=1e-5)
    assert torch.allclose(posthr5_cont, thr5_cont[16:], atol=1e-7)

    # Toggle GIGAKV_5B_FP8_MMA=1: atomic switch of encode + decode to DP5 E4M3FN
    monkeypatch.setenv("GIGAKV_5B_FP8_MMA", "1")
    cb5_dp, thr5_dp = vllm_ops.get_lloyd_max_codebook(5, "cpu")
    pos5_dp, posthr5_dp = vllm_ops.get_lloyd_max_5b_pos("cpu")
    unpack5_dp = vllm_ops._get_unpack_cb_f32(5, torch.device("cpu"))
    cb5_fp8 = vllm_ops._get_cb_fp8(5, torch.device("cpu"))

    assert torch.equal(cb5_dp, cb5_dp.to(torch.float8_e4m3fn).float())
    assert torch.equal(unpack5_dp, cb5_fp8.float())
    assert math.isclose(float(pos5_dp[0].item()), 0.0859375, rel_tol=1e-6)
    expected_pos_thr = (0.5 * (pos5_dp[:-1] + pos5_dp[1:])) / 1.3930
    assert torch.allclose(posthr5_dp, expected_pos_thr, atol=1e-6)
    assert torch.allclose(posthr5_dp, thr5_dp[16:], atol=1e-7)

    # Verify DP5 strictly beats naive E4M3FN-rounded 5b codebook
    g = torch.Generator().manual_seed(7)
    x = torch.randn((256, 128), generator=g)
    sqnr_dp5 = _quantize_eval_sqnr(x, cb5_dp, thr5_dp, fp8_decode=True)
    sqnr_naive5 = _quantize_eval_sqnr(x, cb5_cont, thr5_cont, fp8_decode=True)
    assert sqnr_dp5 > sqnr_naive5 + 0.50, f"DP5 ({sqnr_dp5:.3f} dB) vs naive ({sqnr_naive5:.3f} dB)"

    # Toggle back to 0: no stale cache bleed
    monkeypatch.setenv("GIGAKV_5B_FP8_MMA", "0")
    pos5_back, _ = vllm_ops.get_lloyd_max_5b_pos("cpu")
    assert math.isclose(float(pos5_back[0].item()), 0.0658897, rel_tol=1e-5)


def test_value_coherence_scale_rho_v_le_1_and_degenerates():
    # Zero-mean sub-block => rho_v == 0 <= 1.0 => c_star MUST be exact 1.0
    g = torch.Generator().manual_seed(11)
    y = torch.randn((64, 4, 128), generator=g)
    y = y - y.mean(dim=0, keepdim=True)  # exact zero block sum -> rho_v = 0
    y_hat = 0.98 * y + 0.05 * torch.randn((64, 4, 128), generator=g)

    c_ops = vllm_ops.compute_online_v_coherence_scale(y, y_hat)
    c_codec = codec.compute_online_value_coherence_scale(y, y_hat)
    assert torch.equal(c_ops, torch.ones_like(c_ops))
    assert torch.equal(c_codec, torch.ones_like(c_codec))

    # Coherent block (strong common direction => rho_v >> 1) => c_star > 1.0
    common = torch.randn((1, 4, 128), generator=g)
    y_coh = common.expand(64, 4, 128) + 0.1 * torch.randn((64, 4, 128), generator=g)
    yh_coh = 0.85 * y_coh + 0.1 * torch.randn((64, 4, 128), generator=g)
    c_ops_coh = vllm_ops.compute_online_v_coherence_scale(y_coh, yh_coh)
    c_codec_coh = codec.compute_online_value_coherence_scale(y_coh, yh_coh)
    assert (c_ops_coh > 1.0).all()
    assert torch.allclose(c_ops_coh, c_codec_coh, atol=1e-3)

    # Degenerates: all-zero and tiny 1e-6 vectors stay finite and exact 1.0
    for scale in (0.0, 1e-6):
        yd = torch.full((64, 2, 128), scale)
        cd = vllm_ops.compute_online_v_coherence_scale(yd, yd)
        assert torch.isfinite(cd).all()
        assert torch.equal(cd, torch.ones_like(cd))


# ---------------------------------------------------------------------------
# 3. FP8-MMA m_act=8 dispatch, 5b gate, direct out_dtype, num_stages=3
# ---------------------------------------------------------------------------


def test_fp8_mma_dispatch_m_act_8_and_5b_gate(monkeypatch):
    monkeypatch.delenv("GIGAKV_5B_FP8_MMA", raising=False)
    monkeypatch.delenv("GIGAKV_DISABLE_FP8_MMA", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_DISABLE_FP8_MMA", raising=False)
    monkeypatch.delenv("GIGAKV_FP8_MMA", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_FP8_MMA", raising=False)

    dev = torch.device("cpu")
    p4 = vllm_ops.get_manifold_preset("giga_4b4b")
    p2 = vllm_ops.get_manifold_preset("giga_2b2b")
    p5 = vllm_ops.get_manifold_preset("giga_5b5b")

    # Restored m_act >= 32 auto-dispatch gate (#131 A1 + #132):
    # - Single-token decode (m_act=1..8) stays on fast IS_SYM_FAST FP16-MMA by default!
    assert vllm_ops._should_use_fp8_mma(p4, dev, tile_t=64, m_act=8, supports_fp8_hw=True) is False
    assert vllm_ops._should_use_fp8_mma(p4, dev, tile_t=32, m_act=1, supports_fp8_hw=True) is False
    assert vllm_ops._should_use_fp8_mma(p2, dev, tile_t=64, m_act=8, supports_fp8_hw=True) is False
    # - High-G / multi-token verify (m_act >= 32) auto-enables FP8-MMA on sm >= 89!
    assert vllm_ops._should_use_fp8_mma(p4, dev, tile_t=64, m_act=32, supports_fp8_hw=True) is True
    assert vllm_ops._should_use_fp8_mma(p2, dev, tile_t=64, m_act=32, supports_fp8_hw=True) is True
    # - Explicit opt-in via GIGAKV_FP8_MMA=1 enables FP8-MMA at any m_act
    monkeypatch.setenv("GIGAKV_FP8_MMA", "1")
    assert vllm_ops._should_use_fp8_mma(p4, dev, tile_t=64, m_act=8, supports_fp8_hw=True) is True
    assert vllm_ops._should_use_fp8_mma(p2, dev, tile_t=64, m_act=8, supports_fp8_hw=True) is True
    # - Hard disable via GIGAKV_DISABLE_FP8_MMA=1 overrides even m_act=32 + GIGAKV_FP8_MMA=1
    monkeypatch.setenv("GIGAKV_DISABLE_FP8_MMA", "1")
    assert vllm_ops._should_use_fp8_mma(p4, dev, tile_t=64, m_act=32, supports_fp8_hw=True) is False
    monkeypatch.delenv("GIGAKV_DISABLE_FP8_MMA", raising=False)
    monkeypatch.delenv("GIGAKV_FP8_MMA", raising=False)

    # Tile < 32 or sm < 89 -> False
    assert vllm_ops._should_use_fp8_mma(p4, dev, tile_t=16, m_act=32, supports_fp8_hw=True) is False
    assert vllm_ops._should_use_fp8_mma(p4, dev, tile_t=64, m_act=32, supports_fp8_hw=False) is False

    # 5b5b stays on tuned FP16-MMA by default (untouched!), enables on GIGAKV_5B_FP8_MMA=1
    assert vllm_ops._should_use_fp8_mma(p5, dev, tile_t=64, m_act=8, supports_fp8_hw=True) is False
    assert vllm_ops._should_use_fp8_mma(p5, dev, tile_t=64, m_act=32, supports_fp8_hw=True) is False
    monkeypatch.setenv("GIGAKV_5B_FP8_MMA", "1")
    assert vllm_ops._should_use_fp8_mma(p5, dev, tile_t=64, m_act=8, supports_fp8_hw=True) is True


def test_splitk_direct_out_dtype_and_sm90_num_stages(monkeypatch):
    """Verify `_launch_splitk` allocates direct `out_dtype` on `ns==1, absorbed_rv=True`
    and applies the unified num_stages rule:
    - FP16-MMA on sm_90/sm_100 (>=160 KiB optin SMEM) -> num_stages=3
    - FP16-MMA on sm_120 (100 KiB optin SMEM) -> num_stages omitted (no SMEM bloat)
    - FP8-MMA (any GPU, even sm_90) -> num_stages=2 (0 spills, 3 CTA/SM)."""
    captured: dict[str, object] = {}

    class _FakeKernel:
        def __getitem__(self, grid):
            captured["grid"] = grid

            def _call(*args, **kwargs):
                # arg index 15 is mid_o
                captured["mid_o"] = args[15]
                captured["kwargs"] = kwargs
                args[15].zero_()

            return _call

    monkeypatch.setattr(vllm_ops, "_manifold_paged_decode_splitk_kernel", _FakeKernel())
    monkeypatch.setattr(vllm_ops, "_manifold_paged_decode_fp8mma_kernel", _FakeKernel())
    monkeypatch.setattr(vllm_ops, "_supports_fp8_mma", lambda dev: False)
    monkeypatch.setattr(vllm_ops, "_get_sm_major", lambda dev: 9)
    monkeypatch.setattr(vllm_ops, "_get_smem_optin_bytes", lambda dev: 232448)

    B, q_len, Hq, Hk, D = 1, 1, 8, 2, 128
    block_size = 64
    preset = vllm_ops.get_manifold_preset("giga_4b4b")
    ss = vllm_ops.slot_size(D, preset, block_size)
    kv_cache = torch.zeros((2, block_size, Hk, ss), dtype=torch.uint8)
    q_rot = torch.randn((B, q_len, Hq, D), dtype=torch.bfloat16)
    bt = torch.zeros((B, 2), dtype=torch.int32)
    sl = torch.tensor([64], dtype=torch.int32)
    R = vllm_ops.build_rht_matrix(D, "cpu")

    # Case A: sm_90 (228 KiB SMEM), ns=1, absorbed_rv=True, sinks=None -> direct bfloat16 + num_stages=3
    out = vllm_ops._launch_splitk(
        q_rot,
        kv_cache,
        bt,
        sl,
        R,
        preset,
        scale=1.0 / math.sqrt(D),
        sw=0,
        sinks=None,
        num_splits=1,
        max_seq_len=64,
        out_dtype=torch.bfloat16,
        absorbed_rv=True,
    )
    assert out.dtype == torch.bfloat16
    assert captured["mid_o"].dtype == torch.bfloat16
    assert captured["kwargs"]["num_stages"] == 3
    assert captured["kwargs"]["WRITE_LSE"] is False

    # Case B: ns=1, absorbed_rv=False -> stays FP32 mid_o for R_v^T matmul precision
    out_unabs = vllm_ops._launch_splitk(
        q_rot,
        kv_cache,
        bt,
        sl,
        R,
        preset,
        scale=1.0 / math.sqrt(D),
        sw=0,
        sinks=None,
        num_splits=1,
        max_seq_len=64,
        out_dtype=torch.bfloat16,
        absorbed_rv=False,
    )
    assert out_unabs.dtype == torch.bfloat16
    assert captured["mid_o"].dtype == torch.float32

    # Case C: sm_120 (100 KiB SMEM, major=12) FP16-MMA D=128 -> MUST NOT force num_stages=3!
    monkeypatch.setattr(vllm_ops, "_get_sm_major", lambda dev: 12)
    monkeypatch.setattr(vllm_ops, "_get_smem_optin_bytes", lambda dev: 101376)
    vllm_ops._launch_splitk(
        q_rot, kv_cache, bt, sl, R, preset,
        scale=1.0 / math.sqrt(D), sw=0, sinks=None,
        num_splits=1, max_seq_len=64, out_dtype=torch.bfloat16, absorbed_rv=True,
    )
    assert "num_stages" not in captured["kwargs"]

    # Case D: FP8-MMA (even on sm_90 228 KiB SMEM) -> ALWAYS num_stages=2!
    monkeypatch.setattr(vllm_ops, "_get_sm_major", lambda dev: 9)
    monkeypatch.setattr(vllm_ops, "_get_smem_optin_bytes", lambda dev: 232448)
    monkeypatch.setattr(vllm_ops, "_supports_fp8_mma", lambda dev: True)
    monkeypatch.setenv("GIGAKV_FP8_MMA", "1")
    vllm_ops._launch_splitk(
        q_rot, kv_cache, bt, sl, R, preset,
        scale=1.0 / math.sqrt(D), sw=0, sinks=None,
        num_splits=1, max_seq_len=64, out_dtype=torch.bfloat16, absorbed_rv=True,
    )
    assert captured["kwargs"]["num_stages"] == 2


@pytest.mark.parametrize("dtype_name", ["giga_4b4b", "giga_5b5b", "giga_2b2b", "manifold_4b4b"])
def test_end_to_end_micro_store_and_decode_parity(dtype_name, monkeypatch):
    """Micro-scale (T=128, D=128) store + decode attention parity on GPU (if available) or CPU."""
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    B, T, Hq, Hk, D = 1, 128, 8, 2, 128
    block_size = 64
    preset = vllm_ops.get_manifold_preset(dtype_name)
    ss = vllm_ops.slot_size(D, preset, block_size)

    g = torch.Generator(device="cpu").manual_seed(123)
    k = torch.randn((T, Hk, D), generator=g, dtype=torch.bfloat16).to(dev)
    v = torch.randn((T, Hk, D), generator=g, dtype=torch.bfloat16).to(dev)
    q = torch.randn((B, Hq, D), generator=g, dtype=torch.bfloat16).to(dev)
    R = vllm_ops.build_rht_matrix(D, dev)

    kv_cache = torch.zeros((4, block_size, Hk, ss), device=dev, dtype=torch.uint8)
    slot_mapping = torch.arange(T, device=dev, dtype=torch.int64)
    vllm_ops.manifold_store(k, v, kv_cache, slot_mapping, R, preset)

    bt = torch.tensor([[0, 1]], device=dev, dtype=torch.int32)
    sl = torch.tensor([T], device=dev, dtype=torch.int32)
    scale = 1.0 / math.sqrt(D)

    # Compare ns=1 direct out_dtype (absorbed_rv=True) vs ns=4 unabsorbed
    out_ns1_rot = vllm_ops.manifold_paged_decode_attention(
        q, kv_cache, bt, sl, R, preset, scale, num_splits=1, absorbed_rv=True
    )
    out_ns4 = vllm_ops.manifold_paged_decode_attention(
        q, kv_cache, bt, sl, R, preset, scale, num_splits=4, absorbed_rv=False
    )
    assert out_ns1_rot.dtype == torch.bfloat16
    assert torch.isfinite(out_ns1_rot).all() and torch.isfinite(out_ns4).all()
    out_ns1 = torch.matmul(out_ns1_rot.float(), R.T).to(torch.bfloat16)
    rel_split_err = (out_ns1.float() - out_ns4.float()).norm() / out_ns4.float().norm().clamp_min(1e-6)
    assert rel_split_err < 1.5e-2, f"ns=1 direct out_dtype vs ns=4 mismatch: {rel_split_err:.4e}"

    # Compare against exact BF16 attention
    k_rep = k.float().repeat_interleave(Hq // Hk, dim=1)  # (T, Hq, D)
    v_rep = v.float().repeat_interleave(Hq // Hk, dim=1)
    scores = torch.einsum("bhd,thd->bht", q.float(), k_rep) * scale
    ref = torch.einsum("bht,thd->bhd", scores.softmax(dim=-1), v_rep)
    cos = F.cosine_similarity(out_ns4.float().reshape(-1), ref.reshape(-1), dim=0).item()
    min_cos = 0.90 if preset.k_bits == 2 else 0.985
    assert cos > min_cos, f"{dtype_name} cosine {cos:.4f} < {min_cos}"

    # Degenerate all-zero and tiny (1e-6) KV store + decode must stay finite
    for mag in (0.0, 1e-6):
        kv_deg = torch.zeros((2, block_size, Hk, ss), device=dev, dtype=torch.uint8)
        kd = torch.full((64, Hk, D), mag, device=dev, dtype=torch.bfloat16)
        vd = torch.full((64, Hk, D), mag, device=dev, dtype=torch.bfloat16)
        vllm_ops.manifold_store(
            kd, vd, kv_deg, torch.arange(64, device=dev, dtype=torch.int64), R, preset
        )
        out_deg = vllm_ops.manifold_paged_decode_attention(
            q,
            kv_deg,
            torch.tensor([[0]], device=dev, dtype=torch.int32),
            torch.tensor([64], device=dev, dtype=torch.int32),
            R,
            preset,
            scale,
            num_splits=1,
            absorbed_rv=True,
        )
        assert torch.isfinite(out_deg).all()


# ---------------------------------------------------------------------------
# 4. Adversarial `absorb_value_rotation_into_model()` tests (BF16/FP32/TP/Quant)
# ---------------------------------------------------------------------------


class UnquantizedLinearMethod:
    pass


class Fp8LinearMethod:
    pass


class W8A8Int8LinearMethod:
    pass


class AWQMarlinLinearMethod:
    pass


class GPTQLinearMethod:
    pass


class _MockGQAAttnLayer(nn.Module):
    def __init__(
        self,
        hidden: int,
        hq_local: int,
        hk_local: int,
        D: int,
        *,
        fused_qkv: bool = True,
        with_output_sizes: bool = True,
        with_bias: bool = True,
        dtype: torch.dtype = torch.float32,
        seed: int = 0,
    ):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.head_dim = D
        self.hq_local = hq_local
        self.hk_local = hk_local
        self.attn = SimpleNamespace(
            head_size=D,
            num_heads=hq_local,
            num_kv_heads=hk_local,
            kv_cache_dtype="giga_4b4b",
        )
        if fused_qkv:
            self.qkv_proj = nn.Linear(hidden, (hq_local + 2 * hk_local) * D, bias=with_bias, dtype=dtype)
            self.qkv_proj.quant_method = UnquantizedLinearMethod()
            if with_output_sizes:
                self.qkv_proj.output_sizes = [hq_local * D, hk_local * D, hk_local * D]
            with torch.no_grad():
                self.qkv_proj.weight.copy_(torch.randn(self.qkv_proj.weight.shape, generator=g).to(dtype) * 0.05)
                if with_bias:
                    self.qkv_proj.bias.copy_(torch.randn(self.qkv_proj.bias.shape, generator=g).to(dtype) * 0.05)
        else:
            self.q_proj = nn.Linear(hidden, hq_local * D, bias=with_bias, dtype=dtype)
            self.k_proj = nn.Linear(hidden, hk_local * D, bias=with_bias, dtype=dtype)
            self.v_proj = nn.Linear(hidden, hk_local * D, bias=with_bias, dtype=dtype)
            self.v_proj.quant_method = UnquantizedLinearMethod()
            for p in (self.q_proj, self.k_proj, self.v_proj):
                with torch.no_grad():
                    p.weight.copy_(torch.randn(p.weight.shape, generator=g).to(dtype) * 0.05)
                    if with_bias:
                        p.bias.copy_(torch.randn(p.bias.shape, generator=g).to(dtype) * 0.05)
        self.o_proj = nn.Linear(hq_local * D, hidden, bias=with_bias, dtype=dtype)
        self.o_proj.quant_method = UnquantizedLinearMethod()
        with torch.no_grad():
            self.o_proj.weight.copy_(torch.randn(self.o_proj.weight.shape, generator=g).to(dtype) * 0.05)
            if with_bias:
                self.o_proj.bias.copy_(torch.randn(self.o_proj.bias.shape, generator=g).to(dtype) * 0.05)

    def run_attention(self, x: torch.Tensor, R: torch.Tensor, *, absorbed: bool) -> torch.Tensor:
        T = x.shape[0]
        D = self.head_dim
        if hasattr(self, "qkv_proj"):
            qkv = self.qkv_proj(x)
            q_sz, k_sz, v_sz = self.hq_local * D, self.hk_local * D, self.hk_local * D
            q, k, v = qkv.split([q_sz, k_sz, v_sz], dim=-1)
        else:
            q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        q = q.view(T, self.hq_local, D)
        k = k.view(T, self.hk_local, D)
        v = v.view(T, self.hk_local, D)
        R_dt = R.to(dtype=x.dtype)
        v_rot = v if absorbed else torch.matmul(v, R_dt)
        k_rep = k.repeat_interleave(self.hq_local // self.hk_local, dim=1)
        v_rep = v_rot.repeat_interleave(self.hq_local // self.hk_local, dim=1)
        scores = torch.einsum("qhd,khd->hqk", q.float(), k_rep.float()) / math.sqrt(D)
        p = scores.softmax(dim=-1)
        o_rot = torch.einsum("hqk,khd->qhd", p, v_rep.float()).to(x.dtype)
        o_in = o_rot if absorbed else torch.matmul(o_rot, R_dt.T)
        return self.o_proj(o_in.reshape(T, self.hq_local * D))


@pytest.mark.parametrize("tp_size,hq_g,hk_g", [(1, 8, 2), (2, 32, 8), (4, 32, 8), (4, 8, 2)])
@pytest.mark.parametrize("fused_qkv,with_output_sizes", [(True, True), (True, False), (False, False)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_absorb_rv_gqa_and_tp_logit_equivalence(tp_size, hq_g, hk_g, fused_qkv, with_output_sizes, dtype):
    """Verify exact R_v absorption across GQA, TP=1/2/4, KV-replicated TP>Hk, fused & unfused."""
    D = 128
    hidden = 256
    hq_loc = hq_g // tp_size
    hk_loc = max(1, hk_g // tp_size)  # covers KV-replicated TP=4, hk_g=2 -> hk_loc=1

    layer = _MockGQAAttnLayer(
        hidden,
        hq_loc,
        hk_loc,
        D,
        fused_qkv=fused_qkv,
        with_output_sizes=with_output_sizes,
        with_bias=True,
        dtype=dtype,
        seed=tp_size * 100 + hq_loc,
    )
    model = nn.Module()
    model.config = SimpleNamespace(
        head_dim=D,
        hidden_size=hq_g * D,
        num_attention_heads=hq_g,
        num_key_value_heads=hk_g,
    )
    model.layer0 = layer

    R = vllm_ops.build_rht_matrix(D, "cpu")
    x = torch.randn((16, hidden), dtype=dtype)
    ref_out = layer.run_attention(x, R, absorbed=False)
    qk_before = (
        layer.qkv_proj.weight[: (hq_loc + hk_loc) * D].clone()
        if fused_qkv
        else None
    )

    n = vllm_ops.absorb_value_rotation_into_model(model, rotation_matrix=R)
    assert n == 1
    assert getattr(layer, "_mkv_absorbed_rv", False) is True
    assert getattr(layer.attn, "_mkv_absorbed_rv", False) is True
    assert getattr(model, "absorbed_manifold_rv", False) is True

    # Q and K slices in fused qkv_proj must be BIT-IDENTICAL (zero corruption)
    if qk_before is not None:
        assert torch.equal(layer.qkv_proj.weight[: (hq_loc + hk_loc) * D], qk_before)

    abs_out = layer.run_attention(x, R, absorbed=True)
    max_diff = (abs_out.float() - ref_out.float()).abs().max().item()
    rel_l2 = (abs_out.float() - ref_out.float()).norm().item() / ref_out.float().norm().clamp_min(1e-6).item()
    if dtype == torch.float32:
        assert max_diff < 1e-4 and rel_l2 < 1e-5
    else:
        assert rel_l2 < 2e-2

    # Idempotency: second call absorbs 0 and leaves weights bit-identical
    wo_snap = layer.o_proj.weight.clone()
    assert vllm_ops.absorb_value_rotation_into_model(model, rotation_matrix=R) == 0
    assert torch.equal(layer.o_proj.weight, wo_snap)


def test_absorb_rv_rejects_quantized_mixed_vnorm_ambiguous_tp(monkeypatch):
    """Adversarial guard check: FP8, INT8, AWQ, GPTQ, mixed-precision, v_norm, ambiguous TP, hetero D."""
    D, hidden = 128, 256
    R = vllm_ops.build_rht_matrix(D, "cpu")

    # 1. Mock FP8 layer
    fp8_mod = _MockGQAAttnLayer(hidden, 4, 2, D, dtype=torch.bfloat16)
    fp8_mod.qkv_proj.weight = nn.Parameter(
        torch.zeros_like(fp8_mod.qkv_proj.weight, dtype=torch.float8_e4m3fn), requires_grad=False
    )
    fp8_mod.qkv_proj.weight_scale = nn.Parameter(torch.ones(1), requires_grad=False)
    fp8_mod.qkv_proj.quant_method = Fp8LinearMethod()
    fp8_wo_before = fp8_mod.o_proj.weight.clone()

    # 2. Mock INT8 layer
    int8_mod = _MockGQAAttnLayer(hidden, 4, 2, D, dtype=torch.bfloat16)
    int8_mod.o_proj.weight = nn.Parameter(
        torch.zeros_like(int8_mod.o_proj.weight, dtype=torch.int8), requires_grad=False
    )
    int8_mod.o_proj.weight_scale = nn.Parameter(torch.ones(hidden), requires_grad=False)
    int8_mod.o_proj.quant_method = W8A8Int8LinearMethod()
    int8_qkv_before = int8_mod.qkv_proj.weight.clone()

    # 3. Mock AWQ layer (qweight + scales + qzeros, even if a decoy BF16 weight exists)
    awq_mod = _MockGQAAttnLayer(hidden, 4, 2, D, dtype=torch.bfloat16)
    awq_mod.o_proj.qweight = nn.Parameter(torch.zeros((16, 16), dtype=torch.int32), requires_grad=False)
    awq_mod.o_proj.scales = nn.Parameter(torch.ones((16, 16), dtype=torch.float16), requires_grad=False)
    awq_mod.o_proj.quant_method = AWQMarlinLinearMethod()
    awq_qkv_before = awq_mod.qkv_proj.weight.clone()

    # 4. Mock GPTQ layer
    gptq_mod = _MockGQAAttnLayer(hidden, 4, 2, D, dtype=torch.bfloat16)
    gptq_mod.qkv_proj.g_idx = torch.zeros(hidden, dtype=torch.int32)
    gptq_mod.qkv_proj.quant_method = GPTQLinearMethod()
    gptq_wo_before = gptq_mod.o_proj.weight.clone()

    # 5. Weighted v_norm layer (non-isotropic diagonal gamma does not commute with R_v)
    vnorm_mod = _MockGQAAttnLayer(hidden, 4, 2, D, dtype=torch.bfloat16)
    vnorm_mod.v_norm = nn.LayerNorm(D)
    vnorm_wo_before = vnorm_mod.o_proj.weight.clone()

    # 6. Ambiguous TP qkv_proj (no output_sizes, no attn.num_kv_heads, no config)
    ambig_mod = _MockGQAAttnLayer(hidden, 4, 2, D, with_output_sizes=False, dtype=torch.bfloat16)
    ambig_mod.attn = SimpleNamespace(head_size=D, num_heads=4, num_kv_heads=None)
    ambig_wo_before = ambig_mod.o_proj.weight.clone()

    # 7. Clean BF16 layer alongside all the above (tests mixed-precision partial absorption!)
    clean_mod = _MockGQAAttnLayer(hidden, 4, 2, D, dtype=torch.bfloat16)

    # 8. Heterogeneous head_dim=256 layer when R is (128, 128)
    hetero_mod = _MockGQAAttnLayer(hidden, 2, 1, 256, dtype=torch.bfloat16)
    hetero_wo_before = hetero_mod.o_proj.weight.clone()

    model = nn.Module()
    model.fp8 = fp8_mod
    model.int8 = int8_mod
    model.awq = awq_mod
    model.gptq = gptq_mod
    model.vnorm = vnorm_mod
    model.ambig = ambig_mod
    model.clean = clean_mod
    model.hetero = hetero_mod

    n = vllm_ops.absorb_value_rotation_into_model(model, rotation_matrix=R)
    assert n == 1
    assert getattr(model, "absorbed_manifold_rv", True) is False

    # Atomic guard: zero mutation on ANY skipped layer (neither W_V nor W_O!)
    assert torch.equal(fp8_mod.o_proj.weight, fp8_wo_before)
    assert torch.equal(int8_mod.qkv_proj.weight, int8_qkv_before)
    assert torch.equal(awq_mod.qkv_proj.weight, awq_qkv_before)
    assert torch.equal(gptq_mod.o_proj.weight, gptq_wo_before)
    assert torch.equal(vnorm_mod.o_proj.weight, vnorm_wo_before)
    assert torch.equal(ambig_mod.o_proj.weight, ambig_wo_before)
    assert torch.equal(hetero_mod.o_proj.weight, hetero_wo_before)

    # Per-layer dispatch MUST beat global env var so quantized layers NEVER skip online R_v
    monkeypatch.setenv("MANIFOLD_KV_ABSORBED_RV", "1")
    assert vllm_ops.is_absorbed_rv_enabled(clean_mod.attn) is True
    for skipped in (fp8_mod, int8_mod, awq_mod, gptq_mod, vnorm_mod, ambig_mod, hetero_mod):
        assert getattr(skipped.attn, "_mkv_absorbed_rv", None) is False
        assert vllm_ops.is_absorbed_rv_enabled(skipped.attn) is False


# ---------------------------------------------------------------------------
# 5. `--profile enterprise`, CUDA graphs, & TurboQuant-decoupled vLLM backend
# ---------------------------------------------------------------------------


def test_enterprise_profile_and_cli_dry_run(monkeypatch, capsys):
    env: dict[str, str] = {}
    info = plugin.apply_profile("enterprise", environ=env)
    assert info["profile"] == "enterprise"
    assert info["kv_cache_dtype"] == "giga_5b5b"
    assert env["VLLM_MANIFOLD_AUTO_DEMOTE"] == "0"
    assert env["GIGAKV_AUTO_ABSORB_RV"] == "1"
    assert env["GIGAKV_DTYPE"] == "giga_5b5b"

    # Override with giga_4b4b
    env4: dict[str, str] = {}
    info4 = plugin.apply_profile("enterprise", environ=env4, kv_cache_dtype_override="giga_4b4b")
    assert info4["kv_cache_dtype"] == "giga_4b4b"
    assert env4["GIGAKV_DTYPE"] == "giga_4b4b"
    assert env4["VLLM_MANIFOLD_AUTO_DEMOTE"] == "0"

    # CLI dry-run works without vLLM installed and MUST NOT mutate os.environ
    import os

    monkeypatch.delenv("GIGAKV_DTYPE", raising=False)
    monkeypatch.delenv("MANIFOLD_KV", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_AUTO_DEMOTE", raising=False)
    monkeypatch.delenv("GIGAKV_AUTO_ABSORB_RV", raising=False)
    monkeypatch.setattr(serve, "have_vllm", lambda: False)
    rc = serve.main(["--dry-run", "Qwen/Qwen3-30B-A3B-Instruct-2507", "--profile", "enterprise"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "--kv-cache-dtype giga_5b5b" in out
    assert "VLLM_MANIFOLD_AUTO_DEMOTE=0" in out
    assert "GIGAKV_AUTO_ABSORB_RV=1" in out
    assert "GIGAKV_DTYPE" not in os.environ
    assert "MANIFOLD_KV" not in os.environ
    assert "GIGAKV_AUTO_ABSORB_RV" not in os.environ


def test_decoupled_vllm_backend_cudagraphs_and_legacy_version_error(monkeypatch):
    """Verify `gigakv.vllm_attn_backend` works WITHOUT `turboquant_attn`, keeps CUDA graphs
    ON under `--profile enterprise`, and gives an actionable `vllm>=0.20.2` error on legacy specs."""

    class _FakeCGSupport:
        NEVER = "NEVER"
        UNIFORM_SINGLE_TOKEN_DECODE = "UNIFORM_SINGLE_TOKEN_DECODE"
        UNIFORM_BATCH = "UNIFORM_BATCH"

    class _FakeAttentionType:
        DECODER = "DECODER"

    @dataclass
    class _FakeAttentionSpec:
        block_size: int = 64
        num_kv_heads: int = 8
        head_size: int = 128
        dtype: torch.dtype = torch.uint8
        kv_quant_mode: object = None
        state_content_bytes: int | None = None
        extra_blocks_per_req: int = 0

    class _FakeAttentionBackend:
        pass

    class _FakeAttentionImpl:
        pass

    class _FakeAttentionMetadataBuilder:
        def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
            self.kv_cache_spec = kv_cache_spec
            self.layer_names = layer_names
            self.vllm_config = vllm_config
            self.device = device

    def _pkg(name: str):
        m = types.ModuleType(name)
        m.__path__ = []
        return m

    # Deliberately OMIT `vllm.v1.attention.backends.turboquant_attn`!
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
        "vllm.v1.attention.backends.utils": types.ModuleType("vllm.v1.attention.backends.utils"),
        "vllm.v1.kv_cache_interface": types.ModuleType("vllm.v1.kv_cache_interface"),
    }
    mods["vllm.config"].get_current_vllm_config = lambda: SimpleNamespace(
        speculative_config=None, cache_config=SimpleNamespace(cache_dtype="giga_4b4b")
    )
    mods["vllm.config.cache"].CacheDType = str
    mods["vllm.forward_context"].get_forward_context = lambda: SimpleNamespace(attn_metadata=None)
    mods["vllm.logger"].init_logger = lambda name: SimpleNamespace(
        warning=lambda *a, **k: None, info=lambda *a, **k: None
    )
    mods["vllm.v1.attention.backend"].AttentionBackend = _FakeAttentionBackend
    mods["vllm.v1.attention.backend"].AttentionImpl = _FakeAttentionImpl
    mods["vllm.v1.attention.backend"].AttentionMetadataBuilder = _FakeAttentionMetadataBuilder
    mods["vllm.v1.attention.backend"].AttentionCGSupport = _FakeCGSupport
    mods["vllm.v1.attention.backend"].AttentionType = _FakeAttentionType
    mods["vllm.v1.attention.backend"].CommonAttentionMetadata = object
    mods["vllm.v1.attention.backend"].MultipleOf = lambda x: x
    mods["vllm.v1.attention.backends.fa_utils"].flash_attn_varlen_func = None
    mods["vllm.v1.attention.backends.fa_utils"].get_flash_attn_version = lambda head_size=128: None
    mods["vllm.v1.attention.backends.fa_utils"].is_flash_attn_varlen_func_available = lambda: False
    mods["vllm.v1.attention.backends.utils"].split_decodes_and_prefills = lambda cam, decode_threshold=1: (
        0,
        1,
        0,
        cam.num_actual_tokens,
    )
    mods["vllm.v1.kv_cache_interface"].AttentionSpec = _FakeAttentionSpec
    mods["vllm.v1.kv_cache_interface"].KVCacheSpec = object

    prev_giga_mod = sys.modules.get("gigakv.vllm_attn_backend")
    prev_mkv_mod = sys.modules.get("manifold_kv.vllm_attn_backend")
    had_giga_vab = "vllm_attn_backend" in gigakv.__dict__
    had_mkv_vab = "vllm_attn_backend" in manifold_kv.__dict__
    prev_giga_attr = gigakv.__dict__.get("vllm_attn_backend")
    prev_mkv_attr = manifold_kv.__dict__.get("vllm_attn_backend")
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    monkeypatch.delitem(sys.modules, "vllm.v1.attention.backends.turboquant_attn", raising=False)
    sys.modules.pop("gigakv.vllm_attn_backend", None)
    sys.modules.pop("manifold_kv.vllm_attn_backend", None)
    gigakv.__dict__.pop("vllm_attn_backend", None)
    manifold_kv.__dict__.pop("vllm_attn_backend", None)

    try:
        vab = importlib.import_module("gigakv.vllm_attn_backend")
        assert vab._DECOUPLED_FROM_TURBOQUANT is True
        assert issubclass(vab.Giga4B4BBackend, _FakeAttentionBackend)

        # Exact slot sizing for giga_4b4b (140 B) and giga_5b5b (172 B)
        spec_4b = vab.Giga4B4BBackend.customize_spec(_FakeAttentionSpec())
        spec_5b = vab.Giga5B5BBackend.customize_spec(_FakeAttentionSpec())
        assert spec_4b.state_content_bytes == 140
        assert spec_5b.state_content_bytes == 172

        # Legacy vLLM (< 0.20.2) AttentionSpec without state_content_bytes -> actionable error
        with pytest.raises(RuntimeError, match=r"vllm>=0\.20\.2"):
            vab.Giga4B4BBackend.customize_spec(SimpleNamespace(dtype=torch.uint8))

        # CUDA graphs: ON under --profile enterprise, NEVER under agent-parallel-longctx
        vllm_cfg = SimpleNamespace(speculative_config=None)
        ent_env: dict[str, str] = {}
        plugin.apply_profile("enterprise", environ=ent_env)
        for k, v in ent_env.items():
            monkeypatch.setenv(k, v)
        monkeypatch.delenv("VLLM_MANIFOLD_CUDAGRAPH_NEVER", raising=False)
        cg_ent = vab.GigaAttentionMetadataBuilder.get_cudagraph_support(vllm_cfg, spec_4b)
        assert cg_ent == _FakeCGSupport.UNIFORM_SINGLE_TOKEN_DECODE

        agent_env: dict[str, str] = {}
        plugin.apply_profile("agent-parallel-longctx", environ=agent_env)
        for k, v in agent_env.items():
            monkeypatch.setenv(k, v)
        cg_demote = vab.GigaAttentionMetadataBuilder.get_cudagraph_support(vllm_cfg, spec_4b)
        assert cg_demote == _FakeCGSupport.NEVER
    finally:
        if prev_giga_mod is None:
            sys.modules.pop("gigakv.vllm_attn_backend", None)
        else:
            sys.modules["gigakv.vllm_attn_backend"] = prev_giga_mod
        if prev_mkv_mod is None:
            sys.modules.pop("manifold_kv.vllm_attn_backend", None)
        else:
            sys.modules["manifold_kv.vllm_attn_backend"] = prev_mkv_mod
        if had_giga_vab:
            gigakv.__dict__["vllm_attn_backend"] = prev_giga_attr
        else:
            gigakv.__dict__.pop("vllm_attn_backend", None)
        if had_mkv_vab:
            manifold_kv.__dict__["vllm_attn_backend"] = prev_mkv_attr
        else:
            manifold_kv.__dict__.pop("vllm_attn_backend", None)


def test_5b_fp8_mma_toggle_end_to_end_micro_parity(monkeypatch):
    """Verify `giga_5b5b` store + decode works cleanly under BOTH `GIGAKV_5B_FP8_MMA=0` and `=1`."""
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    B, T, Hq, Hk, D = 1, 128, 8, 2, 128
    block_size = 64
    preset = vllm_ops.get_manifold_preset("giga_5b5b")
    ss = vllm_ops.slot_size(D, preset, block_size)
    g = torch.Generator(device="cpu").manual_seed(99)
    k = torch.randn((T, Hk, D), generator=g, dtype=torch.bfloat16).to(dev)
    v = torch.randn((T, Hk, D), generator=g, dtype=torch.bfloat16).to(dev)
    q = torch.randn((B, Hq, D), generator=g, dtype=torch.bfloat16).to(dev)
    R = vllm_ops.build_rht_matrix(D, dev)
    bt = torch.tensor([[0, 1]], device=dev, dtype=torch.int32)
    sl = torch.tensor([T], device=dev, dtype=torch.int32)
    scale = 1.0 / math.sqrt(D)
    k_rep = k.float().repeat_interleave(Hq // Hk, dim=1)
    v_rep = v.float().repeat_interleave(Hq // Hk, dim=1)
    ref = torch.einsum(
        "bht,thd->bhd",
        (torch.einsum("bhd,thd->bht", q.float(), k_rep) * scale).softmax(dim=-1),
        v_rep,
    )

    for flag in ("0", "1"):
        monkeypatch.setenv("GIGAKV_5B_FP8_MMA", flag)
        kv_cache = torch.zeros((4, block_size, Hk, ss), device=dev, dtype=torch.uint8)
        vllm_ops.manifold_store(
            k, v, kv_cache, torch.arange(T, device=dev, dtype=torch.int64), R, preset
        )
        out = vllm_ops.manifold_paged_decode_attention(
            q, kv_cache, bt, sl, R, preset, scale, num_splits=2
        )
        assert torch.isfinite(out).all()
        cos = F.cosine_similarity(out.float().reshape(-1), ref.reshape(-1), dim=0).item()
        assert cos > 0.995, f"giga_5b5b (GIGAKV_5B_FP8_MMA={flag}) cosine {cos:.5f} <= 0.995"


def test_plugin_load_model_hook_auto_absorbs_enterprise_on_giga_4b4b(monkeypatch):
    """Verify `plugin.register()` wires `_mkv_load_model` for `giga_4b4b` under
    `GIGAKV_PROFILE=enterprise`, absorbing BF16 layers and safely skipping FP8 layers."""

    class _FakeEnum:
        _members: dict[str, object] = {}

        @classmethod
        def register(cls, name: str, path: str):
            obj = SimpleNamespace(_name_=name, _value_=path, name=name, get_path=lambda p=path: p)
            setattr(cls, name, obj)
            cls._members[name] = obj
            return obj

    class _FakeBaseLoader:
        def load_model(self, vllm_config, model_config):
            m = nn.Module()
            m.bf16_layer = _MockGQAAttnLayer(256, 4, 2, 128, dtype=torch.bfloat16, seed=1)
            m.fp8_layer = _MockGQAAttnLayer(256, 4, 2, 128, dtype=torch.bfloat16, seed=2)
            m.fp8_layer.qkv_proj.weight = nn.Parameter(
                torch.zeros_like(m.fp8_layer.qkv_proj.weight, dtype=torch.float8_e4m3fn),
                requires_grad=False,
            )
            m.fp8_layer.qkv_proj.quant_method = Fp8LinearMethod()
            return m

    def _pkg(name: str):
        m = types.ModuleType(name)
        m.__path__ = []
        return m

    mods = {
        "vllm": _pkg("vllm"),
        "vllm.v1": _pkg("vllm.v1"),
        "vllm.v1.attention": _pkg("vllm.v1.attention"),
        "vllm.v1.attention.backends": _pkg("vllm.v1.attention.backends"),
        "vllm.v1.attention.backends.registry": types.ModuleType("vllm.v1.attention.backends.registry"),
        "vllm.model_executor": _pkg("vllm.model_executor"),
        "vllm.model_executor.model_loader": _pkg("vllm.model_executor.model_loader"),
        "vllm.model_executor.model_loader.base_loader": types.ModuleType(
            "vllm.model_executor.model_loader.base_loader"
        ),
    }
    mods["vllm.v1.attention.backends.registry"].AttentionBackendEnum = _FakeEnum
    mods["vllm.model_executor.model_loader.base_loader"].BaseModelLoader = _FakeBaseLoader

    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    import os

    tracked_env = (
        "GIGAKV_DTYPE",
        "MANIFOLD_KV",
        "VLLM_MANIFOLD_AUTO_DEMOTE",
        "GIGAKV_AUTO_ABSORB_RV",
    )
    saved_env = {k: os.environ.get(k) for k in tracked_env}
    for k in tracked_env:
        os.environ.pop(k, None)
    monkeypatch.setenv("GIGAKV_PROFILE", "enterprise")
    monkeypatch.setattr(plugin, "have_vllm", lambda: True)
    plugin.reset_registration()
    try:
        res = plugin.register(force=True)
        assert "giga_4b4b" in res.registered
        assert "giga_5b5b" in res.registered
        assert "manifold_4b4b" in res.registered
        assert "manifold_5b5b_fp16" in res.registered
        assert hasattr(_FakeEnum, "GIGA_4B4B")
        assert hasattr(_FakeEnum, "GIGA_5B5B")
        assert hasattr(_FakeEnum, "MANIFOLD_4B4B")

        vc = SimpleNamespace(
            cache_config=SimpleNamespace(
                cache_dtype="giga_4b4b", block_size=64, enable_separate_page_groups=False
            ),
            speculative_config=None,
        )
        loader = _FakeBaseLoader()
        model = loader.load_model(vc, SimpleNamespace())
        assert vllm_ops.is_absorbed_rv_enabled(model.bf16_layer.attn) is True
        assert vllm_ops.is_absorbed_rv_enabled(model.fp8_layer.attn) is False
    finally:
        plugin.reset_registration()
        for k, v in saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ---------------------------------------------------------------------------
# 6. Yeasah vLLM 0.35 + Parallel Defensive Audits Regression Suite
# ---------------------------------------------------------------------------


def test_2b2b_dp2_exact_e4m3fn_outlier_dc_guard_and_causal_fast_batch_guard():
    """#103 + #107: DP2 E4M3FN exactness, 3x outlier exclusion with sink_token_mask,
    s_idx>0 partial carry-forward, and manifold_store non-uniform batch guard."""
    # 1. DP2 centroids are exact E4M3FN representable values with zero FP8 rounding bias
    c2 = vllm_ops._POS_CB[2]
    assert c2 == (0.375, 1.25)
    t2 = torch.tensor(c2, dtype=torch.float32)
    assert torch.equal(t2.to(torch.float8_e4m3fn).float(), t2)
    assert math.isclose(vllm_ops._POS_CB_ALPHA[2], 0.8275857, rel_tol=1e-6)

    # 2. Mid-sequence 1000.0 outlier MUST be excluded from DC mean EVEN WITH sink_token_mask active!
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    T, Hk, D, bs = 128, 2, 128, 64
    preset = vllm_ops.get_manifold_preset("giga_2b2b")
    ss = vllm_ops.slot_size(D, preset, bs)
    R = vllm_ops.build_rht_matrix(D, dev)
    g = torch.Generator(device="cpu").manual_seed(17)
    k = torch.randn((T, Hk, D), generator=g, dtype=torch.bfloat16).to(dev)
    v = torch.randn((T, Hk, D), generator=g, dtype=torch.bfloat16).to(dev)
    # Inject massive mid-sequence outlier at token 30 (subblock 0) and token 80 (subblock 1)
    k[30] = 1000.0
    k[80] = 1000.0
    sink_mask = torch.zeros(T, device=dev, dtype=torch.bool)
    sink_mask[:4] = True
    kv_cache = torch.zeros((4, bs, Hk, ss), device=dev, dtype=torch.uint8)
    sm = torch.arange(T, device=dev, dtype=torch.int64)
    vllm_ops.manifold_store(
        k, v, kv_cache, sm, R, preset, sink_token_mask=sink_mask
    )
    # Inspect stored k_mu for both sub-blocks (last 2*D bytes of last token's slot)
    k_mu_off = ss - 4 * D
    for blk_i in (0, 1):
        mu_bytes = kv_cache[blk_i, bs - 1, :, k_mu_off : k_mu_off + 2 * D].contiguous()
        mu_f = mu_bytes.view(torch.float16).float()
        mu_norm = mu_f.norm(dim=-1).max().item()
        assert math.isfinite(mu_norm) and mu_norm < 10.0, (
            f"blk {blk_i} k_mu corrupted by mid-seq outlier (norm={mu_norm:.2f})"
        )

    # 3. _compute_full_subblock_dc excludes copy_sub_dst from partial_exact_u
    k_rot = torch.randn((72, Hk, D), generator=g, dtype=torch.float32).to(dev)
    v_rot = torch.randn((72, Hk, D), generator=g, dtype=torch.float32).to(dev)
    k_rot[64:72] = 500.0  # tiny 8-token s_idx=1 chunk that should carry forward prior subblock
    sm72 = torch.arange(72, device=dev, dtype=torch.int64)
    kv72 = torch.zeros((4, bs, Hk, ss), device=dev, dtype=torch.uint8)
    kv72_sub4d = vllm_ops.as_planar_subblocks(kv72, bs)
    layout_2b = vllm_ops.subblock_layout(D, preset, bs)
    copy_src = torch.tensor([0], device=dev, dtype=torch.int64)
    copy_dst = torch.tensor([1], device=dev, dtype=torch.int64)
    sub_ids, k_mu, v_mu = vllm_ops._compute_full_subblock_dc(
        k_rot, v_rot, kv72_sub4d, sm72, bs, bs, layout_2b,
        copy_sub_src=copy_src, copy_sub_dst=copy_dst,
    )
    assert sub_ids is not None
    assert 1 not in sub_ids.tolist(), "copy_sub_dst sub-block must not overwrite carry-forward DC"

    # 4. Non-uniform batch guard on manifold_store (N=7 != 2 * eff_q) writes ALL 7 tokens
    kv_nu = torch.zeros((4, bs, Hk, ss), device=dev, dtype=torch.uint8)
    k7 = torch.randn((7, Hk, D), generator=g, dtype=torch.bfloat16).to(dev) + 2.0
    v7 = torch.randn((7, Hk, D), generator=g, dtype=torch.bfloat16).to(dev) + 2.0
    sm7 = torch.tensor([0, 1, 2, 3, 4, 64, 65], device=dev, dtype=torch.int64)
    bt2 = torch.tensor([[0, 2], [1, 3]], device=dev, dtype=torch.int32)
    sl2 = torch.tensor([5, 2], device=dev, dtype=torch.int32)
    vllm_ops.manifold_store(
        k7, v7, kv_nu, sm7, R, preset, block_table=bt2, seq_lens=sl2, q_len=5
    )
    # Token 5 (slot 64 -> blk 1, off 0) and Token 6 (slot 65 -> blk 1, off 1) MUST both
    # be stored in planar kv_nu[1] and decode accurately (zero silently dropped tokens!)
    k_dec, v_dec = vllm_ops.manifold_dequant_kv_slice(
        kv_nu, torch.tensor([1], device=dev, dtype=torch.int32), 0, 2, D, R, preset
    )
    cos_k6 = F.cosine_similarity(k_dec[1].float().reshape(-1), k7[6].float().reshape(-1), dim=0).item()
    cos_v6 = F.cosine_similarity(v_dec[1].float().reshape(-1), v7[6].float().reshape(-1), dim=0).item()
    assert cos_k6 > 0.85 and cos_v6 > 0.85, (
        f"Non-uniform batch token 6 was silently dropped (cos_k={cos_k6:.3f}, cos_v={cos_v6:.3f})"
    )


def test_native_non_causal_verify_and_streaming_parity():
    """#102: Native non-causal attention (CAUSAL=False) matches exact bidirectional SDPA
    for both full bidirectional and symmetric sliding window."""
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    T, Hq, Hk, D, bs = 64, 4, 2, 128, 64
    q_len = 8
    preset = vllm_ops.get_manifold_preset("giga_4b4b")
    ss = vllm_ops.slot_size(D, preset, bs)
    R = vllm_ops.build_rht_matrix(D, dev)
    g = torch.Generator(device="cpu").manual_seed(42)
    k = torch.randn((T, Hk, D), generator=g, dtype=torch.bfloat16).to(dev)
    v = torch.randn((T, Hk, D), generator=g, dtype=torch.bfloat16).to(dev)
    q = torch.randn((q_len, Hq, D), generator=g, dtype=torch.bfloat16).to(dev)
    kv_cache = torch.zeros((2, bs, Hk, ss), device=dev, dtype=torch.uint8)
    vllm_ops.manifold_store(
        k, v, kv_cache, torch.arange(T, device=dev, dtype=torch.int64), R, preset
    )
    bt = torch.tensor([[0]], device=dev, dtype=torch.int32)
    sl = torch.tensor([T], device=dev, dtype=torch.int32)
    scale = 1.0 / math.sqrt(D)
    k_rep = k.float().repeat_interleave(Hq // Hk, dim=1)
    v_rep = v.float().repeat_interleave(Hq // Hk, dim=1)
    q_pos = torch.arange(T - q_len, T, device=dev)[:, None]
    k_pos = torch.arange(T, device=dev)[None, :]

    for sw in (None, 8):
        scores = torch.einsum("qhd,khd->hqk", q.float(), k_rep) * scale
        if sw is not None:
            mask = (k_pos >= q_pos - sw + 1) & (k_pos <= q_pos + sw - 1)
            scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
        ref = torch.einsum("hqk,khd->qhd", scores.softmax(dim=-1), v_rep)

        out_batched = vllm_ops.manifold_paged_batched_verify_attention(
            q.unsqueeze(0), kv_cache, bt, sl, R, preset, scale,
            sliding_window=sw, causal=False,
        ).squeeze(0)
        out_single = vllm_ops.manifold_paged_verify_attention(
            q, kv_cache, bt[0], T, R, preset, scale,
            sliding_window=sw, seq_len_tensor=sl, causal=False,
        )
        out_causal = vllm_ops.manifold_paged_batched_verify_attention(
            q.unsqueeze(0), kv_cache, bt, sl, R, preset, scale,
            sliding_window=sw, causal=True,
        ).squeeze(0)

        cos_b = F.cosine_similarity(out_batched.float().reshape(-1), ref.reshape(-1), dim=0).item()
        cos_s = F.cosine_similarity(out_single.float().reshape(-1), ref.reshape(-1), dim=0).item()
        assert cos_b > 0.99, f"non-causal batched (sw={sw}) cos={cos_b:.4f}"
        assert cos_s > 0.99, f"non-causal single (sw={sw}) cos={cos_s:.4f}"
        # Bidirectional must differ from causal on q_len=8 > 1
        assert (out_batched.float() - out_causal.float()).abs().max().item() > 1e-2


def test_absorb_rv_guards_dflash_lora_output_gates_and_kv_sharing_trap_c():
    """#102: DFlash/DSpark, LoRA, per-channel output gates, and KV-sharing o_proj-only
    layers MUST NOT be corrupted by absorb_value_rotation_into_model()."""
    D, hidden = 128, 256
    R = vllm_ops.build_rht_matrix(D, "cpu")

    # 1. DFlash / DSpark model guard
    dflash_model = nn.Module()
    dflash_model.precompute_and_store_context_kv = lambda *a, **k: None
    dflash_model.layer0 = _MockGQAAttnLayer(hidden, 4, 2, D, dtype=torch.bfloat16)
    w_before = dflash_model.layer0.o_proj.weight.clone()
    assert vllm_ops.absorb_value_rotation_into_model(dflash_model, rotation_matrix=R) == 0
    assert torch.equal(dflash_model.layer0.o_proj.weight, w_before)

    # 2. LoRA linear guard
    lora_model = nn.Module()
    lora_layer = _MockGQAAttnLayer(hidden, 4, 2, D, dtype=torch.bfloat16)
    lora_layer.o_proj.lora_a_stacked = [torch.zeros(1)]
    lora_model.layer0 = lora_layer
    w_lora_before = lora_layer.o_proj.weight.clone()
    assert vllm_ops.absorb_value_rotation_into_model(lora_model, rotation_matrix=R) == 0
    assert torch.equal(lora_layer.o_proj.weight, w_lora_before)

    # 3. Per-channel output gate vs scalar per-head gate (Lfm3Attention)
    gate_model = nn.Module()
    per_chan = _MockGQAAttnLayer(hidden, 4, 2, D, dtype=torch.bfloat16)
    per_chan.attn_output_gate = True
    per_chan_w = per_chan.o_proj.weight.clone()

    gated_flag = _MockGQAAttnLayer(hidden, 4, 2, D, dtype=torch.bfloat16)
    gated_flag.gated = True
    gated_w = gated_flag.o_proj.weight.clone()

    vec_gate = _MockGQAAttnLayer(hidden, 4, 2, D, dtype=torch.bfloat16)
    vec_gate.gate_proj = nn.Linear(hidden, 4 * D)
    vec_gate_w = vec_gate.o_proj.weight.clone()

    scalar_gate = _MockGQAAttnLayer(hidden, 4, 2, D, dtype=torch.bfloat16)
    scalar_gate.gate_proj = nn.Linear(hidden, 4)  # output_size == num_heads (commutes!)

    gate_model.per_chan = per_chan
    gate_model.gated_flag = gated_flag
    gate_model.vec_gate = vec_gate
    gate_model.scalar_gate = scalar_gate

    n_gate = vllm_ops.absorb_value_rotation_into_model(gate_model, rotation_matrix=R)
    assert n_gate == 1
    assert torch.equal(per_chan.o_proj.weight, per_chan_w)
    assert torch.equal(gated_flag.o_proj.weight, gated_w)
    assert torch.equal(vec_gate.o_proj.weight, vec_gate_w)
    assert getattr(scalar_gate.attn, "_mkv_absorbed_rv", False) is True
    assert getattr(per_chan.attn, "_mkv_absorbed_rv", True) is False

    # 4. Trap C: KV-sharing o_proj-only consumer alongside normal absorbed producer
    kv_share_model = nn.Module()
    kv_share_model.prod = _MockGQAAttnLayer(hidden, 4, 2, D, dtype=torch.bfloat16)
    cons = nn.Module()
    cons.o_proj = nn.Linear(4 * D, hidden, dtype=torch.bfloat16)
    cons.attn = SimpleNamespace(
        head_size=D, num_heads=4, num_kv_heads=2, kv_sharing_target_layer_name="prod.attn"
    )
    cons_w = cons.o_proj.weight.clone()
    kv_share_model.cons = cons

    n_kv = vllm_ops.absorb_value_rotation_into_model(kv_share_model, rotation_matrix=R)
    assert n_kv == 1
    assert getattr(kv_share_model, "absorbed_manifold_rv", True) is False
    assert getattr(kv_share_model.prod.attn, "_mkv_absorbed_rv", False) is True
    assert getattr(cons.attn, "_mkv_absorbed_rv", True) is False
    assert torch.equal(cons.o_proj.weight, cons_w)


def test_kernel_bf16_overflow_oob_prewarm_and_macro_period_guards(monkeypatch):
    """#107: Clamped BF16->FP16 avoids NaN at 1e5, OOB/-1 slot_mapping safe,
    5b FP8 prewarm works, and non-power-of-two macro_period raises ValueError."""
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    D, Hq, Hk, bs = 128, 4, 2, 64
    preset = vllm_ops.get_manifold_preset("giga_4b4b")
    ss = vllm_ops.slot_size(D, preset, bs)
    R = vllm_ops.build_rht_matrix(D, dev)

    # 1. Exact tail with |k,v| = 1e5 (BF16 max > FP16 65504) produces ZERO NaN/Inf
    T = 68  # 64 compressed + 4 exact tail tokens
    k = torch.randn((T, Hk, D), device=dev, dtype=torch.bfloat16)
    v = torch.randn((T, Hk, D), device=dev, dtype=torch.bfloat16)
    k[64:] = 1e5
    v[64:] = -1e5
    q = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16)
    kv_cache = torch.zeros((4, bs, Hk, ss), device=dev, dtype=torch.uint8)
    vllm_ops.manifold_store(
        k[:64], v[:64], kv_cache, torch.arange(64, device=dev, dtype=torch.int64), R, preset
    )
    tail_buf = torch.zeros((4, bs * 2 * Hk * D), device=dev, dtype=torch.bfloat16)
    # Write 4 extreme-magnitude tokens into local tail slot 1
    tb_view = tail_buf[1].view(bs, 2, Hk, D)
    tb_view[:4, 0] = k[64:]
    tb_view[:4, 1] = v[64:]
    bt = torch.tensor([[0, 1]], device=dev, dtype=torch.int32)
    sl = torch.tensor([T], device=dev, dtype=torch.int32)
    tbt = torch.tensor([[1, 0]], device=dev, dtype=torch.int32)
    out = vllm_ops.manifold_paged_decode_attention(
        q, kv_cache, bt, sl, R, preset, 1.0 / math.sqrt(D),
        tail_blk_table=tbt, tail_kv_buf=tail_buf, tail_sub_blk=bs,
    )
    assert torch.isfinite(out).all(), "BF16 1e5 tail overflow produced NaN/Inf!"

    # 2. OOB / -1 slot_mapping in find_contiguous_full_subblocks & contig_hint=True
    sm_oob = torch.cat([
        torch.arange(64, device=dev, dtype=torch.int64),
        torch.tensor([-1, 999999], device=dev, dtype=torch.int64),
    ])
    full_ids, starts, rem_idx, all_full = vllm_ops.find_contiguous_full_subblocks(
        sm_oob, bs, max_slots=4 * bs
    )
    assert full_ids is not None and full_ids.tolist() == [0]
    assert starts is not None and starts.tolist() == [0]
    assert all_full is False
    kv_oob = torch.zeros((4, bs, Hk, ss), device=dev, dtype=torch.uint8)
    vllm_ops.manifold_store(
        k[:66], v[:66], kv_oob, sm_oob, R, preset, contig_hint=True
    )
    assert kv_oob[0, 0].any().item()

    # 3. prewarm_manifold_device_caches prewarms 5b FP8 LUT when GIGAKV_5B_FP8_MMA=1
    monkeypatch.setenv("GIGAKV_5B_FP8_MMA", "1")
    monkeypatch.setattr(vllm_ops, "_supports_fp8_mma", lambda _d: True)
    vllm_ops._CB_FP8_CACHE.clear()
    vllm_ops.prewarm_manifold_device_caches(
        dev, vllm_ops.get_manifold_preset("giga_5b5b"), R
    )
    assert any(k[0] == 5 for k in vllm_ops._CB_FP8_CACHE), "5b FP8 LUT not prewarmed"

    # 4. Non-power-of-two anchor_macro_period raises ValueError in _launch_splitk
    if dev.type == "cuda":
        p16_ss = vllm_ops.anchor_page_slot_size(D, preset, page_size=16)
        kv_p16 = torch.zeros((4, 16, Hk, p16_ss), device=dev, dtype=torch.uint8)
        adc = torch.zeros((4, Hk, 2, D), device=dev, dtype=torch.float16)
        with pytest.raises(ValueError, match="power of two"):
            vllm_ops.manifold_paged_decode_attention(
                q, kv_p16, torch.tensor([[0]], device=dev, dtype=torch.int32),
                torch.tensor([16], device=dev, dtype=torch.int32),
                R, preset, 1.0 / math.sqrt(D),
                anchor_dc_slab=adc, anchor_macro_period=3,
            )


def test_kv_sharing_lifecycle_tail_guards_and_serve_cli_fixes(monkeypatch, capsys):
    """#98/#102/#104: Dynamic late-bound KV-sharing (key=None, target R_q/sidecars,
    consumer unabsorbed R_v), _bp_tail_high_water, _local_tail_lru (phys_blk, sub_in_blk)
    + preemption + monotonicity, bs=16 CG cap, serve.py 0-arg main & CLI overrides,
    and bounded freed_block_ids."""
    import os
    from gigakv.vllm_backend import ManifoldNestedDemotionController

    # 1. Bounded freed_block_ids in ManifoldNestedDemotionController
    ctrl = ManifoldNestedDemotionController(max_pages=64)
    for i in range(6000):
        ctrl.evict_page(i % 64)
    assert len(ctrl.freed_block_ids) <= 4096

    # 2. serve.py: 0-arg vllm main() fallback + GIGAKV_DTYPE export + --dry-run overrides
    assert plugin.PROFILES["agent-parallel-longctx"]["env"]["GIGAKV_DTYPE"] == "manifold_4b_s4d2b"
    seen_sys_argv: list[list[str]] = []

    def _zero_arg_vllm_main():
        seen_sys_argv.append(list(sys.argv))
        return 0

    fake_vllm_cli = types.ModuleType("vllm.entrypoints.cli.main")
    fake_vllm_cli.main = _zero_arg_vllm_main
    monkeypatch.setitem(sys.modules, "vllm.entrypoints.cli.main", fake_vllm_cli)
    monkeypatch.setattr(serve, "have_vllm", lambda: True)
    monkeypatch.setenv("GIGAKV_DTYPE", "")
    monkeypatch.delenv("GIGAKV_DTYPE", raising=False)
    monkeypatch.setenv("MANIFOLD_KV", "")
    monkeypatch.delenv("MANIFOLD_KV", raising=False)
    monkeypatch.setenv("GIGA_KV", "stale_value")
    try:
        rc_launch = serve.main(["Qwen/Qwen3-0.6B", "--kv-cache-dtype", "giga_4b4b"])
        assert rc_launch == 0
        assert seen_sys_argv and "--kv-cache-dtype" in seen_sys_argv[-1]
        assert os.environ.get("GIGAKV_DTYPE") == "giga_4b4b"
        assert os.environ.get("MANIFOLD_KV") == "giga_4b4b"
        assert "GIGA_KV" not in os.environ
    finally:
        os.environ.pop("GIGAKV_DTYPE", None)
        os.environ.pop("MANIFOLD_KV", None)

    rc_dry = serve.main([
        "--dry-run", "Qwen/Qwen3-0.6B", "--profile", "enterprise", "--anchor-page-16"
    ])
    assert rc_dry == 0
    dry_out = capsys.readouterr().out
    assert "VLLM_MANIFOLD_ANCHOR_PAGE_16=1" in dry_out

    # 3. Decoupled vllm_attn_backend tests: dynamic late-bound KV-sharing,
    #    supports_non_causal, _bp_tail_high_water, _local_tail_lru sub-block + owner_blk0,
    #    _local_tail_dec_prev_sl monotonicity, and bs=16 CG cap
    class _FakeCGSupport:
        NEVER = "NEVER"
        UNIFORM_SINGLE_TOKEN_DECODE = "UNIFORM_SINGLE_TOKEN_DECODE"
        UNIFORM_BATCH = "UNIFORM_BATCH"

    class _FakeAttentionType:
        DECODER = "DECODER"

    @dataclass
    class _FakeAttentionSpec:
        block_size: int = 64
        num_kv_heads: int = 2
        head_size: int = 128
        dtype: torch.dtype = torch.uint8
        kv_quant_mode: object = None
        state_content_bytes: int | None = None
        extra_blocks_per_req: int = 0

    class _FakeAttentionBackend:
        pass

    class _FakeAttentionImpl:
        pass

    class _FakeAttentionMetadataBuilder:
        def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
            self.kv_cache_spec = kv_cache_spec
            self.layer_names = layer_names
            self.vllm_config = vllm_config
            self.device = device

    def _pkg(name: str):
        m = types.ModuleType(name)
        m.__path__ = []
        return m

    sfc_dict: dict[str, object] = {}
    cur_cfg_box = [
        SimpleNamespace(
            speculative_config=None,
            cache_config=SimpleNamespace(cache_dtype="giga_4b4b", block_size=64),
            scheduler_config=SimpleNamespace(max_num_seqs=8, max_num_batched_tokens=256),
            model_config=SimpleNamespace(max_model_len=1024, dtype=torch.bfloat16),
            compilation_config=SimpleNamespace(
                max_cudagraph_capture_size=16,
                cudagraph_capture_sizes=[16],
                static_forward_context=sfc_dict,
            ),
        )
    ]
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
        "vllm.v1.attention.backends.utils": types.ModuleType("vllm.v1.attention.backends.utils"),
        "vllm.v1.kv_cache_interface": types.ModuleType("vllm.v1.kv_cache_interface"),
    }
    mods["vllm.config"].get_current_vllm_config = lambda: cur_cfg_box[0]
    mods["vllm.config.cache"].CacheDType = str
    mods["vllm.forward_context"].get_forward_context = lambda: SimpleNamespace(attn_metadata=None)
    mods["vllm.logger"].init_logger = lambda name: SimpleNamespace(
        warning=lambda *a, **k: None, info=lambda *a, **k: None
    )
    mods["vllm.v1.attention.backend"].AttentionBackend = _FakeAttentionBackend
    mods["vllm.v1.attention.backend"].AttentionImpl = _FakeAttentionImpl
    mods["vllm.v1.attention.backend"].AttentionMetadataBuilder = _FakeAttentionMetadataBuilder
    mods["vllm.v1.attention.backend"].AttentionCGSupport = _FakeCGSupport
    mods["vllm.v1.attention.backend"].AttentionType = _FakeAttentionType
    mods["vllm.v1.attention.backend"].CommonAttentionMetadata = object
    mods["vllm.v1.attention.backend"].MultipleOf = lambda x: x
    mods["vllm.v1.attention.backends.fa_utils"].flash_attn_varlen_func = None
    mods["vllm.v1.attention.backends.fa_utils"].get_flash_attn_version = lambda head_size=128: None
    mods["vllm.v1.attention.backends.fa_utils"].is_flash_attn_varlen_func_available = lambda: False
    mods["vllm.v1.attention.backends.utils"].split_decodes_and_prefills = lambda cam, decode_threshold=1: (
        int(cam.seq_lens.shape[0]) if cam.max_query_len == 1 else 0,
        0 if cam.max_query_len == 1 else int(cam.seq_lens.shape[0]),
        int(cam.num_actual_tokens) if cam.max_query_len == 1 else 0,
        0 if cam.max_query_len == 1 else int(cam.num_actual_tokens),
    )
    mods["vllm.v1.kv_cache_interface"].AttentionSpec = _FakeAttentionSpec
    mods["vllm.v1.kv_cache_interface"].KVCacheSpec = object

    prev_giga_mod = sys.modules.get("gigakv.vllm_attn_backend")
    prev_mkv_mod = sys.modules.get("manifold_kv.vllm_attn_backend")
    had_giga_vab = "vllm_attn_backend" in gigakv.__dict__
    had_mkv_vab = "vllm_attn_backend" in manifold_kv.__dict__
    prev_giga_attr = gigakv.__dict__.get("vllm_attn_backend")
    prev_mkv_attr = manifold_kv.__dict__.get("vllm_attn_backend")
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    monkeypatch.delitem(sys.modules, "vllm.v1.attention.backends.turboquant_attn", raising=False)
    sys.modules.pop("gigakv.vllm_attn_backend", None)
    sys.modules.pop("manifold_kv.vllm_attn_backend", None)
    gigakv.__dict__.pop("vllm_attn_backend", None)
    manifold_kv.__dict__.pop("vllm_attn_backend", None)

    try:
        vab = importlib.import_module("gigakv.vllm_attn_backend")
        monkeypatch.delenv("GIGAKV_NON_CAUSAL_NATIVE", raising=False)
        assert vab.Giga4B4BBackend.supports_non_causal() is True
        monkeypatch.setenv("GIGAKV_NON_CAUSAL_NATIVE", "0")
        assert vab.Giga4B4BBackend.supports_non_causal() is False
        monkeypatch.delenv("GIGAKV_NON_CAUSAL_NATIVE", raising=False)

        # bs=16 non-anchor CG cap: num_spec=14 -> UNIFORM_BATCH, num_spec=15 -> UNIFORM_SINGLE_TOKEN_DECODE
        monkeypatch.setenv("VLLM_MANIFOLD_AUTO_DEMOTE", "0")
        monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "0")
        spec_16 = _FakeAttentionSpec(block_size=16)
        assert vab.GigaAttentionMetadataBuilder.get_cudagraph_support(
            SimpleNamespace(speculative_config=SimpleNamespace(num_speculative_tokens=14)),
            spec_16,
        ) == _FakeCGSupport.UNIFORM_BATCH
        assert vab.GigaAttentionMetadataBuilder.get_cudagraph_support(
            SimpleNamespace(speculative_config=SimpleNamespace(num_speculative_tokens=15)),
            spec_16,
        ) == _FakeCGSupport.UNIFORM_SINGLE_TOKEN_DECODE

        # _bp_tail_high_water + _local_tail_lru (phys_blk, sub_in_blk) + preemption + monotonicity
        monkeypatch.setenv("VLLM_MANIFOLD_LOCAL_TAIL", "1")
        b_spec_128 = _FakeAttentionSpec(block_size=128)
        builder = vab.GigaAttentionMetadataBuilder(b_spec_128, ["l0"], cur_cfg_box[0], torch.device("cpu"))
        builder.reorder_batch_threshold = 1
        assert builder._use_local_tail is True

        # Step 1: 4 reqs starting sub-block 0 of phys blocks [1,2,3,4]
        cam4 = SimpleNamespace(
            seq_lens=torch.tensor([1, 1, 1, 1], dtype=torch.int32),
            seq_lens_cpu_upper_bound=torch.tensor([1, 1, 1, 1], dtype=torch.int32),
            slot_mapping=torch.tensor([128, 256, 384, 512], dtype=torch.int64),
            block_table_tensor=torch.tensor([[1], [2], [3], [4]], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32),
            query_start_loc_cpu=torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32),
            num_actual_tokens=4,
            max_query_len=1,
            max_seq_len=1,
            req_ids=["r0", "r1", "r2", "r3"],
            causal=False,
        )
        m4 = builder.build(0, cam4)
        assert m4.causal is False
        assert (m4.tail_blk_table[:, 0] > 0).all()
        assert builder._bp_tail_high_water == 4

        # Step 2: Shrink to 2 reqs -> stale rows [2:4] MUST be zeroed in backing _bp_tail_blk_table!
        cam2 = SimpleNamespace(
            seq_lens=torch.tensor([2, 2], dtype=torch.int32),
            seq_lens_cpu_upper_bound=torch.tensor([2, 2], dtype=torch.int32),
            slot_mapping=torch.tensor([129, 257], dtype=torch.int64),
            block_table_tensor=torch.tensor([[1], [2]], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
            query_start_loc_cpu=torch.tensor([0, 1, 2], dtype=torch.int32),
            num_actual_tokens=2,
            max_query_len=1,
            max_seq_len=2,
            req_ids=["r0", "r1"],
        )
        m2 = builder.build(0, cam2)
        assert (builder._bp_tail_blk_table[2:4] == 0).all()
        assert builder._bp_tail_high_water == 2
        s_sub0 = int(m2.tail_blk_table[0, 0].item())

        # Step 3: Advance req0 to seq_len=65 (sub-block 1 of SAME phys block 1, bs=128) -> DISTINCT slot!
        cam_sub1 = SimpleNamespace(
            seq_lens=torch.tensor([65, 3], dtype=torch.int32),
            seq_lens_cpu_upper_bound=torch.tensor([65, 3], dtype=torch.int32),
            slot_mapping=torch.tensor([192, 258], dtype=torch.int64),
            block_table_tensor=torch.tensor([[1], [2]], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
            query_start_loc_cpu=torch.tensor([0, 1, 2], dtype=torch.int32),
            num_actual_tokens=2,
            max_query_len=1,
            max_seq_len=65,
            req_ids=["r0", "r1"],
        )
        m_sub1 = builder.build(0, cam_sub1)
        s_sub1 = int(m_sub1.tail_blk_table[0, 0].item())
        assert s_sub1 > 0 and s_sub1 != s_sub0, "sub-block 0 and 1 of bs=128 collided!"

        # Step 4: Preemption with SAME req_id + non-monotonic seq_len (65 -> 2) MUST NOT hit fast-path cache!
        cam_preempt = SimpleNamespace(
            seq_lens=torch.tensor([2, 4], dtype=torch.int32),
            seq_lens_cpu_upper_bound=torch.tensor([2, 4], dtype=torch.int32),
            slot_mapping=torch.tensor([129, 259], dtype=torch.int64),
            block_table_tensor=torch.tensor([[9], [2]], dtype=torch.int32),  # new phys blk 9!
            query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32),
            query_start_loc_cpu=torch.tensor([0, 1, 2], dtype=torch.int32),
            num_actual_tokens=2,
            max_query_len=1,
            max_seq_len=4,
            req_ids=["r0", "r1"],
        )
        m_pre = builder.build(0, cam_preempt)
        # req0 is at off_t=1 on brand-new phys blk 9 -> must return slot 0 (not stale s_sub1!)
        assert int(m_pre.tail_blk_table[0, 0].item()) == 0

        # Dynamic late-bound KV-sharing end-to-end (key=None, target R_q/sidecars, consumer unabsorbed R_v)
        D, Hq, Hk, bs = 128, 4, 2, 64
        preset = vllm_ops.get_manifold_preset("giga_4b4b")
        ss = vllm_ops.slot_size(D, preset, bs)
        prod_layer = nn.Module()
        prod_layer.layer_name = "layer.0"
        prod_layer._mkv_absorbed_rv = True  # target absorbed R_v
        share_layer = nn.Module()
        share_layer.layer_name = "mtp.0"
        share_layer._mkv_absorbed_rv = False  # consumer o_proj NOT absorbed!
        sfc_dict["layer.0"] = prod_layer

        prod_impl = vab.ManifoldAttentionImpl(
            num_heads=Hq, head_size=D, scale=1.0 / math.sqrt(D),
            num_kv_heads=Hk, kv_cache_dtype="giga_4b4b",
        )
        # Init share_impl WITHOUT kv_sharing_target_layer_name (simulates late-bound Gemma4Speculator!)
        share_impl = vab.ManifoldAttentionImpl(
            num_heads=Hq, head_size=D, scale=1.0 / math.sqrt(D),
            num_kv_heads=Hk, kv_cache_dtype="giga_4b4b",
        )
        share_layer.kv_sharing_target_layer_name = "layer.0"
        assert share_impl._resolve_kv_owner_layer(share_layer) is prod_layer

        # Populate kv_cache via producer layer (vLLM passes (N, Hk, B, C) view whose .transpose(1,2) is contiguous (N, B, Hk, C))
        T_p = 32
        kv_cache_vllm = torch.zeros((2, bs, Hk, ss), dtype=torch.uint8).transpose(1, 2)
        g = torch.Generator(device="cpu").manual_seed(123)
        k_p = torch.randn((T_p, Hk, D), generator=g, dtype=torch.bfloat16)
        v_p = torch.randn((T_p, Hk, D), generator=g, dtype=torch.bfloat16)
        q_p = torch.randn((T_p, Hq * D), generator=g, dtype=torch.bfloat16)
        prod_impl.do_kv_cache_update(
            prod_layer, k_p, v_p, kv_cache_vllm, torch.arange(T_p, dtype=torch.int64)
        )
        kv_snap = kv_cache_vllm.clone()

        # Consumer do_kv_cache_update(None, None) MUST be strict no-op
        share_impl.do_kv_cache_update(
            share_layer, None, None, kv_cache_vllm, torch.arange(T_p, dtype=torch.int64)
        )
        assert torch.equal(kv_cache_vllm, kv_snap)

        # Consumer forward (prefill q_len==kv_len==32 AND decode q_len==1) with key=None, value=None
        meta_pre = vab.ManifoldMetadata(
            seq_lens=torch.tensor([T_p], dtype=torch.int32),
            slot_mapping=torch.arange(T_p, dtype=torch.int64),
            block_table=torch.tensor([[0]], dtype=torch.int32),
            query_start_loc=torch.tensor([0, T_p], dtype=torch.int32),
            num_actual_tokens=T_p,
            max_query_len=T_p,
            max_seq_len=T_p,
            is_prefill=True,
            num_decodes=0,
            num_decode_tokens=0,
            query_start_loc_cpu=torch.tensor([0, T_p], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([T_p], dtype=torch.int32),
        )
        out_pre = share_impl.forward(share_layer, q_p, None, None, kv_cache_vllm, meta_pre)
        assert out_pre.shape == (T_p, Hq * D) and torch.isfinite(out_pre).all()

        meta_dec = vab.ManifoldMetadata(
            seq_lens=torch.tensor([T_p], dtype=torch.int32),
            slot_mapping=torch.tensor([T_p - 1], dtype=torch.int64),
            block_table=torch.tensor([[0]], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
            num_actual_tokens=1,
            max_query_len=1,
            max_seq_len=T_p,
            is_prefill=False,
            num_decodes=1,
            num_decode_tokens=1,
            query_start_loc_cpu=torch.tensor([0, 1], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([T_p], dtype=torch.int32),
        )
        out_dec = share_impl.forward(share_layer, q_p[:1], None, None, kv_cache_vllm, meta_dec)
        assert out_dec.shape == (1, Hq * D) and torch.isfinite(out_dec).all()

        # Verify consumer did NOT inherit producer's absorbed_rv=True:
        # Producer stored V directly (absorbed_rv=True), so consumer (absorbed_rv=False)
        # unrotated with R_v^T -> out_dec @ R_v matches producer's un-unrotated output!
        out_prod_dec = prod_impl.forward(prod_layer, q_p[:1], None, None, kv_cache_vllm, meta_dec)
        R_mat = prod_layer._tq_PiT.to(dtype=torch.float32)
        out_dec_rot = torch.matmul(out_dec.view(1, Hq, D).float(), R_mat).reshape(1, Hq * D)
        cos_rv = F.cosine_similarity(out_dec_rot, out_prod_dec.float(), dim=-1).item()
        assert cos_rv > 0.999, f"Consumer R_v isolation failed (cos={cos_rv:.5f})"
    finally:
        if prev_giga_mod is None:
            sys.modules.pop("gigakv.vllm_attn_backend", None)
        else:
            sys.modules["gigakv.vllm_attn_backend"] = prev_giga_mod
        if prev_mkv_mod is None:
            sys.modules.pop("manifold_kv.vllm_attn_backend", None)
        else:
            sys.modules["manifold_kv.vllm_attn_backend"] = prev_mkv_mod
        if had_giga_vab:
            gigakv.__dict__["vllm_attn_backend"] = prev_giga_attr
        else:
            gigakv.__dict__.pop("vllm_attn_backend", None)
        if had_mkv_vab:
            manifold_kv.__dict__["vllm_attn_backend"] = prev_mkv_attr
        else:
            manifold_kv.__dict__.pop("vllm_attn_backend", None)


def test_plugin_universal_fallback_dspark_attention_init_and_lora_load_model(monkeypatch):
    """#102 + #104: Universal fallback downgrades unsupported layers (ENCODER*,
    use_mm_prefix, use_adaptive_verification, use_mla, head_size=96, logits_soft_cap)
    to kv_cache_dtype='auto' without crashing; dspark hook works; _mkv_load_model skips
    R_v absorption under --enable-lora and never stamps _mkv_absorbed_rv on KV-sharing layers."""
    observed_sel_dtypes: list[tuple[object, object]] = []

    class _FakeEnumMember:
        def __init__(self, name: str, path: str) -> None:
            self.name = name
            self._value_ = path

        def get_path(self) -> str:
            return self._value_

    class _FakeEnum:
        TRITON_ATTN = _FakeEnumMember("TRITON_ATTN", "vllm.TritonAttentionBackend")

        @classmethod
        def register(cls, name: str, path: str):
            m = _FakeEnumMember(name, path)
            setattr(cls, name, m)
            return m

    class _FakeCudaPlatformBase:
        @classmethod
        def get_attn_backend_cls(cls, selected_backend, attn_selector_config, *args, **kwargs):
            observed_sel_dtypes.append((selected_backend, attn_selector_config.kv_cache_dtype))
            return selected_backend.get_path() if selected_backend is not None else "FLASH_ATTN"

    seen_attn_init_dtypes: list[str] = []

    class _FakeAttention:
        def __init__(self, num_heads, head_size, scale, cache_config=None, **kwargs):
            seen_attn_init_dtypes.append(getattr(cache_config, "cache_dtype", None))

    seen_dspark_dtypes: list[str] = []

    def _fake_load_dspark(target_model, vllm_config):
        seen_dspark_dtypes.append(vllm_config.cache_config.cache_dtype)
        return "dspark_draft"

    class _FakeBaseLoader:
        def load_model(self, vllm_config, model_config):
            m = nn.Module()
            m.prod = _MockGQAAttnLayer(256, 4, 2, 128, dtype=torch.bfloat16, seed=10)
            m.share = nn.Module()
            m.share.o_proj = nn.Linear(4 * 128, 256, dtype=torch.bfloat16)
            m.share.attn = SimpleNamespace(
                head_size=128, num_heads=4, num_kv_heads=2,
                kv_cache_dtype="giga_4b4b",
                kv_sharing_target_layer_name="prod.attn",
            )
            return m

    def _pkg(name: str):
        m = types.ModuleType(name)
        m.__path__ = []
        return m

    mods = {
        "vllm": _pkg("vllm"),
        "vllm.attention": _pkg("vllm.attention"),
        "vllm.attention.layer": types.ModuleType("vllm.attention.layer"),
        "vllm.platforms": _pkg("vllm.platforms"),
        "vllm.platforms.cuda": types.ModuleType("vllm.platforms.cuda"),
        "vllm.v1": _pkg("vllm.v1"),
        "vllm.v1.attention": _pkg("vllm.v1.attention"),
        "vllm.v1.attention.backends": _pkg("vllm.v1.attention.backends"),
        "vllm.v1.attention.backends.registry": types.ModuleType("vllm.v1.attention.backends.registry"),
        "vllm.v1.worker": _pkg("vllm.v1.worker"),
        "vllm.v1.worker.gpu": _pkg("vllm.v1.worker.gpu"),
        "vllm.v1.worker.gpu.spec_decode": _pkg("vllm.v1.worker.gpu.spec_decode"),
        "vllm.v1.worker.gpu.spec_decode.dspark": _pkg("vllm.v1.worker.gpu.spec_decode.dspark"),
        "vllm.v1.worker.gpu.spec_decode.dspark.utils": types.ModuleType(
            "vllm.v1.worker.gpu.spec_decode.dspark.utils"
        ),
        "vllm.model_executor": _pkg("vllm.model_executor"),
        "vllm.model_executor.model_loader": _pkg("vllm.model_executor.model_loader"),
        "vllm.model_executor.model_loader.base_loader": types.ModuleType(
            "vllm.model_executor.model_loader.base_loader"
        ),
    }
    mods["vllm.attention.layer"].Attention = _FakeAttention
    mods["vllm.platforms.cuda"].CudaPlatformBase = _FakeCudaPlatformBase
    mods["vllm.v1.attention.backends.registry"].AttentionBackendEnum = _FakeEnum
    mods["vllm.v1.worker.gpu.spec_decode.dspark.utils"].load_dspark_model = _fake_load_dspark
    mods["vllm.model_executor.model_loader.base_loader"].BaseModelLoader = _FakeBaseLoader
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)

    monkeypatch.setattr(plugin, "have_vllm", lambda: True)
    monkeypatch.setenv("GIGAKV_AUTO_ABSORB_RV", "1")
    plugin.reset_registration()
    try:
        plugin.register(force=True)

        # 1. Universal fallback on CudaPlatformBase.get_attn_backend_cls
        for sel in (
            SimpleNamespace(kv_cache_dtype="giga_4b4b", attn_type="ENCODER_ONLY"),
            SimpleNamespace(kv_cache_dtype="giga_4b4b", use_mm_prefix=True),
            SimpleNamespace(kv_cache_dtype="giga_4b4b", use_adaptive_verification=True),
            SimpleNamespace(kv_cache_dtype="giga_4b4b", use_mla=True),
            SimpleNamespace(kv_cache_dtype="giga_4b4b", head_size=96),
        ):
            res = _FakeCudaPlatformBase.get_attn_backend_cls(None, sel)
            assert res == "FLASH_ATTN"
            assert observed_sel_dtypes[-1][1] == "auto"
            assert sel.kv_cache_dtype == "giga_4b4b"  # original not mutated

        # 2. Attention.__init__ universal fallback for logits_soft_cap & ENCODER_ONLY
        cc = SimpleNamespace(cache_dtype="giga_4b4b")
        _FakeAttention(8, 128, 0.1, cache_config=cc, logits_soft_cap=30.0)
        assert seen_attn_init_dtypes[-1] == "auto"
        _FakeAttention(8, 128, 0.1, cache_config=cc, attn_type="ENCODER_ONLY")
        assert seen_attn_init_dtypes[-1] == "auto"
        _FakeAttention(8, 128, 0.1, cache_config=cc)
        assert seen_attn_init_dtypes[-1] == "giga_4b4b"
        assert cc.cache_dtype == "giga_4b4b"

        # 3. DSpark hook respects GIGAKV_NON_CAUSAL_NATIVE=1 (native) and =0 (auto)
        vc_dsp = SimpleNamespace(
            cache_config=SimpleNamespace(cache_dtype="giga_4b4b"),
            speculative_config=SimpleNamespace(
                method="dspark",
                kv_cache_dtype=None,
                draft_model_config=SimpleNamespace(
                    hf_config=SimpleNamespace(model_type="minicpm5_dspark")
                ),
            ),
        )
        monkeypatch.delenv("GIGAKV_NON_CAUSAL_NATIVE", raising=False)
        mods["vllm.v1.worker.gpu.spec_decode.dspark.utils"].load_dspark_model(None, vc_dsp)
        assert seen_dspark_dtypes[-1] == "giga_4b4b"
        monkeypatch.setenv("GIGAKV_NON_CAUSAL_NATIVE", "0")
        mods["vllm.v1.worker.gpu.spec_decode.dspark.utils"].load_dspark_model(None, vc_dsp)
        assert seen_dspark_dtypes[-1] == "auto"

        # 4. _mkv_load_model skips R_v absorption when lora_config is present
        loader = _FakeBaseLoader()
        vc_lora = SimpleNamespace(
            cache_config=SimpleNamespace(cache_dtype="giga_4b4b", block_size=64),
            speculative_config=None,
            lora_config=SimpleNamespace(max_loras=4),
        )
        m_lora = loader.load_model(vc_lora, SimpleNamespace())
        assert vllm_ops.is_absorbed_rv_enabled(m_lora.prod.attn) is False

        # 5. Without LoRA, prod absorbs R_v while KV-sharing consumer stays _mkv_absorbed_rv=False!
        vc_no_lora = SimpleNamespace(
            cache_config=SimpleNamespace(cache_dtype="giga_4b4b", block_size=64),
            speculative_config=None,
            lora_config=None,
        )
        m_clean = loader.load_model(vc_no_lora, SimpleNamespace())
        assert vllm_ops.is_absorbed_rv_enabled(m_clean.prod.attn) is True
        assert vllm_ops.is_absorbed_rv_enabled(m_clean.share.attn) is False
    finally:
        plugin.reset_registration()


# ---------------------------------------------------------------------------
# 7. Same-Class Audit Sibling Fixes (Classes A–E, #131/#132/#133)
# ---------------------------------------------------------------------------


def test_class_a_4b_codebook_toggle_and_codec_dp2(monkeypatch):
    """Class A + B5: GIGAKV_4B_CODEBOOK=dp4|lm4 switches cleanly with isolated caches,
    5b5b stays untouched, and codec.DP_E4M3_CENTROIDS[2] matches exact DP2."""
    assert codec.DP_E4M3_CENTROIDS[2] == (-1.25, -0.375, 0.375, 1.25)
    assert math.isclose(codec.DP_E4M3_ALPHA[2], 0.8275857, rel_tol=1e-6)

    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    monkeypatch.delenv("GIGAKV_4B_CODEBOOK", raising=False)
    cb_dp4, _ = vllm_ops.get_lloyd_max_codebook(4, dev)
    assert math.isclose(float(cb_dp4[-1].item()), 3.0, rel_tol=1e-6)

    monkeypatch.setenv("GIGAKV_4B_CODEBOOK", "lm4")
    cb_lm4, _ = vllm_ops.get_lloyd_max_codebook(4, dev)
    assert math.isclose(float(cb_lm4[-1].item()), 2.7325926, rel_tol=1e-5)

    # End-to-end store + decode parity under both dp4 and lm4
    T, Hq, Hk, D, bs = 64, 4, 2, 128, 64
    preset = vllm_ops.get_manifold_preset("giga_4b4b")
    ss = vllm_ops.slot_size(D, preset, bs)
    R = vllm_ops.build_rht_matrix(D, dev)
    g = torch.Generator(device="cpu").manual_seed(77)
    k = torch.randn((T, Hk, D), generator=g, dtype=torch.bfloat16).to(dev)
    v = torch.randn((T, Hk, D), generator=g, dtype=torch.bfloat16).to(dev)
    q = torch.randn((1, Hq, D), generator=g, dtype=torch.bfloat16).to(dev)
    scale = 1.0 / math.sqrt(D)
    ref = torch.einsum(
        "bht,thd->bhd",
        (torch.einsum("bhd,thd->bht", q.float(), k.float().repeat_interleave(Hq // Hk, dim=1)) * scale).softmax(dim=-1),
        v.float().repeat_interleave(Hq // Hk, dim=1),
    )
    for mode in ("dp4", "lm4"):
        monkeypatch.setenv("GIGAKV_4B_CODEBOOK", mode)
        kv_c = torch.zeros((2, bs, Hk, ss), device=dev, dtype=torch.uint8)
        vllm_ops.manifold_store(k, v, kv_c, torch.arange(T, device=dev, dtype=torch.int64), R, preset)
        out = vllm_ops.manifold_paged_decode_attention(
            q, kv_c, torch.tensor([[0]], device=dev, dtype=torch.int32),
            torch.tensor([T], device=dev, dtype=torch.int32), R, preset, scale,
        )
        cos = F.cosine_similarity(out.float().reshape(-1), ref.reshape(-1), dim=0).item()
        assert cos > 0.99, f"giga_4b4b ({mode}) cos={cos:.4f}"


def test_class_b_outlier_dc_guards_tail_flush_anchor_and_partial():
    """Class B1–B4: >3x outlier filter in tail flush, P=16 Anchor-Page prefill (full & partial),
    and 2-pass trimmed mean in _compute_full_subblock_dc Step A (sink-excluded median) & Step B."""
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    Hk, D, bs = 2, 128, 64
    preset = vllm_ops.get_manifold_preset("giga_2b2b")
    ss = vllm_ops.slot_size(D, preset, bs)
    R = vllm_ops.build_rht_matrix(D, dev)
    g = torch.Generator(device="cpu").manual_seed(31)

    # B1: _manifold_tail_flush_kernel (via manifold_tail_flush_subblock) rejects 1000.0 spike
    if dev.type == "cuda":
        kv_tf = torch.zeros((4, bs, Hk, ss), device=dev, dtype=torch.uint8)
        tail_buf = torch.zeros((4, bs * 2 * Hk * D), device=dev, dtype=torch.bfloat16)
        k_t = torch.randn((bs, Hk, D), generator=g, dtype=torch.bfloat16).to(dev)
        v_t = torch.randn((bs, Hk, D), generator=g, dtype=torch.bfloat16).to(dev)
        k_t[20] = 1000.0
        tb_v = tail_buf[1].view(bs, 2, Hk, D)
        tb_v[:, 0] = k_t
        tb_v[:, 1] = v_t
        vllm_ops.manifold_tail_flush_subblock(
            kv_cache=kv_tf,
            block_table_row=torch.tensor([0], device=dev, dtype=torch.int32),
            completed_seq_len=bs,
            preset=preset,
            head_dim=D,
            tail_blk_row=torch.tensor([1], device=dev, dtype=torch.int32),
            tail_kv_buf=tail_buf,
            tail_sub_blk=bs,
        )
        k_mu_off = ss - 4 * D
        mu_f = kv_tf[0, bs - 1, :, k_mu_off : k_mu_off + 2 * D].contiguous().view(torch.float16).float()
        assert mu_f.norm(dim=-1).max().item() < 10.0, "Tail flush k_mu corrupted by 1000.0 outlier!"

    # B2: P=16 Anchor-Page prefill (full P=16 AND partial P=10) rejects 1000.0 spike
    P = 16
    p16_ss = vllm_ops.anchor_page_slot_size(D, preset, page_size=P)
    kv_p16 = torch.zeros((4, P, Hk, p16_ss), device=dev, dtype=torch.uint8)
    adc = torch.zeros((4, Hk, 2, D), device=dev, dtype=torch.float16)
    k26 = torch.randn((26, Hk, D), generator=g, dtype=torch.bfloat16).to(dev)
    v26 = torch.randn((26, Hk, D), generator=g, dtype=torch.bfloat16).to(dev)
    k26[8] = 1000.0   # outlier inside full anchor page 0 (tokens 0..15)
    k26[22] = 1000.0  # outlier inside partial anchor page 1 (tokens 16..25, len=10)
    vllm_ops.manifold_anchor_page_store_prefill_batch(
        k26, v26, kv_p16,
        slot_mapping=torch.arange(26, device=dev, dtype=torch.int64),
        phys_ancs=torch.tensor([0] * 16 + [1] * 10, device=dev, dtype=torch.int64),
        full_anc_starts=torch.tensor([0], device=dev, dtype=torch.int64),
        full_anc_phys=torch.tensor([0], device=dev, dtype=torch.int64),
        full_anc_skip4=torch.tensor([True], device=dev, dtype=torch.bool),
        R_mat=R, preset=preset, anchor_dc_slab=adc,
        partial_anc_starts=torch.tensor([16], device=dev, dtype=torch.int64),
        partial_anc_lens=torch.tensor([10], device=dev, dtype=torch.int64),
        partial_anc_phys=torch.tensor([1], device=dev, dtype=torch.int64),
        partial_anc_skip4=torch.tensor([False], device=dev, dtype=torch.bool),
        any_skip4=True,
    )
    assert adc[0, :, 0, :].float().norm(dim=-1).max().item() < 10.0, "Full P=16 anchor corrupted!"
    assert adc[1, :, 0, :].float().norm(dim=-1).max().item() < 10.0, "Partial P=16 anchor corrupted!"

    # B4: _compute_full_subblock_dc Step B 2-pass trimmed mean defeats 100x outlier in 8-tok partial
    kv_p = torch.zeros((2, bs, Hk, ss), device=dev, dtype=torch.uint8)
    kv_p4 = vllm_ops.as_planar_subblocks(kv_p, bs)
    lay = vllm_ops.subblock_layout(D, preset, bs)
    k8 = torch.randn((8, Hk, D), generator=g, dtype=torch.float32).to(dev)
    v8 = torch.randn((8, Hk, D), generator=g, dtype=torch.float32).to(dev)
    k8[5] = 1000.0  # >100x outlier in 8-tok partial subblock
    vllm_ops._compute_full_subblock_dc(
        k8, v8, kv_p4, torch.arange(8, device=dev, dtype=torch.int64), bs, bs, lay
    )
    kmu0, kmu1 = lay["k_mu"]
    mu_p8 = kv_p4[0, 0, :, kmu0:kmu1].contiguous().view(torch.float16).float()
    assert mu_p8.norm(dim=-1).max().item() < 10.0, "Step B 8-tok partial corrupted by 100x outlier!"


def test_class_c_d_e_kv_sharing_positional_fallback_and_gemma4_page_size(monkeypatch):
    """Class C1/C3 + D1/D2/D4 + E1/E2:
    - C1: is_absorbed_rv_enabled(kv_share_layer) == False even with GIGAKV_ABSORBED_RV=1
    - D1: positional args to Attention.__init__ caught by bind_partial
    - D2: logits_soft_cap / alibi_slopes / CROSS_ATTENTION downgraded to 'auto'
    - D4: AttentionGroup.create_metadata_builders maps FP8_E4M3/FP8_E5M2
    - E1/E2: Gemma-4 (D=256 Hk=8 + D=512 Hk=4) avoids 137x lcm(2208, 2192) blowup
             in BOTH _compute_hybrid_effective_page_size AND _align_heterogeneous_kv_block_size."""
    # C1: late-bound kv_sharing_target_layer_name beats GIGAKV_ABSORBED_RV=1
    monkeypatch.setenv("GIGAKV_ABSORBED_RV", "1")
    late_layer = SimpleNamespace(kv_sharing_target_layer_name="model.layers.0.self_attn")
    assert vllm_ops.is_absorbed_rv_enabled(late_layer) is False
    late_via_impl = SimpleNamespace(impl=SimpleNamespace(kv_sharing_target_layer_name="model.layers.0.self_attn"))
    assert vllm_ops.is_absorbed_rv_enabled(late_via_impl) is False
    monkeypatch.delenv("GIGAKV_ABSORBED_RV", raising=False)

    # D1/D2/D4/E1/E2 with lightweight mocked vLLM modules
    seen_pos_dtypes: list[object] = []
    seen_sel_dtypes: list[object] = []
    seen_mb_dtypes: list[object] = []
    seen_hetero_bytes: list[int] = []

    class _FakeAttention:
        def __init__(
            self, num_heads, head_size, scale, num_kv_heads=None,
            alibi_slopes=None, cache_config=None, logits_soft_cap=None, attn_type="DECODER",
        ):
            seen_pos_dtypes.append(getattr(cache_config, "cache_dtype", None))

    class _FakeEnumMember:
        def __init__(self, name: str, path: str) -> None:
            self.name = name
            self._value_ = path

        def get_path(self) -> str:
            return self._value_

    class _FakeEnum:
        @classmethod
        def register(cls, name: str, path: str):
            m = _FakeEnumMember(name, path)
            setattr(cls, name, m)
            return m

    class _FakeCudaPlatformBase:
        @classmethod
        def get_attn_backend_cls(cls, selected_backend, attn_selector_config, *args, **kwargs):
            seen_sel_dtypes.append(attn_selector_config.kv_cache_dtype)
            return selected_backend.get_path() if selected_backend is not None else "FLASH_ATTN"

    class _FakePlatform:
        @classmethod
        def _align_heterogeneous_kv_block_size(cls, vllm_config, backend_cls):
            assert backend_cls is _FakeGiga4B4B
            probe = _FakeSpec(block_size=1, num_kv_heads=8, head_size=256)
            seen_hetero_bytes.append(int(backend_cls.customize_spec(probe).page_size_bytes))
            return 64

    class _FakeAttentionGroup:
        def __init__(self, backend, layer_names, kv_cache_spec):
            self.backend = backend
            self.layer_names = layer_names
            self.kv_cache_spec = kv_cache_spec

        def create_metadata_builders(self, vllm_config, device):
            seen_mb_dtypes.append(vllm_config.cache_config.cache_dtype)

    @dataclass
    class _FakeSpec:
        block_size: int = 1
        num_kv_heads: int = 8
        head_size: int = 256
        dtype: torch.dtype = torch.uint8
        kv_quant_mode: object = None
        state_content_bytes: int | None = None
        page_size_padded: int | None = None

        @property
        def page_size_bytes(self) -> int:
            if self.state_content_bytes is not None:
                return int(self.block_size * self.num_kv_heads * self.state_content_bytes)
            return int(self.block_size * self.num_kv_heads * self.head_size * 2 * self.dtype.itemsize)

    class _FakeGiga4B4B:
        @classmethod
        def customize_spec(cls, spec):
            ss = vllm_ops.slot_size(spec.head_size, "giga_4b4b", block_size=64)
            return replace(spec, state_content_bytes=ss)

    def _pkg(name: str):
        m = types.ModuleType(name)
        m.__path__ = []
        return m

    class _NullCtx:
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    mods = {
        "vllm": _pkg("vllm"),
        "vllm.attention": _pkg("vllm.attention"),
        "vllm.attention.layer": types.ModuleType("vllm.attention.layer"),
        "vllm.config": _pkg("vllm.config"),
        "vllm.config.vllm": types.ModuleType("vllm.config.vllm"),
        "vllm.platforms": _pkg("vllm.platforms"),
        "vllm.platforms.cuda": types.ModuleType("vllm.platforms.cuda"),
        "vllm.platforms.interface": types.ModuleType("vllm.platforms.interface"),
        "vllm.utils": _pkg("vllm.utils"),
        "vllm.utils.torch_utils": types.ModuleType("vllm.utils.torch_utils"),
        "vllm.v1": _pkg("vllm.v1"),
        "vllm.v1.attention": _pkg("vllm.v1.attention"),
        "vllm.v1.attention.backends": _pkg("vllm.v1.attention.backends"),
        "vllm.v1.attention.backends.registry": types.ModuleType("vllm.v1.attention.backends.registry"),
        "vllm.v1.kv_cache_interface": types.ModuleType("vllm.v1.kv_cache_interface"),
        "vllm.v1.worker": _pkg("vllm.v1.worker"),
        "vllm.v1.worker.utils": types.ModuleType("vllm.v1.worker.utils"),
    }
    mods["vllm.attention.layer"].Attention = _FakeAttention
    mods["vllm.config.vllm"].set_current_vllm_config = lambda cfg: _NullCtx()
    mods["vllm.platforms.cuda"].CudaPlatformBase = _FakeCudaPlatformBase
    mods["vllm.platforms.interface"].Platform = _FakePlatform
    mods["vllm.utils.torch_utils"].STR_DTYPE_TO_TORCH_DTYPE = {"fp8_e4m3": torch.float8_e4m3fn}
    mods["vllm.v1.attention.backends.registry"].AttentionBackendEnum = _FakeEnum
    mods["vllm.v1.kv_cache_interface"].AttentionSpec = _FakeSpec
    mods["vllm.v1.kv_cache_interface"].get_kv_quant_mode = lambda dt: SimpleNamespace(name=str(dt).upper())
    mods["vllm.v1.worker.utils"].AttentionGroup = _FakeAttentionGroup
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)

    fake_vab = types.ModuleType("gigakv.vllm_attn_backend")
    fake_vab.MANIFOLD_BACKEND_CLASSES = {"giga_4b4b": _FakeGiga4B4B}
    monkeypatch.setitem(sys.modules, "gigakv.vllm_attn_backend", fake_vab)
    monkeypatch.setattr(plugin, "have_vllm", lambda: True)
    plugin.reset_registration()
    try:
        plugin.register(force=True)

        # D1: POSITIONAL args to Attention.__init__ (alibi_slopes + cache_config passed positionally!)
        cc = SimpleNamespace(cache_dtype="giga_4b4b")
        _FakeAttention(8, 128, 0.1, 2, [0.5], cc)  # positional alibi_slopes & cache_config
        assert seen_pos_dtypes[-1] == "auto"
        assert cc.cache_dtype == "giga_4b4b"  # original untouched

        # D2: logits_soft_cap, alibi_slopes, CROSS_ATTENTION downgrade selector to 'auto'
        for sel in (
            SimpleNamespace(kv_cache_dtype="giga_4b4b", logits_soft_cap=30.0),
            SimpleNamespace(kv_cache_dtype="giga_4b4b", alibi_slopes=[0.25]),
            SimpleNamespace(kv_cache_dtype="giga_4b4b", attn_type="CROSS_ATTENTION"),
        ):
            assert _FakeCudaPlatformBase.get_attn_backend_cls(None, sel) == "FLASH_ATTN"
            assert seen_sel_dtypes[-1] == "auto"

        # D4: AttentionGroup.create_metadata_builders maps FP8_PER_TENSOR -> fp8_e4m3 & FP8_E5M2 -> fp8_e5m2
        fi_be = SimpleNamespace(get_name=lambda: "FLASHINFER", is_ssm=lambda: False)
        vc_mb = SimpleNamespace(cache_config=SimpleNamespace(cache_dtype="giga_4b4b"))
        g1 = _FakeAttentionGroup(fi_be, [], SimpleNamespace(kv_quant_mode=SimpleNamespace(name="FP8_PER_TENSOR")))
        g2 = _FakeAttentionGroup(fi_be, [], SimpleNamespace(kv_quant_mode=SimpleNamespace(name="FP8_E5M2")))
        g1.create_metadata_builders(vc_mb, "cpu")
        g2.create_metadata_builders(vc_mb, "cpu")
        assert seen_mb_dtypes == ["fp8_e4m3", "fp8_e5m2"]

        # E1/E2: Gemma-4 (D=256 Hk=8 -> 2208 B/t + D=512 Hk=4 -> 2192 B/t) avoids 137x lcm(2208, 2192) = 302496!
        gemma4_vc = SimpleNamespace(
            cache_config=SimpleNamespace(cache_dtype="giga_4b4b"),
            parallel_config=SimpleNamespace(tensor_parallel_size=1),
            speculative_config=None,
            model_config=SimpleNamespace(
                use_mla=False,
                dtype=torch.bfloat16,
                get_num_kv_heads=lambda pc: 8,
                get_head_size=lambda: 256,
                hf_text_config=SimpleNamespace(
                    global_head_dim=512, num_global_key_value_heads=4
                ),
            ),
        )
        eff_g4 = plugin._compute_hybrid_effective_page_size(gemma4_vc, "giga_4b4b", _FakeGiga4B4B)
        assert eff_g4 == 2208, f"Expected B_max=2208 (<0.8% pad), got {eff_g4} (lcm blowup!)"
        _FakePlatform._align_heterogeneous_kv_block_size(gemma4_vc, _FakeGiga4B4B)
        assert seen_hetero_bytes == [2208]
    finally:
        plugin.reset_registration()
