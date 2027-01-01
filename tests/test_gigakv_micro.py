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
    assert layout.DEFAULT_PRESET == "giga_4b4b"
    assert serve.DEFAULT_DTYPE == "giga_4b4b"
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

    # On sm >= 89, 4b4b and 2b2b auto-enable FP8-MMA at m_act=8 (G=8 single-token decode!)
    assert vllm_ops._should_use_fp8_mma(p4, dev, tile_t=64, m_act=8, supports_fp8_hw=True) is True
    assert vllm_ops._should_use_fp8_mma(p4, dev, tile_t=32, m_act=1, supports_fp8_hw=True) is True
    assert vllm_ops._should_use_fp8_mma(p2, dev, tile_t=64, m_act=8, supports_fp8_hw=True) is True
    # Tile < 32 or sm < 89 -> False
    assert vllm_ops._should_use_fp8_mma(p4, dev, tile_t=16, m_act=8, supports_fp8_hw=True) is False
    assert vllm_ops._should_use_fp8_mma(p4, dev, tile_t=64, m_act=8, supports_fp8_hw=False) is False

    # 5b5b stays on tuned FP16-MMA by default, enables on GIGAKV_5B_FP8_MMA=1
    assert vllm_ops._should_use_fp8_mma(p5, dev, tile_t=64, m_act=8, supports_fp8_hw=True) is False
    monkeypatch.setenv("GIGAKV_5B_FP8_MMA", "1")
    assert vllm_ops._should_use_fp8_mma(p5, dev, tile_t=64, m_act=8, supports_fp8_hw=True) is True


def test_splitk_direct_out_dtype_and_sm90_num_stages(monkeypatch):
    """Verify `_launch_splitk` allocates direct `out_dtype` on `ns==1, absorbed_rv=True`
    and passes `num_stages=3` on `sm90`/`sm100`."""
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

    B, q_len, Hq, Hk, D = 1, 1, 8, 2, 128
    block_size = 64
    preset = vllm_ops.get_manifold_preset("giga_4b4b")
    ss = vllm_ops.slot_size(D, preset, block_size)
    kv_cache = torch.zeros((2, block_size, Hk, ss), dtype=torch.uint8)
    q_rot = torch.randn((B, q_len, Hq, D), dtype=torch.bfloat16)
    bt = torch.zeros((B, 2), dtype=torch.int32)
    sl = torch.tensor([64], dtype=torch.int32)
    R = vllm_ops.build_rht_matrix(D, "cpu")

    # Case A: ns=1, absorbed_rv=True, sinks=None -> direct bfloat16 mid_o + num_stages=3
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
    assert info["kv_cache_dtype"] == "giga_4b4b"
    assert env["VLLM_MANIFOLD_AUTO_DEMOTE"] == "0"
    assert env["GIGAKV_AUTO_ABSORB_RV"] == "1"
    assert env["GIGAKV_DTYPE"] == "giga_4b4b"

    # Override with giga_5b5b
    env5: dict[str, str] = {}
    info5 = plugin.apply_profile("enterprise", environ=env5, kv_cache_dtype_override="giga_5b5b")
    assert info5["kv_cache_dtype"] == "giga_5b5b"
    assert env5["GIGAKV_DTYPE"] == "giga_5b5b"
    assert env5["VLLM_MANIFOLD_AUTO_DEMOTE"] == "0"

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
    assert "--kv-cache-dtype giga_4b4b" in out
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
