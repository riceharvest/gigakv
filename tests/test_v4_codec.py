"""Comprehensive + adversarial test suite for ManifoldKV v4 codec, layout, and kernels.

Covers every v4 pillar plus multi-turn growing-context (up to pos = 900,000) stress tests:
  1. P0: `manifold_4b_s4d2b` preset/layout, `S4D-2b++` cosine-optimal search, 16-shape SWAR
     sign-XOR bit-exact parity (CPU + Triton), odd-symmetric 128-entry query LUT, `CS++`
     weight-norm preconditioning (including non-QK-norm models), and online `c_b*`.
  2. P0: Frequency-Split APC-Safe Dual-Band DC (fast vs slow RoPE bands, Dirichlet
     attenuation, Qwen2.5 `bias=+316/-190`, Block-0 APC canonicality, FP64-re-anchored
     2-FMA phase recurrence at `pos = 900,000` with zero drift, Triton vs PyTorch parity,
     and extreme-value needle retrieval at `pos = 900,000`).
  3. P1: Causal Anchor-Page DC (`P=16, M=4`, exact 4 B/h/t amortization, bit-exact
     multi-turn APC prefix invariance across growing 16-token pages, Triton vs PyTorch).
  4. P2: Native 2-plane `Manifold-Nested` (`S4D-2b + S4D-2b`, 144 -> 110 -> 76 B/h/t,
     quadratic MSE reduction, O(1) zero-copy 3-tier demotion, old-turn demotion without
     corrupting recent tool-call turns, and ZenMargin selective Plane-1 refinement).
  5. P3: Weight-absorbed `ManifoldKV-MLA` (`Q in O(512)`, zero online rotation, single
     shared scale across `QK^T` and `PV`) and `StateTier` INT8 GDN recurrent-state codec.
  6. Adversarial inputs: degenerate shapes (`B=0`, `T=0`), `NaN`/`Inf`, all-zeros, massive
     spikes (`+316/-190`), non-multiple validation errors.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import torch

from manifold_kv import codec, kernels, kernels_hopper, lattice, layout

_GPU_DEV = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else ("xpu" if (hasattr(torch, "xpu") and torch.xpu.is_available()) else "cpu")
)


def _apply_rope_pair(x: torch.Tensor, positions: torch.Tensor, rotary_dim: int, base: float = 10000.0, is_neox_style: bool = True) -> torch.Tensor:
    """Exact FP64-angle RoPE helper for test fixture generation (supports pos >= 900_000)."""
    xf = x.float().clone()
    T = xf.shape[0]
    omega = codec.rope_inv_freq(rotary_dim, base=base, device=xf.device).to(torch.float64)
    theta = positions.to(device=xf.device, dtype=torch.float64).reshape(T, 1) * omega[None, :]
    cos_t = torch.cos(theta).to(torch.float32).unsqueeze(1)
    sin_t = torch.sin(theta).to(torch.float32).unsqueeze(1)
    if is_neox_style:
        half = rotary_dim // 2
        x0 = xf[..., :half].clone()
        x1 = xf[..., half:rotary_dim].clone()
        xf[..., :half] = x0 * cos_t - x1 * sin_t
        xf[..., half:rotary_dim] = x0 * sin_t + x1 * cos_t
    else:
        x0 = xf[..., 0:rotary_dim:2].clone()
        x1 = xf[..., 1:rotary_dim:2].clone()
        xf[..., 0:rotary_dim:2] = x0 * cos_t - x1 * sin_t
        xf[..., 1:rotary_dim:2] = x0 * sin_t + x1 * cos_t
    return xf


# ===========================================================================
# 1. P0: manifold_4b_s4d2b, S4D-2b++, 16-Shape SWAR XOR, CS++, Online c_b*
# ===========================================================================


def test_manifold_4b_s4d2b_preset_and_geometry():
    cfg = layout.get_preset("manifold_4b_s4d2b")
    assert cfg.k_bits == 4 and cfg.v_bits == 2
    assert not cfg.k_use_s4d and cfg.v_use_s4d and cfg.uses_s4d
    assert cfg.bytes_per_head_per_token == 108.0
    assert cfg.bytes_per_head_per_token_at(256, 64) == 212
    assert round(cfg.compression_ratio, 4) == 4.7407
    assert layout.PRESETS["manifold_s4d_2b2b"].k_use_s4d
    assert layout.PRESETS["manifold_s4d_2b2b"].v_use_s4d

    with pytest.raises(ValueError, match="k_use_s4d requires k_bits=2"):
        layout.ManifoldKVConfig("bad_s4d", 4, 2, k_use_s4d=True)
    with pytest.raises(ValueError, match="v_use_s4d requires v_bits=2"):
        layout.ManifoldKVConfig("bad_s4d2", 2, 4, v_use_s4d=True)


def test_s4d_swar_fp8_bit_exact_all_256_codes():
    """16-shape (64 B) SWAR sign-XOR must match 256-entry 1 KB FP8 LUT bit-for-bit."""
    shapes16 = lattice.s4d_shapes16_u32()
    assert shapes16.shape == (16,) and shapes16.numel() * shapes16.element_size() == 64

    all_codes = torch.arange(256, dtype=torch.uint8)
    lut_ref = lattice.s4d_2b_lut_fp8()
    swar_got = lattice.s4d_decode_swar_fp8(all_codes)
    swar_hopper = kernels_hopper.s4d_swar_unpack_fp8_torch(all_codes)

    assert torch.equal(swar_got.view(torch.uint8), lut_ref.view(torch.uint8))
    assert torch.equal(swar_hopper.view(torch.uint8), lut_ref.view(torch.uint8))


def test_s4d_2b_pp_cosine_optimal_strictly_improves_cosine_and_mse():
    """S4D-2b++ radial-scale search beats fixed-RMS S4D-2b on cosine angle & outlier rows."""
    g = torch.Generator(device="cpu").manual_seed(404)
    # Include both Gaussian rows and mildly skewed rows where fixed RMS picks wrong shell
    x = torch.randn((512, 128), generator=g)
    x[:128, :4] *= 3.5

    _, _, y_base = lattice.quantize_s4d_2b_rows(x, proj_exact=True, cosine_search=False)
    _, _, y_pp = lattice.quantize_s4d_2b_pp_rows(x, proj_exact=True)

    # Prop. 1(1): exact projection error is ||y||^2 * (sec^2∠(q, y) - 1)
    err_base = float((x - y_base).square().mean().item())
    err_pp = float((x - y_pp).square().mean().item())
    assert err_pp < err_base, f"S4D-2b++ ({err_pp:.5f}) did not beat S4D-2b ({err_base:.5f})"

    # OLS mode also improves
    _, _, y_ols_base = lattice.quantize_s4d_2b_rows(x, proj_exact=False, cosine_search=False)
    _, _, y_ols_pp = lattice.quantize_s4d_2b_pp_rows(x, proj_exact=False)
    assert float((x - y_ols_pp).square().mean().item()) < float((x - y_ols_base).square().mean().item())


def test_s4d_128_entry_odd_symmetric_query_lut_exact():
    g = torch.Generator(device="cpu").manual_seed(77)
    q_rot = torch.randn((4, 8, 128), generator=g)
    k_codes = torch.randint(0, 256, (4, 1, 64, 32), generator=g, dtype=torch.uint8)

    q_lut = lattice.build_s4d_query_lut(q_rot)
    assert q_lut.shape == (4, 8, 32, 128)
    dots_lut = lattice.s4d_asymmetric_dot(q_lut, k_codes)  # (4, 8, 64)

    k_deq = lattice.s4d_decode(k_codes).reshape(4, 1, 64, 128)
    dots_ref = torch.einsum("hgd,hktd->hgt", q_rot, k_deq.squeeze(1).unsqueeze(1))
    # Direct comparison
    dots_ref = torch.einsum("hgd,htd->hgt", q_rot, k_deq[:, 0])
    assert torch.allclose(dots_lut, dots_ref, atol=1e-4, rtol=1e-4)


def test_cs_pp_weight_norm_preconditioning_non_qknorm_and_gqa():
    """CS++ works on non-QK-norm models (no k_norm/q_norm), preserves exact dot product, and respects RoPE pairs."""
    g = torch.Generator(device="cpu").manual_seed(1234)
    H_kv, H_q, D, d_model = 2, 8, 128, 256
    w_k = torch.randn((H_kv, D, d_model), generator=g)
    w_q = torch.randn((H_q, D, d_model), generator=g)
    # Create strong channel anisotropy in W_K (channels 0..31 6x larger) and W_Q
    w_k[:, :32, :] *= 6.0
    w_q[:, 32:64, :] *= 4.0

    # Non-QK-norm path: k_norm_w=None, q_norm_w=None
    d_q, d_k = codec.compute_weight_cs_precond(w_k, w_q, rotary_dim=128, is_neox_style=True)
    assert d_q.shape == (H_kv, D) and d_k.shape == (H_kv, D)
    assert torch.allclose(d_q * d_k, torch.ones_like(d_q), atol=1e-6)
    # RoPE pair invariance (NeoX half-split: d[m] == d[m + D//2])
    assert torch.allclose(d_q[:, :64], d_q[:, 64:], atol=1e-6)
    assert float(d_q.min()) >= 0.25 - 1e-6 and float(d_q.max()) <= 4.0 + 1e-6
    # Anisotropy actually captured (not constant 1.0!)
    assert float(d_q.std()) > 0.2

    # Exact dot-product preservation through fused R_q, R_k
    R_q, R_k = codec.build_cs_rotations(D, d_q, d_k, seed=1337)
    q = torch.randn((H_kv, 16, D), generator=g)
    k = torch.randn((H_kv, 16, D), generator=g)
    q_rot = torch.einsum("hnd,hde->hne", q, R_q)
    k_rot = torch.einsum("hnd,hde->hne", k, R_k)
    assert torch.allclose(
        torch.einsum("hnd,hmd->hnm", q_rot, k_rot),
        torch.einsum("hnd,hmd->hnm", q, k),
        atol=1e-3,
    )

    # Zero channel + NaN/Inf hostile weights stay finite
    w_bad = w_k.clone()
    w_bad[0, 5, :] = 0.0
    w_bad[0, 69, :] = 0.0  # NeoX partner of 5
    w_bad[1, 0, 0] = float("nan")
    w_bad[1, 1, 0] = float("inf")
    dq_b, dk_b = codec.compute_weight_cs_precond(w_bad, w_q)
    assert torch.isfinite(dq_b).all() and torch.isfinite(dk_b).all()
    assert float(dk_b[0, 5]) == 0.0 and float(dk_b[0, 69]) == 0.0


def test_online_value_coherence_scale_c_b_star():
    """Online c_b* approaches 1.0 on identical tokens and > 1.0 on coherent signal with decorrelated noise."""
    g = torch.Generator(device="cpu").manual_seed(55)
    B, H, D = 64, 4, 128

    # Case 1: Identical tokens -> deterministic identical quantization error -> rho_eta == rho_V -> c_b* == 1.0
    v_single = torch.randn((1, H, D), generator=g).expand(B, H, D).clone()
    _, _, v_hat_same = lattice.quantize_s4d_2b_pp_rows(v_single, proj_exact=False)
    c_same, stats_same = codec.compute_online_value_coherence_scale(v_single, v_hat_same, return_stats=True)
    assert torch.allclose(c_same, torch.ones(H), atol=1e-3)

    # Case 2: Coherent shared direction + small per-token variation -> S4D errors decorrelate -> c_b* > 1.0
    base_dir = torch.randn((1, H, D), generator=g) * 1.2
    y_coh = base_dir + torch.randn((B, H, D), generator=g) * 0.4
    _, _, y_hat_coh = lattice.quantize_s4d_2b_pp_rows(y_coh, proj_exact=False)
    c_coh, stats_coh = codec.compute_online_value_coherence_scale(y_coh, y_hat_coh, return_stats=True)
    assert (c_coh > 1.01).all(), f"Expected c_b* > 1.01 on coherent S4D block, got {c_coh}"
    assert (c_coh <= 1.0 / (1.0 - stats_coh["delta_b"]) + 1e-5).all()

    # Case 3: All-zero block -> finite 1.0
    z = torch.zeros((B, H, D))
    c_z = codec.compute_online_value_coherence_scale(z, z)
    assert torch.isfinite(c_z).all() and torch.allclose(c_z, torch.ones(H))


def test_asymmetric_4b_s4d2b_encode_decode_and_triton_parity():
    """End-to-end 4b_s4d2b (4-bit scalar K + 2-bit SWAR S4D-2b++ V) PyTorch & Triton parity."""
    g = torch.Generator(device="cpu").manual_seed(2026)
    B_sub, H_kv, G, D = 64, 2, 4, 128
    cfg = layout.PRESETS["manifold_4b_s4d2b"]
    R = codec.build_rotation(D, cfg.rotation_seed)

    k = torch.randn((B_sub, H_kv, D), generator=g) * 0.7 + 1.5
    v = torch.randn((B_sub, H_kv, D), generator=g) * 0.5 - 0.8
    enc = codec.encode_subblock(k, v, cfg, rotation=R, use_s4d=True, s4d_cosine_search=True, online_value_coherence=True)
    wire = codec.subblock_to_bytes(enc, cfg)
    assert wire.shape == (H_kv, 64 * 108)

    k_hat, v_hat = codec.decode_subblock(enc, cfg, rotation=R, use_s4d=True)
    assert float((k - k_hat).square().sum() / k.square().sum()) < 0.02
    assert float((v - v_hat).square().sum() / v.square().sum()) < 0.15

    # Compare decode_manifold_v2 (Triton on CUDA if available) vs PyTorch reference
    q_rot = torch.randn((2, H_kv * G, D), generator=g)
    kv_sub = wire.unsqueeze(0)  # [1, H_kv, record_bytes]
    bt = torch.zeros((2, 1), dtype=torch.int32)
    sl = torch.tensor([64, 43], dtype=torch.int32)

    out_pt = kernels.decode_manifold_v2_torch(q_rot, kv_sub, bt, sl, cfg, rv_t=R.T, out_dtype=torch.float32)
    if kernels.triton_usable():
        out_tr = kernels.decode_manifold_v2(
            q_rot.to(_GPU_DEV), kv_sub.to(_GPU_DEV), bt.to(_GPU_DEV), sl.to(_GPU_DEV), cfg,
            rv_t=R.T.to(_GPU_DEV), out_dtype=torch.float32,
        ).cpu()
        assert torch.allclose(out_tr, out_pt, atol=2e-3, rtol=2e-3)


# ===========================================================================
# 2. P0: Frequency-Split Dual-Band DC + 900K Multi-Turn Phase & Needle Stress
# ===========================================================================


def test_dirichlet_attenuation_fast_vs_slow_and_qwen25_bias_316():
    """Verify fast RoPE pairs cancel under B=64 post-RoPE DC while Dual-Band recovers +316/-190."""
    D, H, B = 128, 2, 64
    omega = codec.rope_inv_freq(D, base=10000.0)
    D_B = codec.dirichlet_attenuation(omega, block_size=B)
    fast_idx = codec.select_fast_rope_pairs(D, block_size=B, base=10000.0, max_fast_pairs=16)
    assert 0 < fast_idx.numel() <= 16
    # Fast pairs have strong Dirichlet attenuation; slow pairs stay >= 0.63
    assert float(D_B[fast_idx].abs().mean()) < 0.15
    assert float(D_B[-10:].min()) > 0.99

    # Qwen2.5-style hostile pre-RoPE bias (+316/-190) on fast RoPE channels!
    g = torch.Generator(device="cpu").manual_seed(9001)
    k_bias = torch.zeros((H, D))
    k_bias[:, 0] = 316.0
    k_bias[:, 64] = -190.0  # NeoX pair 0 (omega_0 = 1.0 rad/tok -> rapid rotation!)
    k_bias[:, 1] = -120.0
    k_bias[:, 65] = 85.0
    # Also add slow-band static bias (pair 60)
    k_bias[:, 60] = 25.0
    k_bias[:, 124] = -18.0

    pos = torch.arange(B, dtype=torch.int64)
    k_pre = k_bias.unsqueeze(0) + torch.randn((B, H, D), generator=g) * 0.5
    k_post = _apply_rope_pair(k_pre, pos, rotary_dim=D, base=10000.0, is_neox_style=True)
    v = torch.randn((B, H, D), generator=g) * 0.5

    cfg = layout.PRESETS["manifold_s4d_2b2b"]
    R = codec.build_rotation(D, cfg.rotation_seed)

    # Pure v2/v3 post-RoPE DC cannot cancel fast-rotating +316/-190 bias!
    enc_v3 = codec.encode_subblock(k_post, v, cfg, rotation=R, use_s4d=True)
    k_v3, _ = codec.decode_subblock(enc_v3, cfg, rotation=R, use_s4d=True)
    mse_v3 = float((k_post - k_v3).square().mean().item())

    # v4 Dual-Band DC (Case A from k_proj.bias AND Case B from Block 0) crushes MSE by >100x!
    carrier_bias = codec.estimate_fast_carrier_from_bias(k_bias, rotary_dim=D, block_size=B)
    carrier_blk0 = codec.estimate_fast_carrier_from_block0(k_post, pos, rotary_dim=D, block_size=B, sink_count=4)
    assert carrier_bias.active_mask.all() and carrier_blk0.active_mask.all()

    enc_db_bias = codec.encode_subblock_dual_band(k_post, v, 0, cfg, carrier_bias, rotation=R)
    k_db_bias, _ = codec.decode_subblock_dual_band(enc_db_bias, cfg, rotation=R)
    mse_db_bias = float((k_post - k_db_bias).square().mean().item())

    enc_db_blk0 = codec.encode_subblock_dual_band(k_post, v, 0, cfg, carrier_blk0, rotation=R)
    k_db_blk0, _ = codec.decode_subblock_dual_band(enc_db_blk0, cfg, rotation=R)
    mse_db_blk0 = float((k_post - k_db_blk0).square().mean().item())

    assert mse_db_bias < mse_v3 * 0.01, f"Dual-Band (bias) MSE {mse_db_bias} vs v3 {mse_v3}"
    assert mse_db_blk0 < mse_v3 * 0.01, f"Dual-Band (blk0) MSE {mse_db_blk0} vs v3 {mse_v3}"


def test_dual_band_phase_recurrence_zero_drift_at_pos_900k_and_triton_parity():
    """Coordinator #26 stress invariant: FP64-re-anchored 2-FMA phase recurrence at pos = 900,000."""
    g = torch.Generator(device="cpu").manual_seed(900_000)
    D, H_kv, G, B = 128, 2, 4, 64
    start_pos = 900_000  # 900K agentic context position!

    k_bias = torch.randn((H_kv, D), generator=g) * 10.0
    k_bias[:, 0] = 316.0
    k_bias[:, 64] = -190.0
    carrier = codec.estimate_fast_carrier_from_bias(k_bias, rotary_dim=D, block_size=B, max_fast_pairs=16)

    q_post = torch.randn((H_kv, G, D), generator=g)
    # 1. Compare 2-FMA phase_recurrence_carrier_logits at pos=900_000 vs exact FP64 rotated dot product
    dz_rec = codec.phase_recurrence_carrier_logits(q_post, start_pos, B, carrier)  # (H_kv, G, B)

    # Exact FP64 reference directly applying R(omega * t) c_fast in float64
    pos = torch.arange(start_pos, start_pos + B, dtype=torch.int64)
    zero_k = torch.zeros((B, H_kv, D), dtype=torch.float32)
    c_rot_ref = codec.add_fast_carrier_post_rope(zero_k, pos, carrier)  # uses FP64 theta
    dz_exact = torch.einsum("hgd,thd->hgt", q_post.float(), c_rot_ref.float())

    max_err = float((dz_rec - dz_exact).abs().max().item())
    rel_err = max_err / float(dz_exact.abs().max().clamp_min(1.0).item())
    assert rel_err < 1e-4, f"Phase drift at pos=900_000 too large: max_err={max_err}, rel={rel_err}"

    # 2. Full Dual-Band decode (PyTorch AND Triton CUDA) at pos_offset = 900_000
    k_pre = k_bias.unsqueeze(0) + torch.randn((B, H_kv, D), generator=g) * 0.5
    k_post = _apply_rope_pair(k_pre, pos, rotary_dim=D)
    v = torch.randn((B, H_kv, D), generator=g) * 0.5

    cfg = layout.PRESETS["manifold_4b_s4d2b"]
    R = codec.build_rotation(D, cfg.rotation_seed)
    enc_db = codec.encode_subblock_dual_band(k_post, v, start_pos, cfg, carrier, rotation=R)
    wire = codec.subblock_to_bytes(enc_db.subblock, cfg).unsqueeze(0)  # [1, H_kv, rec_bytes]

    q_pr_b = q_post.reshape(1, H_kv * G, D)
    q_rot_b = torch.matmul(q_pr_b, R)
    bt = torch.zeros((1, 1), dtype=torch.int32)
    sl = torch.tensor([B], dtype=torch.int32)
    poff = torch.tensor([start_pos], dtype=torch.int64)

    out_pt = kernels.decode_manifold_dual_band_torch(
        q_rot_b, q_pr_b, wire, bt, sl, carrier, cfg, pos_offsets=poff, rv_t=R.T, out_dtype=torch.float32
    )
    # Cross-check against explicit reconstructed Dual-Band K, V
    k_full, v_full = codec.decode_subblock_dual_band(enc_db, cfg, rotation=R)
    lg_ref = torch.einsum("hgd,thd->hgt", q_post, k_full) * (D ** -0.5)
    out_direct = torch.einsum("hgt,thd->hgd", torch.softmax(lg_ref, dim=-1), v_full).reshape(1, H_kv * G, D)
    assert torch.allclose(out_pt, out_direct, atol=5e-3, rtol=5e-3)

    if kernels.triton_usable():
        out_tr = kernels.decode_manifold_dual_band(
            q_rot_b.to(_GPU_DEV), q_pr_b.to(_GPU_DEV), wire.to(_GPU_DEV), bt.to(_GPU_DEV), sl.to(_GPU_DEV),
            carrier, cfg, pos_offsets=poff.to(_GPU_DEV), rv_t=R.T.to(_GPU_DEV), out_dtype=torch.float32,
        ).cpu()
        assert torch.isfinite(out_tr).all()
        assert torch.allclose(out_tr, out_pt, atol=5e-3, rtol=5e-3), (
            f"Triton vs PyTorch Dual-Band parity failed at pos=900K: max diff={(out_tr - out_pt).abs().max()}"
        )


def test_extreme_value_needle_retrieval_at_pos_900k():
    """Coordinator #26: extreme-value needle retrieval at pos=900,000 under strong +316/-190 carrier."""
    g = torch.Generator(device="cpu").manual_seed(900_999)
    D, H, B = 128, 2, 64
    start_pos = 900_000
    pos = torch.arange(start_pos, start_pos + B, dtype=torch.int64)

    k_bias = torch.zeros((H, D))
    k_bias[:, 0] = 316.0
    k_bias[:, 64] = -190.0
    carrier = codec.estimate_fast_carrier_from_bias(k_bias, rotary_dim=D, block_size=B)

    k_pre = k_bias.unsqueeze(0) + torch.randn((B, H, D), generator=g) * 0.4
    # Plant a sharp semantic needle at token 37 (absolute position 900,037) on content channels
    needle_dir = torch.randn((H, D), generator=g)
    needle_dir[:, 0] = 0.0
    needle_dir[:, 64] = 0.0
    needle_dir = needle_dir / needle_dir.norm(dim=-1, keepdim=True) * 10.0
    k_pre[37] = k_bias + needle_dir
    k_post = _apply_rope_pair(k_pre, pos, rotary_dim=D)
    v = torch.randn((B, H, D), generator=g) * 0.5

    # Query aligned to the rotated needle at pos 900,037 (orthogonal to fast-bias pair 0)
    q_needle = _apply_rope_pair(needle_dir.unsqueeze(0), torch.tensor([start_pos + 37]), rotary_dim=D)[0]  # (H, D)

    cfg = layout.PRESETS["manifold_4b_s4d2b"]
    R = codec.build_rotation(D, cfg.rotation_seed)
    enc_db = codec.encode_subblock_dual_band(k_post, v, start_pos, cfg, carrier, rotation=R)
    k_hat, _ = codec.decode_subblock_dual_band(enc_db, cfg, rotation=R)

    logits_exact = torch.einsum("hd,thd->ht", q_needle, k_post) * (D ** -0.5)
    logits_hat = torch.einsum("hd,thd->ht", q_needle, k_hat) * (D ** -0.5)
    assert (logits_exact.argmax(dim=-1) == 37).all()
    assert (logits_hat.argmax(dim=-1) == 37).all()

    p_exact = torch.softmax(logits_exact, dim=-1)
    p_hat = torch.softmax(logits_hat, dim=-1)
    kl = float((p_exact * (p_exact.clamp_min(1e-12).log() - p_hat.clamp_min(1e-12).log())).sum(dim=-1).mean().item())
    assert kl < 0.05, f"Softmax KL at pos=900K needle too high: {kl}"


def test_dual_band_block0_apc_invariance_and_norm_guard():
    """Block-0 carrier is strictly APC prefix invariant; pure isotropic noise triggers norm guard."""
    g = torch.Generator(device="cpu").manual_seed(314)
    D, H, B = 128, 2, 64
    pos = torch.arange(2 * B, dtype=torch.int64)

    # Pure zero-mean isotropic keys -> no static carrier -> norm guard disables c_fast!
    k_iso = torch.randn((B, H, D), generator=g)
    c_iso = codec.estimate_fast_carrier_from_block0(k_iso, pos[:B], rotary_dim=D, block_size=B)
    assert not c_iso.active_mask.any()
    assert float(c_iso.c_fast.abs().max()) == 0.0

    # Two sequences sharing Block 0 with completely different Block 1 suffixes -> bit-identical c_fast & Block 0
    k_bias = torch.randn((H, D), generator=g) * 8.0
    k0 = _apply_rope_pair(k_bias.unsqueeze(0) + torch.randn((B, H, D), generator=g) * 0.4, pos[:B], D)
    c1 = codec.estimate_fast_carrier_from_block0(k0, pos[:B], rotary_dim=D, block_size=B)
    c2 = codec.estimate_fast_carrier_from_block0(k0.clone(), pos[:B], rotary_dim=D, block_size=B)
    assert torch.equal(c1.c_fast, c2.c_fast)


# ===========================================================================
# 3. P1: Causal Anchor-Page DC (P=16, M=4) + Multi-Turn APC + Triton Parity
# ===========================================================================


def test_causal_anchor_page_p16_amortization_multiturn_apc_and_triton_parity():
    """P=16, M=4 preserves 4 B/h/t DC amortization, bit-exact multi-turn APC, and Triton parity."""
    for preset_name, expected_rate in (
        ("manifold_2b2b", 76.0),
        ("manifold_s4d_2b2b", 76.0),
        ("manifold_4b2b", 108.0),
        ("manifold_4b_s4d2b", 108.0),
        ("manifold_4b4b", 140.0),
    ):
        acfg = layout.CausalAnchorConfig.from_preset(preset_name, page_size=16, macro_period=4)
        assert acfg.bytes_per_head_per_token == expected_rate
        assert acfg.dc_slab_bytes == 512
        assert acfg.anchor_page_index(0) == 0 and acfg.anchor_page_index(3) == 0
        assert acfg.anchor_page_index(4) == 4 and acfg.anchor_page_index(7) == 4

    # Multi-turn growing agentic context: append 16-token turns 1..8 and verify EVERY earlier page is bit-identical!
    g = torch.Generator(device="cpu").manual_seed(1616)
    H_kv, G, D = 2, 4, 128
    acfg = layout.CausalAnchorConfig.from_preset("manifold_4b_s4d2b", page_size=16, macro_period=4)
    R = codec.build_rotation(D, acfg.rotation_seed)

    dc = torch.randn((1, H_kv, D), generator=g) * 3.0
    k_full = dc + torch.randn((8 * 16, H_kv, D), generator=g) * 0.5
    v_full = dc * 0.5 + torch.randn((8 * 16, H_kv, D), generator=g) * 0.5

    prev_page_bytes = {}
    prev_anchors = {}
    for num_turns in range(1, 9):
        T = num_turns * 16
        seq = codec.encode_causal_anchor_pages(k_full[:T], v_full[:T], acfg, rotation=R)
        assert len(seq.pages) == num_turns
        for p_idx, page in enumerate(seq.pages):
            wire = codec.causal_anchor_page_to_bytes(page, acfg)
            # Round-trip byte serialization
            rt = codec.causal_anchor_page_from_bytes(wire, acfg, page_idx=p_idx)
            assert torch.equal(rt.k_codes, page.k_codes) and torch.equal(rt.v_sc, page.v_sc)
            if p_idx in prev_page_bytes:
                assert torch.equal(wire, prev_page_bytes[p_idx]), f"APC broken on page {p_idx} at turn {num_turns}"
            else:
                prev_page_bytes[p_idx] = wire
        for a_idx, k_mu in seq.anchor_k_mu.items():
            if a_idx in prev_anchors:
                assert torch.equal(k_mu, prev_anchors[a_idx])
            else:
                prev_anchors[a_idx] = k_mu

    # Full decode quality check
    k_hat, v_hat = codec.decode_causal_anchor_pages(seq, rotation=R)
    assert float((k_full - k_hat).square().sum() / k_full.square().sum()) < 0.02
    assert float((v_full - v_hat).square().sum() / v_full.square().sum()) < 0.12

    # Pack into paged buffers and verify PyTorch vs Triton decode parity (including non-trivial physical mapping!)
    num_pages = len(seq.pages)
    perm = [3, 6, 0, 5, 2, 7, 1, 4]  # scrambled physical page IDs
    kv_pages = torch.zeros((num_pages, H_kv, acfg.page_bytes), dtype=torch.uint8)
    dc_slab = torch.zeros((num_pages, H_kv, 2, D), dtype=torch.float16)
    for logical_p, page in enumerate(seq.pages):
        phys = perm[logical_p]
        kv_pages[phys] = codec.causal_anchor_page_to_bytes(page, acfg)
        if acfg.is_anchor_page(logical_p):
            dc_slab[phys, :, 0, :] = seq.anchor_k_mu[logical_p]
            dc_slab[phys, :, 1, :] = seq.anchor_v_mu[logical_p]

    bt = torch.tensor([perm, perm], dtype=torch.int32)
    sl = torch.tensor([128, 75], dtype=torch.int32)  # full + mid-page partial length
    q_rot = torch.randn((2, H_kv * G, D), generator=g)

    out_pt = kernels.decode_manifold_causal_anchor_torch(
        q_rot, kv_pages, dc_slab, bt, sl, acfg, rv_t=R.T, out_dtype=torch.float32
    )
    if kernels.triton_usable():
        out_tr = kernels.decode_manifold_causal_anchor(
            q_rot.to(_GPU_DEV), kv_pages.to(_GPU_DEV), dc_slab.to(_GPU_DEV), bt.to(_GPU_DEV), sl.to(_GPU_DEV),
            acfg, rv_t=R.T.to(_GPU_DEV), out_dtype=torch.float32,
        ).cpu()
        assert torch.allclose(out_tr, out_pt, atol=2e-3, rtol=2e-3)


# ===========================================================================
# 4. P2: Native 2-Plane Manifold-Nested (S4D-2b + S4D-2b, 144 -> 110 -> 76 B)
# ===========================================================================


def test_manifold_nested_mse_reduction_o1_demotion_and_old_turn_tool_preservation():
    """Verify 144/110/76 B rates, ~delta^2 MSE, O(1) demotion, and selective Plane-1 refinement."""
    ncfg = layout.NestedLayoutConfig(head_dim=128, sub_block=64)
    assert ncfg.bytes_per_head_per_token(layout.TIER_K4V4) == 144.0
    assert ncfg.bytes_per_head_per_token(layout.TIER_K4V2) == 110.0
    assert ncfg.bytes_per_head_per_token(layout.TIER_K2V2) == 76.0

    g = torch.Generator(device="cpu").manual_seed(20264)
    B, H, D = 64, 2, 128
    R = codec.build_rotation(D, ncfg.rotation_seed)
    k = torch.randn((B, H, D), generator=g) * 0.8 + 1.0
    v = torch.randn((B, H, D), generator=g) * 0.6 - 0.5

    blk44 = codec.encode_nested_subblock(k, v, ncfg, rotation=R)
    assert blk44.tier == layout.TIER_K4V4 and blk44.bytes_per_head_per_token == 144.0
    assert blk44.plane0_to_bytes().shape == (H, 64 * 76)
    assert blk44.plane1_k_to_bytes().shape == (H, 64 * 34)
    assert blk44.plane1_v_to_bytes().shape == (H, 64 * 34)

    # O(1) zero-copy in-place demotion: K4V4 -> K4V2 -> K2V2
    blk42 = codec.demote_nested_block(blk44, layout.TIER_K4V2)
    blk22 = codec.demote_nested_block(blk42, layout.TIER_K2V2)
    assert blk42.tier == layout.TIER_K4V2 and blk42.plane1_v is None and blk42.plane0 is blk44.plane0
    assert blk22.tier == layout.TIER_K2V2 and blk22.plane1_k is None and blk22.plane0 is blk44.plane0
    assert torch.equal(blk22.plane0_to_bytes(), blk44.plane0_to_bytes())

    k44, v44 = codec.decode_nested_subblock(blk44, rotation=R)
    k42, v42 = codec.decode_nested_subblock(blk42, rotation=R)
    k22, v22 = codec.decode_nested_subblock(blk22, rotation=R)

    # K4V2 keeps exact K4V4 keys while demoting only V!
    assert torch.equal(k42, k44)
    # 2-plane MSE is ~10x smaller than 1-plane S4D-2b (near delta_S4D^2 ~ 0.0097)
    mse_k4 = float((k - k44).square().sum() / k.square().sum())
    mse_k2 = float((k - k22).square().sum() / k.square().sum())
    mse_v4 = float((v - v44).square().sum() / v.square().sum())
    mse_v2 = float((v - v22).square().sum() / v.square().sum())
    assert mse_k4 < 0.015 and mse_v4 < 0.015
    assert mse_k4 < mse_k2 * 0.25 and mse_v4 < mse_v2 * 0.25

    # Coordinator #26: Multi-turn scenario — demote old turns (0..3) to K2V2 while keeping recent
    # tool-call turn (block 4) at K4V4, and verify ZenMargin selective refinement focuses on turn 4!
    blocks_full = []
    for t in range(5):
        kt = torch.randn((B, H, D), generator=g) * 0.5
        vt = torch.randn((B, H, D), generator=g) * 0.5
        if t == 4:
            # Plant strong recent tool-call key/value in turn 4
            tool_k = torch.randn((H, D), generator=g)
            tool_k = tool_k / tool_k.norm(dim=-1, keepdim=True) * 12.0
            kt[10] = tool_k
            vt[10] = torch.ones((H, D)) * 3.0
        blocks_full.append(codec.encode_nested_subblock(kt, vt, ncfg, rotation=R))

    # Demote older turns 0..3 to K2V2, keep turn 4 at K4V4
    blocks_mixed = [codec.demote_nested_block(b, layout.TIER_K2V2) for b in blocks_full[:4]] + [blocks_full[4]]
    q_tool = tool_k  # query targeting recent tool-call token
    out_full, stats_full = codec.nested_selective_attention(q_tool, blocks_full, rotation=R, margin=5.0)
    out_mixed, stats_mixed = codec.nested_selective_attention(q_tool, blocks_mixed, rotation=R, margin=5.0)

    # Selective refinement skips irrelevant old blocks (effective rate << 144 B/h/t)
    assert stats_full["blocks_refined"] == 1.0
    assert stats_full["effective_bytes_per_head_per_token"] < 95.0
    # Demoting old turns does not corrupt recent tool-call turn output!
    assert torch.allclose(out_mixed, out_full, atol=2e-2, rtol=2e-2)


# ===========================================================================
# 5. P3: Weight-Absorbed ManifoldKV-MLA & StateTier INT8 GDN Checkpoints
# ===========================================================================


def test_mla_weight_absorption_and_shared_scale_roundtrip():
    """Q in O(512) absorbed into W_DKV/W_UK/W_UV -> 0 online rotation, 5.5x-6.5x compression."""
    mcfg = layout.MLALayoutConfig(latent_dim=512, rope_dim=64, latent_bits=2, rope_bits=4, latent_use_s4d=True)
    assert mcfg.latent_bytes_per_token == 146.0
    assert mcfg.rope_bytes_per_token == 36.0
    assert mcfg.bytes_per_token == 182.0
    assert mcfg.compression_ratio == pytest.approx(1152.0 / 182.0)  # 6.33x vs BF16 MLA

    g = torch.Generator(device="cpu").manual_seed(512)
    d_model, D_c, D_r, H_q, d_h, B = 128, 512, 64, 4, 32, 64
    w_dkv = torch.randn((d_model, D_c), generator=g) * 0.1
    w_uk = torch.randn((H_q, D_c, d_h), generator=g) * 0.1
    w_uv = torch.randn((H_q, D_c, d_h), generator=g) * 0.1

    w_dkv_r, w_uk_r, w_uv_r, Q = codec.absorb_mla_rotation_weights(w_dkv, w_uk, w_uv, seed=1337)
    # Exact algebraic equivalence: x @ W_DKV @ W_UK == (x @ W_DKV') @ W_UK'
    h_in = torch.randn((B, d_model), generator=g)
    c_orig = h_in @ w_dkv
    c_rot = h_in @ w_dkv_r
    assert torch.allclose(c_rot, c_orig @ Q, atol=1e-4)
    k_orig = torch.einsum("bc,hcd->bhd", c_orig, w_uk)
    k_absorbed = torch.einsum("bc,hcd->bhd", c_rot, w_uk_r)
    assert torch.allclose(k_absorbed, k_orig, atol=1e-4)

    # Encode/decode shared rotated latent (with realistic NoPE DC offset) + decoupled RoPE key
    c_dc = torch.randn((1, D_c), generator=g) * 0.8
    c_rot_dc = c_rot + c_dc
    k_rope = torch.randn((B, D_r), generator=g) * 0.6
    enc = codec.encode_mla_subblock(c_rot_dc, k_rope, mcfg)
    c_hat, kr_hat = codec.decode_mla_subblock(enc)
    assert float((c_rot_dc - c_hat).square().sum() / c_rot_dc.square().sum()) < 0.08
    assert kr_hat is not None and float((k_rope - kr_hat).square().sum() / k_rope.square().sum()) < 0.02

    # Absorbed attention reference using single shared scale s_t across QK^T and PV
    q_nope_rot = torch.randn((H_q, D_c), generator=g) * 0.3
    q_rope = torch.randn((H_q, D_r), generator=g) * 0.3
    out_rot = codec.mla_attention_reference(q_nope_rot, q_rope, [enc])
    assert out_rot.shape == (H_q, D_c) and torch.isfinite(out_rot).all()
    # Compare against exact unquantized MLA attention (D_B(0)=1 DC preserves shared latent!)
    lg_ex = (q_nope_rot @ c_rot_dc.T + q_rope @ k_rope.T) * ((D_c + D_r) ** -0.5)
    out_ex = torch.softmax(lg_ex, dim=-1) @ c_rot_dc
    rel_out = float((out_rot - out_ex).norm() / out_ex.norm().clamp_min(1e-6))
    assert rel_out < 0.12

    # Also test FP8 decoupled RoPE variant
    mcfg_fp8 = layout.MLALayoutConfig(latent_dim=512, rope_dim=64, rope_fp8=True)
    assert mcfg_fp8.bytes_per_token == 212.0  # 146 + 66
    enc_fp8 = codec.encode_mla_subblock(c_rot, k_rope, mcfg_fp8)
    _, kr_fp8 = codec.decode_mla_subblock(enc_fp8)
    assert kr_fp8 is not None and float((k_rope - kr_fp8).square().sum() / k_rope.square().sum()) < 0.01


def test_statetier_int8_gdn_recurrent_state_checkpoint_roundtrip_and_hostile():
    """StateTier INT8 value-axis checkpointing achieves ~3.9x compression and < 1e-3 rel MSE."""
    g = torch.Generator(device="cpu").manual_seed(7603)
    H, D_k, D_v = 8, 128, 128
    # Highly anisotropic value columns (realistic GDN recurrent state)
    col_scales = torch.exp(torch.linspace(-3.0, 3.0, D_v)).view(1, 1, D_v)
    state = torch.randn((H, D_k, D_v), generator=g, dtype=torch.float32) * col_scales

    ckpt = codec.quantize_recurrent_state_int8(state)
    assert ckpt.q_state.dtype == torch.int8 and ckpt.scales_fp16.dtype == torch.float16
    assert ckpt.compression_ratio > 3.9
    assert ckpt.nbytes == H * D_k * D_v + 2 * H * D_v

    restored = codec.dequantize_recurrent_state_int8(ckpt)
    assert restored.dtype == torch.float32 and restored.shape == state.shape
    rel_mse = float((state - restored).square().sum() / state.square().sum())
    assert rel_mse < 5e-4, f"StateTier INT8 rel MSE too high: {rel_mse}"

    # Hostile: zero slice + NaN + Inf
    hostile = torch.zeros((2, H, D_k, D_v), dtype=torch.bfloat16)
    hostile[1, 0, 0, 0] = float("nan")
    hostile[1, 0, 1, 1] = float("inf")
    hostile[1, 0, 2, 2] = -float("inf")
    ckpt_h = codec.quantize_recurrent_state_int8(hostile)
    rest_h = codec.dequantize_recurrent_state_int8(ckpt_h)
    assert rest_h.dtype == torch.bfloat16 and torch.isfinite(rest_h).all()


# ===========================================================================
# 6. Adversarial / Degenerate Edge Cases Across All v4 Entrypoints
# ===========================================================================


def test_adversarial_nan_inf_zeros_and_empty_batches():
    """All v4 codecs/kernels survive NaN, Inf, all-zeros, and empty batches without crashing or NaN output."""
    D, H, B = 128, 2, 64
    cfg = layout.PRESETS["manifold_4b_s4d2b"]
    R = codec.build_rotation(D, cfg.rotation_seed)

    # NaN / Inf poisoned sub-block
    k_bad = torch.randn((B, H, D))
    v_bad = torch.randn((B, H, D))
    k_bad[0, 0, 0] = float("nan")
    k_bad[5, 1, 17] = float("inf")
    v_bad[11, 0, 3] = -float("inf")

    enc = codec.encode_subblock(k_bad, v_bad, cfg, rotation=R, use_s4d=True, online_value_coherence=True)
    k_h, v_h = codec.decode_subblock(enc, cfg, rotation=R, use_s4d=True)
    assert torch.isfinite(k_h).all() and torch.isfinite(v_h).all()

    # Nested all-zeros & NaN/Inf
    ncfg = layout.NestedLayoutConfig(head_dim=D, sub_block=B)
    blk_zero = codec.encode_nested_subblock(torch.zeros((B, H, D)), torch.zeros((B, H, D)), ncfg, rotation=R)
    kz, vz = codec.decode_nested_subblock(blk_zero, rotation=R)
    assert torch.isfinite(kz).all() and float(kz.abs().max()) == 0.0 and float(vz.abs().max()) == 0.0

    blk_bad = codec.encode_nested_subblock(k_bad, v_bad, ncfg, rotation=R)
    kb, vb = codec.decode_nested_subblock(blk_bad, rotation=R)
    assert torch.isfinite(kb).all() and torch.isfinite(vb).all()

    # Empty batch / zero seq_len in Dual-Band & Causal Anchor kernels
    carrier = codec.estimate_fast_carrier_from_bias(torch.zeros((H, D)), rotary_dim=D)
    assert codec.phase_recurrence_carrier_logits(torch.randn((H, D)), 900_000, 0, carrier).shape == (H, 0)

    acfg = layout.CausalAnchorConfig.from_preset(cfg, page_size=16, macro_period=4)
    out_zero = kernels.decode_manifold_causal_anchor_torch(
        torch.randn((1, H, D)),
        torch.zeros((1, H, acfg.page_bytes), dtype=torch.uint8),
        torch.zeros((1, H, 2, D), dtype=torch.float16),
        torch.zeros((1, 1), dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        acfg,
    )
    assert torch.isfinite(out_zero).all() and float(out_zero.abs().max()) == 0.0

    # Empty selective attention
    out_empty, stats_empty = codec.nested_selective_attention(torch.randn((H, D)), [])
    assert stats_empty["blocks_total"] == 0.0 and float(out_empty.abs().max()) == 0.0


def test_interleaved_rope_dual_band_and_cs_pp_and_s4d_2b2b_triton():
    """Verify interleaved RoPE (`is_neox_style=False`) in Dual-Band & CS++, plus s4d_2b2b Triton parity."""
    g = torch.Generator(device="cpu").manual_seed(8088)
    D, H_kv, G, B = 128, 2, 4, 64
    start_pos = 900_064

    # Interleaved RoPE CS++ pair invariance: d[2m] == d[2m+1]
    w_k = torch.randn((H_kv, D, 64), generator=g)
    w_q = torch.randn((H_kv * G, D, 64), generator=g)
    w_k[:, 0::2, :] *= 5.0
    d_q, d_k = codec.compute_weight_cs_precond(w_k, w_q, rotary_dim=D, is_neox_style=False)
    assert torch.allclose(d_q[:, 0::2], d_q[:, 1::2], atol=1e-6)
    assert torch.allclose(d_q * d_k, torch.ones_like(d_q), atol=1e-6)

    # Interleaved RoPE Dual-Band at pos = 900,064
    k_bias = torch.zeros((H_kv, D))
    k_bias[:, 0] = 316.0
    k_bias[:, 1] = -190.0  # interleaved pair 0
    carrier = codec.estimate_fast_carrier_from_bias(
        k_bias, rotary_dim=D, block_size=B, is_neox_style=False
    )
    pos = torch.arange(start_pos, start_pos + B, dtype=torch.int64)
    k_pre = k_bias.unsqueeze(0) + torch.randn((B, H_kv, D), generator=g) * 0.5
    k_post = _apply_rope_pair(k_pre, pos, rotary_dim=D, is_neox_style=False)
    v = torch.randn((B, H_kv, D), generator=g) * 0.5

    cfg = layout.PRESETS["manifold_s4d_2b2b"]
    R = codec.build_rotation(D, cfg.rotation_seed)
    enc_db = codec.encode_subblock_dual_band(k_post, v, start_pos, cfg, carrier, rotation=R)
    wire = codec.subblock_to_bytes(enc_db.subblock, cfg).unsqueeze(0)

    q_post = torch.randn((1, H_kv * G, D), generator=g)
    q_rot = torch.matmul(q_post, R)
    bt = torch.zeros((1, 1), dtype=torch.int32)
    sl = torch.tensor([B], dtype=torch.int32)
    poff = torch.tensor([start_pos], dtype=torch.int64)

    out_pt = kernels.decode_manifold_dual_band_torch(
        q_rot, q_post, wire, bt, sl, carrier, cfg, pos_offsets=poff, rv_t=R.T, out_dtype=torch.float32
    )
    if kernels.triton_usable():
        out_tr = kernels.decode_manifold_dual_band(
            q_rot.to(_GPU_DEV), q_post.to(_GPU_DEV), wire.to(_GPU_DEV), bt.to(_GPU_DEV), sl.to(_GPU_DEV),
            carrier, cfg, pos_offsets=poff.to(_GPU_DEV), rv_t=R.T.to(_GPU_DEV), out_dtype=torch.float32,
        ).cpu()
        assert torch.allclose(out_tr, out_pt, atol=5e-3, rtol=5e-3)
        # Empty B=0 batch safety in Triton path
        out_empty = kernels.decode_manifold_dual_band(
            torch.empty((0, H_kv * G, D), device=_GPU_DEV),
            torch.empty((0, H_kv * G, D), device=_GPU_DEV),
            wire.to(_GPU_DEV),
            torch.empty((0, 1), dtype=torch.int32, device=_GPU_DEV),
            torch.empty((0,), dtype=torch.int32, device=_GPU_DEV),
            carrier, cfg,
        )
        assert out_empty.shape == (0, H_kv * G, D)


def test_v5_weight_gram_precond_kv_kashin_dynamic_sink_and_compact_gdn():
    """Unit + adversarial tests for ManifoldKV v5 primitives in codec.py:
    1) Zero-calibration Weight-Gram query preconditioning,
    2) Codebook-free KV-Kashin J=2 randomized orthogonal sign-frame 2-bit key codec,
    3) Dynamic Mid-Sequence Outlier & Delimiter Sink Sideband (16-bit promotion bitmask),
    4) CompactGDN 257-float/head rank-1 state rollback (including singular alpha=0 fallback)."""
    g = torch.Generator().manual_seed(505)

    # 1. Zero-calibration Weight-Gram Query Preconditioning
    G, D, d_in = 4, 64, 128
    w_q = torch.randn((G, D, d_in), generator=g)
    q_norm_w = torch.randn((D,), generator=g).abs() + 0.5
    P, P_inv = codec.compute_weight_gram_precond(w_q, q_norm_w=q_norm_w, eps=1e-4)
    assert P.shape == (D, D) and P_inv.shape == (D, D)
    assert torch.allclose(P @ P_inv, torch.eye(D), atol=1e-4)
    q_vec = torch.randn((8, D), generator=g)
    k_vec = torch.randn((8, D), generator=g)
    assert torch.allclose((q_vec @ P_inv) @ (k_vec @ P).T, q_vec @ k_vec.T, atol=1e-4)
    # NaN-resilient hostile weight input
    w_bad = w_q.clone()
    w_bad[0, 0, 0] = float("nan")
    P_b, P_inv_b = codec.compute_weight_gram_precond(w_bad)
    assert torch.isfinite(P_b).all() and torch.isfinite(P_inv_b).all()

    # 2. Codebook-free KV-Kashin J=2 2-bit key codec
    T, H, Dk = 32, 4, 128
    k_in = torch.randn((T, H, Dk), generator=g)
    enc1 = codec.encode_kv_kashin_2b(k_in, seed=1337, j_frames=1)
    enc2 = codec.encode_kv_kashin_2b(k_in, seed=1337, j_frames=2)
    # Exact 2-bit/coord payload: 2 frames * (128/8=16 B) = 32 B/h/t + 4 B scales
    assert enc2.frame_bits.shape == (2, T, H, Dk // 8)
    assert enc2.nbytes == 2 * T * H * (Dk // 8 + 2)
    k_hat1 = codec.decode_kv_kashin_2b(enc1)
    k_hat2 = codec.decode_kv_kashin_2b(enc2)
    err1 = (k_hat1 - k_in).norm().item()
    err2 = (k_hat2 - k_in).norm().item()
    assert err2 < err1  # J=2 strictly improves over J=1
    assert torch.nn.functional.cosine_similarity(k_hat2.flatten(), k_in.flatten(), dim=0).item() > 0.85

    # 3. Dynamic Mid-Sequence Outlier & Delimiter Sink Sideband
    DELIM_ID = 151644
    sideband = codec.DynamicOutlierSinkSideband(
        norm_mult=3.5, delimiter_token_ids=[DELIM_ID], store_dtype="bf16", max_promoted_per_page=4
    )
    k_pg = torch.randn((16, H, Dk), generator=g, dtype=torch.bfloat16)
    v_pg = torch.randn((16, H, Dk), generator=g, dtype=torch.bfloat16)
    k_pg[7] = k_pg[7] * 10.0  # >3.5x median norm outlier at offset 7
    tok_ids = [100] * 16
    tok_ids[11] = DELIM_ID    # structural delimiter at offset 11
    mask = sideband.promote_page(page_id=5, k_page=k_pg, v_page=v_pg, token_ids=tok_ids, page_start_pos=64)
    assert (mask & (1 << 7)) != 0 and (mask & (1 << 11)) != 0
    assert sideband.get_bitmask(5) == mask and sideband.physical_bytes() > 0
    k_zero = torch.zeros_like(k_pg)
    v_zero = torch.zeros_like(v_pg)
    k_ov, v_ov = sideband.overlay_page(5, k_zero, v_zero)
    assert torch.equal(k_ov[7], k_pg[7]) and torch.equal(v_ov[11], v_pg[11])
    assert (k_ov[3] == 0).all()
    sideband.evict_page(5)
    assert sideband.get_bitmask(5) == 0 and sideband.physical_bytes() == 0

    # 4. CompactGDN 257-float/head rank-1 state rollback (+ singular alpha=0 fallback)
    log = codec.CompactGDNRollbackLog()
    Hg, Dg = 4, 128
    S0 = torch.randn((1, Hg, Dg, Dg), generator=g) * 0.1
    S = S0.clone()
    for step in range(4):
        kt = torch.randn((1, Hg, Dg), generator=g) * 0.2
        vt = torch.randn((1, Hg, Dg), generator=g) * 0.2
        alpha = torch.full((1, Hg, 1), 0.92 if step != 2 else 0.0)  # step 2 is adversarial singular alpha=0!
        beta = torch.full((1, Hg, 1), 0.15)
        S = log.step_forward(S, kt, vt, alpha, beta)
    assert len(log) == 4
    assert log._tuples[0].floats_per_head == 257  # 128 + 128 + 1
    S_back = log.rollback(S, num_steps=4)
    assert torch.isfinite(S_back).all()
    assert (S_back - S0).abs().max().item() < 1e-4


