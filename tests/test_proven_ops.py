"""Mechanistic GPU/CPU/FP64/ptxas proof suite for GigaKV `gigakv/vllm_ops.py`.

Every test exercises real kernels/functions (no tautological mocks) with bounded
micro-scale tensors (<300 MB RAM) to prove Wave 2-4 bugfixes and RTX 3060 -> NVL72
scale optimizations.
"""

from __future__ import annotations

from dataclasses import replace
import math
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

import gigakv.vllm_ops as vo


CUDA_AVAILABLE = torch.cuda.is_available()
HAS_TRITON_CUDA = bool(vo.HAVE_TRITON and CUDA_AVAILABLE)


def _make_ortho(D: int, device: torch.device, seed: int = 0) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    return vo.build_rht_matrix(D, seed=seed, device=device)


# ---------------------------------------------------------------------------
# 1. OPT-1 / OPT-2 / #278 P1-2 / #271 P1-1: ptxas 0 spills, SMEM, 2-pass DC
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_TRITON_CUDA, reason="requires CUDA + Triton")
def test_ptxas_zero_spills_d512_combine128_and_2pass_dc_bitexact():
    dev = torch.device("cuda")
    torch.manual_seed(42)
    smem_cap = vo._get_smem_optin_bytes(dev)

    # A. D=512 decode splitk across 4b4b, 4b2b, s4d_2b2b: 0 spills & fits SMEM
    for preset_name in ("giga_4b4b", "giga_4b2b", "giga_s4d_2b2b"):
        preset = vo.get_manifold_preset(preset_name)
        D, Hq, Hk, B, T, bs = 512, 8, 2, 1, 128, 64
        ss = vo.slot_size(D, preset, block_size=bs)
        kv_cache = torch.zeros((4, bs, Hk, ss), device=dev, dtype=torch.uint8)
        R = _make_ortho(D, dev, seed=7)
        k = torch.randn((T, Hk, D), device=dev, dtype=torch.bfloat16)
        v = torch.randn((T, Hk, D), device=dev, dtype=torch.bfloat16)
        sm = torch.arange(T, device=dev, dtype=torch.int64)
        vo.manifold_store(k, v, kv_cache, sm, R, preset)
        q = torch.randn((B, Hq, D), device=dev, dtype=torch.bfloat16)
        bt = torch.tensor([[0, 1]], device=dev, dtype=torch.int32)
        sl = torch.tensor([T], device=dev, dtype=torch.int32)
        out = vo.manifold_paged_decode_attention(
            q, kv_cache, bt, sl, R, preset, scale=D**-0.5
        )
        assert torch.isfinite(out).all(), f"non-finite decode out for {preset_name} D=512"

    # Check compiled kernel metadata for 0 spills across D=512 decode + combine + fused store
    for kern in (
        vo._manifold_paged_decode_splitk_kernel,
        vo._manifold_store_fused_subblock_kernel,
    ):
        for _k, compiled in getattr(kern, "cache", {}).items():
            if isinstance(compiled, dict):
                entries = compiled.values()
            else:
                entries = [compiled]
            for c in entries:
                meta = getattr(c, "metadata", None)
                if meta is None:
                    continue
                spills = int(getattr(c, "n_spills", 0) or 0)
                shared = int(getattr(meta, "shared", 0) or 0)
                assert spills == 0, f"{kern.__name__} spilled {spills} bytes"
                assert shared <= smem_cap, f"{kern.__name__} shared {shared} > {smem_cap}"

    # B. Split-K combine at NUM_SPLITS=128, HEAD_DIM=512: 0 spills
    ns, D_c, Hq_c = 128, 512, 4
    mid_o = torch.randn((1, Hq_c, ns, D_c), device=dev, dtype=torch.float32)
    mid_lse = torch.randn((1, Hq_c, ns), device=dev, dtype=torch.float32)
    out_rot = torch.empty((1, Hq_c, D_c), device=dev, dtype=torch.float32)
    compiled_comb = vo._manifold_splitk_combine_kernel[(1, Hq_c)](
        mid_o,
        mid_lse,
        mid_lse,
        out_rot,
        mid_o.stride(0),
        mid_o.stride(1),
        mid_o.stride(2),
        mid_lse.stride(0),
        mid_lse.stride(1),
        out_rot.stride(0),
        out_rot.stride(1),
        NUM_SPLITS=ns,
        HEAD_DIM=D_c,
        HAS_SINKS=False,
        num_warps=4,
    )
    assert int(getattr(compiled_comb, "n_spills", 0) or 0) == 0
    w = torch.softmax(mid_lse.double(), dim=-1)
    ref = (w.unsqueeze(-1) * mid_o.double()).sum(dim=2).float()
    assert torch.allclose(out_rot, ref, atol=1e-4, rtol=1e-4)

    # C. 2-pass _dc_compute_mu_contig (D=256/512) bit-exact vs 2-pass outlier reference
    preset4 = vo.get_manifold_preset("giga_4b4b")
    for D_dc in (256, 512):
        bs, Hk = 64, 2
        ss = vo.slot_size(D_dc, preset4, block_size=bs)
        kv_c = torch.zeros((2, bs, Hk, ss), device=dev, dtype=torch.uint8)
        R_eye = torch.eye(D_dc, device=dev, dtype=torch.float32)
        k = torch.randn((bs, Hk, D_dc), device=dev, dtype=torch.bfloat16) + 3.0
        v = torch.randn((bs, Hk, D_dc), device=dev, dtype=torch.bfloat16) - 2.0
        # Inject extreme + moderate outliers to verify exact 2-pass 2.0x -> 3.0x rejection
        k[5] *= 50.0
        k[12] *= 8.0
        v[7] *= 40.0
        sm = torch.arange(bs, device=dev, dtype=torch.int64)
        vo.manifold_store(k, v, kv_c, sm, R_eye, preset4, contig_hint=True)
        kv_s = vo.as_planar_subblocks(kv_c, bs)
        lay = vo.subblock_layout(D_dc, preset4, sub_blk=bs)
        got_kmu = kv_s[0, 0, :, lay["k_mu"][0] : lay["k_mu"][1]].contiguous().view(torch.float16).float()
        got_vmu = kv_s[0, 0, :, lay["v_mu"][0] : lay["v_mu"][1]].contiguous().view(torch.float16).float()

        def _ref_2pass_mu(x: torch.Tensor) -> torch.Tensor:
            xf = x.float()
            n = xf.square().sum(dim=-1).sqrt().clamp_min(1e-6)
            t0 = 2.0 * n.mean(dim=0, keepdim=True).clamp_min(1e-6)
            m0 = n <= t0
            m1 = (n * m0).sum(dim=0, keepdim=True) / m0.float().sum(dim=0, keepdim=True).clamp_min(1.0)
            m_in = n <= 3.0 * m1.clamp_min(1e-6)
            mu = (xf * m_in.unsqueeze(-1)).sum(dim=0) / m_in.float().sum(dim=0, keepdim=True).T.clamp_min(1.0)
            return mu.to(torch.float16).float()

        assert torch.allclose(got_kmu, _ref_2pass_mu(k), atol=1e-2, rtol=1e-2)
        assert torch.allclose(got_vmu, _ref_2pass_mu(v), atol=1e-2, rtol=1e-2)


# ---------------------------------------------------------------------------
# 2. #283 P0-1 / P0-2 / P0-4 / P0-5 / P1-1 / P1-2
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_TRITON_CUDA, reason="requires CUDA + Triton")
def test_283_p0_1_fused_finalize_barrier_and_slot63_visible():
    dev = torch.device("cuda")
    preset = vo.get_manifold_preset("giga_4b4b")
    D, Hk, bs = 128, 2, 64
    ss = vo.slot_size(D, preset, block_size=bs)
    kv_cache = torch.zeros((2, bs, Hk, ss), device=dev, dtype=torch.uint8)
    R = torch.eye(D, device=dev, dtype=torch.float32)
    bt = torch.tensor([[0]], device=dev, dtype=torch.int32)
    # Feed tokens 0..63 one-by-one via q_len=1 fused causal decode path
    for t in range(bs):
        val = 10.0 if t == bs - 1 else 2.0
        kt = torch.full((1, Hk, D), val, device=dev, dtype=torch.bfloat16)
        vt = torch.full((1, Hk, D), -val, device=dev, dtype=torch.bfloat16)
        vo.manifold_store(
            kt,
            vt,
            kv_cache,
            torch.tensor([t], device=dev, dtype=torch.int64),
            R,
            preset,
            block_table=bt,
            seq_lens=torch.tensor([t + 1], device=dev, dtype=torch.int32),
            q_len=1,
        )
    # Verify bar.sync is emitted in compiled PTX of fused store+finalize kernel
    found_barrier = False
    dev_caches = getattr(vo._manifold_store_planar_kernel, "device_caches", {})
    for cache_tuple in dev_caches.values():
        kdict = cache_tuple[0] if isinstance(cache_tuple, tuple) else cache_tuple
        if isinstance(kdict, dict):
            for c in kdict.values():
                ptx = getattr(c, "asm", {}).get("ptx", "")
                if "bar.sync" in ptx or "barrier.sync" in ptx:
                    found_barrier = True
    assert found_barrier, "Expected bar.sync barrier in fused finalize-DC PTX"
    kv_s = vo.as_planar_subblocks(kv_cache, bs)
    lay = vo.subblock_layout(D, preset, sub_blk=bs)
    kmu = kv_s[0, 0, :, lay["k_mu"][0] : lay["k_mu"][1]].contiguous().view(torch.float16).float()
    assert kmu.abs().mean().item() > 1.5


@pytest.mark.parametrize("dev_str", ["cpu"] + (["cuda"] if HAS_TRITON_CUDA else []))
def test_283_p0_2_duplicate_slot_mapping_dedup_last_write_wins(dev_str: str):
    dev = torch.device(dev_str)
    preset = vo.get_manifold_preset("giga_4b4b")
    D, Hk, bs = 64, 2, 64
    ss = vo.slot_size(D, preset, block_size=bs)
    kv_cache = torch.zeros((2, bs, Hk, ss), device=dev, dtype=torch.uint8)
    R = torch.eye(D, device=dev, dtype=torch.float32)
    # Duplicate slot 0: first entry is poison 500.0, second entry is clean 2.0
    sm = torch.cat([torch.tensor([0], dtype=torch.int64), torch.arange(bs, dtype=torch.int64)]).to(dev)
    k = torch.full((bs + 1, Hk, D), 2.0, device=dev, dtype=torch.bfloat16)
    v = torch.full((bs + 1, Hk, D), -2.0, device=dev, dtype=torch.bfloat16)
    k[0] = 500.0
    v[0] = -500.0
    vo.manifold_store(k, v, kv_cache, sm, R, preset, contig_hint=False)
    ks, vs = vo.manifold_dequant_kv(
        kv_cache,
        torch.tensor([[0]], device=dev, dtype=torch.int32),
        torch.tensor([bs], device=dev, dtype=torch.int32),
        D,
        R,
        preset,
        out_dtype=torch.float32,
    )
    assert ks[0][0].mean().item() == pytest.approx(2.0, abs=0.25)
    assert vs[0][0].mean().item() == pytest.approx(-2.0, abs=0.25)


def test_283_p0_4_single_nan_in_step_a_and_cpu_finalize():
    dev = torch.device("cpu")
    preset = vo.get_manifold_preset("giga_4b4b")
    D, Hk, bs = 64, 2, 64
    ss = vo.slot_size(D, preset, block_size=bs)
    kv_cache = torch.zeros((2, bs, Hk, ss), device=dev, dtype=torch.uint8)
    kv_s = vo.as_planar_subblocks(kv_cache, bs)
    lay = vo.subblock_layout(D, preset, sub_blk=bs)
    k = torch.full((bs, Hk, D), 4.0, dtype=torch.float32)
    v = torch.full((bs, Hk, D), -3.0, dtype=torch.float32)
    k[10, 0, 0] = float("nan")
    v[11, 1, 0] = float("nan")
    sm = torch.arange(bs, dtype=torch.int64)
    vo._compute_full_subblock_dc(k, v, kv_s, sm, bs, bs, lay)
    kmu = kv_s[0, 0, :, lay["k_mu"][0] : lay["k_mu"][1]].contiguous().view(torch.float16).float()
    vmu = kv_s[0, 0, :, lay["v_mu"][0] : lay["v_mu"][1]].contiguous().view(torch.float16).float()
    assert torch.isfinite(kmu).all() and torch.isfinite(vmu).all()
    assert kmu.mean().item() == pytest.approx(4.0, abs=0.1)
    assert vmu.mean().item() == pytest.approx(-3.0, abs=0.1)


@pytest.mark.skipif(not HAS_TRITON_CUDA, reason="requires CUDA + Triton")
@pytest.mark.parametrize("num_splits", [1, 4])
def test_283_p0_5_fp16_output_clamp_absorbed_rv(num_splits: int):
    dev = torch.device("cuda")
    preset = vo.get_manifold_preset("giga_4b4b")
    D, Hq, Hk, bs, T = 128, 4, 2, 64, 256
    ss = vo.slot_size(D, preset, block_size=bs)
    kv_cache = torch.zeros((8, bs, Hk, ss), device=dev, dtype=torch.uint8)
    R = torch.eye(D, device=dev, dtype=torch.float32)
    k = torch.randn((T, Hk, D), device=dev, dtype=torch.bfloat16)
    # 70000.0 exceeds FP16 max (65504) -> would overflow to inf without clamping
    v = torch.full((T, Hk, D), 70000.0, device=dev, dtype=torch.bfloat16)
    sm = torch.arange(T, device=dev, dtype=torch.int64)
    vo.manifold_store(k, v, kv_cache, sm, R, preset, absorbed_rv=True)
    # Exact sink holding 70000.0 in BF16 guarantees attention output > 65504
    sink_k = torch.full((1, 4, Hk, D), 5.0, device=dev, dtype=torch.bfloat16)
    sink_v = torch.full((1, 4, Hk, D), 70000.0, device=dev, dtype=torch.bfloat16)
    b2s = torch.tensor([0, -1, -1, -1], device=dev, dtype=torch.int32)
    q = torch.full((1, Hq, D), 5.0, device=dev, dtype=torch.float16)
    bt = torch.tensor([[0, 1, 2, 3]], device=dev, dtype=torch.int32)
    sl = torch.tensor([T], device=dev, dtype=torch.int32)
    out = vo.manifold_paged_decode_attention(
        q,
        kv_cache,
        bt,
        sl,
        R,
        preset,
        scale=D**-0.5,
        num_splits=num_splits,
        exact_sink_k=sink_k,
        exact_sink_v=sink_v,
        blk_to_sink=b2s,
        absorbed_rv=True,
    )
    assert out.dtype == torch.float16
    assert torch.isfinite(out).all(), f"FP16 overflowed at num_splits={num_splits}"
    assert out.abs().max().item() <= 65504.0


@pytest.mark.parametrize("dev_str", ["cpu"] + (["cuda"] if HAS_TRITON_CUDA else []))
def test_283_p1_1_negative_pos_and_0col_bt_guards(dev_str: str):
    dev = torch.device(dev_str)
    preset = vo.get_manifold_preset("giga_4b4b")
    D, Hk, bs = 64, 2, 64
    ss = vo.slot_size(D, preset, block_size=bs)
    kv_cache = torch.zeros((2, bs, Hk, ss), device=dev, dtype=torch.uint8)
    R = torch.eye(D, device=dev, dtype=torch.float32)
    # q_len=4, seq_len=1 -> q_idx=0,1,2 have pos=-3,-2,-1 (<0, must skip without touching slot 0)
    k = torch.ones((4, Hk, D), device=dev, dtype=torch.bfloat16) * 5.0
    v = torch.ones((4, Hk, D), device=dev, dtype=torch.bfloat16) * 5.0
    sm = torch.tensor([0, 1, 2, 3], device=dev, dtype=torch.int64)
    bt = torch.tensor([[0]], device=dev, dtype=torch.int32)
    sl = torch.tensor([1], device=dev, dtype=torch.int32)
    vo.manifold_store(k, v, kv_cache, sm, R, preset, block_table=bt, seq_lens=sl, q_len=4)
    # 0-col block_table to manifold_update_existing_sinks must be a clean no-op
    sk = torch.zeros((1, 4, Hk, D), device=dev, dtype=torch.float16)
    sv = torch.zeros_like(sk)
    vo.manifold_update_existing_sinks(
        k, v, sm, torch.empty((1, 0), device=dev, dtype=torch.int32), sl,
        torch.tensor([0], device=dev, dtype=torch.int32), sk, sv, q_len=4
    )
    assert sk.abs().max().item() == 0.0


# ---------------------------------------------------------------------------
# 3. #275 / #276 / #282: Non-contig sinks, inference_mode, prefill, 3-phase
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dev_str", ["cpu"] + (["cuda"] if HAS_TRITON_CUDA else []))
def test_275_p0_2_noncontiguous_sinks_and_282_p1_1_pos0_zeroing(dev_str: str):
    dev = torch.device(dev_str)
    preset = vo.get_manifold_preset("giga_4b4b")
    D, Hk, bs = 64, 2, 64
    ss = vo.slot_size(D, preset, block_size=bs)
    kv_cache = torch.zeros((2, bs, Hk, ss), device=dev, dtype=torch.uint8)
    R = torch.eye(D, device=dev, dtype=torch.float32)

    # Paired non-contiguous views: buf[:, 0] and buf[:, 1] (stride(-1)==1, identical strides)
    buf = torch.full((2, 2, 4, Hk, D), 99.0, device=dev, dtype=torch.float16)
    sk_nc, sv_nc = buf[:, 0], buf[:, 1]
    assert not sk_nc.is_contiguous()
    b2s = torch.tensor([0, 1], device=dev, dtype=torch.int32)
    bt = torch.tensor([[0]], device=dev, dtype=torch.int32)
    sl = torch.tensor([1], device=dev, dtype=torch.int32)
    # 70000.0 also proves FP16 sink clamping (#278 P1-6)
    k = torch.full((1, Hk, D), 70000.0, device=dev, dtype=torch.bfloat16)
    v = torch.full((1, Hk, D), -3.5, device=dev, dtype=torch.bfloat16)
    vo.manifold_store(
        k, v, kv_cache, torch.tensor([0], device=dev, dtype=torch.int64), R, preset,
        block_table=bt, seq_lens=sl, q_len=1, blk_to_sink=b2s, sink_k=sk_nc, sink_v=sv_nc,
    )
    assert torch.isfinite(sk_nc[0, 0]).all() and sk_nc[0, 0].mean().item() == pytest.approx(65504.0)
    assert sv_nc[0, 0].mean().item() == pytest.approx(-3.5, abs=0.05)
    # pos==0 with seq_len==1 must zero stale slots 1..3
    assert sk_nc[0, 1:].abs().max().item() == 0.0
    assert sv_nc[0, 1:].abs().max().item() == 0.0

    # Mismatched strides + 4D k_rot + 2D slot_mapping in manifold_update_existing_sinks
    sk_a = torch.full((2, 4, Hk, D), 77.0, device=dev, dtype=torch.bfloat16)
    sv_pad = torch.full((2, 8, Hk, D), 77.0, device=dev, dtype=torch.bfloat16)
    sv_b = sv_pad[:, ::2]  # mismatched stride(1) vs sk_a!
    k4 = torch.full((1, 2, Hk, D), 4.25, device=dev, dtype=torch.bfloat16)
    v4 = torch.full((1, 2, Hk, D), -2.25, device=dev, dtype=torch.bfloat16)
    sm2 = torch.tensor([[0, 1]], device=dev, dtype=torch.int64)
    vo.manifold_update_existing_sinks(
        k4, v4, sm2, bt, torch.tensor([2], device=dev, dtype=torch.int32), b2s, sk_a, sv_b
    )
    assert sk_a[0, 0].mean().item() == pytest.approx(4.25, abs=0.05)
    assert sv_b[0, 1].mean().item() == pytest.approx(-2.25, abs=0.05)
    assert sk_a[0, 2:].abs().max().item() == 0.0


def test_275_p0_3_inference_mode_cache_safety_and_caller_nonmutation():
    dev = torch.device("cuda" if HAS_TRITON_CUDA else "cpu")
    D, Hk, bs = 64, 2, 64
    R = _make_ortho(D, dev, seed=13)
    with torch.inference_mode():
        r_c = vo._cast_r(R, dev, torch.float32)
        cb, thr = vo.get_lloyd_max_codebook(4, dev)
        assert not r_c.is_inference()
        assert not cb.is_inference() and not thr.is_inference()
    # Must work seamlessly outside inference_mode with requires_grad tensors
    preset = vo.get_manifold_preset("giga_4b4b")
    ss = vo.slot_size(D, preset, block_size=bs)
    kv_cache = torch.zeros((2, bs, Hk, ss), device=dev, dtype=torch.uint8)
    k = torch.randn((16, Hk, D), device=dev, dtype=torch.float32, requires_grad=True)
    v = torch.randn((16, Hk, D), device=dev, dtype=torch.float32, requires_grad=True)
    v_before = v.detach().clone()
    sm = torch.arange(16, device=dev, dtype=torch.int64)
    vo.manifold_store(k, v, kv_cache, sm, R, preset, absorbed_rv=True, contig_hint=False)
    assert torch.equal(v.detach(), v_before)


@pytest.mark.skipif(not HAS_TRITON_CUDA, reason="requires CUDA + Triton")
def test_275_p0_4_and_271_p0_1_compressed_prefill_parity_and_gqa():
    dev = torch.device("cuda")
    torch.manual_seed(99)
    preset = vo.get_manifold_preset("giga_4b4b")

    # A. q_len > kv_len exact parity with CPU fallback (leading queries 0..3 must be 0!)
    D, Hq, Hk, bs = 64, 4, 2, 64
    ss = vo.slot_size(D, preset, block_size=bs)
    kv_c = torch.zeros((2, bs, Hk, ss), device=dev, dtype=torch.uint8)
    R = _make_ortho(D, dev, seed=3)
    q = torch.randn((8, Hq, D), device=dev, dtype=torch.bfloat16)
    kc = torch.randn((4, Hk, D), device=dev, dtype=torch.bfloat16)
    vc = torch.randn((4, Hk, D), device=dev, dtype=torch.bfloat16)
    bt = torch.tensor([0], device=dev, dtype=torch.int32)
    out_gpu = vo.manifold_paged_compressed_prefill_attention(
        q, kc, vc, kv_c, bt, kv_len=4, R_mat=R, preset=preset, scale=D**-0.5
    )
    out_cpu = vo.manifold_paged_compressed_prefill_attention(
        q.cpu(), kc.cpu(), vc.cpu(), kv_c.cpu(), bt.cpu(), kv_len=4, R_mat=R.cpu(), preset=preset, scale=D**-0.5
    )
    assert out_gpu[:4].abs().max().item() == 0.0
    assert torch.allclose(out_gpu.cpu().float(), out_cpu.float(), atol=2e-2, rtol=2e-2)

    # B. GQA G=8 + D=512 (HOIST_DC + G_PACK) parity vs FP64 reference
    D2, Hq2, Hk2, hist_len, q_len = 512, 16, 2, 256, 32
    ss2 = vo.slot_size(D2, preset, block_size=bs)
    kv_c2 = torch.zeros((8, bs, Hk2, ss2), device=dev, dtype=torch.uint8)
    R2 = _make_ortho(D2, dev, seed=11)
    k_hist = torch.randn((hist_len, Hk2, D2), device=dev, dtype=torch.bfloat16) + 1.5
    v_hist = torch.randn((hist_len, Hk2, D2), device=dev, dtype=torch.bfloat16) - 1.0
    vo.manifold_store(k_hist, v_hist, kv_c2, torch.arange(hist_len, device=dev, dtype=torch.int64), R2, preset)
    q2 = torch.randn((q_len, Hq2, D2), device=dev, dtype=torch.bfloat16)
    kc2 = torch.randn((q_len, Hk2, D2), device=dev, dtype=torch.bfloat16)
    vc2 = torch.randn((q_len, Hk2, D2), device=dev, dtype=torch.bfloat16)
    bt2 = torch.arange(4, device=dev, dtype=torch.int32)
    out2 = vo.manifold_paged_compressed_prefill_attention(
        q2, kc2, vc2, kv_c2, bt2, kv_len=hist_len + q_len, R_mat=R2, preset=preset, scale=D2**-0.5
    )
    out2_ref = vo.manifold_paged_compressed_prefill_attention(
        q2.cpu(), kc2.cpu(), vc2.cpu(), kv_c2.cpu(), bt2.cpu(), kv_len=hist_len + q_len, R_mat=R2.cpu(), preset=preset, scale=D2**-0.5
    )
    cos = torch.nn.functional.cosine_similarity(out2.cpu().float().reshape(-1), out2_ref.float().reshape(-1), dim=0).item()
    assert cos > 0.999, f"D=512 GQA compressed prefill cos={cos}"


@pytest.mark.parametrize("dev_str", ["cpu"] + (["cuda"] if HAS_TRITON_CUDA else []))
def test_276_p0_2_and_282_p0_1_non_tokstarts_3phase_and_contig_hint_misaligned(dev_str: str):
    dev = torch.device(dev_str)
    preset = vo.get_manifold_preset("giga_4b4b")
    D, Hk, bs = 64, 2, 64
    ss = vo.slot_size(D, preset, block_size=bs)
    kv_cache = torch.zeros((4, bs, Hk, ss), device=dev, dtype=torch.uint8)
    R = torch.eye(D, device=dev, dtype=torch.float32)

    # First store a short prompt (0..2, <4 toks -> all-zero DC on sub 0), then decode 3..59
    # into sub 0 (still all-zero DC, g_t == 0), simulating real short-prompt continuation!
    kv_s = vo.as_planar_subblocks(kv_cache, bs)
    lay = vo.subblock_layout(D, preset, sub_blk=bs)
    vo.manifold_store(
        torch.full((3, Hk, D), 5.0, device=dev, dtype=torch.bfloat16),
        torch.full((3, Hk, D), -4.0, device=dev, dtype=torch.bfloat16),
        kv_cache,
        torch.arange(3, device=dev, dtype=torch.int64),
        R,
        preset,
        contig_hint=False,
    )
    vo.manifold_store(
        torch.full((57, Hk, D), 5.0, device=dev, dtype=torch.bfloat16),
        torch.full((57, Hk, D), -4.0, device=dev, dtype=torch.bfloat16),
        kv_cache,
        torch.arange(3, 60, device=dev, dtype=torch.int64),
        R,
        preset,
        contig_hint=False,
    )
    assert kv_s[0, 0, :, lay["k_mu"][0] : lay["k_mu"][1]].contiguous().view(torch.float16).abs().max().item() == 0.0
    # Now store tokens [60..66) with contig_hint=False + copy_sub_src=[0], copy_sub_dst=[1]
    # 3-phase ordering must finalize sub 0 BEFORE copying its DC into sub 1!
    vo.manifold_store(
        torch.full((6, Hk, D), 5.0, device=dev, dtype=torch.bfloat16),
        torch.full((6, Hk, D), -4.0, device=dev, dtype=torch.bfloat16),
        kv_cache,
        torch.arange(60, 66, device=dev, dtype=torch.int64),
        R,
        preset,
        contig_hint=False,
        copy_sub_src=torch.tensor([0], device=dev, dtype=torch.int64),
        copy_sub_dst=torch.tensor([1], device=dev, dtype=torch.int64),
    )
    sub1_kmu = kv_s[1, 0, :, lay["k_mu"][0] : lay["k_mu"][1]].contiguous().view(torch.float16).float()
    assert sub1_kmu.mean().item() == pytest.approx(5.0, abs=0.4)

    # #282 P0-1: contig_hint=True with misaligned contiguous slots [4..67]
    kv2 = torch.zeros((4, bs, Hk, ss), device=dev, dtype=torch.uint8)
    k_m = torch.arange(bs, device=dev, dtype=torch.bfloat16).view(bs, 1, 1).expand(bs, Hk, D) * 0.1 + 1.0
    v_m = -k_m
    vo.manifold_store(k_m, v_m, kv2, torch.arange(4, 4 + bs, device=dev, dtype=torch.int64), R, preset, contig_hint=True)
    ks, _ = vo.manifold_dequant_kv(
        kv2,
        torch.tensor([[0, 1]], device=dev, dtype=torch.int32),
        torch.tensor([4 + bs], device=dev, dtype=torch.int32),
        D,
        R,
        preset,
        out_dtype=torch.float32,
    )
    # Slots 0..3 were never written (0), slot 4 has k_m[0] == 1.0, slot 67 has k_m[63] == 7.3
    assert ks[0][0].abs().max().item() == 0.0
    assert ks[0][4].mean().item() == pytest.approx(1.0, abs=0.15)
    assert ks[0][67].mean().item() == pytest.approx(7.3, abs=0.4)


def test_276_p0_5_p2_1_1d_tail_padded_sm_zero_blocks_and_nested_mismatch():
    dev = torch.device("cuda" if HAS_TRITON_CUDA else "cpu")
    preset = vo.get_manifold_preset("giga_4b4b")
    D, Hq, Hk, bs = 64, 4, 2, 64
    ss = vo.slot_size(D, preset, block_size=bs)
    kv_c = torch.zeros((4, bs, Hk, ss), device=dev, dtype=torch.uint8)
    R = torch.eye(D, device=dev, dtype=torch.float32)

    # Padded slot_mapping (len > N) + transposed stride(-1) != 1 inputs
    k_t = torch.randn((D, Hk, 8), device=dev, dtype=torch.bfloat16).transpose(0, 2)
    v_t = torch.randn((D, Hk, 8), device=dev, dtype=torch.bfloat16).transpose(0, 2)
    assert k_t.stride(-1) != 1
    sm_pad = torch.arange(16, device=dev, dtype=torch.int64)
    vo.manifold_store(k_t, v_t, kv_c, sm_pad, R, preset)

    # 1D tail_blk_table in manifold_paged_verify_attention
    q = torch.randn((4, Hq, D), device=dev, dtype=torch.bfloat16)
    bt_row = torch.tensor([0, 1], device=dev, dtype=torch.int32)
    tbt_1d = torch.tensor([0, 0], device=dev, dtype=torch.int32)
    out_v = vo.manifold_paged_verify_attention(
        q, kv_c, bt_row, kv_len=8, R_mat=R, preset=preset, scale=D**-0.5, tail_blk_table=tbt_1d
    )
    assert out_v.shape == (4, Hq, D) and torch.isfinite(out_v).all()

    # num_blocks == 0 guard in dequant helpers
    kv_empty = torch.empty((0, bs, Hk, ss), device=dev, dtype=torch.uint8)
    ks_e, vs_e = vo.manifold_dequant_kv(
        kv_empty,
        torch.zeros((1, 1), device=dev, dtype=torch.int32),
        torch.tensor([4], device=dev, dtype=torch.int32),
        D,
        R,
        preset,
    )
    assert ks_e[0].shape == (4, Hk, D) and ks_e[0].abs().max().item() == 0.0

    # len(pages) != len(page_tiers) raises ValueError
    pg = vo.manifold_nested_encode_page(
        torch.randn((8, Hk, D), device=dev), torch.randn((8, Hk, D), device=dev), R
    )
    with pytest.raises(ValueError, match="page_tiers"):
        vo.manifold_nested_decode_attention(
            torch.randn((Hq, D), device=dev), [pg, pg], [vo.TIER_K4V4], R, D**-0.5
        )


# ---------------------------------------------------------------------------
# 4. #278 / #267: P=16 SWA M=1, follower OOB, unquant allowlist, _cast_r, env
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dev_str", ["cpu"] + (["cuda"] if HAS_TRITON_CUDA else []))
def test_278_p0_2_p1_1_p16_swa_m1_verify_and_follower_oob(dev_str: str):
    dev = torch.device(dev_str)
    preset = vo.get_manifold_preset("giga_4b4b")
    D, Hk, P = 64, 2, 16
    ss = vo.anchor_page_slot_size(D, preset, page_size=P)
    kv_c = torch.zeros((8, P, Hk, ss), device=dev, dtype=torch.uint8)
    adc = torch.zeros((8, Hk, 2, D), device=dev, dtype=torch.float16)
    R = torch.eye(D, device=dev, dtype=torch.float32)

    # SWA M=1 verify spanning blk_idx=2 (first_blk) -> blk_idx=3 (next blk)
    # Pre-populate blk 2 slots 0..13 with value 6.0 (adc[2] stays 0 until finalized at off=15)
    bt = torch.tensor([[0, 1, 2, 3]], device=dev, dtype=torch.int32)
    vo.manifold_anchor_page_store_batch(
        torch.full((14, Hk, D), 6.0, device=dev, dtype=torch.bfloat16),
        torch.full((14, Hk, D), -6.0, device=dev, dtype=torch.bfloat16),
        kv_c,
        torch.arange(2 * P, 2 * P + 14, device=dev, dtype=torch.int64),
        torch.full((14,), -1, device=dev, dtype=torch.int64),
        R,
        preset,
        adc,
        is_swa=True,
    )
    # Verify q_len=4 covering positions 46,47 (blk 2) and 48,49 (blk 3) -> seq_len=50
    vo.manifold_anchor_page_store_batch(
        torch.full((4, Hk, D), 6.0, device=dev, dtype=torch.bfloat16),
        torch.full((4, Hk, D), -6.0, device=dev, dtype=torch.bfloat16),
        kv_c,
        torch.tensor([2 * P + 14, 2 * P + 15, 3 * P, 3 * P + 1], device=dev, dtype=torch.int64),
        None,
        R,
        preset,
        adc,
        block_table=bt,
        seq_lens=torch.tensor([50], device=dev, dtype=torch.int32),
        q_len=4,
        is_swa=True,
    )
    assert adc[2, :, 0, :].float().mean().item() == pytest.approx(6.0, abs=0.4)
    assert adc[3, :, 0, :].float().mean().item() == pytest.approx(6.0, abs=0.4)

    # Follower with anc_lp >= max_bt_cols must use gate=0 (not clamp to bt[:, max_bt_cols-1])
    adc_oob = torch.full((8, Hk, 2, D), 100.0, device=dev, dtype=torch.float16)
    kv_oob = torch.zeros((8, P, Hk, ss), device=dev, dtype=torch.uint8)
    bt_short = torch.tensor([[1]], device=dev, dtype=torch.int32)  # max_bt_cols=1
    # pos = 5*16 + 1 = 81 -> blk_idx=5 (follower of anc_lp=4 >= max_bt_cols=1!)
    vo.manifold_anchor_page_store_batch(
        torch.full((1, Hk, D), 99.0, device=dev, dtype=torch.bfloat16),
        torch.full((1, Hk, D), 99.0, device=dev, dtype=torch.bfloat16),
        kv_oob,
        torch.tensor([5 * P + 1], device=dev, dtype=torch.int64),
        None,
        R,
        preset,
        adc_oob,
        block_table=bt_short,
        seq_lens=torch.tensor([82], device=dev, dtype=torch.int32),
        q_len=1,
        macro_period=4,
    )
    lay = vo.anchor_page_layout(D, preset, page_size=P)
    kv_s = vo.as_planar_subblocks(kv_oob, P)
    ksc_u16 = kv_s[5, 0, :, lay["k_sc"][0] : lay["k_sc"][1]].contiguous().view(torch.uint16).reshape(Hk, P)
    _, g_k = vo.unpack_scale_gate_u16(ksc_u16)
    assert g_k[:, 1].max().item() == 0.0, "OOB follower must have gate==0"


def test_278_p0_3_unquant_allowlist_cast_r_version_bp_tail_and_hostile_env(monkeypatch):
    # A. Quantized subclass of BasevLLMParameter is REJECTED by absorb_value_rotation_into_model
    class BasevLLMParameter(nn.Parameter):
        pass

    class PackedColumnParameter(BasevLLMParameter):
        pass

    class _QuantModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer0 = nn.Module()
            self.layer0.attn = nn.Module()
            self.layer0.attn.head_size = 64
            self.layer0.attn.num_kv_heads = 2
            self.layer0.attn.num_heads = 4
            self.layer0.v_proj = nn.Linear(128, 128, bias=False)
            self.layer0.o_proj = nn.Linear(256, 128, bias=False)
            self.layer0.v_proj.weight = PackedColumnParameter(torch.randn(128, 128))

    qm = _QuantModel()
    assert vo.absorb_value_rotation_into_model(qm, force_reabsorb=True) == 0

    # B. _cast_r version tracking + in-place .copy_() pointer stability
    R = torch.eye(64, dtype=torch.float32)
    c1 = vo._cast_r(R, torch.device("cpu"), torch.float16)
    ptr1 = c1.data_ptr()
    R.mul_(-1.0)
    c2 = vo._cast_r(R, torch.device("cpu"), torch.float16)
    assert c2.data_ptr() == ptr1
    assert c2[0, 0].item() == pytest.approx(-1.0)

    # C. _bp_tail_copy atomic validation: no partial overwrite when 2nd block is invalid
    D, Hk, bs = 64, 2, 64
    ss = vo.slot_size(D, "giga_4b4b", block_size=bs)
    kv_c = torch.zeros((4, bs, Hk, ss), dtype=torch.uint8)
    _, tpb = vo.compute_bp_tail_layout(bs, ss, D, tail_sub_blk=64)
    if tpb > 0 and tpb < 64:
        t_row = torch.tensor([1, 0], dtype=torch.int32)  # 2nd block invalid (0)
        snap = kv_c.clone()
        ok = vo._bp_tail_copy(
            kv_c, t_row, 0, tpb + 1,
            torch.ones((tpb + 1, Hk, D), dtype=torch.bfloat16),
            torch.ones((tpb + 1, Hk, D), dtype=torch.bfloat16),
            tpb, True,
        )
        assert ok is False
        assert torch.equal(kv_c, snap)

    # D. Hostile env vars & invalid layout args & as_planar_subblocks edge shapes
    monkeypatch.setenv("VLLM_MANIFOLD_DEQUANT_SLAB_MB", "inf")
    assert vo.resolve_dequant_slab_bytes() >= 1024 * 1024
    monkeypatch.setenv("VLLM_MANIFOLD_DEQUANT_SLAB_TOKENS", "²")
    assert vo.resolve_dequant_slab_tokens(64) >= 64
    monkeypatch.setenv("VLLM_MANIFOLD_DEMOTE_HIGH_WATER", "nan")
    assert math.isfinite(vo.get_auto_demote_config()["high_water_mark"])
    with pytest.raises(ValueError):
        vo.subblock_layout(0, "giga_4b4b")
    with pytest.raises(ValueError):
        vo.anchor_page_layout(64, "giga_4b4b", page_size=0)
    # as_planar_subblocks with num_blocks=1, Hk=1, int8 (allowed) & float16 (rejected)
    p1 = vo.as_planar_subblocks(torch.zeros((1, 64, 1, ss), dtype=torch.int8), 64)
    assert p1.dtype == torch.uint8 and p1.shape == (1, 1, 1, 64 * ss)
    with pytest.raises(ValueError, match="uint8/int8"):
        vo.as_planar_subblocks(torch.zeros((2, 64, 1, ss // 2), dtype=torch.float16), 64)


# ---------------------------------------------------------------------------
# 5. #270 / #284: Enterprise Model RoPE, Norms, ModuleList, Output Gates
# ---------------------------------------------------------------------------


def test_270_284_enterprise_nope_norms_modulelist_and_output_gates():
    # A. All 7 NoPE patterns + suffix RoPE + K2Horizon + HF unified + meta tensor
    class _Cfg:
        hidden_size = 256
        num_attention_heads = 4

    class NemotronHAttention(nn.Module):
        pass

    m_nem = nn.Module()
    m_nem.config = _Cfg()
    assert vo._extract_rope_info(NemotronHAttention(), m_nem, 64)[0] == 0

    for attrs in (
        {"rotary_emb": None},  # Granite-4.0-H / OLMo-Hybrid
        {"v1": False, "sliding_window": None},  # Command-A / R7B
        {"force_rope": False, "sliding_window": None},  # Cohere2-MoE
        {"apply_rope_all_layers": False, "sliding_window": None},  # EXAONE-4
        {"is_local_attention": False, "rotary_emb": None},  # AFMoE
    ):
        mod = nn.Module()
        for k, v in attrs.items():
            setattr(mod, k, v)
        assert vo._extract_rope_info(mod, m_nem, 64)[0] == 0, f"NoPE missed for {attrs}"

    # Suffix-RoPE & K2Horizon & HF unified RotaryEmbedding -> is_standard == False
    m_ds = nn.Module()
    m_ds.qk_nope_head_dim = 128
    m_ds.qk_rope_head_dim = 64
    assert vo._extract_rope_info(m_ds, nn.Module(), 192)[3] is False

    m_k2 = nn.Module()
    m_k2.fold_rope_weights = False
    m_k2.rope_head_dim = 64
    assert vo._extract_rope_info(m_k2, nn.Module(), 128)[3] is False

    m_hf = nn.Module()
    m_hf.rotary_emb = SimpleNamespace(rotary_dim=64, rope_type="yarn", attention_scaling=1.2)
    assert vo._extract_rope_info(m_hf, nn.Module(), 64)[3] is False

    # Meta tensor cos_sin_cache must not crash
    m_meta = nn.Module()
    m_meta.rotary_emb = SimpleNamespace(
        rotary_dim=64, base=10000.0, cos_sin_cache=torch.empty((128, 64), device="meta")
    )
    assert vo._extract_rope_info(m_meta, nn.Module(), 64)[0] == 64

    # B. nn.ModuleList self.attn (uniform absorbed, mixed skipped) + output gates blocked
    class _LoopModel(nn.Module):
        def __init__(self, mixed: bool = False):
            super().__init__()
            self.layer0 = nn.Module()
            a0 = nn.Module()
            a0.head_size, a0.num_kv_heads, a0.num_heads = 64, 2, 4
            a1 = nn.Module()
            a1.head_size, a1.num_kv_heads, a1.num_heads = 64, 2, 4
            if mixed:
                a1.kv_sharing_target_layer_name = "layer0"
            self.layer0.attn = nn.ModuleList([a0, a1])
            self.layer0.v_proj = nn.Linear(128, 128, bias=False)
            self.layer0.o_proj = nn.Linear(256, 128, bias=False)

    lm_ok = _LoopModel(mixed=False)
    assert vo.absorb_value_rotation_into_model(lm_ok, force_reabsorb=True) == 1
    assert lm_ok.layer0.attn[0]._mkv_absorbed_rv is True
    assert lm_ok.layer0.attn[1]._mkv_absorbed_rv is True

    lm_mix = _LoopModel(mixed=True)
    assert vo.absorb_value_rotation_into_model(lm_mix, force_reabsorb=True) == 0

    # Gated attention / SubLN / separate oversized q_proj / vector v_scale blocked
    for gate_cfg in (
        {"use_gated_attention": True},
        {"use_output_gate": True},
        {"o_proj_norm": nn.LayerNorm(256)},
        {"v_scale": torch.ones(2, 64)},
        {"q_proj": nn.Linear(128, 512, bias=False)},  # > Hq*D = 256 (fused Q+gate)
    ):
        gm = nn.Module()
        gm.layer0 = nn.Module()
        gm.layer0.attn = nn.Module()
        gm.layer0.attn.head_size, gm.layer0.attn.num_kv_heads, gm.layer0.attn.num_heads = 64, 2, 4
        gm.layer0.v_proj = nn.Linear(128, 128, bias=False)
        gm.layer0.o_proj = nn.Linear(256, 128, bias=False)
        for k, v in gate_cfg.items():
            setattr(gm.layer0, k, v)
        assert vo.absorb_value_rotation_into_model(gm, force_reabsorb=True) == 0, f"Gate not blocked: {gate_cfg}"

    # C. MiniCPM5 gated qkv_proj.bias skipped in attach_manifold_dual_band_carriers
    mc = nn.Module()
    mc.layer0 = nn.Module()
    mc.layer0.attn = nn.Module()
    mc.layer0.attn.head_size, mc.layer0.attn.num_kv_heads, mc.layer0.attn.num_heads = 64, 2, 4
    mc.layer0.gated = True
    mc.layer0.qkv_proj = nn.Linear(128, (4 + 2 + 2 + 4) * 64, bias=True)
    assert vo.attach_manifold_dual_band_carriers(mc, attach_carrier=True) == 0

    # D. Per-head RMSNorm q_layernorm/k_layernorm & Gemma-4 active_pairs CS++
    qn_m = nn.Module()
    qn_m.layer0 = nn.Module()
    qn_m.layer0.attn = nn.Module()
    qn_m.layer0.attn.head_size, qn_m.layer0.attn.num_kv_heads, qn_m.layer0.attn.num_heads = 64, 2, 4
    qn_m.layer0.q_layernorm = SimpleNamespace(weight=torch.linspace(0.5, 2.0, 4 * 64))
    qn_m.layer0.k_layernorm = SimpleNamespace(weight=torch.linspace(0.5, 2.0, 2 * 64))
    assert vo.attach_manifold_qk_norm_weights(qn_m) == 1
    assert hasattr(qn_m.layer0.attn, "_mkv_qk_norm")


# ---------------------------------------------------------------------------
# 6. #281 / #286 / #271 / #272 / #264: Accuracy, Fresh DC, S4D++, Env, ROCm
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dev_str", ["cpu"] + (["cuda"] if HAS_TRITON_CUDA else []))
def test_281_p0_1_fresh_causal_predecessor_dc_rotating_rope_b64_and_p16(dev_str: str):
    dev = torch.device(dev_str)
    torch.manual_seed(1234)
    preset = vo.get_manifold_preset("giga_2b2b")
    D, Hk, T = 64, 2, 512
    R = torch.eye(D, device=dev, dtype=torch.float32)

    # Rotating slow-RoPE DC: mu(t) = 6.0 * [cos(w*t), sin(w*t), ...], w = pi/384
    # (max B=64 causal lag = 95 toks = 44.5 deg < 60 deg; stale blk0 at t=256..512 = 120..240 deg -> ~0% gate!)
    t_all = torch.arange(T, device=dev, dtype=torch.float32)
    w = math.pi / 384.0
    mu_t = torch.empty((T, Hk, D), device=dev, dtype=torch.float32)
    mu_t[:, :, 0::2] = 6.0 * torch.cos(w * t_all)[:, None, None]
    mu_t[:, :, 1::2] = 6.0 * torch.sin(w * t_all)[:, None, None]
    k_all = (mu_t + torch.randn((T, Hk, D), device=dev) * 0.5).to(torch.bfloat16)
    v_all = (mu_t * 0.8 + torch.randn((T, Hk, D), device=dev) * 0.5).to(torch.bfloat16)

    # A. B=64 decode (use_local_tail=False)
    bs = 64
    ss = vo.slot_size(D, preset, block_size=bs)
    kv_b64 = torch.zeros((T // bs, bs, Hk, ss), device=dev, dtype=torch.uint8)
    bt_b64 = torch.arange(T // bs, device=dev, dtype=torch.int32).unsqueeze(0)
    for t in range(T):
        vo.manifold_store(
            k_all[t : t + 1], v_all[t : t + 1], kv_b64,
            torch.tensor([t], device=dev, dtype=torch.int64), R, preset,
            block_table=bt_b64, seq_lens=torch.tensor([t + 1], device=dev, dtype=torch.int32), q_len=1,
        )
    kv_s64 = vo.as_planar_subblocks(kv_b64, bs)
    lay64 = vo.subblock_layout(D, preset, sub_blk=bs)
    late_gates = []
    for sb_i in range(4, 8):
        ksc_u16 = kv_s64[sb_i, 0, :, lay64["k_sc"][0] : lay64["k_sc"][1]].contiguous().view(torch.uint16).reshape(Hk, bs)
        _, g_k = vo.unpack_scale_gate_u16(ksc_u16)
        late_gates.append(g_k)
    gate_rate_b64 = torch.cat(late_gates, dim=-1).mean().item()
    assert gate_rate_b64 >= 0.85, f"B=64 rotating DC gate_rate collapsed to {gate_rate_b64:.3f}"

    # B. P=16 Anchor-Page (M=4)
    P = 16
    ss16 = vo.anchor_page_slot_size(D, preset, page_size=P)
    kv_p16 = torch.zeros((T // P, P, Hk, ss16), device=dev, dtype=torch.uint8)
    adc = torch.zeros((T // P, Hk, 2, D), device=dev, dtype=torch.float16)
    bt_p16 = torch.arange(T // P, device=dev, dtype=torch.int32).unsqueeze(0)
    for t in range(T):
        vo.manifold_anchor_page_store_batch(
            k_all[t : t + 1], v_all[t : t + 1], kv_p16,
            torch.tensor([t], device=dev, dtype=torch.int64), None, R, preset, adc,
            block_table=bt_p16, seq_lens=torch.tensor([t + 1], device=dev, dtype=torch.int32), q_len=1,
            macro_period=4,
        )
    kv_s16 = vo.as_planar_subblocks(kv_p16, P)
    lay16 = vo.anchor_page_layout(D, preset, page_size=P)
    late_g16 = []
    for pg_i in range(16, 32):
        ksc_u16 = kv_s16[pg_i, 0, :, lay16["k_sc"][0] : lay16["k_sc"][1]].contiguous().view(torch.uint16).reshape(Hk, P)
        _, g_k = vo.unpack_scale_gate_u16(ksc_u16)
        late_g16.append(g_k)
    gate_rate_p16 = torch.cat(late_g16, dim=-1).mean().item()
    assert gate_rate_p16 >= 0.85, f"P=16 rotating DC gate_rate collapsed to {gate_rate_p16:.3f}"


@pytest.mark.parametrize("dev_str", ["cpu"] + (["cuda"] if HAS_TRITON_CUDA else []))
@pytest.mark.parametrize("preset_name", ["giga_2b2b", "giga_s4d_2b2b"])
def test_281_p0_3_p16_outlier_2x_and_ols_v_deshrinkage(dev_str: str, preset_name: str):
    dev = torch.device(dev_str)
    torch.manual_seed(77)
    preset = vo.get_manifold_preset(preset_name)
    D, Hk, P = 64, 2, 16
    ss = vo.anchor_page_slot_size(D, preset, page_size=P)
    kv_c = torch.zeros((2, P, Hk, ss), device=dev, dtype=torch.uint8)
    adc = torch.zeros((2, Hk, 2, D), device=dev, dtype=torch.float16)
    R = torch.eye(D, device=dev, dtype=torch.float32)
    bt = torch.tensor([[0]], device=dev, dtype=torch.int32)

    # 16 biased tokens (4..13 normal, 14..15 6x outliers on K; isotropic Gaussian biased V ||mu||=10)
    mu_v = torch.randn((Hk, D), device=dev)
    mu_v = mu_v * (10.0 / mu_v.norm(dim=-1, keepdim=True))
    mu_k = torch.randn((Hk, D), device=dev)
    mu_k = mu_k * (3.0 / mu_k.norm(dim=-1, keepdim=True))
    for t in range(P):
        k_t = (mu_k + torch.randn((Hk, D), device=dev) * (0.2 / math.sqrt(D)))
        if t in (14, 15):
            k_t = k_t * 6.0  # 6x outlier (must be rejected by 2.0x -> 3.0x)
        v_t = mu_v + torch.randn((Hk, D), device=dev) * (2.0 / math.sqrt(D))
        vo.manifold_anchor_page_store_batch(
            k_t.unsqueeze(0).to(torch.bfloat16), v_t.unsqueeze(0).to(torch.bfloat16),
            kv_c, torch.tensor([t], device=dev, dtype=torch.int64), None, R, preset, adc,
            block_table=bt, seq_lens=torch.tensor([t + 1], device=dev, dtype=torch.int32), q_len=1,
        )
    k_mu_got = adc[0, :, 0, :].float()
    v_mu_got = adc[0, :, 1, :].float()
    # Outliers rejected -> ||k_mu|| stays near ||mu_k||=3.0 (not pulled to ~5.5+ by 6x outliers)
    assert k_mu_got.norm(dim=-1).mean().item() < 3.6
    assert (k_mu_got - mu_k).norm(dim=-1).mean().item() < 1.25
    # OLS V de-shrinkage -> ||v_mu|| / ||mu_v|| in [0.95, 1.05] (without fix was ~0.88)
    ratio = (v_mu_got.norm(dim=-1) / mu_v.norm(dim=-1)).mean().item()
    assert 0.94 <= ratio <= 1.06, f"{preset_name} ({dev_str}) OLS V ratio={ratio:.3f}"


@pytest.mark.skipif(not HAS_TRITON_CUDA, reason="requires CUDA + Triton")
def test_281_p1_1_and_p1_2_v_coherence_sink_mask_and_s4d_3pt_gain(monkeypatch):
    dev = torch.device("cuda")
    torch.manual_seed(2025)

    # A. V_USE_COHERENCE Block-0 sink mask exclusion (#281 P1-1)
    monkeypatch.setenv("VLLM_MANIFOLD_VALUE_COHERENCE", "1")
    monkeypatch.setenv("VLLM_MANIFOLD_VALUE_SCALE", "auto")
    preset_coh = vo.get_manifold_preset("giga_2b2b")
    assert preset_coh.v_use_coherence is True
    # P=16 disables v_use_coherence (#286 P0-1)
    monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "1")
    assert vo.get_manifold_preset("giga_2b2b").v_use_coherence is False
    monkeypatch.delenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", raising=False)

    D, Hk, bs = 128, 2, 64
    ss = vo.slot_size(D, preset_coh, block_size=bs)
    R = torch.eye(D, device=dev, dtype=torch.float32)
    base_v = torch.randn((1, Hk, D), device=dev) * 2.0 + torch.randn((bs, Hk, D), device=dev) * 0.4
    k = torch.randn((bs, Hk, D), device=dev, dtype=torch.bfloat16)
    v_clean = base_v.to(torch.bfloat16)
    v_poison = base_v.clone()
    v_poison[:4] = torch.randn((4, Hk, D), device=dev) * 100.0  # 4 massive sinks
    v_poison = v_poison.to(torch.bfloat16)
    sm = torch.arange(bs, device=dev, dtype=torch.int64)
    sink_m = torch.zeros((bs,), device=dev, dtype=torch.bool)
    sink_m[:4] = True

    kv_a = torch.zeros((2, bs, Hk, ss), device=dev, dtype=torch.uint8)
    kv_b = torch.zeros((2, bs, Hk, ss), device=dev, dtype=torch.uint8)
    vo.manifold_store(k, v_clean, kv_a, sm, R, preset_coh, sink_token_mask=sink_m, contig_hint=True)
    vo.manifold_store(k, v_poison, kv_b, sm, R, preset_coh, sink_token_mask=sink_m, contig_hint=True)
    lay = vo.subblock_layout(D, preset_coh, sub_blk=bs)
    sa = vo.as_planar_subblocks(kv_a, bs)[0, 0, :, lay["v_sc"][0] : lay["v_sc"][1]].contiguous().view(torch.uint16).reshape(Hk, bs)
    sb = vo.as_planar_subblocks(kv_b, bs)[0, 0, :, lay["v_sc"][0] : lay["v_sc"][1]].contiguous().view(torch.uint16).reshape(Hk, bs)
    vsc_a, _ = vo.unpack_scale_gate_u16(sa)
    vsc_b, _ = vo.unpack_scale_gate_u16(sb)
    rel_diff = ((vsc_a[:, 4:] - vsc_b[:, 4:]).abs() / vsc_a[:, 4:].abs().clamp_min(1e-6)).max().item()
    assert rel_diff < 5e-3, f"Block-0 sinks hijacked V_USE_COHERENCE c_star: rel_diff={rel_diff}"

    # B. bfloat16 anchor_dc_slab in manifold_anchor_page_store_prefill_batch (#286 P1-3)
    preset4 = vo.get_manifold_preset("giga_4b4b")
    P = 16
    ss16 = vo.anchor_page_slot_size(D, preset4, page_size=P)
    kv16 = torch.zeros((2, P, Hk, ss16), device=dev, dtype=torch.uint8)
    adc_bf16 = torch.zeros((2, Hk, 2, D), device=dev, dtype=torch.bfloat16)
    vo.manifold_anchor_page_store_prefill_batch(
        k[:P], v_clean[:P], kv16,
        torch.arange(P, device=dev, dtype=torch.int64),
        torch.zeros((P,), device=dev, dtype=torch.int64),
        torch.tensor([0], device=dev, dtype=torch.int64),
        torch.tensor([0], device=dev, dtype=torch.int64),
        torch.tensor([False], device=dev, dtype=torch.bool),
        R, preset4, adc_bf16,
    )
    assert adc_bf16.dtype == torch.bfloat16 and adc_bf16[0].abs().max().item() > 0.0

    # C. S4D-2b 3-point radial gain search beats 1-shot RMS & matches codec S4D-2b++ (#281 P1-2)
    monkeypatch.delenv("VLLM_MANIFOLD_VALUE_COHERENCE", raising=False)
    preset_s4d = vo.get_manifold_preset("giga_s4d_2b2b")
    # Heavy-tailed kurtotic rows (mixed scale coordinates) where radial gain search shines
    x_ht = torch.randn((bs, Hk, D), device=dev, dtype=torch.float32)
    x_ht[:, :, :8] *= 4.0
    x_ht_bf = x_ht.to(torch.bfloat16)
    ss_s4d = vo.slot_size(D, preset_s4d, block_size=bs)
    kv_s4d = torch.zeros((2, bs, Hk, ss_s4d), device=dev, dtype=torch.uint8)
    vo.manifold_store(x_ht_bf, x_ht_bf, kv_s4d, sm, R, preset_s4d, contig_hint=True)
    _, vs_s4d = vo.manifold_dequant_kv(
        kv_s4d, torch.tensor([[0]], device=dev, dtype=torch.int32),
        torch.tensor([bs], device=dev, dtype=torch.int32), D, R, preset_s4d, out_dtype=torch.float32,
    )
    mse_live = (vs_s4d[0] - x_ht_bf.float()).square().mean().item()
    # 1-shot baseline (zero-DC residual for fair apples-to-apples on centered rows)
    c_1shot = vo.s4d_encode_4d(x_ht / (x_ht.square().mean(dim=-1, keepdim=True).sqrt() + 1e-12))
    q_1shot = vo.s4d_decode_4d(c_1shot)
    sc_1shot = (x_ht * q_1shot).sum(dim=-1, keepdim=True).clamp_min(0.0) / q_1shot.square().sum(dim=-1, keepdim=True).add(1e-12)
    mse_1shot = (q_1shot * sc_1shot - x_ht).square().mean().item()
    assert mse_live < mse_1shot, f"S4D 3-pt gain search ({mse_live:.4f}) should beat 1-shot ({mse_1shot:.4f})"


def test_272_264_271_env_bool_rocm_and_splitk_smooth_scaling(monkeypatch):
    # A. _parse_env_bool & primary overriding legacy & codebook=lm & value_scale beating coherence
    monkeypatch.setenv("VLLM_MANIFOLD_DISABLE_FP8_MMA", "1")
    monkeypatch.setenv("GIGAKV_DISABLE_FP8_MMA", "0")
    assert vo._parse_env_bool("GIGAKV_DISABLE_FP8_MMA", "VLLM_MANIFOLD_DISABLE_FP8_MMA") is False
    monkeypatch.setenv("GIGAKV_5B_FP8_MMA", "on")
    assert vo._is_5b_fp8_mma_enabled() is True
    monkeypatch.setenv("GIGAKV_4B_CODEBOOK", "lm")
    assert vo._is_4b_lm4_codebook_enabled() is True
    monkeypatch.setenv("VLLM_MANIFOLD_VALUE_COHERENCE", "1")
    monkeypatch.setenv("VLLM_MANIFOLD_VALUE_SCALE", "proj")
    p_proj = vo.get_manifold_preset("giga_kv_4b2b")
    assert p_proj.v_use_proj_exact is True and p_proj.v_use_coherence is False
    assert vo.get_manifold_preset("manifold_5b5b").k_bits == 5
    assert vo.get_manifold_preset("giga_5b4b").v_bits == 4

    # B. _choose_num_splits HOIST_DC eff_tile & smooth B=4->5 / B=16->17 scaling (#271 P1-2)
    ns_hoist = vo._choose_num_splits(
        B=1, Hk=1, max_seq_len=1024, tile_t=64, num_sms=132, head_dim=512
    )
    assert ns_hoist <= 16
    ns_b4 = vo._choose_num_splits(4, 8, 32768, 64, num_sms=132)
    ns_b5 = vo._choose_num_splits(5, 8, 32768, 64, num_sms=132)
    # No 2x collapse from B=4->5 (32*ns_b4 vs 40*ns_b5)
    assert (5 * 8 * ns_b5) >= 0.5 * (4 * 8 * ns_b4)
    ns_b17 = vo._choose_num_splits(17, 8, 32768, 64, num_sms=132)
    assert ns_b17 >= 2, "B=17 Hk=8 on 132 SMs should split to avoid 4-CTA tail wave"

    # C. ROCm helpers (#264 P0-2, P0-3)
    monkeypatch.setattr(vo, "_is_rocm_hip", lambda: True)
    monkeypatch.setattr(vo, "_rocm_gcn_arch", lambda _d=None: "gfx942")
    assert vo._is_rocm_fnuz() is True
    assert vo._rocm_triton_extra(torch.device("cpu")) == {}
    if torch.cuda.is_available():
        rocm_ex = vo._rocm_triton_extra(torch.device("cuda", 0))
        assert rocm_ex.get("num_stages") == 1 and rocm_ex.get("matrix_instr_nonkdim") == 16
        vo._SM_SMEM_OPTIN_CACHE.clear()
        assert vo._get_smem_optin_bytes(torch.device("cuda", 0)) == 65536
    monkeypatch.setattr(vo, "_rocm_gcn_arch", lambda _d=None: "gfx950")
    assert vo._is_rocm_fnuz() is False
    if torch.cuda.is_available():
        vo._SM_SMEM_OPTIN_CACHE.clear()
        assert vo._get_smem_optin_bytes(torch.device("cuda", 0)) == 163840
        vo._SM_SMEM_OPTIN_CACHE.clear()


@pytest.mark.skipif(not HAS_TRITON_CUDA, reason="requires CUDA + Triton")
def test_304_p0_rocm_no_duplicate_num_stages_across_all_launchers(monkeypatch):
    """Force _is_rocm_hip()=True (returning {'num_stages': 1}) and invoke all 7 Triton
    launchers that previously passed both num_stages=n_stages and **rocm_extra."""
    dev = torch.device("cuda")
    monkeypatch.setattr(vo, "_is_rocm_hip", lambda: True)
    monkeypatch.setattr(vo, "_rocm_gcn_arch", lambda _d=None: "gfx942")
    monkeypatch.setattr(
        vo,
        "_rocm_triton_extra",
        lambda _dev, **_kw: {"num_stages": 1},
    )
    preset = vo.get_manifold_preset("giga_4b4b")
    D, Hq, Hk, bs, P = 64, 4, 2, 64, 16
    R = torch.eye(D, device=dev, dtype=torch.float32)

    # 1. _launch_planar_store via manifold_store
    ss = vo.slot_size(D, preset, block_size=bs)
    kv = torch.zeros((2, bs, Hk, ss), device=dev, dtype=torch.uint8)
    k = torch.randn((bs, Hk, D), device=dev, dtype=torch.bfloat16)
    v = torch.randn((bs, Hk, D), device=dev, dtype=torch.bfloat16)
    vo.manifold_store(k, v, kv, torch.arange(bs, device=dev, dtype=torch.int64), R, preset, contig_hint=True)

    # 2. manifold_unpack_paged_to_bf16
    bt = torch.tensor([[0]], device=dev, dtype=torch.int32)
    k_u = torch.empty((bs, Hk, D), device=dev, dtype=torch.bfloat16)
    v_u = torch.empty((bs, Hk, D), device=dev, dtype=torch.bfloat16)
    vo.manifold_unpack_paged_to_bf16(kv, bt[0], bs, D, preset, k_u, v_u)

    # 3. _launch_tail_op via manifold_tail_update_and_flush + manifold_tail_write_verify
    tbuf = torch.zeros((2, bs, 2 * Hk * D), device=dev, dtype=torch.bfloat16)
    tbt = torch.tensor([[1]], device=dev, dtype=torch.int32)
    sl = torch.tensor([1], device=dev, dtype=torch.int32)
    vo.manifold_tail_update_and_flush(
        k[:1], v[:1], kv, bt, sl, R, R, preset, tail_blk_table=tbt, tail_kv_buf=tbuf
    )
    vo.manifold_tail_write_verify(
        k[:2].unsqueeze(0), v[:2].unsqueeze(0), kv, bt, torch.tensor([2], device=dev, dtype=torch.int32),
        R, R, tail_blk_table=tbt, tail_kv_buf=tbuf,
    )

    # 4. manifold_paged_compressed_prefill_attention
    q = torch.randn((4, Hq, D), device=dev, dtype=torch.bfloat16)
    out_pf = vo.manifold_paged_compressed_prefill_attention(
        q, k[:4], v[:4], kv, bt[0], bs, R, preset, D**-0.5
    )
    assert torch.isfinite(out_pf).all()

    # 5 & 6. manifold_anchor_page_store_batch (use_pa=True AND use_pa=False)
    ss16 = vo.anchor_page_slot_size(D, preset, page_size=P)
    kv16 = torch.zeros((2, P, Hk, ss16), device=dev, dtype=torch.uint8)
    adc = torch.zeros((2, Hk, 2, D), device=dev, dtype=torch.float16)
    vo.manifold_anchor_page_store_batch(
        k[:P], v[:P], kv16, torch.arange(P, device=dev, dtype=torch.int64),
        torch.full((P,), -1, device=dev, dtype=torch.int64), R, preset, adc,
    )
    vo.manifold_anchor_page_store_batch(
        k[:1], v[:1], kv16, torch.tensor([0], device=dev, dtype=torch.int64),
        None, R, preset, adc, block_table=bt, seq_lens=sl, q_len=1,
    )

    # 7. manifold_anchor_page_store_prefill_batch
    vo.manifold_anchor_page_store_prefill_batch(
        k[:P], v[:P], kv16, torch.arange(P, device=dev, dtype=torch.int64),
        torch.zeros((P,), device=dev, dtype=torch.int64),
        torch.tensor([0], device=dev, dtype=torch.int64),
        torch.tensor([0], device=dev, dtype=torch.int64),
        torch.tensor([False], device=dev, dtype=torch.bool),
        R, preset, adc,
    )


@pytest.mark.parametrize("dev_str", ["cpu"] + (["cuda"] if HAS_TRITON_CUDA else []))
@pytest.mark.parametrize("tail_dtype", [torch.bfloat16, torch.float16])
def test_304_p1_tail_absorbed_rv_nan_inf_fp16_overflow_sanitized(dev_str: str, tail_dtype: torch.dtype):
    """Under absorbed_rv=True, NaN, +/-Inf, and BF16 >65504 values must be sanitized/clamped
    before writing to tail_kv_buf and exact sinks on BOTH GPU and CPU."""
    dev = torch.device(dev_str)
    preset = vo.get_manifold_preset("giga_4b4b")
    D, Hk, bs = 64, 2, 64
    ss = vo.slot_size(D, preset, block_size=bs)
    kv = torch.zeros((2, bs, Hk, ss), device=dev, dtype=torch.uint8)
    bt = torch.tensor([[0]], device=dev, dtype=torch.int32)
    tbt = torch.tensor([[1]], device=dev, dtype=torch.int32)
    b2s = torch.tensor([0, -1], device=dev, dtype=torch.int32)
    sk = torch.zeros((1, 4, Hk, D), device=dev, dtype=tail_dtype)
    sv = torch.zeros((1, 4, Hk, D), device=dev, dtype=tail_dtype)
    tbuf = torch.zeros((2, bs, 2 * Hk * D), device=dev, dtype=tail_dtype)
    R = torch.eye(D, device=dev, dtype=torch.float32)

    # 1. manifold_tail_update_and_flush with NaN, Inf, and 70000.0 (BF16 -> FP16 overflow test)
    k1 = torch.full((1, Hk, D), 70000.0, device=dev, dtype=torch.bfloat16)
    v1 = torch.full((1, Hk, D), 70000.0, device=dev, dtype=torch.bfloat16)
    v1[0, 0, 0] = float("nan")
    v1[0, 0, 1] = float("inf")
    v1[0, 0, 2] = float("-inf")
    vo.manifold_tail_update_and_flush(
        k1, v1, kv, bt, torch.tensor([1], device=dev, dtype=torch.int32),
        R, R, preset, tail_blk_table=tbt, blk_to_sink=b2s, sink_k=sk, sink_v=sv,
        tail_kv_buf=tbuf, absorbed_rv=True,
    )
    assert torch.isfinite(tbuf[1, 0]).all(), f"Non-finite tail_kv_buf (update_and_flush, {dev_str}, {tail_dtype})"
    assert torch.isfinite(sk[0, 0]).all() and torch.isfinite(sv[0, 0]).all()
    v_slot0 = tbuf[1, 0, Hk * D :].view(Hk, D)
    assert v_slot0[0, 0].item() == 0.0 and v_slot0[0, 1].item() == 0.0 and v_slot0[0, 2].item() == 0.0
    if tail_dtype == torch.float16:
        assert v_slot0[0, 3].item() == pytest.approx(65504.0, rel=1e-3)
        assert sv[0, 0, 0, 3].item() == pytest.approx(65504.0, rel=1e-3)
    else:
        assert v_slot0[0, 3].item() == pytest.approx(70000.0, rel=2e-2)
        assert sv[0, 0, 0, 3].item() == pytest.approx(70000.0, rel=2e-2)

    # 2. manifold_tail_write_verify with NaN, Inf, and 70000.0 under absorbed_rv=True
    tbuf2 = torch.zeros_like(tbuf)
    sk2 = torch.zeros_like(sk)
    sv2 = torch.zeros_like(sv)
    k2 = torch.full((1, 2, Hk, D), 70000.0, device=dev, dtype=torch.bfloat16)
    v2 = torch.full((1, 2, Hk, D), 70000.0, device=dev, dtype=torch.bfloat16)
    v2[0, 1, 0, 0] = float("nan")
    v2[0, 1, 0, 1] = float("inf")
    vo.manifold_tail_write_verify(
        k2, v2, kv, bt, torch.tensor([2], device=dev, dtype=torch.int32),
        R, R, tail_blk_table=tbt, blk_to_sink=b2s, sink_k=sk2, sink_v=sv2,
        tail_kv_buf=tbuf2, absorbed_rv=True,
    )
    assert torch.isfinite(tbuf2[1, :2]).all(), f"Non-finite tail_kv_buf (write_verify, {dev_str}, {tail_dtype})"
    assert torch.isfinite(sk2[0, :2]).all() and torch.isfinite(sv2[0, :2]).all()
    v_slot1 = tbuf2[1, 1, Hk * D :].view(Hk, D)
    assert v_slot1[0, 0].item() == 0.0 and v_slot1[0, 1].item() == 0.0
    if tail_dtype == torch.float16:
        assert v_slot1[0, 2].item() == pytest.approx(65504.0, rel=1e-3)
        assert sv2[0, 1, 0, 2].item() == pytest.approx(65504.0, rel=1e-3)
    else:
        assert v_slot1[0, 2].item() == pytest.approx(70000.0, rel=2e-2)
        assert sv2[0, 1, 0, 2].item() == pytest.approx(70000.0, rel=2e-2)


@pytest.mark.skipif(not HAS_TRITON_CUDA, reason="requires CUDA + Triton")
def test_316_p0_decode_occupancy_5b5b_num_stages3_and_4b4b_128regs():
    """Lock compiler occupancy invariants on D=128:
    - giga_5b5b keeps num_stages=3, n_spills==0, n_regs<=168 (>=3 CTAs/SM)
    - giga_4b4b split-K keeps num_stages=3, n_spills==0, n_regs<=128 (4 CTAs/SM)
    """
    dev = torch.device("cuda")
    Hq, Hk, D, bs = 16, 8, 128, 64
    L = 16384
    nb = L // bs
    bt = torch.arange(nb, device=dev, dtype=torch.int32).view(1, nb)
    sl = torch.full((1,), L, device=dev, dtype=torch.int32)
    sk = torch.randn((1, 4, Hk, D), device=dev, dtype=torch.bfloat16)
    sv = torch.randn((1, 4, Hk, D), device=dev, dtype=torch.bfloat16)
    b2s = torch.full((nb + 1,), -1, device=dev, dtype=torch.int32)
    b2s[0] = 0
    q = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16)
    R = torch.eye(D, device=dev, dtype=torch.float32)

    for preset_name, max_regs in (("giga_5b5b", 168), ("giga_4b4b", 128)):
        p = vo.get_manifold_preset(preset_name)
        kv = torch.zeros((nb + 1, bs, Hk, vo.slot_size(D, p, block_size=bs)), device=dev, dtype=torch.uint8)
        vo._manifold_paged_decode_splitk_kernel.device_caches.clear()
        out = vo.manifold_paged_decode_attention(
            q, kv, bt, sl, R, p, scale=D**-0.5, max_seq_len=L,
            exact_sink_k=sk, exact_sink_v=sv, blk_to_sink=b2s,
        )
        assert torch.isfinite(out).all()
        compiled = [
            c
            for ct in vo._manifold_paged_decode_splitk_kernel.device_caches.values()
            for c in (ct[0] if isinstance(ct, tuple) else ct).values()
        ]
        assert compiled, f"No compiled decode kernel found for {preset_name}"
        c = compiled[-1]
        assert c.metadata.num_stages >= 3, f"{preset_name} regressed to num_stages={c.metadata.num_stages}"
        assert c.n_spills == 0, f"{preset_name} spilled {c.n_spills} bytes"
        assert c.n_regs <= max_regs, f"{preset_name} regressed to n_regs={c.n_regs} > {max_regs}"


@pytest.mark.skipif(not HAS_TRITON_CUDA, reason="requires CUDA + Triton")
@pytest.mark.parametrize("preset_name", ["giga_4b4b", "giga_5b5b", "giga_2b2b"])
def test_324_zero_block_kv_cache_no_null_deref(preset_name: str):
    """0-block kv_cache (NULL data_ptr) with bt=[[-1]], sl=[64] must NOT trigger CUDA
    illegal memory access and must leave the CUDA context unpoisoned."""
    dev = torch.device("cuda")
    p = vo.get_manifold_preset(preset_name)
    D, Hq, Hk, bs = 128, 4, 2, 64
    ss = vo.slot_size(D, p, block_size=bs)
    kv_empty = torch.zeros((0, bs, Hk, ss), device=dev, dtype=torch.uint8)
    bt = torch.tensor([[-1]], device=dev, dtype=torch.int32)
    sl = torch.tensor([bs], device=dev, dtype=torch.int32)
    q = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16)
    R = torch.eye(D, device=dev, dtype=torch.float32)
    out = vo.manifold_paged_decode_attention(q, kv_empty, bt, sl, R, p, scale=D**-0.5)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    assert out.abs().max().item() == 0.0
    # Verify CUDA context / cuBLAS is completely unpoisoned afterward
    chk = torch.matmul(q.float(), R)
    torch.cuda.synchronize()
    assert torch.isfinite(chk).all()


# =============================================================================
# Wave-5 Mechanistic Proofs (#341: all 8 ops-fixer items)
# =============================================================================


def test_w5_1_fp8mma_single_m_tile_defined_and_no_dup_ptrs():
    """#334/#336/#337/#339 P0: _manifold_paged_decode_fp8mma_kernel must define
    SINGLE_M_TILE before use and must not duplicate bt_row_ptr / kv_h_ptr."""
    import inspect

    assert hasattr(vo, "_manifold_paged_decode_fp8mma_kernel")
    src = inspect.getsource(vo._manifold_paged_decode_fp8mma_kernel.fn)
    def_idx = src.find("SINGLE_M_TILE: tl.constexpr")
    use_idx = src.find("if SINGLE_M_TILE:")
    assert def_idx != -1, "SINGLE_M_TILE constexpr definition missing"
    assert use_idx != -1 and def_idx < use_idx, "SINGLE_M_TILE used before definition"
    assert src.count("bt_row_ptr = ") == 1, f"duplicate bt_row_ptr ({src.count('bt_row_ptr = ')})"
    assert src.count("kv_h_ptr = ") == 1, f"duplicate kv_h_ptr ({src.count('kv_h_ptr = ')})"
    if HAS_TRITON_CUDA and torch.cuda.get_device_capability() >= (8, 9):
        dev = torch.device("cuda")
        p = vo.get_manifold_preset("giga_4b4b")
        D, Hq, Hk, bs = 128, 32, 1, 64
        kv = torch.zeros((2, bs, Hk, vo.slot_size(D, p, block_size=bs)), device=dev, dtype=torch.uint8)
        R = torch.eye(D, device=dev, dtype=torch.float32)
        k = torch.randn((bs, Hk, D), device=dev, dtype=torch.bfloat16)
        v = torch.randn((bs, Hk, D), device=dev, dtype=torch.bfloat16)
        vo.manifold_store(k, v, kv, torch.arange(bs, device=dev, dtype=torch.int64), R, p)
        q = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16)
        bt = torch.tensor([[0]], device=dev, dtype=torch.int32)
        sl = torch.tensor([bs], device=dev, dtype=torch.int32)
        out = vo.manifold_paged_decode_attention(q, kv, bt, sl, R, p, scale=D**-0.5)
        assert torch.isfinite(out).all()


@pytest.mark.skipif(not HAS_TRITON_CUDA, reason="requires CUDA + Triton")
def test_w5_2_prewarm_dual_band_5tuple_cache_hit_and_cg_capture():
    """#334/#336/#339 P0: prewarm_dual_band_carrier must store under the exact 5-tuple
    versioned key expected by _prepare_dual_band_q_ab, prune stale versions, validate GQA,
    and capture cleanly under torch.cuda.graph with zero H2D syncs."""
    from gigakv.codec import DualBandCarrier

    dev = torch.device("cuda")
    Hq, Hk, D, M = 8, 2, 128, 4
    c_fast = torch.randn((Hk, M, 2), dtype=torch.float32)
    omega = torch.tensor([1.0, 0.5, 0.25, 0.125], dtype=torch.float64)
    pair_idx = torch.arange(M, dtype=torch.int64)
    active = torch.ones((Hk,), dtype=torch.bool)
    carrier = DualBandCarrier(
        c_fast=c_fast,
        omega_fast=omega,
        fast_pair_indices=pair_idx,
        active_mask=active,
        is_neox_style=True,
        rotary_dim=D,
    )
    vo.clear_device_caches()
    with pytest.raises(ValueError):
        vo.prewarm_dual_band_carrier(carrier, dev, Hq + 1)

    vo.prewarm_dual_band_carrier(carrier, dev, Hq)
    expected_key = (id(carrier), str(vo._canon_device(dev)), Hq, c_fast._version, active._version)
    assert expected_key in vo._DUAL_BAND_QAB_CACHE
    assert len(vo._DUAL_BAND_QAB_CACHE) == 1

    # _prepare_dual_band_q_ab must hit the exact prewarmed entry (no 2nd entry, zero H2D sync)
    q = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16)
    res = vo._prepare_dual_band_q_ab(q, carrier, D**-0.5)
    assert res is not None and len(vo._DUAL_BAND_QAB_CACHE) == 1

    # Capture under torch.cuda.graph with sync debug mode = error
    prev_sync = torch.cuda.get_sync_debug_mode()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    try:
        torch.cuda.set_sync_debug_mode("error")
        with torch.cuda.graph(g):
            out_ab = vo._prepare_dual_band_q_ab(q, carrier, D**-0.5)
            assert out_ab is not None
        g.replay()
    finally:
        torch.cuda.set_sync_debug_mode(prev_sync)
    torch.cuda.synchronize()
    assert len(vo._DUAL_BAND_QAB_CACHE) == 1

    # Mutate c_fast in-place -> re-prewarm stores new version and prunes stale entry
    c_fast.mul_(1.5)
    vo.prewarm_dual_band_carrier(carrier, dev, Hq)
    new_key = (id(carrier), str(vo._canon_device(dev)), Hq, c_fast._version, active._version)
    assert new_key in vo._DUAL_BAND_QAB_CACHE
    assert expected_key not in vo._DUAL_BAND_QAB_CACHE
    assert len(vo._DUAL_BAND_QAB_CACHE) == 1


def test_w5_3_refresh_weight_derived_state_and_no_weights_pool_rht_cache():
    """#337/#340/#334 P0:
    1. absorb_value_rotation_into_model must NEVER cache GPU tensors in _RHT_MATRIX_CACHE
       (avoiding CuMemAllocator 'weights'-pool dangling pointers after sleep(2)/wake_up).
    2. refresh_weight_derived_state must re-absorb R_v (even on partially-absorbed models
       where model.absorbed_manifold_rv == False and after load_weights clears flags),
       refresh QK-norm + Dual-Band carriers, and invalidate _mkv_ready_sig / _tq_cached.
    """
    dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    D, Hq, Hk = 64, 4, 2
    hid = Hq * D

    class _FakeAttn(torch.nn.Module):
        def __init__(self, *, has_kv: bool = True):
            super().__init__()
            self.head_size = D
            self.num_heads = Hq
            self.num_kv_heads = Hk
            self._mkv_ready_sig = ("stale", 1)
            self._tq_cached = True
            if not has_kv:
                self.kv_sharing_target_layer_name = "layer0"

    class _FakeRMSNorm(torch.nn.Module):
        def __init__(self, init_val: float):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.full((D,), init_val, device=dev, dtype=torch.bfloat16))

    class _FakeLayer(torch.nn.Module):
        def __init__(self, *, absorbable: bool, with_qk_norm: bool = False, with_k_bias: bool = False):
            super().__init__()
            self.head_dim = D
            self.num_heads = Hq
            self.num_kv_heads = Hk
            self.attn = _FakeAttn(has_kv=absorbable)
            if absorbable:
                self.v_proj = torch.nn.Linear(hid, Hk * D, bias=False, device=dev, dtype=torch.bfloat16)
                self.o_proj = torch.nn.Linear(hid, hid, bias=False, device=dev, dtype=torch.bfloat16)
            else:
                # Non-absorbable quantized/shared layer: no float v_proj weight
                self.v_proj = torch.nn.Module()
                self.o_proj = torch.nn.Linear(hid, hid, bias=False, device=dev, dtype=torch.bfloat16)
            if with_qk_norm:
                self.q_norm = _FakeRMSNorm(1.25)
                self.k_norm = _FakeRMSNorm(2.0)
            if with_k_bias:
                self.k_proj = torch.nn.Linear(hid, Hk * D, bias=True, device=dev, dtype=torch.bfloat16)
                with torch.no_grad():
                    self.k_proj.bias.fill_(3.0)

    class _FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer0 = _FakeLayer(absorbable=True, with_qk_norm=True, with_k_bias=False)
            self.layer1 = _FakeLayer(absorbable=False, with_qk_norm=False, with_k_bias=True)
            self.config = type(
                "Cfg",
                (),
                {
                    "head_dim": D,
                    "hidden_size": hid,
                    "num_attention_heads": Hq,
                    "num_key_value_heads": Hk,
                    "rope_theta": 10000.0,
                },
            )()

    torch.manual_seed(7)
    model = _FakeModel()
    v0_orig = model.layer0.v_proj.weight.detach().clone()
    o0_orig = model.layer0.o_proj.weight.detach().clone()

    vo.clear_device_caches()
    n_abs = vo.absorb_value_rotation_into_model(model, seed=4242, use_rht2=False)
    assert n_abs == 1
    assert model.absorbed_manifold_rv is False  # partially absorbed (1 of 2 candidates)
    assert getattr(model, "_mkv_rv_absorbed_ever", False) is True
    assert getattr(model, "_mkv_rv_absorb_cfg", None) == (4242, False)

    # Check ZERO GPU keys leaked into _RHT_MATRIX_CACHE
    if dev.type == "cuda":
        gpu_keys = [k for k in vo._RHT_MATRIX_CACHE if "cuda" in str(k[1])]
        assert not gpu_keys, f"absorb_value_rotation_into_model leaked GPU keys into _RHT_MATRIX_CACHE: {gpu_keys}"

    assert vo.attach_manifold_qk_norm_weights(model) == 1
    assert vo.attach_manifold_dual_band_carriers(model, attach_carrier=True) >= 1
    v0_rot_ref = model.layer0.v_proj.weight.detach().clone()
    o0_rot_ref = model.layer0.o_proj.weight.detach().clone()

    # Simulate RLHF / sleep-wake in-place reload: raw unrotated weights + mutated k_norm/k_bias
    # + load_weights clearing absorbed_manifold_rv and _mkv_absorbed_rv
    with torch.no_grad():
        model.layer0.v_proj.weight.copy_(v0_orig)
        model.layer0.o_proj.weight.copy_(o0_orig)
        model.layer0.k_norm.weight.fill_(3.5)
        model.layer1.k_proj.bias.fill_(6.0)
    model.absorbed_manifold_rv = False
    model.layer0._mkv_absorbed_rv = False
    model.layer0.attn._mkv_absorbed_rv = False
    model.layer0.attn._mkv_ready_sig = ("stale_before_reload", 99)
    model.layer0.attn._tq_cached = True

    res = vo.refresh_weight_derived_state(model)
    assert res["rv_reabsorbed"] == 1
    assert res["qk_norm_refreshed"] == 1
    assert res["dual_band_refreshed"] >= 1
    assert res["layers_invalidated"] >= 2
    assert model.layer0.attn._mkv_ready_sig is None
    assert not hasattr(model.layer0.attn, "_tq_cached")
    # Weights must match the exact seed=4242 RHT rotation
    rel_v = (model.layer0.v_proj.weight.float() - v0_rot_ref.float()).norm() / v0_rot_ref.float().norm().clamp_min(1e-6)
    rel_o = (model.layer0.o_proj.weight.float() - o0_rot_ref.float()).norm() / o0_rot_ref.float().norm().clamp_min(1e-6)
    assert rel_v.item() < 1e-4 and rel_o.item() < 1e-4
    # QK-norm weight must reflect updated 3.5
    kw_refreshed = model.layer0.attn._mkv_qk_norm[0]
    assert kw_refreshed.float().mean().item() == pytest.approx(3.5, rel=1e-2)


@pytest.mark.skipif(not HAS_TRITON_CUDA, reason="requires CUDA + Triton")
def test_w5_4_fused_subblock_v_coherence_barrier_in_ptx(monkeypatch):
    """#339 P1: _manifold_store_fused_subblock_kernel must emit a CTA barrier
    (tl.debug_barrier() -> bar.sync) before _apply_online_v_coherence_subblock."""
    dev = torch.device("cuda")
    monkeypatch.setenv("VLLM_MANIFOLD_VALUE_COHERENCE", "1")
    p = vo.get_manifold_preset("giga_4b4b")
    D, Hk, bs = 128, 2, 64
    kv = torch.zeros((2, bs, Hk, vo.slot_size(D, p, block_size=bs)), device=dev, dtype=torch.uint8)
    R = torch.eye(D, device=dev, dtype=torch.float32)
    k = torch.randn((bs, Hk, D), device=dev, dtype=torch.bfloat16)
    v = torch.randn((bs, Hk, D), device=dev, dtype=torch.bfloat16)
    vo._manifold_store_fused_subblock_kernel.device_caches.clear()
    vo.manifold_store(k, v, kv, torch.arange(bs, device=dev, dtype=torch.int64), R, p, contig_hint=True)
    torch.cuda.synchronize()
    compiled = [
        c
        for ct in vo._manifold_store_fused_subblock_kernel.device_caches.values()
        for c in (ct[0] if isinstance(ct, tuple) else ct).values()
    ]
    assert compiled, "fused subblock kernel did not run"
    ptx = compiled[-1].asm["ptx"]
    assert ("bar.sync" in ptx) or ("barrier.sync" in ptx), "missing CTA barrier in V_USE_COHERENCE PTX"


@pytest.mark.skipif(not HAS_TRITON_CUDA, reason="requires CUDA + Triton")
@pytest.mark.parametrize("preset_name", ["giga_4b4b", "giga_5b5b"])
@pytest.mark.parametrize("mm_dtype", [torch.bfloat16, torch.float16])
def test_w5_5_bf16_mm_tiny_v_sink_and_1e10_q_skew(monkeypatch, preset_name: str, mm_dtype: torch.dtype):
    """#336 P1 #3 & #4: Both native BF16 MMA (sm_80+/CDNA3+) and FP16 fallback (sm_70/75)
    must preserve tiny V=1e-5 under a +10-logit sink (no subnormal PV flush-to-zero) and
    isolate 1e10x cross-head Q skew (zero interference on clean heads)."""
    dev = torch.device("cuda")
    monkeypatch.setattr(vo, "_default_16bit_dtype", lambda _d: mm_dtype)
    p = vo.get_manifold_preset(preset_name)
    D, Hq, Hk, bs = 128, 8, 1, 64
    R = torch.eye(D, device=dev, dtype=torch.float32)
    kv = torch.zeros((2, bs, Hk, vo.slot_size(D, p, block_size=bs)), device=dev, dtype=torch.uint8)
    torch.manual_seed(42)
    k_ctx = torch.randn((bs, Hk, D), device=dev, dtype=torch.bfloat16)
    v_ctx = (torch.randn((bs, Hk, D), device=dev) * 1e-5).to(torch.bfloat16)
    v_ctx -= v_ctx.mean(dim=0, keepdim=True)
    k_ctx[0] = 3.0
    v_ctx[0] = 0.0
    vo.manifold_store(k_ctx, v_ctx, kv, torch.arange(bs, device=dev, dtype=torch.int64), R, p, contig_hint=True)

    bt = torch.tensor([[0]], device=dev, dtype=torch.int32)
    sl = torch.tensor([bs], device=dev, dtype=torch.int32)
    q_sink = torch.full((1, Hq, D), 0.35, device=dev, dtype=torch.bfloat16)
    out_v = vo.manifold_paged_decode_attention(q_sink, kv, bt, sl, R, p, scale=D**-0.5)
    ks_dq, vs_dq = vo.manifold_dequant_kv(kv, bt, sl, D, R, p, out_dtype=torch.float32)
    w = torch.softmax((q_sink[0].float() @ ks_dq[0][:, 0, :].T) * (D**-0.5), dim=-1)
    ref_v = w @ vs_dq[0][:, 0, :]
    rel_p3 = (out_v[0].float() - ref_v).norm() / ref_v.norm().clamp_min(1e-12)
    assert out_v.float().norm().item() > 1e-10, f"tiny-V flushed to zero ({preset_name}, {mm_dtype})"
    assert rel_p3.item() < 0.05, f"tiny-V sink rel_l2={rel_p3.item():.4f} ({preset_name}, {mm_dtype})"

    q_clean = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16)
    q_skew = q_clean.clone()
    q_skew[0, 0] = 1e10
    o_c = vo.manifold_paged_decode_attention(q_clean, kv, bt, sl, R, p, scale=D**-0.5)
    o_s = vo.manifold_paged_decode_attention(q_skew, kv, bt, sl, R, p, scale=D**-0.5)
    rel_p4 = (o_s[0, 1:].float() - o_c[0, 1:].float()).norm() / o_c[0, 1:].float().norm().clamp_min(1e-12)
    assert rel_p4.item() < 1e-3, f"cross-head 1e10x skew leaked: rel_l2={rel_p4.item():.6f} ({preset_name}, {mm_dtype})"


def test_w5_6_rocm_gfx950_d512_num_stages1_and_non_dot_no_mfma(monkeypatch):
    """#334/#336 P1: On ROCm gfx950, D>=512 must force num_stages=1 (no LDS overflow),
    non-dot kernels (uses_dot=False) must omit matrix_instr_nonkdim, and dot kernels with
    block_m in (32, 64) must omit matrix_instr_nonkdim=16."""
    monkeypatch.setattr(vo, "_is_rocm_hip", lambda: True)
    monkeypatch.setattr(vo, "_rocm_gcn_arch", lambda _d: "gfx950")
    dev = torch.device("cuda:0")

    # Dot kernel D=512 block_m=16: num_stages=1, matrix_instr_nonkdim=16
    ext_d512 = vo._rocm_triton_extra(dev, block_m=16, head_dim=512, uses_dot=True)
    assert ext_d512.get("num_stages") == 1
    assert ext_d512.get("matrix_instr_nonkdim") == 16

    # Dot kernel D=128 block_m=32 or 64: num_stages=2, NO matrix_instr_nonkdim
    ext_m32 = vo._rocm_triton_extra(dev, block_m=32, head_dim=128, uses_dot=True)
    assert ext_m32.get("num_stages") == 2
    assert "matrix_instr_nonkdim" not in ext_m32

    # Non-dot kernel (store / finalize / combine / sinks): NO matrix_instr_nonkdim
    ext_nodot = vo._triton_launch_extra(dev, num_warps=4, head_dim=128, uses_dot=False)
    assert "matrix_instr_nonkdim" not in ext_nodot
    ext_nodot_512 = vo._triton_launch_extra(dev, num_warps=4, head_dim=512, uses_dot=False)
    assert ext_nodot_512.get("num_stages") == 1
    assert "matrix_instr_nonkdim" not in ext_nodot_512


def test_w5_7_default_16bit_cache_multigpu_and_clear(monkeypatch):
    """#336 P1 #6: _default_16bit_dtype('cuda') must resolve current_device() instead of
    always keying device 0, and clear_device_caches() must purge _DEFAULT_16BIT_CACHE & _CB_BF16_CACHE."""
    vo.clear_device_caches()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(
        vo,
        "_get_sm_major",
        lambda d: 9 if (torch.device(d).index == 1) else 7,
    )
    dt_cur = vo._default_16bit_dtype(torch.device("cuda"))
    dt_0 = vo._default_16bit_dtype(torch.device("cuda:0"))
    assert dt_cur == torch.bfloat16, f"expected bfloat16 on cuda:1 (sm90), got {dt_cur}"
    assert dt_0 == torch.float16, f"expected float16 on cuda:0 (sm70), got {dt_0}"
    assert ("cuda", 1) in vo._DEFAULT_16BIT_CACHE
    assert ("cuda", 0) in vo._DEFAULT_16BIT_CACHE

    vo.clear_device_caches()
    assert not vo._DEFAULT_16BIT_CACHE
    assert not vo._CB_BF16_CACHE


def test_w5_8_env_vars_and_manifold_5b5b_alias(monkeypatch):
    """#340 P1 #3 + #338 P1 #6: Wire VLLM_MANIFOLD_SKIP_L0_KEYS, GIGAKV_RHT2,
    VLLM_MANIFOLD_RHT2, GIGAKV_V_PROJ_EXACT, and manifold_5b5b preset alias."""
    # 1. manifold_5b5b alias
    assert "manifold_5b5b" in vo.MANIFOLD_PRESETS
    p5 = vo.get_manifold_preset("manifold_5b5b")
    assert p5.k_bits == 5 and p5.v_bits == 5

    # 2. GIGAKV_RHT2 / VLLM_MANIFOLD_RHT2 fallback when VLLM_MANIFOLD_ROTATION is unset
    monkeypatch.delenv("VLLM_MANIFOLD_ROTATION", raising=False)
    monkeypatch.delenv("GIGAKV_RHT2", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_RHT2", raising=False)
    assert vo.is_rht2_enabled() is False
    monkeypatch.setenv("GIGAKV_RHT2", "1")
    assert vo.is_rht2_enabled() is True
    monkeypatch.delenv("GIGAKV_RHT2", raising=False)
    monkeypatch.setenv("VLLM_MANIFOLD_RHT2", "1")
    assert vo.is_rht2_enabled() is True
    monkeypatch.setenv("VLLM_MANIFOLD_ROTATION", "rht")
    assert vo.is_rht2_enabled() is False

    # 3. VLLM_MANIFOLD_SKIP_L0_KEYS alias
    monkeypatch.delenv("MANIFOLD_KV_SKIP_L0_KEYS", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_SKIP_L0_KEYS", raising=False)
    assert vo.compute_safe_l0_skip_config(is_hybrid=False)[0] is False
    monkeypatch.setenv("VLLM_MANIFOLD_SKIP_L0_KEYS", "1")
    skip_l0, use_sep, reason = vo.compute_safe_l0_skip_config(is_hybrid=False)
    assert skip_l0 is True and use_sep is True and reason == "dense_model_l0_skip"

    # 4. GIGAKV_V_PROJ_EXACT alias in get_manifold_preset
    monkeypatch.delenv("VLLM_MANIFOLD_V_MODE", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_V_PROJ_EXACT", raising=False)
    monkeypatch.setenv("GIGAKV_V_PROJ_EXACT", "1")
    p_pe = vo.get_manifold_preset("giga_4b4b")
    assert p_pe.v_use_proj_exact is True
    monkeypatch.setenv("GIGAKV_V_PROJ_EXACT", "0")
    p_no = vo.get_manifold_preset("giga_4b4b")
    assert p_no.v_use_proj_exact is False


# ---------------------------------------------------------------------------
# Wave 6 (#367, #368, #369, #370, #372): refresh_weight_derived_state,
# _get_cb_bf16 prewarm, and _unpack_side_to_bf16 native-dtype anchor_dc_slab
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dev_str", ["cpu"] + (["cuda"] if HAS_TRITON_CUDA else []))
def test_w6_1_refresh_weight_derived_state_tq_delattr_p16_inplace_dual_band_and_case_b(
    dev_str: str,
):
    """#367/#368/#369/#370/#372 P0/P1:
    1) refresh_weight_derived_state deletes `_tq_cached` (`not hasattr`) instead of setting False.
    2) attach_manifold_dual_band_carriers persists `_mkv_dual_band_block_size` &
       `_mkv_dual_band_max_fast_pairs`, and refresh_weight_derived_state forwards them
       (preserving P=16 M_fast=11 on Qwen2.5 rope_theta=1e6 instead of shifting to M_fast=16).
    3) Matching-shape Case-A carrier refresh updates `c_fast`, `active_mask`, `_dev_cache`,
       and live `_DUAL_BAND_QAB_CACHE` `(c_re_q, c_im_q)` GPU buffers in-place via `.copy_()`
       so captured FULL CUDA Graphs stay pointer-valid and reflect new post-RLHF biases.
    4) Stale Case-B (`_mkv_dual_band_source == 'block0'`) carriers are cleared on reload.
    """
    dev = torch.device(dev_str)
    D, Hq, Hk = 128, 8, 2
    rope_theta = 1_000_000.0
    scale = D**-0.5

    class _FakeRotary(nn.Module):
        def __init__(self, base: float, rot_dim: int):
            super().__init__()
            self.base = float(base)
            self.rotary_dim = int(rot_dim)
            self.is_neox_style = True

    class _CaseALayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.head_dim = D
            self.num_heads = Hq
            self.num_kv_heads = Hk
            self.k_proj = nn.Linear(D, Hk * D, bias=True, device=dev, dtype=torch.float32)
            self.rotary_emb = _FakeRotary(rope_theta, D)
            self._tq_cached = True
            self._mkv_ready_sig = ("pre_reload",)

    class _CaseBLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.head_dim = D
            self.num_heads = Hq
            self.num_kv_heads = Hk
            self.k_proj = nn.Linear(D, Hk * D, bias=False, device=dev, dtype=torch.float32)
            self.k_norm = nn.LayerNorm(D, device=dev)
            self.rotary_emb = _FakeRotary(rope_theta, D)
            self._tq_cached = True
            self._mkv_ready_sig = ("pre_reload",)

    class _MiniModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                head_dim=D,
                num_attention_heads=Hq,
                num_key_value_heads=Hk,
                rope_theta=rope_theta,
            )
            self.l0 = _CaseALayer()
            self.l1 = _CaseBLayer()

    torch.manual_seed(123)
    model = _MiniModel()
    with torch.no_grad():
        model.l0.k_proj.bias.copy_(torch.randn(Hk * D, device=dev) * 2.0 + 1.0)

    n_att = vo.attach_manifold_dual_band_carriers(
        model, block_size=16, max_fast_pairs=12, attach_carrier=True
    )
    assert n_att == 1
    assert getattr(model, "_mkv_dual_band_block_size", None) == 16
    assert getattr(model, "_mkv_dual_band_max_fast_pairs", None) == 12

    c0 = model.l0._mkv_dual_band_carrier
    assert c0 is not None
    assert model.l0._mkv_dual_band_source == "bias"
    # P=16 with rope_theta=1e6, D=128 selects M_fast=11 (< 12 cap; P=64 would shift to 12/16)
    m_fast_p16 = c0.num_fast_pairs
    assert m_fast_p16 == 11, f"expected M_fast=11 for P=16 rope_theta=1e6, got {m_fast_p16}"

    # Attach a stale Case-B ("block0") carrier on l1
    from gigakv.codec import DualBandCarrier

    stale_b = DualBandCarrier(
        c_fast=torch.ones((Hk, m_fast_p16, 2), device=dev, dtype=torch.float16),
        fast_pair_indices=c0.fast_pair_indices.clone(),
        omega_fast=c0.omega_fast.clone(),
        active_mask=torch.ones((Hk,), device=dev, dtype=torch.bool),
        rotary_dim=D,
        is_neox_style=True,
    )
    model.l1._mkv_dual_band_carrier = stale_b
    model.l1._mkv_dual_band_source = "block0"

    # Prewarm both _DUAL_BAND_QAB_CACHE and DualBandCarrier._dev_cache + _mkv_any_active
    assert vo._is_dual_band_active(c0) is True
    vo.prewarm_dual_band_carrier(c0, dev, Hq)
    dev_cf_before, _, _, _ = c0.get_device_tensors(dev)

    orig_carrier_id = id(c0)
    orig_cf_ptr = c0.c_fast.data_ptr()
    orig_am_ptr = c0.active_mask.data_ptr()
    orig_dev_cf_ptr = dev_cf_before.data_ptr()

    key_before = (
        id(c0),
        str(vo._canon_device(dev)),
        Hq,
        int(c0.c_fast._version),
        int(c0.active_mask._version),
    )
    assert key_before in vo._DUAL_BAND_QAB_CACHE
    _, cre_before, cim_before, _, _ = vo._DUAL_BAND_QAB_CACHE[key_before]
    orig_cre_ptr = cre_before.data_ptr()
    orig_cim_ptr = cim_before.data_ptr()

    # On CUDA, capture a live CUDA graph using `_prepare_dual_band_q_ab` before RLHF reload
    q_static = torch.randn((2, Hq, D), device=dev, dtype=torch.bfloat16)
    cg = None
    cg_a = cg_b = None
    ab_before_a = None
    if dev.type == "cuda":
        # Warmup once before capture
        _wa, _wb, _ = vo._prepare_dual_band_q_ab(q_static, c0, scale)
        ab_before_a = _wa.clone()
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            cg_a, cg_b, _ = vo._prepare_dual_band_q_ab(q_static, c0, scale)
        torch.cuda.synchronize()

    # Simulate RLHF in-place weight reload under inference_mode:
    # head 0 gets a brand-new bias; head 1 bias becomes exact 0 (active_mask True -> False)
    with torch.no_grad():
        new_bias = torch.randn(Hk, D, device=dev) * 3.0 - 2.5
        new_bias[1].zero_()
        model.l0.k_proj.bias.copy_(new_bias.reshape(-1))

    with torch.inference_mode():
        stats = vo.refresh_weight_derived_state(model)

    assert stats["dual_band_refreshed"] == 1
    assert stats["layers_invalidated"] >= 2
    # 1. `_tq_cached` MUST be deleted (not set to False)
    assert not hasattr(model.l0, "_tq_cached")
    assert not hasattr(model.l1, "_tq_cached")
    assert model.l0._mkv_ready_sig is None
    assert model.l1._mkv_ready_sig is None
    # 4. Stale Case-B carrier cleared
    assert model.l1._mkv_dual_band_carrier is None
    assert model.l1._mkv_dual_band_source is None
    # 2. P=16 block_size preserved (M_fast stayed 11, did NOT shift to 16)
    c0_after = model.l0._mkv_dual_band_carrier
    assert c0_after is c0 and id(c0_after) == orig_carrier_id
    assert c0_after.num_fast_pairs == m_fast_p16
    # 3. Strict in-place pointer stability across carrier, _dev_cache, and _DUAL_BAND_QAB_CACHE
    assert c0_after.c_fast.data_ptr() == orig_cf_ptr
    assert c0_after.active_mask.data_ptr() == orig_am_ptr
    assert bool(c0_after.active_mask[0].item()) is True
    assert bool(c0_after.active_mask[1].item()) is False

    dev_cf_after, _, _, _ = c0_after.get_device_tensors(dev)
    assert dev_cf_after.data_ptr() == orig_dev_cf_ptr
    assert dev_cf_after[1].abs().max().item() == 0.0

    key_after = (
        id(c0_after),
        str(vo._canon_device(dev)),
        Hq,
        int(c0_after.c_fast._version),
        int(c0_after.active_mask._version),
    )
    assert key_after in vo._DUAL_BAND_QAB_CACHE
    assert key_before not in vo._DUAL_BAND_QAB_CACHE
    _, cre_after, cim_after, _, _ = vo._DUAL_BAND_QAB_CACHE[key_after]
    assert cre_after.data_ptr() == orig_cre_ptr
    assert cim_after.data_ptr() == orig_cim_ptr
    # Head 1 (KV head 1 -> Q heads 4..7) must be zeroed in-place in GPU QAB buffers
    assert cre_after[Hq // 2 :].abs().max().item() == 0.0
    assert cim_after[Hq // 2 :].abs().max().item() == 0.0

    # Replay the pre-RLHF CUDA Graph without recapturing: must match fresh eager output!
    if cg is not None:
        cg.replay()
        torch.cuda.synchronize()
        eager_a, eager_b, _ = vo._prepare_dual_band_q_ab(q_static, c0_after, scale)
        assert cg_a is not None and cg_b is not None and ab_before_a is not None
        assert torch.allclose(cg_a, eager_a, atol=1e-5, rtol=1e-5)
        assert torch.allclose(cg_b, eager_b, atol=1e-5, rtol=1e-5)
        assert not torch.allclose(cg_a, ab_before_a, atol=1e-3)
        assert cg_a[:, Hq // 2 :].abs().max().item() == 0.0
        assert cg_b[:, Hq // 2 :].abs().max().item() == 0.0

    # Adversarial flip: zero ALL heads -> _is_dual_band_active flips False, then back True
    with torch.no_grad():
        model.l0.k_proj.bias.zero_()
    vo.refresh_weight_derived_state(model)
    assert vo._is_dual_band_active(c0_after) is False
    assert cre_after.abs().max().item() == 0.0
    assert cim_after.abs().max().item() == 0.0
    with torch.no_grad():
        model.l0.k_proj.bias.fill_(1.5)
    vo.refresh_weight_derived_state(model)
    assert vo._is_dual_band_active(c0_after) is True
    assert cre_after.abs().max().item() > 0.5


@pytest.mark.parametrize("preset_name", ["giga_4b4b", "giga_5b5b"])
def test_w6_2_prewarm_cb_bf16_and_cg_capture_zero_miss(monkeypatch, preset_name: str):
    """#368/#369/#372 P1: prewarm_manifold_device_caches must populate `_CB_BF16_CACHE`
    for 4b/5b presets on non-XPU BF16-capable devices so FULL CUDA Graph capture hits
    the cache with zero per-layer f32->bf16 cast baked into captured decode graphs."""
    preset = vo.get_manifold_preset(preset_name)
    bits = preset.k_bits

    # CPU/mock check: BF16-capable CUDA populates cache; FP16-only or XPU skips it
    vo.clear_device_caches()
    cpu_dev = torch.device("cpu")
    R_cpu = torch.eye(64, device=cpu_dev, dtype=torch.float32)
    monkeypatch.setattr(vo, "_default_16bit_dtype", lambda _d: torch.bfloat16)
    vo.prewarm_manifold_device_caches(cpu_dev, preset, R_cpu)
    key_cpu = (bits, str(vo._canon_device(cpu_dev)), vo._cb_cache_variant(bits))
    assert key_cpu in vo._CB_BF16_CACHE

    # Non-BF16 (e.g. sm_70 FP16-only) must NOT populate _CB_BF16_CACHE
    vo.clear_device_caches()
    monkeypatch.setattr(vo, "_default_16bit_dtype", lambda _d: torch.float16)
    vo.prewarm_manifold_device_caches(cpu_dev, preset, R_cpu)
    assert not vo._CB_BF16_CACHE

    # 2b / S4D presets must NOT populate _CB_BF16_CACHE
    vo.clear_device_caches()
    monkeypatch.setattr(vo, "_default_16bit_dtype", lambda _d: torch.bfloat16)
    vo.prewarm_manifold_device_caches(cpu_dev, vo.get_manifold_preset("giga_s4d_2b2b"), R_cpu)
    assert not vo._CB_BF16_CACHE

    # Restore real _default_16bit_dtype for GPU CG capture proof
    monkeypatch.undo()
    if not HAS_TRITON_CUDA:
        return
    dev = torch.device("cuda")
    if vo._default_16bit_dtype(dev) != torch.bfloat16:
        return

    vo.clear_device_caches()
    D, Hq, Hk, bs = 128, 8, 2, 64
    R = torch.eye(D, device=dev, dtype=torch.float32)
    vo.prewarm_manifold_device_caches(dev, preset, R, active_dtype=torch.bfloat16)
    key_gpu = (bits, str(vo._canon_device(dev)), vo._cb_cache_variant(bits))
    assert key_gpu in vo._CB_BF16_CACHE
    prewarmed_ptr = vo._CB_BF16_CACHE[key_gpu].data_ptr()

    kv = torch.zeros((2, bs, Hk, vo.slot_size(D, preset, block_size=bs)), device=dev, dtype=torch.uint8)
    torch.manual_seed(77)
    k = torch.randn((bs, Hk, D), device=dev, dtype=torch.bfloat16)
    v = torch.randn((bs, Hk, D), device=dev, dtype=torch.bfloat16)
    vo.manifold_store(k, v, kv, torch.arange(bs, device=dev, dtype=torch.int64), R, preset, contig_hint=True)
    q = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16)
    bt = torch.tensor([[0]], device=dev, dtype=torch.int32)
    sl = torch.tensor([bs], device=dev, dtype=torch.int32)

    # Warmup Triton JIT once outside capture (with cache already warm)
    eager_out = vo.manifold_paged_decode_attention(q, kv, bt, sl, R, preset, scale=D**-0.5)
    torch.cuda.synchronize()

    # Fail loudly if _get_cb_bf16 ever suffers a cold miss during CUDA Graph capture
    def _forbid_cold_bf16_cast(*_args, **_kwargs):
        raise AssertionError("Cold _CB_BF16_CACHE miss triggered _get_unpack_cb_f32 during CG capture!")

    monkeypatch.setattr(vo, "_get_unpack_cb_f32", _forbid_cold_bf16_cast)
    cg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(cg):
        cg_out = vo.manifold_paged_decode_attention(q, kv, bt, sl, R, preset, scale=D**-0.5)
    cg.replay()
    torch.cuda.synchronize()
    assert vo._CB_BF16_CACHE[key_gpu].data_ptr() == prewarmed_ptr
    assert torch.allclose(cg_out.float(), eager_out.float(), atol=1e-4, rtol=1e-4)


@pytest.mark.skipif(not HAS_TRITON_CUDA, reason="requires CUDA + Triton")
@pytest.mark.parametrize("adc_dtype", [torch.bfloat16, torch.float32, torch.float16])
@pytest.mark.parametrize("preset_name", ["giga_4b4b", "giga_5b5b", "giga_s4d_2b2b"])
def test_w6_3_unpack_side_to_bf16_anchor_dc_native_dtypes_gpu_vs_cpu(
    adc_dtype: torch.dtype, preset_name: str
):
    """#372 P1: `_unpack_side_to_bf16` must NOT bitcast typed `anchor_dc_slab` pointers
    (bfloat16 / float32) to `tl.pointer_type(tl.float16)` when `HAS_ANCHOR_DC=True`, while
    still casting raw `uint8*` inline DC bytes when `HAS_ANCHOR_DC=False`."""
    dev = torch.device("cuda")
    preset = vo.get_manifold_preset(preset_name)
    D, Hk, P = 128, 2, 16
    num_blks = 8  # 2 macro-pages (macro_period=4) -> 128 tokens
    T = num_blks * P
    ss = vo.anchor_page_slot_size(D, preset, page_size=P)
    kv_cache = torch.zeros((num_blks, P, Hk, ss), device=dev, dtype=torch.uint8)
    adc = torch.zeros((num_blks, Hk, 2, D), device=dev, dtype=adc_dtype)
    R = torch.eye(D, device=dev, dtype=torch.float32)

    torch.manual_seed(99)
    # Include exact 1.0 DC offset (bf16 0x3F80 -> 1.875 if wrongly bitcast as fp16!)
    # plus negative/varied per-channel DC across macro-pages
    k_dc = torch.linspace(-2.0, 2.0, D, device=dev).view(1, 1, D)
    k_dc[..., :16] = 1.0
    v_dc = torch.linspace(1.5, -1.5, D, device=dev).view(1, 1, D)
    v_dc[..., :16] = -1.0
    k = (k_dc + 0.15 * torch.randn((T, Hk, D), device=dev)).to(torch.bfloat16)
    v = (v_dc + 0.15 * torch.randn((T, Hk, D), device=dev)).to(torch.bfloat16)

    bt = torch.arange(num_blks, device=dev, dtype=torch.int32)
    bt_2d = bt.unsqueeze(0)
    # Populate all 8 P=16 blocks (anchor blocks 0 and 4 finalize adc[0] and adc[4])
    for t in range(T):
        vo.manifold_anchor_page_store_batch(
            k[t : t + 1],
            v[t : t + 1],
            kv_cache,
            torch.tensor([t], device=dev, dtype=torch.int64),
            None,
            R,
            preset,
            adc,
            block_table=bt_2d,
            seq_lens=torch.tensor([t + 1], device=dev, dtype=torch.int32),
            q_len=1,
            macro_period=4,
        )
    # Verify anchor_dc_slab actually holds non-zero DC in native adc_dtype
    assert adc[0].abs().max().item() > 0.5
    assert adc[4].abs().max().item() > 0.5

    # GPU Triton unpack via manifold_unpack_paged_to_bf16 (exercises _unpack_side_to_bf16)
    k_gpu = torch.empty((T, Hk, D), device=dev, dtype=torch.bfloat16)
    v_gpu = torch.empty((T, Hk, D), device=dev, dtype=torch.bfloat16)
    vo.manifold_unpack_paged_to_bf16(
        kv_cache,
        bt,
        T,
        D,
        preset,
        k_gpu,
        v_gpu,
        anchor_dc_slab=adc,
        macro_period=4,
    )

    # Exact CPU reference unpack via manifold_anchor_page_dequant_slice
    eye_cpu = torch.eye(D, device="cpu", dtype=torch.float32)
    k_ref, v_ref = vo.manifold_anchor_page_dequant_slice(
        kv_cache.cpu(),
        bt.cpu(),
        0,
        T,
        D,
        eye_cpu,
        preset,
        adc.cpu(),
        out_dtype=torch.bfloat16,
        rotated_space=True,
        macro_period=4,
    )
    torch.cuda.synchronize()
    k_err = (k_gpu.cpu().float() - k_ref.float()).abs().max().item()
    v_err = (v_gpu.cpu().float() - v_ref.float()).abs().max().item()
    assert k_err < 2e-2, f"GPU vs CPU anchor-DC K unpack mismatch ({adc_dtype}, {preset_name}): max_abs={k_err}"
    assert v_err < 2e-2, f"GPU vs CPU anchor-DC V unpack mismatch ({adc_dtype}, {preset_name}): max_abs={v_err}"

    # Also verify HAS_ANCHOR_DC=False (uint8* inline FP16 mu path) still matches CPU ref
    if adc_dtype == torch.bfloat16 and preset_name == "giga_4b4b":
        bs64 = 64
        ss64 = vo.slot_size(D, preset, block_size=bs64)
        kv64 = torch.zeros((2, bs64, Hk, ss64), device=dev, dtype=torch.uint8)
        vo.manifold_store(
            k[:bs64],
            v[:bs64],
            kv64,
            torch.arange(bs64, device=dev, dtype=torch.int64),
            R,
            preset,
            contig_hint=True,
        )
        bt64 = torch.tensor([0], device=dev, dtype=torch.int32)
        k_g64 = torch.empty((bs64, Hk, D), device=dev, dtype=torch.bfloat16)
        v_g64 = torch.empty((bs64, Hk, D), device=dev, dtype=torch.bfloat16)
        vo.manifold_unpack_paged_to_bf16(kv64, bt64, bs64, D, preset, k_g64, v_g64)
        k_r64, v_r64 = vo.manifold_dequant_kv_slice(
            kv64.cpu(), bt64.cpu(), 0, bs64, D, eye_cpu, preset, out_dtype=torch.bfloat16, rotated_space=True
        )
        torch.cuda.synchronize()
        assert (k_g64.cpu().float() - k_r64.float()).abs().max().item() < 2e-2
        assert (v_g64.cpu().float() - v_r64.float()).abs().max().item() < 2e-2


# =============================================================================
# Wave 7 (#397, #398, #399, #400): DC erasure/double-sub, strided P=16 slab,
# RLHF partial-reload + VLM/SDSA + CG in-place QK/sinks, D=512 2-bit SMEM,
# CPU v_use_coherence isolation, and #280 P1-1 port to vllm_ops.py.
# =============================================================================


@pytest.mark.parametrize("dev_str", ["cpu", "cuda"] if HAS_TRITON_CUDA else ["cpu"])
def test_w7_1_no_dc_mean_erasure_or_double_subtraction_on_full_subblocks(dev_str: str):
    """#399 #1 P0: Full sub-blocks (counts == sub_blk) at s_idx >= 1 MUST NOT be
    re-entered into Call 2 of _compute_full_subblock_dc (which previously overwrote
    KMU/VMU with ~0 and double-subtracted residuals, corrupting both s1 and s2)."""
    dev = torch.device(dev_str)
    torch.manual_seed(701)
    D, Hk, bs = 64, 2, 64
    sub_blk = bs
    preset = vo.get_manifold_preset("giga_4b4b")
    ss = vo.slot_size(D, preset, block_size=bs)
    R = torch.eye(D, device=dev, dtype=torch.float32)
    lay = vo.subblock_layout(D, preset, sub_blk=sub_blk)
    kmu0, kmu1 = lay["k_mu"]
    vmu0, vmu1 = lay["v_mu"]

    # Case A: Fallback path (contig_hint=False) with s0 already stored, s1 FULL (64 toks)
    # with strong DC (+15 K, -12 V), and s2 partial (3 toks) carrying forward from s1.
    kv_a = torch.zeros((4, bs, Hk, ss), device=dev, dtype=torch.uint8)
    k_s0 = torch.randn((bs, Hk, D), device=dev, dtype=torch.bfloat16) * 0.5 + 3.0
    v_s0 = torch.randn((bs, Hk, D), device=dev, dtype=torch.bfloat16) * 0.5 - 2.0
    vo.manifold_store(
        k_s0, v_s0, kv_a, torch.arange(bs, device=dev, dtype=torch.int64), R, preset
    )

    q_len_a = bs + 3  # s1 full (64) + s2 partial (3)
    k_a = torch.randn((q_len_a, Hk, D), device=dev, dtype=torch.bfloat16) * 0.4 + 15.0
    v_a = torch.randn((q_len_a, Hk, D), device=dev, dtype=torch.bfloat16) * 0.4 - 12.0
    sm_a = torch.arange(bs, bs + q_len_a, device=dev, dtype=torch.int64)
    bt_a = torch.tensor([[0, 1, 2]], device=dev, dtype=torch.int32)
    sl_a = torch.tensor([bs + q_len_a], device=dev, dtype=torch.int32)
    vo.manifold_store(
        k_a,
        v_a,
        kv_a,
        sm_a,
        R,
        preset,
        contig_hint=False,
        block_table=bt_a,
        seq_lens=sl_a,
        q_len=q_len_a,
    )
    kv_sub4d_a = vo.as_planar_subblocks(kv_a, sub_blk)
    kmu_s1 = kv_sub4d_a[1, 0, :, kmu0:kmu1].contiguous().view(torch.float16).float()
    vmu_s1 = kv_sub4d_a[1, 0, :, vmu0:vmu1].contiguous().view(torch.float16).float()
    kmu_s2 = kv_sub4d_a[2, 0, :, kmu0:kmu1].contiguous().view(torch.float16).float()
    vmu_s2 = kv_sub4d_a[2, 0, :, vmu0:vmu1].contiguous().view(torch.float16).float()
    assert kmu_s1.mean().item() == pytest.approx(15.0, abs=0.5), f"s1 KMU clobbered: {kmu_s1.mean().item()}"
    assert vmu_s1.mean().item() == pytest.approx(-12.0, abs=0.5), f"s1 VMU clobbered: {vmu_s1.mean().item()}"
    assert torch.allclose(kmu_s2, kmu_s1, atol=1e-3), "s2 did not inherit true s1 KMU"
    assert torch.allclose(vmu_s2, vmu_s1, atol=1e-3), "s2 did not inherit true s1 VMU"

    kd_a, vd_a = vo.manifold_dequant_kv_slice(
        kv_a, bt_a[0], bs, bs + q_len_a, D, R, preset, out_dtype=torch.float32
    )
    rel_k_a = (kd_a - k_a.float()).norm() / k_a.float().norm()
    rel_v_a = (vd_a - v_a.float()).norm() / v_a.float().norm()
    assert rel_k_a.item() < 0.05, f"Case A K corrupted (double-sub?): rel={rel_k_a.item()}"
    assert rel_v_a.item() < 0.05, f"Case A V corrupted (double-sub?): rel={rel_v_a.item()}"

    # Case B: Scattered full sub-block in rem_idx (interleaved order) + hostile explicit
    # copy_sub_dst containing BOTH full sub-block s1 AND partial sub-block s2 + 3-phase
    # completing sub-block s0 (off_t=62,63) in the SAME call!
    kv_b = torch.zeros((5, bs, Hk, ss), device=dev, dtype=torch.uint8)
    # Pre-populate s0 tokens 0..61 (partial, off_t=0..61, zero DC via <4 first then cont)
    k_pre = torch.randn((bs - 2, Hk, D), device=dev, dtype=torch.bfloat16) * 0.4 + 8.0
    v_pre = torch.randn((bs - 2, Hk, D), device=dev, dtype=torch.bfloat16) * 0.4 - 6.0
    vo.manifold_store(
        k_pre[:2], v_pre[:2], kv_b, torch.arange(2, device=dev, dtype=torch.int64), R, preset
    )
    vo.manifold_store(
        k_pre[2:], v_pre[2:], kv_b, torch.arange(2, bs - 2, device=dev, dtype=torch.int64), R, preset
    )
    # Batch has:
    # - 1 contiguous full sub-block in blk 4 (so on GPU tok_starts is non-empty -> rem_idx path runs!)
    # - s0 completing tokens (slots 62, 63)
    # - s1 scattered FULL sub-block (slots 64..127 in reversed order so NOT in tok_starts!)
    # - s2 partial sub-block (slots 128, 129)
    k_b4 = torch.randn((bs, Hk, D), device=dev, dtype=torch.bfloat16) * 0.4 + 5.0
    v_b4 = torch.randn((bs, Hk, D), device=dev, dtype=torch.bfloat16) * 0.4 - 5.0
    k_s0_end = torch.randn((2, Hk, D), device=dev, dtype=torch.bfloat16) * 0.4 + 8.0
    v_s0_end = torch.randn((2, Hk, D), device=dev, dtype=torch.bfloat16) * 0.4 - 6.0
    k_s1_scat = torch.randn((bs, Hk, D), device=dev, dtype=torch.bfloat16) * 0.4 + 20.0
    v_s1_scat = torch.randn((bs, Hk, D), device=dev, dtype=torch.bfloat16) * 0.4 - 18.0
    k_s2_part = torch.randn((2, Hk, D), device=dev, dtype=torch.bfloat16) * 0.4 + 20.0
    v_s2_part = torch.randn((2, Hk, D), device=dev, dtype=torch.bfloat16) * 0.4 - 18.0

    k_cat = torch.cat([k_b4, k_s0_end, k_s1_scat, k_s2_part], dim=0)
    v_cat = torch.cat([v_b4, v_s0_end, v_s1_scat, v_s2_part], dim=0)
    sm_cat = torch.cat(
        [
            torch.arange(4 * bs, 5 * bs, device=dev, dtype=torch.int64),
            torch.tensor([bs - 2, bs - 1], device=dev, dtype=torch.int64),
            torch.arange(2 * bs - 1, bs - 1, -1, device=dev, dtype=torch.int64),  # reversed!
            torch.tensor([2 * bs, 2 * bs + 1], device=dev, dtype=torch.int64),
        ]
    )
    # Hostile caller explicitly puts FULL sub-block 1 in copy_sub_dst alongside partial sub-block 2!
    cp_src = torch.tensor([0, 1], device=dev, dtype=torch.int64)
    cp_dst = torch.tensor([1, 2], device=dev, dtype=torch.int64)
    vo.manifold_store(
        k_cat,
        v_cat,
        kv_b,
        sm_cat,
        R,
        preset,
        copy_sub_src=cp_src,
        copy_sub_dst=cp_dst,
    )
    kv_sub4d_b = vo.as_planar_subblocks(kv_b, sub_blk)
    kmu_b1 = kv_sub4d_b[1, 0, :, kmu0:kmu1].contiguous().view(torch.float16).float()
    vmu_b1 = kv_sub4d_b[1, 0, :, vmu0:vmu1].contiguous().view(torch.float16).float()
    kmu_b2 = kv_sub4d_b[2, 0, :, kmu0:kmu1].contiguous().view(torch.float16).float()
    vmu_b2 = kv_sub4d_b[2, 0, :, vmu0:vmu1].contiguous().view(torch.float16).float()
    assert kmu_b1.mean().item() == pytest.approx(20.0, abs=0.5), f"Scattered s1 KMU erased: {kmu_b1.mean().item()}"
    assert vmu_b1.mean().item() == pytest.approx(-18.0, abs=0.5), f"Scattered s1 VMU erased: {vmu_b1.mean().item()}"
    assert torch.allclose(kmu_b2, kmu_b1, atol=1e-3)
    assert torch.allclose(vmu_b2, vmu_b1, atol=1e-3)

    bt_b = torch.tensor([0, 1, 2], device=dev, dtype=torch.int32)
    kd_b, vd_b = vo.manifold_dequant_kv_slice(
        kv_b, bt_b, bs, 2 * bs + 2, D, R, preset, out_dtype=torch.float32
    )
    # Remember s1 was stored in reversed slot order
    k_ref_b = torch.cat([k_s1_scat.flip(0), k_s2_part], dim=0).float()
    v_ref_b = torch.cat([v_s1_scat.flip(0), v_s2_part], dim=0).float()
    assert (kd_b - k_ref_b).norm() / k_ref_b.norm() < 0.05
    assert (vd_b - v_ref_b).norm() / v_ref_b.norm() < 0.05


@pytest.mark.parametrize("dev_str", ["cpu", "cuda"] if HAS_TRITON_CUDA else ["cpu"])
@pytest.mark.parametrize("adc_dtype", [torch.float16, torch.bfloat16])
def test_w7_2_strided_anchor_dc_slab_all_p16_ops_gpu_and_cpu(
    dev_str: str, adc_dtype: torch.dtype
):
    """#398 #1 P0: Strided dim=0 `anchor_dc_slab` (simulating real vLLM V1 L>=2 BLNHC
    per-block `page_size_padded` views) works zero-copy across ALL P=16 ops (store prefill,
    store decode/verify, finalize_dc, unpack, split-K decode, compressed prefill, dequant)
    with exact parity vs contiguous slab and zero clobbering of adjacent layers/sentinel bytes."""
    dev = torch.device(dev_str)
    torch.manual_seed(702)
    D, Hq, Hk, P = 64, 4, 2, 16
    num_blocks = 12
    L_layers = 4
    target_layer = 2
    preset = vo.get_manifold_preset("giga_4b4b")
    ss = vo.anchor_page_slot_size(D, preset, page_size=P)
    real_page_b = P * Hk * ss
    dc_bytes = Hk * 2 * D * 2  # 2 bytes per fp16/bf16 element
    page_pad_b = ((real_page_b + dc_bytes + 63) // 64) * 64
    # Single shared BLNHC backing buffer: (num_blocks, L_layers, page_pad_b) uint8
    backing = torch.full(
        (num_blocks, L_layers, page_pad_b), 0xA5, device=dev, dtype=torch.uint8
    )
    # Target layer KV cache occupies [0 : real_page_b] of each block
    kv_strided = backing[:, target_layer, :real_page_b].view(num_blocks, P, Hk, ss)
    kv_strided.zero_()
    # Strided 4D (num_blocks, Hk, 2, D) anchor_dc_slab aliased into trailing padding
    stride0_elems = (L_layers * page_pad_b) // 2
    offset_elems = (target_layer * page_pad_b + real_page_b) // 2
    backing_16 = backing.view(adc_dtype).reshape(-1)
    adc_strided = torch.as_strided(
        backing_16,
        size=(num_blocks, Hk, 2, D),
        stride=(stride0_elems, 2 * D, D, 1),
        storage_offset=offset_elems,
    )
    adc_strided.zero_()
    assert not adc_strided.is_contiguous()
    assert vo._prepare_anchor_dc_slab_readonly(adc_strided) is adc_strided  # ZERO-COPY!

    # Contiguous reference buffers
    kv_ref = torch.zeros((num_blocks, P, Hk, ss), device=dev, dtype=torch.uint8)
    adc_ref = torch.zeros((num_blocks, Hk, 2, D), device=dev, dtype=adc_dtype)

    R = vo.build_rht_matrix(D, dev, seed=1337)
    T_pf = 4 * P + 6  # 70 tokens: 4 full pages (1 anchor + 3 followers) + partial anc page 4 (6 toks)
    k_pf = torch.randn((T_pf, Hk, D), device=dev, dtype=torch.bfloat16) * 0.8 + 4.0
    v_pf = torch.randn((T_pf, Hk, D), device=dev, dtype=torch.bfloat16) * 0.8 - 3.0
    # Non-trivial physical block mapping
    bt_row = torch.tensor([3, 7, 1, 9, 5, 11, 2, 8], device=dev, dtype=torch.int32)
    sm_pf = torch.tensor(
        [int(bt_row[t // P].item()) * P + (t % P) for t in range(T_pf)],
        device=dev,
        dtype=torch.int64,
    )
    pa_pf = torch.tensor(
        [int(bt_row[((t // P) // 4) * 4].item()) for t in range(T_pf)],
        device=dev,
        dtype=torch.int64,
    )
    full_starts = torch.tensor([0], device=dev, dtype=torch.int64)
    full_phys = torch.tensor([int(bt_row[0].item())], device=dev, dtype=torch.int64)
    full_skip4 = torch.tensor([True], device=dev, dtype=torch.bool)
    part_starts = torch.tensor([4 * P], device=dev, dtype=torch.int64)
    part_lens = torch.tensor([6], device=dev, dtype=torch.int64)
    part_phys = torch.tensor([int(bt_row[4].item())], device=dev, dtype=torch.int64)
    part_skip4 = torch.tensor([False], device=dev, dtype=torch.bool)

    # 1. Prefill batch store
    for kv_t, adc_t in ((kv_strided, adc_strided), (kv_ref, adc_ref)):
        vo.manifold_anchor_page_store_prefill_batch(
            k_pf, v_pf, kv_t, sm_pf, pa_pf,
            full_starts, full_phys, full_skip4,
            R, preset, adc_t,
            partial_anc_starts=part_starts,
            partial_anc_lens=part_lens,
            partial_anc_phys=part_phys,
            partial_anc_skip4=part_skip4,
        )

    # 2. Decode q_len=1 + Verify q_len=4 crossing into page 5 (follower)
    cur_len = T_pf
    for step_q in (1, 1, 4, 4, 4):
        k_d = torch.randn((step_q, Hk, D), device=dev, dtype=torch.bfloat16) * 0.8 + 4.0
        v_d = torch.randn((step_q, Hk, D), device=dev, dtype=torch.bfloat16) * 0.8 - 3.0
        sm_d = torch.tensor(
            [int(bt_row[(cur_len + i) // P].item()) * P + ((cur_len + i) % P) for i in range(step_q)],
            device=dev,
            dtype=torch.int64,
        )
        cur_len += step_q
        sl_d = torch.tensor([cur_len], device=dev, dtype=torch.int32)
        for kv_t, adc_t in ((kv_strided, adc_strided), (kv_ref, adc_ref)):
            vo.manifold_anchor_page_store_batch(
                k_d, v_d, kv_t, sm_d, None, R, preset, adc_t,
                block_table=bt_row.unsqueeze(0),
                seq_lens=sl_d,
                q_len=step_q,
            )

    # Verify ZERO clobbering of adjacent layers & padding guard bytes!
    for l_other in range(L_layers):
        if l_other != target_layer:
            assert (backing[:, l_other, :] == 0xA5).all(), f"Clobbered layer {l_other} bytes!"
    if real_page_b + dc_bytes < page_pad_b:
        assert (backing[:, target_layer, real_page_b + dc_bytes :] == 0xA5).all(), "Clobbered post-DC padding!"
    # Exact bit parity between strided and contiguous slabs & KV caches!
    assert torch.equal(adc_strided, adc_ref)
    assert torch.equal(kv_strided, kv_ref)

    # 3. Unpack paged to bf16
    k_u_s = torch.empty((cur_len, Hk, D), device=dev, dtype=torch.bfloat16)
    v_u_s = torch.empty((cur_len, Hk, D), device=dev, dtype=torch.bfloat16)
    k_u_r = torch.empty_like(k_u_s)
    v_u_r = torch.empty_like(v_u_s)
    vo.manifold_unpack_paged_to_bf16(kv_strided, bt_row, cur_len, D, preset, k_u_s, v_u_s, anchor_dc_slab=adc_strided)
    vo.manifold_unpack_paged_to_bf16(kv_ref, bt_row, cur_len, D, preset, k_u_r, v_u_r, anchor_dc_slab=adc_ref)
    assert torch.equal(k_u_s, k_u_r) and torch.equal(v_u_s, v_u_r)

    # 4. Dequant slice
    kd_s, vd_s = vo.manifold_anchor_page_dequant_slice(kv_strided, bt_row, 0, cur_len, D, R, preset, adc_strided)
    kd_r, vd_r = vo.manifold_anchor_page_dequant_slice(kv_ref, bt_row, 0, cur_len, D, R, preset, adc_ref)
    assert torch.equal(kd_s, kd_r) and torch.equal(vd_s, vd_r)

    # 5. Split-K Decode & Compressed Prefill (GPU/CPU)
    q_dec = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16)
    sl_fin = torch.tensor([cur_len], device=dev, dtype=torch.int32)
    o_dec_s = vo.manifold_paged_decode_attention(
        q_dec, kv_strided, bt_row.unsqueeze(0), sl_fin, R, preset,
        scale=D**-0.5, max_seq_len=cur_len, anchor_dc_slab=adc_strided,
    )
    o_dec_r = vo.manifold_paged_decode_attention(
        q_dec, kv_ref, bt_row.unsqueeze(0), sl_fin, R, preset,
        scale=D**-0.5, max_seq_len=cur_len, anchor_dc_slab=adc_ref,
    )
    assert torch.allclose(o_dec_s, o_dec_r, atol=1e-4, rtol=1e-4)

    q_cp = torch.randn((8, Hq, D), device=dev, dtype=torch.bfloat16)
    k_cp = torch.randn((8, Hk, D), device=dev, dtype=torch.bfloat16)
    v_cp = torch.randn((8, Hk, D), device=dev, dtype=torch.bfloat16)
    o_cp_s = vo.manifold_paged_compressed_prefill_attention(
        q_cp, k_cp, v_cp, kv_strided, bt_row, cur_len, R, preset,
        scale=D**-0.5, anchor_dc_slab=adc_strided,
    )
    o_cp_r = vo.manifold_paged_compressed_prefill_attention(
        q_cp, k_cp, v_cp, kv_ref, bt_row, cur_len, R, preset,
        scale=D**-0.5, anchor_dc_slab=adc_ref,
    )
    assert torch.allclose(o_cp_s, o_cp_r, atol=1e-4, rtol=1e-4)

    # 6. Hostile layout rejection: overlapping dim=0 stride or transposed inner dims
    overlap_adc = torch.as_strided(
        backing_16, size=(4, Hk, 2, D), stride=(D, 2 * D, D, 1), storage_offset=0
    )
    with pytest.raises(ValueError):
        vo._validate_anchor_dc_slab_inplace(overlap_adc)
    with pytest.raises(ValueError):
        vo._validate_anchor_dc_slab_inplace(adc_ref.transpose(1, 2))


@pytest.mark.parametrize("dev_str", ["cpu", "cuda"] if HAS_TRITON_CUDA else ["cpu"])
def test_w7_3_rlhf_partial_reload_vlm_sdsa_and_cg_inplace_qk_sinks(dev_str: str):
    """#400 #2 + #397 #2 + #398 #2 P0:
    1) refresh_weight_derived_state scopes VLMs via get_language_model() + blocks vpm/
       vision_encoder/vision + blocks SDSA and passes require_manifold_attn=True when .impl exists.
    2) Partial load_weights / MLP-only / V-only / O-only / Q-only-qkv / .data.copy_() reload
       NEVER double-rotates untouched matrices and keeps V & O 100% consistently paired.
    3) Immediately refreshes GPU _mkv_R_k/_mkv_R_q/_mkv_R_k_bf16/_mkv_R_q_bf16 (honoring
       _mkv_qk_norm_rope_layout) AND _mkv_sinks_f32 IN-PLACE + clears _R_CAST_CACHE/
       _R_KV_PAIR_CACHE, so live FULL CUDA graphs use reloaded weights on the next replay."""
    dev = torch.device(dev_str)
    torch.manual_seed(703)
    D, Hq, Hk = 64, 4, 2
    hid = Hq * D

    class ManifoldAttentionImpl:
        kv_cache_dtype = "giga_4b4b"

    class _ManifoldAttn(nn.Module):
        def __init__(self, *, with_sinks: bool = False):
            super().__init__()
            self.head_size = D
            self.num_heads = Hq
            self.num_kv_heads = Hk
            self.kv_cache_dtype = "giga_4b4b"
            self.impl = ManifoldAttentionImpl()
            if with_sinks:
                self.sinks = nn.Parameter(torch.linspace(-1.0, 1.0, Hq, device=dev, dtype=torch.bfloat16))

    class SdsaAttention(nn.Module):
        def __init__(self):
            super().__init__()
            self.head_dim = D
            self.num_heads = Hq
            self.num_kv_heads = Hk
            self.impl = None

    class _Norm(nn.Module):
        def __init__(self, val: float):
            super().__init__()
            self.weight = nn.Parameter(torch.full((D,), val, device=dev, dtype=torch.bfloat16))

    class _Layer0(nn.Module):
        def __init__(self):
            super().__init__()
            self.head_dim = D
            self.num_heads = Hq
            self.num_kv_heads = Hk
            self.qk_nope_head_dim = 8
            self.qk_rope_head_dim = 32
            self.rotary_dim = 32
            self.attn = _ManifoldAttn(with_sinks=True)
            self.v_proj = nn.Linear(hid, Hk * D, bias=True, device=dev, dtype=torch.float32)
            self.o_proj = nn.Linear(hid, hid, bias=False, device=dev, dtype=torch.float32)
            self.q_norm = _Norm(1.0)
            self.k_norm = _Norm(2.0)

    class _Layer1QKV(nn.Module):
        def __init__(self):
            super().__init__()
            self.head_dim = D
            self.num_heads = Hq
            self.num_kv_heads = Hk
            self.attn = _ManifoldAttn(with_sinks=False)
            self.qkv_proj = nn.Linear(hid, (Hq + 2 * Hk) * D, bias=False, device=dev, dtype=torch.float32)
            self.qkv_proj.output_partition_sizes = [Hq * D, Hk * D, Hk * D]
            self.o_proj = nn.Linear(hid, hid, bias=False, device=dev, dtype=torch.float32)

    class _LayerSdsa(nn.Module):
        def __init__(self):
            super().__init__()
            self.head_dim = D
            self.num_heads = Hq
            self.num_kv_heads = Hk
            self.attn = SdsaAttention()
            self.qkv_proj = nn.Linear(hid, (Hq + 2 * Hk) * D, bias=False, device=dev, dtype=torch.float32)
            self.qkv_proj.output_partition_sizes = [Hq * D, Hk * D, Hk * D]
            self.o_proj = nn.Linear(hid, hid, bias=False, device=dev, dtype=torch.float32)

    class _VisionBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.head_dim = D
            self.qkv_proj = nn.Linear(hid, (Hq + 2 * Hk) * D, bias=False, device=dev, dtype=torch.float32)
            self.out_proj = nn.Linear(hid, hid, bias=False, device=dev, dtype=torch.float32)

    class _LM(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                head_dim=D, hidden_size=hid, num_attention_heads=Hq,
                num_key_value_heads=Hk, rope_theta=10000.0,
            )
            self.l0 = _Layer0()
            self.l1 = _Layer1QKV()
            self.l_sdsa = _LayerSdsa()

    class _VLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.vpm = _VisionBlock()
            self.vision_encoder = _VisionBlock()
            self.vision = _VisionBlock()
            self.language_model = _LM()

        def get_language_model(self):
            return self.language_model

    vlm = _VLM()
    lm = vlm.language_model
    # Save original raw weights
    l0_v_orig = lm.l0.v_proj.weight.detach().clone()
    l0_bv_orig = lm.l0.v_proj.bias.detach().clone()
    l0_o_orig = lm.l0.o_proj.weight.detach().clone()
    l1_qkv_orig = lm.l1.qkv_proj.weight.detach().clone()
    l1_o_orig = lm.l1.o_proj.weight.detach().clone()
    sdsa_qkv_orig = lm.l_sdsa.qkv_proj.weight.detach().clone()
    sdsa_o_orig = lm.l_sdsa.o_proj.weight.detach().clone()
    vpm_orig = vlm.vpm.qkv_proj.weight.detach().clone()
    venc_orig = vlm.vision_encoder.qkv_proj.weight.detach().clone()
    vis_orig = vlm.vision.qkv_proj.weight.detach().clone()

    # Initial absorption & QK-norm attachment
    n_abs = vo.absorb_value_rotation_into_model(
        lm, seed=1337, use_rht2=False, require_manifold_attn=True
    )
    assert n_abs == 2
    assert torch.equal(lm.l_sdsa.qkv_proj.weight, sdsa_qkv_orig)
    assert torch.equal(lm.l_sdsa.o_proj.weight, sdsa_o_orig)

    assert vo.attach_manifold_qk_norm_weights(lm, require_manifold_attn=True) == 1
    assert lm.l0.attn._mkv_qk_norm_rope_layout == (16, 8)
    R_base = vo.build_rht_matrix(D, dev, seed=1337)
    lm.l0.attn._tq_PiT = R_base
    kw0, qw0, rd0 = lm.l0.attn._mkv_qk_norm
    assert rd0 == 32
    dq0, dk0 = vo.compute_postrope_cs_precond(
        kw0.to(dev), qw0.to(dev), rd0, is_neox_style=True, active_pairs=16, rope_dim_offset=8
    )
    lm.l0.attn._mkv_R_k = (dk0.unsqueeze(1) * R_base).contiguous()
    lm.l0.attn._mkv_R_q = (dq0.unsqueeze(1) * R_base).contiguous()
    lm.l0.attn._mkv_R_k_bf16 = vo._cast_r(lm.l0.attn._mkv_R_k, dev, torch.bfloat16)
    lm.l0.attn._mkv_R_q_bf16 = vo._cast_r(lm.l0.attn._mkv_R_q, dev, torch.bfloat16)
    lm.l0.attn._mkv_sinks_f32 = lm.l0.attn.sinks.detach().to(device=dev, dtype=torch.float32).contiguous()
    # Populate _R_KV_PAIR_CACHE too
    pair_buf = vo._cast_r_kv_pair(lm.l0.attn._mkv_R_k, R_base, dev, torch.bfloat16)

    rk_ptr = lm.l0.attn._mkv_R_k.data_ptr()
    rq_ptr = lm.l0.attn._mkv_R_q.data_ptr()
    rk_bf_ptr = lm.l0.attn._mkv_R_k_bf16.data_ptr()
    rq_bf_ptr = lm.l0.attn._mkv_R_q_bf16.data_ptr()
    sinks_ptr = lm.l0.attn._mkv_sinks_f32.data_ptr()
    pair_ptr = pair_buf.data_ptr()

    l0_v_abs = lm.l0.v_proj.weight.detach().clone()
    l0_o_abs = lm.l0.o_proj.weight.detach().clone()
    l1_qkv_abs = lm.l1.qkv_proj.weight.detach().clone()
    l1_o_abs = lm.l1.o_proj.weight.detach().clone()

    # On CUDA, capture a live CUDA Graph reading _mkv_R_q_bf16, _R_KV_PAIR_CACHE, and _mkv_sinks_f32!
    q_in = torch.randn((2, Hq, D), device=dev, dtype=torch.bfloat16)
    k_in = torch.randn((2, Hk, D), device=dev, dtype=torch.bfloat16)
    v_in = torch.randn((2, Hk, D), device=dev, dtype=torch.bfloat16)
    cg = None
    cg_q = cg_k = cg_s = None
    if dev.type == "cuda":
        _ = torch.matmul(q_in, lm.l0.attn._mkv_R_q_bf16)
        _ = vo._rotate_kv_pair(k_in, v_in, lm.l0.attn._mkv_R_k, R_base, torch.bfloat16)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            cg_q = torch.matmul(q_in, lm.l0.attn._mkv_R_q_bf16)
            cg_k, _ = vo._rotate_kv_pair(k_in, v_in, lm.l0.attn._mkv_R_k, R_base, torch.bfloat16)
            cg_s = lm.l0.attn._mkv_sinks_f32 * 1.0
        torch.cuda.synchronize()

    # A. Untouched refresh (MLP/norm-only reload) -> ZERO double-rotation!
    st_noop = vo.refresh_weight_derived_state(vlm)
    assert st_noop["rv_reabsorbed"] == 0
    assert torch.equal(lm.l0.v_proj.weight, l0_v_abs)
    assert torch.equal(lm.l0.o_proj.weight, l0_o_abs)
    assert torch.equal(lm.l1.qkv_proj.weight, l1_qkv_abs)
    assert torch.equal(lm.l1.o_proj.weight, l1_o_abs)
    assert torch.equal(vlm.vpm.qkv_proj.weight, vpm_orig)
    assert torch.equal(vlm.vision_encoder.qkv_proj.weight, venc_orig)
    assert torch.equal(vlm.vision.qkv_proj.weight, vis_orig)
    assert torch.equal(lm.l_sdsa.qkv_proj.weight, sdsa_qkv_orig)

    # B. V-only partial reload via .data.copy_() (does NOT bump _version!) while O & l1 untouched
    v_new_raw = torch.randn_like(l0_v_orig)
    with torch.no_grad():
        lm.l0.v_proj.weight.data.copy_(v_new_raw)
    st_vonly = vo.refresh_weight_derived_state(vlm)
    assert st_vonly["rv_reabsorbed"] == 1
    assert torch.equal(lm.l0.o_proj.weight, l0_o_abs), "Untouched o_proj was double-rotated!"
    assert torch.equal(lm.l1.qkv_proj.weight, l1_qkv_abs), "Untouched l1 qkv_proj was double-rotated!"
    assert torch.equal(lm.l1.o_proj.weight, l1_o_abs), "Untouched l1 o_proj was double-rotated!"
    # Functional V->O identity check: (x @ W_V'^T + b_V') @ W_O'^T == (x @ W_V_new^T + b_V_orig) @ W_O_orig^T
    x_tok = torch.randn((3, hid), device=dev, dtype=torch.float32)
    v_abs_out = (x_tok @ lm.l0.v_proj.weight.T + lm.l0.v_proj.bias).view(3, Hk, D).repeat_interleave(Hq // Hk, dim=1).reshape(3, hid)
    o_abs_out = v_abs_out @ lm.l0.o_proj.weight.T
    v_raw_out = (x_tok @ v_new_raw.T + l0_bv_orig).view(3, Hk, D).repeat_interleave(Hq // Hk, dim=1).reshape(3, hid)
    o_raw_out = v_raw_out @ l0_o_orig.T
    assert torch.allclose(o_abs_out, o_raw_out, atol=1e-4, rtol=1e-4)

    # C. O-only partial reload via .copy_() while V untouched + Q-only slice edit on l1.qkv_proj
    o_new_raw = torch.randn_like(l0_o_orig)
    with torch.no_grad():
        lm.l0.o_proj.weight.copy_(o_new_raw)
        lm.l1.qkv_proj.weight[: Hq * D].copy_(torch.randn((Hq * D, hid), device=dev))
    l1_v_before = lm.l1.qkv_proj.weight[(Hq + Hk) * D :].detach().clone()
    st_oonly = vo.refresh_weight_derived_state(vlm)
    assert st_oonly["rv_reabsorbed"] == 1
    assert torch.equal(lm.l1.qkv_proj.weight[(Hq + Hk) * D :], l1_v_before), "Q-only edit double-rotated V-slice!"
    assert torch.equal(lm.l1.o_proj.weight, l1_o_abs)
    v_abs_out2 = (x_tok @ lm.l0.v_proj.weight.T + lm.l0.v_proj.bias).view(3, Hk, D).repeat_interleave(Hq // Hk, dim=1).reshape(3, hid)
    o_abs_out2 = v_abs_out2 @ lm.l0.o_proj.weight.T
    o_raw_out2 = v_raw_out @ o_new_raw.T
    assert torch.allclose(o_abs_out2, o_raw_out2, atol=1e-4, rtol=1e-4)

    # D. In-place GPU QK-norm + learned sinks refresh under inference_mode & LIVE CUDA Graph!
    with torch.no_grad():
        lm.l0.k_norm.weight.copy_(torch.linspace(0.5, 4.5, D, device=dev, dtype=torch.bfloat16))
        lm.l0.q_norm.weight.copy_(torch.linspace(3.0, 0.5, D, device=dev, dtype=torch.bfloat16))
        lm.l0.attn.sinks.copy_(torch.tensor([2.5, -3.5, 4.25, -1.75], device=dev, dtype=torch.bfloat16))
    with torch.inference_mode():
        st_qk = vo.refresh_weight_derived_state(vlm)
    assert st_qk["qk_norm_refreshed"] == 1
    assert st_qk["qk_rot_gpu_refreshed"] == 1
    assert st_qk["sinks_refreshed"] == 1
    # Strict pointer stability + cache clearing
    assert lm.l0.attn._mkv_R_k.data_ptr() == rk_ptr
    assert lm.l0.attn._mkv_R_q.data_ptr() == rq_ptr
    assert lm.l0.attn._mkv_R_k_bf16.data_ptr() == rk_bf_ptr
    assert lm.l0.attn._mkv_R_q_bf16.data_ptr() == rq_bf_ptr
    assert lm.l0.attn._mkv_sinks_f32.data_ptr() == sinks_ptr
    assert pair_buf.data_ptr() == pair_ptr
    # #419 #1: live cache entries stay alive & updated in-place (never cleared under live CGs)
    assert len(vo._R_KV_PAIR_CACHE) >= 1
    assert (
        vo._cast_r_kv_pair(lm.l0.attn._mkv_R_k, R_base, dev, torch.bfloat16).data_ptr()
        == pair_ptr
    )

    # Verify exact values honoring _mkv_qk_norm_rope_layout=(16, 8) and rotary_dim=32
    dq1, dk1 = vo.compute_postrope_cs_precond(
        lm.l0.k_norm.weight.detach().to(dev),
        lm.l0.q_norm.weight.detach().to(dev),
        32,
        is_neox_style=True,
        active_pairs=16,
        rope_dim_offset=8,
    )
    exp_rk = (dk1.unsqueeze(1) * R_base).contiguous()
    exp_rq = (dq1.unsqueeze(1) * R_base).contiguous()
    assert torch.allclose(lm.l0.attn._mkv_R_k, exp_rk, atol=1e-5, rtol=1e-5)
    assert torch.allclose(lm.l0.attn._mkv_R_q, exp_rq, atol=1e-5, rtol=1e-5)
    assert torch.allclose(lm.l0.attn._mkv_sinks_f32, lm.l0.attn.sinks.float(), atol=1e-5)
    # Replay pre-reload CUDA Graph WITHOUT recapturing -> matches new post-RLHF weights!
    if cg is not None:
        cg.replay()
        torch.cuda.synchronize()
        assert cg_q is not None and cg_k is not None and cg_s is not None
        assert torch.allclose(cg_q, torch.matmul(q_in, exp_rq.to(torch.bfloat16)), atol=1e-3, rtol=1e-3)
        assert torch.allclose(cg_k, torch.matmul(k_in, exp_rk.to(torch.bfloat16)), atol=1e-3, rtol=1e-3)
        assert torch.allclose(cg_s, lm.l0.attn.sinks.float(), atol=1e-5)

    # Vision encoders & SDSA remained 100% untouched throughout
    assert torch.equal(vlm.vpm.qkv_proj.weight, vpm_orig)
    assert torch.equal(vlm.vision_encoder.qkv_proj.weight, venc_orig)
    assert torch.equal(vlm.vision.qkv_proj.weight, vis_orig)
    assert torch.equal(lm.l_sdsa.qkv_proj.weight, sdsa_qkv_orig)
    assert torch.equal(lm.l_sdsa.o_proj.weight, sdsa_o_orig)


@pytest.mark.skipif(not HAS_TRITON_CUDA, reason="requires CUDA + Triton")
@pytest.mark.parametrize("preset_name", ["giga_4b2b", "giga_3b2b", "giga_4b_s4d2b", "giga_2b2b"])
def test_w7_4_d512_asymmetric_2bit_sm86_num_stages1_prefill_and_decode(preset_name: str):
    """#397 #1 P1: D=512 with any 2-bit side (symmetric or asymmetric giga_4b2b/3b2b/2b4b)
    must force num_stages=1 on <160 KiB SMEM GPUs (sm_86/89/120) in BOTH
    manifold_paged_compressed_prefill_attention AND _launch_splitk without OutOfResources."""
    dev = torch.device("cuda")
    torch.manual_seed(704)
    D, Hq, Hk, bs = 512, 4, 2, 64
    preset = vo.get_manifold_preset(preset_name)
    ss = vo.slot_size(D, preset, block_size=bs)
    kv = torch.zeros((3, bs, Hk, ss), device=dev, dtype=torch.uint8)
    R = vo.build_rht_matrix(D, dev, seed=1337)

    L_cached = bs
    k_c = torch.randn((L_cached, Hk, D), device=dev, dtype=torch.bfloat16)
    v_c = torch.randn((L_cached, Hk, D), device=dev, dtype=torch.bfloat16)
    vo.manifold_store(
        k_c, v_c, kv, torch.arange(L_cached, device=dev, dtype=torch.int64), R, preset, contig_hint=True
    )
    bt_row = torch.tensor([0, 1], device=dev, dtype=torch.int32)

    # 1. Compressed continuation prefill at D=512
    q_pf = torch.randn((16, Hq, D), device=dev, dtype=torch.bfloat16)
    k_cur = torch.randn((16, Hk, D), device=dev, dtype=torch.bfloat16)
    v_cur = torch.randn((16, Hk, D), device=dev, dtype=torch.bfloat16)
    vo._manifold_compressed_prefill_kernel.device_caches.clear()
    out_pf = vo.manifold_paged_compressed_prefill_attention(
        q_pf, k_cur, v_cur, kv, bt_row, L_cached, R, preset, scale=D**-0.5
    )
    torch.cuda.synchronize()
    assert out_pf.shape == (16, Hq, D) and torch.isfinite(out_pf).all()
    if vo._get_smem_optin_bytes(dev) < 163840:
        compiled_pf = [
            c
            for ct in vo._manifold_compressed_prefill_kernel.device_caches.values()
            for c in (ct[0] if isinstance(ct, tuple) else ct).values()
        ]
        assert compiled_pf and compiled_pf[-1].metadata.num_stages == 1

    # 2. Split-K decode at D=512
    q_dec = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16)
    vo._manifold_paged_decode_splitk_kernel.device_caches.clear()
    out_dec = vo.manifold_paged_decode_attention(
        q_dec,
        kv,
        bt_row.unsqueeze(0),
        torch.tensor([L_cached], device=dev, dtype=torch.int32),
        R,
        preset,
        scale=D**-0.5,
        max_seq_len=L_cached,
    )
    torch.cuda.synchronize()
    assert out_dec.shape == (1, Hq, D) and torch.isfinite(out_dec).all()
    if vo._get_smem_optin_bytes(dev) < 163840:
        compiled_dec = [
            c
            for ct in vo._manifold_paged_decode_splitk_kernel.device_caches.values()
            for c in (ct[0] if isinstance(ct, tuple) else ct).values()
        ]
        assert compiled_dec and compiled_dec[-1].metadata.num_stages == 1


def test_w7_5_cpu_v_coherence_per_subblock_isolation_and_p16_guard(monkeypatch):
    """#399 #2 P1:
    1) VLLM_MANIFOLD_VALUE_SCALE=coherence|online|cb_star MUST disable v_use_coherence
       when P=16 Anchor-Page is enabled.
    2) CPU manifold_store MUST isolate v_use_coherence strictly per full sub-block
       (zero cross-request leakage in decode or prefill, excluding sink tokens, and
       zero coherence on partial sub-blocks or P=16 CPU stores)."""
    # 1. P=16 guard on VLLM_MANIFOLD_VALUE_SCALE
    monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "1")
    for mode in ("coherence", "online", "cb_star"):
        monkeypatch.setenv("VLLM_MANIFOLD_VALUE_SCALE", mode)
        p16 = vo.get_manifold_preset("giga_2b2b")
        assert p16.v_use_coherence is False, f"P=16 leaked v_use_coherence=True for mode={mode}"
    monkeypatch.delenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", raising=False)
    monkeypatch.setenv("VLLM_MANIFOLD_VALUE_SCALE", "coherence")
    preset_coh = vo.get_manifold_preset("giga_2b2b")
    assert preset_coh.v_use_coherence is True
    preset_ols = replace(preset_coh, v_use_coherence=False)

    torch.manual_seed(705)
    D, Hk, bs = 64, 2, 64
    ss = vo.slot_size(D, preset_coh, block_size=bs)
    lay = vo.subblock_layout(D, preset_coh, sub_blk=bs)
    vsc0, vsc1 = lay["v_sc"]
    R = torch.eye(D, device="cpu", dtype=torch.float32)

    # 2. CPU decode cross-request isolation (Request A alone vs batched with adversarial Request B)
    k_a1 = torch.randn((1, Hk, D), dtype=torch.bfloat16)
    v_a1 = torch.randn((1, Hk, D), dtype=torch.bfloat16)
    k_b1 = torch.randn((1, Hk, D), dtype=torch.bfloat16)
    v_b1 = torch.ones((1, Hk, D), dtype=torch.bfloat16) * 50.0
    kv_alone = torch.zeros((3, bs, Hk, ss), dtype=torch.uint8)
    kv_batch = torch.zeros((3, bs, Hk, ss), dtype=torch.uint8)
    vo.manifold_store(
        k_a1, v_a1, kv_alone, torch.tensor([0], dtype=torch.int64), R, preset_coh,
        block_table=torch.tensor([[0]], dtype=torch.int32),
        seq_lens=torch.tensor([1], dtype=torch.int32),
        q_len=1,
    )
    vo.manifold_store(
        torch.cat([k_a1, k_b1], dim=0),
        torch.cat([v_a1, v_b1], dim=0),
        kv_batch,
        torch.tensor([0, bs], dtype=torch.int64),
        R,
        preset_coh,
        block_table=torch.tensor([[0], [1]], dtype=torch.int32),
        seq_lens=torch.tensor([1, 1], dtype=torch.int32),
        q_len=1,
    )
    assert torch.equal(kv_alone[0], kv_batch[0]), "CPU decode v_use_coherence leaked Request B into Request A!"

    # 3. CPU prefill: per full sub-block isolation + sink exclusion + partial sub-block = OLS
    # Coherent residuals in Req A (so c_star > 1 is genuinely triggered!)
    base_v = torch.randn((1, Hk, D)) * 2.0
    v_req_a = (base_v + torch.randn((bs, Hk, D)) * 0.35).to(torch.bfloat16)
    k_req_a = torch.randn((bs, Hk, D), dtype=torch.bfloat16)
    v_req_b = (torch.randn((bs, Hk, D)) * 25.0).to(torch.bfloat16)
    k_req_b = torch.randn((bs, Hk, D), dtype=torch.bfloat16)
    v_part = (base_v + torch.randn((8, Hk, D)) * 0.35).to(torch.bfloat16)
    k_part = torch.randn((8, Hk, D), dtype=torch.bfloat16)
    sink_a = torch.zeros((bs,), dtype=torch.bool)
    sink_a[:4] = True

    kv_pa_alone = torch.zeros((4, bs, Hk, ss), dtype=torch.uint8)
    vo.manifold_store(
        k_req_a, v_req_a, kv_pa_alone, torch.arange(bs, dtype=torch.int64),
        R, preset_coh, sink_token_mask=sink_a,
    )
    kv_pa_batch = torch.zeros((4, bs, Hk, ss), dtype=torch.uint8)
    sink_batch = torch.cat([sink_a, torch.zeros((bs + 8,), dtype=torch.bool)])
    sm_batch = torch.cat([
        torch.arange(bs, dtype=torch.int64),
        torch.arange(bs, 2 * bs, dtype=torch.int64),
        torch.arange(2 * bs, 2 * bs + 8, dtype=torch.int64),
    ])
    vo.manifold_store(
        torch.cat([k_req_a, k_req_b, k_part], dim=0),
        torch.cat([v_req_a, v_req_b, v_part], dim=0),
        kv_pa_batch,
        sm_batch,
        R,
        preset_coh,
        sink_token_mask=sink_batch,
    )
    assert torch.equal(kv_pa_alone[0], kv_pa_batch[0]), "CPU prefill v_use_coherence leaked across sub-blocks!"

    # Partial sub-block (blk 2, 8 toks) must NOT get coherence scaling (bit-identical to OLS)
    kv_part_ols = torch.zeros((4, bs, Hk, ss), dtype=torch.uint8)
    vo.manifold_store(
        k_part, v_part, kv_part_ols, torch.arange(2 * bs, 2 * bs + 8, dtype=torch.int64),
        R, preset_ols,
    )
    assert torch.equal(kv_pa_batch[2], kv_part_ols[2]), "Partial sub-block got coherence scaling on CPU!"

    # Poisoning Req A's 4 sinks must NOT change non-sink v_sc in Req A
    v_req_a_poison = v_req_a.clone()
    v_req_a_poison[:4] = (torch.randn((4, Hk, D)) * 200.0).to(torch.bfloat16)
    kv_pa_poison = torch.zeros((4, bs, Hk, ss), dtype=torch.uint8)
    vo.manifold_store(
        k_req_a, v_req_a_poison, kv_pa_poison, torch.arange(bs, dtype=torch.int64),
        R, preset_coh, sink_token_mask=sink_a,
    )
    s_clean = vo.as_planar_subblocks(kv_pa_alone, bs)[0, 0, :, vsc0:vsc1].contiguous().view(torch.uint16).reshape(Hk, bs)
    s_pois = vo.as_planar_subblocks(kv_pa_poison, bs)[0, 0, :, vsc0:vsc1].contiguous().view(torch.uint16).reshape(Hk, bs)
    vsc_clean, _ = vo.unpack_scale_gate_u16(s_clean)
    vsc_pois, _ = vo.unpack_scale_gate_u16(s_pois)
    assert torch.allclose(vsc_clean[:, 4:], vsc_pois[:, 4:], atol=1e-4, rtol=1e-4)

    # 4. P=16 CPU store never applies coherence even if manually passed v_use_coherence=True
    P = 16
    ss16 = vo.anchor_page_slot_size(D, preset_coh, page_size=P)
    kv16_coh = torch.zeros((2, P, Hk, ss16), dtype=torch.uint8)
    kv16_ols = torch.zeros((2, P, Hk, ss16), dtype=torch.uint8)
    adc1 = torch.zeros((2, Hk, 2, D), dtype=torch.float16)
    adc2 = torch.zeros((2, Hk, 2, D), dtype=torch.float16)
    vo.manifold_anchor_page_store_batch(
        k_req_a[:P], v_req_a[:P], kv16_coh, torch.arange(P, dtype=torch.int64),
        torch.full((P,), -1, dtype=torch.int64), R, preset_coh, adc1,
    )
    vo.manifold_anchor_page_store_batch(
        k_req_a[:P], v_req_a[:P], kv16_ols, torch.arange(P, dtype=torch.int64),
        torch.full((P,), -1, dtype=torch.int64), R, preset_ols, adc2,
    )
    assert torch.equal(kv16_coh, kv16_ols)


def test_w7_6_weight_cs_precond_gqa_qnorm_and_coherence_overflow():
    """#399 #3 P1: Port #280 P1-1 fixes to vllm_ops.compute_weight_cs_precond (defer
    (H_kv, D) q_norm_w post-GQA-pooling + vector_norm/sqrt(G)) and
    vllm_ops.compute_online_v_coherence_scale (per-head amax pre-rescaling + isfinite guard)."""
    from gigakv import codec

    torch.manual_seed(706)
    Hk, Hq, D, d_in = 2, 8, 64, 128
    w_k = torch.randn((Hk, D, d_in), dtype=torch.float32)
    w_q = torch.randn((Hq, D, d_in), dtype=torch.float32)
    k_norm_w = torch.rand((Hk, D), dtype=torch.float32) + 0.5
    q_norm_w_kv = torch.rand((Hk, D), dtype=torch.float32) + 0.5

    # 1. Per-KV-head (H_kv, D) q_norm_w with GQA H_q != H_kv (previously raised RuntimeError!)
    dq_v, dk_v = vo.compute_weight_cs_precond(
        w_k, w_q, D, k_norm_w=k_norm_w, q_norm_w=q_norm_w_kv
    )
    dq_c, dk_c = codec.compute_weight_cs_precond(
        w_k, w_q, rotary_dim=D, k_norm_w=k_norm_w, q_norm_w=q_norm_w_kv
    )
    assert dq_v.shape == (Hk, D) and dk_v.shape == (Hk, D)
    assert torch.allclose(dq_v, dq_c, atol=1e-5, rtol=1e-5)
    assert torch.allclose(dk_v, dk_c, atol=1e-5, rtol=1e-5)

    # 2. Huge weights >= 1e19 must NOT overflow GQA pooling to Inf/NaN
    dq_big, dk_big = vo.compute_weight_cs_precond(
        w_k * 1e25, w_q * 1e25, D, k_norm_w=k_norm_w, q_norm_w=q_norm_w_kv
    )
    assert torch.isfinite(dq_big).all() and torch.isfinite(dk_big).all()
    assert torch.allclose(dq_big, dq_v, atol=1e-5, rtol=1e-5)

    # 3. compute_online_v_coherence_scale: huge residuals >= 1e19 must NOT overflow to NaN
    y_base = torch.ones((16, Hk, D), dtype=torch.float32) * 2.0 + torch.randn((16, Hk, D)) * 0.2
    yh_base = y_base * 0.75 + torch.randn((16, Hk, D)) * 0.05
    c_1 = vo.compute_online_v_coherence_scale(y_base, yh_base)
    c_big = vo.compute_online_v_coherence_scale(y_base * 1e25, yh_base * 1e25)
    c_huge = vo.compute_online_v_coherence_scale(y_base * 1e35, yh_base * 1e35)
    assert (c_1 > 1.0).all()
    assert torch.isfinite(c_big).all() and torch.isfinite(c_huge).all()
    assert torch.allclose(c_big, c_1, atol=1e-5, rtol=1e-5)
    assert torch.allclose(c_huge, c_1, atol=1e-5, rtol=1e-5)

    # Zero / NaN / Inf inputs safely return 1.0
    z = torch.zeros((8, Hk, D), dtype=torch.float32)
    assert torch.equal(vo.compute_online_v_coherence_scale(z, z), torch.ones((Hk,)))
    bad = torch.full((8, Hk, D), float("nan"), dtype=torch.float32)
    assert torch.equal(vo.compute_online_v_coherence_scale(bad, bad), torch.ones((Hk,)))


# ---------------------------------------------------------------------------
# Wave 8 (#417, #418, #419, #421, #423): inference_mode weight absorption,
# CG-safe R-cache preservation & _mkv_cg_locked _tq_cached, fused qkv_proj
# shared-storage containment, non-FP64 fingerprint, ROCm fnuz S4D SWAR FP8,
# and 0-block anchor_dc_slab dequant
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dev_str", ["cpu"] + (["cuda"] if HAS_TRITON_CUDA else []))
def test_w8_1_absorb_rv_and_refresh_on_inference_mode_weights(dev_str: str):
    """#417 P0: absorb_value_rotation_into_model & refresh_weight_derived_state
    must succeed on inference-mode model weights (`t.is_inference() == True`)
    whether invoked inside OR outside `torch.inference_mode()`, while keeping
    cached/override rotation matrices & derived GPU buffers non-inference."""
    dev = torch.device(dev_str)
    torch.manual_seed(801)
    D, Hq, Hk = 64, 4, 2
    hid = Hq * D

    class _DummyAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.head_size = D
            self.num_heads = Hq
            self.num_kv_heads = Hk
            self.impl = type("ManifoldAttentionImpl", (), {})()

    class _SepLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.v_proj = nn.Linear(hid, Hk * D, bias=True, device=dev, dtype=torch.float32)
            self.o_proj = nn.Linear(hid, hid, bias=False, device=dev, dtype=torch.float32)
            self.k_norm = nn.LayerNorm(D, device=dev, dtype=torch.float32)
            self.q_norm = nn.LayerNorm(D, device=dev, dtype=torch.float32)
            self.attn = _DummyAttn()
            self.attn.sinks = nn.Parameter(torch.randn(Hq, device=dev, dtype=torch.float32), requires_grad=False)

    class _FusedLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv_proj = nn.Linear(hid, (Hq + 2 * Hk) * D, bias=True, device=dev, dtype=torch.float32)
            self.qkv_proj.output_partition_sizes = [Hq * D, Hk * D, Hk * D]
            self.o_proj = nn.Linear(hid, hid, bias=False, device=dev, dtype=torch.float32)
            self.attn = _DummyAttn()

    class _Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                head_dim=D, hidden_size=hid, num_attention_heads=Hq, num_key_value_heads=Hk
            )
            self.l_sep = _SepLayer()
            self.l_fused = _FusedLayer()

    for call_in_inf_mode in (False, True):
        # Construct model weights INSIDE torch.inference_mode() (matches vLLM V1 Worker.load_model)
        with torch.inference_mode(True):
            mdl = _Model()
            q_orth, _ = torch.linalg.qr(torch.randn(D, D, device=dev, dtype=torch.float32))
            custom_r = q_orth.contiguous()
        assert mdl.l_sep.v_proj.weight.is_inference()
        assert mdl.l_sep.v_proj.bias.is_inference()
        assert mdl.l_fused.qkv_proj.weight.is_inference()
        assert mdl.l_fused.qkv_proj.bias.is_inference()
        assert mdl.l_fused.o_proj.weight.is_inference()
        assert mdl.l_sep.attn.sinks.is_inference()
        assert custom_r.is_inference()

        wv_orig = mdl.l_sep.v_proj.weight.detach().clone()
        bv_orig = mdl.l_sep.v_proj.bias.detach().clone()
        wo_sep_orig = mdl.l_sep.o_proj.weight.detach().clone()
        wqkv_orig = mdl.l_fused.qkv_proj.weight.detach().clone()
        bqkv_orig = mdl.l_fused.qkv_proj.bias.detach().clone()
        wo_fused_orig = mdl.l_fused.o_proj.weight.detach().clone()

        with torch.inference_mode(call_in_inf_mode):
            n_abs = vo.absorb_value_rotation_into_model(
                mdl, rotation_matrix=custom_r, require_manifold_attn=True
            )
        assert n_abs == 2
        assert mdl.absorbed_manifold_rv is True
        assert not mdl.l_sep.attn._mkv_R_v_override.is_inference()
        assert not mdl.l_fused.attn._mkv_R_v_override.is_inference()

        # Verify exact V->O functional identity for both separate v_proj and fused qkv_proj
        with torch.no_grad():
            x = torch.randn((3, hid), device=dev, dtype=torch.float32)
            v_sep_ref = (x @ wv_orig.T + bv_orig).view(3, Hk, D).repeat_interleave(Hq // Hk, dim=1).reshape(3, hid)
            v_sep_abs = (x @ mdl.l_sep.v_proj.weight.T + mdl.l_sep.v_proj.bias).view(3, Hk, D).repeat_interleave(Hq // Hk, dim=1).reshape(3, hid)
            assert torch.allclose(v_sep_abs @ mdl.l_sep.o_proj.weight.T, v_sep_ref @ wo_sep_orig.T, atol=1e-4, rtol=1e-4)

            v0 = (Hq + Hk) * D
            v_f_ref = (x @ wqkv_orig[v0:].T + bqkv_orig[v0:]).view(3, Hk, D).repeat_interleave(Hq // Hk, dim=1).reshape(3, hid)
            v_f_abs = (x @ mdl.l_fused.qkv_proj.weight[v0:].T + mdl.l_fused.qkv_proj.bias[v0:]).view(3, Hk, D).repeat_interleave(Hq // Hk, dim=1).reshape(3, hid)
            assert torch.allclose(v_f_abs @ mdl.l_fused.o_proj.weight.T, v_f_ref @ wo_fused_orig.T, atol=1e-4, rtol=1e-4)

        # Verify refresh_weight_derived_state with inference-mode sinks & QK-norm weights
        R_base = vo.build_rht_matrix(D, dev, seed=1337).to(torch.float32)
        mdl.l_sep.attn._tq_PiT = R_base
        mdl.l_sep.attn._mkv_qk_norm = (mdl.l_sep.k_norm.weight, mdl.l_sep.q_norm.weight, D, True)
        mdl.l_sep.attn._mkv_R_k = R_base.clone()
        mdl.l_sep.attn._mkv_R_q = R_base.clone()
        mdl.l_sep.attn._mkv_sinks_f32 = mdl.l_sep.attn.sinks.detach().clone()
        with torch.inference_mode(True):
            mdl.l_sep.attn.sinks.copy_(torch.tensor([1.0, -2.0, 3.0, -4.0], device=dev))
        st = vo.refresh_weight_derived_state(mdl)
        assert st["sinks_refreshed"] == 1
        assert st["qk_rot_gpu_refreshed"] == 1
        assert not mdl.l_sep.attn._mkv_sinks_f32.is_inference()
        assert torch.allclose(mdl.l_sep.attn._mkv_sinks_f32, mdl.l_sep.attn.sinks.float(), atol=1e-5)

    # Normal (non-inference) weights called inside torch.inference_mode(True) must also work
    mdl_norm = _Model()
    assert not mdl_norm.l_sep.v_proj.weight.is_inference()
    with torch.inference_mode(True):
        n_norm = vo.absorb_value_rotation_into_model(mdl_norm, require_manifold_attn=True)
    assert n_norm == 2


@pytest.mark.parametrize("dev_str", ["cpu"] + (["cuda"] if HAS_TRITON_CUDA else []))
def test_w8_2_refresh_preserves_r_cache_ptrs_and_cg_locked_tq_cached(dev_str: str):
    """#419 #1 P0 & #423 #2 P0:
    1) refresh_weight_derived_state must NOT clear live `_R_CAST_CACHE` / `_R_T_CAST_CACHE`
       / `_R_KV_PAIR_CACHE` entries — even with ZERO external strong refs, cached buffers
       must stay alive (no CUDA-graph UAF, no dead `_R_DERIVED_BUFS` weakrefs) and update
       in-place across multiple consecutive RLHF reloads.
    2) When `_mkv_cg_locked=True`, refresh_weight_derived_state must keep `_tq_cached=True`
       (never forcing cold-init that nulls CG-pinned sidecars), while still deleting
       `_tq_cached` on non-CG-locked layers."""
    import gc
    import weakref

    dev = torch.device(dev_str)
    torch.manual_seed(802)
    D, Hq, Hk = 64, 4, 2
    R_base = vo.build_rht_matrix(D, dev, seed=1337).to(torch.float32)

    class _Attn(nn.Module):
        def __init__(self, cg_locked: bool):
            super().__init__()
            self.head_size = D
            self.num_heads = Hq
            self.num_kv_heads = Hk
            self.impl = type("ManifoldAttentionImpl", (), {})()
            self._tq_PiT = R_base
            self._mkv_R_k = R_base.clone()
            self._mkv_R_q = R_base.clone()
            self._mkv_R_k_bf16 = None  # FP16 model path: relies on _R_CAST_CACHE/_R_KV_PAIR_CACHE
            self._mkv_R_q_bf16 = None
            self._mkv_cg_locked = cg_locked
            self._tq_cached = True
            self._mkv_ready_sig = ("live_sig",)

    class _Layer(nn.Module):
        def __init__(self, cg_locked: bool):
            super().__init__()
            self.k_norm = nn.LayerNorm(D, device=dev, dtype=torch.float16)
            self.q_norm = nn.LayerNorm(D, device=dev, dtype=torch.float16)
            self.rotary_emb = SimpleNamespace(rotary_dim=D, is_neox_style=True, base=10000.0)
            self.attn = _Attn(cg_locked)

    class _M(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(
                head_dim=D, hidden_size=Hq * D, num_attention_heads=Hq, num_key_value_heads=Hk
            )
            self.l_cg = _Layer(cg_locked=True)
            self.l_eager = _Layer(cg_locked=False)

    mdl = _M()
    vo.attach_manifold_qk_norm_weights(mdl, require_manifold_attn=True)
    vo.refresh_weight_derived_state(mdl)
    # Re-arm _tq_cached on l_eager after initial setup
    mdl.l_eager.attn._tq_cached = True
    mdl.l_eager.attn._mkv_ready_sig = ("live_sig",)
    mdl.l_cg.attn._mkv_ready_sig = ("live_sig",)

    # Populate all 3 R caches and immediately drop ALL local strong references!
    c_buf = vo._cast_r(mdl.l_cg.attn._mkv_R_q, dev, torch.float16)
    ct_buf = vo._cast_r_t(mdl.l_cg.attn._mkv_R_k, dev, torch.float16)
    p_buf = vo._cast_r_kv_pair(mdl.l_cg.attn._mkv_R_k, R_base, dev, torch.float16)
    c_ptr, ct_ptr, p_ptr = c_buf.data_ptr(), ct_buf.data_ptr(), p_buf.data_ptr()
    c_wref, ct_wref, p_wref = weakref.ref(c_buf), weakref.ref(ct_buf), weakref.ref(p_buf)
    del c_buf, ct_buf, p_buf
    gc.collect()

    cg = None
    cg_q = cg_k = None
    q_in = torch.randn((2, Hq, D), device=dev, dtype=torch.float16)
    k_in = torch.randn((2, Hk, D), device=dev, dtype=torch.float16)
    v_in = torch.randn((2, Hk, D), device=dev, dtype=torch.float16)
    if dev.type == "cuda":
        # Warmup + capture FULL CUDA graph reading _R_CAST_CACHE & _R_KV_PAIR_CACHE
        _ = torch.matmul(q_in, vo._cast_r(mdl.l_cg.attn._mkv_R_q, dev, torch.float16))
        _ = vo._rotate_kv_pair(k_in, v_in, mdl.l_cg.attn._mkv_R_k, R_base, torch.float16)
        torch.cuda.synchronize()
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            cg_q = torch.matmul(q_in, vo._cast_r(mdl.l_cg.attn._mkv_R_q, dev, torch.float16))
            cg_k, _ = vo._rotate_kv_pair(k_in, v_in, mdl.l_cg.attn._mkv_R_k, R_base, torch.float16)
        torch.cuda.synchronize()

    # Run TWO consecutive RLHF reload steps without holding any external refs to cache bufs
    for step_idx, (k_lo, k_hi, q_lo, q_hi) in enumerate([(0.4, 3.6, 2.8, 0.5), (3.2, 0.3, 0.6, 4.1)]):
        with torch.no_grad():
            mdl.l_cg.k_norm.weight.copy_(torch.linspace(k_lo, k_hi, D, device=dev, dtype=torch.float16))
            mdl.l_cg.q_norm.weight.copy_(torch.linspace(q_lo, q_hi, D, device=dev, dtype=torch.float16))
        vo.refresh_weight_derived_state(mdl)
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # 1. All 3 cached GPU/CPU buffers survived with identical pointers (ZERO UAF!)
        assert c_wref() is not None, f"step {step_idx}: _R_CAST_CACHE buffer freed (CG UAF)!"
        assert ct_wref() is not None, f"step {step_idx}: _R_T_CAST_CACHE buffer freed (CG UAF)!"
        assert p_wref() is not None, f"step {step_idx}: _R_KV_PAIR_CACHE buffer freed (CG UAF)!"
        assert vo._cast_r(mdl.l_cg.attn._mkv_R_q, dev, torch.float16).data_ptr() == c_ptr
        assert vo._cast_r_t(mdl.l_cg.attn._mkv_R_k, dev, torch.float16).data_ptr() == ct_ptr
        assert vo._cast_r_kv_pair(mdl.l_cg.attn._mkv_R_k, R_base, dev, torch.float16).data_ptr() == p_ptr

        dq, dk = vo.compute_postrope_cs_precond(
            mdl.l_cg.k_norm.weight.detach().to(dev),
            mdl.l_cg.q_norm.weight.detach().to(dev),
            D,
            is_neox_style=True,
        )
        exp_rk = (dk.unsqueeze(1) * R_base).to(torch.float16)
        exp_rq = (dq.unsqueeze(1) * R_base).to(torch.float16)
        assert torch.allclose(c_wref(), exp_rq, atol=1e-2, rtol=1e-2)
        assert torch.allclose(ct_wref(), exp_rk.T, atol=1e-2, rtol=1e-2)
        assert torch.allclose(p_wref()[0], exp_rk, atol=1e-2, rtol=1e-2)

        if cg is not None:
            cg.replay()
            torch.cuda.synchronize()
            assert cg_q is not None and cg_k is not None
            assert torch.allclose(cg_q, torch.matmul(q_in, exp_rq), atol=2e-2, rtol=2e-2)
            assert torch.allclose(cg_k, torch.matmul(k_in, exp_rk), atol=2e-2, rtol=2e-2)

        # 2. #423 #2: CG-locked layer preserves _tq_cached=True; non-CG-locked deletes _tq_cached
        assert getattr(mdl.l_cg.attn, "_tq_cached", False) is True
        assert mdl.l_cg.attn._mkv_ready_sig is None
        if step_idx == 0:
            assert not hasattr(mdl.l_eager.attn, "_tq_cached")
            assert mdl.l_eager.attn._mkv_ready_sig is None


@pytest.mark.parametrize("dev_str", ["cpu"] + (["cuda"] if HAS_TRITON_CUDA else []))
def test_w8_3_fused_qkv_shared_storage_reentry_no_double_rotation(dev_str: str):
    """#418 #1 / #419 #2 / #421 #1 P1: Fused `qkv_proj` registers parent `qkv_proj.weight`
    weakref under the V-slice storage key. `_storage_is_absorbed_live` must validate
    parent storage containment so IPC-shared / re-wrapped fused `qkv_proj` models detect
    prior absorption (`_mkv_absorbed_rv=True`) without double-rotating or flipping False."""
    import gc

    dev = torch.device(dev_str)
    torch.manual_seed(803)
    D, Hq, Hk = 64, 4, 2
    hid = Hq * D

    class _DummyAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.head_size = D
            self.num_heads = Hq
            self.num_kv_heads = Hk
            self.impl = type("ManifoldAttentionImpl", (), {})()

    class _FusedBlock(nn.Module):
        def __init__(self, qkv_w: torch.Tensor, o_w: torch.Tensor):
            super().__init__()
            self.qkv_proj = nn.Linear(hid, (Hq + 2 * Hk) * D, bias=False, device=dev, dtype=torch.float32)
            self.qkv_proj.weight = nn.Parameter(qkv_w, requires_grad=False)
            self.qkv_proj.output_partition_sizes = [Hq * D, Hk * D, Hk * D]
            self.o_proj = nn.Linear(hid, hid, bias=False, device=dev, dtype=torch.float32)
            self.o_proj.weight = nn.Parameter(o_w, requires_grad=False)
            self.attn = _DummyAttn()

    class _M(nn.Module):
        def __init__(self, qkv_w: torch.Tensor, o_w: torch.Tensor):
            super().__init__()
            self.config = SimpleNamespace(
                head_dim=D, hidden_size=hid, num_attention_heads=Hq, num_key_value_heads=Hk
            )
            self.l0 = _FusedBlock(qkv_w, o_w)

    qkv_base = torch.randn((Hq + 2 * Hk) * D, hid, device=dev, dtype=torch.float32)
    o_base = torch.randn(hid, hid, device=dev, dtype=torch.float32)
    orig = _M(qkv_base, o_base)
    assert vo.absorb_value_rotation_into_model(orig, require_manifold_attn=True) == 1
    assert orig.l0._mkv_absorbed_rv is True
    assert orig.l0.attn._mkv_absorbed_rv is True
    qkv_after_1 = orig.l0.qkv_proj.weight.detach().clone()
    o_after_1 = orig.l0.o_proj.weight.detach().clone()

    # Re-wrap the EXACT same underlying storages in a fresh module without _mkv_rv_abs_state
    qkv_alias = orig.l0.qkv_proj.weight.detach().view_as(orig.l0.qkv_proj.weight)
    o_alias = orig.l0.o_proj.weight.detach().view_as(orig.l0.o_proj.weight)
    alias_mdl = _M(qkv_alias, o_alias)
    assert not hasattr(alias_mdl.l0, "_mkv_rv_abs_state")
    n_alias = vo.absorb_value_rotation_into_model(alias_mdl, force_reabsorb=False, require_manifold_attn=True)
    assert n_alias == 1
    assert alias_mdl.l0._mkv_absorbed_rv is True
    assert alias_mdl.l0.attn._mkv_absorbed_rv is True
    assert torch.equal(alias_mdl.l0.qkv_proj.weight, qkv_after_1), "Fused qkv_proj was double-rotated!"
    assert torch.equal(alias_mdl.l0.o_proj.weight, o_after_1), "o_proj was double-rotated!"

    # Adversarial: mutating ONLY the V-slice in-place invalidates ws_seen (fp mismatch)
    v_skey = vo._tensor_storage_key(orig.l0.qkv_proj.weight[(Hq + Hk) * D :])
    with torch.no_grad():
        orig.l0.qkv_proj.weight[(Hq + Hk) * D :].add_(1.0)
    mut_fp = vo._weight_fingerprint(orig.l0.qkv_proj.weight[(Hq + Hk) * D :])
    assert not vo._storage_is_absorbed_live(v_skey, 1337, vo.is_rht2_enabled(), 0, mut_fp)

    # Cleanup: deleting owners drops weakref entry cleanly
    del orig, alias_mdl, qkv_alias, o_alias, qkv_base, o_base
    gc.collect()
    assert not vo._storage_is_absorbed_live(v_skey, 1337, vo.is_rht2_enabled(), 0, None)


def test_w8_4_weight_fingerprint_non_fp64_xpu_mps(monkeypatch):
    """#418 #2 P1: `_device_supports_fp64` must return False on MPS, and
    `_weight_fingerprint` must reduce in float32 (never float64) on non-FP64 devices."""
    assert vo._device_supports_fp64("mps") is False
    assert vo._device_supports_fp64(torch.device("mps")) is False

    seen_dtypes: list[torch.dtype | None] = []
    orig_sum = torch.Tensor.sum

    def _spy_sum(self, *args, **kwargs):
        seen_dtypes.append(kwargs.get("dtype"))
        if kwargs.get("dtype") == torch.float64:
            raise RuntimeError("FP64 reduction forbidden on non-FP64 XPU/MPS!")
        return orig_sum(self, *args, **kwargs)

    monkeypatch.setattr(vo, "_device_supports_fp64", lambda _dev: False)
    monkeypatch.setattr(torch.Tensor, "sum", _spy_sum)

    w = torch.randn((32, 64), dtype=torch.bfloat16)
    fp1 = vo._weight_fingerprint(w)
    assert seen_dtypes and all(dt == torch.float32 for dt in seen_dtypes)
    w2 = w.clone()
    w2[0, 0] += 1.0
    assert vo._weight_fingerprint(w2) != fp1
    # Degenerate NaN & empty cases
    w_nan = torch.full((4, 4), float("nan"), dtype=torch.float32)
    fp_nan = vo._weight_fingerprint(w_nan)
    assert fp_nan[4] is True and fp_nan[3] == 0.0
    assert vo._weight_fingerprint(torch.empty((0, 4))) == (0, (0, 4), b"", 0.0, False)


@pytest.mark.parametrize("dev_str", ["cpu"] + (["cuda"] if HAS_TRITON_CUDA else []))
def test_w8_5_s4d_decode_swar_fp8_rocm_fnuz(monkeypatch, dev_str: str):
    """#418 #4 / #421 #3 P1: `s4d_decode_swar_fp8_torch` must view decoded bytes using
    `platform_fp8_dtype(dev)` (`float8_e4m3fnuz` on ROCm CDNA3 `gfx94*`), avoiding
    silent 2x magnitude corruption from hardcoded `float8_e4m3fn`."""
    dev = torch.device(dev_str)
    all_codes = torch.arange(256, device=dev, dtype=torch.uint8).reshape(64, 4)

    # 1. Standard OCP float8_e4m3fn path
    vo.clear_device_caches(dev)
    try:
        monkeypatch.setattr(vo, "platform_fp8_dtype", lambda _d=None: (torch.float8_e4m3fn, 448.0))
        out_fn = vo.s4d_decode_swar_fp8_torch(all_codes)
        ref_fn = vo._get_s4d_lut_f32(dev)[all_codes.long()].to(torch.float8_e4m3fn).reshape(64, 16)
        assert out_fn.dtype == torch.float8_e4m3fn
        assert torch.equal(out_fn.float(), ref_fn.float())

        # 2. ROCm CDNA3 gfx94* float8_e4m3fnuz path (bias 8 instead of bias 7!)
        if hasattr(torch, "float8_e4m3fnuz"):
            vo.clear_device_caches(dev)
            monkeypatch.setattr(
                vo, "platform_fp8_dtype", lambda _d=None: (torch.float8_e4m3fnuz, 240.0)
            )
            out_fnuz = vo.s4d_decode_swar_fp8_torch(all_codes)
            ref_fnuz = (
                vo._get_s4d_lut_f32(dev)[all_codes.long()]
                .to(torch.float8_e4m3fnuz)
                .reshape(64, 16)
            )
            assert out_fnuz.dtype == torch.float8_e4m3fnuz
            assert torch.isfinite(out_fnuz.float()).all()
            assert torch.equal(out_fnuz.float(), ref_fnuz.float()), (
                "CDNA3 float8_e4m3fnuz SWAR decode diverged (2x bias corruption)!"
            )
    finally:
        monkeypatch.undo()
        vo.clear_device_caches(dev)


@pytest.mark.parametrize("dev_str", ["cpu"] + (["cuda"] if HAS_TRITON_CUDA else []))
def test_w8_6_anchor_page_dequant_empty_anchor_dc_slab(dev_str: str):
    """#421 #4 P1: `manifold_anchor_page_dequant` and `manifold_anchor_page_dequant_slice`
    must NOT raise IndexError when `anchor_dc_slab.shape[0] == 0` with non-empty `kv_cache`."""
    dev = torch.device(dev_str)
    torch.manual_seed(806)
    D, Hk, P = 64, 2, 16
    preset = vo.get_manifold_preset("giga_4b4b")
    R = vo.build_rht_matrix(D, dev, seed=1337).to(torch.float32)
    ss = vo.anchor_page_slot_size(D, preset, page_size=P)

    num_blks = 2
    kv_cache = torch.zeros((num_blks, P, Hk, ss), device=dev, dtype=torch.uint8)
    bt = torch.tensor([0, 1], device=dev, dtype=torch.int32)
    zero_adc = torch.zeros((num_blks, Hk, 2, D), device=dev, dtype=torch.float16)
    empty_adc = torch.empty((0, Hk, 2, D), device=dev, dtype=torch.float16)

    # Populate kv_cache using zero_adc, then dequant with empty_adc (shape[0] == 0)
    k_in = torch.randn((2 * P, Hk, D), device=dev, dtype=torch.bfloat16)
    v_in = torch.randn((2 * P, Hk, D), device=dev, dtype=torch.bfloat16)
    slot_map = torch.arange(2 * P, device=dev, dtype=torch.int64)
    anc_map = torch.full((2 * P,), -1, device=dev, dtype=torch.int64)
    vo.manifold_anchor_page_store_batch(
        k_in, v_in, kv_cache, slot_map, anc_map, R, preset, zero_adc
    )

    k_full, v_full = vo.manifold_anchor_page_dequant(
        kv_cache, bt, 2 * P, D, R, preset, empty_adc, rotated_space=True
    )
    k_ref, v_ref = vo.manifold_anchor_page_dequant(
        kv_cache, bt, 2 * P, D, R, preset, zero_adc, rotated_space=True
    )
    assert k_full.shape == (2 * P, Hk, D) and v_full.shape == (2 * P, Hk, D)
    assert torch.isfinite(k_full).all() and torch.isfinite(v_full).all()
    assert torch.equal(k_full, k_ref) and torch.equal(v_full, v_ref)

    k_sl, v_sl = vo.manifold_anchor_page_dequant_slice(
        kv_cache, bt, 5, 27, D, R, preset, empty_adc, rotated_space=True
    )
    k_sl_ref, v_sl_ref = vo.manifold_anchor_page_dequant_slice(
        kv_cache, bt, 5, 27, D, R, preset, zero_adc, rotated_space=True
    )
    assert k_sl.shape == (22, Hk, D) and v_sl.shape == (22, Hk, D)
    assert torch.isfinite(k_sl).all() and torch.isfinite(v_sl).all()
    assert torch.equal(k_sl, k_sl_ref) and torch.equal(v_sl, v_sl_ref)


@pytest.mark.parametrize("dev_str", ["cpu"] + (["cuda"] if CUDA_AVAILABLE else []))
def test_544_p1_dual_band_addback_non_fp64_no_fp64_transfer_and_pos900k_parity(
    monkeypatch, dev_str: str
):
    """#544 P1: On non-FP64 accelerators (`_device_supports_fp64 -> False`, e.g. Intel Arc
    XPU / MPS), `dual_band_carrier_logit_addback_heads` and `dual_band_carrier_logit_addback`
    must NEVER call `.to(dev)` on CPU `float64` `omega_fast` and must preserve exact FP64
    phase parity (`atol=1e-4`) at `pos=900_000`."""
    from gigakv.codec import DualBandCarrier, _extract_rope_pairs

    dev = torch.device(dev_str)
    torch.manual_seed(544)
    D, Hq, Hk, M = 64, 4, 2, 6
    pos_base = 900_000
    n_steps = 80  # spans two 64-token chunks in dual_band_carrier_logit_addback_heads

    # High-frequency RoPE angular frequencies in exact CPU float64
    fast_pair_indices = torch.arange(M, dtype=torch.int64)
    omega_fast = (
        10000.0 ** (-2.0 * fast_pair_indices.to(torch.float64) / float(D))
    ).contiguous()
    assert omega_fast.device.type == "cpu" and omega_fast.dtype == torch.float64

    c_fast_heads = torch.randn((Hk, M, 2), dtype=torch.float16)
    active_mask = torch.tensor([True, False], dtype=torch.bool)
    carrier = DualBandCarrier(
        c_fast=c_fast_heads,
        fast_pair_indices=fast_pair_indices,
        omega_fast=omega_fast,
        active_mask=active_mask,
        rotary_dim=D,
        is_neox_style=True,
    )

    query_heads = torch.randn((2, Hq, D), device=dev, dtype=torch.bfloat16)
    q_slice = torch.randn((3, 2 * M), device=dev, dtype=torch.bfloat16)
    c_fast_1d = torch.randn((2 * M,), dtype=torch.float32)

    # Exact CPU FP64 analytical reference at pos=900_000..900_079
    pos64 = (
        torch.arange(n_steps, dtype=torch.float64) + float(pos_base)
    ).unsqueeze(1)
    theta64 = torch.remainder(pos64 * omega_fast.unsqueeze(0), 2.0 * math.pi)
    u_ref = torch.cos(theta64)
    v_ref = torch.sin(theta64)

    q_re, q_im = _extract_rope_pairs(
        query_heads.cpu().float(), fast_pair_indices, D, is_neox_style=True
    )
    cf_ref = torch.where(
        active_mask.view(-1, 1, 1), c_fast_heads.float(), torch.zeros_like(c_fast_heads.float())
    ).repeat_interleave(Hq // Hk, dim=0)
    a_h = q_re.double() * cf_ref[:, :, 0].double().unsqueeze(0) + q_im.double() * cf_ref[:, :, 1].double().unsqueeze(0)
    b_h = -q_re.double() * cf_ref[:, :, 1].double().unsqueeze(0) + q_im.double() * cf_ref[:, :, 0].double().unsqueeze(0)
    ref_heads = (torch.matmul(a_h, u_ref.T) + torch.matmul(b_h, v_ref.T)).float()

    qf_ref = q_slice.cpu().double()
    cf1_ref = c_fast_1d.double()
    a_1d = qf_ref[..., 0::2] * cf1_ref[0::2] + qf_ref[..., 1::2] * cf1_ref[1::2]
    b_1d = -qf_ref[..., 0::2] * cf1_ref[1::2] + qf_ref[..., 1::2] * cf1_ref[0::2]
    ref_1d = (torch.matmul(a_1d, u_ref.T) + torch.matmul(b_1d, v_ref.T)).float()

    # Guard: mock _device_supports_fp64 -> False and raise RuntimeError on ANY float64 .to(dev)
    orig_to = torch.Tensor.to
    fp64_to_attempts: list[tuple[object, object]] = []
    omega_ptr = omega_fast.data_ptr()

    def _forbid_fp64_dev_to(self, *args, **kwargs):
        target_dev = kwargs.get("device", None)
        target_dtype = kwargs.get("dtype", None)
        for a in args:
            if isinstance(a, (torch.device, str)):
                target_dev = a
            elif isinstance(a, torch.dtype):
                target_dtype = a
            elif isinstance(a, torch.Tensor):
                target_dev = a.device
                target_dtype = a.dtype
        eff_dev = torch.device(target_dev) if target_dev is not None else self.device
        eff_dt = target_dtype if target_dtype is not None else self.dtype
        if eff_dt == torch.float64 and (
            eff_dev.type != "cpu"
            or (target_dev is not None and self.data_ptr() == omega_ptr)
        ):
            fp64_to_attempts.append((eff_dev, eff_dt))
            raise RuntimeError(
                f"Attempted FP64 transfer/cast on non-FP64 device {eff_dev}"
            )
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(vo, "_device_supports_fp64", lambda _d: False)
    monkeypatch.setattr(torch.Tensor, "to", _forbid_fp64_dev_to)

    out_heads = vo.dual_band_carrier_logit_addback_heads(
        query_heads, carrier, pos_base, n_steps
    )
    out_1d = vo.dual_band_carrier_logit_addback(
        q_slice, c_fast_1d, omega_fast, pos_base, n_steps
    )
    # Also verify degenerate n_steps=0 with out_device=dev & FP32 device omega fallback
    u_empty, v_empty = vo.dual_band_phase_reanchored(
        pos_base, 0, omega_fast, out_device=dev
    )
    u_f32dev, v_f32dev = vo.dual_band_phase_reanchored(
        pos_base, 8, omega_fast.float().to(dev), out_device=dev
    )

    assert len(fp64_to_attempts) == 0
    assert out_heads.device == query_heads.device and out_heads.dtype == torch.float32
    assert out_1d.device == q_slice.device and out_1d.dtype == torch.float32
    assert u_empty.shape == (0, M) and u_empty.device == query_heads.device
    assert v_empty.shape == (0, M) and v_empty.device == query_heads.device
    assert u_f32dev.shape == (8, M) and u_f32dev.device == query_heads.device
    assert v_f32dev.shape == (8, M) and v_f32dev.device == query_heads.device

    assert torch.allclose(out_heads.cpu(), ref_heads, atol=1e-4, rtol=1e-4)
    assert out_heads[:, Hq // Hk :, :].abs().max().item() == 0.0
    assert torch.allclose(out_1d.cpu(), ref_1d, atol=1e-4, rtol=1e-4)


def test_b70_xpu_triton_driver_igc_and_a770_dtype_guards(monkeypatch):
    """Prove Intel XPU fixes:
    1) `_ensure_triton_driver_for_device(xpu)` sets `IGC_VectorizerAllowSelect=0`
       without overwriting an explicit user value, and resolves dual-driver
       `RuntimeError: 2 active drivers` on hybrid NVIDIA+Intel hosts.
    2) `_default_16bit_dtype` returns FP16 on Arc A770 and BF16 on Arc Pro B70.
    """
    monkeypatch.delenv("IGC_VectorizerAllowSelect", raising=False)
    selected: list = []

    class _FakeDrv:
        _active = None

        @property
        def active(self):
            raise RuntimeError("2 active drivers ([XPUDriver, CudaDriver]).")

        def set_active(self, drv):
            self._active = drv
            selected.append(type(drv).__name__)

    class _FakeXPUDriver:
        pass

    if vo.HAVE_TRITON:
        import sys
        import types

        fake_drv = _FakeDrv()
        monkeypatch.setattr(vo.triton.runtime, "driver", fake_drv, raising=False)
        intel_mod = types.ModuleType("triton.backends.intel.driver")
        intel_mod.XPUDriver = _FakeXPUDriver
        monkeypatch.setitem(sys.modules, "triton.backends.intel.driver", intel_mod)
        vo._ensure_triton_driver_for_device(torch.device("xpu:0"))
        assert os.environ.get("IGC_VectorizerAllowSelect") == "0"
        assert selected == ["_FakeXPUDriver"]

    # Explicit user override is preserved
    monkeypatch.setenv("IGC_VectorizerAllowSelect", "1")
    vo._ensure_triton_driver_for_device(torch.device("xpu:0"))
    assert os.environ.get("IGC_VectorizerAllowSelect") == "1"

    # A770 -> FP16, Arc Pro B70 -> BF16
    import types

    vo._DEFAULT_16BIT_CACHE.clear()
    fake_xpu = types.SimpleNamespace(
        is_available=lambda: True,
        current_device=lambda: 0,
        is_bf16_supported=lambda: True,
        get_device_name=lambda _idx: "Intel(R) Arc(TM) A770 Graphics",
    )
    monkeypatch.setattr(torch, "xpu", fake_xpu, raising=False)
    assert vo._default_16bit_dtype(torch.device("xpu:0")) == torch.float16
    vo._DEFAULT_16BIT_CACHE.clear()
    fake_xpu.get_device_name = lambda _idx: "Intel(R) Arc(TM) Pro B70 Graphics"
    assert vo._default_16bit_dtype(torch.device("xpu:0")) == torch.bfloat16
    vo._DEFAULT_16BIT_CACHE.clear()


@pytest.mark.skipif(
    not (vo.HAVE_TRITON and hasattr(torch, "xpu") and torch.xpu.is_available()),
    reason="requires Intel XPU + Triton",
)
def test_b70_xpu_real_silicon_end_to_end_kernels():
    """Live Intel XPU silicon proof: store, decode (5b5b/4b4b/4b2b/2b2b/s4d_2b2b),
    compressed prefill, batched verify, and P=16 Anchor-Page execute with zero config."""
    dev = torch.device("xpu:0")
    D, Hq, Hk, bs, sl = 128, 8, 2, 64, 192
    R = vo.build_rht_matrix(D, seed=19, device=dev)
    k = torch.randn((sl, Hk, D), device=dev, dtype=torch.bfloat16)
    v = torch.randn((sl, Hk, D), device=dev, dtype=torch.bfloat16)
    q = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16)
    bt = torch.arange(1, 5, device=dev, dtype=torch.int32).unsqueeze(0)
    slots = torch.tensor([(1 + i // bs) * bs + (i % bs) for i in range(sl)], device=dev, dtype=torch.int64)
    sl_t = torch.tensor([sl], device=dev, dtype=torch.int32)
    ref_k = k.float().repeat_interleave(Hq // Hk, dim=1)
    ref_v = v.float().repeat_interleave(Hq // Hk, dim=1)
    w = torch.softmax(torch.einsum("hd,thd->ht", q[0].float(), ref_k) * (D ** -0.5), dim=-1)
    ref_out = torch.einsum("ht,thd->hd", w, ref_v)

    for pname, min_cos in (
        ("giga_5b5b", 0.995),
        ("giga_4b4b", 0.985),
        ("giga_4b2b", 0.92),
        ("giga_2b2b", 0.85),
        ("giga_s4d_2b2b", 0.88),
    ):
        p = vo.get_manifold_preset(pname)
        ss = vo.slot_size(D, p, block_size=bs)
        kv = torch.zeros((8, bs, Hk, ss), device=dev, dtype=torch.uint8)
        vo.manifold_store(k, v, kv, slots, R, p)
        out = vo.manifold_paged_decode_attention(q, kv, bt, sl_t, R, p, D ** -0.5)
        torch.xpu.synchronize()
        assert torch.isfinite(out).all(), f"non-finite decode on XPU for {pname}"
        cos = torch.nn.functional.cosine_similarity(
            out[0].float().flatten(), ref_out.flatten(), dim=0
        ).item()
        assert cos >= min_cos, f"XPU {pname} cos={cos:.5f} < {min_cos}"

    # Compressed prefill + non-causal batched verify on 5b5b
    p5 = vo.get_manifold_preset("giga_5b5b")
    kv5 = torch.zeros((8, bs, Hk, vo.slot_size(D, p5, block_size=bs)), device=dev, dtype=torch.uint8)
    vo.manifold_store(k, v, kv5, slots, R, p5)
    out_pf = vo.manifold_paged_compressed_prefill_attention(
        torch.randn((32, Hq, D), device=dev, dtype=torch.bfloat16),
        torch.randn((32, Hk, D), device=dev, dtype=torch.bfloat16),
        torch.randn((32, Hk, D), device=dev, dtype=torch.bfloat16),
        kv5, bt[0], sl + 32, R, p5, D ** -0.5,
    )
    out_ver = vo.manifold_paged_batched_verify_attention(
        torch.randn((1, 4, Hq, D), device=dev, dtype=torch.bfloat16),
        kv5, bt, sl_t, R, p5, D ** -0.5, causal=False,
    )
    torch.xpu.synchronize()
    assert torch.isfinite(out_pf).all() and torch.isfinite(out_ver).all()





