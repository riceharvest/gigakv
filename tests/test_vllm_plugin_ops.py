"""Adversarial unit tests for manifold_kv.vllm_ops, codec, kernels, and kernels_hopper.

Covers:
1. Intra-CTA register-mu & token-63 flush parity (no cross-warp global RAW race) across
   D in {64, 128, 256, 512} and all 4 presets.
2. Uninitialized 0xFF VRAM `0.0 * NaN` and PTX `clamp(NaN) -> 65504.0` guards across
   decode, unpack, dequant, fused-store DC, tail-flush DC, pack_scale_gate_u16, codec,
   portable Triton kernels, and Hopper FP8-MMA kernels.
3. Bounds guards on blk0 (blk_to_sink), t_phys (tail_kv_buf / kv_cache), phys_blk,
   and compute_bp_tail_layout overflow (> MAX_BP_TAIL_BLOCKS -> (0, 0)).
4. Global GPU cache isolation during CUDA graph capture + _R_CAST_CACHE stability
   with >128 live layer matrices (64+ layer models).
5. PyTorch decode & verify fallbacks (tail_kv_buf, sinks, unmapped blk0, D < 64).
6. FP16 unpack (sm_75 Turing) and kv_len == 0 guard.
7. QK-norm in-place probe safety, Gemma4 scale_shift=1.0, and model.rotary_emb fallback.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from manifold_kv import codec, kernels, kernels_hopper
from manifold_kv.layout import PRESETS
from manifold_kv.vllm_ops import (
    MANIFOLD_PRESETS,
    NUM_EXACT_SINKS,
    _R_CAST_CACHE,
    _cast_r,
    attach_manifold_qk_norm_weights,
    bp_tail_write_slice,
    build_rht_matrix,
    compute_bp_tail_layout,
    compute_postrope_cs_precond,
    dc_subblock_size,
    get_manifold_preset,
    manifold_dequant_kv,
    manifold_paged_decode_attention,
    manifold_paged_verify_attention,
    manifold_store,
    manifold_tail_update_and_flush,
    manifold_unpack_paged_to_bf16,
    pack_scale_gate_u16,
    prewarm_manifold_device_caches,
    slot_size,
    unpack_scale_gate_u16,
)


def _device() -> torch.device:
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def test_pack_scale_gate_and_codec_nan_guards():
    """pack_scale_gate_u16, codec.pack_scale_with_gate, compute_dc_mean, dequant_torch."""
    sc = torch.tensor([float("nan"), float("inf"), float("-inf"), -1e6, 2.5])
    g = torch.tensor([0, 1, 0, 1, 1], dtype=torch.uint8)
    for pack_fn, unpack_fn in (
        (pack_scale_gate_u16, unpack_scale_gate_u16),
        (codec.pack_scale_with_gate, codec.unpack_scale_with_gate),
        (kernels.pack_scale_gate_torch, kernels.unpack_scale_gate_torch),
    ):
        u16 = pack_fn(sc, g)
        sc_out, g_out = unpack_fn(u16)
        assert torch.isfinite(sc_out).all()
        assert sc_out[0].item() == 0.0
        assert sc_out[1].item() == pytest.approx(65504.0, rel=1e-3)
        assert sc_out[2].item() == pytest.approx(65504.0, rel=1e-3)
        assert torch.equal(g_out.long(), g.long())

    # codec.compute_dc_mean with NaN in masked sink slots must not poison mu
    x = torch.randn((64, 2, 64))
    x[:4] = float("nan")
    sink_mask = torch.zeros(64, dtype=torch.bool)
    sink_mask[:4] = True
    mu = codec.dc_subblock_mean(x, sink_mask=sink_mask)
    assert torch.isfinite(mu).all()
    assert torch.allclose(mu.float(), x[4:].mean(dim=0), atol=2e-2)

    # codec.dequant_torch with NaN mu when gate == 0 must stay finite
    codes = torch.zeros((4, 2, 64), dtype=torch.long)
    scales = torch.ones((4, 2))
    mu_nan = torch.full((2, 64), float("nan"), dtype=torch.float16)
    gates_zero = torch.zeros((4, 2), dtype=torch.uint8)
    dq = codec.dequant_torch(codes, scales, bits=2, mu=mu_nan, gates=gates_zero)
    assert torch.isfinite(dq).all()


def test_compute_bp_tail_layout_overflow_returns_zero():
    """compute_bp_tail_layout must return (0, 0) instead of truncating > MAX_BP_TAIL_BLOCKS."""
    # block_size=64, slot_bytes=4, head_dim=512 -> toks_per_blk = 256 // 2048 = 0
    assert compute_bp_tail_layout(64, 4, 512) == (0, 0)
    # block_size=64, slot_bytes=64, head_dim=512 -> toks_per_blk = 4096 // 2048 = 2 -> k_tail = 32 > 8
    assert compute_bp_tail_layout(64, 64, 512) == (0, 0)


def test_qk_norm_inplace_probe_gemma4_scale_shift_and_model_rotary_fallback():
    """K7 + Gemma4 scale_shift: in-place norm must not corrupt probe, scale_shift=1.0 detected."""
    D = 64

    class _InPlaceUnitNorm(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(D))
            self.scale_shift = 1.0
            self.variance_epsilon = 1e-6

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
            x.mul_(rms * (self.scale_shift + self.weight.float()))
            return x

    class _Model(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.rotary_emb = SimpleNamespace(rotary_dim=32, is_neox_style=False)
            self.layer = torch.nn.Module()
            self.layer.attn = torch.nn.Module()
            self.layer.attn.head_size = D
            self.layer.k_norm = _InPlaceUnitNorm()
            self.layer.q_norm = _InPlaceUnitNorm()
            with torch.no_grad():
                self.layer.q_norm.weight.fill_(1.0)

    m = _Model()
    assert attach_manifold_qk_norm_weights(m) == 1
    kw, qw, rot_dim = m.layer.attn._mkv_qk_norm
    assert rot_dim == 32
    assert m.layer.attn._mkv_qk_norm_neox is False
    assert torch.allclose(kw, torch.ones(D), atol=1e-5)
    assert torch.allclose(qw, torch.full((D,), 2.0), atol=1e-5)
    dq, dkinv = compute_postrope_cs_precond(kw.reshape(1, D), qw.reshape(D, 1), rot_dim, is_neox_style=False)
    assert torch.allclose(dq * dkinv, torch.ones(D), atol=1e-5)


@pytest.mark.parametrize("preset_name", list(MANIFOLD_PRESETS))
@pytest.mark.parametrize("head_dim", [64, 128, 256, 512])
def test_0xff_vram_nan_and_tail_flush_register_mu_parity(preset_name: str, head_dim: int):
    """K1 + K2: 0xFF VRAM partial subblock + 64-tok tail flush with NaN in sink slots 0..3."""
    dev = _device()
    torch.manual_seed(123)
    preset = get_manifold_preset(preset_name)
    Hk, Hq, block_size = 2, 4, 64
    ss = slot_size(head_dim, preset, block_size=block_size)
    R = build_rht_matrix(head_dim, dev)

    # 1. Poisoned 0xFF kv_cache + partial subblock (17 tokens) -> dequant, unpack (bf16 & fp16), decode all finite
    kv_cache = torch.full((4, block_size, Hk, ss), 0xFF, device=dev, dtype=torch.uint8)
    k_part = torch.randn((17, Hk, head_dim), device=dev, dtype=torch.bfloat16)
    v_part = torch.randn((17, Hk, head_dim), device=dev, dtype=torch.bfloat16)
    slots_part = torch.arange(64, 64 + 17, device=dev, dtype=torch.int64)
    manifold_store(k_part, v_part, kv_cache, slots_part, R, preset)

    bt = torch.tensor([[1, 2]], device=dev, dtype=torch.int32)
    sl = torch.tensor([17], device=dev, dtype=torch.int32)
    ks, vs = manifold_dequant_kv(kv_cache, bt, sl, head_dim, R, preset)
    assert torch.isfinite(ks[0]).all() and torch.isfinite(vs[0]).all()

    if dev.type == "cuda":
        # Check FP16 unpack output dtype (sm_75 Turing) + kv_len == 0 guard
        k_fp16 = torch.empty((17, Hk, head_dim), device=dev, dtype=torch.float16)
        v_fp16 = torch.empty_like(k_fp16)
        manifold_unpack_paged_to_bf16(kv_cache, bt[0], 17, head_dim, preset, k_fp16, v_fp16)
        assert torch.isfinite(k_fp16).all() and torch.isfinite(v_fp16).all()
        manifold_unpack_paged_to_bf16(kv_cache, bt[0], 0, head_dim, preset, k_fp16, v_fp16)

    q = torch.randn((1, Hq, head_dim), device=dev, dtype=torch.bfloat16)
    out = manifold_paged_decode_attention(
        q, kv_cache, bt, sl, R, preset, 1.0 / math.sqrt(head_dim)
    )
    assert torch.isfinite(out).all()

    # 2. Local tail_kv_buf filled with 0xFF (NaN in slots 0..3) + 60 append steps -> token 63 online DC flush
    if dev.type == "cuda":
        tail_kv_buf = torch.full(
            (4, 64 * 2 * Hk * head_dim), float("nan"), device=dev, dtype=torch.bfloat16
        )
        tbt = torch.tensor([[1, 0]], device=dev, dtype=torch.int32)
        k_seq = torch.randn((64, Hk, head_dim), device=dev, dtype=torch.bfloat16) + 1.5
        v_seq = torch.randn((64, Hk, head_dim), device=dev, dtype=torch.bfloat16) - 1.0
        # Leave tail slots 0..3 as NaN (simulating exact-sink-only sub0); write tokens 4..62 then append token 63
        k_rot_mid = torch.matmul(k_seq[4:63].float(), R).to(torch.bfloat16)
        v_rot_mid = torch.matmul(v_seq[4:63].float(), R).to(torch.bfloat16)
        bp_tail_write_slice(
            kv_cache, tbt[0, :1], 4, k_rot_mid, v_rot_mid, 64, tail_kv_buf=tail_kv_buf
        )
        kv_flush = torch.full((4, block_size, Hk, ss), 0xFF, device=dev, dtype=torch.uint8)
        manifold_tail_update_and_flush(
            key=k_seq[63:64],
            value=v_seq[63:64],
            kv_cache=kv_flush,
            block_table=bt,
            seq_lens=torch.tensor([64], device=dev, dtype=torch.int32),
            R_v=R,
            R_k=R,
            preset=preset,
            tail_blk_table=tbt,
            tail_kv_buf=tail_kv_buf,
        )
        ks_f, vs_f = manifold_dequant_kv(
            kv_flush, bt, torch.tensor([64], device=dev, dtype=torch.int32), head_dim, R, preset
        )
        assert torch.isfinite(ks_f[0][4:]).all() and torch.isfinite(vs_f[0][4:]).all()
        # Token 63 (in-register during flush) must reconstruct accurately
        rel_k63 = (ks_f[0][63].float() - k_seq[63].float()).norm() / k_seq[63].float().norm()
        assert rel_k63.item() < (0.65 if preset.k_bits == 2 else 0.20)


def test_oob_blk0_t_phys_and_pytorch_fallback_with_tail_kv_buf():
    """K3 + K5: OOB blk0 / t_phys bounds guards and PyTorch decode/verify fallback with tail_kv_buf."""
    dev = _device()
    preset = get_manifold_preset("manifold_4b4b")
    Hk, Hq, D, block_size = 2, 4, 64, 64
    ss = slot_size(D, preset, block_size=block_size)
    kv_cache = torch.zeros((4, block_size, Hk, ss), device=dev, dtype=torch.uint8)
    R = build_rht_matrix(D, dev)
    tail_kv_buf = torch.zeros((3, 64 * 2 * Hk * D), device=dev, dtype=torch.bfloat16)

    # OOB blk0 = -1 and blk0 = 999 against short blk_to_sink must not crash
    b2s = torch.full((2,), -1, device=dev, dtype=torch.int32)
    sk = torch.zeros((2, NUM_EXACT_SINKS, Hk, D), device=dev, dtype=torch.bfloat16)
    sv = torch.zeros_like(sk)
    bt_oob = torch.tensor([[-1, 1], [999, 1]], device=dev, dtype=torch.int32)
    sl_oob = torch.tensor([10, 10], device=dev, dtype=torch.int32)
    # OOB t_phys = 99 against tail_kv_buf.shape[0] = 3
    tbt_oob = torch.tensor([[99, 0], [1, 0]], device=dev, dtype=torch.int32)
    q = torch.randn((2, Hq, D), device=dev, dtype=torch.bfloat16)
    out = manifold_paged_decode_attention(
        q,
        kv_cache,
        bt_oob,
        sl_oob,
        R,
        preset,
        1.0 / math.sqrt(D),
        exact_sink_k=sk,
        exact_sink_v=sv,
        blk_to_sink=b2s,
        tail_blk_table=tbt_oob,
        tail_kv_buf=tail_kv_buf,
    )
    assert torch.isfinite(out).all()

    # PyTorch CPU decode + verify fallback with tail_kv_buf & unmapped blk0 (must NOT skip 0..3!)
    kv_cpu = torch.zeros((4, block_size, Hk, ss), dtype=torch.uint8)
    R_cpu = build_rht_matrix(D, "cpu")
    tail_cpu = torch.zeros((3, 64 * 2 * Hk * D), dtype=torch.bfloat16)
    k_raw = torch.randn((10, Hk, D), dtype=torch.bfloat16)
    v_raw = torch.randn((10, Hk, D), dtype=torch.bfloat16)
    bp_tail_write_slice(
        kv_cpu,
        torch.tensor([1], dtype=torch.int32),
        0,
        torch.matmul(k_raw.float(), R_cpu).to(torch.bfloat16),
        torch.matmul(v_raw.float(), R_cpu).to(torch.bfloat16),
        64,
        tail_kv_buf=tail_cpu,
    )
    bt_cpu = torch.tensor([[1]], dtype=torch.int32)
    sl_cpu = torch.tensor([10], dtype=torch.int32)
    tbt_cpu = torch.tensor([[1, 0]], dtype=torch.int32)
    b2s_cpu = torch.full((4,), -1, dtype=torch.int32)
    sk_cpu = torch.zeros((2, NUM_EXACT_SINKS, Hk, D), dtype=torch.bfloat16)
    sv_cpu = torch.zeros_like(sk_cpu)
    q_cpu = torch.randn((1, Hq, D), dtype=torch.bfloat16)
    out_dec = manifold_paged_decode_attention(
        q_cpu,
        kv_cpu,
        bt_cpu,
        sl_cpu,
        R_cpu,
        preset,
        1.0 / math.sqrt(D),
        exact_sink_k=sk_cpu,
        exact_sink_v=sv_cpu,
        blk_to_sink=b2s_cpu,
        tail_blk_table=tbt_cpu,
        tail_kv_buf=tail_cpu,
    )
    out_ver = manifold_paged_verify_attention(
        q_cpu[0:1].expand(3, Hq, D),
        kv_cpu,
        bt_cpu[0],
        10,
        R_cpu,
        preset,
        1.0 / math.sqrt(D),
        exact_sink_k=sk_cpu,
        exact_sink_v=sv_cpu,
        blk_to_sink=b2s_cpu,
        tail_blk_table=tbt_cpu,
        tail_kv_buf=tail_cpu,
    )
    assert torch.isfinite(out_dec).all() and out_dec.abs().sum().item() > 0
    assert torch.isfinite(out_ver).all() and out_ver.abs().sum().item() > 0


def test_r_cast_cache_retains_live_entries_for_64plus_layers():
    """B6: >128 live rotation matrices must NOT trigger _R_CAST_CACHE.clear()."""
    dev = _device()
    mats = [torch.eye(64, device=dev, dtype=torch.float32) for _ in range(140)]
    ptrs = [_cast_r(m, dev, torch.bfloat16).data_ptr() for m in mats]
    # Re-querying matrix 0 must return the exact same cached GPU pointer
    assert _cast_r(mats[0], dev, torch.bfloat16).data_ptr() == ptrs[0]
    assert len(_R_CAST_CACHE) >= 140
    prewarm_manifold_device_caches(dev, get_manifold_preset("manifold_s4d_2b2b"), mats[0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_portable_kernel_0xff_nan_partial_block_and_empty_batch():
    """#11 item 1: kernels.decode_manifold_v2 with 0xFF uninit VRAM partial subblock & B=0."""
    dev = torch.device("cuda")
    cfg = PRESETS["manifold_4b2b"]
    spec = kernels.RecordSpec.from_config(cfg)
    assert kernels._crosscheck_layout(spec) is None
    kv_sub = torch.full((2, 1, 2, spec.record_bytes), 0xFF, device=dev, dtype=torch.uint8)
    # Zero gates & valid scales for tokens 0..9 in block 0, leave 10..63 as 0xFF (NaN!)
    off = kernels.record_layout(spec)
    ksc = kv_sub[0, 0, :, off["k_sc"][0] : off["k_sc"][1]].view(torch.uint16)
    vsc = kv_sub[0, 0, :, off["v_sc"][0] : off["v_sc"][1]].view(torch.uint16)
    ksc[:, :10] = kernels.pack_scale_gate_torch(
        torch.ones((2, 10), device=dev), torch.zeros((2, 10), device=dev, dtype=torch.uint8)
    )
    vsc[:, :10] = kernels.pack_scale_gate_torch(
        torch.ones((2, 10), device=dev), torch.zeros((2, 10), device=dev, dtype=torch.uint8)
    )
    q = torch.randn((1, 4, spec.head_dim), device=dev, dtype=torch.float32)
    bt = torch.tensor([[0]], device=dev, dtype=torch.int32)
    sl = torch.tensor([10], device=dev, dtype=torch.int32)
    out_gpu = kernels.decode_manifold_v2(q, kv_sub, bt, sl, spec=spec)
    out_cpu = kernels.decode_manifold_v2(q, kv_sub, bt, sl, spec=spec, force_torch=True)
    assert torch.isfinite(out_gpu).all()
    assert torch.isfinite(out_cpu).all()
    # B == 0 must not crash
    out_empty = kernels.decode_manifold_v2(q[:0], kv_sub, bt[:0], sl[:0], spec=spec)
    assert out_empty.shape == (0, 4, spec.head_dim)
    assert kernels_hopper._choose_splits(0, 2, 64, device=dev) == 1


def test_vllm_backend_local_tail_skip_layers_chunked_sinks_and_evicted_overlay(monkeypatch):
    """Backend adversarial tests (runs when real vLLM is installed in the test venv):
    B1 (no 256 clamp + active-batch LRU protection), B2 (8-slot CPU ring),
    B3 (prev_blks non-pollution + padded seq_len=0 masking), B4 (customize_spec skip layers),
    B5 (_mkv_blk_to_sink >= 262144 + warmup reset), B7 (_bp_tail_blk_table zeroed),
    B8 (chunk 1 < 4 exact sinks), #15 (_overlay_bp_tail c0=0 when sink evicted).
    """
    pytest.importorskip("vllm.v1.attention.backends.turboquant_attn")
    from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode

    from manifold_kv.vllm_attn_backend import (
        Manifold2B2BBackend,
        ManifoldAttentionImpl,
        ManifoldAttentionMetadataBuilder,
        ManifoldMetadata,
    )

    dev = _device()

    # B4: customize_spec must leave BF16 / skip-layer spec untouched
    bf16_spec = AttentionSpec(
        block_size=64,
        num_kv_heads=4,
        head_size=128,
        dtype=torch.bfloat16,
    )
    out_bf16 = Manifold2B2BBackend.customize_spec(bf16_spec)
    assert out_bf16.state_content_bytes is None
    assert out_bf16.dtype == torch.bfloat16

    u8_spec = AttentionSpec(
        block_size=64,
        num_kv_heads=4,
        head_size=128,
        dtype=torch.uint8,
        kv_quant_mode=KVQuantMode.CUSTOM,
    )
    out_u8 = Manifold2B2BBackend.customize_spec(u8_spec)
    assert out_u8.state_content_bytes == slot_size(128, "manifold_2b2b", block_size=64)

    # B1: VLLM_MANIFOLD_LOCAL_TAIL_SLOTS=300 must allocate 301 rows (no 256 clamp!)
    monkeypatch.setenv("VLLM_MANIFOLD_LOCAL_TAIL_SLOTS", "300")
    vllm_cfg = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=64, enable_chunked_prefill=False),
        cache_config=SimpleNamespace(enable_prefix_caching=False, block_size=64),
        model_config=SimpleNamespace(max_model_len=4096),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=512, cudagraph_capture_sizes=[512]),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        speculative_config=None,
    )
    kv_spec = SimpleNamespace(block_size=64, num_kv_heads=2, head_size=64, extra_blocks_per_req=0)
    builder = ManifoldAttentionMetadataBuilder(kv_spec, ["l0"], vllm_cfg, dev)
    assert builder._local_tail_cap == 300
    assert len(builder._local_tail_cpu_ring) == 8
    assert builder._bp_tail_blk_table.shape[0] >= 512

    impl = ManifoldAttentionImpl(4, 64, 1.0 / 8.0, 2, kv_cache_dtype="manifold_2b2b")
    layer = torch.nn.Module()
    impl._ensure_on_device(
        layer, dev, tail_slots=builder._tail_slots, num_blocks=16, use_local_tail=True, local_tail_cap=300
    )
    assert layer._mkv_local_tail_kv.shape[0] == 301
    assert layer._mkv_blk_to_sink.shape[0] == 16

    # B1 active-batch protection: tiny cap=2 with 3 active blocks must NOT evict active blocks
    monkeypatch.setenv("VLLM_MANIFOLD_LOCAL_TAIL_SLOTS", "2")
    builder_tiny = ManifoldAttentionMetadataBuilder(kv_spec, ["l0"], vllm_cfg, dev)
    protected = {10, 20, 30}
    s1 = builder_tiny._alloc_local_tail_slot(10, protected=protected)
    s2 = builder_tiny._alloc_local_tail_slot(20, protected=protected)
    s3 = builder_tiny._alloc_local_tail_slot(30, protected=protected)
    assert s1 > 0 and s2 > 0 and s1 != s2 and s3 == 0
    assert 10 in builder_tiny._local_tail_lru and 20 in builder_tiny._local_tail_lru

    # B3: prev_blks must only allocate for continuation reqs & padded seq_len==0 must map to 0
    monkeypatch.setenv("VLLM_MANIFOLD_LOCAL_TAIL_SLOTS", "32")
    builder_b3 = ManifoldAttentionMetadataBuilder(kv_spec, ["l0"], vllm_cfg, dev)
    cam = SimpleNamespace(
        seq_lens=torch.tensor([10, 70, 0], device=dev, dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([10, 70, 0], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 10, 15, 15], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 10, 15, 15], dtype=torch.int32),
        slot_mapping=torch.arange(15, device=dev, dtype=torch.int64),
        block_table_tensor=torch.tensor([[1, 2], [3, 4], [9, 8]], device=dev, dtype=torch.int32),
        num_actual_tokens=15,
        max_query_len=10,
        max_seq_len=70,
        num_reqs=3,
    )
    meta = builder_b3.build(0, cam)
    tbt_cpu = meta.tail_blk_table.cpu()
    # Req 0 is first-chunk prefill (cached=0) -> col1 == 0
    assert tbt_cpu[0, 0].item() > 0 and tbt_cpu[0, 1].item() == 0
    # Req 1 is continuation (cached=65 -> 65 & 63 == 1 != 0) -> col0 (blk 4) & col1 (blk 4)
    assert tbt_cpu[1, 0].item() > 0 and tbt_cpu[1, 1].item() > 0
    # Req 2 is padded (seq_len=0) -> both cols == 0, stale blk 9 not in LRU
    assert tbt_cpu[2, 0].item() == 0 and tbt_cpu[2, 1].item() == 0
    assert 9 not in builder_b3._local_tail_lru

    # B8: chunked prefill with chunk 1 (2 tokens < 4) then chunk 2 (4 tokens) populates all 4 exact sinks
    ss = slot_size(64, "manifold_2b2b", block_size=64)
    kv_cache = torch.zeros((8, 64, 2, ss), device=dev, dtype=torch.uint8)
    k_all = torch.randn((6, 2, 64), device=dev, dtype=torch.bfloat16)
    v_all = torch.randn((6, 2, 64), device=dev, dtype=torch.bfloat16)
    impl._save_exact_sinks_batch(layer, [(0, 0, 2, 5)], k_all[:2], v_all[:2], 8)
    s_slot = layer._mkv_blk_to_sink_map[5]
    assert (layer._mkv_sink_k[s_slot, 2:] == 0).all()
    impl._save_exact_sinks_batch(layer, [(0, 2, 2, 5)], k_all[2:4], v_all[2:4], 8)
    expected_k = torch.matmul(k_all[:4].float(), layer._mkv_R_k).to(torch.bfloat16)
    assert torch.allclose(layer._mkv_sink_k[s_slot, :4].float(), expected_k.float(), atol=1e-2)

    # #15-equivalent: _overlay_bp_tail must copy positions 0..3 (c0=0) when sink slot was evicted
    impl._evict_sink_block(layer, 5)
    assert 5 not in layer._mkv_blk_to_sink_map
    layer._mkv_local_tail_kv.zero_()
    k_tail_gold = torch.randn((10, 2, 64), device=dev, dtype=torch.bfloat16)
    v_tail_gold = torch.randn((10, 2, 64), device=dev, dtype=torch.bfloat16)
    bp_tail_write_slice(
        kv_cache, torch.tensor([1], dtype=torch.int32), 0, k_tail_gold, v_tail_gold, 64,
        tail_kv_buf=layer._mkv_local_tail_kv,
    )
    k_buf = torch.zeros((10, 2, 64), device=dev, dtype=torch.bfloat16)
    v_buf = torch.zeros_like(k_buf)
    m_ov = ManifoldMetadata(
        seq_lens=torch.tensor([10], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(10, device=dev, dtype=torch.int64),
        block_table=torch.tensor([[5]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 10], device=dev, dtype=torch.int32),
        num_actual_tokens=10,
        max_query_len=10,
        max_seq_len=10,
        is_prefill=True,
        tail_blk_table=torch.tensor([[1, 0]], device=dev, dtype=torch.int32),
        use_local_tail=True,
        local_tail_cap=300,
    )
    impl._overlay_bp_tail(kv_cache, m_ov, 0, 10, k_buf, v_buf, layer=layer)
    assert torch.equal(k_buf[:4], k_tail_gold[:4])
    assert torch.equal(v_buf[:4], v_tail_gold[:4])

    # B5: build_for_cudagraph_capture resets warmup sinks cleanly without reallocating _mkv_blk_to_sink
    impl._save_exact_sinks_batch(layer, [(0, 0, 4, 5)], k_all[:4], v_all[:4], 8)
    b2s_ptr = layer._mkv_blk_to_sink.data_ptr()
    assert layer._mkv_blk_to_sink[5].item() >= 0
    cam_cg = SimpleNamespace(
        seq_lens=torch.tensor([1], device=dev, dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([1], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 1], dtype=torch.int32),
        slot_mapping=torch.tensor([0], device=dev, dtype=torch.int64),
        block_table_tensor=torch.tensor([[0]], device=dev, dtype=torch.int32),
        num_actual_tokens=1,
        max_query_len=1,
        max_seq_len=1,
        num_reqs=1,
    )
    builder.build_for_cudagraph_capture(cam_cg)
    assert layer._mkv_blk_to_sink.data_ptr() == b2s_ptr
    assert layer._mkv_blk_to_sink[5].item() == -1
    assert layer._mkv_blk_to_sink_map == {}

    # Tight KV-budget sizing: conditional local tail ("auto"), low max_num_seqs sizing,
    # non-256 sink slots, non-262144 sink map + pre-capture resize to bound layer.kv_cache,
    # and active-dtype-only rotation cache prewarm.
    monkeypatch.delenv("VLLM_MANIFOLD_LOCAL_TAIL", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_LOCAL_TAIL_SLOTS", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_SINK_SLOTS", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_SINK_MAP_CAP", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_AUTO_DEMOTE", raising=False)

    def _make_cfg(cache_dtype: str, max_seqs: int = 4, chunked: bool = False, prefix: bool = False, spec=None):
        return SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=max_seqs, enable_chunked_prefill=chunked),
            cache_config=SimpleNamespace(enable_prefix_caching=prefix, block_size=64, cache_dtype=cache_dtype),
            model_config=SimpleNamespace(max_model_len=4096, dtype=torch.bfloat16),
            compilation_config=SimpleNamespace(max_cudagraph_capture_size=64, cudagraph_capture_sizes=[64]),
            parallel_config=SimpleNamespace(decode_context_parallel_size=1),
            speculative_config=spec,
        )

    # 4b4b / 5b5b_fp16 / 3b3b default to local tail OFF; 2b2b / s4d_2b2b / 4b_s4d2b default ON
    b_4b = ManifoldAttentionMetadataBuilder(kv_spec, ["l0"], _make_cfg("manifold_4b4b", max_seqs=4), dev)
    assert b_4b._use_local_tail is False
    b_5b = ManifoldAttentionMetadataBuilder(kv_spec, ["l0"], _make_cfg("manifold_5b5b_fp16", max_seqs=4), dev)
    assert b_5b._use_local_tail is False
    b_2b = ManifoldAttentionMetadataBuilder(kv_spec, ["l0"], _make_cfg("manifold_s4d_2b2b", max_seqs=4), dev)
    assert b_2b._use_local_tail is True
    assert b_2b._local_tail_cap == 6  # max_seqs(4) + slack(2), not 20
    b_4b2b = ManifoldAttentionMetadataBuilder(kv_spec, ["l0"], _make_cfg("manifold_4b_s4d2b", max_seqs=8, chunked=True), dev)
    assert b_4b2b._use_local_tail is True
    assert b_4b2b._local_tail_cap == 12  # max_seqs(8) + slack(4), not 24
    # Spec decode keeps local tail ON even for 4b4b
    b_spec = ManifoldAttentionMetadataBuilder(kv_spec, ["l0"], _make_cfg("manifold_4b4b", max_seqs=4, spec=SimpleNamespace()), dev)
    assert b_spec._use_local_tail is True
    # Explicit override forces local tail ON for 4b4b
    monkeypatch.setenv("VLLM_MANIFOLD_LOCAL_TAIL", "1")
    b_4b_on = ManifoldAttentionMetadataBuilder(kv_spec, ["l0"], _make_cfg("manifold_4b4b", max_seqs=4), dev)
    assert b_4b_on._use_local_tail is True
    monkeypatch.delenv("VLLM_MANIFOLD_LOCAL_TAIL", raising=False)

    # Low max_num_seqs sink slots & non-262144 sink map + pre-capture resize to real kv_cache
    impl_4b = ManifoldAttentionImpl(4, 64, 1.0 / 8.0, 2, kv_cache_dtype="manifold_4b4b")
    layer_4b = torch.nn.Module()
    impl_4b._ensure_on_device(
        layer_4b,
        dev,
        tail_slots=b_4b._tail_slots,
        num_blocks=2,
        use_local_tail=b_4b._use_local_tail,
        local_tail_cap=b_4b._local_tail_cap,
        active_dtype=torch.bfloat16,
    )
    assert layer_4b._mkv_local_tail_kv is None
    assert layer_4b._mkv_sink_slots == 8  # scaled to low max_num_seqs, not 256
    assert layer_4b._mkv_blk_to_sink.shape[0] == 16  # dummy profile size, not 262144

    # Simulate vLLM binding the real KV cache (512 blocks) before CUDA graph capture
    layer_4b.kv_cache = [torch.empty((512, 2, 64, 64), device=dev, dtype=torch.uint8)]
    b_4b.build_for_cudagraph_capture(cam_cg)
    assert layer_4b._mkv_blk_to_sink.shape[0] == 512
    ptr_512 = layer_4b._mkv_blk_to_sink.data_ptr()
    # Second capture keeps the exact same pointer (no reallocation)
    b_4b.build_for_cudagraph_capture(cam_cg)
    assert layer_4b._mkv_blk_to_sink.data_ptr() == ptr_512

    # Active-dtype prewarm: fp16 layer does not allocate bf16 rotation copies
    impl_fp16 = ManifoldAttentionImpl(4, 64, 1.0 / 8.0, 2, kv_cache_dtype="manifold_2b2b")
    layer_fp16 = torch.nn.Module()
    impl_fp16._ensure_on_device(
        layer_fp16,
        dev,
        tail_slots=b_2b._tail_slots,
        num_blocks=8,
        use_local_tail=b_2b._use_local_tail,
        local_tail_cap=b_2b._local_tail_cap,
        active_dtype=torch.float16,
    )
    assert layer_fp16._mkv_R_k_bf16 is None
    assert layer_fp16._mkv_R_v_bf16 is None
    assert layer_fp16._mkv_local_tail_kv.shape[0] == 7  # local_tail_cap(6) + 1


def test_kv_budget_sizing_conditional_local_tail_sinks_and_prewarm(monkeypatch):
    """Runs without real vLLM via stubbed modules to verify all KV-budget sizing fixes:
    1. Conditional VLLM_MANIFOLD_LOCAL_TAIL='auto' (OFF for 3b+/4b+/5b+, ON for <=2b/spec/auto-demote)
    2. Tight local tail & sink slot scaling at low max_num_seqs (no +16 / 256 floors)
    3. Tight _mkv_blk_to_sink (no 262144 floor) + pre-capture resize to bound layer.kv_cache + CG guard
    4. Active-dtype-only prewarm_manifold_device_caches & zero duplicate bf16 R copies
    """
    import importlib
    import sys
    import types
    from dataclasses import dataclass

    from manifold_kv import vllm_ops

    class _FakeCGSupport:
        NEVER = "NEVER"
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

    cur_cfg_box = [SimpleNamespace(speculative_config=None, cache_config=SimpleNamespace(enable_prefix_caching=False), scheduler_config=SimpleNamespace(max_num_seqs=4), model_config=SimpleNamespace(dtype=torch.bfloat16))]
    mods = {
        "vllm": _pkg("vllm"),
        "vllm.config": _pkg("vllm.config"),
        "vllm.config.cache": types.ModuleType("vllm.config.cache"),
        "vllm.forward_context": types.ModuleType("vllm.forward_context"),
        "vllm.logger": types.ModuleType("vllm.logger"),
        "vllm.utils": _pkg("vllm.utils"),
        "vllm.utils.platform_utils": types.ModuleType("vllm.utils.platform_utils"),
        "vllm.v1": _pkg("vllm.v1"),
        "vllm.v1.attention": _pkg("vllm.v1.attention"),
        "vllm.v1.attention.backend": types.ModuleType("vllm.v1.attention.backend"),
        "vllm.v1.attention.backends": _pkg("vllm.v1.attention.backends"),
        "vllm.v1.attention.backends.fa_utils": types.ModuleType("vllm.v1.attention.backends.fa_utils"),
        "vllm.v1.attention.backends.turboquant_attn": types.ModuleType("vllm.v1.attention.backends.turboquant_attn"),
        "vllm.v1.attention.backends.utils": types.ModuleType("vllm.v1.attention.backends.utils"),
        "vllm.v1.kv_cache_interface": types.ModuleType("vllm.v1.kv_cache_interface"),
    }
    mods["vllm.config"].get_current_vllm_config = lambda: cur_cfg_box[0]
    mods["vllm.config.cache"].CacheDType = str
    mods["vllm.forward_context"].get_forward_context = lambda: SimpleNamespace(attn_metadata=None)
    mods["vllm.logger"].init_logger = lambda name: SimpleNamespace(warning=lambda *a, **k: None, info=lambda *a, **k: None)
    mods["vllm.utils.platform_utils"].is_pin_memory_available = lambda: False
    mods["vllm.v1.attention.backend"].AttentionCGSupport = _FakeCGSupport
    mods["vllm.v1.attention.backend"].AttentionType = _FakeAttentionType
    mods["vllm.v1.attention.backend"].CommonAttentionMetadata = object
    mods["vllm.v1.attention.backend"].MultipleOf = lambda x: x
    mods["vllm.v1.attention.backends.fa_utils"].flash_attn_varlen_func = None
    mods["vllm.v1.attention.backends.fa_utils"].get_flash_attn_version = lambda head_size=128: None
    mods["vllm.v1.attention.backends.fa_utils"].is_flash_attn_varlen_func_available = lambda: False
    mods["vllm.v1.attention.backends.turboquant_attn"]._HAS_FLASH_ATTN = False
    mods["vllm.v1.attention.backends.turboquant_attn"].TurboQuantAttentionBackend = type("TQBackend", (), {})
    mods["vllm.v1.attention.backends.turboquant_attn"].TurboQuantAttentionImpl = type("TQImpl", (), {})
    mods["vllm.v1.attention.backends.turboquant_attn"].TurboQuantMetadata = _FakeTQMeta
    mods["vllm.v1.attention.backends.turboquant_attn"].TurboQuantMetadataBuilder = _FakeTQBuilder
    mods["vllm.v1.attention.backends.utils"].split_decodes_and_prefills = lambda cam, decode_threshold=1: (cam.num_reqs, 0, cam.num_actual_tokens, 0)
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
    # Record `notset` BEFORE import_module so monkeypatch removes both sys.modules
    # entry and package attribute on teardown (no stub leakage into subsequent tests).
    monkeypatch.setitem(sys.modules, "manifold_kv.vllm_attn_backend", None)
    sys.modules.pop("manifold_kv.vllm_attn_backend", None)
    monkeypatch.setitem(_gkv_pkg.__dict__, "vllm_attn_backend", None)
    _gkv_pkg.__dict__.pop("vllm_attn_backend", None)
    monkeypatch.setitem(_mkv_pkg.__dict__, "vllm_attn_backend", None)
    _mkv_pkg.__dict__.pop("vllm_attn_backend", None)
    del had_gkv_vab_attr, had_vab_attr
    vab = importlib.import_module("manifold_kv.vllm_attn_backend")

    monkeypatch.delenv("VLLM_MANIFOLD_LOCAL_TAIL", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_LOCAL_TAIL_SLOTS", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_SINK_SLOTS", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_SINK_MAP_CAP", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_AUTO_DEMOTE", raising=False)

    dev = torch.device("cpu")
    kv_spec = SimpleNamespace(block_size=64, num_kv_heads=8, head_size=128, extra_blocks_per_req=0)

    def _cfg(cache_dtype: str, max_seqs: int = 4, chunked: bool = False, prefix: bool = False, spec=None, dtype=torch.bfloat16):
        return SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=max_seqs, enable_chunked_prefill=chunked),
            cache_config=SimpleNamespace(enable_prefix_caching=prefix, block_size=64, cache_dtype=cache_dtype),
            model_config=SimpleNamespace(max_model_len=32768, dtype=dtype),
            compilation_config=SimpleNamespace(max_cudagraph_capture_size=64, cudagraph_capture_sizes=[64]),
            parallel_config=SimpleNamespace(decode_context_parallel_size=1),
            speculative_config=spec,
        )

    # 1. Conditional local tail ("auto")
    for off_preset in ("manifold_4b4b", "manifold_5b5b_fp16", "manifold_3b3b", "manifold_4b3b"):
        b = vab.ManifoldAttentionMetadataBuilder(kv_spec, ["l0"], _cfg(off_preset, max_seqs=4), dev)
        assert b._use_local_tail is False, f"{off_preset} should disable local tail by default"
    for on_preset in ("manifold_2b2b", "manifold_s4d_2b2b", "manifold_3b2b", "manifold_4b2b", "manifold_4b_s4d2b"):
        b = vab.ManifoldAttentionMetadataBuilder(kv_spec, ["l0"], _cfg(on_preset, max_seqs=4), dev)
        assert b._use_local_tail is True, f"{on_preset} should enable local tail by default"
        assert b._local_tail_cap == 8  # max(2, 2 * max_seqs) so every req can straddle prev+cur
        assert b._tail_slots == 8

    # Stock vLLM spec-decode disables local tail (prevents split-brain without commit_accepted);
    # auto-demote keeps local tail ON for B=64 non-spec 4b4b.
    assert vab.ManifoldAttentionMetadataBuilder(kv_spec, ["l0"], _cfg("manifold_4b4b", max_seqs=4, spec=SimpleNamespace()), dev)._use_local_tail is False
    monkeypatch.setenv("VLLM_MANIFOLD_AUTO_DEMOTE", "1")
    assert vab.ManifoldAttentionMetadataBuilder(kv_spec, ["l0"], _cfg("manifold_4b4b", max_seqs=4), dev)._use_local_tail is True
    monkeypatch.delenv("VLLM_MANIFOLD_AUTO_DEMOTE", raising=False)

    # Explicit env overrides
    monkeypatch.setenv("VLLM_MANIFOLD_LOCAL_TAIL", "1")
    assert vab.ManifoldAttentionMetadataBuilder(kv_spec, ["l0"], _cfg("manifold_4b4b", max_seqs=4), dev)._use_local_tail is True
    monkeypatch.setenv("VLLM_MANIFOLD_LOCAL_TAIL", "0")
    assert vab.ManifoldAttentionMetadataBuilder(kv_spec, ["l0"], _cfg("manifold_2b2b", max_seqs=4), dev)._use_local_tail is False
    monkeypatch.delenv("VLLM_MANIFOLD_LOCAL_TAIL", raising=False)

    # 2. Tight sink_slots & _mkv_blk_to_sink sizing (no 256 / 262144 floors)
    b4 = vab.ManifoldAttentionMetadataBuilder(kv_spec, ["l0"], _cfg("manifold_4b4b", max_seqs=4, chunked=False, prefix=False), dev)
    cur_cfg_box[0] = b4.vllm_config
    impl4 = vab.ManifoldAttentionImpl(32, 128, 1.0 / (128.0 ** 0.5), 8, kv_cache_dtype="manifold_4b4b")
    layer4 = torch.nn.Module()
    impl4._ensure_on_device(layer4, dev, tail_slots=b4._tail_slots, num_blocks=2, use_local_tail=b4._use_local_tail, local_tail_cap=b4._local_tail_cap, active_dtype=torch.bfloat16)
    assert layer4._mkv_local_tail_kv is None
    assert layer4._mkv_sink_slots == 8  # max(8, 6*1), NOT 256
    assert layer4._mkv_blk_to_sink.shape[0] == 16  # max(2, 16), NOT 262144

    # Prefix caching doubles sink slots; VLLM_MANIFOLD_SINK_SLOTS overrides explicitly
    cur_cfg_box[0] = _cfg("manifold_4b4b", max_seqs=8, chunked=True, prefix=True)
    b_pc = vab.ManifoldAttentionMetadataBuilder(kv_spec, ["l0"], cur_cfg_box[0], dev)
    assert b_pc._tail_slots == 12  # 8 + min(8, 4)
    layer_pc = torch.nn.Module()
    impl4._ensure_on_device(layer_pc, dev, tail_slots=b_pc._tail_slots, num_blocks=2, use_local_tail=False, active_dtype=torch.bfloat16)
    assert layer_pc._mkv_sink_slots == 24  # 12 * 2

    monkeypatch.setenv("VLLM_MANIFOLD_SINK_SLOTS", "48")
    layer_ov = torch.nn.Module()
    impl4._ensure_on_device(layer_ov, dev, tail_slots=b_pc._tail_slots, num_blocks=2, use_local_tail=False, active_dtype=torch.bfloat16)
    assert layer_ov._mkv_sink_slots == 48
    monkeypatch.delenv("VLLM_MANIFOLD_SINK_SLOTS", raising=False)

    # 3. Pre-capture resize of _mkv_blk_to_sink to bound layer.kv_cache + pointer stability + CG guard
    layer4.kv_cache = [torch.empty((1024, 8, 64, 64), device=dev, dtype=torch.uint8)]
    cam_cg = SimpleNamespace(
        seq_lens=torch.tensor([1], device=dev, dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([1], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 1], dtype=torch.int32),
        slot_mapping=torch.tensor([0], device=dev, dtype=torch.int64),
        block_table_tensor=torch.tensor([[0]], device=dev, dtype=torch.int32),
        num_actual_tokens=1,
        max_query_len=1,
        max_seq_len=1,
        num_reqs=1,
    )
    b4.build_for_cudagraph_capture(cam_cg)
    assert layer4._mkv_blk_to_sink.shape[0] == 1024
    ptr_1024 = layer4._mkv_blk_to_sink.data_ptr()
    b4.build_for_cudagraph_capture(cam_cg)
    assert layer4._mkv_blk_to_sink.data_ptr() == ptr_1024

    # Adversarial: _ensure_sink_map must refuse to reallocate during active CUDA graph capture
    monkeypatch.setattr(vab, "_is_graph_capturing", lambda _dev: True)
    impl4._ensure_sink_map(layer4, 2048, dev)
    assert layer4._mkv_blk_to_sink.shape[0] == 1024
    assert layer4._mkv_blk_to_sink.data_ptr() == ptr_1024
    monkeypatch.setattr(vab, "_is_graph_capturing", lambda _dev: False)

    # VLLM_MANIFOLD_SINK_MAP_CAP override
    monkeypatch.setenv("VLLM_MANIFOLD_SINK_MAP_CAP", "4096")
    impl4._ensure_sink_map(layer4, 1024, dev)
    assert layer4._mkv_blk_to_sink.shape[0] == 4096
    monkeypatch.delenv("VLLM_MANIFOLD_SINK_MAP_CAP", raising=False)

    # 4. Active-dtype-only prewarm & zero duplicate bf16 R copies + no _R_KV_PAIR_CACHE when R_k is R_v
    vllm_ops._R_CAST_CACHE.clear()
    vllm_ops._R_KV_PAIR_CACHE.clear()
    layer_fp16 = torch.nn.Module()
    impl2 = vab.ManifoldAttentionImpl(32, 128, 1.0 / (128.0 ** 0.5), 8, kv_cache_dtype="manifold_s4d_2b2b")
    impl2._ensure_on_device(layer_fp16, dev, tail_slots=6, num_blocks=4, use_local_tail=True, local_tail_cap=6, active_dtype=torch.float16)
    assert layer_fp16._mkv_local_tail_kv.shape[0] == 7
    assert layer_fp16._mkv_R_k_bf16 is None
    assert layer_fp16._mkv_R_v_bf16 is None
    assert all(k[2] != torch.bfloat16 for k in vllm_ops._R_CAST_CACHE), f"fp16 prewarm polluted bf16 cache: {list(vllm_ops._R_CAST_CACHE)}"
    assert len(vllm_ops._R_KV_PAIR_CACHE) == 0, "R_k is R_v should not allocate _R_KV_PAIR_CACHE"

    vllm_ops._R_CAST_CACHE.clear()
    vllm_ops._R_KV_PAIR_CACHE.clear()
    layer_bf16 = torch.nn.Module()
    impl2._ensure_on_device(layer_bf16, dev, tail_slots=6, num_blocks=4, use_local_tail=True, local_tail_cap=6, active_dtype=torch.bfloat16)
    assert all(k[2] != torch.float16 for k in vllm_ops._R_CAST_CACHE), f"bf16 prewarm polluted fp16 cache: {list(vllm_ops._R_CAST_CACHE)}"
    assert layer_bf16._mkv_R_v_bf16 is vllm_ops._cast_r(layer_bf16._tq_Pi, dev, torch.bfloat16)
    assert layer_bf16._mkv_R_k_bf16 is layer_bf16._mkv_R_v_bf16


def test_slice_unpack_bounded_slab_fallback_and_absorbed_rv_no_inplace_mutation(monkeypatch):
    """Adversarial tests for:
    1. `manifold_unpack_paged_to_bf16(..., start_pos=...)` aligned & unaligned slices
       (including crossing the 4-token exact sink boundary!).
    2. `manifold_dequant_kv_slice` & `manifold_anchor_page_dequant_slice` exact parity vs full dequant.
    3. Multi-slab online-softmax PyTorch fallback (`VLLM_MANIFOLD_DEQUANT_SLAB_TOKENS=64`) across
       5+ slabs for decode, verify, and compressed-prefill (with sinks, sliding window, and tail).
    4. `manifold_store(..., absorbed_rv=True)` NEVER mutates caller's `value` tensor in-place.
    """
    from manifold_kv.vllm_ops import (
        ANCHOR_PAGE_SIZE,
        anchor_page_slot_size,
        manifold_anchor_page_dequant,
        manifold_anchor_page_dequant_slice,
        manifold_anchor_page_store,
        manifold_dequant_kv_slice,
        manifold_paged_compressed_prefill_attention,
        resolve_dequant_slab_tokens,
    )

    dev = _device()
    torch.manual_seed(202699)
    preset = get_manifold_preset("manifold_4b4b")
    Hq, Hk, D, block_size = 8, 2, 128, 64
    scale = 1.0 / math.sqrt(D)
    R = build_rht_matrix(D, dev)
    ss = slot_size(D, preset, block_size=block_size)

    # 0. Slab resolver strictly caps <= min(max_num_batched_tokens, 4096) even under hostile env
    monkeypatch.setenv("VLLM_MANIFOLD_DEQUANT_SLAB_TOKENS", "1048576")
    assert resolve_dequant_slab_tokens(max_num_batched_tokens=2048, block_size=64) == 2048
    assert resolve_dequant_slab_tokens(max_num_batched_tokens=65536, block_size=64) == 4096
    monkeypatch.delenv("VLLM_MANIFOLD_DEQUANT_SLAB_TOKENS", raising=False)

    # 1. Absorbed R_v store must NEVER mutate caller's value tensor in-place (CPU & GPU!)
    kv_mut = torch.zeros((2, block_size, Hk, ss), device="cpu", dtype=torch.uint8)
    R_cpu = build_rht_matrix(D, "cpu")
    k_in = torch.randn((64, Hk, D), dtype=torch.bfloat16) + 2.0
    v_in = torch.randn((64, Hk, D), dtype=torch.bfloat16) - 1.5
    v_snap = v_in.clone()
    manifold_store(
        k_in, v_in, kv_mut, torch.arange(64, dtype=torch.int64), R_cpu, preset, absorbed_rv=True
    )
    assert torch.equal(v_in, v_snap), "manifold_store(absorbed_rv=True) mutated caller value in-place!"

    # 2. Slice dequant & Triton slice unpack parity (aligned + unaligned + crossing exact sinks 0..3!)
    L = 350
    n_blks = (L + block_size - 1) // block_size + 1
    kv = torch.zeros((n_blks, block_size, Hk, ss), device=dev, dtype=torch.uint8)
    k_seq = torch.randn((L, Hk, D), device=dev, dtype=torch.bfloat16) + 0.5
    v_seq = torch.randn((L, Hk, D), device=dev, dtype=torch.bfloat16) - 0.4
    manifold_store(k_seq, v_seq, kv, torch.arange(L, device=dev, dtype=torch.int64), R, preset)
    bt = torch.arange(n_blks, device=dev, dtype=torch.int32)
    sk = torch.zeros((2, NUM_EXACT_SINKS, Hk, D), device=dev, dtype=torch.bfloat16)
    sv = torch.zeros_like(sk)
    sk[0].copy_(torch.matmul(k_seq[:4].float(), R).to(torch.bfloat16))
    sv[0].copy_(torch.matmul(v_seq[:4].float(), R).to(torch.bfloat16))
    b2s = torch.full((n_blks,), -1, device=dev, dtype=torch.int32)
    b2s[0] = 0

    ks_full, vs_full = manifold_dequant_kv(
        kv,
        bt.unsqueeze(0),
        torch.tensor([L], device=dev, dtype=torch.int32),
        D,
        R,
        preset,
        out_dtype=torch.float32,
        sink_k=sk,
        sink_v=sv,
        blk_to_sink=b2s,
        rotated_space=True,
    )
    for lo, hi in ((0, 64), (2, 71), (64, 192), (131, 350), (350, 350)):
        ks_s, vs_s = manifold_dequant_kv_slice(
            kv, bt, lo, hi, D, R, preset,
            out_dtype=torch.float32, sink_k=sk, sink_v=sv, blk_to_sink=b2s, rotated_space=True,
        )
        assert torch.allclose(ks_s, ks_full[0][lo:hi], atol=1e-5)
        assert torch.allclose(vs_s, vs_full[0][lo:hi], atol=1e-5)
        if dev.type == "cuda" and hi > lo:
            k_u = torch.empty((hi - lo, Hk, D), device=dev, dtype=torch.bfloat16)
            v_u = torch.empty_like(k_u)
            manifold_unpack_paged_to_bf16(
                kv, bt, hi - lo, D, preset, k_u, v_u,
                sink_k=sk, sink_v=sv, blk_to_sink=b2s, start_pos=lo,
            )
            assert torch.allclose(k_u.float(), ks_full[0][lo:hi], atol=2e-2, rtol=2e-2)
            assert torch.allclose(v_u.float(), vs_full[0][lo:hi], atol=2e-2, rtol=2e-2)

    # 3. Anchor-page P=16 slice dequant parity
    P = ANCHOR_PAGE_SIZE
    ss16 = anchor_page_slot_size(D, preset, page_size=P)
    n_p16 = (L + P - 1) // P + 1
    kv16 = torch.zeros((n_p16, P, Hk, ss16), device=dev, dtype=torch.uint8)
    adc16 = torch.zeros((n_p16, Hk, 2, D), device=dev, dtype=torch.float16)
    bt16 = torch.arange(n_p16, device=dev, dtype=torch.int32)
    manifold_anchor_page_store(k_seq, v_seq, kv16, bt16, 0, R, preset, adc16)
    k16_full, v16_full = manifold_anchor_page_dequant(
        kv16, bt16, L, D, R, preset, adc16, out_dtype=torch.float32, rotated_space=True
    )
    for lo, hi in ((0, 48), (19, 133), (200, L)):
        k16_s, v16_s = manifold_anchor_page_dequant_slice(
            kv16, bt16, lo, hi, D, R, preset, adc16, out_dtype=torch.float32, rotated_space=True
        )
        assert torch.allclose(k16_s, k16_full[lo:hi], atol=1e-5)
        assert torch.allclose(v16_s, v16_full[lo:hi], atol=1e-5)

    # 4. Multi-slab PyTorch CPU chunk-and-merge fallback (slab=64 over 350 tokens = 6 slabs!)
    monkeypatch.setenv("VLLM_MANIFOLD_DEQUANT_SLAB_TOKENS", "64")
    kv_c = kv.cpu()
    bt_c = bt.cpu()
    sk_c, sv_c, b2s_c = sk.cpu(), sv.cpu(), b2s.cpu()
    q_len = 19
    cached_len = L - q_len
    q_c = torch.randn((q_len, Hq, D), dtype=torch.bfloat16)
    k_cur_c = torch.randn((q_len, Hk, D), dtype=torch.bfloat16)
    v_cur_c = torch.randn((q_len, Hk, D), dtype=torch.bfloat16)
    sinks_c = torch.randn((Hq,), dtype=torch.float32) * 0.4

    ks_c, vs_c = manifold_dequant_kv(
        kv_c, bt_c.unsqueeze(0), torch.tensor([cached_len], dtype=torch.int32),
        D, R_cpu, preset, out_dtype=torch.float32, sink_k=sk_c, sink_v=sv_c, blk_to_sink=b2s_c,
    )
    k_ref_c = torch.cat([ks_c[0], k_cur_c.float()], dim=0)
    v_ref_c = torch.cat([vs_c[0], v_cur_c.float()], dim=0)

    def _ref(q_in, k_in, v_in, sw_v, s_in):
        G = Hq // Hk
        kh = k_in.transpose(0, 1).repeat_interleave(G, dim=0)
        vh = v_in.transpose(0, 1).repeat_interleave(G, dim=0)
        logits = torch.bmm(q_in.float().transpose(0, 1), kh.transpose(1, 2)) * scale
        qp = torch.arange(cached_len, L)[:, None]
        kp = torch.arange(L)[None, :]
        mask = kp <= qp
        if sw_v:
            mask = mask & (kp >= (qp - sw_v + 1))
        logits = logits.masked_fill(~mask.unsqueeze(0), float("-inf"))
        if s_in is not None:
            sc = s_in.view(Hq, 1, 1).expand(Hq, q_len, 1)
            probs = torch.softmax(torch.cat([logits, sc], dim=-1), dim=-1)[..., :-1]
        else:
            probs = torch.softmax(logits, dim=-1)
        return torch.bmm(probs, vh).transpose(0, 1)

    for sw_v, s_in in ((None, None), (96, sinks_c)):
        out_p = manifold_paged_compressed_prefill_attention(
            q_c, k_cur_c, v_cur_c, kv_c, bt_c, L, R_cpu, preset, scale,
            sliding_window=sw_v, sinks=s_in,
            exact_sink_k=sk_c, exact_sink_v=sv_c, blk_to_sink=b2s_c,
        )
        ref_p = _ref(q_c, k_ref_c, v_ref_c, sw_v, s_in)
        assert torch.allclose(out_p.float(), ref_p.float(), atol=2e-2, rtol=2e-2)


def test_yeasah_prefill_transient_watermark_rotate_large_and_splitk_32k():
    """Verify fixes for gpu_memory_utilization=1.0 prefill OOM & 32K B=1 4b4b decode split-K."""
    from manifold_kv.vllm_ops import _choose_num_splits, _rotate_kv_pair, build_rht_matrix

    # 1. Single-stream 32K decode restores c7664d6 4-waves/SM saturation (ns=32 on 58/128-SM GPUs)
    assert _choose_num_splits(B=1, Hk=8, max_seq_len=32768, tile_t=16, is_xpu=False, num_sms=58) == 32
    assert _choose_num_splits(B=1, Hk=8, max_seq_len=32768, tile_t=16, is_xpu=False, num_sms=28) == 32
    assert _choose_num_splits(B=1, Hk=16, max_seq_len=32768, tile_t=16, is_xpu=False, num_sms=128) == 32
    # High batch stays lean (2 * num_sms target -> ns=1 when B*Hk >= 2*SMs)
    assert _choose_num_splits(B=32, Hk=8, max_seq_len=32768, tile_t=16, is_xpu=False, num_sms=58) == 1

    # 2. _rotate_kv_pair M >= 4096 direct-matmul path matches exact reference (both shared & distinct R)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(7)
    D = 64
    k = torch.randn((512, 8, D), device=dev, dtype=torch.bfloat16)  # M = 4096
    v = torch.randn((512, 8, D), device=dev, dtype=torch.bfloat16)
    R1 = build_rht_matrix(D, dev, seed=11).to(dtype=torch.bfloat16)
    R2 = build_rht_matrix(D, dev, seed=29).to(dtype=torch.bfloat16)
    kr, vr = _rotate_kv_pair(k, v, R1, R1, torch.bfloat16)
    assert torch.allclose(kr, torch.matmul(k, R1), atol=1e-2, rtol=1e-2)
    assert torch.allclose(vr, torch.matmul(v, R1), atol=1e-2, rtol=1e-2)
    kr2, vr2 = _rotate_kv_pair(k, v, R1, R2, torch.bfloat16)
    assert torch.allclose(kr2, torch.matmul(k, R1), atol=1e-2, rtol=1e-2)
    assert torch.allclose(vr2, torch.matmul(v, R2), atol=1e-2, rtol=1e-2)

    # 3. On CUDA with vLLM installed, profile_run() records transient peak watermark with 0 B extra persistent VRAM
    if dev.type == "cuda":
        try:
            from manifold_kv import vllm_attn_backend as vab
        except ImportError:
            vab = None
        if vab is not None:
            vab._SCRATCH_KV.clear()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            impl = vab.ManifoldAttentionImpl.__new__(vab.ManifoldAttentionImpl)
            impl.num_heads = 32
            impl.num_kv_heads = 8
            impl.head_size = 128
            impl.sinks = None
            base_alloc = torch.cuda.memory_allocated(dev)
            torch.cuda.reset_peak_memory_stats(dev)
            impl._reserve_prefill_scratch_for_profile(dev, num_tokens=2048, query_dtype=torch.bfloat16)
            torch.cuda.synchronize()
            peak_delta = torch.cuda.max_memory_allocated(dev) - base_alloc
            pers_delta = torch.cuda.memory_allocated(dev) - base_alloc
            # Persistent delta is ONLY the bounded shared slab (<= 16 MiB), NOT the FP32 out_acc transient
            assert pers_delta <= 16 * 1024 * 1024 + 1024 * 1024
            # Peak delta MUST reflect the exercised transient watermark (>= q/acc/kv transient)
            expected_transient = 2048 * 32 * 128 * (2 + 4) + 2 * 2048 * 8 * 128 * 2
            assert peak_delta >= expected_transient - 2 * 1024 * 1024
            vab._SCRATCH_KV.clear()


# ---------------------------------------------------------------------------
# Adversarial Audit Regression Matrix (Parts 1-3)
# ---------------------------------------------------------------------------
def _load_stubbed_vab_for_ops(monkeypatch):
    import importlib
    import sys
    import types
    from dataclasses import dataclass
    from types import SimpleNamespace

    class _FakeCGSupport:
        NEVER = "NEVER"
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

    fwd_ctx = SimpleNamespace(attn_metadata=None)
    cur_cfg_box = [
        SimpleNamespace(
            speculative_config=None,
            cache_config=SimpleNamespace(enable_prefix_caching=False, block_size=16),
            scheduler_config=SimpleNamespace(max_num_seqs=8, enable_chunked_prefill=True),
            model_config=SimpleNamespace(dtype=torch.bfloat16, max_model_len=4096),
        )
    ]
    mods = {
        "vllm": _pkg("vllm"),
        "vllm.config": _pkg("vllm.config"),
        "vllm.config.cache": types.ModuleType("vllm.config.cache"),
        "vllm.forward_context": types.ModuleType("vllm.forward_context"),
        "vllm.logger": types.ModuleType("vllm.logger"),
        "vllm.utils": _pkg("vllm.utils"),
        "vllm.utils.platform_utils": types.ModuleType("vllm.utils.platform_utils"),
        "vllm.v1": _pkg("vllm.v1"),
        "vllm.v1.attention": _pkg("vllm.v1.attention"),
        "vllm.v1.attention.backend": types.ModuleType("vllm.v1.attention.backend"),
        "vllm.v1.attention.backends": _pkg("vllm.v1.attention.backends"),
        "vllm.v1.attention.backends.fa_utils": types.ModuleType("vllm.v1.attention.backends.fa_utils"),
        "vllm.v1.attention.backends.turboquant_attn": types.ModuleType("vllm.v1.attention.backends.turboquant_attn"),
        "vllm.v1.attention.backends.utils": types.ModuleType("vllm.v1.attention.backends.utils"),
        "vllm.v1.kv_cache_interface": types.ModuleType("vllm.v1.kv_cache_interface"),
    }
    mods["vllm.config"].get_current_vllm_config = lambda: cur_cfg_box[0]
    mods["vllm.config.cache"].CacheDType = str
    mods["vllm.forward_context"].get_forward_context = lambda: fwd_ctx
    mods["vllm.logger"].init_logger = lambda name: SimpleNamespace(warning=lambda *a, **k: None, info=lambda *a, **k: None)
    mods["vllm.utils.platform_utils"].is_pin_memory_available = lambda: False
    mods["vllm.v1.attention.backend"].AttentionCGSupport = _FakeCGSupport
    mods["vllm.v1.attention.backend"].AttentionType = _FakeAttentionType
    mods["vllm.v1.attention.backend"].CommonAttentionMetadata = object
    mods["vllm.v1.attention.backend"].MultipleOf = lambda x: x
    mods["vllm.v1.attention.backends.fa_utils"].flash_attn_varlen_func = None
    mods["vllm.v1.attention.backends.fa_utils"].get_flash_attn_version = lambda head_size=128: None
    mods["vllm.v1.attention.backends.fa_utils"].is_flash_attn_varlen_func_available = lambda: False
    mods["vllm.v1.attention.backends.turboquant_attn"]._HAS_FLASH_ATTN = False
    mods["vllm.v1.attention.backends.turboquant_attn"].TurboQuantAttentionBackend = type("TQBackend", (), {})
    mods["vllm.v1.attention.backends.turboquant_attn"].TurboQuantAttentionImpl = type("TQImpl", (), {})
    mods["vllm.v1.attention.backends.turboquant_attn"].TurboQuantMetadata = _FakeTQMeta
    mods["vllm.v1.attention.backends.turboquant_attn"].TurboQuantMetadataBuilder = _FakeTQBuilder
    mods["vllm.v1.attention.backends.utils"].split_decodes_and_prefills = lambda cam, decode_threshold=1: (0, int(cam.seq_lens.shape[0]), 0, cam.num_actual_tokens)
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
    # Record `notset` BEFORE import_module so monkeypatch removes both sys.modules
    # entry and package attribute on teardown (no stub leakage into subsequent tests).
    monkeypatch.setitem(sys.modules, "manifold_kv.vllm_attn_backend", None)
    sys.modules.pop("manifold_kv.vllm_attn_backend", None)
    monkeypatch.setitem(_gkv_pkg.__dict__, "vllm_attn_backend", None)
    _gkv_pkg.__dict__.pop("vllm_attn_backend", None)
    monkeypatch.setitem(_mkv_pkg.__dict__, "vllm_attn_backend", None)
    _mkv_pkg.__dict__.pop("vllm_attn_backend", None)
    del had_gkv_vab_attr, had_vab_attr
    vab = importlib.import_module("manifold_kv.vllm_attn_backend")
    return vab, fwd_ctx, cur_cfg_box


def _causal_ref_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, sw: int | None = None) -> torch.Tensor:
    q_len, Hq, D = q.shape
    kv_len, Hk, _ = k.shape
    G = Hq // Hk
    kh = k.float().transpose(0, 1).repeat_interleave(G, dim=0)
    vh = v.float().transpose(0, 1).repeat_interleave(G, dim=0)
    qh = q.float().transpose(0, 1)
    logits = torch.bmm(qh, kh.transpose(1, 2)) * scale
    qp = torch.arange(kv_len - q_len, kv_len, device=q.device)[:, None]
    kp = torch.arange(kv_len, device=q.device)[None, :]
    mask = kp <= qp
    if sw is not None and sw > 0:
        mask = mask & (kp >= (qp - sw + 1))
    logits = logits.masked_fill(~mask.unsqueeze(0), float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    return torch.bmm(probs, vh).transpose(0, 1)


@pytest.mark.parametrize("use_gpu", [False, True])
def test_adversarial_p16_anchor_reuse_decode_verify_swa_and_b_ne_16(monkeypatch, use_gpu: bool):
    """Part 1: P=16 Anchor-Page poisoned anchor_dc_slab reuse across partial prefill,
    chunked completion, single-tok decode 0..63, q_len=5 spec-verify crossing 4k->4k+1
    with rejection+retry, SWA macro_period=1, B in {32,64,128} with ANCHOR_PAGE_16=1,
    and unsliced block_table / slot_mapping==-1 / num_adc_blks < num_kv_blks."""
    if use_gpu and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    dev = torch.device("cuda" if use_gpu else "cpu")
    torch.manual_seed(202701)

    from manifold_kv.vllm_ops import (
        ANCHOR_PAGE_SIZE,
        anchor_page_slot_size,
        build_rht_matrix,
        get_manifold_preset,
        manifold_anchor_page_dequant,
        manifold_anchor_page_store_batch,
        manifold_anchor_page_store_prefill_batch,
        manifold_paged_decode_attention,
        manifold_paged_verify_attention,
        manifold_store,
        slot_size,
    )

    P = ANCHOR_PAGE_SIZE
    Hq, Hk, D = 8, 2, 128
    scale = 1.0 / math.sqrt(D)
    preset = get_manifold_preset("manifold_4b4b")
    R = build_rht_matrix(D, dev)
    ss16 = anchor_page_slot_size(D, preset, page_size=P)

    # (a) Partial prefill (1..15) + (b) Chunked completion (10 + 12 crossing into follower 4k+1)
    # on a POISONED anchor_dc_slab (+500.0 & NaN)
    n_blks = 8
    kv = torch.zeros((n_blks, P, Hk, ss16), device=dev, dtype=torch.uint8)
    adc = torch.full((n_blks, Hk, 2, D), 500.0, device=dev, dtype=torch.float16)
    adc[0, 0, 0, 0] = float("nan")
    adc[4, 1, 1, 3] = float("nan")

    L_chunk = 22  # 10 + 12 (completes anchor blk 0 at 16, writes 6 toks to follower blk 1)
    k_seq = (torch.randn((64, Hk, D), device=dev, dtype=torch.bfloat16) + 0.6).contiguous()
    v_seq = (torch.randn((64, Hk, D), device=dev, dtype=torch.bfloat16) - 0.5).contiguous()
    bt = torch.tensor([[0, 1, 2, 3]], device=dev, dtype=torch.int32)

    # Chunk 1: partial 10 tokens in anchor blk 0 -> must zero adc[0] and gate=0
    sm1 = torch.arange(0, 10, device=dev, dtype=torch.int64)
    manifold_anchor_page_store_prefill_batch(
        k_seq[:10], v_seq[:10], kv, sm1,
        torch.full((10,), -1, device=dev, dtype=torch.int64),
        None, None, None, R, preset, adc,
        any_skip4=False,
        partial_anc_zero_phys=torch.tensor([0], device=dev, dtype=torch.int64),
    )
    assert torch.isfinite(adc[0]).all() and adc[0].abs().max().item() == 0.0
    k_dq1, v_dq1 = manifold_anchor_page_dequant(kv, bt[0], 10, D, R, preset, adc, out_dtype=torch.float32)
    assert torch.isfinite(k_dq1).all() and torch.isfinite(v_dq1).all()
    assert (k_dq1 - k_seq[:10].float()).norm() / k_seq[:10].float().norm() < 0.12

    # Chunk 2: tokens 10..21 completing anchor blk 0 at 16 and writing 6 toks to follower blk 1
    sm2 = torch.arange(10, L_chunk, device=dev, dtype=torch.int64)
    phys_ancs2 = torch.cat([
        torch.full((6,), -1, device=dev, dtype=torch.int64),
        torch.full((6,), 0, device=dev, dtype=torch.int64),
    ])
    manifold_anchor_page_store_prefill_batch(
        k_seq[10:L_chunk], v_seq[10:L_chunk], kv, sm2, phys_ancs2,
        None, None, None, R, preset, adc,
        any_skip4=False,
        completing_anc_phys=torch.tensor([0], device=dev, dtype=torch.int64),
        completing_anc_skip4=torch.tensor([True], device=dev, dtype=torch.bool),
    )
    assert torch.isfinite(adc[0]).all() and adc[0].abs().max().item() > 0.05
    k_dq2, v_dq2 = manifold_anchor_page_dequant(kv, bt[0], L_chunk, D, R, preset, adc, out_dtype=torch.float32)
    assert torch.isfinite(k_dq2).all() and torch.isfinite(v_dq2).all()
    assert (k_dq2 - k_seq[:L_chunk].float()).norm() / k_seq[:L_chunk].float().norm() < 0.12
    assert (v_dq2 - v_seq[:L_chunk].float()).norm() / v_seq[:L_chunk].float().norm() < 0.12

    # (c) Single-token decode 0..63 on POISONED anchor_dc_slab (+500 / NaN)
    kv_dec = torch.zeros((n_blks, P, Hk, ss16), device=dev, dtype=torch.uint8)
    adc_dec = torch.full((n_blks, Hk, 2, D), 500.0, device=dev, dtype=torch.float16)
    adc_dec[0, :, :, 0] = float("nan")
    for t in range(64):
        manifold_anchor_page_store_batch(
            k_seq[t : t + 1], v_seq[t : t + 1], kv_dec,
            torch.tensor([t], device=dev, dtype=torch.int64),
            None, R, preset, adc_dec,
            block_table=bt,
            seq_lens=torch.tensor([t + 1], device=dev, dtype=torch.int32),
            q_len=1,
        )
        if t == 0:
            assert torch.isfinite(adc_dec[0]).all() and adc_dec[0].abs().max().item() == 0.0
        if t == 15:
            # Anchor finalized at off_t == 15 from tokens 4..15 (skipping sinks 0..3)
            assert torch.isfinite(adc_dec[0]).all() and adc_dec[0].abs().max().item() > 0.05
    k_dq_d, v_dq_d = manifold_anchor_page_dequant(kv_dec, bt[0], 64, D, R, preset, adc_dec, out_dtype=torch.float32)
    assert torch.isfinite(k_dq_d).all() and torch.isfinite(v_dq_d).all()
    assert (k_dq_d - k_seq.float()).norm() / k_seq.float().norm() < 0.12
    assert (v_dq_d - v_seq.float()).norm() / v_seq.float().norm() < 0.12

    # (d) q_len=5 spec-verify crossing 4k -> 4k+1 (off_t=14,15,0,1,2) with poisoned draft rejection + retry
    kv_v = torch.zeros((n_blks, P, Hk, ss16), device=dev, dtype=torch.uint8)
    adc_v = torch.full((n_blks, Hk, 2, D), 500.0, device=dev, dtype=torch.float16)
    adc_v[0, 0, 0, 0] = float("nan")
    for t in range(14):
        manifold_anchor_page_store_batch(
            k_seq[t : t + 1], v_seq[t : t + 1], kv_v,
            torch.tensor([t], device=dev, dtype=torch.int64),
            None, R, preset, adc_v,
            block_table=bt, seq_lens=torch.tensor([t + 1], device=dev, dtype=torch.int32), q_len=1,
        )
    # Poisoned draft at pos 15..18 (rejected at 15!)
    k_bad = k_seq[14:19].clone()
    v_bad = v_seq[14:19].clone()
    k_bad[1:] = 800.0
    v_bad[1:] = -800.0
    manifold_anchor_page_store_batch(
        k_bad, v_bad, kv_v, torch.arange(14, 19, device=dev, dtype=torch.int64),
        None, R, preset, adc_v, block_table=bt,
        seq_lens=torch.tensor([19], device=dev, dtype=torch.int32), q_len=5,
    )
    # Reject 15..18, retry cleanly with real tokens 15..19 (still crosses 15 -> 16!)
    manifold_anchor_page_store_batch(
        k_seq[15:20], v_seq[15:20], kv_v, torch.arange(15, 20, device=dev, dtype=torch.int64),
        None, R, preset, adc_v, block_table=bt,
        seq_lens=torch.tensor([20], device=dev, dtype=torch.int32), q_len=5,
    )
    q_v = torch.randn((5, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25
    out_v = manifold_paged_verify_attention(
        q_v, kv_v, bt[0], 20, R, preset, scale, anchor_dc_slab=adc_v,
    )
    ref_v = _causal_ref_attn(q_v, k_seq[:20], v_seq[:20], scale)
    assert torch.isfinite(out_v).all()
    assert (out_v.float() - ref_v.float()).norm() / ref_v.float().norm() < 0.12

    # (e) SWA + P=16 (macro_period=1): nullify/poison block_table[0] after window slides
    kv_swa = torch.zeros((n_blks, P, Hk, ss16), device=dev, dtype=torch.uint8)
    adc_swa = torch.zeros((n_blks, Hk, 2, D), device=dev, dtype=torch.float16)
    for t in range(64):
        manifold_anchor_page_store_batch(
            k_seq[t : t + 1], v_seq[t : t + 1], kv_swa,
            torch.tensor([t], device=dev, dtype=torch.int64),
            None, R, preset, adc_swa, block_table=bt,
            seq_lens=torch.tensor([t + 1], device=dev, dtype=torch.int32),
            q_len=1, macro_period=1,
        )
    # Evict/poison anchor blk 0 after window=32 slides past it!
    bt_swa = bt.clone()
    bt_swa[0, 0] = -1
    adc_swa[0].fill_(float("nan"))
    q_swa = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25
    out_swa = manifold_paged_decode_attention(
        q_swa, kv_swa, bt_swa, torch.tensor([64], device=dev, dtype=torch.int32),
        R, preset, scale, sliding_window=32, anchor_dc_slab=adc_swa, macro_period=1,
    )
    ref_swa = _causal_ref_attn(q_swa, k_seq[:64], v_seq[:64], scale, sw=32)
    assert torch.isfinite(out_swa).all()
    assert (out_swa.float() - ref_swa.float()).norm() / ref_swa.float().norm() < 0.12

    # (f) Unsliced block_table (shape[0] > seq_lens.shape[0]) + slot_mapping==-1 + num_adc_blks < num_kv_blks
    adc_small = torch.full((4, Hk, 2, D), 3.0, device=dev, dtype=torch.float16)
    adc_0_snap = adc_small[0].clone()
    bt_big = torch.tensor([[0, 1, 2, 3], [5, 6, 7, 7], [5, 6, 7, 7]], device=dev, dtype=torch.int32)
    sm_pad = torch.tensor([-1, -1, -1, -1, -1], device=dev, dtype=torch.int64)
    manifold_anchor_page_store_batch(
        k_seq[:5], v_seq[:5], kv_v, sm_pad, None, R, preset, adc_small,
        block_table=bt_big[:1], seq_lens=torch.tensor([0], device=dev, dtype=torch.int32), q_len=5,
    )
    assert torch.equal(adc_small[0], adc_0_snap), "Padded slot_mapping==-1 must not overwrite anchor_dc_slab[0]"
    # Decode with phys_blk >= num_adc_blks must not OOB crash
    q_oob = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25
    out_oob = manifold_paged_decode_attention(
        q_oob, kv_v, bt_big[1:2], torch.tensor([16], device=dev, dtype=torch.int32),
        R, preset, scale, anchor_dc_slab=adc_small,
    )
    assert torch.isfinite(out_oob).all()

    # (g) VLLM_MANIFOLD_ANCHOR_PAGE_16=1 + block_size in {32, 64, 128} stays on inline-DC!
    vab, fwd_ctx, _ = _load_stubbed_vab_for_ops(monkeypatch)
    monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "1")
    for bs in (32, 64, 128):
        ss_b = slot_size(D, preset, block_size=bs)
        kv_b = torch.zeros((4, bs, Hk, ss_b), device=dev, dtype=torch.uint8).transpose(1, 2)
        impl_b = vab.ManifoldAttentionImpl(Hq, D, scale, Hk, kv_cache_dtype="manifold_4b4b")
        layer_b = torch.nn.Module()
        L_b = bs + 12
        k_b = (torch.randn((L_b, Hk, D), device=dev, dtype=torch.bfloat16) + 0.8).contiguous()
        v_b = (torch.randn((L_b, Hk, D), device=dev, dtype=torch.bfloat16) - 0.7).contiguous()
        q_b = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25
        bt_b = torch.tensor([[0, 1]], device=dev, dtype=torch.int32)
        meta_p = vab.ManifoldMetadata(
            seq_lens=torch.tensor([L_b], device=dev, dtype=torch.int32),
            slot_mapping=torch.arange(L_b, device=dev, dtype=torch.int64),
            block_table=bt_b,
            query_start_loc=torch.tensor([0, L_b], device=dev, dtype=torch.int32),
            num_actual_tokens=L_b, max_query_len=L_b, max_seq_len=L_b,
            is_prefill=True, use_anchor_page_16=False,
        )
        fwd_ctx.attn_metadata = meta_p
        impl_b.do_kv_cache_update(layer_b, k_b.reshape(L_b, -1), v_b.reshape(L_b, -1), kv_b, meta_p.slot_mapping)
        assert getattr(layer_b, "_mkv_anchor_dc_slab", None) is None
        meta_d = vab.ManifoldMetadata(
            seq_lens=torch.tensor([L_b], device=dev, dtype=torch.int32),
            slot_mapping=torch.tensor([L_b - 1], device=dev, dtype=torch.int64),
            block_table=bt_b,
            query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
            num_actual_tokens=1, max_query_len=1, max_seq_len=L_b,
            is_prefill=False, num_decodes=1, num_decode_tokens=1, use_anchor_page_16=False,
        )
        out_b = impl_b.forward(layer_b, q_b.reshape(1, -1), k_b[-1:].reshape(1, -1), v_b[-1:].reshape(1, -1), kv_b, meta_d).view(1, Hq, D)
        ref_b = _causal_ref_attn(q_b, k_b, v_b, scale)
        assert (out_b.float() - ref_b.float()).norm() / ref_b.float().norm() < 0.12


@pytest.mark.parametrize("block_size", [64, 32])
@pytest.mark.parametrize("use_gpu", [False, True])
def test_adversarial_b64_b32_mixed_subblock_kmu_vmu_reuse(block_size: int, use_gpu: bool):
    """Part 2: Recycle a block containing stale mu=+300 in KMU_OFF/VMU_OFF inside a mixed
    HAS_GATES=True batch (non-contiguous full subblock + partial subblock at off_t=0)
    and single-token decode at off_t=0 (both GPU Triton and CPU fallback)."""
    if use_gpu and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    dev = torch.device("cuda" if use_gpu else "cpu")
    torch.manual_seed(202702 + block_size)

    from manifold_kv.vllm_ops import (
        as_planar_subblocks,
        build_rht_matrix,
        dc_subblock_size,
        get_manifold_preset,
        manifold_dequant_kv,
        manifold_store,
        slot_size,
        subblock_layout,
    )

    Hk, D = 2, 128
    preset = get_manifold_preset("manifold_4b4b")
    sub_blk = dc_subblock_size(block_size)
    ss = slot_size(D, preset, block_size=block_size)
    R = build_rht_matrix(D, dev)
    kv = torch.zeros((4, block_size, Hk, ss), device=dev, dtype=torch.uint8)
    layout = subblock_layout(D, preset, sub_blk=sub_blk)

    # 1. Fill block 1 with full subblock having extreme mu = +300
    k_old = torch.full((sub_blk, Hk, D), 300.0, device=dev, dtype=torch.bfloat16)
    v_old = torch.full((sub_blk, Hk, D), -300.0, device=dev, dtype=torch.bfloat16)
    sm_old = torch.arange(block_size, block_size + sub_blk, device=dev, dtype=torch.int64)
    manifold_store(k_old, v_old, kv, sm_old, R, preset)
    kv4d = as_planar_subblocks(kv, sub_blk)
    kmu_old = kv4d[1, 0, :, layout["k_mu"][0] : layout["k_mu"][1]].contiguous().view(torch.float16)
    assert kmu_old.abs().max().item() > 50.0

    # 2. Mixed batch: non-contiguous full subblock on block 2 (forces HAS_GATES=True in planar store!)
    #    + partial 17-tok write (>= 4 toks) starting at off_t=0 on recycled block 1:
    #    Rule A computes exact partial DC (overwriting stale +300.0 with exact rotated mean!).
    n_part = 17
    perm_full = torch.randperm(sub_blk, device=dev, dtype=torch.int64) + 2 * block_size
    sm_part = torch.arange(block_size, block_size + n_part, device=dev, dtype=torch.int64)
    sm_mix = torch.cat([perm_full, sm_part], dim=0)
    k_mix = torch.randn((sub_blk + n_part, Hk, D), device=dev, dtype=torch.bfloat16) * 0.5
    v_mix = torch.randn((sub_blk + n_part, Hk, D), device=dev, dtype=torch.bfloat16) * 0.5
    manifold_store(k_mix, v_mix, kv, sm_mix, R, preset, contig_hint=False)

    kmu_rec = kv4d[1, 0, :, layout["k_mu"][0] : layout["k_mu"][1]].contiguous().view(torch.float16)
    vmu_rec = kv4d[1, 0, :, layout["v_mu"][0] : layout["v_mu"][1]].contiguous().view(torch.float16)
    exp_kmu = torch.matmul(k_mix[sub_blk:].float(), R.float()).mean(dim=0)
    exp_vmu = torch.matmul(v_mix[sub_blk:].float(), R.float()).mean(dim=0)
    assert torch.allclose(kmu_rec.float(), exp_kmu, atol=2e-2, rtol=2e-2), "Partial >=4 recycled block KMU_OFF must equal exact partial mean, not stale +300"
    assert torch.allclose(vmu_rec.float(), exp_vmu, atol=2e-2, rtol=2e-2), "Partial >=4 recycled block VMU_OFF must equal exact partial mean, not stale -300"

    ks_dq, vs_dq = manifold_dequant_kv(
        kv, torch.tensor([[1]], device=dev, dtype=torch.int32),
        torch.tensor([n_part], device=dev, dtype=torch.int32),
        D, R, preset, out_dtype=torch.float32,
    )
    assert (ks_dq[0] - k_mix[sub_blk:].float()).norm() / k_mix[sub_blk:].float().norm() < 0.12
    assert (vs_dq[0] - v_mix[sub_blk:].float()).norm() / v_mix[sub_blk:].float().norm() < 0.12

    # 2b. Partial < 4 tokens (3 toks) at off_t=0 on recycled block 1 (re-poisoned with +300) must zero KMU/VMU
    manifold_store(k_old, v_old, kv, sm_old, R, preset)
    assert kv4d[1, 0, :, layout["k_mu"][0] : layout["k_mu"][1]].contiguous().view(torch.float16).abs().max().item() > 50.0
    sm_small = torch.cat([perm_full, torch.arange(block_size, block_size + 3, device=dev, dtype=torch.int64)], dim=0)
    k_small = torch.randn((sub_blk + 3, Hk, D), device=dev, dtype=torch.bfloat16) * 0.5
    v_small = torch.randn((sub_blk + 3, Hk, D), device=dev, dtype=torch.bfloat16) * 0.5
    manifold_store(k_small, v_small, kv, sm_small, R, preset, contig_hint=False)
    kmu_sm = kv4d[1, 0, :, layout["k_mu"][0] : layout["k_mu"][1]].contiguous().view(torch.float16)
    vmu_sm = kv4d[1, 0, :, layout["v_mu"][0] : layout["v_mu"][1]].contiguous().view(torch.float16)
    assert kmu_sm.abs().max().item() == 0.0, "Recycled <4-tok partial subblock KMU_OFF was not zeroed in mixed HAS_GATES=True batch"
    assert vmu_sm.abs().max().item() == 0.0, "Recycled <4-tok partial subblock VMU_OFF was not zeroed in mixed HAS_GATES=True batch"

    # 3. Single-token decode at off_t=0 on recycled block 2 (which just had full DC mu!)
    k_1 = torch.randn((1, Hk, D), device=dev, dtype=torch.bfloat16) * 0.5
    v_1 = torch.randn((1, Hk, D), device=dev, dtype=torch.bfloat16) * 0.5
    manifold_store(k_1, v_1, kv, torch.tensor([2 * block_size], device=dev, dtype=torch.int64), R, preset)
    kmu_2 = kv4d[2, 0, :, layout["k_mu"][0] : layout["k_mu"][1]].contiguous().view(torch.float16)
    assert kmu_2.abs().max().item() == 0.0


def test_adversarial_exact_sinks_1tok_reuse_chunked_lru_and_cg_verify(monkeypatch):
    """Part 3: Exact BF16 sink reuse on 1-tok prompt, chunked <4 after eviction,
    active-request LRU protection under churn, and CG UNIFORM_BATCH replay (past_len=0 and 2)."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(202703)
    vab, fwd_ctx, cur_cfg_box = _load_stubbed_vab_for_ops(monkeypatch)
    monkeypatch.setenv("VLLM_MANIFOLD_SINK_SLOTS", "4")
    monkeypatch.delenv("VLLM_MANIFOLD_DUAL_BAND_DC", raising=False)

    from manifold_kv.vllm_ops import anchor_page_slot_size

    Hq, Hk, D, P = 8, 2, 128, 16
    scale = 1.0 / math.sqrt(D)
    num_blocks = 16
    ss16 = anchor_page_slot_size(D, "manifold_4b4b", page_size=P)
    kv = torch.zeros((num_blocks, P, Hk, ss16), device=dev, dtype=torch.uint8).transpose(1, 2)
    impl = vab.ManifoldAttentionImpl(Hq, D, scale, Hk, kv_cache_dtype="manifold_4b4b")
    layer = torch.nn.Module()

    # 1. Request A (len=16) populates blk0=2 with extreme +200 sinks
    k_a = torch.full((16, Hk, D), 200.0, device=dev, dtype=torch.bfloat16)
    v_a = torch.full((16, Hk, D), -200.0, device=dev, dtype=torch.bfloat16)
    q_a = torch.randn((16, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25
    bt_a = torch.tensor([[2]], device=dev, dtype=torch.int32)
    meta_a = vab.ManifoldMetadata(
        seq_lens=torch.tensor([16], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(2 * P, 3 * P, device=dev, dtype=torch.int64),
        block_table=bt_a, query_start_loc=torch.tensor([0, 16], device=dev, dtype=torch.int32),
        num_actual_tokens=16, max_query_len=16, max_seq_len=16, is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, 16], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([16], dtype=torch.int32), use_anchor_page_16=True,
    )
    fwd_ctx.attn_metadata = meta_a
    impl.do_kv_cache_update(layer, k_a.reshape(16, -1), v_a.reshape(16, -1), kv, meta_a.slot_mapping)
    _ = impl.forward(layer, q_a.reshape(16, -1), k_a.reshape(16, -1), v_a.reshape(16, -1), kv, meta_a)
    assert 2 in layer._mkv_blk_to_sink_map

    # Request B reuses blk0=2 starting with a 1-tok prompt (q_len=1 -> _decode_attention) and decodes 1..10
    k_b = torch.randn((10, Hk, D), device=dev, dtype=torch.bfloat16) * 0.5
    v_b = torch.randn((10, Hk, D), device=dev, dtype=torch.bfloat16) * 0.5
    q_b = torch.randn((10, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25
    for t in range(10):
        meta_b = vab.ManifoldMetadata(
            seq_lens=torch.tensor([t + 1], device=dev, dtype=torch.int32),
            slot_mapping=torch.tensor([2 * P + t], device=dev, dtype=torch.int64),
            block_table=bt_a, query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
            num_actual_tokens=1, max_query_len=1, max_seq_len=t + 1,
            is_prefill=False, num_decodes=1, num_decode_tokens=1, use_anchor_page_16=True,
        )
        fwd_ctx.attn_metadata = meta_b
        impl.do_kv_cache_update(layer, k_b[t : t + 1].reshape(1, -1), v_b[t : t + 1].reshape(1, -1), kv, meta_b.slot_mapping)
        out_t = impl.forward(layer, q_b[t : t + 1].reshape(1, -1), k_b[t : t + 1].reshape(1, -1), v_b[t : t + 1].reshape(1, -1), kv, meta_b).view(1, Hq, D)
        ref_t = _causal_ref_attn(q_b[t : t + 1], k_b[: t + 1], v_b[: t + 1], scale)
        assert (out_t.float() - ref_t.float()).norm() / ref_t.float().norm() < 0.15, f"Step {t}: stale Request A sink leaked into 1-tok reused blk0!"

    # 2. Chunked <4 after eviction: Chunk 1 (q_len=2 on blk0=3) -> evict blk0=3 -> Chunk 2 (q_len=10, cached_r=2)
    k_c = torch.randn((12, Hk, D), device=dev, dtype=torch.bfloat16) * 0.5
    v_c = torch.randn((12, Hk, D), device=dev, dtype=torch.bfloat16) * 0.5
    q_c = torch.randn((12, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25
    bt_c = torch.tensor([[3]], device=dev, dtype=torch.int32)
    meta_c1 = vab.ManifoldMetadata(
        seq_lens=torch.tensor([2], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(3 * P, 3 * P + 2, device=dev, dtype=torch.int64),
        block_table=bt_c, query_start_loc=torch.tensor([0, 2], device=dev, dtype=torch.int32),
        num_actual_tokens=2, max_query_len=2, max_seq_len=2, is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, 2], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([2], dtype=torch.int32), use_anchor_page_16=True,
    )
    fwd_ctx.attn_metadata = meta_c1
    impl.do_kv_cache_update(layer, k_c[:2].reshape(2, -1), v_c[:2].reshape(2, -1), kv, meta_c1.slot_mapping)
    _ = impl.forward(layer, q_c[:2].reshape(2, -1), k_c[:2].reshape(2, -1), v_c[:2].reshape(2, -1), kv, meta_c1)
    impl._evict_sink_block(layer, 3)  # Simulate sink eviction before Chunk 2 arrives!
    meta_c2 = vab.ManifoldMetadata(
        seq_lens=torch.tensor([12], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(3 * P + 2, 3 * P + 12, device=dev, dtype=torch.int64),
        block_table=bt_c, query_start_loc=torch.tensor([0, 10], device=dev, dtype=torch.int32),
        num_actual_tokens=10, max_query_len=10, max_seq_len=12, is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, 10], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([12], dtype=torch.int32), use_anchor_page_16=True,
    )
    fwd_ctx.attn_metadata = meta_c2
    impl.do_kv_cache_update(layer, k_c[2:].reshape(10, -1), v_c[2:].reshape(10, -1), kv, meta_c2.slot_mapping)
    _ = impl.forward(layer, q_c[2:].reshape(10, -1), k_c[2:].reshape(10, -1), v_c[2:].reshape(10, -1), kv, meta_c2)
    assert 3 not in layer._mkv_blk_to_sink_map, "Evicted blk0 must not be half-reallocated at cached_r=2"
    meta_cd = vab.ManifoldMetadata(
        seq_lens=torch.tensor([12], device=dev, dtype=torch.int32),
        slot_mapping=torch.tensor([3 * P + 11], device=dev, dtype=torch.int64),
        block_table=bt_c, query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        num_actual_tokens=1, max_query_len=1, max_seq_len=12,
        is_prefill=False, num_decodes=1, num_decode_tokens=1, use_anchor_page_16=True,
    )
    out_cd = impl.forward(layer, q_c[-1:].reshape(1, -1), k_c[-1:].reshape(1, -1), v_c[-1:].reshape(1, -1), kv, meta_cd).view(1, Hq, D)
    ref_cd = _causal_ref_attn(q_c[-1:], k_c, v_c, scale)
    assert (out_cd.float() - ref_cd.float()).norm() / ref_cd.float().norm() < 0.15

    # 3. Active-request LRU protection under 2*sink_slots churn
    s_long = impl._alloc_sink_slot(layer, 10, protected={10, 11})
    s_apc = impl._alloc_sink_slot(layer, 11, protected={10, 11})
    assert s_long >= 0 and s_apc >= 0
    for churn_blk in range(12, 12 + 8):
        if churn_blk >= layer._mkv_blk_to_sink.shape[0]:
            impl._ensure_sink_map(layer, churn_blk + 1, dev)
        impl._alloc_sink_slot(layer, churn_blk, protected={10, 11})
    assert layer._mkv_blk_to_sink_map.get(10) == s_long
    assert layer._mkv_blk_to_sink_map.get(11) == s_apc

    # 4. CG UNIFORM_BATCH verify (q_len=5) at past_len=0 (reused blk0=2) and past_len=2
    if dev.type == "cuda":
        k_cg = torch.randn((7, Hk, D), device=dev, dtype=torch.bfloat16) * 0.5
        v_cg = torch.randn((7, Hk, D), device=dev, dtype=torch.bfloat16) * 0.5
        q_cg = torch.randn((7, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25
        # Allocate sink slot for blk0=4, poison it with +300
        s4 = impl._alloc_sink_slot(layer, 4)
        layer._mkv_sink_k[s4].fill_(300.0)
        layer._mkv_sink_v[s4].fill_(-300.0)
        bt4 = torch.tensor([[4]], device=dev, dtype=torch.int32)
        sl_cg = torch.tensor([5], device=dev, dtype=torch.int32)
        sm_cg = torch.arange(4 * P, 4 * P + 5, device=dev, dtype=torch.int64)
        q_in_cg = q_cg[:5].reshape(5, -1).clone()
        k_in_cg = k_cg[:5].reshape(5, -1).clone()
        v_in_cg = v_cg[:5].reshape(5, -1).clone()
        meta_cg = vab.ManifoldMetadata(
            seq_lens=sl_cg, slot_mapping=sm_cg, block_table=bt4,
            query_start_loc=torch.tensor([0, 5], device=dev, dtype=torch.int32),
            num_actual_tokens=5, max_query_len=5, max_seq_len=16, is_prefill=True,
            has_spec_decode=True, use_anchor_page_16=True, uniform_query_len=5,
        )
        fwd_ctx.attn_metadata = meta_cg
        # Warmup once outside capture
        impl.do_kv_cache_update(layer, k_in_cg, v_in_cg, kv, sm_cg)
        _ = impl.forward(layer, q_in_cg, k_in_cg, v_in_cg, kv, meta_cg)
        g = torch.cuda.CUDAGraph()
        out_cg_buf = torch.empty((5, Hq * D), device=dev, dtype=torch.bfloat16)
        with torch.cuda.graph(g):
            impl.do_kv_cache_update(layer, k_in_cg, v_in_cg, kv, sm_cg)
            impl.forward(layer, q_in_cg, k_in_cg, v_in_cg, kv, meta_cg, output=out_cg_buf)
        # Replay 1: past_len=0, seq_len=5 on poisoned sink blk0=4
        layer._mkv_sink_k[s4].fill_(300.0)
        layer._mkv_sink_v[s4].fill_(-300.0)
        sl_cg.fill_(5)
        sm_cg.copy_(torch.arange(4 * P, 4 * P + 5, device=dev, dtype=torch.int64))
        k_in_cg.copy_(k_cg[:5].reshape(5, -1))
        v_in_cg.copy_(v_cg[:5].reshape(5, -1))
        q_in_cg.copy_(q_cg[:5].reshape(5, -1))
        g.replay()
        torch.cuda.synchronize()
        ref_r1 = _causal_ref_attn(q_cg[:5], k_cg[:5], v_cg[:5], scale)
        assert (out_cg_buf.view(5, Hq, D).float() - ref_r1.float()).norm() / ref_r1.float().norm() < 0.15
        assert layer._mkv_blk_to_sink_map.get(4) == s4  # Zero Python/GPU sink_map drift!
        # Replay 2: past_len=2, seq_len=7 (overwrites positions 2..3 in sink_k[s4])
        layer._mkv_sink_k[s4, 2:].zero_()
        layer._mkv_sink_v[s4, 2:].zero_()
        sl_cg.fill_(7)
        sm_cg.copy_(torch.arange(4 * P + 2, 4 * P + 7, device=dev, dtype=torch.int64))
        k_in_cg.copy_(k_cg[2:7].reshape(5, -1))
        v_in_cg.copy_(v_cg[2:7].reshape(5, -1))
        q_in_cg.copy_(q_cg[2:7].reshape(5, -1))
        g.replay()
        torch.cuda.synchronize()
        ref_r2 = _causal_ref_attn(q_cg[2:7], k_cg[:7], v_cg[:7], scale)
        assert (out_cg_buf.view(5, Hq, D).float() - ref_r2.float()).norm() / ref_r2.float().norm() < 0.15


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return torch.nn.functional.cosine_similarity(
        a.float().reshape(-1), b.float().reshape(-1), dim=0
    ).item()


@pytest.mark.parametrize("use_gpu", [False, True])
def test_causal_dc_b64_high_bias_partial_prefill_decode_and_spec_verify(
    monkeypatch, use_gpu: bool
):
    """Causal DC Carry-Forward (B=64, high +300 K bias like Qwen2.5 L0, use_local_tail=False):
    1. Prefill 209 tokens (full blk0..blk2 + partial trailing blk3 tok 192..208) -> K_cos > 0.999,
       deq_vs_exact cos > 0.99 (no cos=0.55 collapse!).
    2. 100 decode steps (tok 209..308, crossing blk3->blk4 at 256) -> K_cos > 0.999, attn cos > 0.99.
    3. Advance to tok 317 then q_len=5 spec-verify crossing 64-tok boundary (tok 318..322,
       off_t=62,63,0,1,2) + rejection & retry at tok 320..324 -> zero GPU race, K_cos > 0.999,
       deq_vs_exact cos > 0.99!"""
    if use_gpu and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    dev = torch.device("cuda" if use_gpu else "cpu")
    torch.manual_seed(202711)
    vab, fwd_ctx, cur_cfg_box = _load_stubbed_vab_for_ops(monkeypatch)
    monkeypatch.delenv("VLLM_MANIFOLD_DUAL_BAND_DC", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_LOCAL_TAIL", raising=False)

    from manifold_kv.vllm_ops import as_planar_subblocks, subblock_layout

    Hq, Hk, D, B64 = 12, 2, 128, 64
    scale = 1.0 / math.sqrt(D)
    preset = get_manifold_preset("manifold_4b4b")
    ss = slot_size(D, preset, block_size=B64)
    num_blocks = 8
    kv_vllm = torch.zeros((num_blocks, B64, Hk, ss), device=dev, dtype=torch.uint8).transpose(1, 2)
    impl = vab.ManifoldAttentionImpl(Hq, D, scale, Hk, kv_cache_dtype="manifold_4b4b")
    layer = torch.nn.Module()

    # High-DC-bias keys (+300 K bias, -80 V bias) + unit-scale signal, mimicking Qwen2.5 L0
    L_tot = 326
    k_bias = torch.zeros((1, Hk, D), device=dev, dtype=torch.float32)
    k_bias[:, :, :16] = 300.0
    k_bias[:, :, 64:72] = -220.0
    v_bias = torch.zeros((1, Hk, D), device=dev, dtype=torch.float32)
    v_bias[:, :, :8] = -80.0
    k_all = (torch.randn((L_tot, Hk, D), device=dev) * 2.0 + k_bias).to(torch.bfloat16)
    v_all = (torch.randn((L_tot, Hk, D), device=dev) * 1.5 + v_bias).to(torch.bfloat16)
    q_all = (torch.randn((L_tot, Hq, D), device=dev) * 0.25).to(torch.bfloat16)
    # Non-trivial physical block mapping to catch any logical-vs-physical indexing bugs
    bt_list = [2, 5, 1, 6, 3, 7]
    bt = torch.tensor([bt_list], device=dev, dtype=torch.int32)

    def _slot(pos: int) -> int:
        return bt_list[pos // B64] * B64 + (pos % B64)

    # 1. Prefill 209 tokens (tok 0..208: blk0..2 full + blk3 partial 17 toks)
    L_pre = 209
    sm_pre = torch.tensor([_slot(p) for p in range(L_pre)], device=dev, dtype=torch.int64)
    meta_pre = vab.ManifoldMetadata(
        seq_lens=torch.tensor([L_pre], device=dev, dtype=torch.int32),
        slot_mapping=sm_pre,
        block_table=bt,
        query_start_loc=torch.tensor([0, L_pre], device=dev, dtype=torch.int32),
        num_actual_tokens=L_pre,
        max_query_len=L_pre,
        max_seq_len=L_pre,
        is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, L_pre], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([L_pre], dtype=torch.int32),
        use_local_tail=False,
    )
    fwd_ctx.attn_metadata = meta_pre
    impl.do_kv_cache_update(layer, k_all[:L_pre].reshape(L_pre, -1), v_all[:L_pre].reshape(L_pre, -1), kv_vllm, sm_pre)
    _ = impl.forward(layer, q_all[:L_pre].reshape(L_pre, -1), k_all[:L_pre].reshape(L_pre, -1), v_all[:L_pre].reshape(L_pre, -1), kv_vllm, meta_pre)

    # Verify partial blk3 K_cos > 0.999 and non-zero KMU_OFF
    kv_t = kv_vllm.transpose(1, 2)
    kv4d = as_planar_subblocks(kv_t, B64)
    lay = subblock_layout(D, preset, sub_blk=B64)
    kmu_b3 = kv4d[bt_list[3], 0, :, lay["k_mu"][0] : lay["k_mu"][1]].contiguous().view(torch.float16).clone()
    assert kmu_b3.abs().max().item() > 50.0, "Partial trailing blk3 must have exact DC populated"
    ks_p, vs_p = manifold_dequant_kv(
        kv_t, bt, torch.tensor([L_pre], device=dev, dtype=torch.int32), D, layer._tq_PiT, preset, out_dtype=torch.float32
    )
    assert _cos_sim(ks_p[0][192:L_pre], k_all[192:L_pre]) > 0.999

    # 2. 100 decode steps (tok 209..308, crossing blk3->blk4 at 256)
    min_attn_cos = 1.0
    for pos in range(L_pre, L_pre + 100):
        sl_now = pos + 1
        sm_d = torch.tensor([_slot(pos)], device=dev, dtype=torch.int64)
        meta_d = vab.ManifoldMetadata(
            seq_lens=torch.tensor([sl_now], device=dev, dtype=torch.int32),
            slot_mapping=sm_d,
            block_table=bt,
            query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
            num_actual_tokens=1,
            max_query_len=1,
            max_seq_len=sl_now,
            is_prefill=False,
            num_decodes=1,
            num_decode_tokens=1,
            use_local_tail=False,
        )
        fwd_ctx.attn_metadata = meta_d
        impl.do_kv_cache_update(layer, k_all[pos : pos + 1].reshape(1, -1), v_all[pos : pos + 1].reshape(1, -1), kv_vllm, sm_d)
        out_d = impl.forward(
            layer,
            q_all[pos : pos + 1].reshape(1, -1),
            k_all[pos : pos + 1].reshape(1, -1),
            v_all[pos : pos + 1].reshape(1, -1),
            kv_vllm,
            meta_d,
        ).view(1, Hq, D)
        if pos in (L_pre, 255, 256, 257, 280, L_pre + 99):
            ref_d = _causal_ref_attn(q_all[pos : pos + 1], k_all[:sl_now], v_all[:sl_now], scale)
            c = _cos_sim(out_d, ref_d)
            min_attn_cos = min(min_attn_cos, c)
    assert min_attn_cos > 0.99, f"Decode attention collapsed: min_cos={min_attn_cos:.4f}"
    # blk3 KMU_OFF must NOT have been overwritten at off_t=63 (pos=255), and blk4 must inherit it bit-exact!
    kmu_b3_after = kv4d[bt_list[3], 0, :, lay["k_mu"][0] : lay["k_mu"][1]].contiguous().view(torch.float16)
    kmu_b4 = kv4d[bt_list[4], 0, :, lay["k_mu"][0] : lay["k_mu"][1]].contiguous().view(torch.float16)
    assert torch.equal(kmu_b3_after, kmu_b3), "blk3 KMU_OFF was mutated during decode!"
    assert torch.equal(kmu_b4, kmu_b3), "blk4 did not inherit blk3 KMU_OFF bit-exact!"

    ks_309, vs_309 = manifold_dequant_kv(
        kv_t, bt, torch.tensor([L_pre + 100], device=dev, dtype=torch.int32), D, layer._tq_PiT, preset, out_dtype=torch.float32
    )
    assert _cos_sim(ks_309[0][192:256], k_all[192:256]) > 0.999
    assert _cos_sim(ks_309[0][256 : L_pre + 100], k_all[256 : L_pre + 100]) > 0.999

    # Advance tok 309..317 via single-tok decode so next 5-tok verify crosses blk4(62,63) -> blk5(0,1,2)
    for pos in range(L_pre + 100, 318):
        sm_d = torch.tensor([_slot(pos)], device=dev, dtype=torch.int64)
        meta_d = vab.ManifoldMetadata(
            seq_lens=torch.tensor([pos + 1], device=dev, dtype=torch.int32),
            slot_mapping=sm_d,
            block_table=bt,
            query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
            num_actual_tokens=1,
            max_query_len=1,
            max_seq_len=pos + 1,
            is_prefill=False,
            num_decodes=1,
            num_decode_tokens=1,
            use_local_tail=False,
        )
        fwd_ctx.attn_metadata = meta_d
        impl.do_kv_cache_update(layer, k_all[pos : pos + 1].reshape(1, -1), v_all[pos : pos + 1].reshape(1, -1), kv_vllm, sm_d)

    # 3. q_len=5 spec-verify Draft 1 crossing 64-tok boundary (pos 318..322: off_t=62,63,0,1,2)
    sm_v1 = torch.tensor([_slot(p) for p in range(318, 323)], device=dev, dtype=torch.int64)
    meta_v1 = vab.ManifoldMetadata(
        seq_lens=torch.tensor([323], device=dev, dtype=torch.int32),
        slot_mapping=sm_v1,
        block_table=bt,
        query_start_loc=torch.tensor([0, 5], device=dev, dtype=torch.int32),
        num_actual_tokens=5,
        max_query_len=5,
        max_seq_len=323,
        is_prefill=True,
        uniform_query_len=5,
        has_spec_decode=True,
        use_local_tail=False,
    )
    fwd_ctx.attn_metadata = meta_v1
    impl.do_kv_cache_update(layer, k_all[318:323].reshape(5, -1), v_all[318:323].reshape(5, -1), kv_vllm, sm_v1)
    out_v1 = impl.forward(layer, q_all[318:323].reshape(5, -1), k_all[318:323].reshape(5, -1), v_all[318:323].reshape(5, -1), kv_vllm, meta_v1).view(5, Hq, D)
    ref_v1 = _causal_ref_attn(q_all[318:323], k_all[:323], v_all[:323], scale)
    assert _cos_sim(out_v1, ref_v1) > 0.99
    kmu_b5 = kv4d[bt_list[5], 0, :, lay["k_mu"][0] : lay["k_mu"][1]].contiguous().view(torch.float16)
    assert torch.equal(kmu_b5, kmu_b4), "blk5 did not inherit blk4 KMU_OFF cleanly in q_len=5 verify"

    # Simulate spec rejection: reject draft tokens 320..322, retry NEW tokens at 320..324 (off_t=0..4 on blk5)!
    k_retry = (torch.randn((5, Hk, D), device=dev) * 2.0 + k_bias).to(torch.bfloat16)
    v_retry = (torch.randn((5, Hk, D), device=dev) * 1.5 + v_bias).to(torch.bfloat16)
    q_retry = (torch.randn((5, Hq, D), device=dev) * 0.25).to(torch.bfloat16)
    k_gold = torch.cat([k_all[:320], k_retry], dim=0)
    v_gold = torch.cat([v_all[:320], v_retry], dim=0)
    sm_v2 = torch.tensor([_slot(p) for p in range(320, 325)], device=dev, dtype=torch.int64)
    meta_v2 = vab.ManifoldMetadata(
        seq_lens=torch.tensor([325], device=dev, dtype=torch.int32),
        slot_mapping=sm_v2,
        block_table=bt,
        query_start_loc=torch.tensor([0, 5], device=dev, dtype=torch.int32),
        num_actual_tokens=5,
        max_query_len=5,
        max_seq_len=325,
        is_prefill=True,
        uniform_query_len=5,
        has_spec_decode=True,
        use_local_tail=False,
    )
    fwd_ctx.attn_metadata = meta_v2
    impl.do_kv_cache_update(layer, k_retry.reshape(5, -1), v_retry.reshape(5, -1), kv_vllm, sm_v2)
    out_v2 = impl.forward(layer, q_retry.reshape(5, -1), k_retry.reshape(5, -1), v_retry.reshape(5, -1), kv_vllm, meta_v2).view(5, Hq, D)
    ref_v2 = _causal_ref_attn(q_retry, k_gold, v_gold, scale)
    assert _cos_sim(out_v2, ref_v2) > 0.99
    ks_fin, vs_fin = manifold_dequant_kv(
        kv_t, bt, torch.tensor([325], device=dev, dtype=torch.int32), D, layer._tq_PiT, preset, out_dtype=torch.float32
    )
    assert _cos_sim(ks_fin[0][320:325], k_retry) > 0.999
    # Verify dequantized attention vs exact BF16 attention > 0.99 (no cos=0.55 collapse)
    ref_deq = _causal_ref_attn(q_retry[-1:], ks_fin[0].to(torch.bfloat16), vs_fin[0].to(torch.bfloat16), scale)
    assert _cos_sim(ref_deq, ref_v2[-1:]) > 0.99


@pytest.mark.parametrize("mode", ["b64", "p16"])
@pytest.mark.parametrize("use_gpu", [False, True])
def test_causal_dc_short_prompt_finalize_and_carry_forward(
    monkeypatch, mode: str, use_gpu: bool
):
    """Short prompt (<= 4 tokens) on B=64 and P=16 -> decode across blk0 -> blk1:
    - blk0 DC remains 0 through off_t = P - 2, finalizes at off_t == P - 1 with zero
      corruption to blk0 tokens (all encoded with g_t == 0).
    - blk1 (and blk4 on P=16) inherits real DC (K_cos > 0.999).
    - Also verifies q_len=5 verify crossing blk0 (P-2, P-1) -> blk1 (0, 1, 2) has zero race!"""
    if use_gpu and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    dev = torch.device("cuda" if use_gpu else "cpu")
    torch.manual_seed(202712 + (0 if mode == "b64" else 100))
    vab, fwd_ctx, _ = _load_stubbed_vab_for_ops(monkeypatch)
    monkeypatch.delenv("VLLM_MANIFOLD_DUAL_BAND_DC", raising=False)

    from manifold_kv.vllm_ops import (
        anchor_page_slot_size,
        as_planar_subblocks,
        manifold_anchor_page_dequant,
        subblock_layout,
    )

    Hq, Hk, D = 8, 2, 128
    P = 64 if mode == "b64" else 16
    is_p16 = mode == "p16"
    scale = 1.0 / math.sqrt(D)
    preset = get_manifold_preset("manifold_4b4b")
    ss = anchor_page_slot_size(D, preset, page_size=P) if is_p16 else slot_size(D, preset, block_size=P)
    num_blocks = 12

    k_bias = torch.zeros((1, Hk, D), device=dev, dtype=torch.float32)
    k_bias[:, :, :16] = 250.0
    v_bias = torch.zeros((1, Hk, D), device=dev, dtype=torch.float32)
    v_bias[:, :, :8] = -90.0

    # --- Subcase A: single-token decode across blk0 -> blk1 (+ blk4 for P=16) ---
    L_tot = P + 10 if not is_p16 else 4 * P + 6
    k_all = (torch.randn((L_tot, Hk, D), device=dev) * 2.0 + k_bias).to(torch.bfloat16)
    v_all = (torch.randn((L_tot, Hk, D), device=dev) * 1.5 + v_bias).to(torch.bfloat16)
    q_all = (torch.randn((L_tot, Hq, D), device=dev) * 0.25).to(torch.bfloat16)

    kv_vllm = torch.zeros((num_blocks, P, Hk, ss), device=dev, dtype=torch.uint8).transpose(1, 2)
    impl = vab.ManifoldAttentionImpl(Hq, D, scale, Hk, kv_cache_dtype="manifold_4b4b")
    layer = torch.nn.Module()
    bt_list = [2, 5, 1, 6, 3, 7]
    bt = torch.tensor([bt_list], device=dev, dtype=torch.int32)

    def _slot(pos: int) -> int:
        return bt_list[pos // P] * P + (pos % P)

    # Short 3-token prompt (<= 4 tokens!)
    L_short = 3
    sm0 = torch.tensor([_slot(p) for p in range(L_short)], device=dev, dtype=torch.int64)
    meta0 = vab.ManifoldMetadata(
        seq_lens=torch.tensor([L_short], device=dev, dtype=torch.int32),
        slot_mapping=sm0,
        block_table=bt,
        query_start_loc=torch.tensor([0, L_short], device=dev, dtype=torch.int32),
        num_actual_tokens=L_short,
        max_query_len=L_short,
        max_seq_len=L_short,
        is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, L_short], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([L_short], dtype=torch.int32),
        use_anchor_page_16=is_p16,
        use_local_tail=False,
    )
    fwd_ctx.attn_metadata = meta0
    impl.do_kv_cache_update(layer, k_all[:L_short].reshape(L_short, -1), v_all[:L_short].reshape(L_short, -1), kv_vllm, sm0)
    _ = impl.forward(layer, q_all[:L_short].reshape(L_short, -1), k_all[:L_short].reshape(L_short, -1), v_all[:L_short].reshape(L_short, -1), kv_vllm, meta0)

    kv_t = kv_vllm.transpose(1, 2)
    kv4d = as_planar_subblocks(kv_t, P)
    lay = None if is_p16 else subblock_layout(D, preset, sub_blk=P)

    def _get_blk_kmu(phys_b: int) -> torch.Tensor:
        if is_p16:
            return layer._mkv_anchor_dc_slab[phys_b, :, 0, :]
        return kv4d[phys_b, 0, :, lay["k_mu"][0] : lay["k_mu"][1]].contiguous().view(torch.float16)

    assert _get_blk_kmu(bt_list[0]).abs().max().item() == 0.0

    # Decode step-by-step across blk0 -> blk1 (and blk4 on P=16)
    for pos in range(L_short, L_tot):
        sm_d = torch.tensor([_slot(pos)], device=dev, dtype=torch.int64)
        meta_d = vab.ManifoldMetadata(
            seq_lens=torch.tensor([pos + 1], device=dev, dtype=torch.int32),
            slot_mapping=sm_d,
            block_table=bt,
            query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
            num_actual_tokens=1,
            max_query_len=1,
            max_seq_len=pos + 1,
            is_prefill=False,
            num_decodes=1,
            num_decode_tokens=1,
            use_anchor_page_16=is_p16,
            use_local_tail=False,
        )
        fwd_ctx.attn_metadata = meta_d
        impl.do_kv_cache_update(layer, k_all[pos : pos + 1].reshape(1, -1), v_all[pos : pos + 1].reshape(1, -1), kv_vllm, sm_d)
        if pos == P - 2:
            assert _get_blk_kmu(bt_list[0]).abs().max().item() == 0.0
        elif pos == P - 1:
            assert _get_blk_kmu(bt_list[0]).abs().max().item() > 50.0, "blk0 failed to finalize at off_t == P - 1"

    # Verify blk0 tokens NOT corrupted (g_t == 0) AND blk1 / blk4 inherited real DC!
    if is_p16:
        assert torch.equal(_get_blk_kmu(bt_list[4]), _get_blk_kmu(bt_list[0]))
        ks0, vs0 = manifold_anchor_page_dequant(
            kv_t, bt[0], L_tot, D, layer._tq_PiT, preset, layer._mkv_anchor_dc_slab, out_dtype=torch.float32
        )
    else:
        assert torch.equal(_get_blk_kmu(bt_list[1]), _get_blk_kmu(bt_list[0]))
        ks_dq, vs_dq = manifold_dequant_kv(
            kv_t, bt, torch.tensor([L_tot], device=dev, dtype=torch.int32), D, layer._tq_PiT, preset, out_dtype=torch.float32
        )
        ks0, vs0 = ks_dq[0], vs_dq[0]
    # blk0 tokens 0..P-1 stay accurate (no mu-add corruption!)
    assert _cos_sim(ks0[4:P], k_all[4:P]) > 0.99
    # blk1+ (and blk4+ on P=16) reconstruct with real DC carry-forward at K_cos > 0.999!
    assert _cos_sim(ks0[P:L_tot], k_all[P:L_tot]) > 0.999

    # --- Subcase B: q_len=5 verify crossing blk0 (off_t=P-2, P-1) -> blk1 (off_t=0, 1, 2) ---
    kv_v2 = torch.zeros((num_blocks, P, Hk, ss), device=dev, dtype=torch.uint8).transpose(1, 2)
    layer2 = torch.nn.Module()
    fwd_ctx.attn_metadata = meta0
    impl.do_kv_cache_update(layer2, k_all[:L_short].reshape(L_short, -1), v_all[:L_short].reshape(L_short, -1), kv_v2, sm0)
    for pos in range(L_short, P - 2):
        sm_d = torch.tensor([_slot(pos)], device=dev, dtype=torch.int64)
        meta_d = vab.ManifoldMetadata(
            seq_lens=torch.tensor([pos + 1], device=dev, dtype=torch.int32),
            slot_mapping=sm_d,
            block_table=bt,
            query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
            num_actual_tokens=1,
            max_query_len=1,
            max_seq_len=pos + 1,
            is_prefill=False,
            num_decodes=1,
            num_decode_tokens=1,
            use_anchor_page_16=is_p16,
            use_local_tail=False,
        )
        fwd_ctx.attn_metadata = meta_d
        impl.do_kv_cache_update(layer2, k_all[pos : pos + 1].reshape(1, -1), v_all[pos : pos + 1].reshape(1, -1), kv_v2, sm_d)
    # Now q_len=5 verify writes [P-2, P-1, P, P+1, P+2] in ONE call!
    sm_v = torch.tensor([_slot(p) for p in range(P - 2, P + 3)], device=dev, dtype=torch.int64)
    meta_v = vab.ManifoldMetadata(
        seq_lens=torch.tensor([P + 3], device=dev, dtype=torch.int32),
        slot_mapping=sm_v,
        block_table=bt,
        query_start_loc=torch.tensor([0, 5], device=dev, dtype=torch.int32),
        num_actual_tokens=5,
        max_query_len=5,
        max_seq_len=P + 3,
        is_prefill=True,
        uniform_query_len=5,
        has_spec_decode=True,
        use_anchor_page_16=is_p16,
        use_local_tail=False,
    )
    fwd_ctx.attn_metadata = meta_v
    impl.do_kv_cache_update(layer2, k_all[P - 2 : P + 3].reshape(5, -1), v_all[P - 2 : P + 3].reshape(5, -1), kv_v2, sm_v)
    kv2_t = kv_v2.transpose(1, 2)
    if is_p16:
        assert layer2._mkv_anchor_dc_slab[bt_list[0], :, 0, :].abs().max().item() > 50.0
        ks_v0, _ = manifold_anchor_page_dequant(
            kv2_t, bt[0], P + 3, D, layer2._tq_PiT, preset, layer2._mkv_anchor_dc_slab, out_dtype=torch.float32
        )
    else:
        kv2_4d = as_planar_subblocks(kv2_t, P)
        k0_v = kv2_4d[bt_list[0], 0, :, lay["k_mu"][0] : lay["k_mu"][1]].contiguous().view(torch.float16)
        k1_v = kv2_4d[bt_list[1], 0, :, lay["k_mu"][0] : lay["k_mu"][1]].contiguous().view(torch.float16)
        assert k0_v.abs().max().item() > 50.0 and torch.equal(k1_v, k0_v)
        ks_v, _ = manifold_dequant_kv(
            kv2_t, bt, torch.tensor([P + 3], device=dev, dtype=torch.int32), D, layer2._tq_PiT, preset, out_dtype=torch.float32
        )
        ks_v0 = ks_v[0]
    assert _cos_sim(ks_v0[P : P + 3], k_all[P : P + 3]) > 0.999


def test_resolve_text_config_vlm_hybrid_and_flat_mrope():
    """MTP BUG-1: multimodal VLM wrappers (config.text_config, get_text_config(),
    get_language_model().config) are detected as hybrid and flat M-RoPE
    rope_parameters are flagged non-standard."""
    import types
    import torch.nn as nn
    from manifold_kv.vllm_ops import (
        _detect_hybrid_attention_model,
        _extract_rope_info,
        _resolve_text_config,
        attach_manifold_qk_norm_weights,
    )

    class _Norm(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d))

    class _Attn(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.head_size = d

    class _Layer(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.attn = _Attn(d)
            self.q_norm = _Norm(d)
            self.k_norm = _Norm(d)

    # 1. Qwen3_5ForConditionalGeneration-like VLM (nested config.text_config)
    vlm = nn.Module()
    vlm.config = types.SimpleNamespace(
        model_type="qwen3_5",
        text_config=types.SimpleNamespace(
            layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            partial_rotary_factor=0.25,
            rope_parameters={
                "rope_theta": 10_000_000.0,
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
            },
        ),
    )
    vlm.layer0 = _Layer(256)
    assert _resolve_text_config(vlm) is vlm.config.text_config
    assert _detect_hybrid_attention_model(vlm) is True
    assert attach_manifold_qk_norm_weights(vlm) == 1
    assert getattr(vlm.layer0.attn, "_mkv_is_hybrid", False) is True
    assert vlm.layer0.attn._mkv_qk_norm[2] == 64
    rd, base, _, is_std = _extract_rope_info(vlm.layer0, vlm, 256)
    assert rd == 64 and base == 10_000_000.0 and is_std is False

    # 2. get_text_config()-only VLM
    vlm_gtc = nn.Module()
    tc2 = types.SimpleNamespace(layer_types=["mamba", "full_attention"])
    vlm_gtc.config = types.SimpleNamespace(get_text_config=lambda: tc2)
    assert _resolve_text_config(vlm_gtc) is tc2
    assert _detect_hybrid_attention_model(vlm_gtc) is True

    # 3. get_language_model()-only VLM
    vlm_glm = nn.Module()
    lm = nn.Module()
    lm.config = types.SimpleNamespace(hybrid_override_pattern="M*M*")
    vlm_glm.get_language_model = lambda: lm
    assert _resolve_text_config(vlm_glm) is lm.config
    assert _detect_hybrid_attention_model(vlm_glm) is True

    # 4. Pure dense LLM is NOT hybrid
    dense = nn.Module()
    dense.config = types.SimpleNamespace(layer_types=["full_attention"] * 4)
    assert _detect_hybrid_attention_model(dense) is False


def test_manifold_store_causal_fast_respects_eff_q_lt_sub_blk_in_cg(monkeypatch):
    """MTP BUG-2: manifold_store must NOT take use_causal_fast when eff_q >= sub_blk
    even if _is_graph_capturing() is True."""
    import manifold_kv.vllm_ops as vops
    from manifold_kv.vllm_ops import (
        as_planar_subblocks,
        build_rht_matrix,
        get_manifold_preset,
        manifold_dequant_kv,
        manifold_store,
        slot_size,
        subblock_layout,
    )

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    B_blk, Hk, D, preset = 64, 2, 64, get_manifold_preset("manifold_4b4b")
    ss = slot_size(D, preset, block_size=B_blk)
    kv = torch.zeros((4, B_blk, Hk, ss), device=dev, dtype=torch.uint8)
    R = build_rht_matrix(D, device=dev)

    g = torch.Generator(device="cpu").manual_seed(1234)
    k = torch.randn((B_blk, Hk, D), generator=g, dtype=torch.float32).to(dev) + 25.0
    v = torch.randn((B_blk, Hk, D), generator=g, dtype=torch.float32).to(dev) - 15.0
    sm = torch.arange(B_blk, device=dev, dtype=torch.int64)
    bt = torch.tensor([[0]], device=dev, dtype=torch.int32)
    sl = torch.tensor([B_blk], device=dev, dtype=torch.int32)

    monkeypatch.setattr(vops, "_is_graph_capturing", lambda d: True)
    fin_calls = []
    orig_fin = vops._manifold_subblock_finalize_dc_kernel
    monkeypatch.setattr(
        vops,
        "_manifold_subblock_finalize_dc_kernel",
        lambda *a, **kw: fin_calls.append((a, kw)),
    )
    # eff_q == sub_blk (64): must bypass use_causal_fast (no finalize kernel call,
    # race-free zero-DC CG fallback) and still reconstruct KV accurately.
    manifold_store(
        k, v, kv, sm, R, preset,
        block_table=bt, seq_lens=sl, q_len=B_blk, skip_sinks_blk0=True,
    )
    assert fin_calls == [], "eff_q == sub_blk wrongly entered use_causal_fast!"
    kv4d = as_planar_subblocks(kv, B_blk)
    lay = subblock_layout(D, preset, sub_blk=B_blk)
    k_mu = kv4d[0, 0, :, lay["k_mu"][0] : lay["k_mu"][1]].contiguous().view(torch.float16)
    assert k_mu.abs().max().item() == 0.0
    k_dq, v_dq = manifold_dequant_kv(kv, bt, sl, D, R, preset, out_dtype=torch.float32)
    assert _cos_sim(k_dq[0], k) > 0.99
    assert _cos_sim(v_dq[0], v) > 0.99


def test_finalize_completing_subs_skip4_only_on_s0():
    """MTP BUG-4: _finalize_completing_subs applies skip4=1 ONLY to s_idx == 0,
    preserving tokens 0..3 in DC mean for s_idx > 0 (both 2D M-RoPE positions
    and block_table+seq_lens fallback)."""
    from manifold_kv.vllm_ops import (
        as_planar_subblocks,
        build_rht_matrix,
        get_manifold_preset,
        manifold_store,
        slot_size,
        subblock_layout,
    )

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sub_blk, Hk, D, preset = 64, 2, 64, get_manifold_preset("manifold_4b4b")
    R = build_rht_matrix(D, device=dev)
    lay = subblock_layout(D, preset, sub_blk=sub_blk)

    # Case 1: block_size=64, block 1 completes s_idx=1 with 2D M-RoPE positions (3, N).
    # First 4 tokens carry inlier -2.5 signal (within 3x outlier guard); tokens 4..63 are +1.
    # Leave KMU/VMU == 0.0 before token 63 so _finalize_completing_subs actually runs:
    # if skip4 were wrongly set to 1 on s_idx=1, k_mu would be ~1.0; with skip4=0,
    # k_mu includes the 4 tokens -> mean ~ (4*(-2.5) + 60*1)/64 = 0.78125.
    ss64 = slot_size(D, preset, block_size=64)
    kv = torch.zeros((4, 64, Hk, ss64), device=dev, dtype=torch.uint8)
    k_s1 = torch.ones((64, Hk, D), device=dev, dtype=torch.float32)
    k_s1[:4] = -2.5
    v_s1 = torch.ones((64, Hk, D), device=dev, dtype=torch.float32)
    v_s1[:4] = -2.5
    sm_head = torch.arange(64, 68, device=dev, dtype=torch.int64)
    sm_mid = torch.arange(68, 127, device=dev, dtype=torch.int64)
    sm_last = torch.tensor([127], device=dev, dtype=torch.int64)
    pos_head_2d = torch.arange(64, 68, device=dev, dtype=torch.int64).unsqueeze(0).expand(3, -1).contiguous()
    pos_mid_2d = torch.arange(68, 127, device=dev, dtype=torch.int64).unsqueeze(0).expand(3, -1).contiguous()
    pos_last_2d = torch.tensor([127], device=dev, dtype=torch.int64).unsqueeze(0).expand(3, -1).contiguous()
    sink4 = torch.ones((4,), device=dev, dtype=torch.bool)
    manifold_store(
        k_s1[:4], v_s1[:4], kv, sm_head, R, preset,
        positions=pos_head_2d, sink_token_mask=sink4, skip_sinks_blk0=True,
    )
    manifold_store(
        k_s1[4:63], v_s1[4:63], kv, sm_mid, R, preset,
        positions=pos_mid_2d, skip_sinks_blk0=True,
    )
    kv4d = as_planar_subblocks(kv, 64)
    assert kv4d[1, 0, :, lay["k_mu"][0] : lay["k_mu"][1]].abs().max().item() == 0
    # Complete sub-block 1 with token 63 -> invokes _finalize_completing_subs
    manifold_store(
        k_s1[63:64], v_s1[63:64], kv, sm_last, R, preset,
        positions=pos_last_2d, skip_sinks_blk0=True,
    )
    k_mu_rot = kv4d[1, 0, :, lay["k_mu"][0] : lay["k_mu"][1]].contiguous().view(torch.float16).float()
    k_mu_orig = torch.matmul(k_mu_rot, R.T)
    assert k_mu_orig.mean().item() < 0.85, (
        f"s_idx=1 wrongly skipped tokens 0..3: k_mu_orig mean={k_mu_orig.mean().item():.3f}"
    )

    # Case 2: s_idx=0 completing with 2D M-RoPE positions MUST skip tokens 0..3 -> mean ~ 1.0
    kv0 = torch.zeros((4, 64, Hk, ss64), device=dev, dtype=torch.uint8)
    sm0_head = torch.arange(0, 4, device=dev, dtype=torch.int64)
    sm0_mid = torch.arange(4, 63, device=dev, dtype=torch.int64)
    sm0_last = torch.tensor([63], device=dev, dtype=torch.int64)
    pos0_head = torch.arange(0, 4, device=dev, dtype=torch.int64).unsqueeze(0).expand(3, -1).contiguous()
    pos0_mid = torch.arange(4, 63, device=dev, dtype=torch.int64).unsqueeze(0).expand(3, -1).contiguous()
    pos0_last = torch.tensor([63], device=dev, dtype=torch.int64).unsqueeze(0).expand(3, -1).contiguous()
    manifold_store(
        k_s1[:4], v_s1[:4], kv0, sm0_head, R, preset,
        positions=pos0_head, sink_token_mask=sink4, skip_sinks_blk0=True,
    )
    manifold_store(
        k_s1[4:63], v_s1[4:63], kv0, sm0_mid, R, preset,
        positions=pos0_mid, skip_sinks_blk0=True,
    )
    kv0_4d = as_planar_subblocks(kv0, 64)
    assert kv0_4d[0, 0, :, lay["k_mu"][0] : lay["k_mu"][1]].abs().max().item() == 0
    manifold_store(
        k_s1[63:64], v_s1[63:64], kv0, sm0_last, R, preset,
        positions=pos0_last, skip_sinks_blk0=True,
    )
    k0_mu_rot = kv0_4d[0, 0, :, lay["k_mu"][0] : lay["k_mu"][1]].contiguous().view(torch.float16).float()
    k0_mu_orig = torch.matmul(k0_mu_rot, R.T)
    assert abs(k0_mu_orig.mean().item() - 1.0) < 0.25, (
        f"s_idx=0 failed to skip sink tokens 0..3: k0_mu_orig mean={k0_mu_orig.mean().item():.3f}"
    )
