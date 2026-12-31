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

    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    monkeypatch.delitem(sys.modules, "manifold_kv.vllm_attn_backend", raising=False)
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
        assert b._local_tail_cap == 6  # 4 + min(4, 2)
        assert b._tail_slots == 6

    # Spec decode & auto-demote keep local tail ON even for 4b4b
    assert vab.ManifoldAttentionMetadataBuilder(kv_spec, ["l0"], _cfg("manifold_4b4b", max_seqs=4, spec=SimpleNamespace()), dev)._use_local_tail is True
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
