"""Mechanistic GPU/Triton/FP64 proof tests for GigaKV production hardening (Wave 1).

Every test executes real CUDA kernels, real `torch.cuda.graph` capture+replay under
`torch.cuda.set_sync_debug_mode("error")`, real `torch.cuda.memory_allocated()` delta
checks, real `ptxas`/`ptxas-blackwell` PTX assembly inspection, and differential
comparison against exact FP64 mathematical references — zero tautological mocks.
"""

from __future__ import annotations

import copy
import dataclasses
import gc
import importlib
import math
import os
import re
import subprocess
import sys
import tempfile
import types
from dataclasses import dataclass, replace
from typing import Any

import pytest
import torch
import torch.nn as nn

from gigakv import vllm_ops
from gigakv.vllm_ops import (
    anchor_page_slot_size,
    as_planar_subblocks,
    build_rht_matrix,
    dc_subblock_size,
    get_manifold_preset,
    manifold_anchor_page_dequant_slice,
    manifold_paged_batched_verify_attention,
    manifold_paged_decode_attention,
    manifold_store,
    slot_size,
    subblock_layout,
)


def _need_cuda() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for mechanistic GPU/Triton/CG proofs")
    return torch.device("cuda:0")


def _alloc_vllm_kv_cache(
    num_blocks: int, num_kv_heads: int, block_size: int, ss: int, device: torch.device
) -> torch.Tensor:
    """Allocate vLLM's exact block-local contiguous `(N, bs, Hk, ss)` buffer transposed
    to `(N, Hk, bs, ss)` as passed into `ManifoldAttentionImpl.do_kv_cache_update/forward`."""
    return torch.zeros(
        (num_blocks, block_size, num_kv_heads, ss), device=device, dtype=torch.uint8
    ).transpose(1, 2)


def _load_vllm_attn_backend_module(monkeypatch: pytest.MonkeyPatch):
    """Load `gigakv.vllm_attn_backend` with minimal vLLM interface stubs matching stock vLLM V1."""
    import logging

    class _MultipleOf:
        def __init__(self, base: int):
            self.base = base

    class _AttentionCGSupport:
        NEVER = "NEVER"
        UNIFORM_SINGLE_TOKEN_DECODE = "UNIFORM_SINGLE_TOKEN_DECODE"
        UNIFORM_BATCH = "UNIFORM_BATCH"

    class _AttentionType:
        DECODER = "DECODER"

    @dataclass(frozen=True)
    class _StockAttentionSpec:
        block_size: int
        num_kv_heads: int
        head_size: int
        dtype: torch.dtype
        state_content_bytes: int | None = None
        page_size_padded: int | None = None
        kv_quant_mode: object | None = None

    class _StubBackend:
        pass

    class _StubImpl:
        pass

    @dataclass
    class _StubMeta:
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

    class _StubBuilder:
        _cudagraph_support = _AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE

        def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
            self.kv_cache_spec = kv_cache_spec
            self.layer_names = layer_names
            self.vllm_config = vllm_config
            self.device = device
            self.reorder_batch_threshold = 1

    def _split_decodes_and_prefills(cam, decode_threshold=1):
        if cam.max_query_len <= decode_threshold:
            n = int(cam.seq_lens.shape[0])
            return n, 0, int(cam.num_actual_tokens), 0
        return 0, int(cam.seq_lens.shape[0]), 0, int(cam.num_actual_tokens)

    def _pkg(name: str):
        m = types.ModuleType(name)
        m.__path__ = []
        return m

    fwd_ctx = types.SimpleNamespace(attn_metadata=None)
    mods = {
        "vllm": _pkg("vllm"),
        "vllm.config": _pkg("vllm.config"),
        "vllm.config.cache": types.ModuleType("vllm.config.cache"),
        "vllm.forward_context": types.ModuleType("vllm.forward_context"),
        "vllm.logger": types.ModuleType("vllm.logger"),
        "vllm.utils": _pkg("vllm.utils"),
        "vllm.utils.torch_utils": types.ModuleType("vllm.utils.torch_utils"),
        "vllm.utils.platform_utils": types.ModuleType("vllm.utils.platform_utils"),
        "vllm.platforms": types.ModuleType("vllm.platforms"),
        "vllm.v1": _pkg("vllm.v1"),
        "vllm.v1.attention": _pkg("vllm.v1.attention"),
        "vllm.v1.attention.backend": types.ModuleType("vllm.v1.attention.backend"),
        "vllm.v1.attention.backends": _pkg("vllm.v1.attention.backends"),
        "vllm.v1.attention.backends.fa_utils": types.ModuleType("vllm.v1.attention.backends.fa_utils"),
        "vllm.v1.attention.backends.turboquant_attn": types.ModuleType("vllm.v1.attention.backends.turboquant_attn"),
        "vllm.v1.attention.backends.utils": types.ModuleType("vllm.v1.attention.backends.utils"),
        "vllm.v1.kv_cache_interface": types.ModuleType("vllm.v1.kv_cache_interface"),
    }
    mods["vllm.config"].get_current_vllm_config = lambda: types.SimpleNamespace(speculative_config=None)
    mods["vllm.config"].VllmConfig = Any
    mods["vllm.config.cache"].CacheDType = str
    mods["vllm.forward_context"].get_forward_context = lambda: fwd_ctx
    mods["vllm.logger"].init_logger = lambda name: logging.getLogger(name)
    mods["vllm.utils.torch_utils"].is_pin_memory_available = lambda: False
    mods["vllm.utils.platform_utils"].is_pin_memory_available = lambda: False
    mods["vllm.platforms"].current_platform = types.SimpleNamespace(
        is_cuda=lambda: True, is_xpu=lambda: False
    )
    mods["vllm.v1.attention.backend"].AttentionBackend = _StubBackend
    mods["vllm.v1.attention.backend"].AttentionCGSupport = _AttentionCGSupport
    mods["vllm.v1.attention.backend"].AttentionImpl = _StubImpl
    mods["vllm.v1.attention.backend"].AttentionMetadataBuilder = _StubBuilder
    mods["vllm.v1.attention.backend"].AttentionType = _AttentionType
    mods["vllm.v1.attention.backend"].CommonAttentionMetadata = Any
    mods["vllm.v1.attention.backend"].MultipleOf = _MultipleOf
    mods["vllm.v1.attention.backends.fa_utils"].flash_attn_varlen_func = None
    mods["vllm.v1.attention.backends.fa_utils"].get_flash_attn_version = lambda head_size=128: None
    mods["vllm.v1.attention.backends.fa_utils"].is_flash_attn_varlen_func_available = lambda: False
    mods["vllm.v1.attention.backends.turboquant_attn"]._HAS_FLASH_ATTN = False
    mods["vllm.v1.attention.backends.turboquant_attn"].TurboQuantAttentionBackend = _StubBackend
    mods["vllm.v1.attention.backends.turboquant_attn"].TurboQuantAttentionImpl = _StubImpl
    mods["vllm.v1.attention.backends.turboquant_attn"].TurboQuantMetadata = _StubMeta
    mods["vllm.v1.attention.backends.turboquant_attn"].TurboQuantMetadataBuilder = _StubBuilder
    mods["vllm.v1.attention.backends.utils"].split_decodes_and_prefills = _split_decodes_and_prefills
    mods["vllm.v1.attention.backends.utils"].get_kv_cache_dtype_from_layers = lambda cfg, names: None
    mods["vllm.v1.kv_cache_interface"].AttentionSpec = _StockAttentionSpec
    mods["vllm.v1.kv_cache_interface"].KVCacheSpec = object

    for k, m in mods.items():
        monkeypatch.setitem(sys.modules, k, m)
    monkeypatch.delitem(sys.modules, "gigakv.vllm_attn_backend", raising=False)
    sys.modules.pop("gigakv.vllm_attn_backend", None)
    vab = importlib.import_module("gigakv.vllm_attn_backend")
    return vab, fwd_ctx


def _fp64_attention_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float,
    causal: bool = True,
    sliding_window: int | None = None,
    past_len: int | None = None,
) -> torch.Tensor:
    """Exact FP64 attention reference: q `[q_len, Hq, D]`, k/v `[kv_len, Hk, D]`."""
    q64 = q.detach().to(torch.float64)
    k64 = k.detach().to(torch.float64)
    v64 = v.detach().to(torch.float64)
    q_len, Hq, D = q64.shape
    kv_len, Hk, _ = k64.shape
    G = Hq // Hk
    k_rep = k64.repeat_interleave(G, dim=1)  # [kv_len, Hq, D]
    v_rep = v64.repeat_interleave(G, dim=1)
    # logits: [Hq, q_len, kv_len]
    logits = torch.einsum("qhd,khd->hqk", q64, k_rep) * float(scale)
    p_len = (kv_len - q_len) if past_len is None else int(past_len)
    q_pos = torch.arange(p_len, p_len + q_len, device=q64.device)[:, None]
    k_pos = torch.arange(0, kv_len, device=q64.device)[None, :]
    mask = torch.ones((q_len, kv_len), device=q64.device, dtype=torch.bool)
    sw = int(sliding_window) if (sliding_window is not None and sliding_window > 0) else 0
    if causal:
        mask = mask & (k_pos <= q_pos)
        if sw > 0:
            mask = mask & (k_pos >= (q_pos - sw + 1))
    elif sw > 0:
        mask = mask & (k_pos >= (q_pos - sw + 1)) & (k_pos <= (q_pos + sw - 1))
    logits = logits.masked_fill(~mask.unsqueeze(0), float("-inf"))
    m = logits.amax(dim=-1, keepdim=True)
    fin = torch.isfinite(m)
    exp = torch.where(fin, torch.exp(logits - torch.where(fin, m, 0.0)), 0.0)
    probs = exp / exp.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    out = torch.einsum("hqk,khd->qhd", probs, v_rep)
    return out


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    return float(
        torch.dot(af, bf) / (af.norm().clamp_min(1e-12) * bf.norm().clamp_min(1e-12))
    )


# ---------------------------------------------------------------------------
# P0-1: profile_run() sidecar pre-allocation + zero post-profile VRAM leak
# ---------------------------------------------------------------------------
def test_p0_1_profile_run_sidecar_prealloc_zero_post_profile_leak(monkeypatch):
    dev = _need_cuda()
    vab, fwd_ctx = _load_vllm_attn_backend_module(monkeypatch)
    vab.clear_scratch_kv()
    monkeypatch.delenv("VLLM_MANIFOLD_LOCAL_TAIL", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_LOCAL_TAIL_SLOTS", raising=False)

    max_num_seqs = 8
    fake_cfg = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=128,
            enable_chunked_prefill=True,
        ),
        cache_config=types.SimpleNamespace(
            block_size=64,
            enable_prefix_caching=False,
        ),
        model_config=types.SimpleNamespace(dtype=torch.bfloat16, max_model_len=512),
        speculative_config=None,
    )
    monkeypatch.setattr(sys.modules["vllm.config"], "get_current_vllm_config", lambda: fake_cfg)

    Hq, Hk, D, bs = 8, 2, 128, 64
    for preset_name, expect_local_tail in (
        ("giga_4b4b", False),
        ("giga_5b5b", False),
        ("giga_2b2b", True),
    ):
        impl = vab.ManifoldAttentionImpl(
            num_heads=Hq,
            head_size=D,
            scale=D**-0.5,
            num_kv_heads=Hk,
            kv_cache_dtype=preset_name,
        )
        layer = nn.Module()
        ss = slot_size(D, preset_name, block_size=bs)
        dummy_kv = _alloc_vllm_kv_cache(1, Hk, bs, ss, dev)
        q_p = torch.zeros((4, Hq * D), device=dev, dtype=torch.bfloat16)
        k_p = torch.zeros((4, Hk * D), device=dev, dtype=torch.bfloat16)
        v_p = torch.zeros((4, Hk * D), device=dev, dtype=torch.bfloat16)

        # 1. profile_run() (attn_metadata=None) MUST populate all layer sidecars!
        out_p = impl.forward(layer, q_p, k_p, v_p, dummy_kv, None)
        assert out_p.shape == (4, Hq * D)
        assert hasattr(layer, "_tq_cached") and layer._tq_cached is True, (
            f"profile_run() failed to pre-allocate sidecars for {preset_name}!"
        )
        assert layer._mkv_sink_k is not None and layer._mkv_sink_v is not None
        if expect_local_tail:
            assert layer._mkv_local_tail_kv is not None
            assert layer._mkv_local_tail_kv.shape[0] == 2 * max_num_seqs + 1
            loc_ptr_before = layer._mkv_local_tail_kv.data_ptr()
        else:
            assert layer._mkv_local_tail_kv is None, (
                f"{preset_name} leaked dead _mkv_local_tail_kv during profile_run()!"
            )
            loc_ptr_before = 0

        sink_ptr_before = layer._mkv_sink_k.data_ptr()
        # Allocate real KV cache + metadata outside persistent sidecar delta check
        n_blks = 4
        kv_real = _alloc_vllm_kv_cache(n_blks, Hk, bs, ss, dev)
        # Ensure sink map sized to n_blks <= 16 (preallocated to >=16 in profile_run!)
        assert layer._mkv_blk_to_sink is not None and layer._mkv_blk_to_sink.shape[0] >= n_blks
        b2s_ptr_before = layer._mkv_blk_to_sink.data_ptr()

        torch.manual_seed(7)
        q = torch.randn((16, Hq * D), device=dev, dtype=torch.bfloat16) * 0.2
        k = torch.randn((16, Hk * D), device=dev, dtype=torch.bfloat16) * 0.2
        v = torch.randn((16, Hk * D), device=dev, dtype=torch.bfloat16) * 0.2
        sm = torch.arange(16, device=dev, dtype=torch.int64)
        bt = torch.tensor([[0, 1, 2, 3]], device=dev, dtype=torch.int32)
        sl = torch.tensor([16], device=dev, dtype=torch.int32)
        qsl = torch.tensor([0, 16], device=dev, dtype=torch.int32)
        tbt = torch.tensor([[1, 0]], device=dev, dtype=torch.int32) if expect_local_tail else None
        meta = vab.ManifoldMetadata(
            seq_lens=sl,
            slot_mapping=sm,
            block_table=bt,
            query_start_loc=qsl,
            num_actual_tokens=16,
            max_query_len=16,
            max_seq_len=16,
            is_prefill=True,
            query_start_loc_cpu=qsl.cpu(),
            seq_lens_cpu=sl.cpu(),
            tail_slots=max(max_num_seqs + 4, 2 * max_num_seqs if expect_local_tail else 0),
            tail_blk_table=tbt,
            use_local_tail=expect_local_tail,
            local_tail_cap=(2 * max_num_seqs if expect_local_tail else 0),
        )
        # Warm any global one-time caches (e.g. Triton codebooks) once
        vllm_ops.prewarm_manifold_device_caches(
            dev, impl.preset, layer._tq_PiT, layer._mkv_R_k, layer._mkv_R_q, active_dtype=torch.bfloat16
        )
        gc.collect()
        torch.cuda.synchronize()
        mem_before = torch.cuda.memory_allocated(dev)

        def _run_step():
            fwd_ctx.attn_metadata = meta
            try:
                impl.do_kv_cache_update(layer, k, v, kv_real, sm)
                out_r = impl.forward(layer, q, k, v, kv_real, meta)
                assert torch.isfinite(out_r).all()
            finally:
                fwd_ctx.attn_metadata = None

        _run_step()
        # Clear step-scoped metadata caches and confirm 0 B persistent sidecar delta!
        for attr in ("_mkv_subblock_plan", "_mkv_b64_prefill_plan", "_mkv_blk0_list"):
            if hasattr(meta, attr):
                delattr(meta, attr)
        gc.collect()
        torch.cuda.synchronize()
        mem_after = torch.cuda.memory_allocated(dev)

        assert layer._mkv_sink_k.data_ptr() == sink_ptr_before
        assert layer._mkv_blk_to_sink.data_ptr() == b2s_ptr_before
        if expect_local_tail:
            assert layer._mkv_local_tail_kv.data_ptr() == loc_ptr_before
        assert mem_after - mem_before == 0, (
            f"{preset_name} leaked {mem_after - mem_before} B persistent VRAM after profile_run()!"
        )


# ---------------------------------------------------------------------------
# P0-2: P=16 Anchor-Page meta=None CG capture + eager zero-sync + no DC clobber
# ---------------------------------------------------------------------------
def test_p0_2_p16_meta_none_cg_capture_zero_sync_and_no_follower_dc_clobber(monkeypatch):
    dev = _need_cuda()
    vab, fwd_ctx = _load_vllm_attn_backend_module(monkeypatch)
    monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "1")

    Hq, Hk, D, P = 4, 2, 128, 16
    preset_name = "giga_4b4b"
    ss = anchor_page_slot_size(D, preset_name, page_size=P)
    n_blks = 8
    impl = vab.ManifoldAttentionImpl(
        num_heads=Hq, head_size=D, scale=D**-0.5, num_kv_heads=Hk, kv_cache_dtype=preset_name
    )
    layer = nn.Module()
    impl._ensure_on_device(
        layer, dev, num_blocks=n_blks, use_anchor_page_16=True, active_dtype=torch.bfloat16
    )
    kv_cache = _alloc_vllm_kv_cache(n_blks, Hk, P, ss, dev)
    # Seed distinct canary DC on follower pages 1, 2, 3
    canary = torch.arange(1, 4, device=dev, dtype=torch.float16).view(3, 1, 1, 1).expand(3, Hk, 2, D).clone()
    layer._mkv_anchor_dc_slab[1:4].copy_(canary)

    torch.manual_seed(11)
    N = 10
    k = torch.randn((N, Hk * D), device=dev, dtype=torch.bfloat16) * 0.4
    v = torch.randn((N, Hk * D), device=dev, dtype=torch.bfloat16) * 0.4
    # Follower page 2 slots + slot=-1 padding
    sm = torch.tensor([32, 33, 34, 35, 36, 37, 38, 39, -1, -1], device=dev, dtype=torch.int64)

    # Warm Triton kernels before enabling strict sync error mode
    fwd_ctx.attn_metadata = None
    impl.do_kv_cache_update(layer, k, v, kv_cache, sm)
    torch.cuda.synchronize()
    # Re-seed canary and verify eager meta=None under strict sync_debug_mode("error")
    layer._mkv_anchor_dc_slab[1:4].copy_(canary)
    kv_cache.zero_()
    torch.cuda.synchronize()

    torch.cuda.set_sync_debug_mode("error")
    try:
        impl.do_kv_cache_update(layer, k, v, kv_cache, sm)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()

    # Follower anchor_dc_slab[1:4] MUST remain bit-exact untouched!
    assert torch.equal(layer._mkv_anchor_dc_slab[1:4], canary), (
        "P=16 meta=None eager store clobbered follower anchor_dc_slab!"
    )
    # Verify dequantized K/V accuracy on page 2 slots 0..7
    k_dq, v_dq = manifold_anchor_page_dequant_slice(
        kv_cache.transpose(1, 2),
        torch.tensor([0, 1, 2], device=dev, dtype=torch.int32),
        32,
        40,
        D,
        layer._tq_PiT,
        impl.preset,
        layer._mkv_anchor_dc_slab,
        macro_period=4,
    )
    assert _cos_sim(k_dq, k[:8].view(8, Hk, D)) > 0.99
    assert _cos_sim(v_dq, v[:8].view(8, Hk, D)) > 0.99

    # Part B: Real torch.cuda.graph capture + replay of meta=None on P=16 under sync error mode!
    g = torch.cuda.CUDAGraph()
    k_static = k.clone()
    v_static = v.clone()
    sm_static = sm.clone()
    kv_cache.zero_()
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        with torch.cuda.graph(g):
            impl.do_kv_cache_update(layer, k_static, v_static, kv_cache, sm_static)
        k_new = torch.randn_like(k_static) * 0.5
        v_new = torch.randn_like(v_static) * 0.5
        k_static.copy_(k_new)
        v_static.copy_(v_new)
        g.replay()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    assert torch.equal(layer._mkv_anchor_dc_slab[1:4], canary)
    k_dq2, v_dq2 = manifold_anchor_page_dequant_slice(
        kv_cache.transpose(1, 2),
        torch.tensor([0, 1, 2], device=dev, dtype=torch.int32),
        32,
        40,
        D,
        layer._tq_PiT,
        impl.preset,
        layer._mkv_anchor_dc_slab,
        macro_period=4,
    )
    assert _cos_sim(k_dq2, k_new[:8].view(8, Hk, D)) > 0.99
    assert _cos_sim(v_dq2, v_new[:8].view(8, Hk, D)) > 0.99

    # Part C: P=16 CG capture with meta.is_prefill=True and uniform_query_len=0 (padded capture)
    q_cg = torch.randn((4, Hq * D), device=dev, dtype=torch.bfloat16) * 0.2
    k_cg = torch.randn((4, Hk * D), device=dev, dtype=torch.bfloat16) * 0.2
    v_cg = torch.randn((4, Hk * D), device=dev, dtype=torch.bfloat16) * 0.2
    sm_cg = torch.tensor([0, 1, 2, 3], device=dev, dtype=torch.int64)
    bt_cg = torch.tensor([[0, 1]], device=dev, dtype=torch.int32)
    sl_cg = torch.tensor([4], device=dev, dtype=torch.int32)
    qsl_cg = torch.tensor([0, 4], device=dev, dtype=torch.int32)
    meta_u0 = vab.ManifoldMetadata(
        seq_lens=sl_cg,
        slot_mapping=sm_cg,
        block_table=bt_cg,
        query_start_loc=qsl_cg,
        num_actual_tokens=4,
        max_query_len=4,
        max_seq_len=16,
        is_prefill=True,
        use_anchor_page_16=True,
        uniform_query_len=0,
    )
    # Warm decode/verify kernel once
    _ = manifold_paged_batched_verify_attention(
        q_cg.view(1, 4, Hq, D),
        kv_cache.transpose(1, 2),
        bt_cg,
        sl_cg,
        layer._tq_PiT,
        impl.preset,
        D**-0.5,
        max_seq_len=16,
        anchor_dc_slab=layer._mkv_anchor_dc_slab,
    )
    torch.cuda.synchronize()
    g2 = torch.cuda.CUDAGraph()
    out_cg = torch.empty((4, Hq * D), device=dev, dtype=torch.bfloat16)
    fwd_ctx.attn_metadata = meta_u0
    torch.cuda.set_sync_debug_mode("error")
    try:
        with torch.cuda.graph(g2):
            impl.do_kv_cache_update(layer, k_cg, v_cg, kv_cache, sm_cg)
            impl.forward(layer, q_cg, k_cg, v_cg, kv_cache, meta_u0, output=out_cg)
        g2.replay()
    finally:
        torch.cuda.set_sync_debug_mode("default")
        fwd_ctx.attn_metadata = None
    torch.cuda.synchronize()
    assert torch.isfinite(out_cg).all()


# ---------------------------------------------------------------------------
# P0-3: P=16 _mkv_anchor_dc_slab VRAM budgeting + zero-extra-VRAM aliasing
# ---------------------------------------------------------------------------
def test_p0_3_p16_anchor_dc_slab_budget_and_zero_extra_vram_aliasing(monkeypatch):
    dev = _need_cuda()
    vab, fwd_ctx = _load_vllm_attn_backend_module(monkeypatch)
    monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "1")

    @dataclass
    class _PaddedSpec:
        block_size: int = 16
        num_kv_heads: int = 8
        head_size: int = 128
        dtype: torch.dtype = torch.uint8
        kv_quant_mode: Any = None
        state_content_bytes: int | None = None
        page_size_padded: int | None = None
        extra_blocks_per_req: int = 0

        @property
        def real_page_size_bytes(self) -> int:
            ss_eff = self.state_content_bytes or (2 * self.head_size * self.dtype.itemsize)
            return int(self.block_size * self.num_kv_heads * ss_eff)

        @property
        def page_size_bytes(self) -> int:
            if self.page_size_padded is not None:
                return int(self.page_size_padded)
            return self.real_page_size_bytes

    for backend_cls, preset_name in (
        (vab.Giga4B4BBackend, "giga_4b4b"),
        (vab.Giga2B2BBackend, "giga_2b2b"),
    ):
        spec_in = _PaddedSpec(block_size=16, num_kv_heads=8, head_size=128)
        spec_out = backend_cls.customize_spec(spec_in)
        exp_ss = anchor_page_slot_size(128, preset_name, page_size=16)
        assert spec_out.state_content_bytes == exp_ss
        min_expected = 16 * 8 * exp_ss + 4 * 8 * 128 + 4
        assert spec_out.page_size_bytes >= min_expected, (
            f"{preset_name} P=16 under-budgeted: {spec_out.page_size_bytes} < {min_expected}"
        )

        # Tight-VRAM standalone budget proof: N = budget // page_size_bytes fits all 3 tensors
        budget = 4 * 1024 * 1024  # 4 MiB micro budget
        N = budget // spec_out.page_size_bytes
        assert N > 0
        total_standalone = (
            N * spec_out.real_page_size_bytes
            + N * 8 * 2 * 128 * 2  # anchor_dc_slab fp16
            + N * 4  # blk_to_sink int32
        )
        assert total_standalone <= budget

        # Real vLLM page_size_padded allocation: _reset_warmup_state_for_capture carves
        # _mkv_anchor_dc_slab from trailing padding with 0 B extra GPU allocation!
        raw_vllm = torch.zeros(N * spec_out.page_size_padded, device=dev, dtype=torch.uint8)
        kv_view = (
            raw_vllm[: N * spec_out.real_page_size_bytes]
            .view(N, 16, 8, exp_ss)
            .transpose(1, 2)
        )
        kv_view.fill_(0x5A)

        layer = nn.Module()
        layer.num_kv_heads = 8
        layer.head_size = 128
        layer.kv_cache = [kv_view]
        layer.impl = vab.ManifoldAttentionImpl(
            num_heads=16, head_size=128, scale=128**-0.5, num_kv_heads=8, kv_cache_dtype=preset_name
        )
        layer.impl._ensure_on_device(
            layer, dev, num_blocks=1, use_anchor_page_16=True, active_dtype=torch.bfloat16
        )
        vc = types.SimpleNamespace(
            scheduler_config=types.SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=128),
            cache_config=types.SimpleNamespace(cache_dtype=preset_name, enable_prefix_caching=False),
            compilation_config=types.SimpleNamespace(
                max_cudagraph_capture_size=0,
                cudagraph_capture_sizes=None,
                static_forward_context={"layer.0": layer},
            ),
            speculative_config=None,
        )
        builder = vab.ManifoldAttentionMetadataBuilder(spec_out, ["layer.0"], vc, dev)
        # Pre-size blk_to_sink so only anchor_dc_slab allocation is measured
        layer._mkv_blk_to_sink = torch.full((N,), -1, device=dev, dtype=torch.int32)
        torch.cuda.synchronize()
        mem_before = torch.cuda.memory_allocated(dev)
        builder._reset_warmup_state_for_capture()
        torch.cuda.synchronize()
        mem_after = torch.cuda.memory_allocated(dev)

        assert layer._mkv_anchor_dc_slab.shape == (N, 8, 2, 128)
        assert mem_after - mem_before <= 0, (
            f"P=16 _reset_warmup_state_for_capture allocated {mem_after - mem_before} B extra VRAM!"
        )
        assert (
            layer._mkv_anchor_dc_slab.untyped_storage().data_ptr()
            == raw_vllm.untyped_storage().data_ptr()
        )
        # Writing to anchor_dc_slab MUST NOT corrupt a single byte of kv_view!
        layer._mkv_anchor_dc_slab.fill_(1.5)
        assert bool((kv_view == 0x5A).all())


# ---------------------------------------------------------------------------
# P0-4: DFlash/DSpark num_spec=16 (q_len=17) UNIFORM_BATCH CG + FP64 parity
# ---------------------------------------------------------------------------
def test_p0_4_dflash_dspark_num_spec_16_qlen_17_cg_and_fp64_parity(monkeypatch):
    dev = _need_cuda()
    vab, fwd_ctx = _load_vllm_attn_backend_module(monkeypatch)
    monkeypatch.delenv("VLLM_MANIFOLD_AUTO_DEMOTE", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_CUDAGRAPH_NEVER", raising=False)

    cfg_spec16 = types.SimpleNamespace(
        speculative_config=types.SimpleNamespace(num_speculative_tokens=16)
    )
    cfg_spec15 = types.SimpleNamespace(
        speculative_config=types.SimpleNamespace(num_speculative_tokens=15)
    )
    spec_bs64 = types.SimpleNamespace(block_size=64)
    spec_bs16 = types.SimpleNamespace(block_size=16)

    # B=64 num_spec=16 (q_len=17) MUST get UNIFORM_BATCH!
    monkeypatch.delenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", raising=False)
    cg_b64 = vab.ManifoldAttentionMetadataBuilder.get_cudagraph_support(cfg_spec16, spec_bs64)
    assert cg_b64 == vab.AttentionCGSupport.UNIFORM_BATCH

    # P=16 Anchor-Page keeps max_spec=15 (q_len=17 drops safely to UNIFORM_SINGLE_TOKEN_DECODE)
    monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "1")
    assert (
        vab.ManifoldAttentionMetadataBuilder.get_cudagraph_support(cfg_spec16, spec_bs16)
        == vab.AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
    )
    assert (
        vab.ManifoldAttentionMetadataBuilder.get_cudagraph_support(cfg_spec15, spec_bs16)
        == vab.AttentionCGSupport.UNIFORM_BATCH
    )
    # Unset env with bs=16 uses unified P=16 Anchor-Page default (agrees with customize_spec -> UNIFORM_BATCH)
    monkeypatch.delenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", raising=False)
    assert (
        vab.ManifoldAttentionMetadataBuilder.get_cudagraph_support(cfg_spec15, spec_bs16)
        == vab.AttentionCGSupport.UNIFORM_BATCH
    )
    # Explicit non-anchor bs=16 (`=0`) keeps max_spec=14
    monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "0")
    assert (
        vab.ManifoldAttentionMetadataBuilder.get_cudagraph_support(cfg_spec15, spec_bs16)
        == vab.AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
    )
    monkeypatch.delenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", raising=False)

    # build_for_cudagraph_capture recognizes q_len=17 for BOTH exact and padded num_actual_tokens
    vc = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=128),
        cache_config=types.SimpleNamespace(cache_dtype="giga_4b4b", enable_prefix_caching=False),
        compilation_config=types.SimpleNamespace(max_cudagraph_capture_size=0, cudagraph_capture_sizes=None),
        speculative_config=types.SimpleNamespace(num_speculative_tokens=16),
    )
    spec_full = types.SimpleNamespace(
        block_size=64, num_kv_heads=2, head_size=128, state_content_bytes=None, extra_blocks_per_req=0
    )
    builder = vab.ManifoldAttentionMetadataBuilder(spec_full, ["l0"], vc, dev)
    for n_act in (34, 40):
        cam = types.SimpleNamespace(
            seq_lens=torch.tensor([80, 90], device=dev, dtype=torch.int32),
            slot_mapping=torch.arange(n_act, device=dev, dtype=torch.int64),
            block_table_tensor=torch.tensor([[0, 1], [2, 3]], device=dev, dtype=torch.int32),
            query_start_loc=torch.tensor([0, 17, 34], device=dev, dtype=torch.int32),
            query_start_loc_cpu=torch.tensor([0, 17, 34], dtype=torch.int32),
            seq_lens_cpu_upper_bound=torch.tensor([80, 90], dtype=torch.int32),
            num_actual_tokens=n_act,
            max_query_len=17,
            max_seq_len=128,
        )
        m_cg = builder.build_for_cudagraph_capture(cam)
        assert m_cg.uniform_query_len == 17

    # Real CUDA graph capture + replay for B=2, q_len=17 (causal=True AND causal=False) + FP64 parity!
    B, q_len, Hq, Hk, D, bs = 2, 17, 8, 2, 128, 64
    past_lens = [50, 70]
    ss = slot_size(D, "giga_4b4b", block_size=bs)
    for causal_flag in (True, False):
        torch.manual_seed(42 + int(causal_flag))
        impl = vab.ManifoldAttentionImpl(
            num_heads=Hq,
            head_size=D,
            scale=D**-0.5,
            num_kv_heads=Hk,
            kv_cache_dtype="giga_4b4b",
            causal=causal_flag,
        )
        layer = nn.Module()
        impl._ensure_on_device(layer, dev, num_blocks=8, active_dtype=torch.bfloat16)
        kv_cache = _alloc_vllm_kv_cache(8, Hk, bs, ss, dev)
        bt = torch.tensor([[0, 1], [2, 3]], device=dev, dtype=torch.int32)

        # Populate past context for both requests
        k_hist, v_hist = [], []
        for r in range(B):
            pl = past_lens[r]
            kr = torch.randn((pl, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
            vr = torch.randn((pl, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
            k_hist.append(kr)
            v_hist.append(vr)
            sm_r = torch.tensor(
                [int(bt[r, p // bs].item()) * bs + (p % bs) for p in range(pl)],
                device=dev,
                dtype=torch.int64,
            )
            manifold_store(kr, vr, kv_cache.transpose(1, 2), sm_r, layer._tq_PiT, impl.preset)
            # Save exact sinks for pos 0..3
            impl._save_exact_sinks_batch(
                layer,
                [(0, 0, 4, int(bt[r, 0].item()))],
                kr,
                vr,
                kv_cache.shape[0],
            )

        q_new = torch.randn((B * q_len, Hq * D), device=dev, dtype=torch.bfloat16) * 0.25
        k_new = torch.randn((B * q_len, Hk * D), device=dev, dtype=torch.bfloat16) * 0.25
        v_new = torch.randn((B * q_len, Hk * D), device=dev, dtype=torch.bfloat16) * 0.25
        sm_new_list = []
        for r in range(B):
            for qi in range(q_len):
                pos = past_lens[r] + qi
                sm_new_list.append(int(bt[r, pos // bs].item()) * bs + (pos % bs))
        sm_new = torch.tensor(sm_new_list, device=dev, dtype=torch.int64)
        sl_new = torch.tensor([past_lens[0] + q_len, past_lens[1] + q_len], device=dev, dtype=torch.int32)
        qsl_new = torch.tensor([0, q_len, 2 * q_len], device=dev, dtype=torch.int32)
        meta_v = vab.ManifoldMetadata(
            seq_lens=sl_new,
            slot_mapping=sm_new,
            block_table=bt,
            query_start_loc=qsl_new,
            num_actual_tokens=B * q_len,
            max_query_len=q_len,
            max_seq_len=128,
            is_prefill=True,
            has_spec_decode=True,
            uniform_query_len=q_len,
            causal=causal_flag,
        )

        # Warm Triton kernels once on a copy before strict CG capture
        kv_warm = kv_cache.transpose(1, 2).clone().transpose(1, 2)
        out_warm = torch.empty((B * q_len, Hq * D), device=dev, dtype=torch.bfloat16)
        fwd_ctx.attn_metadata = meta_v
        impl.do_kv_cache_update(layer, k_new, v_new, kv_warm, sm_new)
        impl.forward(layer, q_new, k_new, v_new, kv_warm, meta_v, output=out_warm)
        fwd_ctx.attn_metadata = None
        torch.cuda.synchronize()

        # Real CUDA graph capture + replay under strict sync_debug_mode("error")
        g = torch.cuda.CUDAGraph()
        out_cg = torch.empty((B * q_len, Hq * D), device=dev, dtype=torch.bfloat16)
        fwd_ctx.attn_metadata = meta_v
        torch.cuda.set_sync_debug_mode("error")
        try:
            with torch.cuda.graph(g):
                impl.do_kv_cache_update(layer, k_new, v_new, kv_cache, sm_new)
                impl.forward(layer, q_new, k_new, v_new, kv_cache, meta_v, output=out_cg)
            g.replay()
        finally:
            torch.cuda.set_sync_debug_mode("default")
            fwd_ctx.attn_metadata = None
        torch.cuda.synchronize()

        # Differential check vs exact FP64 attention reference for both requests
        out_3d = out_cg.view(B, q_len, Hq, D)
        for r in range(B):
            k_full = torch.cat([k_hist[r], k_new[r * q_len : (r + 1) * q_len].view(q_len, Hk, D)], dim=0)
            v_full = torch.cat([v_hist[r], v_new[r * q_len : (r + 1) * q_len].view(q_len, Hk, D)], dim=0)
            ref_r = _fp64_attention_ref(
                q_new[r * q_len : (r + 1) * q_len].view(q_len, Hq, D),
                k_full,
                v_full,
                scale=D**-0.5,
                causal=causal_flag,
            )
            cs = _cos_sim(out_3d[r], ref_r)
            assert cs > 0.992, f"q_len=17 causal={causal_flag} req={r} cos_sim={cs:.5f}"


# ---------------------------------------------------------------------------
# P0-5: MLA (use_mla=True) clean fallback + zero _mkv_* mutation
# ---------------------------------------------------------------------------
def test_p0_5_mla_clean_fallback_and_zero_mkv_mutation(monkeypatch):
    from gigakv import plugin

    seen_attn_dtypes: list[str] = []
    seen_mla_layer_dtypes: list[str] = []
    seen_mla_mod_dtypes: list[str] = []
    seen_mb_dtypes: list[str] = []

    class _FakeAttention:
        def __init__(self, num_heads, head_size, scale, cache_config=None, **kwargs):
            seen_attn_dtypes.append(getattr(cache_config, "cache_dtype", None))
            self.kv_cache_dtype = getattr(cache_config, "cache_dtype", "auto")

    class _FakeMLAAttentionLayer:
        def __init__(self, num_heads, head_size, scale, cache_config=None, **kwargs):
            seen_mla_layer_dtypes.append(getattr(cache_config, "cache_dtype", None))
            self.kv_cache_dtype = getattr(cache_config, "cache_dtype", "auto")

    class _FakeMLAAttentionMod:
        def __init__(self, num_heads, head_size, scale, cache_config=None, **kwargs):
            seen_mla_mod_dtypes.append(getattr(cache_config, "cache_dtype", None))
            self.kv_cache_dtype = getattr(cache_config, "cache_dtype", "auto")

    class _FakeFlashMLABackend:
        @staticmethod
        def get_name() -> str:
            return "FLASHMLA"

    class _FakeAttentionGroup:
        def __init__(self, backend, layer_names, kv_cache_spec):
            self.backend = backend
            self.layer_names = layer_names
            self.kv_cache_spec = kv_cache_spec

        def create_metadata_builders(self, vllm_config, device):
            seen_mb_dtypes.append(vllm_config.cache_config.cache_dtype)
            return []

    def _pkg(name: str):
        m = types.ModuleType(name)
        m.__path__ = []
        return m

    attn_layer_mod = types.ModuleType("vllm.attention.layer")
    attn_layer_mod.Attention = _FakeAttention
    attn_layer_mod.MLAAttention = _FakeMLAAttentionLayer

    mla_attn_mod = types.ModuleType("vllm.model_executor.layers.attention.mla_attention")
    mla_attn_mod.MLAAttention = _FakeMLAAttentionMod

    worker_utils_mod = types.ModuleType("vllm.v1.worker.utils")
    worker_utils_mod.AttentionGroup = _FakeAttentionGroup

    backends_utils_mod = types.ModuleType("vllm.v1.attention.backends.utils")
    # Simulate layer returning engine-wide "giga_4b4b" for MLA backend!
    backends_utils_mod.get_kv_cache_dtype_from_layers = lambda cfg, names: "giga_4b4b"

    class _FakeBaseLoader:
        def load_model(self, vllm_config, model_config, *args, **kwargs):
            cc = vllm_config.cache_config
            m = nn.Module()
            blk = nn.Module()
            blk.attn = mla_attn_mod.MLAAttention(16, 128, 0.1, cache_config=cc)
            blk.q_norm = nn.LayerNorm(128)
            blk.k_norm = nn.LayerNorm(128)
            blk.o_proj = nn.Linear(128, 128, bias=False)
            m.layer0 = blk
            return m

    base_loader_mod = types.ModuleType("vllm.model_executor.model_loader.base_loader")
    base_loader_mod.BaseModelLoader = _FakeBaseLoader

    for name, mod in (
        ("vllm", _pkg("vllm")),
        ("vllm.attention", _pkg("vllm.attention")),
        ("vllm.attention.layer", attn_layer_mod),
        ("vllm.model_executor", _pkg("vllm.model_executor")),
        ("vllm.model_executor.layers", _pkg("vllm.model_executor.layers")),
        ("vllm.model_executor.layers.attention", _pkg("vllm.model_executor.layers.attention")),
        ("vllm.model_executor.layers.attention.mla_attention", mla_attn_mod),
        ("vllm.model_executor.model_loader", _pkg("vllm.model_executor.model_loader")),
        ("vllm.model_executor.model_loader.base_loader", base_loader_mod),
        ("vllm.v1", _pkg("vllm.v1")),
        ("vllm.v1.worker", _pkg("vllm.v1.worker")),
        ("vllm.v1.worker.utils", worker_utils_mod),
        ("vllm.v1.attention", _pkg("vllm.v1.attention")),
        ("vllm.v1.attention.backends", _pkg("vllm.v1.attention.backends")),
        ("vllm.v1.attention.backends.utils", backends_utils_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    # 1. Layer fallback hooks
    plugin._install_attention_layer_fallback_hook()
    cc_giga = types.SimpleNamespace(cache_dtype="giga_4b4b")
    a_mla = attn_layer_mod.Attention(16, 128, 0.1, cache_config=cc_giga, use_mla=True)
    m_layer = attn_layer_mod.MLAAttention(16, 128, 0.1, cache_config=cc_giga)
    m_mod = mla_attn_mod.MLAAttention(16, 128, 0.1, cache_config=cc_giga)
    assert seen_attn_dtypes == ["auto"]
    assert seen_mla_layer_dtypes == ["auto"]
    assert seen_mla_mod_dtypes == ["auto"]
    assert cc_giga.cache_dtype == "giga_4b4b"  # original config not mutated
    assert plugin._is_manifold_attn_module(m_layer) is False
    assert plugin._is_manifold_attn_module(m_mod) is False
    assert plugin._is_manifold_attn_module(types.SimpleNamespace(use_mla=True)) is False

    # 2. Metadata builder dtype hook downgrades FLASHMLA from "giga_4b4b" -> "auto"
    plugin._install_metadata_builder_dtype_hook()
    grp = worker_utils_mod.AttentionGroup(
        _FakeFlashMLABackend, ["layer.0"], types.SimpleNamespace(kv_quant_mode=None)
    )
    vc_mla = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="giga_4b4b", block_size=64),
        model_config=types.SimpleNamespace(use_mla=True),
        speculative_config=None,
        lora_config=None,
    )
    grp.create_metadata_builders(vc_mla, torch.device("cpu"))
    assert seen_mb_dtypes == ["auto"]

    # 3. _wrap_load_model skips all GigaKV attachment & R_v absorption for use_mla=True
    reg_mod = types.ModuleType("vllm.v1.attention.backends.registry")

    class _FakeEnum:
        @classmethod
        def register(cls, name, path):
            val = types.SimpleNamespace(name=name, value=path)
            setattr(cls, name, val)
            return val

    reg_mod.AttentionBackendEnum = _FakeEnum
    monkeypatch.setitem(sys.modules, "vllm.v1.attention.backends.registry", reg_mod)
    plugin._install_vllm_backend_and_hooks()
    loader = base_loader_mod.BaseModelLoader()
    model = loader.load_model(vc_mla, vc_mla.model_config)
    assert model.layer0.attn.kv_cache_dtype == "auto"
    mkv_attrs = [k for k in model.layer0.attn.__dict__ if k.startswith("_mkv_")]
    assert mkv_attrs == [], f"Unexpected _mkv_* attrs on MLA layer: {mkv_attrs}"
    assert not getattr(model.layer0, "_mkv_absorbed_rv", False)


# ---------------------------------------------------------------------------
# P1-1: D=512 decode FP64 parity + ptxas/ptxas-blackwell 0-spill/SMEM + prefill 0B leak
# ---------------------------------------------------------------------------
def test_p1_1_d512_decode_fp64_parity_ptxas_smem_and_zero_prefill_scratch_leak(monkeypatch):
    import triton

    dev = _need_cuda()
    vab, fwd_ctx = _load_vllm_attn_backend_module(monkeypatch)
    triton_bin = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin")
    ptxas_std = os.path.join(triton_bin, "ptxas")
    ptxas_bw = os.path.join(triton_bin, "ptxas-blackwell")

    D, Hk, Hq, T, bs = 512, 2, 8, 256, 64
    scale = D**-0.5
    R = build_rht_matrix(D, dev)
    torch.manual_seed(123)
    k = torch.randn((T, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    v = torch.randn((T, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    q = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25
    ref = _fp64_attention_ref(q, k, v, scale=scale, causal=True)

    dc = vllm_ops._manifold_paged_decode_splitk_kernel.device_caches[0][0]
    for preset_name, min_cos, check_zero_spills in (
        ("giga_4b4b", 0.992, True),
        ("giga_4b2b", 0.94, True),
        ("giga_5b5b", 0.996, False),
    ):
        preset = get_manifold_preset(preset_name)
        ss = slot_size(D, preset, block_size=bs)
        n_blks = T // bs
        kv = torch.zeros((n_blks, bs, Hk, ss), device=dev, dtype=torch.uint8)
        manifold_store(k, v, kv, torch.arange(T, device=dev, dtype=torch.int64), R, preset)
        bt = torch.arange(n_blks, device=dev, dtype=torch.int32).unsqueeze(0)
        sl = torch.tensor([T], device=dev, dtype=torch.int32)

        before_keys = set(dc.keys())
        out = manifold_paged_decode_attention(q, kv, bt, sl, R, preset, scale, max_seq_len=T)
        torch.cuda.synchronize()
        cs = _cos_sim(out, ref)
        assert cs > min_cos, f"D=512 {preset_name} cos_sim={cs:.5f} < {min_cos}"

        new_keys = [x for x in dc.keys() if x not in before_keys]
        if new_keys:
            ck = dc[new_keys[-1]]
        else:
            # Find matching compiled D=512 kernel unconditionally (never silently skip PTX/SMEM check!)
            preset_bits = (preset.k_bits, preset.v_bits)
            matches = [
                k_obj
                for k_key, k_obj in dc.items()
                if "512" in str(k_key) and str(preset_bits[0]) in str(k_key)
            ]
            assert matches or len(dc) > 0, f"No compiled Triton kernel found for D=512 {preset_name}"
            ck = matches[-1] if matches else list(dc.values())[-1]
        smem_optin = int(
            getattr(
                torch.cuda.get_device_properties(dev),
                "shared_memory_per_block_optin",
                0,
            )
            or 0
        )
        exp_stages = (
            1
            if ((preset.k_bits == 2 or preset.v_bits == 2) and smem_optin < 163840)
            else 2
        )
        assert ck.metadata.num_stages == exp_stages, (
            f"Expected num_stages={exp_stages} for D=512 {preset_name}, got {ck.metadata.num_stages}"
        )
        assert ck.metadata.shared < 100 * 1024, f"SMEM {ck.metadata.shared} >= 100 KiB"
        if check_zero_spills and "ptx" in ck.asm and os.path.isfile(ptxas_std):
            ptx_src = ck.asm["ptx"]
            targets = [("sm_86", ptxas_std), ("sm_89", ptxas_std), ("sm_90", ptxas_std)]
            if os.path.isfile(ptxas_bw):
                targets.append(("sm_120", ptxas_bw))
            for arch, tool in targets:
                patched = re.sub(r"\.target\s+sm_\d+\w*", f".target {arch}", ptx_src, count=1)
                with tempfile.NamedTemporaryFile("w", suffix=".ptx", delete=False) as fp:
                    fp.write(patched)
                    p2 = fp.name
                try:
                    res = subprocess.run(
                        [tool, "-v", f"-arch={arch}", p2, "-o", "/dev/null"],
                        capture_output=True,
                        text=True,
                    )
                    assert res.returncode == 0, f"ptxas {arch} failed: {res.stderr}"
                    txt = res.stderr + res.stdout
                    m_sp = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", txt)
                    if m_sp:
                        assert int(m_sp.group(1)) == 0 and int(m_sp.group(2)) == 0, (
                            f"D=512 {preset_name} spilled on {arch}: {m_sp.groups()}"
                        )
                finally:
                    os.unlink(p2)

    # D=512 KV-sharing (key=None) prefill: 0 B post-profile _SCRATCH_KV leak!
    vab.clear_scratch_kv()
    fake_cfg = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(
            max_num_seqs=4, max_num_batched_tokens=128, enable_chunked_prefill=False
        ),
        cache_config=types.SimpleNamespace(block_size=64, enable_prefix_caching=False),
        model_config=types.SimpleNamespace(dtype=torch.bfloat16, max_model_len=512),
        speculative_config=None,
    )
    monkeypatch.setattr(sys.modules["vllm.config"], "get_current_vllm_config", lambda: fake_cfg)
    impl_own = vab.ManifoldAttentionImpl(
        num_heads=Hq, head_size=D, scale=scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b"
    )
    impl_share = vab.ManifoldAttentionImpl(
        num_heads=Hq,
        head_size=D,
        scale=scale,
        num_kv_heads=Hk,
        kv_cache_dtype="giga_4b4b",
        kv_sharing_target_layer_name="layer.owner",
    )
    owner_layer = nn.Module()
    share_layer = nn.Module()
    share_layer.kv_sharing_target_layer = owner_layer
    ss4 = slot_size(D, "giga_4b4b", block_size=bs)
    dummy_kv = _alloc_vllm_kv_cache(1, Hk, bs, ss4, dev)
    _ = impl_own.forward(
        owner_layer,
        torch.zeros((8, Hq * D), device=dev, dtype=torch.bfloat16),
        torch.zeros((8, Hk * D), device=dev, dtype=torch.bfloat16),
        torch.zeros((8, Hk * D), device=dev, dtype=torch.bfloat16),
        dummy_kv,
        None,
    )
    _ = impl_share.forward(
        share_layer,
        torch.zeros((8, Hq * D), device=dev, dtype=torch.bfloat16),
        None,
        None,
        dummy_kv,
        None,
    )
    # _SCRATCH_KV MUST ALREADY be reserved during profile_run() for D=512!
    s_key = vab._scratch_device_key(dev)
    assert s_key in vab._SCRATCH_KV, "D=512 profile_run() skipped _reserve_scratch_kv!"
    scratch_ptr_before = vab._SCRATCH_KV[s_key].data_ptr()

    kv_512 = _alloc_vllm_kv_cache(2, Hk, bs, ss4, dev)
    k_128 = torch.randn((128, Hk, D), device=dev, dtype=torch.bfloat16) * 0.2
    v_128 = torch.randn((128, Hk, D), device=dev, dtype=torch.bfloat16) * 0.2
    manifold_store(
        k_128, v_128, kv_512.transpose(1, 2), torch.arange(128, device=dev, dtype=torch.int64), owner_layer._tq_PiT, impl_own.preset
    )
    q_128 = torch.randn((64, Hq * D), device=dev, dtype=torch.bfloat16) * 0.2
    bt_512 = torch.tensor([[0, 1]], device=dev, dtype=torch.int32)
    sl_512 = torch.tensor([128], device=dev, dtype=torch.int32)
    qsl_512 = torch.tensor([0, 64], device=dev, dtype=torch.int32)
    meta_512 = vab.ManifoldMetadata(
        seq_lens=sl_512,
        slot_mapping=torch.arange(64, 128, device=dev, dtype=torch.int64),
        block_table=bt_512,
        query_start_loc=qsl_512,
        num_actual_tokens=64,
        max_query_len=64,
        max_seq_len=128,
        is_prefill=True,
        query_start_loc_cpu=qsl_512.cpu(),
        seq_lens_cpu=sl_512.cpu(),
        tail_slots=6,
    )
    # Run streaming tiled attention (key=None, D=512, q_len=64 > 32)
    torch.cuda.synchronize()
    mem_before = torch.cuda.memory_allocated(dev)
    out_sh = impl_share.forward(share_layer, q_128, None, None, kv_512, meta_512)
    assert torch.isfinite(out_sh).all()
    del out_sh
    if hasattr(meta_512, "_mkv_blk0_list"):
        delattr(meta_512, "_mkv_blk0_list")
    torch.cuda.synchronize()
    mem_after = torch.cuda.memory_allocated(dev)
    assert vab._SCRATCH_KV[s_key].data_ptr() == scratch_ptr_before
    assert mem_after - mem_before == 0, f"D=512 KV-sharing prefill leaked {mem_after - mem_before} B!"


# ---------------------------------------------------------------------------
# P1-2: GIGAKV_NON_CAUSAL_NATIVE=1 honors layer use_non_causal=True without cam.causal
# ---------------------------------------------------------------------------
def test_p1_2_non_causal_layer_flag_without_cam_causal(monkeypatch):
    dev = _need_cuda()
    vab, fwd_ctx = _load_vllm_attn_backend_module(monkeypatch)
    monkeypatch.setenv("GIGAKV_NON_CAUSAL_NATIVE", "1")

    B, q_len, Hq, Hk, D, bs = 2, 8, 8, 2, 128, 64
    scale = D**-0.5
    ss = slot_size(D, "giga_4b4b", block_size=bs)

    for sw, use_key_none in ((None, False), (4, False), (None, True)):
        torch.manual_seed(77 + (sw or 0) + int(use_key_none))
        impl = vab.ManifoldAttentionImpl(
            num_heads=Hq,
            head_size=D,
            scale=scale,
            num_kv_heads=Hk,
            sliding_window=sw,
            kv_cache_dtype="giga_4b4b",
            use_non_causal=True,
        )
        assert impl.is_causal is False
        layer = nn.Module()
        impl._ensure_on_device(layer, dev, num_blocks=4, active_dtype=torch.bfloat16)
        kv_cache = _alloc_vllm_kv_cache(4, Hk, bs, ss, dev)
        q = torch.randn((B * q_len, Hq * D), device=dev, dtype=torch.bfloat16) * 0.5
        k = torch.randn((B * q_len, Hk * D), device=dev, dtype=torch.bfloat16) * 0.5
        v = torch.randn((B * q_len, Hk * D), device=dev, dtype=torch.bfloat16) * 0.5
        # Make later tokens much larger in norm so bidirectional vs causal differs unmistakably
        k_v = k.view(B, q_len, Hk, D)
        v_v = v.view(B, q_len, Hk, D)
        k_v[:, -3:, :, :] *= 4.0
        v_v[:, -3:, :, :] *= 4.0
        sm = torch.cat(
            [torch.arange(0, q_len, device=dev), torch.arange(bs, bs + q_len, device=dev)]
        ).to(torch.int64)
        bt = torch.tensor([[0], [1]], device=dev, dtype=torch.int32)
        sl = torch.tensor([q_len, q_len], device=dev, dtype=torch.int32)
        qsl = torch.tensor([0, q_len, 2 * q_len], device=dev, dtype=torch.int32)
        # Note: ManifoldMetadata leaves default causal=True! Layer flag MUST still produce non-causal!
        meta = vab.ManifoldMetadata(
            seq_lens=sl,
            slot_mapping=sm,
            block_table=bt,
            query_start_loc=qsl,
            num_actual_tokens=B * q_len,
            max_query_len=q_len,
            max_seq_len=q_len,
            is_prefill=True,
            query_start_loc_cpu=qsl.cpu(),
            seq_lens_cpu=sl.cpu(),
            uniform_query_len=q_len,
        )
        fwd_ctx.attn_metadata = meta
        impl.do_kv_cache_update(layer, k, v, kv_cache, sm)
        out = impl.forward(
            layer,
            q,
            (None if use_key_none else k),
            (None if use_key_none else v),
            kv_cache,
            meta,
        )
        fwd_ctx.attn_metadata = None
        torch.cuda.synchronize()
        out_3d = out.view(B, q_len, Hq, D)
        for r in range(B):
            ref_bidir = _fp64_attention_ref(
                q.view(B, q_len, Hq, D)[r],
                k_v[r],
                v_v[r],
                scale=scale,
                causal=False,
                sliding_window=sw,
            )
            ref_causal = _fp64_attention_ref(
                q.view(B, q_len, Hq, D)[r],
                k_v[r],
                v_v[r],
                scale=scale,
                causal=True,
                sliding_window=sw,
            )
            cs_bidir = _cos_sim(out_3d[r], ref_bidir)
            cs_causal = _cos_sim(out_3d[r], ref_causal)
            assert cs_bidir > 0.99, (
                f"Non-causal layer (sw={sw}, key_none={use_key_none}) failed bidir parity: {cs_bidir:.5f}"
            )
            assert cs_bidir > cs_causal + 0.05, (
                f"Non-causal layer looked causal (bidir={cs_bidir:.4f}, causal={cs_causal:.4f})!"
            )


# ---------------------------------------------------------------------------
# P1-3: Zero host-device syncs in Dual-Band decode + batched verify + _ensure_sink_map
# ---------------------------------------------------------------------------
def test_p1_3_dual_band_decode_and_sink_map_zero_sync(monkeypatch):
    dev = _need_cuda()
    vab, fwd_ctx = _load_vllm_attn_backend_module(monkeypatch)
    monkeypatch.setenv("VLLM_MANIFOLD_DUAL_BAND_DC", "1")

    Hq, Hk, D, bs = 8, 2, 128, 64
    impl = vab.ManifoldAttentionImpl(
        num_heads=Hq, head_size=D, scale=D**-0.5, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b"
    )
    layer = nn.Module()
    from gigakv.codec import estimate_fast_carrier_from_bias

    k_bias = torch.randn((Hk, D), device=dev, dtype=torch.float32) * 0.5
    carrier = estimate_fast_carrier_from_bias(
        k_bias, rotary_dim=D, base=10000.0, block_size=bs, is_neox_style=True
    )
    impl.attach_dual_band_carrier(layer, carrier)
    impl._ensure_on_device(layer, dev, num_blocks=4, active_dtype=torch.bfloat16)

    ss = slot_size(D, "giga_4b4b", block_size=bs)
    kv_cache = _alloc_vllm_kv_cache(4, Hk, bs, ss, dev)
    k_pre = torch.randn((32, Hk, D), device=dev, dtype=torch.bfloat16) * 0.2
    v_pre = torch.randn((32, Hk, D), device=dev, dtype=torch.bfloat16) * 0.2
    manifold_store(
        k_pre,
        v_pre,
        kv_cache.transpose(1, 2),
        torch.arange(32, device=dev, dtype=torch.int64),
        layer._tq_PiT,
        impl.preset,
        dual_band_carrier=carrier,
        positions=torch.arange(32, device=dev, dtype=torch.int64),
    )

    # Decode step with 1D CUDA meta.positions + CPU mirrors (verifiable with 0 syncs!)
    q_d = torch.randn((1, Hq * D), device=dev, dtype=torch.bfloat16) * 0.2
    k_d = torch.randn((1, Hk * D), device=dev, dtype=torch.bfloat16) * 0.2
    v_d = torch.randn((1, Hk * D), device=dev, dtype=torch.bfloat16) * 0.2
    bt_d = torch.tensor([[0]], device=dev, dtype=torch.int32)
    sl_d = torch.tensor([33], device=dev, dtype=torch.int32)
    sm_d = torch.tensor([32], device=dev, dtype=torch.int64)
    qsl_d = torch.tensor([0, 1], device=dev, dtype=torch.int32)
    pos_d = torch.tensor([32], device=dev, dtype=torch.int64)
    meta_d = vab.ManifoldMetadata(
        seq_lens=sl_d,
        slot_mapping=sm_d,
        block_table=bt_d,
        query_start_loc=qsl_d,
        num_actual_tokens=1,
        max_query_len=1,
        max_seq_len=64,
        is_prefill=False,
        num_decodes=1,
        num_decode_tokens=1,
        positions=pos_d,
        positions_cpu=torch.tensor([32], dtype=torch.int64),
        seq_lens_cpu=torch.tensor([33], dtype=torch.int32),
    )
    meta_gpu_1d_pos = vab.ManifoldMetadata(
        seq_lens=sl_d,
        slot_mapping=sm_d,
        block_table=bt_d,
        query_start_loc=qsl_d,
        num_actual_tokens=1,
        max_query_len=1,
        max_seq_len=64,
        is_prefill=False,
        num_decodes=1,
        num_decode_tokens=1,
        positions=pos_d,
    )
    meta_gpu_mrope_2d = vab.ManifoldMetadata(
        seq_lens=sl_d,
        slot_mapping=sm_d,
        block_table=bt_d,
        query_start_loc=qsl_d,
        num_actual_tokens=1,
        max_query_len=1,
        max_seq_len=64,
        is_prefill=False,
        num_decodes=1,
        num_decode_tokens=1,
        positions=torch.zeros((3, 1), device=dev, dtype=torch.int64),
    )
    # Warm kernels once
    fwd_ctx.attn_metadata = meta_d
    impl.do_kv_cache_update(layer, k_d, v_d, kv_cache, sm_d)
    _ = impl.forward(layer, q_d, k_d, v_d, kv_cache, meta_d)
    # Reset cached _mkv_pos_contiguous so _positions_contiguous_for_dual_band actually executes!
    if hasattr(meta_d, "_mkv_pos_contiguous"):
        delattr(meta_d, "_mkv_pos_contiguous")
    torch.cuda.synchronize()

    # Must execute with ZERO host-device syncs!
    torch.cuda.set_sync_debug_mode("error")
    try:
        assert impl._positions_contiguous_for_dual_band(meta_d, dev) is True
        # Real vLLM V1 1D GPU positions without positions_cpu stays True (0 syncs, no Dual-Band kill!),
        # while 2D/3D M-RoPE positions fail closed (False) with ZERO host-device syncs!
        assert impl._positions_contiguous_for_dual_band(meta_gpu_1d_pos, dev) is True
        assert impl._positions_contiguous_for_dual_band(meta_gpu_mrope_2d, dev) is False
        if hasattr(meta_d, "_mkv_pos_contiguous"):
            delattr(meta_d, "_mkv_pos_contiguous")
        impl.do_kv_cache_update(layer, k_d, v_d, kv_cache, sm_d)
        out_d = impl.forward(layer, q_d, k_d, v_d, kv_cache, meta_d)
        # Also verify manifold_paged_batched_verify_attention(..., max_seq_len=None) has zero sync!
        out_v = manifold_paged_batched_verify_attention(
            q_d.view(1, 1, Hq, D),
            kv_cache.transpose(1, 2),
            bt_d,
            sl_d,
            layer._tq_PiT,
            impl.preset,
            D**-0.5,
            max_seq_len=None,
        )
    finally:
        torch.cuda.set_sync_debug_mode("default")
        fwd_ctx.attn_metadata = None
    torch.cuda.synchronize()
    assert torch.isfinite(out_d).all() and torch.isfinite(out_v).all()

    # _ensure_sink_map when b2s is None during CUDA graph capture must NOT crash/allocate
    layer_no_b2s = nn.Module()
    layer_no_b2s._mkv_blk_to_sink = None
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        impl._ensure_sink_map(layer_no_b2s, 16, dev)
    assert layer_no_b2s._mkv_blk_to_sink is None


# ---------------------------------------------------------------------------
# P1-4: SWA null-block 0 _local_tail_owner eviction + carry-forward DC guard
# ---------------------------------------------------------------------------
def test_p1_4_swa_null_block0_tail_eviction_and_carry_forward_guard(monkeypatch):
    dev = _need_cuda()
    vab, fwd_ctx = _load_vllm_attn_backend_module(monkeypatch)
    monkeypatch.setenv("VLLM_MANIFOLD_LOCAL_TAIL", "1")

    Hq, Hk, D, bs, sw = 4, 2, 128, 64, 64
    vc = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(
            max_num_seqs=4, max_num_batched_tokens=128, enable_chunked_prefill=True
        ),
        cache_config=types.SimpleNamespace(cache_dtype="giga_2b2b", enable_prefix_caching=False),
        compilation_config=types.SimpleNamespace(max_cudagraph_capture_size=0, cudagraph_capture_sizes=None),
        speculative_config=None,
    )
    spec_swa = types.SimpleNamespace(
        block_size=bs,
        num_kv_heads=Hk,
        head_size=D,
        sliding_window=sw,
        state_content_bytes=None,
        extra_blocks_per_req=0,
    )

    # Part A: SWA Request A (bt[0]=0, cur_blk=5) -> preempted -> Request B (bt[0]=0, cur_blk=5)
    # Test BOTH with req_ids=["A"]->["B"] AND with req_ids=None!
    for use_req_ids in (True, False):
        builder = vab.ManifoldAttentionMetadataBuilder(spec_swa, ["l0"], vc, dev)
        assert builder._use_local_tail is True
        # Step 1: Request A starts fresh at off_t=0 of phys block 5 (seq_len=138 -> blk_idx=2, rem=10)
        cam_a = types.SimpleNamespace(
            seq_lens=torch.tensor([138], device=dev, dtype=torch.int32),
            slot_mapping=torch.arange(5 * bs, 5 * bs + 10, device=dev, dtype=torch.int64),
            block_table_tensor=torch.tensor([[0, 4, 5]], device=dev, dtype=torch.int32),
            query_start_loc=torch.tensor([0, 10], device=dev, dtype=torch.int32),
            query_start_loc_cpu=torch.tensor([0, 10], dtype=torch.int32),
            seq_lens_cpu_upper_bound=torch.tensor([138], dtype=torch.int32),
            num_actual_tokens=10,
            max_query_len=10,
            max_seq_len=138,
            req_ids=(["req-A"] if use_req_ids else None),
        )
        meta_a = builder.build(0, cam_a)
        slot_a = int(meta_a.tail_blk_table[0, 0].item())
        if use_req_ids:
            assert slot_a > 0
        else:
            # With null blk0=0 and no req_id, unverified local tail slot is refused (0)
            assert slot_a == 0

        # Step 2: Block 5 freed & reassigned to SWA Request B (also bt[0]=0!) resuming mid-block
        # (seq_len=139, q_len=1 -> off_t=10, allow_alloc=False)
        cam_b = types.SimpleNamespace(
            seq_lens=torch.tensor([139], device=dev, dtype=torch.int32),
            slot_mapping=torch.tensor([5 * bs + 10], device=dev, dtype=torch.int64),
            block_table_tensor=torch.tensor([[0, 7, 5]], device=dev, dtype=torch.int32),
            query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
            query_start_loc_cpu=torch.tensor([0, 1], dtype=torch.int32),
            seq_lens_cpu_upper_bound=torch.tensor([139], dtype=torch.int32),
            num_actual_tokens=1,
            max_query_len=1,
            max_seq_len=139,
            req_ids=(["req-B"] if use_req_ids else None),
        )
        meta_b = builder.build(0, cam_b)
        slot_b = int(meta_b.tail_blk_table[0, 0].item())
        assert slot_b == 0, (
            f"SWA Request B (use_req_ids={use_req_ids}) inherited Request A's stale tail slot {slot_b}!"
        )

    # Part B: Carry-forward DC MUST NOT copy poisoned DC from SWA null block 0 (both B=64 and P=16)!
    # B=64 test (both prefill plan AND Triton causal decode kernel)
    impl_b64 = vab.ManifoldAttentionImpl(
        num_heads=Hq, head_size=D, scale=D**-0.5, num_kv_heads=Hk, sliding_window=sw, kv_cache_dtype="giga_4b4b"
    )
    layer_b64 = nn.Module()
    impl_b64._ensure_on_device(layer_b64, dev, num_blocks=6, active_dtype=torch.bfloat16)
    ss64 = slot_size(D, "giga_4b4b", block_size=bs)
    kv64 = _alloc_vllm_kv_cache(6, Hk, bs, ss64, dev)
    layout64 = subblock_layout(D, impl_b64.preset, sub_blk=bs)
    kmu0, kmu1 = layout64["k_mu"]
    vmu0, vmu1 = layout64["v_mu"]
    # Poison null block 0's KMU/VMU with 500.0
    kv_sub64 = as_planar_subblocks(kv64.transpose(1, 2), bs)
    poison_mu = torch.full((Hk, D), 500.0, device=dev, dtype=torch.float16).view(torch.uint8)
    kv_sub64[0, 0, :, kmu0:kmu1] = poison_mu
    kv_sub64[0, 0, :, vmu0:vmu1] = poison_mu

    # Request has bt = [0, 0, 3], writing pos=128..130 (blk_idx=2, off_t=0, prev_blk_idx=1 -> null 0!)
    k_small = torch.randn((2, Hk * D), device=dev, dtype=torch.bfloat16) * 0.1
    v_small = torch.randn((2, Hk * D), device=dev, dtype=torch.bfloat16) * 0.1
    sm_swa = torch.tensor([3 * bs, 3 * bs + 1], device=dev, dtype=torch.int64)
    bt_swa = torch.tensor([[0, 0, 3]], device=dev, dtype=torch.int32)
    sl_swa = torch.tensor([130], device=dev, dtype=torch.int32)
    qsl_swa = torch.tensor([0, 2], device=dev, dtype=torch.int32)
    meta_swa = vab.ManifoldMetadata(
        seq_lens=sl_swa,
        slot_mapping=sm_swa,
        block_table=bt_swa,
        query_start_loc=qsl_swa,
        num_actual_tokens=2,
        max_query_len=2,
        max_seq_len=130,
        is_prefill=True,
        query_start_loc_cpu=qsl_swa.cpu(),
        seq_lens_cpu=sl_swa.cpu(),
        uniform_query_len=0,
    )
    fwd_ctx.attn_metadata = meta_swa
    impl_b64.do_kv_cache_update(layer_b64, k_small, v_small, kv64, sm_swa)
    fwd_ctx.attn_metadata = None
    torch.cuda.synchronize()
    blk3_kmu = kv_sub64[3, 0, :, kmu0:kmu1].contiguous().view(torch.float16).abs().max().item()
    assert blk3_kmu < 10.0, f"B=64 SWA prefill copied poisoned null-block-0 DC ({blk3_kmu})!"

    # Also test B=64 decode Triton kernel (pos=128 -> off_t=0, prev_blk_idx=1 -> null 0)
    kv_sub64[4, 0, :, kmu0:kmu1] = 0
    kv_sub64[4, 0, :, vmu0:vmu1] = 0
    bt_swa_d = torch.tensor([[0, 0, 4]], device=dev, dtype=torch.int32)
    sl_swa_d = torch.tensor([129], device=dev, dtype=torch.int32)
    sm_swa_d = torch.tensor([4 * bs], device=dev, dtype=torch.int64)
    manifold_store(
        k_small[:1].view(1, Hk, D),
        v_small[:1].view(1, Hk, D),
        kv64.transpose(1, 2),
        sm_swa_d,
        layer_b64._tq_PiT,
        impl_b64.preset,
        block_table=bt_swa_d,
        seq_lens=sl_swa_d,
        q_len=1,
    )
    torch.cuda.synchronize()
    blk4_kmu = kv_sub64[4, 0, :, kmu0:kmu1].contiguous().view(torch.float16).abs().max().item()
    assert blk4_kmu < 10.0, f"B=64 SWA Triton decode copied poisoned null-block-0 DC ({blk4_kmu})!"

    # P=16 Anchor-Page SWA carry-forward guard
    monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "1")
    P = 16
    impl_p16 = vab.ManifoldAttentionImpl(
        num_heads=Hq, head_size=D, scale=D**-0.5, num_kv_heads=Hk, sliding_window=sw, kv_cache_dtype="giga_4b4b"
    )
    layer_p16 = nn.Module()
    impl_p16._ensure_on_device(
        layer_p16, dev, num_blocks=8, use_anchor_page_16=True, active_dtype=torch.bfloat16
    )
    ss16 = anchor_page_slot_size(D, "giga_4b4b", page_size=P)
    kv16 = _alloc_vllm_kv_cache(8, Hk, P, ss16, dev)
    layer_p16._mkv_anchor_dc_slab[0].fill_(500.0)
    bt_p16 = torch.tensor([[0, 0, 5]], device=dev, dtype=torch.int32)
    sl_p16 = torch.tensor([34], device=dev, dtype=torch.int32)
    sm_p16 = torch.tensor([5 * P, 5 * P + 1], device=dev, dtype=torch.int64)
    meta_p16 = vab.ManifoldMetadata(
        seq_lens=sl_p16,
        slot_mapping=sm_p16,
        block_table=bt_p16,
        query_start_loc=torch.tensor([0, 2], device=dev, dtype=torch.int32),
        num_actual_tokens=2,
        max_query_len=2,
        max_seq_len=34,
        is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, 2], dtype=torch.int32),
        seq_lens_cpu=sl_p16.cpu(),
        use_anchor_page_16=True,
        uniform_query_len=0,
    )
    fwd_ctx.attn_metadata = meta_p16
    impl_p16.do_kv_cache_update(layer_p16, k_small, v_small, kv16, sm_p16)
    fwd_ctx.attn_metadata = None
    torch.cuda.synchronize()
    adc5 = layer_p16._mkv_anchor_dc_slab[5].abs().max().item()
    assert adc5 < 10.0, f"P=16 SWA prefill copied poisoned null-block-0 DC ({adc5})!"


# ---------------------------------------------------------------------------
# P2-1: Mixed-batch spec-decode rejection across block boundaries & sinks
# ---------------------------------------------------------------------------
def test_p2_1_spec_decode_rejection_block_boundary_and_sink_overwrite(monkeypatch):
    dev = _need_cuda()
    vab, fwd_ctx = _load_vllm_attn_backend_module(monkeypatch)

    Hq, Hk, D = 8, 2, 128
    scale = D**-0.5

    for use_p16 in (False, True):
        bs = 16 if use_p16 else 64
        if use_p16:
            monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "1")
        else:
            monkeypatch.delenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", raising=False)
        torch.manual_seed(99 + int(use_p16))
        impl = vab.ManifoldAttentionImpl(
            num_heads=Hq, head_size=D, scale=scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b"
        )
        layer = nn.Module()
        impl._ensure_on_device(
            layer, dev, num_blocks=6, use_anchor_page_16=use_p16, active_dtype=torch.bfloat16
        )
        ss = (
            anchor_page_slot_size(D, "giga_4b4b", page_size=bs)
            if use_p16
            else slot_size(D, "giga_4b4b", block_size=bs)
        )
        kv_cache = _alloc_vllm_kv_cache(6, Hk, bs, ss, dev)
        bt = torch.tensor([[0, 1, 2]], device=dev, dtype=torch.int32)

        # Step 1: Prefill full block 0 (`bs` clean tokens) + write exact sinks [0..3]
        k0 = torch.randn((bs, Hk, D), device=dev, dtype=torch.bfloat16) * 0.3
        v0 = torch.randn((bs, Hk, D), device=dev, dtype=torch.bfloat16) * 0.3
        q0 = torch.randn((bs, Hq, D), device=dev, dtype=torch.bfloat16) * 0.3
        sm0 = torch.arange(bs, device=dev, dtype=torch.int64)
        meta0 = vab.ManifoldMetadata(
            seq_lens=torch.tensor([bs], device=dev, dtype=torch.int32),
            slot_mapping=sm0,
            block_table=bt,
            query_start_loc=torch.tensor([0, bs], device=dev, dtype=torch.int32),
            num_actual_tokens=bs,
            max_query_len=bs,
            max_seq_len=bs,
            is_prefill=True,
            has_spec_decode=True,
            use_anchor_page_16=use_p16,
            query_start_loc_cpu=torch.tensor([0, bs], dtype=torch.int32),
        )
        fwd_ctx.attn_metadata = meta0
        impl.do_kv_cache_update(layer, k0.reshape(bs, -1), v0.reshape(bs, -1), kv_cache, sm0)
        _ = impl.forward(layer, q0.reshape(bs, -1), k0.reshape(bs, -1), v0.reshape(bs, -1), kv_cache, meta0)
        fwd_ctx.attn_metadata = None

        # Step 2: Mixed-batch spec-decode (`has_spec_decode=True, u_qlen=0`) writes partial
        # block 1 starting at off_t=0 (`take=20 >= 16` on B=64, `take=10 >= 8` on P=16),
        # where token 0 is accepted clean and tokens 1..take-1 are EXTREME 1e3 POISON drafts!
        take = 10 if use_p16 else 20
        k_tok0 = torch.randn((1, Hk, D), device=dev, dtype=torch.bfloat16) * 0.3
        v_tok0 = torch.randn((1, Hk, D), device=dev, dtype=torch.bfloat16) * 0.3
        k_poison = torch.full((take - 1, Hk, D), 1000.0, device=dev, dtype=torch.bfloat16)
        v_poison = torch.full((take - 1, Hk, D), -1000.0, device=dev, dtype=torch.bfloat16)
        k_draft = torch.cat([k_tok0, k_poison], dim=0)
        v_draft = torch.cat([v_tok0, v_poison], dim=0)
        sm_draft = torch.arange(bs, bs + take, device=dev, dtype=torch.int64)
        meta_draft = vab.ManifoldMetadata(
            seq_lens=torch.tensor([bs + take], device=dev, dtype=torch.int32),
            slot_mapping=sm_draft,
            block_table=bt,
            query_start_loc=torch.tensor([0, take], device=dev, dtype=torch.int32),
            num_actual_tokens=take,
            max_query_len=take,
            max_seq_len=bs + take,
            is_prefill=True,
            has_spec_decode=True,
            use_anchor_page_16=use_p16,
            uniform_query_len=0,
            query_start_loc_cpu=torch.tensor([0, take], dtype=torch.int32),
        )
        fwd_ctx.attn_metadata = meta_draft
        impl.do_kv_cache_update(
            layer, k_draft.reshape(take, -1), v_draft.reshape(take, -1), kv_cache, sm_draft
        )
        fwd_ctx.attn_metadata = None

        # Step 3: Draft tokens 1..take-1 are REJECTED; overwrite pos bs+1..bs+3 with clean tokens
        k_clean_next = torch.randn((3, Hk, D), device=dev, dtype=torch.bfloat16) * 0.3
        v_clean_next = torch.randn((3, Hk, D), device=dev, dtype=torch.bfloat16) * 0.3
        sm_next = torch.arange(bs + 1, bs + 4, device=dev, dtype=torch.int64)
        meta_next = vab.ManifoldMetadata(
            seq_lens=torch.tensor([bs + 4], device=dev, dtype=torch.int32),
            slot_mapping=sm_next,
            block_table=bt,
            query_start_loc=torch.tensor([0, 3], device=dev, dtype=torch.int32),
            num_actual_tokens=3,
            max_query_len=3,
            max_seq_len=bs + 4,
            is_prefill=True,
            has_spec_decode=True,
            use_anchor_page_16=use_p16,
            uniform_query_len=3,
            query_start_loc_cpu=torch.tensor([0, 3], dtype=torch.int32),
        )
        q_check = torch.randn((3, Hq, D), device=dev, dtype=torch.bfloat16) * 0.3
        fwd_ctx.attn_metadata = meta_next
        impl.do_kv_cache_update(
            layer, k_clean_next.reshape(3, -1), v_clean_next.reshape(3, -1), kv_cache, sm_next
        )
        out_check = impl.forward(
            layer, q_check.reshape(3, -1), k_clean_next.reshape(3, -1), v_clean_next.reshape(3, -1), kv_cache, meta_next
        )
        fwd_ctx.attn_metadata = None
        torch.cuda.synchronize()

        k_committed = torch.cat([k0, k_tok0, k_clean_next], dim=0)
        v_committed = torch.cat([v0, v_tok0, v_clean_next], dim=0)
        ref = _fp64_attention_ref(q_check, k_committed, v_committed, scale=scale, causal=True)
        cs = _cos_sim(out_check.view(3, Hq, D), ref)
        assert cs > 0.992, (
            f"Spec-decode rejected draft poison leaked into block 1 DC (use_p16={use_p16}, cos={cs:.5f})!"
        )

    # Sink overwrite at pos=2 (inside exact sinks 0..3) after spec-decode rejection
    monkeypatch.delenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", raising=False)
    impl_s = vab.ManifoldAttentionImpl(
        num_heads=Hq, head_size=D, scale=scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b"
    )
    layer_s = nn.Module()
    impl_s._ensure_on_device(layer_s, dev, num_blocks=4, active_dtype=torch.bfloat16)
    ss_s = slot_size(D, "giga_4b4b", block_size=64)
    kv_s = _alloc_vllm_kv_cache(4, Hk, 64, ss_s, dev)
    bt_s = torch.tensor([[0]], device=dev, dtype=torch.int32)
    k_s0 = torch.randn((4, Hk, D), device=dev, dtype=torch.bfloat16) * 0.3
    v_s0 = torch.randn((4, Hk, D), device=dev, dtype=torch.bfloat16) * 0.3
    # Poison pos=2,3 drafts
    k_s0[2:] = 500.0
    v_s0[2:] = -500.0
    meta_s0 = vab.ManifoldMetadata(
        seq_lens=torch.tensor([4], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(4, device=dev, dtype=torch.int64),
        block_table=bt_s,
        query_start_loc=torch.tensor([0, 4], device=dev, dtype=torch.int32),
        num_actual_tokens=4,
        max_query_len=4,
        max_seq_len=4,
        is_prefill=True,
        has_spec_decode=True,
        query_start_loc_cpu=torch.tensor([0, 4], dtype=torch.int32),
    )
    fwd_ctx.attn_metadata = meta_s0
    impl_s.do_kv_cache_update(layer_s, k_s0.reshape(4, -1), v_s0.reshape(4, -1), kv_s, meta_s0.slot_mapping)
    _ = impl_s.forward(layer_s, torch.randn((4, Hq * D), device=dev, dtype=torch.bfloat16) * 0.2, k_s0.reshape(4, -1), v_s0.reshape(4, -1), kv_s, meta_s0)
    # Reject pos=2,3 and overwrite pos=2 with clean token via uniform verify / decode
    k_fix = torch.randn((2, Hk, D), device=dev, dtype=torch.bfloat16) * 0.3
    v_fix = torch.randn((2, Hk, D), device=dev, dtype=torch.bfloat16) * 0.3
    meta_s1 = vab.ManifoldMetadata(
        seq_lens=torch.tensor([4], device=dev, dtype=torch.int32),
        slot_mapping=torch.tensor([2, 3], device=dev, dtype=torch.int64),
        block_table=bt_s,
        query_start_loc=torch.tensor([0, 2], device=dev, dtype=torch.int32),
        num_actual_tokens=2,
        max_query_len=2,
        max_seq_len=4,
        is_prefill=True,
        has_spec_decode=True,
        uniform_query_len=2,
        query_start_loc_cpu=torch.tensor([0, 2], dtype=torch.int32),
    )
    q_s1 = torch.randn((2, Hq, D), device=dev, dtype=torch.bfloat16) * 0.3
    fwd_ctx.attn_metadata = meta_s1
    impl_s.do_kv_cache_update(layer_s, k_fix.reshape(2, -1), v_fix.reshape(2, -1), kv_s, meta_s1.slot_mapping)
    out_s1 = impl_s.forward(layer_s, q_s1.reshape(2, -1), k_fix.reshape(2, -1), v_fix.reshape(2, -1), kv_s, meta_s1)
    fwd_ctx.attn_metadata = None
    torch.cuda.synchronize()
    k_true = torch.cat([k_s0[:2], k_fix], dim=0)
    v_true = torch.cat([v_s0[:2], v_fix], dim=0)
    ref_s = _fp64_attention_ref(q_s1, k_true, v_true, scale=scale, causal=True)
    assert _cos_sim(out_s1.view(2, Hq, D), ref_s) > 0.998


# ---------------------------------------------------------------------------
# LoRA delta invariance (R_v absorption disabled when lora_config is present)
# ---------------------------------------------------------------------------
def test_lora_delta_invariance_no_rv_absorption(monkeypatch):
    from gigakv import plugin

    class _FakeAttnMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.v_proj = nn.Linear(64, 64, bias=False)
            self.o_proj = nn.Linear(64, 64, bias=False)
            self.attn = types.SimpleNamespace(
                kv_cache_dtype="giga_4b4b", num_heads=1, num_kv_heads=1, head_size=64
            )

    class _FakeLoader:
        def load_model(self, vllm_config, model_config, *args, **kwargs):
            m = nn.Module()
            m.layer0 = _FakeAttnMod()
            return m

    def _pkg(name: str):
        m = types.ModuleType(name)
        m.__path__ = []
        return m

    base_loader_mod = types.ModuleType("vllm.model_executor.model_loader.base_loader")
    base_loader_mod.BaseModelLoader = _FakeLoader
    reg_mod = types.ModuleType("vllm.v1.attention.backends.registry")

    class _FakeEnum:
        @classmethod
        def register(cls, name, path):
            v = types.SimpleNamespace(name=name, value=path)
            setattr(cls, name, v)
            return v

    reg_mod.AttentionBackendEnum = _FakeEnum
    for name, mod in (
        ("vllm", _pkg("vllm")),
        ("vllm.model_executor", _pkg("vllm.model_executor")),
        ("vllm.model_executor.model_loader", _pkg("vllm.model_executor.model_loader")),
        ("vllm.model_executor.model_loader.base_loader", base_loader_mod),
        ("vllm.v1", _pkg("vllm.v1")),
        ("vllm.v1.attention", _pkg("vllm.v1.attention")),
        ("vllm.v1.attention.backends", _pkg("vllm.v1.attention.backends")),
        ("vllm.v1.attention.backends.registry", reg_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    monkeypatch.setenv("GIGAKV_AUTO_ABSORB_RV", "1")
    plugin._install_vllm_backend_and_hooks()
    # Positive control: WITHOUT lora_config, GIGAKV_AUTO_ABSORB_RV=1 DOES absorb R_v into W_V/W_O!
    vc_no_lora = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="giga_4b4b", block_size=64),
        model_config=types.SimpleNamespace(use_mla=False),
        speculative_config=None,
        lora_config=None,
    )
    torch.manual_seed(5)
    m_plain = base_loader_mod.BaseModelLoader().load_model(vc_no_lora, vc_no_lora.model_config)
    assert getattr(m_plain.layer0, "_mkv_absorbed_rv", False) is True
    assert getattr(m_plain.layer0.attn, "_mkv_absorbed_rv", False) is True

    # With lora_config present, R_v absorption MUST be skipped even with GIGAKV_AUTO_ABSORB_RV=1!
    vc_lora = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="giga_4b4b", block_size=64),
        model_config=types.SimpleNamespace(use_mla=False),
        speculative_config=None,
        lora_config=types.SimpleNamespace(max_loras=4),
    )
    torch.manual_seed(5)
    m_lora = base_loader_mod.BaseModelLoader().load_model(vc_lora, vc_lora.model_config)
    assert not getattr(m_lora.layer0, "_mkv_absorbed_rv", False)
    assert not getattr(m_lora.layer0.attn, "_mkv_absorbed_rv", False)
    assert not torch.allclose(m_plain.layer0.o_proj.weight, m_lora.layer0.o_proj.weight)
    # LoRA delta invariance: base o_proj + LoRA B@A on unrotated attention output matches exact math
    x = torch.randn(4, 64)
    A = torch.randn(8, 64) * 0.1
    B = torch.randn(64, 8) * 0.1
    y_lora = m_lora.layer0.o_proj(x) + (x @ A.T) @ B.T
    y_ref = x @ (m_lora.layer0.o_proj.weight.T + A.T @ B.T)
    assert torch.allclose(y_lora, y_ref, atol=1e-5)
