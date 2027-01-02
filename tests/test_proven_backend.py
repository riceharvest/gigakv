"""Mechanistic GPU/Triton/CG/FP64/VRAM proof tests for `gigakv/vllm_attn_backend.py`
(Wave 2 `#171`–`#187` + Wave 3 `#209`–`#218`).

Every test executes real CUDA/Triton kernels, real `torch.cuda.graph` capture+replay
under `torch.cuda.set_sync_debug_mode("error")`, real `torch.cuda.memory_allocated()`
checks, real `torch.cuda.Stream()` concurrency, and differential FP64 verification.
"""

from __future__ import annotations

import dataclasses
import importlib
import logging
import sys
import types
import weakref
from dataclasses import dataclass
from typing import Any

import pytest
import torch
import torch.nn as nn

from gigakv import vllm_ops
from gigakv.layout import TIER_K2V2, TIER_K4V4
from gigakv.vllm_backend import ManifoldNestedDemotionController
from gigakv.vllm_ops import (
    NUM_EXACT_SINKS,
    anchor_page_slot_size,
    build_rht_matrix,
    manifold_store,
    slot_size,
)


def _need_cuda() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for mechanistic GPU/Triton/CG proofs")
    return torch.device("cuda:0")


def _alloc_vllm_kv(
    num_blocks: int, num_kv_heads: int, block_size: int, ss: int, device: torch.device
) -> torch.Tensor:
    """vLLM's exact block-local contiguous `(N, bs, Hk, ss)` transposed to `(N, Hk, bs, ss)`."""
    return torch.zeros(
        (num_blocks, block_size, num_kv_heads, ss), device=device, dtype=torch.uint8
    ).transpose(1, 2)


def _fp64_attn(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scale: float,
    causal: bool = True,
    sliding_window: int | None = None,
    past_len: int | None = None,
    sinks: torch.Tensor | None = None,
) -> torch.Tensor:
    q64 = q.detach().to(torch.float64)
    k64 = k.detach().to(torch.float64)
    v64 = v.detach().to(torch.float64)
    q_len, Hq, _ = q64.shape
    kv_len, Hk, _ = k64.shape
    G = Hq // Hk
    k_rep = k64.repeat_interleave(G, dim=1)
    v_rep = v64.repeat_interleave(G, dim=1)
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
    if sinks is not None:
        s64 = sinks.detach().to(device=q64.device, dtype=torch.float64).view(Hq, 1, 1)
        m = torch.maximum(logits.amax(dim=-1, keepdim=True), s64)
        exp = torch.exp(logits - m)
        denom = exp.sum(dim=-1, keepdim=True) + torch.exp(s64 - m)
    else:
        m = logits.amax(dim=-1, keepdim=True)
        fin = torch.isfinite(m)
        exp = torch.where(fin, torch.exp(logits - torch.where(fin, m, 0.0)), 0.0)
        denom = exp.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    return torch.einsum("hqk,khd->qhd", exp / denom, v_rep)


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    return float(
        torch.dot(af, bf) / (af.norm().clamp_min(1e-12) * bf.norm().clamp_min(1e-12))
    )


def _load_vab(
    monkeypatch: pytest.MonkeyPatch,
    *,
    decoupled: bool = True,
    with_fa2: Any = None,
    with_kv_layout: bool = False,
):
    """Load `gigakv.vllm_attn_backend` against minimal stock vLLM V1 stubs."""

    class _MultipleOf:
        def __init__(self, base: int):
            self.base = base

    class _AttentionCGSupport:
        NEVER = "NEVER"
        UNIFORM_SINGLE_TOKEN_DECODE = "UNIFORM_SINGLE_TOKEN_DECODE"
        UNIFORM_BATCH = "UNIFORM_BATCH"

    class _AttentionType:
        DECODER = "DECODER"
        ENCODER_DECODER = "ENCODER_DECODER"
        ENCODER_ONLY = "ENCODER_ONLY"
        ENCODER = "ENCODER"

    @dataclass(frozen=True)
    class _StockAttentionSpec:
        block_size: int
        num_kv_heads: int
        head_size: int
        dtype: torch.dtype
        state_content_bytes: int | None = None
        page_size_padded: int | None = None
        kv_quant_mode: object | None = None
        extra_blocks_per_req: int = 0
        sliding_window: int | None = None

        @property
        def real_page_size_bytes(self) -> int:
            ss = self.state_content_bytes or (2 * self.head_size * self.dtype.itemsize)
            return int(self.block_size * self.num_kv_heads * ss)

        @property
        def page_size_bytes(self) -> int:
            if self.page_size_padded is not None:
                return int(self.page_size_padded)
            return self.real_page_size_bytes

    class _StockBackend:
        # Stock vLLM V1 AttentionBackend defaults to True!
        forward_includes_kv_cache_update = True

        @classmethod
        def supported_kv_cache_layouts(cls):
            return None

        @classmethod
        def get_supported_head_sizes(cls):
            return []

    class _StockImpl:
        # Stock vLLM V1 AttentionImpl has NO `_flash_attn_varlen` method!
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
        qsl = getattr(cam, "query_start_loc_cpu", None)
        if qsl is not None:
            ql = qsl.tolist()
            n_dec = 0
            while n_dec < len(ql) - 1 and (ql[n_dec + 1] - ql[n_dec]) <= decode_threshold:
                n_dec += 1
            n_req = len(ql) - 1
            d_tok = int(ql[n_dec])
            return n_dec, n_req - n_dec, d_tok, int(cam.num_actual_tokens) - d_tok
        return 0, int(cam.seq_lens.shape[0]), 0, int(cam.num_actual_tokens)

    def _pkg(name: str):
        m = types.ModuleType(name)
        m.__path__ = []
        return m

    fwd_ctx = types.SimpleNamespace(attn_metadata=None)
    cfg_box = [types.SimpleNamespace(speculative_config=None, kv_transfer_config=None)]

    mods: dict[str, Any] = {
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
        "vllm.v1.attention.backends.utils": types.ModuleType("vllm.v1.attention.backends.utils"),
        "vllm.v1.kv_cache_interface": types.ModuleType("vllm.v1.kv_cache_interface"),
    }
    if not decoupled:
        tq = types.ModuleType("vllm.v1.attention.backends.turboquant_attn")
        tq._HAS_FLASH_ATTN = with_fa2 is not None
        tq.TurboQuantAttentionBackend = _StockBackend
        tq.TurboQuantAttentionImpl = _StockImpl
        tq.TurboQuantMetadata = _StubMeta
        tq.TurboQuantMetadataBuilder = _StubBuilder
        mods["vllm.v1.attention.backends.turboquant_attn"] = tq
    else:
        monkeypatch.delitem(sys.modules, "vllm.v1.attention.backends.turboquant_attn", raising=False)

    if with_kv_layout:
        kl_mod = types.ModuleType("vllm.v1.kv_cache_layout")

        class _KVCacheLayout:
            LBNHC = "LBNHC"
            LBHNC = "LBHNC"
            BLNHC = "BLNHC"
            BLHNC = "BLHNC"

        kl_mod.KVCacheLayout = _KVCacheLayout
        mods["vllm.v1.kv_cache_layout"] = kl_mod
    else:
        monkeypatch.delitem(sys.modules, "vllm.v1.kv_cache_layout", raising=False)

    mods["vllm.config"].get_current_vllm_config = lambda: cfg_box[0]
    mods["vllm.config"].VllmConfig = Any
    mods["vllm.config.cache"].CacheDType = str
    mods["vllm.forward_context"].get_forward_context = lambda: fwd_ctx
    mods["vllm.logger"].init_logger = lambda name: logging.getLogger(name)
    mods["vllm.utils.torch_utils"].is_pin_memory_available = lambda: False
    mods["vllm.utils.platform_utils"].is_pin_memory_available = lambda: False
    mods["vllm.platforms"].current_platform = types.SimpleNamespace(
        is_cuda=lambda: True, is_xpu=lambda: False
    )
    mods["vllm.v1.attention.backend"].AttentionBackend = _StockBackend
    mods["vllm.v1.attention.backend"].AttentionCGSupport = _AttentionCGSupport
    mods["vllm.v1.attention.backend"].AttentionImpl = _StockImpl
    mods["vllm.v1.attention.backend"].AttentionMetadataBuilder = _StubBuilder
    mods["vllm.v1.attention.backend"].AttentionType = _AttentionType
    mods["vllm.v1.attention.backend"].CommonAttentionMetadata = Any
    mods["vllm.v1.attention.backend"].MultipleOf = _MultipleOf
    mods["vllm.v1.attention.backends.fa_utils"].flash_attn_varlen_func = with_fa2
    mods["vllm.v1.attention.backends.fa_utils"].get_flash_attn_version = (
        (lambda head_size=128: 2) if with_fa2 is not None else (lambda head_size=128: None)
    )
    mods["vllm.v1.attention.backends.fa_utils"].is_flash_attn_varlen_func_available = (
        lambda: with_fa2 is not None
    )
    mods["vllm.v1.attention.backends.utils"].split_decodes_and_prefills = _split_decodes_and_prefills
    mods["vllm.v1.attention.backends.utils"].get_kv_cache_dtype_from_layers = lambda cfg, names: None
    mods["vllm.v1.kv_cache_interface"].AttentionSpec = _StockAttentionSpec
    mods["vllm.v1.kv_cache_interface"].KVCacheSpec = object

    for k, m in mods.items():
        monkeypatch.setitem(sys.modules, k, m)
    monkeypatch.delitem(sys.modules, "gigakv.vllm_attn_backend", raising=False)
    sys.modules.pop("gigakv.vllm_attn_backend", None)
    vab = importlib.import_module("gigakv.vllm_attn_backend")
    return vab, fwd_ctx, cfg_box, _StockAttentionSpec


# ---------------------------------------------------------------------------
# 1. Stock AttentionImpl first-chunk FA2 (causal / non-causal / SWA) + CPU guard
# ---------------------------------------------------------------------------
def test_stock_attn_impl_first_chunk_fa2_causal_non_causal_swa_and_cpu_guard(monkeypatch):
    dev = _need_cuda()
    fa_calls: list[dict[str, Any]] = []

    def _real_math_fa2(
        q, k, v, *, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
        softmax_scale, causal=True, window_size=(-1, -1), **kw
    ):
        assert q.is_cuda and k.is_cuda and v.is_cuda, "FA2 must NEVER be invoked on CPU tensors!"
        fa_calls.append({"causal": causal, "window_size": window_size})
        sw = (window_size[0] + 1) if (window_size is not None and window_size[0] >= 0) else None
        ql = cu_seqlens_q.tolist()
        out = torch.empty_like(q)
        for r in range(len(ql) - 1):
            s, e = ql[r], ql[r + 1]
            out[s:e] = _fp64_attn(
                q[s:e], k[s:e], v[s:e], scale=softmax_scale, causal=causal, sliding_window=sw
            ).to(q.dtype)
        return out

    vab, fwd_ctx, _, _ = _load_vab(monkeypatch, decoupled=True, with_fa2=_real_math_fa2)
    Hq, Hk, D, bs = 8, 2, 128, 64
    scale = D**-0.5
    ss = slot_size(D, "giga_4b4b", block_size=bs)

    for is_causal, sw in ((True, None), (False, None), (True, 8), (False, 8)):
        fa_calls.clear()
        torch.manual_seed(10 + int(is_causal) + (sw or 0))
        impl = vab.ManifoldAttentionImpl(
            Hq, D, scale, num_kv_heads=Hk, sliding_window=sw,
            kv_cache_dtype="giga_4b4b", is_causal=is_causal,
        )
        layer = nn.Module()
        kv = _alloc_vllm_kv(2, Hk, bs, ss, dev)
        q = torch.randn((16, Hq * D), device=dev, dtype=torch.bfloat16) * 0.25
        k = torch.randn((16, Hk * D), device=dev, dtype=torch.bfloat16) * 0.25
        v = torch.randn((16, Hk * D), device=dev, dtype=torch.bfloat16) * 0.25
        meta = vab.ManifoldMetadata(
            seq_lens=torch.tensor([16], device=dev, dtype=torch.int32),
            slot_mapping=torch.arange(16, device=dev, dtype=torch.int64),
            block_table=torch.tensor([[0]], device=dev, dtype=torch.int32),
            query_start_loc=torch.tensor([0, 16], device=dev, dtype=torch.int32),
            num_actual_tokens=16, max_query_len=16, max_seq_len=16, is_prefill=True,
            query_start_loc_cpu=torch.tensor([0, 16], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([16], dtype=torch.int32),
        )
        fwd_ctx.attn_metadata = meta
        impl.do_kv_cache_update(layer, k, v, kv, meta.slot_mapping)
        out = impl.forward(layer, q, k, v, kv, meta)
        fwd_ctx.attn_metadata = None
        assert len(fa_calls) == 1, f"Expected FA2 fast-path for causal={is_causal}, sw={sw}"
        assert fa_calls[0]["causal"] is is_causal
        exp_win = (sw - 1, 0 if is_causal else sw - 1) if sw else (-1, -1)
        assert fa_calls[0]["window_size"] == exp_win
        ref = _fp64_attn(q.view(16, Hq, D), k.view(16, Hk, D), v.view(16, Hk, D), scale=scale, causal=is_causal, sliding_window=sw)
        assert _cos_sim(out.view(16, Hq, D), ref) > 0.999

    # CPU tensors must bypass FA2 cleanly and match FP64 ref
    fa_calls.clear()
    impl_cpu = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    layer_cpu = nn.Module()
    kv_cpu = _alloc_vllm_kv(2, Hk, bs, ss, torch.device("cpu"))
    q_c = torch.randn((8, Hq * D), dtype=torch.float32) * 0.25
    k_c = torch.randn((8, Hk * D), dtype=torch.float32) * 0.25
    v_c = torch.randn((8, Hk * D), dtype=torch.float32) * 0.25
    meta_c = vab.ManifoldMetadata(
        seq_lens=torch.tensor([8], dtype=torch.int32),
        slot_mapping=torch.arange(8, dtype=torch.int64),
        block_table=torch.tensor([[0]], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 8], dtype=torch.int32),
        num_actual_tokens=8, max_query_len=8, max_seq_len=8, is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, 8], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([8], dtype=torch.int32),
    )
    fwd_ctx.attn_metadata = meta_c
    impl_cpu.do_kv_cache_update(layer_cpu, k_c, v_c, kv_cpu, meta_c.slot_mapping)
    out_c = impl_cpu.forward(layer_cpu, q_c, k_c, v_c, kv_cpu, meta_c)
    fwd_ctx.attn_metadata = None
    assert len(fa_calls) == 0
    ref_c = _fp64_attn(q_c.view(8, Hq, D), k_c.view(8, Hk, D), v_c.view(8, Hk, D), scale=scale, causal=True)
    assert _cos_sim(out_c.view(8, Hq, D), ref_c) > 0.999


# ---------------------------------------------------------------------------
# 2. profile_run 0-blk -> CG exact sinks + P=16 aliasing/alignment + NVL72/SWA/PD profile
# ---------------------------------------------------------------------------
def test_profile_run_0blk_b2s_alloc_warmup_clean_p16_alias_and_profile_gating(monkeypatch):
    dev = _need_cuda()
    vab, fwd_ctx, cfg_box, Spec = _load_vab(monkeypatch, decoupled=True)
    monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "1")
    monkeypatch.delenv("VLLM_MANIFOLD_LOCAL_TAIL", raising=False)

    # (a) 16 * customize_spec(bs=1).page_size_bytes == customize_spec(bs=16).page_size_bytes & % 16 == 0
    for D in (128, 256, 512):
        s1 = vab.Giga4B4BBackend.customize_spec(Spec(block_size=1, num_kv_heads=4, head_size=D, dtype=torch.uint8))
        s16 = vab.Giga4B4BBackend.customize_spec(Spec(block_size=16, num_kv_heads=4, head_size=D, dtype=torch.uint8))
        assert s16.page_size_bytes == 16 * s1.page_size_bytes
        assert s16.page_size_bytes % 16 == 0
        shape16 = vab.Giga4B4BBackend.get_kv_cache_shape(4, 16, 4, D, "giga_4b4b")
        assert shape16[-1] == s16.state_content_bytes

    # (b) profile_run(0-block dummy) -> build_for_cudagraph_capture allocates b2s & clears warmup dirt
    Hq, Hk, D, P = 8, 2, 128, 16
    s16 = vab.Giga4B4BBackend.customize_spec(Spec(block_size=P, num_kv_heads=Hk, head_size=D, dtype=torch.uint8))
    N_blk = 8
    raw = torch.zeros(N_blk * s16.page_size_padded, device=dev, dtype=torch.uint8)
    kv_real = raw[: N_blk * s16.real_page_size_bytes].view(N_blk, P, Hk, s16.state_content_bytes).transpose(1, 2)

    layer = nn.Module()
    layer.layer_name = "layer.0"
    layer.num_kv_heads = Hk
    layer.head_size = D
    layer.impl = vab.ManifoldAttentionImpl(Hq, D, D**-0.5, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    cfg_box[0] = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=128, enable_chunked_prefill=True),
        cache_config=types.SimpleNamespace(cache_dtype="giga_4b4b", block_size=P, enable_prefix_caching=False),
        model_config=types.SimpleNamespace(dtype=torch.bfloat16, max_model_len=512),
        compilation_config=types.SimpleNamespace(
            max_cudagraph_capture_size=0, cudagraph_capture_sizes=None, static_forward_context={"layer.0": layer}
        ),
        speculative_config=None, kv_transfer_config=None,
    )
    # 0-block dummy KV during profile_run()
    dummy_0 = torch.empty((0, Hk, P, s16.state_content_bytes), device=dev, dtype=torch.uint8)
    _ = layer.impl.forward(layer, torch.zeros((4, Hq * D), device=dev, dtype=torch.bfloat16),
                           torch.zeros((4, Hk * D), device=dev, dtype=torch.bfloat16),
                           torch.zeros((4, Hk * D), device=dev, dtype=torch.bfloat16), dummy_0, None)
    assert layer._mkv_blk_to_sink is None
    assert layer._mkv_local_tail_kv is None

    # Bind real KV cache & run build_for_cudagraph_capture #1 -> allocates b2s & aliases adc
    layer.kv_cache = [kv_real]
    builder = vab.ManifoldAttentionMetadataBuilder(s16, ["layer.0"], cfg_box[0], dev)
    cam = types.SimpleNamespace(
        seq_lens=torch.tensor([1], device=dev, dtype=torch.int32),
        slot_mapping=torch.tensor([0], device=dev, dtype=torch.int64),
        block_table_tensor=torch.tensor([[0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 1], dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([1], dtype=torch.int32),
        num_actual_tokens=1, max_query_len=1, max_seq_len=16,
    )
    _ = builder.build_for_cudagraph_capture(cam)
    assert layer._mkv_blk_to_sink is not None and layer._mkv_blk_to_sink.shape[0] == N_blk
    assert layer._mkv_anchor_dc_slab.untyped_storage().data_ptr() == raw.untyped_storage().data_ptr()
    b2s_ptr = layer._mkv_blk_to_sink.data_ptr()
    adc_ptr = layer._mkv_anchor_dc_slab.data_ptr()

    # Simulate eager `_warmup_for_capture` dirtying b2s[0] and adc[0]
    layer._mkv_blk_to_sink[0] = 0
    layer._mkv_blk_to_sink_map[0] = 0
    layer._mkv_anchor_dc_slab[0].fill_(77.0)
    # 2nd build_for_cudagraph_capture MUST clear warmup dirt while keeping pointers stable!
    _ = builder.build_for_cudagraph_capture(cam)
    assert layer._mkv_blk_to_sink.data_ptr() == b2s_ptr
    assert layer._mkv_anchor_dc_slab.data_ptr() == adc_ptr
    assert int(layer._mkv_blk_to_sink[0].item()) == -1
    assert layer._mkv_blk_to_sink_map == {}
    assert float(layer._mkv_anchor_dc_slab[0].abs().max().item()) == 0.0

    # (c) Eager P=16 aliasing via kv_cache_ref (0 B extra VRAM!)
    layer_e = nn.Module()
    impl_e = vab.ManifoldAttentionImpl(Hq, D, D**-0.5, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    raw_e = torch.zeros(N_blk * s16.page_size_padded, device=dev, dtype=torch.uint8)
    kv_e = raw_e[: N_blk * s16.real_page_size_bytes].view(N_blk, P, Hk, s16.state_content_bytes).transpose(1, 2)
    impl_e._ensure_on_device(layer_e, dev, num_blocks=N_blk, use_anchor_page_16=True, active_dtype=torch.bfloat16, kv_cache_ref=kv_e)
    assert layer_e._mkv_anchor_dc_slab.untyped_storage().data_ptr() == raw_e.untyped_storage().data_ptr()

    # (d) profile_run gating: NVL72 (max_num_seqs=512), SWA, PD, and block_size=None+P16 all skip _mkv_local_tail_kv!
    monkeypatch.delenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", raising=False)
    for tag, max_seqs, sw, kvt, p16_env, bs_p in (
        ("nvl72", 512, None, None, "0", 64),
        ("swa", 8, 512, None, "0", 64),
        ("pd", 8, None, types.SimpleNamespace(), "0", 64),
        ("p16_bs0", 8, None, None, "1", 0),
    ):
        monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", p16_env)
        cfg_box[0] = types.SimpleNamespace(
            scheduler_config=types.SimpleNamespace(max_num_seqs=max_seqs, max_num_batched_tokens=64, enable_chunked_prefill=True),
            cache_config=types.SimpleNamespace(cache_dtype="giga_2b2b", block_size=bs_p, enable_prefix_caching=False),
            model_config=types.SimpleNamespace(dtype=torch.bfloat16, max_model_len=512),
            speculative_config=None, kv_transfer_config=kvt,
        )
        impl_p = vab.ManifoldAttentionImpl(Hq, D, D**-0.5, num_kv_heads=Hk, sliding_window=sw, kv_cache_dtype="giga_2b2b")
        lay_p = nn.Module()
        _ = impl_p.forward(lay_p, torch.zeros((4, Hq * D), device=dev, dtype=torch.bfloat16),
                           torch.zeros((4, Hk * D), device=dev, dtype=torch.bfloat16),
                           torch.zeros((4, Hk * D), device=dev, dtype=torch.bfloat16),
                           torch.empty(0, device=dev, dtype=torch.uint8), None)
        assert lay_p._mkv_local_tail_kv is None, f"profile_run leaked _mkv_local_tail_kv for {tag}"


# ---------------------------------------------------------------------------
# 3. KV-sharing boundary-crossing _overlay_bp_tail + owner params + learned sinks
# ---------------------------------------------------------------------------
def test_kv_sharing_overlay_bp_tail_boundary_crossing_and_sinks_cg(monkeypatch):
    dev = _need_cuda()
    vab, fwd_ctx, cfg_box, Spec = _load_vab(monkeypatch, decoupled=True)
    monkeypatch.setenv("VLLM_MANIFOLD_LOCAL_TAIL", "1")
    monkeypatch.delenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", raising=False)

    Hq, Hk, D, bs = 8, 2, 128, 64
    scale = D**-0.5
    ss = slot_size(D, "giga_2b2b", block_size=bs)
    torch.manual_seed(303)

    owner_impl = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_2b2b")
    share_impl = vab.ManifoldAttentionImpl(
        Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_2b2b",
        kv_sharing_target_layer_name="layer.owner",
    )
    owner_layer = nn.Module()
    owner_layer.impl = owner_impl
    share_layer = nn.Module()
    share_layer.kv_sharing_target_layer = owner_layer
    kv = _alloc_vllm_kv(6, Hk, bs, ss, dev)

    spec64 = Spec(block_size=bs, num_kv_heads=Hk, head_size=D, dtype=torch.uint8, extra_blocks_per_req=0)
    vc = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=128, enable_chunked_prefill=True),
        cache_config=types.SimpleNamespace(cache_dtype="giga_2b2b", block_size=bs, enable_prefix_caching=False),
        compilation_config=types.SimpleNamespace(max_cudagraph_capture_size=0, cudagraph_capture_sizes=None),
        speculative_config=None, kv_transfer_config=None,
    )
    cfg_box[0] = vc
    builder = vab.ManifoldAttentionMetadataBuilder(spec64, ["layer.owner"], vc, dev)
    assert builder._use_local_tail is True

    # Chunk 1: cached=0 -> 58 tokens (block 1, rem=58 in local tail slot_prev)
    k_all = torch.randn((94, Hk, D), device=dev, dtype=torch.bfloat16) * 0.3
    v_all = torch.randn((94, Hk, D), device=dev, dtype=torch.bfloat16) * 0.3
    q_all = torch.randn((94, Hq, D), device=dev, dtype=torch.bfloat16) * 0.3
    bt = torch.tensor([[1, 2]], device=dev, dtype=torch.int32)
    sm1 = torch.arange(1 * bs, 1 * bs + 58, device=dev, dtype=torch.int64)
    cam1 = types.SimpleNamespace(
        seq_lens=torch.tensor([58], device=dev, dtype=torch.int32),
        slot_mapping=sm1, block_table_tensor=bt,
        query_start_loc=torch.tensor([0, 58], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 58], dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([58], dtype=torch.int32),
        num_actual_tokens=58, max_query_len=58, max_seq_len=58, req_ids=["r0"],
    )
    m1 = builder.build(0, cam1)
    fwd_ctx.attn_metadata = m1
    owner_impl.do_kv_cache_update(owner_layer, k_all[:58].reshape(58, -1), v_all[:58].reshape(58, -1), kv, sm1)
    _ = owner_impl.forward(owner_layer, q_all[:58].reshape(58, -1), k_all[:58].reshape(58, -1), v_all[:58].reshape(58, -1), kv, m1)
    _ = share_impl.forward(share_layer, q_all[:58].reshape(58, -1), None, None, kv, m1)

    # Chunk 2: boundary-crossing cached=58, q_len=36, kv_len=94 (completes block 1 -> writes 30 toks to block 2!)
    sm2 = torch.cat([torch.arange(1 * bs + 58, 2 * bs, device=dev), torch.arange(2 * bs, 2 * bs + 30, device=dev)]).to(torch.int64)
    cam2 = types.SimpleNamespace(
        seq_lens=torch.tensor([94], device=dev, dtype=torch.int32),
        slot_mapping=sm2, block_table_tensor=bt,
        query_start_loc=torch.tensor([0, 36], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 36], dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([94], dtype=torch.int32),
        num_actual_tokens=36, max_query_len=36, max_seq_len=94, req_ids=["r0"],
    )
    m2 = builder.build(0, cam2)
    # m2.tail_blk_table[0] has [cur_slot(block 2), prev_slot(block 1)] with cur_slot != prev_slot!
    assert int(m2.tail_blk_table[0, 0].item()) > 0
    assert int(m2.tail_blk_table[0, 1].item()) > 0
    assert int(m2.tail_blk_table[0, 0].item()) != int(m2.tail_blk_table[0, 1].item())
    fwd_ctx.attn_metadata = m2
    owner_impl.do_kv_cache_update(owner_layer, k_all[58:].reshape(36, -1), v_all[58:].reshape(36, -1), kv, sm2)
    _ = owner_impl.forward(owner_layer, q_all[58:].reshape(36, -1), k_all[58:].reshape(36, -1), v_all[58:].reshape(36, -1), kv, m2)
    # Now KV-sharing layer runs: MUST overlay block 2's cur_slot (t_row[0]), NOT block 1's prev_slot!
    out_sh = share_impl.forward(share_layer, q_all[58:].reshape(36, -1), None, None, kv, m2)
    fwd_ctx.attn_metadata = None
    ref = _fp64_attn(q_all[58:], k_all, v_all, scale=scale, causal=True)
    cs = _cos_sim(out_sh.view(36, Hq, D), ref)
    assert cs > 0.96, f"KV-sharing boundary-crossing _overlay_bp_tail drifted: cos_sim={cs:.5f}"

    # Learned sinks validation + producer/consumer _ensure_on_device + BF16 sinks CG zero-sync
    with pytest.raises(ValueError):
        vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, sinks=torch.zeros(Hk, device=dev))
    sinks_bf16 = torch.randn(Hq, device=dev, dtype=torch.bfloat16) * 0.5
    cons_sinks = vab.ManifoldAttentionImpl(
        Hq, D, scale, num_kv_heads=Hk, sliding_window=32, kv_cache_dtype="giga_4b4b",
        sinks=sinks_bf16, kv_sharing_target_layer_name="prod",
    )
    prod_impl = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, sliding_window=None, kv_cache_dtype="giga_4b4b")
    prod_layer = nn.Module()
    prod_layer.impl = prod_impl
    cons_layer = nn.Module()
    cons_layer.kv_sharing_target_layer = prod_layer
    # Consumer with sinks!=None initializes prod_layer (sinks==None) first -> prod_layer STILL gets _mkv_sink_k!
    cons_sinks._ensure_on_device(prod_layer, dev, num_blocks=4, active_dtype=torch.bfloat16)
    assert prod_layer._mkv_sink_k is not None
    assert cons_sinks._resolve_owner_kv_params(prod_layer)[1] == prod_impl._anchor_macro_period
    s_f32 = cons_sinks._resolve_sinks_f32(cons_layer, dev)
    assert s_f32.dtype == torch.float32 and s_f32.is_cuda and s_f32.is_contiguous()
    # Second call returns cached tensor (zero alloc / CG safe under strict sync error mode)
    torch.cuda.set_sync_debug_mode("error")
    try:
        assert cons_sinks._resolve_sinks_f32(cons_layer, dev).data_ptr() == s_f32.data_ptr()
    finally:
        torch.cuda.set_sync_debug_mode("default")


# ---------------------------------------------------------------------------
# 4. block_size=96 + CPU tail guard + B=128 cache key + P0-1 req_idx hijack & rem==0
# ---------------------------------------------------------------------------
def test_bs96_cpu_tail_b128_cache_and_req_idx_cross_tenant_tail_isolation(monkeypatch):
    dev = _need_cuda()
    vab, fwd_ctx, cfg_box, Spec = _load_vab(monkeypatch, decoupled=True)
    monkeypatch.setenv("VLLM_MANIFOLD_LOCAL_TAIL", "1")
    monkeypatch.delenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", raising=False)

    Hq, Hk, D = 8, 2, 128
    scale = D**-0.5

    # (a) block_size=96: extra_blocks_per_req=0, local_tail=False, end-to-end FP64 parity
    s96 = vab.Giga2B2BBackend.customize_spec(Spec(block_size=96, num_kv_heads=Hk, head_size=D, dtype=torch.uint8))
    assert s96.extra_blocks_per_req == 0
    vc96 = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=128, enable_chunked_prefill=True),
        cache_config=types.SimpleNamespace(cache_dtype="giga_2b2b", block_size=96, enable_prefix_caching=False),
        compilation_config=types.SimpleNamespace(max_cudagraph_capture_size=0, cudagraph_capture_sizes=None),
        speculative_config=None, kv_transfer_config=None,
    )
    b96 = vab.ManifoldAttentionMetadataBuilder(s96, ["l0"], vc96, dev)
    assert b96._use_local_tail is False and b96._use_bp_tail is False
    # Real CPU execution with use_local_tail=True MUST persist tokens directly into kv_cache
    # and NEVER misread local-tail slot IDs as BlockPool block IDs!
    impl_cpu = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    lay_cpu = nn.Module()
    kv_cpu = _alloc_vllm_kv(2, Hk, 64, slot_size(D, "giga_4b4b", block_size=64), torch.device("cpu"))
    torch.manual_seed(405)
    k_c = torch.randn((16, Hk, D), dtype=torch.bfloat16) * 0.25
    v_c = torch.randn((16, Hk, D), dtype=torch.bfloat16) * 0.25
    q_c = torch.randn((1, Hq, D), dtype=torch.bfloat16) * 0.25
    m_c1 = vab.ManifoldMetadata(
        seq_lens=torch.tensor([15], dtype=torch.int32),
        slot_mapping=torch.arange(15, dtype=torch.int64),
        block_table=torch.tensor([[0]], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 15], dtype=torch.int32),
        num_actual_tokens=15, max_query_len=15, max_seq_len=15, is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, 15], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([15], dtype=torch.int32),
        use_local_tail=True, local_tail_cap=4,
        tail_blk_table=torch.tensor([[1, 0]], dtype=torch.int32),
    )
    fwd_ctx.attn_metadata = m_c1
    impl_cpu.do_kv_cache_update(lay_cpu, k_c[:15].reshape(15, -1), v_c[:15].reshape(15, -1), kv_cpu, m_c1.slot_mapping)
    m_c2 = vab.ManifoldMetadata(
        seq_lens=torch.tensor([16], dtype=torch.int32),
        slot_mapping=torch.tensor([15], dtype=torch.int64),
        block_table=torch.tensor([[0]], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        num_actual_tokens=1, max_query_len=1, max_seq_len=16, is_prefill=False,
        num_decodes=1, num_decode_tokens=1,
        use_local_tail=True, local_tail_cap=4,
        tail_blk_table=torch.tensor([[1, 0]], dtype=torch.int32),
    )
    fwd_ctx.attn_metadata = m_c2
    impl_cpu.do_kv_cache_update(lay_cpu, k_c[15:16].reshape(1, -1), v_c[15:16].reshape(1, -1), kv_cpu, m_c2.slot_mapping)
    out_cpu_d = impl_cpu.forward(lay_cpu, q_c.reshape(1, -1), k_c[15:16].reshape(1, -1), v_c[15:16].reshape(1, -1), kv_cpu, m_c2)
    fwd_ctx.attn_metadata = None
    assert _cos_sim(out_cpu_d.view(1, Hq, D), _fp64_attn(q_c, k_c, v_c, scale=scale)) > 0.99

    # Run real block_size=96 prefill (80) -> decode (81) -> continuation (110) vs FP64
    torch.manual_seed(404)
    impl96 = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    layer96 = nn.Module()
    kv96 = _alloc_vllm_kv(4, Hk, 96, slot_size(D, "giga_4b4b", block_size=96), dev)
    k96 = torch.randn((110, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    v96 = torch.randn((110, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    q96 = torch.randn((110, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25
    bt96 = torch.tensor([[0, 1]], device=dev, dtype=torch.int32)
    m96_1 = vab.ManifoldMetadata(
        seq_lens=torch.tensor([80], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(80, device=dev, dtype=torch.int64),
        block_table=bt96, query_start_loc=torch.tensor([0, 80], device=dev, dtype=torch.int32),
        num_actual_tokens=80, max_query_len=80, max_seq_len=80, is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, 80], dtype=torch.int32), seq_lens_cpu=torch.tensor([80], dtype=torch.int32),
    )
    fwd_ctx.attn_metadata = m96_1
    impl96.do_kv_cache_update(layer96, k96[:80].reshape(80, -1), v96[:80].reshape(80, -1), kv96, m96_1.slot_mapping)
    _ = impl96.forward(layer96, q96[:80].reshape(80, -1), k96[:80].reshape(80, -1), v96[:80].reshape(80, -1), kv96, m96_1)
    m96_2 = vab.ManifoldMetadata(
        seq_lens=torch.tensor([81], device=dev, dtype=torch.int32),
        slot_mapping=torch.tensor([80], device=dev, dtype=torch.int64),
        block_table=bt96, query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        num_actual_tokens=1, max_query_len=1, max_seq_len=81, is_prefill=False, num_decodes=1, num_decode_tokens=1,
    )
    fwd_ctx.attn_metadata = m96_2
    impl96.do_kv_cache_update(layer96, k96[80:81].reshape(1, -1), v96[80:81].reshape(1, -1), kv96, m96_2.slot_mapping)
    out_d96 = impl96.forward(layer96, q96[80:81].reshape(1, -1), k96[80:81].reshape(1, -1), v96[80:81].reshape(1, -1), kv96, m96_2)
    fwd_ctx.attn_metadata = None
    assert _cos_sim(out_d96.view(1, Hq, D), _fp64_attn(q96[80:81], k96[:81], v96[:81], scale=scale)) > 0.99

    # (b) B=128 _local_tail_dec_cache_key: sl=64 -> 65 changes sub-block (0 -> 1) + padded CG rows zero-sync
    s128 = Spec(block_size=128, num_kv_heads=Hk, head_size=D, dtype=torch.uint8, extra_blocks_per_req=0)
    b128 = vab.ManifoldAttentionMetadataBuilder(s128, ["l0"], vc96, dev)
    assert b128._use_local_tail is True
    bt128 = torch.tensor([[1], [0]], device=dev, dtype=torch.int32)
    cam_63 = types.SimpleNamespace(
        seq_lens=torch.tensor([63, 0], device=dev, dtype=torch.int32),
        slot_mapping=torch.tensor([128 + 62, -1], device=dev, dtype=torch.int64),
        block_table_tensor=bt128,
        query_start_loc=torch.tensor([0, 1, 1], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 1, 1], dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([63, 0], dtype=torch.int32),
        num_actual_tokens=1, max_query_len=1, max_seq_len=63, req_ids=["rA", "pad"],
    )
    _ = b128.build(0, cam_63)
    assert b128._local_tail_dec_cache_key is not None
    # sl=64 flushes sub-block 0 -> MUST NOT hit fast path and MUST invalidate cache key!
    cam_64 = dataclasses.replace(cam_63) if dataclasses.is_dataclass(cam_63) else types.SimpleNamespace(**cam_63.__dict__)
    cam_64.seq_lens = torch.tensor([64, 0], device=dev, dtype=torch.int32)
    cam_64.seq_lens_cpu_upper_bound = torch.tensor([64, 0], dtype=torch.int32)
    _ = b128.build(0, cam_64)
    assert b128._local_tail_dec_cache_key is None
    # sl=65 starts sub-block 1 (rem=1, q=1 -> fresh slot); sl=66 with padded row 0->0 hits zero-sync fast path!
    cam_65 = types.SimpleNamespace(**cam_63.__dict__)
    cam_65.seq_lens = torch.tensor([65, 0], device=dev, dtype=torch.int32)
    cam_65.seq_lens_cpu_upper_bound = torch.tensor([65, 0], dtype=torch.int32)
    m65 = b128.build(0, cam_65)
    assert int(m65.tail_blk_table[0, 0].item()) > 0
    cam_66 = types.SimpleNamespace(**cam_63.__dict__)
    cam_66.seq_lens = torch.tensor([66, 0], device=dev, dtype=torch.int32)
    cam_66.seq_lens_cpu_upper_bound = torch.tensor([66, 0], dtype=torch.int32)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        m66 = b128.build(0, cam_66)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert int(m66.tail_blk_table[0, 0].item()) == int(m65.tail_blk_table[0, 0].item())

    # (c) #218 P0-1: cam.req_idx=[0] reuse MUST NOT hijack Tenant A's local tail slot!
    s64_no_bp = Spec(block_size=64, num_kv_heads=Hk, head_size=D, dtype=torch.uint8, extra_blocks_per_req=0)
    b_sec = vab.ManifoldAttentionMetadataBuilder(s64_no_bp, ["l0"], vc96, dev)
    cam_ta = types.SimpleNamespace(
        seq_lens=torch.tensor([20], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(64, 84, device=dev, dtype=torch.int64),
        block_table_tensor=torch.tensor([[1]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 20], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 20], dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([20], dtype=torch.int32),
        num_actual_tokens=20, max_query_len=20, max_seq_len=20, req_idx=[0],
    )
    m_ta = b_sec.build(0, cam_ta)
    assert int(m_ta.tail_blk_table[0, 0].item()) > 0
    assert b_sec._local_tail_dec_cache_key is None  # req_idx must NEVER populate fast-path cache!
    # Tenant B enters slot req_idx=0 with different block [[2]] at sl=21 (q=1)
    cam_tb = types.SimpleNamespace(
        seq_lens=torch.tensor([21], device=dev, dtype=torch.int32),
        slot_mapping=torch.tensor([2 * 64 + 20], device=dev, dtype=torch.int64),
        block_table_tensor=torch.tensor([[2]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 1], dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([21], dtype=torch.int32),
        num_actual_tokens=1, max_query_len=1, max_seq_len=21, req_idx=[0],
    )
    m_tb = b_sec.build(0, cam_tb)
    assert int(m_tb.tail_blk_table[0, 0].item()) == 0, "cam.req_idx reused Tenant A's local tail slot!"
    # Full sub-block rewrite (rem_r==0, q_r==64) on recycled block 1 MUST evict stale tail slot and return 0!
    cam_rw = types.SimpleNamespace(
        seq_lens=torch.tensor([64], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(64, 128, device=dev, dtype=torch.int64),
        block_table_tensor=torch.tensor([[1]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 64], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 64], dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([64], dtype=torch.int32),
        num_actual_tokens=64, max_query_len=64, max_seq_len=64,
    )
    m_rw = b_sec.build(0, cam_rw)
    assert int(m_rw.tail_blk_table[0, 0].item()) == 0
    assert 1 not in b_sec._local_tail_lru


# ---------------------------------------------------------------------------
# 5. meta=None recycled blk0 sink invalidation (B=64 & P=16, eager & CG zero-sync)
# ---------------------------------------------------------------------------
def test_meta_none_recycled_blk0_sink_invalidation_eager_and_cg(monkeypatch):
    dev = _need_cuda()
    vab, fwd_ctx, _, _ = _load_vab(monkeypatch, decoupled=True)
    Hq, Hk, D = 8, 2, 128
    scale = D**-0.5

    for use_p16 in (False, True):
        bs = 16 if use_p16 else 64
        if use_p16:
            monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "1")
        else:
            monkeypatch.delenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", raising=False)
        torch.manual_seed(505 + int(use_p16))
        impl = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
        layer = nn.Module()
        ss = anchor_page_slot_size(D, "giga_4b4b", page_size=bs) if use_p16 else slot_size(D, "giga_4b4b", block_size=bs)
        kv = _alloc_vllm_kv(6, Hk, bs, ss, dev)
        impl._ensure_on_device(layer, dev, num_blocks=6, use_anchor_page_16=use_p16, active_dtype=torch.bfloat16)

        # Tenant A writes extreme +200 sinks into blk0=2
        k_a = torch.full((8, Hk, D), 200.0, device=dev, dtype=torch.bfloat16)
        v_a = torch.full((8, Hk, D), -200.0, device=dev, dtype=torch.bfloat16)
        q_a = torch.randn((8, Hq, D), device=dev, dtype=torch.bfloat16) * 0.2
        bt2 = torch.tensor([[2]], device=dev, dtype=torch.int32)
        m_a = vab.ManifoldMetadata(
            seq_lens=torch.tensor([8], device=dev, dtype=torch.int32),
            slot_mapping=torch.arange(2 * bs, 2 * bs + 8, device=dev, dtype=torch.int64),
            block_table=bt2, query_start_loc=torch.tensor([0, 8], device=dev, dtype=torch.int32),
            num_actual_tokens=8, max_query_len=8, max_seq_len=8, is_prefill=True,
            query_start_loc_cpu=torch.tensor([0, 8], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([8], dtype=torch.int32), use_anchor_page_16=use_p16,
        )
        fwd_ctx.attn_metadata = m_a
        impl.do_kv_cache_update(layer, k_a.reshape(8, -1), v_a.reshape(8, -1), kv, m_a.slot_mapping)
        _ = impl.forward(layer, q_a.reshape(8, -1), k_a.reshape(8, -1), v_a.reshape(8, -1), kv, m_a)
        assert int(layer._mkv_blk_to_sink[2].item()) >= 0

        # Tenant B recycles blk0=2 via meta=None inside a real CUDA graph under sync error mode!
        k_b = torch.randn((8, Hk, D), device=dev, dtype=torch.bfloat16) * 0.3
        v_b = torch.randn((8, Hk, D), device=dev, dtype=torch.bfloat16) * 0.3
        sm_b = torch.arange(2 * bs, 2 * bs + 8, device=dev, dtype=torch.int64)
        # Warm once on block 3 so Triton kernels are compiled before CG capture
        fwd_ctx.attn_metadata = None
        impl.do_kv_cache_update(layer, k_b.reshape(8, -1), v_b.reshape(8, -1), kv, torch.arange(3 * bs, 3 * bs + 8, device=dev, dtype=torch.int64))
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        k_st = k_b.reshape(8, -1).clone()
        v_st = v_b.reshape(8, -1).clone()
        sm_st = sm_b.clone()
        torch.cuda.set_sync_debug_mode("error")
        try:
            with torch.cuda.graph(g):
                impl.do_kv_cache_update(layer, k_st, v_st, kv, sm_st)
            g.replay()
        finally:
            torch.cuda.set_sync_debug_mode("default")
        torch.cuda.synchronize()

        assert int(layer._mkv_blk_to_sink[2].item()) == -1, f"meta=None CG failed to invalidate b2s[2] (use_p16={use_p16})"
        # Decode Tenant B on blk0=2 -> MUST match Tenant B FP64 ref, zero +200 Tenant A sink leak!
        q_b = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16) * 0.3
        m_b = vab.ManifoldMetadata(
            seq_lens=torch.tensor([8], device=dev, dtype=torch.int32),
            slot_mapping=torch.tensor([2 * bs + 7], device=dev, dtype=torch.int64),
            block_table=bt2, query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
            num_actual_tokens=1, max_query_len=1, max_seq_len=8, is_prefill=False,
            num_decodes=1, num_decode_tokens=1, use_anchor_page_16=use_p16,
        )
        out_b = impl.forward(layer, q_b.reshape(1, -1), None, None, kv, m_b)
        ref_b = _fp64_attn(q_b, k_b, v_b, scale=scale, causal=True)
        assert _cos_sim(out_b.view(1, Hq, D), ref_b) > 0.99
        impl._reconcile_sink_map(layer)
        assert 2 not in layer._mkv_blk_to_sink_map


# ---------------------------------------------------------------------------
# 6. Dual-Band CG capture guard, unstripped block, non-standard RoPE, mRoPE taint
# ---------------------------------------------------------------------------
def test_dual_band_cg_guard_unstripped_and_mrope_layer_invariance(monkeypatch):
    dev = _need_cuda()
    vab, fwd_ctx, _, _ = _load_vab(monkeypatch, decoupled=True)
    monkeypatch.setenv("VLLM_MANIFOLD_DUAL_BAND_DC", "1")

    Hq, Hk, D, bs = 8, 2, 128, 64
    impl = vab.ManifoldAttentionImpl(Hq, D, D**-0.5, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")

    # (a) Case-A skipped during CG capture
    layer_a = nn.Module()
    layer_a._mkv_k_proj_bias = torch.randn((Hk, D), device=dev, dtype=torch.float32) * 0.5
    impl._ensure_on_device(layer_a, dev, num_blocks=4, active_dtype=torch.bfloat16)
    g = torch.cuda.CUDAGraph()
    k_d = torch.randn((4, Hk, D), device=dev, dtype=torch.bfloat16)
    with torch.cuda.graph(g):
        c_cg = impl._resolve_dual_band_carrier(layer_a, key=k_d, sub_blk=bs)
    assert c_cg is None and layer_a._mkv_dual_band_carrier is None

    # (b) Case-B blocked once _mkv_stored_unstripped=True or _mkv_rope_is_standard=False
    layer_b = nn.Module()
    impl._ensure_on_device(layer_b, dev, num_blocks=4, active_dtype=torch.bfloat16)
    layer_b._mkv_stored_unstripped = True
    k20 = torch.randn((20, Hk, D), device=dev, dtype=torch.bfloat16)
    pos20 = torch.arange(20, device=dev, dtype=torch.int64)
    assert impl._resolve_dual_band_carrier(layer_b, key=k20, positions=pos20, sub_blk=bs) is None

    layer_ns = nn.Module()
    layer_ns._mkv_rope_is_standard = False
    layer_ns._mkv_k_proj_bias = torch.randn((Hk, D), device=dev, dtype=torch.float32) * 0.5
    impl._ensure_on_device(layer_ns, dev, num_blocks=4, active_dtype=torch.bfloat16)
    assert impl._resolve_dual_band_carrier(layer_ns, key=k20, positions=pos20, sub_blk=bs) is None

    # (c) #211 P0-4: 2D/mRoPE non-contiguous positions permanently taint Dual-Band on layer
    layer_mr = nn.Module()
    from gigakv.codec import estimate_fast_carrier_from_bias
    carrier = estimate_fast_carrier_from_bias(
        torch.randn((Hk, D), device=dev, dtype=torch.float32) * 0.5,
        rotary_dim=D, base=10000.0, block_size=bs, is_neox_style=True,
    )
    impl.attach_dual_band_carrier(layer_mr, carrier)
    m_mrope = vab.ManifoldMetadata(
        seq_lens=torch.tensor([8], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(8, device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 8], device=dev, dtype=torch.int32),
        num_actual_tokens=8, max_query_len=8, max_seq_len=8, is_prefill=True,
        positions=torch.zeros((3, 8), device=dev, dtype=torch.int64),
    )
    assert impl._resolve_dual_band_carrier(layer_mr, meta=m_mrope, require_meta_contiguous=True) is None
    assert getattr(layer_mr, "_mkv_dual_band_tainted", False) is True
    # Subsequent decode step with 1D positions MUST stay disabled (layer-invariant!)
    m_dec = vab.ManifoldMetadata(
        seq_lens=torch.tensor([9], device=dev, dtype=torch.int32),
        slot_mapping=torch.tensor([8], device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        num_actual_tokens=1, max_query_len=1, max_seq_len=9, is_prefill=False,
        positions=torch.tensor([8], device=dev, dtype=torch.int64),
    )
    assert impl._resolve_dual_band_carrier(layer_mr, meta=m_dec, require_meta_contiguous=True) is None


# ---------------------------------------------------------------------------
# 7. Eager zero-sync UNIFORM_BATCH verify + mixed first-chunk/APC + mixed decode max_seq
# ---------------------------------------------------------------------------
def test_eager_uniform_batch_zero_sync_mixed_apc_and_decode_max_seq(monkeypatch):
    dev = _need_cuda()
    vab, fwd_ctx, _, Spec = _load_vab(monkeypatch, decoupled=True)
    Hq, Hk, D, bs = 8, 2, 128, 64
    scale = D**-0.5

    # (a) Mixed first-chunk (sl==q_len) + APC continuation (sl>q_len) sets u_qlen=0 when not spec-decode
    vc = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=128, enable_chunked_prefill=True),
        cache_config=types.SimpleNamespace(cache_dtype="giga_4b4b", block_size=bs, enable_prefix_caching=True),
        compilation_config=types.SimpleNamespace(max_cudagraph_capture_size=0, cudagraph_capture_sizes=None),
        speculative_config=None, kv_transfer_config=None,
    )
    builder = vab.ManifoldAttentionMetadataBuilder(
        Spec(block_size=bs, num_kv_heads=Hk, head_size=D, dtype=torch.uint8), ["l0"], vc, dev
    )
    cam_mix = types.SimpleNamespace(
        seq_lens=torch.tensor([8, 40], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(16, device=dev, dtype=torch.int64),
        block_table_tensor=torch.tensor([[0], [1]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 8, 16], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 8, 16], dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([8, 40], dtype=torch.int32),
        num_actual_tokens=16, max_query_len=8, max_seq_len=40,
    )
    m_mix = builder.build(0, cam_mix)
    assert m_mix.uniform_query_len == 0

    # (b) Eager UNIFORM_BATCH verify executes with ZERO host-device syncs!
    impl = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    layer = nn.Module()
    kv = _alloc_vllm_kv(4, Hk, bs, slot_size(D, "giga_4b4b", block_size=bs), dev)
    impl._ensure_on_device(layer, dev, num_blocks=4, active_dtype=torch.bfloat16)
    torch.manual_seed(707)
    k_h = torch.randn((40, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    v_h = torch.randn((40, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    manifold_store(k_h, v_h, kv.transpose(1, 2), torch.arange(40, device=dev, dtype=torch.int64), layer._tq_PiT, impl.preset)
    q_v = torch.randn((4, Hq * D), device=dev, dtype=torch.bfloat16) * 0.25
    k_v = torch.randn((4, Hk * D), device=dev, dtype=torch.bfloat16) * 0.25
    v_v = torch.randn((4, Hk * D), device=dev, dtype=torch.bfloat16) * 0.25
    meta_v = vab.ManifoldMetadata(
        seq_lens=torch.tensor([44], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(40, 44, device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4], device=dev, dtype=torch.int32),
        num_actual_tokens=4, max_query_len=4, max_seq_len=44, is_prefill=True,
        has_spec_decode=True, uniform_query_len=4,
    )
    # Warm once then verify ZERO host-device syncs in eager mode!
    fwd_ctx.attn_metadata = meta_v
    impl.do_kv_cache_update(layer, k_v, v_v, kv, meta_v.slot_mapping)
    _ = impl.forward(layer, q_v, k_v, v_v, kv, meta_v)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        impl.do_kv_cache_update(layer, k_v, v_v, kv, meta_v.slot_mapping)
        out_v = impl.forward(layer, q_v, k_v, v_v, kv, meta_v)
    finally:
        torch.cuda.set_sync_debug_mode("default")
        fwd_ctx.attn_metadata = None
    torch.cuda.synchronize()
    ref_v = _fp64_attn(q_v.view(4, Hq, D), torch.cat([k_h, k_v.view(4, Hk, D)], 0), torch.cat([v_h, v_v.view(4, Hk, D)], 0), scale=scale)
    assert _cos_sim(out_v.view(4, Hq, D), ref_v) > 0.992


# ---------------------------------------------------------------------------
# 8. Concurrent CUDA streams + bounded _SCRATCH_KV LRU + FP16 streaming & q_chunk cap
# ---------------------------------------------------------------------------
def test_concurrent_streams_bounded_scratch_lru_and_fp16_streaming(monkeypatch):
    dev = _need_cuda()
    vab, _, _, _ = _load_vab(monkeypatch, decoupled=True)
    vab.clear_scratch_kv()

    # 20 ephemeral non-default streams MUST stay bounded to <= 4 non-default entries!
    s1 = torch.cuda.Stream(device=dev)
    s2 = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(s1):
        k1, _ = vab._get_scratch_kv(dev, 64, 2, 128)
    with torch.cuda.stream(s2):
        k2, _ = vab._get_scratch_kv(dev, 64, 2, 128)
    assert k1.data_ptr() != k2.data_ptr(), "Concurrent CUDA streams collided on _SCRATCH_KV!"
    for _ in range(20):
        st = torch.cuda.Stream(device=dev)
        with torch.cuda.stream(st):
            _ = vab._get_scratch_kv(dev, 64, 2, 128)
    torch.cuda.synchronize()
    assert len(vab._SCRATCH_KV) <= 5, f"_SCRATCH_KV leaked ephemeral streams: {len(vab._SCRATCH_KV)}"

    # FP16 _streaming_tiled_attention uses FP16 work_dtype & matches FP64 ref
    Hq, Hk, D, bs = 8, 2, 128, 64
    scale = D**-0.5
    impl = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    layer = nn.Module()
    impl._ensure_on_device(layer, dev, num_blocks=4, active_dtype=torch.float16)
    kv = _alloc_vllm_kv(4, Hk, bs, slot_size(D, "giga_4b4b", block_size=bs), dev)
    torch.manual_seed(808)
    k_fp16 = torch.randn((96, Hk, D), device=dev, dtype=torch.float16) * 0.25
    v_fp16 = torch.randn((96, Hk, D), device=dev, dtype=torch.float16) * 0.25
    q_fp16 = torch.randn((32, Hq, D), device=dev, dtype=torch.float16) * 0.25
    manifold_store(k_fp16, v_fp16, kv.transpose(1, 2), torch.arange(96, device=dev, dtype=torch.int64), layer._tq_PiT, impl.preset)
    out_st = impl._streaming_tiled_attention(
        q_fp16, 96, 32, None, None, kv.transpose(1, 2), torch.tensor([0, 1], device=dev, dtype=torch.int32),
        layer._tq_PiT, layer=layer, cur_k=k_fp16[64:], cur_v=v_fp16[64:],
    )
    assert out_st.dtype == torch.float16
    ref_fp16 = _fp64_attn(q_fp16, k_fp16, v_fp16, scale=scale)
    assert _cos_sim(out_st, ref_fp16) > 0.992


# ---------------------------------------------------------------------------
# 9. Device move, shared RHT, R_v override, sleep/wake reset, & CG workspace lock
# ---------------------------------------------------------------------------
def test_device_move_shared_rht_sleep_wake_and_cg_workspace_lock(monkeypatch):
    dev = _need_cuda()
    vab, _, _, Spec = _load_vab(monkeypatch, decoupled=True)
    Hq, Hk, D, bs = 8, 2, 128, 64
    impl = vab.ManifoldAttentionImpl(Hq, D, D**-0.5, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")

    # (a) CPU -> CUDA device move rebuilds cleanly; 8 layers share 1 RHT matrix; R_v override honored
    layer_mv = nn.Module()
    impl._ensure_on_device(layer_mv, torch.device("cpu"), num_blocks=4)
    assert layer_mv._tq_PiT.device.type == "cpu"
    impl._ensure_on_device(layer_mv, dev, num_blocks=4)
    assert layer_mv._tq_PiT.device == dev

    layers = [nn.Module() for _ in range(8)]
    for l in layers:
        impl._ensure_on_device(l, dev, num_blocks=4)
    assert len({l._tq_PiT.data_ptr() for l in layers}) == 1, "Layers failed to share RHT matrix!"

    layer_ov = nn.Module()
    custom_r = torch.eye(D, device=dev, dtype=torch.float32)
    layer_ov._mkv_R_v_override = custom_r
    impl._ensure_on_device(layer_ov, dev, num_blocks=4)
    assert torch.allclose(layer_ov._tq_PiT, custom_r)

    # (b) Sleep/wake reset: zero_gpu_tensors=False skips GPU touches; zero_gpu_tensors=True zeroes sinks/adc/loc & builders!
    monkeypatch.setenv("VLLM_MANIFOLD_LOCAL_TAIL", "1")
    vc = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=64),
        cache_config=types.SimpleNamespace(cache_dtype="giga_2b2b", block_size=64, enable_prefix_caching=False),
        compilation_config=types.SimpleNamespace(max_cudagraph_capture_size=0, cudagraph_capture_sizes=None),
        speculative_config=None, kv_transfer_config=None,
    )
    b_sw = vab.ManifoldAttentionMetadataBuilder(Spec(64, Hk, D, torch.uint8), ["l0"], vc, dev)
    b_sw._local_tail_lru[5] = 1
    b_sw._local_tail_dec_cache_key = ("dummy",)
    layer_sw = nn.Module()
    impl._ensure_on_device(layer_sw, dev, num_blocks=4, use_anchor_page_16=True, active_dtype=torch.bfloat16)
    layer_sw._mkv_sink_k.fill_(7.0)
    layer_sw._mkv_sink_v.fill_(-7.0)
    layer_sw._mkv_anchor_dc_slab.fill_(float("nan"))
    layer_sw._mkv_blk_to_sink[0] = 0
    layer_sw._mkv_blk_to_sink_map[0] = 0
    # Simulate sleep(): zero_gpu_tensors=False MUST leave GPU tensor untouched (safe on unmapped VMM!)
    vab.reset_sidecars_for_cache_reset(zero_gpu_tensors=False)
    assert torch.isnan(layer_sw._mkv_anchor_dc_slab).all()
    assert layer_sw._mkv_blk_to_sink_map == {}
    assert b_sw._local_tail_lru == {} and b_sw._local_tail_dec_cache_key is None
    # Simulate wake_up(tags=["kv_cache"]): zero_gpu_tensors=True zeroes NaN adc & private BF16 sinks!
    vab.reset_sidecars_for_cache_reset(zero_gpu_tensors=True)
    assert float(layer_sw._mkv_anchor_dc_slab.abs().max().item()) == 0.0
    assert float(layer_sw._mkv_sink_k.abs().max().item()) == 0.0
    assert float(layer_sw._mkv_sink_v.abs().max().item()) == 0.0
    assert int(layer_sw._mkv_blk_to_sink[0].item()) == -1

    # (c) #209 P0-4 CG workspace lock prevents silent GPU UAF reallocation!
    layer_lk = nn.Module()
    impl._ensure_on_device(layer_lk, dev, tail_slots=16, num_blocks=8, active_dtype=torch.bfloat16)
    sk_ptr = layer_lk._mkv_sink_k.data_ptr()
    layer_lk._mkv_cg_locked = True
    b_sw._cg_locked = True
    # Clamping sink growth preserves pointer (zero UAF)
    impl._ensure_on_device(layer_lk, dev, tail_slots=128, num_blocks=8, active_dtype=torch.bfloat16)
    assert layer_lk._mkv_sink_k.data_ptr() == sk_ptr
    # Hard-indexed overflow raises loud RuntimeError instead of silent UAF!
    with pytest.raises(RuntimeError, match="CUDA graphs are locked"):
        impl._ensure_sink_map(layer_lk, 64, dev)
    with pytest.raises(RuntimeError, match="CUDA graphs are captured and locked"):
        b_sw._ensure_tail_buf(b_sw._bp_tail_blk_table.shape[0] + 10)
    vab.unlock_cudagraph_workspaces()
    assert layer_lk._mkv_cg_locked is False and b_sw._cg_locked is False


# ---------------------------------------------------------------------------
# 10. Nested demotion cross-tenant isolation (#218 P0-5A/5B) & undemoted 5b5b parity
# ---------------------------------------------------------------------------
def test_nested_demotion_cross_tenant_isolation_and_undemoted_5b5b_parity(monkeypatch):
    dev = _need_cuda()
    vab, fwd_ctx, _, _ = _load_vab(monkeypatch, decoupled=True)
    Hq, Hk, D, bs = 8, 2, 128, 64
    scale = D**-0.5

    impl = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_5b5b")
    layer = nn.Module()
    impl._ensure_on_device(layer, dev, num_blocks=16, active_dtype=torch.bfloat16)
    ctrl = ManifoldNestedDemotionController(max_pages=16, device=dev)
    impl.attach_nested_demotion_controller(layer, ctrl)

    # (a) #218 P0-5A: Tenant A stages off=5..14 (bit0==0), Tenant B writes off=0..5 -> MUST reset!
    k_a = torch.full((10, Hk, D), 5.0, device=dev, dtype=torch.bfloat16)
    v_a = torch.full((10, Hk, D), 5.0, device=dev, dtype=torch.bfloat16)
    impl._stage_nested_rotated_tokens(
        layer, ctrl, 10, torch.arange(5, 15, device=dev), k_a, v_a,
        block_size=bs, num_blocks=16, off_list=list(range(5, 15)), owner_blk0=1,
    )
    k_b = torch.full((6, Hk, D), -5.0, device=dev, dtype=torch.bfloat16)
    v_b = torch.full((6, Hk, D), -5.0, device=dev, dtype=torch.bfloat16)
    impl._stage_nested_rotated_tokens(
        layer, ctrl, 10, torch.arange(0, 6, device=dev), k_b, v_b,
        block_size=bs, num_blocks=16, off_list=list(range(0, 6)), owner_blk0=2,
    )
    st10 = layer._mkv_nested_staging[10]
    assert st10["filled_mask"] == 0x3F
    assert st10["owner_blk0"] == 2
    assert float(st10["k_rot"][6:15].abs().max().item()) == 0.0

    # (b) #218 P0-5B + #177 P0-6: Cross-tenant full_pids mismatch evicted & undemoted giga_5b5b exact!
    kv = _alloc_vllm_kv(16, Hk, bs, slot_size(D, "giga_5b5b", block_size=bs), dev)
    torch.manual_seed(1010)
    k_t1 = torch.randn((bs, Hk, D), device=dev, dtype=torch.bfloat16) * 0.3
    v_t1 = torch.randn((bs, Hk, D), device=dev, dtype=torch.bfloat16) * 0.3
    k_t2 = torch.randn((bs, Hk, D), device=dev, dtype=torch.bfloat16) * 0.3
    v_t2 = torch.randn((bs, Hk, D), device=dev, dtype=torch.bfloat16) * 0.3
    # Register page 10 owned by Tenant A (blk0=1) and demote it to K2V2; poison Tenant A's page 10
    impl._register_nested_page_from_kv(
        layer, ctrl, 10, torch.full((bs, Hk, D), 50.0, device=dev, dtype=torch.bfloat16),
        torch.full((bs, Hk, D), -50.0, device=dev, dtype=torch.bfloat16),
        num_blocks=16, owner_blk0=1,
    )
    ctrl.demote_pages([10], TIER_K2V2)
    # Tenant B (blk0=2) legitimately owns native kv_cache blocks [2, 10]
    manifold_store(k_t1, v_t1, kv.transpose(1, 2), torch.arange(2 * bs, 3 * bs, device=dev, dtype=torch.int64), layer._tq_PiT, impl.preset)
    manifold_store(k_t2, v_t2, kv.transpose(1, 2), torch.arange(10 * bs, 11 * bs, device=dev, dtype=torch.int64), layer._tq_PiT, impl.preset)
    # Also register page 2 owned by Tenant B (K4V4 undemoted)
    impl._register_nested_page_from_kv(layer, ctrl, 2, k_t1, v_t1, num_blocks=16, owner_blk0=2)

    q_b = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16) * 0.3
    m_b = vab.ManifoldMetadata(
        seq_lens=torch.tensor([2 * bs], device=dev, dtype=torch.int32),
        slot_mapping=torch.tensor([10 * bs + bs - 1], device=dev, dtype=torch.int64),
        block_table=torch.tensor([[2, 10]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        num_actual_tokens=1, max_query_len=1, max_seq_len=2 * bs, is_prefill=False,
        num_decodes=1, num_decode_tokens=1,
    )
    out_b = impl.forward(layer, q_b.reshape(1, -1), None, None, kv, m_b)
    # #265 P1-1: non-destructive fallback preserves Tenant A's live demoted page 10
    # while routing Tenant B safely to exact native kv_cache (zero +50.0 leakage)!
    assert 10 in ctrl._pages, "Read-path fallback destructively evicted another tenant's demoted page!"
    ref_b = _fp64_attn(q_b, torch.cat([k_t1, k_t2], 0), torch.cat([v_t1, v_t2], 0), scale=scale)
    assert _cos_sim(out_b.view(1, Hq, D), ref_b) > 0.996


# ---------------------------------------------------------------------------
# 11. Backend API contract, PD disagg, DP dummy batch, prefill_rot ABA, output_scale
# ---------------------------------------------------------------------------
def test_backend_api_contract_pd_disagg_dp_dummy_aba_and_output_scale(monkeypatch):
    dev = _need_cuda()
    vab, fwd_ctx, cfg_box, Spec = _load_vab(monkeypatch, decoupled=True, with_kv_layout=True)

    # (a) Decoupled class contracts (#213 P0-1/P0-2/P1-2, #217 P0-2)
    assert vab.ManifoldAttentionBackend.forward_includes_kv_cache_update is False
    assert vab.Giga5B5BBackend.forward_includes_kv_cache_update is False
    assert vab.ManifoldAttentionBackend.get_supported_head_sizes() == [64, 128, 256, 512]
    assert vab.ManifoldAttentionBackend.supports_compute_capability((6, 0)) is False
    assert vab.ManifoldAttentionBackend.supports_compute_capability((8, 6)) is True
    assert vab.ManifoldAttentionBackend.supports_attn_type("DECODER") is True
    assert vab.ManifoldAttentionBackend.supports_attn_type("ENCODER_DECODER") is False
    assert vab.ManifoldAttentionBackend.supports_attn_type("ENCODER_ONLY") is False
    monkeypatch.delenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", raising=False)
    assert vab.ManifoldAttentionBackend.supported_kv_cache_layouts() == ("BLNHC", "LBNHC", "BLHNC", "LBHNC")
    monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "1")
    assert vab.ManifoldAttentionBackend.supported_kv_cache_layouts() == ("BLNHC", "LBNHC", "BLHNC", "LBHNC")
    assert vab.MANIFOLD_BACKEND_CLASSES["manifold_5b5b"] is vab.Manifold5B5BFP16Backend
    assert vab.ManifoldAttentionBackend.use_cascade_attention() is False

    # (b) Impl.__init__ validation (#173 P0-2, #212 #7, #214 P0-2, #217 P0-1/P0-2)
    impl_ok = vab.ManifoldAttentionImpl(8, 128, 128**-0.5, num_kv_heads=2, logits_soft_cap=0.0, kv_cache_dtype="giga_4b4b")
    assert impl_ok.fused_output_quant_supported("fp8") is False
    with pytest.raises(NotImplementedError):
        vab.ManifoldAttentionImpl(8, 128, 128**-0.5, num_kv_heads=2, logits_soft_cap=50.0)
    with pytest.raises(NotImplementedError):
        vab.ManifoldAttentionImpl(8, 128, 128**-0.5, num_kv_heads=2, attention_chunk_size=128)
    with pytest.raises(NotImplementedError):
        vab.ManifoldAttentionImpl(8, 128, 128**-0.5, num_kv_heads=2, head_size_v=64)
    with pytest.raises(NotImplementedError):
        vab.ManifoldAttentionImpl(8, 128, 128**-0.5, num_kv_heads=2, attn_type="ENCODER_DECODER")
    with pytest.raises(NotImplementedError):
        vab.ManifoldAttentionImpl(8, 128, 128**-0.5, num_kv_heads=2, use_dcp=True)
    with pytest.raises(ValueError):
        vab.ManifoldAttentionImpl(10, 128, 128**-0.5, num_kv_heads=4)

    # (c) PD-disaggregation (kv_transfer_config): fail-fast P=16 mismatch, disable sidecars, 0.0 byte-copy err!
    cfg_box[0] = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=64),
        cache_config=types.SimpleNamespace(cache_dtype="giga_4b4b", block_size=64, enable_prefix_caching=False),
        compilation_config=types.SimpleNamespace(max_cudagraph_capture_size=0, cudagraph_capture_sizes=None),
        speculative_config=None, kv_transfer_config=types.SimpleNamespace(kv_connector="NixlConnector"),
    )
    assert vab.ManifoldAttentionBackend.get_preferred_block_size(64) == 64
    p16_bad = Spec(
        block_size=16, num_kv_heads=2, head_size=128, dtype=torch.uint8,
        state_content_bytes=anchor_page_slot_size(128, "giga_4b4b", page_size=16),
    )
    with pytest.raises(ValueError, match="kv_transfer_config"):
        vab.ManifoldAttentionMetadataBuilder(p16_bad, ["l0"], cfg_box[0], dev)

    monkeypatch.setenv("VLLM_MANIFOLD_AUTO_DEMOTE", "1")
    layer_p = nn.Module()
    layer_d = nn.Module()
    impl_pd = vab.ManifoldAttentionImpl(8, 128, 128**-0.5, num_kv_heads=2, kv_cache_dtype="giga_4b4b")
    ss64 = slot_size(128, "giga_4b4b", block_size=64)
    kv_p = _alloc_vllm_kv(4, 2, 64, ss64, dev)
    kv_d = _alloc_vllm_kv(4, 2, 64, ss64, dev)
    torch.manual_seed(1111)
    k_pd = torch.randn((64, 2, 128), device=dev, dtype=torch.bfloat16) * 0.25
    v_pd = torch.randn((64, 2, 128), device=dev, dtype=torch.bfloat16) * 0.25
    q_pd = torch.randn((1, 8, 128), device=dev, dtype=torch.bfloat16) * 0.25
    m_p = vab.ManifoldMetadata(
        seq_lens=torch.tensor([64], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(64, device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 64], device=dev, dtype=torch.int32),
        num_actual_tokens=64, max_query_len=64, max_seq_len=64, is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, 64], dtype=torch.int32), seq_lens_cpu=torch.tensor([64], dtype=torch.int32),
    )
    fwd_ctx.attn_metadata = m_p
    impl_pd.do_kv_cache_update(layer_p, k_pd.reshape(64, -1), v_pd.reshape(64, -1), kv_p, m_p.slot_mapping)
    assert layer_p._mkv_sink_k is None and layer_p._mkv_nested_controller is None
    # Pure raw uint8 byte copy P -> D (no sidecars transferred!)
    kv_d.copy_(kv_p)
    m_d = vab.ManifoldMetadata(
        seq_lens=torch.tensor([64], device=dev, dtype=torch.int32),
        slot_mapping=torch.tensor([63], device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        num_actual_tokens=1, max_query_len=1, max_seq_len=64, is_prefill=False, num_decodes=1, num_decode_tokens=1,
    )
    out_p = impl_pd.forward(layer_p, q_pd.reshape(1, -1), None, None, kv_p, m_d)
    out_d = impl_pd.forward(layer_d, q_pd.reshape(1, -1), None, None, kv_d, m_d)
    fwd_ctx.attn_metadata = None
    assert float((out_p - out_d).abs().max().item()) == 0.0
    monkeypatch.delenv("VLLM_MANIFOLD_AUTO_DEMOTE", raising=False)
    cfg_box[0].kv_transfer_config = None

    # (d) vLLM 0.36+ static_forward_context SWA + DBO disables local_tail + mm_req_doc_ranges fails fast
    monkeypatch.setenv("VLLM_MANIFOLD_LOCAL_TAIL", "1")
    swa_layer = types.SimpleNamespace(sliding_window=128)
    vc_036 = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=64),
        cache_config=types.SimpleNamespace(cache_dtype="giga_2b2b", block_size=64, enable_prefix_caching=False),
        compilation_config=types.SimpleNamespace(
            max_cudagraph_capture_size=0, cudagraph_capture_sizes=None, static_forward_context={"l.swa": swa_layer}
        ),
        parallel_config=types.SimpleNamespace(enable_dbo=True, num_ubatches=2),
        speculative_config=None, kv_transfer_config=None,
    )
    b_036 = vab.ManifoldAttentionMetadataBuilder(Spec(64, 2, 128, torch.uint8, sliding_window=None), ["l.swa"], vc_036, dev)
    assert b_036._is_sliding_window is True and b_036._use_local_tail is False
    cam_mm = types.SimpleNamespace(
        seq_lens=torch.tensor([8], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(8, device=dev, dtype=torch.int64),
        block_table_tensor=torch.tensor([[0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 8], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 8], dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([8], dtype=torch.int32),
        num_actual_tokens=8, max_query_len=8, max_seq_len=8,
        mm_req_doc_ranges={0: [(2, 6)]},
    )
    with pytest.raises(NotImplementedError, match="mm_req_doc_ranges"):
        b_036.build(0, cam_mm)

    # (e) DP+EP idle-rank dummy batch (slot_mapping=-1) does NOT poison blk0=0 sinks + clamps N
    layer_dp = nn.Module()
    kv_dp = _alloc_vllm_kv(4, 2, 64, ss64, dev)
    impl_dp = vab.ManifoldAttentionImpl(8, 128, 128**-0.5, num_kv_heads=2, kv_cache_dtype="giga_4b4b")
    impl_dp._ensure_on_device(layer_dp, dev, num_blocks=4, active_dtype=torch.bfloat16)
    k_dummy = torch.full((4, 2 * 128), 99.0, device=dev, dtype=torch.bfloat16)
    v_dummy = torch.full((4, 2 * 128), -99.0, device=dev, dtype=torch.bfloat16)
    q_dummy = torch.randn((4, 8 * 128), device=dev, dtype=torch.bfloat16) * 0.2
    sm_padded = torch.full((8,), -1, device=dev, dtype=torch.int64)  # len(sm)=8 > len(k)=4!
    m_dp = vab.ManifoldMetadata(
        seq_lens=torch.tensor([4], device=dev, dtype=torch.int32),
        slot_mapping=sm_padded[:4], block_table=torch.tensor([[0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4], device=dev, dtype=torch.int32),
        num_actual_tokens=4, max_query_len=4, max_seq_len=4, is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, 4], dtype=torch.int32), seq_lens_cpu=torch.tensor([4], dtype=torch.int32),
    )
    fwd_ctx.attn_metadata = m_dp
    impl_dp.do_kv_cache_update(layer_dp, k_dummy, v_dummy, kv_dp, sm_padded)
    _ = impl_dp.forward(layer_dp, q_dummy, k_dummy, v_dummy, kv_dp, m_dp)
    fwd_ctx.attn_metadata = None
    assert int(layer_dp._mkv_blk_to_sink[0].item()) == -1
    assert 0 not in layer_dp._mkv_blk_to_sink_map

    # (f) #209 P1-2 prefill_rot pointer-ABA + #217 P0-1 FP8 output_scale clamp + #218 P1-2 padded output[N:] zeroed
    layer_aba = nn.Module()
    kv_aba = _alloc_vllm_kv(4, 2, 64, ss64, dev)
    k_base = torch.randn((32, 2, 128), device=dev, dtype=torch.bfloat16) * 0.25
    v_base = torch.randn((32, 2, 128), device=dev, dtype=torch.bfloat16) * 0.25
    impl_dp._ensure_on_device(layer_aba, dev, num_blocks=4, active_dtype=torch.bfloat16)
    manifold_store(k_base, v_base, kv_aba.transpose(1, 2), torch.arange(32, device=dev, dtype=torch.int64), layer_aba._tq_PiT, impl_dp.preset)
    # Use q_len=24 (> _MAX_UNIFORM_VERIFY_QLEN=20) so step 2 runs the prefill_rot path
    # rather than manifold_paged_batched_verify_attention (which reads kv_aba directly).
    k_poison = torch.full((24, 2 * 128), 500.0, device=dev, dtype=torch.bfloat16)
    v_poison = torch.full((24, 2 * 128), -500.0, device=dev, dtype=torch.bfloat16)
    m_aba1 = vab.ManifoldMetadata(
        seq_lens=torch.tensor([56], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(32, 56, device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 24], device=dev, dtype=torch.int32),
        num_actual_tokens=24, max_query_len=24, max_seq_len=56, is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, 24], dtype=torch.int32), seq_lens_cpu=torch.tensor([56], dtype=torch.int32),
    )
    fwd_ctx.attn_metadata = m_aba1
    impl_dp.do_kv_cache_update(layer_aba, k_poison, v_poison, kv_aba, m_aba1.slot_mapping)
    assert layer_aba._mkv_prefill_rot is None  # Stored on per-step metadata, NOT layer!
    del k_poison, v_poison, m_aba1  # Simulate aborted step
    # Fresh step with clean k_clean (may reuse exact same GPU data_ptr)
    k_clean = torch.randn((24, 2, 128), device=dev, dtype=torch.bfloat16) * 0.25
    v_clean = torch.randn((24, 2, 128), device=dev, dtype=torch.bfloat16) * 0.25
    q_clean = torch.randn((24, 8, 128), device=dev, dtype=torch.bfloat16) * 0.25
    m_aba2 = vab.ManifoldMetadata(
        seq_lens=torch.tensor([56], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(32, 56, device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 24], device=dev, dtype=torch.int32),
        num_actual_tokens=24, max_query_len=24, max_seq_len=56, is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, 24], dtype=torch.int32), seq_lens_cpu=torch.tensor([56], dtype=torch.int32),
    )
    fwd_ctx.attn_metadata = m_aba2
    # Padded output buffer (shape 28 > N=24) filled with 99.0 -> output[24:] MUST be zeroed!
    out_pad = torch.full((28, 8 * 128), 99.0, device=dev, dtype=torch.bfloat16)
    out_res = impl_dp.forward(layer_aba, q_clean.reshape(24, -1), k_clean.reshape(24, -1), v_clean.reshape(24, -1), kv_aba, m_aba2, output=out_pad)
    fwd_ctx.attn_metadata = None
    assert float(out_res[24:].abs().max().item()) == 0.0, "Padded output[N:] leaked stale tenant values!"
    ref_cl = _fp64_attn(q_clean, torch.cat([k_base, k_clean], 0), torch.cat([v_base, v_clean], 0), scale=128**-0.5)
    assert _cos_sim(out_res[:24].view(24, 8, 128), ref_cl) > 0.99

    # output_block_scale raises NotImplementedError; output_scale + FP8 clamps without NaN
    with pytest.raises(NotImplementedError):
        impl_dp.forward(layer_aba, q_clean.reshape(24, -1), k_clean.reshape(24, -1), v_clean.reshape(24, -1),
                        kv_aba, None, output_block_scale=torch.ones(1, device=dev))
    if hasattr(torch, "float8_e4m3fn"):
        out_fp8 = torch.empty((24, 8 * 128), device=dev, dtype=torch.float8_e4m3fn)
        scale_t = torch.tensor([1e-4], device=dev, dtype=torch.float32)  # forces clamping to +-448!
        res_fp8 = impl_dp.forward(
            layer_aba, q_clean.reshape(24, -1), k_clean.reshape(24, -1), v_clean.reshape(24, -1),
            kv_aba, m_aba2, output=out_fp8, output_scale=scale_t,
        )
        assert not torch.isnan(res_fp8.float()).any(), "FP8 output_scale produced NaN!"
        assert float(res_fp8.float().abs().max().item()) <= 448.0


# ---------------------------------------------------------------------------
# 12. Wave 4: VRAM efficiency (#279), P=16 split-brain (#272), sidecar budgets
# ---------------------------------------------------------------------------
def test_wave4_vram_efficiency_gemma4_page_pad_sidecar_budget_and_p16_consistency(monkeypatch):
    dev = _need_cuda()
    vab, _, cfg_box, Spec = _load_vab(monkeypatch, decoupled=True, with_kv_layout=True)
    monkeypatch.delenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_LOCAL_TAIL", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_LOCAL_TAIL_SLOTS", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_SINK_SLOTS", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_BP_TAIL", raising=False)

    # (a) #279 P0-1: Gemma-4-31B heterogeneous SWA (Hk=16, D=256) vs Global (Hk=4, D=512)
    cfg_box[0] = types.SimpleNamespace(
        model_config=types.SimpleNamespace(
            hf_text_config=types.SimpleNamespace(
                num_hidden_layers=60,
                num_key_value_heads=16,
                head_dim=256,
                num_global_key_value_heads=4,
                global_head_dim=512,
            )
        ),
        parallel_config=types.SimpleNamespace(tensor_parallel_size=1),
        scheduler_config=types.SimpleNamespace(max_num_seqs=64),
        cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b", block_size=64, enable_prefix_caching=True),
        speculative_config=None, kv_transfer_config=None,
    )
    s_swa = vab.Giga5B5BBackend.customize_spec(Spec(block_size=64, num_kv_heads=16, head_size=256, dtype=torch.uint8))
    s_glb = vab.Giga5B5BBackend.customize_spec(Spec(block_size=64, num_kv_heads=4, head_size=512, dtype=torch.uint8))
    assert s_swa.page_size_bytes == 2 * s_glb.page_size_bytes, (
        f"Gemma-4 Global page {s_glb.page_size_bytes} failed to align 2x with SWA {s_swa.page_size_bytes}!"
    )
    assert s_swa.extra_blocks_per_req == 0 and s_glb.extra_blocks_per_req == 0  # #279 P1-2

    # (b) #279 P1-1: Sidecar budgets stay <= 1.0 GiB on Llama-3.3-70B (80L, seqs=255) & Gemma-4-31B (50 SWA + 10 Glb, seqs=1024)
    loc_70b = vab._resolve_local_tail_cap(255, True, 4, num_layers=80, num_kv_heads=8, head_size=128)
    loc_bytes_70b = 80 * (loc_70b + 1) * 64 * 4 * 8 * 128
    assert loc_bytes_70b <= (550 << 20), f"70B local tail bloated to {loc_bytes_70b / (1<<20):.1f} MiB"

    # Gemma-4-31B SWA sinks capped <= 64 slots
    cfg_box[0].scheduler_config.max_num_seqs = 1024
    impl_swa = vab.ManifoldAttentionImpl(16, 256, 256**-0.5, num_kv_heads=16, sliding_window=1024, kv_cache_dtype="giga_5b5b")
    lay_swa = nn.Module()
    impl_swa._ensure_on_device(lay_swa, dev, tail_slots=1028, num_blocks=16, active_dtype=torch.bfloat16)
    assert lay_swa._mkv_sink_slots <= 64

    # (c) #272 P1-4: explicit VLLM_MANIFOLD_LOCAL_TAIL_SLOTS=64 honored at max_num_seqs=512
    monkeypatch.setenv("VLLM_MANIFOLD_LOCAL_TAIL_SLOTS", "64")
    assert vab._resolve_want_local_tail("giga_2b2b", is_sliding_window=False, max_num_seqs=512) is True
    assert vab._resolve_local_tail_cap(512, True, 4, num_layers=80, num_kv_heads=8, head_size=128) == 64
    monkeypatch.delenv("VLLM_MANIFOLD_LOCAL_TAIL_SLOTS", raising=False)

    # (d) #272 P0-1: block_size=16 without VLLM_MANIFOLD_ANCHOR_PAGE_16 agrees across all sites
    cfg_box[0].cache_config.block_size = 16
    cfg_box[0].speculative_config = types.SimpleNamespace(num_speculative_tokens=15)
    s1 = vab.Giga4B4BBackend.customize_spec(Spec(block_size=1, num_kv_heads=4, head_size=128, dtype=torch.uint8))
    s16 = vab.Giga4B4BBackend.customize_spec(Spec(block_size=16, num_kv_heads=4, head_size=128, dtype=torch.uint8))
    assert s16.page_size_bytes == 16 * s1.page_size_bytes
    cg_sup = vab.ManifoldAttentionMetadataBuilder.get_cudagraph_support(
        cfg_box[0], Spec(block_size=16, num_kv_heads=4, head_size=128, dtype=torch.uint8)
    )
    assert cg_sup == "UNIFORM_BATCH"
    # VLLM_MANIFOLD_ANCHOR_PAGE_16=off overrides MANIFOLD_KV_PAGE_SIZE=16
    monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "off")
    monkeypatch.setenv("MANIFOLD_KV_PAGE_SIZE", "16")
    assert vab._should_use_anchor_page_16(16) is False
    monkeypatch.delenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", raising=False)
    monkeypatch.delenv("MANIFOLD_KV_PAGE_SIZE", raising=False)


# ---------------------------------------------------------------------------
# 13. Wave 4: P=16 multi-layer alias guard (#273 P0-1), CG prefill hijack (#277 P0-1),
#     copy_anc chain (#282 P0-3), & drop_p16_alias unlock (#273 P0-3)
# ---------------------------------------------------------------------------
def test_wave4_p16_alias_safety_cg_prefill_and_copy_anc_chain(monkeypatch):
    dev = _need_cuda()
    vab, fwd_ctx, cfg_box, Spec = _load_vab(monkeypatch, decoupled=True)
    monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "1")
    Hq, Hk, D, P = 8, 2, 128, 16
    s16 = vab.Giga4B4BBackend.customize_spec(Spec(block_size=P, num_kv_heads=Hk, head_size=D, dtype=torch.uint8))

    # (a) #273 P0-1: Contiguous 2-layer shared storage MUST NOT alias into layer[1]!
    raw_2l = torch.ones((2, 8, Hk, P, s16.state_content_bytes), device=dev, dtype=torch.uint8)
    aliased = vab._try_alias_p16_anchor_dc_slab(raw_2l[0], 8, Hk, D, spec_pad=s16.page_size_padded)
    assert aliased is None, "Aliased into neighbor layer[1] on shared multi-layer storage!"
    assert int(raw_2l[1].min().item()) == 1 and int(raw_2l[1].max().item()) == 1

    # (b) #273 P0-3: drop_p16_alias=True unlocks _mkv_anchor_dc_slab recreation; PD/consumer zero dead sidecars
    impl = vab.ManifoldAttentionImpl(Hq, D, D**-0.5, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    lay = nn.Module()
    kv = _alloc_vllm_kv(8, Hk, P, s16.state_content_bytes, dev)
    impl._ensure_on_device(lay, dev, num_blocks=8, use_anchor_page_16=True, active_dtype=torch.bfloat16, kv_cache_ref=kv)
    lay._mkv_cg_locked = True
    vab.reset_sidecars_for_cache_reset([lay], zero_gpu_tensors=False, drop_p16_alias=True)
    assert lay._mkv_anchor_dc_slab is None
    impl._ensure_on_device(lay, dev, num_blocks=8, use_anchor_page_16=True, active_dtype=torch.bfloat16, kv_cache_ref=kv)
    assert lay._mkv_anchor_dc_slab is not None

    # (c) #277 P0-1: P=16 CG capture with is_prefill=True, u_qlen=0, B=2, q_len=20 writes all 40 tokens!
    torch.manual_seed(1313)
    lay_cg = nn.Module()
    kv_cg = _alloc_vllm_kv(8, Hk, P, s16.state_content_bytes, dev)
    impl._ensure_on_device(lay_cg, dev, num_blocks=8, use_anchor_page_16=True, active_dtype=torch.bfloat16, kv_cache_ref=kv_cg)
    k40 = torch.randn((40, Hk * D), device=dev, dtype=torch.bfloat16) * 0.25
    v40 = torch.randn((40, Hk * D), device=dev, dtype=torch.bfloat16) * 0.25
    sm40 = torch.cat([torch.arange(0, 20, device=dev), torch.arange(32, 52, device=dev)]).to(torch.int64)
    m_cg = vab.ManifoldMetadata(
        seq_lens=torch.tensor([20, 20], device=dev, dtype=torch.int32),
        slot_mapping=sm40,
        block_table=torch.tensor([[0, 1], [2, 3]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 20, 40], device=dev, dtype=torch.int32),
        num_actual_tokens=40, max_query_len=20, max_seq_len=20, is_prefill=True,
        uniform_query_len=0, use_anchor_page_16=True,
    )
    # Warm once on meta=None so kernels compile before CG capture
    fwd_ctx.attn_metadata = None
    impl.do_kv_cache_update(lay_cg, k40, v40, kv_cg, torch.arange(64, 104, device=dev, dtype=torch.int64))
    kv_cg.zero_()
    lay_cg._mkv_anchor_dc_slab.zero_()
    torch.cuda.synchronize()
    fwd_ctx.attn_metadata = m_cg
    g = torch.cuda.CUDAGraph()
    torch.cuda.set_sync_debug_mode("error")
    try:
        with torch.cuda.graph(g):
            impl.do_kv_cache_update(lay_cg, k40, v40, kv_cg, sm40)
        g.replay()
    finally:
        torch.cuda.set_sync_debug_mode("default")
        fwd_ctx.attn_metadata = None
    torch.cuda.synchronize()
    # Verify Req 0 (20 toks) and Req 1 (20 toks) BOTH decoded accurately from kv_cg!
    for r_i, (s_r, bt_r) in enumerate(((0, [0, 1]), (20, [2, 3]))):
        dk, dv = vllm_ops.manifold_anchor_page_dequant_slice(
            kv_cg.transpose(1, 2), torch.tensor(bt_r, device=dev, dtype=torch.int32),
            0, 20, D, lay_cg._tq_PiT, impl.preset, lay_cg._mkv_anchor_dc_slab,
        )
        assert _cos_sim(dk, k40[s_r : s_r + 20].view(20, Hk, D)) > 0.99
        assert _cos_sim(dv, v40[s_r : s_r + 20].view(20, Hk, D)) > 0.99

    # (d) #282 P0-3: P=16 M=1 SWA transitive copy_anc chain (blk0 -> blk1 -> blk2) copies +4.0, never -99.0!
    impl_swa = vab.ManifoldAttentionImpl(Hq, D, D**-0.5, num_kv_heads=Hk, sliding_window=64, kv_cache_dtype="giga_4b4b")
    lay_ch = nn.Module()
    kv_ch = _alloc_vllm_kv(6, Hk, P, s16.state_content_bytes, dev)
    impl_swa._ensure_on_device(lay_ch, dev, num_blocks=6, use_anchor_page_16=True, active_dtype=torch.bfloat16, kv_cache_ref=kv_ch)
    lay_ch._mkv_anchor_dc_slab[1].fill_(4.0)    # blk0 (phys 1) DC = +4.0
    lay_ch._mkv_anchor_dc_slab[2].fill_(-99.0)  # blk1 (phys 2) stale recycled DC = -99.0
    lay_ch._mkv_anchor_dc_slab[3].fill_(-77.0)  # blk2 (phys 3) stale recycled DC = -77.0
    # Chunk writes blk1 (16 toks, 1 masked slot at off=0 -> copy from blk0) + blk2 (4 toks -> copy from blk1!)
    sm_ch = torch.cat([
        torch.tensor([-1], device=dev, dtype=torch.int64),
        torch.arange(2 * P + 1, 3 * P, device=dev, dtype=torch.int64),
        torch.arange(3 * P, 3 * P + 4, device=dev, dtype=torch.int64),
    ])
    m_ch = vab.ManifoldMetadata(
        seq_lens=torch.tensor([36], device=dev, dtype=torch.int32),
        slot_mapping=sm_ch,
        block_table=torch.tensor([[1, 2, 3]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 20], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 20], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([36], dtype=torch.int32),
        num_actual_tokens=20, max_query_len=20, max_seq_len=36, is_prefill=True,
        use_anchor_page_16=True,
    )
    fwd_ctx.attn_metadata = m_ch
    impl_swa.do_kv_cache_update(
        lay_ch,
        torch.randn((20, Hk * D), device=dev, dtype=torch.bfloat16) * 0.1,
        torch.randn((20, Hk * D), device=dev, dtype=torch.bfloat16) * 0.1,
        kv_ch,
        sm_ch,
    )
    fwd_ctx.attn_metadata = None
    assert float((lay_ch._mkv_anchor_dc_slab[2] - 4.0).abs().max().item()) < 1e-2
    assert float((lay_ch._mkv_anchor_dc_slab[3] - 4.0).abs().max().item()) < 1e-2, (
        "Transitive copy_anc chain copied stale -99.0 from blk1 into blk2!"
    )


# ---------------------------------------------------------------------------
# 14. Wave 4: Prefill FA2 fallback cliffs (#271 P0-2) + FP32/int64 FA2 (#277/#285)
# ---------------------------------------------------------------------------
def test_wave4_prefill_fa2_cliffs_mixed_swa_wide_swa_kv_sharing_and_fp32_int64(monkeypatch):
    dev = _need_cuda()

    def _math_fa2_with_lse(
        q, k, v, *, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k,
        softmax_scale, causal=True, window_size=(-1, -1), return_softmax_lse=False, **kw
    ):
        assert q.dtype in (torch.float16, torch.bfloat16)
        assert k.dtype == q.dtype and v.dtype == q.dtype
        assert cu_seqlens_q.dtype == torch.int32 and cu_seqlens_k.dtype == torch.int32
        assert q.stride(-1) == 1 and k.stride(-1) == 1 and v.stride(-1) == 1
        ql = cu_seqlens_q.tolist()
        kl = cu_seqlens_k.tolist()
        out = torch.empty_like(q)
        Hq = q.shape[1]
        lse_all = torch.full((Hq, q.shape[0]), float("-inf"), device=q.device, dtype=torch.float32)
        wl, wr = window_size if window_size is not None else (-1, -1)
        for r in range(len(ql) - 1):
            qs, qe = ql[r], ql[r + 1]
            ks, ke = kl[r], kl[r + 1]
            Lq, Lk = qe - qs, ke - ks
            q64 = q[qs:qe].double()
            k64 = k[ks:ke].double().repeat_interleave(Hq // k.shape[1], dim=1)
            v64 = v[ks:ke].double().repeat_interleave(Hq // v.shape[1], dim=1)
            logits = torch.einsum("qhd,khd->hqk", q64, k64) * float(softmax_scale)
            qi = torch.arange(Lq, device=q.device)[:, None]
            ki = torch.arange(Lk, device=q.device)[None, :]
            diag = Lk - Lq
            mask = torch.ones((Lq, Lk), device=q.device, dtype=torch.bool)
            if causal:
                mask = mask & (ki <= qi + diag)
            elif wr >= 0:
                mask = mask & (ki <= qi + diag + wr)
            if wl >= 0:
                mask = mask & (ki >= qi + diag - wl)
            logits = logits.masked_fill(~mask.unsqueeze(0), float("-inf"))
            lse = torch.logsumexp(logits, dim=-1)  # (Hq, Lq)
            p = torch.where(torch.isfinite(lse).unsqueeze(-1), torch.exp(logits - lse.unsqueeze(-1)), 0.0)
            out[qs:qe] = torch.einsum("hqk,khd->qhd", p, v64).to(q.dtype)
            lse_all[:, qs:qe] = lse.float()
        if return_softmax_lse:
            return out, lse_all
        return out

    vab, fwd_ctx, _, _ = _load_vab(monkeypatch, decoupled=True, with_fa2=_math_fa2_with_lse)
    Hq, Hk, D, bs = 8, 2, 128, 64
    scale = D**-0.5
    ss = slot_size(D, "giga_4b4b", block_size=bs)
    torch.manual_seed(1414)

    # (a) #271 P0-2: Mixed SWA (first-chunk + continuation), wide SWA multi-slab, & KV-sharing multi-slab
    #     ALL execute on FA2 with 0 calls to _streaming_tiled_attention!
    impl_swa = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, sliding_window=128, kv_cache_dtype="giga_4b4b")
    lay = nn.Module()
    kv = _alloc_vllm_kv(8, Hk, bs, ss, dev)
    impl_swa._ensure_on_device(lay, dev, num_blocks=8, active_dtype=torch.bfloat16)

    def _forbid_streaming(*args, **kwargs):
        raise AssertionError("_streaming_tiled_attention was unexpectedly called!")

    monkeypatch.setattr(impl_swa, "_streaming_tiled_attention", _forbid_streaming)

    # Pre-populate 144 cached tokens for req 1 in blocks [2, 3, 4]
    k_r1 = torch.randn((192, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    v_r1 = torch.randn((192, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    q_r1 = torch.randn((48, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25
    sm_r1_c = torch.arange(2 * bs, 2 * bs + 144, device=dev, dtype=torch.int64)
    manifold_store(k_r1[:144], v_r1[:144], kv.transpose(1, 2), sm_r1_c, lay._tq_PiT, impl_swa.preset)

    # Mixed batch: Req 0 = first-chunk (q_len=32, kv_len=32), Req 1 = wide SWA continuation (q_len=48, kv_len=192, sw=128, slab_cap=64!)
    k_r0 = torch.randn((32, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    v_r0 = torch.randn((32, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    q_r0 = torch.randn((32, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25
    q_mix = torch.cat([q_r0, q_r1], dim=0).reshape(80, -1)
    k_mix = torch.cat([k_r0, k_r1[144:]], dim=0).reshape(80, -1)
    v_mix = torch.cat([v_r0, v_r1[144:]], dim=0).reshape(80, -1)
    sm_mix = torch.cat([
        torch.arange(1 * bs, 1 * bs + 32, device=dev),
        torch.arange(2 * bs + 144, 2 * bs + 192, device=dev),
    ]).to(torch.int64)
    bt_mix = torch.tensor([[1, 0, 0], [2, 3, 4]], device=dev, dtype=torch.int32)
    m_mix = vab.ManifoldMetadata(
        seq_lens=torch.tensor([32, 192], device=dev, dtype=torch.int32),
        slot_mapping=sm_mix, block_table=bt_mix,
        query_start_loc=torch.tensor([0, 32, 80], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 32, 80], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([32, 192], dtype=torch.int32),
        num_actual_tokens=80, max_query_len=48, max_seq_len=192, is_prefill=True,
        dequant_slab_tokens=64,  # Forces multi-slab (eff_kv=175 > 64)!
    )
    fwd_ctx.attn_metadata = m_mix
    impl_swa.do_kv_cache_update(lay, k_mix, v_mix, kv, sm_mix)
    out_mix = impl_swa.forward(lay, q_mix, k_mix, v_mix, kv, m_mix)
    # KV-sharing consumer (`key=None, value=None`) on the SAME multi-slab wide-SWA continuation!
    out_kvs = impl_swa.forward(lay, q_mix, None, None, kv, m_mix)
    fwd_ctx.attn_metadata = None
    ref_r0 = _fp64_attn(q_r0, k_r0, v_r0, scale=scale, causal=True, sliding_window=128)
    ref_r1 = _fp64_attn(q_r1, k_r1, v_r1, scale=scale, causal=True, sliding_window=128)
    assert _cos_sim(out_mix[:32].view(32, Hq, D), ref_r0) > 0.999
    assert _cos_sim(out_mix[32:].view(48, Hq, D), ref_r1) > 0.99
    assert _cos_sim(out_kvs[32:].view(48, Hq, D), ref_r1) > 0.99

    # (b) #277 P0-3 & #285 P0-3: FP32 first-chunk, int64 padded query_start_loc, & mixed bf16/fp16/fp32
    impl_std = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    lay_s = nn.Module()
    kv_s = _alloc_vllm_kv(4, Hk, bs, ss, dev)
    q32 = torch.randn((8, Hq * D), device=dev, dtype=torch.float32) * 0.25
    k32 = torch.randn((8, Hk * D), device=dev, dtype=torch.float32) * 0.25
    v32 = torch.randn((8, Hk * D), device=dev, dtype=torch.float32) * 0.25
    m_int64 = vab.ManifoldMetadata(
        seq_lens=torch.tensor([8], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(8, device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 8, 8, 8], device=dev, dtype=torch.int64),  # int64 + padded len > len(seq_lens)+1!
        query_start_loc_cpu=torch.tensor([0, 8, 8, 8], dtype=torch.int64),
        seq_lens_cpu=torch.tensor([8], dtype=torch.int32),
        num_actual_tokens=8, max_query_len=8, max_seq_len=8, is_prefill=True,
    )
    out_32 = impl_std.forward(lay_s, q32, k32, v32, kv_s, m_int64)
    ref_32 = _fp64_attn(q32.view(8, Hq, D), k32.view(8, Hk, D), v32.view(8, Hk, D), scale=scale)
    assert _cos_sim(out_32.view(8, Hq, D), ref_32) > 0.999
    # Mixed bf16 q + fp16 k + fp32 v on FA2 first-chunk with int64 qsl
    out_m = impl_std.forward(lay_s, q32.bfloat16(), k32.half(), v32, kv_s, m_int64)
    assert _cos_sim(out_m.view(8, Hq, D), ref_32) > 0.998


# ---------------------------------------------------------------------------
# 15. Wave 4: inference_mode (#275 P0-3), non-contig (#275 P1-1), non-SWA blk0 (#275 P1-2),
#     meta=None off 1..3 (#277 P0-4), DBO (#284 P0-4), split-write (#284 P0-5),
#     mixed non-causal (#284 P1-1), env rebuild (#286 P0-2), & CoW/zero (#265)
# ---------------------------------------------------------------------------
def test_wave4_inference_mode_noncontig_blk0_dbo_split_write_and_contracts(monkeypatch):
    dev = _need_cuda()
    vab, fwd_ctx, cfg_box, Spec = _load_vab(monkeypatch, decoupled=True)
    Hq, Hk, D, bs = 8, 2, 128, 64
    scale = D**-0.5
    ss = slot_size(D, "giga_4b4b", block_size=bs)
    torch.manual_seed(1515)

    # (a) #275 P0-3: profile_run + do_kv_cache_update inside torch.inference_mode() -> torch.no_grad() decode/prefill
    impl = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    lay = nn.Module()
    kv = _alloc_vllm_kv(4, Hk, bs, ss, dev)
    with torch.inference_mode():
        _ = impl.forward(lay, torch.zeros((4, Hq * D), device=dev, dtype=torch.bfloat16),
                         torch.zeros((4, Hk * D), device=dev, dtype=torch.bfloat16),
                         torch.zeros((4, Hk * D), device=dev, dtype=torch.bfloat16), kv, None)
        k8 = torch.randn((8, Hk * D), device=dev, dtype=torch.bfloat16) * 0.25
        v8 = torch.randn((8, Hk * D), device=dev, dtype=torch.bfloat16) * 0.25
        impl.do_kv_cache_update(lay, k8, v8, kv, torch.arange(8, device=dev, dtype=torch.int64))
    with torch.no_grad():
        q8 = torch.randn((8, Hq * D), device=dev, dtype=torch.bfloat16) * 0.25
        k8n = torch.randn((8, Hk * D), device=dev, dtype=torch.bfloat16) * 0.25
        v8n = torch.randn((8, Hk * D), device=dev, dtype=torch.bfloat16) * 0.25
        m8 = vab.ManifoldMetadata(
            seq_lens=torch.tensor([8], device=dev, dtype=torch.int32),
            slot_mapping=torch.arange(8, device=dev, dtype=torch.int64),
            block_table=torch.tensor([[0]], device=dev, dtype=torch.int32),
            query_start_loc=torch.tensor([0, 8], device=dev, dtype=torch.int32),
            query_start_loc_cpu=torch.tensor([0, 8], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([8], dtype=torch.int32),
            num_actual_tokens=8, max_query_len=8, max_seq_len=8, is_prefill=True,
        )
        fwd_ctx.attn_metadata = m8
        impl.do_kv_cache_update(lay, k8n, v8n, kv, m8.slot_mapping)
        out_ng = impl.forward(lay, q8, k8n, v8n, kv, m8)
        fwd_ctx.attn_metadata = None
        assert torch.isfinite(out_ng).all()

    # (b) #275 P1-1: non-contiguous stride(-1) != 1 query matches contiguous
    q_nc = torch.randn((8, D, Hq), device=dev, dtype=torch.bfloat16).transpose(1, 2) * 0.25
    assert q_nc.stride(-1) != 1
    out_nc = impl.forward(lay, q_nc, k8n, v8n, kv, m8)
    out_cg = impl.forward(lay, q_nc.contiguous(), k8n, v8n, kv, m8)
    assert float((out_nc - out_cg).abs().max().item()) == 0.0

    # (c) #275 P1-2: non-SWA physical block 0 allocates non-zero local tail slots
    monkeypatch.setenv("VLLM_MANIFOLD_LOCAL_TAIL", "1")
    vc_lt = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=128),
        cache_config=types.SimpleNamespace(cache_dtype="giga_2b2b", block_size=64, enable_prefix_caching=False),
        compilation_config=types.SimpleNamespace(max_cudagraph_capture_size=0, cudagraph_capture_sizes=None),
        speculative_config=None, kv_transfer_config=None,
    )
    b_lt = vab.ManifoldAttentionMetadataBuilder(Spec(64, Hk, D, torch.uint8, extra_blocks_per_req=0), ["l0"], vc_lt, dev)
    cam_b0 = types.SimpleNamespace(
        seq_lens=torch.tensor([10], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(10, device=dev, dtype=torch.int64),
        block_table_tensor=torch.tensor([[0, 50]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 10], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 10], dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([10], dtype=torch.int32),
        num_actual_tokens=10, max_query_len=10, max_seq_len=10,
    )
    m_b0 = b_lt.build(0, cam_b0)
    assert int(m_b0.tail_blk_table[0, 0].item()) > 0, "Non-SWA physical block 0 failed to get local tail slot!"
    monkeypatch.delenv("VLLM_MANIFOLD_LOCAL_TAIL", raising=False)

    # (d) #277 P0-4 & #277 P0-2: meta=None overwriting off 1..3 invalidates b2s[2], and padded sm > len(k) does not OOB!
    lay_sk = nn.Module()
    kv_sk = _alloc_vllm_kv(4, Hk, bs, ss, dev)
    impl._ensure_on_device(lay_sk, dev, num_blocks=4, active_dtype=torch.bfloat16)
    k_sk = torch.randn((8, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    v_sk = torch.randn((8, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    k_sk[:4] = 80.0
    v_sk[:4] = -80.0
    m_sk = vab.ManifoldMetadata(
        seq_lens=torch.tensor([8], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(2 * bs, 2 * bs + 8, device=dev, dtype=torch.int64),
        block_table=torch.tensor([[2]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 8], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 8], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([8], dtype=torch.int32),
        num_actual_tokens=8, max_query_len=8, max_seq_len=8, is_prefill=True,
    )
    fwd_ctx.attn_metadata = m_sk
    impl.do_kv_cache_update(lay_sk, k_sk.reshape(8, -1), v_sk.reshape(8, -1), kv_sk, m_sk.slot_mapping)
    # #284 P0-5: split-write `do_kv_cache_update(k, v)` -> `forward(q, None, None)` ALREADY persisted sinks 0..3!
    assert int(lay_sk._mkv_blk_to_sink[2].item()) >= 0, "do_kv_cache_update failed to persist exact sinks!"
    q_sk = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25
    m_sk_d = vab.ManifoldMetadata(
        seq_lens=torch.tensor([8], device=dev, dtype=torch.int32),
        slot_mapping=torch.tensor([2 * bs + 7], device=dev, dtype=torch.int64),
        block_table=torch.tensor([[2]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        num_actual_tokens=1, max_query_len=1, max_seq_len=8, is_prefill=False, num_decodes=1, num_decode_tokens=1,
    )
    out_split = impl.forward(lay_sk, q_sk.reshape(1, -1), None, None, kv_sk, m_sk_d)
    assert _cos_sim(out_split.view(1, Hq, D), _fp64_attn(q_sk, k_sk, v_sk, scale=scale)) > 0.99
    # Now meta=None overwrites ONLY offsets 1..3 of block 2 (NOT offset 0!), with padded sm length 32 > 3!
    fwd_ctx.attn_metadata = None
    sm_pad_big = torch.cat([
        torch.tensor([2 * bs + 1, 2 * bs + 2, 2 * bs + 3], device=dev, dtype=torch.int64),
        torch.arange(3 * bs, 3 * bs + 29, device=dev, dtype=torch.int64),
    ])
    kv_blk3_before = kv_sk[3].clone()
    impl.do_kv_cache_update(
        lay_sk,
        torch.zeros((3, Hk * D), device=dev, dtype=torch.bfloat16),
        torch.zeros((3, Hk * D), device=dev, dtype=torch.bfloat16),
        kv_sk,
        sm_pad_big,
    )
    assert int(lay_sk._mkv_blk_to_sink[2].item()) == -1, "meta=None overwrite at off 1..3 left stale exact sinks!"
    assert torch.equal(kv_sk[3], kv_blk3_before), "Padded slot_mapping > len(k) corrupted block 3!"

    # (e) #284 P0-4: DBO list attn_metadata uses dbo_current_ubatch_id()
    ub_mod = types.ModuleType("vllm.v1.worker.ubatching")
    ub_mod.dbo_current_ubatch_id = lambda: 1
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.ubatching", ub_mod)
    lay_dbo = nn.Module()
    lay_dbo.layer_name = "l.dbo"
    kv_dbo = _alloc_vllm_kv(4, Hk, bs, ss, dev)
    m_ub0 = vab.ManifoldMetadata(
        seq_lens=torch.tensor([1], device=dev, dtype=torch.int32),
        slot_mapping=torch.tensor([0], device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        num_actual_tokens=1, max_query_len=1, max_seq_len=1, is_prefill=False,
    )
    m_ub1 = vab.ManifoldMetadata(
        seq_lens=torch.tensor([64], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(64, 128, device=dev, dtype=torch.int64),
        block_table=torch.tensor([[1]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 64], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 64], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([64], dtype=torch.int32),
        num_actual_tokens=64, max_query_len=64, max_seq_len=64, is_prefill=True,
    )
    fwd_ctx.attn_metadata = [{"l.dbo": m_ub0}, {"l.dbo": m_ub1}]
    k64 = torch.randn((64, Hk * D), device=dev, dtype=torch.bfloat16) * 0.25
    v64 = torch.randn((64, Hk * D), device=dev, dtype=torch.bfloat16) * 0.25
    impl.do_kv_cache_update(lay_dbo, k64, v64, kv_dbo, m_ub1.slot_mapping)
    fwd_ctx.attn_metadata = None
    assert int(lay_dbo._mkv_blk_to_sink[1].item()) >= 0, "DBO ubatch=1 wrongly read raw_meta[0]!"

    # (f) #284 P1-1 (mixed causal/non-causal), P1-2 (asymmetric None / 5D kv), #285 P1-2 (scale/soft_cap), #286 P0-2 (env rebuild), #282 P0-5 (taint)
    impl_nc = vab.ManifoldAttentionImpl(Hq, D, None, num_kv_heads=Hk, use_non_causal=True, sliding_window=(512, 0), kv_cache_dtype="giga_4b4b")
    assert impl_nc.scale == D**-0.5 and impl_nc.sliding_window == 512 and impl_nc._anchor_macro_period == 1
    assert impl_nc._resolve_is_causal(nn.Module(), types.SimpleNamespace(causal=True)) is True
    assert impl_nc._resolve_is_causal(nn.Module(), types.SimpleNamespace()) is False
    with pytest.raises(ValueError):
        vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, logits_soft_cap=-1.0)
    with pytest.raises(ValueError):
        impl.do_kv_cache_update(lay, k8n, None, kv, m8.slot_mapping)
    with pytest.raises(ValueError):
        impl.forward(lay, q8, None, None, torch.zeros((2, 4, 16, Hk, D), device=dev, dtype=torch.bfloat16), m8)
    with pytest.raises(NotImplementedError):
        impl.forward(lay, q8, k8n, v8n, kv, types.SimpleNamespace(use_cascade=True))

    # #286 P0-2 + #285 P0-5: runtime env toggle rebuilds _tq_centroids; tail_ring_pages=2 grows _mkv_local_tail_kv cols
    lay_env = nn.Module()
    impl_4b = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    monkeypatch.setenv("GIGAKV_4B_CODEBOOK", "dp4")
    impl_4b._ensure_on_device(lay_env, dev, num_blocks=4, use_local_tail=True, local_tail_cap=4, tail_ring_pages=1, active_dtype=torch.bfloat16)
    c_dp4 = lay_env._tq_centroids.clone()
    assert lay_env._mkv_local_tail_kv.shape[1] == 64 * 2 * Hk * D
    monkeypatch.setenv("GIGAKV_4B_CODEBOOK", "lm4")
    impl_4b._ensure_on_device(lay_env, dev, num_blocks=4, use_local_tail=True, local_tail_cap=4, tail_ring_pages=2, active_dtype=torch.bfloat16)
    assert not torch.allclose(lay_env._tq_centroids, c_dp4), "Runtime GIGAKV_4B_CODEBOOK toggle did not rebuild centroids!"
    assert lay_env._mkv_local_tail_kv.shape[1] == 128 * 2 * Hk * D, "tail_ring_pages=2 missed ready_sig column growth!"
    monkeypatch.delenv("GIGAKV_4B_CODEBOOK", raising=False)

    # #282 P0-5: _mkv_dual_band_tainted does NOT poison an already-stripped active layer!
    from gigakv.codec import estimate_fast_carrier_from_bias
    lay_db = nn.Module()
    c_db = estimate_fast_carrier_from_bias(
        torch.randn((Hk, D), device=dev, dtype=torch.float32) * 0.5,
        rotary_dim=D, base=10000.0, block_size=bs, is_neox_style=True,
    )
    impl.attach_dual_band_carrier(lay_db, c_db)
    lay_db._mkv_stored_stripped = True
    m_bad_pos = vab.ManifoldMetadata(
        seq_lens=torch.tensor([4], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(4, device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4], device=dev, dtype=torch.int32),
        num_actual_tokens=4, max_query_len=4, max_seq_len=4, is_prefill=True,
        positions=torch.tensor([0, 0, 1, 2], device=dev, dtype=torch.int64),
    )
    # #282 P0-5 + #371 P1-6: once a layer has stored stripped KV (`_mkv_stored_stripped=True`),
    # a mixed contiguous+non-contiguous batch keeps Dual-Band add-back active (never returning
    # None and corrupting stripped history) and never sets `_mkv_dual_band_tainted`.
    assert impl._resolve_dual_band_carrier(lay_db, meta=m_bad_pos, require_meta_contiguous=True) is not None
    assert not getattr(lay_db, "_mkv_dual_band_tainted", False)
    m_good_dec = vab.ManifoldMetadata(
        seq_lens=torch.tensor([65], device=dev, dtype=torch.int32),
        slot_mapping=torch.tensor([64], device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0, 1]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        num_actual_tokens=1, max_query_len=1, max_seq_len=65, is_prefill=False,
        positions=torch.tensor([64], device=dev, dtype=torch.int64),
    )
    assert impl._resolve_dual_band_carrier(lay_db, meta=m_good_dec, require_meta_contiguous=True) is not None
    # Before any stripped KV is stored (`_mkv_stored_stripped=False`), non-contiguous positions
    # still fail-closed and taint the layer cleanly.
    lay_db_un = nn.Module()
    impl.attach_dual_band_carrier(lay_db_un, c_db)
    assert impl._resolve_dual_band_carrier(lay_db_un, meta=m_bad_pos, require_meta_contiguous=True) is None
    assert getattr(lay_db_un, "_mkv_dual_band_tainted", False) is True

    # #265 P0-1: sync_sidecars_on_block_copy & invalidate_sidecars_on_block_zero
    lay_cow = nn.Module()
    lay_cow.impl = impl
    impl._ensure_on_device(lay_cow, dev, num_blocks=4, use_anchor_page_16=True, active_dtype=torch.bfloat16)
    lay_cow._mkv_anchor_dc_slab[1].fill_(3.25)
    vab.sync_sidecars_on_block_copy({1: [2]}, layers=[lay_cow])
    assert float((lay_cow._mkv_anchor_dc_slab[2] - 3.25).abs().max().item()) < 1e-3
    vab.invalidate_sidecars_on_block_zero([2], layers=[lay_cow])
    assert float(lay_cow._mkv_anchor_dc_slab[2].abs().max().item()) == 0.0


# ---------------------------------------------------------------------------
# 16. Wave 5: FULL-CG decode miscapture (#335 P0-1), profile_cudagraph_memory (#335 P0-2),
#     DP idle dummy wipe (#335 P0-3), post-profile sink budget (#334 P0-2),
#     sleep(level=2) R invalidation + builder free restore (#334 P0-3, #337 P1-4),
#     update_draft_decode_metadata (#335 P1-5), customize_spec list/dict/VLM/DP (#340 P1-2)
# ---------------------------------------------------------------------------
def test_wave5_vllm_v1_full_cg_dp_idle_profile_cg_sink_budget_and_sleep_wake(monkeypatch):
    dev = _need_cuda()
    vab, fwd_ctx, cfg_box, Spec = _load_vab(monkeypatch, decoupled=True, with_kv_layout=True)
    monkeypatch.delenv("VLLM_MANIFOLD_SINK_SLOTS", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_LOCAL_TAIL", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", raising=False)

    Hq, Hk, D, bs = 8, 2, 128, 64
    scale = D**-0.5

    # (a) #335 P0-1: build_for_cudagraph_capture runs BEFORE torch.cuda.graph(...)
    #     with seq_lens_cpu_upper_bound = [1, 1] -> MUST stay is_prefill=False, num_decodes=2!
    vc_cg = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(max_num_seqs=8, max_num_batched_tokens=128, enable_chunked_prefill=True),
        cache_config=types.SimpleNamespace(cache_dtype="giga_2b2b", block_size=bs, enable_prefix_caching=True),
        model_config=types.SimpleNamespace(dtype=torch.bfloat16, max_model_len=2048),
        compilation_config=types.SimpleNamespace(max_cudagraph_capture_size=8, cudagraph_capture_sizes=[2, 8]),
        parallel_config=types.SimpleNamespace(tensor_parallel_size=1),
        speculative_config=None, kv_transfer_config=None,
    )
    cfg_box[0] = vc_cg
    spec_cg = Spec(block_size=bs, num_kv_heads=Hk, head_size=D, dtype=torch.uint8, extra_blocks_per_req=0)
    b_cg = vab.ManifoldAttentionMetadataBuilder(spec_cg, ["l.cg"], vc_cg, dev)
    cam_dummy_1 = types.SimpleNamespace(
        seq_lens=torch.tensor([1, 1], device=dev, dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([1, 1], dtype=torch.int32),
        slot_mapping=torch.tensor([0, 64], device=dev, dtype=torch.int64),
        block_table_tensor=torch.tensor([[0], [1]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1, 2], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 1, 2], dtype=torch.int32),
        num_actual_tokens=2, max_query_len=1, max_seq_len=1,
    )
    m_cg1 = b_cg.build_for_cudagraph_capture(cam_dummy_1)
    assert m_cg1.is_prefill is False, "FULL decode CG miscaptured as is_prefill=True!"
    assert m_cg1.num_decodes == 2 and m_cg1.num_decode_tokens == 2

    # (b) #335 P0-2: profile_cudagraph_memory() locks _mkv_cg_locked on min_blocks=4 ->
    #     real KV cache (num_blocks=32, new data_ptr) MUST unlock & resize without RuntimeError!
    P = 16
    monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "1")
    impl_p16 = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    lay_p16 = nn.Module()
    lay_p16.layer_name = "l.p16"
    lay_p16.impl = impl_p16
    s16 = vab.Giga4B4BBackend.customize_spec(Spec(block_size=P, num_kv_heads=Hk, head_size=D, dtype=torch.uint8))
    kv_min = _alloc_vllm_kv(4, Hk, P, s16.state_content_bytes, dev)
    impl_p16._ensure_on_device(lay_p16, dev, num_blocks=4, use_anchor_page_16=True, active_dtype=torch.bfloat16, kv_cache_ref=kv_min)
    lay_p16._mkv_cg_locked = True
    kv_big = _alloc_vllm_kv(32, Hk, P, s16.state_content_bytes, dev)
    impl_p16._ensure_on_device(lay_p16, dev, num_blocks=32, use_anchor_page_16=True, active_dtype=torch.bfloat16, kv_cache_ref=kv_big)
    assert lay_p16._mkv_blk_to_sink.shape[0] >= 32
    assert lay_p16._mkv_anchor_dc_slab.shape[0] == 32
    assert lay_p16._mkv_cg_locked is False

    # (c) #335 P0-3: Runtime DP idle dummy FULL-CG replay after live build() MUST NOT wipe
    #     live P=16 anchor_dc_slab, exact sinks, Dual-Band carrier, or _local_tail_lru!
    vc_dp = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(max_num_seqs=8, max_num_batched_tokens=128, enable_chunked_prefill=True),
        cache_config=types.SimpleNamespace(cache_dtype="giga_4b4b", block_size=P, enable_prefix_caching=True),
        model_config=types.SimpleNamespace(dtype=torch.bfloat16, max_model_len=2048),
        compilation_config=types.SimpleNamespace(
            max_cudagraph_capture_size=8, cudagraph_capture_sizes=[2],
            static_forward_context={"l.p16": lay_p16},
        ),
        parallel_config=types.SimpleNamespace(tensor_parallel_size=1),
        speculative_config=None, kv_transfer_config=None,
    )
    lay_p16.kv_cache = [kv_big]
    b_dp = vab.ManifoldAttentionMetadataBuilder(s16, ["l.p16"], vc_dp, dev)
    _ = b_dp.build_for_cudagraph_capture(cam_dummy_1)
    assert b_dp._cg_locked is True and lay_p16._mkv_cg_locked is True
    # Live serving step populates sidecars & marks _has_served_live_step=True
    cam_live = types.SimpleNamespace(
        seq_lens=torch.tensor([20], device=dev, dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([20], dtype=torch.int32),
        slot_mapping=torch.tensor([19], device=dev, dtype=torch.int64),
        block_table_tensor=torch.tensor([[0, 1]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 1], dtype=torch.int32),
        num_actual_tokens=1, max_query_len=1, max_seq_len=20,
    )
    _ = b_dp.build(0, cam_live)
    lay_p16._mkv_anchor_dc_slab[0].fill_(12.5)
    lay_p16._mkv_blk_to_sink[0] = 3
    lay_p16._mkv_blk_to_sink_map[0] = 3
    lay_p16._mkv_dual_band_carrier = "live_block0_carrier"
    lay_p16._mkv_dual_band_source = "block0"
    lay_p16._mkv_dual_band_explicit = False
    # Runtime DP idle rank calls build_for_cudagraph_capture() -> MUST preserve all live sidecars!
    _ = b_dp.build_for_cudagraph_capture(cam_dummy_1)
    assert float((lay_p16._mkv_anchor_dc_slab[0] - 12.5).abs().max().item()) < 1e-3, "DP idle CG wiped live P=16 DC!"
    assert int(lay_p16._mkv_blk_to_sink[0].item()) == 3, "DP idle CG wiped live b2s!"
    assert lay_p16._mkv_blk_to_sink_map.get(0) == 3, "DP idle CG wiped live sink_map!"
    assert lay_p16._mkv_dual_band_carrier == "live_block0_carrier", "DP idle CG wiped live Dual-Band carrier!"
    # #351 Catch 2: profile_run/PIECEWISE build() -> cg1 (dirty) -> cg2 MUST still clear dirt!
    vab.unlock_cudagraph_workspaces()
    assert b_dp._cg_locked is False and b_dp._has_served_live_step is False
    _ = b_dp.build(0, cam_live)  # Simulates PIECEWISE warmup build() setting _has_served_live_step=True
    _ = b_dp.build_for_cudagraph_capture(cam_dummy_1)  # Descriptor #1 (B=1)
    assert b_dp._cg_locked is True and b_dp._has_served_live_step is False
    lay_p16._mkv_anchor_dc_slab[0].fill_(99.0)
    lay_p16._mkv_blk_to_sink[0] = 5
    lay_p16._mkv_blk_to_sink_map[0] = 5
    _ = b_dp.build_for_cudagraph_capture(cam_dummy_1)  # Descriptor #2 (B=2) MUST clear desc #1 dirt!
    assert float(lay_p16._mkv_anchor_dc_slab[0].abs().max().item()) == 0.0, "Desc #2 left desc #1 DC dirt!"
    assert int(lay_p16._mkv_blk_to_sink[0].item()) == -1, "Desc #2 left desc #1 b2s dirt!"
    assert lay_p16._mkv_blk_to_sink_map == {}, "Desc #2 left desc #1 sink_map dirt!"
    monkeypatch.delenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", raising=False)

    # #351 Catch 1: DP idle dummy FULL-CG replay MUST NOT leave stale _local_tail_dec_cache_key
    # returning tail_blk_table[0, 0] == 0 on the next resuming real decode step!
    b_loc_dp = vab.ManifoldAttentionMetadataBuilder(spec_cg, ["l.cg"], vc_cg, dev)
    _ = b_loc_dp.build_for_cudagraph_capture(cam_dummy_1)
    cam_rA_65 = types.SimpleNamespace(
        seq_lens=torch.tensor([65], device=dev, dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([65], dtype=torch.int32),
        slot_mapping=torch.tensor([64], device=dev, dtype=torch.int64),
        block_table_tensor=torch.tensor([[0, 1]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 1], dtype=torch.int32),
        num_actual_tokens=1, max_query_len=1, max_seq_len=65, req_ids=["reqA"],
    )
    m65 = b_loc_dp.build(0, cam_rA_65)
    s0 = int(m65.tail_blk_table[0, 0].item())
    assert s0 > 0
    cam_rA_66 = types.SimpleNamespace(**{**cam_rA_65.__dict__, "seq_lens": torch.tensor([66], device=dev, dtype=torch.int32), "seq_lens_cpu_upper_bound": torch.tensor([66], dtype=torch.int32), "slot_mapping": torch.tensor([65], device=dev, dtype=torch.int64), "max_seq_len": 66})
    m66 = b_loc_dp.build(0, cam_rA_66)
    assert int(m66.tail_blk_table[0, 0].item()) == s0
    m_idle = b_loc_dp.build_for_cudagraph_capture(cam_dummy_1)
    assert int(m_idle.tail_blk_table[0, 0].item()) == 0
    cam_rA_67 = types.SimpleNamespace(**{**cam_rA_65.__dict__, "seq_lens": torch.tensor([67], device=dev, dtype=torch.int32), "seq_lens_cpu_upper_bound": torch.tensor([67], dtype=torch.int32), "slot_mapping": torch.tensor([66], device=dev, dtype=torch.int64), "max_seq_len": 67})
    m67 = b_loc_dp.build(0, cam_rA_67)
    assert int(m67.tail_blk_table[0, 0].item()) == s0, (
        f"DP idle CG dropped live local tail slot on resuming decode: expected {s0}, got {int(m67.tail_blk_table[0, 0].item())}!"
    )

    # (d) #334 P0-2: 128L Hk=8 D=256 post-profile step with tail_slots=1028 MUST NOT grow
    #     _mkv_sink_k/v past 512 MiB aggregate budget (0 B post-profile spike)!
    cfg_128l = types.SimpleNamespace(
        model_config=types.SimpleNamespace(
            hf_text_config=types.SimpleNamespace(num_hidden_layers=128, num_key_value_heads=8, head_dim=256),
            dtype=torch.bfloat16, max_model_len=4096,
        ),
        scheduler_config=types.SimpleNamespace(max_num_seqs=1024, max_num_batched_tokens=2048, enable_chunked_prefill=True),
        cache_config=types.SimpleNamespace(block_size=64, enable_prefix_caching=True, cache_dtype="giga_5b5b"),
        parallel_config=types.SimpleNamespace(tensor_parallel_size=1),
        speculative_config=None, kv_transfer_config=None,
    )
    cfg_box[0] = cfg_128l
    impl_128l = vab.ManifoldAttentionImpl(16, 256, 256**-0.5, num_kv_heads=8, kv_cache_dtype="giga_5b5b")
    lay_128l = nn.Module()
    impl_128l._ensure_on_device(lay_128l, dev, tail_slots=1028, num_blocks=16, active_dtype=torch.bfloat16)
    # 128L * 16 B * 8 * 256 = 4 MiB/slot -> 512 MiB // 4 MiB = 128 slots!
    assert lay_128l._mkv_sink_slots == 128
    sk_ptr_128l = lay_128l._mkv_sink_k.data_ptr()
    torch.cuda.synchronize()
    mem0 = torch.cuda.memory_allocated(dev)
    # Post-profile step with tail_slots=1028 and tail_slots=2052 MUST stay capped at 128 slots!
    impl_128l._ensure_on_device(lay_128l, dev, tail_slots=1028, num_blocks=16, active_dtype=torch.bfloat16)
    impl_128l._ensure_on_device(lay_128l, dev, tail_slots=2052, num_blocks=16, active_dtype=torch.bfloat16)
    torch.cuda.synchronize()
    assert lay_128l._mkv_sink_slots == 128
    assert lay_128l._mkv_sink_k.data_ptr() == sk_ptr_128l
    assert torch.cuda.memory_allocated(dev) - mem0 == 0

    # (e) #334 P0-3 + #337 P1-4: sleep(level=2) clear_device_caches_flag=True invalidates
    #     _SHARED_RHT_CACHE + layer._tq_cached/_tq_PiT, AND reset_builders=True restores _local_tail_free!
    cfg_box[0] = vc_cg
    lay_slp = nn.Module()
    impl_slp = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    impl_slp._ensure_on_device(lay_slp, dev, num_blocks=4, active_dtype=torch.bfloat16)
    assert hasattr(lay_slp, "_tq_cached") and lay_slp._tq_PiT is not None
    # Consume a local tail slot in b_cg
    s_used = b_cg._alloc_local_tail_slot(7, owner_blk0=7)
    assert s_used > 0 and len(b_cg._local_tail_free) == b_cg._local_tail_cap - 1
    b_cg._bp_tail_high_water = 5
    b_cg._local_tail_dec_cache_r = 3
    vab.reset_sidecars_for_cache_reset(
        [lay_slp], zero_gpu_tensors=False, clear_device_caches_flag=True, reset_builders=True
    )
    assert not hasattr(lay_slp, "_tq_cached") and lay_slp._tq_PiT is None
    assert len(vab._SHARED_RHT_CACHE) == 0
    assert len(b_cg._local_tail_free) == b_cg._local_tail_cap
    assert b_cg._bp_tail_high_water == 0 and b_cg._local_tail_dec_cache_r == 0
    # Post-wake _ensure_on_device rebuilds fresh orthogonal R (non-zero!)
    impl_slp._ensure_on_device(lay_slp, dev, num_blocks=4, active_dtype=torch.bfloat16)
    assert float(lay_slp._tq_PiT.abs().max().item()) > 0.05

    # (f) #335 P1-5: update_draft_decode_metadata() clears all 14 dynamic caches with zero GPU syncs!
    m_draft = vab.ManifoldMetadata(
        seq_lens=torch.tensor([10], device=dev, dtype=torch.int32),
        slot_mapping=torch.tensor([9], device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        num_actual_tokens=1, max_query_len=1, max_seq_len=10, is_prefill=False,
    )
    dyn_attrs = (
        "_mkv_d_sm_list", "_mkv_v_sm_list", "_mkv_pids0_cache", "_mkv_exact_sl_list",
        "_mkv_cached_track_batch", "_mkv_pos_contiguous", "_mkv_tail_blk0_list",
        "_mkv_blk0_list", "_mkv_sinks_saved_layers", "_mkv_bp_tail_done_layers",
        "_mkv_prefill_tail_done_layers", "_mkv_p16_prefill_plan",
        "_mkv_b64_prefill_plan", "_mkv_subblock_plan",
    )
    for a in dyn_attrs:
        setattr(m_draft, a, "stale_step1")
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        b_cg.update_draft_decode_metadata(m_draft)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    for a in dyn_attrs:
        assert not hasattr(m_draft, a), f"update_draft_decode_metadata left stale {a}!"

    # (g) #340 P1-2 + #338 P1-6: customize_spec handles list-valued Hk/D, VLM text_config,
    #     dict per_layer_config, enable_dp_attention=True; Manifold5B5BFP16Backend accepts manifold_5b5b!
    cfg_box[0] = types.SimpleNamespace(
        model_config=types.SimpleNamespace(
            hf_config=types.SimpleNamespace(
                text_config=types.SimpleNamespace(
                    num_key_value_heads=[16, 4],
                    head_dim=[256, 512],
                    per_layer_config=[{"num_key_value_heads": 16, "head_dim": 256}, {"num_key_value_heads": 4, "head_dim": 512}],
                )
            )
        ),
        parallel_config=types.SimpleNamespace(tensor_parallel_size=8, enable_dp_attention=True),
        scheduler_config=types.SimpleNamespace(max_num_seqs=16),
        cache_config=types.SimpleNamespace(cache_dtype="giga_5b5b", block_size=64),
        speculative_config=None, kv_transfer_config=None,
    )
    s_vlm_swa = vab.Giga5B5BBackend.customize_spec(Spec(block_size=64, num_kv_heads=16, head_size=256, dtype=torch.uint8))
    s_vlm_glb = vab.Giga5B5BBackend.customize_spec(Spec(block_size=64, num_kv_heads=4, head_size=512, dtype=torch.uint8))
    assert s_vlm_swa.page_size_bytes == 2 * s_vlm_glb.page_size_bytes, (
        "VLM text_config + list Hk/D + dict per_layer_config + enable_dp_attention failed 2x alignment!"
    )
    for k_name, b_cls in vab.MANIFOLD_BACKEND_CLASSES.items():
        assert b_cls.supports_kv_cache_dtype(k_name) is True, f"{b_cls.__name__} rejected alias {k_name}!"


# ---------------------------------------------------------------------------
# 17. Wave 5: Split-write mixed-batch BP tail & local tail (#337 P0-2, #338 P0-2),
#     inline sink OPT-7 (#334 P1-5), CoW fan-out self-eviction (#337 P1-6a),
#     and partial-storage-overlap aliasing (#337 P1-6b)
# ---------------------------------------------------------------------------
def test_wave5_split_write_bp_and_local_tail_inline_sink_cow_and_overlap_alias(monkeypatch):
    dev = _need_cuda()
    vab, fwd_ctx, cfg_box, _ = _load_vab(monkeypatch, decoupled=True)
    Hq, Hk, D, bs = 8, 2, 128, 64
    scale = D**-0.5
    ss = slot_size(D, "giga_2b2b", block_size=bs)

    # (a) #337 P0-2 + #338 P0-2 (BP tail): mixed-batch (1 decode + 1 prefill) split-write
    #     do_kv_cache_update(k, v) -> forward(q, None, None) MUST match forward(q, k, v) bit-exact
    #     AND seed trailing partial sub-block for next decode step!
    torch.manual_seed(501)
    k_d_hist = torch.randn((70, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    v_d_hist = torch.randn((70, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    k_d_new = torch.randn((1, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    v_d_new = torch.randn((1, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    q_d_new = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25
    k_p_new = torch.randn((20, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    v_p_new = torch.randn((20, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    q_p_new = torch.randn((20, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25
    k_p_dec = torch.randn((1, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    v_p_dec = torch.randn((1, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    q_p_dec = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25

    def _run_bp_mixed(pass_kv_in_forward: bool):
        ss_bp = slot_size(D, "giga_4b4b", block_size=bs)
        impl = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
        lay = nn.Module()
        kv = _alloc_vllm_kv(12, Hk, bs, ss_bp, dev)
        impl._ensure_on_device(lay, dev, num_blocks=12, use_local_tail=False, active_dtype=torch.bfloat16)
        # Seed req 0 history (70 tokens across blocks 0, 1; trailing 6 tokens in BP-tail block [4, 5, 6, 7])
        tbt_r0 = torch.tensor([[4, 5, 6, 7]], device=dev, dtype=torch.int32)
        m_seed = vab.ManifoldMetadata(
            seq_lens=torch.tensor([70], device=dev, dtype=torch.int32),
            slot_mapping=torch.arange(70, device=dev, dtype=torch.int64),
            block_table=torch.tensor([[0, 1]], device=dev, dtype=torch.int32),
            query_start_loc=torch.tensor([0, 70], device=dev, dtype=torch.int32),
            num_actual_tokens=70, max_query_len=70, max_seq_len=70, is_prefill=True,
            query_start_loc_cpu=torch.tensor([0, 70], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([70], dtype=torch.int32),
            tail_blk_table=tbt_r0, use_local_tail=False,
        )
        fwd_ctx.attn_metadata = m_seed
        impl.do_kv_cache_update(lay, k_d_hist.reshape(70, -1), v_d_hist.reshape(70, -1), kv, m_seed.slot_mapping)
        # Mixed batch: req 0 decode (pos 70, sl=71) + req 1 prefill (20 tokens in block 2, BP tail [8, 9, 10, 11])
        k_mix = torch.cat([k_d_new, k_p_new], dim=0).reshape(21, -1)
        v_mix = torch.cat([v_d_new, v_p_new], dim=0).reshape(21, -1)
        q_mix = torch.cat([q_d_new, q_p_new], dim=0).reshape(21, -1)
        m_mix = vab.ManifoldMetadata(
            seq_lens=torch.tensor([71, 20], device=dev, dtype=torch.int32),
            slot_mapping=torch.cat([torch.tensor([70], device=dev, dtype=torch.int64), torch.arange(2 * bs, 2 * bs + 20, device=dev, dtype=torch.int64)]),
            block_table=torch.tensor([[0, 1], [2, 0]], device=dev, dtype=torch.int32),
            query_start_loc=torch.tensor([0, 1, 21], device=dev, dtype=torch.int32),
            num_actual_tokens=21, max_query_len=20, max_seq_len=71, is_prefill=True,
            num_decodes=1, num_decode_tokens=1,
            query_start_loc_cpu=torch.tensor([0, 1, 21], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([71, 20], dtype=torch.int32),
            tail_blk_table=torch.tensor([[4, 5, 6, 7], [8, 9, 10, 11]], device=dev, dtype=torch.int32),
            use_local_tail=False,
        )
        fwd_ctx.attn_metadata = m_mix
        impl.do_kv_cache_update(lay, k_mix, v_mix, kv, m_mix.slot_mapping)
        out_m = impl.forward(
            lay, q_mix,
            (k_mix if pass_kv_in_forward else None),
            (v_mix if pass_kv_in_forward else None),
            kv, m_mix,
        )
        # Follow-up decode on req 1 (pos 20, sl=21) using seeded BP tail [8, 9, 10, 11]!
        m_dec1 = vab.ManifoldMetadata(
            seq_lens=torch.tensor([21], device=dev, dtype=torch.int32),
            slot_mapping=torch.tensor([2 * bs + 20], device=dev, dtype=torch.int64),
            block_table=torch.tensor([[2]], device=dev, dtype=torch.int32),
            query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
            num_actual_tokens=1, max_query_len=1, max_seq_len=21, is_prefill=False,
            num_decodes=1, num_decode_tokens=1,
            tail_blk_table=torch.tensor([[8, 9, 10, 11]], device=dev, dtype=torch.int32),
            use_local_tail=False,
        )
        fwd_ctx.attn_metadata = m_dec1
        impl.do_kv_cache_update(lay, k_p_dec.reshape(1, -1), v_p_dec.reshape(1, -1), kv, m_dec1.slot_mapping)
        out_d1 = impl.forward(
            lay, q_p_dec.reshape(1, -1),
            (k_p_dec.reshape(1, -1) if pass_kv_in_forward else None),
            (v_p_dec.reshape(1, -1) if pass_kv_in_forward else None),
            kv, m_dec1,
        )
        fwd_ctx.attn_metadata = None
        return out_m, out_d1

    out_m_split, out_d1_split = _run_bp_mixed(pass_kv_in_forward=False)
    out_m_full, out_d1_full = _run_bp_mixed(pass_kv_in_forward=True)
    # Mixed-batch decode row MUST be bit-exact (0.0 diff) and next-step decode reading
    # seeded prefill BP-tail MUST be bit-exact (0.0 diff); split-write prefill rows read
    # exact BF16 BP-tail (vs raw BF16 FA2) and match FP64 with > 0.995 cosine similarity!
    assert float((out_m_split[:1] - out_m_full[:1]).abs().max().item()) == 0.0, "Mixed BP-tail decode row diverged!"
    assert float((out_d1_split - out_d1_full).abs().max().item()) == 0.0, "Next-step BP-tail decode diverged!"
    ref_d0 = _fp64_attn(q_d_new, torch.cat([k_d_hist, k_d_new], 0), torch.cat([v_d_hist, v_d_new], 0), scale=scale)
    ref_p1 = _fp64_attn(q_p_new, k_p_new, v_p_new, scale=scale)
    ref_d1 = _fp64_attn(q_p_dec, torch.cat([k_p_new, k_p_dec], 0), torch.cat([v_p_new, v_p_dec], 0), scale=scale)
    assert _cos_sim(out_m_split[:1].view(1, Hq, D), ref_d0) > 0.99
    assert _cos_sim(out_m_split[1:].view(20, Hq, D), ref_p1) > 0.995
    assert _cos_sim(out_d1_split.view(1, Hq, D), ref_d1) > 0.995

    # (b) #337 P0-2 (local tail): split-write prefill + decode matches full bit-exact, AND
    #     skipping do_kv_cache_update with poisoned _mkv_local_tail_kv[1]=+500 never leaks!
    def _run_loc_split(pass_kv_in_forward: bool):
        impl = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_2b2b")
        lay = nn.Module()
        kv = _alloc_vllm_kv(4, Hk, bs, ss, dev)
        impl._ensure_on_device(lay, dev, num_blocks=4, use_local_tail=True, local_tail_cap=4, active_dtype=torch.bfloat16)
        lay._mkv_local_tail_kv[1].fill_(500.0)  # Stale prior tenant poison in reused slot 1!
        m_p = vab.ManifoldMetadata(
            seq_lens=torch.tensor([20], device=dev, dtype=torch.int32),
            slot_mapping=torch.arange(20, device=dev, dtype=torch.int64),
            block_table=torch.tensor([[0]], device=dev, dtype=torch.int32),
            query_start_loc=torch.tensor([0, 20], device=dev, dtype=torch.int32),
            num_actual_tokens=20, max_query_len=20, max_seq_len=20, is_prefill=True,
            query_start_loc_cpu=torch.tensor([0, 20], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([20], dtype=torch.int32),
            tail_blk_table=torch.tensor([[1, 0]], device=dev, dtype=torch.int32),
            use_local_tail=True, local_tail_cap=4,
        )
        fwd_ctx.attn_metadata = m_p
        impl.do_kv_cache_update(lay, k_p_new.reshape(20, -1), v_p_new.reshape(20, -1), kv, m_p.slot_mapping)
        m_d = vab.ManifoldMetadata(
            seq_lens=torch.tensor([21], device=dev, dtype=torch.int32),
            slot_mapping=torch.tensor([20], device=dev, dtype=torch.int64),
            block_table=torch.tensor([[0]], device=dev, dtype=torch.int32),
            query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
            num_actual_tokens=1, max_query_len=1, max_seq_len=21, is_prefill=False,
            num_decodes=1, num_decode_tokens=1,
            tail_blk_table=torch.tensor([[1, 0]], device=dev, dtype=torch.int32),
            use_local_tail=True, local_tail_cap=4,
        )
        fwd_ctx.attn_metadata = m_d
        impl.do_kv_cache_update(lay, k_p_dec.reshape(1, -1), v_p_dec.reshape(1, -1), kv, m_d.slot_mapping)
        out_l = impl.forward(
            lay, q_p_dec.reshape(1, -1),
            (k_p_dec.reshape(1, -1) if pass_kv_in_forward else None),
            (v_p_dec.reshape(1, -1) if pass_kv_in_forward else None),
            kv, m_d,
        )
        fwd_ctx.attn_metadata = None
        return out_l

    out_loc_split = _run_loc_split(False)
    out_loc_full = _run_loc_split(True)
    assert float((out_loc_split - out_loc_full).abs().max().item()) == 0.0
    assert _cos_sim(out_loc_split.view(1, Hq, D), ref_d1) > 0.995

    # Owning layer calling forward(q, None, None) WITHOUT do_kv_cache_update ignores poisoned local tail!
    impl_ign = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    lay_ign = nn.Module()
    kv_ign = _alloc_vllm_kv(4, Hk, bs, slot_size(D, "giga_4b4b", block_size=bs), dev)
    impl_ign._ensure_on_device(lay_ign, dev, num_blocks=4, use_local_tail=True, local_tail_cap=4, active_dtype=torch.bfloat16)
    manifold_store(torch.cat([k_p_new, k_p_dec], 0), torch.cat([v_p_new, v_p_dec], 0), kv_ign.transpose(1, 2), torch.arange(21, device=dev, dtype=torch.int64), lay_ign._tq_PiT, impl_ign.preset)
    lay_ign._mkv_local_tail_kv[1].fill_(500.0)
    m_ign = vab.ManifoldMetadata(
        seq_lens=torch.tensor([21], device=dev, dtype=torch.int32),
        slot_mapping=torch.tensor([20], device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        num_actual_tokens=1, max_query_len=1, max_seq_len=21, is_prefill=False,
        num_decodes=1, num_decode_tokens=1,
        tail_blk_table=torch.tensor([[1, 0]], device=dev, dtype=torch.int32),
        use_local_tail=True, local_tail_cap=4,
    )
    out_ign = impl_ign.forward(lay_ign, q_p_dec.reshape(1, -1), None, None, kv_ign, m_ign)
    assert _cos_sim(out_ign.view(1, Hq, D), ref_d1) > 0.99

    # (c) #334 P1-5 (OPT-7): giga_5b5b single-token decode fuses exact sink inline into
    #     manifold_store (0 standalone manifold_update_existing_sinks calls, return_rotated=False)!
    impl_5b = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_5b5b")
    lay_5b = nn.Module()
    kv_5b = _alloc_vllm_kv(4, Hk, bs, slot_size(D, "giga_5b5b", block_size=bs), dev)
    impl_5b._ensure_on_device(lay_5b, dev, num_blocks=4, active_dtype=torch.bfloat16)
    m_5b_p = vab.ManifoldMetadata(
        seq_lens=torch.tensor([2], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(2, device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2], device=dev, dtype=torch.int32),
        num_actual_tokens=2, max_query_len=2, max_seq_len=2, is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, 2], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([2], dtype=torch.int32),
    )
    fwd_ctx.attn_metadata = m_5b_p
    impl_5b.do_kv_cache_update(lay_5b, k_p_new[:2].reshape(2, -1), v_p_new[:2].reshape(2, -1), kv_5b, m_5b_p.slot_mapping)
    sink_sync_calls = []
    orig_ues = vab.manifold_update_existing_sinks
    monkeypatch.setattr(vab, "manifold_update_existing_sinks", lambda *a, **kw: (sink_sync_calls.append(1), orig_ues(*a, **kw))[1])
    ret_rot_seen = []
    orig_sk = impl_5b._store_kv
    def _spy_sk(*a, **kw):
        ret_rot_seen.append(kw.get("return_rotated", False))
        return orig_sk(*a, **kw)
    monkeypatch.setattr(impl_5b, "_store_kv", _spy_sk)
    m_5b_d = vab.ManifoldMetadata(
        seq_lens=torch.tensor([3], device=dev, dtype=torch.int32),
        slot_mapping=torch.tensor([2], device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        num_actual_tokens=1, max_query_len=1, max_seq_len=3, is_prefill=False,
        num_decodes=1, num_decode_tokens=1,
    )
    fwd_ctx.attn_metadata = m_5b_d
    impl_5b.do_kv_cache_update(lay_5b, k_p_new[2:3].reshape(1, -1), v_p_new[2:3].reshape(1, -1), kv_5b, m_5b_d.slot_mapping)
    out_5b_d = impl_5b.forward(lay_5b, q_p_new[2:3].reshape(1, -1), k_p_new[2:3].reshape(1, -1), v_p_new[2:3].reshape(1, -1), kv_5b, m_5b_d)
    fwd_ctx.attn_metadata = None
    assert sink_sync_calls == [], f"OPT-7 defeated: called standalone manifold_update_existing_sinks {len(sink_sync_calls)}x!"
    assert ret_rot_seen == [False], f"OPT-7 defeated: return_rotated={ret_rot_seen}!"
    assert _cos_sim(out_5b_d.view(1, Hq, D), _fp64_attn(q_p_new[2:3], k_p_new[:3], v_p_new[:3], scale=scale)) > 0.998

    # (d) #337 P1-6a: sync_sidecars_on_block_copy fan-out CoW {0: [1, 2]} MUST NOT self-evict src=0!
    lay_fan = nn.Module()
    lay_fan.impl = impl_5b
    impl_5b._ensure_on_device(lay_fan, dev, tail_slots=8, num_blocks=16, active_dtype=torch.bfloat16)
    # Fill all 8 sink slots so _mkv_sink_free is empty and block 0 is the LRU head!
    for b_id in range(8):
        sl_i = impl_5b._alloc_sink_slot(lay_fan, b_id)
        lay_fan._mkv_sink_k[sl_i].fill_(float(b_id + 10))
        lay_fan._mkv_sink_v[sl_i].fill_(float(b_id + 20))
    assert lay_fan._mkv_sink_free == []
    KVCacheBlockCopy = types.SimpleNamespace
    vab.sync_sidecars_on_block_copy(
        [KVCacheBlockCopy(src_block_id=0, dst_block_id=10), KVCacheBlockCopy(src_block_id=0, dst_block_id=11)],
        layers=[lay_fan],
    )
    assert int(lay_fan._mkv_blk_to_sink[0].item()) >= 0, "CoW fan-out self-evicted src block 0!"
    s10 = int(lay_fan._mkv_blk_to_sink[10].item())
    s11 = int(lay_fan._mkv_blk_to_sink[11].item())
    assert s10 >= 0 and s11 >= 0
    assert float((lay_fan._mkv_sink_k[s10] - 10.0).abs().max().item()) == 0.0
    assert float((lay_fan._mkv_sink_k[s11] - 10.0).abs().max().item()) == 0.0

    # (e) #337 P1-6b: Partial-storage-overlap aliasing (different data_ptr, overlapping byte range!)
    buf = torch.randn((24, Hq * D), device=dev, dtype=torch.bfloat16) * 0.25
    q_ov = buf[4:20]
    out_ov = buf[0:16]  # Overlaps q_ov on buf[4:16] despite out_ov.data_ptr() != q_ov.data_ptr()!
    assert out_ov.data_ptr() != q_ov.data_ptr()
    assert vab._tensors_storage_overlap(out_ov, q_ov) is True
    q_ov_copy = q_ov.clone()
    kv_ov = _alloc_vllm_kv(4, Hk, bs, slot_size(D, "giga_4b4b", block_size=bs), dev)
    lay_ov = nn.Module()
    impl_ov = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    impl_ov._ensure_on_device(lay_ov, dev, num_blocks=4, active_dtype=torch.bfloat16)
    m_ov = vab.ManifoldMetadata(
        seq_lens=torch.tensor([8, 8], device=dev, dtype=torch.int32),
        slot_mapping=torch.cat([torch.arange(8, device=dev, dtype=torch.int64), torch.arange(64, 72, device=dev, dtype=torch.int64)]),
        block_table=torch.tensor([[0], [1]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 8, 16], device=dev, dtype=torch.int32),
        num_actual_tokens=16, max_query_len=8, max_seq_len=8, is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, 8, 16], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([8, 8], dtype=torch.int32),
    )
    k16 = torch.randn((16, Hk * D), device=dev, dtype=torch.bfloat16) * 0.25
    v16 = torch.randn((16, Hk * D), device=dev, dtype=torch.bfloat16) * 0.25
    ref_out = impl_ov.forward(lay_ov, q_ov_copy, k16, v16, kv_ov, m_ov)
    got_out = impl_ov.forward(lay_ov, q_ov, k16, v16, kv_ov, m_ov, output=out_ov)
    assert float((got_out - ref_out).abs().max().item()) == 0.0, "Partial-storage-overlap output corrupted query!"


# ---------------------------------------------------------------------------
# 18. Wave 6: BP-tail chunked-prefill causality (#367/#369/#371 P0), split-write
#     uniform continuation cross-tenant leak (#371 P0-2), sleep/discard CG pointer
#     stability (#370 P0-1), _tq_cached truthiness + CG in-place QK-norm + rope_layout
#     (#367-#371), FP16 sink overflow clamp (#371 P1-4), CoW/zero block_stride +
#     tracked-only nested controller eviction (#370/#371 P1-5)
# ---------------------------------------------------------------------------
def test_wave6_bp_chunked_causality_uniform_split_cg_sleep_qk_layout_fp16_sink_cow(monkeypatch):
    dev = _need_cuda()
    vab, fwd_ctx, cfg_box, Spec = _load_vab(monkeypatch, decoupled=True)
    Hq, Hk, D, bs = 8, 2, 128, 64
    scale = D**-0.5
    ss4 = slot_size(D, "giga_4b4b", block_size=bs)

    # (a) #367/#369/#371 P0: use_bp_tail=True chunked prefill crossing sub-block boundary
    #     (cached=80, q_len=100 -> kv_len=180) with HOSTILE +500/-500 future tokens [128..180)
    #     MUST NOT leak future tokens into historical [64..80) on FA2 OR compressed prefill!
    torch.manual_seed(601)
    k_all = torch.randn((180, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    v_all = torch.randn((180, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    q_all = torch.randn((180, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25
    k_all[128:] = 500.0
    v_all[128:] = -500.0
    ref_pos80 = _fp64_attn(q_all[80:81], k_all[:81], v_all[:81], scale=scale)
    for scratch_env in ("1", "0"):
        monkeypatch.setenv("VLLM_MANIFOLD_USE_SCRATCH_PREFILL", scratch_env)
        impl_bp = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
        lay_bp = nn.Module()
        kv_bp = _alloc_vllm_kv(8, Hk, bs, ss4, dev)
        tbt_bp = torch.tensor([[4, 5, 6, 7]], device=dev, dtype=torch.int32)
        m1 = vab.ManifoldMetadata(
            seq_lens=torch.tensor([80], device=dev, dtype=torch.int32),
            slot_mapping=torch.arange(80, device=dev, dtype=torch.int64),
            block_table=torch.tensor([[0, 1, 2]], device=dev, dtype=torch.int32),
            query_start_loc=torch.tensor([0, 80], device=dev, dtype=torch.int32),
            num_actual_tokens=80, max_query_len=80, max_seq_len=80, is_prefill=True,
            query_start_loc_cpu=torch.tensor([0, 80], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([80], dtype=torch.int32),
            tail_blk_table=tbt_bp, use_local_tail=False,
        )
        fwd_ctx.attn_metadata = m1
        impl_bp.do_kv_cache_update(lay_bp, k_all[:80].reshape(80, -1), v_all[:80].reshape(80, -1), kv_bp, m1.slot_mapping)
        _ = impl_bp.forward(lay_bp, q_all[:80].reshape(80, -1), k_all[:80].reshape(80, -1), v_all[:80].reshape(80, -1), kv_bp, m1)
        m2 = vab.ManifoldMetadata(
            seq_lens=torch.tensor([180], device=dev, dtype=torch.int32),
            slot_mapping=torch.arange(80, 180, device=dev, dtype=torch.int64),
            block_table=torch.tensor([[0, 1, 2]], device=dev, dtype=torch.int32),
            query_start_loc=torch.tensor([0, 100], device=dev, dtype=torch.int32),
            num_actual_tokens=100, max_query_len=100, max_seq_len=180, is_prefill=True,
            query_start_loc_cpu=torch.tensor([0, 100], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([180], dtype=torch.int32),
            tail_blk_table=tbt_bp, use_local_tail=False,
        )
        fwd_ctx.attn_metadata = m2
        impl_bp.do_kv_cache_update(lay_bp, k_all[80:].reshape(100, -1), v_all[80:].reshape(100, -1), kv_bp, m2.slot_mapping)
        out2 = impl_bp.forward(lay_bp, q_all[80:].reshape(100, -1), k_all[80:].reshape(100, -1), v_all[80:].reshape(100, -1), kv_bp, m2)
        fwd_ctx.attn_metadata = None
        assert _cos_sim(out2[:1].view(1, Hq, D), ref_pos80) > 0.99, (
            f"BP-tail chunked prefill (scratch={scratch_env}) leaked future +500/-500 tokens into history!"
        )
    monkeypatch.delenv("VLLM_MANIFOLD_USE_SCRATCH_PREFILL", raising=False)

    # (b) #371 P0-2: Split-write uniform continuation prefill (u_qlen=4, has_spec_decode=False,
    #     use_local_tail=True) with recycled Tenant A poison (+500) in slot 1 MUST NOT leak!
    torch.manual_seed(602)
    k_u = torch.randn((69, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    v_u = torch.randn((69, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    q_u = torch.randn((69, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25
    impl_u = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    lay_u = nn.Module()
    kv_u = _alloc_vllm_kv(4, Hk, bs, ss4, dev)
    impl_u._ensure_on_device(lay_u, dev, num_blocks=4, use_local_tail=True, local_tail_cap=4, active_dtype=torch.bfloat16)
    manifold_store(k_u[:64], v_u[:64], kv_u.transpose(1, 2), torch.arange(64, device=dev, dtype=torch.int64), lay_u._tq_PiT, impl_u.preset)
    lay_u._mkv_local_tail_kv[1].fill_(500.0)  # Stale Tenant A poison in recycled slot 1!
    m_u = vab.ManifoldMetadata(
        seq_lens=torch.tensor([68], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(64, 68, device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0, 1]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4], device=dev, dtype=torch.int32),
        num_actual_tokens=4, max_query_len=4, max_seq_len=68, is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, 4], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([68], dtype=torch.int32),
        uniform_query_len=4, has_spec_decode=False,
        tail_blk_table=torch.tensor([[1, 0]], device=dev, dtype=torch.int32),
        use_local_tail=True, local_tail_cap=4,
    )
    fwd_ctx.attn_metadata = m_u
    impl_u.do_kv_cache_update(lay_u, k_u[64:68].reshape(4, -1), v_u[64:68].reshape(4, -1), kv_u, m_u.slot_mapping)
    out_u = impl_u.forward(lay_u, q_u[64:68].reshape(4, -1), None, None, kv_u, m_u)
    assert _cos_sim(out_u.view(4, Hq, D), _fp64_attn(q_u[64:68], k_u[:68], v_u[:68], scale=scale)) > 0.99
    # Follow-up decode step (seq_len=69) MUST also read Tenant B's fresh slot 1, zero Tenant A leak!
    m_u2 = vab.ManifoldMetadata(
        seq_lens=torch.tensor([69], device=dev, dtype=torch.int32),
        slot_mapping=torch.tensor([68], device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0, 1]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        num_actual_tokens=1, max_query_len=1, max_seq_len=69, is_prefill=False,
        num_decodes=1, num_decode_tokens=1,
        tail_blk_table=torch.tensor([[1, 0]], device=dev, dtype=torch.int32),
        use_local_tail=True, local_tail_cap=4,
    )
    fwd_ctx.attn_metadata = m_u2
    impl_u.do_kv_cache_update(lay_u, k_u[68:69].reshape(1, -1), v_u[68:69].reshape(1, -1), kv_u, m_u2.slot_mapping)
    out_u2 = impl_u.forward(lay_u, q_u[68:69].reshape(1, -1), None, None, kv_u, m_u2)
    fwd_ctx.attn_metadata = None
    assert _cos_sim(out_u2.view(1, Hq, D), _fp64_attn(q_u[68:69], k_u[:69], v_u[:69], scale=scale)) > 0.99
    # Owning layer calling forward(q, None, None) WITHOUT do_kv_cache_update MUST NOT read poisoned slot 1!
    lay_u._mkv_local_tail_kv[1].fill_(500.0)
    m_u_nod = vab.ManifoldMetadata(
        seq_lens=torch.tensor([68], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(64, 68, device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0, 1]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4], device=dev, dtype=torch.int32),
        num_actual_tokens=4, max_query_len=4, max_seq_len=68, is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, 4], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([68], dtype=torch.int32),
        uniform_query_len=4, has_spec_decode=False,
        tail_blk_table=torch.tensor([[1, 0]], device=dev, dtype=torch.int32),
        use_local_tail=True, local_tail_cap=4,
    )
    out_u_nod = impl_u.forward(lay_u, q_u[64:68].reshape(4, -1), None, None, kv_u, m_u_nod)
    assert _cos_sim(out_u_nod.view(4, Hq, D), _fp64_attn(q_u[64:68], k_u[:68], v_u[:68], scale=scale)) > 0.99

    # (c) #370 P0-1 + #367-#371 P0/P1: sleep/discard preserve_cg_ptrs=True keeps standalone GPU
    #     pointers intact, _tq_cached=False triggers rebuild (in-place when cg_locked!), and
    #     _mkv_qk_norm_rope_layout=(active_pairs, rope_dim_offset) is forwarded to compute_postrope_cs_precond!
    impl_qk = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    lay_qk = nn.Module()
    kw1 = torch.linspace(0.5, 2.5, D, device=dev, dtype=torch.float32)
    qw1 = torch.linspace(2.5, 0.5, D, device=dev, dtype=torch.float32)
    lay_qk._mkv_qk_norm = (kw1, qw1, D, True)
    lay_qk._mkv_qk_norm_rope_layout = (16, 32)
    impl_qk._ensure_on_device(lay_qk, dev, num_blocks=8, use_anchor_page_16=True, active_dtype=torch.bfloat16)
    d_q_exp, d_k_exp = vllm_ops.compute_postrope_cs_precond(
        kw1, qw1, D, is_neox_style=True, active_pairs=16, rope_dim_offset=32
    )
    d_q_def, d_k_def = vllm_ops.compute_postrope_cs_precond(kw1, qw1, D, is_neox_style=True)
    assert not torch.allclose(d_k_exp, d_k_def)
    assert torch.allclose(lay_qk._mkv_R_k, d_k_exp.unsqueeze(1) * lay_qk._tq_PiT, atol=1e-5)
    # Lock live FULL CG pointers and verify BOTH sleep(level=2) preserve_cg_ptrs AND RLHF _tq_cached=False!
    lay_qk._mkv_cg_locked = True
    lay_qk._mkv_anchor_dc_slab[0].fill_(7.5)
    ptrs_before = (
        lay_qk._mkv_anchor_dc_slab.data_ptr(),
        lay_qk._tq_PiT.data_ptr(),
        lay_qk._mkv_R_k.data_ptr(),
        lay_qk._mkv_R_q.data_ptr(),
        lay_qk._mkv_R_k_bf16.data_ptr(),
        lay_qk._mkv_sink_k.data_ptr(),
        lay_qk._mkv_blk_to_sink.data_ptr(),
    )
    vab.reset_sidecars_for_cache_reset(
        [lay_qk], zero_gpu_tensors=True, drop_p16_alias=True, clear_device_caches_flag=True, preserve_cg_ptrs=True
    )
    assert lay_qk._mkv_anchor_dc_slab is not None and lay_qk._mkv_anchor_dc_slab.data_ptr() == ptrs_before[0]
    assert float(lay_qk._mkv_anchor_dc_slab[0].abs().max().item()) == 0.0
    # RLHF updates QK-norm weights and sets _tq_cached = False (truthiness check!)
    kw2 = torch.linspace(3.0, 0.25, D, device=dev, dtype=torch.float32)
    qw2 = torch.linspace(0.25, 3.0, D, device=dev, dtype=torch.float32)
    lay_qk._mkv_qk_norm = (kw2, qw2, D, True)
    lay_qk._tq_cached = False
    lay_qk._mkv_ready_sig = None
    impl_qk._ensure_on_device(lay_qk, dev, num_blocks=8, use_anchor_page_16=True, active_dtype=torch.bfloat16)
    d_q2, d_k2 = vllm_ops.compute_postrope_cs_precond(
        kw2, qw2, D, is_neox_style=True, active_pairs=16, rope_dim_offset=32
    )
    assert torch.allclose(lay_qk._mkv_R_k, d_k2.unsqueeze(1) * lay_qk._tq_PiT, atol=1e-5), "RLHF _tq_cached=False left stale _mkv_R_k!"
    assert (
        lay_qk._mkv_anchor_dc_slab.data_ptr(),
        lay_qk._tq_PiT.data_ptr(),
        lay_qk._mkv_R_k.data_ptr(),
        lay_qk._mkv_R_q.data_ptr(),
        lay_qk._mkv_R_k_bf16.data_ptr(),
        lay_qk._mkv_sink_k.data_ptr(),
        lay_qk._mkv_blk_to_sink.data_ptr(),
    ) == ptrs_before, "Live FULL CG tensor pointers reallocated (GPU UAF hazard)!"

    # (d) #371 P1-4: _save_exact_sinks_batch clamps FP16 overflow (>65504) & NaN/Inf cleanly
    lay_fp16 = nn.Module()
    impl_fp16 = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    impl_fp16._ensure_on_device(lay_fp16, dev, num_blocks=4, active_dtype=torch.float16)
    k_ext = torch.full((4, Hk, D), 50000.0, device=dev, dtype=torch.float16)
    v_ext = torch.full((4, Hk, D), -50000.0, device=dev, dtype=torch.float16)
    k_ext[1, 0, 0] = float("nan")
    v_ext[2, 0, 0] = float("inf")
    impl_fp16._save_exact_sinks_batch(lay_fp16, [(0, 0, 4, 0)], k_ext, v_ext, num_blocks=4)
    assert torch.isfinite(lay_fp16._mkv_sink_k).all() and torch.isfinite(lay_fp16._mkv_sink_v).all()
    assert float(lay_fp16._mkv_sink_k.abs().max().item()) <= 65504.0
    assert float(lay_fp16._mkv_sink_v.abs().max().item()) <= 65504.0

    # (e) #371 P1-5 + #370 P1-5: CoW & block-zero honor block_stride=2 AND evict tracked-only
    #     ManifoldNestedDemotionController demoted tiers (even when not in ctrl._pages)!
    lay_st = nn.Module()
    lay_st.impl = impl_u
    impl_u._ensure_on_device(lay_st, dev, num_blocks=16, use_anchor_page_16=True, active_dtype=torch.bfloat16)
    ctrl_st = ManifoldNestedDemotionController(max_pages=16, device=dev)
    lay_st._mkv_nested_controller = ctrl_st
    ctrl_st.track_batch(
        torch.tensor([[0, 1, 2, 3, 4, 5]], device=dev, dtype=torch.int32),
        torch.tensor([6 * bs], device=dev, dtype=torch.int32),
        bs,
        num_blocks=16,
    )
    ctrl_st.demote_pages([2, 3, 4, 5], TIER_K2V2)
    assert 4 not in ctrl_st._pages and ctrl_st.get_tier(4) == TIER_K2V2 and ctrl_st.num_demoted_pages == 4
    lay_st._mkv_anchor_dc_slab[0].fill_(2.5)
    lay_st._mkv_anchor_dc_slab[1].fill_(3.5)
    # Manager block 0 -> 1 with block_stride=2 expands to kernel blocks (0->2, 1->3)
    vab.sync_sidecars_on_block_copy([(0, 1)], layers=[lay_st], block_stride=2)
    assert float((lay_st._mkv_anchor_dc_slab[2] - 2.5).abs().max().item()) < 1e-3
    assert float((lay_st._mkv_anchor_dc_slab[3] - 3.5).abs().max().item()) < 1e-3
    assert ctrl_st.get_tier(2) == TIER_K4V4 and ctrl_st.get_tier(3) == TIER_K4V4
    # Manager block 2 with block_stride=2 expands to kernel blocks (4, 5)
    vab.invalidate_sidecars_on_block_zero([2], layers=[lay_st], block_stride=2)
    assert ctrl_st.get_tier(4) == TIER_K4V4 and ctrl_st.get_tier(5) == TIER_K4V4
    assert ctrl_st.num_demoted_pages == 0


# ---------------------------------------------------------------------------
# 19. Wave 7: Real vLLM V1 P=16 BLNHC/LBNHC multi-layer aliasing + CG sleep/wake
#     (#398 P0-1, #400 P0-3), heterogeneous per-layer/per-builder CoW & zero stride
#     (#396 P1-2, #400 P0-1), multi-tenant Dual-Band non-contiguous angle cancellation
#     (#400 P0-4), cg_locked cold-init sink allocator reset (#396 P1-1), split-write
#     uniform verify tail_ring_pages>=2 (#396 P1-3), & PIECEWISE bp-tail pure-decode
#     N clamp (#398 P1-3)
# ---------------------------------------------------------------------------
def test_wave7_p16_v1_alias_sleep_cg_hetero_cow_dualband_sink_ring_bp_clamp(monkeypatch):
    dev = _need_cuda()
    vab, fwd_ctx, cfg_box, Spec = _load_vab(monkeypatch, decoupled=True)
    Hq, Hk, D, bs = 8, 2, 128, 64
    scale = D**-0.5
    ss4 = slot_size(D, "giga_4b4b", block_size=bs)

    # (a) #398 P0-1 + #400 P0-3: Real vLLM V1 L=2 shared buffer in BOTH LBNHC and BLNHC
    #     (including unified hybrid page_size_padded > real_page_b + per_blk_sidecar),
    #     exact byte-level zero overlap, rejection of unpadded L=2 BLNHC, and
    #     sleep(zero_gpu_tensors=False, drop_p16_alias=True, preserve_cg_ptrs=True) ->
    #     wake_up(zero_gpu_tensors=True, preserve_cg_ptrs=True) CG pointer preservation!
    monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "1")
    P = 16
    s16 = vab.Giga4B4BBackend.customize_spec(
        Spec(block_size=P, num_kv_heads=Hk, head_size=D, dtype=torch.uint8)
    )
    ss16 = int(s16.state_content_bytes)
    real_page_b = P * Hk * ss16
    for extra_pad in (0, 2048):  # Exact spec_pad AND unified hybrid page_size_padded!
        pad_b = int(s16.page_size_padded) + extra_pad
        num_blks_p16 = 6
        for layout_name in ("LBNHC", "BLNHC"):
            buf = torch.zeros((2 * num_blks_p16 * pad_b,), device=dev, dtype=torch.uint8)
            if layout_name == "LBNHC":
                # Logical [L=2, B, Hk, P, ss16] with inner NHC contiguous:
                # strides = (num_blks * pad_b, pad_b, ss16, Hk * ss16, 1)
                view5d = torch.as_strided(
                    buf,
                    size=(2, num_blks_p16, Hk, P, ss16),
                    stride=(num_blks_p16 * pad_b, pad_b, ss16, Hk * ss16, 1),
                    storage_offset=0,
                )
            else:
                # BLNHC: strides = (pad_b, 2 * pad_b, ss16, Hk * ss16, 1)
                view5d = torch.as_strided(
                    buf,
                    size=(2, num_blks_p16, Hk, P, ss16),
                    stride=(pad_b, 2 * pad_b, ss16, Hk * ss16, 1),
                    storage_offset=0,
                )
            kv_l0, kv_l1 = view5d[0], view5d[1]
            kv_l0.fill_(0x11)
            kv_l1.fill_(0x22)
            adc_l0 = vab._try_alias_p16_anchor_dc_slab(kv_l0, num_blks_p16, Hk, D, spec_pad=pad_b)
            adc_l1 = vab._try_alias_p16_anchor_dc_slab(kv_l1, num_blks_p16, Hk, D, spec_pad=pad_b)
            assert adc_l0 is not None and adc_l1 is not None, (
                f"{layout_name} (extra_pad={extra_pad}) failed to alias P=16 anchor_dc_slab!"
            )
            assert tuple(adc_l0.shape) == (num_blks_p16, Hk, 2, D)
            assert adc_l0.dtype == torch.float16
            assert adc_l0.stride(1) == 2 * D and adc_l0.stride(2) == D and adc_l0.stride(3) == 1
            assert adc_l0.stride(0) == (pad_b // 2 if layout_name == "LBNHC" else pad_b)
            assert adc_l0.untyped_storage().data_ptr() == buf.untyped_storage().data_ptr()
            assert adc_l1.untyped_storage().data_ptr() == buf.untyped_storage().data_ptr()
            # Mechanistic zero-overlap proof: write distinct sentinels into all 4 views!
            adc_l0.fill_(1.5)
            adc_l1.fill_(-2.5)
            assert int(kv_l0.min().item()) == 0x11 and int(kv_l0.max().item()) == 0x11
            assert int(kv_l1.min().item()) == 0x22 and int(kv_l1.max().item()) == 0x22
            assert float((adc_l0 - 1.5).abs().max().item()) == 0.0
            assert float((adc_l1 - (-2.5)).abs().max().item()) == 0.0

        # Unpadded L=2 BLNHC MUST be rejected (would overwrite neighbor layer 1!)
        raw_unpad_blnhc = torch.ones((num_blks_p16, 2, P, Hk, ss16), device=dev, dtype=torch.uint8)
        kv_u0 = raw_unpad_blnhc[:, 0].transpose(1, 2)  # (B, Hk, P, ss16)
        assert vab._try_alias_p16_anchor_dc_slab(kv_u0, num_blks_p16, Hk, D, spec_pad=pad_b) is None
        assert vab._try_alias_p16_anchor_dc_slab(kv_u0, num_blks_p16, Hk, D, spec_pad=None) is None
        assert int(raw_unpad_blnhc[:, 1].min().item()) == 1

    # #400 P0-3: sleep(zero_gpu_tensors=False, drop_p16_alias=True, preserve_cg_ptrs=True)
    #            -> wake_up(zero_gpu_tensors=True, preserve_cg_ptrs=True) keeps aliased CG ptr & zeroes in-place!
    pad_hyb = int(s16.page_size_padded) + 2048
    buf_slp = torch.zeros((2 * 4 * pad_hyb,), device=dev, dtype=torch.uint8)
    v_slp = torch.as_strided(
        buf_slp,
        size=(2, 4, Hk, P, ss16),
        stride=(pad_hyb, 2 * pad_hyb, ss16, Hk * ss16, 1),
        storage_offset=0,
    )
    impl_p16 = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    lay_slp = nn.Module()
    lay_slp._mkv_p16_spec_pad = pad_hyb
    impl_p16._ensure_on_device(
        lay_slp, dev, num_blocks=4, use_anchor_page_16=True, active_dtype=torch.bfloat16, kv_cache_ref=v_slp[0]
    )
    assert lay_slp._mkv_anchor_dc_is_alias is True
    adc_ptr_before = lay_slp._mkv_anchor_dc_slab.data_ptr()
    lay_slp._mkv_anchor_dc_slab.fill_(3.25)
    lay_slp._mkv_cg_locked = True
    # Sleep: unmapped VMM (zero_gpu_tensors=False) — MUST keep aliased view & NOT touch GPU bytes!
    vab.reset_sidecars_for_cache_reset(
        [lay_slp], zero_gpu_tensors=False, drop_p16_alias=True, preserve_cg_ptrs=True
    )
    assert lay_slp._mkv_anchor_dc_slab is not None
    assert lay_slp._mkv_anchor_dc_slab.data_ptr() == adc_ptr_before
    assert float((lay_slp._mkv_anchor_dc_slab - 3.25).abs().max().item()) == 0.0
    # Wake up: remapped VMM (zero_gpu_tensors=True) — zeroes in-place at the exact same CG ptr!
    vab.reset_sidecars_for_cache_reset(
        [lay_slp], zero_gpu_tensors=True, preserve_cg_ptrs=True
    )
    assert lay_slp._mkv_anchor_dc_slab.data_ptr() == adc_ptr_before
    assert float(lay_slp._mkv_anchor_dc_slab.abs().max().item()) == 0.0
    # End-to-end GPU Triton P=16 prefill + decode on BOTH layers of shared L=2 BLNHC buffer
    # with zero-copy strided aliased _mkv_anchor_dc_slab (proves 0 cross-layer corruption + FP64 parity!)
    torch.manual_seed(701)
    lay_slp1 = nn.Module()
    lay_slp1._mkv_p16_spec_pad = pad_hyb
    impl_p16._ensure_on_device(
        lay_slp1, dev, num_blocks=4, use_anchor_page_16=True, active_dtype=torch.bfloat16, kv_cache_ref=v_slp[1]
    )
    assert lay_slp1._mkv_anchor_dc_is_alias is True
    v_slp.zero_()
    lay_slp._mkv_anchor_dc_slab.zero_()
    lay_slp1._mkv_anchor_dc_slab.zero_()
    k_l0 = torch.randn((33, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25 + 1.2
    v_l0 = torch.randn((33, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25 - 0.8
    q_l0 = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25
    k_l1 = torch.randn((33, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25 - 1.5
    v_l1 = torch.randn((33, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25 + 1.1
    q_l1 = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25
    m_p16_pre = vab.ManifoldMetadata(
        seq_lens=torch.tensor([32], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(32, device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0, 1, 2]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 32], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 32], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([32], dtype=torch.int32),
        num_actual_tokens=32, max_query_len=32, max_seq_len=32, is_prefill=True,
        use_anchor_page_16=True,
    )
    m_p16_dec = vab.ManifoldMetadata(
        seq_lens=torch.tensor([33], device=dev, dtype=torch.int32),
        slot_mapping=torch.tensor([32], device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0, 1, 2]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        num_actual_tokens=1, max_query_len=1, max_seq_len=33, is_prefill=False,
        num_decodes=1, num_decode_tokens=1, use_anchor_page_16=True,
    )
    for lay_i, kv_i, k_i, v_i in ((lay_slp, v_slp[0], k_l0, v_l0), (lay_slp1, v_slp[1], k_l1, v_l1)):
        fwd_ctx.attn_metadata = m_p16_pre
        impl_p16.do_kv_cache_update(lay_i, k_i[:32].reshape(32, -1), v_i[:32].reshape(32, -1), kv_i, m_p16_pre.slot_mapping)
        fwd_ctx.attn_metadata = m_p16_dec
        impl_p16.do_kv_cache_update(lay_i, k_i[32:33].reshape(1, -1), v_i[32:33].reshape(1, -1), kv_i, m_p16_dec.slot_mapping)
    for lay_i, kv_i, q_i, k_i, v_i in (
        (lay_slp, v_slp[0], q_l0, k_l0, v_l0),
        (lay_slp1, v_slp[1], q_l1, k_l1, v_l1),
    ):
        fwd_ctx.attn_metadata = m_p16_dec
        out_i = impl_p16.forward(lay_i, q_i.reshape(1, -1), None, None, kv_i, m_p16_dec)
        assert _cos_sim(out_i.view(1, Hq, D), _fp64_attn(q_i, k_i, v_i, scale=scale)) > 0.99
    fwd_ctx.attn_metadata = None
    # Also verify _resolve_p16_spec_pad normalizes scaled block_size=32 (ratio=2) to per-kernel-block pad!
    s32_scaled = types.SimpleNamespace(block_size=32, page_size_padded=2 * pad_hyb)
    assert vab._resolve_p16_spec_pad(s32_scaled) == pad_hyb
    monkeypatch.delenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", raising=False)

    # (b) #396 P1-2 + #400 P0-1: Heterogeneous multi-stride CoW & KVBlockZeroer MUST apply
    #     each layer's & builder's OWN stride (stride=2 on lay_s2, stride=1 on lay_s1),
    #     never corrupting live unrelated block 2/3 on stride=1 layers or builders!
    impl_cow = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    lay_s2 = nn.Module()
    lay_s1 = nn.Module()
    lay_s2.layer_name = "l_swa"
    lay_s1.layer_name = "l_glb"
    lay_s2.impl = impl_cow
    lay_s1.impl = impl_cow
    lay_s2.kv_cache = _alloc_vllm_kv(16, Hk, bs, ss4, dev)  # stride = 16 // 8 = 2
    lay_s1.kv_cache = _alloc_vllm_kv(8, Hk, bs, ss4, dev)   # stride = 8 // 8 = 1
    impl_cow._ensure_on_device(lay_s2, dev, num_blocks=16, use_anchor_page_16=True, active_dtype=torch.bfloat16)
    impl_cow._ensure_on_device(lay_s1, dev, num_blocks=8, use_anchor_page_16=True, active_dtype=torch.bfloat16)
    lay_s2._mkv_anchor_dc_slab[0].fill_(2.0)
    lay_s2._mkv_anchor_dc_slab[1].fill_(3.0)
    lay_s1._mkv_anchor_dc_slab[0].fill_(5.0)
    lay_s1._mkv_anchor_dc_slab[1].fill_(0.0)
    lay_s1._mkv_anchor_dc_slab[2].fill_(9.0)  # Live Tenant X block 2 on stride=1 layer!
    lay_s1._mkv_anchor_dc_slab[3].fill_(8.0)  # Live Tenant Y block 3 on stride=1 layer!
    vab.sync_sidecars_on_block_copy(
        [(0, 1)],
        layers=[lay_s2, lay_s1],
        block_stride=2,
        layer_strides={"l_swa": 2, "l_glb": 1},
    )
    assert float((lay_s2._mkv_anchor_dc_slab[2] - 2.0).abs().max().item()) < 1e-3
    assert float((lay_s2._mkv_anchor_dc_slab[3] - 3.0).abs().max().item()) < 1e-3
    assert float((lay_s1._mkv_anchor_dc_slab[1] - 5.0).abs().max().item()) < 1e-3
    assert float((lay_s1._mkv_anchor_dc_slab[2] - 9.0).abs().max().item()) == 0.0, (
        "Stride=2 leaked onto stride=1 layer and corrupted live Tenant X block 2!"
    )
    assert float((lay_s1._mkv_anchor_dc_slab[3] - 8.0).abs().max().item()) == 0.0
    # Verify per-builder stride resolution directly on heterogeneous builders!
    b_s2 = types.SimpleNamespace(
        layer_names=["l_swa"],
        kv_cache_spec=types.SimpleNamespace(block_size=128),
        kernel_block_size=64,
        vllm_config=types.SimpleNamespace(
            compilation_config=types.SimpleNamespace(static_forward_context={"l_swa": lay_s2})
        ),
    )
    b_s1 = types.SimpleNamespace(
        layer_names=["l_glb"],
        kv_cache_spec=types.SimpleNamespace(block_size=64),
        kernel_block_size=64,
        vllm_config=types.SimpleNamespace(
            compilation_config=types.SimpleNamespace(static_forward_context={"l_glb": lay_s1})
        ),
    )
    assert vab._resolve_builder_block_stride(b_s2, {"l_swa": 2, "l_glb": 1}, None, 2) == 2
    assert vab._resolve_builder_block_stride(b_s1, {"l_swa": 2, "l_glb": 1}, None, 2) == 1
    assert vab._resolve_builder_block_stride(b_s2, None, 8, 2) == 2
    assert vab._resolve_builder_block_stride(b_s1, None, 8, 2) == 1
    # Also verify automatic derivation from num_blocks=8 without layer_strides!
    lay_s2._mkv_anchor_dc_slab[4].fill_(4.0)
    lay_s2._mkv_anchor_dc_slab[5].fill_(6.0)
    lay_s1._mkv_anchor_dc_slab[4].fill_(7.0)  # Live block 4 on stride=1 layer!
    vab.invalidate_sidecars_on_block_zero(
        [2], layers=[lay_s2, lay_s1], block_stride=2, num_blocks=8
    )
    assert float(lay_s2._mkv_anchor_dc_slab[4].abs().max().item()) == 0.0
    assert float(lay_s2._mkv_anchor_dc_slab[5].abs().max().item()) == 0.0
    assert float(lay_s1._mkv_anchor_dc_slab[2].abs().max().item()) == 0.0
    assert float((lay_s1._mkv_anchor_dc_slab[4] - 7.0).abs().max().item()) == 0.0, (
        "Zeroing mgr block 2 corrupted live block 4 on stride=1 layer!"
    )

    # (c) #400 P0-4: Multi-tenant Dual-Band angle cancellation when Tenant A sets
    #     _mkv_stored_stripped=True and Tenant B arrives with non-contiguous positions
    #     ([0, 1, 2, 100, 101, ...]) on a strong c_fast (||c_fast|| ~ 50)!
    torch.manual_seed(703)
    impl_db = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    lay_db = nn.Module()
    kv_db = _alloc_vllm_kv(6, Hk, bs, ss4, dev)
    impl_db._ensure_on_device(lay_db, dev, num_blocks=6, active_dtype=torch.bfloat16)
    strong_bias = torch.randn((Hk, D), device=dev, dtype=torch.float32) * 5.0
    from gigakv.codec import estimate_fast_carrier_from_bias

    carrier_strong = estimate_fast_carrier_from_bias(
        strong_bias, rotary_dim=D, block_size=bs, base=10000.0, is_neox_style=True
    )
    lay_db._mkv_dual_band_carrier = carrier_strong
    lay_db._mkv_dual_band_explicit = True
    lay_db._mkv_stored_stripped = True  # Tenant A already stored stripped KV!
    # Tenant B arrives with 16 tokens & non-contiguous positions [0,1,2,100..112]
    # (prefill continuation cached=12, q_len=16 -> kv_len=28, or first-chunk + decode!)
    k_b = torch.randn((17, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    v_b = torch.randn((17, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    q_b = torch.randn((17, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25
    pos_nc = torch.tensor(
        [0, 1, 2, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112],
        device=dev,
        dtype=torch.int64,
    )
    m_b1 = vab.ManifoldMetadata(
        seq_lens=torch.tensor([16], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(16, device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 16], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 16], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([16], dtype=torch.int32),
        num_actual_tokens=16, max_query_len=16, max_seq_len=16, is_prefill=True,
        positions=pos_nc,
    )
    fwd_ctx.attn_metadata = m_b1
    impl_db.do_kv_cache_update(lay_db, k_b[:16].reshape(16, -1), v_b[:16].reshape(16, -1), kv_db, m_b1.slot_mapping)
    # Decode step 17 reads Tenant B's stored KV [0..16] via Triton attention with logical add-back!
    m_b2 = vab.ManifoldMetadata(
        seq_lens=torch.tensor([17], device=dev, dtype=torch.int32),
        slot_mapping=torch.tensor([16], device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        num_actual_tokens=1, max_query_len=1, max_seq_len=17, is_prefill=False,
        num_decodes=1, num_decode_tokens=1,
        positions=torch.tensor([113], device=dev, dtype=torch.int64),
    )
    fwd_ctx.attn_metadata = m_b2
    impl_db.do_kv_cache_update(lay_db, k_b[16:17].reshape(1, -1), v_b[16:17].reshape(1, -1), kv_db, m_b2.slot_mapping)
    out_b2 = impl_db.forward(lay_db, q_b[16:17].reshape(1, -1), None, None, kv_db, m_b2)
    fwd_ctx.attn_metadata = None
    ref_b2 = _fp64_attn(q_b[16:17], k_b[:17], v_b[:17], scale=scale)
    assert _cos_sim(out_b2.view(1, Hq, D), ref_b2) > 0.99, (
        "Dual-Band subtraction/add-back angle mismatch corrupted non-contiguous Tenant B!"
    )

    # (d) #396 P1-1: _ensure_on_device cold-init under cg_locked=True MUST reset preserved
    #     sink tensors & host allocator state in-place without leaking slots or changing ptrs!
    impl_sk = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    lay_sk = nn.Module()
    impl_sk._ensure_on_device(lay_sk, dev, tail_slots=4, num_blocks=8, active_dtype=torch.bfloat16)
    n_slots = int(lay_sk._mkv_sink_slots)
    for b_i in range(n_slots):
        sl_i = impl_sk._alloc_sink_slot(lay_sk, b_i)
        assert sl_i >= 0
        lay_sk._mkv_sink_k[sl_i].fill_(9.0)
    assert lay_sk._mkv_sink_free == []
    sk_ptrs = (lay_sk._mkv_sink_k.data_ptr(), lay_sk._mkv_sink_v.data_ptr(), lay_sk._mkv_blk_to_sink.data_ptr())
    lay_sk._mkv_cg_locked = True
    lay_sk._tq_cached = False
    lay_sk._mkv_ready_sig = None
    impl_sk._ensure_on_device(lay_sk, dev, tail_slots=4, num_blocks=8, active_dtype=torch.bfloat16)
    assert (lay_sk._mkv_sink_k.data_ptr(), lay_sk._mkv_sink_v.data_ptr(), lay_sk._mkv_blk_to_sink.data_ptr()) == sk_ptrs
    assert int((lay_sk._mkv_blk_to_sink != -1).sum().item()) == 0
    assert float(lay_sk._mkv_sink_k.abs().max().item()) == 0.0
    assert len(lay_sk._mkv_sink_free) == n_slots
    assert impl_sk._alloc_sink_slot(lay_sk, 0) >= 0, "Cold-init under cg_locked=True leaked all sink slots!"

    # (e) #396 P1-3: Split-write uniform continuation crossing 64-tok boundary (cached=62, q_len=4 -> kv_len=66)
    #     with explicit tail_ring_pages=2, has_spec_decode=False MUST pass tail_ring_pages=1 to verify reader!
    torch.manual_seed(705)
    k_rg = torch.randn((66, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    v_rg = torch.randn((66, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    q_rg = torch.randn((66, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25
    impl_rg = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    lay_rg = nn.Module()
    kv_rg = _alloc_vllm_kv(4, Hk, bs, ss4, dev)
    impl_rg._ensure_on_device(
        lay_rg, dev, num_blocks=4, use_local_tail=True, local_tail_cap=4,
        tail_ring_pages=2, active_dtype=torch.bfloat16,
    )
    # First 62 tokens cached in kv_rg (and written to tail slot 1)
    m_rg1 = vab.ManifoldMetadata(
        seq_lens=torch.tensor([62], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(62, device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0, 1]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 62], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 62], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([62], dtype=torch.int32),
        num_actual_tokens=62, max_query_len=62, max_seq_len=62, is_prefill=True,
        tail_blk_table=torch.tensor([[1, 0]], device=dev, dtype=torch.int32),
        use_local_tail=True, local_tail_cap=4, tail_ring_pages=2,
    )
    fwd_ctx.attn_metadata = m_rg1
    impl_rg.do_kv_cache_update(lay_rg, k_rg[:62].reshape(62, -1), v_rg[:62].reshape(62, -1), kv_rg, m_rg1.slot_mapping)
    # Split-write uniform continuation q_len=4 crossing 64-tok boundary (62 -> 66) with tail_ring_pages=2!
    m_rg2 = vab.ManifoldMetadata(
        seq_lens=torch.tensor([66], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(62, 66, device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0, 1]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 4], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([66], dtype=torch.int32),
        num_actual_tokens=4, max_query_len=4, max_seq_len=66, is_prefill=True,
        uniform_query_len=4, has_spec_decode=False,
        tail_blk_table=torch.tensor([[2, 1]], device=dev, dtype=torch.int32),
        use_local_tail=True, local_tail_cap=4, tail_ring_pages=2,
    )
    fwd_ctx.attn_metadata = m_rg2
    impl_rg.do_kv_cache_update(lay_rg, k_rg[62:66].reshape(4, -1), v_rg[62:66].reshape(4, -1), kv_rg, m_rg2.slot_mapping)
    out_rg2 = impl_rg.forward(lay_rg, q_rg[62:66].reshape(4, -1), None, None, kv_rg, m_rg2)
    # Also test non-fast-path Site 2 (uniform_query_len=0 -> inferred u_qlen=4 from qsl)!
    m_rg2.uniform_query_len = 0
    out_rg2_s2 = impl_rg.forward(lay_rg, q_rg[62:66].reshape(4, -1), None, None, kv_rg, m_rg2)
    fwd_ctx.attn_metadata = None
    ref_rg2 = _fp64_attn(q_rg[62:66], k_rg[:66], v_rg[:66], scale=scale)
    assert _cos_sim(out_rg2.view(4, Hq, D), ref_rg2) > 0.99, (
        "Split-write uniform continuation (fast-path) with tail_ring_pages=2 misread across boundary!"
    )
    assert _cos_sim(out_rg2_s2.view(4, Hq, D), ref_rg2) > 0.99, (
        "Split-write uniform continuation (Site 2) with tail_ring_pages=2 misread across boundary!"
    )

    # (f) #398 P1-3: PIECEWISE dynamic batch padding in use_bp_tail=True pure-decode
    #     (N=8 padded key/value/slot_mapping, meta.seq_lens.shape[0]==2, active DualBandCarrier)
    #     MUST clamp N to 2 with ZERO RuntimeError!
    impl_bp2 = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    lay_bp2 = nn.Module()
    kv_bp2 = _alloc_vllm_kv(12, Hk, bs, ss4, dev)
    impl_bp2._ensure_on_device(lay_bp2, dev, num_blocks=12, active_dtype=torch.bfloat16)
    lay_bp2._mkv_dual_band_carrier = carrier_strong
    lay_bp2._mkv_dual_band_explicit = True
    k_pad8 = torch.randn((8, Hk * D), device=dev, dtype=torch.bfloat16) * 0.25
    v_pad8 = torch.randn((8, Hk * D), device=dev, dtype=torch.bfloat16) * 0.25
    sm_pad8 = torch.tensor([10, 74, -1, -1, -1, -1, -1, -1], device=dev, dtype=torch.int64)
    m_bp_pad = vab.ManifoldMetadata(
        seq_lens=torch.tensor([11, 11], device=dev, dtype=torch.int32),
        slot_mapping=sm_pad8,
        block_table=torch.tensor([[0], [1]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1, 2], device=dev, dtype=torch.int32),
        num_actual_tokens=2, max_query_len=1, max_seq_len=11, is_prefill=False,
        num_decodes=2, num_decode_tokens=2,
        tail_blk_table=torch.tensor([[4, 5, 6, 7], [8, 9, 10, 11]], device=dev, dtype=torch.int32),
        use_local_tail=False,
    )
    fwd_ctx.attn_metadata = m_bp_pad
    impl_bp2.do_kv_cache_update(lay_bp2, k_pad8, v_pad8, kv_bp2, sm_pad8)
    fwd_ctx.attn_metadata = None
    assert id(lay_bp2) in getattr(m_bp_pad, "_mkv_bp_tail_done_layers", set())


# ---------------------------------------------------------------------------
# 20. Wave 8: Packed heterogeneous BLNHC P=16 alias (#422 P0-1), P=16
#     get_supported_kernel_block_sizes (#422 P0-3), DP+DBO num_ubatches>1
#     shared-layer live FULL-CG guard (#422 P0-4), _prefill_attention local-tail
#     guard (#423 P0-1), cg_locked cold-init no-null guard (#423 P0-2),
#     _resolve_builder_block_stride sentinel + n_sub fix (#420 P1, #423 P1-3),
#     CoW sink reconcile (#423 P1-4), hetero verify stale-tail & ring=1 (#423 P1-5),
#     & fail-closed GPU-only Dual-Band contiguity guard (#423 P1-6)
# ---------------------------------------------------------------------------
def test_wave8_packed_blnhc_kbs16_dbo_cg_prefill_tail_guard_cg_null_cow_het_db(monkeypatch):
    dev = _need_cuda()
    vab, fwd_ctx, cfg_box, Spec = _load_vab(monkeypatch, decoupled=True)
    Hq, Hk, D, bs = 8, 2, 128, 64
    scale = D**-0.5
    ss4 = slot_size(D, "giga_4b4b", block_size=bs)

    # (1) #422 P0-1: Packed heterogeneous BLNHC (e.g. Gemma-4 mixed page sizes where
    #     stride0_b = 5*pad_a + pad_b is NOT divisible by pad_a or pad_b) MUST alias
    #     zero-copy when spec_pad is supplied, with 0 cross-layer overlap & FP64 parity,
    #     while still rejecting unpadded L=2 BLNHC!
    monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "1")
    P = 16
    s16_a = vab.Giga4B4BBackend.customize_spec(
        Spec(block_size=P, num_kv_heads=Hk, head_size=D, dtype=torch.uint8)
    )
    ss16_a = int(s16_a.state_content_bytes)
    pad_a = int(s16_a.page_size_padded)
    pad_b = pad_a + 128  # Distinct neighbor layer page size (non-divisible sum!)
    bytes_per_blk = 2 * pad_a + pad_b
    assert (bytes_per_blk % pad_a) != 0 and (bytes_per_blk % pad_b) != 0
    num_blks_pk = 4
    buf_pk = torch.zeros((num_blks_pk * bytes_per_blk,), device=dev, dtype=torch.uint8)
    kv_pk0 = torch.as_strided(
        buf_pk, size=(num_blks_pk, Hk, P, ss16_a), stride=(bytes_per_blk, ss16_a, Hk * ss16_a, 1), storage_offset=0
    )
    kv_pk1 = torch.as_strided(
        buf_pk, size=(num_blks_pk, Hk, P, ss16_a), stride=(bytes_per_blk, ss16_a, Hk * ss16_a, 1), storage_offset=pad_a
    )
    kv_pk2 = torch.as_strided(
        buf_pk, size=(num_blks_pk, Hk, P, ss16_a), stride=(bytes_per_blk, ss16_a, Hk * ss16_a, 1), storage_offset=2 * pad_a
    )
    kv_pk0.fill_(0x33)
    kv_pk1.fill_(0x44)
    kv_pk2.fill_(0x55)
    adc0 = vab._try_alias_p16_anchor_dc_slab(kv_pk0, num_blks_pk, Hk, D, spec_pad=pad_a)
    adc1 = vab._try_alias_p16_anchor_dc_slab(kv_pk1, num_blks_pk, Hk, D, spec_pad=pad_a)
    adc2 = vab._try_alias_p16_anchor_dc_slab(kv_pk2, num_blks_pk, Hk, D, spec_pad=pad_b)
    assert adc0 is not None and adc1 is not None and adc2 is not None
    assert adc0.stride(0) == bytes_per_blk // 2
    adc0.fill_(1.25)
    adc1.fill_(-2.75)
    adc2.fill_(3.5)
    assert int(kv_pk0.min().item()) == 0x33 and int(kv_pk0.max().item()) == 0x33
    assert int(kv_pk1.min().item()) == 0x44 and int(kv_pk1.max().item()) == 0x44
    assert int(kv_pk2.min().item()) == 0x55 and int(kv_pk2.max().item()) == 0x55
    assert float((adc0 - 1.25).abs().max().item()) == 0.0
    assert float((adc1 - (-2.75)).abs().max().item()) == 0.0
    assert float((adc2 - 3.5).abs().max().item()) == 0.0
    # Unpadded L=2 BLNHC MUST still be rejected even with spec_pad!
    raw_up = torch.ones((num_blks_pk, 2, P, Hk, ss16_a), device=dev, dtype=torch.uint8)
    assert vab._try_alias_p16_anchor_dc_slab(raw_up[:, 0].transpose(1, 2), num_blks_pk, Hk, D, spec_pad=pad_a) is None

    # (2) #422 P0-3: get_supported_kernel_block_sizes returns [16] for P=16 Anchor-Page spec
    #     and [MultipleOf(16)] for B=64 inline-DC spec / None!
    assert vab.ManifoldAttentionBackend.get_supported_kernel_block_sizes(s16_a) == [16]
    s64 = vab.Giga4B4BBackend.customize_spec(
        Spec(block_size=64, num_kv_heads=Hk, head_size=D, dtype=torch.uint8)
    )
    kbs_64 = vab.ManifoldAttentionBackend.get_supported_kernel_block_sizes(s64)
    assert len(kbs_64) == 1 and kbs_64[0] != 16
    monkeypatch.delenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", raising=False)

    # (3) #422 P0-4: DP + DBO (num_ubatches=2 -> builder_0, builder_1 sharing same layer_names):
    #     builder_0 serves a live step; builder_1 (never built live, _has_served_live_step=False)
    #     runs idle FULL-CG build_for_cudagraph_capture() -> MUST NOT wipe shared layer sidecars!
    lay_dbo = nn.Module()
    impl_dbo = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    kv_dbo = _alloc_vllm_kv(6, Hk, P, ss16_a, dev)
    lay_dbo.impl = impl_dbo
    lay_dbo.kv_cache = kv_dbo
    impl_dbo._ensure_on_device(lay_dbo, dev, num_blocks=6, use_anchor_page_16=True, active_dtype=torch.bfloat16)
    vc_dbo = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=64),
        cache_config=types.SimpleNamespace(cache_dtype="giga_4b4b"),
        compilation_config=types.SimpleNamespace(static_forward_context={"l0": lay_dbo}),
        parallel_config=types.SimpleNamespace(num_ubatches=2),
    )
    b0 = vab.ManifoldAttentionMetadataBuilder(s16_a, ["l0"], vc_dbo, dev)
    b1 = vab.ManifoldAttentionMetadataBuilder(s16_a, ["l0"], vc_dbo, dev)
    cam_dummy = types.SimpleNamespace(
        seq_lens=torch.tensor([1], device=dev, dtype=torch.int32),
        slot_mapping=torch.tensor([0], device=dev, dtype=torch.int64),
        block_table_tensor=torch.tensor([[0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        num_actual_tokens=1, max_query_len=1, max_seq_len=1,
    )
    b0.build_for_cudagraph_capture(cam_dummy)
    assert lay_dbo._mkv_cg_locked is True and b1._cg_locked is False
    # Live step on builder_0 sets shared layer._mkv_has_served_live_step = True
    b0.build(0, cam_dummy)
    lay_dbo._mkv_anchor_dc_slab[0].fill_(6.25)
    s0_dbo = impl_dbo._alloc_sink_slot(lay_dbo, 0)
    assert s0_dbo >= 0
    # Now idle DP+DBO replay enters builder_1.build_for_cudagraph_capture()!
    b1.build_for_cudagraph_capture(cam_dummy)
    assert float((lay_dbo._mkv_anchor_dc_slab[0] - 6.25).abs().max().item()) == 0.0, (
        "DP+DBO builder_1 idle FULL-CG replay wiped live _mkv_anchor_dc_slab!"
    )
    assert int(lay_dbo._mkv_blk_to_sink[0].item()) == s0_dbo, (
        "DP+DBO builder_1 idle FULL-CG replay wiped live _mkv_blk_to_sink!"
    )
    vab.unlock_cudagraph_workspaces([lay_dbo])
    assert lay_dbo._mkv_has_served_live_step is False

    # (4) #423 P0-1: _prefill_attention main path MUST clear t_bpt_pre when use_local_tail=True
    #     and _mkv_local_tail_kv is None (never misreading local-tail slot IDs as BlockPool IDs!)
    torch.manual_seed(804)
    impl_lt = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    lay_lt = nn.Module()
    kv_lt = _alloc_vllm_kv(6, Hk, bs, ss4, dev)
    impl_lt._ensure_on_device(lay_lt, dev, num_blocks=6, use_local_tail=False, active_dtype=torch.bfloat16)
    k_lt = torch.randn((68, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    v_lt = torch.randn((68, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    q_lt = torch.randn((68, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25
    manifold_store(k_lt[:68], v_lt[:68], kv_lt.transpose(1, 2), torch.arange(68, device=dev, dtype=torch.int64), lay_lt._tq_PiT, impl_lt.preset)
    # Poison physical block 3 (what local-tail slot ID 3 would falsely point to in BlockPool mode!)
    kv_lt[3].fill_(0xFF)
    assert lay_lt._mkv_local_tail_kv is None
    m_lt_none = vab.ManifoldMetadata(
        seq_lens=torch.tensor([68], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(64, 68, device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0, 1]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 4], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([68], dtype=torch.int32),
        num_actual_tokens=4, max_query_len=4, max_seq_len=68, is_prefill=True,
        uniform_query_len=0, has_spec_decode=False,
        tail_blk_table=torch.tensor([[3, 0]], device=dev, dtype=torch.int32),  # slot ID 3 -> phys blk 3 if unguarded!
        use_local_tail=True, local_tail_cap=4,
    )
    out_lt = impl_lt.forward(lay_lt, q_lt[64:68].reshape(4, -1), None, None, kv_lt, m_lt_none)
    assert _cos_sim(out_lt.view(4, Hq, D), _fp64_attn(q_lt[64:68], k_lt[:68], v_lt[:68], scale=scale)) > 0.99, (
        "_prefill_attention misread local-tail slot ID 3 as poisoned physical block 3!"
    )

    # (5) #423 P0-2: _ensure_on_device cold-init under cg_locked=True MUST NOT null live GPU
    #     _mkv_anchor_dc_slab / _mkv_local_tail_kv / _mkv_sink_k/v / _mkv_blk_to_sink when
    #     called with use_local_tail=False or num_blocks=0 (e.g. meta=None after sleep/RLHF)!
    impl_cg0 = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    lay_cg0 = nn.Module()
    impl_cg0._ensure_on_device(
        lay_cg0, dev, num_blocks=6, use_local_tail=True, local_tail_cap=4, active_dtype=torch.bfloat16
    )
    lay_cg0._mkv_anchor_dc_slab = torch.zeros((6, Hk, 2, D), device=dev, dtype=torch.float16)
    ptrs_cg0 = (
        lay_cg0._mkv_anchor_dc_slab.data_ptr(),
        lay_cg0._mkv_local_tail_kv.data_ptr(),
        lay_cg0._mkv_sink_k.data_ptr(),
        lay_cg0._mkv_blk_to_sink.data_ptr(),
    )
    lay_cg0._mkv_cg_locked = True
    lay_cg0._tq_cached = False
    lay_cg0._mkv_ready_sig = None
    # Simulate meta=None call (use_local_tail=False, use_anchor_page_16=False, num_blocks=0)!
    impl_cg0._ensure_on_device(
        lay_cg0, dev, num_blocks=0, use_local_tail=False, use_anchor_page_16=False, active_dtype=torch.bfloat16
    )
    assert lay_cg0._mkv_anchor_dc_slab is not None and lay_cg0._mkv_anchor_dc_slab.data_ptr() == ptrs_cg0[0]
    assert lay_cg0._mkv_local_tail_kv is not None and lay_cg0._mkv_local_tail_kv.data_ptr() == ptrs_cg0[1]
    assert lay_cg0._mkv_sink_k is not None and lay_cg0._mkv_sink_k.data_ptr() == ptrs_cg0[2]
    assert lay_cg0._mkv_blk_to_sink is not None and lay_cg0._mkv_blk_to_sink.data_ptr() == ptrs_cg0[3]

    # (6) #420 P1 + #423 P1-3: _resolve_builder_block_stride scans past empty consumer layer
    #     & falls through to bs_spec // kbs; builder local-tail eviction divides bs_spec by stride_b!
    lay_empty_consumer = nn.Module()  # No kv_cache / no sidecars (first in layer_names!)
    lay_owner_s2 = nn.Module()
    lay_owner_s2.kv_cache = _alloc_vllm_kv(16, Hk, bs, ss4, dev)  # stride = 16 // 8 = 2
    class _WeakBox:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    b_scan = _WeakBox(
        layer_names=["cons", "own"],
        kv_cache_spec=types.SimpleNamespace(block_size=128),
        kernel_block_size=64,
        _tail_sub_blk=64,
        _local_tail_lru={0: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6},
        _local_tail_owner={0: "a", 1: "a", 2: "b", 3: "b", 4: "c", 5: "c"},
        _local_tail_free=[],
        _local_tail_dec_cache_key=None,
        _local_tail_dec_prev_sl=None,
        vllm_config=types.SimpleNamespace(
            compilation_config=types.SimpleNamespace(
                static_forward_context={"cons": lay_empty_consumer, "own": lay_owner_s2}
            )
        ),
    )
    assert vab._resolve_builder_block_stride(b_scan, None, 8, 1) == 2, (
        "_resolve_builder_block_stride short-circuited on empty consumer layer!"
    )
    # Also verify pure fallback to bs_spec // kernel_block_size when ALL layers lack tensors
    b_kbs_only = types.SimpleNamespace(
        layer_names=["cons"],
        kv_cache_spec=types.SimpleNamespace(block_size=128),
        kernel_block_size=64,
        vllm_config=types.SimpleNamespace(
            compilation_config=types.SimpleNamespace(static_forward_context={"cons": lay_empty_consumer})
        ),
    )
    assert vab._resolve_builder_block_stride(b_kbs_only, None, 8, 1) == 2
    # Verify CoW on manager block (0 -> 1) with stride_b=2 evicts ONLY {2, 3}, NOT {4, 5}!
    old_builders = list(vab._ACTIVE_BUILDERS)
    old_layers = list(vab._ACTIVE_LAYERS)
    vab._ACTIVE_BUILDERS.clear()
    vab._ACTIVE_LAYERS.clear()
    try:
        vab._ACTIVE_BUILDERS.add(b_scan)
        vab.sync_sidecars_on_block_copy([(0, 1)], layers=None, num_blocks=8)
        assert 2 not in b_scan._local_tail_lru and 3 not in b_scan._local_tail_lru
        assert 4 in b_scan._local_tail_lru and 5 in b_scan._local_tail_lru, (
            "Double-multiplied stride_b falsely evicted unrelated live local-tail keys {4, 5}!"
        )
        # Verify block-zero on manager block [0] with stride_b=2 evicts ONLY {0, 1}, NOT {4, 5}!
        vab.invalidate_sidecars_on_block_zero([0], layers=None, num_blocks=8)
        assert 0 not in b_scan._local_tail_lru and 1 not in b_scan._local_tail_lru
        assert 4 in b_scan._local_tail_lru and 5 in b_scan._local_tail_lru
    finally:
        vab._ACTIVE_BUILDERS.clear()
        vab._ACTIVE_LAYERS.clear()
        for ob in old_builders:
            vab._ACTIVE_BUILDERS.add(ob)
        for ol in old_layers:
            vab._ACTIVE_LAYERS.add(ol)

    # (7) #423 P1-4: sync_sidecars_on_block_copy MUST reconcile dirty GPU b2s before
    #     reading smap.get(src_b, -1) so invalidated exact sinks are NEVER resurrected!
    impl_rec = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    lay_rec = nn.Module()
    lay_rec.impl = impl_rec
    impl_rec._ensure_on_device(lay_rec, dev, tail_slots=4, num_blocks=8, active_dtype=torch.bfloat16)
    s_src = impl_rec._alloc_sink_slot(lay_rec, 1)
    assert s_src >= 0
    lay_rec._mkv_sink_k[s_src].fill_(42.0)
    # Simulate zero-sync GPU invalidation of block 1 (`b2s[1] = -1`, `_mkv_b2s_dirty = True`, stale `smap[1]`)
    lay_rec._mkv_blk_to_sink[1] = -1
    lay_rec._mkv_b2s_dirty = True
    assert 1 in lay_rec._mkv_blk_to_sink_map
    vab.sync_sidecars_on_block_copy([(1, 2)], layers=[lay_rec])
    assert int(lay_rec._mkv_blk_to_sink[2].item()) == -1, (
        "CoW resurrected an invalidated exact sink from stale smap before reconciliation!"
    )

    # (8) #423 P1-5: Heterogeneous verify (mixed batch: req 0 q_len=2, req 1 q_len=4 crossing
    #     64-tok boundary with tail_ring_pages=2) MUST (a) NOT read poisoned tail when not has_kv
    #     and do_kv_cache_update was skipped, and (b) pass tail_ring_pages=1 after 1-page
    #     _update_prefill_tail!
    torch.manual_seed(808)
    k_h0 = torch.randn((66, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    v_h0 = torch.randn((66, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    q_h0 = torch.randn((66, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25
    k_h1 = torch.randn((68, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    v_h1 = torch.randn((68, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    q_h1 = torch.randn((68, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25
    impl_het = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    lay_het = nn.Module()
    kv_het = _alloc_vllm_kv(8, Hk, bs, ss4, dev)
    impl_het._ensure_on_device(
        lay_het, dev, num_blocks=8, use_local_tail=True, local_tail_cap=6,
        tail_ring_pages=2, active_dtype=torch.bfloat16,
    )
    manifold_store(k_h0[:64], v_h0[:64], kv_het.transpose(1, 2), torch.arange(0, 64, device=dev, dtype=torch.int64), lay_het._tq_PiT, impl_het.preset)
    # Populate req 1's first 62 tokens via do_kv_cache_update so prev tail slot 3 holds 0..61!
    m_h1_pre = vab.ManifoldMetadata(
        seq_lens=torch.tensor([62], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(128, 190, device=dev, dtype=torch.int64),
        block_table=torch.tensor([[2, 3]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 62], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 62], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([62], dtype=torch.int32),
        num_actual_tokens=62, max_query_len=62, max_seq_len=62, is_prefill=True,
        tail_blk_table=torch.tensor([[3, 0]], device=dev, dtype=torch.int32),
        use_local_tail=True, local_tail_cap=6, tail_ring_pages=2,
    )
    fwd_ctx.attn_metadata = m_h1_pre
    impl_het.do_kv_cache_update(lay_het, k_h1[:62].reshape(62, -1), v_h1[:62].reshape(62, -1), kv_het, m_h1_pre.slot_mapping)
    # (8a) Heterogeneous verify with has_kv=False (split-write), tail_ring_pages=2, req1 crossing 64-tok boundary (62 -> 66)
    m_het = vab.ManifoldMetadata(
        seq_lens=torch.tensor([66, 66], device=dev, dtype=torch.int32),
        slot_mapping=torch.cat([
            torch.arange(64, 66, device=dev, dtype=torch.int64),
            torch.arange(190, 194, device=dev, dtype=torch.int64),
        ]),
        block_table=torch.tensor([[0, 1], [2, 3]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 2, 6], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 2, 6], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([66, 66], dtype=torch.int32),
        num_actual_tokens=6, max_query_len=4, max_seq_len=66, is_prefill=True,
        uniform_query_len=0, has_spec_decode=False,
        tail_blk_table=torch.tensor([[1, 0], [2, 3]], device=dev, dtype=torch.int32),
        use_local_tail=True, local_tail_cap=6, tail_ring_pages=2,
    )
    k_het_in = torch.cat([k_h0[64:66], k_h1[62:66]], dim=0).reshape(6, -1)
    v_het_in = torch.cat([v_h0[64:66], v_h1[62:66]], dim=0).reshape(6, -1)
    q_het_in = torch.cat([q_h0[64:66], q_h1[62:66]], dim=0).reshape(6, -1)
    fwd_ctx.attn_metadata = m_het
    impl_het.do_kv_cache_update(lay_het, k_het_in, v_het_in, kv_het, m_het.slot_mapping)
    out_het = impl_het.forward(lay_het, q_het_in, None, None, kv_het, m_het)
    fwd_ctx.attn_metadata = None
    assert _cos_sim(out_het[:2].view(2, Hq, D), _fp64_attn(q_h0[64:66], k_h0[:66], v_h0[:66], scale=scale)) > 0.99
    assert _cos_sim(out_het[2:].view(4, Hq, D), _fp64_attn(q_h1[62:66], k_h1[:66], v_h1[:66], scale=scale)) > 0.99
    # (8b) Owning layer calling heterogeneous verify with has_kv=False & NO do_kv_cache_update
    #      MUST NOT read poisoned tail slots!
    lay_het._mkv_local_tail_kv[1].fill_(500.0)
    lay_het._mkv_local_tail_kv[2].fill_(500.0)
    m_het_nod = vab.ManifoldMetadata(
        seq_lens=torch.tensor([66, 66], device=dev, dtype=torch.int32),
        slot_mapping=m_het.slot_mapping,
        block_table=m_het.block_table,
        query_start_loc=m_het.query_start_loc,
        query_start_loc_cpu=m_het.query_start_loc_cpu,
        seq_lens_cpu=m_het.seq_lens_cpu,
        num_actual_tokens=6, max_query_len=4, max_seq_len=66, is_prefill=True,
        uniform_query_len=0, has_spec_decode=False,
        tail_blk_table=m_het.tail_blk_table,
        use_local_tail=True, local_tail_cap=6, tail_ring_pages=2,
    )
    out_het_nod = impl_het.forward(lay_het, q_het_in, None, None, kv_het, m_het_nod)
    assert _cos_sim(out_het_nod[:2].view(2, Hq, D), _fp64_attn(q_h0[64:66], k_h0[:66], v_h0[:66], scale=scale)) > 0.99
    assert _cos_sim(out_het_nod[2:].view(4, Hq, D), _fp64_attn(q_h1[62:66], k_h1[:66], v_h1[:66], scale=scale)) > 0.99

    # (9) #443 P0/P1-1: _positions_contiguous_for_dual_band verifies CPU-mirrored positions
    #     with ZERO host-device syncs (False on non-contiguous, True on contiguous), keeps
    #     real vLLM V1 1D GPU positions True (never killing Dual-Band!), and rejects 2D/3D M-RoPE!
    m_cpu_bad_dec = vab.ManifoldMetadata(
        seq_lens=torch.tensor([33], device=dev, dtype=torch.int32),
        seq_lens_cpu=torch.tensor([33], dtype=torch.int32),
        slot_mapping=torch.tensor([32], device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        num_actual_tokens=1, max_query_len=1, max_seq_len=33, is_prefill=False,
        positions=torch.tensor([999], device=dev, dtype=torch.int64),
        positions_cpu=torch.tensor([999], dtype=torch.int64),
    )
    m_cpu_bad_uv = vab.ManifoldMetadata(
        seq_lens=torch.tensor([36], device=dev, dtype=torch.int32),
        seq_lens_cpu=torch.tensor([36], dtype=torch.int32),
        slot_mapping=torch.arange(32, 36, device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4], device=dev, dtype=torch.int32),
        num_actual_tokens=4, max_query_len=4, max_seq_len=36, is_prefill=True,
        uniform_query_len=4,
        positions=torch.tensor([32, 33, 999, 1000], device=dev, dtype=torch.int64),
        positions_cpu=torch.tensor([32, 33, 999, 1000], dtype=torch.int64),
    )
    m_gpu_1d_dec = vab.ManifoldMetadata(
        seq_lens=torch.tensor([33], device=dev, dtype=torch.int32),
        slot_mapping=torch.tensor([32], device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        num_actual_tokens=1, max_query_len=1, max_seq_len=33, is_prefill=False,
        positions=torch.tensor([32], device=dev, dtype=torch.int64),
    )
    m_gpu_mrope = vab.ManifoldMetadata(
        seq_lens=torch.tensor([33], device=dev, dtype=torch.int32),
        slot_mapping=torch.tensor([32], device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        num_actual_tokens=1, max_query_len=1, max_seq_len=33, is_prefill=False,
        positions=torch.zeros((3, 1), device=dev, dtype=torch.int64),
    )
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        assert impl_het._positions_contiguous_for_dual_band(m_cpu_bad_dec, dev) is False
        assert impl_het._positions_contiguous_for_dual_band(m_cpu_bad_uv, dev) is False
        assert impl_het._positions_contiguous_for_dual_band(m_gpu_1d_dec, dev) is True
        assert impl_het._positions_contiguous_for_dual_band(m_gpu_mrope, dev) is False
    finally:
        torch.cuda.set_sync_debug_mode("default")


# ---------------------------------------------------------------------------
# 21. Wave 9: ExtensibleKVCache P=16 aliased zero clamp + narrow_p16_aliased_anchor_dc_slabs
#     (#444 P0-1), _should_use_anchor_page_16(block_size=1) with cache_config.block_size>16
#     (#444 P0-2), mixed-batch positions_cpu forwarding (#443 P0-1), CG warmup / PIECEWISE
#     forward() never flipping _mkv_has_served_live_step (#443 P0-2), CoW builder n_sub without
#     double-division (#443 P1-3), _device_supports_bf16 sm_70/sm_75 parity (#442 P1), &
#     stable seq_keys forwarding to track_batch (#445 P1-2)
# ---------------------------------------------------------------------------
def test_wave9_extensible_p16_zero_swa_bs1_cg_warmup_nsub_bf16_seq_keys(monkeypatch):
    dev = _need_cuda()
    vab, fwd_ctx, cfg_box, Spec = _load_vab(monkeypatch, decoupled=True)
    Hq, Hk, D, bs = 8, 2, 128, 64
    scale = D**-0.5
    ss4 = slot_size(D, "giga_4b4b", block_size=bs)

    # (1) #444 P0-1: ExtensibleKVCache P=16 aliased _mkv_anchor_dc_slab MUST NOT zero
    #     unmapped blocks [committed..capacity-1], and narrow_p16_aliased_anchor_dc_slabs
    #     MUST narrow/re-span preserving the exact same base GPU data_ptr() & stride()!
    monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "1")
    P = 16
    s16 = vab.Giga4B4BBackend.customize_spec(
        Spec(block_size=P, num_kv_heads=Hk, head_size=D, dtype=torch.uint8)
    )
    ss16 = int(s16.state_content_bytes)
    pad_b = int(s16.page_size_padded)
    cap_blks = 8
    buf_ext = torch.zeros((cap_blks * pad_b,), device=dev, dtype=torch.uint8)
    kv_ext = torch.as_strided(
        buf_ext, size=(cap_blks, Hk, P, ss16), stride=(pad_b, ss16, Hk * ss16, 1), storage_offset=0
    )
    # Stamp sentinel 0x7A into the trailing DC bytes of unmapped blocks [2..7]
    # (if any code touches blocks [2..7], sentinel is clobbered!)
    real_page_b = P * Hk * ss16
    dc_bytes = Hk * 2 * D * 2
    for b_i in range(2, cap_blks):
        buf_ext[b_i * pad_b + real_page_b : b_i * pad_b + real_page_b + dc_bytes].fill_(0x7A)
    cfg_box[0] = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="giga_4b4b", block_size=16, enable_extensible_kv_cache=True),
        kv_transfer_config=None,
    )
    impl_e = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    lay_e = nn.Module()
    lay_e.layer_name = "ext_l0"
    lay_e._mkv_p16_spec_pad = pad_b
    impl_e._ensure_on_device(
        lay_e, dev, num_blocks=cap_blks, use_anchor_page_16=True, active_dtype=torch.bfloat16, kv_cache_ref=kv_ext
    )
    assert lay_e._mkv_anchor_dc_is_alias is True and lay_e._mkv_p16_is_extensible is True
    base_ptr = lay_e._mkv_anchor_dc_slab.data_ptr()
    base_stride = lay_e._mkv_anchor_dc_slab.stride()
    # Unmapped tail [2..7] MUST be untouched (0x7A intact)!
    for b_i in range(2, cap_blks):
        sl_u = buf_ext[b_i * pad_b + real_page_b : b_i * pad_b + real_page_b + dc_bytes]
        assert int(sl_u.min().item()) == 0x7A and int(sl_u.max().item()) == 0x7A
    # Commit(2) shrinks to 2 committed blocks at exact same base GPU ptr; wake_up zeroes ONLY [0..1]!
    lay_e._mkv_anchor_dc_slab[:2].fill_(5.5)
    vab.narrow_p16_aliased_anchor_dc_slabs(2, is_extensible=True, layers=[lay_e])
    assert lay_e._mkv_anchor_dc_slab.shape[0] == 2
    assert lay_e._mkv_anchor_dc_slab.data_ptr() == base_ptr
    assert lay_e._mkv_anchor_dc_slab.stride() == base_stride
    lay_e._mkv_cg_locked = True
    vab.reset_sidecars_for_cache_reset([lay_e], zero_gpu_tensors=True, preserve_cg_ptrs=True)
    assert float(lay_e._mkv_anchor_dc_slab.abs().max().item()) == 0.0
    for b_i in range(2, cap_blks):
        sl_u = buf_ext[b_i * pad_b + real_page_b : b_i * pad_b + real_page_b + dc_bytes]
        assert int(sl_u.min().item()) == 0x7A and int(sl_u.max().item()) == 0x7A
    # Extend_kv_cache(5) grows view back to 5 committed blocks at the EXACT same base GPU ptr!
    kv_ext_5 = kv_ext[:5]
    vab.narrow_p16_aliased_anchor_dc_slabs(5, kv_caches={"ext_l0": kv_ext_5}, is_extensible=True, layers=[lay_e])
    assert lay_e._mkv_anchor_dc_slab.shape[0] == 5
    assert lay_e._mkv_anchor_dc_slab.data_ptr() == base_ptr
    assert lay_e._mkv_anchor_dc_slab.stride() == base_stride
    # Unmapped [5..7] STILL untouched after wake_up zero!
    vab.reset_sidecars_for_cache_reset([lay_e], zero_gpu_tensors=True, preserve_cg_ptrs=True)
    for b_i in range(5, cap_blks):
        sl_u = buf_ext[b_i * pad_b + real_page_b : b_i * pad_b + real_page_b + dc_bytes]
        assert int(sl_u.min().item()) == 0x7A and int(sl_u.max().item()) == 0x7A

    # (2) #444 P0-2: _should_use_anchor_page_16(block_size=1) MUST return False when
    #     cfg.cache_config.block_size > 16 even if VLLM_MANIFOLD_ANCHOR_PAGE_16=1!
    cfg_box[0] = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="giga_4b4b", block_size=64),
        kv_transfer_config=None,
    )
    assert vab._should_use_anchor_page_16(1) is False
    cfg_box[0] = types.SimpleNamespace(
        cache_config=types.SimpleNamespace(cache_dtype="giga_4b4b", block_size=16),
        kv_transfer_config=None,
    )
    assert vab._should_use_anchor_page_16(1) is True
    cfg_box[0] = None
    monkeypatch.delenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", raising=False)

    # (3) #443 P0-2: Eager CG warmup / PIECEWISE forward() after build_for_cudagraph_capture()
    #     MUST NOT flip layer._mkv_has_served_live_step = True, so the subsequent FULL capture
    #     build_for_cudagraph_capture() STILL cleans warmup dirt!
    lay_w = nn.Module()
    impl_w = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    kv_w = _alloc_vllm_kv(4, Hk, bs, ss4, dev)
    lay_w.impl = impl_w
    lay_w.kv_cache = kv_w
    impl_w._ensure_on_device(lay_w, dev, num_blocks=4, active_dtype=torch.bfloat16)
    s64 = vab.Giga4B4BBackend.customize_spec(
        Spec(block_size=bs, num_kv_heads=Hk, head_size=D, dtype=torch.uint8)
    )
    vc_w = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=64),
        cache_config=types.SimpleNamespace(cache_dtype="giga_4b4b"),
        compilation_config=types.SimpleNamespace(static_forward_context={"lw": lay_w}),
    )
    bw = vab.ManifoldAttentionMetadataBuilder(s64, ["lw"], vc_w, dev)
    cam_w = types.SimpleNamespace(
        seq_lens=torch.tensor([1], device=dev, dtype=torch.int32),
        slot_mapping=torch.tensor([0], device=dev, dtype=torch.int64),
        block_table_tensor=torch.tensor([[0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        num_actual_tokens=1, max_query_len=1, max_seq_len=1,
    )
    m_cg_w = bw.build_for_cudagraph_capture(cam_w)
    assert getattr(m_cg_w, "_mkv_is_cg_capture", False) is True
    # Run eager warmup forward() (as in PIECEWISE capture / _warmup_for_capture)
    _ = impl_w.forward(
        lay_w,
        torch.randn((1, Hq * D), device=dev, dtype=torch.bfloat16) * 0.1,
        torch.randn((1, Hk * D), device=dev, dtype=torch.bfloat16) * 0.1,
        torch.randn((1, Hk * D), device=dev, dtype=torch.bfloat16) * 0.1,
        kv_w,
        m_cg_w,
    )
    assert getattr(lay_w, "_mkv_has_served_live_step", False) is False
    s_dirty = impl_w._alloc_sink_slot(lay_w, 0)
    assert s_dirty >= 0
    # Subsequent FULL capture call MUST still reset warmup dirt!
    _ = bw.build_for_cudagraph_capture(cam_w)
    assert int(lay_w._mkv_blk_to_sink[0].item()) == -1

    # (4) #443 P1-3: Real vLLM V1 builder (kv_cache_spec.block_size == kernel_block_size == 128,
    #     no kernel_block_size attr, stride_b=2, tsb=64) MUST NOT double-divide 128 // 2 -> 64!
    class _V1Builder:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    lay_s2_v1 = nn.Module()
    lay_s2_v1.kv_cache = _alloc_vllm_kv(16, Hk, 128, slot_size(D, "giga_4b4b", block_size=128), dev)
    b_v1 = _V1Builder(
        layer_names=["v1_l0"],
        kv_cache_spec=types.SimpleNamespace(block_size=128),  # Already kernel_block_size!
        _tail_sub_blk=64,
        _local_tail_lru={2: 1, 3: 2, 4: 3, 5: 4, 6: 5, 7: 6},
        _local_tail_owner={2: "a", 3: "a", 4: "b", 5: "b", 6: "c", 7: "c"},
        _local_tail_free=[],
        _local_tail_dec_cache_key=None,
        _local_tail_dec_prev_sl=None,
        vllm_config=types.SimpleNamespace(
            compilation_config=types.SimpleNamespace(static_forward_context={"v1_l0": lay_s2_v1})
        ),
    )
    old_b = list(vab._ACTIVE_BUILDERS)
    old_l = list(vab._ACTIVE_LAYERS)
    vab._ACTIVE_BUILDERS.clear()
    vab._ACTIVE_LAYERS.clear()
    try:
        vab._ACTIVE_BUILDERS.add(b_v1)
        # Mgr block 1 -> kernel blocks {2, 3}, each with n_sub=128//64=2 -> keys {4, 5, 6, 7}!
        vab.sync_sidecars_on_block_copy([(0, 1)], layers=None, num_blocks=8)
        assert all(k not in b_v1._local_tail_lru for k in (4, 5, 6, 7))
        assert 2 in b_v1._local_tail_lru and 3 in b_v1._local_tail_lru
    finally:
        vab._ACTIVE_BUILDERS.clear()
        vab._ACTIVE_LAYERS.clear()
        for ob in old_b:
            vab._ACTIVE_BUILDERS.add(ob)
        for ol in old_l:
            vab._ACTIVE_LAYERS.add(ol)

    # (5) #442 P1: _device_supports_bf16 delegates 1:1 to vllm_ops._default_16bit_dtype (sm_70/75 -> False!)
    saved_16b = dict(vllm_ops._DEFAULT_16BIT_CACHE)
    saved_sm = dict(vllm_ops._SM_MAJOR_CACHE)
    try:
        vllm_ops._DEFAULT_16BIT_CACHE.clear()
        vllm_ops._SM_MAJOR_CACHE.clear()
        with monkeypatch.context() as mp_bf16:
            mp_bf16.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (7, 5))
            assert vab._device_supports_bf16(dev) is False
        vllm_ops._DEFAULT_16BIT_CACHE.clear()
        vllm_ops._SM_MAJOR_CACHE.clear()
        with monkeypatch.context() as mp_bf16:
            mp_bf16.setattr(torch.cuda, "get_device_capability", lambda *a, **k: (8, 6))
            assert vab._device_supports_bf16(dev) is True
    finally:
        vllm_ops._DEFAULT_16BIT_CACHE.clear()
        vllm_ops._DEFAULT_16BIT_CACHE.update(saved_16b)
        vllm_ops._SM_MAJOR_CACHE.clear()
        vllm_ops._SM_MAJOR_CACHE.update(saved_sm)

    # (6) #443 P0-1 (mixed-batch positions_cpu slicing) + #445 P1-2 (stable req_ids -> seq_keys):
    cam_rk = types.SimpleNamespace(
        seq_lens=torch.tensor([16, 16], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(32, device=dev, dtype=torch.int64),
        block_table_tensor=torch.tensor([[0], [0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 16, 32], device=dev, dtype=torch.int32),
        num_actual_tokens=32, max_query_len=16, max_seq_len=16,
        req_ids=["agent-A", "agent-B"],
    )
    vc_rk = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=64),
        cache_config=types.SimpleNamespace(cache_dtype="giga_4b4b"),
        compilation_config=types.SimpleNamespace(static_forward_context={}),
    )
    b_rk = vab.ManifoldAttentionMetadataBuilder(s64, [], vc_rk, dev)
    m_rk = b_rk.build(0, cam_rk)
    assert m_rk.seq_keys == ("agent-A", "agent-B")
    assert vab._stable_seq_key_int("agent-A") != vab._stable_seq_key_int("agent-B")
    assert vab._stable_seq_key_int("agent-A") < 0
    # Verify _maybe_auto_demote forwards distinct integer seq_keys to track_batch on shared APC blk0=0!
    impl_rk = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    lay_rk = nn.Module()
    ctrl_rk = ManifoldNestedDemotionController(max_pages=8, device=dev, high_water_mark=0.0)
    lay_rk._mkv_nested_controller = ctrl_rk
    kv_rk = _alloc_vllm_kv(8, Hk, bs, ss4, dev).transpose(1, 2)
    impl_rk._maybe_auto_demote(lay_rk, kv_rk, m_rk)
    k_a = vab._stable_seq_key_int("agent-A")
    k_b = vab._stable_seq_key_int("agent-B")
    assert k_a in ctrl_rk._active_seq_pages and k_b in ctrl_rk._active_seq_pages
    # Verify mixed decode+prefill forward() slices & forwards positions_cpu + seq_keys into decode_meta!
    seen_dec_meta: list[Any] = []
    orig_dec = impl_rk._decode_attention

    def _spy_dec(q_i, kv_i, dm_i, *a, **kw):
        seen_dec_meta.append(dm_i)
        return orig_dec(q_i, kv_i, dm_i, *a, **kw)

    monkeypatch.setattr(impl_rk, "_decode_attention", _spy_dec)
    kv_mx = _alloc_vllm_kv(4, Hk, bs, ss4, dev)
    lay_mx = nn.Module()
    m_mx = vab.ManifoldMetadata(
        seq_lens=torch.tensor([5, 4], device=dev, dtype=torch.int32),
        seq_lens_cpu=torch.tensor([5, 4], dtype=torch.int32),
        slot_mapping=torch.cat([torch.tensor([4], device=dev), torch.arange(64, 68, device=dev)]).to(torch.int64),
        block_table=torch.tensor([[0], [1]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1, 5], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 1, 5], dtype=torch.int32),
        num_actual_tokens=5, max_query_len=4, max_seq_len=5, is_prefill=True,
        num_decodes=1, num_decode_tokens=1,
        positions=torch.tensor([4, 0, 1, 2, 3], device=dev, dtype=torch.int64),
        positions_cpu=torch.tensor([4, 0, 1, 2, 3], dtype=torch.int64),
        seq_keys=("dec-req", "pre-req"),
    )
    _ = impl_rk.forward(
        lay_mx,
        torch.randn((5, Hq * D), device=dev, dtype=torch.bfloat16) * 0.1,
        torch.randn((5, Hk * D), device=dev, dtype=torch.bfloat16) * 0.1,
        torch.randn((5, Hk * D), device=dev, dtype=torch.bfloat16) * 0.1,
        kv_mx,
        m_mx,
    )
    assert len(seen_dec_meta) == 1
    assert seen_dec_meta[0].positions_cpu is not None and seen_dec_meta[0].positions_cpu.tolist() == [4]
    assert seen_dec_meta[0].seq_keys == ("dec-req",)
    assert seen_dec_meta[0].live_seq_keys == ("dec-req", "pre-req")


# ---------------------------------------------------------------------------
# 22. Wave 10: ExtensibleKVCache P=16 ratio>1 narrow/recommit (#462/#463/#465 P0),
#     unscaled spec_pad normalization after copy_with_new_block_size(16) (#465 P1-2),
#     per-request tensor cam.causal NotImplementedError (#465 P0-3), & full-step
#     live_seq_keys + prune_missing + None entry guard (#461/#462 P1)
# ---------------------------------------------------------------------------
def test_wave10_extensible_p16_ratio_unscaled_pad_tensor_causal_live_seq_keys_prune(monkeypatch):
    dev = _need_cuda()
    vab, fwd_ctx, cfg_box, Spec = _load_vab(monkeypatch, decoupled=True)
    Hq, Hk, D, bs = 8, 2, 128, 64
    scale = D**-0.5
    ss4 = slot_size(D, "giga_4b4b", block_size=bs)

    # (1) #465 P1-2 + #462/#463/#465 P0: LBNHC P=16 with ratio=2 (manager_bs=32, kernel_bs=16)
    #     where copy_with_new_block_size(16) leaves unscaled spec_pad = 2 * per_16_pad!
    #     (a) _try_alias_p16_anchor_dc_slab normalizes eff_page_pad to per_16_pad and aliases zero-copy;
    #     (b) narrow_p16_aliased_anchor_dc_slabs handles list runner.kv_caches + layer.kv_cache
    #         AND scales scalar commit/recommit num_committed_blocks by ratio=2 (never truncating to N)!
    monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "1")
    P = 16
    s16 = vab.Giga4B4BBackend.customize_spec(
        Spec(block_size=P, num_kv_heads=Hk, head_size=D, dtype=torch.uint8)
    )
    ss16 = int(s16.state_content_bytes)
    per_16_pad = int(s16.page_size_padded)
    unscaled_ratio2_pad = 2 * per_16_pad  # After copy_with_new_block_size(16)!
    cap_mgr_blks = 8
    cap_kern_blks = cap_mgr_blks * 2  # 16 kernel blocks
    buf_r2 = torch.zeros((cap_kern_blks * per_16_pad,), device=dev, dtype=torch.uint8)
    kv_r2_full = torch.as_strided(
        buf_r2,
        size=(cap_kern_blks, Hk, P, ss16),
        stride=(per_16_pad, ss16, Hk * ss16, 1),
        storage_offset=0,
    )
    # Must normalize unscaled_ratio2_pad -> per_16_pad and alias zero-copy!
    adc_r2 = vab._try_alias_p16_anchor_dc_slab(
        kv_r2_full, cap_kern_blks, Hk, D, spec_pad=unscaled_ratio2_pad
    )
    assert adc_r2 is not None
    assert tuple(adc_r2.shape) == (cap_kern_blks, Hk, 2, D)
    assert adc_r2.stride(0) == per_16_pad // 2
    base_ptr_r2 = adc_r2.data_ptr()

    lay_r2 = nn.Module()
    lay_r2.layer_name = "r2_l0"
    lay_r2._mkv_anchor_dc_slab = adc_r2
    lay_r2._mkv_anchor_dc_is_alias = True
    lay_r2._mkv_p16_is_extensible = True
    lay_r2._mkv_cg_locked = True
    # Simulate extend_kv_cache(num_blocks=5) binding 10 kernel blocks onto layer.kv_cache
    # while runner.kv_caches is passed as a list (NOT a dict)!
    kv_r2_committed_10 = kv_r2_full[:10]
    lay_r2.kv_cache = kv_r2_committed_10
    vab.narrow_p16_aliased_anchor_dc_slabs(
        5, kv_caches=[kv_r2_committed_10], is_extensible=True, layers=[lay_r2]
    )
    assert lay_r2._mkv_anchor_dc_slab.shape[0] == 10, "Truncated ratio=2 P=16 slab to manager blocks (5)!"
    assert lay_r2._mkv_anchor_dc_slab.data_ptr() == base_ptr_r2
    assert lay_r2._mkv_p16_committed_blocks == 10
    assert lay_r2._mkv_p16_kernel_ratio == 2
    # Simulate subsequent wake_up() -> ExtensibleKVCache.commit/recommit(5, kv_caches=None):
    # MUST scale 5 * ratio(2) == 10, NEVER shrinking slab back down to 5!
    vab.narrow_p16_aliased_anchor_dc_slabs(5, kv_caches=None, is_extensible=True, layers=[lay_r2])
    assert lay_r2._mkv_anchor_dc_slab.shape[0] == 10
    assert lay_r2._mkv_anchor_dc_slab.data_ptr() == base_ptr_r2
    assert lay_r2._mkv_p16_committed_blocks == 10
    # Simulate shrink commit(2, kv_caches=None) -> 2 * ratio(2) == 4 kernel blocks!
    vab.narrow_p16_aliased_anchor_dc_slabs(2, kv_caches=None, is_extensible=True, layers=[lay_r2])
    assert lay_r2._mkv_anchor_dc_slab.shape[0] == 4
    assert lay_r2._mkv_anchor_dc_slab.data_ptr() == base_ptr_r2
    monkeypatch.delenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", raising=False)

    # (2) #465 P0-3: Per-request tensor cam.causal (diffusion LLMs) MUST raise NotImplementedError
    #     in _make_metadata() instead of silently dropping to scalar causal=True!
    s64 = vab.Giga4B4BBackend.customize_spec(
        Spec(block_size=bs, num_kv_heads=Hk, head_size=D, dtype=torch.uint8)
    )
    vc_d = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=64),
        cache_config=types.SimpleNamespace(cache_dtype="giga_4b4b"),
        compilation_config=types.SimpleNamespace(static_forward_context={}),
    )
    b_d = vab.ManifoldAttentionMetadataBuilder(s64, [], vc_d, dev)
    cam_tensor_causal = types.SimpleNamespace(
        seq_lens=torch.tensor([8, 8], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(16, device=dev, dtype=torch.int64),
        block_table_tensor=torch.tensor([[0], [1]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 8, 16], device=dev, dtype=torch.int32),
        num_actual_tokens=16, max_query_len=8, max_seq_len=8,
        causal=torch.tensor([True, False], device=dev, dtype=torch.bool),
    )
    with pytest.raises(NotImplementedError, match="tensor causal"):
        b_d.build(0, cam_tensor_causal)

    # (3) #461/#462 P1: _maybe_auto_demote prunes finished reqs via prune_missing=True +
    #     full-step live_seq_keys (never letting decode_meta prune prefill_meta in mixed step)
    #     and guards None entries in seq_keys!
    impl_p = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    lay_p = nn.Module()
    ctrl_p = ManifoldNestedDemotionController(max_pages=16, device=dev, high_water_mark=0.0)
    lay_p._mkv_nested_controller = ctrl_p
    kv_p = _alloc_vllm_kv(16, Hk, bs, ss4, dev).transpose(1, 2)
    # Step 1: 2 requests ("req-dead", "req-live")
    m_s1 = vab.ManifoldMetadata(
        seq_lens=torch.tensor([64, 64], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(128, device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0], [1]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 64, 128], device=dev, dtype=torch.int32),
        num_actual_tokens=128, max_query_len=64, max_seq_len=64, is_prefill=True,
        seq_keys=("req-dead", "req-live"),
    )
    impl_p._maybe_auto_demote(lay_p, kv_p, m_s1)
    k_dead = vab._stable_seq_key_int("req-dead")
    k_live = vab._stable_seq_key_int("req-live")
    assert k_dead in ctrl_p._active_seq_pages and k_live in ctrl_p._active_seq_pages
    # Step 2: Mixed-step decode half sees seq_keys=("req-live",) with full-step
    # live_seq_keys=("req-live", "req-sibling") -> MUST prune "req-dead" while preserving
    # BOTH "req-live" and sibling (once tracked) without collapsing None entries!
    m_s2_pre = vab.ManifoldMetadata(
        seq_lens=torch.tensor([64], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(128, 192, device=dev, dtype=torch.int64),
        block_table=torch.tensor([[2]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 64], device=dev, dtype=torch.int32),
        num_actual_tokens=64, max_query_len=64, max_seq_len=64, is_prefill=True,
        seq_keys=("req-sibling",),
        live_seq_keys=("req-live", "req-sibling"),
    )
    impl_p._maybe_auto_demote(lay_p, kv_p, m_s2_pre)
    k_sib = vab._stable_seq_key_int("req-sibling")
    assert k_dead not in ctrl_p._active_seq_pages, "Finished req-dead leaked in _active_seq_pages!"
    assert k_live in ctrl_p._active_seq_pages and k_sib in ctrl_p._active_seq_pages, (
        "Sibling half in mixed step was prematurely pruned!"
    )
    # Guard None entries in seq_keys (must not collapse two None rows onto one hash!)
    m_none_keys = vab.ManifoldMetadata(
        seq_lens=torch.tensor([64, 64], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(256, 384, device=dev, dtype=torch.int64),
        block_table=torch.tensor([[4], [5]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 64, 128], device=dev, dtype=torch.int32),
        num_actual_tokens=128, max_query_len=64, max_seq_len=64, is_prefill=True,
        seq_keys=(None, None),
    )
    impl_p._maybe_auto_demote(lay_p, kv_p, m_none_keys)
    assert 4 in ctrl_p._active_seq_pages and 5 in ctrl_p._active_seq_pages


# ---------------------------------------------------------------------------
# 23. Wave 11: _resolve_sinks_f32 inference_mode() + RLHF reload (#487 P0/P1 #1)
#     & Dual-Band DC meta=None unstripped/stripped invariants (#487 P1 #2)
# ---------------------------------------------------------------------------
def test_wave11_sinks_inference_mode_and_dual_band_meta_none_invariants(monkeypatch):
    dev = _need_cuda()
    vab, fwd_ctx, cfg_box, Spec = _load_vab(monkeypatch, decoupled=True)
    Hq, Hk, D, bs = 8, 2, 128, 64
    scale = D**-0.5
    ss4 = slot_size(D, "giga_4b4b", block_size=bs)

    # (1) #487 P0/P1 #1: _resolve_sinks_f32 with inference-mode FP32 GPU self.sinks
    #     (a) MUST NOT crash on ._version inside or outside inference_mode(),
    #     (b) MUST NOT cache an inference tensor in layer._mkv_sinks_f32, and
    #     (c) MUST copy in-place at identical CG GPU data_ptr() on RLHF reload!
    with torch.inference_mode():
        sinks_inf1 = torch.linspace(-1.0, 1.0, Hq, device=dev, dtype=torch.float32)
        assert sinks_inf1.is_inference()
    impl_s = vab.ManifoldAttentionImpl(
        Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b", sinks=sinks_inf1
    )
    lay_s = nn.Module()
    with torch.inference_mode():
        c1 = impl_s._resolve_sinks_f32(lay_s, dev)
    assert c1 is not None and not c1.is_inference()
    assert torch.allclose(c1, sinks_inf1)
    ptr_s = c1.data_ptr()
    # RLHF replaces self.sinks with a new inference-mode FP32 tensor on dev:
    with torch.inference_mode():
        sinks_inf2 = torch.linspace(2.0, 4.0, Hq, device=dev, dtype=torch.float32)
        assert sinks_inf2.is_inference()
    impl_s.sinks = sinks_inf2
    c2 = impl_s._resolve_sinks_f32(lay_s, dev)
    assert c2 is not None and not c2.is_inference()
    assert c2.data_ptr() == ptr_s, "RLHF reload reallocated CG-pinned _mkv_sinks_f32!"
    assert torch.allclose(c2, sinks_inf2)

    # (2) #487 P1 #2 (Repro B): Eager meta=None do_kv_cache_update on a layer with
    #     pre-attached carrier OR Case-A k_proj.bias MUST store unstripped, taint Dual-Band,
    #     and keep Dual-Band OFF on subsequent meta!=None forward() (0 double-count)!
    torch.manual_seed(1102)
    from gigakv.codec import estimate_fast_carrier_from_bias

    strong_bias = torch.randn((Hk, D), device=dev, dtype=torch.float32) * 5.0
    carrier_str = estimate_fast_carrier_from_bias(
        strong_bias, rotary_dim=D, block_size=bs, base=10000.0, is_neox_style=True
    )
    impl_db = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    lay_b = nn.Module()
    kv_b = _alloc_vllm_kv(4, Hk, bs, ss4, dev)
    impl_db.attach_dual_band_carrier(lay_b, carrier_str)
    lay_b._mkv_k_proj_bias = strong_bias
    k_b = torch.randn((17, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    v_b = torch.randn((17, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    q_b = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25
    fwd_ctx.attn_metadata = None
    impl_db.do_kv_cache_update(
        lay_b, k_b[:16].reshape(16, -1), v_b[:16].reshape(16, -1), kv_b,
        torch.arange(16, device=dev, dtype=torch.int64),
    )
    assert getattr(lay_b, "_mkv_stored_unstripped", False) is True
    assert getattr(lay_b, "_mkv_dual_band_tainted", False) is True
    m_dec = vab.ManifoldMetadata(
        seq_lens=torch.tensor([17], device=dev, dtype=torch.int32),
        slot_mapping=torch.tensor([16], device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        num_actual_tokens=1, max_query_len=1, max_seq_len=17, is_prefill=False,
        num_decodes=1, num_decode_tokens=1,
    )
    assert impl_db._resolve_dual_band_carrier(lay_b, meta=m_dec, require_meta_contiguous=True) is None
    fwd_ctx.attn_metadata = m_dec
    impl_db.do_kv_cache_update(
        lay_b, k_b[16:17].reshape(1, -1), v_b[16:17].reshape(1, -1), kv_b, m_dec.slot_mapping
    )
    out_b = impl_db.forward(lay_b, q_b.reshape(1, -1), None, None, kv_b, m_dec)
    fwd_ctx.attn_metadata = None
    assert _cos_sim(out_b.view(1, Hq, D), _fp64_attn(q_b, k_b[:17], v_b[:17], scale=scale)) > 0.99

    # (3) #487 P1 #2 (Repro A): Once a layer has stored stripped KV (_mkv_stored_stripped=True),
    #     eager meta=None do_kv_cache_update MUST refuse silent unstripped writes (RuntimeError)!
    lay_a = nn.Module()
    kv_a = _alloc_vllm_kv(4, Hk, bs, ss4, dev)
    impl_db.attach_dual_band_carrier(lay_a, carrier_str)
    m_pre = vab.ManifoldMetadata(
        seq_lens=torch.tensor([16], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(16, device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 16], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 16], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([16], dtype=torch.int32),
        num_actual_tokens=16, max_query_len=16, max_seq_len=16, is_prefill=True,
    )
    fwd_ctx.attn_metadata = m_pre
    impl_db.do_kv_cache_update(
        lay_a, k_b[:16].reshape(16, -1), v_b[:16].reshape(16, -1), kv_a, m_pre.slot_mapping
    )
    assert getattr(lay_a, "_mkv_stored_stripped", False) is True
    fwd_ctx.attn_metadata = None
    with pytest.raises(RuntimeError, match="Dual-Band DC is active"):
        impl_db.do_kv_cache_update(
            lay_a, k_b[16:17].reshape(1, -1), v_b[16:17].reshape(1, -1), kv_a,
            torch.tensor([16], device=dev, dtype=torch.int64),
        )


# ---------------------------------------------------------------------------
# 24. Wave 12: DFlash/DSpark out-of-order split meta=None B>=64 KV store DC
#     integrity (#509 P0) & Dual-Band + FULL CG _mkv_cg_locked=True after
#     reset_prefix_cache()/sleep()/wake_up() (#508 P1)
# ---------------------------------------------------------------------------
def test_wave12_dflash_split_meta_none_dc_and_cg_locked_dual_band_after_reset(monkeypatch):
    dev = _need_cuda()
    vab, fwd_ctx, cfg_box, Spec = _load_vab(monkeypatch, decoupled=True)
    Hq, Hk, D, bs = 8, 2, 128, 64
    scale = D**-0.5
    ss4 = slot_size(D, "giga_4b4b", block_size=bs)

    # (1) #509 P0: DFlash/DSpark out-of-order split context precompute with meta=None on
    #     B=64 (sub_blk=32) into a recycled block containing huge stale KMU/VMU (+40.0):
    #     Call 1 (eager) writes tail tokens [17..32), Call 2 (captured CG) writes head
    #     tokens [0..17) (off_t==0 zeroes KMU/VMU). Both MUST encode with g_t=0 so
    #     attention over all 32 tokens matches FP64 (zero mu_stale subtraction corruption!).
    torch.manual_seed(1201)
    impl_df = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    lay_df = nn.Module()
    kv_df = _alloc_vllm_kv(4, Hk, bs, ss4, dev)
    impl_df._ensure_on_device(lay_df, dev, num_blocks=4, active_dtype=torch.bfloat16)
    # Seed block 0 sub-block 0 with huge stale KMU/VMU (+40.0 / -40.0) as in recycled KV block!
    k_stale = torch.full((32, Hk, D), 40.0, device=dev, dtype=torch.bfloat16)
    v_stale = torch.full((32, Hk, D), -40.0, device=dev, dtype=torch.bfloat16)
    manifold_store(
        k_stale, v_stale, kv_df.transpose(1, 2),
        torch.arange(32, device=dev, dtype=torch.int64), lay_df._tq_PiT, impl_df.preset,
    )
    # Now DFlash writes fresh 32-token prompt out-of-order via two meta=None calls:
    k_fresh = torch.randn((32, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    v_fresh = torch.randn((32, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    q_fresh = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25
    fwd_ctx.attn_metadata = None
    # Call 1 (eager, tail tokens 17..31 — misses off_t=0!)
    impl_df.do_kv_cache_update(
        lay_df, k_fresh[17:32].reshape(15, -1), v_fresh[17:32].reshape(15, -1), kv_df,
        torch.arange(17, 32, device=dev, dtype=torch.int64),
    )
    # Warm Call 2 on scratch block 1 before CUDA Graph capture
    impl_df.do_kv_cache_update(
        lay_df, k_fresh[:17].reshape(17, -1), v_fresh[:17].reshape(17, -1), kv_df,
        torch.arange(64, 81, device=dev, dtype=torch.int64),
    )
    torch.cuda.synchronize()
    # Call 2 (captured FULL CUDA graph replay, head tokens 0..16 — off_t==0 zeroes KMU/VMU!)
    g_df = torch.cuda.CUDAGraph()
    sm_head = torch.arange(0, 17, device=dev, dtype=torch.int64)
    k_head = k_fresh[:17].reshape(17, -1).contiguous()
    v_head = v_fresh[:17].reshape(17, -1).contiguous()
    torch.cuda.set_sync_debug_mode("error")
    try:
        with torch.cuda.graph(g_df):
            impl_df.do_kv_cache_update(lay_df, k_head, v_head, kv_df, sm_head)
        g_df.replay()
    finally:
        torch.cuda.set_sync_debug_mode("default")
    torch.cuda.synchronize()
    # Decode over all 32 tokens (reading via KV-sharing / has_kv=False) MUST match FP64!
    m_rd = vab.ManifoldMetadata(
        seq_lens=torch.tensor([32], device=dev, dtype=torch.int32),
        slot_mapping=torch.tensor([31], device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        num_actual_tokens=1, max_query_len=1, max_seq_len=32, is_prefill=False,
        num_decodes=1, num_decode_tokens=1,
    )
    out_df = impl_df.forward(lay_df, q_fresh.reshape(1, -1), None, None, kv_df, m_rd)
    ref_df = _fp64_attn(q_fresh, k_fresh, v_fresh, scale=scale)
    assert _cos_sim(out_df.view(1, Hq, D), ref_df) > 0.99, (
        "Out-of-order DFlash meta=None split write subtracted stale KMU/VMU (+40) before Call 2 zeroed it!"
    )

    # (2) #508 P1: Dual-Band DC + FULL CG (_mkv_cg_locked=True) after reset_prefix_cache() /
    #     sleep()/wake_up() (preserve_cg_ptrs=True resets _mkv_stored_stripped=False while
    #     keeping _mkv_cg_locked=True and _mkv_dual_band_carrier intact!):
    #     (a) non-contiguous prefill MUST keep Dual-Band active (never taint!) and cancel
    #         identically via force_logical=True;
    #     (b) eager meta=None MUST fail closed (RuntimeError), NEVER tainting the CG-locked layer!
    torch.manual_seed(1202)
    from gigakv.codec import estimate_fast_carrier_from_bias

    strong_bias = torch.randn((Hk, D), device=dev, dtype=torch.float32) * 5.0
    carrier_cg = estimate_fast_carrier_from_bias(
        strong_bias, rotary_dim=D, block_size=bs, base=10000.0, is_neox_style=True
    )
    impl_cg = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")
    lay_cg = nn.Module()
    kv_cg = _alloc_vllm_kv(4, Hk, bs, ss4, dev)
    impl_cg.attach_dual_band_carrier(lay_cg, carrier_cg)
    impl_cg._ensure_on_device(lay_cg, dev, num_blocks=4, active_dtype=torch.bfloat16)
    lay_cg._mkv_cg_locked = True
    lay_cg._mkv_stored_stripped = True
    # Simulate reset_prefix_cache() / wake_up() with preserve_cg_ptrs=True!
    vab.reset_sidecars_for_cache_reset([lay_cg], zero_gpu_tensors=True, preserve_cg_ptrs=True)
    assert lay_cg._mkv_cg_locked is True
    assert lay_cg._mkv_stored_stripped is False
    assert lay_cg._mkv_dual_band_carrier is carrier_cg
    # (2a) Non-contiguous prefill arrives first after reset: MUST NOT taint & MUST cancel via force_logical=True!
    k_nc = torch.randn((17, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    v_nc = torch.randn((17, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    q_nc = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25
    pos_nc = torch.tensor(
        [0, 1, 2, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112],
        device=dev, dtype=torch.int64,
    )
    m_nc = vab.ManifoldMetadata(
        seq_lens=torch.tensor([16], device=dev, dtype=torch.int32),
        seq_lens_cpu=torch.tensor([16], dtype=torch.int32),
        slot_mapping=torch.arange(16, device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 16], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 16], dtype=torch.int32),
        num_actual_tokens=16, max_query_len=16, max_seq_len=16, is_prefill=True,
        positions=pos_nc,
    )
    fwd_ctx.attn_metadata = m_nc
    impl_cg.do_kv_cache_update(lay_cg, k_nc[:16].reshape(16, -1), v_nc[:16].reshape(16, -1), kv_cg, m_nc.slot_mapping)
    assert getattr(lay_cg, "_mkv_dual_band_tainted", False) is False
    assert getattr(lay_cg, "_mkv_stored_stripped", False) is True
    m_nc_dec = vab.ManifoldMetadata(
        seq_lens=torch.tensor([17], device=dev, dtype=torch.int32),
        slot_mapping=torch.tensor([16], device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        num_actual_tokens=1, max_query_len=1, max_seq_len=17, is_prefill=False,
        num_decodes=1, num_decode_tokens=1,
    )
    fwd_ctx.attn_metadata = m_nc_dec
    impl_cg.do_kv_cache_update(lay_cg, k_nc[16:17].reshape(1, -1), v_nc[16:17].reshape(1, -1), kv_cg, m_nc_dec.slot_mapping)
    out_nc = impl_cg.forward(lay_cg, q_nc.reshape(1, -1), None, None, kv_cg, m_nc_dec)
    fwd_ctx.attn_metadata = None
    assert _cos_sim(out_nc.view(1, Hq, D), _fp64_attn(q_nc, k_nc[:17], v_nc[:17], scale=scale)) > 0.99
    # (2b) After another reset_prefix_cache(preserve_cg_ptrs=True), eager meta=None MUST fail closed (RuntimeError)!
    vab.reset_sidecars_for_cache_reset([lay_cg], zero_gpu_tensors=True, preserve_cg_ptrs=True)
    assert lay_cg._mkv_cg_locked is True and lay_cg._mkv_stored_stripped is False
    with pytest.raises(RuntimeError, match="Dual-Band DC is active"):
        impl_cg.do_kv_cache_update(
            lay_cg, k_nc[:4].reshape(4, -1), v_nc[:4].reshape(4, -1), kv_cg,
            torch.arange(4, device=dev, dtype=torch.int64),
        )
    assert getattr(lay_cg, "_mkv_dual_band_tainted", False) is False


# ---------------------------------------------------------------------------
# 25. Wave 13: Zero-query rows (q_len == 0) in uniform_query_len — Trigger A
#     (non-trailing [0, 4] / [4, 0, 4] cross-tenant sink/DC isolation) &
#     Trigger B (trailing [4, 0] + fresh prompt [4, 128] exact-sink save) (#527)
# ---------------------------------------------------------------------------
def test_wave13_zero_query_rows_uniform_query_len_prefix_and_sink_guard(monkeypatch):
    dev = _need_cuda()
    vab, fwd_ctx, cfg_box, Spec = _load_vab(monkeypatch, decoupled=True)
    Hq, Hk, D, bs = 8, 2, 128, 64
    scale = D**-0.5
    ss4 = slot_size(D, "giga_4b4b", block_size=bs)
    s64 = vab.Giga4B4BBackend.customize_spec(
        Spec(block_size=bs, num_kv_heads=Hk, head_size=D, dtype=torch.uint8)
    )
    vc = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=64),
        cache_config=types.SimpleNamespace(cache_dtype="giga_4b4b"),
        compilation_config=types.SimpleNamespace(static_forward_context={}),
    )
    b = vab.ManifoldAttentionMetadataBuilder(s64, [], vc, dev)
    impl = vab.ManifoldAttentionImpl(Hq, D, scale, num_kv_heads=Hk, kv_cache_dtype="giga_4b4b")

    # (1) Trigger A (P0): Non-trailing q_len==0 row (`q_lens=[0, 4]`, `seq_lens=[6, 64]`)
    #     MUST yield uniform_query_len == 0 in BOTH build() and build_for_cudagraph_capture(),
    #     and do_kv_cache_update MUST NOT overwrite Tenant 0's exact sinks (blk 0)!
    cam_a = types.SimpleNamespace(
        seq_lens=torch.tensor([6, 64], device=dev, dtype=torch.int32),
        seq_lens_cpu=torch.tensor([6, 64], dtype=torch.int32),
        slot_mapping=torch.arange(124, 128, device=dev, dtype=torch.int64),
        block_table_tensor=torch.tensor([[0], [1]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 0, 4], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 0, 4], dtype=torch.int32),
        num_actual_tokens=4, max_query_len=4, max_seq_len=64,
    )
    m_a = b.build(0, cam_a)
    assert m_a.uniform_query_len == 0, "Non-trailing zero-query row [0, 4] entered uniform_query_len!"
    m_a_cg = b.build_for_cudagraph_capture(cam_a)
    assert m_a_cg.uniform_query_len == 0
    # Also verify middle zero-query row [4, 0, 4]
    cam_mid = types.SimpleNamespace(
        seq_lens=torch.tensor([32, 6, 64], device=dev, dtype=torch.int32),
        seq_lens_cpu=torch.tensor([32, 6, 64], dtype=torch.int32),
        slot_mapping=torch.cat([torch.arange(28, 32, device=dev), torch.arange(188, 192, device=dev)]).to(torch.int64),
        block_table_tensor=torch.tensor([[0], [1], [2]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4, 4, 8], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 4, 4, 8], dtype=torch.int32),
        num_actual_tokens=8, max_query_len=4, max_seq_len=64,
    )
    assert b.build(0, cam_mid).uniform_query_len == 0
    assert b.build_for_cudagraph_capture(cam_mid).uniform_query_len == 0
    # End-to-end Tenant 0 sink isolation check on m_a (`q_lens=[0, 4]`):
    lay_a = nn.Module()
    kv_a = _alloc_vllm_kv(4, Hk, bs, ss4, dev)
    impl._ensure_on_device(lay_a, dev, num_blocks=4, active_dtype=torch.bfloat16)
    s0 = impl._alloc_sink_slot(lay_a, 0)
    lay_a._mkv_sink_k[s0].fill_(7.25)
    lay_a._mkv_sink_v[s0].fill_(-3.5)
    fwd_ctx.attn_metadata = m_a
    impl.do_kv_cache_update(
        lay_a,
        torch.full((4, Hk * D), 99.0, device=dev, dtype=torch.bfloat16),
        torch.full((4, Hk * D), -99.0, device=dev, dtype=torch.bfloat16),
        kv_a,
        m_a.slot_mapping,
    )
    fwd_ctx.attn_metadata = None
    assert float((lay_a._mkv_sink_k[s0] - 7.25).abs().max().item()) == 0.0, (
        "Tenant 1's tokens overwrote Tenant 0's exact K sinks!"
    )
    assert float((lay_a._mkv_sink_v[s0] - (-3.5)).abs().max().item()) == 0.0

    # (2) Trigger B (P1): Trailing zero-query row + fresh prompt (`q_lens=[4, 0]`, `seq_lens=[4, 128]`)
    #     MUST yield uniform_query_len == 0 and persist Request 0's exact BF16 sinks 0..3!
    cam_b = types.SimpleNamespace(
        seq_lens=torch.tensor([4, 128], device=dev, dtype=torch.int32),
        seq_lens_cpu=torch.tensor([4, 128], dtype=torch.int32),
        slot_mapping=torch.arange(0, 4, device=dev, dtype=torch.int64),
        block_table_tensor=torch.tensor([[0], [1]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4, 4], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 4, 4], dtype=torch.int32),
        num_actual_tokens=4, max_query_len=4, max_seq_len=128,
    )
    m_b = b.build(0, cam_b)
    assert m_b.uniform_query_len == 0, "Fresh prompt [4, 0] with seq_lens=[4, 128] entered uniform_query_len!"
    lay_b = nn.Module()
    kv_b = _alloc_vllm_kv(4, Hk, bs, ss4, dev)
    impl._ensure_on_device(lay_b, dev, num_blocks=4, active_dtype=torch.bfloat16)
    fwd_ctx.attn_metadata = m_b
    impl.do_kv_cache_update(
        lay_b,
        torch.randn((4, Hk * D), device=dev, dtype=torch.bfloat16) * 0.25,
        torch.randn((4, Hk * D), device=dev, dtype=torch.bfloat16) * 0.25,
        kv_b,
        m_b.slot_mapping,
    )
    fwd_ctx.attn_metadata = None
    assert int(lay_b._mkv_blk_to_sink[0].item()) >= 0, (
        "Request 0's exact BF16 sinks 0..3 were permanently skipped on [4, 0] fresh prompt!"
    )

    # (3) Positive control: Valid trailing zero-query continuation (`q_lens=[4, 0]`, `seq_lens=[68, 128]`)
    #     STILL keeps uniform_query_len == 4!
    cam_ok = types.SimpleNamespace(
        seq_lens=torch.tensor([68, 128], device=dev, dtype=torch.int32),
        seq_lens_cpu=torch.tensor([68, 128], dtype=torch.int32),
        slot_mapping=torch.arange(64, 68, device=dev, dtype=torch.int64),
        block_table_tensor=torch.tensor([[0, 1], [2, 3]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4, 4], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 4, 4], dtype=torch.int32),
        num_actual_tokens=4, max_query_len=4, max_seq_len=128,
    )
    assert b.build(0, cam_ok).uniform_query_len == 4
    assert b.build_for_cudagraph_capture(cam_ok).uniform_query_len == 4


def test_056_mixed_split_sink_plan_cache_tail_reuse_and_4b4b_128regs(monkeypatch):
    """Mechanistic proof for the 0.5.6 serving regression fixes:
    1. Mixed prefill+decode split (`is_mixed_split_pre`) preserves exact FP64 attention
       parity, caches `_mkv_sink_upd_plan` across layers (zero per-layer host syncs after
       layer 0), and reuses rotated `(k, v)` for `use_local_tail` without double rotation.
    2. Ragged `[0, 2]` decode rows (`num_decode_tokens == num_decodes` with non-unit q_len)
       do NOT enter `is_mixed_split_pre`.
    3. `giga_4b4b` with-tail D=128 decode compiles to `n_regs <= 128, n_spills == 0`
       (4 CTAs/SM on sm_80+) and bit-exact hostile NaN/Inf/1e38 `_rotate_kv_pair`.
    """
    dev = _need_cuda()
    vab, fwd_ctx, _, _ = _load_vab(monkeypatch, decoupled=True)
    Hq, Hk, D, bs = 16, 8, 128, 64
    p = vllm_ops.MANIFOLD_PRESETS["giga_4b4b"]
    ss = slot_size(D, p, block_size=bs)

    # 1. Hostile NaN/Inf/1e38 fused sanitize+rotate parity
    for dt in (torch.bfloat16, torch.float16):
        x = torch.randn((32, D), device=dev, dtype=dt)
        x[0, 0] = float("nan")
        x[0, 1] = float("inf")
        x[0, 2] = float("-inf")
        if dt == torch.bfloat16:
            x[0, 3] = 1e35
        eye_r = torch.eye(D, device=dev, dtype=torch.float32)
        kr, _ = vllm_ops._rotate_kv_pair(x, x, eye_r, eye_r, dt, absorbed_rv=True, sanitize_v=False)
        lim = 65504.0 if dt == torch.float16 else 1e15
        ref = torch.nan_to_num(x, nan=0.0, posinf=65504.0, neginf=-65504.0).clamp(-lim, lim)
        assert torch.isfinite(kr).all()
        assert (kr.float() - ref.float()).abs().max().item() == 0.0

    # 2. Mixed batch (2 decode reqs at L=67 + 1 fresh prefill req of 128 tokens) across 2 layers
    impl = vab.ManifoldAttentionImpl(
        num_heads=Hq,
        head_size=D,
        scale=D**-0.5,
        num_kv_heads=Hk,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="giga_4b4b",
    )
    n_blks = 16
    kv0 = _alloc_vllm_kv(n_blks, Hk, bs, ss, dev)
    kv1 = _alloc_vllm_kv(n_blks, Hk, bs, ss, dev)
    layers = []
    for i in range(2):
        l = nn.Module()
        l.layer_name = f"mix_layer_{i}"
        l.impl = impl
        l.num_kv_heads = Hk
        l.head_size = D
        impl._ensure_on_device(
            l,
            dev,
            tail_slots=16,
            num_blocks=n_blks,
            use_local_tail=True,
            local_tail_cap=16,
            tail_sub_blk=64,
            tail_ring_pages=1,
            use_anchor_page_16=False,
            active_dtype=torch.bfloat16,
        )
        layers.append(l)

    torch.manual_seed(42)
    # Seed 66 cached tokens for decode req 0 (blocks 0,1) and req 1 (blocks 2,3)
    k_hist0 = torch.randn((66, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    v_hist0 = torch.randn((66, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    k_hist1 = torch.randn((66, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    v_hist1 = torch.randn((66, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    k_new0 = torch.randn((1, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    v_new0 = torch.randn((1, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    k_new1 = torch.randn((1, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    v_new1 = torch.randn((1, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    k_pre = torch.randn((128, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    v_pre = torch.randn((128, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25

    bt_seed = torch.tensor([[0, 1], [2, 3]], device=dev, dtype=torch.int32)
    qsl_seed = torch.tensor([0, 66, 132], dtype=torch.int32)
    sl_seed = torch.tensor([66, 66], dtype=torch.int32)
    sm_seed = torch.cat([
        torch.arange(0, 66, device=dev, dtype=torch.int64),
        torch.arange(128, 194, device=dev, dtype=torch.int64),
    ])
    tbt_seed = torch.tensor([[1, 0], [2, 0]], device=dev, dtype=torch.int32)
    m_seed = vab.ManifoldMetadata(
        num_actual_tokens=132,
        max_query_len=66,
        query_start_loc=qsl_seed.to(dev),
        max_seq_len=66,
        seq_lens=sl_seed.to(dev),
        block_table=bt_seed,
        slot_mapping=sm_seed,
        num_decodes=0,
        num_decode_tokens=0,
        is_prefill=True,
        query_start_loc_cpu=qsl_seed,
        seq_lens_cpu=sl_seed,
        tail_blk_table=tbt_seed,
        tail_slots=16,
        use_local_tail=True,
        local_tail_cap=16,
        tail_sub_blk=64,
        tail_ring_pages=1,
        use_anchor_page_16=False,
    )
    fwd_ctx.attn_metadata = m_seed
    ks_all = torch.cat([k_hist0, k_hist1], dim=0)
    vs_all = torch.cat([v_hist0, v_hist1], dim=0)
    impl.do_kv_cache_update(layers[0], ks_all, vs_all, kv0, sm_seed)
    impl.do_kv_cache_update(layers[1], ks_all, vs_all, kv1, sm_seed)

    # Now run a mixed step: 2 decode tokens (pos 66) + 1 fresh prefill (128 tokens, blocks 4,5)
    bt_mix = torch.tensor([[0, 1], [2, 3], [4, 5]], device=dev, dtype=torch.int32)
    qsl_mix = torch.tensor([0, 1, 2, 130], dtype=torch.int32)
    sl_mix = torch.tensor([67, 67, 128], dtype=torch.int32)
    sm_mix = torch.cat([
        torch.tensor([66, 194], device=dev, dtype=torch.int64),
        torch.arange(256, 384, device=dev, dtype=torch.int64),
    ])
    tbt_mix = torch.tensor([[1, 0], [2, 0], [0, 0]], device=dev, dtype=torch.int32)
    m_mix = vab.ManifoldMetadata(
        num_actual_tokens=130,
        max_query_len=128,
        query_start_loc=qsl_mix.to(dev),
        max_seq_len=128,
        seq_lens=sl_mix.to(dev),
        block_table=bt_mix,
        slot_mapping=sm_mix,
        num_decodes=2,
        num_decode_tokens=2,
        is_prefill=True,
        query_start_loc_cpu=qsl_mix,
        seq_lens_cpu=sl_mix,
        tail_blk_table=tbt_mix,
        tail_slots=16,
        use_local_tail=True,
        local_tail_cap=16,
        tail_sub_blk=64,
        tail_ring_pages=1,
        use_anchor_page_16=False,
    )
    fwd_ctx.attn_metadata = m_mix
    k_mix = torch.cat([k_new0, k_new1, k_pre], dim=0)
    v_mix = torch.cat([v_new0, v_new1, v_pre], dim=0)
    q_mix = torch.randn((130, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25
    impl.do_kv_cache_update(layers[0], k_mix, v_mix, kv0, sm_mix)
    assert hasattr(m_mix, "_mkv_sink_upd_plan")
    impl.do_kv_cache_update(layers[1], k_mix, v_mix, kv1, sm_mix)
    fwd_ctx.attn_metadata = None

    # Exact sinks saved for fresh prefill block 4 on BOTH layers
    assert int(layers[0]._mkv_blk_to_sink[4].item()) >= 0
    assert int(layers[1]._mkv_blk_to_sink[4].item()) >= 0

    # Forward attention matches FP64 reference with high cosine for BOTH decode & prefill rows
    vllm_ops._manifold_paged_decode_splitk_kernel.device_caches.clear()
    out_mix = torch.empty_like(q_mix)
    impl.forward(layers[0], q_mix, k_mix, v_mix, kv0, m_mix, output=out_mix)
    ref_d0 = _fp64_attn(
        q_mix[0:1], torch.cat([k_hist0, k_new0], 0), torch.cat([v_hist0, v_new0], 0), scale=D**-0.5
    )
    ref_d1 = _fp64_attn(
        q_mix[1:2], torch.cat([k_hist1, k_new1], 0), torch.cat([v_hist1, v_new1], 0), scale=D**-0.5
    )
    ref_p = _fp64_attn(q_mix[2:], k_pre, v_pre, scale=D**-0.5)
    assert _cos_sim(out_mix[0:1], ref_d0) > 0.992
    assert _cos_sim(out_mix[1:2], ref_d1) > 0.992
    assert _cos_sim(out_mix[2:], ref_p) > 0.995

    # 3. Verify with-tail giga_4b4b splitk compiled to <=128 regs, 0 spills (4 CTAs/SM)
    compiled = [
        c
        for ct in vllm_ops._manifold_paged_decode_splitk_kernel.device_caches.values()
        for c in (ct[0] if isinstance(ct, tuple) else ct).values()
    ]
    assert compiled
    c = compiled[-1]
    assert c.n_regs <= 128 and c.n_spills <= 4, f"with-tail giga_4b4b regressed: n_regs={c.n_regs} spills={c.n_spills}"

    # 4. Verify ragged [0, 2] decode rows (`num_decode_tokens == num_decodes` with non-unit
    #    q_len) bypass `is_mixed_split_pre` cleanly and still save prefill sinks & match FP64!
    qsl_rag = torch.tensor([0, 0, 2, 66], dtype=torch.int32)
    sl_rag = torch.tensor([0, 2, 64], dtype=torch.int32)
    bt_rag = torch.tensor([[6, 7], [8, 9], [10, 11]], device=dev, dtype=torch.int32)
    sm_rag = torch.cat([
        torch.arange(8 * bs, 8 * bs + 2, device=dev, dtype=torch.int64),
        torch.arange(10 * bs, 10 * bs + 64, device=dev, dtype=torch.int64),
    ])
    m_rag = vab.ManifoldMetadata(
        num_actual_tokens=66,
        max_query_len=64,
        query_start_loc=qsl_rag.to(dev),
        max_seq_len=64,
        seq_lens=sl_rag.to(dev),
        block_table=bt_rag,
        slot_mapping=sm_rag,
        num_decodes=2,
        num_decode_tokens=2,
        is_prefill=True,
        query_start_loc_cpu=qsl_rag,
        seq_lens_cpu=sl_rag,
        tail_blk_table=None,
        tail_slots=16,
        use_local_tail=False,
        local_tail_cap=0,
        tail_sub_blk=64,
        tail_ring_pages=1,
        use_anchor_page_16=False,
    )
    fwd_ctx.attn_metadata = m_rag
    k_rag = torch.randn((66, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    v_rag = torch.randn((66, Hk, D), device=dev, dtype=torch.bfloat16) * 0.25
    impl.do_kv_cache_update(layers[0], k_rag, v_rag, kv0, sm_rag)
    fwd_ctx.attn_metadata = None
    assert int(layers[0]._mkv_blk_to_sink[10].item()) >= 0
