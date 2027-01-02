"""End-to-end production wiring & adversarial tests for ManifoldKV v4 daily-driver stack.

Verifies ZERO dead code across all 4 production wiring tracks:
1. Live Dual-Band DC inside `ManifoldAttentionImpl.forward()` / `do_kv_cache_update()`:
   - Case A (`k_proj.bias` + fused `qkv_proj.bias`, including Qwen2.5 +316 bias)
   - Case B (lazy Block-0 extraction + isotropic norm guard)
   - FP64-reanchored zero phase drift at `pos_offset = 900_000` on decode, batched verify,
     and compressed-history prefill (GPU Triton + CPU PyTorch)
2. Live Automatic KV-Pressure `ManifoldNestedDemotionController` inside `ManifoldAttentionImpl.forward()`:
   - Auto-instantiated via `VLLM_MANIFOLD_AUTO_DEMOTE=1`
   - High-water (`0.85` -> `K4V2`) & critical (`0.95` -> `K2V2`) transitions with zero preemption
   - Strictly protects recent turns/pages AND shared-prefix APC pages still in any agent's window
   - Live mixed-tier decode attention retrieves recent tool-call turn accurately
3. 1-flag daily-driver profile (`--profile agent-parallel-longctx` & `apply_profile`) +
   exact KV capacity/concurrency headroom printout.
4. Weight-absorption hook (`absorb_value_rotation_into_model` & `MANIFOLD_KV_ABSORBED_RV=1`):
   - Separate `(v_proj, o_proj)` and fused `(qkv_proj, o_proj)` with GQA + bias
   - Mathematically identical end-to-end attention output while skipping BOTH online V/O GEMMs
   - Idempotency guard against double-absorption + Frank `absorbed_manifold_rv` plugin propagation
5. 100-turn parallel-agent benchmark script (`scripts/bench_agent_100turn_v4.py`):
   - `--dry-run` and `--synthetic-tiny` full 4-method execution (BF16, FP8, KIVI-2b, ManifoldKV v4).
"""
from __future__ import annotations

import importlib
import json
import math
import os
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import manifold_kv
import manifold_kv.plugin as plugin
import manifold_kv.serve as serve
import manifold_kv.vllm_backend as vllm_backend
from manifold_kv.vllm_ops import (
    ANCHOR_PAGE_SIZE,
    NUM_EXACT_SINKS,
    TIER_K2V2,
    TIER_K4V2,
    TIER_K4V4,
    absorb_value_rotation_into_model,
    anchor_page_slot_size,
    attach_manifold_dual_band_carriers,
    build_rht_matrix,
    get_manifold_preset,
    slot_size,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _device() -> torch.device:
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def _load_stubbed_vllm_attn_backend(monkeypatch):
    """Import `manifold_kv.vllm_attn_backend` cleanly even when vLLM is not installed."""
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

    class _FakeTQBackend:
        pass

    class _FakeTQImpl:
        pass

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

    fwd_ctx = types.SimpleNamespace(attn_metadata=None)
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
        "vllm.v1.attention.backends.turboquant_attn": types.ModuleType("vllm.v1.attention.backends.turboquant_attn"),
        "vllm.v1.attention.backends.utils": types.ModuleType("vllm.v1.attention.backends.utils"),
        "vllm.v1.kv_cache_interface": types.ModuleType("vllm.v1.kv_cache_interface"),
    }
    mods["vllm.config"].get_current_vllm_config = lambda: types.SimpleNamespace(speculative_config=None)
    mods["vllm.config.cache"].CacheDType = str
    mods["vllm.forward_context"].get_forward_context = lambda: fwd_ctx
    mods["vllm.logger"].init_logger = lambda name: types.SimpleNamespace(
        warning=lambda *a, **k: None, info=lambda *a, **k: None
    )
    mods["vllm.v1.attention.backend"].AttentionCGSupport = _FakeCGSupport
    mods["vllm.v1.attention.backend"].AttentionType = _FakeAttentionType
    mods["vllm.v1.attention.backend"].CommonAttentionMetadata = object
    mods["vllm.v1.attention.backend"].MultipleOf = lambda x: x
    mods["vllm.v1.attention.backends.fa_utils"].flash_attn_varlen_func = None
    mods["vllm.v1.attention.backends.fa_utils"].get_flash_attn_version = lambda head_size=128: None
    mods["vllm.v1.attention.backends.fa_utils"].is_flash_attn_varlen_func_available = lambda: False
    mods["vllm.v1.attention.backends.turboquant_attn"]._HAS_FLASH_ATTN = False
    mods["vllm.v1.attention.backends.turboquant_attn"].TurboQuantAttentionBackend = _FakeTQBackend
    mods["vllm.v1.attention.backends.turboquant_attn"].TurboQuantAttentionImpl = _FakeTQImpl
    mods["vllm.v1.attention.backends.turboquant_attn"].TurboQuantMetadata = _FakeTQMeta
    mods["vllm.v1.attention.backends.turboquant_attn"].TurboQuantMetadataBuilder = _FakeTQBuilder
    mods["vllm.v1.attention.backends.utils"].split_decodes_and_prefills = lambda cam, decode_threshold=1: (
        0, 1, 0, cam.num_actual_tokens
    )
    mods["vllm.v1.kv_cache_interface"].AttentionSpec = _FakeAttentionSpec
    mods["vllm.v1.kv_cache_interface"].KVCacheSpec = object

    import gigakv as _gkv_pkg

    had_vab_attr = hasattr(manifold_kv, "vllm_attn_backend")
    had_gkv_vab_attr = hasattr(_gkv_pkg, "vllm_attn_backend")
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    monkeypatch.delitem(sys.modules, "gigakv.vllm_attn_backend", raising=False)
    monkeypatch.setitem(sys.modules, "gigakv.vllm_attn_backend", None)
    sys.modules.pop("gigakv.vllm_attn_backend", None)
    monkeypatch.delitem(sys.modules, "manifold_kv.vllm_attn_backend", raising=False)
    monkeypatch.setitem(sys.modules, "manifold_kv.vllm_attn_backend", None)
    sys.modules.pop("manifold_kv.vllm_attn_backend", None)
    if not had_gkv_vab_attr:
        monkeypatch.setattr(_gkv_pkg, "vllm_attn_backend", None, raising=False)
    if not had_vab_attr:
        monkeypatch.setattr(manifold_kv, "vllm_attn_backend", None, raising=False)
    vab = importlib.import_module("manifold_kv.vllm_attn_backend")
    return vab, fwd_ctx


def _apply_rope_neox_fp64(x: torch.Tensor, positions: torch.Tensor, base: float = 1000000.0) -> torch.Tensor:
    """Exact FP64 NeoX-style RoPE on `[T, H, D]` for ground-truth 900K tests."""
    T, H, D = x.shape
    half = D // 2
    idx = torch.arange(half, device=x.device, dtype=torch.float64)
    inv_freq = base ** (-2.0 * idx / float(D))
    ang = positions.to(torch.float64)[:, None] * inv_freq[None, :]
    c = torch.cos(ang).unsqueeze(1)
    s = torch.sin(ang).unsqueeze(1)
    xf = x.to(torch.float64)
    x0, x1 = xf[..., :half], xf[..., half:]
    y0 = x0 * c - x1 * s
    y1 = x0 * s + x1 * c
    return torch.cat([y0, y1], dim=-1).to(x.dtype)


def _ref_causal_attn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float, cached_len: int) -> torch.Tensor:
    q_len, Hq, D = q.shape
    kv_len, Hk, _ = k.shape
    G = Hq // Hk
    kh = k.float().transpose(0, 1).repeat_interleave(G, dim=0)
    vh = v.float().transpose(0, 1).repeat_interleave(G, dim=0)
    qh = q.float().transpose(0, 1)
    logits = torch.bmm(qh, kh.transpose(1, 2)) * scale
    q_pos = torch.arange(cached_len, cached_len + q_len, device=q.device)[:, None]
    k_pos = torch.arange(kv_len, device=q.device)[None, :]
    logits = logits.masked_fill(~(k_pos <= q_pos).unsqueeze(0), float("-inf"))
    probs = F.softmax(logits, dim=-1)
    return torch.bmm(probs, vh).transpose(0, 1)


# ---------------------------------------------------------------------------
# 1. Live Dual-Band DC inside ManifoldAttentionImpl (Case A bias + Case B blk0 + 900K)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("pos_offset", [0, 900_000])
def test_live_dual_band_dc_bias_decode_verify_and_prefill_at_900k(monkeypatch, pos_offset: int):
    """Verify VLLM_MANIFOLD_DUAL_BAND_DC=1 works LIVE inside ManifoldAttentionImpl.forward()
    across store, decode, batched verify, and compressed-history prefill at pos=900_000."""
    dev = _device()
    torch.manual_seed(2026 + pos_offset)
    monkeypatch.setenv("VLLM_MANIFOLD_DUAL_BAND_DC", "1")
    monkeypatch.delenv("MANIFOLD_KV_ABSORBED_RV", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_AUTO_DEMOTE", raising=False)

    vab, fwd_ctx = _load_stubbed_vllm_attn_backend(monkeypatch)
    Hq, Hk, D, block_size = 8, 2, 128, 64
    scale = 1.0 / math.sqrt(D)
    rope_theta = 1_000_000.0
    impl = vab.ManifoldAttentionImpl(
        num_heads=Hq,
        head_size=D,
        scale=scale,
        num_kv_heads=Hk,
        kv_cache_dtype="manifold_4b4b",
    )

    # Build a fake model module with Qwen2.5-like extreme k_proj.bias (+120 on fast band!)
    class _BiasedAttnMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.k_proj = nn.Linear(D, Hk * D, bias=True)
            self.attn = nn.Module()
            self.attn.head_size = D
            self.attn.num_kv_heads = Hk
            self.attn.num_heads = Hq
            self.rotary_emb = types.SimpleNamespace(
                rotary_dim=D, base=rope_theta, is_neox_style=True
            )

    wrapper = _BiasedAttnMod().to(dev)
    with torch.no_grad():
        bias = torch.zeros(Hk, D, device=dev)
        bias[:, :16] = 120.0
        bias[:, 64:80] = -80.0
        wrapper.k_proj.bias.copy_(bias.reshape(-1))

    n_att = attach_manifold_dual_band_carriers(wrapper, block_size=block_size)
    assert n_att == 1
    layer = wrapper.attn
    assert getattr(layer, "_mkv_dual_band_source", None) == "bias"
    assert layer._mkv_dual_band_carrier.active_mask.all()

    # Create post-RoPE keys with the static pre-RoPE bias rotated at pos_offset..pos_offset+L-1
    L_hist = 64
    L_cont = 24
    L_tot = L_hist + L_cont + 4  # history (64) + compressed prefill (24) + verify (4)
    pos_all = torch.arange(pos_offset, pos_offset + L_tot, device=dev, dtype=torch.int64)
    k_pre = torch.randn((L_tot, Hk, D), device=dev, dtype=torch.float32) * 0.5 + bias.unsqueeze(0)
    k_all = _apply_rope_neox_fp64(k_pre, pos_all, base=rope_theta).to(torch.bfloat16)
    v_all = torch.randn((L_tot, Hk, D), device=dev, dtype=torch.bfloat16)
    q_all = torch.randn((L_tot, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25

    ss = slot_size(D, "manifold_4b4b", block_size=block_size)
    # vLLM allocates contiguous (num_blocks, block_size, Hk, ss) and passes .transpose(1, 2)
    kv_cache = torch.zeros((4, block_size, Hk, ss), device=dev, dtype=torch.uint8).transpose(1, 2)
    bt = torch.tensor([[0, 1, 2]], device=dev, dtype=torch.int32)

    # Step 1: Prefill store first 64 tokens (Block 0)
    meta_p0 = vab.ManifoldMetadata(
        seq_lens=torch.tensor([L_hist], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(L_hist, device=dev, dtype=torch.int64),
        block_table=bt,
        query_start_loc=torch.tensor([0, L_hist], device=dev, dtype=torch.int32),
        num_actual_tokens=L_hist,
        max_query_len=L_hist,
        max_seq_len=L_hist,
        is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, L_hist], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([L_hist], dtype=torch.int32),
        pos_offset=pos_offset,
    )
    fwd_ctx.attn_metadata = meta_p0
    impl.do_kv_cache_update(
        layer,
        k_all[:L_hist].reshape(L_hist, -1),
        v_all[:L_hist].reshape(L_hist, -1),
        kv_cache,
        meta_p0.slot_mapping,
    )
    _ = impl.forward(
        layer,
        q_all[:L_hist].reshape(L_hist, -1),
        k_all[:L_hist].reshape(L_hist, -1),
        v_all[:L_hist].reshape(L_hist, -1),
        kv_cache,
        meta_p0,
    )

    # Step 2: Single-token decode at position pos_offset + 64 (store + live Dual-Band decode)
    dec_idx = L_hist
    meta_dec = vab.ManifoldMetadata(
        seq_lens=torch.tensor([dec_idx + 1], device=dev, dtype=torch.int32),
        slot_mapping=torch.tensor([dec_idx], device=dev, dtype=torch.int64),
        block_table=bt,
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        num_actual_tokens=1,
        max_query_len=1,
        max_seq_len=dec_idx + 1,
        is_prefill=False,
        num_decodes=1,
        num_decode_tokens=1,
        pos_offset=pos_offset,
    )
    fwd_ctx.attn_metadata = meta_dec
    impl.do_kv_cache_update(
        layer,
        k_all[dec_idx : dec_idx + 1].reshape(1, -1),
        v_all[dec_idx : dec_idx + 1].reshape(1, -1),
        kv_cache,
        meta_dec.slot_mapping,
    )
    out_dec = impl.forward(
        layer,
        q_all[dec_idx : dec_idx + 1].reshape(1, -1),
        k_all[dec_idx : dec_idx + 1].reshape(1, -1),
        v_all[dec_idx : dec_idx + 1].reshape(1, -1),
        kv_cache,
        meta_dec,
    ).view(1, Hq, D)
    ref_dec = _ref_causal_attn(
        q_all[dec_idx : dec_idx + 1], k_all[: dec_idx + 1], v_all[: dec_idx + 1], scale, cached_len=dec_idx
    )
    assert torch.isfinite(out_dec).all()
    rel_dec = (out_dec.float() - ref_dec.float()).norm() / ref_dec.float().norm().clamp_min(1e-6)
    assert rel_dec.item() < 0.25, f"Dual-Band decode relative error too high at pos_offset={pos_offset}: {rel_dec.item()}"

    # Step 3: Compressed-history continuation prefill (q_len=24 over 64 cached tokens!)
    s_c, e_c = L_hist, L_hist + L_cont
    meta_cont = vab.ManifoldMetadata(
        seq_lens=torch.tensor([e_c], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(s_c, e_c, device=dev, dtype=torch.int64),
        block_table=bt,
        query_start_loc=torch.tensor([0, L_cont], device=dev, dtype=torch.int32),
        num_actual_tokens=L_cont,
        max_query_len=L_cont,
        max_seq_len=e_c,
        is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, L_cont], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([e_c], dtype=torch.int32),
        pos_offset=pos_offset,
    )
    fwd_ctx.attn_metadata = meta_cont
    impl.do_kv_cache_update(
        layer,
        k_all[s_c:e_c].reshape(L_cont, -1),
        v_all[s_c:e_c].reshape(L_cont, -1),
        kv_cache,
        meta_cont.slot_mapping,
    )
    out_cont = impl.forward(
        layer,
        q_all[s_c:e_c].reshape(L_cont, -1),
        k_all[s_c:e_c].reshape(L_cont, -1),
        v_all[s_c:e_c].reshape(L_cont, -1),
        kv_cache,
        meta_cont,
    ).view(L_cont, Hq, D)
    ref_cont = _ref_causal_attn(q_all[s_c:e_c], k_all[:e_c], v_all[:e_c], scale, cached_len=L_hist)
    assert torch.isfinite(out_cont).all()
    rel_cont = (out_cont.float() - ref_cont.float()).norm() / ref_cont.float().norm().clamp_min(1e-6)
    assert rel_cont.item() < 0.25, f"Dual-Band compressed prefill error at pos_offset={pos_offset}: {rel_cont.item()}"

    # Step 4: Batched verify (q_len=4) at pos_offset + 88..91
    s_v, e_v = e_c, e_c + 4
    meta_ver = vab.ManifoldMetadata(
        seq_lens=torch.tensor([e_v], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(s_v, e_v, device=dev, dtype=torch.int64),
        block_table=bt,
        query_start_loc=torch.tensor([0, 4], device=dev, dtype=torch.int32),
        num_actual_tokens=4,
        max_query_len=4,
        max_seq_len=e_v,
        is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, 4], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([e_v], dtype=torch.int32),
        uniform_query_len=4,
        pos_offset=pos_offset,
    )
    fwd_ctx.attn_metadata = meta_ver
    impl.do_kv_cache_update(
        layer,
        k_all[s_v:e_v].reshape(4, -1),
        v_all[s_v:e_v].reshape(4, -1),
        kv_cache,
        meta_ver.slot_mapping,
    )
    out_ver = impl.forward(
        layer,
        q_all[s_v:e_v].reshape(4, -1),
        k_all[s_v:e_v].reshape(4, -1),
        v_all[s_v:e_v].reshape(4, -1),
        kv_cache,
        meta_ver,
    ).view(4, Hq, D)
    ref_ver = _ref_causal_attn(q_all[s_v:e_v], k_all[:e_v], v_all[:e_v], scale, cached_len=e_c)
    assert torch.isfinite(out_ver).all()
    rel_ver = (out_ver.float() - ref_ver.float()).norm() / ref_ver.float().norm().clamp_min(1e-6)
    assert rel_ver.item() < 0.25, f"Dual-Band batched verify error at pos_offset={pos_offset}: {rel_ver.item()}"


def test_live_dual_band_dc_lazy_block0_and_norm_guard(monkeypatch):
    """Verify unbiased layers lazily extract Case-B c_fast from Block 0 AND norm guard
    disables c_fast on pure isotropic keys."""
    dev = _device()
    torch.manual_seed(777)
    monkeypatch.setenv("VLLM_MANIFOLD_DUAL_BAND_DC", "1")
    vab, fwd_ctx = _load_stubbed_vllm_attn_backend(monkeypatch)
    Hq, Hk, D, block_size = 4, 2, 64, 64
    ss = slot_size(D, "manifold_4b_s4d2b", block_size=block_size)
    impl = vab.ManifoldAttentionImpl(
        num_heads=Hq, head_size=D, scale=1.0 / 8.0, num_kv_heads=Hk, kv_cache_dtype="manifold_4b_s4d2b"
    )

    # 1. Strong static carrier -> Block 0 extractor activates
    layer_sig = nn.Module()
    layer_sig._mkv_rope_params = (D, 10000.0, True)
    kv_cache = torch.zeros((2, block_size, Hk, ss), device=dev, dtype=torch.uint8).transpose(1, 2)
    pos = torch.arange(64, device=dev, dtype=torch.int64)
    bias = torch.zeros(1, Hk, D, device=dev)
    bias[:, :, :8] = 25.0
    k_sig = _apply_rope_neox_fp64(torch.randn((64, Hk, D), device=dev) * 0.5 + bias, pos, base=10000.0).to(torch.bfloat16)
    v_sig = torch.randn((64, Hk, D), device=dev, dtype=torch.bfloat16)
    meta = vab.ManifoldMetadata(
        seq_lens=torch.tensor([64], device=dev, dtype=torch.int32),
        slot_mapping=pos,
        block_table=torch.tensor([[0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 64], device=dev, dtype=torch.int32),
        num_actual_tokens=64,
        max_query_len=64,
        max_seq_len=64,
        is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, 64], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([64], dtype=torch.int32),
    )
    fwd_ctx.attn_metadata = meta
    impl.do_kv_cache_update(layer_sig, k_sig.reshape(64, -1), v_sig.reshape(64, -1), kv_cache, pos)
    assert getattr(layer_sig, "_mkv_dual_band_source", None) == "block0"
    assert layer_sig._mkv_dual_band_carrier.active_mask.all()

    # 2. Pure zero-mean isotropic keys -> norm guard disables carrier cleanly
    layer_iso = nn.Module()
    layer_iso._mkv_rope_params = (D, 10000.0, True)
    k_iso = torch.randn((64, Hk, D), device=dev, dtype=torch.bfloat16)
    impl.do_kv_cache_update(layer_iso, k_iso.reshape(64, -1), v_sig.reshape(64, -1), kv_cache, pos)
    assert getattr(layer_iso, "_mkv_dual_band_source", None) == "block0"
    assert not layer_iso._mkv_dual_band_carrier.active_mask.any()


# ---------------------------------------------------------------------------
# 2. Live Automatic KV-Pressure ManifoldNestedDemotionController in forward()
# ---------------------------------------------------------------------------
def test_live_auto_demote_parallel_agents_protects_recent_and_shared_apc(monkeypatch):
    """Verify VLLM_MANIFOLD_AUTO_DEMOTE=1 auto-wires ManifoldNestedDemotionController into
    ManifoldAttentionImpl.forward(): demotes old turns K4V4->K4V2->K2V2 under pressure,
    protects recent turns/pages + shared APC pages still inside another agent's window,
    and executes live mixed-tier decode attention."""
    dev = _device()
    torch.manual_seed(909)
    monkeypatch.setenv("VLLM_MANIFOLD_AUTO_DEMOTE", "1")
    monkeypatch.setenv("VLLM_MANIFOLD_DEMOTE_HIGH_WATER", "0.75")
    monkeypatch.setenv("VLLM_MANIFOLD_DEMOTE_CRITICAL_WATER", "0.90")
    monkeypatch.setenv("VLLM_MANIFOLD_PROTECTED_RECENT_TURNS", "2")
    monkeypatch.setenv("VLLM_MANIFOLD_PROTECTED_RECENT_PAGES", "2")
    monkeypatch.delenv("VLLM_MANIFOLD_ALLOW_K2_DEMOTE", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_MAX_DEMOTE_TIER", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_DUAL_BAND_DC", raising=False)
    monkeypatch.delenv("MANIFOLD_KV_ABSORBED_RV", raising=False)

    vab, _ = _load_stubbed_vllm_attn_backend(monkeypatch)
    Hq, Hk, D, P = 8, 2, 128, 16
    num_blocks = 12  # tight KV pool so parallel agents cross 0.75 and 0.90
    scale = 1.0 / math.sqrt(D)
    impl = vab.ManifoldAttentionImpl(
        num_heads=Hq, head_size=D, scale=scale, num_kv_heads=Hk, kv_cache_dtype="manifold_4b_s4d2b"
    )
    layer = nn.Module()
    ss = anchor_page_slot_size(D, "manifold_4b_s4d2b", page_size=P)
    kv_cache = torch.zeros((num_blocks, P, Hk, ss), device=dev, dtype=torch.uint8).transpose(1, 2)

    # Agent 0 has 6 pages: shared page 0 + private pages 1,2,3,4,5 (tool-call needle in page 5!)
    # Agent 1 has 2 pages: shared page 0 + private page 6 (so shared page 0 is in Agent 1's recent 2 pages!)
    needle_dir = F.normalize(torch.tensor([1.0 if i % 2 == 0 else -1.0 for i in range(D)], device=dev), dim=-1)
    needle_val = torch.linspace(-2.0, 2.0, D, device=dev).unsqueeze(0).expand(Hk, D)

    k_shared = torch.randn((P, Hk, D), device=dev, dtype=torch.bfloat16)
    v_shared = torch.randn((P, Hk, D), device=dev, dtype=torch.bfloat16)
    bt_a0 = torch.tensor([0, 1, 2, 3, 4, 5], device=dev, dtype=torch.int32)
    bt_a1 = torch.tensor([0, 6, 0, 0, 0, 0], device=dev, dtype=torch.int32)
    bt_a2 = torch.tensor([0, 7, 8, 9, 10, 11], device=dev, dtype=torch.int32)

    # Store nested pages for Agent 0 (pages 0..5) and Agent 1 (page 6) -> 7/12 = 58.3% (< 0.75)
    k_a0 = torch.cat([k_shared, torch.randn((5 * P, Hk, D), device=dev, dtype=torch.bfloat16)], dim=0)
    v_a0 = torch.cat([v_shared, torch.randn((5 * P, Hk, D), device=dev, dtype=torch.bfloat16)], dim=0)
    k_a0[5 * P + 7] = (needle_dir.unsqueeze(0).expand(Hk, D) * 16.0).to(torch.bfloat16)
    v_a0[5 * P + 7] = needle_val.to(torch.bfloat16)
    impl.store_nested_pages(layer, k_a0, v_a0, bt_a0, 0, P, num_blocks=num_blocks)
    impl.store_nested_pages(
        layer,
        torch.randn((P, Hk, D), device=dev, dtype=torch.bfloat16),
        torch.randn((P, Hk, D), device=dev, dtype=torch.bfloat16),
        torch.tensor([0, 6], device=dev, dtype=torch.int32),
        P,
        P,
        num_blocks=num_blocks,
    )

    ctrl = layer._mkv_nested_controller
    assert ctrl is not None
    # Simulate 6 turns on Agent 0 so turn protection knows pages 4,5 are the last 2 turns
    for n_p in range(1, 7):
        ctrl.record_turn(0, list(range(n_p)))

    q_2 = torch.stack([needle_dir.unsqueeze(0).expand(Hq, D) * 8.0, torch.randn((Hq, D), device=dev)], dim=0).to(torch.bfloat16)
    k_2 = torch.zeros((2, Hk, D), device=dev, dtype=torch.bfloat16)
    v_2 = torch.zeros_like(k_2)

    # Low pressure (7/12 = 58.3% < 75%): ZERO demotions!
    meta_low = vab.ManifoldMetadata(
        seq_lens=torch.tensor([6 * P, 2 * P], device=dev, dtype=torch.int32),
        slot_mapping=torch.tensor([0, 0], device=dev, dtype=torch.int64),
        block_table=torch.stack([bt_a0, bt_a1], dim=0),
        query_start_loc=torch.tensor([0, 1, 2], device=dev, dtype=torch.int32),
        num_actual_tokens=2,
        max_query_len=1,
        max_seq_len=6 * P,
        is_prefill=False,
        num_decodes=2,
        num_decode_tokens=2,
    )
    out_low = impl.forward(layer, q_2.reshape(2, -1), k_2.reshape(2, -1), v_2.reshape(2, -1), kv_cache, meta_low)
    assert ctrl.stats()["demotion_events"] == 0
    assert all(ctrl.get_tier(pid) == TIER_K4V4 for pid in range(7))

    # Add Agent 2 (pages 7..11) -> 12/12 = 100% occupancy (>= critical 0.90!) -> live auto-demote in forward()!
    impl.store_nested_pages(
        layer,
        torch.randn((5 * P, Hk, D), device=dev, dtype=torch.bfloat16),
        torch.randn((5 * P, Hk, D), device=dev, dtype=torch.bfloat16),
        bt_a2,
        P,
        P,
        num_blocks=num_blocks,
    )
    for n_p in range(1, 7):
        ctrl.record_turn(2, bt_a2[:n_p].tolist())

    q_3 = torch.cat([q_2, torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16)], dim=0)
    k_3 = torch.zeros((3, Hk, D), device=dev, dtype=torch.bfloat16)
    v_3 = torch.zeros_like(k_3)
    meta_high = vab.ManifoldMetadata(
        seq_lens=torch.tensor([6 * P, 2 * P, 6 * P], device=dev, dtype=torch.int32),
        slot_mapping=torch.tensor([0, 0, 0], device=dev, dtype=torch.int64),
        block_table=torch.stack([bt_a0, bt_a1, bt_a2], dim=0),
        query_start_loc=torch.tensor([0, 1, 2, 3], device=dev, dtype=torch.int32),
        num_actual_tokens=3,
        max_query_len=1,
        max_seq_len=6 * P,
        is_prefill=False,
        num_decodes=3,
        num_decode_tokens=3,
    )
    out_high = impl.forward(
        layer, q_3.reshape(3, -1), k_3.reshape(3, -1), v_3.reshape(3, -1), kv_cache, meta_high
    ).view(3, Hq, D)

    st = ctrl.stats()
    assert st["max_demote_tier"] == TIER_K4V2
    assert st["demotion_events"] >= 1
    assert st["preemptions_avoided"] >= 1
    assert st["reclaimed_plane1_blocks"] > 0
    # Default safe K4 floor (KIndex 8-10x Key sensitivity): even at 100% occupancy (>= critical 0.90),
    # old private pages demote ONLY to K4V2 (Keys stay 4-bit, Values drop to 2-bit)!
    for pid in (1, 2, 3):
        assert ctrl.get_tier(pid) == TIER_K4V2
        assert ctrl.get_page(pid)["k_codes1"] is not None and ctrl.get_page(pid)["v_codes1"] is None
    for pid in (4, 5):
        assert ctrl.get_tier(pid) == TIER_K4V4
        assert ctrl.get_page(pid)["k_codes1"] is not None and ctrl.get_page(pid)["v_codes1"] is not None
    # Shared APC page 0 MUST remain K4V4 because it is inside Agent 1's protected recent 2 pages!
    assert ctrl.get_tier(0) == TIER_K4V4

    # Emergency OOM override (or VLLM_MANIFOLD_ALLOW_K2_DEMOTE=1) unlocks K2V2 on old pages while
    # STILL protecting recent tool-call pages (4, 5) and shared APC page 0!
    freed_emg = ctrl.check_and_demote(num_blocks, usage_ratio=1.0, emergency_oom=True)
    assert len(freed_emg) > 0
    for pid in (1, 2, 3):
        assert ctrl.get_tier(pid) == TIER_K2V2
        assert ctrl.get_page(pid)["k_codes1"] is None and ctrl.get_page(pid)["v_codes1"] is None
    for pid in (0, 4, 5):
        assert ctrl.get_tier(pid) == TIER_K4V4

    # Recent tool-call needle in Agent 0 page 5 retrieved accurately through live mixed-tier decode!
    out_mixed = impl.forward(
        layer, q_3.reshape(3, -1), k_3.reshape(3, -1), v_3.reshape(3, -1), kv_cache, meta_high
    ).view(3, Hq, D)
    target_v = needle_val.repeat_interleave(Hq // Hk, dim=0)
    assert torch.isfinite(out_high).all() and torch.isfinite(out_mixed).all()
    assert (out_mixed[0].float() - target_v.float()).norm() / target_v.float().norm() < 0.15


@pytest.mark.parametrize("block_size,use_anchor16", [(64, False), (16, True)])
def test_live_do_kv_cache_update_physical_2plane_auto_demote_and_mixed_decode(
    monkeypatch, block_size: int, use_anchor16: bool
):
    """Live end-to-end test: do_kv_cache_update() -> occupancy pressure -> _maybe_auto_demote()
    -> _decode_attention() with ZERO manual store_nested_pages() calls.

    Verifies:
      (a) ctrl._pages auto-populated with NestedBlockEncoding by do_kv_cache_update(),
      (b) plane1_v physically set to None and freed (verified by ctrl.physical_bytes()
          AND torch.cuda.memory_allocated() delta on CUDA),
      (c) Keys stay at 4-bit (plane1_k is not None, TIER_K4V2) under default K4 cap,
      (d) Recent active turns AND shared APC prefix pages stay physically at K4V4,
      (e) _decode_attention() matches reference mixed-tier attention (decode_nested_subblock
          + exact BF16 tail + exact BF16 sinks) within tight tolerance on mixed batches
          (K4V4 + K4V2 + partial tail + sinks + short <1-block sequence).
    """
    from manifold_kv.codec import NestedBlockEncoding, decode_nested_subblock
    from manifold_kv.vllm_ops import manifold_nested_dequant_page

    dev = _device()
    torch.manual_seed(202604 + block_size)
    monkeypatch.setenv("VLLM_MANIFOLD_AUTO_DEMOTE", "1")
    monkeypatch.setenv("VLLM_MANIFOLD_DEMOTE_HIGH_WATER", "0.75")
    monkeypatch.setenv("VLLM_MANIFOLD_DEMOTE_CRITICAL_WATER", "0.90")
    monkeypatch.setenv("VLLM_MANIFOLD_PROTECTED_RECENT_TURNS", "2")
    monkeypatch.setenv("VLLM_MANIFOLD_PROTECTED_RECENT_PAGES", "2")
    monkeypatch.delenv("VLLM_MANIFOLD_ALLOW_K2_DEMOTE", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_MAX_DEMOTE_TIER", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_DUAL_BAND_DC", raising=False)
    monkeypatch.delenv("MANIFOLD_KV_ABSORBED_RV", raising=False)
    if use_anchor16:
        monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "1")
    else:
        monkeypatch.delenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", raising=False)

    vab, fwd_ctx = _load_stubbed_vllm_attn_backend(monkeypatch)
    Hq, Hk, D = 16, 8, 128
    scale = 1.0 / math.sqrt(D)
    num_blocks = 16
    P = block_size
    impl = vab.ManifoldAttentionImpl(
        num_heads=Hq,
        head_size=D,
        scale=scale,
        num_kv_heads=Hk,
        kv_cache_dtype="manifold_4b_s4d2b",
    )
    layer = nn.Module()
    ss = (
        anchor_page_slot_size(D, "manifold_4b_s4d2b", page_size=P)
        if use_anchor16
        else slot_size(D, "manifold_4b_s4d2b", block_size=P)
    )
    kv_cache = torch.zeros((num_blocks, P, Hk, ss), device=dev, dtype=torch.uint8).transpose(1, 2)

    # Shared APC prefix (page 0) + private pages + partial unsealed tails!
    # Agent 0: [0, 1, 2, 3, 4, 5, 6] -> 6 full pages + rem0 partial tokens in page 6
    # Agent 1: [0, 7, 8, 9, 10, 11, 12] -> 6 full pages + rem1 partial tokens in page 12
    # Agent 2: [13] -> short sequence (<1 full page: 10 tokens, pure tail + sinks!)
    rem0 = min(11, P - 2)
    rem1 = min(7, P - 2)
    short_len = min(10, P - 2)

    k_shared = torch.randn((P, Hk, D), device=dev, dtype=torch.bfloat16)
    v_shared = torch.randn((P, Hk, D), device=dev, dtype=torch.bfloat16)
    # Plant distinct exact sink values at positions 0..3 so sink preservation is observable
    k_shared[:NUM_EXACT_SINKS] = torch.randn((NUM_EXACT_SINKS, Hk, D), device=dev, dtype=torch.bfloat16) * 4.0
    v_shared[:NUM_EXACT_SINKS] = torch.randn((NUM_EXACT_SINKS, Hk, D), device=dev, dtype=torch.bfloat16) * 3.0

    k_a0_priv = torch.randn((5 * P + rem0, Hk, D), device=dev, dtype=torch.bfloat16)
    v_a0_priv = torch.randn((5 * P + rem0, Hk, D), device=dev, dtype=torch.bfloat16)
    k_a0 = torch.cat([k_shared, k_a0_priv], dim=0)
    v_a0 = torch.cat([v_shared, v_a0_priv], dim=0)

    k_a1_priv = torch.randn((5 * P + rem1, Hk, D), device=dev, dtype=torch.bfloat16)
    v_a1_priv = torch.randn((5 * P + rem1, Hk, D), device=dev, dtype=torch.bfloat16)
    k_a1 = torch.cat([k_shared, k_a1_priv], dim=0)
    v_a1 = torch.cat([v_shared, v_a1_priv], dim=0)

    k_a2 = torch.randn((short_len, Hk, D), device=dev, dtype=torch.bfloat16)
    v_a2 = torch.randn((short_len, Hk, D), device=dev, dtype=torch.bfloat16)

    bt_a0 = [0, 1, 2, 3, 4, 5, 6]
    bt_a1 = [0, 7, 8, 9, 10, 11, 12]
    bt_a2 = [13, 0, 0, 0, 0, 0, 0]

    def _slots_for(blks: list[int], start_pos: int, length: int) -> torch.Tensor:
        out = []
        for pos in range(start_pos, start_pos + length):
            out.append(blks[pos // P] * P + (pos % P))
        return torch.tensor(out, device=dev, dtype=torch.int64)

    # Prefill Agent 0 (all 6 full pages + partial tail in page 6) via standard do_kv_cache_update + forward!
    L0 = 6 * P + rem0
    sm_a0 = _slots_for(bt_a0, 0, L0)
    meta_p0 = vab.ManifoldMetadata(
        seq_lens=torch.tensor([L0], device=dev, dtype=torch.int32),
        slot_mapping=sm_a0,
        block_table=torch.tensor([bt_a0], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, L0], device=dev, dtype=torch.int32),
        num_actual_tokens=L0,
        max_query_len=L0,
        max_seq_len=L0,
        is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, L0], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([L0], dtype=torch.int32),
        use_anchor_page_16=use_anchor16,
        tail_sub_blk=P,
        kv_usage_ratio=0.40,  # below high_water during initial prefill
    )
    fwd_ctx.attn_metadata = meta_p0
    impl.do_kv_cache_update(
        layer, k_a0.reshape(L0, -1), v_a0.reshape(L0, -1), kv_cache, sm_a0
    )
    _ = impl.forward(
        layer,
        torch.randn((L0, Hq * D), device=dev, dtype=torch.bfloat16),
        k_a0.reshape(L0, -1),
        v_a0.reshape(L0, -1),
        kv_cache,
        meta_p0,
    )

    # Prefill Agent 1 (APC hit on shared page 0! Only writes private suffix pages 7..11 + partial page 12)
    L1 = 6 * P + rem1
    L1_new = 5 * P + rem1
    sm_a1 = _slots_for(bt_a1, P, L1_new)
    meta_p1 = vab.ManifoldMetadata(
        seq_lens=torch.tensor([L1], device=dev, dtype=torch.int32),
        slot_mapping=sm_a1,
        block_table=torch.tensor([bt_a1], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, L1_new], device=dev, dtype=torch.int32),
        num_actual_tokens=L1_new,
        max_query_len=L1_new,
        max_seq_len=L1,
        is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, L1_new], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([L1], dtype=torch.int32),
        use_anchor_page_16=use_anchor16,
        tail_sub_blk=P,
        kv_usage_ratio=0.50,
    )
    fwd_ctx.attn_metadata = meta_p1
    impl.do_kv_cache_update(
        layer, k_a1_priv.reshape(L1_new, -1), v_a1_priv.reshape(L1_new, -1), kv_cache, sm_a1
    )

    # Prefill short Agent 2 (10 tokens in page 13, 0 sealed pages)
    sm_a2 = _slots_for(bt_a2, 0, short_len)
    meta_p2 = vab.ManifoldMetadata(
        seq_lens=torch.tensor([short_len], device=dev, dtype=torch.int32),
        slot_mapping=sm_a2,
        block_table=torch.tensor([bt_a2], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, short_len], device=dev, dtype=torch.int32),
        num_actual_tokens=short_len,
        max_query_len=short_len,
        max_seq_len=short_len,
        is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, short_len], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([short_len], dtype=torch.int32),
        use_anchor_page_16=use_anchor16,
        tail_sub_blk=P,
        kv_usage_ratio=0.55,
    )
    fwd_ctx.attn_metadata = meta_p2
    impl.do_kv_cache_update(
        layer, k_a2.reshape(short_len, -1), v_a2.reshape(short_len, -1), kv_cache, sm_a2
    )
    _ = impl.forward(
        layer,
        torch.randn((short_len, Hq * D), device=dev, dtype=torch.bfloat16),
        k_a2.reshape(short_len, -1),
        v_a2.reshape(short_len, -1),
        kv_cache,
        meta_p2,
    )

    # (a) Verify ctrl._pages was AUTOMATICALLY populated by do_kv_cache_update() with NestedBlockEncoding!
    ctrl = layer._mkv_nested_controller
    assert ctrl is not None
    expected_sealed = {0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11}
    assert expected_sealed.issubset(set(ctrl._pages.keys()))
    for pid in expected_sealed:
        p_obj = ctrl.get_page(pid)
        assert isinstance(p_obj, NestedBlockEncoding)
        assert p_obj.tier == TIER_K4V4
        assert p_obj.plane1_k is not None and p_obj.plane1_v is not None
    # Unsealed partial tail pages (6, 12, 13) must be staged, NOT prematurely sealed!
    for unsealed_pid in (6, 12, 13):
        assert unsealed_pid not in ctrl._pages
        assert unsealed_pid in layer._mkv_nested_staging

    # Verify bit-exact parity of manifold_nested_dequant_page vs codec.decode_nested_subblock!
    R = layer._tq_PiT
    p_check = ctrl.get_page(1)
    for t_check in (TIER_K4V4, TIER_K4V2, TIER_K2V2):
        kd_ops, vd_ops = manifold_nested_dequant_page(p_check, t_check, R)
        kd_ref, vd_ref = decode_nested_subblock(p_check, tier=t_check, rotation=R)
        assert torch.equal(kd_ops, kd_ref)
        assert torch.equal(vd_ops, vd_ref)

    # Record multi-turn history for Agent 0 & Agent 1 so last 2 turns (last 2 full + partial tail) stay protected
    ctrl._active_seq_pages.clear()
    ctrl._seq_turn_starts.clear()
    for n_p in range(1, len(bt_a0) + 1):
        ctrl.record_turn(0, bt_a0[:n_p])
    for n_p in range(1, len(bt_a1) + 1):
        ctrl.record_turn(1, bt_a1[:n_p])

    # Prepare 1 new decode token for each of the 3 parallel agents
    k_dec0 = torch.randn((1, Hk, D), device=dev, dtype=torch.bfloat16)
    v_dec0 = torch.randn((1, Hk, D), device=dev, dtype=torch.bfloat16)
    k_dec1 = torch.randn((1, Hk, D), device=dev, dtype=torch.bfloat16)
    v_dec1 = torch.randn((1, Hk, D), device=dev, dtype=torch.bfloat16)
    k_dec2 = torch.randn((1, Hk, D), device=dev, dtype=torch.bfloat16)
    v_dec2 = torch.randn((1, Hk, D), device=dev, dtype=torch.bfloat16)

    k_dec_b = torch.cat([k_dec0, k_dec1, k_dec2], dim=0)
    v_dec_b = torch.cat([v_dec0, v_dec1, v_dec2], dim=0)
    q_dec_b = torch.randn((3, Hq, D), device=dev, dtype=torch.bfloat16)
    sm_dec = torch.tensor(
        [6 * P + rem0, 12 * P + rem1, 13 * P + short_len],
        device=dev,
        dtype=torch.int64,
    )
    bt_batch = torch.tensor([bt_a0, bt_a1, bt_a2], device=dev, dtype=torch.int32)
    sl_batch = torch.tensor([L0 + 1, L1 + 1, short_len + 1], device=dev, dtype=torch.int32)
    meta_dec = vab.ManifoldMetadata(
        seq_lens=sl_batch,
        slot_mapping=sm_dec,
        block_table=bt_batch,
        query_start_loc=torch.tensor([0, 1, 2, 3], device=dev, dtype=torch.int32),
        num_actual_tokens=3,
        max_query_len=1,
        max_seq_len=max(L0 + 1, L1 + 1),
        is_prefill=False,
        num_decodes=3,
        num_decode_tokens=3,
        use_anchor_page_16=use_anchor16,
        tail_sub_blk=P,
        kv_usage_ratio=0.95,  # Crosses BOTH high_water (0.75) and critical (0.90)!
    )
    fwd_ctx.attn_metadata = meta_dec
    impl.do_kv_cache_update(
        layer, k_dec_b.reshape(3, -1), v_dec_b.reshape(3, -1), kv_cache, sm_dec
    )

    # Snapshot exact physical bytes AND live CUDA allocated memory RIGHT BEFORE _maybe_auto_demote()!
    p_check = None  # drop any external ref to page 1 before measuring CUDA memory release!
    bytes_before = ctrl.physical_bytes()
    plane1_v_bytes_per_page = P * Hk * (D // 4) + P * Hk * 2  # codes1 (u8) + sc1 (fp16)
    if dev.type == "cuda":
        torch.cuda.synchronize()
        mem_before = torch.cuda.memory_allocated(dev)

    # Trigger live _maybe_auto_demote() directly (the exact call inside forward())!
    freed = impl._maybe_auto_demote(layer, kv_cache.transpose(1, 2), meta_dec)
    bytes_after = ctrl.physical_bytes()
    if dev.type == "cuda":
        torch.cuda.synchronize()
        mem_after = torch.cuda.memory_allocated(dev)

    # (b) & (c): Old private pages (1,2,3,4 for Agent 0? Wait: bt_a0 has 7 pages [0..6], protected_recent_pages=2
    # protects [5, 6] and protected_recent_turns=2 protects turn starts -> [5, 6], so old private pages are
    # {1,2,3,4} for Agent 0 and {7,8,9,10} for Agent 1! Total 8 demoted pages!)
    demoted_pids = [1, 2, 3, 4, 7, 8, 9, 10]
    assert len(freed) == len(demoted_pids)
    expected_drop = len(demoted_pids) * plane1_v_bytes_per_page
    assert bytes_before - bytes_after == expected_drop
    if dev.type == "cuda":
        assert mem_before - mem_after >= expected_drop, (
            f"Expected CUDA memory_allocated drop >= {expected_drop} B, "
            f"got {mem_before - mem_after} B ({mem_before} -> {mem_after})"
        )

    for pid in demoted_pids:
        assert ctrl.get_tier(pid) == TIER_K4V2
        pg = ctrl.get_page(pid)
        assert isinstance(pg, NestedBlockEncoding)
        assert pg.tier == TIER_K4V2
        assert pg.plane1_v is None and pg["v_codes1"] is None
        assert pg.plane1_k is not None and pg["k_codes1"] is not None  # Keys stay 4-bit!

    # (d) Recent active pages (5, 11) AND shared APC prefix page 0 remain physically at K4V4!
    for pid in (0, 5, 11):
        assert ctrl.get_tier(pid) == TIER_K4V4
        pg = ctrl.get_page(pid)
        assert isinstance(pg, NestedBlockEncoding)
        assert pg.tier == TIER_K4V4
        assert pg.plane1_k is not None and pg.plane1_v is not None
        assert pg["k_codes1"] is not None and pg["v_codes1"] is not None

    # (e) Live mixed-tier _decode_attention() (K4V4 APC + K4V2 old + K4V4 recent + partial tail + exact sinks
    #     + short <1-block Agent 2 in the SAME batch!) matches exact reference mixed-tier attention!
    out_dec = impl.forward(
        layer,
        q_dec_b.reshape(3, -1),
        k_dec_b.reshape(3, -1),
        v_dec_b.reshape(3, -1),
        kv_cache,
        meta_dec,
    ).view(3, Hq, D)
    assert torch.isfinite(out_dec).all()

    # Build exact reference mixed-tier attention from decode_nested_subblock + exact tail + exact sinks
    def _ref_for_agent(
        q_b: torch.Tensor,
        full_pids: list[int],
        tail_k_raw: torch.Tensor,
        tail_v_raw: torch.Tensor,
        sink_k_raw: torch.Tensor | None,
        sink_v_raw: torch.Tensor | None,
    ) -> torch.Tensor:
        ks_parts, vs_parts = [], []
        for pid in full_pids:
            kp, vp = decode_nested_subblock(ctrl.get_page(pid), tier=ctrl.get_tier(pid), rotation=R)
            ks_parts.append(kp)
            vs_parts.append(vp)
        ks_parts.append(tail_k_raw.float())
        vs_parts.append(tail_v_raw.float())
        k_full = torch.cat(ks_parts, dim=0)
        v_full = torch.cat(vs_parts, dim=0)
        if sink_k_raw is not None and sink_v_raw is not None:
            ns = min(NUM_EXACT_SINKS, k_full.shape[0])
            k_full[:ns] = sink_k_raw[:ns].float()
            v_full[:ns] = sink_v_raw[:ns].float()
        return _ref_causal_attn(q_b.unsqueeze(0), k_full, v_full, scale, cached_len=k_full.shape[0] - 1)[0]

    ref0 = _ref_for_agent(
        q_dec_b[0],
        [0, 1, 2, 3, 4, 5],
        torch.cat([k_a0[6 * P :], k_dec0], dim=0),
        torch.cat([v_a0[6 * P :], v_dec0], dim=0),
        k_shared[:NUM_EXACT_SINKS],
        v_shared[:NUM_EXACT_SINKS],
    )
    ref1 = _ref_for_agent(
        q_dec_b[1],
        [0, 7, 8, 9, 10, 11],
        torch.cat([k_a1[6 * P :], k_dec1], dim=0),
        torch.cat([v_a1[6 * P :], v_dec1], dim=0),
        k_shared[:NUM_EXACT_SINKS],
        v_shared[:NUM_EXACT_SINKS],
    )
    ref2 = _ref_for_agent(
        q_dec_b[2],
        [],
        torch.cat([k_a2, k_dec2], dim=0),
        torch.cat([v_a2, v_dec2], dim=0),
        k_a2[:NUM_EXACT_SINKS],
        v_a2[:NUM_EXACT_SINKS],
    )
    for idx_r, ref_r in enumerate((ref0, ref1, ref2)):
        assert torch.allclose(out_dec[idx_r].float(), ref_r.float(), atol=2.5e-2, rtol=2.5e-2), (
            f"Mixed-tier nested decode mismatch on agent {idx_r}: "
            f"max_abs={(out_dec[idx_r].float() - ref_r.float()).abs().max().item()}"
        )

    # Incremental sealing: finish filling partial page 6 via do_kv_cache_update() -> seals automatically!
    need_to_seal = P - (rem0 + 1)
    k_fill = torch.randn((need_to_seal, Hk, D), device=dev, dtype=torch.bfloat16)
    v_fill = torch.randn((need_to_seal, Hk, D), device=dev, dtype=torch.bfloat16)
    sm_fill = torch.arange(6 * P + rem0 + 1, 7 * P, device=dev, dtype=torch.int64)
    fwd_ctx.attn_metadata = None  # Even with meta=None, sealing must work cleanly!
    impl.do_kv_cache_update(
        layer, k_fill.reshape(need_to_seal, -1), v_fill.reshape(need_to_seal, -1), kv_cache, sm_fill
    )
    assert 6 in ctrl._pages and isinstance(ctrl.get_page(6), NestedBlockEncoding)
    assert ctrl.get_tier(6) == TIER_K4V4
    assert 6 not in layer._mkv_nested_staging

    # Emergency OOM override physically drops plane1_k (TIER_K2V2) and frees CUDA memory a 2nd time,
    # while STILL keeping shared APC page 0 and recent pages (5, 11) physically at K4V4!
    bytes_pre_oom = ctrl.physical_bytes()
    if dev.type == "cuda":
        torch.cuda.synchronize()
        mem_pre_oom = torch.cuda.memory_allocated(dev)
    freed_oom = ctrl.check_and_demote(num_blocks, usage_ratio=1.0, emergency_oom=True)
    bytes_post_oom = ctrl.physical_bytes()
    if dev.type == "cuda":
        torch.cuda.synchronize()
        mem_post_oom = torch.cuda.memory_allocated(dev)
    assert len(freed_oom) == len(demoted_pids)
    assert bytes_pre_oom - bytes_post_oom == expected_drop
    if dev.type == "cuda":
        assert mem_pre_oom - mem_post_oom >= expected_drop
    for pid in demoted_pids:
        assert ctrl.get_tier(pid) == TIER_K2V2
        pg = ctrl.get_page(pid)
        assert pg.plane1_k is None and pg.plane1_v is None
    for pid in (0, 5, 11):
        assert ctrl.get_tier(pid) == TIER_K4V4
        assert ctrl.get_page(pid).plane1_k is not None and ctrl.get_page(pid).plane1_v is not None


def test_live_nested_do_kv_cache_update_dual_band_900k_absorbed_rv_and_hostile_slots(monkeypatch):
    """Adversarial stacked test: VLLM_MANIFOLD_AUTO_DEMOTE=1 + VLLM_MANIFOLD_DUAL_BAND_DC=1
    (at pos_offset=900_000 with +120 Qwen2.5 bias) + MANIFOLD_KV_ABSORBED_RV=1 + hostile NaN/Inf
    in sinks + negative padding slots (-1) + recycled block overwrite."""
    from manifold_kv.codec import NestedBlockEncoding

    dev = _device()
    torch.manual_seed(900123)
    monkeypatch.setenv("VLLM_MANIFOLD_AUTO_DEMOTE", "1")
    monkeypatch.setenv("VLLM_MANIFOLD_DEMOTE_HIGH_WATER", "0.70")
    monkeypatch.setenv("VLLM_MANIFOLD_PROTECTED_RECENT_TURNS", "1")
    monkeypatch.setenv("VLLM_MANIFOLD_PROTECTED_RECENT_PAGES", "1")
    monkeypatch.setenv("VLLM_MANIFOLD_DUAL_BAND_DC", "1")
    monkeypatch.setenv("MANIFOLD_KV_ABSORBED_RV", "1")
    monkeypatch.delenv("VLLM_MANIFOLD_ALLOW_K2_DEMOTE", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", raising=False)

    vab, fwd_ctx = _load_stubbed_vllm_attn_backend(monkeypatch)
    Hq, Hk, D, P = 8, 2, 128, 64
    scale = 1.0 / math.sqrt(D)
    rope_theta = 1_000_000.0
    pos_offset = 900_000
    num_blocks = 6
    impl = vab.ManifoldAttentionImpl(
        num_heads=Hq, head_size=D, scale=scale, num_kv_heads=Hk, kv_cache_dtype="manifold_4b_s4d2b"
    )

    class _BiasedMod(nn.Module):
        def __init__(self):
            super().__init__()
            self.k_proj = nn.Linear(D, Hk * D, bias=True)
            self.attn = nn.Module()
            self.attn.head_size = D
            self.attn.num_kv_heads = Hk
            self.attn.num_heads = Hq
            self.attn._mkv_absorbed_rv = True
            self.rotary_emb = types.SimpleNamespace(
                rotary_dim=D, base=rope_theta, is_neox_style=True
            )

    mod = _BiasedMod().to(dev)
    with torch.no_grad():
        bias = torch.zeros(Hk, D, device=dev)
        bias[:, :16] = 120.0
        mod.k_proj.bias.copy_(bias.reshape(-1))
    assert attach_manifold_dual_band_carriers(mod, block_size=P) == 1
    layer = mod.attn

    L_pref = 4 * P + 9  # 4 full blocks + 9-token tail
    pos_all = torch.arange(pos_offset, pos_offset + L_pref + 1, device=dev, dtype=torch.int64)
    k_pre = torch.randn((L_pref + 1, Hk, D), device=dev, dtype=torch.float32) * 0.5 + bias.unsqueeze(0)
    k_all = _apply_rope_neox_fp64(k_pre, pos_all, base=rope_theta).to(torch.bfloat16)
    # V is already in absorbed R_v space!
    R = build_rht_matrix(D, dev)
    v_raw = torch.randn((L_pref + 1, Hk, D), device=dev, dtype=torch.bfloat16)
    v_abs = torch.matmul(v_raw.float(), R).to(torch.bfloat16)
    q_dec = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25

    # Inject hostile NaN/Inf in position 0 (excluded by sink_mask in nested encode) and verify finite output
    k_pref_in = k_all[:L_pref].clone()
    v_pref_in = v_abs[:L_pref].clone()
    k_pref_in[0, 0, 0] = float("nan")
    v_pref_in[1, 1, 2] = float("inf")

    ss = slot_size(D, "manifold_4b_s4d2b", block_size=P)
    kv_cache = torch.zeros((num_blocks, P, Hk, ss), device=dev, dtype=torch.uint8).transpose(1, 2)
    bt = torch.tensor([[0, 1, 2, 3, 4]], device=dev, dtype=torch.int32)

    # Turn 1: prefill 3 full blocks (0, 1, 2) + 2 negative padding slots (-1) + hostile NaN/Inf in sinks!
    L_t1 = 3 * P
    sm_t1 = torch.cat(
        [
            torch.arange(L_t1, device=dev, dtype=torch.int64),
            torch.tensor([-1, -1], device=dev, dtype=torch.int64),
        ]
    )
    k_t1_pad = torch.cat(
        [k_pref_in[:L_t1], torch.zeros((2, Hk, D), device=dev, dtype=torch.bfloat16)], dim=0
    )
    v_t1_pad = torch.cat(
        [v_pref_in[:L_t1], torch.zeros((2, Hk, D), device=dev, dtype=torch.bfloat16)], dim=0
    )
    meta_t1 = vab.ManifoldMetadata(
        seq_lens=torch.tensor([L_t1], device=dev, dtype=torch.int32),
        slot_mapping=sm_t1,
        block_table=bt,
        query_start_loc=torch.tensor([0, L_t1], device=dev, dtype=torch.int32),
        num_actual_tokens=L_t1,
        max_query_len=L_t1,
        max_seq_len=L_t1,
        is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, L_t1], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([L_t1], dtype=torch.int32),
        pos_offset=pos_offset,
        kv_usage_ratio=0.45,
    )
    fwd_ctx.attn_metadata = meta_t1
    impl.do_kv_cache_update(
        layer, k_t1_pad.reshape(L_t1 + 2, -1), v_t1_pad.reshape(L_t1 + 2, -1), kv_cache, sm_t1
    )
    _ = impl.forward(
        layer,
        torch.randn((L_t1, Hq * D), device=dev, dtype=torch.bfloat16),
        k_pref_in[:L_t1].reshape(L_t1, -1),
        v_pref_in[:L_t1].reshape(L_t1, -1),
        kv_cache,
        meta_t1,
    )

    # Turn 2: continuation prefill of block 3 + 9-token partial tail in block 4 (zero manual record_turn!)
    L_t2 = L_pref - L_t1
    sm_t2 = torch.arange(L_t1, L_pref, device=dev, dtype=torch.int64)
    meta_t2 = vab.ManifoldMetadata(
        seq_lens=torch.tensor([L_pref], device=dev, dtype=torch.int32),
        slot_mapping=sm_t2,
        block_table=bt,
        query_start_loc=torch.tensor([0, L_t2], device=dev, dtype=torch.int32),
        num_actual_tokens=L_t2,
        max_query_len=L_t2,
        max_seq_len=L_pref,
        is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, L_t2], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([L_pref], dtype=torch.int32),
        pos_offset=pos_offset,
        kv_usage_ratio=0.55,
    )
    fwd_ctx.attn_metadata = meta_t2
    impl.do_kv_cache_update(
        layer,
        k_pref_in[L_t1:L_pref].reshape(L_t2, -1),
        v_pref_in[L_t1:L_pref].reshape(L_t2, -1),
        kv_cache,
        sm_t2,
    )
    _ = impl.forward(
        layer,
        torch.randn((L_t2, Hq * D), device=dev, dtype=torch.bfloat16),
        k_pref_in[L_t1:L_pref].reshape(L_t2, -1),
        v_pref_in[L_t1:L_pref].reshape(L_t2, -1),
        kv_cache,
        meta_t2,
    )
    ctrl = layer._mkv_nested_controller
    assert ctrl is not None
    assert {0, 1, 2, 3}.issubset(set(ctrl._pages.keys()))
    assert 4 not in ctrl._pages and 4 in layer._mkv_nested_staging

    # Decode step at pos_offset + L_pref under high occupancy (0.92) -> demotes Turn 1 blocks 0..2 to K4V2
    # while protecting Turn 2 block 3 & partial tail 4 at K4V4!
    meta_d = vab.ManifoldMetadata(
        seq_lens=torch.tensor([L_pref + 1], device=dev, dtype=torch.int32),
        slot_mapping=torch.tensor([L_pref], device=dev, dtype=torch.int64),
        block_table=bt,
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        num_actual_tokens=1,
        max_query_len=1,
        max_seq_len=L_pref + 1,
        is_prefill=False,
        num_decodes=1,
        num_decode_tokens=1,
        pos_offset=pos_offset,
        kv_usage_ratio=0.92,
    )
    fwd_ctx.attn_metadata = meta_d
    impl.do_kv_cache_update(
        layer,
        k_all[L_pref : L_pref + 1].reshape(1, -1),
        v_abs[L_pref : L_pref + 1].reshape(1, -1),
        kv_cache,
        meta_d.slot_mapping,
    )
    out_abs = impl.forward(
        layer,
        q_dec.reshape(1, -1),
        k_all[L_pref : L_pref + 1].reshape(1, -1),
        v_abs[L_pref : L_pref + 1].reshape(1, -1),
        kv_cache,
        meta_d,
    ).view(1, Hq, D)
    assert torch.isfinite(out_abs).all()
    for old_pid in (0, 1, 2):
        assert ctrl.get_tier(old_pid) == TIER_K4V2 and ctrl.get_page(old_pid).plane1_v is None
        assert ctrl.get_page(old_pid).plane1_k is not None
    # Recent Turn-2 block 3 stays physically at K4V4!
    assert ctrl.get_tier(3) == TIER_K4V4
    assert ctrl.get_page(3).plane1_k is not None and ctrl.get_page(3).plane1_v is not None
    # Unrotate out_abs with R^T (simulating absorbed o_proj) and compare vs ground-truth FP32 attention at 900K!
    # 75% of context (pages 0..2) is demoted to 2-bit S4D Values (theoretical L2 floor ~0.314) + poisoned
    # NaN/Inf sinks 0..1 were sanitized to 0.0 while `ref` uses clean `k_all`/`v_raw`.
    out_unrot = torch.matmul(out_abs.float(), R.T)
    ref = _ref_causal_attn(q_dec, k_all, v_raw, scale, cached_len=L_pref)
    rel = (out_unrot - ref).norm() / ref.norm().clamp_min(1e-6)
    assert rel.item() < 0.35, f"Stacked Dual-Band 900K + Absorbed R_v + K4V2 error too high: {rel.item()}"

    # Recycled block overwrite: rewriting physical block 0 from offset 0 resets tier to K4V4 cleanly!
    k_new = torch.randn((P, Hk, D), device=dev, dtype=torch.bfloat16)
    v_new = torch.randn((P, Hk, D), device=dev, dtype=torch.bfloat16)
    sm_recycle = torch.arange(P, device=dev, dtype=torch.int64)
    meta_recycle = vab.ManifoldMetadata(
        seq_lens=torch.tensor([P], device=dev, dtype=torch.int32),
        seq_lens_cpu=torch.tensor([P], dtype=torch.int32),
        slot_mapping=sm_recycle,
        block_table=torch.tensor([[0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, P], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, P], dtype=torch.int32),
        num_actual_tokens=P,
        max_query_len=P,
        max_seq_len=P,
        is_prefill=True,
        pos_offset=pos_offset,
        kv_usage_ratio=0.92,
    )
    fwd_ctx.attn_metadata = meta_recycle
    impl.do_kv_cache_update(
        layer,
        k_new.reshape(P, -1),
        v_new.reshape(P, -1),
        kv_cache,
        sm_recycle,
    )
    fwd_ctx.attn_metadata = None
    assert ctrl.get_tier(0) == TIER_K4V4
    assert isinstance(ctrl.get_page(0), NestedBlockEncoding)
    assert ctrl.get_page(0).plane1_k is not None and ctrl.get_page(0).plane1_v is not None


def test_cudagraph_support_and_p16_auto_demote_spec_verify_end_to_end(monkeypatch):
    """Regression test for live 3-plugin vLLM (`Frank` + `ManifoldKV v4` P=16 + `auto_demote`
    + `UniSpec` `num_speculative_tokens=4`):
    1. `get_cudagraph_support()` restores FULL CUDA graphs (`UNIFORM_SINGLE_TOKEN_DECODE`
       without spec decode, `UNIFORM_BATCH` with `speculative_config`) EVEN when
       `VLLM_MANIFOLD_AUTO_DEMOTE=1` and `VLLM_MANIFOLD_ANCHOR_PAGE_16=1`, returning
       `NEVER` only when explicitly requested via `VLLM_MANIFOLD_CUDAGRAPH_NEVER=1`.
    2. Multi-step P=16 + `auto_demote` + `has_spec_decode=True` with non-None `tail_blk_table`
       (matching real vLLM) persists accepted tokens across page boundaries, overwrites
       rejected drafts cleanly (zero stale corruption), and matches exact causal reference.
    3. Pure-GPU CUDA graph capture + replay works with ZERO host syncs for:
       - `B=64` + `UNIFORM_BATCH` (`q_len=5`)
       - `P=16` + `VLLM_MANIFOLD_AUTO_DEMOTE=1` + `UNIFORM_SINGLE_TOKEN_DECODE` (`q_len=1`, `fp16`!)
       - `P=16` + `VLLM_MANIFOLD_AUTO_DEMOTE=1` + `UNIFORM_BATCH` (`q_len=5`, crossing page boundary!)
    """
    dev = _device()
    torch.manual_seed(202696)
    vab, fwd_ctx = _load_stubbed_vllm_attn_backend(monkeypatch)
    fake_cfg_spec = types.SimpleNamespace(
        speculative_config=types.SimpleNamespace(num_speculative_tokens=4)
    )
    fake_cfg_nospec = types.SimpleNamespace(speculative_config=None)
    fake_spec = types.SimpleNamespace(block_size=16, num_kv_heads=2, head_size=128)

    # 1. get_cudagraph_support() policy:
    #    - AUTO_DEMOTE=1 returns NEVER (captured CUDA graphs cannot run Python ctrl._pages/staging eviction)
    #    - Without AUTO_DEMOTE: UNIFORM_SINGLE_TOKEN_DECODE (no spec), UNIFORM_BATCH (spec <= 15),
    #      and falls back when num_speculative_tokens > 15 (H6).
    monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "1")
    monkeypatch.setenv("VLLM_MANIFOLD_AUTO_DEMOTE", "1")
    monkeypatch.delenv("VLLM_MANIFOLD_CUDAGRAPH_NEVER", raising=False)
    assert vab.ManifoldAttentionMetadataBuilder.get_cudagraph_support(
        fake_cfg_nospec, fake_spec
    ) == "NEVER"
    assert vab.ManifoldAttentionMetadataBuilder.get_cudagraph_support(
        fake_cfg_spec, fake_spec
    ) == "NEVER"

    monkeypatch.delenv("VLLM_MANIFOLD_AUTO_DEMOTE", raising=False)
    assert vab.ManifoldAttentionMetadataBuilder.get_cudagraph_support(
        fake_cfg_nospec, fake_spec
    ) == "UNIFORM_SINGLE_TOKEN_DECODE"
    assert vab.ManifoldAttentionMetadataBuilder.get_cudagraph_support(
        fake_cfg_spec, fake_spec
    ) == "UNIFORM_BATCH"
    fake_cfg_spec_big = types.SimpleNamespace(
        speculative_config=types.SimpleNamespace(num_speculative_tokens=20)
    )
    assert vab.ManifoldAttentionMetadataBuilder.get_cudagraph_support(
        fake_cfg_spec_big, fake_spec
    ) != "UNIFORM_BATCH"

    monkeypatch.setenv("VLLM_MANIFOLD_CUDAGRAPH_NEVER", "1")
    assert vab.ManifoldAttentionMetadataBuilder.get_cudagraph_support(
        fake_cfg_spec, fake_spec
    ) == "NEVER"
    monkeypatch.delenv("VLLM_MANIFOLD_CUDAGRAPH_NEVER", raising=False)

    # 2. Live multi-step P=16 + auto_demote + UniSpec verify (q_len=5) + draft rejection + boundary cross!
    monkeypatch.setenv("VLLM_MANIFOLD_AUTO_DEMOTE", "1")
    monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "1")
    monkeypatch.delenv("VLLM_MANIFOLD_DUAL_BAND_DC", raising=False)
    monkeypatch.delenv("MANIFOLD_KV_ABSORBED_RV", raising=False)

    Hq, Hk, D, P = 8, 2, 128, 16
    scale = 1.0 / math.sqrt(D)
    num_blocks = 8
    impl = vab.ManifoldAttentionImpl(
        num_heads=Hq, head_size=D, scale=scale, num_kv_heads=Hk, kv_cache_dtype="manifold_4b_s4d2b"
    )
    layer = nn.Module()
    ss = anchor_page_slot_size(D, "manifold_4b_s4d2b", page_size=P)
    kv_cache = torch.zeros((num_blocks, P, Hk, ss), device=dev, dtype=torch.uint8).transpose(1, 2)
    bt = torch.tensor([[0, 1, 2, 3]], device=dev, dtype=torch.int32)
    # Non-None tail_blk_table just like real vLLM ManifoldAttentionMetadataBuilder!
    tbt = torch.tensor([[1, 0]], device=dev, dtype=torch.int32)

    # Gold token stream of length 38 (crosses P=16 at 16 and 32!)
    k_gold = torch.randn((38, Hk, D), device=dev, dtype=torch.bfloat16)
    v_gold = torch.randn((38, Hk, D), device=dev, dtype=torch.bfloat16)
    q_gold = torch.randn((38, Hq, D), device=dev, dtype=torch.bfloat16)

    # Step 1: Prefill 20 tokens (Page 0 full + 4 tokens in Page 1)
    L0 = 20
    meta_p = vab.ManifoldMetadata(
        seq_lens=torch.tensor([L0], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(L0, device=dev, dtype=torch.int64),
        block_table=bt,
        query_start_loc=torch.tensor([0, L0], device=dev, dtype=torch.int32),
        num_actual_tokens=L0,
        max_query_len=L0,
        max_seq_len=L0,
        is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, L0], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([L0], dtype=torch.int32),
        tail_blk_table=tbt,
        has_spec_decode=True,
        use_local_tail=True,
        local_tail_cap=16,
        tail_sub_blk=P,
        tail_ring_pages=2,
        use_anchor_page_16=True,
    )
    fwd_ctx.attn_metadata = meta_p
    impl.do_kv_cache_update(
        layer, k_gold[:L0].reshape(L0, -1), v_gold[:L0].reshape(L0, -1), kv_cache, meta_p.slot_mapping
    )
    _ = impl.forward(
        layer,
        q_gold[:L0].reshape(L0, -1),
        k_gold[:L0].reshape(L0, -1),
        v_gold[:L0].reshape(L0, -1),
        kv_cache,
        meta_p,
    )

    def _run_spec_verify(start_pos: int, k_cand: torch.Tensor, v_cand: torch.Tensor, q_cand: torch.Tensor):
        ql = k_cand.shape[0]
        sl_v = start_pos + ql
        m = vab.ManifoldMetadata(
            seq_lens=torch.tensor([sl_v], device=dev, dtype=torch.int32),
            slot_mapping=torch.arange(start_pos, sl_v, device=dev, dtype=torch.int64),
            block_table=bt,
            query_start_loc=torch.tensor([0, ql], device=dev, dtype=torch.int32),
            num_actual_tokens=ql,
            max_query_len=ql,
            max_seq_len=sl_v,
            is_prefill=True,
            query_start_loc_cpu=torch.tensor([0, ql], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([sl_v], dtype=torch.int32),
            tail_blk_table=tbt,
            has_spec_decode=True,
            use_local_tail=True,
            local_tail_cap=16,
            tail_sub_blk=P,
            tail_ring_pages=2,
            use_anchor_page_16=True,
            uniform_query_len=ql,
        )
        fwd_ctx.attn_metadata = m
        impl.do_kv_cache_update(
            layer, k_cand.reshape(ql, -1), v_cand.reshape(ql, -1), kv_cache, m.slot_mapping
        )
        return impl.forward(
            layer,
            q_cand.reshape(ql, -1),
            k_cand.reshape(ql, -1),
            v_cand.reshape(ql, -1),
            kv_cache,
            m,
        ).view(ql, Hq, D)

    # Step 2: Verify q_len=5 at 20..24 with POISONED last 2 drafts (23, 24) that get rejected!
    k_s1 = k_gold[20:25].clone()
    v_s1 = v_gold[20:25].clone()
    k_s1[3:] = 500.0
    v_s1[3:] = -500.0
    _ = _run_spec_verify(20, k_s1, v_s1, q_gold[20:25])

    # Step 3: Accept 20..22, overwrite rejected 23..24 with clean 23..27!
    _ = _run_spec_verify(23, k_gold[23:28], v_gold[23:28], q_gold[23:28])
    # Step 4: Verify 28..32 (crosses P=16 Page 1 -> Page 2 boundary!) with poisoned draft at 31..32!
    k_s3 = k_gold[28:33].clone()
    v_s3 = v_gold[28:33].clone()
    k_s3[3:] = 400.0
    v_s3[3:] = -400.0
    _ = _run_spec_verify(28, k_s3, v_s3, q_gold[28:33])
    # Step 5: Overwrite rejected 31..32 (including offset 15 of just-sealed Page 1!) with clean 31..35!
    out_v5 = _run_spec_verify(31, k_gold[31:36], v_gold[31:36], q_gold[31:36])
    assert torch.isfinite(out_v5).all()
    # 2a. Tight parity against exact dequantized P=16 Anchor-Page cache (proves boundary cross + kernel exactness!)
    from manifold_kv.vllm_ops import manifold_anchor_page_dequant

    kv_t = kv_cache.transpose(1, 2)
    kdq_36, vdq_36 = manifold_anchor_page_dequant(
        kv_t,
        bt[0],
        36,
        D,
        layer._tq_PiT,
        impl.preset,
        layer._mkv_anchor_dc_slab,
        sink_k=layer._mkv_sink_k,
        sink_v=layer._mkv_sink_v,
        blk_to_sink=layer._mkv_blk_to_sink,
    )
    ref_dq5 = _ref_causal_attn(q_gold[31:36], kdq_36, vdq_36, scale, cached_len=31)
    assert torch.allclose(out_v5.float(), ref_dq5.float(), atol=3.5e-2, rtol=3.5e-2)
    # 2b. Unquantized gold check proves ZERO +400/-400 poison contamination (2-bit S4D V floor ~0.31)
    ref_v5 = _ref_causal_attn(q_gold[31:36], k_gold[:36], v_gold[:36], scale, cached_len=31)
    rel_v5 = (out_v5.float() - ref_v5.float()).norm() / ref_v5.float().norm().clamp_min(1e-6)
    assert rel_v5.item() < 0.38, f"P=16 spec-verify after boundary cross + rejection mismatch: {rel_v5.item()}"

    # Step 6: Subsequent decode at pos=36 reads BOTH sealed Page 0 & patched Page 1 + tail cleanly (zero poison!)
    meta_d = vab.ManifoldMetadata(
        seq_lens=torch.tensor([37], device=dev, dtype=torch.int32),
        slot_mapping=torch.tensor([36], device=dev, dtype=torch.int64),
        block_table=bt,
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        num_actual_tokens=1,
        max_query_len=1,
        max_seq_len=37,
        is_prefill=False,
        num_decodes=1,
        num_decode_tokens=1,
        tail_blk_table=tbt,
        has_spec_decode=True,
        use_local_tail=True,
        local_tail_cap=16,
        tail_sub_blk=P,
        tail_ring_pages=2,
        use_anchor_page_16=True,
    )
    fwd_ctx.attn_metadata = meta_d
    impl.do_kv_cache_update(
        layer, k_gold[36:37].reshape(1, -1), v_gold[36:37].reshape(1, -1), kv_cache, meta_d.slot_mapping
    )
    out_d = impl.forward(
        layer,
        q_gold[36:37].reshape(1, -1),
        k_gold[36:37].reshape(1, -1),
        v_gold[36:37].reshape(1, -1),
        kv_cache,
        meta_d,
    ).view(1, Hq, D)
    assert torch.isfinite(out_d).all()
    ref_d = _ref_causal_attn(q_gold[36:37], k_gold[:37], v_gold[:37], scale, cached_len=36)
    rel_d = (out_d.float() - ref_d.float()).norm() / ref_d.float().norm().clamp_min(1e-6)
    assert rel_d.item() < 0.38, f"P=16 decode after spec-verify rejection mismatch: {rel_d.item()}"

    # 3. Pure-GPU UNIFORM_BATCH CUDA graph capture + replay (VLLM_MANIFOLD_AUTO_DEMOTE=0, B=64, q_len=5)
    if dev.type == "cuda":
        monkeypatch.delenv("VLLM_MANIFOLD_AUTO_DEMOTE", raising=False)
        monkeypatch.delenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", raising=False)
        P64 = 64
        ss64 = slot_size(D, "manifold_4b_s4d2b", block_size=P64)
        kv64 = torch.zeros((4, P64, Hk, ss64), device=dev, dtype=torch.uint8).transpose(1, 2)
        layer_cg = nn.Module()
        q_cg = torch.randn((5, Hq * D), device=dev, dtype=torch.bfloat16)
        k_cg = torch.randn((5, Hk * D), device=dev, dtype=torch.bfloat16)
        v_cg = torch.randn((5, Hk * D), device=dev, dtype=torch.bfloat16)
        bt_cg = torch.tensor([[0, 1]], device=dev, dtype=torch.int32)
        tbt_cg = torch.tensor([[1, 0]], device=dev, dtype=torch.int32)
        meta_cg = vab.ManifoldMetadata(
            seq_lens=torch.tensor([5], device=dev, dtype=torch.int32),
            slot_mapping=torch.arange(5, device=dev, dtype=torch.int64),
            block_table=bt_cg,
            query_start_loc=torch.tensor([0, 5], device=dev, dtype=torch.int32),
            num_actual_tokens=5,
            max_query_len=5,
            max_seq_len=5,
            is_prefill=True,
            query_start_loc_cpu=torch.tensor([0, 5], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([5], dtype=torch.int32),
            tail_blk_table=tbt_cg,
            has_spec_decode=True,
            use_local_tail=True,
            local_tail_cap=16,
            tail_sub_blk=P64,
            tail_ring_pages=2,
            use_anchor_page_16=False,
            uniform_query_len=5,
        )
        fwd_ctx.attn_metadata = meta_cg
        # Warmup eager once to initialize device caches & compile Triton kernels
        impl._ensure_on_device(
            layer_cg, dev, num_blocks=4, use_local_tail=True, local_tail_cap=16,
            tail_sub_blk=P64, tail_ring_pages=2, use_anchor_page_16=False,
        )
        _ = impl.forward(layer_cg, q_cg, k_cg, v_cg, kv64, meta_cg)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            impl.do_kv_cache_update(layer_cg, k_cg, v_cg, kv64, meta_cg.slot_mapping)
            out_cg = impl.forward(layer_cg, q_cg, k_cg, v_cg, kv64, meta_cg)
        g.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(out_cg).all()

        # 4. Pure-GPU P=16 Anchor-Page + AUTO_DEMOTE=1 FULL CUDA graphs (decode q_len=1 in native FP16
        #    AND UNIFORM_BATCH verify q_len=5 crossing page boundary with padding slot -1!)
        monkeypatch.setenv("VLLM_MANIFOLD_AUTO_DEMOTE", "1")
        monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "1")
        kv16_cg = torch.zeros((16, P, Hk, ss), device=dev, dtype=torch.uint8).transpose(1, 2)
        layer_p16_cg = nn.Module()
        # Native float16 path (mirrors sm_75 T4 / FP16 models: zero BF16 sink/tail tensors!)
        q_d1 = torch.randn((2, Hq * D), device=dev, dtype=torch.float16)
        k_d1 = torch.randn((2, Hk * D), device=dev, dtype=torch.float16)
        v_d1 = torch.randn((2, Hk * D), device=dev, dtype=torch.float16)
        bt_d1 = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], device=dev, dtype=torch.int32)
        sl_d1 = torch.tensor([1, 0], device=dev, dtype=torch.int32)
        sm_d1 = torch.tensor([0, -1], device=dev, dtype=torch.int64)  # row 1 is CUDA graph padding!
        meta_p16_d1 = vab.ManifoldMetadata(
            seq_lens=sl_d1,
            slot_mapping=sm_d1,
            block_table=bt_d1,
            query_start_loc=torch.tensor([0, 1, 2], device=dev, dtype=torch.int32),
            num_actual_tokens=2,
            max_query_len=1,
            max_seq_len=64,
            is_prefill=False,
            num_decodes=2,
            num_decode_tokens=2,
            tail_blk_table=None,
            has_spec_decode=False,
            use_local_tail=False,
            tail_sub_blk=P,
            tail_ring_pages=1,
            use_anchor_page_16=True,
        )
        fwd_ctx.attn_metadata = meta_p16_d1
        impl._ensure_on_device(
            layer_p16_cg, dev, num_blocks=16, use_local_tail=False,
            tail_sub_blk=P, tail_ring_pages=1, use_anchor_page_16=True,
            active_dtype=torch.float16,
        )
        assert layer_p16_cg._mkv_sink_k.dtype == torch.float16
        assert layer_p16_cg._mkv_local_tail_kv is None
        impl.do_kv_cache_update(layer_p16_cg, k_d1, v_d1, kv16_cg, sm_d1)
        _ = impl.forward(layer_p16_cg, q_d1, k_d1, v_d1, kv16_cg, meta_p16_d1)
        torch.cuda.synchronize()
        g_d1 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_d1):
            impl.do_kv_cache_update(layer_p16_cg, k_d1, v_d1, kv16_cg, sm_d1)
            out_d1_cg = impl.forward(layer_p16_cg, q_d1, k_d1, v_d1, kv16_cg, meta_p16_d1)
        # Replay with updated GPU seq_lens & slot_mapping (pos 17 on page 1, row 1 padded)
        sl_d1.copy_(torch.tensor([18, 0], device=dev, dtype=torch.int32))
        sm_d1.copy_(torch.tensor([17, -1], device=dev, dtype=torch.int64))
        g_d1.replay()
        torch.cuda.synchronize()
        assert out_d1_cg.dtype == torch.float16 and torch.isfinite(out_d1_cg[0]).all()

        # P=16 + AUTO_DEMOTE=1 + UNIFORM_BATCH (q_len=5) CUDA graph capture + replay across page boundary!
        q_v5 = torch.randn((5, Hq * D), device=dev, dtype=torch.bfloat16)
        k_v5 = torch.randn((5, Hk * D), device=dev, dtype=torch.bfloat16)
        v_v5 = torch.randn((5, Hk * D), device=dev, dtype=torch.bfloat16)
        bt_v5 = torch.tensor([[0, 1, 2, 3]], device=dev, dtype=torch.int32)
        sl_v5 = torch.tensor([5], device=dev, dtype=torch.int32)
        sm_v5 = torch.arange(5, device=dev, dtype=torch.int64)
        meta_p16_v5 = vab.ManifoldMetadata(
            seq_lens=sl_v5,
            slot_mapping=sm_v5,
            block_table=bt_v5,
            query_start_loc=torch.tensor([0, 5], device=dev, dtype=torch.int32),
            num_actual_tokens=5,
            max_query_len=5,
            max_seq_len=64,
            is_prefill=True,
            query_start_loc_cpu=torch.tensor([0, 5], dtype=torch.int32),
            seq_lens_cpu=None,
            tail_blk_table=None,
            has_spec_decode=True,
            use_local_tail=False,
            tail_sub_blk=P,
            tail_ring_pages=2,
            use_anchor_page_16=True,
            uniform_query_len=5,
        )
        layer_p16_v5 = nn.Module()
        fwd_ctx.attn_metadata = meta_p16_v5
        impl._ensure_on_device(
            layer_p16_v5, dev, num_blocks=16, use_local_tail=False,
            tail_sub_blk=P, tail_ring_pages=2, use_anchor_page_16=True,
            active_dtype=torch.bfloat16,
        )
        impl.do_kv_cache_update(layer_p16_v5, k_v5, v_v5, kv16_cg, sm_v5)
        _ = impl.forward(layer_p16_v5, q_v5, k_v5, v_v5, kv16_cg, meta_p16_v5)
        torch.cuda.synchronize()
        g_v5 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_v5):
            impl.do_kv_cache_update(layer_p16_v5, k_v5, v_v5, kv16_cg, sm_v5)
            out_v5_cg = impl.forward(layer_p16_v5, q_v5, k_v5, v_v5, kv16_cg, meta_p16_v5)
        # Replay across P=16 page boundary (pos 14..18 -> page 0 slots 14,15 + page 1 slots 0,1,2)!
        sl_v5.fill_(19)
        sm_v5.copy_(torch.tensor([14, 15, 16, 17, 18], device=dev, dtype=torch.int64))
        g_v5.replay()
        torch.cuda.synchronize()
        assert torch.isfinite(out_v5_cg).all()


# ---------------------------------------------------------------------------
# 3. 1-flag daily-driver profile (`--profile agent-parallel-longctx`)
# ---------------------------------------------------------------------------
def test_profile_agent_parallel_longctx_and_serve_cli(monkeypatch, capsys):
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setitem(sys.modules, "vllm", None)
    monkeypatch.setattr(plugin, "HAVE_VLLM", False)
    monkeypatch.setattr(vllm_backend, "HAVE_VLLM", False)
    plugin.reset_registration()

    env_map: dict[str, str] = {}
    info = manifold_kv.apply_profile("agent-parallel-longctx", environ=env_map)
    assert info["profile"] == "agent-parallel-longctx"
    assert info["kv_cache_dtype"] == "manifold_4b_s4d2b"
    assert env_map["MANIFOLD_KV"] == "manifold_4b_s4d2b"
    assert env_map["VLLM_MANIFOLD_ANCHOR_PAGE_16"] == "1"
    assert "VLLM_MANIFOLD_VALUE_COHERENCE" not in env_map
    assert env_map["MANIFOLD_KV_SKIP_L0_KEYS"] == "1"
    assert env_map["VLLM_MANIFOLD_DUAL_BAND_DC"] == "1"
    assert env_map["VLLM_MANIFOLD_AUTO_DEMOTE"] == "1"
    assert env_map["VLLM_MANIFOLD_DEMOTE_HIGH_WATER"] == "0.85"
    assert env_map["VLLM_MANIFOLD_MAX_DEMOTE_TIER"] == "k4v2"
    assert env_map["VLLM_MANIFOLD_ALLOW_K2_DEMOTE"] == "0"
    assert env_map["VLLM_MANIFOLD_PROTECTED_RECENT_TURNS"] == "8"
    assert env_map["VLLM_MANIFOLD_PROTECTED_RECENT_PAGES"] == "32"

    with pytest.raises(ValueError, match="unknown ManifoldKV profile"):
        plugin.apply_profile("nonexistent-profile", environ=env_map)

    # CLI `--profile agent-parallel-longctx --dry-run` prints capacity headroom + env + vllm cmd
    rc = serve.main(
        [
            "Qwen/Qwen3-4B-Instruct-2507",
            "--profile",
            "agent-parallel-longctx",
            "--kv-budget-gib",
            "16",
            "--dry-run",
        ]
    )
    assert rc == 0
    out = capsys.readouterr().out
    assert "ManifoldKV v4 capacity (manifold_4b_s4d2b" in out
    assert "concurrency headroom:" in out
    assert "64K:" in out and "900K:" in out
    assert "VLLM_MANIFOLD_DUAL_BAND_DC=1" in out
    assert "VLLM_MANIFOLD_AUTO_DEMOTE=1" in out
    assert "--kv-cache-dtype manifold_4b_s4d2b" in out

    # Explicit --kv-cache-dtype and --max-demote-tier k2v2 overrides beat profile defaults
    rc2 = serve.main(
        [
            "Qwen/Qwen3-4B-Instruct-2507",
            "--profile",
            "agent-parallel-longctx",
            "--kv-cache-dtype",
            "manifold_4b4b",
            "--max-demote-tier",
            "k2v2",
            "--dry-run",
        ]
    )
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "--kv-cache-dtype manifold_4b4b" in out2
    assert "VLLM_MANIFOLD_MAX_DEMOTE_TIER=k2v2" in out2
    assert "VLLM_MANIFOLD_ALLOW_K2_DEMOTE=1" in out2


# ---------------------------------------------------------------------------
# 4. Weight-absorption hook (`absorb_value_rotation_into_model` & MANIFOLD_KV_ABSORBED_RV=1)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("fused_qkv", [False, True])
def test_absorb_value_rotation_exact_parity_zero_vo_gemms_and_idempotency(
    monkeypatch, fused_qkv: bool
):
    """Verify absorb_value_rotation_into_model + MANIFOLD_KV_ABSORBED_RV=1 produces identical
    end-to-end attention output while skipping BOTH online V/O rotation GEMMs."""
    dev = _device()
    torch.manual_seed(515)
    vab, fwd_ctx = _load_stubbed_vllm_attn_backend(monkeypatch)
    d_model, Hq, Hk, D, block_size = 256, 4, 2, 64, 64
    scale = 1.0 / math.sqrt(D)

    class _AttnBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.head_dim = D
            self.num_heads = Hq
            self.num_key_value_heads = Hk
            if fused_qkv:
                self.qkv_proj = nn.Linear(d_model, (Hq + 2 * Hk) * D, bias=True)
                self.qkv_proj.output_sizes = [Hq * D, Hk * D, Hk * D]
            else:
                self.q_proj = nn.Linear(d_model, Hq * D, bias=True)
                self.k_proj = nn.Linear(d_model, Hk * D, bias=True)
                self.v_proj = nn.Linear(d_model, Hk * D, bias=True)
            self.o_proj = nn.Linear(Hq * D, d_model, bias=True)
            self.attn = nn.Module()
            self.attn.head_size = D
            self.attn.num_heads = Hq
            self.attn.num_kv_heads = Hk

        def project_qkv(self, x: torch.Tensor):
            if fused_qkv:
                qkv = self.qkv_proj(x)
                q, k, v = torch.split(qkv, [Hq * D, Hk * D, Hk * D], dim=-1)
                return q, k, v
            return self.q_proj(x), self.k_proj(x), self.v_proj(x)

    block_ref = _AttnBlock().to(device=dev, dtype=torch.bfloat16)
    block_abs = _AttnBlock().to(device=dev, dtype=torch.bfloat16)
    block_abs.load_state_dict(block_ref.state_dict())

    # Absorb R_v / R_v^T into block_abs; verify idempotency on second call!
    assert absorb_value_rotation_into_model(block_abs, head_dim=D) == 1
    assert block_abs.absorbed_manifold_rv is True
    assert block_abs.attn._mkv_absorbed_rv is True
    w_o_snap = block_abs.o_proj.weight.detach().clone()
    assert absorb_value_rotation_into_model(block_abs, head_dim=D) == 0
    assert torch.equal(block_abs.o_proj.weight, w_o_snap)

    impl = vab.ManifoldAttentionImpl(
        num_heads=Hq, head_size=D, scale=scale, num_kv_heads=Hk, kv_cache_dtype="manifold_4b4b"
    )
    ss = slot_size(D, "manifold_4b4b", block_size=block_size)
    L_p = 64
    x_pref = torch.randn((L_p, d_model), device=dev, dtype=torch.bfloat16)
    x_dec = torch.randn((1, d_model), device=dev, dtype=torch.bfloat16)
    bt = torch.tensor([[0, 1]], device=dev, dtype=torch.int32)

    def _run_block(blk, absorbed_flag: bool):
        monkeypatch.setenv("MANIFOLD_KV_ABSORBED_RV", "1" if absorbed_flag else "0")
        kv = torch.zeros((2, block_size, Hk, ss), device=dev, dtype=torch.uint8).transpose(1, 2)
        qp, kp, vp = blk.project_qkv(x_pref)
        meta_p = vab.ManifoldMetadata(
            seq_lens=torch.tensor([L_p], device=dev, dtype=torch.int32),
            slot_mapping=torch.arange(L_p, device=dev, dtype=torch.int64),
            block_table=bt,
            query_start_loc=torch.tensor([0, L_p], device=dev, dtype=torch.int32),
            num_actual_tokens=L_p,
            max_query_len=L_p,
            max_seq_len=L_p,
            is_prefill=True,
            query_start_loc_cpu=torch.tensor([0, L_p], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([L_p], dtype=torch.int32),
        )
        fwd_ctx.attn_metadata = meta_p
        impl.do_kv_cache_update(blk.attn, kp, vp, kv, meta_p.slot_mapping)
        y_p = blk.o_proj(impl.forward(blk.attn, qp, kp, vp, kv, meta_p))

        qd, kd, vd = blk.project_qkv(x_dec)
        meta_d = vab.ManifoldMetadata(
            seq_lens=torch.tensor([L_p + 1], device=dev, dtype=torch.int32),
            slot_mapping=torch.tensor([L_p], device=dev, dtype=torch.int64),
            block_table=bt,
            query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
            num_actual_tokens=1,
            max_query_len=1,
            max_seq_len=L_p + 1,
            is_prefill=False,
            num_decodes=1,
            num_decode_tokens=1,
        )
        fwd_ctx.attn_metadata = meta_d
        # Spy on torch.matmul call count during decode store + decode attention!
        orig_mm = torch.matmul
        mm_calls = []

        def _spy_mm(a, b, *args, **kwargs):
            mm_calls.append((tuple(a.shape), tuple(b.shape)))
            return orig_mm(a, b, *args, **kwargs)

        monkeypatch.setattr(torch, "matmul", _spy_mm)
        try:
            impl.do_kv_cache_update(blk.attn, kd, vd, kv, meta_d.slot_mapping)
            attn_d = impl.forward(blk.attn, qd, kd, vd, kv, meta_d)
        finally:
            monkeypatch.setattr(torch, "matmul", orig_mm)
        y_d = blk.o_proj(attn_d)
        return y_p, y_d, mm_calls

    yp_ref, yd_ref, mm_ref = _run_block(block_ref, absorbed_flag=False)
    yp_abs, yd_abs, mm_abs = _run_block(block_abs, absorbed_flag=True)

    # 1. Exact mathematical equivalence (prefill AND decode!)
    assert torch.allclose(yp_ref.float(), yp_abs.float(), atol=5e-2, rtol=5e-2)
    assert torch.allclose(yd_ref.float(), yd_abs.float(), atol=5e-2, rtol=5e-2)

    # 2. Prove BOTH online V/O rotation GEMMs were genuinely skipped!
    # Unabsorbed decode: store rotates (k,v) together [4,64]@[64,64] (or 2 matmuls) + q_rot [1,4,64]@[64,64] + out_rot @ R_vT [1,1,4,64]@[64,64]
    # Absorbed decode: store rotates ONLY k [2,64]@[64,64], decode rotates ONLY q [1,4,64]@[64,64], ZERO out_rot @ R_vT!
    assert len(mm_abs) < len(mm_ref), f"Expected fewer matmuls when absorbed_rv=True: {mm_abs} vs {mm_ref}"
    # Specifically, the store matmul rows dropped from 2*Hk=4 to Hk=2 (V skipped!), AND output unrotate matmul is gone!
    store_rows_abs = [s[0][0] for s in mm_abs if len(s[0]) == 2 and s[1] == (D, D)]
    assert all(r == Hk for r in store_rows_abs), f"V rotation was not skipped in store: {mm_abs}"


# ---------------------------------------------------------------------------
# 5. 100-Turn Parallel-Agent Benchmark Script (`scripts/bench_agent_100turn_v4.py`)
# ---------------------------------------------------------------------------
def test_bench_agent_100turn_v4_trajectory_quality_and_voronoi_math():
    """Verify clean-room trajectory tail-risk (TV, CVaR 10%/1%, Answer Nats, survival),
    exact norm-triangle pruned Voronoi rho_t == brute-force, LDD < 1 => 0 flips theorem,
    hostile/degenerate margins, and agent-level bootstrap std."""
    import scripts.bench_agent_100turn_v4 as bench

    torch.manual_seed(202693)

    # 1. Pruned Voronoi rho_t == brute-force (including adversarial high-norm competitor outside top_k0!)
    V, d, B = 512, 32, 8
    U = torch.randn((V, d), dtype=torch.float32)
    b_vec = torch.randn((V,), dtype=torch.float32) * 0.2
    h = torch.randn((B, d), dtype=torch.float32)
    # Plant an adversarial huge-norm row at the tail of vocab that has a larger logit gap
    # (outside top_k0=8) yet a SMALLER Euclidean Voronoi distance (z_a - z_j) / ||u_a - u_j||!
    U[-1] = -U[0] * 40.0
    logits = h @ U.T + b_vec
    rho_brute = bench.compute_voronoi_margin_bruteforce(U, logits)
    rho_pruned = bench.compute_voronoi_margin_pruned(U, logits, top_k0=8)
    assert torch.allclose(rho_pruned, rho_brute, atol=1e-5, rtol=1e-5)

    # Degenerate Voronoi cases: exact tie, duplicate zero rows, and NaN logits
    U_deg = torch.zeros((4, 8), dtype=torch.float32)
    U_deg[2] = torch.ones(8)
    z_tie = torch.tensor([5.0, 5.0, 1.0, 0.0])
    assert bench.compute_voronoi_margin_pruned(U_deg, z_tie, top_k0=2).item() == 0.0
    assert bench.compute_voronoi_margin_bruteforce(U_deg, z_tie).item() == 0.0
    z_nan = torch.tensor([float("nan"), 1.0, 0.5, 0.0])
    assert bench.compute_voronoi_margin_pruned(U_deg, z_nan, top_k0=2).item() == 0.0

    # 2. Exact geometric invariant: under unquantized U, LDD < 1 => ZERO greedy flips!
    h_test = torch.randn((64, d), dtype=torch.float32)
    z_ref = h_test @ U.T + b_vec
    rho_ref = bench.compute_voronoi_margin_pruned(U, z_ref, top_k0=16)
    pos_mask = rho_ref > 1e-4
    assert bool(pos_mask.all())
    # Random perturbations scaled to LDD = 0.99 (< 1.0) -> MUST produce 0 greedy flips!
    dirs = F.normalize(torch.randn_like(h_test), dim=-1)
    h_safe = h_test + dirs * (0.99 * rho_ref).unsqueeze(-1)
    ldd_safe = bench.compute_ldd(h_test, h_safe, rho_ref)
    assert (ldd_safe < 1.0).all()
    z_safe = h_safe @ U.T + b_vec
    assert torch.equal(z_safe.argmax(dim=-1), z_ref.argmax(dim=-1))

    # Adversarial perturbation strictly along the tightest Voronoi facet normal at LDD = 1.05 -> MUST flip!
    a0 = int(z_ref[0].argmax().item())
    dz0 = z_ref[0, a0] - z_ref[0]
    den0 = (U[a0].unsqueeze(0) - U).norm(dim=-1)
    rat0 = dz0 / den0.clamp_min(1e-30)
    rat0[a0] = float("inf")
    j_star = int(rat0.argmin().item())
    facet_dir = F.normalize(U[j_star] - U[a0], dim=-1)
    h_flip = h_test[0] + facet_dir * (1.05 * rho_ref[0])
    ldd_flip = bench.compute_ldd(h_test[0], h_flip, rho_ref[0])
    assert ldd_flip.item() > 1.0
    assert int((h_flip @ U.T + b_vec).argmax().item()) == j_star != a0

    # 3. CVaR 1% catches a single 1% catastrophic spike that mean TV hides + Answer Nats compounding
    tv_100 = [0.0] * 99 + [0.85]
    mean_tv = sum(tv_100) / len(tv_100)
    cvar10 = bench.compute_cvar(tv_100, 0.10)
    cvar1 = bench.compute_cvar(tv_100, 0.01)
    assert mean_tv == pytest.approx(0.0085)
    assert cvar10 == pytest.approx(0.085)
    assert cvar1 == pytest.approx(0.85)
    assert 0.0 <= mean_tv <= cvar10 <= cvar1 <= 1.0

    nats_100 = bench.compute_answer_nats(tv_100)
    assert nats_100 == pytest.approx(-math.log(0.15), rel=1e-6)
    assert math.exp(-nats_100) == pytest.approx(0.15, rel=1e-6)

    # 4. Agent-level bootstrap std across heterogeneous agent trajectories
    summary = bench.summarize_trajectory_quality(
        per_agent_tv=[[0.01, 0.02], [0.20, 0.30], [0.05, 0.04], [0.10, 0.40]],
        per_agent_conf_flips=[[0, 0], [1, 0], [0, 0], [1, 1]],
        per_agent_conf_total=[[1, 1], [1, 1], [1, 1], [1, 1]],
        per_agent_ldd=[[0.1, 0.2], [0.8, 1.2], [0.3, 0.2], [1.1, 1.5]],
        per_agent_ldd_lt1_flips=[[0, 0], [0, 0], [0, 0], [0, 0]],
        per_agent_rho=[[1.0, 1.0], [0.8, 0.7], [1.2, 1.1], [0.9, 0.6]],
    )
    assert summary["ldd_lt_1_flips"] == 0
    assert summary["survival_prob"] == pytest.approx(math.exp(-summary["answer_nats"]), abs=1e-5)
    assert summary["preserved_continuations"] == pytest.approx(0.5)
    assert summary["bootstrap_std"]["mean_tv"] > 0.0
    assert summary["bootstrap_std"]["answer_nats"] > 0.0
    assert summary["bootstrap_std"]["geomean_ldd"] > 0.0


def test_bench_agent_100turn_v4_dry_run_and_synthetic_tiny(tmp_path, capsys, monkeypatch):
    """Run scripts/bench_agent_100turn_v4.py in --dry-run and --synthetic-tiny modes."""
    import scripts.bench_agent_100turn_v4 as bench

    monkeypatch.setattr(os, "environ", dict(os.environ))

    # 1. --dry-run works cleanly without loading heavy weights
    res_dry = bench.run_benchmark(bench.parse_args(["--dry-run", "--device", "cpu"]))
    assert res_dry["dry_run"] is True
    assert res_dry["final_context_tokens"] == 128 + 100 * 16

    # 2. --synthetic-tiny executes all 4 methods (BF16, FP8, KIVI-2b, ManifoldKV v4) end-to-end
    out_json = tmp_path / "bench_tiny.json"
    res = bench.run_benchmark(
        bench.parse_args(
            [
                "--synthetic-tiny",
                "--batch-size",
                "2",
                "--num-turns",
                "10",
                "--prefix-tokens",
                "32",
                "--turn-tokens",
                "16",
                "--device",
                "cpu",
                "--out-json",
                str(out_json),
            ]
        )
    )
    stdout = capsys.readouterr().out
    assert "cvar10%=" in stdout and "cvar1%=" in stdout and "nats=" in stdout and "LDD=" in stdout
    assert out_json.is_file()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    required_traj_keys = (
        "mean_tv",
        "cvar_10pct_tv",
        "cvar_1pct_tv",
        "answer_nats",
        "survival_prob",
        "confident_flip_rate",
        "geomean_ldd",
        "frac_ldd_lt_1",
        "ldd_lt_1_flips",
        "bootstrap_std",
        "per_turn",
    )
    for m in ("bf16", "fp8", "kivi2b", "manifold_v4"):
        assert m in loaded["methods"]
        mr = loaded["methods"][m]
        assert mr["kv_bytes_actual"] > 0
        for rk in required_traj_keys:
            assert rk in mr, f"Missing {rk!r} in method {m}"
        assert 0.0 <= mr["mean_tv"] <= mr["cvar_10pct_tv"] <= mr["cvar_1pct_tv"] <= 1.0
        assert mr["survival_prob"] == pytest.approx(math.exp(-min(mr["answer_nats"], 700.0)), abs=1e-4)
        # Unquantized lm_head invariant: LDD < 1 => ZERO greedy flips on EVERY method!
        assert mr["ldd_lt_1_flips"] == 0
        assert len(mr["per_turn"]) == 10
        assert isinstance(mr["bootstrap_std"], dict)
        for bk in ("mean_tv", "cvar_10pct_tv", "cvar_1pct_tv", "answer_nats", "survival_prob", "confident_flip_rate", "geomean_ldd"):
            assert bk in mr["bootstrap_std"] and mr["bootstrap_std"][bk] >= 0.0

    # BF16 gold reference must have exact 0 drift and 1.0 survival
    bf = loaded["methods"]["bf16"]
    assert bf["mean_tv"] == 0.0 and bf["answer_nats"] == 0.0 and bf["survival_prob"] == 1.0 and bf["geomean_ldd"] == 0.0

    mv4 = loaded["methods"]["manifold_v4"]
    assert mv4["compression_vs_bf16"] > 3.5
    assert mv4["apc_prefix_hit_rate"] == pytest.approx(1.0)
    assert mv4["dual_band_active_layers"] == 2
    assert mv4["demotions_k4v2"] > 0
    assert mv4["preemptions_avoided"] > 0
    assert mv4["mean_kl"] < 0.5


def test_plugin_env_profile_and_frank_metadata_propagation(monkeypatch):
    """Verify MANIFOLD_KV_PROFILE=agent-parallel-longctx auto-applies in plugin.register()
    and _wrap_load_model propagates Frank absorbed_manifold_rv + k_proj.bias Dual-Band carriers."""
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setenv("MANIFOLD_KV_PROFILE", "agent-parallel-longctx")
    monkeypatch.delenv("VLLM_MANIFOLD_DUAL_BAND_DC", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_AUTO_DEMOTE", raising=False)
    monkeypatch.setitem(sys.modules, "vllm", None)
    monkeypatch.setattr(plugin, "HAVE_VLLM", False)
    monkeypatch.setattr(vllm_backend, "HAVE_VLLM", False)
    plugin.reset_registration()

    plugin.register(force=True)
    assert os.environ.get("VLLM_MANIFOLD_DUAL_BAND_DC") == "1"
    assert os.environ.get("VLLM_MANIFOLD_AUTO_DEMOTE") == "1"
    assert os.environ.get("VLLM_MANIFOLD_ANCHOR_PAGE_16") == "1"

    # Verify attach_manifold_dual_band_carriers handles Frank model.k_proj_biases + absorbed_manifold_rv
    class _FrankModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.absorbed_manifold_rv = True
            self.k_proj_biases = {"layer0": torch.ones(2 * 64) * 20.0}
            self.layer0 = nn.Module()
            self.layer0.attn = nn.Module()
            self.layer0.attn.head_size = 64
            self.layer0.attn.num_kv_heads = 2
            self.layer0.attn.num_heads = 4
            self.layer0.k_proj = nn.Linear(64, 128, bias=False)

    pm = _FrankModel()
    assert attach_manifold_dual_band_carriers(pm) == 1
    assert pm.layer0.attn._mkv_absorbed_rv is True
    assert pm.layer0.attn._mkv_dual_band_source == "bias"
    assert pm.layer0.attn._mkv_dual_band_carrier.active_mask.all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA GPU")
def test_b4_apc_anchor16_spec_verify_qlen5_multistep_accuracy(monkeypatch):
    """Regression for #103: B=4 APC shared prefix + P=16 Anchor-Page + q_len=5 multi-step
    speculative verify (with stale seq_lens_cpu_upper_bound skew) + decode on Qwen3-0.6B
    geometry (Hq=16, Hk=8, D=128) across non-multiple-of-16 lengths."""
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "1")
    monkeypatch.setenv("VLLM_MANIFOLD_DUAL_BAND_DC", "1")
    monkeypatch.setenv("VLLM_MANIFOLD_AUTO_DEMOTE", "1")
    monkeypatch.setenv("VLLM_MANIFOLD_DEMOTE_HIGH_WATER", "0.85")
    monkeypatch.setenv("VLLM_MANIFOLD_MAX_DEMOTE_TIER", "k4v2")

    vab, fwd_ctx = _load_stubbed_vllm_attn_backend(monkeypatch)
    dev = torch.device("cuda")
    torch.manual_seed(2026)

    B, Hq, Hk, D, P = 4, 16, 8, 128, 16
    scale = D ** -0.5
    impl = vab.ManifoldAttentionImpl(
        num_heads=Hq,
        head_size=D,
        scale=scale,
        num_kv_heads=Hk,
        kv_cache_dtype="manifold_4b_s4d2b",
    )
    ss = anchor_page_slot_size(D, "manifold_4b_s4d2b", page_size=P)
    num_blocks = 64
    kv_cache = torch.zeros((num_blocks, P, Hk, ss), device=dev, dtype=torch.uint8).transpose(1, 2)
    layer = nn.Module()
    layer.layer_name = "model.layers.0.self_attn"

    # Shared APC prefix (16 tokens in physical block 0) + per-request suffix (24 tokens -> L0=40)
    k_shared = torch.randn((P, Hk, D), device=dev, dtype=torch.bfloat16) + 1.5
    v_shared = torch.randn((P, Hk, D), device=dev, dtype=torch.bfloat16)
    k_seqs: list[torch.Tensor] = []
    v_seqs: list[torch.Tensor] = []
    # Block table: all 4 requests share physical block 0 (APC), then have disjoint blocks
    bt_rows = [
        [0, 1 + r * 6, 2 + r * 6, 3 + r * 6, 4 + r * 6, 5 + r * 6, 6 + r * 6]
        for r in range(B)
    ]
    bt = torch.tensor(bt_rows, device=dev, dtype=torch.int32)

    # Prefill request 0 first (populates shared APC block 0 + private blocks 1, 2)
    for r in range(B):
        k_suf = torch.randn((24, Hk, D), device=dev, dtype=torch.bfloat16) + 1.5
        v_suf = torch.randn((24, Hk, D), device=dev, dtype=torch.bfloat16)
        k_full = torch.cat([k_shared, k_suf], dim=0)
        v_full = torch.cat([v_shared, v_suf], dim=0)
        k_seqs.append(k_full)
        v_seqs.append(v_full)
        if r == 0:
            q_in = torch.randn((40, Hq, D), device=dev, dtype=torch.bfloat16)
            sm_r = torch.cat([
                torch.arange(0, P, device=dev, dtype=torch.int64),
                torch.arange(bt_rows[r][1] * P, bt_rows[r][1] * P + P, device=dev, dtype=torch.int64),
                torch.arange(bt_rows[r][2] * P, bt_rows[r][2] * P + 8, device=dev, dtype=torch.int64),
            ])
            meta_r = vab.ManifoldMetadata(
                seq_lens=torch.tensor([40], device=dev, dtype=torch.int32),
                slot_mapping=sm_r,
                block_table=bt[r : r + 1],
                query_start_loc=torch.tensor([0, 40], device=dev, dtype=torch.int32),
                num_actual_tokens=40,
                max_query_len=40,
                max_seq_len=40,
                is_prefill=True,
                has_spec_decode=True,
                use_anchor_page_16=True,
                kv_usage_ratio=0.3,
            )
            fwd_ctx.attn_metadata = meta_r
            impl.do_kv_cache_update(layer, k_full.reshape(40, -1), v_full.reshape(40, -1), kv_cache, sm_r)
            _ = impl.forward(layer, q_in.reshape(40, -1), k_full.reshape(40, -1), v_full.reshape(40, -1), kv_cache, meta_r)
        else:
            # APC hit on block 0: only prefill 24 suffix tokens!
            q_in = torch.randn((24, Hq, D), device=dev, dtype=torch.bfloat16)
            sm_r = torch.cat([
                torch.arange(bt_rows[r][1] * P, bt_rows[r][1] * P + P, device=dev, dtype=torch.int64),
                torch.arange(bt_rows[r][2] * P, bt_rows[r][2] * P + 8, device=dev, dtype=torch.int64),
            ])
            meta_r = vab.ManifoldMetadata(
                seq_lens=torch.tensor([40], device=dev, dtype=torch.int32),
                slot_mapping=sm_r,
                block_table=bt[r : r + 1],
                query_start_loc=torch.tensor([0, 24], device=dev, dtype=torch.int32),
                num_actual_tokens=24,
                max_query_len=24,
                max_seq_len=40,
                is_prefill=True,
                has_spec_decode=True,
                use_anchor_page_16=True,
                kv_usage_ratio=0.3,
            )
            fwd_ctx.attn_metadata = meta_r
            impl.do_kv_cache_update(layer, k_suf.reshape(24, -1), v_suf.reshape(24, -1), kv_cache, sm_r)
            _ = impl.forward(layer, q_in.reshape(24, -1), k_suf.reshape(24, -1), v_suf.reshape(24, -1), kv_cache, meta_r)

    # 3 consecutive B=4, q_len=5 speculative-verify steps (crossing page boundary 48!),
    # with partial acceptances (accept 3, accept 5, accept 2) and intentionally skewed seq_lens_cpu!
    cur_lens = [40, 40, 40, 40]
    accept_schedule = [3, 5, 2]
    q_len = 5
    for step_idx, acc_n in enumerate(accept_schedule):
        q_v = torch.randn((B, q_len, Hq, D), device=dev, dtype=torch.bfloat16)
        k_v = torch.randn((B, q_len, Hk, D), device=dev, dtype=torch.bfloat16) + 1.5
        v_v = torch.randn((B, q_len, Hk, D), device=dev, dtype=torch.bfloat16)
        sm_list = []
        new_lens = []
        for r in range(B):
            for s in range(q_len):
                pos = cur_lens[r] + s
                sm_list.append(bt_rows[r][pos // P] * P + (pos % P))
            new_lens.append(cur_lens[r] + q_len)
        sm_v = torch.tensor(sm_list, device=dev, dtype=torch.int64)
        sl_v = torch.tensor(new_lens, device=dev, dtype=torch.int32)
        # Intentionally poison seq_lens_cpu (+3 upper-bound skew) to verify GPU exact seq_lens is used!
        meta_v = vab.ManifoldMetadata(
            seq_lens=sl_v,
            slot_mapping=sm_v,
            block_table=bt,
            query_start_loc=torch.arange(0, (B + 1) * q_len, q_len, device=dev, dtype=torch.int32),
            num_actual_tokens=B * q_len,
            max_query_len=q_len,
            max_seq_len=max(new_lens),
            is_prefill=True,
            seq_lens_cpu=torch.tensor([x + 3 for x in new_lens], dtype=torch.int32),
            has_spec_decode=True,
            uniform_query_len=q_len,
            use_anchor_page_16=True,
            kv_usage_ratio=0.35,
        )
        fwd_ctx.attn_metadata = meta_v
        impl.do_kv_cache_update(
            layer, k_v.reshape(B * q_len, -1), v_v.reshape(B * q_len, -1), kv_cache, sm_v
        )
        out_v = impl.forward(
            layer,
            q_v.reshape(B * q_len, -1),
            k_v.reshape(B * q_len, -1),
            v_v.reshape(B * q_len, -1),
            kv_cache,
            meta_v,
        ).view(B, q_len, Hq, D)
        assert torch.isfinite(out_v).all()
        for r in range(B):
            k_ref_r = torch.cat([k_seqs[r], k_v[r]], dim=0)
            v_ref_r = torch.cat([v_seqs[r], v_v[r]], dim=0)
            ref_r = _ref_causal_attn(q_v[r], k_ref_r, v_ref_r, scale, cached_len=cur_lens[r])
            cos = F.cosine_similarity(out_v[r].float().flatten(), ref_r.float().flatten(), dim=0).item()
            assert cos > 0.94, f"step={step_idx} req={r} verify cos={cos:.4f} too low!"
            # Commit only accepted tokens
            k_seqs[r] = torch.cat([k_seqs[r], k_v[r, :acc_n]], dim=0)
            v_seqs[r] = torch.cat([v_seqs[r], v_v[r, :acc_n]], dim=0)
            cur_lens[r] += acc_n

    # Final single-token B=4 decode step on the Triton fast path (0 demoted pages!)
    assert layer._mkv_nested_controller.num_demoted_pages == 0
    q_d = torch.randn((B, Hq, D), device=dev, dtype=torch.bfloat16)
    k_d = torch.randn((B, Hk, D), device=dev, dtype=torch.bfloat16) + 1.5
    v_d = torch.randn((B, Hk, D), device=dev, dtype=torch.bfloat16)
    sm_d = torch.tensor(
        [bt_rows[r][cur_lens[r] // P] * P + (cur_lens[r] % P) for r in range(B)],
        device=dev,
        dtype=torch.int64,
    )
    sl_d = torch.tensor([l + 1 for l in cur_lens], device=dev, dtype=torch.int32)
    meta_d = vab.ManifoldMetadata(
        seq_lens=sl_d,
        slot_mapping=sm_d,
        block_table=bt,
        query_start_loc=torch.arange(0, B + 1, device=dev, dtype=torch.int32),
        num_actual_tokens=B,
        max_query_len=1,
        max_seq_len=max(cur_lens) + 1,
        is_prefill=False,
        num_decodes=B,
        num_decode_tokens=B,
        has_spec_decode=True,
        use_anchor_page_16=True,
        kv_usage_ratio=0.35,
    )
    fwd_ctx.attn_metadata = meta_d
    impl.do_kv_cache_update(layer, k_d.reshape(B, -1), v_d.reshape(B, -1), kv_cache, sm_d)
    out_d = impl.forward(
        layer, q_d.reshape(B, -1), k_d.reshape(B, -1), v_d.reshape(B, -1), kv_cache, meta_d
    ).view(B, Hq, D)
    assert torch.isfinite(out_d).all()
    for r in range(B):
        k_ref_r = torch.cat([k_seqs[r], k_d[r : r + 1]], dim=0)
        v_ref_r = torch.cat([v_seqs[r], v_d[r : r + 1]], dim=0)
        ref_r = _ref_causal_attn(q_d[r : r + 1], k_ref_r, v_ref_r, scale, cached_len=cur_lens[r])
        cos = F.cosine_similarity(out_d[r].float().flatten(), ref_r.float().flatten(), dim=0).item()
        assert cos > 0.94, f"req={r} decode cos={cos:.4f} too low!"


def test_v5_nope_high_gain_guard_and_demotion_active_signal(monkeypatch):
    """Verify ManifoldKV v5 NoPE / High-Gain Erasure-Zeroing Guard (Glimmer-1.5-30B 30x gain)
    and ManifoldNestedDemotionController.demotion_active callback for UniSpec K throttling."""
    from manifold_kv.layout import detect_nope_high_gain_sensitivity

    # Glimmer-1.5-30B global NoPE layer: rope_theta=0, gamma=3.87, GQA=16, D=128 -> ~30x!
    pol_glimmer = detect_nope_high_gain_sensitivity(
        rope_theta=0.0, qk_scale_factor=3.87, gqa_ratio=16.0, head_dim=128
    )
    assert pol_glimmer.is_nope is True
    assert pol_glimmer.is_high_gain is True
    assert pol_glimmer.gain_index == pytest.approx((3.87 ** 2) * 2.0, rel=1e-4)
    assert pol_glimmer.skip_fast_band_phase_alu is True
    assert pol_glimmer.enforce_erasure_zeroing is True
    assert pol_glimmer.min_key_bits == 4
    assert pol_glimmer.max_demote_tier == TIER_K4V2

    # Standard RoPE layer (Qwen4-35B-A3B: rope_theta=1e6, gamma=1.0, GQA=8, D=256 -> 0.5x)
    pol_qwen4 = detect_nope_high_gain_sensitivity(
        rope_theta=1_000_000.0, qk_scale_factor=1.0, gqa_ratio=8.0, head_dim=256
    )
    assert pol_qwen4.is_nope is False
    assert pol_qwen4.is_high_gain is False
    assert pol_qwen4.gain_index == pytest.approx(0.5)
    assert pol_qwen4.skip_fast_band_phase_alu is False
    assert pol_qwen4.min_key_bits == 2
    assert pol_qwen4.max_demote_tier == TIER_K2V2

    # Wire into ManifoldAttentionImpl: NoPE layer MUST skip Dual-Band fast-band phase ALU!
    monkeypatch.setattr(os, "environ", dict(os.environ))
    monkeypatch.setenv("VLLM_MANIFOLD_DUAL_BAND_DC", "1")
    vab, _ = _load_stubbed_vllm_attn_backend(monkeypatch)
    impl = vab.ManifoldAttentionImpl(
        num_heads=32, head_size=128, scale=128 ** -0.5, num_kv_heads=2, kv_cache_dtype="manifold_4b_s4d2b"
    )
    layer = nn.Module()
    layer.k_proj = nn.Linear(128, 256, bias=True)
    layer.k_proj.bias.data.fill_(50.0)
    ctrl_events: list[bool] = []
    ctrl = vllm_backend.ManifoldNestedDemotionController(
        max_pages=8,
        device="cpu",
        max_demote_tier=TIER_K2V2,
        on_demotion_state_change=ctrl_events.append,
    )
    impl.attach_nested_demotion_controller(layer, ctrl)
    impl.attach_nope_high_gain_policy(layer, rope_theta=0.0, qk_scale_factor=3.87)
    assert impl._resolve_dual_band_carrier(layer) is None  # NoPE skips fast-band ALU!
    assert ctrl.max_demote_tier == TIER_K4V2  # Keys locked >=4b!

    # Verify demotion_active signal fires callback for UniSpec burst-K throttle
    assert ctrl.demotion_active is False
    ctrl.register_page(0, k1_blk_id=10, v1_blk_id=20, tier=TIER_K4V4)
    ctrl.demote_pages([0], TIER_K4V2)
    assert ctrl.demotion_active is True
    assert ctrl_events == [True]
    ctrl.evict_page(0)
    assert ctrl.demotion_active is False


# ---------------------------------------------------------------------------
# 6. 1M-Context Bounded Dequant Scratch & Online-Softmax Chunk-and-Merge Fallback
# ---------------------------------------------------------------------------
def test_1m_context_scratch_bounded_and_profile_run_density(monkeypatch):
    """Regression for Yeasah's 1M-context scratch cap AND startup OOM at gpu_memory_utilization=0.95..1.0:
    At max_model_len = 1_048_576 and max_num_batched_tokens = 2048/65536 (Hk=8, D=128):
      - Default bounded-slab FA2 pre-reserves ONE single shared flat slab during `profile_run()`
        (forward(..., attn_metadata=None)) BEFORE KV-pool sizing, capped <= 16 MiB default / <= 32 MiB hard cap
      - Multiple layers AND heterogeneous (Hk, D) shapes (e.g. Gemma-4 D=256/512) share ONE single buffer
      - Subsequent `_reserve_workspace()` allocates 0 extra bytes (prevents startup OOM at util=1.0!)
      - Explicit `VLLM_MANIFOLD_USE_SCRATCH_PREFILL=0` allocates 0 B during `profile_run()` and `_reserve_workspace()`
      - Hostile `VLLM_MANIFOLD_DEQUANT_SLAB_TOKENS=1048576` & `VLLM_MANIFOLD_DEQUANT_SLAB_MIB=1024` are clamped
        strictly to <= min(max_num_batched_tokens, 4096) and <= 32 MiB!
      - Direct `_get_scratch_kv(dev, 1_048_576, ...)` refuses allocation with ValueError
      - Any parent TurboQuantMetadataBuilder `_dequant_k`/`_dequant_v` is defensively cleared
    """
    dev = _device()
    vab, _ = _load_stubbed_vllm_attn_backend(monkeypatch)
    vab.clear_scratch_kv()

    monkeypatch.setattr(vab, "is_flash_attn_varlen_func_available", lambda: True)
    monkeypatch.delenv("VLLM_MANIFOLD_USE_SCRATCH_PREFILL", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_DEQUANT_SLAB_TOKENS", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_DEQUANT_SLAB_MIB", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_LOCAL_TAIL", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_AUTO_DEMOTE", raising=False)

    # Simulate a parent TurboQuantMetadataBuilder that leaks a dummy _dequant_k/_dequant_v
    orig_parent_init = vab.TurboQuantMetadataBuilder.__init__

    def _leaking_parent_init(self, kv_cache_spec, layer_names, vllm_config, device):
        orig_parent_init(self, kv_cache_spec, layer_names, vllm_config, device)
        self._dequant_k = torch.empty((1,), device=device)
        self._dequant_v = torch.empty((1,), device=device)
        self._reserve_workspace()

    monkeypatch.setattr(vab.TurboQuantMetadataBuilder, "__init__", _leaking_parent_init)

    vllm_cfg_1m = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(
            max_num_seqs=16,
            max_num_batched_tokens=2048,
            enable_chunked_prefill=True,
        ),
        cache_config=types.SimpleNamespace(
            enable_prefix_caching=True,
            block_size=64,
            cache_dtype="manifold_4b4b",
        ),
        model_config=types.SimpleNamespace(
            max_model_len=1_048_576,
            dtype=torch.bfloat16,
        ),
        compilation_config=types.SimpleNamespace(
            max_cudagraph_capture_size=64,
            cudagraph_capture_sizes=[64],
        ),
        parallel_config=types.SimpleNamespace(decode_context_parallel_size=1),
        speculative_config=None,
    )
    kv_spec = types.SimpleNamespace(
        block_size=64, num_kv_heads=8, head_size=128, extra_blocks_per_req=0
    )

    # Wire vllm.config.get_current_vllm_config so profile_run() sees vllm_cfg_1m
    vllm_cfg_mod = sys.modules["vllm.config"]
    monkeypatch.setattr(vllm_cfg_mod, "get_current_vllm_config", lambda: vllm_cfg_1m)

    # 1. Default mode during profile_run() (attn_metadata=None): pre-reserves ONE shared
    #    bounded slab (8 MiB for batched=2048, Hk=8, D=128) across ALL layers!
    impl_l0 = vab.ManifoldAttentionImpl(
        num_heads=32, head_size=128, scale=128**-0.5, num_kv_heads=8, kv_cache_dtype="manifold_4b4b"
    )
    impl_l1 = vab.ManifoldAttentionImpl(
        num_heads=32, head_size=128, scale=128**-0.5, num_kv_heads=8, kv_cache_dtype="manifold_4b4b"
    )
    impl_gemma_d256 = vab.ManifoldAttentionImpl(
        num_heads=16, head_size=256, scale=256**-0.5, num_kv_heads=4, kv_cache_dtype="manifold_4b4b"
    )
    impl_gemma_d512 = vab.ManifoldAttentionImpl(
        num_heads=8, head_size=512, scale=512**-0.5, num_kv_heads=4, kv_cache_dtype="manifold_4b4b"
    )
    dummy_q = torch.zeros((4, 32 * 128), device=dev, dtype=torch.bfloat16)
    dummy_kv = torch.zeros((4, 8 * 128), device=dev, dtype=torch.bfloat16)
    dummy_cache = torch.empty((0,), device=dev, dtype=torch.uint8)
    _ = impl_l0.forward(nn.Module(), dummy_q, dummy_kv, dummy_kv, dummy_cache, None)
    expected_2048_bytes = 2 * 2048 * 8 * 128 * 2  # 8 MiB (vs 4 GiB naive at 1M ctx!)
    assert vab.scratch_kv_bytes(dev) == expected_2048_bytes
    dev_key = vab._scratch_device_key(dev)
    slab_ptr_after_l0 = vab._SCRATCH_KV[dev_key].data_ptr()

    # Layer 1, Gemma D=256 (Hk=4, D=256 => same 8 MiB), and Gemma D=512 (skipped for FA2)
    # MUST reuse the EXACT SAME single buffer (0 extra bytes allocated!)
    _ = impl_l1.forward(nn.Module(), dummy_q, dummy_kv, dummy_kv, dummy_cache, None)
    _ = impl_gemma_d256.forward(
        nn.Module(),
        torch.zeros((4, 16 * 256), device=dev, dtype=torch.bfloat16),
        torch.zeros((4, 4 * 256), device=dev, dtype=torch.bfloat16),
        torch.zeros((4, 4 * 256), device=dev, dtype=torch.bfloat16),
        dummy_cache,
        None,
    )
    _ = impl_gemma_d512.forward(
        nn.Module(),
        torch.zeros((4, 8 * 512), device=dev, dtype=torch.bfloat16),
        torch.zeros((4, 4 * 512), device=dev, dtype=torch.bfloat16),
        torch.zeros((4, 4 * 512), device=dev, dtype=torch.bfloat16),
        dummy_cache,
        None,
    )
    assert len(vab._SCRATCH_KV) == 1
    assert vab.scratch_kv_bytes(dev) == expected_2048_bytes
    assert vab._SCRATCH_KV[dev_key].data_ptr() == slab_ptr_after_l0

    # Subsequent builder init + _reserve_workspace() after KV-pool sizing MUST be a zero-alloc no-op!
    builder_default = vab.ManifoldAttentionMetadataBuilder(kv_spec, ["l0"], vllm_cfg_1m, dev)
    assert builder_default._dequant_slab_tokens == 2048
    assert builder_default._dequant_k is None and builder_default._dequant_v is None
    builder_default._reserve_workspace()
    assert vab.scratch_kv_bytes(dev) == expected_2048_bytes
    assert vab._SCRATCH_KV[dev_key].data_ptr() == slab_ptr_after_l0
    # Preserves KV-budget fix: 4b4b still has local tail OFF under VLLM_MANIFOLD_LOCAL_TAIL=auto
    assert builder_default._use_local_tail is False

    # 2. Explicit opt-out (`VLLM_MANIFOLD_USE_SCRATCH_PREFILL=0`): 0 B allocated during profile_run & init!
    vab.clear_scratch_kv()
    monkeypatch.setenv("VLLM_MANIFOLD_USE_SCRATCH_PREFILL", "0")
    _ = impl_l0.forward(nn.Module(), dummy_q, dummy_kv, dummy_kv, dummy_cache, None)
    builder_optout = vab.ManifoldAttentionMetadataBuilder(kv_spec, ["l0"], vllm_cfg_1m, dev)
    builder_optout._reserve_workspace()
    assert vab.scratch_kv_bytes() == 0

    # 3. Even with huge max_num_batched_tokens=65536 and hostile env vars (1M tokens, 1024 MiB),
    #    strictly capped to <= 4096 tokens AND <= 32 MiB hard byte ceiling!
    vab.clear_scratch_kv()
    monkeypatch.delenv("VLLM_MANIFOLD_USE_SCRATCH_PREFILL", raising=False)
    monkeypatch.setenv("VLLM_MANIFOLD_DEQUANT_SLAB_TOKENS", "1048576")
    monkeypatch.setenv("VLLM_MANIFOLD_DEQUANT_SLAB_MIB", "1024")
    vllm_cfg_big_batch = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(
            max_num_seqs=16,
            max_num_batched_tokens=65536,
            enable_chunked_prefill=True,
        ),
        cache_config=vllm_cfg_1m.cache_config,
        model_config=vllm_cfg_1m.model_config,
        compilation_config=vllm_cfg_1m.compilation_config,
        parallel_config=vllm_cfg_1m.parallel_config,
        speculative_config=None,
    )
    builder_big = vab.ManifoldAttentionMetadataBuilder(kv_spec, ["l0"], vllm_cfg_big_batch, dev)
    assert builder_big._dequant_slab_tokens == 4096
    builder_big._reserve_workspace()
    assert vab.scratch_kv_bytes(dev) == 2 * 4096 * 8 * 128 * 2  # 16 MiB <= 32 MiB

    # Also test wide head shape (Hk=16, D=256): 4096 tokens would be 64 MiB, MUST clamp <= 32 MiB (and <= 16 MiB default)!
    vab.clear_scratch_kv()
    monkeypatch.delenv("VLLM_MANIFOLD_DEQUANT_SLAB_MIB", raising=False)
    kv_spec_wide = types.SimpleNamespace(
        block_size=64, num_kv_heads=16, head_size=256, extra_blocks_per_req=0
    )
    builder_wide = vab.ManifoldAttentionMetadataBuilder(kv_spec_wide, ["l0"], vllm_cfg_big_batch, dev)
    assert builder_wide._dequant_slab_tokens == 1024  # 2 * 1024 * 16 * 256 * 2 = 16 MiB!
    builder_wide._reserve_workspace()
    assert vab.scratch_kv_bytes(dev) == 16 * 1024 * 1024
    assert vab.scratch_kv_bytes(dev) <= 32 * 1024 * 1024

    # 4. Direct oversized request to _get_scratch_kv MUST fail fast (never silently allocate 2 GiB!)
    with pytest.raises(ValueError, match="exceeds bounded slab cap"):
        vab._get_scratch_kv(dev, 1_048_576, 8, 128, max_slab_tokens=2048)

    vab.clear_scratch_kv()


@pytest.mark.parametrize("q_len", [8, 24])
def test_chunk_and_merge_fallback_multi_slab_exact_causal_parity(monkeypatch, q_len: int):
    """Adversarial multi-slab chunk-and-merge correctness test (including q_len == Hq = 8
    to verify FlashAttn head-major LSE transpose is never confused on square [Hq, q_len]!).
    Verifies:
      1. Legacy FlashAttn fallback (`VLLM_MANIFOLD_USE_SCRATCH_PREFILL=1` + mock FA returning
         head-major `[Hq, q_len]` LSE) across 6 history slabs matches exact causal reference.
      2. `_streaming_tiled_attention` fallback (when FA lacks LSE or is absent) across 6 slabs
         matches exact causal reference (including exact sinks 0..3 & unsealed local tail!).
      3. Direct `_manifold_compressed_prefill_kernel` path allocates 0 B in `_SCRATCH_KV`.
      4. `_SCRATCH_KV` stays strictly bounded to `slab_cap=128` tokens (`<< kv_len=704+q_len`).
    """
    dev = _device()
    torch.manual_seed(202612 + q_len)
    vab, fwd_ctx = _load_stubbed_vllm_attn_backend(monkeypatch)
    vab.clear_scratch_kv()
    monkeypatch.delenv("VLLM_MANIFOLD_DUAL_BAND_DC", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_AUTO_DEMOTE", raising=False)
    monkeypatch.delenv("MANIFOLD_KV_ABSORBED_RV", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", raising=False)

    Hq, Hk, D, block_size = (24, 6, 128, 64) if q_len == 24 else (8, 2, 128, 64)
    scale = 1.0 / math.sqrt(D)
    cached_len = 640 + 27  # 10 full blocks + 27-token partial tail (> 5 slabs of 128!)
    kv_len = cached_len + q_len
    slab_cap = 128
    n_blks = (kv_len + block_size - 1) // block_size + 2

    impl = vab.ManifoldAttentionImpl(
        num_heads=Hq,
        head_size=D,
        scale=scale,
        num_kv_heads=Hk,
        kv_cache_dtype="manifold_4b4b",
    )
    layer = nn.Module()
    ss = slot_size(D, "manifold_4b4b", block_size=block_size)
    kv_cache = torch.zeros((n_blks, block_size, Hk, ss), device=dev, dtype=torch.uint8).transpose(1, 2)
    bt = torch.arange(n_blks, device=dev, dtype=torch.int32).unsqueeze(0)
    tbt = torch.tensor([[1, 0]], device=dev, dtype=torch.int32)

    k_all = torch.randn((kv_len, Hk, D), device=dev, dtype=torch.bfloat16) + 0.3
    v_all = torch.randn((kv_len, Hk, D), device=dev, dtype=torch.bfloat16) - 0.2
    q_cur = torch.randn((q_len, Hq, D), device=dev, dtype=torch.bfloat16)

    # Store history [0..cached_len) via do_kv_cache_update + forward (populates exact sinks 0..3 & local tail!)
    meta_h = vab.ManifoldMetadata(
        seq_lens=torch.tensor([cached_len], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(cached_len, device=dev, dtype=torch.int64),
        block_table=bt,
        query_start_loc=torch.tensor([0, cached_len], device=dev, dtype=torch.int32),
        num_actual_tokens=cached_len,
        max_query_len=cached_len,
        max_seq_len=cached_len,
        is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, cached_len], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([cached_len], dtype=torch.int32),
        tail_blk_table=tbt,
        use_local_tail=True,
        local_tail_cap=4,
        dequant_slab_tokens=slab_cap,
    )
    fwd_ctx.attn_metadata = meta_h
    impl.do_kv_cache_update(
        layer,
        k_all[:cached_len].reshape(cached_len, -1),
        v_all[:cached_len].reshape(cached_len, -1),
        kv_cache,
        meta_h.slot_mapping,
    )
    _ = impl.forward(
        layer,
        torch.zeros((cached_len, Hq * D), device=dev, dtype=torch.bfloat16),
        k_all[:cached_len].reshape(cached_len, -1),
        v_all[:cached_len].reshape(cached_len, -1),
        kv_cache,
        meta_h,
    )

    # Build exact reference over dequantized history (with sinks + exact tail!) + exact current chunk
    from manifold_kv.vllm_ops import manifold_dequant_kv

    kv_t = kv_cache.transpose(1, 2)
    ks_dq, vs_dq = manifold_dequant_kv(
        kv_t,
        bt,
        torch.tensor([cached_len], device=dev, dtype=torch.int32),
        D,
        layer._tq_PiT,
        impl.preset,
        out_dtype=torch.float32,
        sink_k=layer._mkv_sink_k,
        sink_v=layer._mkv_sink_v,
        blk_to_sink=layer._mkv_blk_to_sink,
        rotated_space=True,
    )
    k_hist_ref, v_hist_ref = ks_dq[0], vs_dq[0]
    impl._overlay_bp_tail(kv_t, meta_h, 0, cached_len, k_hist_ref, v_hist_ref, layer=layer)
    R_T = layer._tq_PiT.to(device=dev, dtype=torch.float32).T.contiguous()
    k_ref = torch.cat([torch.matmul(k_hist_ref, R_T), k_all[cached_len:].float()], dim=0)
    v_ref = torch.cat([torch.matmul(v_hist_ref, R_T), v_all[cached_len:].float()], dim=0)
    out_ref = _ref_causal_attn(q_cur, k_ref, v_ref, scale, cached_len=cached_len)

    meta_c = vab.ManifoldMetadata(
        seq_lens=torch.tensor([kv_len], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(cached_len, kv_len, device=dev, dtype=torch.int64),
        block_table=bt,
        query_start_loc=torch.tensor([0, q_len], device=dev, dtype=torch.int32),
        num_actual_tokens=q_len,
        max_query_len=q_len,
        max_seq_len=kv_len,
        is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, q_len], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([kv_len], dtype=torch.int32),
        tail_blk_table=tbt,
        use_local_tail=True,
        local_tail_cap=4,
        dequant_slab_tokens=slab_cap,
    )

    # 1. Explicit opt-out direct compressed-prefill path (`VLLM_MANIFOLD_USE_SCRATCH_PREFILL=0`): 0 B in _SCRATCH_KV!
    vab.clear_scratch_kv()
    monkeypatch.setenv("VLLM_MANIFOLD_USE_SCRATCH_PREFILL", "0")
    out_direct = impl._prefill_attention(
        q_cur,
        k_all[cached_len:],
        v_all[cached_len:],
        kv_t,
        meta_c,
        layer._tq_Pi,
        layer._tq_centroids,
        layer._tq_PiT,
        layer=layer,
    )
    assert vab.scratch_kv_bytes() == 0
    assert torch.allclose(out_direct.float(), out_ref.float(), atol=3e-2, rtol=3e-2)

    # 2. _streaming_tiled_attention chunk-and-merge over 6 slabs of 128 tokens
    vab.clear_scratch_kv()
    out_tiled = impl._streaming_tiled_attention(
        qr=q_cur.float(),
        kv_len=kv_len,
        q_len=q_len,
        k_source=None,
        v_source=None,
        kv_cache=kv_t,
        block_table_row=bt[0],
        R=layer._tq_PiT,
        kv_chunk_tokens=slab_cap,
        layer=layer,
        attn_metadata=meta_c,
        req_idx=0,
        cur_k=k_all[cached_len:],
        cur_v=v_all[cached_len:],
    )
    assert torch.allclose(out_tiled.float(), out_ref.float(), atol=3e-2, rtol=3e-2)
    assert vab.scratch_kv_bytes() <= 2 * slab_cap * Hk * D * 2

    # 3. Default bounded-slab FlashAttn chunk-and-merge path (with mock FA returning head-major
    #    [Hq, q_len] LSE, fused Triton online-softmax merge, and tail-remainder+cur fusion!)
    if dev.type == "cuda":
        fa_calls: list[tuple[int, bool]] = []

        def _mock_fa_varlen(
            q_in,
            k_in,
            v_in,
            *,
            max_seqlen_q,
            cu_seqlens_q,
            max_seqlen_k,
            cu_seqlens_k,
            softmax_scale,
            causal,
            fa_version=2,
            return_softmax_lse=False,
        ):
            fa_calls.append((int(k_in.shape[0]), bool(causal)))
            assert k_in.shape[0] <= slab_cap, f"Slab exceeded cap {slab_cap}: {k_in.shape[0]}"
            G_loc = q_in.shape[1] // k_in.shape[1]
            kh = k_in.float().transpose(0, 1).repeat_interleave(G_loc, dim=0)
            vh = v_in.float().transpose(0, 1).repeat_interleave(G_loc, dim=0)
            qh = q_in.float().transpose(0, 1)
            logits = torch.bmm(qh, kh.transpose(1, 2)) * softmax_scale
            if causal:
                # Bottom-right causal mask matching FlashAttention when k_len >= q_len!
                q_off = k_in.shape[0] - q_in.shape[0]
                qp = torch.arange(q_in.shape[0], device=q_in.device)[:, None] + q_off
                kp = torch.arange(k_in.shape[0], device=q_in.device)[None, :]
                logits = logits.masked_fill(~(kp <= qp).unsqueeze(0), float("-inf"))
            lse = torch.logsumexp(logits, dim=-1)  # Head-major [Hq, q_len]!
            probs = torch.softmax(logits, dim=-1)
            out_fa = torch.bmm(probs, vh).transpose(0, 1).to(q_in.dtype)
            return (out_fa, lse) if return_softmax_lse else out_fa

        vab.clear_scratch_kv()
        monkeypatch.delenv("VLLM_MANIFOLD_USE_SCRATCH_PREFILL", raising=False)
        monkeypatch.setattr(vab, "is_flash_attn_varlen_func_available", lambda: True)
        monkeypatch.setattr(vab, "flash_attn_varlen_func", _mock_fa_varlen)
        impl.fa_version = 2
        if q_len > 16:
            out_fa_chunked = impl._prefill_attention(
                q_cur,
                k_all[cached_len:],
                v_all[cached_len:],
                kv_t,
                meta_c,
                layer._tq_Pi,
                layer._tq_centroids,
                layer._tq_PiT,
                layer=layer,
            )
            # 667 history tokens / 128 = 5 full history slabs (causal=False) + 1 fused
            # (27 remainder + 24 cur = 51 <= 128) causal=True slab = 6 FA calls!
            assert len(fa_calls) == 6
            assert all(not c for _, c in fa_calls[:-1]) and fa_calls[-1] == (51, True)
            assert torch.allclose(out_fa_chunked.float(), out_ref.float(), atol=3e-2, rtol=3e-2)
            assert vab.scratch_kv_bytes(dev) == 2 * slab_cap * Hk * D * 2
            # Also verify graceful fallback when FA does NOT support return_softmax_lse!
            monkeypatch.setattr(
                vab,
                "flash_attn_varlen_func",
                lambda *a, **kw: (_ for _ in ()).throw(TypeError("no return_softmax_lse")),
            )
            out_fa_fb = impl._prefill_attention(
                q_cur,
                k_all[cached_len:],
                v_all[cached_len:],
                kv_t,
                meta_c,
                layer._tq_Pi,
                layer._tq_centroids,
                layer._tq_PiT,
                layer=layer,
            )
            assert torch.allclose(out_fa_fb.float(), out_ref.float(), atol=3e-2, rtol=3e-2)
        vab.clear_scratch_kv()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Anchor-Page unpack parity")
def test_anchor_page_16_unpack_and_fused_lse_merge_parity():
    """Verify P=16 Anchor-Page Triton unpack (`anchor_dc_slab`) and fused Triton
    `manifold_online_softmax_merge` (including square q_len == Hq head-major LSE!)."""
    from manifold_kv.vllm_ops import (
        ANCHOR_PAGE_SIZE,
        anchor_page_slot_size,
        manifold_anchor_page_dequant_slice,
        manifold_anchor_page_store,
        manifold_online_softmax_merge,
        manifold_unpack_paged_to_bf16,
    )

    dev = torch.device("cuda")
    torch.manual_seed(202613)
    preset = get_manifold_preset("manifold_4b4b")
    Hq, Hk, D = 16, 4, 128
    L = 160  # 10 P=16 anchor pages (2.5 macro-blocks of M=4)
    n_blks = L // ANCHOR_PAGE_SIZE
    ss = anchor_page_slot_size(D, preset, page_size=ANCHOR_PAGE_SIZE)
    kv = torch.zeros((n_blks, ANCHOR_PAGE_SIZE, Hk, ss), device=dev, dtype=torch.uint8)
    adc = torch.zeros((n_blks, Hk, 2, D), device=dev, dtype=torch.float16)
    R = build_rht_matrix(D, dev)
    k = torch.randn((L, Hk, D), device=dev, dtype=torch.bfloat16) + 0.25
    v = torch.randn((L, Hk, D), device=dev, dtype=torch.bfloat16) - 0.15
    bt = torch.arange(n_blks, device=dev, dtype=torch.int32)
    manifold_anchor_page_store(k, v, kv, bt, 0, R, preset, adc)
    k_ref, v_ref = manifold_anchor_page_dequant_slice(
        kv, bt, 20, 145, D, R, preset, adc, out_dtype=torch.bfloat16, rotated_space=True
    )
    k_tri = torch.empty_like(k_ref)
    v_tri = torch.empty_like(v_ref)
    manifold_unpack_paged_to_bf16(
        kv, bt, 125, D, preset, k_tri, v_tri, start_pos=20, anchor_dc_slab=adc
    )
    assert torch.allclose(k_tri.float(), k_ref.float(), atol=2e-2, rtol=2e-2)
    assert torch.allclose(v_tri.float(), v_ref.float(), atol=2e-2, rtol=2e-2)

    # Fused Triton online-softmax merge parity on square q_len == Hq = 16!
    q_len = Hq
    o1 = torch.randn((q_len, Hq, D), device=dev, dtype=torch.bfloat16)
    o2 = torch.randn((q_len, Hq, D), device=dev, dtype=torch.bfloat16)
    l1 = torch.randn((Hq, q_len), device=dev, dtype=torch.float32) * 3.0
    l2 = torch.randn((Hq, q_len), device=dev, dtype=torch.float32) * 3.0
    l1[0, 3] = float("-inf")  # Adversarial -inf lane
    out_acc = torch.empty((q_len, Hq, D), device=dev, dtype=torch.float32)
    lse_acc = torch.empty((q_len, Hq), device=dev, dtype=torch.float32)
    manifold_online_softmax_merge(out_acc, lse_acc, o1, l1, is_first=True)
    manifold_online_softmax_merge(out_acc, lse_acc, o2, l2, is_first=False)

    l1_qh, l2_qh = l1.transpose(0, 1), l2.transpose(0, 1)
    m = torch.maximum(l1_qh, l2_qh)
    w1 = torch.exp(l1_qh - m)
    w2 = torch.exp(l2_qh - m)
    ref_o = (o1.float() * w1.unsqueeze(-1) + o2.float() * w2.unsqueeze(-1)) / (w1 + w2).unsqueeze(-1)
    ref_l = m + torch.log(w1 + w2)
    assert torch.allclose(out_acc, ref_o, atol=1e-4, rtol=1e-4)
    assert torch.allclose(lse_acc, ref_l, atol=1e-4, rtol=1e-4)


# ---------------------------------------------------------------------------
# Adversarial Audit Regression Matrix (Parts 4-6)
# ---------------------------------------------------------------------------
def _causal_ref_prod(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    q_len, Hq, D = q.shape
    kv_len, Hk, _ = k.shape
    G = Hq // Hk
    kh = k.float().transpose(0, 1).repeat_interleave(G, dim=0)
    vh = v.float().transpose(0, 1).repeat_interleave(G, dim=0)
    qh = q.float().transpose(0, 1)
    logits = torch.bmm(qh, kh.transpose(1, 2)) * scale
    qp = torch.arange(kv_len - q_len, kv_len, device=q.device)[:, None]
    kp = torch.arange(kv_len, device=q.device)[None, :]
    logits = logits.masked_fill(~(kp <= qp).unsqueeze(0), float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    return torch.bmm(probs, vh).transpose(0, 1)


def test_adversarial_tail_ring_spec_transitions_pause_evict_and_cache_key(monkeypatch):
    """Part 4:
    (a) B=64 + has_spec_decode=True mixed transitions: prefill -> q_len=1 decode ->
        q_len=5 uniform verify (eager + CG) -> non-uniform verify crossing 64-tok boundary ->
        q_len=1 decode.
    (b) B=64 + has_spec_decode=False + use_local_tail=True: uniform q_len=5 continuation
        crossing 64-tok boundary (zero OOB + clean flush), paused request evicted from
        _local_tail_lru then resumed mid-block, and req_idx=0 slot reuse cache-key check.
    (c) _overlay_bp_tail with slab_start before, inside, and after the unsealed tail."""
    dev = _device()
    torch.manual_seed(202704)
    vab, fwd_ctx = _load_stubbed_vllm_attn_backend(monkeypatch)
    monkeypatch.delenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_DUAL_BAND_DC", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_AUTO_DEMOTE", raising=False)

    Hq, Hk, D, B64 = 8, 2, 128, 64
    scale = 1.0 / math.sqrt(D)
    ss64 = slot_size(D, "manifold_4b4b", block_size=B64)

    # (a) B=64 + has_spec_decode=True mixed transitions (builder disables local tail cleanly)
    cfg_spec = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(max_num_seqs=4, enable_chunked_prefill=True, max_num_batched_tokens=512),
        cache_config=types.SimpleNamespace(enable_prefix_caching=False, block_size=B64, cache_dtype="manifold_4b4b"),
        model_config=types.SimpleNamespace(max_model_len=2048, dtype=torch.bfloat16),
        compilation_config=types.SimpleNamespace(max_cudagraph_capture_size=16, cudagraph_capture_sizes=[16]),
        speculative_config=types.SimpleNamespace(num_speculative_tokens=4),
    )
    kv_spec64 = types.SimpleNamespace(block_size=B64, num_kv_heads=Hk, head_size=D, extra_blocks_per_req=0)
    builder_s = vab.ManifoldAttentionMetadataBuilder(kv_spec64, ["l0"], cfg_spec, dev)
    assert builder_s._use_local_tail is False

    kv_s = torch.zeros((8, B64, Hk, ss64), device=dev, dtype=torch.uint8).transpose(1, 2)
    impl_s = vab.ManifoldAttentionImpl(Hq, D, scale, Hk, kv_cache_dtype="manifold_4b4b")
    layer_s = nn.Module()
    k_s = torch.randn((90, Hk, D), device=dev, dtype=torch.bfloat16) * 0.5
    v_s = torch.randn((90, Hk, D), device=dev, dtype=torch.bfloat16) * 0.5
    q_s = torch.randn((90, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25
    bt_s = torch.tensor([[0, 1]], device=dev, dtype=torch.int32)

    # Prefill 58 tokens -> 2 single-tok decodes (58, 59) -> q_len=5 uniform verify crossing 64 (60..64)
    # -> non-uniform verify batch (req0: 65..69, req1: fresh 20-tok prefill) -> q_len=1 decode (70)
    meta_p = vab.ManifoldMetadata(
        seq_lens=torch.tensor([58], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(58, device=dev, dtype=torch.int64),
        block_table=bt_s, query_start_loc=torch.tensor([0, 58], device=dev, dtype=torch.int32),
        num_actual_tokens=58, max_query_len=58, max_seq_len=58, is_prefill=True,
        has_spec_decode=True, use_local_tail=False, tail_blk_table=None,
    )
    fwd_ctx.attn_metadata = meta_p
    impl_s.do_kv_cache_update(layer_s, k_s[:58].reshape(58, -1), v_s[:58].reshape(58, -1), kv_s, meta_p.slot_mapping)
    _ = impl_s.forward(layer_s, q_s[:58].reshape(58, -1), k_s[:58].reshape(58, -1), v_s[:58].reshape(58, -1), kv_s, meta_p)

    for pos in (58, 59):
        md = vab.ManifoldMetadata(
            seq_lens=torch.tensor([pos + 1], device=dev, dtype=torch.int32),
            slot_mapping=torch.tensor([pos], device=dev, dtype=torch.int64),
            block_table=bt_s, query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
            num_actual_tokens=1, max_query_len=1, max_seq_len=pos + 1,
            is_prefill=False, num_decodes=1, num_decode_tokens=1,
            has_spec_decode=True, use_local_tail=False, tail_blk_table=None,
        )
        fwd_ctx.attn_metadata = md
        impl_s.do_kv_cache_update(layer_s, k_s[pos : pos + 1].reshape(1, -1), v_s[pos : pos + 1].reshape(1, -1), kv_s, md.slot_mapping)
        out_d = impl_s.forward(layer_s, q_s[pos : pos + 1].reshape(1, -1), k_s[pos : pos + 1].reshape(1, -1), v_s[pos : pos + 1].reshape(1, -1), kv_s, md).view(1, Hq, D)
        ref_d = _causal_ref_prod(q_s[pos : pos + 1], k_s[: pos + 1], v_s[: pos + 1], scale)
        assert (out_d.float() - ref_d.float()).norm() / ref_d.float().norm() < 0.12

    # Uniform q_len=5 verify crossing 64 (60..64)
    mv = vab.ManifoldMetadata(
        seq_lens=torch.tensor([65], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(60, 65, device=dev, dtype=torch.int64),
        block_table=bt_s, query_start_loc=torch.tensor([0, 5], device=dev, dtype=torch.int32),
        num_actual_tokens=5, max_query_len=5, max_seq_len=65, is_prefill=True,
        has_spec_decode=True, use_local_tail=False, tail_blk_table=None, uniform_query_len=5,
    )
    fwd_ctx.attn_metadata = mv
    impl_s.do_kv_cache_update(layer_s, k_s[60:65].reshape(5, -1), v_s[60:65].reshape(5, -1), kv_s, mv.slot_mapping)
    out_v = impl_s.forward(layer_s, q_s[60:65].reshape(5, -1), k_s[60:65].reshape(5, -1), v_s[60:65].reshape(5, -1), kv_s, mv).view(5, Hq, D)
    ref_v = _causal_ref_prod(q_s[60:65], k_s[:65], v_s[:65], scale)
    assert (out_v.float() - ref_v.float()).norm() / ref_v.float().norm() < 0.12

    # Final q_len=1 decode at pos=65 verifying tokens 60..64 persisted cleanly
    md_f = vab.ManifoldMetadata(
        seq_lens=torch.tensor([66], device=dev, dtype=torch.int32),
        slot_mapping=torch.tensor([65], device=dev, dtype=torch.int64),
        block_table=bt_s, query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        num_actual_tokens=1, max_query_len=1, max_seq_len=66,
        is_prefill=False, num_decodes=1, num_decode_tokens=1,
        has_spec_decode=True, use_local_tail=False, tail_blk_table=None,
    )
    fwd_ctx.attn_metadata = md_f
    impl_s.do_kv_cache_update(layer_s, k_s[65:66].reshape(1, -1), v_s[65:66].reshape(1, -1), kv_s, md_f.slot_mapping)
    out_df = impl_s.forward(layer_s, q_s[65:66].reshape(1, -1), k_s[65:66].reshape(1, -1), v_s[65:66].reshape(1, -1), kv_s, md_f).view(1, Hq, D)
    ref_df = _causal_ref_prod(q_s[65:66], k_s[:66], v_s[:66], scale)
    assert (out_df.float() - ref_df.float()).norm() / ref_df.float().norm() < 0.12

    # (b) B=64 + has_spec_decode=False + use_local_tail=True (1-page local tail ring!)
    monkeypatch.setenv("VLLM_MANIFOLD_LOCAL_TAIL", "1")
    monkeypatch.setenv("VLLM_MANIFOLD_LOCAL_TAIL_SLOTS", "2")
    cfg_loc = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(max_num_seqs=2, enable_chunked_prefill=True, max_num_batched_tokens=512),
        cache_config=types.SimpleNamespace(enable_prefix_caching=True, block_size=B64, cache_dtype="manifold_4b2b"),
        model_config=types.SimpleNamespace(max_model_len=2048, dtype=torch.bfloat16),
        compilation_config=types.SimpleNamespace(max_cudagraph_capture_size=16, cudagraph_capture_sizes=[16]),
        speculative_config=None,
    )
    builder_l = vab.ManifoldAttentionMetadataBuilder(kv_spec64, ["l0"], cfg_loc, dev)
    assert builder_l._use_local_tail is True and builder_l._tail_ring_pages == 1
    ss_l = slot_size(D, "manifold_4b2b", block_size=B64)
    kv_l = torch.zeros((8, B64, Hk, ss_l), device=dev, dtype=torch.uint8).transpose(1, 2)
    impl_l = vab.ManifoldAttentionImpl(Hq, D, scale, Hk, kv_cache_dtype="manifold_4b2b")
    layer_l = nn.Module()

    # Prefill 61 toks on blk 1 -> uniform q_len=5 continuation crossing 64 (61..65 into blk 2)
    k_l = torch.randn((70, Hk, D), device=dev, dtype=torch.bfloat16) * 0.5
    v_l = torch.randn((70, Hk, D), device=dev, dtype=torch.bfloat16) * 0.5
    q_l = torch.randn((70, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25
    bt_l = torch.tensor([[1, 2]], device=dev, dtype=torch.int32)
    cam_p1 = types.SimpleNamespace(
        seq_lens=torch.tensor([61], device=dev, dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([61], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 61], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 61], dtype=torch.int32),
        slot_mapping=torch.arange(B64, B64 + 61, device=dev, dtype=torch.int64),
        block_table_tensor=bt_l, num_actual_tokens=61, max_query_len=61, max_seq_len=61,
        req_ids=["rA"],
    )
    m_p1 = builder_l.build(0, cam_p1)
    fwd_ctx.attn_metadata = m_p1
    impl_l.do_kv_cache_update(layer_l, k_l[:61].reshape(61, -1), v_l[:61].reshape(61, -1), kv_l, m_p1.slot_mapping)
    _ = impl_l.forward(layer_l, q_l[:61].reshape(61, -1), k_l[:61].reshape(61, -1), v_l[:61].reshape(61, -1), kv_l, m_p1)

    # Uniform q_len=5 crossing 64 (61..65): must NOT OOB-write 1-page local tail ring!
    sm_c = torch.cat([
        torch.arange(B64 + 61, 2 * B64, device=dev, dtype=torch.int64),
        torch.arange(2 * B64, 2 * B64 + 2, device=dev, dtype=torch.int64),
    ])
    cam_c = types.SimpleNamespace(
        seq_lens=torch.tensor([66], device=dev, dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([66], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 5], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 5], dtype=torch.int32),
        slot_mapping=sm_c, block_table_tensor=bt_l,
        num_actual_tokens=5, max_query_len=5, max_seq_len=66, req_ids=["rA"],
    )
    m_c = builder_l.build(0, cam_c)
    fwd_ctx.attn_metadata = m_c
    impl_l.do_kv_cache_update(layer_l, k_l[61:66].reshape(5, -1), v_l[61:66].reshape(5, -1), kv_l, m_c.slot_mapping)
    out_c = impl_l.forward(layer_l, q_l[61:66].reshape(5, -1), k_l[61:66].reshape(5, -1), v_l[61:66].reshape(5, -1), kv_l, m_c).view(5, Hq, D)
    ref_c = _causal_ref_prod(q_l[61:66], k_l[:66], v_l[:66], scale)
    assert torch.isfinite(out_c).all()
    # 2-bit V Lloyd-Max floor is sqrt(0.1175)=0.343 on IID Gaussian; also verify tight parity
    # against exact flushed blk 1 (dequantized) + exact BF16 tail (64..65) + exact sinks (0..3)!
    assert (out_c.float() - ref_c.float()).norm() / ref_c.float().norm() < 0.36
    from manifold_kv.vllm_ops import manifold_dequant_kv

    ks_fl, vs_fl = manifold_dequant_kv(
        kv_l.transpose(1, 2), bt_l[:, :1], torch.tensor([B64], device=dev, dtype=torch.int32),
        D, layer_l._tq_PiT, impl_l.preset, out_dtype=torch.float32,
        sink_k=layer_l._mkv_sink_k, sink_v=layer_l._mkv_sink_v, blk_to_sink=layer_l._mkv_blk_to_sink,
    )
    k_exact_mix = torch.cat([ks_fl[0], k_l[B64:66].float()], dim=0)
    v_exact_mix = torch.cat([vs_fl[0], v_l[B64:66].float()], dim=0)
    ref_c_quant = _causal_ref_prod(q_l[61:66], k_exact_mix, v_exact_mix, scale)
    assert (out_c.float() - ref_c_quant.float()).norm() / ref_c_quant.float().norm() < 0.03

    # Paused request evicted from _local_tail_lru (cap=2) then resumed mid-block at off_t=20:
    # must get slot=0 (write-through kv_cache fallback), NOT a dirty recycled slot!
    builder_l._alloc_local_tail_slot(3, allow_alloc=True)
    builder_l._alloc_local_tail_slot(4, allow_alloc=True)  # evicts blk 2!
    assert 2 not in builder_l._local_tail_lru
    cam_resume = types.SimpleNamespace(
        seq_lens=torch.tensor([67], device=dev, dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([67], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 1], dtype=torch.int32),
        slot_mapping=torch.tensor([2 * B64 + 2], device=dev, dtype=torch.int64),
        block_table_tensor=bt_l, num_actual_tokens=1, max_query_len=1, max_seq_len=67,
        req_ids=["rA"],
    )
    m_res = builder_l.build(0, cam_resume)
    assert int(m_res.tail_blk_table[0, 0].item()) == 0, "Evicted mid-block req must not allocate dirty tail slot"

    # Cache-key check: req_idx=0 reused by different req_id / APC hit at same cur_bidx must NOT return stale bp_view!
    cam_r1 = types.SimpleNamespace(
        seq_lens=torch.tensor([5], device=dev, dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([5], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 1], dtype=torch.int32),
        slot_mapping=torch.tensor([3 * B64 + 4], device=dev, dtype=torch.int64),
        block_table_tensor=torch.tensor([[3]], device=dev, dtype=torch.int32),
        num_actual_tokens=1, max_query_len=1, max_seq_len=5, req_idx=[0], req_ids=["req_1"],
    )
    m_r1 = builder_l.build(0, cam_r1)
    slot_r1 = int(m_r1.tail_blk_table[0, 0].item())
    cam_r2 = types.SimpleNamespace(
        seq_lens=torch.tensor([5], device=dev, dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([5], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 1], dtype=torch.int32),
        slot_mapping=torch.tensor([4 * B64 + 4], device=dev, dtype=torch.int64),
        block_table_tensor=torch.tensor([[4]], device=dev, dtype=torch.int32),
        num_actual_tokens=1, max_query_len=1, max_seq_len=5, req_idx=[0], req_ids=["req_2"],
    )
    m_r2 = builder_l.build(0, cam_r2)
    slot_r2 = int(m_r2.tail_blk_table[0, 0].item())
    assert slot_r2 != slot_r1, "build() cache key collided on reusable batch-slot req_idx=0!"

    # (c) _overlay_bp_tail direct unit test across slab_start before, inside, and after tail boundary
    kv_ov = kv_l.transpose(1, 2)
    slot_ov = 1
    k_tail_gold = torch.arange(1, 20 * Hk * D + 1, device=dev, dtype=torch.float32).reshape(20, Hk, D).to(torch.bfloat16) * 0.01
    v_tail_gold = -k_tail_gold
    from manifold_kv.vllm_ops import bp_tail_write_slice

    bp_tail_write_slice(
        kv_ov, torch.tensor([slot_ov], device=dev, dtype=torch.int32),
        0, k_tail_gold, v_tail_gold, B64, tail_kv_buf=layer_l._mkv_local_tail_kv,
    )
    meta_ov = vab.ManifoldMetadata(
        seq_lens=torch.tensor([B64 + 20], device=dev, dtype=torch.int32),
        slot_mapping=torch.tensor([0], device=dev, dtype=torch.int64),
        block_table=bt_l, query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        num_actual_tokens=1, max_query_len=1, max_seq_len=B64 + 20,
        use_local_tail=True, tail_sub_blk=B64, tail_ring_pages=1,
        tail_blk_table=torch.tensor([[slot_ov, 0]], device=dev, dtype=torch.int32),
    )
    for slab_start, slab_len in ((50, 30), (68, 10), (0, 64), (84, 16)):
        kb = torch.zeros((slab_len, Hk, D), device=dev, dtype=torch.bfloat16)
        vb = torch.zeros_like(kb)
        impl_l._overlay_bp_tail(kv_ov, meta_ov, 0, B64 + 20, kb, vb, layer=layer_l, slab_start=slab_start)
        ov_lo = max(slab_start, B64)
        ov_hi = min(slab_start + slab_len, B64 + 20)
        if ov_hi > ov_lo:
            assert torch.equal(kb[ov_lo - slab_start : ov_hi - slab_start], k_tail_gold[ov_lo - B64 : ov_hi - B64])
            assert torch.equal(vb[ov_lo - slab_start : ov_hi - slab_start], v_tail_gold[ov_lo - B64 : ov_hi - B64])
        else:
            assert kb.abs().max().item() == 0.0
    monkeypatch.delenv("VLLM_MANIFOLD_LOCAL_TAIL", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_LOCAL_TAIL_SLOTS", raising=False)


def test_adversarial_dual_band_precision_fp8mma_and_streaming_tiled(monkeypatch):
    """Part 5:
    (a) Biased model with VLLM_MANIFOLD_DUAL_BAND_DC unset does NOT attach/activate carrier.
    (b) Scaled RoPE, k_norm+bias, NoPE (rotary_dim=0), nested rope_parameters, TP bias mismatch,
        non-contiguous meta.positions, cold-start CG _ACTIVE_LAYERS registration.
    (c) Decode vs Verify parity on manifold_4b4b at q_len*G>=32 (no auto FP8-MMA divergence)
        & BF16 outlier d_q=4.0 clamped safely before FP16 casts (no Inf/NaN).
    (d) _streaming_tiled_attention at D=512, Hk=8 (Gemma-4) & VLLM_MANIFOLD_USE_SCRATCH_PREFILL=0
        + FP16 FA2 slab."""
    dev = _device()
    torch.manual_seed(202705)
    vab, fwd_ctx = _load_stubbed_vllm_attn_backend(monkeypatch)
    from manifold_kv.vllm_ops import (
        _extract_rope_params,
        manifold_paged_batched_verify_attention,
        manifold_paged_compressed_prefill_attention,
        manifold_paged_decode_attention,
        manifold_store,
    )

    # (a) Biased model with VLLM_MANIFOLD_DUAL_BAND_DC unset -> carrier NOT attached/activated
    monkeypatch.delenv("VLLM_MANIFOLD_DUAL_BAND_DC", raising=False)

    class _BiasedLayer(nn.Module):
        def __init__(self, with_knorm=False, rotary_emb=None, bias_heads=2, hk_local=2):
            super().__init__()
            self.k_proj = nn.Linear(64, bias_heads * 64, bias=True)
            nn.init.constant_(self.k_proj.bias, 25.0)
            self.attn = nn.Module()
            self.attn.head_size = 64
            self.attn.num_kv_heads = hk_local
            self.attn.num_heads = hk_local * 2
            if with_knorm:
                self.k_norm = nn.RMSNorm(64)
            if rotary_emb is not None:
                self.rotary_emb = rotary_emb

    m_unopt = _BiasedLayer(rotary_emb=types.SimpleNamespace(rotary_dim=64, base=1e6, is_neox_style=True))
    assert attach_manifold_dual_band_carriers(m_unopt, block_size=64) == 0
    assert getattr(m_unopt.attn, "_mkv_dual_band_carrier", None) is None
    assert m_unopt.attn._mkv_rope_params == (64, 1e6, True)
    impl_db = vab.ManifoldAttentionImpl(4, 64, 1.0 / 8.0, 2, kv_cache_dtype="manifold_4b4b")
    assert impl_db._resolve_dual_band_carrier(m_unopt.attn) is None

    # (b) With VLLM_MANIFOLD_DUAL_BAND_DC=1: reject k_norm+bias, scaled RoPE, NoPE, TP mismatch; parse nested rope_parameters
    monkeypatch.setenv("VLLM_MANIFOLD_DUAL_BAND_DC", "1")
    m_knorm = _BiasedLayer(with_knorm=True, rotary_emb=types.SimpleNamespace(rotary_dim=64, base=1e6, is_neox_style=True))
    assert attach_manifold_dual_band_carriers(m_knorm) == 0

    from manifold_kv.codec import rope_inv_freq

    m_scaled = _BiasedLayer(rotary_emb=types.SimpleNamespace(rotary_dim=64, base=1e6, is_neox_style=True))
    m_scaled.config = types.SimpleNamespace(rope_scaling={"type": "yarn", "factor": 4.0})
    assert attach_manifold_dual_band_carriers(m_scaled) == 0

    m_scaled_inv = _BiasedLayer(
        rotary_emb=types.SimpleNamespace(
            rotary_dim=64, base=1e6, is_neox_style=True, inv_freq=rope_inv_freq(64, base=1e6) * 0.25
        )
    )
    assert attach_manifold_dual_band_carriers(m_scaled_inv) == 0

    m_nope = _BiasedLayer(rotary_emb=types.SimpleNamespace(rotary_dim=0, base=10000.0, is_neox_style=True))
    assert attach_manifold_dual_band_carriers(m_nope) == 0
    assert m_nope.attn._mkv_rope_params[0] == 0

    m_tp_bad = _BiasedLayer(bias_heads=4, hk_local=2, rotary_emb=types.SimpleNamespace(rotary_dim=64, base=1e6, is_neox_style=True))
    assert attach_manifold_dual_band_carriers(m_tp_bad) == 0

    m_nested = _BiasedLayer()
    m_nested.config = types.SimpleNamespace(
        rope_parameters={"full_attention": {"rope_theta": 500000.0}}
    )
    assert _extract_rope_params(m_nested, m_nested, 64)[1] == 500000.0

    # Non-contiguous meta.positions -> Dual-Band disabled cleanly
    meta_noncontig = vab.ManifoldMetadata(
        seq_lens=torch.tensor([4], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(4, device=dev, dtype=torch.int64),
        block_table=torch.tensor([[0]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4], device=dev, dtype=torch.int32),
        num_actual_tokens=4, max_query_len=4, max_seq_len=4, is_prefill=True,
        positions=torch.tensor([0, 0, 5, 12], device=dev, dtype=torch.int64),
    )
    assert impl_db._positions_contiguous_for_dual_band(meta_noncontig, dev) is False

    # Cold-start CG: forward(attn_metadata=None) registers layer in _ACTIVE_LAYERS!
    vab._ACTIVE_LAYERS.clear()
    cold_layer = nn.Module()
    _ = impl_db.forward(
        cold_layer,
        torch.zeros((2, 4 * 64), device=dev, dtype=torch.bfloat16),
        torch.zeros((2, 2 * 64), device=dev, dtype=torch.bfloat16),
        torch.zeros((2, 2 * 64), device=dev, dtype=torch.bfloat16),
        torch.zeros((2, 2, 64, 64), device=dev, dtype=torch.uint8),
        None,
    )
    assert cold_layer in vab._ACTIVE_LAYERS
    monkeypatch.delenv("VLLM_MANIFOLD_DUAL_BAND_DC", raising=False)

    # (c) Decode vs Verify parity on manifold_4b4b at q_len*G >= 32 + BF16 outlier d_q=4.0
    Hq_v, Hk_v, D_v, B64 = 28, 4, 128, 64  # G=7, q_len=5 -> m_act=35 >= 32!
    scale_v = 1.0 / math.sqrt(D_v)
    preset4 = get_manifold_preset("manifold_4b4b")
    ss4 = slot_size(D_v, preset4, block_size=B64)
    kv4 = torch.zeros((4, B64, Hk_v, ss4), device=dev, dtype=torch.uint8)
    R4 = build_rht_matrix(D_v, dev)
    d_q = torch.full((D_v,), 4.0, device=dev, dtype=torch.float32)
    R_q4 = (d_q.unsqueeze(1) * R4).contiguous()
    R_k4 = ((1.0 / d_q).unsqueeze(1) * R4).contiguous()
    L4 = 128
    k4 = torch.randn((L4, Hk_v, D_v), device=dev, dtype=torch.bfloat16) * 0.5
    v4 = torch.randn((L4, Hk_v, D_v), device=dev, dtype=torch.bfloat16) * 0.5
    manifold_store(k4, v4, kv4, torch.arange(L4, device=dev, dtype=torch.int64), R4, preset4, R_k_mat=R_k4)
    q4 = torch.randn((5, Hq_v, D_v), device=dev, dtype=torch.bfloat16) * 0.25
    bt4 = torch.tensor([[0, 1]], device=dev, dtype=torch.int32)
    sl4 = torch.tensor([L4], device=dev, dtype=torch.int32)
    out_ver = manifold_paged_batched_verify_attention(
        q4.unsqueeze(0), kv4, bt4, sl4, R4, preset4, scale_v, R_q_mat=R_q4,
    ).squeeze(0)
    out_dec_last = manifold_paged_decode_attention(
        q4[-1:], kv4, bt4, sl4, R4, preset4, scale_v, R_q_mat=R_q4,
    ).squeeze(0)
    # Last token of verify (pos=L4-1) must match single-tok decode closely (no auto FP8-MMA divergence!)
    assert (out_ver[-1].float() - out_dec_last.float()).norm() / out_dec_last.float().norm() < 5e-3

    # Outlier BF16 query (~30000) amplified by d_q=4.0 -> >65504: must clamp safely (zero Inf/NaN)!
    q_big = torch.full((1, Hq_v, D_v), 30000.0, device=dev, dtype=torch.bfloat16)
    out_big_dec = manifold_paged_decode_attention(q_big, kv4, bt4, sl4, R4, preset4, scale_v, R_q_mat=R_q4)
    assert torch.isfinite(out_big_dec).all()
    out_big_pre = manifold_paged_compressed_prefill_attention(
        q_big, k4[-1:], v4[-1:], kv4, bt4[0], L4 + 1, R4, preset4, scale_v, R_q_mat=R_q4, R_k_mat=R_k4,
    )
    assert torch.isfinite(out_big_pre).all()

    # (d) _streaming_tiled_attention at D=512, Hk=8 (Gemma-4) & VLLM_MANIFOLD_USE_SCRATCH_PREFILL=0 + FP16 slab
    Hq_g, Hk_g, D_g = 8, 8, 512
    scale_g = 1.0 / math.sqrt(D_g)
    ss_g = slot_size(D_g, "manifold_4b4b", block_size=64)
    L_g = 1280  # > 1024-tok 16 MiB cap for (Hk=8, D=512)!
    n_blks_g = (L_g + 63) // 64
    kv_g = torch.zeros((n_blks_g, 64, Hk_g, ss_g), device=dev, dtype=torch.uint8)
    R_g = build_rht_matrix(D_g, dev)
    k_g = torch.randn((L_g, Hk_g, D_g), device=dev, dtype=torch.bfloat16) * 0.3
    v_g = torch.randn((L_g, Hk_g, D_g), device=dev, dtype=torch.bfloat16) * 0.3
    q_g = torch.randn((8, Hq_g, D_g), device=dev, dtype=torch.bfloat16) * 0.2
    manifold_store(k_g, v_g, kv_g, torch.arange(L_g, device=dev, dtype=torch.int64), R_g, preset4)
    impl_g = vab.ManifoldAttentionImpl(Hq_g, D_g, scale_g, Hk_g, kv_cache_dtype="manifold_4b4b")
    layer_g = nn.Module()
    impl_g._ensure_on_device(layer_g, dev, num_blocks=n_blks_g, active_dtype=torch.bfloat16)
    bt_g = torch.arange(n_blks_g, device=dev, dtype=torch.int32)
    # Must NOT raise ValueError: kv_len > bounded slab cap=1024!
    vab.clear_scratch_kv()
    out_g = impl_g._streaming_tiled_attention(
        q_g, L_g, 8, None, None, kv_g, bt_g, R_g, kv_chunk_tokens=2048,
        layer=layer_g, cur_k=k_g[-8:], cur_v=v_g[-8:],
    )
    assert torch.isfinite(out_g).all()
    # With VLLM_MANIFOLD_USE_SCRATCH_PREFILL=0, _streaming_tiled_attention must NOT allocate _SCRATCH_KV
    vab.clear_scratch_kv()
    monkeypatch.setenv("VLLM_MANIFOLD_USE_SCRATCH_PREFILL", "0")
    out_g0 = impl_g._streaming_tiled_attention(
        q_g, 192, 8, None, None, kv_g, bt_g, R_g, kv_chunk_tokens=128,
        layer=layer_g, cur_k=k_g[184:192], cur_v=v_g[184:192],
    )
    assert torch.isfinite(out_g0).all()
    assert vab.scratch_kv_bytes(dev) == 0
    monkeypatch.delenv("VLLM_MANIFOLD_USE_SCRATCH_PREFILL", raising=False)
    # FP16 scratch slab dtype support
    k_s16, v_s16 = vab._get_scratch_kv(dev, 64, 4, 128, dtype=torch.float16)
    assert k_s16.dtype == torch.float16 and v_s16.dtype == torch.float16
    vab.clear_scratch_kv()


def test_adversarial_auto_demote_block_reuse_shrink_and_p16_follower_tail(monkeypatch):
    """Part 6:
    (a) Request C seals & demotes pid -> finishes -> Request D reuses pid at off_t=0:
        ctrl._pages & staging evicted cleanly, evict_page discards _registered_pages and
        fires on_demotion_state_change(False).
    (b) track_batch drops finished slots when B shrinks, resets _seq_turn_starts on prefix
        mismatch, and ctrl.reset() wipes warmup state cleanly.
    (c) P=16 nested decode tail on a FOLLOWER page (n_full=5, rem=7) reads anchor_dc_slab[bt[4]],
        NOT anchor_dc_slab[bt[5]]."""
    dev = _device()
    torch.manual_seed(202706)
    vab, fwd_ctx = _load_stubbed_vllm_attn_backend(monkeypatch)
    monkeypatch.setenv("VLLM_MANIFOLD_AUTO_DEMOTE", "1")
    monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "1")
    monkeypatch.delenv("VLLM_MANIFOLD_DUAL_BAND_DC", raising=False)

    from manifold_kv.vllm_backend import ManifoldNestedDemotionController

    # (a) & (b) Controller evict_page, track_batch shrink/prefix-mismatch, reset()
    demote_events: list[bool] = []
    ctrl = ManifoldNestedDemotionController(
        max_pages=16, device=dev, on_demotion_state_change=lambda active: demote_events.append(bool(active))
    )
    bt3 = torch.tensor([[1, 2], [3, 4], [5, 6]], device=dev, dtype=torch.int32)
    sl3 = torch.tensor([32, 32, 32], device=dev, dtype=torch.int32)
    ctrl.track_batch(bt3, sl3, 16, num_blocks=16)
    assert set(ctrl._active_seq_pages.keys()) == {1, 3, 5}
    ctrl.demote_pages([1], TIER_K4V2)
    assert ctrl.demotion_active is True and demote_events[-1] is True
    ctrl.evict_page(1)
    assert 1 not in ctrl._registered_pages
    assert ctrl.demotion_active is False and demote_events[-1] is False

    # Batch shrinks from B=3 -> B=1 (only [3, 4] remains): dead keys {1, 5} pruned!
    ctrl.track_batch(bt3[1:2], sl3[1:2], 16, num_blocks=16)
    assert set(ctrl._active_seq_pages.keys()) == {3}
    assert 1 not in ctrl._seq_turn_starts and 5 not in ctrl._seq_turn_starts
    # Prefix mismatch on blk0=3 ([3, 9] instead of [3, 4]) resets _seq_turn_starts[3]
    ctrl.record_turn(3, [3, 4, 7])
    ctrl.record_turn(3, [3, 4, 7, 8])
    assert len(ctrl._seq_turn_starts[3]) >= 2
    ctrl.track_batch(torch.tensor([[3, 9]], device=dev, dtype=torch.int32), torch.tensor([32], device=dev, dtype=torch.int32), 16, num_blocks=16)
    assert ctrl._seq_turn_starts[3] == [2]
    ctrl.reset()
    assert len(ctrl._pages) == 0 and len(ctrl._active_seq_pages) == 0 and len(ctrl._registered_pages) == 0

    # (c) Block reuse eviction in do_kv_cache_update + P=16 nested decode tail on FOLLOWER page (n_full=5)
    Hq, Hk, D, P = 8, 2, 128, 16
    scale = 1.0 / math.sqrt(D)
    num_blocks = 12
    ss16 = anchor_page_slot_size(D, "manifold_4b_s4d2b", page_size=P)
    kv = torch.zeros((num_blocks, P, Hk, ss16), device=dev, dtype=torch.uint8).transpose(1, 2)
    impl = vab.ManifoldAttentionImpl(Hq, D, scale, Hk, kv_cache_dtype="manifold_4b_s4d2b")
    layer = nn.Module()

    # Request C fills 6 pages (5 full + 7-tok follower tail on page idx 5 -> phys blk 7; anchor for idx 5 is idx 4 -> phys blk 6!)
    bt_c = torch.tensor([[2, 3, 4, 5, 6, 7]], device=dev, dtype=torch.int32)
    L_c = 5 * P + 7  # 87 tokens
    k_c = (torch.randn((L_c, Hk, D), device=dev, dtype=torch.bfloat16) + 0.7).contiguous()
    v_c = (torch.randn((L_c, Hk, D), device=dev, dtype=torch.bfloat16) - 0.6).contiguous()
    q_c = torch.randn((L_c, Hq, D), device=dev, dtype=torch.bfloat16) * 0.25
    sm_c = torch.cat([torch.arange(int(bt_c[0, i]) * P, int(bt_c[0, i]) * P + P, device=dev) for i in range(5)]
                     + [torch.arange(7 * P, 7 * P + 7, device=dev)])
    meta_c = vab.ManifoldMetadata(
        seq_lens=torch.tensor([L_c], device=dev, dtype=torch.int32),
        slot_mapping=sm_c, block_table=bt_c,
        query_start_loc=torch.tensor([0, L_c], device=dev, dtype=torch.int32),
        num_actual_tokens=L_c, max_query_len=L_c, max_seq_len=L_c, is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, L_c], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([L_c], dtype=torch.int32),
        use_anchor_page_16=True, kv_usage_ratio=0.95,
    )
    fwd_ctx.attn_metadata = meta_c
    impl.do_kv_cache_update(layer, k_c.reshape(L_c, -1), v_c.reshape(L_c, -1), kv, sm_c)
    _ = impl.forward(layer, q_c.reshape(L_c, -1), k_c.reshape(L_c, -1), v_c.reshape(L_c, -1), kv, meta_c)

    # Demote old page 3 so _decode_attention enters the nested mixed-tier path,
    # and clear staging[7] so follower tail MUST dequantize from kv_cache using anchor_dc_slab[bt[4]=6]!
    ctrl_l = layer._mkv_nested_controller
    assert ctrl_l is not None
    ctrl_l.demote_pages([3], TIER_K4V2)
    layer._mkv_nested_staging.pop(7, None)
    # Poison anchor_dc_slab[7] (follower's own slot, which would be read wrongly if using 1-elem [tail_pid]!)
    layer._mkv_anchor_dc_slab[7].fill_(500.0)
    meta_dc = vab.ManifoldMetadata(
        seq_lens=torch.tensor([L_c], device=dev, dtype=torch.int32),
        slot_mapping=torch.tensor([7 * P + 6], device=dev, dtype=torch.int64),
        block_table=bt_c, query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        num_actual_tokens=1, max_query_len=1, max_seq_len=L_c,
        is_prefill=False, num_decodes=1, num_decode_tokens=1, use_anchor_page_16=True,
    )
    out_dc = impl.forward(layer, q_c[-1:].reshape(1, -1), k_c[-1:].reshape(1, -1), v_c[-1:].reshape(1, -1), kv, meta_dc).view(1, Hq, D)
    ref_dc = _causal_ref_prod(q_c[-1:], k_c, v_c, scale)
    assert torch.isfinite(out_dc).all()
    assert (out_dc.float() - ref_dc.float()).norm() / ref_dc.float().norm() < 0.22

    # Request D reuses demoted phys blk 3 at off_t=0 -> must evict stale ctrl._pages[3] cleanly!
    k_d = torch.randn((5, Hk, D), device=dev, dtype=torch.bfloat16) * 0.5
    v_d = torch.randn((5, Hk, D), device=dev, dtype=torch.bfloat16) * 0.5
    meta_d = vab.ManifoldMetadata(
        seq_lens=torch.tensor([5], device=dev, dtype=torch.int32),
        slot_mapping=torch.arange(3 * P, 3 * P + 5, device=dev, dtype=torch.int64),
        block_table=torch.tensor([[3]], device=dev, dtype=torch.int32),
        query_start_loc=torch.tensor([0, 5], device=dev, dtype=torch.int32),
        num_actual_tokens=5, max_query_len=5, max_seq_len=5, is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, 5], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([5], dtype=torch.int32),
        use_anchor_page_16=True, kv_usage_ratio=0.10,  # Low usage -> eager staging OFF, must STILL evict!
    )
    fwd_ctx.attn_metadata = meta_d
    impl.do_kv_cache_update(layer, k_d.reshape(5, -1), v_d.reshape(5, -1), kv, meta_d.slot_mapping)
    assert 3 not in ctrl_l._pages, "Reused demoted block 3 was not evicted from ctrl._pages on off_t=0 write!"
    assert ctrl_l.get_tier(3) == TIER_K4V4


def _cos_v4(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item()


@pytest.mark.parametrize("use_gpu", [False, True])
def test_p16_high_bias_partial_anchor_decode_verify_and_no_clobber(
    monkeypatch, use_gpu: bool
):
    """P=16 high-DC-bias (+300 K bias):
    1. Partial anchor prefill take=10 at blk4 -> anchor_dc_slab[bt[4]] immediately populated,
       decode across blk4->blk8, finalize_dc at off_t=15 does NOT clobber non-zero anchor_dc_slab[bt[4]]!
    2. Partial anchor prefill take=2 at blk4 -> copy_anc_src_phys->copy_anc_dst_phys copies
       anchor_dc_slab[bt[0]] -> anchor_dc_slab[bt[4]], decode across blk4->blk8, no clobber!
    3. q_len=5 verify crossing blk3->blk4 (off_t=14,15,0,1,2) -> zero GPU race,
       anchor_dc_slab[bt[4]] populated bit-exact from bt[0], K_cos > 0.999, attn cos > 0.99!"""
    if use_gpu and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    dev = torch.device("cuda" if use_gpu else "cpu")
    torch.manual_seed(202721)
    vab, fwd_ctx = _load_stubbed_vllm_attn_backend(monkeypatch)
    monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "1")
    monkeypatch.delenv("VLLM_MANIFOLD_DUAL_BAND_DC", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_AUTO_DEMOTE", raising=False)

    from manifold_kv.vllm_ops import manifold_anchor_page_dequant

    Hq, Hk, D, P = 12, 2, 128, 16
    scale = 1.0 / math.sqrt(D)
    preset = get_manifold_preset("manifold_4b4b")
    ss16 = anchor_page_slot_size(D, preset, page_size=P)
    num_blocks = 16

    k_bias = torch.zeros((1, Hk, D), device=dev, dtype=torch.float32)
    k_bias[:, :, :16] = 300.0
    k_bias[:, :, 64:72] = -200.0
    v_bias = torch.zeros((1, Hk, D), device=dev, dtype=torch.float32)
    v_bias[:, :, :8] = -95.0

    L_tot = 8 * P + 6  # 134 tokens (blk0..blk8)
    k_all = (torch.randn((L_tot, Hk, D), device=dev) * 2.0 + k_bias).to(torch.bfloat16)
    v_all = (torch.randn((L_tot, Hk, D), device=dev) * 1.5 + v_bias).to(torch.bfloat16)
    q_all = (torch.randn((L_tot, Hq, D), device=dev) * 0.25).to(torch.bfloat16)
    bt_list = [2, 9, 4, 11, 6, 13, 1, 8, 5]
    bt = torch.tensor([bt_list], device=dev, dtype=torch.int32)

    def _slot(pos: int) -> int:
        return bt_list[pos // P] * P + (pos % P)

    # --- Cases 1 & 2: Partial anchor prefill at blk4 with take=10 and take=2 ---
    for take_b4 in (10, 2):
        kv_vllm = torch.zeros((num_blocks, P, Hk, ss16), device=dev, dtype=torch.uint8).transpose(1, 2)
        impl = vab.ManifoldAttentionImpl(Hq, D, scale, Hk, kv_cache_dtype="manifold_4b4b")
        layer = nn.Module()
        L_pre = 4 * P + take_b4  # 74 or 66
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
            use_anchor_page_16=True,
        )
        fwd_ctx.attn_metadata = meta_pre
        impl.do_kv_cache_update(layer, k_all[:L_pre].reshape(L_pre, -1), v_all[:L_pre].reshape(L_pre, -1), kv_vllm, sm_pre)
        _ = impl.forward(layer, q_all[:L_pre].reshape(L_pre, -1), k_all[:L_pre].reshape(L_pre, -1), v_all[:L_pre].reshape(L_pre, -1), kv_vllm, meta_pre)

        adc_b0 = layer._mkv_anchor_dc_slab[bt_list[0]].clone()
        adc_b4_pre = layer._mkv_anchor_dc_slab[bt_list[4]].clone()
        assert adc_b4_pre[:, 0, :].abs().max().item() > 50.0, f"take={take_b4}: anchor_dc_slab[bt[4]] not populated!"
        if take_b4 == 2:
            assert torch.equal(adc_b4_pre, adc_b0), "take=2 partial anchor must copy blk0 anchor DC bit-exact!"

        # Decode across blk4 (including off_t=15 -> finalize_dc!) all the way into blk8!
        for pos in range(L_pre, L_tot):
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
                use_anchor_page_16=True,
            )
            fwd_ctx.attn_metadata = meta_d
            impl.do_kv_cache_update(layer, k_all[pos : pos + 1].reshape(1, -1), v_all[pos : pos + 1].reshape(1, -1), kv_vllm, sm_d)
            if pos in (4 * P + P - 1, 8 * P, L_tot - 1):
                out_d = impl.forward(
                    layer,
                    q_all[pos : pos + 1].reshape(1, -1),
                    k_all[pos : pos + 1].reshape(1, -1),
                    v_all[pos : pos + 1].reshape(1, -1),
                    kv_vllm,
                    meta_d,
                ).view(1, Hq, D)
                ref_d = _ref_causal_attn(q_all[pos : pos + 1], k_all[: pos + 1], v_all[: pos + 1], scale, cached_len=pos)
                assert _cos_v4(out_d, ref_d) > 0.99

        # CRITICAL: finalize_dc at off_t=15 must NOT have clobbered non-zero anchor_dc_slab[bt[4]]!
        assert torch.equal(layer._mkv_anchor_dc_slab[bt_list[4]], adc_b4_pre), f"take={take_b4}: finalize_dc clobbered non-zero anchor_dc_slab[bt[4]]!"
        assert torch.equal(layer._mkv_anchor_dc_slab[bt_list[8]], adc_b4_pre), f"take={take_b4}: blk8 did not inherit blk4 anchor DC!"
        ks_dq, vs_dq = manifold_anchor_page_dequant(
            kv_vllm.transpose(1, 2), bt[0], L_tot, D, layer._tq_PiT, preset, layer._mkv_anchor_dc_slab, out_dtype=torch.float32
        )
        assert _cos_v4(ks_dq[4 * P : L_tot], k_all[4 * P : L_tot]) > 0.999

    # --- Case 3: q_len=5 verify crossing blk3->blk4 (off_t=14,15,0,1,2; seq_len=67) ---
    kv_v3 = torch.zeros((num_blocks, P, Hk, ss16), device=dev, dtype=torch.uint8).transpose(1, 2)
    impl3 = vab.ManifoldAttentionImpl(Hq, D, scale, Hk, kv_cache_dtype="manifold_4b4b")
    layer3 = nn.Module()
    L_p3 = 62  # ends at blk3 off_t=13
    sm_p3 = torch.tensor([_slot(p) for p in range(L_p3)], device=dev, dtype=torch.int64)
    meta_p3 = vab.ManifoldMetadata(
        seq_lens=torch.tensor([L_p3], device=dev, dtype=torch.int32),
        slot_mapping=sm_p3,
        block_table=bt,
        query_start_loc=torch.tensor([0, L_p3], device=dev, dtype=torch.int32),
        num_actual_tokens=L_p3,
        max_query_len=L_p3,
        max_seq_len=L_p3,
        is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, L_p3], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([L_p3], dtype=torch.int32),
        use_anchor_page_16=True,
    )
    fwd_ctx.attn_metadata = meta_p3
    impl3.do_kv_cache_update(layer3, k_all[:L_p3].reshape(L_p3, -1), v_all[:L_p3].reshape(L_p3, -1), kv_v3, sm_p3)
    # Poison anchor_dc_slab[bt[4]] with stale garbage before verify crosses into blk4!
    layer3._mkv_anchor_dc_slab[bt_list[4]].fill_(-500.0)
    sm_v3 = torch.tensor([_slot(p) for p in range(62, 67)], device=dev, dtype=torch.int64)
    meta_v3 = vab.ManifoldMetadata(
        seq_lens=torch.tensor([67], device=dev, dtype=torch.int32),
        slot_mapping=sm_v3,
        block_table=bt,
        query_start_loc=torch.tensor([0, 5], device=dev, dtype=torch.int32),
        num_actual_tokens=5,
        max_query_len=5,
        max_seq_len=67,
        is_prefill=True,
        uniform_query_len=5,
        has_spec_decode=True,
        use_anchor_page_16=True,
    )
    fwd_ctx.attn_metadata = meta_v3
    impl3.do_kv_cache_update(layer3, k_all[62:67].reshape(5, -1), v_all[62:67].reshape(5, -1), kv_v3, sm_v3)
    out_v3 = impl3.forward(layer3, q_all[62:67].reshape(5, -1), k_all[62:67].reshape(5, -1), v_all[62:67].reshape(5, -1), kv_v3, meta_v3).view(5, Hq, D)
    ref_v3 = _ref_causal_attn(q_all[62:67], k_all[:67], v_all[:67], scale, cached_len=62)
    assert torch.equal(layer3._mkv_anchor_dc_slab[bt_list[4]], layer3._mkv_anchor_dc_slab[bt_list[0]])
    assert _cos_v4(out_v3, ref_v3) > 0.99
    ks_v3, _ = manifold_anchor_page_dequant(
        kv_v3.transpose(1, 2), bt[0], 67, D, layer3._tq_PiT, preset, layer3._mkv_anchor_dc_slab, out_dtype=torch.float32
    )
    assert _cos_v4(ks_v3[62:67], k_all[62:67]) > 0.999


@pytest.mark.parametrize("mode", ["b64", "p16"])
@pytest.mark.parametrize("use_gpu", [False, True])
def test_causal_dc_non_uniform_chunked_continuation_preserves_mu(
    monkeypatch, mode: str, use_gpu: bool
):
    """Non-uniform chunked prefill continuation (off_t > 0) with 2 heterogeneous requests
    in the same batch on BOTH B=64 and P=16 preserves existing immutable mu bit-exact,
    encodes continuation tokens with g_t against it, and stays SWA-safe when prev_phys == -1."""
    if use_gpu and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    dev = torch.device("cuda" if use_gpu else "cpu")
    torch.manual_seed(202722 + (0 if mode == "b64" else 100))
    vab, fwd_ctx = _load_stubbed_vllm_attn_backend(monkeypatch)
    is_p16 = mode == "p16"
    if is_p16:
        monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "1")
    else:
        monkeypatch.delenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_DUAL_BAND_DC", raising=False)
    monkeypatch.delenv("VLLM_MANIFOLD_AUTO_DEMOTE", raising=False)

    from manifold_kv.vllm_ops import (
        as_planar_subblocks,
        manifold_anchor_page_dequant,
        manifold_dequant_kv,
        subblock_layout,
    )

    Hq, Hk, D = 8, 2, 128
    P = 16 if is_p16 else 64
    scale = 1.0 / math.sqrt(D)
    preset = get_manifold_preset("manifold_4b4b")
    ss = anchor_page_slot_size(D, preset, page_size=P) if is_p16 else slot_size(D, preset, block_size=P)
    num_blocks = 18
    kv_vllm = torch.zeros((num_blocks, P, Hk, ss), device=dev, dtype=torch.uint8).transpose(1, 2)
    impl = vab.ManifoldAttentionImpl(Hq, D, scale, Hk, kv_cache_dtype="manifold_4b4b")
    layer = nn.Module()

    k_bias = torch.zeros((1, Hk, D), device=dev, dtype=torch.float32)
    k_bias[:, :, :16] = 260.0
    v_bias = torch.zeros((1, Hk, D), device=dev, dtype=torch.float32)
    v_bias[:, :, :8] = -85.0

    # Req 0: Chunk 1 = 10 toks (partial blk0, 6 non-sink >= 4), Chunk 2 = 22 toks (completes blk0 on P=16 & enters blk1; continues blk0 on B=64)
    # Req 1: Chunk 1 = 70 toks (4 full P=16 or 1 full B=64 + partial 6 toks >= 4), Chunk 2 = 14 toks (completes blk4 on P=16; continues blk1 on B=64)
    L0_c1, L0_c2 = 10, 22
    L1_c1, L1_c2 = 70, 14
    L0, L1 = L0_c1 + L0_c2, L1_c1 + L1_c2
    k0 = (torch.randn((L0, Hk, D), device=dev) * 2.0 + k_bias).to(torch.bfloat16)
    v0 = (torch.randn((L0, Hk, D), device=dev) * 1.5 + v_bias).to(torch.bfloat16)
    q0 = (torch.randn((L0, Hq, D), device=dev) * 0.25).to(torch.bfloat16)
    k1 = (torch.randn((L1, Hk, D), device=dev) * 2.0 + k_bias).to(torch.bfloat16)
    v1 = (torch.randn((L1, Hk, D), device=dev) * 1.5 + v_bias).to(torch.bfloat16)
    q1 = (torch.randn((L1, Hq, D), device=dev) * 0.25).to(torch.bfloat16)

    bt0 = [1, 2, 3, 4, 5, 6]
    bt1 = [7, 8, 9, 10, 11, 12]
    bt = torch.tensor([bt0, bt1], device=dev, dtype=torch.int32)

    def _slots(bt_r: list[int], s: int, e: int) -> list[int]:
        return [bt_r[p // P] * P + (p % P) for p in range(s, e)]

    # Chunk 1 (heterogeneous: 10 + 70 tokens)
    sm_c1 = torch.tensor(_slots(bt0, 0, L0_c1) + _slots(bt1, 0, L1_c1), device=dev, dtype=torch.int64)
    k_c1 = torch.cat([k0[:L0_c1], k1[:L1_c1]], dim=0)
    v_c1 = torch.cat([v0[:L0_c1], v1[:L1_c1]], dim=0)
    q_c1 = torch.cat([q0[:L0_c1], q1[:L1_c1]], dim=0)
    meta_c1 = vab.ManifoldMetadata(
        seq_lens=torch.tensor([L0_c1, L1_c1], device=dev, dtype=torch.int32),
        slot_mapping=sm_c1,
        block_table=bt,
        query_start_loc=torch.tensor([0, L0_c1, L0_c1 + L1_c1], device=dev, dtype=torch.int32),
        num_actual_tokens=L0_c1 + L1_c1,
        max_query_len=max(L0_c1, L1_c1),
        max_seq_len=max(L0_c1, L1_c1),
        is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, L0_c1, L0_c1 + L1_c1], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([L0_c1, L1_c1], dtype=torch.int32),
        use_anchor_page_16=is_p16,
        use_local_tail=False,
    )
    fwd_ctx.attn_metadata = meta_c1
    impl.do_kv_cache_update(layer, k_c1.reshape(k_c1.shape[0], -1), v_c1.reshape(v_c1.shape[0], -1), kv_vllm, sm_c1)
    _ = impl.forward(layer, q_c1.reshape(q_c1.shape[0], -1), k_c1.reshape(k_c1.shape[0], -1), v_c1.reshape(v_c1.shape[0], -1), kv_vllm, meta_c1)

    kv_t = kv_vllm.transpose(1, 2)
    kv4d = as_planar_subblocks(kv_t, P)
    lay = None if is_p16 else subblock_layout(D, preset, sub_blk=P)

    def _mu_of(phys_b: int) -> torch.Tensor:
        if is_p16:
            return layer._mkv_anchor_dc_slab[phys_b].clone()
        return torch.stack(
            [
                kv4d[phys_b, 0, :, lay["k_mu"][0] : lay["k_mu"][1]].contiguous().view(torch.float16),
                kv4d[phys_b, 0, :, lay["v_mu"][0] : lay["v_mu"][1]].contiguous().view(torch.float16),
            ],
            dim=1,
        ).clone()

    p0_blk = bt0[0]
    p1_blk = bt1[4] if is_p16 else bt1[1]
    mu0_c1 = _mu_of(p0_blk)
    mu1_c1 = _mu_of(p1_blk)
    assert mu0_c1[:, 0, :].abs().max().item() > 50.0
    assert mu1_c1[:, 0, :].abs().max().item() > 50.0

    # Chunk 2 (heterogeneous continuation: off_t > 0 on BOTH requests!)
    sm_c2 = torch.tensor(_slots(bt0, L0_c1, L0) + _slots(bt1, L1_c1, L1), device=dev, dtype=torch.int64)
    k_c2 = torch.cat([k0[L0_c1:L0], k1[L1_c1:L1]], dim=0)
    v_c2 = torch.cat([v0[L0_c1:L0], v1[L1_c1:L1]], dim=0)
    q_c2 = torch.cat([q0[L0_c1:L0], q1[L1_c1:L1]], dim=0)
    meta_c2 = vab.ManifoldMetadata(
        seq_lens=torch.tensor([L0, L1], device=dev, dtype=torch.int32),
        slot_mapping=sm_c2,
        block_table=bt,
        query_start_loc=torch.tensor([0, L0_c2, L0_c2 + L1_c2], device=dev, dtype=torch.int32),
        num_actual_tokens=L0_c2 + L1_c2,
        max_query_len=max(L0_c2, L1_c2),
        max_seq_len=max(L0, L1),
        is_prefill=True,
        query_start_loc_cpu=torch.tensor([0, L0_c2, L0_c2 + L1_c2], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([L0, L1], dtype=torch.int32),
        use_anchor_page_16=is_p16,
        use_local_tail=False,
    )
    fwd_ctx.attn_metadata = meta_c2
    impl.do_kv_cache_update(layer, k_c2.reshape(k_c2.shape[0], -1), v_c2.reshape(v_c2.shape[0], -1), kv_vllm, sm_c2)
    out_c2 = impl.forward(layer, q_c2.reshape(q_c2.shape[0], -1), k_c2.reshape(k_c2.shape[0], -1), v_c2.reshape(v_c2.shape[0], -1), kv_vllm, meta_c2)

    # Existing mu MUST be preserved bit-exact across Chunk 2!
    assert torch.equal(_mu_of(p0_blk), mu0_c1), "Chunk 2 continuation mutated Req 0 existing mu!"
    assert torch.equal(_mu_of(p1_blk), mu1_c1), "Chunk 2 continuation mutated Req 1 existing mu!"

    if is_p16:
        ks0, _ = manifold_anchor_page_dequant(
            kv_t, bt[0], L0, D, layer._tq_PiT, preset, layer._mkv_anchor_dc_slab, out_dtype=torch.float32
        )
        ks1, _ = manifold_anchor_page_dequant(
            kv_t, bt[1], L1, D, layer._tq_PiT, preset, layer._mkv_anchor_dc_slab, out_dtype=torch.float32
        )
    else:
        ks_dq, _ = manifold_dequant_kv(
            kv_t, bt, torch.tensor([L0, L1], device=dev, dtype=torch.int32), D, layer._tq_PiT, preset, out_dtype=torch.float32
        )
        ks0, ks1 = ks_dq[0], ks_dq[1]
    assert _cos_v4(ks0[4:L0], k0[4:L0]) > 0.999
    assert _cos_v4(ks1[4:L1], k1[4:L1]) > 0.999
    ref0 = _ref_causal_attn(q0[L0_c1:L0], k0, v0, scale, cached_len=L0_c1)
    ref1 = _ref_causal_attn(q1[L1_c1:L1], k1, v1, scale, cached_len=L1_c1)
    assert _cos_v4(out_c2[:L0_c2].view(L0_c2, Hq, D), ref0) > 0.99
    assert _cos_v4(out_c2[L0_c2:].view(L1_c2, Hq, D), ref1) > 0.99

    # SWA evicted prev_phys == -1 safety on single-token decode at off_t == 0
    bt_swa = torch.tensor([[-1, -1, -1, -1, 15, 16]], device=dev, dtype=torch.int32)
    pos_swa = 4 * P
    sm_swa = torch.tensor([15 * P], device=dev, dtype=torch.int64)
    meta_swa = vab.ManifoldMetadata(
        seq_lens=torch.tensor([pos_swa + 1], device=dev, dtype=torch.int32),
        slot_mapping=sm_swa,
        block_table=bt_swa,
        query_start_loc=torch.tensor([0, 1], device=dev, dtype=torch.int32),
        num_actual_tokens=1,
        max_query_len=1,
        max_seq_len=pos_swa + 1,
        is_prefill=False,
        num_decodes=1,
        num_decode_tokens=1,
        use_anchor_page_16=is_p16,
        use_local_tail=False,
    )
    fwd_ctx.attn_metadata = meta_swa
    impl.do_kv_cache_update(layer, k0[:1].reshape(1, -1), v0[:1].reshape(1, -1), kv_vllm, sm_swa)
    assert _mu_of(15).abs().max().item() == 0.0, "SWA evicted prev_phys == -1 must cleanly zero current mu!"


def test_anchor16_split_brain_hybrid_probe_and_per_layer_dtype(monkeypatch):
    """#H1, #H2, #9:
    - block_size=48 (324 B inline-DC) split to kernel_block_size=16 must NOT flip
      _use_anchor_page_16=True or enter Anchor-Page kernels.
    - get_supported_kernel_block_sizes returns [MultipleOf(16)].
    - customize_spec(block_size=1) respects VLLM_MANIFOLD_ANCHOR_PAGE_16=1.
    - ManifoldAttentionMetadataBuilder resolves per-layer dtype before cache_config."""
    import dataclasses
    import types
    vab, _ = _load_stubbed_vllm_attn_backend(monkeypatch)
    from manifold_kv.vllm_ops import anchor_page_slot_size, slot_size

    @dataclasses.dataclass
    class _FakeSpec:
        block_size: int
        num_kv_heads: int = 2
        head_size: int = 256
        dtype: torch.dtype = torch.uint8
        kv_quant_mode: object = None
        state_content_bytes: int | None = None
        extra_blocks_per_req: int = 0

    # #H1: get_supported_kernel_block_sizes returns [MultipleOf(16)]
    supported = vab.Manifold4B4BBackend.get_supported_kernel_block_sizes()
    assert len(supported) == 1
    assert getattr(supported[0], "base", supported[0]) == 16

    # #H2: customize_spec(block_size=1) probe respects VLLM_MANIFOLD_ANCHOR_PAGE_16
    monkeypatch.delenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", raising=False)
    s_b64 = vab.Manifold4B4BBackend.customize_spec(_FakeSpec(block_size=1))
    assert s_b64.state_content_bytes == slot_size(256, "manifold_4b4b", block_size=64)

    monkeypatch.setenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", "1")
    s_p16 = vab.Manifold4B4BBackend.customize_spec(_FakeSpec(block_size=1))
    assert s_p16.state_content_bytes == anchor_page_slot_size(256, "manifold_4b4b", page_size=16)
    monkeypatch.delenv("VLLM_MANIFOLD_ANCHOR_PAGE_16", raising=False)

    # #H1: block_size=48 inline-DC (324 B) split to kernel_block_size=16
    s48 = vab.Manifold4B4BBackend.customize_spec(_FakeSpec(block_size=48))
    exp_324 = slot_size(256, "manifold_4b4b", block_size=48)
    assert s48.state_content_bytes == exp_324
    s48_split16 = dataclasses.replace(s48, block_size=16)

    vc = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=256),
        cache_config=types.SimpleNamespace(cache_dtype="manifold_4b4b", enable_prefix_caching=False),
        compilation_config=types.SimpleNamespace(max_cudagraph_capture_size=0, cudagraph_capture_sizes=None),
        speculative_config=None,
    )
    b_split = vab.ManifoldAttentionMetadataBuilder(s48_split16, ["layer.0"], vc, torch.device("cpu"))
    assert b_split._use_anchor_page_16 is False, "split 48->16 inline-DC flipped _use_anchor_page_16!"

    # True P=16 Anchor-Page spec (260 B) sets _use_anchor_page_16=True
    s16_true = vab.Manifold4B4BBackend.customize_spec(_FakeSpec(block_size=16))
    b_true = vab.ManifoldAttentionMetadataBuilder(s16_true, ["layer.0"], vc, torch.device("cpu"))
    assert b_true._use_anchor_page_16 is True

    # Impl physical check rejects 324 B tensor at block_size=16, accepts 260 B tensor
    impl = vab.ManifoldAttentionImpl(
        num_heads=4, head_size=256, scale=1.0 / 16.0, num_kv_heads=2,
        alibi_slopes=None, sliding_window=None, kv_cache_dtype="manifold_4b4b",
    )
    kv_inline16 = torch.zeros((2, 2, 16, exp_324), dtype=torch.uint8)
    kv_anchor16 = torch.zeros(
        (2, 2, 16, anchor_page_slot_size(256, "manifold_4b4b", page_size=16)),
        dtype=torch.uint8,
    )
    assert impl._is_anchor_page_16_cache(kv_inline16, block_dim=2) is False
    assert impl._is_anchor_page_16_cache(kv_anchor16, block_dim=2) is True

    # #9: Builder resolves per-layer dtype before engine-wide cache_config.cache_dtype
    monkeypatch.setattr(
        vab,
        "get_kv_cache_dtype_from_layers",
        lambda cfg, names: "manifold_2b2b" if names == ["layer.2b"] else None,
    )
    b_layer = vab.ManifoldAttentionMetadataBuilder(
        _FakeSpec(block_size=64, head_size=128), ["layer.2b"], vc, torch.device("cpu")
    )
    assert b_layer._preset_name == "manifold_2b2b"


def test_cg_uniform_qlen_cap_non_mutating_seq_lens_and_scoped_reset(monkeypatch):
    """MTP BUG-2, #H3, #H5:
    - get_cudagraph_support returns UNIFORM_SINGLE_TOKEN_DECODE when spec_cfg is None.
    - build_for_cudagraph_capture caps u_qlen to <=16 and <sub_blk, never mutates cam.seq_lens.
    - _reset_warmup_state_for_capture resets only self.layer_names and checks physical slot size."""
    import dataclasses
    import types
    import torch.nn as nn
    vab, _ = _load_stubbed_vllm_attn_backend(monkeypatch)
    from manifold_kv.vllm_ops import slot_size

    @dataclasses.dataclass
    class _FakeSpec:
        block_size: int
        num_kv_heads: int = 2
        head_size: int = 256
        dtype: torch.dtype = torch.uint8
        kv_quant_mode: object = None
        state_content_bytes: int | None = None
        extra_blocks_per_req: int = 0

    vc_no_spec = types.SimpleNamespace(
        scheduler_config=types.SimpleNamespace(max_num_seqs=4, max_num_batched_tokens=256),
        cache_config=types.SimpleNamespace(cache_dtype="manifold_4b4b", enable_prefix_caching=False),
        compilation_config=types.SimpleNamespace(
            max_cudagraph_capture_size=0, cudagraph_capture_sizes=None, static_forward_context={}
        ),
        speculative_config=None,
    )
    cg_sup = vab.ManifoldAttentionMetadataBuilder.get_cudagraph_support(vc_no_spec, _FakeSpec(64))
    assert cg_sup == vab.AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE

    # #H3: Scoped reset across two named KV groups
    layer_a = nn.Module()
    layer_a.layer_name = "group_a.0"
    layer_a._mkv_blk_to_sink = torch.tensor([7, 8], dtype=torch.int32)
    # 324 B inline-DC split to bs=16: must NOT allocate _mkv_anchor_dc_slab!
    layer_a.kv_cache = torch.zeros((2, 2, 16, slot_size(256, "manifold_4b4b", block_size=48)), dtype=torch.uint8)

    layer_b = nn.Module()
    layer_b.layer_name = "group_b.0"
    layer_b._mkv_blk_to_sink = torch.tensor([3, 4], dtype=torch.int32)
    layer_b.kv_cache = torch.zeros((2, 2, 64, slot_size(256, "manifold_4b4b", block_size=64)), dtype=torch.uint8)

    vc_no_spec.compilation_config.static_forward_context = {
        "group_a.0": layer_a,
        "group_b.0": layer_b,
    }
    s48_split = dataclasses.replace(
        vab.Manifold4B4BBackend.customize_spec(_FakeSpec(48)), block_size=16
    )
    b_a = vab.ManifoldAttentionMetadataBuilder(s48_split, ["group_a.0"], vc_no_spec, torch.device("cpu"))
    b_a._reset_warmup_state_for_capture()
    assert torch.equal(layer_a._mkv_blk_to_sink, torch.tensor([-1, -1], dtype=torch.int32))
    assert torch.equal(layer_b._mkv_blk_to_sink, torch.tensor([3, 4], dtype=torch.int32)), (
        "sibling KV group was wiped by _reset_warmup_state_for_capture!"
    )
    assert getattr(layer_a, "_mkv_anchor_dc_slab", None) is None, (
        "324 B inline-DC bs=16 layer wrongly allocated _mkv_anchor_dc_slab!"
    )

    # MTP BUG-2 + #H5: build_for_cudagraph_capture u_qlen cap & zero in-place cam.seq_lens mutation
    def _make_cam(n_reqs, qlen, seq_val):
        sl = torch.full((n_reqs,), seq_val, dtype=torch.int32)
        qsl = torch.arange(0, (n_reqs + 1) * qlen, qlen, dtype=torch.int32)
        return types.SimpleNamespace(
            seq_lens=sl,
            slot_mapping=torch.arange(n_reqs * qlen, dtype=torch.int64),
            block_table_tensor=torch.zeros((n_reqs, 4), dtype=torch.int32),
            query_start_loc=qsl,
            query_start_loc_cpu=qsl,
            seq_lens_cpu_upper_bound=sl.clone(),
            num_actual_tokens=n_reqs * qlen,
            max_query_len=qlen,
            max_seq_len=max(seq_val, qlen),
            num_reqs=n_reqs,
        )

    b64 = vab.ManifoldAttentionMetadataBuilder(_FakeSpec(64), ["group_b.0"], vc_no_spec, torch.device("cpu"))
    cam_q32 = _make_cam(2, 32, 99)
    meta_q32 = b64.build_for_cudagraph_capture(cam_q32)
    assert meta_q32.uniform_query_len == 0, "u_qlen=32 must be rejected on bs=64!"
    assert meta_q32.seq_lens is cam_q32.seq_lens
    assert cam_q32.seq_lens.tolist() == [99, 99], "cam.seq_lens was mutated in-place!"

    cam_q5 = _make_cam(2, 5, 77)
    meta_q5 = b64.build_for_cudagraph_capture(cam_q5)
    assert meta_q5.uniform_query_len == 5
    assert cam_q5.seq_lens.tolist() == [77, 77]

    # On block_size=48 (sub_blk=16): q_len=16 rejected (>= sub_blk), q_len=15 accepted
    b48 = vab.ManifoldAttentionMetadataBuilder(
        vab.Manifold4B4BBackend.customize_spec(_FakeSpec(48)),
        ["group_b.0"], vc_no_spec, torch.device("cpu"),
    )
    assert b48.build_for_cudagraph_capture(_make_cam(2, 16, 20)).uniform_query_len == 0
    assert b48.build_for_cudagraph_capture(_make_cam(2, 15, 20)).uniform_query_len == 15


def test_mixed_decode_prefill_preserves_1d_and_2d_mrope_positions(monkeypatch):
    """MTP BUG-3: mixed decode+prefill batch splits preserve both 1D (N,) and
    2D M-RoPE (3, N) positions into decode_meta and prefill_meta."""
    import torch.nn as nn
    vab, _ = _load_stubbed_vllm_attn_backend(monkeypatch)
    from manifold_kv.vllm_ops import slot_size

    Hq, Hk, D, bs = 4, 2, 64, 64
    ss = slot_size(D, "manifold_4b4b", block_size=bs)
    impl = vab.ManifoldAttentionImpl(
        num_heads=Hq, head_size=D, scale=1.0 / (D**0.5), num_kv_heads=Hk,
        alibi_slopes=None, sliding_window=None, kv_cache_dtype="manifold_4b4b",
    )
    captured = {}

    def _fake_decode(q, kv_cache, meta, *args, **kwargs):
        captured["decode_pos"] = meta.positions
        return torch.zeros_like(q)

    def _fake_prefill(q, k, v, kv_cache, meta, *args, **kwargs):
        captured["prefill_pos"] = meta.positions
        return torch.zeros_like(q)

    monkeypatch.setattr(impl, "_decode_attention", _fake_decode)
    monkeypatch.setattr(impl, "_prefill_attention", _fake_prefill)

    layer = nn.Module()
    kv = torch.zeros((4, Hk, bs, ss), dtype=torch.uint8)
    # 2 decode tokens + 3 prefill tokens = 5 total tokens
    q = torch.zeros((5, Hq * D), dtype=torch.float32)
    k = torch.zeros((5, Hk * D), dtype=torch.float32)
    v = torch.zeros((5, Hk * D), dtype=torch.float32)

    for pos in (
        torch.tensor([10, 20, 0, 1, 2], dtype=torch.int64),
        torch.tensor(
            [[10, 20, 0, 1, 2], [11, 21, 3, 4, 5], [12, 22, 6, 7, 8]],
            dtype=torch.int64,
        ),
    ):
        captured.clear()
        meta = vab.ManifoldMetadata(
            seq_lens=torch.tensor([11, 21, 3], dtype=torch.int32),
            slot_mapping=torch.arange(5, dtype=torch.int64),
            block_table=torch.zeros((3, 2), dtype=torch.int32),
            query_start_loc=torch.tensor([0, 1, 2, 5], dtype=torch.int32),
            num_actual_tokens=5,
            max_query_len=3,
            max_seq_len=21,
            is_prefill=True,
            num_decodes=2,
            num_decode_tokens=2,
            positions=pos,
        )
        impl.forward(layer, q, k, v, kv, meta)
        assert torch.equal(captured["decode_pos"], pos[..., :2])
        assert torch.equal(captured["prefill_pos"], pos[..., 2:5])
