#!/usr/bin/env python3
"""Real-checkpoint 100-turn parallel-agent benchmark for ManifoldKV v4.

Simulates `B` parallel agents executing 100 growing tool-calling turns with a shared
system/repo prefix (APC) + incremental tool outputs on ANY local HuggingFace BF16/FP16
causal LM (auto-discovering a small cached model via `HF_HUB_CACHE` / `HF_HOME` /
`~/.cache/huggingface/hub` or `MANIFOLD_KV_MODEL_ROOTS`, or accepting `--model` / `--synthetic-tiny`).

Compares:
  - `bf16`: exact BF16 KV cache (gold reference)
  - `fp8`: FP8 (e4m3fn) per-token KV quantization
  - `kivi2b`: KIVI 2-bit asymmetric (per-channel K, per-token V + residual window)
  - `manifold_v4`: ManifoldKV v4 (`manifold_4b_s4d2b`, `P=16` APC Causal Anchor-Pages,
    Value-Coherence `c_b*`, FP64-reanchored Dual-Band DC from `k_proj.bias` or Block 0,
    and automatic KV-pressure `ManifoldNestedDemotionController` `K4V4->K4V2->K2V2`)

Reports exact counted KV bytes (zero estimates), verified bit-exact APC prefix-cache hit
rate, turn-1..turn-100 top-1/top-5/KL/JSON-token drift, and decode latency.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from manifold_kv.codec import (
    DualBandCarrier,
    add_fast_carrier_post_rope,
    estimate_fast_carrier_from_bias,
    estimate_fast_carrier_from_block0,
    subtract_fast_carrier_post_rope,
)
from manifold_kv.plugin import apply_profile, kv_capacity_report
from manifold_kv.vllm_backend import (
    TIER_K2V2,
    TIER_K4V2,
    TIER_K4V4,
    ManifoldNestedDemotionController,
)
from manifold_kv.vllm_ops import (
    ANCHOR_MACRO_PERIOD,
    ANCHOR_PAGE_SIZE,
    NUM_EXACT_SINKS,
    anchor_page_slot_size,
    build_rht_matrix,
    get_manifold_preset,
    manifold_anchor_page_dequant,
    manifold_anchor_page_store,
    manifold_nested_dequant_page,
    manifold_nested_encode_page,
    manifold_paged_decode_attention,
)

def _default_hf_hub() -> str:
    env_hub = os.environ.get("HF_HUB_CACHE", "").strip()
    if env_hub:
        return env_hub
    env_home = os.environ.get("HF_HOME", "").strip()
    if env_home:
        return str(Path(env_home) / "hub")
    return str(Path.home() / ".cache" / "huggingface" / "hub")


def _fallback_model_roots() -> Tuple[str, ...]:
    raw = os.environ.get("MANIFOLD_KV_MODEL_ROOTS", "").strip()
    if not raw:
        return ()
    return tuple(p.strip() for p in raw.split(os.pathsep) if p.strip())


DEFAULT_HF_HUB = _default_hf_hub()
FALLBACK_MODEL_ROOTS: Tuple[str, ...] = _fallback_model_roots()


# ---------------------------------------------------------------------------
# Local Causal LM Auto-Discovery & Synthetic Tiny Model Builder
# ---------------------------------------------------------------------------
def _has_tokenizer_files(snap_dir: str) -> bool:
    return any(
        os.path.isfile(os.path.join(snap_dir, fn))
        for fn in ("tokenizer.json", "tokenizer_config.json", "tokenizer.model", "vocab.json")
    )


def discover_local_causal_lm(
    hub_dir: str = DEFAULT_HF_HUB,
    max_model_gb: float = 3.5,
    extra_roots: Sequence[str] = FALLBACK_MODEL_ROOTS,
) -> Optional[str]:
    """Auto-discover the cleanest small local BF16/FP16 CausalLM (with weights + tokenizer)
    across HF cache (`HF_HUB_CACHE`/`HF_HOME`) and optional `MANIFOLD_KV_MODEL_ROOTS`."""
    candidates: List[Tuple[int, float, str]] = []
    skip_tokens = (
        "reranker",
        "gguf",
        "lora",
        "diffusers",
        "comfyui",
        "stt",
        "tts",
        "gptq",
        "nvfp4",
        "awq",
        "fp8",
        "w4a16",
        "q8_0",
    )

    def _consider_dir(snap: str, label: str) -> None:
        low = label.lower()
        if any(s in low for s in skip_tokens):
            return
        cfg_path = os.path.join(snap, "config.json")
        if not os.path.isfile(cfg_path) or not _has_tokenizer_files(snap):
            return
        try:
            cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        except Exception:
            return
        archs = cfg.get("architectures") or []
        if not any(isinstance(a, str) and a.endswith("ForCausalLM") for a in archs):
            return
        wt_files = glob.glob(os.path.join(snap, "*.safetensors")) + glob.glob(
            os.path.join(snap, "*.bin")
        )
        if not wt_files:
            return
        size_gb = sum(
            os.path.getsize(os.path.realpath(f)) for f in wt_files
        ) / (1024.0 ** 3)
        if size_gb <= 0.0 or size_gb > max_model_gb:
            return
        priority = 0 if any(k in low for k in ("qwen2.5-1.5b", "qwen3-0.6b", "qwen")) else 1
        candidates.append((priority, size_gb, snap))

    for model_dir in sorted(glob.glob(os.path.join(hub_dir, "models--*"))):
        base = os.path.basename(model_dir)
        for snap in sorted(glob.glob(os.path.join(model_dir, "snapshots", "*"))):
            _consider_dir(snap, base)

    for root in extra_roots:
        if not os.path.isdir(root):
            continue
        for entry in sorted(glob.glob(os.path.join(root, "*"))):
            if os.path.isdir(entry):
                _consider_dir(entry, os.path.basename(entry))

    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1]))
    return candidates[0][2]


def build_synthetic_tiny_model(
    device: torch.device, dtype: torch.dtype
) -> Tuple[Any, Dict[str, Any]]:
    """Create a tiny real `Qwen2ForCausalLM` (2 layers, GQA 4/2, D=64, biased `k_proj.bias`)
    for fast deterministic unit tests and `--synthetic-tiny` dry runs."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(1337)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=4096,
        rope_theta=1000000.0,
        attention_bias=True,
    )
    model = Qwen2ForCausalLM(cfg).to(device=device, dtype=dtype).eval()
    # Inject a realistic Qwen2.5-like fast-band k_proj.bias carrier so Dual-Band DC is exercised
    with torch.no_grad():
        for layer in model.model.layers:
            if layer.self_attn.k_proj.bias is not None:
                b = torch.randn_like(layer.self_attn.k_proj.bias) * 0.5
                b[:16] += 18.0  # strong fast-band RoPE carrier
                layer.self_attn.k_proj.bias.copy_(b)
    rp = getattr(cfg, "rope_parameters", None)
    rope_theta = getattr(cfg, "rope_theta", None)
    if rope_theta is None and isinstance(rp, dict):
        rope_theta = rp.get("rope_theta")
    meta = {
        "model_name": "synthetic-tiny-qwen2",
        "num_layers": cfg.num_hidden_layers,
        "num_heads": cfg.num_attention_heads,
        "num_kv_heads": cfg.num_key_value_heads,
        "head_dim": cfg.hidden_size // cfg.num_attention_heads,
        "vocab_size": cfg.vocab_size,
        "rope_theta": float(rope_theta or 1000000.0),
    }
    return model, meta


def load_real_model(
    model_path: str, device: torch.device, dtype: torch.dtype
) -> Tuple[Any, Any, Dict[str, Any]]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=os.path.exists(model_path))
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        local_files_only=os.path.exists(model_path),
    ).to(device=device)
    model.eval()
    cfg = model.config
    n_heads = int(getattr(cfg, "num_attention_heads", 16))
    n_kv = int(getattr(cfg, "num_key_value_heads", n_heads))
    head_dim = int(getattr(cfg, "head_dim", int(cfg.hidden_size) // max(1, n_heads)))
    rope_theta = getattr(cfg, "rope_theta", None)
    if rope_theta is None and isinstance(getattr(cfg, "rope_parameters", None), dict):
        rope_theta = cfg.rope_parameters.get("rope_theta", 10000.0)
    meta = {
        "model_name": str(model_path),
        "num_layers": int(getattr(cfg, "num_hidden_layers", 24)),
        "num_heads": n_heads,
        "num_kv_heads": n_kv,
        "head_dim": head_dim,
        "vocab_size": int(getattr(cfg, "vocab_size", 32000)),
        "rope_theta": float(rope_theta or 10000.0),
    }
    return model, tok, meta


def _extract_model_k_biases(model: Any) -> Dict[int, torch.Tensor]:
    biases: Dict[int, torch.Tensor] = {}
    layers = getattr(getattr(model, "model", model), "layers", None)
    if layers is None:
        return biases
    for idx, layer in enumerate(layers):
        sa = getattr(layer, "self_attn", None)
        if sa is None:
            continue
        kp = getattr(sa, "k_proj", None)
        if kp is not None and getattr(kp, "bias", None) is not None:
            biases[idx] = kp.bias.detach()
    return biases


# ---------------------------------------------------------------------------
# Counted-Byte Agentic KV Caches (Transformers 4.x & 5.x Compatible)
# ---------------------------------------------------------------------------
def _fp8_quant_dequant_per_token(x: torch.Tensor) -> Tuple[torch.Tensor, int]:
    """Per-token symmetric FP8 (e4m3fn) quantization + exact counted bytes."""
    # x: [B, Hk, T, D]
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    scale = (amax / 448.0).to(torch.float16)
    q = (xf / scale.float()).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    deq = (q.float() * scale.float()).to(x.dtype)
    # Counted bytes: 1 B/elem payload + 2 B FP16 scale per (b, h, t)
    nbytes = int(q.numel() * 1 + scale.numel() * 2)
    return deq, nbytes


def _kivi_2b_quant_dequant(
    k: torch.Tensor, v: torch.Tensor, group_size: int = 64, residual_len: int = 64
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """KIVI 2-bit asymmetric: per-channel K (grouped by `group_size`), per-token V,
    plus BF16 residual buffer for the trailing `< residual_len` tokens."""
    B, Hk, T, D = k.shape
    n_quant = (T // group_size) * group_size
    if T - n_quant == 0 and T > 0:
        n_quant = max(0, T - residual_len)
    k_out = k.clone()
    v_out = v.clone()
    nbytes = 0
    if n_quant > 0:
        n_grp = n_quant // group_size
        # K: per-channel asymmetric 2-bit within each group of `group_size` tokens
        kg = k[:, :, :n_quant, :].float().view(B, Hk, n_grp, group_size, D)
        k_min = kg.amin(dim=3, keepdim=True)
        k_max = kg.amax(dim=3, keepdim=True)
        k_sc = ((k_max - k_min) / 3.0).clamp_min(1e-8).to(torch.float16)
        k_zp = k_min.to(torch.float16)
        k_q = ((kg - k_zp.float()) / k_sc.float()).round().clamp(0, 3)
        k_dq = (k_q * k_sc.float() + k_zp.float()).view(B, Hk, n_quant, D).to(k.dtype)
        k_out[:, :, :n_quant, :] = k_dq
        # V: per-token asymmetric 2-bit
        vg = v[:, :, :n_quant, :].float()
        v_min = vg.amin(dim=-1, keepdim=True)
        v_max = vg.amax(dim=-1, keepdim=True)
        v_sc = ((v_max - v_min) / 3.0).clamp_min(1e-8).to(torch.float16)
        v_zp = v_min.to(torch.float16)
        v_q = ((vg - v_zp.float()) / v_sc.float()).round().clamp(0, 3)
        v_dq = (v_q * v_sc.float() + v_zp.float()).to(v.dtype)
        v_out[:, :, :n_quant, :] = v_dq
        # Exact counted bytes:
        # K codes: 2 bits/elem = (B*Hk*n_quant*D)//4 + (scale+zp FP16 per group*D): 4*B*Hk*n_grp*D
        # V codes: 2 bits/elem = (B*Hk*n_quant*D)//4 + (scale+zp FP16 per token): 4*B*Hk*n_quant
        nbytes += (B * Hk * n_quant * D) // 4 + 4 * B * Hk * n_grp * D
        nbytes += (B * Hk * n_quant * D) // 4 + 4 * B * Hk * n_quant
    rem = T - n_quant
    if rem > 0:
        nbytes += 2 * B * Hk * rem * D * 2  # BF16 residual K+V
    return k_out, v_out, nbytes


def _make_agent_cache_cls():
    from transformers.cache_utils import DynamicCache

    class AgentBenchmarkCache(DynamicCache):
        """Real incremental KV cache for BF16 / FP8 / KIVI-2b / ManifoldKV v4 across 100 turns."""

        def __init__(
            self,
            method: str,
            num_layers: int,
            num_kv_heads: int,
            head_dim: int,
            batch_size: int,
            prefix_tokens: int,
            device: torch.device,
            dtype: torch.dtype,
            *,
            rope_theta: float = 10000.0,
            k_biases: Optional[Dict[int, torch.Tensor]] = None,
            kv_budget_pages_per_layer: int = 0,
            protected_recent_turns: int = 8,
            protected_recent_pages: int = 8,
            high_water_mark: float = 0.85,
            critical_water_mark: float = 0.95,
        ) -> None:
            super().__init__()
            self.method = method
            self.num_layers = num_layers
            self.num_kv_heads = num_kv_heads
            self.head_dim = head_dim
            self._batch_size = batch_size
            self.prefix_tokens = prefix_tokens
            self.device = device
            self.dtype = dtype
            self.rope_theta = float(rope_theta)
            self.k_biases = k_biases or {}
            self.kv_budget_pages_per_layer = int(kv_budget_pages_per_layer)

            self._seq_lens: List[int] = [0] * num_layers
            self._k_hist: List[Optional[torch.Tensor]] = [None] * num_layers
            self._v_hist: List[Optional[torch.Tensor]] = [None] * num_layers
            self._layer_bytes: List[int] = [0] * num_layers
            self._apc_prefix_requests: int = 0
            self._apc_prefix_hits: int = 0
            self._dual_band_active_layers: set[int] = set()
            self._dual_band_sources: Dict[int, str] = {}

            # ManifoldKV v4 per-layer state
            self._preset = get_manifold_preset("manifold_4b_s4d2b")
            self._R = build_rht_matrix(head_dim, device)
            self._carriers: List[Optional[DualBandCarrier]] = [None] * num_layers
            self._nested_ctrls: List[Optional[ManifoldNestedDemotionController]] = [
                None
            ] * num_layers
            # Per-layer encoded P=16 Anchor-Page & Nested page stores:
            # _mkv_pages[layer_idx][b][page_idx] = (kv_page_bytes, dc_anchor_or_none, nested_dict, sha256_hex)
            self._mkv_pages: List[List[List[Dict[str, Any]]]] = [
                [[] for _ in range(batch_size)] for _ in range(num_layers)
            ]
            self._mkv_sinks: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [
                None
            ] * num_layers
            self._mkv_tail_k: List[Optional[torch.Tensor]] = [None] * num_layers
            self._mkv_tail_v: List[Optional[torch.Tensor]] = [None] * num_layers
            self._mkv_seen_hashes: List[set[str]] = [set() for _ in range(num_layers)]
            # O(1) incremental dequantized sealed-page cache per layer (invalidated ONLY on tier change!)
            self._mkv_sealed_k: List[Optional[torch.Tensor]] = [None] * num_layers
            self._mkv_sealed_v: List[Optional[torch.Tensor]] = [None] * num_layers
            self._mkv_sealed_bytes: List[int] = [0] * num_layers
            self._kivi_q_len: List[int] = [0] * num_layers
            self._kivi_q_bytes: List[int] = [0] * num_layers

            if method == "manifold_v4":
                for li in range(num_layers):
                    if li in self.k_biases:
                        kb = self.k_biases[li].detach().to(device=device)
                        if kb.numel() == num_kv_heads * head_dim:
                            c = estimate_fast_carrier_from_bias(
                                kb.reshape(num_kv_heads, head_dim),
                                rotary_dim=head_dim,
                                block_size=64,
                                base=self.rope_theta,
                                is_neox_style=True,
                            )
                            self._carriers[li] = c
                            if bool(c.active_mask.any()):
                                self._dual_band_active_layers.add(li)
                                self._dual_band_sources[li] = "bias"
                    self._nested_ctrls[li] = ManifoldNestedDemotionController(
                        max_pages=4096,
                        device=device,
                        high_water_mark=high_water_mark,
                        critical_water_mark=critical_water_mark,
                        protected_recent_turns=protected_recent_turns,
                        protected_recent_pages=protected_recent_pages,
                        max_demote_tier=(
                            TIER_K2V2
                            if os.environ.get("VLLM_MANIFOLD_ALLOW_K2_DEMOTE", "").strip().lower()
                            in ("1", "true", "yes")
                            else TIER_K4V2
                        ),
                    )

        def get_seq_length(self, layer_idx: int = 0) -> int:
            if layer_idx < len(self._seq_lens):
                return self._seq_lens[layer_idx]
            return 0

        def get_mask_sizes(self, query_length: Any, layer_idx: int) -> Tuple[int, int]:
            q_len = (
                int(query_length)
                if isinstance(query_length, int)
                else int(query_length.shape[0])
            )
            kv_len = self.get_seq_length(layer_idx) + q_len
            return kv_len, 0

        def _ensure_layer_carrier_from_block0(
            self, layer_idx: int, k_b0: torch.Tensor
        ) -> Optional[DualBandCarrier]:
            c = self._carriers[layer_idx]
            if c is not None:
                return c if bool(c.active_mask.any()) else None
            # Case B: lazy extraction from Block 0 of agent 0 (APC root block)
            if k_b0.shape[0] >= max(NUM_EXACT_SINKS + 4, 16):
                c = estimate_fast_carrier_from_block0(
                    k_b0,
                    rotary_dim=self.head_dim,
                    block_size=64,
                    base=self.rope_theta,
                    is_neox_style=True,
                )
                self._carriers[layer_idx] = c
                if bool(c.active_mask.any()):
                    self._dual_band_active_layers.add(layer_idx)
                    self._dual_band_sources[layer_idx] = "block0"
                    return c
            return None

        def _dequant_mkv_rec(
            self,
            layer_idx: int,
            b: int,
            rec: Dict[str, Any],
            tier: int,
            carrier: Optional[DualBandCarrier],
        ) -> Tuple[torch.Tensor, torch.Tensor, int]:
            """Dequantize a single sealed page ONLY on creation or tier demotion (O(1) cached!)."""
            if rec.get("cached_tier") == tier and rec.get("cached_k") is not None:
                return rec["cached_k"], rec["cached_v"], int(rec["cached_unique_bytes"])
            P = ANCHOR_PAGE_SIZE
            D = self.head_dim
            ctrl = self._nested_ctrls[layer_idx]
            assert ctrl is not None
            pid = rec["global_pid"]
            if tier > TIER_K4V4 and ctrl.get_page(pid) is not None:
                kp_dq, vp_dq = manifold_nested_dequant_page(
                    ctrl.get_page(pid), tier, self._R, out_dtype=torch.float32
                )
                pg = ctrl.get_page(pid)
                ubytes = 0
                for k_field in (
                    "k_codes0",
                    "v_codes0",
                    "k_sc0",
                    "v_sc0",
                    "k_mu",
                    "v_mu",
                    "k_codes1",
                    "k_sc1",
                    "v_codes1",
                    "v_sc1",
                ):
                    t_f = pg.get(k_field)
                    if t_f is not None:
                        ubytes += int(t_f.numel() * t_f.element_size())
            else:
                recs = self._mkv_pages[layer_idx][b]
                pidx = rec["page_idx"]
                anc_idx = (pidx // ANCHOR_MACRO_PERIOD) * ANCHOR_MACRO_PERIOD
                anc_dc = recs[anc_idx]["anchor_dc"]
                kv_1 = rec["payload"].unsqueeze(0)
                dc_1 = anc_dc.unsqueeze(0)
                bt_1 = torch.tensor([0], device=self.device, dtype=torch.int32)
                kp_dq, vp_dq = manifold_anchor_page_dequant(
                    kv_1, bt_1, P, D, self._R, self._preset, dc_1, out_dtype=torch.float32
                )
                ubytes = int(rec["payload"].numel() * rec["payload"].element_size())
                if rec["anchor_dc"] is not None:
                    ubytes += int(rec["anchor_dc"].numel() * rec["anchor_dc"].element_size())
            if carrier is not None:
                pos_p = torch.arange(
                    rec["start_pos"], rec["start_pos"] + P, device=self.device, dtype=torch.int64
                )
                kp_dq = add_fast_carrier_post_rope(kp_dq, pos_p, carrier)
            k_cast = kp_dq.to(self.dtype).transpose(0, 1).contiguous()  # [Hk, P, D]
            v_cast = vp_dq.to(self.dtype).transpose(0, 1).contiguous()  # [Hk, P, D]
            rec["cached_tier"] = tier
            rec["cached_k"] = k_cast
            rec["cached_v"] = v_cast
            rec["cached_unique_bytes"] = ubytes
            return k_cast, v_cast, ubytes

        def _update_manifold_v4(
            self,
            key_states: torch.Tensor,
            value_states: torch.Tensor,
            layer_idx: int,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            # key_states / value_states: [B, Hk, T_new, D]
            B, Hk, T_new, D = key_states.shape
            P = ANCHOR_PAGE_SIZE  # 16
            old_len = self._seq_lens[layer_idx]
            new_len = old_len + T_new

            # Transpose to [B, T_new, Hk, D]
            k_new = key_states.transpose(1, 2).contiguous()
            v_new = value_states.transpose(1, 2).contiguous()

            # Save exact sinks for positions 0..3
            if old_len < NUM_EXACT_SINKS:
                ns = min(NUM_EXACT_SINKS, new_len) - old_len
                if self._mkv_sinks[layer_idx] is None:
                    sk = torch.zeros((B, NUM_EXACT_SINKS, Hk, D), device=self.device, dtype=self.dtype)
                    sv = torch.zeros_like(sk)
                    self._mkv_sinks[layer_idx] = (sk, sv)
                sk, sv = self._mkv_sinks[layer_idx]  # type: ignore[misc]
                sk[:, old_len : old_len + ns].copy_(k_new[:, :ns])
                sv[:, old_len : old_len + ns].copy_(v_new[:, :ns])

            # Append to exact BF16 tail buffer [B, tail_len, Hk, D]
            if self._mkv_tail_k[layer_idx] is None:
                tk, tv = k_new, v_new
            else:
                tk = torch.cat([self._mkv_tail_k[layer_idx], k_new], dim=1)  # type: ignore[list-item]
                tv = torch.cat([self._mkv_tail_v[layer_idx], v_new], dim=1)  # type: ignore[list-item]

            sealed_before = (old_len // P) * P
            # Lazy Case-B Dual-Band DC extraction from Block 0 once >= 16 tokens exist
            carrier = self._carriers[layer_idx]
            if carrier is None and sealed_before == 0 and tk.shape[1] >= P:
                carrier = self._ensure_layer_carrier_from_block0(layer_idx, tk[0, : min(64, tk.shape[1])])
            elif carrier is not None and not bool(carrier.active_mask.any()):
                carrier = None

            # Flush every full P=16 page into Causal Anchor-Page + Nested controller!
            n_flush_pages = tk.shape[1] // P
            ss = anchor_page_slot_size(D, self._preset, page_size=P)
            ctrl = self._nested_ctrls[layer_idx]
            assert ctrl is not None

            new_sealed_k_chunks: List[torch.Tensor] = []
            new_sealed_v_chunks: List[torch.Tensor] = []
            for fp in range(n_flush_pages):
                p_start = sealed_before + fp * P
                page_idx = p_start // P
                kp_all = tk[:, fp * P : (fp + 1) * P]  # [B, P, Hk, D]
                vp_all = tv[:, fp * P : (fp + 1) * P]
                fp_k_b: List[torch.Tensor] = []
                fp_v_b: List[torch.Tensor] = []

                # Encode each agent's page with P=16 Causal Anchor-Page + Dual-Band DC
                for b in range(B):
                    kp_b = kp_all[b]
                    vp_b = vp_all[b]
                    if carrier is not None:
                        pos_p = torch.arange(p_start, p_start + P, device=self.device, dtype=torch.int64)
                        kp_enc = subtract_fast_carrier_post_rope(kp_b, pos_p, carrier).to(kp_b.dtype)
                    else:
                        kp_enc = kp_b

                    # Reuse macro-period anchor DC slab from anchor page (page_idx // 4 * 4)
                    anc_idx = (page_idx // ANCHOR_MACRO_PERIOD) * ANCHOR_MACRO_PERIOD
                    kv_tmp = torch.zeros((2, P, Hk, ss), device=self.device, dtype=torch.uint8)
                    dc_tmp = torch.zeros((2, Hk, 2, D), device=self.device, dtype=torch.float16)
                    if page_idx == anc_idx:
                        bt_tmp = torch.tensor([0, 1], device=self.device, dtype=torch.int32)
                        manifold_anchor_page_store(
                            kp_enc, vp_b, kv_tmp, bt_tmp, 0, self._R, self._preset, dc_tmp
                        )
                        page_payload = kv_tmp[0].clone()
                        page_dc = dc_tmp[0].clone()
                    else:
                        # Load anchor's DC slab so follower page is 100% causal & APC-invariant!
                        anc_rec = self._mkv_pages[layer_idx][b][anc_idx]
                        dc_tmp[0].copy_(anc_rec["anchor_dc"])
                        bt_tmp = torch.tensor([0, 1], device=self.device, dtype=torch.int32)
                        manifold_anchor_page_store(
                            kp_enc, vp_b, kv_tmp, bt_tmp, P, self._R, self._preset, dc_tmp
                        )
                        page_payload = kv_tmp[1].clone()
                        page_dc = None

                    # Compute bit-exact SHA-256 hash of encoded page for real APC verification
                    h_obj = hashlib.sha256(page_payload.detach().cpu().numpy().tobytes())
                    if page_dc is not None:
                        h_obj.update(page_dc.detach().cpu().numpy().tobytes())
                    page_hash = h_obj.hexdigest()

                    if p_start + P <= self.prefix_tokens:
                        if b == 0:
                            self._mkv_seen_hashes[layer_idx].add(page_hash)
                        else:
                            self._apc_prefix_requests += 1
                            if page_hash in self._mkv_seen_hashes[layer_idx]:
                                self._apc_prefix_hits += 1

                    # Register in ManifoldNestedDemotionController (K4V4 -> K4V2 -> K2V2)
                    global_pid = (
                        page_idx
                        if (p_start + P <= self.prefix_tokens and page_hash in self._mkv_seen_hashes[layer_idx])
                        else (self.prefix_tokens // P + b * 256 + page_idx)
                    )
                    ctrl.ensure_capacity(global_pid + 1)
                    nested_enc = manifold_nested_encode_page(
                        kp_enc, vp_b, self._R, sink_mask=(
                            torch.arange(P, device=self.device) < NUM_EXACT_SINKS if page_idx == 0 else None
                        )
                    )
                    if global_pid not in ctrl._registered_pages:
                        ctrl.register_page(
                            global_pid,
                            nested_enc,
                            k1_blk_id=100000 + global_pid,
                            v1_blk_id=200000 + global_pid,
                            tier=TIER_K4V4,
                        )

                    rec: Dict[str, Any] = {
                        "page_idx": page_idx,
                        "global_pid": global_pid,
                        "payload": page_payload,
                        "anchor_dc": page_dc,
                        "hash": page_hash,
                        "start_pos": p_start,
                        "cached_tier": None,
                        "cached_k": None,
                        "cached_v": None,
                        "cached_unique_bytes": 0,
                    }
                    self._mkv_pages[layer_idx][b].append(rec)
                    kd, vd, _ = self._dequant_mkv_rec(
                        layer_idx, b, rec, ctrl.get_tier(global_pid), carrier
                    )
                    fp_k_b.append(kd)
                    fp_v_b.append(vd)

                new_sealed_k_chunks.append(torch.stack(fp_k_b, dim=0))  # [B, Hk, P, D]
                new_sealed_v_chunks.append(torch.stack(fp_v_b, dim=0))

            # Append newly sealed chunks to persistent layer sealed KV cache in O(n_flush_pages)
            if new_sealed_k_chunks:
                k_add = torch.cat(new_sealed_k_chunks, dim=2)
                v_add = torch.cat(new_sealed_v_chunks, dim=2)
                if self._mkv_sealed_k[layer_idx] is None:
                    self._mkv_sealed_k[layer_idx] = k_add
                    self._mkv_sealed_v[layer_idx] = v_add
                else:
                    self._mkv_sealed_k[layer_idx] = torch.cat(
                        [self._mkv_sealed_k[layer_idx], k_add], dim=2  # type: ignore[list-item]
                    )
                    self._mkv_sealed_v[layer_idx] = torch.cat(
                        [self._mkv_sealed_v[layer_idx], v_add], dim=2  # type: ignore[list-item]
                    )
                # Overlay exact BF16 sinks 0..3 onto sealed page 0
                if sealed_before == 0 and self._mkv_sinks[layer_idx] is not None:
                    sk, sv = self._mkv_sinks[layer_idx]  # type: ignore[misc]
                    ns = min(NUM_EXACT_SINKS, self._mkv_sealed_k[layer_idx].shape[2])  # type: ignore[union-attr]
                    self._mkv_sealed_k[layer_idx][:, :, :ns, :] = sk[:, :ns].transpose(1, 2)  # type: ignore[index]
                    self._mkv_sealed_v[layer_idx][:, :, :ns, :] = sv[:, :ns].transpose(1, 2)  # type: ignore[index]

            # Update remaining tail
            rem_start = n_flush_pages * P
            if rem_start < tk.shape[1]:
                self._mkv_tail_k[layer_idx] = tk[:, rem_start:].contiguous()
                self._mkv_tail_v[layer_idx] = tv[:, rem_start:].contiguous()
            else:
                self._mkv_tail_k[layer_idx] = None
                self._mkv_tail_v[layer_idx] = None

            # Track active sequences & trigger live automatic KV-pressure Nested demotion!
            freed: List[int] = []
            if self.kv_budget_pages_per_layer > 0 and n_flush_pages > 0:
                for b in range(B):
                    pids_b = [rec["global_pid"] for rec in self._mkv_pages[layer_idx][b]]
                    if pids_b:
                        ctrl._active_seq_pages[b] = pids_b
                        if T_new > 1 or len(pids_b) > (old_len // P):
                            ctrl.record_turn(b, pids_b)
                freed = ctrl.check_and_demote(total_blocks=self.kv_budget_pages_per_layer)

            # Re-dequantize ONLY pages whose tier actually changed due to auto-demotion!
            if freed and self._mkv_sealed_k[layer_idx] is not None:
                sk_buf = self._mkv_sealed_k[layer_idx]
                sv_buf = self._mkv_sealed_v[layer_idx]
                assert sk_buf is not None and sv_buf is not None
                for b in range(B):
                    for rec in self._mkv_pages[layer_idx][b]:
                        t_now = ctrl.get_tier(rec["global_pid"])
                        if t_now != rec.get("cached_tier"):
                            kd, vd, _ = self._dequant_mkv_rec(layer_idx, b, rec, t_now, carrier)
                            sp = rec["start_pos"]
                            sk_buf[b, :, sp : sp + P, :].copy_(kd)
                            sv_buf[b, :, sp : sp + P, :].copy_(vd)
                            if sp == 0 and self._mkv_sinks[layer_idx] is not None:
                                sk_s, sv_s = self._mkv_sinks[layer_idx]  # type: ignore[misc]
                                ns = min(NUM_EXACT_SINKS, P)
                                sk_buf[b, :, :ns, :].copy_(sk_s[b, :ns].transpose(0, 1))
                                sv_buf[b, :, :ns, :].copy_(sv_s[b, :ns].transpose(0, 1))

            # Recompute exact counted sealed bytes ONLY when pages changed or demoted
            if n_flush_pages > 0 or freed:
                unique_hashes: set[str] = set()
                sealed_bytes = 0
                for b in range(B):
                    for rec in self._mkv_pages[layer_idx][b]:
                        h = rec["hash"]
                        if h not in unique_hashes:
                            unique_hashes.add(h)
                            sealed_bytes += int(rec["cached_unique_bytes"])
                if self._mkv_sinks[layer_idx] is not None and self._mkv_sealed_k[layer_idx] is not None:
                    ns = min(NUM_EXACT_SINKS, self._mkv_sealed_k[layer_idx].shape[2])  # type: ignore[union-attr]
                    sealed_bytes += int(ns * Hk * D * 2 * 2)  # shared prefix sinks
                self._mkv_sealed_bytes[layer_idx] = sealed_bytes

            # Assemble final [B, Hk, new_len, D] in O(1) (zero redundant dequantization!)
            tail_bytes = 0
            if self._mkv_tail_k[layer_idx] is not None:
                tk_t = self._mkv_tail_k[layer_idx]
                tv_t = self._mkv_tail_v[layer_idx]
                assert tk_t is not None and tv_t is not None
                tail_bytes = int(tk_t.numel() * tk_t.element_size() + tv_t.numel() * tv_t.element_size())
                tk_h = tk_t.transpose(1, 2)
                tv_h = tv_t.transpose(1, 2)
                if self._mkv_sealed_k[layer_idx] is None:
                    k_out, v_out = tk_h, tv_h
                else:
                    k_out = torch.cat([self._mkv_sealed_k[layer_idx], tk_h], dim=2)  # type: ignore[list-item]
                    v_out = torch.cat([self._mkv_sealed_v[layer_idx], tv_h], dim=2)  # type: ignore[list-item]
            else:
                k_out = self._mkv_sealed_k[layer_idx]
                v_out = self._mkv_sealed_v[layer_idx]
                assert k_out is not None and v_out is not None

            self._layer_bytes[layer_idx] = self._mkv_sealed_bytes[layer_idx] + tail_bytes
            self._seq_lens[layer_idx] = new_len
            return k_out, v_out

        def update(
            self,
            key_states: torch.Tensor,
            value_states: torch.Tensor,
            layer_idx: int,
            *args: Any,
            **kwargs: Any,
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            if self.method == "manifold_v4":
                return self._update_manifold_v4(key_states, value_states, layer_idx)

            if self.method == "fp8":
                k_dq_new, kb = _fp8_quant_dequant_per_token(key_states)
                v_dq_new, vb = _fp8_quant_dequant_per_token(value_states)
                if self._k_hist[layer_idx] is None:
                    k_cat, v_cat = k_dq_new, v_dq_new
                else:
                    k_cat = torch.cat([self._k_hist[layer_idx], k_dq_new], dim=2)  # type: ignore[list-item]
                    v_cat = torch.cat([self._v_hist[layer_idx], v_dq_new], dim=2)  # type: ignore[list-item]
                self._k_hist[layer_idx] = k_cat
                self._v_hist[layer_idx] = v_cat
                self._seq_lens[layer_idx] = int(k_cat.shape[2])
                self._layer_bytes[layer_idx] += kb + vb
                return k_cat, v_cat

            if self._k_hist[layer_idx] is None:
                k_cat, v_cat = key_states, value_states
            else:
                k_cat = torch.cat([self._k_hist[layer_idx], key_states], dim=2)  # type: ignore[list-item]
                v_cat = torch.cat([self._v_hist[layer_idx], value_states], dim=2)  # type: ignore[list-item]
            self._k_hist[layer_idx] = k_cat
            self._v_hist[layer_idx] = v_cat
            self._seq_lens[layer_idx] = int(k_cat.shape[2])

            B, Hk, T, D = k_cat.shape
            if self.method == "bf16":
                self._layer_bytes[layer_idx] = int(2 * B * Hk * T * D * 2)
                return k_cat, v_cat
            if self.method == "kivi2b":
                q_done = self._kivi_q_len[layer_idx]
                group_size = 64
                # Quantize only newly completed 64-token groups (keeping <64 residual in BF16)
                rem = T - q_done
                n_new_q = (rem // group_size) * group_size
                if n_new_q > 0 and (rem - n_new_q) == 0 and T > 0:
                    n_new_q = max(0, n_new_q - group_size)
                if n_new_q > 0:
                    k_sl = k_cat[:, :, q_done : q_done + n_new_q, :]
                    v_sl = v_cat[:, :, q_done : q_done + n_new_q, :]
                    k_dq_sl, v_dq_sl, nb_sl = _kivi_2b_quant_dequant(
                        k_sl, v_sl, group_size=group_size, residual_len=0
                    )
                    k_cat = k_cat.clone()
                    v_cat = v_cat.clone()
                    k_cat[:, :, q_done : q_done + n_new_q, :] = k_dq_sl
                    v_cat[:, :, q_done : q_done + n_new_q, :] = v_dq_sl
                    self._k_hist[layer_idx] = k_cat
                    self._v_hist[layer_idx] = v_cat
                    self._kivi_q_len[layer_idx] = q_done + n_new_q
                    self._kivi_q_bytes[layer_idx] += nb_sl
                rem_after = T - self._kivi_q_len[layer_idx]
                self._layer_bytes[layer_idx] = self._kivi_q_bytes[layer_idx] + int(
                    2 * B * Hk * rem_after * D * 2
                )
                return k_cat, v_cat
            raise ValueError(f"Unknown method {self.method!r}")

        def total_kv_bytes(self) -> int:
            return int(sum(self._layer_bytes))

        def apc_hit_rate(self) -> float:
            if self._apc_prefix_requests <= 0:
                return 0.0
            return float(self._apc_prefix_hits) / float(self._apc_prefix_requests)

        def demotion_summary(self) -> Dict[str, int]:
            out = {"demotions_k4v2": 0, "demotions_k2v2": 0, "preemptions_avoided": 0, "reclaimed_plane1_blocks": 0}
            for ctrl in self._nested_ctrls:
                if ctrl is None:
                    continue
                st = ctrl.stats()
                out["demotions_k4v2"] += int(st["total_demotions_k4v2"])
                out["demotions_k2v2"] += int(st["total_demotions_k2v2"])
                out["preemptions_avoided"] += int(st["preemptions_avoided"])
                out["reclaimed_plane1_blocks"] += int(st["reclaimed_plane1_blocks"])
            return out

    return AgentBenchmarkCache


# ---------------------------------------------------------------------------
# Tool-Calling 100-Turn Workload Generator
# ---------------------------------------------------------------------------
def build_agent_turns(
    tokenizer: Any,
    vocab_size: int,
    batch_size: int,
    prefix_tokens: int,
    num_turns: int,
    turn_tokens: int,
    device: torch.device,
) -> Tuple[torch.Tensor, List[torch.Tensor], List[int]]:
    """Generate shared system/repo prefix + `num_turns` growing JSON tool-calling chunks
    for `batch_size` parallel agents, plus the list of JSON structural token IDs."""
    sys_prompt = (
        "You are an autonomous coding agent operating on a large repository. "
        "Available tools: read_file(path, start, end), grep(pattern, dir), "
        "edit_file(path, target, replacement), run_tests(cmd). "
        "Always emit valid JSON tool calls with keys tool, args, status, result. "
    ) * 8

    json_token_ids: List[int] = []
    if tokenizer is not None:
        pref_ids = tokenizer.encode(sys_prompt, add_special_tokens=False)
        while len(pref_ids) < prefix_tokens:
            pref_ids = pref_ids + pref_ids
        prefix = torch.tensor(pref_ids[:prefix_tokens], device=device, dtype=torch.long)
        prefix_batch = prefix.unsqueeze(0).expand(batch_size, -1).contiguous()

        for sym in ("{", "}", '"', ":", ",", "[", "]", '":', '",', "true", "false"):
            ids = tokenizer.encode(sym, add_special_tokens=False)
            if ids:
                json_token_ids.append(int(ids[0]))
        json_token_ids = sorted(set(json_token_ids))

        turns: List[torch.Tensor] = []
        for t in range(1, num_turns + 1):
            rows = []
            for b in range(batch_size):
                msg = (
                    f'\n{{"agent": {b}, "turn": {t}, "tool": "read_file", '
                    f'"args": {{"path": "src/mod_{b}_{t % 7}.py", "line": {t * 10}}}, '
                    f'"status": "ok", "result": "val_{b}_{t}"}}'
                )
                ids = tokenizer.encode(msg, add_special_tokens=False)
                while len(ids) < turn_tokens:
                    ids = ids + ids
                rows.append(ids[:turn_tokens])
            turns.append(torch.tensor(rows, device=device, dtype=torch.long))
        return prefix_batch, turns, json_token_ids

    # Deterministic synthetic token IDs (vocab 0..vocab_size-1, reserving 10..17 as JSON structural tokens)
    g = torch.Generator(device="cpu").manual_seed(2026)
    pref_1d = torch.randint(20, max(21, vocab_size), (prefix_tokens,), generator=g, dtype=torch.long)
    prefix_batch = pref_1d.to(device).unsqueeze(0).expand(batch_size, -1).contiguous()
    json_token_ids = list(range(10, min(18, vocab_size)))
    turns = []
    for t in range(1, num_turns + 1):
        chunk = torch.randint(20, max(21, vocab_size), (batch_size, turn_tokens), generator=g, dtype=torch.long)
        # Sprinkle JSON structural tokens at deterministic offsets in every turn
        chunk[:, 0] = 10
        if turn_tokens >= 4:
            chunk[:, 2] = 12
            chunk[:, -1] = 11
        turns.append(chunk.to(device))
    return prefix_batch, turns, json_token_ids


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


# ---------------------------------------------------------------------------
# Clean-Room Trajectory Tail-Risk & Pre-lm_head Geometric Drift Metrics
# ---------------------------------------------------------------------------
def compute_tv(logits_ref: torch.Tensor, logits_q: torch.Tensor) -> torch.Tensor:
    """Bounded per-position Total Variation `TV_t = 0.5 * sum(|p - q|)` in `[0, 1]`."""
    p = F.softmax(logits_ref.float(), dim=-1)
    q = F.softmax(logits_q.float(), dim=-1)
    return (0.5 * (p - q).abs().sum(dim=-1)).clamp(0.0, 1.0)


def compute_cvar(values: Sequence[float], alpha: float) -> float:
    """Exact upper-tail Conditional Value-at-Risk (mean of worst `alpha` fraction)."""
    if not (0.0 < alpha <= 1.0):
        raise ValueError(f"alpha must be in (0, 1], got {alpha!r}")
    arr = sorted((float(v) for v in values if math.isfinite(float(v))), reverse=True)
    if not arr:
        return 0.0
    budget = float(alpha) * float(len(arr))
    if budget <= 1.0:
        return float(arr[0])
    full = int(math.floor(budget))
    rem = budget - full
    total = sum(arr[:full])
    if rem > 0.0 and full < len(arr):
        total += rem * arr[full]
    return float(total / budget)


def compute_answer_nats(tv_values: Sequence[float], eps: float = 1e-6) -> float:
    """Multiplicative trajectory risk `sum_t(-ln(max(1 - TV_t, eps)))`."""
    total = 0.0
    for tv in tv_values:
        tv_f = float(tv)
        if not math.isfinite(tv_f):
            tv_f = 1.0
        tv_f = min(1.0, max(0.0, tv_f))
        total += -math.log(max(1.0 - tv_f, eps))
    return float(total)


def compute_voronoi_margin_bruteforce(
    weight: torch.Tensor,
    logits: torch.Tensor,
) -> torch.Tensor:
    """Exact brute-force Euclidean Voronoi margin `rho_t = min_{j != a} (z_a - z_j) / ||u_a - u_j||_2`.

    Args:
        weight: `[V, d]` unquantized `lm_head.weight`.
        logits: `[B, V]` or `[V]` reference logits `U h (+ b)`.
    Returns:
        `[B]` (or scalar) float32 exact Voronoi margin `rho_t >= 0`.
    """
    squeeze = logits.ndim == 1
    z_all = logits.unsqueeze(0).float() if squeeze else logits.float()
    U = weight.float().to(device=z_all.device)
    B, V = z_all.shape
    out = torch.zeros((B,), device=z_all.device, dtype=torch.float32)
    if V <= 1:
        out.fill_(float("inf"))
        return out[0] if squeeze else out
    for b in range(B):
        z = z_all[b]
        if not bool(torch.isfinite(z).all().item()):
            out[b] = 0.0
            continue
        a = int(z.argmax().item())
        z_a = z[a]
        dz = (z_a - z).clamp_min(0.0)
        denom = (U[a].unsqueeze(0) - U).norm(dim=-1)
        zero_den = denom <= 0.0
        ratios = torch.where(
            zero_den,
            torch.where(dz > 0.0, torch.full_like(dz, float("inf")), torch.zeros_like(dz)),
            dz / denom.clamp_min(1e-30),
        )
        ratios[a] = float("inf")
        out[b] = ratios.amin()
    return out[0] if squeeze else out


def compute_voronoi_margin_pruned(
    weight: torch.Tensor,
    logits: torch.Tensor,
    *,
    row_norms: Optional[torch.Tensor] = None,
    top_k0: int = 256,
) -> torch.Tensor:
    """Exact pre-`lm_head` Euclidean Voronoi margin with norm-triangle lower-bound pruning.

    Uses the exact lower bound `||u_a - u_j||_2 <= ||u_a||_2 + ||u_j||_2` so any
    competitor with `(z_a - z_j) >= rho_best * (||u_a||_2 + ||u_j||_2)` is pruned
    with ZERO approximation error vs brute-force over the full vocabulary.
    """
    squeeze = logits.ndim == 1
    z_all = logits.unsqueeze(0).float() if squeeze else logits.float()
    U = weight.float().to(device=z_all.device)
    B, V = z_all.shape
    out = torch.zeros((B,), device=z_all.device, dtype=torch.float32)
    if V <= 1:
        out.fill_(float("inf"))
        return out[0] if squeeze else out
    norms = (
        row_norms.float().to(device=z_all.device)
        if row_norms is not None
        else U.norm(dim=-1)
    )
    k0 = min(V, max(2, int(top_k0)))
    for b in range(B):
        z = z_all[b]
        if not bool(torch.isfinite(z).all().item()):
            out[b] = 0.0
            continue
        top_vals, top_idx = torch.topk(z, k=k0, dim=-1)
        a = int(top_idx[0].item())
        z_a = top_vals[0]
        u_a = U[a]
        n_a = norms[a]

        # Step 1: exact distance on top-k0 highest-logit competitors
        comp_idx = top_idx[1:]
        dz_top = (z_a - top_vals[1:]).clamp_min(0.0)
        den_top = (u_a.unsqueeze(0) - U.index_select(0, comp_idx)).norm(dim=-1)
        r_top = torch.where(
            den_top <= 0.0,
            torch.where(dz_top > 0.0, torch.full_like(dz_top, float("inf")), torch.zeros_like(dz_top)),
            dz_top / den_top.clamp_min(1e-30),
        )
        rho_best = float(r_top.amin().item())
        if rho_best <= 0.0:
            out[b] = 0.0
            continue

        # Step 2: exact triangle-inequality pruning across the entire vocabulary
        if k0 < V:
            dz_all = (z_a - z).clamp_min(0.0)
            # Competitor can only beat rho_best if dz_all < rho_best * (n_a + norms)
            # (or if dz_all == 0.0, which could be a tie).
            if math.isfinite(rho_best):
                cand_mask = (dz_all <= 0.0) | (dz_all < (rho_best * (n_a + norms) * (1.0 + 1e-6)))
            else:
                cand_mask = torch.ones((V,), device=z_all.device, dtype=torch.bool)
            cand_mask[a] = False
            cand_mask.index_fill_(0, comp_idx, False)
            cand_idx = cand_mask.nonzero(as_tuple=False).squeeze(-1)
            if cand_idx.numel() > 0:
                dz_c = dz_all.index_select(0, cand_idx)
                den_c = (u_a.unsqueeze(0) - U.index_select(0, cand_idx)).norm(dim=-1)
                r_c = torch.where(
                    den_c <= 0.0,
                    torch.where(dz_c > 0.0, torch.full_like(dz_c, float("inf")), torch.zeros_like(dz_c)),
                    dz_c / den_c.clamp_min(1e-30),
                )
                cand_min = float(r_c.amin().item())
                if cand_min < rho_best:
                    rho_best = cand_min
        out[b] = rho_best
    return out[0] if squeeze else out


def compute_ldd(
    h_ref: torch.Tensor,
    h_q: torch.Tensor,
    rho: torch.Tensor,
) -> torch.Tensor:
    """Local Decision Distortion `LDD_t = ||h_hat - h||_2 / rho_t`.

    Under an unquantized `lm_head`, `LDD_t < 1` mathematically guarantees 0 greedy flips.
    """
    delta = (h_q.float() - h_ref.float()).norm(dim=-1)
    rho_f = rho.float().to(device=delta.device)
    zero_delta = delta <= 0.0
    zero_rho = rho_f <= 0.0
    return torch.where(
        zero_delta,
        torch.zeros_like(delta),
        torch.where(
            zero_rho,
            torch.full_like(delta, float("inf")),
            delta / rho_f.clamp_min(1e-30),
        ),
    )


def _geomean_ldd(values: Sequence[float]) -> float:
    """Geometric mean of positive finite LDD values (0.0 when all finite values are 0).

    Skipping exact-zero unquantized residual positions avoids arbitrary `ln(eps)`
    collapse (e.g., `-27.6` from `1e-12`) while `frac_ldd_lt_1` still accounts for them.
    """
    pos = [float(v) for v in values if math.isfinite(float(v)) and float(v) > 0.0]
    if not pos:
        return 0.0
    mean_log = sum(math.log(v) for v in pos) / float(len(pos))
    return float(math.exp(mean_log))


def _sample_std(vals: Sequence[float]) -> float:
    n = len(vals)
    if n <= 1:
        return 0.0
    mu = sum(vals) / float(n)
    var = sum((x - mu) ** 2 for x in vals) / float(n - 1)
    return float(math.sqrt(max(0.0, var)))


def summarize_trajectory_quality(
    per_agent_tv: List[List[float]],
    per_agent_conf_flips: List[List[int]],
    per_agent_conf_total: List[List[int]],
    per_agent_ldd: List[List[float]],
    per_agent_ldd_lt1_flips: List[List[int]],
    per_agent_rho: List[List[float]],
    *,
    n_bootstrap: int = 200,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Aggregate bounded TV, CVaR 10%/1%, multiplicative Answer Nats / Survival Prob,
    confident flip rate, geometric-mean LDD, and agent-level bootstrap std."""
    B = len(per_agent_tv)
    all_tv = [x for row in per_agent_tv for x in row]
    all_ldd = [x for row in per_agent_ldd for x in row]
    all_rho = [x for row in per_agent_rho for x in row if math.isfinite(x)]

    mean_tv = float(sum(all_tv) / max(1, len(all_tv)))
    cvar_10 = compute_cvar(all_tv, 0.10)
    cvar_1 = compute_cvar(all_tv, 0.01)

    agent_nats = [compute_answer_nats(row) for row in per_agent_tv]
    answer_nats = float(sum(agent_nats) / max(1, len(agent_nats)))
    survival_prob = float(math.exp(-min(answer_nats, 700.0)))

    conf_flips = sum(sum(row) for row in per_agent_conf_flips)
    conf_total = sum(sum(row) for row in per_agent_conf_total)
    conf_flip_rate = float(conf_flips) / float(conf_total) if conf_total > 0 else 0.0
    preserved_cont = (
        float(sum(1 for row in per_agent_conf_flips if sum(row) == 0)) / float(B)
        if B > 0
        else 1.0
    )

    geomean_ldd = _geomean_ldd(all_ldd)
    frac_ldd_lt_1 = (
        float(sum(1 for x in all_ldd if math.isfinite(x) and x < 1.0)) / float(len(all_ldd))
        if all_ldd
        else 1.0
    )
    ldd_lt_1_flips = sum(sum(row) for row in per_agent_ldd_lt1_flips)
    mean_rho = float(sum(all_rho) / max(1, len(all_rho))) if all_rho else 0.0

    # Sequence/agent-level bootstrap standard error (resampling whole agent trajectories!)
    boot_keys = (
        "mean_tv",
        "cvar_10pct_tv",
        "cvar_1pct_tv",
        "answer_nats",
        "survival_prob",
        "confident_flip_rate",
        "geomean_ldd",
    )
    boot_std: Dict[str, float] = {k: 0.0 for k in boot_keys}
    if B >= 2 and n_bootstrap >= 2:
        rng = random.Random(seed)
        samples: Dict[str, List[float]] = {k: [] for k in boot_keys}
        for _ in range(n_bootstrap):
            idxs = [rng.randrange(B) for _ in range(B)]
            b_tv = [x for i in idxs for x in per_agent_tv[i]]
            b_ldd = [x for i in idxs for x in per_agent_ldd[i]]
            b_nats = sum(agent_nats[i] for i in idxs) / float(B)
            b_cf = sum(sum(per_agent_conf_flips[i]) for i in idxs)
            b_ct = sum(sum(per_agent_conf_total[i]) for i in idxs)
            samples["mean_tv"].append(sum(b_tv) / max(1, len(b_tv)))
            samples["cvar_10pct_tv"].append(compute_cvar(b_tv, 0.10))
            samples["cvar_1pct_tv"].append(compute_cvar(b_tv, 0.01))
            samples["answer_nats"].append(b_nats)
            samples["survival_prob"].append(math.exp(-min(b_nats, 700.0)))
            samples["confident_flip_rate"].append(float(b_cf) / float(b_ct) if b_ct > 0 else 0.0)
            samples["geomean_ldd"].append(_geomean_ldd(b_ldd))
        boot_std = {k: round(_sample_std(samples[k]), 6) for k in boot_keys}

    return {
        "mean_tv": round(mean_tv, 6),
        "cvar_10pct_tv": round(cvar_10, 6),
        "cvar_1pct_tv": round(cvar_1, 6),
        "answer_nats": round(answer_nats, 6),
        "survival_prob": round(survival_prob, 6),
        "confident_flip_rate": round(conf_flip_rate, 6),
        "confident_flips": int(conf_flips),
        "confident_total": int(conf_total),
        "preserved_continuations": round(preserved_cont, 4),
        "geomean_ldd": round(geomean_ldd, 6),
        "frac_ldd_lt_1": round(frac_ldd_lt_1, 4),
        "ldd_lt_1_flips": int(ldd_lt_1_flips),
        "mean_voronoi_rho": round(mean_rho, 6),
        "bootstrap_std": boot_std,
    }


@torch.no_grad()
def run_benchmark(args: argparse.Namespace) -> Dict[str, Any]:
    apply_profile("agent-parallel-longctx")

    if args.device == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif hasattr(torch, "xpu") and torch.xpu.is_available():
            device = torch.device("xpu")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    if device.type == "cpu" and dtype == torch.float16:
        dtype = torch.bfloat16

    model_path = args.model
    if not args.synthetic_tiny and not model_path:
        model_path = discover_local_causal_lm(max_model_gb=args.max_model_gb)

    if args.dry_run and not args.synthetic_tiny:
        cap = kv_capacity_report("manifold_4b_s4d2b", kv_budget_gib=16.0)
        summary = {
            "dry_run": True,
            "discovered_model": model_path,
            "device": str(device),
            "dtype": str(dtype),
            "batch_size": args.batch_size,
            "num_turns": args.num_turns,
            "prefix_tokens": args.prefix_tokens,
            "turn_tokens": args.turn_tokens,
            "final_context_tokens": args.prefix_tokens + args.num_turns * args.turn_tokens,
            "methods": [m.strip() for m in args.methods.split(",") if m.strip()],
            "capacity_sample_16gib": cap,
        }
        print(json.dumps(summary, indent=2))
        return summary

    tokenizer = None
    if args.synthetic_tiny:
        model, meta = build_synthetic_tiny_model(device, dtype)
    else:
        if not model_path:
            raise SystemExit(
                "No local BF16/FP16 CausalLM found in HF cache; pass --model <path> or --synthetic-tiny"
            )
        model, tokenizer, meta = load_real_model(model_path, device, dtype)

    k_biases = _extract_model_k_biases(model)
    B = int(args.batch_size)
    T_turns = int(args.num_turns)
    P_pref = int(args.prefix_tokens)
    T_delta = int(args.turn_tokens)
    final_ctx = P_pref + T_turns * T_delta
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if "bf16" not in methods:
        methods = ["bf16", *methods]

    # Auto-calibrate KV page budget so ManifoldKV v4 crosses 0.85 high-water mark around ~65% of turns
    total_unique_pages_end = (P_pref // ANCHOR_PAGE_SIZE) + B * ((T_turns * T_delta) // ANCHOR_PAGE_SIZE)
    kv_budget_pages = (
        int(args.kv_budget_pages_per_layer)
        if args.kv_budget_pages_per_layer > 0
        else max(4, int(round(total_unique_pages_end * 0.72)))
    )

    prefix_batch, turn_chunks, json_token_ids = build_agent_turns(
        tokenizer, meta["vocab_size"], B, P_pref, T_turns, T_delta, device
    )
    json_id_set = set(json_token_ids)
    json_id_tensor = (
        torch.tensor(json_token_ids, device=device, dtype=torch.long)
        if json_token_ids
        else None
    )

    CacheCls = _make_agent_cache_cls()
    gold_turn_logits: List[torch.Tensor] = []
    gold_turn_h: List[torch.Tensor] = []
    gold_turn_rho: List[torch.Tensor] = []

    lm_head = model.get_output_embeddings()
    if lm_head is None:
        lm_head = getattr(model, "lm_head", None)
    lm_head_weight: Optional[torch.Tensor] = (
        lm_head.weight.detach() if (lm_head is not None and hasattr(lm_head, "weight")) else None
    )
    lm_head_row_norms: Optional[torch.Tensor] = (
        lm_head_weight.float().norm(dim=-1) if lm_head_weight is not None else None
    )
    captured_h_last: List[Optional[torch.Tensor]] = [None]

    def _capture_pre_lm_head(_mod: Any, inputs: Tuple[Any, ...]) -> None:
        if inputs and isinstance(inputs[0], torch.Tensor) and inputs[0].ndim >= 2:
            captured_h_last[0] = inputs[0][:, -1, :].detach()

    hook_handle = lm_head.register_forward_pre_hook(_capture_pre_lm_head) if lm_head is not None else None

    results: Dict[str, Any] = {
        "model": meta,
        "device": str(device),
        "dtype": str(dtype),
        "workload": {
            "batch_size": B,
            "num_turns": T_turns,
            "prefix_tokens": P_pref,
            "turn_tokens": T_delta,
            "final_context_tokens": final_ctx,
            "kv_budget_pages_per_layer": kv_budget_pages,
        },
        "methods": {},
    }

    try:
        for method in methods:
            cache = CacheCls(
                method=method,
                num_layers=meta["num_layers"],
                num_kv_heads=meta["num_kv_heads"],
                head_dim=meta["head_dim"],
                batch_size=B,
                prefix_tokens=P_pref,
                device=device,
                dtype=dtype,
                rope_theta=meta["rope_theta"],
                k_biases=k_biases,
                kv_budget_pages_per_layer=kv_budget_pages,
                protected_recent_turns=min(8, max(2, T_turns // 6)),
                protected_recent_pages=min(8, max(2, (T_turns * T_delta) // (ANCHOR_PAGE_SIZE * 6))),
            )
            # 1. Prefill shared system/repo prefix
            out_p = model(input_ids=prefix_batch, past_key_values=cache, use_cache=True)
            del out_p

            top1_hits = 0
            top5_hits = 0
            total_preds = 0
            kl_vals: List[float] = []
            early_kl: List[float] = []
            late_kl: List[float] = []
            json_drift_vals: List[float] = []
            json_top1_flips = 0
            json_top1_total = 0
            step_latencies_ms: List[float] = []

            per_agent_tv: List[List[float]] = [[] for _ in range(B)]
            per_agent_conf_flips: List[List[int]] = [[] for _ in range(B)]
            per_agent_conf_total: List[List[int]] = [[] for _ in range(B)]
            per_agent_ldd: List[List[float]] = [[] for _ in range(B)]
            per_agent_ldd_lt1_flips: List[List[int]] = [[] for _ in range(B)]
            per_agent_rho: List[List[float]] = [[] for _ in range(B)]
            per_turn_metrics: List[Dict[str, Any]] = []

            # 2. Execute 100 growing tool-calling turns
            for t_idx, chunk in enumerate(turn_chunks):
                captured_h_last[0] = None
                _sync(device)
                t0 = time.perf_counter()
                out_t = model(input_ids=chunk, past_key_values=cache, use_cache=True)
                _sync(device)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                step_latencies_ms.append(dt_ms)

                # Evaluate next-token logits & pre-lm_head hidden state at the last position of this turn: [B, V], [B, d]
                logits_last = out_t.logits[:, -1, :].float()
                h_last = captured_h_last[0].float() if captured_h_last[0] is not None else None
                if method == "bf16":
                    gold_turn_logits.append(logits_last.detach().cpu())
                    if h_last is not None:
                        gold_turn_h.append(h_last.detach().cpu())
                    if lm_head_weight is not None:
                        rho_t = compute_voronoi_margin_pruned(
                            lm_head_weight, logits_last, row_norms=lm_head_row_norms
                        )
                    else:
                        rho_t = torch.ones((B,), device=device, dtype=torch.float32)
                    gold_turn_rho.append(rho_t.detach().cpu())
                    top1_hits += B
                    top5_hits += B
                    total_preds += B
                    kl_vals.append(0.0)
                    if t_idx < max(1, T_turns // 5):
                        early_kl.append(0.0)
                    if t_idx >= T_turns - max(1, T_turns // 5):
                        late_kl.append(0.0)
                    top2_g = torch.topk(logits_last, k=min(2, logits_last.shape[-1]), dim=-1).values
                    margin_g = (
                        (top2_g[:, 0] - top2_g[:, 1])
                        if top2_g.shape[-1] >= 2
                        else torch.full((B,), float("inf"), device=device)
                    )
                    for b_i in range(B):
                        per_agent_tv[b_i].append(0.0)
                        per_agent_conf_flips[b_i].append(0)
                        per_agent_conf_total[b_i].append(1 if float(margin_g[b_i].item()) >= 1.0 else 0)
                        per_agent_ldd[b_i].append(0.0)
                        per_agent_ldd_lt1_flips[b_i].append(0)
                        per_agent_rho[b_i].append(float(rho_t[b_i].item()))
                    per_turn_metrics.append(
                        {
                            "turn": t_idx + 1,
                            "kl": 0.0,
                            "mean_tv": 0.0,
                            "cvar_10pct_tv": 0.0,
                            "cvar_1pct_tv": 0.0,
                            "step_nats": 0.0,
                            "confident_flip_rate": 0.0,
                            "geomean_ldd": 0.0,
                            "frac_ldd_lt_1": 1.0,
                        }
                    )
                else:
                    gold = gold_turn_logits[t_idx].to(device=device, dtype=torch.float32)
                    p_gold = F.softmax(gold, dim=-1)
                    log_p_gold = F.log_softmax(gold, dim=-1)
                    log_p_m = F.log_softmax(logits_last, dim=-1)
                    kl = float((p_gold * (log_p_gold - log_p_m)).sum(dim=-1).clamp_min(0.0).mean().item())
                    kl_vals.append(kl)
                    if t_idx < max(1, T_turns // 5):
                        early_kl.append(kl)
                    if t_idx >= T_turns - max(1, T_turns // 5):
                        late_kl.append(kl)

                    g_top1 = gold.argmax(dim=-1)
                    m_top1 = logits_last.argmax(dim=-1)
                    flips_b = (g_top1 != m_top1)
                    top1_hits += int((~flips_b).sum().item())
                    m_top5 = logits_last.topk(min(5, logits_last.shape[-1]), dim=-1).indices
                    top5_hits += int((m_top5 == g_top1.unsqueeze(-1)).any(dim=-1).sum().item())
                    total_preds += B

                    # Bounded TV, confident flips, and pre-lm_head LDD against exact Voronoi margin rho_t
                    tv_b = compute_tv(gold, logits_last)
                    top2_g = torch.topk(gold, k=min(2, gold.shape[-1]), dim=-1).values
                    margin_g = (
                        (top2_g[:, 0] - top2_g[:, 1])
                        if top2_g.shape[-1] >= 2
                        else torch.full((B,), float("inf"), device=device)
                    )
                    rho_t = gold_turn_rho[t_idx].to(device=device, dtype=torch.float32)
                    if h_last is not None and t_idx < len(gold_turn_h):
                        h_gold = gold_turn_h[t_idx].to(device=device, dtype=torch.float32)
                        ldd_b = compute_ldd(h_gold, h_last, rho_t)
                    else:
                        ldd_b = torch.zeros((B,), device=device, dtype=torch.float32)

                    turn_tvs: List[float] = []
                    turn_ldds: List[float] = []
                    turn_cf = 0
                    turn_ct = 0
                    for b_i in range(B):
                        tv_i = float(tv_b[b_i].item())
                        is_conf = float(margin_g[b_i].item()) >= 1.0
                        is_flip = bool(flips_b[b_i].item())
                        cf_i = 1 if (is_conf and is_flip) else 0
                        ct_i = 1 if is_conf else 0
                        ldd_i = float(ldd_b[b_i].item())
                        # Check exact invariant: LDD < 1 - 1e-5 => 0 greedy flips under exact lm_head
                        lt1_flip_i = 1 if (math.isfinite(ldd_i) and ldd_i < (1.0 - 1e-5) and is_flip) else 0
                        per_agent_tv[b_i].append(tv_i)
                        per_agent_conf_flips[b_i].append(cf_i)
                        per_agent_conf_total[b_i].append(ct_i)
                        per_agent_ldd[b_i].append(ldd_i)
                        per_agent_ldd_lt1_flips[b_i].append(lt1_flip_i)
                        per_agent_rho[b_i].append(float(rho_t[b_i].item()))
                        turn_tvs.append(tv_i)
                        turn_ldds.append(ldd_i)
                        turn_cf += cf_i
                        turn_ct += ct_i

                    per_turn_metrics.append(
                        {
                            "turn": t_idx + 1,
                            "kl": round(kl, 6),
                            "mean_tv": round(sum(turn_tvs) / max(1, len(turn_tvs)), 6),
                            "cvar_10pct_tv": round(compute_cvar(turn_tvs, 0.10), 6),
                            "cvar_1pct_tv": round(compute_cvar(turn_tvs, 0.01), 6),
                            "step_nats": round(compute_answer_nats(turn_tvs) / max(1, B), 6),
                            "confident_flip_rate": round(float(turn_cf) / float(turn_ct), 6) if turn_ct > 0 else 0.0,
                            "geomean_ldd": round(_geomean_ldd(turn_ldds), 6),
                            "frac_ldd_lt_1": round(
                                float(sum(1 for x in turn_ldds if math.isfinite(x) and x < 1.0))
                                / max(1, len(turn_ldds)),
                                4,
                            ),
                        }
                    )

                    # JSON structural token probability drift & argmax flip tracking
                    if json_id_tensor is not None and json_id_tensor.numel() > 0:
                        p_m = F.softmax(logits_last, dim=-1)
                        j_drift = float(
                            (p_gold.index_select(-1, json_id_tensor) - p_m.index_select(-1, json_id_tensor))
                            .abs()
                            .mean()
                            .item()
                        )
                        json_drift_vals.append(j_drift)
                        for b_i in range(B):
                            if int(g_top1[b_i].item()) in json_id_set:
                                json_top1_total += 1
                                if int(m_top1[b_i].item()) != int(g_top1[b_i].item()):
                                    json_top1_flips += 1

            # Measure single-token decode latency at final context length
            last_tok = turn_chunks[-1][:, -1:].contiguous()
            _sync(device)
            t0_dec = time.perf_counter()
            _ = model(input_ids=last_tok, past_key_values=cache, use_cache=True)
            _sync(device)
            decode_1tok_ms = (time.perf_counter() - t0_dec) * 1000.0

            kv_bytes = cache.total_kv_bytes()
            bf16_bytes = (
                results["methods"]["bf16"]["kv_bytes_actual"]
                if "bf16" in results["methods"]
                else kv_bytes
            )
            total_agent_toks = B * (final_ctx + 1)
            b_h_t_eff = (
                float(kv_bytes) / float(meta["num_layers"] * meta["num_kv_heads"] * total_agent_toks)
                if total_agent_toks > 0
                else 0.0
            )
            demote_stats = cache.demotion_summary() if method == "manifold_v4" else {}
            traj_quality = summarize_trajectory_quality(
                per_agent_tv,
                per_agent_conf_flips,
                per_agent_conf_total,
                per_agent_ldd,
                per_agent_ldd_lt1_flips,
                per_agent_rho,
            )

            # Optional direct Triton kernel decode micro-timing on GPU for manifold_v4
            triton_decode_us: Optional[float] = None
            if method == "manifold_v4" and device.type == "cuda":
                preset_v4 = get_manifold_preset("manifold_4b_s4d2b")
                Hk_t, Hq_t, D_t = meta["num_kv_heads"], meta["num_heads"], meta["head_dim"]
                if (D_t & (D_t - 1)) == 0 and D_t >= 64:
                    P_t = ANCHOR_PAGE_SIZE
                    n_pg = (final_ctx + P_t - 1) // P_t
                    ss_t = anchor_page_slot_size(D_t, preset_v4, page_size=P_t)
                    kv_t = torch.zeros((B * n_pg + 2, P_t, Hk_t, ss_t), device=device, dtype=torch.uint8)
                    dc_t = torch.zeros((B * n_pg + 2, Hk_t, 2, D_t), device=device, dtype=torch.float16)
                    bt_t = torch.arange(B * n_pg, device=device, dtype=torch.int32).view(B, n_pg)
                    sl_t = torch.full((B,), final_ctx, device=device, dtype=torch.int32)
                    q_t = torch.randn((B, Hq_t, D_t), device=device, dtype=dtype)
                    R_t = build_rht_matrix(D_t, device)
                    # Warmup
                    for _ in range(3):
                        manifold_paged_decode_attention(
                            q_t, kv_t, bt_t, sl_t, R_t, preset_v4, 1.0 / math.sqrt(D_t),
                            anchor_dc_slab=dc_t,
                        )
                    _sync(device)
                    t_k0 = time.perf_counter()
                    n_it = 10
                    for _ in range(n_it):
                        manifold_paged_decode_attention(
                            q_t, kv_t, bt_t, sl_t, R_t, preset_v4, 1.0 / math.sqrt(D_t),
                            anchor_dc_slab=dc_t,
                        )
                    _sync(device)
                    triton_decode_us = ((time.perf_counter() - t_k0) / n_it) * 1e6

            results["methods"][method] = {
                "kv_bytes_actual": kv_bytes,
                "effective_bytes_per_head_per_token": round(b_h_t_eff, 3),
                "compression_vs_bf16": round(float(bf16_bytes) / max(1.0, float(kv_bytes)), 3),
                "apc_prefix_hit_rate": round(cache.apc_hit_rate(), 4) if method == "manifold_v4" else 0.0,
                "top1_match_t1_t100": round(float(top1_hits) / max(1, total_preds), 4),
                "top5_match_t1_t100": round(float(top5_hits) / max(1, total_preds), 4),
                "mean_kl": round(sum(kl_vals) / max(1, len(kl_vals)), 6),
                "early_kl": round(sum(early_kl) / max(1, len(early_kl)), 6),
                "late_kl": round(sum(late_kl) / max(1, len(late_kl)), 6),
                "max_kl": round(max(kl_vals) if kl_vals else 0.0, 6),
                "json_token_l1_drift": round(
                    sum(json_drift_vals) / max(1, len(json_drift_vals)), 6
                )
                if json_drift_vals
                else 0.0,
                "json_top1_flips": json_top1_flips,
                "json_top1_total": json_top1_total,
                "mean_turn_ms": round(sum(step_latencies_ms) / max(1, len(step_latencies_ms)), 3),
                "decode_1tok_ms": round(decode_1tok_ms, 3),
                "triton_paged_decode_us": round(triton_decode_us, 2) if triton_decode_us is not None else None,
                "dual_band_active_layers": len(cache._dual_band_active_layers) if method == "manifold_v4" else 0,
                "dual_band_sources": dict(cache._dual_band_sources) if method == "manifold_v4" else {},
                **traj_quality,
                "per_turn": per_turn_metrics,
                **demote_stats,
            }
            del cache
            if device.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    print(
        f"ManifoldKV v4 100-Turn Parallel Agent Benchmark | model={meta['model_name']} | "
        f"B={B} turns={T_turns} ctx={final_ctx} device={device}"
    )
    for m_name, m_res in results["methods"].items():
        extra = ""
        if m_name == "manifold_v4":
            extra = (
                f" | APC_hit={m_res['apc_prefix_hit_rate']*100:.1f}%"
                f" | DualBand_layers={m_res['dual_band_active_layers']}/{meta['num_layers']}"
                f" | demote(K4V2={m_res.get('demotions_k4v2', 0)}, K2V2={m_res.get('demotions_k2v2', 0)})"
                f" | preemptions_avoided={m_res.get('preemptions_avoided', 0)}"
            )
            if m_res["triton_paged_decode_us"] is not None:
                extra += f" | triton_dec={m_res['triton_paged_decode_us']:.1f}us"
        bstd = m_res.get("bootstrap_std", {})
        print(
            f"  {m_name:12s} | kv={m_res['kv_bytes_actual']/1e6:7.3f} MB ({m_res['compression_vs_bf16']:5.2f}x) "
            f"| top1={m_res['top1_match_t1_t100']*100:5.1f}% top5={m_res['top5_match_t1_t100']*100:5.1f}% "
            f"| KL(mean={m_res['mean_kl']:.5f}, late={m_res['late_kl']:.5f}) "
            f"| TV(mean={m_res['mean_tv']:.5f}+/-{bstd.get('mean_tv', 0.0):.5f}, "
            f"cvar10%={m_res['cvar_10pct_tv']:.5f}, cvar1%={m_res['cvar_1pct_tv']:.5f}) "
            f"| nats={m_res['answer_nats']:.4f}+/-{bstd.get('answer_nats', 0.0):.4f} "
            f"surv={m_res['survival_prob']:.4f} "
            f"| cflip={m_res['confident_flip_rate']*100:.2f}% "
            f"| LDD={m_res['geomean_ldd']:.4f}+/-{bstd.get('geomean_ldd', 0.0):.4f} "
            f"(lt1={m_res['frac_ldd_lt_1']*100:.1f}%, lt1_flips={m_res['ldd_lt_1_flips']}) "
            f"| json_drift={m_res['json_token_l1_drift']:.6f} | dec1={m_res['decode_1tok_ms']:.2f}ms{extra}"
        )

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved JSON receipts to {out_p}")
    return results


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Real-checkpoint 100-turn parallel-agent ManifoldKV v4 benchmark."
    )
    p.add_argument("--model", default=None, help="HF model path or repo id (auto-discovered if omitted)")
    p.add_argument("--max-model-gb", type=float, default=3.5, help="Max checkpoint size (GB) for auto-discovery")
    p.add_argument("--synthetic-tiny", action="store_true", help="Run on tiny synthetic Qwen2ForCausalLM")
    p.add_argument("--dry-run", action="store_true", help="Print resolved config/model and exit")
    p.add_argument("-B", "--batch-size", type=int, default=4, help="Parallel agents sharing system prefix")
    p.add_argument("--num-turns", type=int, default=100, help="Number of growing tool-calling turns")
    p.add_argument("--prefix-tokens", type=int, default=128, help="Shared system/repo prefix length (mult of 16)")
    p.add_argument("--turn-tokens", type=int, default=16, help="Tokens appended per agent per turn")
    p.add_argument("--device", default="auto", choices=("auto", "cuda", "xpu", "cpu"))
    p.add_argument("--dtype", default="bf16", choices=("bf16", "fp16"))
    p.add_argument("--kv-budget-pages-per-layer", type=int, default=0, help="Override KV page budget for auto-demotion")
    p.add_argument("--methods", default="bf16,fp8,kivi2b,manifold_v4")
    p.add_argument("--out-json", default=None, help="Optional output path for JSON benchmark receipts")
    return p.parse_args(list(argv) if argv is not None else None)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    run_benchmark(args)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
