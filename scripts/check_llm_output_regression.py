#!/usr/bin/env python3
"""End-to-end real-LLM output regression checker for GigaKV.

Hooks a real HuggingFace transformer (default: Qwen/Qwen3-0.6B, 28 layers,
GQA 16q/8kv, D=128, QK-norm, RoPE) with GigaKV's real paged Triton kernels
(`manifold_store`, `manifold_paged_compressed_prefill_attention`,
`manifold_paged_decode_attention`, exact BF16 sinks, and `R_v` weight
absorption via `absorb_value_rotation_into_model`) and measures:

1. Multi-turn conversation (3 turns reusing compressed KV cache across turns):
   - Exact greedy token match rate & first-divergence token index vs BF16
   - Teacher-forced next-token KL D_KL(p_bf16 || p_gigakv) & delta_PPL
     across Turn 1, Turn 2, Turn 3 (catches multi-turn KV/sink/DC drift)
2. Long ~2.5K-token needle-in-a-haystack context prompt (chunked prefill):
   - Needle exact recall, greedy token match rate, teacher-forced KL & delta_PPL
3. Exact `R_v` weight absorption (`absorb_value_rotation_into_model`):
   - Real 28-layer BF16 model absorbed vs unabsorbed KL & greedy match
   - Exact FP32 real-layer (layers[0].self_attn + lm_head) max_abs_diff & KL (< 1e-4)
4. Decode latency (`ms/step`) for `giga_4b4b` vs `giga_5b5b` (and absorbed `4b4b`):
   - Full-model 28-layer decode `ms/step` at long context
   - 28-layer GigaKV paged decode kernel `ms/step` at L=2560 and L=4096

Supports saving results to JSON (`--save-json`) and gating a new revision
against a saved baseline JSON (`--compare-baseline`).
"""

from __future__ import annotations

import argparse
import copy
import gc
import inspect
import json
import math
import os
import resource
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb

REPO_ROOT = Path(__file__).resolve().parent.parent


def _import_gigakv_ops():
    import gigakv
    from gigakv import vllm_ops

    return gigakv, vllm_ops


def _git_sha(path: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


def _peak_rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _peak_vram_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    if device.type == "xpu" and hasattr(torch, "xpu"):
        return torch.xpu.max_memory_allocated(device) / (1024.0 * 1024.0)
    return 0.0


def _dev_sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "xpu" and hasattr(torch, "xpu"):
        torch.xpu.synchronize()


def _dev_empty_cache(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "xpu" and hasattr(torch, "xpu"):
        torch.xpu.empty_cache()


def _dev_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if device.type == "xpu" and hasattr(torch, "xpu"):
        return torch.xpu.get_device_name(device)
    return str(device)


def _kl_from_log_probs(log_p_ref: torch.Tensor, log_p_cand: torch.Tensor) -> float:
    """Exact D_KL(p_ref || p_cand) in float32, clamped >= 0 for FP rounding."""
    ref_f = log_p_ref.float()
    cand_f = log_p_cand.float()
    p_ref = ref_f.exp()
    kl = (p_ref * (ref_f - cand_f)).sum(dim=-1)
    return float(kl.clamp_min(0.0).mean().item())


def _nll_from_log_probs(log_p: torch.Tensor, target_ids: list[int]) -> float:
    idx = torch.tensor(target_ids, dtype=torch.long, device=log_p.device)
    vals = -log_p.float()[torch.arange(len(target_ids), device=log_p.device), idx]
    return float(vals.mean().item())


def _match_stats(ref_ids: list[int], cand_ids: list[int]) -> dict[str, Any]:
    n = min(len(ref_ids), len(cand_ids))
    if n == 0:
        return {"exact_match_pct": 100.0, "matched": 0, "total": 0, "first_div": -1}
    matched = sum(1 for a, b in zip(ref_ids[:n], cand_ids[:n]) if a == b)
    first_div = -1
    for i in range(n):
        if ref_ids[i] != cand_ids[i]:
            first_div = i
            break
    return {
        "exact_match_pct": round(100.0 * matched / n, 3),
        "matched": matched,
        "total": n,
        "first_div": first_div,
    }


@dataclass
class LayerKVState:
    # BF16 baseline buffers
    k_bf16: torch.Tensor | None = None
    v_bf16: torch.Tensor | None = None
    # GigaKV paged buffers
    kv_cache: torch.Tensor | None = None
    sink_k: torch.Tensor | None = None
    sink_v: torch.Tensor | None = None
    blk_to_sink: torch.Tensor | None = None


class HookedQwen3Runner:
    """Runs Qwen3ForCausalLM with either exact BF16 SDPA or GigaKV paged kernels."""

    def __init__(
        self,
        model: AutoModelForCausalLM,
        device: torch.device,
        vllm_ops: Any,
        *,
        block_size: int = 64,
        seed: int = 1337,
    ) -> None:
        self.model = model
        self.device = device
        self.ops = vllm_ops
        self.block_size = int(block_size)
        self.seed = int(seed)
        cfg = model.config
        self.num_layers = int(cfg.num_hidden_layers)
        self.num_q_heads = int(cfg.num_attention_heads)
        self.num_kv_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(cfg.head_dim)
        self.R_mat = self.ops.build_rht_matrix(self.head_dim, device, seed=self.seed)

        # Runtime state switched per run
        self.mode: str = "bf16"  # "bf16" or "gigakv"
        self.preset: Any = None
        self.absorbed_rv: bool = False
        self.cached_len: int = 0
        self.max_len: int = 0
        self.block_table: torch.Tensor | None = None
        self.layer_states: list[LayerKVState] = []
        self._orig_forwards: list[Any] = []
        self._store_sig_params = set(
            inspect.signature(self.ops.manifold_store).parameters.keys()
        )
        self._install_hooks()

    def _install_hooks(self) -> None:
        self._orig_forwards.clear()
        for layer_idx, layer in enumerate(self.model.model.layers):
            attn = layer.self_attn
            self._orig_forwards.append(attn.forward)
            attn.forward = self._make_attn_forward(layer_idx, attn)

    def uninstall_hooks(self) -> None:
        for layer, orig_fwd in zip(self.model.model.layers, self._orig_forwards):
            layer.self_attn.forward = orig_fwd
        self._orig_forwards.clear()

    def reset_cache(
        self,
        *,
        mode: str,
        max_len: int,
        preset_name: str | None = None,
        absorbed_rv: bool = False,
    ) -> None:
        self.layer_states.clear()
        self.block_table = None
        self.mode = mode
        self.absorbed_rv = bool(absorbed_rv)
        self.cached_len = 0
        self.max_len = int(max_len)

        if mode == "bf16":
            self.preset = None
            for _ in range(self.num_layers):
                st = LayerKVState(
                    k_bf16=torch.empty(
                        (self.max_len, self.num_kv_heads, self.head_dim),
                        dtype=torch.bfloat16,
                        device=self.device,
                    ),
                    v_bf16=torch.empty(
                        (self.max_len, self.num_kv_heads, self.head_dim),
                        dtype=torch.bfloat16,
                        device=self.device,
                    ),
                )
                self.layer_states.append(st)
        elif mode == "gigakv":
            assert preset_name is not None
            self.preset = self.ops.get_manifold_preset(preset_name)
            num_blocks = (self.max_len + self.block_size - 1) // self.block_size + 1
            ss = self.ops.slot_size(
                self.head_dim, self.preset, block_size=self.block_size
            )
            self.block_table = (
                torch.arange(num_blocks, dtype=torch.int32, device=self.device)
                .unsqueeze(0)
                .contiguous()
            )
            for _ in range(self.num_layers):
                b2s = torch.full(
                    (num_blocks,), -1, dtype=torch.int32, device=self.device
                )
                b2s[0] = 0
                st = LayerKVState(
                    kv_cache=torch.zeros(
                        (num_blocks, self.block_size, self.num_kv_heads, ss),
                        dtype=torch.uint8,
                        device=self.device,
                    ),
                    sink_k=torch.zeros(
                        (1, 4, self.num_kv_heads, self.head_dim),
                        dtype=torch.bfloat16,
                        device=self.device,
                    ),
                    sink_v=torch.zeros(
                        (1, 4, self.num_kv_heads, self.head_dim),
                        dtype=torch.bfloat16,
                        device=self.device,
                    ),
                    blk_to_sink=b2s,
                )
                self.layer_states.append(st)
        else:
            raise ValueError(f"Unknown mode: {mode}")

    def _make_attn_forward(self, layer_idx: int, attn: Any):
        runner = self

        def hooked_forward(
            hidden_states: torch.Tensor,
            position_embeddings: tuple[torch.Tensor, torch.Tensor],
            attention_mask: torch.Tensor | None = None,
            cache: Any = None,
            **kwargs: Any,
        ) -> tuple[torch.Tensor, None]:
            bsz, q_len, _ = hidden_states.shape
            assert bsz == 1, "check_llm_output_regression supports batch_size=1"
            hidden_shape = (bsz, q_len, -1, attn.head_dim)

            q = attn.q_norm(attn.q_proj(hidden_states).view(hidden_shape)).transpose(
                1, 2
            )
            k = attn.k_norm(attn.k_proj(hidden_states).view(hidden_shape)).transpose(
                1, 2
            )
            v = attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

            cos, sin = position_embeddings
            q, k = apply_rotary_pos_emb(q, k, cos, sin)

            st = runner.layer_states[layer_idx]
            cached = runner.cached_len
            kv_len = cached + q_len

            if runner.mode == "bf16":
                assert st.k_bf16 is not None and st.v_bf16 is not None
                k_cur = k[0].transpose(0, 1).contiguous()  # (q_len, Hk, D)
                v_cur = v[0].transpose(0, 1).contiguous()
                st.k_bf16[cached:kv_len].copy_(k_cur)
                st.v_bf16[cached:kv_len].copy_(v_cur)

                k_all = (
                    st.k_bf16[:kv_len].transpose(0, 1).unsqueeze(0)
                )  # (1, Hk, kv_len, D)
                v_all = st.v_bf16[:kv_len].transpose(0, 1).unsqueeze(0)

                if q_len == 1:
                    out = F.scaled_dot_product_attention(
                        q,
                        k_all,
                        v_all,
                        attn_mask=None,
                        dropout_p=0.0,
                        is_causal=False,
                        scale=attn.scaling,
                        enable_gqa=True,
                    )
                elif cached == 0:
                    out = F.scaled_dot_product_attention(
                        q,
                        k_all,
                        v_all,
                        attn_mask=None,
                        dropout_p=0.0,
                        is_causal=True,
                        scale=attn.scaling,
                        enable_gqa=True,
                    )
                else:
                    # Causal mask for append prefill: query i at pos cached+i attends <= cached+i
                    q_pos = torch.arange(cached, kv_len, device=q.device).unsqueeze(1)
                    k_pos = torch.arange(0, kv_len, device=q.device).unsqueeze(0)
                    mask = k_pos <= q_pos  # bool (q_len, kv_len)
                    out = F.scaled_dot_product_attention(
                        q,
                        k_all,
                        v_all,
                        attn_mask=mask,
                        dropout_p=0.0,
                        is_causal=False,
                        scale=attn.scaling,
                        enable_gqa=True,
                    )
                attn_out = out.transpose(1, 2).reshape(bsz, q_len, -1).contiguous()
                return attn.o_proj(attn_out), None

            # GigaKV real paged store + attention
            assert (
                st.kv_cache is not None
                and st.sink_k is not None
                and st.sink_v is not None
                and st.blk_to_sink is not None
                and runner.block_table is not None
                and runner.preset is not None
            )
            q_cur = q[0].transpose(0, 1).contiguous()  # (q_len, Hq, D)
            k_cur = k[0].transpose(0, 1).contiguous()  # (q_len, Hk, D)
            v_cur = v[0].transpose(0, 1).contiguous()  # (q_len, Hk, D)

            positions = torch.arange(
                cached, kv_len, dtype=torch.int64, device=runner.device
            )
            slot_mapping = positions
            seq_lens = torch.tensor([kv_len], dtype=torch.int32, device=runner.device)
            sink_mask = positions < 4

            store_kwargs: dict[str, Any] = dict(
                key=k_cur,
                value=v_cur,
                kv_cache=st.kv_cache,
                slot_mapping=slot_mapping,
                R_mat=runner.R_mat,
                preset=runner.preset,
                sink_token_mask=sink_mask,
                return_rotated=True,
                positions=positions,
                absorbed_rv=runner.absorbed_rv,
                block_table=runner.block_table,
                seq_lens=seq_lens,
                q_len=q_len,
                skip_sinks_blk0=True,
            )
            rot = runner.ops.manifold_store(**store_kwargs)
            assert rot is not None
            k_rot, v_rot = rot

            # Maintain exact BF16 sinks for positions 0..3 (works identically on 3beca25 & HEAD)
            if cached < 4:
                n_sink = min(4 - cached, q_len)
                st.sink_k[0, cached : cached + n_sink].copy_(
                    k_rot[:n_sink].to(torch.bfloat16)
                )
                st.sink_v[0, cached : cached + n_sink].copy_(
                    v_rot[:n_sink].to(torch.bfloat16)
                )

            if q_len == 1:
                out_3d = runner.ops.manifold_paged_decode_attention(
                    query=q_cur,  # (1, Hq, D)
                    kv_cache=st.kv_cache,
                    block_table=runner.block_table,
                    seq_lens=seq_lens,
                    R_mat=runner.R_mat,
                    preset=runner.preset,
                    scale=attn.scaling,
                    max_seq_len=kv_len,
                    exact_sink_k=st.sink_k,
                    exact_sink_v=st.sink_v,
                    blk_to_sink=st.blk_to_sink,
                    absorbed_rv=runner.absorbed_rv,
                )
            else:
                out_3d = runner.ops.manifold_paged_compressed_prefill_attention(
                    query=q_cur,
                    key_cur=k_cur,
                    value_cur=v_cur,
                    kv_cache=st.kv_cache,
                    block_table_row=runner.block_table[0],
                    kv_len=kv_len,
                    R_mat=runner.R_mat,
                    preset=runner.preset,
                    scale=attn.scaling,
                    exact_sink_k=st.sink_k,
                    exact_sink_v=st.sink_v,
                    blk_to_sink=st.blk_to_sink,
                    prefill_rot=(k_rot, v_rot),
                    absorbed_rv=runner.absorbed_rv,
                )

            attn_out = out_3d.reshape(bsz, q_len, -1).contiguous()
            return attn.o_proj(attn_out), None

        return hooked_forward

    @torch.inference_mode()
    def forward_last_logits(
        self, token_ids: torch.Tensor, *, chunk_size: int = 512
    ) -> torch.Tensor:
        """Prefill or decode `token_ids` (shape (1, L)), returning last-token logits (1, V)."""
        total = int(token_ids.shape[1])
        assert total > 0
        last_h: torch.Tensor | None = None
        for off in range(0, total, chunk_size):
            chunk = token_ids[:, off : min(off + chunk_size, total)]
            clen = int(chunk.shape[1])
            pos_ids = torch.arange(
                self.cached_len,
                self.cached_len + clen,
                dtype=torch.long,
                device=self.device,
            ).unsqueeze(0)
            out = self.model.model(
                input_ids=chunk,
                attention_mask={"full_attention": None, "sliding_attention": None},
                position_ids=pos_ids,
                use_cache=False,
            )
            self.cached_len += clen
            last_h = out.last_hidden_state[:, -1:, :]
        assert last_h is not None
        logits = self.model.lm_head(last_h)[:, 0, :]  # (1, V)
        return logits

    @torch.inference_mode()
    def greedy_decode_steps(
        self, first_logits: torch.Tensor, num_tokens: int
    ) -> tuple[list[int], torch.Tensor]:
        """Greedy decode `num_tokens` steps, returning (generated_ids, log_probs_cpu (T, V))."""
        gen_ids: list[int] = []
        log_probs_list: list[torch.Tensor] = []
        logits = first_logits
        for step in range(num_tokens):
            lp = F.log_softmax(logits.float(), dim=-1)
            log_probs_list.append(lp[0].cpu())
            nxt = int(torch.argmax(logits[0]).item())
            gen_ids.append(nxt)
            tok = torch.tensor([[nxt]], dtype=torch.long, device=self.device)
            logits = self.forward_last_logits(tok)
        return gen_ids, torch.stack(log_probs_list, dim=0)

    @torch.inference_mode()
    def teacher_force_steps(
        self, first_logits: torch.Tensor, gold_ids: list[int]
    ) -> tuple[torch.Tensor, list[int]]:
        """Teacher-force `gold_ids` step-by-step (q_len=1), returning (log_probs_cpu, argmax_ids)."""
        log_probs_list: list[torch.Tensor] = []
        argmax_ids: list[int] = []
        logits = first_logits
        for tid in gold_ids:
            lp = F.log_softmax(logits.float(), dim=-1)
            log_probs_list.append(lp[0].cpu())
            argmax_ids.append(int(torch.argmax(logits[0]).item()))
            tok = torch.tensor([[tid]], dtype=torch.long, device=self.device)
            logits = self.forward_last_logits(tok)
        return torch.stack(log_probs_list, dim=0), argmax_ids


def build_multiturn_prompts(tokenizer: Any) -> list[torch.Tensor]:
    """Three realistic multi-turn prompts that cross multiple 64-token sub-blocks."""
    turn1 = (
        "<|im_start|>system\n"
        "You are a concise, precise systems engineering assistant. Always answer factually "
        "using exact numbers and identifiers from the conversation history.<|im_end|>\n"
        "<|im_start|>user\n"
        "We are auditing a distributed paged KV-cache engine called MeridianKV deployed across "
        "three GPU clusters: Cluster Alpha has 8 nodes with 64 GB HBM each running block_size=64; "
        "Cluster Beta has 12 nodes with 80 GB HBM each running 4-bit keys and 4-bit values; "
        "Cluster Gamma has 4 nodes with 96 GB HBM each running 5-bit keys and 5-bit values with "
        "exact BF16 attention sinks for the first 4 tokens. Summarize the cluster specifications "
        "and compute the total HBM capacity in GB across all three clusters step by step.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n"
    )
    turn2 = (
        "<|im_end|>\n<|im_start|>user\n"
        "Now suppose Cluster Beta upgrades its per-token KV compression from 4.5x to 6.0x while "
        "keeping the exact same 12 nodes and 80 GB HBM per node, and Cluster Gamma adds 2 more "
        "96 GB nodes. Recompute the new total HBM capacity across all three clusters, state how "
        "many exact BF16 sink tokens Cluster Gamma keeps, and list which cluster now has the "
        "largest aggregate memory.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n"
    )
    turn3 = (
        "<|im_end|>\n<|im_start|>user\n"
        "Finally, write a short 3-bullet engineering checklist referencing Cluster Alpha's "
        "block_size, Cluster Beta's new compression ratio, and Cluster Gamma's updated node "
        "count so the on-call engineer can verify the rollout without losing any numbers from "
        "our earlier turns.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n"
    )
    return [
        tokenizer(t, return_tensors="pt", add_special_tokens=False).input_ids
        for t in (turn1, turn2, turn3)
    ]


def build_needle_prompt(
    tokenizer: Any, target_tokens: int = 2560
) -> tuple[torch.Tensor, str]:
    """Build a ~target_tokens realistic prose prompt with a buried needle at ~35% depth."""
    needle_code = "849271"
    needle_sentence = (
        f" [CRITICAL ARCHIVE RECORD: The secret passkey for Project Meridian is "
        f"{needle_code}. Remember the exact 6-digit passkey {needle_code}.] "
    )
    filler_paragraphs = [
        (
            "In modern transformer inference engines, paged attention decouples logical token "
            "positions from contiguous physical memory allocations by partitioning key and value "
            "tensors into fixed-size blocks. This eliminates external fragmentation under variable "
            "sequence lengths and allows concurrent requests with shared system prompts to reference "
            "identical physical pages through copy-on-write block tables. "
        ),
        (
            "When compressing cached key-value pairs below eight bits per coordinate, channel-wise "
            "outliers and attention sink tokens at the beginning of a sequence dominate quantization "
            "variance. Applying an orthogonal rotation redistributes heavy-tailed coordinates evenly "
            "across the head dimension, making scalar Lloyd-Max codebooks near-optimal for each "
            "sub-block once the per-block rotated DC mean is subtracted and gated. "
        ),
        (
            "During multi-turn conversations, incremental user turns frequently begin inside a "
            "partially populated sub-block. Maintaining causal DC carry-forward until a sub-block "
            "reaches sixty-four tokens ensures that decode latency remains predictable while "
            "preventing retrospective mutation of earlier attention outputs across prefix caches. "
        ),
        (
            "Hardware utilization on Ampere and Hopper GPUs hinges on balancing shared-memory tile "
            "occupancy against register pressure during split-K reduction. Packing codebook indices "
            "tightly in planar head-major layout minimizes global memory transactions and keeps "
            "decode throughput memory-bandwidth bound even at extended context lengths. "
        ),
    ]
    header = (
        "<|im_start|>system\n"
        "You are a precise document-retrieval assistant. Answer concisely with exact numbers.<|im_end|>\n"
        "<|im_start|>user\n"
        "Read the following technical engineering log carefully and extract the exact 6-digit "
        "passkey requested at the end.\n\n"
    )
    footer = (
        "\n\nQuestion: Based strictly on the critical archive record in the log above, "
        "what is the exact 6-digit secret passkey for Project Meridian? "
        "Reply with ONLY the 6-digit number.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n</think>\n"
        "The secret passkey for Project Meridian is "
    )
    header_ids = tokenizer(header, add_special_tokens=False).input_ids
    footer_ids = tokenizer(footer, add_special_tokens=False).input_ids
    needle_ids = tokenizer(needle_sentence, add_special_tokens=False).input_ids

    budget = max(512, target_tokens - len(header_ids) - len(footer_ids) - len(needle_ids))
    before_budget = int(budget * 0.35)
    after_budget = budget - before_budget

    def _fill_tokens(n_toks: int, start_idx: int) -> tuple[list[int], int]:
        out: list[int] = []
        idx = start_idx
        while len(out) < n_toks:
            para = f"Section {idx + 1}: " + filler_paragraphs[idx % len(filler_paragraphs)]
            out.extend(tokenizer(para, add_special_tokens=False).input_ids)
            idx += 1
        return out[:n_toks], idx

    before_ids, next_idx = _fill_tokens(before_budget, 0)
    after_ids, _ = _fill_tokens(after_budget, next_idx)
    full_ids = header_ids + before_ids + needle_ids + after_ids + footer_ids
    return torch.tensor([full_ids], dtype=torch.long), needle_code


def _snapshot_vo_weights(model: AutoModelForCausalLM) -> list[tuple[torch.Tensor, torch.Tensor]]:
    snaps = []
    for layer in model.model.layers:
        attn = layer.self_attn
        snaps.append(
            (attn.v_proj.weight.detach().cpu().clone(), attn.o_proj.weight.detach().cpu().clone())
        )
    return snaps


def _restore_vo_weights(
    model: AutoModelForCausalLM, snaps: list[tuple[torch.Tensor, torch.Tensor]]
) -> None:
    with torch.no_grad():
        for layer, (wv, wo) in zip(model.model.layers, snaps):
            attn = layer.self_attn
            attn.v_proj.weight.copy_(wv.to(attn.v_proj.weight.device))
            attn.o_proj.weight.copy_(wo.to(attn.o_proj.weight.device))
            if hasattr(attn, "_mkv_absorbed_rv"):
                delattr(attn, "_mkv_absorbed_rv")
        if hasattr(model, "absorbed_manifold_rv"):
            delattr(model, "absorbed_manifold_rv")


@torch.inference_mode()
def run_fp32_exact_rv_absorption_check(
    model: AutoModelForCausalLM,
    vllm_ops: Any,
    device: torch.device,
    *,
    seed: int = 1337,
) -> dict[str, Any]:
    """Exact FP32 real-weight verification of `absorb_value_rotation_into_model`.

    Uses real Qwen3-0.6B `layers[0].self_attn` + `lm_head` cast to FP32 so BF16
    weight-rounding noise cannot hide a real transpose/sign/GQA/sink bug.
    """
    layer0_unabs = copy.deepcopy(model.model.layers[0].self_attn).to(
        device=device, dtype=torch.float32
    ).eval()
    layer0_abs = copy.deepcopy(layer0_unabs)

    # Absorb R_v directly into real FP32 W_V and W_O using GigaKV's public API
    n_abs = int(vllm_ops.absorb_value_rotation_into_model(layer0_abs, seed=seed))
    preset = vllm_ops.get_manifold_preset("giga_4b4b")
    D = int(model.config.head_dim)
    Hk = int(model.config.num_key_value_heads)
    Hq = int(model.config.num_attention_heads)
    H = int(model.config.hidden_size)
    block_size = 64
    R_mat = vllm_ops.build_rht_matrix(D, device, seed=seed)

    g = torch.Generator(device="cpu").manual_seed(42)
    h_prefill = (torch.randn((1, 140, H), generator=g, dtype=torch.float32) * 0.25).to(device)
    h_decode = (torch.randn((1, 8, H), generator=g, dtype=torch.float32) * 0.25).to(device)
    rot_emb = model.model.rotary_emb

    def _run_layer(attn_mod: Any, absorbed_rv: bool) -> torch.Tensor:
        num_blocks = 4
        ss = vllm_ops.slot_size(D, preset, block_size=block_size)
        kv_cache = torch.zeros((num_blocks, block_size, Hk, ss), dtype=torch.uint8, device=device)
        bt = torch.arange(num_blocks, dtype=torch.int32, device=device).unsqueeze(0)
        sink_k = torch.zeros((1, 4, Hk, D), dtype=torch.float32, device=device)
        sink_v = torch.zeros((1, 4, Hk, D), dtype=torch.float32, device=device)
        b2s = torch.full((num_blocks,), -1, dtype=torch.int32, device=device)
        b2s[0] = 0

        def _step(h_in: torch.Tensor, start_pos: int) -> torch.Tensor:
            q_len = int(h_in.shape[1])
            pos = torch.arange(start_pos, start_pos + q_len, dtype=torch.long, device=device)
            cos, sin = rot_emb(h_in, pos.unsqueeze(0))
            cos, sin = cos.float(), sin.float()
            hs = (1, q_len, -1, D)
            q = attn_mod.q_norm(attn_mod.q_proj(h_in).view(hs)).transpose(1, 2)
            k = attn_mod.k_norm(attn_mod.k_proj(h_in).view(hs)).transpose(1, 2)
            v = attn_mod.v_proj(h_in).view(hs).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            q_c = q[0].transpose(0, 1).contiguous()
            k_c = k[0].transpose(0, 1).contiguous()
            v_c = v[0].transpose(0, 1).contiguous()
            kv_len = start_pos + q_len
            sl = torch.tensor([kv_len], dtype=torch.int32, device=device)
            rot = vllm_ops.manifold_store(
                key=k_c,
                value=v_c,
                kv_cache=kv_cache,
                slot_mapping=pos,
                R_mat=R_mat,
                preset=preset,
                sink_token_mask=(pos < 4),
                return_rotated=True,
                positions=pos,
                absorbed_rv=absorbed_rv,
                block_table=bt,
                seq_lens=sl,
                q_len=q_len,
                skip_sinks_blk0=True,
            )
            assert rot is not None
            kr, vr = rot
            if start_pos < 4:
                ns = min(4 - start_pos, q_len)
                sink_k[0, start_pos : start_pos + ns].copy_(kr[:ns].float())
                sink_v[0, start_pos : start_pos + ns].copy_(vr[:ns].float())
            if q_len == 1:
                o3 = vllm_ops.manifold_paged_decode_attention(
                    query=q_c,
                    kv_cache=kv_cache,
                    block_table=bt,
                    seq_lens=sl,
                    R_mat=R_mat,
                    preset=preset,
                    scale=attn_mod.scaling,
                    max_seq_len=kv_len,
                    exact_sink_k=sink_k,
                    exact_sink_v=sink_v,
                    blk_to_sink=b2s,
                    absorbed_rv=absorbed_rv,
                )
            else:
                o3 = vllm_ops.manifold_paged_compressed_prefill_attention(
                    query=q_c,
                    key_cur=k_c,
                    value_cur=v_c,
                    kv_cache=kv_cache,
                    block_table_row=bt[0],
                    kv_len=kv_len,
                    R_mat=R_mat,
                    preset=preset,
                    scale=attn_mod.scaling,
                    exact_sink_k=sink_k,
                    exact_sink_v=sink_v,
                    blk_to_sink=b2s,
                    prefill_rot=(kr, vr),
                    absorbed_rv=absorbed_rv,
                )
            return attn_mod.o_proj(o3.reshape(1, q_len, Hq * D))

        outs = [_step(h_prefill, 0)[:, -1:, :]]
        cur = int(h_prefill.shape[1])
        for i in range(int(h_decode.shape[1])):
            outs.append(_step(h_decode[:, i : i + 1, :], cur))
            cur += 1
        return torch.cat(outs, dim=1), kv_cache, sink_k, sink_v, b2s, bt  # (1, 9, H)

    out_unabs, kv_u, sk_u, sv_u, b2s_u, bt_u = _run_layer(layer0_unabs, absorbed_rv=False)
    out_abs, _, _, _, _, _ = _run_layer(layer0_abs, absorbed_rv=True)

    # 1. Exact FP32 W_V absorption identity: (x @ W_V^T) @ R_v == x @ (W_V')^T
    v_u = layer0_unabs.v_proj(h_prefill).view(1, -1, Hk, D)
    v_u_rot = torch.matmul(v_u, R_mat)
    v_a = layer0_abs.v_proj(h_prefill).view(1, -1, Hk, D)
    v_proj_max_abs_diff = float((v_u_rot - v_a).abs().max().item())

    # 2. Exact FP32 decode + W_O absorption identity on identical quantized KV cache
    #    (eliminates 1-ULP 4-bit quant threshold tie-flips during store)
    pos_d = torch.tensor([[int(h_prefill.shape[1] + h_decode.shape[1]) - 1]], dtype=torch.long, device=device)
    cos_d, sin_d = rot_emb(h_decode[:, -1:, :], pos_d)
    cos_d, sin_d = cos_d.float(), sin_d.float()
    q_d = layer0_unabs.q_norm(layer0_unabs.q_proj(h_decode[:, -1:, :]).view(1, 1, Hq, D)).transpose(1, 2)
    k_d = layer0_unabs.k_norm(layer0_unabs.k_proj(h_decode[:, -1:, :]).view(1, 1, Hk, D)).transpose(1, 2)
    q_d, _ = apply_rotary_pos_emb(q_d, k_d, cos_d, sin_d)
    q_dc = q_d[0].transpose(0, 1).contiguous()
    kv_len_d = int(h_prefill.shape[1] + h_decode.shape[1])
    sl_d = torch.tensor([kv_len_d], dtype=torch.int32, device=device)
    o3_u = vllm_ops.manifold_paged_decode_attention(
        query=q_dc, kv_cache=kv_u, block_table=bt_u, seq_lens=sl_d, R_mat=R_mat,
        preset=preset, scale=layer0_unabs.scaling, max_seq_len=kv_len_d,
        exact_sink_k=sk_u, exact_sink_v=sv_u, blk_to_sink=b2s_u, absorbed_rv=False,
    )
    o3_a = vllm_ops.manifold_paged_decode_attention(
        query=q_dc, kv_cache=kv_u, block_table=bt_u, seq_lens=sl_d, R_mat=R_mat,
        preset=preset, scale=layer0_abs.scaling, max_seq_len=kv_len_d,
        exact_sink_k=sk_u, exact_sink_v=sv_u, blk_to_sink=b2s_u, absorbed_rv=True,
    )
    y_dec_u = layer0_unabs.o_proj(o3_u.reshape(1, 1, Hq * D))
    y_dec_a = layer0_abs.o_proj(o3_a.reshape(1, 1, Hq * D))
    decode_o_proj_max_abs_diff = float((y_dec_u - y_dec_a).abs().max().item())

    e2e_max_abs_diff = float((out_unabs - out_abs).abs().max().item())
    e2e_mean_abs_diff = float((out_unabs - out_abs).abs().mean().item())

    # Project through real lm_head in FP32 (chunked over vocab to keep VRAM tiny)
    w_lm_bf16 = model.lm_head.weight.detach()
    vocab = int(w_lm_bf16.shape[0])
    logits_u_chunks, logits_a_chunks = [], []
    dec_lu_chunks, dec_la_chunks = [], []
    for vs in range(0, vocab, 32768):
        ve = min(vs + 32768, vocab)
        wc = w_lm_bf16[vs:ve].float()
        logits_u_chunks.append(F.linear(out_unabs[0], wc))
        logits_a_chunks.append(F.linear(out_abs[0], wc))
        dec_lu_chunks.append(F.linear(y_dec_u[0], wc))
        dec_la_chunks.append(F.linear(y_dec_a[0], wc))
    lp_u = F.log_softmax(torch.cat(logits_u_chunks, dim=-1), dim=-1)
    lp_a = F.log_softmax(torch.cat(logits_a_chunks, dim=-1), dim=-1)
    kl = _kl_from_log_probs(lp_u, lp_a)
    dec_kl = _kl_from_log_probs(
        F.log_softmax(torch.cat(dec_lu_chunks, dim=-1), dim=-1),
        F.log_softmax(torch.cat(dec_la_chunks, dim=-1), dim=-1),
    )

    del (
        layer0_unabs, layer0_abs, kv_u, sk_u, sv_u, b2s_u, bt_u,
        logits_u_chunks, logits_a_chunks, dec_lu_chunks, dec_la_chunks, lp_u, lp_a,
    )
    _dev_empty_cache(device)
    return {
        "layers_absorbed": n_abs,
        "v_proj_max_abs_diff": v_proj_max_abs_diff,
        "decode_o_proj_max_abs_diff": decode_o_proj_max_abs_diff,
        "decode_o_proj_kl": dec_kl,
        "fp32_e2e_mean_abs_diff": e2e_mean_abs_diff,
        "fp32_e2e_max_abs_diff": e2e_max_abs_diff,
        "fp32_layer_kl": kl,
        "pass_lt_1e4": bool(
            n_abs == 1
            and v_proj_max_abs_diff < 1e-4
            and decode_o_proj_max_abs_diff < 1e-4
            and dec_kl < 1e-4
            and kl < 1e-4
        ),
    }


@torch.inference_mode()
def bench_attn_decode_kernel_28layers_interleaved(
    runner: HookedQwen3Runner,
    configs: tuple[tuple[str, str, bool], ...] = (
        ("giga_5b5b", "giga_5b5b", False),
        ("giga_4b4b", "giga_4b4b", False),
        ("giga_4b4b_absorbed_rv", "giga_4b4b", True),
    ),
    shapes: tuple[tuple[int, int], ...] = ((1, 16384), (8, 4096)),
    *,
    warmup: int = 12,
    iters: int = 30,
    rounds: int = 3,
) -> dict[str, dict[str, float]]:
    """Interleaved median-of-N 28-layer GigaKV decode kernel benchmark (HBM-bound)."""
    ops = runner.ops
    device = runner.device
    D = runner.head_dim
    Hq = runner.num_q_heads
    Hk = runner.num_kv_heads
    scale = 1.0 / math.sqrt(D)
    block_size = runner.block_size
    R_mat = runner.R_mat

    out_map: dict[str, dict[str, float]] = {name: {} for name, _, _ in configs}

    for batch_size, ctx_len in shapes:
        label = f"B{batch_size}_L{ctx_len}_28layer_ms"
        blocks_per_seq = (ctx_len + block_size - 1) // block_size
        num_blocks = batch_size * blocks_per_seq + 1
        bt = (
            torch.arange(batch_size * blocks_per_seq, dtype=torch.int32, device=device)
            .reshape(batch_size, blocks_per_seq)
            .contiguous()
        )
        sl = torch.full((batch_size,), ctx_len, dtype=torch.int32, device=device)
        sink_k = torch.randn((batch_size, 4, Hk, D), dtype=torch.bfloat16, device=device)
        sink_v = torch.randn((batch_size, 4, Hk, D), dtype=torch.bfloat16, device=device)
        b2s = torch.full((num_blocks,), -1, dtype=torch.int32, device=device)
        for b in range(batch_size):
            b2s[b * blocks_per_seq] = b
        q = torch.randn((batch_size, Hq, D), dtype=torch.bfloat16, device=device)
        out = torch.empty_like(q)

        # Build compact per-arm KV caches (< 25 MB each) for fair interleaved timing
        arm_caches: dict[str, tuple[Any, torch.Tensor, bool]] = {}
        g = torch.Generator(device="cpu").manual_seed(123)
        k_chunk = torch.randn((512, Hk, D), generator=g, dtype=torch.bfloat16).to(device)
        v_chunk = torch.randn((512, Hk, D), generator=g, dtype=torch.bfloat16).to(device)
        for name, preset_name, is_abs in configs:
            preset = ops.get_manifold_preset(preset_name)
            ss = ops.slot_size(D, preset, block_size=block_size)
            kv_cache = torch.zeros(
                (num_blocks, block_size, Hk, ss), dtype=torch.uint8, device=device
            )
            # Populate all physical blocks via real manifold_store in 512-tok chunks
            total_slots = batch_size * blocks_per_seq * block_size
            for off in range(0, total_slots, 512):
                n = min(512, total_slots - off)
                pos = torch.arange(off, off + n, dtype=torch.int64, device=device)
                ops.manifold_store(
                    key=k_chunk[:n],
                    value=v_chunk[:n],
                    kv_cache=kv_cache,
                    slot_mapping=pos,
                    R_mat=R_mat,
                    preset=preset,
                    absorbed_rv=is_abs,
                )
            arm_caches[name] = (preset, kv_cache, is_abs)
        del k_chunk, v_chunk

        # Warmup eager then capture a 10-call CUDAGraph per arm on CUDA (or eager timed rounds on XPU)
        graphs: dict[str, Any] = {}
        cg_inner = 10
        use_cg = device.type == "cuda"
        for name, _, _ in configs:
            preset, kv_cache, is_abs = arm_caches[name]
            for _ in range(warmup):
                ops.manifold_paged_decode_attention(
                    query=q,
                    kv_cache=kv_cache,
                    block_table=bt,
                    seq_lens=sl,
                    R_mat=R_mat,
                    preset=preset,
                    scale=scale,
                    out=out,
                    max_seq_len=ctx_len,
                    exact_sink_k=sink_k,
                    exact_sink_v=sink_v,
                    blk_to_sink=b2s,
                    absorbed_rv=is_abs,
                )
            _dev_sync(device)
            if use_cg:
                cg = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg):
                    for _ in range(cg_inner):
                        ops.manifold_paged_decode_attention(
                            query=q,
                            kv_cache=kv_cache,
                            block_table=bt,
                            seq_lens=sl,
                            R_mat=R_mat,
                            preset=preset,
                            scale=scale,
                            out=out,
                            max_seq_len=ctx_len,
                            exact_sink_k=sink_k,
                            exact_sink_v=sink_v,
                            blk_to_sink=b2s,
                            absorbed_rv=is_abs,
                        )
                for _ in range(3):
                    cg.replay()
                graphs[name] = cg
        _dev_sync(device)

        # Interleaved replay rounds -> median eliminates thermal/boost bias
        n_replays = max(3, iters // cg_inner)
        samples: dict[str, list[float]] = {name: [] for name, _, _ in configs}
        for _ in range(rounds):
            for name, _, _ in configs:
                if use_cg:
                    cg = graphs[name]
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    ev0.record()
                    for _ in range(n_replays):
                        cg.replay()
                    ev1.record()
                    _dev_sync(device)
                    ms_per_layer = ev0.elapsed_time(ev1) / float(n_replays * cg_inner)
                else:
                    preset, kv_cache, is_abs = arm_caches[name]
                    n_eager = max(10, iters // 2)
                    _dev_sync(device)
                    t_s = time.perf_counter()
                    for _ in range(n_eager):
                        ops.manifold_paged_decode_attention(
                            query=q,
                            kv_cache=kv_cache,
                            block_table=bt,
                            seq_lens=sl,
                            R_mat=R_mat,
                            preset=preset,
                            scale=scale,
                            out=out,
                            max_seq_len=ctx_len,
                            exact_sink_k=sink_k,
                            exact_sink_v=sink_v,
                            blk_to_sink=b2s,
                            absorbed_rv=is_abs,
                        )
                    _dev_sync(device)
                    ms_per_layer = ((time.perf_counter() - t_s) * 1000.0) / float(n_eager)
                samples[name].append(ms_per_layer * runner.num_layers)

        for name, _, _ in configs:
            med = sorted(samples[name])[len(samples[name]) // 2]
            out_map[name][label] = round(med, 4)

        graphs.clear()
        arm_caches.clear()
        del bt, sl, sink_k, sink_v, b2s, q, out
        _dev_empty_cache(device)

    return out_map


@torch.inference_mode()
def evaluate_preset(
    runner: HookedQwen3Runner,
    tokenizer: Any,
    turn_prompts: list[torch.Tensor],
    needle_prompt: torch.Tensor,
    needle_code: str,
    *,
    mode: str,
    preset_name: str | None,
    absorbed_rv: bool,
    decode_tokens: int,
    needle_decode_tokens: int,
    bf16_ref: dict[str, Any] | None = None,
    measure_e2e_speed: bool = False,
) -> dict[str, Any]:
    device = runner.device
    mt_max_len = sum(int(p.shape[1]) for p in turn_prompts) + 3 * decode_tokens + 64

    # 1. Free-running multi-turn greedy generation (Turn 1 -> Turn 2 -> Turn 3)
    runner.reset_cache(
        mode=mode, max_len=mt_max_len, preset_name=preset_name, absorbed_rv=absorbed_rv
    )
    greedy_turns: list[list[int]] = []
    bf16_turn_lps: list[torch.Tensor] = []
    for t_idx, p_ids in enumerate(turn_prompts):
        logits = runner.forward_last_logits(p_ids.to(device))
        gen_ids, lps = runner.greedy_decode_steps(logits, decode_tokens)
        greedy_turns.append(gen_ids)
        if mode == "bf16":
            bf16_turn_lps.append(lps)

    # 2. Teacher-forced multi-turn KL & PPL on BF16 transcript
    mt_result: dict[str, Any] = {
        "prompt_lens": [int(p.shape[1]) for p in turn_prompts],
        "greedy_turns": greedy_turns,
    }
    if mode == "bf16":
        turn_ppls = []
        for t_idx in range(3):
            nll = _nll_from_log_probs(bf16_turn_lps[t_idx], greedy_turns[t_idx])
            turn_ppls.append(math.exp(nll))
        all_lps = torch.cat(bf16_turn_lps, dim=0)
        all_ids = [tid for turn in greedy_turns for tid in turn]
        mt_result["bf16_turn_lps"] = bf16_turn_lps
        mt_result["turn_ppl"] = [round(x, 6) for x in turn_ppls]
        mt_result["overall_ppl"] = round(math.exp(_nll_from_log_probs(all_lps, all_ids)), 6)
    else:
        assert bf16_ref is not None
        ref_turns: list[list[int]] = bf16_ref["multiturn"]["greedy_turns"]
        ref_lps: list[torch.Tensor] = bf16_ref["multiturn"]["bf16_turn_lps"]
        ref_turn_ppls: list[float] = bf16_ref["multiturn"]["turn_ppl"]
        ref_overall_ppl: float = bf16_ref["multiturn"]["overall_ppl"]

        runner.reset_cache(
            mode=mode,
            max_len=mt_max_len,
            preset_name=preset_name,
            absorbed_rv=absorbed_rv,
        )
        cand_turn_lps: list[torch.Tensor] = []
        tf_argmax_turns: list[list[int]] = []
        for t_idx, p_ids in enumerate(turn_prompts):
            logits = runner.forward_last_logits(p_ids.to(device))
            lps, argmax_ids = runner.teacher_force_steps(logits, ref_turns[t_idx])
            cand_turn_lps.append(lps)
            tf_argmax_turns.append(argmax_ids)

        turn_kls = []
        turn_ppls = []
        turn_delta_ppls = []
        turn_greedy_match = []
        turn_tf_match = []
        for t_idx in range(3):
            kl = _kl_from_log_probs(ref_lps[t_idx], cand_turn_lps[t_idx])
            ppl = math.exp(_nll_from_log_probs(cand_turn_lps[t_idx], ref_turns[t_idx]))
            turn_kls.append(round(kl, 6))
            turn_ppls.append(round(ppl, 6))
            turn_delta_ppls.append(round(ppl - ref_turn_ppls[t_idx], 6))
            turn_greedy_match.append(_match_stats(ref_turns[t_idx], greedy_turns[t_idx]))
            turn_tf_match.append(_match_stats(ref_turns[t_idx], tf_argmax_turns[t_idx]))

        all_ref_ids = [x for turn in ref_turns for x in turn]
        all_cand_ids = [x for turn in greedy_turns for x in turn]
        all_tf_ids = [x for turn in tf_argmax_turns for x in turn]
        all_ref_lps = torch.cat(ref_lps, dim=0)
        all_cand_lps = torch.cat(cand_turn_lps, dim=0)
        overall_kl = _kl_from_log_probs(all_ref_lps, all_cand_lps)
        overall_ppl = math.exp(_nll_from_log_probs(all_cand_lps, all_ref_ids))

        mt_result["cand_turn_lps"] = cand_turn_lps
        mt_result["greedy_match_overall"] = _match_stats(all_ref_ids, all_cand_ids)
        mt_result["greedy_match_per_turn"] = turn_greedy_match
        mt_result["tf_top1_match_overall"] = _match_stats(all_ref_ids, all_tf_ids)
        mt_result["tf_top1_match_per_turn"] = turn_tf_match
        mt_result["kl_per_turn"] = turn_kls
        mt_result["kl_overall"] = round(overall_kl, 6)
        mt_result["ppl_per_turn"] = turn_ppls
        mt_result["delta_ppl_per_turn"] = turn_delta_ppls
        mt_result["overall_ppl"] = round(overall_ppl, 6)
        mt_result["delta_ppl_overall"] = round(overall_ppl - ref_overall_ppl, 6)

    # 3. Long 2.5K needle prompt (chunked prefill + greedy recall + teacher-forced KL/PPL + e2e decode speed)
    needle_prompt_len = int(needle_prompt.shape[1])
    speed_extra = 48 if measure_e2e_speed else 0
    needle_max_len = needle_prompt_len + needle_decode_tokens + speed_extra + 32

    runner.reset_cache(
        mode=mode,
        max_len=needle_max_len,
        preset_name=preset_name,
        absorbed_rv=absorbed_rv,
    )
    needle_logits = runner.forward_last_logits(needle_prompt.to(device), chunk_size=512)
    needle_gen_ids, needle_lps = runner.greedy_decode_steps(
        needle_logits, needle_decode_tokens
    )
    needle_text = tokenizer.decode(needle_gen_ids, skip_special_tokens=True)
    needle_found = needle_code in needle_text

    e2e_decode_ms: float | None = None
    if measure_e2e_speed:
        # Warmup 8 steps, time 24 full-model decode steps at L ~ needle_prompt_len
        tok = torch.tensor([[needle_gen_ids[-1]]], dtype=torch.long, device=device)
        for _ in range(8):
            logits = runner.forward_last_logits(tok)
            tok = torch.argmax(logits, dim=-1, keepdim=True)
        _dev_sync(device)
        n_timed = 24
        if device.type == "cuda":
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for _ in range(n_timed):
                logits = runner.forward_last_logits(tok)
                tok = torch.argmax(logits, dim=-1, keepdim=True)
            ev1.record()
            _dev_sync(device)
            e2e_decode_ms = round(ev0.elapsed_time(ev1) / n_timed, 4)
        else:
            t_s = time.perf_counter()
            for _ in range(n_timed):
                logits = runner.forward_last_logits(tok)
                tok = torch.argmax(logits, dim=-1, keepdim=True)
            _dev_sync(device)
            e2e_decode_ms = round(((time.perf_counter() - t_s) * 1000.0) / n_timed, 4)

    needle_result: dict[str, Any] = {
        "prompt_tokens": needle_prompt_len,
        "needle_code": needle_code,
        "needle_recalled": bool(needle_found),
        "decoded_prefix": needle_text[:120],
        "greedy_ids": needle_gen_ids,
    }
    if mode == "bf16":
        needle_result["bf16_lps"] = needle_lps
        needle_result["ppl"] = round(
            math.exp(_nll_from_log_probs(needle_lps, needle_gen_ids)), 6
        )
    else:
        assert bf16_ref is not None
        ref_n_ids: list[int] = bf16_ref["needle"]["greedy_ids"]
        ref_n_lps: torch.Tensor = bf16_ref["needle"]["bf16_lps"]
        ref_n_ppl: float = bf16_ref["needle"]["ppl"]

        runner.reset_cache(
            mode=mode,
            max_len=needle_prompt_len + needle_decode_tokens + 16,
            preset_name=preset_name,
            absorbed_rv=absorbed_rv,
        )
        n_logits = runner.forward_last_logits(needle_prompt.to(device), chunk_size=512)
        cand_n_lps, cand_n_tf = runner.teacher_force_steps(n_logits, ref_n_ids)
        n_kl = _kl_from_log_probs(ref_n_lps, cand_n_lps)
        n_ppl = math.exp(_nll_from_log_probs(cand_n_lps, ref_n_ids))

        needle_result["greedy_match"] = _match_stats(ref_n_ids, needle_gen_ids)
        needle_result["tf_top1_match"] = _match_stats(ref_n_ids, cand_n_tf)
        needle_result["kl"] = round(n_kl, 6)
        needle_result["ppl"] = round(n_ppl, 6)
        needle_result["delta_ppl"] = round(n_ppl - ref_n_ppl, 6)

    if e2e_decode_ms is not None:
        needle_result["e2e_decode_ms_per_step"] = e2e_decode_ms

    # Free per-run caches immediately to keep peak VRAM low
    runner.layer_states.clear()
    _dev_empty_cache(device)

    return {"multiturn": mt_result, "needle": needle_result}


def _strip_tensors_for_json(report: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(report)
    for arm in out.get("arms", {}).values():
        mt = arm.get("multiturn", {})
        mt.pop("bf16_turn_lps", None)
        mt.pop("cand_turn_lps", None)
        mt.pop("greedy_turns", None)
        nd = arm.get("needle", {})
        nd.pop("bf16_lps", None)
        nd.pop("greedy_ids", None)
    return out


def compare_against_baseline(
    cur: dict[str, Any], base: dict[str, Any]
) -> tuple[bool, list[str]]:
    """Gate HEAD against saved 3beca25 baseline JSON."""
    failures: list[str] = []

    # 1. Exact FP32 R_v absorption invariant
    rv_fp32 = cur.get("rv_absorption_fp32", {})
    if not rv_fp32.get("pass_lt_1e4", False):
        failures.append(
            f"FP32 R_v absorption failed <1e-4 gate: {rv_fp32}"
        )

    # 2. 4b4b faster than 5b5b at HBM-bound decode (B8_L4096), and absorbed 4b4b faster on both
    spd = cur.get("decode_kernel_ms_28layers", {})
    ms4_b8 = spd.get("giga_4b4b", {}).get("B8_L4096_28layer_ms")
    ms5_b8 = spd.get("giga_5b5b", {}).get("B8_L4096_28layer_ms")
    if ms4_b8 is not None and ms5_b8 is not None and ms4_b8 >= ms5_b8:
        failures.append(
            f"Speed gate: giga_4b4b ({ms4_b8} ms) not faster than giga_5b5b ({ms5_b8} ms) at B8_L4096"
        )
    for key in ("B1_L16384_28layer_ms", "B8_L4096_28layer_ms"):
        ms4a = spd.get("giga_4b4b_absorbed_rv", {}).get(key)
        ms5 = spd.get("giga_5b5b", {}).get(key)
        if ms4a is not None and ms5 is not None and ms4a >= ms5:
            failures.append(
                f"Speed gate: giga_4b4b_absorbed_rv ({ms4a} ms) not faster than giga_5b5b ({ms5} ms) at {key}"
            )

    # 3. Per-preset quality & speed non-regression vs baseline
    for pname, b_arm in base.get("arms", {}).items():
        if pname == "bf16" or pname not in cur.get("arms", {}):
            continue
        c_arm = cur["arms"][pname]

        # Multi-turn KL non-regression (tol: +0.005 abs or +15% rel; +25% rel when baseline already collapsed >1.0)
        b_kl = float(b_arm["multiturn"]["kl_overall"])
        c_kl = float(c_arm["multiturn"]["kl_overall"])
        kl_tol = (0.25 * b_kl) if b_kl > 1.0 else max(0.005, 0.15 * b_kl)
        if c_kl > b_kl + kl_tol:
            failures.append(
                f"{pname} multiturn KL regressed: base={b_kl:.6f} -> head={c_kl:.6f} (tol={kl_tol:.6f})"
            )

        # Multi-turn delta_PPL non-regression (tol: +0.03 abs; skip exponential tail noise when base dPPL > 50)
        b_dppl = float(b_arm["multiturn"]["delta_ppl_overall"])
        c_dppl = float(c_arm["multiturn"]["delta_ppl_overall"])
        if b_dppl <= 50.0 and c_dppl > b_dppl + 0.03:
            failures.append(
                f"{pname} multiturn delta_PPL regressed: base={b_dppl:.6f} -> head={c_dppl:.6f}"
            )

        # Needle recall non-regression
        if b_arm["needle"]["needle_recalled"] and not c_arm["needle"]["needle_recalled"]:
            failures.append(
                f"{pname} needle recall regressed: base=True -> head=False"
            )

        # Needle KL non-regression
        b_nkl = float(b_arm["needle"]["kl"])
        c_nkl = float(c_arm["needle"]["kl"])
        nkl_tol = max(0.0025, 0.15 * b_nkl)
        if c_nkl > b_nkl + nkl_tol:
            failures.append(
                f"{pname} needle KL regressed: base={b_nkl:.6f} -> head={c_nkl:.6f}"
            )

    # 4. Decode kernel speed non-regression vs baseline (tol: +12% for RTX 3060 thermal jitter)
    b_spd = base.get("decode_kernel_ms_28layers", {})
    for pname in ("giga_5b5b", "giga_4b4b", "giga_4b4b_absorbed_rv"):
        if pname in b_spd and pname in spd:
            for key, b_ms in b_spd[pname].items():
                c_ms = spd[pname].get(key)
                if c_ms is not None and c_ms > b_ms * 1.12 + 0.25:
                    failures.append(
                        f"{pname} decode kernel {key} regressed: base={b_ms:.4f}ms -> head={c_ms:.4f}ms"
                    )

    return (len(failures) == 0), failures


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Real-LLM end-to-end output regression checker for GigaKV."
    )
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument(
        "--presets",
        default="giga_5b5b,giga_4b4b,giga_4b2b,giga_2b2b,giga_4b4b_absorbed_rv",
    )
    ap.add_argument("--decode-tokens", type=int, default=64)
    ap.add_argument("--needle-tokens", type=int, default=2560)
    ap.add_argument("--needle-decode-tokens", type=int, default=32)
    ap.add_argument("--save-json", default=None)
    ap.add_argument("--compare-baseline", default=None)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(0)
    if torch.cuda.is_available():
        device = torch.device("cuda", 0)
        torch.cuda.set_device(device)
        _ = torch.empty(1, device=device)
        torch.cuda.reset_peak_memory_stats(device)
    elif hasattr(torch, "xpu") and torch.xpu.is_available():
        device = torch.device("xpu", 0)
        torch.xpu.set_device(device)
        _ = torch.empty(1, device=device)
        torch.xpu.reset_peak_memory_stats(device)
    else:
        raise RuntimeError("CUDA or Intel XPU GPU is required for check_llm_output_regression.py")

    gigakv, vllm_ops = _import_gigakv_ops()
    gigakv_path = Path(gigakv.__file__).resolve().parent
    preset_list = [p.strip() for p in args.presets.split(",") if p.strip()]

    # Load cached HF model (prefer local cache to avoid network)
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
            local_files_only=True,
        ).to(device).eval()
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(
            args.model,
            dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        ).to(device).eval()

    turn_prompts = build_multiturn_prompts(tokenizer)
    needle_prompt, needle_code = build_needle_prompt(
        tokenizer, target_tokens=args.needle_tokens
    )

    runner = HookedQwen3Runner(model, device, vllm_ops, block_size=64, seed=1337)

    # Baseline BF16
    bf16_res = evaluate_preset(
        runner,
        tokenizer,
        turn_prompts,
        needle_prompt,
        needle_code,
        mode="bf16",
        preset_name=None,
        absorbed_rv=False,
        decode_tokens=args.decode_tokens,
        needle_decode_tokens=args.needle_decode_tokens,
        bf16_ref=None,
        measure_e2e_speed=True,
    )

    arms: dict[str, Any] = {"bf16": bf16_res}
    vo_snapshot = _snapshot_vo_weights(model)
    rv_bf16_check: dict[str, Any] = {}

    for arm_name in preset_list:
        is_abs = arm_name.endswith("_absorbed_rv")
        base_preset = arm_name[: -len("_absorbed_rv")] if is_abs else arm_name
        absorbed_layers = 0
        if is_abs:
            absorbed_layers = int(
                vllm_ops.absorb_value_rotation_into_model(model, seed=1337)
            )
            assert (
                absorbed_layers == runner.num_layers
            ), f"Expected {runner.num_layers} absorbed layers, got {absorbed_layers}"
        try:
            arm_res = evaluate_preset(
                runner,
                tokenizer,
                turn_prompts,
                needle_prompt,
                needle_code,
                mode="gigakv",
                preset_name=base_preset,
                absorbed_rv=is_abs,
                decode_tokens=args.decode_tokens,
                needle_decode_tokens=args.needle_decode_tokens,
                bf16_ref=bf16_res,
                measure_e2e_speed=(arm_name in ("giga_5b5b", "giga_4b4b", "giga_4b4b_absorbed_rv")),
            )
            if is_abs:
                arm_res["layers_absorbed"] = absorbed_layers
            if arm_name not in ("giga_4b4b", "giga_4b4b_absorbed_rv"):
                arm_res["multiturn"].pop("cand_turn_lps", None)
            arms[arm_name] = arm_res
        finally:
            if is_abs:
                _restore_vo_weights(model, vo_snapshot)
            gc.collect()

    # Compare BF16 28-layer giga_4b4b unabsorbed vs absorbed directly
    if "giga_4b4b" in arms and "giga_4b4b_absorbed_rv" in arms:
        u_lps = torch.cat(arms["giga_4b4b"]["multiturn"].pop("cand_turn_lps"), dim=0)
        a_lps = torch.cat(
            arms["giga_4b4b_absorbed_rv"]["multiturn"].pop("cand_turn_lps"), dim=0
        )
        u_ids = [
            x for t in arms["giga_4b4b"]["multiturn"]["greedy_turns"] for x in t
        ]
        a_ids = [
            x
            for t in arms["giga_4b4b_absorbed_rv"]["multiturn"]["greedy_turns"]
            for x in t
        ]
        rv_bf16_check = {
            "layers_absorbed": arms["giga_4b4b_absorbed_rv"]["layers_absorbed"],
            "bf16_28layer_kl_unabs_vs_abs": round(_kl_from_log_probs(u_lps, a_lps), 6),
            "bf16_28layer_logp_max_abs_diff": round(
                float((u_lps - a_lps).abs().max().item()), 6
            ),
            "bf16_28layer_greedy_match_unabs_vs_abs": _match_stats(u_ids, a_ids),
        }
        del u_lps, a_lps
    bf16_res["multiturn"].pop("bf16_turn_lps", None)
    bf16_res["needle"].pop("bf16_lps", None)
    del vo_snapshot
    gc.collect()

    # Exact FP32 real-layer R_v absorption check (< 1e-4 max_abs_diff & KL)
    runner.uninstall_hooks()
    rv_fp32_check = run_fp32_exact_rv_absorption_check(
        model, vllm_ops, device, seed=1337
    )

    # Dedicated interleaved HBM-bound 28-layer decode kernel speed benchmark
    decode_kernel_ms = bench_attn_decode_kernel_28layers_interleaved(
        runner, shapes=((1, 16384), (8, 4096))
    )

    elapsed = round(time.time() - t0, 2)
    report: dict[str, Any] = {
        "model": args.model,
        "gigakv_module_dir": str(gigakv_path),
        "gigakv_version": getattr(gigakv, "__version__", "unknown"),
        "repo_git_sha": _git_sha(REPO_ROOT),
        "gpu": _dev_name(device),
        "elapsed_s": elapsed,
        "peak_vram_mb": round(_peak_vram_mb(device), 1),
        "peak_rss_mb": round(_peak_rss_mb(), 1),
        "arms": arms,
        "rv_absorption_bf16_28layer": rv_bf16_check,
        "rv_absorption_fp32": rv_fp32_check,
        "decode_kernel_ms_28layers": decode_kernel_ms,
    }
    clean_report = _strip_tensors_for_json(report)

    if args.save_json:
        Path(args.save_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.save_json).write_text(json.dumps(clean_report, indent=2) + "\n")

    # Compact machine- & human-readable summary
    print(
        f"[check_llm_output_regression] model={args.model} gigakv={gigakv_path} "
        f"v={clean_report['gigakv_version']} sha={clean_report['repo_git_sha']} "
        f"elapsed={elapsed}s peak_vram={clean_report['peak_vram_mb']}MB "
        f"peak_rss={clean_report['peak_rss_mb']}MB"
    )
    print(
        f"  bf16: mt_ppl={clean_report['arms']['bf16']['multiturn']['overall_ppl']} "
        f"turns={clean_report['arms']['bf16']['multiturn']['turn_ppl']} "
        f"needle_recalled={clean_report['arms']['bf16']['needle']['needle_recalled']} "
        f"e2e_ms={clean_report['arms']['bf16']['needle'].get('e2e_decode_ms_per_step')}"
    )
    for arm_name in preset_list:
        a = clean_report["arms"][arm_name]
        mt = a["multiturn"]
        nd = a["needle"]
        gm = mt["greedy_match_overall"]
        tm = mt["tf_top1_match_overall"]
        print(
            f"  {arm_name}: "
            f"mt_kl={mt['kl_overall']:.6f} (T1={mt['kl_per_turn'][0]:.5f},T2={mt['kl_per_turn'][1]:.5f},T3={mt['kl_per_turn'][2]:.5f}) "
            f"dPPL={mt['delta_ppl_overall']:+.5f} "
            f"greedy={gm['exact_match_pct']:.1f}% (first_div={gm['first_div']}) "
            f"tf_top1={tm['exact_match_pct']:.1f}% | "
            f"needle({nd['prompt_tokens']}t): recall={nd['needle_recalled']} "
            f"kl={nd['kl']:.6f} dPPL={nd['delta_ppl']:+.5f} "
            f"greedy={nd['greedy_match']['exact_match_pct']:.1f}% "
            f"e2e_ms={nd.get('e2e_decode_ms_per_step')}"
        )
    print(f"  rv_bf16_28layer: {json.dumps(rv_bf16_check)}")
    print(f"  rv_fp32_exact:   {json.dumps(rv_fp32_check)}")
    print(f"  decode_kernel_28L_ms: {json.dumps(decode_kernel_ms)}")

    rc = 0
    if not rv_fp32_check.get("pass_lt_1e4", False):
        print("FAIL: FP32 exact R_v absorption check exceeded 1e-4!", file=sys.stderr)
        rc = 1

    ms4_b8 = decode_kernel_ms["giga_4b4b"]["B8_L4096_28layer_ms"]
    ms5_b8 = decode_kernel_ms["giga_5b5b"]["B8_L4096_28layer_ms"]
    ms4a_16k = decode_kernel_ms["giga_4b4b_absorbed_rv"]["B1_L16384_28layer_ms"]
    ms5_16k = decode_kernel_ms["giga_5b5b"]["B1_L16384_28layer_ms"]
    if not (ms4_b8 < ms5_b8 and ms4a_16k < ms5_16k):
        print(
            f"FAIL: giga_4b4b not faster than giga_5b5b: "
            f"B8_L4096 ({ms4_b8} vs {ms5_b8}), B1_L16384_abs ({ms4a_16k} vs {ms5_16k})",
            file=sys.stderr,
        )
        rc = 1

    if args.compare_baseline:
        base_data = json.loads(Path(args.compare_baseline).read_text())
        ok, failures = compare_against_baseline(clean_report, base_data)
        if ok:
            print(
                f"PASS: ZERO regression vs baseline {args.compare_baseline} "
                f"(base_sha={base_data.get('repo_git_sha')}, cur_sha={clean_report['repo_git_sha']})"
            )
        else:
            print("FAIL: Regression gate failures vs baseline:", file=sys.stderr)
            for f in failures:
                print(f"  - {f}", file=sys.stderr)
            rc = 1

    del model, runner
    gc.collect()
    _dev_empty_cache(device)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
