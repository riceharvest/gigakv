"""vLLM-facing scaffolding for ManifoldKV (out-of-tree, vLLM V1).

This module is the *only* place in the package that talks to vLLM internals.  It is
importable with no vLLM installed: every vLLM symbol is resolved behind
`HAVE_VLLM`, and the byte-accounting / page-geometry helpers used by the plugin and
by the tests are pure Python (they only need :mod:`manifold_kv.layout`).

What the plugin advertises to vLLM, per `kv_cache_dtype`
--------------------------------------------------------
ManifoldKV stores K and V for one (head, token) in a single packed region, so the
authoritative number is :attr:`ManifoldKVConfig.bytes_per_head_per_token` from
`manifold_kv.layout` (K and V combined, including the FP16 per-token scale, the
FP16 rotated DC `mu_b` per 64-token sub-block and the 0-byte sign gate `g_t`
packed into bit 15 of the scale).  This module never re-derives the wire format;
it only multiplies that number by the head count and by the number of tokens, so
the package cannot drift away from `manifold_kv.codec`.

Reference point (`D=128`, `B=64`): BF16 K+V is `2 * 128 * 2 = 512`
B/head/token; `manifold_4b2b` is `108.0` B/head/token = `3.375` bpw =
`4.7407x`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch

from .layout import PRESETS, ManifoldKVConfig

try:
    from .layout import TIER_K2V2, TIER_K4V2, TIER_K4V4
except Exception:  # pragma: no cover - fallback before codec export lands
    TIER_K4V4 = 0
    TIER_K4V2 = 1
    TIER_K2V2 = 2

try:  # pragma: no cover - exercised only where vLLM is installed
    from vllm.v1.attention.backend import (  # type: ignore
        AttentionBackend,
        AttentionCGSupport,
        AttentionMetadataBuilder,
        MultipleOf,
    )
    from vllm.v1.kv_cache_interface import AttentionSpec  # type: ignore
    try:
        from vllm.v1.kv_cache_interface import (  # type: ignore
            FullAttentionSpec,
            SlidingWindowSpec,
        )
    except ImportError:  # vLLM 0.36+ unified AttentionSpec
        FullAttentionSpec = AttentionSpec  # type: ignore[assignment,misc]
        SlidingWindowSpec = AttentionSpec  # type: ignore[assignment,misc]

    HAVE_VLLM = True
    VLLM_IMPORT_ERROR: Optional[BaseException] = None
except Exception as exc:  # noqa: BLE001 - no vLLM is the normal case for pip users
    HAVE_VLLM = False
    VLLM_IMPORT_ERROR = exc
    AttentionBackend = object  # type: ignore[assignment,misc]
    AttentionMetadataBuilder = object  # type: ignore[assignment,misc]
    AttentionCGSupport = None  # type: ignore[assignment]
    MultipleOf = None  # type: ignore[assignment]
    FullAttentionSpec = None  # type: ignore[assignment]
    SlidingWindowSpec = None  # type: ignore[assignment]

#: Storage dtype of the packed ManifoldKV region.  The packed payload is opaque
#: bytes: scales, DC means, packed code indices and gates all live inside it.
PACKED_TORCH_DTYPE = torch.uint8

#: How many 64-token v2 sub-blocks a single vLLM page holds.  4 * 64 = 256 tokens
#: matches vLLM's native page size, so paged attention block tables need no change.
SUB_BLOCKS_PER_PAGE = 4

#: Exact BF16 tokens at the head of every sequence (positions 0..3).
DEFAULT_NUM_EXACT_SINKS = 4

#: Tokens at the tail of a sequence that stay exact BF16 (or FP8) rather than packed.
DEFAULT_EXACT_TAIL = 64

#: Supported uncompressed recent-tail dtypes for unified BlockPool tail slots.
#: `"bf16"` is bit-exact default; `"fp8"` halves `k_tail` on 70B+ at B >= 512 (Theorem 9a).
SUPPORTED_TAIL_DTYPES: Tuple[str, ...] = ("bf16", "fp8")

#: Environment variable selecting the recent-tail dtype when not passed explicitly.
TAIL_DTYPE_ENV_VAR = "VLLM_MANIFOLD_TAIL_DTYPE"


def resolve_tail_dtype(tail_dtype: Optional[str] = None) -> str:
    """Resolve recent-tail storage dtype (`"bf16"` default or `"fp8"` for high-batch 70B+)."""
    import os

    raw = (tail_dtype if tail_dtype is not None else os.environ.get(TAIL_DTYPE_ENV_VAR, "bf16"))
    norm = raw.strip().lower()
    if not norm:
        return "bf16"
    if norm not in SUPPORTED_TAIL_DTYPES:
        raise ValueError(
            f"unsupported tail_dtype {raw!r}; expected one of {', '.join(SUPPORTED_TAIL_DTYPES)}"
        )
    return norm


def tail_torch_dtype(tail_dtype: Optional[str] = None, device: Optional[torch.device | str] = None) -> torch.dtype:
    """Map resolved `tail_dtype` (`"bf16"` / `"fp8"`) to its platform torch dtype (#264 P0-2)."""
    norm = resolve_tail_dtype(tail_dtype)
    if norm == "fp8":
        try:
            from .codec import platform_fp8_dtype

            dt, _ = platform_fp8_dtype(device)
            return dt
        except Exception:
            return getattr(torch, "float8_e4m3fn", torch.uint8)
    return torch.bfloat16


def tail_blocks_per_seq(
    dtype: str,
    tail_dtype: Optional[str] = None,
    head_dim: Optional[int] = None,
    block_size: Optional[int] = None,
    exact_tail: Optional[int] = None,
) -> int:
    """Exact minimum unified-BlockPool blocks (`k_tail`) checked out per active sequence.

    Matches Theorem 9a: each quantized block of `B` tokens occupies
    `B * bytes_per_head_per_token` bytes per head. Under Causal Anchor-Page `P=16`
    (`exact_tail=16`), `k_tail` shrinks 4x (e.g. `8 -> 2` on `2b2b` at `B=64` blocks).
    """
    h = handler_for(dtype)
    cfg = h.cfg
    D = int(cfg.head_dim) if head_dim is None else int(head_dim)
    B = _cfg_sub_block(cfg) if block_size is None else int(block_size)
    tail_tokens = _cfg_exact_tail(cfg) if exact_tail is None else int(exact_tail)
    if D <= 0 or D % 8 != 0:
        raise ValueError(f"head_dim must be a positive multiple of 8, got {D}")
    if B <= 0:
        raise ValueError(f"block_size must be > 0, got {B}")
    if tail_tokens < 0:
        raise ValueError(f"exact_tail must be >= 0, got {tail_tokens}")
    if tail_tokens == 0:
        return 0
    norm_tail = resolve_tail_dtype(tail_dtype)

    if D == int(cfg.head_dim) and block_size is None:
        block_bytes_per_head = int(round(h.bytes_per_head_per_token() * B))
    else:
        from dataclasses import replace as _replace
        from .layout import dc_subblock_size

        if block_size == 16:
            # Causal Anchor-Page P=16: DC lives in anchor_dc_slab (4 B/h/t amortized)
            per_tok = (D * int(cfg.k_bits)) // 8 + (D * int(cfg.v_bits)) // 8 + 4
            block_bytes_per_head = per_tok * B
        else:
            sb_eff = dc_subblock_size(B)
            cfg_d = _replace(cfg, head_dim=D, sub_block=sb_eff)
            block_bytes_per_head = int(round(cfg_d.bytes_per_head_per_token * B))

    tail_bytes_per_tok = (2 * D) if norm_tail == "fp8" else (4 * D)
    toks_per_block = block_bytes_per_head // tail_bytes_per_tok
    if toks_per_block < 1:
        raise ValueError(
            f"quantized block ({block_bytes_per_head} B/head) smaller than 1 {norm_tail} token ({tail_bytes_per_tok} B)"
        )
    return math.ceil(tail_tokens / toks_per_block)


def anchor_page_geometry(
    num_kv_heads: int,
    dtype: str,
    page_size: int = 16,
    macro_period: int = 4,
    tail_dtype: Optional[str] = None,
) -> Dict[str, Any]:
    """Exact APC-safe `P=16` Causal Anchor-Page geometry (`M=4`, 4x smaller tail)."""
    h = handler_for(dtype)
    cfg = h.cfg
    D = int(cfg.head_dim)
    payload_per_tok = (D * int(cfg.k_bits)) // 8 + (D * int(cfg.v_bits)) // 8 + 4
    dc_slab_per_anchor = 4 * D  # K+V FP16 DC per head per macro_period pages
    amortized_per_tok = float(payload_per_tok) + float(dc_slab_per_anchor) / float(
        page_size * macro_period
    )
    resolved_tail = resolve_tail_dtype(tail_dtype)
    tail_bytes_per_tok = (2 * D) if resolved_tail == "fp8" else (4 * D)
    k_tail_16_in_64 = tail_blocks_per_seq(
        dtype, tail_dtype=resolved_tail, head_dim=D, block_size=64, exact_tail=page_size
    )
    k_tail_64_in_64 = tail_blocks_per_seq(
        dtype, tail_dtype=resolved_tail, head_dim=D, block_size=64, exact_tail=64
    )
    return {
        "dtype": h.dtype,
        "num_kv_heads": int(num_kv_heads),
        "head_dim": D,
        "page_size": int(page_size),
        "macro_period": int(macro_period),
        "payload_bytes_per_page_per_head": payload_per_tok * page_size,
        "dc_slab_bytes_per_anchor_per_head": dc_slab_per_anchor,
        "amortized_bytes_per_head_per_token": amortized_per_tok,
        "tail_tokens": int(page_size),
        "tail_bytes_per_head": tail_bytes_per_tok * page_size,
        "k_tail_64_equiv": k_tail_16_in_64,
        "k_tail_baseline_64": k_tail_64_in_64,
        "tail_memory_reduction": float(64) / float(page_size),
    }


def nested_page_geometry(
    num_kv_heads: int,
    head_dim: int = 128,
    sub_block: int = 64,
    tier: int = TIER_K4V4,
) -> Dict[str, Any]:
    """Counted wire geometry for 2-plane `Manifold-Nested` (`S4D-2b + S4D-2b`)."""
    if tier not in (TIER_K4V4, TIER_K4V2, TIER_K2V2):
        raise ValueError(f"invalid nested tier {tier!r}; expected 0 (K4V4), 1 (K4V2), or 2 (K2V2)")
    plane0_b = (head_dim * 2) // 8 * 2 + 4 + (4 * head_dim) // sub_block
    plane1_side_b = (head_dim * 2) // 8 + 2
    n_sides = 2 if tier == TIER_K4V4 else (1 if tier == TIER_K4V2 else 0)
    b_h_t = float(plane0_b + n_sides * plane1_side_b)
    return {
        "tier": tier,
        "head_dim": int(head_dim),
        "sub_block": int(sub_block),
        "bytes_per_head_per_token": b_h_t,
        "bytes_per_token": b_h_t * float(num_kv_heads),
        "compression_ratio": (4.0 * float(head_dim)) / b_h_t,
        "has_k1": tier in (TIER_K4V4, TIER_K4V2),
        "has_v1": tier == TIER_K4V4,
    }


class ManifoldNestedDemotionController:
    """In-place O(1) runtime demotion controller for `Manifold-Nested` (`K4V4 -> K4V2 -> K2V2`).

    Manages per-page precision tiers (`TIER_K4V4=0`, `TIER_K4V2=1`, `TIER_K2V2=2`),
    separate physical Plane-1 K/V block IDs, per-sequence turn boundaries, and live
    KV-pressure watermarks so burst memory pressure across 16-64 parallel agents reclaims
    23.6% (Tier 1) or 47.2% (Tier 2) of KV blocks in O(1) with zero preemption, zero
    re-quantization, and zero CUDA-graph recapture — while keeping recent/tool-call turns
    strictly protected at `K4V4`.
    """

    def __init__(
        self,
        max_pages: int,
        device: torch.device | str = "cpu",
        *,
        high_water_mark: float = 0.85,
        critical_water_mark: float = 0.95,
        protected_recent_turns: int = 8,
        protected_recent_pages: int = 32,
        max_demote_tier: int = TIER_K2V2,
        protect_shared_apc: bool = True,
        on_blocks_freed: Optional[Any] = None,
        on_demotion_state_change: Optional[Any] = None,
    ) -> None:
        if max_demote_tier not in (TIER_K4V4, TIER_K4V2, TIER_K2V2):
            raise ValueError(f"invalid max_demote_tier {max_demote_tier!r}")
        self.max_pages = int(max_pages)
        self.device = torch.device(device)
        self.high_water_mark = float(high_water_mark)
        self.critical_water_mark = float(critical_water_mark)
        self.protected_recent_turns = max(0, int(protected_recent_turns))
        self.protected_recent_pages = max(0, int(protected_recent_pages))
        self.max_demote_tier = int(max_demote_tier)
        self.protect_shared_apc = bool(protect_shared_apc)
        self.on_blocks_freed = on_blocks_freed
        self.on_demotion_state_change = on_demotion_state_change
        self._last_demotion_active: bool = False
        self.tiers = torch.full(
            (self.max_pages,), TIER_K4V4, device=self.device, dtype=torch.int32
        )
        self._tiers_py: List[int] = [TIER_K4V4] * self.max_pages
        self.k1_blocks = torch.full(
            (self.max_pages,), -1, device=self.device, dtype=torch.int32
        )
        self.v1_blocks = torch.full(
            (self.max_pages,), -1, device=self.device, dtype=torch.int32
        )
        self._k1_py: List[int] = [-1] * self.max_pages
        self._v1_py: List[int] = [-1] * self.max_pages
        self._pages: Dict[int, Any] = {}
        self._active_seq_pages: Dict[Any, List[int]] = {}
        self._seq_turn_starts: Dict[Any, List[int]] = {}
        self._next_anon_skey: int = -1
        self._registered_pages: set[int] = set()
        self.freed_block_ids: List[int] = []
        self.total_reclaimed_plane1_blocks: int = 0
        self.num_demoted_pages: int = 0
        self.total_demotions_k4v2: int = 0
        self.total_demotions_k2v2: int = 0
        self.demotion_events: int = 0
        self.preemptions_avoided: int = 0

    def ensure_capacity(self, num_pages: int) -> None:
        if num_pages <= self.max_pages:
            return
        new_cap = max(int(num_pages), self.max_pages * 2)
        with torch.inference_mode(False), torch.no_grad():
            new_tiers = torch.full((new_cap,), TIER_K4V4, device=self.device, dtype=torch.int32)
            new_k1 = torch.full((new_cap,), -1, device=self.device, dtype=torch.int32)
            new_v1 = torch.full((new_cap,), -1, device=self.device, dtype=torch.int32)
            new_tiers[: self.max_pages].copy_(self.tiers)
            new_k1[: self.max_pages].copy_(self.k1_blocks)
            new_v1[: self.max_pages].copy_(self.v1_blocks)
        if self.device.type == "cuda":
            cur_s = torch.cuda.current_stream(self.device)
            self.tiers.record_stream(cur_s)
            self.k1_blocks.record_stream(cur_s)
            self.v1_blocks.record_stream(cur_s)
        self.tiers = new_tiers
        self.k1_blocks = new_k1
        self.v1_blocks = new_v1
        grow = new_cap - self.max_pages
        self._tiers_py.extend([TIER_K4V4] * grow)
        self._k1_py.extend([-1] * grow)
        self._v1_py.extend([-1] * grow)
        self.max_pages = new_cap

    def register_page(
        self,
        page_idx: int,
        page_obj: Any = None,
        *,
        k1_blk_id: int = -1,
        v1_blk_id: int = -1,
        tier: int = TIER_K4V4,
    ) -> None:
        if not (0 <= page_idx < self.max_pages):
            raise IndexError(f"page_idx={page_idx} out of range [0, {self.max_pages})")
        new_t = int(tier)
        if new_t not in (TIER_K4V4, TIER_K4V2, TIER_K2V2):
            raise ValueError(f"invalid tier {tier!r}; expected 0 (K4V4), 1 (K4V2), or 2 (K2V2)")
        prev_t = self._tiers_py[page_idx]
        if prev_t != TIER_K4V4 and new_t == TIER_K4V4:
            self.num_demoted_pages = max(0, self.num_demoted_pages - 1)
        elif prev_t == TIER_K4V4 and new_t != TIER_K4V4:
            self.num_demoted_pages += 1
        self.tiers[page_idx] = new_t
        self._tiers_py[page_idx] = new_t
        self.k1_blocks[page_idx] = int(k1_blk_id)
        self._k1_py[page_idx] = int(k1_blk_id)
        self.v1_blocks[page_idx] = int(v1_blk_id)
        self._v1_py[page_idx] = int(v1_blk_id)
        self._registered_pages.add(int(page_idx))
        if page_obj is not None:
            self._pages[page_idx] = page_obj
        elif new_t == TIER_K4V4:
            self._pages.pop(page_idx, None)
        self._notify_demotion_state()

    def get_tier(self, page_idx: int) -> int:
        return self._tiers_py[int(page_idx)]

    def get_page(self, page_idx: int) -> Any:
        return self._pages.get(page_idx)

    def has_nested_pages_for(self, page_indices: List[int]) -> bool:
        return bool(page_indices) and all(pid in self._pages for pid in page_indices)

    def evict_page(self, page_idx: int) -> None:
        """Drop resident nested tensors for a recycled physical block before rewrite."""
        pid = int(page_idx)
        self._pages.pop(pid, None)
        self._registered_pages.discard(pid)
        if 0 <= pid < self.max_pages:
            if self._tiers_py[pid] != TIER_K4V4:
                self.num_demoted_pages = max(0, self.num_demoted_pages - 1)
            self.tiers[pid] = TIER_K4V4
            self._tiers_py[pid] = TIER_K4V4
            self.k1_blocks[pid] = -1
            self._k1_py[pid] = -1
            self.v1_blocks[pid] = -1
            self._v1_py[pid] = -1
        self._notify_demotion_state()

    def reset(self) -> None:
        """Clear all warmup/resident nested pages, active sequence state, and counters."""
        self._pages.clear()
        self._active_seq_pages.clear()
        self._seq_turn_starts.clear()
        self._next_anon_skey = -1
        self._registered_pages.clear()
        self.freed_block_ids.clear()
        self.tiers.fill_(TIER_K4V4)
        self.k1_blocks.fill_(-1)
        self.v1_blocks.fill_(-1)
        self._tiers_py = [TIER_K4V4] * self.max_pages
        self._k1_py = [-1] * self.max_pages
        self._v1_py = [-1] * self.max_pages
        self.num_demoted_pages = 0
        self.total_demotions_k4v2 = 0
        self.total_demotions_k2v2 = 0
        self.demotion_events = 0
        self.preemptions_avoided = 0
        self._notify_demotion_state()

    @staticmethod
    def _page_physical_bytes(page_obj: Any) -> int:
        if page_obj is None:
            return 0
        if hasattr(page_obj, "physical_bytes") and callable(page_obj.physical_bytes):
            return int(page_obj.physical_bytes())
        total = 0
        if isinstance(page_obj, dict):
            for v in page_obj.values():
                if isinstance(v, torch.Tensor):
                    total += int(v.numel()) * int(v.element_size())
            return total
        p0 = getattr(page_obj, "plane0", None)
        if p0 is not None:
            for attr in ("k_codes0", "v_codes0", "k_sc0", "v_sc0", "k_mu", "v_mu"):
                t = getattr(p0, attr, None)
                if isinstance(t, torch.Tensor):
                    total += int(t.numel()) * int(t.element_size())
        for side_attr in ("plane1_k", "plane1_v"):
            side = getattr(page_obj, side_attr, None)
            if side is not None:
                for attr in ("codes1", "sc1"):
                    t = getattr(side, attr, None)
                    if isinstance(t, torch.Tensor):
                        total += int(t.numel()) * int(t.element_size())
        return total

    def physical_bytes(self, page_indices: Optional[List[int]] = None) -> int:
        """Exact physical tensor bytes currently allocated in `self._pages`."""
        if page_indices is not None:
            seen: set[int] = set()
            total = 0
            for pid in page_indices:
                ipid = int(pid)
                if ipid in seen:
                    continue
                seen.add(ipid)
                total += self._page_physical_bytes(self._pages.get(ipid))
            return total
        return sum(self._page_physical_bytes(p) for p in self._pages.values())

    @staticmethod
    def _normalize_seq_key(seq_key: Any) -> Any:
        if isinstance(seq_key, int):
            return int(seq_key)
        try:
            hash(seq_key)
            return seq_key
        except TypeError:
            return str(seq_key)

    def record_turn(self, seq_key: Any, page_indices: List[int]) -> None:
        """Record a turn boundary for `seq_key` so recent turns stay protected at K4V4."""
        n_pages = len(page_indices)
        nk = self._normalize_seq_key(seq_key)
        starts = self._seq_turn_starts.setdefault(nk, [])
        if not starts or starts[-1] < n_pages:
            starts.append(n_pages)
            if len(starts) > 512:
                del starts[:-256]

    def track_batch(
        self,
        block_table: torch.Tensor,
        seq_lens: torch.Tensor,
        block_size: int,
        *,
        num_blocks: int,
        is_prefill: bool = False,
        seq_keys: Optional[List[Any]] = None,
        sl_list: Optional[List[int]] = None,
        bt_list: Optional[List[List[int]]] = None,
        max_blk: Optional[int] = None,
        prune_missing: Optional[bool] = None,
        live_seq_keys: Optional[Any] = None,
    ) -> Dict[Any, List[int]]:
        """Register newly active pages from a live batch and record turn growth."""
        do_prune = (seq_keys is None) if prune_missing is None else bool(prune_missing)
        if block_table.numel() == 0 or seq_lens.numel() == 0 or block_size <= 0:
            if do_prune:
                if live_seq_keys is not None:
                    keep = {self._normalize_seq_key(k) for k in live_seq_keys if k is not None}
                    for dk in [k for k in self._active_seq_pages if k not in keep]:
                        self._active_seq_pages.pop(dk, None)
                        self._seq_turn_starts.pop(dk, None)
                else:
                    self._active_seq_pages.clear()
                    self._seq_turn_starts.clear()
            return {}
        req_cap = num_blocks if max_blk is None else max(num_blocks, int(max_blk) + 1)
        if max_blk is None:
            if bt_list is None:
                req_cap = max(num_blocks, int(block_table.max().item()) + 1)
            else:
                bt_max = -1
                for row in bt_list:
                    for p in row:
                        ip = int(p)
                        if ip > bt_max:
                            bt_max = ip
                if bt_max >= 0:
                    req_cap = max(req_cap, bt_max + 1)
        self.ensure_capacity(req_cap)
        B = min(int(block_table.shape[0]), int(seq_lens.shape[0]))
        max_cols = int(block_table.shape[1])
        sl_l = sl_list if sl_list is not None else seq_lens[:B].tolist()
        bt_l = bt_list if bt_list is not None else block_table[:B].tolist()
        rows: List[Tuple[int, List[int]]] = []
        for r in range(min(B, len(sl_l), len(bt_l))):
            sl_r = int(sl_l[r])
            if sl_r <= 0:
                continue
            n_p = min(max_cols, (sl_r + block_size - 1) // block_size)
            pids = [int(p) for p in bt_l[r][:n_p] if 0 <= int(p) < self.max_pages]
            if not pids:
                continue
            rows.append((r, pids))
        if not rows:
            if do_prune:
                if live_seq_keys is not None:
                    keep = {self._normalize_seq_key(k) for k in live_seq_keys if k is not None}
                    for dk in [k for k in self._active_seq_pages if k not in keep]:
                        self._active_seq_pages.pop(dk, None)
                        self._seq_turn_starts.pop(dk, None)
                else:
                    self._active_seq_pages.clear()
                    self._seq_turn_starts.clear()
            return {}

        row_skeys: Dict[int, Any] = {}
        if seq_keys is not None:
            for r, pids in rows:
                if r < len(seq_keys) and seq_keys[r] is not None:
                    row_skeys[r] = self._normalize_seq_key(seq_keys[r])

        # Fallback identity matching when seq_keys are absent (or partial):
        # match existing _active_seq_pages by longest exact prefix (or SWA zero-evicted
        # aligned continuation) across batch reorders, and allocate strictly disjoint
        # negative keys on APC/SWA blk0 collisions instead of raw row index `r` (#445 P1-2).
        unmatched_rows = [(r, pids) for r, pids in rows if r not in row_skeys]
        if unmatched_rows:
            claimed_keys: set[Any] = set(row_skeys.values())
            candidates: List[Tuple[int, int, int, Any]] = []
            for r, pids in unmatched_rows:
                n_cur = len(pids)
                for ek, prev in self._active_seq_pages.items():
                    if ek in claimed_keys or not prev:
                        continue
                    n_prev = len(prev)
                    if n_cur < n_prev:
                        continue
                    if pids[:n_prev] == prev:
                        candidates.append((2, n_prev, -r, ek))
                    else:
                        # SWA continuation: evicted prefix slots replaced by 0 while
                        # retained live non-zero slots remain at identical logical indices.
                        aligned_nz = 0
                        swa_ok = True
                        for a_p, b_p in zip(prev, pids):
                            if a_p == b_p:
                                if a_p > 0:
                                    aligned_nz += 1
                            elif b_p != 0:
                                swa_ok = False
                                break
                        if swa_ok and aligned_nz > 0:
                            candidates.append((1, aligned_nz, -r, ek))
            candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
            for _, _, neg_r, ek in candidates:
                r_m = -neg_r
                if r_m in row_skeys or ek in claimed_keys:
                    continue
                row_skeys[r_m] = ek
                claimed_keys.add(ek)

            all_blk0s = {pids[0] for _, pids in rows}
            for r, pids in unmatched_rows:
                if r in row_skeys:
                    continue
                blk0 = pids[0]
                if blk0 not in claimed_keys:
                    skey_new: Any = blk0
                elif (
                    r in self._seq_turn_starts
                    and r not in claimed_keys
                    and r not in all_blk0s
                    and r not in self._active_seq_pages
                ):
                    skey_new = r
                else:
                    while (
                        self._next_anon_skey in claimed_keys
                        or self._next_anon_skey in self._active_seq_pages
                    ):
                        self._next_anon_skey -= 1
                    skey_new = self._next_anon_skey
                    self._next_anon_skey -= 1
                row_skeys[r] = skey_new
                claimed_keys.add(skey_new)

        batch_pages: Dict[Any, List[int]] = {}
        for r, pids in rows:
            skey = row_skeys[r]
            prev = self._active_seq_pages.get(skey, [])
            if prev:
                exact_cont = len(pids) >= len(prev) and pids[: len(prev)] == prev
                swa_cont = (
                    not exact_cont
                    and len(pids) >= len(prev)
                    and all(b_p == a_p or b_p == 0 for a_p, b_p in zip(prev, pids))
                    and any(a_p > 0 and b_p == a_p for a_p, b_p in zip(prev, pids))
                )
                if not exact_cont and not swa_cont:
                    self._seq_turn_starts.pop(skey, None)
                    prev = []
            for pid in pids:
                if pid not in self._registered_pages:
                    # Synthetic unique Plane-1 IDs when not supplied by an external BlockPool
                    self.register_page(
                        pid,
                        k1_blk_id=num_blocks + pid,
                        v1_blk_id=2 * num_blocks + pid,
                        tier=TIER_K4V4,
                    )
            self._active_seq_pages[skey] = pids
            if is_prefill or not prev:
                self.record_turn(skey, pids)
            batch_pages[skey] = pids
        if do_prune:
            keep_keys: set[Any] = set(batch_pages.keys())
            if live_seq_keys is not None:
                for lk in live_seq_keys:
                    if lk is not None:
                        keep_keys.add(self._normalize_seq_key(lk))
            dead_keys = [k for k in self._active_seq_pages if k not in keep_keys]
            for dk in dead_keys:
                self._active_seq_pages.pop(dk, None)
                self._seq_turn_starts.pop(dk, None)
        return batch_pages

    def _protected_cutoff(self, seq_key: Any, seq_page_indices: List[int]) -> int:
        n = len(seq_page_indices)
        cutoff = max(0, n - self.protected_recent_pages)
        starts = self._seq_turn_starts.get(self._normalize_seq_key(seq_key))
        if starts and self.protected_recent_turns > 0:
            if len(starts) <= self.protected_recent_turns:
                turn_cutoff = 0
            else:
                turn_cutoff = int(starts[-(self.protected_recent_turns + 1)])
            # Respect whichever protection window preserves more recent context,
            # while honoring explicit small protected_recent_pages when turns are dense.
            cutoff = min(cutoff, max(0, turn_cutoff))
        return max(0, min(n, cutoff))

    @property
    def demotion_active(self) -> bool:
        """True whenever at least one resident page is demoted (signals UniSpec to throttle K)."""
        return self.num_demoted_pages > 0

    def _notify_demotion_state(self) -> None:
        cur = self.demotion_active
        if cur != self._last_demotion_active:
            self._last_demotion_active = cur
            if callable(self.on_demotion_state_change):
                self.on_demotion_state_change(cur)

    @property
    def num_active_pages(self) -> int:
        active: set[int] = set()
        for pids in self._active_seq_pages.values():
            active.update(pids)
        return len(active) if active else len(self._registered_pages)

    def effective_usage_ratio(self, total_blocks: int) -> float:
        """Compute effective KV usage accounting for reclaimed Plane-1 tiers (144/110/76 B)."""
        if total_blocks <= 0:
            return 0.0
        active: set[int] = set()
        for pids in self._active_seq_pages.values():
            active.update(pids)
        if not active:
            active = set(self._registered_pages)
        if not active:
            return 0.0
        weight = 0.0
        tiers_py = self._tiers_py
        for pid in active:
            t = tiers_py[pid]
            if t == TIER_K4V4:
                weight += 1.0
            elif t == TIER_K4V2:
                weight += 110.0 / 144.0
            else:
                weight += 76.0 / 144.0
        return weight / float(total_blocks)

    def demote_pages(
        self, page_indices: List[int], target_tier: int
    ) -> List[int]:
        """Demote specified pages monotonically (`K4V4 -> K4V2 -> K2V2`), returning freed Plane-1 IDs."""
        if target_tier not in (TIER_K4V4, TIER_K4V2, TIER_K2V2):
            raise ValueError(f"invalid target_tier {target_tier!r}")
        freed: List[int] = []
        demote_codec = None
        try:
            from . import codec as _codec

            demote_codec = getattr(_codec, "demote_nested_block", None)
        except Exception:  # pragma: no cover
            demote_codec = None

        for pid in page_indices:
            if not (0 <= pid < self.max_pages):
                continue
            cur = self._tiers_py[pid]
            if target_tier <= cur:
                continue  # monotonic demotion only (never promote dropped planes)
            if cur == TIER_K4V4 and target_tier > TIER_K4V4:
                self.num_demoted_pages += 1
            if target_tier >= TIER_K4V2 and cur < TIER_K4V2:
                v1 = self._v1_py[pid]
                if v1 >= 0:
                    freed.append(v1)
                    self.v1_blocks[pid] = -1
                    self._v1_py[pid] = -1
                self.total_demotions_k4v2 += 1
            if target_tier >= TIER_K2V2 and cur < TIER_K2V2:
                k1 = self._k1_py[pid]
                if k1 >= 0:
                    freed.append(k1)
                    self.k1_blocks[pid] = -1
                    self._k1_py[pid] = -1
                self.total_demotions_k2v2 += 1
            self.tiers[pid] = int(target_tier)
            self._tiers_py[pid] = int(target_tier)
            page_obj = self._pages.get(pid)
            if page_obj is not None:
                if isinstance(page_obj, dict):
                    if target_tier >= TIER_K4V2:
                        page_obj["v_codes1"] = None
                        page_obj["v_sc1"] = None
                    if target_tier >= TIER_K2V2:
                        page_obj["k_codes1"] = None
                        page_obj["k_sc1"] = None
                elif demote_codec is not None:
                    self._pages[pid] = demote_codec(page_obj, target_tier)
                else:
                    if target_tier >= TIER_K4V2 and hasattr(page_obj, "plane1_v"):
                        page_obj.plane1_v = None
                    if target_tier >= TIER_K2V2 and hasattr(page_obj, "plane1_k"):
                        page_obj.plane1_k = None
                page_obj = None
        if freed:
            self.total_reclaimed_plane1_blocks += len(freed)
            self.freed_block_ids.extend(freed)
            if len(self.freed_block_ids) > 4096:
                del self.freed_block_ids[:-2048]
            if callable(self.on_blocks_freed):
                self.on_blocks_freed(freed)
        self._notify_demotion_state()
        return freed

    def demote_old_turns(
        self,
        seq_page_indices: List[int],
        *,
        protect_recent_pages: int = 2,
        target_tier: int = TIER_K4V2,
    ) -> List[int]:
        """Demote older turns while strictly protecting the most recent `protect_recent_pages`."""
        n = len(seq_page_indices)
        cutoff = max(0, n - max(0, int(protect_recent_pages)))
        return self.demote_pages(seq_page_indices[:cutoff], target_tier)

    def demote_under_pressure(
        self,
        seq_page_indices: List[int],
        free_ratio: float,
        *,
        protect_recent_pages: int = 2,
        low_watermark: float = 0.15,
        critical_watermark: float = 0.05,
        emergency_oom: bool = False,
    ) -> List[int]:
        """Automatic pressure-driven demotion: `free < 15% -> K4V2`, `free < 5% -> K2V2`
        (capped at `self.max_demote_tier` unless `emergency_oom=True`)."""
        if free_ratio >= low_watermark:
            return []
        target = TIER_K2V2 if free_ratio < critical_watermark else TIER_K4V2
        if not emergency_oom:
            target = min(target, self.max_demote_tier)
        if target <= TIER_K4V4:
            return []
        prev_d = self.total_demotions_k4v2 + self.total_demotions_k2v2
        freed = self.demote_old_turns(
            seq_page_indices,
            protect_recent_pages=protect_recent_pages,
            target_tier=target,
        )
        if freed or (self.total_demotions_k4v2 + self.total_demotions_k2v2) > prev_d:
            self.demotion_events += 1
            self.preemptions_avoided += 1
        return freed

    def check_and_demote(
        self,
        total_blocks: int,
        *,
        usage_ratio: Optional[float] = None,
        emergency_oom: bool = False,
    ) -> List[int]:
        """Live automatic pressure check across all tracked parallel agents.

        Demotes old turns (`K4V4 -> K4V2` above `high_water_mark`, `-> K2V2` above
        `critical_water_mark`, capped at `self.max_demote_tier` unless `emergency_oom=True`)
        while keeping every agent's recent turns/pages at `K4V4`.
        """
        if total_blocks <= 0 or not self._active_seq_pages:
            return []
        eff_usage = (
            float(usage_ratio)
            if usage_ratio is not None
            else self.effective_usage_ratio(total_blocks)
        )
        if eff_usage < self.high_water_mark:
            return []
        target = TIER_K2V2 if eff_usage >= self.critical_water_mark else TIER_K4V2
        if not emergency_oom:
            target = min(target, self.max_demote_tier)
        if target <= TIER_K4V4:
            return []
        # Never demote any page that belongs to the protected recent tail of ANY active agent,
        # OR any shared APC prefix page referenced by >= 2 active agents.
        page_refs: Dict[int, int] = {}
        protected: set[int] = set()
        candidates: List[int] = []
        seen_cand: set[int] = set()
        for skey, pids in self._active_seq_pages.items():
            for pid in set(pids):
                page_refs[pid] = page_refs.get(pid, 0) + 1
            cutoff = self._protected_cutoff(skey, pids)
            protected.update(pids[cutoff:])
            for pid in pids[:cutoff]:
                if pid not in seen_cand:
                    seen_cand.add(pid)
                    candidates.append(pid)
        if self.protect_shared_apc:
            for pid, cnt in page_refs.items():
                if cnt >= 2:
                    protected.add(pid)
        demote_list = [pid for pid in candidates if pid not in protected]
        prev_d = self.total_demotions_k4v2 + self.total_demotions_k2v2
        freed = self.demote_pages(demote_list, target)
        if freed or (self.total_demotions_k4v2 + self.total_demotions_k2v2) > prev_d:
            self.demotion_events += 1
            self.preemptions_avoided += 1
        return freed

    def stats(self) -> Dict[str, Any]:
        """Snapshot of live demotion & tier distribution telemetry."""
        active: set[int] = set()
        for pids in self._active_seq_pages.values():
            active.update(pids)
        if not active:
            active = set(self._registered_pages)
        counts = {TIER_K4V4: 0, TIER_K4V2: 0, TIER_K2V2: 0}
        tiers_py = self._tiers_py
        for pid in active:
            t = tiers_py[pid]
            counts[t] = counts.get(t, 0) + 1
        return {
            "active_seqs": len(self._active_seq_pages),
            "active_pages": len(active),
            "nested_pages_count": len(self._pages),
            "physical_bytes": self.physical_bytes(),
            "pages_k4v4": counts[TIER_K4V4],
            "pages_k4v2": counts[TIER_K4V2],
            "pages_k2v2": counts[TIER_K2V2],
            "total_demotions_k4v2": self.total_demotions_k4v2,
            "total_demotions_k2v2": self.total_demotions_k2v2,
            "demotion_events": self.demotion_events,
            "preemptions_avoided": self.preemptions_avoided,
            "reclaimed_plane1_blocks": self.total_reclaimed_plane1_blocks,
            "high_water_mark": self.high_water_mark,
            "critical_water_mark": self.critical_water_mark,
            "protected_recent_turns": self.protected_recent_turns,
            "protected_recent_pages": self.protected_recent_pages,
            "max_demote_tier": self.max_demote_tier,
        }


def net_active_tokens(
    total_blocks: int,
    active_seqs: int,
    dtype: str,
    tail_dtype: Optional[str] = None,
    head_dim: Optional[int] = None,
) -> int:
    """Exact net active KV tokens under unified BlockPool admission (Theorem 9a)."""
    h = handler_for(dtype)
    B = _cfg_sub_block(h.cfg)
    k_tail = tail_blocks_per_seq(dtype, tail_dtype=tail_dtype, head_dim=head_dim)
    reserved = active_seqs * k_tail
    if reserved > total_blocks:
        raise ValueError(
            f"active_seqs={active_seqs} * k_tail={k_tail} ({reserved}) exceeds total_blocks={total_blocks}"
        )
    return (total_blocks - active_seqs * (k_tail - 1)) * B


def _cfg_sub_block(cfg: ManifoldKVConfig) -> int:
    """Tokens per DC sub-block (the v2 `sub_block` field; older names tolerated)."""
    for attr in ("sub_block", "sub_block_size", "block_size"):
        value = getattr(cfg, attr, None)
        if isinstance(value, int) and value > 0:
            return value
    return 64


def _cfg_exact_sinks(cfg: ManifoldKVConfig) -> int:
    """Leading BF16 tokens the serving layer keeps exact."""
    for attr in ("num_exact_sinks", "num_sinks", "n_sinks"):
        value = getattr(cfg, attr, None)
        if isinstance(value, int) and value >= 0:
            return value
    return DEFAULT_NUM_EXACT_SINKS


def _cfg_exact_tail(cfg: ManifoldKVConfig) -> int:
    """Trailing BF16 tokens kept out of the codec."""
    for attr in ("exact_tail", "tail_tokens", "lag"):
        value = getattr(cfg, attr, None)
        if isinstance(value, int) and value > 0:
            return value
    return DEFAULT_EXACT_TAIL


@dataclass(frozen=True)
class ManifoldKVDTypeHandler:
    """The object upstream vLLM's pluggable `kv_cache_dtype` registry receives.

    Deliberately duck-typed and dependency-free: upstream hook signatures move
    between vLLM releases, so the handler exposes the attributes/behaviours every
    published variant of the hook has asked for (`torch_dtype`, `is_quantized`,
    `bytes_per_head_per_token`, `kv_quant_mode` when `KVQuantMode.CUSTOM` exists)
    and nothing else.
    """

    dtype: str
    cfg: ManifoldKVConfig

    @property
    def name(self) -> str:
        """Upstream `KVCacheDTypeHandler.name` attribute."""
        return self.dtype

    @property
    def preset(self) -> str:
        """Canonical preset name (`manifold_4b2b`)."""
        return self.dtype

    def __call__(self) -> "ManifoldKVDTypeHandler":
        """Support upstream `@register_kv_cache_dtype(name)` class-decorator hooks
        that instantiate `cls()` on the registered handler."""
        return self

    # -- what vLLM asks of a custom KV cache dtype -------------------------
    def torch_dtype(self) -> torch.dtype:
        """Physical dtype of the KV cache allocation (opaque packed bytes)."""
        return PACKED_TORCH_DTYPE

    def quant_mode(self) -> Any:
        """Upstream `KVCacheDTypeHandler.quant_mode()` (returns `KVQuantMode.CUSTOM`)."""
        return getattr(self, "kv_quant_mode", None)

    def is_quantized(self) -> bool:
        return True

    def bytes_per_head_per_token(self) -> float:
        """Advertised K+V bytes per (head, token); K and V are interleaved in one region."""
        return float(self.cfg.bytes_per_head_per_token)

    @property
    def num_bits_key(self) -> int:
        return int(self.cfg.k_bits)

    @property
    def num_bits_value(self) -> int:
        return int(self.cfg.v_bits)

    @property
    def bits_per_coordinate(self) -> float:
        """Average bits per stored K-or-V coordinate, overhead included.

        `3.375` for `manifold_4b2b` at `D=128`; mirrors
        `ManifoldKVConfig.bits_per_weight` when the layout exposes it.
        """
        declared = getattr(self.cfg, "bits_per_weight", None)
        if isinstance(declared, (int, float)):
            return float(declared)
        return 8.0 * self.bytes_per_head_per_token() / (2.0 * float(self.cfg.head_dim))

    @property
    def compression_ratio(self) -> float:
        return float(self.cfg.compression_ratio)

    def bytes_per_token(self, num_kv_heads: int) -> float:
        return self.bytes_per_head_per_token() * float(num_kv_heads)

    def describe(self, num_kv_heads: int = 0) -> Dict[str, Any]:
        """One machine-readable row per `kv_cache_dtype`, used by docs and tests."""
        row: Dict[str, Any] = {
            "dtype": self.dtype,
            "name": self.cfg.name if hasattr(self.cfg, "name") else self.dtype,
            "k_bits": self.num_bits_key,
            "v_bits": self.num_bits_value,
            "asymmetric": self.num_bits_key != self.num_bits_value,
            "head_dim": int(self.cfg.head_dim),
            "sub_block": _cfg_sub_block(self.cfg),
            "num_exact_sinks": _cfg_exact_sinks(self.cfg),
            "bytes_per_head_per_token": self.bytes_per_head_per_token(),
            "bits_per_coordinate": self.bits_per_coordinate,
            "compression_ratio": self.compression_ratio,
        }
        if num_kv_heads:
            row["num_kv_heads"] = int(num_kv_heads)
            row["bytes_per_token"] = self.bytes_per_token(num_kv_heads)
        return row


def handler_for(dtype: str) -> ManifoldKVDTypeHandler:
    """Build a handler for any canonical preset name or alias (no vLLM required; #286 P1-1)."""
    from .layout import normalize_preset_name

    key = normalize_preset_name(dtype)
    if key in PRESETS:
        return ManifoldKVDTypeHandler(dtype=key, cfg=PRESETS[key])
    raise ValueError(
        "unknown ManifoldKV preset %r; expected one of %s"
        % (dtype, ", ".join(sorted(PRESETS)))
    )


def page_geometry(
    num_kv_heads: int,
    dtype: str,
    sub_blocks_per_page: int = SUB_BLOCKS_PER_PAGE,
    num_sinks: Optional[int] = None,
    tail_dtype: Optional[str] = None,
    *,
    include_sinks_per_page: bool = True,
) -> Dict[str, Any]:
    """Exact page geometry for one ManifoldKV page, in bytes.

    One page holds `sub_blocks_per_page` v2 sub-blocks of `cfg.sub_block_size`
    tokens, packed at the advertised rate. `sink_bytes` is the block-0 per-sequence
    exact-sink reference size; pass `include_sinks_per_page=False` (or inspect
    `non_block0_page_bytes`) for steady-state non-block-0 page accounting (#279 P2-1).
    """
    h = handler_for(dtype)
    cfg = h.cfg
    sub_block = _cfg_sub_block(cfg)
    sinks = _cfg_exact_sinks(cfg) if num_sinks is None else int(num_sinks)
    resolved_tail = resolve_tail_dtype(tail_dtype)
    k_tail = tail_blocks_per_seq(dtype, tail_dtype=resolved_tail)
    tokens_per_page = sub_block * sub_blocks_per_page
    packed_bytes = h.bytes_per_token(num_kv_heads) * tokens_per_page
    sink_bytes = sinks * 2 * num_kv_heads * int(cfg.head_dim) * 2  # K+V in BF16 (block 0 only)
    total = packed_bytes + (sink_bytes if include_sinks_per_page else 0.0)
    # vLLM unifies page sizes across attention groups; round up to 4 KiB.
    padded = math.ceil(total / 4096.0) * 4096
    return {
        "num_kv_heads": int(num_kv_heads),
        "sub_block_size": sub_block,
        "sub_blocks_per_page": int(sub_blocks_per_page),
        "block_size": tokens_per_page,
        "num_exact_sinks": sinks,
        "tail_dtype": resolved_tail,
        "tail_blocks_per_seq": k_tail,
        "packed_bytes": packed_bytes,
        "sink_bytes": float(sink_bytes),
        "page_bytes": total,
        "non_block0_page_bytes": packed_bytes,
        "page_bytes_padded": int(padded),
        "effective_bytes_per_token": padded / tokens_per_page,
        "non_block0_effective_bytes_per_token": packed_bytes / tokens_per_page,
    }


if HAVE_VLLM:  # pragma: no cover - requires a vLLM install

    def make_kv_cache_specs(
        num_kv_heads: int,
        dtype: str,
        exact_block_size: int = 16,
        exact_dtype: Optional[torch.dtype] = None,
        tail_dtype: Optional[str] = None,
    ) -> Tuple[Any, Any]:
        """(packed full-attention spec, recent-tail spec) for the V1 cache manager.

        The recent 64-token tail defaults to exact BF16, or FP8 (`tail_dtype="fp8"`)
        for high-concurrency 70B+ serving (`k_tail` halved, Theorem 9a).
        Compatible with both legacy `FullAttentionSpec`/`SlidingWindowSpec` and
        vLLM 0.36+ unified `AttentionSpec` (#506 P1).
        """
        import dataclasses as _dc
        import inspect as _inspect

        def _spec_fields(cls_obj: Any) -> set[str]:
            if _dc.is_dataclass(cls_obj):
                return {f.name for f in _dc.fields(cls_obj)}
            try:
                return set(_inspect.signature(cls_obj).parameters)
            except (ValueError, TypeError):
                return set()

        h = handler_for(dtype)
        resolved_tail = resolve_tail_dtype(tail_dtype)
        geom = page_geometry(num_kv_heads, dtype, tail_dtype=resolved_tail)
        resolved_torch_tail = (
            tail_torch_dtype(resolved_tail) if exact_dtype is None else exact_dtype
        )
        blk_sz = int(geom["block_size"])
        hd = int(h.cfg.head_dim)
        packed_fields = _spec_fields(FullAttentionSpec)
        packed_kw: Dict[str, Any] = {
            "block_size": blk_sz,
            "num_kv_heads": int(num_kv_heads),
            "head_size": hd,
            "dtype": PACKED_TORCH_DTYPE,
        }
        if not packed_fields or "head_size_v" in packed_fields:
            packed_kw["head_size_v"] = hd
        padded_bytes = int(geom["page_bytes_padded"])
        if "state_content_bytes" in packed_fields:
            denom = max(1, blk_sz * max(1, int(num_kv_heads)))
            slot_b = max(1, math.ceil(float(geom["packed_bytes"]) / float(denom)))
            packed_kw["state_content_bytes"] = slot_b
            padded_bytes = max(padded_bytes, slot_b * denom)
        if not packed_fields or "page_size_padded" in packed_fields:
            packed_kw["page_size_padded"] = padded_bytes
        packed_spec = FullAttentionSpec(**packed_kw)

        tail_fields = _spec_fields(SlidingWindowSpec)
        tail_kw: Dict[str, Any] = {
            "block_size": int(exact_block_size),
            "num_kv_heads": int(num_kv_heads),
            "head_size": hd,
            "dtype": resolved_torch_tail,
        }
        if not tail_fields or "head_size_v" in tail_fields:
            tail_kw["head_size_v"] = hd
        if not tail_fields or "sliding_window" in tail_fields:
            tail_kw["sliding_window"] = (
                int(geom["sub_block_size"]) + _cfg_exact_tail(h.cfg) + 256
            )
        tail_spec = SlidingWindowSpec(**tail_kw)
        return packed_spec, tail_spec

    class ManifoldKVAttentionBackend(AttentionBackend):  # type: ignore[misc]
        """V1 attention backend stub for the packed ManifoldKV page format.

        Present so `--attention-backend MANIFOLD_KV` can resolve; the forward pass
        is dispatched to `manifold_kv.kernels`.
        """

        @staticmethod
        def get_name() -> str:
            return "MANIFOLD_KV"

        @classmethod
        def get_supported_head_sizes(cls) -> List[int]:
            return [64, 128, 256, 512]

        @staticmethod
        def get_builder_cls() -> Any:
            return None

        @classmethod
        def get_supported_kernel_block_sizes(cls, kv_cache_spec: Any = None) -> List[Any]:
            if MultipleOf is None:  # pragma: no cover - defensive
                return []
            return [MultipleOf(SUB_BLOCKS_PER_PAGE * 64)]

else:

    def make_kv_cache_specs(*args: Any, **kwargs: Any) -> Any:  # noqa: D103
        raise RuntimeError(
            "make_kv_cache_specs() needs vLLM installed: pip install 'gigakv[vllm]'"
        )

    ManifoldKVAttentionBackend = None  # type: ignore[assignment]


__all__ = [
    "HAVE_VLLM",
    "VLLM_IMPORT_ERROR",
    "PACKED_TORCH_DTYPE",
    "SUB_BLOCKS_PER_PAGE",
    "DEFAULT_NUM_EXACT_SINKS",
    "DEFAULT_EXACT_TAIL",
    "SUPPORTED_TAIL_DTYPES",
    "TAIL_DTYPE_ENV_VAR",
    "resolve_tail_dtype",
    "tail_torch_dtype",
    "tail_blocks_per_seq",
    "net_active_tokens",
    "anchor_page_geometry",
    "nested_page_geometry",
    "TIER_K4V4",
    "TIER_K4V2",
    "TIER_K2V2",
    "ManifoldNestedDemotionController",
    "ManifoldKVDTypeHandler",
    "handler_for",
    "page_geometry",
    "make_kv_cache_specs",
    "ManifoldKVAttentionBackend",
]
