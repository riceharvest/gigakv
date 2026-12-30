# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ManifoldKV-v2 in-tree attention backend for vLLM v1 (CUDA and Intel XPU).

Implements:
  - Planar head-major 64-token DC sub-blocks with FP16 rotated DC means
  - 0-byte sign-bit per-token DC gate packed in bit 15 of the FP16 scale
  - Exact finite-D projection scale s_t* = ||y_t||_2^2 / <q_t, y_t>
  - 0-byte post-RoPE Cauchy-Schwarz preconditioning fused into R_k and R_q
  - Exact BF16 attention-sink preservation for positions 0..3
  - BlockPool-backed 64-token exact BF16 recent-token tail rings
"""

from __future__ import annotations

import contextlib
import os
import weakref
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any, ClassVar

import torch
import torch.nn.functional as F

from vllm.config.cache import CacheDType
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
try:
    from vllm.utils.platform_utils import is_pin_memory_available
except Exception:  # noqa: BLE001

    def is_pin_memory_available() -> bool:
        return torch.cuda.is_available()
from vllm.v1.attention.backend import (
    AttentionCGSupport,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.fa_utils import (
    flash_attn_varlen_func,
    get_flash_attn_version,
    is_flash_attn_varlen_func_available,
)
from vllm.v1.attention.backends.turboquant_attn import (
    _HAS_FLASH_ATTN,
    TurboQuantAttentionBackend,
    TurboQuantAttentionImpl,
    TurboQuantMetadata,
    TurboQuantMetadataBuilder,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from manifold_kv.vllm_ops import (
    HAVE_TRITON as _HAVE_MANIFOLD_TRITON,
)
from manifold_kv.vllm_ops import (
    MANIFOLD_PRESETS,
    NUM_EXACT_SINKS,
    bp_tail_read_slice,
    bp_tail_write_slice,
    build_rht_matrix,
    compute_bp_tail_layout,
    compute_postrope_cs_precond,
    dc_subblock_size,
    find_contiguous_full_subblocks,
    get_lloyd_max_codebook,
    get_manifold_preset,
    manifold_dequant_kv,
    manifold_paged_decode_attention,
    manifold_paged_verify_attention,
    manifold_store,
    manifold_tail_flush_subblock,
    manifold_tail_update_and_flush,
    manifold_unpack_paged_to_bf16,
    prewarm_manifold_device_caches,
    slot_size,
    _is_graph_capturing,
)
from manifold_kv.vllm_ops import (
    MAX_BP_TAIL_BLOCKS as _MAX_BP_TAIL_BLOCKS,
)
from manifold_kv.vllm_ops import (
    TAIL_SUB_BLK as _TAIL_SUB_BLK,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec

logger = init_logger(__name__)

_MANIFOLD_DTYPES: list[CacheDType] = [
    "manifold_2b2b",
    "manifold_s4d_2b2b",
    "manifold_4b4b",
    "manifold_5b5b_fp16",
]
_MAX_SINK_SLOTS = 256
_DEFAULT_TAIL_SLOTS = 32
_LOCAL_TAIL_RING_LEN = 8
_ACTIVE_LAYERS: weakref.WeakSet[Any] = weakref.WeakSet()


@dataclass
class ManifoldMetadata(TurboQuantMetadata):
    """Per-step attention metadata for ManifoldKV-v2 with BlockPool or local tail blocks."""

    tail_slots: int = _DEFAULT_TAIL_SLOTS
    tail_blk_table: torch.Tensor | None = None
    has_spec_decode: bool = False
    use_local_tail: bool = False
    local_tail_cap: int = 0


_SCRATCH_KV: dict[tuple[str, int, int], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_scratch_kv(
    device: torch.device, kv_len: int, Hk: int, D: int
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (str(device), Hk, D)
    pair = _SCRATCH_KV.get(key)
    if pair is None or pair[0].shape[0] < kv_len:
        alloc_len = ((max(kv_len, 8192) + 8191) // 8192) * 8192
        pair = (
            torch.empty((alloc_len, Hk, D), device=device, dtype=torch.bfloat16),
            torch.empty((alloc_len, Hk, D), device=device, dtype=torch.bfloat16),
        )
        _SCRATCH_KV[key] = pair
    return pair[0][:kv_len], pair[1][:kv_len]


class ManifoldAttentionBackend(TurboQuantAttentionBackend):
    """Out-of-tree vLLM v1 backend for ManifoldKV `manifold_*` KV dtypes."""

    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = _MANIFOLD_DTYPES
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16, torch.float16]
    _preset_name: ClassVar[str | None] = None

    @classmethod
    def _resolve_preset_name(cls, spec: AttentionSpec) -> str | None:
        if cls._preset_name is not None:
            return cls._preset_name
        mode = getattr(spec, "kv_quant_mode", None)
        if mode is not None and getattr(mode, "is_manifold", False):
            return mode.name.lower()
        try:
            from vllm.config import get_current_vllm_config

            cfg = get_current_vllm_config()
            cache_dtype = getattr(
                getattr(cfg, "cache_config", None), "cache_dtype", None
            )
            if isinstance(cache_dtype, str) and cache_dtype in MANIFOLD_PRESETS:
                return cache_dtype
        except Exception:
            pass
        return None

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        """Compute exact per-head packed slot size (and BlockPool tail count when
        supported by the host vLLM build)."""
        if spec.state_content_bytes is not None:
            return spec
        if spec.dtype != torch.uint8:
            return spec
        qmode = getattr(spec, "kv_quant_mode", None)
        if qmode is not None and getattr(qmode, "name", "") == "NONE":
            return spec
        preset_name = cls._resolve_preset_name(spec)
        if preset_name is None or preset_name not in MANIFOLD_PRESETS:
            return spec
        eff_block_size = 64 if spec.block_size == 1 else spec.block_size
        ss = slot_size(spec.head_size, preset_name, block_size=eff_block_size)
        if hasattr(spec, "extra_blocks_per_req"):
            has_spec_decode = False
            try:
                from vllm.config import get_current_vllm_config

                cfg = get_current_vllm_config()
                has_spec_decode = getattr(cfg, "speculative_config", None) is not None
            except Exception:
                pass
            extra_blks = (
                compute_bp_tail_layout(spec.block_size, ss, spec.head_size)[0]
                if (spec.block_size >= _TAIL_SUB_BLK and not has_spec_decode)
                else 0
            )
            return replace(spec, state_content_bytes=ss, extra_blocks_per_req=extra_blks)
        return replace(spec, state_content_bytes=ss)

    @staticmethod
    def get_name() -> str:
        return "MANIFOLD_KV"

    @classmethod
    def get_preferred_block_size(cls, default_block_size: int) -> int:
        return max(64, default_block_size)

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [16, 32, MultipleOf(64)]

    @staticmethod
    def get_impl_cls() -> type[ManifoldAttentionImpl]:
        return ManifoldAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[ManifoldAttentionMetadataBuilder]:
        return ManifoldAttentionMetadataBuilder

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype in MANIFOLD_PRESETS

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size in (64, 128, 256, 512)

    @classmethod
    def supports_sink(cls) -> bool:
        return True

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True

    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls) -> bool:
        return False


class ManifoldAttentionMetadataBuilder(TurboQuantMetadataBuilder):
    """Metadata builder for ManifoldKV-v2 with BlockPool-backed tail tables."""

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        max_num_seqs = max(1, int(self.vllm_config.scheduler_config.max_num_seqs))
        self._has_spec_decode = (
            getattr(self.vllm_config, "speculative_config", None) is not None
        )
        self._use_bp_tail = (
            self.kv_cache_spec.block_size >= _TAIL_SUB_BLK
            and getattr(self.kv_cache_spec, "extra_blocks_per_req", 0) > 0
        )
        local_tail_env = os.environ.get("VLLM_MANIFOLD_LOCAL_TAIL", "1").strip().lower()
        self._use_local_tail = (
            (not self._use_bp_tail)
            and self.kv_cache_spec.block_size >= _TAIL_SUB_BLK
            and local_tail_env not in ("0", "false", "no")
            and not self._has_spec_decode
        )
        slots_override = os.environ.get("VLLM_MANIFOLD_LOCAL_TAIL_SLOTS", "").strip()
        if slots_override.isdigit() and int(slots_override) > 0:
            self._local_tail_cap = int(slots_override)
        else:
            self._local_tail_cap = max(16, max_num_seqs + 16)
        self._tail_slots = max(max_num_seqs + 16, self._local_tail_cap)
        self._local_tail_lru: OrderedDict[int, int] = OrderedDict()
        self._local_tail_free: list[int] = list(range(self._local_tail_cap, 0, -1))
        comp_cfg = getattr(self.vllm_config, "compilation_config", None)
        max_cg = int(getattr(comp_cfg, "max_cudagraph_capture_size", 0) or 0)
        cg_sizes = getattr(comp_cfg, "cudagraph_capture_sizes", None)
        if cg_sizes:
            max_cg = max(max_cg, max(int(x) for x in cg_sizes))
        buf_cap = max(self._tail_slots + 64, max_cg, 512)
        self._bp_tail_blk_table = torch.zeros(
            (buf_cap, _MAX_BP_TAIL_BLOCKS), device=self.device, dtype=torch.int32
        )
        pin = is_pin_memory_available()
        self._local_tail_cpu_ring = [
            torch.zeros((buf_cap, 2), dtype=torch.int32, pin_memory=pin)
            for _ in range(_LOCAL_TAIL_RING_LEN)
        ]
        self._local_tail_ring_idx = 0
        self._in_cg_capture = False

    @classmethod
    def get_cudagraph_support(
        cls, vllm_config: Any, kv_cache_spec: KVCacheSpec
    ) -> AttentionCGSupport:
        if getattr(vllm_config, "speculative_config", None) is not None:
            return AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
        return cls._cudagraph_support

    def _ensure_tail_buf(self, num_reqs: int) -> None:
        if num_reqs > self._bp_tail_blk_table.shape[0]:
            cap = num_reqs + 64
            logger.warning(
                "ManifoldKV resizing _bp_tail_blk_table from %d to %d; "
                "captured CUDA graphs may hold stale pointers if capture already ran.",
                self._bp_tail_blk_table.shape[0],
                cap,
            )
            self._bp_tail_blk_table = torch.zeros(
                (cap, _MAX_BP_TAIL_BLOCKS),
                device=self.device,
                dtype=torch.int32,
            )
            pin = is_pin_memory_available()
            self._local_tail_cpu_ring = [
                torch.zeros((cap, 2), dtype=torch.int32, pin_memory=pin)
                for _ in range(_LOCAL_TAIL_RING_LEN)
            ]
            self._local_tail_ring_idx = 0

    def _alloc_local_tail_slot(
        self, phys_blk: int, protected: set[int] | None = None
    ) -> int:
        if phys_blk <= 0:
            return 0
        slot = self._local_tail_lru.get(phys_blk)
        if slot is not None:
            self._local_tail_lru.move_to_end(phys_blk)
            return slot
        if self._local_tail_free:
            slot = self._local_tail_free.pop()
        else:
            evict_key: int | None = None
            for k in self._local_tail_lru:
                if protected is None or k not in protected:
                    evict_key = k
                    break
            if evict_key is None:
                return 0
            slot = self._local_tail_lru.pop(evict_key)
        self._local_tail_lru[phys_blk] = slot
        return slot

    def _reset_warmup_state_for_capture(self) -> None:
        if _is_graph_capturing(self.device):
            return
        self._local_tail_lru.clear()
        self._local_tail_free = list(range(self._local_tail_cap, 0, -1))
        for layer in list(_ACTIVE_LAYERS):
            b2s = getattr(layer, "_mkv_blk_to_sink", None)
            if (
                b2s is not None
                and b2s.device.type == self.device.type
                and (self.device.index is None or b2s.device.index == self.device.index)
            ):
                b2s.fill_(-1)
                sink_map = getattr(layer, "_mkv_blk_to_sink_map", None)
                if isinstance(sink_map, dict):
                    sink_map.clear()
                owner = getattr(layer, "_mkv_sink_owner", None)
                if isinstance(owner, list):
                    for i in range(len(owner)):
                        owner[i] = -1
                layer._mkv_sink_cursor = 0

    def _make_metadata(
        self,
        cam: CommonAttentionMetadata,
        num_decodes: int,
        num_decode_tokens: int,
        tail_blk_table: torch.Tensor | None,
    ) -> ManifoldMetadata:
        return ManifoldMetadata(
            seq_lens=cam.seq_lens,
            slot_mapping=cam.slot_mapping,
            block_table=cam.block_table_tensor,
            query_start_loc=cam.query_start_loc,
            num_actual_tokens=cam.num_actual_tokens,
            max_query_len=cam.max_query_len,
            max_seq_len=cam.max_seq_len,
            is_prefill=(cam.max_query_len > 1),
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            query_start_loc_cpu=cam.query_start_loc_cpu,
            seq_lens_cpu=cam.seq_lens_cpu_upper_bound,
            tail_slots=self._tail_slots,
            tail_blk_table=tail_blk_table,
            has_spec_decode=self._has_spec_decode,
            use_local_tail=self._use_local_tail,
            local_tail_cap=self._local_tail_cap,
        )

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> ManifoldMetadata:
        if not self._in_cg_capture:
            self._reset_warmup_state_for_capture()
            self._in_cg_capture = True
        cam = common_attn_metadata
        assert self.reorder_batch_threshold is not None
        num_decodes, _, num_decode_tokens, _ = split_decodes_and_prefills(
            cam, decode_threshold=self.reorder_batch_threshold
        )
        num_reqs = int(cam.seq_lens.shape[0])
        self._ensure_tail_buf(num_reqs)
        self._bp_tail_blk_table[:num_reqs].zero_()
        cam.seq_lens.fill_(1)
        bp_view = (
            self._bp_tail_blk_table[:num_reqs]
            if (self._use_bp_tail or self._use_local_tail)
            else None
        )
        return self._make_metadata(cam, num_decodes, num_decode_tokens, bp_view)

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        self._in_cg_capture = False
        cam = common_attn_metadata
        assert self.reorder_batch_threshold is not None
        num_decodes, _, num_decode_tokens, _ = split_decodes_and_prefills(
            cam, decode_threshold=self.reorder_batch_threshold
        )
        num_reqs = int(cam.seq_lens.shape[0])
        bp_view: torch.Tensor | None = None
        src = getattr(cam, "tail_block_table", None)
        if self._use_bp_tail:
            self._ensure_tail_buf(num_reqs)
            bp_view = self._bp_tail_blk_table[:num_reqs]
            bp_view.zero_()
            if src is not None and num_reqs > 0:
                r_n = min(num_reqs, src.shape[0])
                c_n = min(_MAX_BP_TAIL_BLOCKS, src.shape[1])
                bp_view[:r_n, :c_n].copy_(src[:r_n, :c_n], non_blocking=True)
        elif self._use_local_tail:
            self._ensure_tail_buf(num_reqs)
            bp_view = self._bp_tail_blk_table[:num_reqs]
            r_n = min(num_reqs, cam.block_table_tensor.shape[0])
            if r_n > 0 and cam.block_table_tensor.shape[1] > 0:
                bs = self.kv_cache_spec.block_size
                max_b = cam.block_table_tensor.shape[1]
                sl_g = cam.seq_lens[:r_n]
                valid_sl = sl_g > 0
                cur_idx = (
                    ((sl_g - 1).clamp_min(0) // bs).to(torch.int64).clamp(0, max_b - 1)
                )
                req_need_prev: list[bool] | None = None
                prev_idx_t: torch.Tensor | None = None
                if cam.max_query_len > 1:
                    qsl_c = cam.query_start_loc_cpu
                    sl_c = cam.seq_lens_cpu_upper_bound
                    if qsl_c is not None and sl_c is not None:
                        q_lens = (qsl_c[1 : r_n + 1] - qsl_c[:r_n]).tolist()
                        sl_list = sl_c[:r_n].tolist()
                        req_need_prev = [
                            (sl_list[r] - q_lens[r]) > 0
                            and ((sl_list[r] - q_lens[r]) & 63) != 0
                            for r in range(r_n)
                        ]
                        if any(req_need_prev):
                            prev_idx_t = torch.tensor(
                                [
                                    min(
                                        max_b - 1,
                                        max(0, (sl_list[r] - q_lens[r] - 1) // bs),
                                    )
                                    for r in range(r_n)
                                ],
                                device=cam.block_table_tensor.device,
                                dtype=torch.int64,
                            )
                if prev_idx_t is not None:
                    both_idx = torch.stack([cur_idx, prev_idx_t], dim=1)
                    both_blks = cam.block_table_tensor[:r_n].gather(1, both_idx)
                    both_blks = torch.where(
                        valid_sl.unsqueeze(1), both_blks, torch.zeros_like(both_blks)
                    )
                    both_list = both_blks.tolist()
                    cur_blks = [int(row[0]) for row in both_list]
                    prev_blks = [
                        int(both_list[r][1])
                        if (req_need_prev is not None and req_need_prev[r])
                        else 0
                        for r in range(r_n)
                    ]
                else:
                    cur_t = cam.block_table_tensor[:r_n].gather(
                        1, cur_idx.unsqueeze(1)
                    ).squeeze(1)
                    cur_t = torch.where(valid_sl, cur_t, torch.zeros_like(cur_t))
                    cur_blks = [int(x) for x in cur_t.tolist()]
                    prev_blks = None

                # Protect and touch all active keys first so nothing in this batch is evicted
                protected: set[int] = set()
                for b in cur_blks:
                    if b > 0:
                        protected.add(b)
                        if b in self._local_tail_lru:
                            self._local_tail_lru.move_to_end(b)
                if prev_blks is not None:
                    for b in prev_blks:
                        if b > 0:
                            protected.add(b)
                            if b in self._local_tail_lru:
                                self._local_tail_lru.move_to_end(b)
                cpu_buf = self._local_tail_cpu_ring[self._local_tail_ring_idx]
                self._local_tail_ring_idx = (self._local_tail_ring_idx + 1) & (
                    _LOCAL_TAIL_RING_LEN - 1
                )
                cpu_view = cpu_buf[:num_reqs]
                cpu_np = cpu_view.numpy()
                for r in range(r_n):
                    cpu_np[r, 0] = self._alloc_local_tail_slot(
                        cur_blks[r], protected=protected
                    )
                    cpu_np[r, 1] = (
                        self._alloc_local_tail_slot(prev_blks[r], protected=protected)
                        if (prev_blks is not None and prev_blks[r] > 0)
                        else 0
                    )
                if r_n < num_reqs:
                    cpu_np[r_n:num_reqs, :] = 0
                bp_view.zero_()
                bp_view[:, :2].copy_(cpu_view, non_blocking=cpu_buf.is_pinned())
            else:
                bp_view.zero_()
        return self._make_metadata(cam, num_decodes, num_decode_tokens, bp_view)

    def _reserve_workspace(self) -> None:
        sched_cfg = self.vllm_config.scheduler_config
        cache_cfg = self.vllm_config.cache_config
        model_cfg = self.vllm_config.model_config
        can_continuation = (
            sched_cfg.enable_chunked_prefill
            or cache_cfg.enable_prefix_caching
            or getattr(self.vllm_config, "speculative_config", None) is not None
        )
        if (
            can_continuation
            and is_flash_attn_varlen_func_available()
            and model_cfg.max_model_len > 0
        ):
            bs = self.kv_cache_spec.block_size
            alloc_len = ((model_cfg.max_model_len + bs - 1) // bs) * bs
            _get_scratch_kv(
                self.device,
                alloc_len,
                self.kv_cache_spec.num_kv_heads,
                self.kv_cache_spec.head_size,
            )


class ManifoldAttentionImpl(TurboQuantAttentionImpl):
    """Full ManifoldKV-v2 attention implementation (CUDA and Intel XPU)."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16, torch.float16]

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "manifold_5b5b_fp16",
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        **kwargs,
    ):
        if logits_soft_cap is not None:
            raise NotImplementedError(
                "ManifoldAttentionImpl does not support logits_soft_cap."
            )
        if alibi_slopes is not None:
            raise NotImplementedError(
                "ManifoldAttentionImpl does not support alibi_slopes."
            )
        if head_size not in (64, 128, 256, 512):
            raise ValueError(
                f"ManifoldAttentionImpl requires head_size in (64, 128, 256, 512), got {head_size}"  # noqa: E501
            )
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = scale
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.num_kv_groups = num_heads // self.num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.preset = get_manifold_preset(kv_cache_dtype)
        self.sliding_window = sliding_window
        self.sinks = kwargs.get("sinks")
        self.fa_version = get_flash_attn_version(head_size=head_size)

    def _ensure_on_device(
        self,
        layer: Any,
        device: torch.device | str,
        tail_slots: int = _DEFAULT_TAIL_SLOTS,
        num_blocks: int = 0,
        use_local_tail: bool = False,
        local_tail_cap: int = 0,
    ) -> None:
        dev = torch.device(device)
        with contextlib.suppress(TypeError):
            _ACTIVE_LAYERS.add(layer)
        eff_tail_slots = int(tail_slots)
        if eff_tail_slots <= _DEFAULT_TAIL_SLOTS:
            try:
                from vllm.config import get_current_vllm_config

                cfg = get_current_vllm_config()
                cfg_seqs = int(getattr(getattr(cfg, "scheduler_config", None), "max_num_seqs", 0) or 0)
                if cfg_seqs > 0:
                    eff_tail_slots = max(eff_tail_slots, cfg_seqs + 16)
            except Exception:
                pass
        n_loc_req = max(
            16, int(local_tail_cap) if local_tail_cap > 0 else eff_tail_slots
        )
        if hasattr(layer, "_tq_cached"):
            if num_blocks > 0 and self.sinks is None:
                self._ensure_sink_map(layer, num_blocks, dev)
            if use_local_tail:
                cur_loc = getattr(layer, "_mkv_local_tail_kv", None)
                if cur_loc is None or (
                    cur_loc.shape[0] < n_loc_req + 1 and not _is_graph_capturing(dev)
                ):
                    layer._mkv_local_tail_kv = torch.zeros(
                        (
                            n_loc_req + 1,
                            _TAIL_SUB_BLK * 2 * self.num_kv_heads * self.head_size,
                        ),
                        device=dev,
                        dtype=torch.bfloat16,
                    )
            return
        self.preset = get_manifold_preset(
            self.kv_cache_dtype,
            is_hybrid=bool(getattr(layer, "_mkv_is_hybrid", False)),
        )
        D = self.head_size
        R = build_rht_matrix(D, dev)
        layer._tq_PiT = R
        layer._tq_Pi = R
        layer._tq_centroids = get_lloyd_max_codebook(self.preset.k_bits, dev)[0]

        qk_norm = getattr(layer, "_mkv_qk_norm", None)
        if qk_norm is not None:
            is_neox = bool(getattr(layer, "_mkv_qk_norm_neox", True))
            if len(qk_norm) >= 4:
                kw, qw, rotary_dim, is_neox = qk_norm[:4]
            else:
                kw, qw, rotary_dim = qk_norm
            d_q, d_k_inv = compute_postrope_cs_precond(
                kw.to(dev), qw.to(dev), rotary_dim, is_neox_style=bool(is_neox)
            )
            layer._mkv_R_k = (d_k_inv.unsqueeze(1) * R).contiguous()
            layer._mkv_R_q = (d_q.unsqueeze(1) * R).contiguous()
        else:
            layer._mkv_R_k = R
            layer._mkv_R_q = R
        layer._mkv_R_k_bf16 = layer._mkv_R_k.to(torch.bfloat16).contiguous()
        layer._mkv_R_q_bf16 = layer._mkv_R_q.to(torch.bfloat16).contiguous()
        layer._mkv_R_v_bf16 = R.to(torch.bfloat16).contiguous()
        layer._mkv_R_vT_bf16 = R.T.to(torch.bfloat16).contiguous()
        prewarm_manifold_device_caches(
            dev, self.preset, R, layer._mkv_R_k, layer._mkv_R_q
        )
        layer._mkv_prefill_rot = None
        layer._mkv_blk_to_sink_map = {}

        if use_local_tail:
            layer._mkv_local_tail_kv = torch.zeros(
                (n_loc_req + 1, _TAIL_SUB_BLK * 2 * self.num_kv_heads * D),
                device=dev,
                dtype=torch.bfloat16,
            )
        else:
            layer._mkv_local_tail_kv = None

        if self.sinks is None:
            n_sink_slots = max(256, min(2048, eff_tail_slots))
            layer._mkv_sink_slots = n_sink_slots
            layer._mkv_sink_k = torch.zeros(
                (n_sink_slots, NUM_EXACT_SINKS, self.num_kv_heads, D),
                device=dev,
                dtype=torch.bfloat16,
            )
            layer._mkv_sink_v = torch.zeros(
                (n_sink_slots, NUM_EXACT_SINKS, self.num_kv_heads, D),
                device=dev,
                dtype=torch.bfloat16,
            )
            layer._mkv_blk_to_sink = None
            layer._mkv_sink_owner = [-1] * n_sink_slots
            layer._mkv_sink_cursor = 0
            if num_blocks > 0:
                self._ensure_sink_map(layer, num_blocks, dev)
        else:
            layer._mkv_sink_slots = 0
            layer._mkv_sink_k = None
            layer._mkv_sink_v = None
            layer._mkv_blk_to_sink = None
        layer._tq_cached = True

    def _ensure_sink_map(
        self, layer: Any, num_blocks: int, device: torch.device
    ) -> None:
        if self.sinks is not None or layer is None:
            return
        if not hasattr(layer, "_mkv_blk_to_sink_map"):
            layer._mkv_blk_to_sink_map = {}
        b2s = getattr(layer, "_mkv_blk_to_sink", None)
        if b2s is None or b2s.shape[0] < num_blocks:
            # Pre-allocate generous fixed capacity so extensible KV cache growth
            # does not reallocate and invalidate pointers captured in CUDA graphs.
            cap = max(num_blocks, 262144)
            if b2s is not None:
                logger.warning(
                    "ManifoldKV reallocating _mkv_blk_to_sink from %d to %d; "
                    "captured CUDA graphs may hold stale pointers if capture already ran.",
                    b2s.shape[0],
                    cap,
                )
            new_b2s = torch.full((cap,), -1, device=device, dtype=torch.int32)
            if b2s is not None:
                new_b2s[: b2s.shape[0]].copy_(b2s)
            layer._mkv_blk_to_sink = new_b2s

    def _evict_sink_block(self, layer: Any, phys_blk0: int) -> None:
        b2s = getattr(layer, "_mkv_blk_to_sink", None)
        sink_map: dict[int, int] | None = getattr(layer, "_mkv_blk_to_sink_map", None)
        if b2s is not None and 0 <= phys_blk0 < b2s.shape[0]:
            old_slot = sink_map.pop(phys_blk0, -1) if sink_map is not None else -1
            b2s[phys_blk0] = -1
            owner = getattr(layer, "_mkv_sink_owner", None)
            if isinstance(owner, list) and 0 <= old_slot < len(owner) and owner[old_slot] == phys_blk0:
                owner[old_slot] = -1

    def _alloc_sink_slot(self, layer: Any, phys_blk0: int) -> int:
        b2s = layer._mkv_blk_to_sink
        if b2s is None or phys_blk0 < 0 or phys_blk0 >= b2s.shape[0]:
            return -1
        sink_map: dict[int, int] = layer._mkv_blk_to_sink_map
        s_slot = sink_map.get(phys_blk0, -1)
        if s_slot < 0:
            n_sink_slots = int(getattr(layer, "_mkv_sink_slots", _MAX_SINK_SLOTS))
            s_slot = layer._mkv_sink_cursor
            layer._mkv_sink_cursor = (s_slot + 1) % n_sink_slots
            old_blk = layer._mkv_sink_owner[s_slot]
            if 0 <= old_blk < b2s.shape[0]:
                b2s[old_blk] = -1
                sink_map.pop(old_blk, None)
            layer._mkv_sink_owner[s_slot] = phys_blk0
            sink_map[phys_blk0] = s_slot
            b2s[phys_blk0] = s_slot
        return s_slot

    def _save_exact_sinks_batch(
        self,
        layer: Any,
        items: list[tuple[int, int, int, int]],
        key: torch.Tensor,
        value: torch.Tensor,
        num_blocks: int,
    ) -> None:
        if not items or self.sinks is not None or layer is None:
            return
        self._ensure_sink_map(layer, num_blocks, key.device)
        slots = [self._alloc_sink_slot(layer, blk0) for _, _, _, blk0 in items]
        k_cat = (
            key[items[0][0] : items[0][0] + items[0][2]]
            if len(items) == 1
            else torch.cat([key[s : s + ns] for s, _, ns, _ in items], dim=0)
        )
        v_cat = (
            value[items[0][0] : items[0][0] + items[0][2]]
            if len(items) == 1
            else torch.cat([value[s : s + ns] for s, _, ns, _ in items], dim=0)
        )
        k_rot = torch.matmul(k_cat.float(), layer._mkv_R_k).to(torch.bfloat16)
        v_rot = torch.matmul(v_cat.float(), layer._tq_PiT).to(torch.bfloat16)
        off = 0
        for s_slot, (_, dst_start, ns, _) in zip(slots, items):
            if s_slot >= 0:
                if dst_start == 0 and ns < NUM_EXACT_SINKS:
                    layer._mkv_sink_k[s_slot, ns:].zero_()
                    layer._mkv_sink_v[s_slot, ns:].zero_()
                layer._mkv_sink_k[s_slot, dst_start : dst_start + ns].copy_(
                    k_rot[off : off + ns]
                )
                layer._mkv_sink_v[s_slot, dst_start : dst_start + ns].copy_(
                    v_rot[off : off + ns]
                )
            off += ns

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        """Store compressed K/V into paged cache, skipping redundant decode writes
        when the BlockPool-backed 64-token exact BF16 tail ring is active."""
        N = slot_mapping.shape[0]
        if N <= 0:
            return
        device = key.device
        meta: ManifoldMetadata | None = None
        try:
            raw_meta: Any = get_forward_context().attn_metadata
            lname = getattr(layer, "layer_name", None)
            if isinstance(raw_meta, dict):
                cand = (
                    raw_meta.get(lname)
                    if lname is not None
                    else next(iter(raw_meta.values()), None)
                )
            elif isinstance(raw_meta, list) and raw_meta:
                cand = (
                    raw_meta[0].get(lname)
                    if lname is not None
                    else next(iter(raw_meta[0].values()), None)
                )
            else:
                cand = raw_meta
            if isinstance(cand, ManifoldMetadata):
                meta = cand
        except Exception:  # noqa: BLE001
            meta = None

        self._ensure_on_device(
            layer,
            device,
            tail_slots=meta.tail_slots if meta is not None else _DEFAULT_TAIL_SLOTS,
            num_blocks=kv_cache.shape[0],
            use_local_tail=bool(getattr(meta, "use_local_tail", False)),
            local_tail_cap=int(getattr(meta, "local_tail_cap", 0)),
        )

        block_size = kv_cache.shape[2]
        d = 0
        if (
            meta is not None
            and block_size >= _TAIL_SUB_BLK
            and meta.tail_blk_table is not None
            and not meta.has_spec_decode
        ):
            if not meta.is_prefill:
                return
            d = int(meta.num_decode_tokens)
            if d > 0 and d >= N:
                return

        k = key[d:N].view(N - d, self.num_kv_heads, self.head_size)
        v = value[d:N].view(N - d, self.num_kv_heads, self.head_size)
        sm_slice = slot_mapping[d:N] if d > 0 else slot_mapping
        kv_cache = kv_cache.transpose(1, 2)

        subblock_plan = None
        if meta is not None:
            subblock_plan = getattr(meta, "_mkv_subblock_plan", None)
            if subblock_plan is None:
                sub_blk = dc_subblock_size(block_size)
                n_eff = N - d
                if (
                    sub_blk <= n_eff
                    and (sub_blk & (sub_blk - 1)) == 0
                    and not (
                        sm_slice.is_cuda and torch.cuda.is_current_stream_capturing()
                    )
                ):
                    subblock_plan = find_contiguous_full_subblocks(sm_slice, sub_blk)
                else:
                    subblock_plan = (None, None, None, True)
                meta._mkv_subblock_plan = subblock_plan  # type: ignore[attr-defined]

        need_rot = (
            meta is not None
            and meta.is_prefill
            and meta.max_query_len < meta.max_seq_len
        )
        rot_pair = self._store_kv(
            k,
            v,
            kv_cache,
            sm_slice,
            layer,
            subblock_plan=subblock_plan,
            return_rotated=need_rot,
        )
        layer._mkv_prefill_rot = (
            (rot_pair[0], rot_pair[1], key[d:N].data_ptr(), d)
            if (need_rot and rot_pair is not None)
            else None
        )

    def _store_kv(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        layer: Any,
        contig_hint: bool | None = None,
        return_rotated: bool = False,
        subblock_plan: tuple[
            torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, bool
        ]
        | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        return manifold_store(
            key=key,
            value=value,
            kv_cache=kv_cache,
            slot_mapping=slot_mapping,
            R_mat=layer._tq_PiT,
            preset=self.preset,
            R_k_mat=getattr(layer, "_mkv_R_k", layer._tq_PiT),
            contig_hint=contig_hint,
            return_rotated=return_rotated,
            subblock_plan=subblock_plan,
        )

    def _get_tail_blk0_list(
        self, attn_metadata: TurboQuantMetadata | None, tail_blk_table: torch.Tensor
    ) -> list[int]:
        cached = (
            getattr(attn_metadata, "_mkv_tail_blk0_list", None)
            if attn_metadata is not None
            else None
        )
        if cached is None:
            cached = tail_blk_table[:, 0].tolist()
            if attn_metadata is not None:
                with contextlib.suppress(Exception):
                    attn_metadata._mkv_tail_blk0_list = cached  # type: ignore[attr-defined]
        return cached

    def _overlay_bp_tail(
        self,
        kv_cache: torch.Tensor,
        attn_metadata: TurboQuantMetadata | None,
        req_idx: int,
        cached_len: int,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        layer: Any = None,
    ) -> None:
        tail_blk_table = (
            None
            if getattr(attn_metadata, "has_spec_decode", False)
            else getattr(attn_metadata, "tail_blk_table", None)
        )
        if (
            tail_blk_table is None
            or kv_cache.shape[1] < _TAIL_SUB_BLK
            or cached_len <= 0
            or (cached_len & 63) == 0
            or req_idx >= tail_blk_table.shape[0]
        ):
            return
        use_local = bool(getattr(attn_metadata, "use_local_tail", False))
        tail_kv_buf = (
            getattr(layer, "_mkv_local_tail_kv", None)
            if (use_local and layer is not None)
            else None
        )
        if use_local:
            if tail_kv_buf is None:
                return
            t_row = tail_blk_table[req_idx]
            prev_slot = int(t_row[1].item()) if t_row.numel() > 1 else 0
            row_use = t_row[1:2] if prev_slot > 0 else t_row[0:1]
            if int(row_use[0].item()) <= 0:
                return
            toks_per_blk = _TAIL_SUB_BLK
        else:
            if (
                int(self._get_tail_blk0_list(attn_metadata, tail_blk_table)[req_idx])
                <= 0
            ):
                return
            row_use = tail_blk_table[req_idx]
            _, toks_per_blk = compute_bp_tail_layout(
                kv_cache.shape[1], kv_cache.shape[3], self.head_size
            )
        c_sub = (cached_len - 1) // 64
        c_rem = cached_len & 63
        has_seq_sink = False
        if c_sub == 0 and self.sinks is None and layer is not None:
            sink_k = getattr(layer, "_mkv_sink_k", None)
            sink_map = getattr(layer, "_mkv_blk_to_sink_map", None)
            blk0_list = getattr(attn_metadata, "_mkv_blk0_list", None)
            if sink_k is not None:
                blk0 = (
                    int(blk0_list[req_idx])
                    if (blk0_list is not None and req_idx < len(blk0_list))
                    else (
                        int(attn_metadata.block_table[req_idx, 0].item())
                        if (
                            attn_metadata is not None
                            and attn_metadata.block_table.shape[1] > 0
                        )
                        else -1
                    )
                )
                s_slot = -1
                if sink_map is not None and blk0 >= 0:
                    s_slot = int(sink_map.get(blk0, -1))
                else:
                    b2s = getattr(layer, "_mkv_blk_to_sink", None)
                    if b2s is not None and 0 <= blk0 < b2s.shape[0]:
                        s_slot = int(b2s[blk0].item())
                has_seq_sink = 0 <= s_slot < sink_k.shape[0]
        c0 = 4 if has_seq_sink else 0
        if c_rem <= c0 or toks_per_blk <= 0:
            return
        t_start = c_sub * 64
        if k_buf.dtype == torch.bfloat16:
            bp_tail_read_slice(
                kv_cache,
                row_use,
                c0,
                c_rem,
                k_buf[t_start + c0 : cached_len],
                v_buf[t_start + c0 : cached_len],
                toks_per_blk,
                tail_kv_buf=tail_kv_buf,
            )
        else:
            kt = torch.empty(
                (c_rem - c0, self.num_kv_heads, self.head_size),
                device=k_buf.device,
                dtype=torch.bfloat16,
            )
            vt = torch.empty_like(kt)
            if bp_tail_read_slice(
                kv_cache,
                row_use,
                c0,
                c_rem,
                kt,
                vt,
                toks_per_blk,
                tail_kv_buf=tail_kv_buf,
            ):
                k_buf[t_start + c0 : cached_len].copy_(kt.to(k_buf.dtype))
                v_buf[t_start + c0 : cached_len].copy_(vt.to(v_buf.dtype))

    def _update_prefill_tail(
        self,
        layer: Any,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TurboQuantMetadata,
        qsl: list[int],
        seq_lens_list: list[int],
        R: torch.Tensor,
        req_indices: list[int] | None = None,
        skip_reqs: set[int] | None = None,
    ) -> None:
        """Populate/flush the BlockPool-backed 64-token BF16 tail after prefill."""
        tail_blk_table = getattr(attn_metadata, "tail_blk_table", None)
        if (
            layer is None
            or tail_blk_table is None
            or kv_cache.shape[1] < _TAIL_SUB_BLK
            or getattr(attn_metadata, "has_spec_decode", False)
        ):
            return
        block_size = kv_cache.shape[1]
        num_reqs = len(qsl) - 1
        target_reqs = [
            r
            for r in (req_indices if req_indices is not None else range(num_reqs))
            if skip_reqs is None or r not in skip_reqs
        ]
        if not target_reqs:
            return
        has_any_tail = any(
            (qsl[r + 1] - qsl[r]) > 0
            and (
                (
                    (seq_lens_list[r] - (qsl[r + 1] - qsl[r])) > 0
                    and ((seq_lens_list[r] - (qsl[r + 1] - qsl[r])) & 63) != 0
                )
                or (
                    (seq_lens_list[r] & 63) != 0
                    and (qsl[r + 1] - qsl[r]) >= (seq_lens_list[r] & 63)
                )
            )
            for r in target_reqs
        )
        if not has_any_tail:
            return
        use_local = bool(getattr(attn_metadata, "use_local_tail", False))
        tail_kv_buf = (
            getattr(layer, "_mkv_local_tail_kv", None) if use_local else None
        )
        if use_local:
            if tail_kv_buf is None:
                return
            k_tail, toks_per_blk = 1, _TAIL_SUB_BLK
        else:
            k_tail, toks_per_blk = compute_bp_tail_layout(
                block_size, kv_cache.shape[3], self.head_size
            )
        if k_tail <= 0 or toks_per_blk <= 0:
            return
        R_v_bf16 = getattr(layer, "_mkv_R_v_bf16", None)
        if R_v_bf16 is None:
            R_v_bf16 = R.to(device=key.device, dtype=torch.bfloat16)
        R_k_bf16 = getattr(layer, "_mkv_R_k_bf16", None)
        if R_k_bf16 is None:
            R_k_bf16 = getattr(layer, "_mkv_R_k", R).to(
                device=key.device, dtype=torch.bfloat16
            )
        t_blk0_list = self._get_tail_blk0_list(attn_metadata, tail_blk_table)

        for r in target_reqs:
            if r >= len(t_blk0_list) or t_blk0_list[r] <= 0:
                continue
            s, e = qsl[r], qsl[r + 1]
            q_len = e - s
            if q_len <= 0:
                continue
            t_row = tail_blk_table[r]
            kv_len = seq_lens_list[r]
            cached_len = kv_len - q_len

            if cached_len > 0 and (cached_len & 63) != 0:
                c_sub = (cached_len - 1) // 64
                c_rem = cached_len & 63
                need = 64 - c_rem
                take = min(need, q_len)
                k_add = torch.matmul(key[s : s + take].to(torch.bfloat16), R_k_bf16)
                v_add = torch.matmul(value[s : s + take].to(torch.bfloat16), R_v_bf16)
                prev_row = (
                    t_row[1:2]
                    if (use_local and t_row.numel() > 1 and int(t_row[1].item()) > 0)
                    else (t_row[0:1] if use_local else t_row)
                )
                bp_tail_write_slice(
                    kv_cache,
                    prev_row,
                    c_rem,
                    k_add,
                    v_add,
                    toks_per_blk,
                    tail_kv_buf=tail_kv_buf,
                )
                if take == need:
                    manifold_tail_flush_subblock(
                        kv_cache=kv_cache,
                        block_table_row=attn_metadata.block_table[r],
                        completed_seq_len=(c_sub + 1) * 64,
                        preset=self.preset,
                        head_dim=self.head_size,
                        tail_blk_row=prev_row,
                        tail_kv_buf=tail_kv_buf,
                    )
                else:
                    continue

            rem = kv_len & 63
            if rem > 0 and q_len >= rem:
                k_tail_s = torch.matmul(key[e - rem : e].to(torch.bfloat16), R_k_bf16)
                v_tail_s = torch.matmul(value[e - rem : e].to(torch.bfloat16), R_v_bf16)
                cur_row = t_row[0:1] if use_local else t_row
                bp_tail_write_slice(
                    kv_cache,
                    cur_row,
                    0,
                    k_tail_s,
                    v_tail_s,
                    toks_per_blk,
                    tail_kv_buf=tail_kv_buf,
                )

    def forward(
        self,
        layer: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TurboQuantMetadata,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_tokens = query.shape[0]
        if output is None:
            output = torch.zeros(
                num_tokens,
                self.num_heads * self.head_size,
                dtype=query.dtype,
                device=query.device,
            )
        if attn_metadata is None:
            return output.fill_(0)

        kv_cache = kv_cache.transpose(1, 2)
        N = attn_metadata.num_actual_tokens
        if N <= 0:
            return output.fill_(0)

        q = query[:N].view(N, self.num_heads, self.head_size)
        k = key[:N].view(N, self.num_kv_heads, self.head_size)
        v = value[:N].view(N, self.num_kv_heads, self.head_size)

        meta_tail_slots = getattr(attn_metadata, "tail_slots", _DEFAULT_TAIL_SLOTS)
        has_spec = getattr(attn_metadata, "has_spec_decode", False)
        use_local = bool(getattr(attn_metadata, "use_local_tail", False))
        local_tail_cap = int(getattr(attn_metadata, "local_tail_cap", 0))
        self._ensure_on_device(
            layer,
            q.device,
            tail_slots=meta_tail_slots,
            num_blocks=kv_cache.shape[0],
            use_local_tail=use_local,
            local_tail_cap=local_tail_cap,
        )
        Pi, PiT, centroids = layer._tq_Pi, layer._tq_PiT, layer._tq_centroids

        num_decodes = attn_metadata.num_decodes
        num_decode_tokens = attn_metadata.num_decode_tokens

        if not attn_metadata.is_prefill:
            layer._mkv_prefill_rot = None
            attn_out = self._decode_attention(
                q, kv_cache, attn_metadata, Pi, centroids, PiT, layer, key=k, value=v
            )
        elif num_decodes == 0:
            attn_out = self._prefill_attention(
                q, k, v, kv_cache, attn_metadata, Pi, centroids, PiT, layer=layer
            )
        else:
            attn_out = torch.empty(
                N, self.num_heads, self.head_size, device=q.device, dtype=q.dtype
            )
            t_bpt = getattr(attn_metadata, "tail_blk_table", None)
            decode_meta = ManifoldMetadata(
                seq_lens=attn_metadata.seq_lens[:num_decodes],
                slot_mapping=attn_metadata.slot_mapping[:num_decode_tokens],
                block_table=attn_metadata.block_table[:num_decodes],
                query_start_loc=attn_metadata.query_start_loc[: num_decodes + 1],
                num_actual_tokens=num_decode_tokens,
                max_query_len=1,
                max_seq_len=attn_metadata.max_seq_len,
                is_prefill=False,
                tail_slots=meta_tail_slots,
                tail_blk_table=t_bpt[:num_decodes] if t_bpt is not None else None,
                has_spec_decode=has_spec,
                use_local_tail=use_local,
                local_tail_cap=local_tail_cap,
            )
            attn_out[:num_decode_tokens] = self._decode_attention(
                q[:num_decode_tokens],
                kv_cache,
                decode_meta,
                Pi,
                centroids,
                PiT,
                layer,
                key=k[:num_decode_tokens],
                value=v[:num_decode_tokens],
            )

            prefill_max_seq = (
                int(attn_metadata.seq_lens_cpu[num_decodes:].max())
                if attn_metadata.seq_lens_cpu is not None
                else attn_metadata.max_seq_len
            )
            prefill_meta = ManifoldMetadata(
                seq_lens=attn_metadata.seq_lens[num_decodes:],
                slot_mapping=attn_metadata.slot_mapping[num_decode_tokens:N],
                block_table=attn_metadata.block_table[num_decodes:],
                query_start_loc=attn_metadata.query_start_loc[num_decodes:]
                - num_decode_tokens,
                num_actual_tokens=N - num_decode_tokens,
                max_query_len=attn_metadata.max_query_len,
                max_seq_len=prefill_max_seq,
                is_prefill=True,
                query_start_loc_cpu=(
                    attn_metadata.query_start_loc_cpu[num_decodes:] - num_decode_tokens
                    if attn_metadata.query_start_loc_cpu is not None
                    else None
                ),
                seq_lens_cpu=(
                    attn_metadata.seq_lens_cpu[num_decodes:]
                    if attn_metadata.seq_lens_cpu is not None
                    else None
                ),
                tail_slots=meta_tail_slots,
                tail_blk_table=t_bpt[num_decodes:] if t_bpt is not None else None,
                has_spec_decode=has_spec,
                use_local_tail=use_local,
                local_tail_cap=local_tail_cap,
            )
            attn_out[num_decode_tokens:] = self._prefill_attention(
                q[num_decode_tokens:],
                k[num_decode_tokens:],
                v[num_decode_tokens:],
                kv_cache,
                prefill_meta,
                Pi,
                centroids,
                PiT,
                layer=layer,
            )

        if output.ndim == 3:
            output[:N] = attn_out.to(output.dtype)
        else:
            output[:N] = attn_out.reshape(N, self.num_heads * self.head_size).to(
                output.dtype
            )
        return output

    def _decode_attention(
        self,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TurboQuantMetadata,
        Pi: torch.Tensor,
        centroids: torch.Tensor,
        PiT: torch.Tensor | None = None,
        layer: torch.nn.Module | None = None,
        key: torch.Tensor | None = None,
        value: torch.Tensor | None = None,
    ) -> torch.Tensor:
        R = PiT if PiT is not None else Pi
        R_q = getattr(layer, "_mkv_R_q", R) if layer is not None else R
        R_k = getattr(layer, "_mkv_R_k", R) if layer is not None else R
        sink_k = getattr(layer, "_mkv_sink_k", None) if layer is not None else None
        sink_v = getattr(layer, "_mkv_sink_v", None) if layer is not None else None
        blk_to_sink = (
            getattr(layer, "_mkv_blk_to_sink", None) if layer is not None else None
        )
        tail_blk_table = (
            None
            if getattr(attn_metadata, "has_spec_decode", False)
            else getattr(attn_metadata, "tail_blk_table", None)
        )
        tail_kv_buf = (
            getattr(layer, "_mkv_local_tail_kv", None)
            if (
                layer is not None
                and getattr(attn_metadata, "use_local_tail", False)
            )
            else None
        )

        if (
            key is not None
            and value is not None
            and tail_blk_table is not None
            and kv_cache.shape[1] >= _TAIL_SUB_BLK
        ):
            r_v_tail = (
                getattr(layer, "_mkv_R_v_bf16", R)
                if (layer is not None and key.dtype == torch.bfloat16)
                else R
            )
            r_k_tail = (
                getattr(layer, "_mkv_R_k_bf16", R_k)
                if (layer is not None and key.dtype == torch.bfloat16)
                else R_k
            )
            manifold_tail_update_and_flush(
                key=key,
                value=value,
                kv_cache=kv_cache,
                block_table=attn_metadata.block_table,
                seq_lens=attn_metadata.seq_lens,
                R_v=r_v_tail,
                R_k=r_k_tail,
                preset=self.preset,
                tail_blk_table=tail_blk_table,
                blk_to_sink=blk_to_sink,
                sink_k=sink_k,
                sink_v=sink_v,
                tail_kv_buf=tail_kv_buf,
            )

        return manifold_paged_decode_attention(
            query=query,
            kv_cache=kv_cache,
            block_table=attn_metadata.block_table,
            seq_lens=attn_metadata.seq_lens,
            R_mat=R,
            preset=self.preset,
            scale=self.scale,
            sliding_window=self.sliding_window,
            sinks=self.sinks,
            max_seq_len=attn_metadata.max_seq_len,
            R_q_mat=R_q,
            exact_sink_k=sink_k,
            exact_sink_v=sink_v,
            blk_to_sink=blk_to_sink,
            tail_blk_table=tail_blk_table,
            tail_kv_buf=tail_kv_buf,
        )

    def _streaming_tiled_attention(
        self,
        qr: torch.Tensor,
        kv_len: int,
        q_len: int,
        k_source: torch.Tensor | None,
        v_source: torch.Tensor | None,
        kv_cache: torch.Tensor,
        block_table_row: torch.Tensor,
        R: torch.Tensor,
        kv_chunk_tokens: int = 2048,
        q_chunk_tokens: int = 256,
        layer: Any = None,
        attn_metadata: TurboQuantMetadata | None = None,
        req_idx: int = 0,
        cur_k: torch.Tensor | None = None,
        cur_v: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """O(1)-memory tiled online-softmax attention over (q_chunk, kv_chunk)."""
        device = qr.device
        Hq, D = self.num_heads, self.head_size
        Hk, G = self.num_kv_heads, self.num_kv_groups
        sw = (
            self.sliding_window
            if (self.sliding_window is not None and self.sliding_window > 0)
            else 0
        )
        work_dtype = torch.bfloat16 if device.type in ("cuda", "xpu") else torch.float32
        R_q = getattr(layer, "_mkv_R_q", R) if layer is not None else R
        R_k = getattr(layer, "_mkv_R_k", R) if layer is not None else R
        sink_k = getattr(layer, "_mkv_sink_k", None) if layer is not None else None
        sink_v = getattr(layer, "_mkv_sink_v", None) if layer is not None else None
        blk_to_sink = (
            getattr(layer, "_mkv_blk_to_sink", None) if layer is not None else None
        )

        in_rot_space = k_source is None
        if k_source is None:
            q_eff = torch.matmul(qr, R_q.to(device=device, dtype=torch.float32))
            ks_full, vs_full = manifold_dequant_kv(
                kv_cache,
                block_table_row.unsqueeze(0),
                torch.tensor([kv_len], device=device, dtype=torch.int32),
                D,
                R,
                self.preset,
                out_dtype=work_dtype,
                sink_k=sink_k,
                sink_v=sink_v,
                blk_to_sink=blk_to_sink,
                rotated_space=True,
            )
            k_full, v_full = ks_full[0], vs_full[0]
            cached_len = kv_len - q_len
            self._overlay_bp_tail(
                kv_cache, attn_metadata, req_idx, cached_len, k_full, v_full, layer=layer
            )
            if cur_k is not None and cur_v is not None and cached_len >= 0:
                k_full[cached_len:kv_len].copy_(
                    torch.matmul(
                        cur_k.float(), R_k.to(device=device, dtype=torch.float32)
                    ).to(work_dtype)
                )
                v_full[cached_len:kv_len].copy_(
                    torch.matmul(
                        cur_v.float(), R.to(device=device, dtype=torch.float32)
                    ).to(work_dtype)
                )
        else:
            q_eff, k_full, v_full = qr, k_source, v_source

        q_grouped = q_eff.to(work_dtype).transpose(0, 1).view(Hk, G, q_len, D)
        kv_start_global = max(0, kv_len - q_len - sw + 1) if sw > 0 else 0

        if self.sinks is not None:
            m_all = (
                self.sinks.to(device=device, dtype=torch.float32)
                .view(Hk, G, 1)
                .expand(Hk, G, q_len)
                .clone()
            )
            l_all = torch.ones((Hk, G, q_len), device=device, dtype=torch.float32)
        else:
            m_all = torch.full(
                (Hk, G, q_len), float("-inf"), device=device, dtype=torch.float32
            )
            l_all = torch.zeros((Hk, G, q_len), device=device, dtype=torch.float32)
        acc_all = torch.zeros((Hk, G, q_len, D), device=device, dtype=torch.float32)
        q_pos_all = torch.arange(kv_len - q_len, kv_len, device=device)

        for ks in range(kv_start_global, kv_len, kv_chunk_tokens):
            ke = min(ks + kv_chunk_tokens, kv_len)
            kc_t = (
                k_full[ks:ke]
                .to(work_dtype)
                .transpose(0, 1)
                .transpose(1, 2)
                .contiguous()
            )
            vc_t = v_full[ks:ke].to(work_dtype).transpose(0, 1).contiguous()
            k_pos = torch.arange(ks, ke, device=device)

            for qs in range(0, q_len, q_chunk_tokens):
                qe = min(qs + q_chunk_tokens, q_len)
                if kv_len - q_len + qe - 1 < ks:
                    continue
                if sw > 0 and (ke - 1) < (kv_len - q_len + qs - sw + 1):
                    continue
                qc_len = qe - qs
                q_pos = q_pos_all[qs:qe]
                logits = (
                    torch.bmm(
                        q_grouped[:, :, qs:qe, :].reshape(Hk, G * qc_len, D), kc_t
                    )
                    .float()
                    .view(Hk, G, qc_len, ke - ks)
                    * self.scale
                )
                if not (sw <= 0 and (ke - 1) <= (kv_len - q_len + qs)):
                    mask = k_pos[None, :] <= q_pos[:, None]
                    if sw > 0:
                        mask = mask & (k_pos[None, :] >= (q_pos[:, None] - sw + 1))
                    logits = logits.masked_fill(
                        ~mask.view(1, 1, qc_len, ke - ks), float("-inf")
                    )

                m_i = m_all[:, :, qs:qe]
                m_new = torch.maximum(m_i, logits.amax(dim=-1))
                fin = torch.isfinite(m_new)
                alpha = torch.where(fin, torch.exp(m_i - m_new), torch.zeros_like(m_i))
                p = torch.where(
                    fin.unsqueeze(-1),
                    torch.exp(logits - m_new.unsqueeze(-1)),
                    torch.zeros_like(logits),
                )
                l_all[:, :, qs:qe] = l_all[:, :, qs:qe] * alpha + p.sum(dim=-1)
                pv = (
                    torch.bmm(p.to(work_dtype).reshape(Hk, G * qc_len, ke - ks), vc_t)
                    .float()
                    .view(Hk, G, qc_len, D)
                )
                acc_all[:, :, qs:qe, :] = (
                    acc_all[:, :, qs:qe, :] * alpha.unsqueeze(-1) + pv
                )
                m_all[:, :, qs:qe] = m_new

        out = (
            (acc_all / l_all.clamp(min=1e-12).unsqueeze(-1))
            .reshape(Hq, q_len, D)
            .transpose(0, 1)
        )
        if in_rot_space:
            out = torch.matmul(
                out, R.to(device=device, dtype=torch.float32).T.contiguous()
            )
        return out

    def _prefill_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: TurboQuantMetadata,
        Pi: torch.Tensor,
        centroids: torch.Tensor,
        PiT: torch.Tensor | None = None,
        layer: Any = None,
    ) -> torch.Tensor:
        N, Hq, D = query.shape
        Hk = key.shape[1]
        R = PiT if PiT is not None else Pi
        R_q = getattr(layer, "_mkv_R_q", R) if layer is not None else R

        qsl = (
            attn_metadata.query_start_loc_cpu.tolist()
            if attn_metadata.query_start_loc_cpu is not None
            else attn_metadata.query_start_loc.tolist()
        )
        seq_lens_list = (
            attn_metadata.seq_lens_cpu.tolist()
            if attn_metadata.seq_lens_cpu is not None
            else attn_metadata.seq_lens.tolist()
        )
        num_reqs = len(qsl) - 1

        prefill_rot = (
            getattr(layer, "_mkv_prefill_rot", None) if layer is not None else None
        )
        if layer is not None:
            layer._mkv_prefill_rot = None
        if prefill_rot is not None and (
            prefill_rot[2] != key.data_ptr() or prefill_rot[0].shape[0] != N
        ):
            prefill_rot = None

        blk0_list = getattr(attn_metadata, "_mkv_blk0_list", None)
        if blk0_list is None and num_reqs > 0:
            blk0_list = attn_metadata.block_table[:num_reqs, 0].tolist()
            with contextlib.suppress(Exception):
                attn_metadata._mkv_blk0_list = blk0_list  # type: ignore[attr-defined]

        t_bpt_pre_check = (
            None
            if getattr(attn_metadata, "has_spec_decode", False)
            else getattr(attn_metadata, "tail_blk_table", None)
        )
        has_tail_active = (
            t_bpt_pre_check is not None and kv_cache.shape[1] >= _TAIL_SUB_BLK
        )
        if self.sinks is None and layer is not None:
            sink_items: list[tuple[int, int, int, int]] = []
            for r in range(num_reqs):
                q_len_r = qsl[r + 1] - qsl[r]
                if q_len_r <= 0:
                    continue
                kv_len_r = seq_lens_list[r]
                cached_r = kv_len_r - q_len_r
                if 0 <= cached_r < NUM_EXACT_SINKS:
                    blk0 = (
                        int(blk0_list[r])
                        if blk0_list is not None
                        else int(attn_metadata.block_table[r, 0].item())
                    )
                    ns = min(NUM_EXACT_SINKS, kv_len_r) - cached_r
                    if ns > 0:
                        if (
                            cached_r == 0
                            and kv_len_r < NUM_EXACT_SINKS
                            and not has_tail_active
                        ):
                            self._evict_sink_block(layer, blk0)
                        else:
                            sink_items.append((qsl[r], cached_r, ns, blk0))
            if sink_items:
                self._save_exact_sinks_batch(
                    layer, sink_items, key, value, kv_cache.shape[0]
                )

        all_first_chunk = all(
            seq_lens_list[r] == (qsl[r + 1] - qsl[r]) for r in range(num_reqs)
        )
        if (
            _HAS_FLASH_ATTN
            and self.fa_version is not None
            and self.sinks is None
            and (self.sliding_window is None or self.sliding_window <= 0)
            and all_first_chunk
            and D <= 256
        ):
            self._update_prefill_tail(
                layer, key, value, kv_cache, attn_metadata, qsl, seq_lens_list, R
            )
            return self._flash_attn_varlen(
                q=query,
                k=key,
                v=value,
                cu_seqlens_q=attn_metadata.query_start_loc,
                cu_seqlens_k=attn_metadata.query_start_loc,
                max_seqlen_q=attn_metadata.max_query_len,
                max_seqlen_k=attn_metadata.max_query_len,
            )

        output = torch.zeros(N, Hq, D, device=query.device, dtype=query.dtype)
        sw = self.sliding_window
        on_gpu = query.is_cuda or getattr(query, "is_xpu", False)
        can_triton = (
            _HAVE_MANIFOLD_TRITON
            and on_gpu
            and (D & (D - 1)) == 0
            and self.preset.k_bits == self.preset.v_bits
            and (kv_cache.shape[1] % 16 == 0)
        )
        has_fa_varlen = (
            self.fa_version is not None
            and is_flash_attn_varlen_func_available()
            and flash_attn_varlen_func is not None
        )
        sink_k = getattr(layer, "_mkv_sink_k", None) if layer is not None else None
        sink_v = getattr(layer, "_mkv_sink_v", None) if layer is not None else None
        blk_to_sink = (
            getattr(layer, "_mkv_blk_to_sink", None) if layer is not None else None
        )
        sink_map: dict[int, int] | None = (
            getattr(layer, "_mkv_blk_to_sink_map", None) if layer is not None else None
        )

        t_bpt_pre = (
            None
            if getattr(attn_metadata, "has_spec_decode", False)
            else getattr(attn_metadata, "tail_blk_table", None)
        )
        tail_updated: set[int] = set()
        for r in range(num_reqs):
            s, e = qsl[r], qsl[r + 1]
            q_len = e - s
            if q_len == 0:
                continue
            kv_len = seq_lens_list[r]

            if self.sinks is None and (sw is None or sw <= 0) and q_len == kv_len:
                out_r = (
                    F.scaled_dot_product_attention(
                        query[s:e].transpose(0, 1).unsqueeze(0),
                        key[s:e].transpose(0, 1).unsqueeze(0),
                        value[s:e].transpose(0, 1).unsqueeze(0),
                        is_causal=True,
                        scale=self.scale,
                        enable_gqa=(Hk < Hq),
                    )
                    .squeeze(0)
                    .transpose(0, 1)
                    .to(query.dtype)
                )
            elif can_triton and q_len <= 16 and q_len < kv_len:
                r_tbt = None
                if (
                    t_bpt_pre is not None
                    and r < t_bpt_pre.shape[0]
                    and kv_cache.shape[1] >= _TAIL_SUB_BLK
                ):
                    self._update_prefill_tail(
                        layer,
                        key,
                        value,
                        kv_cache,
                        attn_metadata,
                        qsl,
                        seq_lens_list,
                        R,
                        req_indices=[r],
                    )
                    tail_updated.add(r)
                    r_tbt = t_bpt_pre[r : r + 1]
                out_r = manifold_paged_verify_attention(
                    query=query[s:e],
                    kv_cache=kv_cache,
                    block_table_row=attn_metadata.block_table[r],
                    kv_len=kv_len,
                    R_mat=R,
                    preset=self.preset,
                    scale=self.scale,
                    sliding_window=sw,
                    sinks=self.sinks,
                    seq_len_tensor=attn_metadata.seq_lens[r : r + 1],
                    R_q_mat=R_q,
                    exact_sink_k=sink_k,
                    exact_sink_v=sink_v,
                    blk_to_sink=blk_to_sink,
                    tail_blk_table=r_tbt,
                    tail_kv_buf=(
                        getattr(layer, "_mkv_local_tail_kv", None)
                        if (
                            layer is not None
                            and getattr(attn_metadata, "use_local_tail", False)
                        )
                        else None
                    ),
                )
            elif (
                can_triton
                and has_fa_varlen
                and self.sinks is None
                and (sw is None or sw <= 0)
                and q_len < kv_len
            ):
                k_rot, v_rot = _get_scratch_kv(query.device, kv_len, Hk, D)
                cached_len = kv_len - q_len
                if cached_len > 0:
                    r_sink_slot: int | None = None
                    if sink_k is not None and sink_v is not None:
                        if sink_map is not None and blk0_list is not None:
                            r_sink_slot = sink_map.get(int(blk0_list[r]), -1)
                        elif blk_to_sink is None:
                            r_sink_slot = -1
                    manifold_unpack_paged_to_bf16(
                        kv_cache=kv_cache,
                        block_table_row=attn_metadata.block_table[r],
                        kv_len=cached_len,
                        head_dim=D,
                        preset=self.preset,
                        k_out=k_rot[:cached_len],
                        v_out=v_rot[:cached_len],
                        sink_k=sink_k,
                        sink_v=sink_v,
                        blk_to_sink=blk_to_sink,
                        sink_slot=r_sink_slot,
                    )
                    self._overlay_bp_tail(
                        kv_cache, attn_metadata, r, cached_len, k_rot, v_rot, layer=layer
                    )

                cu_q_pairs = getattr(attn_metadata, "_mkv_cu_q_pairs", None)
                cu_k_pairs = getattr(attn_metadata, "_mkv_cu_k_pairs", None)
                if cu_q_pairs is None or cu_k_pairs is None:
                    zeros_r = torch.zeros(
                        (num_reqs, 1), device=query.device, dtype=torch.int32
                    )
                    q_lens_t = (
                        attn_metadata.query_start_loc[1 : num_reqs + 1]
                        - attn_metadata.query_start_loc[:num_reqs]
                    )
                    cu_q_pairs = torch.cat(
                        [zeros_r, q_lens_t.to(torch.int32).unsqueeze(1)], dim=1
                    )
                    cu_k_pairs = torch.cat(
                        [
                            zeros_r,
                            attn_metadata.seq_lens[:num_reqs]
                            .to(torch.int32)
                            .unsqueeze(1),
                        ],
                        dim=1,
                    )
                    with contextlib.suppress(Exception):
                        attn_metadata._mkv_cu_q_pairs = cu_q_pairs  # type: ignore[attr-defined]
                        attn_metadata._mkv_cu_k_pairs = cu_k_pairs  # type: ignore[attr-defined]

                if prefill_rot is not None:
                    k_rot[cached_len:kv_len].copy_(
                        prefill_rot[0][s:e].to(torch.bfloat16)
                    )
                    v_rot[cached_len:kv_len].copy_(
                        prefill_rot[1][s:e].to(torch.bfloat16)
                    )
                else:
                    R_v_bf16 = (
                        getattr(layer, "_mkv_R_v_bf16", None)
                        if layer is not None
                        else None
                    )
                    if R_v_bf16 is None:
                        R_v_bf16 = R.to(device=query.device, dtype=torch.bfloat16)
                    R_k_bf16 = (
                        getattr(layer, "_mkv_R_k_bf16", None)
                        if layer is not None
                        else None
                    )
                    if R_k_bf16 is None:
                        R_k_bf16 = (
                            getattr(layer, "_mkv_R_k", R) if layer is not None else R
                        ).to(device=query.device, dtype=torch.bfloat16)
                    k_rot[cached_len:kv_len].copy_(
                        torch.matmul(key[s:e].to(torch.bfloat16), R_k_bf16)
                    )
                    v_rot[cached_len:kv_len].copy_(
                        torch.matmul(value[s:e].to(torch.bfloat16), R_v_bf16)
                    )

                R_q_bf16 = (
                    getattr(layer, "_mkv_R_q_bf16", None) if layer is not None else None
                )
                if R_q_bf16 is None:
                    R_q_bf16 = R_q.to(device=query.device, dtype=torch.bfloat16)
                R_vT_bf16 = (
                    getattr(layer, "_mkv_R_vT_bf16", None)
                    if layer is not None
                    else None
                )
                if R_vT_bf16 is None:
                    R_vT_bf16 = R.to(
                        device=query.device, dtype=torch.bfloat16
                    ).T.contiguous()
                q_rot = torch.matmul(query[s:e].to(torch.bfloat16), R_q_bf16)
                assert self.fa_version is not None
                out_rot = flash_attn_varlen_func(
                    q_rot,
                    k_rot,
                    v_rot,
                    max_seqlen_q=q_len,
                    cu_seqlens_q=cu_q_pairs[r],
                    max_seqlen_k=kv_len,
                    cu_seqlens_k=cu_k_pairs[r],
                    softmax_scale=self.scale,
                    causal=True,
                    fa_version=self.fa_version,
                )
                out_r = torch.matmul(out_rot, R_vT_bf16).to(query.dtype)
            else:
                out_r = self._streaming_tiled_attention(
                    qr=query[s:e].float(),
                    kv_len=kv_len,
                    q_len=q_len,
                    k_source=(key[s:e] if q_len == kv_len else None),
                    v_source=(value[s:e] if q_len == kv_len else None),
                    kv_cache=kv_cache,
                    block_table_row=attn_metadata.block_table[r],
                    R=R,
                    layer=layer,
                    attn_metadata=attn_metadata,
                    req_idx=r,
                    cur_k=key[s:e],
                    cur_v=value[s:e],
                ).to(query.dtype)
            output[s:e] = out_r

        self._update_prefill_tail(
            layer,
            key,
            value,
            kv_cache,
            attn_metadata,
            qsl,
            seq_lens_list,
            R,
            skip_reqs=tail_updated,
        )
        return output


class Manifold2B2BBackend(ManifoldAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["manifold_2b2b"]
    _preset_name: ClassVar[str | None] = "manifold_2b2b"

    @staticmethod
    def get_name() -> str:
        return "MANIFOLD_2B2B"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "manifold_2b2b"


class ManifoldS4D2B2BBackend(ManifoldAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["manifold_s4d_2b2b"]
    _preset_name: ClassVar[str | None] = "manifold_s4d_2b2b"

    @staticmethod
    def get_name() -> str:
        return "MANIFOLD_S4D_2B2B"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "manifold_s4d_2b2b"


class Manifold4B4BBackend(ManifoldAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["manifold_4b4b"]
    _preset_name: ClassVar[str | None] = "manifold_4b4b"

    @staticmethod
    def get_name() -> str:
        return "MANIFOLD_4B4B"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "manifold_4b4b"


class Manifold5B5BFP16Backend(ManifoldAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["manifold_5b5b_fp16"]
    _preset_name: ClassVar[str | None] = "manifold_5b5b_fp16"

    @staticmethod
    def get_name() -> str:
        return "MANIFOLD_5B5B_FP16"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "manifold_5b5b_fp16"


MANIFOLD_BACKEND_CLASSES: dict[str, type[ManifoldAttentionBackend]] = {
    "manifold_2b2b": Manifold2B2BBackend,
    "manifold_s4d_2b2b": ManifoldS4D2B2BBackend,
    "manifold_4b4b": Manifold4B4BBackend,
    "manifold_5b5b_fp16": Manifold5B5BFP16Backend,
}
