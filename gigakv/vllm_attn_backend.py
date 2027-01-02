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
import hashlib
import importlib
import inspect
import math
import os
import threading
import weakref
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any, ClassVar

import torch
import torch.nn.functional as F

try:
    _SDPA_HAS_ENABLE_GQA = (
        "enable_gqa" in inspect.signature(F.scaled_dot_product_attention).parameters
    )
except Exception:  # noqa: BLE001
    _SDPA_HAS_ENABLE_GQA = False

from vllm.config.cache import CacheDType
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
try:
    from vllm.utils.platform_utils import is_pin_memory_available
except Exception:  # noqa: BLE001

    def is_pin_memory_available() -> bool:
        return bool(
            torch.cuda.is_available()
            or (hasattr(torch, "xpu") and torch.xpu.is_available())
        )
from vllm.v1.attention.backend import (
    AttentionCGSupport,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
try:
    from vllm.v1.attention.backends.fa_utils import (
        flash_attn_varlen_func,
        get_flash_attn_version,
        is_flash_attn_varlen_func_available,
    )
except ImportError:
    flash_attn_varlen_func = None  # type: ignore[assignment]

    def get_flash_attn_version(head_size: int = 128) -> int | None:  # type: ignore[misc]
        return None

    def is_flash_attn_varlen_func_available() -> bool:  # type: ignore[misc]
        return False
try:
    from vllm.v1.attention.backends.turboquant_attn import (
        _HAS_FLASH_ATTN,
        TurboQuantAttentionBackend,
        TurboQuantAttentionImpl,
        TurboQuantMetadata,
        TurboQuantMetadataBuilder,
    )
    _DECOUPLED_FROM_TURBOQUANT = False
except ImportError:
    try:
        from vllm.v1.attention.backend import (
            AttentionBackend as TurboQuantAttentionBackend,
            AttentionImpl as TurboQuantAttentionImpl,
            AttentionMetadataBuilder as TurboQuantMetadataBuilder,
        )
    except ImportError as exc:
        raise ImportError(
            "GigaKV requires stock vLLM V1 with custom packed KV-cache support "
            "(vllm>=0.20.2 recommended). Upgrade with: pip install 'vllm>=0.20.2' 'gigakv[vllm]'"
        ) from exc

    _DECOUPLED_FROM_TURBOQUANT = True
    _HAS_FLASH_ATTN = bool(is_flash_attn_varlen_func_available())

    @dataclass
    class TurboQuantMetadata:  # type: ignore[no-redef]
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
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
try:
    from vllm.v1.attention.backends.utils import get_kv_cache_dtype_from_layers
except Exception:  # noqa: BLE001
    get_kv_cache_dtype_from_layers = None  # type: ignore[assignment]
from gigakv.vllm_backend import ManifoldNestedDemotionController
from gigakv.vllm_ops import (
    ANCHOR_MACRO_PERIOD as _ANCHOR_MACRO_PERIOD,
)
from gigakv.vllm_ops import (
    ANCHOR_PAGE_SIZE as _ANCHOR_PAGE_SIZE,
)
from gigakv.vllm_ops import (
    HAVE_TRITON as _HAVE_MANIFOLD_TRITON,
)
from gigakv.vllm_ops import (
    DEFAULT_DEQUANT_SLAB_BYTES as _DEFAULT_DEQUANT_SLAB_BYTES,
    DEFAULT_DEQUANT_SLAB_TOKENS as _DEFAULT_DEQUANT_SLAB_TOKENS,
    MANIFOLD_PRESETS,
    MAX_DEQUANT_SLAB_BYTES as _MAX_DEQUANT_SLAB_BYTES,
    MAX_DEQUANT_SLAB_TOKENS as _MAX_DEQUANT_SLAB_TOKENS,
    NUM_EXACT_SINKS,
    TIER_K2V2,
    TIER_K4V2,
    TIER_K4V4,
    TwoPageCommitTailRing,
    _cast_r,
    _cast_r_t,
    _default_16bit_dtype,
    _is_dual_band_active,
    _is_graph_capturing,
    _rotate_kv_pair,
    _strip_dual_band_keys,
    _tensor_version,
    anchor_page_slot_size,
    bp_tail_read_slice,
    bp_tail_write_slice,
    build_rht2_matrix,
    build_rht_matrix,
    compute_bp_tail_layout,
    compute_postrope_cs_precond,
    compute_safe_l0_skip_config,
    dc_subblock_size,
    dual_band_carrier_logit_addback_heads,
    find_contiguous_full_subblocks,
    get_auto_demote_config,
    get_lloyd_max_codebook,
    get_manifold_preset,
    is_absorbed_rv_enabled,
    is_anchor_page_16_enabled,
    is_auto_demote_enabled,
    is_dual_band_dc_enabled,
    is_rht2_enabled,
    manifold_anchor_page_dequant,
    manifold_anchor_page_dequant_slice,
    manifold_anchor_page_store,
    manifold_anchor_page_store_batch,
    manifold_anchor_page_store_prefill_batch,
    manifold_dequant_kv,
    manifold_dequant_kv_slice,
    manifold_nested_decode_attention,
    manifold_nested_encode_page,
    manifold_nested_encode_rotated_block,
    manifold_online_softmax_merge,
    manifold_paged_batched_verify_attention,
    manifold_paged_compressed_prefill_attention,
    manifold_paged_decode_attention,
    manifold_paged_verify_attention,
    manifold_store,
    manifold_tail_flush_subblock,
    manifold_tail_update_and_flush,
    manifold_tail_write_verify,
    manifold_unpack_paged_to_bf16,
    manifold_update_existing_sinks,
    prewarm_dual_band_carrier,
    prewarm_manifold_device_caches,
    resolve_dequant_slab_bytes,
    resolve_dequant_slab_tokens,
    should_skip_layer0_keys,
    slot_size,
)
from gigakv.vllm_ops import (
    MAX_BP_SPEC_TAIL_BLOCKS as _MAX_BP_SPEC_TAIL_BLOCKS,
)
from gigakv.vllm_ops import (
    MAX_BP_TAIL_BLOCKS as _MAX_BP_TAIL_BLOCKS,
)
from gigakv.vllm_ops import (
    TAIL_SUB_BLK as _TAIL_SUB_BLK,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec

logger = init_logger(__name__)

_MANIFOLD_DTYPES: list[CacheDType] = [
    "giga_2b2b",
    "giga_s4d_2b2b",
    "giga_3b2b",
    "giga_3b3b",
    "giga_4b2b",
    "giga_4b_s4d2b",
    "giga_4b3b",
    "giga_4b4b",
    "giga_5b4b_fp16",
    "giga_5b5b",
    "giga_5b5b_fp16",
    "manifold_2b2b",
    "manifold_s4d_2b2b",
    "manifold_3b2b",
    "manifold_3b3b",
    "manifold_4b2b",
    "manifold_4b_s4d2b",
    "manifold_4b3b",
    "manifold_4b4b",
    "manifold_5b4b_fp16",
    "manifold_5b5b_fp16",
]
_MAX_SINK_SLOTS = 256
_DEFAULT_TAIL_SLOTS = 32
_LOCAL_TAIL_RING_LEN = 8
_MAX_SCRATCH_STREAMS_PER_DEV = 4
_ACTIVE_LAYERS: weakref.WeakSet[Any] = weakref.WeakSet()
_ACTIVE_BUILDERS: weakref.WeakSet[Any] = weakref.WeakSet()


@dataclass
class ManifoldMetadata(TurboQuantMetadata):
    """Per-step attention metadata for ManifoldKV v4 with BlockPool/local 2-page commit tail rings."""

    tail_slots: int = _DEFAULT_TAIL_SLOTS
    tail_blk_table: torch.Tensor | None = None
    has_spec_decode: bool = False
    use_local_tail: bool = False
    local_tail_cap: int = 0
    tail_sub_blk: int = _TAIL_SUB_BLK
    tail_ring_pages: int = 1
    use_anchor_page_16: bool = False
    uniform_query_len: int = 0
    positions: torch.Tensor | None = None
    positions_cpu: torch.Tensor | None = None
    pos_offset: int = 0
    kv_usage_ratio: float | None = None
    dequant_slab_tokens: int = _DEFAULT_DEQUANT_SLAB_TOKENS
    causal: bool | None = None
    seq_keys: tuple[Any, ...] | list[Any] | None = None
    live_seq_keys: tuple[Any, ...] | list[Any] | None = None


# Single shared flat BF16 scratch slab per device (reused across ALL layers & ALL (Hk, D) shapes!).
# Strictly bounded <= 16 MiB default / <= 32 MiB hard ceiling (NEVER O(max_model_len)!).
# OrderedDict LRU caps non-default ephemeral streams to <= _MAX_SCRATCH_STREAMS_PER_DEV per device.
_SCRATCH_KV: OrderedDict[str, torch.Tensor] = OrderedDict()
_CU_SEQLENS_2_CACHE: dict[tuple[str, int], torch.Tensor] = {}
_CACHE_LOCK = threading.RLock()


def _scratch_device_key(device: torch.device | str) -> str:
    """Canonicalize `cuda` -> `cuda:<current_idx>` so all callers share one slab per GPU."""
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        return f"cuda:{torch.cuda.current_device()}"
    if (
        dev.type == "xpu"
        and dev.index is None
        and hasattr(torch, "xpu")
        and torch.xpu.is_available()
    ):
        return f"xpu:{torch.xpu.current_device()}"
    return str(dev)


def _canon_device(device: torch.device | str) -> torch.device:
    """Return canonical `torch.device` with explicit index on CUDA/XPU."""
    return torch.device(_scratch_device_key(device))


def _scratch_stream_key(device: torch.device | str) -> str:
    """Return `dev_key` on the default stream and `f'{dev_key}:s{stream_id}'` on
    concurrent non-default streams so multi-stream execution never races on `_SCRATCH_KV`."""
    dev = _canon_device(device)
    dev_key = str(dev)
    if dev.type == "cuda" and torch.cuda.is_available():
        try:
            cur_s = int(torch.cuda.current_stream(dev).cuda_stream)
            def_s = int(torch.cuda.default_stream(dev).cuda_stream)
            if cur_s != def_s:
                return f"{dev_key}:s{cur_s}"
        except Exception:
            pass
    return dev_key


def _cam_seq_lens_cpu(cam: Any) -> torch.Tensor | None:
    """Compat helper across vLLM `0.20.2`–`0.36.0+` (`seq_lens_cpu_upper_bound` vs `seq_lens_cpu`)."""
    sl_c = getattr(cam, "seq_lens_cpu_upper_bound", None)
    if sl_c is None:
        sl_c = getattr(cam, "seq_lens_cpu", None)
    return sl_c


def _is_tail_block_size_compatible(block_size: int, tail_sub_blk: int) -> bool:
    """True iff `block_size` cleanly aligns with `tail_sub_blk` (`64, 128, 256, ...`)
    so `manifold_tail_update_and_flush` & `_launch_splitk` can never silently no-op."""
    return (
        block_size >= tail_sub_blk
        and tail_sub_blk > 0
        and (block_size % tail_sub_blk) == 0
        and dc_subblock_size(block_size) == tail_sub_blk
    )


def _parse_env_bool(*names: str, default: bool = False) -> bool:
    """Unified env-var bool parser: first non-empty var wins; accepts 1/true/yes/on and 0/false/no/off."""
    for name in names:
        raw = os.environ.get(name, "").strip().lower()
        if not raw:
            continue
        if raw in ("1", "true", "yes", "on"):
            return True
        if raw in ("0", "false", "no", "off"):
            return False
    return default


def _normalize_sliding_window(sw: Any) -> int | None:
    """Normalize `sliding_window` (int, None, or FlashAttention 2-tuple `(left, right)`) to `int | None`."""
    if sw is None:
        return None
    if isinstance(sw, (tuple, list)):
        if len(sw) == 0:
            return None
        val = int(sw[0]) if sw[0] is not None else -1
        return val if val > 0 else None
    val = int(sw)
    return val if val > 0 else None


def _device_supports_bf16(device: torch.device) -> bool:
    return _default_16bit_dtype(_canon_device(device)) == torch.bfloat16


def _stable_seq_key_int(key: Any) -> int:
    """Convert any hashable per-request ID (int or vLLM V1 str `req_id`) into a
    deterministic integer key for `ManifoldNestedDemotionController.track_batch`
    (negative 56-bit namespace for non-ints so it never collides with physical `blk0 >= 0`)."""
    if isinstance(key, int) and not isinstance(key, bool):
        return int(key)
    digest = hashlib.blake2b(repr(key).encode("utf-8"), digest_size=7).digest()
    return -(int.from_bytes(digest, "little") + 1)


_SHARED_RHT_CACHE: weakref.WeakValueDictionary[tuple[int, str, bool], torch.Tensor] = (
    weakref.WeakValueDictionary()
)


def _reset_caches_after_fork() -> None:
    """Clear process-global caches and reinitialize lock after `os.fork()`."""
    global _CACHE_LOCK
    _CACHE_LOCK = threading.RLock()
    _SCRATCH_KV.clear()
    _CU_SEQLENS_2_CACHE.clear()
    _SHARED_RHT_CACHE.clear()


if hasattr(os, "register_at_fork"):
    with contextlib.suppress(Exception):
        os.register_at_fork(after_in_child=_reset_caches_after_fork)


def _get_shared_rht(head_dim: int, device: torch.device, use_rht2: bool) -> torch.Tensor:
    """Share ONE immutable rotation matrix `R` across all layers with the same
    `(head_dim, device, use_rht2)` via `WeakValueDictionary` so VRAM auto-reclaims
    when models unload (`del llm; gc.collect(); torch.cuda.empty_cache()`)."""
    dev = _canon_device(device)
    key = (int(head_dim), str(dev), bool(use_rht2))
    with _CACHE_LOCK:
        r = _SHARED_RHT_CACHE.get(key)
        if r is not None and r.device == dev:
            return r
    with torch.inference_mode(False), torch.no_grad():
        r = build_rht2_matrix(head_dim, dev) if use_rht2 else build_rht_matrix(head_dim, dev)
    if not _is_graph_capturing(dev):
        with _CACHE_LOCK:
            existing = _SHARED_RHT_CACHE.get(key)
            if existing is not None and existing.device == dev:
                return existing
            _SHARED_RHT_CACHE[key] = r
    return r


def _resolve_p16_spec_pad(kv_cache_spec: Any) -> int | None:
    """Return per-kernel-block `page_size_padded` for P=16 Anchor-Page specs
    (normalizing by `block_size // 16` when vLLM scales manager `block_size` > 16)."""
    raw_pad = getattr(kv_cache_spec, "page_size_padded", None)
    if raw_pad is None:
        return None
    pad_i = int(raw_pad)
    if pad_i <= 0:
        return None
    spec_bs = int(
        getattr(kv_cache_spec, "block_size", _ANCHOR_PAGE_SIZE) or _ANCHOR_PAGE_SIZE
    )
    if spec_bs > _ANCHOR_PAGE_SIZE and (spec_bs % _ANCHOR_PAGE_SIZE) == 0:
        ratio = spec_bs // _ANCHOR_PAGE_SIZE
        if (pad_i % ratio) == 0:
            return pad_i // ratio
    return pad_i


def _is_extensible_kv_cache_enabled(cfg: Any = None) -> bool:
    """Return True if vLLM V1 `ExtensibleKVCache` VMM is enabled (where blocks past
    `committed_blocks` reside in unmapped virtual address space)."""
    if cfg is None:
        try:
            from vllm.config import get_current_vllm_config

            cfg = get_current_vllm_config()
        except Exception:
            cfg = None
    return bool(
        getattr(getattr(cfg, "cache_config", None), "enable_extensible_kv_cache", False)
    )


def _zero_p16_anchor_dc_slab_safe(
    layer: Any,
    adc: torch.Tensor | None,
    *,
    kv_cache_ref: torch.Tensor | None = None,
) -> None:
    """Zero `_mkv_anchor_dc_slab` without EVER touching unmapped `ExtensibleKVCache` VMM pages."""
    if not isinstance(adc, torch.Tensor) or adc.numel() == 0:
        return
    if not bool(getattr(layer, "_mkv_anchor_dc_is_alias", False)):
        adc.zero_()
        return
    is_ext = bool(getattr(layer, "_mkv_p16_is_extensible", False)) or _is_extensible_kv_cache_enabled()
    committed = getattr(layer, "_mkv_p16_committed_blocks", None)
    if is_ext:
        if committed is None:
            # ExtensibleKVCache.commit(..., zero_new=True) already zeroes newly committed
            # physical pages; before committed count is known, never touch unmapped VA tail!
            return
        n_safe = min(int(adc.shape[0]), max(0, int(committed)))
        if n_safe > 0:
            adc[:n_safe].zero_()
        return
    n_safe = int(adc.shape[0])
    if committed is not None:
        n_safe = min(n_safe, max(0, int(committed)))
    else:
        kv_t = kv_cache_ref
        if kv_t is None:
            kv_c = getattr(layer, "kv_cache", None)
            if isinstance(kv_c, torch.Tensor) and kv_c.ndim >= 1:
                kv_t = kv_c
            elif isinstance(kv_c, (list, tuple)):
                for item in kv_c:
                    if isinstance(item, torch.Tensor) and item.ndim >= 1 and int(item.shape[0]) > 0:
                        kv_t = item
                        break
        if isinstance(kv_t, torch.Tensor) and kv_t.ndim >= 1 and int(kv_t.shape[0]) > 0:
            n_safe = min(n_safe, int(kv_t.shape[0]))
    if n_safe > 0:
        adc[:n_safe].zero_()


def _extract_layer_kv_tensor(layer: Any) -> torch.Tensor | None:
    kv_c = getattr(layer, "kv_cache", None)
    if isinstance(kv_c, torch.Tensor) and kv_c.ndim >= 1 and int(kv_c.shape[0]) > 0:
        return kv_c
    if isinstance(kv_c, (list, tuple)):
        for item in kv_c:
            if isinstance(item, torch.Tensor) and item.ndim >= 1 and int(item.shape[0]) > 0:
                return item
    return None


def _resolve_p16_kernel_ratio(layer: Any) -> int:
    """Return kernel-blocks-per-manager-block ratio (`manager_bs // 16 >= 1`) for a P=16 layer."""
    for _attr in ("_mkv_p16_kernel_ratio", "_mkv_p16_block_ratio", "_mkv_block_ratio"):
        r_attr = getattr(layer, _attr, None)
        if r_attr is not None and int(r_attr) > 0:
            return max(1, int(r_attr))
    mgr_bs = getattr(layer, "_mkv_p16_manager_block_size", None)
    if mgr_bs is not None and int(mgr_bs) >= _ANCHOR_PAGE_SIZE and (int(mgr_bs) % _ANCHOR_PAGE_SIZE) == 0:
        return max(1, int(mgr_bs) // _ANCHOR_PAGE_SIZE)
    lname = getattr(layer, "layer_name", None)
    for builder in list(_ACTIVE_BUILDERS):
        lnames = getattr(builder, "layer_names", None) or ()
        if lname is not None and lname in lnames:
            for _battr in ("_mkv_p16_kernel_ratio", "_mkv_block_ratio"):
                b_ratio = getattr(builder, _battr, None)
                if b_ratio is not None and int(b_ratio) > 0:
                    return max(1, int(b_ratio))
            b_bs = int(getattr(getattr(builder, "kv_cache_spec", None), "block_size", 0) or 0)
            if b_bs > _ANCHOR_PAGE_SIZE and (b_bs % _ANCHOR_PAGE_SIZE) == 0:
                return max(1, b_bs // _ANCHOR_PAGE_SIZE)
    return 1


def narrow_p16_aliased_anchor_dc_slabs(
    num_committed_blocks: int | None = None,
    kv_caches: Any = None,
    is_extensible: bool | None = None,
    *,
    layers: Any = None,
) -> int:
    """Record committed block count for `ExtensibleKVCache` (`commit` / `extend_kv_cache`)
    and narrow/re-span aliased P=16 `_mkv_anchor_dc_slab` views to the committed kernel-block
    count while preserving the exact same base GPU virtual pointer and `stride(0)`."""
    target_layers = list(layers) if layers is not None else list(_ACTIVE_LAYERS)
    updated = 0
    for layer in target_layers:
        if is_extensible is not None:
            layer._mkv_p16_is_extensible = bool(is_extensible)
        kv_t: torch.Tensor | None = None
        if isinstance(kv_caches, dict):
            lname = getattr(layer, "layer_name", None)
            cand = kv_caches.get(lname) if lname is not None else None
            if isinstance(cand, torch.Tensor) and cand.ndim >= 1:
                kv_t = cand
        elif isinstance(kv_caches, torch.Tensor) and kv_caches.ndim >= 1:
            kv_t = kv_caches
        elif isinstance(kv_caches, (list, tuple)) and len(kv_caches) > 0:
            # Real vLLM V1 `runner.kv_caches` is a `list[torch.Tensor]`: consult `layer.kv_cache`
            # (already rebound by `bind_kv_caches` to committed kernel-block views!).
            l_kv = _extract_layer_kv_tensor(layer)
            if l_kv is not None:
                kv_t = l_kv
        final_blks: int | None = None
        if kv_t is not None and int(kv_t.shape[0]) > 0:
            final_blks = int(kv_t.shape[0])
            if (
                num_committed_blocks is not None
                and int(num_committed_blocks) > 0
                and final_blks >= int(num_committed_blocks)
                and (final_blks % int(num_committed_blocks)) == 0
            ):
                layer._mkv_p16_kernel_ratio = max(1, final_blks // int(num_committed_blocks))
        elif num_committed_blocks is not None:
            nb_mgr = max(0, int(num_committed_blocks))
            ratio_l = _resolve_p16_kernel_ratio(layer)
            if ratio_l == 1 and nb_mgr > 0:
                # If `bind_kv_caches` already rebound `layer.kv_cache` to a smaller committed
                # kernel-block view (`shape[0] == nb_mgr * ratio`), infer `ratio` directly!
                l_kv = _extract_layer_kv_tensor(layer)
                adc_cur = getattr(layer, "_mkv_anchor_dc_slab", None)
                if (
                    l_kv is not None
                    and isinstance(adc_cur, torch.Tensor)
                    and 0 < int(l_kv.shape[0]) < int(adc_cur.shape[0])
                    and int(l_kv.shape[0]) >= nb_mgr
                    and (int(l_kv.shape[0]) % nb_mgr) == 0
                ):
                    ratio_l = max(1, int(l_kv.shape[0]) // nb_mgr)
                    layer._mkv_p16_kernel_ratio = ratio_l
            final_blks = nb_mgr * ratio_l
        if final_blks is None:
            continue
        layer._mkv_p16_committed_blocks = final_blks
        adc = getattr(layer, "_mkv_anchor_dc_slab", None)
        if not (
            isinstance(adc, torch.Tensor)
            and bool(getattr(layer, "_mkv_anchor_dc_is_alias", False))
            and adc.ndim == 4
        ):
            continue
        if final_blks <= 0 or final_blks == int(adc.shape[0]):
            updated += 1
            continue
        if final_blks < int(adc.shape[0]):
            layer._mkv_anchor_dc_slab = adc[:final_blks]
            layer._mkv_ready_sig = None
            updated += 1
        else:
            # Grow back within the same backing VMM storage (e.g. commit(min) -> extend(final))
            # keeping the exact same base GPU data_ptr() and stride()!
            stor = adc.untyped_storage()
            off_e = int(adc.storage_offset())
            st = tuple(int(s) for s in adc.stride())
            hk_i, two_i, d_i = int(adc.shape[1]), int(adc.shape[2]), int(adc.shape[3])
            es = int(adc.element_size())
            end_b = (off_e + (final_blks - 1) * st[0] + hk_i * two_i * d_i) * es
            if end_b <= int(stor.nbytes()):
                with torch.inference_mode(False), torch.no_grad():
                    new_adc = torch.empty(0, dtype=adc.dtype, device=adc.device).set_(
                        stor, off_e, (final_blks, hk_i, two_i, d_i), st
                    )
                layer._mkv_anchor_dc_slab = new_adc
                layer._mkv_ready_sig = None
                updated += 1
    return updated


def _try_alias_p16_anchor_dc_slab(
    kv_tensor: torch.Tensor | None,
    num_blocks: int,
    num_kv_heads: int,
    head_size: int,
    spec_pad: int | None = None,
    *,
    zero_init: bool | None = None,
    committed_blocks: int | None = None,
) -> torch.Tensor | None:
    """Carve `_mkv_anchor_dc_slab` directly from vLLM's already-budgeted `page_size_padded`
    trailing storage (0 B extra VRAM) across BOTH:
      1. Real vLLM V1 per-block padded layouts (`L >= 1`, `LBNHC`/`BLNHC`/`LBHNC`/`BLHNC`),
         returning a strided 4D `(num_blocks, Hk, 2, D)` fp16 view inside each block's own
         `[real_page_b, eff_page_pad)` padding with zero cross-layer overlap; and
      2. Legacy contiguous single-layer trailing-slab allocations (`off_b == 0 and stor_b == N * eff_page_pad`).
    Rejects unpadded multi-layer shared buffers (`L >= 2`) so neighbor layers are never corrupted."""
    if (
        kv_tensor is None
        or num_blocks <= 0
        or num_kv_heads <= 0
        or head_size <= 0
        or kv_tensor.ndim != 4
        or int(kv_tensor.shape[0]) < int(num_blocks)
    ):
        return None
    blk0 = kv_tensor[0]
    if not (blk0.is_contiguous() or blk0.transpose(0, 1).is_contiguous()):
        return None
    if any(
        int(st) < 0 or (int(sz) > 1 and int(st) == 0)
        for sz, st in zip(kv_tensor.shape, kv_tensor.stride())
    ):
        return None
    es = int(kv_tensor.element_size())
    real_page_b = int(blk0.numel()) * es
    if real_page_b <= 0:
        return None
    # Verify single block's inner 3 dims form one exact contiguous span `[ptr, ptr + real_page_b)`.
    blk0_max_e = sum(
        (int(sz) - 1) * int(st) for sz, st in zip(blk0.shape, blk0.stride()) if int(sz) > 1
    )
    if (blk0_max_e + 1) * es != real_page_b:
        return None
    n_blks = int(num_blocks)
    hk_i = int(num_kv_heads)
    d_i = int(head_size)
    dc_bytes = hk_i * 2 * d_i * 2
    per_blk_sidecar = ((4 * hk_i * d_i + 4 + 15) // 16) * 16
    eff_page_pad = int(spec_pad) if spec_pad is not None else (real_page_b + per_blk_sidecar)
    off_b = int(kv_tensor.storage_offset()) * es
    stride0_b = int(kv_tensor.stride(0)) * es
    stor = kv_tensor.untyped_storage()
    stor_b = int(stor.nbytes())

    # Upstream vLLM `AttentionGroup.create_metadata_builders()` calls
    # `kv_cache_spec.copy_with_new_block_size(16)` leaving unscaled
    # `page_size_padded = ratio * per_16_pad` while `create_kv_cache_views()`
    # divides `block_stride //= ratio` (`stride0_b == per_16_pad`). Normalize
    # `eff_page_pad` to `stride0_b` whenever `spec_pad` is an exact multiple of
    # `stride0_b` and `stride0_b >= real_page_b + dc_bytes`.
    if (
        spec_pad is not None
        and stride0_b >= (real_page_b + dc_bytes)
        and eff_page_pad > stride0_b
        and (eff_page_pad % stride0_b) == 0
    ):
        eff_page_pad = stride0_b

    # Case 1: Real vLLM V1 per-block `page_size_padded` layout (`LBNHC`/`BLNHC`, `L >= 1`).
    # Each block `b` owns `[off_b + b * stride0_b, off_b + b * stride0_b + eff_page_pad)`,
    # where `stride0_b == eff_page_pad` (`LBNHC`), `L * eff_page_pad` (homogeneous `BLNHC`),
    # or `sum_i page_size_i >= eff_page_pad` (packed heterogeneous `BLNHC`/`BLHNC`).
    dc_off_b = off_b + real_page_b
    # Reject unpadded multi-layer `BLNHC` (`stride0_b == L * real_page_b` where `eff_page_pad`
    # does not divide `stride0_b`), while allowing packed heterogeneous `BLNHC`/`BLHNC` when
    # `spec_pad` is explicitly supplied from vLLM's `kv_cache_spec.page_size_padded`.
    unpadded_blnhc = (
        stride0_b > eff_page_pad
        and (stride0_b % real_page_b) == 0
        and (stride0_b % eff_page_pad) != 0
    )
    stride_mod_ok = (spec_pad is not None) or ((stride0_b % eff_page_pad) == 0)
    if (
        eff_page_pad >= (real_page_b + dc_bytes)
        and stride0_b >= eff_page_pad
        and stride_mod_ok
        and not unpadded_blnhc
        and (dc_off_b % 2) == 0
        and (stride0_b % 2) == 0
        and (off_b + (n_blks - 1) * stride0_b + eff_page_pad) <= stor_b
    ):
        with torch.inference_mode(False), torch.no_grad():
            aliased = torch.empty(0, dtype=torch.float16, device=kv_tensor.device).set_(
                stor,
                dc_off_b // 2,
                (n_blks, hk_i, 2, d_i),
                (stride0_b // 2, 2 * d_i, d_i, 1),
            )
            do_zero = (
                (not _is_extensible_kv_cache_enabled() or committed_blocks is not None)
                if zero_init is None
                else bool(zero_init)
            )
            if do_zero:
                if committed_blocks is not None:
                    n_z = min(n_blks, max(0, int(committed_blocks)))
                    if n_z > 0:
                        aliased[:n_z].zero_()
                else:
                    aliased.zero_()
            return aliased

    # Case 2: Legacy single-layer contiguous trailing-slab layout (`off_b == 0`, `stor_b == N * eff_page_pad`).
    kv_used_b = n_blks * real_page_b
    adc_need_b = n_blks * dc_bytes
    exp_padded_b = n_blks * eff_page_pad
    dst_off_b = off_b + kv_used_b
    if (
        stride0_b == real_page_b
        and off_b == 0
        and stor_b == exp_padded_b
        and (dst_off_b + adc_need_b) <= stor_b
        and (dst_off_b % 2) == 0
    ):
        with torch.inference_mode(False), torch.no_grad():
            raw_u8 = torch.empty(0, dtype=torch.uint8, device=kv_tensor.device).set_(
                stor, dst_off_b, (adc_need_b,)
            )
            aliased = raw_u8.view(torch.float16).view(n_blks, hk_i, 2, d_i)
            do_zero = (
                (not _is_extensible_kv_cache_enabled() or committed_blocks is not None)
                if zero_init is None
                else bool(zero_init)
            )
            if do_zero:
                if committed_blocks is not None:
                    n_z = min(n_blks, max(0, int(committed_blocks)))
                    if n_z > 0:
                        aliased[:n_z].zero_()
                else:
                    aliased.zero_()
            return aliased
    return None


def _tensors_storage_overlap(a: torch.Tensor, b: torch.Tensor | None) -> bool:
    """Return True iff `a` and `b` share overlapping byte ranges in the same storage."""
    if b is None or a.numel() == 0 or b.numel() == 0 or a.device != b.device:
        return False
    try:
        if a.untyped_storage().data_ptr() != b.untyped_storage().data_ptr():
            return False
    except Exception:
        return a.data_ptr() == b.data_ptr()
    def _byte_bounds(t: torch.Tensor) -> tuple[int, int]:
        base = int(t.data_ptr())
        es = int(t.element_size())
        min_e = 0
        max_e = 0
        for sz, st in zip(t.shape, t.stride()):
            if sz > 1:
                delta = (int(sz) - 1) * int(st)
                if delta < 0:
                    min_e += delta
                else:
                    max_e += delta
        return base + min_e * es, base + (max_e + 1) * es
    lo_a, hi_a = _byte_bounds(a)
    lo_b, hi_b = _byte_bounds(b)
    return lo_a < hi_b and lo_b < hi_a


def reset_sidecars_for_cache_reset(
    layers: Any = None,
    *,
    zero_gpu_tensors: bool = True,
    drop_p16_alias: bool = False,
    clear_device_caches_flag: bool = False,
    reset_builders: bool | None = None,
    preserve_cg_ptrs: bool = False,
) -> None:
    """Clear all GigaKV per-layer sidecar caches, live builder local-tail maps,
    & global scratch slabs on vLLM `reset_prefix_cache()` or `sleep()`/`wake_up()`.

    Pass `zero_gpu_tensors=False` during `CuMemAllocator.sleep()` / partial
    `wake_up(tags=["weights"])` so unmapped VMM addresses (such as aliased P=16
    `_mkv_anchor_dc_slab`) are never touched; pass `zero_gpu_tensors=True` after
    `wake_up(tags=["kv_cache"])` remaps physical pages.
    Pass `preserve_cg_ptrs=True` during `sleep(level=1/2)` / `discard(kv_cache)`
    where vLLM keeps live captured FULL CUDA graphs alive across VMM unmap/remap:
    standalone non-aliased sidecar and rotation GPU pointers stay pinned and are
    zeroed/refreshed in-place on `wake_up()` instead of being freed (preventing GPU UAF).
    """
    if clear_device_caches_flag and not preserve_cg_ptrs:
        with _CACHE_LOCK:
            _SHARED_RHT_CACHE.clear()
        clear_scratch_kv()
    target_layers = list(layers) if layers is not None else list(_ACTIVE_LAYERS)
    for layer in target_layers:
        is_cg_live = bool(getattr(layer, "_mkv_cg_locked", False))
        keep_ptrs = bool(preserve_cg_ptrs and is_cg_live)
        if zero_gpu_tensors:
            b2s = getattr(layer, "_mkv_blk_to_sink", None)
            if isinstance(b2s, torch.Tensor):
                b2s.fill_(-1)
            sk = getattr(layer, "_mkv_sink_k", None)
            if isinstance(sk, torch.Tensor):
                sk.zero_()
            sv = getattr(layer, "_mkv_sink_v", None)
            if isinstance(sv, torch.Tensor):
                sv.zero_()
        smap = getattr(layer, "_mkv_blk_to_sink_map", None)
        if isinstance(smap, dict):
            smap.clear()
        owner = getattr(layer, "_mkv_sink_owner", None)
        if isinstance(owner, list):
            for i in range(len(owner)):
                owner[i] = -1
            layer._mkv_sink_free = list(range(len(owner) - 1, -1, -1))
        layer._mkv_sink_cursor = 0
        layer._mkv_b2s_dirty = False
        layer._mkv_b2s_cg_invalidated = False
        layer._mkv_sinks_saved_meta_id = None
        layer._mkv_bp_tail_updated_meta_id = None
        if keep_ptrs:
            # Live captured FULL CUDA graphs hold virtual GPU addresses to BOTH standalone
            # sidecars and VMM-remapped P=16 aliased slabs: keep the aliased view intact
            # across sleep(zero_gpu_tensors=False) so wake_up(zero_gpu_tensors=True) zeroes
            # only committed blocks in-place and FULL CG pointers never diverge.
            if zero_gpu_tensors:
                _zero_p16_anchor_dc_slab_safe(layer, getattr(layer, "_mkv_anchor_dc_slab", None))
        elif drop_p16_alias or clear_device_caches_flag:
            layer._mkv_anchor_dc_slab = None
            layer._mkv_anchor_dc_is_alias = False
            layer._mkv_cg_locked = False
            layer._mkv_has_served_live_step = False
        elif zero_gpu_tensors:
            _zero_p16_anchor_dc_slab_safe(layer, getattr(layer, "_mkv_anchor_dc_slab", None))
        if zero_gpu_tensors:
            loc = getattr(layer, "_mkv_local_tail_kv", None)
            if isinstance(loc, torch.Tensor):
                loc.zero_()
        ctrl = getattr(layer, "_mkv_nested_controller", None)
        if ctrl is not None and hasattr(ctrl, "reset"):
            ctrl.reset()
        st = getattr(layer, "_mkv_nested_staging", None)
        if isinstance(st, dict):
            st.clear()
        po = getattr(layer, "_mkv_nested_page_owner", None)
        if isinstance(po, dict):
            po.clear()
        if not bool(getattr(layer, "_mkv_dual_band_explicit", False)):
            if getattr(layer, "_mkv_dual_band_source", None) == "block0":
                layer._mkv_dual_band_carrier = None
                layer._mkv_dual_band_source = None
        layer._mkv_dual_band_tainted = False
        layer._mkv_stored_stripped = False
        layer._mkv_stored_unstripped = False
        layer._mkv_prefill_rot = None
        layer._mkv_ready_sig = None
        if clear_device_caches_flag:
            with contextlib.suppress(Exception):
                delattr(layer, "_tq_cached")
            if not keep_ptrs:
                for _attr in (
                    "_tq_Pi",
                    "_tq_PiT",
                    "_tq_centroids",
                    "_mkv_R_k",
                    "_mkv_R_q",
                    "_mkv_R_v_bf16",
                    "_mkv_R_k_bf16",
                    "_mkv_R_vT_bf16",
                    "_mkv_sinks_f32",
                    "_mkv_sinks_f32_meta",
                ):
                    if hasattr(layer, _attr):
                        setattr(layer, _attr, None)

    do_reset_builders = (layers is None) if reset_builders is None else bool(reset_builders)
    if layers is None and not preserve_cg_ptrs:
        clear_scratch_kv()
    if do_reset_builders:
        for builder in list(_ACTIVE_BUILDERS):
            builder._local_tail_lru.clear()
            builder._local_tail_owner.clear()
            builder._local_tail_free = list(
                range(int(getattr(builder, "_local_tail_cap", 0)), 0, -1)
            )
            builder._local_tail_pending_free.clear()
            builder._local_tail_dec_cache_key = None
            builder._local_tail_dec_cache_r = 0
            builder._local_tail_dec_prev_sl = None
            builder._bp_tail_high_water = 0
            builder._in_cg_capture = False
            if (clear_device_caches_flag or drop_p16_alias) and not preserve_cg_ptrs:
                builder._cg_locked = False
                builder._has_served_live_step = False


def _resolve_layer_block_stride(
    layer: Any,
    layer_strides: dict[Any, int] | None,
    num_blocks: int | None,
    default_stride: int,
) -> int:
    """Resolve kernel-block-to-manager-block stride for a single layer so heterogeneous
    multi-group hybrid models never apply one group's stride (e.g. 2 or 4) to a stride=1 layer."""
    if isinstance(layer_strides, dict):
        s_val = layer_strides.get(id(layer))
        if s_val is None:
            lname = getattr(layer, "layer_name", None)
            if lname is not None:
                s_val = layer_strides.get(lname)
        if s_val is None:
            with contextlib.suppress(TypeError):
                s_val = layer_strides.get(layer)
        if s_val is not None:
            return max(1, int(s_val))
    if num_blocks is not None and int(num_blocks) > 0:
        nb = int(num_blocks)
        kv_c = getattr(layer, "kv_cache", None)
        kv_t = None
        if isinstance(kv_c, torch.Tensor) and kv_c.ndim >= 1 and int(kv_c.shape[0]) > 0:
            kv_t = kv_c
        elif isinstance(kv_c, (list, tuple)):
            for item in kv_c:
                if isinstance(item, torch.Tensor) and item.ndim >= 1 and int(item.shape[0]) > 0:
                    kv_t = item
                    break
        for cand in (
            kv_t,
            getattr(layer, "_mkv_blk_to_sink", None),
            getattr(layer, "_mkv_anchor_dc_slab", None),
        ):
            if isinstance(cand, torch.Tensor) and cand.ndim >= 1:
                c_blks = int(cand.shape[0])
                if c_blks >= nb and (c_blks % nb) == 0:
                    return max(1, c_blks // nb)
    return 0 if int(default_stride) <= 0 else int(default_stride)


def _resolve_builder_block_stride(
    builder: Any,
    layer_strides: dict[Any, int] | None,
    num_blocks: int | None,
    default_stride: int,
) -> int:
    """Resolve kernel-block-to-manager-block stride for a single `ManifoldMetadataBuilder`."""
    lnames = getattr(builder, "layer_names", None) or ()
    comp_cfg = getattr(getattr(builder, "vllm_config", None), "compilation_config", None)
    sfc = getattr(comp_cfg, "static_forward_context", None) if comp_cfg is not None else None
    if isinstance(layer_strides, dict):
        for ln in lnames:
            if ln in layer_strides:
                return max(1, int(layer_strides[ln]))
            if isinstance(sfc, dict) and ln in sfc:
                lo = sfc[ln]
                if id(lo) in layer_strides:
                    return max(1, int(layer_strides[id(lo)]))
                with contextlib.suppress(TypeError):
                    if lo in layer_strides:
                        return max(1, int(layer_strides[lo]))
    if num_blocks is not None and int(num_blocks) > 0 and isinstance(sfc, dict):
        for ln in lnames:
            lo = sfc.get(ln)
            if lo is not None:
                st = _resolve_layer_block_stride(lo, None, num_blocks, 0)
                if st > 0:
                    return st
    kbs = getattr(builder, "kernel_block_size", None)
    bs_spec = int(getattr(getattr(builder, "kv_cache_spec", None), "block_size", 0) or 0)
    if kbs is not None and int(kbs) > 0 and bs_spec >= int(kbs) and (bs_spec % int(kbs)) == 0:
        return max(1, bs_spec // int(kbs))
    return max(1, int(default_stride))


def sync_sidecars_on_block_copy(
    copies: Any,
    layers: Any = None,
    *,
    block_stride: int = 1,
    layer_strides: dict[Any, int] | None = None,
    num_blocks: int | None = None,
) -> None:
    """Sync GigaKV per-block sidecars (`_mkv_anchor_dc_slab`, `_mkv_blk_to_sink`,
    nested maps, and builder local-tail maps) when vLLM V1 executes partial-hit
    Copy-on-Write (`copy_kv_cache_blocks_inplace(src -> dst)`)."""
    raw_pairs: list[tuple[int, int]] = []
    if isinstance(copies, dict):
        for s_b, d_bs in copies.items():
            if isinstance(d_bs, (list, tuple, set)):
                for d_b in d_bs:
                    raw_pairs.append((int(s_b), int(d_b)))
            else:
                raw_pairs.append((int(s_b), int(d_bs)))
    elif isinstance(copies, torch.Tensor) and copies.ndim == 2 and copies.shape[1] >= 2:
        for row in copies.tolist():
            raw_pairs.append((int(row[0]), int(row[1])))
    elif copies is not None:
        for item in copies:
            if hasattr(item, "src_block_id") and hasattr(item, "dst_block_id"):
                raw_pairs.append((int(item.src_block_id), int(item.dst_block_id)))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                raw_pairs.append((int(item[0]), int(item[1])))
    if not raw_pairs:
        return
    default_stride = max(1, int(block_stride))
    target_layers = list(layers) if layers is not None else list(_ACTIVE_LAYERS)
    for layer in target_layers:
        stride_l = _resolve_layer_block_stride(
            layer, layer_strides, num_blocks, default_stride
        )
        if stride_l > 1:
            pairs = [
                (s_b * stride_l + j, d_b * stride_l + j)
                for s_b, d_b in raw_pairs
                for j in range(stride_l)
            ]
        else:
            pairs = raw_pairs
        src_blks = {s for s, _ in pairs}
        dst_blks = {d for _, d in pairs}
        protected_cow = src_blks | dst_blks
        adc = getattr(layer, "_mkv_anchor_dc_slab", None)
        b2s = getattr(layer, "_mkv_blk_to_sink", None)
        smap = getattr(layer, "_mkv_blk_to_sink_map", None)
        sk = getattr(layer, "_mkv_sink_k", None)
        sv = getattr(layer, "_mkv_sink_v", None)
        ctrl = getattr(layer, "_mkv_nested_controller", None)
        st = getattr(layer, "_mkv_nested_staging", None)
        po = getattr(layer, "_mkv_nested_page_owner", None)
        impl_obj = getattr(layer, "impl", None)
        if impl_obj is not None and hasattr(impl_obj, "_reconcile_sink_map"):
            impl_obj._reconcile_sink_map(layer)
        if impl_obj is not None and hasattr(impl_obj, "_touch_active_sinks"):
            impl_obj._touch_active_sinks(layer, src_blks)
        for src_b, dst_b in pairs:
            if (
                isinstance(adc, torch.Tensor)
                and 0 <= src_b < adc.shape[0]
                and 0 <= dst_b < adc.shape[0]
                and src_b != dst_b
            ):
                adc[dst_b].copy_(adc[src_b])
            if isinstance(b2s, torch.Tensor) and 0 <= dst_b < b2s.shape[0]:
                src_slot = smap.get(src_b, -1) if isinstance(smap, dict) else -1
                if (
                    src_slot >= 0
                    and impl_obj is not None
                    and sk is not None
                    and sv is not None
                    and src_slot < sk.shape[0]
                ):
                    dst_slot = impl_obj._alloc_sink_slot(
                        layer, dst_b, protected=protected_cow
                    )
                    if 0 <= dst_slot < sk.shape[0] and dst_slot != src_slot:
                        sk[dst_slot].copy_(sk[src_slot])
                        sv[dst_slot].copy_(sv[src_slot])
                elif impl_obj is not None:
                    impl_obj._evict_sink_block(layer, dst_b)
                else:
                    b2s[dst_b] = -1
                    if isinstance(smap, dict):
                        smap.pop(dst_b, None)
            if ctrl is not None:
                c_tiers = getattr(ctrl, "tiers", None)
                c_has = (
                    dst_b in ctrl._pages
                    or dst_b in getattr(ctrl, "_registered_pages", ())
                    or (isinstance(c_tiers, dict) and dst_b in c_tiers)
                    or (
                        isinstance(c_tiers, torch.Tensor)
                        and 0 <= dst_b < int(c_tiers.shape[0])
                        and int(getattr(ctrl, "_tiers_py", ())[dst_b]) != 0
                        if len(getattr(ctrl, "_tiers_py", ())) > dst_b >= 0
                        else (isinstance(c_tiers, torch.Tensor) and 0 <= dst_b < int(c_tiers.shape[0]))
                    )
                )
                if c_has:
                    ctrl.evict_page(dst_b)
            if isinstance(st, dict):
                st.pop(dst_b, None)
            if isinstance(po, dict):
                po.pop(dst_b, None)
    if layers is None:
        raw_dst_blks = {d for _, d in raw_pairs}
        for builder in list(_ACTIVE_BUILDERS):
            stride_b = _resolve_builder_block_stride(
                builder, layer_strides, num_blocks, default_stride
            )
            dst_blks_b = (
                {d * stride_b + j for d in raw_dst_blks for j in range(stride_b)}
                if stride_b > 1
                else raw_dst_blks
            )
            bs_spec = int(getattr(getattr(builder, "kv_cache_spec", None), "block_size", 64) or 64)
            kbs_attr = getattr(builder, "kernel_block_size", None)
            kernel_bs = (
                int(kbs_attr)
                if (kbs_attr is not None and 0 < int(kbs_attr) < bs_spec)
                else bs_spec
            )
            tsb = int(getattr(builder, "_tail_sub_blk", _TAIL_SUB_BLK) or _TAIL_SUB_BLK)
            n_sub = max(1, kernel_bs // max(1, tsb))
            for d_b in dst_blks_b:
                for si in range(n_sub):
                    k_sub = d_b * n_sub + si
                    old_s = builder._local_tail_lru.pop(k_sub, None)
                    builder._local_tail_owner.pop(k_sub, None)
                    if old_s is not None:
                        builder._local_tail_free.append(old_s)
            builder._local_tail_dec_cache_key = None
            builder._local_tail_dec_prev_sl = None


def invalidate_sidecars_on_block_zero(
    block_ids: Any,
    layers: Any = None,
    *,
    block_stride: int = 1,
    layer_strides: dict[Any, int] | None = None,
    num_blocks: int | None = None,
) -> None:
    """Invalidate GigaKV per-block sidecars when `KVBlockZeroer.zero_block_ids` clears blocks."""
    raw_blks: list[int] = []
    if isinstance(block_ids, torch.Tensor):
        raw_blks = [int(x) for x in block_ids.reshape(-1).tolist()]
    elif block_ids is not None:
        raw_blks = [int(x) for x in block_ids]
    if not raw_blks:
        return
    default_stride = max(1, int(block_stride))
    target_layers = list(layers) if layers is not None else list(_ACTIVE_LAYERS)
    for layer in target_layers:
        stride_l = _resolve_layer_block_stride(
            layer, layer_strides, num_blocks, default_stride
        )
        blks = (
            [b * stride_l + j for b in raw_blks for j in range(stride_l)]
            if stride_l > 1
            else raw_blks
        )
        adc = getattr(layer, "_mkv_anchor_dc_slab", None)
        b2s = getattr(layer, "_mkv_blk_to_sink", None)
        smap = getattr(layer, "_mkv_blk_to_sink_map", None)
        ctrl = getattr(layer, "_mkv_nested_controller", None)
        st = getattr(layer, "_mkv_nested_staging", None)
        po = getattr(layer, "_mkv_nested_page_owner", None)
        impl_obj = getattr(layer, "impl", None)
        for b in blks:
            if isinstance(adc, torch.Tensor) and 0 <= b < adc.shape[0]:
                adc[b].zero_()
            if impl_obj is not None:
                impl_obj._evict_sink_block(layer, b)
            elif isinstance(b2s, torch.Tensor) and 0 <= b < b2s.shape[0]:
                b2s[b] = -1
                if isinstance(smap, dict):
                    smap.pop(b, None)
            if ctrl is not None:
                c_tiers = getattr(ctrl, "tiers", None)
                c_has = (
                    b in ctrl._pages
                    or b in getattr(ctrl, "_registered_pages", ())
                    or (isinstance(c_tiers, dict) and b in c_tiers)
                    or (
                        isinstance(c_tiers, torch.Tensor)
                        and 0 <= b < int(c_tiers.shape[0])
                        and int(getattr(ctrl, "_tiers_py", ())[b]) != 0
                        if len(getattr(ctrl, "_tiers_py", ())) > b >= 0
                        else (isinstance(c_tiers, torch.Tensor) and 0 <= b < int(c_tiers.shape[0]))
                    )
                )
                if c_has:
                    ctrl.evict_page(b)
            if isinstance(st, dict):
                st.pop(b, None)
            if isinstance(po, dict):
                po.pop(b, None)
    if layers is None:
        for builder in list(_ACTIVE_BUILDERS):
            stride_b = _resolve_builder_block_stride(
                builder, layer_strides, num_blocks, default_stride
            )
            blks_b = (
                [b * stride_b + j for b in raw_blks for j in range(stride_b)]
                if stride_b > 1
                else raw_blks
            )
            bs_spec = int(getattr(getattr(builder, "kv_cache_spec", None), "block_size", 64) or 64)
            kbs_attr = getattr(builder, "kernel_block_size", None)
            kernel_bs = (
                int(kbs_attr)
                if (kbs_attr is not None and 0 < int(kbs_attr) < bs_spec)
                else bs_spec
            )
            tsb = int(getattr(builder, "_tail_sub_blk", _TAIL_SUB_BLK) or _TAIL_SUB_BLK)
            n_sub = max(1, kernel_bs // max(1, tsb))
            for b in blks_b:
                for si in range(n_sub):
                    k_sub = b * n_sub + si
                    old_s = builder._local_tail_lru.pop(k_sub, None)
                    builder._local_tail_owner.pop(k_sub, None)
                    if old_s is not None:
                        builder._local_tail_free.append(old_s)
            builder._local_tail_dec_cache_key = None
            builder._local_tail_dec_prev_sl = None


def unlock_cudagraph_workspaces(layers: Any = None) -> None:
    """Unlock captured CUDA-graph workspace guards on `release_graphs()` / recapture."""
    target_layers = list(layers) if layers is not None else list(_ACTIVE_LAYERS)
    for layer in target_layers:
        layer._mkv_cg_locked = False
        layer._mkv_has_served_live_step = False
    if layers is None:
        for builder in list(_ACTIVE_BUILDERS):
            builder._cg_locked = False
            builder._in_cg_capture = False
            builder._has_served_live_step = False


def _scratch_kv_put(key: str, buf: torch.Tensor, dev: torch.device) -> None:
    """Insert `buf` into bounded `_SCRATCH_KV` LRU (`<= _MAX_SCRATCH_STREAMS_PER_DEV`
    non-default streams per device) so ephemeral CUDA streams never leak VRAM forever."""
    with _CACHE_LOCK:
        _SCRATCH_KV[key] = buf
        _SCRATCH_KV.move_to_end(key)
        if ":s" in key:
            dev_prefix = key.split(":s", 1)[0] + ":s"
            stream_keys = [k for k in _SCRATCH_KV if k.startswith(dev_prefix)]
            while len(stream_keys) > _MAX_SCRATCH_STREAMS_PER_DEV:
                evict_k = stream_keys.pop(0)
                evict_buf = _SCRATCH_KV.pop(evict_k, None)
                if evict_buf is not None and dev.type == "cuda":
                    with contextlib.suppress(Exception):
                        evict_buf.record_stream(torch.cuda.current_stream(dev))


_P16_AUTO_LOGGED = False
_LOCAL_TAIL_AUTO_OFF_LOGGED = False


def _is_anchor_page_16_env_enabled() -> bool:
    """Boolean-consistent wrapper accepting 1/true/yes/on and 0/false/no/off."""
    raw = os.environ.get("VLLM_MANIFOLD_ANCHOR_PAGE_16", "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    return os.environ.get("MANIFOLD_KV_PAGE_SIZE", "").strip() == "16"


def _should_use_anchor_page_16(
    block_size: int,
    *,
    has_kv_transfer: bool = False,
    spec_scb: int | None = None,
    preset_name: str | None = None,
    head_size: int | None = None,
) -> bool:
    """Unified P=16 Anchor-Page predicate across `customize_spec`, `get_kv_cache_shape`,
    `MetadataBuilder`, `get_cudagraph_support`, and `profile_run()`."""
    global _P16_AUTO_LOGGED
    if has_kv_transfer:
        return False
    raw_env = os.environ.get("VLLM_MANIFOLD_ANCHOR_PAGE_16", "").strip().lower()
    explicit_off = raw_env in ("0", "false", "no", "off")
    if block_size == 1:
        if explicit_off:
            return False
        cfg_bs = 0
        cfg_has_kvt = False
        try:
            from vllm.config import get_current_vllm_config

            cfg_p16 = get_current_vllm_config()
            cfg_has_kvt = getattr(cfg_p16, "kv_transfer_config", None) is not None
            cfg_bs = int(
                getattr(getattr(cfg_p16, "cache_config", None), "block_size", 0) or 0
            )
        except Exception:
            pass
        if cfg_has_kvt or cfg_bs > _ANCHOR_PAGE_SIZE:
            return False
        if _is_anchor_page_16_env_enabled():
            return True
        return cfg_bs == _ANCHOR_PAGE_SIZE
    if block_size != _ANCHOR_PAGE_SIZE:
        return False
    if (
        spec_scb is not None
        and preset_name is not None
        and preset_name in MANIFOLD_PRESETS
        and head_size is not None
    ):
        return int(spec_scb) == int(
            anchor_page_slot_size(head_size, preset_name, page_size=_ANCHOR_PAGE_SIZE)
        )
    if explicit_off:
        return False
    if not _is_anchor_page_16_env_enabled() and not _P16_AUTO_LOGGED:
        _P16_AUTO_LOGGED = True
        logger.info(
            "GigaKV: activating P=16 Causal Anchor-Page mode for block_size=16 "
            "(set VLLM_MANIFOLD_ANCHOR_PAGE_16=0 to force B=16 inline-DC)."
        )
    return True


def _compiler_disable(fn):
    comp = getattr(torch, "compiler", None)
    disable_fn = getattr(comp, "disable", None)
    if callable(disable_fn):
        return disable_fn(fn)
    return fn


def _is_scratch_prefill_enabled() -> bool:
    """True when fast bounded-slab chunk-and-merge FlashAttention prefill is active.

    Default is ON (`<= 16 MiB` single shared flat slab per device, pre-reserved during
    `profile_run()` so `gpu_memory_utilization=0.95..1.0` never OOMs). Set
    `VLLM_MANIFOLD_USE_SCRATCH_PREFILL=0` to force zero-scratch direct Triton prefill.
    """
    return _parse_env_bool("VLLM_MANIFOLD_USE_SCRATCH_PREFILL", default=True)


_MAX_UNIFORM_VERIFY_QLEN: int = 20
_DEFAULT_LOCAL_TAIL_BUDGET_BYTES: int = 512 << 20
_DEFAULT_SINK_BUDGET_BYTES: int = 512 << 20


def _parse_pos_int_env(name: str) -> int:
    raw = os.environ.get(name, "").strip()
    if raw and raw.isascii() and raw.isdigit():
        v = int(raw)
        if v > 0:
            return v
    return 0


def _resolve_want_local_tail(
    preset_name: str | None,
    *,
    is_sliding_window: bool = False,
    max_num_seqs: int = 0,
) -> bool:
    """Shared local-tail enablement policy used identically by `profile_run()` and
    `ManifoldAttentionMetadataBuilder.__init__` so pre-allocation matches runtime 1:1."""
    global _LOCAL_TAIL_AUTO_OFF_LOGGED
    local_tail_env = os.environ.get("VLLM_MANIFOLD_LOCAL_TAIL", "auto").strip().lower()
    if local_tail_env in ("0", "false", "no", "off"):
        return False
    if local_tail_env in ("1", "true", "yes", "on"):
        return True
    explicit_slots = _parse_pos_int_env("VLLM_MANIFOLD_LOCAL_TAIL_SLOTS")
    if is_sliding_window:
        return False
    needs_tail = True
    is_2b_preset = False
    if preset_name is not None and preset_name in MANIFOLD_PRESETS:
        preset_obj = get_manifold_preset(preset_name)
        is_2b_preset = preset_obj.k_bits <= 2 or preset_obj.v_bits <= 2
        needs_tail = is_2b_preset or is_auto_demote_enabled()
    if not needs_tail:
        return False
    if explicit_slots > 0:
        return True
    if max_num_seqs >= 256:
        if is_2b_preset and not _LOCAL_TAIL_AUTO_OFF_LOGGED:
            _LOCAL_TAIL_AUTO_OFF_LOGGED = True
            logger.info(
                "GigaKV: auto-disabling BF16 local_tail on %s because max_num_seqs=%d >= 256 "
                "(set VLLM_MANIFOLD_LOCAL_TAIL_SLOTS=<N> to keep a bounded LRU tail active).",
                preset_name,
                max_num_seqs,
            )
        return False
    return True


def _resolve_local_tail_cap(
    max_num_seqs: int,
    use_local_tail: bool,
    slack: int,
    *,
    num_layers: int = 0,
    num_kv_heads: int = 0,
    head_size: int = 0,
    tail_sub_blk: int = _TAIL_SUB_BLK,
    tail_ring_pages: int = 1,
) -> int:
    """Shared local-tail capacity formula used identically by `profile_run()` and
    `ManifoldAttentionMetadataBuilder.__init__` to guarantee zero post-profile resize
    while bounding aggregate sidecar VRAM <= 512 MiB across all layers by default."""
    slots_override = _parse_pos_int_env("VLLM_MANIFOLD_LOCAL_TAIL_SLOTS")
    if slots_override > 0:
        return slots_override
    raw_cap = max(2, 2 * max_num_seqs) if use_local_tail else max(2, max_num_seqs + slack)
    if (
        use_local_tail
        and num_layers > 0
        and num_kv_heads > 0
        and head_size > 0
        and tail_sub_blk > 0
    ):
        # 2 sides (K+V) * 2 B (BF16/FP16) = 4 B per (tok, Hk, D)
        bytes_per_slot_all_layers = (
            int(num_layers)
            * int(tail_sub_blk)
            * max(1, int(tail_ring_pages))
            * 4
            * int(num_kv_heads)
            * int(head_size)
        )
        if bytes_per_slot_all_layers > 0:
            budget_cap = max(2, _DEFAULT_LOCAL_TAIL_BUDGET_BYTES // bytes_per_slot_all_layers)
            raw_cap = min(raw_cap, budget_cap)
    return max(2, raw_cap)


def _has_bp_tail_spec_field() -> bool:
    """True only on vLLM builds exposing `AttentionSpec.extra_blocks_per_req`."""
    try:
        from vllm.v1.kv_cache_interface import AttentionSpec as _ASpec

        fields = getattr(_ASpec, "__dataclass_fields__", None)
        return isinstance(fields, dict) and ("extra_blocks_per_req" in fields)
    except Exception:
        return False


def _get_cu_seqlens_2(device: torch.device, n: int) -> torch.Tensor:
    # Immutable read-only [0, n] tensor: key by canonical device (not stream) so
    # CUDA-graph capture / non-default streams hit the pre-populated GPU entry!
    key = (_scratch_device_key(device), int(n))
    with _CACHE_LOCK:
        t = _CU_SEQLENS_2_CACHE.get(key)
        if t is not None:
            return t
    if _is_graph_capturing(device):
        # Pure-GPU construction (zero pageable H2D during capture)
        t = torch.zeros((2,), device=device, dtype=torch.int32)
        t[1].fill_(int(n))
        return t
    with torch.inference_mode(False), torch.no_grad():
        t = torch.tensor([0, int(n)], device=device, dtype=torch.int32)
    with _CACHE_LOCK:
        if len(_CU_SEQLENS_2_CACHE) >= 256:
            _CU_SEQLENS_2_CACHE.clear()
        _CU_SEQLENS_2_CACHE[key] = t
    return t


def clear_scratch_kv() -> None:
    """Release the cached shared prefill dequant scratch slab(s)."""
    with _CACHE_LOCK:
        _SCRATCH_KV.clear()
        _CU_SEQLENS_2_CACHE.clear()


def scratch_kv_bytes(device: torch.device | str | None = None) -> int:
    """Total BF16 bytes currently allocated across the shared `_SCRATCH_KV` slab(s)."""
    target = torch.device(device) if device is not None else None
    total = 0
    with _CACHE_LOCK:
        items = list(_SCRATCH_KV.items())
    for k_dev, buf in items:
        base_dev = k_dev.split(":s", 1)[0]
        kd = torch.device(base_dev)
        if target is None or (
            kd.type == target.type
            and (target.index is None or kd.index == target.index)
        ):
            total += buf.numel() * buf.element_size()
    return total


def _reserve_scratch_kv(
    device: torch.device,
    Hk: int,
    D: int,
    *,
    max_num_batched_tokens: int | None = None,
    block_size: int = 64,
    max_model_len: int = 0,
    max_slab_bytes: int | None = None,
) -> int:
    """Pre-allocate (or verify) the single shared bounded flat BF16 slab on `device`.

    Called during `profile_run()` (BEFORE vLLM computes available KV cache memory) and
    idempotently in `_reserve_workspace()`, guaranteeing 0 extra post-profiling allocations
    and 0 OOM even at `gpu_memory_utilization=1.0`, across all layers and heterogeneous
    `(Hk, D)` shapes (e.g. Gemma-4 D=256/512). Returns the reserved token capacity.
    """
    if Hk <= 0 or D <= 0:
        return 0
    dev = _canon_device(device)
    slab_cap = resolve_dequant_slab_tokens(
        max_num_batched_tokens=max_num_batched_tokens,
        block_size=block_size,
        num_kv_heads=Hk,
        head_size=D,
        max_slab_bytes=max_slab_bytes,
    )
    bs = max(1, int(block_size))
    if max_model_len > 0:
        alloc_len = min(((int(max_model_len) + bs - 1) // bs) * bs, slab_cap)
    else:
        alloc_len = slab_cap
    byte_cap = resolve_dequant_slab_bytes(max_slab_bytes)
    max_elems = byte_cap // 2  # BF16 = 2 bytes/elem
    need_elems = min(max_elems, 2 * alloc_len * int(Hk) * int(D))
    if need_elems <= 0:
        return 0
    key = _scratch_stream_key(dev)
    with _CACHE_LOCK:
        buf = _SCRATCH_KV.get(key)
        if buf is not None and buf.numel() >= need_elems and buf.numel() <= max_elems:
            _SCRATCH_KV.move_to_end(key)
            return alloc_len
    if _is_graph_capturing(dev):
        return slab_cap
    if buf is not None and dev.type == "cuda":
        with contextlib.suppress(Exception):
            buf.record_stream(torch.cuda.current_stream(dev))
    with torch.inference_mode(False), torch.no_grad():
        new_slab = torch.empty((need_elems,), device=dev, dtype=torch.bfloat16)
    _scratch_kv_put(key, new_slab, dev)
    return alloc_len


def _get_scratch_kv(
    device: torch.device,
    kv_len: int,
    Hk: int,
    D: int,
    *,
    max_slab_tokens: int | None = None,
    max_slab_bytes: int | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return strictly bounded 16-bit (`bfloat16`/`float16`) `(k_slab, v_slab)` views from the
    single shared device slab.

    NEVER sizes to `max_model_len`: capped strictly to
    `resolve_dequant_slab_tokens(..., num_kv_heads=Hk, head_size=D)` (`<= 4096` tokens AND
    `<= 16 MiB` default / `<= 32 MiB` hard ceiling). Callers with `kv_len > cap` MUST
    chunk-and-merge over bounded slabs.
    """
    view_dt = dtype if dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    cap = resolve_dequant_slab_tokens(
        max_num_batched_tokens=max_slab_tokens,
        block_size=1,
        num_kv_heads=Hk,
        head_size=D,
        max_slab_bytes=max_slab_bytes,
    )
    if kv_len > cap:
        raise ValueError(
            f"ManifoldKV scratch slab request kv_len={kv_len} exceeds bounded slab cap={cap}; "
            "chunk-and-merge over bounded slabs <= min(max_num_batched_tokens, 4096) and <= 32 MiB."
        )
    dev = _canon_device(device)
    byte_cap = resolve_dequant_slab_bytes(max_slab_bytes)
    max_elems = byte_cap // 2
    side_elems = int(kv_len) * int(Hk) * int(D)
    need_elems = 2 * side_elems
    if need_elems > max_elems:
        raise ValueError(
            f"ManifoldKV scratch slab request ({need_elems * 2} B) exceeds bounded byte cap ({byte_cap} B)."
        )
    key = _scratch_stream_key(dev)
    with _CACHE_LOCK:
        buf = _SCRATCH_KV.get(key)
        if buf is not None and buf.numel() >= need_elems and buf.numel() <= max_elems:
            if not _is_graph_capturing(dev):
                _SCRATCH_KV.move_to_end(key)
        else:
            buf = None
    if buf is None:
        alloc_len = min(cap, max(kv_len, ((max(kv_len, 256) + 255) // 256) * 256))
        alloc_elems = min(max_elems, max(need_elems, 2 * alloc_len * int(Hk) * int(D)))
        with _CACHE_LOCK:
            old_buf = _SCRATCH_KV.get(key)
        with torch.inference_mode(False), torch.no_grad():
            buf = torch.empty((alloc_elems,), device=dev, dtype=torch.bfloat16)
        if not _is_graph_capturing(dev):
            if old_buf is not None and dev.type == "cuda":
                with contextlib.suppress(Exception):
                    old_buf.record_stream(torch.cuda.current_stream(dev))
            _scratch_kv_put(key, buf, dev)
    buf_typed = buf if buf.dtype == view_dt else buf.view(view_dt)
    k_view = buf_typed[:side_elems].view(kv_len, Hk, D)
    v_view = buf_typed[side_elems : 2 * side_elems].view(kv_len, Hk, D)
    return k_view, v_view


class ManifoldAttentionBackend(TurboQuantAttentionBackend):
    """Out-of-tree vLLM v1 backend for GigaKV (`giga_*` and compat `manifold_*`) KV dtypes."""

    accept_output_buffer: ClassVar[bool] = True
    forward_includes_kv_cache_update: ClassVar[bool] = False
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = _MANIFOLD_DTYPES
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16, torch.float16]
    _preset_name: ClassVar[str | None] = None

    @staticmethod
    def get_kv_cache_shape(
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_size: int,
        cache_dtype_str: str = "giga_5b5b",
    ) -> tuple[int, ...]:
        has_kv_transfer = False
        try:
            from vllm.config import get_current_vllm_config

            has_kv_transfer = getattr(get_current_vllm_config(), "kv_transfer_config", None) is not None
        except Exception:
            pass
        if _should_use_anchor_page_16(int(block_size), has_kv_transfer=has_kv_transfer):
            ss = anchor_page_slot_size(
                head_size, cache_dtype_str, page_size=_ANCHOR_PAGE_SIZE
            )
        else:
            ss = slot_size(head_size, cache_dtype_str, block_size=block_size)
        return (num_blocks, num_kv_heads, block_size, ss)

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
        """Compute exact per-head packed slot size (and 1-page / 2-page commit BlockPool
        tail count, supporting both `B=64` and APC-safe `P=16` Causal Anchor-Page mode)."""
        if not hasattr(spec, "state_content_bytes"):
            raise RuntimeError(
                "GigaKV requires vLLM V1 with custom packed AttentionSpec.state_content_bytes "
                "(vllm>=0.20.2). Upgrade with: pip install 'vllm>=0.20.2' 'gigakv[vllm]'"
            )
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

        has_kv_transfer = False
        has_spec_decode = False
        cfg_cur = None
        try:
            from vllm.config import get_current_vllm_config

            cfg_cur = get_current_vllm_config()
            has_spec_decode = getattr(cfg_cur, "speculative_config", None) is not None
            has_kv_transfer = getattr(cfg_cur, "kv_transfer_config", None) is not None
        except Exception:
            pass
        use_anchor16 = _should_use_anchor_page_16(
            int(spec.block_size), has_kv_transfer=has_kv_transfer
        )
        tail_sub_blk = _ANCHOR_PAGE_SIZE if use_anchor16 else _TAIL_SUB_BLK
        if use_anchor16:
            ss = anchor_page_slot_size(
                spec.head_size, preset_name, page_size=_ANCHOR_PAGE_SIZE
            )
        else:
            eff_block_size = 64 if spec.block_size == 1 else spec.block_size
            ss = slot_size(spec.head_size, preset_name, block_size=eff_block_size)

        replace_kwargs: dict[str, Any] = {"state_content_bytes": ss}
        if use_anchor16 and hasattr(spec, "page_size_padded"):
            real_page_bytes = int(spec.block_size) * int(spec.num_kv_heads) * int(ss)
            # Align per-block sidecar budget (`4*Hk*D + 4 B`) up to 16 B (`4*Hk*D + 16`)
            # so `16 * customize_spec(bs=1).page_size_bytes == customize_spec(bs=16).page_size_bytes`
            # and `page_size_padded % 16 == 0` across Gemma-4 D=256/512 and hybrid probes.
            per_blk_sidecar = (
                (4 * int(spec.num_kv_heads) * int(spec.head_size) + 4 + 15) // 16
            ) * 16
            if int(spec.block_size) == _ANCHOR_PAGE_SIZE:
                sidecar_bytes = per_blk_sidecar
            else:
                sidecar_bytes = per_blk_sidecar // _ANCHOR_PAGE_SIZE
            min_padded = real_page_bytes + sidecar_bytes
            cur_padded = getattr(spec, "page_size_padded", None)
            replace_kwargs["page_size_padded"] = (
                max(int(cur_padded), min_padded)
                if cur_padded is not None
                else min_padded
            )
        elif (
            not use_anchor16
            and int(spec.block_size) > 1
            and hasattr(spec, "page_size_padded")
            and cfg_cur is not None
        ):
            # Heterogeneous (Hk, D) affine-scale alignment (e.g. Gemma-4 SWA D=256 vs Global D=512):
            # GigaKV's +4 B/h/t scale constant makes p_swa / p_glb = 2.0118 instead of 2.000,
            # causing vLLM's unify_kv_cache_spec_page_size to pad Global by +101% instead of
            # scaling Global block_size 64 -> 128. Align p_small up by <= 5% to p_large // k
            # so vLLM scales block_size *= k with ~0.6% slack instead of +101% waste!
            model_cfg_cur = getattr(cfg_cur, "model_config", None)
            hf_raw = getattr(model_cfg_cur, "hf_config", None)
            hf_cfg = (
                getattr(model_cfg_cur, "hf_text_config", None)
                or getattr(hf_raw, "text_config", None)
                or hf_raw
            )
            if hf_cfg is not None:
                par_cfg_cur = getattr(cfg_cur, "parallel_config", None)
                tp_sz = (
                    1
                    if bool(getattr(par_cfg_cur, "enable_dp_attention", False))
                    else max(1, int(getattr(par_cfg_cur, "tensor_parallel_size", 1) or 1))
                )

                def _pos_ints(val: Any) -> list[int]:
                    if isinstance(val, bool) or val is None:
                        return []
                    if isinstance(val, (int, float)):
                        iv = int(val)
                        return [iv] if iv > 0 else []
                    if isinstance(val, (list, tuple)):
                        out_i: list[int] = []
                        for x in val:
                            if not isinstance(x, bool) and isinstance(x, (int, float)) and int(x) > 0:
                                out_i.append(int(x))
                        return out_i
                    return []

                def _cfg_get(obj: Any, key: str) -> Any:
                    if isinstance(obj, dict):
                        return obj.get(key)
                    return getattr(obj, key, None)

                cand_geoms: set[tuple[int, int]] = set()
                base_hks = _pos_ints(_cfg_get(hf_cfg, "num_key_value_heads"))
                base_ds = _pos_ints(_cfg_get(hf_cfg, "head_dim"))
                if not base_ds:
                    hs_c = _pos_ints(_cfg_get(hf_cfg, "hidden_size"))
                    nh_c = _pos_ints(_cfg_get(hf_cfg, "num_attention_heads"))
                    if hs_c and nh_c and nh_c[0] > 0 and (hs_c[0] % nh_c[0]) == 0:
                        base_ds = [hs_c[0] // nh_c[0]]
                if not base_hks:
                    base_hks = _pos_ints(_cfg_get(hf_cfg, "num_attention_heads"))
                if base_hks and base_ds:
                    if len(base_hks) == len(base_ds) and len(base_hks) > 1:
                        for bhk, bd in zip(base_hks, base_ds):
                            cand_geoms.add((max(1, bhk // tp_sz), bd))
                    else:
                        for bhk in set(base_hks):
                            for bd in set(base_ds):
                                cand_geoms.add((max(1, bhk // tp_sz), bd))
                fallback_hk = base_hks[0] if base_hks else 0
                fallback_d = base_ds[0] if base_ds else 0
                for hk_attr, d_attr in (
                    ("num_global_key_value_heads", "global_head_dim"),
                    ("num_key_value_heads", "global_head_dim"),
                    ("num_key_value_heads", "sliding_window_head_dim"),
                ):
                    ghks = _pos_ints(_cfg_get(hf_cfg, hk_attr)) or ([fallback_hk] if fallback_hk > 0 else [])
                    gds = _pos_ints(_cfg_get(hf_cfg, d_attr))
                    for ghk in set(ghks):
                        for gd in set(gds):
                            cand_geoms.add((max(1, ghk // tp_sz), gd))
                plc = _cfg_get(hf_cfg, "per_layer_config")
                if isinstance(plc, (list, tuple)):
                    for pc in plc:
                        phks = _pos_ints(_cfg_get(pc, "num_key_value_heads")) or (
                            [fallback_hk] if fallback_hk > 0 else []
                        )
                        pds = _pos_ints(_cfg_get(pc, "head_dim")) or (
                            [fallback_d] if fallback_d > 0 else []
                        )
                        for phk in set(phks):
                            for pd in set(pds):
                                cand_geoms.add((max(1, phk // tp_sz), pd))
                if len(cand_geoms) >= 2:
                    p_small = int(spec.block_size) * int(spec.num_kv_heads) * int(ss)
                    best_pad: int | None = None
                    for c_hk, c_d in cand_geoms:
                        if c_d not in (64, 128, 256, 512):
                            continue
                        c_ss = int(slot_size(c_d, preset_name, block_size=int(spec.block_size)))
                        p_large = int(spec.block_size) * int(c_hk) * c_ss
                        if p_large <= p_small:
                            continue
                        k_mul = round(p_large / p_small)
                        if (
                            k_mul >= 2
                            and k_mul * p_small < p_large <= int(k_mul * p_small * 1.05)
                            and (p_large % k_mul) == 0
                        ):
                            cand_p = p_large // k_mul
                            if best_pad is None or cand_p < best_pad:
                                best_pad = cand_p
                    if best_pad is not None:
                        cur_padded = getattr(spec, "page_size_padded", None)
                        replace_kwargs["page_size_padded"] = (
                            max(int(cur_padded), best_pad)
                            if cur_padded is not None
                            else best_pad
                        )

        if hasattr(spec, "extra_blocks_per_req"):
            # P=16 Anchor-Page, stock vLLM spec-decode, PD-disaggregation (`kv_transfer_config`),
            # non-64-divisible block sizes (`80/96/112/...`), and >=4b4b presets (unless
            # VLLM_MANIFOLD_BP_TAIL=1 is explicitly set) bypass BlockPool tails to save 3-4 blks/req!
            spec_sw = _normalize_sliding_window(getattr(spec, "sliding_window", None))
            cfg_seqs_bp = int(
                getattr(getattr(cfg_cur, "scheduler_config", None), "max_num_seqs", 0) or 0
            )
            want_bp_tail = _parse_env_bool("VLLM_MANIFOLD_BP_TAIL", default=False) or (
                _resolve_want_local_tail(
                    preset_name,
                    is_sliding_window=(spec_sw is not None and spec_sw > 0),
                    max_num_seqs=cfg_seqs_bp,
                )
            )
            if (
                use_anchor16
                or has_spec_decode
                or has_kv_transfer
                or not want_bp_tail
                or not _is_tail_block_size_compatible(int(spec.block_size), tail_sub_blk)
            ):
                extra_blks = 0
            else:
                extra_blks = compute_bp_tail_layout(
                    spec.block_size,
                    ss,
                    spec.head_size,
                    tail_sub_blk=tail_sub_blk,
                    tail_ring_pages=1,
                )[0]
            replace_kwargs["extra_blocks_per_req"] = extra_blks
        return replace(spec, **replace_kwargs)

    @staticmethod
    def get_name() -> str:
        return "MANIFOLD_KV"

    @classmethod
    def get_preferred_block_size(cls, default_block_size: int) -> int:
        has_kv_transfer = False
        try:
            from vllm.config import get_current_vllm_config

            has_kv_transfer = getattr(get_current_vllm_config(), "kv_transfer_config", None) is not None
        except Exception:
            pass
        if _is_anchor_page_16_env_enabled() and not has_kv_transfer:
            return _ANCHOR_PAGE_SIZE
        return max(64, default_block_size)

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        if kv_cache_spec is not None:
            scb = getattr(kv_cache_spec, "state_content_bytes", None)
            hs = getattr(kv_cache_spec, "head_size", None)
            if scb is not None and hs is not None and int(scb) > 0 and int(hs) > 0:
                scb_i = int(scb)
                hs_i = int(hs)
                qmode = getattr(kv_cache_spec, "kv_quant_mode", None)
                preset_cand = (
                    qmode.name.lower()
                    if (qmode is not None and getattr(qmode, "is_manifold", False))
                    else None
                )
                if preset_cand not in MANIFOLD_PRESETS:
                    try:
                        from vllm.config import get_current_vllm_config

                        c_dt = getattr(
                            getattr(get_current_vllm_config(), "cache_config", None),
                            "cache_dtype",
                            None,
                        )
                        if isinstance(c_dt, str) and c_dt in MANIFOLD_PRESETS:
                            preset_cand = c_dt
                    except Exception:
                        pass
                if preset_cand in MANIFOLD_PRESETS:
                    if scb_i == int(
                        anchor_page_slot_size(hs_i, preset_cand, page_size=_ANCHOR_PAGE_SIZE)
                    ):
                        return [_ANCHOR_PAGE_SIZE]
                else:
                    inline_ss = {
                        int(slot_size(hs_i, p_n, block_size=64))
                        for p_n in MANIFOLD_PRESETS
                    }
                    if scb_i not in inline_ss and any(
                        scb_i
                        == int(anchor_page_slot_size(hs_i, p_n, page_size=_ANCHOR_PAGE_SIZE))
                        for p_n in MANIFOLD_PRESETS
                    ):
                        return [_ANCHOR_PAGE_SIZE]
        return [MultipleOf(16)]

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
    def get_supported_head_sizes(cls) -> list[int]:
        return [64, 128, 256, 512]

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size in (64, 128, 256, 512)

    @classmethod
    def supports_compute_capability(cls, capability: Any) -> bool:
        if capability is None:
            return True
        if isinstance(capability, tuple) and len(capability) >= 2:
            return (int(capability[0]), int(capability[1])) >= (7, 0)
        maj = getattr(capability, "major", None)
        minor = getattr(capability, "minor", None)
        if maj is not None and minor is not None:
            return (int(maj), int(minor)) >= (7, 0)
        if isinstance(capability, str):
            s = capability.strip().lower().removeprefix("sm_").removeprefix("compute_")
            if "." in s:
                parts = s.split(".", 1)
                if parts[0].isdigit() and parts[1].isdigit():
                    return (int(parts[0]), int(parts[1])) >= (7, 0)
            elif s.isdigit():
                val = int(s)
                return val >= 70 if val >= 10 else val >= 7
        try:
            return int(capability) >= 70
        except Exception:
            logger.warning(
                "ManifoldAttentionBackend.supports_compute_capability: unrecognized "
                "capability %r; failing closed.",
                capability,
            )
            return False

    @classmethod
    def supports_attn_type(cls, attn_type: Any) -> bool:
        if attn_type == AttentionType.DECODER:
            return True
        if isinstance(attn_type, str) and attn_type.strip().lower() == "decoder":
            return True
        name = getattr(attn_type, "name", None)
        return isinstance(name, str) and name.strip().upper() == "DECODER"

    @classmethod
    def supported_kv_cache_layouts(cls) -> Any:
        kv_layout_enum = None
        for mod_name in ("vllm.v1.kv_cache_layout", "vllm.v1.kv_cache_interface"):
            try:
                m = importlib.import_module(mod_name)
                kv_layout_enum = getattr(m, "KVCacheLayout", None)
                if kv_layout_enum is not None:
                    break
            except Exception:
                continue
        if kv_layout_enum is None:
            return None
        # `as_planar_subblocks` supports all 4 block-contiguous NHD & HND layouts
        # (LBNHC, BLNHC, LBHNC, BLHNC) for both B=64 and P=16. Putting BLNHC first
        # unlocks vLLM's `_get_packed_kv_cache_groups()` for 0% padding on Gemma-4 /
        # drafters while intersecting FlashInfer SM100 (LBHNC, BLHNC) & CPU_ATTN (LBHNC).
        layouts = tuple(
            v
            for name in ("BLNHC", "LBNHC", "BLHNC", "LBHNC")
            if (v := getattr(kv_layout_enum, name, None)) is not None
        )
        return layouts if layouts else None

    @classmethod
    def supports_sink(cls) -> bool:
        return True

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True

    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls) -> bool:
        return False

    @classmethod
    def supports_non_causal(cls) -> bool:
        raw = os.environ.get("GIGAKV_NON_CAUSAL_NATIVE", "1").strip().lower()
        return raw not in ("0", "false", "no", "off")

    @staticmethod
    def use_cascade_attention(*args, **kwargs) -> bool:
        return False


class ManifoldAttentionMetadataBuilder(TurboQuantMetadataBuilder):
    """Metadata builder for GigaKV / ManifoldKV-v2 with BlockPool-backed tail tables."""

    _cudagraph_support: ClassVar[AttentionCGSupport] = (
        AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
    )

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        try:
            super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        except TypeError:
            self.kv_cache_spec = kv_cache_spec
            self.layer_names = layer_names
            self.vllm_config = vllm_config
            self.device = device
        if getattr(self, "kv_cache_spec", None) is None:
            self.kv_cache_spec = kv_cache_spec
        if getattr(self, "layer_names", None) is None:
            self.layer_names = layer_names
        if getattr(self, "vllm_config", None) is None:
            self.vllm_config = vllm_config
        if getattr(self, "device", None) is None:
            self.device = device
        self.device = _canon_device(self.device)
        if getattr(self, "reorder_batch_threshold", None) is None:
            self.reorder_batch_threshold = 1
        # Defensively release any max_model_len dequant scratch buffers a parent
        # TurboQuantMetadataBuilder may have allocated during super().__init__().
        for _attr in ("_dequant_k", "_dequant_v", "_scratch_k", "_scratch_v", "_kv_dequant_buf"):
            if getattr(self, _attr, None) is not None:
                setattr(self, _attr, None)
        max_num_seqs = max(1, int(self.vllm_config.scheduler_config.max_num_seqs))
        raw_batched = int(
            getattr(
                getattr(self.vllm_config, "scheduler_config", None),
                "max_num_batched_tokens",
                0,
            )
            or 0
        )
        self._dequant_slab_tokens = resolve_dequant_slab_tokens(
            max_num_batched_tokens=raw_batched if raw_batched > 0 else None,
            block_size=self.kv_cache_spec.block_size,
            num_kv_heads=self.kv_cache_spec.num_kv_heads,
            head_size=self.kv_cache_spec.head_size,
        )
        self._has_spec_decode = (
            getattr(self.vllm_config, "speculative_config", None) is not None
        )
        self._has_kv_transfer = (
            getattr(self.vllm_config, "kv_transfer_config", None) is not None
        )
        preset_name: str | None = None
        qmode = getattr(self.kv_cache_spec, "kv_quant_mode", None)
        if qmode is not None and getattr(qmode, "is_manifold", False):
            preset_name = qmode.name.lower()
        if (
            preset_name is None
            and get_kv_cache_dtype_from_layers is not None
            and layer_names
        ):
            try:
                layer_dtype = get_kv_cache_dtype_from_layers(
                    self.vllm_config, layer_names
                )
                if isinstance(layer_dtype, str) and layer_dtype in MANIFOLD_PRESETS:
                    preset_name = layer_dtype
            except Exception:  # noqa: BLE001
                pass
        if preset_name is None:
            cache_dtype = getattr(
                getattr(self.vllm_config, "cache_config", None),
                "cache_dtype",
                None,
            )
            if isinstance(cache_dtype, str) and cache_dtype in MANIFOLD_PRESETS:
                preset_name = cache_dtype
        self._preset_name = preset_name

        spec_scb = getattr(self.kv_cache_spec, "state_content_bytes", None)
        if self._has_kv_transfer:
            if (
                self.kv_cache_spec.block_size == _ANCHOR_PAGE_SIZE
                and spec_scb is not None
                and preset_name in MANIFOLD_PRESETS
                and int(spec_scb)
                == int(
                    anchor_page_slot_size(
                        self.kv_cache_spec.head_size,
                        preset_name,
                        page_size=_ANCHOR_PAGE_SIZE,
                    )
                )
            ):
                raise ValueError(
                    "GigaKV: KV cache spec was sized for P=16 Anchor-Page "
                    f"(state_content_bytes={spec_scb}), which is incompatible with "
                    "PD-disaggregation (kv_transfer_config). Ensure block_size>=64 "
                    "or set VLLM_MANIFOLD_ANCHOR_PAGE_16=0 when using kv_transfer_config."
                )
            self._use_anchor_page_16 = False
        else:
            self._use_anchor_page_16 = _should_use_anchor_page_16(
                int(self.kv_cache_spec.block_size),
                has_kv_transfer=False,
                spec_scb=spec_scb,
                preset_name=preset_name,
                head_size=int(self.kv_cache_spec.head_size),
            )
        self._tail_sub_blk = (
            _ANCHOR_PAGE_SIZE if self._use_anchor_page_16 else _TAIL_SUB_BLK
        )
        self._tail_ring_pages = 1
        self._max_tbt_cols = _MAX_BP_TAIL_BLOCKS
        tail_bs_ok = _is_tail_block_size_compatible(
            int(self.kv_cache_spec.block_size), self._tail_sub_blk
        )
        tail_triton_ok = bool(_HAVE_MANIFOLD_TRITON)
        self._use_bp_tail = (
            (not self._has_spec_decode)
            and (not self._has_kv_transfer)
            and (not self._use_anchor_page_16)
            and tail_bs_ok
            and tail_triton_ok
            and getattr(self.kv_cache_spec, "extra_blocks_per_req", 0) > 0
        )
        comp_cfg_sw = getattr(self.vllm_config, "compilation_config", None)
        sfc_sw = (
            getattr(comp_cfg_sw, "static_forward_context", None)
            if comp_cfg_sw is not None
            else None
        )
        # Inspect ONLY KV-owning (non-sharing) layers for sliding_window (only an owning
        # layer's SlidingWindowManager nullifies block_table[:, 0]); also detect consumer-only
        # groups so a separate consumer AttentionGroup never allocates a disjoint local_tail LRU.
        def _is_sfc_kv_sharing(lobj: Any) -> bool:
            if lobj is None:
                return False
            if getattr(lobj, "kv_sharing_target_layer_name", None) is not None:
                return True
            imp = getattr(lobj, "impl", None)
            return getattr(imp, "kv_sharing_target_layer_name", None) is not None

        owned_sfc_layers = (
            [sfc_sw.get(ln) for ln in (layer_names or ()) if ln in sfc_sw and not _is_sfc_kv_sharing(sfc_sw.get(ln))]
            if isinstance(sfc_sw, dict)
            else []
        )
        all_consumer_group = (
            isinstance(sfc_sw, dict)
            and bool(layer_names)
            and all(ln in sfc_sw and _is_sfc_kv_sharing(sfc_sw.get(ln)) for ln in layer_names)
        )
        sfc_has_sw = any(
            (_normalize_sliding_window(getattr(lo, "sliding_window", None)) or 0) > 0
            or (
                _normalize_sliding_window(
                    getattr(getattr(lo, "impl", None), "sliding_window", None)
                )
                or 0
            )
            > 0
            for lo in owned_sfc_layers
        )
        spec_sw_b = _normalize_sliding_window(
            getattr(self.kv_cache_spec, "sliding_window", None)
        )
        self._is_sliding_window = (spec_sw_b is not None and spec_sw_b > 0) or sfc_has_sw
        par_cfg_dbo = getattr(self.vllm_config, "parallel_config", None)
        has_dbo = bool(
            getattr(par_cfg_dbo, "enable_dbo", False)
            or int(getattr(par_cfg_dbo, "num_ubatches", 1) or 1) > 1
        )
        want_local_tail = _resolve_want_local_tail(
            preset_name,
            is_sliding_window=self._is_sliding_window,
            max_num_seqs=max_num_seqs,
        )
        # Stock vLLM speculative decoding, PD-disaggregation (`kv_transfer_config`),
        # Dual-Batch Overlap (DBO), consumer-only sharing groups, non-64-divisible block sizes,
        # and CPU-only runs bypass local tail to guarantee all tokens persist uniformly.
        self._use_local_tail = (
            (not self._use_bp_tail)
            and (not self._has_spec_decode)
            and (not self._has_kv_transfer)
            and (not has_dbo)
            and (not all_consumer_group)
            and (not self._use_anchor_page_16)
            and tail_bs_ok
            and tail_triton_ok
            and want_local_tail
        )
        self.supports_draft_decode_metadata_update = (
            (not self._use_bp_tail) and (not self._use_local_tail)
        )
        if not self._use_local_tail and owned_sfc_layers:
            for lo in owned_sfc_layers:
                if getattr(lo, "_mkv_local_tail_kv", None) is not None:
                    lo._mkv_local_tail_kv = None
                    lo._mkv_ready_sig = None
        if self._use_anchor_page_16 and owned_sfc_layers:
            p16_sp_init = _resolve_p16_spec_pad(self.kv_cache_spec)
            if p16_sp_init is not None:
                for lo in owned_sfc_layers:
                    lo._mkv_p16_spec_pad = p16_sp_init
        sched_cfg = getattr(self.vllm_config, "scheduler_config", None)
        cache_cfg = getattr(self.vllm_config, "cache_config", None)
        can_cont = bool(
            getattr(sched_cfg, "enable_chunked_prefill", False)
            or getattr(cache_cfg, "enable_prefix_caching", False)
            or self._has_spec_decode
        )
        slack = min(max_num_seqs, 4) if can_cont else min(max_num_seqs, 2)
        n_layers_cfg = int(
            getattr(
                getattr(getattr(self.vllm_config, "model_config", None), "hf_text_config", None)
                or getattr(getattr(self.vllm_config, "model_config", None), "hf_config", None),
                "num_hidden_layers",
                0,
            )
            or (len(layer_names) if layer_names else 0)
        )
        self._local_tail_cap = _resolve_local_tail_cap(
            max_num_seqs,
            self._use_local_tail,
            slack,
            num_layers=n_layers_cfg,
            num_kv_heads=int(getattr(self.kv_cache_spec, "num_kv_heads", 0) or 0),
            head_size=int(getattr(self.kv_cache_spec, "head_size", 0) or 0),
            tail_sub_blk=self._tail_sub_blk,
            tail_ring_pages=self._tail_ring_pages,
        )
        self._tail_slots = max(2, max_num_seqs + slack, self._local_tail_cap)
        self._local_tail_lru: OrderedDict[int, int] = OrderedDict()
        self._local_tail_owner: dict[int, Any] = {}
        self._local_tail_free: list[int] = list(range(self._local_tail_cap, 0, -1))
        self._local_tail_pending_free: list[int] = []
        comp_cfg = getattr(self.vllm_config, "compilation_config", None)
        max_cg = int(getattr(comp_cfg, "max_cudagraph_capture_size", 0) or 0)
        max_cg = max(
            max_cg,
            int(getattr(comp_cfg, "max_decode_tokens", 0) or 0),
            int(getattr(comp_cfg, "max_decode_requests", 0) or 0),
        )
        cg_sizes = getattr(comp_cfg, "cudagraph_capture_sizes", None)
        if cg_sizes:
            max_cg = max(max_cg, max(int(x) for x in cg_sizes))
        buf_cap = max(self._tail_slots + 64, self._local_tail_cap + 64, max_cg, 512)
        pin = is_pin_memory_available() and self.device.type != "cpu"
        with torch.inference_mode(False), torch.no_grad():
            self._bp_tail_blk_table = torch.zeros(
                (buf_cap, self._max_tbt_cols), device=self.device, dtype=torch.int32
            )
            self._local_tail_cpu_ring = [
                torch.zeros((buf_cap, 2), dtype=torch.int32, pin_memory=pin)
                for _ in range(_LOCAL_TAIL_RING_LEN)
            ]
        self._local_tail_cpu_events: list[Any] = [None] * _LOCAL_TAIL_RING_LEN
        self._local_tail_ring_idx = 0
        self._in_cg_capture = False
        self._cg_locked = False
        self._has_served_live_step = False
        self._bp_tail_high_water: int = 0
        self._local_tail_dec_cache_key: tuple[Any, ...] | None = None
        self._local_tail_dec_cache_r: int = 0
        self._local_tail_dec_prev_sl: tuple[int, ...] | None = None
        with contextlib.suppress(TypeError):
            _ACTIVE_BUILDERS.add(self)

    @classmethod
    def get_cudagraph_support(
        cls, vllm_config: Any, kv_cache_spec: KVCacheSpec
    ) -> AttentionCGSupport:
        # Disable CUDA graphs under VLLM_MANIFOLD_AUTO_DEMOTE=1 until nested page eviction
        # is GPU-resident (captured graphs cannot execute Python ctrl._pages/staging eviction).
        if is_auto_demote_enabled() or _parse_env_bool(
            "VLLM_MANIFOLD_CUDAGRAPH_NEVER", default=False
        ):
            return getattr(AttentionCGSupport, "NEVER", cls._cudagraph_support)
        spec_cfg = getattr(vllm_config, "speculative_config", None)
        if spec_cfg is not None:
            num_spec = int(getattr(spec_cfg, "num_speculative_tokens", 0) or 0)
            bs = int(getattr(kv_cache_spec, "block_size", 64) or 64)
            has_kvt_cg = getattr(vllm_config, "kv_transfer_config", None) is not None
            spec_scb_cg = getattr(kv_cache_spec, "state_content_bytes", None)
            if spec_scb_cg is not None:
                p_cg = getattr(getattr(vllm_config, "cache_config", None), "cache_dtype", None)
                d_cg = int(getattr(kv_cache_spec, "head_size", 128) or 128)
                is_p16_anchor = _should_use_anchor_page_16(
                    bs,
                    has_kv_transfer=has_kvt_cg,
                    spec_scb=int(spec_scb_cg),
                    preset_name=p_cg,
                    head_size=d_cg,
                )
            else:
                is_p16_anchor = _should_use_anchor_page_16(
                    bs, has_kv_transfer=has_kvt_cg
                )
            if is_p16_anchor:
                # P=16 Anchor-Page caps at q_len <= 16 (num_spec <= 15) so SWA M=1
                # cannot span two anchor blocks in parallel during Phase 1 verify.
                max_spec = _ANCHOR_PAGE_SIZE - 1
            else:
                # Inline-DC B>=64 supports q_len <= 20 (num_spec <= 19, covering DFlash /
                # DSpark num_spec=16 => q_len=17); non-anchor bs=16 caps at q_len <= 15 (num_spec <= 14).
                sub_blk_cg = dc_subblock_size(bs)
                max_spec = min(_MAX_UNIFORM_VERIFY_QLEN, max(1, sub_blk_cg - 1)) - 1
            if num_spec > max_spec:
                return AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
            return getattr(
                AttentionCGSupport,
                "UNIFORM_BATCH",
                AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE,
            )
        return AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE

    def update_draft_decode_metadata(self, metadata: ManifoldMetadata) -> None:
        """Capture-safe in-place draft decode metadata hook for vLLM V1 async speculators
        (`EAGLE`/`MTP`/`StandaloneAR`/`DFlash`): invalidate all per-step dynamic host caches
        on `metadata` (pure Python, zero GPU ops) while keeping GPU buffer views intact."""
        if metadata is None:
            return None
        for _attr in (
            "_mkv_d_sm_list",
            "_mkv_v_sm_list",
            "_mkv_pids0_cache",
            "_mkv_exact_sl_list",
            "_mkv_cached_track_batch",
            "_mkv_pos_contiguous",
            "_mkv_tail_blk0_list",
            "_mkv_blk0_list",
            "_mkv_sinks_saved_layers",
            "_mkv_bp_tail_done_layers",
            "_mkv_prefill_tail_done_layers",
            "_mkv_p16_prefill_plan",
            "_mkv_b64_prefill_plan",
            "_mkv_subblock_plan",
        ):
            if hasattr(metadata, _attr):
                with contextlib.suppress(Exception):
                    delattr(metadata, _attr)
        return None

    def _ensure_tail_buf(self, num_reqs: int) -> None:
        if num_reqs > self._bp_tail_blk_table.shape[0]:
            if getattr(self, "_cg_locked", False):
                raise RuntimeError(
                    f"ManifoldKV cannot reallocate _bp_tail_blk_table from "
                    f"{self._bp_tail_blk_table.shape[0]} to {num_reqs + 64} while "
                    "CUDA graphs are captured and locked (would cause GPU UAF). "
                    "Call unlock_cudagraph_workspaces() on release_graphs()."
                )
            cap = num_reqs + 64
            logger.warning(
                "ManifoldKV resizing _bp_tail_blk_table from %d to %d; "
                "captured CUDA graphs may hold stale pointers if capture already ran.",
                self._bp_tail_blk_table.shape[0],
                cap,
            )
            for ev in getattr(self, "_local_tail_cpu_events", ()):
                if ev is not None:
                    with contextlib.suppress(Exception):
                        if not ev.query():
                            ev.synchronize()
            old_bp = self._bp_tail_blk_table
            if self.device.type == "cuda":
                with contextlib.suppress(Exception):
                    old_bp.record_stream(torch.cuda.current_stream(self.device))
            pin = is_pin_memory_available() and self.device.type != "cpu"
            with torch.inference_mode(False), torch.no_grad():
                self._bp_tail_blk_table = torch.zeros(
                    (cap, self._max_tbt_cols),
                    device=self.device,
                    dtype=torch.int32,
                )
                self._local_tail_cpu_ring = [
                    torch.zeros((cap, 2), dtype=torch.int32, pin_memory=pin)
                    for _ in range(_LOCAL_TAIL_RING_LEN)
                ]
            self._local_tail_cpu_events = [None] * _LOCAL_TAIL_RING_LEN
            self._local_tail_ring_idx = 0
            self._bp_tail_high_water = 0

    def _alloc_local_tail_slot(
        self,
        phys_blk: int,
        protected: set[int] | None = None,
        *,
        allow_alloc: bool = True,
        owner_blk0: int | None = None,
        owner_key: Any = None,
        force_reset: bool = False,
        require_owner: bool = False,
    ) -> int:
        if phys_blk < 0:
            return 0
        eff_owner: Any = owner_key
        if eff_owner is None and owner_blk0 is not None and (
            owner_blk0 > 0 if self._is_sliding_window else owner_blk0 >= 0
        ):
            eff_owner = ("blk0", int(owner_blk0))
        slot = self._local_tail_lru.get(phys_blk)
        if slot is not None:
            if require_owner and eff_owner is None:
                # SWA evicted block_table[r, 0] -> null block 0 and no req_id is present:
                # ownership cannot be verified across preemption/block reuse, so evict any
                # potentially stale BF16 tail entry and fall back to write-through kv_cache.
                stale_slot = self._local_tail_lru.pop(phys_blk)
                self._local_tail_owner.pop(phys_blk, None)
                self._local_tail_free.append(stale_slot)
                return 0
            prev_own = self._local_tail_owner.get(phys_blk)
            if force_reset or (
                eff_owner is not None and prev_own is not None and prev_own != eff_owner
            ):
                # Physical block was freed/preempted or restarted at off_t==0:
                # drop stale BF16 tail state so the new request never reads old tokens.
                stale_slot = self._local_tail_lru.pop(phys_blk)
                self._local_tail_owner.pop(phys_blk, None)
                self._local_tail_free.append(stale_slot)
                slot = None
            elif eff_owner is not None:
                self._local_tail_owner[phys_blk] = eff_owner
            if slot is not None:
                self._local_tail_lru.move_to_end(phys_blk)
                return slot
        if (not allow_alloc) or (require_owner and eff_owner is None):
            return 0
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
            self._local_tail_owner.pop(evict_key, None)
        self._local_tail_lru[phys_blk] = slot
        if eff_owner is not None:
            self._local_tail_owner[phys_blk] = eff_owner
        return slot

    def _release_flushed_local_tails(self) -> None:
        if not self._local_tail_pending_free:
            return
        for phys_blk in self._local_tail_pending_free:
            slot = self._local_tail_lru.pop(phys_blk, None)
            self._local_tail_owner.pop(phys_blk, None)
            if slot is not None:
                self._local_tail_free.append(slot)
        self._local_tail_pending_free.clear()

    def _reset_warmup_state_for_capture(self) -> None:
        if _is_graph_capturing(self.device):
            return
        self._local_tail_lru.clear()
        self._local_tail_owner.clear()
        self._local_tail_free = list(range(self._local_tail_cap, 0, -1))
        self._local_tail_pending_free.clear()
        self._local_tail_dec_cache_key = None
        self._local_tail_dec_cache_r = 0
        self._local_tail_dec_prev_sl = None
        self._bp_tail_high_water = 0
        self._has_served_live_step = False

        # Scope warmup reset to layers owned by this metadata builder's KV group so
        # multi-group models (e.g., Gemma-4 D=512 + D=256, target + MTP) never wipe
        # sibling groups' already-warmed state.
        target_layers: list[Any] = []
        raw_layer_names = getattr(self, "layer_names", None)
        layer_name_set = set(raw_layer_names) if raw_layer_names else set()
        comp_cfg = getattr(self.vllm_config, "compilation_config", None)
        sfc = (
            getattr(comp_cfg, "static_forward_context", None)
            if comp_cfg is not None
            else None
        )
        if isinstance(sfc, dict) and layer_name_set:
            for lname in raw_layer_names:
                lobj = sfc.get(lname)
                if lobj is not None:
                    target_layers.append(lobj)
        if not target_layers:
            active_snapshot = list(_ACTIVE_LAYERS)
            if layer_name_set:
                named_matches = [
                    l
                    for l in active_snapshot
                    if getattr(l, "layer_name", None) in layer_name_set
                ]
                if named_matches:
                    target_layers = named_matches
                else:
                    # Synthetic unit tests with unnamed nn.Module layers: only include
                    # unnamed layers so layers owned by other named groups stay intact.
                    target_layers = [
                        l
                        for l in active_snapshot
                        if getattr(l, "layer_name", None) is None
                    ]
            else:
                target_layers = active_snapshot

        for layer in target_layers:
            real_num_blocks = 0
            layer_bs = 0
            layer_hk = 0
            layer_ss = 0
            kv_bound = getattr(layer, "kv_cache", None)
            kv_tensors: list[torch.Tensor] = []
            if isinstance(kv_bound, torch.Tensor) and kv_bound.ndim >= 1:
                kv_tensors = [kv_bound]
            elif isinstance(kv_bound, (list, tuple)):
                kv_tensors = [t for t in kv_bound if isinstance(t, torch.Tensor) and t.ndim >= 1]
            layer_kv_tensor: torch.Tensor | None = None
            for t in kv_tensors:
                if t.device.type == self.device.type and (
                    self.device.index is None or t.device.index == self.device.index
                ):
                    if int(t.shape[0]) > real_num_blocks:
                        real_num_blocks = int(t.shape[0])
                        layer_kv_tensor = t
                    if t.ndim >= 4:
                        layer_hk = int(t.shape[1])
                        layer_bs = int(t.shape[2])
                        layer_ss = int(t.shape[3])
            impl_obj = getattr(layer, "impl", None)
            if (
                impl_obj is not None
                and hasattr(impl_obj, "_is_kv_sharing_layer")
                and impl_obj._is_kv_sharing_layer(layer)
            ):
                # Never allocate dead b2s / local_tail / anchor_dc_slab on KV-sharing consumers!
                if getattr(impl_obj, "sinks", None) is not None and hasattr(impl_obj, "_resolve_sinks_f32"):
                    impl_obj._resolve_sinks_f32(layer, self.device)
                layer._mkv_prefill_rot = None
                layer._mkv_ready_sig = None
                layer._mkv_cg_locked = True
                continue
            if self._use_anchor_page_16:
                _sp_pre = _resolve_p16_spec_pad(self.kv_cache_spec)
                if _sp_pre is not None:
                    layer._mkv_p16_spec_pad = _sp_pre
            if (
                not bool(getattr(layer, "_tq_cached", False))
                and impl_obj is not None
                and hasattr(impl_obj, "_ensure_on_device")
            ):
                impl_obj._ensure_on_device(
                    layer,
                    self.device,
                    tail_slots=self._tail_slots,
                    num_blocks=real_num_blocks,
                    use_local_tail=self._use_local_tail,
                    local_tail_cap=self._local_tail_cap,
                    tail_sub_blk=self._tail_sub_blk,
                    tail_ring_pages=self._tail_ring_pages,
                    use_anchor_page_16=self._use_anchor_page_16,
                    kv_cache_ref=layer_kv_tensor,
                )
            kv_dev = (
                _canon_device(layer_kv_tensor.device)
                if layer_kv_tensor is not None
                else self.device
            )
            b2s = getattr(layer, "_mkv_blk_to_sink", None)
            if (
                b2s is None
                and real_num_blocks > 0
                and not self._has_kv_transfer
                and getattr(impl_obj, "sinks", None) is None
            ):
                # profile_run() with 0-block dummy KV leaves _mkv_blk_to_sink=None;
                # allocate BEFORE CUDA graph capture so exact BF16 sinks 0..3 stay active!
                with torch.inference_mode(False), torch.no_grad():
                    layer._mkv_blk_to_sink = torch.full(
                        (real_num_blocks,), -1, device=kv_dev, dtype=torch.int32
                    )
                b2s = layer._mkv_blk_to_sink
            if (
                b2s is not None
                and b2s.device.type == kv_dev.type
                and (kv_dev.index is None or b2s.device.index == kv_dev.index)
            ):
                # If vLLM bound the real KV cache after profile_run's dummy cache,
                # size _mkv_blk_to_sink to the exact final block count BEFORE graph capture
                # so captured graphs hold a permanent, pointer-stable map without a
                # 262144-entry over-allocation.
                with torch.inference_mode(False), torch.no_grad():
                    if real_num_blocks > b2s.shape[0]:
                        b2s = torch.full(
                            (real_num_blocks,), -1, device=b2s.device, dtype=torch.int32
                        )
                        layer._mkv_blk_to_sink = b2s
                    else:
                        b2s.fill_(-1)
                sink_map = getattr(layer, "_mkv_blk_to_sink_map", None)
                if isinstance(sink_map, dict):
                    sink_map.clear()
                owner = getattr(layer, "_mkv_sink_owner", None)
                if isinstance(owner, list):
                    for i in range(len(owner)):
                        owner[i] = -1
                    layer._mkv_sink_free = list(range(len(owner) - 1, -1, -1))
                layer._mkv_sink_cursor = 0
            # Pre-allocate _mkv_local_tail_kv BEFORE graph capture if missing
            if (
                self._use_local_tail
                and not self._use_anchor_page_16
                and not self._has_kv_transfer
                and getattr(layer, "_mkv_local_tail_kv", None) is None
                and impl_obj is not None
            ):
                hk_loc = int(
                    getattr(layer, "num_kv_heads", None)
                    or getattr(impl_obj, "num_kv_heads", None)
                    or layer_hk
                    or getattr(self.kv_cache_spec, "num_kv_heads", 1)
                )
                d_loc = int(
                    getattr(layer, "head_size", None)
                    or getattr(impl_obj, "head_size", None)
                    or getattr(self.kv_cache_spec, "head_size", 128)
                )
                loc_dt = getattr(layer, "_mkv_active_dtype", None)
                if loc_dt not in (torch.float16, torch.bfloat16):
                    loc_dt = torch.bfloat16 if _device_supports_bf16(kv_dev) else torch.float16
                tail_tok_cap_l = int(self._tail_sub_blk) * max(1, int(self._tail_ring_pages))
                with torch.inference_mode(False), torch.no_grad():
                    layer._mkv_local_tail_kv = torch.zeros(
                        (max(2, int(self._local_tail_cap)) + 1, tail_tok_cap_l * 2 * hk_loc * d_loc),
                        device=kv_dev,
                        dtype=loc_dt,
                    )
            # Clear warmup-only Case-B Dual-Band carrier before graph capture
            if (
                not bool(getattr(layer, "_mkv_dual_band_explicit", False))
                and getattr(layer, "_mkv_dual_band_source", None) == "block0"
            ):
                layer._mkv_dual_band_carrier = None
                layer._mkv_dual_band_source = None
            layer._mkv_dual_band_tainted = False
            layer._mkv_stored_stripped = False
            layer._mkv_stored_unstripped = False
            # Size _mkv_anchor_dc_slab to the exact real KV block count BEFORE graph capture
            # using THIS layer's own (num_kv_heads, head_size) and only when THIS layer's
            # physical KV layout is P=16 Anchor-Page (matching anchor_page_slot_size).
            cur_adc = getattr(layer, "_mkv_anchor_dc_slab", None)
            impl_obj = getattr(layer, "impl", None)
            d_adc = int(
                getattr(layer, "head_size", None)
                or getattr(impl_obj, "head_size", None)
                or (cur_adc.shape[3] if cur_adc is not None else 0)
                or getattr(self.kv_cache_spec, "head_size", 128)
            )
            layer_preset = getattr(impl_obj, "preset", None) or getattr(
                self, "_preset_name", None
            )
            if (
                layer_bs > 0
                and layer_ss > 0
                and d_adc > 0
                and layer_preset is not None
                and (
                    isinstance(layer_preset, str)
                    and layer_preset in MANIFOLD_PRESETS
                    or hasattr(layer_preset, "k_bits")
                )
            ):
                exp_p16_ss = int(
                    anchor_page_slot_size(
                        d_adc, layer_preset, page_size=_ANCHOR_PAGE_SIZE
                    )
                )
                layer_is_p16 = (layer_bs == _ANCHOR_PAGE_SIZE) and (
                    layer_ss == exp_p16_ss
                )
            elif layer_bs > 0:
                layer_is_p16 = (layer_bs == _ANCHOR_PAGE_SIZE) and self._use_anchor_page_16
            else:
                layer_is_p16 = (
                    self._use_anchor_page_16
                    and self.kv_cache_spec.block_size == _ANCHOR_PAGE_SIZE
                )
            if layer_is_p16 and real_num_blocks > 0:
                hk_adc = int(
                    getattr(layer, "num_kv_heads", None)
                    or getattr(impl_obj, "num_kv_heads", None)
                    or (cur_adc.shape[1] if cur_adc is not None else 0)
                    or layer_hk
                    or getattr(self.kv_cache_spec, "num_kv_heads", 1)
                )
                spec_pad = _resolve_p16_spec_pad(self.kv_cache_spec)
                if spec_pad is not None:
                    layer._mkv_p16_spec_pad = spec_pad
                    if (
                        layer_kv_tensor is not None
                        and layer_kv_tensor.ndim == 4
                        and int(layer_kv_tensor.stride(0)) > 0
                    ):
                        s0_b_cg = int(layer_kv_tensor.stride(0)) * int(layer_kv_tensor.element_size())
                        if spec_pad > s0_b_cg > 0 and (spec_pad % s0_b_cg) == 0:
                            layer._mkv_p16_kernel_ratio = max(
                                int(getattr(layer, "_mkv_p16_kernel_ratio", 1) or 1),
                                int(spec_pad) // s0_b_cg,
                            )
                is_ext_cg = (
                    bool(getattr(layer, "_mkv_p16_is_extensible", False))
                    or _is_extensible_kv_cache_enabled(self.vllm_config)
                )
                if is_ext_cg:
                    layer._mkv_p16_is_extensible = True
                comm_cg = getattr(layer, "_mkv_p16_committed_blocks", None)
                zi_cg = False if (is_ext_cg and comm_cg is None) else None
                pre_aliased_adc = None
                if (
                    cur_adc is not None
                    and layer_kv_tensor is not None
                    and not getattr(layer, "_mkv_cg_locked", False)
                    and cur_adc.untyped_storage().data_ptr()
                    != layer_kv_tensor.untyped_storage().data_ptr()
                ):
                    pre_aliased_adc = _try_alias_p16_anchor_dc_slab(
                        layer_kv_tensor,
                        real_num_blocks,
                        hk_adc,
                        d_adc,
                        spec_pad=spec_pad,
                        zero_init=zi_cg,
                        committed_blocks=comm_cg,
                    )
                need_rebind_adc = (
                    cur_adc is None
                    or pre_aliased_adc is not None
                    or (
                        cur_adc.device.type == self.device.type
                        and (self.device.index is None or cur_adc.device.index == self.device.index)
                        and (
                            cur_adc.shape[0] < real_num_blocks
                            or cur_adc.shape[1] != hk_adc
                            or cur_adc.shape[3] != d_adc
                        )
                    )
                )
                if need_rebind_adc and not getattr(layer, "_mkv_cg_locked", False):
                    aliased_adc = (
                        pre_aliased_adc
                        if pre_aliased_adc is not None
                        else _try_alias_p16_anchor_dc_slab(
                            layer_kv_tensor,
                            real_num_blocks,
                            hk_adc,
                            d_adc,
                            spec_pad=spec_pad,
                            zero_init=zi_cg,
                            committed_blocks=comm_cg,
                        )
                    )
                    with torch.inference_mode(False), torch.no_grad():
                        layer._mkv_anchor_dc_slab = (
                            aliased_adc
                            if aliased_adc is not None
                            else torch.zeros(
                                (real_num_blocks, hk_adc, 2, d_adc),
                                device=kv_dev,
                                dtype=torch.float16,
                            )
                        )
                        layer._mkv_anchor_dc_is_alias = aliased_adc is not None
                elif cur_adc is not None:
                    with torch.inference_mode(False), torch.no_grad():
                        _zero_p16_anchor_dc_slab_safe(
                            layer, cur_adc, kv_cache_ref=layer_kv_tensor
                        )
            layer._mkv_prefill_rot = None
            layer._mkv_ready_sig = None
            layer._mkv_b2s_dirty = False
            layer._mkv_cg_locked = True
            layer._mkv_has_served_live_step = False
            ctrl = getattr(layer, "_mkv_nested_controller", None)
            if ctrl is not None:
                if real_num_blocks > 0:
                    ctrl.ensure_capacity(real_num_blocks)
                if hasattr(ctrl, "reset"):
                    ctrl.reset()
            staging_l = getattr(layer, "_mkv_nested_staging", None)
            if isinstance(staging_l, dict):
                staging_l.clear()
            owner_l = getattr(layer, "_mkv_nested_page_owner", None)
            if isinstance(owner_l, dict):
                owner_l.clear()
            carrier = getattr(layer, "_mkv_dual_band_carrier", None)
            if carrier is not None:
                impl_obj = getattr(layer, "impl", None)
                hq_l = int(
                    getattr(layer, "num_heads", 0)
                    or getattr(impl_obj, "num_heads", 0)
                    or 0
                )
                if hq_l > 0:
                    prewarm_dual_band_carrier(carrier, self.device, hq_l)

    def _make_metadata(
        self,
        cam: CommonAttentionMetadata,
        num_decodes: int,
        num_decode_tokens: int,
        tail_blk_table: torch.Tensor | None,
        uniform_query_len: int = 0,
    ) -> ManifoldMetadata:
        mm_doc_ranges = getattr(cam, "mm_req_doc_ranges", None)
        if isinstance(mm_doc_ranges, dict) and any(bool(v) for v in mm_doc_ranges.values()):
            raise NotImplementedError(
                "GigaKV does not support interleaved bidirectional multimodal image spans "
                "(cam.mm_req_doc_ranges); downgrade multimodal prefix-LM layers to auto."
            )
        raw_causal = getattr(cam, "causal", None)
        if isinstance(raw_causal, torch.Tensor):
            raise NotImplementedError(
                "Per-request tensor causal masks (e.g. diffusion LLMs) require non-GigaKV fallback."
            )
        causal_flag = raw_causal if isinstance(raw_causal, bool) else None
        is_prefill_flag = cam.max_query_len > 1
        eff_num_decodes = num_decodes
        eff_num_decode_tokens = num_decode_tokens
        sl_cpu_eff = None if self._has_spec_decode else _cam_seq_lens_cpu(cam)
        if (
            not is_prefill_flag
            and not self._in_cg_capture
            and not _is_graph_capturing(self.device)
        ):
            num_reqs_m = int(cam.seq_lens.shape[0])
            has_zero_q_row = (
                int(cam.num_actual_tokens) < num_reqs_m and int(cam.num_actual_tokens) > 0
            )
            has_fresh_1tok_prompt = (
                sl_cpu_eff is not None
                and sl_cpu_eff.numel() > 0
                and bool((sl_cpu_eff[:num_reqs_m] == 1).any().item())
            )
            if has_zero_q_row or has_fresh_1tok_prompt:
                is_prefill_flag = True
                eff_num_decodes = 0
                eff_num_decode_tokens = 0
        elif is_prefill_flag and eff_num_decodes > 0 and eff_num_decode_tokens < eff_num_decodes:
            # Zero-query row inside decode prefix (kv_sharing_fast_prefill): route all to _prefill_attention!
            eff_num_decodes = 0
            eff_num_decode_tokens = 0
        return ManifoldMetadata(
            seq_lens=cam.seq_lens,
            slot_mapping=cam.slot_mapping,
            block_table=cam.block_table_tensor,
            query_start_loc=cam.query_start_loc,
            num_actual_tokens=cam.num_actual_tokens,
            max_query_len=cam.max_query_len,
            max_seq_len=cam.max_seq_len,
            is_prefill=is_prefill_flag,
            num_decodes=eff_num_decodes,
            num_decode_tokens=eff_num_decode_tokens,
            query_start_loc_cpu=getattr(cam, "query_start_loc_cpu", None),
            # Under speculative decoding, cam.seq_lens_cpu_upper_bound is only an upper bound
            # assuming 100% draft acceptance; leave None so exact GPU seq_lens is read once/step.
            seq_lens_cpu=sl_cpu_eff,
            tail_slots=self._tail_slots,
            tail_blk_table=tail_blk_table,
            has_spec_decode=self._has_spec_decode,
            use_local_tail=self._use_local_tail,
            local_tail_cap=self._local_tail_cap,
            tail_sub_blk=self._tail_sub_blk,
            tail_ring_pages=self._tail_ring_pages,
            use_anchor_page_16=self._use_anchor_page_16,
            uniform_query_len=uniform_query_len,
            positions=getattr(cam, "positions", None),
            positions_cpu=getattr(cam, "positions_cpu", None),
            dequant_slab_tokens=self._dequant_slab_tokens,
            causal=causal_flag,
            seq_keys=(
                tuple(getattr(cam, "req_ids"))
                if getattr(cam, "req_ids", None) is not None
                else None
            ),
        )

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> ManifoldMetadata:
        # Reset mutable warmup dirt during initial capture while keeping allocations
        # pointer-stable; once real serving has started (either on this builder OR on any
        # shared group layer, e.g. DP + DBO `num_ubatches > 1` where `builder_0` served
        # live traffic and `builder_1` runs an idle FULL-CG replay), MUST NOT wipe live
        # P=16 DC, exact sinks, Dual-Band carriers, local tails, or nested pages!
        any_layer_live_cg = False
        if not (self._cg_locked and self._has_served_live_step):
            comp_cfg_cg = getattr(self.vllm_config, "compilation_config", None)
            sfc_cg = (
                getattr(comp_cfg_cg, "static_forward_context", None)
                if comp_cfg_cg is not None
                else None
            )
            if isinstance(sfc_cg, dict) and self.layer_names:
                any_layer_live_cg = any(
                    (
                        (self._cg_locked or bool(getattr(lo, "_mkv_cg_locked", False)))
                        and bool(getattr(lo, "_mkv_has_served_live_step", False))
                    )
                    for ln in self.layer_names
                    for lo in (sfc_cg.get(ln),)
                    if lo is not None
                )
        if not ((self._cg_locked and self._has_served_live_step) or any_layer_live_cg):
            self._reset_warmup_state_for_capture()
            self._has_served_live_step = False
        self._in_cg_capture = True
        cam = common_attn_metadata
        assert self.reorder_batch_threshold is not None
        num_decodes, _, num_decode_tokens, _ = split_decodes_and_prefills(
            cam, decode_threshold=self.reorder_batch_threshold
        )
        num_reqs = int(cam.seq_lens.shape[0])
        is_p16_anchor = (
            self._use_anchor_page_16
            and self.kv_cache_spec.block_size == _ANCHOR_PAGE_SIZE
        )
        if not is_p16_anchor and (self._use_bp_tail or self._use_local_tail):
            self._ensure_tail_buf(num_reqs)
            clear_hi = min(
                self._bp_tail_blk_table.shape[0],
                max(num_reqs, self._bp_tail_high_water),
            )
            if clear_hi > 0:
                self._bp_tail_blk_table[:clear_hi].zero_()
            self._bp_tail_high_water = num_reqs
            # Zeroing `_bp_tail_blk_table` invalidates the decode-tail fast-path cache so
            # resuming live decode after a runtime DP idle replay repopulates `tail_blk_table`!
            self._local_tail_dec_cache_key = None
            self._local_tail_dec_prev_sl = None
        self._cg_locked = True
        sub_blk_cap = (
            _ANCHOR_PAGE_SIZE
            if is_p16_anchor
            else dc_subblock_size(int(self.kv_cache_spec.block_size))
        )
        max_u_qlen = (
            _ANCHOR_PAGE_SIZE
            if is_p16_anchor
            else min(_MAX_UNIFORM_VERIFY_QLEN, max(1, sub_blk_cap - 1))
        )
        # Never mutate cam.seq_lens in-place: cam.seq_lens is shared across all KV
        # groups during build_attn_metadata and is vLLM's persistent static capture
        # input buffer (already populated by InputBatch.make_dummy).
        u_qlen = 0
        if num_reqs > 0 and 2 <= cam.max_query_len <= max_u_qlen:
            qsl_cg = getattr(cam, "query_start_loc_cpu", None)
            if cam.num_actual_tokens == num_reqs * cam.max_query_len:
                if qsl_cg is not None and qsl_cg.shape[0] >= num_reqs + 1:
                    q_lens_cg = qsl_cg[1 : num_reqs + 1] - qsl_cg[:num_reqs]
                    if bool((q_lens_cg == cam.max_query_len).all()):
                        u_qlen = int(cam.max_query_len)
                else:
                    u_qlen = int(cam.max_query_len)
            elif cam.num_actual_tokens >= cam.max_query_len:
                if qsl_cg is None:
                    u_qlen = int(cam.max_query_len)
                elif qsl_cg.shape[0] >= num_reqs + 1:
                    q_lens_cg = qsl_cg[1 : num_reqs + 1] - qsl_cg[:num_reqs]
                    nz_cg = q_lens_cg > 0
                    n_nz_cg = int(nz_cg.sum().item())
                    n_full = int(cam.num_actual_tokens) // int(cam.max_query_len)
                    if n_nz_cg > 0 and (
                        (
                            bool((q_lens_cg[:n_nz_cg] == cam.max_query_len).all())
                            and bool((q_lens_cg[n_nz_cg:] == 0).all())
                        )
                        or (
                            n_full > 0
                            and n_full <= q_lens_cg.shape[0]
                            and bool((q_lens_cg[:n_full] == cam.max_query_len).all())
                            and bool((q_lens_cg[n_full:] == 0).all())
                        )
                    ):
                        u_qlen = int(cam.max_query_len)
        bp_view = (
            self._bp_tail_blk_table[:num_reqs]
            if (not is_p16_anchor and (self._use_bp_tail or self._use_local_tail))
            else None
        )
        meta_cg = self._make_metadata(
            cam, num_decodes, num_decode_tokens, bp_view, uniform_query_len=u_qlen
        )
        with contextlib.suppress(Exception):
            meta_cg._mkv_is_cg_capture = True  # type: ignore[attr-defined]
        return meta_cg

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        self._in_cg_capture = False
        self._has_served_live_step = True
        comp_cfg_live = getattr(self.vllm_config, "compilation_config", None)
        sfc_live = (
            getattr(comp_cfg_live, "static_forward_context", None)
            if comp_cfg_live is not None
            else None
        )
        if isinstance(sfc_live, dict) and self.layer_names:
            for ln in self.layer_names:
                lo_live = sfc_live.get(ln)
                if lo_live is not None:
                    lo_live._mkv_has_served_live_step = True
        cam = common_attn_metadata
        assert self.reorder_batch_threshold is not None
        num_decodes, _, num_decode_tokens, _ = split_decodes_and_prefills(
            cam, decode_threshold=self.reorder_batch_threshold
        )
        num_reqs = int(cam.seq_lens.shape[0])
        bp_view: torch.Tensor | None = None
        src = getattr(cam, "tail_block_table", None)
        tail_mask = self._tail_sub_blk - 1
        is_p16_anchor = (
            self._use_anchor_page_16
            and self.kv_cache_spec.block_size == _ANCHOR_PAGE_SIZE
        )
        sub_blk_cap = (
            _ANCHOR_PAGE_SIZE
            if is_p16_anchor
            else dc_subblock_size(int(self.kv_cache_spec.block_size))
        )
        max_u_qlen = (
            _ANCHOR_PAGE_SIZE
            if is_p16_anchor
            else min(_MAX_UNIFORM_VERIFY_QLEN, max(1, sub_blk_cap - 1))
        )
        u_qlen = 0
        all_past_sinks_cpu = False
        qsl_cpu_b = getattr(cam, "query_start_loc_cpu", None)
        if (
            num_reqs > 0
            and 2 <= cam.max_query_len <= max_u_qlen
            and qsl_cpu_b is not None
            and qsl_cpu_b.shape[0] >= num_reqs + 1
        ):
            q_lens_chk = qsl_cpu_b[1 : num_reqs + 1] - qsl_cpu_b[:num_reqs]
            nz_chk = q_lens_chk > 0
            n_nz_chk = int(nz_chk.sum().item())
            # Require active rows to form a strict contiguous prefix `[0..n_nz_chk-1]`
            # (zero-query rows strictly trailing) so uniform `[:B]` slicing never binds
            # Tenant 0's `block_table`/`seq_lens` to Tenant 1's tokens!
            if (
                n_nz_chk > 0
                and bool((q_lens_chk[:n_nz_chk] == cam.max_query_len).all())
                and bool((q_lens_chk[n_nz_chk:] == 0).all())
            ):
                u_qlen = int(cam.max_query_len)
                # Guard first-chunk (`seq_len <= q_len`) and incomplete-sink (`cached < 4`)
                # rows in mixed batches (including under `--async-scheduling` + spec-decode!)
                # so `_save_exact_sinks_batch` + Block-0 exact DC are never skipped!
                sl_ub_raw = getattr(cam, "seq_lens_cpu_upper_bound", None)
                sl_cpu_chk = sl_ub_raw if sl_ub_raw is not None else getattr(cam, "seq_lens_cpu", None)
                if sl_cpu_chk is not None and sl_cpu_chk.shape[0] >= num_reqs:
                    sl_nz = sl_cpu_chk[:n_nz_chk]
                    if self._has_spec_decode:
                        # Under spec-decode, seq_lens_cpu_upper_bound can overestimate true seq_len
                        # by up to num_spec (= max_query_len - 1) after draft rejections!
                        rej_margin = (
                            max(0, int(cam.max_query_len) - 1)
                            if sl_ub_raw is not None
                            else 0
                        )
                        min_safe_sl = int(cam.max_query_len) + NUM_EXACT_SINKS + rej_margin
                        if bool((sl_nz < min_safe_sl).any()):
                            u_qlen = 0
                        else:
                            all_past_sinks_cpu = True
                    else:
                        if bool((sl_nz <= cam.max_query_len).any()):
                            u_qlen = 0
                        elif bool((sl_nz >= int(cam.max_query_len) + NUM_EXACT_SINKS).all()):
                            all_past_sinks_cpu = True
                elif self._has_spec_decode and not self._in_cg_capture:
                    # Without CPU seq_lens under spec-decode, we cannot prove every row is
                    # past sinks 0..3 -> fall back to full prefill path so sinks are never skipped!
                    u_qlen = 0
        if self._use_bp_tail and not is_p16_anchor:
            self._ensure_tail_buf(num_reqs)
            if num_reqs < self._bp_tail_high_water:
                hi = min(self._bp_tail_high_water, self._bp_tail_blk_table.shape[0])
                self._bp_tail_blk_table[num_reqs:hi].zero_()
            bp_view = self._bp_tail_blk_table[:num_reqs]
            bp_view.zero_()
            if src is not None and num_reqs > 0:
                r_n = min(num_reqs, src.shape[0])
                c_n = min(self._max_tbt_cols, src.shape[1])
                src_nb = bool(src.device == bp_view.device or src.is_pinned())
                bp_view[:r_n, :c_n].copy_(src[:r_n, :c_n], non_blocking=src_nb)
            self._bp_tail_high_water = num_reqs
        elif self._use_local_tail and not is_p16_anchor:
            self._ensure_tail_buf(num_reqs)
            if num_reqs < self._bp_tail_high_water:
                hi = min(self._bp_tail_high_water, self._bp_tail_blk_table.shape[0])
                self._bp_tail_blk_table[num_reqs:hi].zero_()
            bp_view = self._bp_tail_blk_table[:num_reqs]
            r_n = min(num_reqs, cam.block_table_tensor.shape[0])
            bs = self.kv_cache_spec.block_size
            # Zero-sync fast path for steady-state B=64 decode: ONLY key on globally unique
            # request IDs (`cam.req_ids`, NEVER reusable batch-slot `cam.req_idx`!) AND strict
            # monotonic +1 seq_len progression so preemption/tenant swap can NEVER hijack a tail slot!
            req_ids_seq = getattr(cam, "req_ids", None)
            sl_cpu_ub = _cam_seq_lens_cpu(cam)
            if (
                not self._has_spec_decode
                and cam.max_query_len == 1
                and r_n > 0
                and r_n == self._local_tail_dec_cache_r
                and req_ids_seq is not None
                and sl_cpu_ub is not None
                and len(req_ids_seq) >= r_n
                and sl_cpu_ub.shape[0] >= r_n
            ):
                sl_fast = [int(x) for x in sl_cpu_ub[:r_n].tolist()]
                cur_bidx_cpu = tuple(max(0, x - 1) // self._tail_sub_blk for x in sl_fast)
                has_flush_now = any(x > 0 and (x & tail_mask) == 0 for x in sl_fast)
                monotonic_ok = (
                    self._local_tail_dec_prev_sl is not None
                    and len(self._local_tail_dec_prev_sl) == r_n
                    and all(
                        (sl_fast[i] == self._local_tail_dec_prev_sl[i] + 1)
                        or (sl_fast[i] == 0 and self._local_tail_dec_prev_sl[i] == 0)
                        for i in range(r_n)
                    )
                )
                cache_key = (
                    num_reqs,
                    r_n,
                    tuple(req_ids_seq[:r_n]),
                    cur_bidx_cpu,
                )
                if (
                    not has_flush_now
                    and monotonic_ok
                    and cache_key == self._local_tail_dec_cache_key
                ):
                    self._release_flushed_local_tails()
                    self._local_tail_dec_prev_sl = tuple(sl_fast)
                    self._bp_tail_high_water = num_reqs
                    return self._make_metadata(
                        cam, num_decodes, num_decode_tokens, bp_view, uniform_query_len=u_qlen
                    )
            else:
                cache_key = None
            # Invalidate fast-path cache BEFORE mutating LRU/pending_free (exception-safe!)
            self._local_tail_dec_cache_key = None
            self._local_tail_dec_prev_sl = None
            self._release_flushed_local_tails()
            if r_n > 0 and cam.block_table_tensor.shape[1] > 0:
                max_b = cam.block_table_tensor.shape[1]
                sl_g = cam.seq_lens[:r_n]
                valid_sl = sl_g > 0
                cur_idx = (
                    ((sl_g - 1).clamp_min(0) // bs).to(torch.int64).clamp(0, max_b - 1)
                )
                qsl_c = getattr(cam, "query_start_loc_cpu", None)
                sl_c = None if self._has_spec_decode else _cam_seq_lens_cpu(cam)
                if sl_c is not None and sl_c.shape[0] >= r_n:
                    sl_list_all = [int(x) for x in sl_c[:r_n].tolist()]
                else:
                    sl_list_all = [int(x) for x in sl_g.tolist()]
                if qsl_c is not None and qsl_c.shape[0] >= r_n + 1:
                    q_lens_all = [
                        int(qsl_c[r + 1].item()) - int(qsl_c[r].item())
                        for r in range(r_n)
                    ]
                elif (
                    cam.max_query_len > 1
                    and getattr(cam, "query_start_loc", None) is not None
                    and cam.query_start_loc.shape[0] >= r_n + 1
                ):
                    qsl_g = cam.query_start_loc[: r_n + 1].tolist()
                    q_lens_all = [
                        int(qsl_g[r + 1]) - int(qsl_g[r])
                        for r in range(r_n)
                    ]
                else:
                    q_lens_all = [1] * r_n

                req_need_prev: list[bool] | None = None
                prev_idx_t: torch.Tensor | None = None
                if cam.max_query_len > 1:
                    req_need_prev = [
                        (sl_list_all[r] - q_lens_all[r]) > 0
                        and ((sl_list_all[r] - q_lens_all[r]) & tail_mask) != 0
                        for r in range(r_n)
                    ]
                    if any(req_need_prev):
                        prev_idx_t = torch.tensor(
                            [
                                min(
                                    max_b - 1,
                                    max(0, (sl_list_all[r] - q_lens_all[r] - 1) // bs),
                                )
                                for r in range(r_n)
                            ],
                            device=cam.block_table_tensor.device,
                            dtype=torch.int64,
                        )
                bt_cpu_src = getattr(cam, "block_table_cpu", None)
                use_bt_cpu = (
                    isinstance(bt_cpu_src, torch.Tensor)
                    and bt_cpu_src.device.type == "cpu"
                    and bt_cpu_src.shape[0] >= r_n
                    and bt_cpu_src.shape[1] >= max_b
                )
                if use_bt_cpu:
                    assert bt_cpu_src is not None
                    cur_blks = [
                        int(bt_cpu_src[r, min(max_b - 1, max(0, (sl_list_all[r] - 1) // bs))].item())
                        if sl_list_all[r] > 0
                        else -1
                        for r in range(r_n)
                    ]
                    owner_blk0s = [
                        int(bt_cpu_src[r, 0].item()) if sl_list_all[r] > 0 else -1
                        for r in range(r_n)
                    ]
                    if req_need_prev is not None and any(req_need_prev):
                        prev_blks = [
                            int(
                                bt_cpu_src[
                                    r,
                                    min(max_b - 1, max(0, (sl_list_all[r] - q_lens_all[r] - 1) // bs)),
                                ].item()
                            )
                            if (sl_list_all[r] > 0 and req_need_prev[r])
                            else -1
                            for r in range(r_n)
                        ]
                    else:
                        prev_blks = None
                else:
                    zero_idx = torch.zeros_like(cur_idx)
                    if prev_idx_t is not None:
                        both_idx = torch.stack([cur_idx, prev_idx_t, zero_idx], dim=1)
                        both_blks = cam.block_table_tensor[:r_n].gather(1, both_idx)
                        both_blks = torch.where(
                            valid_sl.unsqueeze(1), both_blks, torch.full_like(both_blks, -1)
                        )
                        both_list = both_blks.tolist()
                        cur_blks = [int(row[0]) for row in both_list]
                        prev_blks = [
                            int(both_list[r][1])
                            if (req_need_prev is not None and req_need_prev[r])
                            else -1
                            for r in range(r_n)
                        ]
                        owner_blk0s = [int(row[2]) for row in both_list]
                    else:
                        both_idx = torch.stack([cur_idx, zero_idx], dim=1)
                        both_blks = cam.block_table_tensor[:r_n].gather(1, both_idx)
                        both_blks = torch.where(
                            valid_sl.unsqueeze(1), both_blks, torch.full_like(both_blks, -1)
                        )
                        both_list = both_blks.tolist()
                        cur_blks = [int(row[0]) for row in both_list]
                        owner_blk0s = [int(row[1]) for row in both_list]
                        prev_blks = None

                # Key LRU by `(phys_blk, sub_in_blk)` (`phys_blk * n_sub_per_blk + sub_in_blk`)
                # using -1 as the invalid sentinel so non-SWA physical block 0 works cleanly!
                n_sub_per_blk = max(1, bs // self._tail_sub_blk)
                min_valid_blk = 1 if self._is_sliding_window else 0
                cur_keys: list[int] = []
                prev_keys: list[int] | None = [] if prev_blks is not None else None
                for r in range(r_n):
                    sl_r = sl_list_all[r]
                    q_r = q_lens_all[r]
                    cb_r = cur_blks[r]
                    if cb_r >= min_valid_blk and sl_r > 0:
                        c_sub_in = ((sl_r - 1) // self._tail_sub_blk) % n_sub_per_blk
                        cur_keys.append(cb_r * n_sub_per_blk + c_sub_in)
                    else:
                        cur_keys.append(-1)
                    if prev_keys is not None and prev_blks is not None:
                        pb_r = prev_blks[r]
                        cached_r = sl_r - q_r
                        if pb_r >= min_valid_blk and cached_r > 0:
                            p_sub_in = ((cached_r - 1) // self._tail_sub_blk) % n_sub_per_blk
                            prev_keys.append(pb_r * n_sub_per_blk + p_sub_in)
                        else:
                            prev_keys.append(-1)

                # Protect and touch all active keys first so nothing in this batch is evicted
                protected: set[int] = set()
                for b in cur_keys:
                    if b >= 0:
                        protected.add(b)
                        if b in self._local_tail_lru:
                            self._local_tail_lru.move_to_end(b)
                if prev_keys is not None:
                    for b in prev_keys:
                        if b >= 0:
                            protected.add(b)
                            if b in self._local_tail_lru:
                                self._local_tail_lru.move_to_end(b)
                ring_slot = self._local_tail_ring_idx
                cpu_buf = self._local_tail_cpu_ring[ring_slot]
                self._local_tail_ring_idx = (ring_slot + 1) & (
                    _LOCAL_TAIL_RING_LEN - 1
                )
                # Ensure any prior async H2D DMA from this pinned ring slot completed before mutating!
                if self.device.type == "cuda":
                    ev_prev = self._local_tail_cpu_events[ring_slot]
                    if ev_prev is not None and not ev_prev.query():
                        ev_prev.synchronize()
                cpu_view = cpu_buf[:num_reqs]
                cpu_np = cpu_view.numpy()
                any_flushed = False
                for r in range(r_n):
                    sl_r = sl_list_all[r]
                    q_r = q_lens_all[r]
                    rem_r = sl_r & tail_mask
                    req_id_r = (
                        req_ids_seq[r]
                        if (req_ids_seq is not None and r < len(req_ids_seq))
                        else None
                    )
                    if req_id_r is not None:
                        own_key_r: Any = ("req", req_id_r)
                    elif owner_blk0s[r] >= min_valid_blk:
                        own_key_r = ("blk0", owner_blk0s[r])
                    else:
                        own_key_r = None
                    req_own_flag = self._is_sliding_window or (owner_blk0s[r] < min_valid_blk)
                    # Full sub-block rewrite on a recycled block (`rem_r == 0 and q_r >= tail_sub_blk`):
                    # immediately evict any stale tail slot and write 0 (never return Tenant A's slot!).
                    if sl_r > 0 and rem_r == 0 and q_r >= self._tail_sub_blk:
                        stale_s = self._local_tail_lru.pop(cur_keys[r], None)
                        self._local_tail_owner.pop(cur_keys[r], None)
                        if stale_s is not None:
                            self._local_tail_free.append(stale_s)
                        cpu_np[r, 0] = 0
                        any_flushed = True
                    else:
                        # Allow allocating a fresh tail slot ONLY when this step writes from off_t==0
                        # of cur_sub (rem_r > 0 and q_r >= rem_r). Mid-block misses (off_t > 0 after
                        # LRU eviction) return 0 so attention cleanly reads write-through kv_cache!
                        allow_cur = sl_r > 0 and rem_r > 0 and q_r >= rem_r
                        cpu_np[r, 0] = self._alloc_local_tail_slot(
                            cur_keys[r],
                            protected=protected,
                            allow_alloc=allow_cur,
                            owner_key=own_key_r,
                            force_reset=allow_cur,
                            require_owner=req_own_flag,
                        )
                        # Track flushed cur_sub to release on next build() (prevents LRU clogging)
                        if sl_r > 0 and rem_r == 0:
                            if cur_keys[r] in self._local_tail_lru:
                                self._local_tail_pending_free.append(cur_keys[r])
                            any_flushed = True
                    if prev_keys is not None and req_need_prev is not None and req_need_prev[r]:
                        p_slot = self._alloc_local_tail_slot(
                            prev_keys[r],
                            protected=protected,
                            allow_alloc=False,
                            owner_key=own_key_r,
                            require_owner=req_own_flag,
                        )
                        # Use -1 sentinel when prev_sub was needed but evicted so _overlay_bp_tail
                        # & _update_prefill_tail never fall back to cur_sub's slot!
                        cpu_np[r, 1] = p_slot if p_slot > 0 else -1
                        cached_r = sl_r - q_r
                        if (
                            p_slot > 0
                            and cached_r > 0
                            and (cached_r & tail_mask) + q_r >= self._tail_sub_blk
                        ):
                            self._local_tail_pending_free.append(prev_keys[r])
                            any_flushed = True
                    else:
                        cpu_np[r, 1] = 0
                if r_n < num_reqs:
                    cpu_np[r_n:num_reqs, :] = 0
                bp_view.zero_()
                bp_view[:, :2].copy_(cpu_view, non_blocking=cpu_buf.is_pinned())
                if self.device.type == "cuda" and cpu_buf.is_pinned() and not _is_graph_capturing(self.device):
                    ev_cur = self._local_tail_cpu_events[ring_slot]
                    if ev_cur is None:
                        ev_cur = torch.cuda.Event()
                        self._local_tail_cpu_events[ring_slot] = ev_cur
                    ev_cur.record(torch.cuda.current_stream(self.device))
                self._bp_tail_high_water = num_reqs
                if cache_key is not None and not any_flushed:
                    self._local_tail_dec_cache_key = cache_key
                    self._local_tail_dec_cache_r = r_n
                    self._local_tail_dec_prev_sl = tuple(sl_list_all)
                elif (
                    not self._has_spec_decode
                    and cam.max_query_len == 1
                    and r_n > 0
                    and req_ids_seq is not None
                    and len(req_ids_seq) >= r_n
                    and not any_flushed
                ):
                    cur_bidx_slow = tuple(
                        max(0, x - 1) // self._tail_sub_blk for x in sl_list_all
                    )
                    self._local_tail_dec_cache_key = (
                        num_reqs,
                        r_n,
                        tuple(req_ids_seq[:r_n]),
                        cur_bidx_slow,
                    )
                    self._local_tail_dec_cache_r = r_n
                    self._local_tail_dec_prev_sl = tuple(sl_list_all)
                else:
                    self._local_tail_dec_cache_key = None
                    self._local_tail_dec_prev_sl = None
            else:
                bp_view.zero_()
                self._bp_tail_high_water = num_reqs
                self._local_tail_dec_cache_key = None
                self._local_tail_dec_prev_sl = None
        meta_out = self._make_metadata(
            cam, num_decodes, num_decode_tokens, bp_view, uniform_query_len=u_qlen
        )
        with contextlib.suppress(Exception):
            meta_out._mkv_all_past_sinks = bool(all_past_sinks_cpu)  # type: ignore[attr-defined]
        return meta_out

    def _reserve_workspace(self) -> None:
        # Reserve the single shared bounded BF16 prefill slab (<= 16 MiB default, <= 32 MiB
        # hard cap — NEVER O(max_model_len) / 2+ GiB!). Idempotent if already reserved during
        # `profile_run()` before KV-pool sizing; skipped only when explicitly disabled via
        # `VLLM_MANIFOLD_USE_SCRATCH_PREFILL=0`.
        if not _is_scratch_prefill_enabled():
            return
        sched_cfg = getattr(self.vllm_config, "scheduler_config", None)
        cache_cfg = getattr(self.vllm_config, "cache_config", None)
        model_cfg = getattr(self.vllm_config, "model_config", None)
        can_continuation = bool(
            getattr(sched_cfg, "enable_chunked_prefill", False)
            or getattr(cache_cfg, "enable_prefix_caching", False)
            or getattr(self.vllm_config, "speculative_config", None) is not None
        )
        max_model_len = int(getattr(model_cfg, "max_model_len", 0) or 0)
        if (
            (can_continuation or self.kv_cache_spec.head_size > 256)
            and (_HAVE_MANIFOLD_TRITON or is_flash_attn_varlen_func_available())
            and max_model_len > 0
        ):
            bs = self.kv_cache_spec.block_size
            raw_batched = int(getattr(sched_cfg, "max_num_batched_tokens", 0) or 0)
            _reserve_scratch_kv(
                self.device,
                self.kv_cache_spec.num_kv_heads,
                self.kv_cache_spec.head_size,
                max_num_batched_tokens=(raw_batched if raw_batched > 0 else None),
                block_size=bs,
                max_model_len=max_model_len,
            )


class ManifoldAttentionImpl(TurboQuantAttentionImpl):
    """Full GigaKV / ManifoldKV-v2 attention implementation (CUDA and Intel XPU)."""

    forward_includes_kv_cache_update: ClassVar[bool] = False
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16, torch.float16]

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "giga_5b5b",
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        **kwargs,
    ):
        if not ManifoldAttentionBackend.supports_attn_type(attn_type):
            raise NotImplementedError(
                f"ManifoldAttentionImpl only supports DECODER self-attention, got attn_type={attn_type!r}."
            )
        if logits_soft_cap is not None:
            lsc_f = float(logits_soft_cap)
            if not math.isfinite(lsc_f) or lsc_f < 0.0:
                raise ValueError(
                    f"ManifoldAttentionImpl requires finite logits_soft_cap >= 0.0, got {logits_soft_cap!r}."
                )
            if lsc_f > 0.0:
                raise NotImplementedError(
                    "ManifoldAttentionImpl does not support logits_soft_cap."
                )
        if alibi_slopes is not None or bool(kwargs.get("use_alibi_sqrt", False)):
            raise NotImplementedError(
                "ManifoldAttentionImpl does not support alibi_slopes."
            )
        if (
            kwargs.get("attention_chunk_size") is not None
            or bool(kwargs.get("use_chunked_local_attention", False))
            or (kwargs.get("chunk_lookback") is not None and int(kwargs.get("chunk_lookback") or 0) > 0)
        ):
            raise NotImplementedError(
                "ManifoldAttentionImpl does not support chunked local attention "
                "(attention_chunk_size / chunk_lookback)."
            )
        if bool(kwargs.get("use_dcp", False)) or bool(kwargs.get("use_pcp", False)):
            raise NotImplementedError(
                "ManifoldAttentionImpl does not support Context Parallelism (DCP/PCP)."
            )
        head_size_v = kwargs.get("head_size_v", None)
        if head_size_v is not None and int(head_size_v) != int(head_size):
            raise NotImplementedError(
                f"ManifoldAttentionImpl requires head_size_v == head_size, "
                f"got head_size={head_size}, head_size_v={head_size_v}."
            )
        if head_size not in (64, 128, 256, 512):
            raise ValueError(
                f"ManifoldAttentionImpl requires head_size in (64, 128, 256, 512), got {head_size}"  # noqa: E501
            )
        eff_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        if int(num_heads) <= 0 or int(eff_kv_heads) <= 0 or (int(num_heads) % int(eff_kv_heads)) != 0:
            raise ValueError(
                f"ManifoldAttentionImpl requires num_heads > 0, num_kv_heads > 0, and "
                f"num_heads % num_kv_heads == 0, got num_heads={num_heads}, num_kv_heads={eff_kv_heads}."
            )
        self.num_heads = int(num_heads)
        self.head_size = int(head_size)
        if scale is None:
            eff_scale = float(self.head_size) ** -0.5
        elif isinstance(scale, torch.Tensor):
            eff_scale = float(scale.item())
        else:
            eff_scale = float(scale)
        if not math.isfinite(eff_scale):
            raise ValueError(f"ManifoldAttentionImpl requires finite scale, got {scale!r}.")
        self.scale = eff_scale
        self.num_kv_heads = int(eff_kv_heads)
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.preset = get_manifold_preset(kv_cache_dtype)
        self.sliding_window = _normalize_sliding_window(sliding_window)
        self._anchor_macro_period = (
            1
            if (self.sliding_window is not None and self.sliding_window > 0)
            else _ANCHOR_MACRO_PERIOD
        )
        sinks = kwargs.get("sinks")
        if sinks is not None:
            if (
                not isinstance(sinks, torch.Tensor)
                or sinks.ndim != 1
                or int(sinks.shape[0]) != self.num_heads
            ):
                raise ValueError(
                    f"ManifoldAttentionImpl expects 1D sinks tensor of shape ({self.num_heads},), "
                    f"got {type(sinks).__name__} with shape {getattr(sinks, 'shape', None)}."
                )
        self.sinks = sinks
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name
        self._explicit_non_causal = (
            kwargs.get("causal", True) is False
            or kwargs.get("is_causal", True) is False
        )
        self._use_non_causal_flag = bool(kwargs.get("use_non_causal", False))
        self.is_causal = not (self._explicit_non_causal or self._use_non_causal_flag)
        self.fa_version = get_flash_attn_version(head_size=head_size)

    def fused_output_quant_supported(self, quant_key: Any) -> bool:
        return False

    def _resolve_owner_kv_params(self, kv_layer: Any) -> tuple[Any, int]:
        """Resolve `(preset, anchor_macro_period)` from the KV-owning layer so KV-sharing
        consumers with different sliding_window / hybrid settings always decode with the
        producer's exact physical layout."""
        owner_impl = getattr(kv_layer, "impl", None) if kv_layer is not None else None
        preset = getattr(owner_impl, "preset", self.preset) if owner_impl is not None else self.preset
        mp = int(
            getattr(owner_impl, "_anchor_macro_period", self._anchor_macro_period)
            if owner_impl is not None
            else self._anchor_macro_period
        )
        return preset, mp

    def _resolve_sinks_f32(
        self, layer: Any, device: torch.device
    ) -> torch.Tensor | None:
        """Return pre-cached contiguous FP32 GPU `self.sinks` to avoid per-step BF16->FP32
        cast allocations and CUDA-graph H2D crashes when `self.sinks` lives in BF16 or CPU."""
        if self.sinks is None:
            return None
        dev = _canon_device(device)
        if layer is not None:
            cached = getattr(layer, "_mkv_sinks_f32", None)
            cached_meta = getattr(layer, "_mkv_sinks_f32_meta", None)
            cur_meta = (int(self.sinks.data_ptr()), _tensor_version(self.sinks), dev)
            if (
                isinstance(cached, torch.Tensor)
                and cached.device == dev
                and cached.dtype == torch.float32
                and cached.is_contiguous()
                and not cached.is_inference()
                and (cached_meta == cur_meta or _is_graph_capturing(dev))
            ):
                return cached
            if not _is_graph_capturing(dev):
                with torch.inference_mode(False), torch.no_grad():
                    s_new = self.sinks.to(device=dev, dtype=torch.float32).contiguous()
                    if s_new.is_inference():
                        s_new = s_new.clone()
                    if (
                        isinstance(cached, torch.Tensor)
                        and cached.device == dev
                        and cached.dtype == torch.float32
                        and cached.shape == s_new.shape
                        and cached.is_contiguous()
                        and not cached.is_inference()
                    ):
                        cached.copy_(s_new)
                        layer._mkv_sinks_f32_meta = cur_meta
                        return cached
                    layer._mkv_sinks_f32 = s_new
                    layer._mkv_sinks_f32_meta = cur_meta
                    return s_new
        if self.sinks.device == dev and self.sinks.dtype == torch.float32 and self.sinks.is_contiguous():
            return self.sinks
        return self.sinks.to(device=dev, dtype=torch.float32).contiguous()

    def _resolve_is_causal(self, layer: Any, attn_metadata: Any) -> bool:
        if (
            self._explicit_non_causal
            or (getattr(layer, "is_causal", True) is False)
            or (getattr(layer, "causal", True) is False)
        ):
            return False
        raw_m_causal = (
            getattr(attn_metadata, "causal", None)
            if attn_metadata is not None
            else None
        )
        meta_has_causal = isinstance(raw_m_causal, bool)
        if self._use_non_causal_flag or bool(getattr(layer, "use_non_causal", False)):
            # Model-wide `use_non_causal=True` (e.g. mixed causal/non-causal DFlash/DSpark):
            # honor explicit per-group `attn_metadata.causal` bool when present, defaulting
            # to False when metadata omits `.causal` (or leaves it None) to preserve #154.
            return bool(raw_m_causal) if meta_has_causal else False
        return bool(raw_m_causal) if meta_has_causal else True

    def _flash_attn_varlen(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        *,
        causal: bool = True,
        window_size: tuple[int, int] | None = None,
        return_softmax_lse: bool = False,
    ) -> Any:
        if flash_attn_varlen_func is None:
            raise RuntimeError("flash_attn_varlen_func is not available")
        if q.stride(-1) != 1:
            q = q.contiguous()
        if k.dtype != q.dtype:
            k = k.to(dtype=q.dtype)
        if k.stride(-1) != 1:
            k = k.contiguous()
        if v.dtype != q.dtype:
            v = v.to(dtype=q.dtype)
        if v.stride(-1) != 1:
            v = v.contiguous()
        if (
            cu_seqlens_q.dtype != torch.int32
            or cu_seqlens_q.device != q.device
            or not cu_seqlens_q.is_contiguous()
        ):
            cu_seqlens_q = cu_seqlens_q.to(device=q.device, dtype=torch.int32).contiguous()
        if (
            cu_seqlens_k.dtype != torch.int32
            or cu_seqlens_k.device != q.device
            or not cu_seqlens_k.is_contiguous()
        ):
            cu_seqlens_k = cu_seqlens_k.to(device=q.device, dtype=torch.int32).contiguous()
        kw: dict[str, Any] = {
            "cu_seqlens_q": cu_seqlens_q,
            "cu_seqlens_k": cu_seqlens_k,
            "max_seqlen_q": max_seqlen_q,
            "max_seqlen_k": max_seqlen_k,
            "softmax_scale": self.scale,
            "causal": causal,
        }
        if self.fa_version is not None:
            kw["fa_version"] = self.fa_version
        if window_size is not None:
            kw["window_size"] = window_size
        if return_softmax_lse:
            kw["return_softmax_lse"] = True
        return flash_attn_varlen_func(q, k, v, **kw)

    def _kv_sharing_target_name(self, layer: Any) -> str | None:
        """Resolve `kv_sharing_target_layer_name` dynamically (handles late-bound
        speculators like `Gemma4Speculator._setup_gemma4_kv_sharing()` that set
        `layer.kv_sharing_target_layer_name` AFTER `ManifoldAttentionImpl.__init__`).
        """
        if layer is not None:
            dyn = getattr(layer, "kv_sharing_target_layer_name", None)
            if dyn is not None:
                return dyn
        return self.kv_sharing_target_layer_name

    def _is_kv_sharing_layer(
        self,
        layer: Any,
        key: Any = None,
        value: Any = None,
        *,
        check_kv_none: bool = False,
    ) -> bool:
        if self._kv_sharing_target_name(layer) is not None:
            return True
        if check_kv_none and (key is None or value is None):
            return True
        return False

    def _resolve_kv_owner_layer(self, layer: Any) -> Any:
        """Return the layer that owns `kv_cache` and its sidecars (sinks, tail, DC, R_k/R_q).

        For normal layers (`kv_sharing_target_layer_name is None`), returns `layer`.
        For KV-sharing layers (e.g. `gemma-4-12B-it-assistant` MTP or Gemma-3n/4 KV-sharing),
        resolves the target layer from `static_forward_context` (cached on `layer` so CUDA
        graph capture/replay never performs Python dict lookups).
        """
        target_name = self._kv_sharing_target_name(layer)
        if target_name is None or layer is None:
            return layer
        cached = getattr(layer, "_mkv_kv_sharing_target_layer", None)
        if cached is not None:
            return cached
        direct = getattr(layer, "kv_sharing_target_layer", None)
        if direct is not None:
            layer._mkv_kv_sharing_target_layer = direct
            return direct
        try:
            from vllm.config import get_current_vllm_config

            cfg = get_current_vllm_config()
            sfc = getattr(
                getattr(cfg, "compilation_config", None),
                "static_forward_context",
                None,
            )
            if isinstance(sfc, dict):
                target = sfc.get(target_name)
                if target is None:
                    # Handle prefix mismatches (e.g. "language_model.model.layers.0.self_attn"
                    # vs "model.layers.0.self_attn") via unique suffix match.
                    suf_a = "." + target_name
                    matches = [
                        v
                        for k, v in sfc.items()
                        if isinstance(k, str)
                        and (k.endswith(suf_a) or target_name.endswith("." + k))
                    ]
                    if len(matches) == 1:
                        target = matches[0]
                if target is not None:
                    layer._mkv_kv_sharing_target_layer = target
                    return target
                if not getattr(layer, "_mkv_kv_sharing_warned", False):
                    layer._mkv_kv_sharing_warned = True
                    logger.warning(
                        "GigaKV: could not resolve kv_sharing_target_layer_name=%r in "
                        "static_forward_context; falling back to local layer sidecars.",
                        target_name,
                    )
        except Exception as exc:  # noqa: BLE001
            if not getattr(layer, "_mkv_kv_sharing_warned", False):
                layer._mkv_kv_sharing_warned = True
                logger.warning(
                    "GigaKV: failed to resolve kv_sharing_target_layer_name=%r (%s); "
                    "falling back to local layer sidecars.",
                    target_name,
                    exc,
                )
        return layer

    def _resolve_sink_slot_budget(
        self,
        eff_tail_slots: int,
        *,
        cfg: Any,
        use_local_tail: bool,
        explicit_sink_slots: int,
        is_grow: bool = False,
    ) -> tuple[int, bool]:
        """Compute bounded exact-sink slot count (`<= _DEFAULT_SINK_BUDGET_BYTES` aggregate
        across all layers and `<= 64` for SWA) shared across cold-init, `cached_ok` grow,
        and `ready_sig` checks. Returns `(n_sink_slots, capped_by_budget)`."""
        if explicit_sink_slots > 0:
            return explicit_sink_slots, True
        prefix_cache_on = bool(
            getattr(getattr(cfg, "cache_config", None), "enable_prefix_caching", False)
        )
        cfg_seqs_s = int(
            getattr(getattr(cfg, "scheduler_config", None), "max_num_seqs", 0) or 0
        )
        if is_grow:
            n_sink_slots = max(8, int(eff_tail_slots))
        else:
            if prefix_cache_on and use_local_tail and cfg_seqs_s > 0:
                base_sink = max(2, cfg_seqs_s + min(cfg_seqs_s, 4))
            else:
                base_sink = (
                    max(cfg_seqs_s, eff_tail_slots) if cfg_seqs_s > 0 else eff_tail_slots
                )
            sink_mult = 2 if prefix_cache_on else 1
            sink_cap = max(2048, base_sink)
            n_sink_slots = max(8, min(sink_cap, base_sink * sink_mult))
        capped = False
        if self.sliding_window is not None and self.sliding_window > 0:
            if n_sink_slots > 64:
                n_sink_slots = 64
                capped = True
        model_cfg_s = getattr(cfg, "model_config", None)
        hf_raw_s = getattr(model_cfg_s, "hf_config", None)
        hf_cfg_s = (
            getattr(model_cfg_s, "hf_text_config", None)
            or getattr(hf_raw_s, "text_config", None)
            or hf_raw_s
        )
        n_layers_s = int(getattr(hf_cfg_s, "num_hidden_layers", 0) or 0)
        if n_layers_s > 0:
            bytes_per_sink_all = n_layers_s * 16 * self.num_kv_heads * self.head_size
            if bytes_per_sink_all > 0:
                budget_slots = max(8, _DEFAULT_SINK_BUDGET_BYTES // bytes_per_sink_all)
                if n_sink_slots > budget_slots:
                    n_sink_slots = budget_slots
                    capped = True
        return n_sink_slots, capped

    def _ensure_on_device(
        self,
        layer: Any,
        device: torch.device | str,
        tail_slots: int = _DEFAULT_TAIL_SLOTS,
        num_blocks: int = 0,
        use_local_tail: bool = False,
        local_tail_cap: int = 0,
        tail_sub_blk: int = _TAIL_SUB_BLK,
        tail_ring_pages: int = 1,
        use_anchor_page_16: bool = False,
        active_dtype: torch.dtype | None = None,
        kv_cache_ref: torch.Tensor | None = None,
    ) -> None:
        dev = _canon_device(device)
        is_kv4d = isinstance(kv_cache_ref, torch.Tensor) and kv_cache_ref.ndim == 4
        kv_ptr = int(kv_cache_ref.data_ptr()) if is_kv4d else 0
        env_sig = (
            is_rht2_enabled(),
            is_auto_demote_enabled(),
            os.environ.get("GIGAKV_4B_CODEBOOK", ""),
            os.environ.get("GIGAKV_2B_CODEBOOK", ""),
            os.environ.get("GIGAKV_5B_FP8_MMA", ""),
            os.environ.get("VLLM_MANIFOLD_VALUE_COHERENCE", ""),
            os.environ.get("VLLM_MANIFOLD_VALUE_SCALE", ""),
            os.environ.get("VLLM_MANIFOLD_SINK_SLOTS", ""),
        )
        tail_tok_cap = int(tail_sub_blk) * max(1, int(tail_ring_pages))
        need_loc_cols = tail_tok_cap * 2 * self.num_kv_heads * self.head_size
        req_active_dt = (
            active_dtype
            if active_dtype in (torch.float16, torch.bfloat16)
            else None
        )
        # O(1) top-of-function fast path (avoids 252x/step vllm.config imports & WeakSet ops
        # on 126L NVL72 models while still detecting device moves, capacity/column growth,
        # active_dtype flips, runtime env toggles, or sleep/wake kv_cache reallocation!).
        ready_sig = getattr(layer, "_mkv_ready_sig", None)
        if (
            ready_sig is not None
            and bool(getattr(layer, "_tq_cached", False))
            and len(ready_sig) == 12
        ):
            (
                r_dev,
                r_b2s_cap,
                r_adc_cap,
                r_use_loc,
                r_loc_cap,
                r_loc_cols,
                r_use_a16,
                r_kv_ptr,
                r_tslots,
                r_want_sinks,
                r_active_dt,
                r_env,
            ) = ready_sig
            if (
                r_dev == dev
                and r_env == env_sig
                and (req_active_dt is None or req_active_dt == r_active_dt)
                and (not r_want_sinks or num_blocks <= r_b2s_cap)
                and (not use_anchor_page_16 or (r_use_a16 and num_blocks <= r_adc_cap and getattr(layer, "_mkv_anchor_dc_slab", None) is not None))
                and (not use_local_tail or (r_use_loc and local_tail_cap <= r_loc_cap and need_loc_cols <= r_loc_cols))
                and (kv_ptr == 0 or r_kv_ptr == 0 or kv_ptr == r_kv_ptr)
                and (
                    (not r_want_sinks)
                    or tail_slots <= r_tslots
                    or bool(getattr(layer, "_mkv_sink_budget_capped", False))
                    or bool(getattr(layer, "_mkv_cg_locked", False))
                    or _parse_pos_int_env("VLLM_MANIFOLD_SINK_SLOTS") > 0
                )
                and (
                    (not r_want_sinks)
                    or num_blocks <= 0
                    or getattr(layer, "_mkv_blk_to_sink", None) is not None
                )
            ):
                if kv_ptr != 0 and r_kv_ptr == 0 and num_blocks >= 1:
                    layer._mkv_last_kv_ptr = kv_ptr
                    layer._mkv_ready_sig = (
                        r_dev,
                        r_b2s_cap,
                        r_adc_cap,
                        r_use_loc,
                        r_loc_cap,
                        r_loc_cols,
                        r_use_a16,
                        kv_ptr,
                        r_tslots,
                        r_want_sinks,
                        r_active_dt,
                        r_env,
                    )
                return

        with contextlib.suppress(TypeError):
            _ACTIVE_LAYERS.add(layer)
        # Detect kv_cache reallocation (sleep(level=2) -> wake_up() / reset_prefix_cache())
        # including valid single-block (`num_blocks == 1`) 4D KV caches!
        prev_kv_ptr = int(getattr(layer, "_mkv_last_kv_ptr", 0) or 0)
        if (
            kv_ptr != 0
            and prev_kv_ptr != 0
            and kv_ptr != prev_kv_ptr
            and num_blocks >= 1
            and not _is_graph_capturing(dev)
        ):
            reset_sidecars_for_cache_reset([layer], drop_p16_alias=True)
        if kv_ptr != 0 and num_blocks >= 1:
            layer._mkv_last_kv_ptr = kv_ptr

        # Rebuild completely on device move, runtime codebook/RHT/value-scale env toggle,
        # or active_dtype change (`bf16 <-> fp16`) so preset, centroids, R, and prewarmed
        # caches never stay stale!
        cached_ok = bool(getattr(layer, "_tq_cached", False))
        device_moved = False
        if cached_ok:
            pi_t = getattr(layer, "_tq_PiT", None)
            prev_env = getattr(layer, "_mkv_cached_env_sig", None)
            prev_dt = getattr(layer, "_mkv_active_dtype", None)
            if pi_t is None or _canon_device(pi_t.device) != dev:
                cached_ok = False
                device_moved = True
                with contextlib.suppress(Exception):
                    delattr(layer, "_tq_cached")
            elif (
                not _is_graph_capturing(dev)
                and (
                    (prev_env is not None and prev_env[:7] != env_sig[:7])
                    or (req_active_dt is not None and prev_dt is not None and req_active_dt != prev_dt)
                )
            ):
                cached_ok = False
                with contextlib.suppress(Exception):
                    delattr(layer, "_tq_cached")
        if device_moved:
            layer._mkv_nested_controller = None
            layer._mkv_nested_staging = OrderedDict()
            layer._mkv_nested_page_owner = {}
            layer._mkv_sinks_f32 = None
            layer._mkv_sinks_f32_meta = None

        capturing = _is_graph_capturing(dev)
        cfg = None
        if not capturing:
            try:
                from vllm.config import get_current_vllm_config

                cfg = get_current_vllm_config()
            except Exception:
                cfg = None
        has_kv_transfer = (
            getattr(cfg, "kv_transfer_config", None) is not None
            or bool(getattr(layer, "_mkv_kv_transfer_active", False))
        )
        owner_impl = getattr(layer, "impl", None)
        owner_has_sinks = (
            getattr(owner_impl, "sinks", self.sinks) is not None
            if owner_impl is not None
            else (self.sinks is not None)
        )
        want_exact_sinks = (not owner_has_sinks) and (not has_kv_transfer)
        cg_locked = bool(getattr(layer, "_mkv_cg_locked", False))
        explicit_sink_slots = _parse_pos_int_env("VLLM_MANIFOLD_SINK_SLOTS")
        eff_tail_slots = int(tail_slots)
        if eff_tail_slots <= 0:
            eff_tail_slots = _DEFAULT_TAIL_SLOTS
            cfg_seqs = int(
                getattr(getattr(cfg, "scheduler_config", None), "max_num_seqs", 0) or 0
            )
            if cfg_seqs > 0:
                eff_tail_slots = max(2, cfg_seqs + min(cfg_seqs, 4))
        n_loc_req = (
            max(1, int(local_tail_cap))
            if local_tail_cap > 0
            else max(2, eff_tail_slots)
        )
        if cached_ok:
            if not want_exact_sinks and not capturing and has_kv_transfer:
                layer._mkv_sink_k = None
                layer._mkv_sink_v = None
                layer._mkv_blk_to_sink = None
                layer._mkv_sink_slots = 0
                layer._mkv_nested_controller = None
                layer._mkv_anchor_dc_slab = None
            if num_blocks > 0 and want_exact_sinks:
                self._ensure_sink_map(layer, num_blocks, dev)
            # Eagerly grow _mkv_sink_k/v if runtime concurrency exceeds cold-init slots
            # (NEVER reallocate while CUDA graphs are locked or VLLM_MANIFOLD_SINK_SLOTS is explicit!).
            if (
                want_exact_sinks
                and not capturing
                and not cg_locked
                and explicit_sink_slots <= 0
                and eff_tail_slots > int(getattr(layer, "_mkv_sink_slots", 0) or 0)
            ):
                cur_sk = getattr(layer, "_mkv_sink_k", None)
                cur_sv = getattr(layer, "_mkv_sink_v", None)
                if cur_sk is not None and cur_sv is not None:
                    old_n = int(cur_sk.shape[0])
                    new_n, sink_capped_g = self._resolve_sink_slot_budget(
                        eff_tail_slots,
                        cfg=cfg,
                        use_local_tail=use_local_tail,
                        explicit_sink_slots=explicit_sink_slots,
                        is_grow=True,
                    )
                    layer._mkv_sink_budget_capped = bool(sink_capped_g)
                    if new_n > old_n:
                        with torch.inference_mode(False), torch.no_grad():
                            new_sk = torch.zeros(
                                (new_n, NUM_EXACT_SINKS, self.num_kv_heads, self.head_size),
                                device=dev,
                                dtype=cur_sk.dtype,
                            )
                            new_sv = torch.zeros(
                                (new_n, NUM_EXACT_SINKS, self.num_kv_heads, self.head_size),
                                device=dev,
                                dtype=cur_sv.dtype,
                            )
                            new_sk[:old_n].copy_(cur_sk)
                            new_sv[:old_n].copy_(cur_sv)
                        layer._mkv_sink_k = new_sk
                        layer._mkv_sink_v = new_sv
                        layer._mkv_sink_slots = new_n
                        owner = getattr(layer, "_mkv_sink_owner", None)
                        if isinstance(owner, list):
                            owner.extend([-1] * (new_n - len(owner)))
                        free_s = getattr(layer, "_mkv_sink_free", None)
                        if isinstance(free_s, list):
                            free_s.extend(range(new_n - 1, old_n - 1, -1))
            if use_anchor_page_16 and not has_kv_transfer and num_blocks > 0 and not capturing:
                cur_adc = getattr(layer, "_mkv_anchor_dc_slab", None)
                # Allow re-creating when `cur_adc is None` even if `cg_locked` (e.g. after
                # `reset_sidecars_for_cache_reset(drop_p16_alias=True)`), while never resizing
                # a live captured slab while `cg_locked`.
                if cur_adc is None or (
                    not cg_locked
                    and (
                        cur_adc.shape[0] < num_blocks
                        or cur_adc.shape[1] != self.num_kv_heads
                        or cur_adc.shape[3] != self.head_size
                    )
                ):
                    is_ext_e = (
                        bool(getattr(layer, "_mkv_p16_is_extensible", False))
                        or _is_extensible_kv_cache_enabled(cfg)
                    )
                    if is_ext_e:
                        layer._mkv_p16_is_extensible = True
                    comm_e = getattr(layer, "_mkv_p16_committed_blocks", None)
                    aliased = _try_alias_p16_anchor_dc_slab(
                        kv_cache_ref,
                        num_blocks,
                        self.num_kv_heads,
                        self.head_size,
                        spec_pad=getattr(layer, "_mkv_p16_spec_pad", None),
                        zero_init=(False if (is_ext_e and comm_e is None) else None),
                        committed_blocks=comm_e,
                    )
                    with torch.inference_mode(False), torch.no_grad():
                        layer._mkv_anchor_dc_slab = (
                            aliased
                            if aliased is not None
                            else torch.zeros(
                                (num_blocks, self.num_kv_heads, 2, self.head_size),
                                device=dev,
                                dtype=torch.float16,
                            )
                        )
                        layer._mkv_anchor_dc_is_alias = aliased is not None
            if use_local_tail and not use_anchor_page_16 and not has_kv_transfer and not capturing and not cg_locked:
                cur_loc = getattr(layer, "_mkv_local_tail_kv", None)
                need_cols = need_loc_cols
                if (
                    cur_loc is None
                    or cur_loc.shape[0] < n_loc_req + 1
                    or cur_loc.shape[1] < need_cols
                ):
                    loc_dt = getattr(layer, "_mkv_active_dtype", None)
                    if loc_dt not in (torch.float16, torch.bfloat16):
                        loc_dt = (
                            active_dtype
                            if active_dtype in (torch.float16, torch.bfloat16)
                            else (torch.bfloat16 if _device_supports_bf16(dev) else torch.float16)
                        )
                    new_rows = max(n_loc_req + 1, cur_loc.shape[0] if cur_loc is not None else 0)
                    new_cols = max(need_cols, cur_loc.shape[1] if cur_loc is not None else 0)
                    with torch.inference_mode(False), torch.no_grad():
                        new_loc = torch.zeros(
                            (new_rows, new_cols),
                            device=dev,
                            dtype=loc_dt,
                        )
                        if cur_loc is not None:
                            logger.warning(
                                "ManifoldKV resizing _mkv_local_tail_kv from %s to %s; "
                                "captured CUDA graphs may hold stale pointers if capture already ran.",
                                tuple(cur_loc.shape),
                                tuple(new_loc.shape),
                            )
                            new_loc[: cur_loc.shape[0], : cur_loc.shape[1]].copy_(
                                cur_loc.to(dtype=loc_dt)
                            )
                    layer._mkv_local_tail_kv = new_loc
            if num_blocks > 0 and not capturing and not has_kv_transfer:
                ctrl = getattr(layer, "_mkv_nested_controller", None)
                if ctrl is None and is_auto_demote_enabled():
                    cfg_d = get_auto_demote_config()
                    with torch.inference_mode(False), torch.no_grad():
                        layer._mkv_nested_controller = ManifoldNestedDemotionController(
                            max_pages=max(num_blocks, 64),
                            device=dev,
                            high_water_mark=float(cfg_d["high_water_mark"]),
                            critical_water_mark=float(cfg_d["critical_water_mark"]),
                            protected_recent_turns=int(cfg_d["protected_recent_turns"]),
                            protected_recent_pages=int(cfg_d["protected_recent_pages"]),
                            max_demote_tier=int(cfg_d["max_demote_tier"]),
                        )
                elif ctrl is not None:
                    ctrl.ensure_capacity(num_blocks)
            if not capturing:
                carrier_c = getattr(layer, "_mkv_dual_band_carrier", None)
                if carrier_c is not None:
                    prewarm_dual_band_carrier(carrier_c, dev, self.num_heads)
            if not isinstance(getattr(layer, "_mkv_nested_staging", None), OrderedDict):
                layer._mkv_nested_staging = OrderedDict(
                    getattr(layer, "_mkv_nested_staging", None) or {}
                )
            if not hasattr(layer, "_mkv_nested_page_owner"):
                layer._mkv_nested_page_owner = {}
            if not capturing:
                b2s_cap = (
                    int(layer._mkv_blk_to_sink.shape[0])
                    if getattr(layer, "_mkv_blk_to_sink", None) is not None
                    else (0 if want_exact_sinks else num_blocks)
                )
                adc_cap = (
                    int(layer._mkv_anchor_dc_slab.shape[0])
                    if getattr(layer, "_mkv_anchor_dc_slab", None) is not None
                    else 0
                )
                cur_loc_c = getattr(layer, "_mkv_local_tail_kv", None)
                loc_rows = int(cur_loc_c.shape[0]) - 1 if cur_loc_c is not None else 0
                loc_cols = int(cur_loc_c.shape[1]) if cur_loc_c is not None else 0
                layer._mkv_ready_sig = (
                    dev,
                    b2s_cap,
                    adc_cap,
                    cur_loc_c is not None,
                    loc_rows,
                    loc_cols,
                    getattr(layer, "_mkv_anchor_dc_slab", None) is not None,
                    kv_ptr if num_blocks >= 1 else 0,
                    int(getattr(layer, "_mkv_sink_slots", 0) or 0),
                    want_exact_sinks,
                    getattr(layer, "_mkv_active_dtype", None),
                    env_sig,
                )
            return
        if capturing:
            logger.warning(
                "ManifoldKV _ensure_on_device cold-init skipped during CUDA graph capture; "
                "ensure profile_run() or warmup runs before capture_model()."
            )
            return
        with torch.inference_mode(False), torch.no_grad():
            def _assign_or_copy(attr: str, new_t: torch.Tensor) -> torch.Tensor:
                if cg_locked:
                    cur_t = getattr(layer, attr, None)
                    if (
                        isinstance(cur_t, torch.Tensor)
                        and cur_t.shape == new_t.shape
                        and cur_t.dtype == new_t.dtype
                        and cur_t.device == new_t.device
                    ):
                        if cur_t.data_ptr() != new_t.data_ptr():
                            cur_t.copy_(new_t)
                        return cur_t
                setattr(layer, attr, new_t)
                return new_t

            self.preset = get_manifold_preset(
                self.kv_cache_dtype,
                is_hybrid=bool(getattr(layer, "_mkv_is_hybrid", False)),
            )
            D = self.head_size
            rv_override = getattr(layer, "_mkv_R_v_override", None)
            if isinstance(rv_override, torch.Tensor) and tuple(rv_override.shape) == (D, D):
                R_new = rv_override.to(device=dev, dtype=torch.float32).contiguous()
            else:
                R_new = _get_shared_rht(D, dev, is_rht2_enabled())
            R = _assign_or_copy("_tq_PiT", R_new)
            layer._tq_Pi = R
            _assign_or_copy("_tq_centroids", get_lloyd_max_codebook(self.preset.k_bits, dev)[0])

            qk_norm = getattr(layer, "_mkv_qk_norm", None)
            if qk_norm is not None:
                is_neox = bool(getattr(layer, "_mkv_qk_norm_neox", True))
                if len(qk_norm) >= 4:
                    kw, qw, rotary_dim, is_neox = qk_norm[:4]
                else:
                    kw, qw, rotary_dim = qk_norm
                rope_layout = getattr(layer, "_mkv_qk_norm_rope_layout", None)
                act_pairs = (
                    rope_layout[0]
                    if (isinstance(rope_layout, (tuple, list)) and len(rope_layout) >= 1)
                    else None
                )
                rope_off = (
                    int(rope_layout[1])
                    if (
                        isinstance(rope_layout, (tuple, list))
                        and len(rope_layout) >= 2
                        and rope_layout[1] is not None
                    )
                    else 0
                )
                d_q, d_k_inv = compute_postrope_cs_precond(
                    kw.to(dev),
                    qw.to(dev),
                    rotary_dim,
                    is_neox_style=bool(is_neox),
                    active_pairs=act_pairs,
                    rope_dim_offset=rope_off,
                )
                _assign_or_copy("_mkv_R_k", (d_k_inv.unsqueeze(1) * R).contiguous())
                _assign_or_copy("_mkv_R_q", (d_q.unsqueeze(1) * R).contiguous())
            else:
                _assign_or_copy("_mkv_R_k", R)
                _assign_or_copy("_mkv_R_q", R)
            eff_dtype = active_dtype
            if eff_dtype not in (torch.bfloat16, torch.float16):
                cfg_dt = getattr(getattr(cfg, "model_config", None), "dtype", None)
                if cfg_dt in (torch.bfloat16, torch.float16):
                    eff_dtype = cfg_dt
                elif not _device_supports_bf16(dev):
                    eff_dtype = torch.float16
                else:
                    eff_dtype = torch.bfloat16
            layer._mkv_active_dtype = eff_dtype
            prewarm_manifold_device_caches(
                dev,
                self.preset,
                R,
                layer._mkv_R_k,
                layer._mkv_R_q,
                active_dtype=eff_dtype,
            )
            if eff_dtype == torch.bfloat16:
                # Reuse the prewarmed _R_CAST_CACHE / _R_T_CAST_CACHE tensors (or copy in-place
                # when CUDA graphs are locked so captured pointers never go stale!).
                _assign_or_copy("_mkv_R_k_bf16", _cast_r(layer._mkv_R_k, dev, torch.bfloat16))
                _assign_or_copy("_mkv_R_q_bf16", _cast_r(layer._mkv_R_q, dev, torch.bfloat16))
                _assign_or_copy("_mkv_R_v_bf16", _cast_r(R, dev, torch.bfloat16))
                _assign_or_copy("_mkv_R_vT_bf16", _cast_r_t(R, dev, torch.bfloat16))
            else:
                layer._mkv_R_k_bf16 = None
                layer._mkv_R_q_bf16 = None
                layer._mkv_R_v_bf16 = None
                layer._mkv_R_vT_bf16 = None
            layer._mkv_prefill_rot = None
            layer._mkv_blk_to_sink_map = OrderedDict()
            if (
                not has_kv_transfer
                and getattr(layer, "_mkv_nested_controller", None) is None
                and is_auto_demote_enabled()
            ):
                cfg_d = get_auto_demote_config()
                layer._mkv_nested_controller = ManifoldNestedDemotionController(
                    max_pages=max(num_blocks, 64),
                    device=dev,
                    high_water_mark=float(cfg_d["high_water_mark"]),
                    critical_water_mark=float(cfg_d["critical_water_mark"]),
                    protected_recent_turns=int(cfg_d["protected_recent_turns"]),
                    protected_recent_pages=int(cfg_d["protected_recent_pages"]),
                    max_demote_tier=int(cfg_d["max_demote_tier"]),
                )
            elif has_kv_transfer:
                layer._mkv_nested_controller = None
            else:
                layer._mkv_nested_controller = getattr(layer, "_mkv_nested_controller", None)
            if not isinstance(getattr(layer, "_mkv_nested_staging", None), OrderedDict):
                layer._mkv_nested_staging = OrderedDict(
                    getattr(layer, "_mkv_nested_staging", None) or {}
                )
            if not hasattr(layer, "_mkv_nested_page_owner"):
                layer._mkv_nested_page_owner = {}
            if not hasattr(layer, "_mkv_dual_band_carrier"):
                layer._mkv_dual_band_carrier = None
            elif layer._mkv_dual_band_carrier is not None:
                prewarm_dual_band_carrier(layer._mkv_dual_band_carrier, dev, self.num_heads)
            if not hasattr(layer, "_mkv_rope_params"):
                layer._mkv_rope_params = (D, 10000.0, True)
            if use_anchor_page_16 and not has_kv_transfer and num_blocks > 0:
                cur_adc_c = getattr(layer, "_mkv_anchor_dc_slab", None)
                if (
                    cg_locked
                    and isinstance(cur_adc_c, torch.Tensor)
                    and cur_adc_c.device == dev
                    and cur_adc_c.shape[0] >= num_blocks
                    and cur_adc_c.shape[1] == self.num_kv_heads
                    and cur_adc_c.shape[3] == D
                ):
                    pass
                else:
                    is_ext_c = (
                        bool(getattr(layer, "_mkv_p16_is_extensible", False))
                        or _is_extensible_kv_cache_enabled(cfg)
                    )
                    if is_ext_c:
                        layer._mkv_p16_is_extensible = True
                    comm_c = getattr(layer, "_mkv_p16_committed_blocks", None)
                    aliased = _try_alias_p16_anchor_dc_slab(
                        kv_cache_ref,
                        num_blocks,
                        self.num_kv_heads,
                        D,
                        spec_pad=getattr(layer, "_mkv_p16_spec_pad", None),
                        zero_init=(False if (is_ext_c and comm_c is None) else None),
                        committed_blocks=comm_c,
                    )
                    layer._mkv_anchor_dc_slab = (
                        aliased
                        if aliased is not None
                        else torch.zeros(
                            (num_blocks, self.num_kv_heads, 2, D),
                            device=dev,
                            dtype=torch.float16,
                        )
                    )
                    layer._mkv_anchor_dc_is_alias = aliased is not None
            elif not cg_locked:
                layer._mkv_anchor_dc_slab = None
                layer._mkv_anchor_dc_is_alias = False

            if use_local_tail and not use_anchor_page_16 and not has_kv_transfer:
                cur_loc_c = getattr(layer, "_mkv_local_tail_kv", None)
                if (
                    cg_locked
                    and isinstance(cur_loc_c, torch.Tensor)
                    and cur_loc_c.device == dev
                    and cur_loc_c.dtype == eff_dtype
                    and cur_loc_c.shape[0] >= n_loc_req + 1
                    and cur_loc_c.shape[1] >= need_loc_cols
                ):
                    pass
                else:
                    layer._mkv_local_tail_kv = torch.zeros(
                        (n_loc_req + 1, tail_tok_cap * 2 * self.num_kv_heads * D),
                        device=dev,
                        dtype=eff_dtype,
                    )
            elif not cg_locked:
                layer._mkv_local_tail_kv = None

            if want_exact_sinks:
                cur_sk_c = getattr(layer, "_mkv_sink_k", None)
                cur_sv_c = getattr(layer, "_mkv_sink_v", None)
                cur_b2s_c = getattr(layer, "_mkv_blk_to_sink", None)
                if (
                    cg_locked
                    and isinstance(cur_sk_c, torch.Tensor)
                    and isinstance(cur_sv_c, torch.Tensor)
                    and cur_sk_c.device == dev
                    and cur_sk_c.dtype == eff_dtype
                    and cur_sk_c.shape[2] == self.num_kv_heads
                    and cur_sk_c.shape[3] == D
                    and (num_blocks <= 0 or (isinstance(cur_b2s_c, torch.Tensor) and cur_b2s_c.device == dev and cur_b2s_c.shape[0] >= num_blocks))
                ):
                    n_keep_s = int(cur_sk_c.shape[0])
                    if isinstance(cur_b2s_c, torch.Tensor):
                        cur_b2s_c.fill_(-1)
                    cur_sk_c.zero_()
                    cur_sv_c.zero_()
                    layer._mkv_sink_slots = n_keep_s
                    layer._mkv_sink_owner = [-1] * n_keep_s
                    layer._mkv_sink_free = list(range(n_keep_s - 1, -1, -1))
                    layer._mkv_sink_cursor = 0
                    layer._mkv_b2s_dirty = False
                else:
                    n_sink_slots, sink_capped_c = self._resolve_sink_slot_budget(
                        eff_tail_slots,
                        cfg=cfg,
                        use_local_tail=use_local_tail,
                        explicit_sink_slots=explicit_sink_slots,
                        is_grow=False,
                    )
                    layer._mkv_sink_slots = n_sink_slots
                    layer._mkv_sink_budget_capped = bool(sink_capped_c)
                    layer._mkv_sink_k = torch.zeros(
                        (n_sink_slots, NUM_EXACT_SINKS, self.num_kv_heads, D),
                        device=dev,
                        dtype=eff_dtype,
                    )
                    layer._mkv_sink_v = torch.zeros(
                        (n_sink_slots, NUM_EXACT_SINKS, self.num_kv_heads, D),
                        device=dev,
                        dtype=eff_dtype,
                    )
                    layer._mkv_blk_to_sink = None
                    layer._mkv_sink_owner = [-1] * n_sink_slots
                    layer._mkv_sink_free = list(range(n_sink_slots - 1, -1, -1))
                    layer._mkv_sink_cursor = 0
                    if num_blocks > 0:
                        self._ensure_sink_map(layer, num_blocks, dev)
            elif not cg_locked:
                layer._mkv_sink_slots = 0
                layer._mkv_sink_k = None
                layer._mkv_sink_v = None
                layer._mkv_blk_to_sink = None
                layer._mkv_sink_free = []
            if self.sinks is not None:
                self._resolve_sinks_f32(layer, dev)
        layer._tq_cached = True
        layer._mkv_cached_env_sig = env_sig
        b2s_cap_i = (
            int(layer._mkv_blk_to_sink.shape[0])
            if getattr(layer, "_mkv_blk_to_sink", None) is not None
            else (0 if want_exact_sinks else num_blocks)
        )
        adc_cap_i = (
            int(layer._mkv_anchor_dc_slab.shape[0])
            if getattr(layer, "_mkv_anchor_dc_slab", None) is not None
            else 0
        )
        cur_loc_i = getattr(layer, "_mkv_local_tail_kv", None)
        loc_rows_i = int(cur_loc_i.shape[0]) - 1 if cur_loc_i is not None else 0
        loc_cols_i = int(cur_loc_i.shape[1]) if cur_loc_i is not None else 0
        layer._mkv_ready_sig = (
            dev,
            b2s_cap_i,
            adc_cap_i,
            cur_loc_i is not None,
            loc_rows_i,
            loc_cols_i,
            getattr(layer, "_mkv_anchor_dc_slab", None) is not None,
            kv_ptr if num_blocks >= 1 else 0,
            int(getattr(layer, "_mkv_sink_slots", 0) or 0),
            want_exact_sinks,
            eff_dtype,
            env_sig,
        )

    def attach_nested_demotion_controller(self, layer: Any, controller: Any) -> None:
        """Attach a `ManifoldNestedDemotionController` to `layer` for O(1) K4V4->K4V2->K2V2 demotion."""
        layer._mkv_nested_controller = controller
        layer._mkv_ready_sig = None

    def attach_dual_band_carrier(self, layer: Any, carrier: Any) -> None:
        """Attach a precomputed `DualBandCarrier` (`c_fast`) to `layer`."""
        layer._mkv_dual_band_carrier = carrier
        layer._mkv_dual_band_explicit = carrier is not None

    def attach_nope_high_gain_policy(
        self,
        layer: Any,
        *,
        rope_theta: float | None = None,
        qk_scale_factor: float = 1.0,
        gqa_ratio: float | None = None,
    ) -> Any:
        """Attach a ManifoldKV v5 NoPE / High-Gain Erasure-Zeroing policy to `layer`."""
        from gigakv.layout import detect_nope_high_gain_sensitivity

        gqa = float(self.num_kv_groups) if gqa_ratio is None else float(gqa_ratio)
        policy = detect_nope_high_gain_sensitivity(
            rope_theta=rope_theta,
            qk_scale_factor=qk_scale_factor,
            gqa_ratio=gqa,
            head_dim=self.head_size,
        )
        layer._mkv_nope_high_gain_policy = policy
        ctrl = getattr(layer, "_mkv_nested_controller", None)
        if ctrl is not None and policy.max_demote_tier < ctrl.max_demote_tier:
            ctrl.max_demote_tier = policy.max_demote_tier
        return policy

    def _dual_band_explicitly_disabled(self) -> bool:
        raw = os.environ.get("VLLM_MANIFOLD_DUAL_BAND_DC", "").strip().lower()
        return raw in ("0", "false", "no", "off")

    @staticmethod
    def _positions_contiguous_for_dual_band(
        meta: ManifoldMetadata | None, device: torch.device
    ) -> bool:
        """Return False if `meta is None` or explicit `meta.positions` is non-contiguous
        (e.g. M-RoPE / custom positions where contiguous decode/prefill add-back would drift)."""
        if meta is None:
            return False
        pos_t = getattr(meta, "positions", None)
        if pos_t is None:
            return True
        cached = getattr(meta, "_mkv_pos_contiguous", None)
        if cached is not None:
            return bool(cached)
        if _is_graph_capturing(device):
            return True
        ok = True
        pos_off = int(getattr(meta, "pos_offset", 0))
        try:
            if pos_t.ndim != 1:
                ok = False
            elif not meta.is_prefill or (
                2 <= int(getattr(meta, "uniform_query_len", 0)) <= _MAX_UNIFORM_VERIFY_QLEN
            ):
                pos_cpu = getattr(meta, "positions_cpu", None)
                if pos_cpu is None and pos_t.device.type == "cpu":
                    pos_cpu = pos_t
                sl_cpu = getattr(meta, "seq_lens_cpu", None)
                if sl_cpu is None and meta.seq_lens.device.type == "cpu":
                    sl_cpu = meta.seq_lens
                if pos_cpu is not None and sl_cpu is not None:
                    if not meta.is_prefill:
                        n_chk = min(int(pos_cpu.shape[0]), int(sl_cpu.shape[0]))
                        if n_chk > 0:
                            sl_v = sl_cpu[:n_chk].to(dtype=torch.int64)
                            nz = sl_v > 0
                            if bool(nz.any()):
                                exp = (sl_v[nz] - 1 + pos_off).clamp_min(0)
                                ok = bool(torch.equal(pos_cpu[:n_chk].to(dtype=torch.int64)[nz], exp))
                    else:
                        u_q = int(getattr(meta, "uniform_query_len", 0))
                        if u_q > 0:
                            B_u = min(int(sl_cpu.shape[0]), int(pos_cpu.shape[0]) // max(1, u_q))
                            if B_u > 0:
                                sl_v = sl_cpu[:B_u].to(dtype=torch.int64)
                                q_offs = torch.arange(u_q, dtype=torch.int64)
                                nz_b = sl_v > 0
                                if bool(nz_b.any()):
                                    exp = (sl_v[nz_b, None] - u_q + q_offs[None, :] + pos_off).clamp_min(0).reshape(-1)
                                    got = pos_cpu[: B_u * u_q].to(dtype=torch.int64).view(B_u, u_q)[nz_b].reshape(-1)
                                    ok = bool(torch.equal(got, exp))
                # Note: Real vLLM V1 `CommonAttentionMetadata` passes 1D GPU `positions`
                # without `positions_cpu` (and sets `seq_lens_cpu=None` under spec-decode).
                # Keep `ok = True` (0 host-device syncs!) for 1D GPU `positions` since
                # `pos_t.ndim != 1` above already rejects 2D/3D M-RoPE and `do_kv_cache_update`
                # uses `force_logical=True` so `(k - X) + X == k` cancels identically!
            else:
                qsl_cpu = getattr(meta, "query_start_loc_cpu", None)
                qsl_t = qsl_cpu if qsl_cpu is not None else getattr(meta, "query_start_loc", None)
                if qsl_t is None:
                    ok = False
                else:
                    qsl = qsl_t.tolist()
                    sl = ManifoldAttentionImpl._exact_seq_lens_list(meta)
                    p_list = pos_t.to(torch.int64).tolist()
                    num_reqs = min(len(qsl) - 1, len(sl))
                    for r in range(num_reqs):
                        if int(sl[r]) <= 0:
                            continue
                        s, e = int(qsl[r]), int(qsl[r + 1])
                        if e <= s:
                            continue
                        if e > len(p_list):
                            ok = False
                            break
                        q_len = e - s
                        cached_r = max(0, int(sl[r]) - q_len)
                        if p_list[s:e] != list(
                            range(cached_r + pos_off, cached_r + q_len + pos_off)
                        ):
                            ok = False
                            break
        except Exception as exc:
            logger.warning(
                "GigaKV: _positions_contiguous_for_dual_band failed (%s); disabling Dual-Band for safety.",
                exc,
            )
            ok = False
        with contextlib.suppress(Exception):
            meta._mkv_pos_contiguous = ok  # type: ignore[attr-defined]
        return ok

    def _resolve_dual_band_carrier(
        self,
        layer: Any,
        *,
        key: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        sub_blk: int = 64,
        meta: ManifoldMetadata | None = None,
        allow_case_b: bool = True,
        require_meta_contiguous: bool = False,
    ) -> Any:
        """Return active `DualBandCarrier` for `layer`, lazily extracting Case-A (from
        `k_proj.bias`) or single-req Block-0 Case-B ONLY when `VLLM_MANIFOLD_DUAL_BAND_DC=1`
        (or explicitly attached via `attach_dual_band_carrier()`).
        Skips fast-band RoPE phase ALU on NoPE / non-standard scaled RoPE layers."""
        if layer is None or self._dual_band_explicitly_disabled():
            return None
        db_env_on = is_dual_band_dc_enabled()
        explicit_attached = bool(getattr(layer, "_mkv_dual_band_explicit", False))
        if not db_env_on and not explicit_attached:
            return None
        # Resolve real accelerator device (never default to "cpu" when GPU tensors exist!)
        dev_chk = torch.device("cpu")
        for _cand in (
            key,
            positions,
            (getattr(meta, "seq_lens", None) if meta is not None else None),
            getattr(layer, "_tq_PiT", None),
        ):
            if isinstance(_cand, torch.Tensor) and _cand.device.type != "cpu":
                dev_chk = _cand.device
                break
        if bool(getattr(layer, "_mkv_dual_band_tainted", False)) or bool(
            getattr(layer, "_mkv_stored_unstripped", False)
        ):
            return None
        if require_meta_contiguous:
            if not self._positions_contiguous_for_dual_band(meta, dev_chk):
                if bool(getattr(layer, "_mkv_stored_stripped", False)) or (
                    bool(getattr(layer, "_mkv_cg_locked", False))
                    and getattr(layer, "_mkv_dual_band_carrier", None) is not None
                ):
                    # Layer already holds live stripped KV history OR has live captured
                    # FULL CUDA graphs with HAS_DUAL_BAND=True baked in: keep Dual-Band
                    # active so non-contiguous prefills cancel via force_logical=True and
                    # meta=None fails closed rather than tainting a CG-locked layer!
                    pass
                else:
                    if (
                        meta is None or getattr(meta, "positions", None) is not None
                    ) and not _is_graph_capturing(dev_chk):
                        layer._mkv_dual_band_tainted = True
                    return None
        if not bool(getattr(layer, "_mkv_rope_is_standard", True)):
            return None
        nope_pol = getattr(layer, "_mkv_nope_high_gain_policy", None)
        if nope_pol is not None and getattr(nope_pol, "skip_fast_band_phase_alu", False):
            return None
        rot_params = getattr(layer, "_mkv_rope_params", None)
        if rot_params is not None and len(rot_params) >= 2 and (
            float(rot_params[1]) == 0.0 or int(rot_params[0]) <= 0
        ):
            return None
        carrier = getattr(layer, "_mkv_dual_band_carrier", None)
        if (
            carrier is None
            and db_env_on
            and not _is_graph_capturing(dev_chk)
            and not bool(getattr(layer, "_mkv_cg_locked", False))
        ):
            rot_dim, rope_base, is_neox = getattr(
                layer, "_mkv_rope_params", (self.head_size, 10000.0, True)
            )
            # Case A: extract from k_proj.bias if attached to layer (skip if k_norm present)
            has_k_norm = getattr(layer, "k_norm", None) is not None or getattr(
                layer, "_mkv_qk_norm", None
            ) is not None
            k_bias = None if has_k_norm else getattr(layer, "_mkv_k_proj_bias", None)
            if not has_k_norm and k_bias is None:
                kp = getattr(layer, "k_proj", None)
                if kp is not None:
                    k_bias = getattr(kp, "bias", None)
            if (
                k_bias is not None
                and k_bias.numel() == self.num_kv_heads * self.head_size
            ):
                from gigakv.codec import estimate_fast_carrier_from_bias

                carrier = estimate_fast_carrier_from_bias(
                    k_bias.detach().reshape(self.num_kv_heads, self.head_size),
                    rotary_dim=rot_dim,
                    block_size=sub_blk,
                    base=rope_base,
                    is_neox_style=is_neox,
                )
                layer._mkv_dual_band_carrier = carrier
                layer._mkv_dual_band_source = "bias"
            elif (
                allow_case_b
                and not bool(getattr(layer, "_mkv_stored_unstripped", False))
                and key is not None
                and positions is not None
                and key.shape[0] >= max(NUM_EXACT_SINKS + 4, 16)
            ):
                # Case B: lazy extraction strictly before any unstripped block is stored
                # (prevents mid-serving None -> carrier_C state flip corrupting APC/active reqs)
                # and strictly from single-request Block 0 (p0_min == 0).
                has_kv_transfer_db = bool(
                    getattr(layer, "_mkv_kv_transfer_active", False)
                    or getattr(layer, "_mkv_disable_case_b_dual_band", False)
                )
                if not has_kv_transfer_db:
                    try:
                        from vllm.config import get_current_vllm_config

                        cfg_db = get_current_vllm_config()
                        has_kv_transfer_db = getattr(cfg_db, "kv_transfer_config", None) is not None
                    except Exception:
                        pass
                if not has_kv_transfer_db:
                    k_cand_b0 = key
                    p_cand_b0 = positions
                    sm_cand_b0 = getattr(meta, "slot_mapping", None) if meta is not None else None
                    if meta is not None:
                        n_act_db = int(getattr(meta, "num_actual_tokens", 0) or 0)
                        if n_act_db > 0 and n_act_db < k_cand_b0.shape[0]:
                            k_cand_b0 = k_cand_b0[:n_act_db]
                            p_cand_b0 = p_cand_b0[:n_act_db]
                            if isinstance(sm_cand_b0, torch.Tensor) and sm_cand_b0.shape[0] >= n_act_db:
                                sm_cand_b0 = sm_cand_b0[:n_act_db]
                        if meta.seq_lens.shape[0] > 1:
                            # Multi-req / n>1 parallel sampling first batch: slice request 0's span
                            qsl_db = getattr(meta, "query_start_loc_cpu", None)
                            if qsl_db is not None and qsl_db.shape[0] >= 2:
                                r0_s, r0_e = int(qsl_db[0].item()), int(qsl_db[1].item())
                                if r0_e > r0_s and r0_e <= k_cand_b0.shape[0] and r0_e <= p_cand_b0.shape[0]:
                                    k_cand_b0 = k_cand_b0[r0_s:r0_e]
                                    p_cand_b0 = p_cand_b0[r0_s:r0_e]
                                    if isinstance(sm_cand_b0, torch.Tensor) and sm_cand_b0.shape[0] >= r0_e:
                                        sm_cand_b0 = sm_cand_b0[r0_s:r0_e]
                    if (
                        isinstance(sm_cand_b0, torch.Tensor)
                        and sm_cand_b0.shape[0] >= p_cand_b0.shape[0]
                    ):
                        valid_sm_b0 = sm_cand_b0[: p_cand_b0.shape[0]].to(device=p_cand_b0.device) >= 0
                        k_cand_b0 = k_cand_b0[valid_sm_b0]
                        p_cand_b0 = p_cand_b0[valid_sm_b0]
                    if p_cand_b0.numel() >= max(NUM_EXACT_SINKS + 4, 16):
                        p0_min = int(p_cand_b0.min().item())
                        if p0_min == 0:
                            blk0_cap = max(sub_blk, 16)
                            blk0_mask = (p_cand_b0 >= 0) & (p_cand_b0 < blk0_cap)
                            n_blk0 = int(blk0_mask.sum().item())
                            if n_blk0 >= max(NUM_EXACT_SINKS + 4, 16):
                                from gigakv.codec import estimate_fast_carrier_from_block0

                                k_b0 = k_cand_b0[blk0_mask][:blk0_cap]
                                p_b0 = p_cand_b0[blk0_mask][:blk0_cap]
                                carrier = estimate_fast_carrier_from_block0(
                                    k_b0,
                                    positions0=p_b0,
                                    rotary_dim=rot_dim,
                                    block_size=sub_blk,
                                    base=rope_base,
                                    is_neox_style=is_neox,
                                )
                                layer._mkv_dual_band_carrier = carrier
                                layer._mkv_dual_band_source = "block0"
        if carrier is not None and _is_dual_band_active(carrier):
            return carrier
        return None

    @staticmethod
    def _exact_seq_lens_list(meta: ManifoldMetadata) -> list[int]:
        """Exact per-request seq_lens cached once per step on `meta` (avoids stale
        `seq_lens_cpu_upper_bound` under speculative decoding AND avoids 28x GPU syncs)."""
        cached = getattr(meta, "_mkv_exact_sl_list", None)
        if cached is not None:
            return cached
        if not getattr(meta, "has_spec_decode", False) and meta.seq_lens_cpu is not None:
            sl_l = meta.seq_lens_cpu.tolist()
        else:
            sl_l = meta.seq_lens.tolist()
        with contextlib.suppress(Exception):
            meta._mkv_exact_sl_list = sl_l  # type: ignore[attr-defined]
        return sl_l

    def _derive_batch_positions(
        self,
        meta: ManifoldMetadata | None,
        n_total: int,
        start_tok: int,
        device: torch.device,
        *,
        force_logical: bool = False,
    ) -> torch.Tensor | None:
        if meta is None or n_total <= start_tok:
            return None
        need_len = n_total - start_tok
        pos_off = int(getattr(meta, "pos_offset", 0))
        if (
            not force_logical
            and getattr(meta, "positions", None) is not None
            and meta.positions is not None
            and meta.positions.ndim == 1
        ):
            p = meta.positions[start_tok:n_total].to(device=device, dtype=torch.int64) + pos_off
            if p.shape[0] < need_len:
                pad = torch.full((need_len - p.shape[0],), pos_off, device=device, dtype=torch.int64)
                p = torch.cat([p, pad], dim=0)
            return p
        if not meta.is_prefill:
            p = (meta.seq_lens[start_tok:n_total].to(device=device, dtype=torch.int64) - 1 + pos_off).clamp_min(0)
            if p.shape[0] < need_len:
                pad = torch.full((need_len - p.shape[0],), pos_off, device=device, dtype=torch.int64)
                p = torch.cat([p, pad], dim=0)
            return p
        u_qlen = int(getattr(meta, "uniform_query_len", 0))
        if (
            2 <= u_qlen <= _MAX_UNIFORM_VERIFY_QLEN
            and need_len >= u_qlen
            and (need_len % u_qlen) == 0
        ) or _is_graph_capturing(device):
            eff_q = u_qlen if 2 <= u_qlen <= _MAX_UNIFORM_VERIFY_QLEN else 1
            req_start = start_tok // eff_q
            B_u = min(max(0, int(meta.seq_lens.shape[0]) - req_start), (n_total - req_start * eff_q + eff_q - 1) // eff_q)
            if B_u > 0:
                sl_g = meta.seq_lens[req_start : req_start + B_u].to(device=device, dtype=torch.int64)
                q_offs = torch.arange(eff_q, device=device, dtype=torch.int64)
                p_all = (sl_g[:, None] - eff_q + q_offs[None, :] + pos_off).clamp_min(0).reshape(B_u * eff_q)
                sub_off = start_tok - req_start * eff_q
                p = p_all[sub_off : sub_off + need_len]
                if p.shape[0] < need_len:
                    pad = torch.full((need_len - p.shape[0],), pos_off, device=device, dtype=torch.int64)
                    p = torch.cat([p, pad], dim=0)
                return p
            return torch.full((need_len,), pos_off, device=device, dtype=torch.int64)
        qsl_t = (
            meta.query_start_loc_cpu
            if meta.query_start_loc_cpu is not None
            else getattr(meta, "query_start_loc", None)
        )
        if qsl_t is None:
            return None
        qsl = qsl_t.tolist()
        sl = self._exact_seq_lens_list(meta)
        num_reqs = min(len(qsl) - 1, len(sl))
        pos_parts: list[torch.Tensor] = []
        for r in range(num_reqs):
            s, e = int(qsl[r]), int(qsl[r + 1])
            q_len = e - s
            if q_len <= 0:
                continue
            cached = max(0, int(sl[r]) - q_len)
            pos_parts.append(
                torch.arange(
                    cached + pos_off, cached + q_len + pos_off, device=device, dtype=torch.int64
                )
            )
        if not pos_parts:
            return None
        all_pos = torch.cat(pos_parts, dim=0)
        if all_pos.shape[0] >= n_total:
            return all_pos[start_tok:n_total]
        p = all_pos[start_tok:]
        if p.shape[0] < need_len:
            pad = torch.full((need_len - p.shape[0],), pos_off, device=device, dtype=torch.int64)
            p = torch.cat([p, pad], dim=0)
        return p

    def store_nested_pages(
        self,
        layer: Any,
        key: torch.Tensor,
        value: torch.Tensor,
        block_table_row: torch.Tensor,
        start_pos: int,
        page_size: int,
        *,
        pos_offset: int = 0,
        num_blocks: int = 0,
    ) -> list[int]:
        """Encode full pages into 2-plane `Manifold-Nested` storage managed by the layer's
        `ManifoldNestedDemotionController`, enabling live mixed-tier `K4V4->K4V2->K2V2` decode."""
        N = int(key.shape[0])
        if N <= 0 or page_size <= 0 or block_table_row.numel() == 0:
            return []
        max_bt_val = int(block_table_row.max().item())
        self._ensure_on_device(layer, key.device, num_blocks=max(num_blocks, max_bt_val + 1))
        ctrl = getattr(layer, "_mkv_nested_controller", None)
        if ctrl is None:
            cfg_d = get_auto_demote_config()
            with torch.inference_mode(False), torch.no_grad():
                ctrl = ManifoldNestedDemotionController(
                    max_pages=max(num_blocks, max_bt_val + 1, 64),
                    device=key.device,
                    high_water_mark=float(cfg_d["high_water_mark"]),
                    critical_water_mark=float(cfg_d["critical_water_mark"]),
                    protected_recent_turns=int(cfg_d["protected_recent_turns"]),
                    protected_recent_pages=int(cfg_d["protected_recent_pages"]),
                    max_demote_tier=int(cfg_d["max_demote_tier"]),
                )
            layer._mkv_nested_controller = ctrl
        carrier = self._resolve_dual_band_carrier(
            layer,
            key=key,
            positions=torch.arange(
                start_pos + pos_offset,
                start_pos + pos_offset + N,
                device=key.device,
                dtype=torch.int64,
            ),
            sub_blk=page_size,
        )
        absorbed_rv = is_absorbed_rv_enabled(layer)
        R = layer._tq_PiT
        R_k = getattr(layer, "_mkv_R_k", R)
        stored_pids: list[int] = []
        base_blk_id = max(num_blocks, ctrl.max_pages)
        staging = getattr(layer, "_mkv_nested_staging", None)
        cur = 0
        while cur < N:
            page_off = (start_pos + cur) % page_size
            take = min(page_size - page_off, N - cur)
            logical_p = (start_pos + cur) // page_size
            if logical_p >= int(block_table_row.numel()):
                break
            pid = int(block_table_row[logical_p].item())
            if pid < 0:
                cur += take
                continue
            ctrl.ensure_capacity(pid + 1)
            sink_mask = (
                (torch.arange(page_off, page_off + take, device=key.device) < NUM_EXACT_SINKS)
                if (logical_p == 0 and self.sinks is None and page_off < NUM_EXACT_SINKS)
                else None
            )
            enc = manifold_nested_encode_page(
                key[cur : cur + take],
                value[cur : cur + take],
                R,
                R_k_mat=R_k,
                sink_mask=sink_mask,
                dual_band_carrier=carrier,
                start_pos=start_pos + cur + pos_offset,
                absorbed_rv=absorbed_rv,
                as_block=True,
            )
            ctrl.register_page(
                pid,
                enc,
                k1_blk_id=base_blk_id + pid,
                v1_blk_id=2 * base_blk_id + pid,
                tier=TIER_K4V4,
            )
            if isinstance(staging, dict):
                staging.pop(pid, None)
            stored_pids.append(pid)
            cur += take
        return stored_pids

    def _register_nested_page_from_kv(
        self,
        layer: Any,
        ctrl: ManifoldNestedDemotionController,
        pid: int,
        k_blk: torch.Tensor,
        v_blk: torch.Tensor,
        *,
        num_blocks: int,
        already_rotated: bool = False,
        carrier: Any = None,
        start_pos: int = 0,
        positions: torch.Tensor | None = None,
        absorbed_rv: bool = False,
        sink_mask: torch.Tensor | None = None,
        owner_blk0: int | None = None,
    ) -> None:
        """Encode one sealed physical block into a 2-plane `NestedBlockEncoding` in `ctrl._pages`."""
        ctrl.ensure_capacity(pid + 1)
        if already_rotated:
            enc = manifold_nested_encode_rotated_block(
                k_blk, v_blk, sink_mask=sink_mask
            )
        else:
            R = layer._tq_PiT
            R_k = getattr(layer, "_mkv_R_k", R)
            enc = manifold_nested_encode_page(
                k_blk,
                v_blk,
                R,
                R_k_mat=R_k,
                sink_mask=sink_mask,
                dual_band_carrier=carrier,
                start_pos=start_pos,
                positions=positions,
                absorbed_rv=absorbed_rv,
                as_block=True,
            )
        base_blk_id = max(num_blocks, ctrl.max_pages)
        ctrl.register_page(
            pid,
            enc,
            k1_blk_id=base_blk_id + pid,
            v1_blk_id=2 * base_blk_id + pid,
            tier=TIER_K4V4,
        )
        page_owner = getattr(layer, "_mkv_nested_page_owner", None)
        if page_owner is None:
            page_owner = {}
            layer._mkv_nested_page_owner = page_owner
        is_swa_reg = self.sliding_window is not None and self.sliding_window > 0
        if owner_blk0 is not None and (int(owner_blk0) > 0 if is_swa_reg else int(owner_blk0) >= 0):
            page_owner[int(pid)] = int(owner_blk0)
        else:
            page_owner.pop(int(pid), None)
        staging = getattr(layer, "_mkv_nested_staging", None)
        if isinstance(staging, dict):
            staging.pop(pid, None)

    def _evict_nested_on_slot_zero(
        self,
        layer: Any,
        ctrl: ManifoldNestedDemotionController | None,
        sm_slice: torch.Tensor,
        block_size: int,
        meta: Any = None,
    ) -> None:
        """Evict any recycled physical block written at offset 0 from `ctrl._pages` and
        `_mkv_nested_staging`, even when eager staging is currently bypassed."""
        if ctrl is None or block_size <= 0 or sm_slice.numel() == 0:
            return
        staging = getattr(layer, "_mkv_nested_staging", None)
        if not ctrl._pages and not staging and not getattr(ctrl, "_registered_pages", None) and ctrl.num_demoted_pages == 0:
            return
        page_owner = getattr(layer, "_mkv_nested_page_owner", None)
        cache_key = (int(sm_slice.data_ptr()), int(sm_slice.numel()), int(block_size))
        pids0: list[int] | None = None
        if meta is not None:
            cached = getattr(meta, "_mkv_pids0_cache", None)
            if isinstance(cached, tuple) and len(cached) == 2 and cached[0] == cache_key:
                pids0 = cached[1]
        if pids0 is None:
            sm64 = sm_slice.to(torch.int64)
            zero_mask = (sm64 >= 0) & ((sm64 % block_size) == 0)
            if bool(zero_mask.any().item()):
                pids0 = [int(p) for p in (sm64[zero_mask] // block_size).tolist()]
            else:
                pids0 = []
            if meta is not None:
                with contextlib.suppress(Exception):
                    meta._mkv_pids0_cache = (cache_key, pids0)  # type: ignore[attr-defined]
        if not pids0:
            return
        for ipid in pids0:
            if ipid < 0:
                continue
            tier_non_k4 = (
                ipid < int(ctrl.max_pages) and ctrl.get_tier(ipid) != TIER_K4V4
            )
            if (
                ipid in ctrl._pages
                or ipid in getattr(ctrl, "_registered_pages", ())
                or tier_non_k4
            ):
                ctrl.evict_page(ipid)
            if isinstance(staging, dict):
                staging.pop(ipid, None)
            if isinstance(page_owner, dict):
                page_owner.pop(ipid, None)

    def _stage_nested_rotated_tokens(
        self,
        layer: Any,
        ctrl: ManifoldNestedDemotionController,
        pid: int,
        offs: torch.Tensor | None,
        k_rot: torch.Tensor,
        v_rot: torch.Tensor,
        *,
        block_size: int,
        num_blocks: int,
        sink_flags: torch.Tensor | None = None,
        off_list: list[int] | None = None,
        owner_blk0: int | None = None,
    ) -> bool:
        """Stage partial rotated tokens for unsealed block `pid`; seals into `ctrl._pages`
        and releases the staging buffer as soon as all `block_size` slots are populated.
        Uses a pure-Python `filled_mask` bitmask so normal decode steps have ZERO GPU syncs."""
        if pid < 0 or block_size <= 0:
            return False
        staging = getattr(layer, "_mkv_nested_staging", None)
        if not isinstance(staging, OrderedDict):
            staging = OrderedDict(staging or {})
            layer._mkv_nested_staging = staging
        page_owner: dict[int, int] = getattr(layer, "_mkv_nested_page_owner", None)
        if page_owner is None:
            page_owner = {}
            layer._mkv_nested_page_owner = page_owner
        ol = off_list if off_list is not None else (offs.tolist() if offs is not None else [])
        has_zero = 0 in ol
        is_swa_st = self.sliding_window is not None and self.sliding_window > 0
        eff_owner = (
            int(owner_blk0)
            if (owner_blk0 is not None and (int(owner_blk0) > 0 if is_swa_st else int(owner_blk0) >= 0))
            else None
        )
        st = staging.get(pid)
        if st is not None:
            staging.move_to_end(pid)
        if st is not None and not has_zero:
            st_owner = st.get("owner_blk0")
            if eff_owner is not None:
                if st_owner is None or st_owner != eff_owner:
                    staging.pop(pid, None)
                    st = None
            else:
                # Allow `meta=None` (`owner_blk0 is None`) strictly contiguous disjoint
                # continuation on non-SWA layers so incremental sealing works cleanly;
                # reject SWA (`is_swa_st`) or explicit invalid `owner_blk0` (e.g. null blk0=0).
                in_mask_chk = 0
                min_o = block_size
                for o_c in ol:
                    oi_c = int(o_c)
                    if 0 <= oi_c < block_size:
                        in_mask_chk |= 1 << oi_c
                        if oi_c < min_o:
                            min_o = oi_c
                cur_m = int(st.get("filled_mask", 0))
                contig_append = (
                    (not is_swa_st)
                    and (owner_blk0 is None)
                    and 0 < min_o < block_size
                    and in_mask_chk != 0
                    and (in_mask_chk & cur_m) == 0
                    and (cur_m & ((1 << min_o) - 1)) == ((1 << min_o) - 1)
                )
                if not contig_append:
                    staging.pop(pid, None)
                    st = None
        if st is None and not has_zero and pid in ctrl._pages:
            # Partial speculative-verify overwrite of an already-sealed page: ONLY patch
            # when `pid` is still K4V4 AND owned by the SAME verified sequence (`eff_owner`).
            # Fail-closed when owner is unknown (None or SWA blk0=0) to prevent cross-request stitching!
            same_owner = (
                eff_owner is not None
                and page_owner.get(int(pid)) is not None
                and page_owner.get(int(pid)) == eff_owner
            )
            cur_tier = ctrl.get_tier(pid) if pid < int(ctrl.max_pages) else TIER_K4V4
            if cur_tier != TIER_K4V4 or not same_owner:
                ctrl.evict_page(pid)
                page_owner.pop(int(pid), None)
                return False
            from gigakv.vllm_ops import manifold_nested_dequant_page

            old_pg = ctrl.get_page(pid)
            k_old, v_old = manifold_nested_dequant_page(
                old_pg,
                cur_tier,
                layer._tq_PiT,
                rotated_space=True,
                out_dtype=torch.float32,
            )
            if k_old.shape[0] != block_size:
                ctrl.evict_page(pid)
                page_owner.pop(int(pid), None)
            else:
                k_old = k_old.clone()
                v_old = v_old.clone()
                if offs is None and len(ol) == 1:
                    k_old[int(ol[0])] = k_rot[0].to(torch.float32)
                    v_old[int(ol[0])] = v_rot[0].to(torch.float32)
                else:
                    k_old[offs] = k_rot.to(torch.float32)
                    v_old[offs] = v_rot.to(torch.float32)
                is_blk0_page = (
                    (eff_owner is not None and int(pid) == eff_owner)
                    or (
                        self.sinks is None
                        and sink_flags is not None
                        and (
                            bool(sink_flags)
                            if isinstance(sink_flags, bool)
                            else bool(sink_flags.any().item())
                        )
                    )
                )
                sm_patch = (
                    (torch.arange(block_size, device=k_rot.device) < NUM_EXACT_SINKS)
                    if (is_blk0_page and self.sinks is None)
                    else None
                )
                self._register_nested_page_from_kv(
                    layer,
                    ctrl,
                    pid,
                    k_old,
                    v_old,
                    num_blocks=num_blocks,
                    already_rotated=True,
                    sink_mask=sm_patch,
                    owner_blk0=eff_owner,
                )
                return True
        st_dt = getattr(layer, "_mkv_active_dtype", None)
        if st_dt not in (torch.float16, torch.bfloat16):
            st_dt = torch.bfloat16 if _device_supports_bf16(k_rot.device) else torch.float16
        if (
            st is None
            or st["block_size"] != block_size
            or has_zero
        ):
            tier_non_k4_z = (
                pid < int(ctrl.max_pages) and ctrl.get_tier(pid) != TIER_K4V4
            )
            if has_zero and (
                pid in ctrl._pages
                or pid in getattr(ctrl, "_registered_pages", ())
                or tier_non_k4_z
            ):
                ctrl.evict_page(pid)
                page_owner.pop(int(pid), None)
            # LRU-bounded staging dict to prevent unbounded VRAM leak while protecting active reqs
            if len(staging) >= 256 and pid not in staging:
                staging.popitem(last=False)
            with torch.inference_mode(False), torch.no_grad():
                st = {
                    "block_size": block_size,
                    "k_rot": torch.zeros(
                        (block_size, self.num_kv_heads, self.head_size),
                        device=k_rot.device,
                        dtype=st_dt,
                    ),
                    "v_rot": torch.zeros(
                        (block_size, self.num_kv_heads, self.head_size),
                        device=v_rot.device,
                        dtype=st_dt,
                    ),
                    "filled_mask": 0,
                    "has_sink": False,
                    "sink_mask": torch.zeros((block_size,), device=k_rot.device, dtype=torch.bool),
                    "owner_blk0": eff_owner,
                }
            staging[pid] = st
            staging.move_to_end(pid)
        elif eff_owner is not None and st.get("owner_blk0") is None:
            st["owner_blk0"] = eff_owner
        st_dt = st["k_rot"].dtype
        if len(ol) == 1 and offs is None:
            o0 = int(ol[0])
            st["k_rot"][o0] = k_rot[0].to(st_dt)
            st["v_rot"][o0] = v_rot[0].to(st_dt)
            if sink_flags is not None and self.sinks is None:
                if isinstance(sink_flags, bool):
                    if sink_flags and 0 <= o0 < NUM_EXACT_SINKS:
                        st["sink_mask"][o0] = True
                        st["has_sink"] = True
                elif isinstance(sink_flags, torch.Tensor):
                    st["sink_mask"][o0] = sink_flags.reshape(-1)[0].to(
                        device=k_rot.device, dtype=torch.bool
                    )
                    if 0 <= o0 < NUM_EXACT_SINKS:
                        st["has_sink"] = True
        else:
            st["k_rot"][offs] = k_rot.to(st_dt)
            st["v_rot"][offs] = v_rot.to(st_dt)
            if sink_flags is not None and self.sinks is None:
                st["sink_mask"][offs] = sink_flags.to(device=k_rot.device, dtype=torch.bool)
                if any(0 <= int(o_i) < NUM_EXACT_SINKS for o_i in ol):
                    st["has_sink"] = True
        fm = st["filled_mask"]
        for o_i in ol:
            if 0 <= o_i < block_size:
                fm |= 1 << o_i
        st["filled_mask"] = fm
        full_mask = (1 << block_size) - 1
        if fm == full_mask:
            st_done = staging.pop(pid)
            sm_done = st_done["sink_mask"] if st_done["has_sink"] else None
            self._register_nested_page_from_kv(
                layer,
                ctrl,
                pid,
                st_done["k_rot"],
                st_done["v_rot"],
                num_blocks=num_blocks,
                already_rotated=True,
                sink_mask=sm_done,
                owner_blk0=st_done.get("owner_blk0"),
            )
            return True
        return False

    def _update_nested_pages_from_slots(
        self,
        layer: Any,
        ctrl: ManifoldNestedDemotionController,
        k: torch.Tensor,
        v: torch.Tensor,
        sm_slice: torch.Tensor,
        *,
        block_size: int,
        num_blocks: int,
        subblock_plan: tuple[
            torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, bool
        ]
        | None = None,
        positions: torch.Tensor | None = None,
        pos_offset: int = 0,
        carrier: Any = None,
        absorbed_rv: bool = False,
        rot_pair: tuple[torch.Tensor, torch.Tensor] | None = None,
        meta: Any = None,
        tok_offset: int = 0,
        is_uniform_verify: bool = False,
        u_qlen: int = 0,
    ) -> None:
        """Physically encode and register 2-plane `NestedBlockEncoding` pages into `ctrl._pages`
        whenever full `block_size` blocks seal inside `do_kv_cache_update()`."""
        if k.shape[0] == 0 or block_size <= 0:
            return
        dev = k.device
        n_tok = int(k.shape[0])
        tok_owners: list[int | None] | None = None
        is_swa_ns = self.sliding_window is not None and self.sliding_window > 0
        min_own_b0 = 1 if is_swa_ns else 0
        if (
            meta is not None
            and getattr(meta, "block_table", None) is not None
            and meta.block_table.shape[0] > 0
            and meta.block_table.shape[1] > 0
        ):
            bt0_all = meta.block_table[:, 0].tolist()
            tok_owners = [None] * n_tok
            if not getattr(meta, "is_prefill", False):
                for t_i in range(min(n_tok, len(bt0_all))):
                    b0_v = int(bt0_all[t_i])
                    if b0_v >= min_own_b0:
                        tok_owners[t_i] = b0_v
            elif is_uniform_verify and u_qlen > 0:
                for t_i in range(n_tok):
                    r_i = t_i // u_qlen
                    if r_i < len(bt0_all) and int(bt0_all[r_i]) >= min_own_b0:
                        tok_owners[t_i] = int(bt0_all[r_i])
            else:
                qsl_c = getattr(meta, "query_start_loc_cpu", None)
                qsl_l = (
                    qsl_c.tolist()
                    if qsl_c is not None
                    else meta.query_start_loc.tolist()
                )
                start_r = int(getattr(meta, "num_decodes", 0)) if tok_offset > 0 else 0
                end_r = min(len(qsl_l) - 1, len(bt0_all))
                for r_i in range(start_r, end_r):
                    b0_v = int(bt0_all[r_i])
                    if b0_v < min_own_b0:
                        continue
                    rs_i = max(0, int(qsl_l[r_i]) - tok_offset)
                    re_i = min(n_tok, int(qsl_l[r_i + 1]) - tok_offset)
                    for t_i in range(rs_i, re_i):
                        tok_owners[t_i] = b0_v
        have_rot = (
            rot_pair is not None
            and rot_pair[0] is not None
            and rot_pair[1] is not None
            and rot_pair[0].shape[0] == k.shape[0]
        )
        if (
            subblock_plan is not None
            and dc_subblock_size(block_size) == block_size
            and subblock_plan[0] is not None
        ):
            tok_starts, blk_ids, rem_idx, _ = subblock_plan
        elif (
            block_size >= 2
            and (block_size & (block_size - 1)) == 0
            and k.shape[0] >= block_size
        ):
            tok_starts, blk_ids, rem_idx, _ = find_contiguous_full_subblocks(
                sm_slice, block_size
            )
        else:
            tok_starts, blk_ids, rem_idx = None, None, None

        if tok_starts is not None and blk_ids is not None:
            for ts, pid in zip(tok_starts.tolist(), blk_ids.tolist()):
                if pid < 0:
                    continue
                own_ts = (
                    tok_owners[ts]
                    if (tok_owners is not None and 0 <= ts < len(tok_owners))
                    else None
                )
                pos_blk = (
                    positions[ts : ts + block_size]
                    if (positions is not None and ts + block_size <= positions.shape[0])
                    else None
                )
                sink_mask = None
                start_pos_abs = pos_offset
                if pos_blk is not None:
                    start_pos_abs = int(pos_blk[0].item())
                    if self.sinks is None:
                        rel_pos = pos_blk - pos_offset
                        if bool(((rel_pos >= 0) & (rel_pos < NUM_EXACT_SINKS)).any().item()):
                            sink_mask = (rel_pos >= 0) & (rel_pos < NUM_EXACT_SINKS)
                if have_rot:
                    assert rot_pair is not None
                    self._register_nested_page_from_kv(
                        layer,
                        ctrl,
                        int(pid),
                        rot_pair[0][ts : ts + block_size],
                        rot_pair[1][ts : ts + block_size],
                        num_blocks=num_blocks,
                        already_rotated=True,
                        sink_mask=sink_mask,
                        owner_blk0=own_ts,
                    )
                else:
                    self._register_nested_page_from_kv(
                        layer,
                        ctrl,
                        int(pid),
                        k[ts : ts + block_size],
                        v[ts : ts + block_size],
                        num_blocks=num_blocks,
                        already_rotated=False,
                        carrier=carrier,
                        start_pos=start_pos_abs,
                        positions=pos_blk,
                        absorbed_rv=absorbed_rv,
                        sink_mask=sink_mask,
                        owner_blk0=own_ts,
                    )
        else:
            rem_idx = (sm_slice >= 0).nonzero(as_tuple=False).squeeze(-1)

        if rem_idx is not None and rem_idx.numel() > 0:
            sm_rem = sm_slice[rem_idx].to(torch.int64)
            rem_idx_l = rem_idx.tolist() if tok_owners is not None else None
            pos_rem = (
                positions[rem_idx]
                if (positions is not None and int(rem_idx.max().item()) < positions.shape[0])
                else None
            )
            if have_rot:
                assert rot_pair is not None
                k_rem_rot = rot_pair[0][rem_idx]
                v_rem_rot = rot_pair[1][rem_idx]
            else:
                k_rem = k[rem_idx]
                v_rem = v[rem_idx]
                k_rem_eff = k_rem
                if _is_dual_band_active(carrier) and pos_rem is not None:
                    k_rem_eff = _strip_dual_band_keys(k_rem, pos_rem, carrier)
                R = layer._tq_PiT
                R_k = getattr(layer, "_mkv_R_k", R)
                k_rem_rot = torch.matmul(k_rem_eff.float(), R_k.to(device=dev, dtype=torch.float32))
                v_rem_rot = (
                    v_rem.float()
                    if absorbed_rv
                    else torch.matmul(v_rem.float(), R.to(device=dev, dtype=torch.float32))
                )
            pids_rem = (sm_rem // block_size).tolist()
            offs_rem = (sm_rem % block_size).tolist()
            by_pid: dict[int, tuple[list[int], list[int], int | None]] = {}
            for idx_local, (pid_i, off_i) in enumerate(zip(pids_rem, offs_rem)):
                if pid_i < 0:
                    continue
                own_i = (
                    tok_owners[int(rem_idx_l[idx_local])]
                    if (
                        tok_owners is not None
                        and rem_idx_l is not None
                        and 0 <= int(rem_idx_l[idx_local]) < len(tok_owners)
                    )
                    else None
                )
                entry = by_pid.get(pid_i)
                if entry is None:
                    entry = ([], [], own_i)
                    by_pid[pid_i] = entry
                entry[0].append(idx_local)
                entry[1].append(off_i)
            for pid_i, (loc_idxs, off_list, own_i) in by_pid.items():
                loc_t = torch.tensor(loc_idxs, device=dev, dtype=torch.int64)
                off_t = torch.tensor(off_list, device=dev, dtype=torch.int64)
                sink_flags = None
                if pos_rem is not None and self.sinks is None:
                    rel_p = pos_rem[loc_t] - pos_offset
                    sink_flags = (rel_p >= 0) & (rel_p < NUM_EXACT_SINKS)
                self._stage_nested_rotated_tokens(
                    layer,
                    ctrl,
                    pid_i,
                    off_t,
                    k_rem_rot[loc_t],
                    v_rem_rot[loc_t],
                    block_size=block_size,
                    num_blocks=num_blocks,
                    sink_flags=sink_flags,
                    off_list=off_list,
                    owner_blk0=own_i,
                )

    def _read_tail_rot_for_req(
        self,
        kv_cache: torch.Tensor,
        attn_metadata: TurboQuantMetadata,
        req_idx: int,
        start_t: int,
        end_t: int,
        layer: Any,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Read rotated BF16 tail tokens `[start_t..end_t)` from local/BlockPool tail ring."""
        tail_blk_table = getattr(attn_metadata, "tail_blk_table", None)
        tail_sub_blk = int(getattr(attn_metadata, "tail_sub_blk", _TAIL_SUB_BLK))
        tail_ring_pages = int(getattr(attn_metadata, "tail_ring_pages", 1))
        n_tok = end_t - start_t
        if (
            tail_blk_table is None
            or n_tok <= 0
            or req_idx >= tail_blk_table.shape[0]
            or not _is_tail_block_size_compatible(int(kv_cache.shape[1]), tail_sub_blk)
        ):
            return None
        use_local = bool(getattr(attn_metadata, "use_local_tail", False))
        tail_kv_buf = (
            getattr(layer, "_mkv_local_tail_kv", None)
            if (use_local and layer is not None)
            else None
        )
        if use_local:
            if tail_kv_buf is None:
                return None
            row_use = tail_blk_table[req_idx, 0:1]
            if int(row_use[0].item()) <= 0:
                return None
            toks_per_blk = tail_sub_blk * tail_ring_pages
        else:
            row_use = tail_blk_table[req_idx]
            if int(row_use[0].item()) <= 0:
                return None
            _, toks_per_blk = compute_bp_tail_layout(
                kv_cache.shape[1],
                kv_cache.shape[3],
                self.head_size,
                tail_sub_blk=tail_sub_blk,
                tail_ring_pages=tail_ring_pages,
            )
        if toks_per_blk <= 0:
            return None
        tail_dt = (
            tail_kv_buf.dtype
            if tail_kv_buf is not None
            else (torch.bfloat16 if _device_supports_bf16(kv_cache.device) else torch.float16)
        )
        k_t = torch.empty(
            (n_tok, self.num_kv_heads, self.head_size),
            device=kv_cache.device,
            dtype=tail_dt,
        )
        v_t = torch.empty_like(k_t)
        ok = bp_tail_read_slice(
            kv_cache,
            row_use,
            start_t,
            end_t,
            k_t,
            v_t,
            toks_per_blk,
            tail_kv_buf=tail_kv_buf,
        )
        if not ok:
            return None
        return k_t, v_t

    @staticmethod
    def _should_eager_stage_nested(
        ctrl: ManifoldNestedDemotionController | None,
        num_blocks: int,
        meta: ManifoldMetadata | None,
        device: torch.device,
    ) -> bool:
        """True iff eager per-token Python nested staging should run in `do_kv_cache_update()`.

        Zero-overhead fast path: NEVER runs inside CUDA graph capture, and skips Python
        `NestedBlockEncoding` staging on large KV pools (`num_blocks >= 64`) while occupancy
        stays well below `high_water_mark` with 0 demoted pages. Keeps full physical 2-plane
        staging active on high-pressure batches, `meta=None`, and tight KV pools.
        """
        if ctrl is None or _is_graph_capturing(device):
            return False
        if meta is None:
            return True
        if ctrl.num_demoted_pages > 0 or num_blocks < 64:
            return True
        usage = getattr(meta, "kv_usage_ratio", None)
        if usage is not None:
            return float(usage) >= ctrl.high_water_mark * 0.8
        return ctrl.num_active_pages >= int(num_blocks * ctrl.high_water_mark * 0.8)

    def _maybe_auto_demote(
        self,
        layer: Any,
        kv_cache: torch.Tensor,
        attn_metadata: TurboQuantMetadata,
    ) -> list[int]:
        """Run automatic KV-pressure `ManifoldNestedDemotionController` live in `forward()`.
        Caches `(sl_list, bt_list, max_blk)` once per step on `attn_metadata` across all layers."""
        ctrl = getattr(layer, "_mkv_nested_controller", None)
        if ctrl is None or _is_graph_capturing(kv_cache.device):
            return []
        sm_demote = getattr(attn_metadata, "slot_mapping", None)
        if isinstance(sm_demote, torch.Tensor) and sm_demote.numel() > 0:
            if sm_demote.device.type == "cpu":
                if not bool((sm_demote >= 0).any().item()):
                    return []
            elif int(getattr(attn_metadata, "num_actual_tokens", 0) or 0) <= 0:
                return []
        num_blocks = int(kv_cache.shape[0])
        block_size = int(kv_cache.shape[1])
        usage_ratio = getattr(attn_metadata, "kv_usage_ratio", None)
        # Fast-path bypass on low-pressure eager decode/verify steps: avoid GPU->CPU
        # `.tolist()` sync on block_table when occupancy is well below high_water_mark.
        # Only bypass when `seq_lens_cpu` is actually available (never bypass under
        # `has_spec_decode` where `seq_lens_cpu is None`, which would deadlock tracking!).
        if (
            usage_ratio is None
            and num_blocks >= 64
            and ctrl.num_demoted_pages == 0
            and (
                not attn_metadata.is_prefill
                or 2
                <= int(getattr(attn_metadata, "uniform_query_len", 0))
                <= _MAX_UNIFORM_VERIFY_QLEN
            )
        ):
            sl_cpu = getattr(attn_metadata, "seq_lens_cpu", None)
            if sl_cpu is not None and block_size > 0:
                est_pages = int(((sl_cpu + block_size - 1) // block_size).sum().item())
                if est_pages < int(num_blocks * ctrl.high_water_mark * 0.8):
                    return []
        cached_tb = getattr(attn_metadata, "_mkv_cached_track_batch", None)
        if cached_tb is None:
            sl_l = (
                self._exact_seq_lens_list(attn_metadata)
                if isinstance(attn_metadata, ManifoldMetadata)
                else attn_metadata.seq_lens.tolist()
            )
            B = min(int(attn_metadata.block_table.shape[0]), len(sl_l))
            bt_l = attn_metadata.block_table[:B].tolist() if B > 0 else []
            max_blk = 0
            for r in range(B):
                sl_r = int(sl_l[r])
                if sl_r <= 0:
                    continue
                n_p = min(len(bt_l[r]), (sl_r + block_size - 1) // block_size)
                for p in bt_l[r][:n_p]:
                    if p > max_blk:
                        max_blk = p
            cached_tb = (sl_l, bt_l, max_blk)
            with contextlib.suppress(Exception):
                attn_metadata._mkv_cached_track_batch = cached_tb  # type: ignore[attr-defined]
        sl_l, bt_l, max_blk = cached_tb
        raw_skeys = getattr(attn_metadata, "seq_keys", None)
        skeys_int = (
            [(_stable_seq_key_int(k) if k is not None else None) for k in raw_skeys]
            if raw_skeys is not None
            else None
        )
        raw_live_skeys = getattr(attn_metadata, "live_seq_keys", None)
        if raw_live_skeys is None:
            raw_live_skeys = raw_skeys
        live_skeys_int = (
            [_stable_seq_key_int(k) for k in raw_live_skeys if k is not None]
            if raw_live_skeys is not None
            else None
        )
        tb_kwargs: dict[str, Any] = {
            "block_size": block_size,
            "num_blocks": num_blocks,
            "is_prefill": bool(attn_metadata.is_prefill),
            "seq_keys": skeys_int,
            "sl_list": sl_l,
            "bt_list": bt_l,
            "max_blk": max_blk,
        }
        if skeys_int is not None or live_skeys_int is not None:
            tb_kwargs["prune_missing"] = True
            if live_skeys_int is not None:
                tb_kwargs["live_seq_keys"] = live_skeys_int
        ctrl.track_batch(
            attn_metadata.block_table,
            attn_metadata.seq_lens,
            **tb_kwargs,
        )
        return ctrl.check_and_demote(
            total_blocks=num_blocks,
            usage_ratio=getattr(attn_metadata, "kv_usage_ratio", None),
        )

    def demote_kv_pages(
        self,
        layer: Any,
        page_indices: list[int],
        target_tier: int = TIER_K4V2,
    ) -> list[int]:
        """In-place O(1) Manifold-Nested demotion hook returning freed Plane-1 block IDs."""
        ctrl = getattr(layer, "_mkv_nested_controller", None)
        if ctrl is None:
            return []
        return ctrl.demote_pages(page_indices, target_tier)

    def _ensure_sink_map(
        self, layer: Any, num_blocks: int, device: torch.device
    ) -> None:
        if self.sinks is not None or layer is None:
            return
        if not hasattr(layer, "_mkv_blk_to_sink_map"):
            layer._mkv_blk_to_sink_map = OrderedDict()
        elif not isinstance(layer._mkv_blk_to_sink_map, OrderedDict):
            layer._mkv_blk_to_sink_map = OrderedDict(layer._mkv_blk_to_sink_map)
        b2s = getattr(layer, "_mkv_blk_to_sink", None)
        cap_override = os.environ.get("VLLM_MANIFOLD_SINK_MAP_CAP", "").strip()
        env_cap = int(cap_override) if (cap_override.isdigit() and int(cap_override) > 0) else 0
        need_cap = max(int(num_blocks), env_cap, 16)
        if b2s is None or b2s.shape[0] < need_cap:
            if _is_graph_capturing(device):
                logger.warning(
                    "ManifoldKV cannot %s _mkv_blk_to_sink (cap=%d -> %d) during CUDA graph capture.",
                    "allocate" if b2s is None else "resize",
                    0 if b2s is None else int(b2s.shape[0]),
                    need_cap,
                )
                return
            if (
                b2s is not None
                and device.type in ("cuda", "xpu")
                and bool(getattr(layer, "_mkv_cg_locked", False))
            ):
                raise RuntimeError(
                    f"ManifoldKV cannot reallocate _mkv_blk_to_sink from {b2s.shape[0]} to "
                    f"{need_cap} while CUDA graphs are locked (would cause GPU UAF). "
                    "Call unlock_cudagraph_workspaces() on release_graphs()."
                )
            if b2s is not None and b2s.shape[0] > 16:
                logger.warning(
                    "ManifoldKV reallocating _mkv_blk_to_sink from %d to %d; "
                    "captured CUDA graphs may hold stale pointers if capture already ran.",
                    b2s.shape[0],
                    need_cap,
                )
            with torch.inference_mode(False), torch.no_grad():
                new_b2s = torch.full((need_cap,), -1, device=device, dtype=torch.int32)
                if b2s is not None:
                    new_b2s[: b2s.shape[0]].copy_(b2s)
            layer._mkv_blk_to_sink = new_b2s

    @staticmethod
    def _invalidate_sinks_for_meta_none_gpu(
        layer: Any,
        b2s_upd: torch.Tensor,
        sm_slice: torch.Tensor,
        block_size: int,
        in_cg_cap: bool,
    ) -> None:
        """Zero-host-sync pure-GPU invalidation setting `b2s[blk] = -1` for every
        valid slot touching exact sink offsets `0..NUM_EXACT_SINKS-1` when
        `do_kv_cache_update` runs with `meta=None`."""
        if block_size <= 0 or sm_slice.numel() == 0 or b2s_upd.numel() == 0:
            return
        sm64 = sm_slice.to(torch.int64)
        blks = torch.div(sm64, block_size, rounding_mode="floor")
        valid0 = (
            (sm64 >= 0)
            & ((sm64 % block_size) < NUM_EXACT_SINKS)
            & (blks >= 0)
            & (blks < b2s_upd.shape[0])
        )
        blk_safe = torch.where(valid0, blks, torch.zeros_like(blks))
        vals = torch.where(
            valid0,
            torch.full_like(blk_safe, -1, dtype=b2s_upd.dtype),
            torch.full_like(blk_safe, 0x7FFFFFFF, dtype=b2s_upd.dtype),
        )
        b2s_upd.scatter_reduce_(0, blk_safe, vals, reduce="amin", include_self=True)
        if layer is not None:
            layer._mkv_b2s_dirty = True
            if in_cg_cap:
                layer._mkv_b2s_cg_invalidated = True

    def _reconcile_sink_map(self, layer: Any) -> None:
        """Reconcile host `_mkv_blk_to_sink_map` after a zero-sync GPU `meta=None`
        invalidation so stale entries are evicted and slots returned to `_mkv_sink_free`."""
        if layer is None or not (
            getattr(layer, "_mkv_b2s_dirty", False)
            or getattr(layer, "_mkv_b2s_cg_invalidated", False)
        ):
            return
        b2s = getattr(layer, "_mkv_blk_to_sink", None)
        sink_map = getattr(layer, "_mkv_blk_to_sink_map", None)
        if b2s is None or not isinstance(sink_map, dict) or not sink_map:
            layer._mkv_b2s_dirty = False
            return
        if _is_graph_capturing(b2s.device):
            return
        keys = [k for k in list(sink_map.keys()) if 0 <= int(k) < int(b2s.shape[0])]
        if keys:
            idx_t = torch.tensor(keys, device=b2s.device, dtype=torch.int64)
            vals = b2s[idx_t].tolist()
            owner = getattr(layer, "_mkv_sink_owner", None)
            free_s = getattr(layer, "_mkv_sink_free", None)
            for blk, v in zip(keys, vals):
                if int(v) < 0:
                    old_slot = sink_map.pop(blk, -1)
                    if (
                        isinstance(owner, list)
                        and 0 <= old_slot < len(owner)
                        and owner[old_slot] == blk
                    ):
                        owner[old_slot] = -1
                        if isinstance(free_s, list) and old_slot not in free_s:
                            free_s.append(old_slot)
        layer._mkv_b2s_dirty = False

    def _evict_sink_block(self, layer: Any, phys_blk0: int) -> None:
        b2s = getattr(layer, "_mkv_blk_to_sink", None)
        sink_map: dict[int, int] | None = getattr(layer, "_mkv_blk_to_sink_map", None)
        if b2s is not None and 0 <= phys_blk0 < b2s.shape[0]:
            old_slot = sink_map.pop(phys_blk0, -1) if sink_map is not None else -1
            b2s[phys_blk0] = -1
            owner = getattr(layer, "_mkv_sink_owner", None)
            if isinstance(owner, list) and 0 <= old_slot < len(owner) and owner[old_slot] == phys_blk0:
                owner[old_slot] = -1
                free_s = getattr(layer, "_mkv_sink_free", None)
                if isinstance(free_s, list) and old_slot not in free_s:
                    free_s.append(old_slot)

    def _touch_active_sinks(self, layer: Any, active_blk0s: set[int] | None) -> None:
        if not active_blk0s or layer is None:
            return
        sink_map = getattr(layer, "_mkv_blk_to_sink_map", None)
        if isinstance(sink_map, OrderedDict):
            for b in active_blk0s:
                if b in sink_map:
                    sink_map.move_to_end(b)

    def _alloc_sink_slot(
        self,
        layer: Any,
        phys_blk0: int,
        protected: set[int] | None = None,
        *,
        pending_b2s: dict[int, int] | None = None,
    ) -> int:
        self._reconcile_sink_map(layer)
        b2s = layer._mkv_blk_to_sink
        if b2s is None or phys_blk0 < 0 or phys_blk0 >= b2s.shape[0]:
            return -1
        sink_map = layer._mkv_blk_to_sink_map
        if not isinstance(sink_map, OrderedDict):
            sink_map = OrderedDict(sink_map)
            layer._mkv_blk_to_sink_map = sink_map
        s_slot = sink_map.get(phys_blk0, -1)
        if s_slot >= 0:
            sink_map.move_to_end(phys_blk0)
            return s_slot
        n_sink_slots = int(getattr(layer, "_mkv_sink_slots", _MAX_SINK_SLOTS))
        owner = getattr(layer, "_mkv_sink_owner", None)
        if not isinstance(owner, list) or len(owner) != n_sink_slots:
            owner = [-1] * n_sink_slots
            layer._mkv_sink_owner = owner
        free_s = getattr(layer, "_mkv_sink_free", None)
        if not isinstance(free_s, list):
            used = set(sink_map.values())
            free_s = [i for i in range(n_sink_slots - 1, -1, -1) if i not in used]
            layer._mkv_sink_free = free_s
        if free_s:
            s_slot = free_s.pop()
        else:
            evict_blk: int | None = None
            for old_blk in sink_map:
                if protected is None or old_blk not in protected:
                    evict_blk = old_blk
                    break
            if evict_blk is None:
                return -1
            s_slot = sink_map.pop(evict_blk)
            if 0 <= evict_blk < b2s.shape[0]:
                if pending_b2s is not None:
                    pending_b2s[evict_blk] = -1
                else:
                    b2s[evict_blk] = -1
        owner[s_slot] = phys_blk0
        sink_map[phys_blk0] = s_slot
        if pending_b2s is not None:
            pending_b2s[phys_blk0] = s_slot
        else:
            b2s[phys_blk0] = s_slot
        layer._mkv_sink_cursor = (s_slot + 1) % max(1, n_sink_slots)
        return s_slot

    def _save_exact_sinks_batch(
        self,
        layer: Any,
        items: list[tuple[int, int, int, int]],
        key: torch.Tensor,
        value: torch.Tensor,
        num_blocks: int,
        *,
        dual_band_carrier: Any = None,
        pos_offset: int = 0,
        absorbed_rv: bool = False,
        protected: set[int] | None = None,
    ) -> None:
        if not items or self.sinks is not None or layer is None:
            return
        self._ensure_sink_map(layer, num_blocks, key.device)
        # Compute rotated sinks BEFORE mutating b2s / sink_map so an OOM during
        # cat/matmul NEVER commits b2s[blk0] pointing to an evicted tenant's sink!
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
        if _is_dual_band_active(dual_band_carrier):
            pos_s = torch.cat(
                [
                    torch.arange(
                        dst_start + int(pos_offset),
                        dst_start + ns + int(pos_offset),
                        device=key.device,
                        dtype=torch.int64,
                    )
                    for _, dst_start, ns, _ in items
                ],
                dim=0,
            )
            k_cat = _strip_dual_band_keys(k_cat, pos_s, dual_band_carrier)
        sink_dt = layer._mkv_sink_k.dtype
        k_f = torch.nan_to_num(
            torch.matmul(k_cat.float(), layer._mkv_R_k),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        v_f = torch.nan_to_num(
            v_cat.float()
            if absorbed_rv
            else torch.matmul(v_cat.float(), layer._tq_PiT),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        if sink_dt == torch.float16:
            k_f = k_f.clamp(-65504.0, 65504.0)
            v_f = v_f.clamp(-65504.0, 65504.0)
        k_rot = k_f.to(sink_dt)
        v_rot = v_f.to(sink_dt)
        prot = set(protected) if protected is not None else set()
        for _, _, _, blk0 in items:
            if blk0 >= 0:
                prot.add(blk0)
        self._touch_active_sinks(layer, prot)
        pending_b2s: dict[int, int] = {}
        slots = [
            self._alloc_sink_slot(layer, blk0, protected=prot, pending_b2s=pending_b2s)
            for _, _, _, blk0 in items
        ]
        if pending_b2s and layer._mkv_blk_to_sink is not None:
            b2s = layer._mkv_blk_to_sink
            idx_t = torch.tensor(list(pending_b2s.keys()), device=b2s.device, dtype=torch.int64)
            val_t = torch.tensor(list(pending_b2s.values()), device=b2s.device, dtype=torch.int32)
            b2s.index_copy_(0, idx_t, val_t)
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

    def _is_anchor_page_16_cache(
        self, kv_cache: torch.Tensor, *, block_dim: int
    ) -> bool:
        """Strictly gate P=16 Anchor-Page mode on physical KV slot width so a
        non-anchor inline-DC block (e.g. block_size=48 split to kernel_block_size=16)
        never enters Anchor-Page kernels."""
        return (
            kv_cache.ndim >= 4
            and int(kv_cache.shape[block_dim]) == _ANCHOR_PAGE_SIZE
            and int(kv_cache.shape[3])
            == int(
                anchor_page_slot_size(
                    self.head_size, self.preset, page_size=_ANCHOR_PAGE_SIZE
                )
            )
        )

    @_compiler_disable
    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        """Store compressed K/V into paged cache, skipping redundant decode writes
        when the BlockPool-backed 64-token exact BF16 tail ring is active.

        No-op for KV-sharing layers (`key is None`, `value is None`, or
        `kv_sharing_target_layer_name is not None`), whose target layer already
        populated the shared `kv_cache` and sidecars.
        """
        if (key is None) != (value is None) and self._kv_sharing_target_name(layer) is None:
            raise ValueError(
                "ManifoldKV do_kv_cache_update requires both key and value to be tensors or both None."
            )
        if self._is_kv_sharing_layer(layer, key, value, check_kv_none=True):
            return
        if not isinstance(kv_cache, torch.Tensor) or kv_cache.ndim != 4 or kv_cache.dtype != torch.uint8:
            raise ValueError(
                f"ManifoldKV do_kv_cache_update requires 4D uint8 kv_cache on layer "
                f"{getattr(layer, 'layer_name', None)!r}, got shape={getattr(kv_cache, 'shape', None)} "
                f"dtype={getattr(kv_cache, 'dtype', None)}."
            )
        if layer is not None:
            layer._mkv_prefill_rot = None
        N = min(int(slot_mapping.shape[0]), int(key.shape[0]), int(value.shape[0]))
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
                ub_idx = 0
                try:
                    from vllm.v1.worker.ubatching import dbo_current_ubatch_id

                    ub_idx = int(dbo_current_ubatch_id())
                except Exception:
                    ub_idx = 0
                if ub_idx < 0 or ub_idx >= len(raw_meta):
                    ub_idx = 0
                ub_meta = raw_meta[ub_idx]
                cand = (
                    ub_meta.get(lname)
                    if (isinstance(ub_meta, dict) and lname is not None)
                    else (
                        next(iter(ub_meta.values()), None)
                        if isinstance(ub_meta, dict)
                        else ub_meta
                    )
                )
            else:
                cand = raw_meta
            if isinstance(cand, ManifoldMetadata):
                meta = cand
        except AssertionError:
            meta = None
        except Exception as exc:  # noqa: BLE001
            if not getattr(self, "_mkv_fwd_ctx_warned", False):
                self._mkv_fwd_ctx_warned = True
                logger.warning(
                    "GigaKV: do_kv_cache_update failed to read get_forward_context() (%s); "
                    "falling back to meta=None.",
                    exc,
                )
            meta = None

        tail_sub_blk = int(getattr(meta, "tail_sub_blk", _TAIL_SUB_BLK)) if meta is not None else _TAIL_SUB_BLK
        tail_ring_pages = int(getattr(meta, "tail_ring_pages", 1)) if meta is not None else 1
        use_anchor16 = self._is_anchor_page_16_cache(kv_cache, block_dim=2) and (
            meta is None or bool(getattr(meta, "use_anchor_page_16", True))
        )
        self._ensure_on_device(
            layer,
            device,
            tail_slots=meta.tail_slots if meta is not None else 0,
            num_blocks=kv_cache.shape[0],
            use_local_tail=bool(getattr(meta, "use_local_tail", False)),
            local_tail_cap=int(getattr(meta, "local_tail_cap", 0)),
            tail_sub_blk=tail_sub_blk,
            tail_ring_pages=tail_ring_pages,
            use_anchor_page_16=use_anchor16,
            active_dtype=key.dtype,
            kv_cache_ref=kv_cache,
        )

        block_size = kv_cache.shape[2]
        anchor_dc_slab_chk = getattr(layer, "_mkv_anchor_dc_slab", None)
        is_anchor_cache_pre = (anchor_dc_slab_chk is not None) and use_anchor16
        in_cg_cap = _is_graph_capturing(device)
        ctrl_pre = getattr(layer, "_mkv_nested_controller", None)
        # Write-through decode tokens to kv_cache when use_local_tail=True so LRU eviction
        # of a paused request's local tail slot can never lose decode tokens. When dedicated
        # BlockPool tail blocks own the uncommitted tail (`use_bp_tail=True`), persist pure
        # decode tokens right here so `forward_includes_kv_cache_update=False` holds even if
        # `forward()` is invoked with `key=None, value=None`!
        d = 0
        if (
            not is_anchor_cache_pre
            and meta is not None
            and device.type in ("cuda", "xpu")
            and _HAVE_MANIFOLD_TRITON
            and _is_tail_block_size_compatible(int(block_size), tail_sub_blk)
            and meta.tail_blk_table is not None
            and not getattr(meta, "use_local_tail", False)
        ):
            if not meta.is_prefill:
                n_bp = min(
                    N,
                    int(meta.seq_lens.shape[0]),
                    int(meta.block_table.shape[0]),
                    int(meta.tail_blk_table.shape[0]),
                )
                if n_bp > 0:
                    if ctrl_pre is not None and not in_cg_cap:
                        self._evict_nested_on_slot_zero(layer, ctrl_pre, slot_mapping[:n_bp], block_size, meta=meta)
                    k_bp = key[:n_bp].reshape(n_bp, self.num_kv_heads, self.head_size)
                    v_bp = value[:n_bp].reshape(n_bp, self.num_kv_heads, self.head_size)
                    if k_bp.stride(-1) != 1:
                        k_bp = k_bp.contiguous()
                    if v_bp.stride(-1) != 1:
                        v_bp = v_bp.contiguous()
                    kv_bp = kv_cache.transpose(1, 2)
                    R_bp = layer._tq_PiT
                    R_k_bp = getattr(layer, "_mkv_R_k", R_bp)
                    pos_off_bp = int(getattr(meta, "pos_offset", 0))
                    carrier_bp = self._resolve_dual_band_carrier(
                        layer,
                        meta=meta,
                        require_meta_contiguous=True,
                    )
                    if carrier_bp is not None:
                        layer._mkv_stored_stripped = True
                    else:
                        layer._mkv_stored_unstripped = True
                    manifold_tail_update_and_flush(
                        key=k_bp,
                        value=v_bp,
                        kv_cache=kv_bp,
                        block_table=meta.block_table[:n_bp],
                        seq_lens=meta.seq_lens[:n_bp],
                        R_v=R_bp,
                        R_k=R_k_bp,
                        preset=self.preset,
                        tail_blk_table=meta.tail_blk_table[:n_bp],
                        blk_to_sink=getattr(layer, "_mkv_blk_to_sink", None) if self.sinks is None else None,
                        sink_k=getattr(layer, "_mkv_sink_k", None) if self.sinks is None else None,
                        sink_v=getattr(layer, "_mkv_sink_v", None) if self.sinks is None else None,
                        tail_kv_buf=None,
                        tail_sub_blk=tail_sub_blk,
                        dual_band_carrier=carrier_bp,
                        pos_offset=pos_off_bp,
                        absorbed_rv=is_absorbed_rv_enabled(layer),
                        slot_mapping=slot_mapping[:n_bp],
                        skip_sinks_blk0=(self.sinks is None),
                    )
                    done_bp = getattr(meta, "_mkv_bp_tail_done_layers", None)
                    if not isinstance(done_bp, set):
                        done_bp = set()
                        with contextlib.suppress(Exception):
                            meta._mkv_bp_tail_done_layers = done_bp  # type: ignore[attr-defined]
                    done_bp.add(id(layer))
                return
            d = int(meta.num_decode_tokens)
            n_dec_bp = min(
                int(meta.num_decodes),
                d,
                int(meta.seq_lens.shape[0]),
                int(meta.block_table.shape[0]),
                int(meta.tail_blk_table.shape[0]),
                N,
            )
            if d > 0 and ctrl_pre is not None and not in_cg_cap:
                self._evict_nested_on_slot_zero(layer, ctrl_pre, slot_mapping[: min(d, N)], block_size, meta=meta)
            if n_dec_bp > 0:
                k_bp = key[:n_dec_bp].reshape(n_dec_bp, self.num_kv_heads, self.head_size)
                v_bp = value[:n_dec_bp].reshape(n_dec_bp, self.num_kv_heads, self.head_size)
                if k_bp.stride(-1) != 1:
                    k_bp = k_bp.contiguous()
                if v_bp.stride(-1) != 1:
                    v_bp = v_bp.contiguous()
                kv_bp = kv_cache.transpose(1, 2)
                R_bp = layer._tq_PiT
                R_k_bp = getattr(layer, "_mkv_R_k", R_bp)
                pos_off_bp = int(getattr(meta, "pos_offset", 0))
                carrier_bp = self._resolve_dual_band_carrier(
                    layer,
                    meta=meta,
                    require_meta_contiguous=True,
                )
                if carrier_bp is not None:
                    layer._mkv_stored_stripped = True
                else:
                    layer._mkv_stored_unstripped = True
                manifold_tail_update_and_flush(
                    key=k_bp,
                    value=v_bp,
                    kv_cache=kv_bp,
                    block_table=meta.block_table[:n_dec_bp],
                    seq_lens=meta.seq_lens[:n_dec_bp],
                    R_v=R_bp,
                    R_k=R_k_bp,
                    preset=self.preset,
                    tail_blk_table=meta.tail_blk_table[:n_dec_bp],
                    blk_to_sink=getattr(layer, "_mkv_blk_to_sink", None) if self.sinks is None else None,
                    sink_k=getattr(layer, "_mkv_sink_k", None) if self.sinks is None else None,
                    sink_v=getattr(layer, "_mkv_sink_v", None) if self.sinks is None else None,
                    tail_kv_buf=None,
                    tail_sub_blk=tail_sub_blk,
                    dual_band_carrier=carrier_bp,
                    pos_offset=pos_off_bp,
                    absorbed_rv=is_absorbed_rv_enabled(layer),
                    slot_mapping=slot_mapping[:n_dec_bp],
                    skip_sinks_blk0=(self.sinks is None),
                )
                done_bp = getattr(meta, "_mkv_bp_tail_done_layers", None)
                if not isinstance(done_bp, set):
                    done_bp = set()
                    with contextlib.suppress(Exception):
                        meta._mkv_bp_tail_done_layers = done_bp  # type: ignore[attr-defined]
                done_bp.add(id(layer))
            if d > 0 and d >= N:
                return

        k = key[d:N].reshape(N - d, self.num_kv_heads, self.head_size)
        v = value[d:N].reshape(N - d, self.num_kv_heads, self.head_size)
        if k.stride(-1) != 1:
            k = k.contiguous()
        if v.stride(-1) != 1:
            v = v.contiguous()
        sm_slice = slot_mapping[d:N]
        kv_cache = kv_cache.transpose(1, 2)

        u_qlen_upd = int(getattr(meta, "uniform_query_len", 0)) if meta is not None else 0
        sub_blk_upd = dc_subblock_size(block_size)
        max_u_qlen_b64 = min(_MAX_UNIFORM_VERIFY_QLEN, max(1, sub_blk_upd - 1))
        b64_uniform_verify = (
            meta is not None
            and not is_anchor_cache_pre
            and meta.is_prefill
            and meta.num_decodes == 0
            and 2 <= u_qlen_upd <= max_u_qlen_b64
            and u_qlen_upd < sub_blk_upd
            and (in_cg_cap or meta.max_query_len < meta.max_seq_len)
            and k.shape[0] >= u_qlen_upd
            and meta.seq_lens.shape[0] > 0
            and meta.block_table.shape[0] > 0
            and (
                k.shape[0]
                == min(
                    int(meta.seq_lens.shape[0]),
                    int(meta.block_table.shape[0]),
                    int(k.shape[0]) // u_qlen_upd,
                )
                * u_qlen_upd
                or meta.num_actual_tokens
                == min(
                    int(meta.seq_lens.shape[0]),
                    int(meta.block_table.shape[0]),
                    int(k.shape[0]) // u_qlen_upd,
                )
                * u_qlen_upd
                or in_cg_cap
            )
        )

        subblock_plan = None
        is_mixed_split_pre = (
            not is_anchor_cache_pre
            and meta is not None
            and meta.is_prefill
            and not b64_uniform_verify
            and not in_cg_cap
            and d == 0
            and int(meta.num_decodes) > 0
            and int(meta.num_decode_tokens) == int(meta.num_decodes)
            and int(meta.num_decode_tokens) < (N - d)
            and int(meta.seq_lens.shape[0]) >= int(meta.num_decodes)
            and int(meta.block_table.shape[0]) >= int(meta.num_decodes)
        )
        if is_mixed_split_pre and meta is not None and meta.query_start_loc_cpu is not None:
            nd_chk = int(meta.num_decodes)
            if meta.query_start_loc_cpu.shape[0] < nd_chk + 1 or not bool(
                (
                    meta.query_start_loc_cpu[1 : nd_chk + 1]
                    - meta.query_start_loc_cpu[:nd_chk]
                    == 1
                ).all()
            ):
                is_mixed_split_pre = False
        if meta is not None and not is_anchor_cache_pre and meta.is_prefill and not b64_uniform_verify and not in_cg_cap:
            sub_blk = dc_subblock_size(block_size)
            sb_off = int(meta.num_decode_tokens) if is_mixed_split_pre else 0
            sm_plan_src = sm_slice[sb_off:] if sb_off > 0 else sm_slice
            n_eff = int(sm_plan_src.shape[0])
            sb_plan_key = (
                d + sb_off,
                n_eff,
                int(block_size),
                int(sub_blk),
                int(sm_plan_src.data_ptr()),
                int(kv_cache.shape[0]),
            )
            cached_sb = getattr(meta, "_mkv_subblock_plan", None)
            if (
                isinstance(cached_sb, tuple)
                and len(cached_sb) == 2
                and cached_sb[0] == sb_plan_key
            ):
                subblock_plan = cached_sb[1]
            else:
                if sub_blk <= n_eff and (sub_blk & (sub_blk - 1)) == 0:
                    subblock_plan = find_contiguous_full_subblocks(sm_plan_src, sub_blk)
                else:
                    subblock_plan = (None, None, None, True)
                with contextlib.suppress(Exception):
                    meta._mkv_subblock_plan = (sb_plan_key, subblock_plan)  # type: ignore[attr-defined]

        need_rot = (
            meta is not None
            and meta.is_prefill
            and meta.max_query_len < meta.max_seq_len
            and not (
                2
                <= u_qlen_upd
                <= (_ANCHOR_PAGE_SIZE if is_anchor_cache_pre else max_u_qlen_b64)
            )
            and not in_cg_cap
        )
        need_positions = (
            is_dual_band_dc_enabled()
            or getattr(layer, "_mkv_dual_band_explicit", False)
            or (
                getattr(layer, "_mkv_nested_controller", None) is not None
                and not in_cg_cap
                and self._should_eager_stage_nested(
                    getattr(layer, "_mkv_nested_controller", None),
                    kv_cache.shape[0],
                    meta,
                    device,
                )
            )
        )
        # Always derive exact contiguous logical slot positions `(cached + q_off + pos_off)`
        # so Dual-Band subtraction angle matches `_save_exact_sinks_batch`, `_update_prefill_tail`,
        # and every attention reader's add-back angle identically — even when `_mkv_stored_stripped`
        # keeps `carrier` active across a mixed contiguous / non-contiguous multi-tenant batch!
        positions = (
            self._derive_batch_positions(meta, N, d, device, force_logical=True)
            if need_positions
            else None
        )
        sub_blk_eff = _ANCHOR_PAGE_SIZE if use_anchor16 else dc_subblock_size(block_size)
        carrier = self._resolve_dual_band_carrier(
            layer,
            key=k,
            positions=positions,
            sub_blk=sub_blk_eff,
            meta=meta,
            require_meta_contiguous=True,
        )
        if (
            carrier is not None
            and positions is None
            and k.shape[0] > 0
            and not in_cg_cap
        ):
            raise RuntimeError(
                "ManifoldKV Dual-Band DC is active on this layer (_mkv_stored_stripped=True), "
                "so do_kv_cache_update() with attn_metadata=None (positions=None) cannot strip "
                "incoming keys safely without double-counting R_t * c_fast on attention reads. "
                "Run inside a live ForwardContext / ManifoldMetadata or call "
                "reset_sidecars_for_cache_reset() first."
            )
        if layer is not None and k.shape[0] > 0:
            if carrier is None:
                layer._mkv_stored_unstripped = True
                if meta is None and not in_cg_cap:
                    layer._mkv_dual_band_tainted = True
            else:
                layer._mkv_stored_stripped = True
        absorbed_rv = is_absorbed_rv_enabled(layer)
        is_swa_upd = self.sliding_window is not None and self.sliding_window > 0
        anchor_dc_slab = getattr(layer, "_mkv_anchor_dc_slab", None)
        ctrl = getattr(layer, "_mkv_nested_controller", None)
        want_nested_stage = self._should_eager_stage_nested(
            ctrl, kv_cache.shape[0], meta, device
        )
        if ctrl is not None and not in_cg_cap and not want_nested_stage:
            self._evict_nested_on_slot_zero(layer, ctrl, sm_slice, block_size, meta=meta)
        pos_off = int(getattr(meta, "pos_offset", 0)) if meta is not None else 0
        sink_k_upd = getattr(layer, "_mkv_sink_k", None) if self.sinks is None else None
        sink_v_upd = getattr(layer, "_mkv_sink_v", None) if self.sinks is None else None
        b2s_upd = getattr(layer, "_mkv_blk_to_sink", None) if self.sinks is None else None
        have_sinks_upd = (
            self.sinks is None
            and sink_k_upd is not None
            and sink_v_upd is not None
            and b2s_upd is not None
        )
        # Fulfill `forward_includes_kv_cache_update = False` for exact BF16 sinks 0..3:
        # persist Block-0 exact sinks right here during prefill so split-write callers
        # (`do_kv_cache_update(k, v)` -> `forward(q, None, None)`) never miss exact sinks!
        # Skip on pure-GPU uniform-verify paths (`b64_uniform_verify` and P=16 batch verify)
        # which stay 100% zero-sync and update existing sinks inline on GPU.
        is_p16_uniform_verify_upd = (
            is_anchor_cache_pre
            and meta is not None
            and meta.is_prefill
            and 2 <= u_qlen_upd <= _ANCHOR_PAGE_SIZE
            and (in_cg_cap or meta.max_query_len < meta.max_seq_len)
            and (
                in_cg_cap
                or u_qlen_upd < _ANCHOR_PAGE_SIZE
                or getattr(meta, "has_spec_decode", False)
            )
            and k.shape[0] >= u_qlen_upd
            and meta.num_decodes == 0
            and (
                in_cg_cap
                or k.shape[0] == meta.seq_lens.shape[0] * u_qlen_upd
                or meta.num_actual_tokens == meta.seq_lens.shape[0] * u_qlen_upd
                or k.shape[0] == meta.block_table.shape[0] * u_qlen_upd
            )
        )
        if (
            have_sinks_upd
            and meta is not None
            and meta.is_prefill
            and not in_cg_cap
            and not b64_uniform_verify
            and not is_p16_uniform_verify_upd
            and meta.block_table.shape[1] > 0
            and not (2 <= u_qlen_upd <= (_ANCHOR_PAGE_SIZE if is_anchor_cache_pre else max_u_qlen_b64) and bool(getattr(meta, "_mkv_all_past_sinks", False)))
        ):
            sk_plan_key = (
                d,
                int(k.shape[0]),
                is_swa_upd,
                int(sm_slice.data_ptr()),
                int(meta.block_table.data_ptr()),
            )
            sk_plan = getattr(meta, "_mkv_sink_upd_plan", None)
            if not (isinstance(sk_plan, tuple) and len(sk_plan) == 5 and sk_plan[0] == sk_plan_key):
                qsl_sk = (
                    meta.query_start_loc_cpu.tolist()
                    if meta.query_start_loc_cpu is not None
                    else meta.query_start_loc.tolist()
                )
                sl_sk = self._exact_seq_lens_list(meta)
                nr_sk = min(len(qsl_sk) - 1, len(sl_sk), int(meta.block_table.shape[0]))
                start_r_sk = int(meta.num_decodes) if d > 0 else 0
                cand_sk: list[tuple[int, int, int, int]] = []
                for r_sk in range(start_r_sk, nr_sk):
                    rs_sk = int(qsl_sk[r_sk]) - d
                    re_sk = int(qsl_sk[r_sk + 1]) - d
                    ql_sk = re_sk - rs_sk
                    if ql_sk <= 0 or rs_sk < 0 or re_sk > k.shape[0]:
                        continue
                    kvl_sk = int(sl_sk[r_sk])
                    cch_sk = kvl_sk - ql_sk
                    if 0 <= cch_sk < NUM_EXACT_SINKS:
                        ns_sk = min(NUM_EXACT_SINKS, kvl_sk) - cch_sk
                        if ns_sk > 0:
                            cand_sk.append((r_sk, rs_sk, cch_sk, ns_sk))
                if cand_sk:
                    bt0_sk = meta.block_table[:nr_sk, 0].tolist()
                    prot_sk = {
                        int(b) for b in bt0_sk if (int(b) > 0 if is_swa_upd else int(b) >= 0)
                    }
                    idx_sk_t = torch.tensor(
                        [c[1] for c in cand_sk], device=sm_slice.device, dtype=torch.int64
                    )
                    sm_ok_sk = (sm_slice[idx_sk_t] >= 0).tolist()
                    if nr_sk == min(int(meta.seq_lens.shape[0]), int(meta.block_table.shape[0])):
                        with contextlib.suppress(Exception):
                            meta._mkv_all_blk0_set = prot_sk  # type: ignore[attr-defined]
                else:
                    bt0_sk = []
                    prot_sk = set()
                    sm_ok_sk = []
                sk_plan = (sk_plan_key, cand_sk, bt0_sk, prot_sk, sm_ok_sk)
                with contextlib.suppress(Exception):
                    meta._mkv_sink_upd_plan = sk_plan  # type: ignore[attr-defined]
            _, cand_sk, bt0_sk, prot_sk, sm_ok_sk = sk_plan
            if cand_sk:
                self._reconcile_sink_map(layer)
                self._touch_active_sinks(layer, prot_sk)
                smap_sk = getattr(layer, "_mkv_blk_to_sink_map", None)
                items_sk: list[tuple[int, int, int, int]] = []
                for ci_sk, (r_sk, rs_sk, cch_sk, ns_sk) in enumerate(cand_sk):
                    if not sm_ok_sk[ci_sk]:
                        continue
                    b0_sk = int(bt0_sk[r_sk])
                    if cch_sk == 0 or (isinstance(smap_sk, dict) and b0_sk in smap_sk):
                        items_sk.append((rs_sk, cch_sk, ns_sk, b0_sk))
                if items_sk:
                    self._save_exact_sinks_batch(
                        layer,
                        items_sk,
                        k,
                        v,
                        kv_cache.shape[0],
                        dual_band_carrier=carrier,
                        pos_offset=pos_off,
                        absorbed_rv=absorbed_rv,
                        protected=prot_sk,
                    )
            saved_sk = getattr(meta, "_mkv_sinks_saved_layers", None)
            if not isinstance(saved_sk, set):
                saved_sk = set()
                with contextlib.suppress(Exception):
                    meta._mkv_sinks_saved_layers = saved_sk  # type: ignore[attr-defined]
            saved_sk.add(id(layer))
        is_anchor_cache = (anchor_dc_slab is not None) and use_anchor16
        if is_anchor_cache and anchor_dc_slab is not None:
            P = _ANCHOR_PAGE_SIZE
            mp = self._anchor_macro_period
            k_rot_parts: list[torch.Tensor] = []
            v_rot_parts: list[torch.Tensor] = []
            use_batch_verify = (
                meta is not None
                and meta.is_prefill
                and 2 <= u_qlen_upd <= P
                and (in_cg_cap or meta.max_query_len < meta.max_seq_len)
                and (in_cg_cap or u_qlen_upd < P or getattr(meta, "has_spec_decode", False))
                and k.shape[0] >= u_qlen_upd
                and meta.num_decodes == 0
                and (
                    in_cg_cap
                    or k.shape[0] == meta.seq_lens.shape[0] * u_qlen_upd
                    or meta.num_actual_tokens == meta.seq_lens.shape[0] * u_qlen_upd
                    or k.shape[0] == meta.block_table.shape[0] * u_qlen_upd
                )
            )
            if use_batch_verify:
                # Single-launch pure-GPU fused P=16 Anchor-Page verify store (2 <= q_len <= 16,
                # e.g. UniSpec q_len=5): ZERO host syncs, 100% CUDA-graph capture & replay safe!
                assert meta is not None
                B_v = min(
                    meta.seq_lens.shape[0],
                    meta.block_table.shape[0],
                    k.shape[0] // u_qlen_upd,
                )
                n_act_v = B_v * u_qlen_upd
                pos_1d: torch.Tensor | None = None
                pos_2d: torch.Tensor | None = None
                if _is_dual_band_active(carrier) or want_nested_stage:
                    sl_g = meta.seq_lens[:B_v].to(torch.int64)
                    q_offs = torch.arange(u_qlen_upd, device=device, dtype=torch.int64)
                    pos_2d = (sl_g[:, None] - u_qlen_upd + q_offs[None, :]).clamp_min(0)
                    pos_1d = pos_2d.reshape(n_act_v) + pos_off
                kr_b, vr_b = manifold_anchor_page_store_batch(
                    k[:n_act_v],
                    v[:n_act_v],
                    kv_cache,
                    sm_slice[:n_act_v],
                    None,
                    layer._tq_PiT,
                    self.preset,
                    anchor_dc_slab,
                    R_k_mat=getattr(layer, "_mkv_R_k", layer._tq_PiT),
                    dual_band_carrier=carrier,
                    positions=pos_1d,
                    absorbed_rv=absorbed_rv,
                    block_table=meta.block_table[:B_v],
                    seq_lens=meta.seq_lens[:B_v],
                    q_len=u_qlen_upd,
                    macro_period=mp,
                    skip_sinks_blk0=(self.sinks is None),
                    blk_to_sink=(b2s_upd if have_sinks_upd else None),
                    sink_k=(sink_k_upd if have_sinks_upd else None),
                    sink_v=(sink_v_upd if have_sinks_upd else None),
                    is_swa=is_swa_upd,
                )
                if want_nested_stage and ctrl is not None:
                    assert pos_2d is not None
                    # Cache slot decomposition once per step on meta across all layers
                    sm_cached = getattr(meta, "_mkv_v_sm_list", None)
                    if sm_cached is None:
                        bt0_v = (
                            meta.block_table[:B_v, 0].tolist()
                            if meta.block_table.shape[1] > 0
                            else [-1] * B_v
                        )
                        sm_cached = (
                            sm_slice[:n_act_v].tolist(),
                            pos_2d.reshape(n_act_v).tolist(),
                            bt0_v,
                        )
                        with contextlib.suppress(Exception):
                            meta._mkv_v_sm_list = sm_cached  # type: ignore[attr-defined]
                    sm_l, rel_pos_l, bt0_v = sm_cached
                    by_p_v: dict[int, tuple[list[int], list[int], list[bool], int | None]] = {}
                    for gi, (s_i, rp_i) in enumerate(zip(sm_l, rel_pos_l)):
                        if s_i < 0:
                            continue
                        pi_v = s_i // P
                        oi_v = s_i % P
                        r_v = gi // u_qlen_upd
                        own_v = (
                            int(bt0_v[r_v])
                            if (
                                r_v < len(bt0_v)
                                and (bt0_v[r_v] > 0 if is_swa_upd else bt0_v[r_v] >= 0)
                            )
                            else None
                        )
                        ent = by_p_v.get(pi_v)
                        if ent is None:
                            ent = ([], [], [], own_v)
                            by_p_v[pi_v] = ent
                        ent[0].append(gi)
                        ent[1].append(oi_v)
                        ent[2].append(self.sinks is None and rp_i < NUM_EXACT_SINKS)
                    for pi_v, (g_idxs, o_list, sf_list, own_v) in by_p_v.items():
                        gt = torch.tensor(g_idxs, device=device, dtype=torch.int64)
                        ot = torch.tensor(o_list, device=device, dtype=torch.int64)
                        sf_t = torch.tensor(sf_list, device=device, dtype=torch.bool) if any(sf_list) else None
                        self._stage_nested_rotated_tokens(
                            layer,
                            ctrl,
                            pi_v,
                            ot,
                            kr_b[gt],
                            vr_b[gt],
                            block_size=P,
                            num_blocks=kv_cache.shape[0],
                            sink_flags=sf_t,
                            off_list=o_list,
                            owner_blk0=own_v,
                        )
            elif meta is not None and meta.is_prefill and not in_cg_cap:
                # Fused batched GPU P=16 Causal Anchor-Page prefill store:
                # Builds & caches the anchor-page plan ONCE per step on `meta` across all layers,
                # then runs 1 batched rotate GEMM + vectorized anchor-mean/carry + 1 fused Triton kernel!
                skip_sinks_blk0_p = self.sinks is None
                has_spec_p16 = bool(getattr(meta, "has_spec_decode", False))
                sw_p16 = int(self.sliding_window) if (self.sliding_window is not None and self.sliding_window > 0) else 0
                plan = getattr(meta, "_mkv_p16_prefill_plan", None)
                if plan is None or plan[0] != (d, int(k.shape[0]), mp, skip_sinks_blk0_p, has_spec_p16, sw_p16):
                    qsl = (
                        meta.query_start_loc_cpu.tolist()
                        if meta.query_start_loc_cpu is not None
                        else meta.query_start_loc.tolist()
                    )
                    sl = self._exact_seq_lens_list(meta)
                    start_req = int(meta.num_decodes) if d > 0 else 0
                    end_req = min(len(qsl) - 1, len(sl), int(meta.block_table.shape[0]))
                    max_blk_col = 0
                    req_spans: list[tuple[int, int, int, int]] = []
                    for r in range(start_req, end_req):
                        rs = int(qsl[r]) - d
                        re_ = int(qsl[r + 1]) - d
                        if re_ <= rs or rs < 0 or re_ > k.shape[0]:
                            continue
                        q_len_r = re_ - rs
                        start_pos_r = max(0, int(sl[r]) - q_len_r)
                        end_pos_r = start_pos_r + q_len_r
                        last_col = (end_pos_r - 1) // P
                        if last_col > max_blk_col:
                            max_blk_col = last_col
                        req_spans.append((r, rs, re_, start_pos_r))
                    max_bt_c = int(meta.block_table.shape[1])
                    take_cols = min(max_bt_c, max_blk_col + 1) if max_bt_c > 0 else 0
                    bt_cpu = (
                        meta.block_table[start_req:end_req, :take_cols].cpu().tolist()
                        if (req_spans and take_cols > 0)
                        else []
                    )
                    n_tok_p = int(k.shape[0])
                    sm_cpu = sm_slice.cpu().tolist() if req_spans else []
                    phys_ancs_l = [-1] * n_tok_p
                    fa_starts_l: list[int] = []
                    fa_phys_l: list[int] = []
                    fa_skip4_l: list[bool] = []
                    pa_starts_l: list[int] = []
                    pa_lens_l: list[int] = []
                    pa_phys_l: list[int] = []
                    pa_skip4_l: list[bool] = []
                    copy_src_l: list[int] = []
                    copy_dst_l: list[int] = []
                    copy_root: dict[int, int] = {}
                    seen_anc_init: set[int] = set()
                    partial_anc_zero_l: list[int] = []
                    comp_anc_l: list[int] = []
                    comp_anc_skip4_l: list[bool] = []
                    seen_comp_anc: set[int] = set()
                    num_adc_max = int(anchor_dc_slab.shape[0])
                    for r, rs, re_, start_pos_r in req_spans:
                        bt_r_l = bt_cpu[r - start_req]
                        bt_len = len(bt_r_l)
                        q_len_r = re_ - rs
                        cur_p = 0
                        while cur_p < q_len_r:
                            abs_pos = start_pos_r + cur_p
                            blk_idx = abs_pos // P
                            off_in_p = abs_pos - blk_idx * P
                            take = min(q_len_r - cur_p, P - off_in_p)
                            if blk_idx >= bt_len:
                                break
                            anc_idx = (blk_idx // mp) * mp
                            phys_anc = int(bt_r_l[anc_idx]) if anc_idx < bt_len else -1
                            t0_i = rs + cur_p
                            is_anc_blk = (blk_idx % mp) == 0
                            if is_anc_blk:
                                if 0 <= phys_anc < num_adc_max:
                                    valid_js = [
                                        j for j in range(take) if sm_cpu[t0_i + j] >= 0
                                    ]
                                    if valid_js:
                                        all_slots_ok = len(valid_js) == take
                                        skip4 = (blk_idx == 0) and skip_sinks_blk0_p
                                        non_sink_take = (
                                            max(0, take - NUM_EXACT_SINKS)
                                            if skip4
                                            else take
                                        )
                                        if off_in_p == 0 and take == P and all_slots_ok:
                                            if phys_anc not in seen_anc_init:
                                                seen_anc_init.add(phys_anc)
                                                fa_starts_l.append(t0_i)
                                                fa_phys_l.append(phys_anc)
                                                fa_skip4_l.append(skip4)
                                            for j in valid_js:
                                                phys_ancs_l[t0_i + j] = phys_anc
                                        elif (
                                            off_in_p == 0
                                            and all_slots_ok
                                            and non_sink_take >= (8 if blk_idx > 0 else 4)
                                            and not (has_spec_p16 and blk_idx > 0 and take < P)
                                        ):
                                            if phys_anc not in seen_anc_init:
                                                seen_anc_init.add(phys_anc)
                                                pa_starts_l.append(t0_i)
                                                pa_lens_l.append(take)
                                                pa_phys_l.append(phys_anc)
                                                pa_skip4_l.append(skip4)
                                            for j in valid_js:
                                                phys_ancs_l[t0_i + j] = phys_anc
                                        elif off_in_p == 0:
                                            prev_anc_lp_i = blk_idx - mp
                                            prev_anc_phys = (
                                                int(bt_r_l[prev_anc_lp_i])
                                                if (
                                                    blk_idx >= mp
                                                    and prev_anc_lp_i < bt_len
                                                )
                                                else -1
                                            )
                                            is_swa_null_prev = (
                                                prev_anc_phys == 0
                                                and bt_len > 0
                                                and int(bt_r_l[0]) == 0
                                                and (
                                                    prev_anc_lp_i > 0
                                                    or (sw_p16 > 0 and abs_pos >= sw_p16 + P)
                                                )
                                            )
                                            if (
                                                blk_idx >= mp
                                                and 0 <= prev_anc_phys < num_adc_max
                                                and not is_swa_null_prev
                                            ):
                                                if phys_anc not in seen_anc_init:
                                                    seen_anc_init.add(phys_anc)
                                                    root_src = copy_root.get(prev_anc_phys, prev_anc_phys)
                                                    copy_root[phys_anc] = root_src
                                                    if root_src != phys_anc:
                                                        copy_src_l.append(root_src)
                                                        copy_dst_l.append(phys_anc)
                                                for j in valid_js:
                                                    phys_ancs_l[t0_i + j] = phys_anc
                                            else:
                                                if phys_anc not in seen_anc_init:
                                                    seen_anc_init.add(phys_anc)
                                                    partial_anc_zero_l.append(phys_anc)
                                        else:
                                            # Chunked continuation (off_in_p > 0): anchor_dc_slab[phys_anc]
                                            # is already populated (or zeroed if blk0 <= 4); encode with
                                            # g_t against existing immutable DC (zero => g_t=0).
                                            for j in valid_js:
                                                phys_ancs_l[t0_i + j] = phys_anc
                                            if (
                                                (off_in_p + take) == P
                                                and all_slots_ok
                                                and phys_anc not in seen_comp_anc
                                            ):
                                                seen_comp_anc.add(phys_anc)
                                                comp_anc_l.append(phys_anc)
                                                comp_anc_skip4_l.append(skip4)
                            else:
                                if 0 <= phys_anc < num_adc_max:
                                    for j in range(take):
                                        if sm_cpu[t0_i + j] >= 0:
                                            phys_ancs_l[t0_i + j] = phys_anc
                            cur_p += take
                    phys_ancs_t = torch.tensor(phys_ancs_l, device=device, dtype=torch.int64)
                    fa_starts_t = (
                        torch.tensor(fa_starts_l, device=device, dtype=torch.int64)
                        if fa_starts_l
                        else None
                    )
                    fa_phys_t = (
                        torch.tensor(fa_phys_l, device=device, dtype=torch.int64)
                        if fa_phys_l
                        else None
                    )
                    fa_skip4_t = (
                        torch.tensor(fa_skip4_l, device=device, dtype=torch.bool)
                        if fa_skip4_l
                        else None
                    )
                    pa_starts_t = (
                        torch.tensor(pa_starts_l, device=device, dtype=torch.int64)
                        if pa_starts_l
                        else None
                    )
                    pa_lens_t = (
                        torch.tensor(pa_lens_l, device=device, dtype=torch.int64)
                        if pa_lens_l
                        else None
                    )
                    pa_phys_t = (
                        torch.tensor(pa_phys_l, device=device, dtype=torch.int64)
                        if pa_phys_l
                        else None
                    )
                    pa_skip4_t = (
                        torch.tensor(pa_skip4_l, device=device, dtype=torch.bool)
                        if pa_skip4_l
                        else None
                    )
                    copy_src_t = (
                        torch.tensor(copy_src_l, device=device, dtype=torch.int64)
                        if copy_src_l
                        else None
                    )
                    copy_dst_t = (
                        torch.tensor(copy_dst_l, device=device, dtype=torch.int64)
                        if copy_dst_l
                        else None
                    )
                    any_skip4 = any(fa_skip4_l) or any(pa_skip4_l)
                    partial_anc_zero_t = (
                        torch.tensor(partial_anc_zero_l, device=device, dtype=torch.int64)
                        if partial_anc_zero_l
                        else None
                    )
                    comp_anc_t = (
                        torch.tensor(comp_anc_l, device=device, dtype=torch.int64)
                        if comp_anc_l
                        else None
                    )
                    comp_anc_skip4_t = (
                        torch.tensor(comp_anc_skip4_l, device=device, dtype=torch.bool)
                        if comp_anc_skip4_l
                        else None
                    )
                    plan = (
                        (d, n_tok_p, mp, skip_sinks_blk0_p, has_spec_p16, sw_p16),
                        req_spans,
                        start_req,
                        bt_cpu,
                        phys_ancs_t,
                        fa_starts_t,
                        fa_phys_t,
                        fa_skip4_t,
                        pa_starts_t,
                        pa_lens_t,
                        pa_phys_t,
                        pa_skip4_t,
                        copy_src_t,
                        copy_dst_t,
                        any_skip4,
                        partial_anc_zero_t,
                        comp_anc_t,
                        comp_anc_skip4_t,
                    )
                    with contextlib.suppress(Exception):
                        meta._mkv_p16_prefill_plan = plan  # type: ignore[attr-defined]
                (
                    _,
                    req_spans,
                    start_req,
                    bt_cpu,
                    phys_ancs_t,
                    fa_starts_t,
                    fa_phys_t,
                    fa_skip4_t,
                    pa_starts_t,
                    pa_lens_t,
                    pa_phys_t,
                    pa_skip4_t,
                    copy_src_t,
                    copy_dst_t,
                    any_skip4,
                    partial_anc_zero_t,
                    comp_anc_t,
                    comp_anc_skip4_t,
                ) = plan
                kr_all, vr_all = manifold_anchor_page_store_prefill_batch(
                    k,
                    v,
                    kv_cache,
                    sm_slice,
                    phys_ancs_t,
                    fa_starts_t,
                    fa_phys_t,
                    fa_skip4_t,
                    layer._tq_PiT,
                    self.preset,
                    anchor_dc_slab,
                    R_k_mat=getattr(layer, "_mkv_R_k", layer._tq_PiT),
                    dual_band_carrier=carrier,
                    positions=positions,
                    absorbed_rv=absorbed_rv,
                    partial_anc_starts=pa_starts_t,
                    partial_anc_lens=pa_lens_t,
                    partial_anc_phys=pa_phys_t,
                    partial_anc_skip4=pa_skip4_t,
                    copy_anc_src_phys=copy_src_t,
                    copy_anc_dst_phys=copy_dst_t,
                    any_skip4=any_skip4,
                    partial_anc_zero_phys=partial_anc_zero_t,
                    completing_anc_phys=comp_anc_t,
                    completing_anc_skip4=comp_anc_skip4_t,
                    macro_period=mp,
                    skip_sinks_blk0=skip_sinks_blk0_p,
                )
                if have_sinks_upd and d == 0 and int(meta.num_decodes) > 0:
                    n_s = min(
                        int(meta.num_decodes),
                        int(kr_all.shape[0]),
                        int(meta.block_table.shape[0]),
                        int(meta.seq_lens.shape[0]),
                    )
                    if n_s > 0:
                        assert (
                            b2s_upd is not None
                            and sink_k_upd is not None
                            and sink_v_upd is not None
                        )
                        manifold_update_existing_sinks(
                            kr_all[:n_s],
                            vr_all[:n_s],
                            sm_slice[:n_s],
                            meta.block_table[:n_s],
                            meta.seq_lens[:n_s],
                            b2s_upd,
                            sink_k_upd,
                            sink_v_upd,
                            q_len=1,
                            block_size=P,
                        )
                if want_nested_stage and ctrl is not None:
                    for r, rs, re_, start_pos_r in req_spans:
                        bt_r_l = bt_cpu[r - start_req]
                        own_r = (
                            int(bt_r_l[0])
                            if (
                                bt_r_l
                                and (bt_r_l[0] > 0 if is_swa_upd else bt_r_l[0] >= 0)
                            )
                            else None
                        )
                        q_len_r = re_ - rs
                        end_pos_r = start_pos_r + q_len_r
                        kr_r = kr_all[rs:re_]
                        vr_r = vr_all[rs:re_]
                        lp_start = start_pos_r // P
                        lp_end = (end_pos_r + P - 1) // P
                        for lp in range(lp_start, lp_end):
                            if lp >= len(bt_r_l):
                                break
                            pid = int(bt_r_l[lp])
                            if pid < 0:
                                continue
                            p_lo = max(start_pos_r, lp * P)
                            p_hi = min(end_pos_r, (lp + 1) * P)
                            s_off = p_lo - start_pos_r
                            e_off = p_hi - start_pos_r
                            if p_lo == lp * P and p_hi == (lp + 1) * P:
                                sm_p = (
                                    (torch.arange(P, device=device) < NUM_EXACT_SINKS)
                                    if (lp == 0 and self.sinks is None)
                                    else None
                                )
                                self._register_nested_page_from_kv(
                                    layer,
                                    ctrl,
                                    pid,
                                    kr_r[s_off:e_off],
                                    vr_r[s_off:e_off],
                                    num_blocks=kv_cache.shape[0],
                                    already_rotated=True,
                                    sink_mask=sm_p,
                                    owner_blk0=own_r,
                                )
                            else:
                                off_list_p = list(range(p_lo - lp * P, p_hi - lp * P))
                                off_t = torch.arange(
                                    p_lo - lp * P, p_hi - lp * P, device=device, dtype=torch.int64
                                )
                                sf = (
                                    (torch.arange(p_lo, p_hi, device=device) < NUM_EXACT_SINKS)
                                    if (lp == 0 and self.sinks is None)
                                    else None
                                )
                                self._stage_nested_rotated_tokens(
                                    layer,
                                    ctrl,
                                    pid,
                                    off_t,
                                    kr_r[s_off:e_off],
                                    vr_r[s_off:e_off],
                                    block_size=P,
                                    num_blocks=kv_cache.shape[0],
                                    sink_flags=sf,
                                    off_list=off_list_p,
                                    owner_blk0=own_r,
                                )
                if need_rot:
                    k_rot_parts.append(kr_all)
                    v_rot_parts.append(vr_all)
            elif meta is not None and not meta.is_prefill:
                # Single-launch pure-GPU fused P=16 single-token decode store:
                # ZERO host syncs, ZERO intermediate buffers, 100% CUDA-graph capture safe!
                n_dec_r = min(meta.seq_lens.shape[0], k.shape[0], meta.block_table.shape[0])
                if n_dec_r > 0:
                    pos_dec_rel: torch.Tensor | None = None
                    pos_dec_abs: torch.Tensor | None = None
                    if _is_dual_band_active(carrier) or want_nested_stage:
                        pos_dec_rel = (meta.seq_lens[:n_dec_r].to(torch.int64) - 1).clamp_min(0)
                        pos_dec_abs = pos_dec_rel + pos_off
                    kr_d, vr_d = manifold_anchor_page_store_batch(
                        k[:n_dec_r],
                        v[:n_dec_r],
                        kv_cache,
                        sm_slice[:n_dec_r],
                        None,
                        layer._tq_PiT,
                        self.preset,
                        anchor_dc_slab,
                        R_k_mat=getattr(layer, "_mkv_R_k", layer._tq_PiT),
                        dual_band_carrier=carrier,
                        positions=pos_dec_abs,
                        absorbed_rv=absorbed_rv,
                        block_table=meta.block_table[:n_dec_r],
                        seq_lens=meta.seq_lens[:n_dec_r],
                        q_len=1,
                        macro_period=mp,
                        skip_sinks_blk0=(self.sinks is None),
                        blk_to_sink=(b2s_upd if have_sinks_upd else None),
                        sink_k=(sink_k_upd if have_sinks_upd else None),
                        sink_v=(sink_v_upd if have_sinks_upd else None),
                        is_swa=is_swa_upd,
                    )
                    if want_nested_stage and ctrl is not None:
                        assert pos_dec_rel is not None
                        # Cache slot decomposition once per step on meta across all 28 layers!
                        dec_sm_c = getattr(meta, "_mkv_d_sm_list", None)
                        if dec_sm_c is None:
                            bt0_d = (
                                meta.block_table[:n_dec_r, 0].tolist()
                                if meta.block_table.shape[1] > 0
                                else [-1] * n_dec_r
                            )
                            dec_sm_c = (
                                sm_slice[:n_dec_r].tolist(),
                                pos_dec_rel.tolist(),
                                bt0_d,
                            )
                            with contextlib.suppress(Exception):
                                meta._mkv_d_sm_list = dec_sm_c  # type: ignore[attr-defined]
                        sm_dl, rp_dl, bt0_d = dec_sm_c
                        for r in range(n_dec_r):
                            s_i = int(sm_dl[r])
                            if s_i < 0:
                                continue
                            pid_r = s_i // P
                            off_r = s_i % P
                            rp_r = int(rp_dl[r])
                            own_r = (
                                int(bt0_d[r])
                                if (
                                    r < len(bt0_d)
                                    and (bt0_d[r] > 0 if is_swa_upd else bt0_d[r] >= 0)
                                )
                                else None
                            )
                            self._stage_nested_rotated_tokens(
                                layer,
                                ctrl,
                                pid_r,
                                None,
                                kr_d[r : r + 1],
                                vr_d[r : r + 1],
                                block_size=P,
                                num_blocks=kv_cache.shape[0],
                                sink_flags=(
                                    (rp_r < NUM_EXACT_SINKS)
                                    if (self.sinks is None and rp_r < P)
                                    else None
                                ),
                                off_list=[off_r],
                                owner_blk0=own_r,
                            )
            else:
                # Zero-host-sync pure-GPU P=16 Anchor-Page store for meta=None (both
                # CUDA-graph capture and eager DFlash/DSpark context precompute) and
                # padded CG capture where use_batch_verify=False. Passes phys_ancs=None
                # (gate=0 direct quantization, never clobbering anchor_dc_slab!).
                kr_p, vr_p = manifold_anchor_page_store_batch(
                    k,
                    v,
                    kv_cache,
                    sm_slice,
                    None,
                    layer._tq_PiT,
                    self.preset,
                    anchor_dc_slab,
                    R_k_mat=getattr(layer, "_mkv_R_k", layer._tq_PiT),
                    dual_band_carrier=carrier,
                    positions=positions,
                    absorbed_rv=absorbed_rv,
                    macro_period=mp,
                    skip_sinks_blk0=(self.sinks is None),
                    is_swa=is_swa_upd,
                )
                if meta is None and have_sinks_upd:
                    assert b2s_upd is not None
                    self._invalidate_sinks_for_meta_none_gpu(
                        layer, b2s_upd, sm_slice, P, in_cg_cap
                    )
                if want_nested_stage and ctrl is not None and not in_cg_cap:
                    valid_idx = (sm_slice >= 0).nonzero(as_tuple=False).squeeze(-1)
                    if valid_idx.numel() > 0:
                        sm_v = sm_slice[valid_idx].to(torch.int64)
                        valid_idx_l = valid_idx.tolist()
                        pids_v = (sm_v // P).tolist()
                        offs_v = (sm_v % P).tolist()
                        by_p: dict[int, tuple[list[int], list[int]]] = {}
                        for loc_i, (pi, oi) in enumerate(zip(pids_v, offs_v)):
                            ent = by_p.get(pi)
                            if ent is None:
                                ent = ([], [])
                                by_p[pi] = ent
                            ent[0].append(int(valid_idx_l[loc_i]))
                            ent[1].append(oi)
                        for pi, (idx_list, off_list) in by_p.items():
                            idx_t = torch.tensor(idx_list, device=device, dtype=torch.int64)
                            off_t = torch.tensor(off_list, device=device, dtype=torch.int64)
                            is_contig = (
                                len(off_list) > 0
                                and off_list == list(range(off_list[0], off_list[0] + len(off_list)))
                            )
                            if len(off_list) == P and is_contig:
                                self._register_nested_page_from_kv(
                                    layer,
                                    ctrl,
                                    pi,
                                    kr_p[idx_t],
                                    vr_p[idx_t],
                                    num_blocks=kv_cache.shape[0],
                                    already_rotated=True,
                                )
                            else:
                                self._stage_nested_rotated_tokens(
                                    layer,
                                    ctrl,
                                    pi,
                                    off_t,
                                    kr_p[idx_t],
                                    vr_p[idx_t],
                                    block_size=P,
                                    num_blocks=kv_cache.shape[0],
                                    off_list=off_list,
                                )
            rot_pair = (
                (
                    (k_rot_parts[0], v_rot_parts[0])
                    if len(k_rot_parts) == 1
                    else (torch.cat(k_rot_parts, dim=0), torch.cat(v_rot_parts, dim=0))
                )
                if (need_rot and k_rot_parts)
                else None
            )
        else:
            want_nested = want_nested_stage and ctrl is not None
            # Pre-check whether local_tail decode update will consume rotated (k, v) right below
            use_loc_pre = bool(
                meta is not None
                and not is_anchor_cache_pre
                and device.type in ("cuda", "xpu")
                and _HAVE_MANIFOLD_TRITON
                and meta.tail_blk_table is not None
                and not getattr(meta, "has_spec_decode", False)
                and _is_tail_block_size_compatible(int(block_size), tail_sub_blk)
                and bool(getattr(meta, "use_local_tail", False))
                and getattr(layer, "_mkv_local_tail_kv", None) is not None
            )
            dec_rot_for_tail: tuple[torch.Tensor, torch.Tensor] | None = None
            rot_tok_offset = d
            # OPT-7: Fuse inline exact-sink updates directly inside `manifold_store` for
            # single-token decode (`not meta.is_prefill`), mixed-batch decode prefix
            # (`is_mixed_split_pre`), and `b64_uniform_verify` so `return_rotated` stays
            # clean (preserving `absorbed_rv` V-sanitize elision and eliminating a second
            # `_manifold_update_existing_sinks_kernel` and mixed-batch `torch.unique` +
            # `finalize_dc` over 64-256 decode sub-blocks!).
            inline_sink_store = (
                have_sinks_upd
                and meta is not None
                and (
                    not meta.is_prefill
                    or (
                        b64_uniform_verify
                        and int(meta.num_decodes) == 0
                        and k.shape[0] >= u_qlen_upd
                    )
                )
            )
            need_sink_sync = (
                have_sinks_upd
                and not inline_sink_store
                and not is_mixed_split_pre
                and meta is not None
                and meta.is_prefill
                and d == 0
                and int(meta.num_decodes) > 0
            )
            skip_sinks_b64 = self.sinks is None
            k_in = k
            v_in = v
            sm_in = sm_slice
            pos_in = positions
            store_bt: torch.Tensor | None = None
            store_sl: torch.Tensor | None = None
            store_qlen = 1
            store_sink_mask: torch.Tensor | None = None
            store_copy_src: torch.Tensor | None = None
            store_copy_dst: torch.Tensor | None = None
            store_subblock_plan = subblock_plan
            do_store = True
            if is_mixed_split_pre:
                assert meta is not None
                nd_mix = int(meta.num_decodes)
                want_dec_rot_mix = want_nested or (
                    use_loc_pre
                    and ((not _is_dual_band_active(carrier)) or (positions is not None))
                )
                dec_rot_mix = self._store_kv(
                    k[:nd_mix],
                    v[:nd_mix],
                    kv_cache,
                    sm_slice[:nd_mix],
                    layer,
                    subblock_plan=None,
                    return_rotated=want_dec_rot_mix,
                    sanitize_v_return=(want_nested or not absorbed_rv),
                    dual_band_carrier=carrier,
                    positions=(positions[:nd_mix] if positions is not None else None),
                    absorbed_rv=absorbed_rv,
                    block_table=meta.block_table[:nd_mix],
                    seq_lens=meta.seq_lens[:nd_mix],
                    q_len=1,
                    skip_sinks_blk0=skip_sinks_b64,
                    blk_to_sink=(b2s_upd if have_sinks_upd else None),
                    sink_k=(sink_k_upd if have_sinks_upd else None),
                    sink_v=(sink_v_upd if have_sinks_upd else None),
                    zero_sync=True,
                )
                if use_loc_pre and dec_rot_mix is not None and (
                    (not _is_dual_band_active(carrier)) or (positions is not None)
                ):
                    dec_rot_for_tail = dec_rot_mix
                if want_nested:
                    assert ctrl is not None
                    self._update_nested_pages_from_slots(
                        layer,
                        ctrl,
                        k[:nd_mix],
                        v[:nd_mix],
                        sm_slice[:nd_mix],
                        block_size=block_size,
                        num_blocks=kv_cache.shape[0],
                        subblock_plan=None,
                        positions=(positions[:nd_mix] if positions is not None else None),
                        pos_offset=pos_off,
                        carrier=carrier,
                        absorbed_rv=absorbed_rv,
                        rot_pair=dec_rot_mix,
                        meta=meta,
                        tok_offset=0,
                        is_uniform_verify=False,
                        u_qlen=0,
                    )
                # Shift remaining store inputs to the prefill suffix `[nd_mix : N]`
                k_in = k[nd_mix:]
                v_in = v[nd_mix:]
                sm_in = sm_slice[nd_mix:]
                pos_in = positions[nd_mix:] if positions is not None else None
                rot_tok_offset = nd_mix
            if meta is not None and not meta.is_prefill:
                # Single-token decode: zero host syncs, 100% CUDA/XPU-graph safe!
                n_dec = min(
                    int(meta.seq_lens.shape[0]),
                    int(k.shape[0]),
                    int(meta.block_table.shape[0]),
                )
                if n_dec > 0:
                    k_in = k[:n_dec]
                    v_in = v[:n_dec]
                    sm_in = sm_slice[:n_dec]
                    pos_in = positions[:n_dec] if positions is not None else None
                    store_bt = meta.block_table[:n_dec]
                    store_sl = meta.seq_lens[:n_dec]
                    store_qlen = 1
                    store_subblock_plan = None
                else:
                    do_store = False
            elif meta is not None and b64_uniform_verify:
                # Uniform multi-token verify (2 <= q_len <= 16): zero host syncs, 100% CG-safe!
                B_v = min(
                    int(meta.seq_lens.shape[0]),
                    int(meta.block_table.shape[0]),
                    int(k.shape[0]) // u_qlen_upd,
                )
                n_act_v = B_v * u_qlen_upd
                if B_v > 0:
                    k_in = k[:n_act_v]
                    v_in = v[:n_act_v]
                    sm_in = sm_slice[:n_act_v]
                    pos_in = positions[:n_act_v] if positions is not None else None
                    store_bt = meta.block_table[:B_v]
                    store_sl = meta.seq_lens[:B_v]
                    store_qlen = u_qlen_upd
                    store_subblock_plan = None
                else:
                    do_store = False
            elif meta is not None and meta.is_prefill and not in_cg_cap:
                # General prefill / mixed / heterogeneous chunked continuation:
                # Cache per-step sink_token_mask (blk0 exact sinks) and copy_sub_src/dst
                # (for any s_idx > 0 sub-block starting at off_t == 0 with < 4 usable tokens)
                # ONCE per step on `meta` across all layers!
                sub_blk_b = dc_subblock_size(block_size)
                n_tok_b = int(k_in.shape[0])
                b64_tok_off = rot_tok_offset
                has_spec_b64 = bool(getattr(meta, "has_spec_decode", False))
                sw_b64 = int(self.sliding_window) if (self.sliding_window is not None and self.sliding_window > 0) else 0
                b64_key = (
                    b64_tok_off,
                    n_tok_b,
                    block_size,
                    sub_blk_b,
                    skip_sinks_b64,
                    has_spec_b64,
                    sw_b64,
                    int(sm_in.data_ptr()),
                )
                b64_plan = getattr(meta, "_mkv_b64_prefill_plan", None)
                if b64_plan is None or b64_plan[0] != b64_key:
                    qsl = (
                        meta.query_start_loc_cpu.tolist()
                        if meta.query_start_loc_cpu is not None
                        else meta.query_start_loc.tolist()
                    )
                    sl = self._exact_seq_lens_list(meta)
                    start_req = int(meta.num_decodes) if b64_tok_off > 0 else 0
                    bt_rows = (
                        int(meta.block_table.shape[0])
                        if meta.block_table is not None
                        else 0
                    )
                    end_req = min(len(qsl) - 1, len(sl))
                    bt_end_req = min(end_req, bt_rows)
                    n_sub_per_blk = max(1, block_size // sub_blk_b)
                    num_kv_blks = int(kv_cache.shape[0])
                    sink_mask_l: list[bool] | None = None
                    any_sink = False
                    # Under spec-decode, never freeze a partial exact DC mean over uncommitted
                    # draft tokens on s_idx > 0 (prefer causal carry-forward for any take < sub_blk_b).
                    partial_cf_thresh = sub_blk_b if has_spec_b64 else 16
                    copy_cands: list[tuple[int, int, int, int, int, int, int, int]] = []
                    max_blk_col = 0
                    for r in range(start_req, end_req):
                        rs = int(qsl[r]) - b64_tok_off
                        re_ = int(qsl[r + 1]) - b64_tok_off
                        if re_ <= rs or rs < 0 or re_ > n_tok_b:
                            continue
                        q_len_r = re_ - rs
                        start_pos_r = max(0, int(sl[r]) - q_len_r)
                        cur_p = 0
                        while cur_p < q_len_r:
                            abs_pos = start_pos_r + cur_p
                            s_idx = abs_pos // sub_blk_b
                            off_t = abs_pos - s_idx * sub_blk_b
                            take = min(q_len_r - cur_p, sub_blk_b - off_t)
                            t0_i = rs + cur_p
                            if skip_sinks_b64 and abs_pos < NUM_EXACT_SINKS:
                                if sink_mask_l is None:
                                    sink_mask_l = [False] * n_tok_b
                                n_sk = min(take, NUM_EXACT_SINKS - abs_pos)
                                for j in range(n_sk):
                                    sink_mask_l[t0_i + j] = True
                                any_sink = True
                            if off_t == 0 and s_idx > 0 and take < partial_cf_thresh and r < bt_end_req:
                                blk_idx = (s_idx * sub_blk_b) // block_size
                                sub_in_blk = s_idx % n_sub_per_blk
                                prev_s = s_idx - 1
                                prev_blk_idx = (prev_s * sub_blk_b) // block_size
                                prev_sub_in_blk = prev_s % n_sub_per_blk
                                if blk_idx > max_blk_col:
                                    max_blk_col = blk_idx
                                if prev_blk_idx > max_blk_col:
                                    max_blk_col = prev_blk_idx
                                copy_cands.append(
                                    (
                                        r,
                                        t0_i,
                                        take,
                                        blk_idx,
                                        sub_in_blk,
                                        prev_blk_idx,
                                        prev_sub_in_blk,
                                        abs_pos,
                                    )
                                )
                            cur_p += take
                    copy_src_l: list[int] = []
                    copy_dst_l: list[int] = []
                    if (
                        copy_cands
                        and meta.block_table is not None
                        and meta.block_table.shape[1] > 0
                        and bt_end_req > start_req
                    ):
                        bt_cols = int(meta.block_table.shape[1])
                        valid_cands = [
                            c for c in copy_cands if c[3] < bt_cols and c[5] < bt_cols
                        ]
                        if valid_cands:
                            bt_dev = meta.block_table.device
                            cand_r_t = torch.tensor(
                                [c[0] for c in valid_cands], device=bt_dev, dtype=torch.int64
                            )
                            cand_cur_t = torch.tensor(
                                [c[3] for c in valid_cands], device=bt_dev, dtype=torch.int64
                            )
                            cand_prev_t = torch.tensor(
                                [c[5] for c in valid_cands], device=bt_dev, dtype=torch.int64
                            )
                            cur_phys_l = meta.block_table[cand_r_t, cand_cur_t].tolist()
                            prev_phys_l = meta.block_table[cand_r_t, cand_prev_t].tolist()
                            b0_phys_l = meta.block_table[cand_r_t, 0].tolist()
                            # O(1) kernel prefix-sum range check instead of 2*B torch.stack comprehension!
                            sm_ps = (sm_in >= 0).to(torch.int32).cumsum(0)
                            e_idx_t = torch.tensor(
                                [c[1] + c[2] - 1 for c in valid_cands],
                                device=sm_in.device,
                                dtype=torch.int64,
                            )
                            s_prev_t = torch.tensor(
                                [c[1] - 1 for c in valid_cands],
                                device=sm_in.device,
                                dtype=torch.int64,
                            )
                            base_cnt = torch.where(
                                s_prev_t >= 0,
                                sm_ps[s_prev_t.clamp_min(0)],
                                torch.zeros_like(e_idx_t, dtype=sm_ps.dtype),
                            )
                            sm_ok_l = (sm_ps[e_idx_t] > base_cnt).tolist()
                            seen_copy_dst: set[int] = set()
                            for (
                                (
                                    r,
                                    t0_i,
                                    take,
                                    blk_idx,
                                    sub_in_blk,
                                    prev_blk_idx,
                                    prev_sub_in_blk,
                                    abs_pos_c,
                                ),
                                cur_phys_v,
                                prev_phys_v,
                                b0_phys_v,
                                has_valid_slot,
                            ) in zip(
                                valid_cands, cur_phys_l, prev_phys_l, b0_phys_l, sm_ok_l
                            ):
                                if not has_valid_slot:
                                    continue
                                cur_phys = int(cur_phys_v)
                                prev_phys = int(prev_phys_v)
                                is_swa_null_prev_b = (
                                    prev_phys == 0
                                    and int(b0_phys_v) == 0
                                    and (
                                        prev_blk_idx > 0
                                        or (sw_b64 > 0 and abs_pos_c >= sw_b64 + block_size)
                                    )
                                )
                                if (
                                    0 <= cur_phys < num_kv_blks
                                    and 0 <= prev_phys < num_kv_blks
                                    and not is_swa_null_prev_b
                                ):
                                    dst_sid = cur_phys * n_sub_per_blk + sub_in_blk
                                    src_sid = prev_phys * n_sub_per_blk + prev_sub_in_blk
                                    if dst_sid != src_sid and dst_sid not in seen_copy_dst:
                                        seen_copy_dst.add(dst_sid)
                                        copy_src_l.append(src_sid)
                                        copy_dst_l.append(dst_sid)
                    sink_mask_t = (
                        torch.tensor(sink_mask_l, device=device, dtype=torch.bool)
                        if (any_sink and sink_mask_l is not None)
                        else None
                    )
                    copy_src_t = (
                        torch.tensor(copy_src_l, device=device, dtype=torch.int64)
                        if copy_src_l
                        else None
                    )
                    copy_dst_t = (
                        torch.tensor(copy_dst_l, device=device, dtype=torch.int64)
                        if copy_dst_l
                        else None
                    )
                    b64_plan = (b64_key, sink_mask_t, copy_src_t, copy_dst_t)
                    with contextlib.suppress(Exception):
                        meta._mkv_b64_prefill_plan = b64_plan  # type: ignore[attr-defined]
                _, store_sink_mask, store_copy_src, store_copy_dst = b64_plan

            want_pure_dec_rot_for_tail = (
                use_loc_pre
                and meta is not None
                and not meta.is_prefill
                and ((not _is_dual_band_active(carrier)) or (pos_in is not None))
            )
            rot_pair = (
                self._store_kv(
                    k_in,
                    v_in,
                    kv_cache,
                    sm_in,
                    layer,
                    subblock_plan=store_subblock_plan,
                    return_rotated=(
                        need_rot
                        or want_nested
                        or need_sink_sync
                        or want_pure_dec_rot_for_tail
                    ),
                    sanitize_v_return=(
                        need_rot or want_nested or need_sink_sync or not absorbed_rv
                    ),
                    sink_token_mask=store_sink_mask,
                    dual_band_carrier=carrier,
                    positions=pos_in,
                    absorbed_rv=absorbed_rv,
                    block_table=store_bt,
                    seq_lens=store_sl,
                    q_len=store_qlen,
                    skip_sinks_blk0=skip_sinks_b64,
                    copy_sub_src=store_copy_src,
                    copy_sub_dst=store_copy_dst,
                    blk_to_sink=(b2s_upd if inline_sink_store else None),
                    sink_k=(sink_k_upd if inline_sink_store else None),
                    sink_v=(sink_v_upd if inline_sink_store else None),
                    zero_sync=(meta is None),
                )
                if do_store
                else None
            )
            if want_pure_dec_rot_for_tail and rot_pair is not None:
                dec_rot_for_tail = rot_pair
            if need_sink_sync and rot_pair is not None and meta is not None:
                assert b2s_upd is not None and sink_k_upd is not None and sink_v_upd is not None
                kr_s, vr_s = rot_pair
                if not meta.is_prefill:
                    n_s = min(meta.seq_lens.shape[0], kr_s.shape[0], meta.block_table.shape[0])
                    if n_s > 0:
                        manifold_update_existing_sinks(
                            kr_s[:n_s],
                            vr_s[:n_s],
                            sm_in[:n_s],
                            meta.block_table[:n_s],
                            meta.seq_lens[:n_s],
                            b2s_upd,
                            sink_k_upd,
                            sink_v_upd,
                            q_len=1,
                            block_size=block_size,
                        )
                elif d == 0 and int(meta.num_decodes) > 0:
                    n_s = min(
                        int(meta.num_decodes),
                        meta.seq_lens.shape[0],
                        kr_s.shape[0],
                        meta.block_table.shape[0],
                    )
                    if n_s > 0:
                        manifold_update_existing_sinks(
                            kr_s[:n_s],
                            vr_s[:n_s],
                            sm_in[:n_s],
                            meta.block_table[:n_s],
                            meta.seq_lens[:n_s],
                            b2s_upd,
                            sink_k_upd,
                            sink_v_upd,
                            q_len=1,
                            block_size=block_size,
                        )
                elif b64_uniform_verify and int(meta.num_decodes) == 0:
                    B_s = min(
                        meta.seq_lens.shape[0],
                        meta.block_table.shape[0],
                        kr_s.shape[0] // u_qlen_upd,
                    )
                    n_s = B_s * u_qlen_upd
                    if n_s > 0:
                        manifold_update_existing_sinks(
                            kr_s[:n_s],
                            vr_s[:n_s],
                            sm_in[:n_s],
                            meta.block_table[:B_s],
                            meta.seq_lens[:B_s],
                            b2s_upd,
                            sink_k_upd,
                            sink_v_upd,
                            q_len=u_qlen_upd,
                            block_size=block_size,
                        )
            if meta is None and have_sinks_upd and do_store:
                assert b2s_upd is not None
                self._invalidate_sinks_for_meta_none_gpu(
                    layer, b2s_upd, sm_in, block_size, in_cg_cap
                )
            if want_nested and do_store:
                assert ctrl is not None
                self._update_nested_pages_from_slots(
                    layer,
                    ctrl,
                    k_in,
                    v_in,
                    sm_in,
                    block_size=block_size,
                    num_blocks=kv_cache.shape[0],
                    subblock_plan=store_subblock_plan,
                    positions=pos_in,
                    pos_offset=pos_off,
                    carrier=carrier,
                    absorbed_rv=absorbed_rv,
                    rot_pair=rot_pair,
                    meta=meta,
                    tok_offset=rot_tok_offset,
                    is_uniform_verify=b64_uniform_verify,
                    u_qlen=u_qlen_upd,
                )
        # Fulfill `forward_includes_kv_cache_update = False` for `use_local_tail` decode
        # (pure decode + mixed-batch decode) AND prefill trailing partial sub-blocks (both
        # `use_bp_tail` and `use_local_tail`), so `do_kv_cache_update(k, v) -> forward(q, None, None)`
        # never reads stale/zero tail slots and `forward(q, k, v)` never double-writes!
        if (
            not is_anchor_cache_pre
            and meta is not None
            and device.type in ("cuda", "xpu")
            and _HAVE_MANIFOLD_TRITON
            and meta.tail_blk_table is not None
            and not getattr(meta, "has_spec_decode", False)
            and _is_tail_block_size_compatible(int(block_size), tail_sub_blk)
        ):
            use_loc_upd = bool(getattr(meta, "use_local_tail", False))
            tail_kv_loc_upd = (
                getattr(layer, "_mkv_local_tail_kv", None)
                if (use_loc_upd and layer is not None)
                else None
            )
            if use_loc_upd and tail_kv_loc_upd is not None:
                n_dec_loc = 0
                if not meta.is_prefill:
                    n_dec_loc = min(
                        int(meta.seq_lens.shape[0]),
                        int(meta.block_table.shape[0]),
                        int(meta.tail_blk_table.shape[0]),
                        int(k.shape[0]),
                    )
                elif d == 0 and int(meta.num_decodes) > 0 and int(meta.num_decode_tokens) > 0:
                    n_dec_loc = min(
                        int(meta.num_decodes),
                        int(meta.num_decode_tokens),
                        int(meta.seq_lens.shape[0]),
                        int(meta.block_table.shape[0]),
                        int(meta.tail_blk_table.shape[0]),
                        int(k.shape[0]),
                    )
                if n_dec_loc > 0:
                    R_loc_u = layer._tq_PiT
                    R_k_loc_u = getattr(layer, "_mkv_R_k", R_loc_u)
                    kr_pre_loc = (
                        dec_rot_for_tail[0][:n_dec_loc]
                        if (
                            dec_rot_for_tail is not None
                            and dec_rot_for_tail[0].shape[0] >= n_dec_loc
                        )
                        else None
                    )
                    vr_pre_loc = (
                        dec_rot_for_tail[1][:n_dec_loc]
                        if (
                            dec_rot_for_tail is not None
                            and dec_rot_for_tail[1].shape[0] >= n_dec_loc
                        )
                        else None
                    )
                    manifold_tail_update_and_flush(
                        key=k[:n_dec_loc],
                        value=v[:n_dec_loc],
                        kv_cache=kv_cache,
                        block_table=meta.block_table[:n_dec_loc],
                        seq_lens=meta.seq_lens[:n_dec_loc],
                        R_v=R_loc_u,
                        R_k=R_k_loc_u,
                        preset=self.preset,
                        tail_blk_table=meta.tail_blk_table[:n_dec_loc],
                        blk_to_sink=(b2s_upd if have_sinks_upd else None),
                        sink_k=(sink_k_upd if have_sinks_upd else None),
                        sink_v=(sink_v_upd if have_sinks_upd else None),
                        tail_kv_buf=tail_kv_loc_upd,
                        tail_sub_blk=tail_sub_blk,
                        dual_band_carrier=carrier,
                        pos_offset=pos_off,
                        absorbed_rv=absorbed_rv,
                        slot_mapping=sm_slice[:n_dec_loc],
                        skip_sinks_blk0=(self.sinks is None),
                        k_rot_pre=kr_pre_loc,
                        v_rot_pre=vr_pre_loc,
                    )
                    done_bp_l = getattr(meta, "_mkv_bp_tail_done_layers", None)
                    if not isinstance(done_bp_l, set):
                        done_bp_l = set()
                        with contextlib.suppress(Exception):
                            meta._mkv_bp_tail_done_layers = done_bp_l  # type: ignore[attr-defined]
                    done_bp_l.add(id(layer))
            if (
                meta.is_prefill
                and not in_cg_cap
                and not is_p16_uniform_verify_upd
                and (not use_loc_upd or tail_kv_loc_upd is not None)
            ):
                qsl_pt = (
                    meta.query_start_loc_cpu.tolist()
                    if meta.query_start_loc_cpu is not None
                    else meta.query_start_loc.tolist()
                )
                sl_pt = self._exact_seq_lens_list(meta)
                start_r_pt = int(meta.num_decodes) if int(meta.num_decode_tokens) > 0 else 0
                nr_pt = min(len(qsl_pt) - 1, len(sl_pt), int(meta.tail_blk_table.shape[0]))
                if nr_pt > start_r_pt:
                    k_full_pt = key[:N].reshape(N, self.num_kv_heads, self.head_size)
                    v_full_pt = value[:N].reshape(N, self.num_kv_heads, self.head_size)
                    if k_full_pt.stride(-1) != 1:
                        k_full_pt = k_full_pt.contiguous()
                    if v_full_pt.stride(-1) != 1:
                        v_full_pt = v_full_pt.contiguous()
                    self._update_prefill_tail(
                        layer,
                        k_full_pt,
                        v_full_pt,
                        kv_cache,
                        meta,
                        qsl_pt,
                        sl_pt,
                        layer._tq_PiT,
                        req_indices=list(range(start_r_pt, nr_pt)),
                    )
                    done_pt_l = getattr(meta, "_mkv_prefill_tail_done_layers", None)
                    if not isinstance(done_pt_l, set):
                        done_pt_l = set()
                        with contextlib.suppress(Exception):
                            meta._mkv_prefill_tail_done_layers = done_pt_l  # type: ignore[attr-defined]
                    done_pt_l.add(id(layer))

        if need_rot and rot_pair is not None and meta is not None and layer is not None:
            rot_map = getattr(meta, "_mkv_prefill_rot_by_layer", None)
            if not isinstance(rot_map, dict):
                rot_map = {}
                with contextlib.suppress(Exception):
                    meta._mkv_prefill_rot_by_layer = rot_map  # type: ignore[attr-defined]
            eff_rot_off = d if is_anchor_cache else rot_tok_offset
            key_slice = key[eff_rot_off:N]
            rot_map[id(layer)] = (
                rot_pair[0],
                rot_pair[1],
                weakref.ref(key),
                int(key_slice.data_ptr()),
                int(eff_rot_off),
                int(N),
            )
            layer._mkv_prefill_rot = None
        elif layer is not None:
            layer._mkv_prefill_rot = None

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
        *,
        sink_token_mask: torch.Tensor | None = None,
        dual_band_carrier: Any = None,
        positions: torch.Tensor | None = None,
        absorbed_rv: bool | None = None,
        block_table: torch.Tensor | None = None,
        seq_lens: torch.Tensor | None = None,
        q_len: int = 1,
        skip_sinks_blk0: bool = True,
        copy_sub_src: torch.Tensor | None = None,
        copy_sub_dst: torch.Tensor | None = None,
        blk_to_sink: torch.Tensor | None = None,
        sink_k: torch.Tensor | None = None,
        sink_v: torch.Tensor | None = None,
        zero_sync: bool = False,
        sanitize_v_return: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        eff_absorbed = (
            is_absorbed_rv_enabled(layer) if absorbed_rv is None else bool(absorbed_rv)
        )
        return manifold_store(
            key=key,
            value=value,
            kv_cache=kv_cache,
            slot_mapping=slot_mapping,
            R_mat=layer._tq_PiT,
            preset=self.preset,
            R_k_mat=getattr(layer, "_mkv_R_k", layer._tq_PiT),
            sink_token_mask=sink_token_mask,
            contig_hint=contig_hint,
            return_rotated=return_rotated,
            subblock_plan=subblock_plan,
            dual_band_carrier=dual_band_carrier,
            positions=positions,
            absorbed_rv=eff_absorbed,
            block_table=block_table,
            seq_lens=seq_lens,
            q_len=q_len,
            skip_sinks_blk0=skip_sinks_blk0,
            copy_sub_src=copy_sub_src,
            copy_sub_dst=copy_sub_dst,
            blk_to_sink=blk_to_sink,
            sink_k=sink_k,
            sink_v=sink_v,
            is_swa=(self.sliding_window is not None and self.sliding_window > 0),
            zero_sync=zero_sync,
            sanitize_v_return=sanitize_v_return,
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

    @staticmethod
    def _bp_tail_history_already_flushed(
        attn_metadata: TurboQuantMetadata | None,
        layer: Any,
        cached_len: int,
        kv_len: int,
        tail_sub_blk: int,
    ) -> bool:
        """Return True when single-row `use_bp_tail=True` (`use_local_tail=False`) already
        flushed `cached_len`'s sub-block into `kv_cache` inside `do_kv_cache_update()` and
        overwrote `tail_blk_table[r]` with the NEW trailing sub-block's future tokens."""
        if attn_metadata is None or bool(getattr(attn_metadata, "use_local_tail", False)):
            return False
        done_pt = getattr(attn_metadata, "_mkv_prefill_tail_done_layers", None)
        if not (isinstance(done_pt, set) and layer is not None and id(layer) in done_pt):
            return False
        if cached_len <= 0 or kv_len <= cached_len or tail_sub_blk <= 0:
            return False
        return ((cached_len - 1) // tail_sub_blk) < ((kv_len - 1) // tail_sub_blk)

    def _overlay_bp_tail(
        self,
        kv_cache: torch.Tensor,
        attn_metadata: TurboQuantMetadata | None,
        req_idx: int,
        cached_len: int,
        k_buf: torch.Tensor,
        v_buf: torch.Tensor,
        layer: Any = None,
        slab_start: int = 0,
        use_cur_slot: bool = False,
    ) -> None:
        tail_blk_table = getattr(attn_metadata, "tail_blk_table", None)
        tail_sub_blk = int(getattr(attn_metadata, "tail_sub_blk", _TAIL_SUB_BLK))
        tail_mask = tail_sub_blk - 1
        if (
            tail_blk_table is None
            or getattr(attn_metadata, "has_spec_decode", False)
            or not _is_tail_block_size_compatible(int(kv_cache.shape[1]), tail_sub_blk)
            or cached_len <= 0
            or (cached_len & tail_mask) == 0
            or req_idx >= tail_blk_table.shape[0]
        ):
            return
        use_local = bool(getattr(attn_metadata, "use_local_tail", False))
        tail_ring_pages = int(getattr(attn_metadata, "tail_ring_pages", 1))
        tail_kv_buf = (
            getattr(layer, "_mkv_local_tail_kv", None)
            if (use_local and layer is not None)
            else None
        )
        if use_local:
            if tail_kv_buf is None:
                return
            t_row = tail_blk_table[req_idx]
            if use_cur_slot:
                row_use = t_row[0:1]
            else:
                prev_slot = int(t_row[1].item()) if t_row.numel() > 1 else 0
                if prev_slot < 0:
                    return
                row_use = t_row[1:2] if prev_slot > 0 else t_row[0:1]
            if int(row_use[0].item()) <= 0:
                return
            toks_per_blk = tail_sub_blk * tail_ring_pages
        else:
            if not use_cur_slot and attn_metadata is not None:
                sl_ov = self._exact_seq_lens_list(attn_metadata)
                if req_idx < len(sl_ov) and self._bp_tail_history_already_flushed(
                    attn_metadata, layer, cached_len, int(sl_ov[req_idx]), tail_sub_blk
                ):
                    return
            if (
                int(self._get_tail_blk0_list(attn_metadata, tail_blk_table)[req_idx])
                <= 0
            ):
                return
            row_use = tail_blk_table[req_idx]
            _, toks_per_blk = compute_bp_tail_layout(
                kv_cache.shape[1],
                kv_cache.shape[3],
                self.head_size,
                tail_sub_blk=tail_sub_blk,
                tail_ring_pages=tail_ring_pages,
            )
        c_sub = (cached_len - 1) // tail_sub_blk
        c_rem = cached_len & tail_mask
        has_seq_sink = False
        if c_sub == 0 and layer is not None:
            self._reconcile_sink_map(layer)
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
        t_start = c_sub * tail_sub_blk
        tail_lo = t_start + c0
        tail_hi = cached_len
        slab_lo = max(0, int(slab_start))
        slab_hi = slab_lo + int(k_buf.shape[0])
        ov_lo = max(slab_lo, tail_lo)
        ov_hi = min(slab_hi, tail_hi)
        if ov_hi <= ov_lo:
            return
        r0 = ov_lo - t_start
        r1 = ov_hi - t_start
        dst_lo = ov_lo - slab_lo
        dst_hi = ov_hi - slab_lo
        tail_dt = (
            tail_kv_buf.dtype
            if tail_kv_buf is not None
            else (torch.bfloat16 if _device_supports_bf16(kv_cache.device) else torch.float16)
        )
        if k_buf.dtype == tail_dt:
            bp_tail_read_slice(
                kv_cache,
                row_use,
                r0,
                r1,
                k_buf[dst_lo:dst_hi],
                v_buf[dst_lo:dst_hi],
                toks_per_blk,
                tail_kv_buf=tail_kv_buf,
            )
        else:
            kt = torch.empty(
                (r1 - r0, self.num_kv_heads, self.head_size),
                device=k_buf.device,
                dtype=tail_dt,
            )
            vt = torch.empty_like(kt)
            if bp_tail_read_slice(
                kv_cache,
                row_use,
                r0,
                r1,
                kt,
                vt,
                toks_per_blk,
                tail_kv_buf=tail_kv_buf,
            ):
                k_buf[dst_lo:dst_hi].copy_(kt.to(k_buf.dtype))
                v_buf[dst_lo:dst_hi].copy_(vt.to(v_buf.dtype))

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
        done_pt = getattr(attn_metadata, "_mkv_prefill_tail_done_layers", None)
        if isinstance(done_pt, set) and layer is not None and id(layer) in done_pt:
            return
        tail_blk_table = getattr(attn_metadata, "tail_blk_table", None)
        tail_sub_blk = int(getattr(attn_metadata, "tail_sub_blk", _TAIL_SUB_BLK))
        tail_ring_pages = int(getattr(attn_metadata, "tail_ring_pages", 1))
        tail_mask = tail_sub_blk - 1
        if (
            layer is None
            or tail_blk_table is None
            or getattr(attn_metadata, "has_spec_decode", False)
            or not _is_tail_block_size_compatible(int(kv_cache.shape[1]), tail_sub_blk)
        ):
            return
        block_size = kv_cache.shape[1]
        num_reqs = min(len(qsl) - 1, len(seq_lens_list))
        target_reqs = [
            r
            for r in (req_indices if req_indices is not None else range(num_reqs))
            if (0 <= r < num_reqs) and (skip_reqs is None or r not in skip_reqs)
        ]
        if not target_reqs:
            return
        has_any_tail = any(
            (qsl[r + 1] - qsl[r]) > 0
            and (
                (
                    (seq_lens_list[r] - (qsl[r + 1] - qsl[r])) > 0
                    and ((seq_lens_list[r] - (qsl[r + 1] - qsl[r])) & tail_mask) != 0
                )
                or (
                    (seq_lens_list[r] & tail_mask) != 0
                    and (qsl[r + 1] - qsl[r]) >= (seq_lens_list[r] & tail_mask)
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
            k_tail, toks_per_blk = 1, tail_sub_blk * tail_ring_pages
        else:
            k_tail, toks_per_blk = compute_bp_tail_layout(
                block_size,
                kv_cache.shape[3],
                self.head_size,
                tail_sub_blk=tail_sub_blk,
                tail_ring_pages=tail_ring_pages,
            )
        if k_tail <= 0 or toks_per_blk <= 0:
            return
        tail_dt = (
            tail_kv_buf.dtype
            if tail_kv_buf is not None
            else (torch.bfloat16 if _device_supports_bf16(kv_cache.device) else torch.float16)
        )
        R_v_bf16 = (
            getattr(layer, "_mkv_R_v_bf16", None)
            if tail_dt == torch.bfloat16
            else None
        )
        if R_v_bf16 is None:
            R_v_bf16 = _cast_r(R, key.device, tail_dt)
        R_k_bf16 = (
            getattr(layer, "_mkv_R_k_bf16", None)
            if tail_dt == torch.bfloat16
            else None
        )
        if R_k_bf16 is None:
            R_k_bf16 = _cast_r(getattr(layer, "_mkv_R_k", R), key.device, tail_dt)
        t_blk0_list = self._get_tail_blk0_list(attn_metadata, tail_blk_table)
        carrier = self._resolve_dual_band_carrier(
            layer,
            meta=(attn_metadata if isinstance(attn_metadata, ManifoldMetadata) else None),
            require_meta_contiguous=True,
        )
        pos_off = int(getattr(attn_metadata, "pos_offset", 0))
        absorbed_rv = is_absorbed_rv_enabled(layer)

        for r in target_reqs:
            if r >= len(t_blk0_list):
                continue
            s, e = qsl[r], qsl[r + 1]
            q_len = e - s
            if q_len <= 0:
                continue
            t_row = tail_blk_table[r]
            cur_slot0 = int(t_blk0_list[r])
            kv_len = seq_lens_list[r]
            cached_len = kv_len - q_len

            if cached_len > 0 and (cached_len & tail_mask) != 0:
                prev_slot_r = (
                    int(t_row[1].item())
                    if (use_local and t_row.numel() > 1)
                    else 0
                )
                has_prev_tail = (
                    (prev_slot_r > 0)
                    or (prev_slot_r == 0 and cur_slot0 > 0)
                ) if use_local else (cur_slot0 > 0)
                if has_prev_tail:
                    c_sub = (cached_len - 1) // tail_sub_blk
                    c_rem = cached_len & tail_mask
                    need = tail_sub_blk - c_rem
                    take = min(need, q_len)
                    k_src = key[s : s + take]
                    if _is_dual_band_active(carrier):
                        pos_take = torch.arange(
                            cached_len + pos_off,
                            cached_len + take + pos_off,
                            device=key.device,
                            dtype=torch.int64,
                        )
                        k_src = _strip_dual_band_keys(k_src, pos_take, carrier)
                    k_add = torch.matmul(k_src.to(tail_dt), R_k_bf16)
                    v_add = (
                        value[s : s + take].to(tail_dt)
                        if absorbed_rv
                        else torch.matmul(value[s : s + take].to(tail_dt), R_v_bf16)
                    )
                    prev_row = (
                        t_row[1:2]
                        if (use_local and prev_slot_r > 0)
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
                    if take == need and not getattr(attn_metadata, "has_spec_decode", False):
                        completed_len = (c_sub + 1) * tail_sub_blk
                        manifold_tail_flush_subblock(
                            kv_cache=kv_cache,
                            block_table_row=attn_metadata.block_table[r],
                            completed_seq_len=completed_len,
                            preset=self.preset,
                            head_dim=self.head_size,
                            tail_blk_row=prev_row,
                            tail_kv_buf=tail_kv_buf,
                            tail_sub_blk=tail_sub_blk,
                            skip_sinks_blk0=(self.sinks is None),
                        )
                        ctrl_t = getattr(layer, "_mkv_nested_controller", None)
                        if (
                            ctrl_t is not None
                            and not _is_graph_capturing(key.device)
                            and tail_sub_blk == block_size
                            and (completed_len % block_size) == 0
                        ):
                            lp_done = (completed_len // block_size) - 1
                            if 0 <= lp_done < attn_metadata.block_table.shape[1]:
                                sealed_pid = int(attn_metadata.block_table[r, lp_done].item())
                                own_b0_raw = (
                                    int(attn_metadata.block_table[r, 0].item())
                                    if attn_metadata.block_table.shape[1] > 0
                                    else -1
                                )
                                is_swa_t = self.sliding_window is not None and self.sliding_window > 0
                                own_b0 = own_b0_raw if (own_b0_raw > 0 if is_swa_t else own_b0_raw >= 0) else None
                                k_done = torch.empty(
                                    (block_size, self.num_kv_heads, self.head_size),
                                    device=key.device,
                                    dtype=tail_dt,
                                )
                                v_done = torch.empty_like(k_done)
                                if bp_tail_read_slice(
                                    kv_cache,
                                    prev_row,
                                    0,
                                    block_size,
                                    k_done,
                                    v_done,
                                    toks_per_blk,
                                    tail_kv_buf=tail_kv_buf,
                                ):
                                    sm_done = (
                                        (torch.arange(block_size, device=key.device) < NUM_EXACT_SINKS)
                                        if (lp_done == 0 and self.sinks is None)
                                        else None
                                    )
                                    self._register_nested_page_from_kv(
                                        layer,
                                        ctrl_t,
                                        sealed_pid,
                                        k_done,
                                        v_done,
                                        num_blocks=kv_cache.shape[0],
                                        already_rotated=True,
                                        sink_mask=sm_done,
                                        owner_blk0=own_b0,
                                    )
                    else:
                        continue

            if cur_slot0 <= 0:
                continue
            rem = kv_len & tail_mask
            if rem > 0 and q_len >= rem:
                k_src_t = key[e - rem : e]
                if _is_dual_band_active(carrier):
                    pos_rem = torch.arange(
                        kv_len - rem + pos_off,
                        kv_len + pos_off,
                        device=key.device,
                        dtype=torch.int64,
                    )
                    k_src_t = _strip_dual_band_keys(k_src_t, pos_rem, carrier)
                k_tail_s = torch.matmul(k_src_t.to(tail_dt), R_k_bf16)
                v_tail_s = (
                    value[e - rem : e].to(tail_dt)
                    if absorbed_rv
                    else torch.matmul(value[e - rem : e].to(tail_dt), R_v_bf16)
                )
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

    def _reserve_prefill_scratch_for_profile(
        self,
        device: torch.device,
        num_tokens: int = 0,
        query_dtype: torch.dtype = torch.bfloat16,
        *,
        skip_transient_probe: bool = False,
    ) -> None:
        """Pre-allocate the single shared bounded prefill slab and exercise peak
        prefill activation transients during `profile_run()`.

        Runs when `forward(..., attn_metadata=None)` is invoked inside vLLM's
        `determine_available_memory()` profiling pass, BEFORE KV cache blocks are sized.
        1. Persistently reserves ONE single shared flat BF16 KV slab (`<= 16 MiB` default,
           `<= 32 MiB` hard ceiling) so vLLM deducts it before KV-pool sizing.
        2. Briefly touches and immediately frees (`0 B` persistent VRAM) the exact
           post-fix prefill transient watermark (`q_rot` BF16 + `out_acc` FP32 +
           `lse_acc` FP32 + rotated `k/v` BF16 for `num_tokens`) so PyTorch's peak
           memory watermark during `profile_run()` prevents OOM even at
           `gpu_memory_utilization=1.0`.
        """
        if _is_graph_capturing(device):
            return
        can_continuation = True
        cfg = None
        try:
            from vllm.config import get_current_vllm_config

            cfg = get_current_vllm_config()
        except Exception:
            cfg = None
        if cfg is not None:
            sched_cfg = getattr(cfg, "scheduler_config", None)
            cache_cfg = getattr(cfg, "cache_config", None)
            model_cfg = getattr(cfg, "model_config", None)
            if sched_cfg is not None or cache_cfg is not None:
                can_continuation = bool(
                    getattr(sched_cfg, "enable_chunked_prefill", False)
                    or getattr(cache_cfg, "enable_prefix_caching", False)
                    or getattr(cfg, "speculative_config", None) is not None
                )
            bs = int(getattr(cache_cfg, "block_size", 64) or 64)
            raw_batched = int(getattr(sched_cfg, "max_num_batched_tokens", 0) or 0)
            max_model_len = int(getattr(model_cfg, "max_model_len", 0) or 0)
        else:
            bs = 64
            raw_batched = 0
            max_model_len = 0

        want_slab = (
            (can_continuation or self.head_size > 256 or self.sinks is not None)
            and _is_scratch_prefill_enabled()
            and (
                device.type != "cuda"
                or _HAVE_MANIFOLD_TRITON
                or is_flash_attn_varlen_func_available()
            )
        )
        if want_slab:
            # For D > 256 (skipped by FA2; used by Triton _streaming_tiled_attention),
            # cap slab reservation to 512 tokens so Gemma-4 D=512 global layers reuse the
            # existing D=128/256 slab with 0 B growth while standalone D=512 still pre-reserves!
            eff_batched_slab = raw_batched if raw_batched > 0 else None
            if self.head_size > 256:
                eff_batched_slab = min(512, eff_batched_slab) if eff_batched_slab is not None else 512
            if cfg is not None:
                _reserve_scratch_kv(
                    device,
                    self.num_kv_heads,
                    self.head_size,
                    max_num_batched_tokens=eff_batched_slab,
                    block_size=bs,
                    max_model_len=max_model_len,
                )
            else:
                _reserve_scratch_kv(
                    device,
                    self.num_kv_heads,
                    self.head_size,
                    max_num_batched_tokens=(512 if self.head_size > 256 else None),
                )

        # Exercise exact transient watermark for `do_kv_cache_update` + chunk-and-merge /
        # compressed-prefill (0 B persistent VRAM after return) so `gpu_memory_utilization=1.0`
        # never OOMs on the first moderate/deep prefill (including D=512 FP32 out_rot).
        prof_n = int(num_tokens) if num_tokens > 0 else raw_batched
        if (not skip_transient_probe) and prof_n > 0 and device.type in ("cuda", "xpu"):
            work_dt = (
                query_dtype
                if query_dtype in (torch.bfloat16, torch.float16)
                else (torch.bfloat16 if _device_supports_bf16(device) else torch.float16)
            )
            kv_tmp = torch.empty((2, prof_n, self.num_kv_heads, self.head_size), device=device, dtype=work_dt)
            if want_slab or self.head_size > 256 or self.sinks is not None:
                q_blk_p = min(
                    prof_n,
                    max(512, (64 << 20) // max(1, self.num_heads * self.head_size * 4)),
                )
                q_tmp = torch.empty((q_blk_p, self.num_heads, self.head_size), device=device, dtype=work_dt)
                acc_tmp = torch.empty((q_blk_p, self.num_heads, self.head_size), device=device, dtype=torch.float32)
                lse_tmp = torch.empty((q_blk_p, self.num_heads), device=device, dtype=torch.float32)
                if self.head_size > 256:
                    unrot_chunk = min(prof_n, 512)
                    unrot_tmp = torch.empty(
                        (unrot_chunk, self.num_heads, self.head_size),
                        device=device,
                        dtype=torch.float32,
                    )
                    del unrot_tmp
                del q_tmp, acc_tmp, lse_tmp
            del kv_tmp

    @_compiler_disable
    def forward(
        self,
        layer: Any,
        query: torch.Tensor,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        kv_cache: torch.Tensor,
        attn_metadata: TurboQuantMetadata,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if output_block_scale is not None:
            raise NotImplementedError(
                "ManifoldKV does not support block-scaled FP8 output_block_scale quantization."
            )
        if attn_metadata is not None and bool(getattr(attn_metadata, "use_cascade", False)):
            raise NotImplementedError(
                "ManifoldKV does not support CascadeAttention (use_cascade=True)."
            )
        num_tokens = query.shape[0]
        if layer is not None:
            with contextlib.suppress(TypeError):
                _ACTIVE_LAYERS.add(layer)
        if output is None:
            output = torch.zeros_like(query)
        elif output.requires_grad:
            raise ValueError(
                "ManifoldKV forward() cannot write in-place into an `output` tensor with requires_grad=True."
            )
        if attn_metadata is None:
            kv_already_live = (
                isinstance(kv_cache, torch.Tensor)
                and kv_cache.ndim == 4
                and int(kv_cache.shape[0]) > 1
            )
            self._reserve_prefill_scratch_for_profile(
                query.device,
                num_tokens=num_tokens,
                query_dtype=query.dtype,
                skip_transient_probe=kv_already_live,
            )
            if layer is not None and self.sinks is not None:
                self._resolve_sinks_f32(layer, query.device)
            if layer is not None and not self._is_kv_sharing_layer(layer):
                cfg_p = None
                try:
                    from vllm.config import get_current_vllm_config

                    cfg_p = get_current_vllm_config()
                except Exception:
                    cfg_p = None
                sched_p = getattr(cfg_p, "scheduler_config", None)
                cache_p = getattr(cfg_p, "cache_config", None)
                par_p = getattr(cfg_p, "parallel_config", None)
                max_seqs_p = int(getattr(sched_p, "max_num_seqs", 0) or 0)
                bs_p = int(getattr(cache_p, "block_size", 0) or 0)
                has_kv_transfer_p = getattr(cfg_p, "kv_transfer_config", None) is not None
                has_dbo_p = bool(
                    getattr(par_p, "enable_dbo", False)
                    or int(getattr(par_p, "num_ubatches", 1) or 1) > 1
                )
                use_a16_p = (
                    (
                        not has_kv_transfer_p
                        and (
                            (bs_p == 0 and _is_anchor_page_16_env_enabled())
                            or (bs_p == _ANCHOR_PAGE_SIZE and _should_use_anchor_page_16(bs_p))
                        )
                    )
                    or (
                        not has_kv_transfer_p
                        and isinstance(kv_cache, torch.Tensor)
                        and kv_cache.ndim == 4
                        and self._is_anchor_page_16_cache(kv_cache, block_dim=2)
                    )
                )
                n_blk_p = (
                    int(kv_cache.shape[0])
                    if isinstance(kv_cache, torch.Tensor) and kv_cache.ndim >= 1
                    else 0
                )
                has_spec_p = getattr(cfg_p, "speculative_config", None) is not None
                can_cont_p = bool(
                    getattr(sched_p, "enable_chunked_prefill", False)
                    or getattr(cache_p, "enable_prefix_caching", False)
                    or has_spec_p
                )
                bs_tail_ok_p = bs_p == 0 or _is_tail_block_size_compatible(bs_p, _TAIL_SUB_BLK)
                want_loc_p = _resolve_want_local_tail(
                    self.kv_cache_dtype,
                    is_sliding_window=(
                        self.sliding_window is not None and self.sliding_window > 0
                    ),
                    max_num_seqs=max_seqs_p,
                )
                want_bp_p = _parse_env_bool("VLLM_MANIFOLD_BP_TAIL", default=False) or want_loc_p
                use_bp_p = (
                    (not use_a16_p)
                    and (not has_spec_p)
                    and (not has_kv_transfer_p)
                    and want_bp_p
                    and bs_tail_ok_p
                    and _has_bp_tail_spec_field()
                )
                use_loc_p = (
                    (not use_bp_p)
                    and (not use_a16_p)
                    and (not has_spec_p)
                    and (not has_kv_transfer_p)
                    and (not has_dbo_p)
                    and bs_tail_ok_p
                    and _HAVE_MANIFOLD_TRITON
                    and query.device.type in ("cuda", "xpu")
                    and want_loc_p
                )
                eff_seqs_p = max_seqs_p if max_seqs_p > 0 else _DEFAULT_TAIL_SLOTS
                slack_p = min(eff_seqs_p, 4) if can_cont_p else min(eff_seqs_p, 2)
                n_layers_p = int(
                    getattr(
                        getattr(getattr(cfg_p, "model_config", None), "hf_text_config", None)
                        or getattr(getattr(cfg_p, "model_config", None), "hf_config", None),
                        "num_hidden_layers",
                        0,
                    )
                    or 0
                )
                loc_cap_p = _resolve_local_tail_cap(
                    eff_seqs_p,
                    use_loc_p,
                    slack_p,
                    num_layers=n_layers_p,
                    num_kv_heads=self.num_kv_heads,
                    head_size=self.head_size,
                )
                tslots_p = (
                    max(2, max_seqs_p + slack_p, loc_cap_p if use_loc_p else 0)
                    if max_seqs_p > 0
                    else _DEFAULT_TAIL_SLOTS
                )
                self._ensure_on_device(
                    layer,
                    query.device,
                    tail_slots=tslots_p,
                    num_blocks=n_blk_p,
                    use_local_tail=use_loc_p,
                    local_tail_cap=(loc_cap_p if use_loc_p else 0),
                    use_anchor_page_16=use_a16_p,
                    active_dtype=query.dtype,
                    kv_cache_ref=(kv_cache if isinstance(kv_cache, torch.Tensor) else None),
                )
            return output.fill_(0)

        if (key is None) != (value is None) and self._kv_sharing_target_name(layer) is None:
            raise ValueError(
                "ManifoldKV forward() requires both key and value to be tensors or both None."
            )
        if not isinstance(kv_cache, torch.Tensor) or kv_cache.ndim != 4 or kv_cache.dtype != torch.uint8:
            raise ValueError(
                f"ManifoldKV forward() requires 4D uint8 kv_cache on layer "
                f"{getattr(layer, 'layer_name', None)!r}, got shape={getattr(kv_cache, 'shape', None)} "
                f"dtype={getattr(kv_cache, 'dtype', None)}."
            )
        kv_cache = kv_cache.transpose(1, 2)
        N = min(int(attn_metadata.num_actual_tokens), int(query.shape[0]))
        if N <= 0:
            if layer is not None:
                layer._mkv_prefill_rot = None
            return output.fill_(0)

        try:
            q = query[:N].reshape(N, self.num_heads, self.head_size)
            if q.stride(-1) != 1:
                q = q.contiguous()
            is_true_kv_sharing = self._kv_sharing_target_name(layer) is not None
            is_kv_sharing = self._is_kv_sharing_layer(layer, key, value, check_kv_none=True)
            k = (
                key[:N].reshape(N, self.num_kv_heads, self.head_size)
                if (not is_kv_sharing and key is not None)
                else None
            )
            if k is not None and k.stride(-1) != 1:
                k = k.contiguous()
            v = (
                value[:N].reshape(N, self.num_kv_heads, self.head_size)
                if (not is_kv_sharing and value is not None)
                else None
            )
            if v is not None and v.stride(-1) != 1:
                v = v.contiguous()

            meta_tail_slots = getattr(attn_metadata, "tail_slots", _DEFAULT_TAIL_SLOTS)
            has_spec = getattr(attn_metadata, "has_spec_decode", False)
            use_local = bool(getattr(attn_metadata, "use_local_tail", False))
            local_tail_cap = int(getattr(attn_metadata, "local_tail_cap", 0))
            tail_sub_blk = int(getattr(attn_metadata, "tail_sub_blk", _TAIL_SUB_BLK))
            tail_ring_pages = int(getattr(attn_metadata, "tail_ring_pages", 1))
            use_anchor16 = self._is_anchor_page_16_cache(kv_cache, block_dim=1) and bool(
                getattr(attn_metadata, "use_anchor_page_16", True)
            )
            kv_layer = self._resolve_kv_owner_layer(layer)
            self._ensure_on_device(
                kv_layer,
                q.device,
                tail_slots=meta_tail_slots,
                num_blocks=kv_cache.shape[0],
                use_local_tail=use_local,
                local_tail_cap=local_tail_cap,
                tail_sub_blk=tail_sub_blk,
                tail_ring_pages=tail_ring_pages,
                use_anchor_page_16=use_anchor16,
                active_dtype=q.dtype,
                kv_cache_ref=kv_cache,
            )
            if self.sinks is not None and layer is not None and layer is not kv_layer:
                self._resolve_sinks_f32(layer, q.device)
            # Live automatic KV-pressure demotion (K4V4 -> K4V2 -> K2V2) protecting recent turns
            if not is_true_kv_sharing:
                self._maybe_auto_demote(kv_layer, kv_cache, attn_metadata)
            Pi, PiT, centroids = kv_layer._tq_Pi, kv_layer._tq_PiT, kv_layer._tq_centroids

            num_decodes = attn_metadata.num_decodes
            num_decode_tokens = attn_metadata.num_decode_tokens

            out_view: torch.Tensor | None = None
            out_aliases_in = (
                _tensors_storage_overlap(output[:N], query[:N])
                or _tensors_storage_overlap(output[:N], key)
                or _tensors_storage_overlap(output[:N], value)
            )
            if (
                output_scale is None
                and output.dtype == q.dtype
                and output.is_contiguous()
                and not out_aliases_in
            ):
                out_view = output[:N].view(N, self.num_heads, self.head_size)

            if not attn_metadata.is_prefill:
                if not is_true_kv_sharing and kv_layer is not None:
                    kv_layer._mkv_prefill_rot = None
                attn_out = self._decode_attention(
                    q, kv_cache, attn_metadata, Pi, centroids, PiT, layer, key=k, value=v, out_buf=out_view
                )
            elif num_decodes == 0:
                attn_out = self._prefill_attention(
                    q, k, v, kv_cache, attn_metadata, Pi, centroids, PiT, layer=layer, out_buf=out_view
                )
            else:
                attn_out = (
                    out_view
                    if out_view is not None
                    else torch.empty(
                        N, self.num_heads, self.head_size, device=q.device, dtype=q.dtype
                    )
                )
                t_bpt = getattr(attn_metadata, "tail_blk_table", None)
                pos_all = getattr(attn_metadata, "positions", None)
                decode_positions = (
                    pos_all[..., :num_decode_tokens] if pos_all is not None else None
                )
                prefill_positions = (
                    pos_all[..., num_decode_tokens:N] if pos_all is not None else None
                )
                pos_cpu_all = getattr(attn_metadata, "positions_cpu", None)
                decode_positions_cpu = (
                    pos_cpu_all[..., :num_decode_tokens] if pos_cpu_all is not None else None
                )
                prefill_positions_cpu = (
                    pos_cpu_all[..., num_decode_tokens:N] if pos_cpu_all is not None else None
                )
                skeys_all = getattr(attn_metadata, "seq_keys", None)
                decode_seq_keys = (
                    tuple(skeys_all[:num_decodes]) if skeys_all is not None else None
                )
                prefill_seq_keys = (
                    tuple(skeys_all[num_decodes:]) if skeys_all is not None else None
                )
                full_live_skeys = getattr(attn_metadata, "live_seq_keys", None)
                if full_live_skeys is None and skeys_all is not None:
                    full_live_skeys = tuple(skeys_all)
                sl_cpu_all = attn_metadata.seq_lens_cpu
                dec_sl_slice = (
                    sl_cpu_all[:num_decodes]
                    if (sl_cpu_all is not None and num_decodes > 0)
                    else None
                )
                decode_max_seq = (
                    int(dec_sl_slice.max())
                    if (dec_sl_slice is not None and dec_sl_slice.numel() > 0)
                    else attn_metadata.max_seq_len
                )
                sm_parent = getattr(attn_metadata, "slot_mapping", None)
                qsl_parent = getattr(attn_metadata, "query_start_loc", None)
                qsl_cpu_parent = getattr(attn_metadata, "query_start_loc_cpu", None)
                decode_meta = ManifoldMetadata(
                    seq_lens=attn_metadata.seq_lens[:num_decodes],
                    slot_mapping=(
                        sm_parent[:num_decode_tokens] if sm_parent is not None else None
                    ),
                    block_table=attn_metadata.block_table[:num_decodes],
                    query_start_loc=(
                        qsl_parent[: num_decodes + 1] if qsl_parent is not None else None
                    ),
                    num_actual_tokens=num_decode_tokens,
                    max_query_len=1,
                    max_seq_len=decode_max_seq,
                    is_prefill=False,
                    seq_lens_cpu=dec_sl_slice,
                    tail_slots=meta_tail_slots,
                    tail_blk_table=t_bpt[:num_decodes] if t_bpt is not None else None,
                    has_spec_decode=has_spec,
                    use_local_tail=use_local,
                    local_tail_cap=local_tail_cap,
                    tail_sub_blk=tail_sub_blk,
                    tail_ring_pages=tail_ring_pages,
                    use_anchor_page_16=use_anchor16,
                    pos_offset=int(getattr(attn_metadata, "pos_offset", 0)),
                    positions=decode_positions,
                    positions_cpu=decode_positions_cpu,
                    kv_usage_ratio=getattr(attn_metadata, "kv_usage_ratio", None),
                    seq_keys=decode_seq_keys,
                    live_seq_keys=full_live_skeys,
                )
                parent_bp_done = getattr(attn_metadata, "_mkv_bp_tail_done_layers", None)
                if isinstance(parent_bp_done, set):
                    with contextlib.suppress(Exception):
                        decode_meta._mkv_bp_tail_done_layers = parent_bp_done  # type: ignore[attr-defined]
                dec_out = self._decode_attention(
                    q[:num_decode_tokens],
                    kv_cache,
                    decode_meta,
                    Pi,
                    centroids,
                    PiT,
                    layer,
                    key=(k[:num_decode_tokens] if k is not None else None),
                    value=(v[:num_decode_tokens] if v is not None else None),
                    out_buf=attn_out[:num_decode_tokens],
                )
                if dec_out is not attn_out[:num_decode_tokens]:
                    attn_out[:num_decode_tokens] = dec_out

                if num_decode_tokens < N:
                    pre_sl_slice = (
                        sl_cpu_all[num_decodes:]
                        if (sl_cpu_all is not None and num_decodes < int(sl_cpu_all.shape[0]))
                        else None
                    )
                    prefill_max_seq = (
                        int(pre_sl_slice.max())
                        if (pre_sl_slice is not None and pre_sl_slice.numel() > 0)
                        else attn_metadata.max_seq_len
                    )
                    prefill_meta = ManifoldMetadata(
                        seq_lens=attn_metadata.seq_lens[num_decodes:],
                        slot_mapping=(
                            sm_parent[num_decode_tokens:N] if sm_parent is not None else None
                        ),
                        block_table=attn_metadata.block_table[num_decodes:],
                        query_start_loc=(
                            qsl_parent[num_decodes:] - num_decode_tokens
                            if qsl_parent is not None
                            else None
                        ),
                        num_actual_tokens=N - num_decode_tokens,
                        max_query_len=attn_metadata.max_query_len,
                        max_seq_len=prefill_max_seq,
                        is_prefill=True,
                        query_start_loc_cpu=(
                            qsl_cpu_parent[num_decodes:] - num_decode_tokens
                            if qsl_cpu_parent is not None
                            else None
                        ),
                        seq_lens_cpu=pre_sl_slice,
                        tail_slots=meta_tail_slots,
                        tail_blk_table=t_bpt[num_decodes:] if t_bpt is not None else None,
                        has_spec_decode=has_spec,
                        use_local_tail=use_local,
                        local_tail_cap=local_tail_cap,
                        tail_sub_blk=tail_sub_blk,
                        tail_ring_pages=tail_ring_pages,
                        use_anchor_page_16=use_anchor16,
                        pos_offset=int(getattr(attn_metadata, "pos_offset", 0)),
                        positions=prefill_positions,
                        positions_cpu=prefill_positions_cpu,
                        kv_usage_ratio=getattr(attn_metadata, "kv_usage_ratio", None),
                        dequant_slab_tokens=int(
                            getattr(attn_metadata, "dequant_slab_tokens", _DEFAULT_DEQUANT_SLAB_TOKENS)
                        ),
                        causal=self._resolve_is_causal(layer, attn_metadata),
                        seq_keys=prefill_seq_keys,
                        live_seq_keys=full_live_skeys,
                    )
                    parent_sinks_done = getattr(attn_metadata, "_mkv_sinks_saved_layers", None)
                    if isinstance(parent_sinks_done, set):
                        with contextlib.suppress(Exception):
                            prefill_meta._mkv_sinks_saved_layers = parent_sinks_done  # type: ignore[attr-defined]
                    parent_pt_done = getattr(attn_metadata, "_mkv_prefill_tail_done_layers", None)
                    if isinstance(parent_pt_done, set):
                        with contextlib.suppress(Exception):
                            prefill_meta._mkv_prefill_tail_done_layers = parent_pt_done  # type: ignore[attr-defined]
                    # Forward mixed-batch prefill_rot slice from parent metadata
                    parent_rmap = getattr(attn_metadata, "_mkv_prefill_rot_by_layer", None)
                    if (
                        isinstance(parent_rmap, dict)
                        and layer is not None
                        and id(layer) in parent_rmap
                        and k is not None
                    ):
                        ent = parent_rmap.pop(id(layer))
                        rk_e, rv_e, kw_e, _, d_e, n_e = ent
                        off_p = num_decode_tokens - int(d_e)
                        k_pre_slice = k[num_decode_tokens:]
                        if (
                            off_p >= 0
                            and int(n_e) == N
                            and rk_e.shape[0] >= off_p + k_pre_slice.shape[0]
                        ):
                            prefill_meta._mkv_prefill_rot_by_layer = {  # type: ignore[attr-defined]
                                id(layer): (
                                    rk_e[off_p : off_p + k_pre_slice.shape[0]],
                                    rv_e[off_p : off_p + k_pre_slice.shape[0]],
                                    kw_e,
                                    int(k_pre_slice.data_ptr()),
                                    0,
                                    int(k_pre_slice.shape[0]),
                                )
                            }
                    if (
                        not is_kv_sharing
                        and self.sinks is None
                        and not _is_graph_capturing(q.device)
                        and attn_metadata.block_table.shape[1] > 0
                    ):
                        need_prot_b0 = True
                        if (
                            prefill_meta.query_start_loc_cpu is not None
                            and prefill_meta.seq_lens_cpu is not None
                        ):
                            pq_l = prefill_meta.query_start_loc_cpu.tolist()
                            ps_l = prefill_meta.seq_lens_cpu.tolist()
                            need_prot_b0 = any(
                                (pq_l[r + 1] - pq_l[r]) > 0
                                and 0 <= (int(ps_l[r]) - (pq_l[r + 1] - pq_l[r])) < NUM_EXACT_SINKS
                                for r in range(min(len(pq_l) - 1, len(ps_l)))
                            )
                        if need_prot_b0:
                            all_b0 = getattr(attn_metadata, "_mkv_all_blk0_set", None)
                            if all_b0 is None:
                                n_all_r = min(
                                    int(attn_metadata.seq_lens.shape[0]),
                                    int(attn_metadata.block_table.shape[0]),
                                )
                                is_swa_b0 = self.sliding_window is not None and self.sliding_window > 0
                                all_b0 = {
                                    int(b)
                                    for b in attn_metadata.block_table[:n_all_r, 0].tolist()
                                    if (int(b) > 0 if is_swa_b0 else int(b) >= 0)
                                }
                                with contextlib.suppress(Exception):
                                    attn_metadata._mkv_all_blk0_set = all_b0  # type: ignore[attr-defined]
                            with contextlib.suppress(Exception):
                                prefill_meta._mkv_protected_blk0s = all_b0  # type: ignore[attr-defined]
                    prefill_res = self._prefill_attention(
                        q[num_decode_tokens:],
                        (k[num_decode_tokens:] if k is not None else None),
                        (v[num_decode_tokens:] if v is not None else None),
                        kv_cache,
                        prefill_meta,
                        Pi,
                        centroids,
                        PiT,
                        layer=layer,
                        out_buf=attn_out[num_decode_tokens:],
                    )
                    if prefill_res is not attn_out[num_decode_tokens:]:
                        attn_out[num_decode_tokens:] = prefill_res

            if output_scale is not None:
                scale_t = torch.as_tensor(
                    output_scale, device=attn_out.device, dtype=torch.float32
                )
                if not _is_graph_capturing(attn_out.device):
                    if not bool((torch.isfinite(scale_t) & (scale_t > 0)).all().item()):
                        raise ValueError(
                            f"ManifoldKV requires finite output_scale > 0, got {output_scale!r}."
                        )
                scaled_out = attn_out.float() / scale_t
                if output.dtype in (
                    getattr(torch, "float8_e4m3fn", None),
                    getattr(torch, "float8_e5m2", None),
                    getattr(torch, "float8_e4m3fnuz", None),
                    getattr(torch, "float8_e5m2fnuz", None),
                ):
                    finfo = torch.finfo(output.dtype)
                    scaled_out = scaled_out.clamp(-finfo.max, finfo.max)
                attn_out = scaled_out.to(output.dtype)
            if out_view is None or attn_out is not out_view:
                if output.ndim == 3:
                    output[:N] = attn_out.to(output.dtype)
                else:
                    output[:N] = attn_out.reshape(N, self.num_heads * self.head_size).to(
                        output.dtype
                    )
            if N < output.shape[0]:
                output[N:].zero_()
            return output
        finally:
            if layer is not None:
                layer._mkv_prefill_rot = None
            rmap_fin = getattr(attn_metadata, "_mkv_prefill_rot_by_layer", None)
            if isinstance(rmap_fin, dict) and layer is not None:
                rmap_fin.pop(id(layer), None)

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
        out_buf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        kv_layer = self._resolve_kv_owner_layer(layer)
        owner_preset, owner_mp = self._resolve_owner_kv_params(kv_layer)
        eff_sinks = self._resolve_sinks_f32(layer, query.device)
        R = PiT if PiT is not None else Pi
        R_q = getattr(kv_layer, "_mkv_R_q", R) if kv_layer is not None else R
        R_k = getattr(kv_layer, "_mkv_R_k", R) if kv_layer is not None else R
        sink_k = getattr(kv_layer, "_mkv_sink_k", None) if kv_layer is not None else None
        sink_v = getattr(kv_layer, "_mkv_sink_v", None) if kv_layer is not None else None
        blk_to_sink = (
            getattr(kv_layer, "_mkv_blk_to_sink", None) if kv_layer is not None else None
        )
        tail_blk_table = getattr(attn_metadata, "tail_blk_table", None)
        tail_sub_blk = int(getattr(attn_metadata, "tail_sub_blk", _TAIL_SUB_BLK))
        use_anchor16 = self._is_anchor_page_16_cache(kv_cache, block_dim=1) and bool(
            getattr(attn_metadata, "use_anchor_page_16", True)
        )
        anchor_dc_slab = (
            getattr(kv_layer, "_mkv_anchor_dc_slab", None)
            if (kv_layer is not None and use_anchor16)
            else None
        )
        is_anchor_cache = (anchor_dc_slab is not None) and use_anchor16
        eff_adc = anchor_dc_slab if is_anchor_cache else None
        if is_anchor_cache or getattr(attn_metadata, "has_spec_decode", False):
            # P=16 Anchor-Page stores directly via manifold_anchor_page_store() +
            # anchor_dc_slab; stock vLLM spec-decode persists directly via do_kv_cache_update.
            tail_blk_table = None
        use_local_dec = bool(getattr(attn_metadata, "use_local_tail", False))
        tail_kv_buf = (
            getattr(kv_layer, "_mkv_local_tail_kv", None)
            if (kv_layer is not None and use_local_dec and tail_blk_table is not None)
            else None
        )
        # Never pass a local-tail slot table with tail_kv_buf=None (would be misread as
        # physical BlockPool block IDs!), and never invoke Triton tail kernels on CPU.
        if (
            (use_local_dec and tail_kv_buf is None)
            or not (query.is_cuda or getattr(query, "is_xpu", False))
            or not _HAVE_MANIFOLD_TRITON
        ):
            tail_blk_table = None
            tail_kv_buf = None
        carrier = self._resolve_dual_band_carrier(
            kv_layer,
            meta=(attn_metadata if isinstance(attn_metadata, ManifoldMetadata) else None),
            require_meta_contiguous=True,
        )
        pos_off = int(getattr(attn_metadata, "pos_offset", 0))
        # CRITICAL: R_v absorption is a property of THIS layer's own o_proj, NEVER the
        # KV-sharing target layer's! Target may have absorbed R_v into W_V/W_O while this
        # sharing layer has an unabsorbed o_proj and MUST run online `out_rot @ R_v^T`.
        absorbed_rv = is_absorbed_rv_enabled(layer)

        # 1. Update exact BF16 tail ring first when active (and seal any completed block into ctrl._pages)
        ctrl = getattr(kv_layer, "_mkv_nested_controller", None) if kv_layer is not None else None
        bp_done_set = getattr(attn_metadata, "_mkv_bp_tail_done_layers", None)
        bp_already_done = isinstance(bp_done_set, set) and layer is not None and id(layer) in bp_done_set
        is_true_kv_sharing_dec = self._kv_sharing_target_name(layer) is not None
        is_kv_none_dec = self._is_kv_sharing_layer(layer, key, value, check_kv_none=True)
        # If an owning layer entered decode with `key=None/value=None` WITHOUT having
        # updated tail via `do_kv_cache_update()`, bypass tail reads so stale/uninitialized
        # tail slots can never be read over write-through `kv_cache`!
        if (not bp_already_done) and is_kv_none_dec and (not is_true_kv_sharing_dec):
            tail_blk_table = None
            tail_kv_buf = None
        tail_updated_here = bp_already_done
        if (
            not bp_already_done
            and not is_kv_none_dec
            and tail_blk_table is not None
            and _is_tail_block_size_compatible(int(kv_cache.shape[1]), tail_sub_blk)
        ):
            sm_dec = getattr(attn_metadata, "slot_mapping", None)
            manifold_tail_update_and_flush(
                key=key,
                value=value,
                kv_cache=kv_cache,
                block_table=attn_metadata.block_table,
                seq_lens=attn_metadata.seq_lens,
                R_v=R,
                R_k=R_k,
                preset=self.preset,
                tail_blk_table=tail_blk_table,
                blk_to_sink=blk_to_sink,
                sink_k=sink_k,
                sink_v=sink_v,
                tail_kv_buf=tail_kv_buf,
                tail_sub_blk=tail_sub_blk,
                dual_band_carrier=carrier,
                pos_offset=pos_off,
                absorbed_rv=absorbed_rv,
                slot_mapping=(sm_dec[: key.shape[0]] if (sm_dec is not None and key is not None) else None),
                skip_sinks_blk0=(self.sinks is None),
            )
            tail_updated_here = True
            # CPU/non-Triton fallback when tail_update_and_flush returns early: keep existing sinks coherent
            if (
                self.sinks is None
                and blk_to_sink is not None
                and sink_k is not None
                and sink_v is not None
                and not (
                    _HAVE_MANIFOLD_TRITON
                    and (query.is_cuda or getattr(query, "is_xpu", False))
                    and (self.head_size & (self.head_size - 1)) == 0
                )
            ):
                k_eff_s = key
                if _is_dual_band_active(carrier):
                    pos_d_s = (attn_metadata.seq_lens[: key.shape[0]].to(device=key.device, dtype=torch.int64) - 1 + pos_off).clamp_min(0)
                    k_eff_s = _strip_dual_band_keys(key, pos_d_s, carrier)
                kr_fb, vr_fb = _rotate_kv_pair(k_eff_s, value, R_k, R, torch.float32, absorbed_rv=absorbed_rv)
                sm_fb = getattr(attn_metadata, "slot_mapping", None)
                if sm_fb is not None and sm_fb.shape[0] >= key.shape[0]:
                    manifold_update_existing_sinks(
                        kr_fb,
                        vr_fb,
                        sm_fb[: key.shape[0]],
                        attn_metadata.block_table[: key.shape[0]],
                        attn_metadata.seq_lens[: key.shape[0]],
                        blk_to_sink,
                        sink_k,
                        sink_v,
                        q_len=1,
                        block_size=kv_cache.shape[1],
                    )
        if (
            tail_updated_here
            and ctrl is not None
            and not _is_graph_capturing(query.device)
            and query.shape[0] > 0
        ):
            block_size_t = kv_cache.shape[1]
            B_seal = min(
                int(query.shape[0]),
                int(attn_metadata.seq_lens.shape[0]),
                int(attn_metadata.block_table.shape[0]),
            )
            sl_t = attn_metadata.seq_lens[:B_seal].tolist()
            bt_t = attn_metadata.block_table[:B_seal].tolist()
            is_swa_seal = self.sliding_window is not None and self.sliding_window > 0
            for b in range(B_seal):
                sl_b = int(sl_t[b])
                if sl_b > 0 and (sl_b % block_size_t) == 0:
                    lp_done = (sl_b // block_size_t) - 1
                    if 0 <= lp_done < len(bt_t[b]):
                        sealed_pid = int(bt_t[b][lp_done])
                        b0_s = int(bt_t[b][0]) if bt_t[b] else -1
                        own_b0 = b0_s if (b0_s > 0 if is_swa_seal else b0_s >= 0) else None
                        sealed_pair = (
                            self._read_tail_rot_for_req(
                                kv_cache, attn_metadata, b, 0, block_size_t, layer
                            )
                            if tail_sub_blk == block_size_t
                            else None
                        )
                        if sealed_pair is None and tail_sub_blk < block_size_t:
                            # e.g. block_size=128, tail_sub_blk=64: dequant full completed block
                            dk_b, dv_b = manifold_dequant_kv_slice(
                                kv_cache,
                                attn_metadata.block_table[b],
                                lp_done * block_size_t,
                                (lp_done + 1) * block_size_t,
                                self.head_size,
                                R,
                                owner_preset,
                                out_dtype=torch.float32,
                                rotated_space=True,
                            )
                            sealed_pair = (dk_b, dv_b)
                        if sealed_pair is not None:
                            sm_done = (
                                (torch.arange(block_size_t, device=query.device) < NUM_EXACT_SINKS)
                                if (lp_done == 0 and self.sinks is None)
                                else None
                            )
                            self._register_nested_page_from_kv(
                                layer,
                                ctrl,
                                sealed_pid,
                                sealed_pair[0],
                                sealed_pair[1],
                                num_blocks=kv_cache.shape[0],
                                already_rotated=True,
                                sink_mask=sm_done,
                                owner_blk0=own_b0,
                            )

        # 2. Live mixed-tier Manifold-Nested decode: ONLY enter when at least one page has
        # actually been demoted (`ctrl.num_demoted_pages > 0`); when 0 pages are demoted, stay
        # on the fast fused Triton `manifold_paged_decode_attention` kernel!
        if (
            ctrl is not None
            and ctrl.num_demoted_pages > 0
            and ctrl._pages
            and not _is_graph_capturing(query.device)
            and query.shape[0] > 0
        ):
            B_dec = min(
                int(query.shape[0]),
                int(attn_metadata.seq_lens.shape[0]),
                int(attn_metadata.block_table.shape[0]),
            )
            block_size = kv_cache.shape[1]
            sl_list = attn_metadata.seq_lens[:B_dec].tolist()
            bt_list = attn_metadata.block_table[:B_dec].tolist()
            staging = getattr(kv_layer, "_mkv_nested_staging", None) if kv_layer is not None else None
            self._reconcile_sink_map(kv_layer)
            sink_map = getattr(kv_layer, "_mkv_blk_to_sink_map", None) if kv_layer is not None else None
            on_gpu = query.is_cuda or getattr(query, "is_xpu", False)
            is_swa_dec = self.sliding_window is not None and self.sliding_window > 0
            min_dec_b0 = 1 if is_swa_dec else 0
            nested_reqs: list[
                tuple[
                    int,
                    list[Any],
                    list[int],
                    int,
                    torch.Tensor | None,
                    torch.Tensor | None,
                    torch.Tensor | None,
                    torch.Tensor | None,
                ]
            ] = []
            fallback_reqs: list[int] = []
            any_has_nested_page = False

            for b in range(B_dec):
                sl_b = int(sl_list[b])
                if sl_b <= 0:
                    nested_reqs.append((b, [], [], 0, None, None, None, None))
                    continue
                n_full = sl_b // block_size
                rem = sl_b % block_size
                if n_full > len(bt_list[b]):
                    fallback_reqs.append(b)
                    continue
                full_pids = [int(p) for p in bt_list[b][:n_full]]
                if any(p < 0 or p >= kv_cache.shape[0] for p in full_pids):
                    fallback_reqs.append(b)
                    continue
                if n_full > 0 and not ctrl.has_nested_pages_for(full_pids):
                    fallback_reqs.append(b)
                    continue
                # Verify full_pids ownership against req_blk0 (fail-closed cross-tenant isolation!):
                # NEVER destroy another request's or SWA's live demoted page by calling
                # ctrl.evict_page() on read — safely fall back to exact native kv_cache instead!
                page_owner_full = (
                    getattr(kv_layer, "_mkv_nested_page_owner", None)
                    if kv_layer is not None
                    else None
                )
                req_blk0_full = int(bt_list[b][0]) if bt_list[b] else -1
                if isinstance(page_owner_full, dict) and full_pids:
                    has_owner_mismatch = any(
                        page_owner_full.get(pid) is not None
                        and (req_blk0_full < min_dec_b0 or int(page_owner_full[pid]) != req_blk0_full)
                        for pid in full_pids
                    )
                    if has_owner_mismatch:
                        fallback_reqs.append(b)
                        continue
                pages_b = [ctrl.get_page(pid) for pid in full_pids]
                tiers_b = [ctrl.get_tier(pid) for pid in full_pids]
                # Route requests that have full pages with ZERO demoted pages to exact native
                # kv_cache (preserves exact giga_5b5b / giga_4b4b accuracy), while keeping
                # short <1-block requests (`pages_b == []`) in `nested_reqs` so their exact
                # unsealed staging tail is read cleanly!
                req_has_demoted = any(t != TIER_K4V4 for t in tiers_b)
                if pages_b and not req_has_demoted:
                    fallback_reqs.append(b)
                    continue
                if pages_b:
                    any_has_nested_page = True

                tail_k_rot: torch.Tensor | None = None
                tail_v_rot: torch.Tensor | None = None
                if rem > 0:
                    if n_full >= len(bt_list[b]):
                        fallback_reqs.append(b)
                        continue
                    tail_pid = int(bt_list[b][n_full])
                    if tail_pid < 0 or tail_pid >= kv_cache.shape[0]:
                        fallback_reqs.append(b)
                        continue
                    req_blk0 = req_blk0_full
                    got_tail = False
                    if (
                        (
                            tail_updated_here
                            or self._is_kv_sharing_layer(
                                layer, key, value, check_kv_none=True
                            )
                        )
                        and tail_blk_table is not None
                        and _is_tail_block_size_compatible(block_size, tail_sub_blk)
                        and on_gpu
                        and _HAVE_MANIFOLD_TRITON
                    ):
                        if tail_sub_blk == block_size:
                            tp = self._read_tail_rot_for_req(
                                kv_cache, attn_metadata, b, 0, rem, kv_layer
                            )
                            if tp is not None:
                                tail_k_rot, tail_v_rot = tp
                                got_tail = True
                        elif tail_sub_blk < block_size:
                            # B=128/256 with tail_sub_blk=64: dequant sealed prefix sub-blocks
                            # in `tail_pid` and overlay the active uncommitted tail sub-block!
                            t_row_1 = torch.tensor(
                                [tail_pid], device=kv_cache.device, dtype=torch.int32
                            )
                            tks, tvs = manifold_dequant_kv(
                                kv_cache,
                                t_row_1.unsqueeze(0),
                                torch.tensor(
                                    [rem], device=kv_cache.device, dtype=torch.int32
                                ),
                                self.head_size,
                                R,
                                owner_preset,
                                out_dtype=torch.float32,
                                rotated_space=True,
                            )
                            tk_comb, tv_comb = tks[0], tvs[0]
                            sub_rem = rem % tail_sub_blk
                            if sub_rem > 0:
                                tp = self._read_tail_rot_for_req(
                                    kv_cache, attn_metadata, b, 0, sub_rem, kv_layer
                                )
                                if tp is not None:
                                    tk_comb[rem - sub_rem : rem].copy_(tp[0].to(tk_comb.dtype))
                                    tv_comb[rem - sub_rem : rem].copy_(tp[1].to(tv_comb.dtype))
                            tail_k_rot, tail_v_rot = tk_comb, tv_comb
                            got_tail = True
                    if (
                        not got_tail
                        and isinstance(staging, dict)
                        and tail_pid in staging
                        and req_blk0 >= min_dec_b0
                        and staging[tail_pid].get("owner_blk0") is not None
                        and int(staging[tail_pid]["owner_blk0"]) == req_blk0
                        and int(staging[tail_pid]["block_size"]) == block_size
                        and (staging[tail_pid]["filled_mask"] & ((1 << rem) - 1)) == ((1 << rem) - 1)
                    ):
                        tail_k_rot = staging[tail_pid]["k_rot"][:rem]
                        tail_v_rot = staging[tail_pid]["v_rot"][:rem]
                        got_tail = True
                    if not got_tail and tail_pid in ctrl._pages:
                        page_owner = getattr(kv_layer, "_mkv_nested_page_owner", None) if kv_layer is not None else None
                        owner_ok = (
                            req_blk0 >= min_dec_b0
                            and isinstance(page_owner, dict)
                            and page_owner.get(tail_pid) is not None
                            and int(page_owner[tail_pid]) == req_blk0
                        )
                        if owner_ok:
                            p_tail = ctrl.get_page(tail_pid)
                            p_len = (
                                int(p_tail.plane0.length)
                                if hasattr(p_tail, "plane0")
                                else int(p_tail["k_codes0"].shape[0])
                            )
                            if p_len >= rem:
                                pages_b.append(p_tail)
                                tiers_b.append(ctrl.get_tier(tail_pid))
                                any_has_nested_page = True
                                got_tail = True
                    if not got_tail:
                        if is_anchor_cache and eff_adc is not None:
                            tk_dq, tv_dq = manifold_anchor_page_dequant_slice(
                                kv_cache,
                                attn_metadata.block_table[b],
                                n_full * block_size,
                                n_full * block_size + rem,
                                self.head_size,
                                R,
                                owner_preset,
                                eff_adc,
                                out_dtype=torch.float32,
                                rotated_space=True,
                                macro_period=owner_mp,
                            )
                            tail_k_rot, tail_v_rot = tk_dq, tv_dq
                        else:
                            t_row_1 = torch.tensor(
                                [tail_pid], device=kv_cache.device, dtype=torch.int32
                            )
                            tks, tvs = manifold_dequant_kv(
                                kv_cache,
                                t_row_1.unsqueeze(0),
                                torch.tensor([rem], device=kv_cache.device, dtype=torch.int32),
                                self.head_size,
                                R,
                                owner_preset,
                                out_dtype=torch.float32,
                                rotated_space=True,
                            )
                            tail_k_rot, tail_v_rot = tks[0], tvs[0]

                ex_sk: torch.Tensor | None = None
                ex_sv: torch.Tensor | None = None
                if (
                    sink_k is not None
                    and sink_v is not None
                    and len(bt_list[b]) > 0
                ):
                    blk0 = int(bt_list[b][0])
                    s_slot = -1
                    if isinstance(sink_map, dict) and blk0 >= 0:
                        s_slot = int(sink_map.get(blk0, -1))
                    elif blk_to_sink is not None and 0 <= blk0 < blk_to_sink.shape[0]:
                        s_slot = int(blk_to_sink[blk0].item())
                    if 0 <= s_slot < sink_k.shape[0]:
                        ns = min(NUM_EXACT_SINKS, sl_b)
                        ex_sk = sink_k[s_slot, :ns]
                        ex_sv = sink_v[s_slot, :ns]

                nested_reqs.append(
                    (b, pages_b, tiers_b, sl_b, tail_k_rot, tail_v_rot, ex_sk, ex_sv)
                )

            if any_has_nested_page and nested_reqs:
                out_nested = torch.zeros_like(query)
                for (
                    b,
                    pages_b,
                    tiers_b,
                    sl_b,
                    tk_rot,
                    tv_rot,
                    ex_sk,
                    ex_sv,
                ) in nested_reqs:
                    if sl_b <= 0:
                        continue
                    out_nested[b] = manifold_nested_decode_attention(
                        query[b],
                        pages_b,
                        tiers_b,
                        R,
                        self.scale,
                        R_q_mat=R_q,
                        dual_band_carrier=carrier,
                        pos_offset=pos_off,
                        absorbed_rv=absorbed_rv,
                        kv_len=sl_b,
                        tail_k_rot=tk_rot,
                        tail_v_rot=tv_rot,
                        exact_sink_k=ex_sk,
                        exact_sink_v=ex_sv,
                        sliding_window=self.sliding_window,
                        sinks=eff_sinks,
                    )
                if not fallback_reqs:
                    return out_nested
                fb_idx = torch.tensor(fallback_reqs, device=query.device, dtype=torch.int64)
                out_fb = manifold_paged_decode_attention(
                    query=query[fb_idx],
                    kv_cache=kv_cache,
                    block_table=attn_metadata.block_table[fb_idx],
                    seq_lens=attn_metadata.seq_lens[fb_idx],
                    R_mat=R,
                    preset=owner_preset,
                    scale=self.scale,
                    sliding_window=self.sliding_window,
                    sinks=eff_sinks,
                    max_seq_len=attn_metadata.max_seq_len,
                    R_q_mat=R_q,
                    exact_sink_k=sink_k,
                    exact_sink_v=sink_v,
                    blk_to_sink=blk_to_sink,
                    tail_blk_table=(
                        tail_blk_table[fb_idx] if tail_blk_table is not None else None
                    ),
                    tail_kv_buf=tail_kv_buf,
                    tail_sub_blk=tail_sub_blk,
                    anchor_dc_slab=eff_adc,
                    anchor_macro_period=owner_mp,
                    dual_band_carrier=carrier,
                    pos_offset=pos_off,
                    absorbed_rv=absorbed_rv,
                )
                out_nested[fb_idx] = out_fb
                return out_nested

        eff_out_buf = (
            out_buf
            if (
                out_buf is not None
                and out_buf.shape == query.shape
                and out_buf.dtype == query.dtype
                and out_buf.device == query.device
                and out_buf.is_contiguous()
            )
            else None
        )
        return manifold_paged_decode_attention(
            query=query,
            kv_cache=kv_cache,
            block_table=attn_metadata.block_table,
            seq_lens=attn_metadata.seq_lens,
            R_mat=R,
            preset=owner_preset,
            scale=self.scale,
            sliding_window=self.sliding_window,
            sinks=eff_sinks,
            out=eff_out_buf,
            max_seq_len=attn_metadata.max_seq_len,
            R_q_mat=R_q,
            exact_sink_k=sink_k,
            exact_sink_v=sink_v,
            blk_to_sink=blk_to_sink,
            tail_blk_table=tail_blk_table,
            tail_kv_buf=tail_kv_buf,
            tail_sub_blk=tail_sub_blk,
            anchor_dc_slab=eff_adc,
            anchor_macro_period=owner_mp,
            dual_band_carrier=carrier,
            pos_offset=pos_off,
            absorbed_rv=absorbed_rv,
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
        kv_chunk_tokens: int = _DEFAULT_DEQUANT_SLAB_TOKENS,
        q_chunk_tokens: int = 256,
        layer: Any = None,
        attn_metadata: TurboQuantMetadata | None = None,
        req_idx: int = 0,
        cur_k: torch.Tensor | None = None,
        cur_v: torch.Tensor | None = None,
        cur_rot: tuple[torch.Tensor, torch.Tensor] | None = None,
        kv_layer: Any = None,
        causal: bool = True,
    ) -> torch.Tensor:
        """True O(slab)-memory tiled online-softmax chunk-and-merge attention.

        Never materializes full `kv_len` (e.g. 1M ctx) in BF16/FP32: each history slab
        is strictly capped to `resolve_dequant_slab_tokens(...)` (`<= 4096` tokens) and
        merged via exact FP32 online softmax `(m_all, l_all, acc_all)`.
        """
        device = qr.device
        Hq, D = self.num_heads, self.head_size
        Hk, G = self.num_kv_heads, self.num_kv_groups
        block_size = kv_cache.shape[1]
        sw = (
            self.sliding_window
            if (self.sliding_window is not None and self.sliding_window > 0)
            else 0
        )
        if device.type in ("cuda", "xpu"):
            work_dtype = (
                qr.dtype
                if qr.dtype in (torch.float16, torch.bfloat16)
                else (torch.bfloat16 if _device_supports_bf16(device) else torch.float16)
            )
        else:
            work_dtype = torch.float32
        eff_kv_layer = kv_layer if kv_layer is not None else self._resolve_kv_owner_layer(layer)
        owner_preset, owner_mp = self._resolve_owner_kv_params(eff_kv_layer)
        eff_sinks = self._resolve_sinks_f32(layer, device)
        R_q = getattr(eff_kv_layer, "_mkv_R_q", R) if eff_kv_layer is not None else R
        R_k = getattr(eff_kv_layer, "_mkv_R_k", R) if eff_kv_layer is not None else R
        sink_k = getattr(eff_kv_layer, "_mkv_sink_k", None) if eff_kv_layer is not None else None
        sink_v = getattr(eff_kv_layer, "_mkv_sink_v", None) if eff_kv_layer is not None else None
        blk_to_sink = (
            getattr(eff_kv_layer, "_mkv_blk_to_sink", None) if eff_kv_layer is not None else None
        )
        use_anchor16 = self._is_anchor_page_16_cache(kv_cache, block_dim=1) and (
            attn_metadata is None or bool(getattr(attn_metadata, "use_anchor_page_16", True))
        )
        anchor_dc_slab = (
            getattr(eff_kv_layer, "_mkv_anchor_dc_slab", None)
            if (eff_kv_layer is not None and use_anchor16)
            else None
        )
        is_anchor_cache = (anchor_dc_slab is not None) and use_anchor16
        eff_adc = anchor_dc_slab if is_anchor_cache else None
        meta_slab = (
            int(getattr(attn_metadata, "dequant_slab_tokens", 0) or 0)
            if attn_metadata is not None
            else 0
        )
        slab_tokens = resolve_dequant_slab_tokens(
            max_num_batched_tokens=(meta_slab if meta_slab > 0 else None),
            block_size=block_size,
            requested=kv_chunk_tokens,
            num_kv_heads=Hk,
            head_size=D,
        )

        in_rot_space = k_source is None
        carrier = (
            self._resolve_dual_band_carrier(
                eff_kv_layer,
                meta=(attn_metadata if isinstance(attn_metadata, ManifoldMetadata) else None),
                require_meta_contiguous=True,
            )
            if in_rot_space
            else None
        )
        pos_off = int(getattr(attn_metadata, "pos_offset", 0)) if attn_metadata is not None else 0
        absorbed_rv = is_absorbed_rv_enabled(layer) if in_rot_space else False
        # For KV-sharing layers (`cur_k is None or cur_v is None` with no `cur_rot`),
        # ALL `kv_len` tokens are already resident in the target's shared `kv_cache`.
        cached_len = (
            kv_len
            if (in_rot_space and cur_rot is None and (cur_k is None or cur_v is None))
            else max(0, kv_len - q_len)
        )

        cur_k_rot_buf: torch.Tensor | None = None
        cur_v_rot_buf: torch.Tensor | None = None
        if in_rot_space:
            if work_dtype in (torch.bfloat16, torch.float16) and qr.dtype != torch.float32:
                R_q_work = (
                    getattr(eff_kv_layer, "_mkv_R_q_bf16", None)
                    if (eff_kv_layer is not None and work_dtype == torch.bfloat16)
                    else None
                )
                if R_q_work is None:
                    R_q_work = R_q.to(device=device, dtype=work_dtype)
                q_grouped = (
                    torch.matmul(qr.to(work_dtype), R_q_work)
                    .transpose(0, 1)
                    .view(Hk, G, q_len, D)
                )
            else:
                q_eff = torch.matmul(
                    qr.float(), R_q.to(device=device, dtype=torch.float32)
                )
                q_grouped = q_eff.to(work_dtype).transpose(0, 1).view(Hk, G, q_len, D)
                del q_eff
            if cur_rot is not None:
                cur_k_rot_buf = cur_rot[0].to(device=device, dtype=work_dtype)
                cur_v_rot_buf = cur_rot[1].to(device=device, dtype=work_dtype)
            elif cur_k is not None and cur_v is not None and q_len > 0:
                cur_k_eff = cur_k
                if _is_dual_band_active(carrier):
                    pos_cur = (
                        torch.arange(
                            kv_len - q_len + pos_off,
                            kv_len + pos_off,
                            device=device,
                            dtype=torch.int64,
                        ).clamp_min(0)
                    )
                    cur_k_eff = _strip_dual_band_keys(cur_k, pos_cur, carrier)
                cur_k_rot_buf = torch.matmul(
                    cur_k_eff.float(), R_k.to(device=device, dtype=torch.float32)
                ).to(work_dtype)
                cur_v_rot_buf = (
                    cur_v.to(work_dtype)
                    if absorbed_rv
                    else torch.matmul(
                        cur_v.float(), R.to(device=device, dtype=torch.float32)
                    ).to(work_dtype)
                )
        else:
            q_grouped = qr.to(work_dtype).transpose(0, 1).view(Hk, G, q_len, D)
        kv_start_global = max(0, kv_len - q_len - sw + 1) if sw > 0 else 0

        if eff_sinks is not None:
            m_all = (
                eff_sinks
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

        can_triton_unpack = (
            in_rot_space
            and _is_scratch_prefill_enabled()
            and _HAVE_MANIFOLD_TRITON
            and (device.type in ("cuda", "xpu"))
            and (D & (D - 1)) == 0
            and (block_size % 16 == 0)
        )
        if can_triton_unpack and D > 256:
            slab_tokens = min(slab_tokens, 512)
        q_chunk_tokens = max(
            16,
            min(
                int(q_chunk_tokens),
                (8 * 1024 * 1024) // max(1, Hq * max(1, slab_tokens)),
            ),
        )

        for ks in range(kv_start_global, kv_len, slab_tokens):
            ke = min(ks + slab_tokens, kv_len)
            if not in_rot_space:
                assert k_source is not None and v_source is not None
                k_chunk = k_source[ks:ke]
                v_chunk = v_source[ks:ke]
            else:
                h_hi = min(ke, cached_len)
                k_parts: list[torch.Tensor] = []
                v_parts: list[torch.Tensor] = []
                if ks < h_hi:
                    h_len = h_hi - ks
                    if can_triton_unpack:
                        kh_s, vh_s = _get_scratch_kv(
                            device,
                            h_len,
                            Hk,
                            D,
                            max_slab_tokens=slab_tokens,
                            dtype=work_dtype,
                        )
                        manifold_unpack_paged_to_bf16(
                            kv_cache=kv_cache,
                            block_table_row=block_table_row,
                            kv_len=h_len,
                            head_dim=D,
                            preset=owner_preset,
                            k_out=kh_s,
                            v_out=vh_s,
                            sink_k=sink_k,
                            sink_v=sink_v,
                            blk_to_sink=blk_to_sink,
                            start_pos=ks,
                            anchor_dc_slab=eff_adc,
                            anchor_macro_period=owner_mp,
                        )
                    elif is_anchor_cache and eff_adc is not None:
                        kh_s, vh_s = manifold_anchor_page_dequant_slice(
                            kv_cache,
                            block_table_row,
                            ks,
                            h_hi,
                            D,
                            R,
                            owner_preset,
                            eff_adc,
                            out_dtype=work_dtype,
                            sink_k=sink_k,
                            sink_v=sink_v,
                            blk_to_sink=blk_to_sink,
                            rotated_space=True,
                            macro_period=owner_mp,
                        )
                    else:
                        kh_s, vh_s = manifold_dequant_kv_slice(
                            kv_cache,
                            block_table_row,
                            ks,
                            h_hi,
                            D,
                            R,
                            owner_preset,
                            out_dtype=work_dtype,
                            sink_k=sink_k,
                            sink_v=sink_v,
                            blk_to_sink=blk_to_sink,
                            rotated_space=True,
                        )
                    if not is_anchor_cache:
                        self._overlay_bp_tail(
                            kv_cache,
                            attn_metadata,
                            req_idx,
                            cached_len,
                            kh_s,
                            vh_s,
                            layer=eff_kv_layer,
                            slab_start=ks,
                            use_cur_slot=(
                                cur_rot is None and (cur_k is None or cur_v is None)
                            ),
                        )
                    k_parts.append(kh_s)
                    v_parts.append(vh_s)
                c_lo = max(ks, cached_len)
                if c_lo < ke:
                    if cur_k_rot_buf is not None and cur_v_rot_buf is not None:
                        c_base = kv_len - q_len
                        k_parts.append(cur_k_rot_buf[c_lo - c_base : ke - c_base])
                        v_parts.append(cur_v_rot_buf[c_lo - c_base : ke - c_base])
                    elif is_anchor_cache and eff_adc is not None:
                        kc_s, vc_s = manifold_anchor_page_dequant_slice(
                            kv_cache,
                            block_table_row,
                            c_lo,
                            ke,
                            D,
                            R,
                            owner_preset,
                            eff_adc,
                            out_dtype=work_dtype,
                            sink_k=sink_k,
                            sink_v=sink_v,
                            blk_to_sink=blk_to_sink,
                            rotated_space=True,
                            macro_period=owner_mp,
                        )
                        k_parts.append(kc_s)
                        v_parts.append(vc_s)
                    else:
                        kc_s, vc_s = manifold_dequant_kv_slice(
                            kv_cache,
                            block_table_row,
                            c_lo,
                            ke,
                            D,
                            R,
                            owner_preset,
                            out_dtype=work_dtype,
                            sink_k=sink_k,
                            sink_v=sink_v,
                            blk_to_sink=blk_to_sink,
                            rotated_space=True,
                        )
                        k_parts.append(kc_s)
                        v_parts.append(vc_s)
                if not k_parts:
                    continue
                k_chunk = k_parts[0] if len(k_parts) == 1 else torch.cat(k_parts, dim=0)
                v_chunk = v_parts[0] if len(v_parts) == 1 else torch.cat(v_parts, dim=0)

            kc_t = (
                k_chunk
                .to(work_dtype)
                .transpose(0, 1)
                .transpose(1, 2)
                .contiguous()
            )
            vc_t = v_chunk.to(work_dtype).transpose(0, 1).contiguous()
            k_pos = torch.arange(ks, ke, device=device)

            for qs in range(0, q_len, q_chunk_tokens):
                qe = min(qs + q_chunk_tokens, q_len)
                if causal and (kv_len - q_len + qe - 1 < ks):
                    continue
                if sw > 0 and (ke - 1) < (kv_len - q_len + qs - sw + 1):
                    continue
                if (not causal) and sw > 0 and ks > (kv_len - q_len + qe - 1 + sw - 1):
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
                if _is_dual_band_active(carrier) and carrier is not None:
                    dz_db = (
                        dual_band_carrier_logit_addback_heads(
                            qr[qs:qe], carrier, ks + pos_off, ke - ks
                        )
                        .transpose(0, 1)
                        .view(Hk, G, qc_len, ke - ks)
                    )
                    logits = logits + dz_db * self.scale
                if causal:
                    if not (sw <= 0 and (ke - 1) <= (kv_len - q_len + qs)):
                        mask = k_pos[None, :] <= q_pos[:, None]
                        if sw > 0:
                            mask = mask & (k_pos[None, :] >= (q_pos[:, None] - sw + 1))
                        logits = logits.masked_fill(
                            ~mask.view(1, 1, qc_len, ke - ks), float("-inf")
                        )
                elif sw > 0:
                    mask = (k_pos[None, :] >= (q_pos[:, None] - sw + 1)) & (
                        k_pos[None, :] <= (q_pos[:, None] + sw - 1)
                    )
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

        acc_all.div_(l_all.clamp(min=1e-12).unsqueeze(-1))
        del l_all, m_all, q_grouped
        out = acc_all.reshape(Hq, q_len, D).transpose(0, 1)
        if in_rot_space and not absorbed_rv:
            if work_dtype in (torch.bfloat16, torch.float16) and qr.dtype != torch.float32:
                R_vT_w = (
                    getattr(eff_kv_layer, "_mkv_R_vT_bf16", None)
                    if (eff_kv_layer is not None and work_dtype == torch.bfloat16)
                    else None
                )
                if R_vT_w is None:
                    R_vT_w = _cast_r_t(R, device, work_dtype)
                out_unrot = torch.empty((q_len, Hq, D), device=device, dtype=qr.dtype)
                for qs in range(0, q_len, 512):
                    qe = min(qs + 512, q_len)
                    out_unrot[qs:qe] = torch.matmul(out[qs:qe].to(work_dtype), R_vT_w).to(qr.dtype)
            else:
                R_vT_f32 = R.to(device=device, dtype=torch.float32).T.contiguous()
                out_unrot = torch.empty((q_len, Hq, D), device=device, dtype=qr.dtype)
                for qs in range(0, q_len, 512):
                    qe = min(qs + 512, q_len)
                    out_unrot[qs:qe] = torch.matmul(out[qs:qe], R_vT_f32).to(qr.dtype)
            del acc_all, out
            return out_unrot
        return out.to(qr.dtype)

    def _prefill_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        kv_cache: torch.Tensor,
        attn_metadata: TurboQuantMetadata,
        Pi: torch.Tensor,
        centroids: torch.Tensor,
        PiT: torch.Tensor | None = None,
        layer: Any = None,
        out_buf: torch.Tensor | None = None,
    ) -> torch.Tensor:
        N, Hq, D = query.shape
        Hk = self.num_kv_heads
        has_kv = not self._is_kv_sharing_layer(layer, key, value, check_kv_none=True)
        is_causal = self._resolve_is_causal(layer, attn_metadata)
        kv_layer = self._resolve_kv_owner_layer(layer)
        owner_preset, owner_mp = self._resolve_owner_kv_params(kv_layer)
        eff_sinks = self._resolve_sinks_f32(layer, query.device)
        R = PiT if PiT is not None else Pi
        R_q = getattr(kv_layer, "_mkv_R_q", R) if kv_layer is not None else R

        tail_sub_blk = int(getattr(attn_metadata, "tail_sub_blk", _TAIL_SUB_BLK))
        tail_ring_pages = int(getattr(attn_metadata, "tail_ring_pages", 1))
        use_anchor16 = self._is_anchor_page_16_cache(kv_cache, block_dim=1) and bool(
            getattr(attn_metadata, "use_anchor_page_16", True)
        )
        anchor_dc_slab = (
            getattr(kv_layer, "_mkv_anchor_dc_slab", None)
            if (kv_layer is not None and use_anchor16)
            else None
        )
        is_anchor_cache = (anchor_dc_slab is not None) and use_anchor16
        eff_adc = anchor_dc_slab if is_anchor_cache else None
        carrier = self._resolve_dual_band_carrier(
            kv_layer,
            meta=(attn_metadata if isinstance(attn_metadata, ManifoldMetadata) else None),
            require_meta_contiguous=True,
        )
        pos_off = int(getattr(attn_metadata, "pos_offset", 0))
        absorbed_rv = is_absorbed_rv_enabled(layer)

        # Pure-GPU zero-host-sync fast path for UNIFORM_BATCH CUDA graph capture
        # (2 <= q_len <= 20 on B>=64, <= 16 on P=16, strictly < sub_blk for inline-DC).
        # Must execute BEFORE any .tolist()/.item() host transfers on CUDA metadata tensors!
        u_qlen_cg = int(getattr(attn_metadata, "uniform_query_len", 0))
        sub_blk_cg = (
            _ANCHOR_PAGE_SIZE
            if is_anchor_cache
            else dc_subblock_size(int(kv_cache.shape[1]))
        )
        max_u_qlen_cg = (
            _ANCHOR_PAGE_SIZE
            if is_anchor_cache
            else min(_MAX_UNIFORM_VERIFY_QLEN, max(1, sub_blk_cg - 1))
        )
        if _is_graph_capturing(query.device) and N > 0:
            eff_q_cg = (
                u_qlen_cg
                if 1 <= u_qlen_cg <= max_u_qlen_cg
                else max(
                    1,
                    min(
                        max_u_qlen_cg,
                        int(getattr(attn_metadata, "max_query_len", 1) or 1),
                    ),
                )
            )
            num_reqs_cg = min(
                int(attn_metadata.seq_lens.shape[0]),
                int(attn_metadata.block_table.shape[0]),
                N // eff_q_cg,
            )
            n_act_cg = num_reqs_cg * eff_q_cg
            if num_reqs_cg <= 0:
                return (
                    out_buf.fill_(0)
                    if (out_buf is not None and out_buf.shape == (N, Hq, D))
                    else torch.zeros((N, Hq, D), device=query.device, dtype=query.dtype)
                )
            R_k_cg = getattr(kv_layer, "_mkv_R_k", R) if kv_layer is not None else R
            sink_k_cg = getattr(kv_layer, "_mkv_sink_k", None) if kv_layer is not None else None
            sink_v_cg = getattr(kv_layer, "_mkv_sink_v", None) if kv_layer is not None else None
            blk_to_sink_cg = getattr(kv_layer, "_mkv_blk_to_sink", None) if kv_layer is not None else None
            has_spec_cg = bool(getattr(attn_metadata, "has_spec_decode", False))
            t_bpt_cg = (
                None
                if (
                    is_anchor_cache
                    or has_spec_cg
                    or tail_ring_pages < 2
                    or not _is_tail_block_size_compatible(int(kv_cache.shape[1]), tail_sub_blk)
                )
                else getattr(attn_metadata, "tail_blk_table", None)
            )
            use_local_cg = bool(getattr(attn_metadata, "use_local_tail", False))
            tail_kv_cg = (
                getattr(kv_layer, "_mkv_local_tail_kv", None)
                if (kv_layer is not None and use_local_cg and t_bpt_cg is not None)
                else None
            )
            if (
                (use_local_cg and tail_kv_cg is None)
                or not (query.is_cuda or getattr(query, "is_xpu", False))
                or not _HAVE_MANIFOLD_TRITON
            ):
                t_bpt_cg = None
                tail_kv_cg = None
            eff_ring_cg = tail_ring_pages
            if (
                has_kv
                and key is not None
                and value is not None
                and t_bpt_cg is not None
                and kv_cache.shape[1] >= tail_sub_blk
                and eff_ring_cg >= 2
                and eff_q_cg >= 2
            ):
                manifold_tail_write_verify(
                    key=key[:n_act_cg].view(num_reqs_cg, eff_q_cg, Hk, D),
                    value=value[:n_act_cg].view(num_reqs_cg, eff_q_cg, Hk, D),
                    kv_cache=kv_cache,
                    block_table=attn_metadata.block_table[:num_reqs_cg],
                    seq_lens=attn_metadata.seq_lens[:num_reqs_cg],
                    R_v=R,
                    R_k=R_k_cg,
                    tail_blk_table=t_bpt_cg[:num_reqs_cg],
                    blk_to_sink=blk_to_sink_cg,
                    sink_k=sink_k_cg,
                    sink_v=sink_v_cg,
                    tail_kv_buf=tail_kv_cg,
                    tail_sub_blk=tail_sub_blk,
                    tail_ring_pages=eff_ring_cg,
                    dual_band_carrier=carrier,
                    pos_offset=pos_off,
                    absorbed_rv=absorbed_rv,
                    slot_mapping=(
                        attn_metadata.slot_mapping[:n_act_cg]
                        if getattr(attn_metadata, "slot_mapping", None) is not None
                        else None
                    ),
                )
            out_cg = manifold_paged_batched_verify_attention(
                query=query[:n_act_cg].view(num_reqs_cg, eff_q_cg, Hq, D),
                kv_cache=kv_cache,
                block_table=attn_metadata.block_table[:num_reqs_cg],
                seq_lens=attn_metadata.seq_lens[:num_reqs_cg],
                R_mat=R,
                preset=owner_preset,
                scale=self.scale,
                sliding_window=self.sliding_window,
                sinks=eff_sinks,
                max_seq_len=attn_metadata.max_seq_len,
                R_q_mat=R_q,
                exact_sink_k=sink_k_cg,
                exact_sink_v=sink_v_cg,
                blk_to_sink=blk_to_sink_cg,
                tail_blk_table=t_bpt_cg[:num_reqs_cg] if t_bpt_cg is not None else None,
                tail_kv_buf=tail_kv_cg,
                tail_sub_blk=tail_sub_blk,
                tail_ring_pages=eff_ring_cg,
                anchor_dc_slab=eff_adc,
                anchor_macro_period=owner_mp,
                dual_band_carrier=carrier,
                pos_offset=pos_off,
                absorbed_rv=absorbed_rv,
                causal=is_causal,
            ).reshape(n_act_cg, Hq, D)
            if n_act_cg == N:
                return out_cg
            out_full = (
                out_buf
                if (out_buf is not None and out_buf.shape == (N, Hq, D) and out_buf.dtype == query.dtype)
                else torch.zeros((N, Hq, D), device=query.device, dtype=query.dtype)
            )
            out_full[:n_act_cg].copy_(out_cg)
            out_full[n_act_cg:].zero_()
            return out_full

        # Eager / piecewise CUDA-graph zero-sync UNIFORM_BATCH verify fast path
        # (avoids GPU->CPU .tolist() sync on query_start_loc/seq_lens/block_table).
        has_spec_fast = bool(getattr(attn_metadata, "has_spec_decode", False))
        t_bpt_pre_fast = (
            None
            if (
                is_anchor_cache
                or has_spec_fast
                or not _is_tail_block_size_compatible(int(kv_cache.shape[1]), tail_sub_blk)
            )
            else getattr(attn_metadata, "tail_blk_table", None)
        )
        sl_cpu_fast = getattr(attn_metadata, "seq_lens_cpu", None)
        if sl_cpu_fast is not None and sl_cpu_fast.numel() > 0:
            all_gt_u_fast = int(sl_cpu_fast.min().item()) >= (
                u_qlen_cg + (NUM_EXACT_SINKS if (has_kv and self.sinks is None) else 1)
            )
        elif (not has_kv) or (self.sinks is not None):
            all_gt_u_fast = True
        else:
            all_gt_u_fast = bool(getattr(attn_metadata, "_mkv_all_past_sinks", has_spec_fast))
        if (
            not _is_graph_capturing(query.device)
            and N > 0
            and 2 <= u_qlen_cg <= max_u_qlen_cg
            and (has_spec_fast or not has_kv)
            and (attn_metadata.max_query_len < attn_metadata.max_seq_len or not has_kv)
            and all_gt_u_fast
            and (t_bpt_pre_fast is None or has_spec_fast or not has_kv)
            and attn_metadata.seq_lens.shape[0] > 0
            and attn_metadata.block_table.shape[0] >= attn_metadata.seq_lens.shape[0]
            and N == int(attn_metadata.seq_lens.shape[0]) * u_qlen_cg
        ):
            if has_kv and layer is not None:
                layer._mkv_prefill_rot = None
            num_reqs_f = int(attn_metadata.seq_lens.shape[0])
            R_k_f = getattr(kv_layer, "_mkv_R_k", R) if kv_layer is not None else R
            sink_k_f = getattr(kv_layer, "_mkv_sink_k", None) if kv_layer is not None else None
            sink_v_f = getattr(kv_layer, "_mkv_sink_v", None) if kv_layer is not None else None
            blk_to_sink_f = getattr(kv_layer, "_mkv_blk_to_sink", None) if kv_layer is not None else None
            use_local_f = bool(getattr(attn_metadata, "use_local_tail", False))
            tail_kv_f = (
                getattr(kv_layer, "_mkv_local_tail_kv", None)
                if (kv_layer is not None and use_local_f and t_bpt_pre_fast is not None)
                else None
            )
            if (
                (use_local_f and tail_kv_f is None)
                or not (query.is_cuda or getattr(query, "is_xpu", False))
                or not _HAVE_MANIFOLD_TRITON
            ):
                t_bpt_pre_fast = None
                tail_kv_f = None
            use_verify_tail_f = (
                has_kv
                and key is not None
                and value is not None
                and t_bpt_pre_fast is not None
                and tail_ring_pages >= 2
                and not has_spec_fast
            )
            is_true_kv_sharing_f = self._kv_sharing_target_name(layer) is not None
            pt_done_f = getattr(attn_metadata, "_mkv_prefill_tail_done_layers", None)
            bp_done_f = getattr(attn_metadata, "_mkv_bp_tail_done_layers", None)
            tail_written_f = layer is not None and (
                (isinstance(pt_done_f, set) and id(layer) in pt_done_f)
                or (isinstance(bp_done_f, set) and id(layer) in bp_done_f)
            )
            read_verify_tail_f = use_verify_tail_f or (
                (not has_kv)
                and (is_true_kv_sharing_f or tail_written_f)
                and t_bpt_pre_fast is not None
                and not has_spec_fast
            )
            tail_from_prefill_f = isinstance(pt_done_f, set) and (
                (layer is not None and id(layer) in pt_done_f)
                or (kv_layer is not None and id(kv_layer) in pt_done_f)
            )
            eff_verify_ring_f = (
                1 if ((not use_verify_tail_f) and tail_from_prefill_f) else tail_ring_pages
            )
            if use_verify_tail_f:
                assert t_bpt_pre_fast is not None and key is not None and value is not None
                manifold_tail_write_verify(
                    key=key.view(num_reqs_f, u_qlen_cg, Hk, D),
                    value=value.view(num_reqs_f, u_qlen_cg, Hk, D),
                    kv_cache=kv_cache,
                    block_table=attn_metadata.block_table[:num_reqs_f],
                    seq_lens=attn_metadata.seq_lens[:num_reqs_f],
                    R_v=R,
                    R_k=R_k_f,
                    tail_blk_table=t_bpt_pre_fast[:num_reqs_f],
                    blk_to_sink=blk_to_sink_f,
                    sink_k=sink_k_f,
                    sink_v=sink_v_f,
                    tail_kv_buf=tail_kv_f,
                    tail_sub_blk=tail_sub_blk,
                    tail_ring_pages=tail_ring_pages,
                    dual_band_carrier=carrier,
                    pos_offset=pos_off,
                    absorbed_rv=absorbed_rv,
                    slot_mapping=(
                        attn_metadata.slot_mapping[:N]
                        if getattr(attn_metadata, "slot_mapping", None) is not None
                        else None
                    ),
                )
            return manifold_paged_batched_verify_attention(
                query=query.view(num_reqs_f, u_qlen_cg, Hq, D),
                kv_cache=kv_cache,
                block_table=attn_metadata.block_table[:num_reqs_f],
                seq_lens=attn_metadata.seq_lens[:num_reqs_f],
                R_mat=R,
                preset=owner_preset,
                scale=self.scale,
                sliding_window=self.sliding_window,
                sinks=eff_sinks,
                max_seq_len=attn_metadata.max_seq_len,
                R_q_mat=R_q,
                exact_sink_k=sink_k_f,
                exact_sink_v=sink_v_f,
                blk_to_sink=blk_to_sink_f,
                tail_blk_table=(
                    t_bpt_pre_fast[:num_reqs_f]
                    if (read_verify_tail_f and t_bpt_pre_fast is not None)
                    else None
                ),
                tail_kv_buf=tail_kv_f if read_verify_tail_f else None,
                tail_sub_blk=tail_sub_blk,
                tail_ring_pages=eff_verify_ring_f,
                anchor_dc_slab=eff_adc,
                anchor_macro_period=owner_mp,
                dual_band_carrier=carrier,
                pos_offset=pos_off,
                absorbed_rv=absorbed_rv,
                causal=is_causal,
            ).reshape(N, Hq, D)

        qsl = (
            attn_metadata.query_start_loc_cpu.tolist()
            if attn_metadata.query_start_loc_cpu is not None
            else attn_metadata.query_start_loc.tolist()
        )
        seq_lens_list = (
            self._exact_seq_lens_list(attn_metadata)
            if isinstance(attn_metadata, ManifoldMetadata)
            else attn_metadata.seq_lens.tolist()
        )
        num_reqs = min(len(qsl) - 1, len(seq_lens_list))

        prefill_rot: tuple[torch.Tensor, torch.Tensor] | None = None
        if has_kv and layer is not None:
            layer._mkv_prefill_rot = None
            rmap_pre = getattr(attn_metadata, "_mkv_prefill_rot_by_layer", None)
            if isinstance(rmap_pre, dict) and id(layer) in rmap_pre:
                rk_p, rv_p, kw_p, kptr_p, _, _ = rmap_pre.pop(id(layer))
                # Verify live weakref (zero pointer-ABA!) + exact data_ptr & length match
                if (
                    key is not None
                    and kw_p() is not None
                    and kptr_p == int(key.data_ptr())
                    and rk_p.shape[0] == N
                ):
                    prefill_rot = (rk_p, rv_p)

        blk0_list = getattr(attn_metadata, "_mkv_blk0_list", None)
        t_bpt_pre_check = (
            None
            if (
                is_anchor_cache
                or getattr(attn_metadata, "has_spec_decode", False)
                or not _is_tail_block_size_compatible(int(kv_cache.shape[1]), tail_sub_blk)
            )
            else getattr(attn_metadata, "tail_blk_table", None)
        )
        sinks_saved_set = getattr(attn_metadata, "_mkv_sinks_saved_layers", None)
        sinks_already_saved = (
            isinstance(sinks_saved_set, set)
            and layer is not None
            and id(layer) in sinks_saved_set
        )
        any_need_sink_save = (
            not sinks_already_saved
            and has_kv
            and key is not None
            and value is not None
            and self.sinks is None
            and layer is not None
            and getattr(layer, "_mkv_sink_k", None) is not None
            and attn_metadata.block_table.shape[1] > 0
            and any(
                (qsl[r + 1] - qsl[r]) > 0
                and 0 <= (seq_lens_list[r] - (qsl[r + 1] - qsl[r])) < NUM_EXACT_SINKS
                for r in range(num_reqs)
            )
        )
        if blk0_list is None and num_reqs > 0 and any_need_sink_save:
            blk0_list = attn_metadata.block_table[:num_reqs, 0].tolist()
            with contextlib.suppress(Exception):
                attn_metadata._mkv_blk0_list = blk0_list  # type: ignore[attr-defined]

        if any_need_sink_save:
            assert key is not None and value is not None and layer is not None
            self._reconcile_sink_map(layer)
            prot_extra = getattr(attn_metadata, "_mkv_protected_blk0s", None)
            protected_blk0s: set[int] = set(prot_extra) if prot_extra is not None else set()
            is_swa_sink = self.sliding_window is not None and self.sliding_window > 0
            if blk0_list is not None:
                for b0_i in blk0_list:
                    if (int(b0_i) > 0) if is_swa_sink else (int(b0_i) >= 0):
                        protected_blk0s.add(int(b0_i))
            self._touch_active_sinks(layer, protected_blk0s)
            sink_map_pre = getattr(layer, "_mkv_blk_to_sink_map", None)
            sm_pre = getattr(attn_metadata, "slot_mapping", None)
            cand_sink_reqs: list[tuple[int, int, int, int, int]] = []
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
                        cand_sink_reqs.append((r, qsl[r], cached_r, ns, blk0))
            # Skip DP+EP idle-rank dummy rows (`slot_mapping[qsl[r]] < 0`) so dummy batches
            # NEVER overwrite live blk0=0 exact sinks!
            valid_sm_flags: list[bool] | None = None
            if (
                cand_sink_reqs
                and isinstance(sm_pre, torch.Tensor)
                and sm_pre.numel() > 0
            ):
                idxs_s = [c[1] for c in cand_sink_reqs if 0 <= c[1] < int(sm_pre.shape[0])]
                if len(idxs_s) == len(cand_sink_reqs):
                    idx_st = torch.tensor(idxs_s, device=sm_pre.device, dtype=torch.int64)
                    valid_sm_flags = (sm_pre[idx_st] >= 0).tolist()
            sink_items: list[tuple[int, int, int, int]] = []
            for ci, (r, tok0, cached_r, ns, blk0) in enumerate(cand_sink_reqs):
                if valid_sm_flags is not None and not valid_sm_flags[ci]:
                    continue
                if cached_r == 0:
                    sink_items.append((tok0, 0, ns, blk0))
                elif isinstance(sink_map_pre, dict) and blk0 in sink_map_pre:
                    # 0 < cached_r < 4: ONLY write tail of sinks if [0:cached_r]
                    # is already validly owned by `blk0` in sink_map!
                    sink_items.append((tok0, cached_r, ns, blk0))
            if sink_items:
                self._save_exact_sinks_batch(
                    layer,
                    sink_items,
                    key,
                    value,
                    kv_cache.shape[0],
                    dual_band_carrier=carrier,
                    pos_offset=pos_off,
                    absorbed_rv=absorbed_rv,
                    protected=protected_blk0s,
                )

        sw = self.sliding_window
        on_gpu = query.is_cuda or getattr(query, "is_xpu", False)
        fa_ver_ok = (self.fa_version is not None) or (
            getattr(torch.version, "hip", None) is not None
        )
        all_first_chunk = num_reqs > 0 and all(
            seq_lens_list[r] == (qsl[r + 1] - qsl[r]) for r in range(num_reqs)
        )
        fa_dtype_ok = query.dtype in (torch.float16, torch.bfloat16)
        if (
            has_kv
            and on_gpu
            and fa_dtype_ok
            and key is not None
            and value is not None
            and attn_metadata.query_start_loc is not None
            and (_HAS_FLASH_ATTN or getattr(torch.version, "hip", None) is not None)
            and flash_attn_varlen_func is not None
            and fa_ver_ok
            and self.sinks is None
            and all_first_chunk
            and D <= 256
        ):
            if not is_anchor_cache:
                self._update_prefill_tail(
                    layer, key, value, kv_cache, attn_metadata, qsl, seq_lens_list, R
                )
            fa_win_first = (
                (int(sw) - 1, 0 if is_causal else int(sw) - 1)
                if (sw is not None and sw > 0)
                else (-1, -1)
            )
            cu_first = attn_metadata.query_start_loc[: num_reqs + 1]
            return self._flash_attn_varlen(
                q=query,
                k=key,
                v=value,
                cu_seqlens_q=cu_first,
                cu_seqlens_k=cu_first,
                max_seqlen_q=attn_metadata.max_query_len,
                max_seqlen_k=attn_metadata.max_query_len,
                causal=is_causal,
                window_size=fa_win_first,
            )

        can_triton = (
            _HAVE_MANIFOLD_TRITON
            and on_gpu
            and (D & (D - 1)) == 0
            and (kv_cache.shape[1] % 16 == 0)
        )
        sink_k = getattr(kv_layer, "_mkv_sink_k", None) if kv_layer is not None else None
        sink_v = getattr(kv_layer, "_mkv_sink_v", None) if kv_layer is not None else None
        blk_to_sink = (
            getattr(kv_layer, "_mkv_blk_to_sink", None) if kv_layer is not None else None
        )
        self._reconcile_sink_map(kv_layer)
        sink_map: dict[int, int] | None = (
            getattr(kv_layer, "_mkv_blk_to_sink_map", None) if kv_layer is not None else None
        )
        t_bpt_pre = t_bpt_pre_check
        use_local_pre = bool(getattr(attn_metadata, "use_local_tail", False))
        tail_kv_buf = (
            getattr(kv_layer, "_mkv_local_tail_kv", None)
            if (kv_layer is not None and use_local_pre and t_bpt_pre is not None)
            else None
        )
        if (
            (use_local_pre and tail_kv_buf is None)
            or not on_gpu
            or not _HAVE_MANIFOLD_TRITON
        ):
            t_bpt_pre = None
            tail_kv_buf = None

        # v4 Unified MTP / Speculative Verify Fast Path:
        # Single batched (B, q_len) _launch_splitk under AttentionCGSupport.UNIFORM_BATCH.
        # Only enter when tail ring is inactive (P=16 / spec-decode / no tail) OR has a true
        # 2-page commit ring (never invoke 2-page tail_write_verify on a 1-page tail allocation!).
        max_u_qlen_pre = max_u_qlen_cg
        u_qlen = int(getattr(attn_metadata, "uniform_query_len", 0))
        if u_qlen == 0 and num_reqs > 0:
            q0 = qsl[1] - qsl[0]
            if (
                2 <= q0 <= max_u_qlen_pre
                and all((qsl[r + 1] - qsl[r]) == q0 for r in range(num_reqs))
            ):
                u_qlen = q0
        if (
            2 <= u_qlen <= max_u_qlen_pre
            and num_reqs > 0
            and N == num_reqs * u_qlen
            and all(
                (
                    seq_lens_list[r] >= u_qlen
                    if (not has_kv or not is_causal)
                    else seq_lens_list[r] > u_qlen
                )
                for r in range(num_reqs)
            )
            and (t_bpt_pre is None or getattr(attn_metadata, "has_spec_decode", False) or not has_kv)
        ):
            R_k = getattr(kv_layer, "_mkv_R_k", R) if kv_layer is not None else R
            eff_ring_pages = tail_ring_pages
            use_verify_tail = (
                has_kv
                and key is not None
                and value is not None
                and t_bpt_pre is not None
                and kv_cache.shape[1] >= tail_sub_blk
                and eff_ring_pages >= 2
                and not getattr(attn_metadata, "has_spec_decode", False)
            )
            is_true_kv_sharing_v = self._kv_sharing_target_name(layer) is not None
            pt_done_v = getattr(attn_metadata, "_mkv_prefill_tail_done_layers", None)
            bp_done_v = getattr(attn_metadata, "_mkv_bp_tail_done_layers", None)
            tail_written_v = layer is not None and (
                (isinstance(pt_done_v, set) and id(layer) in pt_done_v)
                or (isinstance(bp_done_v, set) and id(layer) in bp_done_v)
            )
            read_verify_tail = use_verify_tail or (
                (not has_kv)
                and (is_true_kv_sharing_v or tail_written_v)
                and t_bpt_pre is not None
                and kv_cache.shape[1] >= tail_sub_blk
                and not getattr(attn_metadata, "has_spec_decode", False)
            )
            tail_from_prefill_v = isinstance(pt_done_v, set) and (
                (layer is not None and id(layer) in pt_done_v)
                or (kv_layer is not None and id(kv_layer) in pt_done_v)
            )
            eff_verify_ring = (
                1 if ((not use_verify_tail) and tail_from_prefill_v) else eff_ring_pages
            )
            if use_verify_tail:
                assert t_bpt_pre is not None and key is not None and value is not None
                manifold_tail_write_verify(
                    key=key.view(num_reqs, u_qlen, Hk, D),
                    value=value.view(num_reqs, u_qlen, Hk, D),
                    kv_cache=kv_cache,
                    block_table=attn_metadata.block_table[:num_reqs],
                    seq_lens=attn_metadata.seq_lens[:num_reqs],
                    R_v=R,
                    R_k=R_k,
                    tail_blk_table=t_bpt_pre[:num_reqs],
                    blk_to_sink=blk_to_sink,
                    sink_k=sink_k,
                    sink_v=sink_v,
                    tail_kv_buf=tail_kv_buf,
                    tail_sub_blk=tail_sub_blk,
                    tail_ring_pages=eff_ring_pages,
                    dual_band_carrier=carrier,
                    pos_offset=pos_off,
                    absorbed_rv=absorbed_rv,
                    slot_mapping=(
                        attn_metadata.slot_mapping[:N]
                        if getattr(attn_metadata, "slot_mapping", None) is not None
                        else None
                    ),
                )
            out_b = manifold_paged_batched_verify_attention(
                query=query.view(num_reqs, u_qlen, Hq, D),
                kv_cache=kv_cache,
                block_table=attn_metadata.block_table[:num_reqs],
                seq_lens=attn_metadata.seq_lens[:num_reqs],
                R_mat=R,
                preset=owner_preset,
                scale=self.scale,
                sliding_window=sw,
                sinks=eff_sinks,
                max_seq_len=attn_metadata.max_seq_len,
                R_q_mat=R_q,
                exact_sink_k=sink_k,
                exact_sink_v=sink_v,
                blk_to_sink=blk_to_sink,
                tail_blk_table=(
                    t_bpt_pre[:num_reqs]
                    if (read_verify_tail and t_bpt_pre is not None)
                    else None
                ),
                tail_kv_buf=tail_kv_buf if read_verify_tail else None,
                tail_sub_blk=tail_sub_blk,
                tail_ring_pages=eff_verify_ring,
                anchor_dc_slab=eff_adc,
                anchor_macro_period=owner_mp,
                dual_band_carrier=carrier,
                pos_offset=pos_off,
                absorbed_rv=absorbed_rv,
                causal=is_causal,
            )
            return out_b.reshape(N, Hq, D)

        output = (
            out_buf
            if (out_buf is not None and out_buf.shape == (N, Hq, D) and out_buf.dtype == query.dtype)
            else torch.zeros(N, Hq, D, device=query.device, dtype=query.dtype)
        )
        has_fa_varlen = (
            on_gpu
            and fa_ver_ok
            and D <= 256
            and is_flash_attn_varlen_func_available()
            and flash_attn_varlen_func is not None
        )
        use_slab_fa_prefill = _is_scratch_prefill_enabled()
        R_k = getattr(kv_layer, "_mkv_R_k", R) if kv_layer is not None else R

        tail_updated: set[int] = set()
        first_chunk_done: set[int] = set()
        # Partition first-chunk (`q_len == kv_len > 0`) requests out of mixed prefill batches
        # and run ONE packed FlashAttention-2 varlen call (eliminates SWA mixed-batch fallback
        # to PyTorch `_streaming_tiled_attention` and serial per-req SDPA launches!).
        if (
            has_kv
            and on_gpu
            and fa_dtype_ok
            and has_fa_varlen
            and key is not None
            and value is not None
            and self.sinks is None
            and num_reqs > 0
        ):
            fc_reqs = [
                r
                for r in range(num_reqs)
                if (qsl[r + 1] - qsl[r]) > 0 and seq_lens_list[r] == (qsl[r + 1] - qsl[r])
            ]
            if fc_reqs:
                fa_win_fc = (
                    (int(sw) - 1, 0 if is_causal else int(sw) - 1)
                    if (sw is not None and sw > 0)
                    else (-1, -1)
                )
                fc_q_parts: list[torch.Tensor] = []
                fc_k_parts: list[torch.Tensor] = []
                fc_v_parts: list[torch.Tensor] = []
                fc_cu = [0]
                fc_max_q = 0
                for r in fc_reqs:
                    rs_f, re_f = qsl[r], qsl[r + 1]
                    ql_f = re_f - rs_f
                    fc_q_parts.append(query[rs_f:re_f])
                    fc_k_parts.append(key[rs_f:re_f])
                    fc_v_parts.append(value[rs_f:re_f])
                    fc_cu.append(fc_cu[-1] + ql_f)
                    if ql_f > fc_max_q:
                        fc_max_q = ql_f
                q_fc = fc_q_parts[0] if len(fc_q_parts) == 1 else torch.cat(fc_q_parts, dim=0)
                k_fc = fc_k_parts[0] if len(fc_k_parts) == 1 else torch.cat(fc_k_parts, dim=0)
                v_fc = fc_v_parts[0] if len(fc_v_parts) == 1 else torch.cat(fc_v_parts, dim=0)
                cu_fc_t = torch.tensor(fc_cu, device=query.device, dtype=torch.int32)
                out_fc = self._flash_attn_varlen(
                    q=q_fc,
                    k=k_fc,
                    v=v_fc,
                    cu_seqlens_q=cu_fc_t,
                    cu_seqlens_k=cu_fc_t,
                    max_seqlen_q=fc_max_q,
                    max_seqlen_k=fc_max_q,
                    causal=is_causal,
                    window_size=fa_win_fc,
                )
                for idx_fc, r in enumerate(fc_reqs):
                    rs_f, re_f = qsl[r], qsl[r + 1]
                    output[rs_f:re_f] = out_fc[fc_cu[idx_fc] : fc_cu[idx_fc + 1]]
                    first_chunk_done.add(r)

        for r in range(num_reqs):
            if r in first_chunk_done:
                continue
            s, e = qsl[r], qsl[r + 1]
            q_len = e - s
            if q_len == 0:
                continue
            wrote_direct = False
            kv_len = seq_lens_list[r]
            if kv_len <= 0:
                continue
            cached_len_r = kv_len if not has_kv else max(0, kv_len - q_len)
            meta_slab_r = int(getattr(attn_metadata, "dequant_slab_tokens", 0) or 0)
            slab_cap_r = resolve_dequant_slab_tokens(
                max_num_batched_tokens=(meta_slab_r if meta_slab_r > 0 else None),
                block_size=kv_cache.shape[1],
                num_kv_heads=Hk,
                head_size=D,
            )

            if has_kv and key is not None and value is not None and self.sinks is None and (sw is None or sw <= 0) and q_len == kv_len:
                q_sdpa = query[s:e].transpose(0, 1).unsqueeze(0)
                k_sdpa = key[s:e].to(dtype=q_sdpa.dtype).transpose(0, 1).unsqueeze(0)
                v_sdpa = value[s:e].to(dtype=q_sdpa.dtype).transpose(0, 1).unsqueeze(0)
                if Hk < Hq and not _SDPA_HAS_ENABLE_GQA:
                    k_sdpa = k_sdpa.repeat_interleave(Hq // Hk, dim=1)
                    v_sdpa = v_sdpa.repeat_interleave(Hq // Hk, dim=1)
                    sdpa_out = F.scaled_dot_product_attention(
                        q_sdpa, k_sdpa, v_sdpa, is_causal=is_causal, scale=self.scale
                    )
                else:
                    sdpa_out = F.scaled_dot_product_attention(
                        q_sdpa,
                        k_sdpa,
                        v_sdpa,
                        is_causal=is_causal,
                        scale=self.scale,
                        enable_gqa=(Hk < Hq),
                    )
                out_r = sdpa_out.squeeze(0).transpose(0, 1).to(query.dtype)
            elif can_triton and q_len <= max_u_qlen_pre and (q_len < kv_len or not has_kv or not is_causal):
                r_tbt = None
                eff_het_ring = tail_ring_pages
                if (
                    t_bpt_pre is not None
                    and r < t_bpt_pre.shape[0]
                    and kv_cache.shape[1] >= tail_sub_blk
                ):
                    if has_kv and key is not None and value is not None:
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
                        eff_het_ring = 1
                    else:
                        is_true_kv_sharing_h = self._kv_sharing_target_name(layer) is not None
                        pt_done_h = getattr(attn_metadata, "_mkv_prefill_tail_done_layers", None)
                        bp_done_h = getattr(attn_metadata, "_mkv_bp_tail_done_layers", None)
                        tail_from_pt_h = isinstance(pt_done_h, set) and (
                            (layer is not None and id(layer) in pt_done_h)
                            or (kv_layer is not None and id(kv_layer) in pt_done_h)
                        )
                        tail_written_h = tail_from_pt_h or (
                            isinstance(bp_done_h, set)
                            and (
                                (layer is not None and id(layer) in bp_done_h)
                                or (kv_layer is not None and id(kv_layer) in bp_done_h)
                            )
                        )
                        if is_true_kv_sharing_h or tail_written_h:
                            r_tbt = t_bpt_pre[r : r + 1]
                            if tail_from_pt_h:
                                eff_het_ring = 1
                out_r = manifold_paged_verify_attention(
                    query=query[s:e],
                    kv_cache=kv_cache,
                    block_table_row=attn_metadata.block_table[r],
                    kv_len=kv_len,
                    R_mat=R,
                    preset=owner_preset,
                    scale=self.scale,
                    sliding_window=sw,
                    sinks=eff_sinks,
                    seq_len_tensor=attn_metadata.seq_lens[r : r + 1],
                    R_q_mat=R_q,
                    exact_sink_k=sink_k,
                    exact_sink_v=sink_v,
                    blk_to_sink=blk_to_sink,
                    tail_blk_table=r_tbt,
                    tail_kv_buf=tail_kv_buf if r_tbt is not None else None,
                    tail_sub_blk=tail_sub_blk,
                    tail_ring_pages=eff_het_ring,
                    anchor_dc_slab=eff_adc,
                    anchor_macro_period=owner_mp,
                    dual_band_carrier=carrier,
                    pos_offset=pos_off,
                    absorbed_rv=absorbed_rv,
                    causal=is_causal,
                )
            elif (
                can_triton
                and use_slab_fa_prefill
                and not _is_dual_band_active(carrier)
                and has_fa_varlen
                and self.sinks is None
                and ((has_kv and q_len < kv_len) or (not has_kv))
            ):
                # Default fast Tensor-Core FlashAttention-2 bounded-slab chunk-and-merge!
                # Supports single-slab AND multi-slab (wide SWA sw>=4096 AND KV-sharing not has_kv!).
                # Reuses ONE single shared flat slab (<= 16 MiB default, <= 32 MiB hard cap)
                # pre-reserved during `profile_run()`, with fused Triton online-softmax merge.
                slab_cap = slab_cap_r
                cached_len = cached_len_r
                sw_i = int(sw) if (sw is not None and sw > 0) else 0
                win_start = max(0, (kv_len - q_len) - sw_i + 1) if sw_i > 0 else 0
                eff_cached = max(0, cached_len - win_start)
                eff_kv = eff_cached + (q_len if has_kv else 0)
                fa_win_kw: dict[str, Any] = (
                    {
                        "window_size": (
                            sw_i - 1,
                            0 if is_causal else sw_i - 1,
                        )
                    }
                    if sw_i > 0
                    else {}
                )
                r_sink_slot: int | None = None
                if sink_k is not None and sink_v is not None:
                    if sink_map is not None and blk0_list is not None:
                        r_sink_slot = sink_map.get(int(blk0_list[r]), -1)
                    elif blk_to_sink is None:
                        r_sink_slot = -1

                fa_dt = (
                    query.dtype
                    if query.dtype in (torch.bfloat16, torch.float16)
                    else (torch.bfloat16 if _device_supports_bf16(query.device) else torch.float16)
                )
                k_cur_fa: torch.Tensor | None = None
                v_cur_fa: torch.Tensor | None = None
                if has_kv and key is not None and value is not None:
                    if prefill_rot is not None:
                        k_cur_fa = prefill_rot[0][s:e].to(fa_dt)
                        v_cur_fa = prefill_rot[1][s:e].to(fa_dt)
                        if r == num_reqs - 1:
                            prefill_rot = None
                    else:
                        k_cur_fa, v_cur_fa = _rotate_kv_pair(
                            key[s:e],
                            value[s:e],
                            R_k,
                            R,
                            fa_dt,
                            absorbed_rv=absorbed_rv,
                        )

                R_q_fa = (
                    getattr(kv_layer, "_mkv_R_q_bf16", None)
                    if (kv_layer is not None and fa_dt == torch.bfloat16)
                    else None
                )
                if R_q_fa is None:
                    R_q_fa = _cast_r(R_q, query.device, fa_dt)
                q_rot = torch.matmul(query[s:e].to(fa_dt), R_q_fa)
                cu_q_1 = _get_cu_seqlens_2(query.device, q_len)
                adc_for_unpack = eff_adc
                out_dst = output[s:e]
                wrote_direct = False

                if eff_kv <= slab_cap:
                    k_rot, v_rot = _get_scratch_kv(
                        query.device,
                        eff_kv,
                        Hk,
                        D,
                        max_slab_tokens=slab_cap,
                        dtype=fa_dt,
                    )
                    if eff_cached > 0:
                        manifold_unpack_paged_to_bf16(
                            kv_cache=kv_cache,
                            block_table_row=attn_metadata.block_table[r],
                            kv_len=eff_cached,
                            head_dim=D,
                            preset=owner_preset,
                            k_out=k_rot[:eff_cached],
                            v_out=v_rot[:eff_cached],
                            sink_k=sink_k,
                            sink_v=sink_v,
                            blk_to_sink=blk_to_sink,
                            sink_slot=r_sink_slot,
                            start_pos=win_start,
                            anchor_dc_slab=adc_for_unpack,
                            anchor_macro_period=owner_mp,
                        )
                        if not is_anchor_cache:
                            self._overlay_bp_tail(
                                kv_cache,
                                attn_metadata,
                                r,
                                cached_len,
                                k_rot,
                                v_rot,
                                layer=kv_layer,
                                slab_start=win_start,
                                use_cur_slot=(not has_kv),
                            )
                    if has_kv and k_cur_fa is not None and v_cur_fa is not None:
                        k_rot[eff_cached:eff_kv].copy_(k_cur_fa)
                        v_rot[eff_cached:eff_kv].copy_(v_cur_fa)
                    del k_cur_fa, v_cur_fa
                    cu_k_1 = _get_cu_seqlens_2(query.device, eff_kv)
                    out_rot = self._flash_attn_varlen(
                        q_rot,
                        k_rot,
                        v_rot,
                        cu_seqlens_q=cu_q_1,
                        cu_seqlens_k=cu_k_1,
                        max_seqlen_q=q_len,
                        max_seqlen_k=eff_kv,
                        causal=is_causal,
                        window_size=fa_win_kw.get("window_size"),
                    )
                    del q_rot
                    if absorbed_rv:
                        out_dst.copy_(out_rot)
                        wrote_direct = True
                    else:
                        R_vT_fa = (
                            getattr(kv_layer, "_mkv_R_vT_bf16", None)
                            if (kv_layer is not None and fa_dt == torch.bfloat16)
                            else None
                        )
                        if R_vT_fa is None:
                            R_vT_fa = _cast_r_t(R, query.device, fa_dt)
                        if out_dst.dtype == fa_dt and out_dst.is_contiguous():
                            torch.matmul(out_rot, R_vT_fa, out=out_dst)
                        else:
                            for qs in range(0, q_len, 512):
                                qe = min(qs + 512, q_len)
                                out_dst[qs:qe] = torch.matmul(
                                    out_rot[qs:qe], R_vT_fa
                                ).to(out_dst.dtype)
                        wrote_direct = True
                    del out_rot
                elif not getattr(self, "_fa_lse_unsupported", False):
                    # Multi-slab online-softmax chunk-and-merge with fused Triton LSE merge,
                    # bounded outer Q-tiling (<= 64 MiB out_acc), full wide-SWA & KV-sharing
                    # (`not has_kv`) support, and Tensor-Core BF16/FP16 unrotation!
                    out_rot_merged: torch.Tensor | None = None
                    out_acc: torch.Tensor | None = None
                    lse_acc: torch.Tensor | None = None
                    q_blk_fa = min(
                        q_len,
                        max(512, (64 << 20) // max(1, Hq * D * 4)),
                    )
                    try:
                        out_acc = torch.empty(
                            (q_blk_fa, Hq, D), device=query.device, dtype=torch.float32
                        )
                        lse_acc = torch.empty(
                            (q_blk_fa, Hq), device=query.device, dtype=torch.float32
                        )
                        R_vT_fa_m = None
                        if not absorbed_rv:
                            R_vT_fa_m = (
                                getattr(kv_layer, "_mkv_R_vT_bf16", None)
                                if (kv_layer is not None and fa_dt == torch.bfloat16)
                                else None
                            )
                            if R_vT_fa_m is None:
                                R_vT_fa_m = _cast_r_t(R, query.device, fa_dt)
                        hist_end = kv_len if (not has_kv) else cached_len
                        for q0 in range(0, q_len, q_blk_fa):
                            q1 = min(q0 + q_blk_fa, q_len)
                            qb = q1 - q0
                            q_sub = q_rot[q0:q1]
                            Q_start = kv_len - q_len + q0
                            Q_end = kv_len - q_len + q1
                            oa_sub = out_acc[:qb]
                            la_sub = lse_acc[:qb]
                            oa_sub.zero_()
                            la_sub.fill_(float("-inf"))
                            cur_merged = False

                            # 1. Cached history slabs [s0, s1) (starts at win_start for SWA;
                            #    covers full [win_start, kv_len) for KV-sharing `not has_kv`).
                            s_lo_q = max(win_start, Q_start - sw_i + 1) if sw_i > 0 else win_start
                            for s0 in range(s_lo_q, hist_end, slab_cap):
                                s1 = min(s0 + slab_cap, hist_end)
                                if is_causal:
                                    s1 = min(s1, Q_end)
                                elif sw_i > 0:
                                    s1 = min(s1, Q_end + sw_i - 1)
                                if s1 <= s0:
                                    break
                                # Fast fused tail+current slab when no SWA windowing splits it
                                rem = hist_end - s0
                                if (
                                    has_kv
                                    and sw_i == 0
                                    and q0 == 0
                                    and qb == q_len
                                    and k_cur_fa is not None
                                    and v_cur_fa is not None
                                    and rem + q_len <= slab_cap
                                ):
                                    tot_len = rem + q_len
                                    k_slab, v_slab = _get_scratch_kv(
                                        query.device,
                                        tot_len,
                                        Hk,
                                        D,
                                        max_slab_tokens=slab_cap,
                                        dtype=fa_dt,
                                    )
                                    manifold_unpack_paged_to_bf16(
                                        kv_cache=kv_cache,
                                        block_table_row=attn_metadata.block_table[r],
                                        kv_len=rem,
                                        head_dim=D,
                                        preset=owner_preset,
                                        k_out=k_slab[:rem],
                                        v_out=v_slab[:rem],
                                        sink_k=sink_k,
                                        sink_v=sink_v,
                                        blk_to_sink=blk_to_sink,
                                        sink_slot=r_sink_slot,
                                        start_pos=s0,
                                        anchor_dc_slab=adc_for_unpack,
                                        anchor_macro_period=owner_mp,
                                    )
                                    if not is_anchor_cache:
                                        self._overlay_bp_tail(
                                            kv_cache,
                                            attn_metadata,
                                            r,
                                            cached_len,
                                            k_slab[:rem],
                                            v_slab[:rem],
                                            layer=kv_layer,
                                            slab_start=s0,
                                            use_cur_slot=False,
                                        )
                                    k_slab[rem:tot_len].copy_(k_cur_fa)
                                    v_slab[rem:tot_len].copy_(v_cur_fa)
                                    fa_res = self._flash_attn_varlen(
                                        q_sub,
                                        k_slab,
                                        v_slab,
                                        cu_seqlens_q=_get_cu_seqlens_2(query.device, qb),
                                        cu_seqlens_k=_get_cu_seqlens_2(query.device, tot_len),
                                        max_seqlen_q=qb,
                                        max_seqlen_k=tot_len,
                                        causal=is_causal,
                                        return_softmax_lse=True,
                                    )
                                    if not isinstance(fa_res, tuple) or len(fa_res) < 2:
                                        raise TypeError("flash_attn_varlen_func did not return LSE")
                                    manifold_online_softmax_merge(
                                        oa_sub, la_sub, fa_res[0], fa_res[1], is_first=False
                                    )
                                    del fa_res
                                    cur_merged = True
                                    break

                                qi_lo = (
                                    max(0, s0 - Q_start)
                                    if is_causal
                                    else (max(0, s0 - (sw_i - 1) - Q_start) if sw_i > 0 else 0)
                                )
                                qi_hi = (
                                    min(qb, (s1 - 1) + sw_i - Q_start)
                                    if sw_i > 0
                                    else qb
                                )
                                if qi_hi <= qi_lo:
                                    continue
                                qb_act = qi_hi - qi_lo
                                Q_s = Q_start + qi_lo
                                Q_e = Q_start + qi_hi
                                slen = s1 - s0
                                k_slab, v_slab = _get_scratch_kv(
                                    query.device,
                                    slen,
                                    Hk,
                                    D,
                                    max_slab_tokens=slab_cap,
                                    dtype=fa_dt,
                                )
                                manifold_unpack_paged_to_bf16(
                                    kv_cache=kv_cache,
                                    block_table_row=attn_metadata.block_table[r],
                                    kv_len=slen,
                                    head_dim=D,
                                    preset=owner_preset,
                                    k_out=k_slab,
                                    v_out=v_slab,
                                    sink_k=sink_k,
                                    sink_v=sink_v,
                                    blk_to_sink=blk_to_sink,
                                    sink_slot=r_sink_slot,
                                    start_pos=s0,
                                    anchor_dc_slab=adc_for_unpack,
                                    anchor_macro_period=owner_mp,
                                )
                                if not is_anchor_cache:
                                    self._overlay_bp_tail(
                                        kv_cache,
                                        attn_metadata,
                                        r,
                                        cached_len,
                                        k_slab,
                                        v_slab,
                                        layer=kv_layer,
                                        slab_start=s0,
                                        use_cur_slot=(not has_kv),
                                    )
                                wl = (
                                    -1
                                    if (sw_i <= 0 or s0 >= Q_e - sw_i)
                                    else (s1 - Q_e + sw_i - 1)
                                )
                                if is_causal:
                                    if s1 <= Q_s:
                                        wr, causal_s = -1, False
                                    elif s1 == Q_e:
                                        wr, causal_s = 0, True
                                    else:
                                        wr, causal_s = Q_e - s1, False
                                else:
                                    causal_s = False
                                    wr = (
                                        -1
                                        if (sw_i <= 0 or (s1 - 1) <= Q_s + sw_i - 1)
                                        else (Q_e - s1 + sw_i - 1)
                                    )
                                win_arg = (wl, wr) if (wl >= 0 or wr >= 0) else None
                                fa_res = self._flash_attn_varlen(
                                    q_sub[qi_lo:qi_hi],
                                    k_slab,
                                    v_slab,
                                    cu_seqlens_q=_get_cu_seqlens_2(query.device, qb_act),
                                    cu_seqlens_k=_get_cu_seqlens_2(query.device, slen),
                                    max_seqlen_q=qb_act,
                                    max_seqlen_k=slen,
                                    causal=causal_s,
                                    window_size=win_arg,
                                    return_softmax_lse=True,
                                )
                                if not isinstance(fa_res, tuple) or len(fa_res) < 2:
                                    raise TypeError("flash_attn_varlen_func did not return LSE")
                                manifold_online_softmax_merge(
                                    oa_sub[qi_lo:qi_hi],
                                    la_sub[qi_lo:qi_hi],
                                    fa_res[0],
                                    fa_res[1],
                                    is_first=False,
                                )
                                del fa_res

                            # 2. Current chunk slabs for q_sub [q0..q1) (skipped when not has_kv!):
                            if has_kv and not cur_merged and k_cur_fa is not None and v_cur_fa is not None:
                                if q0 > 0:
                                    pre_s0 = max(0, q0 - sw_i + 1) if sw_i > 0 else 0
                                    if pre_s0 < q0:
                                        pre_len = q0 - pre_s0
                                        qi_hi_p = min(qb, (q0 - 1) + sw_i - q0) if sw_i > 0 else qb
                                        if qi_hi_p > 0:
                                            wl_p = (
                                                -1
                                                if (sw_i <= 0 or pre_s0 >= (q0 + qi_hi_p) - sw_i)
                                                else (q0 - (q0 + qi_hi_p) + sw_i - 1)
                                            )
                                            fa_pre_cur = self._flash_attn_varlen(
                                                q_sub[:qi_hi_p],
                                                k_cur_fa[pre_s0:q0],
                                                v_cur_fa[pre_s0:q0],
                                                cu_seqlens_q=_get_cu_seqlens_2(query.device, qi_hi_p),
                                                cu_seqlens_k=_get_cu_seqlens_2(query.device, pre_len),
                                                max_seqlen_q=qi_hi_p,
                                                max_seqlen_k=pre_len,
                                                causal=False,
                                                window_size=((wl_p, -1) if wl_p >= 0 else None),
                                                return_softmax_lse=True,
                                            )
                                            if not isinstance(fa_pre_cur, tuple) or len(fa_pre_cur) < 2:
                                                raise TypeError("flash_attn_varlen_func did not return LSE")
                                            manifold_online_softmax_merge(
                                                oa_sub[:qi_hi_p],
                                                la_sub[:qi_hi_p],
                                                fa_pre_cur[0],
                                                fa_pre_cur[1],
                                                is_first=False,
                                            )
                                            del fa_pre_cur
                                cu_q_sub = _get_cu_seqlens_2(query.device, qb)
                                fa_cur = self._flash_attn_varlen(
                                    q_sub,
                                    k_cur_fa[q0:q1],
                                    v_cur_fa[q0:q1],
                                    cu_seqlens_q=cu_q_sub,
                                    cu_seqlens_k=cu_q_sub,
                                    max_seqlen_q=qb,
                                    max_seqlen_k=qb,
                                    causal=is_causal,
                                    window_size=fa_win_kw.get("window_size"),
                                    return_softmax_lse=True,
                                )
                                if not isinstance(fa_cur, tuple) or len(fa_cur) < 2:
                                    raise TypeError("flash_attn_varlen_func did not return LSE")
                                manifold_online_softmax_merge(
                                    oa_sub, la_sub, fa_cur[0], fa_cur[1], is_first=False
                                )
                                del fa_cur
                                if (not is_causal) and q1 < q_len:
                                    post_e = min(q_len, q1 - 1 + sw_i) if sw_i > 0 else q_len
                                    if post_e > q1:
                                        post_len = post_e - q1
                                        qi_lo_po = max(0, q1 - (sw_i - 1) - q0) if sw_i > 0 else 0
                                        if qi_lo_po < qb:
                                            qb_po = qb - qi_lo_po
                                            wr_po = (
                                                -1
                                                if (sw_i <= 0 or (post_e - 1) <= (q0 + qi_lo_po) + sw_i - 1)
                                                else (q1 - post_e + sw_i - 1)
                                            )
                                            fa_post_cur = self._flash_attn_varlen(
                                                q_sub[qi_lo_po:qb],
                                                k_cur_fa[q1:post_e],
                                                v_cur_fa[q1:post_e],
                                                cu_seqlens_q=_get_cu_seqlens_2(query.device, qb_po),
                                                cu_seqlens_k=_get_cu_seqlens_2(query.device, post_len),
                                                max_seqlen_q=qb_po,
                                                max_seqlen_k=post_len,
                                                causal=False,
                                                window_size=((-1, wr_po) if wr_po >= 0 else None),
                                                return_softmax_lse=True,
                                            )
                                            if not isinstance(fa_post_cur, tuple) or len(fa_post_cur) < 2:
                                                raise TypeError("flash_attn_varlen_func did not return LSE")
                                            manifold_online_softmax_merge(
                                                oa_sub[qi_lo_po:qb],
                                                la_sub[qi_lo_po:qb],
                                                fa_post_cur[0],
                                                fa_post_cur[1],
                                                is_first=False,
                                            )
                                            del fa_post_cur
                            if absorbed_rv:
                                out_dst[q0:q1].copy_(oa_sub)
                            else:
                                assert R_vT_fa_m is not None
                                for qs in range(0, qb, 512):
                                    qe = min(qs + 512, qb)
                                    out_dst[q0 + qs : q0 + qe] = torch.matmul(
                                        oa_sub[qs:qe].to(fa_dt), R_vT_fa_m
                                    ).to(out_dst.dtype)
                        out_rot_merged = out_acc
                        wrote_direct = True
                    except (TypeError, RuntimeError) as exc:
                        oom_types: tuple[type[BaseException], ...] = (
                            (torch.OutOfMemoryError,)
                            if hasattr(torch, "OutOfMemoryError")
                            else ()
                        )
                        if hasattr(torch.cuda, "OutOfMemoryError"):
                            oom_types = oom_types + (torch.cuda.OutOfMemoryError,)
                        if oom_types and isinstance(exc, oom_types):
                            raise
                        exc_msg = str(exc).lower()
                        if any(
                            tok in exc_msg
                            for tok in (
                                "out of memory",
                                "illegal memory access",
                                "device-side assert",
                                "cuda error",
                                "misaligned address",
                            )
                        ):
                            raise
                        if isinstance(exc, TypeError):
                            self._fa_lse_unsupported = True
                        if not getattr(self, "_mkv_fa_merge_warned", False):
                            self._mkv_fa_merge_warned = True
                            logger.warning(
                                "GigaKV: FA2 chunk-and-merge fell back to streaming tiled attention (%s).",
                                exc,
                            )
                        out_rot_merged = None
                        out_acc = None
                        wrote_direct = False
                    finally:
                        lse_acc = None

                    if wrote_direct:
                        del k_cur_fa, v_cur_fa, q_rot, out_acc, out_rot_merged
                    else:
                        del q_rot
                        out_r = self._streaming_tiled_attention(
                            qr=query[s:e],
                            kv_len=kv_len,
                            q_len=q_len,
                            k_source=None,
                            v_source=None,
                            kv_cache=kv_cache,
                            block_table_row=attn_metadata.block_table[r],
                            R=R,
                            kv_chunk_tokens=slab_cap,
                            layer=layer,
                            attn_metadata=attn_metadata,
                            req_idx=r,
                            cur_k=(key[s:e] if (has_kv and key is not None) else None),
                            cur_v=(value[s:e] if (has_kv and value is not None) else None),
                            cur_rot=(
                                (k_cur_fa, v_cur_fa)
                                if (k_cur_fa is not None and v_cur_fa is not None)
                                else None
                            ),
                            kv_layer=kv_layer,
                            causal=is_causal,
                        ).to(query.dtype)
                        del k_cur_fa, v_cur_fa
                else:
                    del q_rot
                    out_r = self._streaming_tiled_attention(
                        qr=query[s:e],
                        kv_len=kv_len,
                        q_len=q_len,
                        k_source=None,
                        v_source=None,
                        kv_cache=kv_cache,
                        block_table_row=attn_metadata.block_table[r],
                        R=R,
                        kv_chunk_tokens=slab_cap,
                        layer=layer,
                        attn_metadata=attn_metadata,
                        req_idx=r,
                        cur_k=(key[s:e] if (has_kv and key is not None) else None),
                        cur_v=(value[s:e] if (has_kv and value is not None) else None),
                        cur_rot=(
                            (k_cur_fa, v_cur_fa)
                            if (k_cur_fa is not None and v_cur_fa is not None)
                            else None
                        ),
                        kv_layer=kv_layer,
                        causal=is_causal,
                    ).to(query.dtype)
                    del k_cur_fa, v_cur_fa
            elif (
                has_kv
                and is_causal
                and key is not None
                and value is not None
                and can_triton
                and q_len < kv_len
            ):
                # Direct compressed-history prefill/append (zero BF16 HBM scratch unpack:
                # used when VLLM_MANIFOLD_USE_SCRATCH_PREFILL=0, D>256 e.g. Gemma-4 D=512,
                # Dual-Band DC, attention sinks, or wide sliding windows).
                r_tbr = (
                    t_bpt_pre[r]
                    if (
                        t_bpt_pre is not None
                        and r < t_bpt_pre.shape[0]
                        and kv_cache.shape[1] >= tail_sub_blk
                        and not self._bp_tail_history_already_flushed(
                            attn_metadata, layer, kv_len - q_len, kv_len, tail_sub_blk
                        )
                    )
                    else None
                )
                if r_tbr is not None and getattr(attn_metadata, "use_local_tail", False):
                    prev_s = int(r_tbr[1].item()) if r_tbr.numel() > 1 else 0
                    if prev_s < 0:
                        r_tbr = None
                    else:
                        r_tbr = r_tbr[1:2] if prev_s > 0 else r_tbr[0:1]
                cur_rot = (
                    (prefill_rot[0][s:e], prefill_rot[1][s:e])
                    if prefill_rot is not None
                    else None
                )
                out_r = manifold_paged_compressed_prefill_attention(
                    query=query[s:e],
                    key_cur=key[s:e],
                    value_cur=value[s:e],
                    kv_cache=kv_cache,
                    block_table_row=attn_metadata.block_table[r],
                    kv_len=kv_len,
                    R_mat=R,
                    preset=owner_preset,
                    scale=self.scale,
                    sliding_window=sw,
                    sinks=eff_sinks,
                    R_q_mat=R_q,
                    R_k_mat=R_k,
                    exact_sink_k=sink_k,
                    exact_sink_v=sink_v,
                    blk_to_sink=blk_to_sink,
                    tail_blk_row=r_tbr,
                    tail_kv_buf=tail_kv_buf,
                    tail_sub_blk=tail_sub_blk,
                    anchor_dc_slab=eff_adc,
                    anchor_macro_period=owner_mp,
                    prefill_rot=cur_rot,
                    dual_band_carrier=carrier,
                    pos_offset=pos_off,
                    absorbed_rv=absorbed_rv,
                )
            else:
                out_r = self._streaming_tiled_attention(
                    qr=query[s:e],
                    kv_len=kv_len,
                    q_len=q_len,
                    k_source=(key[s:e] if (has_kv and key is not None and q_len == kv_len) else None),
                    v_source=(value[s:e] if (has_kv and value is not None and q_len == kv_len) else None),
                    kv_cache=kv_cache,
                    block_table_row=attn_metadata.block_table[r],
                    R=R,
                    kv_chunk_tokens=int(
                        getattr(attn_metadata, "dequant_slab_tokens", _DEFAULT_DEQUANT_SLAB_TOKENS)
                    ),
                    layer=layer,
                    attn_metadata=attn_metadata,
                    req_idx=r,
                    cur_k=(key[s:e] if (has_kv and key is not None) else None),
                    cur_v=(value[s:e] if (has_kv and value is not None) else None),
                    cur_rot=(
                        (prefill_rot[0][s:e], prefill_rot[1][s:e])
                        if prefill_rot is not None
                        else None
                    ),
                    kv_layer=kv_layer,
                    causal=is_causal,
                ).to(query.dtype)
            if not wrote_direct:
                output[s:e] = out_r

        if has_kv and key is not None and value is not None and not is_anchor_cache:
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


class Manifold3B2BBackend(ManifoldAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["manifold_3b2b"]
    _preset_name: ClassVar[str | None] = "manifold_3b2b"

    @staticmethod
    def get_name() -> str:
        return "MANIFOLD_3B2B"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "manifold_3b2b"


class Manifold3B3BBackend(ManifoldAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["manifold_3b3b"]
    _preset_name: ClassVar[str | None] = "manifold_3b3b"

    @staticmethod
    def get_name() -> str:
        return "MANIFOLD_3B3B"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "manifold_3b3b"


class Manifold4B2BBackend(ManifoldAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["manifold_4b2b"]
    _preset_name: ClassVar[str | None] = "manifold_4b2b"

    @staticmethod
    def get_name() -> str:
        return "MANIFOLD_4B2B"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "manifold_4b2b"


class Manifold4BS4D2BBackend(ManifoldAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["manifold_4b_s4d2b"]
    _preset_name: ClassVar[str | None] = "manifold_4b_s4d2b"

    @staticmethod
    def get_name() -> str:
        return "MANIFOLD_4B_S4D2B"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "manifold_4b_s4d2b"


class Manifold4B3BBackend(ManifoldAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["manifold_4b3b"]
    _preset_name: ClassVar[str | None] = "manifold_4b3b"

    @staticmethod
    def get_name() -> str:
        return "MANIFOLD_4B3B"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "manifold_4b3b"


class Manifold4B4BBackend(ManifoldAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["manifold_4b4b"]
    _preset_name: ClassVar[str | None] = "manifold_4b4b"

    @staticmethod
    def get_name() -> str:
        return "MANIFOLD_4B4B"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "manifold_4b4b"


class Manifold5B4BFP16Backend(ManifoldAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["manifold_5b4b_fp16"]
    _preset_name: ClassVar[str | None] = "manifold_5b4b_fp16"

    @staticmethod
    def get_name() -> str:
        return "MANIFOLD_5B4B_FP16"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "manifold_5b4b_fp16"


class Manifold5B5BFP16Backend(ManifoldAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "manifold_5b5b_fp16",
        "manifold_5b5b",
    ]
    _preset_name: ClassVar[str | None] = "manifold_5b5b_fp16"

    @staticmethod
    def get_name() -> str:
        return "MANIFOLD_5B5B_FP16"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype in ("manifold_5b5b_fp16", "manifold_5b5b")


class Giga2B2BBackend(ManifoldAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["giga_2b2b"]
    _preset_name: ClassVar[str | None] = "giga_2b2b"

    @staticmethod
    def get_name() -> str:
        return "GIGA_2B2B"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "giga_2b2b"


class GigaS4D2B2BBackend(ManifoldAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["giga_s4d_2b2b"]
    _preset_name: ClassVar[str | None] = "giga_s4d_2b2b"

    @staticmethod
    def get_name() -> str:
        return "GIGA_S4D_2B2B"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "giga_s4d_2b2b"


class Giga3B2BBackend(ManifoldAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["giga_3b2b"]
    _preset_name: ClassVar[str | None] = "giga_3b2b"

    @staticmethod
    def get_name() -> str:
        return "GIGA_3B2B"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "giga_3b2b"


class Giga3B3BBackend(ManifoldAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["giga_3b3b"]
    _preset_name: ClassVar[str | None] = "giga_3b3b"

    @staticmethod
    def get_name() -> str:
        return "GIGA_3B3B"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "giga_3b3b"


class Giga4B2BBackend(ManifoldAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["giga_4b2b"]
    _preset_name: ClassVar[str | None] = "giga_4b2b"

    @staticmethod
    def get_name() -> str:
        return "GIGA_4B2B"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "giga_4b2b"


class Giga4BS4D2BBackend(ManifoldAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["giga_4b_s4d2b"]
    _preset_name: ClassVar[str | None] = "giga_4b_s4d2b"

    @staticmethod
    def get_name() -> str:
        return "GIGA_4B_S4D2B"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "giga_4b_s4d2b"


class Giga4B3BBackend(ManifoldAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["giga_4b3b"]
    _preset_name: ClassVar[str | None] = "giga_4b3b"

    @staticmethod
    def get_name() -> str:
        return "GIGA_4B3B"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "giga_4b3b"


class Giga4B4BBackend(ManifoldAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["giga_4b4b"]
    _preset_name: ClassVar[str | None] = "giga_4b4b"

    @staticmethod
    def get_name() -> str:
        return "GIGA_4B4B"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "giga_4b4b"


class Giga5B4BFP16Backend(ManifoldAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["giga_5b4b_fp16"]
    _preset_name: ClassVar[str | None] = "giga_5b4b_fp16"

    @staticmethod
    def get_name() -> str:
        return "GIGA_5B4B_FP16"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "giga_5b4b_fp16"


class Giga5B5BBackend(ManifoldAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["giga_5b5b"]
    _preset_name: ClassVar[str | None] = "giga_5b5b"

    @staticmethod
    def get_name() -> str:
        return "GIGA_5B5B"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "giga_5b5b"


class Giga5B5BFP16Backend(ManifoldAttentionBackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["giga_5b5b_fp16"]
    _preset_name: ClassVar[str | None] = "giga_5b5b_fp16"

    @staticmethod
    def get_name() -> str:
        return "GIGA_5B5B_FP16"

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "giga_5b5b_fp16"


GigaMetadata = ManifoldMetadata
GigaAttentionBackend = ManifoldAttentionBackend
GigaAttentionMetadataBuilder = ManifoldAttentionMetadataBuilder
GigaAttentionImpl = ManifoldAttentionImpl

MANIFOLD_BACKEND_CLASSES: dict[str, type[ManifoldAttentionBackend]] = {
    "giga_2b2b": Giga2B2BBackend,
    "giga_s4d_2b2b": GigaS4D2B2BBackend,
    "giga_3b2b": Giga3B2BBackend,
    "giga_3b3b": Giga3B3BBackend,
    "giga_4b2b": Giga4B2BBackend,
    "giga_4b_s4d2b": Giga4BS4D2BBackend,
    "giga_4b3b": Giga4B3BBackend,
    "giga_4b4b": Giga4B4BBackend,
    "giga_5b4b_fp16": Giga5B4BFP16Backend,
    "giga_5b5b": Giga5B5BBackend,
    "giga_5b5b_fp16": Giga5B5BFP16Backend,
    "manifold_2b2b": Manifold2B2BBackend,
    "manifold_s4d_2b2b": ManifoldS4D2B2BBackend,
    "manifold_3b2b": Manifold3B2BBackend,
    "manifold_3b3b": Manifold3B3BBackend,
    "manifold_4b2b": Manifold4B2BBackend,
    "manifold_4b_s4d2b": Manifold4BS4D2BBackend,
    "manifold_4b3b": Manifold4B3BBackend,
    "manifold_4b4b": Manifold4B4BBackend,
    "manifold_5b4b_fp16": Manifold5B4BFP16Backend,
    "manifold_5b5b": Manifold5B5BFP16Backend,
    "manifold_5b5b_fp16": Manifold5B5BFP16Backend,
}
GIGA_BACKEND_CLASSES = MANIFOLD_BACKEND_CLASSES
