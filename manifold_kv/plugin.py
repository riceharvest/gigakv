"""vLLM V1 out-of-tree registration for ManifoldKV KV-cache dtypes.

Goal: on **stock** vLLM, `pip install 'manifold-kv[vllm]'` is enough to turn on a
ManifoldKV KV cache -- no vLLM fork, no source patch, no rebuild::

    manifold-kv-serve Qwen/Qwen3-4B-Instruct-2507 --kv-cache-dtype manifold_4b2b

How registration works
----------------------
vLLM loads every entry point in the `vllm.general_plugins` group at import time
(see `vllm.plugins.load_general_plugins`).  `pyproject.toml` in this repo points
that entry point at :func:`register`, so an install alone is enough.  `register()`
then tries, in order:

1. an **upstream pluggable `kv_cache_dtype` hook** -- a
   `register_kv_cache_dtype(...)` callable exported by `vllm.config.cache`,
   `vllm.utils.torch_utils` or `vllm.v1.kv_cache_interface` (namespacing of the
   hook has moved between vLLM releases, so all three are probed and its call
   convention -- `(name, handler)`, `(name) -> decorator`, or `(handler)` -- is
   detected with :mod:`inspect`).  When the release also exposes
   `KVQuantMode.CUSTOM`, the handler is tagged with `kv_quant_mode`;
2. a **documented fallback** -- teach `STR_DTYPE_TO_TORCH_DTYPE` about the
   `manifold_*` names so `--kv-cache-dtype manifold_4b2b` is accepted by
   `CacheConfig` instead of `KeyError`-ing, and keep the handlers in
   :func:`handlers`.  The packed pages then still need the ManifoldKV attention
   implementation (shipped in-tree by
   `vllm-project/vllm#72859`), which this package's `vllm_backend` module
   exposes;
3. **nothing at all** -- with no vLLM installed `register()` is a no-op that
   returns a :class:`RegistrationResult` carrying an install hint.  Importing this
   module never raises because vLLM is missing.

Byte accounting is never re-derived here: every advertised number is
`manifold_kv.layout.PRESETS[dtype]` (v2 `B=64` wire format, K and V combined per
head per token).  For `D=128`: BF16 K+V is 512 B/head/token, `manifold_4b2b` is
108.0 B/head/token = 3.375 bpw = 4.7407x.
"""
from __future__ import annotations

import importlib
import importlib.util
import inspect
import logging
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from .layout import PRESETS, ManifoldKVConfig
from .vllm_backend import (
    HAVE_VLLM,
    ManifoldKVDTypeHandler,
    handler_for,
    page_geometry,
)

_LOG = logging.getLogger("manifold_kv")

#: Prefix every ManifoldKV `kv_cache_dtype` string carries.
DTYPE_PREFIX = "manifold_"

#: Accepted spellings that are not the canonical preset name.
DTYPE_ALIASES: Mapping[str, str] = {
    "mkv_": "manifold_",  # mkv_4b2b -> manifold_4b2b
    "manifoldkv_": "manifold_",
    "manifold-": "manifold_",
}

#: Environment variable read by `manifold-kv-serve`; also the in-tree knob.
DTYPE_ENV_VAR = "MANIFOLD_KV"

#: Modules probed for an upstream `register_kv_cache_dtype` hook, in priority order.
_HOOK_PROBE_PATHS: Tuple[str, ...] = (
    "vllm.config.cache",
    "vllm.utils.torch_utils",
    "vllm.v1.kv_cache_interface",
    "vllm.quantization.utils",
)

#: Modules that may hold `STR_DTYPE_TO_TORCH_DTYPE` for the fallback path.
_STR_DTYPE_MAP_PATHS: Tuple[str, ...] = (
    "vllm.utils",
    "vllm.config.cache",
)

INSTALL_HINT = (
    "vLLM is not installed, so no ManifoldKV kv_cache_dtype was registered. "
    "Install it with:  pip install 'manifold-kv[vllm]'"
)


# --------------------------------------------------------------------------
# dtype string handling
# --------------------------------------------------------------------------
def normalize_dtype(dtype: str) -> str:
    """Canonicalise a user-supplied `kv_cache_dtype` string.

    Case, surrounding whitespace, hyphens and the `mkv_`/`manifold-kv_` short
    spellings all normalise to the canonical preset name::

        >>> normalize_dtype("MKV-4b2b")
        'manifold_4b2b'
    """
    if not isinstance(dtype, str):
        raise TypeError("kv_cache_dtype must be a string, got %r" % (type(dtype).__name__,))
    s = dtype.strip().lower().replace("-", "_")
    for alias, canonical in DTYPE_ALIASES.items():
        alias = alias.replace("-", "_")
        if s.startswith(alias) and not s.startswith(canonical):
            s = canonical + s[len(alias) :]
            break
    return s


def is_manifold_dtype(dtype: str) -> bool:
    """True if `dtype` names a ManifoldKV preset (aliases included)."""
    try:
        return normalize_dtype(dtype) in PRESETS
    except TypeError:
        return False


def supported_dtypes() -> Tuple[str, ...]:
    """Every `kv_cache_dtype` string this package registers, in preset order."""
    return tuple(PRESETS)


def config_for_dtype(dtype: str) -> ManifoldKVConfig:
    """Resolve a `kv_cache_dtype` string to its frozen layout config."""
    name = normalize_dtype(dtype)
    if name not in PRESETS:
        raise ValueError(
            "unknown ManifoldKV kv_cache_dtype %r; expected one of %s"
            % (dtype, ", ".join(sorted(PRESETS)))
        )
    return PRESETS[name]


def preset_name_for_dtype(dtype: str) -> str:
    """Canonical preset name for `dtype` (raises `ValueError` when unknown)."""
    config_for_dtype(dtype)  # validates
    return normalize_dtype(dtype)


def handler_for_dtype(dtype: str) -> ManifoldKVDTypeHandler:
    """Handler object for `dtype`; usable with no vLLM installed."""
    return handler_for(normalize_dtype(dtype))


def handlers() -> Dict[str, ManifoldKVDTypeHandler]:
    """The local registry: one handler per preset, keyed by canonical dtype string.

    This is what the plugin would hand to vLLM.  It is populated regardless of
    whether vLLM is importable, so byte accounting stays testable on a laptop.
    """
    return {name: ManifoldKVDTypeHandler(dtype=name, cfg=cfg) for name, cfg in PRESETS.items()}


def describe_dtypes(num_kv_heads: int = 0) -> List[Dict[str, Any]]:
    """Byte accounting the plugin advertises, one row per `kv_cache_dtype`."""
    return [h.describe(num_kv_heads=num_kv_heads) for _, h in handlers().items()]


def bytes_per_head_per_token(dtype: str) -> float:
    """Advertised K+V bytes per (head, token) for `dtype`."""
    return handler_for_dtype(dtype).bytes_per_head_per_token()


def bytes_per_token(dtype: str, num_kv_heads: int) -> float:
    """Advertised K+V bytes per token at `num_kv_heads` KV heads."""
    return handler_for_dtype(dtype).bytes_per_token(num_kv_heads)


def compression_ratio(dtype: str) -> float:
    """ManifoldKV vs BF16-for-the-same-head-dim compression ratio."""
    return handler_for_dtype(dtype).compression_ratio


# --------------------------------------------------------------------------
# vLLM probing and registration
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class RegistrationResult:
    """Outcome of :func:`register`, i.e. exactly what the plugin told vLLM about."""

    vllm_available: bool
    hook: Optional[str]
    registered: Tuple[str, ...]
    reason: str
    errors: Tuple[str, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        """True when at least one ManifoldKV dtype reached vLLM."""
        return bool(self.registered)

    def __bool__(self) -> bool:  # so `if register():` reads naturally
        return self.ok


_REGISTRATION: Optional[RegistrationResult] = None


def have_vllm() -> bool:
    """True when vLLM is importable (probed without importing it)."""
    if HAVE_VLLM:
        return True
    try:
        return importlib.util.find_spec("vllm") is not None
    except (ImportError, ValueError):  # broken/partial install
        return False


def _find_hook() -> Tuple[Optional[str], Optional[Callable[..., Any]], Optional[Any], List[str]]:
    """Locate an upstream `register_kv_cache_dtype` hook.

    Returns `(module_path, callable, kv_quant_mode_custom, errors)`.
    """
    errors: List[str] = []
    hook_mod_path: Optional[str] = None
    hook: Optional[Callable[..., Any]] = None
    for mod_path in _HOOK_PROBE_PATHS:
        try:
            mod = importlib.import_module(mod_path)
        except Exception as exc:  # noqa: BLE001 - a missing module is expected
            errors.append("%s: %s" % (mod_path, exc))
            continue
        candidate = getattr(mod, "register_kv_cache_dtype", None)
        if callable(candidate):
            hook_mod_path, hook = mod_path, candidate
            break

    custom_mode = None
    for mod_path in ("vllm.config.cache", "vllm.v1.kv_cache_interface"):
        try:
            mod = importlib.import_module(mod_path)
        except Exception:  # noqa: BLE001
            continue
        mode_cls = getattr(mod, "KVQuantMode", None)
        custom_mode = getattr(mode_cls, "CUSTOM", None) if mode_cls is not None else None
        if custom_mode is not None:
            break
    return hook_mod_path, hook, custom_mode, errors


def _call_hook(
    hook: Callable[..., Any],
    name: str,
    handler: ManifoldKVDTypeHandler,
    kv_quant_mode_custom: Optional[Any],
) -> None:
    """Call `hook` using whichever call convention its signature declares.

    Upstream releases have shipped `register_kv_cache_dtype(name, handler)`,
    `register_kv_cache_dtype(name)`-returning-a-decorator, and a single
    `register_kv_cache_dtype(handler)`.  The arity is read from the signature and
    the decorator form is handled explicitly.
    """
    if kv_quant_mode_custom is not None and not hasattr(handler, "kv_quant_mode"):
        object.__setattr__(handler, "kv_quant_mode", kv_quant_mode_custom)

    try:
        sig = inspect.signature(hook)
        positional = [
            p
            for p in sig.parameters.values()
            if p.kind
            in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        n_positional = len(positional)
    except (ValueError, TypeError):  # builtins / C callables
        n_positional = 2

    if n_positional >= 2:
        hook(name, handler)
        return
    # One positional: either hook(name) -> decorator, or hook(handler).  The
    # parameter name breaks the tie; the retry covers anonymous signatures.
    single_param = positional[0].name.lower() if positional else ""
    if any(hint in single_param for hint in ("handler", "spec", "cls")):
        hook(handler)
        return
    try:
        result = hook(name)
    except Exception:
        hook(handler)  # single-argument form that wants the handler object
        return
    if callable(result):  # decorator form: hook(name) -> decorator
        result(handler)


def _fallback_str_dtype_map(custom_dtypes: Sequence[str]) -> Tuple[str, List[str]]:
    """Teach vLLM's `STR_DTYPE_TO_TORCH_DTYPE` the `manifold_*` names.

    Documented fallback for vLLM releases without a pluggable `kv_cache_dtype`
    hook: it makes `--kv-cache-dtype manifold_4b2b` resolve to `torch.uint8`
    instead of raising `KeyError` inside `CacheConfig`.
    """
    patched: List[str] = []
    for mod_path in _STR_DTYPE_MAP_PATHS:
        try:
            mod = importlib.import_module(mod_path)
        except Exception:  # noqa: BLE001
            continue
        table = getattr(mod, "STR_DTYPE_TO_TORCH_DTYPE", None)
        if not isinstance(table, dict):
            continue
        for name in custom_dtypes:
            table.setdefault(name, torch.uint8)
        patched.append(mod_path)
    return ("str_dtype_map_fallback" if patched else ""), patched


def _has_in_tree_manifold() -> bool:
    """True when the installed vLLM build already ships native in-tree
    ManifoldKV support (PR #72859), which must not be overwritten with
    `KVQuantMode.CUSTOM` handlers."""
    try:
        reg_mod = importlib.import_module("vllm.v1.attention.backends.registry")
        enum_cls = getattr(reg_mod, "AttentionBackendEnum", None)
        if enum_cls is not None and hasattr(enum_cls, "MANIFOLD_KV"):
            return True
    except Exception:  # noqa: BLE001
        pass
    try:
        kv_mod = importlib.import_module("vllm.v1.kv_cache_interface")
        qmode_cls = getattr(kv_mod, "KVQuantMode", None)
        if qmode_cls is not None and hasattr(qmode_cls, "MANIFOLD_2B2B"):
            return True
    except Exception:  # noqa: BLE001
        pass
    return False


def _has_vllm_backend_registry() -> bool:
    try:
        reg_mod = importlib.import_module("vllm.v1.attention.backends.registry")
        enum_cls = getattr(reg_mod, "AttentionBackendEnum", None)
        return enum_cls is not None and hasattr(enum_cls, "register")
    except Exception:  # noqa: BLE001
        return False


def register(force: bool = False) -> RegistrationResult:
    """Register every ManifoldKV `kv_cache_dtype` with vLLM.  Safe to call twice.

    Called by vLLM's `vllm.general_plugins` entry point at import time, and by
    `manifold_kv.plugin` as a plain function.  Never raises because vLLM is
    absent or because an upstream hook moved.
    """
    global _REGISTRATION
    if _REGISTRATION is not None and not force:
        return _REGISTRATION

    registry = handlers()
    dtypes = tuple(registry)

    if not have_vllm():
        result = RegistrationResult(
            vllm_available=False,
            hook=None,
            registered=(),
            reason=INSTALL_HINT,
        )
        _REGISTRATION = result
        _LOG.info("ManifoldKV: %s", INSTALL_HINT)
        return result

    if _has_in_tree_manifold():
        native = tuple(k for k in _BACKEND_ENUM_MAP if k in registry)
        reason = (
            "in-tree vLLM ManifoldKV support detected; skipping out-of-tree "
            "dtype/backend override to preserve native KVQuantMode.is_manifold"
        )
        result = RegistrationResult(
            vllm_available=True,
            hook="in_tree",
            registered=native,
            reason=reason,
        )
        _REGISTRATION = result
        _LOG.info("ManifoldKV: %s", reason)
        return result

    # When running against real vLLM with AttentionBackendEnum.register, only
    # expose presets backed by out-of-tree attention backends so unsupported
    # research presets cannot pass CLI validation and fail backend selection.
    if _has_vllm_backend_registry():
        reg_items = {k: v for k, v in registry.items() if k in _BACKEND_ENUM_MAP}
    else:
        reg_items = dict(registry)
    reg_dtypes = tuple(reg_items)

    hook_path, hook, custom_mode, errors = _find_hook()
    if hook is None:
        used, patched = _fallback_str_dtype_map(reg_dtypes)
        backend_notes = _install_vllm_backend_and_hooks()
        reason = (
            "no pluggable kv_cache_dtype hook found in vLLM; taught %s about %d ManifoldKV "
            "dtypes (%s) so --kv-cache-dtype manifold_* resolves to torch.uint8. "
            "Packed pages additionally need the ManifoldKV attention backend "
            "(vllm-project/vllm#72859), exposed as manifold_kv.vllm_backend.%s"
            % (
                ", ".join(patched) if patched else "no module",
                len(reg_dtypes),
                ", ".join(reg_dtypes),
                ("; " + "; ".join(backend_notes)) if backend_notes else "",
            )
        )
        result = RegistrationResult(
            vllm_available=True,
            hook=used or None,
            # The fallback only extends the dtype table; the local registry is what
            # carries the handlers, so advertise them either way.
            registered=reg_dtypes,
            reason=reason,
            errors=tuple(errors),
        )
        _REGISTRATION = result
        _LOG.warning("ManifoldKV: %s", reason)
        return result

    registered: List[str] = []
    hook_errors: List[str] = list(errors)
    for name, handler in reg_items.items():
        try:
            _call_hook(hook, name, handler, custom_mode)
            registered.append(name)
        except Exception as exc:  # noqa: BLE001 - one dtype must not kill the rest
            hook_errors.append("%s: %s" % (name, exc))

    if registered:
        backend_notes = _install_vllm_backend_and_hooks()
        reason = "registered %d ManifoldKV kv_cache_dtype(s) via %s.register_kv_cache_dtype%s%s" % (
            len(registered),
            hook_path,
            " with KVQuantMode.CUSTOM" if custom_mode is not None else "",
            ("; " + "; ".join(backend_notes)) if backend_notes else "",
        )
        _LOG.info("ManifoldKV: %s", reason)
    else:
        reason = "vLLM exposed register_kv_cache_dtype at %s but every registration failed" % (
            hook_path,
        )
        _LOG.error("ManifoldKV: %s (%s)", reason, "; ".join(hook_errors))

    result = RegistrationResult(
        vllm_available=True,
        hook=hook_path,
        registered=tuple(registered),
        reason=reason,
        errors=tuple(hook_errors),
    )
    _REGISTRATION = result
    return result


#: Out-of-tree vLLM backend enum names per production ManifoldKV preset.
_BACKEND_ENUM_MAP: Mapping[str, Tuple[str, str]] = {
    "manifold_2b2b": (
        "MANIFOLD_2B2B",
        "manifold_kv.vllm_attn_backend.Manifold2B2BBackend",
    ),
    "manifold_s4d_2b2b": (
        "MANIFOLD_S4D_2B2B",
        "manifold_kv.vllm_attn_backend.ManifoldS4D2B2BBackend",
    ),
    "manifold_4b4b": (
        "MANIFOLD_4B4B",
        "manifold_kv.vllm_attn_backend.Manifold4B4BBackend",
    ),
    "manifold_5b5b_fp16": (
        "MANIFOLD_5B5B_FP16",
        "manifold_kv.vllm_attn_backend.Manifold5B5BFP16Backend",
    ),
}


def _install_vllm_backend_and_hooks() -> List[str]:
    """Register the out-of-tree ManifoldKV attention backends and lightweight
    platform / model-loader hooks on stock (unpatched) vLLM.

    No-op when vLLM's attention backend registry is unavailable (e.g. in
    lightweight mock tests) or when in-tree PR #72859 already provides
    `AttentionBackendEnum.MANIFOLD_KV`.
    """
    notes: List[str] = []
    try:
        reg_mod = importlib.import_module("vllm.v1.attention.backends.registry")
    except Exception:  # noqa: BLE001
        return notes
    enum_cls = getattr(reg_mod, "AttentionBackendEnum", None)
    if enum_cls is None or not hasattr(enum_cls, "register"):
        return notes

    # If in-tree PR #72859 is already present, do not shadow its routing.
    if hasattr(enum_cls, "MANIFOLD_KV"):
        return notes

    registered_enums: Dict[str, Any] = {}
    for dtype, (enum_name, cls_path) in _BACKEND_ENUM_MAP.items():
        if hasattr(enum_cls, enum_name):
            registered_enums[dtype] = getattr(enum_cls, enum_name)
        else:
            try:
                registered_enums[dtype] = enum_cls.register(enum_name, cls_path)
            except Exception as exc:  # noqa: BLE001
                _LOG.debug("ManifoldKV: skipped backend enum %s (%s)", enum_name, exc)

    if not registered_enums:
        return notes
    notes.append("registered %d out-of-tree attention backends" % len(registered_enums))

    # 1. CUDA platform backend routing for manifold_* dtypes (only if CUDA is
    # active or already imported, so we never drag in unnecessary platforms).
    want_cuda = "vllm.platforms.cuda" in sys.modules or torch.cuda.is_available()
    if want_cuda:
        try:
            cuda_mod = importlib.import_module("vllm.platforms.cuda")
            cuda_cls = getattr(cuda_mod, "CudaPlatformBase", None) or getattr(
                cuda_mod, "CudaPlatform", None
            )
            if cuda_cls is not None and not getattr(
                cuda_cls, "_mkv_plugin_patched", False
            ):
                orig_cuda_get = cuda_cls.get_attn_backend_cls.__func__

                @classmethod  # type: ignore[misc]
                def _mkv_cuda_get_attn_backend_cls(
                    cls, selected_backend, attn_selector_config, *args, **kwargs
                ):
                    kv_dtype = getattr(attn_selector_config, "kv_cache_dtype", None)
                    if selected_backend is None and kv_dtype in registered_enums:
                        selected_backend = registered_enums[kv_dtype]
                    return orig_cuda_get(
                        cls, selected_backend, attn_selector_config, *args, **kwargs
                    )

                cuda_cls.get_attn_backend_cls = _mkv_cuda_get_attn_backend_cls
                cuda_cls._mkv_plugin_patched = True
                notes.append("hooked %s" % cuda_cls.__name__)
        except Exception:  # noqa: BLE001
            pass

    # 2. Intel XPU platform backend routing for manifold_* dtypes.
    # Never unconditionally import `vllm.platforms.xpu` on CUDA hosts because
    # its top-level import overrides `torch.accelerator.get_memory_info` and
    # `FLASH_ATTN_MLA` when `vllm_xpu_kernels` is installed.
    has_xpu = hasattr(torch, "xpu") and bool(torch.xpu.is_available())
    if "vllm.platforms.xpu" in sys.modules or has_xpu:
        try:
            xpu_mod = importlib.import_module("vllm.platforms.xpu")
            xpu_cls = getattr(xpu_mod, "XPUPlatformBase", None) or getattr(
                xpu_mod, "XPUPlatform", None
            )
            if xpu_cls is not None and not getattr(
                xpu_cls, "_mkv_plugin_patched", False
            ):
                orig_xpu_get = xpu_cls.get_attn_backend_cls.__func__

                @classmethod  # type: ignore[misc]
                def _mkv_xpu_get_attn_backend_cls(
                    cls, selected_backend, attn_selector_config, *args, **kwargs
                ):
                    kv_dtype = getattr(attn_selector_config, "kv_cache_dtype", None)
                    if selected_backend is None and kv_dtype in registered_enums:
                        return registered_enums[kv_dtype].get_path()
                    return orig_xpu_get(
                        cls, selected_backend, attn_selector_config, *args, **kwargs
                    )

                xpu_cls.get_attn_backend_cls = _mkv_xpu_get_attn_backend_cls
                xpu_cls._mkv_plugin_patched = True
                notes.append("hooked %s" % xpu_cls.__name__)
        except Exception:  # noqa: BLE001
            pass

    # 3. Hybrid + skip-layers block-size alignment hook on stock vLLM
    try:
        plat_iface = importlib.import_module("vllm.platforms.interface")
        plat_cls = getattr(plat_iface, "Platform", None)
        if (
            plat_cls is not None
            and hasattr(plat_cls, "_align_hybrid_block_size")
            and not getattr(plat_cls, "_mkv_hybrid_patched", False)
        ):
            orig_align_hybrid = plat_cls._align_hybrid_block_size.__func__

            @classmethod  # type: ignore[misc]
            def _mkv_align_hybrid_block_size(cls, vllm_config, backend_cls):
                cache_dtype = getattr(
                    getattr(vllm_config, "cache_config", None), "cache_dtype", ""
                )
                if (
                    isinstance(cache_dtype, str)
                    and cache_dtype in _BACKEND_ENUM_MAP
                    and not getattr(vllm_config.model_config, "use_mla", False)
                ):
                    from manifold_kv.vllm_attn_backend import MANIFOLD_BACKEND_CLASSES

                    mkv_cls = MANIFOLD_BACKEND_CLASSES.get(cache_dtype)
                    if mkv_cls is not None:
                        backend_cls = mkv_cls
                return orig_align_hybrid(cls, vllm_config, backend_cls)

            plat_cls._align_hybrid_block_size = _mkv_align_hybrid_block_size
            plat_cls._mkv_hybrid_patched = True
            notes.append("hooked Platform._align_hybrid_block_size")
    except Exception:  # noqa: BLE001
        pass

    # 4. Post-load QK-norm Cauchy-Schwarz preconditioning attachment across
    # BaseModelLoader and subclasses that override load_model without super().
    def _wrap_load_model(orig_fn):
        def _mkv_load_model(self, vllm_config, model_config, *args, **kwargs):
            model = orig_fn(self, vllm_config, model_config, *args, **kwargs)
            cache_dtype = getattr(
                getattr(vllm_config, "cache_config", None), "cache_dtype", ""
            )
            if isinstance(cache_dtype, str) and cache_dtype.startswith("manifold_"):
                from manifold_kv.vllm_ops import attach_manifold_qk_norm_weights

                n_qk = attach_manifold_qk_norm_weights(model)
                if n_qk > 0:
                    _LOG.info(
                        "ManifoldKV plugin attached post-RoPE Cauchy-Schwarz "
                        "preconditioning to %d QK-norm attention layers.",
                        n_qk,
                    )
            return model

        return _mkv_load_model

    for loader_mod_path, loader_cls_name in (
        ("vllm.model_executor.model_loader.base_loader", "BaseModelLoader"),
        (
            "vllm.model_executor.model_loader.ipc_weight_cache_loader",
            "IpcWeightCacheLoader",
        ),
        (
            "vllm.model_executor.model_loader.modelexpress_loader",
            "ModelExpressModelLoader",
        ),
        (
            "vllm.model_executor.model_loader.tensorizer_loader",
            "TensorizerLoader",
        ),
    ):
        try:
            loader_mod = importlib.import_module(loader_mod_path)
            loader_cls = getattr(loader_mod, loader_cls_name, None)
            if (
                loader_cls is not None
                and "load_model" in loader_cls.__dict__
                and not getattr(loader_cls, "_mkv_plugin_patched", False)
            ):
                loader_cls.load_model = _wrap_load_model(loader_cls.load_model)
                loader_cls._mkv_plugin_patched = True
                notes.append("hooked %s" % loader_cls_name)
        except Exception:  # noqa: BLE001
            pass

    return notes


def registered_dtypes() -> Tuple[str, ...]:
    """dtypes that actually reached vLLM (empty without vLLM, by design)."""
    return register().registered


def reset_registration() -> None:
    """Forget the cached :func:`register` result (tests, re-registration)."""
    global _REGISTRATION
    _REGISTRATION = None


def preset_from_env() -> Optional[str]:
    """Read the `MANIFOLD_KV` environment knob, validated against the presets."""
    raw = os.environ.get(DTYPE_ENV_VAR, "").strip()
    if not raw:
        return None
    return preset_name_for_dtype(raw)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """`python -m manifold_kv.plugin` -- print what this install would register."""
    import argparse
    import json

    parser = argparse.ArgumentParser(
        prog="python -m manifold_kv.plugin",
        description="Show the ManifoldKV kv_cache_dtype table and registration status.",
    )
    parser.add_argument("--json", action="store_true", help="emit JSON instead of text")
    parser.add_argument("--num-kv-heads", type=int, default=8, help="KV heads for bytes/token")
    args = parser.parse_args(list(argv) if argv is not None else None)

    result = register()
    rows = describe_dtypes(num_kv_heads=args.num_kv_heads)
    if args.json:
        print(
            json.dumps(
                {
                    "vllm_available": result.vllm_available,
                    "hook": result.hook,
                    "registered": list(result.registered),
                    "reason": result.reason,
                    "dtypes": rows,
                },
                indent=2,
            )
        )
        return 0

    print("ManifoldKV kv_cache_dtype table (v2 B=64 wire format, K+V per head per token)")
    print(
        "%-24s %5s %5s %8s %9s %8s %12s"
        % ("dtype", "K", "V", "bpw-coord", "B/head/tok", "ratio", "B/tok@H")
    )
    for row in rows:
        print(
            "%-24s %5d %5d %9.3f %10.1f %8.3fx %11.0f"
            % (
                row["dtype"],
                row["k_bits"],
                row["v_bits"],
                row["bits_per_coordinate"],
                row["bytes_per_head_per_token"],
                row["compression_ratio"],
                row.get("bytes_per_token", float("nan")),
            )
        )
    print()
    print("vllm available: %s" % result.vllm_available)
    print("registration:   %s" % result.reason)
    return 0


__all__ = [
    "DTYPE_PREFIX",
    "DTYPE_ALIASES",
    "DTYPE_ENV_VAR",
    "INSTALL_HINT",
    "RegistrationResult",
    "ManifoldKVDTypeHandler",
    "register",
    "registered_dtypes",
    "reset_registration",
    "have_vllm",
    "handlers",
    "describe_dtypes",
    "normalize_dtype",
    "is_manifold_dtype",
    "supported_dtypes",
    "config_for_dtype",
    "preset_name_for_dtype",
    "handler_for_dtype",
    "bytes_per_head_per_token",
    "bytes_per_token",
    "compression_ratio",
    "page_geometry",
    "preset_from_env",
]

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
