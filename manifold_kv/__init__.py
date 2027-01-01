"""Backward-compatibility shim for `manifold_kv` -> `gigakv`.

GigaKV (`gigakv`, v0.5.0+) replaces the `manifold_kv` package name while
preserving 100% backward compatibility for existing integrators (`import
manifold_kv`, `from manifold_kv import codec, vllm_ops, vllm_attn_backend,
plugin`, `python -m manifold_kv.serve`, and `manifold_*` dtype aliases).
"""
from __future__ import annotations

import importlib
from typing import Any

import gigakv as _gigakv
from gigakv import (
    DEFAULT_PRESET,
    PRESETS,
    ManifoldKVConfig,
    __all__,
    __version__,
    absorb_value_rotation_into_model,
    apply_profile,
    list_dtypes,
    preset,
    register,
)

_SUBMODULES = frozenset(
    {
        "codec",
        "conformance",
        "kernels",
        "kernels_hopper",
        "lattice",
        "layout",
        "plugin",
        "serve",
        "vllm_attn_backend",
        "vllm_backend",
        "vllm_ops",
    }
)


def __getattr__(name: str) -> Any:
    """Lazily resolve `manifold_kv.<submod>` shims and forward attributes to `gigakv`."""
    if name in _SUBMODULES:
        try:
            return importlib.import_module(f"{__name__}.{name}")
        except ImportError as exc:
            if name == "vllm_attn_backend":
                raise AttributeError(
                    f"module {__name__!r} has no attribute {name!r} "
                    f"(optional dependency missing: {exc})"
                ) from exc
            raise
    return getattr(_gigakv, name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(dir(_gigakv)) | _SUBMODULES)
