"""gigakv -- training-free 2-5 bit paged KV-cache compression for stock vLLM.

v2 wire format: `B=64` sub-blocks, FP16 rotated DC centering `mu_b`, and a
**0-byte** sign gate `g_t` packed into bit 15 of the positive FP16 per-token
scale.  Primary presets are `giga_5b5b` (default, quality-first) and `giga_4b4b`
(density/throughput), with full backward-compatible `manifold_*` aliases and a
`manifold_kv` re-export shim.

Public surface::

    import gigakv
    gigakv.PRESETS[gigakv.DEFAULT_PRESET].compression_ratio

    from gigakv import codec
    packed = codec.encode(k, v, gigakv.preset())
    k_hat, v_hat = codec.decode(packed, gigakv.preset())

    import gigakv.plugin as plugin              # safe with no vLLM installed
    plugin.register()                           # what vLLM's general_plugins entry point calls

The vLLM integration is out-of-tree: nothing here imports vLLM at module scope
except :mod:`gigakv.vllm_backend`, which degrades to `HAVE_VLLM = False`.
"""
from __future__ import annotations

from typing import Any, Dict

from .layout import PRESETS, GigaKVConfig, ManifoldKVConfig

#: Package version; keep in sync with `pyproject.toml`.
__version__ = "0.5.4"

#: Convenience: the headline preset (`giga_5b5b` when registered, else legacy headline).
DEFAULT_PRESET = "giga_5b5b" if "giga_5b5b" in PRESETS else "manifold_4b2b"

__all__ = [
    "__version__",
    "DEFAULT_PRESET",
    "PRESETS",
    "GigaKVConfig",
    "ManifoldKVConfig",
    "register",
    "apply_profile",
    "absorb_value_rotation_into_model",
    "list_dtypes",
    "preset",
]

# Submodules imported lazily so that `import gigakv` stays cheap and never
# pulls in triton (`kernels` probes for it) or vLLM.
_LAZY = {
    "codec": "gigakv.codec",
    "conformance": "gigakv.conformance",
    "kernels": "gigakv.kernels",
    "kernels_hopper": "gigakv.kernels_hopper",
    "lattice": "gigakv.lattice",
    "layout": "gigakv.layout",
    "plugin": "gigakv.plugin",
    "serve": "gigakv.serve",
    "vllm_attn_backend": "gigakv.vllm_attn_backend",
    "vllm_backend": "gigakv.vllm_backend",
    "vllm_ops": "gigakv.vllm_ops",
}


def __getattr__(name: str) -> Any:
    """Import submodules on first attribute access."""
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError("module %r has no attribute %r" % (__name__, name))
    import importlib

    try:
        return importlib.import_module(target)
    except ImportError as exc:
        if name == "vllm_attn_backend":
            raise AttributeError(
                "module %r has no attribute %r (optional dependency missing: %s)"
                % (__name__, name, exc)
            ) from exc
        raise


def __dir__() -> list[str]:
    return sorted(set(__all__) | set(_LAZY))


def preset(name: str = DEFAULT_PRESET) -> ManifoldKVConfig:
    """Look up a preset by name (accepts `giga_*`, `manifold_*`, and short aliases)."""
    if name in PRESETS:
        return PRESETS[name]
    s = str(name).strip().lower().replace("-", "_")
    for prefix, canon in (
        ("gkv_", "giga_"),
        ("gigakv_", "giga_"),
        ("giga_kv_", "giga_"),
        ("mkv_", "manifold_"),
        ("manifoldkv_", "manifold_"),
        ("manifold_kv_", "manifold_"),
    ):
        if s.startswith(prefix):
            s = canon + s[len(prefix) :]
            break
    if s == "manifold_5b5b":
        s = "manifold_5b5b_fp16"
    try:
        return PRESETS[s]
    except KeyError:
        raise ValueError(
            "unknown preset %r; expected one of %s" % (name, ", ".join(sorted(PRESETS)))
        ) from None


def list_dtypes() -> Dict[str, float]:
    """`{kv_cache_dtype: bytes_per_head_per_token}` for every shipped preset."""
    return {name: float(cfg.bytes_per_head_per_token) for name, cfg in PRESETS.items()}


def register(*args: Any, **kwargs: Any) -> Any:
    """Register GigaKV (+ backward-compat ManifoldKV) kv_cache_dtypes with vLLM.

    Thin forwarder to :func:`gigakv.plugin.register` so that both
    `gigakv.register()` and the `vllm.general_plugins` entry point
    `gigakv.plugin:register` work.
    """
    from . import plugin

    return plugin.register(*args, **kwargs)


def apply_profile(*args: Any, **kwargs: Any) -> Any:
    """Apply a named GigaKV serving profile (e.g. `enterprise`)."""
    from . import plugin

    return plugin.apply_profile(*args, **kwargs)


def absorb_value_rotation_into_model(*args: Any, **kwargs: Any) -> int:
    """Absorb RoPE-free `R_v`/`R_v^T` into `W_V`/`W_O` for zero online V/O rotation GEMMs."""
    from . import plugin

    return plugin.absorb_value_rotation_into_model(*args, **kwargs)
