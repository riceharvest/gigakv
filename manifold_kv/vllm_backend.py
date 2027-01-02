"""Backward-compatibility shim for `manifold_kv.vllm_backend` -> `gigakv.vllm_backend`."""
from __future__ import annotations

import importlib
import sys

_mod = importlib.import_module("gigakv.vllm_backend")
if __name__.startswith("manifold_kv."):
    sys.modules[__name__] = _mod
