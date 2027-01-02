"""Backward-compatibility shim for `manifold_kv.vllm_ops` -> `gigakv.vllm_ops`."""
from __future__ import annotations

import importlib
import sys

_mod = importlib.import_module("gigakv.vllm_ops")
if __name__.startswith("manifold_kv."):
    sys.modules[__name__] = _mod
