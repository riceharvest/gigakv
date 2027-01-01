"""Backward-compatibility shim for `manifold_kv.vllm_backend` -> `gigakv.vllm_backend`."""
from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("gigakv.vllm_backend")
