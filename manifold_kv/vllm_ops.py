"""Backward-compatibility shim for `manifold_kv.vllm_ops` -> `gigakv.vllm_ops`."""
from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("gigakv.vllm_ops")
