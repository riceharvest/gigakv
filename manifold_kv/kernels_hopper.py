"""Backward-compatibility shim for `manifold_kv.kernels_hopper` -> `gigakv.kernels_hopper`."""
from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("gigakv.kernels_hopper")
