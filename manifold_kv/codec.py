"""Backward-compatibility shim for `manifold_kv.codec` -> `gigakv.codec`."""
from __future__ import annotations

import importlib
import sys

_mod = importlib.import_module("gigakv.codec")
if __name__.startswith("manifold_kv."):
    sys.modules[__name__] = _mod
