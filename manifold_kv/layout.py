"""Backward-compatibility shim for `manifold_kv.layout` -> `gigakv.layout`."""
from __future__ import annotations

import importlib
import sys

_mod = importlib.import_module("gigakv.layout")
if __name__.startswith("manifold_kv."):
    sys.modules[__name__] = _mod
