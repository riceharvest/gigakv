"""Backward-compatibility shim for `manifold_kv.lattice` -> `gigakv.lattice`."""
from __future__ import annotations

import importlib
import sys

_mod = importlib.import_module("gigakv.lattice")
if __name__.startswith("manifold_kv."):
    sys.modules[__name__] = _mod
