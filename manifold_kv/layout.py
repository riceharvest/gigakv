"""Backward-compatibility shim for `manifold_kv.layout` -> `gigakv.layout`."""
from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("gigakv.layout")
