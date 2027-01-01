"""Backward-compatibility shim for `manifold_kv.codec` -> `gigakv.codec`."""
from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("gigakv.codec")
