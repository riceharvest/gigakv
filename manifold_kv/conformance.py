"""Backward-compatibility shim for `manifold_kv.conformance` -> `gigakv.conformance`."""
from __future__ import annotations

import importlib
import sys

sys.modules[__name__] = importlib.import_module("gigakv.conformance")
