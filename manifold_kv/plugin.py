"""Backward-compatibility shim for `manifold_kv.plugin` -> `gigakv.plugin`."""
from __future__ import annotations

import importlib
import sys

_mod = importlib.import_module("gigakv.plugin")
if __name__ == "__main__":
    raise SystemExit(_mod.main())
if __name__.startswith("manifold_kv."):
    sys.modules[__name__] = _mod
else:
    main = _mod.main
