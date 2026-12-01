"""levin-phase-floor prompt 08 Part A: load 07d Part A''s scripts (copied byte for byte into ``from_07d_a2/``) beside
07d's census harness. New in 08 Part A.

Part A''s scripts import their own ``prov`` (``from_07d_a2/prov.py``), whose name this directory's census ``prov.py``
holds. ``load(*names)`` imports the named Part A' modules with ``from_07d_a2/`` first on ``sys.path`` and Part A''s
``prov`` in ``sys.modules["prov"]`` for the import only, then restores both. Nothing in the copies is changed; the
modules keep references to Part A''s prov (its constants are paths and SHA-256s of Part A''s records, read only).
"""

import importlib
import importlib.util
import sys
from pathlib import Path

A2 = Path(__file__).resolve().parent / "from_07d_a2"


def load(*names):
    saved_prov = sys.modules.get("prov")
    spec = importlib.util.spec_from_file_location("prov", A2 / "prov.py")
    a2prov = importlib.util.module_from_spec(spec)
    sys.modules["prov"] = a2prov
    spec.loader.exec_module(a2prov)
    sys.path.insert(0, str(A2))
    try:
        mods = []
        for n in names:
            if n in sys.modules and not str(getattr(sys.modules[n], "__file__", "")).startswith(str(A2)):
                raise RuntimeError(f"{n} is already imported from elsewhere")
            mods.append(importlib.import_module(n))
    finally:
        sys.path.remove(str(A2))
        if saved_prov is None:
            del sys.modules["prov"]
        else:
            sys.modules["prov"] = saved_prov
    for m in mods:
        if not str(Path(m.__file__).resolve()).startswith(str(A2)):
            raise RuntimeError(f"{m.__name__} loaded from {m.__file__}")
    return mods if len(mods) > 1 else mods[0]
