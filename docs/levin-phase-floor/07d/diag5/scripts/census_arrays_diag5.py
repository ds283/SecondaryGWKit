"""levin-phase-floor 07d diag5 (new in diag5): 07d's census worker's region-array recorders, read from the worker itself.

07d's census ``worker.py`` (copied byte for byte into scripts/from_07d_census/) cannot be imported from diag5's scripts:
its ``prov.py`` asserts the census's directory depth. So this module reads the worker's source with ``ast`` and executes,
unchanged, only the definitions the replay comparison needs -- ``region_arrays``, ``_region_arrays_06a``,
``_region_arrays_06c``, ``_opt``, ``_region_arrays_06g``, ``_region_arrays_07`` and the constant
``VALUE_KIND_CODE_06G`` -- in a namespace holding numpy as ``np``. Each executed definition's source segment is the
worker's text exactly (``SOURCE_SHA256`` is the worker file's SHA-256, recorded by the replay).
"""

import ast
import hashlib
from pathlib import Path

import numpy as np

WORKER = Path(__file__).resolve().parent / "from_07d_census" / "worker.py"
NAMES = ("VALUE_KIND_CODE_06G", "region_arrays", "_region_arrays_06a", "_region_arrays_06c", "_opt",
         "_region_arrays_06g", "_region_arrays_07")
SOURCE_SHA256 = hashlib.sha256(WORKER.read_bytes()).hexdigest()


def load():
    src = WORKER.read_text()
    tree = ast.parse(src)
    ns = {"np": np}
    found = []
    for node in tree.body:
        name = None
        if isinstance(node, ast.FunctionDef):
            name = node.name
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
        if name in NAMES:
            exec(compile(ast.get_source_segment(src, node), str(WORKER), "exec"), ns)
            found.append(name)
    missing = set(NAMES) - set(found)
    if missing:
        raise RuntimeError(f"not found in the worker: {missing}")
    return ns
