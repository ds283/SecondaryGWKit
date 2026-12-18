"""
handover prompt 25 section 2.4 item 4: B2's R object, re-run at the dispatch SHA fa91dc6a8 with
B2's unchanged b2_cells.py (SHA-256 0a8ae0eb...), apart from the ladder.

The dispatch tree is `git archive fa91dc6a8` extracted at var/handover-25/dispatch-tree (B2's
harness imports test_quadsource_integral.Case, which Part A changed, so it cannot run on the
branch). This wrapper runs that tree's docs/handover/b2/scripts/b2_cells.py as __main__ (runpy,
so its own __file__, repository discovery and SHA-256 are its own) and afterwards writes which
file every module that matters was imported from, so the record shows the tree it ran on.

    python -B b2r_control.py SHAPE X_RESP OUT.json
"""

import hashlib
import json
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TREE = HERE.parent / "dispatch-tree"
B2 = TREE / "docs" / "handover" / "b2" / "scripts" / "b2_cells.py"
EXPECTED = "0a8ae0ebdf6ff0727a46d3f8b02eca14ae2aa51df329a4d266674ca04519f931"

shape, x_resp, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]).resolve()
digest = hashlib.sha256(B2.read_bytes()).hexdigest()
if digest != EXPECTED:
    raise SystemExit(
        f"b2_cells.py in the dispatch tree hashes {digest}, not {EXPECTED}"
    )
sys.argv = [str(B2), "--cell", shape, x_resp, "R", "--out", str(out)]
code = 0
try:
    runpy.run_path(str(B2), run_name="__main__")
except SystemExit as exc:
    code = exc.code
modules = {
    name: getattr(sys.modules.get(name), "__file__", None)
    for name in (
        "ComputeTargets.QuadSourceIntegral",
        "ComputeTargets.phase_groups",
        "ComputeTargets.TkSourceFunctions",
        "ComputeTargets.tests.test_quadsource_integral",
        "AdaptiveLevin.levin_quadrature",
        "realistic_large_x",
    )
}
outside = {k: v for k, v in modules.items() if v is None or not v.startswith(str(TREE))}
side = out.with_suffix(".imports.json")
side.write_text(
    json.dumps(
        {
            "b2_cells_sha256": digest,
            "exit": code,
            "modules": modules,
            "outside_tree": outside,
        },
        indent=1,
    )
)
print(json.dumps({"exit": code, "outside_tree": outside}))
sys.exit(code if isinstance(code, int) else 1)
