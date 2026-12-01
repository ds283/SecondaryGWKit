"""levin-phase-floor prompt 08 Part A: the registered plan of the 48-point second pass (ref48_bm_08.py run), six workers,
each projected at 9.6e-5 s an evaluation (diag5's measured rate), (512 + 1,024 + 2,048 x 0.27) x 48 evaluations a piece.
Usage: python -B plan_ref48_08.py LABEL SELECTION_JSON OUT_DIR
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov08 import PY, ROOT, TREE, header_dict  # noqa: E402
import ref48_bm_08 as RB  # noqa: E402

label, sel_p, out_dir = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
plan_p = ROOT / "state" / f"plan_{label}.json"
if plan_p.exists():
    raise SystemExit(f"{plan_p} exists")
sel = json.loads(sel_p.read_text())["leaves"]
share = RB.deal(sel, 6)
per_piece = 9.6e-5 * 48 * (512 + 1024 + 0.27 * 2048)
jobs = [{"name": f"{label}-w{i}", "pythonpath": str(TREE), "projected_s": per_piece * sum(sel[j]["n_pieces"] for j in s),
         "argv": ["/usr/bin/env", "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", "VECLIB_MAXIMUM_THREADS=1", PY, "-B",
                  str(ROOT / "scripts" / "ref48_bm_08.py"), "run", str(sel_p), str(i), "6", out_dir]}
        for i, s in enumerate(share)]
plan = {"label": label, "header": header_dict(__file__, inputs=[sel_p]), "backstop_s": 6 * 3600.0, "backstop_divisor": 6,
        "check_after_s": 3600.0, "stages": [{"name": "ref48", "max_parallel": 6, "jobs": jobs}]}
plan_p.write_text(json.dumps(plan, indent=1))
print(f"{plan_p}: {len(jobs)} jobs, projected max {max(j['projected_s'] for j in jobs):.0f} s, summed "
      f"{sum(j['projected_s'] for j in jobs):.0f} s")
