"""levin-phase-floor prompt 08 Part A (section 2.2): the plan of the registered knot pass. New in 08 Part A.
One job per 07d census worker (16), knots_worker_08.py, at most six at once, each projected from the smoke (49 s of
context and producers, about 0.4 s a unit with calls). Writes state/plan_knots.json; refuses to overwrite.
Usage: python -B plan_knots_08.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov08 import CENSUS_RUN, PY, ROOT, TREE, header_dict  # noqa: E402

out = ROOT / "state" / "plan_knots.json"
if out.exists():
    raise SystemExit(f"{out} exists")
workers = sorted(p.name[len("regions_"):-len(".pkl")] for p in CENSUS_RUN.glob("regions_*.pkl"))
assert len(workers) == 16
(ROOT / "state" / "knots").mkdir(exist_ok=False)
jobs = [{"name": f"knots-{w}", "pythonpath": str(TREE), "projected_s": 600.0,
         "argv": ["/usr/bin/env", "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", "VECLIB_MAXIMUM_THREADS=1", PY, "-B",
                  str(ROOT / "scripts" / "knots_worker_08.py"), w, str(ROOT / "state" / "knots" / w)]}
        for w in workers]
plan = {"label": "knots", "header": header_dict(__file__), "backstop_s": 7200.0, "backstop_divisor": 6,
        "check_after_s": 1800.0, "stages": [{"name": "knots", "max_parallel": 6, "jobs": jobs}]}
out.write_text(json.dumps(plan, indent=1))
print(f"{out}: {len(jobs)} jobs, projected {sum(j['projected_s'] for j in jobs) / 6 / 60:.0f} min at six")
