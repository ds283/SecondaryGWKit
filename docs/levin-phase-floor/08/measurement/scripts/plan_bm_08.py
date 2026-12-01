"""levin-phase-floor prompt 08 Part A (section 2.3): a registered run's plan of leaf_bm_08.py jobs. New in 08 Part A.
Each spec named is split into NPARTS parts (leaf j to part j % NPARTS), one job per part, six at once, projected by the
probe's model (2 s + 0.15 s per knot a leaf, x 1.5). Usage: python -B plan_bm_08.py LABEL NPARTS SPEC_NAME [SPEC_NAME ...]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov08 import PY, ROOT, TREE, header_dict  # noqa: E402

label, nparts, names = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
plan_p = ROOT / "state" / f"plan_{label}.json"
if plan_p.exists():
    raise SystemExit(f"{plan_p} exists")
jobs = []
for n in names:
    sp = ROOT / "state" / f"bm_spec_{n}.json"
    ls = json.loads(sp.read_text())["leaves"]
    for i in range(nparts):
        mine = [l for j, l in enumerate(ls) if j % nparts == i]
        proj = 1.5 * sum(2 + 0.15 * max(l["census"].get("knots_all") or 0, 0) for l in mine)
        jobs.append({"name": f"bm-{n}-p{i}", "pythonpath": str(TREE), "projected_s": proj,
                     "argv": ["/usr/bin/env", "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", "VECLIB_MAXIMUM_THREADS=1",
                              PY, "-B", str(ROOT / "scripts" / "leaf_bm_08.py"), str(sp), str(ROOT / "out" / "bm" / n),
                              str(i), str(nparts)]})
jobs.sort(key=lambda j: -j["projected_s"])
plan = {"label": label, "header": header_dict(__file__), "backstop_s": 4 * 3600.0, "backstop_divisor": 6,
        "check_after_s": 2400.0, "stages": [{"name": "bm", "max_parallel": 6, "jobs": jobs}]}
plan_p.write_text(json.dumps(plan, indent=1))
print(f"{plan_p}: {len(jobs)} jobs, projected {sum(j['projected_s'] for j in jobs):.0f} s summed")
