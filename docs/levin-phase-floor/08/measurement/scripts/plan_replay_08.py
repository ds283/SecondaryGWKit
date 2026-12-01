"""levin-phase-floor prompt 08 Part A (section 2.5): the registered plan of the replays: 07d's code ("tree") first, then
each variant, each over state/sids_replay.txt in six parts (sid j to part j % 6). The tree's stage stops the run if a
part fails (a replay that does not reproduce its record is a stop, prompt section 8, judged afterwards from the
records). Projected from Part A''s V93T10 replay walls (3,893 s summed over 4,220 calls) x 1.5 for the tree and x 3 a
variant. Usage: python -B plan_replay_08.py LABEL VARIANT [VARIANT ...]
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov08 import PY, ROOT, TREE, header_dict  # noqa: E402

label, variants = sys.argv[1], sys.argv[2:]
plan_p = ROOT / "state" / f"plan_{label}.json"
if plan_p.exists():
    raise SystemExit(f"{plan_p} exists")
sids_p = ROOT / "state" / "sids_replay.txt"
stages = []
for v in ["tree"] + variants:
    f = 1.5 if v == "tree" else 3.0
    jobs = [{"name": f"replay-{v}-p{i}", "pythonpath": str(TREE), "projected_s": 3893.0 * f / 6,
             "argv": ["/usr/bin/env", "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", "VECLIB_MAXIMUM_THREADS=1", PY,
                      "-B", str(ROOT / "scripts" / "replay_08.py"), v, str(ROOT / "out" / "replays"), str(sids_p),
                      str(i), "6"]} for i in range(6)]
    stages.append({"name": f"replay-{v}", "max_parallel": 6, "jobs": jobs, "stop_on_fail": v == "tree"})
plan = {"label": label, "header": header_dict(__file__, inputs=[sids_p]), "backstop_s": 8 * 3600.0,
        "backstop_divisor": 6, "check_after_s": 3600.0, "stages": stages}
plan_p.write_text(json.dumps(plan, indent=1))
print(f"{plan_p}: {len(stages)} stages, projected {sum(j['projected_s'] for s in stages for j in s['jobs']) / 6 / 3600:.2f} h")
