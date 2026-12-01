"""levin-phase-floor prompt 08 Part A: capture specs for capture_worker_08.py, and a registered-run plan for them. New
in 08 Part A.

Input: a JSON list of [uid, index] (the calls to capture). Units are grouped by 07d's census worker (its spec file names
the worker's units; a unit belongs to the worker whose spec lists it), one capture spec per worker holding the requested
units in the census worker's own order, so that each producer cache is built once, as the census built it. Writes
SPEC_DIR/<label>-<worker>.json and PLAN_JSON (run_08.py's plan: one job per spec, six at once, projected from the census
records: 60 s of context and producers per spec plus 1 s a unit).
Usage: python -B plan_capture_08.py LABEL CALLS_JSON SPEC_DIR OUT_DIR PLAN_JSON
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov08 import CENSUS_RUN, PY, ROOT, TREE, header_dict  # noqa: E402


def main():
    label, calls_p, spec_dir, out_dir, plan_p = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), \
        Path(sys.argv[5])
    if plan_p.exists():
        raise SystemExit(f"{plan_p} exists")
    want = {}
    for uid, idx in json.loads(calls_p.read_text()):
        want.setdefault(uid, set()).add(int(idx))
    spec_dir.mkdir(parents=True, exist_ok=False)
    jobs = []
    found = set()
    for sp in sorted(CENSUS_RUN.glob("spec_*.json")):
        w = sp.stem[len("spec_"):]
        units = []
        for u in json.loads(sp.read_text())["units"]:
            if u["uid"] in want:
                units.append({"uid": u["uid"], "rtol": u["rtol"], "shard": u["shard"], "serial": u["serial"],
                              "capture": sorted(want[u["uid"]])})
                found.add(u["uid"])
        if not units:
            continue
        name = f"{label}-{w}"
        p = spec_dir / f"{name}.json"
        p.write_text(json.dumps({"name": name, "worker": w, "units": units}, indent=1))
        jobs.append({"name": f"capture-{name}", "pythonpath": str(TREE), "projected_s": 60.0 + 1.0 * len(units),
                     "argv": ["/usr/bin/env", "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", "VECLIB_MAXIMUM_THREADS=1",
                              PY, "-B", str(ROOT / "scripts" / "capture_worker_08.py"), str(p), str(out_dir)]})
    missing = set(want) - found
    if missing:
        raise SystemExit(f"units in no census worker's spec: {sorted(missing)[:5]}")
    plan = {"label": label, "header": header_dict(__file__, inputs=[calls_p]), "backstop_s": 7200.0,
            "backstop_divisor": 6, "check_after_s": 1800.0,
            "stages": [{"name": "capture", "max_parallel": 6, "jobs": jobs}]}
    plan_p.write_text(json.dumps(plan, indent=1))
    tot = sum(j["projected_s"] for j in jobs)
    print(f"{label}: {len(want)} units, {sum(len(v) for v in want.values())} calls, {len(jobs)} specs; projected "
          f"{tot:.0f} s summed, about {max(tot / 6, max(j['projected_s'] for j in jobs)):.0f} s at six")


if __name__ == "__main__":
    main()
