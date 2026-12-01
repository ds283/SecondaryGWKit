"""levin-phase-floor prompt 08, Part A'' (section 9.2.4 items 1 and 3): the registered plans. New in the addendum, after
Part A's plan_replay_08.py (its form: a stage a code, six parts, sid j to part j % 6, of Part A's replay list).

- ``knots LABEL``: one stage, the knot pass (knots_pass_add.py) in six parts; stop_on_fail (a knot list differing from
  Part A's reader's where it read is a stop, exit 3). Projected at 0.1 s a call (the smoke: 25 calls in about 1 s).
- ``replay LABEL VARIANT ...``: a stage a variant, six parts each (replay_add.py). The stages of VKD and VKDV, which
  reproduce Part A's records, are stop_on_fail (exit 3 on a call that does not reproduce; prompt section 9.2.4 item
  3, "reproduction first"). Each job's projection is the sum of Part A's walls of its calls at the matching code
  (VKD's at VKD, VKDV's at VKDV and at each hybrid), the 1,760 calls Part A's reader did not read taken at
  ``NEW_FACTOR`` times their Part A wall (they are now given knots), times ``MARGIN``.
Writes state/plan_<LABEL>.json; refuses to overwrite.
Usage: python -B plan_add.py knots LABEL | replay LABEL VARIANT [VARIANT ...]
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov_add import PARTA, PY, ROOT, TREE, header_dict  # noqa: E402

NEW_FACTOR = 3.0
MARGIN = 1.5
ENV = ["/usr/bin/env", "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", "VECLIB_MAXIMUM_THREADS=1", PY, "-B"]


def num(x):
    return float.fromhex(x) if isinstance(x, str) else float(x)


def main():
    mode, label = sys.argv[1], sys.argv[2]
    plan_p = ROOT / "state" / f"plan_{label}.json"
    if plan_p.exists():
        raise SystemExit(f"{plan_p} exists")
    sids_p = PARTA / "state" / "sids_replay.txt"
    sids = [x for x in sids_p.read_text().split() if x]
    stages = []
    if mode == "knots":
        jobs = [{"name": f"knots-p{i}", "pythonpath": str(TREE), "projected_s": 0.1 * len(sids[i::6]) + 30.0,
                 "argv": ENV + [str(ROOT / "scripts" / "knots_pass_add.py"), str(sids_p), str(i), "6"]} for i in range(6)]
        stages.append({"name": "knots", "max_parallel": 6, "jobs": jobs, "stop_on_fail": True})
    else:
        import a2_loader_08 as A2L

        RP = A2L.load("replay_07d")
        names = []
        for sid in sids:  # Part A's output names, as replay_08.py forms them
            if sid.startswith("cap:"):
                mp, k = sid[4:].rsplit("#", 1)
                e = json.loads(Path(mp).read_text())["captures"][int(k)]
                names.append(f"cap_{e['unit']}_g{e['index']}.json")
            else:
                names.append(f"{RP.fname(sid)}.json")
        for v in sys.argv[3:]:
            base = "VKD" if v == "VKD" else "VKDV"
            jobs = []
            for i in range(6):
                proj = 0.0
                for nm in names[i::6]:
                    d = json.loads((PARTA / "out" / "replays" / base / nm).read_text())
                    new = (not d["knots_supplied"]) and "group" not in (d.get("notify_label") or "")
                    proj += num(d["wall_s"]) * (NEW_FACTOR if new else 1.0)
                jobs.append({"name": f"replay-{v}-p{i}", "pythonpath": str(TREE), "projected_s": round(proj * MARGIN, 1),
                             "argv": ENV + [str(ROOT / "scripts" / "replay_add.py"), v, str(ROOT / "out" / "replays"),
                                            str(sids_p), str(i), "6"]})
            stages.append({"name": f"replay-{v}", "max_parallel": 6, "jobs": jobs, "stop_on_fail": v in ("VKD", "VKDV")})
    stage_wall = [max(j["projected_s"] for j in st["jobs"]) for st in stages]
    plan = {"label": label, "header": header_dict(__file__, inputs=[sids_p]), "backstop_s": 12 * 3600.0,
            "backstop_divisor": 6, "check_after_s": 3600.0, "stages": stages,
            "projection": {"stage_wall_s": stage_wall, "total_wall_s": sum(stage_wall), "new_factor": NEW_FACTOR,
                           "margin": MARGIN}}
    plan_p.write_text(json.dumps(plan, indent=1))
    print(f"{plan_p}: {len(stages)} stages; projected wall (the longest part of each stage, summed) "
          f"{sum(stage_wall) / 3600:.2f} h; per stage {[round(x / 60, 1) for x in stage_wall]} min")


if __name__ == "__main__":
    main()
