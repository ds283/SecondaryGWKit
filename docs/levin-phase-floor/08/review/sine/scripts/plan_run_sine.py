"""levin-phase-floor 08 Part C, the f[1] leaves: the registered run's plan (run_sine.py's format, Part A's). New here.

Stages, in order, each at most six processes, each ``stop_on_fail`` (a capture that does not match or check, a leaf whose
levels or K/Q do not reproduce, or any failing command stops the run; nothing is repaired):
1. capture: the 16 capture specs (state/capture_specs/), capture_sine.py, into out/captures/;
2. check: check_sine.py, 6 workers, into out/checks/ (every capture replayed against the census);
3. leaves-b1: leaf_sine.py on state/batch_1.json, 6 workers, into out/leaves/b1/;
4. topup-2: topup_sine.py 2 (state/batch_2.json);  5. leaves-b2 (requires state/batch_2.json);
6. topup-3: topup_sine.py 3;  7. leaves-b3.
Projections (per command, for the driver's backstop): out/projection_decided_sine.json's expected case; the backstop is
43,200 s (12 h) of projected finish with divisor 6, so the run stops itself near 12 h of wall time if it gets there.
Writes state/plan_<LABEL>.json, state/purpose_<LABEL>.txt, state/scope_<LABEL>.txt. Refuses to overwrite.
Usage: python -B plan_run_sine.py LABEL
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov_sine import PY, ROOT, TREE, header_dict  # noqa: E402

ENV = ["/usr/bin/env", "OMP_NUM_THREADS=1", "OPENBLAS_NUM_THREADS=1", "VECLIB_MAXIMUM_THREADS=1"]
NP = 6


def main():
    label = sys.argv[1]
    st = ROOT / "state"
    plan_p, pur_p, sc_p = st / f"plan_{label}.json", st / f"purpose_{label}.txt", st / f"scope_{label}.txt"
    for p in (plan_p, pur_p, sc_p):
        if p.exists():
            raise SystemExit(f"{p} exists")
    S = ROOT / "scripts"
    proj = json.loads((ROOT / "out" / "projection_decided_sine.json").read_text())
    specs = sorted((st / "capture_specs").glob("cap_*.json"))
    units = {u: v for u, v in json.loads((st / "units_sine.json").read_text())["units"].items()}

    def job(name, argv, projected, requires=None):
        j = {"name": name, "pythonpath": str(TREE), "projected_s": projected, "argv": ENV + [PY, "-B"] + argv}
        if requires:
            j["requires"] = requires
        return j

    cap = [job(f"capture-{p.stem.replace(':', '_')}", [str(S / "capture_sine.py"), str(p), str(ROOT / "out" / "captures")],
               95.0 + len(json.loads(p.read_text())["units"])) for p in specs]
    chk = [job(f"check-{i}", [str(S / "check_sine.py"), str(i), str(NP), str(ROOT / "out" / "checks")],
               proj["check_s"] / NP) for i in range(NP)]
    b1_s = sum(min(48, r["E"]["draws"]) / r["E"]["draws"] * r["E"]["leaf_s"] for r in proj["strata"].values())
    b2_s = sum(max(0, r["E"]["draws"] - 48) / r["E"]["draws"] * r["E"]["leaf_s"] for r in proj["strata"].values())

    def leaves(b, total):
        req = None if b == 1 else f"state/batch_{b}.json"
        return [job(f"leaves-b{b}-{i}", [str(S / "leaf_sine.py"), str(st / f"batch_{b}.json"), str(i), str(NP),
                                         str(ROOT / "out" / "leaves" / f"b{b}")], max(total / NP, 60.0), req)
                for i in range(NP)]

    plan = {"label": label, "header": header_dict(__file__, inputs=[ROOT / "out" / "projection_decided_sine.json",
                                                                   st / "rule_ref48_and_topup_sine.md",
                                                                   st / "columns_tables_sine.md", st / "batch_1.json",
                                                                   st / "units_sine.json"] + specs),
            "backstop_s": 43200.0, "backstop_divisor": NP, "check_after_s": 1800.0,
            "stages": [
                {"name": "capture", "max_parallel": NP, "stop_on_fail": True, "jobs": cap},
                {"name": "check", "max_parallel": NP, "stop_on_fail": True, "jobs": chk},
                {"name": "leaves-b1", "max_parallel": NP, "stop_on_fail": True, "jobs": leaves(1, b1_s)},
                {"name": "topup-2", "max_parallel": 1, "stop_on_fail": True,
                 "jobs": [job("topup-2", [str(S / "topup_sine.py"), "2"], 30.0)]},
                {"name": "leaves-b2", "max_parallel": NP, "stop_on_fail": True, "jobs": leaves(2, b2_s)},
                {"name": "topup-3", "max_parallel": 1, "stop_on_fail": True,
                 "jobs": [job("topup-3", [str(S / "topup_sine.py"), "3"], 30.0)]},
                {"name": "leaves-b3", "max_parallel": NP, "stop_on_fail": True, "jobs": leaves(3, 0.0)}]}
    plan_p.write_text(json.dumps(plan, indent=1))
    n = sum(len(s["jobs"]) for s in plan["stages"])
    tot = sum(j["projected_s"] for s in plan["stages"] for j in s["jobs"])
    pur_p.write_text(
        "levin-phase-floor prompt 08 Part C, the f[1] (Y-call; the prompt's 'sine component') leaf measurement "
        "[08-addendum-k-unmeasured-on-sine-component-leaves], on the Mac Studio (mps026298; worktree "
        "SecondaryGWKit-lpf08-2fe8c43 at 2fe8c438, code 51ed6f69, VKDH5; Python 3.13.16): Part A's B-M of K and Q "
        "against v4 / the 48-point rule (split at the census's knots) on a stratified sample (seed 203309421) of the "
        "trusted Levin leaves of 08's census (levin-phase-floor-08-census-20261202T184219, checkpoint 8817b441) over 1-19 "
        "knots at V/pi 10-1e3; captures of 2,353 calls (2,064 units) from A3 v2's certified scratch copy (read only), "
        "each replayed bit for bit against the census first; then batches 1-3 by state/rule_ref48_and_topup_sine.md. "
        f"Ray-free, no lock, at most 6 processes; projected {proj['E']['six_processes_s'] / 3600:.1f} h expected, "
        f"{proj['W']['six_processes_s'] / 3600:.1f} h the worst the top-up allows; backstop at 12 h.\n")
    sc_p.write_text(f"{n} commands in 7 stages (16 captures, 6 checks, 3 x 6 leaf workers, 2 top-up decisions); "
                    "writes only under var/levin-phase-floor-08/review/sine/ and this run directory.\n")
    print(f"written {plan_p}: {n} commands, summed projections {tot:,.0f} s ({tot / NP / 3600:.2f} h at {NP})")


if __name__ == "__main__":
    main()
