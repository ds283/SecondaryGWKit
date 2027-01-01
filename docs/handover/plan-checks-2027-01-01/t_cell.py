"""
Plan check for handover prompt 29a (2027-01-01): do prompt 28a's Part A scripts still run, and do they run on QCD_Consistent?

28a's d28a_prod.py knows two models, "LambdaCDM" and "QCD", the second built from QCD_Cosmology. `cell` runs it unedited. For
QCD_Consistent it first puts that class in QCD_Cosmology's place, by the qcd-consistent-eos campaign's own `use`, and sets the source
grid's top from it, so the cell calls itself "QCD". `table` prints 28a's four consumer errors and f's spline error at each point,
with the redshift where the largest sits.

    PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python -B docs/handover/plan-checks-2027-01-01/t_cell.py cell MODEL K_INV OUT.json
    PYTHONPATH=. ./venv/bin/python -B docs/handover/plan-checks-2027-01-01/t_cell.py table NAME=OUT.json ...
    PYTHONPATH=. ./venv/bin/python -B docs/handover/plan-checks-2027-01-01/t_cell.py same A.json B.json

A cell takes 25 s on LambdaCDM and three to four minutes on the other two. No Ray, no store.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SKIP = ("wall", "timing", "sha", "provenance", "host", "control_28")


def cell(model, k, out):
    for p in ("docs/handover/collocation-domain/scripts", "prompts/perturbation-sound-speed", "prompts/qcd-consistent-eos",
              "prompts/qcd-consistent-eos/plan-checks", "docs/handover/t-hand-over-place/scripts"):  # fmt: skip
        sys.path.insert(0, str(ROOT / p))
    if model == "QCD_Consistent":
        import measure_cosmology
        import third_cosmology

        measure_cosmology.use(model)
        third_cosmology.model_of(model)
    import d28a_prod
    import p2_backgrounds

    off = [] if float(k) in p2_backgrounds.K_INV_MPC else ["--offlist"]
    name = "LambdaCDM" if model == "LambdaCDM" else "QCD"
    sys.argv = ["d28a_prod.py", "--cell", name, k, "--out", out, *off]
    d28a_prod.main()


def table(*named):
    for item in named:
        name, path = item.split("=")
        d = json.loads(Path(path).read_text())
        print(f"{name}, k = {d['k_inv_Mpc']:.3g}/Mpc; tops solved {d['solved_tops']}")
        print("     N   f's spline at z        largest of the four   which, at z")
        for p in d["points"]:
            r = p["tops"][min(p["tops"], key=int)]["c"]
            four = {"numerical T": p["b"]["consumer"]["T"], "numerical dT": p["b"]["consumer"]["dT"], "phase T": r["T"], "phase dT": r["dT"]}  # fmt: skip
            w = max(four, key=lambda n: four[n]["value"])
            f = p["a"]["err"]
            print(
                f"  {abs(p['N']):5.3f}  {f['value']:.2e} {f['z']:.2e}   {four[w]['value']:.2e}              {w}, {four[w]['z']:.2e}"
            )


def same(a, b):
    """Every number of two cells, compared exactly; the timings, hashes and the comparison with 28's record are left out."""
    count, moved = 0, []

    def walk(x, y, at):
        nonlocal count
        if isinstance(x, dict) and isinstance(y, dict):
            for key in sorted(set(x) | set(y)):
                if not any(w in key for w in SKIP):
                    walk(x.get(key), y.get(key), f"{at}/{key}")
        elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
            for i, (u, v) in enumerate(zip(x, y)):
                walk(u, v, f"{at}/{i}")
        else:
            count += 1
            if x != y and not (x != x and y != y):
                moved.append(at)

    walk(*(json.loads(Path(p).read_text()) for p in (a, b)), "")
    print(f"{count} values compared, {len(moved)} differ {moved[:5] or ''}")


if __name__ == "__main__":
    {"cell": cell, "table": table, "same": same}[sys.argv[1]](*sys.argv[2:])
