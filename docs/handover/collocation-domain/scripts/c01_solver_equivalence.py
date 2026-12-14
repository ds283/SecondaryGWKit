"""
Prompt 17, §2.1, after the control: kc_solver.Interval at degree 24 against the copy's
s04_Kc.Interval, on the control cell (T, w = 2/9, both tolerances, every interval and every
bisection the copy's solve_domain makes). Every array and number the copy's interval holds must be
equal bit for bit. Also: the Clenshaw-Curtis weights integrate t^j exactly at degrees 24 and 32.

This runs no Part 1 or Part 2 cell.

Run:  PYTHONPATH=. ./venv/bin/python docs/handover/collocation-domain/scripts/c01_solver_equivalence.py
"""

import json
import sys
from math import log1p
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

import cd_common as cd  # noqa: E402
import kc_solver as kc  # noqa: E402
from ep_common import ConstWModel, k_for, z_of_x  # noqa: E402
import ep_common as ep  # noqa: E402
import s04_Kc  # noqa: E402

SCRIPT = Path(__file__).resolve()
FIELDS_ARR = ("t", "a", "qr", "c_over_a", "rest", "y", "r1", "alpha", "D1", "D2")
FIELDS_NUM = (
    "g",
    "newton_steps",
    "converged",
    "cond",
    "res",
    "trailing",
    "accepted",
    "two_omega_L",
    "q_evals",
)


def main():
    prov = cd.launch_provenance(
        SCRIPT, imports=("kc_solver.py", "ep_common.py", "s04_Kc.py")
    )
    lines = []
    xprod = json.loads((cd.EXACT_PHASE_OUT / "s01_references.json").read_text())[
        "x_prod"
    ]["k=1e+05/Mpc"]["x_prod_T"]
    w = ep.W_CASES[1][1]
    model = ConstWModel(w)
    k = k_for("T", w)
    t_top = log1p(z_of_x("T", w, xprod))
    t_bot = log1p(z_of_x("T", w, 1.0))
    n0 = int(np.ceil(np.log10(xprod) - 1e-12))
    total, mism = 0, []
    for tol in cd.TOLS:
        # the copy's own partition, every attempt included
        edges = np.linspace(t_top, t_bot, n0 + 1)
        todo = [(float(a), float(b), 0) for a, b in zip(edges[:-1], edges[1:])]
        while todo:
            ta, tb, d = todo.pop(0)
            a = s04_Kc.Interval(model, "T", k, ta, tb, d)
            oka = a.newton(tol)
            b = kc.Interval(model, "T", k, ta, tb, d, 24)
            okb = b.newton(tol)
            total += 1
            for f in FIELDS_ARR:
                va, vb = getattr(a, f), getattr(b, f)
                if not (
                    va.shape == vb.shape and np.array_equal(va, vb, equal_nan=True)
                ):
                    mism.append((tol, ta, tb, f))
            for f in FIELDS_NUM:
                va, vb = getattr(a, f), getattr(b, f)
                same = (va == vb) or (va != va and vb != vb)
                if not same:
                    mism.append((tol, ta, tb, f, va, vb))
            if not (oka or d >= s04_Kc.MAX_DEPTH):
                tm = 0.5 * (ta + tb)
                todo[0:0] = [(ta, tm, d + 1), (tm, tb, d + 1)]
    lines.append(
        f"control cell T w=2/9, both tolerances: {total} intervals compared (every attempt of the copy's "
        f"solve_domain), fields {', '.join(FIELDS_ARR + FIELDS_NUM)}"
    )
    lines.append(
        f"kc_solver.Interval(degree=24) equals from_16 s04_Kc.Interval bit for bit: {not mism}"
    )
    for m in mism[:20]:
        lines.append(f"  mismatch {m}")
    for n in (24, 32):
        W = kc.cc_weights(n)
        xi = np.cos(np.pi * np.arange(n + 1) / n)
        worst = 0.0
        for j in range(n + 1):
            exact = 0.0 if j % 2 else 2.0 / (j + 1)
            worst = max(worst, abs(float(np.dot(W, xi**j)) - exact))
        lines.append(
            f"Clenshaw-Curtis weights, degree {n}: max |error| integrating t^j, j = 0..{n}: {worst:.2e}"
        )
    cd.write_text("c01_solver_equivalence.txt", lines, prov)
    print("\n".join(lines))
    if mism:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
