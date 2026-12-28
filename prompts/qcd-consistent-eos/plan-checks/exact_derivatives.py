"""
Prompt 02a's plan check: QCD_Consistent with the five derivatives BackgroundModel splines made exact.
A subclass here supplies them, and measure_cosmology.py's Q2 to Q6 are then run on it unchanged. No Ray, no
store. Not to be imported by production or by a test.

    PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python prompts/qcd-consistent-eos/plan-checks/exact_derivatives.py formulas
    PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python prompts/qcd-consistent-eos/plan-checks/exact_derivatives.py grid
    PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python prompts/qcd-consistent-eos/plan-checks/exact_derivatives.py measure

formulas compares each derivative with differences. grid counts the source grid's nodes as main.py's own
difference steps change, and asks whether the junction could go back to 5 e-folds. In measure's output
"splined" means the subclass's exact derivatives. exact_derivatives.txt holds all three (3 minutes).
"""

import sys
import timeit
from math import expm1, log, log1p
from pathlib import Path

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]  # fmt: skip

import CosmologyModels.GenericEOS.QCD_Consistent_Cosmology as registered

Splined = registered.QCD_Consistent_Cosmology


def log_slopes(c, d):
    """The first four derivatives of ln f at distance d into the piece with Taylor coefficients c."""
    f = [0.0] * 5
    for a in reversed(c):
        for n in range(4, 0, -1):
            f[n] = f[n] * d + f[n - 1]
        f[0] = f[0] * d + a
    a, b, c3, d4 = f[1] / f[0], 2 * f[2] / f[0], 6 * f[3] / f[0], 24 * f[4] / f[0]
    return (
        a,
        b - a * a,
        c3 - 3 * a * b + 2 * a**3,
        d4 - 4 * a * c3 - 3 * b * b + 12 * a * a * b - 6 * a**4,
    )


def eos_slopes(eos, T):
    """w, c_s^2, its first two derivatives in x = ln T, and dx/du and d2x/du2 for u = ln(1+z)."""
    i, d = eos._locate(T)
    if i < 0:
        return 1 / 3, 1 / 3, 0.0, 0.0, 1.0, 0.0
    r, r1, r2, r3 = log_slopes(eos._G[i], d)
    q, q1, q2, q3 = log_slopes(eos._Gs[i], d)
    A, B = 4 + r, 3 + q
    W = A / B  # 1 + w
    a, b = r1 / A, q1 / B
    L = a - b  # d ln W/dx, and its own two derivatives
    L1 = r2 / A - a * a - q2 / B + b * b
    L2 = r3 / A - 3 * a * r2 / A + 2 * a**3 - q3 / B + 3 * b * q2 / B - 2 * b**3
    cs2 = W - 1 + L / B
    cs2_1 = W * L + (L1 - L * b) / B
    cs2_2 = W * (L * L + L1) + (L2 - 2 * L1 * b - L * q2 / B + 2 * L * b * b) / B
    return W - 1, cs2, cs2_1, cs2_2, 3 / B, -3 * q1 / B**2 * (3 / B)


class Exact(Splined):
    def _in_u(self, z):
        """d^n ln H/du^n for n = 1 to 3, and d^n c_s^2/du^n for n = 1, 2, of the perturbed fluid."""
        f = self._rho_fluid(z)
        rad, mat = f["radiation"], f["matter"]
        w, c, c1x, c2x, x1, x2 = eos_slopes(self._eos, f["T"])
        c1, c2 = c1x * x1, c2x * x1 * x1 + c1x * x2
        W = 1 + w
        total = rad + mat + f["lambda"]
        # rho' = 3 (rho + p) and p' = c_s^2 rho', for radiation and for matter apart
        a = 3 * (W * rad + mat) / total
        b = 9 * (W * (1 + c) * rad + mat) / total
        e = (27 * W * (1 + c) ** 2 * rad + 9 * W * c1 * rad + 27 * mat) / total
        lnH = a / 2, (b - a * a) / 2, (e - 3 * a * b + 2 * a**3) / 2
        # the weight R = rad/(rad + mat) of wPerturbations, whose own slope is 3 w R (1 - R)
        R = rad / (rad + mat)
        R1 = 3 * w * R * (1 - R)
        w1 = 3 * W * (c - w)
        R2 = 3 * w1 * R * (1 - R) + 3 * w * R1 * (1 - 2 * R)
        return lnH, (c1 * R + c * R1, c2 * R + 2 * c1 * R1 + c * R2)

    def d_lnH_dz(self, z):
        return self._in_u(z)[0][0] / (1 + z)

    def d2_lnH_dz2(self, z):
        h = self._in_u(z)[0]
        return (h[1] - h[0]) / (1 + z) ** 2

    def d3_lnH_dz3(self, z):
        h = self._in_u(z)[0]
        return (h[2] - 3 * h[1] + 2 * h[0]) / (1 + z) ** 3

    def d_wPerturbations_dz(self, z):
        return self._in_u(z)[1][0] / (1 + z)

    def d2_wPerturbations_dz2(self, z):
        c = self._in_u(z)[1]
        return (c[1] - c[0]) / (1 + z) ** 2


# measure_cosmology.py imports the class by this name at each use, in every worker
registered.QCD_Consistent_Cosmology = Exact


def formulas():
    """Each exact derivative against five-point differences of the function below it, in u."""
    from CosmologyModels.LambdaCDM import Planck2018
    from Units import Mpc_units

    units = Mpc_units()
    c = Exact(0, units, Planck2018(), max_z=1e20)
    lnH = [lambda u: log(c.Hubble(expm1(u)))] + [lambda u, n=n: c._in_u(expm1(u))[0][n] for n in range(3)]  # fmt: skip
    cs2 = [lambda u: c.wPerturbations(expm1(u))] + [lambda u, n=n: c._in_u(expm1(u))[1][n] for n in range(2)]  # fmt: skip
    bands = {"z < 1e4": (0.1, 1e4), "1e4 to 1e8": (1e4, 1e8), "1e8 to 1e11": (1e8, 1e11), "1e11 to 1e14": (1e11, 1e14), "1e14 to 1e19": (1e14, 1e19)}  # fmt: skip
    print("each derivative in ln(1 + z): largest difference from five-point differences at steps 1e-2, 3e-3 and 1e-3, and its largest value")  # fmt: skip
    for name, (lo, hi) in bands.items():
        u = np.linspace(log1p(lo), log1p(hi), 1501)
        for label, f in (("ln H", lnH), ("c_s^2", cs2)):
            out = []
            for n in range(1, len(f)):
                g, v = f[n - 1], np.array([f[n](x) for x in u])
                gaps = [max(abs((g(x - 2 * h) - 8 * g(x - h) + 8 * g(x + h) - g(x + 2 * h)) / (12 * h) - y) for x, y in zip(u, v)) for h in (1e-2, 3e-3, 1e-3)]  # fmt: skip
                out.append(f"derivative {n}: " + ", ".join(f"{q:.1e}" for q in gaps) + f" of {np.abs(v).max():.1e}")  # fmt: skip
            print(f"  {name:13s} {label:6s} " + "; ".join(out))
    u = np.linspace(log1p(0.1), log1p(1e19), 20001)
    print("epsilon = 3 (1 + wBackground)/2 to", f"{max(abs(lnH[1](x) - 1.5 * (1 + c.wBackground(expm1(x)))) for x in u):.1e}")  # fmt: skip
    knots = c._eos._knots
    jump = []
    for k in knots[1:-1]:
        a, b = (
            eos_slopes(c._eos, np.exp(k + s) * units.GeV)[1:4] for s in (-1e-9, 1e-9)
        )
        jump.append([abs(p - q) for p, q in zip(a, b)])
    a = eos_slopes(c._eos, np.exp(knots[0] + 1e-9) * units.GeV)[1:4]
    print("largest step at a knot in c_s^2 and its two slopes:", " ".join(f"{q:.1e}" for q in np.max(jump, axis=0)), "; at T_c:", f"{abs(a[0] - 1 / 3):.1e} {abs(a[1]):.1e} {abs(a[2]):.1e}")  # fmt: skip
    for n in ("Hubble", "d_lnH_dz", "d2_lnH_dz2", "d3_lnH_dz3", "d_wPerturbations_dz", "d2_wPerturbations_dz2"):  # fmt: skip
        f = getattr(c, n)
        print(f"  {n:22s} {min(timeit.repeat(lambda: f(1e12), number=2000, repeat=5)) / 2000 * 1e6:.2f} microseconds a call")  # fmt: skip


def one_grid(job):
    """The source grid of a cosmology with one of main.py's two difference steps multiplied by a factor."""
    import measure_cosmology as M
    import third_cosmology as P

    import ComputeTargets.tests.wkb_reference as W
    from CosmologyConcepts import redshift_grid_digest

    name, which, step, factor = job
    registered.QCD_Consistent_Cosmology = Exact if which == "exact" else Splined
    helper = W.main_py_grid_helpers()["pre_grid_background_proxy"]
    for h in (helper, W.main_py_grid_helpers()["source_grid_spacing_profile"]):
        h.__globals__[step] = STEPS[step] * factor
    M.use(name)
    z = np.array(M.quiet(P.model_of, name)[3].as_float_list())
    return f"  {name:15s} {which:12s} {step} = {STEPS[step] * factor:.0e}: {len(z)} nodes, {redshift_grid_digest(z)}"  # fmt: skip


STEPS = {
    "SOURCE_GRID_CURVATURE_FD_STEP_U": 1e-4,
    "SOURCE_GRID_CURVATURE_STEP_U": 1e-3,
}


def at_five(k):
    import measure_cosmology as M

    Exact.exact_phase_junction_efolds = 5
    return M.accept(("QCD_Consistent", "Tk", k))


def grid():
    from multiprocessing import get_context

    import measure_cosmology as M

    fd, stencil = STEPS
    jobs = [("QCD_Consistent", "differenced", fd, f) for f in (0.3, 1, 10, 100)]
    jobs += [("QCD_Consistent", "exact", stencil, f) for f in (0.5, 1, 2)]
    jobs += [("QCD_Cosmology", "differenced", fd, f) for f in (0.3, 1, 10, 100)]
    with get_context("spawn").Pool(M.WORKERS, maxtasksperchild=1) as pool:
        grids = pool.map(one_grid, jobs, chunksize=1)
    with get_context("spawn").Pool(M.WORKERS) as pool:
        five = pool.map(at_five, M.KS, chunksize=3)
    print("\n".join(["the source grid, by main.py's difference step"] + grids))
    bad = [f"{r[0][2]:.3g}" for r in five if r[1]]
    print(f"T with exact derivatives and the junction at {five[0][4]}: refused at {len(bad)} of {len(five)} k: {bad}")  # fmt: skip


if __name__ == "__main__":
    if sys.argv[1] in ("formulas", "grid"):
        {"formulas": formulas, "grid": grid}[sys.argv[1]]()
    else:
        import measure_cosmology

        measure_cosmology.measure()
