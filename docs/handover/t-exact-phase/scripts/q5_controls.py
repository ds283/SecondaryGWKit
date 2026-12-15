"""
`handover` prompt 22, Q5: the constant-w controls (``state/rules.md`` §4).

At w = 1/3, 2/9, 1/5, 1/9: prompt 21's ``ConstWModel`` (T sector) with a ``friction_F`` table
(``tk_exact_phase_standin.const_w_model``), no declared point; a T object started on the exact
solution at x = 15 and sampled at the grid's nodes down to x = 1000 (``test_tk_wkb_phase.
const_case``: ``compute()``'s task and ``store()`` as in production, fake Ray); ``TkSourceFunctions``
on it (``test_tk_wkb_phase.consumer``, a numerical stand-in of the exact T). Then prompt 16's fit
(``ep_common.fit_power_law``, powers 2, 4, 6) of the relative error of the consumer's ``omega`` and
``dlnM_dz`` against the 40-digit Bessel-modulus reference (prompt 16's ``Reference`` formulas, on
this stand-in's own doubles k, c, m, H0), at prompt 16's ``FIT_X`` points inside the consumer's WKB
region. Reported beside it, not barred: the same fit of the stored ``omega`` and ``dlnM_dz`` at the
stored samples in the same x range, and of the Liouville-Green closed forms the consumer used to
evaluate (``Tk_omegaEff_sq``, ``Tk_d_ln_omegaEff_dz``) at the FIT_X points.

    PYTHONPATH=. ./venv/bin/python docs/handover/t-exact-phase/scripts/q5_controls.py

writes ``out/q5_controls.{json,txt}``. No Ray, no store, no lock.
"""

import sys
from fractions import Fraction
from math import sqrt
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402

import te_common as te  # noqa: E402
from ComputeTargets.WKB_Tk import Tk_d_ln_omegaEff_dz, Tk_omegaEff_sq  # noqa: E402
from ComputeTargets.tests import test_tk_wkb_phase as ttw  # noqa: E402

SCRIPT = Path(__file__).resolve()
WS = (Fraction(1, 3), Fraction(2, 9), Fraction(1, 5), Fraction(1, 9))
THRESHOLD = 5.0e-6
REF_DPS = 40

# prompt 16's FIT_X and fit, read from its own file without importing its module's dependencies
_EP = te.REPO / "docs" / "handover" / "exact-phase" / "scripts" / "ep_common.py"
FIT_X = tuple(float(v) for v in np.geomspace(1.0e3, 10.0, 41))


def fit_power_law(xs, errs, powers=(2, 4, 6)):
    """Prompt 16's ``ep_common.fit_power_law``, verbatim (its module imports prompt 16's tree)."""
    xs = np.asarray(xs, dtype=float)
    e = np.asarray(errs, dtype=float)
    ok = np.isfinite(e)
    xs, e = xs[ok], e[ok]
    p0 = min(powers)
    A = np.stack([xs ** (p0 - p) for p in powers], axis=1)
    rhs = e * xs**p0
    coef, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    resid = rhs - A @ coef
    scale = np.max(np.abs(rhs)) if np.max(np.abs(rhs)) > 0 else 1.0
    return {int(p): float(c) for p, c in zip(powers, coef)}, float(
        np.sqrt(np.mean(resid**2)) / scale
    )


class Reference:
    """Prompt 16's ``Reference`` (T sector) on the stand-in's own doubles."""

    def __init__(self, model):
        with mp.workdps(REF_DPS + 10):
            self.w = mp.mpf(model.w)
            self.p = mp.mpf(model.p)
            self.m = mp.mpf(model.m)
            self.c = mp.mpf(model.c)
            self.k = mp.mpf(model.k)
            self.H0 = mp.mpf(model.H0)
            c0 = (
                mp.mpf(3) / 2 * (1 + self.p) * (1 + self.w)
                - self.p * (3 + self.p / 2) / 2
                - mp.mpf(9) / 4 * (1 + self.w) ** 2
            )
            m = self.m
            self.nu = mp.sqrt(mp.mpf(1) / 4 - (c0 - (1 - m * m) / 4) / (m * m))

    def at_z(self, z):
        with mp.workdps(REF_DPS + 10):
            s = 1 + mp.mpf(z)
            x = self.k * self.c / (self.H0 * self.m * s**self.m)
            nu = self.nu
            J, Y = mp.besselj(nu, x), mp.bessely(nu, x)
            dJ, dY = mp.besselj(nu, x, 1), mp.bessely(nu, x, 1)
            N = J * J + Y * Y
            alpha_x = 2 / (mp.pi * x * N)
            dln_alpha_x = -1 / x - 2 * (J * dJ + Y * dY) / N
            dxdz_abs = self.m * x / s
            omega = alpha_x * dxdz_abs
            dln_omega = dln_alpha_x * (-dxdz_abs) + (-self.m / s - 1 / s)
            dlnM = -self.p / (2 * s) + mp.mpf(3) / 2 * (1 + self.w) / s - dln_omega / 2
            return {"x": x, "omega": omega, "dlnM": dlnM}


def rel(value, ref):
    with mp.workdps(REF_DPS):
        return float(mp.mpf(value) / ref - 1)


def one_w(w):
    case = ttw.const_case(float(w))
    m = case.model
    f = ttw.consumer(
        case,
        lambda z: (
            ttw.compute_analytic_T(m.k, float(w), m.tau_exact(z)),
            ttw.compute_analytic_Tprime(m.k, float(w), m.tau_exact(z), m.Hubble(z)),
        ),
    )
    ref = Reference(m)
    z_lo = min(v.z.z for v in case.obj.values)
    z_hi = f.crossover_z
    out = {"w": str(w), "z_init": case.z_init, "crossover_z": z_hi, "readings": {}}

    xs, e_omega, e_dlnM, l_omega, l_dlnM = [], [], [], [], []
    for x in FIT_X:
        z = m.z_of_x(x)
        if not (z_lo <= z <= z_hi):
            continue
        r = ref.at_z(z)
        xs.append(float(r["x"]))
        e_omega.append(rel(f.omega(z), r["omega"]))
        e_dlnM.append(rel(f.dlnM_dz(z), r["dlnM"]))
        LG_omega = sqrt(Tk_omegaEff_sq(m, m.k, z))
        s = 1.0 + z
        LG_dlnM = (
            -m.p / (2.0 * s)
            + 1.5 * (1.0 + m.w) / s
            - 0.5 * Tk_d_ln_omegaEff_dz(m, m.k, z)
        )
        l_omega.append(rel(LG_omega, r["omega"]))
        l_dlnM.append(rel(LG_dlnM, r["dlnM"]))

    sx, s_omega, s_dlnM = [], [], []
    for v in case.obj.values:
        z = v.z.z
        r = ref.at_z(z)
        x = float(r["x"])
        if not (min(xs) <= x <= max(xs)):
            continue
        sx.append(x)
        s_omega.append(rel(v.omega, r["omega"]))
        s_dlnM.append(rel(v.dlnM_dz, r["dlnM"]))

    for label, xx, ee in (
        ("consumer omega", xs, e_omega),
        ("consumer dlnM_dz", xs, e_dlnM),
        ("stored omega", sx, s_omega),
        ("stored dlnM_dz", sx, s_dlnM),
        ("LG omega", xs, l_omega),
        ("LG dlnM_dz", xs, l_dlnM),
    ):
        coef, rms = fit_power_law(xx, ee)
        out["readings"][label] = {
            "n": len(xx),
            "x_range": [min(xx), max(xx)],
            "c2": coef[2],
            "c4": coef[4],
            "c6": coef[6],
            "rms": rms,
            "max_abs_rel": float(np.max(np.abs(ee))),
        }
    out["meets"] = all(
        abs(out["readings"][q]["c2"]) <= THRESHOLD
        for q in ("consumer omega", "consumer dlnM_dz")
    )
    return out


def main():
    prov = te.provenance(SCRIPT)
    prov["ep_common_sha256"] = te.sha256_of(_EP)
    rows = [one_w(w) for w in WS]
    lines = [
        f"Q5: |c2| <= {THRESHOLD:g} for the consumer's omega and dlnM_dz at every w "
        "(rules.md §4); stored columns and the LG closed forms reported, not barred",
        "",
        f"{'w':>5s}  {'reading':<18s} {'n':>3s} {'x range':>17s} {'c2':>12s} {'c4':>12s} "
        f"{'c6':>12s} {'rms':>9s} {'max|rel|':>10s}",
    ]
    for r in rows:
        for label, d in r["readings"].items():
            lines.append(
                f"{r['w']:>5s}  {label:<18s} {d['n']:3d} "
                f"{d['x_range'][0]:8.2f}-{d['x_range'][1]:8.2f} {d['c2']:12.4e} "
                f"{d['c4']:12.4e} {d['c6']:12.4e} {d['rms']:9.2e} {d['max_abs_rel']:10.3e}"
            )
        lines.append(f"{r['w']:>5s}  threshold met: {r['meets']}")
        lines.append("")
    verdict = all(r["meets"] for r in rows)
    lines.append(
        f"VERDICT: {'every' if verdict else 'NOT every'} w meets |c2| <= {THRESHOLD:g} "
        "in the consumer's omega and dlnM_dz"
    )
    te.write_outputs(
        "q5_controls",
        prov,
        {"threshold": THRESHOLD, "rows": rows, "verdict": verdict},
        lines,
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
