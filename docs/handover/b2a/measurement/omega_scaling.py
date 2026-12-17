"""
handover prompt 14 (B2a), Part A stop, the user's measurement (2026-12-13).

At constant w, the Liouville-Green `omega` and `dlnM_dz` of a realistic transfer function against
the exact Bessel phase rate and the exact d ln M/dz, as functions of x = k c_s tau, on two paths:

  (a) production's path: a constant-w background whose tau, cs_tau and friction_F are
      production's CumulativeTable primitives, built from their integrands exactly as
      test_gk_wkb_phase builds its real-table models (`_attach_tables_from_integrands`; at
      w = 1/3 the model is `radiation_model_with_tables`, i.e. RadiationModel itself), the row
      produced by TkWKBIntegration (compute payload + store(), `build_and_store`) and read by
      TkSourceFunctions;
  (b) the fixture's path: Part A's, `_TableCsTauFixture.production_model()` (FakeModel with the
      cs_tau table swapped in), `production_Tk_inputs`, TkSourceFunctions.

The reference is the exact solution T = 2^nu Gamma(5/2+b) x^-nu J_nu(x), nu = 3/2 + b, in mpmath
at 40 digits: d theta/dz = (2/(pi x (J^2+Y^2))) (k c_s/H) and d ln M/dz = -(k c_s/H) (-nu/x +
(J J' + Y Y')/(J^2 + Y^2)), at the same double z the code is evaluated at.

The hand-over is moved to x ~ 8.5 (efolds_subh) so that the Liouville-Green region covers
x = 10 ... 1000; omega and dlnM_dz are pointwise and do not depend on where it is.

usage: PYTHONPATH=. ./venv/bin/python docs/handover/b2a/measurement/omega_scaling.py
"""

import sys
from math import log, sqrt

import mpmath
import numpy as np

from ComputeTargets.WKB_Tk import Tk_omegaEff_sq_correction
from ComputeTargets.tests.test_gk_wkb_phase import (
    _attach_tables_from_integrands,
    radiation_model_with_tables,
)
from ComputeTargets.tests.test_g_phase_reanchor import _TableCsTauFixture
from ComputeTargets.tests.test_quadsource_integral import (
    ProducedTkWKB,
    production_Tk_inputs,
)
from ComputeTargets.tests.test_tk_source_functions import FakeModel
from ComputeTargets.tests.test_tk_wkb_phase import build_and_store
from ComputeTargets.tests.wkb_reference import to_redshift_array
import ComputeTargets.tests.test_tk_source_functions as tk_fixtures

mpmath.mp.dps = 40

K = 1.1e4
X_REPORT = (10.0, 20.0, 50.0, 100.0, 300.0, 1000.0)
X_FIT = list(np.geomspace(10.0, 1000.0, 41))
CASES = [("w = 1/3 (b = 0)", 1.0 / 3.0), ("w = 2/9 (b = 0.2)", 2.0 / 9.0), ("w = 0.2", 0.2)]


def fixture_for(w):
    p = 1.5 * (1.0 + w)
    cs = sqrt(w)
    # x_T = c_s/(p-1) e^efolds_subh = 8.5
    efolds_subh = log(8.5 * (p - 1.0) / cs)
    return _TableCsTauFixture(
        w, k=K, efolds_subh=efolds_subh, x_max=1.1e3, drop_first_WKB_sample=True
    )


def production_path(F):
    """(a): tau, cs_tau and friction_F all production CumulativeTables; producer; reader."""
    w = F.w
    nodes = F.cs_tau_nodes()
    if w == 1.0 / 3.0:
        model = radiation_model_with_tables(nodes, F.model.H0)
        kind = "RadiationModel with tables (radiation_model_with_tables)"
    else:
        model = FakeModel(w, F.model.H0)
        model.cosmology = None
        model = _attach_tables_from_integrands(
            model,
            nodes,
            lambda z: 1.0 / model.Hubble(z),
            lambda z: sqrt(w) / model.Hubble(z),
            # minus dF/dz, as _friction_integrand hands CumulativeTable
            lambda z: -1.5 * (1.0 + w) / (1.0 + z),
        )
        kind = "constant-w model, tau/cs_tau/friction_F tables (_attach_tables_from_integrands)"
    z_init = float(F.crossover_z)
    producer = build_and_store(
        model,
        F.k,
        z_init,
        to_redshift_array([float(z) for z in F.z_WKB]),
        F.T_exact(z_init),
        F.Tprime_exact(z_init),
    )
    T = tk_fixtures.TkSourceFunctions(
        model, F.k_object, F.Tk_numeric, ProducedTkWKB(producer, model)
    )
    return T, kind


def fixture_path(F):
    """(b): Part A's construction."""
    Tn, row = production_Tk_inputs(F)
    return tk_fixtures.TkSourceFunctions(row.model, F.k_object, Tn, row), (
        "FakeModel + cs_tau table (Part A)"
    )


def z_of_x(F, x):
    p = F.model.p
    s = (F.k * F.cs / (F.model.H0 * (p - 1.0) * x)) ** (1.0 / (p - 1.0))
    return s - 1.0


def exact_rates(F, z):
    """(d theta/dz, d ln M/dz) of the exact solution at the double z, at 40 digits."""
    w = mpmath.mpf(F.w)
    p = mpmath.mpf(3) / 2 * (1 + w)
    cs = mpmath.sqrt(w)
    H0 = mpmath.mpf(F.model.H0)
    k = mpmath.mpf(F.k)
    s = 1 + mpmath.mpf(z)
    H = H0 * s**p
    x = k * cs / (H0 * (p - 1) * s ** (p - 1))
    nu = mpmath.mpf(3) / 2 + (1 - 3 * w) / (1 + 3 * w)
    J, Y = mpmath.besselj(nu, x), mpmath.bessely(nu, x)
    Jp, Yp = mpmath.besselj(nu, x, 1), mpmath.bessely(nu, x, 1)
    m2 = J * J + Y * Y
    rate = k * cs / H  # = -dx/dz
    dtheta_dz = 2 / (mpmath.pi * x * m2) * rate
    dlnM_dz = -rate * (-nu / x + (J * Jp + Y * Yp) / m2)
    return dtheta_dz, dlnM_dz, x


def differences(T, F, xs):
    rows = []
    for x in xs:
        z = z_of_x(F, x)
        th, lm, x_mp = exact_rates(F, z)
        om = T.omega(z)
        dl = T.dlnM_dz(z)
        d_om = float((mpmath.mpf(om) - th) / th)
        d_dl = float((mpmath.mpf(dl) - lm) / lm)
        rows.append((float(x_mp), d_om, d_dl))
    return rows


def fit(rows, column):
    """Least squares d = c2 x^-2 + c4 x^-4 + c6 x^-6 on the fit abscissae; and the local slope."""
    x = np.array([r[0] for r in rows])
    d = np.array([r[column] for r in rows])
    A = np.vstack([x**-2, x**-4, x**-6]).T
    c, *_ = np.linalg.lstsq(A, d, rcond=None)
    resid = d - A @ c
    # local log-log slope between the two largest x
    slope = log(abs(d[-1]) / abs(d[-5])) / log(x[-1] / x[-5])
    return c, float(np.max(np.abs(resid))), slope


def main():
    eps = 2.0**-52
    for label, w in CASES:
        F = fixture_for(w)
        m = 1.5 * (1.0 + w) - 1.0
        nu = 1.5 + (1.0 - 3.0 * w) / (1.0 + 3.0 * w)
        C_code = Tk_omegaEff_sq_correction(F.model, F.k, 0.0)
        C_eq = -(nu * nu - 0.25) * m * m + (1.0 - m * m) / 4.0
        print(f"\n=== {label}: p - 1 = m = {m:.6g}, nu = {nu:.6g}, x_T = {F.x(F.crossover_z):.4g}")
        print(
            f"  production's C_T (1+z)^2 = {C_code:.15g}; the exact equation's "
            f"-(nu^2 - 1/4) m^2 + (1 - m^2)/4 = {C_eq:.15g} (difference {C_code - C_eq:.2e})"
        )
        print(
            f"  predicted first-order LG-in-z truncation of omega: (1 - m^2)/(8 m^2 x^2), "
            f"coefficient {(1.0 - m * m) / (8.0 * m * m):.6g}"
        )
        paths = {}
        for name, builder in (("(a) production", production_path), ("(b) fixture", fixture_path)):
            T, kind = builder(F)
            report = differences(T, F, X_REPORT)
            dense = differences(T, F, X_FIT)
            paths[name] = dense
            print(f"  {name}: {kind}")
            for x, d_om, d_dl in report:
                print(
                    f"    x = {x:7.5g}: omega/omega_exact - 1 = {d_om:+.6e} (x^2: {d_om * x * x:+.6e}, "
                    f"x^4: {d_om * x**4:+.6e});  dlnM_dz/exact - 1 = {d_dl:+.6e} (x^2: "
                    f"{d_dl * x * x:+.6e}, x^4: {d_dl * x**4:+.6e})"
                )
            for column, q in ((1, "omega"), (2, "dlnM_dz")):
                c, resid, slope = fit(dense, column)
                print(
                    f"    fit {q}: c2 = {c[0]:+.6e}, c4 = {c[1]:+.6e}, c6 = {c[2]:+.4e}; max "
                    f"residual {resid:.1e}; local slope d ln|d|/d ln x at x ~ 1000: {slope:+.3f}"
                )
        a, b = paths["(a) production"], paths["(b) fixture"]
        worst = max(
            max(abs(ra[1] - rb[1]), abs(ra[2] - rb[2])) for ra, rb in zip(a, b)
        )
        print(f"  (a) against (b): largest difference in either relative difference {worst:.2e}")
        print(
            f"  measurement floor: reference at 40 digits; code in double, ~ a few eps = "
            f"{4 * eps:.1e} relative"
        )


if __name__ == "__main__":
    main()
