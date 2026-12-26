"""
Checks taken while planning the campaign (README.md §2): what the switch to c_s^2 = 1/(3 + d ln g_s/d ln T)
does to the code around `wPerturbations`. A prototype subclass is used; no production file is changed.

Run from the repository root (under a minute; no Ray, no datastore):

    PYTHONPATH=. ./venv/bin/python prompts/perturbation-sound-speed/plan_checks.py

1. the analytic d ln g_s/d ln T of both fit pieces, against differences of g_s
2. does production's source grid on QCD move?
3. are BackgroundModel's splined derivatives of c_s^2 still good, so that no analytic one is needed?
4. is Gauss order 4 still enough for the cs_tau and friction tables?
5. LambdaCDM: the sound phase under the adiabatic matter weighting, against today's
"""

import contextlib
import io
from math import exp, log, sqrt

import numpy as np
from scipy.optimize import brentq

import CosmologyModels.GenericEOS.QCD_EOS as Q
from ComputeTargets.BackgroundModel import _cosmology_break_points, compute_background
from ComputeTargets.tests.wkb_reference import (
    PRODUCTION_Z_INIT_QCD,
    SOURCE_GRID_V2,
    source_grid,
    to_redshift_array,
)
from CosmologyModels.GenericEOS.QCD_Cosmology import QCD_Cosmology
from CosmologyModels.LambdaCDM import LambdaCDM, Planck2018
from Units.Mpc_units import Mpc_units

UNITS = Mpc_units()
GeV = UNITS.GeV
EOS = Q.QCD_EOS(UNITS)

# --k-min of a three-k QCD rehearsal to --k-max 3e8: handover prompt 24's, and this campaign's
REHEARSAL_K_MIN = (3.6405e6, 2e6)

# (rate, linear, quadratic, cubic) of f_s and b_s, and the terms of g_s below 0.12 GeV as
# (coefficient, mass, function); S_fit = 1 + (7/4) f_s
F_S = (1.04190, 1.03400, 0.456426, 0.0595249)
B_S = (1.03365, 1.03397, 0.342548, 0.0506182)
LOW = (
    (1.923 * 7 / 4, Q.M_e, F_S),
    (3.442, Q.M_e, F_S),
    (3.468, Q.M_mu, F_S),
    (1.034, Q.M_pi0, B_S),
    (2.068, Q.M_piplus, B_S),
    (4.16, Q.M_1, B_S),
    (30.55, Q.M_2, B_S),
    (90.0, Q.M_3, B_S),
    (6209.0, Q.M_4, B_S),
)


def dlnGs_dlnT(T):
    """Analytic, T in GeV, each fit piece on its own side of the join; zero where g_s is constant."""
    if not Q.QCD_EOS.T_LO <= T <= Q.QCD_EOS.T_HI:
        return 0.0
    if T >= Q.QCD_EOS.T_120_MEV:
        x = log(T)

        def value_and_slope(co):
            return (
                Q.polynomial_sum(co, x),
                sum(i * c * x ** (i - 1) for i, c in co.items() if i),
            )

        (a, da), (b, db), (c, dc), (d, dd) = (
            value_and_slope(co)
            for co in (Q.a_coeffs, Q.b_coeffs, Q.c_coeffs, Q.d_coeffs)
        )
        r = c / d
        return da / a - db / b - r * (dc / c - dd / d) / (1 + r)
    total = 0.0
    for coefficient, mass, (rate, p1, p2, p3) in LOW:
        y = mass / T
        slope = exp(-rate * y) * (
            p1 + 2 * p2 * y + 3 * p3 * y * y - rate * (1 + y * (p1 + y * (p2 + y * p3)))
        )
        total -= coefficient * y * slope
    return total / EOS.Gs(T * GeV)


class Switched(QCD_Cosmology):
    """`wPerturbations` as the campaign would have it: the formula at every T, with no clamp."""

    def wPerturbations(self, z):
        rho = self._rho_fluid(z)
        cs2 = 1.0 / (3.0 + dlnGs_dlnT(float(rho["T"] / GeV)))
        return cs2 * rho["radiation"] / (rho["matter"] + rho["radiation"])


def gauss(f, a, b, order):
    x, w = np.polynomial.legendre.leggauss(order)
    return 0.5 * (b - a) * sum(wi * f(0.5 * (a + b) + 0.5 * (b - a) * xi) for xi, wi in zip(x, w))  # fmt: skip


def main():
    worst = 0.0
    for T in np.geomspace(1.1e-5, 1e4, 600):
        h = 1e-3
        if abs(log(T / Q.QCD_EOS.T_120_MEV)) < 3 * h:
            continue
        L = [log(EOS.Gs(T * exp(n * h) * GeV)) for n in (-2, -1, 1, 2)]
        worst = max(
            worst, abs((L[0] - 8 * L[1] + 8 * L[2] - L[3]) / (12 * h) - dlnGs_dlnT(T))
        )
    print(f"1. largest |analytic - difference| of d ln g_s/d ln T: {worst:.1e}, 600 T")

    quiet = contextlib.redirect_stdout(io.StringIO())
    models, grids, data = {}, {}, {}
    with quiet:
        for name, cls in (("today", QCD_Cosmology), ("switch", Switched)):
            m = models[name] = cls(
                store_id=0, units=UNITS, params=Planck2018(), max_z=1e20
            )
            grids[name] = source_grid(
                SOURCE_GRID_V2, z_init=PRODUCTION_Z_INIT_QCD, cosmology=m
            ).z_values
    a, b = (set(map(float, grids[n])) for n in models)
    lost, new = sorted(a - b), sorted(b - a)
    print(
        f"2. nodes today {len(a)}, with the switch {len(b)}; in common {len(a & b)}, only today {len(lost)}, only switch {len(new)}"
    )
    if lost or new:
        z = lost + new
        print(f"   they differ between z = {min(z):.4g} and {max(z):.4g}")

    for k_min in REHEARSAL_K_MIN:
        with quiet:
            small = [
                set(
                    map(
                        float,
                        source_grid(
                            SOURCE_GRID_V2,
                            z_init=PRODUCTION_Z_INIT_QCD,
                            z_end=250,
                            cosmology=c,
                            k_inv_Mpc=tuple(
                                np.logspace(np.log10(k_min), np.log10(3e8), 3)
                            ),
                        ).z_values,
                    )
                )
                for c in models.values()
            ]
        print(
            f"   three k from {k_min:g} to 3e8, zend 250: {len(small[0])} and {len(small[1])} nodes, {len(small[0] ^ small[1])} not shared"
        )

    m = models["switch"]
    grid = to_redshift_array(grids["switch"])
    with quiet:
        payload = compute_background._function(m, grid)
        old = compute_background._function(models["today"], to_redshift_array(grids["today"]))  # fmt: skip
    zs = np.array([float(z.z) for z in grid])
    cuts = np.array(_cosmology_break_points(m, zs.min(), zs.max()))
    for name, cosmo, d, znodes in (
        ("today", models["today"], old, np.array(sorted(a, reverse=True))),
        ("switch", m, payload, np.array(sorted(b, reverse=True))),
    ):
        err, size = [], []
        for z, got in zip(znodes, d["d_wPerturbations_dz_sample"]):
            u, h = np.log1p(z), 5e-4
            if z < 1e7 or np.min(abs(u - cuts)) < 3 * h:
                continue
            f = [cosmo.wPerturbations(np.expm1(u + n * h)) for n in (-2, -1, 1, 2)]
            err.append(got * (1 + z) - (f[0] - 8 * f[1] + 8 * f[2] - f[3]) / (12 * h))
            size.append(got * (1 + z))
        print(
            f"3. {name}: d c_s^2/du at the nodes, z > 1e7: largest error {np.max(np.abs(err)):.1e} (largest value {np.max(np.abs(size)):.2g}), {len(err)} nodes"
        )

    for name, cosmo in models.items():
        nodes = np.sort(np.log1p(sorted(a if name == "today" else b)))
        nodes = nodes[nodes > log(1e6)]
        edges = np.unique(np.concatenate([nodes, cuts[cuts > nodes[0]]]))
        integrands = {
            "c_s/H": lambda u, c=cosmo: sqrt(c.wPerturbations(np.expm1(u)))
            * exp(u)
            / c.Hubble(np.expm1(u)),
            "friction": lambda u, c=cosmo: 1.5 * (1 + c.wPerturbations(np.expm1(u))),
        }
        for label, f in integrands.items():
            worst = max(
                abs(gauss(f, p, q, 4) / gauss(f, p, q, 10) - 1)
                for p, q in zip(edges[:-1], edges[1:])
                if q - p > 1e-9
            )
            print(
                f"4. {name}: {label}, order 4 against 10, largest relative increment error {worst:.1e}"
            )

    with quiet:
        L = LambdaCDM(store_id=0, units=UNITS, params=Planck2018())
    ratio = L.omega_m / L.omega_r
    print("5. LambdaCDM, change in the sound phase since entry [rad] with (1/3)/(1 + 3 rho_m/4 rho_r)")  # fmt: skip
    for k_inv in (1e5, 1e6, 1e7, 1e8, 3e8):
        k = k_inv / UNITS.Mpc
        u0 = brentq(
            lambda u: log(L.Hubble(np.expm1(u)) / exp(u) / k), log(1e6), log(1e18)
        )
        cells = []
        for z_end in (1e9, 1e8, 1e7, 1e6):
            u = np.linspace(log(z_end), u0, 40001)
            y = np.exp(u)
            r = ratio / y
            rate = k * y / (L.H0 * np.sqrt(L.omega_r * y**4 + L.omega_m * y**3))
            d = np.sqrt(1 / 3 / (1 + 0.75 * r)) - np.sqrt(1 / 3 / (1 + r))
            cells.append(f"z={z_end:.0e}: {np.trapezoid(d * rate, u):.2g}")
        print(f"   k = {k_inv:.0e}/Mpc  " + "  ".join(cells))

    below_2_MeV(models["today"])


def below_2_MeV(cosmo):
    """What c_s^2 does below EOS_T_LO, where the plasma no longer has one temperature."""
    t_lo, t_2 = Q.QCD_EOS.T_LO, Q.QCD_EOS.EOS_T_LO

    def slope(f, x, h=2e-3):
        return (f(x - 2 * h) - 8 * f(x - h) + 8 * f(x + h) - f(x + 2 * h)) / (12 * h)

    def formula(x):
        return 1 / (3 + dlnGs_dlnT(exp(x)))

    def dlnG(x):
        return slope(lambda y: log(EOS.G(exp(y) * GeV)), x)

    def w_H(x):
        return (4 + dlnG(x)) / (3 + dlnGs_dlnT(exp(x))) - 1

    def from_H(x):
        if x < log(1.01 * t_lo):
            return 1 / 3
        return w_H(x) + slope(w_H, x) / (4 + dlnG(x))

    print(
        "6. below 2 MeV. dp/drho with p from the conservation law of the code's own rho is the reference"
    )
    print("   T [GeV]   today   held at 2 MeV   formula   reference")
    today, held = EOS.w(t_2 * GeV), formula(log(t_2))
    for T in (2e-3, 1e-3, 5e-4, 2e-4, 1e-4, 5e-5, 2e-5):
        x = log(T)
        print(
            f"   {T:.0e}   {today:.5f}   {held:.5f}   {formula(x):.5f}   {from_H(x):.5f}"
        )
    u_2 = brentq(lambda v: log(cosmo.T_photon(np.expm1(v)) / GeV / t_2), 15, 30)
    u = np.linspace(log(1e6), u_2, 20001)
    z = np.exp(u)
    x = np.log([float(cosmo.T_photon(v)) / GeV for v in z])
    rate = 1e6 / UNITS.Mpc * z / np.array([cosmo.Hubble(v) for v in z])
    nodes = np.linspace(x[0], x[-1], 1200)
    options = {
        "today": np.full(len(z), today),
        "held at 2 MeV": np.full(len(z), held),
        "formula": np.interp(x, nodes, [formula(v) for v in nodes]),
    }
    reference = np.interp(x, nodes, [from_H(v) for v in nodes])
    for z_end in (4.3e7, 1e7, 1e6):
        s = z >= z_end
        cells = [
            f"{n} {np.trapezoid((np.sqrt(c[s]) - np.sqrt(reference[s])) * rate[s], u[s]):+.0f}"
            for n, c in options.items()
        ]
        print(
            f"   k = 1e6/Mpc, sound phase from 2 MeV to z = {z_end:.1e}, minus the reference [rad]: "
            + ", ".join(cells)
        )


if __name__ == "__main__":
    main()
