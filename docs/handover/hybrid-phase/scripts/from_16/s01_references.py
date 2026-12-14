"""
Prompt 16, step 1: the models, the index, the references, and x_prod (acceptance item 2).

1. The stand-ins (§2.1): every ModelFunctions entry an arm uses, and the three tables, against the
   closed forms at five redshifts across the range used.
2. production's Q_z on the stand-in against the closed form, to rounding.
3. nu derived from the code's own Q_z (exact rationals), against domenech.py, analytic_Gk.py and
   analytic_Tk.py; and analytic_T / analytic_G against the reference's Bessel form.
4. The reference satisfies the code's equation (TkNumericIntegration.RHS, GkNumericIntegration.RHS
   coefficients), residual at 60 digits; and its modulus phase satisfies Kummer's equation.
5. x_prod: k tau_s(zend) and k tau(zend) on the LambdaCDM model main.py builds, for
   k = 1e5/Mpc and 3e8/Mpc at zend = 0.1, by compute_background's undecorated function (no Ray).

Run:  PYTHONPATH=. ./venv/bin/python docs/handover/exact-phase/scripts/s01_references.py
"""

import sys
import time
from fractions import Fraction
from math import log, sqrt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
from scipy.integrate import quad  # noqa: E402

import ep_common as ep  # noqa: E402
from ComputeTargets import analytic_Gk, analytic_Tk  # noqa: E402
from ComputeTargets.tests import domenech  # noqa: E402

SCRIPT = Path(__file__).resolve()

#: x at which the substitution and Kummer residuals are evaluated
CHECK_X = ("1", "5", "19", "400", "1e4", "1e6")

#: five redshifts across the range used, per model: x from the deepest start down to x = 0.5
CHECK_RANGE_X = (0.5, 1.0e10)


def model_checks(lines):
    out = {}
    for label, w in ep.W_CASES:
        for sector in ep.SECTORS:
            x_top = min(CHECK_RANGE_X[1], ep.X_AT_Z0[sector] / 10.0)
            nodes = ep.table_nodes(sector, w, x_top, CHECK_RANGE_X[0])
            model = ep.ConstWModel(w, z_nodes=nodes)
            q = ep._mp_params(sector, w)
            k = ep.k_for(sector, w)
            zs = np.geomspace(nodes[-1] * 1.2, nodes[0] / 2.0, 5)
            worst = {}
            f = model.functions
            with mp.workdps(50):
                p, wm = q["p"], q["w"]
                for z in zs:
                    s = 1 + mp.mpf(z)
                    closed = {
                        "Hubble": s**p,
                        "epsilon": p,
                        "d_epsilon_dz": mp.mpf(0),
                        "d2_epsilon_dz2": mp.mpf(0),
                        "wPerturbations": wm,
                        "d_wPerturbations_dz": mp.mpf(0),
                        "d2_wPerturbations_dz2": mp.mpf(0),
                        "d_lnH_dz": p / s,
                        "d2_lnH_dz2": -p / s**2,
                        "d3_lnH_dz3": 2 * p / s**3,
                    }
                    for name, ref in closed.items():
                        val = getattr(f, name)(float(z))
                        if ref == 0:
                            err = abs(val)
                        else:
                            err = float(abs(mp.mpf(val) / ref - 1))
                        worst[name] = max(worst.get(name, 0.0), err)
                    # production's Q_z, its split, and d ln omega/dz, against the closed form
                    if sector == "T":
                        c0 = (
                            mp.mpf(3) / 2 * (1 + p) * (1 + wm)
                            - p * (3 + p / 2) / 2
                            - mp.mpf(9) / 4 * (1 + wm) ** 2
                        )
                        A = wm * q["k"] ** 2 / s ** (2 * p)
                    else:
                        c0 = mp.mpf(3) / 2 * p - p**2 / 4 - 2
                        A = q["k"] ** 2 / s ** (2 * p)
                    Q = A + c0 / s**2
                    dQ = -2 * p * A / s - 2 * c0 / s**3
                    for name, val, ref in (
                        ("Q_z (A+B+C)", ep.omega_sq(model, sector, k, float(z)), Q),
                        ("leading A", ep.leading(model, sector, k, float(z)), A),
                        (
                            "correction B+C",
                            ep.correction(model, sector, k, float(z)),
                            c0 / s**2,
                        ),
                        (
                            "d ln omega/dz",
                            ep.dln_omega(model, sector, k, float(z)),
                            dQ / (2 * Q),
                        ),
                    ):
                        if ref == 0:
                            # G's correction vanishes identically in exact radiation: absolute
                            err = abs(val)
                        else:
                            err = float(abs(mp.mpf(val) / ref - 1))
                        worst[name] = max(worst.get(name, 0.0), err)
                    # tables: k * cs_tau.delta (T) or k * tau.delta (G) against the exact x
                    # difference, and friction_F.delta, between this z and the next node up
                    za, zb = float(z) * 1.3, float(z)
                    tab = f.cs_tau if sector == "T" else f.tau
                    dx = k * tab.delta(za, zb)
                    dx_ref = ep.x_of_z_mp(sector, w, zb) - ep.x_of_z_mp(sector, w, za)
                    worst["k * leading table .delta"] = max(
                        worst.get("k * leading table .delta", 0.0),
                        float(abs(mp.mpf(dx) / dx_ref - 1)),
                    )
                    dF = f.friction_F.delta(za, zb)
                    dF_ref = (
                        mp.mpf(3)
                        / 2
                        * (1 + wm)
                        * (mp.log(1 + mp.mpf(zb)) - mp.log(1 + mp.mpf(za)))
                    )
                    worst["friction_F.delta"] = max(
                        worst.get("friction_F.delta", 0.0),
                        float(abs(mp.mpf(dF) / dF_ref - 1)),
                    )
            out[f"{sector} w={label}"] = {
                "z_checked": [float(v) for v in zs],
                "x_checked": [float(ep.x_of_z_mp(sector, w, float(v))) for v in zs],
                "max_rel_err": worst,
                "table_nodes": len(nodes),
            }
            lines.append(
                f"model {sector} w={label}: nodes={len(nodes)}  "
                + "  ".join(f"{n}={v:.2e}" for n, v in worst.items())
            )
    return out


def nu_checks(lines):
    out = {}
    for label, w in ep.W_CASES:
        p = Fraction(3, 2) * (1 + w)
        b = (1 - 3 * w) / (1 + 3 * w)  # domenech: w = (1-b)/(3(1+b))
        assert Fraction(1) - b == 3 * w * (1 + b), "b inversion"
        for sector in ep.SECTORS:
            c0, nu2 = ep.nu_from_code_Qz(sector, w, p)
            nu_expected = (
                (Fraction(3, 2) + b) if sector == "T" else (Fraction(1, 2) + b)
            )
            ok = nu2 == nu_expected * nu_expected
            # the double paths of the oracles
            bf = float(b)
            dom_w = domenech.w_of_b(bf)
            wf = float(w)
            b_gk = (1.0 - 3.0 * wf) / (
                1.0 + 3.0 * wf
            )  # analytic_Gk / analytic_Tk's own b
            oracle_nu = (0.5 + b_gk) if sector == "G" else (1.5 + b_gk)
            ref = ep.Reference(sector, w)
            out[f"{sector} w={label}"] = {
                "c0": str(c0),
                "nu_squared_from_Qz": str(nu2),
                "nu_expected": str(nu_expected),
                "exact_match": bool(ok),
                "domenech_w_of_b(b) - w": dom_w - wf,
                "oracle_nu (analytic_Gk n0 / analytic_Tk n1)": oracle_nu,
                "reference_nu (stand-in doubles)": float(ref.nu),
                "reference_nu - oracle_nu": float(ref.nu - mp.mpf(oracle_nu)),
            }
            lines.append(
                f"nu {sector} w={label}: c0={c0}  nu^2={nu2}  expected ({'3/2' if sector == 'T' else '1/2'}+b)^2"
                f"={nu_expected * nu_expected}  exact={ok}  ref nu={mp.nstr(ref.nu, 20)}  "
                f"oracle nu={oracle_nu!r}  domenech w_of_b(b)-w={dom_w - wf:.1e}"
            )
            if not ok:
                raise SystemExit(
                    f"STOP: nu from Q_z disagrees with the oracles for {sector} w={label}"
                )
    return out


def oracle_form_checks(lines):
    """analytic_T and analytic_G, evaluated in double by production's oracle code, against the
    reference's Bessel form at 40 digits: ratio constant (T), value (G)."""
    out = {}
    for label, w in ep.W_CASES:
        wf = float(w)
        b = (1.0 - 3.0 * wf) / (1.0 + 3.0 * wf)
        refT = ep.Reference("T", w)
        refG = ep.Reference("G", w)
        worstT, worstG = 0.0, 0.0
        for xs in ("2", "19", "400", "1e4"):
            x = mp.mpf(xs)
            # T: compute_analytic_T(k, w, tau) = 2^nu Gamma(5/2+b) x^-nu J_nu(x), x = k c_s tau
            k, tau = 1.0, float(x) / sqrt(wf)
            xx = mp.mpf(k) * mp.sqrt(mp.mpf(wf)) * mp.mpf(tau)
            with mp.workdps(40):
                nuT = refT.nu
                ref_val = (
                    mp.mpf(2) ** nuT
                    * mp.gamma(mp.mpf(5) / 2 + mp.mpf(b))
                    * xx ** (-nuT)
                    * mp.besselj(nuT, xx)
                )
                val = analytic_Tk.compute_analytic_T(k, wf, tau)
                worstT = max(worstT, float(abs(mp.mpf(val) / ref_val - 1)))
                # G: -H_s (pi/2) sqrt(tau tau_s) [J(x_s) Y(x) - J(x) Y(x_s)], at x_s = x/3
                nuG = refG.nu
                tau_s = tau / 3.0
                H_s = 2.5
                x1 = mp.mpf(tau)
                x0 = mp.mpf(tau_s)
                ref_g = (
                    -mp.mpf(H_s)
                    * mp.pi
                    / 2
                    * mp.sqrt(x1 * x0)
                    * (
                        mp.besselj(nuG, x0) * mp.bessely(nuG, x1)
                        - mp.besselj(nuG, x1) * mp.bessely(nuG, x0)
                    )
                )
                val_g = analytic_Gk.compute_analytic_G(1.0, wf, tau_s, tau, H_s)
                worstG = max(worstG, float(abs(mp.mpf(val_g) / ref_g - 1)))
        out[f"w={label}"] = {
            "analytic_T_vs_reference": worstT,
            "analytic_G_vs_reference": worstG,
        }
        lines.append(
            f"oracle forms w={label}: analytic_Tk.compute_analytic_T vs 2^nu Gamma(5/2+b) x^-nu J_nu: {worstT:.2e};"
            f"  analytic_Gk.compute_analytic_G vs reference Bessel form: {worstG:.2e}"
        )
    return out


def substitution_checks(lines):
    """
    The exact solutions satisfy the code's equations, with exact-rational backgrounds:
        T'' + P T' + R T = 0, P = (eps - 3(1+w))/s, R = (3(1+w) - 2 eps)/s^2 + w k^2/H^2
            (TkNumericIntegration.RHS), T = x^-nu Z_nu(x), x = k c_s tau
        G'' + (eps/s) G' + (k^2/H^2 + (eps - 2)/s^2) G = 0   (GkNumericIntegration.RHS),
            G = x^(1/2) Z_nu(x), x = k tau
    for Z = J and Y; and the modulus phase alpha_x = 2/(pi x (J^2+Y^2)) satisfies Kummer's
    equation alpha_x^2 = Q_x - {theta, x}/2 with Q_x = 1 - (nu^2 - 1/4)/x^2.
    """
    out = {}
    with mp.workdps(60):
        for label, w in ep.W_CASES:
            wm = mp.mpf(w.numerator) / w.denominator
            p = mp.mpf(3) / 2 * (1 + wm)
            m = p - 1
            b = (1 - 3 * wm) / (1 + 3 * wm)
            for sector in ep.SECTORS:
                nu = (mp.mpf(3) / 2 + b) if sector == "T" else (mp.mpf(1) / 2 + b)
                c = mp.sqrt(wm) if sector == "T" else mp.mpf(1)
                k = mp.mpf(10) ** 8
                worst_ode, worst_kummer = mp.mpf(0), mp.mpf(0)
                for xs in CHECK_X:
                    x = mp.mpf(xs)
                    s = (k * c / (m * x)) ** (1 / m)
                    H = s**p
                    eps = p
                    dx = -m * x / s
                    d2x = m * (m + 1) * x / s**2
                    for Zf in (mp.besselj, mp.bessely):
                        Z = Zf(nu, x)
                        Z1 = Zf(nu, x, 1)
                        Z2 = Zf(nu, x, 2)
                        if sector == "T":
                            f0 = x ** (-nu) * Z
                            f1 = -nu * x ** (-nu - 1) * Z + x ** (-nu) * Z1
                            f2 = (
                                nu * (nu + 1) * x ** (-nu - 2) * Z
                                - 2 * nu * x ** (-nu - 1) * Z1
                                + x ** (-nu) * Z2
                            )
                            P = (eps - 3 * (1 + wm)) / s
                            R = (3 * (1 + wm) - 2 * eps) / s**2 + wm * k**2 / H**2
                        else:
                            f0 = mp.sqrt(x) * Z
                            f1 = Z / (2 * mp.sqrt(x)) + mp.sqrt(x) * Z1
                            f2 = (
                                -Z / (4 * x * mp.sqrt(x))
                                + Z1 / mp.sqrt(x)
                                + mp.sqrt(x) * Z2
                            )
                            P = eps / s
                            R = k**2 / H**2 + (eps - 2) / s**2
                        T0 = f0
                        T1 = f1 * dx
                        T2 = f2 * dx**2 + f1 * d2x
                        res = T2 + P * T1 + R * T0
                        scale = abs(T2) + abs(P * T1) + abs(R * T0)
                        worst_ode = max(worst_ode, abs(res) / scale)
                    # Kummer, in x
                    alpha = lambda xx: 2 / (
                        mp.pi * xx * (mp.besselj(nu, xx) ** 2 + mp.bessely(nu, xx) ** 2)
                    )  # noqa: E731
                    a0 = alpha(x)
                    a1 = mp.diff(alpha, x, 1)
                    a2 = mp.diff(alpha, x, 2)
                    S = a2 / a0 - mp.mpf(3) / 2 * (a1 / a0) ** 2
                    Qx = 1 - (nu**2 - mp.mpf(1) / 4) / x**2
                    kres = a0**2 - Qx + S / 2
                    worst_kummer = max(
                        worst_kummer, abs(kres) / (a0**2 + abs(Qx) + abs(S) / 2)
                    )
                out[f"{sector} w={label}"] = {
                    "ode_relative_residual_max": mp.nstr(worst_ode, 3),
                    "kummer_relative_residual_max": mp.nstr(worst_kummer, 3),
                    "x_checked": list(CHECK_X),
                }
                lines.append(
                    f"substitution {sector} w={label}: code's ODE residual (J and Y) max {mp.nstr(worst_ode, 3)};"
                    f"  Kummer residual of the modulus phase max {mp.nstr(worst_kummer, 3)}  (60 digits)"
                )
                if worst_ode > mp.mpf(10) ** -38 or worst_kummer > mp.mpf(10) ** -38:
                    raise SystemExit(
                        f"STOP: reference residual not at the 40-digit level for {sector} w={label}"
                    )
    return out


def reference_vs_hankel(lines):
    """At large x the reference's modulus against Hankel's series: a check on mpmath there."""
    out = {}
    with mp.workdps(50):
        for label, w in ep.W_CASES:
            for sector in ep.SECTORS:
                ref = ep.Reference(sector, w)
                mu = 4 * ref.nu**2
                worst = mp.mpf(0)
                for xs in ("1e7", "1e9", "1e10"):
                    x = mp.mpf(xs)
                    a = ref.at_x(x)["alpha_x"]
                    # pi x (J^2+Y^2)/2 ~ 1 + (mu-1)/(8x^2) + 3(mu-1)(mu-9)/(128 x^4) + ...
                    series = (
                        1
                        + (mu - 1) / (8 * x**2)
                        + 3 * (mu - 1) * (mu - 9) / (128 * x**4)
                    )
                    worst = max(worst, abs(1 / a / series - 1))
                out[f"{sector} w={label}"] = mp.nstr(worst, 3)
                lines.append(
                    f"reference vs Hankel series {sector} w={label}, x in 1e7..1e10: {mp.nstr(worst, 3)}"
                )
    return out


def x_prod(lines):
    """
    The deepest x production reaches, on the LambdaCDM model main.py builds: compute_background's
    undecorated function on the version-2 source grid (what main.py builds today), its tau and
    cs_tau tables rebuilt from the persisted limbs as BackgroundModel does, read at zend = 0.1.
    Cross-checked against scipy.quad of the closed forms.
    """
    from ComputeTargets.BackgroundModel import (
        CS_TAU_GAUSS_ORDER,
        TAU_GAUSS_ORDER,
        _cosmology_break_points,
        _cs_over_Hubble,
        compute_background,
    )
    from ComputeTargets.cumulative_table import CumulativeTable
    from ComputeTargets.tests.wkb_reference import (
        PRODUCTION_Z_END,
        SOURCE_GRID_V2,
        source_grid_redshifts,
    )
    from CosmologyModels.LambdaCDM import LambdaCDM, Planck2018
    from Units import Mpc_units

    units = Mpc_units()
    cosmo = LambdaCDM(store_id=0, units=units, params=Planck2018())
    t0 = time.perf_counter()
    grid = source_grid_redshifts(SOURCE_GRID_V2, cosmology=cosmo)
    payload = compute_background._function(cosmo, grid)
    t_build = time.perf_counter() - t0
    z_nodes = np.array(grid.as_float_list(), dtype=float)
    bp = _cosmology_break_points(cosmo, float(z_nodes[-1]), float(z_nodes[0]))
    tau = CumulativeTable(
        z_nodes,
        lambda z: 1.0 / cosmo.Hubble(z),
        TAU_GAUSS_ORDER,
        hi=payload["tau_hi_sample"],
        lo=payload["tau_lo_sample"],
        break_points=bp,
        label="tau",
    )
    cs_tau = CumulativeTable(
        z_nodes,
        _cs_over_Hubble(cosmo),
        CS_TAU_GAUSS_ORDER,
        hi=payload["cs_tau_hi_sample"],
        lo=payload["cs_tau_lo_sample"],
        break_points=bp,
        label="cs_tau",
    )
    zend = PRODUCTION_Z_END
    tau_end = tau.value(zend)
    cs_tau_end = cs_tau.value(zend)

    # closed-form cross-check: int_zend^inf dz/H and int c_s dz/H, split in log(1+z)
    def integ(f):
        tot = 0.0
        edges = np.expm1(np.linspace(np.log1p(zend), np.log1p(z_nodes[0]), 200))
        for a, b2 in zip(edges[:-1], edges[1:]):
            tot += quad(f, a, b2, epsabs=0, epsrel=1e-13, limit=200)[0]
        # beyond the grid top, radiation: tau_init's own asymptote (compute_background)
        return tot

    tau_q = integ(lambda z: 1.0 / cosmo.Hubble(z)) + float(tau.value(float(z_nodes[0])))
    cs_q = integ(lambda z: sqrt(cosmo.wPerturbations(z)) / cosmo.Hubble(z)) + float(
        cs_tau.value(float(z_nodes[0]))
    )
    out = {
        "grid": "version 2 source grid (wkb_reference.source_grid_redshifts(SOURCE_GRID_V2)), LambdaCDM Planck2018",
        "grid_nodes": int(len(z_nodes)),
        "z_top": float(z_nodes[0]),
        "zend": zend,
        "build_seconds": t_build,
        "tau(zend)": tau_end,
        "cs_tau(zend)": cs_tau_end,
        "tau(zend) by quad": tau_q,
        "cs_tau(zend) by quad": cs_q,
    }
    for k_inv in (1.0e5, 3.0e8):
        k = k_inv / units.Mpc
        out[f"k={k_inv:.0e}/Mpc"] = {
            "x_prod_T": k * cs_tau_end,
            "x_prod_G": k * tau_end,
        }
        lines.append(
            f"x_prod at k={k_inv:.0e}/Mpc, zend={zend}: T (k tau_s) = {k * cs_tau_end:.10e}   "
            f"G (k tau) = {k * tau_end:.10e}"
        )
    lines.append(
        f"  tau(zend) table {tau_end:.15e} vs quad {tau_q:.15e};  cs_tau(zend) table {cs_tau_end:.15e} vs quad {cs_q:.15e}"
    )
    return out


def main():
    lines = []
    t0 = time.perf_counter()
    payload = {
        "model_checks": model_checks(lines),
        "nu": nu_checks(lines),
        "oracle_forms": oracle_form_checks(lines),
        "substitution": substitution_checks(lines),
        "reference_vs_hankel": reference_vs_hankel(lines),
        "x_prod": x_prod(lines),
    }
    payload["wall_seconds"] = time.perf_counter() - t0
    lines.append(f"wall time {payload['wall_seconds']:.1f} s")
    ep.write_json("s01_references.json", payload, SCRIPT)
    ep.write_text("s01_references.txt", lines, SCRIPT)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
