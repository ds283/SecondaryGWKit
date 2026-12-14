"""
Prompt 16, step 2: the control L_z (acceptance item 3), the arm L_x, and the present cost.

For each sector and w, on the constant-w stand-in:
1. the relative errors of omega and d ln M/dz against the reference, for L_z and L_x, on the fit
   window of §0 (41 log-spaced x, 1000 down to 10) and fitted as c2/x^2 + c4/x^4 + c6/x^6;
2. the same errors on 41 log-spaced x from 10^3 down to 1, plus the §2.4 reading points;
3. the phase error E(x) = int_{z(10^3)}^{z(x)} (omega_arm - omega_ref) dz at the reading points,
   by Gauss-Legendre in ln x, at two panel densities (the second is the quadrature's own check);
4. the present cost (§2.4 item 7): production's residual table, build_phase_residual, over the
   span x_s .. the bottom of production's own node range (residual_node_range), for every start
   x_s of §2.3, at production's lattice density; and L_x's residual table on the same nodes.

Run:  PYTHONPATH=. ./venv/bin/python docs/handover/exact-phase/scripts/s02_control_and_Lx.py
"""

import json
import sys
import time
from math import log, sqrt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402

import ep_common as ep  # noqa: E402
from ComputeTargets.cumulative_table import CumulativeTable  # noqa: E402
from ComputeTargets.phase_residual import (  # noqa: E402
    RHO_GAUSS_ORDER,
    build_phase_residual,
    residual_node_range,
)

SCRIPT = Path(__file__).resolve()

#: §0's measured coefficients for T, which the control must reproduce to four significant figures
SECTION0_T = {
    "2/9": {"omega_c2": 0.0550013, "dlnM_c2": -0.0250021},
    "1/5": {"omega_c2": 0.0703142, "dlnM_c2": -0.0312528},
    "1/3": {"omega_c4": -1.4999, "dlnM_c4": 1.4995},
}

#: the start points of §2.3 (x_prod is read from s01's output, per sector, at k = 1e5/Mpc)
X_STARTS_FIXED = (1.0e2, 1.0e3, 1.0e4, 1.0e6)

#: the cost timings take the best of this many repeats
COST_REPEATS = 3

#: production's lattice density, samples per decade of z (main.py's default)
LATTICE_PER_DECADE = 100


def agree4(got: float, want: float) -> bool:
    """
    Agreement to four significant figures: |got - want| at most half a unit in the fourth
    significant figure of ``want``. (A comparison of the two values rounded to four figures is
    not used: it fails across a rounding boundary, e.g. 0.15625013 against 0.15625.)
    """
    if not (got == got and want == want) or want == 0.0:
        return False
    half_unit = 0.5 * 10.0 ** (np.floor(np.log10(abs(want))) - 3)
    return bool(abs(got - want) <= half_unit)


def x_prod_values():
    s01 = json.loads((ep.OUT / "s01_references.json").read_text())
    xp = s01["x_prod"]["k=1e+05/Mpc"]
    return {"T": float(xp["x_prod_T"]), "G": float(xp["x_prod_G"])}


def arm_errors(model, sector, w, k, ref, x):
    z = ep.z_of_x(sector, w, x)
    r = ref.at_z(z)
    om_z, dM_z = ep.Lz_omega_dlnM(model, sector, k, z)
    om_x, dM_x = ep.Lx_omega_dlnM(model, sector, k, z)
    return {
        "x": float(r["x"]),
        "z": z,
        "Lz_omega": ep.rel_err(om_z, r["omega"]),
        "Lz_dlnM": ep.dlnM_err(dM_z, r),
        "Lx_omega": ep.rel_err(om_x, r["omega"]),
        "Lx_dlnM": ep.dlnM_err(dM_x, r),
    }


def residual_cost(model, sector, w, k, x_s, integrand=None):
    """Production's residual table on the lattice from x_s down to x = 1, cut by
    residual_node_range; best-of-COST_REPEATS wall time and the integrand evaluations.
    """
    z_lo = ep.z_of_x(sector, w, x_s)
    z_hi = ep.z_of_x(sector, w, 1.0)
    num = int(round(LATTICE_PER_DECADE * (np.log10(z_hi) - np.log10(z_lo)) + 0.5))
    lattice = np.logspace(np.log10(z_hi), np.log10(z_lo), num=num)
    nodes = residual_node_range(model, k, lattice, "Tk" if sector == "T" else "Gk")
    best, evals = float("inf"), None
    for _ in range(COST_REPEATS):
        t0 = time.perf_counter()
        if integrand is None:
            tab = build_phase_residual(model, k, nodes, "Tk" if sector == "T" else "Gk")
        else:
            tab = CumulativeTable(nodes, integrand, RHO_GAUSS_ORDER, label="rho_Lx")
        best = min(best, time.perf_counter() - t0)
        evals = tab.evaluations
    return {
        "nodes": int(len(nodes)),
        "lattice_nodes": int(len(lattice)),
        "z_top_node": float(nodes[0]),
        "x_bottom": float(ep.x_of_z_mp(sector, w, float(nodes[0]))),
        "x_top": float(ep.x_of_z_mp(sector, w, float(nodes[-1]))),
        "wall_seconds_best": best,
        "integrand_evaluations": int(evals),
        "rho_total": float(tab.delta(float(nodes[0]), float(nodes[-1]))),
    }


def Lx_residual_integrand(model, sector, k):
    """L_x's analogue of phase_residual_integrand: (C - {x,z}/2)/(omega_Lx + sqrt(A))."""

    def f(z):
        A = ep.leading(model, sector, k, z)
        rest = ep.correction(model, sector, k, z) - 0.5 * ep.schwarzian_x_z_only(
            model, sector, z
        )
        return rest / (sqrt(A + rest) + sqrt(A))

    return f


def main():
    t_start = time.perf_counter()
    xprod = x_prod_values()
    lines = []
    results = {}
    control_ok = True
    for label, w in ep.W_CASES:
        wf = float(w)
        m = 1.5 * (1.0 + wf) - 1.0
        c2_pred = (1.0 - m * m) / (8.0 * m * m)
        for sector in ep.SECTORS:
            key = f"{sector} w={label}"
            model = ep.ConstWModel(w)
            k = ep.k_for(sector, w)
            ref = ep.Reference(sector, w)
            t0 = time.perf_counter()

            # 1. fits on §0's window
            fitpts = [arm_errors(model, sector, w, k, ref, x) for x in ep.FIT_X]
            xs = [p["x"] for p in fitpts]
            fits = {}
            for arm in ("Lz_omega", "Lz_dlnM", "Lx_omega", "Lx_dlnM"):
                coef, rms = ep.fit_power_law(xs, [p[arm] for p in fitpts], (2, 4, 6))
                fits[arm] = {
                    "c2": coef[2],
                    "c4": coef[4],
                    "c6": coef[6],
                    "rel_rms": rms,
                }
            # L_x slope between x = 30 and x = 300 (terms.md's reading)
            e30 = arm_errors(model, sector, w, k, ref, 30.0)
            e300 = arm_errors(model, sector, w, k, ref, 300.0)
            slope = {
                arm: (
                    (log(abs(e300[arm])) - log(abs(e30[arm])))
                    / (log(e300["x"]) - log(e30["x"]))
                    if e30[arm] and e300[arm]
                    else float("nan")
                )
                for arm in ("Lx_omega", "Lx_dlnM", "Lz_omega", "Lz_dlnM")
            }

            # 2. the reading grid, 10^3 down to 1
            grid = ep.reading_grid(1.0e3)
            pts = [arm_errors(model, sector, w, k, ref, x) for x in grid]

            # 3. phase error from x_s = 10^3, two densities
            phase = {}
            for arm, fn in (
                (
                    "Lz",
                    lambda z: ep.rel_err(
                        ep.Lz_omega_dlnM(model, sector, k, z)[0], ref.at_z(z)["omega"]
                    ),
                ),
                (
                    "Lx",
                    lambda z: ep.rel_err(
                        ep.Lx_omega(model, sector, k, z), ref.at_z(z)["omega"]
                    ),
                ),
            ):
                pts_x = [x for x in ep.READ_X if x < 1.0e3]
                e1 = ep.gauss_phase_error(
                    fn, ref, sector, w, 1.0e3, pts_x, per_efold=8, order=12
                )
                e2 = ep.gauss_phase_error(
                    fn, ref, sector, w, 1.0e3, pts_x, per_efold=16, order=12
                )
                phase[arm] = {
                    str(x): {
                        "E": e2[x],
                        "E_half_density": e1[x],
                        "quadrature_diff": e2[x] - e1[x],
                    }
                    for x in pts_x
                }

            # 4. present cost and L_x's residual table
            cost = {}
            for xs_label, x_s in [(f"{v:.0e}", v) for v in X_STARTS_FIXED] + [
                ("x_prod", xprod[sector])
            ]:
                cost[xs_label] = {
                    "x_s": x_s,
                    "production_residual": residual_cost(model, sector, w, k, x_s),
                    "Lx_residual": residual_cost(
                        model,
                        sector,
                        w,
                        k,
                        x_s,
                        integrand=Lx_residual_integrand(model, sector, k),
                    ),
                }

            res = {
                "m": m,
                "c2_predicted": c2_pred,
                "nu": float(ref.nu),
                "k": k,
                "fits_10_to_1000": fits,
                "slope_30_300": slope,
                "points": pts,
                "phase_error_from_1e3": phase,
                "cost": cost,
                "wall_seconds": time.perf_counter() - t0,
            }
            # the control (acceptance item 3), T only; G is measured
            chk = {}
            if sector == "T":
                if label in ("2/9", "1/5"):
                    for name, fitkey, cname in (
                        ("omega_c2", "Lz_omega", "c2"),
                        ("dlnM_c2", "Lz_dlnM", "c2"),
                    ):
                        got = fits[fitkey][cname]
                        want = SECTION0_T[label][name]
                        chk[name] = {
                            "fit": got,
                            "section0": want,
                            "agree_4sf": agree4(got, want),
                        }
                    chk["omega_c2_vs_prediction"] = {
                        "fit": fits["Lz_omega"]["c2"],
                        "predicted": c2_pred,
                        "agree_4sf": agree4(fits["Lz_omega"]["c2"], c2_pred),
                    }
                elif label == "1/3":
                    for name, fitkey, cname in (
                        ("omega_c4", "Lz_omega", "c4"),
                        ("dlnM_c4", "Lz_dlnM", "c4"),
                    ):
                        got = fits[fitkey][cname]
                        want = SECTION0_T[label][name]
                        # §0 quotes five figures; four significant figures is the acceptance
                        chk[name] = {
                            "fit": got,
                            "section0": want,
                            "agree_4sf": agree4(got, want),
                        }
                    chk["omega_c2_is_zero"] = {"fit": fits["Lz_omega"]["c2"]}
                else:
                    chk["omega_c2_vs_prediction"] = {
                        "fit": fits["Lz_omega"]["c2"],
                        "predicted": c2_pred,
                        "agree_4sf": agree4(fits["Lz_omega"]["c2"], c2_pred),
                    }
                for v in chk.values():
                    if "agree_4sf" in v and not v["agree_4sf"]:
                        control_ok = False
            res["control"] = chk
            results[key] = res

            lines.append(
                f"== {key}: m={m:.6f}  nu={float(ref.nu):.6f}  predicted c2=(1-m^2)/(8m^2)={c2_pred:.7f}"
            )
            for arm, f_ in fits.items():
                lines.append(
                    f"   fit {arm:9s} c2={f_['c2']:+.7e} c4={f_['c4']:+.7e} c6={f_['c6']:+.7e} rel_rms={f_['rel_rms']:.1e}"
                )
            lines.append(
                "   slope 30..300: "
                + "  ".join(f"{a}={v:+.4f}" for a, v in slope.items())
            )
            for c, v in chk.items():
                lines.append(f"   control {c}: {v}")
            for x in ep.TABLE_X:
                p = next(pp for pp in pts if abs(pp["x"] / x - 1) < 1e-9)
                lines.append(
                    f"   x={x:>5g}: Lz omega {p['Lz_omega']:+.3e} dlnM {p['Lz_dlnM']:+.3e} phase {phase['Lz'][str(x)]['E']:+.3e}"
                    f" | Lx omega {p['Lx_omega']:+.3e} dlnM {p['Lx_dlnM']:+.3e} phase {phase['Lx'][str(x)]['E']:+.3e}"
                )
            p19 = next(pp for pp in pts if abs(pp["x"] / 19.0 - 1) < 1e-9)
            lines.append(f"   L_x omega error at x=19: {p19['Lx_omega']:+.4e}")
            for xs_label, c in cost.items():
                pr, lx = c["production_residual"], c["Lx_residual"]
                lines.append(
                    f"   cost x_s={xs_label}: production residual {pr['nodes']} nodes, x {pr['x_top']:.3g}..{pr['x_bottom']:.3g},"
                    f" {pr['integrand_evaluations']} evals, {pr['wall_seconds_best'] * 1e3:.2f} ms;"
                    f"  L_x residual {lx['integrand_evaluations']} evals, {lx['wall_seconds_best'] * 1e3:.2f} ms"
                )
            print(
                "\n".join(
                    lines[-(len(fits) + len(chk) + len(ep.TABLE_X) + len(cost) + 3) :]
                ),
                flush=True,
            )

    lines.append(f"CONTROL HOLDS (T, four significant figures): {control_ok}")
    lines.append(f"wall time {time.perf_counter() - t_start:.1f} s")
    ep.write_json(
        "s02_control_and_Lx.json",
        {
            "results": results,
            "control_holds": control_ok,
            "wall_seconds": time.perf_counter() - t_start,
        },
        SCRIPT,
    )
    ep.write_text("s02_control_and_Lx.txt", lines, SCRIPT)
    print(lines[-2])
    print(lines[-1])


if __name__ == "__main__":
    main()
