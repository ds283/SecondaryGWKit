"""
`handover` prompt 21 §2.9: the basis of ``ComputeTargets/tests/test_exact_phase.py``'s accuracy
thresholds.

For each sector on the test's stand-in (constant w = 2/9, no points), at the test's own points
(``end_to_end_points``: 21 uniform in t on [t_bot, t_j], 37 on (t_j, t_top]):
* the adapter's worst |dy| and |dR| against ``scipy.special`` (what the test computes), below and
  above the junction;
* the same against prompt 16's 40-digit ``Reference`` (``ep_common.Reference.at_x``);
* ``scipy.special``'s own error against the 40-digit reference at the same points;
* each test threshold over the worst error, and over scipy's own error (which must be >= 10:
  prompt 21 §5's stop condition).
And for the null-point test: the worst difference of y, R and alpha with and without the points,
against ``NULL_POINT_TOL``.

Run (writes out/test_thresholds.json and .txt):
    PYTHONPATH=. ./venv/bin/python docs/handover/exact-phase-adapter/scripts/test_thresholds.py
"""

import argparse
import sys
from fractions import Fraction
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ea_common as ea  # noqa: E402
import ep_common as ep  # noqa: E402  (prompt 16's Reference, on the path ea_common sets)
from mpmath import mp  # noqa: E402


from ComputeTargets.tests import test_exact_phase as tm  # noqa: E402

SCRIPT = Path(__file__).resolve()


def measure(sector):
    model, _, ph = tm.build(sector)
    ref = ep.Reference(sector, Fraction(tm.W).limit_denominator(100))
    below, above = tm.end_to_end_points(ph)
    rho_bot_mp = ref.at_x(model.x_of_t(ph.t_bot))["rho"]
    out = {}
    for part, ts in (("Kc", below), ("K", above)):
        w = {k: 0.0 for k in ("y_sp", "R_sp", "y_mp", "R_mp", "sp_y", "sp_R")}
        for t in ts:
            r = ph.read_t(t)
            x = model.x_of_t(t)
            b = ref.at_x(x)
            y_sp = model.exact_y(t)
            R_sp = model.exact_R(t, ph.t_bot)
            with mp.workdps(ep.REF_DPS):
                y_mp = mp.log(b["alpha_x"])
                R_mp = rho_bot_mp - b["rho"]
                w["y_sp"] = max(w["y_sp"], abs(r.y - y_sp))
                w["R_sp"] = max(w["R_sp"], abs(r.R - R_sp))
                w["y_mp"] = max(w["y_mp"], abs(float(mp.mpf(r.y) - y_mp)))
                w["R_mp"] = max(w["R_mp"], abs(float(mp.mpf(r.R) - R_mp)))
                w["sp_y"] = max(w["sp_y"], abs(float(mp.mpf(y_sp) - y_mp)))
                w["sp_R"] = max(w["sp_R"], abs(float(mp.mpf(R_sp) - R_mp)))
        out[part] = w
    return out


def null_points(sector):
    _, _, bare = tm.build(sector)
    pts = [tm.X_POINT[sector]["band"], tm.X_POINT[sector]["below"]]
    _, _, ph = tm.build(sector, points=pts)
    below, above = tm.end_to_end_points(ph)
    worst = {"y": 0.0, "R": 0.0, "alpha": 0.0}
    for t in below + above:
        if any(u - ph.standoff < t < u + ph.standoff for u in ph.points):
            continue
        a, b = ph.read_t(t), bare.read_t(t)
        worst["y"] = max(worst["y"], abs(a.y - b.y))
        worst["R"] = max(worst["R"], abs(a.R - b.R))
        worst["alpha"] = max(worst["alpha"], abs(a.alpha / b.alpha - 1.0))
    return worst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ea.OUT))
    args = ap.parse_args()
    prov = ea.provenance(SCRIPT)
    thr = {
        "Kc": {"y": tm.KC_Y_TOL, "R": tm.KC_R_TOL},
        "K": {"y": tm.K_Y_TOL, "R": tm.K_R_TOL},
    }
    lines = [
        f"stand-in: constant w = {tm.W!r}, x(z=0) = 1e9 (T), 1e11 (G), no points; points: "
        "21 uniform in t on [t_bot, t_j] (Kc), 37 on (t_j, t_top] (K)",
        "",
        "sector part | adapter-scipy y, R | adapter-40digit y, R | scipy own y, R | "
        "threshold y, R | thr/worst y, R | thr/scipy own y, R",
    ]
    rows = {}
    ok = True
    for sector in ("T", "G"):
        m = measure(sector)
        rows[sector] = m
        for part in ("Kc", "K"):
            w, th = m[part], thr[part]
            r_worst = (th["y"] / w["y_sp"], th["R"] / w["R_sp"])
            r_own = (th["y"] / w["sp_y"], th["R"] / w["sp_R"])
            ok &= min(r_own) >= 10.0 and min(r_worst) > 1.0
            w["thr_over_worst"] = r_worst
            w["thr_over_scipy_own"] = r_own
            lines.append(
                f"{sector} {part:2s} | {w['y_sp']:.2e}, {w['R_sp']:.2e} | "
                f"{w['y_mp']:.2e}, {w['R_mp']:.2e} | {w['sp_y']:.2e}, {w['sp_R']:.2e} | "
                f"{th['y']:.0e}, {th['R']:.0e} | {r_worst[0]:.1f}, {r_worst[1]:.1f} | "
                f"{r_own[0]:.0f}, {r_own[1]:.0f}"
            )
    lines.append("")
    lines.append(
        "every threshold is above its worst error and at least 10 times scipy's own error: "
        + ("yes" if ok else "NO")
    )
    lines.append("")
    lines.append(
        f"null points (band and below the junction) against none: threshold "
        f"{tm.NULL_POINT_TOL:.0e}"
    )
    nulls = {}
    for sector in ("T", "G"):
        n = null_points(sector)
        nulls[sector] = n
        lines.append(
            f"  {sector}: worst |dy| {n['y']:.2e}, |dR| {n['R']:.2e} rad, "
            f"|dalpha/alpha| {n['alpha']:.2e}; threshold over worst "
            f"{tm.NULL_POINT_TOL / max(n.values()):.1f}"
        )
    print("\n".join(lines))
    ea.write_outputs(
        args.out,
        "test_thresholds",
        prov,
        {"end_to_end": rows, "null_points": nulls, "all_hold": ok},
        lines,
    )


if __name__ == "__main__":
    main()
