"""
`handover` prompt 20, §2.7: the equivalence record. The package's K_c and K against prompt 19's
harness copies, and the tests' stand-in and exact solution against prompt 16's.

It imports the harness copies in ``docs/handover/hybrid-breakpoints/scripts/from_18/`` read-only,
through prompt 19's ``bp_common.py`` (which sets their paths), and never edits them; it writes no
bytecode beside them. It patches only inside this process.

1. **The stand-in check.** ``Collocation/tests/standin.ConstantW`` (closed forms) against prompt
   16's ``ConstWModel`` through production's ``Tk|Gk_omegaEff_sq_leading`` and ``_correction``
   (``HarnessProblem`` below, the harness's own arithmetic), at the nodes of one K_c solve per
   cell.
2. **K_c (Q3).** The package's ``solve_segments`` against ``kc_solver.solve_segments`` on the same
   segments (the tests' domain, x = 1000 .. e^3, one interval per decade of x, without and with a
   null point halfway in t), for T and G at w in {1/3, 2/9, 1/5, 1/9}, degree 24 and 32, tolerance
   1e-11: the largest |dy| and |dR| at 401 points and at the harness's nodes;
   max |D_package - D_Trefethen| at both degrees; the harness's end-node offsets. Then the run
   again with the harness's operators (``cheb_D``, its affine nodes, its D^2 and weights)
   substituted for ``kummer_collocation.interval_operators``: it must give the harness's numbers
   bit for bit.
3. **K (Q4).** The package's ``integrate_kummer`` against ``hybrid.run_K(restart="continuous")``
   from the same exact state at x = e^5 up to x = e^2, with the same stops, without and with the
   null point, at K tolerances 1e-10 and 1e-11: every state, bit for bit, and the counters.
4. **Accuracy (Q5)** at the reference setting, exactly as the tests measure it, and **the
   reference's own error**: ``scipy.special``'s y and R-difference against prompt 16's 40-digit
   ``Reference.at_x`` at every point the tests read, set beside the tests' thresholds.
5. **The null point (Q6)** and **the refusals (Q7)**, as the tests run them, recorded.

    PYTHONPATH=. ./venv/bin/python docs/handover/collocation-package/scripts/harness_equivalence.py

Writes ``out/harness_equivalence.json`` and ``out/harness_equivalence.txt``. No Ray, no store, no
lock.
"""

import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from fractions import Fraction
from math import exp, expm1, log, log1p, sqrt
from pathlib import Path

sys.dont_write_bytecode = True

SCRIPT = Path(__file__).resolve()
RECORDS = SCRIPT.parents[1]
OUT = RECORDS / "out"
REPO = SCRIPT.parents[4]
HARNESS = REPO / "docs" / "handover" / "hybrid-breakpoints" / "scripts"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HARNESS))

import bp_common as bc  # noqa: E402  (puts from_18, from_16 and from_17 on sys.path)

import mpmath as mp  # noqa: E402
import numpy as np  # noqa: E402
import scipy  # noqa: E402

import ep_common as ep  # noqa: E402
import hybrid as hy  # noqa: E402
import kc_solver as kc  # noqa: E402
import s04_Kc  # noqa: E402

from Collocation import chebyshev as cheb  # noqa: E402
from Collocation import kummer_collocation as kcol  # noqa: E402
from Collocation import kummer_ivp as kivp  # noqa: E402
from Collocation.problem import KummerSolveError  # noqa: E402
from Collocation.tests import standin as si  # noqa: E402
from Collocation.tests import test_kummer_collocation as t_kc  # noqa: E402
from Collocation.tests import test_kummer_ivp as t_k  # noqa: E402

from Quadrature.integrators.numeric_with_phase_cut import (  # noqa: E402
    BREAK_POINT_STANDOFF,
)

STANDOFF = float(BREAK_POINT_STANDOFF)
assert STANDOFF == t_kc.STANDOFF == t_k.STANDOFF

W_CASES = tuple((label, w) for label, w in ep.W_CASES)  # 1/3, 2/9, 1/5, 1/9
SECTORS = ("T", "G")
KC_DEGREES = (24, 32)
KC_TOL = 1.0e-11
K_TOLS = (1.0e-10, 1.0e-11)

COPIES = (
    "kc_solver.py",
    "hybrid.py",
    "s04_Kc.py",
    "s03_K.py",
    "ep_common.py",
    "hp_common.py",
    "cd_common.py",
)


# ---------------------------------------------------------------------------------------------
# provenance
# ---------------------------------------------------------------------------------------------


def sha256_of(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def provenance():
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True
        ).stdout.strip()
    )
    copies = {}
    for name in COPIES:
        for d in (bc.FROM_18, bc.FROM_18 / "from_16", bc.FROM_18 / "from_17"):
            if (d / name).exists():
                copies[str((d / name).relative_to(REPO))] = sha256_of(d / name)
    package = {
        str(p.relative_to(REPO)): sha256_of(p)
        for p in sorted((REPO / "Collocation").rglob("*.py"))
    }
    return {
        "script": str(SCRIPT.relative_to(REPO)),
        "script_sha256": sha256_of(SCRIPT),
        "git_head": head,
        "tree_dirty": dirty,
        "harness_copies_sha256": copies,
        "bp_common_sha256": sha256_of(HARNESS / "bp_common.py"),
        "collocation_sha256": package,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "mpmath": mp.__version__,
        "platform": platform.platform(),
    }


# ---------------------------------------------------------------------------------------------
# the harness's problem, through production's functions (its own arithmetic, line for line)
# ---------------------------------------------------------------------------------------------


class HarnessProblem:
    """
    ``ConstWModel`` through production's split of Q_z, as the harness forms each quantity:
    ``kc_solver.Interval`` (alpha_lead, q_rest, y_guess, the centre slope) and
    ``s03_K.KummerK.rates`` (alpha_lead, (ln alpha_lead)', 2 q_rest), ``hybrid.friction_t``.
    """

    def __init__(self, model, sector, k):
        self.model, self.sector, self.k = model, sector, k

    def alpha_lead(self, t):
        return exp(t) * sqrt(ep.leading(self.model, self.sector, self.k, expm1(t)))

    def dln_alpha_lead(self, t):
        f = self.model.functions
        z, s = expm1(t), exp(t)
        if self.sector == "T":
            return (
                1.0
                + s * f.d_wPerturbations_dz(z) / (2.0 * f.wPerturbations(z))
                - f.epsilon(z)
            )
        return 1.0 - f.epsilon(z)

    def q_rest(self, t):
        z, s = expm1(t), exp(t)
        return s * s * ep.correction(self.model, self.sector, self.k, z) - 0.25

    def y_guess(self, t):
        z = expm1(t)
        ca = ep.correction(self.model, self.sector, self.k, z) / ep.leading(
            self.model, self.sector, self.k, z
        )
        return 0.5 * log1p(ca) if ca > -0.75 else -log(2.0)

    def friction(self, t):
        return hy.friction_t(self.model, self.sector, t)


def cell(sector, label, w):
    model = ep.ConstWModel(w)
    k = ep.k_for(sector, w)
    return model, k, HarnessProblem(model, sector, k), si.ConstantW(sector, float(w))


def harness_operators(t_a, t_b, degree):
    """kc_solver.Interval's operators, as it forms them: Trefethen's cheb_D and its affine map."""
    XI, DXI, D2XI, W = kc.operators(degree)
    L = t_b - t_a
    t = t_a + (XI + 1.0) * L / 2.0
    D1 = DXI * (2.0 / L)
    D2 = D2XI * (2.0 / L) ** 2
    return t, D1, D2, W * (L / 2.0)


def hx(v):
    return float(v).hex()


# ---------------------------------------------------------------------------------------------
# 1. the stand-in check
# ---------------------------------------------------------------------------------------------


def standin_check():
    rows = []
    for sector in SECTORS:
        for label, w in W_CASES:
            model, k, hp, cw = cell(sector, label, w)
            ta, tb = si.kc_domain(cw)
            sol = kcol.solve_segments(
                cw, [(ta, tb, si.per_decade(cw)(ta, tb))], degree=24, tol=KC_TOL
            )
            nodes = [float(t) for iv in sol.intervals for t in iv.t]
            d = {
                m: 0.0
                for m in (
                    "alpha_lead",
                    "dln_alpha_lead",
                    "q_rest",
                    "y_guess",
                    "friction",
                )
            }
            for t in nodes:
                a_h, a_c = hp.alpha_lead(t), cw.alpha_lead(t)
                d["alpha_lead"] = max(d["alpha_lead"], abs(a_c / a_h - 1.0))
                for m in ("dln_alpha_lead", "q_rest", "y_guess", "friction"):
                    d[m] = max(d[m], abs(getattr(cw, m)(t) - getattr(hp, m)(t)))
            rows.append(
                {
                    "sector": sector,
                    "w": label,
                    "nodes": len(nodes),
                    "max_rel_alpha_lead": d["alpha_lead"],
                    "max_abs_dln_alpha_lead": d["dln_alpha_lead"],
                    "max_abs_q_rest": d["q_rest"],
                    "max_abs_y_guess": d["y_guess"],
                    "max_abs_friction": d["friction"],
                    "c0_minus_quarter": cw.c0 - 0.25,
                    "nu": cw.nu,
                    "nu_from_code_Qz": math.sqrt(
                        float(
                            ep.nu_from_code_Qz(sector, Fraction(w), Fraction(cw.eps))[1]
                        )
                    ),
                }
            )
    return rows


# ---------------------------------------------------------------------------------------------
# 2. K_c
# ---------------------------------------------------------------------------------------------


def kc_segments(cw, with_point):
    ta, tb = si.kc_domain(cw)
    pts = [0.5 * (ta + tb)] if with_point else []
    rule = si.per_decade(cw)
    return [(a, b, rule(a, b)) for a, b in kcol.segments_between(ta, tb, pts, STANDOFF)]


def interval_fields(iv, harness):
    two_phase = iv.two_phase if harness else iv.phase_crossed
    return [
        ("t", [hx(v) for v in iv.t]),
        ("y", [hx(v) for v in iv.y]),
        ("r1", [hx(v) for v in iv.r1]),
        ("alpha", [hx(v) for v in iv.alpha]),
        ("cond", hx(iv.cond)),
        ("trailing", hx(iv.trailing)),
        ("res", hx(iv.res)),
        ("newton_steps", iv.newton_steps),
        ("accepted", bool(iv.accepted)),
        ("failed", bool(iv.failed)),
        ("R0", hx(iv.R0)),
        ("R_span", hx(iv.R_span)),
        ("phase_crossed", hx(two_phase)),
        ("ta", hx(iv.ta if harness else iv.t_a)),
        ("tb", hx(iv.tb if harness else iv.t_b)),
        ("depth", iv.depth),
    ]


def compare_kc(hp, segs, degree, substituted):
    """The package (own or substituted operators) against the harness on the same segments."""
    h_ivs, h_att, _q, h_log = hy.solve_kc(
        hp.model, hp.sector, hp.k, [(a, b, n, True) for a, b, n in segs], KC_TOL, degree
    )
    h_sol = kc.Solution(h_ivs)
    h_strict = hy.strict_test(h_ivs, h_log)
    original = kcol.interval_operators
    if substituted:
        kcol.interval_operators = harness_operators
    try:
        p_sol = kcol.solve_segments(hp, segs, degree=degree, tol=KC_TOL, refuse=False)
    finally:
        kcol.interval_operators = original
    out = {
        "intervals_harness": len(h_ivs),
        "intervals_package": len(p_sol.intervals),
        "same_partition": [(iv.ta, iv.tb, iv.depth) for iv in h_ivs]
        == [(iv.t_a, iv.t_b, iv.depth) for iv in p_sol.intervals],
        "harness_failed": sum(1 for iv in h_ivs if iv.failed),
        "package_failed": len(p_sol.failed),
        "harness_strict_holds": h_strict["holds"],
        "package_strict_holds": p_sol.strict.holds,
    }
    ts = list(np.linspace(segs[0][0], segs[-1][1], si.KC_SAMPLES))
    ts += [float(t) for iv in h_ivs for t in iv.t]
    dy = dR = dp = 0.0
    same_states = 0
    for t in ts:
        t = float(t)
        _, yh, ph, Rh = h_sol.state(t, "lo")
        yp, pp, Rp = p_sol.state(t, "lo")
        dy, dp, dR = max(dy, abs(yp - yh)), max(dp, abs(pp - ph)), max(dR, abs(Rp - Rh))
        same_states += int((hx(yh), hx(ph), hx(Rh)) == (hx(yp), hx(pp), hx(Rp)))
    out.update(
        {
            "points": len(ts),
            "max_abs_dy": dy,
            "max_abs_dp": dp,
            "max_abs_dR": dR,
            "states_bit_identical": same_states,
        }
    )
    if out["same_partition"]:
        fields_total = fields_same = 0
        first_diff = None
        for ivh, ivp in zip(h_ivs, p_sol.intervals):
            for (name, vh), (_, vp) in zip(
                interval_fields(ivh, True), interval_fields(ivp, False)
            ):
                fields_total += 1
                if vh == vp:
                    fields_same += 1
                elif first_diff is None:
                    first_diff = (ivh.ta, name)
        att_h = [
            (
                hx(a["ta"]),
                hx(a["tb"]),
                a["depth"],
                hx(a["lead_span"]),
                hx(a["two_phase"]),
                a["accepted"],
                hx(a["cond"]),
            )
            for a in h_log
        ]
        att_p = [
            (
                hx(a.t_a),
                hx(a.t_b),
                a.depth,
                hx(a.lead_span),
                hx(a.phase_crossed),
                a.accepted,
                hx(a.cond),
            )
            for a in p_sol.attempts
        ]
        st_h = (
            h_strict["max_cond_accepted"],
            h_strict["halved_below_30"],
            h_strict["holds"],
        )
        st_p = (
            p_sol.strict.max_cond_accepted,
            p_sol.strict.halved_below_span,
            p_sol.strict.holds,
        )
        out.update(
            {
                "interval_fields_identical": fields_same,
                "interval_fields_total": fields_total,
                "first_differing_field": first_diff,
                "attempts_identical": att_h == att_p,
                "attempts": len(att_h),
                "strict_identical": st_h == st_p,
            }
        )
    if not substituted:
        offs = []
        for iv in h_ivs:
            ulp_b, ulp_a = math.ulp(iv.tb), math.ulp(iv.ta)
            offs.append(
                ((float(iv.t[0]) - iv.tb) / ulp_b, (float(iv.t[-1]) - iv.ta) / ulp_a)
            )
        out["harness_end_node_offsets_ulp"] = offs
        out["harness_intervals_with_an_end_off"] = sum(1 for a, b in offs if a or b)
        out["package_end_nodes_exact"] = all(
            iv.t[0] == iv.t_b and iv.t[-1] == iv.t_a for iv in p_sol.intervals
        )
    if substituted:
        out["bit_identical"] = bool(
            out["same_partition"]
            and out["states_bit_identical"] == out["points"]
            and out.get("interval_fields_identical") == out.get("interval_fields_total")
            and out.get("attempts_identical")
            and out.get("strict_identical")
        )
    return out


def kc_equivalence():
    rows = []
    for sector in SECTORS:
        for label, w in W_CASES:
            model, k, hp, cw = cell(sector, label, w)
            for with_point in (False, True):
                segs = kc_segments(cw, with_point)
                for degree in KC_DEGREES:
                    own = compare_kc(hp, segs, degree, substituted=False)
                    sub = compare_kc(hp, segs, degree, substituted=True)
                    rows.append(
                        {
                            "sector": sector,
                            "w": label,
                            "null_point": with_point,
                            "degree": degree,
                            "segments": segs,
                            "own": own,
                            "substituted": sub,
                        }
                    )
    return rows


def operator_differences():
    out = {}
    for n in KC_DEGREES:
        x_t, D_t = s04_Kc.cheb_D(n)
        x_p, D_p = cheb.lobatto_base(n + 1)
        out[str(n)] = {
            "max_abs_D_package_minus_trefethen": float(np.max(np.abs(D_p - D_t))),
            "max_abs_D": float(np.max(np.abs(D_t))),
            "max_abs_D2_package_minus_trefethen": float(
                np.max(np.abs(D_p @ D_p - D_t @ D_t))
            ),
            "max_abs_nodes_package_minus_cos": float(np.max(np.abs(x_p - x_t))),
            "cc_weights_bit_identical": bool(
                np.array_equal(kc.cc_weights(n), cheb.cc_weights_base(n + 1))
            ),
        }
    return out


# ---------------------------------------------------------------------------------------------
# 3. K
# ---------------------------------------------------------------------------------------------


def k_equivalence():
    rows = []
    for sector in SECTORS:
        for label, w in W_CASES:
            model, k, hp, cw = cell(sector, label, w)
            t0, t_top = si.k_domain(cw)
            y0, p0 = si.exact_state(cw, t0)
            for with_point in (False, True):
                bps = [0.5 * (t0 + t_top)] if with_point else []
                segs_h, _ = hy.k_segments(t0, t_top, bps, STANDOFF)
                stops = sorted({hy.stop_t(t, segs_h) for t in si.k_stops(cw)})
                for tol in K_TOLS:
                    H = hy.run_K(
                        model,
                        sector,
                        k,
                        t0,
                        y0,
                        p0,
                        0.0,
                        t_top,
                        bps,
                        STANDOFF,
                        tol,
                        stops=stops,
                        record_steps=False,
                        restart="continuous",
                    )
                    P = kivp.integrate_kummer(
                        hp,
                        t0,
                        (y0, p0, 0.0),
                        t_top,
                        points=bps,
                        standoff=STANDOFF,
                        tol=tol,
                        stops=stops,
                    )
                    keys_same = set(H["states"]) == set(P.states)
                    n_same = 0
                    dmax = [0.0, 0.0, 0.0]
                    for t, sh in H["states"].items():
                        sp = P.states.get(t)
                        if sp is None:
                            continue
                        n_same += int(tuple(map(hx, sh)) == tuple(map(hx, sp)))
                        for i in range(3):
                            dmax[i] = max(dmax[i], abs(sp[i] - sh[i]))
                    counters_h = (H["nsteps"], H["nfev"], H["njev"], H["nlu"])
                    counters_p = (P.nsteps, P.nfev, P.njev, P.nlu)
                    rows.append(
                        {
                            "sector": sector,
                            "w": label,
                            "null_point": with_point,
                            "tol": tol,
                            "status": (H["status"], P.status),
                            "states": len(H["states"]),
                            "keys_identical": keys_same,
                            "states_bit_identical": n_same,
                            "max_abs_diff_y_p_R": dmax,
                            "counters_harness": counters_h,
                            "counters_package": counters_p,
                            "counters_identical": counters_h == counters_p,
                            "harness_q_evals": H["q_evals"],
                            "package_problem_calls": P.problem_calls,
                            "bit_identical": keys_same
                            and n_same == len(H["states"])
                            and counters_h == counters_p,
                        }
                    )
    return rows


# ---------------------------------------------------------------------------------------------
# 4. accuracy and the reference's own error
# ---------------------------------------------------------------------------------------------


def reference_errors(ref, cw, ts):
    """scipy's y and R-difference against Reference.at_x at x(ts); and the 40-digit values."""
    xs = cw.x(np.asarray(ts, dtype=float))
    y_sp = si.exact_y(cw.nu, xs)
    rho_sp = si.exact_rho(cw.nu, xs)
    y_mp, rho_mp = [], []
    for x in xs:
        r = ref.at_x(float(x))
        with mp.workdps(ep.REF_DPS):
            y_mp.append(mp.log(r["alpha_x"]))
            rho_mp.append(r["rho"])
    with mp.workdps(ep.REF_DPS):
        ey = max(abs(float(mp.mpf(float(a)) - b)) for a, b in zip(y_sp, y_mp))
        eR = max(
            abs(
                float(
                    (mp.mpf(float(rho_sp[0])) - mp.mpf(float(r_sp)))
                    - (rho_mp[0] - r_mp)
                )
            )
            for r_sp, r_mp in zip(rho_sp, rho_mp)
        )
    return ey, eR, y_mp, rho_mp


def errors_vs_mp(ys, Rs, y_mp, rho_mp):
    with mp.workdps(ep.REF_DPS):
        ey = max(abs(float(mp.mpf(float(a)) - b)) for a, b in zip(ys, y_mp))
        eR = max(
            abs(float((mp.mpf(float(R)) - mp.mpf(float(Rs[0]))) - (rho_mp[0] - r)))
            for R, r in zip(Rs, rho_mp)
        )
    return ey, eR


def accuracy():
    rows = []
    for sector, w in si.CELLS:
        frac = Fraction(w).limit_denominator(100)
        ref = ep.Reference(sector, frac)
        cw = si.ConstantW(sector, w)
        # the stand-in's nu against the 40-digit reference's (built from the same doubles)
        ta, tb = si.kc_domain(cw)
        sol = kcol.solve_collocation(
            cw,
            ta,
            tb,
            points=[],
            standoff=STANDOFF,
            intervals=si.per_decade(cw),
            degree=si.REFERENCE_DEGREE,
            tol=si.REFERENCE_TOL,
        )
        ts = si.kc_sample_t(cw)
        st = [sol.state(float(t)) for t in ts]
        ys, Rs = [s[0] for s in st], [s[2] for s in st]
        ey, eR = si.errors(cw, ts, ys, Rs)
        ref_ey, ref_eR, y_mp, rho_mp = reference_errors(ref, cw, ts)
        mp_ey, mp_eR = errors_vs_mp(ys, Rs, y_mp, rho_mp)
        kc_row = {
            "solver": "K_c",
            "x_range": [si.KC_X_HI, si.KC_X_LO],
            "points": len(ts),
            "err_y_vs_scipy": ey,
            "err_R_vs_scipy": eR,
            "err_y_vs_reference": mp_ey,
            "err_R_vs_reference": mp_eR,
            "scipy_own_err_y": ref_ey,
            "scipy_own_err_R": ref_eR,
            "threshold_y": t_kc.KC_Y_THRESHOLD,
            "threshold_R": t_kc.KC_R_THRESHOLD,
            "threshold_over_scipy_err_y": t_kc.KC_Y_THRESHOLD / ref_ey,
            "threshold_over_scipy_err_R": t_kc.KC_R_THRESHOLD / ref_eR,
            "strict_holds": sol.strict.holds,
            "max_cond_accepted": sol.strict.max_cond_accepted,
            "intervals": len(sol.intervals),
        }
        t0, t_top = si.k_domain(cw)
        y0, p0 = si.exact_state(cw, t0)
        res = kivp.integrate_kummer(
            cw,
            t0,
            (y0, p0, 0.0),
            t_top,
            points=[],
            standoff=STANDOFF,
            tol=si.REFERENCE_TOL,
            stops=si.k_stops(cw),
        )
        kts = sorted(res.states)
        kys = [res.states[t][0] for t in kts]
        kRs = [res.states[t][2] for t in kts]
        key, keR = si.errors(cw, kts, kys, kRs)
        kref_ey, kref_eR, ky_mp, krho_mp = reference_errors(ref, cw, kts)
        kmp_ey, kmp_eR = errors_vs_mp(kys, kRs, ky_mp, krho_mp)
        # the start state's own error (it is scipy's exact state)
        with mp.workdps(ep.REF_DPS):
            start_err_y = abs(float(mp.mpf(y0) - ky_mp[0]))
        k_row = {
            "solver": "K",
            "x_range": [si.K_X_START, si.K_X_TOP],
            "points": len(kts),
            "err_y_vs_scipy": key,
            "err_R_vs_scipy": keR,
            "err_y_vs_reference": kmp_ey,
            "err_R_vs_reference": kmp_eR,
            "scipy_own_err_y": kref_ey,
            "scipy_own_err_R": kref_eR,
            "start_state_err_y": start_err_y,
            "threshold_y": t_k.K_Y_THRESHOLD,
            "threshold_R": t_k.K_R_THRESHOLD,
            "threshold_over_scipy_err_y": t_k.K_Y_THRESHOLD / kref_ey,
            "threshold_over_scipy_err_R": t_k.K_R_THRESHOLD / kref_eR,
            "nsteps": res.nsteps,
        }
        rows.append(
            {
                "sector": sector,
                "w": str(frac),
                "nu_standin": cw.nu,
                "nu_reference": float(ref.nu),
                "K_c": kc_row,
                "K": k_row,
            }
        )
    return rows


# ---------------------------------------------------------------------------------------------
# 5. the null point and the refusals, as the tests run them
# ---------------------------------------------------------------------------------------------


def null_point():
    rows = []
    for sector, w in si.CELLS:
        cw = si.ConstantW(sector, w)
        ta, tb = si.kc_domain(cw)
        u = 0.5 * (ta + tb)
        kw = dict(standoff=STANDOFF, intervals=si.per_decade(cw), degree=24, tol=1e-11)
        s0 = kcol.solve_collocation(cw, ta, tb, points=[], **kw)
        s1 = kcol.solve_collocation(cw, ta, tb, points=[u], **kw)

        def al(s, t, side="lo"):
            return cw.alpha_lead(t) * math.exp(s.y(t, side))

        ts = [float(t) for t in si.kc_sample_t(cw) if abs(t - u) > STANDOFF]
        ex = [
            cw.alpha_lead(t) * math.exp(float(si.exact_y(cw.nu, cw.x(t))))
            for t in (u - STANDOFF, u + STANDOFF)
        ]
        jump = al(s1, u + STANDOFF, "hi") / al(s1, u - STANDOFF, "lo") - 1.0
        kc_row = {
            "max_rel_d_alpha": max(abs(al(s1, t) / al(s0, t) - 1.0) for t in ts),
            "max_abs_dy": max(abs(s1.y(t) - s0.y(t)) for t in ts),
            "max_abs_dR": max(abs(s1.R(t) - s0.R(t)) for t in ts),
            "alpha_jump_across_gap": jump,
            "exact_alpha_change_across_gap": ex[1] / ex[0] - 1.0,
            "two_standoffs_times_m": 2.0 * STANDOFF * cw.m,
        }
        t0, t_top = si.k_domain(cw)
        uk = 0.5 * (t0 + t_top)
        y0, p0 = si.exact_state(cw, t0)
        stops = [t for t in si.k_stops(cw) if abs(t - uk) > STANDOFF]
        r0 = kivp.integrate_kummer(
            cw,
            t0,
            (y0, p0, 0.0),
            t_top,
            points=[],
            standoff=STANDOFF,
            tol=1e-11,
            stops=stops,
        )
        r1 = kivp.integrate_kummer(
            cw,
            t0,
            (y0, p0, 0.0),
            t_top,
            points=[uk],
            standoff=STANDOFF,
            tol=1e-11,
            stops=stops,
        )
        ((_, before, after),) = r1.restarts
        keys = stops + [t_top]
        k_row = {
            "alpha_jump_across_restart": cw.alpha_lead(uk + STANDOFF)
            * math.exp(after[0])
            / (cw.alpha_lead(uk - STANDOFF) * math.exp(before[0]))
            - 1.0,
            "max_abs_dy": max(abs(r1.states[t][0] - r0.states[t][0]) for t in keys),
            "max_abs_dR": max(abs(r1.states[t][2] - r0.states[t][2]) for t in keys),
        }
        rows.append({"sector": sector, "w": w, "K_c": kc_row, "K": k_row})
    return rows


def refusals():
    out = {}
    cw = si.ConstantW("T", 2.0 / 9.0)
    cases = {
        "K_c max depth (x = 12 .. 5, degree 24)": lambda **kw: kcol.solve_segments(
            cw, [(cw.t_of_x(12.0), cw.t_of_x(5.0), 1)], degree=24, tol=1e-11, **kw
        ),
        "K_c stricter test (x = 34 .. e^2, degree 32)": lambda **kw: kcol.solve_segments(
            cw,
            [(cw.t_of_x(34.0), cw.t_of_x(math.exp(2.0)), 1)],
            degree=32,
            tol=1e-11,
            **kw,
        ),
        "K step cap (25)": lambda **kw: kivp.integrate_kummer(
            cw,
            si.k_domain(cw)[0],
            (*si.exact_state(cw, si.k_domain(cw)[0]), 0.0),
            si.k_domain(cw)[1],
            points=[],
            standoff=STANDOFF,
            tol=1e-11,
            step_cap=25,
            **kw,
        ),
    }
    for name, fn in cases.items():
        try:
            fn()
            raised = None
        except KummerSolveError as e:
            raised = {"reason": e.reason, "message": str(e)}
        res = fn(refuse=False)
        diag = (
            {"failed": len(res.failed), "strict": res.strict.__dict__}
            if hasattr(res, "strict")
            else {"status": res.status, "reason": res.reason, "nsteps": res.nsteps}
        )
        out[name] = {"raised": raised, "refuse_false": diag}
    return out


# ---------------------------------------------------------------------------------------------


def jsonable(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def main():
    t_start = time.perf_counter()
    prov = provenance()
    copies_before = dict(prov["harness_copies_sha256"])
    lines = []
    body = {"provenance": prov}

    sc = standin_check()
    body["standin_check"] = sc
    lines.append(
        "1. The stand-in check: ConstantW (closed forms) against ConstWModel through production"
    )
    for r in sc:
        lines.append(
            f"  {r['sector']} w={r['w']:>3s}: {r['nodes']} nodes; alpha_lead rel {r['max_rel_alpha_lead']:.2e}, "
            f"dln_alpha_lead {r['max_abs_dln_alpha_lead']:.2e}, q_rest {r['max_abs_q_rest']:.2e}, "
            f"y_guess {r['max_abs_y_guess']:.2e}, friction {r['max_abs_friction']:.2e}; "
            f"nu {r['nu']!r} vs nu_from_code_Qz {r['nu_from_code_Qz']!r}"
        )
    print("\n".join(lines), flush=True)

    ops = operator_differences()
    body["operators"] = ops
    lines.append("2. K_c against kc_solver.solve_segments (tolerance 1e-11)")
    for n, o in ops.items():
        lines.append(
            f"  degree {n}: max|D_package - D_Trefethen| {o['max_abs_D_package_minus_trefethen']:.3e} "
            f"(max|D| {o['max_abs_D']:.4g}); max|D^2 diff| {o['max_abs_D2_package_minus_trefethen']:.3e}; "
            f"max|nodes - cos| {o['max_abs_nodes_package_minus_cos']:.2e}; CC weights bit-identical "
            f"{o['cc_weights_bit_identical']}"
        )
    kcr = kc_equivalence()
    body["kc"] = kcr
    for r in kcr:
        o, s = r["own"], r["substituted"]
        lines.append(
            f"  {r['sector']} w={r['w']:>3s} deg {r['degree']} point {str(r['null_point']):5s}: own operators "
            f"|dy| {o['max_abs_dy']:.2e} |dp| {o['max_abs_dp']:.2e} |dR| {o['max_abs_dR']:.2e} rad, partition same "
            f"{o['same_partition']}, harness intervals with an end node off {o['harness_intervals_with_an_end_off']} of "
            f"{o['intervals_harness']} | substituted: bit-identical {s['bit_identical']} "
            f"({s['states_bit_identical']}/{s['points']} states, {s.get('interval_fields_identical')}/"
            f"{s.get('interval_fields_total')} interval fields, attempts {s.get('attempts_identical')}, strict "
            f"{s.get('strict_identical')})"
        )
    own_dy = max(r["own"]["max_abs_dy"] for r in kcr)
    own_dR = max(r["own"]["max_abs_dR"] for r in kcr)
    n_sub = sum(1 for r in kcr if r["substituted"]["bit_identical"])
    off = [
        (sum(r["own"]["harness_intervals_with_an_end_off"] for r in kcr)),
        sum(r["own"]["intervals_harness"] for r in kcr),
    ]
    lines.append(
        f"  K_c summary: largest |dy| {own_dy:.3e}, largest |dR| {own_dR:.3e} rad (own operators, {len(kcr)} runs); "
        f"substituted runs bit-identical {n_sub} of {len(kcr)}; harness intervals with an end node off "
        f"{off[0]} of {off[1]}"
    )
    print("\n".join(lines[-3:]), flush=True)

    kr = k_equivalence()
    body["k"] = kr
    lines.append('3. K against hybrid.run_K(restart="continuous")')
    for r in kr:
        lines.append(
            f"  {r['sector']} w={r['w']:>3s} tol {r['tol']:.0e} point {str(r['null_point']):5s}: "
            f"{r['states_bit_identical']}/{r['states']} states bit-identical, keys {r['keys_identical']}, counters "
            f"{r['counters_identical']} {r['counters_package']}; max diff {['%.1e' % v for v in r['max_abs_diff_y_p_R']]}; "
            f"status {r['status']}"
        )
    nk = sum(1 for r in kr if r["bit_identical"])
    ns = sum(r["states_bit_identical"] for r in kr)
    nt = sum(r["states"] for r in kr)
    lines.append(
        f"  K summary: runs bit-identical {nk} of {len(kr)}; states {ns} of {nt}"
    )
    print("\n".join(lines[-1:]), flush=True)

    acc = accuracy()
    body["accuracy"] = acc
    lines.append(
        "4. Accuracy at the reference setting (degree 24, tolerances 1e-11), and the reference's own error"
    )
    for r in acc:
        for key in ("K_c", "K"):
            a = r[key]
            lines.append(
                f"  {key:3s} {r['sector']} w={r['w']:>3s} x {a['x_range'][0]:.4g}..{a['x_range'][1]:.4g} "
                f"({a['points']} points): y err vs scipy {a['err_y_vs_scipy']:.3e} (vs 40-digit {a['err_y_vs_reference']:.3e}; "
                f"scipy's own {a['scipy_own_err_y']:.2e}; threshold {a['threshold_y']:.0e}, {a['threshold_over_scipy_err_y']:.0f}x "
                f"scipy's) | R err vs scipy {a['err_R_vs_scipy']:.3e} rad (vs 40-digit {a['err_R_vs_reference']:.3e}; scipy's own "
                f"{a['scipy_own_err_R']:.2e}; threshold {a['threshold_R']:.0e}, {a['threshold_over_scipy_err_R']:.0f}x)"
            )
    print("\n".join(lines[-8:]), flush=True)

    npt = null_point()
    body["null_point"] = npt
    lines.append("5. The null point (Q6), as the tests run it")
    for r in npt:
        c, k = r["K_c"], r["K"]
        lines.append(
            f"  {r['sector']} w={r['w']:.4f}: K_c with-without alpha {c['max_rel_d_alpha']:.2e} y {c['max_abs_dy']:.2e} "
            f"R {c['max_abs_dR']:.2e}; jump across the gap {c['alpha_jump_across_gap']:+.4e} (exact "
            f"{c['exact_alpha_change_across_gap']:+.4e}, 2 standoffs x m {c['two_standoffs_times_m']:.4e}) | K jump across "
            f"the restart {k['alpha_jump_across_restart']:+.1e}; with-without y {k['max_abs_dy']:.2e} R {k['max_abs_dR']:.2e}"
        )
    rf = refusals()
    body["refusals"] = rf
    lines.append("6. The refusals (Q7)")
    for name, r in rf.items():
        lines.append(
            f"  {name}: raised {r['raised']['reason'] if r['raised'] else None!r}: {r['raised']['message'] if r['raised'] else ''} "
            f"| refuse=False: {r['refuse_false']}"
        )

    copies_after = provenance()["harness_copies_sha256"]
    body["harness_copies_unchanged"] = copies_after == copies_before
    wall = time.perf_counter() - t_start
    body["wall_seconds"] = wall
    lines.append(
        f"harness copies unchanged: {copies_after == copies_before}; wall time {wall:.1f} s"
    )
    print("\n".join(lines[-5:]), flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "harness_equivalence.json").write_text(
        json.dumps(body, indent=1, default=jsonable) + "\n"
    )
    head = [
        "# harness_equivalence.txt",
        f"# script {prov['script']} sha256 {prov['script_sha256']}",
        f"# git HEAD {prov['git_head']} (tree dirty: {prov['tree_dirty']})",
    ]
    head += [f"# copy {n} sha256 {s}" for n, s in prov["harness_copies_sha256"].items()]
    head += [f"# package {n} sha256 {s}" for n, s in prov["collocation_sha256"].items()]
    head.append(
        f"# python {prov['python']} numpy {prov['numpy']} scipy {prov['scipy']} mpmath {prov['mpmath']}"
    )
    (OUT / "harness_equivalence.txt").write_text("\n".join(head + [""] + lines) + "\n")


if __name__ == "__main__":
    main()
