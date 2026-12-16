"""
`handover` prompt 23 §2.8, Q12 on the constant-w stand-ins (``state/rules.md`` §7 (a)): the error of
each sector's amplitude spline at the log-midpoints of its samples, relative to the
representation's own amplitude there, beside h^4 p^4/384 (h the local step in u = log(1+z), p the
local d ln A/du from consecutive samples), at w = 1/3, 2/9, 1/5, 1/9.

- **T** (``TkSourceFunctions.M``, in z): prompt 22's ``m_spline_error.measure``, unchanged and
  imported read-only, on prompt 22's stand-in (``test_tk_wkb_phase.const_case`` and ``consumer``),
  "from the switch node" down: production's ``M`` against ``B_j sqrt(H_a/H) omega^-1/2 e^F`` with
  omega read from the exact phase at the midpoint, per piece, and beside it a cubic spline of ln M,
  exponentiated. This script adds, on the same midpoints, a cubic spline of M itself (the
  quantity production splined before this prompt), so that both arms report both splines.
- **G** (the consumer's amplitude in z_s): prompt 21's ``ConstWModel`` in the G sector, z_R the
  grid's lowest node (x = 1000), the sources the grid nodes with max(8, x(z_e2)) <= x < 1000 (as
  ``q5_controls.py``: the adapter's domain stops at z_e2). The representation's amplitude at a
  source, read at z_R, is the matching formula's for (G, G') = (0, 1),
  A(z_s) = B(z_s) sqrt(H(z_s)/H(z_R)) omega(z_R)^-1/2 with B(z_s) = omega(z_s)^-1/2, omega the
  exact frequency read from the adapter (``cached_exact_phase``, sector ``Gk``). Production's
  spline is
  - **before** (the dispatch SHA): a cubic spline in log(1+z_s) of A itself
    (``make_interp_spline``, as ``GkSourcePolicyData._create_functions`` built ``sin_amplitude``
    there); beside it, a cubic spline of ln A, exponentiated;
  - **after**: production's ``GkSourcePolicyData.sin_amplitude``, built from stored pure-WKB
    ``GkWKBIntegration`` objects at the sources, sampled at z_R (``gk_exact_phase_standin.run_G``
    and ``g_functions``, as ``q5_controls.py``); beside it, a cubic spline of A itself. The
    formula is checked against every stored amplitude at z_R.

Each spline is scored at the log-midpoint of every pair of consecutive samples: the worst, the
worst without the end intervals (each end's not-a-knot interval), and the median.

    PYTHONPATH=. ./venv/bin/python docs/handover/g-exact-phase/scripts/q12_constw.py --label before

writes ``out/q12_constw_{label}.{json,txt}``. The "before" arm runs at the dispatch checkout with
this script; it needs nothing of prompt 23. No Ray, no store, no lock.
"""

import argparse
import sys
import time
from fractions import Fraction
from math import exp, log, log1p, sqrt
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ge_common as ge  # noqa: E402

import numpy as np  # noqa: E402
from scipy.interpolate import make_interp_spline  # noqa: E402

import m_spline_error as mse  # noqa: E402  (prompt 22's; measure only)
from ComputeTargets.exact_phase import (  # noqa: E402
    cached_exact_phase,
    clear_exact_phase_cache,
)
from ComputeTargets.tests import exact_phase_standin as es  # noqa: E402
from config.defaults import DEFAULT_FLOAT_PRECISION  # noqa: E402
from ComputeTargets.tests import test_tk_wkb_phase as ttw  # noqa: E402
from ComputeTargets.tests import tk_exact_phase_standin as ts  # noqa: E402

SCRIPT = Path(__file__).resolve()
WS = (Fraction(1, 3), Fraction(2, 9), Fraction(1, 5), Fraction(1, 9))
X_LO_RULES = 8.0
X_R = 1000.0


def _score(us, errs, preds):
    """Worst, worst without the two end intervals, median; and h^4 p^4/384 at the worst and its
    largest over the intervals."""
    errs = np.asarray(errs)
    i = int(np.argmax(errs))
    return {
        "points": len(errs),
        "worst": float(errs[i]),
        "worst_x_mid": us[i],
        "inner": float(np.max(errs[1:-1])),
        "median": float(np.median(errs)),
        "pred_at_worst": float(preds[i]),
        "pred_max": float(np.max(preds)),
        "pred_inner_max": float(np.max(preds[1:-1])),
    }


# ---------------------------------------------------------------------------------------------
# T
# ---------------------------------------------------------------------------------------------


def t_row(w):
    clear_exact_phase_cache()
    case = ttw.const_case(float(w))
    m = case.model
    fns = ttw.consumer(
        case,
        lambda z: (
            ttw.compute_analytic_T(m.k, float(w), m.tau_exact(z)),
            ttw.compute_analytic_Tprime(m.k, float(w), m.tau_exact(z), m.Hubble(z)),
        ),
    )
    phase = ttw.exact_phase_of(case)
    top = fns.crossover_z
    r = mse.measure(m, case.obj, fns, phase, top)
    # beside: M's own cubic spline on the same samples and midpoints, and h^4 p^4/384 per interval
    f = m.functions
    own, preds, xs_mid = [], [], []
    for p in case.obj.pieces:
        pb = ttw.piece_builder(p)
        vs = sorted(
            (v for v in case.obj.values if v.piece_index == p.index and v.z.z <= top),
            key=lambda v: v.z.z,
        )
        if len(vs) < 4:
            continue
        us = [log1p(v.z.z) for v in vs]
        sp = make_interp_spline(us, [v.M for v in vs], k=3)
        for a, b in zip(vs, vs[1:]):
            z = ts.log_mid(a.z.z, b.z.z)
            rd = phase.read(z)
            M_rep = pb.amplitude(m, z, rd.omega, f.Hubble(z))
            own.append(abs(float(sp(log1p(z))) / M_rep - 1.0))
            h = log1p(b.z.z) - log1p(a.z.z)
            pp = (log(b.M) - log(a.M)) / h
            preds.append(h**4 * pp**4 / 384.0)
            xs_mid.append(ts.x_of(m, z))
    sc = _score(xs_mid, own, preds)
    return {
        "w": str(w),
        "range": "from the switch node",
        "production": {
            k: r[k] for k in ("M_spline", "M_spline_inner", "M_spline_median")
        },
        "lnM_spline": {"worst": r["lnM_spline"], "inner": r["lnM_spline_inner"]},
        "M_own_spline": sc,
        "points": r["points"],
        "producer_check": r["producer_check"],
    }


# ---------------------------------------------------------------------------------------------
# G
# ---------------------------------------------------------------------------------------------


def g_row(w, label):
    clear_exact_phase_cache()
    m = es.ConstWModel("G", float(w))
    m.z_sample = m.z_nodes
    kx = ts.Exit(m)
    x_of = lambda z: m.k * m.functions.tau(z)  # noqa: E731
    x_e2 = exp(2.0) / m.m
    x_lo = max(X_LO_RULES, x_e2)
    nodes = [float(z) for z in m.z_nodes]
    z_R = min(nodes)
    # main.py's truncation of the samples at z_e3 (GkWKBIntegration refuses a sample above it)
    z_e3 = kx.z_exit_subh_e3 - DEFAULT_FLOAT_PRECISION
    sources = sorted(
        z for z in nodes if z > z_R and x_lo <= x_of(z) < X_R * (1 - 1e-12)
    )
    phase, _ = cached_exact_phase(m, kx, "Gk", m.z_sample)
    om_R = phase.read(z_R).omega
    H_R = m.Hubble(z_R)

    def A_of(z_s):
        return phase.read(z_s).omega ** -0.5 * sqrt(m.Hubble(z_s) / H_R) / sqrt(om_R)

    us = [log1p(z) for z in sources]
    A = [A_of(z) for z in sources]
    own_A = make_interp_spline(us, A, k=3)
    own_lnA = make_interp_spline(us, [log(a) for a in A], k=3)
    check = None
    if label == "after":
        from ComputeTargets.tests import gk_exact_phase_standin as gs

        objs = [
            gs.run_G(m, z_s, [z for z in nodes if z_R <= z < min(z_s, z_e3)])[0]
            for z_s in sources
        ]
        fns, _ = gs.g_functions(m, objs, z_R)
        check = max(
            abs(
                next(v for v in o.values if v.z.z == z_R).amplitude / A_of(o.z_source.z)
                - 1
            )
            for o in objs
        )

        def production(z):
            return fns.sin_amplitude(z)

        beside_name = "A's own spline"

        def beside(z):
            return float(own_A(log1p(z)))

    else:

        def production(z):
            return float(own_A(log1p(z)))

        beside_name = "ln A spline"

        def beside(z):
            return exp(float(own_lnA(log1p(z))))

    e_p, e_b, preds, xs_mid = [], [], [], []
    for a, b, Aa, Ab in zip(sources, sources[1:], A, A[1:]):
        z = ts.log_mid(a, b)
        ex = A_of(z)
        e_p.append(abs(production(z) / ex - 1.0))
        e_b.append(abs(beside(z) / ex - 1.0))
        h = log1p(b) - log1p(a)
        pp = (log(Ab) - log(Aa)) / h
        preds.append(h**4 * pp**4 / 384.0)
        xs_mid.append(x_of(z))
    return {
        "w": str(w),
        "x_e2": x_e2,
        "x_lo_used": x_lo,
        "sources": len(sources),
        "x_source_range": [x_of(sources[-1]), x_of(sources[0])],
        "production_is": (
            "GkSourcePolicyData.sin_amplitude (ln A spline)"
            if label == "after"
            else "cubic spline of A (as GkSourcePolicyData at the dispatch SHA)"
        ),
        "production": _score(xs_mid, e_p, preds),
        "beside_is": beside_name,
        "beside": _score(xs_mid, e_b, preds),
        "producer_check": check,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", choices=("before", "after"), required=True)
    args = ap.parse_args()
    t0 = time.perf_counter()
    prov = ge.provenance(SCRIPT)
    prov["p22_m_spline_error_sha256"] = ge.sha256_of(
        ge.P22_SCRIPTS / "m_spline_error.py"
    )
    prov["standin_sha256"] = {
        p: ge.sha256_of(ge.REPO / p)
        for p in (
            "ComputeTargets/tests/gk_exact_phase_standin.py",
            "ComputeTargets/tests/tk_exact_phase_standin.py",
            "ComputeTargets/tests/exact_phase_standin.py",
            "ComputeTargets/tests/test_tk_wkb_phase.py",
        )
        if (ge.REPO / p).exists()
    }
    T_rows = [t_row(w) for w in WS]
    G_rows = [g_row(w, args.label) for w in WS]
    lines = [
        f"Q12 on the constant-w stand-ins ({args.label}): the amplitude spline's relative error at "
        "the log-midpoints of its samples, against the representation's own amplitude "
        "(rules.md §7 (a)); 'inner' leaves out each end interval",
        "",
        "T: TkSourceFunctions.M in z, from the switch node down (prompt 22's m_spline_error "
        "measure); production, a cubic spline of ln M and one of M on the same samples",
    ]
    for r in T_rows:
        p, s = r["production"], r["M_own_spline"]
        lines.append(
            f"  w = {r['w']:>4s} {r['points']:4d} midpoints: production M {p['M_spline']:.3e} "
            f"(inner {p['M_spline_inner']:.3e}, median {p['M_spline_median']:.3e}); ln M spline "
            f"{r['lnM_spline']['worst']:.3e} (inner {r['lnM_spline']['inner']:.3e}); M's own "
            f"spline {s['worst']:.3e} (inner {s['inner']:.3e}); h^4 p^4/384 {s['pred_at_worst']:.3e} "
            f"at M's own worst, max {s['pred_max']:.3e}; producer formula against stored M "
            f"{r['producer_check']:.1e}"
        )
    lines += [
        "",
        "G: the consumer's amplitude in z_s at z_R (x = 1000), sources max(8, x(z_e2)) <= x < 1000",
    ]
    for r in G_rows:
        p, b = r["production"], r["beside"]
        chk = (
            ""
            if r["producer_check"] is None
            else (f"; formula against stored A at z_R {r['producer_check']:.1e}")
        )
        lines.append(
            f"  w = {r['w']:>4s} {r['sources']} sources x in [{r['x_source_range'][0]:.2f}, "
            f"{r['x_source_range'][1]:.2f}], {p['points']} midpoints: production "
            f"({r['production_is']}) {p['worst']:.3e} at x = {p['worst_x_mid']:.2f} (inner "
            f"{p['inner']:.3e}, median {p['median']:.3e}); {r['beside_is']} {b['worst']:.3e} "
            f"(inner {b['inner']:.3e}, median {b['median']:.3e}); h^4 p^4/384 at production's worst "
            f"{p['pred_at_worst']:.3e}, max {p['pred_max']:.3e}, inner max "
            f"{p['pred_inner_max']:.3e}{chk}"
        )
    lines.append("")
    lines.append(f"wall time {time.perf_counter() - t0:.1f} s")
    ge.write_outputs(
        f"q12_constw_{args.label}",
        prov,
        {"label": args.label, "T": T_rows, "G": G_rows},
        lines,
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
