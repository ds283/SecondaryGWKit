"""
`handover` prompt 22, the hand-over's §4.2: the size of the cubic-spline error in the amplitude M.

``TkSourceFunctions`` splines M itself in u = log(1+z), per piece (design §1.3, prompt §2.4, as
``consumer_d`` does). M goes like e^{p u} and a cubic spline of e^{p u} is wrong by about
h^4 p^4/384 relative at mid-interval: the same class of error as the d ln M/dz spline error that
stopped Q5. Nothing here changes M's spline: the user decided only option (b).

At every log-midpoint of the stored samples of each piece's WKB samples, the consumer's ``M``
against the representation's own M there, ``B_j sqrt(H_a/H) omega^-1/2 e^{F(z_a, z)}`` with omega
read from the exact phase at that z (the producer's formula, which reproduces every stored M bit
for bit at the samples: checked below). Beside it, not production: a cubic spline of ln M on
the same samples, exponentiated. The error of M is an error of T per unit envelope.

- the constant-w stand-ins at w = 1/3, 2/9, 1/5, 1/9 (``test_tk_wkb_phase.const_case``), from x = 20
  down, and from the switch node down (the spline's top end interval);
- QCD at k index 47 (2.1637e8/Mpc) and LambdaCDM at the same k, built as Q1-Q3 build them.

    PYTHONPATH=. ./venv/bin/python docs/handover/t-exact-phase/scripts/m_spline_error.py

writes ``out/m_spline_error.{json,txt}``. No Ray, no store, no lock.
"""

import sys
from fractions import Fraction
from math import exp, log, log1p
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from scipy.interpolate import make_interp_spline  # noqa: E402

import te_common as te  # noqa: E402
import te_prod as tp  # noqa: E402
from ComputeTargets.exact_phase import cached_exact_phase  # noqa: E402
from ComputeTargets.tests import test_tk_wkb_phase as ttw  # noqa: E402
from ComputeTargets.tests import tk_exact_phase_standin as ts  # noqa: E402

SCRIPT = Path(__file__).resolve()
WS = (Fraction(1, 3), Fraction(2, 9), Fraction(1, 5), Fraction(1, 9))


def measure(model, obj, fns, phase, z_floor_top):
    """Worst |M_consumer/M_rep - 1| and |exp(lnM spline)/M_rep - 1| at the log-midpoints, per
    piece, of the samples at or below ``z_floor_top``; and the producer check at the samples.
    """
    f = model.functions
    pieces = {p.index: ttw.piece_builder(p) for p in obj.pieces}
    check = 0.0
    for v in obj.values:
        r = phase.read(v.z.z)
        M = pieces[v.piece_index].amplitude(model, v.z.z, r.omega, f.Hubble(v.z.z))
        check = max(check, abs(M / v.M - 1.0))
    worst_M = worst_ln = 0.0
    where_M = None
    n = 0
    all_M, inner_M, inner_ln = [], [], []
    for j, pb in pieces.items():
        vs = sorted(
            (v for v in obj.values if v.piece_index == j and v.z.z <= z_floor_top),
            key=lambda v: v.z.z,
        )
        if len(vs) < 4:
            continue
        us = [log1p(v.z.z) for v in vs]
        ln_spline = make_interp_spline(us, [log(v.M) for v in vs], k=3)
        last = len(vs) - 2
        for i, (a, b) in enumerate(zip(vs, vs[1:])):
            z = ts.log_mid(a.z.z, b.z.z)
            r = phase.read(z)
            M_rep = pb.amplitude(model, z, r.omega, f.Hubble(z))
            e_M = abs(fns.M(z) / M_rep - 1.0)
            e_ln = abs(exp(float(ln_spline(log1p(z)))) / M_rep - 1.0)
            n += 1
            all_M.append(e_M)
            if 0 < i < last:
                # away from each piece's end intervals (the not-a-knot spline's end error)
                inner_M.append(e_M)
                inner_ln.append(e_ln)
            if e_M > worst_M:
                worst_M, where_M = e_M, z
            worst_ln = max(worst_ln, e_ln)
    return {
        "points": n,
        "M_spline": worst_M,
        "M_spline_z": where_M,
        "lnM_spline": worst_ln,
        "M_spline_median": float(np.median(all_M)),
        "M_spline_inner": max(inner_M),
        "lnM_spline_inner": max(inner_ln),
        "producer_check": check,
    }


def main():
    prov = te.provenance(SCRIPT)
    rows = []
    lines = [
        "M's cubic-spline error at the log-midpoints of the stored samples, relative to the "
        "representation's own M (= the error of T per unit envelope); beside it a cubic spline "
        "of ln M, exponentiated (not production)",
        "",
    ]
    for w in WS:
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
        h = log(10.0) / 100.0
        p_eff = m.m * (
            1.5 + (1.0 - 3.0 * float(w)) / (1.0 + 3.0 * float(w)) + 0.5
        )  # M ~ x^-(nu+1/2), x ~ e^{-m u}
        pred = h**4 * p_eff**4 / 384.0
        for label, top in (
            ("x >= 20", m.z_of_x(20.0)),
            ("from the switch node", fns.crossover_z),
        ):
            r = measure(m, case.obj, fns, phase, top)
            r |= {"case": f"w = {w}", "range": label, "predicted_h4p4_384": pred}
            rows.append(r)
            lines.append(
                f"w = {str(w):>4s} {label:<21s} {r['points']:4d} midpoints: M spline "
                f"{r['M_spline']:.3e}, without the end intervals {r['M_spline_inner']:.3e}, "
                f"median {r['M_spline_median']:.3e} (predicted h^4 p^4/384 = {pred:.3e}, "
                f"p = {p_eff:.4f}); ln M spline {r['lnM_spline']:.3e}, without the end "
                f"intervals {r['lnM_spline_inner']:.3e}; producer formula against the stored M "
                f"{r['producer_check']:.1e}"
            )
    for model in te.MODELS:
        M = te.p2.model_bundle(model)
        k_inv = te.p2.K_INV_MPC[47]
        S = te.k_setup_T(M, k_inv)
        kw, kx = te.p2.exit_times(M["cosmo"], M["units"], k_inv)[:2]
        today = S["num"]["T"]["prod"]
        obj, _ = tp.tk_object(M, kx, today, "new")
        fns, _ = tp.tk_functions(M, kw, kx, today, obj)
        phase, _ = cached_exact_phase(M["model"], kx, "Tk", M["model"].z_sample)
        r = measure(M["model"], obj, fns, phase, fns.crossover_z)
        r |= {"case": f"{model} k index 47", "range": "from the switch node"}
        rows.append(r)
        lines.append(
            f"{model} k={k_inv:.4e} (index 47), {len(obj.pieces)} pieces, {r['points']} "
            f"midpoints: M spline {r['M_spline']:.3e} at z={r['M_spline_z']:.4e}, without the "
            f"end intervals {r['M_spline_inner']:.3e}, median {r['M_spline_median']:.3e}; ln M "
            f"spline {r['lnM_spline']:.3e}, without the end intervals "
            f"{r['lnM_spline_inner']:.3e}; producer formula against the stored M "
            f"{r['producer_check']:.1e}"
        )
    te.write_outputs("m_spline_error", prov, {"rows": rows}, lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
