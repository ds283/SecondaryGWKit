"""
handover prompt 29, Q3: does G's exact phase solve with its top at 1, 0 and -1? One cell, (model, k).

The successor for G of 28a's `solve_top` and `below_e2_change`: at each top (2 as the baseline), the
solve; K tight (K_TOL 1e-13) and so K's own error; K's accepted steps and the 2 theta admixture by prompt
28's window rule; both against depth, every 0.25 from the top to 5; and, against top 2, the values at every grid
node from z_e2 to z_e6. G's leading primitive is tau, where 28's `admixture_at` reads the model's
cs_tau: it is given a view of the model whose cs_tau is tau, so that its rule is unchanged.
Also: whether main.py's round trip of each candidate z_eN lies at or below the top it would be read
from, and (1+z)^2 omega_eff^2 there.

    python -B g29_q3.py --model LambdaCDM|QCD --k K_INV --out PATH
"""

import argparse
import time
import traceback
from math import expm1, log1p
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import g29_common as G
from g29_common import C, P, xp

from Collocation.kummer_ivp import KummerSolveError

DEPTHS = [-1.0 + 0.25 * i for i in range(25)]  # -1 ... 5
CANDIDATES = [-1.0, -0.5] + [0.25 * i for i in range(15)]


def tau_view(model):
    return SimpleNamespace(functions=SimpleNamespace(cs_tau=model.functions.tau))


def solve_top(M, kxs, top, k, z_e):
    model = M["model"]
    rec = {"top": top, "z_top": kxs.depth(top)}
    with C.top_efolds(top):
        t0 = time.perf_counter()
        try:
            phase, _ = xp.cached_exact_phase(model, kxs, "Gk", model.z_sample)
        except Exception as exc:  # noqa: BLE001
            rec.update(
                status=type(exc).__name__,
                reason=getattr(exc, "reason", None),
                error=str(exc),
                notes=list(getattr(exc, "__notes__", [])),
                traceback=traceback.format_exc(),
                wall=time.perf_counter() - t0,
            )
            return rec, None
        rec["wall"] = time.perf_counter() - t0
        try:
            with mock.patch.object(xp, "K_TOL", P.K_TOL_TIGHT):
                phase_t = xp.build_exact_phase(model, kxs, "Gk", model.z_sample)
            rec["K_tight"] = "ok"
        except KummerSolveError as exc:
            phase_t = None
            rec["K_tight"] = f"{exc.reason}: {exc}"
        steps, equal, nsteps = P.k_steps(phase)
    t_e6 = log1p(z_e[6])
    d = phase.diagnostics
    rec.update(
        status="ok",
        passed=bool(phase.passed),
        settings=dict(phase.settings),
        K_steps=int(d["K_steps"]),
        K_rerun_equal=equal,
        kc_intervals=int(d["kc_intervals"]),
        junction_z=expm1(phase.junction.t_j),
        junction_moved=bool(phase.junction.moved),
        points_in_K_band=[expm1(u) for u in phase.points if phase.junction.t_j < u < phase.t_top],
    )
    rows = []
    view = tau_view(model)
    for N in DEPTHS:
        if N < top:
            continue
        z = kxs.depth(N)
        t = min(log1p(z), phase.t_top)
        a = P.admixture_at(view, k, phase, steps, t)
        r = P.phase_reading(phase, t)
        row = dict(N=N, z=z, admixture=a.get("admixture"), cycles=a.get("cycles"),
                   points=a.get("points"), reason=a.get("reason"),
                   stretch=(a.get("stretch") or {}).get("admixture"), **r)
        if "error" not in r:
            row["alpha_over_leading"] = r["alpha"] / ((1 + z) * k / model.functions.Hubble(z))
        if phase_t is not None:
            row["K_error"] = P.k_error(phase, phase_t, t, t_e6)
        rows.append(row)
    rec["against_depth"] = rows
    return rec, phase


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=G.MODELS, required=True)
    ap.add_argument("--k", type=float, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from ComputeTargets.WKB_Gk import Gk_omegaEff_sq

    t0 = time.perf_counter()
    M = G.bundle(a.model)
    kw, kx, kxs = G.exits(M, a.k)
    k = kw.k
    z_e = {n: getattr(kx, f"z_exit_subh_e{n}") for n in range(1, 7)}
    grid = [z.z for z in M["src"]]
    tops, phases = {}, {}
    for top in G.TOPS:
        tops[str(top)], ph = solve_top(M, kxs, top, k, z_e)
        if ph is not None:
            phases[top] = ph
    for top in phases:
        if top != 2 and 2 in phases:
            tops[str(top)]["below_e2_vs_top2"] = G.A.below_e2_change(phases[2], phases[top], grid, z_e)
    cand = []
    for N in CANDIDATES:
        z = kxs.depth(N)
        zi = kx.z_exit - (kx.z_exit - z)
        cand.append(dict(
            N=N, z_eN=z, z_init=zi,
            covered={str(t): log1p(zi) <= p.t_top for t, p in phases.items()},
            omega_sq_1pz2=(1 + z) ** 2 * Gk_omegaEff_sq(M["model"], k, z),
        ))
    G.write_json(a.out, dict(
        model=a.model, k_inv=a.k, k=k, z_exit=kx.z_exit, z_e=z_e,
        depth0_is_z_exit=kxs.depth(0) == kx.z_exit, grid_equal=M["grid_equal"],
        tops=tops, candidates=cand, wall=time.perf_counter() - t0,
        provenance=G.provenance(Path(__file__).resolve()),
    ))


if __name__ == "__main__":
    main()
