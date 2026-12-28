"""
Prompt 03's plan check: a chain of equations of state from QCD_Cosmology to QCD_Consistent that changes one
thing at a time, whether the exact phase accepts each, and how far H, T and G move at each step. Production's
functions, each variant at its own anchor and on its own source grid, all read at the same redshifts.
No Ray, no store. Four minutes on eight processes, most of it the 600 solves that show what is refused.

    PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python prompts/qcd-consistent-eos/plan-checks/chain.py TABLE

TABLE is Saikawa & Shirai's table (see tools/build_qcd_consistent_eos.py).
"""

import contextlib
import io
import json
import os
import sys
import tempfile
from math import exp, expm1, log, log1p, pi
from multiprocessing import get_context
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "docs/handover/collocation-domain/scripts"))

import CosmologyModels.GenericEOS.QCD_EOS as Q
import tools.build_qcd_consistent_eos as tool
from CosmologyModels.GenericEOS.GenericEOS import GenericEOSBase
from CosmologyModels.GenericEOS.LambdaCDM_GenericEOS import LambdaCDM_GenericEOS
from CosmologyModels.GenericEOS.QCD_Consistent_EOS import QCD_Consistent_EOS
from CosmologyModels.GenericEOS.QCD_EOS import QCD_EOS

COLD = json.loads(tool.DATA_FILE.read_text())
FOLDER = "QCD_CHAIN_VARIANTS"


class TodayEntropy(QCD_EOS):
    """1a. QCD_EOS with the table's g_s today, 3.9309, in place of 3.94 below 10 keV."""

    def Gs(self, T):
        return COLD["Gs_cold"] if T / self._units.GeV < self.T_LO else QCD_EOS.Gs(self, T)  # fmt: skip


class Today(TodayEntropy):
    """1b. ... and the table's g_rho today, 3.3831, in place of 3.38."""

    def G(self, T):
        return COLD["G_cold"] if T / self._units.GeV < self.T_LO else QCD_EOS.G(self, T)


class OldForms(QCD_Consistent_EOS):
    """
    2 and 3. One construction, of the published fits or of the table; w and c_s^2 by QCD_EOS's formulas, its
    clamp of w included.
    """

    def w(self, T):
        T = max(T, QCD_EOS.EOS_T_LO * self._units.GeV)
        return 4 * self.Gs(T) / (3 * self.G(T)) - 1

    def cs2(self, T):
        return GenericEOSBase.cs2(self, T)

    @property
    def break_temperatures_GeV(self):
        return (QCD_EOS.EOS_T_LO,)


class NewW(QCD_Consistent_EOS):
    """4. ... and w from conservation of energy and entropy below 10 MeV too."""

    def cs2(self, T):
        return GenericEOSBase.cs2(self, T)


class Abe(QCD_EOS):
    """
    QCD_EOS with c_s^2 = dp/drho, p = T s - rho, from both fits (arXiv:2010.06193), above EOS_T_LO, where
    QCD_EOS itself stops using p = T s - rho.
    """

    def _slope_G(self, T):
        x = T / self._units.GeV
        if x >= self.T_120_MEV:
            y = log(x)
            return Q.polynomial_slope(Q.a_coeffs, y) / Q.polynomial_sum(Q.a_coeffs, y) - Q.polynomial_slope(Q.b_coeffs, y) / Q.polynomial_sum(Q.b_coeffs, y)  # fmt: skip
        f, b = (1.04855, 1.03757, 0.508630, 0.0893988), (1.03149, 1.03317, 0.398264, 0.0648056)  # fmt: skip
        terms = ((3.495, Q.M_e, f), (3.446, Q.M_mu, f), (1.05, Q.M_pi0, b), (2.08, Q.M_piplus, b), (4.165, Q.M_1, b), (30.55, Q.M_2, b), (89.4, Q.M_3, b), (8209.0, Q.M_4, b))  # fmt: skip
        slope = sum(-c * m / x * Q.exp_cubic_slope(q, m / x) for c, m, q in terms)
        e = Q.M_e / x
        slope -= 1.353 * (4 / 3) * Q.S_fit(e) ** (1 / 3) * Q.S_FIT_FERMION * e * Q.exp_cubic_slope(Q.f_s_coeffs, e)  # fmt: skip
        return slope / self.G(T)

    def cs2(self, T):
        if T / self._units.GeV < self.EOS_T_LO:
            return QCD_EOS.cs2(self, T)
        s = self.Gs(T) * (4 + self.dlnGs_dlnT(T))
        return 4 * s / (3 * self.G(T) * (4 + self._slope_G(T))) - 1

    @property
    def discontinuity_temperatures_GeV(self):
        return self.break_temperatures_GeV


def refitted(name, kind=QCD_Consistent_EOS):
    return lambda units: kind(units, data_file=Path(os.environ[FOLDER]) / f"{name}.json")  # fmt: skip


CHAIN = {
    "0 QCD_Cosmology": QCD_EOS,
    "1a g_s today": TodayEntropy,
    "1b g_rho today": Today,
    "2 fits agree": refitted("published", OldForms),
    "3 the table": OldForms,
    "4 w below 10 MeV": NewW,
    "5 QCD_Consistent": QCD_Consistent_EOS,
}
SIDE = {"delta 0.05": dict(delta=0.05), "delta 0.2": dict(delta=0.2), "mu 0.01": dict(mu=0.01), "mu 0.1": dict(mu=0.1)}  # fmt: skip
ALL = {
    **CHAIN,
    **{n: refitted(n) for n in SIDE},
    "2 equal weights": refitted("equal", OldForms),
    "Abe et al. c_s^2": Abe,
}
# the variants the exact phase has not been tried on: logs 02 and 02a cover the two registered cosmologies
NEW = list(CHAIN)[1:-1] + ["2 equal weights", "Abe et al. c_s^2"]
K_PHASE = (1e5, 1e6, 2e6, 2.449e7, 3e8)
KS = np.logspace(5, np.log10(3e8), 50)
Z_READ = (1e8, 1e6, 1e4, 0.1)
T_READ = (1e-4, 1.6e-4, 1e-2, 0.144, 0.18, 1.0, 50.0, 1e3)
WORKERS = 8
_made = {}


def write(name, rows, knots, **change):
    new, document = tool.fit(rows, *knots, **change), dict(COLD)
    for n, q in (("pressure", new.pressure), ("entropy", new.entropy)):
        document[n] = {"knots": q.t.tolist(), "coefficients": q.c.tolist()}
    (Path(os.environ[FOLDER]) / f"{name}.json").write_text(json.dumps(document))


def write_variants(table):
    from Units import Mpc_units

    rows, units, delta = tool.read_table(Path(table)), Mpc_units(), COLD["settings"]["delta"]  # fmt: skip
    # the published fits' values in place of the table's, with the table's temperatures, errors, knots and
    # weights, so that step 3 changes the data and nothing else
    eos = Today(units)
    g, s = (np.array([f(T * units.GeV) for T in rows.T]) for f in (eos.G, eos.Gs))
    published = rows._replace(g_rho=g, g_s=s)
    write("published", published, tool.standard_knots(rows, delta))
    # another way to share out the fits' disagreement: AUDIT.md section 4's, equal weights and no other rows
    level = {"g_rho_error": 1e-3 * g, "g_s_error": 1e-3 * s}
    even = published._replace(**level)
    write("equal", even, tool.standard_knots(rows, delta), mu=None)
    for name, change in SIDE.items():
        change = dict(change)
        write(name, rows, tool.standard_knots(rows, change.pop("delta", delta)), **change)  # fmt: skip


def cosmology(name):
    """
    The variant's cosmology. Every one is a plain LambdaCDM_GenericEOS, so its derivatives are splined:
    QCD_Consistent_Cosmology's exact ones would be wrong for 3 and 4 (log 02a).
    """
    from CosmologyModels.LambdaCDM import Planck2018
    from Units import Mpc_units

    units = Mpc_units()
    c = LambdaCDM_GenericEOS(0, ALL[name](units), units, Planck2018(), max_z=1e20)
    smooth = not c._eos.discontinuity_temperatures_GeV
    c.exact_phase_junction_efolds = 6 if smooth else 5
    return c, units


def setup(name):
    if name in _made:
        return _made[name]
    import p2_backgrounds as p2

    import ComputeTargets.tests.wkb_reference as W
    from ComputeTargets.BackgroundModel import BackgroundModel, compute_background

    c, units = cosmology(name)
    top = p2.exit_times(c, units, 3e8)[2]["z_exit_suph_e5"]
    grid = W.source_grid_redshifts(W.SOURCE_GRID_V2, z_init=top, cosmology=c)
    payload = compute_background._function(c, grid)
    model = BackgroundModel(
        payload={
            "store_id": None,
            "data": payload["data"],
            "solver": None,
            "values": BackgroundModel.values_from_payload(grid, payload),
            "tau_gauss_order": payload["tau_order"],
            "cs_tau_gauss_order": payload["cs_tau_order"],
            "friction_F_gauss_order": payload["friction_F_order"],
        },
        solver_labels={},
        cosmology=c,
        z_sample=grid,
    )
    _made[name] = model, c, units, grid
    return _made[name]


def accept(name, sector, ks):
    """The k refused, with the reason, at the junction depth the variant declares."""
    import p2_backgrounds as p2

    import ComputeTargets.exact_phase as X

    model, c, units, grid = setup(name)
    out = []
    for k in ks:
        try:
            r = X.build_exact_phase(model, p2.exit_times(c, units, k)[1], sector, grid, refuse=False)  # fmt: skip
            why = "depth" if r.kc.failed else "strict" if not r.kc.strict.holds else r.K.status  # fmt: skip
            out += [] if r.passed else [(k, str(why))]
        except Exception as e:
            out.append((k, type(e).__name__))
    return name, sector, len(ks), out


def background(name):
    """ln H, w and c_s^2 at redshifts fixed by QCD_Cosmology's temperatures."""
    c0, units = cosmology("0 QCD_Cosmology")
    c, _ = cosmology(name)
    from scipy.optimize import brentq

    z = [expm1(brentq(lambda u: c0.T_photon(expm1(u)) / units.GeV / T - 1, 5, 45)) for T in T_READ]  # fmt: skip
    model, _, _, grid = setup(name)
    return name, len(grid), np.array([[log(c.Hubble(q)), c.wBackground(q), c.wPerturbations(q)] for q in z])  # fmt: skip


def step_today(name):
    """The steps in T, H and dH/H across the 10 keV crossing, relative to T ~ (1 + z), H ~ (1 + z)^2."""
    from scipy.optimize import brentq

    c, units = cosmology(name)
    u = brentq(lambda v: c.T_photon(expm1(v)) / units.GeV / 1e-5 - 1, 15, 20)
    a, b = expm1(u - 1e-3), expm1(u + 1e-3)
    T = log(c.T_photon(b) / c.T_photon(a)) - log((1 + b) / (1 + a))
    H = log(c.Hubble(b) / c.Hubble(a)) - 2 * log((1 + b) / (1 + a))
    return f"{name:18s} at z = {expm1(u):.4g}: ln T {T:+.2e}, ln H {H:+.2e}"


def solution(name, k):
    """
    T and G at the read-out redshifts: phase [rad], growing with time, and ln amplitude. T is
    M sin(phase) with phase = k c_s tau - pi/2 for a constant c_s^2, G is counted from its source. Production's
    phase is reduced afresh at every break point, so whole turns come from k c_s tau (T) and k tau (G).
    """
    import p2_backgrounds as p2

    import ComputeTargets.tests.wkb_reference as W
    from ComputeTargets.GkWKBIntegration import Gk_WKB_payload
    from ComputeTargets.TkWKBIntegration import Tk_WKB_payload

    c0, units = cosmology("0 QCD_Cosmology")
    fixed = p2.exit_times(c0, units, k)[1]
    z_source, top = 0.9 * fixed.z_exit_subh_e3, 0.9 * fixed.z_exit_subh_e4
    z = [top] + [q for q in Z_READ if q < top]
    q = W.to_redshift_array(z)
    try:
        model, c, units, grid = setup(name)
        kx, proxy = p2.exit_times(c, units, k)[1], p2._Proxy(model)
        run = p2.numeric_T_stop(model, grid, kx)
        T = Tk_WKB_payload(proxy, kx, run["z"], run["T"], run["Tprime"], q)["values"]
        G = Gk_WKB_payload(proxy, kx, z_source, 0.0, 1.0, q)["values"]
    except Exception as e:
        return name, k, z, f"{type(e).__name__}: {str(e)[:120]}"
    f = model.functions
    x = np.array([k * f.cs_tau(v) - pi / 2 for v in z])
    y = np.array([k * abs(f.tau.delta(z_source, v)) for v in z])
    # sin(theta) = sin(pi - theta), and production's theta falls with time
    near = lambda value, guess: guess + np.remainder(value - guess + pi, 2 * pi) - pi
    t = near(np.array([pi - v["theta_mod_2pi"] for v in T]), x)
    g = near(np.array([-v["theta_mod_2pi"] for v in G]), y)
    out = np.array([t, [log(abs(v["M"])) for v in T], g, [log(v["amplitude"]) for v in G]])  # fmt: skip
    return name, k, z, (out, t - x, g - y, kx.z_exit)


def quiet(job):
    f, *args = job
    with contextlib.redirect_stdout(io.StringIO()):
        return globals()[f](*args)


def show(row, form="+.1e"):
    return " ".join(format(q, form) for q in row)


def main():
    scratch = tempfile.TemporaryDirectory()
    os.environ[FOLDER] = scratch.name
    write_variants(sys.argv[1])
    with get_context("spawn").Pool(WORKERS) as pool:
        go = lambda jobs: pool.map_async(quiet, jobs, chunksize=1)
        s = go([("solution", n, k) for n in ALL for k in reversed(K_PHASE)])
        b = go([("background", n) for n in ALL])
        a = go([("accept", n, sec, KS[i::3]) for n in NEW for sec in ("Tk", "Gk") for i in range(3)])  # fmt: skip
        t = go([("step_today", n) for n in CHAIN])
        b, s, a, t = b.get(), s.get(), a.get(), t.get()
    print("## Source grid nodes. For the new variants: junction depth, k refused of the 50 production k, reasons")  # fmt: skip
    for n, nodes, _ in b:
        text = []
        for sec in ("Tk", "Gk") if n in NEW else ():
            bad = sorted(q for r in a if r[:2] == (n, sec) for q in r[3])
            text.append(f"{sec} {len(bad)} of {sum(r[2] for r in a if r[:2] == (n, sec))} {[(f'{k:.3g}', w) for k, w in bad] or ''}")  # fmt: skip
        print(f"  {n:18s} {nodes}  junction {cosmology_depth(n)}  " + "; ".join(text))
    print("\n## Across 10 keV, over 2e-3 in ln(1 + z)\n  " + "\n  ".join(t))
    order = list(CHAIN)
    steps = [(f"step {n}", n, m) for m, n in zip(order[:-1], order[1:])]
    steps += [("all, 0 to 5", order[-1], order[0])]
    steps += [(n, n, order[-1]) for n in SIDE] + [("2 equal weights less 2", "2 equal weights", "2 fits agree"), ("Abe on QCD_Cosmology", "Abe et al. c_s^2", order[0])]  # fmt: skip
    table = {n: v for n, _, v in b}
    print("\n## The background at fixed redshift, where QCD_Cosmology has T [GeV] = " + show(T_READ, "g"))  # fmt: skip
    for i, label in enumerate(("ln H", "wBackground", "c_s^2")):
        for title, n, m in steps:
            print(f"  {label:12s} {title:22s} {show((table[n] - table[m])[:, i])}")
    print("\n## T and G at fixed redshift")
    for k in K_PHASE:
        v = {r[0]: r[3] for r in s if r[1] == k}
        z = next(r[2] for r in s if r[1] == k)
        print(f"k = {k:.4g}/Mpc at z = {show(z, '.3g')}")
        for n in [n for n in ALL if isinstance(v[n], str)]:
            print(f"  {n}: {v[n]}")
        v = {n: q for n, q in v.items() if not isinstance(q, str)}
        far = [max(np.abs(q[i]).max() for q in v.values()) for i in (1, 2)]
        print(f"  largest distance of the phase from k c_s tau - pi/2 (T) and from k tau (G), all variants: {far[0]:.2f}, {far[1]:.2f} rad")  # fmt: skip
        print("  " + " " * 23 + "ln z_exit | T: phase [rad] | T: ln amplitude | G: phase [rad] | G: ln amplitude")  # fmt: skip
        for title, n, m in steps:
            if n in v and m in v:
                rows = " | ".join(show(row) for row in v[n][0] - v[m][0])
                print(f"  {title:22s} {log1p(v[n][3]) - log1p(v[m][3]):+.1e} | {rows}")


def cosmology_depth(name):
    with contextlib.redirect_stdout(io.StringIO()):
        return cosmology(name)[0].exact_phase_junction_efolds


if __name__ == "__main__":
    main()
