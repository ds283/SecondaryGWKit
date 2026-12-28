"""
Prompt 02a's Q2, Q6 and Q8: QCD_Consistent_Cosmology's exact derivatives against differences, the source
grid they give against the one it replaced, and how far T and G moved. Production's own functions. No Ray,
no datastore. The other questions are measure_cosmology.py's.

    PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python prompts/qcd-consistent-eos/measure_derivatives.py

"Construction 2" here is the same cosmology with the five derivatives hidden, so that BackgroundModel splines
them and main.py differences them, as both did before this prompt. The coefficients are the same.

Q6. A consumer reads the phase as a leading term, the same function call at the same redshift on either
side, plus a cubic spline of the stored remainder phi. So the spline is what the grid decides, and phi is
what is compared: between nodes, the consumer's spline (ComputeTargets.primitive_phase.PrimitivePhase) against
phi from the shipped payload at that redshift. The reduced phases themselves are not subtracted, because each
carries the rounding of k tau over half an interval, 1e-6 rad at the largest k, on any grid.
G is read in its source redshift at a fixed response redshift. Above z_e3 production starts G numerically at
the source; here two solutions of its equation give the state at z_e3 for every source at once.
"""

import sys
from math import expm1, log, log1p
from multiprocessing import get_context

import measure_cosmology as M  # first: it sets the path for the modules below
import numpy as np

GRIDS = ("new grid", "2011-node grid", "2011-node grid, construction 2")
FIVE = ("d_lnH_dz", "d2_lnH_dz2", "d3_lnH_dz3", "d_wPerturbations_dz", "d2_wPerturbations_dz2")  # fmt: skip
Z_RESPONSE = 0.1
_made = {}


def classes():
    from CosmologyModels.GenericEOS.QCD_Consistent_Cosmology import (
        QCD_Consistent_Cosmology,
    )

    def hidden(self):
        raise AttributeError("hidden, as on construction 2")

    # hasattr is what BackgroundModel and main.py ask, and a property that raises answers no
    splined = type("Construction2", (QCD_Consistent_Cosmology,), {n: property(hidden) for n in FIVE})  # fmt: skip
    return QCD_Consistent_Cosmology, splined


def setup(name):
    """The model, cosmology, units and grid of one of GRIDS."""
    if name in _made:
        return _made[name]
    import p2_backgrounds as p2

    import ComputeTargets.tests.wkb_reference as W
    from ComputeTargets.BackgroundModel import BackgroundModel, compute_background
    from CosmologyModels.LambdaCDM import Planck2018
    from Units import Mpc_units

    units = Mpc_units()
    exact, splined = (c(0, units, Planck2018(), max_z=1e20) for c in classes())
    anchor = p2.exit_times(exact, units, 3e8)[2]["z_exit_suph_e5"]
    of_grid = exact if name == "new grid" else splined
    grid = W.source_grid_redshifts(W.SOURCE_GRID_V2, z_init=anchor, cosmology=of_grid)
    c = splined if "construction 2" in name else exact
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


# --------------------------------------------------------------------------------------------- Q2

BANDS = (("z < 1e4", 0.1, 1e4), ("1e4 to 1e8", 1e4, 1e8), ("1e8 to 1e11", 1e8, 1e11), ("1e11 to 1e14", 1e11, 1e14), ("1e14 to 1e19", 1e14, 1e19))  # fmt: skip
STEPS = (1e-2, 3e-3, 1e-3)


def formulas(band):
    """(1+z)^n times the n-th derivative in z, against five-point differences in u of the one below."""
    from CosmologyModels.LambdaCDM import Planck2018
    from Units import Mpc_units

    c = classes()[0](0, Mpc_units(), Planck2018(), max_z=1e20)
    name, lo, hi = band
    out = []
    chains = (("ln H", [lambda z: log(c.Hubble(z)), *(getattr(c, n) for n in FIVE[:3])]), ("c_s^2", [c.wPerturbations, *(getattr(c, n) for n in FIVE[3:])]))  # fmt: skip
    for label, f in chains:
        parts = []
        for n in range(1, len(f)):
            gaps, size = np.zeros(len(STEPS)), 0.0
            for u in np.linspace(log1p(lo), log1p(hi), 1501):
                s, g = 1 + expm1(u), lambda v: f[n - 1](expm1(v))
                value = s**n * f[n](expm1(u))
                size = max(size, abs(value))
                d = [s ** (n - 1) * (g(u - 2 * h) - 8 * g(u - h) + 8 * g(u + h) - g(u + 2 * h)) / (12 * h) for h in STEPS]  # fmt: skip
                gaps = np.maximum(gaps, np.abs(np.array(d) - value))
            parts.append(f"derivative {n}: " + ", ".join(f"{q:.1e}" for q in gaps) + f" of {size:.1e}")  # fmt: skip
        out.append(f"  {name:13s} {label:6s} " + "; ".join(parts))
    return "\n".join(out)


# --------------------------------------------------------------------------------------------- Q6


def halfway(z):
    u = np.log1p(np.asarray(z, dtype=float))
    return np.expm1((u[1:] + u[:-1]) / 2)


def worst(error, z, c, units):
    i = int(np.argmax(error))
    return f"{error[i]:.1e} at z = {z[i]:.3g} ({c.T_photon(z[i]) / units.GeV:.2g} GeV)"


def between_nodes(job):
    """Q6 for one grid and one k, as (grid, k, {quantity: (errors, redshifts)})."""
    import p2_backgrounds as p2
    from scipy.integrate import solve_ivp
    from scipy.interpolate import make_interp_spline

    import ComputeTargets.tests.wkb_reference as W
    from ComputeTargets.GkWKBIntegration import Gk_WKB_payload
    from ComputeTargets.handover import HANDOVER_OVERLAP_NODES
    from ComputeTargets.primitive_phase import PrimitivePhase
    from ComputeTargets.TkWKBIntegration import Tk_WKB_payload
    from LiouvilleGreen.constants import TWO_PI

    name, k_inv = job
    model, c, units, grid = setup(name)
    F, proxy = model.functions, p2._Proxy(model)
    kx = p2.exit_times(c, units, k_inv)[1]
    k = kx.k.k
    run = p2.numeric_T_stop(model, grid, kx)
    z0, found = run["z"], {}
    log_1pz = np.log1p

    def spline_gap(nodes, y, mids, y_mids):
        order = np.argsort(nodes)
        s = make_interp_spline(log_1pz(np.array(nodes)[order]), np.array(y)[order], k=3)
        return np.abs(s(log_1pz(mids)) - np.array(y_mids))

    def phase_gap(nodes, phi, mids, phi_mids, leading, anchor, sign, rate):
        p = PrimitivePhase(k, leading, anchor, nodes, phi, sign=sign, model_functions=F, rate=rate, exact_remainder=True)  # fmt: skip
        return np.abs(p._spline(log_1pz(mids)) - np.array(phi_mids))

    # T below its hand-over
    nodes = np.array(grid.truncate(min(kx.z_exit_subh_e3, z0), keep="lower").as_float_list())  # fmt: skip
    mids = halfway(nodes)
    read = lambda q: Tk_WKB_payload(proxy, kx, z0, run["T"], run["Tprime"], W.to_redshift_array(q))["values"]  # fmt: skip
    at, off = read(nodes), read(mids)
    cs = lambda z: F.wPerturbations(z) ** 0.5 / F.Hubble(z)
    found["phase of T"] = phase_gap(nodes, [v["phi"] for v in at], mids, [v["phi"] for v in off], F.cs_tau, z0, +1, cs), mids  # fmt: skip
    found["ln amplitude of T"] = spline_gap(nodes, [log(v["M"]) for v in at], mids, [log(v["M"]) for v in off]), mids  # fmt: skip

    # T above it, splined itself: down to the first node below the hand-over, with two more kept beneath it,
    # as TkSourceFunctions._build_numeric
    every = np.array(grid.as_float_list())
    above = every[(every > z0) & (every < kx.z_exit_suph_e5)]
    switch = np.concatenate([above, nodes[: 1 + HANDOVER_OVERLAP_NODES]])
    mids = halfway(switch[:-HANDOVER_OVERLAP_NODES])
    both = np.sort(np.concatenate([switch, mids]))[::-1]

    def T_rhs(N, y):
        q = expm1(-N)
        a, e, H = F.wPerturbations(q), F.epsilon(q), F.Hubble(q)
        x2 = a * (k * (1 + q) / H) ** 2
        return [y[1], -(4 - e + 3 * a) * y[1] - (3 * (1 + a) - 2 * e + x2) * y[0]]

    t = -log_1pz(both)
    r = solve_ivp(T_rhs, (t[0], t[-1]), [1.0, 0.0], method="DOP853", rtol=1e-12, atol=1e-15, max_step=0.005, t_eval=t)  # fmt: skip
    T_of = dict(zip(both, r.y[0]))
    found["T above its hand-over"] = spline_gap(switch, [T_of[q] for q in switch], mids, [T_of[q] for q in mids]), mids  # fmt: skip

    # G, by source: from the grid's top. Two solutions of G's equation above z_e3
    z_m = kx.z_exit_subh_e3
    mids = halfway(every)
    high = np.sort(np.concatenate([every[every > z_m], mids[mids > z_m]]))[::-1]

    def G_rhs(N, y):
        q = expm1(-N)
        e, x2 = F.epsilon(q), (k * (1 + q) / F.Hubble(q)) ** 2
        # y = g1, dg1/dN, g2, dg2/dN
        return [y[1], (e - 1) * y[1] - (x2 + e - 2) * y[0], y[3], (e - 1) * y[3] - (x2 + e - 2) * y[2]]  # fmt: skip

    t = np.append(-log_1pz(high), -log1p(z_m))
    r = solve_ivp(G_rhs, (t[0], t[-1]), [1.0, 0.0, 0.0, 1.0], method="DOP853", rtol=1e-12, atol=1e-16, max_step=0.005, t_eval=t)  # fmt: skip
    end = r.y[:, -1]
    response = W.to_redshift_array([Z_RESPONSE])

    def source(z_s, i=None):
        """phi and the amplitude of G from a source at z_s, as GkSourcePolicyData forms phi."""
        if i is None:
            v = Gk_WKB_payload(proxy, kx, z_s, 0.0, 1.0, response)["values"][0]
            return v["phi"], v["amplitude"]
        # G = 0 and dG/dz = 1 at the source; the coefficients of g1 and g2 follow from their values there
        a1, b1, a2, b2 = r.y[:, i]
        slope = -(1 + z_s) / (a1 * b2 - a2 * b1)
        c1, c2 = -a2 * slope, a1 * slope
        G, Gprime = c1 * end[0] + c2 * end[2], -(c1 * end[1] + c2 * end[3]) / (1 + z_m)  # fmt: skip
        v = Gk_WKB_payload(proxy, kx, z_m, G, Gprime, response)["values"][0]
        return v["phi"] + k * F.tau.delta(z_s, z_m), v["amplitude"]

    # every source above the response, at the nodes and half-way between them
    all_z = np.sort(np.concatenate([every[every > Z_RESPONSE], mids]))[::-1]
    index = {q: i for i, q in enumerate(high)}
    phi, amplitude = np.array([source(q, index.get(q)) for q in all_z]).T
    phi = phi[::-1]  # unwrapped in ascending z, as _phi_samples
    for i in range(1, len(phi)):
        phi[i] -= round((phi[i] - phi[i - 1]) / TWO_PI) * TWO_PI
    P, A = dict(zip(all_z[::-1], phi)), dict(zip(all_z, amplitude))
    nodes = every[every > Z_RESPONSE]
    mids = halfway(nodes)
    gap = phase_gap(nodes, [P[q] for q in nodes], mids, [P[q] for q in mids], F.tau, Z_RESPONSE, -1, None)  # fmt: skip
    amp = spline_gap(nodes, [log(A[q]) for q in nodes], mids, [log(A[q]) for q in mids])  # fmt: skip
    inside = mids < z_m
    found["phase of G, source inside z_e3"] = gap[inside], mids[inside]
    found["phase of G, source above z_e3"] = gap[~inside], mids[~inside]
    found["ln amplitude of G"] = amp, mids
    text = {q: worst(e, z, c, units) for q, (e, z) in found.items()}
    return name, k_inv, len(every), {q: (float(e.max()), float(np.median(e)), text[q]) for q, (e, z) in found.items()}  # fmt: skip


# --------------------------------------------------------------------------------------------- Q8


def moved(k_inv):
    """T and G on construction 3 against construction 2, both on construction 2's grid, to z = 0.1."""
    import p2_backgrounds as p2

    from ComputeTargets.GkWKBIntegration import Gk_WKB_payload
    from ComputeTargets.TkWKBIntegration import Tk_WKB_payload

    kept = {}
    for name in GRIDS[1:]:
        model, c, units, grid = setup(name)
        kx = p2.exit_times(c, units, k_inv)[1]
        kept[name] = model, kx, grid, p2.numeric_T_stop(model, grid, kx)

    def T(name, start):
        model, kx, grid, _ = kept[name]
        run = kept[start][3]
        q = grid.truncate(min(kx.z_exit_subh_e3, run["z"]), keep="lower")
        v = Tk_WKB_payload(p2._Proxy(model), kx, run["z"], run["T"], run["Tprime"], q)["values"]  # fmt: skip
        return {z: (w["T_WKB"], w["M"]) for z, w in zip(q.as_float_list(), v)}

    def G(name):
        model, kx, grid, _ = kept[name]
        q = grid.truncate(kx.z_exit_subh_e3, keep="lower")
        v = Gk_WKB_payload(p2._Proxy(model), kx, q.max.z, 0.0, 1.0, q)["values"]
        return {z: (w["G_WKB"], w["amplitude"]) for z, w in zip(q.as_float_list(), v)}

    def gap(a, b):
        return max(abs(a[z][0] - b[z][0]) / b[z][1] for z in a.keys() & b.keys())

    new, old = GRIDS[1:]
    a, b = kept[new][3], kept[old][3]
    return (
        f"k = {k_inv:9.4g}: T {gap(T(new, new), T(old, old)):.1e}, of which {gap(T(new, old), T(old, old)):.1e} with construction 2's "
        f"hand-over; G {gap(G(new), G(old)):.1e}; T's stop moves by {abs(a['z'] / b['z'] - 1):.1e} in z"
    )


def run(job):
    f, *args = job
    return M.quiet(globals()[f], *args)


def main():
    with get_context("spawn").Pool(M.WORKERS) as pool:
        go = lambda jobs: pool.map_async(run, jobs, chunksize=1)
        six = go([("between_nodes", (g, k)) for k in reversed(M.K_PHASE) for g in GRIDS])  # fmt: skip
        eight = go([("moved", k) for k in M.K_PHASE])
        two = go([("formulas", b) for b in BANDS])
        two, six, eight = two.get(), six.get(), eight.get()
    print("## Q2. Each derivative, times (1 + z) to its order: largest difference from five-point differences in ln(1 + z) of the function below it, at steps 1e-2, 3e-3 and 1e-3, and its largest value")  # fmt: skip
    print("\n".join(two))
    print("\n## Q6. The consumer's cubic splines half-way between nodes, against the exact value there. Phases in rad: largest and where; median")  # fmt: skip
    for q in six[0][3]:
        print(q)
        for k in M.K_PHASE:
            for name, k_inv, n, v in six:
                if k_inv == k:
                    print(f"  k = {k:9.4g} {name:30s} {n} nodes: {v[q][2]}; {v[q][1]:.1e}")  # fmt: skip
    print("\n## Q8. How far T and G moved from construction 2, on its 2011-node grid, to z = 0.1, in units of the envelope")  # fmt: skip
    print("\n".join(eight))


if __name__ == "__main__":
    sys.exit(main())
