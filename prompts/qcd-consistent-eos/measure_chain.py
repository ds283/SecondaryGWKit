"""
Prompt 03: what each difference between QCD_Cosmology and QCD_Consistent does to H, the exit times, T, G and
the source's two weights. The variants are the plan check's (plan-checks/chain.py), imported and not copied.
Production's functions, each variant at its own anchor and on its own source grid, all read at redshifts fixed
once from QCD_Cosmology. No Ray, no store.

    PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python prompts/qcd-consistent-eos/measure_chain.py TABLE FOLDER [PART ...]

TABLE is Saikawa & Shirai's table (see tools/build_qcd_consistent_eos.py). FOLDER, outside the repository, keeps
the refitted coefficients and what each part measured. The parts run one after the other, each in a process pool
of its own: ends, starts, background, solutions, where, equations, accepted. `report` prints everything, from FOLDER. With no
PART, all of them: about 20 minutes on eight processes, most of it in solutions, equations and accepted.
"""

import contextlib
import functools
import io
import os
import pickle
import sys
from math import exp, expm1, log, log1p
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "plan-checks"))

import chain as P  # sets the path for p2_backgrounds

ORDER = list(P.CHAIN)
FIRST, LAST = ORDER[0], ORDER[-1]
EVEN, ABE = "2 equal weights", "Abe et al. c_s^2"
REGISTERED = {"QCD_Cosmology, registered": FIRST, "QCD_Consistent, registered": LAST}
VARIANTS = list(P.ALL)
K_ALL = np.unique(np.concatenate([P.KS, P.K_PHASE]))
K_50 = np.isin(K_ALL, P.KS)
HALF = np.sqrt(P.KS[1:] * P.KS[:-1])
N_Z = 2000
BANDS = (("< 10 keV", 0, 1e-5), ("10 keV-10 MeV", 1e-5, 1e-2), ("10 MeV-0.1 GeV", 1e-2, 0.1), ("0.1-1 GeV", 0.1, 1), ("1 GeV-1 TeV", 1, 1.01e3))  # fmt: skip
COLUMNS = ("ln H", "wBackground", "wPerturbations", "ln alpha", "ln beta", "w_H")
Z_COLUMNS = ("4 e-folds", "1e8", "1e6", "1e4", "0.1")
WORKERS = 8
WHERE_K = (32, 38, 41)  # the production k nearest 1.9e7, 5.0e7 and 8.1e7 /Mpc

STEPS = [(f"step {n}", n, m) for m, n in zip(ORDER[:-1], ORDER[1:])]
SUMS = [("steps 2 + 3", ORDER[4], ORDER[2]), ("all, 0 to 5", LAST, FIRST)]
OTHER_WAY = [("2e in 2's place", EVEN, ORDER[2]), ("3 after 2e", ORDER[4], EVEN), ("2e less 2", EVEN, ORDER[3])]  # fmt: skip
SETTINGS = [(n, n, LAST) for n in P.SIDE]
PAPER = [("Abe et al. on 0", ABE, FIRST)]
ROWS = STEPS + SUMS + OTHER_WAY + SETTINGS + PAPER

_plan_check_cosmology = P.cosmology


@functools.lru_cache(maxsize=None)
def cosmology(name):
    """The plan check's variants, and the two registered classes under names of their own."""
    if name not in REGISTERED:
        return _plan_check_cosmology(name)
    from CosmologyModels.GenericEOS.QCD_Consistent_Cosmology import (
        QCD_Consistent_Cosmology,
    )
    from CosmologyModels.GenericEOS.QCD_Cosmology import QCD_Cosmology
    from CosmologyModels.LambdaCDM import Planck2018
    from Units import Mpc_units

    kind = QCD_Cosmology if REGISTERED[name] == FIRST else QCD_Consistent_Cosmology
    units = Mpc_units()
    return kind(0, units, Planck2018(), max_z=1e20), units


P.cosmology = cosmology


def redshift_at(c, units, T_GeV):
    from scipy.optimize import brentq

    return expm1(brentq(lambda u: c.T_photon(expm1(u)) / units.GeV / T_GeV - 1, 1, 45))


@functools.lru_cache(maxsize=None)
def redshifts():
    """The redshifts of every background comparison, and QCD_Cosmology's temperature at each [GeV]."""
    c, units = cosmology(FIRST)
    z = np.expm1(np.linspace(log1p(0.1), log1p(redshift_at(c, units, 1e3)), N_Z))
    return z, np.array([c.T_photon(q) / units.GeV for q in z])


# ------------------------------------------------------------------------------------- the parts


def background(name):
    """The columns of COLUMNS at redshifts(). w_H is the w that the variant's own H implies."""
    from ComputeTargets.phase_groups import source_coefficients

    c, units = cosmology(name)
    z = redshifts()[0]
    h = 1e-3
    cuts = c.integration_break_points(0.01, 1e19, kind="all")
    f = lambda v: log(c.Hubble(expm1(v)))
    rows = []
    for q in z:
        u, w = log1p(q), c.wBackground(q)
        w_H = np.nan  # not across a point where H may step
        if all(abs(u - x) > 2.5 * h for x in cuts):
            w_H = 2 * (f(u - 2 * h) - 8 * f(u - h) + 8 * f(u + h) - f(u + 2 * h)) / (12 * h) / 3 - 1  # fmt: skip
        a, b = source_coefficients(w)
        rows.append([log(c.Hubble(q)), w, c.wPerturbations(q), log(a), log(b), w_H])
    nodes = len(P.setup(name)[3])
    return name, nodes, np.array(rows), [expm1(x) for x in cuts]


def solutions(name, ks):
    return [P.solution(name, k) for k in ks]


def wkb(name, k, z_source, q, start=None):
    """T and G at redshifts q, each with its envelope, and T's hand-over. start replaces that hand-over."""
    import p2_backgrounds as p2

    import ComputeTargets.tests.wkb_reference as W
    from ComputeTargets.GkWKBIntegration import Gk_WKB_payload
    from ComputeTargets.TkWKBIntegration import Tk_WKB_payload

    model, c, units, grid = P.setup(name)
    kx, proxy = p2.exit_times(c, units, k)[1], p2._Proxy(model)
    run = start or p2.numeric_T_stop(model, grid, kx)
    q = W.to_redshift_array(list(q))
    T = Tk_WKB_payload(proxy, kx, run["z"], run["T"], run["Tprime"], q)["values"]
    G = Gk_WKB_payload(proxy, kx, z_source, 0.0, 1.0, q)["values"]
    return (
        np.array([[v["T_WKB"], abs(v["M"])] for v in T]).T,
        np.array([[v["G_WKB"], abs(v["amplitude"])] for v in G]).T,
        run,
    )


def ends(registered, ks):
    """Q1: a registered cosmology against the end of the chain that stands for it."""
    import p2_backgrounds as p2

    name = REGISTERED[registered]
    c0, units = cosmology(FIRST)
    grid = np.array(P.setup(name)[3].as_float_list())
    out = []
    for k in ks:
        fixed = p2.exit_times(c0, units, k)[1]
        q = grid[grid < 0.9 * fixed.z_exit_subh_e4]
        source = 0.9 * fixed.z_exit_subh_e3
        T, G, run = wkb(name, k, source, q)
        T1, G1, run1 = wkb(registered, k, source, q)
        T2 = wkb(registered, k, source, q, start=run)[0]
        gap = lambda a, b: float((np.abs(a[0] - b[0]) / b[1]).max())
        out.append((registered, k, len(q), gap(T1, T), gap(T2, T), gap(G1, G), run1["z"] / run["z"] - 1))  # fmt: skip
    return out


def starts(name, ks):
    """
    How far T depends on which grid node it starts from. Production sets T = 1 and T' = 0 at the first node
    inside 5 e-folds outside the horizon, so two variants with different grids start at different depths.
    The registered cosmology called name, from its own first node: against the next node down, and against the
    first node of the chain's variant that stands for it. Fractions of the envelope 4 e-folds inside.
    """
    import p2_backgrounds as p2
    from scipy.integrate import solve_ivp

    model, c, units, grid = P.setup(name)
    other = np.array(P.setup(REGISTERED[name])[3].as_float_list())
    own = np.array(grid.as_float_list())
    F = model.functions
    out = []
    for k in ks:
        kw, kx, _ = p2.exit_times(c, units, k)
        rhs = T_equation(F, log(kw.k))
        end = kx.z_exit_subh_e4
        x = kw.k * (1 + end) / F.Hubble(end) * F.wPerturbations(end) ** 0.5

        def at_end(z0):
            span = (-log1p(z0), -log1p(end))
            return solve_ivp(rhs, span, [1.0, 0.0], method="DOP853", rtol=1e-12, atol=1e-15).y[:, -1]  # fmt: skip

        size = lambda y: float(np.hypot(y[0], y[1] / x))
        first, second = own[own < kx.z_exit_suph_e5][:2]
        theirs = other[other < kx.z_exit_suph_e5][0]
        y = at_end(first)
        moved = [size(y - at_end(q)) / size(y) if q != first else 0.0 for q in (second, theirs)]  # fmt: skip
        out.append((name, k, *moved, log1p(first) - log1p(theirs), c.T_photon(first) / units.GeV))  # fmt: skip
    return out


def T_equation(F, lnk):
    """T's own equation in N = -ln(1 + z), from a model's functions, for solve_ivp."""

    def rhs(N, y):
        q = expm1(-N)
        a, e = F.wPerturbations(q), F.epsilon(q)
        mass = 3 * (1 + a) - 2 * e + a * exp(2 * (lnk - N - log(F.Hubble(q))))
        return [y[1], -(4 - e + 3 * a) * y[1] - mass * y[0]]

    return rhs


def equations(name, ks):
    return [equation(name, k) for k in ks]


def equation(name, k):
    """
    Q3: T on the exact phase against its own equation, from the hand-over to 6 e-folds inside, as a fraction
    of the envelope. third_cosmology._phases, on a variant.
    """
    import p2_backgrounds as p2
    from scipy.integrate import solve_ivp

    from ComputeTargets.TkWKBIntegration import Tk_WKB_payload

    model, c, units, grid = P.setup(name)
    kw, kx, _ = p2.exit_times(c, units, k)
    run = p2.numeric_T_stop(model, grid, kx)
    F, z0 = model.functions, run["z"]
    sample = grid.truncate(min(kx.z_exit_subh_e3, z0), keep="lower")
    T = Tk_WKB_payload(p2._Proxy(model), kx, z0, run["T"], run["Tprime"], sample)["values"]  # fmt: skip
    rhs = T_equation(F, log(kw.k))
    z = np.array(sample.as_float_list())
    u, keep = np.log1p(z), z > kx.z_exit_subh_e6
    s = run["T"], -(1 + z0) * run["Tprime"]
    cuts = [-float(q) for q in c.integration_break_points(z[keep][-1], z0, kind="all")]
    edges = [-log1p(z0)] + sorted(cuts) + [-u[keep][-1]]
    direct = {}
    for a, b in zip(edges[:-1], edges[1:]):
        t = sorted({-v for v in u[keep] if a < -v <= b} | {b})
        r = solve_ivp(rhs, (a, b), s, method="DOP853", rtol=1e-11, atol=1e-14, t_eval=t)
        direct.update(zip(r.t, r.y[0]))
        s = r.y[:, -1]
    gap = [abs(direct[-v] - q["T_WKB"]) / abs(q["M"]) for v, q, m in zip(u, T, keep) if m]  # fmt: skip
    return name, k, max(gap)


WHERE_T = (0.4, 0.3, 0.25, 0.2, 0.17, 0.14, 0.12, 0.1, 0.08, 0.05, 0.03, 0.02, 1e-4)


def where(name, k):
    """T's ln amplitude at the redshifts where QCD_Cosmology has the temperatures WHERE_T, from 3 e-folds inside."""
    import p2_backgrounds as p2

    import ComputeTargets.tests.wkb_reference as W
    from ComputeTargets.TkWKBIntegration import Tk_WKB_payload

    c0, units = cosmology(FIRST)
    model, c, units, grid = P.setup(name)
    kx = p2.exit_times(c, units, k)[1]
    run = p2.numeric_T_stop(model, grid, kx)
    z = {T: redshift_at(c0, units, T) for T in WHERE_T}
    z = {T: q for T, q in z.items() if q < min(run["z"], kx.z_exit_subh_e3)}
    v = Tk_WKB_payload(p2._Proxy(model), kx, run["z"], run["T"], run["Tprime"], W.to_redshift_array(list(z.values())))["values"]  # fmt: skip
    return name, k, {T: log(abs(q["M"])) for T, q in zip(z, v)}


def first_nodes(name):
    """The node each k's T starts from."""
    import p2_backgrounds as p2

    _, c, units, grid = P.setup(name)
    z = np.array(grid.as_float_list())
    return name, None, [float(z[z < p2.exit_times(c, units, k)[1].z_exit_suph_e5][0]) for k in K_ALL]  # fmt: skip


def accepted(name, sector, ks):
    """Q2: one solve per k, as production makes it, except that a refusal is reported and not raised."""
    import p2_backgrounds as p2

    import ComputeTargets.exact_phase as X

    model, c, units, grid = P.setup(name)
    out = []
    for k in ks:
        try:
            kx = p2.exit_times(c, units, k)[1]
            r = X.build_exact_phase(model, kx, sector, grid, refuse=False)
        except Exception as e:
            out.append((name, sector, k, type(e).__name__, 0, 0.0, 0))
            continue
        why = "depth" if r.kc.failed else "strict" if not r.kc.strict.holds else r.K.status  # fmt: skip
        depth = max(iv.depth for iv in r.kc.intervals)
        out.append((name, sector, k, "" if r.passed else str(why), depth, float(r.kc.strict.max_cond_accepted), r.settings["junction_efolds"]))  # fmt: skip
    return out


def quiet(job):
    f, *args = job
    with contextlib.redirect_stdout(io.StringIO()):
        return globals()[f](*args)


def jobs(part):
    if part == "ends":
        return [("ends", n, K_ALL[i::7]) for n in REGISTERED for i in range(7)]
    if part == "background":
        return [("background", n) for n in VARIANTS + list(REGISTERED)]
    if part == "solutions":
        return [("solutions", n, K_ALL[i::4]) for n in VARIANTS for i in range(4)]
    if part == "equations":
        return [("equations", n, K_ALL[i::4]) for n in VARIANTS + list(REGISTERED) for i in range(4)]  # fmt: skip
    if part == "where":
        ks = [float(P.KS[i]) for i in WHERE_K]
        return [("where", n, k) for n in (LAST, *P.SIDE) for k in ks] + [("first_nodes", n) for n in ORDER[4:6]]  # fmt: skip
    if part == "starts":
        return [("starts", n, K_ALL[i::4]) for n in REGISTERED for i in range(4)]
    ks = np.append(P.KS, HALF)
    return [("accepted", n, s, ks[i::3]) for n in VARIANTS + list(REGISTERED) for s in ("Tk", "Gk") for i in range(3)]  # fmt: skip


PARTS = ("ends", "starts", "background", "solutions", "where", "equations", "accepted")


# ------------------------------------------------------------------------------------ the report


def table(title, header, rows, width=24):
    print(f"\n### {title}")
    print("  " + " " * width + header)
    for label, *cells in rows:
        print("  " + f"{label:{width}s}" + " | ".join(cells))


def at_largest(x, where, form="{:+.1e} @{:.3g}"):
    i = int(np.nanargmax(np.abs(x)))
    return form.format(x[i], where[i])


def by_band(values, T, titles, column):
    i = COLUMNS.index(column)
    out = []
    for title, n, m in titles:
        d = (values[n] - values[m])[:, i]
        out.append([title] + [at_largest(d[(T >= a) & (T < b)], T[(T >= a) & (T < b)]) for _, a, b in BANDS])  # fmt: skip
    return out


def report(folder):
    with contextlib.redirect_stdout(io.StringIO()):
        for name in (FIRST, ORDER[5]):
            cosmology(name)
    data = {p: pickle.loads((folder / f"{p}.pickle").read_bytes()) for p in PARTS}
    z, T = redshifts()
    nodes = {n: q for n, q, _, _ in data["background"]}
    cuts = {n: q for n, _, _, q in data["background"]}
    values = {n: q for n, _, q, _ in data["background"]}
    flat = lambda part: [r for job in data[part] for r in job]
    heads = " | ".join(b[0] for b in BANDS)

    print("## Q1. The ends of the chain against the registered cosmologies")
    for n, m in REGISTERED.items():
        gap = np.abs(values[n] - values[m])[:, :3].max(axis=0)
        print(f"{n} less {m}: ln H {gap[0]:.1e}, wBackground {gap[1]:.1e}, wPerturbations {gap[2]:.1e}, at {N_Z} redshifts; grids of {nodes[n]} and {nodes[m]} nodes")  # fmt: skip
        r = sorted([q for q in flat("ends") if q[0] == n], key=lambda q: q[1])
        fraction = np.array([q[3:6] for q in r])
        for i, label in enumerate(("T", "T with the variant's hand-over", "G")):
            print(f"  {label}: median {np.median(fraction[:, i]):.1e}, largest {at_largest(fraction[:, i], K_ALL, '{:.1e} at k = {:.4g}')}; at K_PHASE " + " ".join(f"{fraction[list(K_ALL).index(k), i]:.1e}" for k in P.K_PHASE))  # fmt: skip

    print("\n  T from the grid's next node down in place of its first, and from the first node of the other's grid: fraction of the envelope")  # fmt: skip
    for n in REGISTERED:
        r = sorted([q for q in flat("starts") if q[0] == n], key=lambda q: q[1])
        one, two = np.array([q[2] for q in r]), np.array([q[3] for q in r])
        print(f"  {n}: next node, median {np.median(one):.1e}, largest {at_largest(one, K_ALL, '{:.1e} at k = {:.4g}')}; the other's grid starts elsewhere at {[(f'k = {q[1]:.4g}', f'{q[3]:.2e}', f'{q[4]:+.4f} in ln(1+z)', f'{q[5]:.3g} GeV') for q in r if q[3]]}")  # fmt: skip

    print("\n## Q2. The exact phase, 50 production k and the 49 between: junction, refused, deepest bisection (limit 6), largest condition number (limit 1e4)")  # fmt: skip
    tried = flat("accepted")
    for n in VARIANTS + list(REGISTERED):
        for s in ("Tk", "Gk"):
            r = [q for q in tried if q[:2] == (n, s)]
            bad = [(f"{q[2]:.4g}", q[3]) for q in r if q[3]]
            print(f"  {n:28s} {s} {sorted({q[6] for q in r})}: {len(bad)} of {len(r)} {bad or ''}; {max(q[4] for q in r)}; {max(q[5] for q in r):.1e}")  # fmt: skip

    print("\n## Q3. T on the exact phase against its own equation, fraction of the envelope: median and largest over the 50 production k; at k = " + " ".join(f"{k:.4g}" for k in P.K_PHASE))  # fmt: skip
    e = {(n, k): g for n, k, g in flat("equations")}
    for n in VARIANTS + list(REGISTERED):
        g = np.array([e[n, k] for k in P.KS])
        print(f"  {n:28s} {np.median(g):.1e}, {at_largest(g, P.KS, '{:.1e} @{:.3g}')}; " + " ".join(f"{e[n, k]:.1e}" for k in P.K_PHASE) + f"   {nodes[n]} nodes")  # fmt: skip

    print("\n## Q4, Q6, Q7, Q9, Q10, Q11. The background at fixed redshift. Each cell: the largest change, @ QCD_Cosmology's T [GeV] there")  # fmt: skip
    for column in COLUMNS[:5]:
        table(column, heads, by_band(values, T, ROWS, column))
    print("\n### wBackground less w_H, the w its own H implies")
    print("  " + " " * 28 + heads)
    for n in VARIANTS:
        d = values[n][:, 1] - values[n][:, 5]
        print(f"  {n:28s}" + " | ".join(at_largest(d[(T >= a) & (T < b)], T[(T >= a) & (T < b)]) for _, a, b in BANDS))  # fmt: skip
    print("  break points at z = " + "; ".join(f"{n}: {', '.join(f'{q:.4g}' for q in v)}" for n, v in cuts.items() if v and n in ORDER))  # fmt: skip

    # name -> (k, quantity, redshift): T's phase and ln amplitude, G's phase and ln amplitude
    raw = {(r[0], r[1]): r for r in flat("solutions")}
    failed = {q: r[3] for q, r in raw.items() if isinstance(r[3], str)}
    read = {len(r[2]) for r in raw.values()}
    v = {n: np.full((len(K_ALL), 4, 5), np.nan) for n in VARIANTS}
    exits = {n: np.full(len(K_ALL), np.nan) for n in VARIANTS}
    far = np.zeros(2)
    for (n, k), r in raw.items():
        if (n, k) in failed:
            continue
        i = list(K_ALL).index(k)
        out, off_T, off_G, z_exit = r[3]
        v[n][i], exits[n][i] = out, log1p(z_exit)
        far = np.maximum(far, [np.abs(off_T).max(), np.abs(off_G).max()])
    print(
        "\n## Q4, Q5, Q7, Q10, Q11. T and G at fixed redshift, over the 50 production k"
    )
    print(f"solutions that failed: {failed or 'none'}; redshifts read per k: {sorted(read)}")  # fmt: skip
    print(f"largest distance of any phase from k c_s tau - pi/2 (T) and from k tau (G): {far[0]:.2f}, {far[1]:.2f} rad")  # fmt: skip
    total = sum(v[n] - v[m] for _, n, m in STEPS) - (v[LAST] - v[FIRST])
    off = sum(values[n] - values[m] for _, n, m in STEPS) - (values[LAST] - values[FIRST])  # fmt: skip
    scale = np.max([np.abs(q) for q in v.values()], axis=0)
    print(f"sum of the steps less 'all, 0 to 5', largest: background {np.abs(off[:, :5]).max():.1e}; ln amplitudes {np.abs(total[:, 1::2]).max():.1e}; phases {np.abs(total[:, ::2]).max():.1e} rad, {np.abs(total[:, ::2] / scale[:, ::2]).max():.1e} of the phase")  # fmt: skip

    table("ln(1 + z) at horizon exit: median, largest @k", "", [[t, f"{np.median((exits[n] - exits[m])[K_50]):+.1e}", at_largest((exits[n] - exits[m])[K_50], P.KS)] for t, n, m in ROWS])  # fmt: skip
    for q, label in enumerate(("T: phase [rad]", "T: ln amplitude", "G: phase [rad]", "G: ln amplitude")):  # fmt: skip
        rows = []
        for t, n, m in ROWS:
            d = (v[n] - v[m])[K_50, q]
            rows.append([t] + [f"{np.median(d[:, j]):+.1e}, {at_largest(d[:, j], P.KS)}" for j in range(5)])  # fmt: skip
        table(f"{label}. Median, largest @k", " | ".join(Z_COLUMNS), rows)

    chosen = [STEPS[i] for i in (0, 2, 3, 5)] + [SUMS[1], OTHER_WAY[2]]
    print("\n### By k, at z = 1e8: change of ln|T| for steps 1a 2 3 5, their sum, 2e less 2 | " + ", ".join(P.SIDE) + " | Abe et al. | then of ln|G| for the first six")  # fmt: skip
    line = lambda rows, i, q: " ".join(f"{(v[n] - v[m])[i, q, 1]:+.1e}" for _, n, m in rows)  # fmt: skip
    for i, k in enumerate(K_ALL):
        print(f"  {k:9.4g}: " + " | ".join([line(chosen, i, 1), line(SETTINGS, i, 1), line(PAPER, i, 1), line(chosen, i, 3)]))  # fmt: skip
    print("\n### By k, at z = 1e8: change of T's phase [rad] for the same | of G's")
    for i, k in enumerate(K_ALL):
        print(f"  {k:9.4g}: " + " | ".join([line(chosen, i, 0), line(chosen, i, 2)]))
    w = {(n, k): q for n, k, q in data["where"] if k}
    print("\n### Where the construction moves ln|T|: the change so far, at QCD_Cosmology's T [GeV]")  # fmt: skip
    for n in P.SIDE:
        for k in sorted({k for _, k in w}):
            print(f"  {n:10s} k = {k:.4g}: " + ", ".join(f"{T:g}: {q - w[LAST, k][T]:+.1e}" for T, q in w[n, k].items() if T in w[LAST, k]))  # fmt: skip
    a, b = (np.array(q) for _, k, q in data["where"] if k is None)
    four = np.abs((v[ORDER[5]] - v[ORDER[4]])[:, 1]).max(axis=1)
    print("\n### Step 4, which changes nothing in H, T or G: its largest change of ln|T|, where T's first grid node differs and where it does not")  # fmt: skip
    print(f"  differs at {[(f'{k:.4g}', f'{x:.1e}') for k, x, y in zip(K_ALL, four, a != b) if y]}; elsewhere at most {four[a == b].max():.1e}")  # fmt: skip

    print("\n## Q8. Step 5 in ln|T| at z = 0.1, less (1/2) ln(g_rho/g_s) today")
    want = log(P.COLD["G_cold"] / P.COLD["Gs_cold"]) / 2
    c, units = cosmology(ORDER[5])
    at = redshift_at(c, units, 2e-3)
    inside = np.array([log(k / units.Mpc * (1 + at) / c.Hubble(at)) for k in K_ALL])
    step = (v[LAST] - v[ORDER[5]])[:, 1]
    less = step[:, 4] - want
    print(f"  expected {want:+.6f}; T = 2 MeV at z = {at:.4g}")
    for i in np.flatnonzero(inside < 3.8):
        print(f"  k = {K_ALL[i]:9.4g}, {inside[i]:+.2f} e-folds inside at 2 MeV: {step[i, 4]:+.6f}, off by {less[i]:+.1e}; at z = 1e8 {step[i, 1]:+.6f}")  # fmt: skip
    deep = inside > 3
    print(f"  more than 3 e-folds inside: {deep.sum()} k, largest departure {np.abs(less[deep]).max():.1e}; k > 1e7: {np.abs(less[K_ALL > 1e7]).max():.1e}; largest k off by more than 1e-3: {max(K_ALL[np.abs(less) > 1e-3], default=0):.4g}")  # fmt: skip

    print("\n## Q7 and Q10 as fractions of steps 2 and 3 together: largest over all k (T, G; at z = 0.1) or redshifts (ln H)")  # fmt: skip
    size = lambda n, m: [np.abs((values[n] - values[m])[:, 0]).max()] + [np.abs((v[n] - v[m])[K_50, q, 4]).max() for q in range(4)]  # fmt: skip
    base = size(*SUMS[0][1:])
    print(f"  {'':22s} ln H, T phase, ln|T|, G phase, ln|G|;  steps 2 + 3: " + " ".join(f"{q:.1e}" for q in base))  # fmt: skip
    for t, n, m in STEPS[2:4] + OTHER_WAY + SETTINGS:
        s = size(n, m)
        print(f"  {t:22s} " + " ".join(f"{a:.1e} ({a / b:.2f})" for a, b in zip(s, base)))  # fmt: skip


def main():
    source, folder, *parts = sys.argv[1:]
    folder = Path(folder)
    os.environ[P.FOLDER] = str(folder)
    parts = parts or [*PARTS, "report"]
    if not all((folder / f"{n}.json").exists() for n in ["published", "equal", *P.SIDE]):  # fmt: skip
        P.write_variants(source)
    for part in parts:
        if part == "report":
            report(folder)
            continue
        with get_context("spawn").Pool(WORKERS) as pool:
            found = pool.map(quiet, jobs(part), chunksize=1)
        (folder / f"{part}.pickle").write_bytes(pickle.dumps(found))


if __name__ == "__main__":
    main()
