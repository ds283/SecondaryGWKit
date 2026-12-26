"""
Prompt 01's Q1, Q2, Q3 and Q5: the switch of `wPerturbations` to dp/drho, measured on the production
classes of the tree it is run in. `dump` is run once in a tree without the switch and once in a tree
with it; `compare` reads the two. No Ray, no datastore. Each takes about a minute.

    PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python prompts/perturbation-sound-speed/measure_switch.py dump FILE.npz
    PYTHONPATH=. ./venv/bin/python prompts/perturbation-sound-speed/measure_switch.py compare BEFORE.npz AFTER.npz

Q4 is docs/one-loop-planning/accuracy_t_start.py, run in both trees.

Array names are <part>/<quantity>. MAY_MOVE lists the only quantities that c_s^2 enters; `compare` counts
every other array that is not bit-identical.
"""

import contextlib
import io
import sys
from math import exp, expm1, log, log1p, sqrt
from multiprocessing import get_context
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "docs/handover/collocation-domain/scripts"))

K_Q5 = (5e5, 1e6, 2e6, 3e6, 5e6, 1e7)
T_END_GEV = 0.02
STARTS = (5, 11)

MAY_MOVE = {
    "QCD background/" + n
    for n in (
        "wPerturbations_sample",
        "d_wPerturbations_dz_sample",
        "d2_wPerturbations_dz2_sample",
        "cs_tau_hi_sample",
        "cs_tau_lo_sample",
        "friction_F_sample",
    )
} | {"QCD functions/wPerturbations"}


def cosmology(name):
    from CosmologyModels.GenericEOS.QCD_Cosmology import QCD_Cosmology
    from CosmologyModels.LambdaCDM import LambdaCDM, Planck2018
    from Units import Mpc_units

    units = Mpc_units()
    if name == "LambdaCDM":
        return LambdaCDM(store_id=0, units=units, params=Planck2018())
    return QCD_Cosmology(store_id=0, units=units, params=Planck2018(), max_z=1e20)


def anchor(name):
    from ComputeTargets.tests import wkb_reference as W

    return W.PRODUCTION_Z_INIT_QCD if name == "QCD" else W.PRODUCTION_Z_INIT


def temperatures():
    """T in GeV: dense in log T, with the floats either side of every declared break."""
    from CosmologyModels.GenericEOS.QCD_EOS import QCD_EOS
    from Units import Mpc_units

    T = [np.geomspace(1e-6, 1e17, 40001)]
    for b in QCD_EOS(Mpc_units()).break_temperatures_GeV:
        T.append(b * (1 + np.array([-1e-9, -1e-12, -1e-15, 0, 1e-15, 1e-12, 1e-9])))
    return np.sort(np.concatenate(T))


def eos_part():
    from CosmologyModels.GenericEOS.QCD_EOS import QCD_EOS
    from Units import Mpc_units

    units = Mpc_units()
    eos, T = QCD_EOS(units), temperatures()
    return {n: np.array([getattr(eos, n)(t * units.GeV) for t in T]) for n in ("G", "Gs", "w")}  # fmt: skip


def grid_part(name):
    from ComputeTargets.tests.wkb_reference import SOURCE_GRID_V2, source_grid

    return {
        "production source grid": source_grid(
            SOURCE_GRID_V2, z_init=anchor(name), cosmology=cosmology(name)
        ).z_values
    }


def background_part(name):
    from ComputeTargets.BackgroundModel import compute_background
    from ComputeTargets.tests.wkb_reference import (
        SOURCE_GRID_V2,
        source_grid,
        to_redshift_array,
    )

    c = cosmology(name)
    grid = source_grid(SOURCE_GRID_V2, z_init=anchor(name), cosmology=c).z_values
    payload = compute_background._function(c, to_redshift_array(grid))
    return {
        k: np.array(v, dtype=float)
        for k, v in payload.items()
        if k.endswith("_sample") and v is not None
    }


def functions_part(name):
    """The cosmology's own functions between the grid's nodes, and its declared break points."""
    c = cosmology(name)
    z = np.expm1(np.linspace(log1p(0.1), log1p(1e18), 20001))
    out = {
        f: np.array([getattr(c, f)(float(v)) for v in z])
        for f in ("Hubble", "rho", "T_photon", "wBackground", "wPerturbations")
    }
    out["z"] = z
    if hasattr(c, "integration_break_points"):
        for kind in ("all", "discontinuity"):
            out[f"break points, {kind}"] = np.asarray(
                c.integration_break_points(0.1, 1e18, kind=kind)
            )
    return out


def increments_part(name):
    """Largest relative error of a production increment at Gauss order 4, against order 10 (Q3)."""
    from ComputeTargets.BackgroundModel import _cosmology_break_points
    from ComputeTargets.tests.wkb_reference import SOURCE_GRID_V2, source_grid

    c = cosmology(name)
    z = source_grid(SOURCE_GRID_V2, z_init=anchor(name), cosmology=c).z_values
    cuts = _cosmology_break_points(c, float(z.min()), float(z.max()))
    edges = np.unique(np.concatenate([np.log1p(z), cuts]))
    out = {}
    worst = {"cs_tau": (0.0, 0.0), "friction_F": (0.0, 0.0)}
    rules = [np.polynomial.legendre.leggauss(n) for n in (4, 10)]
    for a, b in zip(edges[:-1], edges[1:]):
        if b - a < 1e-9:
            continue
        sums = {"cs_tau": [], "friction_F": []}
        for x, w in rules:
            u = 0.5 * (a + b) + 0.5 * (b - a) * x
            cs2 = np.array([c.wPerturbations(expm1(v)) for v in u])
            H = np.array([c.Hubble(expm1(v)) for v in u])
            sums["cs_tau"].append(w @ (np.sqrt(cs2) * np.exp(u) / H))
            sums["friction_F"].append(w @ (1.5 * (1 + cs2)))
        for n, (s4, s10) in sums.items():
            worst[n] = max(worst[n], (abs(s4 / s10 - 1), expm1(a)))
    for n, v in worst.items():
        out[n] = np.array(v)
    return out


def transfer_part(chunk):
    """
    Amplitude and phase of T at T_END_GEV on the production background model and right-hand side, from
    each of STARTS e-folds outside (Q5). Tolerances are tight, so that only c_s^2 differs. The phase is
    measure_fit_mismatch.py's: arg(T, -(dT/dN)/omega) with omega = c_s k(1+z)/H.
    """
    import ComputeTargets.tests.wkb_reference as W
    import p2_backgrounds as p2
    from scipy.integrate import solve_ivp
    from scipy.optimize import brentq

    from ComputeTargets.BackgroundModel import _cosmology_break_points

    built = W.source_grid_redshifts

    def raised(generation, z_init=W.PRODUCTION_Z_INIT, **kw):
        return built(generation, z_init=z_init * exp(7), **kw)

    with mock.patch.object(W, "source_grid_redshifts", raised):
        model, c, units, _ = p2.build_model("QCD")
    f = model.functions
    u1 = brentq(lambda u: log(c.T_photon(expm1(u)) / units.GeV / T_END_GEV), 20, 35)
    z1 = expm1(u1)

    out = {}
    for k_inv in K_Q5[chunk::3]:
        k = k_inv / units.Mpc

        def depth(u, k=k):
            return log(k) + u - log(c.Hubble(expm1(u)))

        def rhs(N, y, k=k):
            z = expm1(-N)
            cs2, eps = f.wPerturbations(z), f.epsilon(z)
            y_sq = (k * (1 + z) / f.Hubble(z)) ** 2
            return [
                y[1],
                -(4 - eps + 3 * cs2) * y[1]
                - (3 * (1 + cs2) - 2 * eps + cs2 * y_sq) * y[0],
            ]

        for n in STARTS:
            u0 = brentq(lambda u: depth(u) + n, u1, 45)
            # the declared breaks, as edges: the solve never steps across one
            cuts = sorted(_cosmology_break_points(c, z1, expm1(u0)), reverse=True)
            edges = [u0] + [float(u) for u in cuts if u1 < u < u0] + [u1]
            y = [1.0, 0.0]
            for a, b in zip(edges[:-1], edges[1:]):
                y = solve_ivp(
                    rhs, (-a, -b), y, method="DOP853", rtol=1e-10, atol=1e-13
                ).y[:, -1]
            omega = sqrt(f.wPerturbations(z1)) * exp(depth(u1))
            q = -y[1] / omega
            out[f"{k_inv:.0e} from {n}"] = np.array(
                [sqrt(y[0] ** 2 + q * q), np.arctan2(q, y[0])]
            )
    return out


JOBS = (
    ("EOS", eos_part, ()),
    ("LambdaCDM background", background_part, ("LambdaCDM",)),
    ("QCD background", background_part, ("QCD",)),
    ("LambdaCDM functions", functions_part, ("LambdaCDM",)),
    ("QCD functions", functions_part, ("QCD",)),
    ("LambdaCDM grid", grid_part, ("LambdaCDM",)),
    ("QCD grid", grid_part, ("QCD",)),
    ("QCD increments", increments_part, ("QCD",)),
    ("T", transfer_part, (0,)),
    ("T", transfer_part, (1,)),
    ("T", transfer_part, (2,)),
)


def run(i):
    label, part, args = JOBS[i]
    with contextlib.redirect_stdout(io.StringIO()):
        return {f"{label}/{k}": v for k, v in part(*args).items()}


def dump(path):
    out = {}
    with get_context("spawn").Pool(6) as pool:
        for part in pool.imap_unordered(run, range(len(JOBS))):
            out.update(part)
    np.savez(path, **out)
    print(f"{len(out)} arrays -> {path}")


def compare(before, after):
    a, b = np.load(before), np.load(after)
    assert set(a.files) == set(b.files), set(a.files) ^ set(b.files)
    measured = [n for n in a.files if n.split("/")[0] in ("QCD increments", "T")]
    held = sorted(set(a.files) - MAY_MOVE - set(measured))

    print("## Q1. Bit for bit, before against after\n")
    differ = 0
    for n in held:
        same = a[n].shape == b[n].shape and a[n].tobytes() == b[n].tobytes()
        differ += not same
        print(f"{'identical' if same else 'DIFFERS  '}  {a[n].size:6d}  {n}")
    print(f"\n{differ} of {len(held)} arrays differ. Allowed to move:")
    for n in sorted(MAY_MOVE):
        moved = np.count_nonzero(a[n] != b[n]) if a[n].shape == b[n].shape else "all"
        print(f"  {moved} of {a[n].size}  {n}")

    from CosmologyModels.GenericEOS.QCD_EOS import QCD_EOS
    from Units import Mpc_units

    print("\n## Q2. c_s^2\n")
    units = Mpc_units()
    eos, T = QCD_EOS(units), temperatures()
    w = a["EOS/w"]
    if hasattr(eos, "cs2"):
        cs2 = np.array([eos.cs2(t * units.GeV) for t in T])
        for label, s in (("T >= 2 MeV", T >= 2e-3), ("T < 2 MeV", T < 2e-3)):
            s = s & (T <= QCD_EOS.T_HI)
            i = np.flatnonzero(s)[np.argmax(np.abs((cs2 - w)[s]))]
            print(f"{label}: largest |change| {abs(cs2[i] - w[i]):.4f}, {w[i]:.4f} -> {cs2[i]:.4f}, at {T[i]:.4g} GeV")  # fmt: skip
        i = np.argmin(cs2)
        print(f"least c_s^2: {w.min():.4f} at {T[np.argmin(w)]:.4f} GeV -> {cs2[i]:.4f} at {T[i]:.4f} GeV")  # fmt: skip
        J = QCD_EOS.T_120_MEV
        for label, f in (("before", eos.w), ("after", eos.cs2)):
            lo, hi = (f(J * (1 + s * 1e-12) * units.GeV) for s in (-1, 1))
            print(f"step at 0.12 GeV, {label}: {lo:.6f} -> {hi:.6f} ({hi - lo:+.2e})")
    n = "QCD functions/wPerturbations"
    i = np.argmax(np.abs(b[n] - a[n]))
    print(
        f"wPerturbations(z): largest |change| {abs(b[n] - a[n])[i]:.4f} at T = {a['QCD functions/T_photon'][i] / units.GeV:.4g} GeV"
    )

    print("\n## Q3. Largest relative increment error at order 4, against order 10\n")
    for n in ("cs_tau", "friction_F"):
        x, y = a[f"QCD increments/{n}"], b[f"QCD increments/{n}"]
        print(f"{n}: before {x[0]:.2e} (z = {x[1]:.3g}), after {y[0]:.2e} (z = {y[1]:.3g})")  # fmt: skip

    print(f"\n## Q5. T at {T_END_GEV} GeV\n")
    print("| k [1/Mpc] | start, e-folds outside | amplitude before/after - 1 | phase before - after [rad] |\n|---|---|---|---|")  # fmt: skip
    for n in STARTS[::-1]:
        for k in K_Q5:
            x, y = a[f"T/{k:.0e} from {n}"], b[f"T/{k:.0e} from {n}"]
            d = (x[1] - y[1] + np.pi) % (2 * np.pi) - np.pi
            print(f"| {k:.0e} | {n} | {x[0] / y[0] - 1:+.2e} | {d:+.4f} |")


if __name__ == "__main__":
    {"dump": dump, "compare": compare}[sys.argv[1]](*sys.argv[2:])
