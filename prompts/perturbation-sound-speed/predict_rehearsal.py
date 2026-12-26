"""
What prompt 02's two rehearsal builds will hold on the T side, worked out before they are run: the
source grid, the exit times, numerical T and its hand-over, and T's Liouville-Green rows, at the
builds' own wavenumbers and `zend`. `dump` is run once in each tree; `compare` reads the two. It calls
the functions production's Ray tasks call. No Ray, no datastore, under a minute each.

    PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python prompts/perturbation-sound-speed/predict_rehearsal.py dump FILE.npz
    PYTHONPATH=. ./venv/bin/python prompts/perturbation-sound-speed/predict_rehearsal.py compare BEFORE.npz AFTER.npz
"""

import contextlib
import hashlib
import io
import sys
from math import log1p
from multiprocessing import get_context
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "docs/handover/collocation-domain/scripts"))

Z_END = 250.0
K = {
    "LambdaCDM": tuple(np.logspace(5, 6, 3)),
    "QCD": tuple(np.logspace(np.log10(2e6), np.log10(3e8), 3)),
}


def model_on_the_rehearsal_grid(name):
    """p2_backgrounds.build_model, on the grid main.py builds for these k and this zend."""
    from unittest import mock

    import ComputeTargets.tests.wkb_reference as W
    import p2_backgrounds as p2

    from CosmologyModels.GenericEOS.QCD_Cosmology import QCD_Cosmology
    from CosmologyModels.LambdaCDM import LambdaCDM, Planck2018
    from Units import Mpc_units

    units = Mpc_units()
    cosmology = (
        LambdaCDM(store_id=0, units=units, params=Planck2018())
        if name == "LambdaCDM"
        else QCD_Cosmology(store_id=0, units=units, params=Planck2018(), max_z=1e20)
    )
    top = p2.exit_times(cosmology, units, max(K[name]))[2]["z_exit_suph_e5"]
    built = W.source_grid_redshifts

    def rehearsal(generation, z_init=None, cosmology=None):
        return built(
            generation, z_init=top, z_end=Z_END, cosmology=cosmology, k_inv_Mpc=K[name]
        )

    with mock.patch.object(W, "source_grid_redshifts", rehearsal):
        return p2.build_model(name)


def mode(args):
    name, k_inv = args
    with contextlib.redirect_stdout(io.StringIO()):
        return _mode(name, k_inv)


def _mode(name, k_inv):
    import p2_backgrounds as p2

    from ComputeTargets.TkNumericIntegration import RHS, TkNumericIntegration
    from ComputeTargets.TkWKBIntegration import Tk_WKB_payload
    from ComputeTargets.WKB_Tk import Tk_omegaEff_sq
    from config.defaults import (
        DEFAULT_TK_NUMERIC_ABS_TOLERANCE,
        DEFAULT_TK_NUMERIC_REL_TOLERANCE,
    )
    from Quadrature.integrators.numeric_with_phase_cut import numeric_with_phase_cut

    model, cosmology, units, grid = model_on_the_rehearsal_grid(name)
    kw, kx, exits = p2.exit_times(cosmology, units, k_inv)
    zs = grid.truncate(kx.z_exit_suph_e5, keep="lower").truncate(
        0.85 * kx.z_exit_subh_e6, keep="higher-include"
    )
    proxy = p2._Proxy(model)
    run = numeric_with_phase_cut._function(
        proxy,
        kx,
        zs.max,
        zs,
        initial_value=1.0,
        initial_deriv=0.0,
        RHS=RHS,
        omega_sq=Tk_omegaEff_sq,
        atol=DEFAULT_TK_NUMERIC_ABS_TOLERANCE,
        rtol=DEFAULT_TK_NUMERIC_REL_TOLERANCE,
        delta_logz=None,
        mode="stop",
        stop_search_window_z_begin=kx.z_exit_subh_e3,
        stop_search_window_z_end=kx.z_exit_subh_e6,
        task_label="predict",
        object_label="Tk(z)",
        warn_unresolved_osc=False,
        break_point_kind=TkNumericIntegration.BREAK_POINT_KIND,
    )
    z_init = kx.z_exit - run["stop_deltaz_subh"]
    sample = grid.truncate(min(kx.z_exit_subh_e3, z_init), keep="lower")
    wkb = Tk_WKB_payload(
        proxy, kx, z_init, float(run["stop_value"]), float(run["stop_deriv"]), sample
    )
    v = wkb["values"]
    z = np.array(sample.as_float_list())
    n = len(run["value_sample"])
    cs_tau = model.functions.cs_tau
    out = {
        "z_init": np.array(z_init),
        "stop efolds": np.array(np.log(kw.k * (1 + z_init) / model.functions.Hubble(z_init))),  # fmt: skip
        "numeric z": np.array(zs.as_float_list()[:n]),
        "numeric T": np.array(run["value_sample"], dtype=float),
        "WKB z": z,
        "WKB M": np.array([r["M"] for r in v]),
        "WKB phi": np.array([r["phi"] for r in v]),
        "WKB friction": np.array([r["friction"] for r in v]),
        "WKB cs2": np.array([model.functions.wPerturbations(x) for x in z]),
        "T_photon": np.array([model.functions.T_photon(x) / units.GeV for x in z]),
        "WKB lead": np.array([kw.k * float(cs_tau.delta(z_init, x)) for x in z]),
        "WKB T": np.array([r["T_WKB"] for r in v]),
        "piece": np.array([r["piece_index"] for r in v]),
    }
    out = {f"{name}/{k_inv:.4g}/{q}": x for q, x in out.items()}
    out[f"{name}/{k_inv:.4g}/exit times"] = np.array([exits[q] for q in sorted(exits)])
    out[f"{name}/grid"] = np.array(grid.as_float_list())
    return out


def dump(path):
    out = {}
    jobs = [(name, k) for name in K for k in K[name]]
    with get_context("spawn").Pool(6) as pool:
        for part in pool.imap_unordered(mode, jobs):
            out.update(part)
    np.savez(path, **out)


def compare(before, after):
    a, b = np.load(before), np.load(after)
    for name in K:
        g, h = a[f"{name}/grid"], b[f"{name}/grid"]
        digest = hashlib.sha256(g.tobytes()).hexdigest()[:8]
        same = g.tobytes() == h.tobytes()
        print(f"\n## {name}: grid {len(g)} nodes, {'identical' if same else 'DIFFERS'} ({digest})")  # fmt: skip
        if name == "LambdaCDM":
            keys = [q for q in a.files if q.startswith(name)]
            moved = [q for q in keys if a[q].tobytes() != b[q].tobytes()]
            print(f"{len(moved)} of {len(keys)} arrays differ {moved}")
        for k in K[name]:
            p = f"{name}/{k:.4g}/"
            A, B = ({q: d[p + q] for q in ("exit times", "z_init", "stop efolds", "numeric z", "numeric T", "WKB z", "WKB M", "WKB phi", "WKB friction", "WKB cs2", "T_photon", "WKB lead", "piece")} for d in (a, b))  # fmt: skip
            print(f"\nk = {k:.4g}/Mpc: exit times {'identical' if A['exit times'].tobytes() == B['exit times'].tobytes() else 'DIFFER'}")  # fmt: skip
            print(f"  hand-over z {A['z_init']:.6g} -> {B['z_init']:.6g} ({A['stop efolds']:.3f} -> {B['stop efolds']:.3f} e-folds inside)")  # fmt: skip
            print(f"  numerical rows {len(A['numeric z'])} -> {len(B['numeric z'])}, z the same: {np.array_equal(A['numeric z'], B['numeric z'])}; WKB rows {len(A['WKB z'])} -> {len(B['WKB z'])}; pieces {A['piece'].max() + 1} -> {B['piece'].max() + 1}")  # fmt: skip
            if name == "LambdaCDM":
                continue
            m = min(len(A["numeric T"]), len(B["numeric T"]))
            d = np.abs(A["numeric T"][:m] - B["numeric T"][:m])
            print(f"  numerical T: largest |change| {d.max():.2e} at z = {A['numeric z'][d.argmax()]:.3g}")  # fmt: skip
            both, i, j = np.intersect1d(A["WKB z"], B["WKB z"], return_indices=True)
            top, T = len(both) - 1, A["T_photon"][i]
            ratio = B["WKB M"][j] / A["WKB M"][i]
            # M goes as e^F / sqrt(c_s), from the hand-over's own value
            shape = np.exp(B["WKB friction"][j] - A["WKB friction"][i]) * (A["WKB cs2"][i] / B["WKB cs2"][j]) ** 0.25  # fmt: skip
            shape *= ratio[top] / shape[top]
            lead = B["WKB lead"][j] - A["WKB lead"][i]
            # theta = -k cs_tau.delta(z_init, z) + phi, both from each tree's own hand-over
            phase = -lead + B["WKB phi"][j] - A["WKB phi"][i]
            print("  T [GeV]    z         amplitude after/before - 1   phase after - before [rad]")  # fmt: skip
            for t in (T[top], 2e-2, 2e-3, 1e-4, 1e-5, T[0]):
                n = np.argmin(np.abs(np.log(T / t)))
                print(f"  {T[n]:.2e}   {both[n]:.2e}   {ratio[n] - 1:+.3e}   {phase[n]:+.5g}")  # fmt: skip
            print(f"  amplitude ratio against e^F / sqrt(c_s): largest relative difference {np.abs(ratio / shape - 1).max():.1e}")  # fmt: skip
        rows = []
        for d in (a, b):
            stop = [float(d[f"{name}/{k:.4g}/z_init"]) for k in K[name]]
            pairs = [(q, r) for q in range(3) for r in range(q, 3)]
            # QuadSource.py: down to HANDOVER_OVERLAP_NODES (2) below the first node under the earlier hand-over
            rows.append({(q, r): int(np.count_nonzero(g >= max(stop[q], stop[r])) + 3) for q, r in pairs})  # fmt: skip
        print(f"\nQuadSource rows, (q, r) by index: before {rows[0]}\n                               after  {rows[1]}; totals {sum(rows[0].values())} -> {sum(rows[1].values())}")  # fmt: skip


if __name__ == "__main__":
    {"dump": dump, "compare": compare}[sys.argv[1]](*sys.argv[2:])
