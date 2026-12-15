"""
Production's T path driven without Ray, for `handover` prompt 22's records: a
``TkWKBIntegration`` constructed as ``main.py`` constructs it, its ``compute()`` task run through
its plain function, ``store()`` through a fake-Ray stand-in (as
``ComputeTargets/tests/test_tk_wkb_phase.py``'s), and ``TkSourceFunctions`` on the stored object
with a numerical stand-in carrying today's numerical run.

``path="today"`` is the dispatch SHA's path (``WKB_phase_function`` with ``sector="Tk"``,
``friction=True``); ``path="new"`` is this prompt's (``Tk_WKB_payload``, on the exact phase).
"""

import importlib
import sys
import time
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import te_common as te  # noqa: E402

from ComputeTargets.TkSourceFunctions import TkSourceFunctions  # noqa: E402
from ComputeTargets.TkWKBIntegration import TkWKBIntegration  # noqa: E402

# the module itself: the package re-exports the class under the module's name
tk_module = importlib.import_module("ComputeTargets.TkWKBIntegration")


class FakeRay:
    @staticmethod
    def wait(refs, timeout=0):
        return list(refs), []

    @staticmethod
    def get(ref):
        return ref


class Solver:
    def __init__(self, label):
        self.label = label
        self.store_id = 1


class Labels(dict):
    def __missing__(self, key):
        return Solver(key)


class NumericValue:
    def __init__(self, z, T, Tprime):
        self.z = z
        self.T = T
        self.Tprime = Tprime


class NumericStandIn:
    """A ``TkNumericIntegration`` stand-in carrying today's numerical run (``p2h.numeric_run``),
    each sample on the grid's own redshift object."""

    def __init__(self, M, kx, today):
        by_z = {float(z.z): z for z in M["grid"]}
        self.values = [
            NumericValue(by_z[z], v, d)
            for z, v, d in zip(today["z"], today["val"], today["der"])
        ]
        self.z_exit = kx.z_exit
        self.stop_deltaz_subh = kx.z_exit - today["z_stop"]


def z_sample_of(M, kx, z_init):
    """``main.py``'s ``source_sample``: the grid truncated at min(z_e3, z_init)."""
    max_source = min(kx.z_exit_subh_e3, z_init)
    return M["grid"].truncate(max_source, keep="lower")


def tk_object(M, kx, today, path, phase=None):
    """The stored object and the wall of (compute + store); ``phase`` (new path only) is an
    ``ExactPhase`` to use in place of the cached one (Q10's sparse stop set)."""
    model = M["model"]
    proxy = te.p2._Proxy(model)
    z_init = today["z_stop"]
    z_sample = z_sample_of(M, kx, z_init)
    obj = TkWKBIntegration(
        payload=None,
        solver_labels=Labels(),
        model=proxy,
        k=kx,
        numeric_serial=1,
        z_init=z_init,
        T_init=today["v"],
        Tprime_init=today["vp"],
        z_sample=z_sample,
    )
    t0 = time.perf_counter()
    if path == "today":
        from ComputeTargets.WKB_Tk import Tk_d_ln_omegaEff_dz, Tk_omegaEff_sq
        from Quadrature.integrators.WKB_phase_function import WKB_phase_function

        payload = WKB_phase_function._function(
            proxy,
            kx,
            z_init,
            z_sample,
            sector="Tk",
            omega_sq=Tk_omegaEff_sq,
            d_ln_omega_dz=Tk_d_ln_omegaEff_dz,
            friction=True,
            task_label="p22",
            object_label="Tk(z)",
        )
    elif phase is None:
        payload = tk_module.Tk_WKB_payload(
            proxy, kx, z_init, today["v"], today["vp"], z_sample
        )
    else:
        # Q10's sparse stop set: the given solve served in place of the cached one, in this
        # script only (production has no way to take a solve from its caller)
        with mock.patch.object(
            tk_module, "cached_exact_phase", lambda *a, **kw: (phase, False)
        ):
            payload = tk_module.Tk_WKB_payload(
                proxy, kx, z_init, today["v"], today["vp"], z_sample
            )
    obj._compute_ref = payload
    with mock.patch.object(tk_module, "ray", FakeRay):
        assert obj.store() is True
    wall = time.perf_counter() - t0
    return obj, wall


def tk_functions(M, kw, kx, today, obj):
    t0 = time.perf_counter()
    f = TkSourceFunctions(M["model"], kw, NumericStandIn(M, kx, today), obj)
    return f, time.perf_counter() - t0
