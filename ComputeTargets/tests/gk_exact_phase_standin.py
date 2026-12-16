"""
Stand-ins for the Green's function on the exact phase (`handover` prompt 23 §2.9). No Ray, no store.

* ``const_w_model(w)``: prompt 21's ``exact_phase_standin.ConstWModel`` in the G sector (x = k tau),
  with ``z_sample``, the grid the adapter is solved on, as ``BackgroundModel`` carries it. Its exact
  G is ``analytic_Gk``'s constant-w Green's function.
* ``JumpModel``: prompt 22's discontinuous background (``tk_exact_phase_standin.JumpModel``) with
  G's wavenumber: w, epsilon and H jump at each declared point. Its reference is ``reference_G``: a
  tight numerical solve of G's equation (``GkNumericIntegration.RHS``, DOP853 at ``rtol`` 1e-13),
  split at each point with G and G' continuous, each piece integrated with the branch of the
  background it lies in. No closed form is used.
* ``run_G``: ``GkWKBIntegration`` constructed as ``main.py`` constructs it (seeded from a numeric
  parent, or pure WKB from ``z_source``), ``compute()``'s body (``Gk_WKB_payload``) and the shipped
  ``store()`` through a fake Ray; ``prepare_G`` stops short of ``store()``.
* ``g_functions``: the consumer, ``GkSourcePolicyData``'s functions, on stored objects read at one
  response redshift: ``assemble_GkSource_values``' own body (its rectifier included), then
  ``_create_functions``, as production builds them.
"""

import contextlib
import importlib
import io
from types import SimpleNamespace
from unittest import mock

from scipy.integrate import solve_ivp

from ComputeTargets.GkNumericIntegration import RHS as G_RHS
from ComputeTargets.GkSource import GkSource, assemble_GkSource_values
from ComputeTargets.GkSourcePolicyData import GkSourcePolicyData
from ComputeTargets.GkWKBIntegration import GkWKBIntegration
from ComputeTargets.analytic_Gk import compute_analytic_G, compute_analytic_Gprime
from ComputeTargets.tests import exact_phase_standin as es
from ComputeTargets.tests import tk_exact_phase_standin as ts
from CosmologyConcepts import redshift, redshift_array

#: the module, not the class the package re-exports under its name
GK_MODULE = importlib.import_module("ComputeTargets.GkWKBIntegration")

Exit, Proxy, FakeRay, Labels, log_mid = (
    ts.Exit,
    ts.Proxy,
    ts.FakeRay,
    ts.Labels,
    ts.log_mid,
)


def const_w_model(w, z_points=(), declare=True):
    m = es.ConstWModel("G", w, z_points=z_points, declare=declare)
    m.z_sample = m.z_nodes
    return m


def jump_model():
    return ts.JumpModel(sector="G")


def x_of(model, z):
    """x = k tau(z), from the model's own table."""
    return model.k * model.functions.tau(z)


def exact_G(model, z, z_source):
    """The constant-w G(z; z_source) and dG/dz (``analytic_Gk``), on the model's own tau."""
    f = model.functions
    tau_s, tau = model.tau_exact(z_source), model.tau_exact(z)
    G = compute_analytic_G(model.k, model.w, tau_s, tau, f.Hubble(z_source))
    Gp = compute_analytic_Gprime(
        model.k, model.w, tau_s, tau, f.Hubble(z_source), f.Hubble(z)
    )
    return G, Gp


def prepare_G(
    model, z_source, zs, z_init=None, G_init=0.0, Gprime_init=1.0, store_id=None, k=None
):
    """
    A ``GkWKBIntegration`` constructed as ``main.py`` constructs it -- seeded (``z_init`` given,
    with a numeric parent) or pure WKB (``z_init`` None, G = 0, G' = 1 at ``z_source``) -- with its
    compute reference set to a deferred ``Gk_WKB_payload`` call, and its exit time. Run
    ``store()`` under ``mock.patch.object(GK_MODULE, "ray", FakeRay)``: a refusal is then raised
    from inside it, where ``ray.get`` raises it in production.
    """
    kx = Exit(model, k=k)
    z_src = redshift(store_id=900001, z=float(z_source), is_source=True)
    obj = GkWKBIntegration(
        payload=None,
        solver_labels=Labels(),
        model=Proxy(model, store_id),
        k=kx,
        z_source=z_src,
        numeric_serial=None if z_init is None else 1,
        z_init=z_init,
        G_init=G_init,
        Gprime_init=Gprime_init,
        z_sample=ts.redshifts(zs),
    )
    proxy = obj._model_proxy
    anchor = float(z_source) if z_init is None else float(z_init)
    obj._compute_ref = lambda: GK_MODULE.Gk_WKB_payload(
        proxy, kx, anchor, G_init, Gprime_init, obj._z_sample
    )
    return obj, kx


def run_G(model, z_source, zs, **kwargs):
    """A stored ``GkWKBIntegration`` (module docstring) and its exit time."""
    obj, kx = prepare_G(model, z_source, zs, **kwargs)
    with mock.patch.object(GK_MODULE, "ray", FakeRay):
        assert obj.store() is True
    return obj, kx


def reference_G(model, k, z_init, G_init, Gprime_init, z_eval, rtol=1.0e-13):
    """
    G and G' at ``z_eval`` (all below ``z_init``) from a tight solve of G's equation, split at each
    of the model's points (``z_points``) with G and G' carried across unchanged, each piece with
    the branch of the background it lies in. Returns {z: (G, G')}.
    """
    sup = mock.Mock(notify_available=False)
    cuts = [z_init] + [z for z in getattr(model, "z_points", []) if z < z_init]
    cuts.append(min(z_eval))
    out = {}
    state = [G_init, Gprime_init]
    for za, zb in zip(cuts[:-1], cuts[1:]):
        branch_model = ts._BranchModel(model, 0.5 * (za + zb))
        pts = [z for z in z_eval if zb <= z <= za]
        sol = solve_ivp(
            lambda z, y: G_RHS(z, y, branch_model, k, sup),
            (za, zb),
            state,
            method="DOP853",
            rtol=rtol,
            atol=1.0e-300,
            t_eval=sorted(set(pts + [zb]), reverse=True),
        )
        assert sol.success, sol.message
        for z, G, Gp in zip(sol.t, sol.y[0], sol.y[1]):
            if z in pts and z not in out:
                out[float(z)] = (float(G), float(Gp))
        state = [float(sol.y[0][-1]), float(sol.y[1][-1])]
    return out


class _SourceProxy:
    def __init__(self, source):
        self._source = source

    def get(self):
        return self._source


class _Policy:
    """What ``GkSourcePolicyData`` reads of a ``GkSourcePolicy`` before ``functions``."""

    Levin_threshold = 1.0
    store_id = 1


def g_functions(model, objs, z_response, kx=None):
    """
    ``GkSourcePolicyData.functions`` on stored ``GkWKBIntegration`` objects, one per source, read
    at ``z_response`` (one of every object's samples): the values are assembled by
    ``assemble_GkSource_values``' own body, and the functions built as production builds them, of
    type "WKB". Returns (functions, source).
    """
    sources, WKB_data = [], {}
    for i, obj in enumerate(sorted(objs, key=lambda o: o.z_source.z)):
        v = next(v for v in obj.values if v.z.z == z_response)
        z_s = redshift(store_id=500 + i, z=obj.z_source.z, is_source=True)
        v._parent_serial = 700 + i
        v._z_source = z_s
        sources.append(z_s)
        WKB_data[z_s.store_id] = v
    kx = objs[0]._k_exit if kx is None else kx
    z_sample = redshift_array(sorted(sources, key=lambda z: -z.z))
    z_R = redshift(store_id=400, z=z_response, is_response=True)
    with contextlib.redirect_stdout(io.StringIO()):
        out = assemble_GkSource_values._function(kx, z_R, z_sample, {}, WKB_data)
    source = GkSource(
        payload=None,
        model=objs[0]._model_proxy,
        k=kx,
        z_response=z_R,
        z_sample=z_sample,
        parents=out["parents"],
    )
    source._values = out["values"]
    source._numeric_smallest_z = out["numeric_smallest_z"]
    source._primary_WKB_largest_z = out["primary_WKB_largest_z"]
    policy_data = GkSourcePolicyData(
        payload={
            "store_id": 1,
            "type": "WKB",
            "quality": "complete",
            "crossover_z": None,
            "Levin_z": None,
            "metadata": {},
        },
        source=_SourceProxy(source),
        policy=_Policy(),
        k=kx,
    )
    return policy_data.functions, source


__all__ = [
    "Exit",
    "FakeRay",
    "GK_MODULE",
    "Labels",
    "Proxy",
    "const_w_model",
    "exact_G",
    "g_functions",
    "jump_model",
    "log_mid",
    "prepare_G",
    "reference_G",
    "run_G",
    "x_of",
]
