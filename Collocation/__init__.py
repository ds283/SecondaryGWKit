"""
Collocation: Chebyshev primitives and the two solvers of Kummer's equation for an exact
non-oscillatory phase.

- ``chebyshev``: Lobatto nodes, the first-derivative matrix, Clenshaw-Curtis weights, Chebyshev
  coefficients, and the interpolant on an interval for evaluation and integration. The four
  functions of the first three moved here from ``AdaptiveLevin``, which imports them from here.
- ``kummer_collocation``: K_c, Chebyshev collocation with no boundary condition.
- ``kummer_ivp``: K, Kummer's equation as an initial-value problem, restarted across points.
- ``problem``: the problem's interface (``KummerProblem``), the refusal (``KummerSolveError``),
  and ``segments_between``.

**It imports only the standard library, numpy and scipy**, so that it can be lifted out of this
repository as it stands. ``Collocation/tests/test_import_boundary.py`` enforces this by reading
every module's imports.

**It knows nothing about a cosmology.** The problem is five functions of a variable t; the points
are a list of floats in t and the standoff a number. Every choice specific to a cosmology belongs
to the caller: the problem, the junction, the break points, the settings (degree, tolerances,
partition) and any cache of solutions.
"""

import importlib

# The public names, by the submodule that defines them. They are imported on first use
# (PEP 562), not here: AdaptiveLevin imports Collocation.chebyshev, and importing the solvers
# with it would add scipy.integrate (about 0.28 s measured with -X importtime) to every import of
# AdaptiveLevin.
_EXPORTS = {
    "chebyshev": (
        "cc_weights",
        "cc_weights_base",
        "chebyshev_coefficients",
        "chebyshev_interpolant",
        "lobatto_base",
        "lobatto_matrices",
    ),
    "kummer_collocation": (
        "AttemptRecord",
        "CollocationSolution",
        "StrictTest",
        "solve_collocation",
        "solve_segments",
    ),
    "kummer_ivp": ("KummerIVPResult", "integrate_kummer", "restart_across"),
    "problem": ("KummerProblem", "KummerSolveError", "segments_between"),
}
_WHERE = {name: module for module, names in _EXPORTS.items() for name in names}

__all__ = sorted(_WHERE)


def __getattr__(name):
    module = _WHERE.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f"{__name__}.{module}"), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
