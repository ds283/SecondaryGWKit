"""
handover prompt 28, Part A (§1): one (model, k) cell -- the candidate stops of production's
numerical T on production's models, and at each stop the source spline f, the numerical T and its
consumer spline, and the exact representation and its consumer splines. `state/terms.md` §A holds
the definitions this file implements; nothing here is judged.

**The route** is prompt 17's and prompt 22's, offline: the models from
`p2_backgrounds.model_bundle` (LambdaCDM on its version-2 grid, QCD_Cosmology on its own),
`p2_backgrounds.exit_times`, `p2_backgrounds._Proxy` for the model proxy, and every production
object driven as `te_prod.py` drives it: the task body's payload assigned to `_compute_ref`, and the
object's own `store()` run with the module's `ray` replaced by a pass-through (`FakeRay`). The
objects are production's: `numeric_with_phase_cut` (undecorated), `TkNumericIntegration`,
`compute_quad_source` and `QuadSource` (whose `functions` is `QuadSourceFunctions`' spline),
`Tk_WKB_payload` and `TkWKBIntegration`, `TkSourceFunctions`, `cached_exact_phase`.

**The one production behaviour stood in for** (prompt 28 §0.1): `TkWKBIntegration`'s constructor
and `Tk_WKB_payload` are given `ExitAtStop`, which forwards every attribute of the real exit-time
object except `z_exit_subh_e3`, which is max(z_e3, z_init) -- the user's decision of 2026-12-18:
the prompt's min(z_e3, z_init) leaves the guard at `TkWKBIntegration.py:522` in place for a stop
above z_e3 (measured: LambdaCDM k = 2e6, its two stops above z_e3 refused). The Liouville-Green
row's samples are the grid's nodes below z_init (`main.py:1599` with its top as §0.1 gives it).

**Per (model, k):**
1. The numerical T at three levels (`LEVELS`), each by `numeric_with_phase_cut._function` as
   `numeric_T_stop` sets it up, and each replicated (`replicate`) by the same integrator call with
   the dense solution kept: production returns samples only. The replica's samples are required to
   equal the production call's bit for bit, and `find_phase_extremum` on the replica to reproduce
   the production call's stop bit for bit, so the replica's dense solution is production's own.
2. Today's stop (window [z_e3, z_e6]) against `numeric_T_stop` (bit for bit) and prompt 17's
   json (full precision) and table (printed figures).
3. **The maxima** (production's route, §1.2): `numeric_with_phase_cut` at production's tolerances
   with `stop_search_window_z_begin` at z_e2; then at a quarter cycle of T's phase below each stop
   found (`QUARTER_CYCLE`), until the stop falls below z_e4. The maximum today's window finds is
   taken from today's window (it is production's stop), the others from the walk.
4. **The minima**, "not reachable by today's search": `find_phase_extremum` on -T over the tight
   level's dense solution, walked the same way; their (T, T') from the production level's dense
   solution there.
5. The exact phase (`cached_exact_phase`, production's solve), K re-solved at `K_TOL_TIGHT` in this
   process only (`build_exact_phase` under a patch of the module constant: uncached), K re-run with
   its accepted steps recorded (`integrate_kummer(..., record_steps=True)`, its states required to
   equal the solve's bit for bit), and K_c at its three other settings for delta_j.

**Per stop:** the readings (a)-(d) of terms.md §A, with the reference's own error (tight against
tightest) beside every figure.

Usage:

    python -B d28_prod.py --cell MODEL K_INV --out PATH.json [--offlist]

`--offlist` (tests) refuses a k among production's 50; without it the k must be one of the 50,
which only the registered driver runs. Writes one record and exits 0, or a `raised` record and
exits 3. No Ray, no datastore, no lock.
"""

import argparse
import importlib
import json
import sys
import time
import traceback
import warnings
from math import ceil, cos, exp, expm1, hypot, log, log1p, pi, sin, sqrt
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import d28_common as C  # noqa: E402
from d28_common import ExitAtStop  # noqa: E402,F401

REPO = C.REPO
P17_SCRIPTS = REPO / "docs" / "handover" / "collocation-domain" / "scripts"
P17_JSON = (
    REPO / "docs" / "handover" / "collocation-domain" / "out" / "p2_backgrounds.json"
)
P17_DOC = REPO / "docs" / "handover" / "COLLOCATION-DOMAIN.md"
sys.path.insert(0, str(P17_SCRIPTS))

import numpy as np  # noqa: E402
from numpy.polynomial import chebyshev as npcheb  # noqa: E402
from scipy.integrate import solve_ivp  # noqa: E402

import p2_backgrounds as p2  # noqa: E402

from Collocation.kummer_collocation import solve_collocation  # noqa: E402
from Collocation.kummer_ivp import integrate_kummer  # noqa: E402
from ComputeTargets.BackgroundModel import (  # noqa: E402
    BREAK_POINT_ALL,
    BREAK_POINT_DISCONTINUITY,
    _cosmology_break_points,
)
from ComputeTargets.QuadSource import (  # noqa: E402
    QuadSource,
    compute_quad_source,
    source_function,
)
from ComputeTargets.TkNumericIntegration import RHS, TkNumericIntegration  # noqa: E402
from ComputeTargets.TkSourceFunctions import TkSourceFunctions  # noqa: E402
from ComputeTargets.TkWKBIntegration import TkWKBIntegration  # noqa: E402
from ComputeTargets.WKB_Tk import Tk_d_ln_omegaEff_dz, Tk_omegaEff_sq  # noqa: E402
from ComputeTargets.handover import (  # noqa: E402
    HANDOVER_OVERLAP_NODES,
    handover_switch_node,
)
from LiouvilleGreen.integration_tools import find_phase_extremum  # noqa: E402
from MetadataConcepts.tolerance import tolerance  # noqa: E402
from Quadrature.integrators.numeric_with_phase_cut import (  # noqa: E402
    _solve_segmented,
    declared_discontinuities_in_z,
    numeric_with_phase_cut,
)
from Quadrature.supervisors.numeric import NumericIntegrationSupervisor  # noqa: E402
from config.defaults import (  # noqa: E402
    DEFAULT_FLOAT_PRECISION,
    DEFAULT_TK_NUMERIC_ABS_TOLERANCE,
    DEFAULT_TK_NUMERIC_REL_TOLERANCE,
)

xp = importlib.import_module("ComputeTargets.exact_phase")
tk_module = importlib.import_module("ComputeTargets.TkWKBIntegration")
tn_module = importlib.import_module("ComputeTargets.TkNumericIntegration")
qs_module = importlib.import_module("ComputeTargets.QuadSource")

SCRIPT = Path(__file__).resolve()
SCRIPT_SHA256 = C.sha256_of(SCRIPT)

#: hybrid-phase/terms.md §2's three levels of the numerical T (atol, rtol)
LEVELS = {
    "prod": (1.0e-13, 3.0e-11),
    "tight": (1.0e-15, 3.0e-13),
    "tightest": (1.0e-16, 3.0e-14),
}
assert LEVELS["prod"] == (
    DEFAULT_TK_NUMERIC_ABS_TOLERANCE,
    DEFAULT_TK_NUMERIC_REL_TOLERANCE,
), "production's T tolerances have moved"

#: the next window starts this far below a stop, in T's phase (terms.md §A.1)
QUARTER_CYCLE = 0.5 * pi

#: K's tighter tolerance for its own error at the stop (§1.3 (c))
K_TOL_TIGHT = 1.0e-13

#: K_c's four settings (degree, tol) for delta_j (hybrid-phase/terms.md §3.2)
KC_SETTINGS = ((24, 1.0e-10), (24, 1.0e-11), (32, 1.0e-10), (32, 1.0e-11))

#: prompt 18's self-fit (hybrid.fit_2theta): degree of the smooth part, and its minimum points
FIT_DEGREE = 20
FIT_MIN_POINTS = FIT_DEGREE + 1 + 2 + 10

#: the admixture's window holds at least this many cycles of theta (terms.md §A.3 (c)): a degree-20
#: Chebyshev absorbs a 2 theta term over a window of a cycle or two (measured off the 50 k)
ADM_MIN_CYCLES = 4

#: the bar (prompt 18 §5.3)
BAR_FACTOR = 10.0

#: the envelope's window, in T's phase x = k cs_tau, either side of the reading (terms.md §A.2)
ENV_HALF_WIDTH = 0.5 * pi

#: the fine set the envelope is taken on: per numerical interval, max(ENV_MIN_SUB, ceil(ENV_PER_RAD
#: x the interval's radians of T)) points uniform in log(1+z)
ENV_MIN_SUB = 4
ENV_PER_RAD = 4.0

#: the fixture's grid (test_tk_source_functions.PRODUCTION_SAMPLES_PER_LOG10Z), for the bridge
FIXTURE_SAMPLES_PER_LOG10Z = 100
FIXTURE_B = (0.0, 0.2)


# ---------------------------------------------------------------------------------------------
# transport stand-ins of te_prod.py's route (no production behaviour)
# ---------------------------------------------------------------------------------------------


class FakeRay:
    """te_prod.FakeRay: the payload is already computed; wait and get pass it through."""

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


# ---------------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------------


def log_mid(za: float, zb: float) -> float:
    return expm1(0.5 * (log1p(za) + log1p(zb)))


def efolds_subh(model, k: float, z: float) -> float:
    """log k/(aH) = log((1+z) k/H), as production's diagnostics form it."""
    return log((1.0 + z) * k / model.functions.Hubble(z))


def fit_2theta(ts, ys, thetas, degree=FIT_DEGREE, min_points=FIT_MIN_POINTS):
    """
    Prompt 18's self-fit, `docs/handover/hybrid-breakpoints/scripts/from_18/hybrid.fit_2theta`,
    copied line for line (importing it would put prompt 18's copies of prompt 17's scripts on the
    path beside the originals this file imports): least squares y(t) = sum_j c_j T_j(s(t)) +
    a cos 2 theta + b sin 2 theta, s mapping the window to [-1, 1]. Returns (hypot(a, b), rms
    residual, points), or (None, None, points) with fewer than min_points.
    """
    ts = np.asarray(ts, dtype=float)
    ys = np.asarray(ys, dtype=float)
    th = np.asarray(thetas, dtype=float)
    n = len(ts)
    if n < min_points or not np.all(np.isfinite(ys)):
        return None, None, n
    lo, hi = float(np.min(ts)), float(np.max(ts))
    if hi <= lo:
        return None, None, n
    s = (2.0 * ts - (lo + hi)) / (hi - lo)
    cols = [npcheb.chebval(s, [0.0] * j + [1.0]) for j in range(degree + 1)]
    cols += [np.cos(2.0 * th), np.sin(2.0 * th)]
    M = np.stack(cols, axis=1)
    scale = np.max(np.abs(M), axis=0)
    scale[scale == 0] = 1.0
    coef, *_ = np.linalg.lstsq(M / scale, ys, rcond=None)
    resid = ys - (M / scale) @ coef
    coef = coef / scale
    return float(hypot(coef[-2], coef[-1])), float(np.sqrt(np.mean(resid**2))), n


def worst(rows, key, where=None):
    """The largest rows[i][key] (with its z), over the rows passing `where`."""
    best = None
    for r in rows:
        if where is not None and not where(r):
            continue
        v = r[key]
        if v is None:
            continue
        if best is None or v > best["value"]:
            best = {"value": v, "z": r["z"], "kind": r["kind"]}
    return best


# ---------------------------------------------------------------------------------------------
# the numerical T
# ---------------------------------------------------------------------------------------------


def numeric_grid(M, kx):
    """main.py:1372-1374's sample set (p2_backgrounds.numeric_T_stop's)."""
    return (
        M["grid"]
        .truncate(kx.z_exit_suph_e5, keep="lower")
        .truncate(0.85 * kx.z_exit_subh_e6, keep="higher-include")
    )


def production_call(M, proxy, kx, zs, level, begin):
    """numeric_with_phase_cut._function as numeric_T_stop sets it up, at a level and window."""
    atol, rtol = LEVELS[level]
    t0 = time.perf_counter()
    out = numeric_with_phase_cut._function(
        proxy,
        kx,
        zs.max,
        zs,
        initial_value=1.0,
        initial_deriv=0.0,
        RHS=RHS,
        omega_sq=Tk_omegaEff_sq,
        atol=atol,
        rtol=rtol,
        delta_logz=None,
        mode="stop",
        stop_search_window_z_begin=begin,
        stop_search_window_z_end=kx.z_exit_subh_e6,
        task_label="p28",
        object_label="Tk(z)",
        warn_unresolved_osc=False,
        break_point_kind=TkNumericIntegration.BREAK_POINT_KIND,
    )
    return out, time.perf_counter() - t0


class Replica:
    """
    The production call's integration, made again with the same integrator, arguments and
    terminal event, keeping SciPy's dense solution (`sol.sol`, or `_solve_segmented`'s composite
    on a model that declares break points): the dense evaluation of a level between nodes.
    """

    def __init__(self, M, kx, zs, level):
        model = M["model"]
        atol, rtol = LEVELS[level]
        k_w = kx.k
        k_float = k_w.k
        z_init = zs.max
        z_min = float(zs.min)
        end = kx.z_exit_subh_e6
        break_z = declared_discontinuities_in_z(
            model, z_min, z_init.z, kind=TkNumericIntegration.BREAK_POINT_KIND
        )

        def stop_event(z, state, model, k_float, supervisor):
            return z - end + DEFAULT_FLOAT_PRECISION

        stop_event.terminal = True
        t0 = time.perf_counter()
        with NumericIntegrationSupervisor(
            k_w, z_init, zs.min, "Tk(z)", delta_logz=None
        ) as supervisor:
            args = (model, k_float, supervisor)
            if len(break_z) == 0:
                sol = solve_ivp(
                    RHS,
                    method="DOP853",
                    t_span=(z_init.z, z_min),
                    y0=[1.0, 0.0],
                    t_eval=zs.as_float_list(),
                    events=[stop_event],
                    dense_output=True,
                    atol=atol,
                    rtol=rtol,
                    args=args,
                )
            else:
                sol = _solve_segmented(
                    RHS,
                    z_init.z,
                    z_min,
                    zs.as_float_list(),
                    [1.0, 0.0],
                    break_z,
                    [stop_event],
                    True,
                    atol,
                    rtol,
                    args,
                    "p28-replica",
                    k_w.k_inv_Mpc,
                )
        self.wall = time.perf_counter() - t0
        self.level = level
        self.segmented = len(break_z) > 0
        self.dense = sol.sol
        self.z = [float(v) for v in sol.t]
        self.T = [float(v) for v in sol.y[0]]
        self.Tp = [float(v) for v in sol.y[1]]
        self.by_z = {z: (T, Tp) for z, T, Tp in zip(self.z, self.T, self.Tp)}
        self.nfev = int(sol.nfev)

    def at(self, z: float):
        """(T, T') at a node from the samples, elsewhere from the dense solution."""
        hit = self.by_z.get(z)
        if hit is not None:
            return hit
        s = self.dense(z)
        return float(s[0]), float(s[1])


def same_samples(out, rep) -> bool:
    return (
        np.array_equal(np.asarray(out["value_sample"], dtype=float), np.asarray(rep.T))
        and np.array_equal(
            np.asarray(out["deriv_sample"], dtype=float), np.asarray(rep.Tp)
        )
        and len(rep.z) == len(out["value_sample"])
    )


def omega_T(model, k, z) -> float:
    return sqrt(Tk_omegaEff_sq(model, k, z))


# ---------------------------------------------------------------------------------------------
# the stops
# ---------------------------------------------------------------------------------------------


def stop_of(kx, out) -> float:
    """main.py's z_init: z_exit - stop_deltaz_subh."""
    return kx.z_exit - out["stop_deltaz_subh"]


def maxima(M, proxy, kx, zs, k, rep_prod):
    """§1.2's walk at production's tolerances, from z_e2 down to the first stop below z_e4."""
    model = M["model"]
    z_e2, z_e4 = kx.z_exit_subh_e2, kx.z_exit_subh_e4
    found, calls = [], []
    begin = z_e2
    while True:
        out, wall = production_call(M, proxy, kx, zs, "prod", begin)
        z = stop_of(kx, out)
        calls.append(
            {
                "begin": begin,
                "z": z,
                "wall": wall,
                "samples_equal_replica": same_samples(out, rep_prod),
            }
        )
        found.append({"begin": begin, "z": z, "out": out})
        if z < z_e4:
            break
        begin = z - QUARTER_CYCLE / omega_T(model, k, z)
    return found, calls


def minima(M, kx, k, rep_tight, rep_prod):
    """§1.2's minima: find_phase_extremum on -T over the tight dense solution."""
    model = M["model"]
    z_e2, z_e4, z_e6 = kx.z_exit_subh_e2, kx.z_exit_subh_e4, kx.z_exit_subh_e6

    def neg(z):
        s = rep_tight.dense(z)
        return [-s[0], -s[1]]

    out = []
    begin = z_e2
    while True:
        p = find_phase_extremum(
            neg,
            start_z=begin,
            stop_z=z_e6,
            value_index=0,
            deriv_index=1,
            omega_sq=lambda z: Tk_omegaEff_sq(model, k, z),
        )
        z_root = float(p["z"])
        stop_deltaz = kx.z_exit - z_root
        z = kx.z_exit - stop_deltaz
        if z_root < z_e4:
            out.append({"z": z, "root": z_root, "beyond": True})
            break
        T, Tp = rep_prod.at(z)
        out.append(
            {
                "z": z,
                "root": z_root,
                "stop_deltaz_subh": stop_deltaz,
                "T": T,
                "Tprime": Tp,
                "T_tight": float(rep_tight.dense(z)[0]),
                "Tprime_tight": float(rep_tight.dense(z)[1]),
                "beyond": False,
            }
        )
        begin = z_root - QUARTER_CYCLE / omega_T(model, k, z_root)
    return out


def p17_table_qcd():
    """Prompt 17's printed QCD rows (COLLOCATION-DOMAIN.md §3): k -> (z, x_T) as printed."""
    rows = {}
    for line in P17_DOC.read_text().splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 3 and cells[0][:1].isdigit() and "e+" in cells[0]:
            try:
                float(cells[0])
                float(cells[1])
                float(cells[2])
            except ValueError:
                continue
            rows[cells[0]] = (cells[1], cells[2])
    return rows


#: prompt 17's printed LambdaCDM stop (COLLOCATION-DOMAIN.md §3: "T's stop is at x_T = 15.5146")
P17_LCDM_XT = "15.5146"


# ---------------------------------------------------------------------------------------------
# the envelope (terms.md §A.2)
# ---------------------------------------------------------------------------------------------


class Envelope:
    """
    The local envelope of f, T and (1+z) T' against the tight reference: at a reading z, the
    largest |g| over the fine set's points whose x = k cs_tau lies within ENV_HALF_WIDTH of x(z).
    The fine set: the grid nodes above the numerical solution's top (T = 1, T' = 0, as
    compute_quad_source takes them), and, in each interval of the numerical samples, the nodes and
    max(ENV_MIN_SUB, ceil(ENV_PER_RAD * dx)) points uniform in log(1+z).
    """

    def __init__(self, M, k, grid_desc, nn, rep_tight):
        model = M["model"]
        f = model.functions
        top = nn[0]
        pts = [z for z in grid_desc if z > top]
        for za, zb in zip(nn[:-1], nn[1:]):
            dx = k * (float(f.cs_tau(zb)) - float(f.cs_tau(za)))
            n = max(ENV_MIN_SUB, int(ceil(ENV_PER_RAD * abs(dx))))
            ua, ub = log1p(za), log1p(zb)
            pts.append(za)
            for j in range(1, n):
                pts.append(expm1(ua + (ub - ua) * j / n))
        pts.append(nn[-1])
        xs, gT, gP, gF = [], [], [], []
        for z in pts:
            if z > top:
                T, Tp = 1.0, 0.0
            else:
                T, Tp = rep_tight.at(z)
            xs.append(k * float(f.cs_tau(z)))
            gT.append(abs(T))
            gP.append(abs((1.0 + z) * Tp))
            gF.append(abs(source_function(T, T, Tp, Tp, z, f.wBackground(z))["source"]))
        order = np.argsort(xs)
        self.x = np.asarray(xs)[order]
        self.g = {
            "T": np.asarray(gT)[order],
            "P": np.asarray(gP)[order],
            "f": np.asarray(gF)[order],
        }
        self.points = len(pts)
        self.k = k
        self.cs_tau = f.cs_tau

    def __call__(self, z: float, what: str, own: float) -> float:
        x = self.k * float(self.cs_tau(z))
        lo = np.searchsorted(self.x, x - ENV_HALF_WIDTH, side="left")
        hi = np.searchsorted(self.x, x + ENV_HALF_WIDTH, side="right")
        g = self.g[what][lo:hi]
        m = float(np.max(g)) if len(g) else 0.0
        return max(m, abs(own))


# ---------------------------------------------------------------------------------------------
# the cell
# ---------------------------------------------------------------------------------------------


def numeric_object(proxy, kx, zs, out, level="prod"):
    """A TkNumericIntegration holding a production call's payload, stored by its own store()."""
    atol, rtol = LEVELS[level]
    obj = TkNumericIntegration(
        payload=None,
        solver_labels=Labels(),
        model=proxy,
        k=kx,
        atol=tolerance(1, tol=atol),
        rtol=tolerance(2, tol=rtol),
        z_init=zs.max,
        z_sample=zs,
        mode="stop",
    )
    obj._compute_ref = out
    with mock.patch.object(tn_module, "ray", FakeRay):
        assert obj.store() is True
    return obj


def quad_source(proxy, grid, kx, obj):
    """compute_quad_source on the diagonal q = r = k, and the QuadSource stored from it."""
    payload = compute_quad_source._function(proxy, grid, obj, obj)
    qs = QuadSource(
        payload=None,
        model=proxy,
        z_sample=grid,
        q=kx,
        r=kx,
        Tq_serial=1,
        Tr_serial=1,
    )
    qs._compute_ref = payload
    with mock.patch.object(qs_module, "ray", FakeRay):
        assert qs.store() is True
    return qs


def wkb_object(M, proxy, kx, z_init, T_init, Tprime_init):
    """§1.3 (c): production's TkWKBIntegration on the exact phase, with §0.1's exit-time object."""
    ex = ExitAtStop(kx, z_init)
    z_sample = M["grid"].truncate(z_init, keep="lower")
    obj = TkWKBIntegration(
        payload=None,
        solver_labels=Labels(),
        model=proxy,
        k=ex,
        numeric_serial=1,
        z_init=z_init,
        T_init=T_init,
        Tprime_init=Tprime_init,
        z_sample=z_sample,
    )
    t0 = time.perf_counter()
    payload = tk_module.Tk_WKB_payload(proxy, ex, z_init, T_init, Tprime_init, z_sample)
    obj._compute_ref = payload
    with mock.patch.object(tk_module, "ray", FakeRay):
        assert obj.store() is True
    return obj, payload, time.perf_counter() - t0


def kc_spread(phase):
    """delta_j: (max - min)/min of K_c's alpha at t_j over its four solves."""
    t_j = phase.junction.t_j
    out = {}
    for degree, tol in KC_SETTINGS:
        if degree == phase.settings["kc_degree"] and tol == phase.settings["kc_tol"]:
            y, p, R = phase.kc.state(t_j, "lo")
            failed = bool(phase.kc.failed)
        else:
            sol = solve_collocation(
                phase.problem,
                phase.t_bot,
                t_j,
                points=phase.points,
                standoff=phase.standoff,
                intervals=phase.problem.intervals,
                degree=degree,
                tol=tol,
                refuse=False,
            )
            y, p, R = sol.state(t_j, "lo")
            failed = bool(sol.failed)
        r = phase.problem.reading(t_j, y, p, R)
        out[f"{degree}:{tol:g}"] = {"alpha": r.alpha, "failed": failed}
    a = [v["alpha"] for v in out.values()]
    return (max(a) - min(a)) / min(a), out


def k_steps(phase):
    """K again with its accepted steps recorded; its states must equal the solve's bit for bit."""
    t0 = phase.t0_K
    stops = [s for s in phase.stops if s > t0]
    K = integrate_kummer(
        phase.problem,
        t0,
        phase.states[t0],
        phase.t_top,
        points=phase.points,
        standoff=phase.standoff,
        tol=phase.settings["k_tol"],
        stops=stops,
        record_steps=True,
    )
    equal = all(K.states.get(s) == phase.states[s] for s in stops)
    return K.steps, equal, K.nsteps


def admixture_at(model, k, phase, steps, t_stop):
    """
    terms.md §A.3 (c): prompt 18's self-fit on K's accepted step ends from the stop down.

    The stretch: K's step ends with floor <= t <= t_stop, the floor being K's start (the
    junction) or the upper standoff edge of the highest declared point below the stop, whichever
    is higher -- the stretch of K that carried its state to the stop with no restart.
    The window: the stretch's step ends from the stop down, until it holds at least
    ADM_MIN_CYCLES cycles of theta and FIT_MIN_POINTS points. A stretch that cannot give that
    gives no figure (its cycles are recorded); the fit over the whole stretch is recorded beside,
    for the record only.
    """
    floor = phase.t0_K
    for u in phase.points:
        if u < t_stop and u + phase.standoff > floor:
            floor = u + phase.standoff
    cand = sorted((s for s in steps if floor <= s[0] <= t_stop), key=lambda s: -s[0])
    xs = model.functions.cs_tau

    def fit(window):
        window = sorted(window)
        t0w, R0w = window[0][0], window[0][3]
        ths = [
            k * (float(xs(expm1(t0w))) - float(xs(expm1(s[0])))) + (s[3] - R0w)
            for s in window
        ]
        adm, rms, n = fit_2theta([s[0] for s in window], [s[1] for s in window], ths)
        return {
            "admixture": adm,
            "rms": rms,
            "points": n,
            "cycles": abs(ths[-1] - ths[0]) / (2.0 * pi),
            "t_from": window[0][0],
            "t_to": window[-1][0],
        }

    out = {"floor_t": floor, "floor_is_junction": floor == phase.t0_K}
    if not cand:
        out.update({"admixture": None, "points": 0, "cycles": 0.0, "stretch": None})
        out["reason"] = "no step end between the floor and the stop"
        return out
    out["stretch"] = fit(cand)
    t_hi, R_hi = cand[0][0], cand[0][3]
    window = []
    for s in cand:
        window.append(s)
        theta = k * (float(xs(expm1(t_hi))) - float(xs(expm1(s[0])))) + (s[3] - R_hi)
        if len(window) >= FIT_MIN_POINTS and abs(theta) >= 2.0 * pi * ADM_MIN_CYCLES:
            break
    w = fit(window)
    if w["points"] < FIT_MIN_POINTS or w["cycles"] < ADM_MIN_CYCLES:
        out.update({"admixture": None, "points": w["points"], "cycles": w["cycles"]})
        out["reason"] = (
            f"the stretch holds {w['cycles']:.3g} cycles and {w['points']} step ends, under "
            f"{ADM_MIN_CYCLES} cycles or {FIT_MIN_POINTS} points"
        )
        return out
    out.update(w)
    return out


def phase_reading(phase, t):
    try:
        r = phase.read_t(t)
        return {"alpha": r.alpha, "dlnM_dz": r.dlnM_dz, "R": r.R, "omega": r.omega}
    except ValueError as exc:
        return {"error": str(exc)}


def k_error(phase, phase_t, t_stop, t_e6):
    a, b = phase_reading(phase, t_stop), phase_reading(phase_t, t_stop)
    a6, b6 = phase_reading(phase, t_e6), phase_reading(phase_t, t_e6)
    if any("error" in r for r in (a, b, a6, b6)):
        return {"error": [r.get("error") for r in (a, b, a6, b6)]}
    return {
        "alpha_rel": abs(b["alpha"] / a["alpha"] - 1.0),
        "dlnM_rel": abs(b["dlnM_dz"] - a["dlnM_dz"]) / abs(a["dlnM_dz"]),
        "R_stop_to_e6_rad": abs((b["R"] - b6["R"]) - (a["R"] - a6["R"])),
    }


def readings_a_b(M, k, kx, stop, grid_desc, nn, reps, env, fns, qs):
    """§1.3 (a) and (b) at one stop."""
    model = M["model"]
    f = model.functions
    top = nn[0]
    z_sw = fns.crossover_z
    i_sw = nn.index(z_sw)
    N_sw = efolds_subh(model, k, z_sw)
    src = qs.functions.source

    def T_level(level, z):
        if z > top:
            return 1.0, 0.0
        return reps[level].at(z)

    def f_of(T, Tp, z):
        return source_function(T, T, Tp, Tp, z, f.wBackground(z))["source"]

    # (a): the QuadSource region above the switch node, nodes and log-midpoints
    region = sorted((float(v.z.z) for v in qs.values), reverse=True)
    assert region[len(region) - 1 - HANDOVER_OVERLAP_NODES] == z_sw
    above = [z for z in region if z >= z_sw]
    pts_a = [(z, "node") for z in above] + [
        (log_mid(za, zb), "mid") for za, zb in zip(above[:-1], above[1:])
    ]
    rows_a = []
    for z, kind in pts_a:
        Tt, Tpt = T_level("tight", z)
        Ts, Tps = T_level("tightest", z)
        Tp_, Tpp_ = T_level("prod", z)
        f_ref = f_of(Tt, Tpt, z)
        e = env(z, "f", f_ref)
        s = float(src(z))
        rows_a.append(
            {
                "z": z,
                "kind": kind,
                "N": efolds_subh(model, k, z),
                "err": abs(s - f_ref) / e,
                "spline_only": abs(s - f_of(Tp_, Tpp_, z)) / e,
                "ref_own": abs(f_of(Ts, Tps, z) - f_ref) / e,
            }
        )
    last = lambda r: r["N"] >= N_sw - 1.0  # noqa: E731
    a = {
        "region_nodes": len(above),
        "region_top_z": region[0],
        "err": worst(rows_a, "err"),
        "err_last_efold": worst(rows_a, "err", last),
        "spline_only": worst(rows_a, "spline_only"),
        "spline_only_last_efold": worst(rows_a, "spline_only", last),
        "ref_own": worst(rows_a, "ref_own"),
        "ref_own_last_efold": worst(rows_a, "ref_own", last),
    }

    # (b): the solver's own error at the numerical nodes down to the overlap; the consumer at
    # log-midpoints above the switch node
    rows_n = []
    for z in nn[: i_sw + HANDOVER_OVERLAP_NODES + 1]:
        Tp_, Tpp_ = reps["prod"].at(z)
        Tt, Tpt = reps["tight"].at(z)
        Ts, Tps = reps["tightest"].at(z)
        eT = env(z, "T", Tt)
        eP = env(z, "P", (1.0 + z) * Tpt)
        rows_n.append(
            {
                "z": z,
                "kind": "node",
                "N": efolds_subh(model, k, z),
                "T": abs(Tp_ - Tt) / eT,
                "dT": (1.0 + z) * abs(Tpp_ - Tpt) / eP,
                "ref_T": abs(Ts - Tt) / eT,
                "ref_dT": (1.0 + z) * abs(Tps - Tpt) / eP,
                "above_switch": z >= z_sw,
            }
        )
    rows_c = []
    for za, zb in zip(nn[:i_sw], nn[1 : i_sw + 1]):
        z = log_mid(za, zb)
        Tp_, Tpp_ = reps["prod"].at(z)
        Tt, Tpt = reps["tight"].at(z)
        Ts, Tps = reps["tightest"].at(z)
        eT = env(z, "T", Tt)
        eP = env(z, "P", (1.0 + z) * Tpt)
        cT, cP = float(fns.T(z)), float(fns.dT_dz(z))
        rows_c.append(
            {
                "z": z,
                "kind": "mid",
                "N": efolds_subh(model, k, z),
                "T": abs(cT - Tt) / eT,
                "dT": (1.0 + z) * abs(cP - Tpt) / eP,
                "spline_only_T": abs(cT - Tp_) / eT,
                "spline_only_dT": (1.0 + z) * abs(cP - Tpp_) / eP,
                "ref_T": abs(Ts - Tt) / eT,
                "ref_dT": (1.0 + z) * abs(Tps - Tpt) / eP,
            }
        )
    b = {"solver": {}, "consumer": {}}
    above_sw = lambda r: r["above_switch"]  # noqa: E731
    above_last = lambda r: r["above_switch"] and r["N"] >= N_sw - 1.0  # noqa: E731
    for key in ("T", "dT", "ref_T", "ref_dT"):
        b["solver"][key] = worst(rows_n, key)
        b["solver"][key + "_above_switch"] = worst(rows_n, key, above_sw)
        b["solver"][key + "_last_efold"] = worst(rows_n, key, above_last)
    for key in ("T", "dT", "spline_only_T", "spline_only_dT", "ref_T", "ref_dT"):
        b["consumer"][key] = worst(rows_c, key)
        b["consumer"][key + "_last_efold"] = worst(rows_c, key, last)
    z_prev = min(z for z in grid_desc if z > z_sw)
    dx_sw = k * (float(f.cs_tau(z_sw)) - float(f.cs_tau(z_prev)))
    return a, b, {"z_sw": z_sw, "z_above_sw": z_prev, "N_sw": N_sw, "dx_T": dx_sw}


def readings_c(M, k, kx, stop, nn, reps, fns, wkb, today_z, phase):
    """§1.3 (c) at one stop: the representation against the reference, from the switch node down."""
    model = M["model"]
    z_sw = fns.crossover_z
    i_sw = nn.index(z_sw)
    band = nn[i_sw:]
    z_e6 = kx.z_exit_subh_e6
    assert band[-1] >= z_e6
    intervals = []
    rows = []
    for j, z in enumerate(band):
        kinds = [(z, "node")]
        if j + 1 < len(band):
            kinds.append((log_mid(z, band[j + 1]), "mid"))
        for zz, kind in kinds:
            Mz = float(fns.M(zz))
            om = float(fns.omega(zz))
            Tw, Pw = float(fns.T_WKB(zz)), float(fns.dT_WKB_dz(zz))
            Tp_, Tpp_ = reps["prod"].at(zz)
            Tt, Tpt = reps["tight"].at(zz)
            Ts, Tps = reps["tightest"].at(zz)
            rows.append(
                {
                    "z": zz,
                    "kind": kind,
                    "interval": j,
                    "T": abs(Tw - Tt) / abs(Mz),
                    "dT": abs(Pw - Tpt) / abs(Mz * om),
                    "own_T": abs(Tp_ - Tt) / abs(Mz),
                    "own_dT": abs(Tpp_ - Tpt) / abs(Mz * om),
                    "ref_T": abs(Ts - Tt) / abs(Mz),
                    "ref_dT": abs(Tps - Tpt) / abs(Mz * om),
                }
            )
    for j in range(len(band) - 1):
        rj = [r for r in rows if r["interval"] == j] + [
            r for r in rows if r["interval"] == j + 1 and r["kind"] == "node"
        ]
        intervals.append(
            [
                band[j + 1],
                band[j],
                max(r["T"] for r in rj),
                max(r["dT"] for r in rj),
                max(r["own_T"] for r in rj),
                max(r["own_dT"] for r in rj),
            ]
        )
    c = {}
    for key in ("T", "dT", "own_T", "own_dT", "ref_T", "ref_dT"):
        c[key] = worst(rows, key)
    c["bar_T"] = BAR_FACTOR * c["own_T"]["value"]
    c["bar_dT"] = BAR_FACTOR * c["own_dT"]["value"]
    c["holds_T"] = c["T"]["value"] <= c["bar_T"]
    c["holds_dT"] = c["dT"]["value"] <= c["bar_dT"]
    c["points"] = len(rows)
    c["intervals"] = intervals

    # declared points newly in the WKB band (inside it at this stop, numerical at today's)
    disc = {
        float(u)
        for u in _cosmology_break_points(
            M["cosmo"], M["z_bot"], M["z_hi"], kind=BREAK_POINT_DISCONTINUITY
        )
    }
    new = []
    for u in phase.points:
        zb = expm1(u)
        if today_z < zb < stop and zb >= z_e6:
            hold = [iv for iv in intervals if iv[0] < zb < iv[1]]
            up = [iv for iv in intervals if iv[0] >= zb]
            new.append(
                {
                    "u": u,
                    "z": zb,
                    "discontinuity": u in disc,
                    "holding_T": max((iv[2] for iv in hold), default=None),
                    "holding_dT": max((iv[3] for iv in hold), default=None),
                    "above_T": max((iv[2] for iv in up), default=None),
                    "above_dT": max((iv[3] for iv in up), default=None),
                    "above_intervals": len(up),
                    "above_own_T": max((iv[4] for iv in up), default=None),
                }
            )
    c["new_points_in_band"] = new
    return c


def run_cell(model_name: str, k_inv: float) -> dict:
    t_cell = time.perf_counter()
    timings = {}
    t0 = time.perf_counter()
    M = p2.model_bundle(model_name)
    timings["model"] = time.perf_counter() - t0
    model = M["model"]
    f = model.functions
    proxy = p2._Proxy(model)
    kw, kx, pl = p2.exit_times(M["cosmo"], M["units"], k_inv)
    k = kw.k
    z_e = {n: getattr(kx, f"z_exit_subh_e{n}") for n in (1, 2, 3, 4, 5, 6)}
    zs = numeric_grid(M, kx)
    grid_desc = sorted((float(z.z) for z in M["grid"]), reverse=True)
    facts = {
        "k": k,
        "z_exit": kx.z_exit,
        "z_e": z_e,
        "z_suph_e5": kx.z_exit_suph_e5,
        "x_T_e": {n: k * float(f.cs_tau(z)) for n, z in z_e.items()},
        "N_e": {n: efolds_subh(model, k, z) for n, z in z_e.items()},
        "numeric_top": float(zs.max.z),
    }

    # 1. three levels, production's calls and their replicas
    t0 = time.perf_counter()
    calls, reps, checks = {}, {}, {}
    for level in LEVELS:
        out, wall = production_call(M, proxy, kx, zs, level, z_e[3])
        rep = Replica(M, kx, zs, level)
        calls[level] = out
        reps[level] = rep
        ext = find_phase_extremum(
            rep.dense,
            start_z=z_e[3],
            stop_z=z_e[6],
            value_index=0,
            deriv_index=1,
            omega_sq=lambda z: Tk_omegaEff_sq(model, k, z),
        )
        checks[level] = {
            "samples_equal": same_samples(out, rep),
            "stop_equal": (
                kx.z_exit - ext["z"] == out["stop_deltaz_subh"]
                and float(ext["value"]) == float(out["stop_value"])
                and float(ext["derivative"]) == float(out["stop_deriv"])
            ),
            "samples": len(rep.z),
            "nfev": rep.nfev,
            "wall_call": wall,
            "wall_replica": rep.wall,
            "segmented": rep.segmented,
            "today_stop_z": stop_of(kx, out),
        }
    timings["levels"] = time.perf_counter() - t0
    nn = reps["prod"].z
    assert nn == reps["tight"].z == reps["tightest"].z

    # 2. today's stop
    st = p2.numeric_T_stop(model, M["grid"], kx)
    today = calls["prod"]
    today_z = stop_of(kx, today)
    control = {
        "numeric_T_stop": {"z": st["z"], "T": st["T"], "Tprime": st["Tprime"]},
        "bit_for_bit": (
            st["z"] == today_z
            and st["T"] == float(today["stop_value"])
            and st["Tprime"] == float(today["stop_deriv"])
        ),
    }
    key = f"{k_inv:.6e}"
    p17 = json.loads(P17_JSON.read_text())["facts"][model_name].get(key)
    x_today = k * float(f.cs_tau(today_z))
    if p17 is not None:
        control["p17_json"] = {
            "z": p17["T_stop"]["z"],
            "x_T": p17["T_stop"]["x_T"],
            "T": p17["T_stop"]["T"],
            "Tprime": p17["T_stop"]["Tprime"],
            "z_equal": p17["T_stop"]["z"] == today_z,
            "T_equal": p17["T_stop"]["T"] == float(today["stop_value"]),
            "Tprime_equal": p17["T_stop"]["Tprime"] == float(today["stop_deriv"]),
        }
    if model_name == "QCD":
        row = p17_table_qcd().get(f"{k_inv:.3e}")
        if row is not None:
            control["p17_table"] = {
                "printed": row,
                "ours": (f"{today_z:.4e}", f"{x_today:.4f}"),
                "equal": row == (f"{today_z:.4e}", f"{x_today:.4f}"),
            }
    else:
        control["p17_table"] = {
            "printed": P17_LCDM_XT,
            "ours": f"{x_today:.4f}",
            "equal": f"{x_today:.4f}" == P17_LCDM_XT,
        }

    # 3, 4. the stops
    t0 = time.perf_counter()
    found, walk = maxima(M, proxy, kx, zs, k, reps["prod"])
    timings["maxima"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    mins = minima(M, kx, k, reps["tight"], reps["prod"])
    timings["minima"] = time.perf_counter() - t0
    stops = []
    for item in found:
        z = item["z"]
        if z < z_e[4]:
            continue
        if abs(k * float(f.cs_tau(z)) - x_today) < QUARTER_CYCLE:
            stops.append(
                {
                    "kind": "max",
                    "today": True,
                    "z": today_z,
                    "begin": z_e[3],
                    "out": today,
                    "walk_root": z,
                    "walk_begin": item["begin"],
                }
            )
        else:
            stops.append(
                {
                    "kind": "max",
                    "today": False,
                    "z": z,
                    "begin": item["begin"],
                    "out": item["out"],
                }
            )
    beyond_max = found[-1]["z"]
    for m in mins:
        if m["beyond"]:
            continue
        out = dict(today)
        out["stop_deltaz_subh"] = m["stop_deltaz_subh"]
        out["stop_value"] = m["T"]
        out["stop_deriv"] = m["Tprime"]
        stops.append(
            {
                "kind": "min",
                "today": False,
                "z": m["z"],
                "begin": None,
                "out": out,
                "tight_root": m["root"],
                "T_tight": m["T_tight"],
                "Tprime_tight": m["Tprime_tight"],
            }
        )
    stops.sort(key=lambda s: -s["z"])
    assert (
        sum(1 for s in stops if s["today"]) == 1
    ), "today's maximum is not in the walk"

    # 5. the exact phase, K tight, K's steps, delta_j
    t0 = time.perf_counter()
    phase, reused = xp.cached_exact_phase(model, kx, "Tk", model.z_sample)
    timings["phase"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    with mock.patch.object(xp, "K_TOL", K_TOL_TIGHT):
        phase_t = xp.build_exact_phase(model, kx, "Tk", model.z_sample)
    timings["phase_K_tight"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    steps, steps_equal, nsteps = k_steps(phase)
    timings["K_steps"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    delta_j, kc4 = kc_spread(phase)
    timings["delta_j"] = time.perf_counter() - t0
    B = 10.0 * max(phase.settings["kc_tol"], phase.settings["k_tol"])
    t_e6 = log1p(z_e[6])
    phase_facts = {
        "passed": bool(phase.passed),
        "reused_first_call": bool(reused),
        "settings": dict(phase.settings),
        "K_tight_settings": dict(phase_t.settings),
        "K_tight_passed": bool(phase_t.passed),
        "junction_t": phase.junction.t_j,
        "junction_z": expm1(phase.junction.t_j),
        "junction_moved": bool(phase.junction.moved),
        "t_top": phase.t_top,
        "K_steps": int(phase.diagnostics["K_steps"]),
        "K_steps_rerun": nsteps,
        "K_rerun_states_equal": steps_equal,
        "K_tight_steps": int(phase_t.diagnostics["K_steps"]),
        "delta_j": delta_j,
        "kc_alpha_tj": kc4,
        "B": B,
        "points": [
            {"u": u, "z": expm1(u), "N": efolds_subh(model, k, expm1(u))}
            for u in phase.points
        ],
    }

    # 6. the envelope
    t0 = time.perf_counter()
    env = Envelope(M, k, grid_desc, nn, reps["tight"])
    timings["envelope"] = time.perf_counter() - t0

    # 7. per stop
    out_stops = []
    for s in stops:
        ts = time.perf_counter()
        z = s["z"]
        rec = {
            "kind": s["kind"],
            "today": s["today"],
            "reachable_by_today_search": s["kind"] == "max",
            "z": z,
            "window_begin": s["begin"],
            "x_T": k * float(f.cs_tau(z)),
            "N": efolds_subh(model, k, z),
            "margin_below_e2_efolds": efolds_subh(model, k, z) - facts["N_e"][2],
            "margin_below_e2_log1pz": log1p(z_e[2]) - log1p(z),
            "margin_below_e2_rad": k * (float(f.cs_tau(z)) - float(f.cs_tau(z_e[2]))),
            "T": float(s["out"]["stop_value"]),
            "Tprime": float(s["out"]["stop_deriv"]),
        }
        for extra in (
            "walk_root",
            "walk_begin",
            "tight_root",
            "T_tight",
            "Tprime_tight",
        ):
            if extra in s:
                rec[extra] = s[extra]
        rec["declared_points_to_e6"] = [
            {
                "z": expm1(u),
                "u": u,
                "above_junction": u > phase.junction.t_j,
                "N": efolds_subh(model, k, expm1(u)),
            }
            for u in phase.points
            if z_e[6] < expm1(u) < z
        ]
        try:
            num = numeric_object(proxy, kx, zs, s["out"])
            qs = quad_source(proxy, M["grid"], kx, num)
            z_init = kx.z_exit - num.stop_deltaz_subh
            assert z_init == z
            om2 = Tk_omegaEff_sq(model, k, z_init)
            rec["compute_checks"] = {
                "omega_WKB_sq_init": om2,
                "WKB_criterion_init": (
                    abs(Tk_d_ln_omegaEff_dz(model, k, z_init)) / sqrt(om2)
                    if om2 > 0
                    else None
                ),
                "compute_would_refuse": om2 < 0.0,
            }
            wkb, payload, wall_wkb = wkb_object(
                M, proxy, kx, z_init, rec["T"], rec["Tprime"]
            )
            fns = TkSourceFunctions(model, kw, num, wkb)
            a, b, sw = readings_a_b(M, k, kx, z, grid_desc, nn, reps, env, fns, qs)
            c = readings_c(M, k, kx, z, nn, reps, fns, wkb, today_z, phase)
            # the match at the stop: piece 0 read at its anchor
            t_stop = log1p(z_init)
            r0 = phase.read_t(t_stop)
            p0 = wkb.pieces[0]
            amp = p0.B / sqrt(r0.omega)
            T_rep = amp * sin(p0.delta)
            P_rep = T_rep * r0.dlnM_dz + amp * r0.omega * cos(p0.delta)
            c["match"] = {
                "B": p0.B,
                "delta": p0.delta,
                "dT_rel": abs(T_rep - rec["T"]) / amp,
                "dTprime_rel": abs(P_rep - rec["Tprime"]) / (amp * r0.omega),
                "pieces": len(wkb.pieces),
                "handover_continuity": fns.handover_continuity,
            }
            c["WKB_violation"] = {
                "fires": bool(wkb.has_WKB_violation),
                "z": wkb.WKB_violation_z,
                "efolds_subh": wkb.WKB_violation_efolds_subh,
                "z_over_stop": (
                    wkb.WKB_violation_z / z if wkb.WKB_violation_z is not None else None
                ),
            }
            c["K_error"] = k_error(phase, phase_t, t_stop, t_e6)
            c["admixture"] = admixture_at(model, k, phase, steps, t_stop)
            c["admixture"]["beside"] = max(delta_j, B)
            # (d) the bridge
            bridge = {
                "production": {"dx_T": sw["dx_T"], "dx_f": 2.0 * sw["dx_T"]},
                "fixture": {},
            }
            for bb in FIXTURE_B:
                w = (1.0 - bb) / (3.0 * (1.0 + bb))
                p = 1.5 * (1.0 + w)
                du = log(10.0) / FIXTURE_SAMPLES_PER_LOG10Z
                dx = rec["x_T"] * (1.0 - exp(-(p - 1.0) * du))
                bridge["fixture"][f"b={bb:g}"] = {"dx_T": dx, "dx_f": 2.0 * dx}
            rec.update(
                {
                    "status": "ok",
                    "switch": sw,
                    "a": a,
                    "b": b,
                    "c": c,
                    "d": bridge,
                    "wall_wkb": wall_wkb,
                    "wkb_samples": len(wkb.values),
                }
            )
        except Exception as exc:  # noqa: BLE001
            rec.update(
                {
                    "status": "raised",
                    "error": f"{type(exc).__name__}: {exc}",
                    "notes": list(getattr(exc, "__notes__", [])),
                    "traceback": traceback.format_exc(),
                }
            )
        rec["wall"] = time.perf_counter() - ts
        out_stops.append(rec)

    return {
        "model": model_name,
        "k_inv_Mpc": k_inv,
        "status": (
            "ok" if all(r["status"] == "ok" for r in out_stops) else "stop raised"
        ),
        "facts": facts,
        "levels": checks,
        "control": control,
        "walk": walk,
        "first_max_below_e4": beyond_max,
        "minima_walk": mins,
        "phase": phase_facts,
        "envelope_points": env.points,
        "stops": out_stops,
        "timings": timings,
        "wall": time.perf_counter() - t_cell,
        "script_sha256": SCRIPT_SHA256,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", nargs=2, metavar=("MODEL", "K_INV"), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--offlist", action="store_true")
    args = ap.parse_args()
    model_name, k_inv = args.cell[0], float(args.cell[1])
    in_list = k_inv in p2.K_INV_MPC
    if args.offlist and in_list:
        raise SystemExit(
            f"k = {k_inv!r} is one of production's 50: refused off the list"
        )
    if not args.offlist and not in_list:
        raise SystemExit(f"k = {k_inv!r} is not one of production's 50")
    warnings.simplefilter("ignore")
    prov = C.provenance(SCRIPT)
    try:
        rec = run_cell(model_name, k_inv)
    except Exception as exc:  # noqa: BLE001
        rec = {
            "model": model_name,
            "k_inv_Mpc": k_inv,
            "status": "raised",
            "error": f"{type(exc).__name__}: {exc}",
            "notes": list(getattr(exc, "__notes__", [])),
            "traceback": traceback.format_exc(),
        }
    rec["provenance"] = prov
    rec["offlist"] = bool(args.offlist)
    C.write_json(args.out, rec)
    print(
        f"{model_name} k={k_inv:.6e}: {rec['status']}"
        + (
            f", {len(rec['stops'])} stops, {rec['wall']:.1f} s"
            if "stops" in rec
            else f": {rec.get('error')}"
        ),
        flush=True,
    )
    sys.exit(0 if rec["status"] == "ok" else 3)


if __name__ == "__main__":
    main()
