"""
The exact non-oscillatory phase of the transfer function T_k and the Green's function G_k, per
(model, k, sector): ``Collocation``'s K_c (Chebyshev collocation, no boundary condition) below a
junction near z_e5, and its K (Kummer's equation as an initial-value problem) above it, up to z_e2
(`handover` design ``docs/handover/PHASE-REPAIR-DESIGN.md`` §1.1, prompt 21).

**Both WKB sectors are built on this:** ``TkWKBIntegration`` since `handover` prompt 22 and
``GkWKBIntegration`` since prompt 23, which retired the residual phase rho (``phase_residual``)
they had been built from. They call only ``cached_exact_phase``, so that a stored pipeline stage
could later replace the cache without touching them (design §2, P2).

**This module is the one place where the cosmology meets the solvers.** ``Collocation`` knows
nothing about a cosmology: its problem is five functions of t, its points a list of floats in t
and its standoff a number. Here they are made from production's model:
- the problem from production's split of Q_z, ``Tk|Gk_omegaEff_sq_leading`` (A) and
  ``_correction`` (C) (``SectorProblem``);
- the break points **only** from the cosmology's declaration,
  ``_cosmology_break_points(model.cosmology, z_lo, z_hi, kind=BREAK_POINT_ALL)`` over the model
  grid's range, as floats in t;
- the standoff **only** from ``BREAK_POINT_STANDOFF``.
No point and no standoff appears here as a literal.

**Conventions.** t = ln(1+z), s = 1+z = e^t; x = k c_s tau (T, ``cs_tau``) or k tau (G, ``tau``);
alpha_lead = s sqrt(A); alpha = d theta/dt; y = ln(alpha/alpha_lead); p = d ln alpha/dt;
R(t) = int_{t_bot}^{t} alpha_lead expm1(y) dt, t_bot = ln(1 + the grid's lowest z). The readings
(``PhaseReading``, design §1.1, ``hybrid.reading``'s formulas):
- omega = sqrt(A) e^y, the exact frequency in z, and alpha = s omega;
- d ln omega/dz = (p - 1)/s;
- d ln M/dz = -eps/(2s) - (p - 1)/(2s), plus (3/2)(1 + w_P)/s for T; its scale ``dlnM_scale`` is
  |d ln M/dz| (T) or eps/(2s) (G).

**The solve** (``build_exact_phase``): the domain [t_bot, t_top], t_top = ln(1 + z_e2); the junction
t_j at z_e5, moved below the first declared point beneath it when that point spans under
JUNCTION_SPAN rad (``Junction``); K_c on [t_bot, t_j], one interval per decade of x per segment;
K from K_c's state at t_j up to t_top over a fixed stop set (``stop_set``). ``ExactPhase.read``
returns a reading at any z of the domain. A solve that does not pass raises
``Collocation.problem.KummerSolveError`` and is never cached (design §2, P3).

The arithmetic of every quantity is the harness's, operation for operation (prompt 19's
``docs/handover/hybrid-breakpoints/scripts/``: ``kc_solver.Interval``, ``hybrid.alpha_lead``,
``friction_t``, ``run_K`` and ``reading``, ``p2_hybrid.junction``), so that the record
``docs/handover/EXACT-PHASE-ADAPTER.md`` can reproduce prompt 19 bit for bit with the harness's
operators. **The literals inside the formulas** (1, 2, 3, 1/2, 1/4, 3/2) are the exact coefficients
of the equations above, written as the harness writes them; they are not settings.
"""

import weakref
from collections import OrderedDict
from dataclasses import dataclass
from math import ceil, exp, expm1, log, log1p, sqrt
from types import MappingProxyType
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from Collocation.kummer_collocation import solve_collocation
from Collocation.kummer_ivp import integrate_kummer, restart_across
from Collocation.problem import PROBLEM_METHODS, CountingProblem, KummerSolveError
from ComputeTargets.BackgroundModel import BREAK_POINT_ALL, _cosmology_break_points
from ComputeTargets.WKB_Gk import Gk_omegaEff_sq_correction, Gk_omegaEff_sq_leading
from ComputeTargets.WKB_Tk import Tk_omegaEff_sq_correction, Tk_omegaEff_sq_leading
from Quadrature.integrators.numeric_with_phase_cut import BREAK_POINT_STANDOFF

# ---------------------------------------------------------------------------------------------
# the settings (design §2, P4): module constants, each in the WKB objects' lookup key
# ---------------------------------------------------------------------------------------------

#: K_c's degree, K_c's tolerance and K's tolerance: the reference setting of prompts 18-19
#: (HYBRID-BREAKPOINTS.md §7: 600 of 600 cells solved at it, every interval accepted, the stricter
#: test holding; the cheaper (32, 1e-10, 1e-10) also passed, and choosing it would be a cost
#: decision, design §2 P4).
KC_DEGREE = 24
KC_TOL = 1.0e-11
K_TOL = 1.0e-11

#: The nominal junction is z_e5, n = 5 e-folds inside the horizon (design §2, P4), on a cosmology
#: that declares no depth of its own (``_junction_efolds``). Fixing n is what makes the
#: representation unique (see the junction-depth comment in ``_junction``).
JUNCTION_EFOLDS = 5

#: Lambda_j, rad: the junction moves below the first declared point beneath z_e5 when that point
#: spans less than this (HYBRID-PHASE.md §1, §4; its basis is in ``_junction``).
JUNCTION_SPAN = 150.0

#: The top of the domain, z_e2 (design §1.1: the domain is [z = 0.1, z_e2]).
TOP_EFOLDS = 2

# ---------------------------------------------------------------------------------------------
# named constants of the method
# ---------------------------------------------------------------------------------------------

#: K_c's Newton start (``kc_solver.Interval.y0``, prompt 16's ``s04_Kc``): y_0 = log1p(C/A)/2,
#: alpha_0 = s sqrt(Q_z), except where Q_z <= A/4, i.e. C/A <= -3/4, where sqrt(Q_z) is not a usable
#: guess and y_0 = -ln 2 instead (prompt 16's ``docs/handover/exact-phase/terms.md`` §1; prompt 17
#: copied it unchanged and records no other basis). The two branches meet at C/A = -3/4, where
#: log1p(-3/4)/2 = -ln 2.
Y_GUESS_CA_FLOOR = -0.75
Y_GUESS_BELOW_FLOOR = -log(2.0)

#: The slack inside the ceiling of K_c's initial partition, one interval per decade of x
#: (``kc_solver.n_decades``): ceil(log10(x_hi/x_lo) - DECADES_SLACK). No basis is recorded in
#: prompts 16-19; its effect is that a ratio which is a whole number of decades up to rounding
#: does not gain an extra interval. It is the harness's, so the partition is the harness's.
DECADES_SLACK = 1.0e-12

#: The consumers' side samples sit this many standoffs either side of each declared point
#: (design §1.3: "one extra sample sits 2 sigma either side of each point").
SIDE_SAMPLE_STANDOFFS = 2

#: production's sector names, as ``source_grid_density.SECTORS`` (until prompt 23,
#: ``phase_residual.SECTORS``)
SECTORS = ("Tk", "Gk")

_LEADING = {"Tk": Tk_omegaEff_sq_leading, "Gk": Gk_omegaEff_sq_leading}
_CORRECTION = {"Tk": Tk_omegaEff_sq_correction, "Gk": Gk_omegaEff_sq_correction}


def _junction_efolds(cosmology) -> int:
    """
    The junction depth ``cosmology`` declares as ``exact_phase_junction_efolds``, or
    ``JUNCTION_EFOLDS`` where it declares none, or where there is no cosmology. The depth belongs to
    the cosmology because what fixes it does: declared break points, and how smooth c_s^2 is
    (``prompts/qcd-consistent-eos/README.md`` §6 D9).
    """
    declared = getattr(cosmology, "exact_phase_junction_efolds", None)
    return int(JUNCTION_EFOLDS if declared is None else declared)


def exact_phase_settings(cosmology=None) -> Dict[str, object]:
    """
    The settings a solve on ``cosmology`` uses, read now, for the WKB objects' lookup key (prompts 22
    and 23). A caller that needs only the settings' names or types may leave the cosmology out; one
    that needs their values must give it, because the junction depth is the cosmology's.
    """
    return {
        "kc_degree": int(KC_DEGREE),
        "kc_tol": float(KC_TOL),
        "k_tol": float(K_TOL),
        "junction_efolds": _junction_efolds(cosmology),
        "junction_span": float(JUNCTION_SPAN),
        "top_efolds": int(TOP_EFOLDS),
    }


def _settings_key(cosmology) -> tuple:
    s = exact_phase_settings(cosmology)
    return tuple(s[name] for name in sorted(s))


def _check_sector(sector: str) -> None:
    if sector not in SECTORS:
        raise ValueError(
            f"exact_phase: sector must be one of {SECTORS}, got {sector!r}"
        )


# ---------------------------------------------------------------------------------------------
# the problem
# ---------------------------------------------------------------------------------------------


class SectorProblem:
    """
    ``Collocation.problem.KummerProblem`` from production's split of Q_z for one (model, k,
    sector): with z = expm1(t), s = exp(t), A the sector's ``*_omegaEff_sq_leading`` and C its
    ``*_omegaEff_sq_correction``. Every quantity is formed as the harness forms it, in the same
    order of operations (``kc_solver.Interval``, ``s03_K.KummerK.rates``, ``hybrid.alpha_lead``
    and ``friction_t``), so that a solve can reproduce the harness bit for bit.
    """

    def __init__(self, model, k: float, sector: str):
        _check_sector(sector)
        self.model = model
        self.k = float(k)
        self.sector = sector
        self._leading = _LEADING[sector]
        self._correction = _CORRECTION[sector]

    def alpha_lead(self, t: float) -> float:
        """s sqrt(A) (``hybrid.alpha_lead``; ``s * sqrt(A)`` in ``Interval``)."""
        return exp(t) * sqrt(self._leading(self.model, self.k, expm1(t)))

    def dln_alpha_lead(self, t: float) -> float:
        """(ln alpha_lead)': T 1 + s w'/(2w) - eps, G 1 - eps (``Interval``'s g, ``rates``' rl1)."""
        f = self.model.functions
        z = expm1(t)
        if self.sector == "Tk":
            s = exp(t)
            return (
                1.0
                + s * f.d_wPerturbations_dz(z) / (2.0 * f.wPerturbations(z))
                - f.epsilon(z)
            )
        return 1.0 - f.epsilon(z)

    def q_rest(self, t: float) -> float:
        """Q_t - alpha_lead^2 = s^2 C - 1/4 (``Interval.qr``; ``rates`` returns twice it, bitwise)."""
        s = exp(t)
        return s * s * self._correction(self.model, self.k, expm1(t)) - 0.25

    def y_guess(self, t: float) -> float:
        """
        K_c's Newton start (``Interval.y0``). It divides C by A itself: forming it from ``q_rest``
        and ``alpha_lead`` would round differently.
        """
        z = expm1(t)
        ca = self._correction(self.model, self.k, z) / self._leading(
            self.model, self.k, z
        )
        return 0.5 * log1p(ca) if ca > Y_GUESS_CA_FLOOR else Y_GUESS_BELOW_FLOOR

    def friction(self, t: float) -> float:
        """a_t = (1+z) a_z - 1: T eps - 3(1 + w_P) - 1, G eps - 1 (``hybrid.friction_t``)."""
        f = self.model.functions
        z = expm1(t)
        if self.sector == "Tk":
            return f.epsilon(z) - 3.0 * (1.0 + f.wPerturbations(z)) - 1.0
        return f.epsilon(z) - 1.0

    def x(self, t: float) -> float:
        """The sector's x: k c_s tau (T) or k tau (G), from the model's tables (``p2_hybrid.junction``)."""
        table = (
            self.model.functions.cs_tau
            if self.sector == "Tk"
            else self.model.functions.tau
        )
        return self.k * float(table(expm1(t)))

    def intervals(self, t_a: float, t_b: float) -> int:
        """K_c's initial partition of a segment: one interval per decade of x (``kc_solver.n_decades``)."""
        return max(1, int(ceil(np.log10(self.x(t_a) / self.x(t_b)) - DECADES_SLACK)))

    def reading(self, t: float, y: float, p: float, R: float) -> "PhaseReading":
        """The readings at a state (``hybrid.reading``'s formulas, operation for operation)."""
        f = self.model.functions
        z = expm1(t)
        s = exp(t)
        A = self._leading(self.model, self.k, z)
        eps = f.epsilon(z)
        omega = sqrt(A) * float(np.exp(y))
        if self.sector == "Tk":
            dlnM = (
                -eps / (2.0 * s)
                + 1.5 * (1.0 + f.wPerturbations(z)) / s
                - 0.5 * (p - 1.0) / s
            )
            scale = abs(dlnM)
        else:
            dlnM = -eps / (2.0 * s) - 0.5 * (p - 1.0) / s
            scale = eps / (2.0 * s)
        return PhaseReading(
            z=z,
            t=t,
            y=y,
            p=p,
            R=R,
            alpha=s * omega,
            omega=omega,
            dln_omega_dz=(p - 1.0) / s,
            dlnM_dz=dlnM,
            dlnM_scale=scale,
        )


@dataclass(frozen=True)
class PhaseReading:
    """One reading of the exact phase (design §1.1)."""

    z: float
    t: float
    y: float
    p: float
    R: float
    alpha: float
    omega: float
    dln_omega_dz: float
    dlnM_dz: float
    dlnM_scale: float


# ---------------------------------------------------------------------------------------------
# the junction
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Junction:
    """Where K_c hands over to K. ``u_b`` is the first declared point below z_e5, or None."""

    t_en: float
    z_en: float
    x_en: float
    u_b: Optional[float]
    span: Optional[float]
    moved: bool
    t_j: float
    x_j: float


def _junction(problem: SectorProblem, points, t_bot, t_en, standoff) -> Junction:
    # Why K above the junction and K_c below it:
    # [17-kc-with-no-boundary-condition-does-not-solve-every-segment-of-qcds-domain].
    # - K_c fails on top segments near the hand-over: on QCD, 18 of 50 k for T fail at some setting
    #   when it starts at e^3, and 2 still fail from e^5 (COLLOCATION-DOMAIN.md §10.1). K, an
    #   initial-value problem, carries alpha from a junction where K_c is sound.
    # - The 150-rad rule (JUNCTION_SPAN): when the first declared point below z_e5 spans
    #   2[x(u_b + sigma) - x(z_e5)] < 150 rad, K_c's top segment would be that short one, so the
    #   junction moves to u_b - sigma and K crosses u_b (HYBRID-PHASE.md §1, §4: 6 T and 5 G of
    #   QCD's 50 k at n = 5). Basis: a top segment under 10 rad failed at every setting, and from
    #   150 rad one cell in 415 failed (COLLOCATION-DOMAIN.md §10.2).
    # The junction depth: [19-the-phase-differs-across-junction-depths-where-a-break-point-changes-side].
    # - Where a declared point lies in K's band at one depth and below the junction at another, R
    #   differs between the depths on QCD by up to 2.16e-4 rad for T and 6.89e-5 for G
    #   (HYBRID-BREAKPOINTS.md §7.2): above the point K's rippled alpha is used at one and K_c's
    #   at the other. n is fixed at
    #   JUNCTION_EFOLDS = 5, or at the depth the cosmology declares, so the representation is
    #   unique. For T the stop's matched delta absorbs the difference (to 4.8e-8 rad); for G it
    #   does not (1.03e-4), which is unexplained.
    below = [u for u in points if u < t_en and u > t_bot]
    u_b = max(below) if below else None
    x_en = problem.x(t_en)
    span = 2.0 * (problem.x(u_b + standoff) - x_en) if u_b is not None else None
    moved = span is not None and span < JUNCTION_SPAN
    t_j = u_b - standoff if moved else t_en
    return Junction(
        t_en=t_en,
        z_en=expm1(t_en),
        x_en=x_en,
        u_b=u_b,
        span=span,
        moved=moved,
        t_j=t_j,
        x_j=problem.x(t_j),
    )


# ---------------------------------------------------------------------------------------------
# the stop set
# ---------------------------------------------------------------------------------------------


def stop_set(
    grid_t: Sequence[float], points: Sequence[float], t_j: float, t_top: float, standoff
) -> Tuple[Tuple[float, ...], List[tuple]]:
    """
    K's stops for one (model, k, sector), fixed once (design §3): every grid node in
    (t_j, t_top); t_j and t_top; and for each declared point u in (t_j, t_top), u -+ sigma and
    u -+ 2 sigma, wherever they lie in [t_j, t_top]. Returns the stops, ascending, and the grid nodes
    within 2 sigma of a point as (t, u). A stop inside a standoff gap raises ``ValueError``.
    """
    # Why the stop set is fixed now, completely: each stop starts a fresh Radau stepper, so every
    # stop changes K's step sequence above it. A stop added later would move every value of K above
    # it in its last bits, and every stored value with it; and a stop that depended on which
    # anchors were asked for would make the stored values depend on scheduling. The +-2 sigma
    # stops are the consumers' side samples (design §1.3). On a moved junction u_b - 2 sigma lies
    # below t_j, in K_c's part, and is read from K_c directly.
    inside = [float(u) for u in sorted(points) if t_j < u < t_top]
    cand = {float(t_j), float(t_top)}
    near = []
    for t in grid_t:
        t = float(t)
        if not t_j < t < t_top:
            continue
        for u in inside:
            if u - standoff < t < u + standoff:
                raise ValueError(
                    f"exact_phase: grid node t = {t!r} (z = {expm1(t)!r}) lies inside the "
                    f"standoff gap ({u - standoff!r}, {u + standoff!r}) of the point u = {u!r}"
                )
            if abs(t - u) <= SIDE_SAMPLE_STANDOFFS * standoff:
                near.append((t, u))
        cand.add(t)
    for u in inside:
        for t in (
            u - SIDE_SAMPLE_STANDOFFS * standoff,
            u - standoff,
            u + standoff,
            u + SIDE_SAMPLE_STANDOFFS * standoff,
        ):
            if t_j <= t <= t_top:
                cand.add(t)
    stops = tuple(sorted(cand))
    for t in stops:
        for u in inside:
            if u - standoff < t < u + standoff:
                raise ValueError(
                    f"exact_phase: stop t = {t!r} lies inside the standoff gap "
                    f"({u - standoff!r}, {u + standoff!r}) of the point u = {u!r}"
                )
    return stops, near


# ---------------------------------------------------------------------------------------------
# the solution
# ---------------------------------------------------------------------------------------------


class ExactPhase:
    """
    The exact phase of one (model, k, sector), immutable once built.

    Holds the domain, the points, the junction, K_c's segments and solution, the stop set and K's
    states there, and the diagnostics. ``read(z)`` and ``read_t(t)`` return a ``PhaseReading``:
    - at or below t_j, from K_c's solution directly (``side`` picks the interval at a join, as
      ``CollocationSolution.state`` does; None means "lo");
    - at a stop above t_j, K's stored state, exactly;
    - between stops above t_j, by a short integration from the stored state at the nearest stop
      below, which is not added to the stop set;
    - inside a standoff gap, outside the domain, or at u -+ sigma with the other side asked for, a
      ``ValueError`` naming the z and the gap or domain.
    """

    def __init__(self, **fields):
        for name, value in fields.items():
            object.__setattr__(self, name, value)
        object.__setattr__(self, "_frozen", True)

    def __setattr__(self, name, value):
        raise AttributeError(f"ExactPhase is immutable: cannot set {name!r}")

    def __delattr__(self, name):
        raise AttributeError(f"ExactPhase is immutable: cannot delete {name!r}")

    # -- the domain and the gaps --------------------------------------------------------------

    @property
    def domain_t(self) -> Tuple[float, float]:
        return self.t_bot, self.t_top

    @property
    def domain_z(self) -> Tuple[float, float]:
        return expm1(self.t_bot), expm1(self.t_top)

    def _check(self, t: float, side: Optional[str]) -> None:
        if side not in (None, "lo", "hi"):
            raise ValueError(
                f"exact_phase: side must be None, 'lo' or 'hi', got {side!r}"
            )
        if not self.t_bot <= t <= self.t_top:
            raise ValueError(
                f"exact_phase: z = {expm1(t)!r} (t = {t!r}) is outside the domain "
                f"z in [{expm1(self.t_bot)!r}, {expm1(self.t_top)!r}] "
                f"(t in [{self.t_bot!r}, {self.t_top!r}]) for k = {self.k!r}, {self.sector}"
            )
        for u in self.points:
            lo, hi = u - self.standoff, u + self.standoff
            if lo < t < hi:
                raise ValueError(
                    f"exact_phase: z = {expm1(t)!r} (t = {t!r}) lies inside the standoff gap "
                    f"t in ({lo!r}, {hi!r}) of the declared point z = {expm1(u)!r}"
                )
            if t == lo and side == "hi":
                raise ValueError(
                    f"exact_phase: t = {t!r} is the lower edge of the gap at z = {expm1(u)!r}; "
                    f"it has no value on the side above (read t = {hi!r} for that)"
                )
            if t == hi and side == "lo":
                raise ValueError(
                    f"exact_phase: t = {t!r} is the upper edge of the gap at z = {expm1(u)!r}; "
                    f"it has no value on the side below (read t = {lo!r} for that)"
                )

    # -- the readings -------------------------------------------------------------------------

    def state_t(
        self, t: float, side: Optional[str] = None
    ) -> Tuple[float, float, float]:
        """(y, p, R) at t."""
        t = float(t)
        self._check(t, side)
        if t <= self.junction.t_j:
            return self.kc.state(t, "lo" if side is None else side)
        st = self.states.get(t)
        if st is not None:
            return st
        return self._short(t)

    def read_t(self, t: float, side: Optional[str] = None) -> PhaseReading:
        """The reading at t, for callers that hold t exactly (such as u -+ sigma)."""
        y, p, R = self.state_t(t, side)
        return self.problem.reading(float(t), y, p, R)

    def read(self, z: float, side: Optional[str] = None) -> PhaseReading:
        """The reading at z, with t = log1p(z)."""
        return self.read_t(log1p(float(z)), side)

    def _short(self, t: float) -> Tuple[float, float, float]:
        # The short integration: from the stored state at the nearest stop below t, with no point
        # crossed (u - sigma and u + sigma are stops, so the nearest stop below never lies across
        # a point). Its result is not added to the stop set, so the value at any z depends only on
        # the stop set, never on which other z were asked for first (design §3).
        s0 = [s for s in self.stops if s < t][-1]
        try:
            res = integrate_kummer(
                self.problem,
                s0,
                self.states[s0],
                t,
                points=self.points,
                standoff=self.standoff,
                tol=self.settings["k_tol"],
            )
        except KummerSolveError as e:
            e.add_note(self._note("a short integration"))
            raise
        if res.crossed:
            raise RuntimeError(
                f"exact_phase: the short integration from t = {s0!r} to {t!r} crossed "
                f"{res.crossed!r}; the stop set should prevent this"
            )
        return res.states[t]

    def _note(self, what: str) -> str:
        return _refusal_note(
            self.model_label, self.k, self.k_inv_Mpc, self.sector, what
        )


def _refusal_note(model_label, k, k_inv_Mpc, sector, what) -> str:
    kk = f"k = {k_inv_Mpc:.8g}/Mpc" if k_inv_Mpc is not None else f"k = {k!r}"
    return f"exact_phase: {what} did not pass for model {model_label}, {kk}, sector {sector}"


def _model_label(model, store_id) -> str:
    # Only the caller's store id names the model: a BackgroundModel's own ``store_id`` raises
    # until the datastore has set it, and an offline model never has one.
    if store_id is not None:
        return f"store id {store_id}"
    return f"of type {type(model).__name__} (no store id given)"


def _grid_floats(z_grid) -> np.ndarray:
    if hasattr(z_grid, "as_float_list"):
        z_grid = z_grid.as_float_list()
    z = np.asarray(z_grid, dtype=float)
    if z.ndim != 1 or z.size < 2:
        raise ValueError("exact_phase: z_grid must hold at least two redshifts")
    return z


def build_exact_phase(
    model,
    k_exit,
    sector: str,
    z_grid,
    *,
    store_id: Optional[int] = None,
    refuse: bool = True,
    stops: Optional[Sequence[float]] = None,
) -> ExactPhase:
    """
    The exact phase of one (model, k, sector), uncached. ``cached_exact_phase`` calls it; nothing
    else in production should.

    :param model: a ``BackgroundModel`` (or a stand-in with ``.functions`` and ``.cosmology``)
    :param k_exit: the mode's ``wavenumber_exit_time``; duck-typed: ``k_exit.k.k`` is the float k,
        and ``k_exit.z_exit_subh_e{n}`` the exit redshifts
    :param sector: ``"Tk"`` or ``"Gk"``
    :param z_grid: the model's grid (its lowest node is the domain's bottom; its nodes in K's band
        are stops)
    :param store_id: the model's datastore id, used only to name it in a refusal
    :param refuse: ``False`` returns a solve that did not pass, with its diagnostics, instead of
        raising (for the records only; the cached function does not expose it)
    :param stops: K's stops in place of the stop set (for the records' decomposition only: prompt
        21 §2.8; nothing in production passes it)
    :raises KummerSolveError: from either solver, unchanged in type and reason, with a note naming
        the model, k and the sector
    """
    _check_sector(sector)
    cosmology = getattr(model, "cosmology", None)
    settings = exact_phase_settings(cosmology)
    k = float(k_exit.k.k)
    k_inv_Mpc = getattr(k_exit.k, "k_inv_Mpc", None)
    label = _model_label(model, store_id)
    problem = SectorProblem(model, k, sector)

    z = _grid_floats(z_grid)
    z_lo, z_hi = float(z.min()), float(z.max())
    t_bot = log1p(z_lo)
    t_top = log1p(getattr(k_exit, f"z_exit_subh_e{settings['top_efolds']}"))
    t_en = log1p(getattr(k_exit, f"z_exit_subh_e{settings['junction_efolds']}"))
    if not t_bot < t_en < t_top <= log1p(z_hi):
        raise ValueError(
            f"exact_phase: need z_lo < z_e{settings['junction_efolds']} < "
            f"z_e{settings['top_efolds']} <= z_hi, got z_lo = {z_lo!r}, "
            f"z_e{settings['junction_efolds']} = {expm1(t_en)!r}, "
            f"z_e{settings['top_efolds']} = {expm1(t_top)!r}, z_hi = {z_hi!r}"
        )
    points = tuple(
        float(u)
        for u in _cosmology_break_points(cosmology, z_lo, z_hi, kind=BREAK_POINT_ALL)
    )
    standoff = float(BREAK_POINT_STANDOFF)

    junction = _junction(problem, points, t_bot, t_en, standoff)
    t_j = junction.t_j

    def note(e: KummerSolveError, what: str) -> None:
        # the refusal propagates unchanged in type and reason (design §2, P3), with a note
        e.add_note(_refusal_note(label, k, k_inv_Mpc, sector, what))

    # K_c below the junction
    try:
        kc = solve_collocation(
            problem,
            t_bot,
            t_j,
            points=points,
            standoff=standoff,
            intervals=problem.intervals,
            degree=settings["kc_degree"],
            tol=settings["kc_tol"],
            refuse=refuse,
        )
    except KummerSolveError as e:
        note(e, "K_c below the junction")
        raise
    y_j, p_j, R_j = kc.state(t_j, "lo")

    # the stop set
    grid_t = [log1p(float(zz)) for zz in z]
    if stops is None:
        stops_t, near = stop_set(grid_t, points, t_j, t_top, standoff)
    else:
        stops_t = tuple(sorted({float(s) for s in stops} | {t_j, t_top}))
        near = []
        if stops_t[0] < t_j or stops_t[-1] > t_top:
            raise ValueError(
                f"exact_phase: stops must lie in [t_j, t_top] = [{t_j!r}, {t_top!r}]"
            )

    # K above it
    counting = CountingProblem(problem)
    adapter_restarts = []
    crossed = []
    if junction.moved:
        # The moved junction's first crossing is made here, not by the package
        # (prompt 21 §0.1). t_j = u_b - sigma, so K's first segment [t_j, u_b - sigma] has zero
        # length: prompt 19's run_K recorded the state there and restarted across u_b, but
        # Collocation.problem.segments_between refuses an empty segment. So: restart_across at u_b
        # from K_c's state at t_j, then integrate_kummer from u_b + sigma. That is run_K's
        # arithmetic on its zero-length segment, operation for operation.
        u_b = junction.u_b
        before = (y_j, p_j, R_j)
        after = restart_across(counting, u_b, standoff, *before)
        adapter_restarts.append((u_b, before, after))
        crossed.append(u_b)
        t0, state0 = u_b + standoff, after
    else:
        t0, state0 = t_j, (y_j, p_j, R_j)

    # Where K crosses a declared point: Collocation.kummer_ivp.restart_across, prompt 18's
    # variant "c" with alpha continuous ("R1"); on a moved junction the first crossing is the
    # adapter's own, above (prompt 21 §0.1):
    # [19-the-ripple-above-qcds-discontinuity-is-aliased-by-the-consumers-splines].
    # - R1 leaves a 2 theta ripple in alpha above a discontinuity, of 1.4-5.8e-4
    #   (HYBRID-BREAKPOINTS.md §5.4). It is accepted (design D8), and the consumers' splines alias
    #   it, handing on up to 2.4e-4 of the envelope (HYBRID-BREAKPOINTS.md §1, §8).
    # - R2, re-selecting the non-oscillatory solution by K_c above the point
    #   ([17-kc-with-no-boundary-condition-does-not-solve-every-segment-of-qcds-domain]), was not
    #   taken: it was available in 12 of 163 cells (HYBRID-BREAKPOINTS.md §5.3), and where its K_c
    #   accepted every interval but the stricter test failed it was wrong, at 423 times the
    #   numerical solution's own error (T, k = 2.5478e8; §5.1).
    k_stops = [s for s in stops_t if s > t0]
    try:
        K = integrate_kummer(
            problem,
            t0,
            state0,
            t_top,
            points=points,
            standoff=standoff,
            tol=settings["k_tol"],
            stops=k_stops,
            refuse=refuse,
        )
    except KummerSolveError as e:
        note(e, "K above the junction")
        raise
    crossed += list(K.crossed)

    states = {}
    for s in stops_t:
        if s == t_j:
            states[s] = (float(y_j), float(p_j), float(R_j))
        elif s == t0:
            states[s] = tuple(float(v) for v in state0)
        elif s in K.states:
            states[s] = K.states[s]
    if K.status == "ok" and len(states) != len(stops_t):
        missing = [s for s in stops_t if s not in states]
        raise RuntimeError(f"exact_phase: K returned no state at the stops {missing!r}")

    calls = {m: 0 for m in PROBLEM_METHODS}
    for part in (kc.problem_calls, counting.calls, K.problem_calls):
        for m, n in part.items():
            calls[m] += n

    passed = not kc.failed and kc.strict.holds and K.status == "ok" and K.reason is None
    kc_segments = tuple(tuple(seg) for seg in kc.segments)
    return ExactPhase(
        problem=problem,
        model_label=label,
        k=k,
        k_inv_Mpc=k_inv_Mpc,
        sector=sector,
        settings=MappingProxyType(dict(settings)),
        t_bot=t_bot,
        t_top=t_top,
        points=points,
        standoff=standoff,
        junction=junction,
        kc_segments=kc_segments,
        kc=kc,
        t0_K=t0,
        stops=stops_t,
        states=MappingProxyType(states),
        near_point_nodes=tuple(near),
        crossed=tuple(crossed),
        K=K,
        adapter_restarts=tuple(adapter_restarts),
        problem_calls=MappingProxyType(calls),
        passed=passed,
        diagnostics=MappingProxyType(
            {
                "kc_intervals": len(kc.intervals),
                "kc_attempts": len(kc.attempts),
                "kc_failed": tuple(kc.failed),
                "kc_conds": tuple(iv.cond for iv in kc.intervals),
                "kc_strict": kc.strict,
                "K_steps": K.nsteps,
                "K_seg_steps": tuple(K.seg_steps),
                "K_nfev": K.nfev,
                "K_njev": K.njev,
                "K_nlu": K.nlu,
                "K_restarts": tuple(adapter_restarts) + tuple(K.restarts),
                "K_status": K.status,
                "problem_calls_total": sum(calls.values()),
            }
        ),
    )


# ---------------------------------------------------------------------------------------------
# the cache (design §2, P2)
# ---------------------------------------------------------------------------------------------

# One entry per (model, k, sector, settings), for the life of the worker process, as the retired
# phase_residual's cache was (Ray runs one task at a time in a worker, so no locking). The settings are
# in the key, read at call time, so a solve at other settings never serves this one.
# The footprint: 0.226 MB per entry -- K_c's intervals with their operators and interpolants, K's
# states at the stops -- measured by tracemalloc over 40 entries, both production models at 10 k
# in both sectors (docs/handover/exact-phase-adapter/out/cost_extras.txt). A production run builds
# one model over ~50 k in two sectors: 100 keys, ~23 MB per worker; both models in one worker
# would be 200 keys, ~45 MB. The cap is set above that, as phase_residual's was, so it never binds
# in production and reuse cannot silently degrade into rebuilding, while a process that walks many
# more k is still bounded at ~58 MB. An entry also holds its model, through its problem: a read
# between stops integrates the model's own functions. So the cache keeps a model alive while an
# entry of it is held, and the cap bounds how many it holds.
EXACT_PHASE_CACHE_MAX_ENTRIES = 256


class _ExactPhaseCacheEntry:
    """One cached solve, with the means to confirm it belongs to the model asking for it
    (the guard of the retired ``phase_residual._ResidualCacheEntry``): a model with a store id is
    identified by it;
    one without is identified by the object itself, through a weak reference, so that a different
    object that inherited a dead model's ``id()`` is not served its solve. (The entry's solve holds
    its model through its problem, so while the entry lives its model does too; the guard is kept
    so that the entry never depends on that.)"""

    __slots__ = ("phase", "_ref", "_strong", "_by_identity")

    def __init__(self, phase: ExactPhase, model, by_identity: bool):
        self.phase = phase
        self._by_identity = by_identity
        self._ref = None
        self._strong = None
        if by_identity:
            try:
                self._ref = weakref.ref(model)
            except TypeError:
                # a model that cannot be weak-referenced is held strongly; the cap bounds it
                self._strong = model

    def serves(self, model) -> bool:
        if not self._by_identity:
            return True
        if self._strong is not None:
            return self._strong is model
        return self._ref() is model


_EXACT_PHASE_CACHE: "OrderedDict[tuple, _ExactPhaseCacheEntry]" = OrderedDict()


# the redshifts at which _model_signature samples a model's cosmology
_SIGNATURE_REDSHIFTS = (0.0, 1.0e3, 1.0e9)


def _model_signature(model) -> tuple:
    """
    What tells two models apart beyond a store id, which is unique only within one store
    (`[22-the-exact-phase-cache-shares-a-solve-between-models-given-one-store-id]`: prompt 22's
    record script gave LambdaCDM and QCD both id 1, and QCD was served LambdaCDM's solve). The
    model's and its cosmology's types, the cosmology's name and store id, the model's Gauss orders
    where it has them, and H(z), w_background(z) and w_perturbations(z) at three fixed redshifts,
    bit for bit, from the model's functions (what the solve reads) and from its cosmology (with
    H0). A quantity a model cannot give (a stand-in) is None. Cheap: one call
    per WKB integration, against a solve of about a second.
    """
    cosmology = getattr(model, "cosmology", None)

    def sample(fn, *args):
        try:
            return float(fn(*args)).hex()
        except Exception:
            return None

    def attribute(obj, name):
        # a BackgroundModel with no row behind it raises on its orders, rather than giving None
        try:
            return getattr(obj, name, None)
        except Exception:
            return None

    out = [
        type(model).__qualname__,
        type(cosmology).__qualname__,
        attribute(model, "tau_gauss_order"),
        attribute(model, "cs_tau_gauss_order"),
        attribute(model, "friction_F_gauss_order"),
    ]
    # the model's own functions, which are what the solve reads
    functions = attribute(model, "functions")
    for name in ("Hubble", "wBackground", "wPerturbations"):
        fn = None if functions is None else attribute(functions, name)
        for z in _SIGNATURE_REDSHIFTS:
            out.append(None if fn is None else sample(fn, z))
    if cosmology is not None:
        out.append(attribute(cosmology, "name"))
        out.append(attribute(cosmology, "store_id"))
        out.append(sample(lambda: cosmology.H0))
        for name in ("Hubble", "wBackground", "wPerturbations"):
            fn = getattr(cosmology, name, None)
            for z in _SIGNATURE_REDSHIFTS:
                out.append(None if fn is None else sample(fn, z))
    return tuple(out)


def exact_phase_cache_key(
    model, k: float, sector: str, store_id: Optional[int] = None
) -> tuple:
    """
    ("store", store_id, signature, k, sector, settings), or ("obj", id(model), k, sector,
    settings) when the model has no store id: a None id is not a key, since two stand-ins would
    then share a solve. ``signature`` (``_model_signature``) keeps two models that share a store
    id, from two stores, apart. ``settings`` is read now, for the model's cosmology, so a change of
    setting or of the cosmology's junction misses.
    """
    _check_sector(sector)
    settings = _settings_key(getattr(model, "cosmology", None))
    if store_id is not None:
        return (
            "store",
            int(store_id),
            _model_signature(model),
            float(k),
            sector,
            settings,
        )
    return ("obj", id(model), float(k), sector, settings)


def cached_exact_phase(
    model, k_exit, sector: str, z_grid, store_id: Optional[int] = None
) -> Tuple[ExactPhase, bool]:
    """
    The exact phase of one (model, k, sector), solved the first time it is asked for in this
    process and returned unchanged thereafter: ``(phase, reused)``. Prompts 22 and 23 call only
    this. A solve that does not pass raises ``KummerSolveError`` (with a note naming the model, k
    and the sector) and is not cached.
    """
    k = float(k_exit.k.k)
    key = exact_phase_cache_key(model, k, sector, store_id=store_id)
    entry = _EXACT_PHASE_CACHE.get(key)
    if entry is not None and entry.serves(model):
        _EXACT_PHASE_CACHE.move_to_end(key)
        return entry.phase, True

    phase = build_exact_phase(model, k_exit, sector, z_grid, store_id=store_id)

    _EXACT_PHASE_CACHE[key] = _ExactPhaseCacheEntry(
        phase, model, by_identity=store_id is None
    )
    _EXACT_PHASE_CACHE.move_to_end(key)
    while len(_EXACT_PHASE_CACHE) > EXACT_PHASE_CACHE_MAX_ENTRIES:
        _EXACT_PHASE_CACHE.popitem(last=False)
    return phase, False


def clear_exact_phase_cache() -> None:
    """Drop every cached solve. For tests; production never needs it."""
    _EXACT_PHASE_CACHE.clear()


def exact_phase_cache_size() -> int:
    """The number of solves currently cached."""
    return len(_EXACT_PHASE_CACHE)
