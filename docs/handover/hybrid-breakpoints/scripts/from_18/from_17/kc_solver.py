"""
Prompt 17: prompt 16's K_c solver, adapted. Its arithmetic is from_16/s04_Kc.py's ``Interval`` line
for line; what is new is stated here and in the log, and classified there.

What is taken from the copy unchanged (imported from from_16/):
- ``s04_Kc.cheb_D`` (Trefethen's differentiation matrix) and ``s04_Kc.cheb_coeffs``;
- ``ep_common.leading`` and ``ep_common.correction``, production's split of Q_z.

What is new:
1. **The degree is a parameter** (s04 fixes DEGREE = 24 at module level). At degree 24 this
   ``Interval`` is s04's: ``c01_solver_equivalence.py`` checks that its nodes, y, alpha, residual,
   trailing coefficients and condition numbers equal s04's bit for bit on the control cell.
2. **The partition is a list of segments**, each partitioned on its own: one interval per decade of
   the sector's x, uniform in t (prompt 16's rule), or a single interval that is never bisected
   (Part 1's top interval). A segment's ends may be break points; the caller stands them off.
3. **Readings the copy did not take:** the accepted Newton update (for the phase budget), the
   actual phase crossed on an interval, the normal-form coefficient on the nodes, alpha' at the
   ends (for the jumps), and Clenshaw-Curtis weights for integrals over the nodes.

Nothing here changes production. No Ray, no store, no lock.
"""

import sys
from math import ceil, exp, expm1, log, log1p, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE / "from_16") not in sys.path:
    sys.path.insert(0, str(HERE / "from_16"))

import numpy as np  # noqa: E402
from numpy.polynomial import chebyshev as npcheb  # noqa: E402

import ep_common as ep  # noqa: E402
import s04_Kc  # noqa: E402

np.seterr(all="ignore")

NEWTON_MAX = s04_Kc.NEWTON_MAX  # 30
TRAILING = s04_Kc.TRAILING  # 3
MAX_DEPTH = s04_Kc.MAX_DEPTH  # 6
COND_LIMIT = s04_Kc.COND_LIMIT  # 1e12

_OPS = {}


def operators(degree):
    """Lobatto nodes, D and D^2 for one degree, as s04 forms them at module level."""
    if degree not in _OPS:
        xi, dxi = s04_Kc.cheb_D(degree)
        _OPS[degree] = (xi, dxi, dxi @ dxi, cc_weights(degree))
    return _OPS[degree]


def cc_weights(n):
    """Clenshaw-Curtis weights on [-1, 1] for the Lobatto nodes cos(pi j/n), j = 0..n."""
    theta = np.pi * np.arange(n + 1) / n
    w = np.zeros(n + 1)
    v = np.ones(n - 1)
    if n % 2 == 0:
        w[0] = w[n] = 1.0 / (n * n - 1)
        for kk in range(1, n // 2):
            v -= 2.0 * np.cos(2 * kk * theta[1:-1]) / (4 * kk * kk - 1)
        v -= np.cos(n * theta[1:-1]) / (n * n - 1)
    else:
        w[0] = w[n] = 1.0 / (n * n)
        for kk in range(1, (n - 1) // 2 + 1):
            v -= 2.0 * np.cos(2 * kk * theta[1:-1]) / (4 * kk * kk - 1)
    w[1:-1] = 2.0 * v / n
    return w


class Interval:
    """from_16/s04_Kc.Interval with the degree as a parameter, and the readings of item 3 above."""

    def __init__(self, model, sector, k, ta, tb, depth, degree=24, counter=None):
        XI, DXI, D2XI, W = operators(degree)
        self.degree = degree
        self.ta, self.tb, self.depth = ta, tb, depth
        L = tb - ta
        self.L = L
        self.t = ta + (XI + 1.0) * L / 2.0
        self.D1 = DXI * (2.0 / L)
        self.D2 = D2XI * (2.0 / L) ** 2
        self.W = W * (L / 2.0)
        f = model.functions
        a, Cq, rl, QA = [], [], [], []
        for t in self.t:
            z = expm1(t)
            s = exp(t)
            A = ep.leading(model, sector, k, z)
            C = ep.correction(model, sector, k, z)
            a.append(s * sqrt(A))
            Cq.append(s * s * C - 0.25)
            rl.append(C / A)
            QA.append((A, C))
        self.a = np.array(a)
        self.qr = np.array(Cq)
        self.c_over_a = np.array(rl)
        self.QA = QA
        self.q_evals = degree + 1
        tc = 0.5 * (ta + tb)
        zc, sc = expm1(tc), exp(tc)
        if sector == "T":
            g = (
                1.0
                + sc * f.d_wPerturbations_dz(zc) / (2.0 * f.wPerturbations(zc))
                - f.epsilon(zc)
            )
        else:
            g = 1.0 - f.epsilon(zc)
        self.q_evals += 1
        ln_a = np.log(self.a)
        Ac = ep.leading(model, sector, k, zc)
        line = log(sc * sqrt(Ac)) + g * (self.t - tc)
        self.g = g
        self.rest = ln_a - line
        if counter is not None:
            counter[0] += self.q_evals

    def residual(self, y):
        u = self.rest + y
        r1 = self.g + self.D1 @ u
        r2 = self.D2 @ u
        S = r2 - 0.5 * r1 * r1
        a2 = self.a * self.a
        return np.expm1(2.0 * y) - self.qr / a2 + S / (2.0 * a2), r1

    def jacobian(self, y, r1):
        a2 = self.a * self.a
        return np.diag(2.0 * np.exp(2.0 * y)) + (self.D2 - r1[:, None] * self.D1) / (
            2.0 * a2[:, None]
        )

    def y0(self):
        y = np.empty_like(self.a)
        for i, ca in enumerate(self.c_over_a):
            y[i] = 0.5 * log1p(ca) if ca > -0.75 else -log(2.0)
        return y

    def newton(self, tol):
        y = self.y0()
        self.newton_steps = 0
        self.converged = False
        self.dy_last = np.full_like(y, np.nan)
        for it in range(NEWTON_MAX):
            F, r1 = self.residual(y)
            J = self.jacobian(y, r1)
            try:
                dy = np.linalg.solve(J, -F)
            except np.linalg.LinAlgError:
                break
            if not np.all(np.isfinite(dy)):
                break
            y = y + dy
            self.newton_steps = it + 1
            self.dy_last = dy
            F2, r1b = self.residual(y)
            if np.max(np.abs(dy)) <= tol and np.max(np.abs(F2)) <= tol:
                self.converged = True
                break
        F, r1 = self.residual(y)
        J = self.jacobian(y, r1)
        self.cond = float(np.linalg.cond(J))
        self.y = y
        self.r1 = r1
        self.res = float(np.max(np.abs(F)))
        alpha = self.a * np.exp(y)
        ca = s04_Kc.cheb_coeffs(alpha)
        self.trailing = float(np.max(np.abs(ca[-TRAILING:])) / np.max(np.abs(alpha)))
        self.accepted = bool(self.converged and self.trailing <= tol)
        self.alpha = alpha
        self.two_omega_L = float(2.0 * np.min(alpha) * self.L)
        # the phase actually crossed: 2 int alpha dt over the interval (Clenshaw-Curtis)
        self.two_phase = float(2.0 * np.dot(self.W, alpha))
        # the a-priori phase bound of the accepted update: int alpha_lead |dy| dt
        self.phase_bound = float(np.dot(self.W, self.a * np.abs(self.dy_last)))
        return self.accepted

    def interp(self, values):
        coef = s04_Kc.cheb_coeffs(values)
        return npcheb.Chebyshev(coef, domain=[self.ta, self.tb])

    def finish(self):
        """Interpolants of y, d ln alpha/dt and the residual phase's integrand."""
        self.Y = self.interp(self.y)
        self.P = self.interp(self.r1)
        self.G = self.interp(self.a * np.expm1(self.y))
        self.Rint = self.G.integ(lbnd=self.ta)
        self.R_span = float(self.Rint(self.tb))

    def Qz_on_nodes(self):
        """The code's normal-form coefficient in z, Q_z = A + C, on the nodes (min, max)."""
        q = np.array([A + C for A, C in self.QA])
        return float(np.min(q)), float(np.max(q))


def n_decades(x_lo, x_hi):
    return max(1, int(ceil(np.log10(x_hi / x_lo) - 1e-12)))


def solve_segments(model, sector, k, segments, tol, degree=24, max_depth=MAX_DEPTH):
    """
    ``segments``: a list of (ta, tb, n0, bisect). Each is partitioned uniform in t into n0
    intervals. An interval that is not accepted is bisected, to at most ``max_depth`` levels, when
    ``bisect`` is true; otherwise it is kept as it came out. Returns the intervals sorted by ta,
    the attempts and the Q evaluations.
    """
    counter = [0]
    done = []
    attempts = 0
    for ta0, tb0, n0, bisect in segments:
        edges = np.linspace(ta0, tb0, n0 + 1)
        todo = [(float(a), float(b), 0) for a, b in zip(edges[:-1], edges[1:])]
        while todo:
            ta, tb, d = todo.pop(0)
            iv = Interval(model, sector, k, ta, tb, d, degree, counter)
            attempts += 1
            ok = iv.newton(tol)
            if ok or (not bisect) or d >= max_depth:
                iv.failed = not ok
                done.append(iv)
            else:
                tm = 0.5 * (ta + tb)
                todo[0:0] = [(ta, tm, d + 1), (tm, tb, d + 1)]
    done.sort(key=lambda v: v.ta)
    return done, attempts, counter[0]


class Solution:
    """
    The joined solution: y, d ln alpha/dt and the residual phase R(t) = int_{t_lo}^{t} alpha_lead
    expm1(y) dt, continuous across joins. A gap between adjacent intervals (a break point's two
    standoffs) is bridged by the trapezoid of the two sides' integrands, and its width recorded.
    """

    def __init__(self, ivs):
        self.ivs = ivs
        R0 = 0.0
        self.gaps = []
        prev = None
        for iv in ivs:
            iv.finish()
            if prev is not None:
                gap = iv.ta - prev.tb
                if gap > 0.0:
                    gi = 0.5 * gap * (float(prev.G(prev.tb)) + float(iv.G(iv.ta)))
                    R0 += gi
                    self.gaps.append((prev.tb, iv.ta, gi))
            iv.R0 = R0
            R0 += iv.R_span
            prev = iv

    def locate(self, t, side=None):
        """The interval holding t; ``side`` 'lo'/'hi' picks the one below/above a gap or join."""
        cands = [iv for iv in self.ivs if iv.ta - 1e-14 <= t <= iv.tb + 1e-14]
        if not cands:
            # t inside a standoff gap: take the nearer side
            below = [iv for iv in self.ivs if iv.tb < t]
            above = [iv for iv in self.ivs if iv.ta > t]
            if side == "hi" and above:
                return above[0]
            if below:
                return below[-1]
            return above[0]
        if side == "hi":
            return cands[-1]
        return cands[0]

    def state(self, t, side=None):
        iv = self.locate(t, side)
        tt = min(max(t, iv.ta), iv.tb)
        y = float(iv.Y(tt))
        p = float(iv.P(tt))
        R = iv.R0 + float(iv.Rint(tt))
        return iv, y, p, R
