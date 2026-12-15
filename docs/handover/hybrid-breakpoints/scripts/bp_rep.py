"""
Prompt 19: the representation across declared break points, and the three treatments R1, R2, R3.

**Break points reach this module only as arguments.** Every function here that cares about break
points takes them as a list of points in t = ln(1+z) (``bps``), handed down by a harness that read
them from ``ComputeTargets.BackgroundModel._cosmology_break_points``. Nothing here imports a
cosmology, an equation of state or that function, and no break point is written here as a number.

What is taken from the copies unchanged:
- ``from_18/hybrid.py``: ``run_K`` (with its ``restart_state``, the variant "c" restart), ``solve_kc``
  (prompt 17's ``solve_segments`` with each attempt logged), ``strict_test``, ``fit_2theta``,
  ``phase_of``, ``stop_t``, ``k_segments``, ``alpha_lead``;
- ``from_18/from_17/p2_backgrounds.py``: ``match`` (production's matching formula,
  ``TkWKBIntegration.store`` / ``GkWKBIntegration.store``);
- ``from_18/from_16/ep_common.py``: ``leading`` (production's split of Q_z).

What is new here (stated in terms.md and the log):
1. ``Rep``: production's representation T = B sqrt(H_a/H) omega^-1/2 [e^F] sin(phi + delta), made of
   pieces. Piece 0 is anchored at the numerical stop. **At every declared point u below the stop
   the representation is re-matched** (terms.md §1.2): T and T' are taken from the piece above, read
   with the upper side's state and background at u + standoff and its phase carried to u -
   standoff; production's matching formula is applied at u - standoff with the lower side's
   omega, d ln omega/dz, epsilon and c_s^2; the piece below is anchored there. T and T' are then
   continuous at u.
2. ``Src``: where (y, p, R) comes from at a given t: K's states (stopped at every t read), K_c's
   ``Solution`` below the junction, and, for R2, an upper K_c ``Solution`` above the lowest
   re-selected point.
3. ``solve_upper``: R2's K_c on [u_b + standoff, t_top], with prompt 17's partition (``segments``)
   and the stricter test.

No Ray, no store, no lock. Nothing here changes production.
"""

import sys
from math import atan2, cos, exp, expm1, fmod, log1p, pi, sin, sqrt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import bp_common as bc  # noqa: E402,F401  (sets the paths to the copies)

import numpy as np  # noqa: E402

import ep_common as ep  # noqa: E402
import hybrid as hy  # noqa: E402
import kc_solver as kc  # noqa: E402
import p2_backgrounds as p2  # noqa: E402

TWO_PI = 2.0 * pi


def wrap(a):
    """a reduced to (-pi, pi]."""
    r = fmod(a, TWO_PI)
    if r > pi:
        r -= TWO_PI
    elif r <= -pi:
        r += TWO_PI
    return r


# ------------------------------------------------------------------------------------------
# the background a representation needs: production's tables, or a stand-in's closed forms
# ------------------------------------------------------------------------------------------


class Bg:
    """
    What the representation reads from a background: H, epsilon, c_s^2, the leading phase
    k xs.delta(z_a, z) and the friction F.delta(z_a, z). ``lead_delta`` and ``F_delta`` default to
    the model's own tables (``cs_tau`` for T, ``tau`` for G; ``friction_F``), exactly as
    ``p2_hybrid.represent`` reads them; a stand-in passes closed forms.
    """

    def __init__(self, model, sector, k, lead_delta=None, F_delta=None):
        self.model, self.sector, self.k = model, sector, float(k)
        f = model.functions
        self.f = f
        if lead_delta is None:
            xs = f.cs_tau if sector == "T" else f.tau

            def lead_delta(za, z, _xs=xs, _k=self.k):
                return _k * float(_xs.delta(za, z))

        if F_delta is None:

            def F_delta(za, z, _f=f):
                return float(_f.friction_F.delta(za, z))

        self.lead_delta = lead_delta
        self.F_delta = F_delta

    def local(self, z, y, p, z_at=None):
        """
        omega, d ln omega/dz, d ln M/dz, H from the state (y, p) read at z, with the background
        read at z. With ``z_at`` (a break point's own redshift), alpha = (1+z) omega is formed at
        z (one side's standoff point) and converted to omega, d ln omega/dz and d ln M/dz at
        1 + z_at, so that both sides of a point are read at the same 1 + z.
        """
        f = self.f
        s = 1.0 + z if z_at is None else 1.0 + z_at
        alpha = (
            (1.0 + z) * sqrt(ep.leading(self.model, self.sector, self.k, z)) * exp(y)
        )
        omega = alpha / s
        dlno = (p - 1.0) / s
        eps = f.epsilon(z)
        dlnM = -eps / (2.0 * s) - 0.5 * dlno
        if self.sector == "T":
            dlnM += 1.5 * (1.0 + f.wPerturbations(z)) / s
        return omega, dlno, dlnM, f.Hubble(z)


# ------------------------------------------------------------------------------------------
# where (y, p, R) comes from
# ------------------------------------------------------------------------------------------


class Src:
    """
    (y, p, R) at t. Above ``t_up`` (R2 only) from ``upper`` (a K_c Solution); above ``t_j`` from
    K's states, which must have been stopped at that t (the copy's ``stop_t`` maps a t inside a
    standoff gap to the nearer segment end, as prompt 18's readings do); at and below ``t_j``
    from K_c's Solution, prompt 18's ``Joined``.
    """

    def __init__(self, t_j, K, kc_sol, upper=None, t_up=None):
        self.t_j, self.K, self.kc_sol = t_j, K, kc_sol
        self.upper, self.t_up = upper, t_up
        self.segsK = K["segments"] if K is not None else []

    def state(self, t, side=None):
        if self.upper is not None and t >= self.t_up - 1e-15:
            iv, y, p, R = self.upper.state(t, side)
            return y, p, R, iv.failed
        if t > self.t_j:
            tt = hy.stop_t(t, self.segsK)
            st = self.K["states"].get(tt)
            if st is None:
                raise KeyError(f"K was not stopped at t={t!r}")
            return st[0], st[1], st[2], self.K["status"] != "ok"
        iv, y, p, R = self.kc_sol.state(t, side)
        return y, p, R, iv.failed


# ------------------------------------------------------------------------------------------
# the representation, piece by piece
# ------------------------------------------------------------------------------------------


class Piece:
    """One piece: anchored at z_a (t_a), with B, delta, H_a and R_a; valid for t in (t_lo, t_a]."""

    def __init__(self, bg, src, z_a, t_a, R_a, B, delta, H_a, t_lo):
        self.bg, self.src = bg, src
        self.z_a, self.t_a, self.R_a = z_a, t_a, R_a
        self.B, self.delta, self.H_a = B, delta, H_a
        self.t_lo = t_lo

    def phase(self, z, R):
        """phi(z) = -(k xs.delta(z_a, z) + R_a - R), zero at the anchor."""
        return -(self.bg.lead_delta(self.z_a, z) + self.R_a - R)

    def amp(self, z, omega, H):
        a = self.B * sqrt(self.H_a / H / omega)
        if self.bg.sector == "T":
            a *= exp(self.bg.F_delta(self.z_a, z))
        return a

    def eval_with(self, z, y, p, R, z_phase=None):
        """
        T, T', envelope, omega, dlnM, total phase at z from the state (y, p, R) read at z. With
        ``z_phase`` (a break point's own redshift), the phase, the friction integral and 1 + z are
        taken there, and the state and the background at z (the upper side's standoff point).
        """
        omega, dlno, dlnM, H = self.bg.local(z, y, p, z_at=z_phase)
        zp = z if z_phase is None else z_phase
        ph = self.phase(zp, R) + self.delta
        a = self.amp(zp, omega, H)
        T = a * sin(ph)
        Tp = T * dlnM + a * omega * cos(ph)
        return T, Tp, abs(a), omega, dlnM, ph


class Rep:
    """
    The representation from the numerical stop down: piece 0 matched at the stop to (v, v'), then
    one re-match at every declared point (``bps``, in t) between the stop and ``t_bottom``.
    """

    def __init__(self, bg, src, z_s, v, vp, bps, standoff, t_bottom, rematch=True):
        self.bg, self.src, self.so = bg, src, standoff
        t_s = log1p(z_s)
        y, p, R, failed = src.state(t_s)
        omega, dlno, dlnM, H = bg.local(z_s, y, p)
        B, d = p2.match(bg.model, bg.sector, z_s, omega, dlno, v, vp)
        self.failed = failed
        below = sorted([u for u in bps if t_bottom < u < t_s], reverse=True)
        self.points = below
        self.pieces = []
        self.rematches = []
        piece = Piece(bg, src, z_s, t_s, R, B, d, H, below[0] if below else -1e300)
        self.pieces.append(piece)
        for i, u in enumerate(below):
            t_hi, t_lo = u + standoff, u - standoff
            z_hi, z_lo, z_b = expm1(t_hi), expm1(t_lo), expm1(u)
            yh, ph_, Rh, fh = src.state(t_hi, "hi")
            yl, pl, Rl, fl = src.state(t_lo, "lo")
            self.failed = self.failed or fh or fl
            # the piece above at the point itself: its state and the upper side's background
            # read at u + standoff, its phase, friction integral and 1 + z at u
            T_up, Tp_up, env_up, om_hi, dlnM_hi, ph_up = piece.eval_with(
                z_hi, yh, ph_, Rh, z_phase=z_b
            )
            # the lower side: state and background at u - standoff, 1 + z at u
            om_lo, dlno_lo, dlnM_lo, H_lo = bg.local(z_lo, yl, pl, z_at=z_b)
            H_hi = bg.f.Hubble(z_hi)
            t_next = below[i + 1] if i + 1 < len(below) else -1e300
            # the un-re-matched equivalents at the point: the piece above's amplitude constant
            # carried there with the lower side's H, and its phase there
            B_equiv = piece.B * sqrt(piece.H_a / H_lo)
            if bg.sector == "T":
                B_equiv *= exp(bg.F_delta(piece.z_a, z_b))
            rec = {
                "u": u,
                "z": z_b,
                "T_up": T_up,
                "Tp_up": Tp_up,
                "phase_up": ph_up,
                "B_up": piece.B,
                "delta_up": piece.delta,
                "B_equiv": B_equiv,
                "H_jump_half": 0.5 * (H_lo / H_hi - 1.0),
                "alpha_jump": om_lo / om_hi - 1.0,
                "p_over_2alpha_jump": pl / (2.0 * om_lo * (1.0 + z_b))
                - ph_ / (2.0 * om_hi * (1.0 + z_b)),
                "dlnM_jump_over_omega": (dlnM_lo - dlnM_hi) / om_hi,
                "eps_jump": bg.f.epsilon(z_lo) - bg.f.epsilon(z_hi),
            }
            if rematch:
                # production's matching formula on the lower side (epsilon and c_s^2 read at
                # u - standoff), anchored at the point
                B2, d2 = p2.match(
                    bg.model, bg.sector, z_lo, om_lo, dlno_lo, T_up, Tp_up
                )
                rec.update(
                    {
                        "B_lo": B2,
                        "delta_lo": d2,
                        "B_ratio": B2 / B_equiv - 1.0,
                        "delta_diff": wrap(d2 - ph_up),
                    }
                )
                piece = Piece(bg, src, z_b, u, Rl, B2, d2, H_lo, t_next)
            else:
                # no re-match: the same constants carried on, prompt 18's representation
                piece = Piece(
                    bg,
                    src,
                    piece.z_a,
                    piece.t_a,
                    piece.R_a,
                    piece.B,
                    piece.delta,
                    piece.H_a,
                    t_next,
                )
            self.rematches.append(rec)
            self.pieces.append(piece)

    def piece_at(self, t):
        for pc in self.pieces:
            if t > pc.t_lo:
                return pc
        return self.pieces[-1]

    def at(self, z, side=None):
        t = log1p(z)
        pc = self.piece_at(t)
        y, p, R, failed = self.src.state(t, side)
        return pc.eval_with(z, y, p, R)

    def anchor_check(self):
        """(T - v, T' - vp) at the stop: zero to rounding if the form inverts the match."""
        pc = self.pieces[0]
        y, p, R, _ = self.src.state(pc.t_a)
        T, Tp, *_ = pc.eval_with(pc.z_a, y, p, R)
        return T, Tp


# ------------------------------------------------------------------------------------------
# K_c on R2's upper segment
# ------------------------------------------------------------------------------------------


def segments(model, sector, k, t_bot, t_top, bps, standoff):
    """
    Prompt 17's partition of [t_bot, t_top] (``p2_backgrounds.segments_for`` in t): cut at every
    point of ``bps`` strictly inside, each piece one interval per decade of x, bisected.
    """
    inside = [u for u in bps if t_bot < u < t_top]
    cuts = [t_bot]
    for u in inside:
        cuts += [u - standoff, u + standoff]
    cuts.append(t_top)
    xs = model.functions.cs_tau if sector == "T" else model.functions.tau
    segs = []
    for ta, tb in zip(cuts[0::2], cuts[1::2]):
        x_big = k * float(xs(expm1(ta)))
        x_small = k * float(xs(expm1(tb)))
        segs.append((ta, tb, kc.n_decades(x_small, x_big), True))
    return segs


def solve_upper(model, sector, k, t_bot, t_top, bps, standoff, tol, degree):
    """
    R2's K_c on [t_bot, t_top] (t_bot = u_b + standoff). Returns the Solution, the summary with
    the stricter test, and whether it is available: every interval accepted and the test held.
    """
    segs = segments(model, sector, k, t_bot, t_top, bps, standoff)
    ivs, att, qe, log_ = hy.solve_kc(model, sector, k, segs, tol, degree)
    st = hy.strict_test(ivs, log_)
    failed = [(iv.ta, iv.tb) for iv in ivs if iv.failed]
    xs = model.functions.cs_tau if sector == "T" else model.functions.tau
    span = 2.0 * k * (float(xs(expm1(t_bot))) - float(xs(expm1(t_top))))
    return (
        kc.Solution(ivs),
        {
            "segments": len(segs),
            "intervals": len(ivs),
            "attempts": att,
            "failed": len(failed),
            "failed_t": failed,
            "q_evals": qe,
            "strict": st,
            "span_rad": span,
            "available": (not failed) and st["holds"],
        },
    )


# ------------------------------------------------------------------------------------------
# the ripple
# ------------------------------------------------------------------------------------------


def ripple_fits(model, sector, k, steps, t_lo, t_hi, ref_state=None):
    """
    The 2 theta amplitude in y (= the relative ripple in alpha), in d ln M/dz over its scale, and
    M's (half of alpha's), on K's accepted step ends with t_lo <= t <= t_hi, fitted as prompt 18
    fitted it (``hybrid.fit_2theta``: Chebyshev degree 20 in t plus cos 2 theta, sin 2 theta).
    With ``ref_state`` (a callable t -> (y, p, R) of a non-oscillatory solution on the same
    window), also the fit of the difference, Chebyshev degree 4 plus the same two columns (prompt
    18's log addendum 1).
    """
    pts = [s for s in steps if t_lo <= s[0] <= t_hi]
    out = {"points": len(pts), "cycles": None}
    if len(pts) < 2:
        out.update({"y": None, "dlnM": None, "M": None, "diff_y": None})
        return out
    t0, y0, p0, R0 = pts[0]
    ths = [hy.phase_of(model, sector, k, s[0], t0, s[3], R0) for s in pts]
    out["cycles"] = abs(ths[-1] - ths[0]) / TWO_PI
    rd = [hy.reading(model, sector, k, s[0], s[1], s[2], s[3]) for s in pts]
    ts = [s[0] for s in pts]
    # d ln M/dz's ripple over one scale for the window (the mean of its scale there: |d ln M/dz|
    # for T, epsilon/(2(1+z)) for G), and over the mean omega (its weight in T')
    scale = float(np.mean([r["dlnM_scale"] for r in rd]))
    om_mean = float(np.mean([r["omega"] for r in rd]))
    ay, rms_y, n = hy.fit_2theta(ts, [s[1] for s in pts], ths)
    aM, rms_M, _ = hy.fit_2theta(ts, [r["dlnM"] for r in rd], ths)
    out.update(
        {
            "y": ay,
            "y_rms": rms_y,
            "dlnM": None if aM is None else aM / scale,
            "dlnM_over_omega": None if aM is None else aM / om_mean,
            "dlnM_rms": None if rms_M is None else rms_M / scale,
            "M": None if ay is None else 0.5 * ay,
        }
    )
    if ref_state is not None:
        refs = [ref_state(t) for t in ts]
        dy = [s[1] - r[0] for s, r in zip(pts, refs)]
        dM = []
        for s, r, rr in zip(pts, refs, rd):
            r2 = hy.reading(model, sector, k, s[0], r[0], r[1], r[2])
            dM.append((rr["dlnM"] - r2["dlnM"]) / scale)
        a1, r1, _ = hy.fit_2theta(ts, dy, ths, degree=4, min_points=12)
        a2, r2_, _ = hy.fit_2theta(ts, dM, ths, degree=4, min_points=12)
        out.update(
            {"diff_y": a1, "diff_y_rms": r1, "diff_dlnM": a2, "diff_dlnM_rms": r2_}
        )
    else:
        out["diff_y"] = None
    return out
