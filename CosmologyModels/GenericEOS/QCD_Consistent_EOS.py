"""
The consistent QCD equation of state (``prompts/qcd-consistent-eos`` prompt 01).

``g_rho``, ``g_s``, ``w`` and ``c_s^2`` all follow from one smooth pressure function, fitted by
``tools/build_qcd_consistent_eos.py`` to the table published with Saikawa & Shirai
(arXiv:1803.01038). This module reads the fitted coefficients and evaluates them. It needs neither
the table nor the tool.

``QCD_EOS`` holds the same paper's fitting functions, and is kept as it is so that published work
built on them can be compared with. Its ``g_rho`` and ``g_s`` are two separate fits that do not
satisfy ``d rho = T ds`` together (``[00-the-g-rho-and-g-s-fits-disagree]``).
"""

import json
from bisect import bisect_right
from functools import lru_cache
from math import factorial, log
from pathlib import Path
from typing import List, NamedTuple, Sequence, Tuple

import numpy as np
from scipy.interpolate import BSpline

from CosmologyModels.GenericEOS.GenericEOS import GenericEOSBase
from CosmologyModels.model_ids import QCD_CONSISTENT_EOS_IDENTIFIER
from Units.base import UnitsLike

DATA_FILE = Path(__file__).with_name("qcd_consistent_eos.json")

# The construction this class evaluates. It changes whenever the coefficients or the formulas below
# do, or the derivatives QCD_Consistent_Cosmology forms from them, so that a datastore key holding it
# never serves rows computed with other ones.
#
#   version | what
#   --------+-------------------------------------------------------------------------------------
#      1    | the fit at degree 6. No datastore ever held it: the exact phase refuses it
#      2    | the fit at degree 8 (prompts/qcd-consistent-eos/README.md section 6 D8)
#      3    | the coefficients of 2, and exact derivatives of H and c_s^2 in place of splines of
#           | them (section 6 D10). The source grid moves with them, and so does every T and G
CONSTRUCTION_VERSION = 3


class ConsistentEOSTable(NamedTuple):
    """
    ``g_rho`` and ``g_s`` as one polynomial per knot interval, in ``x = ln(T/GeV)``.

    On ``[knots[i], knots[i+1])`` each is ``sum_n c[i][n] (x - knots[i])^n``. Below ``knots[0]``,
    which is ``ln T_c``, they are the two constants.
    """

    knots: List[float]
    G: List[List[float]]
    Gs: List[List[float]]
    G_cold: float
    Gs_cold: float
    T_max_GeV: float


def pieces_from_splines(
    pressure: BSpline, entropy: BSpline
) -> Tuple[List[float], List[List[float]], List[List[float]]]:
    """
    Turn the two fitted splines into the polynomial pieces of ``g_rho`` and ``g_s``.

    One pressure function, because ``s = dp/dT`` and ``rho = T s - p`` then give, with
    ``p = (pi^2/90) g_p T^4`` and ``' = d/d ln T``,

        g_rho = g_p + g_p'/3,        g_s = g_p + g_p'/4 + h,

    which satisfy ``d rho = T ds`` exactly wherever ``h = 0``, whatever ``g_p`` is
    (``prompts/qcd-consistent-eos/AUDIT.md`` section 4). ``h`` is the entropy that the decoupled
    neutrinos add below 10 MeV, where one temperature no longer describes everything (section 5). It
    is built only of B-splines that end at or below 10 MeV, so it leaves with all but its highest
    derivative zero and there is no join.

    :param pressure: g_p(x)
    :param entropy: h(x), zero above the top of its base interval
    :return: ascending breakpoints, and for each interval the Taylor coefficients of g_rho and g_s
    """
    k = pressure.k
    h_top = entropy.t[-entropy.k - 1]

    bottom, top = pressure.t[k], pressure.t[-k - 1]
    knots = np.unique(np.concatenate([pressure.t, entropy.t[entropy.t <= h_top]]))
    knots = knots[(knots >= bottom) & (knots <= top)]
    starts = knots[:-1]

    # derivatives at the left end of each interval. BSpline evaluates a derivative that steps at a
    # knot from the right, which is the side wanted here.
    def derivatives(spline: BSpline, x):
        return [spline(x)] + [spline.derivative(n)(x) for n in range(1, k + 1)]

    p = np.array(derivatives(pressure, starts) + [np.zeros_like(starts)])
    h = np.zeros_like(p)
    inside = starts < h_top
    h[: k + 1, inside] = derivatives(entropy, starts[inside])

    scale = np.array([1.0 / factorial(n) for n in range(k + 1)])[:, None]
    G = (p[:-1] + p[1:] / 3.0) * scale
    Gs = (p[:-1] + p[1:] / 4.0 + h[:-1]) * scale

    return knots.tolist(), G.T.tolist(), Gs.T.tolist()


@lru_cache(maxsize=None)
def load_table(path: Path = DATA_FILE) -> ConsistentEOSTable:
    """Read a coefficient file. Each file is read once per process."""
    try:
        document = json.loads(Path(path).read_text())
    except FileNotFoundError as e:
        raise RuntimeError(
            f'QCD_Consistent_EOS: the coefficient file "{path}" is missing. It is written by '
            f"tools/build_qcd_consistent_eos.py and committed with the code."
        ) from e

    construction = document.get("construction")
    if construction != CONSTRUCTION_VERSION:
        raise RuntimeError(
            f'QCD_Consistent_EOS: the coefficient file "{path}" holds construction '
            f"{construction!r}, but this class evaluates construction {CONSTRUCTION_VERSION}"
        )

    degree = document["settings"]["degree"]
    splines = [
        BSpline(
            np.array(document[name]["knots"]),
            np.array(document[name]["coefficients"]),
            degree,
        )
        for name in ("pressure", "entropy")
    ]
    knots, G, Gs = pieces_from_splines(*splines)

    return ConsistentEOSTable(
        knots=knots,
        G=G,
        Gs=Gs,
        G_cold=document["G_cold"],
        Gs_cold=document["Gs_cold"],
        T_max_GeV=document["T_max_GeV"],
    )


def _value(c: Sequence[float], d: float) -> float:
    v = 0.0
    for a in reversed(c):
        v = v * d + a
    return v


def _value_and_slope(c: Sequence[float], d: float) -> Tuple[float, float]:
    v = v1 = 0.0
    for a in reversed(c):
        v1 = v1 * d + v
        v = v * d + a
    return v, v1


def _value_and_two_slopes(c: Sequence[float], d: float) -> Tuple[float, float, float]:
    v = v1 = v2 = 0.0
    for a in reversed(c):
        v2 = v2 * d + v1
        v1 = v1 * d + v
        v = v * d + a
    return v, v1, 2.0 * v2


def _four_log_slopes(c: Sequence[float], d: float) -> Tuple[float, float, float, float]:
    """The first four derivatives of ln f, for the polynomial f with Taylor coefficients c."""
    v = v1 = v2 = v3 = v4 = 0.0
    for a in reversed(c):
        v4 = v4 * d + v3
        v3 = v3 * d + v2
        v2 = v2 * d + v1
        v1 = v1 * d + v
        v = v * d + a
    # f^(n)/f
    f1, f2, f3, f4 = v1 / v, 2.0 * v2 / v, 6.0 * v3 / v, 24.0 * v4 / v
    f1_2 = f1 * f1
    return (
        f1,
        f2 - f1_2,
        f3 - 3.0 * f1 * f2 + 2.0 * f1 * f1_2,
        f4 - 4.0 * f1 * f3 - 3.0 * f2 * f2 + 12.0 * f1_2 * f2 - 6.0 * f1_2 * f1_2,
    )


class QCD_Consistent_EOS(GenericEOSBase):
    """
    The equation of state built from one pressure function (see :func:`pieces_from_splines`).

    **What was fitted.** The table's ``g_rho`` and ``g_s``, and two combinations of them that the
    table knows better than it knows their slopes:

    - above 10 MeV ``12 (g_rho - g_s)``, which must equal ``g_p'``. It is the trace anomaly, which
      the paper computes first. Near 50 GeV the table's own slopes disagree with it, and an
      independent calculation (Laine & Meyer, arXiv:1503.04935) agrees with it (AUDIT.md section 4);
    - below 10 MeV the ``w`` that energy conservation implies. The table steps by 1.7e-4 in
      ``g_rho`` at 10 MeV, and without this the fit turns the step into a wiggle that takes
      ``c_s^2`` above 1/3 (AUDIT.md section 7).

    **No break points.** One set of formulas holds for the whole range and every function is smooth,
    so the two declarations inherited from the base class are left empty.
    """

    accepts_arrays = True

    def __init__(self, units: UnitsLike, data_file: Path = DATA_FILE):
        """
        :param units: units of the temperatures passed to the methods below
        :param data_file: coefficients to use instead of the committed ones. For measurements of
            other fits only: a datastore key records CONSTRUCTION_VERSION, not this.
        """
        GenericEOSBase.__init__(self, units)

        table = load_table(data_file)
        self._GeV = units.GeV
        self._knots = table.knots
        self._G = table.G
        self._Gs = table.Gs
        self._G_cold = table.G_cold
        self._Gs_cold = table.Gs_cold
        self._T_max_GeV = table.T_max_GeV
        self._ln_T_cold = table.knots[0]
        self._last = len(table.G) - 1
        # the same numbers for an array of temperatures: coefficient first, then interval, so that
        # the Horner helpers above take a column of coefficients where they take a number
        self._knots_array = np.array(table.knots)
        self._G_array = np.array(table.G).T.copy()
        self._Gs_array = np.array(table.Gs).T.copy()

    @property
    def name(self):
        return "Consistent QCD equation of state from the Saikawa & Shirai table (arXiv:1803.01038)"

    @property
    def type_id(self) -> int:
        return QCD_CONSISTENT_EOS_IDENTIFIER

    def _locate(self, T: float) -> Tuple[int, float]:
        """
        The interval holding temperature T, and the distance in ln T from its left end. The interval
        is -1 at and below T_c, where g_rho and g_s are constant.
        """
        T_in_GeV = T / self._GeV

        # QCD_EOS returns 106.75 above its range, which is a jump in H(z)
        if T_in_GeV > self._T_max_GeV:
            raise ValueError(
                f"QCD_Consistent_EOS: temperature T = {T_in_GeV:.6g} GeV is above "
                f"{self._T_max_GeV:.6g} GeV, where the table this equation of state is built from ends"
            )

        x = log(T_in_GeV)
        if x <= self._ln_T_cold:
            return -1, 0.0

        i = bisect_right(self._knots, x) - 1
        if i > self._last:
            i = self._last
        return i, x - self._knots[i]

    def _locate_array(self, T: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        _locate() for an array. The cold temperatures come back as a mask, and are given interval 0
        so that the index is valid; the caller replaces what it computes there.
        """
        T_in_GeV = T / self._GeV
        above = np.flatnonzero(T_in_GeV > self._T_max_GeV)
        if above.size > 0:
            self._locate(float(T[above[0]]))  # raises

        x = np.log(T_in_GeV)
        cold = x <= self._ln_T_cold
        i = np.searchsorted(self._knots_array, x, side="right") - 1
        i = np.where(cold, 0, np.minimum(i, self._last))
        return cold, i, x - self._knots_array[i]

    def G(self, T: float) -> float:
        """
        Compute effective number of bosonic degrees of freedom g(T) for the energy, at temperature T.
        T should be regarded as a dimensionful quantity, measured in the given UnitsLike system
        :param T: dimensionful temperature T
        :return: dimensionless number representing g(T)
        """
        if isinstance(T, np.ndarray):
            cold, i, d = self._locate_array(T)
            return np.where(cold, self._G_cold, _value(self._G_array[:, i], d))
        i, d = self._locate(T)
        if i < 0:
            return self._G_cold
        return _value(self._G[i], d)

    def Gs(self, T: float) -> float:
        """
        Compute effective number of bosonic degrees of freedom g_S(T) for the entropy, at temperature T
        T should be regarded as a dimensionful quantity, measured in the given UnitsLike system
        :param T: dimensionful temperature T
        :return: dimensionless number representing g_S(T)
        """
        i, d = self._locate(T)
        if i < 0:
            return self._Gs_cold
        return _value(self._Gs[i], d)

    def dlnGs_dlnT(self, T: float) -> float:
        """
        Compute d ln g_S / d ln T, the analytic derivative of Gs(T).
        :param T: dimensionful temperature T
        :return: dimensionless slope
        """
        i, d = self._locate(T)
        if i < 0:
            return 0.0
        Gs, Gs1 = _value_and_slope(self._Gs[i], d)
        return Gs1 / Gs

    def w(self, T: float) -> float:
        """
        Equation of state parameter p/rho of all the radiation, from conservation of energy and of
        total entropy:

            w = (4 + d ln g_rho/d ln T) / (3 + d ln g_s/d ln T) - 1.

        The base class's 4 g_s / (3 g_rho) - 1 assumes one temperature for everything. It equals this
        above 10 MeV, and is wrong below, where the neutrinos have decoupled: near 0.16 MeV it gives
        0.40 for 0.30 (prompts/qcd-consistent-eos/AUDIT.md section 5).
        :param T: dimensionful temperature T
        :return: dimensionless w
        """
        if isinstance(T, np.ndarray):
            cold, i, d = self._locate_array(T)
            G, G1 = _value_and_slope(self._G_array[:, i], d)
            Gs, Gs1 = _value_and_slope(self._Gs_array[:, i], d)
            return np.where(cold, 1.0 / 3.0, (4.0 + G1 / G) / (3.0 + Gs1 / Gs) - 1.0)
        i, d = self._locate(T)
        if i < 0:
            return 1.0 / 3.0
        G, G1 = _value_and_slope(self._G[i], d)
        Gs, Gs1 = _value_and_slope(self._Gs[i], d)
        return (4.0 + G1 / G) / (3.0 + Gs1 / Gs) - 1.0

    def cs2(self, T: float) -> float:
        """
        Squared sound speed c_s^2 = dp/drho = w + (dw/d ln T) / (4 + d ln g_rho/d ln T).

        This is dp/drho of all the radiation as one fluid, by the user's decision
        (prompts/qcd-consistent-eos/README.md section 6 D2), because one fluid is what the
        transfer-function equation describes. The base class's 1/(3 + d ln g_s/d ln T) equals it
        above 10 MeV. Below, that is the sound speed of the photon and electron plasma alone. Neither
        is exact once the neutrinos stream freely, since they do not oscillate with the plasma.
        :param T: dimensionful temperature T
        :return: dimensionless c_s^2
        """
        if isinstance(T, np.ndarray):
            cold, i, d = self._locate_array(T)
            return np.where(
                cold, 1.0 / 3.0, self._cs2(self._G_array[:, i], self._Gs_array[:, i], d)
            )
        i, d = self._locate(T)
        if i < 0:
            return 1.0 / 3.0
        return self._cs2(self._G[i], self._Gs[i], d)

    @staticmethod
    def _cs2(cG, cGs, d):
        """cs2() from the Taylor coefficients of g_rho and g_s: one interval's, or a column for each point."""
        G, G1, G2 = _value_and_two_slopes(cG, d)
        Gs, Gs1, Gs2 = _value_and_two_slopes(cGs, d)

        r = G1 / G
        q = Gs1 / Gs
        rho_slope = 4.0 + r
        s_slope = 3.0 + q
        w = rho_slope / s_slope - 1.0
        w_slope = ((G2 / G - r * r) * s_slope - rho_slope * (Gs2 / Gs - q * q)) / (
            s_slope * s_slope
        )
        return w + w_slope / rho_slope

    def d2lnGs_dlnT2(self, T: float) -> float:
        """
        Compute d^2 ln g_S / d(ln T)^2, the analytic derivative of dlnGs_dlnT(T).
        :param T: dimensionful temperature T
        :return: dimensionless second slope
        """
        i, d = self._locate(T)
        if i < 0:
            return 0.0
        Gs, Gs1, Gs2 = _value_and_two_slopes(self._Gs[i], d)
        q = Gs1 / Gs
        return Gs2 / Gs - q * q

    def cs2_slopes(self, T: float) -> Tuple[float, float]:
        """
        The first two derivatives of c_s^2 in ln T.

        With r and q the slopes of ln g_rho and ln g_s, A = 4 + r, B = 3 + q and ' = d/d ln T, the
        slope of ln(1 + w) is L = r'/A - q'/B, and

            1 + w = A/B,    c_s^2 = w + L/B,

        differentiated twice. The second holds the fourth derivative of g_rho, which the degree-8 fit
        leaves continuous at every knot.
        :param T: dimensionful temperature T
        :return: d c_s^2/d ln T and d^2 c_s^2/d(ln T)^2
        """
        i, d = self._locate(T)
        if i < 0:
            return 0.0, 0.0
        r, r1, r2, r3 = _four_log_slopes(self._G[i], d)
        q, q1, q2, q3 = _four_log_slopes(self._Gs[i], d)

        A = 4.0 + r
        B = 3.0 + q
        one_plus_w = A / B

        # a = A'/A and b = B'/B, with two derivatives of each
        a, b = r1 / A, q1 / B
        a1, b1 = r2 / A - a * a, q2 / B - b * b
        a2 = r3 / A - 3.0 * a * r2 / A + 2.0 * a * a * a
        b2 = q3 / B - 3.0 * b * q2 / B + 2.0 * b * b * b
        L, L1, L2 = a - b, a1 - b1, a2 - b2

        first = one_plus_w * L + (L1 - L * b) / B
        second = (
            one_plus_w * (L * L + L1)
            + (L2 - 2.0 * L1 * b - L * q2 / B + 2.0 * L * b * b) / B
        )
        return first, second
