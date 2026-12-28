"""
Fit the consistent QCD equation of state to Saikawa & Shirai's table, and write its coefficients
(``prompts/qcd-consistent-eos`` prompt 01).

    PYTHONPATH=. ./venv/bin/python -m tools.build_qcd_consistent_eos TABLE [--output PATH] [--check]

``TABLE`` is ``standardmodel2018.dat``, the ancillary file of arXiv:1803.01038v2, from ``TABLE_URL``.
It is third-party data and is not in this repository. Any file whose SHA-256 is not
``TABLE_SHA256`` is refused before it is parsed.

**The fit.** With ``x = ln(T/GeV)`` and ``' = d/dx``, the unknowns are two splines, the pressure
function ``g_p(x)`` and an entropy term ``h(x)`` that vanishes above 10 MeV, and

    g_rho = g_p + g_p'/3,        g_s = g_p + g_p'/4 + h.

Everything fitted is linear in them, so this is one linear least-squares problem. What each row is,
and why, is at :func:`fit`. The result is evaluated by
``CosmologyModels.GenericEOS.QCD_Consistent_EOS``.

``--check`` repeats the whole construction and compares it with the committed file. It writes nothing.
"""

import argparse
import hashlib
import json
import sys
from io import BytesIO
from pathlib import Path
from typing import NamedTuple, Optional, Sequence, Tuple

import numpy as np
from scipy.interpolate import BSpline

from CosmologyModels.GenericEOS.QCD_Consistent_EOS import (
    CONSTRUCTION_VERSION,
    DATA_FILE,
)

TABLE_URL = "https://arxiv.org/src/1803.01038v2/anc/standardmodel2018.dat"
TABLE_SHA256 = "a4bf5f18dacb084a00e7202a29c689b4ae385950cfeb00be69c98aeb30e8014b"

# 8, and not 6, for the exact phase. c_s^2 holds the third derivative of g_p, and the equation K_c
# solves holds dc_s^2/dz, which a degree-6 spline leaves only once differentiable at each knot. K_c then
# refuses 48 of production's 50 k for T at a junction of 5 e-folds, and 35 at 6. At degree 8 and 6
# e-folds it refuses none, and w moves by at most 6.7e-5
# ([02-the-exact-phase-refuses-construction-1]; prompts/qcd-consistent-eos/README.md section 6 D8).
DEGREE = 8

# Tolerance of g_p' = 12 (g_rho - g_s), relative to g_rho. An error of MU in it is one of MU/9 in w.
# Past 0.03 w gains little (AUDIT.md section 4; README.md section 6 D7).
MU = 0.03

# Tolerance, in w, of the w that energy conservation implies below 10 MeV (AUDIT.md section 7)
NU = 1.0e-4

# Where the neutrinos have decoupled, and where the paper's table changes its treatment. Above it
# d rho = T ds holds and h vanishes.
T_DECOUPLED_GEV = 1.0e-2

# Knots of g_p as (upper temperature in GeV, spacing in ln T), upwards from T_c. "delta" is chosen by
# choose_delta; None is the end of the table.
PRESSURE_BANDS = (
    (8.0e-4, 0.25),
    (2.0e-2, 0.35),
    (8.0e-2, 0.4),
    (0.5, "delta"),
    (20.0, 0.4),
    (400.0, "2 delta"),
    (1.0e4, 0.6),
    (None, 2.5),
)
ENTROPY_BANDS = ((8.0e-4, 0.25), (T_DECOUPLED_GEV, 0.35))

# Spacing of the knots outside the fitted range. They carry only fixed coefficients.
PADDING = 0.3

DELTA_LADDER = (0.05, 0.1, 0.2, 0.4)

# Halving delta may move w by this much. It is a thirtieth of the defect being repaired, 0.032, and
# below the 1.4e-3 by which the fit departs from the table's own w.
DELTA_LIMIT = 1.0e-3

# The table's own steps (AUDIT.md section 3), which no smooth function follows, and how far in ln T
# around each the ladder does not look
TABLE_STEPS_GEV = (0.1198, 134.8, 145.0)
STEP_EXCLUSION = 0.15

CHECK_RTOL = 1.0e-9


class Table(NamedTuple):
    T: np.ndarray
    g_rho: np.ndarray
    g_rho_error: np.ndarray
    g_s: np.ndarray
    g_s_error: np.ndarray


class Fit(NamedTuple):
    pressure: BSpline
    entropy: BSpline

    def degrees_of_freedom(self, x):
        """
        g_rho, g_s and their first two derivatives with respect to x, as two arrays of three rows
        """
        p = [self.pressure(x)] + [self.pressure.derivative(n)(x) for n in (1, 2, 3)]
        # zero above 10 MeV, where the spline is not defined
        h = [
            np.nan_to_num(f(x))
            for f in (
                self.entropy,
                self.entropy.derivative(1),
                self.entropy.derivative(2),
            )
        ]
        G = np.array([p[n] + p[n + 1] / 3.0 for n in range(3)])
        Gs = np.array([p[n] + p[n + 1] / 4.0 + h[n] for n in range(3)])
        return G, Gs

    def w_and_cs2(self, x):
        (G, G1, G2), (Gs, Gs1, Gs2) = self.degrees_of_freedom(x)
        r, q = 4.0 + G1 / G, 3.0 + Gs1 / Gs
        r1, q1 = G2 / G - (G1 / G) ** 2, Gs2 / Gs - (Gs1 / Gs) ** 2
        w = r / q - 1.0
        return w, w + (r1 * q - r * q1) / q**2 / r


def read_table(path: Path) -> Table:
    """Read the paper's table, refusing any other file before it is parsed"""
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != TABLE_SHA256:
        raise ValueError(
            f'"{path}" is not the table this fit is built from: its SHA-256 is {digest}, and that '
            f"of {TABLE_URL} is {TABLE_SHA256}"
        )
    return Table(*np.loadtxt(BytesIO(raw)).T)


def last_cold_row(table: Table) -> int:
    """The last row, from the coldest up, that still holds the table's first g_rho and g_s"""
    moved = (table.g_rho != table.g_rho[0]) | (table.g_s != table.g_s[0])
    return int(np.argmax(moved)) - 1


def implied_w(table: Table) -> np.ndarray:
    """
    The w that conservation of energy and entropy implies, differenced from the table's rows. The two
    sides of 10 MeV are differenced apart, because the table steps there.
    """
    x = np.log(table.T)
    cold = table.T < T_DECOUPLED_GEV

    def slope(g):
        result = np.empty_like(g)
        for side in (cold, ~cold):
            result[side] = np.gradient(np.log(g[side]), x[side], edge_order=2)
        return result

    return (4.0 + slope(table.g_rho)) / (3.0 + slope(table.g_s)) - 1.0


def band_knots(
    bands, x_start: float, x_end: float, delta: Optional[float] = None
) -> np.ndarray:
    """
    Evenly spaced knots in each band, from x_start to the end of the last one. The spacing asked for
    is rounded so that a whole number of intervals fills the band.
    """
    named = {"delta": delta, "2 delta": None if delta is None else 2.0 * delta}
    knots, lower = [], x_start
    for T_upper, spacing in bands:
        upper = x_end if T_upper is None else np.log(T_upper)
        step = named.get(spacing, spacing)
        intervals = max(1, int(round((upper - lower) / step)))
        knots.append(np.linspace(lower, upper, intervals + 1)[:-1])
        lower = upper
    return np.concatenate(knots + [[lower]])


def fit(
    table: Table,
    pressure_knots: np.ndarray,
    entropy_knots: np.ndarray,
    degree: int = DEGREE,
    mu: Optional[float] = MU,
    nu: Optional[float] = NU,
) -> Fit:
    """
    The linear least-squares fit, over the rows from T_c up. Both knot arrays start at ln T_c.

    | Rows         | Fitted                                                     | Tolerance      |
    |--------------|------------------------------------------------------------|----------------|
    | all          | g_rho; g_s                                                 | quoted errors  |
    | above 10 MeV | g_p' = 12 (g_rho - g_s), the trace anomaly                 | mu g_rho       |
    | below 10 MeV | g_rho'/g_rho - (1 + w) g_s'/g_s = 3 (1 + w) - 4, w implied | nu in w        |

    The second and third rows are there because the table knows those combinations better than it
    knows the slopes of its columns (AUDIT.md sections 4 and 7). In the third, g_rho, g_s and w where
    they are not differentiated are the table's, which keeps the problem linear; its left side less
    its right is 3 (1 + w_fit - 1 - w) to first order, so a tolerance of 3 nu in it is nu in w.

    :param mu: None leaves the second kind of row out
    :param nu: None leaves the third kind of row out
    """
    k = degree
    x_cold, x_decoupled = pressure_knots[0], entropy_knots[-1]
    G_cold, Gs_cold = table.g_rho[0], table.g_s[0]

    padding = PADDING * np.arange(1, k + 1)
    t_p = np.concatenate(
        [x_cold - padding[::-1], pressure_knots, [pressure_knots[-1]] * k]
    )
    t_h = np.concatenate([x_cold - padding[::-1], entropy_knots, x_decoupled + padding])
    n_p, n_h = len(t_p) - k - 1, len(t_h) - k - 1

    # The first k B-splines of each are the ones that are not zero at T_c. Fixed at one common value
    # they make g_p and h constant there with their derivatives up to the (k-1)th zero.
    c_p = np.concatenate([np.full(k, G_cold), np.zeros(n_p - k)])
    c_h = np.concatenate([np.full(k, Gs_cold - G_cold), np.zeros(n_h - k)])

    # Likewise the last k of h are the ones not zero at 10 MeV. Left at zero, h ends there with the
    # same derivatives zero.
    free_p = np.arange(k, n_p)
    free_h = np.arange(k, n_h - k)

    row = np.log(table.T) >= x_cold
    x = np.log(table.T[row])
    g, g_error, s, s_error = (column[row] for column in table[1:])
    cold = table.T[row] < T_DECOUPLED_GEV
    warm = ~cold

    basis_p = BSpline(t_p, np.eye(n_p), k)
    basis_h = BSpline(t_h, np.eye(n_h), k, extrapolate=False)
    p, p1, p2 = basis_p(x), basis_p.derivative(1)(x), basis_p.derivative(2)(x)
    h, h1 = np.nan_to_num(basis_h(x)), np.nan_to_num(basis_h.derivative(1)(x))

    # (coefficients of g_p, coefficients of h, right-hand side, tolerance)
    rows = [
        (p + p1 / 3.0, np.zeros_like(h), g, g_error),
        (p + p1 / 4.0, h, s, s_error),
    ]
    if mu is not None:
        rows.append(
            (p1[warm], np.zeros_like(h[warm]), 12.0 * (g - s)[warm], mu * g[warm])
        )
    if nu is not None:
        one_plus_w = 1.0 + implied_w(table)[row]
        of_g = 1.0 / g[:, None]
        of_s = (one_plus_w / s)[:, None]
        rows.append(
            (
                ((p1 + p2 / 3.0) * of_g - (p1 + p2 / 4.0) * of_s)[cold],
                (-h1 * of_s)[cold],
                (3.0 * one_plus_w - 4.0)[cold],
                np.full(np.count_nonzero(cold), 3.0 * nu),
            )
        )

    A_p = np.vstack([a / e[:, None] for a, _, _, e in rows])
    A_h = np.vstack([b / e[:, None] for _, b, _, e in rows])
    y = np.concatenate([y / e for _, _, y, e in rows]) - A_p @ c_p - A_h @ c_h

    solution = np.linalg.lstsq(
        np.hstack([A_p[:, free_p], A_h[:, free_h]]), y, rcond=None
    )[0]
    c_p[free_p] = solution[: len(free_p)]
    c_h[free_h] = solution[len(free_p) :]

    return Fit(BSpline(t_p, c_p, k), BSpline(t_h, c_h, k, extrapolate=False))


def standard_knots(table: Table, delta: float) -> Tuple[np.ndarray, np.ndarray]:
    x_cold = np.log(table.T[last_cold_row(table)])
    return (
        band_knots(PRESSURE_BANDS, x_cold, np.log(table.T[-1]), delta),
        band_knots(ENTROPY_BANDS, x_cold, np.log(T_DECOUPLED_GEV)),
    )


def away_from_steps(x) -> np.ndarray:
    return np.all(
        [np.abs(x - np.log(T)) > STEP_EXCLUSION for T in TABLE_STEPS_GEV], axis=0
    )


def delta_ladder(table: Table) -> list:
    """(delta, largest move of w when delta is halved, the temperature of it in GeV) for each rung"""
    x = np.linspace(np.log(T_DECOUPLED_GEV), np.log(table.T[-1]), 100001)
    x = x[away_from_steps(x)]

    deltas = sorted({d / n for d in DELTA_LADDER for n in (1, 2)})
    w = {d: fit(table, *standard_knots(table, d)).w_and_cs2(x)[0] for d in deltas}

    ladder = []
    for d in DELTA_LADDER:
        move = np.abs(w[d] - w[d / 2])
        i = int(np.argmax(move))
        ladder.append((d, float(move[i]), float(np.exp(x[i]))))
    return ladder


def choose_delta(ladder) -> float:
    """
    The widest delta whose halving moves w by less than DELTA_LIMIT. Not the finest: below 0.1 the fit
    follows the table's own interpolation noise, and c_s^2 gains turning points (AUDIT.md section 4).
    """
    settled = [d for d, move, _ in ladder if move < DELTA_LIMIT]
    if not settled:
        raise RuntimeError(
            f"no knot spacing on the ladder {DELTA_LADDER} has settled: halving moves w by "
            f"{[move for _, move, _ in ladder]}, and the limit is {DELTA_LIMIT}"
        )
    return max(settled)


def build(table: Table) -> Tuple[dict, list]:
    """The whole construction: the document to write, and the ladder its delta was chosen on"""
    ladder = delta_ladder(table)
    delta = choose_delta(ladder)
    result = fit(table, *standard_knots(table, delta))

    def spline(s: BSpline) -> dict:
        return {"knots": s.t.tolist(), "coefficients": s.c.tolist()}

    document = {
        "construction": CONSTRUCTION_VERSION,
        "written_by": "tools/build_qcd_consistent_eos.py",
        "source": {"url": TABLE_URL, "sha256": TABLE_SHA256},
        "settings": {
            "degree": DEGREE,
            "delta": delta,
            "delta_ladder": list(DELTA_LADDER),
            "delta_limit": DELTA_LIMIT,
            "mu": MU,
            "nu": NU,
            "T_decoupled_GeV": T_DECOUPLED_GEV,
            "pressure_bands": [list(band) for band in PRESSURE_BANDS],
            "entropy_bands": [list(band) for band in ENTROPY_BANDS],
            "padding": PADDING,
            "table_steps_GeV": list(TABLE_STEPS_GEV),
            "step_exclusion": STEP_EXCLUSION,
        },
        "T_cold_GeV": float(table.T[last_cold_row(table)]),
        "G_cold": float(table.g_rho[0]),
        "Gs_cold": float(table.g_s[0]),
        "T_max_GeV": float(table.T[-1]),
        "pressure": spline(result.pressure),
        "entropy": spline(result.entropy),
    }
    return document, ladder


def fit_from_document(document: dict) -> Fit:
    degree = document["settings"]["degree"]
    p, h = (
        (np.array(document[n]["knots"]), np.array(document[n]["coefficients"]))
        for n in ("pressure", "entropy")
    )
    return Fit(BSpline(*p, degree), BSpline(*h, degree, extrapolate=False))


def compare(document: dict, committed: dict) -> Tuple[list, float]:
    """
    The entries other than the splines that differ, and the largest relative difference of g_rho or
    g_s from T_c to the end of the table
    """
    splines = ("pressure", "entropy")
    names = sorted((set(document) | set(committed)) - set(splines))
    different = [n for n in names if document.get(n) != committed.get(n)]

    x = np.linspace(
        np.log(document["T_cold_GeV"]), np.log(document["T_max_GeV"]), 100001
    )
    new, old = (
        np.array(fit_from_document(d).degrees_of_freedom(x))[:, 0]
        for d in (document, committed)
    )
    return different, float(np.max(np.abs(new / old - 1.0)))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fit the consistent QCD equation of state to Saikawa & Shirai's table."
    )
    parser.add_argument("table", type=Path, help=f"the file at {TABLE_URL}")
    parser.add_argument("--output", type=Path, default=DATA_FILE)
    parser.add_argument(
        "--check",
        action="store_true",
        help="compare a new fit with the file at --output, and write nothing",
    )
    args = parser.parse_args(argv)

    try:
        table = read_table(args.table)
    except ValueError as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2

    document, ladder = build(table)
    print("delta   halving moves w by   at T [GeV]")
    for delta, move, T in ladder:
        print(f"{delta:<7g} {move:<20.2e} {T:.4g}")
    print(f"chosen: delta = {document['settings']['delta']:g} (limit {DELTA_LIMIT:g})")

    if args.check:
        different, largest = compare(document, json.loads(args.output.read_text()))
        for name in different:
            print(f'differs: "{name}"')
        print(f"largest relative difference in g_rho or g_s: {largest:.2e}")
        passed = not different and largest <= CHECK_RTOL
        print("check passed" if passed else "check FAILED")
        return 0 if passed else 1

    args.output.write_text(json.dumps(document, indent=1) + "\n")
    print(f"written: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
