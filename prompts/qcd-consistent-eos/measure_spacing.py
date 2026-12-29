"""
After prompt 03: why the knot spacing of QCD_Consistent's pressure fit moves T's amplitude, and whether a finer
fit is a better one. The knots are in ln(temperature); they are not the source grid's nodes in z. It asks
whether H or c_s^2 carries the effect, whether the z grid does, how it goes with the spacing, and where the
table itself has corners. Production's functions, as in plan-checks/chain.py. No Ray, no store.
Two to three minutes on eight processes.

    PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python prompts/qcd-consistent-eos/measure_spacing.py TABLE

TABLE is Saikawa & Shirai's table (see tools/build_qcd_consistent_eos.py).
"""

import contextlib
import io
import os
import sys
import tempfile
from math import pi
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "plan-checks"))

import chain as P  # sets the path for p2_backgrounds
import ComputeTargets.tests.wkb_reference as W
import tools.build_qcd_consistent_eos as tool
from CosmologyModels.GenericEOS.QCD_Consistent_EOS import QCD_Consistent_EOS

SPACINGS = (0.035, 0.05, 0.07, 0.1, 0.14, 0.2)
SMOOTHED = (0.05, 0.1)
BRIDGE = (
    0.2  # half-width, in ln T, of the rows replaced around the table's step at 0.12 GeV
)
KS = [float(k) for k in P.KS if k > 1e7]
WINDOW = (0.06, 0.6)  # GeV
WORKERS = 8
FINE = ", z grid doubled"


def mixed(background, sound):
    """H and w of one fit with c_s^2 of another."""

    def make(units):
        eos, other = P.ALL[background](units), P.ALL[sound](units)
        kind = type("Mixed", (QCD_Consistent_EOS,), {"cs2": lambda self, T: other.cs2(T)})  # fmt: skip
        eos.__class__ = kind
        return eos

    return make


FITS = [f"{d}" for d in SPACINGS] + [f"{d} smoothed" for d in SMOOTHED]
P.ALL.update({n: P.refitted(n) for n in FITS})
P.ALL["H 0.1, c_s^2 0.05"] = mixed("0.1", "0.05")
P.ALL["H 0.05, c_s^2 0.1"] = mixed("0.05", "0.1")
P.ALL["0.1" + FINE] = P.ALL["0.1"]
NAMES = FITS + ["H 0.1, c_s^2 0.05", "H 0.05, c_s^2 0.1", "0.1" + FINE]
PAIRS = [("0.035", "0.05"), ("0.05", "0.07"), ("0.07", "0.1"), ("0.1", "0.14"), ("0.14", "0.2"), ("0.05", "0.1"), ("0.2", "0.1"), ("H 0.1, c_s^2 0.05", "0.1"), ("H 0.05, c_s^2 0.1", "0.1"), ("0.1" + FINE, "0.1"), ("0.05 smoothed", "0.1 smoothed"), ("0.1 smoothed", "0.1")]  # fmt: skip

_grid, _setup = W.source_grid_redshifts, P.setup


def setup(name):
    """P.setup, with a node added half-way in ln(1 + z) between every two for the names that ask for it."""

    def doubled(*args, **kwargs):
        u = np.log1p(_grid(*args, **kwargs).as_float_list())
        u = np.sort(np.concatenate([u, (u[1:] + u[:-1]) / 2]))[::-1]
        return W.to_redshift_array(list(np.expm1(u)))

    W.source_grid_redshifts = doubled if name.endswith(FINE) else _grid
    try:
        return _setup(name)
    finally:
        W.source_grid_redshifts = _grid


P.setup = setup


def solve(job):
    name, ks = job
    with contextlib.redirect_stdout(io.StringIO()):
        return name, len(P.setup(name)[3]), [P.solution(name, k) for k in ks]


def write_fits(rows):
    for d in SPACINGS:
        P.write(f"{d}", rows, tool.standard_knots(rows, d))
    # the table's step at 0.12 GeV replaced by the shipped fit, for every spacing alike
    x, p = np.log(rows.T), tool.fit(rows, *tool.standard_knots(rows, 0.1)).pressure
    near = np.abs(x - np.log(tool.TABLE_STEPS_GEV[0])) < BRIDGE
    g, slope = p(x), p.derivative(1)(x)
    smooth = rows._replace(g_rho=np.where(near, g + slope / 3, rows.g_rho), g_s=np.where(near, g + slope / 4, rows.g_s))  # fmt: skip
    for d in SMOOTHED:
        P.write(f"{d} smoothed", smooth, tool.standard_knots(smooth, d))


def corners(T, column, rows=3, above=4.0):
    """Temperatures [MeV] where the column's slope changes by over `above` times the median change nearby."""
    slope = (column[rows:] - column[:-rows]) / (T[rows:] - T[:-rows])
    mid = (T[rows:] + T[:-rows]) / 2
    jump, at = np.abs(slope[rows:] - slope[:-rows]), (mid[rows:] + mid[:-rows]) / 2
    keep = (at > WINDOW[0]) & (at < WINDOW[1])
    jump, at = jump[keep], at[keep]
    size = np.array([j / np.median(jump[max(0, i - 25) : i + 25]) for i, j in enumerate(jump)])  # fmt: skip
    peak = [i for i in range(2, len(size) - 2) if size[i] > above and size[i] == size[max(0, i - 6) : i + 7].max()]  # fmt: skip
    return " ".join(f"{1e3 * at[i]:.0f}({size[i]:.0f})" for i in peak)


def the_table(rows):
    T, m = rows.T, (rows.T > WINDOW[0]) & (rows.T < WINDOW[1])
    print("## The table between 60 and 600 MeV: corners, as T [MeV](change of slope over its local median)")  # fmt: skip
    for name, c in (("trace anomaly", rows.g_rho - rows.g_s), ("g_rho", rows.g_rho), ("g_s", rows.g_s)):  # fmt: skip
        print(f"  {name:14s} {corners(T, c)}")
    x, value = np.log(T), {}
    for d in (0.05, 0.1):
        p = tool.fit(rows, *tool.standard_knots(rows, d)).pressure
        value[d] = p(x) + p.derivative(1)(x) / 3, p(x) + p.derivative(1)(x) / 4
    for i, name in enumerate(("g_rho", "g_s")):
        move, error = value[0.05][i] - value[0.1][i], getattr(rows, name + "_error")
        near = np.argmin(np.abs(T - 0.15))
        print(f"  {name}: spacing 0.05 less 0.1 at most {np.abs(move / value[0.1][i])[m].max():.1e}, {np.abs(move / error)[m].max():.3f} of the quoted error; quoted error at 150 MeV {(error / getattr(rows, name))[near]:.3f}")  # fmt: skip


def the_sound_speed(rows):
    u = np.linspace(*np.log(WINDOW), 6000)
    c = {d: tool.fit(rows, *tool.standard_knots(rows, d)).w_and_cs2(u)[1] for d in SPACINGS}  # fmt: skip
    print("\n## c_s^2 there: turning points, minimum, largest change from spacing 0.1 and its T [MeV]")  # fmt: skip
    turns = lambda q: np.flatnonzero(np.diff(np.sign(np.diff(q)))) + 1
    for d, q in c.items():
        i = np.argmax(np.abs(q - c[0.1]))
        print(f"  {d:5g}: {len(turns(q)):2d}  {q.min():.4f}  {(q - c[0.1])[i]:+.1e} @{1e3 * np.exp(u[i]):.0f}")  # fmt: skip
    q = c[0.035] - c[0.1]
    print("  extremes of 0.035 less 0.1 near the step, T [MeV]:change: " + " ".join(f"{1e3 * np.exp(u[i]):.0f}:{q[i]:+.3f}" for i in turns(q) if 0.1 < np.exp(u[i]) < 0.14))  # fmt: skip


def the_periods():
    """The period in ln T at which c_s^2 would drive T, which oscillates in k c_s tau: that of twice its phase."""
    from math import exp, expm1

    from scipy.optimize import brentq

    with contextlib.redirect_stdout(io.StringIO()):
        model, c, units, grid = P.setup("0.1")
    at = lambda T: expm1(brentq(lambda v: c.T_photon(expm1(v)) / units.GeV / T - 1, 1, 45))  # fmt: skip
    f, h = model.functions, 0.05
    rate = 2 * abs(f.cs_tau(at(0.12 * exp(h))) - f.cs_tau(at(0.12 * exp(-h)))) / (2 * h)
    print("\n## At 0.12 GeV: k [1/Mpc]:period in ln T of twice T's phase")
    print("  " + " ".join(f"{k:.2g}:{2 * pi / (k * rate):.2f}" for k in (1e7, 2e7, 3.6e7, 5e7, 8e7, 1.8e8, 3e8)))  # fmt: skip
    u = np.log1p(grid.as_float_list())
    i = np.argmin(np.abs(u - np.log1p(at(0.12))))
    print(f"  the z grid's step there, in ln(1+z): {abs(u[i + 1] - u[i]):.3f}")


def main():
    rows = tool.read_table(Path(sys.argv[1]))
    with tempfile.TemporaryDirectory() as scratch:
        os.environ[P.FOLDER] = scratch
        write_fits(rows)
        with get_context("spawn").Pool(WORKERS) as pool:
            done = pool.map(solve, [(n, KS[i::2]) for n in NAMES for i in range(2)], chunksize=1)  # fmt: skip
        the_table(rows)
        the_sound_speed(rows)
        the_periods()
    raw = {r[:2]: r[3] for _, _, part in done for r in part}
    failed = [key for key, r in raw.items() if isinstance(r, str)]
    print(f"\n## T and G at z = 1e8, over the {len(KS)} production k above 1e7/Mpc. Solutions that failed: {failed or 'none'}")  # fmt: skip
    print("  source grid nodes: " + ", ".join(f"{n}: {q}" for n, q in dict((n, q) for n, q, _ in done).items()))  # fmt: skip
    # the second redshift P.solution reads is 1e8; its rows are T's phase and ln amplitude, then G's
    v = {n: np.array([raw[n, k][0][:, 1] for k in KS]) for n in NAMES}
    print(f"  {'':40s} ln|T|: largest, rms | T's phase [rad] | ln|G|")
    for a, b in PAIRS:
        q = np.abs(v[a] - v[b])
        print(f"  {a + ' less ' + b:40s} {q[:, 1].max():.1e}, {np.sqrt((q[:, 1] ** 2).mean()):.1e} | {q[:, 0].max():.1e} | {q[:, 3].max():.1e}")  # fmt: skip
    print("\n## By k: change of ln|T| for the first five, then " + ", ".join(f"{a} less {b}" for a, b in PAIRS[-2:]))  # fmt: skip
    for i, k in enumerate(KS):
        print(f"  {k:9.4g}: " + " ".join(f"{(v[a] - v[b])[i, 1]:+.1e}" for a, b in PAIRS[:5] + PAIRS[-2:]))  # fmt: skip


if __name__ == "__main__":
    main()
