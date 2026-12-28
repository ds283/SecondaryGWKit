"""
The numbers behind Q1 to Q6 of prompt 01 (``logs/01-the-consistent-equation-of-state.md``).

    PYTHONPATH=. ./venv/bin/python prompts/qcd-consistent-eos/measure_eos.py TABLE LAINE_MEYER PARENT

``TABLE`` is Saikawa & Shirai's table (see ``tools/build_qcd_consistent_eos.py``), ``LAINE_MEYER``
ChamPBH's ``laine_meyer_eos15_standardmodel.dat``, and ``PARENT`` an export of the parent commit.
``--qcd-eos OUT`` is how it runs itself in each tree for Q1.
"""

import io
import subprocess
import sys
import time
from contextlib import redirect_stdout
from math import exp, log
from pathlib import Path

import numpy as np

FUNCTIONS = ("G", "Gs", "w", "cs2", "dlnGs_dlnT")


def qcd_eos_values(out):
    """QCD_EOS on 2,000 temperatures, 50 of them within 1e-12 of a declared one, as hex"""
    from CosmologyModels.GenericEOS.QCD_EOS import QCD_EOS
    from Units import Mpc_units

    units = Mpc_units()
    eos = QCD_EOS(units)
    joins = [
        T * (1.0 + s)
        for T in eos.break_temperatures_GeV
        for s in np.linspace(-1e-12, 1e-12, 12)
    ][:48] + [1e-13, 1e18]
    T = np.concatenate([np.geomspace(1e-13, 1e18, 1950), joins])
    lines = [
        " ".join(float(getattr(eos, f)(t * units.GeV)).hex() for f in FUNCTIONS)
        for t in T
    ]
    Path(out).write_text("\n".join(lines))


if len(sys.argv) == 3 and sys.argv[1] == "--qcd-eos":
    qcd_eos_values(sys.argv[2])
    sys.exit(0)

import tempfile

import tools.build_qcd_consistent_eos as tool
from CosmologyModels.GenericEOS.LambdaCDM_GenericEOS import LambdaCDM_GenericEOS
from CosmologyModels.GenericEOS.QCD_Consistent_EOS import QCD_Consistent_EOS
from CosmologyModels.GenericEOS.QCD_Cosmology import QCD_Cosmology
from CosmologyModels.GenericEOS.QCD_EOS import QCD_EOS
from CosmologyModels.LambdaCDM import Planck2018
from Units import Mpc_units

table_path, laine_meyer_path, parent = sys.argv[1:4]
units = Mpc_units()
eos = QCD_Consistent_EOS(units)
old = QCD_EOS(units)
table = tool.read_table(Path(table_path))
T_c = table.T[tool.last_cold_row(table)]
x_c = log(T_c)


def on(f, T):
    return np.array([f(t * units.GeV) for t in T])


def largest(label, d, T, mask=None):
    d = np.abs(d) if mask is None else np.where(mask, np.abs(d), 0.0)
    i = int(np.argmax(d))
    print(f"  {label:<48} {d[i]:.3g} at {T[i]:.4g} GeV")


# ---------------------------------------------------------------------------------------------
print("Q1  QCD_EOS against the parent commit, 2,000 temperatures")
with tempfile.TemporaryDirectory() as scratch:
    dumps = []
    for n, tree in enumerate((parent, ".")):
        out = Path(scratch) / f"{n}.txt"
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--qcd-eos", str(out)],
            cwd=tree,
            env={"PYTHONPATH": str(Path(tree).resolve()), "PATH": "/usr/bin:/bin"},
            check=True,
        )
        dumps.append([line.split() for line in out.read_text().splitlines()])
before, after = (np.array(d) for d in dumps)
print(f"  {before.shape[0]} temperatures x {before.shape[1]} functions {FUNCTIONS}")
print(f"  values that differ: {np.count_nonzero(before != after)}")

# ---------------------------------------------------------------------------------------------
print("Q2  consistency")
T = np.geomspace(tool.T_DECOUPLED_GEV, table.T[-1], 20001)[:-1]
G, Gs, w, cs2, slope = (on(getattr(eos, f), T) for f in FUNCTIONS)
largest("w - (4 gs/3 g - 1), above 10 MeV", w - (4 * Gs / (3 * G) - 1), T)
largest("cs2 - 1/(3 + dln gs/dln T), above 10 MeV", cs2 - 1 / (3 + slope), T)


def five_point(f, x, h):
    """first and second derivatives of f at x"""
    a, b, c, d, e = (f(x + n * h) for n in (-2, -1, 0, 1, 2))
    first = (a - 8 * b + 8 * d - e) / (12 * h)
    second = (-a + 16 * b - 30 * c + 16 * d - e) / (12 * h * h)
    return first, second


x = np.linspace(x_c, log(1.0e7), 6001)
T = np.exp(x)
w, cs2, slope = (on(getattr(eos, f), T) for f in ("w", "cs2", "dlnGs_dlnT"))
for h in (1e-3, 3e-3, 1e-2):
    g1, g2 = five_point(lambda y: np.log(on(eos.G, np.exp(y))), x, h)
    s1, s2 = five_point(lambda y: np.log(on(eos.Gs, np.exp(y))), x, h)
    w_d = (4 + g1) / (3 + s1) - 1
    cs2_d = w_d + (g2 * (3 + s1) - (4 + g1) * s2) / (3 + s1) ** 2 / (4 + g1)
    print(f"  against five-point differences of ln G and ln Gs, step {h:g}:")
    largest("  dlnGs_dlnT", slope - s1, T)
    largest("  w", w - w_d, T)
    largest("  cs2", cs2 - cs2_d, T)

with redirect_stdout(io.StringIO()):
    cosmology = LambdaCDM_GenericEOS(0, eos, units, Planck2018(), max_z=1e20)
    qcd = QCD_Cosmology(0, units, Planck2018(), max_z=1e20)
u = np.linspace(log(1e7), log(1e19), 4001)
h = 2e-3
for label, c in (("QCD_Consistent_EOS", cosmology), ("QCD_Cosmology", qcd)):
    H2 = lambda y: np.array([2 * log(c.Hubble(exp(v) - 1)) for v in y])
    w_H = five_point(H2, u, h)[0] / 3 - 1
    w_b = np.array([c.wBackground(exp(v) - 1) for v in u])
    T_u = np.array([c.T_photon(exp(v) - 1) / units.GeV for v in u])
    # a difference across a jump in H is not a slope
    smooth = np.ones_like(u, dtype=bool)
    for u_break in c.integration_break_points(1e6, 1e19):
        smooth &= np.abs(u - u_break) > 2.5 * h
    largest(f"wBackground - w of its own H, {label}", w_b - w_H, T_u, smooth)
print(f"  break points declared: {cosmology.integration_break_points(1e-1, 1e16)}")
v = np.random.default_rng(1).uniform(log(1.1), log(0.9e20), 6000)
for label, c in (("QCD_Consistent_EOS", cosmology), ("QCD_Cosmology", qcd)):
    d = np.array([c.T_photon(exp(a) - 1) / c._solve_T_z(exp(a) - 1) - 1 for a in v])
    print(f"  T(z) spline, largest relative error, {label}: {np.abs(d).max():.1e}")

# ---------------------------------------------------------------------------------------------
print("Q3  against the table, its rows from T_c up")
x = np.log(table.T)
row = x >= x_c
T, g, eg, s, es = (c[row] for c in table)
G, Gs, w = (on(getattr(eos, f), T) for f in ("G", "Gs", "w"))
w_table = np.where(
    T < tool.T_DECOUPLED_GEV, tool.implied_w(table)[row], 4 * s / (3 * g) - 1
)
cold = T < tool.T_DECOUPLED_GEV
away = tool.away_from_steps(np.log(T))
for label, side in (("above 10 MeV", ~cold), ("below 10 MeV", cold)):
    print(f"  {label}:")
    largest("  g_rho, relative", G / g - 1, T, side)
    largest("  g_s, relative", Gs / s - 1, T, side)
    largest("  g_rho, relative, away from the steps", G / g - 1, T, side & away)
    largest("  g_rho, in quoted errors", (G - g) / eg, T, side)
    largest("  g_s, in quoted errors", (Gs - s) / es, T, side)
    largest("  w, away from the steps", w - w_table, T, side & away)
    largest("  w, anywhere", w - w_table, T, side)

# ---------------------------------------------------------------------------------------------
print("Q4  against Laine and Meyer, at the temperatures they tabulate")
lm = np.loadtxt(laine_meyer_path)
lm = lm[np.concatenate([[True], np.diff(lm[:, 0]) > 0])]
lm = lm[lm[:, 0] * 1e-3 < table.T[-1]]
T = lm[:, 0] * 1e-3
w, cs2 = on(eos.w, T), on(eos.cs2, T)
plasma = 1.0 / (3.0 + on(eos.dlnGs_dlnT, T))
for lo, hi in (
    (1e-5, 2e-3),
    (2e-3, 1e-2),
    (1e-2, 0.1),
    (0.1, 1.0),
    (1.0, 20.0),
    (20.0, 300.0),
    (300.0, T[-1]),
):
    m = (T >= lo) & (T <= hi)
    print(f"  {lo:g} to {hi:g} GeV ({np.count_nonzero(m)} rows):")
    largest("  w", w - lm[:, 5], T, m)
    largest("  cs2", cs2 - lm[:, 6], T, m)
    largest("  1/(3 + dln gs/dln T) - their cs2", plasma - lm[:, 6], T, m)
print("     T [GeV]    w       L&M       cs2     L&M")
for t in (1e-4, 1.6e-4, 2e-3, 0.15, 0.2, 50.0):
    i = int(np.argmin(np.abs(T - t)))
    print(f"  {T[i]:9.4g} {w[i]:.5f} {lm[i, 5]:.5f}  {cs2[i]:.5f} {lm[i, 6]:.5f}")

# ---------------------------------------------------------------------------------------------
print("Q5  the ladder, then the move of w and cs2 when one choice changes")
for delta, move, t in tool.delta_ladder(table):
    print(f"  delta {delta:<5g} halving it moves w by {move:.2e} at {t:.4g} GeV")

x = np.linspace(x_c, log(table.T[-1]), 60001)[1:-1]
T = np.exp(x)
away = tool.away_from_steps(x)
kp, kh = tool.standard_knots(table, 0.1)
w0, c0 = tool.fit(table, kp, kh).w_and_cs2(x)


def shifted(knots, above):
    """interior knots above a temperature moved half way to the next"""
    out = knots.copy()
    i = np.arange(1, len(knots) - 1)
    i = i[knots[i] > log(above)]
    out[i] = 0.5 * (knots[i] + knots[i + 1])
    return out


def ladder_knots(delta):
    return tool.standard_knots(table, delta)


for label, args, kwargs in (
    *(
        (f"degree {d}", (kp, kh), {"degree": d})
        for d in (tool.DEGREE - 1, tool.DEGREE + 1)
    ),
    ("knots shifted half a spacing, above 20 MeV", (shifted(kp, 0.02), kh), {}),
    ("the same, all of them", (shifted(kp, T_c), shifted(kh, T_c)), {}),
    ("delta 0.05", ladder_knots(0.05), {}),
    ("delta 0.14", ladder_knots(0.14), {}),
    ("delta 0.2", ladder_knots(0.2), {}),
    ("mu 0.01", (kp, kh), {"mu": 0.01}),
    ("mu 0.1", (kp, kh), {"mu": 0.1}),
    ("nu 3e-5", (kp, kh), {"nu": 3e-5}),
    ("nu 3e-4", (kp, kh), {"nu": 3e-4}),
):
    w, c = tool.fit(table, *args, **kwargs).w_and_cs2(x)
    dw, dc = (np.where(away, np.abs(a - b), 0.0) for a, b in ((w, w0), (c, c0)))
    i, j = int(np.argmax(dw)), int(np.argmax(dc))
    print(
        f"  {label:<43} w {dw[i]:.1e} at {T[i]:.3g};  cs2 {dc[j]:.1e} at {T[j]:.3g};"
        f"  largest cs2 - 1/3 {c.max() - 1 / 3:.1e}"
    )

# ---------------------------------------------------------------------------------------------
print("Q6  microseconds per call, the best of 7 passes over 4,000 temperatures")
T = np.geomspace(2.1e-5, 9e6, 4000) * units.GeV
for f in FUNCTIONS:
    best = {}
    for label, e in (("new", eos), ("QCD_EOS", old)):
        call = getattr(e, f)
        passes = []
        for _ in range(7):
            start = time.perf_counter()
            for t in T:
                call(t)
            passes.append(time.perf_counter() - start)
        best[label] = min(passes) / len(T) * 1e6
    print(f"  {f:<11} {best['new']:.2f} against {best['QCD_EOS']:.2f}")
