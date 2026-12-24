"""
Does the corrected sound speed move T's turning point on QCD? (Plan check, 2026-12-24.)

omega_eff^2 of T's equation in u = ln(1+z), from the background's own H and epsilon, with c_s^2 = p/rho (today's
wPerturbations) and with the adiabatic 1/(3 + d ln g_s/d ln T). For each of the 50 production k: the deepest N
where omega_eff^2 < 0, and omega_eff^2 over its leading term at N = 1.5. Points within 0.4 % in temperature of
the fits' joins are left out, because c_s^2 steps there; the step is printed. No Ray, no store. Seconds.
Run from the root:
    PYTHONPATH=. ./venv/bin/python -B docs/handover/plan-checks-2026-12-24/turning_point.py
"""

import contextlib
import io
import sys
from math import log
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(ROOT),
    str(ROOT / "prompts/perturbation-sound-speed"),
    str(ROOT / "docs/handover/collocation-domain/scripts"),
]
with contextlib.redirect_stdout(io.StringIO()):
    import measure_cs2 as Q
    import p2_backgrounds as p2

    M = p2.model_bundle("QCD")

f, units = M["model"].functions, M["units"]
u = np.linspace(np.log(3e6), np.log(3.2e16), 16001)
z = np.expm1(u)
h = u[1] - u[0]
T = np.array([Q.T_GeV_of_z(x) for x in z])
eps = np.array([f.epsilon(x) for x in z])
H = np.array([f.Hubble(x) for x in z])
w = np.array([f.wPerturbations(x) for x in z])

lnGs = np.log([Q.eos.Gs(t * Q.GeV) for t in T])
adiabatic = 1 / (3 + np.gradient(lnGs, np.log(T)))
JOINS = (Q.QCD_EOS.EOS_T_LO, Q.QCD_EOS.T_120_MEV)
adiabatic = np.where(T < Q.QCD_EOS.EOS_T_LO, w, adiabatic)
near_join = np.zeros(len(z), bool)
for t0 in JOINS:
    near_join |= abs(np.log(T / t0)) < 0.004
# a difference taken across a join is not a derivative: fill those nodes from either side
ok = (adiabatic > 0.2) & (adiabatic < 0.34)
adiabatic = np.interp(u, u[ok], adiabatic[ok])


def omega_sq(c, k):
    """T'' + P T' + Q T = 0 in u; omega^2 = Q - P^2/4 - P'/2, with production's (1+z)^2 omega_eff^2 convention."""
    P = -(4 - eps + 3 * c)
    q = 3 * (1 + c) - 2 * eps + c * (k * (1 + z) / H) ** 2
    return q - P * P / 4 - np.gradient(P, h) / 2 + 0.25


for name, c in (("p/rho", w), ("adiabatic", adiabatic)):
    turn, ratio = [], []
    for k_inv in p2.K_INV_MPC:
        k = k_inv / units.Mpc
        N = np.log(k * (1 + z) / H)
        o = omega_sq(c, k)
        good = ~near_join & (N > -0.5) & (N < 4)
        negative = good & (o < 0)
        turn.append(N[negative].max())
        at = good & (abs(N - 1.5) < 0.02)
        ratio.append((o[at] / (c[at] * np.exp(2 * N[at]))).min())
    print(
        f"RESULT {name:9s} deepest N with omega^2 < 0: median {np.median(turn):.3f}, largest {np.max(turn):.3f}; "
        f"omega^2/leading at N = 1.5: median {np.median(ratio):.3f}, least {np.min(ratio):.3f}; {len(turn)} k"
    )
for t0 in JOINS:
    d = 1e-5
    a, b = t0 * (1 - 3 * d), t0 * (1 + 3 * d)
    today = 0.5 * log(Q.w_of_T(b) / Q.w_of_T(a))
    fixed = 0.5 * log(Q.cs2_of_T(b, d) / Q.cs2_of_T(a, d))
    print(
        f"RESULT step in ln c_s at T = {t0:g} GeV: p/rho {today:.2e}, adiabatic {fixed:.2e}"
    )
