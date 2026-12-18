"""
prompt 25 section 2.3: Part A's measured (a) and (b), in the absolute form that carries into N.
On Part A's eight realistic T rows (test_realistic_producers.realistic_T_rows), the same reads as
its tests (a) and (b): eps_a = max stored |dT|/M, |dT'|/(M omega) (a phase error in rad and a
relative amplitude error at the samples); and, between samples, the consumer's absolute phase-rate
error |theta' - omega(1+z)| and d ln M/du error |(1+z) d lnM/dz - FD| times one grid step h, the
most either can move the phase (rad) or ln M away from a sample it passes through. Writes
state/partA_carry.json.
"""

import json, sys, warnings
from math import exp, log, log1p
from pathlib import Path

warnings.simplefilter("ignore")
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
import numpy as np
from ComputeTargets.tests import test_realistic_producers as T

rows = T.realistic_T_rows()
out = {"rows": []}
H_FD = T.H_FD
for label, P, obj in rows:
    f = T.consumer(P, obj)
    phase = T.exact_phase_of(obj)
    vals = sorted(obj.values, key=lambda v: v.z.z)
    us = np.array([log1p(v.z.z) for v in vals])
    h = float(np.max(np.diff(us)))
    alpha = np.array([v.omega * (1.0 + v.z.z) for v in vals])
    rate = lambda u: f.phase.theta_deriv(u, x_is_log=True, log_derivative=True)
    mids = 0.5 * (us[1:] + us[:-1])
    dr = [abs(rate(u) - a) for u, a in zip(us, alpha)] + [
        abs(rate(u) - phase.read_t(float(u)).omega * exp(u)) for u in mids
    ]
    da = []
    for u in sorted(list(us) + list(mids)):
        if not us[0] + H_FD <= u <= us[-1] - H_FD:
            continue
        fd = (log(f.M(u + H_FD, z_is_log=True)) - log(f.M(u - H_FD, z_is_log=True))) / (
            2 * H_FD
        )
        da.append(abs(fd - f.dlnM_dz(u, z_is_log=True) * exp(u)))
    eT = max(abs(v.T_WKB - P.T_exact(v.z.z)) / abs(v.M) for v in vals)
    row = {
        "row": label,
        "h": h,
        "eps_a": eT,
        "max_abs_rate_err": max(dr),
        "max_abs_dlnM_du_err": max(da),
        "dtheta_between": max(dr) * h,
        "dlnM_between": max(da) * h,
        "min_rate": float(min(abs(alpha))),
    }
    out["rows"].append(row)
    print(row)
out["dtheta_max"] = max(r["eps_a"] + r["dtheta_between"] for r in out["rows"])
out["dlnM_max"] = max(r["eps_a"] + r["dlnM_between"] for r in out["rows"])
# the Levin phase derivative (omega) and d ln M/dz inconsistencies, relative to the phase rate:
# a factor M (cos theta theta' + dlnM sin theta) moves by at most this fraction of M theta'
out["omega_rel_max"] = max(r["max_abs_rate_err"] / r["min_rate"] for r in out["rows"])
out["dlnM_rel_max"] = max(r["max_abs_dlnM_du_err"] / r["min_rate"] for r in out["rows"])
out["delta_phase"] = out["dtheta_max"] + out["omega_rel_max"]
out["delta_amp"] = out["dlnM_max"] + out["dlnM_rel_max"]
print({k: v for k, v in out.items() if k != "rows"})
print("dtheta_max", out["dtheta_max"], "dlnM_max", out["dlnM_max"])
(REPO / "var/handover-25/state/partA_carry.json").write_text(json.dumps(out, indent=1))
