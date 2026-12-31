"""qcd-consistent-eos prompt 05: Q2's table, the flags and the sums of the times, again, straight from the
stores' own files. It is 04's recompute_q4.py with these stores' names, and shares no code with
measure_low_k.py or plan-checks/: plain
SQL on each shard, opened read-only and immutable; k tau reduced exactly with fractions; and the two-term
fit from its normal equations. Standard library only.

Usage: python -I recompute_q2.py STORES_DIR (in which the consistent-eos-05 stores are)
"""

import sqlite3
import sys
from fractions import Fraction
from math import atan2, cos, fsum, hypot, log, pi, remainder, sin
from pathlib import Path

# 2 pi to 50 digits, so that k tau (up to 1e11 rad here) keeps every digit a double can hold
TWO_PI = Fraction("6.28318530717958647692528676655900576839433879875021")
SQL = """
select wk.k_inv_Mpc, wq.k_inv_Mpc, wr.k_inv_Mpc, z.z, b.tau_Mpc, b.tau_lo_Mpc, i.total, i.total_abserr,
       i.total_converged, i.total_within_request, i.total_phase_limited,
       i.compute_time, i.WKB_Levin_elapsed, i.WKB_Levin_evaluations, i.analytic_compute_time
from QuadSourceIntegral i
join wavenumber_exit_time ek on ek.serial = i.k_wavenumber_exit_serial
join wavenumber_exit_time eq on eq.serial = i.q_wavenumber_exit_serial
join wavenumber_exit_time er on er.serial = i.r_wavenumber_exit_serial
join wavenumber wk on wk.serial = ek.wavenumber_serial
join wavenumber wq on wq.serial = eq.wavenumber_serial
join wavenumber wr on wr.serial = er.wavenumber_serial
join redshift z on z.serial = i.z_response_serial
join BackgroundModelValue b on b.z_serial = i.z_response_serial and b.model_serial = i.model_serial
"""


def fit(points):
    """A, phi, largest residual over A and the count, for y = A sin(theta + phi)."""
    ss = fsum(sin(t) ** 2 for t, _ in points)
    cc = fsum(cos(t) ** 2 for t, _ in points)
    sc = fsum(sin(t) * cos(t) for t, _ in points)
    sy = fsum(sin(t) * y for t, y in points)
    cy = fsum(cos(t) * y for t, y in points)
    det = ss * cc - sc * sc
    a, b = (sy * cc - cy * sc) / det, (cy * ss - sy * sc) / det
    A = hypot(a, b)
    res = max(abs(y - a * sin(t) - b * cos(t)) for t, y in points) / A
    return A, atan2(b, a), res, len(points)


got = {}
for name, stem in (
    ("QCD_Cosmology", "qcd-lowk"),
    ("QCD_Consistent", "consistent-lowk"),
):
    rows = []
    for shard in sorted(
        Path(sys.argv[1]).glob(f"consistent-eos-05-{stem}-shard*.sqlite")
    ):
        db = sqlite3.connect(f"file:{shard}?mode=ro&immutable=1", uri=True)
        rows += db.execute(SQL).fetchall()
        db.close()
    late, err = {}, {}
    for k, q, r, z, tau, tau_lo, total, abserr, *_ in rows:
        if 240 <= z < 5000:
            angle = Fraction(k) * (Fraction(tau) + Fraction(tau_lo))
            mode = tuple(float(f"{x:.4g}") for x in (k, *sorted((q, r))))
            late.setdefault(mode, []).append((float(angle % TWO_PI), total / (1 + z)))
            err.setdefault(mode, []).append(abserr / (1 + z))
    got[name] = {m: (*fit(p), max(err[m])) for m, p in late.items()}
    n = [sum(1 for x in rows if not x[8]), sum(1 for x in rows if not x[9]), sum(1 for x in rows if x[10])]  # fmt: skip
    s = [fsum(x[i] or 0 for x in rows) for i in (11, 12, 13, 14)]
    print(f"{name}: {len(rows)} rows, {len({x[3] for x in rows})} response redshifts; not converged {n[0]}, not within request {n[1]}, phase-limited {n[2]}")  # fmt: skip
    print(f"  sums: compute_time {s[0]:.6g}, WKB_Levin_elapsed {s[1]:.6g}, WKB_Levin_evaluations {s[2]:.6g}, analytic_compute_time {s[3]:.6g}")  # fmt: skip

print("k, q, r [1/Mpc] | A Q, A C [Mpc^2] | ln C/Q | dphi [rad] | rows | largest of the residuals and abserr / A")  # fmt: skip
for m in sorted(got["QCD_Cosmology"]):
    (A, f, e, n, d), (B, g, h, l, c) = (got[x][m] for x in ("QCD_Cosmology", "QCD_Consistent"))  # fmt: skip
    print(f"{m} | {A:.6e} {B:.6e} | {log(B / A):+.4e} | {remainder(g - f, 2 * pi):+.4e} | {n}/{l} | {max(e, h, d / A, c / B):.1e}")  # fmt: skip
