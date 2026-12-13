"""handover prompt 15, section 1 step 4: the decade distributions section 2's bounds need, computed before state/rules.md
and before any listing. Prints, per decade of z_response in the seam band (z_response > 1e5), statistics over sets of
rows and nothing that names a row:
  - n, the decade's seam-band rows; n0, those with no Levin sub-interval (verification section 5.6, stratum 0);
  - p99 of rho at A over the n0 rows (tau_oracle where n0 >= 20), with their median and maximum, as section 5.6's table
    gives them, for the cross-check;
  - p99 of sigma at A over all n rows (tau_oracle where n0 < 20).
Also: the seam band's count, median and maximum of rho at A (section 5.6: 6080, 5.314e-04, 96.94); the number of (k, q, r)
triples and their list lengths; the window sizes.
Percentiles are numpy.percentile's default ('linear').

usage: ./venv/bin/python -I var/handover-15/scripts/distributions_15.py var/handover-15/tmp/joined_15.jsonl
"""

import hashlib
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import metrics_15 as M  # noqa: E402


def sha256(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    path = sys.argv[1]
    print("DECADE DISTRIBUTIONS FOR THE BOUNDS (handover prompt 15, step 4; before rules.md)")
    print(f"script          {os.path.abspath(__file__)}  sha256 {sha256(__file__)}")
    print(f"metrics module  {M.__file__}  sha256 {sha256(M.__file__)}")
    print(f"input           {os.path.abspath(path)}  sha256 {sha256(path)}")
    rows = M.load(path)
    _, _, by_triple = M.windows(rows)
    print(f"rows {len(rows)}; (k, q, r) triples {len(by_triple)}; list lengths {dict(Counter(len(v) for v in by_triple.values()))}")
    mA = M.metrics(rows, "A")
    seam = [r for r in rows if M.is_seam(r)]
    rho = np.array([mA[r["row"]]["rho"] for r in seam])
    print(f"seam-band rows {len(seam)}; distinct z_response {len({r['z_serial'] for r in seam})}")
    print(f"rho at A over the seam band: median {np.median(rho):.4e}, max {np.max(rho):.4e}  "
          f"(verification 5.6: 6080, 5.314e-04, 96.94)")
    print(f"non-finite rho {int(np.sum(~np.isfinite(rho)))}; analytic_rad == 0 at A: "
          f"{sum(1 for r in seam if mA[r['row']]['analytic_rad'] == 0.0)}")
    print(f"window sizes over the seam band: {dict(Counter(mA[r['row']]['n_window'] for r in seam))}")
    print()
    print(f"{'decade':>7} {'n':>5} {'n0':>5} | {'p99 rho_A (n0)':>15} {'median':>10} {'max':>10} | {'p99 sigma_A (all n)':>20} | "
          f"{'p99 rho_A (all n)':>18}")
    for d in sorted({M.decade(r['zf']) for r in seam}):
        sub = [r for r in seam if M.decade(r["zf"]) == d]
        s0 = [r for r in sub if M.no_levin(r)]
        r0 = np.array([mA[r["row"]]["rho"] for r in s0])
        sg = np.array([mA[r["row"]]["sigma"] for r in sub])
        ra = np.array([mA[r["row"]]["rho"] for r in sub])
        p99r0 = f"{np.percentile(r0, 99):15.4e} {np.median(r0):10.3e} {np.max(r0):10.3e}" if len(r0) else f"{'-':>15} {'-':>10} {'-':>10}"
        print(f"{'1e' + str(d):>7} {len(sub):5d} {len(s0):5d} | {p99r0} | {np.percentile(sg, 99):20.4e} | {np.percentile(ra, 99):18.4e}")
    print("\n(the p99 values are printed with 5 significant figures; rules.md takes them from here)")
    print("exact p99 values (repr), for rules.md:")
    for d in sorted({M.decade(r['zf']) for r in seam}):
        sub = [r for r in seam if M.decade(r["zf"]) == d]
        s0 = [r for r in sub if M.no_levin(r)]
        r0 = [mA[r["row"]]["rho"] for r in s0]
        sg = [mA[r["row"]]["sigma"] for r in sub]
        print(f"  decade {d}: n={len(sub)} n0={len(s0)} p99_rho_A_n0={repr(float(np.percentile(r0, 99))) if r0 else None} "
              f"p99_sigma_A_all={repr(float(np.percentile(sg, 99)))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
