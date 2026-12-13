"""handover prompt 15, step 4: tau per decade from section 2's formula, tau = 10 x max(tau_seam, tau_oracle(decade)).
tau_seam = 3.623e-3 / (9/8) (SEAM-RESIDUE.md section 1, `together` 980's D, in units of N with |N| = 9/8);
tau_oracle(decade) = the p99 values printed by distributions_15.py (out/distributions_15.txt), copied here by repr.
Stdlib only. usage: ./venv/bin/python -I tau_15.py"""
TAU_SEAM = 3.623e-3 / (9 / 8)
P99 = {  # decade: (n0, p99 rho_A over the n0 no-Levin rows, p99 sigma_A over all the decade's seam rows)
    5: (0, None, 0.9251336901754252),
    6: (0, None, 0.8302577872581804),
    7: (0, None, 0.8123762197338497),
    8: (0, None, 0.9591324697820238),
    9: (12, 0.0010665220166558513, 0.7890157221998325),
    10: (85, 0.0003228607236430432, 0.9965781157484881),
    11: (204, 0.00015413618509840132, 0.09275325112995751),
    12: (460, 0.0008213779897017538, 0.03973342068542694),
    13: (512, 7.793625620062791e-06, 5.234739372921948e-06),
    14: (512, 5.293401889066018e-06, 1.967066625100517e-06),
    15: (576, 5.2754622100747994e-06, 1.7310406022414928e-06),
    16: (128, 1.2041575038674867e-05, 4.7679060708326265e-07),
}
print(f"tau_seam = 3.623e-3 / (9/8) = {TAU_SEAM!r}")
for d, (n0, r0, s) in P99.items():
    limited = n0 < 20
    to = s if limited else r0
    tau = 10 * max(TAU_SEAM, to)
    which = "oracle" if to > TAU_SEAM else "seam"
    print(f"decade 1e{d}{'*' if limited else ' '} n0={n0:4d} tau_oracle={to!r} ({'p99 sigma_A, all rows' if limited else 'p99 rho_A, no-Levin rows'}) "
          f"max from {which}; tau={tau!r}")
