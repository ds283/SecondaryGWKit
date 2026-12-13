"""handover prompt 15, section 3: out/seam_rows_15.txt, items 1-6, from state/census_scope.md, state/rules.md,
state/listed_15.json, state/records_15.json and out/distributions_15.txt. Computes nothing new beyond counts and
selections of what those hold. Standard library only.

usage: ./venv/bin/python -I var/handover-15/scripts/report_15.py
"""

import hashlib
import json
import os
import re
import sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(HERE)
SCOPE = os.path.join(BASE, "state", "census_scope.md")
RULES = os.path.join(BASE, "state", "rules.md")
LISTED = os.path.join(BASE, "state", "listed_15.json")
RECORDS = os.path.join(BASE, "state", "records_15.json")
OUT = os.path.join(BASE, "out", "seam_rows_15.txt")
TREES = ("A", "H7", "H8")


def sha256(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def g(x, f=".3e"):
    return "None" if x is None else format(x, f)


def main():
    L = json.load(open(LISTED))
    RC = json.load(open(RECORDS))["rows"]
    listed = L["listed"]
    tau = {int(k): v for k, v in L["tau"].items()}
    lim = set(L["oracle_limited"])
    o = []
    w = o.append
    w("SEAM-BAND ROWS AGAINST THE ORACLE, AT A3 v2's CODE AND AT TODAY'S (handover prompt 15, section 3)")
    w(f"script {os.path.abspath(__file__)} sha256 {sha256(__file__)}")
    for p in (SCOPE, RULES, LISTED, RECORDS):
        w(f"input  {p} sha256 {sha256(p)}")
    w("A = A3 v2 as stored; H7, H8 = levin-phase-floor 08's census (08's code, 51ed6f69) at rtol 1e-7, 1e-8.")
    w("rho = |total/analytic_rad - 1|; delta = |total - analytic_rad|; E = largest |analytic_rad| over the row and two")
    w("z_response nodes each side in its (k, q, r) list (same tree); sigma = delta/E. Class N: sigma <= tau and")
    w("(|analytic_rad| <= E/10 or a sign change in the window); D: sigma > tau; U: neither.")

    # 1
    w("\n" + "=" * 110)
    w("1. THE CENSUS'S SCOPE (state/census_scope.md, 'In three lines')")
    txt = open(SCOPE).read()
    three = txt[txt.index("## In three lines"):].split("\n", 1)[1].strip()
    for line in three.splitlines():
        w("   " + line)

    # 2
    w("\n" + "=" * 110)
    w("2. THE BOUNDS (state/rules.md section 3; tau = 10 x max(tau_seam, tau_oracle(decade)))")
    w(f"   tau_seam = {L['tau_seam']:.6e}: SEAM-RESIDUE.md section 1's largest |D|, `together` x_resp 980, 3.623e-3 in units of N,")
    w("              over |N| = 9/8 (HANDOVER-B1.md section 2: N = -(9/8) total/predicted).")
    rt = open(RULES).read()
    tab = [l for l in rt.splitlines() if re.match(r"\| 1e\d+", l)]
    w("   decade | seam rows | n0 no-Levin | tau_oracle | its source | max from | tau")
    for l in tab:
        cells = [c.strip().replace("$", "").replace("\\sigma_A", "sigma_A").replace("\\rho_A", "rho_A").replace("**", "")
                 for c in l.strip("|").split("|")]
        w("   " + " | ".join(cells))
    w("   '*' = oracle-limited (fewer than 20 no-Levin rows): tau_oracle is the p99 of sigma at A over ALL the decade's")
    w("   seam rows, i.e. read off the population it judges; tau there is 7.9-9.6, so a D needs delta > ~8-10 E.")

    # 3
    w("\n" + "=" * 110)
    w("3. COUNTS BY DECADE: the rows listed, and their classes N / D / U at A, H7 and H8")
    w(f"   listed: {len(listed)} rows (rho > 0.1 at A or at H7, and the 20 largest sigma at A and at H7; the top-20 sets")
    w(f"   add no row beyond the rho > 0.1 set). Why listed: rho_A>0.1 {sum('rho_A>0.1' in r['why_listed'] for r in listed)}, "
      f"rho_H7>0.1 {sum('rho_H7>0.1' in r['why_listed'] for r in listed)}, "
      f"both {sum('rho_A>0.1' in r['why_listed'] and 'rho_H7>0.1' in r['why_listed'] for r in listed)}.")
    w(f"   {'decade':>7} {'listed':>6} | {'A  N':>5} {'D':>4} {'U':>4} | {'H7 N':>5} {'D':>4} {'U':>4} | {'H8 N':>5} {'D':>4} {'U':>4}")
    decs = sorted({r["decade"] for r in listed} | {int(d) for d in L["counts_all"]["A"]})
    tot = {t: Counter() for t in TREES}
    for d in decs:
        sub = [r for r in listed if r["decade"] == d]
        line = f"   {'1e' + str(d) + ('*' if d in lim else ''):>7} {len(sub):6d} |"
        for t in TREES:
            c = Counter(r[f"{t}_class"] for r in sub)
            tot[t].update(c)
            line += f" {c['N']:5d} {c['D']:4d} {c['U']:4d} |"
        w(line)
    w(f"   {'all':>7} {len(listed):6d} |" + "".join(f" {tot[t]['N']:5d} {tot[t]['D']:4d} {tot[t]['U']:4d} |" for t in TREES))
    w("   Over EVERY seam-band row, listed or not (out/class_all_15.txt), D is A 172, H7 42, H8 42; one D row at H7")
    w("   is not in the listing (rho_A, rho_H7 <= 0.1 and not among the top-20 sigma); it is reported in item 5.")
    ch = Counter((r["A_class"], r["H7_class"]) for r in listed)
    w(f"   listed rows by (class at A -> class at H7): {dict(sorted(ch.items()))}")
    ch8 = Counter((r["H7_class"], r["H8_class"]) for r in listed)
    w(f"   listed rows by (class at H7 -> class at H8): {dict(sorted(ch8.items()))}")
    nsc = sum(1 for r in listed if r["H7_sign_change"])
    nsca = sum(1 for r in listed if r["H7_sign_change_adjacent"])
    nz = sum(1 for r in listed if r["H7_arad_over_E"] <= 0.1)
    for t in TREES:
        cc = Counter((r[f"{t}_class"], r[f"{t}_analytic_converged"]) for r in listed)
        w(f"   listed rows by (class at {t}, the oracle's own 'converged' flag at {t}): {dict(sorted(cc.items(), key=str))}")
    w(f"   at H7, of the {len(listed)} listed rows: sign change in the window {nsc}; with an adjacent node only {nsca}; "
      f"|analytic_rad| <= E/10 {nz}.")

    # 4
    w("\n" + "=" * 110)
    w("4. EVERY ROW WITH rho > 1 AT A: its class and sigma at A and at H7 (H8 beside)")
    big = sorted([r for r in listed if r["A_rho"] > 1], key=lambda r: -r["A_rho"])
    w(f"   {len(big)} rows. Ordered by rho at A, largest first. 'tau' is the decade's bound.")
    w(f"   {'row':>9} {'z_resp':>10} {'dec':>5} {'k':>9} {'q':>9} {'r':>9} | {'rho_A':>9} {'cls':>3} {'sigma_A':>9} | "
      f"{'rho_H7':>9} {'cls':>3} {'sigma_H7':>9} | {'cls8':>4} {'sigma_H8':>9} | {'tau':>9} {'|arad_H7|/E':>11} {'sgn':>3}")
    for r in big:
        mark = ""
        if abs(r["A_rho"] - 96.94) < 0.01:
            mark = "  <- the 96.9"
        elif abs(r["A_rho"] - 20.5) < 0.05:
            mark = "  <- the 20.5"
        elif abs(r["A_rho"] - 17.8) < 0.05:
            mark = "  <- the 17.8"
        w(f"   {r['row']:>9} {r['z_response']:10.4e} {'1e' + str(r['decade']) + ('*' if r['oracle_limited'] else ''):>5} "
          f"{r['k_inv_Mpc']:9.3e} {r['q_inv_Mpc']:9.3e} {r['r_inv_Mpc']:9.3e} | "
          f"{r['A_rho']:9.3e} {r['A_class']:>3} {r['A_sigma']:9.3e} | {r['H7_rho']:9.3e} {r['H7_class']:>3} {r['H7_sigma']:9.3e} | "
          f"{r['H8_class']:>4} {r['H8_sigma']:9.3e} | {r['tau']:9.3e} {r['H7_arad_over_E']:11.3f} {'y' if r['H7_sign_change'] else 'n':>3}{mark}")
    c4 = Counter((r["A_class"], r["H7_class"]) for r in big)
    w(f"   by (class at A -> class at H7): {dict(sorted(c4.items()))}")

    # 5
    w("\n" + "=" * 110)
    w("5. EVERY D ROW AT H7, with the records that bear on it (stated, not explained). Full records, every group call")
    w("   and both partitions: out/records_15.txt. Columns:")
    w("   sig A/7/8 = sigma at A/H7/H8; conv7 = H7 total_converged; ae7/d = H7 total_abserr / delta_H7;")
    w("   move = |total_H8 - total_H7| / (abserr_H7 + abserr_H8) (> 1: moves beyond them, quadrature-limited);")
    w("   anA = analytic at A: abserr / |analytic_rad_A|, converged; osc = oscillatory factors in A's last Levin sub-interval;")
    w("   gap = A's largest clamp gap (log(1+z)); dep/reg = H7 group calls' largest max_depth / regions in all;")
    w("   d7/an7 = delta_H7 / the census's own analytic abserr at H7 (analytic_06h.h; <= 1: the oracle's declared error covers delta);")
    w("   ho = the H7 partition (pickle result_full) holds a 'handover' record. The checkpoint itself holds no partition.")
    D = [r for r in RC if r["class"]["H7"] == "D"]
    U = [r for r in RC if r["class"]["H7"] == "U"]

    def line5(r):
        return (f"   {r['row']:>9}{'' if r['listed'] else '!'} {r['z_response']:10.4e} {r['k']:9.3e} {r['q']:9.3e} {r['r']:9.3e} | "
                f"{r['class']['A']}/{r['class']['H7']}/{r['class']['H8']} {g(r['sigma']['A'], '.2e')}/{g(r['sigma']['H7'], '.2e')}/{g(r['sigma']['H8'], '.2e')} "
                f"rho7 {g(r['rho']['H7'], '.2e')} | conv7 {'T' if r['H7_total_converged'] else 'F'} ae7/d {g(r['H7_abserr_over_delta'], '.1e')} | "
                f"move {g(r['move_H7_H8'] / r['abserr_sum_H7_H8'] if r['abserr_sum_H7_H8'] > 0 else None, '.2f')} | "
                f"anA {g(r['A_analytic_abserr_over_absarad'], '.1e')} {'T' if r['A_analytic_converged'] else 'F'} "
                f"d7/an7 {g(r['H7_delta_over_analytic_abserr'], '.1e')} | "
                f"osc {r['A_n_osc_last_levin']} gap {g(r['A_max_clamp_gap'], '.2e')} | dep/reg {r['H7_group_max_depth']}/{r['H7_group_num_regions']} | "
                f"ho {'y' if r['H7_handover'] else 'n'}")

    w(f"\n   5a. D at H7: {len(D)} rows ('!' = not in the listing). By decade: "
      f"{dict(sorted(Counter('1e' + str(r['decade']) for r in D).items()))}")
    w(f"   {'row':>10} {'z_resp':>10} {'k':>9} {'q':>9} {'r':>9} | cls A/7/8, sig A/7/8")
    for r in D:
        w(line5(r))
    w("\n   Summary over the D rows at H7:")
    w(f"     total_converged at H7: {dict(Counter(r['H7_total_converged'] for r in D))}; at H8: "
      f"{dict(Counter(r['H8_total_converged'] for r in D))}")
    w(f"     H7 total_abserr / delta_H7: max {max(r['H7_abserr_over_delta'] for r in D):.2e}")
    w(f"     moves H7->H8 beyond the two abserrs: {sum(r['moves_beyond_abserrs'] for r in D)} of {len(D)}")
    w(f"     analytic at A converged: {dict(Counter(r['A_analytic_converged'] for r in D))}; abserr/|analytic_rad_A|: "
      f"min {min(r['A_analytic_abserr_over_absarad'] for r in D):.2e}, max {max(r['A_analytic_abserr_over_absarad'] for r in D):.2e}")
    w(f"     analytic at H7 (census) converged: {dict(Counter(r['H7_analytic_converged'] for r in D))}")
    w(f"     delta_H7 <= the census's analytic abserr at H7: {sum(1 for r in D if r['H7_delta_over_analytic_abserr'] <= 1)} of {len(D)}; "
      f"delta_A <= A's analytic abserr: {sum(1 for r in D if r['A_delta_over_analytic_abserr'] <= 1)} of {len(D)}; "
      f"delta_H7 / analytic abserr_H7: min {min(r['H7_delta_over_analytic_abserr'] for r in D):.2e}, "
      f"max {max(r['H7_delta_over_analytic_abserr'] for r in D):.2e}")
    w(f"     oscillatory factors in A's last Levin sub-interval: {dict(Counter(r['A_n_osc_last_levin'] for r in D))}")
    w(f"     H7 group calls' largest max_depth: {dict(sorted(Counter(r['H7_group_max_depth'] for r in D).items()))}")
    w(f"     class at A: {dict(Counter(r['class']['A'] for r in D))}; at H8: {dict(Counter(r['class']['H8'] for r in D))}")
    w(f"     H7 partition holds a 'handover' record: {dict(Counter(bool(r['H7_handover']) for r in D))}; "
      f"pickle read: {dict(Counter(r['H7_pickle']['status'] for r in D))}")
    w(f"     (k, q, r) triples among them: {dict(Counter(f'{r["k"]:.3e},{r["q"]:.3e},{r["r"]:.3e}' for r in D))}")

    w(f"\n   5b. Listed U rows at H7 (acceptance item 4 asks for the same records): {len(U)} rows. By decade: "
      f"{dict(sorted(Counter('1e' + str(r['decade']) + ('*' if r['decade'] in lim else '') for r in U).items()))}")
    for r in U:
        w(line5(r))
    w(f"   Summary over the U rows at H7: delta_H7 <= analytic abserr_H7 on {sum(1 for r in U if r['H7_delta_over_analytic_abserr'] <= 1)} of {len(U)}; "
      f"analytic at A converged {dict(Counter(r['A_analytic_converged'] for r in U))}; "
      f"moves beyond the abserrs {sum(r['moves_beyond_abserrs'] for r in U)}; H7 total_converged "
      f"{dict(Counter(r['H7_total_converged'] for r in U))}")

    # 6
    w("\n" + "=" * 110)
    w("6. BESIDE VERIFICATION SECTION 5.6")
    s = L["stats"]
    w("   seam band (6080 rows):        median rho      max rho     | no-Levin rows (stratum 0, by A's partition): n, median, max")
    w(f"   section 5.6 (A, as published): 5.314e-04     96.94        | 2489, 4.98e-06, 6.43e-03")
    for t in TREES:
        w(f"   {t:<4} (this re-take):          {s[t]['median']:.3e}     {s[t]['max']:.4g}    | {s[t]['n0']}, {s[t]['median0']:.3e}, "
          f"{s[t]['max0']:.3e}   (max at row {s[t]['argmax_row']})")
    w("   by decade, median / max of rho at A, H7, H8:")
    for d, v in sorted(L["stats_by_decade"].items(), key=lambda x: int(x[0])):
        w(f"     1e{d}{'*' if int(d) in lim else ' '}: " + "   ".join(f"{t} {v[t]['median']:.3e} / {v[t]['max']:.3e}" for t in TREES))
    w("   (stratum 0 at H7 and H8 is the rows with no Levin sub-interval in A's partition; the census's own partition is")
    w("    not in its checkpoint, so it was not re-stratified.)")

    open(OUT, "w").write("\n".join(o) + "\n")
    print(f"written {OUT}: {os.path.getsize(OUT)} bytes, sha256 {sha256(OUT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
