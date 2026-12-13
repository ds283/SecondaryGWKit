"""handover prompt 15, section 1 steps 5 and 6: the listing and the classes, by state/rules.md.

Reads state/rules.md (it prints its SHA-256 and mtime; it refuses if the JSON block is missing) and the join
(tmp/joined_15.jsonl). At each tree A, H7 and H8 it forms rho, delta, E and sigma for every row (metrics_15.py), lists
every seam-band row with rho > 0.1 at A or at H7 and the 20 largest sigma at A and at H7 (one list, the union), and
classes every listed row at each tree:
  D if sigma > tau(decade); N if sigma <= tau and (|analytic_rad| <= E/10 or a sign change in the window); U otherwise.
The class is also computed, for the counts only, over every seam-band row, listed or not (out/class_all_15.txt).

Writes:
  out/rows_15.csv          one line per listed row (prompt 15 section 3's columns, and more);
  state/listed_15.json     the same, with the A partition's sub-intervals and the window ids, for records_15.py and
                           report_15.py;
  out/class_all_15.txt     the classes over every seam-band row, by decade (context for the listing's counts).
Standard library and numpy only.

usage: ./venv/bin/python -I var/handover-15/scripts/listing_15.py
"""

import csv
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402

import metrics_15 as M  # noqa: E402

BASE = os.path.dirname(HERE)
RULES = os.path.join(BASE, "state", "rules.md")
JOINED = os.path.join(BASE, "tmp", "joined_15.jsonl")
CSV = os.path.join(BASE, "out", "rows_15.csv")
LISTED = os.path.join(BASE, "state", "listed_15.json")
CLASS_ALL = os.path.join(BASE, "out", "class_all_15.txt")


def sha256(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def read_rules():
    txt = open(RULES).read()
    m = re.search(r"```json\n(.*?)\n```", txt, re.S)
    if m is None:
        raise SystemExit("rules.md has no JSON block")
    return json.loads(m.group(1))


def klass(m, tau, near):
    if m["sigma"] > tau:
        return "D"
    if abs(m["analytic_rad"]) <= near * m["E"] or m["sign_change"]:
        return "N"
    return "U"


def main():
    t0 = time.time()
    print("LISTING AND CLASSES (handover prompt 15, steps 5 and 6)")
    print(f"script          {os.path.abspath(__file__)}  sha256 {sha256(__file__)}")
    print(f"metrics module  {M.__file__}  sha256 {sha256(M.__file__)}")
    st = os.stat(RULES)
    print(f"rules.md        {RULES}  sha256 {sha256(RULES)}  mtime {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(st.st_mtime))}")
    print(f"input           {JOINED}  sha256 {sha256(JOINED)}")
    R = read_rules()
    tau = {int(k): v for k, v in R["tau"].items()}
    limited = set(R["oracle_limited"])
    near = R["near_zero_fraction"]
    print(f"bounds read: tau_seam {R['tau_seam']!r}; tau {tau}; oracle-limited {sorted(limited)}")

    rows = M.load(JOINED)
    by_id = {r["row"]: r for r in rows}
    win, adj, _ = M.windows(rows)
    met = {t: M.metrics(rows, t) for t in M.TREES}
    seam = [r for r in rows if M.is_seam(r)]
    for r in seam:
        if M.decade(r["zf"]) not in tau:
            raise SystemExit(f"row {r['row']}: decade {M.decade(r['zf'])} has no bound in rules.md")

    # ---- the listing
    why = {}
    for r in seam:
        for t in ("A", "H7"):
            if met[t][r["row"]]["rho"] > R["rho_list_threshold"]:
                why.setdefault(r["row"], []).append(f"rho_{t}>0.1")
    for t in ("A", "H7"):
        top = sorted(seam, key=lambda r: -met[t][r["row"]]["sigma"])[: R["top_sigma_n"]]
        for rank, r in enumerate(top, 1):
            why.setdefault(r["row"], []).append(f"top_sigma_{t}#{rank}")
    listed = sorted(why, key=lambda x: (by_id[x]["zf"], by_id[x]["shard"], by_id[x]["serial"]))
    print(f"listed rows: {len(listed)}  (rho>0.1 at A: {sum(1 for x in why if 'rho_A>0.1' in why[x])}; "
          f"at H7: {sum(1 for x in why if 'rho_H7>0.1' in why[x])}; top-20 sigma at A and at H7 add "
          f"{sum(1 for x in why if not any(w.startswith('rho') for w in why[x]))} more)")

    # ---- classes, every seam-band row (for the context counts) and the listed rows
    cls = {t: {} for t in M.TREES}
    for r in seam:
        d = M.decade(r["zf"])
        for t in M.TREES:
            cls[t][r["row"]] = klass(met[t][r["row"]], tau[d], near)

    # ---- the CSV and the JSON
    trees_cols = ["total", "analytic_rad", "rho", "delta", "E", "sigma", "class", "total_abserr", "total_converged",
                  "total_phase_limited", "analytic_abserr", "analytic_converged", "arad_over_E", "sign_change",
                  "sign_change_adjacent"]
    header = ["shard", "serial", "row", "k_inv_Mpc", "q_inv_Mpc", "r_inv_Mpc", "z_response", "decade", "oracle_limited",
              "tau", "n_window", "why_listed"] + [f"{t}_{c}" for t in M.TREES for c in trees_cols]
    out = []
    with open(CSV, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for x in listed:
            r = by_id[x]
            d = M.decade(r["zf"])
            rec = {
                "shard": r["shard"], "serial": r["serial"], "row": x,
                "k_inv_Mpc": float.fromhex(r["k"]), "q_inv_Mpc": float.fromhex(r["q"]), "r_inv_Mpc": float.fromhex(r["r"]),
                "z_response": r["zf"], "decade": d, "oracle_limited": d in limited, "tau": tau[d],
                "n_window": met["A"][x]["n_window"], "why_listed": ";".join(why[x]),
            }
            for t in M.TREES:
                m = met[t][x]
                rec.update({
                    f"{t}_total": m["total"], f"{t}_analytic_rad": m["analytic_rad"], f"{t}_rho": m["rho"],
                    f"{t}_delta": m["delta"], f"{t}_E": m["E"], f"{t}_sigma": m["sigma"], f"{t}_class": cls[t][x],
                    f"{t}_total_abserr": float.fromhex(r[t]["total_abserr"]),
                    f"{t}_total_converged": bool(r[t]["total_converged"]),
                    f"{t}_total_phase_limited": r[t]["total_phase_limited"],
                    f"{t}_analytic_abserr": None if r[t]["analytic_abserr"] is None else float.fromhex(r[t]["analytic_abserr"]),
                    f"{t}_analytic_converged": r[t]["analytic_converged"],
                    f"{t}_arad_over_E": m["arad_over_E"], f"{t}_sign_change": m["sign_change"],
                    f"{t}_sign_change_adjacent": m["sign_change_adjacent"],
                })
            w.writerow([repr(rec[h]) if isinstance(rec[h], float) else rec[h] for h in header])
            rec["window"] = win[x]
            rec["A_subintervals"] = r["A"]["subintervals"]
            rec["H7_unit"] = r["H7"]["unit"]
            rec["H8_unit"] = r["H8"]["unit"]
            rec["H7_pickle"] = r["H7"]["pickle"]
            rec["H8_pickle"] = r["H8"]["pickle"]
            for t in ("H7", "H8"):
                for k in ("n_group_calls", "group_max_depth", "group_num_regions", "group_all_converged"):
                    rec[f"{t}_{k}"] = r[t][k]
            rec["window_A_analytic_rad"] = {y: met["A"][y]["analytic_rad"] for y in win[x]}
            rec["window_H7_analytic_rad"] = {y: met["H7"][y]["analytic_rad"] for y in win[x]}
            out.append(rec)
    print(f"written {CSV}: {len(out)} rows, {os.path.getsize(CSV)} bytes, sha256 {sha256(CSV)}")

    # ---- the seam-band statistics item 6 needs (every seam row; A's stratum 0)
    stats = {}
    for t in M.TREES:
        rho = np.array([met[t][r["row"]]["rho"] for r in seam])
        rho0 = np.array([met[t][r["row"]]["rho"] for r in seam if M.no_levin(r)])
        stats[t] = {"n": len(rho), "median": float(np.median(rho)), "max": float(np.max(rho)),
                    "argmax_row": seam[int(np.argmax(rho))]["row"], "n0": len(rho0),
                    "median0": float(np.median(rho0)), "max0": float(np.max(rho0))}
        print(f"seam band at {t}: n {len(rho)}, rho median {stats[t]['median']:.4e}, max {stats[t]['max']:.4e}; "
              f"no-Levin (A's partition) n {len(rho0)}, median {stats[t]['median0']:.4e}, max {stats[t]['max0']:.4e}")
    # by decade at each tree, for the record
    stats_dec = {}
    for d in sorted({M.decade(r["zf"]) for r in seam}):
        sub = [r for r in seam if M.decade(r["zf"]) == d]
        stats_dec[d] = {t: {"median": float(np.median([met[t][r["row"]]["rho"] for r in sub])),
                            "max": float(np.max([met[t][r["row"]]["rho"] for r in sub]))} for t in M.TREES}

    json.dump({"rules_sha256": sha256(RULES), "tau": tau, "tau_seam": R["tau_seam"], "oracle_limited": sorted(limited),
               "listed": out, "stats": stats, "stats_by_decade": stats_dec,
               "counts_all": {t: {str(d): dict(Counter(cls[t][r["row"]] for r in seam if M.decade(r["zf"]) == d))
                                  for d in sorted({M.decade(r["zf"]) for r in seam})} for t in M.TREES}},
              open(LISTED, "w"), indent=1, default=float)
    print(f"written {LISTED}: sha256 {sha256(LISTED)}")

    with open(CLASS_ALL, "w") as f:
        f.write("Classes over EVERY seam-band row (listed or not), by decade, at A, H7 and H8 (rules.md; context for the\n"
                f"listing's counts). rules.md sha256 {sha256(RULES)}. Script {os.path.abspath(__file__)} sha256 {sha256(__file__)}.\n\n")
        f.write(f"{'decade':>7} {'n':>5} | {'A: N':>6} {'D':>5} {'U':>5} | {'H7: N':>6} {'D':>5} {'U':>5} | {'H8: N':>6} {'D':>5} {'U':>5}\n")
        for d in sorted({M.decade(r["zf"]) for r in seam}):
            sub = [r for r in seam if M.decade(r["zf"]) == d]
            line = f"{'1e' + str(d) + ('*' if d in limited else ''):>7} {len(sub):5d} |"
            for t in M.TREES:
                c = Counter(cls[t][r["row"]] for r in sub)
                line += f" {c['N']:6d} {c['D']:5d} {c['U']:5d} |"
            f.write(line + "\n")
        tot = {t: Counter(cls[t][r["row"]] for r in seam) for t in M.TREES}
        f.write(f"{'all':>7} {len(seam):5d} |" + "".join(f" {tot[t]['N']:6d} {tot[t]['D']:5d} {tot[t]['U']:5d} |" for t in M.TREES) + "\n")
        f.write("\nN here is sigma <= tau with |analytic_rad| <= E/10 or a sign change; a row far from a zero with sigma <= tau is U.\n"
                "Most unlisted rows sit far below tau and away from a zero of the oracle, so they class U: U is 'neither', not 'bad'.\n")
    print(f"written {CLASS_ALL}")

    # ---- a summary to stdout
    for t in M.TREES:
        c = Counter(rec[f"{t}_class"] for rec in out)
        print(f"listed rows' classes at {t}: {dict(sorted(c.items()))}")
    print(f"elapsed {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
