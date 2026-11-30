"""The S3 count table (prompt 07d section 9.4.5, descriptive): the four Clenshaw-Curtis counts of every R33 call, from the
replay's record-by-record check (out/replay_calls.checks.json, each check holding the cc_07d of the one call that reproduces
its record bit for bit), summed per row over its group calls and its analytic calls, and tabulated on the moved rows of
the R32 -> R33 tabulation (out/qsi_rows_r32_r33.csv) and on the unmoved rows.

levin-phase-floor 07d, rehearsal agent, R33. New (prompt 07d). Reads only the two files named (and the rows file for the
keys); imports no tree code. Prints: totals; by moved/unmoved and by (k, q, r); rows in which no call made a CC solve, and
whether each is unmoved; the moved rows whose new declaration is smaller (e33 < e32); the rows whose total_converged
changed; the five rows with the largest |dtotal|/(e32 + e33); and writes out/cc_counts_rows.csv (every row).

    python -B cc_counts_r33.py
"""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

Z = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07d/rehearsal")
CK = Z / "out" / "replay_calls.checks.json"
ROWS = Z / "out" / "qsi_rows_r32_r33.csv"
RR = Z / "state" / "replay_rows.json"
K4 = ("num_cc_solves", "num_cc_gate_route_changes", "num_cc_noise_set", "num_cc_resampled")


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    print(f"# script {Path(__file__).resolve()} sha256 {sha256(__file__)}")
    for p in (CK, ROWS, RR):
        print(f"# input {p} sha256 {sha256(p)}")
    checks = json.loads(CK.read_text())["checks"]
    assert all(c["reproduces"] for c in checks), "a check that does not reproduce"
    rows_all = [tuple(e["key"]) for e in json.loads(RR.read_text())["rows"]]
    per = defaultdict(lambda: {"group": Counter(), "analytic": Counter()})
    ncalls = Counter()
    for c in checks:
        kind = "group" if c["path"].startswith("WKB_Levin") else "analytic"
        cc = c["cc_07d"]
        assert cc is not None and all(cc[k] is not None for k in K4), c["path"]
        key = tuple(c["key"])
        for k in K4:
            per[key][kind][k] += cc[k]
        per[key][kind]["calls"] += 1
        per[key][kind]["calls with a CC solve"] += cc["num_cc_solves"] > 0
        per[key][kind]["calls with a route change"] += cc["num_cc_gate_route_changes"] > 0
        ncalls[kind] += 1
    moved = {}
    with open(ROWS) as f:
        for r in csv.DictReader(f):
            moved[(float(r["k"]), float(r["q"]), float(r["r"]), float(r["z_response"]))] = r
    print(f"calls checked {dict(ncalls)}; rows with a check {len(per)} of {len(rows_all)}; moved rows {len(moved)}")
    tot = {"moved": {"group": Counter(), "analytic": Counter()}, "unmoved": {"group": Counter(), "analytic": Counter()}}
    nrows = Counter()
    for key in rows_all:
        cls = "moved" if key in moved else "unmoved"
        nrows[cls] += 1
        for kind in ("group", "analytic"):
            tot[cls][kind].update(per[key][kind])
    for cls in ("moved", "unmoved"):
        print(f"{cls} rows ({nrows[cls]}):")
        for kind in ("group", "analytic"):
            print(f"  {kind}: {dict(tot[cls][kind])}")
    no_cc = [k for k in rows_all if per[k]["group"]["num_cc_solves"] + per[k]["analytic"]["num_cc_solves"] == 0]
    print(f"rows in which no call made a Clenshaw-Curtis solve: {len(no_cc)}; of them moved: {sum(k in moved for k in no_cc)}")
    for k in no_cc:
        print(f"  {k}: moved {k in moved}; calls group {per[k]['group']['calls']}, analytic {per[k]['analytic']['calls']}")
    rows_no_cc_call = Counter()
    for k in rows_all:
        n_without = (per[k]["group"]["calls"] - per[k]["group"]["calls with a CC solve"]) + (per[k]["analytic"]["calls"] - per[k]["analytic"]["calls with a CC solve"])
        rows_no_cc_call[("moved" if k in moved else "unmoved", n_without > 0)] += 1
    print(f"rows by (moved?, has a call with no CC solve): {dict(sorted(rows_no_cc_call.items()))}")
    print("by (k, q, r): rows, moved, then the group and analytic sums over all its rows (solves / route changes / noise set / resampled)")
    byk = defaultdict(lambda: [0, 0, Counter(), Counter()])
    for k in rows_all:
        b = byk[k[:3]]
        b[0] += 1
        b[1] += k in moved
        b[2].update(per[k]["group"])
        b[3].update(per[k]["analytic"])
    for kk in sorted(byk):
        n, m, g, a = byk[kk]
        print(f"  {tuple(f'{x:.4g}' for x in kk)}: rows {n}, moved {m}; group {g['num_cc_solves']}/{g['num_cc_gate_route_changes']}/{g['num_cc_noise_set']}/{g['num_cc_resampled']}; "
              f"analytic {a['num_cc_solves']}/{a['num_cc_gate_route_changes']}/{a['num_cc_noise_set']}/{a['num_cc_resampled']}")

    def line(k, r):
        g, a = per[k]["group"], per[k]["analytic"]
        return (f"  {k}: total_converged {r['total_converged_32']} -> {r['total_converged_33']}; e32 {r['total_abserr_32']} e33 {r['total_abserr_33']}; "
                f"S3 ratio {float(r['s3_abs_dtotal_over_sum_abserr']):.4g}; group calls {g['calls']} (CC solves {g['num_cc_solves']}, route changes {g['num_cc_gate_route_changes']}, "
                f"noise set {g['num_cc_noise_set']}, resampled {g['num_cc_resampled']}); analytic calls {a['calls']} (CC solves {a['num_cc_solves']}, route changes "
                f"{a['num_cc_gate_route_changes']}, noise set {a['num_cc_noise_set']}, resampled {a['num_cc_resampled']})")

    conv = [k for k, r in moved.items() if r["total_converged_32"] != r["total_converged_33"]]
    print(f"rows whose total_converged changed: {len(conv)}")
    for k in sorted(conv):
        print(line(k, moved[k]))
    smaller = [k for k, r in moved.items() if Fraction(float.fromhex(r["total_abserr_33"])) < Fraction(float.fromhex(r["total_abserr_32"]))]
    print(f"moved rows whose new declaration is smaller (e33 < e32): {len(smaller)}; summed counts, group "
          f"{dict(sum((per[k]['group'] for k in smaller), Counter()))}; analytic {dict(sum((per[k]['analytic'] for k in smaller), Counter()))}")
    top = sorted(moved, key=lambda k: -float(moved[k]["s3_abs_dtotal_over_sum_abserr"]))[:5]
    print("the five moved rows with the largest |dtotal|/(e32 + e33):")
    for k in top:
        print(line(k, moved[k]))
    out = Z / "out" / "cc_counts_rows.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["k", "q", "r", "z_response", "moved", "smaller_declaration", "total_converged_32", "total_converged_33",
                    "s3_ratio"] + [f"{kind}_{x}" for kind in ("group", "analytic") for x in ("calls",) + K4 + ("calls with a CC solve", "calls with a route change")])
        for k in rows_all:
            r = moved.get(k)
            w.writerow(list(k) + [r is not None, k in smaller, r["total_converged_32"] if r else "", r["total_converged_33"] if r else "",
                                  r["s3_abs_dtotal_over_sum_abserr"] if r else ""]
                       + [per[k][kind][x] for kind in ("group", "analytic") for x in ("calls",) + K4 + ("calls with a CC solve", "calls with a route change")])
    print(f"wrote {out} sha256 {sha256(out)}")


if __name__ == "__main__":
    main()
