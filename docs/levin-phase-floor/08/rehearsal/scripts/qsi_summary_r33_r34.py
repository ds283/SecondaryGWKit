"""Summaries of the R34-against-R33 tabulation (tabulate_qsi_r33_r34.py's two CSVs), for stop 1.

levin-phase-floor 08, rehearsal agent, prompt 08 section 5 (07d section 5 item 3). 07d's rehearsal
agent's qsi_summary_r32_r33.py (ddeef93f...), with the store tags 32 -> 33 and 33 -> 34, the tree
path and this docstring changed by gen/make_qsi_summary_r33_r34.py (prompt 08); nothing else. Its
function `additions_07b` (called at the end of main) is 07b's, its name and heading kept: the
|dtotal|/abserr bands on rows whose total moved; regions per moved row and by (k, q, r); max-depth
changes and the rows at depth 20; the analytic and group records' regions; the group records whose
value moved, against both abserrs; the Levin records whose converged changed; and the group
records' abserr ratios. Reads only the two CSVs.

    python -B qsi_summary_r33_r34.py <rows csv> <records csv>
"""

import csv
import hashlib
import subprocess
import sys
from collections import Counter
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    rows_p, recs_p = sys.argv[1:3]
    print(f"# script {Path(__file__).resolve()} sha256 {sha256(__file__)}")
    print(f"# input {rows_p} sha256 {sha256(rows_p)}")
    print(f"# input {recs_p} sha256 {sha256(recs_p)}")
    t = "/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43"
    head = subprocess.run(["git", "--no-optional-locks", "-C", t, "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    print(f"# tree {t} HEAD {head}")
    rows = list(csv.DictReader(open(rows_p)))
    recs = list(csv.DictReader(open(recs_p)))
    T = lambda s: s == "True"
    key = lambda r: (r["k"], r["q"], r["r"], r["z_response"])
    print(f"moved rows: {len(rows)}; Levin records differing: {len(recs)}")
    what = Counter()
    for r in rows:
        what[(not T(r["total_bit_identical"]), not T(r["total_abserr_bit_identical"]),
              not T(r["analytic_rad_bit_identical"]))] += 1
    print("moved rows by (total moved, total_abserr moved, analytic_rad moved):")
    for k, v in sorted(what.items()):
        print(f"  {k}: {v}")
    tm = [r for r in rows if not T(r["total_bit_identical"])]
    print(f"rows whose total moved: {len(tm)}")
    for r in sorted(tm, key=lambda r: -float(r["abs_dtotal_over_abserr33"])):
        print(f"  {key(r)} |dT|/e33 {float(r['abs_dtotal_over_abserr33']):.3e} |dT|/e34 {float(r['abs_dtotal_over_abserr34']):.3e} "
              f"S3 {float(r['s3_abs_dtotal_over_sum_abserr']):.3e} e33 {r['total_abserr_33']} e34 {r['total_abserr_34']} "
              f"reg {r['WKB_Levin_num_regions_33']}->{r['WKB_Levin_num_regions_34']} depth {r['WKB_Levin_max_depth_33']}->{r['WKB_Levin_max_depth_34']} "
              f"conv {r['total_converged_33']}->{r['total_converged_34']} grp sp/wp/gr 33 {r['group_stationary_points_33']}/{r['group_window_pieces_33']}/{r['group_guarded_regions_33']} "
              f"34 {r['group_stationary_points_34']}/{r['group_window_pieces_34']}/{r['group_guarded_regions_34']}")
    ea = [r for r in rows if T(r["total_bit_identical"]) and not T(r["total_abserr_bit_identical"])]
    print(f"rows whose total_abserr moved with total bit-identical: {len(ea)}")
    print("rows whose regions or maximum depth changed:")
    for r in rows:
        if r["WKB_Levin_num_regions_33"] != r["WKB_Levin_num_regions_34"] or r["WKB_Levin_max_depth_33"] != r["WKB_Levin_max_depth_34"]:
            print(f"  {key(r)} reg {r['WKB_Levin_num_regions_33']}->{r['WKB_Levin_num_regions_34']} depth "
                  f"{r['WKB_Levin_max_depth_33']}->{r['WKB_Levin_max_depth_34']} total moved {not T(r['total_bit_identical'])} "
                  f"|dT|/e33 {float(r['abs_dtotal_over_abserr33']):.3e} conv {r['total_converged_33']}->{r['total_converged_34']}")
    print("Levin records whose four counts changed:")
    gc = Counter()
    for x in recs:
        c29 = tuple(int(x[f"{g}_33"]) for g in ("stationary_points", "window_pieces", "guarded_regions", "guard_at_depth_max"))
        c33 = tuple(int(x[f"{g}_34"]) for g in ("stationary_points", "window_pieces", "guarded_regions", "guard_at_depth_max"))
        if c29 != c33:
            gc[(x["kind"], x["record"].split(".", 1)[1] if x["kind"] == "analytic" else x["label"], c29, c33,
                x["converged_33"], x["converged_34"])] += 1
    for k, v in sorted(gc.items()):
        print(f"  {k}: {v}")
    print("group records with value bit-identical and abserr moved (no location in either):")
    n = 0
    for x in recs:
        f = set(x["fields_differing"].split())
        if x["kind"] == "group" and "value" not in f and "abserr" in f:
            n += 1
            a, b = float.fromhex(x["abserr_33"]), float.fromhex(x["abserr_34"])
            print(f"  {key(x)} {x['record']} {x['label']} fields {sorted(f)} abserr {x['abserr_33']} -> {x['abserr_34']} "
                  f"rel {(b - a) / a:+.3e} regions {x['regions_33']}->{x['regions_34']} sp {x['stationary_points_33']}/{x['stationary_points_34']}")
    print(f"  count: {n}")
    print("group records whose value moved:")
    for x in recs:
        if x["kind"] == "group" and "value" in x["fields_differing"].split():
            print(f"  {key(x)} {x['record']} {x['label']} |dv|/e33 {float(x['abs_dvalue_over_abserr33']):.3e} "
                  f"|dv|/e34 {float(x['abs_dvalue_over_abserr34']):.3e} regions {x['regions_33']}->{x['regions_34']} "
                  f"sp {x['stationary_points_33']}/{x['stationary_points_34']} wp {x['window_pieces_33']}/{x['window_pieces_34']} "
                  f"conv {x['converged_33']}->{x['converged_34']} pl {x['phase_limited_33']}->{x['phase_limited_34']}")
    print("phase_limited flips (records):")
    pf = Counter()
    for x in recs:
        if x["phase_limited_33"] != x["phase_limited_34"]:
            pf[(x["kind"], x["record"].split(".", 1)[1] if x["kind"] == "analytic" else x["label"],
                x["phase_limited_33"], x["phase_limited_34"])] += 1
    for k, v in sorted(pf.items()):
        print(f"  {k}: {v}")
    print("analytic block records by (block, regions changed, abserr ratio band):")
    bc = Counter()
    for x in recs:
        if x["kind"] != "analytic":
            continue
        a, b = float.fromhex(x["abserr_33"]), float.fromhex(x["abserr_34"])
        ratio = b / a if a else float("inf")
        band = ("x<0.5" if ratio < 0.5 else "0.5<=x<1" if ratio < 1 else "1" if ratio == 1 else "1<x<=2" if ratio <= 2 else "x>2")
        bc[(x["record"].split(".", 1)[1], x["regions_33"] != x["regions_34"], band)] += 1
    for k, v in sorted(bc.items()):
        print(f"  {k}: {v}")
    additions_07b(rows, recs)


def additions_07b(rows, recs):
    """07b additions (new): aggregates for the stop-1 report."""
    import math
    T = lambda s: s == "True"
    print()
    print("== 07b additions")
    tm = [r for r in rows if not T(r["total_bit_identical"])]
    for col in ("abs_dtotal_over_abserr33", "abs_dtotal_over_abserr34", "s3_abs_dtotal_over_sum_abserr"):
        xs = sorted(float(r[col]) for r in tm)
        bands = Counter()
        for x in xs:
            bands["<1e-6" if x < 1e-6 else "<1e-4" if x < 1e-4 else "<1e-2" if x < 1e-2 else "<0.1" if x < 0.1 else "<1" if x < 1 else ">=1"] += 1
        med = xs[len(xs) // 2] if xs else float("nan")
        print(f"rows whose total moved ({len(xs)}): {col} median {med:.3e} max {xs[-1] if xs else float('nan'):.3e} bands {dict(sorted(bands.items()))}")
    reg = [(int(r["WKB_Levin_num_regions_33"]), int(r["WKB_Levin_num_regions_34"])) for r in rows
           if r["WKB_Levin_num_regions_33"] not in ("", "None")]
    up = sum(b > a for a, b in reg); dn = sum(b < a for a, b in reg); eq = sum(b == a for a, b in reg)
    print(f"moved rows with WKB_Levin regions: {len(reg)}; R34 more {up}, fewer {dn}, equal {eq}; "
          f"summed over moved rows {sum(a for a, b in reg)} -> {sum(b for a, b in reg)}")
    ratios = sorted(b / a for a, b in reg if a > 0 and b != a)
    if ratios:
        print(f"  per-row regions ratio where changed: min {ratios[0]:.3f} median {ratios[len(ratios)//2]:.3f} max {ratios[-1]:.3f}")
    dep = Counter((int(r["WKB_Levin_max_depth_33"]), int(r["WKB_Levin_max_depth_34"])) for r in rows
                  if r["WKB_Levin_max_depth_33"] not in ("", "None") and r["WKB_Levin_max_depth_33"] != r["WKB_Levin_max_depth_34"])
    print(f"  max-depth changes (R33 -> R34: rows): {dict(sorted(dep.items()))}")
    for st in ("33", "34"):
        print(f"  rows at depth 20, R{st}: " + "; ".join(
            str((r["k"], r["q"], r["r"], r["z_response"])) for r in rows if r[f"WKB_Levin_max_depth_{st}"] == "20"))
    # by k triple
    byk = {}
    for r in rows:
        kk = (r["k"], r["q"], r["r"])
        d = byk.setdefault(kk, [0, 0, 0, 0])
        d[0] += 1
        d[1] += not T(r["total_bit_identical"])
        if r["WKB_Levin_num_regions_33"] not in ("", "None"):
            d[2] += int(r["WKB_Levin_num_regions_33"]); d[3] += int(r["WKB_Levin_num_regions_34"])
    print("moved rows by (k, q, r): rows moved, total moved, WKB regions R33 -> R34")
    for kk, d in sorted(byk.items(), key=lambda t: tuple(float(x) for x in t[0])):
        print(f"  {kk}: {d[0]}, {d[1]}, {d[2]} -> {d[3]}")
    # analytic block regions
    an = [(int(x["regions_33"]), int(x["regions_34"])) for x in recs if x["kind"] == "analytic"]
    print(f"analytic block records differing: {len(an)}; regions summed {sum(a for a, b in an)} -> {sum(b for a, b in an)}")
    gr = [(int(x["regions_33"]), int(x["regions_34"])) for x in recs if x["kind"] == "group"]
    print(f"group records differing: {len(gr)}; regions summed {sum(a for a, b in gr)} -> {sum(b for a, b in gr)}")
    gv = [x for x in recs if x["kind"] == "group" and "value" in x["fields_differing"].split()]
    xs = sorted(float(x["abs_dvalue_over_abserr33"]) for x in gv)
    ys = sorted(float(x["abs_dvalue_over_abserr34"]) for x in gv)
    if xs:
        print(f"group records whose value moved: {len(gv)}; |dv|/e33 median {xs[len(xs)//2]:.3e} max {xs[-1]:.3e}; "
              f"|dv|/e34 median {ys[len(ys)//2]:.3e} max {ys[-1]:.3e}; |dv|/e33 > 1: {sum(x > 1 for x in xs)}; |dv|/e34 > 1: {sum(y > 1 for y in ys)}")
        for x in sorted(gv, key=lambda x: -max(float(x["abs_dvalue_over_abserr33"]), float(x["abs_dvalue_over_abserr34"])))[:10]:
            print(f"  top: {(x['k'], x['q'], x['r'], x['z_response'])} {x['record']} {x['label']} |dv|/e33 {float(x['abs_dvalue_over_abserr33']):.3e} "
                  f"|dv|/e34 {float(x['abs_dvalue_over_abserr34']):.3e} regions {x['regions_33']}->{x['regions_34']} conv {x['converged_33']}->{x['converged_34']}")
    both = [x for x in gv if float(x["abs_dvalue_over_abserr33"]) * float.fromhex(x["abserr_33"])
            > float.fromhex(x["abserr_33"]) + float.fromhex(x["abserr_34"])]
    print(f"group records whose |dv| exceeds abserr33 + abserr34 (record-level S3 form, float arithmetic): {len(both)}")
    for x in sorted(both, key=lambda x: -abs(float.fromhex(x["value_34"]) - float.fromhex(x["value_33"]))
                    / (float.fromhex(x["abserr_33"]) + float.fromhex(x["abserr_34"]))):
        d = abs(float.fromhex(x["value_34"]) - float.fromhex(x["value_33"]))
        print(f"  {(x['k'], x['q'], x['r'], x['z_response'])} {x['record']} {x['label']} |dv|/(e33+e34) "
              f"{d / (float.fromhex(x['abserr_33']) + float.fromhex(x['abserr_34'])):.3e} v33 {x['value_33']} v34 {x['value_34']} "
              f"e33 {x['abserr_33']} e34 {x['abserr_34']} regions {x['regions_33']}->{x['regions_34']} conv {x['converged_33']}->{x['converged_34']}")
    cd = [x for x in recs if x["converged_33"] != x["converged_34"]]
    print(f"Levin records whose converged changed: {len(cd)}")
    for x in cd:
        print(f"  {(x['k'], x['q'], x['r'], x['z_response'])} {x['kind']} {x['record']} {x['label']} conv {x['converged_33']}->{x['converged_34']} "
              f"v {x['value_33']} -> {x['value_34']} e {x['abserr_33']} -> {x['abserr_34']} regions {x['regions_33']}->{x['regions_34']} "
              f"pl {x['phase_limited_33']}->{x['phase_limited_34']} sp {x['stationary_points_33']}/{x['stationary_points_34']} wp {x['window_pieces_33']}/{x['window_pieces_34']}")
    ab = sorted(float.fromhex(x["abserr_34"]) / float.fromhex(x["abserr_33"]) for x in recs
                if x["kind"] == "group" and float.fromhex(x["abserr_33"]) > 0)
    if ab:
        print(f"group records differing: abserr34/abserr33 min {ab[0]:.3e} median {ab[len(ab)//2]:.3e} max {ab[-1]:.3e}; "
              f"<1 {sum(a < 1 for a in ab)}, =1 {sum(a == 1 for a in ab)}, >1 {sum(a > 1 for a in ab)}")


if __name__ == "__main__":
    main()
