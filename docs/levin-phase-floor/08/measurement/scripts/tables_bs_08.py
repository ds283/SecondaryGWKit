"""levin-phase-floor prompt 08 Part A (section 2.4, B-S; section 2.6 table 3): the candidate signals scored on the B-M
leaves. New in 08 Part A. Columns as state/columns_tables.md.

Input: out/bm_leaves.json (tables_bm_08.py: every leaf's derived numbers on its final reference). Scored leaves only;
understating / bounded is the verdict of Q against e' (v4's item 6).

The signals (a leaf is **refused** when the signal exceeds the threshold; D = e' = the census's budget_err):
- SK<K>   knots: refuse when the reader's knots inside >= K, K in KS (the tables choose K);
- SN32    order: |Q(N + 8) - Q| > D (the quarters re-solved at N + 8: 4 solves);
- SN48    order: |Q(2N) - Q| > D (4 solves at 2N);
- SX185   another method: |CC_185 - Q| > D (185 evaluations);
- SKS     knots: |K - Q| > D, K the sum of the leaf's solves on its knot intervals, routed as production routes them
          (k + 1 solves; not formed on a leaf with no knots read);
- SCK     knots, another method: |CC_93 composite on the knot intervals - Q| > D ((k + 1) x 93 evaluations).
The value choices (SV), on the same leaves, the declaration unchanged: returning V_P, CC_93 or K in place of Q; for
each, the understating leaves the choice makes bounded and the bounded ones it makes understate.

A signal **qualifies** if it refuses every understating leaf of the sample and of the carriers with margin MARGIN
(its ratio signal / threshold >= MARGIN on each). Reported per stratum, on the carriers, and pooled.
Writes out/tables/t3_bs.{md,json}. Usage: python -B tables_bs_08.py
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov08 import ROOT, header_dict  # noqa: E402

KS = (1, 5, 10, 20, 40, 60, 80)
MARGIN = 1.0


def signal(r, name):
    """signal / threshold (None where the signal cannot be formed)."""
    e = r["e_prime"]
    if name.startswith("SK") and name[2:].isdigit():
        k = r.get("n_knots")
        return None if k is None else k / int(name[2:])
    if name in ("SN32", "SN48"):
        o = r.get("orders", {}).get(name[2:])
        return None if not o or "error" in o else o["dQ"] / e
    if name == "SX185":
        c = r.get("cc", {}).get("cc185")
        return None if not c else c["diff_Q"] / e
    if name == "SKS":
        k = r.get("knots", {}).get("intervals|route")
        return None if not k or "error" in k else k["diff_Q"] / e
    if name == "SCK":
        k = r.get("knots", {}).get("cc93_composite")
        return None if not k else k["diff_Q"] / e
    raise KeyError(name)


SIGNALS = [f"SK{k}" for k in KS] + ["SN32", "SN48", "SX185", "SKS", "SCK"]
COST = {"SN32": "4 solves at N + 8", "SN48": "4 solves at 2N", "SX185": "185 integrand evaluations",
        "SKS": "k + 1 solves (k knots inside)", "SCK": "(k + 1) x 93 integrand evaluations"}


def refused(r, name):
    s = signal(r, name)
    if s is None:
        return None
    return s >= 1.0 if name.startswith("SK") else s > 1.0


def group_of(r):
    st = str(r["stratum"])
    return "carriers" if st.startswith("carrier") else st


def main():
    out_md, out_json = ROOT / "out" / "tables" / "t3_bs.md", ROOT / "out" / "tables" / "t3_bs.json"
    for p in (out_md, out_json):
        if p.exists():
            raise SystemExit(f"{p} exists")
    rows_p = ROOT / "out" / "bm_leaves.json"
    rows = [r for r in json.loads(rows_p.read_text())["rows"] if r.get("scored")]
    groups = defaultdict(list)
    for r in rows:
        groups[group_of(r)].append(r)
    groups["all"] = rows
    T = {}
    for name in SIGNALS:
        t = {}
        for g, rs in sorted(groups.items()):
            U = [r for r in rs if r["verdict_Q"] == "understates"]
            B = [r for r in rs if r["verdict_Q"] == "bounded"]
            det = [r for r in U if refused(r, name)]
            miss = [r for r in U if not refused(r, name)]
            t[g] = {"understates": len(U), "detected": len(det),
                    "not_formed_on_understating": sum(1 for r in U if refused(r, name) is None),
                    "bounded": len(B), "false_refusals": sum(1 for r in B if refused(r, name)),
                    "not_formed_on_bounded": sum(1 for r in B if refused(r, name) is None),
                    "min_ratio_detected": min((signal(r, name) for r in det), default=None),
                    "max_ratio_missed": max((signal(r, name) or 0 for r in miss), default=None),
                    "missed": [r["id"] for r in miss]}
        allU = t["all"]
        t["qualified"] = allU["detected"] == allU["understates"] and (
            allU["min_ratio_detected"] is None or allU["min_ratio_detected"] >= MARGIN)
        T[name] = t
    # value choices
    V = {}
    for nm in ("V_P", "CC93", "K"):
        made_bounded, made_under, n = 0, 0, 0
        for r in rows:
            e, eps = r["e_prime"], r["eps"]
            if nm == "V_P":
                te = r["te"]["V_P"]
            elif nm == "CC93":
                te = r.get("cc", {}).get("cc93", {}).get("te")
            else:
                te = r.get("knots", {}).get("intervals|route", {}).get("te")
            if te is None:
                continue
            n += 1
            v = "bounded" if e >= abs(te) + eps else ("understates" if e < abs(te) - eps else "undecided")
            if r["verdict_Q"] == "understates" and v == "bounded":
                made_bounded += 1
            if r["verdict_Q"] == "bounded" and v == "understates":
                made_under += 1
        V[nm] = {"leaves": n, "understating_made_bounded": made_bounded, "bounded_made_understating": made_under}
    doc = {"header": header_dict(__file__, inputs=[rows_p]), "margin": MARGIN, "signals": T, "value_choices": V,
           "cost": COST}
    out_json.write_text(json.dumps(doc, indent=1))
    L = ["# levin-phase-floor 08 Part A: table 3 (B-S), the candidate signals on the scored B-M leaves", "",
         f"Scored leaves {len(rows)}; understating {T['SKS']['all']['understates']}; bounded {T['SKS']['all']['bounded']}."
         f" Qualified = refuses every understating leaf with signal/threshold >= {MARGIN}.", "",
         "| signal | adds | detected (all) | false refusals (all) | carriers detected | min ratio detected | "
         "max ratio missed | not formed (U / B) | qualified | missed |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, t in T.items():
        a, c = t["all"], t.get("carriers", {})
        L.append(f"| {name} | {COST.get(name, 'none (knots supplied)')} | {a['detected']}/{a['understates']} | "
                 f"{a['false_refusals']}/{a['bounded']} | {c.get('detected', 0)}/{c.get('understates', 0)} | "
                 f"{a['min_ratio_detected'] and round(a['min_ratio_detected'], 3)} | "
                 f"{a['max_ratio_missed'] and round(a['max_ratio_missed'], 3)} | {a['not_formed_on_understating']} / "
                 f"{a['not_formed_on_bounded']} | {'yes' if t['qualified'] else 'no'} | {', '.join(a['missed'][:6])} |")
    L += ["", "### Per stratum: detected / understating, false refusals / bounded", "",
          "| stratum | " + " | ".join(SIGNALS) + " |", "|---|" + "---|" * len(SIGNALS)]
    for g in sorted(groups):
        if g == "all":
            continue
        L.append(f"| {g} | " + " | ".join(f"{T[s][g]['detected']}/{T[s][g]['understates']}, "
                                         f"{T[s][g]['false_refusals']}/{T[s][g]['bounded']}" for s in SIGNALS) + " |")
    L += ["", "### Value choices (declaration unchanged)", ""]
    for nm, v in V.items():
        L.append(f"- return {nm}: {v['leaves']} leaves; understating made bounded {v['understating_made_bounded']}; "
                 f"bounded made understating {v['bounded_made_understating']}")
    out_md.write_text("\n".join(L) + "\n")
    print("\n".join(L[:20]))


if __name__ == "__main__":
    main()
