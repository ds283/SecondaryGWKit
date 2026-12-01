"""levin-phase-floor prompt 08 Part A: the accounting the orchestrator asked for at the stop (its messages of 2026-11-30),
beside tables 2 and 3. New in 08 Part A. Reads only out/bm_leaves.json, the leaf records and state/bm_spec_*.json.

1. **Per stratum, by batch:** drawn; not reproduced; error (with where it failed); unsettled (v4 not settled and ref48
   moving, or no reference); settled but undecided (Q against e'); scored (bounded / understates); and, for the
   undecided, how many have eps over e' above 10 and above 1e3 (the reference's noise, not the leaf's error, decides).
2. **The leaves that failed after reproducing:** id, stratum, knots, V/pi, the step and the frame that failed.
3. **The smallest detection ratio of each qualified signal,** with its leaf (id, knots, V/pi, |te_Q|/e', the signal).
4. **Each variant's refusals on the sample, at leaf level:** VKR = SKS (the knot-interval routed re-solve, any knot),
   VKR5 = SKS on leaves with 5 or more knots, VCKR = SCK, VN2R = SN48; per variant the scored leaves it refuses, split
   by verdict, every refused **bounded** leaf listed (the false refusals); VKD / VKDV refuse nothing: the factor by
   which D + |K - Q| exceeds D on the bounded leaves (median, 90th percentile, max).
Writes out/tables/t2b_accounting.md and .json. Usage: python -B tables_extra_08.py
"""

import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov08 import ROOT, header_dict  # noqa: E402

MAP = {"VKR": ("SKS", 1), "VKR5": ("SKS", 5), "VCKR": ("SCK", 1), "VN2R": ("SN48", 0)}


def batch_of(r):
    st = str(r["stratum"])
    if st.startswith("carrier"):
        return "carriers"
    pos = int(r["id"].rsplit("#", 1)[1])
    return "b1" if pos < 48 else "b2"


def sig(r, name):
    e = r["e_prime"]
    if name == "SKS":
        k = r.get("knots", {}).get("intervals|route")
        return None if not k or "error" in k else k["diff_Q"] / e
    if name == "SCK":
        k = r.get("knots", {}).get("cc93_composite")
        return None if not k else k["diff_Q"] / e
    if name == "SN48":
        o = r.get("orders", {}).get("48")
        return None if not o or "error" in o else o["dQ"] / e


def main():
    out_md, out_json = ROOT / "out" / "tables" / "t2b_accounting.md", ROOT / "out" / "tables" / "t2b_accounting.json"
    for p in (out_md, out_json):
        if p.exists():
            raise SystemExit(f"{p} exists")
    rows_p = ROOT / "out" / "bm_leaves.json"
    rows = json.loads(rows_p.read_text())["rows"]
    acc = defaultdict(Counter)
    fails = []
    for r in rows:
        k = (str(r["stratum"]), batch_of(r))
        acc[k]["drawn"] += 1
        if r.get("reproduces") is False and not str(r["stratum"]).startswith("carrier07c"):
            acc[k]["not_reproduced"] += 1
        elif r.get("error"):
            acc[k]["error"] += 1
        elif not r.get("settled"):
            acc[k]["unsettled"] += 1
        elif not r.get("scored"):
            acc[k]["undecided"] += 1
            q = r.get("eps_over_e") or 0
            acc[k]["undecided_eps_over_e_gt_10"] += q > 10
            acc[k]["undecided_eps_over_e_gt_1e3"] += q > 1e3
        else:
            acc[k]["scored"] += 1
            acc[k][r["verdict_Q"]] += 1
    for d in sorted((ROOT / "out" / "bm").glob("*")):
        for p in sorted(d.glob("*.json")):
            doc = json.loads(p.read_text())
            if doc.get("error") and doc.get("reproduces"):
                tb = doc.get("traceback", "")
                frames = [l.strip() for l in tb.split("\n") if l.strip().startswith("File")]
                fails.append({"id": doc["id"], "stratum": doc.get("stratum"), "knots": doc["census"].get("knots_all"),
                              "V_over_pi": float.fromhex(doc["census"]["V"]) / 3.141592653589793,
                              "error": doc["error"], "frames": frames[-4:]})
    sc = [r for r in rows if r.get("scored")]
    mins = {}
    for name in ("SKS", "SCK", "SN48"):
        U = [(sig(r, name), r) for r in sc if r["verdict_Q"] == "understates" and sig(r, name) is not None]
        if U:
            s, r = min(U, key=lambda x: x[0])
            mins[name] = {"ratio": s, "id": r["id"], "knots": r.get("n_knots"), "V_over_pi": r["V_over_pi"],
                          "teQ_over_e": r["teQ_over_e"], "eps_over_e": r["eps_over_e"], "rule": r["rule"]}
    var = {}
    for v, (name, kmin) in MAP.items():
        ref = [r for r in sc if sig(r, name) is not None and sig(r, name) > 1 and (r.get("n_knots") or 0) >= kmin]
        var[v] = {"signal": name, "min_knots": kmin,
                  "refused_understating": sum(1 for r in ref if r["verdict_Q"] == "understates"),
                  "refused_bounded": [{"id": r["id"], "ratio": sig(r, name), "teQ_over_e": r["teQ_over_e"],
                                       "knots": r.get("n_knots"), "V_over_pi": r["V_over_pi"]}
                                      for r in ref if r["verdict_Q"] == "bounded"],
                  "understating": sum(1 for r in sc if r["verdict_Q"] == "understates"),
                  "bounded": sum(1 for r in sc if r["verdict_Q"] == "bounded")}
    grow = sorted(1 + sig(r, "SKS") for r in sc if r["verdict_Q"] == "bounded" and sig(r, "SKS") is not None)
    var["VKD/VKDV"] = {"bounded_with_K": len(grow), "D_growth_median": statistics.median(grow) if grow else None,
                       "D_growth_p90": grow[int(0.9 * (len(grow) - 1))] if grow else None,
                       "D_growth_max": grow[-1] if grow else None}
    doc = {"header": header_dict(__file__, inputs=[rows_p]),
           "accounting": {"|".join(k): dict(v) for k, v in sorted(acc.items())}, "failed_after_reproducing": fails,
           "min_detection": mins, "variants_leaf_level": var}
    out_json.write_text(json.dumps(doc, indent=1))
    cols = ["drawn", "not_reproduced", "error", "unsettled", "undecided", "undecided_eps_over_e_gt_10",
            "undecided_eps_over_e_gt_1e3", "scored", "bounded", "understates"]
    L = ["# levin-phase-floor 08 Part A: the strata's accounting, the failures, the signals' margins, the variants' "
         "false refusals", "", "### 1. Per stratum and batch", "",
         "| stratum | batch | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for (st, b), v in sorted(acc.items()):
        L.append(f"| {st} | {b} | " + " | ".join(str(v.get(c, 0)) for c in cols) + " |")
    L += ["", "### 2. Leaves that failed after reproducing 07d's census", ""]
    for f in fails:
        L.append(f"- {f['id']} (knots {f['knots']}, V/pi {f['V_over_pi']:.0f}): {f['error']}; frames: "
                 + " <- ".join(x.split('"')[1].split("/")[-1] + ":" + x.split("line ")[1].split(",")[0]
                               for x in reversed(f["frames"])))
    L += ["", "### 3. The smallest detection ratio of each signal", ""]
    for n, m in mins.items():
        L.append(f"- {n}: {m['ratio']:.4f} on {m['id']} (knots {m['knots']}, V/pi {m['V_over_pi']:.0f}, |te_Q|/e' "
                 f"{m['teQ_over_e']:.3f}, eps/e' {m['eps_over_e']:.3g}, reference {m['rule']})")
    L += ["", "### 4. Each variant's refusals on the scored sample (leaf level)", ""]
    for v, d in var.items():
        if v == "VKD/VKDV":
            L.append(f"- VKD / VKDV refuse nothing; on {d['bounded_with_K']} bounded leaves with K formed, "
                     f"(D + |K - Q|)/D: median {d['D_growth_median']:.4g}, 90th percentile {d['D_growth_p90']:.4g}, "
                     f"max {d['D_growth_max']:.4g}")
            continue
        L.append(f"- {v} ({d['signal']}, knots >= {d['min_knots']}): refuses {d['refused_understating']}/"
                 f"{d['understating']} understating and {len(d['refused_bounded'])}/{d['bounded']} bounded leaves")
        for x in d["refused_bounded"]:
            L.append(f"  - {x['id']}: signal/D {x['ratio']:.3g}, |te_Q|/e' {x['teQ_over_e']:.3g}, knots {x['knots']}, "
                     f"V/pi {x['V_over_pi']:.0f}")
    out_md.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
