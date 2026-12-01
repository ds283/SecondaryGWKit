"""levin-phase-floor prompt 08 Part A (section 2.3, B-M; section 2.6 table 2): the mechanism, from leaf_bm_08.py's
records. New in 08 Part A. Columns as state/columns_tables.md fixed them.

Per leaf record (out/bm/<batch>/<id>.json): the reference (diag5's one_leaf: v4, else ref48), the levels at N and at
N - 8, N + 8, 2N, the knot sums, CC_93, CC_185 and composite CC_93. Every error te = value - ref is an exact Fraction.
- settled: v4 settled, or ref48 not moving at 2,048;
- verdict of Q against its e' (the census's budget_err): v4's item 6; scored = settled and decided;
- the shared part s: the one of te_P, te_H, te_Q smallest in magnitude, signed;
- "closer": v4's item 6 (decided only beyond 2 eps).
v2 (before the second pass was read): ``--ref48 DIR`` (repeatable) gives ref48_bm_08.py's second-pass records; where a
leaf has one not moving at 2,048 it is the leaf's final reference (rule "ref48b"; state/rule_ref48_and_topup_08.md), and
the v4 verdict is kept beside it (``verdict_Q_v4``).
Writes out/tables/t2_bm.{md,json} and out/bm_leaves.json (one row per leaf: every derived number, for table 3).
Usage: python -B tables_bm_08.py BM_DIR [BM_DIR ...] [--ref48 DIR ...]
"""

import json
import statistics
import sys
from collections import Counter, defaultdict
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov08 import ROOT, header_dict  # noqa: E402

fx = float.fromhex


def Fh(h):
    return None if h is None else F(fx(h))


def verdict(D, te, eps):
    if D >= abs(te) + eps:
        return "bounded"
    if D < abs(te) - eps:
        return "understates"
    return "undecided"


def closer(ta, tb, eps):
    """'a', 'b' or 'undecided' (v4's item 6)."""
    d = abs(ta) - abs(tb)
    if abs(d) > 2 * eps:
        return "a" if d < 0 else "b"
    return "undecided"


def derive(doc, r48=None):
    out = {"id": doc["id"], "stratum": doc.get("stratum"), "reproduces": doc.get("reproduces"),
           "error": doc.get("error")}
    cen = doc["census"]
    out["n_knots"] = doc.get("n_knots")
    out["census_knots"] = cen.get("knots_all")
    out["V_over_pi"] = float(fx(cen["V"])) / 3.141592653589793
    out["depth"] = cen.get("depth")
    if doc.get("error") or "ref" not in doc:
        return out
    ref = doc["ref"]
    R = Fh(ref["ref"])
    eps = Fh(ref["eps_ref"])
    settled = (ref["rule"] == "v4" and ref["v4"]["settled"]) or (
        ref["rule"] == "ref48" and not ref["ref48"].get("moving_at_2048"))
    D = F(fx(cen["budget_err"]))
    out["verdict_Q_v4"] = verdict(D, Fh(doc["levels_N"]["Q"]) - R, eps) if settled else None
    rule = ref["rule"]
    if r48 is not None:
        out["ref48b"] = {"moving": r48.get("moving_at_2048"), "reason": r48.get("reason")}
        if not r48.get("moving_at_2048"):
            R, eps, settled, rule = Fh(r48["ref48"]), Fh(r48["eps48"]), True, "ref48b"
    out.update(rule=rule, settled=bool(settled), eps=float(eps))
    out["e_prime"] = float(D)
    lev = doc["levels_N"]
    te = {k: Fh(lev[k]) - R for k in ("V_P", "halves", "Q")}
    d1, d2 = Fh(lev["delta1"]), Fh(lev["delta2"])
    out["te"] = {k: float(v) for k, v in te.items()}
    out["delta1"], out["delta2"] = float(d1), float(d2)
    out["verdict_Q"] = verdict(D, te["Q"], eps)
    out["verdict_VP"] = verdict(D, te["V_P"], eps)
    out["scored"] = bool(settled) and out["verdict_Q"] != "undecided"
    s_key = min(te, key=lambda k: abs(te[k]))
    s = te[s_key]
    out["shared"] = float(s)
    out["shared_level"] = s_key
    out["shared_over_d1"] = float(abs(s) / d1) if d1 else None
    out["shared_over_d2"] = float(abs(s) / d2) if d2 else None
    out["one_sign"] = all(v > 0 for v in te.values()) or all(v < 0 for v in te.values())
    out["teQ_over_e"] = float(abs(te["Q"]) / D) if D else None
    out["eps_over_e"] = float(eps / D) if D else None
    # order
    out["orders"] = {}
    for Np, lv in doc.get("orders", {}).items():
        if "error" in lv:
            out["orders"][Np] = {"error": lv["error"]}
            continue
        teN = {k: Fh(lv[k]) - R for k in ("V_P", "halves", "Q")}
        sN = teN[min(teN, key=lambda k: abs(teN[k]))]
        out["orders"][Np] = {"te": {k: float(v) for k, v in teN.items()}, "shared": float(sN),
                             "shared_ratio": float(abs(sN) / abs(s)) if s else None,
                             "shared_moves": bool(abs(sN - s) > abs(s) / 2),
                             "teQ_over_e": float(abs(teN["Q"]) / D) if D else None,
                             "dQ": float(abs(Fh(lv["Q"]) - Fh(lev["Q"]))),
                             "dVP": float(abs(Fh(lv["V_P"]) - Fh(lev["V_P"]))),
                             "routes": lv.get("routes")}
    # knots
    out["knots"] = {}
    for nm, v in (doc.get("knots") or {}).items():
        if nm == "cc93_composite":
            t = Fh(v) - R
            out["knots"][nm] = {"te": float(t), "over_e": float(abs(t) / D) if D else None,
                                "closer_than_Q": closer(t, te["Q"], eps), "diff_Q": float(abs(Fh(v) - Fh(lev["Q"])))}
            continue
        for mode in ("levin", "route"):
            ps = v[mode]
            if ps.get("value") is None:
                out["knots"][f"{nm}|{mode}"] = {"error": ps.get("error")}
                continue
            t = Fh(ps["value"]) - R
            out["knots"][f"{nm}|{mode}"] = {"te": float(t), "over_e": float(abs(t) / D) if D else None,
                                            "closer_than_Q": closer(t, te["Q"], eps),
                                            "diff_Q": float(abs(Fh(ps["value"]) - Fh(lev["Q"]))),
                                            "diff_VP": float(abs(Fh(ps["value"]) - Fh(lev["V_P"]))),
                                            "n_pieces": ps["n_pieces"], "routes": ps["routes"]}
    # another method
    out["cc"] = {}
    for nm in ("cc93", "cc185"):
        if doc.get(nm) is None:
            continue
        t = Fh(doc[nm]) - R
        out["cc"][nm] = {"te": float(t), "over_e": float(abs(t) / D) if D else None,
                         "closer_than_Q": closer(t, te["Q"], eps), "diff_Q": float(abs(Fh(doc[nm]) - Fh(lev["Q"])))}
    # the value closest among V_P, Q, CC_93
    if "cc93" in out["cc"]:
        tc = Fh(doc["cc93"]) - R
        cand = {"V_P": te["V_P"], "Q": te["Q"], "CC93": tc}
        best = min(cand, key=lambda k: abs(cand[k]))
        decided = all(abs(abs(cand[k]) - abs(cand[best])) > 2 * eps for k in cand if k != best)
        out["closest"] = best if decided else "undecided"
        out["closest_VP_vs_Q"] = {"a": "V_P", "b": "Q", "undecided": "undecided"}[closer(te["V_P"], te["Q"], eps)]
    out["n_solves"] = doc.get("n_solves")
    out["wall_s"] = doc.get("wall_s")
    out["ref_wall_s"] = ref.get("wall_s")
    return out


def med(xs):
    xs = [x for x in xs if x is not None]
    return None if not xs else statistics.median(xs)


def fmt(x):
    return "–" if x is None else (f"{x:.3g}" if isinstance(x, float) else str(x))


def main():
    args = sys.argv[1:]
    dirs, r48dirs = [], []
    while args:
        a = args.pop(0)
        if a == "--ref48":
            r48dirs.append(Path(args.pop(0)))
        else:
            dirs.append(Path(a))
    r48 = {}
    for d in r48dirs:
        for p in sorted(d.glob("*.json")):
            x = json.loads(p.read_text())
            r48[x["id"]] = x
    out_md, out_json = ROOT / "out" / "tables" / "t2_bm.md", ROOT / "out" / "tables" / "t2_bm.json"
    out_rows = ROOT / "out" / "bm_leaves.json"
    for p in (out_md, out_json, out_rows):
        if p.exists():
            raise SystemExit(f"{p} exists")
    rows = []
    for d in dirs:
        for p in sorted(d.glob("*.json")):
            doc = json.loads(p.read_text())
            rows.append(derive(doc, r48.get(doc["id"])))
    by = defaultdict(list)
    for r in rows:
        by[r["stratum"]].append(r)
    T = {}
    for st, rs in sorted(by.items(), key=lambda kv: str(kv[0])):
        sc = [r for r in rs if r.get("scored")]
        t = {"drawn": len(rs), "reproduced": sum(1 for r in rs if r.get("reproduces")),
             "settled": sum(1 for r in rs if r.get("settled")), "scored": len(sc),
             "bounded": sum(1 for r in sc if r["verdict_Q"] == "bounded"),
             "understates": sum(1 for r in sc if r["verdict_Q"] == "understates"),
             "teQ_over_e_med": med([r["teQ_over_e"] for r in sc]),
             "teQ_over_e_max": max([r["teQ_over_e"] for r in sc], default=None),
             "teP_over_e_med": med([abs(r["te"]["V_P"]) / r["e_prime"] for r in sc if r["e_prime"]]),
             "teH_over_e_med": med([abs(r["te"]["halves"]) / r["e_prime"] for r in sc if r["e_prime"]]),
             "shared_over_d1_med": med([r["shared_over_d1"] for r in sc]),
             "shared_over_d1_max": max([r["shared_over_d1"] or 0 for r in sc], default=None),
             "shared_over_d2_med": med([r["shared_over_d2"] for r in sc]),
             "one_sign_share": (sum(1 for r in sc if r["one_sign"]) / len(sc)) if sc else None}
        for Np in sorted({k for r in sc for k in r.get("orders", {})}, key=int):
            ok = [r["orders"][Np] for r in sc if Np in r.get("orders", {}) and "error" not in r["orders"][Np]]
            t[f"order_{Np}"] = {"n": len(ok), "shared_ratio_med": med([o["shared_ratio"] for o in ok]),
                                "shared_moves_share": (sum(1 for o in ok if o["shared_moves"]) / len(ok)) if ok else None,
                                "teQ_over_e_med": med([o["teQ_over_e"] for o in ok])}
        for nm in sorted({k for r in sc for k in r.get("knots", {})}):
            ok = [r["knots"][nm] for r in sc if nm in r.get("knots", {}) and "error" not in r["knots"][nm]]
            t[f"knots_{nm}"] = {"n": len(ok), "over_e_med": med([o["over_e"] for o in ok]),
                                "closer_than_Q": dict(Counter(o["closer_than_Q"] for o in ok))}
        for nm in ("cc93", "cc185"):
            ok = [r["cc"][nm] for r in sc if nm in r.get("cc", {})]
            t[nm] = {"n": len(ok), "over_e_med": med([o["over_e"] for o in ok]),
                     "closer_than_Q": dict(Counter(o["closer_than_Q"] for o in ok))}
        t["closest"] = dict(Counter(r.get("closest") for r in sc))
        t["closest_VP_vs_Q"] = dict(Counter(r.get("closest_VP_vs_Q") for r in sc))
        T[str(st)] = t
    out_rows.write_text(json.dumps({"header": header_dict(__file__), "rows": rows}))
    out_json.write_text(json.dumps({"header": header_dict(__file__, inputs=[out_rows]), "strata": T}, indent=1))
    L = ["# levin-phase-floor 08 Part A: table 2 (B-M), the mechanism on the leaf sample", "",
         "| stratum | drawn | repro | settled | scored | bounded | understates | med/max te_Q/e' | med te_P/e' | "
         "med te_H/e' | med s/d1 | max s/d1 | one sign |", "|---|" + "---|" * 12]
    for st, t in T.items():
        L.append(f"| {st} | {t['drawn']} | {t['reproduced']} | {t['settled']} | {t['scored']} | {t['bounded']} | "
                 f"{t['understates']} | {fmt(t['teQ_over_e_med'])} / {fmt(t['teQ_over_e_max'])} | "
                 f"{fmt(t['teP_over_e_med'])} | {fmt(t['teH_over_e_med'])} | {fmt(t['shared_over_d1_med'])} | "
                 f"{fmt(t['shared_over_d1_max'])} | {fmt(t['one_sign_share'])} |")
    L += ["", "### Order, knots, another method, value closest (scored leaves; medians of |te|/e')", ""]
    for st, t in T.items():
        parts = [f"**{st}**"]
        for k, v in t.items():
            if k.startswith("order_"):
                parts.append(f"N'={k[6:]}: s ratio {fmt(v['shared_ratio_med'])}, moves {fmt(v['shared_moves_share'])},"
                             f" te_Q/e' {fmt(v['teQ_over_e_med'])}")
            elif k.startswith("knots_") or k in ("cc93", "cc185"):
                parts.append(f"{k}: {fmt(v['over_e_med'])} closer-than-Q {v['closer_than_Q']}")
        parts.append(f"closest {t['closest']}; V_P vs Q {t['closest_VP_vs_Q']}")
        L.append("- " + "; ".join(parts))
    out_md.write_text("\n".join(L) + "\n")
    print("\n".join(L[:60]))


if __name__ == "__main__":
    main()
