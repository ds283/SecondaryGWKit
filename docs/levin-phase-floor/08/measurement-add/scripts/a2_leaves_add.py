"""levin-phase-floor prompt 08, Part A'' (section 9.2.4 item 4, A2 at leaf level): on Part A's B-M leaves, which value
each threshold T returns, against Q and K, by knot band. New in the addendum; columns fixed in
state/columns_tables_add.md before any variant ran.

Reads Part A's records only: out/bm/{b1,b2,carriers}/*.json and out/bm_ref48/{a,b}/*.json. The reference rule is the
laptop orchestrator's k_vs_q_leaves.py (docs/levin-phase-floor/08/measurement/orchestrator_check/k_own_error/, a
record): v4 settled, or the rule's ref48 not moving at 2,048; a ref48 reading of the second pass not moving at 2,048
replaces it. K is the leaf re-solved on its knot intervals (``knots.intervals.route.value``, Part A's production route,
the value VKDV returns); Q the quarters' sum; e' the census budget_err (Part A's D, deviation 14). Exact Fractions.
- K against Q: decided where |te_K| and |te_Q| differ by more than 2 eps_ref;
- T in (1 = VKDV, 5, 20, 60, inf = VKD): the leaf returns K if n_knots >= T else Q; that value against the other, and
  against VKDV's declaration e' + |K - Q|: bounded if decl >= |te| + eps, understates if decl < |te| - eps, else
  undecided (v4's item 6).
Writes out/tables/a2_leaves.md and .json; refuses to overwrite.
Usage: python -B a2_leaves_add.py
"""

import json
import sys
from collections import Counter, defaultdict
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov_add import PARTA, ROOT, header_dict  # noqa: E402

TS = [("VKDV (T=1)", 1), ("VKDH5", 5), ("VKDH20", 20), ("VKDH60", 60), ("VKD (Q)", None)]
BANDS = ["1", "2-4", "5-19", "20-59", "60+"]


def Fh(h):
    return F(float.fromhex(h))


def kb(n):
    return "0" if n == 0 else "1" if n == 1 else "2-4" if n < 5 else "5-19" if n < 20 else "20-59" if n < 60 else "60+"


def main():
    T = ROOT / "out" / "tables"
    out_md, out_js = T / "a2_leaves.md", T / "a2_leaves.json"
    for p in (out_md, out_js):
        if p.exists():
            raise SystemExit(f"{p} exists")
    r48 = {}
    for s in ("a", "b"):
        for p in sorted((PARTA / "out" / "bm_ref48" / s).glob("*.json")):
            x = json.loads(p.read_text())
            r48[x["id"]] = x
    excl = Counter()
    kq = defaultdict(Counter)  # (group, band) -> K closer / Q closer / undecided
    ret = defaultdict(Counter)  # (group, T name) -> returned closer / farther / same / undecided
    bound = defaultdict(Counter)  # (group, T name) -> bounded / understates / undecided
    worst = {}
    rows = []
    for sub in ("b1", "b2", "carriers"):
        grp = "carriers" if sub == "carriers" else "sample"
        for p in sorted((PARTA / "out" / "bm" / sub).glob("*.json")):
            d = json.loads(p.read_text())
            if d.get("error") or "ref" not in d:
                excl[(grp, "error or no reference")] += 1
                continue
            ref = d["ref"]
            R, eps = Fh(ref["ref"]), Fh(ref["eps_ref"])
            st = (ref["rule"] == "v4" and ref["v4"]["settled"]) or (
                ref["rule"] == "ref48" and not ref["ref48"].get("moving_at_2048"))
            x = r48.get(d["id"])
            if x and x.get("moving_at_2048") in (None, "None", False):
                R, eps, st = Fh(x["ref48"]), Fh(x["eps48"]), True
            if not st:
                excl[(grp, "reference not settled")] += 1
                continue
            kr = ((d.get("knots") or {}).get("intervals") or {}).get("route") or {}
            if kr.get("value") is None:
                excl[(grp, f"no K ({'unread' if d.get('n_knots') is None else str(d.get('n_knots')) + ' knots'})")] += 1
                continue
            n = d["n_knots"]
            e = Fh(d["census"]["budget_err"])
            Q, K = Fh(d["levels_N"]["Q"]), Fh(kr["value"])
            tq, tk = abs(Q - R), abs(K - R)
            decl = e + abs(K - Q)
            c = "K closer" if tk < tq - 2 * eps else "Q closer" if tk > tq + 2 * eps else "undecided"
            band = kb(n)
            kq[(grp, band)][c] += 1
            kq[(grp, "all")][c] += 1
            row = {"id": d["id"], "group": grp, "n_knots": n, "band": band, "te_K_over_e": float(tk / e) if e else None,
                   "te_Q_over_e": float(tq / e) if e else None, "K_vs_Q": c, "returns": {}}
            for name, t in TS:
                returns_K = t is not None and n >= t
                v_err, o_err = (tk, tq) if returns_K else (tq, tk)
                if K == Q:
                    rc = "same"
                elif v_err < o_err - 2 * eps:
                    rc = "closer"
                elif v_err > o_err + 2 * eps:
                    rc = "farther"
                else:
                    rc = "undecided"
                ret[(grp, name)][rc] += 1
                bc = "bounded" if decl >= v_err + eps else "understates" if decl < v_err - eps else "undecided"
                bound[(grp, name)][bc] += 1
                if bc != "undecided" and decl > 0:
                    w = float(v_err / decl)
                    if w > worst.get((grp, name), (0, None))[0]:
                        worst[(grp, name)] = (w, d["id"], n)
                row["returns"][name] = {"value": "K" if returns_K else "Q", "vs_other": rc, "decl": bc}
            rows.append(row)
    L = ["# levin-phase-floor 08 Part A″: table A2 at leaf level, on Part A's B-M leaves", "",
         "Leaves with a settled reference and a knot re-solve K (the reference rule of the orchestrator's "
         "`k_vs_q_leaves.py`). Decided where the two errors differ by more than 2 eps_ref; against VKDV's declaration "
         "e′ + |K − Q| by v4's item 6.", ""]
    L += ["## Excluded", ""] + [f"- {g}: {w}: {n}" for (g, w), n in sorted(excl.items())] + [""]
    for grp in ("sample", "carriers"):
        L += [f"## {grp}: K against Q, by knot band", "", "| knots | K closer | Q closer | undecided | "
              + " | ".join(nm for nm, _ in TS) + " |", "|---|---|---|---|" + "---|" * len(TS)]
        for b in BANDS + ["all"]:
            cnt = kq[(grp, b)]
            if b == "all":
                which = ["–"] * len(TS)
            else:
                lo = {"1": 1, "2-4": 2, "5-19": 5, "20-59": 20, "60+": 60}[b]
                which = ["K" if t is not None and lo >= t else "Q" for _, t in TS]
            L.append(f"| {b} | {cnt['K closer']} | {cnt['Q closer']} | {cnt['undecided']} | " + " | ".join(which) + " |")
        L += ["", f"### {grp}: the value each T returns, against the other value and against e′ + |K − Q|", "",
              "| code | same / closer / farther / undecided | bounded / understates / undecided | largest |te|/decl decided |",
              "|---|---|---|---|"]
        for name, _ in TS:
            r, bd = ret[(grp, name)], bound[(grp, name)]
            w = worst.get((grp, name))
            L.append(f"| {name} | {r['same']} / {r['closer']} / {r['farther']} / {r['undecided']} | "
                     f"{bd['bounded']} / {bd['understates']} / {bd['undecided']} | "
                     + (f"{w[0]:.3g} ({w[1]}, {w[2]} knots)" if w else "–") + " |")
        L.append("")
    hdr = header_dict(__file__)
    out_md.write_text("\n".join(L) + "\n")
    out_js.write_text(json.dumps({"header": hdr, "excluded": {f"{g}|{w}": n for (g, w), n in excl.items()},
                                  "K_vs_Q": {f"{g}|{b}": dict(v) for (g, b), v in kq.items()},
                                  "returned": {f"{g}|{n}": dict(v) for (g, n), v in ret.items()},
                                  "bound": {f"{g}|{n}": dict(v) for (g, n), v in bound.items()},
                                  "worst": {f"{g}|{n}": v for (g, n), v in worst.items()}, "leaves": rows}, indent=0))
    print("\n".join(L))


if __name__ == "__main__":
    main()
