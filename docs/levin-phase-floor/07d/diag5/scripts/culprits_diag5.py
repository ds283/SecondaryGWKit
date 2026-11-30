"""levin-phase-floor 07d diag5 (new in diag5): the leaf that carries each call's error, dissected.

For each of the six calls, the culprit is the returned leaf of the dishonest code (07d for the five, 07c for the control)
with the largest |te| among the leaves whose reference decides it, eps_ref < |te|/10 (out/leaves_diag5.json; v2). For it: its own solve V_P, its halves V_L, V_R and its quarters (the
spans (a+b)/2 etc., found among the replays' solve records of **both** codes, by hex span), each with V/pi, its route
(Levin or CC) and its error against a truth formed from the **other** code's returned leaves inside that span: the exact
sum of their leaf references (out/refs/<code>/; refs are v4 or ref48) with the summed eps_ref. (Each span is a dyadic
piece of the root, so the other code's finer leaves tile it exactly; a span they do not tile is reported "not tiled".)
Then delta1, delta2 and r as the dishonest code's region recorded them, and the trajectory record (out/trajectory/) of
when each code popped the span from the budget's heap: pop index, error, trusted, checked, the running sum of e'_i and
the request at that pop. Exact Fractions throughout; floats only for display.
Writes out/culprits_diag5.json and out/culprits_diag5.md; refuses to overwrite.
Usage: python -I -B culprits_diag5.py
"""

import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

D5 = Path(__file__).resolve().parent.parent
OUT = D5 / "out"
fx = float.fromhex
CALLS = [("h-1e-8-0-33853", 4, "07d"), ("h-1e-8-0-12591", 5, "07d"), ("h-1e-8-3-37337", 1, "07d"),
         ("h-1e-7-0-12977", 3, "07d"), ("h-1e-8-0-33699", 4, "07d"), ("h-1e-8-3-13905", 2, "07c")]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    for p in (OUT / "culprits_diag5.json", OUT / "culprits_diag5.md"):
        if p.exists():
            raise SystemExit(f"{p} exists")
    leaves = json.loads((OUT / "leaves_diag5.json").read_text())["leaves"]
    inputs = {str(OUT / "leaves_diag5.json"): sha(OUT / "leaves_diag5.json")}
    res = []
    md = ["# levin-phase-floor 07d diag5: the leaf that carries each call's error", "",
          "truth of a span = Σ refs of the other code's leaves tiling it (exact); err = solve value − truth. "
          "Spans: P the leaf, L/R its halves, LL..RR its quarters.", ""]
    for unit, idx, bad in CALLS:
        sid = f"{unit}|g{idx}"
        good = "07c" if bad == "07d" else "07d"
        rows = leaves[f"{sid}|{bad}"]
        # v2: among the leaves whose reference decides their error (eps_ref below a tenth of |te|); v1 took the largest
        # |te| over every leaf and picked high-V Levin leaves whose v4 reference is noise (eps_ref above |te|)
        cul = max((r for r in rows if "te" in r and r["eps_ref"] < abs(r["te"]) / 10), key=lambda r: abs(r["te"]))
        rp = {c: json.loads((OUT / "replays" / c / f"{unit}_g{idx}.json").read_text()) for c in ("07d", "07c")}
        tr = {c: json.loads((OUT / "trajectory" / c / f"{unit}_g{idx}.json").read_text()) for c in ("07d", "07c")}
        for c in ("07d", "07c"):
            for k in ("replays", "trajectory"):
                p = OUT / k / c / f"{unit}_g{idx}.json"
                inputs[str(p)] = sha(p)
        other = []
        for k, L in enumerate(rp[good]["leaves"]):
            rf = OUT / "refs" / good / f"{unit}_g{idx}_L{k:03d}.json"
            R = json.loads(rf.read_text())
            other.append((fx(L["start"]), fx(L["end"]), Fraction(fx(R["ref"])), Fraction(fx(R["eps_ref"]))))
        A, B = fx(cul["start"]), fx(cul["end"])
        m = (B + A) / 2.0
        ml, mr = (m + A) / 2.0, (B + m) / 2.0
        spans = {"P": (A, B), "L": (A, m), "R": (m, B), "LL": (A, ml), "LR": (ml, m), "RL": (m, mr), "RR": (mr, B)}
        Lbad = rp[bad]["leaves"][cul["k"]]
        sub = {}
        for nm, (a, b) in spans.items():
            ins = [o for o in other if o[0] >= a and o[1] <= b]
            tiled = bool(ins) and ins[0][0] == a and ins[-1][1] == b and all(ins[i][1] == ins[i + 1][0] for i in range(len(ins) - 1))
            truth = sum((o[2] for o in ins), Fraction(0)) if tiled else None
            eps = sum((o[3] for o in ins), Fraction(0)) if tiled else None
            e = {"a": a.hex(), "b": b.hex(), "tiled_by_other": tiled, "n_other": len(ins),
                 "eps_truth": None if eps is None else float(eps)}
            for c in ("07d", "07c"):
                ss = [s for s in rp[c]["solves"] if s.get("a") == a.hex() and s.get("b") == b.hex()]
                if not ss:
                    e[c] = None
                    continue
                s = ss[-1]
                e[c] = {"V_over_pi": fx(s["phase_span"]) / math.pi, "route": "CC" if s["is_direct"] else "Levin",
                        "value": s["value"], "n_solves_same_span": len(ss),
                        "err": None if truth is None else float(Fraction(fx(s["value"])) - truth)}
            e["same_value_both_codes"] = bool(e["07d"] and e["07c"] and e["07d"]["value"] == e["07c"]["value"])
            sub[nm] = e
        traj = {}
        for c in ("07d", "07c"):
            hits = [p for p in tr[c]["pops"] if p.get("a") == cul["start"] and p.get("b") == cul["end"]]
            traj[c] = [{"pop": p["i"], "of": len(tr[c]["pops"]), "error": p["error"], "trusted": p["trusted"],
                        "checked": p["checked"], "running_eprime": p["running_eprime"],
                        "running_request": p["running_request"], "num_check_passes": p["num_check_passes"],
                        "n_leaves": p["n_leaves"]} for p in hits]
            traj[c + "_last"] = {k: tr[c]["pops"][-1].get(k) for k in ("i", "running_eprime", "running_request", "num_check_passes")}
        rec = {"sid": sid, "dishonest_code": bad, "k": cul["k"], "start": cul["start"], "end": cul["end"],
               "depth": cul["depth"], "V_over_pi": cul["V_over_pi"], "route": cul["route"], "n_knots": cul["n_knots"],
               "value_kind": cul["value_kind"], "D": cul["D_budget_err"], "te": cul["te"], "te_over_D": cul["te_over_D"],
               "eps_ref": cul["eps_ref"], "verdict": cul["verdict"], "term": cul["term"]["term"], "trusted": cul["trusted"],
               "share": cul.get("share_of_call_error"), "delta1": Lbad["delta1"], "delta2": Lbad["delta2"],
               "r": Lbad["convergence_ratio"], "map": cul["map"], "sub": sub, "trajectory": traj}
        res.append(rec)
        md += [f"## `{sid}`: {bad}'s leaf k{cul['k']} [{cul['start']}, {cul['end']}]", "",
               f"depth {cul['depth']}, V/π {cul['V_over_pi']:.1f}, {cul['route']}, knots inside {cul['n_knots']}, "
               f"value {cul['value_kind']}; D = {fx(cul['D_budget_err']):.3e} ({cul['term']['term']}, trusted {cul['trusted']}); "
               f"te = {cul['te']:.3e}, |te|/D = {cul['te_over_D']:.2f}, eps_ref {cul['eps_ref']:.1e}: **{cul['verdict']}**; "
               f"share of the call's error {cul.get('share_of_call_error') if cul.get('share_of_call_error') is None else round(cul['share_of_call_error'], 4)}; "
               f"δ1 {fx(Lbad['delta1']):.3e}, δ2 {fx(Lbad['delta2']):.3e}, r {fx(Lbad['convergence_ratio']):.4f}. "
               f"The other code returns {cul['map']['n']} leaves over it ({cul['map']['relation']}, depths {cul['map']['depths']}).", "",
               "| span | V/π | 07d route | 07d err | 07c route | 07c err | same value | truth eps |", "|---|---|---|---|---|---|---|---|"]
        for nm, e in sub.items():
            def cell(c):  # noqa: E306
                x = e[c]
                return ("-", "-") if x is None else (x["route"], "not tiled" if x["err"] is None else f"{x['err']:.3e}")
            v = (e["07d"] or e["07c"])["V_over_pi"]
            epst = "-" if e["eps_truth"] is None else f"{e['eps_truth']:.1e}"
            md.append(f"| {nm} | {v:.2f} | {cell('07d')[0]} | {cell('07d')[1]} | {cell('07c')[0]} | {cell('07c')[1]} | "
                      f"{e['same_value_both_codes']} | {epst} |")
        md.append("")
        for c in ("07c", "07d"):
            if traj[c]:
                for h in traj[c]:
                    md.append(f"- {c}: popped at {h['pop']} of {h['of']}: error {fx(h['error']):.3e}, trusted {h['trusted']}, "
                              f"checked {h['checked']}; running Σe' {fx(h['running_eprime']):.4e} against request "
                              f"{fx(h['running_request']):.4e}; check passes so far {h['num_check_passes']}")
            else:
                last = traj[c + "_last"]
                md.append(f"- {c}: never popped; at the last pop ({last['i']}) Σe' {fx(last['running_eprime']):.4e} against "
                          f"request {fx(last['running_request']):.4e}")
        md.append("")
    hdr = {"script": str(Path(__file__).resolve()), "script_sha256": sha(__file__), "inputs": inputs}
    (OUT / "culprits_diag5.json").write_text(json.dumps({"header": hdr, "calls": res}, indent=1))
    (OUT / "culprits_diag5.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
