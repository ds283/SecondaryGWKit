"""levin-phase-floor prompt 08, refs8 (new in refs8, after refs7's extract_refs7.py): the census calls whose values moved
past the sum of the two codes' abserrs between 07d's census and 08's, re-derived from both checkpoints (read only, each
SHA-256 checked first), and compared with the census agent's list.

Every unit of 08's checkpoint whose status is "done" is paired with 07d's record of the same unit; every call of it,
group (``calls``) and analytic (``other_calls``), with 07d's call of the same kind and index. A call is listed iff its
value and abserr at both codes are finite and |v08 - v07d| > e08 + e07d, each the exact Fraction of the recorded hex
(score_08.py's r08 rule; no condition on ``converged``, which is recorded). The list is compared, entry for entry, with
the census agent's (out/scores/summary.json ``values_moved_past_the_sum_vs_07d.list``: unit, kind, index, label, x_span,
atol, rtol, value and abserr pairs, converged pair); a difference is a stop (exit 1).

Writes (refusing to overwrite):
- out/census_calls_refs8.json: per listed call, both codes' records (value, abserr (hex), converged, num_regions,
  max_depth, notify_label, group, x_span (hex), rtol, atol, unit status, budget_s, wall_s; at 08 also the four counts
  and X10's record), the exact ratio |dv| / (e08 + e07d) as a Fraction string, whether notify_label and x_span are
  the same at both codes, and the comparison with the census agent's list;
- state/selection_refs8.json: x1_capture's selection form (unit, index, notify_label, census_value, census_abserr (hex),
  census_num_regions, census_max_depth, census_converged, census_unit_budget_s, sid), the census being 08's, with the
  knot fields x1_capture does not check under ``census_knots`` (checked by check_capture_refs8.py).
Usage: python -B extract_refs8.py
"""

import json
import math
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from prov import MAIN, header, sha256  # noqa: E402

RUN08 = MAIN / "var" / "runs" / "levin-phase-floor-08-census-20261202T184219"
CK08_SHA256 = "8817b441023af67303b99e2bddd43ddd44a857dea3372df6f3bccfc5324d5d22"
RUN07D = MAIN / "var" / "runs" / "levin-phase-floor-07d-census-20261125T131837"
CK07D_SHA256 = "529ed91551678714ef289545804fcda09209a7b4cd51141acd955dbe577db215"
SUMMARY = MAIN / "var" / "levin-phase-floor-08" / "census" / "out" / "scores" / "summary.json"


def H(x):
    if x is None:
        return None
    if isinstance(x, dict):
        x = x.get("hex")
    return None if x is None else float.fromhex(x)


def hx(x):
    return x["hex"] if isinstance(x, dict) else x


def call_rec(d, kind, c):
    r = {"kind": kind, "index": c["index"], "value": hx(c["value"]), "abserr": hx(c["abserr"]),
         "converged": c["converged"], "num_regions": c["num_regions"], "max_depth": c["max_depth"],
         "notify_label": c.get("notify_label"), "group": c.get("group"), "x_span": [hx(x) for x in c["x_span"]],
         "rtol": c.get("rtol"), "atol": c.get("atol"), "unit_status": d["status"], "unit_budget_s": d.get("budget_s"),
         "unit_wall_s": d.get("wall_s")}
    if "num_knot_checks" in c:
        x10 = (c.get("knots_08") or {}).get("x10") or {}
        r.update({"num_knot_checks": c.get("num_knot_checks"), "num_knot_values": c.get("num_knot_values"),
                  "num_knot_solves": c.get("num_knot_solves"), "knots_supplied": c.get("knots_supplied"),
                  "x10": {k: x10.get(k) for k in ("supplied", "n_passed", "sha256_passed", "n_reader", "sha256_reader",
                                                  "equal", "x_span_reversed")}})
    return r


def calls_of(d):
    return [("group", c) for c in d.get("calls") or []] + [("analytic", c) for c in d.get("other_calls") or []]


def main():
    sel_p = ROOT / "state" / "selection_refs8.json"
    out_p = ROOT / "out" / "census_calls_refs8.json"
    for p in (sel_p, out_p):
        if p.exists():
            raise SystemExit(f"{p} exists")
    ck8, ck7 = RUN08 / "checkpoint.jsonl", RUN07D / "checkpoint.jsonl"
    if sha256(ck8) != CK08_SHA256 or sha256(ck7) != CK07D_SHA256:
        raise SystemExit("a census checkpoint has another SHA-256")
    # 07d: every unit's calls, keyed (unit, kind, index)
    u7, n7 = {}, 0
    with open(ck7) as f:
        for line in f:
            rec = json.loads(line)
            d = rec["data"]
            if rec["unit"] in u7:
                raise SystemExit(f"07d: {rec['unit']} recorded twice")
            # only the fields read below are kept (the checkpoint is 3.4 GB)
            keep = ("index", "value", "abserr", "converged", "num_regions", "max_depth", "notify_label", "group",
                    "x_span", "rtol", "atol")
            u7[rec["unit"]] = ({k: d.get(k) for k in ("status", "budget_s", "wall_s")},
                               {(k, c["index"]): {f_: c.get(f_) for f_ in keep} for k, c in calls_of(d)})
            n7 += 1
    listed, n8, n_done, n_calls, n_finite, n_missing7 = [], 0, 0, 0, 0, 0
    seen8 = set()
    with open(ck8) as f:
        for line in f:
            rec = json.loads(line)
            uid, d = rec["unit"], rec["data"]
            if uid in seen8:
                raise SystemExit(f"08: {uid} recorded twice")
            seen8.add(uid)
            n8 += 1
            if d["status"] != "done":
                continue
            n_done += 1
            d7, c7s = u7.get(uid, (None, {}))
            for kind, c in calls_of(d):
                n_calls += 1
                c7 = c7s.get((kind, c["index"]))
                if c7 is None:
                    n_missing7 += 1
                    continue
                v, a, v7, a7 = H(c["value"]), H(c["abserr"]), H(c7.get("value")), H(c7.get("abserr"))
                if None in (v, a, v7, a7) or not all(map(math.isfinite, (v, a, v7, a7))):
                    continue
                n_finite += 1
                dv = abs(Fraction(v) - Fraction(v7))
                s = Fraction(a) + Fraction(a7)
                if dv > s:
                    r8, r7 = call_rec(d, kind, c), call_rec(d7, kind, c7)
                    ratio = dv / s
                    listed.append({"sid": f"{uid}|g{c['index']}" if kind == "group" else f"{uid}|a{c['index']}",
                                   "unit": uid, "kind": kind, "index": c["index"], "at_08": r8, "at_07d": r7,
                                   "label_and_span_same": r8["notify_label"] == r7["notify_label"] and r8["x_span"] == r7["x_span"],
                                   "ratio": float(ratio), "ratio_fraction": f"{ratio.numerator}/{ratio.denominator}",
                                   "rel_move": float(dv / abs(Fraction(v)))})
    listed.sort(key=lambda x: (-Fraction(x["ratio_fraction"]), x["unit"], x["kind"], x["index"]))
    # the census agent's list
    S = json.loads(SUMMARY.read_text())["values_moved_past_the_sum_vs_07d"]
    theirs = {(x["unit"], x["kind"], x["index"]): x for x in S["list"]}
    mine = {(x["unit"], x["kind"], x["index"]): x for x in listed}
    diffs = []
    for k in sorted(set(theirs) | set(mine)):
        if k not in theirs or k not in mine:
            diffs.append({"key": list(k), "why": "only in mine" if k in mine else "only in the census agent's"})
            continue
        t, m = theirs[k], mine[k]
        want = {"label": t["label"], "x_span": t["x_span"], "atol": t["atol"], "rtol": t["rtol"], "value": t["value"],
                "abserr": t["abserr"], "converged": t["converged"]}
        got = {"label": m["at_08"]["notify_label"], "x_span": m["at_08"]["x_span"], "atol": m["at_08"]["atol"],
               "rtol": m["at_08"]["rtol"], "value": [m["at_08"]["value"], m["at_07d"]["value"]],
               "abserr": [m["at_08"]["abserr"], m["at_07d"]["abserr"]],
               "converged": [m["at_08"]["converged"], m["at_07d"]["converged"]]}
        bad = [f for f in want if want[f] != got[f]]
        if bad:
            diffs.append({"key": list(k), "why": f"fields differ: {bad}"})
        m["census_agent_move_over_sum"] = t["move_over_sum"]
        m["equal_to_census_agent"] = not bad
    sel = []
    for x in listed:
        b = x["at_08"]
        sel.append({"unit": x["unit"], "index": x["index"], "kind": x["kind"], "notify_label": b["notify_label"],
                    "census_value": b["value"], "census_abserr": b["abserr"], "census_num_regions": b["num_regions"],
                    "census_max_depth": b["max_depth"], "census_converged": b["converged"],
                    "census_unit_budget_s": b["unit_budget_s"], "census_x_span": b["x_span"],
                    "census_knots": {k: b.get(k) for k in ("num_knot_checks", "num_knot_values", "num_knot_solves",
                                                           "knots_supplied", "x10")},
                    "sid": x["sid"]})
    for x in listed:
        b, a = x["at_08"], x["at_07d"]
        print(f"{x['sid']:24s} {x['kind']:8s} {b['group'] or '':6s} ratio {x['ratio']:.4f} (agent "
              f"{x.get('census_agent_move_over_sum', float('nan')):.4f}); conv 08 {b['converged']} 07d {a['converged']}; "
              f"label+span same {x['label_and_span_same']}; rel move {x['rel_move']:.3g}; counts "
              f"{b.get('num_knot_checks')}/{b.get('num_knot_values')}/{b.get('num_knot_solves')}; budget "
              f"{b['unit_budget_s']} s; wall 08 {b['unit_wall_s']:.1f} s")
    summ = {"units_08": n8, "units_07d": n7, "units_done_08": n_done, "calls_08_in_done_units": n_calls,
            "calls_without_07d_twin": n_missing7, "calls_compared_finite": n_finite, "n_listed": len(listed),
            "by_rtol_kind": {}, "converged_both": sum(1 for x in listed if x["at_08"]["converged"] and x["at_07d"]["converged"]),
            "label_and_span_same": sum(1 for x in listed if x["label_and_span_same"]),
            "n_census_agent": len(theirs), "differences_from_census_agent": diffs}
    for x in listed:
        k = f"{x['at_08']['rtol']}|{x['kind']}"
        summ["by_rtol_kind"][k] = summ["by_rtol_kind"].get(k, 0) + 1
    hdr = header(Path(__file__).resolve(), "levin-phase-floor 08 refs8: calls moved past the sum, 07d's census to 08's",
                 [ck8, ck7, SUMMARY])
    out_p.write_text(json.dumps({"header": hdr, "summary": summ, "calls": listed}, indent=1))
    sel_p.write_text(json.dumps(sel, indent=1))
    for l in hdr:
        print(l)
    print(json.dumps(summ, indent=1))
    print(f"wrote {out_p} {sha256(out_p)}")
    print(f"wrote {sel_p} {sha256(sel_p)}")
    if diffs or not all(x["label_and_span_same"] for x in listed):
        print("STOP: the list differs from the census agent's, or a label or span differs between the codes")
        return 1
    print(f"the list equals the census agent's: {len(listed)} of {len(theirs)}, entry for entry")
    return 0


if __name__ == "__main__":
    sys.exit(main())
