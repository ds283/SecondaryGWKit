"""levin-phase-floor prompt 08 section 6, at the census's stop check: descriptive, from compare_08.py's call list. Copied
from 07d's stop3_07d.py (a record, not edited), changed where marked "prompt 08": the before is 07d's census (every "07c"
label below reads "07d", every "07d" label reads "08"); the class is X1's (num_knot_checks); each newly unconverged call
carries 08's three counts and ``knots_supplied`` (``counts_08``) and its abserr against its request max(atol, rtol |v|);
the projection read is 08's (07d's shortfall below 1, not applied). Read only. 07d's text follows.

levin-phase-floor prompt 07d section 6, at the census's stop check: descriptive, from compare_07d.py's call list. Copied
from 07c's stop3_07c.py (a record, not edited), changed where marked "prompt 07d": the before is 07c's census (every "07b"
below reads "07c", every "07c" reads "07d"); the class is Z1's (num_cc_solves); each newly unconverged call carries its
four counts, its abserr against its request max(atol, rtol |v|) (atol, rtol and v read from this census's call), and 07c's
stop instrument's carrying stopped leaf (07c's columns kept); each newly converged call carries its four counts; the
projection read is 07d's (no shortfall applied: out/census_projection.json's ``shortfall_applied`` is 1). Read only.
07c's text follows.

levin-phase-floor prompt 07c section 6, planned stop 3 (descriptive only; no verdict is scored here). New in 07c, after
07b's stop3_cost_07b.py (a record, not edited). Read only.

1. **Y1's counts** from compare_07c.py mode ``calls`` (CALLS_JSONL): calls untouched (num_chase_stops 0) and touched, by
   rtol and kind (analytic or group), with how many of each equal 07b's in Y1's five outputs.
2. **``converged`` against 07b's census**, by rtol and kind, in each direction. Every call newly unconverged (converged at
   07b, unconverged here) is listed with the stopped leaf carrying the most of its abserr, from the stop's instrument
   (``chase_07c``'s ``carrier``: its route, the region's type ``direct`` being the Clenshaw-Curtis pair, its trust before
   the stop, depth, r, declared resolution, e' as returned, and share = e' / the call's abserr), or "no stopped leaf"
   where the stop did not act (num_chase_stops 0) or stopped no leaf; with the call's abserr ratio against 07b's and
   whether |v - v_07b| exceeds the sum of the two abserrs (exact Fractions from the hex values).
3. **Cost:** the census's wall (manifest ``created`` to the last heartbeat) against the projection
   (out/census_projection.json: central, central x 07b's shortfall, highest margin) and against 07b's census; unit walls
   summed by rtol; regions by rtol and kind against 07b's.

Writes OUT_JSON and OUT_MD (the list as a table) and prints a summary.
Usage: python -B stop3_07c.py RUN_DIR CALLS_JSONL OUT_JSON OUT_MD
"""
import collections
import datetime
import json
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov import RUN07B, WIDER, header, sha256  # noqa: E402
from prov import RUN07D  # noqa: E402  prompt 08
RUN07B = RUN07D  # prompt 08: the before is 07d's census (the name kept)
COUNTS = ("num_knot_checks", "num_knot_values", "num_knot_solves", "knots_supplied")  # prompt 08


def F(h):
    return Fraction(float.fromhex(h))


def rp(v):
    return v.get("repr") if isinstance(v, dict) else v


def main():
    run_dir, calls_p, out_p, md_p = map(Path, sys.argv[1:5])
    proj_p = WIDER / "out" / "census_projection.json"
    hdr = header(Path(__file__).resolve(), "levin-phase-floor 08: the census's stop check, descriptive (X1's counts, "  # prompt 07d; prompt 08: the labels
                 "converged against 07d, the newly unconverged calls, cost)", [calls_p, proj_p])  # prompt 08: the labels (07c -> 07d, 07d -> 08)
    out = {"header": hdr}
    y1 = collections.Counter()
    conv = collections.Counter()
    reg = collections.Counter()
    newly, newly_conv = [], []
    for line in open(calls_p):
        c = json.loads(line)
        k = (c["rtol"], c["kind"])
        y1[k + (c["class"], "equal" if c["u1_equal"] else "differing")] += 1
        a, b = c["converged"]
        conv[k + (f"07d {b} -> 08 {a}",)] += 1  # prompt 07d; prompt 08: the labels
        reg[k + ("08",)] += c["num_regions"][0] or 0  # prompt 07d; prompt 08: the labels
        reg[k + ("07d",)] += c["num_regions"][1] or 0  # prompt 07d; prompt 08: the labels
        if b and not a:
            v, v7 = F(c["value"][0]), F(c["value"][1])
            e, e7 = F(c["abserr"][0]), F(c["abserr"][1])
            ch = c.get("chase_07c") or {}
            car = ch.get("carrier")
            newly.append({
                "unit": c["unit"], "rtol": c["rtol"], "kind": c["kind"], "index": c["index"], "label": c["label"],
                "class": c["class"], "counts": [c["num_chase_stops"], c["num_chase_stopped_leaves"],
                                                 c["num_chase_noise_bisections"]],
                "counts_08": [c.get(k_) for k_ in COUNTS], "class_07d": c.get("class_07d"),  # prompt 07d; prompt 08: the labels
                "rate_rule_refusals": [c["num_edge_rule_refusals"], c["num_range_rule_refusals"]],
                "regions": c["num_regions"], "max_depth": c["max_depth"], "untrusted": c["untrusted"],
                "abserr_ratio_07b": float(e / e7) if e7 else None, "value": c["value"][0], "abserr": c["abserr"][0],  # prompt 07d: the name kept (07d over 07c)
                "moved_past_sum": abs(v - v7) > e + e7, "move_over_sum": float(abs(v - v7) / (e + e7)) if e + e7 else None,
                "n_stopped": ch.get("n_stopped"), "by_route": ch.get("by_route"), "share_sum": rp(ch.get("share_sum")),
                "carrier": None if car is None else {k_: rp(v_) for k_, v_ in car.items()},
            })
        if a and not b:
            newly_conv.append({"unit": c["unit"], "rtol": c["rtol"], "kind": c["kind"], "index": c["index"],
                               "class": c["class"], "regions": c["num_regions"], "max_depth": c["max_depth"],
                               "counts_08": [c.get(k_) for k_ in COUNTS], "abserr": c["abserr"]})  # prompt 07d; prompt 08: the labels
    # prompt 07d: each newly unconverged call's request, max(atol, rtol |v|), from this census's call
    want = {(x["unit"], x["kind"], x["index"]) for x in newly}
    if want:
        units_ = {w[0] for w in want}
        with open(run_dir / "checkpoint.jsonl") as f:
            for line in f:
                u = line[10:60].split('"', 1)[0]
                if u not in units_:
                    continue
                d = json.loads(line)["data"]
                for x in newly:
                    if x["unit"] != u:
                        continue
                    cc = [c_ for c_ in d["calls" if x["kind"] == "group" else "other_calls"] if c_["index"] == x["index"]][0]
                    v_ = abs(float.fromhex(cc["value"]["hex"]))
                    req = max(float(cc["atol"]), float(cc["rtol"]) * v_)
                    x["request"] = req
                    x["abserr_over_request"] = float.fromhex(cc["abserr"]["hex"]) / req
                    x["untrusted_leaves"] = (cc.get("leaves") or {}).get("untrusted")
                    x["n_at_depth_max"] = cc.get("n_at_depth_max")
    out["y1_counts"] = {"|".join(k): v for k, v in sorted(y1.items())}
    out["converged_changes"] = {"|".join(k): v for k, v in sorted(conv.items())}
    out["newly_unconverged"] = newly
    out["newly_unconverged_counts"] = {"|".join(k): v for k, v in sorted(collections.Counter(
        (x["rtol"], x["kind"]) for x in newly).items())}
    out["newly_unconverged_by_carrier_route"] = dict(collections.Counter(
        ("no stopped leaf" if x["carrier"] is None else
         f"{'Clenshaw-Curtis' if x['carrier']['type'] != 'Levin' else 'Levin'}"
         f"{'' if x['carrier']['trusted_before'] is None else (' trusted' if x['carrier']['trusted_before'] else ' untrusted')}")
        for x in newly))
    out["newly_converged"] = newly_conv
    out["newly_converged_counts"] = {"|".join(k): v for k, v in sorted(collections.Counter(
        (x["rtol"], x["kind"]) for x in newly_conv).items())}
    out["regions"] = {f"{a}|{b}": {"08": reg[(a, b, "08")], "07d": reg[(a, b, "07d")],  # prompt 07d; prompt 08: the labels
                                   "ratio": reg[(a, b, "08")] / reg[(a, b, "07d")]}  # prompt 08: the labels (07c -> 07d, 07d -> 08)
                      for a, b in sorted({(k[0], k[1]) for k in reg})}
    tot = (sum(v for k, v in reg.items() if k[2] == "08"), sum(v for k, v in reg.items() if k[2] == "07d"))  # prompt 07d; prompt 08: the labels
    out["regions_total"] = {"08": tot[0], "07d": tot[1], "ratio": tot[0] / tot[1]}  # prompt 07d; prompt 08: the labels
    for name, rd in (("08", run_dir), ("07d", RUN07B)):  # prompt 07d; prompt 08: the labels
        man = json.loads((rd / "manifest.json").read_text())
        st = json.loads((rd / "status.json").read_text())
        t0 = datetime.datetime.fromisoformat(man["created"]).timestamp()
        t1 = datetime.datetime.fromisoformat(st["heartbeat"]).timestamp()
        walls = collections.Counter()
        n_ob = n = 0
        mx = 0.0
        for line in open(rd / "checkpoint.jsonl"):
            d = json.loads(line)["data"]
            n += 1
            n_ob += d["status"] == "over budget"
            walls[d["rtol"]] += d.get("wall_s") or 0.0
            mx = max(mx, d.get("wall_s") or 0.0)
        out[name] = {"created": man["created"], "last_heartbeat": st["heartbeat"], "wall_s": t1 - t0, "n_records": n,
                     "n_over_budget": n_ob, "unit_wall_sum_s": dict(walls), "largest_unit_wall_s": mx}
    pj = json.loads(proj_p.read_text())
    w = out["08"]["wall_s"]  # prompt 07d; prompt 08: the labels
    out["wall_against_projection"] = {
        "wall_s": w, "central_s": pj["projection_central_s"], "wall_over_central": w / pj["projection_central_s"],
        "central_x_shortfall_s": pj["projection_central_x_07b_shortfall_s"],
        "highest_s": pj["projection_highest_with_overbudget_s"], "wall_over_07d_census": w / out["07d"]["wall_s"],  # prompt 07d; prompt 08: the labels
        "wall_over_highest": w / pj["projection_highest_with_overbudget_s"],
        "unit_wall_over_07d": {rt: out["08"]["unit_wall_sum_s"][rt] / out["07d"]["unit_wall_sum_s"][rt]  # prompt 08: the labels (07c -> 07d, 07d -> 08)
                               for rt in out["08"]["unit_wall_sum_s"]}}  # prompt 08: the labels (07c -> 07d, 07d -> 08)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out, indent=1))
    L = ["# levin-phase-floor 08, the census's stop check: calls newly unconverged against 07d's census", "",  # prompt 07d; prompt 08: the labels
         *[f"<!-- {h[2:]} -->" for h in hdr], "",
         f"{len(newly)} calls, by rtol and kind: {out['newly_unconverged_counts']}; by the carrying stopped leaf: "
         f"{out['newly_unconverged_by_carrier_route']}. Share = the stopped leaf's e' as returned over the call's abserr.",
         "",
         "| call (unit, kind, index) | label | abserr / request | knot checks / values / solves / supplied | stops / stopped leaves / counted | regions 08 / 07d | depth 08 / 07d | abserr / 07d's | past the sum | carrying stopped leaf: route, trust before, depth, r, share | its declared resolution, delta1, residual |",  # prompt 07d; prompt 08: the column names
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for x in sorted(newly, key=lambda x: (x["rtol"], x["kind"], x["unit"], x["index"])):
        cr = x["carrier"]
        if cr is None:
            cs, cd = "no stopped leaf", ""
        else:
            route = "Clenshaw-Curtis" if cr["type"] != "Levin" else "Levin"
            tb = {True: "trusted", False: "untrusted", None: "unchecked"}[cr["trusted_before"]]
            cs = f"{route}, {tb}, depth {cr['depth']}, r {float(cr['r']):.3g}, share {float(cr['share']):.3g}"
            cd = f"{float(cr['declared_resolution']):.3g}, {float(cr['delta1']):.3g}, {float(cr['residual']):.3g}" \
                if cr['declared_resolution'] is not None else f"(none), {cr['delta1']}, {cr['residual']}"
        L.append(f"| {x['unit']} {x['kind']} #{x['index']} | {(x['label'] or '').split(', group ')[-1][:20]} | "
                 f"{x.get('abserr_over_request', float('nan')):.4g} | {'/'.join(map(str, x['counts_08']))} | "  # prompt 07d; prompt 08: the labels
                 f"{'/'.join(map(str, x['counts']))} | {x['regions'][0]} / {x['regions'][1]} | "
                 f"{x['max_depth'][0]} / {x['max_depth'][1]} | {x['abserr_ratio_07b']:.4g} | {x['moved_past_sum']} | {cs} | {cd} |")
    md_p.write_text("\n".join(L) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("header", "newly_unconverged", "newly_converged")},
                     indent=1))
    print(f"newly unconverged: {len(newly)}; newly converged: {len(newly_conv)}")
    print(f"wrote {out_p} sha256 {sha256(out_p)}")
    print(f"wrote {md_p} sha256 {sha256(md_p)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
