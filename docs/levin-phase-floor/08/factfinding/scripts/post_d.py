"""levin-phase-floor prompt 08 Part D: read the registered runs' outputs. New in Part D. Read only but for OUT_JSON.

``cap``: out/runs/d-cap20, -22, -24, -28 (those present): per call of the population (state/selection_d.json) and cap,
converged, value, abserr, num_regions, max_depth, the leaves at the cap by class (state/rules_d.md section 1) from the
run's pickle, wall, solves; against cap 20, |dvalue| / (abserr(20) + abserr(C)) in Fractions, and whether any other
call of the unit changed (compare_<label>.json, outside the selection); each cap's value against the census.
``atol``: out/runs/d-atol: per call, the instrument's four sites (state/rules_d.md section 2 item 3); classes (a) atol
never the larger term, (b) larger somewhere and no comparison goes the other way, (c) a comparison goes the other way;
within (c), whether only the final budget and the running stop that ended the call, or a comparison mid-loop; and
against the record-level reading (rtol|v| < abserr <= atol) of the same call.
Usage: python -B post_d.py cap|atol OUT_JSON
"""

import collections
import json
import math
import pickle
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov_d import FF, header_d, sha256  # noqa: E402


def fx(h):
    x = float.fromhex(h) if isinstance(h, str) else float(h)
    return F(x) if math.isfinite(x) else x


def load_pickle(path, off, ln):
    with open(path, "rb") as f:
        f.seek(off)
        return pickle.loads(f.read(ln))


def leaf_classes(R, dmax):
    k = collections.Counter()
    for i, d in enumerate(R["depth"]):
        if d < dmax:
            continue
        if R["window_07"][i] == 1:
            k["window piece"] += 1
        elif R["guard_at_depth_max_07"][i] == 1:
            k["guarded at the cap"] += 1
        elif R["phase_limited"][i]:
            k["floor-limited"] += 1
        elif R["trusted"][i] == 0:
            k["untrusted at the cap"] += 1
        elif R["trusted"][i] == -1:
            k["unchecked at the cap"] += 1
        else:
            k["trusted at the cap"] += 1
    return dict(k)


def cap(out_p):
    sel = json.loads((FF / "state/selection_d.json").read_text())
    pop = sel["cap_calls"]
    runs = {c: FF / "out/runs" / f"d-cap{c}" for c in (20, 22, 24, 28) if (FF / "out/runs" / f"d-cap{c}" / "units.jsonl").exists()}
    inputs = [FF / "state/selection_d.json"] + [p / "units.jsonl" for p in runs.values()]
    hdr = header_d(__file__, "levin-phase-floor 08 Part D: D-cap, each cap's outcome", inputs)
    cen = {}
    for l in open(FF / "state/index/calls.jsonl"):
        c = json.loads(l)
        n = f"{c['unit']}|{c['kind']}|{c['index']}"
        if n in pop:
            cen[n] = c
    res = {n: {"census": {k: cen[n][k] for k in ("value", "abserr", "converged", "num_regions", "max_depth",
                                                   "n_at_depth_max", "elapsed", "atol", "rtol")}} for n in pop}
    for capv, rd in runs.items():
        cmp_p = FF / "out" / f"compare_d-cap{capv}.json"
        cmpd = json.loads(cmp_p.read_text()) if cmp_p.exists() else None
        for l in open(rd / "units.jsonl"):
            m = json.loads(l)
            d = m["data"]
            pk = load_pickle(rd / m["worker"] / d["pickle"], d["pickle_offset"], d["pickle_length"])
            regs = {x["index"]: x for x in pk.get("regions") or [] if x is not None}
            regs.update({x["index"]: x for x in pk.get("other_regions") or [] if x is not None})
            for key, kind in (("calls", "group"), ("other_calls", "analytic")):
                for c in d.get(key) or []:
                    n = f"{d['unit']}|{kind}|{c['index']}"
                    if n not in res:
                        continue
                    R = regs.get(c["index"])
                    e = {"value": c["value"]["hex"], "abserr": c["abserr"]["hex"], "converged": c["converged"],
                         "num_regions": c["num_regions"], "max_depth": c["max_depth"], "depth_max": c["depth_max"],
                         "n_at_depth_max": c["n_at_depth_max"], "elapsed": c["elapsed"],
                         "num_subregion_solves": c.get("num_subregion_solves"), "leaves": c.get("leaves"),
                         "node_limited": c.get("node_limited"), "phase_limited": c.get("phase_limited"),
                         "budget": {k: (v.get("hex") if isinstance(v, dict) else v) for k, v in (c.get("budget") or {}).items()},
                         "at_cap_classes": None if R is None else leaf_classes(R, c["depth_max"]),
                         "unit_wall_s": d["wall_s"], "unit_status": d["status"],
                         "d_08D_depth_max": (d.get("d_08D") or {}).get("depth_max_d")}
                    if cmpd is not None:
                        u = cmpd["units"].get(d["unit"], {})
                        e["unit_other_calls_differing"] = (u.get("outside_selection") or {}).get("calls_differing")
                        e["unit_other_leaves_differing"] = (u.get("outside_selection") or {}).get("leaves_differing")
                        e["equals_census"] = u.get("equal")
                    a, r = fx(e["abserr"]), fx(cen[n]["rtol"])
                    e["abserr_over_request"] = float(a / max(fx(cen[n]["atol"]), r * abs(fx(e["value"]))))
                    res[n][f"cap{capv}"] = e
    for n, x in res.items():
        if "cap20" not in x:
            continue
        v20, e20 = fx(x["cap20"]["value"]), fx(x["cap20"]["abserr"])
        for capv in (22, 24, 28):
            y = x.get(f"cap{capv}")
            if y is None:
                continue
            v, e = fx(y["value"]), fx(y["abserr"])
            y["dv_over_sum_vs_cap20"] = float(abs(v - v20) / (e + e20))
            y["moved_vs_cap20"] = abs(v - v20) > e + e20
            y["dv_over_abserr20"] = float(abs(v - v20) / e20)
        caps = [c for c in (20, 22, 24, 28) if f"cap{c}" in x]
        pairs = []
        for i, c1 in enumerate(caps):
            for c2 in caps[i + 1:]:
                a1, a2 = x[f"cap{c1}"], x[f"cap{c2}"]
                pairs.append({"caps": [c1, c2], "disagree": abs(fx(a1["value"]) - fx(a2["value"])) >
                              fx(a1["abserr"]) + fx(a2["abserr"])})
        x["cap_pairs"] = pairs
        x["needs_reference"] = any(p["disagree"] for p in pairs)
    out = {"header": hdr, "population": pop, "calls": res}
    Path(out_p).write_text(json.dumps(out, indent=1))
    print(json.dumps(out["calls"], indent=1)[:6000])
    print(f"wrote {out_p} {sha256(out_p)}")


def atol(out_p):
    rd = FF / "out/runs/d-atol"
    hdr = header_d(__file__, "levin-phase-floor 08 Part D: D-atol, the instrumented replay", [rd / "units.jsonl"])
    rec = {}
    for l in open(FF / "state/index/calls.jsonl"):
        c = json.loads(l)
        rec[f"{c['unit']}|{c['kind']}|{c['index']}"] = c
    per = {}
    tally = collections.Counter()
    sites_n = collections.Counter()
    fails = 0
    for l in open(rd / "units.jsonl"):
        m = json.loads(l)
        d = m["data"]
        da = (d.get("d_08D") or {}).get("d_atol") or {}
        kinds = {c["index"]: "group" for c in d.get("calls") or []}
        kinds.update({c["index"]: "analytic" for c in d.get("other_calls") or []})
        for idx, t in da.items():
            n = f"{d['unit']}|{kinds[int(idx)]}|{idx}"
            c = rec[n]
            fails += t.get("fail", 0)
            larger = any(t[s]["n_atol_larger"] for s in ("split", "running", "check", "final"))
            diffs = {f"{s}:{k[8:]}": v for s in ("split", "running", "check", "final") for k, v in t[s].items()
                     if k.startswith("differs_")}
            for s in ("split", "running", "check", "final"):
                sites_n[(c["rtol_s"], c["kind"], s, "n")] += t[s]["n"]
                sites_n[(c["rtol_s"], c["kind"], s, "n_atol_larger")] += t[s]["n_atol_larger"]
                for k, v in t[s].items():
                    if k.startswith("differs_"):
                        sites_n[(c["rtol_s"], c["kind"], s, k)] += v
            a, v, e, r = fx(c["atol"]), fx(c["value"]), fx(c["abserr"]), fx(c["rtol"])
            rec_dec = r * abs(v) < e <= a
            mid = {k: v_ for k, v_ in diffs.items() if not k.startswith("final:")}
            if not larger:
                cl = "a never the larger term"
            elif not diffs:
                cl = "b larger, decides nothing"
            else:
                cl = "c decides a comparison"
            sub = None
            if diffs:
                # the comparisons that ended the call: the final budget, and the last running/check pass's tests
                sub = "final budget only" if not mid else "a comparison before the end"
            per[n] = {"class": cl, "sub": sub, "diffs": diffs, "record_level_decides": rec_dec,
                      "final_differs": bool(diffs.get("final:budget")), "converged": c["converged"],
                      "rtol": c["rtol_s"], "kind": c["kind"]}
            tally[(c["rtol_s"], c["kind"], cl, sub or "-", f"record_level={rec_dec}")] += 1
    consistency = {"final_differs_equals_record_level": sum(1 for x in per.values() if x["final_differs"] ==
                                                            x["record_level_decides"]), "n": len(per)}
    out = {"header": hdr, "n_calls": len(per), "instrument_failures": fails, "consistency": consistency,
           "tally": {"|".join(k): v for k, v in sorted(tally.items())},
           "sites": {"|".join(map(str, k)): v for k, v in sorted(sites_n.items())}, "calls": per}
    Path(out_p).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("calls", "header")}, indent=1))
    print(f"wrote {out_p} {sha256(out_p)}")


if __name__ == "__main__":
    {"cap": cap, "atol": atol}[sys.argv[1]](sys.argv[2])
