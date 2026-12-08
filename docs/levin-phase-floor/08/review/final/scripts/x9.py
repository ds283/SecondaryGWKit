"""Final review (levin-phase-floor 08 Part C, §C.2; new in 08): my own reader of X9, and the descriptive "where the fix
acts" by kind, knot band and rtol, from 08's census region pickles. Read only but for OUT_JSON.

usage: python -I -B x9.py OUT_JSON [MAX_UNITS]

08's checkpoint is read through my index08.json (file SHA-256 asserted, each line's SHA-256 checked); each unit's
region record is read at its pickle/offset/length and accepted only against the line's pickle_record_sha256.
Per call (group: data.calls / pickle regions; analytic: data.other_calls / pickle other_regions, matched by index;
kind "group", "J" (three-Bessel cosine component, label "analytic J..."), "Y" (sine, "analytic Y...")):
- X9's population: every returned region with type 0 (Levin), trusted 1 and knots_inside_08 >= 1. Each must have
  knot_m_08 == knots_inside_08 (re-solved on its knot intervals); declared_resolution == D + T by float hex, with
  T = |K - Q| formed by me from knot_K_08 and knot_Q_08 (float64), and D the instrument's knot_D_08; my own
  D' = max(abserr, delta1)/(1 - convergence_ratio) from the region's fields is compared with knot_D_08 by hex and
  reported (not a criterion); value kind 2 ("knots") with value == K by hex at m >= 5, value kind 1 ("quarters")
  with value == Q at 1 <= m <= 4. Holds iff every leaf passes. Tallied by knot band (1-4, 5-19, 20-59, 60+), kind
  and rtol.
- Outside the population: returned regions with knot_m_08 != -1 (re-solved) that are not in it, by trusted value
  and value kind; each also checked to declare D + T. Returned regions with knots_inside_08 == -1 (no list).
- Per call: my population count against the census's knots_08.n_returned_trusted_levin_over_knots; my count of
  re-solved returned leaves against knots_08.n_returned; calls given knots whose x_span is reversed.
- Descriptive: every knot check of the pickle's knots_08 record (returned or not), by kind, band of its m and rtol:
  checks, interval solves (n_vals) and checks at m >= 5 (the values), with the per-call sums compared with the
  result's num_knot_checks, num_knot_solves and num_knot_values.
"""
import hashlib, json, pickle, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

M = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var")
FIN = M / "levin-phase-floor-08/review/final"
RC = M / "runs/levin-phase-floor-08-census-20261202T184219"
SHA_C = "8817b441023af67303b99e2bddd43ddd44a857dea3372df6f3bccfc5324d5d22"


def band(m):
    return "1-4" if m <= 4 else "5-19" if m <= 19 else "20-59" if m <= 59 else "60+"


def hx(v):
    return float(v).hex()


def main():
    out = Path(sys.argv[1]); lim = int(sys.argv[2]) if len(sys.argv) > 2 else None
    ix = json.load(open(FIN / "index08.json")); assert ix["sha256"] == SHA_C
    f = open(RC / "checkpoint.jsonl", "rb"); P = {}
    C = Counter(); pop = defaultdict(Counter); outside = Counter(); fails = []; call_mis = []; rev = []
    acts = defaultdict(Counter); count_mis = []; dmine = Counter()
    for nu, key in enumerate(sorted(ix["units"])):
        if lim is not None and nu >= lim:
            break
        e = ix["units"][key]; f.seek(e[0]); raw = f.read(e[1])
        assert hashlib.sha256(raw).hexdigest() == e[2]
        d = json.loads(raw)["data"]; rt = d["rtol"]; C["units"] += 1
        if d["pickle"] not in P:
            P[d["pickle"]] = open(RC / d["pickle"], "rb")
        g = P[d["pickle"]]; g.seek(d["pickle_offset"]); rp = g.read(d["pickle_length"])
        assert hashlib.sha256(rp).hexdigest() == d["pickle_record_sha256"], key
        p = pickle.loads(rp)
        k8 = {kr["index"]: kr["checks"] for kr in p["knots_08"]}
        assert len(k8) == len(p["knots_08"]), key  # call indices run across calls and other_calls
        for kind_, lst, regs in (("group", d["calls"], p["regions"]), ("analytic", d["other_calls"], p["other_regions"])):
            rbi = {r["index"]: r for r in regs}
            assert len(rbi) == len(regs) == len(lst), (key, kind_)
            for c in lst:
                C["calls"] += 1
                lab = c["notify_label"]
                kd = "group" if kind_ == "group" else ("J" if lab.startswith("analytic J") else "Y" if lab.startswith("analytic Y") else "?")
                cls = f"{rt} {kd}"
                r = rbi[c["index"]]
                xs = [float.fromhex(v["hex"]) for v in c["x_span"]]
                if c.get("knots_supplied") and xs[0] > xs[1]:
                    rev.append([d["unit"], kd, c["index"]])
                typ, tr, ins, m8 = r["type"], r["trusted"], r["knots_inside_08"], r["knot_m_08"]
                C["regions"] += len(typ)
                C["regions_no_list"] += int((ins == -1).sum())
                inpop = (typ == 0) & (tr == 1) & (ins >= 1)
                n_pop = 0; n_res = 0
                for j in np.nonzero(inpop | (m8 != -1))[0].tolist():
                    K, Q, D = float(r["knot_K_08"][j]), float(r["knot_Q_08"][j]), float(r["knot_D_08"][j])
                    T = float(np.fabs(np.float64(K) - np.float64(Q)))
                    decl_ok = bool(m8[j] != -1) and hx(r["declared_resolution"][j]) == hx(D + T)
                    Dm = max(float(r["abserr"][j]), float(r["delta1"][j])) / (1.0 - float(r["convergence_ratio"][j]))
                    vk, val = int(r["value_kind"][j]), hx(r["value"][j])
                    n_res += bool(m8[j] != -1)
                    if inpop[j]:
                        n_pop += 1
                        m = int(ins[j]); b = band(m)
                        ok_m = int(m8[j]) == m
                        ok_v = (vk == 2 and val == hx(K)) if m >= 5 else (vk == 1 and val == hx(Q))
                        dmine[f"population D' {'==' if m8[j] != -1 and hx(Dm) == hx(D) else '!='} knot_D_08"] += 1
                        t = pop[f"{cls} {b}"]
                        t["leaves"] += 1; t["resolved"] += ok_m; t["declares"] += decl_ok; t["value_kind_ok"] += ok_v
                        if not (ok_m and decl_ok and ok_v):
                            fails.append([d["unit"], kd, c["index"], j, m, int(m8[j]), decl_ok, vk, ok_v])
                    else:
                        outside[f"{cls} trusted={int(tr[j])} type={int(typ[j])} value_kind={vk} declares_D+T={decl_ok}"] += 1
                        dmine[f"outside D' {'==' if hx(Dm) == hx(D) else '!='} knot_D_08"] += 1
                s8 = c["knots_08"]
                if n_pop != s8["n_returned_trusted_levin_over_knots"] or n_res != s8["n_returned"]:
                    call_mis.append([d["unit"], kd, c["index"], n_pop, s8["n_returned_trusted_levin_over_knots"], n_res,
                                     s8["n_returned"]])
                ch = k8[c["index"]]
                ms, nv = ch["m"].astype(int), ch["n_vals"].astype(int)
                a = acts[cls]
                a["calls"] += 1; a["acted_calls"] += len(ms) > 0
                for mm, vv in zip(ms.tolist(), nv.tolist()):
                    bb = acts[f"{cls} {band(mm)}"]
                    bb["checks"] += 1; bb["solves"] += vv; bb["values"] += mm >= 5
                if (len(ms), int(nv.sum()), int((ms >= 5).sum())) != (c["num_knot_checks"], c["num_knot_solves"], c["num_knot_values"]):
                    count_mis.append([d["unit"], kd, c["index"], len(ms), int(nv.sum()), int((ms >= 5).sum()),
                                      c["num_knot_checks"], c["num_knot_solves"], c["num_knot_values"]])
        if nu % 2000 == 0:
            print(nu, key, dict(C), flush=True)
    for g in P.values():
        g.close()
    tot = Counter()
    for t in pop.values():
        tot.update(t)
    res = dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), checkpoint_sha256=SHA_C,
               index_sha256=hashlib.sha256((FIN / "index08.json").read_bytes()).hexdigest(), limit=lim, counts=dict(C),
               X9=dict(population=dict(tot), by_class_band={k: dict(v) for k, v in sorted(pop.items())}, n_failures=len(fails),
                       failures=fails[:100], holds=not fails and tot["leaves"] == tot["resolved"] == tot["declares"] == tot["value_kind_ok"]),
               outside_population=dict(sorted(outside.items())), D_recomputed=dict(dmine),
               calls_count_mismatch_with_census_summary=call_mis[:100], n_calls_count_mismatch=len(call_mis),
               reversed_spans_given_knots=rev, acts={k: dict(v) for k, v in sorted(acts.items())},
               knots_08_checks_vs_result_counts_mismatch=count_mis[:100], n_knots_08_checks_vs_result_counts_mismatch=len(count_mis))
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "acts"}, indent=1)[:15000])


if __name__ == "__main__":
    main()
