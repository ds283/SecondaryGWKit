"""Summarise k_own_error.jsonl (the orchestrator's reader at 08 Part A's stop): K's own error against VKDV's declaration.

Usage: python k_own_error_summary.py k_own_error.jsonl
A leaf is decided where its reference is settled and |te_K| > 2 eps_ref. A call's request is max(atol, rtol |value|).
"""

import json
import statistics as st
import sys

L = [json.loads(x) for x in open(sys.argv[1])]
lv = [x for x in L if x["kind"] == "leaf"]
cl = [x for x in L if x["kind"] == "call"]


def mmm(v):
    v = sorted(v)
    return f"min {v[0]:.3g} median {st.median(v):.3g} max {v[-1]:.3g}" if v else "none"


decl = lambda x: x["D"] + x["dS"]  # noqa: E731
print(f"calls {len(cl)}, acted leaves {len(lv)}")
print(f"K reproduced by hex {sum(x['repro_K'] for x in lv)}; declaration D + |K-Q| reproduced by hex "
      f"{sum(x['repro_decl'] for x in lv)}")
print(f"E_res / (D + |K-Q|): {mmm([x['E_res'] / decl(x) for x in lv])}; E_res > D + |K-Q| on "
      f"{sum(x['E_res'] > decl(x) for x in lv)}")
print(f"E_floor summed over all leaves: {sum(x['E_floor'] for x in lv)}")
st_ = [x for x in lv if x.get("settled")]
dec = [x for x in st_ if abs(x["te_K"]) > 2 * x["eps"]]
print(f"matched to Part A's B-M carrier records {sum(1 for x in lv if x.get('bm_match'))}, K equal there "
      f"{sum(1 for x in lv if x.get('bm_K_equal'))}, settled {len(st_)}, decided {len(dec)}")
print(f"decided: |te_K| / (D + |K-Q|): {mmm([abs(x['te_K']) / decl(x) for x in dec])}")
print(f"decided: |te_K| / |K-Q|: {mmm([abs(x['te_K']) / x['dS'] for x in dec if x['dS']])}")
print(f"decided: |te_K| / E_res: {mmm([abs(x['te_K']) / x['E_res'] for x in dec if x['E_res']])}")
print(f"settled, |te_K| > D + |K-Q| + eps: {sum(abs(x['te_K']) > decl(x) + x['eps'] for x in st_)}")
print(f"settled, |te_K| > E_res + eps: {sum(abs(x['te_K']) > x['E_res'] + x['eps'] for x in st_)}")
r0 = [x["abserr"] / max(x["atol"], x["rtol"] * abs(x["value"])) for x in cl]
r1 = [(x["abserr"] + x["sum_E_res"]) / max(x["atol"], x["rtol"] * abs(x["value"])) for x in cl]
print(f"calls: abserr / request {mmm(r0)}; (abserr + sum E_res) / request {mmm(r1)}; crossing 1: "
      f"{sum(a <= 1 < b for a, b in zip(r0, r1))}")
print(f"calls: sum E_res / abserr {mmm([x['sum_E_res'] / x['abserr'] for x in cl])}")
print(f"calls not reproduced: {sum(x['n_not_reproduced'] for x in cl)}")
