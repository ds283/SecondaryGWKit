"""Final review (levin-phase-floor 08 Part C, §C.2; "prompt 08": copied from 07d's review final/scripts/z7.py, with 08's
census (my extract_08.jsonl) as the after and 07d's (07d's review's extract_07d.jsonl, read only) as the before, under the
keys "07d" and "07c" respectively, which below read "08" and "07d"; Z7 is X7).

07d's text: my own re-score of Z7, and rows' total_converged against 07c's
(descriptive). Read only but for OUT_JSON. Written for 07d after 07c's review final/scripts/y7_conv.py ("prompt 07d":
07d's census is the after, 07c's the before; the population as 07c's review built it).

usage: python -I -B z7.py OUT_JSON

Inputs: my final/extract_07d.jsonl; 07c's review's extract_07c.jsonl and extract_07.jsonl (read only, SHA-256 asserted
against 07c's review final/sha256.txt).
- Z7: population = 07's calls with guard_07.locates or .guards (either rtol), paired across rtols by (row, kind, index),
  x_span asserted equal across the pair at 07d; r_g = |v_7 - v_8| / e_7 at 07d, exact Fractions from hex; also at 07c.
  Holds iff every pair has r_g <= 1 or a member unconverged at 07d.
"""
import hashlib, json, sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

M = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var")
EX = {"07d": (M / "levin-phase-floor-08/review/final/extract_08.jsonl", None),  # prompt 08: 08's census, keyed "07d"
      "07c": (M / "levin-phase-floor-07d/review/final/extract_07d.jsonl",  # prompt 08: 07d's census, keyed "07c"
              "4515eb511192afe9f4826dc6741ebeab29f3d16aec86fb89870cf96bcdceef82"),
      "07": (M / "levin-phase-floor-07c/review/final/extract_07.jsonl",
             "71c18d73c861a0ccd38b36cdc56fad2b00aead987a8a025145ab39f5c57c0554")}
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
fh = lambda h: Fraction(float.fromhex(h))


def load(which):
    p, want = EX[which]
    h = sha(p)
    assert want is None or h == want, which
    out = {}
    with open(p) as f:
        hd = json.loads(f.readline())
        assert hd["header"] and hd["census"] == {"07d": "08", "07c": "07d"}.get(which, which)  # prompt 08
        for l in f:
            d = json.loads(l)
            d["c"] = {(c["kind"], c["index"]): c for c in d["calls"]}
            assert len(d["c"]) == len(d["calls"])
            out[d["key"]] = d
    return out, h


def main():
    out = Path(sys.argv[1])
    D, S = {}, {}
    for w in EX:
        D[w], S[w] = load(w)
    keys = set(D["07d"])
    assert all(set(D[w]) == keys for w in D)
    pop = {}; rows = Counter(); rows_list = {"lost": [], "gained": []}
    for k in sorted(keys):
        d_, c_, s_ = D["07d"][k], D["07c"][k], D["07"][k]
        rt = d_["rtol"]
        assert set(d_["c"]) == set(c_["c"]) == set(s_["c"])
        for ck, cd in d_["c"].items():
            assert cd["label"] == c_["c"][ck]["label"] == s_["c"][ck]["label"]
            c7 = s_["c"][ck]
            if c7["locates"] or c7["guards"]:
                pop.setdefault((d_["row"], ck[0], ck[1]), {})[rt] = (cd, c_["c"][ck])
        tx, ty = bool(c_["total_converged"]), bool(d_["total_converged"])
        rows[f"{rt} {tx}->{ty}"] += 1
        if tx != ty:
            rows_list["lost" if tx else "gained"].append(k)
    z7 = []; unpaired = []
    for (row, kd, i), d in sorted(pop.items()):
        if set(d) != {"1e-7", "1e-8"}:
            unpaired.append((row, kd, i)); continue
        (d7, c7), (d8, c8) = d["1e-7"], d["1e-8"]
        assert json.dumps(d7["x_span"]) == json.dumps(d8["x_span"])
        rg = lambda u, v: abs(fh(u["value"]) - fh(v["value"])) / fh(u["abserr"])
        z7.append(dict(row=row, kind=kd, index=i, rg_d=float(rg(d7, d8)), rg_c=float(rg(c7, c8)), rg_d_gt1=rg(d7, d8) > 1,
                       conv=[d7["converged"], d8["converged"]], conv_07c=[c7["converged"], c8["converged"]],
                       cc_solves=[d7["num_knot_checks"], d8["num_knot_checks"]]))  # prompt 08: knot checks
    fail = [x for x in z7 if x["rg_d_gt1"] and x["conv"][0] and x["conv"][1]]
    res = dict(script_sha256=sha(__file__), extracts_sha256=S,
               Z7=dict(n_pairs=len(z7), unpaired=unpaired, n_rg_le1=sum(not x["rg_d_gt1"] for x in z7),
                       gt1=[x for x in z7 if x["rg_d_gt1"]], gt1_07c=[x for x in z7 if x["rg_c"] > 1],
                       max_rg=max(z7, key=lambda x: x["rg_d"]), top5=sorted(z7, key=lambda x: -x["rg_d"])[:5],
                       n_untouched_both=sum(x["cc_solves"] == [0, 0] for x in z7),
                       failures=fail, holds=not fail),
               rows_total_converged_07c_to_07d=dict(rows), rows_lists=rows_list)
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:12000])


if __name__ == "__main__":
    main()
