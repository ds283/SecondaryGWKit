"""Orchestrator's own check of diag5 (levin-phase-floor 07d), reference-free and independent of the diag5 agent's scripts.
Read only but for OUT_JSON.

usage: python -I -B diag5_own.py OUT_JSON

From the two census records only (07d's and 07c's checkpoints, lines and pickle records SHA-256 checked through the
review's indexes), for each of the five calls and the control:
1. The value is the sum of the returned leaves' values (exact Fraction sum against the record's value, by how much).
2. Leaves with the same (start, end) and the same value bits at both codes are "common"; the rest "differing".
   v07d - v07c (exact) must equal sum(differing 07d) - sum(differing 07c), up to the two roundings of item 1.
3. The agent's carrying leaf (by its start's hex): its type, depth, trusted, budget_err, r (convergence_ratio); the other
   code's leaves tiling exactly its span (count, depths); and its value minus the exact sum of those leaves, over
   (v_this - v_other). The honest code's leaves over the span stand for the truth there, to that code's abserr; so the
   ratio is the carrying leaf's share of the move between the codes, and |value - sum| / budget_err is its true error over
   its declaration to within the other code's declarations over the span (also given).
"""
import hashlib, json, pickle, sys
from fractions import Fraction as F
from pathlib import Path

M = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var")
SRC = {"07d": (M / "levin-phase-floor-07d/review/final/index07d.json", M / "runs/levin-phase-floor-07d-census-20261125T131837",
               "529ed91551678714ef289545804fcda09209a7b4cd51141acd955dbe577db215"),
       "07c": (M / "levin-phase-floor-07c/review/final/index07c.json", M / "runs/levin-phase-floor-07c-census-20261119T201419",
               "33d94ce21077cd23f29da65ef967b64676db6722c081b999946bbc91c822a38e")}
# (census key, group index, the code whose leaf carries the error, the carrying leaf's start as the agent gives it)
CALLS = [("0-33853@1e-8", 4, "07d", "0x1.34160a3e0d67fp+4"), ("0-12591@1e-8", 5, "07d", "0x1.2e0171c6b800ep+4"),
         ("3-37337@1e-8", 1, "07d", "0x1.67dd1ce098de2p+4"), ("0-12977@1e-7", 3, "07d", "0x1.28d3a3cb6f6e2p+4"),
         ("0-33699@1e-8", 4, "07d", "0x1.5dba5cade640ep+4"), ("3-13905@1e-8", 2, "07c", "0x1.12ac7cc4bf439p+4")]
IX = {w: json.load(open(s[0])) for w, s in SRC.items()}
for w, s in SRC.items():
    assert IX[w]["sha256"] == s[2]


def unit(w, key):
    e = IX[w]["units"][key]
    with open(SRC[w][1] / "checkpoint.jsonl", "rb") as f:
        f.seek(e[0]); raw = f.read(e[1])
    assert hashlib.sha256(raw).hexdigest() == e[2]
    d = json.loads(raw)["data"]
    with open(SRC[w][1] / d["pickle"], "rb") as g:
        g.seek(d["pickle_offset"]); rp = g.read(d["pickle_length"])
    assert hashlib.sha256(rp).hexdigest() == d["pickle_record_sha256"]
    return d, pickle.loads(rp)


def leaves(w, key, i):
    d, p = unit(w, key)
    c = [x for x in d["calls"] if x["index"] == i][0]
    r = [x for x in p["regions"] if x["index"] == i][0]
    L = [dict(a=float(r["start"][k]), b=float(r["end"][k]), v=float(r["value"][k]), type=int(r["type"][k]),
              depth=int(r["depth"][k]), trusted=int(r["trusted"][k]), be=float(r["budget_err"][k]),
              rr=float(r["convergence_ratio"][k])) for k in range(len(r["start"]))]
    return float.fromhex(c["value"]["hex"]), float.fromhex(c["abserr"]["hex"]), c["converged"], L


res = []
for key, i, who, s_hex in CALLS:
    X = {w: leaves(w, key, i) for w in ("07d", "07c")}
    sig = {w: {(l["a"].hex(), l["b"].hex(), l["v"].hex()) for l in X[w][3]} for w in X}
    common = sig["07d"] & sig["07c"]
    out = dict(call=f"{key} #{i}")
    for w in X:
        v, ab, conv, L = X[w]
        out[f"value_{w}"] = v.hex(); out[f"abserr_{w}"] = ab; out[f"converged_{w}"] = conv; out[f"n_{w}"] = len(L)
        out[f"sum_minus_value_{w}"] = float(sum((F(l["v"]) for l in L), F(0)) - F(v))
        out[f"n_differing_{w}"] = sum((l["a"].hex(), l["b"].hex(), l["v"].hex()) not in common for l in L)
    dsum = {w: sum((F(l["v"]) for l in X[w][3] if (l["a"].hex(), l["b"].hex(), l["v"].hex()) not in common), F(0)) for w in X}
    dv = F(X["07d"][0]) - F(X["07c"][0])
    out["dv_07d_minus_07c"] = float(dv)
    out["dissection_residual"] = float(dv - (dsum["07d"] - dsum["07c"]))
    other = "07c" if who == "07d" else "07d"
    s = float.fromhex(s_hex)
    car = [l for l in X[who][3] if l["a"] == s]
    assert len(car) == 1, (key, len(car))
    car = car[0]
    tile = [l for l in X[other][3] if l["a"] >= car["a"] and l["b"] <= car["b"]]
    tiled = min(l["a"] for l in tile) == car["a"] and max(l["b"] for l in tile) == car["b"] and \
        sum((F(l["b"]) - F(l["a"]) for l in tile), F(0)) == F(car["b"]) - F(car["a"])
    move = F(car["v"]) - sum((F(l["v"]) for l in tile), F(0))
    mv_call = F(X[who][0]) - F(X[other][0])
    out["carrier"] = dict(code=who, start=s_hex, end=car["b"].hex(), type="Levin" if car["type"] == 0 else "CC",
                          depth=car["depth"], trusted=car["trusted"], budget_err=car["be"], r=car["rr"],
                          other_code_leaves=len(tile), other_depths=sorted({l["depth"] for l in tile}),
                          other_tiles_exactly=tiled, move=float(move), share_of_call_move=float(move / mv_call),
                          move_over_budget_err=float(abs(move) / F(car["be"])),
                          other_sum_budget_err=float(sum((F(l["be"]) for l in tile), F(0))))
    res.append(out)
    c = out["carrier"]
    print(f"{out['call']:15} n07d/07c {out['n_07d']}/{out['n_07c']} sum-value {out['sum_minus_value_07d']:.2g}/"
          f"{out['sum_minus_value_07c']:.2g} dissect-resid {out['dissection_residual']:.2g} (dv {out['dv_07d_minus_07c']:.4g}) | "
          f"{c['code']} {c['type']} d{c['depth']} tr{c['trusted']} r {c['r']:.3f} be {c['budget_err']:.4g} | other {c['other_code_leaves']} "
          f"d{c['other_depths']} tiles {c['other_tiles_exactly']} | share {c['share_of_call_move']:.4f} |move|/be {c['move_over_budget_err']:.3g} "
          f"other be {c['other_sum_budget_err']:.3g}")
Path(sys.argv[1]).write_text(json.dumps(dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                             calls=res), indent=1))
