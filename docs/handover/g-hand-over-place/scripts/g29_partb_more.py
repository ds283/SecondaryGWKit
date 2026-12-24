"""
handover prompt 29, Part B: the readings that g29_tables.py does not make, from the same saved cells: storage depth (D7), the join, density, the
lowest row, T's place, and the tests of terms.md section E.   python -B g29_partb_more.py CELLS_DIR TABLES.json OUT.json
Percentiles are over k unless said. All errors are over the envelope A.
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np

import g29_read as R
import g29_tables as T

warnings.simplefilter("ignore")
src, tab, dst = map(Path, sys.argv[1:4])
tables = json.loads(tab.read_text())
OUT = {}
q = lambda v: "none" if not len(v) else f"median {np.nanmedian(v):.1e} largest {np.nanmax(v):.1e}"


def worst(v, m):
    v = np.where(m, v, np.nan)
    return float(np.nanmax(v)) if np.isfinite(v).any() else None


def cell(d):
    z, N, src_ = np.array(d["mid"]["z"]), np.array(d["mid"]["N"]), np.array(d["src"])
    E = R.errors(d)
    low = len(d["rows"]) - 1
    by = {(e["row"], a): e for e in E for a in e["arrangements"]}
    o = dict(k=d["k_inv"], storage=[], join=[], density=[], types={})
    for (r, a), e in by.items():
        if r != low:
            o["types"].setdefault(a, {}).setdefault(e["type"], 0)
            o["types"][a][e["type"]] += 1
    names = [(f"joined({n:g})", "N") for n in T.JOINED] + [(f"shifted({n:g})", "N+3") for n in T.SHIFTED]
    for name, st in names:
        for r in range(low):
            e, f = by.get((r, f"{name}/{st}")), by.get((r, f"{name}/6"))
            if e is None or f is None or e is f:
                continue
            zr = d["rows"][r]["z"]
            on = z > zr
            m = on & T.away_mask(d, zr, True) & T.away_mask(d, zr, False)
            c = f["cross"]
            above = on & (z >= c) if c is not None else on & False
            i = int(np.argmin(np.where(above, z, np.inf))) if above.any() else None
            rec = dict(name=name, row=r, N_r=d["rows"][r]["N"], types=(e["type"], f["type"]), cross_N=float(np.interp(-np.log(c), -np.log(z), N)) if c else None,
                       plain=(worst(R.consumed(e), on), worst(R.consumed(f), on)), away=(worst(R.consumed(e), m), worst(R.consumed(f), m)),
                       above=(worst(R.consumed(e), above & m), worst(R.consumed(f), above & m)))
            if i is not None and f["num"] is not None and f.get("rep") is not None:
                rec["side"] = (float(f["num"][i]), float(f["rep"][i]))  # numerical, phase, at the scored midpoint next above the crossover
            o["storage"].append(rec)
    H = d["head"]["zN"]
    for j in d["join"]:
        name = j["arrangement"]
        if name.startswith("joined"):
            n = float(name[7:-1])
            zN = H[str(float(n))]
            pr = [r for r in range(low) if d["rows"][r]["z"] < zN]  # the phase rows, shallowest first
            r = pr[0]
            zr = d["rows"][r]["z"]
            few = int(((src_ < zN) & (src_ >= zr)).sum())
            e = by[(r, f"{name}/N")]
            m = (z > zr) & T.away_mask(d, zr, True)
            near = m & (np.abs(np.log(z / zN)) < 0.1)
            st = [x for x in j["rows"] if x["row"] != low]
            g = lambda a, b: max((max(abs(x["lnA"][a] - x["lnA"][b]), abs(R.wrap(x["th"][a] - x["th"][b]))) for x in st), default=None)
            o["join"].append(dict(N=n, few=few, step=g(0, 2), step_tight=g(1, 2), seed=float(np.hypot(*j["seed_error"])), rep_row=worst(e["rep"], m), rep_near=worst(e["rep"], near),
                                  declared=any(abs(np.log1p(zN) - u) < 0.2 for u in d["head"]["u_points"])))
    zq, iq = np.array(d["quarter"]["z"]), np.array(d["quarter"]["i"])
    dd = dict(mid=dict(z=zq, i=iq, N=d["quarter"]["N"]), src=d["src"], head=d["head"])
    for b in d["density"]:
        rr = d["refq"][str(b["row"])]
        zr = d["rows"][b["row"]]["z"]
        for side, key in (("num", "num"), ("rep", "G")):
            if b["type"] != b["type"] or b["coarse"].get(key) is None or b["fine"].get(key) is None or b["type"] not in ("numeric", "WKB"):
                continue
            m = (zq > zr) & T.away_mask(dd, zr, side == "rep")
            x, y = (worst(np.abs(b[s][key] - rr["G"]) / rr["A"], m) for s in ("coarse", "fine"))
            if x is not None and y is not None:
                o["density"].append(dict(place=b["place"], side=side, N_r=d["rows"][b["row"]]["N"], coarse=x, fine=y))
    return o


cells = {}
for p in sorted(src.glob("*.json")):
    d = R.load(p)
    cells.setdefault(d["model"], []).append(cell(d))
for model, cs in cells.items():
    cs.sort(key=lambda c: c["k"])
    print(f"\n######## {model}, {len(cs)} k")
    tc = {float(k): v for k, v in tables["cells"][model].items()}
    ok = T.judged(tc)
    S = [dict(r, k=c["k"]) for c in cs for r in c["storage"]]
    core = sum(len(tc[c["k"]]["joined(0)/N"]) > 0 for c in cs)
    print("## 1. mixed core rows, summed over k (terms.md E.1)")
    for a in [f"joined({n:g})/{s}" for s in ("N", "6") for n in T.JOINED] + [f"shifted({n:g})/{s}" for s in ("N+3", "6") for n in T.SHIFTED] + ["today/6"]:
        t = {x: sum(c["types"][a].get(x, 0) for c in cs) for x in ("numeric", "mixed", "WKB", "fail")}
        print("  ", a, t)
    print("## 2. storage depth: rows where storing to 6 changes the row. worst consumed error in the row, away reading: stored to N | stored to 6; rows where 6 is >2x worse / >2x better / within 2x; at the crossover, numerical | phase")
    for name in dict.fromkeys(r["name"] for r in S):
        s = [r for r in S if r["name"] == name]
        A = np.array([r["away"] if None not in r["away"] else (np.nan, np.nan) for r in s], float)
        P = np.array([r["plain"] for r in s], float)
        X = np.array([r["side"] for r in s if "side" in r], float)
        U = np.array([r["above"] if None not in r["above"] else (np.nan, np.nan) for r in s], float)
        rat = A[:, 1] / A[:, 0]
        print(f"   {name:13s} rows {len(s):4d} | {q(A[:,0])} | {q(A[:,1])} | {int((rat>2).sum())} / {int((rat<.5).sum())} / {int(((rat<=2)&(rat>=.5)).sum())} ({int(np.isnan(rat).sum())} unread) | plain {q(P[:,0])} | {q(P[:,1])} | above the crossover {q(U[:,0])} | {q(U[:,1])} | at it {q(X[:,0]) if len(X) else '-'} | {q(X[:,1]) if len(X) else '-'}")
    print("## 3. the join, joined(N)/N: k with < 5 sources in the shallowest phase row below z_eN, against the rest")
    for n in T.JOINED:
        j = [x for c in cs for x in c["join"] if x["N"] == n]
        for lab, s in (("<5", [x for x in j if x["few"] < 5]), (">=5", [x for x in j if x["few"] >= 5])):
            if s:
                f = lambda key: q(np.array([x[key] for x in s if x[key] is not None], float))
                print(f"   N={n:5g} {lab:4s} {len(s):2d} k: step {f('step')}; with the tight seed {f('step_tight')}; seed's own error {f('seed')}; consumer on that row {f('rep_row')}; beside z_eN {f('rep_near')}")
    print("## 4. density: the factor by which halving the interval lowers a row's worst error, where it is above 1e-6 (numerical) or at all (phase)")
    for place in dict.fromkeys(x["place"] for c in cs for x in c["density"]):
        for side in ("num", "rep"):
            v = [x for c in cs for x in c["density"] if x["place"] == place and x["side"] == side]
            hi = np.array([x["coarse"] / x["fine"] for x in v if x["coarse"] > (1e-6 if side == "num" else 0)])
            if len(hi):
                print(f"   {place:13s} {side}: {len(hi)} rows, median factor {np.median(hi):.1f}, 10-90% {np.percentile(hi,10):.1f} to {np.percentile(hi,90):.1f}; coarse {q([x['coarse'] for x in v])}; fine {q([x['fine'] for x in v])}")
    print("## 5. picks with the lowest row in; T's place")
    for st in ("N", "6"):
        for lab, use in (("away", [k for k in tc if ok[k]]), ):
            names = [f"joined({n:g})/{st}" for n in T.JOINED]
            g = lambda n, e: np.array([T.V(tc[k][n]["away"][e]) for k in use])
            L = {n: np.array([T.V(tc[k][n]["lowest_rep"]) for k in use]) for n in names}
            cons = {n: np.fmax(g(n, "E_cons"), L[n]) for n in names}
            print("  ", st, "with the lowest row: median", T.least(names, lambda n: np.nanmedian(cons[n])), "largest", T.least(names, lambda n: np.nanmax(cons[n])))
            rr = {n: np.nanmedian(np.fmax(g(n, "E_rep"), L[n])) / np.nanmedian(g(n, "E_num")) for n in names}
            print("     crossing ratio E_rep/E_num:", {n: round(float(v), 2) for n, v in rr.items()})
            c0 = {n: g(n, "E_cons") for n in names}
            a = f"joined(1.5)/{st}"
            med, big = min(np.nanmedian(v) for v in c0.values()), min(np.nanmax(v) for v in c0.values())
            print(f"     N=1.5: median E_cons {np.nanmedian(c0[a]):.2e}, {np.nanmedian(c0[a])/med:.1f} times the least; largest {np.nanmax(c0[a]):.2e}, {np.nanmax(c0[a])/big:.1f} times the least")
            cr = []
            for k in use:
                e = [T.V(tc[k][n]["away"]["E_rep"]) <= T.V(tc[k][n]["away"]["E_num"]) for n in names]
                i = len(e)
                while i and e[i - 1]:
                    i -= 1
                cr.append(T.JOINED[i] if i < len(e) else np.inf)
            print("     per k, the shallowest N from which E_rep <= E_num at every deeper N:", {float(a): int(b) for a, b in zip(*np.unique(cr, return_counts=True))})
    print("## 6. E_rep's trend in N (away, joined/N): median over k at each N, and the median over k of the sd of ln E_rep over N")
    M = np.array([[T.V(tc[k][f"joined({n:g})/N"]["away"]["E_rep"]) for n in T.JOINED] for k in tc if ok[k]])
    print("  ", dict(zip(T.JOINED, [f"{v:.1e}" for v in np.nanmedian(M, 0)])), f"sd {np.nanmedian(np.nanstd(np.log(M), 1)):.2f}")
    print("## 7. the solver-side reference: largest own error over all cells, core rows to N=6:", end=" ")
    OUT[model] = cs
own = []
for p in sorted(src.glob("*.json")):
    d = R.load(p)
    for e in R.errors(d):
        r = e["row"]
        if d["rows"][r]["N"] < 6.5:
            own.append((float(np.nanmax(np.where(e["z"] > d["rows"][r]["z"], e["ref_own"], np.nan))), d["model"], d["k_inv"], d["rows"][r]["N"]))
print("\nreference's own error, rows to N = 6.5, largest:", max(own), "median over rows", np.median([o[0] for o in own]))
dst.write_text(json.dumps(OUT))
