"""
handover prompt 29a, Part A: every figure of Q1 to Q6 from the kept cells, by state/terms.md sections A and B. Nothing is solved again.

    python -B a29a_tables.py CELLS_DIR OUT_DIR
Writes tables_partA.md and summary_partA.json.
"""

import json
import sys
from collections import Counter
from math import log, log1p
from pathlib import Path
from statistics import median

import h29a_common as H
import numpy as np

H.seam("LambdaCDM")
from d28a_tables_a import highest, label_points, quantities  # noqa: E402

CELLS, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OLD = H.REPO / "var/runs/handover-28a-place-prod-20261220T234518/cells"
QCDS = ("QCD_Consistent", "QCD_Cosmology")
E = ("num_T", "num_dT", "rep_T", "rep_dT")
L_, S = [], {}


def out(t=""):
    L_.append(t)


def e(v, n=3):
    return "-" if v is None else f"{v:.{n}g}"


def table(head, rows):
    out("| " + " | ".join(head) + " |")
    out("|" + "---|" * len(head))
    for r in rows:
        out("| " + " | ".join(map(str, r)) + " |")
    out()


def load(d, names):
    got = {}
    for m, pat in names.items():
        got[m] = sorted((json.loads(f.read_text()) for f in Path(d).glob(f"{pat}__*.json")), key=lambda c: c["k_inv_Mpc"])
    return got


def split_points(c):
    """(28a's 24 points by label, the fine scan's points by depth)."""
    fine = set(c.get("added_29a", {}).get("fine", []))
    a = dict(c, points=[p for p in c["points"] if p.get("N_fixed") not in fine])
    return label_points(a), {p["N_fixed"]: p for p in c["points"] if p.get("N_fixed") in fine}


def summarise(Ps, Qs):
    """Per label: medians and largest over k, the bar, the sign of omega^2."""
    labels = sorted({l for Q in Qs for l in Q}, key=lambda l: median(Q[l]["N"] for Q in Qs if l in Q))
    M = {}
    for l in labels:
        qq = [Q[l] for Q in Qs if l in Q and "S" in Q[l]]
        M[l] = {x: median(q[x] for q in qq) for x in (*E, "f", "S", "S_f", "N", "x_T")}
        M[l].update({x + "_max": max(q[x] for q in qq) for x in (*E, "f", "S", "S_f")})
        M[l].update(n=len(qq), both=sum(q["holds"] for q in qq), holds_T=sum(q["holds_T"] for q in qq), holds_dT=sum(q["holds_dT"] for q in qq), refused=sum(P[l]["compute_checks"]["compute_would_refuse"] for P in Ps if l in P))
    return labels, M


def criteria(L, M):
    """28a's d28a_tables_a.py, section A.6, word for word in its logic."""
    a = next((l for l in L if M[l]["both"] >= M["max#2"]["both"]), None)
    b = min(L, key=lambda l: (M[l]["S"], L.index(l)))
    c = min(L, key=lambda l: (M[l]["S_f"], L.index(l)))
    ok = [M[l]["rep_T"] <= M[l]["num_T"] and M[l]["rep_dT"] <= M[l]["num_dT"] for l in L]
    d = next((L[i] for i in range(len(L)) if all(ok[i:])), None)
    return {"Q8-a": a, "Q8-b": b, "Q8-c": c, "Q8-d": d, "shallowest_ok": next((L[i] for i in range(len(L)) if ok[i]), None)}


C = load(CELLS, {m: m for m in H.MODELS})
S["cells"] = {m: dict(n=len(v), ok=sum(c["status"] == "ok" for c in v)) for m, v in C.items()}
bad = [(m, c["k_inv_Mpc"], c["status"]) for m in C for c in C[m] if c["status"] != "ok"]
if bad:
    out(f"NOT OK: {bad}")
    C = {m: [c for c in v if c["status"] == "ok"] for m, v in C.items()}
PF = {m: [split_points(c) for c in v] for m, v in C.items()}
P = {m: [x[0] for x in v] for m, v in PF.items()}
FINE = {m: [x[1] for x in v] for m, v in PF.items()}
Q = {m: [{l: quantities(p) for l, p in c.items()} for c in v] for m, v in P.items()}
KS = {m: [c["k_inv_Mpc"] for c in v] for m, v in C.items()}

out("# Part A, the tables")
out()
out("## 1. The controls")
out()
S["controls"] = {m: dict(numeric_T_stop_bit_for_bit=sum(c["control"]["bit_for_bit"] for c in C[m]), cells=len(C[m]), T_solves_at_top={t: sum(c["tops"][t]["status"] == "ok" for c in C[m]) for t in ("2", "1", "0")}, points=[min(len(c["points"]) for c in C[m]), max(len(c["points"]) for c in C[m])]) for m in C}
for m, v in S["controls"].items():
    out(f"- {m}: {v}")
out()

# 2. each side against depth
S["by_label"], S["criteria"] = {}, {}
LAB = {}
for m in C:
    LAB[m], S["by_label"][m] = summarise(P[m], Q[m])
    M = S["by_label"][m]
    out(f"## 2. {m}: each side against depth ({len(C[m])} k)")
    out()
    table(["label", "k", "N", "x_T", "E_num^T", "E_num^dT", "E_rep^T", "E_rep^dT", "E_f", "S", "S_f", "bar holds, both", "k refused (omega^2 < 0)"],
          [[l, M[l]["n"], e(M[l]["N"]), e(M[l]["x_T"])] + [f"{e(M[l][x])} ({e(M[l][x + '_max'], 2)})" for x in (*E, "f", "S", "S_f")] + [M[l]["both"], M[l]["refused"]] for l in LAB[m]])  # fmt: skip
    out("Each entry: the median over k (the largest).")
    out()
    if "max#2" in M:
        S["criteria"][m] = criteria(LAB[m], M)

# 3. criteria, cost at 1.5, flatness, gain
out("## 3. The criteria's picks, and what 1.5 costs against each (terms.md B.1)")
out()
S["cost"] = {}
rows = []
for m in QCDS:
    M = S["by_label"][m]
    for name in ("Q8-a", "Q8-b", "Q8-c", "Q8-d"):
        l = S["criteria"][m][name]
        if l is None:
            rows.append([name, m, "not established"] + ["-"] * 9)
            continue
        ratio = {x: [q["N=1.5"][x] / q[l][x] for q in Q[m] if l in q and "S" in q[l]] for x in ("S", "S_f")}
        v = S["cost"][f"{m}|{name}"] = dict(pick=l, N=M[l]["N"], refused=M[l]["refused"], S_median=M["N=1.5"]["S"] / M[l]["S"], S_largest=M["N=1.5"]["S_max"] / M[l]["S_max"], S_worst_k=max(ratio["S"]), Sf_median=M["N=1.5"]["S_f"] / M[l]["S_f"], Sf_largest=M["N=1.5"]["S_f_max"] / M[l]["S_f_max"], Sf_worst_k=max(ratio["S_f"]), k_1p5_worse=sum(x > 1 for x in ratio["S"]))
        rows.append([name, m, l, e(v["N"]), v["refused"], e(M[l]["S"]), e(M[l]["S_f"])] + [e(v[x]) for x in ("S_median", "S_largest", "S_worst_k", "Sf_median", "Sf_largest", "Sf_worst_k")])
table(["criterion", "cosmology", "pick", "N", "k refused", "S at the pick", "S_f at the pick", "S at 1.5 / pick: medians", "largest", "worst k", "S_f: medians", "largest", "worst k"], rows)
S["flat"] = {}
for m in QCDS:
    M = S["by_label"][m]
    for x in ("S", "S_f"):
        b = min(M[l][x] for l in LAB[m])
        S["flat"][f"{m}|{x}"] = f = {str(t): [l for l in LAB[m] if M[l][x] <= t * b] for t in (1.001, 1.1, 2)}
        out(f"- {m}, median {x}: least {e(b, 7)}; 1.5 is {e(M['N=1.5'][x], 7)}; within 10 %: {', '.join(f['1.1'])}; within a factor 2: {', '.join(f['2'])}.")
out()
S["candidates"] = sorted({S["criteria"]["QCD_Consistent"][n] for n in ("Q8-a", "Q8-b", "Q8-c", "Q8-d")} - {None, "N=1.5"})
S["candidates_allowed"] = [l for l in S["candidates"] if S["by_label"]["QCD_Consistent"][l]["refused"] == 0]
out(f"Picks other than 1.5 on QCD_Consistent: {S['candidates']}; allowed by production's constructor at every k: {S['candidates_allowed']}.")
out()
out("The gain from today's stop to 1.5 (median over k, then largest over largest):")
out()
S["gain"] = {m: {x: [S["by_label"][m]["max#2"][x] / S["by_label"][m]["N=1.5"][x], S["by_label"][m]["max#2"][x + "_max"] / S["by_label"][m]["N=1.5"][x + "_max"]] for x in (*E, "f", "S", "S_f")} for m in QCDS}
table(["cosmology", *E, "E_f", "S", "S_f"], [[m] + [f"{e(a)}; {e(b)}" for a, b in S["gain"][m].values()] for m in QCDS])
S["sets_S"] = {}
for m in QCDS:
    for l in ("max#2", "N=1.5"):
        S["sets_S"][f"{m}|{l}"] = dict(Counter(max(E, key=lambda x: q[l][x]) for q in Q[m]))
out(f"Which error sets S, over the k: {S['sets_S']}")
out()

# 4. Q3
out("## 4. The place between two nodes (Q3)")
out()
S["fine"] = {}
rows = []
for m in QCDS:
    for which in ("interval", "scan"):
        for x in ("rep_T", "rep_dT", "num_T", "num_dT", "f", "S", "S_f"):
            sp, rank, rel = [], [], []
            for c, f, q in zip(C[m], FINE[m], Q[m]):
                I = c["added_29a"]["interval_of_1p5"]
                inside = [p for p in f.values() if I["z_below"] < p["z"] < I["z_above"]] if which == "interval" else [p for n, p in f.items() if not (I["z_below"] < p["z"] < I["z_above"])] + [P[m][C[m].index(c)][l] for l in ("N=1.25", "N=1.5", "N=1.75")]
                v = [quantities(p)[x] for p in inside]
                sp.append(max(v) / min(v))
                if which == "scan":
                    mine = q["N=1.5"][x]
                    rank.append(sum(y < mine for y in v) / (len(v) - 1))
                    rel.append(mine / median(v))
            r = S["fine"][f"{m}|{which}|{x}"] = dict(points=len(v), spread_median=median(sp), spread_largest=max(sp), k_of_largest=KS[m][int(np.argmax(sp))], k_above_2=sum(y > 2 for y in sp), rank_median=median(rank) if rank else None, to_median=[min(rel), median(rel), max(rel)] if rel else None)
            rows.append([m, which, x, r["points"], e(r["spread_median"]), f"{e(r['spread_largest'])} (k = {e(r['k_of_largest'])})", r["k_above_2"], e(r["rank_median"]), " / ".join(map(e, r["to_median"])) if rel else "-"])
table(["cosmology", "over", "error", "points", "largest/least at one k: median", "largest", "k above 2", "1.5's rank, 0 = least", "1.5 / the scan's median: least, median, largest"], rows)
S["intervals_in_scan"] = {m: [min(c["added_29a"]["intervals_from_1p25_to_1p75"] for c in C[m]), max(c["added_29a"]["intervals_from_1p25_to_1p75"] for c in C[m])] for m in QCDS}
out(f"Source-grid intervals between N = 1.25 and 1.75: {S['intervals_in_scan']}.")
# against the place itself
S["place"] = {}
for m in QCDS:
    for x in ("rep_dT", "S"):
        bins = [[] for _ in range(4)]
        for c, f in zip(C[m], FINE[m]):
            I = c["added_29a"]["interval_of_1p5"]
            ins = [p for p in f.values() if I["z_below"] < p["z"] < I["z_above"]]
            lo = min(quantities(p)[x] for p in ins)
            for p in ins:
                t = (log1p(I["z_above"]) - log1p(p["z"])) / (log1p(I["z_above"]) - log1p(I["z_below"]))
                bins[min(3, int(4 * t))].append(quantities(p)[x] / lo)
        S["place"][f"{m}|{x}"] = [median(b) if b else None for b in bins]
out(f"Within the interval, by quarter from the earlier node to the later: the median of the error over the least in that interval: {S['place']}")
out()

# 5. Q4
out("## 5. The two QCD cosmologies at 1.5, k by k (Q4)")
out()
S["q4"] = {"rows": [], "larger": {}}
rowsz = {}


def bands(m, k):
    if (m, k) not in rowsz:
        rowsz[m, k] = np.load(CELLS / f"{m}__{k:.6e}.rows.npz")
    return rowsz[m, k]


decl = C["QCD_Cosmology"][0]["added_29a"]["declared"]
dz = [d["z"] for d in decl]
disc = [d["z"] for d in decl if d["discontinuity"]]
S["declared"] = decl
WHERE = dict(f=lambda p: p["a"]["err"]["z"], num_T=lambda p: p["b"]["consumer"]["T"]["z"], num_dT=lambda p: p["b"]["consumer"]["dT"]["z"], rep_T=lambda p: highest(p)[1]["c"]["T"]["z"], rep_dT=lambda p: highest(p)[1]["c"]["dT"]["z"])
H_STEP = log(10) / 100  # the source grid's spacing in log(1+z), about

def near_point(z, pts, n=3):
    """Within n source-grid intervals of a declared point."""
    return any(abs(log1p(z) - log1p(d)) <= (n + 0.5) * H_STEP for d in pts)


for k, pc, pq, qc, qq in zip(KS["QCD_Consistent"], P["QCD_Consistent"], P["QCD_Cosmology"], Q["QCD_Consistent"], Q["QCD_Cosmology"]):
    a, b = qc["N=1.5"], qq["N=1.5"]
    r = dict(k=k)
    for x in ("f", *E):
        z = WHERE[x](pq["N=1.5"])
        r[x] = [a[x], b[x], b[x] / a[x], z, WHERE[x](pc["N=1.5"])]
        if b[x] > 1.5 * a[x]:
            cause = "a declared point" if near_point(z, dz) else None
            if cause is None and x in ("rep_T", "rep_dT"):
                above = [d for d in disc if z > d]
                if above:
                    w = bands("QCD_Consistent", k)
                    key = [n for n in w.files if n.startswith(repr(float(pc["N=1.5"]["z"])) + "@") and n.endswith("|c")][0]
                    row = w[key]
                    sel = np.abs(np.log1p(row[:, 0]) - log1p(z)) < 3.5 * H_STEP
                    if sel.any() and np.nanmax(row[sel, 1 if x == "rep_T" else 2]) < 0.5 * b[x]:
                        cause = "above a discontinuity"
            r.setdefault("cause", {})[x] = cause or "not a point"
            S["q4"]["larger"].setdefault(x, Counter())[cause or "not a point"] += 1
    S["q4"]["rows"].append(r)
table(["k"] + [f"{x}: Consistent, Cosmology, ratio" for x in ("f", *E)] + ["cause where the ratio is above 1.5"],
      [[f"{r['k']:.3e}"] + [f"{e(r[x][0], 2)}, {e(r[x][1], 2)}, {e(r[x][2], 2)}" for x in ("f", *E)] + ["; ".join(f"{x}: {c} (z = {r[x][3]:.2e})" for x, c in r.get("cause", {}).items())] for r in S["q4"]["rows"]])  # fmt: skip
S["q4"]["ratio_median"] = {x: median(r[x][2] for r in S["q4"]["rows"]) for x in ("f", *E)}
S["q4"]["ratio_range"] = {x: [min(r[x][2] for r in S["q4"]["rows"]), max(r[x][2] for r in S["q4"]["rows"])] for x in ("f", *E)}
out(f"Causes, counted over the k with a ratio above 1.5: {S['q4']['larger']}. Median ratio: {S['q4']['ratio_median']}")
out()

# 6. Q5
out("## 6. The ripple above the discontinuity (Q5)")
out()
z0 = min(disc, key=lambda z: abs(log(z / 8.64e11)))
S["ripple"] = dict(discontinuity=z0)


def above(intervals_or_rows, z_lo):
    v = [r for r in intervals_or_rows if r[0] > z_lo]
    return v


rows = []
for m in QCDS:
    for l in ("max#2", "N=1.5"):
        best = {}
        for k, c, p in zip(KS[m], C[m], P[m]):
            w = bands(m, k)
            key = [n for n in w.files if n.startswith(repr(float(p[l]["z"])) + "@") and n.endswith("|c")]
            if not key:
                continue
            A = w[key[0]]
            g = np.log1p(A[:, 0])
            A = A[g > log1p(z0) + 1.5 * H_STEP]
            if not len(A):
                continue
            for n_, j in (("T", 1), ("dT", 2)):
                i = int(np.nanargmax(A[:, j]))
                if A[i, j] > best.get(n_, (0,))[0]:
                    best[n_] = (float(A[i, j]), k, float(A[i, 0]))
        S["ripple"][f"{m}|{l}"] = best
old = {}
for l in ("max#2", "N=1.5"):
    best = {}
    for f in sorted(OLD.glob("QCD__*.json")):
        c = json.loads(f.read_text())
        p = label_points(c)[l]
        t, r = highest(p)
        for n_, j in (("T", 2), ("dT", 3)):
            for iv in r["c"]["intervals"]:
                if iv[0] > z0 * (1 + 0.5 * H_STEP) and iv[j] > best.get(n_, (0,))[0]:
                    best[n_] = (iv[j], c["k_inv_Mpc"], iv[0])
    S["ripple"][f"28a|{l}"] = best
    # the same reading of the new cells: the worst intervals the cell lists
    best = {}
    for c, p in zip(C["QCD_Cosmology"], P["QCD_Cosmology"]):
        t, r = highest(p[l])
        for n_, j in (("T", 2), ("dT", 3)):
            for iv in r["c"]["intervals"]:
                if iv[0] > z0 * (1 + 0.5 * H_STEP) and iv[j] > best.get(n_, (0,))[0]:
                    best[n_] = (iv[j], c["k_inv_Mpc"], iv[0])
    S["ripple"][f"29a, 28a's reading|{l}"] = best
for n, v in S["ripple"].items():
    if isinstance(v, dict):
        rows.append([*n.split("|")] + [f"{e(v[x][0])} (k = {v[x][1]:.3g}, z = {v[x][2]:.3e})" if x in v else "-" for x in ("T", "dT")])
table(["cells", "point", "(c) in T, per M", "(c) in dT/dz, per M omega"], rows)

# 7. Q6
out("## 7. Where f and dT/dz are worst (Q6)")
out()
S["floor"] = {}


def classify(z, p, m, k, cross):
    u = log1p(z)
    first_sample = float(bands(m, k)[repr(float(p["z"])) + "|solver"][:, 0].max())
    top, sw = log1p(first_sample), log1p(p["switch"]["z_sw"])
    if m == "QCD_Cosmology" and near_point(z, dz):
        return "a declared point"
    if abs(top - u) < 0.5:
        return "the start"
    if u - sw < 1.0:
        return "the hand-over"
    if cross[0] < z < cross[1]:
        return "the crossover"
    return "elsewhere"


cross = json.loads((H.WORK / "state" / "crossover.json").read_text())
S["crossover"] = cross
rows = []
for m in QCDS:
    first = LAB[m][0]
    for l in (first, "N=1.5", "max#2"):
        for x in ("f", "num_dT", "num_T"):
            pl = [classify(WHERE[x](p[l]), p[l], m, k, cross[m]) for k, p in zip(KS[m], P[m])]
            by = {c: [q[l][x] for q, y in zip(Q[m], pl) if y == c] for c in sorted(set(pl))}
            zz = [WHERE[x](p[l]) for p in P[m]]
            S["floor"][f"{m}|{l}|{x}"] = dict(causes=dict(Counter(pl)), median_by_cause={c: median(v) for c, v in by.items()}, median=median(q[l][x] for q in Q[m]), per_k=[[k, c, z, q[l][x]] for k, c, z, q in zip(KS[m], pl, zz, Q[m])])
            rows.append([m, l, x, e(S["floor"][f"{m}|{l}|{x}"]["median"])] + ["; ".join(f"{c}: {len(v)} ({e(median(v), 2)})" for c, v in by.items())])
table(["cosmology", "point", "error", "median", "k by the place of the worst reading (their median error)"], rows)
out("**Splitting the splines at the declared points** (QCD_Cosmology):")
out()
rows = []
S["split"] = {}
for l in (LAB["QCD_Cosmology"][0], "N=1.5", "max#2"):
    v = {n: [] for n in ("f", "f split", "dT", "dT split", "T", "T split")}
    for k, p in zip(KS["QCD_Cosmology"], P["QCD_Cosmology"]):
        w = bands("QCD_Cosmology", k)
        z = repr(float(p[l]["z"]))
        a, b = w[z + "|split_a"], w[z + "|split_b"]
        for n, x in (("f", a[:, 2]), ("f split", a[:, 1]), ("dT", b[:, 4]), ("dT split", b[:, 2]), ("T", b[:, 3]), ("T split", b[:, 1])):
            v[n].append(float(np.nanmax(x)))
    S["split"][l] = {n: dict(median=median(x), largest=max(x)) for n, x in v.items()}
    S["split"][l]["factor"] = {n: dict(median=median(x / y for x, y in zip(v[n], v[n + " split"])), k_better_by_2=sum(x > 2 * y for x, y in zip(v[n], v[n + " split"])), k_worse=sum(y > 1.01 * x for x, y in zip(v[n], v[n + " split"]))) for n in ("f", "T", "dT")}
    for n in ("f", "T", "dT"):
        a, b, f = S["split"][l][n], S["split"][l][n + " split"], S["split"][l]["factor"][n]
        rows.append([l, n, f"{e(a['median'])} -> {e(b['median'])}", f"{e(a['largest'])} -> {e(b['largest'])}", f["k_better_by_2"], f["k_worse"]])
table(["point", "error", "median: as today -> split", "largest", "k better by more than 2", "k worse"], rows)

S["provenance"] = H.provenance(__file__)
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "tables_partA.md").write_text("\n".join(L_) + "\n")
H.write_json(OUT / "summary_partA.json", S)
print(OUT, S["criteria"], S["candidates_allowed"])
