"""
handover prompt 29a, Part B: the tables of one cosmology, and the test of what makes the late point (state/terms.md section C).

    python -B b29a_tables.py --model M --count OUT.json.gz --denser OUT1.json.gz:OUT2.json.gz --out out/count/M
"""

import argparse
import gzip
import json
from collections import Counter, defaultdict

import h29a_common as H
import numpy as np

import c29a_row as R
from c29a_list import divide

LAB = ("G", "q", "r")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--count", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--places", nargs=2, default=["today", "new"])
    a = ap.parse_args()
    d = json.load(gzip.open(a.count, "rt"))
    M = R.bundle(a.model)
    F = M["model"].functions
    cs = lambda z: float(np.sqrt(F.wPerturbations(z)))
    K, resp = np.array(d["K"]), np.array(d["responses"])
    P = d["points"]
    roots = [p for p in P if p["kind"] == "root"]
    zdiv, gap = divide([p["z"] for p in roots if p["place"] == a.places[1] and p["group"] == "G+q+r"])
    S = dict(model=a.model, triangles=d["triangles"], rows=d["rows_all"], responses=len(resp), lowest_response=float(resp[-1]), divide=zdiv, gap=gap, declared=d["declared"], interpolants=d["interpolant"], least=d["least"])
    for p in roots:
        c = cs(p["z"])
        sg = {"q": 0, "r": 0}
        s = p["group"] if p["group"][0] in "+-" else "+" + p["group"]
        for x, y in zip(s[::2], s[1::2]):
            if y in sg:
                sg[y] = 1 if x == "+" else -1
        x = c * (sg["q"] * K[p["q"]] + sg["r"] * K[p["r"]]) / K[p["k"]] - 1 if "G" in p["group"] else None
        p["cs"], p["cs_test"] = c, x
        p["class"] = "late" if p["z"] < zdiv else "dip" if x is not None and abs(x) < 0.02 else "hand-over"
    # by group, class, place
    S["groups"] = {}
    for key in sorted({(p["group"], p["class"]) for p in roots}):
        e = S["groups"]["|".join(key)] = {}
        for pl in a.places:
            w = [p for p in roots if (p["group"], p["class"]) == key and p["place"] == pl]
            if not w:
                e[pl] = dict(points=0)
                continue
            z = [p["z"] for p in w]
            n_all = [min(x for x, on in zip((p["N_k"], p["N_q"], p["N_r"]), p["regime"]) if on) for p in w]
            legs = [min(x for x, on in zip((p["N_q"], p["N_r"]), p["regime"][1:]) if on) for p in w if any(p["regime"][1:])]
            e[pl] = dict(points=len(w), triangles=len({(p["k"], p["q"], p["r"]) for p in w}), rows=sum(p["rows"] for p in w), z=[min(z), max(z)], N_k=[min(p["N_k"] for p in w), float(np.median([p["N_k"] for p in w])), max(p["N_k"] for p in w)],
                         shallowest_leg=[min(legs), float(np.median(legs)), max(legs)], shallowest=[min(n_all), max(n_all)], phase_scale_rad=[min(abs(p["d1"]) for p in w), max(abs(p["d1"]) for p in w)])  # fmt: skip
    # rows: (k, q, r, z_r) with a point, and the most points in one call
    S["rows_with"] = {}
    for pl in a.places:
        cnt, tri = defaultdict(int), defaultdict(int)
        noL = defaultdict(int)
        for p in roots:
            if p["place"] != pl:
                continue
            tri[p["k"], p["q"], p["r"]] += 1
            for j in range(p["first_row"], p["last_row"] + 1):
                cnt[p["k"], p["q"], p["r"], j] += 1
                if p["class"] != "late":
                    noL[p["k"], p["q"], p["r"], j] += 1
        S["rows_with"][pl] = dict(any=len(cnt), two_or_more=sum(v > 1 for v in cnt.values()), not_late=len(noL), points_in_a_row=dict(sorted(Counter(cnt.values()).items())), triangles=len(tri), points_in_a_triangle=dict(sorted(Counter(tri.values()).items())))
    # gained and lost between the places
    for x, y, name in ((a.places[1], a.places[0], "gained"), (a.places[0], a.places[1], "lost")):
        have = defaultdict(list)
        for p in roots:
            if p["place"] == y:
                have[p["k"], p["q"], p["r"], p["group"]].append(p["u"])
        g = [p for p in roots if p["place"] == x and all(abs(p["u"] - u) > 1e-6 for u in have[p["k"], p["q"], p["r"], p["group"]])]
        S[name] = dict(Counter(f"{p['group']}|{p['class']}" for p in g))
    # the late statement
    new = [p for p in roots if p["place"] == a.places[1] and p["group"] == "G+q+r" and p["class"] == "late"]
    have = {(p["k"], p["q"], p["r"]) for p in new}
    PREC = 1e-7
    tri = [(i, q, r) for q in range(50) for r in range(q, 50) for i in range(50) if abs(K[q] - K[r]) - PREC * max(K[i], K[q], K[r]) <= K[i] <= K[q] + K[r] + PREC * max(K[i], K[q], K[r])]
    zz = np.geomspace(resp[-1], zdiv, 4000)
    cc = np.array([cs(z) for z in zz])
    lo, hi = cc.min(), cc[-1]
    want = {t for t in tri if lo < K[t[0]] / (K[t[1]] + K[t[2]]) < hi}
    tt = {(p["k"], p["q"], p["r"], round(p["u"], 9)) for p in roots if p["class"] == "late" and p["group"] == "G+q+r" and p["place"] == a.places[0]}
    nn = {(p["k"], p["q"], p["r"], round(p["u"], 9)) for p in new}
    ordered = sorted(new, key=lambda p: abs(p["cs_test"]))
    S["late"] = dict(points=len(new), triangles_predicted=len(want), same_triangles=want == have, only_predicted=len(want - have), only_found=len(have - want), cs_lowest_response=float(cc[0]), cs_at_divide=float(hi), cs_monotone=bool(np.all(np.diff(cc) > 0)),
                     cs_test_worst=ordered[-1]["cs_test"] if new else None, cs_test_worst_at=ordered[-1]["z"] if new else None, cs_test_median=float(np.median([abs(p["cs_test"]) for p in new])) if new else None, same_list_today=tt == nn, today_only=len(tt - nn), new_only=len(nn - tt))  # fmt: skip
    # pairs, ends, near-misses
    for pl in a.places:
        e = S.setdefault("pairs", {})[pl] = {}
        w = sorted((p for p in roots if p["place"] == pl and p.get("to_next") is not None and p.get("next_kind") == "root"), key=lambda p: p["to_next"])
        e.update(pairs=len(w), closest=[dict(k=K[p["k"]], q=K[p["q"]], r=K[p["r"]], group=p["group"], z=p["z"], next_z=float(np.expm1(p["next_u"])), phase=p["to_next"]) for p in w[:5]],
                 below={str(x): sum(p["to_next"] < x for p in w) for x in (1, np.pi, 10, 100)})  # fmt: skip
        w = [p for p in roots if p["place"] == pl]
        top = [min((x for x in p["to_top"] if x is not None), default=np.inf) for p in w]
        bot = [p["to_bottom"] if p["to_bottom"] is not None and p["bottom_is"] == "edge" else np.inf for p in w]
        rsp = [p["to_bottom"] if p["to_bottom"] is not None and p["bottom_is"] == "response" else np.inf for p in w]
        S.setdefault("ends", {})[pl] = {n: dict(nearest=float(min(v, default=np.inf)), below_1=int(np.sum(np.array(v) < 1)), below_pi=int(np.sum(np.array(v) < np.pi)), below_10=int(np.sum(np.array(v) < 10))) for n, v in (("top", top), ("bottom edge", bot), ("nearest response", rsp))}
        w = sorted((p for p in P if p["place"] == pl and p["kind"] == "minimum"), key=lambda p: abs(p["rate"]))
        S.setdefault("near_misses", {})[pl] = dict(all=len(w), by_group=dict(Counter(p["group"] for p in w)), airy_below_4=sum(p["airy"] is not None and p["airy"] < 4 for p in w), rows_airy_below_4=sum(p["rows"] for p in w if p["airy"] is not None and p["airy"] < 4),
                                                   least=[dict(k=K[p["k"]], q=K[p["q"]], r=K[p["r"]], group=p["group"], z=p["z"], rate=p["rate"], airy=p["airy"]) for p in w[:4]])  # fmt: skip
        w = [p for p in d["outside"] if p["place"] == pl]
        S.setdefault("just_outside", {})[pl] = dict(all=len(w), by=dict(Counter(f"{p['group']}|{p['end']}" for p in w)), below_1=sum(p["phase"] < 1 for p in w), nearest=min((p["phase"] for p in w), default=None))
        S.setdefault("jumps", {})[pl] = sum(p["place"] == pl and p["kind"] == "jump" for p in P)
        S.setdefault("continued", {})[pl] = sum(bool(p["place"] == pl and p["continued"]) for p in roots)
    S["provenance"] = H.provenance(__file__)
    H.write_json(a.out + ".summary.json", S)
    print(json.dumps({k: v for k, v in S.items() if k != "provenance"}, indent=1, default=float))


if __name__ == "__main__":
    main()
