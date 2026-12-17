"""handover prompt 24 Part B, Q4 and P4: pieces per WKB object in the AFTER reading, set against the declared points each object's WKB range contains;
values per piece; and QuadSourceIntegral partition regions before and after, with the extra edges that are declared points (G's, or only T's).
Usage: q4_pieces.py A_before.jsonl.gz B_after.jsonl.gz NAME  [declared point z ...]  (none for LambdaCDM)"""
import json, os, sys
from collections import Counter, defaultdict
sys.path.insert(0, os.path.dirname(__file__))
from rdlib import Reading
A, B, NAME = Reading(sys.argv[1]), Reading(sys.argv[2]), sys.argv[3]
POINTS = [float(x) for x in sys.argv[4:]]
print(f"# Q4/P4, pair {NAME}: declared points {POINTS}\n# after reading {B.path} sha256 {B.sha256}\n# before reading {A.path} sha256 {A.sha256}")
ok = True
for c, vt, pt, label in (("TkWKBIntegration", "TkWKBValue", "TkWKBPiece", "T"), ("GkWKBIntegration", "GkWKBValue", "GkWKBPiece", "G")):
    pieces = defaultdict(list)
    for p, ordn, v in B.table(c, pt):
        pieces[p].append((dict(ordn)["piece_index"], v))
    vals = defaultdict(Counter)
    for p, ordn, v in B.table(c, vt):
        vals[p][v["piece_index"]] += 1
    objs = set(B.rec[c])
    print(f"\n## {label}: {len(objs)} objects, {sum(len(x) for x in pieces.values())} piece rows; objects without pieces: {len(objs - set(pieces))}")
    hist = Counter(); mism = 0; bad_idx = 0; per_k = defaultdict(Counter); sumbad = 0; perpiece = defaultdict(lambda: [0, 0])
    examples = []
    for p in sorted(objs):
        ps = sorted(pieces.get(p, []), key=lambda t: t[0])
        idx = [i for i, _ in ps]
        if idx != list(range(len(ps))): bad_idx += 1
        ztop = max(v["z_top"] for _, v in ps); zbot = min(v["z_bottom"] for _, v in ps)
        n_in = sum(1 for z in POINTS if zbot < z < ztop)
        l = B.leaves(c, p); k = B.kinv(l["k"])
        hist[(len(ps), n_in)] += 1; per_k[k][(len(ps), n_in)] += 1
        if len(ps) != 1 + n_in:
            mism += 1
            if len(examples) < 5: examples.append((k, ztop, zbot, len(ps), n_in))
        for i, _ in ps: perpiece[i][0] += vals[p].get(i, 0); perpiece[i][1] += 1
        if set(vals[p]) - set(idx): sumbad += 1
    print(f"   piece_index contiguous from 0 in every object: {bad_idx == 0} ({bad_idx} not)")
    print(f"   P4: pieces == 1 + (declared points strictly inside the WKB range) in every object: {mism == 0} ({mism} objects not)  {examples}")
    if mism: ok = False
    print("   (pieces, points inside) -> objects:", dict(sorted(hist.items())))
    for k in sorted(per_k): print(f"      k={k:.5g}: {dict(sorted(per_k[k].items()))}")
    print("   (value rows on that piece index, objects having it):", {i: tuple(v) for i, v in sorted(perpiece.items())})
    print(f"   every value row's piece_index names a piece of its object: {sumbad == 0}")
print(f"\nP4 holds on {NAME}: {ok}")

def parts(R):
    out = {}
    for d, v in R.rows("QuadSourceIntegral").items():
        l = R.leaves("QuadSourceIntegral", d)
        out[(R.kinv(l["k"]), R.kinv(l["q"]), R.kinv(l["r"]), R.z(l["z_response"]))] = json.loads(v["metadata"])["partition"]
    return out
pa, pb = parts(A), parts(B)
edges = lambda P: sorted({s["z_max"] for s in P["subintervals"]} | {s["z_min"] for s in P["subintervals"]})
ra = Counter(len(P["subintervals"]) for P in pa.values()); rb = Counter(len(P["subintervals"]) for P in pb.values())
print(f"\n## QuadSourceIntegral partitions: {len(pa)} rows before, {len(pb)} after, paired {len(set(pa) & set(pb))}")
print("   regions per row, before:", dict(sorted(ra.items())), " after:", dict(sorted(rb.items())))
diff = Counter(); extra_total = g_edges = t_only = unexplained = rows_extra = lost = decl_rows = 0
near = lambda x, y: abs(x - y) <= 1e-9 * abs(y)
for k in sorted(set(pa) & set(pb)):
    ea, eb = edges(pa[k]), edges(pb[k])
    diff[len(pb[k]["subintervals"]) - len(pa[k]["subintervals"])] += 1
    dp = pb[k].get("declared_points", [])
    if dp: decl_rows += 1
    extra = [z for z in eb if not any(near(z, y) for y in ea)]
    lost += len([z for z in ea if not any(near(z, y) for y in eb)])
    if extra: rows_extra += 1
    for z in extra:
        extra_total += 1
        f = {d["factor"] for d in dp if near(z, d["z"])}
        if "G" in f: g_edges += 1
        elif f: t_only += 1
        else: unexplained += 1
print("   regions after minus regions before -> rows:", dict(sorted(diff.items())))
print(f"   rows whose after partition lists declared_points: {decl_rows}; rows with an edge not in the before partition: {rows_extra}")
print(f"   extra edges in total {extra_total}: at a point G declares {g_edges}; at a point only Tq/Tr declare {t_only}; at no declared point {unexplained}; edges of the before partition missing after: {lost}")
