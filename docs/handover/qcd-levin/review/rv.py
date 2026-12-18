"""handover prompt 26, the review (orchestrator note section 3), with a reader of its own: it imports nothing from
var/handover-26/scripts. Its loader follows docs/handover/certification/review/scripts/qsi_flips.py.
  check 3: re-derive the sample from the readings by rules.md section 4 as written;
  check 4: draw three replayed rows by the seed of review/seed.txt and write the re-replay's spec;
  check 5: recount the failing groups of the 65 True->False rows by (point, side, factor);
  check 7: recompute Q7's above/below ratio of evaluations per unit log(1+z) for K at k = 3e8.
Usage (from var/handover-26): python3 -B review/rv.py"""

import gzip
import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path

RD = Path("../handover-24/readings")


def fx(x):
    return float.fromhex(x) if isinstance(x, str) else x


def s(x):
    return x[1] if isinstance(x, list) and len(x) == 2 and x[0] == "s" else x


def load(p):
    cls, rec, row = {}, {}, {}
    with gzip.open(p, "rt") as f:
        for line in f:
            o = json.loads(line)
            t = o["t"]
            if t == "class" and o["c"] == "QuadSourceIntegral":
                cls[o["c"]] = o
            elif t == "rec" and o["c"] in ("QuadSourceIntegral", "redshift", "wavenumber", "wavenumber_exit_time"):
                rec.setdefault(o["c"], {})[o["d"]] = dict(o["k"])
            elif t == "row" and o["c"] == "QuadSourceIntegral":
                row[o["d"]] = o["v"]
    cols = cls["QuadSourceIntegral"]["columns"]
    z = lambda d: fx(rec["redshift"][d]["z"])
    ke = lambda d: fx(rec["wavenumber"][rec["wavenumber_exit_time"][d]["k"]]["k_inv_Mpc"])
    out = {}
    for d, v in row.items():
        r = rec["QuadSourceIntegral"][d]
        vals = dict(zip(cols, v))
        vals["meta"] = json.loads(s(vals.pop("metadata")))
        out[(ke(r["k"]), ke(r["q"]), ke(r["r"]), z(r["z_response"]))] = vals
    return out


A = load(RD / "Q-a.jsonl.gz")
B = load(RD / "Q-b.jsonl.gz")
print(f"rows: Q-a {len(A)}, Q-b {len(B)}")


def pname(z):
    if abs(math.log(z / 8.64478e11)) < 0.01:
        return "D"
    if abs(math.log(z / 1.18721e10)) < 0.01:
        return "K"
    return f"P{z:.4g}"


def points(meta):
    pts = {}
    for p in meta["partition"]["declared_points"]:
        pts.setdefault(p["z"], set()).add(p["factor"])
    o = {"G": 0, "Tq": 1, "Tr": 2}
    return {z: "+".join(sorted(f, key=o.get)) for z, f in pts.items()}


def subs(meta):
    return meta.get("WKB_Levin", {}).get("subintervals", [])


def touch(sub, pts):
    out = []
    for z, f in pts.items():
        if sub["z_min"] == z:
            out.append((pname(z), "above", f))
        if sub["z_max"] == z:
            out.append((pname(z), "below", f))
    return out


TF = sorted(k for k in A if B[k]["total_converged"] and not A[k]["total_converged"])
CT = sorted(k for k in A if B[k]["total_converged"] and A[k]["total_converged"]
            and len(A[k]["meta"]["partition"]["subintervals"]) > len(B[k]["meta"]["partition"]["subintervals"]))
print(f"True->False rows {len(TF)}; control pool (True->True, more partition sub-intervals) {len(CT)}")

# ---- check 5: Q1 recount
c5 = Counter()
nfail = 0
for k in TF:
    pts = points(A[k]["meta"])
    for sb in subs(A[k]["meta"]):
        for g in sb["groups"]:
            if g["converged"] is False:
                nfail += 1
                t = touch(sb, pts)
                for p in (t or [("none", "", "")]):
                    c5[(f"{k[0]:.4g}",) + p] += 1
print(f"\ncheck 5: failing groups in the 65 rows: {nfail}; by (k, point, side, factor): {dict(c5)}")


# ---- check 3: the sample, by rules.md section 4 as written
def classes_tf(k):
    pts = points(A[k]["meta"])
    out = set()
    for sb in subs(A[k]["meta"]):
        if any(g["converged"] is False for g in sb["groups"]):
            t = touch(sb, pts)
            for p in t:
                out.add((k[0],) + p)
            if not t:
                out.add((k[0], "none", "", ""))
    return out


def classes_ct(k):
    pts = points(A[k]["meta"])
    out = set()
    for sb in subs(A[k]["meta"]):
        for p in touch(sb, pts):
            out.add((k[0],) + p)
    return out


def select(rows, classes_of, stop):
    first = {}
    for r in rows:  # rows sorted by key as doubles: the order of section 1
        for c in classes_of(r):
            first.setdefault(c, r)
    ks = sorted({c[0] for c in first})
    per_k = {kk: sorted((c for c in first if c[0] == kk),
                        key=lambda c: (first[c], c[1], 0 if c[2] == "above" else 1, c[3])) for kk in ks}
    order = []
    i = 0
    while any(i < len(per_k[kk]) for kk in ks):
        for kk in ks:
            if i < len(per_k[kk]):
                order.append(per_k[kk][i])
        i += 1
    taken = []
    for c in order:
        if len(taken) >= stop:
            break
        if first[c] not in taken:
            taken.append(first[c])
    return taken, first


tf_rows, tf_first = select(TF, classes_tf, 12)
ct_rows, ct_first = select(CT, classes_ct, 4)
hexk = lambda k: [float(x).hex() for x in k]
mine = [hexk(r) for r in tf_rows] + [hexk(r) for r in ct_rows]
agent = [r["key"] for r in json.loads(Path("state/sample.json").read_text())["rows"]]
print(f"\ncheck 3: TF classes {len(tf_first)}, rows taken {len(tf_rows)}; control classes {len(ct_first)}, rows taken "
      f"{len(ct_rows)}")
for r in mine:
    print("  ", "/".join(r))
print(f"  equal to state/sample.json's rows, in order: {mine == agent}")

# ---- check 4: draw three replayed rows by the seed
rng = random.Random(20261218)
draw = [rng.choice(TF), None, None]
rest = [k for k in TF if k != draw[0]]
draw[1] = rng.choice(rest)
ctrl_keys = [tuple(float.fromhex(x) for x in r) for r in agent[3:]]
draw[2] = rng.choice(sorted(ctrl_keys))
spec = dict(name="review", rows=[dict(key=hexk(k), capture="none") for k in draw])
Path("review/spec_review.json").write_text(json.dumps(spec, indent=1))
print("\ncheck 4: drawn rows (review/spec_review.json):")
for k in draw:
    a = A[k]
    print(f"  {'/'.join(hexk(k))}  reading: total {fx(a['total']).hex()} total_abserr {fx(a['total_abserr']).hex()} "
          f"total_converged {a['total_converged']} total_within_request {a['total_within_request']}")

# ---- check 7: Q7 for K at k = 3e8
rat = []
for k in A:
    if abs(k[0] / 3e8 - 1) > 1e-9:
        continue
    m = A[k]["meta"]
    pts = points(m)
    for z in pts:
        if pname(z) != "K":
            continue
        ab = [sb for sb in subs(m) if sb["z_min"] == z]
        be = [sb for sb in subs(m) if sb["z_max"] == z]
        if ab and be:
            ev = lambda sb: sum(g["evaluations"] for g in sb["groups"]) / (math.log1p(sb["z_max"]) - math.log1p(sb["z_min"]))
            rat.append(ev(ab[0]) / ev(be[0]))
rat.sort()
print(f"\ncheck 7: K at k=3e8: pairs {len(rat)}; above/below evaluations per unit log(1+z): min {rat[0]:.3g}, "
      f"median {statistics.median(rat):.3g}, max {rat[-1]:.3g}")
