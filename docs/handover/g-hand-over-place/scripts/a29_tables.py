"""handover prompt 29, Part A: the tables, from the arrangements run's saved coverage. Reads only.

    a29_tables.py RUN_DIR OUT_PREFIX

Every count is formed here from the saved index ranges (`num`, `ph`) and compared with what the
production classifier returned; the two must agree. Writes OUT_PREFIX.md and OUT_PREFIX.json."""

import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

run, out = Path(sys.argv[1]), sys.argv[2]
L, SUM = [], {}
w = L.append
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
w(f"script a29_tables.py sha256 {sha(__file__)}")
size = lambda rs: sum(j - i + 1 for i, j in rs)


def meet(a, b):
    return [[max(i, k), min(j, l)] for i, j in a for k, l in b if max(i, k) <= min(j, l)]


def facts(r):
    """From the coverage alone: counts, holes and the class (READING.md's rule, restated)."""
    last, num, ph = r["last"], r["num"], r["ph"]
    n, p, both = size(num), size(ph), meet(num, ph)
    nodata = last + 1 - (n + p - size(both))
    # index 0 is the highest source; the primary phase run ends at `last` (the lowest source)
    prim = next(([i, j] for i, j in ph if j == last), None)
    low = max((j for _, j in num), default=None)
    gap = (last + 1 - ph[0][0]) - p if ph else 0
    np_ = prim[1] - prim[0] + 1 if prim else 0
    ov = size(meet(num, [prim])) if prim else 0
    if nodata:
        t, q = "raised", "hole"
    elif np_ < 5 and n < 5:
        t, q = "fail", "incomplete"
    elif np_ < 5:
        t, q = "numeric", "complete" if low == last else "incomplete"
    elif n < 5:
        t, q = "WKB", "complete" if prim[0] == 0 else "incomplete"
    else:
        t, q = "mixed", "incomplete" if low <= prim[0] else None
    return dict(n=n, p=p, both=size(both), nodata=nodata, gap=gap, prim=np_, ov=ov, t=t, q=q)


for scope in ("prod-lcdm", "prod-qcd"):
    pre = run / f"arrangements_{scope}"
    meta = json.load(open(f"{pre}.json"))["results"]
    by, base, cls_bad = defaultdict(list), {}, 0
    with gzip.open(f"{pre}.jsonl.gz", "rt") as f:
        head = json.loads(next(f))
        for line in f:
            r = json.loads(line)
            r["f"] = x = facts(r)
            cls_bad += x["t"] != r["type"] or (x["q"] is not None and x["q"] != r["quality"])
            by[r["arr"]].append(r)
    S = SUM[scope] = {}
    w(f"\n# {scope}: {len(meta)} k, {len(head['source_z'])} source and {len(head['response_z'])} response nodes; "
      f"a29_arrangements.py sha256 {head['script_sha256']}\n")
    w(f"Rows {sum(map(len, by.values()))}; class from the saved coverage differing from the production classifier's: "
      f"{cls_bad}; production classifier differing from 27's policy-free rule: {sum(m['rule_bad'] for m in meta)}; "
      f"limits at which production would refuse, controls apart: "
      f"{sum(1 for m in meta for e in m['edges'] if not e[0].startswith('ctl'))}")
    for consumed in (True, False):
        key = "consumed" if consumed else "unconsumed"
        w(f"\n## {key} rows\n")
        w("| arrangement / stored to | rows | numerical | mixed | on the phase | fail | mixed: minimal | of them by the fallback | "
          "mixed: no overlap | least overlap (source intervals) at k, z_r | rows with a source holding no data | "
          "rows with a gap in the phase values (sources) | rows holding both kinds | rows where a side has 1-4 nodes: numerical, primary phase | "
          "fewest nodes in a numerical or phase row |")
        w("|" + "---|" * 15)
        for name, rows in by.items():
            if name.startswith("ctl"):
                continue
            Rk = [r for r in rows if r["consumed"] == consumed]
            c = Counter(r["type"] for r in Rk)
            mixed = [r for r in Rk if r["type"] == "mixed"]
            mn = [r for r in mixed if r["quality"] == "minimal"]
            lo = min(mixed, key=lambda r: r["f"]["ov"], default=None)
            gp = [r for r in Rk if r["f"]["gap"]]
            single = [r["f"]["n"] if r["type"] == "numeric" else r["f"]["prim"] for r in Rk if r["type"] in ("numeric", "WKB")]
            d = S.setdefault(name, {})[key] = dict(
                rows=len(Rk), numeric=c["numeric"], mixed=len(mixed), phase=c["WKB"], fail=c["fail"], minimal=len(mn),
                fallback=sum(r["band"] == "fallback" for r in mn), no_overlap=sum(r["quality"] == "incomplete" for r in mixed),
                least_overlap=None if lo is None else lo["f"]["ov"] - 1,
                least_at=None if lo is None else [lo["k"], lo["z_r"]],
                nodata=sum(r["f"]["nodata"] > 0 for r in Rk), gap_rows=len(gp), gap_sources=sum(r["f"]["gap"] for r in gp),
                both=sum(r["f"]["both"] > 0 for r in Rk),
                few=[sum(0 < r["f"]["n"] < 5 for r in Rk), sum(0 < r["f"]["prim"] < 5 for r in Rk)],
                fewest=min(single, default=None), qualities=dict(Counter(r["quality"] for r in mixed)),
                incomplete=sum(r["type"] in ("numeric", "WKB") and r["quality"] != "complete" for r in Rk))
            la = "none" if lo is None else f"{d['least_overlap']} at {lo['k']:.4e}, {lo['z_r']:.4e}"
            w(f"| {name} | {d['rows']} | {d['numeric']} | {d['mixed']} | {d['phase']} | {d['fail']} | {d['minimal']} | {d['fallback']} | "
              f"{d['no_overlap']} | {la} | {d['nodata']} | {d['gap_rows']} ({d['gap_sources']}) | {d['both']} | {d['few'][0]}, {d['few'][1]} | {d['fewest']} |")
        w("\nMixed by quality: " + "; ".join(f"{n}: {S[n][key]['qualities']}" for n in S if S[n][key]["mixed"]))
        w("\nNumerical or phase rows that are incomplete: " + str({n: S[n][key]["incomplete"] for n in S if S[n][key]["incomplete"]}))
    w("\n## shifted(3) against today, node by node\n")
    t = {(r["k"], r["r"]): (r["num"], r["ph"], r["type"], r["quality"], r["cross"]) for r in by["today/6"]}
    for n in ("shifted(3)/6", "shifted(3)/N+3"):
        bad = [r for r in by[n] if t[r["k"], r["r"]] != (r["num"], r["ph"], r["type"], r["quality"], r["cross"])]
        S[n]["differs_from_today"] = len(bad)
        w(f"- {n}: {len(by[n])} rows compared on coverage, class, quality and crossover; {len(bad)} differ")
    w("\n## joined(N)/N: every row on one side\n")
    for N in meta[0]["walk"]:
        n = f"joined({float(N):g})/N"
        zs = {m["k"]: m["zN"][N] for m in meta}
        ex = []
        for r in by[n]:
            full = [[0, r["last"]]]
            above = r["z_r"] >= zs[r["k"]]
            if (r["num"], r["ph"]) != ((full, []) if above else ([], full)):
                ex.append((r["k"], r["z_r"], r["num"], r["ph"]))
        S[n]["one_side_exceptions"] = ex
        w(f"- N = {float(N):g}: {len(by[n])} rows, consumed or not; numerical at every source at or above z_eN and phase at every "
          f"source below it, except {len(ex)} {ex or ''}")
    w("\n## Closest approach to z_eN over the 50 k\n")
    w("| N | nearest source: distance in log(1+z) | at k | in units in the last place of z_eN | nearest response | at k | in units in the last place | nodes equal to z_eN | nodes between z_eN and its round trip |")
    w("|" + "---|" * 9)
    S["closest"] = {}
    for N in meta[0]["beside"]:
        row = []
        for q in ("source", "response"):
            b = min(((abs(v["dlog"]), m["k"], v["ulps"], v["z"]) for m in meta for v in m["beside"][N][q].values()))
            row.append(b)
        eq = sum("at" in m["beside"][N][q] for m in meta for q in ("source", "response"))
        bt = sum(m["beside"][N]["between"] for m in meta)
        S["closest"][N] = dict(source=row[0], response=row[1], equal=eq, between=bt)
        (a, b) = row
        w(f"| {float(N):g} | {a[0]:.3e} | {a[1]:.4e} | {a[2]:.2e} | {b[0]:.3e} | {b[1]:.4e} | {b[2]:.2e} | {eq} | {bt} |")
    w("\n## Detection checks, at every k\n")
    tests = {"ctl-overlap": lambda r: r["type"] == "mixed", "ctl-hole": lambda r: r["type"] == "raised",
             "ctl-tie": lambda r: r["type"] in ("mixed", "raised") or r["f"]["both"] > 0 or (r["num"] and r["ph"]) or (r["type"] != "fail" and r["quality"] != "complete")}
    for name, rows in by.items():
        if not name.startswith("ctl"):
            continue
        per = {m["k"]: 0 for m in meta}
        kinds = Counter()
        for r in rows:
            if tests[name.split("(")[0]](r):
                per[r["k"]] += 1
                kinds[f"{r['type']}/{r['quality']}"] += 1
        S[name] = dict(per_k=dict(Counter(per.values())), kinds=dict(kinds), first=per[min(per)], last=per[max(per)])
        w(f"- {name}: flagged rows per k: {S[name]['per_k']} (as rows: number of k); {dict(kinds)}; smallest k {per[min(per)]}, largest k {per[max(per)]}")
    w("\n## Production's stop search, begun at depth N, against the scan of G'\n")
    for N in meta[0]["walk"]:
        c, nk = Counter(), Counter()
        for m in meta:
            c.update(m["walk"][N])
            nk.update(m["walk"][N].keys())
        S.setdefault("walk", {})[N] = {q: [c[q], nk[q]] for q in c}
        w(f"- N = {float(N):g}: " + "; ".join(f"{q}: {c[q]} runs at {nk[q]} k" for q in sorted(c)))
    for m in meta:
        for b in m["walk_bad"][:2]:
            w(f"  - e.g. k={m['k']:.4e}, N={b[0]:g}, z_s={b[1]:.5e}: began {b[2]:.5e}, production {b[3]}, scan {b[4]:.5e} ({b[5]}); {len(m['walk_bad'])} runs at this k")
    w("\n## Least and greatest (1+z)^2 omega_eff^2 at z_eN over the 50 k\n")
    for N in meta[0]["omega_sq_1pz2"]:
        v = [m["omega_sq_1pz2"][N] for m in meta]
        w(f"- N = {float(N):g}: {min(v):.4g} to {max(v):.4g}")
open(out + ".md", "w").write("\n".join(L) + "\n")
json.dump(SUM, open(out + ".json", "w"), indent=1)
