"""levin-phase-floor 09, laptop orchestrator's check (note §A.3 items 4-7; the brief's checks 3-6): A-rec, B-rec, the
draws and the remedy's separate table, recounted by a reader of the orchestrator's own, read-only on the Mac Studio.

Run from stdin, writing nothing:
  ssh macstudio-tunnel 'cd <main> && PYTHONPATH=<worktree> venv/bin/python -B -' < ck_rec.py

Independent inputs: Part D's index (calls.jsonl, rows.jsonl), Part D's state/rows.json, and the census pickles
(result_full: numeric_quad_subintervals and the partition metadata), each pickle record SHA-256 checked. The
numeric_quad share is rebuilt from the partition metadata exactly as build_partition / compute_QuadSource_integral
form it; numeric_quad's unscaled value and abserr are the census's scaled ones divided by s exactly (Fractions).
The agent's files are read only to compare with (its a-nq replay, its per-unit A-rec / B-rec files, its saved
selections, its remedy records), and, as a second variant, as the agent's own inputs to the same counting code.
Exact Fractions throughout.
"""

import collections
import hashlib
import json
import pickle
import random
import sys
from fractions import Fraction as F
from math import exp, log
from pathlib import Path

sys.dont_write_bytecode = True
MAIN = Path("/Users/ds283/Documents/Code/SecondaryGWKit")
FF = MAIN / "var/levin-phase-floor-08/factfinding"
RUN08 = MAIN / "var/runs/levin-phase-floor-08-census-20261202T184219"
MEAS = MAIN / "var/levin-phase-floor-09/measurement"
RT = {"1e-7": F(1e-7), "1e-8": F(1e-8)}
ATOL = 1e-32
BANDS = [("B1", 1e1), ("B2", 1e3), ("B3", 1e5), ("B4", 1e8), ("B5", 1e10), ("B6", 1e12), ("B7", float("inf"))]


def band(s):
    for n, hi in BANDS:
        if s < hi:
            return n


def fh(h):
    return F(float.fromhex(h))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def nq_shares(meta, atol):
    """The atol share of each 'quad' sub-interval, rebuilt from metadata['partition'] as the code forms it."""
    MIN = meta["min_subinterval_log_width"]
    log_top = log(1.0 + meta["z_source_max"])
    log_bottom = log(1.0 + meta["z_response"])
    vals = []
    for b in meta["breakpoints"]:
        v = log(1.0 + b["z"])
        if b["inside_range"] and log_bottom < v < log_top:
            vals.append((v, b["factor"]))
    edges = [log_top]
    for v, _ in sorted(vals, reverse=True):
        if edges[-1] - v > MIN:
            edges.append(v)
    if edges[-1] - log_bottom > MIN:
        edges.append(log_bottom)
    else:
        edges[-1] = log_bottom
    widths = [hi - lo for hi, lo in zip(edges[:-1], edges[1:])]
    recs = meta["subintervals"]
    if len(recs) != len(widths):
        raise SystemExit("partition rebuild: sub-interval count differs")
    for (hi, lo), r in zip(zip(edges[:-1], edges[1:]), recs):
        if (exp(hi) - 1.0) != r["z_max"] or (exp(lo) - 1.0) != r["z_min"]:
            raise SystemExit("partition rebuild: edges differ")
    total = sum(widths)
    return [atol * w / total for w, r in zip(widths, recs) if r["method"] == "quad"], [r["method"] for r in recs]


def main():
    print("# inputs")
    for p in (FF / "state/index/calls.jsonl", FF / "state/index/rows.jsonl", FF / "state/rows.json"):
        print(sha(p), p.relative_to(MAIN))
    rowsj = json.loads((FF / "state/rows.json").read_text())["rows"]
    order = {r["name"]: i for i, r in enumerate(rowsj)}
    rowsj = {r["name"]: r for r in rowsj}
    rows = {}
    for l in open(FF / "state/index/rows.jsonl"):
        R = json.loads(l)
        rows[R["unit"]] = R
    calls = collections.defaultdict(list)
    for l in open(FF / "state/index/calls.jsonl"):
        c = json.loads(l)
        calls[c["unit"]].append((c["kind"], fh(c["atol"]), fh(c["rtol"]), fh(c["value"]), fh(c["abserr"]),
                                 c["converged"]))
    print("units", len(rows), "units with calls", len(calls))

    # --- the census pickles: numeric_quad sub-intervals and the partition
    nq = {}
    fhs = {}
    n_sha_bad = 0
    for u, R in rows.items():
        name, off, ln, rsha = R["pickle"]
        if name not in fhs:
            fhs[name] = open(RUN08 / name, "rb")
        fhs[name].seek(off)
        blob = fhs[name].read(ln)
        if hashlib.sha256(blob).hexdigest() != rsha:
            n_sha_bad += 1
            continue
        rf = pickle.loads(blob)["result_full"] or {}
        subs = rf.get("numeric_quad_subintervals") or []
        if not subs:
            continue
        meta = rf["partition"]
        s_f = 1.0 + float(rowsj[R["row"]]["z_response"])
        if 1.0 + meta["z_response"] != s_f:
            raise SystemExit(f"{u}: partition z_response differs from rows.json")
        shares, methods = nq_shares(meta, ATOL)
        if len(shares) != len(subs):
            raise SystemExit(f"{u}: shares {len(shares)} vs subs {len(subs)}")
        nq[u] = [(F(a), F(sb["value"]), F(sb["abserr"])) for a, sb in zip(shares, subs)]
    print("pickle records SHA-256 bad", n_sha_bad, "; units with a numeric_quad sub-interval", len(nq),
          collections.Counter(len(v) for v in nq.values()))

    # --- the agent's F2 replay, for comparison and as the second variant
    agent_nq = {}
    msgs = {}
    for l in open(MEAS / "out/runs/a-nq/units.jsonl"):
        r = json.loads(l)
        agent_nq[r["unit"]] = [(fh(n_["atol"]), fh(q_["value"]), fh(q_["abserr"]), fh(n_["value"]), fh(n_["abserr"]))
                               for n_, q_ in zip(r["nq"], r["sq"])]
        msgs[r["unit"]] = [q.get("message") for q in r["quad"] if q.get("numeric_quad")]
    print("agent's a-nq units", len(agent_nq), "; same unit set as mine", set(agent_nq) == set(nq))
    n_share_eq = n_share_ne = n_val_eq = n_val_ne = 0
    for u, L in nq.items():
        for (a, V, E), (aa, v_, e_, V_, E_) in zip(L, agent_nq.get(u, [])):
            if a == aa:
                n_share_eq += 1
            else:
                n_share_ne += 1
            if V == V_ and E == E_:
                n_val_eq += 1
            else:
                n_val_ne += 1
    print(f"numeric_quad share rebuilt from the partition vs the agent's replayed atol: equal {n_share_eq}, differ "
          f"{n_share_ne}; census scaled value/abserr vs the replay's: equal {n_val_eq}, differ {n_val_ne}")

    # --- A-rec and B-rec
    def count(variant):
        T = collections.Counter()
        per = {}
        for u, R in rows.items():
            rt = R["rtol_s"]
            r = RT[rt]
            s_f = 1.0 + float(rowsj[R["row"]]["z_response"])
            s = F(s_f)
            b = band(s_f)
            res = R["result"]
            tot, te = fh(res["total"]), fh(res["total_abserr"])
            items = [(k, a, rr, v, e) for k, a, rr, v, e, _ in calls.get(u, [])]
            if variant == "mine":
                for a, V, E in nq.get(u, []):
                    items.append(("nq", a, r, V / s, E / s))
            else:
                for a, v, e, _, _ in agent_nq.get(u, []):
                    items.append(("nq", a, r, v, e))
            mv = {"b": False, "c": False}
            rf = {"b": False, "c": False}
            rf_lit = {"b": False, "c": False}
            shares = F(0)
            shares_nq = F(0)
            for k, a, rr, v, e in items:
                if k == "analytic":
                    T[("analytic_atol_larger", rt)] += a > rr * abs(v)
                    continue
                shares += a
                if k == "nq":
                    shares_nq += a
                ra = max(a, rr * abs(v))
                rb = max(a / s, rr * abs(v))
                rc = (rr * abs(v) if v != 0 else a) if k == "group" else ra
                for X, rx in (("b", rb), ("c", rc)):
                    ch = rx != ra
                    ok = e <= rx
                    T[(f"calls_{k}_changes_{X}", rt)] += ch
                    T[(f"calls_{k}_refine_{X}", rt)] += ch and not ok
                    T[(f"calls_{k}_notmeet_{X}", rt)] += not ok
                    mv[X] |= ch
                    rf[X] |= ch and not ok
                    rf_lit[X] |= not ok
            for X in "bc":
                T[(f"rows_moved_{X}", rt)] += mv[X]
                T[(f"rows_refine_{X}", rt)] += rf[X]
                T[(f"rows_notmeet_{X}(literal)", rt)] += rf_lit[X]
            rv = r * abs(tot)
            A = {"a_sum": s * shares, "a_lit": s * F(ATOL), "b_sum": shares, "b_lit": F(ATOL), "c": s * shares_nq,
                 "c_zero": F(0)}
            F3 = {k: te <= max(v, rv) for k, v in A.items()}
            for k, v in F3.items():
                T[(f"F3_{k}_false", rt)] += not v
            g = [c for c in calls.get(u, []) if c[0] == "group"]
            an = [c for c in calls.get(u, []) if c[0] == "analytic"]
            F1 = all(c[5] for c in g)
            T[("F1_false", rt)] += not F1
            T[("F1_ne_stored_total_converged", rt)] += F1 != res["total_converged"]
            anc = all(c[5] for c in an)
            T[("F5_false", rt)] += not (F1 and anc)
            T[("F5_differs_F1", rt)] += (F1 and anc) != F1
            m = msgs.get(u, [])
            nq_ok = all(x is None for x in m)
            T[("F2_false(from agent's replay messages)", rt)] += not (F1 and nq_ok)
            per[u] = {"moved": mv, "refine": rf, "F1": F1, "F3": {"a": F3["a_sum"], "b": F3["b_sum"], "c": F3["c"]},
                      "F5": F1 and anc, "band": b}
        return T, per

    Tm, per_m = count("mine")
    Ta, per_a = count("agent_inputs")
    print("\n# A-rec / B-rec counts: key, rtol, mine (census pickles + partition), with the agent's numeric_quad inputs")
    for k in sorted(set(Tm) | set(Ta)):
        print(f"{k[0]:45s} {k[1]}  {Tm[k]:7d}  {Ta[k]:7d}")

    # per-unit against the agent's files
    ar = {json.loads(l)["unit"]: json.loads(l) for l in open(MEAS / "out/analysis/arec_units_09.jsonl")}
    br = {json.loads(l)["unit"]: json.loads(l) for l in open(MEAS / "out/analysis/brec_units_09.jsonl")}
    dif = collections.Counter()
    ex = collections.defaultdict(list)
    for u, p in per_m.items():
        A_, B_ = ar[u], br[u]
        for X in "bc":
            if p["moved"][X] != A_["moved"][X]:
                dif[f"moved_{X}"] += 1
                ex[f"moved_{X}"].append(u)
            if p["refine"][X] != A_["refine"][X]:
                dif[f"refine_{X}"] += 1
                ex[f"refine_{X}"].append(u)
        for X in "abc":
            if p["F3"][X] != B_["F3"][X]:
                dif[f"F3_{X}"] += 1
                ex[f"F3_{X}"].append(u)
        if p["F1"] != B_["F1"]:
            dif["F1"] += 1
        if p["F5"] != B_["F5"]:
            dif["F5"] += 1
            ex["F5"].append(u)
        if p["band"] != A_["band"]:
            dif["band"] += 1
    print("\n# per-unit disagreements with the agent's arec_units_09 / brec_units_09:", dict(dif) or "none")
    for k, v in ex.items():
        print("  ", k, v[:10])

    # F2: the rows the agent's replay messages add to F1
    print("\n# F2: numeric_quad sub-intervals with a message, from the agent's replay")
    for u, m in sorted(msgs.items()):
        if any(x is not None for x in m):
            print("  ", u, "F1", per_m[u]["F1"], [x[:60] if x else None for x in m])

    # --- draws: the A-run sample
    print("\n# A-run sample, re-drawn")
    cls = json.loads((FF / "out/analysis/rows_atol_d_all.json").read_text())
    seed_a = int((MEAS / "state/seed_arun_09.txt").read_text().split()[0])
    units = sorted(rows, key=lambda u: (rows[u]["rtol_s"], order[rows[u]["row"]]))
    rng = random.Random(seed_a)
    strata = collections.defaultdict(list)
    for u in units:
        strata[(rows[u]["rtol_s"], per_m[u]["band"], per_m[u]["moved"]["b"], per_m[u]["moved"]["c"])].append(u)
    why = collections.defaultdict(list)
    picks = []
    for key in sorted(strata):
        pick = rng.sample(strata[key], min(4, len(strata[key])))
        picks.append([list(key), len(strata[key]), pick])
        for u in pick:
            why[u].append("stratum")
    for rt in ("1e-7", "1e-8"):
        pool = [u for u in units if rows[u]["rtol_s"] == rt and cls[u]["class"] == "R2" and per_m[u]["band"] == "B7"]
        pick = pool if len(pool) <= 40 else rng.sample(pool, 40)
        print("  R2 in B7", rt, len(pool), "picked", len(pick))
        for u in pick:
            why[u].append("R2_top_band")
    for u in units:
        if cls[u]["class"] == "R3a":
            why[u].append("R3a")
    mine = [u for u in units if u in why]
    sa = json.loads((MEAS / "state/sample_arun_09.json").read_text())
    theirs = [x["unit"] for x in sa["units"]]
    print("  seed", seed_a, "; mine", len(mine), "theirs", len(theirs), "; equal as ordered lists", mine == theirs,
          "; reasons equal", all(why[x["unit"]] == x["why"] for x in sa["units"]))
    print("  strata equal (key, n, picks in order):",
          [[s["stratum"], s["n"], s["picked"]] for s in sa["strata"]] == picks, "; strata", len(picks))

    # --- draws: C-ref
    print("\n# C-ref, re-drawn")
    seed_c = int((MEAS / "state/seed_cref_09.txt").read_text().split()[0])
    t = {}
    for u, R in rows.items():
        t[(R["rtol_s"], R["row"])] = (fh(R["result"]["total"]), fh(R["result"]["total_abserr"]))
    movers = []
    dzero = []
    for name in sorted(rowsj, key=lambda x: order[x]):
        T7, e7 = t[("1e-7", name)]
        T8, _ = t[("1e-8", name)]
        d = abs(T7 - T8)
        if e7 > 0 and d / e7 > 1:
            movers.append((float(d / e7), name))
        if d == 0:
            dzero.append(name)
    movers.sort(reverse=True)
    print("  movers d/e7 > 1:", len(movers))
    print("  MOVERS", " ".join(f"{n}:{x:.4g}" for x, n in movers))
    sel = json.loads((MEAS / "state/selection_cref_09.json").read_text())
    print("  same set as the agent's movers:", {n for _, n in movers} == set(sel["movers"]))
    ng = {R["row"]: R["n_group"] for u, R in rows.items() if R["rtol_s"] == "1e-7"}
    has_nq = {rows[u]["row"] for u in nq if rows[u]["rtol_s"] == "1e-7"}
    mv_r0 = [n for _, n in movers if ng[n] == 0]
    mv_g = [n for _, n in movers if ng[n] > 0]
    cand = [n for n in dzero if rowsj[n]["band"] == "seam" and n in has_nq]
    c_r0 = [n for n in cand if ng[n] == 0]
    c_g = [n for n in cand if ng[n] > 0]
    rng = random.Random(seed_c)
    ctl_r0 = rng.sample(c_r0, len(mv_r0))
    ctl_g = rng.sample(c_g, len(mv_g))
    print("  seed", seed_c, "; movers R0/group", len(mv_r0), len(mv_g), "; candidates", len(c_r0), len(c_g),
          "; agent's", sel["n_candidates"])
    print("  control equal to the agent's (ordered):", ctl_r0 == sel["control_no_group"], ctl_g == sel["control_group"])
    print("  mover split equal:", set(mv_r0) == set(sel["movers_no_group"]), set(mv_g) == set(sel["movers_group"]))

    # --- C_sum and the remedy
    print("\n# C_sum (R3a), re-derived, against remedy_div_09.json")
    div = json.loads((MEAS / "state/remedy_div_09.json").read_text())["rtol_div"]
    r3a = [u for u in units if cls[u]["class"] == "R3a"]
    print("  R3a units", collections.Counter(rows[u]["rtol_s"] for u in r3a), "; divisors", len(div))
    worst = [0.0, 0.0]
    det = []
    for u in r3a:
        R = rows[u]
        res = R["result"]
        tot = fh(res["total"])
        s = F(1.0 + float(rowsj[R["row"]]["z_response"]))
        g = [c for c in calls[u] if c[0] == "group"]
        sv = sum((c[3] for c in g), F(0))
        sD = fh(res["WKB_Levin"]) / sv
        parts_s = [abs(c[3] * s) for c in g]
        parts_D = [abs(c[3] * sD) for c in g]
        nqv = fh(res["numeric_quad"])
        if nqv != 0:
            parts_s.append(abs(nqv))
            parts_D.append(abs(nqv))
        cs_s = sum(parts_s, F(0)) / abs(tot)
        cs_D = sum(parts_D, F(0)) / abs(tot)
        a = F(div["g-" + u.split("-", 1)[1]])
        worst[0] = max(worst[0], abs(float(cs_s / a - 1)))
        worst[1] = max(worst[1], abs(float(cs_D / a - 1)))
        if len(det) < 2 or (u.startswith("h-1e-8") and len(det) < 4 and not any(x[0].startswith("h-1e-8") for x in det)):
            det.append((u, float(cs_s), float(cs_D), float(a), float(fh(res["WKB_Levin"]) / (s * sv) - 1)))
    for d in det:
        print(f"  {d[0]}: C_sum with s=1+z {d[1]!r}; with Part D's s {d[2]!r}; agent's divisor {d[3]!r};"
              f" WKB_Levin/(s*sum v) - 1 = {d[4]:.3g}")
    print(f"  max |mine/agent - 1| over all R3a: s=1+z {worst[0]:.3g}; Part D's s {worst[1]:.3g}")

    print("\n# the remedy")
    rem = {}
    for l in open(MEAS / "out/runs/a-remedy/units.jsonl"):
        r = json.loads(l)
        rem[r["unit"]] = r["data"]
    C = collections.Counter()
    for u in r3a:
        R = rows[u]
        rt = R["rtol_s"]
        r = RT[rt]
        T0, te0 = fh(R["result"]["total"]), fh(R["result"]["total_abserr"])
        Fneed = te0 / (r * abs(T0))
        cs = F(div["g-" + u.split("-", 1)[1]])
        gt = Fneed > cs
        d = rem[u]
        if d["status"] != "done":
            C[(rt, "not done")] += 1
            continue
        T1, te1 = fh(d["result"]["total"]["hex"]), fh(d["result"]["total_abserr"]["hex"])
        meets = te1 <= r * abs(T1)
        sub = "F_need>C_sum" if gt else "F_need<=C_sum"
        C[(rt, sub, "rows")] += 1
        C[(rt, sub, "meets after")] += meets
        C[(rt, "all", "rows")] += 1
        C[(rt, "all", "meets after")] += meets
        C[(rt, "all", "meets before")] += te0 <= r * abs(T0)
        C[(rt, "all", "total_converged after")] += d["result"]["total_converged"]
    for k in sorted(C):
        print("  ", k, C[k])


if __name__ == "__main__":
    main()
