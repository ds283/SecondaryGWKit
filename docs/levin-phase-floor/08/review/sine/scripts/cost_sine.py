"""levin-phase-floor 08 Part C, sine-component leaf measurement, step 3: the projection, before any leaf is solved. New.

By Part A's measured per-leaf times (its records, read only):
- **per drawn leaf, the main step** (reproduction of V_P, halves, quarters; v3 sigma_hat and v4 at the leaf's knots; K on
  the knot intervals; ref48 inside the record where v4 did not settle): Part A's ``wall_s - orders_wall_s`` of each B-M
  leaf record (out/bm/b1, b2). Part A's record also holds the knot groups and the mid split (and CC_93/CC_185), which
  this measurement does not make, so the figure is an over-estimate of this step. **Proxy:** Part A's analytic leaves of
  the same knot band and V/pi band (``1-4|a|*``, ``5-19|a|*``: the f[0] component, whose v4 was split at their knots, as
  these leaves' will be), with Part A's ``unread|a|*`` (these very f[1] leaves' kind, v4 not split, no knot step)
  beside it.
- **the 48-point rule on every drawn leaf** (diag5's lesson): evaluations 48 (512 + 1,024 + 2,048) (m + 1) per leaf, m its
  knots (the leaf split at its knots; 2,048 always, the upper case), at the evaluation rate of Part A's analytic ref48
  records (out/bm_ref48/a, b: evals / wall_s), the stratum's median rate (V/pi band), the slowest band's where missing.
- **captures:** Part A's capture runs: at most 16 jobs (one per census worker: 8 k-keys x 2 rtols), each at Part A's
  largest capture job wall (95 s).
Draws per stratum: (i) 48 a stratum (Part A's batch size), the central case for "40 scored" read as "40 with a settled
reference" (A2's inclusion rule; Part A's v4 left 1 analytic leaf of 576 unsettled); (ii) the alternative reading
"settled and the verdict decided", with Part A's decided shares of the same strata (t2b section 1), to 40 or the stratum
exhausted. Each case in one process and in six.
Writes out/projection_sine.json and .md. Refuses to overwrite.
Usage: python -B cost_sine.py
"""

import glob
import json
import math
import statistics as stt
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov_sine import PARTA, ROOT, header_dict  # noqa: E402

VB = ("10-20", "20-60", "60-1e3")
KB = ("1-4", "5-19")
EV48_PER_PIECE = 48 * (512 + 1024 + 2048)
CAP_JOBS, CAP_JOB_S = 16, 95.0
SCORED_TARGET = 40
CENTRAL_DRAWS = 48


def main():
    out_md, out_js = ROOT / "out" / "projection_sine.md", ROOT / "out" / "projection_sine.json"
    for p in (out_md, out_js):
        if p.exists():
            raise SystemExit(f"{p} exists")
    main_t = defaultdict(list)  # Part A stratum -> [wall_s - orders_wall_s]
    v4_t = defaultdict(list)
    settled = defaultdict(lambda: [0, 0])
    for sub in ("b1", "b2"):
        for p in sorted(glob.glob(str(PARTA / "out" / "bm" / sub / "*.json"))):
            d = json.loads(Path(p).read_text())
            st = d.get("stratum") or ""
            if "|a|" not in st or "error" in d or "ref" not in d:
                continue
            main_t[st].append(d["wall_s"] - (d.get("orders_wall_s") or 0.0))
            v4_t[st].append(d["ref"]["wall_v3_s"] + d["ref"]["wall_v4_s"])
            settled[st][0] += 1
            settled[st][1] += bool(d["ref"]["rule"] == "v4" or not (d["ref"].get("ref48") or {}).get("moving_at_2048"))
    rate = defaultdict(list)
    for sub in ("a", "b"):
        for p in sorted(glob.glob(str(PARTA / "out" / "bm_ref48" / sub / "*.json"))):
            d = json.loads(Path(p).read_text())
            st = d["id"].split("#")[0]
            if "|a|" in st and d.get("evals") and d.get("wall_s"):
                rate[st.split("|")[2]].append(d["evals"] / d["wall_s"])
    rate_v = {v: stt.median(rate[v]) for v in VB if rate[v]}
    slow = min(rate_v.values())
    # Part A's decided shares (t2b section 1, batches 1 and 2 pooled): scored / drawn
    acc = json.loads((PARTA / "out" / "tables" / "t2b_accounting.json").read_text())["accounting"]
    share = {}
    for key, r in acc.items():
        st = key.rsplit("|", 1)[0]
        share.setdefault(st, [0, 0])
        share[st][0] += r.get("drawn", 0)
        share[st][1] += r.get("scored", 0)
    order = json.loads((ROOT / "state" / "sample_sine_order.json").read_text())
    res = {"header": header_dict(__file__, inputs=[ROOT / "state" / "sample_sine_order.json"]), "strata": {},
           "rates_ref48_evals_per_s": rate_v, "capture_upper_s": CAP_JOBS * CAP_JOB_S}
    tot = defaultdict(float)
    for kb in KB:
        for vb in VB:
            name = f"{kb}|{vb}"
            so = order["strata"][name]
            n_pop = so["n_population"]
            proxy = f"{kb}|a|{vb}"
            unread = f"unread|a|{vb}"
            tm = main_t[proxy]
            mean_main = stt.mean(tm)
            r48 = rate_v.get(vb, slow)
            sh = share.get(proxy)
            dec_share = (sh[1] / sh[0]) if sh and sh[0] else None
            cases = {}
            for case, n in (("central_48", min(CENTRAL_DRAWS, n_pop)),
                            ("decided_reading", n_pop if not dec_share else min(n_pop, math.ceil(SCORED_TARGET / dec_share)))):
                heads = so["order"][:n]
                ev = sum(EV48_PER_PIECE * (h["census"]["knots_inside_08"] + 1) for h in heads)
                t48 = ev / r48
                cases[case] = {"draws": n, "main_s": n * mean_main, "ref48_all_s": t48,
                               "leaf_s": n * mean_main + t48,
                               "mean_knots": stt.mean(h["census"]["knots_inside_08"] for h in heads) if heads else None}
                tot[case] += n * mean_main + t48
            res["strata"][name] = {
                "n_population": n_pop, "proxy": proxy, "proxy_n": len(tm), "proxy_main_mean_s": mean_main,
                "proxy_main_median_s": stt.median(tm), "proxy_main_max_s": max(tm),
                "proxy_v3v4_mean_s": stt.mean(v4_t[proxy]),
                "unread_main_mean_s": stt.mean(main_t[unread]) if main_t[unread] else None,
                "proxy_settled": settled[proxy], "partA_decided_share": dec_share, "ref48_rate": r48, "cases": cases}
    for case in ("central_48", "decided_reading"):
        s1 = tot[case] + CAP_JOBS * CAP_JOB_S
        res[case] = {"one_process_s": s1, "six_processes_s": tot[case] / 6.0 + CAP_JOBS * CAP_JOB_S / 6.0}
    L = ["# levin-phase-floor 08 Part C, sine-component leaves: the projection (before any leaf is solved)", "",
         "Per-leaf main step: Part A's `wall_s - orders_wall_s` (an over-estimate: it holds knot groups, the mid split, "
         "CC_93/185) on its analytic leaves of the same knot and V/pi band (f[0], v4 split at knots); "
         "Part A's `unread|a` (f[1], v4 not split) beside it. ref48 on every drawn leaf at 2,048 panels a piece. "
         f"Captures: at most {CAP_JOBS} jobs x {CAP_JOB_S:.0f} s.", "",
         "| stratum | population | proxy n | main mean / median / max s | unread mean s | ref48 evals/s | "
         "Part A decided share | 48 draws: leaf s (ref48 s) | decided reading: draws, leaf s |",
         "|---|---|---|---|---|---|---|---|---|"]
    for name, r in res["strata"].items():
        c, a = r["cases"]["central_48"], r["cases"]["decided_reading"]
        L.append(f"| {name} | {r['n_population']:,} | {r['proxy_n']} | {r['proxy_main_mean_s']:.1f} / "
                 f"{r['proxy_main_median_s']:.1f} / {r['proxy_main_max_s']:.0f} | "
                 f"{(r['unread_main_mean_s'] or float('nan')):.1f} | {r['ref48_rate']:.3g} | "
                 f"{(r['partA_decided_share'] if r['partA_decided_share'] is not None else float('nan')):.3f} | "
                 f"{c['leaf_s']:,.0f} ({c['ref48_all_s']:,.0f}) | {a['draws']:,}, {a['leaf_s']:,.0f} |")
    for case in ("central_48", "decided_reading"):
        L.append(f"\n**{case}:** one process {res[case]['one_process_s'] / 3600:.2f} h; "
                 f"six processes {res[case]['six_processes_s'] / 3600:.2f} h (captures included).")
    out_js.write_text(json.dumps(res, indent=1))
    out_md.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
