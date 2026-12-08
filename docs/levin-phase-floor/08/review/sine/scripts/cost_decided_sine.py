"""levin-phase-floor 08 Part C, the f[1] leaves: the projection re-taken under the user's reading ("scored" = settled
and decided, Part A's top-up), at six processes, before the run. New here; out/projection_sine.json (step 3) is kept.

Per leaf: the main step as step 3 (Part A's f[0] proxy mean, its `wall_s - orders_wall_s`, an over-estimate), plus the
48-point rule **on every drawn leaf** at 2,048 panels a piece, evaluations 48 (512 + 1,024 + 2,048) (m + 1), at the
**slower** of Part A's analytic evaluation rate for the V/pi band and the smoke leaf's measured rate (state/smoke:
evals / wall of its ref48 read). Draws: (E) the expected, from Part A's decided shares of the same analytic strata
(t2b): batch 1 (48) where 40 of 48 are expected scored, else batches 1-2 (144), batch 3 only where the share reaches
10 %; (W) the worst the rule allows: every stratum to position 399 (or its population). Captures: 16 jobs, each Part A's
largest capture job (95 s) plus 1 s a unit (the smoke unit, cache build included, took 49 s); the checks: the census's
own solve wall of every captured call (units_sine.json `elapsed`), twice. Six processes: the summed seconds / 6
(stages run one after another; each stage's longest job bounds it from below).
Writes out/projection_decided_sine.json and .md. Refuses to overwrite.
Usage: python -B cost_decided_sine.py
"""

import glob
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov_sine import ROOT, header_dict  # noqa: E402

EV48 = 48 * (512 + 1024 + 2048)


def main():
    out_md, out_js = ROOT / "out" / "projection_decided_sine.md", ROOT / "out" / "projection_decided_sine.json"
    for p in (out_md, out_js):
        if p.exists():
            raise SystemExit(f"{p} exists")
    p3 = json.loads((ROOT / "out" / "projection_sine.json").read_text())
    sm = json.loads(Path(sorted(glob.glob(str(ROOT / "state" / "smoke" / "leaves" / "*.json")))[0]).read_text())
    smoke_rate = sm["ref48"]["evals"] / sm["ref48"]["wall_s"]
    order = json.loads((ROOT / "state" / "sample_sine_order.json").read_text())
    units = json.loads((ROOT / "state" / "units_sine.json").read_text())["units"]
    n_units = len(units)
    el = sum(float(c["elapsed"] or 0) for u in units.values() for c in u["capture"].values())
    cap_s = 16 * 95.0 + n_units * 1.0
    chk_s = 2.0 * el
    res = {"header": header_dict(__file__, inputs=[ROOT / "out" / "projection_sine.json"]), "smoke_rate": smoke_rate,
           "capture_s": cap_s, "check_s": chk_s, "strata": {}}
    tot = {"E": 0.0, "W": 0.0}
    for name, r in p3["strata"].items():
        share = r["partA_decided_share"]
        npop = r["n_population"]
        if share is not None and 48 * share >= 40:
            nE = 48
        elif share is not None and share >= 0.10:
            nE = min(400, npop)
        else:
            nE = min(144, npop)
        nW = min(400, npop)
        vb = name.split("|")[1]
        rate = min(p3["rates_ref48_evals_per_s"].get(vb, min(p3["rates_ref48_evals_per_s"].values())), smoke_rate)
        main_s = r["proxy_main_mean_s"]
        heads = order["strata"][name]["order"]
        row = {"population": npop, "partA_share": share, "rate": rate, "main_mean_s": main_s}
        for case, n in (("E", nE), ("W", nW)):
            ev = sum(EV48 * (h["census"]["knots_inside_08"] + 1) for h in heads[:n])
            s = n * main_s + ev / rate
            row[case] = {"draws": n, "leaf_s": s, "ref48_s": ev / rate}
            tot[case] += s
        res["strata"][name] = row
    for case in ("E", "W"):
        allsum = tot[case] + cap_s + chk_s
        res[case] = {"summed_s": allsum, "six_processes_s": allsum / 6.0, "one_process_s": allsum}
    L = ["# levin-phase-floor 08 Part C, the f[1] leaves: the projection under \"settled and decided\" (before the run)", "",
         f"ref48 on every drawn leaf at 2,048 panels a piece, at the slower of Part A's rate and the smoke leaf's "
         f"({smoke_rate:,.0f} evaluations/s). Captures {cap_s:,.0f} s summed ({n_units:,} units, 16 jobs); checks "
         f"{chk_s:,.0f} s summed (2 x the census's solve wall of the {sum(len(u['capture']) for u in units.values()):,} "
         "calls).", "",
         "| stratum | population | Part A decided share | rate evals/s | (E) draws | (E) leaf s | (W) draws | (W) leaf s |",
         "|---|---|---|---|---|---|---|---|"]
    for name, r in res["strata"].items():
        L.append(f"| {name} | {r['population']:,} | {r['partA_share']:.3f} | {r['rate']:,.0f} | {r['E']['draws']} | "
                 f"{r['E']['leaf_s']:,.0f} | {r['W']['draws']} | {r['W']['leaf_s']:,.0f} |")
    for case, nm in (("E", "expected"), ("W", "worst the rule allows")):
        L.append(f"\n**({case}) {nm}:** {res[case]['summed_s']:,.0f} s summed; **six processes "
                 f"{res[case]['six_processes_s'] / 3600:.2f} h**; one process {res[case]['one_process_s'] / 3600:.2f} h.")
    out_js.write_text(json.dumps(res, indent=1))
    out_md.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
