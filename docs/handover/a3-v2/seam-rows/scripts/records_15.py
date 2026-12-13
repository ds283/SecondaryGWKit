"""handover prompt 15, section 3 item 5: the records that bear on each D row at H7 (every seam-band row whose class at
H7 is D, listed or not) and on each listed U row at H7 (acceptance item 4). Stated, not explained.

For each such row:
  - from the join: total, total_abserr, total_converged at H7 and H8, and delta at H7; the move |total_H8 - total_H7|
    against total_abserr_H7 + total_abserr_H8; analytic's abserr and converged at A (A3 v2's metadata["analytic"]) and
    the census's own (analytic_06h.h) at H7; A's partition: each sub-interval's method, regime, clamp gaps, and the number
    of oscillatory factors in its last Levin sub-interval;
  - from the census checkpoint (3.8 GB, streamed one line at a time, never whole): the unit's group calls (data.calls),
    each with its regime, group, span, value, abserr, converged, num_regions, max_depth, depth_max and n_at_depth_max;
  - from the worker's pickle (regions_<worker>.pkl in the run directory, at the checkpoint's offset and length, its
    SHA-256 checked against pickle_record_sha256): result_full["partition"], the partition at 08's code, and its
    "handover" record if it holds one. The pickle is loaded with a restricted Unpickler whose find_class allows only
    numpy's dtype, scalar, _frombuffer and _reconstruct (pickle_globals_15.py found no other global in a record); any
    other global raises, and the record is reported unread. Nothing from the pipeline is imported.

Writes state/records_15.json and out/records_15.txt. Standard library and numpy only; read-only everywhere else.

usage: ./venv/bin/python -I var/handover-15/scripts/records_15.py
"""

import hashlib
import io
import json
import math
import os
import pickle
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import metrics_15 as M  # noqa: E402
from listing_15 import klass, read_rules  # noqa: E402

BASE = os.path.dirname(HERE)
REPO = "/Users/ds283/Documents/Code/SecondaryGWKit"
RUN = f"{REPO}/var/runs/levin-phase-floor-08-census-20261202T184219"
CKPT = f"{RUN}/checkpoint.jsonl"
JOINED = os.path.join(BASE, "tmp", "joined_15.jsonl")
LISTED = os.path.join(BASE, "state", "listed_15.json")
RULES = os.path.join(BASE, "state", "rules.md")
OUTJ = os.path.join(BASE, "state", "records_15.json")
OUTT = os.path.join(BASE, "out", "records_15.txt")

ALLOWED = {
    ("numpy", "dtype"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy._core.numeric", "_frombuffer"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
}


class Restricted(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in ALLOWED:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"global {module}.{name} is not allowed")


def sha256(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def fh(x):
    if x is None:
        return None
    if isinstance(x, dict):
        x = x.get("hex")
    return float.fromhex(x) if isinstance(x, str) else float(x)


def n_osc_last_levin(subs):
    lev = [s for s in subs if s["method"] == "Levin"]
    return 0 if not lev else sum(bool(x) for x in lev[-1]["regime"])


def read_pickle(ptr):
    name, off, ln, sha = ptr
    with open(f"{RUN}/{name}", "rb") as f:
        f.seek(off)
        blob = f.read(ln)
    got = hashlib.sha256(blob).hexdigest()
    if got != sha:
        return None, f"sha256 {got} != recorded {sha}"
    try:
        rec = Restricted(io.BytesIO(blob)).load()
    except Exception as e:  # noqa
        return None, f"not read: {e!r}"
    return rec, "sha256 == recorded; read"


def main():
    t0 = time.time()
    print("RECORDS FOR THE D AND U ROWS AT H7 (handover prompt 15, section 3 item 5)")
    print(f"script          {os.path.abspath(__file__)}  sha256 {sha256(__file__)}")
    print(f"rules.md        sha256 {sha256(RULES)}")
    print(f"listed_15.json  sha256 {sha256(LISTED)}")
    R = read_rules()
    tau = {int(k): v for k, v in R["tau"].items()}
    rows = M.load(JOINED)
    by_id = {r["row"]: r for r in rows}
    met = {t: M.metrics(rows, t) for t in M.TREES}
    listed = {x["row"]: x for x in json.load(open(LISTED))["listed"]}
    seam = [r for r in rows if M.is_seam(r)]
    cls = {t: {r["row"]: klass(met[t][r["row"]], tau[M.decade(r["zf"])], R["near_zero_fraction"]) for r in seam}
           for t in M.TREES}
    targets = [r["row"] for r in seam if cls["H7"][r["row"]] == "D"]
    targets += [x for x in listed if cls["H7"][x] == "U"]
    targets = sorted(set(targets), key=lambda x: (by_id[x]["zf"], by_id[x]["shard"], by_id[x]["serial"]))
    nd = sum(1 for x in targets if cls["H7"][x] == "D")
    print(f"rows: {len(targets)} ({nd} D at H7, of which {sum(1 for x in targets if cls['H7'][x] == 'D' and x not in listed)} "
          f"not in the listing; {len(targets) - nd} listed U at H7)")
    want = {}
    for x in targets:
        want[by_id[x]["H7"]["unit"]] = x
        want[by_id[x]["H8"]["unit"]] = x

    # ---- the checkpoint, streamed
    calls = {}
    n = 0
    with open(CKPT, "rb") as f:
        for raw in f:
            n += 1
            rec = json.loads(raw)
            uid = rec.get("unit")
            if uid not in want:
                continue
            d = rec["data"]
            calls[uid] = [
                {
                    "index": c.get("index"),
                    "notify_label": c.get("notify_label"),
                    "regime": c.get("regime"),
                    "group": c.get("group"),
                    "x_span": [fh(v) for v in (c.get("x_span") or [])],
                    "value": fh(c.get("value")),
                    "abserr": fh(c.get("abserr")),
                    "converged": c.get("converged"),
                    "phase_limited": c.get("phase_limited"),
                    "num_regions": c.get("num_regions"),
                    "max_depth": c.get("max_depth"),
                    "depth_max": c.get("depth_max"),
                    "n_at_depth_max": c.get("n_at_depth_max"),
                }
                for c in (d.get("calls") or [])
            ]
    print(f"checkpoint: {n} lines streamed; {len(calls)} of {len(want)} wanted units found")
    if len(calls) != len(want):
        raise SystemExit("a wanted unit has no checkpoint record")

    # ---- per row
    out = []
    for x in targets:
        r = by_id[x]
        a, h7, h8 = r["A"], r["H7"], r["H8"]
        m7 = met["H7"][x]
        t7, t8 = fh(h7["total"]), fh(h8["total"])
        e7, e8 = fh(h7["total_abserr"]), fh(h8["total_abserr"])
        move = abs(t8 - t7)
        rec = {
            "row": x, "shard": r["shard"], "serial": r["serial"], "listed": x in listed,
            "k": fh(r["k"]), "q": fh(r["q"]), "r": fh(r["r"]), "z_response": r["zf"], "decade": M.decade(r["zf"]),
            "tau": tau[M.decade(r["zf"])],
            "class": {t: cls[t][x] for t in M.TREES},
            "sigma": {t: met[t][x]["sigma"] for t in M.TREES},
            "rho": {t: met[t][x]["rho"] for t in M.TREES},
            "delta": {t: met[t][x]["delta"] for t in M.TREES},
            "E": {t: met[t][x]["E"] for t in M.TREES},
            "analytic_rad": {t: met[t][x]["analytic_rad"] for t in M.TREES},
            "total": {t: met[t][x]["total"] for t in M.TREES},
            "arad_over_E_H7": m7["arad_over_E"], "sign_change_H7": m7["sign_change"],
            "H7_total_converged": h7["total_converged"], "H7_total_abserr": e7,
            "H8_total_converged": h8["total_converged"], "H8_total_abserr": e8,
            "H7_abserr_over_delta": e7 / m7["delta"] if m7["delta"] > 0 else math.inf,
            "move_H7_H8": move, "abserr_sum_H7_H8": e7 + e8,
            "moves_beyond_abserrs": move > e7 + e8,
            "A_analytic_abserr": fh(a["analytic_abserr"]), "A_analytic_converged": a["analytic_converged"],
            "H7_analytic_abserr": fh(h7["analytic_abserr"]), "H7_analytic_converged": h7["analytic_converged"],
            "A_analytic_abserr_over_absarad": (fh(a["analytic_abserr"]) / abs(met["A"][x]["analytic_rad"])
                                               if a["analytic_abserr"] is not None else None),
            "A_total_converged": a["total_converged"], "A_total_abserr": fh(a["total_abserr"]),
            "A_delta_over_analytic_abserr": (met["A"][x]["delta"] / fh(a["analytic_abserr"])
                                             if a["analytic_abserr"] is not None and fh(a["analytic_abserr"]) > 0 else None),
            "H7_delta_over_analytic_abserr": (m7["delta"] / fh(h7["analytic_abserr"])
                                              if h7["analytic_abserr"] is not None and fh(h7["analytic_abserr"]) > 0 else None),
            "A_subintervals": [
                {"method": s["method"], "regime": s["regime"], "z_max": fh(s["z_max"]), "z_min": fh(s["z_min"]),
                 "clamp_gaps_log1pz": {k: fh(v) for k, v in s["clamp_gaps_log1pz"].items()}}
                for s in a["subintervals"]
            ],
            "A_n_osc_last_levin": n_osc_last_levin(a["subintervals"]),
            "A_max_clamp_gap": max([fh(v) for s in a["subintervals"] for v in s["clamp_gaps_log1pz"].values()] or [0.0]),
            "H7_calls": calls[h7["unit"]], "H8_calls": calls[h8["unit"]],
            "H7_group_max_depth": max((c["max_depth"] or 0 for c in calls[h7["unit"]]), default=None),
            "H7_group_num_regions": sum(c["num_regions"] or 0 for c in calls[h7["unit"]]),
        }
        for t in ("H7", "H8"):
            prec, how = read_pickle(r[t]["pickle"])
            rec[f"{t}_pickle"] = {"pointer": r[t]["pickle"], "status": how}
            part = None
            if prec is not None:
                rf = prec.get("result_full") or {}
                part = rf.get("partition")
                if rf:
                    for k in ("total", "analytic_rad"):
                        v = rf.get(k)
                        rec[f"{t}_pickle"][f"result_full_{k}_matches_index"] = (fh(v) == fh(r[t][k]))
            if part is not None:
                rec[f"{t}_partition_keys"] = sorted(part)
                rec[f"{t}_handover"] = part.get("handover")
                rec[f"{t}_subintervals"] = [
                    {"method": s.get("method"), "regime": s.get("regime"), "z_max": s.get("z_max"),
                     "z_min": s.get("z_min"), "clamp_gaps_log1pz": s.get("clamp_gaps_log1pz")}
                    for s in part.get("subintervals", [])
                ]
            else:
                rec[f"{t}_partition_keys"] = None
                rec[f"{t}_handover"] = None
                rec[f"{t}_subintervals"] = None
        out.append(rec)

    json.dump({"rows": out}, open(OUTJ, "w"), indent=1, default=float)
    print(f"written {OUTJ}: sha256 {sha256(OUTJ)}")

    def g(x):
        return "None" if x is None else f"{x:.3e}"

    with open(OUTT, "w") as f:
        f.write("Records for every D row at H7 (seam band, listed or not) and every listed U row at H7. Stated, not\n"
                "explained. Values: A = A3 v2 as stored; H7, H8 = levin-phase-floor 08's census at rtol 1e-7, 1e-8.\n"
                f"Script {os.path.abspath(__file__)} sha256 {sha256(__file__)}; rules.md sha256 {sha256(RULES)}.\n\n")
        for rec in out:
            f.write(f"=== row {rec['row']} (shard {rec['shard']}, serial {rec['serial']}){'' if rec['listed'] else '  [NOT IN THE LISTING]'}\n")
            f.write(f"    k {rec['k']:.6e}  q {rec['q']:.6e}  r {rec['r']:.6e} /Mpc   z_response {rec['z_response']:.6e}  "
                    f"decade 1e{rec['decade']}  tau {rec['tau']:.4e}\n")
            f.write("    class A/H7/H8: " + "/".join(rec["class"][t] for t in M.TREES)
                    + "   sigma: " + " / ".join(g(rec["sigma"][t]) for t in M.TREES)
                    + "   rho: " + " / ".join(g(rec["rho"][t]) for t in M.TREES) + "\n")
            f.write("    total: " + " / ".join(f"{rec['total'][t]:.10e}" for t in M.TREES)
                    + "   analytic_rad: " + " / ".join(f"{rec['analytic_rad'][t]:.10e}" for t in M.TREES) + "\n")
            f.write(f"    H7: delta {g(rec['delta']['H7'])}  E {g(rec['E']['H7'])}  |arad|/E {rec['arad_over_E_H7']:.3f}  "
                    f"sign change in window {rec['sign_change_H7']}\n")
            f.write(f"    (a) H7 total_converged {rec['H7_total_converged']}, total_abserr {g(rec['H7_total_abserr'])} "
                    f"= {g(rec['H7_abserr_over_delta'])} x delta_H7;  H8 total_converged {rec['H8_total_converged']}, "
                    f"total_abserr {g(rec['H8_total_abserr'])}\n")
            f.write(f"    (b) |total_H8 - total_H7| = {g(rec['move_H7_H8'])} against abserr_H7 + abserr_H8 = "
                    f"{g(rec['abserr_sum_H7_H8'])}: {'MOVES BEYOND THEM (quadrature-limited)' if rec['moves_beyond_abserrs'] else 'within them'}\n")
            f.write(f"    (c) analytic at A: abserr {g(rec['A_analytic_abserr'])} ({g(rec['A_analytic_abserr_over_absarad'])} of "
                    f"|analytic_rad_A|), converged {rec['A_analytic_converged']};  census's own at H7: abserr "
                    f"{g(rec['H7_analytic_abserr'])}, converged {rec['H7_analytic_converged']};  delta / analytic abserr: at A "
                    f"{g(rec['A_delta_over_analytic_abserr'])}, at H7 {g(rec['H7_delta_over_analytic_abserr'])}\n")
            f.write(f"    (d) A's partition ({len(rec['A_subintervals'])} sub-intervals), oscillatory factors in its last Levin "
                    f"sub-interval: {rec['A_n_osc_last_levin']}; largest clamp gap {g(rec['A_max_clamp_gap'])}\n")
            for s in rec["A_subintervals"]:
                gaps = ", ".join(f"{k} {v:.3e}" for k, v in s["clamp_gaps_log1pz"].items())
                f.write(f"        {s['method']:5s} regime(G,q,r) {''.join('1' if v else '0' for v in s['regime'])}  "
                        f"z {s['z_max']:.4e} -> {s['z_min']:.4e}  gaps: {gaps}\n")
            f.write(f"    (e) H7 group calls ({len(rec['H7_calls'])}), from the checkpoint's data.calls: largest max_depth "
                    f"{rec['H7_group_max_depth']}, regions in all {rec['H7_group_num_regions']}\n")
            for c in rec["H7_calls"]:
                f.write(f"        [{c['index']}] {c['notify_label']}: regime {c['regime']} group {c['group']} value {g(c['value'])} "
                        f"abserr {g(c['abserr'])} converged {c['converged']} regions {c['num_regions']} max_depth "
                        f"{c['max_depth']} (depth_max {c['depth_max']}, at it {c['n_at_depth_max']})\n")
            for t in ("H7", "H8"):
                p = rec[f"{t}_pickle"]
                f.write(f"    (f) {t} partition, from {p['pointer'][0]} @ {p['pointer'][1]} (+{p['pointer'][2]}): {p['status']}; "
                        f"result_full matches the index (total, analytic_rad): "
                        f"{p.get('result_full_total_matches_index')}, {p.get('result_full_analytic_rad_matches_index')}\n")
                f.write(f"        partition keys {rec[f'{t}_partition_keys']}\n")
                f.write(f"        handover record: {json.dumps(rec[f'{t}_handover'], default=float)}\n")
                for s in rec[f"{t}_subintervals"] or []:
                    gaps = ", ".join(f"{k} {float(v):.3e}" for k, v in (s["clamp_gaps_log1pz"] or {}).items())
                    f.write(f"        {s['method']:5s} regime {''.join('1' if v else '0' for v in (s['regime'] or []))}  "
                            f"z {float(s['z_max']):.4e} -> {float(s['z_min']):.4e}  gaps: {gaps}\n")
            f.write("\n")
    print(f"written {OUTT}: sha256 {sha256(OUTT)}")
    print(f"elapsed {time.time() - t0:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
