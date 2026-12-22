"""
handover prompt 28a: Part A's tables, from the registered run's cells, and terms.md §C's criteria
Q8-a to Q8-d applied as they are stated there.

    python -B d28a_tables_a.py PROD_RUN_DIR OUT_DIR

Reads the 100 cells (each checked against its checkpoint record's SHA-256) and writes
OUT_DIR/tables_partA.md and OUT_DIR/summary_partA.json. Reads records only; nothing is computed
from a model. No Ray, no datastore, no lock.
"""

import hashlib
import json
import math
import statistics as st
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = ("LambdaCDM", "QCD")
TOPS = ("2", "1", "0")
SUMMARY = {}
LINES = []


def out(text=""):
    LINES.append(text)


def e(v, n=2):
    if v is None:
        return "–"
    return "0" if v == 0 else f"{v:.{n}e}"


def rng(vals, n=2):
    v = [x for x in vals if x is not None]
    if not v:
        return "–"
    lo, hi = min(v), max(v)
    return e(lo, n) if lo == hi else f"{e(lo, n)} – {e(hi, n)}"


def med(vals):
    v = [x for x in vals if x is not None]
    return st.median(v) if v else None


def rmm(vals, n=2):
    """median (min – max)"""
    v = [x for x in vals if x is not None]
    return "–" if not v else f"{e(st.median(v), n)} ({rng(v, n)})"


def table(head, rows):
    out("| " + " | ".join(head) + " |")
    out("|" + "---|" * len(head))
    for r in rows:
        out("| " + " | ".join(str(c) for c in r) + " |")
    out()


def kfmt(k):
    return f"{k:.3e}"


def load(run_dir):
    run_dir = Path(run_dir)
    cells = {m: [] for m in MODELS}
    n = 0
    for line in open(run_dir / "checkpoint.jsonl"):
        if not line.strip():
            continue
        rec = json.loads(line)
        d = rec["data"]
        path = run_dir / "cells" / Path(d["cell_json"]).name
        if hashlib.sha256(path.read_bytes()).hexdigest() != d["cell_json_sha256"]:
            raise SystemExit(f"{path}: SHA-256 differs from the checkpoint's")
        c = json.loads(path.read_text())
        if c["status"] != "ok":
            raise SystemExit(f"{path}: {c['status']}")
        cells[c["model"]].append(c)
        n += 1
    for m in MODELS:
        cells[m].sort(key=lambda c: c["k_inv_Mpc"])
    if n != 100 or any(len(v) != 50 for v in cells.values()):
        raise SystemExit("not 100 cells")
    return cells


def label_points(c):
    """terms.md §C's labels: N=<n>, and min#j / max#j counted from the shallowest."""
    res, count = {}, Counter()
    ext = sorted(
        (p for p in c["points"] if p["kind"] in ("min", "max")), key=lambda p: p["x_T"]
    )
    for p in ext:
        count[p["kind"]] += 1
        res[f"{p['kind']}#{count[p['kind']]}"] = p
    for p in c["points"]:
        if p["kind"] == "fixed":
            res[f"N={p['N_fixed']:g}"] = p
    if len(res) != len(c["points"]):
        raise SystemExit("labels collide")
    return res


def highest(p):
    """(top, reading) at the highest top (the smallest TOP_EFOLDS) that solves and covers it."""
    for t in ("0", "1", "2"):
        r = p["tops"].get(t)
        if r is not None and r["status"] == "ok":
            return t, r
    return None, None


def quantities(p):
    top, r = highest(p)
    q = {
        "top": top,
        "x_T": p["x_T"],
        "N": p["N"],
        "f": p["a"]["err"]["value"],
        "num_T": p["b"]["consumer"]["T"]["value"],
        "num_dT": p["b"]["consumer"]["dT"]["value"],
    }
    if r is not None:
        q.update(
            rep_T=r["c"]["T"]["value"],
            rep_dT=r["c"]["dT"]["value"],
            holds=bool(r["c"]["holds_T"] and r["c"]["holds_dT"]),
            holds_T=bool(r["c"]["holds_T"]),
            holds_dT=bool(r["c"]["holds_dT"]),
        )
        q["S"] = max(q["num_T"], q["num_dT"], q["rep_T"], q["rep_dT"])
        q["S_f"] = max(q["S"], q["f"])
    return q


def part_tops(cells):
    out("## A.1 The domain tops (Q1)")
    out()
    rows = []
    S = SUMMARY["tops"] = {}
    for m in MODELS:
        for t in TOPS:
            cc = [c["tops"][t] for c in cells[m]]
            ok = [x for x in cc if x["status"] == "ok"]
            ratio = [
                c["tops"][t]["K_steps"] / c["tops"]["2"]["K_steps"] for c in cells[m]
            ]
            low = [x.get("below_e2_vs_top2") for x in ok]
            low = [x for x in low if x]
            S[f"{m}|{t}"] = {
                "ok": len(ok),
                "K_steps": [
                    min(x["K_steps"] for x in ok),
                    max(x["K_steps"] for x in ok),
                ],
                "K_err_top": max(x["K_error_at_top"]["alpha_rel"] for x in ok),
                "K_err_e2": max(x["K_error_at_e2"]["alpha_rel"] for x in ok),
                "nodes": sum(x["nodes"] for x in low),
                "bit_identical": sum(x["bit_identical"] for x in low),
            }
            rows.append(
                [
                    m,
                    t,
                    f"{len(ok)}/50",
                    f"{min(x['K_steps'] for x in ok)} – {max(x['K_steps'] for x in ok)}",
                    f"{min(ratio):.2f} – {max(ratio):.2f}",
                    rng(x["K_error_at_top"]["alpha_rel"] for x in ok),
                    rng(x["K_error_at_e2"]["alpha_rel"] for x in ok),
                    rng(x["K_error_at_top"]["R_stop_to_e6_rad"] for x in ok),
                    (
                        "the control"
                        if not low
                        else f"{sum(x['bit_identical'] for x in low)}/{sum(x['nodes'] for x in low)}"
                    ),
                    "–" if not low else e(max(x["alpha_rel_max"] for x in low)),
                    "–" if not low else e(max(x["R_abs_max_rad"] for x in low)),
                    "–" if not low else e(max(x["dlnM_rel_max"] for x in low)),
                ]
            )
    table(
        [
            "model",
            "`TOP_EFOLDS`",
            "solves",
            "K's accepted steps",
            "steps / top 2's",
            "K's own error in α at the top",
            "the same at z_e2",
            "K's own error in R, top to z_e6 (rad)",
            "nodes z_e2 to z_e6 bit-identical to top 2",
            "largest change in α",
            "in R (rad)",
            "in dlnM/dz",
        ],
        rows,
    )
    raised = Counter()
    for m in MODELS:
        for c in cells[m]:
            for t in ("0", "1"):
                w = c["production_walk_from_top"].get(t)
                raised[(m, t, w["status"] if w else "absent")] += 1
    out(
        "Production's own stop search begun at each raised top (`production_walk_from_top`):"
    )
    out()
    msgs = {}
    for m in MODELS:
        for t in ("0", "1"):
            for c in cells[m]:
                w = c["production_walk_from_top"].get(t, {})
                if w.get("status") != "ok":
                    msgs.setdefault((m, t), []).append(w.get("error", "")[:58])
    table(
        ["model", "begun at", "status over the 50 k", "message"],
        [
            [
                m,
                f"z_e{t}",
                ", ".join(
                    f"{s} {n}" for (a, b, s), n in raised.items() if (a, b) == (m, t)
                ),
                "; ".join(
                    f"{k} (×{n})" for k, n in Counter(msgs.get((m, t), [])).items()
                )
                or "–",
            ]
            for m in MODELS
            for t in ("0", "1")
        ],
    )
    SUMMARY["walk"] = {f"{a}|{b}|{s}": n for (a, b, s), n in raised.items()}
    agree = sum(
        c["production_walk_from_top"]["1"].get("status") == "ok"
        and abs(c["production_walk_from_top"]["1"]["z"] - label_points(c)["max#1"]["z"])
        <= 1e-4 * label_points(c)["max#1"]["z"]
        for m in MODELS
        for c in cells[m]
    )
    n_ext = sum(
        len(c["scan_above_e2"][l]["extrema"])
        for m in MODELS
        for c in cells[m]
        for l in ("tight", "prod")
    )
    SUMMARY["scan_extrema_above_e2"] = n_ext
    SUMMARY["walk_e1_is_max1"] = agree
    out(
        f"The search begun at z_e1 returns max#1 (within 1e-4 in z, `root_scalar`'s rtol) at {agree}/100. The harness's "
        f"scan of dT/dz above z_e2 (from z_e0, both levels) found {n_ext} extrema over the 100 cells."
    )
    out()

    out("### A.1a Why the search begun at z_e1 misses on QCD: its first step")
    out()
    out(
        "The step is 2π/(16·ω_eff) where ω_eff² > 0, else 1e-3·z. Read at N = 1 (z_e1) from the "
        "recorded ω_eff²(z_init); a step over 1 leaves the window at once. Shown where the search "
        "raised or returned an extremum other than max#1, with the range elsewhere."
    )
    out()
    rows, rest = [], {m: [] for m in MODELS}
    for m in MODELS:
        for c in cells[m]:
            P = label_points(c)
            w = c["production_walk_from_top"]["1"]
            o2 = P["N=1"]["compute_checks"]["omega_WKB_sq_init"]
            step = (
                None if o2 <= 0 else 2 * math.pi / (16 * math.sqrt(o2)) / P["N=1"]["z"]
            )
            if w["status"] == "ok":
                got = min(
                    (l for l in P if not l.startswith("N=")),
                    key=lambda l: abs(P[l]["z"] / w["z"] - 1),
                )
            else:
                got = "raised " + w["error"].split(":")[0]
            if got == "max#1":
                rest[m].append(step)
            else:
                rows.append(
                    [
                        m,
                        kfmt(c["k_inv_Mpc"]),
                        "ω_eff² < 0" if step is None else f"{step:.3f}",
                        got,
                    ]
                )
    SUMMARY["walk_e1_misses"] = rows
    SUMMARY["walk_e1_step_elsewhere"] = {m: [min(v), max(v)] for m, v in rest.items()}
    table(["model", "k", "first step / z", "the search"], rows)
    out(
        "Elsewhere it returns max#1, with first step / z "
        + "; ".join(f"{min(v):.3f} – {max(v):.3f} ({m})" for m, v in rest.items())
        + "."
    )
    out()

    out("### A.1b K's 2θ admixture and own error against depth, at top 0")
    out()
    rows = []
    adm = SUMMARY["admixture"] = {}
    for m in MODELS:
        Ns = sorted(
            {
                round(a["N"], 2)
                for c in cells[m]
                for a in c["tops"]["0"]["against_depth"]
            }
        )
        for N in Ns:
            aa = [
                a
                for c in cells[m]
                for a in c["tops"]["0"]["against_depth"]
                if round(a["N"], 2) == N
            ]
            v = [a["admixture"] for a in aa if a["admixture"] is not None]
            adm[f"{m}|{N:g}"] = [
                len(v),
                med(v),
                min(v, default=None),
                max(v, default=None),
            ]
            rows.append(
                [
                    m,
                    f"{N:g}",
                    f"{min(a['x_T'] for a in aa):.3g} – {max(a['x_T'] for a in aa):.3g}",
                    f"{len(v)}/{len(aa)}",
                    e(med(v)),
                    rng(v),
                    rng((a.get("K_error") or {}).get("alpha_rel") for a in aa),
                    rng(a.get("alpha") for a in aa),
                ]
            )
    table(
        [
            "model",
            "N",
            "x_T",
            "k with a figure",
            "admixture, median",
            "admixture, range",
            "K's own error in α",
            "α",
        ],
        rows,
    )
    B = [c["B"] for m in MODELS for c in cells[m]]
    dj = {m: rng(c["delta_j"] for c in cells[m]) for m in MODELS}
    out(
        f"Beside it: B = {rng(B)}; δ_j {dj['LambdaCDM']} (LambdaCDM), {dj['QCD']} (QCD). No figure "
        "means the stretch holds under 4 cycles or 33 step ends (terms.md §A.3)."
    )
    out()
    same = tot = below = below_same = 0
    for m in MODELS:
        for c in cells[m]:
            two = {round(a["N"], 2): a for a in c["tops"]["2"]["against_depth"]}
            for t in ("0", "1"):
                for a in c["tops"][t]["against_depth"]:
                    b = two.get(round(a["N"], 2))
                    if b:
                        tot += 1
                        q = (
                            a["admixture"] == b["admixture"]
                            and a["alpha"] == b["alpha"]
                        )
                        same += q
                        if a["N"] > 2.01:
                            below += 1
                            below_same += q
    out(
        f"At the depths all tops reach, the admixture and α equal top 2's at {same}/{tot}: "
        f"{below_same}/{below} below z_e2, and {same - below_same}/{tot - below} at z_e2 itself, where α is "
        "equal and the fit differs, its window ending on top 2's last step."
    )
    out()

    grow = {}
    for m in MODELS:
        v = []
        for c in cells[m]:
            a = {
                round(q["N"], 2): q["admixture"]
                for q in c["tops"]["0"]["against_depth"]
            }
            if a.get(2.0) is not None and a.get(0.0) is not None:
                v.append(a[0.0] / a[2.0])
        grow[m] = [len(v), min(v), med(v), max(v)]
        out(
            f"Growth of the admixture from N = 2 to N = 0, per k, where both exist, {m}: {len(v)} k, "
            f"median ×{med(v):.3g} ({min(v):.3g} – {max(v):.3g})."
        )
    SUMMARY["admixture_growth"] = grow
    out()

    out("### A.1c Per k")
    out()
    for m in MODELS:
        out(f"**{m}**")
        out()
        table(
            ["k (1/Mpc)"]
            + [f"K steps, top {t}" for t in TOPS]
            + [f"K error at top {t}" for t in TOPS]
            + ["K error at z_e2"]
            + ["admixture at N = 2", "at N = 1", "at N = 0"],
            [
                [kfmt(c["k_inv_Mpc"])]
                + [c["tops"][t]["K_steps"] for t in TOPS]
                + [e(c["tops"][t]["K_error_at_top"]["alpha_rel"], 1) for t in TOPS]
                + [e(c["tops"]["0"]["K_error_at_e2"]["alpha_rel"], 1)]
                + [
                    e(
                        next(
                            a["admixture"]
                            for a in c["tops"]["0"]["against_depth"]
                            if abs(a["N"] - N) < 1e-6
                        ),
                        1,
                    )
                    for N in (2.0, 1.0, 0.0)
                ]
                for c in cells[m]
            ],
        )


def main():
    run_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    cells = load(run_dir)
    pts = {m: [label_points(c) for c in cells[m]] for m in MODELS}
    qs = {m: [{l: quantities(p) for l, p in P.items()} for P in pts[m]] for m in MODELS}
    labels = {}
    for m in MODELS:
        ls = {l for P in pts[m] for l in P}
        labels[m] = sorted(ls, key=lambda l: med(P[l]["N"] for P in pts[m] if l in P))
    out("# Prompt 28a, Part A: the tables")
    out()
    out(
        f"Generated by `d28a_tables_a.py` from `{run_dir.name}`: 100 cells, every one `ok`, each "
        "checked against its checkpoint record's SHA-256. Errors are fractions of the local "
        "envelopes of `terms.md` §A.2. A cell “median (min – max)” is over the 50 k. Labels are "
        "`terms.md` §C's: `N=<n>` a fixed depth in e-folds inside the horizon; `min#j`, `max#j` the "
        "j-th extremum of each kind from the shallowest. `min#1` is D9's minimum #1, `max#2` today's "
        "stop."
    )
    out()

    # A.0 controls
    out("## A.0 The controls (Q7)")
    out()
    eq28 = sum(c["control_28"]["all_equal"] for m in MODELS for c in cells[m])
    st28 = sum(
        s["equal"] for m in MODELS for c in cells[m] for s in c["control_28"]["stops"]
    )
    nst = sum(len(c["control_28"]["stops"]) for m in MODELS for c in cells[m])
    ks = sum(
        c["control_28"]["phase_K_steps_28"] == c["control_28"]["phase_K_steps_now"]
        for m in MODELS
        for c in cells[m]
    )
    today = sum(c["control"]["bit_for_bit"] for m in MODELS for c in cells[m])
    rep = sum(
        c["levels"][l]["samples_equal"] and c["levels"][l]["stop_equal"]
        for m in MODELS
        for c in cells[m]
        for l in ("prod", "tight", "tightest")
    )
    e0 = sum(
        c["exit_standin"]["z_exit_subh_e0_equals_z_exit"]
        for m in MODELS
        for c in cells[m]
    )
    moved = Counter()
    worst = {"0": 0.0, "1": 0.0}
    for m in MODELS:
        for P in pts[m]:
            for l, p in P.items():
                two = p["tops"].get("2", {})
                if two.get("status") != "ok":
                    continue
                for t in ("1", "0"):
                    r = p["tops"][t]
                    if r["status"] != "ok":
                        moved[(t, "not covered")] += 1
                        continue
                    same = all(
                        r["c"][x]["value"] == two["c"][x]["value"] for x in ("T", "dT")
                    )
                    moved[(t, "equal" if same else "moved")] += 1
                    for x in ("T", "dT"):
                        worst[t] = max(
                            worst[t], abs(r["c"][x]["value"] / two["c"][x]["value"] - 1)
                        )
    SUMMARY["controls"] = {
        "p28_cells": eq28,
        "p28_stops": [st28, nst],
        "K_steps": ks,
        "today": today,
        "replicas": rep,
        "e0": e0,
        "moved": {f"{a}|{b}": n for (a, b), n in moved.items()},
        "moved_worst": worst,
    }
    table(
        ["control", "held"],
        [
            ["today's stop equals `numeric_T_stop` bit for bit", f"{today}/100"],
            [
                "top 2 reproduces prompt 28's records, every field of `CONTROL_FIELDS`, bit for bit",
                f"{eq28}/100 cells, {st28}/{nst} stops",
            ],
            ["K's accepted steps at top 2 equal prompt 28's", f"{ks}/100"],
            [
                "dense replicas equal the calls' samples and stop (three levels)",
                f"{rep}/300",
            ],
            ["`z_exit_subh_e0` equals the stored `z_exit` bit for bit", f"{e0}/100"],
            [
                "(c) in T and dT/dz at top 1 equals top 2's, at every point top 2 covers",
                f"{moved[('1', 'equal')]}/{sum(n for (t, _), n in moved.items() if t == '1')}"
                f" (largest relative change {e(worst['1'])})",
            ],
            [
                "the same at top 0",
                f"{moved[('0', 'equal')]}/{sum(n for (t, _), n in moved.items() if t == '0')}"
                f" (largest relative change {e(worst['0'])})",
            ],
        ],
    )

    part_tops(cells)

    # A.2 points
    out("## A.2 The points, and x_T's spread over k (Q2)")
    out()
    P2 = SUMMARY["points"] = {}
    for m in MODELS:
        rows = []
        for l in labels[m]:
            pp = [P[l] for P in pts[m] if l in P]
            x = [p["x_T"] for p in pp]
            top_used = Counter(highest(p)[0] for p in pp)
            m0 = [p["margin_below_top"]["0"] for p in pp]
            P2[f"{m}|{l}"] = {
                "n": len(pp),
                "x_T": [min(x), med(x), max(x)],
                "spread": max(x) / min(x) - 1,
                "N": [min(p["N"] for p in pp), max(p["N"] for p in pp)],
                "omega2_neg": sum(
                    p["compute_checks"]["compute_would_refuse"] for p in pp
                ),
                "top_used": {str(a): b for a, b in top_used.items()},
            }
            rows.append(
                [
                    l,
                    len(pp),
                    f"{med(x):.4g}",
                    f"{min(x):.4g} – {max(x):.4g}",
                    f"{100 * (max(x) / min(x) - 1):.2g} %",
                    f"{min(p['N'] for p in pp):.3f} – {max(p['N'] for p in pp):.3f}",
                    f"{min(q['efolds'] for q in m0):.2f} – {max(q['efolds'] for q in m0):.2f}",
                    f"{min(q['rad'] for q in m0):.2f} – {max(q['rad'] for q in m0):.2f}",
                    f"{min(p['margin_below_e2_rad'] for p in pp):.2f} – {max(p['margin_below_e2_rad'] for p in pp):.2f}",
                    f"{sum(p['compute_checks']['compute_would_refuse'] for p in pp)}",
                    ", ".join(
                        f"top {a}: {b}" for a, b in sorted(top_used.items(), key=str)
                    ),
                ]
            )
        out(f"**{m}**")
        out()
        table(
            [
                "label",
                "k",
                "x_T, median",
                "x_T, range",
                "x_T, max/min − 1",
                "N",
                "margin below z_e0 (e-folds)",
                "(rad)",
                "margin below z_e2 (rad)",
                "k with ω_eff² < 0 (compute() refuses)",
                "(c) read at",
            ],
            rows,
        )

    # A.3 numerical side
    out("## A.3 The numerical side (Q3)")
    out()
    for m in MODELS:
        out(f"**{m}**, median (min – max) over k")
        out()
        g = lambda f: [f(P[l]) for P in pts[m] if l in P]  # noqa: E731
        rows = []
        for l in labels[m]:
            rows.append(
                [
                    l,
                    rmm(g(lambda p: p["a"]["err"]["value"])),
                    rmm(g(lambda p: p["a"]["err_last_efold"]["value"])),
                    e(max(g(lambda p: p["a"]["ref_own"]["value"])), 1),
                    rmm(g(lambda p: p["b"]["consumer"]["T"]["value"])),
                    rmm(g(lambda p: p["b"]["consumer"]["T_last_efold"]["value"])),
                    e(max(g(lambda p: p["b"]["consumer"]["ref_T"]["value"])), 1),
                    rmm(g(lambda p: p["b"]["consumer"]["dT"]["value"])),
                    rmm(g(lambda p: p["b"]["consumer"]["dT_last_efold"]["value"])),
                    e(max(g(lambda p: p["b"]["consumer"]["ref_dT"]["value"])), 1),
                    rng(g(lambda p: p["b"]["solver"]["T_above_switch"]["value"])),
                    rng(g(lambda p: p["b"]["solver"]["dT_above_switch"]["value"])),
                    rng(g(lambda p: p["switch"]["dx_T"])),
                ]
            )
        table(
            [
                "label",
                "(a) f, region",
                "(a) f, last e-fold",
                "f's reference, largest",
                "(b) consumer T, region",
                "last e-fold",
                "its reference, largest",
                "(b) consumer dT/dz, region",
                "last e-fold",
                "its reference, largest",
                "solver's own T",
                "solver's own dT/dz",
                "Δx_T at the switch node (rad)",
            ],
            rows,
        )

    # A.4 representation side
    out("## A.4 The representation side (Q4)")
    out()
    R4 = SUMMARY["bar"] = {}
    for m in MODELS:
        rows = []
        for l in labels[m]:
            rr = [(P[l], highest(P[l])[1]) for P in pts[m] if l in P]
            n_none = sum(r is None for _, r in rr)
            rr = [(p, r) for p, r in rr if r is not None]
            c = [r["c"] for _, r in rr]
            both = sum(x["holds_T"] and x["holds_dT"] for x in c)
            R4[f"{m}|{l}"] = {
                "holds_T": sum(x["holds_T"] for x in c),
                "holds_dT": sum(x["holds_dT"] for x in c),
                "both": both,
                "read": len(c),
                "LG": sum(x["WKB_violation"]["fires"] for x in c),
            }
            rows.append(
                [
                    l,
                    len(c) if not n_none else f"{len(c)} ({n_none} not covered)",
                    rmm([x["T"]["value"] for x in c]),
                    e(max(x["ref_T"]["value"] for x in c), 1),
                    rmm([x["dT"]["value"] for x in c]),
                    e(max(x["ref_dT"]["value"] for x in c), 1),
                    sum(x["holds_T"] for x in c),
                    sum(x["holds_dT"] for x in c),
                    both,
                    e(
                        max(
                            max(
                                abs(x["match"]["dT_rel"]),
                                abs(x["match"]["dTprime_rel"]),
                            )
                            for x in c
                        ),
                        1,
                    ),
                    sum(x["WKB_violation"]["fires"] for x in c),
                    e(max(x["K_error"]["alpha_rel"] for x in c), 1),
                    rmm([x["admixture"]["admixture"] for x in c], 1),
                    sum(x["admixture"]["admixture"] is None for x in c),
                ]
            )
        out(f"**{m}**")
        out()
        table(
            [
                "label",
                "k read",
                "(c) T",
                "reference, largest",
                "(c) dT/dz",
                "reference, largest",
                "bar holds, T",
                "bar holds, dT/dz",
                "bar holds, both",
                "match, largest",
                "LG diagnostic fires",
                "K's own error in α, largest",
                "2θ admixture",
                "k with no admixture figure",
            ],
            rows,
        )

    out("### A.4b Its parts, against the representation evaluated directly")
    out()
    out(
        "`lnM` is |Δ ln M|; `dlnM` is |Δ dlnM/dz|/ω; `phi` in radians; `omega` is |Δω|/ω, the derivative of the consumer's φ spline; `rep_T`, `rep_dT` the "
        "representation evaluated directly against T_tight, per M and per Mω. Median (max) over k; the "
        "first e-fold below the point, and the rest down to z_e6, nodes and log-midpoints."
    )
    out()
    parts = ("lnM", "dlnM", "phi", "omega", "rep_T", "rep_dT")
    SP = SUMMARY["split"] = {}
    for m in MODELS:
        rows = []
        for l in labels[m]:
            ss = [highest(P[l])[1] for P in pts[m] if l in P]
            ss = [r["split"] for r in ss if r is not None]
            row = [l]
            for reg in ("first_efold", "rest"):
                for q in parts:
                    v = [s[q][reg]["value"] for s in ss if s[q].get(reg)]
                    SP[f"{m}|{l}|{reg}|{q}"] = [med(v), max(v)]
                    row.append(f"{e(med(v), 1)} ({e(max(v), 1)})")
            rows.append(row)
        out(f"**{m}**")
        out()
        table(
            ["label"]
            + [f"{q}, first e-fold" for q in parts]
            + [f"{q}, rest" for q in parts],
            rows,
        )

    # A.4c bar failures QCD
    out("### A.4c Every k where the bar fails (QCD and LambdaCDM)")
    out()
    for m in MODELS:
        rows = []
        for i, c in enumerate(cells[m]):
            bad = []
            for l in labels[m]:
                q = qs[m][i].get(l)
                if q and "holds" in q and not q["holds"]:
                    bad.append(
                        l
                        + (
                            ""
                            if not q["holds_T"] and not q["holds_dT"]
                            else (" (T)" if not q["holds_T"] else " (dT)")
                        )
                    )
            if bad:
                rows.append([kfmt(c["k_inv_Mpc"]), len(bad), ", ".join(bad)])
        out(
            f"**{m}** ({len(rows)} of 50 k fail at some label; unmarked: both T and dT/dz)"
        )
        out()
        if m == "LambdaCDM" and len(rows) == 50 and len({r[2] for r in rows}) < 4:
            rows = [
                [f"×{n}", len(b.split(", ")), b]
                for b, n in Counter(r[2] for r in rows).items()
            ]
        table(["k", "labels failing", "which"], rows)

    # A.4d in-band
    out("### A.4d QCD: declared points newly inside the WKB band")
    out()
    rows = []
    for l in labels["QCD"]:
        g = []
        for c, P in zip(cells["QCD"], pts["QCD"]):
            _, r = highest(P[l]) if l in P else (None, None)
            for pt in r["c"]["new_points_in_band"] if r else []:
                g.append((c["k_inv_Mpc"], pt))
        if not g:
            rows.append([l, 0, "–", "–", "–", "–", "–"])
            continue
        ks_ = [k for k, _ in g]
        rows.append(
            [l, len(g), f"{kfmt(min(ks_))} – {kfmt(max(ks_))}"]
            + [
                rng(pt.get(f"{side}_{x}") for _, pt in g)
                for side in SIDES
                for x in ("T", "dT")
            ]
        )
    table(
        [
            "label",
            "k with one",
            "k",
            "on its interval, T",
            "dT/dz",
            "above it, T",
            "dT/dz",
        ],
        rows,
    )

    out(
        "### A.4e Declared points with no interval above them in the band, or over 1e-7 in dT/dz on their interval (I1)"
    )
    out()
    rows = []
    for l in labels["QCD"]:
        for c, P in zip(cells["QCD"], pts["QCD"]):
            _, r = highest(P[l]) if l in P else (None, None)
            for pt in r["c"]["new_points_in_band"] if r else []:
                if pt["above_intervals"] == 0 or (pt["holding_dT"] or 0) > 1e-7:
                    rows.append(
                        [
                            l,
                            kfmt(c["k_inv_Mpc"]),
                            f"{pt['z']:.5g}",
                            pt["above_intervals"],
                            e(pt["holding_T"]),
                            e(pt["holding_dT"]),
                            e(r["c"]["bar_dT"]),
                            (
                                "–"
                                if pt["holding_dT"] is None
                                else f"{pt['holding_dT'] / r['c']['bar_dT']:.2g}"
                            ),
                        ]
                    )
    SUMMARY["first_interval"] = rows
    table(
        [
            "label",
            "k",
            "point z",
            "intervals above it",
            "(c) T on its interval",
            "(c) dT/dz there",
            "bar in dT/dz",
            "over the bar by",
        ],
        rows,
    )

    # A.5 crossing
    out("## A.5 The crossing (Q4)")
    out()
    out(
        "Per k: the first label, going shallower from the deepest, at which (c) exceeds (b)'s consumer "
        "(terms.md §C, Q8-d). “None” means (c) ≤ (b) at every label."
    )
    out()
    X = SUMMARY["crossing"] = {}
    per_k = {m: [] for m in MODELS}
    for m in MODELS:
        for i, c in enumerate(cells[m]):
            row = {"k": c["k_inv_Mpc"]}
            for x in ("T", "dT"):
                row[x] = None
                for l in reversed(labels[m]):
                    q = qs[m][i].get(l)
                    if q and "rep_T" in q and q[f"rep_{x}"] > q[f"num_{x}"]:
                        row[x] = l
                        break
            per_k[m].append(row)
        for x in ("T", "dT"):
            cnt = Counter(r[x] for r in per_k[m])
            X[f"{m}|{x}"] = {str(a): b for a, b in cnt.items()}
    rows = []
    for m in MODELS:
        for x in ("T", "dT"):
            cnt = Counter(r[x] for r in per_k[m])
            order = [l for l in labels[m] if l in cnt] + ([None] if None in cnt else [])
            Ns = [qs[m][i][r[x]]["N"] for i, r in enumerate(per_k[m]) if r[x]]
            xs = [qs[m][i][r[x]]["x_T"] for i, r in enumerate(per_k[m]) if r[x]]
            X[f"{m}|{x}|N"] = [med(Ns), min(Ns), max(Ns), len(Ns)]
            rows.append(
                [
                    m,
                    "T" if x == "T" else "dT/dz",
                    ", ".join(f"{l or 'none'} ×{cnt[l]}" for l in order),
                    f"{med(Ns):.2f} ({min(Ns):.2f} – {max(Ns):.2f})",
                    f"{med(xs):.3g} ({min(xs):.3g} – {max(xs):.3g})",
                ]
            )
    table(
        [
            "model",
            "in",
            "first label at which (c) > (b), over k",
            "N there, median (range)",
            "x_T there",
        ],
        rows,
    )
    out("**On the medians over k:** (c) against (b), per label.")
    out()
    MD = SUMMARY["medians"] = {}
    for m in MODELS:
        rows = []
        for l in labels[m]:
            qq = [Q[l] for Q in qs[m] if l in Q and "S" in Q[l]]
            v = {
                x: med(q[x] for q in qq)
                for x in ("num_T", "rep_T", "num_dT", "rep_dT", "f", "S", "S_f")
            }
            v["S_max"], v["S_f_max"] = max(q["S"] for q in qq), max(
                q["S_f"] for q in qq
            )
            v["n"] = len(qq)
            v["both"] = sum(q["holds"] for q in qq)
            MD[f"{m}|{l}"] = v
            rows.append(
                [l, len(qq)]
                + [
                    e(v["num_T"]),
                    e(v["rep_T"]),
                    "yes" if v["rep_T"] <= v["num_T"] else "**no**",
                ]
                + [
                    e(v["num_dT"]),
                    e(v["rep_dT"]),
                    "yes" if v["rep_dT"] <= v["num_dT"] else "**no**",
                ]
                + [
                    e(v["f"]),
                    e(v["S"]),
                    e(v["S_max"]),
                    e(v["S_f"]),
                    e(v["S_f_max"]),
                    v["both"],
                ]
            )
        out(f"**{m}**")
        out()
        table(
            [
                "label",
                "k",
                "E_num^T",
                "E_rep^T",
                "rep ≤ num, T",
                "E_num^dT",
                "E_rep^dT",
                "rep ≤ num, dT/dz",
                "E_f",
                "S, median",
                "S, largest",
                "S_f, median",
                "S_f, largest",
                "bar holds, both",
            ],
            rows,
        )
    out("**QCD per k**")
    out()
    table(
        ["k", "crossing in T", "crossing in dT/dz"],
        [[kfmt(r["k"]), r["T"] or "none", r["dT"] or "none"] for r in per_k["QCD"]],
    )

    # A.6 criteria
    out("## A.6 The criteria Q8-a to Q8-d, applied as terms.md §C states them")
    out()
    C = SUMMARY["criteria"] = {}
    rows = []
    for m in MODELS:
        L = labels[m]
        md = {l: MD[f"{m}|{l}"] for l in L}
        full = {l: md[l]["n"] for l in L}
        ref = md["max#2"]["both"]
        a = next((l for l in L if md[l]["both"] >= ref), None)
        b = min(L, key=lambda l: (md[l]["S"], L.index(l)))
        c_ = min(L, key=lambda l: (md[l]["S_f"], L.index(l)))
        ok = [
            md[l]["rep_T"] <= md[l]["num_T"] and md[l]["rep_dT"] <= md[l]["num_dT"]
            for l in L
        ]
        d = next((L[i] for i in range(len(L)) if all(ok[i:])), None)
        d_alt = next((L[i] for i in range(len(L)) if ok[i]), None)
        C[m] = {
            "a": a,
            "b": b,
            "c": c_,
            "d": d,
            "shallowest_ok": d_alt,
            "today_both": ref,
            "k_read": {l: n for l, n in full.items() if n != 50},
        }
        for name, l in (
            ("Q8-a (the bar)", a),
            ("Q8-b (minimax)", b),
            ("Q8-c (minimax with f)", c_),
            ("Q8-d (the crossing)", d),
        ):
            if l is None:
                rows.append([name, m, "not established"] + ["–"] * 8)
                continue
            v = md[l]
            p = P2[f"{m}|{l}"]
            rows.append(
                [
                    name,
                    m,
                    l,
                    f"{p['x_T'][1]:.3g}",
                    e(v["f"]),
                    e(v["num_T"]),
                    e(v["num_dT"]),
                    e(v["rep_T"]),
                    e(v["rep_dT"]),
                    f"{v['both']}/{v['n']}",
                    p["omega2_neg"],
                ]
            )
    table(
        [
            "criterion",
            "model",
            "picks",
            "x_T",
            "E_f",
            "E_num^T",
            "E_num^dT",
            "E_rep^T",
            "E_rep^dT",
            "bar holds, both",
            "k with ω_eff² < 0",
        ],
        rows,
    )
    out(
        "**What sets S** (the largest of the four errors), a count over the 50 k, and where (b)'s dT/dz is worst:"
    )
    out()
    rows = []
    for m in MODELS:
        for l in labels[m]:
            cnt, z_disc, n_dT = Counter(), 0, 0
            for P, Q in zip(pts[m], qs[m]):
                if l not in Q or "S" not in Q[l]:
                    continue
                k_ = max(("num_T", "num_dT", "rep_T", "rep_dT"), key=lambda x: Q[l][x])
                cnt[k_] += 1
                if k_ == "num_dT":
                    n_dT += 1
                    z_disc += (
                        abs(P[l]["b"]["consumer"]["dT"]["z"] / 8.6448e11 - 1) < 0.02
                    )
            SUMMARY.setdefault("sets_S", {})[f"{m}|{l}"] = dict(
                cnt, at_discontinuity=z_disc
            )
            rows.append(
                [m, l]
                + [cnt[x] for x in ("num_T", "num_dT", "rep_T", "rep_dT")]
                + ["–" if m == "LambdaCDM" else f"{z_disc}/{n_dT}"]
            )
    table(
        [
            "model",
            "label",
            "(b) T",
            "(b) dT/dz",
            "(c) T",
            "(c) dT/dz",
            "of (b) dT/dz, worst within 2 % of QCD's discontinuity z = 8.6448e11",
        ],
        rows,
    )
    for m in MODELS:
        L = labels[m]
        for key in ("S", "S_f"):
            o = sorted(L, key=lambda l: MD[f"{m}|{l}"][key])[:4]
            out(
                f"- {m}, the four smallest median {key}: "
                + "; ".join(f"{l} {e(MD[f'{m}|{l}'][key], 6)}" for l in o)
            )
    out(
        f"- Bar (both) at today's `max#2`: LambdaCDM {C['LambdaCDM']['today_both']}, QCD {C['QCD']['today_both']} of 50."
    )
    out()

    # A.7 density
    out("## A.7 Position against density (Q5)")
    out()
    SUMMARY["density"] = {}
    for m in MODELS:
        d = C[m]["d"] or C[m]["shallowest_ok"] or labels[m][0]
        rows = []
        for l in dict.fromkeys(("max#2", "min#1", d)):
            pp = [P[l] for P in pts[m] if l in P and P[l]["density"]["status"] == "ok"]
            row = [l, len(pp)]
            for get in (
                lambda q: q["a"]["err_last_efold"]["value"],
                lambda q: q["a"]["err"]["value"],
                lambda q: q["b"]["consumer"]["T"]["value"],
                lambda q: q["b"]["consumer"]["dT"]["value"],
            ):
                o, r = [get(p) for p in pp], [get(p["density"]) for p in pp]
                f = [x / y for x, y in zip(o, r)]
                SUMMARY["density"].setdefault(f"{m}|{l}", []).append(
                    [med(o), med(r), med(f), min(f), max(f)]
                )
                row.append(
                    f"{e(med(o))} → {e(med(r))}; ÷{med(f):.3g} ({min(f):.3g} – {max(f):.3g})"
                )
            rows.append(row)
        out(
            f"**{m}** (Q8-d's point: `{C[m]['d'] or 'not established'}`; the third row is `{d}`)"
        )
        out()
        table(
            [
                "label",
                "k",
                "(a) f, last e-fold",
                "(a) f, region",
                "(b) consumer T",
                "(b) consumer dT/dz",
            ],
            rows,
        )
    chk = Counter()
    for m in MODELS:
        for P in pts[m]:
            for p in P.values():
                q = p["density"]
                chk[
                    q["status"],
                    q.get("samples_at_original_nodes_equal"),
                    q.get("replica_equal"),
                ] += 1
                chk["moved" if q.get("z_sw_moved") else "sw same"] += 1
    out(
        "Each entry: production's grid → refined by two, medians; then the per-k factor, median (range). "
        f"Checks over every point (status, samples at production's nodes equal, replica equal): {dict(chk)}."
    )
    out()
    SUMMARY["density_checks"] = {str(a): b for a, b in chk.items()}
    out(
        "**Moving the point**, beside it: the factor in the median from today's `max#2`."
    )
    out()
    rows = []
    for m in MODELS:
        d = C[m]["d"] or C[m]["shallowest_ok"] or labels[m][0]
        t = MD[f"{m}|max#2"]
        for l in dict.fromkeys(("min#1", d)):
            v = MD[f"{m}|{l}"]
            rows.append(
                [m, f"max#2 → {l}"]
                + [f"÷{t[x] / v[x]:.3g}" for x in ("f", "num_T", "num_dT")]
            )
    table(["model", "move", "(a) f, region", "(b) T", "(b) dT/dz"], rows)

    out_dir.mkdir(parents=True, exist_ok=True)
    SUMMARY["labels"] = labels
    SUMMARY["script_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    SUMMARY["run"] = run_dir.name
    (out_dir / "tables_partA.md").write_text("\n".join(LINES) + "\n")
    (out_dir / "summary_partA.json").write_text(json.dumps(SUMMARY, indent=1))


SIDES = ("holding", "above")

if __name__ == "__main__":
    main()
