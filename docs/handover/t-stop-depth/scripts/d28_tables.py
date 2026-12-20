"""
handover prompt 28 §3.1: the record's tables, from the four registered runs' records alone.

    python -B d28_tables.py PARTA_RUN_DIR PARTB_RUN_DIR TOPUP_RUN_DIR OUT_DIR

reads:
- Part A's checkpoint (`depth-prod`) and each cell's full JSON in its `cells/`, each checked against
  the checkpoint's `cell_json_sha256`;
- Part B's main checkpoint (`depth-fixture`) and the top-up's (`depth-fixture-topup`). The top-up's
  ten cells stand in for the main run's ten `not reached`, and nothing else is replaced;
- prompt 25's checkpoint, for expectation 1.

Writes `OUT_DIR/tables_partA.md`, `OUT_DIR/tables_partB.md` and `OUT_DIR/summary.json`, the last
holding every figure the record's answers quote. Every figure is a reading of a record; nothing is
fitted. No Ray, no datastore, no lock.
"""

import hashlib
import json
import statistics
import sys
from math import exp, isfinite, log, sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import d28_common as CM  # noqa: E402

REPO = CM.REPO
P25_CHECKPOINT = (
    REPO
    / "docs"
    / "handover"
    / "residue-25"
    / "out"
    / "run-residue"
    / "checkpoint.jsonl"
)
TERMS = ("f", "Tnum", "Tphase", "Tamp", "G")
L_LEVEL = {"Tphase": 1.5e-7, "Tamp": 1.7e-8}
DEPTHS = (2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0)
BS = (0.0, 0.2)
LADDER = {
    "together": (980.0, 1e4, 1e5, 1e6, 1e7, 1e8),
    "T-first": (980.0, 1e4, 1e5, 1e6, 1e7),
    "q-smooth": (980.0, 1e4, 1e5, 1e6, 1e7),
}
#: the two cells that ran through the laptop's sleep (2026-12-19 09:57:43 to about 15:30): their
#: values are normal, their walls are not
SLEPT_THROUGH = {"b=0|N=3|Ep|together|1e+07", "b=0|N=3|R|together|1e+07"}
#: the sleep as `pmset -g log` records it: 'Clamshell Sleep' at 09:57:43, and 'DarkWake to
#: FullWake ... Using AC' at 16:42:38, on 2026-12-19 (the log's times and the checkpoint's
#: `recorded` are on the same clock). Every main-run cell whose span overlaps it has a
#: contaminated wall; its values are not affected (determinism, §2.5)
SLEEP = ("2026-12-19T09:57:43", "2026-12-19T16:42:38")


def e(x, p=2):
    if x is None:
        return "–"
    if isinstance(x, str):
        return x
    if not isfinite(x):
        return str(x)
    return f"{x:.{p}e}"


def rng(xs, p=2):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "–"
    lo, hi = min(xs), max(xs)
    return e(lo, p) if lo == hi else f"{e(lo, p)} – {e(hi, p)}"


def frng(xs, fmt="{:.2f}"):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "–"
    lo, hi = min(xs), max(xs)
    return fmt.format(lo) if lo == hi else f"{fmt.format(lo)} – {fmt.format(hi)}"


def load_run(run_dir, full=False):
    run_dir = Path(run_dir)
    out = {}
    for line in open(run_dir / "checkpoint.jsonl"):
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        data = rec["data"]
        if full and data.get("cell_json"):
            path = run_dir / "cells" / Path(data["cell_json"]).name
            if (
                hashlib.sha256(path.read_bytes()).hexdigest()
                != data["cell_json_sha256"]
            ):
                raise SystemExit(f"{path}: SHA-256 differs from the checkpoint's")
            data = dict(data, full=json.loads(path.read_text()))
        out[rec["unit"]] = {"data": data, "rec": rec}
    return out


# ================================================================================================
# Part A


def part_A(run_dir, lines, summary):
    cells = load_run(run_dir, full=True)
    by_model = {"LambdaCDM": [], "QCD": []}
    for unit, c in cells.items():
        d = c["data"]
        if d["status"] != "ok":
            raise SystemExit(f"Part A cell {unit} is {d['status']}")
        by_model[d["model"]].append(d["full"])
    for m in by_model:
        by_model[m].sort(key=lambda f: f["k_inv_Mpc"])
    S = summary["A"] = {}

    def out(text=""):
        lines.append(text)

    out("# Part A — the stops on production's models")
    out()
    out(
        f"From `{Path(run_dir).name}`: {len(cells)} cells, every one `ok`. Ranges are over the 50 k. "
        "Stops are numbered from the shallowest, 1 to 9, by x_T; their kinds alternate min, max. "
        "Errors are fractions of the local envelope (terms.md §A.2): f's for (a), T's or "
        "(1+z)T′'s for (b), M or M·ω for (c)."
    )
    out()

    # controls
    out("## A.0 The controls")
    out()
    out(
        "| model | today's stop = `numeric_T_stop` bit for bit | = prompt 17's json | = prompt 17's table (printed figures) | levels: replica = production (samples and stop) |"
    )
    out("|---|---|---|---|---|")
    ctl = {}
    for m, fs in by_model.items():
        bfb = sum(f["control"]["bit_for_bit"] for f in fs)
        js = [f["control"].get("p17_json") for f in fs]
        js_ok = sum(
            1 for j in js if j and j["z_equal"] and j["T_equal"] and j["Tprime_equal"]
        )
        js_n = sum(1 for j in js if j)
        tb = [f["control"].get("p17_table") for f in fs]
        tb_ok = sum(1 for t in tb if t and t["equal"])
        tb_n = sum(1 for t in tb if t)
        lev = sum(
            all(v["samples_equal"] and v["stop_equal"] for v in f["levels"].values())
            for f in fs
        )
        ctl[m] = {
            "bit_for_bit": bfb,
            "p17_json": [js_ok, js_n],
            "p17_table": [tb_ok, tb_n],
            "levels": lev,
            "n": len(fs),
        }
        out(
            f"| {m} | {bfb} of {len(fs)} | {js_ok} of {js_n} | {tb_ok} of {tb_n} | {lev} of {len(fs)} |"
        )
    S["controls"] = ctl
    out()

    # per-stop tables
    S["stops"] = {}
    for m, fs in by_model.items():
        n_stops = {len(f["stops"]) for f in fs}
        out(f"## A.1 {m}: the candidate stops ({sorted(n_stops)} per k)")
        out()
        per = {}
        for f in fs:
            st = sorted(f["stops"], key=lambda s: s["x_T"])
            for i, s in enumerate(st, 1):
                per.setdefault(i, []).append((f, s))
        S["stops"][m] = {}
        out(
            "| # | kind | today's (of 50) | reachable by today's search | x_T | e-folds inside | "
            "margin below z_e2, e-folds | margin, rad | QCD declared points between it and z_e6 (above junction) |"
        )
        out("|---|---|---|---|---|---|---|---|---|")
        for i, rows in sorted(per.items()):
            kinds = {s["kind"] for _, s in rows}
            today = sum(s["today"] for _, s in rows)
            pts = [len(s["declared_points_to_e6"]) for _, s in rows]
            above = [
                sum(p["above_junction"] for p in s["declared_points_to_e6"])
                for _, s in rows
            ]
            S["stops"][m][i] = {
                "kind": "/".join(sorted(kinds)),
                "today": today,
                "x_T": [min(s["x_T"] for _, s in rows), max(s["x_T"] for _, s in rows)],
                "N": [min(s["N"] for _, s in rows), max(s["N"] for _, s in rows)],
                "margin_efolds": [
                    min(s["margin_below_e2_efolds"] for _, s in rows),
                    max(s["margin_below_e2_efolds"] for _, s in rows),
                ],
                "margin_rad": [
                    min(s["margin_below_e2_rad"] for _, s in rows),
                    max(s["margin_below_e2_rad"] for _, s in rows),
                ],
                "declared_points": [min(pts), max(pts)],
            }
            out(
                f"| {i} | {'/'.join(sorted(kinds))} | {today} | "
                f"{'yes' if kinds == {'max'} else 'no'} | "
                f"{frng([s['x_T'] for _, s in rows])} | {frng([s['N'] for _, s in rows])} | "
                f"{frng([s['margin_below_e2_efolds'] for _, s in rows])} | "
                f"{frng([s['margin_below_e2_rad'] for _, s in rows])} | "
                + (
                    f"{min(pts)}–{max(pts)} ({min(above)}–{max(above)} above)"
                    if m == "QCD"
                    else "none (no declared points)"
                )
                + " |"
            )
        out()

        out(
            f"## A.2 {m}: (a) the source spline f and (b) the numerical T, at each stop (range over k)"
        )
        out()
        out(
            "| # | x_T | (a) f, region | (a) f, last e-fold | (a) reference's own | (b) solver T | (b) solver (1+z)T′ | "
            "(b) solver's reference own | (b) consumer T | (b) consumer (1+z)T′ | (b) consumer's reference own | "
            "Δx_T per interval at the switch node | Δx_f |"
        )
        out("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for i, rows in sorted(per.items()):
            ok = [(f, s) for f, s in rows if s["status"] == "ok"]
            g = lambda path: [_dig(s, path) for _, s in ok]  # noqa: E731
            rec = {
                "a_err": max(g("a.err.value")),
                "a_err_min": min(g("a.err.value")),
                "a_last": max(g("a.err_last_efold.value")),
                "a_ref": max(g("a.ref_own.value")),
                "b_solver_T": max(g("b.solver.T_above_switch.value")),
                "b_solver_dT": max(g("b.solver.dT_above_switch.value")),
                "b_consumer_T": max(g("b.consumer.T.value")),
                "b_consumer_T_min": min(g("b.consumer.T.value")),
                "b_consumer_dT": max(g("b.consumer.dT.value")),
                "dx_T": [min(g("switch.dx_T")), max(g("switch.dx_T"))],
            }
            S["stops"][m][i].update(rec)
            out(
                f"| {i} | {frng([s['x_T'] for _, s in ok])} | {rng(g('a.err.value'))} | "
                f"{rng(g('a.err_last_efold.value'))} | {rng(g('a.ref_own.value'))} | "
                f"{rng(g('b.solver.T_above_switch.value'))} | {rng(g('b.solver.dT_above_switch.value'))} | "
                f"{rng(g('b.solver.ref_T_above_switch.value'))} | {rng(g('b.consumer.T.value'))} | "
                f"{rng(g('b.consumer.dT.value'))} | {rng(g('b.consumer.ref_T.value'))} | "
                f"{frng(g('switch.dx_T'), '{:.3f}')} | {frng([2 * x for x in g('switch.dx_T')], '{:.3f}')} |"
            )
        out()

        out(f"## A.3 {m}: (c) the representation at each stop (range over k)")
        out()
        out(
            "| # | x_T | (c) T / M | (c) dT/dz / (M ω) | own error T (prod vs tight) | bar 10×own holds, T (of 50) | "
            "holds, dT (of 50) | reference's own | K's own error \\|α_t/α − 1\\| | K's error in R, stop → z_e6, rad | "
            "2θ admixture (window ≥ 4 cycles) | no figure (of 50) | max(δ_j, B) | match \\|ΔT\\|/amp | "
            "match \\|ΔT′\\|/(amp ω) | LG diagnostic fires (of 50) | ω² < 0 at z_init (of 50) |"
        )
        out("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for i, rows in sorted(per.items()):
            ok = [(f, s) for f, s in rows if s["status"] == "ok"]
            g = lambda path: [_dig(s, path) for _, s in ok]  # noqa: E731
            adm = g("c.admixture.admixture")
            rec = {
                "c_T": [min(g("c.T.value")), max(g("c.T.value"))],
                "c_dT": [min(g("c.dT.value")), max(g("c.dT.value"))],
                "own_T": [min(g("c.own_T.value")), max(g("c.own_T.value"))],
                "holds_T": sum(bool(x) for x in g("c.holds_T")),
                "holds_dT": sum(bool(x) for x in g("c.holds_dT")),
                "K_alpha": max(x for x in g("c.K_error.alpha_rel") if x is not None),
                "admixture": [
                    min((a for a in adm if a is not None), default=None),
                    max((a for a in adm if a is not None), default=None),
                ],
                "admixture_none": sum(a is None for a in adm),
                "beside": max(g("c.admixture.beside")),
                "match": max(g("c.match.dT_rel") + g("c.match.dTprime_rel")),
                "WKB_fires": sum(bool(x) for x in g("c.WKB_violation.fires")),
                "omega_neg": sum(
                    bool(x) for x in g("compute_checks.compute_would_refuse")
                ),
            }
            S["stops"][m][i].update(rec)
            out(
                f"| {i} | {frng([s['x_T'] for _, s in ok])} | {rng(g('c.T.value'))} | {rng(g('c.dT.value'))} | "
                f"{rng(g('c.own_T.value'))} | {rec['holds_T']} | {rec['holds_dT']} | {rng(g('c.ref_T.value'))} | "
                f"{rng(g('c.K_error.alpha_rel'))} | {rng(g('c.K_error.R_stop_to_e6_rad'))} | "
                f"{rng(adm)} | {rec['admixture_none']} | {rng(g('c.admixture.beside'))} | "
                f"{rng(g('c.match.dT_rel'))} | {rng(g('c.match.dTprime_rel'))} | {rec['WKB_fires']} | "
                f"{rec['omega_neg']} |"
            )
        out()
        reasons = {}
        for i, rows in sorted(per.items()):
            for f, s in rows:
                r = _dig(s, "c.admixture.reason")
                if r:
                    reasons.setdefault(i, set()).add(
                        r.split(" cycles")[0].rsplit(" ", 1)[0]
                    )
        if reasons:
            out(
                "Stops with no admixture figure: the stretch from the stop down to the floor "
                "(K's start, or the upper standoff edge of the highest declared point below the "
                "stop) holds under 4 cycles or 33 step ends (terms.md §A.3). Per stop: "
                + "; ".join(
                    f"#{i}: {sum(1 for f, s in per[i] if _dig(s, 'c.admixture.reason'))} of 50"
                    for i in sorted(reasons)
                )
                + "."
            )
            out()

    # QCD per k: (a) and (c)
    fs = by_model["QCD"]
    out("## A.4 QCD per k: (a) f's worst error per envelope at each stop")
    out()
    out("| k / Mpc | " + " | ".join(f"#{i}" for i in range(1, 10)) + " | today's # |")
    out("|---|" + "---|" * 10)
    for f in fs:
        st = sorted(f["stops"], key=lambda s: s["x_T"])
        today = next(i for i, s in enumerate(st, 1) if s["today"])
        out(
            f"| {f['k_inv_Mpc']:.3e} | "
            + " | ".join(
                e(_dig(s, "a.err.value"), 1) if s["status"] == "ok" else s["status"]
                for s in st
            )
            + f" | {today} |"
        )
    out()
    out(
        "## A.5 QCD per k: (c) the representation's worst T error / bar (10 × own), at each stop"
    )
    out()
    out(
        "A value ≤ 1 holds the bar. In brackets: QCD declared points between the stop and z_e6 that are newly inside the WKB band at this stop."
    )
    out()
    out("| k / Mpc | " + " | ".join(f"#{i}" for i in range(1, 10)) + " |")
    out("|---|" + "---|" * 9)
    new_rows = []
    for f in fs:
        st = sorted(f["stops"], key=lambda s: s["x_T"])
        cells_ = []
        for i, s in enumerate(st, 1):
            if s["status"] != "ok":
                cells_.append(s["status"])
                continue
            r = s["c"]["T"]["value"] / s["c"]["bar_T"]
            new = s["c"]["new_points_in_band"]
            cells_.append(f"{r:.2g}" + (f" [{len(new)}]" if new else ""))
            for p in new:
                new_rows.append((f["k_inv_Mpc"], i, s, p))
        out(f"| {f['k_inv_Mpc']:.3e} | " + " | ".join(cells_) + " |")
    out()

    # the bar, per stop: which k fail it, in T or in dT
    out(
        "## A.5b QCD: the bar's failures per stop, in T and in dT/dz (worst error / bar)"
    )
    out()
    fail = {}
    for f in fs:
        for i, s_ in enumerate(sorted(f["stops"], key=lambda s: s["x_T"]), 1):
            c = s_["c"]
            if not c["holds_T"] or not c["holds_dT"]:
                fail.setdefault(f["k_inv_Mpc"], {})[i] = c
    common = {k_ for k_, d_ in fail.items() if len(d_) == 9}
    out(
        "Every k at which some stop fails the bar. Each entry is T-ratio / dT-ratio, "
        "a ratio over 1 failing; '·' is a stop that holds both. LambdaCDM holds both at every "
        "stop and k."
    )
    out()
    out("| k / Mpc | " + " | ".join(f"#{i}" for i in range(1, 10)) + " |")
    out("|---|" + "---|" * 9)
    for k_ in sorted(fail):
        f = next(f for f in fs if f["k_inv_Mpc"] == k_)
        cells_ = []
        for i, s_ in enumerate(sorted(f["stops"], key=lambda s: s["x_T"]), 1):
            c = s_["c"]
            if c["holds_T"] and c["holds_dT"]:
                cells_.append("·")
            else:
                cells_.append(
                    f"{c['T']['value'] / c['bar_T']:.2g} / {c['dT']['value'] / c['bar_dT']:.2g}"
                )
        out(f"| {k_:.3e} | " + " | ".join(cells_) + " |")
    out()
    per_stop = {}
    for i in range(1, 10):
        ks = sorted(k_ for k_, d_ in fail.items() if i in d_)
        per_stop[i] = {
            "fail_T_or_dT": len(ks),
            "beyond_common": len([k_ for k_ in ks if k_ not in common]),
            "k_beyond_common": [k_ for k_ in ks if k_ not in common],
        }
    S["bar_fail"] = {"common": sorted(common), "per_stop": per_stop}
    out(
        f"Failing at every stop: {len(common)} k, "
        + ", ".join(f"{k_:.3g}" for k_ in sorted(common))
        + ". Failing in T or dT/dz, per stop (beyond those): "
        + "; ".join(
            f"#{i} {v['fail_T_or_dT']} ({v['beyond_common']})"
            for i, v in per_stop.items()
        )
        + "."
    )
    out()

    out(
        "## A.6 QCD: declared points newly inside the WKB band (inside at this stop, numerical at today's)"
    )
    out()
    if new_rows:
        out(
            "| k / Mpc | stop # | x_T | point z | discontinuity | (c) T on its interval | (c) dT on its interval | "
            "(c) T worst above it (R1's ripple) | own error above it | intervals above |"
        )
        out("|---|---|---|---|---|---|---|---|---|---|")
        for k, i, s, p in new_rows:
            out(
                f"| {k:.3e} | {i} | {s['x_T']:.2f} | {p['z']:.4e} | {p['discontinuity']} | "
                f"{e(p['holding_T'])} | {e(p['holding_dT'])} | {e(p['above_T'])} | "
                f"{e(p['above_own_T'])} | {p['above_intervals']} |"
            )
        S["new_points"] = [
            {
                "k": k,
                "stop": i,
                "x_T": s["x_T"],
                "z": p["z"],
                "discontinuity": p["discontinuity"],
                "holding_T": p["holding_T"],
                "above_T": p["above_T"],
                "above_own_T": p["above_own_T"],
            }
            for k, i, s, p in new_rows
        ]
    else:
        out("None.")
    out()

    # the bridge
    out(
        "## A.7 The bridge (§1.3 (d)): radians of T's phase per grid interval at the switch node"
    )
    out()
    out(
        "| model | # | x_T | production's grid Δx_T | fixture's 100/decade, b = 0 | fixture's, b = 0.2 | f: ×2 |"
    )
    out("|---|---|---|---|---|---|---|")
    for m, fs_ in by_model.items():
        per = {}
        for f in fs_:
            for i, s in enumerate(sorted(f["stops"], key=lambda s: s["x_T"]), 1):
                if s["status"] == "ok":
                    per.setdefault(i, []).append(s)
        for i, ss in sorted(per.items()):
            out(
                f"| {m} | {i} | {frng([s['x_T'] for s in ss])} | "
                f"{frng([s['d']['production']['dx_T'] for s in ss], '{:.3f}')} | "
                f"{frng([s['d']['fixture']['b=0']['dx_T'] for s in ss], '{:.3f}')} | "
                f"{frng([s['d']['fixture']['b=0.2']['dx_T'] for s in ss], '{:.3f}')} | ×2 |"
            )
    out()

    # Q12 control at today's stop
    out("## A.8 (c) at today's stop against prompt 23's Q12")
    out()
    out("| model | (c) T / M at today's stop | (c) dT / (M ω) | prompt 23's Q12 |")
    out("|---|---|---|---|")
    q12 = {}
    for m, fs_ in by_model.items():
        ts = [s for f in fs_ for s in f["stops"] if s["today"] and s["status"] == "ok"]
        q12[m] = {
            "T": [
                min(s["c"]["T"]["value"] for s in ts),
                max(s["c"]["T"]["value"] for s in ts),
            ],
            "dT": [
                min(s["c"]["dT"]["value"] for s in ts),
                max(s["c"]["dT"]["value"] for s in ts),
            ],
            "a": [
                min(s["a"]["err"]["value"] for s in ts),
                max(s["a"]["err"]["value"] for s in ts),
            ],
        }
        out(
            f"| {m} | {rng([s['c']['T']['value'] for s in ts])} | {rng([s['c']['dT']['value'] for s in ts])} | "
            + ("T 1.45e-9" if m == "LambdaCDM" else "T 1.391e-4, dT/dz 2.342e-4")
            + " |"
        )
    S["q12"] = q12
    out()
    out(
        "(a) at today's stop: "
        + "; ".join(f"{m} {rng(q12[m]['a'])}" for m in q12)
        + " (`[06-…]`'s real-row figure, on the superseded grid: 1.4e-5 to 1.4e-4)."
    )
    out()
    walls = {m: sum(f["wall"] for f in fs_) for m, fs_ in by_model.items()}
    S["walls"] = walls
    out(
        "Cost (recorded, never a reason): cell time "
        + ", ".join(f"{m} {w:.0f} s" for m, w in walls.items())
        + "."
    )
    out()


def _dig(obj, path):
    for p in path.split("."):
        if obj is None:
            return None
        obj = obj.get(p) if isinstance(obj, dict) else None
    return obj


# ================================================================================================
# Part B


def complete_normalisation(cells):
    """
    Give every ok cell `K` and `predicted`. At b = 0.2 on T-first, d28_cells.reference raised
    after forming I_target and the head -- in the O(1/x) figure beside it, I_target at b = 0,
    which is outside the Gervois-Navelet cases there (c_s|u - v| >= 1 at c_s = 1/sqrt 3) -- and
    set `predicted` to None. I_target(b = 0.2) and the head are in the record, so `predicted` is
    formed here by the cell's own arithmetic, -(I_target - head)/(k*k), with k from the cell's
    shape (`scaled_shape`). The same arithmetic is checked to reproduce, bit for bit, `predicted`
    on every b = 0.2 cell that has it. The O(1/x) scale 1/(c_s min(u, v) x) is formed beside.
    """
    import d28_cells as D

    from ComputeTargets.tests import domenech as DM
    from ComputeTargets.tests.test_quadsource_integral import SHAPES

    def k_of(d):
        base = [s for s in SHAPES if s.name == d["shape"]][0]
        return D.A2.scaled_shape(base, d["x_resp"]).k

    def formed(d):
        k = k_of(d)
        return -(d["ref"]["I_target"] - d["ref"]["head"]) / (k * k)

    checked = recomputed = 0
    for c in cells.values():
        d = c["data"]
        if d["status"] != "ok":
            continue
        ref = d["ref"]
        d["K"] = ref["K"]
        if ref.get("predicted") is not None:
            d["predicted"] = ref["predicted"]
            if d["b"] != 0.0:
                if float.hex(formed(d)) != float.hex(ref["predicted"]):
                    raise SystemExit(f"{d['unit']}: the formed predicted differs")
                checked += 1
            continue
        if "I_target" not in ref or "head" not in ref:
            raise SystemExit(f"{d['unit']}: no normalisation to form")
        d["predicted"] = formed(d)
        ref["O_1_over_x_scale"] = 1.0 / (
            DM.cs_of_b(d["b"]) * min(ref["u"], ref["v"]) * ref["x"]
        )
        d["N_plus_K"] = d["K"] * d["total"] / d["predicted"] - d["K"]
        recomputed += 1
    return {"recomputed": recomputed, "checked_bit_for_bit": checked}


def part_B(main_dir, topup_dir, lines, summary):
    main = load_run(main_dir)
    top = load_run(topup_dir)
    replaced = []
    for unit, c in top.items():
        if main[unit]["data"]["status"] != "not reached":
            raise SystemExit(
                f"top-up cell {unit} was not `not reached` in the main run"
            )
        replaced.append(unit)
        main[unit] = dict(c, source="top-up")
    for unit in main:
        main[unit].setdefault("source", "main")
    recomputed = complete_normalisation(main)
    statuses = {}
    for c in main.values():
        statuses[c["data"]["status"]] = statuses.get(c["data"]["status"], 0) + 1
    S = summary["B"] = {
        "statuses": statuses,
        "replaced": sorted(replaced),
        "normalisation_recomputed": recomputed,
    }

    def out(text=""):
        lines.append(text)

    def cell(b, N, obj, shape, x):
        c = main.get(f"b={b:g}|N={N:g}|{obj}|{shape}|{x:g}")
        return None if c is None or c["data"]["status"] != "ok" else c["data"]

    def Nval(d):
        return d["K"] * d["total"] / d["predicted"]

    def err(d):
        return abs(Nval(d)) * d["declared"]

    out("# Part B — D against depth, on prompt 25's fixture")
    out()
    out(
        f"From `{Path(main_dir).name}` ({len(main)} cells) with the ten cells of "
        f"`{Path(topup_dir).name}` standing in for its ten `not reached` (the laptop slept). "
        f"After the replacement: {statuses}."
    )
    out()
    out(
        "N = K·total/predicted. D = N_R − N_E′; A_i = N_{E′+i} − N_E′; B_i = N_R − N_{R−i}. Each "
        "carries the sum of its cells' |N|·declared. S_N = |N_R|·max(|numeric_quad|, |WKB_Levin|, "
        "|analytic_rad|)/|total| from the rung's R. The bounding term is the largest |A_i|. "
        "x_T is k·c_s·τ at z_init (the q and r fixtures agree)."
    )
    out()

    rows = []
    for b in BS:
        for shape, rungs in LADDER.items():
            for x in rungs:
                for N in DEPTHS:
                    R = cell(b, N, "R", shape, x)
                    Ep = cell(b, N, "Ep", shape, x)
                    if R is None or Ep is None:
                        rows.append(
                            {"b": b, "shape": shape, "x": x, "N": N, "missing": True}
                        )
                        continue
                    D = Nval(R) - Nval(Ep)
                    eD = err(R) + err(Ep)
                    A, eA = {}, {}
                    for t in TERMS:
                        c = cell(b, N, f"Ep+{t}", shape, x)
                        if c is not None:
                            A[t] = Nval(c) - Nval(Ep)
                            eA[t] = err(c) + err(Ep)
                    Bv, eB = {}, {}
                    for t in TERMS:
                        c = cell(b, N, f"R-{t}", shape, x)
                        if c is not None:
                            Bv[t] = Nval(R) - Nval(c)
                            eB[t] = err(R) + err(c)
                    E = cell(b, N, "E", shape, x)
                    SN = (
                        abs(Nval(R))
                        * max(
                            abs(R["numeric_quad"]),
                            abs(R["WKB_Levin"]),
                            abs(R["analytic_rad"]),
                        )
                        / abs(R["total"])
                    )
                    bound = max(A, key=lambda t: abs(A[t])) if A else None
                    row = {
                        "b": b,
                        "shape": shape,
                        "x": x,
                        "N": N,
                        "x_T": R["x_T"]["r"]["x_T"],
                        "D": D,
                        "eD": eD,
                        "A": A,
                        "eA": eA,
                        "B": Bv,
                        "eB": eB,
                        "S_N": SN,
                        "bound": bound,
                        "E": (
                            None
                            if E is None
                            else {
                                "N_plus_K": E["N_plus_K"],
                                "err": err(E),
                                "ref": E["ref"],
                            }
                        ),
                        "Ep_N_plus_K": Ep["N_plus_K"],
                        "R_N_plus_K": R["N_plus_K"],
                        "geometry": None if E is None else Nval(Ep) - Nval(E),
                        "geometry_err": None if E is None else err(Ep) + err(E),
                    }
                    if A and len(A) == 5:
                        row["sumA_minus_D"] = sum(A.values()) - D
                    if Bv and len(Bv) == 5:
                        row["sumB_minus_D"] = sum(Bv.values()) - D
                    rows.append(row)
    S["rows"] = rows

    # B.1 D and terms per (b, shape, rung)
    out("## B.1 D and its add-one terms, per (b, shape, rung), against depth")
    out()
    for b in BS:
        for shape, rungs in LADDER.items():
            for x in rungs:
                rr = [
                    r
                    for r in rows
                    if r["b"] == b
                    and r["shape"] == shape
                    and r["x"] == x
                    and not r.get("missing")
                ]
                if not rr:
                    continue
                best = min(rr, key=lambda r: abs(r["D"]))
                out(f"### b = {b:g}, {shape}, x_resp = {x:g}")
                out()
                out(
                    "| N | x_T | D | err(D) | A_f | A_Tnum | A_Tphase | A_Tamp | A_G | bounding term | S_N |"
                )
                out("|---|---|---|---|---|---|---|---|---|---|---|")
                for r in rr:
                    mark = " **least \\|D\\|**" if r is best else ""
                    out(
                        f"| {r['N']:g} | {r['x_T']:.2f} | {e(r['D'])}{mark} | {e(r['eD'], 1)} | "
                        + " | ".join(e(r["A"].get(t)) for t in TERMS)
                        + f" | {r['bound']} | {e(r['S_N'], 1)} |"
                    )
                out()

    # B.2 summary: least |D| per (b, shape, rung)
    out("## B.2 Where |D| is least, per (b, shape, rung)")
    out()
    out(
        "| b | shape | x_resp | N* (least \\|D\\|) | x_T at N* | \\|D\\| at N* | \\|D\\| at N = 3.5 | ratio | bounding term at N* | bounding term at 3.5 | \\|D\\| at N = 2.25 | \\|D\\| at N = 4.0 |"
    )
    out("|---|---|---|---|---|---|---|---|---|---|---|---|")
    best_tab = []
    for b in BS:
        for shape, rungs in LADDER.items():
            for x in rungs:
                rr = [
                    r
                    for r in rows
                    if r["b"] == b
                    and r["shape"] == shape
                    and r["x"] == x
                    and not r.get("missing")
                ]
                best = min(rr, key=lambda r: abs(r["D"]))
                at = {r["N"]: r for r in rr}
                best_tab.append(
                    {
                        "b": b,
                        "shape": shape,
                        "x": x,
                        "N_star": best["N"],
                        "x_T_star": best["x_T"],
                        "D_star": best["D"],
                        "D_35": at[3.5]["D"],
                        "bound_star": best["bound"],
                        "bound_35": at[3.5]["bound"],
                        "D_225": at[2.25]["D"],
                        "D_40": at[4.0]["D"],
                    }
                )
                out(
                    f"| {b:g} | {shape} | {x:g} | {best['N']:g} | {best['x_T']:.2f} | {e(abs(best['D']))} | "
                    f"{e(abs(at[3.5]['D']))} | {abs(best['D']) / abs(at[3.5]['D']):.2g} | {best['bound']} | "
                    f"{at[3.5]['bound']} | {e(abs(at[2.25]['D']))} | {e(abs(at[4.0]['D']))} |"
                )
    S["best"] = best_tab
    out()
    cnt = {}
    for r in best_tab:
        cnt.setdefault((r["b"], r["shape"]), {}).setdefault(r["N_star"], 0)
        cnt[(r["b"], r["shape"])][r["N_star"]] += 1
    out(
        "N* over the rungs: "
        + "; ".join(
            f"b = {b:g} {shape}: "
            + ", ".join(f"N = {N:g} ×{n}" for N, n in sorted(c.items()))
            for (b, shape), c in cnt.items()
        )
        + f". N* = 2.25, the shallowest measured, at {sum(1 for r in best_tab if r['N_star'] == 2.25)} of {len(best_tab)}."
    )
    out()

    # B.3 the bounding term per depth (counts)
    out(
        "## B.3 The bounding term at each depth (count of (shape, rung) over the 16, per b)"
    )
    out()
    out("| b | N | x_T | f | Tnum | Tphase | Tamp | G | median \\|D\\| | max \\|D\\| |")
    out("|---|---|---|---|---|---|---|---|---|---|")
    bound_counts = {}
    for b in BS:
        for N in DEPTHS:
            rr = [
                r for r in rows if r["b"] == b and r["N"] == N and not r.get("missing")
            ]
            cnt = {t: sum(1 for r in rr if r["bound"] == t) for t in TERMS}
            bound_counts[f"{b:g}|{N:g}"] = cnt
            out(
                f"| {b:g} | {N:g} | {rr[0]['x_T']:.2f} | "
                + " | ".join(str(cnt[t]) for t in TERMS)
                + f" | {e(statistics.median(abs(r['D']) for r in rr))} | {e(max(abs(r['D']) for r in rr))} |"
            )
    S["bound_counts"] = bound_counts
    out()

    # B.4 expectation 2: Tphase and Tamp against L S_N
    out(
        "## B.4 Expectation 2: `Tphase` and `Tamp` against prompt 25's levels (L·S_N), in A and in B"
    )
    out()
    verdicts = {"below": 0, "above": 0, "undecided": 0}
    worst = {}
    exceptions = []
    for r in rows:
        if r.get("missing"):
            continue
        for t in ("Tphase", "Tamp"):
            for kind, vals, errs in (("A", r["A"], r["eA"]), ("B", r["B"], r["eB"])):
                if t not in vals:
                    continue
                v, ev, L = abs(vals[t]), errs[t], L_LEVEL[t] * r["S_N"]
                if v + ev <= L:
                    verdict = "below"
                elif v - ev > L:
                    verdict = "above"
                else:
                    verdict = "undecided"
                verdicts[verdict] += 1
                frac = v / r["S_N"]
                key = f"{t}|{kind}"
                if key not in worst or frac > worst[key]["frac"]:
                    worst[key] = {
                        "frac": frac,
                        "b": r["b"],
                        "N": r["N"],
                        "shape": r["shape"],
                        "x": r["x"],
                    }
                if verdict != "below":
                    exceptions.append((t, kind, r, verdict, frac))
    S["exp2"] = {"verdicts": verdicts, "worst": worst, "exceptions": len(exceptions)}
    out(f"Verdicts over every (b, N, shape, rung) and both A and B: {verdicts}.")
    out()
    out("| term | in | worst \\|term\\| / S_N | where | level |")
    out("|---|---|---|---|---|")
    for key, w in sorted(worst.items()):
        t, kind = key.split("|")
        out(
            f"| {t} | {kind} | {e(w['frac'])} | b = {w['b']:g}, N = {w['N']:g}, {w['shape']} {w['x']:g} | {e(L_LEVEL[t], 1)} |"
        )
    out()
    if exceptions:
        out("Exceptions (not *below*):")
        out()
        for t, kind, r, verdict, frac in exceptions:
            out(
                f"- {t} in {kind}, b = {r['b']:g}, N = {r['N']:g}, {r['shape']} {r['x']:g}: {verdict}, {e(frac)} of S_N"
            )
        out()

    # B.5 expectation 3 and additivity at the full rungs
    out(
        "## B.5 Additivity and expectation 3 (A_i = B_i) at `together` 980 and each shape's top rung"
    )
    out()
    out(
        "| b | N | shape | x_resp | D | Σ A_i − D | Σ B_i − D | largest \\|A_i\\| | additive | A_i = B_i within errors (of 5) | worst \\|A_i − B_i\\| / (err A + err B) | N_E′ − N_E (geometry) | its err |"
    )
    out("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    exp3_fail = []
    add_fail = []
    for r in rows:
        if r.get("missing") or "sumB_minus_D" not in r:
            continue
        big = max(abs(v) for v in r["A"].values())
        additive = abs(r["sumA_minus_D"]) <= big and abs(r["sumB_minus_D"]) <= big
        if not additive:
            add_fail.append(r)
        cons = 0
        worst_ratio = 0.0
        for t in TERMS:
            diff = abs(r["A"][t] - r["B"][t])
            tol = r["eA"][t] + r["eB"][t]
            if diff <= tol:
                cons += 1
            else:
                exp3_fail.append((t, r, diff, tol))
            worst_ratio = max(worst_ratio, diff / tol if tol > 0 else float("inf"))
        out(
            f"| {r['b']:g} | {r['N']:g} | {r['shape']} | {r['x']:g} | {e(r['D'])} | {e(r['sumA_minus_D'])} | "
            f"{e(r['sumB_minus_D'])} | {e(big)} | {'yes' if additive else '**no**'} | {cons} | "
            f"{worst_ratio:.2g} | {e(r['geometry'])} | {e(r['geometry_err'], 1)} |"
        )
    S["exp3"] = {
        "fails": [
            {
                "term": t,
                "b": r["b"],
                "N": r["N"],
                "shape": r["shape"],
                "x": r["x"],
                "diff": d,
                "tol": tl,
            }
            for t, r, d, tl in exp3_fail
        ],
        "not_additive": [
            {"b": r["b"], "N": r["N"], "shape": r["shape"], "x": r["x"]}
            for r in add_fail
        ],
        "tested": sum(1 for r in rows if "sumB_minus_D" in r),
    }
    out()

    # B.6 expectation 4: f and Tnum as x_T^4
    out(
        "## B.6 Expectation 4: |A_f| and |A_Tnum| against (x_T/x_T(3.5))⁴, per (b, shape, rung)"
    )
    out()
    out(
        "Each entry is measured/predicted, predicted = |A(3.5)|·(x_T(N)/x_T(3.5))⁴; 1 is the "
        "prediction held. † marks a term at its numerical floor (terms.md §B.3 item 4): |A| at or "
        "under its declared error, or under the geometry control |N_E′ − N_E| where that was "
        "computed."
    )
    out()
    out(
        "| term | b | shape | x_resp | "
        + " | ".join(f"N = {N:g}" for N in DEPTHS)
        + " |"
    )
    out("|---|---|---|---|" + "---|" * len(DEPTHS))
    exp4 = []
    for t in ("f", "Tnum"):
        for b in BS:
            for shape, rungs in LADDER.items():
                for x in rungs:
                    rr = {
                        r["N"]: r
                        for r in rows
                        if r["b"] == b
                        and r["shape"] == shape
                        and r["x"] == x
                        and not r.get("missing")
                    }
                    ref = rr[3.5]
                    vals = []
                    for N in DEPTHS:
                        r = rr[N]
                        pred = abs(ref["A"][t]) * (r["x_T"] / ref["x_T"]) ** 4
                        ratio = abs(r["A"][t]) / pred if pred > 0 else None
                        floor = abs(r["A"][t]) <= r["eA"][t] or (
                            r["geometry"] is not None
                            and abs(r["A"][t]) <= abs(r["geometry"])
                        )
                        vals.append((ratio, floor, abs(r["A"][t]) / abs(ref["A"][t])))
                        exp4.append(
                            {
                                "term": t,
                                "b": b,
                                "shape": shape,
                                "x": x,
                                "N": N,
                                "ratio": ratio,
                                "A": r["A"][t],
                                "eA": r["eA"][t],
                                "floor": floor,
                                "rel_35": abs(r["A"][t]) / abs(ref["A"][t]),
                            }
                        )
                    out(
                        f"| {t} | {b:g} | {shape} | {x:g} | "
                        + " | ".join(
                            "–" if v is None else f"{v:.2g}" + ("†" if fl else "")
                            for v, fl, _ in vals
                        )
                        + " |"
                    )
    S["exp4"] = exp4
    out()
    summ = {}
    for r in exp4:
        if r["N"] == 3.5 or r["floor"]:
            continue
        key = (r["term"], r["b"], r["shape"])
        v = r["ratio"]
        band = (
            "within ×3" if 1 / 3 <= v <= 3 else ("over ×3" if v > 3 else "under ×1/3")
        )
        summ.setdefault(key, {"within ×3": 0, "over ×3": 0, "under ×1/3": 0, "rel": []})
        summ[key][band] += 1
        summ[key]["rel"].append(r["rel_35"])
    S["exp4_summary"] = {f"{k[0]}|{k[1]:g}|{k[2]}": v for k, v in summ.items()}
    out("Summary over N ≠ 3.5, terms not at their floor:")
    out()
    out(
        "| term | b | shape | within ×3 of the prediction | over ×3 | under ×1/3 | \\|A(N)\\|/\\|A(3.5)\\| over N |"
    )
    out("|---|---|---|---|---|---|---|")
    for (t, b, shape), v in summ.items():
        out(
            f"| {t} | {b:g} | {shape} | {v['within ×3']} | {v['over ×3']} | {v['under ×1/3']} | "
            f"{min(v['rel']):.2g} – {max(v['rel']):.2g} |"
        )
    out()

    # B.7 the oracles at N = 3.5
    out("## B.7 The oracles: E at N = 3.5, per b and rung")
    out()
    out(
        "| b | shape | x_resp | N_E + K (E's distance from the oracle) | E's declared error in N | oracle | O(1/x) at b = 0 on the same (u, v, x) | 1/(c_s min(u,v) x) | reading |"
    )
    out("|---|---|---|---|---|---|---|---|---|")
    orc = []
    for b in BS:
        for shape, rungs in LADDER.items():
            for x in rungs:
                Ed = cell(b, 3.5, "E", shape, x)
                if Ed is None:
                    continue
                ref = Ed["ref"]
                o = ref.get("O_1_over_x_at_b0", ref.get("vs_eq25"))
                dist = abs(Ed["N_plus_K"])
                if b == 0.0:
                    reading = (
                        "certified: distance ≤ declared"
                        if dist <= err(Ed)
                        else "distance > declared"
                    )
                else:
                    lim = max(
                        x_
                        for x_ in (
                            ref.get("O_1_over_x_at_b0"),
                            ref.get("O_1_over_x_scale"),
                        )
                        if x_ is not None
                    )
                    reading = (
                        "within the target's O(1/x): the instrument's limit"
                        if dist <= lim
                        else f"**distance over the target's O(1/x)**, ×{dist / lim:.2g}"
                    )
                orc.append(
                    {
                        "b": b,
                        "shape": shape,
                        "x": x,
                        "N_plus_K": Ed["N_plus_K"],
                        "err": err(Ed),
                        "O1x": o,
                        "scale": ref.get("O_1_over_x_scale"),
                        "reading": reading,
                    }
                )
                out(
                    f"| {b:g} | {shape} | {x:g} | {e(Ed['N_plus_K'])} | {e(err(Ed), 1)} | {ref['oracle']} | "
                    f"{e(ref.get('O_1_over_x_at_b0'))} | {e(ref.get('O_1_over_x_scale'))} | {reading} |"
                )
    S["oracles"] = orc
    out()
    out(
        "At b = 0 the oracle is A2's exact KT eq. (22) (its `vs_eq25` is eq. (25)'s distance, not an error of eq. (22))."
    )
    out()

    # B.8 expectation 1: N = 3.5, b = 0 against prompt 25
    p25 = {}
    for line in open(P25_CHECKPOINT):
        rec = json.loads(line)
        p25[rec["unit"]] = rec["data"]
    out(
        "## B.8 Expectation 1: N = 3.5, b = 0, E′ and R against prompt 25's checkpoint, every rung"
    )
    out()
    out(
        "| shape | x_resp | E′ bit-identical (total, total_abserr, numeric_quad, WKB_Levin) | R bit-identical |"
    )
    out("|---|---|---|---|")
    same_all = True
    for shape, rungs in LADDER.items():
        for x in rungs:
            res = []
            for obj in ("Ep", "R"):
                ours = cell(0.0, 3.5, obj, shape, x)
                theirs = p25[f"{obj}|{shape}|{x:g}"]
                same = all(
                    float.hex(float(ours[k])) == float.hex(float(theirs[k]))
                    for k in ("total", "total_abserr", "numeric_quad", "WKB_Levin")
                )
                same_all = same_all and same
                res.append("yes" if same else "**no**")
            out(f"| {shape} | {x:g} | {res[0]} | {res[1]} |")
    S["exp1_all_bit_identical"] = same_all
    out()

    # B.11 the other terms against depth
    out(
        "## B.11 `Tphase`, `Tamp` and `G` against depth: \\|A_i\\| / S_N over the 16 rungs"
    )
    out()
    out(
        "| b | N | x_T | Tphase median | Tphase max | Tamp median | Tamp max | G median | G max |"
    )
    out("|---|---|---|---|---|---|---|---|---|")
    trend = {}
    for b in BS:
        for N in DEPTHS:
            rr = [
                r for r in rows if r["b"] == b and r["N"] == N and not r.get("missing")
            ]
            vals = []
            for t in ("Tphase", "Tamp", "G"):
                fr = [abs(r["A"][t]) / r["S_N"] for r in rr]
                trend[f"{b:g}|{N:g}|{t}"] = [statistics.median(fr), max(fr)]
                vals += [e(statistics.median(fr)), e(max(fr))]
            out(f"| {b:g} | {N:g} | {rr[0]['x_T']:.2f} | " + " | ".join(vals) + " |")
    S["other_terms"] = trend
    out()

    # B.10 the options of §3.3 on the fixture
    out(
        "## B.10 §3.3's options on the fixture: |D| at the fixture depth nearest each option's stop"
    )
    out()
    out(
        "Part A's stops (A.1): today's (a) is the maximum #4, x_T 15.5–15.7, 3.28–3.30 e-folds; "
        "the first maximum below z_e2.25 (b) is #2, x_T 9.10–9.31, 2.75–2.78 e-folds; the "
        "minimum #1 (d) is x_T 5.76–5.98, 2.30–2.33 e-folds. The fixture's nearest depths in x_T: "
        "(a) N = 3.25 (x_T 14.9 / 14.6; N = 3.5, x_T 19.1 / 18.7, is the fixture's today and "
        "prompt 25's); (b) N = 2.75 (9.03 / 8.85); (d) N = 2.25 (5.48 / 5.37). The fixture places "
        "z_init at N, not at an extremum (§2.2), so these are the nearest measured, not the same "
        "x_T."
    )
    out()
    out(
        "| b | shape | x_resp | (a) \\|D\\| at 3.5 | bound | (a) at 3.25 | bound | (b) at 2.75 | bound | (d) at 2.25 | bound | least of (a) 3.5, (a) 3.25, (b), (d) |"
    )
    out("|---|---|---|---|---|---|---|---|---|---|---|---|")
    opt_rows = []
    for b in BS:
        for shape, rungs in LADDER.items():
            for x in rungs:
                at = {
                    r["N"]: r
                    for r in rows
                    if r["b"] == b
                    and r["shape"] == shape
                    and r["x"] == x
                    and not r.get("missing")
                }
                cand = {
                    "(a) 3.5": at[3.5],
                    "(a) 3.25": at[3.25],
                    "(b)": at[2.75],
                    "(d)": at[2.25],
                }
                least = min(cand, key=lambda o: abs(cand[o]["D"]))
                opt_rows.append(
                    {
                        "b": b,
                        "shape": shape,
                        "x": x,
                        **{o: abs(r["D"]) for o, r in cand.items()},
                        "least": least,
                    }
                )
                out(
                    f"| {b:g} | {shape} | {x:g} | "
                    + " | ".join(
                        f"{e(abs(r['D']))} | {r['bound']}" for r in cand.values()
                    )
                    + f" | {least} |"
                )
    out()
    tally = {}
    for r in opt_rows:
        tally.setdefault((r["b"], r["shape"]), {}).setdefault(r["least"], 0)
        tally[(r["b"], r["shape"])][r["least"]] += 1
    S["options"] = {
        "rows": opt_rows,
        "tally": {f"{k[0]:g}|{k[1]}": v for k, v in tally.items()},
    }
    out("Least, counted over the rungs of each (b, shape):")
    out()
    for (b, shape), v in tally.items():
        out(
            f"- b = {b:g}, {shape}: "
            + ", ".join(f"{o} at {n}" for o, n in sorted(v.items()))
        )
    out()
    out("Median and largest |D| over the 16 rungs, per b:")
    out()
    out("| b | option | N | median \\|D\\| | largest \\|D\\| |")
    out("|---|---|---|---|---|")
    S["options"]["median"] = {}
    for b in BS:
        for o, N in (("(a)", 3.5), ("(a)", 3.25), ("(b)", 2.75), ("(d)", 2.25)):
            ds = [
                abs(r["D"])
                for r in rows
                if r["b"] == b and r["N"] == N and not r.get("missing")
            ]
            S["options"]["median"][f"{b:g}|{o}|{N:g}"] = [
                statistics.median(ds),
                max(ds),
            ]
            out(f"| {b:g} | {o} | {N:g} | {e(statistics.median(ds))} | {e(max(ds))} |")
    out()

    # B.9 cost
    out("## B.9 Cost (recorded, never a reason)")
    out()
    walls = {}
    import datetime as dt

    lo, hi = (dt.datetime.fromisoformat(t) for t in SLEEP)
    slept = []
    for unit, c in main.items():
        if c["source"] != "main" or c["data"]["status"] != "ok":
            continue
        end = dt.datetime.fromisoformat(c["rec"]["recorded"]).replace(tzinfo=None)
        start = end - dt.timedelta(seconds=c["data"]["driver_wall_s"])
        if start < hi and end > lo:
            slept.append((unit, c["data"]["driver_wall_s"], start, end))
    slept_units = {u for u, *_ in slept}
    assert SLEPT_THROUGH <= slept_units
    S["slept_through"] = [
        {"unit": u, "wall": w, "start": a.isoformat(), "end": b.isoformat()}
        for u, w, a, b in sorted(slept, key=lambda r: r[2])
    ]
    for unit, c in main.items():
        d = c["data"]
        if d["status"] != "ok" or unit in slept_units:
            continue
        key = (d["b"], d["N"])
        walls.setdefault(key, []).append(d["driver_wall_s"])
    out(
        "Driver wall per cell. Excluded: every `ok` cell of the main run whose span overlaps the "
        f"laptop's sleep, {SLEEP[0]} to {SLEEP[1]} by `pmset -g log` (values normal, walls "
        "contaminated), listed below; and the main run's ten `not reached`, whose top-up cells "
        "are included with their own walls."
    )
    out()
    out("| cell | wall (contaminated) | start | end |")
    out("|---|---|---|---|")
    for u, w, a, b in sorted(slept, key=lambda r: r[2]):
        out(
            f"| {u.replace('|', ' · ')} | {w:.1f} s | {a.time().isoformat('seconds')} | "
            f"{b.time().isoformat('seconds')} |"
        )
    out()
    out("| b | N | cells | total wall | mean | max |")
    out("|---|---|---|---|---|---|")
    tot = 0.0
    for (b, N), ws in sorted(walls.items()):
        tot += sum(ws)
        out(
            f"| {b:g} | {N:g} | {len(ws)} | {sum(ws):.0f} s | {statistics.mean(ws):.1f} s | {max(ws):.0f} s |"
        )
    out()
    out(f"Total {tot:.0f} s of cell time over the uncontaminated cells.")
    S["wall_total"] = tot
    out()


def main():
    a_dir, b_dir, t_dir, out_dir = (Path(p) for p in sys.argv[1:5])
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    la, lb = [], []
    part_A(a_dir, la, summary)
    part_B(b_dir, t_dir, lb, summary)
    (out_dir / "tables_partA.md").write_text("\n".join(la) + "\n")
    (out_dir / "tables_partB.md").write_text("\n".join(lb) + "\n")
    summary["d28_tables_sha256"] = CM.sha256_of(__file__)
    CM.write_json(out_dir / "summary.json", summary)


if __name__ == "__main__":
    main()
