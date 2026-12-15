"""
`handover` prompt 21, §2.8: the decomposition (Q1), on the sample of ``state/rules.md`` §2.

For each sampled cell, in this one process (rules.md §3):
1. **The live control.** The harness's cell, re-run from its pieces at the reference setting
   (``ea_common.harness_cell``), must equal prompt 19's JSON in every ``float.hex`` of every
   reading, in the K_c summary, the junction and K's ``steps_readings_run``. A difference is a stop.
2. **The adapter with the harness's operators** (``ea_common.harness_ops``) and the harness's K
   stop list in place of its own stop set, its problem, junction, segments, partition and
   moved-junction crossing its own.
3. **Bit for bit:** step 2 against step 1 in every reading field at every reading point, the
   junction, the K_c segments, the final interval list and attempts, K's step count, the points
   crossed and every K state.
4. **Also recorded:** the adapter with its own operators and the harness's stops (the operators'
   share), and with its own operators and its own stop set (both shares), against step 1 by
   rules.md §1's formulas.

Run (writes out/decomposition.json and .txt):
    PYTHONPATH=. ./venv/bin/python docs/handover/exact-phase-adapter/scripts/decomposition.py
One cell, printed only (k is matched within 1e-3):
    PYTHONPATH=. ./venv/bin/python docs/handover/exact-phase-adapter/scripts/decomposition.py \
        --model QCD --k 2.1637e8 --sector T

No Ray, no store, no lock.
"""

import argparse
import sys
import time
from math import expm1
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ea_common as ea  # noqa: E402

SCRIPT = Path(__file__).resolve()
N = 5
#: rules.md §2, rows 1-8: (model, sector, k index): C1 is k index 22 (3.640e6), C2 index 47
FIXED = [
    ("QCD", "T", 22, "C1"),
    ("QCD", "T", 47, "C2"),
    ("QCD", "G", 22, "G at C1's k"),
    ("QCD", "G", 47, "G at C2's k"),
    ("LambdaCDM", "T", 22, ""),
    ("LambdaCDM", "T", 47, ""),
    ("LambdaCDM", "G", 22, ""),
    ("LambdaCDM", "G", 47, ""),
]


def sample(cells):
    """rules.md §2: the fixed rows, then per sector the smallest and largest moved QCD k at n = 5."""
    out = [(m, s, ik, why) for m, s, ik, why in FIXED]
    for sector in ("T", "G"):
        moved = sorted(
            ik
            for (m, ik, s, n), c in cells.items()
            if m == "QCD" and s == sector and n == N and c["junction"]["moved"]
        )
        if not moved:
            raise SystemExit(f"STOP: no moved QCD {sector} cell at n = {N}")
        for ik, tag in ((moved[0], "smallest"), (moved[-1], "largest")):
            row = ("QCD", sector, ik)
            if any(r[:3] == row for r in out):
                out = [
                    (
                        (
                            r[0],
                            r[1],
                            r[2],
                            (r[3] + "; " if r[3] else "") + f"moved, {tag} k",
                        )
                        if r[:3] == row
                        else r
                    )
                    for r in out
                ]
            else:
                out.append(("QCD", sector, ik, f"moved, {tag} k"))
    return out


def json_control(live, jc):
    """Step 1: the live harness against the JSON, every field."""
    diffs = []
    jr = jc["settings"][ea.REF]
    if live["points"] != jc["points"]:
        diffs.append(("points", live["points"], jc["points"]))
    for nm in live["points"]:
        a, b = live["reads"][nm], jr["reads"][nm]
        if (a is None) != (b is None):
            diffs.append((f"reads.{nm}", a, b))
            continue
        if a is None:
            continue
        for f in list(ea.FIELDS) + ["failed", "R_path_failed"]:
            va, vb = a[f], b[f]
            if isinstance(va, bool) or isinstance(vb, bool):
                same = bool(va) == bool(vb) and type(vb) is bool
            else:
                same = ea.hx(va) == ea.hx(vb)
            if not same:
                diffs.append((f"reads.{nm}.{f}", va, vb))
    for f, v in live["J"].items():
        w = jc["junction"][f]
        same = (
            (v == w)
            if (v is None or isinstance(v, (bool, int)))
            else ea.hx(v) == ea.hx(w)
        )
        if not same:
            diffs.append((f"junction.{f}", v, w))
    ks = jr["kc"]
    for f in ("intervals", "attempts", "failed", "q_evals"):
        if live["summary"][f] != ks[f]:
            diffs.append((f"kc.{f}", live["summary"][f], ks[f]))
    if [list(x) for x in live["summary"]["failed_t"]] != ks["failed_t"]:
        diffs.append(("kc.failed_t", live["summary"]["failed_t"], ks["failed_t"]))
    for f, v in live["summary"]["strict"].items():
        w = ks["strict"][f]
        same = (
            (v == w)
            if (v is None or isinstance(v, (bool, int)))
            else ea.hx(v) == ea.hx(w)
        )
        if not same:
            diffs.append((f"kc.strict.{f}", v, w))
    if live["K"]["nsteps"] != jr["K"]["steps_readings_run"]:
        diffs.append(
            ("K.steps_readings_run", live["K"]["nsteps"], jr["K"]["steps_readings_run"])
        )
    if live["K"]["status"] != jr["K"]["status"]:
        diffs.append(("K.status", live["K"]["status"], jr["K"]["status"]))
    if live["crossed"] != jc["crossed_u"]:
        diffs.append(("crossed_u", live["crossed"], jc["crossed_u"]))
    return diffs


def adapter_vs_harness(ph, live):
    """Step 3: the adapter (harness operators, harness stops) against the live harness."""
    diffs = []
    J, Jh = ph.junction, live["J"]
    pairs = [
        ("t_j", J.t_j, Jh["t_j"]),
        ("t_en", J.t_en, Jh["t_en"]),
        ("x_en", J.x_en, Jh["x_en"]),
        ("x_j", J.x_j, Jh["x_j"]),
        ("span", J.span, Jh["top_span"]),
        ("u_b as z", None if J.u_b is None else expm1(J.u_b), Jh["first_bp_below_z"]),
    ]
    for nm, a, b in pairs:
        if ea.hx(a) != ea.hx(b):
            diffs.append((f"junction.{nm}", a, b))
    if J.moved != Jh["moved"]:
        diffs.append(("junction.moved", J.moved, Jh["moved"]))
    segs_a = [tuple(s) for s in ph.kc_segments]
    if segs_a != [tuple(s) for s in live["segs"]]:
        diffs.append(("kc.segments", segs_a, live["segs"]))
    ivs_a = [(iv.t_a, iv.t_b, iv.depth) for iv in ph.kc.intervals]
    if ivs_a != live["ivs"]:
        diffs.append(("kc.intervals", len(ivs_a), len(live["ivs"])))
    if len(ph.kc.attempts) != live["attempts"]:
        diffs.append(("kc.attempts", len(ph.kc.attempts), live["attempts"]))
    if ph.K.nsteps != live["K"]["nsteps"]:
        diffs.append(("K.nsteps", ph.K.nsteps, live["K"]["nsteps"]))
    seg_h = list(live["K"]["seg_steps"])
    if ph.junction.moved:
        # the harness's zero-length first segment, which the adapter does not integrate
        assert seg_h[0] == 0
        seg_h = seg_h[1:]
    if list(ph.K.seg_steps) != seg_h:
        diffs.append(("K.seg_steps", list(ph.K.seg_steps), seg_h))
    if list(ph.crossed) != list(live["crossed"]):
        diffs.append(("K.crossed", list(ph.crossed), live["crossed"]))
    # every K state the harness holds above t_j (its stops and segment ends), against K's own
    # states in the adapter (the same set: on a moved junction both start at u_b + sigma)
    hs = {t: v for t, v in live["K"]["states"].items() if t > ph.junction.t_j}
    as_ = {t: v for t, v in ph.K.states.items() if t > ph.junction.t_j}
    if set(hs) != set(as_):
        diffs.append(("K.state keys", sorted(set(hs) ^ set(as_)), None))
    nstates = 0
    for t in sorted(set(hs) & set(as_)):
        nstates += 1
        if [ea.hx(v) for v in hs[t]] != [ea.hx(v) for v in as_[t]]:
            diffs.append((f"K.state t={t!r}", as_[t], hs[t]))
    nread = 0
    for nm in live["points"]:
        h = live["reads"][nm]
        if h is None:
            continue
        tt, sd = live["where"][nm]
        a = ea.adapter_read_dict(ph.read_t(tt, sd))
        for f in ea.FIELDS:
            nread += 1
            if ea.hx(a[f]) != ea.hx(h[f]):
                diffs.append((f"read.{nm}.{f}", a[f], h[f]))
    return diffs, nstates, nread


def worst_vs(ph, live, read_at):
    """rules.md §1's four differences, the adapter against the live harness, worst over points."""
    w = {q: (0.0, None) for q in ea.BARS}
    for nm in live["points"]:
        h = live["reads"][nm]
        if h is None:
            continue
        a = ea.adapter_read_dict(read_at(ph, nm))
        for q, v in ea.diffs(a, h).items():
            if v > w[q][0]:
                w[q] = (v, nm)
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--k", type=float)
    ap.add_argument("--sector")
    ap.add_argument("--out", default=str(ea.OUT))
    args = ap.parse_args()
    filtered = any(v is not None for v in (args.model, args.k, args.sector))
    prov = ea.provenance(SCRIPT)
    t_start = time.perf_counter()
    cells = ea.load_p19_cells()
    rows = sample(cells)
    if filtered:
        rows = [
            r
            for r in rows
            if (args.model in (None, r[0]))
            and (args.sector in (None, r[1]))
            and (args.k is None or abs(ea.p2.K_INV_MPC[r[2]] / args.k - 1.0) <= 1e-3)
        ]
    lines = ["the sample (rules.md §2):"]
    for m, s, ik, why in rows:
        c = cells[(m, ik, s, N)]
        lines.append(
            f"  {m} {s} k={ea.p2.K_INV_MPC[ik]:.4e} (index {ik}) n={N}: moved "
            f"{c['junction']['moved']}, crossed {len(c['crossed_u'])} point(s)"
            + (f" — {why}" if why else "")
        )
    print("\n".join(lines), flush=True)
    results = []
    bundles, setups = {}, {}
    for m, s, ik, why in rows:
        if m not in bundles:
            bundles[m] = ea.p2.model_bundle(m)
        M = bundles[m]
        k_inv = ea.p2.K_INV_MPC[ik]
        if (m, ik) not in setups:
            setups[(m, ik)] = ea.k_setup_live(M, k_inv)
        S = setups[(m, ik)]
        jc = cells[(m, ik, s, N)]
        live = ea.harness_cell(M, S, s, N)
        ctl = json_control(live, jc)
        nfields = sum(
            len(ea.FIELDS) + 2 for nm in live["points"] if live["reads"][nm] is not None
        )
        rec = {
            "model": m,
            "sector": s,
            "k_inv_Mpc": k_inv,
            "k_index": ik,
            "why": why,
            "moved": live["J"]["moved"],
            "t_j": ea.hx(live["J"]["t_j"]),
            "crossed": live["crossed"],
            "points": live["points"],
            "control": {
                "holds": not ctl,
                "fields_compared": nfields,
                "differences": ctl[:20],
            },
        }
        if ctl:
            lines.append(
                f"{m} {s} k={k_inv:.4e}: LIVE CONTROL FAILS: {len(ctl)} difference(s), "
                f"first {ctl[0]!r}"
            )
            print(lines[-1], flush=True)
            results.append(rec)
            continue
        kx = S["kx"]
        hstops = live["k_stops"]
        with ea.harness_ops():
            ph = ea.xp.build_exact_phase(
                M["model"], kx, ea.SECT[s], M["z_nodes"], stops=hstops
            )
            d, nstates, nread = adapter_vs_harness(ph, live)
        rec["decomposition"] = {
            "holds": not d,
            "readings_compared": nread,
            "K_states_compared": nstates,
            "kc_segments": len(ph.kc_segments),
            "kc_intervals": len(ph.kc.intervals),
            "kc_attempts": len(ph.kc.attempts),
            "K_steps": ph.K.nsteps,
            "differences": d[:20],
        }

        def at(phase, nm):
            tt, sd = live["where"][nm]
            return phase.read_t(tt, sd)

        own_ops = ea.xp.build_exact_phase(
            M["model"], kx, ea.SECT[s], M["z_nodes"], stops=hstops
        )
        own_all = ea.xp.build_exact_phase(M["model"], kx, ea.SECT[s], M["z_nodes"])

        def at_own(phase, nm):
            tt, sd = live["where"][nm]
            if tt > phase.junction.t_j:
                tt = ea.gap_move(tt, phase.points, phase.standoff)
            return phase.read_t(tt, sd)

        rec["operators_share"] = {
            q: list(v) for q, v in worst_vs(own_ops, live, at).items()
        }
        rec["both_shares"] = {
            q: list(v) for q, v in worst_vs(own_all, live, at_own).items()
        }
        rec["own_stop_set"] = len(own_all.stops)
        rec["harness_stops"] = len(hstops)
        results.append(rec)
        lines.append(
            f"{m} {s} k={k_inv:.4e} moved {rec['moved']}: control {nfields} of {nfields} "
            f"fields identical | decomposition "
            f"{'bit for bit' if not d else 'DIFFERS'}: {nread} reading fields, "
            f"{nstates} K states, {len(ph.kc_segments)} segments, "
            f"{len(ph.kc.intervals)} intervals ({len(ph.kc.attempts)} attempts), "
            f"K {ph.K.nsteps} steps" + ("" if not d else f"; first {d[0]!r}")
        )
        lines.append(
            "    own operators, harness stops: "
            + " ".join(
                f"{q} {v[0]:.2e} ({v[1]})" for q, v in rec["operators_share"].items()
            )
        )
        lines.append(
            f"    own operators, own stop set ({len(own_all.stops)} stops against "
            f"{len(hstops)}): "
            + " ".join(
                f"{q} {v[0]:.2e} ({v[1]})" for q, v in rec["both_shares"].items()
            )
        )
        print("\n".join(lines[-3:]), flush=True)
    ncells = len(results)
    nctl = sum(1 for r in results if r["control"]["holds"])
    ndec = sum(1 for r in results if r.get("decomposition", {}).get("holds"))
    nreads = sum(
        r.get("decomposition", {}).get("readings_compared", 0) for r in results
    )
    nreads_same = sum(
        r["decomposition"]["readings_compared"]
        for r in results
        if r.get("decomposition", {}).get("holds")
    )
    moved = [r for r in results if r["moved"]]
    lines.append("")
    lines.append(
        f"summary: live control {nctl} of {ncells} cells; decomposition bit for bit "
        f"{ndec} of {ncells} cells, {nreads_same} of {nreads} reading fields identical in "
        f"float.hex; moved junctions in the sample: "
        + ", ".join(f"{r['model']} {r['sector']} k={r['k_inv_Mpc']:.4e}" for r in moved)
    )
    lines.append(f"wall {time.perf_counter() - t_start:.1f} s")
    print("\n".join(lines[-2:]), flush=True)
    if filtered:
        return
    ea.write_outputs(
        args.out,
        "decomposition",
        prov,
        {"n": N, "cells": results},
        lines,
    )


if __name__ == "__main__":
    main()
