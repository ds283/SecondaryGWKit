"""
`handover` prompt 23 §2.8, Q6 and Q12 for T (``state/rules.md`` §5, §7): the "before" records (the
dispatch SHA) set beside the "after" ones (the final tree).

- **Q6 (a):** ``out/q6_unchanged_{before,after}.json``'s T objects: every field of every object,
  value and piece compared as recorded (``float.hex`` strings, integers by equality). The phase
  and friction solver labels are the one allowed difference (prompt §0.1 item 3); any other is
  a stop (prompt §5);
- **Q6 (d), (e):** the same files' source grids and background tables, node by node;
- **Q6 (b):** ``out/q6_t_consumer_after_shard*of5.json``'s production against the changed
  ``T_part_d``, bar 1e-9; a reading over it is a stop;
- **Q6 (c):** the two runs' readings at every off-node point of every band: ``theta_mod_2pi``,
  ``dlnM_dz`` and ``omega`` identical in ``float.hex``, ``T_WKB = M sin`` exact in each tree, and
  how far ``M`` (and with it T) moved;
- **Q12 (a), (b) for T:** ``M``'s spline error at the stored samples' log-midpoints, and the
  consumer against the tight reference over the band and in its end intervals, per model, before
  and after.

    PYTHONPATH=. ./venv/bin/python docs/handover/g-exact-phase/scripts/q6_compare.py

writes ``out/q6_compare.{json,txt}``. Reads only the outputs named; computes nothing else.
"""

import argparse
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ge_common as ge  # noqa: E402

SCRIPT = Path(__file__).resolve()
BAR = 1.0e-9
NSHARDS = 5

#: the object fields that record the solver labels: the one allowed difference (rules.md §5 (a))
LABEL_PATHS = ("/object/_phase_solver", "/object/_friction_solver")
LABEL_KEYS = ("/solver_labels/phase", "/solver_labels/friction")

#: prompt 22's figures (rules.md §7 (b)), beside the before
P22 = {"LambdaCDM": (1.169e-7, 5.936e-8), "QCD": (1.457e-4, 2.394e-4)}


def walk(a, b, path, diffs, counter):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                diffs.append(
                    {"path": f"{path}/{k}", "before": a.get(k), "after": b.get(k)}
                )
                continue
            walk(a[k], b[k], f"{path}/{k}", diffs, counter)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append({"path": path, "length": [len(a), len(b)]})
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", diffs, counter)
    else:
        counter[0] += 1
        if a != b:
            diffs.append({"path": path, "before": a, "after": b})


def is_label(path):
    tail = path.split("]", 1)[-1] if "]" in path else path
    return any(path.endswith(p) for p in LABEL_PATHS + LABEL_KEYS) or tail in LABEL_KEYS


def compare_unchanged(before, after, lines):
    out = {}
    # (a) T
    t = {}
    stop = False
    for key in before["T"]:
        b, a = before["T"][key], after["T"][key]
        res = {}
        for part in ("object", "values", "pieces", "solver_labels"):
            diffs, n = [], [0]
            walk(b[part], a[part], f"/{part}", diffs, n)
            allowed = [d for d in diffs if is_label(d["path"])]
            other = [d for d in diffs if not is_label(d["path"])]
            res[part] = {
                "compared": n[0],
                "identical": n[0] - len(diffs),
                "label_differences": allowed,
                "other_differences": other,
            }
            stop = stop or bool(other)
        t[key] = res
        lines.append(
            f"Q6 (a) {key}: "
            + "; ".join(
                f"{p} {r['identical']} of {r['compared']} identical"
                + (
                    f" ({len(r['label_differences'])} label)"
                    if r["label_differences"]
                    else ""
                )
                + (
                    f" OTHER {len(r['other_differences'])}"
                    if r["other_differences"]
                    else ""
                )
                for p, r in res.items()
            )
        )
        for p, r in res.items():
            for d in r["label_differences"]:
                lines.append(f"    label {d['path']}: {d['before']} -> {d['after']}")
            for d in r["other_differences"][:20]:
                lines.append(f"    STOP {d}")
    out["T"] = t
    # (d), (e)
    for part in ("grid", "background"):
        res = {}
        for model in before[part]:
            for name in before[part][model]:
                diffs, n = [], [0]
                walk(
                    before[part][model][name],
                    after[part][model][name],
                    "",
                    diffs,
                    n,
                )
                res[f"{model} {name}"] = {"compared": n[0], "differ": len(diffs)}
                stop = stop or bool(diffs)
        out[part] = res
        lines.append(
            f"Q6 ({'d' if part == 'grid' else 'e'}) {part}: "
            + "; ".join(
                f"{k} {v['compared'] - v['differ']}/{v['compared']}"
                for k, v in res.items()
            )
        )
    out["stop"] = stop
    return out


def load_shards(label):
    cells = {}
    for i in range(NSHARDS):
        body = json.loads(
            (ge.OUT / f"q6_t_consumer_{label}_shard{i}of{NSHARDS}.json").read_text()
        )
        for c in body["cells"]:
            cells[(c["model"], c["k_index"])] = c
    return cells


def compare_consumer(before, after, lines):
    assert set(before) == set(after), "the two runs hold different cells"
    out = {"cells": len(after)}
    # (b)
    worst = {m: {"T": (0.0, None), "dT": (0.0, None)} for m in ge.MODELS}
    for (m, ik), c in after.items():
        for q in ("T", "dT"):
            v = c["Q6b"][q]["value"]
            if v > worst[m][q][0]:
                worst[m][q] = (v, ik)
    out["Q6b"] = {
        m: {q: {"value": v, "k_index": ik} for q, (v, ik) in d.items()}
        for m, d in worst.items()
    }
    out["Q6b_stop"] = any(v > BAR for d in worst.values() for v, _ in d.values())
    for m, d in worst.items():
        lines.append(
            f"Q6 (b) {m}: production against the changed T_part_d, worst T {d['T'][0]:.2e} "
            f"(k index {d['T'][1]}), dT {d['dT'][0]:.2e} (k index {d['dT'][1]}); bar {BAR:g}"
            + (" STOP" if max(d["T"][0], d["dT"][0]) > BAR else "")
        )
    # (c)
    n = same = 0
    diff_cols = {"theta_mod_2pi": 0, "dlnM_dz": 0, "omega": 0}
    m_moved = {m: (0.0, None) for m in ge.MODELS}
    T_moved = {m: (0.0, None) for m in ge.MODELS}
    exact = {"before": True, "after": True}
    for key, ca in after.items():
        cb = before[key]
        exact["before"] = exact["before"] and cb["exact_T_eq_M_sin"]
        exact["after"] = exact["after"] and ca["exact_T_eq_M_sin"]
        assert len(cb["readings_hex"]) == len(ca["readings_hex"])
        for rb, ra in zip(cb["readings_hex"], ca["readings_hex"]):
            assert rb[0] == ra[0], "the points differ"
            n += 1
            ok = True
            for j, col in ((1, "theta_mod_2pi"), (2, "dlnM_dz"), (3, "omega")):
                if rb[j] != ra[j]:
                    diff_cols[col] += 1
                    ok = False
            same += ok
            Mb, Ma = float.fromhex(rb[4]), float.fromhex(ra[4])
            rel = abs(Ma / Mb - 1.0)
            if rel > m_moved[key[0]][0]:
                m_moved[key[0]] = (rel, key[1])
            Tb, Ta = float.fromhex(rb[5]), float.fromhex(ra[5])
            dT = abs(Ta - Tb) / Mb
            if dT > T_moved[key[0]][0]:
                T_moved[key[0]] = (dT, key[1])
    out["Q6c"] = {
        "points": n,
        "phase_dlnM_omega_identical": same,
        "differing_by_column": diff_cols,
        "T_eq_M_sin_exact": exact,
        "M_rel_moved": {
            m: {"value": v, "k_index": ik} for m, (v, ik) in m_moved.items()
        },
        "T_moved_over_M": {
            m: {"value": v, "k_index": ik} for m, (v, ik) in T_moved.items()
        },
    }
    lines.append(
        f"Q6 (c): {same} of {n} points with theta_mod_2pi, dlnM_dz and omega identical in "
        f"float.hex (differing: {diff_cols}); T_WKB = M sin(theta) and dT_WKB_dz exact: before "
        f"{exact['before']}, after {exact['after']}"
    )
    for m in ge.MODELS:
        lines.append(
            f"    {m}: |M_after/M_before - 1| worst {m_moved[m][0]:.2e} (k index "
            f"{m_moved[m][1]}); |T_after - T_before|/M worst {T_moved[m][0]:.2e}"
        )
    # Q12 (a), (b)
    q12 = {}
    for m in ge.MODELS:
        row = {}
        for label, cells in (("before", before), ("after", after)):
            cs = [c for (mm, _), c in cells.items() if mm == m]
            ms = max(cs, key=lambda c: c["m_spline"]["M_spline"])
            r = {
                "M_spline_worst": ms["m_spline"]["M_spline"],
                "M_spline_worst_k_index": ms["k_index"],
                "lnM_spline_beside": max(c["m_spline"]["lnM_spline"] for c in cs),
            }
            for key in (
                "ref_prod_T",
                "ref_prod_dT",
                "ref_d_T",
                "ref_d_dT",
                "ref_rep_T",
            ):
                for span in ("band", "ends"):
                    best = max(cs, key=lambda c: c["ref"][key][span]["value"])
                    w = best["ref"][key][span]
                    r[f"{key}_{span}"] = {
                        "value": w["value"],
                        "k_index": best["k_index"],
                        "interval": w["interval"],
                        "z": w["z"],
                        "where": w["where"],
                    }
            row[label] = r
        q12[m] = row
        b, a = row["before"], row["after"]
        lines.append(
            f"Q12 (a) T {m}: M's spline worst before {b['M_spline_worst']:.3e} (k index "
            f"{b['M_spline_worst_k_index']}; ln M beside {b['lnM_spline_beside']:.3e}), after "
            f"{a['M_spline_worst']:.3e} (k index {a['M_spline_worst_k_index']}; ln M beside "
            f"{a['lnM_spline_beside']:.3e})"
        )
        for key, name in (("ref_prod_T", "T"), ("ref_prod_dT", "dT/dz")):
            for span in ("band", "ends"):
                wb, wa = b[f"{key}_{span}"], a[f"{key}_{span}"]
                lines.append(
                    f"Q12 (b) {name} {m} {span}: before {wb['value']:.4e} (k index "
                    f"{wb['k_index']}, interval {wb['interval']}, {wb['where']}), after "
                    f"{wa['value']:.4e} (k index {wa['k_index']}, interval {wa['interval']}, "
                    f"{wa['where']})"
                    + (
                        f"; prompt 22 {P22[m][0 if name == 'T' else 1]:.4g}"
                        if span == "band"
                        else ""
                    )
                )
        for span in ("band",):
            lines.append(
                f"    {m} representation's own error against the tight reference (d_exact): "
                f"before {b['ref_rep_T_' + span]['value']:.4e} (k index "
                f"{b['ref_rep_T_' + span]['k_index']}), after "
                f"{a['ref_rep_T_' + span]['value']:.4e}; T_part_d's: before "
                f"{b['ref_d_T_' + span]['value']:.4e}, after {a['ref_d_T_' + span]['value']:.4e}"
            )
    out["Q12_T"] = q12
    return out


def main():
    ap = argparse.ArgumentParser()
    # a check of this script on the before records against themselves: prints, writes nothing
    ap.add_argument("--after-label", default="after", choices=("after", "before"))
    args = ap.parse_args()
    prov = ge.provenance(SCRIPT)
    lines = []
    before = json.loads((ge.OUT / "q6_unchanged_before.json").read_text())
    after = json.loads((ge.OUT / f"q6_unchanged_{args.after_label}.json").read_text())
    payload = {
        "inputs_sha256": {
            n: ge.sha256_of(ge.OUT / n)
            for n in [
                "q6_unchanged_before.json",
                f"q6_unchanged_{args.after_label}.json",
            ]
            + [
                f"q6_t_consumer_{lab}_shard{i}of{NSHARDS}.json"
                for lab in ("before", args.after_label)
                for i in range(NSHARDS)
            ]
        }
    }
    payload["unchanged"] = compare_unchanged(before, after, lines)
    payload["consumer"] = compare_consumer(
        load_shards("before"), load_shards(args.after_label), lines
    )
    stop = payload["unchanged"]["stop"] or payload["consumer"]["Q6b_stop"]
    payload["stop"] = stop
    lines.append(f"stop: {stop}")
    print("\n".join(lines))
    if args.after_label == "after":
        ge.write_outputs("q6_compare", prov, payload, lines)


if __name__ == "__main__":
    main()
