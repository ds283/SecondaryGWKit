"""
handover prompt 28a §2.7: Part B's median |D| per (b, N), and the depths the references take.

D = N_R - N_E' per rung (terms.md §B.2), over the 16 rungs. At b = 0.2 on T-first `predicted` is
absent from the record, and is formed by prompt 28's `d28_tables.complete_normalisation`
(imported, a record), which checks its arithmetic bit for bit on every b = 0.2 cell that has it.

The rule (§2.7, terms.md §B.3 item 6): the shallowest N reached, and the N of least median |D|, or
N = 1.0 if that is 2.25 or deeper. Written to state/refs_depths.json and .md.

    python -B d28a_refs_depths.py MAIN_RUN_DIR

No Ray, no datastore, no lock.
"""

import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import d28a_cells as A  # noqa: E402  (prompt 28's scripts on sys.path, hash-checked)
import d28a_common as C  # noqa: E402
import d28_tables as T  # noqa: E402  (prompt 28's tables, a record)

STATE = HERE.parent / "state"
TERMS = ("f", "Tnum", "Tphase", "Tamp", "G")


def main():
    run_dir = Path(sys.argv[1])
    units = {}
    for line in open(run_dir / "checkpoint.jsonl"):
        if line.strip():
            rec = json.loads(line)
            units[rec["unit"]] = rec
    norm = T.complete_normalisation(units)

    def nval(d):
        return d["K"] * d["total"] / d["predicted"]

    def err(d):
        return abs(nval(d)) * d["declared"]

    rows, picks = [], {}
    for b in A.BS:
        per = {}
        for N in A.DEPTHS:
            Ds, floors = [], []
            for shape, xs in A.D.LADDER.items():
                for x in xs:
                    r, e = (
                        units[f"b={b:g}|N={N:g}|{o}|{shape}|{x:g}"]["data"]
                        for o in ("R", "Ep")
                    )
                    if r["status"] != "ok" or e["status"] != "ok":
                        continue
                    Ds.append(abs(nval(r) - nval(e)))
                    floors.append(err(r) + err(e))
            per[N] = statistics.median(Ds)
            rows.append(
                {
                    "b": b,
                    "N": N,
                    "rungs": len(Ds),
                    "median_abs_D": per[N],
                    "max_abs_D": max(Ds),
                    "median_declared": statistics.median(floors),
                    "rungs_D_within_declared": sum(d <= f for d, f in zip(Ds, floors)),
                }
            )
        least = min(per, key=per.get)
        picks[f"{b:g}"] = {
            "shallowest_reached": min(per),
            "least_median_N": least,
            "second": 1.0 if least >= 2.25 else least,
        }
    out = {
        "run": run_dir.name,
        "normalisation": norm,
        "rows": rows,
        "picks": picks,
        "script_sha256": C.sha256_of(__file__),
        "d28_tables_sha256": C.sha256_of(T.__file__),
        **C.git_state(),
    }
    C.write_json(STATE / "refs_depths.json", out)
    lines = [
        f"Median |D| over the 16 rungs, from `{run_dir.name}`; D = N_R − N_E′.",
        "",
        "| b | N | rungs | median \\|D\\| | largest \\|D\\| | median declared error of D | rungs with \\|D\\| within it |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        mark = " **least**" if picks[f"{r['b']:g}"]["least_median_N"] == r["N"] else ""
        lines.append(
            f"| {r['b']:g} | {r['N']:g} | {r['rungs']} | {r['median_abs_D']:.3e}{mark} | "
            f"{r['max_abs_D']:.3e} | {r['median_declared']:.2e} | {r['rungs_D_within_declared']} |"
        )
    text = "\n".join(lines) + "\n"
    (STATE / "refs_depths.md").write_text(text)
    print(text)
    print(norm, json.dumps(picks))


if __name__ == "__main__":
    main()
