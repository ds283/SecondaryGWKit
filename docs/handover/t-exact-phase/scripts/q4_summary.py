"""
`handover` prompt 22 §2.1, Q4's verdict: reads ``out/q4_end_samples_shard*of*.json`` and applies
``state/rules.md`` §1's rule, fixed before the measurement: the straddling pair is taken only if,
for each model and for each of T and dT/dz, its worst is no larger than the side samples' worst at
three significant figures. Also reports the control (the "side" arrangement against prompt 19's
shards), the unrepresented points, the ten cells that differ most, and the worst by location.

    PYTHONPATH=. ./venv/bin/python docs/handover/t-exact-phase/scripts/q4_summary.py
"""

import json
import sys
from math import inf
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import te_common as te  # noqa: E402

SCRIPT = Path(__file__).resolve()


def sig3(v):
    return inf if v == inf else float(f"{v:.2e}")


def main():
    prov = te.provenance(SCRIPT)
    shards = sorted(te.OUT.glob("q4_end_samples_shard*of*.json"))
    cells = []
    inputs = {}
    for p in shards:
        body = json.loads(p.read_text())
        cells += body["cells"]
        inputs[p.name] = {
            "script_sha256": body["provenance"]["script_sha256"],
            "te_common_sha256": body["provenance"]["te_common_sha256"],
            "git_head": body["provenance"]["git_head"],
            "file_sha256": te.sha256_of(p),
        }
    lines = [f"inputs: {len(shards)} shard files, {len(cells)} cells"]
    for n, i in inputs.items():
        lines.append(f"  {n}: sha256 {i['file_sha256']} (script {i['script_sha256']})")
    # The control is T's: since the user's decision after prompt 22's Q2 stop (2026-12-15)
    # consumer_d splines (1+z) d ln M/dz, which T does not read, so the 'side' arrangement
    # reproduces Part 4's T bit for bit and its dT is recorded beside Part 4's, not compared
    ctl = [c for c in cells if not c["control_equal"]["T"]]
    dT_ratio = [c["worst"]["side"]["dT"] / c["part4_worst_d"]["dT"] for c in cells]
    lines.append(
        f"control: 'side' worst T equal to Part 4's shard (float after JSON) in "
        f"{len(cells) - len(ctl)} of {len(cells)} cells; dT equal in "
        f"{sum(1 for c in cells if c['control_equal']['dT'])}, now/Part 4 in "
        f"{min(dT_ratio):.4f}..{max(dT_ratio):.4f}"
    )
    for c in ctl:
        lines.append(f"  CONTROL MISMATCH {c['model']} k index {c['k_index']}")
    verdict = {}
    allpair = True
    for model in te.MODELS:
        mc = [c for c in cells if c["model"] == model]
        for q in ("T", "dT"):
            ws = max(c["worst"]["side"][q] for c in mc)
            wp = max(c["worst"]["pair"][q] for c in mc)
            ok = sig3(wp) <= sig3(ws)
            allpair = allpair and ok
            verdict[f"{model} {q}"] = {"side": ws, "pair": wp, "pair_no_larger": ok}
            lines.append(
                f"{model} {'T' if q == 'T' else 'dT/dz'}: worst side {ws:.3e}, worst pair "
                f"{wp:.3e}; pair no larger at 3 s.f.: {ok}"
            )
        unrep = [c for c in mc if c["pair_unrepresented_points"]]
        lines.append(
            f"{model}: 'pair' leaves points with no piece in {len(unrep)} of {len(mc)} cells "
            f"({sum(c['pair_unrepresented_points'] for c in unrep)} points): "
            + ", ".join(
                f"k index {c['k_index']} ({c['pair_unrepresented_points']})"
                for c in unrep
            )
        )
        lines.append(
            f"{model}: cells with side samples: "
            f"{sum(1 for c in mc if c['side_samples'])} of {len(mc)}; cells where the two "
            f"arrangements differ at all: "
            f"{sum(1 for c in mc if c['worst']['side'] != c['worst']['pair'])}"
        )
    lines.append(
        "VERDICT (rules.md §1): "
        + (
            "the straddling pair is taken; the piece table carries no end samples"
            if allpair
            else "the side samples are kept; the piece table carries the end samples"
        )
    )

    # the ten cells where they differ most, by the larger ratio pair/side over T and dT/dz
    def ratio(c):
        return max(
            (
                c["worst"]["pair"][q] / c["worst"]["side"][q]
                if c["worst"]["side"][q]
                else inf
            )
            for q in ("T", "dT")
        )

    lines.append(
        "the ten cells that differ most (pair / side, the larger of T and dT/dz):"
    )
    for c in sorted(cells, key=ratio, reverse=True)[:10]:
        rows = c["rows"]
        wq = max(
            ("T", "dT"),
            key=lambda q: c["worst"]["pair"][q] / max(c["worst"]["side"][q], 1e-300),
        )
        r = max(rows, key=lambda r: r["pair"][wq])
        lines.append(
            f"  {c['model']} k={c['k_inv_Mpc']:.4e} (index {c['k_index']}): ratio "
            f"{ratio(c):.3g}; T side {c['worst']['side']['T']:.3e} pair "
            f"{c['worst']['pair']['T']:.3e}; dT/dz side {c['worst']['side']['dT']:.3e} pair "
            f"{c['worst']['pair']['dT']:.3e}; pair's worst {wq} interval z in "
            f"[{r['z_lo']:.6e}, {r['z_hi']:.6e}] ({r['where']}), "
            f"{len(r['pair_unrepresented'])} unrepresented points there"
        )
    # by location: rules.md §3 item 4 (the declaration's discontinuities, as the shards
    # recorded "where"), and p5_readings.py Part 4's own set (the discontinuities prompt 19's
    # Part 1 census saw in its bands: z = 8.6448e11 only), for comparison with Part 4's numbers
    p5_disc = p5_discontinuities()
    lines.append(
        f"p5_readings.py's discontinuities (from prompt 19's Part 1 census): {p5_disc}"
    )
    for label, where_of in (
        ("declared discontinuities", lambda r: r["where"]),
        (
            "p5_readings.py's set",
            lambda r: te.location(r["z_lo"], r["z_hi"], p5_disc),
        ),
    ):
        by_location(cells, label, where_of, lines)
    te.write_outputs(
        "q4_summary",
        prov,
        {
            "inputs": inputs,
            "verdict": verdict,
            "pair_taken": allpair,
            "control_mismatches": [(c["model"], c["k_index"]) for c in ctl],
        },
        lines,
    )
    print("\n".join(lines))


def p5_discontinuities():
    """p5_readings.py ``part4``'s ``disc``, read as it reads it."""
    return sorted(
        {
            round(z, -3)
            for p in sorted(te.P19_OUT.glob("p1_treatments_shard*of*.json"))
            for c in json.loads(p.read_text())["census"]
            for z, kd in zip(c["band_z"], c["band_kind"])
            if kd == "discontinuity"
        }
    )


def by_location(cells, label, where_of, lines):
    for model in te.MODELS:
        for q in ("T", "dT"):
            parts = []
            for where in ("above a discontinuity", "holding one", "below every one"):
                rs = [
                    (r, c)
                    for c in cells
                    if c["model"] == model
                    for r in c["rows"]
                    if where_of(r) == where
                ]
                if not rs:
                    parts.append(f"{where}: 0 intervals")
                    continue
                ws = max(r["side"][q] for r, _ in rs)
                wp = max(r["pair"][q] for r, _ in rs)
                parts.append(
                    f"{where}: {len(rs)} intervals, side {ws:.3e} pair {wp:.3e}"
                )
            lines.append(f"by location ({label}), {model} {q}: " + "; ".join(parts))


if __name__ == "__main__":
    main()
