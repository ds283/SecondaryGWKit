"""
`handover` prompt 23, Q10's summary (``state/rules.md`` §6): ``out/q10_cost_today.json`` (the
dispatch SHA) beside ``out/q10_cost_new.json`` (this prompt), per model: the medians and ranges of
the best-of-three wall per object (the first object of a k, which pays the solve, apart from the
rest; seeded and pure WKB apart too) and per ``GkSourcePolicyData`` build, the ratio new/today of
each median, and the per-object ratios (each object against the same object of the other arm),
with each arm's load as recorded.

    PYTHONPATH=. ./venv/bin/python docs/handover/g-exact-phase/scripts/q10_summary.py

writes ``out/q10_summary.{json,txt}`` (``--quick`` reads and writes the ``_quick`` files).
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ge_common as ge  # noqa: E402

SCRIPT = Path(__file__).resolve()
GROUPS = ("first_of_k", "rest", "seeded", "pure_wkb", "build")


def _objects(body):
    return {
        (c["model"], c["k_index"], o["kind"]): o
        for c in body["cells"]
        for o in c["objects"]
    }


def _builds(body):
    return {(c["model"], c["k_index"]): c["build"] for c in body["cells"]}


def _range(vs):
    return {
        "n": len(vs),
        "median": statistics.median(vs),
        "min": min(vs),
        "max": max(vs),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    suffix = "_quick" if args.quick else ""
    today = json.loads((ge.OUT / f"q10_cost_today{suffix}.json").read_text())
    new = json.loads((ge.OUT / f"q10_cost_new{suffix}.json").read_text())
    prov = ge.provenance(SCRIPT)
    prov["inputs"] = {
        f"q10_cost_{arm}{suffix}.json": {
            "sha256": ge.sha256_of(ge.OUT / f"q10_cost_{arm}{suffix}.json"),
            "git_head": body["provenance"]["git_head"],
            "script_sha256": body["provenance"]["script_sha256"],
        }
        for arm, body in (("today", today), ("new", new))
    }
    lines = [
        f"today (git {today['provenance']['git_head'][:9]}): load at the start "
        f"{today['load_start']}; at the end {today['load_end']}; wall {today['wall_s']:.1f} s",
        f"new (git {new['provenance']['git_head'][:9]}, tree dirty "
        f"{new['provenance']['tree_dirty']}): load at the start {new['load_start']}; at the "
        f"end {new['load_end']}; wall {new['wall_s']:.1f} s",
        "",
    ]
    o_t, o_n = _objects(today), _objects(new)
    b_t, b_n = _builds(today), _builds(new)
    assert set(o_t) == set(o_n), "the two arms timed different objects"
    assert set(b_t) == set(b_n)
    for key in o_t:
        assert o_t[key]["samples"] == o_n[key]["samples"], key
    out = {}
    for model in ge.MODELS:
        if model not in today["summary"]:
            continue
        rec = {}
        lines.append(f"{model}: wall per object (compute and store), best of three")
        for g in GROUPS:
            st, sn = today["summary"][model][g], new["summary"][model][g]
            ratio = sn["median"] / st["median"]
            rec[g] = {"today": st, "new": sn, "ratio_of_medians": ratio}
            lines.append(
                f"  {g:10s} today median {st['median']:.4f} s "
                f"({st['min']:.4f}..{st['max']:.4f}), new median {sn['median']:.4f} s "
                f"({sn['min']:.4f}..{sn['max']:.4f}); new/today {ratio:.3f}"
            )
        for label, pick in (
            ("first object of a k", lambda o: o["first_of_k"]),
            ("the rest", lambda o: not o["first_of_k"]),
        ):
            rs = [
                o_n[k]["best"] / o_t[k]["best"]
                for k in o_t
                if k[0] == model and pick(o_t[k])
            ]
            r = _range(rs)
            rec[f"per_object_ratio_{'first' if 'first' in label else 'rest'}"] = r
            lines.append(
                f"  per-object new/today, {label}: median {r['median']:.3f}, range "
                f"{r['min']:.3f}..{r['max']:.3f} (n = {r['n']})"
            )
        rs = [b_n[k]["best"] / b_t[k]["best"] for k in b_t if k[0] == model]
        r = _range(rs)
        rec["per_build_ratio"] = r
        lines.append(
            f"  per-build new/today: median {r['median']:.3f}, range "
            f"{r['min']:.3f}..{r['max']:.3f} (n = {r['n']})"
        )
        lines.append("")
        out[model] = rec
    ge.write_outputs(f"q10_summary{suffix}", prov, {"per_model": out}, lines)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
