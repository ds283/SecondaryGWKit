"""
`handover` prompt 23 §2.1 step 2 and §2.8, Q12 for G on the harness (``state/rules.md`` §7): Part 4's
``G_part`` run as it stands, on its 12 G cells, and

- **the control** (rules.md §7 (b)): its per-cell ``worst.d`` against the shard's, which the
  harness as committed at the dispatch SHA must reproduce in 12 of 12 cells; with ``--label
  after`` (rules.md §0's change made) how far each moved;
- **the amplitude's spline error** (rules.md §7 (a)): ``G_part``'s own amplitude spline (of A as
  committed, of ln A after rules.md §0), read at the log-midpoints of consecutive samples, against
  the representation's own envelope there (``exact(z_s)``), beside h^4 p^4/384. The midpoints read
  are the band's: the middle off-node source of every band interval that holds no side sample,
  the only log-midpoints at which Part 4's K was stopped (rules.md §7 reads "of each piece"; the
  margin above the band top has no stop). Beside it, a cubic spline of the other quantity (ln A
  before, A after) on the same samples and cuts;
- **the consumer against the tight reference**, over the band and in its end intervals (the first
  and last band interval), from ``G_part``'s own rows.

``G_part``'s ``option_d`` and ``split_splines`` are wrapped (``unittest.mock``) only to keep what
they return: the ``Src`` and the pieces. Nothing of the harness is copied.

    PYTHONPATH=. ./venv/bin/python docs/handover/g-exact-phase/scripts/q12_g_part.py --label before

writes ``out/q12_g_part_{label}.{json,txt}``. No Ray, no store, no lock.
"""

import argparse
import sys
import time
from math import exp, log, log1p
from pathlib import Path
from unittest import mock

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ge_common as ge  # noqa: E402

SCRIPT = Path(__file__).resolve()


def run_cell(M, ik, k_inv, shard_rec, label):
    S = ge.k_setup(M, k_inv)
    bps = S["bps"]
    captured = {}
    real_option_d, real_split = ge.p4.option_d, ge.p4.split_splines

    def option_d(*a, **kw):
        out = real_option_d(*a, **kw)
        captured["src"] = out[0]
        return out

    def split_splines(xs, cols, cuts):
        out = real_split(xs, cols, cuts)
        captured.setdefault("splits", []).append((list(xs), cols, list(cuts), out))
        return out

    with mock.patch.object(ge.p4, "option_d", option_d), mock.patch.object(
        ge.p4, "split_splines", split_splines
    ):
        rec = ge.p4.G_part(M, S, bps)
    assert len(captured["splits"]) == 1
    xs, cols, cuts, pieces = captured["splits"][0]
    z_R = rec["z_R"]
    bg = ge.br.Bg(M["model"], "G", S["k"])
    exact = ge.G_exact(M, bps, captured["src"], bg, z_R)

    # which quantity the harness splined: A (as committed) or ln A (rules.md §0)
    inp = ge.G_inputs(M, S, with_ref=False)
    samples = list(inp["d_nodes"]) + ge.p4.side_samples(
        bps, inp["d_nodes"][-1], inp["d_nodes"][0], M["standoff"]
    )
    assert [log1p(z) for z in samples] == xs
    env = [exact(z)[2] for z in samples]
    splined_ln = all(c == log(e) for c, e in zip(cols[0], env))
    splined_A = all(c == e for c, e in zip(cols[0], env))
    assert splined_ln != splined_A, (splined_ln, splined_A)
    assert splined_ln == (label == "after"), (label, splined_ln)
    other = real_split(
        xs, [[e for e in env] if splined_ln else [log(e) for e in env]], cuts
    )

    def amp_of(pcs, x, is_ln):
        v = ge.p4.eval_split(pcs, x)[0]
        return exp(v) if is_ln else v

    # the band's log-midpoints with no sample between the two nodes
    srt = sorted(xs)
    mids = []
    for r in rec["band"]:
        zl, zh = r["z_lo"], r["z_hi"]
        xl, xh = log1p(zl), log1p(zh)
        if any(xl < x < xh for x in srt):
            continue
        z_mid = ge.p4.off_points([(zl, zh)])[0][1]
        z_m = z_mid
        env_m = exact(z_m)[2]
        e_own = abs(amp_of(pieces, log1p(z_m), splined_ln) / env_m - 1.0)
        e_other = abs(amp_of(other, log1p(z_m), not splined_ln) / env_m - 1.0)
        A_lo, A_hi = exact(zl)[2], exact(zh)[2]
        h = xh - xl
        p = (log(A_hi) - log(A_lo)) / h
        mids.append(
            {
                "z": z_m,
                "z_lo": zl,
                "z_hi": zh,
                "err_A_spline": e_other if splined_ln else e_own,
                "err_lnA_spline": e_own if splined_ln else e_other,
                "pred_h4p4_384": h**4 * p**4 / 384.0,
                "h": h,
                "p": p,
            }
        )
    band_d = [r["d"] for r in rec["band"]]
    ends = [band_d[0], band_d[-1]] if band_d else []
    shard_d = shard_rec["worst"]["d"]
    rows_equal = sum(
        1 for a, b in zip(rec["band"], shard_rec["band"]) if a["d"] == b["d"]
    )
    return {
        "k_index": ik,
        "k_inv_Mpc": k_inv,
        "z_R": z_R,
        "splined": "lnA" if splined_ln else "A",
        "worst_d": rec["worst"]["d"],
        "worst_d_shard": shard_d,
        "worst_d_equal": rec["worst"]["d"] == shard_d,
        "worst_d_moved_rel": (
            abs(rec["worst"]["d"] / shard_d - 1.0) if shard_d else None
        ),
        "band_rows_d_equal": rows_equal,
        "band_rows": len(rec["band"]),
        "worst_d_exact": rec["worst"]["d_exact"],
        "worst_d_end_intervals": max(ends) if ends else None,
        "midpoints": mids,
        "worst_err_A_spline": max((m["err_A_spline"] for m in mids), default=None),
        "worst_err_lnA_spline": max((m["err_lnA_spline"] for m in mids), default=None),
        "median_err_A_spline": (
            float(ge.np.median([m["err_A_spline"] for m in mids])) if mids else None
        ),
        "median_pred": (
            float(ge.np.median([m["pred_h4p4_384"] for m in mids])) if mids else None
        ),
        "junction_moved": rec["junction_moved"],
        "d_failed": rec["d_failed"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", choices=("before", "after"), required=True)
    ap.add_argument("--model")
    ap.add_argument("--k-index", type=int)
    args = ap.parse_args()
    prov = ge.provenance(SCRIPT)
    shards = ge.load_p4_G()
    t0 = time.perf_counter()
    cells, lines = [], []
    for model in ge.MODELS:
        if args.model is not None and args.model != model:
            continue
        M = ge.p2.model_bundle(model)
        for ik in ge.G_K_INDICES:
            if args.k_index is not None and ik != args.k_index:
                continue
            k_inv = ge.p2.K_INV_MPC[ik]
            tc = time.perf_counter()
            c = run_cell(M, ik, k_inv, shards[(model, ik)], args.label)
            c["model"] = model
            c["wall_seconds"] = time.perf_counter() - tc
            cells.append(c)
            line = (
                f"{model} k={k_inv:.4e} (index {ik}): G_part splines {c['splined']}; worst (d) "
                f"vs tight {c['worst_d']:.6e} (shard {c['worst_d_shard']:.6e}, equal "
                f"{c['worst_d_equal']}, moved {c['worst_d_moved_rel']:.2e}; band rows equal "
                f"{c['band_rows_d_equal']}/{c['band_rows']}); end intervals "
                f"{c['worst_d_end_intervals']:.3e}; (d) exact {c['worst_d_exact']:.3e} | "
                f"amplitude at {len(c['midpoints'])} band log-midpoints: A spline worst "
                f"{c['worst_err_A_spline']:.3e} median {c['median_err_A_spline']:.3e} (median "
                f"h^4p^4/384 {c['median_pred']:.3e}); ln A spline worst "
                f"{c['worst_err_lnA_spline']:.3e}; {c['wall_seconds']:.1f} s"
            )
            lines.append(line)
            print(line, flush=True)
    if args.model is not None or args.k_index is not None:
        return
    summary = []
    for model in ge.MODELS:
        cs = [c for c in cells if c["model"] == model]
        summary.append(
            f"{model}: worst (d) vs tight {max(c['worst_d'] for c in cs):.6e} (shards "
            f"{max(c['worst_d_shard'] for c in cs):.6e}); in end intervals "
            f"{max(c['worst_d_end_intervals'] for c in cs):.3e}; cells reproducing the shard's "
            f"worst (d) bit for bit {sum(c['worst_d_equal'] for c in cs)}/{len(cs)}; amplitude "
            f"spline worst: A {max(c['worst_err_A_spline'] for c in cs):.3e}, ln A "
            f"{max(c['worst_err_lnA_spline'] for c in cs):.3e}"
        )
    lines += [""] + summary + [f"wall time {time.perf_counter() - t0:.1f} s"]
    print("\n".join(summary))
    ge.write_outputs(
        f"q12_g_part_{args.label}", prov, {"label": args.label, "cells": cells}, lines
    )


if __name__ == "__main__":
    main()
