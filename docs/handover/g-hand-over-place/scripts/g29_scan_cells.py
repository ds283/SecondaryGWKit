"""
handover prompt 29: every stationary point of a phase group in every cell of `g-fixture`, over the cell's OWN recorded Levin sub-intervals and the groups it integrated. The saved cells do not hold
the integrator's guard record, so the scan is made again: B2's (4,001 points in log(1+z) of the exact Bessel rates, as b2_checks.stationary), each sign change then located. One calculation per distinct
(b, shape, x_resp, sub-interval), shared by the cells that have it. And the 32 references: a segment whose fitted phase is not monotone, or was integrated directly, would hold a point.
    python -B g29_scan_cells.py FIXTURE_RUN_DIR REFS_RUN_DIR      -> out/scan_cells.json, .txt
"""

import json
import sys
import warnings
from collections import Counter, defaultdict
from math import expm1, log1p
from pathlib import Path

import numpy as np

import g29_fix_cell  # noqa: F401
import g29_fix as X

from ComputeTargets.tests.test_phase_groups import ExactTk

OUT = Path(__file__).resolve().parent.parent / "out"
SIGN = {"+": 1, "-": -1}


def terms(label):
    """'G-q+r' -> {'G': 1, 'q': -1, 'r': 1}"""
    out, s = {}, 1
    for c in label:
        if c in SIGN:
            s = SIGN[c]
        else:
            out[c] = s
    return out


def main():
    fix, refs = map(Path, sys.argv[1:3])
    warnings.simplefilter("ignore")
    fac, done, pts, cells = {}, {}, [], 0
    status, small, ends = Counter(), {}, Counter()
    rows = 0
    from scipy.optimize import brentq

    for p in sorted((fix / "cells").glob("*.json")):
        c = json.loads(p.read_text())
        cells += 1
        status[c["status"]] += 1
        b, s, x = c["b"], c["shape"], c["x_resp"]
        if (b, s, x) not in fac:
            w = X.TQ.w_of_b(b)
            sh, m = X.D.A2.scaled_shape(
                next(q for q in X.TQ.SHAPES if q.name == s), x
            ), X.TQ.FakeModel(w)
            zr = X.TQ.z_at_tau(m, x / (sh.r * w**0.5))
            fac[b, s, x] = (
                {
                    "G": X.TQ.ExactGk(sh.k, w, zr, m),
                    "q": ExactTk(sh.q, w, m),
                    "r": ExactTk(sh.r, w, m),
                },
                sh.k,
                zr,
                m,
            )
        obj, k, zr, m = fac[b, s, x]
        hit = []
        ends[abs(min(g["z_min"] for g in c["groups"]) / zr - 1) < 1e-9] += 1
        for g in c["groups"]:
            key = (b, s, x, g["z_min"], g["z_max"], g["label"])
            rows += 1
            if key not in done:
                t = terms(g["label"])
                f = lambda u: sum(
                    v
                    * obj[n].phase.theta_deriv(
                        float(u), x_is_log=True, log_derivative=True
                    )
                    for n, v in t.items()
                )
                with X.g_setting(-0.5, "phase"):
                    u = np.linspace(log1p(g["z_min"]), log1p(g["z_max"]), 4001)
                    each = {
                        n: np.array(
                            [
                                obj[n].phase.theta_deriv(
                                    float(y), x_is_log=True, log_derivative=True
                                )
                                for y in u
                            ]
                        )
                        for n in t
                    }
                    tot = sum(v * each[n] for n, v in t.items())
                    i = np.nonzero(
                        (np.sign(tot[:-1]) != np.sign(tot[1:])) | (tot[:-1] == 0)
                    )[0]
                    zs = [expm1(brentq(f, u[j], u[j + 1], xtol=1e-14)) for j in i]
                rel = np.abs(tot) / np.max([np.abs(v) for v in each.values()], axis=0)
                done[key] = [(z, k * (1 + z) / m.Hubble(z)) for z in zs], float(
                    rel.min()
                )
            r, rel = done[key]
            hit += [dict(group=g["label"], z=z, k_over_aH=q) for z, q in r]
            if not r:
                q = small.setdefault(g["label"], (9.0, None))
                if rel < q[0]:
                    small[g["label"]] = (rel, p.stem)
        for h in hit:
            pts.append(
                dict(
                    unit=p.stem,
                    b=b,
                    N_T=c["N_T"],
                    N_G=c["N_G"],
                    row=c["row"],
                    shape=s,
                    x_resp=x,
                    object=c["object"],
                    **h,
                )
            )
    txt = [
        f"{cells} cells, status {dict(status)}; {rows} (cell, sub-interval, group) calls, {len(done)} distinct intervals scanned at 4,001 points; the lowest end is z_resp in {dict(ends)}",
        f"{len(pts)} points in {len({q['unit'] for q in pts})} cells",
        "",
    ]
    by = defaultdict(list)
    for q in pts:
        by[q["group"], q["b"], q["N_T"], q["shape"], q["x_resp"], q["row"]].append(q)
    txt.append(
        "| group | b | N_T | shape | x_resp | row | cells | N_G | z | k tau of the point |\n"
        + "|---" * 10
        + "|"
    )
    tau = (
        lambda q: fac[q["b"], q["shape"], q["x_resp"]][3].tau(q["z"])
        * fac[q["b"], q["shape"], q["x_resp"]][1]
    )
    for key, v in sorted(by.items()):
        assert len({q["unit"] for q in v}) == len(v), "two points in one call"
        txt.append(
            "| "
            + " | ".join(f"{t:g}" if isinstance(t, float) else t for t in key)
            + f" | {len(v)} | {', '.join(f'{n:g}' for n in sorted({q['N_G'] for q in v}))} | {min(q['z'] for q in v):.6g} to {max(q['z'] for q in v):.6g} | {min(map(tau, v)):.5f} to {max(map(tau, v)):.5f} |"
        )
    known = lambda q: q["row"] == "phase" and (
        (q["group"], q["b"], q["shape"], q["N_T"]) == ("G+q+r", 0.0, "together", 1.0)
        or (q["group"], q["b"], q["shape"]) == ("G-q+r", 0.2, "T-first")
        and abs(tau(q) - 1.50995) < 1e-4
    )
    new = [q for q in pts if not known(q)]
    marked = {
        q["unit"].replace("/", "") for q in json.load(open(OUT / "marked_cells.json"))
    }
    name = (
        lambda u: u.replace("|", "__")
        .replace("=", "")
        .replace(":", "_")
        .replace("+", "p")
    )
    marked = {name(u) for u in marked}
    found = {q["unit"] for q in pts}
    txt.append(
        f"\n**Points other than the two confirmed: {len(new)}** {[q['unit'] for q in new][:20]}"
    )
    txt.append(
        f"Cells found and not in out/marked_cells.json: {sorted(found - marked)[:20]} ({len(found - marked)}); marked and not found: {sorted(marked - found)[:20]} ({len(marked - found)})"
    )
    txt.append(
        "\nNearest approach of each group's rate to zero where it has no sign change (fraction of the largest rate in it): "
        + "; ".join(f"{g} {v[0]:.3g} ({v[1]})" for g, v in sorted(small.items()))
    )
    d, bad, n = Counter(), [], 0
    for line in open(refs / "checkpoint.jsonl"):
        r = json.loads(line)
        t = r["data"]["reading"]["tmap"]
        n += 1
        d[bool(t["all_monotone"]), t["direct_segments"]] += 1
        if not t["all_monotone"] or t["direct_segments"]:
            bad.append(r["unit"])
    txt.append(
        f"\nReferences: {n} readings of {len({tuple(json.loads(l)['unit'].split('|')[:5]) for l in open(refs / 'checkpoint.jsonl')})} calls; (all segments monotone, segments integrated directly): {dict(d)}; readings with either: {bad}"
    )
    (OUT / "scan_cells.txt").write_text("\n".join(txt) + "\n")
    (OUT / "scan_cells.json").write_text(json.dumps(pts, indent=0))
    print("\n".join(txt))


if __name__ == "__main__":
    main()
