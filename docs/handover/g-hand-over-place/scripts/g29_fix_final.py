"""
handover prompt 29, Part C: what g29_fix_tables.py does not give, from the same run. Definitions: state/terms.md D and terms-addition-partC-2026-12-22.md.
    python -B g29_fix_final.py FIXTURE_RUN_DIR      -> out/partC_more.md, out/partC_more.json
1 counts per family; 2 table C: A_G and |D| per (b, N_G, rung); 3 the effect test on D; 4 section 3.3's grid; 5 the as-built calls at the two N_G of the references; 6 why expectation 9 fails; 7 the numerical rows.
A dagger marks a rung whose cells hold one of the two stationary points (out/marked_cells.json).
"""

import itertools
import json
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

import g29_fix_tables as F

X, W, h = F.X, F.W, F.h
OUT = X.HERE.parent / "out"
FAM = {"phase": "whole phase", "mixed": "as built", "numeric": "numerical row"}


def main():
    C = F.Cells(sys.argv[1])
    L, J = [], {}
    say = L.append
    rungs = [(s, x) for s, xs in X.D.LADDER.items() for x in xs]
    marked = {q["unit"] for q in json.loads((OUT / "marked_cells.json").read_text())}
    units = {k: d["unit"] for k, d in C.v.items()}
    mk = lambda row, b, nt, ng, s, x, o: units.get((row, b, nt, ng, s, x, o)) in marked
    say(
        "# 1. The cells of each family\n\n| family | cells run | different integrals (b, N_T, shape, x_resp, object) | different calculations: distinct (total, error, both parts) by float.hex | marked cells |\n|---|---|---|---|---|"
    )
    for row in FAM:
        ks = [k for k in C.v if k[0] == row]
        sig = {
            (
                k[1],
                k[2],
                *k[4:],
                *(
                    h(C.v[k][q])
                    for q in ("total", "total_abserr", "numeric_quad", "WKB_Levin")
                ),
            )
            for k in ks
        }
        say(
            f"| {FAM[row]} | {len(ks)} | {len({(k[1], k[2], *k[4:]) for k in ks})} | {len(sig)} | {sum(units[k] in marked for k in ks)} |"
        )
    say(
        f"\nAll: {len(C.v)}. Marked: {sum(u in marked for u in units.values())} of {len(marked)} listed."
    )

    G = lambda row, b, n, r, o, nt=X.N_T: C.get(row, b, nt, n, *r, o)
    for row in ("phase", "mixed"):
        say(f"\n# 2. {FAM[row]}: A_G and |D| at each N_G, N_T = 1.5, over S_N\n")
        if row == "mixed":
            say("**N_G is not a hand-over depth here.**")
        for b in X.BS:
            for lab, o in (("|A_G|", "Ep+G"), ("|D|", "R")):
                say(
                    f"\n**{lab}/S_N, b = {b:g}**\n\n| rung | "
                    + " | ".join(f"{n:g}" for n in X.DEPTHS)
                    + " | its declared error | most it moves over N_G |\n"
                    + "|---" * (len(X.DEPTHS) + 3)
                    + "|"
                )
                for r in rungs:
                    v, e = [], []
                    for n in X.DEPTHS:
                        (a, ea), (c, ec), S = (
                            G(row, b, n, r, o),
                            G(row, b, n, r, "Ep"),
                            abs(G(row, b, n, r, "R")[0]),
                        )
                        v.append(((a - c) / S)), e.append((ea + ec) / S)
                    d = (
                        "†"
                        if any(mk(row, b, X.N_T, n, *r, o) for n in X.DEPTHS)
                        else ""
                    )
                    say(
                        f"| {r[0]} {r[1]:g}{d} | "
                        + " | ".join(f"{abs(q):.2e}" for q in v)
                        + f" | {max(e):.1e} | {max(v) - min(v):.1e} |"
                    )
    say(
        "\n# 3. N_G's effect on D (section 3 of the addition: a pair of depths whose difference exceeds the sum of their errors)\n"
    )
    for row in ("phase", "mixed"):
        for b in X.BS:
            hit, big = [], (0.0, ())
            for r in rungs:
                v = {
                    n: (
                        G(row, b, n, r, "R")[0] - G(row, b, n, r, "Ep")[0],
                        G(row, b, n, r, "R")[1] + G(row, b, n, r, "Ep")[1],
                    )
                    for n in X.DEPTHS
                }
                for p, q in itertools.combinations(X.DEPTHS, 2):
                    d, e = abs(v[p][0] - v[q][0]), v[p][1] + v[q][1]
                    big = max(big, (d / e, (r, p, q)))
                    if d > e:
                        hit.append((r, p, q))
            J[f"D|{row}|{b:g}"] = len(hit)
            say(
                f"- {FAM[row]}, b = {b:g}: {len(hit)} pairs beyond their errors; the largest difference is {big[0]:.1e} of the errors, at {big[1]}"
            )
    say(
        "\n# 3a. Largest term of each rung, N_G = 1.5\n\n| family | b | largest term: number of rungs | rungs where G's is the largest | \\|A_G\\| / T's largest there |\n|---|---|---|---|---|"
    )
    for row in ("phase", "mixed"):
        for b in X.BS:
            n, g = Counter(), []
            for r in rungs:
                e = G(row, b, 1.5, r, "Ep")[0]
                a = {o: abs(C.fixed(row, b, *r, o)[0] - e) for o in W.T_TERMS} | {
                    "Ep+G": abs(G(row, b, 1.5, r, "Ep+G")[0] - e)
                }
                m = max(a, key=a.get)
                n[m[3:]] += 1
                if m == "Ep+G":
                    g.append((r, a["Ep+G"] / max(a[o] for o in W.T_TERMS)))
            say(
                f"| {FAM[row]} | {b:g} | {', '.join(f'{k} {v}' for k, v in n.most_common())} | {', '.join(f'{r[0]} {r[1]:g}' for r, _ in g) or 'none'} | {', '.join(f'{q:.1f}' for _, q in g) or '-'} |"
            )

    say(
        "\n# 4. The grid of section 3.3: over S_N. Whole phase is the one read; as built beside it\n"
    )
    NT, NG = (1.0, 1.5, 2.25), (0.5, 1.5, 2.5)
    grid = [(s, 980.0) for s in X.D.LADDER] + [("together", 1.0e8)]
    worst = defaultdict(lambda: (0.0, ""))
    say(
        "| family | b | rung | N_T | N_G | A_f | A_Tnum | A_Tphase | A_Tamp | A_G | error of A_G | D | sum of A_i - D | sum of the errors | rule |\n"
        + "|---" * 15
        + "|"
    )
    for row in ("phase", "mixed"):
        for b in X.BS:
            for r in grid:
                for nt in NT:
                    for ng in NG:
                        c = {
                            o: G(row, b, ng, r, o, nt)
                            for o in ("Ep", "R", "Ep+G", *W.T_TERMS)
                        }
                        S, e = abs(c["R"][0]), c["Ep"][0]
                        A = [c[o][0] - e for o in (*W.T_TERMS, "Ep+G")]
                        D = c["R"][0] - e
                        err = (
                            sum(c[o][1] for o in (*W.T_TERMS, "Ep+G", "R"))
                            + 6 * c["Ep"][1]
                        )
                        d = (
                            "†"
                            if any(mk(row, b, nt, ng, *r, o) for o in ("R", "Ep"))
                            else ""
                        )
                        good = abs(sum(A) - D) <= max(map(abs, A))
                        worst[row] = max(
                            worst[row],
                            (
                                abs(sum(A) - D) / max(map(abs, A)),
                                f"{b:g} {r} {nt} {ng}",
                            ),
                        )
                        worst[row, "err"] = max(
                            worst[row, "err"],
                            (abs(sum(A) - D) / err, f"{b:g} {r} {nt} {ng}"),
                        )
                        say(
                            f"| {FAM[row]} | {b:g} | {r[0]} {r[1]:g}{d} | {nt:g} | {ng:g} | "
                            + " | ".join(f"{q / S:+.2e}" for q in A)
                            + f" | {(c['Ep'][1] + c['Ep+G'][1]) / S:.1e} | {D / S:+.2e} | {(sum(A) - D) / S:+.1e} | {err / S:.1e} | {'adds up' if good else '**no**'} |"
                        )
    for k, v in worst.items():
        say(
            f"\n- worst {'|sum A_i - D| over the largest term' if isinstance(k, str) else '|sum A_i - D| over the sum of the errors'}, {FAM[k if isinstance(k, str) else k[0]]}: {v[0]:.1e} at {v[1]}"
        )

    say(
        "\n# 5. R on the as-built row at N_G = -0.5 and 1.5 (whether the 32 references would have been 32 calls there)\n"
    )
    for b in X.BS:
        for s in ("together", "q-smooth"):
            c = [
                json.loads(
                    (
                        Path(sys.argv[1])
                        / "cells"
                        / f"3.1__b{b:g}__NT1.5__NG{n:g}__{s}__980__R__mixed.json"
                    ).read_text()
                )
                for n in (-0.5, 1.5)
            ]
            v = [
                [
                    (g["label"], h(g["raw_value"]), h(g["raw_abserr"]))
                    for g in q["groups"]
                ]
                for q in c
            ]
            say(
                f"- b = {b:g}, {s} 980: {sum(p == q for p, q in zip(*v))} of {len(v[0])} group calls identical by float.hex"
            )

    say(
        "\n# 6. Expectation 9: the terms on the two rows, and which part of the integral carries each\n\n`quad` is the direct quadrature and `Levin` the phase quadrature; a term is said to enter through a part if that part differs from E's by float.hex.\n\n| b | family | term | rungs where it enters through quad | through Levin | cells with any direct quadrature | largest \\|A_i\\|/S_N | rungs where the two families differ by more than their errors |\n|---|---|---|---|---|---|---|---|"
    )
    for b in X.BS:
        for row in ("mixed", "phase"):
            for o in (*W.T_TERMS, "R-G"):
                q = l = nq = 0
                big, dif = 0.0, 0
                for r in rungs:
                    e, t = C.v[row, b, X.N_T, 1.5, *r, "Ep"], C.once[row, b, *r, o]
                    q += h(e["numeric_quad"]) != h(t["numeric_quad"])
                    l += h(e["WKB_Levin"]) != h(t["WKB_Levin"])
                    nq += e["numeric_quad"] != 0
                    big = max(
                        big,
                        abs(
                            C.fixed(row, b, *r, o)[0]
                            - C.get(row, b, X.N_T, 1.5, *r, "Ep")[0]
                        )
                        / abs(C.get(row, b, X.N_T, 1.5, *r, "R")[0]),
                    )
                    p, m = C.fixed("phase", b, *r, o), C.fixed("mixed", b, *r, o)
                    dif += abs(p[0] - m[0]) > p[1] + m[1]
                say(
                    f"| {b:g} | {FAM[row]} | {o} | {q} | {l} | {nq} | {big:.1e} | {dif} of 16 |"
                )

    say(
        "\n# 7. The numerical row (section 3.2): its error in the total\n\nStep: the fixture's source interval in log(1+z). (numerical - phase) is N_R on the numerical row less N_R on the phase, at the shallowest N_G; the spread over the N_G possible is beside it.\n"
    )
    say(
        "| b | shape | x_resp | N of z_r, for k | radians in the interval beside z_r | the row's own worst error, over A | (numerical - phase)/S_N | spread over N_G, /S_N | \\|N_R - N_E'\\|/S_N, numerical | the same, phase | sum of the declared errors, /S_N |\n"
        + "|---" * 11
        + "|"
    )
    for s in X.SMALL_SHAPES:
        for b in X.BS:
            for x in X.SMALL_X:
                (e, ee), (r, er) = C.get("numeric", b, 1.5, 0.0, s, x, "Ep"), C.get(
                    "numeric", b, 1.5, 0.0, s, x, "R"
                )
                f = C.v["numeric", b, 1.5, 0.0, s, x, "R"]["numeric_row"]
                ph = [
                    (C.get("phase", b, 1.5, n, s, x, "R"), n)
                    for n in X.DEPTHS
                    if ("phase", b, 1.5, n, s, x, "R") in C.v
                ]
                S = abs(ph[0][0][0]) if ph else abs(r)
                d = "†" if any(mk("phase", b, 1.5, n, s, x, "R") for _, n in ph) else ""
                a = (
                    f"{(r - ph[0][0][0]) / S:+.2e} | {(max(p[0][0] for p in ph) - min(p[0][0] for p in ph)) / S:.1e}"
                    if ph
                    else "no phase row | -"
                )
                say(
                    f"| {b:g} | {s} | {x:g}{d} | {f['N_r']:.2f} | {f['radians_deepest']:.3f} | {f['worst_error']:.1e} | {a} | {abs(r - e) / S:.1e} | {f'{abs(ph[0][0][0] - e) / S:.1e}' if ph else '-'} | {(ee + er + (ph[0][0][1] if ph else 0)) / S:.1e} |"
                )
    say(
        f"\nThe fixture's step is {C.v['numeric', 0.0, 1.5, 0.0, 'together', 30.0, 'R']['numeric_row']['step']:.4f}; Part B's grids have 0.0230 (out/partB_three.txt)."
    )
    walls = [d["cell_wall"] for d in C.v.values()]
    say(
        f"\nCells: wall {st.median(walls):.0f} s median, {max(walls):.0f} s the longest; not converged to the 1e-12 asked, limited by the rounding of the phase: {sum(bool(d['phase_limited']) for d in C.v.values())}; declared error over |total|: {max(d['declared'] for d in C.v.values()):.1e} at the most."
    )
    (OUT / "partC_more.md").write_text("\n".join(L) + "\n")
    (OUT / "partC_more.json").write_text(json.dumps(J, indent=1))


if __name__ == "__main__":
    main()
