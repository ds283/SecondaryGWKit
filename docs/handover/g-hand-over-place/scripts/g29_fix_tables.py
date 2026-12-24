"""
handover prompt 29, Part C's tables, by terms.md section D and its two dated additions. -> out/partC.md, out/partC.json
    python -B g29_fix_tables.py FIXTURE_RUN_DIR
N = K total/predicted; e = |N| declared; A_i = N_{E'+i} - N_{E'}; B_G = N_R - N_{R-G}; D = N_R - N_{E'}; S_N = |N_R|. The two families are never mixed, and C-d, Q7 and Q8 are read from the whole-phase one.
"""

import itertools
import json
import statistics as st
import sys
from pathlib import Path

import g29_fix_rows as W

X = W.X
import d28_tables as T28  # noqa: E402  (a record: complete_normalisation)

T = ("f", "Tnum", "Tphase", "Tamp")
h = lambda v: float(v).hex()


def load(path, tag):
    out = {}
    for line in open(path):
        r = json.loads(line)
        d = dict(r["data"], unit=r["unit"])
        out[r["unit"]] = dict(data=d)
    return out


class Cells:
    def __init__(self, run):
        raw = load(Path(run) / "checkpoint.jsonl", "29")
        bad = [u for u, c in raw.items() if c["data"].get("status") != "ok"]
        self.bad = bad
        old = {u: c for u, c in load(W.P28A, "28a").items() if c["data"].get("N") == X.N_T and c["data"]["status"] == "ok"}
        self.norm = T28.complete_normalisation(raw | {("28a", u): c for u, c in old.items()})
        self.v = {}
        for c in raw.values():
            d = c["data"]
            if d["status"] == "ok":
                self.v[d["row"], d["b"], d["N_T"], d["N_G"], d["shape"], d["x_resp"], d["object"]] = d
        self.once = {}
        for c in old.values():
            d = c["data"]
            if d["object"] != "Ep+G" and d["object"] != "R" and d["object"] != "Ep":
                self.once["mixed", d["b"], d["shape"], d["x_resp"], d["object"]] = d
        for (row, b, nt, ng, s, x, o), d in self.v.items():
            if nt == X.N_T and ng == W.ONCE and o in (*W.T_TERMS, "R-G"):
                self.once.setdefault((row, b, s, x, o), d)

    def get(self, *k):
        d = self.v[k]
        n = d["K"] * d["total"] / d["predicted"]
        return n, abs(n) * d["declared"]

    def fixed(self, row, b, s, x, o):
        d = self.once[row, b, s, x, o]
        n = d["K"] * d["total"] / d["predicted"]
        return n, abs(n) * d["declared"]


def pick(stat_lo, stat_hi, value):
    """terms-addition-partC section 3, C-d steps 2 and 3."""
    ds = list(value)
    apart = [(a, b) for a, b in itertools.combinations(ds, 2) if stat_hi[a] < stat_lo[b] or stat_hi[b] < stat_lo[a]]
    if not apart:
        return "discriminates at the rungs listed, but no two depths' statistics are told apart: no depth named"
    best = min(ds, key=value.get)
    tied = [d for d in ds if value[d] <= 2 * value[best] or not (stat_hi[best] < stat_lo[d])]
    return f"least at {best:g}; tied {tied}; named by the convention {tied[0]:g}"


def main():
    C = Cells(sys.argv[1])
    rungs = [(s, x) for s, xs in X.D.LADDER.items() for x in xs]
    L, J = [], {}
    say = L.append
    say(f"# Part C, from `{Path(sys.argv[1]).name}`\n\nCells not ok: {len(C.bad)} {C.bad[:20]}. Normalisation {C.norm}.\n")
    for row, name in (("phase", "WHOLE-PHASE rows (C-d, Q7 and Q8 are read here; seeds exact, no numerical side)"), ("mixed", "AS-BUILT rows (N_G is not a hand-over depth)")):
        say(f"\n# {name}\n")
        for b in X.BS:
            say(f"\n## b = {b:g}, N_T = {X.N_T}\n")
            G = lambda n, s, x, o: C.get(row, b, X.N_T, n, s, x, o)
            # E' must not depend on N_G
            ep = [(s, x) for s, x in rungs if len({h(C.v[row, b, X.N_T, n, s, x, "Ep"]["total"]) for n in X.DEPTHS}) > 1]
            say(f"E' the same to the last bit at every N_G on {len(rungs) - len(ep)} of {len(rungs)} rungs{': not on ' + str(ep) if ep else ''}.")
            if row == "mixed":
                say("Distinct calculations over the 11 N_G, by (total, error): " + "; ".join(
                    f"{s} {x:g}: E'+G {len({(h(C.v[row, b, X.N_T, n, s, x, 'Ep+G']['total']), h(C.v[row, b, X.N_T, n, s, x, 'Ep+G']['total_abserr'])) for n in X.DEPTHS})}, R {len({(h(C.v[row, b, X.N_T, n, s, x, 'R']['total']), h(C.v[row, b, X.N_T, n, s, x, 'R']['total_abserr'])) for n in X.DEPTHS})}"
                    for s, x in rungs))
            for o, lab in (("Ep+G", "N_{E'+G}"), ("R", "N_R")):
                say(f"\n**N_G's effect on {lab}, rung by rung** (largest difference between two depths, beside the sum of their errors; an effect is a pair whose difference exceeds its own sum)\n\n| rung | largest difference | sum of errors | /S_N | pairs beyond their errors |\n|---|---|---|---|---|")
                hit = []
                for s, x in rungs:
                    v = {n: G(n, s, x, o) for n in X.DEPTHS}
                    extra = 2 * G(X.DEPTHS[0], s, x, "Ep")[1] if (s, x) in ep else 0.0
                    pairs = [(abs(v[p][0] - v[q][0]), v[p][1] + v[q][1] + extra, p, q) for p, q in itertools.combinations(X.DEPTHS, 2)]
                    beyond = [(p, q) for d, e, p, q in pairs if d > e]
                    d, e, p, q = max(pairs)
                    if beyond:
                        hit.append((s, x))
                    say(f"| {s} {x:g} | {d:.2e} ({p:g}, {q:g}) | {e:.2e} | {d / abs(G(1.5, s, x, 'R')[0]):.1e} | {len(beyond)} |")
                say(f"\nRungs with an effect: {len(hit)} of {len(rungs)} {hit}")
                J[f"{row}|{b:g}|{o}|rungs_with_effect"] = hit
            say("\n| N_G | median \\|A_G\\|/S_N | largest (rung) | median \\|D\\|/S_N | largest (rung) | rungs with \\|A_G\\| within its error | G bounds D at | A_G above T's largest term at |\n|---|---|---|---|---|---|---|---|")
            stats = {k: ({}, {}, {}) for k in ("median", "largest")}
            for n in X.DEPTHS:
                a, lo, hi, D, within, bound, above = {}, [], [], {}, 0, [], []
                for r in rungs:
                    (ne, ee), (ng, eg), (nr, er) = G(n, *r, "Ep"), G(n, *r, "Ep+G"), G(n, *r, "R")
                    S, A, e = abs(nr), abs(ng - ne), ee + eg
                    a[r], D[r] = A / S, abs(nr - ne) / S
                    lo.append(max(0.0, A - e) / S), hi.append((A + e) / S)
                    within += A <= e
                    t = max(abs(C.fixed(row, b, *r, o)[0] - ne) for o in W.T_TERMS)
                    if A > t:
                        above.append(r)
                for k, f in (("median", st.median), ("largest", max)):
                    stats[k][0][n], stats[k][1][n], stats[k][2][n] = f(lo), f(hi), f(a.values())
                m, q = max(a, key=a.get), max(D, key=D.get)
                say(f"| {n:g} | {st.median(a.values()):.2e} | {a[m]:.2e} ({m[0]} {m[1]:g}) | {st.median(D.values()):.2e} | {D[q]:.2e} ({q[0]} {q[1]:g}) | {within} | {len(above)} | {above if len(above) < 5 else len(above)} |")
            if row == "phase":
                eff = J[f"{row}|{b:g}|Ep+G|rungs_with_effect"]
                for k in stats:
                    J[f"C-d|{b:g}|{k}"] = "the fixture does not discriminate" if not eff else pick(*stats[k])
                    say(f"\n**C-d, {k}: {J[f'C-d|{b:g}|{k}']}** (the represented side alone, seeded exactly)")
            say("\n**Each term, N_G = 1.5** (A_i/S_N; T's terms computed once)\n\n| rung | " + " | ".join(T) + " | G | B_G | D | sum A_i - D | additive |\n" + "|---" * 10 + "|")
            for r in rungs:
                ne, nr = G(1.5, *r, "Ep")[0], G(1.5, *r, "R")[0]
                A = [C.fixed(row, b, *r, o)[0] - ne for o in W.T_TERMS] + [G(1.5, *r, "Ep+G")[0] - ne]
                D, S = nr - ne, abs(nr)
                say(f"| {r[0]} {r[1]:g} | " + " | ".join(f"{q / S:+.1e}" for q in A) + f" | {(nr - C.fixed(row, b, *r, 'R-G')[0]) / S:+.1e} | {D / S:+.1e} | {(sum(A) - D) / S:+.1e} | {'yes' if abs(sum(A) - D) <= max(map(abs, A)) else '**no**'} |")
            # the proof that what holds G exact does not depend on N_G
            pr = {o: len({h(d["total"]) for (rw, bb, nt, ng, s, x, oo), d in C.v.items() if (rw, bb, nt, s, x, oo) == (row, b, X.N_T, "together", 980.0, o)}) for o in (*W.T_TERMS, "R-G")}
            say(f"\nDistinct totals over N_G at `together` 980 of the objects that hold G exact: {pr}")
            # Q8
            say("\n**Independence** (section 3.3)\n")
            grid, NT, NG = [(s, 980.0) for s in X.D.LADDER] + [("together", 1.0e8)], (1.0, 1.5, 2.25), (0.5, 1.5, 2.5)
            H = lambda nt, ng, r, o: C.get(row, b, nt, ng, *r, o)
            for r in grid:
                w = (0.0, 0.0, None)
                for ng in NG:
                    for p, q in itertools.combinations(NT, 2):
                        d = abs((H(p, ng, r, "Ep+G")[0] - H(p, ng, r, "Ep")[0]) - (H(q, ng, r, "Ep+G")[0] - H(q, ng, r, "Ep")[0]))
                        e = sum(H(z, ng, r, o)[1] for z in (p, q) for o in ("Ep", "Ep+G"))
                        if d / e >= (w[0] / w[1] if w[1] else -1):
                            w = (d, e, (p, q, ng))
                tt = max(abs(H(nt, p, r, o)[0] - H(nt, q, r, o)[0]) for nt in NT for o in W.T_TERMS for p, q in itertools.combinations(NG, 2))
                m = (0.0, 1.0, None)
                for p, q in itertools.combinations(NT, 2):
                    for u, z in itertools.combinations(NG, 2):
                        c = [H(p, u, r, "R"), H(p, z, r, "R"), H(q, u, r, "R"), H(q, z, r, "R")]
                        d, e = abs(c[0][0] - c[1][0] - c[2][0] + c[3][0]), sum(k[1] for k in c)
                        if d / e >= m[0] / m[1]:
                            m = (d, e, (p, q, u, z))
                bad = []
                for nt in NT:
                    for ng in NG:
                        ne = H(nt, ng, r, "Ep")[0]
                        A = [H(nt, ng, r, o)[0] - ne for o in (*W.T_TERMS, "Ep+G")]
                        if abs(sum(A) - (H(nt, ng, r, "R")[0] - ne)) > max(map(abs, A)):
                            bad.append((nt, ng))
                S = abs(H(1.5, 1.5, r, "R")[0])
                say(f"- {r[0]} {r[1]:g}: A_G over N_T, worst against its error {w[0]:.1e} / {w[1]:.1e} at {w[2]} ({w[0] / S:.1e} of S_N); T's terms over N_G {tt:.1e}; N_R's cross difference {m[0]:.1e} / {m[1]:.1e} at {m[2]}; not additive at {bad or 'none'} of 9")
    # expectation 9 and the two routes to E'
    say("\n# The same integral on the two rows (expectation 9)\n\n| b | object | worst difference / sum of errors over the rungs | rung |\n|---|---|---|---|")
    for b in X.BS:
        for o in ("Ep", *W.T_TERMS, "R-G"):
            q = {}
            for r in rungs:
                p, m = [C.get(w, b, X.N_T, 1.5, *r, "Ep") if o == "Ep" else C.fixed(w, b, *r, o) for w in ("phase", "mixed")]
                q[r] = abs(p[0] - m[0]) / (p[1] + m[1])
            w = max(q, key=q.get)
            say(f"| {b:g} | {o} | {q[w]:.2e} | {w[0]} {w[1]:g} |")
    say("\n# Small x_resp (section 3.2): the only end-to-end evidence on the numerical side\n\n| b | shape | x_resp | N_r | radians in the deepest interval | the numerical row's own worst error | (numerical - E')/S_N | its error | phase rows: (N_G) - E', /S_N |\n|---|---|---|---|---|---|---|---|---|")
    for b in X.BS:
        for s in X.SMALL_SHAPES:
            for x in X.SMALL_X:
                (e, ee), (r, er) = C.get("numeric", b, X.N_T, 0.0, s, x, "Ep"), C.get("numeric", b, X.N_T, 0.0, s, x, "R")
                f = C.v["numeric", b, X.N_T, 0.0, s, x, "R"]["numeric_row"]
                ph = [(n, C.get("phase", b, X.N_T, n, s, x, "R")[0]) for n in X.DEPTHS if ("phase", b, X.N_T, n, s, x, "R") in C.v]
                say(f"| {b:g} | {s} | {x:g} | {f['N_r']:.2f} | {f['radians_deepest']:.2f} | {f['worst_error']:.1e} | {(r - e) / abs(r):+.2e} | {(ee + er) / abs(r):.1e} | " + (", ".join(f"{n:g}: {(v - e) / abs(v):+.1e}" for n, v in ph) or "none possible") + " |")
    low = {}
    for k, d in C.v.items():
        for nu, q in d["exact_bessel_reads"].items():
            c = low.setdefault((k[0], nu), [9e9, 0])
            c[0], c[1] = min(c[0], q["smallest_x"]), c[1] + q["corrected"]
    say("\n# Reads of the exact Bessel phase, over every cell: smallest x (reads corrected)\n\n" + "; ".join(f"{a} nu {n}: {v[0]:.4g} ({v[1]})" for (a, n), v in sorted(low.items())))
    ctl = [(u["b"], u["shape"], u["x_resp"], u["object"]) for u in C.v.values() if u["row"] == "mixed" and u["N_T"] == 1.5 and u["N_G"] == 3.5]
    old = {(c["data"]["b"], c["data"]["shape"], c["data"]["x_resp"], c["data"]["object"]): c["data"] for c in load(W.P28A, "").values() if c["data"].get("N") == 1.5}
    same = sum(all(h(C.v["mixed", b, 1.5, 3.5, s, x, o][k]) == h(old[b, s, x, o][k]) for k in ("total", "total_abserr", "numeric_quad", "WKB_Levin")) for b, s, x, o in ctl if (b, s, x, o) in old)
    say(f"\n# The control at (1.5, 3.5), as built: {same} of {sum(k in old for k in ctl)} cells equal 28a's checkpoint by float.hex")
    (X.HERE.parent / "out/partC.md").write_text("\n".join(L) + "\n")
    (X.HERE.parent / "out/partC.json").write_text(json.dumps(J, indent=1, default=str))
    print("\n".join(L))


if __name__ == "__main__":
    main()
