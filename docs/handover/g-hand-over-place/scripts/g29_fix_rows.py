"""
handover prompt 29, Part C after the ruling on log deviation 14: the plan of `g-fixture`, and its cell script. `g29_fix.py` is imported and not
edited, so the checks made with it on the as-built rows stand. Added here:

* the `phase` row (the fixture's own `G_type="WKB"`: G's whole row on the phase, seeded above N_G) on the ladder, for sections 3.1 and 3.3;
* T's four terms and R-G on that row, once a rung, with the same proof at `together` 980 that they do not depend on N_G;
* R-G on the as-built row at the 12 rungs a b at which 28a's checkpoint has none (section 3.1: "compute the rest once"; missing from g29_fix.plan()).

    python -B g29_fix_rows.py --cell B N_T N_G SHAPE X_RESP OBJECT --out PATH.json --row mixed|numeric|phase [--offlist]
"""

import json

import g29_fix as X

D, BS, DEPTHS, N_T = X.D, X.BS, X.DEPTHS, X.N_T
ONCE = 1.5  # the N_G at which an object that holds G exact is computed once
T_TERMS = ("Ep+f", "Ep+Tnum", "Ep+Tphase", "Ep+Tamp")
P28A = X.REPO / "docs/handover/t-hand-over-place/out/run-fixture/checkpoint.jsonl"
_on_list = X.on_list


def on_list(shape, x, row):
    return _on_list(shape, x, row) or (row == "phase" and x in D.LADDER.get(shape, ()))


X.on_list = on_list


def plan():
    rungs = [(s, x) for s, xs in D.LADDER.items() for x in xs]
    out = list(X.plan())
    have = set()
    for line in P28A.read_text().splitlines():
        r = json.loads(line)["data"]
        if r.get("N") == N_T and r["status"] == "ok":
            have.add((r["b"], r["object"], r["shape"], r["x_resp"]))
    seen = {c[1:] for c in out}

    def add(part, *c):
        if c not in seen:
            seen.add(c)
            out.append((part, *c))

    for b in BS:
        for s, x in rungs:
            for o in (*T_TERMS, "R-G"):
                if (b, o, s, x) not in have:
                    add("3.1-rest", b, N_T, ONCE, s, x, o, "mixed")
    for b in BS:
        for n in DEPTHS:
            for s, x in rungs:
                for o in ("Ep", "R", "Ep+G"):
                    add("3.1p", b, N_T, n, s, x, o, "phase")
        for s, x in rungs:
            for o in (*T_TERMS, "R-G"):
                add("3.1p-T", b, N_T, ONCE, s, x, o, "phase")
        for n in (DEPTHS[0], DEPTHS[-1]):
            for o in (*T_TERMS, "R-G"):
                add("3.1p-proof", b, N_T, n, "together", 980.0, o, "phase")
    for b in BS:
        for nt in (1.0, 1.5, 2.25):
            for n in (0.5, 1.5, 2.5):
                for s, x in [(s, 980.0) for s in D.LADDER] + [("together", 1.0e8)]:
                    for o in D.CORE_OBJECTS:
                        add("3.3p", b, nt, n, s, x, o, "phase")
    return out


if __name__ == "__main__":
    X.main()
