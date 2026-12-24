"""
handover prompt 29, section 3.5: rebuild one of R's four G+-q+-r calls on the whole-phase row at (b, N_G), N_T = 1.5, for tools/filon_reference; and check that the captured
calls are those the cell makes. The successor of prompt 28a's `build_d28a.py` (a record): its labels, edges, samples and comparison are used unchanged; the cell is `g29_fix_cell.py`'s.
    python -B g29_refs_build.py B N_G SHAPE X --out PATH        the capture check (28a's `verify`)
"""

import argparse
import contextlib
import io
import json
import sys
import time
import warnings

import g29_fix_cell  # noqa: F401  (stand-in 6 and the watch)
import g29_fix as X
import build_d28a as B28A

F, C = X.F, X.C
LABELS, edges_of = B28A.LABELS, B28A.edges_of
POINTS = tuple((b, n, s) for s in ("together", "q-smooth") for b in X.BS for n in (-0.5, 1.5))
ORDER = (("qawo", 1), ("fcc", 1), ("qawo", 2), ("fcc", 2))
FILES = ("g29_refs_build.py", "g29_refs_driver.py", "g29_fix.py", "g29_fix_rows.py", "g29_fix_turns.py", "g29_fix_cell.py")
_cache = {}


def hashes():
    from tools import filon_reference as FR

    return {**{n: C.sha256_of(X.HERE / n) for n in FILES}, "build_d28a.py": C.sha256_of(B28A.__file__), "filon_reference.py": C.sha256_of(FR.__file__)}


def call(b, ng, shape, x, label):
    key = (float(b), float(ng), shape, float(x))
    if key not in _cache:
        warnings.simplefilter("ignore")
        caps, log = {}, []
        with contextlib.redirect_stdout(io.StringIO()), B28A._capturing(caps, cut=True), X.g_setting(key[1], "phase"), F.setting(0, log):
            F.D.run_cell(key[0], X.N_T, shape, key[3], "R", instrument=False)
        if set(caps) != set(LABELS) or F.sectors_of(log)["failing_sector"] or F.SENTINEL_READS:
            raise RuntimeError(f"g29_refs_build: captured {sorted(caps)}; solves {log}; sentinels {F.SENTINEL_READS}")
        _cache[key] = caps
    return _cache[key][label]


def verify(b, ng, shape, x):
    """The full cell with its calls sampled as it makes them, against the cut cell's calls. The cell itself is compared with the run's when the references are scored."""
    full, t0 = {}, time.time()
    with contextlib.redirect_stdout(io.StringIO()), B28A._capturing(full, cut=False, sample=B28A.sample):
        rec = X.run(b, X.N_T, ng, shape, x, "R", "phase")
    calls = {}
    for g in LABELS:
        c = call(b, ng, shape, x, g)
        got, want = B28A.sample(c), full[g]["sampled"]
        edges, src = edges_of(c)
        calls[g] = dict(same=got == want, points=got["points"], n_edges=len(edges), edges=src, functions=sorted(want["values"]))
    return dict(b=b, N_G=ng, shape=shape, x=x, ok=set(full) == set(LABELS) and all(c["same"] and c["functions"] for c in calls.values()), calls=calls,
                total=float(rec["total"]).hex(), groups=[[g[k] for k in B28A.GROUP_KEYS] for g in rec["groups"]], wall=time.time() - t0, hashes=hashes())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("b", type=float)
    ap.add_argument("ng", type=float)
    ap.add_argument("shape")
    ap.add_argument("x", type=float)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = verify(a.b, a.ng, a.shape, a.x)
    C.write_json(a.out, out)
    print("HOLDS" if out["ok"] else "FAILS", a.b, a.ng, a.shape, a.x, {k: (v["same"], v["points"], v["n_edges"]) for k, v in out["calls"].items()}, f"{out['wall']:.0f} s")
    sys.exit(0 if out["ok"] else 1)
