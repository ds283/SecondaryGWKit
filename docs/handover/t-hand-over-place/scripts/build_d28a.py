"""
handover prompt 28a §2.7: rebuild one of R's four `G±q±r` group calls at (b, N), for
tools/filon_reference, and check that the captured calls are the ones Part B's cells made.
The successor of prompt 28's `docs/handover/t-stop-depth/scripts/build_d28.py` (a record, imported
for its labels and its edges, not edited). Changed only in the cell it builds: Part B's R, by
`d28a_fixture_cell.py` with every stand-in Part B's cells had (TOP_EFOLDS = TOP, T's and G's exit
objects, the solves' recorder, the E bypass).

``call(b, N, x, label)`` runs the cell with every `G±q±r` call cut to ``depth_max = 1``, captures
each such call's arguments and returns the one named. A spawned Filon worker rebuilds its call
this way (``call_source = ("build_d28a", "call", (b, N, x, label))``).

``verify(b, N, x, expected)`` runs the same cell in full, exactly as the cell script does
(`d28a_fixture_cell.run`), capturing the calls without changing them, and requires:
(1) its total, errors, halves and every group's raw value equal Part B's record bit for bit;
(2) each call cut to depth 1 has the full cell's span, knots, integrand and phase bit for bit, the
last two at the knots, their midpoints and 257 points of the span, where the full cell's are read
inside its call and the cut one's afterwards, as the Filon reader reads them.

    python -B build_d28a.py B N X --expected RECORD.json --out PATH.json

No Ray, no datastore, no lock.
"""

import argparse
import contextlib
import importlib
import io
import json
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import d28a_fixture_cell as F  # noqa: E402  (puts the repository and prompt 28's scripts on sys.path)
import d28a_common as C  # noqa: E402
import build_d28 as B28  # noqa: E402  (prompt 28's, a record)

BUILD_D28_SHA256 = "216fcb5c92f51470756702646f6683d11b895bb2c5a1e01e3bfe0345bb1439e7"
if C.sha256_of(B28.__file__) != BUILD_D28_SHA256:
    raise RuntimeError("build_d28a: prompt 28's build_d28.py has changed")

LABELS = B28.LABELS
SHAPE = B28.SHAPE
edges_of = B28.edges_of
#: Part B's domain top at every (b, N) (state/top_b*_N*_bypass.json)
TOP = 0
CELL_KEYS = (
    "total",
    "total_abserr",
    "numeric_quad",
    "WKB_Levin",
    "analytic_rad",
    "declared",
    "Levin_regions",
)
GROUP_KEYS = (
    "label",
    "regime",
    "z_max",
    "z_min",
    "raw_value",
    "raw_abserr",
    "value",
    "num_regions",
    "max_depth",
    "converged",
)

_cache = {}


def hashes():
    from tools import filon_reference as FR

    return {
        "build_d28a_sha256": C.sha256_of(__file__),
        "build_d28_sha256": BUILD_D28_SHA256,
        "d28a_fixture_cell_sha256": F.SCRIPT_SHA256,
        "d28a_cells_sha256": F.D28A_CELLS_SHA256,
        "d28a_common_sha256": C.sha256_of(C.__file__),
        "d28_sha256": F.A.D28_HASHES,
        "r25_cells_sha256": F.D.R25.SCRIPT_SHA256,
        "filon_reference_sha256": C.sha256_of(FR.__file__),
    }


@contextlib.contextmanager
def _capturing(caps, cut, sample=None):
    Q = importlib.import_module("ComputeTargets.QuadSourceIntegral")
    real = Q.adaptive_levin_sincos

    def wrap(x_span, f, theta=None, **kw):
        g = kw.get("notify_label", "").rsplit("group ", 1)[-1]
        if g in LABELS:
            if g in caps:
                raise RuntimeError(f"build_d28a: {g} was called twice in one cell")
            caps[g] = {"x_span": x_span, "f": f, "theta": theta, "kw": dict(kw)}
            if sample is not None:
                caps[g]["sampled"] = sample(caps[g])
            if cut:
                kw = dict(kw, depth_max=1)
        return real(x_span, f, theta=theta, **kw)

    Q.adaptive_levin_sincos = wrap
    try:
        yield
    finally:
        Q.adaptive_levin_sincos = real


def call(b, N, x, label):
    key = (float(b), float(N), str(x), label)
    if key not in _cache:
        warnings.simplefilter("ignore")
        caps, log = {}, []
        with contextlib.redirect_stdout(io.StringIO()):
            with _capturing(caps, cut=True), F.setting(TOP, log):
                F.D.run_cell(float(b), float(N), SHAPE, float(x), "R", instrument=False)
        if set(caps) != set(LABELS) or F.sectors_of(log)["failing_sector"]:
            raise RuntimeError(f"build_d28a: captured {sorted(caps)}; solves {log}")
        if F.SENTINEL_READS:
            raise RuntimeError(f"build_d28a: sentinel read {F.SENTINEL_READS}")
        for g, c in caps.items():
            _cache[(float(b), float(N), str(x), g)] = c
    return _cache[key]


def sample(c):
    """The span, the knots, and the integrand and phase as hex on a fixed set of points."""
    lo, hi = sorted(float(v) for v in c["x_span"])
    knots = c["kw"].get("knots")
    inner = (
        sorted(float(v) for v in knots if lo < float(v) < hi)
        if knots is not None
        else []
    )
    pts = [lo] + inner + [hi]
    xs = sorted(
        set(pts)
        | {0.5 * (p + q) for p, q in zip(pts, pts[1:])}
        | {min(hi, lo + (hi - lo) * i / 256) for i in range(257)}
    )
    funcs = {"f_sin": c["f"][0], "f_cos": c["f"][1]}
    funcs.update({k: v for k, v in c["theta"].items() if callable(v)})
    return {
        "x_span": [float(v).hex() for v in c["x_span"]],
        "knots": [v.hex() for v in inner],
        "points": len(xs),
        "values": {k: [float(fn(x)).hex() for x in xs] for k, fn in funcs.items()},
    }


def verify(b, N, x, expected):
    t0 = time.time()
    full, log = {}, []
    warnings.simplefilter("ignore")
    with contextlib.redirect_stdout(io.StringIO()):
        with _capturing(full, cut=False, sample=sample):
            rec = F.run(float(b), float(N), SHAPE, float(x), "R", TOP, log)
    t1 = time.time()
    cell_same = {k: rec[k] == expected[k] for k in CELL_KEYS}
    groups_same = [[g[k] for k in GROUP_KEYS] for g in rec["groups"]] == [
        [g[k] for k in GROUP_KEYS] for g in expected["groups"]
    ]
    calls = {}
    for label in LABELS:
        c = call(b, N, x, label)
        got, want = sample(c), full[label]["sampled"]
        edges, edge_rec = edges_of(c)
        calls[label] = {
            "x_span": got["x_span"] == want["x_span"],
            "knots": got["knots"] == want["knots"],
            "functions": {
                k: got["values"].get(k) == want["values"][k] for k in want["values"]
            },
            "points": got["points"],
            "n_edges": len(edges),
            "edges": edge_rec,
        }
    ok = (
        all(cell_same.values())
        and groups_same
        and set(full) == set(LABELS)
        and all(
            v["x_span"]
            and v["knots"]
            and v["functions"]
            and all(v["functions"].values())
            for v in calls.values()
        )
        and not F.SENTINEL_READS
    )
    return {
        "b": float(b),
        "N": float(N),
        "x": str(x),
        "ok": ok,
        "cell_same": cell_same,
        "groups_same": groups_same,
        "n_groups": len(rec["groups"]),
        "total": rec["total"].hex(),
        "total_expected": expected["total"].hex(),
        "calls": calls,
        "full_wall": t1 - t0,
        "wall": time.time() - t0,
        **F.sectors_of(log),
        **F.bypass_record(),
        "top_efolds": TOP,
        **hashes(),
        **C.git_state(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("b", type=float)
    ap.add_argument("N", type=float)
    ap.add_argument("x")
    ap.add_argument("--expected", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    expected = json.loads(Path(args.expected).read_text())
    for k, v in (
        ("b", args.b),
        ("N", args.N),
        ("x_resp", float(args.x)),
        ("object", "R"),
    ):
        if expected[k] != v:
            raise SystemExit(
                f"build_d28a: --expected has {k} = {expected[k]!r}, not {v!r}"
            )
    out = verify(args.b, args.N, args.x, expected)
    out["expected"] = str(Path(args.expected).resolve())
    out["expected_sha256"] = C.sha256_of(args.expected)
    C.write_json(args.out, out)
    print(
        f"b={args.b:g} N={args.N:g} x={args.x}: {'HOLDS' if out['ok'] else 'FAILS'} "
        f"cell {out['cell_same']} groups {out['groups_same']} calls "
        f"{ {k: (v['x_span'], v['knots'], v['functions'], v['points'], v['n_edges']) for k, v in out['calls'].items()} } "
        f"({out['full_wall']:.0f} s full, {out['wall']:.0f} s)"
    )
    sys.exit(0 if out["ok"] else 1)


if __name__ == "__main__":
    main()
