"""
levin-phase-floor 09 Part B, prompt section 8.2 item 5: run evaluate_QuadSource_integral on the
stand-ins of the existing QuadSourceIntegral tests (ComputeTargets/tests/test_quadsource_integral.py)
and write every output, floats by float.hex, so that a run on the tree before the change and a
run after it can be compared.

The stand-ins are the tests' own `Case` fixtures, run exactly as the tests run them:
  * "grid":  the 36 cases of TestErrorBound (exact and realistic, b in B_VALUES, every SHAPE, every
             X_RESP_VALUE) at Case.run()'s default (atol, rtol) = (1e-25, 1e-8);
  * "prod":  the same 36 at production's pair (1e-32, 1e-7);
  * "tight": the 18 exact cases at rtol = 1e-11 (TestErrorBound.test_abserr_bounds_the_quadrature_error);
  * "short": the 6 short-range cases of TestDirectQuadOracle at rtol = 1e-10;
  * "Gtype": TestPartition's G_type "numeric" and "WKB" cases;
  * "q=r":   TestPartition.test_equal_wavenumbers' case.

Wall-clock entries are not values and differ between any two runs, so they are written as the
string "<time>": every key named compute_time, analytic_compute_time, elapsed, mean_RHS_time,
max_RHS_time or min_RHS_time, at any depth.

Usage, from the repository root:

    PYTHONPATH=. ./venv/bin/python docs/levin-phase-floor/09/code/scripts/standin_hex.py OUT.json
    PYTHONPATH=. ./venv/bin/python docs/levin-phase-floor/09/code/scripts/standin_hex.py \\
        --compare BEFORE.json AFTER.json

--compare reports, per case, every path present in BEFORE whose value differs in AFTER or is
missing from it (each a failure), and every path present only in AFTER (the keys the change adds).
It exits 0 iff no path of BEFORE differs or is missing.
"""

import argparse
import hashlib
import json
import subprocess
import sys
import time
from math import sqrt
from pathlib import Path

TIMING_KEYS = {
    "compute_time",
    "analytic_compute_time",
    "elapsed",
    "mean_RHS_time",
    "max_RHS_time",
    "min_RHS_time",
}


def encode(value, key=None):
    if key in TIMING_KEYS:
        return "<time>"
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return {"float.hex": value.hex()}
    if hasattr(value, "_asdict"):
        return {"namedtuple": type(value).__name__, **encode(value._asdict())}
    if isinstance(value, dict):
        return {str(k): encode(v, k) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(v) for v in value]
    try:
        import numpy as np

        if isinstance(value, np.floating):
            return {"float.hex": float(value).hex(), "numpy": type(value).__name__}
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.bool_):
            return bool(value)
        if isinstance(value, np.ndarray):
            return [encode(v) for v in value.tolist()]
    except ImportError:
        pass
    raise TypeError(f"cannot encode {type(value)!r} at key {key!r}")


def cases():
    from ComputeTargets.tests.test_quadsource_integral import (
        B_VALUES,
        SHAPES,
        X_RESP_VALUES,
        Case,
        Shape,
        z_at_tau,
    )

    for exact in (True, False):
        for b in B_VALUES:
            for shape in SHAPES:
                for x_resp in X_RESP_VALUES:
                    case = Case(b, shape, x_resp, exact=exact)
                    yield f"grid|{case.label()}", case, {}
                    yield f"prod|{case.label()}", case, {"atol": 1e-32, "rtol": 1e-7}
    for b in B_VALUES:
        for shape in SHAPES:
            for x_resp in X_RESP_VALUES:
                case = Case(b, shape, x_resp, exact=True)
                yield f"tight|{case.label()}", case, {"rtol": 1e-11}
    for b in B_VALUES:
        for shape in SHAPES:
            case = Case(b, shape, 60.0, exact=True)
            cs = sqrt(case.w)
            z_top = z_at_tau(case.model, 4.0 / (shape.r * cs))
            case = Case(b, shape, 60.0, exact=True, z_source_max=z_top)
            yield f"short|{case.label()}", case, {"rtol": 1e-10}
    for G_type in ("numeric", "WKB"):
        case = Case(0.0, SHAPES[1], 100.0, exact=True, G_type=G_type)
        yield f"Gtype-{G_type}|{case.label()}", case, {}
    shape = Shape("q=r", k=1.1e4, q=1.0e4, r=1.0e4, G_cross_x=33.0)
    case = Case(0.0, shape, 100.0, exact=True)
    yield f"q=r|{case.label()}", case, {}


def run(out_path: Path) -> int:
    own = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    blobs = {
        path: subprocess.run(
            ["git", "hash-object", path], capture_output=True, text=True, check=True
        ).stdout.strip()
        for path in (
            "ComputeTargets/QuadSourceIntegral.py",
            "Quadrature/simple_quadrature.py",
        )
    }
    results = {}
    start = time.time()
    for name, case, kwargs in cases():
        if name in results:
            raise RuntimeError(f"duplicate case name {name}")
        t0 = time.time()
        results[name] = encode(case.run(**kwargs))
        print(f"{name}: {time.time() - t0:.1f} s", flush=True)
    doc = {
        "header": {
            "script": "docs/levin-phase-floor/09/code/scripts/standin_hex.py",
            "script sha256": own,
            "HEAD": head,
            "tracked files modified at run": dirty,
            "working-tree blobs": blobs,
            "python": sys.version.split()[0],
            "cases": len(results),
            "wall time s": round(time.time() - start, 1),
        },
        "results": results,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    print(f"{len(results)} cases written to {out_path}")
    return 0


def flatten(value, prefix=""):
    if isinstance(value, dict):
        items = {}
        for k, v in value.items():
            items.update(flatten(v, f"{prefix}/{k}"))
        if not value:
            items[prefix] = "{}"
        return items
    if isinstance(value, list):
        items = {}
        for i, v in enumerate(value):
            items.update(flatten(v, f"{prefix}[{i}]"))
        if not value:
            items[prefix] = "[]"
        return items
    return {prefix: json.dumps(value)}


def compare(before_path: Path, after_path: Path) -> int:
    before = json.loads(before_path.read_text())
    after = json.loads(after_path.read_text())
    lines = [
        "# levin-phase-floor 09 Part B: stand-in outputs before and after, by float.hex",
        "",
        f"script sha256: {hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}",
        f"before: {before_path} (sha256 {hashlib.sha256(before_path.read_bytes()).hexdigest()})",
        f"  header: {json.dumps(before['header'], sort_keys=True)}",
        f"after:  {after_path} (sha256 {hashlib.sha256(after_path.read_bytes()).hexdigest()})",
        f"  header: {json.dumps(after['header'], sort_keys=True)}",
        "",
    ]
    failures = 0
    compared = 0
    added_paths = {}
    if set(before["results"]) != set(after["results"]):
        lines.append(
            f"CASE SETS DIFFER: only before {sorted(set(before['results']) - set(after['results']))}, "
            f"only after {sorted(set(after['results']) - set(before['results']))}"
        )
        failures += 1
    for name in sorted(before["results"]):
        if name not in after["results"]:
            continue
        b = flatten(before["results"][name])
        a = flatten(after["results"][name])
        for path, value in b.items():
            compared += 1
            if path not in a:
                lines.append(f"MISSING {name} {path}")
                failures += 1
            elif a[path] != value:
                lines.append(f"DIFFERS {name} {path}: {value} -> {a[path]}")
                failures += 1
        for path in sorted(set(a) - set(b)):
            generic = path
            added_paths.setdefault(generic, []).append((name, a[path]))
    lines += [
        f"cases: {len(before['results'])}",
        f"paths of BEFORE compared: {compared}",
        f"paths of BEFORE that differ or are missing in AFTER: {failures}",
        "",
        f"paths present only in AFTER: {len(added_paths)} distinct, "
        f"{sum(len(v) for v in added_paths.values())} in all",
    ]
    for path in sorted(added_paths):
        values = sorted({v for _, v in added_paths[path]})
        shown = values if len(values) <= 4 else values[:4] + ["..."]
        lines.append(f"  {path}: in {len(added_paths[path])} cases, values {shown}")
    lines += ["", f"OVERALL: {'EQUAL' if failures == 0 else 'NOT EQUAL'}", ""]
    print("\n".join(lines))
    return 0 if failures == 0 else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", nargs="?")
    parser.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"))
    args = parser.parse_args()
    if args.compare:
        return compare(Path(args.compare[0]), Path(args.compare[1]))
    if not args.out:
        parser.error("OUT is required unless --compare is given")
    return run(Path(args.out))


if __name__ == "__main__":
    sys.exit(main())
