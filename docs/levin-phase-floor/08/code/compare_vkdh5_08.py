"""
levin-phase-floor prompt 08, Part B: the commit's AdaptiveLevin/levin_quadrature.py against Part A''s variant VKDH5
(docs/levin-phase-floor/08/measurement-add/scripts/variants_add/levin_quadrature_VKDH5.py, SHA-256 77b9b113..., checked)
and against the parent (the dispatch commit d4056584, 07d's code, read with `git show`), on driver calls run through
adaptive_levin_sincos in this process.

For each call: every result key but "elapsed" and the counts, and every returned region's fields (REGION_FIELDS), in
repr (float.hex for floats), the commit against VKDH5, with the counts by prompt 08 section 1.4's mapping
(num_knot_checks against num_08_checks and num_08_redeclared, num_knot_values against num_08_value_changed,
num_knot_solves against num_08_extra_solves, knots_supplied against not num_08_no_knots, num_08_refusals 0); and the
commit against the parent where the fix does not act (num_knot_checks 0), the counts aside.

The calls: section 3's (a)-(c) integrand (AdaptiveLevin/tests/test_levin_knots.py: piecewise linear amplitude with 40
knots, V = 90 pi) with no knots, an empty list, all 40, every other one, the first 20, and at depth_max 0 with 1, 4,
5 and 40 knots; 07c's (f1) (theta = 1e3 x, f = (e^{-x}, cos 30x)) with no knots, an empty list, knots outside the
span and 25 interior knots (a smooth integrand, where the knots are declared but no amplitude changes there); 07d's
(e) window integrand (theta = 1e3 (x - 1/2)^2) with knots inside the window only and 60 knots across [0, 1]. And,
apart, (a)'s integrand on the reversed span (1, 0) with 5 and 40 knots, where the commit negates K (the log's
deviation on orientation) and the variant does not: those are expected to differ from VKDH5, and are reported, not
scored.

Run from the repository root:  ./venv/bin/python docs/levin-phase-floor/08/code/compare_vkdh5_08.py
Writes out/compare_vkdh5_08.txt and out/compare_vkdh5_08.json. No Ray and no datastore.
"""

import hashlib
import json
import subprocess
import sys
import types
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

import AdaptiveLevin.levin_quadrature as lq  # noqa: E402
from AdaptiveLevin.tests.test_levin_knots import (  # noqa: E402
    F_A,
    KNOTS,
    THETA_A,
    load_parent_08,
)

OUT = Path(__file__).resolve().parent / "out"
VARIANT = (
    REPO
    / "docs/levin-phase-floor/08/measurement-add/scripts/variants_add/levin_quadrature_VKDH5.py"
)
VARIANT_SHA256 = "77b9b11347626eefb6f5639d27e7fd55d5809ca86bbdd512221a8e5026d667a6"
COUNT_KEYS = {
    "num_knot_checks",
    "num_knot_values",
    "num_knot_solves",
    "knots_supplied",
}
REGION_FIELDS = (
    "start",
    "end",
    "depth",
    "type",
    "abserr",
    "relerr",
    "phase_err",
    "phase_limited",
    "value",
    "value_kind",
    "value_own",
    "trusted",
    "delta1",
    "delta2",
    "convergence_ratio",
    "declared_resolution",
    "total_err",
    "budget_err",
    "own_err",
    "node_error_signed",
    "phase_err_less_node",
    "phase_err_roundoff",
    "phase_err_declared",
    "abserr_truncation",
    "resasc",
    "window",
    "guarded",
    "guard_at_depth_max",
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canon(x):
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x).hex()
    if isinstance(x, np.ndarray):
        return [canon(v) for v in x.tolist()]
    if isinstance(x, (list, tuple)):
        return [canon(v) for v in x]
    if isinstance(x, dict):
        return {
            str(k): canon(v) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))
        }
    if x is None or isinstance(x, str):
        return x
    return repr(x)


def load_variant():
    if sha256(VARIANT) != VARIANT_SHA256:
        raise SystemExit("VKDH5's module has another SHA-256")
    module = types.ModuleType("levin_quadrature_VKDH5_08")
    module.__file__ = str(VARIANT)
    sys.modules[module.__name__] = module
    exec(compile(VARIANT.read_text(), str(VARIANT), "exec"), module.__dict__)
    if module._VARIANT_08 != "VKDH5":
        raise SystemExit("the variant's constant is not VKDH5")
    return module


def record(data, drop):
    keys = {
        k: canon(v)
        for k, v in data.items()
        if k not in drop and k not in ("elapsed", "regions")
    }
    regions = [
        [canon(getattr(r, name)) for name in REGION_FIELDS] for r in data["regions"]
    ]
    return keys, regions


def mapped_counts(var):
    return {
        "num_knot_checks": var["num_08_checks"],
        "num_knot_values": var["num_08_value_changed"],
        "num_knot_solves": var["num_08_extra_solves"],
        "knots_supplied": not var["num_08_no_knots"],
        "redeclared_equals_checks": var["num_08_redeclared"] == var["num_08_checks"],
        "refusals": var["num_08_refusals"],
    }


def calls():
    f_f1 = [lambda x: np.exp(-x), lambda x: np.cos(30.0 * x)]
    th_f1 = {"theta": lambda x: 1.0e3 * x, "theta_deriv": lambda x: 1.0e3 + 0.0 * x}
    f_e = [lambda x: np.exp(-x), lambda x: np.cos(x)]
    th_e = {
        "theta": lambda x: 1.0e3 * (x - 0.5) ** 2,
        "theta_deriv": lambda x: 2.0e3 * (x - 0.5),
    }
    a = dict(atol=1e-15, rtol=1e-6, chebyshev_order=24)
    knots = [float(k) for k in KNOTS]
    out = [
        ("(a) knots None", (0.0, 1.0), F_A, THETA_A, dict(a, knots=None)),
        ("(a) knots []", (0.0, 1.0), F_A, THETA_A, dict(a, knots=[])),
        ("(a) 40 knots", (0.0, 1.0), F_A, THETA_A, dict(a, knots=knots)),
        ("(a) every other knot", (0.0, 1.0), F_A, THETA_A, dict(a, knots=knots[::2])),
        ("(a) first 20 knots", (0.0, 1.0), F_A, THETA_A, dict(a, knots=knots[:20])),
        (
            "(a) depth 0, 40 knots",
            (0.0, 1.0),
            F_A,
            THETA_A,
            dict(a, depth_max=0, knots=knots),
        ),
    ]
    for m in (1, 4, 5):
        out.append(
            (
                f"(c) depth 0, atol 1e-6, {m} knots",
                (0.0, 1.0),
                F_A,
                THETA_A,
                dict(a, atol=1e-6, depth_max=0, knots=knots[:m]),
            )
        )
    f1 = dict(atol=1e-14, rtol=1e-7)
    out += [
        ("(f1) knots None", (0.0, 1.0), f_f1, th_f1, dict(f1, knots=None)),
        ("(f1) knots []", (0.0, 1.0), f_f1, th_f1, dict(f1, knots=[])),
        (
            "(f1) knots outside",
            (0.0, 1.0),
            f_f1,
            th_f1,
            dict(f1, knots=[-0.5, 0.0, 1.0, 1.25]),
        ),
        (
            "(f1) 25 interior knots",
            (0.0, 1.0),
            f_f1,
            th_f1,
            dict(f1, knots=list(np.linspace(0.03, 0.97, 25))),
        ),
    ]
    e = dict(atol=1e-16, rtol=1e-8, depth_max=12)
    out += [
        ("(e) knots None", (0.0, 1.0), f_e, th_e, dict(e, knots=None)),
        (
            "(e) 60 knots across",
            (0.0, 1.0),
            f_e,
            th_e,
            dict(e, knots=list(np.linspace(0.011, 0.989, 60))),
        ),
    ]
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    variant = load_variant()
    parent = load_parent_08()
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True
    ).stdout.strip()
    lines = [
        f"script sha256 {sha256(__file__)}; git HEAD {head}",
        f"commit levin_quadrature.py sha256 {sha256(lq.__file__)}; VKDH5 {sha256(VARIANT)}; parent d4056584 (git show)",
        "",
    ]
    rows = []
    n_equal_variant = n_untouched = n_untouched_equal_parent = 0
    for label, span, f, theta, kw in calls():
        new = lq.adaptive_levin_sincos(span, f, theta, **kw)
        var = variant.adaptive_levin_sincos(span, f, theta, **kw)
        kw_parent = {k: v for k, v in kw.items() if k != "knots"}
        old = parent.adaptive_levin_sincos(span, f, theta, **kw_parent)
        var_drop = {k for k in var if k.startswith("num_08_")}
        new_rec = record(new, COUNT_KEYS)
        var_rec = record(var, var_drop)
        mapped = mapped_counts(var)
        counts = {k: new[k] for k in sorted(COUNT_KEYS)}
        counts_equal = (
            all(counts[k] == mapped[k] for k in COUNT_KEYS)
            and mapped["redeclared_equals_checks"]
            and mapped["refusals"] == 0
        )
        equal_variant = new_rec == var_rec and counts_equal
        n_equal_variant += equal_variant
        untouched = new["num_knot_checks"] == 0
        equal_parent = None
        if untouched:
            n_untouched += 1
            equal_parent = new_rec == record(old, set())
            n_untouched_equal_parent += equal_parent
        rows.append(
            {
                "call": label,
                "value": float(new["value"]).hex(),
                "abserr": float(new["abserr"]).hex(),
                "converged": bool(new["converged"]),
                "num_regions": int(new["num_regions"]),
                "counts": counts,
                "equal_to_VKDH5": equal_variant,
                "counts_equal_to_VKDH5_mapped": counts_equal,
                "untouched": untouched,
                "equal_to_parent": equal_parent,
            }
        )
        lines.append(
            f"{label}: value {float(new['value']).hex()} abserr {float(new['abserr']).hex()} converged "
            f"{new['converged']} regions {new['num_regions']} counts {counts}; equal to VKDH5 (every key, every "
            f"region, counts mapped) {equal_variant}; untouched {untouched}"
            + (f", equal to the parent {equal_parent}" if untouched else "")
        )
    lines.append("")
    lines.append(
        f"equal to VKDH5: {n_equal_variant} of {len(rows)}; untouched (num_knot_checks 0): {n_untouched}, of which "
        f"equal to the parent: {n_untouched_equal_parent}"
    )
    # apart: the reversed span, where the commit negates K and the variant does not
    lines.append("")
    lines.append(
        "Apart, not scored: (a)'s integrand on the reversed span (1, 0), depth_max 0"
    )
    apart = []
    for m in (5, 40):
        kw = dict(
            atol=1e-15,
            rtol=1e-6,
            chebyshev_order=24,
            depth_max=0,
            knots=[float(k) for k in KNOTS[:m]],
        )
        new = lq.adaptive_levin_sincos((1.0, 0.0), F_A, THETA_A, **kw)
        var = variant.adaptive_levin_sincos((1.0, 0.0), F_A, THETA_A, **kw)
        fwd = lq.adaptive_levin_sincos((0.0, 1.0), F_A, THETA_A, **kw)
        rn, rv, rf = new["regions"][0], var["regions"][0], fwd["regions"][0]
        apart.append(
            {
                "knots": m,
                "commit": [
                    rn.value_kind,
                    float(rn.value).hex(),
                    float(rn.declared_resolution).hex(),
                ],
                "VKDH5": [
                    rv.value_kind,
                    float(rv.value).hex(),
                    float(rv.declared_resolution).hex(),
                ],
                "forward_commit": [
                    rf.value_kind,
                    float(rf.value).hex(),
                    float(rf.declared_resolution).hex(),
                ],
            }
        )
        lines.append(
            f"  {m} knots: commit {rn.value_kind} value {rn.value:.12g} declared {rn.declared_resolution:.4g}; "
            f"VKDH5 {rv.value_kind} value {rv.value:.12g} declared {rv.declared_resolution:.4g}; "
            f"forward (0, 1) at the commit {rf.value_kind} value {rf.value:.12g} declared {rf.declared_resolution:.4g}"
        )
    (OUT / "compare_vkdh5_08.txt").write_text("\n".join(lines) + "\n")
    (OUT / "compare_vkdh5_08.json").write_text(
        json.dumps(
            {
                "script_sha256": sha256(__file__),
                "git_head": head,
                "commit_module_sha256": sha256(lq.__file__),
                "variant_sha256": sha256(VARIANT),
                "calls": rows,
                "reversed_apart": apart,
            },
            indent=1,
        )
        + "\n"
    )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
