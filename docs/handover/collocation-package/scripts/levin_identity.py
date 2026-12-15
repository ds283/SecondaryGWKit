"""
`handover` prompt 20, §2.1: AdaptiveLevin's identity record.

Calls ``adaptive_levin_sincos`` on a fixed list of problems, taken from ``AdaptiveLevin/tests``'
own fixtures (each names the test it comes from), and writes every returned float as
``float.hex``, with the partition (every returned region's attributes) and the counters, to the
JSON file named on the command line.

Run once before the Chebyshev primitives move to ``Collocation/`` (``out/levin_before.json``) and
once after (``out/levin_after.json``), each in a fresh process so that no cache carries over. The
two files must be equal byte for byte:

    PYTHONPATH=. ./venv/bin/python docs/handover/collocation-package/scripts/levin_identity.py \\
        docs/handover/collocation-package/out/levin_before.json

What the record leaves out, because it is not a result of the arithmetic:
- ``elapsed``, the call's wall-clock time;
- the SHA-256 of ``levin_quadrature.py``, which the move changes by construction.

Which of §2.1's paths each problem reaches is read from the counters the call returns, never
asserted:
- **plain**: no stationary point located, no knots supplied, no Clenshaw-Curtis solve;
- **knots**: ``num_knot_checks`` > 0;
- **stationary**: ``stationary_points`` non-empty;
- **cc**: ``num_cc_solves`` > 0;
- **double-double**: ``node_error_abs_sum`` > 0. Every Clenshaw-Curtis solve forms its node term
  from ``_chebyshev_node_displacements()``, which takes the 160-bit node corrections from
  ``_chebyshev_base_corrections()``; the node errors E it returns are that term, so a nonzero sum
  is the double-double path's own output. ``_chebyshev_base_corrections.cache_info()`` is recorded
  beside it, as a second reading.

No Ray, no store, no lock.
"""

import hashlib
import json
import math
import platform
import subprocess
import sys
from pathlib import Path

import mpmath
import numpy as np
import scipy

from AdaptiveLevin import levin_quadrature as lq
from AdaptiveLevin.levin_quadrature import adaptive_levin_sincos

SCRIPT = Path(__file__).resolve()
REPO = SCRIPT.parents[4]

# ---------------------------------------------------------------------------------------------
# the problems
# ---------------------------------------------------------------------------------------------

# test_levin_knots.py: the piecewise-linear amplitude through 40 random knots, theta = 90 pi x.
K_N_ORDER = 24
K_RTOL = 1.0e-6
K_ATOL = 1.0e-15
K_OMEGA = 90.0 * math.pi
_K_RNG = np.random.default_rng(5008)
K_KNOTS = np.sort(_K_RNG.uniform(0.0, 1.0, 40))
_K_XS = np.concatenate([[0.0], K_KNOTS, [1.0]])
_K_YS = 1.0 + 0.5 * _K_XS + 1.0e-6 * _K_RNG.uniform(-1.0, 1.0, len(_K_XS))


def k_amplitude(x):
    x = float(x)
    i = int(np.searchsorted(_K_XS, x, side="right")) - 1
    i = min(max(i, 0), len(_K_XS) - 2)
    t = (x - _K_XS[i]) / (_K_XS[i + 1] - _K_XS[i])
    return _K_YS[i] * (1.0 - t) + _K_YS[i + 1] * t


K_F = [k_amplitude, lambda x: 0.0]
K_THETA = {"theta": lambda x: K_OMEGA * x, "theta_deriv": lambda x: K_OMEGA + 0.0 * x}

# test_levin_stationary.py: P1 and P5, theta = A e^x - a x on [0, 16].
P_L, P_A, P_G, P_H = 16.0, 169.0, 0.33, 0.78
P1_XS = 9.381966011250105
P5_XS = 10.0918
P_ATOL = 1e-20
P_RTOL = 1e-7


def p_problem(x_s):
    a = P_A * math.exp(x_s)
    theta = {
        "theta": lambda x: P_A * np.exp(x) - a * x,
        "theta_deriv": lambda x: P_A * np.exp(x) - a,
    }
    f = [lambda x: np.exp(P_G * (x - x_s)), lambda x: np.cos(P_H * x)]
    return f, theta


# test_levin_stationary.py: tests 2, 3 and 10.
F_23 = [lambda x: np.exp(-x), lambda x: np.cos(3.0 * x)]
X0 = 0.3819660112501051
XS_A = 0.7236067977499790
T2_B, T2_A = 1.0e4, -0.25
T2_REF = float.fromhex("0x1.43aaf33358c16p-5")
T3_CASES = (
    (1.0e4, 21.544346900318835, float.fromhex("0x1.e514bad60edf4p-7")),
    (1.0e8, 464.1588833612779, float.fromhex("0x1.8a29b9f63becdp-11")),
)
T10_C = 1.0e6


def cubic_theta(a, b):
    return {
        "theta": lambda x: a * (x - X0) + b / 3.0 * (x - X0) ** 3,
        "theta_deriv": lambda x: a + b * (x - X0) ** 2,
    }


def quadratic_theta(c, x_s):
    return {
        "theta": lambda x: 0.5 * c * (x - x_s) ** 2,
        "theta_deriv": lambda x: c * (x - x_s),
    }


# test_levin_cc_estimate.py: F_C, linear phases either side of the gate; (a)'s theta = 3x; (d); (e).
F_C = [lambda x: np.exp(-x), lambda x: np.cos(x)]


def linear_theta(a):
    return {"theta": lambda x: a * x, "theta_deriv": lambda x: a + 0.0 * x}


F_D = [lambda x: np.exp(-x), lambda x: np.cos(30.0 * x)]
THETA_D = {"theta": lambda x: 1.0e3 * x, "theta_deriv": lambda x: 1.0e3 + 0.0 * x}
A_E = 1.0e3
THETA_E = {
    "theta": lambda x: A_E * (x - 0.5) ** 2,
    "theta_deriv": lambda x: 2.0 * A_E * (x - 0.5),
}


def problems():
    """(name, source test, span, f, theta, kwargs). Fixed order."""
    out = []
    # --- test_levin_quadrature.py: the closed-form integrals, raw phase only (plain path) ---
    out.append(
        (
            "sin_1_50000",
            "test_levin_quadrature.TestAdaptiveLevinSinCos.test_SinIntegral",
            (1.0, 50000.0),
            [lambda x: 1.0, lambda x: 0.0],
            {"theta": lambda x: x},
            dict(atol=1e-15, rtol=1e-10, chebyshev_order=12),
        )
    )
    out.append(
        (
            "cos_1_500000",
            "test_levin_quadrature.TestAdaptiveLevinSinCos.test_CosIntegral",
            (1.0, 500000.0),
            [lambda x: 0.0, lambda x: 1.0],
            {"theta": lambda x: x},
            dict(atol=1e-15, rtol=1e-10, chebyshev_order=12),
        )
    )
    out.append(
        (
            "sinc_100x",
            "test_levin_quadrature.TestAdaptiveLevinSinCos.test_SincIntegral",
            (1.0, 100.0),
            [lambda x: 1.0 / x, lambda x: 0.0],
            {"theta": lambda x: 100.0 * x},
            dict(atol=1e-15, rtol=1e-10, chebyshev_order=12),
        )
    )
    for lbda in (10.0, 100.0, 1000.0):
        out.append(
            (
                f"grz_lambda_{lbda:g}",
                "test_levin_quadrature.TestAdaptiveLevinSinCos._GRZIntegral",
                (-1.0, 1.0),
                [lambda x: 0.0, lambda x: 1.0 / (1.0 + x * x)],
                {"theta": lambda x, lbda=lbda: lbda * math.atan(x)},
                dict(atol=1e-15, rtol=1e-10, chebyshev_order=12),
            )
        )
    # --- test_levin_knots.py: the blind-spot integrand without knots, with an empty list, and with them ---
    kk = dict(atol=K_ATOL, rtol=K_RTOL, chebyshev_order=K_N_ORDER)
    out.append(
        (
            "knots_none",
            "test_levin_knots.TestBlindSpot.test_a1_without_knots_a_trusted_leaf_understates",
            (0.0, 1.0),
            K_F,
            K_THETA,
            dict(kk),
        )
    )
    out.append(
        (
            "knots_empty",
            "test_levin_knots.TestArgument (an empty sequence)",
            (0.0, 1.0),
            K_F,
            K_THETA,
            dict(kk, knots=[]),
        )
    )
    out.append(
        (
            "knots_40",
            "test_levin_knots.TestBlindSpot (with knots)",
            (0.0, 1.0),
            K_F,
            K_THETA,
            dict(kk, knots=K_KNOTS),
        )
    )
    out.append(
        (
            "knots_40_shuffled",
            "test_levin_knots.TestArgument (knots in another order)",
            (0.0, 1.0),
            K_F,
            K_THETA,
            dict(kk, knots=list(K_KNOTS[::-1])),
        )
    )
    # --- test_levin_stationary.py ---
    for name, xs in (("p1", P1_XS), ("p5", P5_XS)):
        f, theta = p_problem(xs)
        out.append(
            (
                f"stationary_{name}",
                "test_levin_stationary.TestOneStationaryPoint / test 5",
                (0.0, P_L),
                f,
                theta,
                dict(atol=P_ATOL, rtol=P_RTOL),
            )
        )
    out.append(
        (
            "stationary_two_close",
            "test_levin_stationary.TestTwoClosePoints.test_2_two_points_between_adjacent_nodes",
            (0.0, 1.0),
            F_23,
            cubic_theta(T2_A, T2_B),
            dict(atol=1e-14 * abs(T2_REF), rtol=1e-9),
        )
    )
    for b, a, ref in T3_CASES:
        out.append(
            (
                f"stationary_minimum_b{b:g}",
                "test_levin_stationary.TestNearlyCoalescingPair.test_3_minimum_located_and_windowed",
                (0.0, 1.0),
                F_23,
                cubic_theta(a, b),
                dict(atol=1e-14 * abs(ref), rtol=1e-9),
            )
        )
    for label, xs in (("a", XS_A), ("b", X0)):
        out.append(
            (
                f"stationary_quadratic_{label}",
                "test_levin_stationary test 10, family (R), c = 1e6",
                (0.0, 1.0),
                F_23,
                quadratic_theta(T10_C, xs),
                dict(atol=1e-16, rtol=1e-9),
            )
        )
    # --- test_levin_cc_estimate.py ---
    for factor in (5.0, 8.0, 9.99):
        out.append(
            (
                f"cc_linear_{factor:g}pi",
                "test_levin_cc_estimate.TestThreshold.test_c2_route_changes_counted",
                (0.0, 1.0),
                F_C,
                linear_theta(factor * np.pi),
                dict(atol=1e-16, rtol=1e-10),
            )
        )
    out.append(
        (
            "cc_rule_a_quadratic",
            "test_levin_cc_estimate.TestThreshold.test_c3_rule_a_reads_no_threshold",
            (0.0, 1.0),
            F_C,
            {
                "theta": lambda x: 16.0 * np.pi * (x - 0.5) ** 2,
                "theta_deriv": lambda x: 2.0 * 16.0 * np.pi * (x - 0.5),
            },
            dict(atol=1e-16, rtol=1e-10),
        )
    )
    out.append(
        (
            "levin_1e3x",
            "test_levin_cc_estimate.TestNotTouched (d)",
            (0.0, 1.0),
            F_D,
            THETA_D,
            dict(atol=1e-14, rtol=1e-7),
        )
    )
    out.append(
        (
            "window_cc_e",
            "test_levin_cc_estimate.TestWindowCount (e), eta = 0",
            (0.0, 1.0),
            F_C,
            THETA_E,
            dict(atol=1e-16, rtol=1e-8, depth_max=12),
        )
    )
    return out


# ---------------------------------------------------------------------------------------------
# the record
# ---------------------------------------------------------------------------------------------

EXCLUDED_KEYS = ("elapsed",)


def encode(v):
    """Every float as float.hex; containers and objects walked; nothing rounded."""
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return {"hex": float(v).hex()}
    if v is None or isinstance(v, str):
        return v
    if isinstance(v, np.ndarray):
        return [encode(x) for x in v.tolist()]
    if isinstance(v, dict):
        return {str(k): encode(v[k]) for k in sorted(v, key=str)}
    if isinstance(v, (list, tuple)):
        return [encode(x) for x in v]
    if hasattr(v, "__dict__"):
        return {
            "__class__": type(v).__name__,
            **{k: encode(x) for k, x in sorted(vars(v).items())},
        }
    return {"__repr__": repr(v)}


def paths_reached(data):
    pts = data.get("stationary_points") or []
    return {
        "plain": (not pts)
        and (not data.get("knots_supplied"))
        and data.get("num_cc_solves", 0) == 0,
        "knots": data.get("num_knot_checks", 0) > 0,
        "stationary": len(pts) > 0,
        "cc": data.get("num_cc_solves", 0) > 0,
        "double_double": float(data.get("node_error_abs_sum", 0.0)) > 0.0,
    }


def git_state():
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True
        ).stdout.strip()
    )
    return head, dirty


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: levin_identity.py OUTPUT.json")
    out_path = Path(sys.argv[1])
    head, dirty = git_state()
    calls = []
    totals = {k: 0 for k in ("plain", "knots", "stationary", "cc", "double_double")}
    for name, source, span, f, theta, kwargs in problems():
        data = adaptive_levin_sincos(span, f, theta, **kwargs)
        reached = paths_reached(data)
        for k, v in reached.items():
            totals[k] += int(v)
        calls.append(
            {
                "name": name,
                "source": source,
                "span": encode(span),
                "kwargs": encode({k: v for k, v in kwargs.items()}),
                "paths": reached,
                "result": encode(
                    {k: v for k, v in data.items() if k not in EXCLUDED_KEYS}
                ),
            }
        )
        print(
            f"{name}: value {data['value']!r} abserr {data['abserr']:.3e} regions {data['num_regions']} "
            f"paths {[k for k, v in reached.items() if v]}",
            flush=True,
        )
    ci = lq._chebyshev_base_corrections.cache_info()
    body = {
        "provenance": {
            "script": str(SCRIPT.relative_to(REPO)),
            "script_sha256": hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
            "git_head": head,
            "tree_dirty": dirty,
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "mpmath": mpmath.__version__,
            "platform": platform.platform(),
            "excluded_keys": list(EXCLUDED_KEYS),
        },
        "calls_count": len(calls),
        "paths_reached_count": totals,
        "chebyshev_base_corrections_cache_info": {
            "hits": ci.hits,
            "misses": ci.misses,
            "currsize": ci.currsize,
        },
        "calls": calls,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(body, indent=1, sort_keys=False) + "\n")
    print(f"paths reached (calls): {totals}; wrote {out_path}")


if __name__ == "__main__":
    main()
