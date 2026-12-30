"""
How long does the Levin solver itself take, if its phase and amplitude come as arrays? For the calls that
profile_levin.py captured: tabulate each callable once between the solver's own knots, at DEGREE + 1 Chebyshev points
an interval, evaluate the polynomials on whole arrays, and run the unchanged adaptive_levin_sincos on them.

    PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python docs/one-loop-planning/levin-profile/tabulated.py FOLDER [DEGREE]

This is an experiment, not a proposed implementation. The phase is held in each interval as its remainder and a whole
number of cycles counted from the interval's middle, so no large phase is formed.
"""

import sys
import time
from bisect import bisect_right
from math import pi
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from profile_levin import load  # noqa: E402


class Table:
    def __init__(self, edges, degree):
        self.edges, n = np.asarray(edges), degree + 1
        self.mid, self.half = (self.edges[1:] + self.edges[:-1]) / 2, np.diff(self.edges) / 2  # fmt: skip
        t = np.cos(pi * (np.arange(n) + 0.5) / n)
        self.x = self.mid[:, None] + self.half[:, None] * t
        self.fit = np.linalg.inv(np.polynomial.chebyshev.chebvander(t, degree))

    def sample(self, func):
        return np.array([[func(v) for v in row] for row in self.x])

    def function(self, values, offset=None):
        """The interpolant as a callable of a scalar or an array, the same bits either way."""
        c = (self.fit @ values.T).copy()  # (coefficient, interval)
        last = len(self.mid) - 1
        edges, mid, half = self.edges.tolist(), self.mid.tolist(), self.half.tolist()
        rows = c.T[:, ::-1].tolist()
        add = None if offset is None else offset.tolist()

        def evaluate(x):
            if (
                np.ndim(x) == 0
            ):  # the solver asks for many single points: plain floats, the same operations
                i = min(max(bisect_right(edges, x) - 1, 0), last)
                t = (float(x) - mid[i]) / half[i]
                b1 = b2 = 0.0
                for row in rows[i][:-1]:
                    b1, b2 = 2 * t * b1 - b2 + row, b1
                y = t * b1 - b2 + rows[i][-1]
                return y if add is None else y + add[i]
            v = np.asarray(x, dtype=float)
            i = np.clip(np.searchsorted(self.edges, v, side="right") - 1, 0, last)
            t = (v - self.mid[i]) / self.half[i]
            a = c[:, i]
            b1, b2 = np.zeros_like(t), np.zeros_like(t)
            for row in a[:0:-1]:
                b1, b2 = 2 * t * b1 - b2 + row, b1
            y = t * b1 - b2 + a[0]
            if offset is not None:
                y = y + offset[i]
            return y

        return evaluate


def tabulate(rec, degree):
    a, b = rec["x_span"]
    T = Table([a, *rec["kw"]["knots"], b], degree)
    th = rec["theta"]
    raw, mod = T.sample(th["theta"]), T.sample(th["theta_mod_2pi"])
    cycles = np.rint((raw - mod) / (2 * pi))
    base = np.rint(cycles.mean(axis=1))
    local = mod + 2 * pi * (cycles - base[:, None])
    theta = dict(
        theta=T.function(local, 2 * pi * base),
        theta_mod_2pi=T.function(local),
        theta_deriv=T.function(T.sample(th["theta_deriv"])),
    )
    return [T.function(T.sample(f)) for f in rec["f"]], theta, T.x.size


def main():
    from ComputeTargets.QuadSourceIntegral import adaptive_levin_sincos

    H = load("harness26")
    degree = int(sys.argv[2]) if len(sys.argv) > 2 else 11
    rng = np.random.default_rng(1)
    total = np.zeros(4)
    for path in sorted(Path(sys.argv[1]).glob("c*.pkl")):
        rec = H.load_record(path)
        kw, th, (a, b) = rec["kw"], rec["theta"], rec["x_span"]
        label = kw["notify_label"].rsplit(" group ", 1)[1]
        if "theta_mod_2pi" not in th or not kw.get("knots"):
            print(label, "left out: no remainder or no knots")
            continue
        t0 = time.perf_counter()
        f, theta, points = tabulate(rec, degree)
        t1 = time.perf_counter()
        new = adaptive_levin_sincos((a, b), f, theta=theta, **kw)
        t2 = time.perf_counter()
        x = rng.uniform(a, b, 300)
        wrap = lambda d: abs((d + pi) % (2 * pi) - pi).max()
        size = np.hypot(*(np.array([g(v) for v in x]) for g in rec["f"]))
        error = max(abs((g(x) - np.array([h(v) for v in x])) / size).max() for g, h in zip(f, rec["f"]))  # fmt: skip
        turn = wrap(theta["theta_mod_2pi"](x) - np.array([th["theta_mod_2pi"](v) for v in x]))  # fmt: skip
        print(f"{label:>6s}: {points} points tabulated in {t1 - t0:.2f} s, solved in {t2 - t1:.2f} s, {new['evaluations']} solves, {new['num_regions']} regions, converged {new['converged']}; table error: amplitude {error:.0e}, phase {turn:.0e} rad")  # fmt: skip
        print(f"        value {new['value']:+.9e} stored route {rec['value']:+.9e}: differ by {new['value'] / rec['value'] - 1:+.1e}; declared errors {new['abserr'] / abs(new['value']):.1e}, {rec['abserr'] / abs(rec['value']):.1e}", flush=True)  # fmt: skip
        total += (t1 - t0, t2 - t1, new["evaluations"], 1)
    print(f"all: tables {total[0]:.1f} s, solver {total[1]:.1f} s, {1e3 * total[1] / total[2]:.2f} ms a solve")  # fmt: skip


if __name__ == "__main__":
    main()
