"""
Is the late-time form of source_lateness.py as accurate as the Levin solver? The same four integrals, from the calls that
profile_levin.py captured, over the part of the range where every phase turns faster than RATE radians per e-fold:

Levin: adaptive_levin_sincos on the tabulated callables (tabulated.py), with its declared error.
scan:  the slowest group summed on a uniform grid of step DU, amplitude and phase linear within a step; the other three by
       the leading term at their two end points. It has no error estimate of its own.

    PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python docs/one-loop-planning/levin-profile/scan_form.py FOLDER
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from profile_levin import load  # noqa: E402
from tabulated import tabulate  # noqa: E402


def filon(F, theta, du):
    d = np.diff(theta)
    small = np.abs(d) < 1e-3
    dd, E = np.where(small, 1.0, d), np.exp(1j * d)
    i0 = np.where(small, 1 + 1j * d / 2 - d * d / 6, (E - 1) / (1j * dd))
    i1 = np.where(small, 0.5 + 1j * d / 3 - d * d / 8, (E - i0) / (1j * dd))
    return np.sum(np.exp(1j * theta[:-1]) * (F[:-1] * (i0 - i1) + F[1:] * i1)) * du


def main():
    from ComputeTargets.QuadSourceIntegral import adaptive_levin_sincos

    H = load("harness26")
    groups = []
    for path in sorted(Path(sys.argv[1]).glob("c*.pkl")):
        rec = H.load_record(path)
        label = rec["kw"]["notify_label"].rsplit(" group ", 1)[1]
        if label != "G":
            groups.append((label, rec, *tabulate(rec, 11)[:2]))
    a, b = groups[0][1]["x_span"]
    u = np.linspace(a, b, 20001)[:-1]
    speed = np.array([np.abs(g[3]["theta_deriv"](u)) for g in groups])
    res = int(np.argmin(speed.mean(axis=1)))
    others = np.sort(speed, axis=0)[1]
    for rate in (100.0, 300.0, 1000.0):
        # the resonant group's rate can pass through zero, so the range is chosen by the others'
        top = float(u[np.where(others > rate)[0][-1]])
        truth, scan, bound = [], {}, 0.0
        for i, (label, rec, f, theta) in enumerate(groups):
            kw = {**rec["kw"], "knots": [v for v in rec["kw"]["knots"] if a < v < top]}
            got = adaptive_levin_sincos((a, top), f, theta=theta, **kw)
            truth.append(got["value"])
            bound += got["abserr"]
            F = lambda x, f=f: f[1](x) - 1j * f[0](x)
            if i == res:
                for step in (3e-4, 1e-4, 3e-5):
                    v = np.linspace(a, top, int((top - a) / step) + 1)
                    scan[step] = filon(F(v), theta["theta"](v), v[1] - v[0]).real
            else:
                ends = [(F(x) * np.exp(1j * theta["theta_mod_2pi"](x)) / (1j * theta["theta_deriv"](x))).real for x in (a, top)]  # fmt: skip
                scan[label] = ends[1] - ends[0]
        rest = sum(v for k, v in scan.items() if isinstance(k, str))
        fast = sum(t for i, t in enumerate(truth) if i != res)
        print(f"rate > {rate:.0f}: u from {a:.3f} to {top:.3f}, slowest group {groups[res][0]}; Levin {sum(truth):+.9e}, declared error {bound / abs(sum(truth)):.0e} of it")  # fmt: skip
        print(f"   scan less Levin, over Levin's total: slowest group {', '.join(f'DU {s:.0e}: {(scan[s] - truth[res]) / sum(truth):+.1e}' for s in (3e-4, 1e-4, 3e-5))}; three others {(rest - fast) / sum(truth):+.1e}")  # fmt: skip


if __name__ == "__main__":
    main()
