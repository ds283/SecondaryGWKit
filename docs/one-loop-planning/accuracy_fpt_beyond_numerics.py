"""Two errors of arXiv:2609.29078's kernels that are not their numerical method's.

late     how far the averaged kernel at x = k eta = 400, where they stop, is from its late-time
         value. Exact radiation; the limit is Kohri and Terada's eq. (27).
source   what their source coefficients do away from w = 1/3. Both sources go through the accurate
         reference of `accuracy_fpt_published_table.py`, on their background and with their
         starting times, so only the coefficients differ. The correct ones are the review's (section
         4.1): with N = (2/3)^2, fixed by Phi -> 1 in radiation,
             N 2(5+3w)/(3(1+w)),  N 4/(3(1+w)),  N 4/(3(1+w))
         for Phi Phi, (Phi Phi)'/H and Phi' Phi'/H^2. QuadSource.source_function has the same
         ratios.

DIRECTORY is as for `accuracy_fpt_published_table.py`.

    PYTHONPATH=. ./venv/bin/python docs/one-loop-planning/accuracy_fpt_beyond_numerics.py \\
        DIRECTORY [--nodes 0.001 3.40494 65.5411] [--json OUT.json]
"""

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import accuracy_fpt_pipeline as F
import accuracy_fpt_published_table as P


def weight(t, s):
    """The kernel's weight in a flat spectrum's integral."""
    t = t[:, None]
    return (t * (t + 2) * (1 - s**2) / ((1 - s + t) * (1 + s + t))) ** 2


def quantiles(e, share, q=(0.1, 0.5, 0.9)):
    """Quantiles of |e|, each kernel counted by its share of the flat spectrum."""
    e = np.abs(e).ravel()
    order = np.argsort(e)
    cum = np.cumsum(share.ravel()[order]) / share.sum()
    return [float(e[order][np.searchsorted(cum, p)]) for p in q]


def flat(K, t, s):
    return np.trapezoid(np.trapezoid(weight(t, s) * K, s, axis=1), t)


def averaged_in_radiation(ts, x_c=400.0):
    F.X_C = x_c
    J = F.reference((ts[0] + ts[1] + 1) / 2, (ts[0] - ts[1] + 1) / 2)
    return J @ J / 2


def late(processes):
    t, s = F.t_grid()[::2], np.linspace(0, 1 - 1e-9, 24)
    with Pool(processes) as pool:
        K = pool.map(averaged_in_radiation, [(a, b) for a in t for b in s], 50)
    K, L = np.reshape(K, (len(t), len(s))), F.late_time(t[:, None], s)
    e = K / L - 1
    q = quantiles(e, weight(t, s) * L * np.gradient(t)[:, None])
    result = dict(
        quantiles=q, flat=float(flat(K, t, s) / flat(L, t, s) - 1), approach={}
    )
    print(
        "The averaged kernel at x_c = 400 against its late-time value, exact radiation"
    )
    print(
        "|difference| at 10/50/90 % of a flat spectrum: "
        + " / ".join(f"{x:.1e}" for x in q)
    )
    print(f"flat-spectrum integral: {result['flat']:+.1e}")
    ts = (0.1, 0.3, 0.6, 1.0, 1.6, 3.0, 10.0)
    print("\n| x_c, s = 0.5 | " + " | ".join(f"t = {a:g}" for a in ts) + " |")
    print("|---" * (len(ts) + 1) + "|")
    for x_c in (400.0, 1600.0, 6400.0):
        row = [
            float(averaged_in_radiation((a, 0.5), x_c) / F.late_time(a, 0.5) - 1)
            for a in ts
        ]
        result["approach"][f"{x_c:g}"] = row
        print(f"| {x_c:g} | " + " | ".join(f"{e:+.1e}" for e in row) + " |")
    return result


def correct_source(node, x, P1, D1, P2, D2):
    w, _, lH, la = node.bg.smooth(np.log(x / node.k))
    i = node.k / np.exp(lH)
    c1, c2 = (c / (3 * (1 + w)) * 4 / 9 for c in (2 * (5 + 3 * w), 4))
    return np.exp(la) * (
        c1 * P1 * P2 + c2 * i * (D1 * P2 + D2 * P1) + c2 * i * i * D1 * D2
    )


def both_sources(ts):
    node = P.NODE
    u, v = (ts[0] + ts[1] + 1) / 2, (ts[0] - ts[1] + 1) / 2
    top = max(u, v, 1.0)
    x, wt = node.panels_to_400(P.ETA_IN / top, top)
    modes = []
    for q in (u, v):
        modes += list(node.solve(q, P.ETA_IN / top, [1.0, 0.0])(x))
    g = [lambda x, y=y: y(x)[0] for y in node.g]
    gx = [y(x) for y in g]
    return [
        node.averaged([(wt * f) @ y for y in gx], g)
        for f in (node.source(x, *modes, True), correct_source(node, x, *modes))
    ]


def sample(t, s, fine):
    """Nodes of their grid: sparse in the 1,040 packed at the resonance, denser elsewhere."""
    tr = np.sqrt(3.0) - 1
    away = np.flatnonzero((np.abs(t - tr) > 0.1999) & (t > 0.01) & (t < 28.0))
    near = np.flatnonzero(np.abs(t - tr) <= 0.1999)
    i = np.concatenate([away[:: 6 // fine], near[:: 40 // fine], near[-1:]])
    j = np.append(np.arange(0, len(s) - 1, 4 // fine), len(s) - 1)
    return t[np.unique(i)], s[j]


def source(directory, names, fine, processes):
    print(
        "\nTheir source against the correct one, on their background: averaged kernel / correct - 1"
    )
    print(
        "| f / nHz | flat spectrum | 10/50/90 % of it | w at x = 0.01, 1, 10 | N at x = 0.01 |"
    )
    print("|---|---|---|---|---|")
    result = {}
    for name in names:
        with np.load(directory / f"kernel_f{name}nHz.npz", allow_pickle=False) as d:
            k, t, s = float(d["k"]), d["t"], d["s"]
        t, s = sample(t, s, fine)
        with Pool(processes, P.start, (k, str(directory))) as pool:
            K = pool.map(both_sources, [(a, b) for a in t for b in s], 4)
        theirs, right = np.moveaxis(np.reshape(K, (len(t), len(s), 2)), 2, 0)
        e = theirs / right - 1
        q = quantiles(e, weight(t, s) * right * np.gradient(t)[:, None])
        P.start(k, str(directory))
        w = P.NODE.bg.linear(np.array([0.01, 1.0, 10.0]) / k)[0]
        # N if it were fixed by the w at which their mode starts, over (2/3)^2
        N = float((3 * (1 + w[0]) / (5 + 3 * w[0])) ** 2 * 9 / 4)
        total = float(flat(theirs, t, s) / flat(right, t, s) - 1)
        result[name] = dict(flat=total, quantiles=q, w=w.tolist(), N=N, kernels=e.size)
        print(
            f"| {name} | {total:+.1e} | "
            + " / ".join(f"{x:.1e}" for x in q)
            + " | "
            + ", ".join(f"{x:.4f}" for x in w)
            + f" | {N:.4f} |",
            flush=True,
        )
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path)
    ap.add_argument("--nodes", nargs="+", default=["0.001", "3.40494", "65.5411"])
    ap.add_argument(
        "--fine", type=int, choices=(1, 2), default=1, help="2: halve the steps"
    )
    ap.add_argument("--source-only", action="store_true")
    ap.add_argument("--processes", type=int, default=9)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    result = {} if a.source_only else dict(late=late(a.processes))
    result["source"] = source(a.directory, a.nodes, a.fine, a.processes)
    if a.json:
        a.json.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
