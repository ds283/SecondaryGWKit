"""
Prompt 05, Part B: the two low-k QCD stores against the direct solution (Q1), against each other (Q2), and T at
the lowest k (Q3), with P2 to P4. The direct solution is plan-checks/low_k.py's, at twice the steps of
source_integral.py. No Ray, no store: it reads what `tools.store_value_diff --read` wrote.

    PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python prompts/qcd-consistent-eos/measure_low_k.py modes FOLDER
    ... measure_low_k.py modes FOLDER finer        the triangles with q = r = k again, at four times the steps
    ... measure_low_k.py read FOLDER NAME READING  NAME is QCD_Cosmology or QCD_Consistent
    ... measure_low_k.py report FOLDER

FOLDER, outside the repository, keeps the results. `modes` takes four minutes on eight processes.
`modes` is also the word that makes low_k.py follow the wave to its later times, in this process and its workers.
"""

import ctypes
import pickle
import re
import subprocess
import sys
import time
from math import exp, log, log1p, pi, remainder
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "plan-checks")]

import low_k as L

B, S, Q, C = L.B, L.S, L.Q, L.C
KS = np.logspace(3, 5, 5)
MODES = L.triangles(KS)
EQUAL = [m for m in MODES if m[0] == m[1] == m[2]]
WINDOW = (240.0, 5e3)  # of the stores' late rows, as in 04
BINS = (0, 0.1, 1, 10, 100, 1e5, 1e99)
P2 = (2e-4, 1e-3)  # up to k (1 + z) / H = 10, and from there to 1e5
Z_T = (1e11, 1e10, 5e9, 2e9, 1e9, 7e8, 5e8)


def follow(job):
    """One triangle: (z, total / (1 + z), k tau, k (1 + z) / H) at the store's response redshifts, and A, phi."""
    key, mode, segments, starts, facts, steps, stop, folder = job
    # The solver takes starts[3] as the integral's upper limit, main.py's z_source_integral_max_z. So it is given
    # this triangle's three k and starts, and that limit. low_k.py's `modes` gives it all five k, and so starts the
    # integral where T at 3.162e4 starts: P3 was made with that mistake.
    S.KS, S.STEPS = KS[list(mode)], steps
    starts = [starts[n] for n in mode] + starts[-1:]
    k = KS[max(mode)] / facts["units"]
    g, lnH = next(s[:2] for s in segments if s[0][0] <= log1p(stop))
    S.X_MAX = k * (1 + stop) / exp(np.interp(log1p(stop), g, lnH))
    out, late = S.solve((key, (0, 1, 2), segments, starts, facts["response"], facts["units"], folder))[2:]  # fmt: skip
    size = facts["units"] ** 2
    near = np.abs(np.log1p(out[:, :1]) - np.log1p(facts["response"])).min(axis=1) < 1e-9
    out[:, 1] /= size
    A, phi, res = late["lowest decade"]
    return key, out[near], (A / size, phi, res)


def transfer(folder, segments, start, k, z):
    """T at k (in the solver's units) and each z, by the solver's own C code, from T = 1 at u = start."""
    lib = ctypes.CDLL(str(folder / "direct.so"))
    D, P = ctypes.c_double, ctypes.POINTER(ctypes.c_double)
    lib.run.argtypes = [P, P, P, D, D, ctypes.c_long, *[D] * 8, P, D]
    lib.run.restype = None
    p = lambda a: a.ctypes.data_as(P)
    y, got, u = np.array([1.0, 0, 1, 0, 0, 0, 0]), {}, segments[0][0][-1]
    targets = {log1p(v): v for v in z}
    for g, lnH, e, c in segments:
        end = max(g[0], min(targets))
        for v in sorted((t for t in {*targets, end} if end <= t < u), reverse=True):
            lib.run(p(lnH), p(e), p(c), g[0], g[1] - g[0], len(g), *[log(k)] * 3, *[start] * 3, u, v, p(y), 2 * S.STEPS)  # fmt: skip
            u = v
            if v in targets:
                got[targets[v]] = y[0]
        if u <= min(targets):
            break
    return got


def solve(folder, modes, times):
    with get_context("spawn").Pool(B.WORKERS) as pool:
        made = {b[0]: b[1:] for b in pool.map(B.background, [(n, KS, B.SPACING) for n in (Q, C)], chunksize=1)}  # fmt: skip
        jobs = [((n, m), m, *made[n], times * S.STEPS, L.late(KS[max(m)]), str(folder)) for m in sorted(modes, key=lambda m: -max(m)) for n in (Q, C)]  # fmt: skip
        R = {key: rest for key, *rest in pool.imap_unordered(follow, jobs)}
    return made, R


def read(folder, name, path):
    """The store's source integrals by triangle, and its T at the lowest k."""
    import rdlib

    whole = rdlib.Reading
    rdlib.Reading = lambda p, keep: whole(p, keep | {"TkNumericIntegration"})
    S.KS = KS
    R, rows = S.read(path)
    T = []
    for d, z, _, v in R.table("TkNumericIntegration", "TkNumericValue"):
        if abs(R.kinv("TkNumericIntegration", d) / KS[0] - 1) < 1e-9:
            T.append((z, v["T"]))
    pickle.dump((R.sha256, rows, np.array(sorted(T, reverse=True))), open(folder / f"{name}.pkl", "wb"))  # fmt: skip


def gaps(o, t):
    """The store's rows that the direct solution reaches: k (1 + z) / H, |difference| / envelope, abserr / envelope,
    converged. The envelope is the largest |total / (1 + z)| within 0.7 in ln (1 + z), as in 04.
    """
    t = t[t[:, 0] > o[-1, 0] * (1 - 1e-9)]
    n = [int(np.argmin(np.abs(np.log1p(o[:, 0]) - log1p(z)))) for z in t[:, 0]]
    assert np.abs(np.log1p(o[n, 0]) - np.log1p(t[:, 0])).max() < 1e-7
    u, x = np.log1p(t[:, 0]), o[n, 3]
    size = np.array([np.abs(t[np.abs(u - v) < 0.7, 1]).max() for v in u])
    size = np.where(x < 1, np.abs(t[:, 1]), size)
    return x, np.abs(o[n, 1] - t[:, 1]) / size, t[:, 2] / size, t[:, 4] > 0


def by_bin(x, gap):
    return [gap[(x >= a) & (x < b)] for a, b in zip(BINS, BINS[1:])]


def largest(x, gap):
    return " ".join(f"{b.max():10.1e}" if len(b) else "         -" for b in by_bin(x, gap))  # fmt: skip


def name_of(m):
    return " ".join(f"{KS[n]:9.4g}" for n in m)


def change(a, b):
    return log(a[0] / b[0]), remainder(a[1] - b[1], 2 * pi)


def predicted():
    """P3, from the plan check's own output."""
    text = (HERE / "plan-checks/low_k.txt").read_text().split("modes FOLDER")[-1]
    line = re.compile(r"^ *(\S+) +(\S+) +(\S+)  \S+ \S+ +([+-]\S+) +([+-]\S+) \|", re.M)
    found = [tuple(map(float, g)) for g in line.findall(text)]
    at = lambda k: int(np.argmin(np.abs(np.log(KS / k))))
    return {tuple(map(at, f[:3])): f[3:] for f in found}


def report(folder):
    made, R = pickle.load(open(folder / "modes.pkl", "rb"))
    _, F = pickle.load(open(folder / "finer.pkl", "rb"))
    store = {n: pickle.load(open(folder / f"{n}.pkl", "rb")) for n in (Q, C)}
    head = " ".join(s.rjust(10) for s in ("< 0.1", "0.1 to 1", "1 to 10", "10 to 100", "100 to 1e5", "> 1e5"))  # fmt: skip

    print("## Q1: the largest difference of total from the direct solution, over the local envelope, by k (1 + z) / H")  # fmt: skip
    for n in (Q, C):
        print(f"{n}: reading sha256 {store[n][0]}")
    for n in (Q, C):
        seen = {m: gaps(R[n, m][0], store[n][1][m]) for m in MODES}
        x, gap, err, ok = (np.concatenate(v) for v in zip(*seen.values()))
        rows = sum(map(len, store[n][1].values()))
        print(f"\n{n}: {rows} rows, {len(x)} compared, {rows - len(x)} later than the direct solution goes")  # fmt: skip
        print(f"{'':32s}{head}")
        lines = [("all", x >= 0), ("converged", ok), ("not converged", ~ok)]
        for title, use in lines:
            print(f"{title:32s}{largest(x[use], gap[use])}")
        print(f"{'median, converged':32s}" + " ".join(f"{np.median(b):10.1e}" if len(b) else "         -" for b in by_bin(x[ok], gap[ok])))  # fmt: skip
        print(f"{'median, not converged':32s}" + " ".join(f"{np.median(b):10.1e}" if len(b) else "         -" for b in by_bin(x[~ok], gap[~ok])))  # fmt: skip
        print(f"{'rows, converged / not':32s}" + " ".join(f"{len(a)}/{len(b)}".rjust(10) for a, b in zip(by_bin(x[ok], gap[ok]), by_bin(x[~ok], gap[~ok]))))  # fmt: skip
        print(f"{'largest abserr, not converged':32s}{largest(x[~ok], err[~ok])}")
        early, late = gap[x < 10].max(), gap[(x >= 10) & (x < 1e5)].max()
        print(f"P2: {early:.1e} up to 10 (2e-4), {late:.1e} from there to 1e5 (1e-3): {'held' if early <= P2[0] and late <= P2[1] else 'MISSED'}")  # fmt: skip
        print("by triangle k, q, r:")
        for m in MODES:
            print(f"  {name_of(m)} {largest(*seen[m][:2])}")

    print(f"\n## {Q} below its step at 10 keV, k (1 + z) / H < 1e5: triangles with a row off by more than 1e-3 there")  # fmt: skip
    for m in MODES:
        rows = store[Q][1][m]
        x, gap, err, ok = gaps(R[Q, m][0], rows)
        low, near = rows[: len(x), 0] < 4.2533685e7, x < 1e5
        off = low & near & (gap > 1e-3)
        if off.any():
            print(f"  {name_of(m)}  {off.sum()} of {(low & near).sum()} rows, {(off & ok).sum()} of them converged, largest abserr of these {err[off].max():.1e}; above the step at most {gap[~low].max():.1e}")  # fmt: skip

    print("\n## How good the direct solution is: q = r = k at four times the steps against two. Largest change over the envelope")  # fmt: skip
    for n in (Q, C):
        for m in EQUAL:
            a, b = (v[n, m][0][v[n, m][0][:, 1] != 0] for v in (R, F))
            u = np.log1p(a[:, 0])
            size = np.array([np.abs(a[np.abs(u - v) < 0.7, 1]).max() for v in u])
            size = np.where(a[:, 3] < 1, np.abs(a[:, 1]), size)
            d = change(F[n, m][1], R[n, m][1])
            print(f"{n:15s} {name_of(m)} {largest(a[:, 3], np.abs(a[:, 1] - b[:, 1]) / size)} | ln A {d[0]:+.1e} phi {d[1]:+.1e}")  # fmt: skip

    print(f"\n## Q2: A and phi from the stores, {WINDOW[0]:g} <= z < {WINDOW[1]:g}, QCD_Consistent less QCD_Cosmology; and P3")  # fmt: skip
    print("can resolve: the largest of the two fits' residuals and of abserr / (1 + z), over A")  # fmt: skip
    print("        k         q         r  A Q [Mpc^2]  A C [Mpc^2]  rows    ln C/Q      dphi | can resolve |  less P3: ln, dphi | allowed")  # fmt: skip
    P3, fits, missed = predicted(), {}, []
    for m in EQUAL + [m for m in MODES if m not in EQUAL]:
        lim, count = 0, []
        for n in (Q, C):
            t = store[n][1][m]
            t = t[(t[:, 0] >= WINDOW[0]) & (t[:, 0] < WINDOW[1])]
            fits[n, m] = S.fit(t[:, 3], t[:, 1])
            lim = max(lim, fits[n, m][2], (t[:, 2] / fits[n, m][0]).max())
            count.append(len(t))
        d = change(fits[C, m], fits[Q, m])
        off = d[0] - P3[m][0], remainder(d[1] - P3[m][1], 2 * pi)
        allowed = 1e-2 if m in ((4, 0, 4), (3, 3, 3)) else 3e-3
        bad = max(map(abs, off)) > allowed
        missed += [m] if bad else []
        print(f"{name_of(m)}  {fits[Q, m][0]:.5e}  {fits[C, m][0]:.5e} {count[0]:2d}/{count[1]:<2d} {d[0]:+9.4f} {d[1]:+9.4f} | {lim:.1e}     | {off[0]:+.1e} {off[1]:+.1e} | {allowed:.0e}{'  MISSED' if bad else ''}")  # fmt: skip
    print(f"P3: {'held' if not missed else f'MISSED in {len(missed)} of {len(MODES)} triangles'}")  # fmt: skip

    print("\n## The same A and phi against each store's own direct solution: ln (A store / A direct), phi less phi")  # fmt: skip
    for m in MODES:
        print(f"{name_of(m)}  " + "   ".join(f"{n} {a:+.1e} {p:+.1e}" for n in (Q, C) for a, p in [change(fits[n, m], R[n, m][1])]))  # fmt: skip

    print(f"\n## Q3 and P4: T at k = {KS[0]:g}/Mpc from the stores, and against the direct solution")  # fmt: skip
    T, z_exit = {}, {n: made[n][2]["z_exit"][0] for n in (Q, C)}
    for n in (Q, C):
        t = store[n][2]
        d = transfer(
            folder, made[n][0], made[n][1][0], KS[0] / made[n][2]["units"], t[:, 0]
        )
        gap = np.array([abs(v - d[z]) for z, v in t if z in d])
        T[n] = t
        out = t[:, 0] > z_exit[n]
        print(f"{n}: {len(t)} values from z = {t[0, 0]:.3e} to {t[-1, 0]:.3e}, {len(gap)} compared, largest |difference| {gap.max():.1e}; k = (aH) at z = {z_exit[n]:.3e}; largest T before that {t[out, 1].max():.5f}")  # fmt: skip
        made[n] = (d, t)
    print("        z      T Q      T C | T Q - T C, stores and direct")
    for z in Z_T:
        row = []
        for n in (Q, C):
            d, t = made[n]
            u = np.log1p(t[::-1, 0])
            row += [np.interp(log1p(z), u, t[::-1, 1]), np.interp(log1p(z), u, [d[v] for v in t[::-1, 0]])]  # fmt: skip
        print(f"{z:9.1e} {row[0]:8.5f} {row[2]:8.5f} | {row[0] - row[2]:+.5f} {row[1] - row[3]:+.5f}")  # fmt: skip


if __name__ == "__main__":
    part, folder = sys.argv[1], Path(sys.argv[2])
    began = time.time()
    if part == "read":
        read(folder, *sys.argv[3:5])
    elif part == "report":
        report(folder)
    else:
        folder.mkdir(exist_ok=True, parents=True)
        lib = folder / "direct.so"
        if not lib.exists():
            (folder / "direct.c").write_text(S.C_CODE)
            subprocess.run(["cc", "-O3", "-shared", "-fPIC", "-o", str(lib), str(folder / "direct.c"), "-lm"], check=True)  # fmt: skip
        part = sys.argv[3] if sys.argv[3:] else part
        modes, times = {"modes": (MODES, 2), "finer": (EQUAL, 4)}[part]
        pickle.dump(solve(folder, modes, times), open(folder / f"{part}.pkl", "wb"))
    print(f"{part}: {time.time() - began:.0f} s", file=sys.stderr)
