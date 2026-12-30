"""
Prompt 04, Part B: how the source integral's late amplitude A and phase phi differ between the two QCD
cosmologies, which step of prompt 03's chain does it, what the construction of the fit is worth, and how it
goes over the 50 production k. It imports the solver of plan-checks/source_integral.py, the variants of
plan-checks/chain.py and the fits of measure_spacing.py. No Ray, no store.

    PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python prompts/qcd-consistent-eos/measure_source.py PART FOLDER [TABLE]

PART is `fits` (needs TABLE, Saikawa & Shirai's table), then `check`, `split`, `range` and `when` in any order, then `report`.
FOLDER, outside the repository, keeps the results. On eight processes: check and when a minute or two each,
split and range five minutes each.
"""

import contextlib
import inspect
import io
import os
import pickle
import subprocess
import sys
import time
from math import log, pi
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "plan-checks")]

import chain as P
import measure_spacing as M
import source_integral as S

WORKERS = 8
MODES, THREE = list(S.MODES), S.KS.copy()
STEPS = list(P.CHAIN)
FIRST, LAST = STEPS[0], STEPS[-1]
Q, C = (
    S.NAMES
)  # the registered cosmologies; every other name is one of chain.py's plain LambdaCDM_GenericEOS
FINER, SMOOTH, FITS = "0.14", "0.1 smoothed", "published fits, consistent"
P.ALL[FITS] = P.refitted("published")
SPLIT = [Q, C, *STEPS, FINER, SMOOTH, FITS]
RANGE = SPLIT
CHECKED = [(0, 0, 0), (2, 0, 2), (2, 2, 2)]
ABOVE, LOWEST = "above 10 keV", "lowest decade"
# At the lowest k the source has not died away by 10 keV. Those are read again at z from 1e6 to 1e7, which is
# after the step in H at 10 keV that QCD_Cosmology has and QCD_Consistent has not.
LOW_K, LATER = 5e6, "below 10 keV"
SPACING = "4e-4"  # of the solver's tables, as its source writes it
BACKGROUND = inspect.getsource(S.background)
assert BACKGROUND.count(SPACING) == 1


def background(job):
    """The solver's own background(), for any variant, any set of k and any spacing of its tables."""
    import CosmologyModels.GenericEOS.QCD_Cosmology as module

    name, ks, spacing = job
    exec(BACKGROUND.replace(SPACING, spacing), S.__dict__)
    S.KS, kept = np.array(ks), module.QCD_Cosmology
    if name not in S.NAMES:
        with contextlib.redirect_stdout(io.StringIO()):
            made = P.cosmology(name)[0]
        module.QCD_Cosmology = lambda *args, **kwargs: made
    try:
        _, segments, starts, facts = S.background(name if name in S.NAMES else Q)
    finally:
        module.QCD_Cosmology = kept
    return name, segments, starts, facts


def solve(job):
    """A, phi and the fit's residual in each window, for one name and mode."""
    key, ks, mode, segments, starts, facts, steps, stop, folder = job
    S.KS, S.STEPS = np.array(ks), steps
    if stop:  # k (1 + z) / H at z = stop
        k = max(ks[n] for n in mode) / facts["units"]
        g, lnH = next(s[:2] for s in segments if s[0][0] <= np.log1p(stop))
        S.X_MAX = k * (1 + stop) / np.exp(np.interp(np.log1p(stop), g, lnH))
    out, late = S.solve((key, mode, segments, starts, facts["response"], facts["units"], folder))[2:]  # fmt: skip
    size = facts["units"] ** 2
    return key, {w: (a / size, p, r) for w, (a, p, r) in late.items()}, out[-1, 0]


def run(part, folder, names, ks, spacing=SPACING, jobs=None):
    with get_context("spawn").Pool(WORKERS) as pool:
        made = {b[0]: b[1:] for b in pool.map(background, [(n, ks, spacing) for n in names], chunksize=1)}  # fmt: skip
        out = {j[0]: j[1:] for j in pool.imap_unordered(solve, jobs(made))}
    return out, {n: made[n][2] for n in names}


def split(folder, steps=S.STEPS, spacing=SPACING, names=SPLIT, modes=MODES):
    order = sorted(modes, key=lambda m: -max(m))
    jobs = lambda made: [((n, m), THREE, m, *made[n], steps, None, folder) for m in order for n in names]  # fmt: skip
    return run("split", folder, names, THREE, spacing, jobs)


def over_k(folder):
    def jobs(made):
        for i in reversed(range(len(P.KS))):
            for n in RANGE:
                segments, starts, facts = made[n]
                yield (n, i), [P.KS[i]] * 3, (0, 0, 0), segments, [starts[i]] * 3 + starts[-1:], facts, S.STEPS, 0.999e6 if P.KS[i] < LOW_K else 4.99e7, folder  # fmt: skip

    return run("range", folder, RANGE, P.KS, jobs=jobs)


def check(folder):
    pick = dict(names=[Q, C], modes=CHECKED)
    return split(folder, steps=2 * S.STEPS, **pick)[0], split(folder, spacing="2e-4", **pick)[0]  # fmt: skip


X_AT = (20, 40, 80, 120, 160, 200, 300, 500, 1000, 10000)
WHEN = [(n, i) for i in (0, len(P.KS) - 1) for n in (Q, *STEPS[3:5], C)]


def trace(job):
    """The free wave fitted to I over 0.6 e-folds around each k (1 + z) / H in X_AT: how A builds up in time."""
    name, i, segments, starts, facts, folder = job
    late = P.KS[i] < LOW_K
    lo, hi = (0.999e6, 5e10) if late else (4.99e7, 1e14)
    S.KS = np.array([P.KS[i]] * 3)
    g, lnH = next(s[:2] for s in segments if s[0][0] <= np.log1p(lo))
    S.X_MAX = P.KS[i] / facts["units"] * (1 + lo) / np.exp(np.interp(np.log1p(lo), g, lnH))  # fmt: skip
    z = np.geomspace(lo, hi, 6000)
    o = S.solve((name, (0, 0, 0), segments, [starts[i]] * 3 + starts[-1:], z, facts["units"], folder))[2]  # fmt: skip
    near = [o[(o[:, 3] > x / 1.35) & (o[:, 3] < x * 1.35)] for x in X_AT]
    return name, i, [(np.median(m[:, 0]), S.fit(m[:, 2], m[:, 1])[0] / facts["units"] ** 2) for m in near]  # fmt: skip


def quarter(name):
    """Where c_s^2 crosses 1/4 above 10 keV, and its least value there on each side of 10 MeV."""
    with contextlib.redirect_stdout(io.StringIO()):
        c, units = P.cosmology({Q: FIRST, C: LAST}.get(name, name))
    z = np.exp(np.linspace(log(4.5e7), log(1e16), 6000))
    T = np.array([c.T_photon(q) for q in z]) / units.GeV
    s = np.array([c.wPerturbations(q) for q in z])
    cross = np.flatnonzero(np.diff((s < 0.25).astype(int)))
    least = [(T[m][s[m].argmin()], s[m].min()) for m in (T < 1e-2, T >= 1e-2)]
    return name, [(z[i], T[i]) for i in cross], least


def when(folder):
    names = list(dict.fromkeys(n for n, _ in WHEN))
    with get_context("spawn").Pool(WORKERS) as pool:
        made = {b[0]: b[1:] for b in pool.map(background, [(n, P.KS, SPACING) for n in names], chunksize=1)}  # fmt: skip
        return pool.map(trace, [(n, i, *made[n], folder) for n, i in WHEN], chunksize=1), pool.map(quarter, names)  # fmt: skip


# ---------------------------------------------------------------------------------- the report


def change(R, a, b, w):
    """ln of the ratio of A, and the change of phi, from b to a."""
    x, y = R[a][0][w], R[b][0][w]
    return log(x[0] / y[0]), (x[1] - y[1] + pi) % (2 * pi) - pi


def report(folder):
    load = lambda part: pickle.load(open(Path(folder) / f"{part}.pkl", "rb"))
    (finer_steps, finer_tables), (R, facts), (K, kfacts) = map(load, ("check", "split", "range"))  # fmt: skip

    print("## The solver: largest change of ln A, and of phi [rad], in any window")
    for title, other in (("twice the steps per radian", finer_steps), ("half the spacing of the tables", finer_tables)):  # fmt: skip
        for n, m in other:
            d = [(log(x[0] / R[n, m][0][w][0]), x[1] - R[n, m][0][w][1]) for w, x in other[n, m][0].items()]  # fmt: skip
            print(f"  {title:31s} {n:15s} {S.label(m)} {max(abs(q[0]) for q in d):.1e} {max(abs((q[1] + pi) % (2 * pi) - pi) for q in d):.1e}")  # fmt: skip

    rows = [("registered: C less Q", C, Q)]
    rows += [(f"step {b}", b, a) for a, b in zip(STEPS, STEPS[1:])]
    rows += [("sum of the steps", LAST, FIRST), ("the chain's 0 less Q", FIRST, Q), ("the chain's 5 less C", LAST, C)]  # fmt: skip
    rows += [("construction: 0.14", FINER, LAST), ("construction: smoothed", SMOOTH, LAST), ("data: the fits", FITS, LAST)]  # fmt: skip
    head = " ".join("/".join(f"{THREE[n]:.2g}".replace("e+0", "e") for n in m).rjust(15) for m in MODES)  # fmt: skip
    print("\n## Source grid nodes: " + ", ".join(f"{n}: {f['nodes']}" for n, f in facts.items()))  # fmt: skip
    for i, what in enumerate(("ln A", "phi [rad]")):
        for w in (ABOVE, LOWEST):
            print(f"\n## Change of {what}, {w}, by mode k/q/r\n{'':24s} {head}")
            for title, a, b in rows:
                print(f"{title:24s} " + " ".join(f"{change(R, (a, m), (b, m), w)[i]:+15.2e}" for m in MODES))  # fmt: skip
    print(f"\n## Largest residual of the fits over A, all variants\n{'':24s} {head}")
    for w in (ABOVE, LOWEST):
        print(f"{w:24s} " + " ".join(f"{max(R[n, m][0][w][2] for n in SPLIT):15.1e}" for m in MODES))  # fmt: skip

    print(
        "\n## q = r = k over the 50 production k, C less Q above 10 keV, as the prompt asks"
    )
    print("source grid nodes: " + ", ".join(f"{n}: {f['nodes']}" for n, f in kfacts.items()))  # fmt: skip
    left = []
    for i, k in enumerate(P.KS):
        d, p = change(K, (C, i), (Q, i), ABOVE)
        x = max(K[n, i][0][ABOVE][2] for n in (Q, C))
        left += [k] if x > abs(d) else []
        print(f"  {k:9.4g}: A on C {K[C, i][0][ABOVE][0]:.4e}, ln A {d:+.2e}, phi {p:+.2e}, residual {x:.0e}{'  LEFT OUT' if x > abs(d) else ''}")  # fmt: skip
    print(f"left out, residual above the difference: {len(left)} k, {left[0]:.4g} to {left[-1]:.4g}")  # fmt: skip

    print("\n## The same with every step: change of ln A. k below 5e6 at z from 1e6 to 1e7, the rest above 10 keV")  # fmt: skip
    pairs = {"C less Q": (C, Q), **{f"step {b[:2].strip()}": (b, a) for a, b in zip(STEPS, STEPS[1:])}}  # fmt: skip
    pairs |= {
        "0.14": (FINER, LAST),
        "smoothed": (SMOOTH, LAST),
        "the fits": (FITS, LAST),
    }
    print("  k [1/Mpc] " + " ".join(f"{q:>9s}" for q in pairs) + " | residual")
    table = []
    for i, k in enumerate(P.KS):
        w = LATER if k < LOW_K else ABOVE
        table.append([change(K, (a, i), (b, i), w)[0] for a, b in pairs.values()])
        x = max(K[n, i][0][w][2] for n in RANGE)
        low = "  C less Q is below it" if x > abs(table[-1][0]) else ""
        print(f"  {k:9.4g} " + " ".join(f"{q:+9.1e}" for q in table[-1]) + f" | {x:.0e}{low}")  # fmt: skip
    table = np.abs(np.array(table))
    bands = {"all": (0, 1e99), "k < 4e5": (0, 4e5), "4e5 to 5e6": (4e5, 5e6), "5e6 to 2e7": (5e6, 2e7), "k > 2e7": (2e7, 1e99)}  # fmt: skip
    for title, (lo, hi) in bands.items():
        use = np.flatnonzero((P.KS >= lo) & (P.KS < hi))
        print(f"  {title}, {len(use)} k: " + "; ".join(f"{q} median {np.median(table[use, j]):.1e}, largest {table[use, j].max():.1e} at {P.KS[use[table[use, j].argmax()]]:.3g}" for j, q in enumerate(pairs)))  # fmt: skip

    traces, quarters = load("when")
    print("\n## When the differences arise: A of the free wave fitted around k (1 + z) / H, q = r = k")  # fmt: skip
    for n, i, rows in traces:
        print(f"  {P.KS[i]:.3g} {n:18s} " + " ".join(f"{x}: {a:.3e}" for x, (_, a) in zip(X_AT, rows)))  # fmt: skip
        if n == C:
            print(f"  {'':8s}{'at z':>10s} " + " ".join(f"{x}: {z:.3e}" for x, (z, _) in zip(X_AT, rows)))  # fmt: skip
    print("\n## c_s^2 = 1/4, where q = r = k is in resonance: z (T [GeV]); and the least c_s^2 below and above 10 MeV")  # fmt: skip
    for n, cross, least in quarters:
        print(f"  {n:18s} " + ", ".join(f"{z:.3e} ({T:.3f})" for z, T in cross) + "; least " + ", ".join(f"{s:.4f} at {T:.3g} GeV" for T, s in least))  # fmt: skip


def main():
    part, folder = sys.argv[1], str(Path(sys.argv[2]).resolve())
    fits = Path(folder) / "fits"
    os.environ[P.FOLDER] = str(fits)
    if part == "report":
        return report(folder)
    began = time.time()
    if part == "fits":
        fits.mkdir(parents=True, exist_ok=True)
        P.write_variants(sys.argv[3])
        M.write_fits(P.tool.read_table(Path(sys.argv[3])))
        (Path(folder) / "direct.c").write_text(S.C_CODE)
        subprocess.run(["cc", "-O3", "-shared", "-fPIC", "-o", f"{folder}/direct.so", f"{folder}/direct.c", "-lm"], check=True)  # fmt: skip
    else:
        result = {"check": check, "split": split, "range": over_k, "when": when}[part](
            folder
        )
        pickle.dump(result, open(Path(folder) / f"{part}.pkl", "wb"))
    print(f"{part}: {time.time() - began:.0f} s")


if __name__ == "__main__":
    main()
