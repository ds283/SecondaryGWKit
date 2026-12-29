"""
Prompt 04's plan check, and its reader: the source integral on the two QCD cosmologies, without Ray.

Late in time the stored `total` / (1 + z_response) is a free wave, A sin(k tau + phi): the source has died away
and only G is left. So a store gives one amplitude A and one phase phi for each (k, q, r), whatever its grid.
`stores` reads them from `total` and tau alone. `direct` solves for T_q, T_r and total / (1 + z) as one set of
equations, with each T and the integral started at the grid nodes production starts them at, and gives the same quantities for a store
that has not been built yet.

    PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python prompts/qcd-consistent-eos/plan-checks/source_integral.py direct FOLDER [deep]
    PYTHONPATH=. ./venv/bin/python prompts/qcd-consistent-eos/plan-checks/source_integral.py stores FOLDER NAME=READING ...

FOLDER, outside the repository, keeps direct's results. NAME is QCD_Cosmology or QCD_Consistent, READING what
`tools.store_value_diff --read` writes. `direct` needs a C compiler, `cc`, and takes a little over a minute on eight processes.
`deep` starts every T at the top of the grid instead, to show what production's start costs.
Past k (1 + z) / H = 1e5 the direct solution's own phase drifts, by up to 5e-3 rad at the end; A does not feel it.
"""

import ctypes
import io
import pickle
import subprocess
import sys
import time
from math import expm1, log, log1p, pi
from multiprocessing import get_context
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "docs/handover/collocation-domain/scripts"))
sys.path.insert(0, str(REPO / "prompts/perturbation-sound-speed/certification/scripts"))

NAMES = ("QCD_Cosmology", "QCD_Consistent")
KS = np.logspace(np.log10(2e6), np.log10(3e8), 3)
MODES = [(i, j, l) for i in range(3) for j in range(3) for l in range(j, 3) if KS[l] - KS[j] <= KS[i] * (1 + 1e-9) and KS[i] <= KS[j] + KS[l]]  # fmt: skip
Z_END, SAMPLES, SPARSENESS = 250.0, 100, 12  # the builds' and main.py's
X_MAX = 3e6  # stop where the largest of k, q, r has this many radians per e-fold
STEPS = 60  # per radian
WINDOWS = {"above 10 keV": (5e7, 1e9), "below 10 keV": (2e4, 1e7), "last": (240.0, 5e3)}

# I = total / (1 + z) obeys G's own equation, sourced by -f / ((1 + z) H^2): N = -ln(1 + z), D = d/dN,
#   D^2 I + (1 - e) D I + (k^2 (1 + z)^2 / H^2 + e - 2) I = -(1 + z) f / H^2,  e = d ln H / d ln(1 + z).
C_CODE = r"""
#include <math.h>
typedef struct {const double *L, *E, *C; double u0, du; long n; double lk, lq, lr, uq, ur, us;} B;
static void rhs(const B*b, double u, const double*y, double*d){
  double p=(u-b->u0)/b->du; long i=(long)p; if(i<0)i=0; if(i>b->n-2)i=b->n-2; p-=i;
  const double*L=b->L+i,*E=b->E+i,*C=b->C+3*i;
  double lh=L[0]+p*(L[1]-L[0]), e=E[0]+p*(E[1]-E[0]);
  double a=C[0]+p*(C[3]-C[0]), al=C[1]+p*(C[4]-C[1]), be=C[2]+p*(C[5]-C[2]);
  double m=3*(1+a)-2*e, g=4-e+3*a, xk=exp(b->lk+u-lh);
  d[0]=y[1]; d[1]=-g*y[1]-(m+a*exp(2*(b->lq+u-lh)))*y[0];
  d[2]=y[3]; d[3]=-g*y[3]-(m+a*exp(2*(b->lr+u-lh)))*y[2];
  if(u>b->uq)d[0]=d[1]=0; if(u>b->ur)d[2]=d[3]=0;   /* T = 1 until its first grid node */
  double f=al*y[0]*y[2]+be*(y[1]*y[2]+y[3]*y[0]+y[1]*y[3]);
  if(u>b->us)f=0;                                   /* the integral's own upper limit */
  d[4]=y[5]; d[5]=-(1-e)*y[5]-(xk*xk+e-2)*y[4]-f*exp(u-2*lh); d[6]=xk; }
void run(const double*L,const double*E,const double*C,double u0,double du,long n,double lk,double lq,double lr,
         double uq,double ur,double us,double u,double ub,double*y,double per){
  B b={L,E,C,u0,du,n,lk,lq,lr,uq,ur,us}; double top=fmax(lk,fmax(lq,lr)),k1[7],k2[7],k3[7],k4[7],t[7];
  while(u>ub){
    long i=(long)((u-u0)/du); if(i>n-2)i=n-2; if(i<0)i=0;
    double h=1/(per*(exp(top+u-L[i])+3)), v=u-h;
    if(v<ub)v=ub; if(u>uq&&v<uq)v=uq; if(u>ur&&v<ur)v=ur; if(u>us&&v<us)v=us; h=u-v; double c=u-h/2;
    double eps=1e-13*u, a=u-eps, z=v+eps;             /* stay on this side of a start */
    rhs(&b,a,y,k1); for(int j=0;j<7;j++)t[j]=y[j]+h/2*k1[j];
    rhs(&b,c,t,k2); for(int j=0;j<7;j++)t[j]=y[j]+h/2*k2[j];
    rhs(&b,c,t,k3); for(int j=0;j<7;j++)t[j]=y[j]+h*k3[j];
    rhs(&b,z,t,k4); for(int j=0;j<7;j++)y[j]+=h/6*(k1[j]+2*k2[j]+2*k3[j]+k4[j]);
    u=v; } }
"""


def fit(theta, y):
    """A, phi and the largest residual over A, of y = A sin(theta + phi)."""
    basis = np.c_[np.sin(theta), np.cos(theta)]
    c = np.linalg.lstsq(basis, y, rcond=None)[0]
    A = np.hypot(*c)
    return A, np.arctan2(c[1], c[0]), np.abs(y - basis @ c).max() / A


# ---------------------------------------------------------------------------------- the direct solution


def background(name):
    """The builds' grids, exit times and hand-overs, and tables of ln H, e, c_s^2, alpha and beta."""
    import p2_backgrounds as p2

    import ComputeTargets.tests.wkb_reference as W
    from ComputeTargets.phase_groups import source_coefficients
    from CosmologyModels.GenericEOS.QCD_Consistent_Cosmology import (
        QCD_Consistent_Cosmology,
    )
    from CosmologyModels.GenericEOS.QCD_Cosmology import QCD_Cosmology
    from CosmologyModels.LambdaCDM import Planck2018
    from Units import Mpc_units

    sys.stdout = io.StringIO()
    units = Mpc_units()
    kind = {"QCD_Cosmology": QCD_Cosmology, "QCD_Consistent": QCD_Consistent_Cosmology}[name]  # fmt: skip
    c = kind(0, units, Planck2018(), max_z=1e20)
    exits = [p2.exit_times(c, units, k) for k in KS]
    top = exits[-1][2]["z_exit_suph_e5"]
    grid = W.source_grid(W.SOURCE_GRID_V2, z_init=top, z_end=Z_END, samples_per_log10z=SAMPLES, cosmology=c, k_inv_Mpc=KS)  # fmt: skip
    z = np.array(grid.z_values)
    response = np.array(sorted(set(z[::-SPARSENESS]) | set(grid.protected_z)))
    starts = [log1p(z[z <= e[2]["z_exit_suph_e5"] * (1 + 1e-12)].max()) for e in exits]
    starts.append(log1p(z[10]))  # main.py's z_source_integral_max_z
    ends = log(9e4), log1p(z.max())
    cuts = [u for u in c.integration_break_points(9e4, z.max(), kind="all") if ends[0] < u < ends[1]]  # fmt: skip
    edges, segments = [ends[0], *sorted(cuts), ends[1]], []
    for a, b in zip(edges, edges[1:]):
        g = np.linspace(a, b, int((b - a) / 4e-4) + 5)
        inside = np.clip(g, a + 1e-9, b - 1e-9)
        q = [expm1(u) for u in inside]
        lnH = np.array([log(c.Hubble(v)) for v in q])
        C = np.array([[c.wPerturbations(v), *source_coefficients(c.wBackground(v))] for v in q])  # fmt: skip
        segments.append((g, lnH, np.gradient(lnH, g[1] - g[0], edge_order=2), C.ravel()))  # fmt: skip
    sys.stdout = sys.__stdout__
    facts = dict(nodes=len(z), response=response, rows=len(MODES) * int((response < z[10]).sum()), z_exit=[e[2]["z_exit"] for e in exits], units=float(units.Mpc))  # fmt: skip
    return name, segments[::-1], starts, facts


def solve(job):
    """total / (1 + z) and k tau at the response redshifts of both cosmologies, and the late A and phi."""
    name, mode, segments, starts, targets, Mpc, folder = job
    lib = ctypes.CDLL(str(Path(folder) / "direct.so"))
    D, P = ctypes.c_double, ctypes.POINTER(ctypes.c_double)
    lib.run.argtypes = [P, P, P, D, D, ctypes.c_long, *[D] * 8, P, D]
    lib.run.restype = None
    p = lambda a: a.ctypes.data_as(P)
    lk, lq, lr = (log(KS[n] / Mpc) for n in mode)
    top, out = max(lk, lq, lr), []
    more = [np.linspace(log(lo), log(hi), 400) for lo, hi in ((5e7, 1e9), (1e5, 1e7))]
    targets = np.unique(np.concatenate([np.log1p(targets), *more]))[::-1]
    g, lnH = segments[0][:2]
    y = np.array([1.0, 0, 1, 0, 0, 0, np.exp(lk + g[-1] - lnH[-1])])
    for g, lnH, e, C in segments:
        x = np.exp(top + g - lnH)
        low = g[0] if x[0] <= X_MAX else float(np.interp(-log(X_MAX), -np.log(x), g))
        u = g[-1]
        for v in [*targets[(targets < u) & (targets > low)], low]:
            lib.run(p(lnH), p(e), p(C), g[0], g[1] - g[0], len(g), lk, lq, lr, starts[mode[1]], starts[mode[2]], starts[3], u, v, p(y), STEPS)  # fmt: skip
            u = v
            out.append((expm1(u), y[4], y[6], np.exp(lk + u - np.interp(u, g, lnH))))
        if low > g[0]:
            break
    out = np.array(out)
    late = {}
    for w, (lo, hi) in WINDOWS.items():
        m = (out[:, 0] >= lo) & (out[:, 0] < hi)
        if out[-1, 0] <= lo * 1.001 or (w == "below 10 keV" and m.sum() > 50):
            late[w] = fit(out[m, 2], out[m, 1])
    decade = out[:, 0] < 10 * out[-1, 0]
    late["lowest decade"] = fit(out[decade, 2], out[decade, 1])
    return name, mode, out, late


def direct(folder, deep=False):
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "direct.c").write_text(C_CODE)
    subprocess.run(["cc", "-O3", "-shared", "-fPIC", "-o", str(folder / "direct.so"), str(folder / "direct.c"), "-lm"], check=True)  # fmt: skip
    began = time.time()
    with get_context("spawn").Pool(8) as pool:
        made = {b[0]: b for b in pool.map(background, NAMES)}
        if deep:
            for _, segments, starts, _ in made.values():
                starts[:3] = [segments[0][0][-1]] * 3
        z = np.concatenate([made[n][3]["response"] for n in NAMES])
        jobs = [(n, m, *made[n][1:3], z, made[n][3]["units"], str(folder)) for n in NAMES for m in MODES]  # fmt: skip
        jobs.sort(key=lambda j: -max(j[1]))
        R = {(n, m): (o, late) for n, m, o, late in pool.imap_unordered(solve, jobs)}
    facts = {n: made[n][3] for n in NAMES}
    pickle.dump((facts, R), open(folder / "direct.pkl", "wb"))
    a, b = (np.log1p(facts[n]["response"]) for n in NAMES)
    near = np.abs(a[:, None] - b).min(axis=1)
    print("## The builds' grids")
    for n in NAMES:
        f = facts[n]
        print(f"{n:15s} source nodes {f['nodes']}, response redshifts {len(f['response'])}, source integrals {f['rows']}; z_exit {', '.join(f'{q:.5g}' for q in f['z_exit'])}")  # fmt: skip
    print(f"response redshifts both hold (to 1e-7): {(near < 1e-7).sum()}, z = {facts[NAMES[0]]['response'][near < 1e-7]}")  # fmt: skip
    print("\n## The direct solution: A [Mpc^2] and phi, and QCD_Consistent against QCD_Cosmology")  # fmt: skip
    print("k, q, r [1/Mpc]                 above 10 keV: A Q, A C, ln C/Q, dphi              | lowest decade of C: from z, A, phi, residual")  # fmt: skip
    for m in MODES:
        q, c = (R[n, m][1] for n in NAMES)
        s = facts[NAMES[0]]["units"] ** 2
        w, d = "above 10 keV", c["lowest decade"]
        dphi = (c[w][1] - q[w][1] + pi) % (2 * pi) - pi
        print(f"{label(m)}  {q[w][0] / s:.5e} {c[w][0] / s:.5e} {log(c[w][0] / q[w][0]):+.3e} {dphi:+.3e} | {R[NAMES[1], m][0][-1, 0]:.2e} {d[0] / s:.5e} {d[1]:+.4f} {d[2]:.0e}")  # fmt: skip
    print(
        "\n## Before the oscillation: ln (total C / total Q) at one z, for k (1 + z) / H near 0.01, 0.1, 0.5 and 1"
    )
    for m in MODES:
        q, c = (R[n, m][0] for n in NAMES)
        c = c[[int(np.argmin(np.abs(c[:, 0] / z - 1))) for z in q[:, 0]]]
        same, line = np.abs(c[:, 0] / q[:, 0] - 1) < 1e-9, []
        for x in (0.01, 0.1, 0.5, 1.0):
            n = np.flatnonzero(same)[np.argmin(np.abs(np.log(q[same, 3] / x)))]
            line.append(f"z {q[n, 0]:.3e} {log(c[n, 1] / q[n, 1]):+.2e}")
        print(label(m), " | ".join(line))
    print(f"{time.time() - began:.0f} s")


# ---------------------------------------------------------------------------------- a store


def label(mode):
    return " ".join(f"{KS[n]:9.4g}" for n in mode)


def read(path):
    """(k, q, r) by index -> rows (z, total / (1 + z), abserr / (1 + z), k tau mod 2 pi, converged)."""
    from rdlib import Reading

    R, C = Reading(path, {"QuadSourceIntegral", "BackgroundModel"}), "QuadSourceIntegral"  # fmt: skip
    tau = {z: (v["tau_Mpc"], v["tau_lo_Mpc"]) for _, z, _, v in R.table("BackgroundModel", "BackgroundModelValue")}  # fmt: skip
    out = {}
    for d, v in R.rows(C).items():
        k, q, r = (R.kinv(C, d, f) for f in "kqr")
        z = R.z(R.leaves(C, d)["z_response"])
        angle = np.longdouble(k) * np.longdouble(tau[z][0]) % (2 * np.longdouble(pi))
        angle = float(angle) + k * tau[z][1]
        mode = tuple(int(np.argmin(np.abs(np.log(KS / x)))) for x in (k, q, r))
        out.setdefault(mode, []).append((z, v["total"] / (1 + z), v["total_abserr"] / (1 + z), angle, v["total_converged"]))  # fmt: skip
    return R, {m: np.array(sorted(rows, reverse=True), dtype=float) for m, rows in out.items()}  # fmt: skip


def stores(folder, named):
    facts, direct = pickle.load(open(Path(folder) / "direct.pkl", "rb"))
    seen = {}
    for name, path in named:
        R, rows = read(path)
        s = facts[name]["units"] ** 2
        print(f"\n# {name}: {Path(path).name}\n#   sha256 {R.sha256}\n#   {sum(map(len, rows.values()))} source integrals")  # fmt: skip
        print("## Every row against the direct solution: largest difference over the local envelope, by k (1 + z) / H")  # fmt: skip
        print(" " * 31 + "      < 0.1   0.1 to 1    1 to 10  10 to 100 100 to 1e5     > 1e5 | not compared | largest abserr / envelope")  # fmt: skip
        for m in MODES:
            o, t = direct[name, m][0], rows[m]
            t = t[t[:, 0] > o[-1, 0] * (1 + 1e-9)]
            n = [int(np.argmin(np.abs(np.log1p(o[:, 0]) - log1p(z)))) for z in t[:, 0]]
            assert np.abs(np.log1p(o[n, 0]) - np.log1p(t[:, 0])).max() < 1e-7
            u, x = np.log1p(t[:, 0]), o[n, 3]
            size = np.array([np.abs(t[np.abs(u - v) < 0.7, 1]).max() for v in u])
            size = np.where(x < 1, np.abs(t[:, 1]), size)
            gap = np.abs(o[n, 1] / s - t[:, 1]) / size
            bins = [gap[(x >= a) & (x < b)] for a, b in ((0, 0.1), (0.1, 1), (1, 10), (10, 100), (100, 1e5), (1e5, 1e99))]  # fmt: skip
            print(label(m), " ".join(f"{b.max():10.1e}" if len(b) else "         -" for b in bins), f"| {len(rows[m]) - len(t):12d} | {(t[:, 2] / size).max():.1e}")  # fmt: skip
        print(
            "## A [Mpc^2], phi, and the largest residual over A, by window of z_response"
        )
        for m in MODES:
            late = {}
            for w, (lo, hi) in WINDOWS.items():
                t = rows[m][(rows[m][:, 0] >= lo) & (rows[m][:, 0] < hi)]
                late[w] = fit(t[:, 3], t[:, 1])
            seen[name, m] = late
            print(label(m), " | ".join(f"{w}: {a:.6e} {p:+.5f} {r:.0e}" for w, (a, p, r) in late.items()))  # fmt: skip
    Q, C = NAMES
    if not any(n == Q for n, _ in named):
        return
    mine = not any(n == C for n, _ in named)
    print(f"\n## QCD_Consistent {'(the direct solution, in its lowest decade)' if mine else ''} against QCD_Cosmology's store, last window: ln A, phi")  # fmt: skip
    for m in MODES:
        a, p = seen[Q, m]["last"][:2]
        if mine:
            b, q = direct[C, m][1]["lowest decade"][:2]
            b /= facts[C]["units"] ** 2
        else:
            b, q = seen[C, m]["last"][:2]
        print(f"{label(m)}  {log(b / a):+.4e} {(q - p + pi) % (2 * pi) - pi:+.4e}")


if __name__ == "__main__":
    if sys.argv[1] == "direct":
        direct(sys.argv[2], "deep" in sys.argv[3:])
    else:
        stores(sys.argv[2], [a.split("=", 1) for a in sys.argv[3:]])
