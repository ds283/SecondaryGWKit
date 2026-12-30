"""
How late must the source time integral run? The scan behind SOURCE-LATENESS.md. No Ray, no store.

For one (k, q, r) the source integral at response time x = k/(aH) is a wave of amplitude |w(x)|, and |w|^2 is
what the pair J_1^2 + J_2^2 of QCD-CROSSOVER-KERNELS-REVIEW.md section 3 gives there. This follows |w|^2 in x.

  * Early: T_q, T_r and I = total / (1 + z) are solved as one set of equations (the equations of
    prompts/qcd-consistent-eos/plan-checks/source_integral.py), until each of them has MATCH radians per e-fold.
  * Late: each T is M sin(theta) from its second-order Liouville-Green form, matched there. The group whose
    phase can be stationary, theta_q + theta_r - theta_k, is integrated on a grid with amplitude and phase
    linear in each step; the other three groups give their end-point terms.

    PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python docs/one-loop-planning/source_lateness.py check | shapes | spectra | band | late | doubling | worst

Needs a C compiler, `cc`. Eight processes.
"""

import contextlib
import ctypes
import io
import subprocess
import sys
import tempfile
from functools import lru_cache
from math import exp, expm1, log, pi, sqrt
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

MATCH = 100.0  # radians per e-fold in the slowest of the three factors at the match
PER_RADIAN = 40  # steps of the early solve
START = exp(-7.0)  # T = 1 until the larger of q, r has this p / (aH)
DU, DU_LATE = 4e-4, 3e-4  # the background table, and the late grid, in ln(1 + z)
X_STOP = 3e7  # past this the late grid no longer follows the phase
Z_STOP = 1e4  # above matter-radiation equality, z = 3400
PROCESSES = 8

C_CODE = r"""
#include <math.h>
typedef struct {const double *t; double u0, du; long n; double lk, lq, lr, us;} B;
static void rhs(const B*b, double u, const double*y, double*d){
  double p=(u-b->u0)/b->du; long i=(long)p; if(i<0)i=0; if(i>b->n-2)i=b->n-2; p-=i;
  const double*t=b->t+5*i; double v[5]; for(int j=0;j<5;j++) v[j]=t[j]+p*(t[j+5]-t[j]);
  double lh=v[0], e=v[1], a=v[2], al=v[3], be=v[4];
  double m=3*(1+a)-2*e, g=4-e+3*a, xk=exp(b->lk+u-lh);
  d[0]=y[1]; d[1]=-g*y[1]-(m+a*exp(2*(b->lq+u-lh)))*y[0];
  d[2]=y[3]; d[3]=-g*y[3]-(m+a*exp(2*(b->lr+u-lh)))*y[2];
  double f=al*y[0]*y[2]+be*(y[1]*y[2]+y[3]*y[0]+y[1]*y[3]);
  d[4]=y[5]; d[5]=-(1-e)*y[5]-(xk*xk+e-2)*y[4]-f*exp(u+2*(b->lk-lh)); }
void run(const double*t,double u0,double du,long n,double lk,double lq,double lr,double u,double ub,double*y,double per){
  B b={t,u0,du,n,lk,lq,lr,0}; double top=fmax(lk,fmax(lq,lr)),k1[6],k2[6],k3[6],k4[6],s[6];
  while(u>ub){
    long i=(long)((u-u0)/du); if(i>n-2)i=n-2; if(i<0)i=0;
    double h=1/(per*(exp(top+u-t[5*i])+1)), v=u-h; if(v<ub)v=ub; h=u-v;
    rhs(&b,u,y,k1); for(int j=0;j<6;j++)s[j]=y[j]+h/2*k1[j];
    rhs(&b,u-h/2,s,k2); for(int j=0;j<6;j++)s[j]=y[j]+h/2*k2[j];
    rhs(&b,u-h/2,s,k3); for(int j=0;j<6;j++)s[j]=y[j]+h*k3[j];
    rhs(&b,v,s,k4); for(int j=0;j<6;j++)y[j]+=h/6*(k1[j]+2*k2[j]+2*k3[j]+k4[j]);
    u=v; } }
"""


@lru_cache
def library():
    folder = Path(tempfile.mkdtemp())
    (folder / "c.c").write_text(C_CODE)
    subprocess.run(["cc", "-O3", "-shared", "-fPIC", "-o", str(folder / "c.so"), str(folder / "c.c"), "-lm"], check=True)  # fmt: skip
    D, P = ctypes.c_double, ctypes.POINTER(ctypes.c_double)
    lib = ctypes.CDLL(str(folder / "c.so"))
    lib.run.argtypes = [P, D, D, ctypes.c_long, D, D, D, D, D, P, D]
    lib.run.restype = None
    return lib


def _pointer(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


@lru_cache
def background(name, z_low=250.0):
    """ln(H Mpc), d ln H / d ln(1+z), c_s^2, alpha and beta on a uniform grid of ln(1 + z)."""
    from ComputeTargets.phase_groups import source_coefficients

    u = np.arange(log(z_low), log(3e19), DU)
    if name == "radiation":
        # H = (1 + z)^2 / 1e9 in 1/Mpc, so that k/(aH) = 1e9 k / (1 + z)
        one = np.ones_like(u)
        al, be = source_coefficients(1.0 / 3.0)
        table = np.c_[2 * u - log(1e9), 2 * one, one / 3, al * one, be * one]
        return u, table
    from CosmologyModels.GenericEOS.QCD_Consistent_Cosmology import (
        QCD_Consistent_Cosmology,
    )
    from CosmologyModels.LambdaCDM import LambdaCDM, Planck2018
    from Units import Mpc_units

    units = Mpc_units()
    with contextlib.redirect_stdout(io.StringIO()):
        if name == "LambdaCDM":
            c = LambdaCDM(0, units, Planck2018())
        else:
            c = QCD_Consistent_Cosmology(0, units, Planck2018(), max_z=1e20)
    z = [expm1(v) for v in u]
    lnH = np.log([c.Hubble(v) * units.Mpc for v in z])
    e = np.array([(1 + v) * c.d_lnH_dz(v) for v in z])
    rest = np.array([[c.wPerturbations(v), *source_coefficients(c.wBackground(v))] for v in z])  # fmt: skip
    return u, np.c_[lnH, e, rest]


@lru_cache
def late_tables(name):
    """The same on the late grid, with what the Liouville-Green forms need. Everything runs downwards in u."""
    u, t = background(name)
    v = np.arange(u[0], u[-1], DU_LATE)[::-1]
    lnH, e, a, al, be = (CubicSpline(u, t[:, j])(v) for j in range(5))
    g, m = 4 - e + 3 * a, 3 * (1 + a) - 2 * e
    dg = np.gradient(g, -v)  # d/dN, N = -u
    friction = np.concatenate(([0], np.cumsum((g[1:] + g[:-1]) / 2 * DU_LATE)))
    return dict(u=v, lnH=lnH, a=a, al=al, be=be, g=g, extra=m - g * g / 4 - dg / 2, friction=friction)  # fmt: skip


def _leg(t, s, lp, y, dy):
    """T and dT/dN as complex amplitudes without their phase: T = Im[A e^{i th}], dT/dN = Im[B e^{i th}]; and the rate."""
    rate = np.sqrt(t["a"][s] * np.exp(2 * (lp + t["u"][s] - t["lnH"][s])) + t["extra"][s])  # fmt: skip
    size = np.exp(-(t["friction"][s] - t["friction"][s][0]) / 2) / np.sqrt(rate)
    slope = -t["g"][s] / 2 - np.gradient(np.log(rate), DU_LATE) / 2
    # y = Im w, dy = Im[(slope + i rate) w]  =>  Re w = (dy - slope y) / rate
    w = (dy - slope[0] * y) / rate[0] + 1j * y
    A = w * size / size[0]
    return A, (slope + 1j * rate) * A, rate


def _phase(rate):
    return np.concatenate(([0], np.cumsum((rate[1:] + rate[:-1]) / 2 * DU_LATE)))


def running(name, k, q, r, xs, x_stop=X_STOP, z_stop=Z_STOP):
    """
    w(x) at each x = k/(aH) of xs (nan past the stop), and at the stop. |w| is the envelope of I k^2 [dimensionless].
    """
    u, t = background(name)
    lk, lq, lr = log(k), log(q), log(r)
    lx = lk + u - t[:, 0]  # ln k/(aH), falling with u
    at = lambda v: float(np.interp(-v, -lx, u))
    begin = at(log(START) + lk - max(lq, lr))
    slow = min(lk, min(lq, lr) - log(2.2))  # 1/c_s is at most 2.2 above z = 1e4
    T = late_tables(name)
    first = int(np.searchsorted(-T["u"], -at(log(MATCH) + lk - slow)))
    match = T["u"][first]
    y = np.array([1.0, 0, 1, 0, 0, 0])
    us, out = np.array([at(log(x)) for x in xs]), np.full(len(xs) + 1, np.nan + 0j)
    lib, here = library(), begin
    early = np.where((us >= match) & (us < begin))[0]
    for i in [*early[np.argsort(-us[early])], None]:
        to = match if i is None else us[i]
        lib.run(_pointer(t), u[0], DU, len(u), lk, lq, lr, here, to, _pointer(y), PER_RADIAN)  # fmt: skip
        here = to
        if i is not None:
            out[i] = y[5] / xs[i] + 1j * y[4]
    stop = max(at(log(x_stop)), log(z_stop))
    s = slice(first, max(first + 3, int(np.searchsorted(-T["u"], -stop))))
    X = np.exp(lk + T["u"][s] - T["lnH"][s])
    Aq, Bq, wq = _leg(T, s, lq, y[0], y[1])
    Ar, Br, wr = _leg(T, s, lr, y[2], y[3])
    al, be = T["al"][s], T["be"][s]
    # dw/dN = F e^{-i theta_k} / X with F = -k^2 (1 + z) f / H^2; w carries theta_k = 0 at the match
    front = -np.exp(T["u"][s] + 2 * (lk - T["lnH"][s])) / X
    plus = -front / 4 * (al * Aq * Ar + be * (Aq * Br + Bq * Ar + Bq * Br))
    minus = front / 4 * (al * Aq * Ar.conj() + be * (Aq * Br.conj() + Bq * Ar.conj() + Bq * Br.conj()))  # fmt: skip
    tq, tr, tk = _phase(wq), _phase(wr), _phase(X)
    w = np.full(len(X), y[5] / X[0] + 1j * y[4])
    # the resonant group: amplitude and phase linear over a step
    slow_rate = wq + wr - X
    psi = _phase(slow_rate)
    d = np.diff(psi)
    small = np.abs(d) < 1e-3
    dd = np.where(small, 1.0, d)
    E = np.exp(1j * d)
    i0 = np.where(small, 1 + 1j * d / 2 - d * d / 6, (E - 1) / (1j * dd))
    i1 = np.where(small, 0.5 + 1j * d / 3 - d * d / 8, (E - i0) / (1j * dd))
    step = np.exp(1j * psi[:-1]) * (plus[:-1] * (i0 - i1) + plus[1:] * i1) * DU_LATE
    w[1:] += np.cumsum(step)
    # the other three, by their end points
    for amp, phase, rate in (
        (plus.conj(), -tq - tr - tk, -wq - wr - X),
        (minus, tq - tr - tk, wq - wr - X),
        (minus.conj(), tr - tq - tk, wr - wq - X),
    ):
        end = amp * np.exp(1j * phase) / (1j * rate)
        w += end - end[0]
    lX = np.log(X)
    inside = np.where((us < match) & (us >= T["u"][s][-1]))[0]
    mag = np.interp(np.log(np.asarray(xs)[inside]), lX, np.abs(w)) if len(inside) else []  # fmt: skip
    out[inside] = mag
    out[-1] = np.abs(w[-1])
    return out, X[-1], expm1(T["u"][s][-1])


# -------------------------------------------------------------------------------------- the runs


def _job(job):
    key, args, kwargs = job
    out, x_end, z_end = running(*args, **kwargs)
    return key, np.abs(out), x_end, z_end


def many(jobs):
    names = {j[1][0] for j in jobs}
    with get_context("spawn").Pool(PROCESSES, initializer=_warm, initargs=(sorted(names),)) as pool:  # fmt: skip
        return {k: v for k, *v in pool.imap_unordered(_job, jobs, chunksize=8)}


def _warm(names):
    for n in names:
        late_tables(n)
    library()


def check():
    """Against Kohri and Terada's closed form in radiation, and the direct solver on QCD_Consistent."""
    from ComputeTargets.tests.kohri_terada import I_RD

    print("## Radiation: |w|^2 against Kohri and Terada's eq. (22), from its values at x and x + pi/2")  # fmt: skip
    print("Sigma  Delta |      x = 100      400     1000     1e4     1e5  (relative difference of |w|^2, normalised at x = 1e4)")  # fmt: skip
    xs = [100.0, 400.0, 1e3, 1e4, 1e5]
    worst = 0
    for Sigma, Delta in ((1.05, 0.0), (1.5, 0.3), (1.7, 0), (1.73, 0), (sqrt(3), 0), (sqrt(3), 0.7), (1.735, 0), (1.8, 0.5), (2, 0), (3, 0.9), (8, 0.2)):  # fmt: skip
        q, r = (Sigma + Delta) / 2, (Sigma - Delta) / 2
        got = np.abs(running("radiation", 1.0, q, r, xs, z_stop=251.0, x_stop=2e5)[0][:-1]) ** 2  # fmt: skip
        want = []
        for x in xs:
            # eq. (22) at two times, with the source cut at the first: subtract what falls between
            from scipy.integrate import quad

            from ComputeTargets.tests.kohri_terada import f_RD

            a = x * I_RD(r, q, x)
            extra = quad(lambda y: y * np.sin(x + pi / 2 - y) * f_RD(r, q, y), x, x + pi / 2, epsabs=1e-14)[0]  # fmt: skip
            b = (x + pi / 2) * I_RD(r, q, x + pi / 2) - extra
            want.append(a * a + b * b)
        ratio = got / np.array(want)
        gap = ratio / ratio[3] - 1
        worst = max(worst, np.abs(gap).max())
        print(f"{Sigma:5.3f} {Delta:5.1f} | " + " ".join(f"{g:+9.1e}" for g in gap) + f"   ratio {ratio[3] * 1e18:.6f}")  # fmt: skip
    print(f"largest {worst:.1e}")
    print("\n## QCD_Consistent: the late amplitude [Mpc^2] against the store of qcd-consistent-eos prompt 04 (CERTIFICATION.md Q4)")  # fmt: skip
    a, b, c = 2e6, sqrt(2e6 * 3e8), 3e8
    for k, q, r, A in ((a, a, a, 1.044850e-24), (a, b, b, 1.861612e-26), (a, c, c, 2.572360e-28), (b, a, b, 2.402464e-28), (b, b, b, 5.682691e-28), (b, c, c, 9.676882e-30), (c, a, c, 1.177151e-31), (c, b, c, 1.189172e-31), (c, c, c, 2.402681e-31)):  # fmt: skip
        got, x, z = running("QCD_Consistent", k, q, r, [1e3])
        print(f"  {k:9.3e} {q:9.3e} {r:9.3e}  {abs(got[-1]) / k**2:.6e}  ln ratio {log(abs(got[-1]) / k**2 / A):+.1e}   (at x = {x:.1e}, z = {z:.1e})")  # fmt: skip
    print("\n## QCD_Consistent, q = r = k: the running amplitude against the direct solution's (measure_source.txt)")  # fmt: skip
    xs = [80.0, 120.0, 200.0, 500.0, 1e3, 1e4]
    for k, A in ((1e5, (7.405e-21, 7.279e-21, 7.247e-21, 7.255e-21, 7.259e-21, 7.259e-21)), (3e8, (2.130e-31, 2.605e-31, 2.500e-31, 2.403e-31, 2.402e-31, 2.403e-31))):  # fmt: skip
        got = np.abs(running("QCD_Consistent", k, k, k, xs)[0][:-1]) / k**2
        print(f"  {k:.0e} " + " ".join(f"x={x:g}: {log(g / v):+.1e}" for x, g, v in zip(xs, got, A)))  # fmt: skip


XS = [100.0, 200.0, 400.0, 1e3, 2e3, 4e3, 1e4, 2e4, 4e4, 1e5, 2e5, 4e5, 1e6, 2e6, 4e6, 1e7]  # fmt: skip
KS = (1e3, 1e4, 1e5, 2e6, 3e7, 3e8)
MODELS = ("LambdaCDM", "QCD_Consistent")
R3 = sqrt(3)


def lateness(curve, final, eps):
    """The first x of XS from which |w|^2 or P_h stays within eps of its final value; nan where not reached."""
    good = np.abs(np.asarray(curve) / final - 1) <= eps
    good |= np.isnan(curve)
    n = len(good) - int(np.argmin(good[::-1])) if not good.all() else 0
    return XS[n] if n < len(XS) and not np.isnan(curve[n]) else np.nan


def z_of(name, k, x):
    u, t = background(name)
    return expm1(np.interp(-log(x), -(log(k) + u - t[:, 0]), u)) if x == x else np.nan


SHOWN = (200.0, 400.0, 1e3, 2e3, 4e3, 1e4, 4e4, 1e5, 1e6)
HEAD = " ".join(f"{x:7.0e}" for x in SHOWN) + " |  x(1%)   z(1%)"


def table_line(name, k, label, curve, final):
    x = lateness(curve, final, 1e-2)
    some = [curve[XS.index(v)] / final for v in SHOWN]
    print(f"{label} | " + " ".join(f"{v:7.4f}" for v in some) + f" | {x:6.0e} {z_of(name, k, x):7.1e}")  # fmt: skip


def shapes():
    """One triangle at a time, which is also a monochromatic spectrum: q = r = k_*, Sigma = 2 k_*/k."""
    S = (1.2, 1.6, 1.7, 1.72, 1.73, 1.732, R3, 1.7321, 1.7325, 1.735, 1.75, 1.8, 1.9, 2.0, 2.1, 2.2, 3.0, 6.0)  # fmt: skip
    R = many([((m, k, s), (m, k, k * s / 2, k * s / 2, XS), {}) for m in MODELS for k in KS for s in S])  # fmt: skip
    for m in MODELS:
        for k in KS:
            x, z = R[m, k, S[0]][1:]
            print(f"\n## {m}, k = {k:.0e}/Mpc, q = r: |w|^2 at x = k/(aH) over its value at the stop, x = {x:.1e}, z = {z:.1e}")  # fmt: skip
            print("  Sigma | " + HEAD)
            for s in S:
                w = R[m, k, s][0] ** 2
                table_line(m, k, f"{s:7.4f}", w[:-1], w[-1])


def nodes(fine=1):
    """
    (Sigma, Delta, weight) for the whole triangle region, graded into Sigma = sqrt 3. Contributions from separate
    crossings interfere with a phase that turns quickly with Sigma and hardly with Delta, so each Delta has
    Sigma panels of its own: the interference then averages out instead of being sampled at one set of phases.
    """
    x, w = np.polynomial.legendre.leggauss(6)
    y, h = np.polynomial.legendre.leggauss(5)
    D, out = [], []
    for a, b in ((0, 0.12), (0.12, 0.4), (0.4, 1)):
        D.extend(zip((a + b) / 2 + (b - a) / 2 * y, (b - a) / 2 * h))
    for j, (d, wd) in enumerate(D):
        for edges, sign in (
            (np.linspace(log(1e-7), log(0.02), (14 * fine) + j), 1),
            (np.linspace(log(1e-7), log(0.02), (14 * fine) + j), -1),
            (np.log(np.linspace(0.02, R3 - 1, 12 * fine)), -1),
            (np.log(np.linspace(0.02, 0.6, 30 * fine + j)), 1),
            (np.linspace(log(0.6), log(60), 16 * fine), 1),
        ):
            for a, b in zip(edges, edges[1:]):
                v = np.exp((a + b) / 2 + (b - a) / 2 * x)
                out.extend(zip(R3 + sign * v, [d] * 6, (b - a) / 2 * w * v * wd))
    return np.array(out)


def bump(k_star, sigma):
    return lambda p: np.exp(-(np.log(p / k_star) ** 2) / (2 * sigma**2)) / (sqrt(2 * pi) * sigma)  # fmt: skip


def spectrum(N, k, W, P):
    """P_h k^... (x) = 4 int dSigma dDelta [(Sigma^2 - 1)(1 - Delta^2) / (Sigma^2 - Delta^2)]^2 P(q) P(r) |w|^2 / 2."""
    S, D, w = N.T
    shape = (S * S - 1) * (1 - D * D) / (S * S - D * D)
    weight = 2 * w * shape**2 * P(k * (S + D) / 2) * P(k * (S - D) / 2)
    return weight @ np.where(np.isnan(W).any(axis=0), np.nan, np.nan_to_num(W)) ** 2


def kernels(m, k, N, pool, **kw):
    jobs = [(i, (m, k, k * (S + D) / 2, k * (S - D) / 2, XS), kw) for i, (S, D, _) in enumerate(N)]  # fmt: skip
    got = {j[0]: j[1:] for j in pool.imap_unordered(_job, jobs, chunksize=32)}
    return np.array([got[i][0] for i in range(len(N))]), got[0][1:]


def spectra():
    flat = lambda p: np.ones_like(p)
    N = nodes(2)
    pool = get_context("spawn").Pool(PROCESSES, initializer=_warm, initargs=(("radiation", *MODELS),))  # fmt: skip
    W, _ = kernels("radiation", 1.0, N, pool, z_stop=251.0, x_stop=3e6)
    v = spectrum(N, 1.0, W, flat) * 1e18 * (8 / 9) ** 2
    print(f"{len(N)} triangles for each k. Radiation, flat spectrum: x^2 P_h = {v[2]:.3f} at x = 400 and {v[-1]:.3f} at the stop; ACCURACY-COMPARISON.md section 2 has 19.494 and 19.748")  # fmt: skip
    for m in MODELS:
        for k in KS:
            W, (x, z) = kernels(m, k, N, pool)
            print(f"\n## {m}, k = {k:.0e}/Mpc: P_h(k) with the time integral stopped at x = k/(aH), over its value at x = {x:.1e}, z = {z:.1e}")  # fmt: skip
            print(" " * 34 + " | " + HEAD)
            v = spectrum(N, k, W, flat)
            table_line(m, k, f"{'flat':34s}", v[:-1], v[-1])
            for sigma in (1.0, 0.5, 0.1):
                for name, ratio in (("k = 0.3 k_*", 0.3), ("k = k_*", 1.0), ("k = 2 k_*/sqrt 3", 2 / R3), ("k = 1.6 k_*", 1.6)):  # fmt: skip
                    v = spectrum(N, k, W, bump(k / ratio, sigma))
                    table_line(m, k, f"lognormal {sigma:4g}, {name:18s}", v[:-1], v[-1])
            # narrow bumps on the resonance: nodes of their own
            for sigma in (1e-2, 1e-3, 1e-4):
                M = narrow(sigma)
                Wn, _ = kernels(m, k, M, pool)
                v = spectrum(M, k, Wn, bump(k * R3 / 2, sigma))
                table_line(m, k, f"lognormal {sigma:4g}, {'k = 2 k_*/sqrt 3':18s}", v[:-1], v[-1])  # fmt: skip
            sys.stdout.flush()


def narrow(sigma):
    """Nodes for a bump of width sigma centred on q = r = sqrt(3) k / 2, staggered as in nodes()."""
    x, w = np.polynomial.legendre.leggauss(6)
    y, h = np.polynomial.legendre.leggauss(8)
    top, out = 6 * sigma * R3, []
    half = min(1, top) / 2
    for j, (d, wd) in enumerate(zip(half * (1 + y), half * h)):
        edges = np.linspace(log(min(1e-7, sigma * 1e-3)), log(top), 30 + j)
        for a, b in zip(edges, edges[1:]):
            v = np.exp((a + b) / 2 + (b - a) / 2 * x)
            for sign in (1, -1):
                out.extend(zip(R3 + sign * v, [d] * 6, (b - a) / 2 * w * v * wd))
    return np.array(out)


def band():
    """Narrow bumps on QCD_Consistent with 2 k_*/k across the band of resonant Sigma, 1.72 to 2.16."""
    x, w = np.polynomial.legendre.leggauss(6)
    y, h = np.polynomial.legendre.leggauss(8)
    pool = get_context("spawn").Pool(PROCESSES, initializer=_warm, initargs=(MODELS[1:],))  # fmt: skip
    for k in (1e5, 2e6, 3e7, 3e8):
        print(f"\n## QCD_Consistent, k = {k:.0e}/Mpc: P_h(k) with the time integral stopped at x, over its value at the stop")  # fmt: skip
        print("  sigma  2 k_*/k | " + HEAD)
        for sigma in (1e-2, 1e-3):
            for centre in (1.72, 1.74, 1.76, 1.8, 1.9, 2.0):
                top, out = 6 * sigma * centre, []
                for j, (d, wd) in enumerate(zip(top * (1 + y) / 2, top / 2 * h)):
                    edges = np.linspace(centre - top, centre + top, 24 + j)
                    for a, b in zip(edges, edges[1:]):
                        v = (a + b) / 2 + (b - a) / 2 * x
                        out.extend(zip(v, [d] * 6, (b - a) / 2 * w * wd))
                N = np.array(out)
                W, _ = kernels("QCD_Consistent", k, N, pool)
                v = spectrum(N, k, W, bump(k * centre / 2, sigma))
                table_line("QCD_Consistent", k, f"{sigma:7.0e} {centre:7.2f} ", v[:-1], v[-1])  # fmt: skip
        sys.stdout.flush()


def doubling():
    """The same momentum integral on two sets of nodes, against the time at which the source integral stops."""
    flat = lambda p: np.ones_like(p)
    pool = get_context("spawn").Pool(PROCESSES, initializer=_warm, initargs=(MODELS,))  # fmt: skip
    print("P_h for a flat spectrum on the second set of nodes over the first, less one")
    print(" " * 29 + " | " + " ".join(f"{x:8.0e}" for x in SHOWN))
    for m, k in (("LambdaCDM", 1e5), ("QCD_Consistent", 2e6), ("QCD_Consistent", 3e8)):  # fmt: skip
        got = []
        for fine in (1, 2):
            N = nodes(fine)
            got.append((len(N), spectrum(N, k, kernels(m, k, N, pool)[0], flat)))
        (n1, a), (n2, b) = got
        gap = [b[XS.index(x)] / a[XS.index(x)] - 1 for x in SHOWN]
        print(f"{m:14s} {k:.0e} {n1}, {n2} | " + " ".join(f"{g:+8.1e}" for g in gap))  # fmt: skip


def worst():
    """The other outputs, reduced: the largest |P_h(x) / final - 1| by width, and how a two-time check does."""
    folder = Path(__file__).parent / "lateness"
    rows = []
    for name in ("spectra", "band"):
        for line in (folder / f"{name}.txt").read_text().splitlines():
            if line.startswith("## "):
                model, k = line[3:].split(", k = ")
                k = float(k.split("/")[0])
            elif "|" in line and not line.lstrip().startswith(("2e+02", "|", "sigma")):
                label, values = line.split("|")[:2]
                words = label.replace(",", "").split()
                sigma = np.inf if words[0] == "flat" else float(words[1] if words[0] == "lognormal" else words[0])  # fmt: skip
                rows.append((model, k, sigma, " ".join(words), np.array(values.split(), dtype=float)))  # fmt: skip
    print(
        "## Largest |P_h(x) / final - 1| over every k and every placement of the bump"
    )
    print("model           sigma  rows | " + " ".join(f"{x:7.0e}" for x in SHOWN))
    for m in MODELS:
        for sigma in sorted({r[2] for r in rows}, reverse=True):
            mine = [r for r in rows if r[0] == m and r[2] == sigma]
            v = np.nanmax([np.abs(r[4] - 1) for r in mine], axis=0)
            print(f"{m:14s} {sigma:6g} {len(mine):5d} | " + " ".join(f"{a:7.4f}" for a in v))  # fmt: skip
    print("\n## A two-time check: P_h changes by less than 0.5 % from one column to the next, yet is off by more than 1 %")  # fmt: skip
    tried = 0
    for m, k, sigma, label, v in rows:
        for i in range(1, len(v)):
            if v[i] == v[i] and abs(v[i] / v[i - 1] - 1) < 5e-3:
                tried += 1
                if abs(v[i] - 1) > 1e-2:
                    print(f"  {m}, k = {k:.0e}, {label}: from x = {SHOWN[i - 1]:.0e} to {SHOWN[i]:.0e} at {v[i]:.4f}")  # fmt: skip
    print(f"  of {tried} pairs of columns that pass the check")


def late():
    """
    Too late: the direct solve, which keeps every term, carried through matter-radiation equality. |w|^2 over its
    value at z = 3e4, with the largest and smallest over one period, beside the growth of the non-oscillating part.
    """
    zs = (1e5, 3e4, 1e4, 5e3, 3.4e3, 2e3, 1e3, 500.0, 300.0)
    for m in MODELS:
        print(f"\n## {m}, q = r: |w|^2 over its mean at z = 3e4: smallest and largest over a period of G, at z = " + ", ".join(f"{z:g}" for z in zs))  # fmt: skip
        u, t = background(m)
        for k, S in ((1e3, 1.2), (1e3, 2.0), (1e3, 3.0), (1e3, 10.0), (1e4, 1.2), (1e4, 3.0)):  # fmt: skip
            x0 = [exp(np.interp(log(1 + z), u, log(k) + u - t[:, 0])) for z in zs]
            xs = np.array([x + p for x in x0 for p in np.linspace(0, pi, 13)])
            w = _direct(m, k, k * S / 2, k * S / 2, xs).reshape(len(zs), 13) ** 2
            w /= w[1].mean()
            print(f"  k = {k:.0e}, Sigma = {S:4.1f} | " + " | ".join(f"{a.min():6.3f} {a.max():6.3f}" for a in w))  # fmt: skip


def _direct(name, k, q, r, xs):
    u, t = background(name)
    lx = log(k) + u - t[:, 0]
    y = np.array([1.0, 0, 1, 0, 0, 0])
    here = float(np.interp(-(log(START) + log(k / q)), -lx, u))
    out = []
    for x in xs:
        to = float(np.interp(-log(x), -lx, u))
        library().run(_pointer(t), u[0], DU, len(u), log(k), log(q), log(r), here, to, _pointer(y), PER_RADIAN)  # fmt: skip
        here = to
        out.append(np.hypot(y[5] / x, y[4]))
    return np.array(out)


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
