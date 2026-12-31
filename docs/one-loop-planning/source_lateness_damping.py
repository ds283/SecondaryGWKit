"""
What damping of the scalar modes does to the scan of source_lateness.py. A test, not a model. No Ray, no store.

The transfer function of momentum p gets a friction term 2 p^2 dD/dN, N = -ln(1 + z), so that its oscillation falls as
exp(-p^2 D): D = 1/k_D^2 is the square of the diffusion length. The tensor equation is not changed.

  * Neutrinos: k_D = 5e4 (T/MeV)^2.7 /Mpc before they decouple, then 1e5 /Mpc (Jeong, Pradler, Chluba and
    Kamionkowski, arXiv:1403.3697), joined smoothly.
  * Photons: k_D = 4.06e-6 (1 + z)^1.5 /Mpc, the radiation-era diffusion length with the electrons of the baryons only.
  * T(z) is QCD_Consistent's.

What it leaves out: the anisotropic stress that the same viscosity gives, free-streaming neutrinos (every k that enters
after they decouple), and the breakdown of diffusion once the mean free path passes the wavelength.

    PYTHONPATH=. OMP_NUM_THREADS=1 ./venv/bin/python docs/one-loop-planning/source_lateness_damping.py check | spectra | ripple | panels

Outputs in lateness/: damping-check.txt, damping.txt, damping-ripple.txt, damping-panels.txt.

Needs a C compiler, `cc`. Eight processes.
"""

import contextlib
import ctypes
import io
import subprocess
import sys
import tempfile
import time
from functools import lru_cache
from math import exp, expm1, log
from multiprocessing import get_context
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

sys.path.insert(0, str(Path(__file__).parent))
import source_lateness as L

K_NU, POWER, K_PLATEAU = (
    5e4,
    2.7,
    1e5,
)  # arXiv:1403.3697: k_D [1/Mpc] at 1 MeV, its power of T, and after decoupling
K_GAMMA = 4.06e-6  # photons: k_D = K_GAMMA (1 + z)^1.5 [1/Mpc]
DEAD = 60.0  # a leg with p^2 D above this is zero

C_CODE = r"""
#include <math.h>
typedef struct {const double *t; double u0, du; long n; double lk, lq, lr, q2, r2;} B;
static void row(const B*b, double u, double*v){
  double p=(u-b->u0)/b->du; long i=(long)p; if(i<0)i=0; if(i>b->n-2)i=b->n-2; p-=i;
  const double*t=b->t+7*i; for(int j=0;j<7;j++) v[j]=t[j]+p*(t[j+7]-t[j]); }
static void rhs(const B*b, double u, const double*y, double*d){
  double v[7]; row(b,u,v);
  double lh=v[0], e=v[1], a=v[2], al=v[3], be=v[4];
  double m=3*(1+a)-2*e, g=4-e+3*a, xk=exp(b->lk+u-lh);
  double gq=g+2*b->q2*v[6], gr=g+2*b->r2*v[6];
  d[0]=y[1]; d[1]=-gq*y[1]-(m+a*exp(2*(b->lq+u-lh)))*y[0];
  d[2]=y[3]; d[3]=-gr*y[3]-(m+a*exp(2*(b->lr+u-lh)))*y[2];
  double f=al*y[0]*y[2]+be*(y[1]*y[2]+y[3]*y[0]+y[1]*y[3]);
  d[4]=y[5]; d[5]=-(1-e)*y[5]-(xk*xk+e-2)*y[4]-f*exp(u+2*(b->lk-lh)); }
void run(const double*t,double u0,double du,long n,double lk,double lq,double lr,double on,double dead,double u,double ub,double*y,double per){
  B b={t,u0,du,n,lk,lq,lr,on*exp(2*lq),on*exp(2*lr)}; double top=fmax(lk,fmax(lq,lr)),k1[6],k2[6],k3[6],k4[6],s[6],w[7];
  while(u>ub){
    long i=(long)((u-u0)/du); if(i>n-2)i=n-2; if(i<0)i=0;
    double h=1/(per*(exp(top+u-t[7*i])+1)), v=u-h; if(v<ub)v=ub; h=u-v;
    rhs(&b,u,y,k1); for(int j=0;j<6;j++)s[j]=y[j]+h/2*k1[j];
    rhs(&b,u-h/2,s,k2); for(int j=0;j<6;j++)s[j]=y[j]+h/2*k2[j];
    rhs(&b,u-h/2,s,k3); for(int j=0;j<6;j++)s[j]=y[j]+h*k3[j];
    rhs(&b,v,s,k4); for(int j=0;j<6;j++)y[j]+=h/6*(k1[j]+2*k2[j]+2*k3[j]+k4[j]);
    u=v;
    if(on>0){ row(&b,u,w); if(b.q2*w[5]>dead){y[0]=0;y[1]=0;} if(b.r2*w[5]>dead){y[2]=0;y[3]=0;} } } }
"""


@lru_cache
def library():
    folder = Path(tempfile.mkdtemp())
    (folder / "c.c").write_text(C_CODE)
    subprocess.run(["cc", "-O3", "-shared", "-fPIC", "-o", str(folder / "c.so"), str(folder / "c.c"), "-lm"], check=True)  # fmt: skip
    D, P = ctypes.c_double, ctypes.POINTER(ctypes.c_double)
    lib = ctypes.CDLL(str(folder / "c.so"))
    lib.run.argtypes = [P, D, D, ctypes.c_long, D, D, D, D, D, D, D, P, D]
    lib.run.restype = None
    return lib


@lru_cache
def temperature():
    """ln(T / MeV) on QCD_Consistent as a spline in u = ln(1 + z)."""
    from CosmologyModels.GenericEOS.QCD_Consistent_Cosmology import (
        QCD_Consistent_Cosmology,
    )
    from CosmologyModels.LambdaCDM import Planck2018
    from Units import Mpc_units

    units = Mpc_units()
    with contextlib.redirect_stdout(io.StringIO()):
        c = QCD_Consistent_Cosmology(0, units, Planck2018(), max_z=1e20)
    u = np.arange(log(250.0) - 0.01, log(3e19) + 0.01, 0.005)
    return CubicSpline(u, np.log([c._rho_fluid(expm1(v))["T"] / units.MeV for v in u]))  # fmt: skip


def diffusion(u):
    """D = 1/k_D^2 [Mpc^2] and dD/dN, N = -u, at u = ln(1 + z)."""
    lnT = temperature()
    s = K_NU**-2 * np.exp(-2 * POWER * lnT(u))
    ds = 2 * POWER * s * lnT(u, 1)
    root = np.sqrt(1 + (s * K_PLATEAU**2) ** 2)
    photons = K_GAMMA**-2 * np.exp(-3 * np.asarray(u))
    return s / root + photons, ds / root**3 + 3 * photons


@lru_cache
def background(name):
    u, t = L.background(name)
    return u, np.ascontiguousarray(np.c_[t, *diffusion(u)])


@lru_cache
def late_tables(name):
    T = dict(L.late_tables(name))
    T["D"], T["dD"] = diffusion(T["u"])
    return T


def _leg(t, s, lp, y, dy, on):
    """source_lateness._leg with the friction of this momentum; the same values when `on` is 0."""
    p2 = on * exp(2 * lp)
    alive = p2 * t["D"][s] <= DEAD
    gam = np.where(alive, 2 * p2 * t["dD"][s], 0.0)
    extra = t["extra"][s] - (2 * t["g"][s] * gam + gam * gam) / 4 - np.gradient(gam, L.DU_LATE) / 2  # fmt: skip
    rate = np.sqrt(np.maximum(t["a"][s] * np.exp(2 * (lp + t["u"][s] - t["lnH"][s])) + extra, 1e-12))  # fmt: skip
    fall = np.where(alive, np.exp(-p2 * (t["D"][s] - t["D"][s][0])), 0.0)
    size = np.exp(-(t["friction"][s] - t["friction"][s][0]) / 2) / np.sqrt(rate) * fall
    slope = -(t["g"][s] + gam) / 2 - np.gradient(np.log(rate), L.DU_LATE) / 2
    w = (dy - slope[0] * y) / rate[0] + 1j * y
    A = w * size / size[0] if alive[0] else np.zeros(len(rate), dtype=complex)
    return A, (slope + 1j * rate) * A, rate


def running(name, k, q, r, xs, on=1.0, x_stop=L.X_STOP, z_stop=L.Z_STOP):
    """source_lateness.running, with the damping on or off."""
    u, t = background(name)
    lk, lq, lr = log(k), log(q), log(r)
    lx = lk + u - t[:, 0]
    at = lambda v: float(np.interp(-v, -lx, u))
    begin = at(log(L.START) + lk - max(lq, lr))
    slow = min(lk, min(lq, lr) - log(2.2))
    T = late_tables(name)
    first = int(np.searchsorted(-T["u"], -at(log(L.MATCH) + lk - slow)))
    match = T["u"][first]
    y = np.array([1.0, 0, 1, 0, 0, 0])
    us, out = np.array([at(log(x)) for x in xs]), np.full(len(xs) + 1, np.nan + 0j)
    lib, here = library(), begin
    early = np.where((us >= match) & (us < begin))[0]
    for i in [*early[np.argsort(-us[early])], None]:
        to = match if i is None else us[i]
        lib.run(L._pointer(t), u[0], L.DU, len(u), lk, lq, lr, on, DEAD, here, to, L._pointer(y), L.PER_RADIAN)  # fmt: skip
        here = to
        if i is not None:
            out[i] = y[5] / xs[i] + 1j * y[4]
    stop = max(at(log(x_stop)), log(z_stop))
    s = slice(first, max(first + 3, int(np.searchsorted(-T["u"], -stop))))
    X = np.exp(lk + T["u"][s] - T["lnH"][s])
    Aq, Bq, wq = _leg(T, s, lq, y[0], y[1], on)
    Ar, Br, wr = _leg(T, s, lr, y[2], y[3], on)
    al, be = T["al"][s], T["be"][s]
    front = -np.exp(T["u"][s] + 2 * (lk - T["lnH"][s])) / X
    plus = -front / 4 * (al * Aq * Ar + be * (Aq * Br + Bq * Ar + Bq * Br))
    minus = front / 4 * (al * Aq * Ar.conj() + be * (Aq * Br.conj() + Bq * Ar.conj() + Bq * Br.conj()))  # fmt: skip
    tq, tr, tk = L._phase(wq), L._phase(wr), L._phase(X)
    w = np.full(len(X), y[5] / X[0] + 1j * y[4])
    psi = L._phase(wq + wr - X)
    d = np.diff(psi)
    small = np.abs(d) < 1e-3
    dd = np.where(small, 1.0, d)
    E = np.exp(1j * d)
    i0 = np.where(small, 1 + 1j * d / 2 - d * d / 6, (E - 1) / (1j * dd))
    i1 = np.where(small, 0.5 + 1j * d / 3 - d * d / 8, (E - i0) / (1j * dd))
    step = np.exp(1j * psi[:-1]) * (plus[:-1] * (i0 - i1) + plus[1:] * i1) * L.DU_LATE
    w[1:] += np.cumsum(step)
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


def _direct(name, k, q, r, xs, on):
    """Every term by the direct solve, as source_lateness._direct; also T_q and its slope at the last x."""
    u, t = background(name)
    lx = log(k) + u - t[:, 0]
    y = np.array([1.0, 0, 1, 0, 0, 0])
    here = float(np.interp(-(log(L.START) + log(k / max(q, r))), -lx, u))
    out = []
    for x in xs:
        to = float(np.interp(-log(x), -lx, u))
        library().run(L._pointer(t), u[0], L.DU, len(u), log(k), log(q), log(r), on, DEAD, here, to, L._pointer(y), L.PER_RADIAN)  # fmt: skip
        here = to
        out.append(np.hypot(y[5] / x, y[4]))
    return np.array(out), y.copy(), here


# -------------------------------------------------------------------------------------- the runs

KS = L.KS
XS = L.XS
SHOWN = (100.0, 400.0, 1e3, 4e3, 1e4, 1e5, 1e6)


def _job(job):
    key, args, kwargs = job
    out, x_end, z_end = running(*args, **kwargs)
    return key, np.abs(out), x_end, z_end


def _warm(names):
    for n in names:
        late_tables(n)
        background(n)
    library()


def kernels(m, k, N, pool, on):
    jobs = [(i, (m, k, k * (S + D) / 2, k * (S - D) / 2, XS), {"on": on}) for i, (S, D, _) in enumerate(N)]  # fmt: skip
    got = {j[0]: j[1:] for j in pool.imap_unordered(_job, jobs, chunksize=32)}
    return np.array([got[i][0] for i in range(len(N))]), got[0][1:]


def z_where(p):
    """The redshift at which p^2 D = 1, its temperature [MeV], and p/(aH) there."""
    u, t = background("QCD_Consistent")
    i = int(np.argmax(p * p * t[::-1, 5] >= 1))
    v = u[::-1][i]
    return expm1(v), exp(float(temperature()(v))), exp(log(p) + v - t[::-1, 0][i])


def check():
    print("## Where p^2 D = 1 on QCD_Consistent")
    for p in (1e3, 1e4, 1e5, 3e5, 2e6, 3e7, 3e8, 1e10):
        z, T, x = z_where(p)
        u, t = background("QCD_Consistent")
        print(f"  p = {p:.0e}/Mpc: z = {z:.2e}, T = {T:.3g} MeV, p/(aH) = {x:.3g}; p^2 D at z = 1e4: {p * p * np.interp(log(1e4), u, t[:, 5]):.3g}")  # fmt: skip

    print("\n## With the damping off, this script against source_lateness.py: largest relative difference of |w|")  # fmt: skip
    worst = 0.0
    for m, k, S, D in (("QCD_Consistent", 2e6, 1.75, 0.0), ("QCD_Consistent", 3e8, 2.0, 0.4), ("LambdaCDM", 1e4, 1.2, 0.0), ("QCD_Consistent", 1e5, 8.0, 0.9)):  # fmt: skip
        q, r = k * (S + D) / 2, k * (S - D) / 2
        a, b = L.running(m, k, q, r, XS)[0], running(m, k, q, r, XS, on=0.0)[0]
        ok = ~np.isnan(a)
        worst = max(worst, np.abs(np.abs(b[ok]) / np.abs(a[ok]) - 1).max())
    print(f"  {worst:.1e}")

    print("\n## The transfer function alone: its envelope with the damping over that without, against exp(-p^2 [D - D_start])")  # fmt: skip
    u, t = background("QCD_Consistent")
    for p in (1.5e5, 3e5, 1e6):
        for x in (30.0, 100.0, 300.0):
            env = []
            for on in (0.0, 1.0):
                _, y, here = _direct("QCD_Consistent", p, p, p, [x], on)
                rate = sqrt_rate(t, u, here, p)
                env.append(np.hypot(y[0], y[1] / rate))
            D0 = np.interp(float(np.interp(-(log(L.START)), -(log(p) + u - t[:, 0]), u)), u, t[:, 5])  # fmt: skip
            want = exp(-p * p * (np.interp(here, u, t[:, 5]) - D0))
            print(f"  p = {p:.1e}, p/(aH) = {x:5.0f}: {env[1] / env[0]:.5e} against {want:.5e}")  # fmt: skip

    print("\n## The late form against the direct solve, damping on: |w| at x, late over direct, less one")  # fmt: skip
    xs = [200.0, 500.0, 1e3, 3e3]
    for k, S, D in ((3e5, 2.0, 0.0), (3e5, 1.75, 0.3), (2e6, 2.0, 0.0), (2e6, 1.75, 0.0), (2e6, 1.2, 0.5), (3e7, 1.75, 0.0), (1e4, 1.8, 0.0)):  # fmt: skip
        q, r = k * (S + D) / 2, k * (S - D) / 2
        for on in (0.0, 1.0):
            a = np.abs(running("QCD_Consistent", k, q, r, xs, on=on)[0][:-1])
            b = _direct("QCD_Consistent", k, q, r, xs, on)[0]
            print(f"  k = {k:.0e}, Sigma = {S}, Delta = {D}, damping {'on ' if on else 'off'}: " + " ".join(f"{g:+8.1e}" for g in a / b - 1))  # fmt: skip


def sqrt_rate(t, u, here, p):
    row = [np.interp(here, u, t[:, j]) for j in range(7)]
    return np.sqrt(row[2]) * exp(log(p) + here - row[0])


def _line(label, k, off, on):
    """The damped final value over the undamped, and where each curve comes within 1 % and 0.1 % of its own end."""
    ratio = on[-1] / off[-1]
    late = [L.lateness(c[:-1], c[-1], e) for c in (off, on) for e in (1e-2, 1e-3)]
    some = [on[XS.index(v)] / on[-1] for v in SHOWN]
    print(f"{label} | {ratio:8.4f} | " + " ".join(f"{v:7.0e}" for v in late) + " | " + " ".join(f"{v:7.4f}" for v in some))  # fmt: skip


def spectra():
    flat = lambda p: np.ones_like(p)
    N = L.nodes(1)
    m = "QCD_Consistent"
    pool = get_context("spawn").Pool(L.PROCESSES, initializer=_warm, initargs=((m,),))
    print(f"{len(N)} triangles for each k. QCD_Consistent. P_h with the damping over P_h without, both at the stop;")  # fmt: skip
    print("then the x = k/(aH) from which P_h stays within 1 % and 0.1 % of its own final value, without and with;")  # fmt: skip
    print("then the damped P_h(x) over its final value.")
    head = f"{'':36s} | damped/un | {'un 1%':>7s} {'un .1%':>7s} {'d 1%':>7s} {'d .1%':>7s} | " + " ".join(f"{x:7.0e}" for x in SHOWN)  # fmt: skip
    for k in KS:
        start = time.time()
        W0, (x, z) = kernels(m, k, N, pool, 0.0)
        W1, _ = kernels(m, k, N, pool, 1.0)
        zd, Td, xd = z_where(k)
        print(f"\n## k = {k:.0e}/Mpc, stopped at x = {x:.1e}, z = {z:.1e}; k^2 D = 1 at x = {xd:.3g}, T = {Td:.3g} MeV")  # fmt: skip
        print(head)
        _line(f"{'flat':36s}", k, L.spectrum(N, k, W0, flat), L.spectrum(N, k, W1, flat))  # fmt: skip
        for sigma in (0.5, 0.1):
            for name, ratio in (("k = 0.3 k_*", 0.3), ("k = k_*", 1.0), ("k = 2 k_*/sqrt 3", 2 / L.R3), ("k = 1.6 k_*", 1.6)):  # fmt: skip
                P = L.bump(k / ratio, sigma)
                _line(f"lognormal {sigma:5g}, {name:18s}", k, L.spectrum(N, k, W0, P), L.spectrum(N, k, W1, P))  # fmt: skip
        for sigma in (1e-2, 1e-3):
            M = L.narrow(sigma)
            V0, _ = kernels(m, k, M, pool, 0.0)
            V1, _ = kernels(m, k, M, pool, 1.0)
            P = L.bump(k * L.R3 / 2, sigma)
            _line(f"lognormal {sigma:5g}, {'k = 2 k_*/sqrt 3':18s}", k, L.spectrum(M, k, V0, P), L.spectrum(M, k, V1, P))  # fmt: skip
        print(f"  {time.time() - start:.0f} s")
        sys.stdout.flush()


def ripple():
    """|w|^2 at the stop along q = r, across the band: how much it ripples about a smooth curve, without and with."""
    m = "QCD_Consistent"
    pool = get_context("spawn").Pool(L.PROCESSES, initializer=_warm, initargs=((m,),))
    print("QCD_Consistent, q = r, |w|^2 at the stop: rms about a cubic in Sigma, and how often it crosses the cubic")  # fmt: skip
    for k, a, b in ((2e6, 1.74, 1.80), (3e7, 1.74, 1.80), (3e7, 1.75, 1.752), (3e8, 1.74, 1.80), (3e8, 1.75, 1.7506), (3e8, 1.90, 2.10), (2e6, 1.90, 2.10)):  # fmt: skip
        S = np.linspace(a, b, 241)
        N = np.c_[S, 0 * S, 0 * S]
        row = []
        for on in (0.0, 1.0):
            v = kernels(m, k, N, pool, on)[0][:, -1] ** 2
            fit = np.polyval(np.polyfit(S - a, v, 3), S - a)
            res = v / fit - 1
            row.append(f"rms {np.sqrt(np.mean(res**2)):.4f}, crossings {int(np.sum(res[1:] * res[:-1] < 0)):3d}, mean {v.mean():.3e}")  # fmt: skip
        print(f"  k = {k:.0e}, Sigma {a} to {b}: undamped {row[0]} | damped {row[1]}")
        sys.stdout.flush()


def _damped(*args, **kwargs):
    return running(*args, on=1.0, **kwargs)


def _panel_setup(names):
    """In a worker: source_lateness_panels' own setup, then its kernels take the damped integral."""
    import source_lateness_panels as P

    P.setup(names)
    _warm(names)
    L.running = _damped


def panels():
    """source_lateness_panels.py's test of panels in (Sigma, Delta), unchanged but for the damping."""
    import source_lateness_panels as P

    P.setup = _panel_setup
    for k, x in ((2e6, 1e5), (3e7, 1e6), (3e8, 1e6)):
        P.kernel(k, x, 1e-3, 60000)


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
