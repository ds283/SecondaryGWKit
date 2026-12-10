"""levin-phase-floor 09, laptop orchestrator's re-run (note §A.3 item 7): two C-ref references repeated by a rule of the
orchestrator's own. The agent's nq_replay_09.work is run unchanged on a spec of two C-ref units (ck_setup.py), with one
addition: its module-level gl_reference (the agent's R2) is wrapped so that, on the same integrand object, over the same
[a, b], after the agent's R1 and R2, the orchestrator's rule also runs; its result is stored under R2["ck_cc"]. Writes
only into the spec's out_dir (var/levin-phase-floor-09/orchestrator_check/cref/).

The orchestrator's rule, independent of R1 (QUADPACK) and R2 (Gauss-Legendre, 32 nodes, 2^j panels): composite
Clenshaw-Curtis with N = 64 (65 nodes per panel, weights by Trefethen's clencurt), on 3 * 2^j equal panels for
j = 0, 1, ..., 13 (panel edges never those of R2's dyadic panels, but at the ends), summed with math.fsum; stopped at
the first j >= 3 where |I_j - I_{j-1}| <= 1e-15 * sum |I_panel|, or at j = 13. Its error estimate is |I_j - I_{j-1}|.
Run: ssh macstudio-tunnel 'cd <worktree> && PYTHONPATH=<worktree> <main>/venv/bin/python -B - SPEC' < ck_cref.py
"""

import math
import sys
import time

sys.dont_write_bytecode = True
sys.path.insert(0, "/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-09/measurement/scripts")
import nq_replay_09 as NR  # noqa: E402


def clencurt(N):
    th = [math.pi * k / N for k in range(N + 1)]
    x = [math.cos(t) for t in th]
    w = [0.0] * (N + 1)
    if N % 2 == 0:
        w[0] = w[N] = 1.0 / (N * N - 1)
        for i in range(1, N):
            v = 1.0
            for k in range(1, N // 2):
                v -= 2.0 * math.cos(2 * k * th[i]) / (4 * k * k - 1)
            v -= math.cos(N * th[i]) / (N * N - 1)
            w[i] = 2.0 * v / N
    else:
        raise ValueError("N even only")
    return x, w


XCC, WCC = clencurt(64)


def cc_reference(f, a, b):
    hist = []
    t0 = time.perf_counter()
    for j in range(0, 14):
        n = 3 * 2 ** j
        parts = []
        for i in range(n):
            lo = a + (b - a) * i / n
            hi = a + (b - a) * (i + 1) / n
            hm, hr = 0.5 * (hi + lo), 0.5 * (hi - lo)
            parts.append(hr * math.fsum(wk * f(hm + hr * xk) for xk, wk in zip(XCC, WCC)))
        hist.append((j, math.fsum(parts), math.fsum(abs(p) for p in parts)))
        if j >= 3 and abs(hist[-1][1] - hist[-2][1]) <= 1e-15 * hist[-1][2]:
            break
    return {"value": hist[-1][1].hex(), "err": abs(hist[-1][1] - hist[-2][1]).hex(), "j_final": hist[-1][0],
            "n_evals": 65 * sum(3 * 2 ** h[0] for h in hist), "seconds": time.perf_counter() - t0,
            "history": [[h[0], h[1].hex(), h[2].hex()] for h in hist], "sum_w_minus_2": math.fsum(WCC) - 2.0}


_orig_gl = NR.gl_reference


def gl_and_cc(f, a, b, np):
    r = _orig_gl(f, a, b, np)
    r["ck_cc"] = cc_reference(f, a, b)
    return r


NR.gl_reference = gl_and_cc
NR.work(sys.argv[1])
print("done", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
