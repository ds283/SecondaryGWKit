"""
handover prompt 29, log stop 19: R's G+q+r call at N_T = 1, b = 0, `together`, whole-phase row, which holds a stationary point. Terms: state/terms-addition-partC-3-2026-12-23.md.
    python -B g29_refs_stationary.py own X N_G --out P        the call's own value, declared error and guard record, and a hash of its samples; no reference
    python -B g29_refs_stationary.py guard X N_G OBJECT --out P    the guard's record of every G+q+r-like call of one cell of section 3.3
    python -B g29_refs_stationary.py ref X N_G IMPL RES --out P [--workers W]
    python -B g29_refs_stationary.py stretch X N_G --out P    the stretch round the point: the tool's edges, halved edges, and a direct rule
"""

import argparse
import contextlib
import hashlib
import importlib
import io
import json
import time
import warnings

import numpy as np

import g29_refs_build as B

X, F, C = B.X, B.F, B.C
N_T, BB, SHAPE, LABEL = 1.0, 0.0, "together", "G+q+r"
_cache = {}


def hashes():
    return {**B.hashes(), "g29_refs_stationary.py": C.sha256_of(__file__)}


def call(ng, x):
    key = (float(ng), float(x))
    if key not in _cache:
        warnings.simplefilter("ignore")
        caps, log = {}, []
        with contextlib.redirect_stdout(io.StringIO()), B.B28A._capturing(caps, cut=True), X.g_setting(key[0], "phase"), F.setting(0, log):
            F.D.run_cell(BB, N_T, SHAPE, key[1], "R", instrument=False)
        if set(caps) != set(B.LABELS) or F.sectors_of(log)["failing_sector"] or F.SENTINEL_READS:
            raise RuntimeError(f"captured {sorted(caps)}; solves {log}")
        _cache[key] = caps
    return _cache[key][LABEL]


@contextlib.contextmanager
def recording(rows):
    """What the integrator itself returns for each group call: nothing is changed."""
    Q = importlib.import_module("ComputeTargets.QuadSourceIntegral")
    real = Q.adaptive_levin_sincos

    def wrap(x_span, f, theta=None, **kw):
        d = real(x_span, f, theta=theta, **kw)
        rows.append(dict(label=kw.get("notify_label", "").rsplit("group ", 1)[-1], x_span=[float(v).hex() for v in x_span], value=float(d["value"]).hex(), abserr=float(d["abserr"]).hex(),
                         converged=bool(d["converged"]), phase_limited=bool(d["phase_limited"]), regions=d["num_regions"], stationary_points=[repr(p) for p in d["stationary_points"]],
                         window_pieces=d["num_window_pieces"], guarded_regions=d["num_guarded_regions"], guard_at_depth_max=d["num_guard_at_depth_max"],
                         windows=repr(d.get("stationary_windows"))[:2000]))
        return d

    Q.adaptive_levin_sincos = wrap
    try:
        yield
    finally:
        Q.adaptive_levin_sincos = real


def guard(x, ng, obj):
    rows = []
    warnings.simplefilter("ignore")
    with contextlib.redirect_stdout(io.StringIO()), recording(rows):
        rec = X.run(BB, N_T, ng, SHAPE, x, obj, "phase")
    groups = [{k: g.get(k) for k in B.B28A.GROUP_KEYS} for g in rec.get("groups") or []]
    return dict(x=x, N_G=ng, object=obj, status=rec["status"], converged=rec["converged"], total=float(rec["total"]).hex(), calls=rows, groups=groups)


def own(x, ng):
    d = guard(x, ng, "R")
    c = call(ng, x)
    s = B.B28A.sample(c)
    edges, src = B.edges_of(c)
    d.update(sample_sha256=hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest(), points=s["points"], n_edges=len(edges), edges=src)
    return d


def ref(x, ng, impl, res, workers):
    from tools import filon_reference as FR

    c = call(ng, x)
    edges, src = B.edges_of(c)
    r = FR.reading(c, impl, res, route="B", edges=edges, workers=workers, call_source=("g29_refs_stationary", "call", (ng, x)))
    r.pop("value_mp", None)
    return dict(x=x, N_G=ng, impl=impl, res=res, n_edges=len(edges), edges=src, reading=r)


def direct(c, edges, dphi, order=16):
    """Composite Gauss-Legendre on the captured amplitude and phase as they are: no fit, no change of variable. Panels of phase span at most dphi by the largest rate on the segment."""
    th, (fs, fc) = c["theta"], c["f"]
    s, w = np.polynomial.legendre.leggauss(order)
    parts, n = [], 0
    from math import cos, fsum, sin

    for a, b in zip(edges, edges[1:]):
        rate = max(abs(th["theta_deriv"](float(v))) for v in np.linspace(a, b, 41))
        m = max(2, int(np.ceil(1.1 * rate * (b - a) / dphi)))
        h = (b - a) / m
        for j in range(m):
            mid = a + (j + 0.5) * h
            for si, wi in zip(s, w):
                u = float(mid + 0.5 * h * si)
                t = th["theta_mod_2pi"](u)
                parts.append(0.5 * h * wi * (fs(u) * sin(t) + fc(u) * cos(t)))
        n += m
    return dict(value=fsum(parts), absolute=fsum(map(abs, parts)), panels=n, nodes=len(parts))


def stretch(x, ng, half=6):
    from scipy.optimize import brentq

    from tools import filon_reference as FR

    c = call(ng, x)
    edges, _ = B.edges_of(c)
    rate = [c["theta"]["theta_deriv"](e) for e in edges]
    at = [i for i in range(len(rate) - 1) if (rate[i] > 0) != (rate[i + 1] > 0)]
    assert len(at) == 1, at
    i = at[0]
    root = brentq(c["theta"]["theta_deriv"], edges[i], edges[i + 1], xtol=1e-15)
    cut = edges[max(0, i - half) : i + half + 2]
    fine = sorted({*cut, *(0.5 * (p + q) for p, q in zip(cut, cut[1:]))})
    c2 = dict(c, x_span=(cut[0], cut[-1]))
    out = dict(x=x, N_G=ng, root_log1pz=root, root_z=float(np.expm1(root)), segment=i, cut=[cut[0], cut[-1]], n_cut=len(cut) - 1, readings={})
    for name, e in (("edges", cut), ("halved", fine)):
        for impl, res in B.ORDER:
            r = FR.reading(c2, impl, res, route="B", edges=e, workers=1)
            out["readings"][f"{name}|{impl}|{res}"] = dict(value_30=r["value_30"], wall=r.get("wall"), tmap=r["tmap"])
    for d in (2.0, 1.0):
        out["readings"][f"direct|{d:g}"] = direct(c, cut, d)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("own", "guard", "ref", "stretch"))
    ap.add_argument("x", type=float)
    ap.add_argument("ng", type=float)
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    t0 = time.time()
    if a.what == "ref":
        o = ref(a.x, a.ng, a.rest[0], int(a.rest[1]), a.workers)
    elif a.what == "guard":
        o = guard(a.x, a.ng, a.rest[0])
    else:
        o = dict(own=own, stretch=stretch)[a.what](a.x, a.ng)
    o.update(what=a.what, wall=time.time() - t0, hashes=hashes())
    C.write_json(a.out, o)
    print(a.what, a.x, a.ng, *a.rest, f"{o['wall']:.0f} s", flush=True)
