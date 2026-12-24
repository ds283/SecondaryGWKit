"""
handover prompt 29: the readings of `g29_refs_stationary.py` (its functions, unedited) for any call that holds a stationary point. Terms: state/terms-addition-partC-3 and -4.
CASE is b:N_T:N_G:shape:x_resp:label, whole-phase row, R's call.
    python -B g29_refs_point.py own CASE --out P
    python -B g29_refs_point.py stretch CASE --out P
    python -B g29_refs_point.py ref CASE IMPL RES --out P
    python -B g29_refs_point.py guard CASE OBJECT --out P
"""

import argparse
import contextlib
import hashlib
import io
import json
import math
import time
import warnings

import numpy as np

import g29_refs_stationary as S

B, X, F, C = S.B, S.X, S.F, S.C
_cache = {}


def parse(case):
    b, nt, ng, shape, x, label = case.split(":")
    return float(b), float(nt), float(ng), shape, float(x), label


def call(case):
    if case not in _cache:
        b, nt, ng, shape, x, label = parse(case)
        warnings.simplefilter("ignore")
        caps, log = {}, []
        with contextlib.redirect_stdout(io.StringIO()), B.B28A._capturing(caps, cut=True), X.g_setting(ng, "phase"), F.setting(0, log):
            F.D.run_cell(b, nt, shape, x, "R", instrument=False)
        if label not in caps or F.sectors_of(log)["failing_sector"] or F.SENTINEL_READS:
            raise RuntimeError(f"captured {sorted(caps)}; solves {log}")
        _cache[case] = caps[label]
    return _cache[case]


def guard(case, obj):
    b, nt, ng, shape, x, _ = parse(case)
    rows = []
    warnings.simplefilter("ignore")
    with contextlib.redirect_stdout(io.StringIO()), S.recording(rows):
        rec = X.run(b, nt, ng, shape, x, obj, "phase")
    groups = [{k: g.get(k) for k in B.B28A.GROUP_KEYS} for g in rec.get("groups") or []]
    return dict(object=obj, status=rec["status"], converged=rec["converged"], total=float(rec["total"]).hex(), calls=rows, groups=groups)


def own(case):
    d = guard(case, "R")
    c = call(case)
    s = B.B28A.sample(c)
    edges, src = B.edges_of(c)
    d.update(sample_sha256=hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest(), points=s["points"], n_edges=len(edges), edges=src)
    return d


def ref(case, impl, res):
    from tools import filon_reference as FR

    c = call(case)
    edges, src = B.edges_of(c)
    r = FR.reading(c, impl, int(res), route="B", edges=edges, workers=1)
    r.pop("value_mp", None)
    return dict(impl=impl, res=int(res), n_edges=len(edges), edges=src, reading=r)


def stretch(case, half=6):
    from scipy.optimize import brentq

    from tools import filon_reference as FR

    c = call(case)
    rate = c["theta"]["theta_deriv"]
    edges, _ = B.edges_of(c)
    v = [rate(e) for e in edges]
    at = [i for i in range(len(v) - 1) if (v[i] > 0) != (v[i + 1] > 0)]
    assert len(at) == 1, at
    i = at[0]
    root = brentq(rate, edges[i], edges[i + 1], xtol=1e-15)
    cut = edges[max(0, i - half) : i + half + 2]
    fine = sorted({*cut, *(0.5 * (p + q) for p, q in zip(cut, cut[1:]))})
    c2 = dict(c, x_span=(cut[0], cut[-1]))
    out = dict(root_log1pz=root, root_z=float(np.expm1(root)), segment=i, n_edges=len(edges), segments_below=i, cut=[cut[0], cut[-1]], n_cut=len(cut) - 1, readings={},
               phase_below=abs(c["theta"]["theta"](edges[0]) - c["theta"]["theta"](root)), phase_above=abs(c["theta"]["theta"](edges[-1]) - c["theta"]["theta"](root)))
    for name, e in (("edges", cut), ("halved", fine)):
        for impl, res in B.ORDER:
            r = FR.reading(c2, impl, res, route="B", edges=e, workers=1)
            out["readings"][f"{name}|{impl}|{res}"] = dict(value_30=r["value_30"], tmap=r["tmap"])
    for d in (2.0, 1.0):
        out["readings"][f"direct|{d:g}"] = S.direct(c, cut, d)
    assert all(math.isfinite(out["readings"][f"direct|{d:g}"]["value"]) for d in (2.0, 1.0))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("own", "guard", "ref", "stretch"))
    ap.add_argument("case")
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()
    o = dict(own=own, guard=guard, ref=ref, stretch=stretch)[a.what](a.case, *a.rest)
    o.update(what=a.what, case=a.case, wall=time.time() - t0, hashes={**S.hashes(), "g29_refs_point.py": C.sha256_of(__file__)})
    C.write_json(a.out, o)
    print(a.what, a.case, *a.rest, f"{o['wall']:.0f} s", flush=True)
