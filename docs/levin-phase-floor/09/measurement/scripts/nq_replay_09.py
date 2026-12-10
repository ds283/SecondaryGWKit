"""levin-phase-floor prompt 09 Part A (sections 2.3 F2 and 2.4 C-ref): numeric_quad replayed alone, with scipy's
quad's full_output recorded, and references for chosen rows' numeric_quad sub-intervals. New in 09.

Each unit is rebuilt exactly as 08's census rebuilt it (the copied harness scripts/h/: harness.standin_ray,
open_readonly_pool on 09's certified copy, rebuild.build_context, rebuild.CensusCache, rebuild.rebuild_row with the
unit's rtol object), and its work object's compute() is run as the census ran it, inside dispatch.install, with five
pass-throughs installed for the timed section only:
- QSI_MOD.phase_group_Levin_integral and QSI_MOD.analytic_integral are stood in by stubs returning value 0, abserr 0,
  converged True (the Levin calls are not this replay's subject; numeric_quad's sub-intervals take no input from them);
- QSI_MOD.numeric_quad_integral: production's, its arguments and its scaled value and abserr recorded;
- QSI_MOD.simple_quadrature: production's, its unscaled value and abserr recorded; for a unit marked ``cref`` it then
  takes the reference (below) of the integrand it was given, after production's call has returned;
- Quadrature.simple_quadrature.quad: scipy's quad with full_output=1, its (value, abserr) returned as full_output=0
  returns them (the same QUADPACK call); neval, last and the message (ier > 0) recorded.
Every unit's numeric_quad sub-intervals (z_max, z_min, value, abserr) and its row's numeric_quad are compared by hex
with 08's census record (the pickle record's result_full, its SHA-256 checked, and the checkpoint's result).

**The reference** (prompt 09 section 2.4; rules_09.md section 5), on the unscaled integrand over [a, b] in log(1+z'):
- R1: scipy.integrate.quad(f, a, b, epsabs=0.0, epsrel=1e-13, limit=10000, full_output=1);
- R2, an independent rule: composite Gauss-Legendre, 32 nodes per panel, 2^j equal panels for j = 4, 5, ..., 15,
  stopped at the first j >= 6 where |I_j - I_{j-1}| <= 1e-15 * sum_panels |I_panel| and |I_{j-1} - I_{j-2}| <= 1e-13 *
  sum |I_panel|, or at j = 15; its own error estimate is |I_j - I_{j-1}|;
- the reference value is R1's; its error is max(R1's error estimate, |R1 - R2|, R2's own estimate). The integrand is
  evaluated point by point (no vectorisation). Nine values of f at fixed fractions of [a, b] are recorded by hex as the
  integrand's fingerprint in every unit, so that a row's two rtols can be shown to integrate the same function.

Usage: PYTHONPATH=<worktree> python -B nq_replay_09.py drive UNITS_JSON OUT_DIR [--workers N]
       PYTHONPATH=<worktree> python -B nq_replay_09.py work SPEC_JSON
"""

import argparse
import hashlib
import json
import math
import os
import pickle
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "h"))
sys.path.insert(0, str(HERE))
from prov_09 import COPY, MAIN, RUN08, WT, WT_SHA, git, header_09, sha256  # noqa: E402

PYTHON = MAIN / "venv" / "bin" / "python"
FRACS = (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0)


def hx(x):
    return None if x is None else float(x).hex()


def gl_reference(f, a, b, np):
    """R2: composite Gauss-Legendre, 32 nodes per panel (docstring)."""
    xg, wg = np.polynomial.legendre.leggauss(32)
    hist = []
    for j in range(4, 16):
        n = 2 ** j
        edges = [a + (b - a) * i / n for i in range(n + 1)]
        tot = 0.0
        sabs = 0.0
        parts = []
        for i in range(n):
            lo, hi = edges[i], edges[i + 1]
            hm, hr = 0.5 * (hi + lo), 0.5 * (hi - lo)
            s = 0.0
            for x, w in zip(xg, wg):
                s += w * f(hm + hr * x)
            parts.append(s * hr)
        tot = math.fsum(parts)
        sabs = math.fsum(abs(p) for p in parts)
        hist.append((j, tot, sabs))
        if j >= 6:
            d1 = abs(hist[-1][1] - hist[-2][1])
            d2 = abs(hist[-2][1] - hist[-3][1])
            if d1 <= 1e-15 * sabs and d2 <= 1e-13 * sabs:
                break
    err = abs(hist[-1][1] - hist[-2][1])
    return {"value": hx(hist[-1][1]), "err": hx(err), "j_final": hist[-1][0], "n_evals": 32 * sum(2 ** h[0] for h in hist),
            "history": [[h[0], hx(h[1]), hx(h[2])] for h in hist]}


def work(spec_path):
    spec = json.loads(Path(spec_path).read_text())
    out_dir = Path(spec["out_dir"])
    if not sys.dont_write_bytecode:
        raise SystemExit("run with -B")
    head, st = git("rev-parse", "HEAD"), git("status", "--short")
    if head != WT_SHA or st:
        raise SystemExit(f"worktree not as dispatched: {head} {st!r}")
    if os.environ.get("PYTHONPATH") != str(WT):
        raise SystemExit("PYTHONPATH must be the worktree")
    import numpy as np
    import ray
    from harness import QSI_MOD, close_pool, open_readonly_pool, standin_ray
    import rebuild as RB
    from rebuild import CensusCache, build_context, rebuild_row
    import dispatch as DP
    import Quadrature.simple_quadrature as SQ
    import worker as W

    for m in (QSI_MOD, SQ, np):
        pass
    if not (QSI_MOD.__file__.startswith(str(WT)) and SQ.__file__.startswith(str(WT))):
        raise SystemExit("modules not from the worktree")
    primary = RB.use_store_dir(COPY)
    res_f = open(out_dir / "units.jsonl", "a", buffering=1)
    orig = {"pg": QSI_MOD.phase_group_Levin_integral, "an": QSI_MOD.analytic_integral,
            "nq": QSI_MOD.numeric_quad_integral, "sq": QSI_MOD.simple_quadrature, "quad": SQ.quad,
            "eval": QSI_MOD.evaluate_QuadSource_integral}
    st_ = {"rec": None, "cref": False, "in_nq": False}

    def stub_pg(*a, **kw):
        return {"value": 0.0, "abserr": 0.0, "converged": True, "phase_limited": False, "groups": [], "Levin_results": []}

    def stub_an(*a, **kw):
        return {"value": 0.0, "abserr": 0.0, "converged": True, "metadata": {}, "elapsed": 0.0}

    def w_nq(*a, **kw):
        st_["in_nq"] = True
        try:
            out = orig["nq"](*a, **kw)
        finally:
            st_["in_nq"] = False
        st_["rec"]["nq"].append({"max_z": hx(kw.get("max_z")), "min_z": hx(kw.get("min_z")), "atol": hx(kw.get("atol")),
                                 "rtol": hx(kw.get("rtol")), "value": hx(out["value"]), "abserr": hx(out["abserr"])})
        return out

    def w_sq(integrand, a, b, atol, rtol, method="DOP853", label=None):
        out = orig["sq"](integrand, a=a, b=b, atol=atol, rtol=rtol, method=method, label=label)
        if not st_["in_nq"]:
            return out
        r = {"a": hx(a), "b": hx(b), "atol": hx(atol), "rtol": hx(rtol), "value": hx(out["value"]),
             "abserr": hx(out["abserr"]), "fingerprint": [hx(integrand(a + (b - a) * t)) for t in FRACS]}
        if st_["cref"]:
            t0 = time.perf_counter()
            try:
                q = orig["quad"](integrand, a, b, epsabs=0.0, epsrel=1e-13, limit=10000, full_output=1)
                r["R1"] = {"value": hx(q[0]), "err": hx(q[1]), "neval": q[2].get("neval"), "last": q[2].get("last"),
                           "message": None if len(q) < 4 else str(q[3])[:200]}
            except Exception:
                r["R1"] = {"error": traceback.format_exc()[-2000:]}
            r["R1_s"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            try:
                r["R2"] = gl_reference(integrand, a, b, np)
            except Exception:
                r["R2"] = {"error": traceback.format_exc()[-2000:]}
            r["R2_s"] = time.perf_counter() - t0
        st_["rec"]["sq"].append(r)
        return out

    def w_quad(*a, **kw):
        kw2 = dict(kw)
        kw2["full_output"] = 1
        out = orig["quad"](*a, **kw2)
        info = out[2] if len(out) > 2 and isinstance(out[2], dict) else {}
        msg = out[3] if len(out) > 3 else None
        st_["rec"]["quad"].append({"numeric_quad": st_["in_nq"], "value": hx(out[0]), "abserr": hx(out[1]),
                                   "neval": info.get("neval"), "last": info.get("last"), "limit": kw.get("limit"),
                                   "epsabs": hx(kw.get("epsabs")), "epsrel": hx(kw.get("epsrel")),
                                   "message": None if msg is None else str(msg)[:200]})
        return out[0], out[1]

    def w_eval(*a, **kw):
        with DP.install(deadline=None, stop_exc=W.OverBudget):
            return orig["eval"](*a, **kw)

    def install():
        QSI_MOD.phase_group_Levin_integral = stub_pg
        QSI_MOD.analytic_integral = stub_an
        QSI_MOD.numeric_quad_integral = w_nq
        QSI_MOD.simple_quadrature = w_sq
        SQ.quad = w_quad
        QSI_MOD.evaluate_QuadSource_integral = w_eval

    def restore():
        QSI_MOD.phase_group_Levin_integral = orig["pg"]
        QSI_MOD.analytic_integral = orig["an"]
        QSI_MOD.numeric_quad_integral = orig["nq"]
        QSI_MOD.simple_quadrature = orig["sq"]
        SQ.quad = orig["quad"]
        QSI_MOD.evaluate_QuadSource_integral = orig["eval"]

    cache = CensusCache(COPY, warn_counter_factory=W._WarnCounter)
    pk = {}
    with standin_ray() as cluster:
        pool, printed = open_readonly_pool(primary, cluster)
        print(printed.strip(), flush=True)
        try:
            t_ctx = time.perf_counter()
            ctx = build_context(pool, log=lambda s: print(s, flush=True))
            rtol8 = ray.get(pool.object_get("tolerance", tol=1e-8))
            if not (rtol8.available and rtol8.tol == 1e-8):
                raise RuntimeError(f"tolerance 1e-8 not available: {rtol8}")
            rtol_obj = {"1e-7": None, "1e-8": rtol8}
            print(f"# context {time.perf_counter() - t_ctx:.1f} s", flush=True)
            for u in spec["units"]:
                rec = {"unit": u["uid"], "row": u["row"], "rtol": u["rtol"], "cref": bool(u.get("cref")), "nq": [],
                       "sq": [], "quad": [], "status": "done", "error": None}
                st_.update(rec=rec, cref=bool(u.get("cref")))
                t0 = time.perf_counter()
                try:
                    rb = rebuild_row(ctx, pool, u["shard"], u["serial"], log=lambda s: None, rtol=rtol_obj[u["rtol"]],
                                     cache=cache)
                    rec["rebuild_s"] = time.perf_counter() - t0
                    t1 = time.perf_counter()
                    install()
                    try:
                        result = ray.get(rb["work"].compute(payload=rb["compute_payload"]))
                    finally:
                        restore()
                    rec["compute_s"] = time.perf_counter() - t1
                    rec["numeric_quad"] = hx(result["numeric_quad"])
                except Exception:
                    rec["status"] = "error"
                    rec["error"] = traceback.format_exc()[-4000:]
                    restore()
                assert QSI_MOD.numeric_quad_integral is orig["nq"] and SQ.quad is orig["quad"]
                # against 08's census record
                name, off, ln, rsha = u["pickle"]
                if name not in pk:
                    pk[name] = open(RUN08 / name, "rb")
                pk[name].seek(off)
                blob = pk[name].read(ln)
                cmp = {"pickle_sha_ok": hashlib.sha256(blob).hexdigest() == rsha}
                cen = pickle.loads(blob)["result_full"]
                c_sub = [{"max_z": hx(s["z_max"]), "min_z": hx(s["z_min"]), "value": hx(s["value"]),
                          "abserr": hx(s["abserr"])} for s in cen.get("numeric_quad_subintervals") or []]
                r_sub = [{k: s[k] for k in ("max_z", "min_z", "value", "abserr")} for s in rec["nq"]]
                cmp["subintervals_equal"] = c_sub == r_sub
                cmp["n_sub"] = [len(c_sub), len(r_sub)]
                cmp["numeric_quad_equal"] = rec.get("numeric_quad") == u["census_numeric_quad"] == cen["numeric_quad"]["hex"]
                cmp["equal"] = rec["status"] == "done" and all(
                    cmp[k] for k in ("pickle_sha_ok", "subintervals_equal", "numeric_quad_equal"))
                rec["census_compare"] = cmp
                rec["wall_s"] = time.perf_counter() - t0
                res_f.write(json.dumps(rec) + "\n")
                print(f"{u['uid']}: {rec['status']} equal {cmp['equal']} sub {cmp['n_sub']} {rec['wall_s']:.2f} s",
                      flush=True)
        finally:
            close_pool(pool, cluster)
    res_f.close()
    if ray.is_initialized():
        raise SystemExit("Ray was initialised")


def drive(units_json, out_dir, workers):
    units_p = Path(units_json)
    doc = json.loads(units_p.read_text())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    hdr = header_09(__file__, "levin-phase-floor 09 Part A: numeric_quad replayed with full_output (and references)",
                    [units_p])
    (out / "header.json").write_text(json.dumps(hdr, indent=1))
    groups = {}
    for u in doc["units"]:
        groups.setdefault(f"{u['rtol']}-k{u['k_key'].replace(':', '_')}", []).append(u)
    order = sorted(groups, key=lambda g: (-sum(1 + 30 * bool(x.get("cref")) for x in groups[g]), g))
    env = dict(os.environ)
    env["PYTHONPATH"] = str(WT)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    pending = list(order)
    running = {}
    rc = {}
    t_start = time.time()
    print(f"# {len(doc['units'])} units in {len(groups)} workers; at most {workers} at once", flush=True)
    while pending or running:
        while pending and len(running) < workers:
            g = pending.pop(0)
            wdir = out / g
            wdir.mkdir()
            spec = {"name": g, "out_dir": str(wdir), "units": groups[g]}
            (wdir / "spec.json").write_text(json.dumps(spec))
            log = open(wdir / "worker.log", "ab")
            running[g] = (subprocess.Popen([str(PYTHON), "-B", str(Path(__file__).resolve()), "work", str(wdir / "spec.json")],
                                           cwd=str(WT), env=env, stdin=subprocess.DEVNULL, stdout=log,
                                           stderr=subprocess.STDOUT), time.time())
            log.close()
            print(f"{g}: pid {running[g][0].pid} ({len(groups[g])} units)", flush=True)
        for g, (p, t0) in list(running.items()):
            if p.poll() is not None:
                rc[g] = p.returncode
                print(f"{g}: exit {p.returncode} after {time.time() - t0:.1f} s", flush=True)
                del running[g]
        time.sleep(0.5)
    n = neq = 0
    with open(out / "units.jsonl", "w") as fo:
        for g in order:
            p = out / g / "units.jsonl"
            if not p.exists():
                continue
            for line in open(p):
                rec = json.loads(line)
                n += 1
                neq += bool(rec["census_compare"]["equal"])
                fo.write(line)
    print(f"exit codes {rc}")
    print(f"units recorded {n} of {len(doc['units'])}; equal to the census {neq}; wall {time.time() - t_start:.0f} s")
    print(f"wrote {out / 'units.jsonl'} sha256 {sha256(out / 'units.jsonl')}")
    return 0 if (n == len(doc["units"]) == neq and all(v == 0 for v in rc.values())) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("drive", "work"))
    ap.add_argument("path")
    ap.add_argument("out_dir", nargs="?")
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    if a.mode == "work":
        work(a.path)
        return 0
    if a.workers > 6:
        raise SystemExit("at most six workers")
    return drive(a.path, a.out_dir, a.workers)


if __name__ == "__main__":
    sys.exit(main())
