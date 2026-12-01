"""levin-phase-floor prompt 08 Part A (section 2.3, B-M): one trusted Levin leaf of a captured census call, measured.
New in 08 Part A. At 07d's module (the worktree's, 90e2cd3a...); nothing is written but OUT.

Context: ``Ctx08`` sets up what 07d's ``_adaptive_levin`` sets up once per call (the basis ``_Basis_SinCos(theta)``, a
vectorize cache, the phases' rates, ``guard_rates``, the location and ``guard_sign_change_phases``), as Part A''s
``checkrepro_a2.CallContext`` does (its ``__init__``, called unchanged); ``solve(span, order, gate)`` is the driver's
``_solve``: ``_adaptive_levin_subregion`` with the call's arguments, at Chebyshev order ``order`` (default the call's N),
with the module's ``CC_GATE_PHASE_VARIATION`` set to ``gate`` for the solve only when one is given (the gate reads it at
call time; ``-inf`` disables it, so the solve is Levin) and restored.

Per leaf [a, b] (its census record: start, end, V_P, Q, delta1, delta2, r, e', D, depth, V):
0. **Reproduction** (first): V_P, the halves at c = (b + a)/2 and the quarters at (c + a)/2, (b + c)/2, each solved as
   ``_check_leaf`` solves them (the driver's order, gate as in the module). V_P, Q = (LL + LR) + (RL + RR),
   delta1 = |V_P - (L + R)|, delta2 = |(L + R) - Q|, r and the own solve's phase_span must equal the census record by
   hex. A leaf that does not reproduce is a stop (prompt section 8) and is reported; nothing else is read from it.
1. **Reference:** diag5's ``one_leaf`` (copied byte for byte): Part A''s v4 (``leafref_v4``: pieces at the reader's
   knots, sigma_hat by v3), and where v4 does not settle the 48-point composite Gauss-Legendre rule (ref48_add's ``gl``,
   512/1,024/2,048 panels a piece). Recorded with its rule, eps_ref and settledness.
2. **Order:** V_P, the halves and the quarters re-solved at N - 8, N + 8 and 2N (gate as in the module).
3. **Knots** (the reader's edges strictly inside): the leaf as a sum (math.fsum) of solves on its knot intervals, (i)
   Levin with the gate disabled, (ii) as production would route each piece (the gate at 10 pi); on groups of M_GROUP
   adjacent intervals, (i) and (ii); and split at the knot nearest the midpoint (two pieces), (i) and (ii), as 07d's (K).
   Each piece's route is counted. A piece whose solve raises is recorded and its sum is None.
4. **Another method:** CC_{4N-3} (93) and CC_{8N-7} (185) on the leaf, and CC_93 composite on the knot intervals
   (math.fsum of each interval's CC_93), each by Part A''s ``CallContext.cc_value`` (np.dot of 07d's weights with g on
   its grid, as the tree forms CC_{4N-3}).
5. The values are written by hex; the verdicts and "closest" are formed later by tables_bm_08.py, by v4's item 6.

Spec JSON: {"leaves": [{"id", "stratum", "capture": {path, offset, length, sha256}, "kw_override": {rtol, atol} or null,
"census": {start, end, value_own, value, delta1, delta2, convergence_ratio, budget_err, declared_resolution, depth, V}}]}
Usage: PYTHONPATH=<tree> python -B leaf_bm_08.py SPEC OUT_DIR PART NPARTS
"""

import hashlib
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov08 import H, check_module, header_dict, sha256  # noqa: E402

M_GROUP = 8
fx = float.fromhex


class Ctx08:
    def __init__(self, LQ, CR, rec, kw):
        self.LQ = LQ
        base = CR.CallContext.__new__(CR.CallContext)
        CR.CallContext.__init__(base, LQ, rec, kw)  # Part A''s set-up, unchanged
        self.base = base
        self.N = base.N
        self.n_solves = 0

    def solve(self, span, order=None, gate=None):
        LQ, b = self.LQ, self.base
        old = LQ.CC_GATE_PHASE_VARIATION
        try:
            if gate is not None:
                LQ.CC_GATE_PHASE_VARIATION = gate
            d = LQ._adaptive_levin_subregion(
                span, b.f, b.A, id_label=b.id_label, chebyshev_order=self.N if order is None else order, rtol=b.rtol,
                notify_label=b.notify_label, build_p_sample=False, diagnostics_path=LQ.DEFAULT_LEVIN_DIAGNOSTICS_PATH,
                vectorize_cache=b.cache, force_direct=False, guard_rates=b.guard_rates,
                guard_sign_change_phases=b.guard_sign_change_phases)
        finally:
            LQ.CC_GATE_PHASE_VARIATION = old
        self.n_solves += 1
        return d

    def levels(self, a, b, order=None, gate=None):
        c = (b + a) / 2.0
        cL, cR = (c + a) / 2.0, (b + c) / 2.0
        spans = ((a, b), (a, c), (c, b), (a, cL), (cL, c), (c, cR), (cR, b))
        ds = [self.solve(s, order, gate) for s in spans]
        P, L_, R_, LL, LR, RL, RR = ds
        vp = P["value"]
        hs = L_["value"] + R_["value"]
        q = (LL["value"] + LR["value"]) + (RL["value"] + RR["value"])
        d1 = float(np.fabs(vp - hs))
        d2 = float(np.fabs(hs - q))
        if not (np.isfinite(d1) and np.isfinite(d2)):
            r = float("inf")
        elif d1 == 0.0:
            r = 0.0 if d2 == 0.0 else float("inf")
        else:
            r = d2 / d1
        return {"V_P": H(vp), "halves": H(hs), "Q": H(q), "delta1": H(d1), "delta2": H(d2), "r": H(r),
                "L": H(L_["value"]), "R": H(R_["value"]),
                "quarters": [H(x["value"]) for x in (LL, LR, RL, RR)],
                "routes": ["cc" if x.get("is_direct") else "levin" for x in ds],
                "phase_span": H(P.get("phase_span")), "own_abserr": H(P.get("abserr"))}


def pieces_sum(C, brk, gate):
    vals, routes, err = [], {"cc": 0, "levin": 0}, None
    for pa, pb in zip(brk[:-1], brk[1:]):
        try:
            d = C.solve((pa, pb), None, gate)
            vals.append(d["value"])
            routes["cc" if d.get("is_direct") else "levin"] += 1
        except Exception as e:  # noqa: BLE001
            err = repr(e)[:200]
            break
    return {"value": None if err else H(math.fsum(vals)), "n_pieces": len(brk) - 1, "routes": routes, "error": err}


def main():
    spec_p, out_dir, part, nparts = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    import AdaptiveLevin.levin_quadrature as LQ

    lq_sha = check_module(LQ)
    import a2_loader_08 as A2L

    R4, CR = A2L.load("leafref_v4", "checkrepro_a2")
    sys.path.insert(0, str(HERE / "from_07d_a2_addendum"))
    from ref48_add import gl  # noqa: E402
    sys.path.insert(0, str(HERE / "from_07d_diag5"))
    from refs_diag5 import one_leaf  # noqa: E402

    spec = json.loads(spec_p.read_text())
    leaves = spec["leaves"]
    mine = [lf for j, lf in enumerate(leaves) if j % nparts == part]
    out_dir.mkdir(parents=True, exist_ok=True)
    hdr = header_dict(__file__, inputs=[spec_p, Path(R4.__file__), Path(CR.__file__),
                                        HERE / "from_07d_a2_addendum" / "ref48_add.py",
                                        HERE / "from_07d_diag5" / "refs_diag5.py", Path(A2L.__file__)])
    hdr["module_sha256"] = lq_sha
    caps = {}
    for lf in mine:
        out_p = out_dir / f"{lf['id'].replace('|', '_').replace(':', '_').replace('#', '_')}.json"
        if out_p.exists():
            raise SystemExit(f"{out_p} exists")
        t0 = time.perf_counter()
        doc = {"header": hdr, "id": lf["id"], "stratum": lf.get("stratum"), "census": lf["census"]}
        try:
            key = lf["capture"]["sha256"]
            if key not in caps:
                caps = {key: R4.load_capture(lf["capture"])}
            rec = caps[key]
            kw = dict(rec["kw"])
            if lf.get("kw_override"):
                kw.update({k: v for k, v in lf["kw_override"].items() if v is not None})
            C = Ctx08(LQ, CR, rec, kw)
            N = C.N
            cen = lf["census"]
            a, b = fx(cen["start"]), fx(cen["end"])
            # 0. reproduction
            lev = C.levels(a, b)
            chk = {"V_P": lev["V_P"] == cen["value_own"], "Q": lev["Q"] == cen["value"],
                   "delta1": lev["delta1"] == cen["delta1"], "delta2": lev["delta2"] == cen["delta2"],
                   "r": lev["r"] == cen["convergence_ratio"], "V": lev["phase_span"] == cen["V"]}
            doc["levels_N"] = lev
            doc["reproduces"] = all(chk.values())
            doc["reproduction"] = chk
            doc["N"] = N
            if not doc["reproduces"] and not lf.get("no_census_check"):
                doc["error"] = "does not reproduce the census record"
                raise StopIteration
            # 1. reference
            lo, hi = min(rec["x_span"]), max(rec["x_span"])
            edges, n_tables, note = R4.call_knots(rec, lo, hi)
            t1 = time.perf_counter()
            doc["ref"] = one_leaf(LQ, R4, gl, rec, edges, {"start": cen["start"], "end": cen["end"], "V": cen["V"]})
            doc["ref"]["wall_s"] = time.perf_counter() - t1
            doc["knot_note"] = note
            # 2. orders
            t1 = time.perf_counter()
            doc["orders"] = {}
            for Np in (N - 8, N + 8, 2 * N):
                try:
                    doc["orders"][str(Np)] = C.levels(a, b, order=Np)
                except Exception as e:  # noqa: BLE001
                    doc["orders"][str(Np)] = {"error": repr(e)[:200]}
            doc["orders_wall_s"] = time.perf_counter() - t1
            # 3. knots
            t1 = time.perf_counter()
            kn = R4.interior(edges, a, b)
            doc["n_knots"] = None if kn is None else len(kn)
            ks = {}
            if kn:
                brk = [a] + kn + [b]
                grp = [a] + kn[M_GROUP - 1::M_GROUP] + [b]
                grp = sorted(set(grp))
                mid = min(kn, key=lambda x: abs(x - 0.5 * (a + b)))
                for nm, br in (("intervals", brk), (f"groups_{M_GROUP}", grp), ("mid", [a, mid, b])):
                    ks[nm] = {"levin": pieces_sum(C, br, -math.inf), "route": pieces_sum(C, br, None)}
                ks["cc93_composite"] = H(math.fsum(C.base.cc_value((pa, pb), 4 * N - 3)[0]
                                                   for pa, pb in zip(brk[:-1], brk[1:])))
            doc["knots"] = ks
            doc["knots_wall_s"] = time.perf_counter() - t1
            # 4. another method
            doc["cc93"] = H(C.base.cc_value((a, b), 4 * N - 3)[0])
            doc["cc185"] = H(C.base.cc_value((a, b), 8 * N - 7)[0])
            doc["n_solves"] = C.n_solves
        except StopIteration:
            pass
        except Exception as e:  # noqa: BLE001
            doc["error"] = "exception: " + repr(e)[:300]
            doc["traceback"] = traceback.format_exc()[-2000:]
        doc["wall_s"] = time.perf_counter() - t0
        out_p.write_text(json.dumps(doc))
        print(f"{lf['id']}: reproduces {doc.get('reproduces')} rule {doc.get('ref', {}).get('rule')} "
              f"knots {doc.get('n_knots')} {doc['wall_s']:.1f} s {doc.get('error', '')}", flush=True)


if __name__ == "__main__":
    main()
