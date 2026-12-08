"""levin-phase-floor 08 Part C, the f[1] leaves (the Y calls): one trusted Levin leaf of a checked capture, measured by
state/rule_ref48_and_topup_sine.md section 1 (items 1-6). New here, after Part A's leaf_bm_08.py (scripts/from_partA/,
a record): ``Ctx08`` and ``levels`` are its text, unchanged but for the module check (marked "sine"). At 08's module
(this worktree's, b472367d...).

Per leaf [a, b] of the batch file (its census record from state/sample_sine_order.json):
0. its call's capture must be in a capture manifest and have checked (out/checks/check_*.json, ``ok``); otherwise the
   leaf is not read;
1. reproduction: V_P, halves, quarters as _check_leaf solves them; V_P, Q, delta1, delta2, r and V (phase_span) equal
   to the census by hex;
2. K: the knots strictly inside [a, b] from the captured ``kw["knots"]`` (m = the census's knots_inside_08 and
   knot_m_08), each interval by ``_adaptive_levin_subregion`` with the call's arguments, ``force_direct=False`` (the
   module's gate), K their math.fsum; K equal to knot_K_08 and Q to knot_Q_08 by hex, **or the leaf is a stop** (exit 3
   after it is written); |K - Q|, D = max(the region's abserr (census; _check_leaf's residual), delta1)/(1 - r) and the
   value returned recorded against the census;
3. the reference: diag5's ``one_leaf`` (byte for byte) with edges = the call's span ends and the captured knots (the
   census's passed list): v3 sigma_hat, v4, and ref48 where v4 does not settle;
4. the verdicts on v4; 5. ref48 where the rule's (u), (b), (a) or (k) applies (``gl``, byte for byte), unless at the
   noise floor; 6. the final reference and both verdicts on it. Exact Fractions.
Writes OUT_DIR/<id>.json per leaf; refuses to overwrite. Exit 3 if any leaf of its share did not reproduce or its K or
Q differ (each such leaf recorded first).
Usage: PYTHONPATH=<tree> python -B leaf_sine.py BATCH_JSON PART NPARTS OUT_DIR
"""

import hashlib
import json
import os
import math
import sys
import time
import traceback
from fractions import Fraction as F
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "harness"))  # the captures unpickle through the harness
sys.path.insert(0, str(HERE / "from_partA"))  # a2_loader_08 and Part A's copies
sys.path.insert(0, str(HERE))
from prov_sine import ROOT, H, check_module, header_dict  # noqa: E402

fx = float.fromhex
S48 = float(np.sum(np.polynomial.legendre.leggauss(48)[1] ** 2))


class Ctx08:  # Part A's leaf_bm_08.Ctx08, unchanged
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


def bound(decl, te, eps):  # v4's item 6
    if decl >= abs(te) + eps:
        return "bounded"
    if decl < abs(te) - eps:
        return "understates"
    return "undecided"


def kq(tk, tq, eps):  # Part A''s A2
    return "K closer" if tk < tq - 2 * eps else "Q closer" if tk > tq + 2 * eps else "undecided"


def verdicts(R, eps, K, Q, m, cen):
    tk, tq = abs(K - R), abs(Q - R)
    v, other = (K, Q) if m >= 5 else (Q, K)
    tv, to = abs(v - R), abs(other - R)
    e8 = F(fx(cen["budget_err"]))
    dr = F(fx(cen["declared_resolution"]))
    term = abs(K - Q)
    if K == Q:
        ret = "same"
    else:
        ret = "closer" if tv < to - 2 * eps else "farther" if tv > to + 2 * eps else "undecided"
    return {"K_vs_Q": kq(tk, tq, eps), "returned": "K" if m >= 5 else "Q", "returned_vs_other": ret,
            "decl": bound(e8, tv, eps), "decl_e8_plus_term": bound(e8 + term, tv, eps),
            "decl_D_plus_term": bound(dr, tv, eps),
            "te_K": float(tk), "te_Q": float(tq), "te_v_over_e8": float(tv / e8) if e8 else None,
            "eps_over_e8": float(eps / e8) if e8 else None, "te_v_over_D_plus_term": float(tv / dr) if dr else None,
            "te_v_over_e8_plus_term": float(tv / (e8 + term)) if (e8 + term) else None}


def main():
    batch_p, part, nparts, out_dir = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
    import ray
    import ray.cloudpickle as cp

    import AdaptiveLevin.levin_quadrature as LQ

    lq_sha = check_module(LQ)  # sine: 08's module
    import a2_loader_08 as A2L

    R4, CR = A2L.load("leafref_v4", "checkrepro_a2")
    sys.path.insert(0, str(HERE / "from_partA" / "from_07d_a2_addendum"))
    from ref48_add import gl  # noqa: E402
    sys.path.insert(0, str(HERE / "from_partA" / "from_07d_diag5"))
    from refs_diag5 import one_leaf  # noqa: E402

    batch = json.loads(batch_p.read_text())
    leaves = batch["leaves"]
    mine = [lf for j, lf in enumerate(leaves) if j % nparts == part]
    out_dir.mkdir(parents=True, exist_ok=True)
    ptr = {}
    for mp in sorted(Path(os.environ.get("SINE_CAPTURES", ROOT / "out" / "captures")).glob("captures_*.json")):  # env: smoke only
        for e in json.loads(mp.read_text())["captures"]:
            if "path" in e:
                ptr[(e["unit"], int(e["index"]))] = e
    checked = {}
    for cp_ in sorted(Path(os.environ.get("SINE_CHECKS", ROOT / "out" / "checks")).glob("check_*.json")):  # env: smoke only
        for r in json.loads(cp_.read_text())["rows"]:
            checked[(r["unit"], int(r["index"]))] = bool(r["ok"])
    hdr = header_dict(__file__, inputs=[batch_p, Path(R4.__file__), Path(CR.__file__),
                                        HERE / "from_partA" / "from_07d_a2_addendum" / "ref48_add.py",
                                        HERE / "from_partA" / "from_07d_diag5" / "refs_diag5.py", Path(A2L.__file__),
                                        ROOT / "state" / "rule_ref48_and_topup_sine.md"])
    hdr["module_sha256"] = lq_sha
    stop = 0
    caps = {}
    for lf in mine:
        out_p = out_dir / f"{lf['id'].replace('|', '_').replace('#', '_')}.json"
        if out_p.exists():
            raise SystemExit(f"{out_p} exists")
        t0 = time.perf_counter()
        doc = {"header": hdr, "id": lf["id"], "stratum": lf["stratum"], "pos": lf["pos"], "batch": batch["batch"],
               "uid": lf["uid"], "index": lf["index"], "census": lf["census"]}
        key = (lf["uid"], int(lf["index"]))
        try:
            if not checked.get(key):
                doc["error"] = "capture missing or not checked"
                raise StopIteration
            e = ptr[key]
            if e["sha256"] not in caps:
                with open(e["path"], "rb") as fh:
                    fh.seek(e["offset"])
                    blob = fh.read(e["length"])
                if hashlib.sha256(blob).hexdigest() != e["sha256"]:
                    raise RuntimeError("capture blob has another SHA-256")
                caps = {e["sha256"]: cp.loads(blob)}
            rec = caps[e["sha256"]]
            kw = dict(rec["kw"])
            C = Ctx08(LQ, CR, rec, kw)
            cen = lf["census"]
            a, b = fx(cen["start"]), fx(cen["end"])
            # 1. reproduction
            lev = C.levels(a, b)
            chk = {"V_P": lev["V_P"] == cen["value_own"], "Q": lev["Q"] == cen["knot_Q_08"],
                   "delta1": lev["delta1"] == cen["delta1"], "delta2": lev["delta2"] == cen["delta2"],
                   "r": lev["r"] == cen["convergence_ratio"], "V": lev["phase_span"] == cen["V"]}
            doc["levels_N"] = lev
            doc["N"] = C.N
            doc["reproduction"] = chk
            doc["reproduces"] = all(chk.values())
            # 2. K re-formed
            knots = np.asarray(sorted(float(x) for x in kw["knots"]), dtype=float)
            lo_l, hi_l = min(a, b), max(a, b)
            inner = knots[(knots > lo_l) & (knots < hi_l)]
            m = len(inner)
            brk = [lo_l] + [float(k) for k in inner] + [hi_l]
            vals, routes = [], {"cc": 0, "levin": 0}
            for pa, pb in zip(brk[:-1], brk[1:]):
                dd = C.solve((pa, pb))
                vals.append(dd["value"])
                routes["cc" if dd.get("is_direct") else "levin"] += 1
            K = math.fsum(vals)
            if a > b:
                K = -K
            Qf = fx(lev["Q"])
            term = float(np.fabs(K - Qf))
            Dv = max(fx(cen["abserr"]), fx(lev["delta1"])) / (1.0 - fx(lev["r"]))  # the region's abserr (census), as _check_leaf's residual
            ret = K if m >= 5 else Qf
            doc["knots"] = {"m": m, "K": H(K), "term": H(term), "D": H(Dv), "routes": routes,
                            "interval_values": [H(v) for v in vals]}
            doc["K_Q_check"] = {"m": m == cen["knots_inside_08"] == cen["knot_m_08"], "K": H(K) == cen["knot_K_08"],
                                "Q": lev["Q"] == cen["knot_Q_08"]}
            doc["census_check"] = {"term": H(term) == cen["knot_term_08"], "D": H(Dv) == cen["knot_D_08"],
                                   "value": H(ret) == cen["value"],
                                   "declared": H(Dv + term) == cen["declared_resolution"]}
            doc["K_Q_equal"] = all(doc["K_Q_check"].values())
            if not (doc["reproduces"] and doc["K_Q_equal"]):
                doc["error"] = "does not reproduce the census record (levels, or K and Q): a stop"
                stop += 1
                raise StopIteration
            # 3. reference: v4 (and ref48 inside one_leaf where v4 does not settle) at the census's knots
            lo, hi = min(rec["x_span"]), max(rec["x_span"])
            edges = sorted(set([lo, hi] + [float(k) for k in knots if lo < k < hi]))
            t1 = time.perf_counter()
            ref = one_leaf(LQ, R4, gl, rec, edges, {"start": cen["start"], "end": cen["end"], "V": cen["V"]})
            ref["wall_s"] = time.perf_counter() - t1
            doc["ref_v4"] = ref
            Kf, Qq = F(K), F(Qf)
            v4_settled = ref["rule"] == "v4"
            reasons = []
            if not v4_settled:
                reasons.append("u")
            else:
                R, eps = F(fx(ref["ref"])), F(fx(ref["eps_ref"]))
                vd = verdicts(R, eps, Kf, Qq, m, cen)
                doc["verdicts_v4"] = vd
                n48 = 2 * ref["sigma_hat"] * math.sqrt(S48 / 4096 * (b - a) ** 2 / (m + 1))
                doc["noise48_min"] = n48
                e8 = F(fx(cen["budget_err"]))
                tv = abs((Kf if m >= 5 else Qq) - R)
                if vd["decl"] == "understates":
                    reasons.append("b")
                elif vd["decl"] == "undecided":
                    if n48 >= float(abs(e8 - tv) + eps):
                        reasons.append("a: at the noise floor, not read")
                    else:
                        reasons.append("a")
                if vd["K_vs_Q"] == "undecided":
                    if 2 * n48 >= float(abs(abs(Kf - R) - abs(Qq - R)) + 2 * eps):
                        reasons.append("k: at the noise floor, not read")
                    else:
                        reasons.append("k")
            doc["ref48_reasons"] = reasons
            final = None
            if not v4_settled:
                r48 = ref["ref48"]
                if not r48.get("moving_at_2048"):
                    final = {"rule": "ref48 (in one_leaf)", "ref": r48["ref48"], "eps": r48["eps48"]}
            elif any(x in ("b", "a", "k") for x in reasons):
                G = R4.Integrand(LQ, rec)
                kn = R4.interior(edges, a, b)
                brk48 = [a] + (kn or []) + [b]
                sig = ref["sigma_hat"]
                t2 = time.perf_counter()
                lv = {n: gl(G, brk48, n) for n in (512, 1024)}
                c = abs(lv[1024][0] - lv[512][0])
                noise = 2 * sig * math.sqrt(lv[1024][1])
                finest, moving = 1024, None
                if c > noise:
                    lv[2048] = gl(G, brk48, 2048)
                    c = abs(lv[2048][0] - lv[1024][0])
                    noise = 2 * sig * math.sqrt(lv[2048][1])
                    finest, moving = 2048, c > noise
                doc["ref48"] = {"levels": {str(n): {"I": v[0].hex(), "sum_w2": v[1]} for n, v in lv.items()},
                                "finest": finest, "ref48": lv[finest][0].hex(), "change": c, "noise": noise,
                                "eps48": (c + noise).hex(), "moving_at_2048": moving, "n_pieces": len(brk48) - 1,
                                "wall_s": time.perf_counter() - t2, "evals": G.n_eval}
                if not moving:
                    final = {"rule": "ref48", "ref": doc["ref48"]["ref48"], "eps": doc["ref48"]["eps48"]}
                else:
                    final = {"rule": "v4 (ref48 moving at 2048)", "ref": ref["ref"], "eps": ref["eps_ref"]}
            else:
                final = {"rule": "v4", "ref": ref["ref"], "eps": ref["eps_ref"]}
            doc["final_ref"] = final
            doc["settled"] = final is not None
            if final is not None:
                vd = verdicts(F(fx(final["ref"])), F(fx(final["eps"])), Kf, Qq, m, cen)
                doc["verdicts"] = vd
                doc["scored"] = vd["decl"] in ("bounded", "understates")
            else:
                doc["scored"] = False
        except StopIteration:
            pass
        except Exception as ex:  # noqa: BLE001
            doc["error"] = "exception: " + repr(ex)[:300]
            doc["traceback"] = traceback.format_exc()[-2000:]
        doc.setdefault("scored", False)
        doc["wall_s"] = time.perf_counter() - t0
        out_p.write_text(json.dumps(doc))
        print(f"{lf['id']}: reproduces {doc.get('reproduces')} K/Q {doc.get('K_Q_equal')} "
              f"rule {(doc.get('final_ref') or {}).get('rule')} reasons {doc.get('ref48_reasons')} "
              f"scored {doc['scored']} {doc['wall_s']:.1f} s {doc.get('error', '')}", flush=True)
    if ray.is_initialized():
        raise SystemExit("Ray is initialised")
    if stop:
        print(f"STOP: {stop} leaves do not reproduce or their K/Q differ", flush=True)
        sys.exit(3)


if __name__ == "__main__":
    main()
