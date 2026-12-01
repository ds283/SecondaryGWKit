"""Orchestrator's reader (08 Part A stop): K's own declared error on VKDV's acted leaves of the carrier calls.

Run on the Mac Studio over ssh, from stdin, writing nothing:
  cd <worktree> && PYTHONPATH=<worktree> <main>/venv/bin/python -B - < k_own_error.py

For each carrier call's VKDV replay record (out/replays/VKDV/), on every returned trusted Levin leaf that spans at
least one of the call's knots (the leaves VKDV acts on):
  - re-solve the leaf on its knot intervals as VKDV does (Part A's Ctx08.solve, the module's gate), and check that
    math.fsum of the pieces equals the leaf's returned value K by hex;
  - re-solve V_P, halves and quarters (Ctx08.levels) and check D + |K - Q| equals the leaf's declared_resolution
    by hex, D = max(abserr, delta1)/(1 - r) with abserr = delta1 for a Levin leaf;
  - each piece's own error as the driver would declare it if the piece were a leaf: a Clenshaw-Curtis piece its
    abserr_direct; a Levin piece |V - (V_L + V_R)|, its halves solved as production routes them. Summed: E_res.
    Also the pieces' declared floors (_solve_floor_declared), summed: E_floor;
  - K's true error, where Part A's B-M carrier record for the same leaf (07d's census tree) holds a settled
    reference (tables_bm_08's rule, ref48b not applied).
Prints one JSON object per leaf and per call.
"""

import json
import math
import sys
from fractions import Fraction as F
from pathlib import Path

MAIN = Path("/Users/ds283/Documents/Code/SecondaryGWKit")
MEAS = MAIN / "var/levin-phase-floor-08/measurement"
SCRIPTS = MEAS / "scripts"
sys.path.insert(0, str(SCRIPTS))

import AdaptiveLevin.levin_quadrature as LQ  # noqa: E402
import a2_loader_08 as A2L  # noqa: E402
from leaf_bm_08 import Ctx08  # noqa: E402
from prov08 import sha256  # noqa: E402

fx = float.fromhex
H = float.hex

mod_sha = sha256(Path(LQ.__file__))
assert mod_sha.startswith("90e2cd3a"), mod_sha
RP, R4, CR = A2L.load("replay_07d", "leafref_v4", "checkrepro_a2")

VK = MEAS / "out/replays/VKDV"
names = sorted(p.name for p in VK.glob("*.json")
               if p.name.startswith("cap_h-") or p.name.startswith("a2_R_c-") and "13757-5" in p.name
               or p.name.startswith("a2_R_a_W2-0-12977-5"))

# B-M carrier records, keyed by (stratum, start hex, end hex)
bm = {}
for p in (MEAS / "out/bm/carriers").glob("*.json"):
    d = json.loads(p.read_text())
    if d.get("error") or "ref" not in d:
        continue
    c = d["census"]
    bm[(d["stratum"], c["start"], c["end"])] = d


def settled_ref(d):
    ref = d["ref"]
    ok = (ref["rule"] == "v4" and ref["v4"]["settled"]) or (
        ref["rule"] == "ref48" and not ref["ref48"].get("moving_at_2048"))
    return ok, ref["ref"], ref["eps_ref"], ref["rule"]


def stratum_of(name, rtol):
    r = "1e-7" if abs(rtol - 1e-7) < 1e-12 else "1e-8"
    if name.startswith("cap_"):
        unit, g = name[4:-5].rsplit("_g", 1)
        return f"carrier|{unit}#{g}"
    if "13757" in name:
        return f"carrier|h-{r}-0-13757#5"
    return f"carrier|h-{r}-0-12977#5"


print(json.dumps({"kind": "header", "module_sha256": mod_sha, "calls": names}), flush=True)
for name in names:
    record = json.loads((VK / name).read_text())
    cap = record["capture"]
    rec = RP.load_capture(cap)
    kw = dict(rec["kw"])
    rtol = fx(record["rtol"]) if isinstance(record["rtol"], str) else float(record["rtol"])
    atol = fx(record["atol"]) if isinstance(record["atol"], str) else float(record["atol"])
    kw["rtol"], kw["atol"] = rtol, atol
    lo, hi = min(rec["x_span"]), max(rec["x_span"])
    edges, _, _ = R4.call_knots(rec, lo, hi)
    knots = None if edges is None else sorted(e for e in edges if lo < e < hi)
    C = Ctx08(LQ, CR, rec, kw)
    st = stratum_of(name, rtol)
    sumE, sumF, n_acted, n_bad = 0.0, 0.0, 0, 0
    for lf in record["leaves"]:
        if lf["type"] != "Levin" or not lf.get("trusted"):
            continue
        a, b = fx(lf["start"]), fx(lf["end"])
        lo_, hi_ = min(a, b), max(a, b)
        ks = [] if knots is None else [k for k in knots if lo_ < k < hi_]
        if not ks:
            continue
        n_acted += 1
        brk = [lo_] + ks + [hi_]
        vals, e_res, e_floor, n_cc = [], [], [], 0
        for pa, pb in zip(brk[:-1], brk[1:]):
            d = C.solve((pa, pb))
            vals.append(d["value"])
            e_floor.append(float(LQ._solve_floor_declared(d) or 0.0))
            if d.get("is_direct"):
                n_cc += 1
                e_res.append(float(d["abserr_direct"]))
            else:
                m = (pb + pa) / 2.0
                hl, hr = C.solve((pa, m)), C.solve((m, pb))
                e_res.append(abs(d["value"] - (hl["value"] + hr["value"])))
        K = math.fsum(vals)
        lev = C.levels(a, b)
        Q, d1, r = fx(lev["Q"]), fx(lev["delta1"]), fx(lev["r"])
        D = max(d1, d1) / (1.0 - r)
        dS = abs(K - Q)
        repro_K = H(K) == lf["value"]
        repro_decl = H(D + dS) == lf["declared_resolution"]
        if not (repro_K and repro_decl):
            n_bad += 1
        E = math.fsum(e_res)
        Ef = math.fsum(e_floor)
        sumE += E
        sumF += Ef
        out = {"kind": "leaf", "call": name, "stratum": st, "start": lf["start"], "end": lf["end"],
               "depth": lf["depth"], "V_over_pi": fx(lev["phase_span"]) / math.pi, "n_knots": len(ks),
               "n_pieces_cc": n_cc, "n_pieces": len(brk) - 1, "repro_K": repro_K, "repro_decl": repro_decl,
               "K": H(K), "Q": H(Q), "D": D, "dS": dS, "E_res": E, "E_floor": Ef, "E_res_max_piece": max(e_res),
               "budget_err": fx(lf["budget_err"]) if lf.get("budget_err") else None}
        bmd = bm.get((st, lf["start"], lf["end"]))
        if bmd is not None:
            ok, R, eps, rule = settled_ref(bmd)
            kb = bmd["knots"].get("intervals", {}).get("route", {}).get("value")
            out.update(bm_match=True, bm_K_equal=(kb == H(K)), settled=ok, rule=rule, eps=fx(eps),
                       te_K=float(F(K) - F(fx(R))), te_Q=float(F(Q) - F(fx(R))))
        else:
            out["bm_match"] = False
        print(json.dumps(out), flush=True)
    rp = record["replay"]
    print(json.dumps({"kind": "call", "call": name, "stratum": st, "rtol": rtol, "atol": atol,
                      "value": fx(rp["value"]), "abserr": fx(rp["abserr"]), "converged": rp["converged"],
                      "n_knots_call": None if knots is None else len(knots), "n_acted": n_acted,
                      "n_not_reproduced": n_bad, "sum_E_res": sumE, "sum_E_floor": sumF,
                      "extra_08": record.get("extra_08")}), flush=True)
