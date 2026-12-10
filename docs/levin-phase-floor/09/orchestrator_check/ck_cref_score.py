"""levin-phase-floor 09, laptop orchestrator's re-run scored (note §A.3 item 7), read-only on the Mac Studio. For the two
C-ref rows run by ck_cref.py: the re-run's 1e-7 numeric_quad value and abserr, and its R1 and R2, against the agent's
a-nq record (hex); the orchestrator's Clenshaw-Curtis reference against the agent's R1 and R2, measured in the agent's
stated reference error E_ref; then the stored 1e-7 and 1e-8 values (unscaled, from the agent's cref_09.json, which
equal the census) scored against the orchestrator's reference as the agent scored them against R1: |v - ref| / e,
honest iff <= 1, and which rtol's value is nearer. Exact Fractions for the differences.
Run: ssh macstudio-tunnel 'cd <main> && venv/bin/python -B -' < ck_cref_score.py
"""

import json
from fractions import Fraction as F
from pathlib import Path

MAIN = Path("/Users/ds283/Documents/Code/SecondaryGWKit")
MEAS = MAIN / "var/levin-phase-floor-09/measurement"
OC = MAIN / "var/levin-phase-floor-09/orchestrator_check"


def fh(h):
    return F(float.fromhex(h))


ag_nq = {json.loads(l)["unit"]: json.loads(l) for l in open(MEAS / "out/runs/a-nq/units.jsonl")}
cref = {r["row"]: r for r in json.loads((MEAS / "out/analysis/cref_09.json").read_text())["rows"]}
for l in open(OC / "cref/units.jsonl"):
    r = json.loads(l)
    u, row = r["unit"], r["row"]
    a = ag_nq[u]
    s0, t0 = r["sq"][0], a["sq"][0]
    same = {k: s0[k] == t0[k] for k in ("a", "b", "value", "abserr", "fingerprint")}
    same["R1"] = {k: s0["R1"][k] == t0["R1"][k] for k in ("value", "err", "neval", "last", "message")}
    same["R2"] = {k: s0["R2"][k] == t0["R2"][k] for k in ("value", "err", "j_final", "history")}
    cc = s0["R2"]["ck_cc"]
    C = cref[row]
    sub = C["subs"][0]
    R1, R2 = fh(t0["R1"]["value"]), fh(t0["R2"]["value"])
    E = F(sub["E_ref"])
    ref = fh(cc["value"])
    print(f"{u} ({C['group']}): census_compare {r['census_compare']['equal']}; re-run equal to the agent's record "
          f"{same}")
    print(f"  CC: value {cc['value']} own err {float.fromhex(cc['err']):.3g} j_final {cc['j_final']} evals "
          f"{cc['n_evals']} {cc['seconds']:.1f} s; sum(w)-2 = {cc['sum_w_minus_2']:.2g}")
    print(f"  R1 {t0['R1']['value']} R2 {t0['R2']['value']}; agent's E_ref {float(E):.4g}")
    print(f"  |CC - R1| = {float(abs(ref - R1)):.4g} = {float(abs(ref - R1) / E):.4g} E_ref; |CC - R2| = "
          f"{float(abs(ref - R2)):.4g} = {float(abs(ref - R2) / E):.4g} E_ref; within E_ref: {abs(ref - R1) <= E}")
    sc = {}
    for rt in ("1e-7", "1e-8"):
        v, e = fh(sub[rt]["v"]), fh(sub[rt]["e"])
        x = abs(v - ref) / e
        sc[rt] = abs(v - ref)
        print(f"  {rt}: v {sub[rt]['v']} e {sub[rt]['e']}: |v - CC|/e = {float(x):.6g} (agent, against R1: "
              f"{sub[rt]['err_over_e']:.6g}); honest {x <= 1} (agent: {sub[rt]['honest']})")
    near = "1e-7" if sc["1e-7"] < sc["1e-8"] else "1e-8" if sc["1e-8"] < sc["1e-7"] else "tie"
    print(f"  nearer to CC: {near} (agent, to R1: {sub['nearer']})")
    if r["sq"][0]["value"] != sub["1e-7"]["v"]:
        print("  NOTE: the re-run's 1e-7 value is not the cref_09 1e-7 value")
