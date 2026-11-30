"""levin-phase-floor 07d diag5 (new in diag5; the brief's section 3 item 4): leaf references for the returned leaves of the
six calls, by Part A''s v4 rule (state/refs_rule_leaf_v4.txt, unchanged; scripts/from_07d_a2/leafref_v4.py, copied
byte for byte and imported, not edited), and, where v4 does not settle, the addendum's 48-point rule
(addendum state/rule_ref48_add.md section A.2; its ``gl`` imported from scripts/from_07d_a2_addendum/ref48_add.py,
copied byte for byte).

Per leaf [a, b] (the replay's hex span) of a captured call: the integrand ``leafref_v4.Integrand`` at 07d's module (the
worktree's; v4 reads only the integrand and its knots, rule item 7, and the integrand's code is the same at 07c's
code: only levin_quadrature.py differs, and Integrand reads its ``_Basis_SinCos`` and ``_sample_vectorized``, which
07d did not change -- checked by ``basis_unchanged`` below); the knots ``leafref_v4.call_knots`` (production_edges)
restricted by ``leafref_v4.interior``; sigma_hat by ``leafref_v4.v3_sigma`` with V the driver's (the replay's
``phase_span`` of the leaf's own solve); then ``leafref_v4.v4_reference``. If v4 is unsettled: ref48 exactly as
ref48_add.py's main forms it (n = 512 and 1,024 panels a piece; 2,048 where |I_1024 - I_512| exceeds
2 sigma_hat sqrt(sum w^2 of the 1,024 rule); eps48 = c + noise). Nothing here reads a declaration or a leaf value
(rule item 7). The verdicts are formed later, by tables_diag5.py.

Modes:
  plan OUT_JSON            every leaf of the replays at CODES: its pieces (knots inside + 1), cheap; no integrand.
  probe OUT_JSON           the integrand's cost per evaluation on three leaves (48 x 64 points, as probe_cost_add.py),
                           and one full v4 reference on each, timed.
  run PLAN_JSON I N OUT_DIR   the plan's leaves dealt to N workers greedily by piece count; worker I's share. Writes
                           OUT_DIR/<code>/<unit>_g<idx>_L<k>.json; refuses to overwrite.
Usage: PYTHONPATH=<worktree> python -B refs_diag5.py MODE ...
"""

import datetime
import hashlib
import json
import math
import socket
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
D5 = HERE.parent
V = D5.parent
sys.path.insert(0, str(HERE / "from_07d_census"))  # harness (the captures unpickle through it)
sys.path.insert(0, str(HERE / "from_07d_a2_addendum"))  # ref48_add (gl)
sys.path.insert(0, str(HERE / "from_07d_a2"))  # leafref_v4 and its prov (PARTA, read only)
WT = Path("/Users/ds283/Documents/Code/SecondaryGWKit-lpf07d-80804e7")
LQ07D_SHA = "90e2cd3ab17747b55cdfa36a5efaa6b409d360fb714be0fa88ac0a6bc90979fd"
TOOL_SHA = "d37e633bf54a179114b2462529eaaa3836cccff8fe22e0250e6d36d61992c7be"
RULE_V4 = V / "measurement-a2" / "state" / "refs_rule_leaf_v4.txt"
RULE_48 = V / "measurement-a2" / "addendum" / "state" / "rule_ref48_add.md"
REPLAYS = D5 / "out" / "replays"
CODES = ("07d", "07c")
fx = float.fromhex


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_capture(unit, index):
    import ray.cloudpickle as cp

    caps = {(e["unit"], e["index"]): e for e in json.loads((V / "refs7" / "out" / "capture_refs7.json").read_text())}
    e = caps[(unit, index)]
    with open(Path(e["dir"]) / e["pickle"], "rb") as f:
        f.seek(e["offset"]); blob = f.read(e["length"])
    if hashlib.sha256(blob).hexdigest() != e["sha256"]:
        raise SystemExit("capture blob has another SHA-256")
    return cp.loads(blob), e


def replay_docs(codes=CODES):
    out = []
    for code in codes:
        for p in sorted((REPLAYS / code).glob("*.json")):
            doc = json.loads(p.read_text())
            if not doc["reproduces_census"]:
                raise SystemExit(f"{p}: the replay does not reproduce its census record")
            out.append((code, p, doc))
    return out


def plan(out_p):
    import AdaptiveLevin.levin_quadrature as LQ  # noqa: F401
    import leafref_v4 as R4

    if sha(LQ.__file__) != LQ07D_SHA:
        raise SystemExit("the module is not 07d's")
    leaves = {}
    recs = {}
    for code, p, doc in replay_docs():
        key = (doc["unit"], doc["index"])
        if key not in recs:
            rec, _ = load_capture(*key)
            xs0, xs1 = (fx(v) for v in doc["x_span"])
            recs[key] = R4.call_knots(rec, xs0, xs1)
        edges, n_tables, note = recs[key]
        for k, L in enumerate(doc["leaves"]):
            a, b = fx(L["start"]), fx(L["end"])
            kn = R4.interior(edges, a, b)
            lid = f"{code}|{doc['unit']}|g{doc['index']}|L{k:03d}"
            leaves[lid] = {"code": code, "unit": doc["unit"], "index": doc["index"], "k": k, "start": L["start"],
                           "end": L["end"], "V": L["V"], "type": L["type"], "replay": str(p), "replay_sha256": sha(p),
                           "n_knots": None if kn is None else len(kn), "n_pieces": 1 + (len(kn) if kn else 0),
                           "edges_note": note}
    Path(out_p).write_text(json.dumps({"tool_sha256": sha(WT / "tools" / "filon_reference.py"), "leaves": leaves}, indent=1))
    by = {}
    for v in leaves.values():
        by.setdefault(v["code"], [0, 0])
        by[v["code"]][0] += 1
        by[v["code"]][1] += v["n_pieces"]
    print(f"leaves and pieces by code: {by}")


def basis_unchanged(LQ):
    """07d's _Basis_SinCos, _sample_vectorized and _detect_vectorized against 07c's module (the integrand reads only
    these): their ASTs with every docstring removed (v2: v1 compared source text, and 07d changed only
    _Basis_SinCos's docstrings, which stopped the first run, record 05)."""
    import ast

    def strip(node):
        for n in ast.walk(node):
            if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) and n.body and isinstance(
                    n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant) and isinstance(n.body[0].value.value, str):
                n.body = n.body[1:] or [ast.Pass()]
        return ast.dump(node, include_attributes=False)

    def nodes(path):
        t = ast.parse(Path(path).read_text())
        return {n.name: strip(n) for n in t.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}

    a = nodes(D5 / "state" / "variants" / "levin_quadrature_07c.py")
    b = nodes(LQ.__file__)
    return {name: a.get(name) == b.get(name) for name in ("_Basis_SinCos", "_sample_vectorized", "_detect_vectorized")}


def one_leaf(LQ, R4, gl, rec, edges, L):
    a, b = fx(L["start"]), fx(L["end"])
    Vl = fx(L["V"])
    kn = R4.interior(edges, a, b)
    G = R4.Integrand(LQ, rec)
    t0 = time.perf_counter()
    s3 = R4.v3_sigma(G, a, b, kn, Vl)
    t1 = time.perf_counter()
    r4 = R4.v4_reference(G, a, b, kn, s3["sigma_hat"])
    t2 = time.perf_counter()
    n4 = G.n_eval
    out = {"sigma_hat": s3["sigma_hat"], "v3_ref": s3["ref_v3_ls"].hex(), "v3_eps_LS": s3["eps_LS"].hex(),
           "v4": {"ref": r4["ref"].hex(), "eps_ref": r4["eps_ref"].hex(), "settled": r4["settled"],
                  "n_pieces": r4["n_pieces"], "n_unsettled_pieces": r4["n_unsettled_pieces"],
                  "panels_hist": {str(n): r4["panels"].count(n) for n in sorted(set(r4["panels"]))},
                  "unsettled_pieces": [{k: p[k] for k in ("a", "b", "n", "D", "c")} for p in r4["pieces"] if not p["settled"]][:20]},
           "wall_v3_s": t1 - t0, "wall_v4_s": t2 - t1, "evals_v3_v4": n4, "n_knots": None if kn is None else len(kn)}
    if not r4["settled"]:
        brk = [a] + (kn or []) + [b]
        t3 = time.perf_counter()
        levels = {}
        for n in (512, 1024):
            levels[n] = gl(G, brk, n)
        c = abs(levels[1024][0] - levels[512][0])
        noise = 2 * s3["sigma_hat"] * math.sqrt(levels[1024][1])
        finest = 1024
        moving = None
        if c > noise:
            levels[2048] = gl(G, brk, 2048)
            c = abs(levels[2048][0] - levels[1024][0])
            noise = 2 * s3["sigma_hat"] * math.sqrt(levels[2048][1])
            finest = 2048
            moving = c > noise
        out["ref48"] = {"levels": {str(n): {"I": v[0].hex(), "sum_w2": v[1]} for n, v in levels.items()},
                        "finest": finest, "ref48": levels[finest][0].hex(), "change": c, "noise": noise,
                        "eps48": (c + noise).hex(), "dominant": "change" if c >= noise else "noise",
                        "moving_at_2048": moving, "wall_s": time.perf_counter() - t3}
        out["ref"], out["eps_ref"], out["rule"] = out["ref48"]["ref48"], out["ref48"]["eps48"], "ref48"
    else:
        out["ref"], out["eps_ref"], out["rule"] = out["v4"]["ref"], out["v4"]["eps_ref"], "v4"
    out["evals"] = G.n_eval
    return out


def deal(leaves, n):
    order = sorted(leaves, key=lambda i: (-leaves[i]["n_pieces"], i))
    load, share = [0] * n, [[] for _ in range(n)]
    for i in order:
        k = load.index(min(load))
        share[k].append(i)
        load[k] += leaves[i]["n_pieces"]
    return share


def run(plan_p, part, nparts, out_dir):
    import AdaptiveLevin.levin_quadrature as LQ
    import leafref_v4 as R4
    from ref48_add import gl

    if sha(LQ.__file__) != LQ07D_SHA:
        raise SystemExit("the module is not 07d's")
    pl = json.loads(Path(plan_p).read_text())
    mine = deal(pl["leaves"], nparts)[part]
    bu = basis_unchanged(LQ)
    if not all(bu.values()):
        raise SystemExit(f"the integrand's code differs between the codes: {bu}")
    hdr = {"script": str(Path(__file__).resolve()), "script_sha256": sha(__file__), "leafref_v4_sha256": sha(R4.__file__),
           "ref48_add_sha256": sha(HERE / "from_07d_a2_addendum" / "ref48_add.py"), "rule_v4_sha256": sha(RULE_V4),
           "rule_48_sha256": sha(RULE_48), "module_sha256": sha(LQ.__file__), "tool_sha256": sha(WT / "tools" / "filon_reference.py"),
           "plan": str(plan_p), "plan_sha256": sha(plan_p), "host": socket.gethostname(), "basis_unchanged": bu}
    if hdr["tool_sha256"] != TOOL_SHA:
        raise SystemExit("the tool has another SHA-256")
    cache = {}
    for lid in mine:
        L = pl["leaves"][lid]
        p = Path(out_dir) / L["code"] / f"{L['unit']}_g{L['index']}_L{L['k']:03d}.json"
        if p.exists():
            raise SystemExit(f"{p} exists")
        key = (L["unit"], L["index"])
        if key not in cache:
            rec, _ = load_capture(*key)
            doc = json.loads(Path(L["replay"]).read_text())
            xs0, xs1 = (fx(v) for v in doc["x_span"])
            cache = {key: (rec, R4.call_knots(rec, xs0, xs1)[0])}
        rec, edges = cache[key]
        t0 = time.perf_counter()
        try:
            r = one_leaf(LQ, R4, gl, rec, edges, L)
        except Exception as e:  # noqa: BLE001
            import traceback

            r = {"error": repr(e)[:300], "traceback": traceback.format_exc()[-1500:]}
        r.update({"id": lid, "leaf": L, "wall_s": time.perf_counter() - t0,
                  "written": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "header": hdr})
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(r, indent=1))
        print(f"{lid}: {r.get('rule')} settled {r.get('v4', {}).get('settled')} pieces {L['n_pieces']} "
              f"{r['wall_s']:.1f} s{' ERROR ' + r['error'] if 'error' in r else ''}", flush=True)


def probe(out_p):
    import AdaptiveLevin.levin_quadrature as LQ
    import leafref_v4 as R4
    from ref48_add import gl

    pl = json.loads((D5 / "state" / "plan_refs_diag5.json").read_text())["leaves"]
    ids = [i for i in pl if pl[i]["code"] == "07d"]
    # three probes: the leaf with the most pieces, a median one, a one-piece one
    ids.sort(key=lambda i: pl[i]["n_pieces"])
    picks = [ids[-1], ids[len(ids) // 2], ids[0]]
    out = {}
    for i in picks:
        L = pl[i]
        rec, _ = load_capture(L["unit"], L["index"])
        doc = json.loads(Path(L["replay"]).read_text())
        edges = R4.call_knots(rec, *(fx(v) for v in doc["x_span"]))[0]
        G = R4.Integrand(LQ, rec)
        a, b = fx(L["start"]), fx(L["end"])
        xs = np.linspace(a, b, 48 * 64)
        t0 = time.perf_counter(); G.g_on(xs); dt = time.perf_counter() - t0
        t1 = time.perf_counter()
        r = one_leaf(LQ, R4, gl, rec, edges, L)
        out[i] = {"n_pieces": L["n_pieces"], "us_per_eval": 1e6 * dt / len(xs), "full_wall_s": time.perf_counter() - t1,
                  "rule": r["rule"], "evals": r["evals"], "settled": r["v4"]["settled"]}
        print(i, out[i], flush=True)
    Path(out_p).write_text(json.dumps(out, indent=1))


def main():
    mode = sys.argv[1]
    if mode == "plan":
        plan(sys.argv[2])
    elif mode == "probe":
        probe(sys.argv[2])
    elif mode == "run":
        run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    else:
        raise SystemExit("mode: plan | probe | run")


if __name__ == "__main__":
    main()
