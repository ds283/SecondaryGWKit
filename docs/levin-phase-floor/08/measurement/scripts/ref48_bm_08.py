"""levin-phase-floor prompt 08 Part A (section 2.3): the 48-point second pass on B-M leaves, by
state/rule_ref48_and_topup_08.md section 1. New in 08 Part A.

Modes:
  select OUT_JSON SPEC:DIR [SPEC:DIR ...]   the leaves the rule takes, with the reason ((a) undecided and decidable,
                                            (b) understates), and those "at the reference's noise floor"; no integrand.
  run SELECTION_JSON I N OUT_DIR            worker I of N (leaves dealt greedily by pieces): ref48 as diag5's one_leaf
                                            forms it (``gl`` of ref48_add.py, byte for byte), sigma_hat the record's.
Usage: PYTHONPATH=<tree> python -B ref48_bm_08.py MODE ...
"""

import json
import math
import sys
import time
from fractions import Fraction as F
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov08 import check_module, header_dict  # noqa: E402

fx = float.fromhex
S48 = float(np.sum(np.polynomial.legendre.leggauss(48)[1] ** 2))


def verdict(D, te, eps):
    if D >= abs(te) + eps:
        return "bounded"
    if D < abs(te) - eps:
        return "understates"
    return "undecided"


def select(out_p, pairs):
    rows, floor = [], []
    for sp, d in pairs:
        spec = {l["id"]: l for l in json.loads(Path(sp).read_text())["leaves"]}
        for p in sorted(Path(d).glob("*.json")):
            doc = json.loads(p.read_text())
            r = doc.get("ref")
            if doc.get("error") or not r:
                continue
            settled = (r["rule"] == "v4" and r["v4"]["settled"]) or (r["rule"] == "ref48")
            if r["rule"] != "v4" or not settled:
                continue  # ref48 already read (v4 unsettled)
            cen = doc["census"]
            D = F(fx(cen["budget_err"]))
            te = F(fx(doc["levels_N"]["Q"])) - F(fx(r["ref"]))
            eps = F(fx(r["eps_ref"]))
            v = verdict(D, te, eps)
            a, b = fx(cen["start"]), fx(cen["end"])
            k = doc.get("n_knots") or 0
            n48 = 2 * r["sigma_hat"] * math.sqrt(S48 / 4096 * (b - a) ** 2 / (k + 1))
            ent = {"id": doc["id"], "file": str(p), "spec": str(sp), "capture": spec[doc["id"]]["capture"],
                   "start": cen["start"], "end": cen["end"], "V": cen["V"], "sigma_hat": r["sigma_hat"],
                   "n_pieces": k + 1, "verdict_v4": v, "noise48_min": n48}
            if v == "understates":
                rows.append(dict(ent, reason="b"))
            elif v == "undecided":
                if n48 >= float(abs(D - abs(te)) + eps):
                    floor.append(ent)
                else:
                    rows.append(dict(ent, reason="a"))
    doc = {"header": header_dict(__file__, inputs=[Path(s) for s, _ in pairs]), "leaves": rows,
           "at_noise_floor": floor}
    Path(out_p).write_text(json.dumps(doc, indent=1))
    print(f"{len(rows)} to read ((a) {sum(1 for r in rows if r['reason'] == 'a')}, (b) "
          f"{sum(1 for r in rows if r['reason'] == 'b')}); {len(floor)} at the reference's noise floor; "
          f"pieces summed {sum(r['n_pieces'] for r in rows)}")


def deal(rows, n):
    order = sorted(range(len(rows)), key=lambda i: (-rows[i]["n_pieces"], rows[i]["id"]))
    load, share = [0] * n, [[] for _ in range(n)]
    for i in order:
        k = load.index(min(load))
        share[k].append(i)
        load[k] += rows[i]["n_pieces"]
    return share


def run(sel_p, part, nparts, out_dir):
    import AdaptiveLevin.levin_quadrature as LQ

    check_module(LQ)
    import a2_loader_08 as A2L

    R4 = A2L.load("leafref_v4")
    sys.path.insert(0, str(HERE / "from_07d_a2_addendum"))
    from ref48_add import gl  # noqa: E402

    sel = json.loads(Path(sel_p).read_text())["leaves"]
    mine = [sel[i] for i in deal(sel, nparts)[part]]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hdr = header_dict(__file__, inputs=[Path(sel_p), Path(R4.__file__), HERE / "from_07d_a2_addendum" / "ref48_add.py"])
    caps = {}
    for L in mine:
        p = out_dir / (L["id"].replace("|", "_").replace(":", "_").replace("#", "_") + ".json")
        if p.exists():
            raise SystemExit(f"{p} exists")
        key = L["capture"]["sha256"]
        if key not in caps:
            caps = {key: R4.load_capture(L["capture"])}
        rec = caps[key]
        lo, hi = min(rec["x_span"]), max(rec["x_span"])
        edges, _, _ = R4.call_knots(rec, lo, hi)
        a, b = fx(L["start"]), fx(L["end"])
        kn = R4.interior(edges, a, b)
        brk = [a] + (kn or []) + [b]
        G = R4.Integrand(LQ, rec)
        sig = L["sigma_hat"]
        t0 = time.perf_counter()
        levels = {}
        for n in (512, 1024):
            levels[n] = gl(G, brk, n)
        c = abs(levels[1024][0] - levels[512][0])
        noise = 2 * sig * math.sqrt(levels[1024][1])
        finest, moving = 1024, None
        if c > noise:
            levels[2048] = gl(G, brk, 2048)
            c = abs(levels[2048][0] - levels[1024][0])
            noise = 2 * sig * math.sqrt(levels[2048][1])
            finest, moving = 2048, c > noise
        doc = {"header": hdr, "id": L["id"], "reason": L["reason"], "n_pieces": len(brk) - 1, "sigma_hat": sig,
               "levels": {str(n): {"I": v[0].hex(), "sum_w2": v[1]} for n, v in levels.items()},
               "finest": finest, "ref48": levels[finest][0].hex(), "change": c, "noise": noise,
               "eps48": (c + noise).hex(), "moving_at_2048": moving, "evals": G.n_eval,
               "wall_s": time.perf_counter() - t0}
        p.write_text(json.dumps(doc, indent=1))
        print(f"{L['id']}: {finest} moving {moving} {doc['wall_s']:.1f} s", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "select":
        select(sys.argv[2], [x.split(":", 1) for x in sys.argv[3:]])
    elif sys.argv[1] == "run":
        run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
    else:
        raise SystemExit("mode: select | run")
