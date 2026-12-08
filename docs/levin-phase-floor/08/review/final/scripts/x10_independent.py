"""Final review (levin-phase-floor 08 Part C, §C.2; new in 08): X10's independent check. Read only but for OUT_JSON.

usage (cwd the worktree; PYTHONPATH the worktree; -B):  python -B x10_independent.py OUT_JSON

The draw is the one final/x10_draw_seed.md fixed before it was made (its SHA-256 asserted). For each drawn census call
the captured integrand is loaded (bytes at capture.path/offset/length, SHA-256 checked; unpickled with ray.cloudpickle
and the census harness's lru_cache rebuild, the worktree's docs/levin-phase-floor/07d/census/scripts/harness.py,
SHA-256 asserted, loaded as module "harness"), and its knot list is read by my own route, which uses neither
tools.filon_reference.production_edges nor knots_add.call_knots_add:
  - group call: by name through the closures: theta's `active` -> each constituent's phase `_spline.t` and its
    `_leading._table`; each component f[i]'s `terms_at` (its __wrapped__) -> `G_factor._Gk.sin_amplitude._spline.t`,
    and `q_factor`/`r_factor` `._f._friction_F._table` where present; every distinct table's nodes `_u_asc`, the
    midpoints lo + (hi - lo)/2 of adjacent nodes, and `_breaks`; the values strictly inside the span, sorted,
    merged left to right where closer than 1e-9 to the last kept value (the span's lower end kept first), the last
    dropped if within 1e-9 of the upper end.
  - three-Bessel call: on every component f[i] whose closure, or whose `Levin_f` cell's closure, holds mod_Gk, mod_Tk,
    k, q, r, cs (the cosine component's f[0] is Levin_f; the sine component's f[1] wraps it; second attempt): the
    amplitude objects (the phase group's phases with its coefficients; mod_Gk with k.k; mod_Tk with q.k*cs and with
    r.k*cs); for each, log(x_star/c) where x_star > 0, and where its near region exists and the span reaches it
    (c*exp(lo) < x_star) the breakpoints of its r and ell interpolants less log c; the distinct values strictly
    inside the span, sorted.
The list's SHA-256 (JSON of the hex list, separators "," and ":") is compared with 08's census record of the call
(knots_08.x10.sha256_passed and sha256_reader, read through my index08.json, line SHA-256 checked), and with
knots_lists_add.json. Beside it (for X9): each returned region of the call in the census's region pickle (record
SHA-256 checked), my count of the list's knots strictly inside its span against the pickle's knots_inside_08.
"""
import hashlib, importlib.util, json, math, os, pickle, random, sys
from collections import Counter
from pathlib import Path

import numpy as np

M = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var")
WT = Path("/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43")
FIN = M / "levin-phase-floor-08/review/final"
SEEDF = FIN / "x10_draw_seed.md"
SEED_SHA = "1950023e954e2632df756bd6163d02eedb54a804b1d6ede746c04407d09a4a80"
RDIR = M / "levin-phase-floor-08/measurement-add/out/replays/VKDH5"
KLA = WT / "docs/levin-phase-floor/08/measurement-add/state/knots_lists_add.json"
RC = M / "runs/levin-phase-floor-08-census-20261202T184219"
SHA_C = "8817b441023af67303b99e2bddd43ddd44a857dea3372df6f3bccfc5324d5d22"
HARN = WT / "docs/levin-phase-floor/07d/census/scripts/harness.py"
HARN_SHA = "17f66120b9b63f452a427532d74d28e2698769b2a1c60449a86e0c8abae76721"
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(SEEDF) == SEED_SHA and sha(HARN) == HARN_SHA
spec = importlib.util.spec_from_file_location("harness", HARN)
_H = importlib.util.module_from_spec(spec); sys.modules["harness"] = _H; spec.loader.exec_module(_H)
import ray.cloudpickle as cp  # noqa: E402  (the module only; no Ray runtime is started)


def lsha(xs):
    return hashlib.sha256(json.dumps([float(v).hex() for v in xs], separators=(",", ":")).encode()).hexdigest()


def cells(fn):
    fn = getattr(fn, "__wrapped__", fn)
    if getattr(fn, "__closure__", None) is None:
        return {}
    out = {}
    for n, c in zip(fn.__code__.co_freevars, fn.__closure__):
        try:
            out[n] = c.cell_contents
        except ValueError:
            pass
    return out


def group_knots(rec):
    a, b = (float(v) for v in rec["x_span"])
    xs, tables = set(), {}
    for _, fac in cells(rec["theta"]["theta"])["active"]:
        xs.update(float(t) for t in fac.phase._spline.t)
        tables[id(fac.phase._leading._table)] = fac.phase._leading._table
    for f in rec["f"]:
        ta = cells(f).get("terms_at")
        if ta is None:
            continue
        cl = cells(ta)
        G = cl.get("G_factor")
        if G is not None and hasattr(G, "_Gk"):
            xs.update(float(t) for t in G._Gk.sin_amplitude._spline.t)
        for nm in ("q_factor", "r_factor"):
            o = cl.get(nm)
            ff = getattr(o, "_f", None)
            if ff is not None and hasattr(ff, "_friction_F"):
                tables[id(ff._friction_F._table)] = ff._friction_F._table
    for t in tables.values():
        u = np.asarray(t._u_asc, dtype=float)
        xs.update(u.tolist())
        xs.update((u[:-1] + (u[1:] - u[:-1]) / 2).tolist())
        if t._breaks is not None:
            xs.update(float(v) for v in np.asarray(t._breaks).ravel())
    kept = [a]
    for v in sorted(v for v in xs if a < v < b):
        if v - kept[-1] > 1e-9:
            kept.append(v)
    if len(kept) > 1 and b - kept[-1] <= 1e-9:
        kept.pop()
    return kept[1:], len(tables)


def analytic_knots(rec):
    lo, hi = min(rec["x_span"]), max(rec["x_span"])
    grp = rec["theta"]["theta"].__self__
    out, comps = set(), []
    for f in rec["f"]:
        cl = cells(f)  # the cosine component's f[0] is Levin_f itself; the sine component's f[1] wraps it
        if not {"mod_Gk", "mod_Tk", "k", "q", "r", "cs"} <= set(cl) and cl.get("Levin_f") is not None:
            cl = cells(cl["Levin_f"])
        if not {"mod_Gk", "mod_Tk", "k", "q", "r", "cs"} <= set(cl):
            comps.append(False); continue
        comps.append(True)
        objs = list(zip(grp.phases, grp.coefficients)) + [(cl["mod_Gk"], cl["k"].k), (cl["mod_Tk"], cl["q"].k * cl["cs"]),
                                                          (cl["mod_Tk"], cl["r"].k * cl["cs"])]
        for o, c in objs:
            co = o._corrections
            if co.x_star > 0:
                out.add(math.log(co.x_star / c))
            if co.near is not None and c * math.exp(lo) < co.x_star:
                for it in (co._r_interp, co._ell_interp):
                    if it is not None:
                        out.update(float(B) - math.log(c) for B in np.asarray(it.breakpoints).ravel())
    return sorted(v for v in out if lo < v < hi), comps


def main():
    out = Path(sys.argv[1])
    KL = json.load(open(KLA))["calls"]
    pop = {}
    for fn in sorted(os.listdir(RDIR)):
        r = json.load(open(RDIR / fn))
        cap = r["capture"]
        if r["sid"].startswith("cap:"):
            name = f"{cap['unit']}|g{cap['index']}"
        else:
            name = cap["census"]
            if not (isinstance(name, str) and name.startswith("h-") and "|" in name):
                continue
        if name in pop:
            continue
        unit, c_ = name.split("|")
        kind = "group" if c_[0] == "g" else ("J" if " J" in r["notify_label"] else "Y" if " Y" in r["notify_label"] else "?")
        pop[name] = dict(file=fn, sid=r["sid"], rtol=unit.split("-")[1] + "-" + unit.split("-")[2], kind=kind,
                         empty=KL[r["sid"]]["new_n"] == 0, capture=cap, label=r["notify_label"])
    rng = random.Random(804081204)
    drawn, strata_sizes = [], {}
    for rt in ("1e-7", "1e-8"):
        P = lambda pred: sorted(n for n, v in pop.items() if v["rtol"] == rt and pred(v))
        ge = P(lambda v: v["kind"] == "group" and v["empty"])
        plan = [("group non-empty", P(lambda v: v["kind"] == "group" and not v["empty"]), 5),
                ("J non-empty", P(lambda v: v["kind"] == "J" and not v["empty"]), 2),
                ("Y non-empty", P(lambda v: v["kind"] == "Y" and not v["empty"]), 2),
                ("analytic empty", P(lambda v: v["kind"] in ("J", "Y") and v["empty"]), 2 + (0 if ge else 1)),
                ("group empty", ge, 1 if ge else 0)]
        for nm, cand, n in plan:
            strata_sizes[f"{rt} {nm}"] = len(cand)
            for x in (rng.sample(cand, n) if n else []):
                drawn.append((rt, nm, x))
    ix = json.load(open(FIN / "index08.json"))
    assert ix["sha256"] == SHA_C
    ck = open(RC / "checkpoint.jsonl", "rb")
    res = []
    for rt, nm, name in drawn:
        v = pop[name]; cap = v["capture"]
        with open(cap["path"], "rb") as f:
            f.seek(cap["offset"]); raw = f.read(cap["length"])
        cap_ok = hashlib.sha256(raw).hexdigest() == cap["sha256"]
        rec = cp.loads(raw)
        if v["kind"] == "group":
            ks, extra = group_knots(rec)
        else:
            ks, extra = analytic_knots(rec)
        mine = lsha(ks)
        unit, c_ = name.split("|")
        key = f"{unit.split('-', 3)[3]}@{rt}"
        e = ix["units"][key]
        ck.seek(e[0]); line = ck.read(e[1])
        assert hashlib.sha256(line).hexdigest() == e[2]
        d = json.loads(line)["data"]
        lst = d["calls"] if c_[0] == "g" else d["other_calls"]
        (c,) = [x for x in lst if x["index"] == int(c_[1:])]
        x10 = c["knots_08"]["x10"]
        span_eq = [float(t).hex() for t in rec["x_span"]] == [t["hex"] for t in c["x_span"]]
        # X9 cross-check: my count of the list's knots inside each returned region of this call
        with open(RC / d["pickle"], "rb") as g:
            g.seek(d["pickle_offset"]); rp = g.read(d["pickle_length"])
        assert hashlib.sha256(rp).hexdigest() == d["pickle_record_sha256"]
        p = pickle.loads(rp)
        (rg,) = [x for x in p["regions" if c_[0] == "g" else "other_regions"] if x["index"] == int(c_[1:])]
        kk = np.array(ks, dtype=float)
        inside_mine = [int(((kk > min(s, t)) & (kk < max(s, t))).sum()) for s, t in zip(rg["start"].tolist(), rg["end"].tolist())]
        inside_eq = inside_mine == rg["knots_inside_08"].astype(int).tolist()
        row = dict(stratum=f"{rt} {nm}", census=name, sid=v["sid"], kind=v["kind"], label=v["label"], capture_sha_ok=cap_ok,
                   x_span_equal_census=span_eq, n_mine=len(ks), sha_mine=mine, n_census=x10["n_passed"],
                   sha_passed=x10["sha256_passed"], sha_reader=x10["sha256_reader"], sha_knots_lists_add=KL[v["sid"]]["knots_sha256"],
                   equal_passed=mine == x10["sha256_passed"], equal_reader=mine == x10["sha256_reader"],
                   equal_knots_lists_add=mine == KL[v["sid"]]["knots_sha256"], route_extra=extra,
                   num_knot_checks=c["num_knot_checks"], n_regions=len(inside_mine),
                   regions_with_knots_mine=sum(1 for z in inside_mine if z), x9_inside_equal=inside_eq)
        res.append(row)
        print(f"{row['stratum']:22} {name:26} {v['kind']:5} n {len(ks):5} census {x10['n_passed']:5} "
              f"passed {row['equal_passed']} reader {row['equal_reader']} lists_add {row['equal_knots_lists_add']} "
              f"cap {cap_ok} span {span_eq} checks {c['num_knot_checks']} inside_eq {inside_eq} {extra}", flush=True)
    summ = dict(n=len(res), all_equal=all(r["equal_passed"] and r["equal_reader"] and r["capture_sha_ok"]
                                         and r["x_span_equal_census"] for r in res),
                all_inside_equal=all(r["x9_inside_equal"] for r in res),
                by_stratum=dict(Counter(r["stratum"] for r in res)), n_empty=sum(r["n_mine"] == 0 for r in res))
    out.write_text(json.dumps(dict(script_sha256=sha(__file__), seed_file_sha256=SEED_SHA, strata_sizes=strata_sizes,
                                   summary=summ, rows=res), indent=1))
    print("strata sizes", strata_sizes); print("summary", summ)


if __name__ == "__main__":
    main()
