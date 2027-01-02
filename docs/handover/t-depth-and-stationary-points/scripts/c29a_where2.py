"""
handover prompt 29a: where in a sampled call the readings disagree, and where the consumed rate leaves the exact one. A diagnosis of calls
already scored: it changes no verdict. The row is made again by c29a_row.row, unedited, and must return the sampled call's value and error bit for bit.

- END VALUES. The integrand at each end of the call as the integrator and the references read it, and 1 ulp and 1e-13 inside; and the
  factors there: T's frequency, the background's w, c_s^2 and H.
- BLOCKS (--blocks). Each FCC reading of the call again in blocks of 16 segments (tools/filon_reference.py's own chunk function), so that
  the blocks' sum is the stored reading; the blocks where two readings differ by more than 0.002 of the declared error are listed.
- INSIDE. The same call with its callables read no nearer an end than 1 ulp inside it: the one-sided limit. Production's integrator on it, with every
  argument as in production; and the FCC and QAWO readings of the first and last blocks. Nothing of production is changed: the callables are wrapped here.
- RATES (always). At Part B's points, and at 400 places: the consumed rate against the exact one, for the group and for each factor.

c29a_where2.py is c29a_where.py with one change: a case lists every point of its group above its response, and only those inside the sampled call are
compared. c29a_where.py asked T's piece of this call for points in other sub-intervals, and raised on three calls.

    python -B c29a_where2.py --case CASE.json --cell CELL.json --out OUT.json [--blocks]
"""

import argparse
import importlib
import json
import time
import warnings
from math import exp, inf, nextafter

import c29a_refs as F
import c29a_row as R
import h29a_common as H
import numpy as np
from mpmath import mp

B = 16


def inside(c):
    lo, hi = sorted(map(float, c["x_span"]))
    a, b = nextafter(lo, inf), nextafter(hi, -inf)

    def wrap(fn):
        def g(x):
            return fn(np.clip(x, a, b)) if isinstance(x, np.ndarray) else fn(min(max(float(x), a), b))

        return g

    return dict(c, f=[wrap(f) for f in c["f"]], theta={k: wrap(v) if callable(v) else v for k, v in c["theta"].items()})


def blocks(FR, c, edges, impl, n, factor, which):
    """{block: real value}; a block is B segments of the call's edges, `factor` times as many where they are halved."""
    st = FR._route_b_state(c, edges)
    fn = FR._route_b_fcc_chunk if impl == "fcc" else FR._route_b_qawo_chunk
    m = len(edges) - 1
    with mp.workdps(FR.DPS):
        return {j: fn(st, j * B * factor, min((j + 1) * B * factor, m), n)[0].real for j in which}


def main():
    ap = argparse.ArgumentParser()
    for x in ("case", "cell", "out"):
        ap.add_argument(f"--{x}", required=True)
    ap.add_argument("--blocks", action="store_true")
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    case, cell = json.loads(open(a.case).read()), json.loads(open(a.cell).read())
    t0 = time.time()
    res, calls, made = R.row(case["model"], case["k"], case["q"], case["r"], case["z_r"], "new")
    hit = [x for x in calls if x["label"] == case["group"] and min(x["call"]["x_span"]) < case["u"] < max(x["call"]["x_span"])]
    assert len(hit) == 1
    c, got = hit[0]["call"], hit[0]["result"]
    same = (float(got["value"]), float(got["abserr"])) == (cell["raw_value"], cell["raw_abserr"])
    assert same, (got["value"], cell["raw_value"])
    abserr = cell["raw_abserr"]
    lo, hi = sorted(map(float, c["x_span"]))
    f = made["M"]["model"].functions
    out = dict(case=case, same_as_the_cell=same, span=[lo, hi], declared_error=abserr)
    # the ends
    sign, s = {"G": 0, "q": 0, "r": 0}, "+" + case["group"]
    for p, q in zip(s[::2], s[1::2]):
        sign[q] = 1 if p == "+" else -1
    T = {n: fn.segment_for(hi, lo) for n, fn in zip("qr", made["fns"]) if sign[n]}
    G = made["policy"].functions.phase if sign["G"] else None
    th, (fs, fc) = c["theta"], c["f"]
    ends = {}
    for name, e, way in (("top", hi, -inf), ("bottom", lo, inf)):
        ends[name] = []
        for x in (e, nextafter(e, way), e + (-1e-13 if way < 0 else 1e-13)):
            z = exp(x) - 1.0
            ends[name].append(dict(x=x, from_end=x - e, f_sin=float(fs(x)), f_cos=float(fc(x)), rate=float(th["theta_deriv"](x)), theta_mod_2pi=float(th["theta_mod_2pi"](x)), z=z,
                                   wBackground=float(f.wBackground(z)), wPerturbations=float(f.wPerturbations(z)), Hubble=float(f.Hubble(z)), omega={n: float(t.omega(x, z_is_log=True)) for n, t in T.items()}))  # fmt: skip
        x0, x1 = ends[name][:2]
        ends[name][0]["against_inside"] = {k: x0[k] / x1[k] - 1 for k in ("f_sin", "f_cos", "rate", "wBackground", "wPerturbations", "Hubble") if x1[k]}
    out["ends"] = ends
    declared = [float(u) for u in cell.get("declared", [])] or sorted({float(v) for fn in made["fns"] for v in getattr(fn, "break_points", [])})
    out["T_break_points"], out["ends_on_a_break_point"] = declared, dict(top=hi in declared, bottom=lo in declared)
    # the integrator on the one-sided call
    L = importlib.import_module("ComputeTargets.QuadSourceIntegral").adaptive_levin_sincos
    d = inside(c)
    w = L(c["x_span"], d["f"], theta=d["theta"], **dict(c["kw"], notify_label="inside"))
    brief = lambda g: dict(value=float(g["value"]), abserr=float(g["abserr"]), regions=[[float(r.start), float(r.end), int(r.depth), float(r.value)] for r in g["regions"]])
    out["integrator"], out["integrator_inside"] = brief(got), brief(w)
    # the rates
    parts = F.exact_rate(made, case["group"])
    names = [n for n in "Gqr" if sign[n]]

    def rates(x):
        use = {n: float(t.omega(x, z_is_log=True)) * exp(x) for n, t in T.items()}
        if G is not None:
            use["G"] = float(G.theta_deriv(x, x_is_log=True, log_derivative=True))
        exact = {n: float(p.read_t(x).alpha) for n, (_, p) in zip(names, parts)}
        tot_u, tot_e = sum(sign[n] * use[n] for n in names), sum(s_ * exact[n] for n, (s_, _) in zip(names, parts))
        return dict(x=x, consumed=float(th["theta_deriv"](x)), consumed_sum=tot_u, exact=tot_e, factors={n: abs(use[n]) / abs(exact[n]) - 1 for n in names}, moved={n: abs(use[n]) - abs(exact[n]) for n in names})

    out["rates_at_points"] = []
    points = [x for x in case["exact"] + cell["consumed_roots"] if lo < x < hi]
    out["points_outside_the_call"] = [x for x in case["exact"] if not lo < x < hi]
    for x in points:
        h = 1e-5
        r = rates(x)
        r["exact_slope"] = (rates(x + h)["exact"] - rates(x - h)["exact"]) / (2 * h) if lo < x - h and x + h < hi else None
        out["rates_at_points"].append(r)
    xs = np.linspace(lo, hi, 402)[1:-1]
    worst = {n: [0.0, None] for n in names}
    for x in map(float, xs):
        try:
            r = rates(x)
        except Exception:  # noqa: BLE001  (outside an exact phase's domain)
            continue
        for n in names:
            if abs(r["factors"][n]) > worst[n][0]:
                worst[n] = [abs(r["factors"][n]), x]
    out["worst_factor"] = worst
    print(f"row, ends, integrator, rates {time.time() - t0:.0f} s", flush=True)
    if a.blocks:
        from tools import filon_reference as FR

        edges, _ = F.graded(c, F.edges_of(c), cell["consumed_roots"])
        assert len(edges) == cell["n_edges"] + cell["edges_added"]
        fine = sorted({*edges, *(0.5 * (p + q) for p, q in zip(edges, edges[1:]))})
        nb = -(-(len(edges) - 1) // B)
        ref = mp.mpf(cell["readings"]["fcc|2"]["value_30"])
        kinds = [("fcc", 1, edges, 1, "fcc|1"), ("fcc", 2, edges, 1, "fcc|2"), ("fcc", 1, fine, 2, "fcc halved|1"), ("fcc", 2, fine, 2, "fcc halved|2")]
        got_b, check = {}, {}
        for impl, n, e, k, lab in kinds:
            got_b[lab] = blocks(FR, c, e, impl, n, k, range(nb))
            if lab in cell["readings"]:
                check[lab] = float((mp.fsum(got_b[lab].values()) - mp.mpf(cell["readings"][lab]["value_30"])) / abserr)
            print(lab, f"{time.time() - t0:.0f} s", flush=True)
        out["blocks"] = dict(n=nb, sum_less_stored_reading_over_declared=check, listed=[])
        for j in range(nb):
            v = {k: float((g[j] - got_b["fcc|2"][j]) / abserr) for k, g in got_b.items()}
            if max(map(abs, v.values())) > 2e-3:
                out["blocks"]["listed"].append(dict(block=j, span=[edges[j * B], edges[min((j + 1) * B, len(edges) - 1)]], less_fcc2_over_declared=v))
        # the first and last blocks of the one-sided call
        out["one_sided"] = {}
        for j in sorted({0, nb - 1}):
            e = out["one_sided"][str(j)] = dict(span=[edges[j * B], edges[min((j + 1) * B, len(edges) - 1)]])
            turn = abs(th["theta"](e["span"][1]) - th["theta"](e["span"][0]))
            e["turn"] = float(turn)
            for impl, n, g, k, lab in kinds + ([("qawo", 1, edges, 1, "qawo|1"), ("qawo", 2, edges, 1, "qawo|2")] if turn < 1e7 else []):
                i = blocks(FR, d, g, impl, n, k, [j])[j]
                o = got_b[lab][j] if lab in got_b else blocks(FR, c, g, impl, n, k, [j])[j]
                e[lab] = dict(as_read_less_fcc2=float((o - got_b["fcc|2"][j]) / abserr), inside_less_fcc2=float((i - got_b["fcc|2"][j]) / abserr))
        # the call's readings with both end blocks one-sided, and the integrator against them
        total = {}
        for _, _, _, _, lab in kinds:
            t = mp.fsum(got_b[lab].values()) + mp.fsum(mp.mpf(out["one_sided"][j][lab]["inside_less_fcc2"] - out["one_sided"][j][lab]["as_read_less_fcc2"]) * abserr for j in out["one_sided"])
            total[lab] = dict(value=mp.nstr(t, 25), less_stored_fcc2=float((t - ref) / abserr), integrator_less_it=float((mp.mpf(float(got["value"])) - t) / abserr), integrator_inside_less_it=float((mp.mpf(float(w["value"])) - t) / abserr))
        out["readings_inside"] = total
    out.update(seconds=time.time() - t0, provenance=H.provenance(__file__))
    H.write_json(a.out, out)
    print("ok", flush=True)


if __name__ == "__main__":
    main()
