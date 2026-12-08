"""levin-phase-floor prompt 08 section 6: one pass over 08's census (and 07d's census beside it, by state/index_07d.json,
each line's SHA-256 checked) gathering what X2, X3, X5, X9 and the descriptive items need. Copied from 07d's score_07d.py
(a record, not edited), changed only where marked "prompt 08": the before is 07d's census (07d's ``r07d`` keeps its
labels: its "07d" reads this census and its "07c" reads 07d's census); the 720 are the rows whose 1e-7 call shows a sign
change in 07d's census's 06a scan; a unit is untouched iff every call's num_knot_checks is 0 (X1's rule); and each unit
also carries ``r08`` (r08_unit below): the four counts by kind; X9 on every returned region (the population: type Levin,
``trusted`` true, ``knots_inside_08`` >= 1; each checked for knot_m_08 = knots_inside_08, D + |K - Q| equal by hex to the
declared resolution, value kind "knots" with value K at m >= 5 and "quarters" with value Q at 1-4), by call kind
(group; analytic J, the cosine component; analytic Y, the sine component), knot band and V/pi band (V the first build's
phase span of the leaf's own solve in the 07a record, matched by span; "unknown" where none); re-solved returned leaves
outside the population by value kind, trust and floor limit; per acted call the share of its abserr the re-solved leaves
declare; analytic acted calls whose abserr equals 07d's (hex) with their leaves' D and |K - Q|; and every call whose value
moved past the sum of the two codes' abserrs (exact Fractions), with its identity. 07d's text follows.

levin-phase-floor prompt 07d section 6: one pass over 07d's census (and 07c's census beside it, by state/index_07c.json,
each line's SHA-256 checked) gathering what Z2, Z3, Z5 and the descriptive items need. Copied from 07c's score_07c.py (a
record, not edited), changed only where marked "prompt 07d": the before is 07c's census (every "07b" below reads "07c",
every "07c" reads "07d"); the 720 are the rows whose 1e-7 call shows a sign change in 07c's census's 06a scan; a unit is
untouched iff every call's num_cc_solves is 0 (Z1's rule); and each unit also carries ``r07d`` (the four counts by kind;
calls acted, route-changed and noise-set; window stops (``guard_07.n_windows_stopped``) at 07d and at 07c; chase stops,
stopped leaves and the sum of the stopped leaves' e' as returned at 07d and at 07c, the latter from 07c's region pickle,
read by the index's pointer with its SHA-256 checked). The module-level ``SIX`` is not read by this script (07c's was
not either); 07a's diagnostics in the records carry the gate's threshold as the worker read it. 07c's text follows.

levin-phase-floor prompt 07c section 6: one pass over 07c's census (and 07b's census beside it, by state/index_07b.json,
each line's SHA-256 checked) gathering what Y2, Y3, Y5, Y9 and the descriptive items need. Copied from 07b's score_07b.py
(a record, not edited), changed only where marked "prompt 07c": the before is 07b's census (every "07a" below reads
"07b", every "07b" reads "07c"); the 720 are the rows whose 1e-7 call shows a sign change in 07b's census's 06a scan;
per unit the stop's records are aggregated (``r07c``: per call the three counts, by kind; every stopped leaf from the
pickle's ``chase_07c`` arrays by kind, route, trust before the stop and depth; the share and r of each; every call's
carrying stopped leaf where its ``converged`` differs from 07b's); a unit is untouched iff every call's num_chase_stops is
0. The depth-20 descent (07b's r07b_unit) is kept as it is: a call is kept when its ``converged`` differs from the before's
or it is unconverged here, and its depth-20 leaves listed with their route and whether each lies inside a leaf the rate
rules refused (Y9 (i)). 07b's text follows.

levin-phase-floor prompt 07b section 6: one pass over 07b's census (and 07a's census beside it, by state/index_07a.json,
each line's SHA-256 checked) gathering what U2, U3, U5 and the descriptive items need. Copied from 07a's score_07a.py (a
record, not edited), changed only where marked "prompt 07b": the before is 07a's census; the 720 are the rows whose 1e-7
call shows a sign change in 07a's census's 06a scan (as 07a took them from 07's); every unit's pickle is read, and per
unit the rate rules' evaluations are aggregated (``r07b``: refusals and evaluations by kind, rule and depth, q histograms
by kind and rule, every edge refusal in full); a call is also kept when its ``converged`` differs from 07a's or it is
unconverged at 07b, and then its depth-20 leaves are listed with their route (Levin; a window piece; a guarded leaf;
Clenshaw-Curtis otherwise) and whether each lies inside a leaf the rate rules refused (``depth20``). U1 and U8 are
compare_07b.py's and score_u8_07b.py's, U4/U6 score_v4_07b.py's and score_refs_07b.py's, U7 xcheck_07b.py's; this script
decides no verdict (summarise_07b.py does). 07a's text follows.

levin-phase-floor prompt 07a section 6: one pass over the census h (and 07's census beside it, by state/index_07.json,
each line's SHA-256 checked) gathering what W2, W3, W5 and the descriptive items need. New in 07a, after 07's
score_07.py (a record, not edited), whose V2 and V3 extraction (scan_07 against the returned leaves and the located
roots) it keeps. Read only. W1, W7 and the classing are compare_07a.py's (out/stop3/), W4 score_v4_07a.py's, W6
xcheck_07a.py's; this script decides no verdict (summarise_07a.py does, by state/predictions.md).

Per unit: rtol, row, band, k, in the 720 (07's census scan at 1e-7, as 07 defined the 720), status, unit times, totals,
row depth and group regions at h and at 07. Per call, kept when it carries anything W2, W3, W5 or a descriptive item
reads: its route_07a summary (solves changed by class, the partition counts, forced and gated, the Clenshaw-Curtis
regions with a Levin half, the margins, the largest |theta| at a gated end), every changed solve in full from the
pickle (``changed_all``: V, 07's estimate, direction, role, class), guard_07 at h and 07 (points, windows with their stop
records, unlocated minima, guarded counts), converged, value, abserr, depth and regions at both, the scan (V2's listed
leaves with their window and guard flags, V3's sign changes and h), and an unconverged call's flag measures.

Usage: PYTHONPATH=<tree h>:<scripts> python -B score_07a.py RUN_DIR OUT_JSON [--processes N]
"""

import argparse
from collections import Counter  # prompt 07b
import hashlib
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov import CHECKPOINT07_SHA256, RUN07, WIDER, header, sha256  # noqa: E402
from prov import CHECKPOINT07A_SHA256, RUN07A  # noqa: E402  prompt 07b
from prov import CHECKPOINT07B_SHA256, RUN07B  # noqa: E402  prompt 07c

INDEX07 = WIDER / "state" / "index_07.json"
INDEX07 = WIDER / "state" / "index_07a.json"  # prompt 07b
RUN07, CHECKPOINT07_SHA256 = RUN07A, CHECKPOINT07A_SHA256  # prompt 07b: the before is 07a's census
INDEX07 = WIDER / "state" / "index_07b.json"  # prompt 07c
RUN07, CHECKPOINT07_SHA256 = RUN07B, CHECKPOINT07B_SHA256  # prompt 07c: the before is 07b's census
from prov import CHECKPOINT07C_SHA256, RUN07C  # noqa: E402  prompt 07d
INDEX07 = WIDER / "state" / "index_07c.json"  # prompt 07d
RUN07, CHECKPOINT07_SHA256 = RUN07C, CHECKPOINT07C_SHA256  # prompt 07d: the before is 07c's census
from prov import CHECKPOINT07D_SHA256, RUN07D  # noqa: E402  prompt 08
INDEX07 = WIDER / "state" / "index_07d.json"  # prompt 08
RUN07, CHECKPOINT07_SHA256 = RUN07D, CHECKPOINT07D_SHA256  # prompt 08: the before is 07d's census
ROWS = WIDER / "state" / "rows.json"
SIX = 6.0 * math.pi
RUN = None


def H(x):
    return None if x is None else float.fromhex(x["hex"] if isinstance(x, dict) else x)


def load_pickle(path, off, length, sha):
    import ray.cloudpickle as cp

    with open(path, "rb") as f:
        f.seek(off)
        blob = f.read(length)
    if hashlib.sha256(blob).hexdigest() != sha:
        raise RuntimeError(f"{path}@{off}: sha256 differs")
    return cp.loads(blob)


def unit_time(d):
    t = d.get("wall_s") or 0.0
    for k in ("scan_s", "scan_07_s", "cc_floor_s", "declared_06h_s", "checked_06g_s",
              "knots_08_s"):  # prompt 08: X10's and X9's post-timed records (absent, 0, in 07d's records)
        t += d.get(k) or 0.0
    for k in ("w3", "deep_lines", "analytic_06h"):
        t += (d.get(k) or {}).get("seconds") or 0.0
    return t


def call_flag(c, total_abserr):
    v, e = H(c["value"]), H(c["abserr"])
    req = max(c["atol"], c["rtol"] * abs(v))
    return {"within_request": e <= req, "over_request_ratio": e / req if req > 0 else math.inf,
            "node_limited": bool(c.get("node_limited")), "untrusted": int((c.get("leaves") or {}).get("untrusted") or 0),
            "n_at_depth_max": c.get("n_at_depth_max"), "share": e / total_abserr if total_abserr else None}


def _qbin(q):  # prompt 07b: log10 q in quarter-decade bins
    if q != q:
        return "nan"
    if math.isinf(q):
        return "inf"
    return f"{math.floor(4 * math.log10(max(q, 1.0))) / 4:.2f}"


def r07b_unit(calls, rec, d7calls):  # prompt 07b
    """The rate rules' evaluations of a unit, aggregated; and, for the calls whose converged differs or that are
    unconverged at 07b, their depth-20 leaves with route and descent."""
    agg = {"refused": Counter(), "evaluated": Counter(), "q_refused": Counter(), "q_passed": Counter(), "edge_refusals": [],
           "calls_acted": Counter(), "refusals_counts": Counter(), "n_unrecorded": 0, "n_counts_unequal": 0,
           "width_refused": Counter()}
    rr = {e["index"]: e for e in (rec or {}).get("rate_rule_07b") or []}
    regarr = {e["index"]: e for e in ((rec or {}).get("regions") or []) + ((rec or {}).get("other_regions") or [])}
    depth20 = []
    for kind, c in calls:
        ne, nr = c.get("num_edge_rule_refusals") or 0, c.get("num_range_rule_refusals") or 0
        agg["refusals_counts"][(kind, "edge")] += ne
        agg["refusals_counts"][(kind, "range")] += nr
        agg["calls_acted"][(kind, "any" if ne + nr else "none")] += 1
        agg["calls_acted"][(kind, "edge>0")] += ne > 0
        agg["calls_acted"][(kind, "range>0")] += nr > 0
        s7 = c.get("rate_rule_07b") or {}
        agg["n_counts_unequal"] += not s7.get("counts_equal_result", False)
        e = (rr.get(c["index"]) or {}).get("record")
        if e is None:
            continue
        agg["n_unrecorded"] += e["n_unrecorded"]
        names = {0: "edge", 1: "range"}
        for lo, hi, dep, rule, q, ref in zip(e["lo"], e["hi"], e["depth"], e["rule"], e["q"], e["refused"]):
            rn = names.get(int(rule), "other")
            agg["evaluated"][(kind, rn, int(dep))] += 1
            if ref:
                agg["refused"][(kind, rn, int(dep))] += 1
                agg["q_refused"][(kind, rn, _qbin(float(q)))] += 1
                w = float(hi) - float(lo)
                agg["width_refused"][(kind, rn, f"{math.floor(math.log10(w)) if w > 0 else 'zero'}")] += 1
                if rn == "edge":
                    agg["edge_refusals"].append({"kind": kind, "index": c["index"], "lo": float(lo).hex(), "hi": float(hi).hex(),
                                                 "depth": int(dep), "q": float(q)})
            else:
                agg["q_passed"][(kind, rn, _qbin(float(q)))] += 1
        c7 = d7calls.get((kind, c["index"]))
        if (c7 is not None and c7["converged"] != c["converged"]) or not c["converged"]:
            ra = regarr.get(c["index"])
            ref_spans = [(float(lo), float(hi), int(dep)) for lo, hi, dep, ref in zip(e["lo"], e["hi"], e["depth"], e["refused"]) if ref]
            leaves = []
            if ra is not None:
                for j in range(len(ra["start"])):
                    if int(ra["depth"][j]) < 20:
                        continue
                    a, b = float(ra["start"][j]), float(ra["end"][j])
                    lo_, hi_ = min(a, b), max(a, b)
                    route = ("window piece" if int(ra["window_07"][j]) == 1 else "guarded leaf" if int(ra["guarded_07"][j]) == 1
                             else "Levin" if int(ra["type"][j]) == 0 else "Clenshaw-Curtis")
                    anc = [dp for (l_, h_, dp) in ref_spans if l_ <= lo_ and hi_ <= h_ and dp < int(ra["depth"][j])]
                    leaves.append((route, bool(anc), min(anc) if anc else None))
            depth20.append({"kind": kind, "index": c["index"], "label": c["notify_label"],
                            "converged": [c["converged"], None if c7 is None else c7["converged"]],
                            "refusals": [ne, nr], "regions": [c["num_regions"], None if c7 is None else c7["num_regions"]],
                            "max_depth": [c["max_depth"], None if c7 is None else c7["max_depth"]],
                            "untrusted": c.get("num_untrusted_regions"), "value": c["value"]["hex"], "abserr": c["abserr"]["hex"],
                            "value_07a": None if c7 is None else c7["value"]["hex"], "abserr_07a": None if c7 is None else c7["abserr"]["hex"],
                            "n_depth20": len(leaves), "routes": dict(Counter(x[0] for x in leaves)),
                            "descends_from_refused": sum(1 for x in leaves if x[1]),
                            "routes_descending": dict(Counter(x[0] for x in leaves if x[1])),
                            "refused_ancestor_depths": dict(Counter(x[2] for x in leaves if x[1]))})
    out = {k: ({"|".join(map(str, kk)): vv for kk, vv in v.items()} if isinstance(v, Counter) else v) for k, v in agg.items()}
    return out, depth20


def r07c_unit(calls, rec, d7calls):  # prompt 07c
    """The stop's records of a unit: the three counts per call by kind; every stopped leaf by kind, route, trust before
    the stop and depth, with its share and r; and the carrying stopped leaf of each call whose converged differs from the
    before's."""
    agg = {"counts": Counter(), "calls_acted": Counter(), "leaves": Counter(), "share_bins": Counter(), "r_bins": Counter(),
           "n_counts_unequal": 0, "n_instrument_error": 0, "n_not_returned": 0, "carriers": [], "max_share": None}
    cf = {e["index"]: e for e in (rec or {}).get("chase_07c") or []}
    for kind, c in calls:
        ns, nl, nb = c.get("num_chase_stops") or 0, c.get("num_chase_stopped_leaves") or 0, c.get("num_chase_noise_bisections") or 0
        agg["counts"][(kind, "stops")] += ns
        agg["counts"][(kind, "stopped_leaves")] += nl
        agg["counts"][(kind, "noise_bisections")] += nb
        agg["calls_acted"][(kind, "acted" if ns else "untouched")] += 1
        agg["calls_acted"][(kind, "counted>0")] += nb > 0
        s7 = c.get("chase_07c")
        if not isinstance(s7, dict) or "error" in s7:
            agg["n_instrument_error"] += 1
            continue
        agg["n_counts_unequal"] += not s7.get("counts_equal_result", False)
        agg["n_not_returned"] += s7.get("n_not_returned") or 0
        e = (cf.get(c["index"]) or {}).get("record")
        if e:
            for typ, tb, dep, sh, r in zip(e["type"], e["trusted_before"], e["depth"], e["share"], e["r"]):
                route = "Levin" if typ == "Levin" else "Clenshaw-Curtis"
                trust = "trusted" if tb is True else "untrusted" if tb is False else "unchecked"
                agg["leaves"][(kind, route, trust, int(dep))] += 1
                if sh is not None:
                    agg["share_bins"][(kind, route, f"1e{math.floor(math.log10(sh))}" if sh > 0 else "zero")] += 1
                    if agg["max_share"] is None or sh > agg["max_share"][0]:
                        agg["max_share"] = (sh, kind, c["index"], route, trust, int(dep), r)
                if r is not None:
                    agg["r_bins"][(kind, route, "r<0.25" if r < 0.25 else "r<1" if r < 1 else "r>=1")] += 1
        c7 = d7calls.get((kind, c["index"]))
        if c7 is not None and c7["converged"] != c["converged"]:
            agg["carriers"].append({"kind": kind, "index": c["index"], "converged": [c["converged"], c7["converged"]],
                                    "counts": [ns, nl, nb], "carrier": s7.get("carrier")})
    out = {k: ({"|".join(map(str, kk)): vv for kk, vv in v.items()} if isinstance(v, Counter) else v) for k, v in agg.items()}
    return out


COUNTS_07D = ("num_cc_solves", "num_cc_gate_route_changes", "num_cc_noise_set", "num_cc_resampled")  # prompt 07d


def r07d_unit(calls, rec, calls7, rec7):  # prompt 07d
    """The fix's records of a unit: the four counts per call by kind; calls acted, route-changed and noise-set; window
    stops at 07d and 07c; chase stops, stopped leaves and the stopped leaves' summed e' (as returned) at 07d and 07c."""
    agg = {"counts": Counter(), "calls": Counter(), "windows_stopped": Counter(), "chase": Counter(),
           "stopped_eprime_sum": {"07d": 0.0, "07c": 0.0}, "stopped_eprime_n": {"07d": 0, "07c": 0}}
    for kind, c in calls:
        n4 = [c.get(k) or 0 for k in COUNTS_07D]
        for k, v in zip(COUNTS_07D, n4):
            agg["counts"][(kind, k)] += v
        agg["calls"][(kind, "all")] += 1
        agg["calls"][(kind, "acted")] += n4[0] > 0
        agg["calls"][(kind, "route_changed")] += n4[1] > 0
        agg["calls"][(kind, "noise_set")] += n4[2] > 0
        agg["calls"][(kind, "resampled")] += n4[3] > 0
        c7 = calls7.get((kind, c["index"])) or {}
        agg["windows_stopped"][(kind, "07d")] += int((c.get("guard_07") or {}).get("n_windows_stopped") or 0)
        agg["windows_stopped"][(kind, "07c")] += int((c7.get("guard_07") or {}).get("n_windows_stopped") or 0)
        agg["calls"][(kind, "windows_stopped_differ")] += ((c.get("guard_07") or {}).get("n_windows_stopped") or 0) != \
            ((c7.get("guard_07") or {}).get("n_windows_stopped") or 0)
        for nm, cc in (("07d", c), ("07c", c7)):
            agg["chase"][(kind, nm, "stops")] += cc.get("num_chase_stops") or 0
            agg["chase"][(kind, nm, "stopped_leaves")] += cc.get("num_chase_stopped_leaves") or 0
            agg["chase"][(kind, nm, "noise_bisections")] += cc.get("num_chase_noise_bisections") or 0
    for nm, r_ in (("07d", rec), ("07c", rec7)):
        for e in (r_ or {}).get("chase_07c") or []:
            recd = e.get("record") or {}
            for ep in recd.get("e_prime_returned") or []:
                if ep is not None:
                    agg["stopped_eprime_sum"][nm] += float(ep)
                    agg["stopped_eprime_n"][nm] += 1
    out = {k: ({"|".join(map(str, kk)): vv for kk, vv in v.items()} if isinstance(v, Counter) else v) for k, v in agg.items()}
    return out


COUNTS_08 = ("num_knot_checks", "num_knot_values", "num_knot_solves")  # prompt 08
VKIND_08 = {0: "own", 1: "quarters", 2: "knots", -1: "none"}  # prompt 08


def band_08(m):  # prompt 08: the knot bands
    return "0" if m <= 0 else "1-4" if m < 5 else "5-19" if m < 20 else "20-59" if m < 60 else "60+"


def vband_08(v):  # prompt 08: V/pi bands
    if v is None or v != v:
        return "unknown"
    x = v / math.pi
    return "<10" if x < 10 else "10-20" if x < 20 else "20-60" if x < 60 else "60-200" if x < 200 else "200+"


def ckind_08(kind, label):  # prompt 08: group; analytic J (cosine component, f[0]); analytic Y (sine component, f[1])
    if kind == "group":
        return "group"
    return "aJ" if (label or "").startswith("analytic J") else "aY" if (label or "").startswith("analytic Y") else "a?"


def r08_unit(uid, calls, rec, calls7):  # prompt 08
    from fractions import Fraction
    agg = {"counts": Counter(), "calls": Counter(), "x9": Counter(), "x9_fail": [], "resolved_outside": Counter(),
           "share": [], "abserr_unchanged_analytic": [], "moved_past_sum": [], "reversed": 0}
    regs = {e["index"]: e for e in ((rec or {}).get("regions") or []) + ((rec or {}).get("other_regions") or [])}
    r7a = {e["index"]: (e.get("record") or {}) for e in (rec or {}).get("route_07a") or []}
    for kind, c in calls:
        ck = ckind_08(kind, c.get("notify_label"))
        n3 = [c.get(k) or 0 for k in COUNTS_08]
        for k, v in zip(COUNTS_08, n3):
            agg["counts"][(ck, k)] += v
        agg["calls"][(ck, "all")] += 1
        agg["calls"][(ck, "acted")] += n3[0] > 0
        agg["calls"][(ck, "supplied")] += c.get("knots_supplied") is True
        x10 = ((c.get("knots_08") or {}).get("x10") or {})
        agg["reversed"] += bool(x10.get("x_span_reversed"))
        c7 = calls7.get((kind, c["index"])) or {}
        v, a = H(c["value"]), H(c["abserr"])
        v7, a7 = H(c7.get("value")), H(c7.get("abserr"))
        if None not in (v, a, v7, a7) and all(map(math.isfinite, (v, a, v7, a7))):
            if abs(Fraction(v) - Fraction(v7)) > Fraction(a) + Fraction(a7):
                agg["moved_past_sum"].append({
                    "unit": uid, "kind": kind, "index": c["index"], "label": c.get("notify_label"),
                    "x_span": [x["hex"] if isinstance(x, dict) else x for x in c["x_span"]], "atol": c.get("atol"),
                    "rtol": c.get("rtol"), "value": [c["value"]["hex"], c7["value"]["hex"]],
                    "abserr": [c["abserr"]["hex"], c7["abserr"]["hex"]], "converged": [c["converged"], c7.get("converged")],
                    "move_over_sum": float(abs(Fraction(v) - Fraction(v7)) / (Fraction(a) + Fraction(a7))),
                    "counts": n3})
        e = regs.get(c["index"])
        if e is None or "knot_m_08" not in e:
            continue
        ins, m8, typ, tr = e["knots_inside_08"], e["knot_m_08"], e["type"], e["trusted"]
        dec, val, vk = e["declared_resolution"], e["value"], e["value_kind"]
        K8, Q8, D8, T8, pl = e["knot_K_08"], e["knot_Q_08"], e["knot_D_08"], e["knot_term_08"], e["phase_limited"]
        rr = r7a.get(c["index"]) or {}
        vmap = {}
        if "a" in rr:
            for ai, bi, Vi in zip(rr["a"].tolist(), rr["b"].tolist(), rr["V"].tolist()):
                vmap.setdefault((float(ai).hex(), float(bi).hex()), Vi)
        decl_res = 0.0
        terms, Ds = [], []
        for j in range(len(ins)):
            m = int(m8[j])
            if m >= 1:
                decl_res += float(dec[j])
                terms.append(float(T8[j]))
                Ds.append(float(D8[j]))
            if int(typ[j]) == 0 and int(tr[j]) == 1 and int(ins[j]) >= 1:
                V = vmap.get((float(e["start"][j]).hex(), float(e["end"][j]).hex()))
                key = (ck, c.get("rtol"), band_08(int(ins[j])), vband_08(V))
                ok_m = m == int(ins[j])
                ok_d = ok_m and float(D8[j] + T8[j]).hex() == float(dec[j]).hex()
                want = 2 if int(ins[j]) >= 5 else 1
                ok_k = int(vk[j]) == want
                ok_v = ok_k and float(val[j]).hex() == float(K8[j] if want == 2 else Q8[j]).hex()
                ok = ok_m and ok_d and ok_k and ok_v
                agg["x9"][key + ("pass" if ok else "fail",)] += 1
                agg["x9"][key + (VKIND_08.get(int(vk[j]), str(int(vk[j]))),)] += 1
                if not ok and len(agg["x9_fail"]) < 50:
                    agg["x9_fail"].append({"unit": uid, "kind": kind, "index": c["index"], "region": j, "m": m,
                                           "inside": int(ins[j]), "kind_code": int(vk[j]), "ok": [ok_m, ok_d, ok_k, ok_v]})
            elif m >= 1:
                agg["resolved_outside"][(ck, VKIND_08.get(int(vk[j]), str(int(vk[j]))), int(tr[j]), bool(pl[j]))] += 1
        if n3[0] > 0 and a and a > 0:
            agg["share"].append([ck, c.get("rtol"), c["index"], decl_res / a])
            if kind == "analytic" and c7 and c["abserr"]["hex"] == c7["abserr"]["hex"]:
                agg["abserr_unchanged_analytic"].append({
                    "unit": uid, "index": c["index"], "label": c.get("notify_label"), "counts": n3,
                    "value_equal_07d": c["value"]["hex"] == c7["value"]["hex"], "n_resolved": len(Ds),
                    "D": Ds, "term": terms, "abserr": c["abserr"]["hex"],
                    "max_term_over_D": max((t / d for t, d in zip(terms, Ds) if d > 0), default=None)})
    out = {k: ({"|".join(map(str, kk)): vv for kk, vv in v.items()} if isinstance(v, Counter) else v) for k, v in agg.items()}
    return out


def one(args):
    uid, off, length, ent, rowinfo, in720, run = args
    with open(Path(run) / "checkpoint.jsonl", "rb") as f:
        f.seek(off)
        line = f.read(length)
    r = json.loads(line)
    assert r["unit"] == uid
    d = r["data"]
    with open(RUN07 / "checkpoint.jsonl", "rb") as f:
        f.seek(ent["offset"])
        line7 = f.read(ent["length"])
    if hashlib.sha256(line7).hexdigest() != ent["line_sha256"]:
        raise RuntimeError(f"{uid}: the before's line sha256 differs")  # prompt 07b; prompt 07c: 07b's
    m = json.loads(line7)["data"]
    out = {"unit": uid, "rtol": d["rtol"], "row": d["row"], "band": rowinfo["band"], "k": rowinfo["k"], "in720": in720,
           "status": d["status"], "status_07": m["status"], "wall_s": [d.get("wall_s"), m.get("wall_s")],
           "time_s": [unit_time(d), unit_time(m)], "scan_07_error": d.get("scan_07_error"),
           "post_unit": d.get("route_07a_post_unit") and {k: v for k, v in d["route_07a_post_unit"].items() if k != "changed"}}
    if d["status"] != "done":
        return out
    calls = [("group", c) for c in d["calls"]] + [("analytic", c) for c in d["other_calls"]]
    calls7 = {(k, c["index"]): c for k, c in [("group", c) for c in m["calls"]] + [("analytic", c) for c in m["other_calls"]]}
    res, res7 = d.get("result") or {}, m.get("result") or {}
    out["total"] = [(res.get("total") or {}).get("hex"), (res7.get("total") or {}).get("hex")]
    out["total_abserr"] = [(res.get("total_abserr") or {}).get("hex"), (res7.get("total_abserr") or {}).get("hex")]
    out["total_converged"] = [res.get("total_converged"), res7.get("total_converged")]
    out["row_depth"] = [max((c["max_depth"] for _, c in calls), default=None),
                        max((c["max_depth"] for c in calls7.values()), default=None)]
    out["group_regions"] = [sum(c["num_regions"] for c in d["calls"]), sum(c["num_regions"] for c in m["calls"])]
    out["all_regions"] = [sum(c["num_regions"] for _, c in calls), sum(c["num_regions"] for c in calls7.values())]
    out["n_solves"] = sum(((c.get("route_07a") or {}).get("n_solves") or 0) for _, c in calls)
    tae, tae7 = H(res.get("total_abserr")), H(res7.get("total_abserr"))
    need = any((c.get("guard_07") or {}).get("locates") or (c.get("guard_07") or {}).get("guards")
               or ((c.get("route_07a") or {}).get("n_route_differs") or 0) + ((c.get("route_07a") or {}).get("n_lu_differs") or 0)
               > (c.get("route_07a") or {}).get("n_changed_kept", 0) for _, c in calls)
    need |= any((s.get("n_regions_listed") or 0) > 0 or (s.get("n_sign_changes") or 0) > 0 for s in d.get("scan_07") or [])
    rec = load_pickle(Path(run) / d["pickle"], d["pickle_offset"], d["pickle_length"], d["pickle_record_sha256"])  # prompt 07b: always
    g7full = {e["index"]: e for e in (rec or {}).get("guard_07") or []}
    s7full = {e["index"]: e for e in (rec or {}).get("scan_07") or []}
    r7afull = {e["index"]: e for e in (rec or {}).get("route_07a") or []}
    regarr = {e["index"]: e for e in ((rec or {}).get("regions") or []) + ((rec or {}).get("other_regions") or [])}
    out["calls"] = []
    agg = {"partition_forced": 0, "partition_nonforced": 0, "cc_lh": 0, "cc_lh_07est": 0, "guarded": 0,
           "guard_at_depth_max": 0, "no_build": 0, "route_errors": 0, "theta_max": {}, "m6": None, "m20": None,
           "n_route": 0, "n_lu": 0}
    for kind, c in calls:
        g7 = c.get("guard_07") or {}
        c7 = calls7.get((kind, c["index"]))
        g77 = (c7 or {}).get("guard_07") or {}
        ra = c.get("route_07a")
        if not isinstance(ra, dict) or "error" in ra:
            agg["route_errors"] += 1
            ra = {}
        part = ra.get("partition") or {}
        agg["partition_forced"] += part.get("forced", 0)
        agg["partition_nonforced"] += ra.get("n_partition_nonforced", 0)
        agg["cc_lh"] += ra.get("n_cc_with_levin_half", 0)
        agg["cc_lh_07est"] += ra.get("n_cc_with_levin_half_07est", 0)
        agg["guarded"] += int(g7.get("num_guarded_regions") or 0)
        agg["guard_at_depth_max"] += int(g7.get("num_guard_at_depth_max") or 0)
        agg["no_build"] += ra.get("n_no_build", 0)
        agg["n_route"] += ra.get("n_route_differs", 0)
        agg["n_lu"] += ra.get("n_lu_differs", 0)
        th = H(ra.get("theta_end_max_nonforced"))
        if th is not None and th == th and (agg["theta_max"].get(kind) is None or th > agg["theta_max"][kind][0]):
            agg["theta_max"][kind] = (th, c["index"], c["notify_label"])
        for key_, nm in (("min_margin_6pi_same", "m6"), ("min_margin_20pi_same_levin", "m20")):
            mm = ra.get(key_)
            if mm and (agg[nm] is None or H(mm["margin"]) < agg[nm][0]):
                agg[nm] = (H(mm["margin"]), kind, c["index"], {k_: (H(v_) if isinstance(v_, dict) else v_) for k_, v_ in mm.items()})
        row = {"kind": kind, "index": c["index"], "label": c["notify_label"], "converged": [c["converged"], (c7 or {}).get("converged")],
               "value": [c["value"]["hex"], (c7 or {}).get("value", {}).get("hex")],
               "abserr": [c["abserr"]["hex"], (c7 or {}).get("abserr", {}).get("hex")],
               "max_depth": [c["max_depth"], (c7 or {}).get("max_depth")], "regions": [c["num_regions"], (c7 or {}).get("num_regions")],
               "n_at_depth_max": c.get("n_at_depth_max"), "locates": g7.get("locates"), "guards": g7.get("guards"),
               "n_windows": [g7.get("n_windows"), g77.get("n_windows")], "n_points": [g7.get("n_points"), g77.get("n_points")],
               "skipped": [g7.get("location_skipped_phases") or [], g77.get("location_skipped_phases") or []],
               "route": {k_: ra.get(k_) for k_ in ("n_solves", "n_route_differs", "n_lu_differs", "differs_by_class", "partition",
                                                    "n_cc_with_levin_half", "n_cc_with_levin_half_07est", "n_forced")}}
        keep = bool(g7.get("locates") or g7.get("guards") or g77.get("locates") or row["skipped"][0] or row["skipped"][1]
                    or not c["converged"] or not (c7 or {}).get("converged") or ra.get("n_route_differs") or ra.get("n_lu_differs")
                    or ra.get("n_partition_nonforced") or part.get("forced") or ra.get("n_cc_with_levin_half"))
        if ra.get("n_route_differs") or ra.get("n_lu_differs"):
            full_r = (r7afull.get(c["index"]) or {}).get("record") or {}
            row["changed"] = [{k_: x.get(k_) for k_ in ("a", "b", "desc", "role", "class", "made", "returned", "depth",
                                                           "V", "est_07", "est_over_V", "decision", "is_direct", "lu_used")}
                              for x in (full_r.get("changed_all") if full_r else ra.get("changed") or [])]
        if ra.get("n_cc_with_levin_half"):
            row["cc_with_levin_half"] = ra.get("cc_with_levin_half")
        if not c["converged"]:
            row["flag"] = call_flag(c, tae)
        if c7 is not None and not c7["converged"]:
            row["flag_07"] = call_flag(c7, tae7)
        if g7.get("locates") or g7.get("guards") or g77.get("locates"):
            full = g7full.get(c["index"]) or {}
            row["node_limited"] = c.get("node_limited")
            row["points"] = [{"kind": p["kind"], "found_as": p.get("found_as"), "x": p["x"], "lambda": p.get("lambda"),
                              "window_pieces": p.get("window_pieces")} for p in full.get("stationary_points") or []]
            row["windows"] = [{k: w.get(k) for k in ("lo", "hi", "iroff1_count", "stopped", "stopped_after_split",
                                                    "leaves_at_stop", "leaves_falling_at_stop", "max_depth_at_stop")}
                              | {"n_pieces": max(len(w.get("cuts") or []) - 1, 0)} for w in full.get("stationary_windows") or []]
            row["windows_07"] = [{k: w.get(k) for k in ("iroff1_count", "stopped", "leaves_falling_at_stop", "n_pieces")}
                                 for w in g77.get("windows") or []]
            row["n_windows_stopped"] = [g7.get("n_windows_stopped"), g77.get("n_windows_stopped")]
            row["num_window_pieces"] = [full.get("num_window_pieces"), g77.get("num_window_pieces")]
            row["num_guarded_regions"] = full.get("num_guarded_regions")
            row["returned"] = g7.get("returned")
        row["unlocated_minima_lambda"] = [m_.get("lambda") for m_ in (g7full.get(c["index"]) or {}).get("unlocated_minima") or []]
        if not row["unlocated_minima_lambda"] and g7.get("n_unlocated_minima"):
            row["unlocated_minima_lambda"] = [m_.get("lambda") for m_ in g7.get("unlocated_minima") or []]
        keep |= bool(row["unlocated_minima_lambda"])
        s7c = [s for s in d.get("scan_07") or [] if s["index"] == c["index"]]
        if s7c:
            sc = s7c[0]
            row["scanned"] = True
            if "error" in sc:
                row["scan_error"] = sc["error"][-300:]
                keep = True
            else:
                full_s = (s7full.get(c["index"]) or {}).get("scan") if (sc["n_regions_listed"] or sc["n_sign_changes"]) else None
                if sc["n_regions_listed"]:
                    ra_ = regarr[c["index"]]
                    row["listed"] = [{"region_index": x["region_index"], "how": x["how"], "branch": x["branch"],
                                      "depth": x["depth"], "start": x["start"], "end": x["end"],
                                      "window": int(ra_["window_07"][x["region_index"]]),
                                      "guarded": int(ra_["guarded_07"][x["region_index"]]),
                                      "guard_at_cap": int(ra_["guard_at_depth_max_07"][x["region_index"]])}
                                     for x in full_s["listed"]]
                    keep = True
                row["scan"] = {"h": sc["h"]["hex"], "n_sign_changes": sc["n_sign_changes"],
                               "min_over_max_abs_theta_deriv": sc.get("min_over_max_abs_theta_deriv"),
                               "n_nonfinite": sc.get("n_nonfinite"),
                               "sign_change_x": [] if not sc["n_sign_changes"] else list(full_s["sign_change_x"])}
                keep |= bool(sc["n_sign_changes"])
        else:
            row["scanned"] = False
        if keep:
            out["calls"].append(row)
    out["agg"] = agg
    out["r07b"], out["depth20"] = r07b_unit(calls, rec, calls7)  # prompt 07b
    out["unit_untouched"] = all((c.get("num_edge_rule_refusals") or 0) + (c.get("num_range_rule_refusals") or 0) == 0 for _, c in calls)  # prompt 07b
    out["unit_untouched"] = all((c.get("num_chase_stops") or 0) == 0 for _, c in calls)  # prompt 07c: Y1's rule
    out["r07c"] = r07c_unit(calls, rec, calls7)  # prompt 07c
    out["unit_untouched"] = all((c.get("num_cc_solves") or 0) == 0 for _, c in calls)  # prompt 07d: Z1's rule
    p7 = ent["pickle"]  # prompt 07d: 07c's region pickle, by the index's pointer
    rec7 = load_pickle(RUN07 / p7[0], p7[1], p7[2], p7[3]) if p7 and p7[0] else None
    out["r07d"] = r07d_unit(calls, rec, calls7, rec7)  # prompt 07d
    out["unit_untouched"] = all((c.get("num_knot_checks") or 0) == 0 for _, c in calls)  # prompt 08: X1's rule
    out["r08"] = r08_unit(uid, calls, rec, calls7)  # prompt 08
    out["n_calls"] = len(calls)
    out["n_scanned"] = len(d.get("scan_07") or [])
    out["n_scanned_by_kind"] = {"group": sum(1 for s in d.get("scan_07") or [] if s["kind"] == "group"),
                                "analytic": sum(1 for s in d.get("scan_07") or [] if s["kind"] == "analytic")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("out_json")
    ap.add_argument("--processes", type=int, default=6)
    a = ap.parse_args()
    if a.processes > 6:
        raise SystemExit("at most six processes")
    run = Path(a.run_dir).resolve()
    ck = run / "checkpoint.jsonl"
    hdr = header(Path(__file__).resolve(), "levin-phase-floor 08: X2, X3, X5, X9 and the descriptive items, gathered from 08's census",  # prompt 08
                 [ck, INDEX07, ROWS])
    idx = json.loads(INDEX07.read_text())
    if idx["checkpoint_sha256"] != CHECKPOINT07_SHA256:
        raise SystemExit("the index is not of the before's checkpoint")  # prompt 07b; prompt 07c: 07b's
    rows = {r["name"]: r for r in json.loads(ROWS.read_text())["rows"]}
    jobs, off = [], 0
    with open(ck, "rb") as f:
        for line in f:
            uid = line[:120].decode()[len('{"unit": "'):].split('"', 1)[0]
            jobs.append([uid, off, len(line)])
            off += len(line)
    sp_rows = set()  # the 720: rows whose 1e-7 G+q+r call shows a sign change in 07's census's 06a scan; prompt 07b: 07a's census's
    with open(RUN07 / "checkpoint.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r["data"]["rtol"] == "1e-7" and any(s and s["n_sign_changes"] > 0 for s in r["data"]["scan"] or []):
                sp_rows.add(r["data"]["row"])
    if len(sp_rows) != 720:
        raise SystemExit(f"the 720: {len(sp_rows)} rows")
    full = []
    for uid, o, n in jobs:
        p = uid.split("-")
        if len(p) != 5 or p[0] != "h":
            raise SystemExit(f"unexpected unit {uid}")
        row = f"{p[3]}-{p[4]}"
        full.append((uid, o, n, idx["units"][uid], rows[row], row in sp_rows, str(run)))  # prompt 07b: 07a's names
    with mp.get_context("spawn").Pool(a.processes) as pool:
        units = list(pool.imap(one, full, chunksize=16))
    doc = {"header": hdr, "run": str(run), "checkpoint_sha256": sha256(ck), "n_units": len(units), "n_720": len(sp_rows), "units": units}
    Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out_json).write_text(json.dumps(doc, default=str))
    print(f"units {len(units)}; statuses {sorted({u['status'] for u in units})}; wrote {a.out_json} sha256 {sha256(a.out_json)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
