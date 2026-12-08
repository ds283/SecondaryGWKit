"""levin-phase-floor 08 Part C, sine-component leaf measurement, step 1: the population. New here.

Reads, read only, 08's census run levin-phase-floor-08-census-20261202T184219: its checkpoint.jsonl (SHA-256 checked
against prov_sine.CENSUS_CKPT_SHA first) and, for each unit holding an acted analytic call, that unit's record of its
region pickle (by the checkpoint's pointer; the record's SHA-256 checked against ``pickle_record_sha256``).

**The component that carries a call's knots** is read from the census's X10 record of the call
(``knots_08.x10.components``: per component f[i], how its amplitudes were found and the number of its knots strictly
inside the span), which the census formed with Part A''s ``knots_add.call_knots_add`` on the call's own integrand
(census worker ``_k08_finish``; reader byte for byte b4c346d6...). A call's class: "f1" if only f[1] has knots inside
the span (the prompt's "sine component": f[0] is ``lambda x: 0.0``), "f0" if only f[0] (the prompt's "cosine
component"), "both", "none" (no component has a knot inside), "unread" (no component reading). It is checked against
the label (``analytic J*`` / ``analytic Y*``), which is the census's own J/Y split (score_08.ckind_08), and the
cross-tabulation is written. (Step 4 re-reads it on each captured integrand.)

**The population:** every returned region of an analytic call of class "f1" with type Levin (0), ``trusted`` 1 and
``knots_inside_08`` >= 1 (the knots the census passed, strictly inside the leaf's span), with its call, rtol, span, V
(the leaf's own solve in the call's ``route_07a`` record: the solve with the leaf's span, equal by value, whose flags
carry ``returned``, as Part A's extract_leaves_08.py; NaN where none), knot count, value kind, value, V_P, K, Q, D,
|K - Q|, declared resolution, e' (budget_err), delta1, delta2, r, abserr, depth. The same is written for class "f0"
(the cosine-component leaves, for the counts beside the table). Per leaf the census's X9 identities are re-checked
(m = knots inside; declared = D + |K - Q| by hex; kind "knots" with value K at m >= 5, "quarters" with value Q at 1-4).

Writes OUT/population_leaves.npz (one row per population leaf, both classes; column ``cls``), OUT/population_calls.json
(every acted analytic call of class f0 or f1, with the census fields a capture check needs), OUT/population_summary.json
and OUT/population_summary.md. Refuses to overwrite.
Usage: PYTHONPATH=<tree> python -B population_sine.py OUT_DIR
"""

import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prov_sine import CENSUS_CKPT_SHA, CENSUS_RUN, header_dict, sha256  # noqa: E402

KIND = {"own": 0, "quarters": 1, "knots": 2}  # census worker VALUE_KIND_CODE_06G
FKEYS = ("start", "end", "value", "value_own", "knot_K_08", "knot_Q_08", "knot_D_08", "knot_term_08",
         "declared_resolution", "budget_err", "delta1", "delta2", "convergence_ratio", "abserr")
IKEYS = ("depth", "knots_inside_08", "knot_m_08", "value_kind", "phase_limited")


def kband(m):
    return "0" if m <= 0 else "1-4" if m < 5 else "5-19" if m < 20 else "20-59" if m < 60 else "60+"


def vband(V):
    if V != V:
        return "unknown"
    x = V / math.pi
    return "<10" if x < 10 else "10-20" if x < 20 else "20-60" if x < 60 else "60-1e3" if x < 1e3 else ">=1e3"


def cls_of(comps):
    if not comps:
        return "unread"
    with_k = [c[0] for c in comps if c[2] is not None and c[2] > 0]
    read = [c[0] for c in comps if c[2] is not None]
    if not read:
        return "unread"
    if not with_k:
        return "none"
    if with_k == [1]:
        return "f1"
    if with_k == [0]:
        return "f0"
    return "both"


def main():
    import ray.cloudpickle as cp

    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    names = ["population_leaves.npz", "population_calls.json", "population_summary.json", "population_summary.md"]
    for nm in names:
        if (out / nm).exists():
            raise SystemExit(f"{out / nm} exists")
    ck = CENSUS_RUN / "checkpoint.jsonl"
    s = sha256(ck)
    if s != CENSUS_CKPT_SHA:
        raise SystemExit(f"the census checkpoint's SHA-256 is {s}")
    cross_all, cross_acted = Counter(), Counter()
    units = Counter()
    calls = []
    cols = defaultdict(list)
    n_vmissing = Counter()
    x9_fail = []
    outside = Counter()
    with open(ck, "rb") as f:
        for line in f:
            r = json.loads(line)
            d = r["data"]
            units[d.get("status")] += 1
            if d.get("status") != "done":
                continue
            acted = []
            rk = "%g" % float(d["rtol"])
            for c in d["other_calls"]:
                lab = c.get("notify_label") or ""
                jy = "J" if lab.startswith("analytic J") else "Y" if lab.startswith("analytic Y") else "?"
                x10 = (c.get("knots_08") or {}).get("x10") or {}
                cl = cls_of(x10.get("components"))
                cross_all[(rk, jy, cl)] += 1
                if (c.get("num_knot_checks") or 0) > 0:
                    cross_acted[(rk, jy, cl)] += 1
                    acted.append((c, cl, jy, x10))
            if not acted:
                continue
            with open(CENSUS_RUN / d["pickle"], "rb") as g:
                g.seek(d["pickle_offset"])
                blob = g.read(d["pickle_length"])
            if hashlib.sha256(blob).hexdigest() != d["pickle_record_sha256"]:
                raise SystemExit(f"{d['unit']}: the pickle record's SHA-256 differs")
            rec = cp.loads(blob)
            oth = {e["index"]: e for e in rec.get("other_regions") or []}
            r7a = {e["index"]: (e.get("record") or {}) for e in rec.get("route_07a") or []}
            for c, cl, jy, x10 in acted:
                if cl not in ("f0", "f1"):
                    continue
                ci = len(calls)
                calls.append({
                    "uid": d["unit"], "rtol": d["rtol"], "index": c["index"], "label": c["notify_label"], "cls": cl,
                    "x_span": [x["hex"] for x in c["x_span"]], "atol": c.get("atol"), "rtol_call": c.get("rtol"),
                    "value": c["value"]["hex"], "abserr": c["abserr"]["hex"], "converged": c["converged"],
                    "num_regions": c["num_regions"], "max_depth": c["max_depth"],
                    "num_knot_checks": c.get("num_knot_checks"), "num_knot_values": c.get("num_knot_values"),
                    "num_knot_solves": c.get("num_knot_solves"), "knots_supplied": c.get("knots_supplied"),
                    "n_passed": x10.get("n_passed"), "sha256_passed": x10.get("sha256_passed"),
                    "x10_equal": x10.get("equal"), "components": x10.get("components"),
                    "pickle": [d["pickle"], d["pickle_offset"], d["pickle_length"], d["pickle_record_sha256"]]})
                e = oth.get(c["index"])
                if e is None or "knots_inside_08" not in e:
                    raise SystemExit(f"{d['unit']} #{c['index']}: no region arrays with the knot fields")
                R = r7a.get(c["index"]) or {}
                vmap = {}
                if "a" in R:
                    bit = 1 << R["flag_bits"].index("returned")
                    for a, b, v, fl in zip(R["a"], R["b"], R["V"], R["flags"]):
                        if int(fl) & bit:
                            vmap[(float(a), float(b))] = float(v)
                for j in range(len(e["start"])):
                    ins = int(e["knots_inside_08"][j])
                    m = int(e["knot_m_08"][j])
                    if not (int(e["type"][j]) == 0 and int(e["trusted"][j]) == 1 and ins >= 1):
                        if m >= 1:
                            outside[(cl, int(e["type"][j]), int(e["trusted"][j]), int(e["value_kind"][j]),
                                     bool(e["phase_limited"][j]))] += 1
                        continue
                    V = vmap.get((float(e["start"][j]), float(e["end"][j])), float("nan"))
                    if V != V:
                        n_vmissing[cl] += 1
                    K, Q = float(e["knot_K_08"][j]), float(e["knot_Q_08"][j])
                    D, T = float(e["knot_D_08"][j]), float(e["knot_term_08"][j])
                    want = 2 if ins >= 5 else 1
                    vk = int(e["value_kind"][j])
                    ok = (m == ins and float(D + T).hex() == float(e["declared_resolution"][j]).hex() and vk == want
                          and float(e["value"][j]).hex() == (K if want == 2 else Q).hex())
                    if not ok:
                        x9_fail.append([d["unit"], c["index"], j])
                    cols["call"].append(ci)
                    cols["region"].append(j)
                    cols["cls"].append(cl)
                    cols["V"].append(V)
                    cols["x9_ok"].append(ok)
                    for k in FKEYS:
                        cols[k].append(float(e[k][j]))
                    for k in IKEYS:
                        cols[k].append(int(e[k][j]))
    arrs = {k: np.asarray(v) for k, v in cols.items()}
    np.savez_compressed(out / "population_leaves.npz", **arrs)
    hdr = header_dict(__file__, named=[ck])
    hdr["census_checkpoint_sha256"] = s
    (out / "population_calls.json").write_text(json.dumps({"header": hdr, "calls": calls}))
    # summaries
    cl_arr, ins_arr, V_arr = arrs["cls"], arrs["knots_inside_08"], arrs["V"]
    rt = np.array(["%g" % float(calls[i]["rtol"]) for i in arrs["call"]])
    lab = np.array([calls[i]["label"][:10] for i in arrs["call"]])
    tab = Counter()
    for c_, m_, V_, r_ in zip(cl_arr, ins_arr, V_arr, rt):
        tab[(str(c_), kband(int(m_)), vband(float(V_)), str(r_))] += 1
    summ = {"header": hdr, "units_by_status": dict(units),
            "cross_all": {"|".join(map(str, k)): v for k, v in sorted(cross_all.items())},
            "cross_acted": {"|".join(map(str, k)): v for k, v in sorted(cross_acted.items())},
            "n_calls_f0_f1_acted": Counter(c["cls"] for c in calls),
            "leaves_by_cls_kband_vband_rtol": {"|".join(k): v for k, v in sorted(tab.items())},
            "leaves_by_cls_label": {f"{a}|{b}": int(n) for (a, b), n in
                                    Counter(zip(map(str, cl_arr), map(str, lab))).items()},
            "V_missing": dict(n_vmissing), "x9_fail": len(x9_fail), "x9_fail_first": x9_fail[:20],
            "resolved_outside_population": {"|".join(map(str, k)): v for k, v in sorted(outside.items())},
            "max_knots_inside": {c_: int(ins_arr[cl_arr == c_].max()) if (cl_arr == c_).any() else None
                                 for c_ in ("f0", "f1")}}
    (out / "population_summary.json").write_text(json.dumps(summ, indent=1, default=int))
    L = ["# levin-phase-floor 08 Part C, sine-component leaves: the population", "",
         f"Census checkpoint `{s}`; units by status {dict(units)}.", "",
         "## Every analytic call: the census's label against the component carrying its knots (X10's reading)", "",
         "| rtol | label | f1 only | f0 only | both | none | unread |", "|---|---|---|---|---|---|---|"]
    for r_ in ("1e-07", "1e-08"):
        for jy in ("J", "Y", "?"):
            row = [cross_all.get((r_, jy, k), 0) for k in ("f1", "f0", "both", "none", "unread")]
            if sum(row):
                L.append(f"| {r_} | {jy} | " + " | ".join(f"{x:,}" for x in row) + " |")
    L += ["", "Acted calls (`num_knot_checks` > 0) only:", "", "| rtol | label | f1 only | f0 only | both | none | unread |",
          "|---|---|---|---|---|---|---|"]
    for r_ in ("1e-07", "1e-08"):
        for jy in ("J", "Y", "?"):
            row = [cross_acted.get((r_, jy, k), 0) for k in ("f1", "f0", "both", "none", "unread")]
            if sum(row):
                L.append(f"| {r_} | {jy} | " + " | ".join(f"{x:,}" for x in row) + " |")
    for c_, name in (("f1", "f[1] (the prompt's sine component)"), ("f0", "f[0] (the prompt's cosine component)")):
        L += ["", f"## Returned trusted Levin leaves over >= 1 knot, calls of class {name}", "",
              "| knots | rtol | <10 | 10-20 | 20-60 | 60-1e3 | >=1e3 | unknown | all |", "|---|---|---|---|---|---|---|---|---|"]
        for kb in ("1-4", "5-19", "20-59", "60+"):
            for r_ in ("1e-07", "1e-08", "both"):
                rs = ("1e-07", "1e-08") if r_ == "both" else (r_,)
                row = [sum(tab.get((c_, kb, vb, x), 0) for x in rs) for vb in
                       ("<10", "10-20", "20-60", "60-1e3", ">=1e3", "unknown")]
                if sum(row):
                    L.append(f"| {kb} | {r_} | " + " | ".join(f"{x:,}" for x in row) + f" | {sum(row):,} |")
    L += ["", f"V not found: {dict(n_vmissing)}. X9 identities failing: {len(x9_fail)}.",
          f"Leaves by class and label: {summ['leaves_by_cls_label']}.",
          f"Re-solved leaves outside the population (class, type, trusted, value kind, phase-limited): "
          f"{summ['resolved_outside_population']}."]
    (out / "population_summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    for nm in names:
        print(f"{nm} sha256 {sha256(out / nm)}")


if __name__ == "__main__":
    main()
