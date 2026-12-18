"""handover prompt 26 section 3.2: score the referenced calls (state/rules.md section 5) and the rows' true total
errors; check P-26.2 and P-26.3 and section 7's stop on scatter (state/rules_refs.md A5).
Reads out/refs/*.json (refs26.py), out/replay/*.jsonl (replay26.py), state/refs_plan_cut.json, state/sample.json and
the Q-a reading (rd26). Writes out/score/calls.csv, out/score/rows.csv and prints the summary (logs/score26.out).

Per call: value v and declared error e are the call's own (replay, bit for bit the capture's); ref is reference (b)'s
FCC reading at resolution 2 (30 digits), S its scatter (four readings, or the two FCC ones: rules_refs.md A3).
  d = |v - ref|; honest iff d + S <= X; dishonest iff d - S > X; else between;
  with X = e (declared), X = request = max(atol share, rtol |v|) (the call's atol is its share), and, scaled by
  (1 + z_response), X = the row's request max(rtol |total|, A_row).
counts iff S <= e. Where it does not count, the verdict against reference (a) is also given, with (a)'s own abserr in
place of S (state/rules.md says "also given against reference (a)" and names no scatter for it: an implementation
choice, logged). |ref_a - ref_b| > S is reported as (a) and (b) disagreeing.
Row true total error = sum over referenced calls of (1+z)(v - ref); remainder sqrt(sum of the stored abserr^2) over
the groups and numeric_quad sub-intervals not referenced. Usage: PYTHONPATH=<main>:<scripts> python -B score26.py"""

import csv
import glob
import json
import math
import sys
from pathlib import Path

import mpmath as mp

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import rd26  # noqa: E402

mp.mp.dps = 30


def mpf(x):
    return mp.mpf(float.fromhex(x)) if isinstance(x, str) and x.startswith(("0x", "-0x")) else mp.mpf(x)


def verdict(d, S, X):
    if d + S <= X:
        return "honest"
    if d - S > X:
        return "dishonest"
    return "between"


Qa, h_a = rd26.load("Q-a")
plan = json.loads((ROOT / "state" / "refs_plan_cut.json").read_text())
role_of = {}
for c in plan["calls"]:
    role_of[Path(c["capture"]).stem] = c["role"]
sample = json.loads((ROOT / "state" / "sample.json").read_text())
replay = {}
for p in sorted((ROOT / "out" / "replay").glob("*.jsonl")):
    for line in p.read_text().splitlines():
        r = json.loads(line)
        replay[tuple(r["key"])] = r
qa_by_hex = {rd26.hexkey(k): (k, v) for k, v in Qa.items()}

calls = []
for f in sorted(glob.glob(str(ROOT / "out" / "refs" / "*.json"))):
    d = json.loads(Path(f).read_text())
    name = Path(f).stem
    key = tuple(d["row"])
    kd, row = qa_by_hex[key]
    zr = kd[3]
    meta = row["meta"]
    total = row["cols"]["total"]
    A_row = row["cols"].get("A_row", meta.get("A_row"))
    row_req = max(row["rtol"] * abs(total), A_row)
    rc = replay[key]["calls"][d["index"]]
    assert rc["value"] == d["value"] and rc["abserr"] == d["abserr"], name
    # the Levin sub-interval of the call, by its span in u
    ua, ub = (float.fromhex(x) for x in rc["x_span"])
    subs = rd26.levin_subs(meta)
    si = min(range(len(subs)), key=lambda i: abs(math.log1p(subs[i]["z_min"]) - ua)
             + abs(math.log1p(subs[i]["z_max"]) - ub))
    sub = subs[si]
    g = next(x for x in sub["groups"] if x["label"] == rc["group"])
    v, e = mpf(d["value"]), mpf(d["abserr"])
    stored_ratio = float(mp.mpf(g["value"]) / v) if v != 0 else float("nan")
    pts = rd26.points_of(meta)
    pl = rd26.places(sub, pts)
    atol_share = mpf(d["atol"])
    rtol = mpf(d["rtol"])
    request = max(atol_share, rtol * abs(v))
    rb = d.get("ref_b")
    out = dict(name=name, role=role_of.get(name, "?"), k=f"{kd[0]:.4g}", q=f"{kd[1]:.4g}", r=f"{kd[2]:.4g}",
               z_response=f"{zr:.6g}", key="/".join(key), sub=si, z_max=f"{sub['z_max']:.6g}",
               z_min=f"{sub['z_min']:.6g}", width=f"{rd26.width(sub['z_max'], sub['z_min']):.4g}",
               places=";".join(f"{p[0]}:{p[1]}" for p in pl) if pl else "none", group=rc["group"],
               cycles=f"{rc['cycles']:.4g}", n_knots=rc["n_knots"], knots_supplied=rc["knots_supplied"],
               converged=d["converged"], failing=not d["converged"], replay_same_bits=d["replay"]["same_bits"],
               untrusted=d["replay"].get("num_untrusted_regions"),
               guard_at_depth_max=d["replay"].get("num_guard_at_depth_max"),
               phase_limited_regions=d["replay"].get("num_phase_limited_regions"),
               max_depth=d["replay"].get("max_depth"), value=d["value"], value_g=f"{float(v):.10g}",
               abserr=f"{float(e):.4g}", atol_share=f"{float(atol_share):.4g}", request=f"{float(request):.4g}",
               request_by="atol" if atol_share >= rtol * abs(v) else "rtol",
               row_request=f"{row_req:.4g}", stored_over_call=f"{stored_ratio:.17g}",
               one_plus_z=f"{1.0 + zr:.17g}")
    if rb is None:
        out.update(ref="none")
        calls.append(out)
        continue
    ref = mp.mpf(rb["value_30"])
    S = mp.mpf(rb["scatter"])
    dd = abs(v - ref)
    sc = mp.mpf(1.0 + zr)
    out.update(ref_b=mp.nstr(ref, 17), readings="+".join(rb["readings"]), n_readings=rb["n_readings"],
               scatter=mp.nstr(S, 4), counts=bool(S <= e), err=mp.nstr(dd, 4),
               err_signed=mp.nstr(v - ref, 6), err_over_abserr=mp.nstr(dd / e, 4) if e else "inf",
               scatter_over_abserr=mp.nstr(S / e, 4) if e else "inf",
               err_over_request=mp.nstr(dd / request, 4), err_scaled_over_row_request=mp.nstr(sc * dd / row_req, 4),
               rel_err=mp.nstr(dd / abs(ref), 4) if ref else "inf",
               v_declared=verdict(dd, S, e), v_request=verdict(dd, S, request),
               v_row_request=verdict(sc * dd, sc * S, mp.mpf(row_req)))
    ra = d.get("ref_a")
    if ra:
        a = mpf(ra["value"])
        ea = mpf(ra["abserr"])
        out.update(ref_a=mp.nstr(a, 17), ref_a_converged=ra["converged"], ref_a_abserr=mp.nstr(ea, 4),
                   ref_a_untrusted=ra.get("num_untrusted_regions"), a_minus_b=mp.nstr(a - ref, 4),
                   a_b_disagree=bool(abs(a - ref) > S), err_a=mp.nstr(abs(v - a), 4),
                   v_declared_vs_a=verdict(abs(v - a), ea, e) if not out["counts"] else "")
    calls.append(out)

od = ROOT / "out" / "score"
od.mkdir(parents=True, exist_ok=True)
cols = []
for c in calls:
    for k in c:
        if k not in cols:
            cols.append(k)
with open(od / "calls.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols)
    w.writeheader()
    for c in calls:
        w.writerow(c)

# ---- summary of the calls
print(f"Q-a reading sha256 {h_a}")
print(f"calls scored: {len(calls)}; replay bit for bit: {sum(c['replay_same_bits'] for c in calls)}; "
      f"no ref_b: {sum(1 for c in calls if c.get('ref') == 'none')}")
for nr in (4, 2):
    cs = [c for c in calls if c.get("n_readings") == nr]
    nc = sum(1 for c in cs if not c["counts"])
    print(f"readings {nr}: {len(cs)} calls, reference does not count in {nc} "
          f"({(nc / len(cs) if cs else 0):.1%}) -- section 7 stop if more than 25%")


def tab(cs, title):
    print(f"\n{title}: {len(cs)} calls")
    for std in ("v_declared", "v_request", "v_row_request"):
        n = {x: sum(1 for c in cs if c.get(std) == x) for x in ("honest", "between", "dishonest")}
        print(f"  {std:15s} honest {n['honest']:3d}  between {n['between']:3d}  dishonest {n['dishonest']:3d}")
    print(f"  reference counts: {sum(1 for c in cs if c.get('counts'))}; (a) and (b) disagree beyond S: "
          f"{sum(1 for c in cs if c.get('a_b_disagree'))}")


tab([c for c in calls if c["failing"]], "failing calls (converged False)")
tab([c for c in calls if not c["failing"]], "converged calls")
tab([c for c in calls if c["role"] == "control"], "control rows' calls")
tab([c for c in calls if c["role"] == "TF"], "sampled True->False rows' calls")
tab([c for c in calls if c["role"] == "TF-supplement"], "supplement calls")

print("\nfailing calls, one line each:")
for c in sorted((c for c in calls if c["failing"]), key=lambda c: (float(c["k"]), c["key"], c["sub"], c["group"])):
    print(f"  {c['role']:13s} k={c['k']} q={c['q']} r={c['r']} zr={c['z_response']} sub {c['sub']} "
          f"[{c['z_max']},{c['z_min']}] {c['group']:7s} cyc {c['cycles']} v {c['value_g']} ref {c.get('ref_b')} "
          f"err {c.get('err')} S {c.get('scatter')}({c.get('readings')}) e {c['abserr']} req {c['request']} "
          f"| {c.get('v_declared')}/{c.get('v_request')}/{c.get('v_row_request')} counts {c.get('counts')} "
          f"untrusted {c['untrusted']} guard {c['guard_at_depth_max']} vs-a {c.get('v_declared_vs_a')} "
          f"err_a {c.get('err_a')} a_conv {c.get('ref_a_converged')}")

# ---- rows
rows_out = []
by_row = {}
for c in calls:
    by_row.setdefault(c["key"], []).append(c)
for key, cs in by_row.items():
    hk = tuple(key.split("/"))
    kd, row = qa_by_hex[hk]
    zr = kd[3]
    sc = mp.mpf(1.0 + zr)
    meta = row["meta"]
    total = row["cols"]["total"]
    tae = row["cols"]["total_abserr"]
    A_row = row["cols"].get("A_row", meta.get("A_row"))
    row_req = max(row["rtol"] * abs(total), A_row)
    refd = {(c["sub"], c["group"]) for c in cs if c.get("ref_b")}
    true_err = mp.fsum(sc * (mpf(c["value"]) - mp.mpf(c["ref_b"])) for c in cs if c.get("ref_b"))
    rem2 = []
    for i, sub in enumerate(rd26.levin_subs(meta)):
        for g in sub["groups"]:
            if (i, g["label"]) not in refd:
                rem2.append(g["abserr"] ** 2)
    for sub in meta.get("numeric_quad", {}).get("subintervals", []):
        rem2.append(sub["abserr"] ** 2)
    rem = math.sqrt(math.fsum(rem2))
    role = cs[0]["role"]
    rows_out.append(dict(key=key, role=role, k=f"{kd[0]:.4g}", q=f"{kd[1]:.4g}", r=f"{kd[2]:.4g}",
                         z_response=f"{zr:.6g}", n_referenced=len(refd), n_unreferenced=len(rem2),
                         total=f"{total:.10g}", total_abserr=f"{tae:.4g}", row_request=f"{row_req:.4g}",
                         request_by="rtol" if row["rtol"] * abs(total) >= A_row else "A_row",
                         total_converged=row["cols"]["total_converged"],
                         total_within_request=row["cols"]["total_within_request"],
                         true_err=mp.nstr(true_err, 6), remainder=f"{rem:.4g}",
                         true_over_abserr=mp.nstr(abs(true_err) / tae, 4),
                         true_over_request=mp.nstr(abs(true_err) / row_req, 4),
                         true_plus_rem_over_request=mp.nstr((abs(true_err) + rem) / row_req, 4),
                         p26_3=bool(abs(true_err) + rem <= row_req)))
rows_out.sort(key=lambda r: (r["role"], float(r["k"]), r["key"]))
with open(od / "rows.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows_out[0]))
    w.writeheader()
    for r in rows_out:
        w.writerow(r)
print("\nrows (true total error = sum over referenced calls of (1+z)(v - ref); remainder = rss of unreferenced "
      "stored abserr):")
for r in rows_out:
    print(f"  {r['role']:13s} k={r['k']} q={r['q']} r={r['r']} zr={r['z_response']} ref {r['n_referenced']} "
          f"unref {r['n_unreferenced']} | total {r['total']} total_abserr {r['total_abserr']} request "
          f"{r['row_request']} ({r['request_by']}) conv {r['total_converged']} within {r['total_within_request']} | "
          f"true {r['true_err']} rem {r['remainder']} |true|/abserr {r['true_over_abserr']} |true|/req "
          f"{r['true_over_request']} (|true|+rem)/req {r['true_plus_rem_over_request']} P-26.3 {r['p26_3']}")

# ---- P-26.2: every sampled failing group honest against its declared error, or true error within the row's request
print("\nP-26.2 per referenced failing call (honest vs declared, or (1+z)|v-ref| <= row request):")
fc = [c for c in calls if c["failing"] and c.get("ref_b")]
ok = [c for c in fc if c["v_declared"] == "honest" or float(c["err_scaled_over_row_request"]) <= 1.0]
print(f"  {len(ok)} of {len(fc)} hold; the rule's sample: "
      f"{sum(1 for c in ok if c['role'] != 'TF-supplement')} of {sum(1 for c in fc if c['role'] != 'TF-supplement')}")
