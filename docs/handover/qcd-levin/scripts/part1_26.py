"""handover prompt 26 section 2 (Part 1, the readings, no replay). Successor of prompt 24's review scripts
qsi_flips.py / qsi_groupnorm.py / qsi_work.py. Writes, under var/handover-26/out/:
  groups_Q-a.csv.gz, groups_Q-b.csv.gz  -- every group of every row (item 1)
  flips.txt          -- the flip counts recomputed (prompt 24's 65 / 27 / 11 / 1,058 and 392 / 769)
  q1_location.txt    -- the failing groups by point, side, factor and width (item 2)
  q6_flipped.txt     -- the 27 False->True and 11 False->False rows (item 3)
  q7_work.txt        -- Levin's work above against below each point (item 4), with L-a's baseline
  shares.txt         -- the failing groups' atol shares against their rows' other groups (item 5)
  rows_index.json    -- per Q-a row: key (hex), flags in both, failing groups, places (for select26.py)
Rules: state/rules.md (sections 1-2). Usage: python part1_26.py"""

import csv
import gzip
import io
import json
import math
import statistics
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rd26  # noqa: E402

OUT = rd26.ROOT / "out"
OUT.mkdir(exist_ok=True)

HEAD = subprocess.run(["git", "-C", str(rd26.MAIN), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

QA, hA = rd26.load("Q-a")
QB, hB = rd26.load("Q-b")
LA, hL = rd26.load("L-a")
PROV = (f"# tree {HEAD} (read only); readings by SHA-256: Q-a {hA}, Q-b {hB}, L-a {hL}\n"
        f"# Q-a is store var/datastores/handover-24-qcd-after.sqlite (primary 7f9a7fdf...), Q-b handover-24-qcd-before (b767af24...)\n")
assert set(QA) == set(QB), "Q-a and Q-b rows differ"
KEYS = sorted(QA)  # rules.md section 1: by the doubles, k first


def flag(row, c):
    v = row["cols"][c]
    return None if v is None else bool(v)


# ---- item 1: every group of every row -----------------------------------------------------------------------------
GCOLS = ["k", "q", "r", "z_response", "total_converged", "total_within_request", "sub", "z_max", "z_min", "log_width",
         "regime", "n_groups", "touches", "nearest_point", "nearest_side", "nearest_factor", "group", "converged",
         "abserr", "value", "regions", "evaluations", "elapsed", "stationary_points", "window_pieces",
         "guarded_regions", "phase_limited", "atol_share_recomputed"]


def group_rows(rows):
    for key in KEYS:
        row = rows[key]
        pts = rd26.points_of(row["meta"])
        sh, _ = rd26.shares(row)
        for i, sub in enumerate(rd26.levin_subs(row["meta"])):
            pl = rd26.places(sub, pts)
            nb = rd26.nearest(sub, pts) if pts else None
            for g in sub["groups"]:
                yield [*(x.hex() for x in key), flag(row, "total_converged"), flag(row, "total_within_request"), i,
                       sub["z_max"].hex(), sub["z_min"].hex(), rd26.width(sub["z_max"], sub["z_min"]),
                       "".join(n for n, f in zip("Gqr", sub["regime"]) if f), len(sub["groups"]),
                       ";".join(f"{rd26.point_name(z)}:{side}:{pts[z]}" for z, side in pl),
                       rd26.point_name(nb[1]) if nb else "", nb[2] if nb else "", pts[nb[1]] if nb else "",
                       g["label"], g["converged"], g["abserr"], g["value"], g["regions"], g["evaluations"],
                       g["elapsed"], g["stationary_points"], g["window_pieces"], g["guarded_regions"],
                       g["phase_limited"], sh[i]]


for name, rows, h in (("Q-a", QA, hA), ("Q-b", QB, hB)):
    buf = io.StringIO()
    buf.write(PROV.replace("# ", "# ", 1))
    buf.write(f"# groups of reading {name} ({h})\n")
    w = csv.writer(buf)
    w.writerow(GCOLS)
    n = 0
    for gr in group_rows(rows):
        w.writerow(gr)
        n += 1
    data = buf.getvalue().encode()
    p = OUT / f"groups_{name}.csv"
    if len(data) > 2_000_000:
        p = p.with_suffix(".csv.gz")
        with gzip.GzipFile(p, "wb", mtime=0) as f:
            f.write(data)
    else:
        p.write_bytes(data)
    print(f"{p.name}: {n} groups")

# ---- flips ---------------------------------------------------------------------------------------------------------
flips = {}
lines = [PROV, "# total_converged, Q-b -> Q-a, and whether the partition gained sub-intervals\n"]
c = Counter()
for key in KEYS:
    b, a = QB[key], QA[key]
    t = (flag(b, "total_converged"), flag(a, "total_converged"))
    nb, na = len(rd26.partition_subs(b["meta"])), len(rd26.partition_subs(a["meta"]))
    gained = "gained" if na > nb else ("same" if na == nb else "lost")
    flips[key] = (t, gained)
    c[(f"{t[0]}->{t[1]}", gained)] += 1
for k_, v in sorted(c.items(), key=str):
    lines.append(f"{k_} {v}\n")
gained_rows = sum(1 for v in flips.values() if v[1] == "gained")
lines.append(f"rows whose partition gained sub-intervals: {gained_rows}\n")
cw = Counter((flag(QB[k], "total_within_request"), flag(QA[k], "total_within_request")) for k in KEYS)
lines.append(f"total_within_request Q-b -> Q-a: {dict(sorted(cw.items(), key=str))}\n")
(OUT / "flips.txt").write_text("".join(lines))
print("".join(lines[2:]))

TF = [k for k in KEYS if flips[k][0] == (True, False)]
FT = [k for k in KEYS if flips[k][0] == (False, True)]
FF = [k for k in KEYS if flips[k][0] == (False, False)]
TT_gained = [k for k in KEYS if flips[k][0] == (True, True) and flips[k][1] == "gained"]


def failing(row):
    out = []
    pts = rd26.points_of(row["meta"])
    for i, sub in enumerate(rd26.levin_subs(row["meta"])):
        for g in sub["groups"]:
            if g["converged"] is False:
                out.append((i, sub, g, rd26.places(sub, pts), rd26.nearest(sub, pts) if pts else None, pts))
    return out


# ---- item 2: Q1's location ---------------------------------------------------------------------------------------
L = [PROV, "# Q1: the failing groups (Q-a converged False) of the 65 True->False rows, by place (rules.md section 2)\n"]
per_row = Counter()
cls = Counter()
cls_k = Counter()
widths = defaultdict(list)
not_touching = []
n_fail = 0
fail_list = []
for key in TF:
    fl = failing(QA[key])
    per_row[len(fl)] += 1
    for i, sub, g, pl, nb, pts in fl:
        n_fail += 1
        w = rd26.width(sub["z_max"], sub["z_min"])
        if pl:
            for z, side in pl:
                cls[(rd26.point_name(z), side, pts[z])] += 1
                cls_k[(f"{key[0]:.5g}", rd26.point_name(z), side, pts[z])] += 1
                widths[(rd26.point_name(z), side)].append(w)
        else:
            not_touching.append((key, i, g["label"], rd26.point_name(nb[1]), nb[2], nb[0], w))
        fail_list.append((key, i, sub, g, pl, w))
L.append(f"failing groups: {n_fail} in {len(TF)} rows; per row: {dict(sorted(per_row.items()))}\n")
L.append(f"touching a point: {n_fail - len(not_touching)}; not touching: {len(not_touching)}\n")
for nt in not_touching:
    L.append(f"  NOT TOUCHING: key {rd26.hexkey(nt[0])} sub {nt[1]} group {nt[2]} nearest {nt[3]} {nt[4]} "
             f"(|dlog(1+z)| {nt[5]:.3g}), width {nt[6]:.4g}\n")
L.append("\nby (point, side, factor) [a group touching two points counts in both]:\n")
for k_, v in sorted(cls.items()):
    L.append(f"  {k_}: {v}\n")
L.append("\nby (k, point, side, factor):\n")
for k_, v in sorted(cls_k.items(), key=lambda t: (float(t[0][0]), t[0][1:])):
    L.append(f"  {k_}: {v}\n")
L.append("\nsub-interval width in log(1+z) of the failing groups, by (point, side): n, min, median, max\n")
for k_, ws in sorted(widths.items()):
    L.append(f"  {k_}: {len(ws)}, {min(ws):.4g}, {statistics.median(ws):.4g}, {max(ws):.4g}\n")
# for comparison: widths of every Levin sub-interval touching a point in all Q-a rows, and of the failing ones'
allw = defaultdict(list)
for key in KEYS:
    pts = rd26.points_of(QA[key]["meta"])
    for sub in rd26.levin_subs(QA[key]["meta"]):
        for z, side in rd26.places(sub, pts):
            allw[(rd26.point_name(z), side)].append(rd26.width(sub["z_max"], sub["z_min"]))
L.append("\nfor comparison, every Q-a Levin sub-interval touching a point (all 1,161 rows): n, min, median, max\n")
for k_, ws in sorted(allw.items()):
    L.append(f"  {k_}: {len(ws)}, {min(ws):.4g}, {statistics.median(ws):.4g}, {max(ws):.4g}\n")
# failure rate of groups by sub-interval width decile among sub-intervals touching a point
L.append("\nfailing fraction of groups in Q-a sub-intervals touching a point, by width bin (all rows):\n")
bins = [0, 0.01, 0.03, 0.1, 0.3, 1, 3, 100]
tot = Counter()
bad = Counter()
for key in KEYS:
    pts = rd26.points_of(QA[key]["meta"])
    for sub in rd26.levin_subs(QA[key]["meta"]):
        if rd26.places(sub, pts):
            w = rd26.width(sub["z_max"], sub["z_min"])
            b = max(i for i in range(len(bins) - 1) if w >= bins[i])
            for g in sub["groups"]:
                tot[b] += 1
                bad[b] += g["converged"] is False
for b in sorted(tot):
    L.append(f"  [{bins[b]}, {bins[b + 1]}): {bad[b]} / {tot[b]}\n")
L.append("\nevery failing group in Q-a, all rows (not only the 65), touching / not touching a point:\n")
allfail = Counter()
for key in KEYS:
    for i, sub, g, pl, nb, pts in failing(QA[key]):
        allfail[("touching" if pl else "not touching", f"{flips[key][0]}")] += 1
for k_, v in sorted(allfail.items(), key=str):
    L.append(f"  {k_}: {v}\n")
L.append("\nthe 76 failing groups, one line each: key (hex) | sub | z_max | z_min | width | places | group | regime | "
         "n_groups\n")
for key, i, sub, g, pl, w in fail_list:
    pts = rd26.points_of(QA[key]["meta"])
    L.append(f"  {'/'.join(rd26.hexkey(key))} | {i} | {sub['z_max']:.6g} | {sub['z_min']:.6g} | {w:.4g} | "
             f"{';'.join(f'{rd26.point_name(z)}:{s_}:{pts[z]}' for z, s_ in pl) or 'none'} | {g['label']} | "
             f"{''.join(n for n, f in zip('Gqr', sub['regime']) if f)} | {len(sub['groups'])}\n")
(OUT / "q1_location.txt").write_text("".join(L))
print("".join(L[2:6]))

# ---- item 3: Q6 ----------------------------------------------------------------------------------------------------
L = [PROV, "# Q6: for each False->True (27) and False->False (11) row, the failing groups of Q-b and what their z range "
           "holds in Q-a\n"]
q6c = Counter()
for title, keys in (("False->True", FT), ("False->False", FF)):
    L.append(f"\n== {title}: {len(keys)} rows\n")
    for key in keys:
        b, a = QB[key], QA[key]
        ptsA = rd26.points_of(a["meta"])
        L.append(f"row {'/'.join(rd26.hexkey(key))} (k={key[0]:.5g}, q={key[1]:.5g}, r={key[2]:.5g}, "
                 f"z={key[3]:.6g})\n")
        for i, sub, g, _, _, _ in failing(b):
            lo, hi = sub["z_min"], sub["z_max"]
            inside = [pt for pt in sorted(ptsA, reverse=True) if lo < pt < hi]
            L.append(f"  Q-b sub {i} [{hi:.6g}, {lo:.6g}] width {rd26.width(hi, lo):.4g} group {g['label']} failed; "
                     f"Q-a declared points strictly inside: {[rd26.point_name(p) for p in inside]}\n")
            for j, s2 in enumerate(rd26.levin_subs(a["meta"])):
                if s2["z_min"] < hi and s2["z_max"] > lo:
                    gs = [x for x in s2["groups"] if x["label"] == g["label"]]
                    st = gs[0]["converged"] if gs else "absent"
                    pl = rd26.places(s2, ptsA)
                    L.append(f"    Q-a sub {j} [{s2['z_max']:.6g}, {s2['z_min']:.6g}] "
                             f"{';'.join(f'{rd26.point_name(z)}:{s_}' for z, s_ in pl) or 'touches none'}: "
                             f"group {g['label']} converged {st}; failing in sub: "
                             f"{[x['label'] for x in s2['groups'] if x['converged'] is False]}\n")
            q6c[(title, "Q-b sub contains a Q-a point" if inside else "no Q-a point inside")] += 1
        for i, sub, g, pl, nb, pts in failing(a):
            L.append(f"  Q-a still failing: sub {i} group {g['label']} "
                     f"{';'.join(f'{rd26.point_name(z)}:{s_}' for z, s_ in pl) or 'touches none'}\n")
L.insert(2, "summary (Q-b failing groups): " + json.dumps({f"{k[0]} | {k[1]}": v for k, v in sorted(q6c.items())})
         + "\n")
(OUT / "q6_flipped.txt").write_text("".join(L))
print(L[2])

# ---- item 4: Q7 ----------------------------------------------------------------------------------------------------


def sub_work(sub):
    w = rd26.width(sub["z_max"], sub["z_min"])
    ev = sum(g["evaluations"] for g in sub["groups"])
    rg = sum(g["regions"] for g in sub["groups"])
    return w, ev, rg


def q(xs, p):
    xs = sorted(xs)
    if not xs:
        return float("nan")
    i = p * (len(xs) - 1)
    lo = math.floor(i)
    hi = math.ceil(i)
    return xs[lo] + (xs[hi] - xs[lo]) * (i - lo)


L = [PROV, "# Q7: per declared point and k, the Levin sub-interval just above it against the one just below it, in the "
           "same Q-a row: Levin evaluations and regions (summed over the sub-interval's groups) per unit log(1+z), "
           "ratio above/below. Prompt 19's R1 range, in f evaluations on its windows: 0.23-78.9.\n"]
ratio = defaultdict(lambda: {"ev": [], "rg": [], "ev_abs": [], "rg_abs": []})
pair_records = []
for key in KEYS:
    a = QA[key]
    pts = rd26.points_of(a["meta"])
    subs = rd26.levin_subs(a["meta"])
    for z in pts:
        above = [s_ for s_ in subs if s_["z_min"] == z]
        below = [s_ for s_ in subs if s_["z_max"] == z]
        if len(above) != 1 or len(below) != 1:
            continue
        wa, ea, ra = sub_work(above[0])
        wb, eb, rb = sub_work(below[0])
        cl = (f"{key[0]:.5g}", rd26.point_name(z))
        ratio[cl]["ev"].append((ea / wa) / (eb / wb))
        ratio[cl]["rg"].append((ra / wa) / (rb / wb))
        ratio[cl]["ev_abs"].append((ea, eb))
        ratio[cl]["rg_abs"].append((ra, rb))
        pair_records.append(dict(key=rd26.hexkey(key), point=rd26.point_name(z), z=z.hex(), w_above=wa, w_below=wb,
                                 ev_above=ea, ev_below=eb, rg_above=ra, rg_below=rb,
                                 n_above=len(above[0]["groups"]), n_below=len(below[0]["groups"])))
L.append("(k, point): pairs | evaluations per unit log: min, q1, median, q3, max | regions per unit log: min, q1, "
         "median, q3, max | raw evaluations above/below, median\n")
allev = []
for cl in sorted(ratio, key=lambda t: (float(t[0]), t[1])):
    r = ratio[cl]
    ev, rg = r["ev"], r["rg"]
    allev += ev
    raw = [x / y for x, y in r["ev_abs"]]
    L.append(f"  {cl}: {len(ev)} | {min(ev):.3g}, {q(ev, .25):.3g}, {q(ev, .5):.3g}, {q(ev, .75):.3g}, {max(ev):.3g} | "
             f"{min(rg):.3g}, {q(rg, .25):.3g}, {q(rg, .5):.3g}, {q(rg, .75):.3g}, {max(rg):.3g} | "
             f"{statistics.median(raw):.3g}\n")
L.append(f"all pairs: {len(allev)}; evaluations per unit log above/below: min {min(allev):.3g}, q1 {q(allev, .25):.3g}, "
         f"median {q(allev, .5):.3g}, q3 {q(allev, .75):.3g}, max {max(allev):.3g}\n")
# work density of every Levin sub-interval by place, absolute (evaluations per unit log), Q-a; and L-a's baseline
L.append("\nevaluations per unit log(1+z) of a Levin sub-interval, by place, Q-a (k, place): n, median, max\n")
dens = defaultdict(list)
for key in KEYS:
    a = QA[key]
    pts = rd26.points_of(a["meta"])
    for s_ in rd26.levin_subs(a["meta"]):
        w, ev, rg = sub_work(s_)
        pl = rd26.places(s_, pts)
        tag = "+".join(f"{rd26.point_name(z)}:{side}" for z, side in pl) or "touches none"
        dens[(f"{key[0]:.5g}", tag)].append(ev / w)
for cl in sorted(dens, key=lambda t: (float(t[0]), t[1])):
    xs = dens[cl]
    L.append(f"  {cl}: {len(xs)}, {statistics.median(xs):.4g}, {max(xs):.4g}\n")
LK = sorted(LA)
ldens = defaultdict(list)
ladj = []
for key in LK:
    subs = rd26.levin_subs(LA[key]["meta"])
    for s_ in subs:
        w, ev, rg = sub_work(s_)
        ldens[f"{key[0]:.5g}"].append(ev / w)
    for s1, s2 in zip(subs, subs[1:]):
        if s1["z_min"] == s2["z_max"]:
            w1, e1, _ = sub_work(s1)
            w2, e2, _ = sub_work(s2)
            ladj.append((e1 / w1) / (e2 / w2))
L.append(f"\nL-a baseline (LambdaCDM declares no point; {len(LK)} rows): evaluations per unit log(1+z) of a Levin "
         f"sub-interval, per k: n, median, max\n")
for kk in sorted(ldens, key=float):
    xs = ldens[kk]
    L.append(f"  k={kk}: {len(xs)}, {statistics.median(xs):.4g}, {max(xs):.4g}\n")
if ladj:
    L.append(f"L-a adjacent Levin sub-intervals (upper/lower, split at a hand-over, not a point): {len(ladj)} pairs; "
             f"min {min(ladj):.3g}, q1 {q(ladj, .25):.3g}, median {q(ladj, .5):.3g}, q3 {q(ladj, .75):.3g}, "
             f"max {max(ladj):.3g}\n")
else:
    L.append("L-a has no adjacent Levin sub-intervals\n")
# Q-b's baseline for the same rows: the sub-interval that held the point, density
(OUT / "q7_work.txt").write_text("".join(L))
(OUT / "q7_pairs.json").write_text(json.dumps(pair_records, indent=0))
print("".join(L[2:4]), L[-1] if L else "")

# ---- item 5: shares ------------------------------------------------------------------------------------------------
L = [PROV, "# atol shares (recomputed from the stored partition, rd26.shares; not held in the stored metadata). A "
           "group's share is atol_sub / n_groups, atol_sub = atol * width / total width. The group's request is "
           "max(share, rtol |value_unscaled|); value_unscaled = stored value / (1 + z_response).\n"]
Arow_check = []
for key in KEYS:
    sh, A = rd26.shares(QA[key])
    st = QA[key]["meta"]["A_row"]
    Arow_check.append(abs(A - st) / st if st else 0.0)
L.append(f"recomputed A_row against stored, all {len(KEYS)} Q-a rows: max relative difference {max(Arow_check):.3g}\n")
L.append("failing group | its share | min, median, max of the row's other groups' shares | share/min other | "
         "share as a fraction of rtol|value| | row's request\n")
share_ratio = []
atol_dominates = 0
for key in TF:
    row = QA[key]
    sh, _ = rd26.shares(row)
    scale = 1.0 + key[3]
    others = []
    for i, sub in enumerate(rd26.levin_subs(row["meta"])):
        for g in sub["groups"]:
            if g["converged"] is not False:
                others.append(sh[i])
    for i, sub, g, pl, nb, pts in failing(row):
        v = g["value"] / scale
        frac = sh[i] / (row["rtol"] * abs(v)) if v else float("inf")
        atol_dominates += frac > 1
        share_ratio.append(sh[i] / min(others) if others else float("nan"))
        req = max(row["rtol"] * abs(row["cols"]["total"]), row["meta"]["A_row"])
        L.append(f"  {'/'.join(rd26.hexkey(key))} sub {i} {g['label']} | {sh[i]:.3g} | "
                 f"{min(others):.3g}, {statistics.median(others):.3g}, {max(others):.3g} | "
                 f"{sh[i] / min(others):.3g} | {frac:.3g} | {req:.3g}\n")
L.insert(3, f"failing groups whose share exceeds rtol|value| (atol dominates their request): {atol_dominates} of "
            f"{len(share_ratio)}; share / smallest other share in the row: min {min(share_ratio):.3g}, median "
            f"{statistics.median(share_ratio):.3g}, max {max(share_ratio):.3g}\n")
(OUT / "shares.txt").write_text("".join(L))
print("".join(L[2:4]))

# ---- index for select26.py ---------------------------------------------------------------------------------------
idx = []
for key in KEYS:
    a = QA[key]
    pts = rd26.points_of(a["meta"])
    fails = []
    for i, sub, g, pl, nb, _ in failing(a):
        fails.append(dict(sub=i, group=g["label"],
                          places=[[rd26.point_name(z), side, pts[z]] for z, side in pl],
                          nearest=[rd26.point_name(nb[1]), nb[2], pts[nb[1]]] if nb else None))
    touching = []
    for i, sub in enumerate(rd26.levin_subs(a["meta"])):
        for z, side in rd26.places(sub, pts):
            touching.append([i, rd26.point_name(z), side, pts[z]])
    idx.append(dict(key=rd26.hexkey(key), flip=f"{flips[key][0][0]}->{flips[key][0][1]}", partition=flips[key][1],
                    fails=fails, touching=touching))
(OUT / "rows_index.json").write_text(json.dumps(idx))
print("rows_index.json:", len(idx))
