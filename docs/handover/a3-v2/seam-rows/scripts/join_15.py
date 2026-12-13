"""handover prompt 15, section 1 step 3: the join.

Reads every A3 v2 QuadSourceIntegral row (following docs/handover/a3-v2/seam/scripts/seam_census.py: the primary and
every shard opened `mode=ro`; the maps redshift, wavenumber_exit_time/wavenumber and tolerance from shard 0; sqlite3 and
json only). It takes shard, serial, the k/q/r exit-time serials and k, q, r (/Mpc), the z_response serial and z, total,
total_abserr, total_converged, total_phase_limited, analytic_rad, and from metadata the partition's sub-intervals (regime,
method, clamp_gaps_log1pz) and analytic's abserr and converged.

It then joins Part D's index rows.jsonl on its `row` field (<shard>-<serial>), separately for rtol_s 1e-7 and 1e-8, and
streams the census checkpoint one line at a time (never whole). For every unit it keeps the stored-row record
(summarise_stored's total, total_abserr, total_converged), the result, status, tree_head, rebuild_checks_all_hold, the
analytic block (analytic_06h.h), a summary of the group calls (count, the largest max_depth, the summed num_regions,
whether all converged), the pickle pointer, and whether any key anywhere in the record is named "partition" or
"handover".

Checks (each prints FAIL and makes the exit status 1):
  - 9280 A3 v2 rows at (atol, rtol) = (1e-32, 1e-7), every partition parses;
  - 9280 index lines at each rtol, each status "done", each row joined to exactly one A3 v2 row, one to one;
  - exactly one checkpoint record per unit, 18,560 in all;
  - for every unit, the checkpoint's stored total equals A3 v2's total bit for bit (float.hex), and so do
    total_abserr and total_converged (recorded; total is the stop condition);
  - for every unit, the index's result equals the checkpoint's result bit for bit (the index is read correctly).
Records how often the census's analytic_rad differs from A3 v2's, and by how much.

Writes var/handover-15/tmp/joined_15.jsonl (one line per A3 v2 row, with its A, H7 and H8 values by hex) and prints the
checks to stdout. Read-only everywhere else. Python standard library only; nothing from the pipeline is imported.

usage: ./venv/bin/python -I var/handover-15/scripts/join_15.py
"""

import hashlib
import json
import math
import os
import sqlite3
import sys
import time
from collections import Counter

REPO = "/Users/ds283/Documents/Code/SecondaryGWKit"
PRIMARY = f"{REPO}/var/datastores/handover-A3-v2-lambdacdm.sqlite"
INDEX = f"{REPO}/var/levin-phase-floor-08/factfinding/state/index/rows.jsonl"
INDEX_SHA = "5e608395e02671be979097c7f7d17c4ee3de67513f8a2a24cf64bcce9b1ac9f4"
CKPT = f"{REPO}/var/runs/levin-phase-floor-08-census-20261202T184219/checkpoint.jsonl"
CKPT_SHA = "8817b441023af67303b99e2bddd43ddd44a857dea3372df6f3bccfc5324d5d22"
OUT = f"{REPO}/var/handover-15/tmp/joined_15.jsonl"
PAIR = (1e-32, 1e-7)
RTOLS = ("1e-7", "1e-8")
TREE_HEAD = "2fe8c438e754b73642c482762c6b0c369f0c2a59"

fails = []


def check(name, ok, detail=""):
    print(f"  [{'ok' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))
    if not ok:
        fails.append(name)


def ro(path):
    return sqlite3.connect(f"file:{os.path.abspath(path)}?mode=ro", uri=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def H(x):
    """float -> hex; a census {"repr", "hex"} -> its hex; None -> None."""
    if x is None:
        return None
    if isinstance(x, dict):
        return x.get("hex")
    if isinstance(x, str):
        return x
    return float(x).hex()


def keys_named(obj, names, found):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in names:
                found.add(k)
            keys_named(v, names, found)
    elif isinstance(obj, list):
        for v in obj:
            keys_named(v, names, found)


def main():
    t0 = time.time()
    print("JOIN (handover prompt 15, step 3)")
    print(f"script        {os.path.abspath(__file__)}")
    print(f"script sha256 {sha256(__file__)}")

    # ---------------------------------------------------------------- A3 v2
    print("\n(a) A3 v2")
    p = ro(PRIMARY)
    shards = [
        os.path.join(os.path.dirname(PRIMARY), os.path.basename(f))
        for (f,) in p.execute("SELECT filename FROM shards ORDER BY serial")
    ]
    p.close()
    print(f"  shards: {[os.path.basename(s) for s in shards]}")
    c0 = ro(shards[0])
    zmap = dict(c0.execute("select serial, z from redshift"))
    kmap = dict(
        c0.execute(
            "select e.serial, w.k_inv_Mpc from wavenumber_exit_time e join wavenumber w on w.serial = e.wavenumber_serial"
        )
    )
    tolmap = {s: 10.0**l for s, l in c0.execute("select serial, log10_tol from tolerance")}
    c0.close()
    cols = (
        "serial, k_wavenumber_exit_serial, q_wavenumber_exit_serial, r_wavenumber_exit_serial, z_response_serial, "
        "atol_serial, rtol_serial, total, total_abserr, total_converged, total_phase_limited, analytic_rad, b, metadata"
    )
    rows = {}
    offpair = 0
    nopart = []
    for i, sh in enumerate(shards):
        c = ro(sh)
        for t in c.execute(f"select {cols} from QuadSourceIntegral"):
            serial, ks, qs, rs, zs, at, rt, tot, tabs, tconv, tpl, arad, b, md = t
            if not (
                math.isclose(tolmap[at], PAIR[0], rel_tol=1e-9) and math.isclose(tolmap[rt], PAIR[1], rel_tol=1e-9)
            ):
                offpair += 1
                continue
            try:
                m = json.loads(md)
                part = m["partition"]
                subs = [
                    {
                        "z_max": float(s["z_max"]).hex(),
                        "z_min": float(s["z_min"]).hex(),
                        "regime": [bool(x) for x in s["regime"]],
                        "method": s["method"],
                        "clamp_gaps_log1pz": {k: float(v).hex() for k, v in s["clamp_gaps_log1pz"].items()},
                    }
                    for s in part["subintervals"]
                ]
                an = m["analytic"]
                an_abserr = an["abserr"]
                an_conv = an["converged"]
                handover_in_partition = "handover" in part
            except Exception as e:  # noqa
                nopart.append((i, serial, repr(e)))
                continue
            rows[f"{i}-{serial}"] = {
                "row": f"{i}-{serial}",
                "shard": i,
                "serial": serial,
                "k_serial": ks,
                "q_serial": qs,
                "r_serial": rs,
                "z_serial": zs,
                "k": float(kmap[ks]).hex(),
                "q": float(kmap[qs]).hex(),
                "r": float(kmap[rs]).hex(),
                "z": float(zmap[zs]).hex(),
                "b": H(b),
                "A": {
                    "total": H(tot),
                    "total_abserr": H(tabs),
                    "total_converged": bool(tconv),
                    "total_phase_limited": None if tpl is None else bool(tpl),
                    "analytic_rad": H(arad),
                    "analytic_abserr": H(an_abserr),
                    "analytic_converged": None if an_conv is None else bool(an_conv),
                    "subintervals": subs,
                    "partition_has_handover": handover_in_partition,
                },
            }
        c.close()
    check("A3 v2 rows at (1e-32, 1e-7)", len(rows) + len(nopart) == 9280, f"{len(rows) + len(nopart)}")
    check("A3 v2 rows at another pair", offpair == 0, f"{offpair}")
    check("every partition and analytic block parses", not nopart, f"{nopart[:5]}")
    print(f"  rows whose partition holds a 'handover' key: {sum(r['A']['partition_has_handover'] for r in rows.values())}")

    # ---------------------------------------------------------------- the index
    print("\n(b) Part D's index rows.jsonl")
    sh_idx = sha256(INDEX)
    check("rows.jsonl SHA-256", sh_idx == INDEX_SHA, sh_idx)
    idx = {r: {} for r in RTOLS}
    n_lines = 0
    bad_status = []
    dup = []
    unknown_rtol = []
    with open(INDEX) as f:
        for line in f:
            n_lines += 1
            d = json.loads(line)
            rt = d["rtol_s"]
            if rt not in idx:
                unknown_rtol.append(d["unit"])
                continue
            if d["row"] in idx[rt]:
                dup.append((rt, d["row"]))
            idx[rt][d["row"]] = d
            if d["status"] != "done":
                bad_status.append((d["unit"], d["status"]))
    check("index lines", n_lines == 18560, f"{n_lines}")
    check("index lines at an rtol other than 1e-7, 1e-8", not unknown_rtol, f"{unknown_rtol[:5]}")
    for rt in RTOLS:
        check(f"index units at rtol {rt}", len(idx[rt]) == 9280, f"{len(idx[rt])}")
        missing = sorted(set(rows) - set(idx[rt]))
        extra = sorted(set(idx[rt]) - set(rows))
        check(f"rtol {rt}: every A3 v2 row has a unit, and every unit an A3 v2 row (one to one)",
              not missing and not extra, f"missing {missing[:5]} extra {extra[:5]}")
        unit_ok = all(idx[rt][r]["unit"] == f"h-{rt}-{r}" for r in idx[rt])
        check(f"rtol {rt}: every unit is named h-{rt}-<row>", unit_ok)
    check("index: duplicate (rtol, row)", not dup, f"{dup[:5]}")
    check("index: every unit status 'done'", not bad_status, f"{bad_status[:5]}")

    # ---------------------------------------------------------------- the checkpoint (streamed)
    print("\n(c) the census checkpoint, streamed one line at a time")
    ck = {}
    n_ck_lines = 0
    n_ck_bytes = 0
    hsh = hashlib.sha256()
    nonunit = Counter()
    ck_dups = []
    with open(CKPT, "rb") as f:
        for raw in f:
            hsh.update(raw)
            n_ck_lines += 1
            n_ck_bytes += len(raw)
            rec = json.loads(raw)
            d = rec.get("data") if isinstance(rec, dict) else None
            if not isinstance(d, dict) or "unit" not in d or "stored" not in d:
                nonunit[str(sorted(rec)[:6]) if isinstance(rec, dict) else type(rec).__name__] += 1
                continue
            uid = rec.get("unit")
            found = set()
            keys_named(d, {"partition", "handover"}, found)
            calls = d.get("calls") or []
            others = d.get("other_calls") or []
            an = ((d.get("analytic_06h") or {}).get("h")) or {}
            res = d.get("result") or {}
            st = d.get("stored") or {}
            summary = {
                "unit": uid,
                "data_unit": d["unit"],
                "row": d["row"],
                "rtol": d["rtol"],
                "status": d["status"],
                "tree_head": d.get("tree_head"),
                "tree_status_short": d.get("tree_status_short"),
                "rebuild_checks_all_hold": d.get("rebuild_checks_all_hold"),
                "stored": {
                    "total": H(st.get("total")),
                    "total_abserr": H(st.get("total_abserr")),
                    "total_converged": st.get("total_converged"),
                },
                "result": {
                    k: H(res.get(k)) for k in ("total", "total_abserr", "numeric_quad", "WKB_Levin", "analytic_rad")
                }
                | {k: res.get(k) for k in ("total_converged", "total_phase_limited")},
                "analytic_h": {"value": H(an.get("value")), "abserr": H(an.get("abserr")), "converged": an.get("converged")},
                "n_group_calls": len(calls),
                "n_other_calls": len(others),
                "group_max_depth": max((c.get("max_depth") or 0 for c in calls), default=None),
                "group_num_regions": sum((c.get("num_regions") or 0) for c in calls),
                "group_all_converged": all(bool(c.get("converged")) for c in calls),
                "keys_partition_handover": sorted(found),
                "pickle": [d.get("pickle"), d.get("pickle_offset"), d.get("pickle_length"), d.get("pickle_record_sha256")],
            }
            if uid in ck:
                ck_dups.append(uid)
            ck[uid] = summary
    ck_sha = hsh.hexdigest()
    check("checkpoint SHA-256 (of the bytes streamed)", ck_sha == CKPT_SHA, ck_sha)
    print(f"  lines {n_ck_lines}, bytes {n_ck_bytes}; unit records {len(ck)}; other records {dict(nonunit)}")
    check("checkpoint: one record per unit", not ck_dups, f"{len(ck_dups)} duplicates, first {ck_dups[:5]}")
    check("checkpoint: 18,560 unit records", len(ck) == 18560, f"{len(ck)}")
    check("checkpoint: record key 'unit' equals data.unit", all(v["unit"] == v["data_unit"] for v in ck.values()))
    check("checkpoint: every unit's status 'done'", all(v["status"] == "done" for v in ck.values()),
          f"{Counter(v['status'] for v in ck.values())}")
    check("checkpoint: every unit's tree_head is h's 2fe8c438, status clean",
          all(v["tree_head"] == TREE_HEAD and v["tree_status_short"] == "" for v in ck.values()),
          f"{Counter((v['tree_head'], v['tree_status_short']) for v in ck.values())}")
    check("checkpoint: every unit's rebuild checks hold", all(v["rebuild_checks_all_hold"] is True for v in ck.values()),
          f"{Counter(v['rebuild_checks_all_hold'] for v in ck.values())}")
    kp = Counter(tuple(v["keys_partition_handover"]) for v in ck.values())
    print(f"  records holding a key named 'partition' or 'handover', anywhere: {dict(kp)}")

    # ---------------------------------------------------------------- the join and the bit-for-bit checks
    print("\n(d) the join, and the stored rows bit for bit")
    out_rows = []
    for rt in RTOLS:
        tag = "H7" if rt == "1e-7" else "H8"
        no_ck = []
        tot_diff, abserr_diff, conv_diff, res_diff = [], [], [], []
        an_diff = []
        an_rel = []
        for r, row in rows.items():
            uid = f"h-{rt}-{r}"
            if uid not in ck:
                no_ck.append(uid)
                continue
            u = ck[uid]
            ix = idx[rt][r]
            if u["row"] != r or u["rtol"] != rt:
                no_ck.append(uid)
            if u["stored"]["total"] != row["A"]["total"]:
                tot_diff.append((uid, u["stored"]["total"], row["A"]["total"]))
            if u["stored"]["total_abserr"] != row["A"]["total_abserr"]:
                abserr_diff.append(uid)
            if bool(u["stored"]["total_converged"]) != row["A"]["total_converged"]:
                conv_diff.append(uid)
            ir = ix["result"]
            for k in ("total", "total_abserr", "numeric_quad", "WKB_Levin", "analytic_rad", "total_converged",
                      "total_phase_limited"):
                if ir.get(k) != u["result"].get(k):
                    res_diff.append((uid, k))
            a_c = float.fromhex(ir["analytic_rad"])
            a_a = float.fromhex(row["A"]["analytic_rad"])
            if ir["analytic_rad"] != row["A"]["analytic_rad"]:
                an_diff.append(uid)
                an_rel.append(abs(a_c / a_a - 1.0) if a_a != 0 else math.inf)
            row[tag] = {
                "unit": uid,
                "total": ir["total"],
                "total_abserr": ir["total_abserr"],
                "total_converged": ir["total_converged"],
                "total_phase_limited": ir["total_phase_limited"],
                "numeric_quad": ir["numeric_quad"],
                "WKB_Levin": ir["WKB_Levin"],
                "analytic_rad": ir["analytic_rad"],
                "analytic_abserr": u["analytic_h"]["abserr"],
                "analytic_converged": u["analytic_h"]["converged"],
                "n_group_calls": u["n_group_calls"],
                "group_max_depth": u["group_max_depth"],
                "group_num_regions": u["group_num_regions"],
                "group_all_converged": u["group_all_converged"],
                "pickle": u["pickle"],
            }
        check(f"rtol {rt}: every A3 v2 row has its own checkpoint record (row and rtol agree)", not no_ck,
              f"{no_ck[:5]}")
        check(f"rtol {rt}: stored total == A3 v2 total, bit for bit, all {len(rows)}", not tot_diff,
              f"{len(tot_diff)} differ, first {tot_diff[:3]}")
        check(f"rtol {rt}: stored total_abserr == A3 v2's, bit for bit", not abserr_diff, f"{len(abserr_diff)} differ")
        check(f"rtol {rt}: stored total_converged == A3 v2's", not conv_diff, f"{len(conv_diff)} differ")
        check(f"rtol {rt}: index result == checkpoint result, bit for bit (7 fields)", not res_diff,
              f"{len(res_diff)} differ, first {res_diff[:3]}")
        if an_rel:
            srt = sorted(an_rel)
            med = srt[len(srt) // 2]
            print(f"  rtol {rt}: the census's analytic_rad differs from A3 v2's (bit pattern) on {len(an_diff)} of "
                  f"{len(rows)} rows; |census/A3 - 1|: min {srt[0]:.3e}, median {med:.3e}, max {srt[-1]:.3e}; "
                  f"> 1e-12 on {sum(x > 1e-12 for x in srt)}, > 1e-9 on {sum(x > 1e-9 for x in srt)}, "
                  f"> 1e-6 on {sum(x > 1e-6 for x in srt)}")
        else:
            print(f"  rtol {rt}: the census's analytic_rad equals A3 v2's, bit for bit, on every row")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        for r in sorted(rows, key=lambda x: (rows[x]["shard"], rows[x]["serial"])):
            f.write(json.dumps(rows[r], sort_keys=True) + "\n")
    print(f"\nwritten {OUT}: {len(rows)} lines, {os.path.getsize(OUT)} bytes, sha256 {sha256(OUT)}")
    print(f"elapsed {time.time() - t0:.1f} s")
    print(f"\nJOIN {'HOLDS' if not fails else 'FAILS'}; failed checks: {fails}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
