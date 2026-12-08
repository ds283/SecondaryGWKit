"""Generate scripts/capture/replay08_r34.py from 07d's rehearsal replay07d_r33.py (62484f62): the store tags shifted
(R32 -> R33, R33 -> R34 in every name, key and label, outside the protected strings "prompt 07d r33", "prompt 07c r32",
"prompt 07b r31", "prompt 07a r30", "route_07a", "changed_vs_r28", "refusals_07b", "interest_07b", "replay07b_r31",
"chase_07c", "replay07c_r32", "cc_07d", "replay07d_r33"), then asserted replacements, each marked "prompt 08 r34" in the
output: the paths (this rehearsal, R34's store, R33 as the parent store and R33's block captures, the 08 worktree); the
headers' subjects; and each call's knot_08 (worker.py: num_knot_checks, num_knot_values, num_knot_solves, knots_supplied,
knots_len, span_reversed) carried into the checks and the refcap check, summed over the replayed calls, and, per row, over
EVERY call of the unit (group and other, matched to a record or not), written to the checks file as rows_knot_08 with the
calls given no knots and the calls with a reversed span given knots listed. Every row and every Levin record replayed and
checked, as 07d's. levin-phase-floor 08, rehearsal agent. Run once: python -I -B make_replay08_r34.py"""
import hashlib
import re

D = "/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/rehearsal/scripts/capture/"
raw = open(D + "replay07d_r33.py", "rb").read()
assert hashlib.sha256(raw).hexdigest().startswith("62484f62")
s = raw.decode()
doc_end = s.index('"""', 3) + 3
doc, body = s[:doc_end], s[doc_end:]
prot = ["prompt 07d r33", "prompt 07c r32", "prompt 07b r31", "prompt 07a r30", "route_07a", "changed_vs_r28", "refusals_07b",
        "interest_07b", "replay07b_r31", "chase_07c", "replay07c_r32", "cc_07d", "replay07d_r33"]
for i, p in enumerate(prot):
    body = body.replace(p, f"@@P{i}@@")
n = [0]


def f(m):
    n[0] += 1
    return {"32": "33", "33": "34"}[m.group(1)]


body = re.sub(r'(?<=[A-Za-z_])(32|33)(?![0-9])', f, body)
print("tag shifts", n[0])
for i, p in enumerate(prot):
    body = body.replace(f"@@P{i}@@", p)
KNOT_AGG = '''    # prompt 08 r34: the knot counts (prompt 08 section 1.4) over every replayed call, by kind; and per row over EVERY call
    # of its unit (group and other), for section 9.3.4's "a row may move only if one of its calls has num_knot_checks above 0"
    kt = Counter()
    rows_knot_08, calls_no_knots, calls_reversed = [], [], []
    for e in rows:
        if not (e["touched"] or e["p1"] or e["wid"] or e.get("replay_07d")):
            continue
        u, _, _ = units[f"h-1e-7-{e['R34']['shard']}-{e['R34']['serial']}"]
        per = Counter()
        for kind_, cl in (("group", u.get("calls") or []), ("other", u.get("other_calls") or [])):
            for c in cl:
                ks = c.get("knot_08") or {}
                kt[(kind_, "calls")] += 1
                per[(kind_, "calls")] += 1
                if ks.get("num_knot_checks") is None:
                    kt[(kind_, "<no count>")] += 1
                    per[(kind_, "<no count>")] += 1
                    continue
                for k_ in ("num_knot_checks", "num_knot_values", "num_knot_solves"):
                    kt[(kind_, k_)] += ks[k_]
                    per[(kind_, k_)] += ks[k_]
                kt[(kind_, "calls with a knot check")] += ks["num_knot_checks"] > 0
                per[(kind_, "calls with a knot check")] += ks["num_knot_checks"] > 0
                kt[(kind_, "calls returning K")] += ks["num_knot_values"] > 0
                kt[(kind_, f"knots_supplied {ks.get('knots_supplied')}")] += 1
                kt[(kind_, "calls given an empty list")] += ks.get("knots_len") == 0
                if not ks.get("knots_supplied"):
                    calls_no_knots.append({"key": e["key"], "kind": kind_, "index": c["index"], "notify_label": c["notify_label"],
                                           "knot_08": ks})
                if ks.get("knots_supplied") and ks.get("span_reversed"):
                    calls_reversed.append({"key": e["key"], "kind": kind_, "index": c["index"], "notify_label": c["notify_label"],
                                           "knot_08": ks})
        rows_knot_08.append({"key": e["key"], "uid": f"h-1e-7-{e['R34']['shard']}-{e['R34']['serial']}",
                             "status": u["status"], "counts": {f"{a}|{b}": v for (a, b), v in sorted(per.items())}})
    print(f"knot counts over the replayed calls: {dict(sorted(kt.items()))}")  # prompt 08 r34
    print(f"calls given no knots (knots_supplied not true): {len(calls_no_knots)}; calls given knots with a reversed span: "
          f"{len(calls_reversed)}")  # prompt 08 r34
    for x in calls_no_knots[:50] + calls_reversed:
        print(f"  {x}")
'''
reps = [
    ('REH = MAIN / "var" / "levin-phase-floor-07d" / "rehearsal"  # prompt 07d r33\n',
     'REH = MAIN / "var" / "levin-phase-floor-08" / "rehearsal"  # prompt 08 r34\n', 1),
    ('STORES = {"h": MAIN / "var" / "datastores" / "levin-phase-floor-07d-r34.sqlite"}  # prompt 07d r33\n',
     'STORES = {"h": MAIN / "var" / "datastores" / "levin-phase-floor-08-r34.sqlite"}  # prompt 08 r34\n', 1),
    ('TAG = {"h": "R34"}  # prompt 07d r33\n', 'TAG = {"h": "R34"}  # prompt 08 r34\n', 1),
    ('R33_STORE = MAIN / "var" / "datastores" / "levin-phase-floor-07c-r33.sqlite"  # prompt 07d r33: R33, the parent rehearsal, read for the record\n',
     'R33_STORE = MAIN / "var" / "datastores" / "levin-phase-floor-07d-r33.sqlite"  # prompt 08 r34: R33, the parent rehearsal, read for the record\n', 1),
    ('R33_REH = MAIN / "var" / "levin-phase-floor-07c" / "rehearsal"  # prompt 07d r33: R33\'s block captures (read only)\n',
     'R33_REH = MAIN / "var" / "levin-phase-floor-07d" / "rehearsal"  # prompt 08 r34: R33\'s block captures (read only)\n', 1),
    ('W = Path("/Users/ds283/Documents/Code/SecondaryGWKit-lpf07d-80804e7")  # prompt 07d r33\n',
     'W = Path("/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43")  # prompt 08 r34\n', 1),
    ('sorted(STORES["h"].parent.glob("levin-phase-floor-07d-r34*.sqlite")) + sorted(R33_STORE.parent.glob("levin-phase-floor-07c-r33*.sqlite"))  # prompt 07d r33\n',
     'sorted(STORES["h"].parent.glob("levin-phase-floor-08-r34*.sqlite")) + sorted(R33_STORE.parent.glob("levin-phase-floor-07d-r33*.sqlite"))  # prompt 08 r34\n', 1),
    ('"prompt 07d r33: the rows to replay (every row), the four-block rows and the records of interest"',
     '"prompt 08 r34: the rows to replay (every row), the four-block rows and the records of interest"', 1),
    ('f"prompt 07d r33: run {spec[\'name\']}"', 'f"prompt 08 r34: run {spec[\'name\']}"', 1),
    ('"prompt 07d r33: the replay checked against R34, record by record"',
     '"prompt 08 r34: the replay checked against R34, record by record"', 1),
    ('"prompt 07d r33: the four blocks at h, checked against R34, and each capture against R33\'s"',
     '"prompt 08 r34: the four blocks at h, checked against R34, and each capture against R33\'s"', 1),
    ('"prompt 07d r33: the captures of the group records of interest, checked against R34"',
     '"prompt 08 r34: the captures of the group records of interest, checked against R34"', 1),
    ('                           "cc_07d": (c or {}).get("cc_07d")})  # prompt 07d r33\n',
     '                           "cc_07d": (c or {}).get("cc_07d"),  # prompt 07d r33\n'
     '                           "knot_08": (c or {}).get("knot_08")})  # prompt 08 r34\n', 1),
    ('    print(f"Clenshaw-Curtis counts over the replayed calls: {dict(sorted(cc.items()))}")  # prompt 07d r33\n',
     '    print(f"Clenshaw-Curtis counts over the replayed calls: {dict(sorted(cc.items()))}")  # prompt 07d r33\n' + KNOT_AGG, 1),
    ("refusals {c['refusals_07b']}; chase {c['chase_07c']}; cc {c['cc_07d']}\")  # prompt 07d r33\n",
     "refusals {c['refusals_07b']}; chase {c['chase_07c']}; cc {c['cc_07d']}; knots {c['knot_08']}\")  # prompt 08 r34\n", 1),
    ('    out_json.write_text(json.dumps({"header": lines, "checks": checks, "skipped_calls": skipped_calls}, indent=1))\n',
     '    out_json.write_text(json.dumps({"header": lines, "checks": checks, "skipped_calls": skipped_calls,\n'
     '                                    "rows_knot_08": rows_knot_08, "calls_no_knots_08": calls_no_knots,\n'
     '                                    "calls_reversed_with_knots_08": calls_reversed}, indent=1))  # prompt 08 r34\n', 1),
    ('                           cc_07d=c.get("cc_07d"), replay_cc_07d=rc[0].get("cc_07d"),  # prompt 07d r33\n',
     '                           cc_07d=c.get("cc_07d"), replay_cc_07d=rc[0].get("cc_07d"),  # prompt 07d r33\n'
     '                           knot_08=c.get("knot_08"), replay_knot_08=rc[0].get("knot_08"),  # prompt 08 r34\n', 1),
    ('                      and c.get("cc_07d") == rc[0].get("cc_07d"))  # prompt 07d r33\n',
     '                      and c.get("cc_07d") == rc[0].get("cc_07d")  # prompt 07d r33\n'
     '                      and c.get("knot_08") == rc[0].get("knot_08"))  # prompt 08 r34\n', 1),
]
for a, b, cnt in reps:
    assert body.count(a) == cnt, (a[:120], body.count(a))
    body = body.replace(a, b)
newdoc = '''"""[prompt 08 section 5 rehearsal agent, R34: 07d's rehearsal replay07d_r33.py (62484f62), changed where marked
"prompt 08 r34" (and, throughout, the store tags shifted: R32 -> R33, R33 -> R34, r32 -> r33, r33 -> r34, in names, keys
and labels; by scripts/gen/make_replay08_r34.py): one tree h (2fe8c438, code 51ed6f69) reading R34 (R33 read for the
record); EVERY R34 row replayed, with every Levin record kept and checked bit for bit, as 07d's; the records of interest
as 07c's rule (out/qsi_records_r33_r34.csv: a Levin record whose |value_34 - value_33| exceeds abserr_33 + abserr_34,
exactly, or whose converged changed); the check also reports each call's knot counts (worker.py's knot_08: prompt 08
section 1.4's num_knot_checks, num_knot_values, num_knot_solves and knots_supplied, with the knots list's length and
whether the span is reversed) beside 07d's cc_07d, sums them over the replayed calls, and writes, per row, their sums over
every call of its unit (rows_knot_08), with the calls given no knots and the calls given knots over a reversed span; the
blockcheck compares each capture's blob with R33's (state/inputs/ of 07d's rehearsal); refcapspec and refcapcheck capture
the group calls of the records of interest and check each capture against R34 (and its chase, cc and knot counts against
the replay's).]

'''
open(D + "replay08_r34.py", "w").write(newdoc + doc.replace('"""', '', 1) + body)
print("written")
