"""Generate scripts/capture/replay07d_r33.py from 07c's rehearsal replay07c_r32.py (a4addf1e): the store tags shifted
(R31 -> R32, R32 -> R33 in every name, key and label, outside the protected strings "prompt 07c r32", "prompt 07b r31",
"prompt 07a r30", "route_07a", "changed_vs_r28", "refusals_07b", "interest_07b", "replay07b_r31", "chase_07c",
"replay07c_r32"), then asserted replacements, each marked "prompt 07d r33" in the output: the paths (this rehearsal,
R33's store, R32 as the parent store and R32's block captures, the 07d worktree); every row of R33 replayed and every
Levin record of every row kept and checked (07c replayed the located rows, P1, the w rows, the block rows and the rows of
records of interest); an analytic block matched by more than one call of its name (every compared field equal) counted
as reproduced and reported; and each call's cc_07d (worker.py) carried into the checks and the refcap check, and summed
over the replayed calls. levin-phase-floor 07d, rehearsal agent. Run once: python -I -B make_replay07d_r33.py"""
import hashlib
import re

D = "/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07d/rehearsal/scripts/capture/"
raw = open(D + "replay07c_r32.py", "rb").read()
assert hashlib.sha256(raw).hexdigest().startswith("a4addf1e")
s = raw.decode()
doc_end = s.index('"""', 3) + 3
doc, body = s[:doc_end], s[doc_end:]
prot = ["prompt 07c r32", "prompt 07b r31", "prompt 07a r30", "route_07a", "changed_vs_r28", "refusals_07b", "interest_07b",
        "replay07b_r31", "chase_07c", "replay07c_r32"]
for i, p in enumerate(prot):
    body = body.replace(p, f"@@P{i}@@")
n = [0]


def f(m):
    n[0] += 1
    return {"31": "32", "32": "33"}[m.group(1)]


body = re.sub(r'(?<=[A-Za-z_])(31|32)(?![0-9])', f, body)
print("tag shifts", n[0])
for i, p in enumerate(prot):
    body = body.replace(f"@@P{i}@@", p)
SEL_OLD = 'if not (e["touched"] or e["p1"] or e["wid"]):\n'
SEL_NEW = 'if not (e["touched"] or e["p1"] or e["wid"] or e.get("replay_07d")):  # prompt 07d r33: every row\n'
CC_AGG = '''    # prompt 07d r33: the four Clenshaw-Curtis counts (prompt 07d section 1.4) over every replayed call, by kind
    cc = Counter()
    for e in rows:
        if not (e["touched"] or e["p1"] or e["wid"] or e.get("replay_07d")):
            continue
        u, _, _ = units[f"h-1e-7-{e['R33']['shard']}-{e['R33']['serial']}"]
        for kind_, cl in (("group", u.get("calls") or []), ("other", u.get("other_calls") or [])):
            for c in cl:
                cs = c.get("cc_07d") or {}
                cc[(kind_, "calls")] += 1
                if cs.get("num_cc_solves") is None:
                    cc[(kind_, "<no count>")] += 1
                    continue
                for k_ in ("num_cc_solves", "num_cc_gate_route_changes", "num_cc_noise_set", "num_cc_resampled"):
                    cc[(kind_, k_)] += cs[k_]
                cc[(kind_, "calls with a CC solve")] += cs["num_cc_solves"] > 0
                cc[(kind_, "calls with a gate route change")] += cs["num_cc_gate_route_changes"] > 0
                cc[(kind_, "calls with the noise term set")] += cs["num_cc_noise_set"] > 0
                cc[(kind_, "calls resampled")] += cs["num_cc_resampled"] > 0
    print(f"Clenshaw-Curtis counts over the replayed calls: {dict(sorted(cc.items()))}")  # prompt 07d r33
    amb = [c for c in checks if c["n_candidates"] > 1]
    print(f"records matched by more than one call of their name (analytic blocks only are accepted so): {len(amb)}; "
          f"of them group records: {sum(1 for c in amb if not c['path'].startswith('analytic.'))}")  # prompt 07d r33
'''
reps = [
    ('REH = MAIN / "var" / "levin-phase-floor-07c" / "rehearsal"  # prompt 07c r32\n',
     'REH = MAIN / "var" / "levin-phase-floor-07d" / "rehearsal"  # prompt 07d r33\n', 1),
    ('STORES = {"h": MAIN / "var" / "datastores" / "levin-phase-floor-07c-r33.sqlite"}  # prompt 07c r32\n',
     'STORES = {"h": MAIN / "var" / "datastores" / "levin-phase-floor-07d-r33.sqlite"}  # prompt 07d r33\n', 1),
    ('TAG = {"h": "R33"}  # prompt 07c r32\n', 'TAG = {"h": "R33"}  # prompt 07d r33\n', 1),
    ('R32_STORE = MAIN / "var" / "datastores" / "levin-phase-floor-07b-r32.sqlite"  # prompt 07c r32: R32, the parent rehearsal, read for the record\n',
     'R32_STORE = MAIN / "var" / "datastores" / "levin-phase-floor-07c-r32.sqlite"  # prompt 07d r33: R32, the parent rehearsal, read for the record\n', 1),
    ('R32_REH = MAIN / "var" / "levin-phase-floor-07b" / "rehearsal"  # prompt 07c r32: R32\'s block captures (read only)\n',
     'R32_REH = MAIN / "var" / "levin-phase-floor-07c" / "rehearsal"  # prompt 07d r33: R32\'s block captures (read only)\n', 1),
    ('W = Path("/Users/ds283/Documents/Code/SecondaryGWKit-lpf07c-cc3368c")  # prompt 07c r32\n',
     'W = Path("/Users/ds283/Documents/Code/SecondaryGWKit-lpf07d-80804e7")  # prompt 07d r33\n', 1),
    ('sorted(STORES["h"].parent.glob("levin-phase-floor-07c-r33*.sqlite")) + sorted(R32_STORE.parent.glob("levin-phase-floor-07b-r32*.sqlite"))  # prompt 07c r32\n',
     'sorted(STORES["h"].parent.glob("levin-phase-floor-07d-r33*.sqlite")) + sorted(R32_STORE.parent.glob("levin-phase-floor-07c-r32*.sqlite"))  # prompt 07d r33\n', 1),
    ('"prompt 07c r32: the rows to replay, the four-block rows and the records of interest"',
     '"prompt 07d r33: the rows to replay (every row), the four-block rows and the records of interest"', 1),
    ('f"prompt 07c r32: run {spec[\'name\']}"', 'f"prompt 07d r33: run {spec[\'name\']}"', 1),
    ('"prompt 07c r32: the replay checked against R33, record by record"',
     '"prompt 07d r33: the replay checked against R33, record by record"', 1),
    ('"prompt 07c r32: the four blocks at h, checked against R33, and each capture against R32\'s"',
     '"prompt 07d r33: the four blocks at h, checked against R33, and each capture against R32\'s"', 1),
    ('"prompt 07c r32: the captures of the group records of interest, checked against R33"',
     '"prompt 07d r33: the captures of the group records of interest, checked against R33"', 1),
    ('    for key in sorted(touched | set(p1_keys) | set(w.values()) | set(blk_keys) | chg_keys):\n',
     '    for key in sorted(data["h"]):  # prompt 07d r33: every row of R33 (07c: touched | P1 | w | block rows | interest)\n', 1),
    ('"wid": [wid for wid, k in w.items() if k == key] or None, "block_row": key in blk_keys}',
     '"wid": [wid for wid, k in w.items() if k == key] or None, "block_row": key in blk_keys,\n'
     '             "replay_07d": True}  # prompt 07d r33: every row is replayed', 1),
    ('            if not keep:\n                continue\n',
     '            keep = True  # prompt 07d r33: every Levin record of every row is kept and checked\n'
     '            if not keep:\n                continue\n', 1),
    ('es = [e for e in rows if e["touched"] or e["p1"] or e["wid"]]\n',
     'es = [e for e in rows if e["touched"] or e["p1"] or e["wid"] or e.get("replay_07d")]  # prompt 07d r33: every row\n', 1),
    (SEL_OLD, SEL_NEW, 4),
    ('            if not (r["nonzero"] or r["kind"] == "group" or r.get("changed_vs_r28")):\n',
     '            if not (r["nonzero"] or r["kind"] == "group" or r.get("changed_vs_r28") or e.get("replay_07d")):  # prompt 07d r33: every record\n', 1),
    ('            c = cands[0] if len(cands) == 1 else None\n',
     '            c = cands[0] if (len(cands) == 1 or (len(cands) > 1 and r["kind"] == "analytic")) else None  # prompt 07d r33: an analytic\n'
     '            # block matched by several calls of its name (each equal to the record in every compared field) is reproduced; counted below\n', 1),
    ('                           "chase_07c": (c or {}).get("chase_07c")})  # prompt 07c r32\n',
     '                           "chase_07c": (c or {}).get("chase_07c"),  # prompt 07c r32\n'
     '                           "cc_07d": (c or {}).get("cc_07d")})  # prompt 07d r33\n', 1),
    ('    print(f"chase stops over the replayed calls: {dict(sorted(ch.items()))}")  # prompt 07c r32\n',
     '    print(f"chase stops over the replayed calls: {dict(sorted(ch.items()))}")  # prompt 07c r32\n' + CC_AGG, 1),
    ("refusals {c['refusals_07b']}; chase {c['chase_07c']}\")  # prompt 07c r32\n",
     "refusals {c['refusals_07b']}; chase {c['chase_07c']}; cc {c['cc_07d']}\")  # prompt 07d r33\n", 1),
    ('                           chase_07c=c.get("chase_07c"), replay_chase_07c=rc[0].get("chase_07c"),  # prompt 07c r32\n',
     '                           chase_07c=c.get("chase_07c"), replay_chase_07c=rc[0].get("chase_07c"),  # prompt 07c r32\n'
     '                           cc_07d=c.get("cc_07d"), replay_cc_07d=rc[0].get("cc_07d"),  # prompt 07d r33\n', 1),
    ('                      and c.get("chase_07c") == rc[0].get("chase_07c"))  # prompt 07c r32\n',
     '                      and c.get("chase_07c") == rc[0].get("chase_07c")  # prompt 07c r32\n'
     '                      and c.get("cc_07d") == rc[0].get("cc_07d"))  # prompt 07d r33\n', 1),
]
for a, b, cnt in reps:
    assert body.count(a) == cnt, (a[:120], body.count(a))
    body = body.replace(a, b)
newdoc = '''"""[prompt 07d section 5 rehearsal agent, R33: 07c's rehearsal replay07c_r32.py (a4addf1e), changed where marked
"prompt 07d r33" (and, throughout, the store tags shifted: R31 -> R32, R32 -> R33, r31 -> r32, r32 -> r33, in names, keys
and labels; by scripts/gen/make_replay07d_r33.py): one tree h (80804e75, code 2e6fee05) reading R33 (R32 read for the
record); the rows: EVERY R33 row, with every Levin record kept and checked bit for bit (an analytic block matched by more
than one call of its name, each equal to the record in every compared field, counted as reproduced and reported); the
records of interest as 07c's rule (out/qsi_records_r32_r33.csv: a Levin record whose |value_33 - value_32| exceeds
abserr_32 + abserr_33, exactly, or whose converged changed); the check also reports each call's Clenshaw-Curtis counts
(worker.py's cc_07d) and sums them over the replayed calls; the blockcheck compares each capture's blob with R32's
(state/inputs/ of 07c's rehearsal); refcapspec and refcapcheck capture the group calls of the records of interest and
check each capture against R33 (and its chase and cc counts against the replay's).]

'''
open(D + "replay07d_r33.py", "w").write(newdoc + doc.replace('"""', '', 1) + body)
print("written")
