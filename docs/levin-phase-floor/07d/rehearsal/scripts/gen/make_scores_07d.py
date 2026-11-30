"""Generate the 07d rehearsal's s1_score_r33.py, s2_score_r33.py and block_score_r33.py from 07c's rehearsal's
s1_score_r32.py (8609e7fb), s2_score_r32.py (4a655c7b) and block_score_r32.py (6debd7ad), and block_reference_r30.py
from 07c's copy (efac125e): after each docstring the store tags shifted (R31 -> R32, R32 -> R33 in names, keys and labels,
by (?<=[A-Za-z_])(31|32)(?![0-9])), outside the protected strings "prompt 07c r32", "prompt 07b r31", "prompt 07a r30",
"refusals_07b", "chase_07c", "replay07c_r32", "value_30", "ref_30", "block_reference_r30"; then asserted replacements,
each marked "prompt 07d r33": the paths, the replay module, R32's own score files (07c's rehearsal) as the parent's
context, R33's block-row serials, and each call's cc_07d. A new bracketed line opens each docstring. block_reference_r30.py
gets one change only (no shift): its --reference branch reads LQ.CC_GATE_PHASE_VARIATION where the module has it.
Run once: python -I -B make_scores_07d.py"""
import hashlib
import re

V = "/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07c/rehearsal/scripts/"
D = "/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07d/rehearsal/scripts/"
PROT = ["prompt 07c r32", "prompt 07b r31", "prompt 07a r30", "refusals_07b", "chase_07c", "replay07c_r32", "value_30",
        "ref_30", "block_reference_r30"]


def shift(body):
    for i, p in enumerate(PROT):
        body = body.replace(p, f"@@P{i}@@")
    body, n = re.subn(r'(?<=[A-Za-z_])(31|32)(?![0-9])', lambda m: {"31": "32", "32": "33"}[m.group(1)], body)
    for i, p in enumerate(PROT):
        body = body.replace(f"@@P{i}@@", p)
    return body, n


def make(src, sha, dst, newline, reps, do_shift=True):
    raw = open(V + src, "rb").read()
    assert hashlib.sha256(raw).hexdigest().startswith(sha), src
    s = raw.decode()
    end = s.index('"""', 3) + 3
    doc, body = s[:end], s[end:]
    n = 0
    if do_shift:
        body, n = shift(body)
    for a, b, cnt in reps:
        assert body.count(a) == cnt, (src, a[:100], body.count(a))
        body = body.replace(a, b)
    open(D + dst, "w").write('"""' + newline + "\n\n" + doc[3:] + body)
    print(dst, "tag shifts", n)
    for i, l in enumerate(body.split("\n")):
        if re.search(r"(?<=[A-Za-z_])3[23](?![0-9])", l):
            print(f"  {i}: {l.strip()[:150]}")


Z07C = '"/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07c/rehearsal"'
Z07D = '"/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07d/rehearsal"'
make("s1_score_r32.py", "8609e7fb", "s1_score_r33.py",
     "[prompt 07d section 5 item 5, rehearsal agent, R33: 07c's rehearsal s1_score_r32.py (8609e7fb), changed where marked "
     "\"prompt 07d r33\" (and the store tags shifted R31 -> R32, R32 -> R33 by scripts/gen/make_scores_07d.py): R33's store, the "
     "replay at h (replay07d_r33.py), 06g's scores.json read from the 07d worktree's docs; the keys v32/abserr32/... renamed "
     "v33/abserr33/... (they hold R33's numbers); each call's Clenshaw-Curtis counts recorded; each row compared with R32's "
     "s1_scores.json (07c's rehearsal, keys v32/abserr32/regions32/ratio_v32).]",
     [(f'R = Path({Z07C})  # prompt 07c r32\n', f'R = Path({Z07D})  # prompt 07d r33\n', 1),
      ('R32_S1 = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07b/rehearsal/out/s1_scores.json")  # prompt 07c r32: R32\'s, read only\n',
       'R32_S1 = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07c/rehearsal/out/s1_scores.json")  # prompt 07d r33: R32\'s, read only\n', 1),
      ('import replay07c_r32 as RP  # noqa: E402  prompt 07c r32\n', 'import replay07d_r33 as RP  # noqa: E402  prompt 07d r33\n', 1),
      ('SCORES = Path("/Users/ds283/Documents/Code/SecondaryGWKit-lpf07c-cc3368c/docs/', 'SCORES = Path("/Users/ds283/Documents/Code/SecondaryGWKit-lpf07d-80804e7/docs/', 1),
      ('glob("levin-phase-floor-07c-r33*.sqlite")):  # prompt 07c r32\n', 'glob("levin-phase-floor-07d-r33*.sqlite")):  # prompt 07d r33\n', 1),
      ('for k_ in ("v32", "abserr32", "regions32", "ratio_v32")},  # prompt 07c r32: R32\'s keys in 07b\'s s1_scores.json\n',
       'for k_ in ("v32", "abserr32", "regions32", "ratio_v32")},  # prompt 07d r33: R32\'s keys in 07c\'s s1_scores.json\n', 1),
      ('               "chase_07c": c.get("chase_07c"),  # prompt 07c r32\n',
       '               "chase_07c": c.get("chase_07c"),  # prompt 07c r32\n               "cc_07d": c.get("cc_07d"),  # prompt 07d r33\n', 1),
      ("chase {row['chase_07c']}; ", "chase {row['chase_07c']}; cc {row['cc_07d']}; ", 1),
      ])
make("s2_score_r32.py", "4a655c7b", "s2_score_r33.py",
     "[prompt 07d section 5 item 5, rehearsal agent, R33: 07c's rehearsal s2_score_r32.py (4a655c7b), changed where marked "
     "\"prompt 07d r33\" (and the store tags shifted R31 -> R32, R32 -> R33 by scripts/gen/make_scores_07d.py): the replay at h "
     "(replay07d_r33.py) and R33's records; R33's call compared with R28's (stop 1) and R32's (07c's rehearsal s2_scores.json, "
     "key R32); each call's Clenshaw-Curtis counts recorded; outputs under the 07d rehearsal.]",
     [(f'Z = Path({Z07C})  # prompt 07c r32\n', f'Z = Path({Z07D})  # prompt 07d r33\n', 1),
      ('Z32 = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07b/rehearsal")  # prompt 07c r32: R32\'s s2_scores.json, for R32\'s call\n',
       'Z32 = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07c/rehearsal")  # prompt 07d r33: R32\'s s2_scores.json, for R32\'s call\n', 1),
      ('import replay07c_r32 as RP  # noqa: E402  prompt 07c r32\n', 'import replay07d_r33 as RP  # noqa: E402  prompt 07d r33\n', 1),
      ('"chase_07c": call.get("chase_07c")}  # prompt 07c r32\n',
       '"chase_07c": call.get("chase_07c"), "cc_07d": call.get("cc_07d")}  # prompt 07d r33\n', 1),
      ("f\"refusals {row['refusals_07b']}; chase {row['chase_07c']}\")  # prompt 07c r32\n",
       "f\"refusals {row['refusals_07b']}; chase {row['chase_07c']}; cc {row['cc_07d']}\")  # prompt 07d r33\n", 1),
      ])
make("block_score_r32.py", "6debd7ad", "block_score_r33.py",
     "[prompt 07d section 5 item 5 (S4), rehearsal agent, R33: 07c's rehearsal block_score_r32.py (6debd7ad), changed where "
     "marked \"prompt 07d r33\" (and the store tags shifted R31 -> R32, R32 -> R33 by scripts/gen/make_scores_07d.py): R33's "
     "block replays and blocks.json; R33's shard-serials; R32's block_scores.json (07c's rehearsal, read only, key R32) as "
     "context with R33_equals_R32. The integrand is still compared with R29's capture, on which the references were taken.]",
     [(f'Z = Path({Z07C})  # prompt 07c r32\n', f'Z = Path({Z07D})  # prompt 07d r33\n', 1),
      ('Z32 = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07b/rehearsal")  # prompt 07c r32: R32\'s scores, read only\n',
       'Z32 = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07c/rehearsal")  # prompt 07d r33: R32\'s scores, read only\n', 1),
      ('BLOCKS = [("J4", "0-10172", "0-157"), ("Y4", "0-10172", "0-157"), ("J4", "1-20068", "1-10283"), ("Y4", "1-20068", "1-10283")]  # prompt 07c r32: R33\'s serials\n',
       'BLOCKS = [("J4", "0-259", "0-157"), ("Y4", "0-259", "0-157"), ("J4", "1-20026", "1-10283"), ("Y4", "1-20026", "1-10283")]  # prompt 07d r33: R33\'s serials\n', 1),
      ])
make("block_reference_r30.py", "efac125e", "block_reference_r30.py",
     "[prompt 07d section 5 item 5 (S4), rehearsal agent, R33: 07c's copy (efac125e), changed where marked \"prompt 07d r33\": "
     "the --reference branch's record of the gate threshold reads LQ.CC_GATE_PHASE_VARIATION where the module has it (SIX_PI "
     "where it does not); 2e6fee05 removed SIX_PI. Run without --reference here, so the branch is not reached. Name kept.]",
     [('"SIX_PI": repr(LQ.SIX_PI),',
       '"SIX_PI": repr(LQ.CC_GATE_PHASE_VARIATION if hasattr(LQ, "CC_GATE_PHASE_VARIATION") else LQ.SIX_PI),  # prompt 07d r33: the gate threshold at 2e6fee05 (key name kept)\n                                     ', 1)],
     do_shift=False)
print("done")
