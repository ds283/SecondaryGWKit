"""Generate the 08 rehearsal's s1_score_r34.py, s2_score_r34.py and block_score_r34.py from 07d's rehearsal's
s1_score_r33.py (d91c180b), s2_score_r33.py (d3686f96) and block_score_r33.py (cfb752b5): after each docstring the store
tags shifted (R32 -> R33, R33 -> R34 in names, keys and labels, by (?<=[A-Za-z_])(32|33)(?![0-9])), outside the protected
strings "prompt 07d r33", "prompt 07c r32", "prompt 07b r31", "prompt 07a r30", "refusals_07b", "chase_07c", "cc_07d",
"replay07d_r33", "replay07c_r32", "value_30", "ref_30", "block_reference_r30"; then asserted replacements, each marked
"prompt 08 r34": the paths, the replay module, R33's own score files (07d's rehearsal) as the parent's context, R34's
block-row serials, each call's knot_08 recorded, and (block_score) the comparison of the call's keyword arguments with
R29's capture made without the new argument ``knots`` (08's QuadSourceIntegral passes it; R29's code had no such
argument), whose length is recorded. A new bracketed line opens each docstring. block_reference_r30.py is 07d's copy,
unchanged. Run once: python -I -B make_scores_08.py"""
import hashlib
import re

V = "/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07d/rehearsal/scripts/"
D = "/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/rehearsal/scripts/"
PROT = ["prompt 07d r33", "prompt 07c r32", "prompt 07b r31", "prompt 07a r30", "refusals_07b", "chase_07c", "cc_07d",
        "replay07d_r33", "replay07c_r32", "value_30", "ref_30", "block_reference_r30"]


def shift(body):
    for i, p in enumerate(PROT):
        body = body.replace(p, f"@@P{i}@@")
    body, n = re.subn(r'(?<=[A-Za-z_])(32|33)(?![0-9])', lambda m: {"32": "33", "33": "34"}[m.group(1)], body)
    for i, p in enumerate(PROT):
        body = body.replace(f"@@P{i}@@", p)
    return body, n


def make(src, sha, dst, newline, reps):
    raw = open(V + src, "rb").read()
    assert hashlib.sha256(raw).hexdigest().startswith(sha), src
    s = raw.decode()
    end = s.index('"""', 3) + 3
    doc, body = s[:end], s[end:]
    body, n = shift(body)
    for a, b, cnt in reps:
        assert body.count(a) == cnt, (src, a[:100], body.count(a))
        body = body.replace(a, b)
    open(D + dst, "w").write('"""' + newline + "\n\n" + doc[3:] + body)
    print(dst, "tag shifts", n)
    for i, l in enumerate(body.split("\n")):
        if re.search(r"(?<=[A-Za-z_])3[34](?![0-9])", l):
            print(f"  {i}: {l.strip()[:150]}")


Z07C = '"/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07c/rehearsal"'
Z07D = '"/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07d/rehearsal"'
Z08 = '"/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/rehearsal"'
make("s1_score_r33.py", "d91c180b", "s1_score_r34.py",
     "[prompt 08 section 5 (S1), rehearsal agent, R34: 07d's rehearsal s1_score_r33.py (d91c180b), changed where marked "
     "\"prompt 08 r34\" (and the store tags shifted R32 -> R33, R33 -> R34 by scripts/gen/make_scores_08.py): R34's store, the "
     "replay at h (replay08_r34.py), 06g's scores.json read from the 08 worktree's docs; the keys v33/abserr33/... renamed "
     "v34/abserr34/... (they hold R34's numbers); each call's knot counts recorded; each row compared with R33's "
     "s1_scores.json (07d's rehearsal, keys v33/abserr33/regions33/ratio_v33).]",
     [(f'R = Path({Z07D})  # prompt 07d r33\n', f'R = Path({Z08})  # prompt 08 r34\n', 1),
      ('R33_S1 = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07c/rehearsal/out/s1_scores.json")  # prompt 07d r33: R33\'s, read only\n',
       'R33_S1 = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07d/rehearsal/out/s1_scores.json")  # prompt 08 r34: R33\'s, read only\n', 1),
      ('import replay07d_r33 as RP  # noqa: E402  prompt 07d r33\n', 'import replay08_r34 as RP  # noqa: E402  prompt 08 r34\n', 1),
      ('SCORES = Path("/Users/ds283/Documents/Code/SecondaryGWKit-lpf07d-80804e7/docs/', 'SCORES = Path("/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43/docs/', 1),
      ('glob("levin-phase-floor-07d-r34*.sqlite")):  # prompt 07d r33\n', 'glob("levin-phase-floor-08-r34*.sqlite")):  # prompt 08 r34\n', 1),
      ('for k_ in ("v33", "abserr33", "regions33", "ratio_v33")},  # prompt 07d r33: R33\'s keys in 07c\'s s1_scores.json\n',
       'for k_ in ("v33", "abserr33", "regions33", "ratio_v33")},  # prompt 08 r34: R33\'s keys in 07d\'s s1_scores.json\n', 1),
      ('               "cc_07d": c.get("cc_07d"),  # prompt 07d r33\n',
       '               "cc_07d": c.get("cc_07d"),  # prompt 07d r33\n               "knot_08": c.get("knot_08"),  # prompt 08 r34\n', 1),
      ("cc {row['cc_07d']}; ", "cc {row['cc_07d']}; knots {row['knot_08']}; ", 1),
      ])
make("s2_score_r33.py", "d3686f96", "s2_score_r34.py",
     "[prompt 08 section 5 (S2), rehearsal agent, R34: 07d's rehearsal s2_score_r33.py (d3686f96), changed where marked "
     "\"prompt 08 r34\" (and the store tags shifted R32 -> R33, R33 -> R34 by scripts/gen/make_scores_08.py): the replay at h "
     "(replay08_r34.py) and R34's records; R34's call compared with R28's (stop 1) and R33's (07d's rehearsal s2_scores.json, "
     "key R33); each call's knot counts recorded; outputs under the 08 rehearsal.]",
     [(f'Z = Path({Z07D})  # prompt 07d r33\n', f'Z = Path({Z08})  # prompt 08 r34\n', 1),
      ('Z33 = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07c/rehearsal")  # prompt 07d r33: R33\'s s2_scores.json, for R33\'s call\n',
       'Z33 = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07d/rehearsal")  # prompt 08 r34: R33\'s s2_scores.json, for R33\'s call\n', 1),
      ('import replay07d_r33 as RP  # noqa: E402  prompt 07d r33\n', 'import replay08_r34 as RP  # noqa: E402  prompt 08 r34\n', 1),
      ('"cc_07d": call.get("cc_07d")}  # prompt 07d r33\n',
       '"cc_07d": call.get("cc_07d"), "knot_08": call.get("knot_08")}  # prompt 08 r34\n', 1),
      ("cc {row['cc_07d']}\")  # prompt 07d r33\n", "cc {row['cc_07d']}; knots {row['knot_08']}\")  # prompt 08 r34\n", 1),
      ])
make("block_score_r33.py", "cfb752b5", "block_score_r34.py",
     "[prompt 08 section 5 (S4), rehearsal agent, R34: 07d's rehearsal block_score_r33.py (cfb752b5), changed where "
     "marked \"prompt 08 r34\" (and the store tags shifted R32 -> R33, R33 -> R34 by scripts/gen/make_scores_08.py): R34's "
     "block replays and blocks.json; R34's shard-serials; R33's block_scores.json (07d's rehearsal, read only, key R33) as "
     "context with R34_equals_R33; the call's keyword arguments compared with R29's capture without ``knots`` (a new argument "
     "at 51ed6f69), whose length is recorded. The integrand is still compared with R29's capture, on which the references "
     "were taken.]",
     [(f'Z = Path({Z07D})  # prompt 07d r33\n', f'Z = Path({Z08})  # prompt 08 r34\n', 1),
      ('Z33 = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07c/rehearsal")  # prompt 07d r33: R33\'s scores, read only\n',
       'Z33 = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07d/rehearsal")  # prompt 08 r34: R33\'s scores, read only\n', 1),
      ('BLOCKS = [("J4", "0-259", "0-157"), ("Y4", "0-259", "0-157"), ("J4", "1-20026", "1-10283"), ("Y4", "1-20026", "1-10283")]  # prompt 07d r33: R34\'s serials\n',
       'BLOCKS = [("J4", "0-20285", "0-157"), ("Y4", "0-20285", "0-157"), ("J4", "1-288", "1-10283"), ("Y4", "1-288", "1-10283")]  # prompt 08 r34: R34\'s serials\n', 1),
      ('        same_kw = h["x_span"] == g["x_span"] and h["kw"] == g["kw"]\n',
       '        # prompt 08 r34: the keyword arguments compared without "knots" (new at 51ed6f69; R29\'s calls had none)\n'
       '        kw_h = {k_: v_ for k_, v_ in h["kw"].items() if k_ != "knots"}\n'
       '        same_kw = h["x_span"] == g["x_span"] and kw_h == g["kw"] and "knots" not in g["kw"]\n', 1),
      ('"x_span_kw_equal_to_R29": same_kw, ',
       '"x_span_kw_equal_to_R29": same_kw, "knots_len": None if h["kw"].get("knots") is None else len(h["kw"]["knots"]),  # prompt 08 r34\n               ', 1),
      ])
print("done")
