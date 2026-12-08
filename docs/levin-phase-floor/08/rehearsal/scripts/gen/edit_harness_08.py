"""Edit the copied capture harness (07d's rehearsal on-disk copy, state/capture_harness_r33_sha256.txt) for R34, each edit
an asserted single replacement marked "prompt 08 r34": prov.py -- one tree h, the worktree at 2fe8c438 (code 51ed6f69),
reading R34 through state/stores/r34; worker.py -- each summarised call gains ``knot_08``: the result dict's
num_knot_checks, num_knot_values, num_knot_solves and knots_supplied (prompt 08 section 1.4; None where absent), the
length of the knots list the call was given (None if none was passed), and whether the call's span is reversed
(x_span[0] > x_span[1]), beside 07d's cc_07d. Nothing else changes. levin-phase-floor 08, rehearsal agent.
Run once: python -I -B edit_harness_08.py"""
import hashlib

D = "/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/rehearsal/scripts/capture/"
EXP = {"prov.py": "2ad0f6e7", "worker.py": "856ff14d"}


def edit(name, reps):
    p = D + name
    raw = open(p, "rb").read()
    assert hashlib.sha256(raw).hexdigest().startswith(EXP[name]), name
    s = raw.decode()
    for a, b in reps:
        assert s.count(a) == 1, (name, a[:80], s.count(a))
        s = s.replace(a, b)
    open(p, "w").write(s)


edit("prov.py", [
    ('"""[prompt 07d section 5 rehearsal agent, R33:',
     '"""[prompt 08 section 5 rehearsal agent, R34: 07d\'s rehearsal copy (2ad0f6e7), changed where marked "prompt 08 r34": one tree, h (2fe8c438, code 51ed6f69), reading R34; the parents assertion unchanged (the same depth).]\n\n[prompt 07d section 5 rehearsal agent, R33:'),
    ('STORE_DIR_BY_TREE = {"h": MAIN / "var" / "levin-phase-floor-07d" / "rehearsal" / "state" / "stores" / "r33"}  # prompt 07d r33\n',
     'STORE_DIR_BY_TREE = {"h": MAIN / "var" / "levin-phase-floor-07d" / "rehearsal" / "state" / "stores" / "r33"}  # prompt 07d r33\n'
     '# prompt 08 r34: R33\'s tree and store are kept above, by name, for the record; one tree, h, the worktree at Part C\'s\n'
     '# dispatch SHA 2fe8c438 (code 51ed6f69, R34\'s tree), reading R34 through a directory of symbolic links in\n'
     '# var/levin-phase-floor-08/rehearsal/state/stores/r34 (as R33\'s), opened read-only\n'
     'H07D_TREE, H07D_SHA = H_TREE, H_SHA  # prompt 08 r34: not used\n'
     'H_TREE = Path("/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43")  # prompt 08 r34\n'
     'H_SHA = "2fe8c438e754b73642c482762c6b0c369f0c2a59"  # prompt 08 r34 (code 51ed6f69)\n'
     'TREES = {"h": (H_TREE, H_SHA)}  # prompt 08 r34\n'
     'STORE_DIR_BY_TREE = {"h": MAIN / "var" / "levin-phase-floor-08" / "rehearsal" / "state" / "stores" / "r34"}  # prompt 08 r34\n'),
])
edit("worker.py", [
    ('"""[prompt 07d section 5 rehearsal agent, R33:',
     '"""[prompt 08 section 5 rehearsal agent, R34: 07d\'s rehearsal copy (856ff14d), changed where marked "prompt 08 r34": each summarised call (group and other) gains ``knot_08``, the result dict\'s num_knot_checks, num_knot_values, num_knot_solves and knots_supplied (prompt 08 section 1.4; None where absent), the length of the knots list passed (None if none), and whether the span is reversed, read after the timed section, beside cc_07d. Nothing else changes.]\n\n[prompt 07d section 5 rehearsal agent, R33:'),
    ('                     for k_ in ("num_cc_solves", "num_cc_gate_route_changes", "num_cc_noise_set", "num_cc_resampled")}\n    return out\n',
     '                     for k_ in ("num_cc_solves", "num_cc_gate_route_changes", "num_cc_noise_set", "num_cc_resampled")}\n'
     '    # prompt 08 r34: the knot counts (prompt 08 section 1.4), from the call\'s own result dict (None where absent); the\n'
     '    # number of knots the call was given (None if no knots argument was passed) and whether its span is reversed\n'
     '    out["knot_08"] = {k_: (int(res_[k_]) if k_ in res_ else None)\n'
     '                      for k_ in ("num_knot_checks", "num_knot_values", "num_knot_solves")}\n'
     '    out["knot_08"]["knots_supplied"] = bool(res_["knots_supplied"]) if "knots_supplied" in res_ else None\n'
     '    kn_ = (call.get("kw") or {}).get("knots")\n'
     '    out["knot_08"]["knots_len"] = None if kn_ is None else len(kn_)\n'
     '    out["knot_08"]["span_reversed"] = bool(float(call["x_span"][0]) > float(call["x_span"][1]))\n'
     '    return out\n'),
])
print("edited")
