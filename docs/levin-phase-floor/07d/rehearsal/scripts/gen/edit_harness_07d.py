"""Edit the copied capture harness (07c's rehearsal on-disk copy, state/capture_harness_r32_sha256.txt) for R33, each edit
an asserted single replacement marked "prompt 07d r33": prov.py -- one tree h, the worktree at 80804e75 (code 2e6fee05),
reading R33 through state/stores/r33; worker.py -- each summarised call gains ``cc_07d``, the result dict's
num_cc_solves, num_cc_gate_route_changes, num_cc_noise_set and num_cc_resampled (prompt 07d section 1.4), beside 07c's
chase_07c; and route_07a's gate threshold reads LQ.CC_GATE_PHASE_VARIATION where the module has it (SIX_PI where it does
not; 2e6fee05 removed the name SIX_PI). levin-phase-floor 07d, rehearsal agent. Run once: python -I -B edit_harness_07d.py"""
import hashlib

D = "/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07d/rehearsal/scripts/capture/"
EXP = {"prov.py": "6b65f1a7", "worker.py": "a5fdb18a"}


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
    ('"""[prompt 07c section 5 rehearsal agent, R32:',
     '"""[prompt 07d section 5 rehearsal agent, R33: 07c\'s rehearsal copy (6b65f1a7), changed where marked "prompt 07d r33": one tree, h (80804e75, code 2e6fee05), reading R33; the parents assertion unchanged (the same depth).]\n\n[prompt 07c section 5 rehearsal agent, R32:'),
    ('STORE_DIR_BY_TREE = {"h": MAIN / "var" / "levin-phase-floor-07c" / "rehearsal" / "state" / "stores" / "r32"}  # prompt 07c r32\n',
     'STORE_DIR_BY_TREE = {"h": MAIN / "var" / "levin-phase-floor-07c" / "rehearsal" / "state" / "stores" / "r32"}  # prompt 07c r32\n'
     '# prompt 07d r33: R32\'s tree and store are kept above, by name, for the record; one tree, h, the worktree at Part C\'s\n'
     '# dispatch SHA 80804e75 (code 2e6fee05, R33\'s tree), reading R33 through a directory of symbolic links in\n'
     '# var/levin-phase-floor-07d/rehearsal/state/stores/r33 (as R32\'s), opened read-only\n'
     'H07C_TREE, H07C_SHA = H_TREE, H_SHA  # prompt 07d r33: not used\n'
     'H_TREE = Path("/Users/ds283/Documents/Code/SecondaryGWKit-lpf07d-80804e7")  # prompt 07d r33\n'
     'H_SHA = "80804e750add041405155ffda31b1d5bb7fa4346"  # prompt 07d r33 (code 2e6fee05)\n'
     'TREES = {"h": (H_TREE, H_SHA)}  # prompt 07d r33\n'
     'STORE_DIR_BY_TREE = {"h": MAIN / "var" / "levin-phase-floor-07d" / "rehearsal" / "state" / "stores" / "r33"}  # prompt 07d r33\n'),
])
edit("worker.py", [
    ('"""[prompt 07c section 5 rehearsal agent, R32:',
     '"""[prompt 07d section 5 rehearsal agent, R33: 07c\'s rehearsal copy (a5fdb18a), changed where marked "prompt 07d r33": each summarised call (group and other) gains ``cc_07d``, the result dict\'s num_cc_solves, num_cc_gate_route_changes, num_cc_noise_set and num_cc_resampled (prompt 07d section 1.4), read after the timed section, beside chase_07c; and route_07a\'s gate threshold is LQ.CC_GATE_PHASE_VARIATION where the module has it (SIX_PI where it does not). Nothing else changes.]\n\n[prompt 07c section 5 rehearsal agent, R32:'),
    ('                        for k_ in ("num_chase_stops", "num_chase_stopped_leaves", "num_chase_noise_bisections")}\n    return out\n',
     '                        for k_ in ("num_chase_stops", "num_chase_stopped_leaves", "num_chase_noise_bisections")}\n'
     '    # prompt 07d r33: the four Clenshaw-Curtis counts (prompt 07d section 1.4), from the call\'s own result dict (None where absent)\n'
     '    out["cc_07d"] = {k_: (int(res_[k_]) if k_ in res_ else None)\n'
     '                     for k_ in ("num_cc_solves", "num_cc_gate_route_changes", "num_cc_noise_set", "num_cc_resampled")}\n'
     '    return out\n'),
    ('    six = float(LQ_.SIX_PI)\n',
     '    six = float(LQ_.CC_GATE_PHASE_VARIATION if hasattr(LQ_, "CC_GATE_PHASE_VARIATION") else LQ_.SIX_PI)  # prompt 07d r33: the gate at 2e6fee05 (10 pi); SIX_PI where the module has no CC_GATE_PHASE_VARIATION\n'),
])
print("edited")
