"""[prompt 08 section 5 (S4), rehearsal agent, R34: 07d's rehearsal block_score_r33.py (cfb752b5), changed where marked "prompt 08 r34" (and the store tags shifted R32 -> R33, R33 -> R34 by scripts/gen/make_scores_08.py): R34's block replays and blocks.json; R34's shard-serials; R33's block_scores.json (07d's rehearsal, read only, key R33) as context with R34_equals_R33; the call's keyword arguments compared with R29's capture without ``knots`` (a new argument at 51ed6f69), whose length is recorded. The integrand is still compared with R29's capture, on which the references were taken.]

[prompt 07d section 5 item 5 (S4), rehearsal agent, R33: 07c's rehearsal block_score_r32.py (6debd7ad), changed where marked "prompt 07d r33" (and the store tags shifted R31 -> R32, R32 -> R33 by scripts/gen/make_scores_07d.py): R33's block replays and blocks.json; R33's shard-serials; R32's block_scores.json (07c's rehearsal, read only, key R32) as context with R33_equals_R32. The integrand is still compared with R29's capture, on which the references were taken.]

[prompt 07c section 5 item 5 (S4), rehearsal agent, R32: 07b's rehearsal block_score_r31.py (fcb8b436), changed where marked "prompt 07c r32" (and the store tags shifted R30 -> R31, R31 -> R32 by scripts/gen/make_scores_07c.py): R32's block replays and blocks.json; R32's shard-serials; R31's block_scores.json (07b's rehearsal, read only, key R31) as context with R32_equals_R31. The integrand is still compared with R29's capture, on which the references were taken.]

S4 -- O9's four blocks (prompt 07b section 5 item 5, as 07a section 5 item 6), scored on R31 against R29's block references.

[prompt 07b r31: R30's block_score_r30.py (7c92da59), changed where marked "prompt 07b r31": R31's block replays and blocks.json; R31's shard-serials; "R30" as the scored store read as R31; R30's block_scores.json (07a's rehearsal, read only) added as context with R31_equals_R30. The integrand is still compared with R29's capture, on which the references were taken.]

levin-phase-floor 07a, rehearsal agent, R30. New, after R29's block_score.py (e62946d1), whose arithmetic it keeps.
Reads: R30's block replays at the tree h (out/block_reference/{J4,Y4}-h-*.json, block_reference_r30.py, each a replay
of the pass-2 capture that replay07a_r30.py's blockcheck checked against R30's store record, out/blocks.json); R29's
references and R29's own g-tree replays of the same blocks (var/levin-phase-floor-07/rehearsal/r29/out/block_reference/
{J4,Y4}-g-*.json, read only); R29's block_scores.json for R27/R28/R29's ratios (context only).

The rule (section 5 item 6): in R30 each block locates its root, guards no leaf, and is honest against R29's block
references. Read as: the replay reproduces the capture (which reproduces R30's store record); the integrand R30's
capture holds is bit-identical to R29's at its 1001 sample points (x, integrand, theta, theta_mod_2pi, theta_deriv),
with equal x_span and kw (so R29's reference is a reference for it); exactly one stationary point, a root, whose x
lies within one 4097-point scan spacing of the reference's root (brentq on 40,001 samples); num_guarded_regions 0;
and |v30 - ref| <= abserr30, in mpmath at 40 digits; with the reference's stated error reported against abserr30.

    ./venv/bin/python -I -B block_score_r30.py
"""

import hashlib
import json
from pathlib import Path

import mpmath as mp

Z = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/rehearsal")  # prompt 08 r34
Z33 = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07d/rehearsal")  # prompt 08 r34: R33's scores, read only
Z29 = Path("/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07/rehearsal/r29")
# (block, R34's shard-serial, R29's shard-serial)  prompt 07b r31
BLOCKS = [("J4", "0-20285", "0-157"), ("Y4", "0-20285", "0-157"), ("J4", "1-288", "1-10283"), ("Y4", "1-288", "1-10283")]  # prompt 08 r34: R34's serials


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    mp.mp.dps = 40
    print(f"# script {Path(__file__).resolve()} sha256 {sha256(__file__)}")
    bj = Z / "out" / "blocks.json"
    print(f"# input {bj} sha256 {sha256(bj)}")
    blocks = json.loads(bj.read_text())["blocks"]
    s29p = Z29 / "out" / "block_scores.json"
    print(f"# input {s29p} sha256 {sha256(s29p)}")
    s29 = json.loads(s29p.read_text())
    s33p = Z33 / "out" / "block_scores.json"  # prompt 07b r31
    print(f"# input {s33p} sha256 {sha256(s33p)}")
    s33 = json.loads(s33p.read_text())["blocks"]  # prompt 07b r31
    out, holds = [], True
    for blk, sh, sg in BLOCKS:
        fh = Z / "out" / "block_reference" / f"{blk}-h-{sh}.json"
        fg = Z29 / "out" / "block_reference" / f"{blk}-g-{sg}.json"
        for f in (fh, fg):
            print(f"# input {f} sha256 {sha256(f)}")
        h, g = json.loads(fh.read_text()), json.loads(fg.read_text())
        b = [x for x in blocks if x["block"] == blk and x["uid"].endswith(sh)]
        assert len(b) == 1
        b = b[0]
        print(f"#   tree of R34's replay: {h['header']['tree']} HEAD {h['header']['tree_head']} status {h['header']['tree_status_short']!r}; "
              f"levin_quadrature {h['header']['levin_quadrature_sha256']}; pickle {h['header']['pickle']} sha256 {h['header']['pickle_sha256']}")
        same = h["samples"] == g["samples"]
        # prompt 08 r34: the keyword arguments compared without "knots" (new at 51ed6f69; R29's calls had none)
        kw_h = {k_: v_ for k_, v_ in h["kw"].items() if k_ != "knots"}
        same_kw = h["x_span"] == g["x_span"] and kw_h == g["kw"] and "knots" not in g["kw"]
        ref = mp.mpf(float.fromhex(g["reference"]["reference"]))
        err = mp.mpf(g["reference"]["stated_error"])
        v, e = mp.mpf(float.fromhex(h["capture_record"]["value"])), mp.mpf(float.fromhex(h["capture_record"]["abserr"]))
        d_ = abs(v - ref)
        rp = h["replay"]
        xa, xb = float.fromhex(h["x_span"][0]), float.fromhex(h["x_span"][1])
        spacing = abs(xb - xa) / 4096
        root_ref = float.fromhex(g["roots"][0])
        pts = rp["points"]
        loc_ok = len(pts) == 1 and pts[0]["kind"] == "root" and abs(float.fromhex(pts[0]["x"]) - root_ref) <= spacing
        guard_ok = rp["num_guarded_regions"] == 0
        honest = bool(d_ <= e)
        ok = (h["replay_reproduces_capture"] and b["reproduces_store"] and same and same_kw and loc_ok and guard_ok and honest
              and not h["ray_initialized"])
        holds &= ok
        ctx = [r for r in s29 if r["block"] == f"2pt5 {blk}" and r["key"] == b["key"]][0]
        c33 = [r for r in s33 if r["block"] == f"2pt5 {blk}" and r["key"] == b["key"]][0]  # prompt 07b r31
        row = {"key": b["key"], "block": f"2pt5 {blk}", "replay_reproduces_capture": h["replay_reproduces_capture"],
               "capture_reproduces_R34_store": b["reproduces_store"], "integrand_bit_identical_to_R29_capture": same,
               "x_span_kw_equal_to_R29": same_kw, "knots_len": None if h["kw"].get("knots") is None else len(h["kw"]["knots"]),  # prompt 08 r34
               "points": pts, "root_reference": g["roots"][0],
               "abs_x_minus_root_ref": repr(abs(float.fromhex(pts[0]["x"]) - root_ref)) if pts else None,
               "scan_spacing_x": repr(spacing), "location_ok": loc_ok, "num_guarded_regions": rp["num_guarded_regions"],
               "location_skipped_phases": rp["location_skipped_phases"],
               "R34": {"value": h["capture_record"]["value"], "abserr": h["capture_record"]["abserr"],
                       "regions": h["capture_record"]["num_regions"], "converged": h["capture_record"]["converged"],
                       "phase_limited": rp["phase_limited"], "abs_v_minus_ref": mp.nstr(d_, 6), "ratio": mp.nstr(d_ / e, 6),
                       "honest": honest, "stated_error_over_abserr": mp.nstr(err / e, 4)},
               "reference": g["reference"]["reference"], "reference_repr": g["reference"]["reference_repr"],
               "stated_error": g["reference"]["stated_error"],
               "context_R27_R28_R29": {t: {k: ctx[t][k] for k in ("value", "abserr", "regions", "ratio")} for t in ("R27", "R28", "R29")},
               "R34_equals_R28": (h["capture_record"]["value"], h["capture_record"]["abserr"]) == (ctx["R28"]["value"], ctx["R28"]["abserr"]),
               "context_R33": {k: c33["R33"][k] for k in ("value", "abserr", "regions", "ratio")},  # prompt 07b r31
               "R34_equals_R33": (h["capture_record"]["value"], h["capture_record"]["abserr"]) == (c33["R33"]["value"], c33["R33"]["abserr"]),  # prompt 07b r31
               "holds": ok}
        out.append(row)
        print(f"\n{b['key']} 2pt5 {blk}: replay reproduces capture {row['replay_reproduces_capture']}, capture reproduces R34's store {row['capture_reproduces_R34_store']}; "
              f"integrand bit-identical to R29's capture at 1001 points {same}; x_span and kw equal {same_kw}")
        print(f"  located {pts} (reference root {g['roots'][0]}; |dx| {row['abs_x_minus_root_ref']} against one spacing {spacing:.4g}: {'within' if loc_ok else 'NOT within'}); "
              f"guarded regions {rp['num_guarded_regions']}; skipped phases {rp['location_skipped_phases']}")
        print(f"  R34: value {row['R34']['value']} abserr {row['R34']['abserr']} regions {row['R34']['regions']} converged {row['R34']['converged']}: "
              f"|v - ref| {row['R34']['abs_v_minus_ref']} = {row['R34']['ratio']} x abserr ({'honest' if honest else 'NOT honest'}); "
              f"reference {row['reference']} ({row['reference_repr']}), stated error {row['stated_error']} = {row['R34']['stated_error_over_abserr']} x abserr34")  # prompt 07b r31
        print(f"  context (R29's scores): " + "; ".join(f"{t} {c['ratio']} x abserr (regions {c['regions']})" for t, c in row["context_R27_R28_R29"].items())
              + f"; R33 {row['context_R33']['ratio']} x abserr (regions {row['context_R33']['regions']}); R34 equals R28 bit for bit {row['R34_equals_R28']}; R34 equals R33 {row['R34_equals_R33']}")  # prompt 07b r31
    print(f"\nS4 {'HOLDS' if holds else 'FAILS'}: {sum(r['location_ok'] for r in out)} of 4 locate their root; "
          f"{sum(r['num_guarded_regions'] == 0 for r in out)} of 4 guard no leaf; {sum(r['R34']['honest'] for r in out)} of 4 honest")  # prompt 07b r31
    dst = Z / "out" / "block_scores.json"
    dst.write_text(json.dumps({"holds": holds, "blocks": out}, indent=1))
    print(f"wrote {dst} sha256 {sha256(dst)}")


if __name__ == "__main__":
    main()
