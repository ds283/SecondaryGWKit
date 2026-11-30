"""levin-phase-floor prompt 07d section 6 (the census agent): 07c's census run directory, 07c's K0 run directory, 07c's
census working records, Part A′'s V93T10 replay records (Z8's) and 07d's Part A, Part A′ and rehearsal records, hashed,
read only. New in 07d, after 07c's hash_runs_07c.py (a record, not edited), whose form it keeps; every difference from
it is "prompt 07d".

- **07c's census run directory** (prov.RUN07C): every file, against 07c's KEPT_ON_MAC_STUDIO.txt (in the tree h,
  docs/levin-phase-floor/07c/census/), section "run directory var/runs/levin-phase-floor-07c-census-20261119T201419/":
  149 files listed, every one present with its SHA-256 and size, none unlisted; the checkpoint's SHA-256 33d94ce2...;
  16 region pickles.
- **07c's K0 run directory** (prov.RUN07C_K0): against the same file's section for it (5 files).
- **07c's census working records** (prov.REC07C): every file hashed; the pickles, files over 2 MB and raw streams listed
  in 07c's KEPT_ON_MAC_STUDIO.txt (its first section, 95 files) present with their SHA-256 and size. Among them
  out/stop3/compare_census_calls.calls.jsonl (the prompt's gate).
- **Part A′'s V93T10 replay records** (prov.REPLAYS_V93T10): every file against
  docs/levin-phase-floor/07d/measurement-a2/KEPT_REPLAYS_ON_MAC_STUDIO/V93T10.txt (4,220 files), none unlisted.
- **07d's Part A, Part A′ and rehearsal records** (var/levin-phase-floor-07d/measurement/, measurement-a2/, rehearsal/):
  every file hashed (no list to check against; before and after are compared). The rehearsal's are hashed for the
  record; a difference there is reported, not a verdict of this script.

Writes OUT_TXT (header, one line per file: sha256, size, path) and prints the verdicts. Exits 1 unless every check holds.
Usage: python -B hash_runs_07d.py LABEL OUT_TXT
"""

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov import (CHECKPOINT07C_SHA256, H_TREE, MAIN, REC07C, REPLAYS_V93T10, REPLAYS_V93T10_LIST, RUN07C,  # noqa: E402
                  RUN07C_K0, header, sha256)

KEPT07C = H_TREE / "docs" / "levin-phase-floor" / "07c" / "census" / "KEPT_ON_MAC_STUDIO.txt"
REC07D = MAIN / "var" / "levin-phase-floor-07d"
OTHERS = (("PARTA", REC07D / "measurement"), ("PARTA2", REC07D / "measurement-a2"), ("REH", REC07D / "rehearsal"))


def hash_dir(root, rel_to):
    out = {}
    for r, _dirs, files in os.walk(root):
        for name in files:
            p = Path(r) / name
            out[str(p.relative_to(rel_to))] = (sha256(p), p.stat().st_size)
    return dict(sorted(out.items()))


def kept07c(section_marker):
    want = {}
    sec = False
    for line in KEPT07C.read_text().splitlines():
        if line.startswith("## "):
            sec = section_marker in line
            continue
        if sec and line and not line.startswith("#"):
            sha, size, rel = line.split(None, 2)
            want[rel] = (sha, int(size))
    return want


def kept_replays():
    want = {}
    for line in REPLAYS_V93T10_LIST.read_text().splitlines():
        if line and not line.startswith("#"):
            sha, size, rel = line.split(None, 2)
            want[rel] = (sha, int(size))
    return want


def main():
    label, out_p = sys.argv[1], Path(sys.argv[2])
    lines = header(Path(__file__).resolve(),
                   f"levin-phase-floor 07d: 07c's census and K0 run directories and working records, Part A′'s V93T10 "
                   f"replays, and 07d's Part A, Part A′ and rehearsal records, {label}", [KEPT07C, REPLAYS_V93T10_LIST])
    ok = True
    verdicts = []
    for run, n_want, n_pkl_want in ((RUN07C, 149, 16), (RUN07C_K0, 5, 0)):
        kept = kept07c(f"run directory var/runs/{run.name}/")
        got = hash_dir(run, run.parent)
        lines.append(f"# {run}: {len(got)} files, {sum(s for _, s in got.values())} bytes")
        for rel, (sha, size) in got.items():
            lines.append(f"{sha}  {size}  {rel}")
        if run == RUN07C:
            ck = got.get(f"{run.name}/checkpoint.jsonl", (None, None))[0]
            verdicts.append(f"{run.name}: checkpoint sha256 {ck} {'EQUAL' if ck == CHECKPOINT07C_SHA256 else 'DIFFERS FROM'} "
                            f"{CHECKPOINT07C_SHA256}")
            ok &= ck == CHECKPOINT07C_SHA256
        n_pkl = sum(1 for r in got if Path(r).name.startswith("regions_") and r.endswith(".pkl"))
        verdicts.append(f"{run.name}: {n_pkl} region pickles")
        ok &= n_pkl == n_pkl_want
        bad = [r for r, v in kept.items() if got.get(r) != v]
        extra = sorted(set(got) - set(kept))
        verdicts.append(f"{run.name}: against 07c's KEPT_ON_MAC_STUDIO.txt: {len(kept)} listed, {len(got)} present, "
                        f"{len(bad)} differing or missing {bad[:5]}, {len(extra)} not listed {extra[:5]}")
        ok &= not bad and not extra and len(kept) == n_want
    kept_r = kept07c("under var/levin-phase-floor-07c/census/")
    got_r = hash_dir(REC07C, REC07C)
    lines.append(f"# {REC07C}: {len(got_r)} files, {sum(s for _, s in got_r.values())} bytes")
    for rel, (sha, size) in got_r.items():
        lines.append(f"{sha}  {size}  REC07C/{rel}")
    bad_r = [r for r, v in kept_r.items() if got_r.get(r) != v]
    gate_f = "out/stop3/compare_census_calls.calls.jsonl"
    verdicts.append(f"{REC07C}: against 07c's KEPT_ON_MAC_STUDIO.txt (pickles, files over 2 MB, raw streams): "
                    f"{len(kept_r)} listed, {len(bad_r)} differing or missing {bad_r[:5]}; {len(got_r)} files hashed in all; "
                    f"{gate_f} listed {gate_f in kept_r} and equal {gate_f in kept_r and got_r.get(gate_f) == kept_r[gate_f]}")
    ok &= not bad_r and len(kept_r) == 95 and gate_f in kept_r
    kept_v = kept_replays()
    got_v = hash_dir(REPLAYS_V93T10, MAIN)
    lines.append(f"# {REPLAYS_V93T10}: {len(got_v)} files, {sum(s for _, s in got_v.values())} bytes")
    for rel, (sha, size) in got_v.items():
        lines.append(f"{sha}  {size}  {rel}")
    bad_v = [r for r, v in kept_v.items() if got_v.get(r) != v]
    extra_v = sorted(set(got_v) - set(kept_v))
    verdicts.append(f"{REPLAYS_V93T10}: against KEPT_REPLAYS_ON_MAC_STUDIO/V93T10.txt: {len(kept_v)} listed, {len(got_v)} "
                    f"present, {len(bad_v)} differing or missing {bad_v[:5]}, {len(extra_v)} not listed {extra_v[:5]}")
    ok &= not bad_v and not extra_v and len(kept_v) == 4220
    for tag, root in OTHERS:
        got_a = hash_dir(root, root)
        lines.append(f"# {root}: {len(got_a)} files, {sum(s for _, s in got_a.values())} bytes")
        for rel, (sha, size) in got_a.items():
            lines.append(f"{sha}  {size}  {tag}/{rel}")
        verdicts.append(f"{root}: {len(got_a)} files hashed (compared before against after)")
    lines += ["# " + v for v in verdicts] + [f"# verdict: {'ALL HOLD' if ok else 'A CHECK FAILS'}"]
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text("\n".join(lines) + "\n")
    print("\n".join(l for l in lines if l.startswith("#")))
    print(f"wrote {out_p} sha256 {sha256(out_p)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
