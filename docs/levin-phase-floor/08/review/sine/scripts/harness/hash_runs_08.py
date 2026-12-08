"""levin-phase-floor prompt 08 section 6 (the census agent): 07d's census run directory, 07d's K0 run directory, 07d's
census working records, Part A''s VKDH5 replay records (X8's) and 08's Part A, Part A'' and rehearsal records, hashed,
read only. New in 08, after 07d's hash_runs_07d.py (a record, not edited), whose form it keeps; every difference from
it is "prompt 08".

- **07d's census run directory** (prov.RUN07D): every file, against 07d's KEPT_ON_MAC_STUDIO.txt (in the tree h,
  docs/levin-phase-floor/07d/census/), section "run directory var/runs/levin-phase-floor-07d-census-20261125T131837/":
  149 files listed, every one present with its SHA-256 and size, none unlisted; the checkpoint's SHA-256 529ed915...;
  16 region pickles.
- **07d's K0 run directory** (prov.RUN07D_K0): against the same file's section for it (5 files).
- **07d's census working records** (prov.REC07D): every file hashed; the pickles, files over 2 MB and raw streams listed
  in 07d's KEPT_ON_MAC_STUDIO.txt (its first section, 99 files) present with their SHA-256 and size. Among them
  out/stop3/compare_census_calls.calls.jsonl (07d's Z1 record).
- **Part A''s VKDH5 replay records** (prov.REPLAYS_VKDH5): every file against
  docs/levin-phase-floor/08/measurement-add/KEPT_REPLAYS_ON_MAC_STUDIO/VKDH5.txt (4,294 files), none unlisted.
- **08's Part A, Part A'' and rehearsal records** (var/levin-phase-floor-08/measurement/, measurement-add/, rehearsal/):
  every file hashed (no list to check against; before and after are compared). The orchestrator's review directory
  (var/levin-phase-floor-08/review/) is not hashed: it is the orchestrator's, written while this agent runs.

Writes OUT_TXT (header, one line per file: sha256, size, path) and prints the verdicts. Exits 1 unless every check holds.
Usage: python -B hash_runs_08.py LABEL OUT_TXT
"""

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from prov import (CHECKPOINT07D_SHA256, KEPT07D, MAIN, REC07D, REC08_ADD, REC08_MEAS, REC08_R34, REPLAYS_VKDH5,  # noqa: E402
                  REPLAYS_VKDH5_LIST, RUN07D, RUN07D_K0, header, sha256)

OTHERS = (("PARTA", REC08_MEAS), ("PARTA2", REC08_ADD), ("REH", REC08_R34))
OTHERS_SKIP = {REC08_ADD: REPLAYS_VKDH5}  # the VKDH5 replays are hashed above, against their list


def hash_dir(root, rel_to, skip=None):
    out = {}
    for r, _dirs, files in os.walk(root):
        if skip is not None and (Path(r) == skip or skip in Path(r).parents):
            continue
        for name in files:
            p = Path(r) / name
            out[str(p.relative_to(rel_to))] = (sha256(p), p.stat().st_size)
    return dict(sorted(out.items()))


def kept07d(section_marker):
    want = {}
    sec = False
    for line in KEPT07D.read_text().splitlines():
        if line.startswith("## "):
            sec = section_marker in line
            continue
        if sec and line and not line.startswith("#"):
            sha, size, rel = line.split(None, 2)
            want[rel] = (sha, int(size))
    return want


def kept_replays():
    want = {}
    for line in REPLAYS_VKDH5_LIST.read_text().splitlines():
        if line and not line.startswith("#"):
            sha, size, rel = line.split(None, 2)
            want[rel] = (sha, int(size))
    return want


def main():
    label, out_p = sys.argv[1], Path(sys.argv[2])
    lines = header(Path(__file__).resolve(),
                   f"levin-phase-floor 08: 07d's census and K0 run directories and working records, Part A''s VKDH5 "
                   f"replays, and 08's Part A, Part A'' and rehearsal records, {label}", [KEPT07D, REPLAYS_VKDH5_LIST])
    ok = True
    verdicts = []
    for run, n_want, n_pkl_want in ((RUN07D, 149, 16), (RUN07D_K0, 5, 0)):
        kept = kept07d(f"run directory var/runs/{run.name}/")
        got = hash_dir(run, run.parent)
        lines.append(f"# {run}: {len(got)} files, {sum(s for _, s in got.values())} bytes")
        for rel, (sha, size) in got.items():
            lines.append(f"{sha}  {size}  {rel}")
        if run == RUN07D:
            ck = got.get(f"{run.name}/checkpoint.jsonl", (None, None))[0]
            verdicts.append(f"{run.name}: checkpoint sha256 {ck} {'EQUAL' if ck == CHECKPOINT07D_SHA256 else 'DIFFERS FROM'} "
                            f"{CHECKPOINT07D_SHA256}")
            ok &= ck == CHECKPOINT07D_SHA256
        n_pkl = sum(1 for r in got if Path(r).name.startswith("regions_") and r.endswith(".pkl"))
        verdicts.append(f"{run.name}: {n_pkl} region pickles")
        ok &= n_pkl == n_pkl_want
        bad = [r for r, v in kept.items() if got.get(r) != v]
        extra = sorted(set(got) - set(kept))
        verdicts.append(f"{run.name}: against 07d's KEPT_ON_MAC_STUDIO.txt: {len(kept)} listed, {len(got)} present, "
                        f"{len(bad)} differing or missing {bad[:5]}, {len(extra)} not listed {extra[:5]}")
        ok &= not bad and not extra and len(kept) == n_want
    kept_r = kept07d("under var/levin-phase-floor-07d/census/")
    got_r = hash_dir(REC07D, REC07D)
    lines.append(f"# {REC07D}: {len(got_r)} files, {sum(s for _, s in got_r.values())} bytes")
    for rel, (sha, size) in got_r.items():
        lines.append(f"{sha}  {size}  REC07D/{rel}")
    bad_r = [r for r, v in kept_r.items() if got_r.get(r) != v]
    gate_f = "out/stop3/compare_census_calls.calls.jsonl"
    verdicts.append(f"{REC07D}: against 07d's KEPT_ON_MAC_STUDIO.txt (pickles, files over 2 MB, raw streams): "
                    f"{len(kept_r)} listed, {len(bad_r)} differing or missing {bad_r[:5]}; {len(got_r)} files hashed in all; "
                    f"{gate_f} listed {gate_f in kept_r} and equal {gate_f in kept_r and got_r.get(gate_f) == kept_r[gate_f]}")
    ok &= not bad_r and len(kept_r) == 99 and gate_f in kept_r
    kept_v = kept_replays()
    got_v = hash_dir(REPLAYS_VKDH5, MAIN)
    lines.append(f"# {REPLAYS_VKDH5}: {len(got_v)} files, {sum(s for _, s in got_v.values())} bytes")
    for rel, (sha, size) in got_v.items():
        lines.append(f"{sha}  {size}  {rel}")
    bad_v = [r for r, v in kept_v.items() if got_v.get(r) != v]
    extra_v = sorted(set(got_v) - set(kept_v))
    verdicts.append(f"{REPLAYS_VKDH5}: against KEPT_REPLAYS_ON_MAC_STUDIO/VKDH5.txt: {len(kept_v)} listed, {len(got_v)} "
                    f"present, {len(bad_v)} differing or missing {bad_v[:5]}, {len(extra_v)} not listed {extra_v[:5]}")
    ok &= not bad_v and not extra_v and len(kept_v) == 4294
    for tag, root in OTHERS:
        got_a = hash_dir(root, root, OTHERS_SKIP.get(root))
        lines.append(f"# {root}: {len(got_a)} files, {sum(s for _, s in got_a.values())} bytes"
                     + (f" (less {OTHERS_SKIP[root]}, hashed above)" if root in OTHERS_SKIP else ""))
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
