#!/bin/bash
# levin-phase-floor 07d diag5: refs7's scripts/hashes_refs7.sh (a record; copied unchanged into scripts/from_refs7/),
# changed only where marked "diag5": the read-only inputs' SHA-256, before and after.
# The scratch copy is checked against 06e's a3v2_copy_after.sha256 (in the worktree); both census
# checkpoints against the brief's SHA-256; the worktree's status and the main checkout's HEAD and status.
set -u
MAIN=/Users/ds283/Documents/Code/SecondaryGWKit
WT=/Users/ds283/Documents/Code/SecondaryGWKit-lpf07d-80804e7
V=$MAIN/var/levin-phase-floor-07d  # diag5
cd "$MAIN" && shasum -a 256 -c "$WT/docs/levin-phase-floor/06e/review/checks/a3v2_copy_after.sha256"
echo "copy check exit $?"
shasum -a 256 "$MAIN/var/runs/levin-phase-floor-07d-census-20261125T131837/checkpoint.jsonl" "$MAIN/var/runs/levin-phase-floor-07c-census-20261119T201419/checkpoint.jsonl"
echo "expected 07d 529ed91551678714ef289545804fcda09209a7b4cd51141acd955dbe577db215"
echo "expected 07c 33d94ce21077cd23f29da65ef967b64676db6722c081b999946bbc91c822a38e"
shasum -a 256 "$WT/AdaptiveLevin/levin_quadrature.py" "$WT/tools/filon_reference.py"
# diag5: the census region pickles of the six units, the two indexes, refs7's captures and scores, the rules and the
# Part A' sources this diagnosis reads
for r in levin-phase-floor-07d-census-20261125T131837 levin-phase-floor-07c-census-20261119T201419; do  # diag5
  shasum -a 256 "$MAIN/var/runs/$r/regions_1e-8-k0_101.pkl" "$MAIN/var/runs/$r/regions_1e-8-k3_1.pkl" "$MAIN/var/runs/$r/regions_1e-7-k0_101.pkl"  # diag5
done  # diag5
shasum -a 256 "$V/review/final/index07d.json" "$MAIN/var/levin-phase-floor-07c/review/final/index07c.json"  # diag5
shasum -a 256 "$V"/refs7/state/capture/C0*/* "$V/refs7/out/capture_refs7.json" "$V/refs7/out/capture_check_refs7.json" "$V/refs7/out/scores.json" "$V/refs7/out/scores.md"  # diag5
shasum -a 256 "$V"/refs7/out/refs/readings/*  # diag5
shasum -a 256 "$V/measurement-a2/state/refs_rule_leaf_v4.txt" "$V/measurement-a2/addendum/state/rule_ref48_add.md" "$V/measurement/scripts/leafcc_07d.py"  # diag5
shasum -a 256 "$V"/measurement-a2/scripts/*.py "$V"/measurement-a2/addendum/scripts/*.py "$V/census/scripts/worker.py" "$V/census/scripts/prov.py" "$V/review/final/scripts/newly_unconverged.py"  # diag5
echo "worktree HEAD $(git --no-optional-locks -C "$WT" rev-parse HEAD)"
echo "worktree status --short --ignored: [$(git --no-optional-locks -C "$WT" status --short --ignored)]"
echo "main HEAD $(git --no-optional-locks -C "$MAIN" rev-parse HEAD) branch $(git --no-optional-locks -C "$MAIN" rev-parse --abbrev-ref HEAD)"
echo "main status --short: [$(git --no-optional-locks -C "$MAIN" status --short)]"
