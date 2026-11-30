#!/bin/bash
# levin-phase-floor 07d refs7: the read-only inputs' SHA-256, before and after (new in refs7).
# The scratch copy is checked against 06e's a3v2_copy_after.sha256 (in the worktree); both census
# checkpoints against the brief's SHA-256; the worktree's status and the main checkout's HEAD and status.
set -u
MAIN=/Users/ds283/Documents/Code/SecondaryGWKit
WT=/Users/ds283/Documents/Code/SecondaryGWKit-lpf07d-80804e7
cd "$MAIN" && shasum -a 256 -c "$WT/docs/levin-phase-floor/06e/review/checks/a3v2_copy_after.sha256"
echo "copy check exit $?"
shasum -a 256 "$MAIN/var/runs/levin-phase-floor-07d-census-20261125T131837/checkpoint.jsonl" "$MAIN/var/runs/levin-phase-floor-07c-census-20261119T201419/checkpoint.jsonl"
echo "expected 07d 529ed91551678714ef289545804fcda09209a7b4cd51141acd955dbe577db215"
echo "expected 07c 33d94ce21077cd23f29da65ef967b64676db6722c081b999946bbc91c822a38e"
shasum -a 256 "$WT/AdaptiveLevin/levin_quadrature.py" "$WT/tools/filon_reference.py"
echo "worktree HEAD $(git --no-optional-locks -C "$WT" rev-parse HEAD)"
echo "worktree status --short --ignored: [$(git --no-optional-locks -C "$WT" status --short --ignored)]"
echo "main HEAD $(git --no-optional-locks -C "$MAIN" rev-parse HEAD) branch $(git --no-optional-locks -C "$MAIN" rev-parse --abbrev-ref HEAD)"
echo "main status --short: [$(git --no-optional-locks -C "$MAIN" status --short)]"
