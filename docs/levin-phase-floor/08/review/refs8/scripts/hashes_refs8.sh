#!/bin/bash
# levin-phase-floor 08 refs8 (new in refs8, after refs7's hashes_refs7.sh): the read-only inputs' SHA-256, before and
# after. Usage: hashes_refs8.sh LABEL  (writes out/hashes_LABEL.txt, refusing to overwrite, and prints it).
# - the A3 v2 scratch copy, checked against 06e's a3v2_copy_after.sha256 (in the worktree);
# - 08's census run directory, every file (SHA-256 and size), against the census agent's out/census_run_files.sha256;
# - 07d's census checkpoint against the brief's SHA-256;
# - h's two changed modules and the reference tool;
# - 08's census records read here: its scripts (every file), state/rows.json, out/scores/summary.json,
#   out/scores/values_past_the_sum.md, out/census_run_files.sha256, log.md;
# - refs7's scripts (every file) and the projection model's two inputs (07c Part A's refs_projection.json, 07d Part
#   A's costA.json);
# - the worktree's HEAD and status --short --ignored; the main checkout's HEAD, branch and status --short.
set -u
# v2: /usr/bin/stat (v1, record 01, called the GNU stat on the PATH, whose -f differs; its outputs are in state/superseded/)
LABEL="$1"
MAIN=/Users/ds283/Documents/Code/SecondaryGWKit
WT=/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="$HERE/../out/hashes_$LABEL.txt"
[ -e "$OUT" ] && { echo "$OUT exists" >&2; exit 2; }
C=$MAIN/var/levin-phase-floor-08/census
{
cd "$MAIN" && shasum -a 256 -c "$WT/docs/levin-phase-floor/06e/review/checks/a3v2_copy_after.sha256" 2>&1
echo "copy check exit $?"
echo "## 08 census run directory (sha256 size path), against out/census_run_files.sha256"
(cd $MAIN/var/runs && for f in $(find levin-phase-floor-08-census-20261202T184219 -type f | LC_ALL=C sort); do
   echo "$(shasum -a 256 "$f" | cut -c1-64)  $(/usr/bin/stat -f %z "$f")  $f"; done) > "$HERE/../out/run08_files_$LABEL.txt"
if cmp -s "$HERE/../out/run08_files_$LABEL.txt" "$C/out/census_run_files.sha256"; then echo "08 census run files: EQUAL to census_run_files.sha256 ($(wc -l < "$C/out/census_run_files.sha256" | tr -d ' ') files)"; else echo "08 census run files: DIFFER"; fi
grep checkpoint.jsonl "$HERE/../out/run08_files_$LABEL.txt"
echo "expected 08 8817b441023af67303b99e2bddd43ddd44a857dea3372df6f3bccfc5324d5d22"
echo "## 07d census checkpoint"
shasum -a 256 "$MAIN/var/runs/levin-phase-floor-07d-census-20261125T131837/checkpoint.jsonl"
echo "expected 07d 529ed91551678714ef289545804fcda09209a7b4cd51141acd955dbe577db215"
echo "## modules and tool"
shasum -a 256 "$WT/AdaptiveLevin/levin_quadrature.py" "$WT/ComputeTargets/QuadSourceIntegral.py" "$WT/tools/filon_reference.py"
echo "## 08 census records read here"
echo "scripts list $( (cd $C/scripts && find . -type f | LC_ALL=C sort | xargs shasum -a 256) | shasum -a 256 | cut -c1-64) ($(find $C/scripts -type f | wc -l | tr -d ' ') files)"
shasum -a 256 $C/state/rows.json $C/out/scores/summary.json $C/out/scores/values_past_the_sum.md $C/out/census_run_files.sha256 $C/log.md
echo "## refs7 scripts and the projection model's inputs"
echo "refs7 scripts list $( (cd $MAIN/var/levin-phase-floor-07d/refs7/scripts && find . -type f | LC_ALL=C sort | xargs shasum -a 256) | shasum -a 256 | cut -c1-64) ($(find $MAIN/var/levin-phase-floor-07d/refs7/scripts -type f | wc -l | tr -d ' ') files)"
shasum -a 256 $MAIN/var/levin-phase-floor-07c/measurement/out/refs/refs_projection.json $MAIN/var/levin-phase-floor-07d/measurement/out/refs/costA.json
echo "## trees"
echo "worktree HEAD $(git --no-optional-locks -C "$WT" rev-parse HEAD)"
echo "worktree status --short --ignored: [$(git --no-optional-locks -C "$WT" status --short --ignored)]"
echo "main HEAD $(git --no-optional-locks -C "$MAIN" rev-parse HEAD) branch $(git --no-optional-locks -C "$MAIN" rev-parse --abbrev-ref HEAD)"
echo "main status --short: [$(git --no-optional-locks -C "$MAIN" status --short)]"
} > "$OUT"
cat "$OUT"
