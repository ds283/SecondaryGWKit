#!/bin/bash
# Usage: hash_protected.sh TAG. Read-only on everything it hashes; writes only into the review checks dir.
set -u
M=/Users/ds283/Documents/Code/SecondaryGWKit
R=${REVIEW_DIR:-/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-07d/review}/checks
TAG=$1
shasum -a 256 -c $R/protected_expected_abs.sha256 > $R/protected_${TAG}_check.txt 2>&1; echo "expected-4379 exit $?" > $R/protected_${TAG}_summary.txt
grep -vc ': OK$' $R/protected_${TAG}_check.txt | sed 's/^/lines not OK: /' >> $R/protected_${TAG}_summary.txt
ls $M/var/runs/levin-phase-floor-07c-census-20261119T201419 | wc -l | sed 's/^/07c census run dir files on disk: /' >> $R/protected_${TAG}_summary.txt
ls $M/var/levin-phase-floor-07d/measurement-a2/out/replays/V93T10 | wc -l | sed 's/^/V93T10 replay files on disk: /' >> $R/protected_${TAG}_summary.txt
{ ls $M/var/datastores/levin-phase-floor-07-r29* $M/var/datastores/levin-phase-floor-07a-r30* $M/var/datastores/levin-phase-floor-07b-r31* $M/var/datastores/handover-A3-v2-lambdacdm*;
  find $M/var/runs/levin-phase-floor-07a-census-20261112T132744 $M/var/runs/levin-phase-floor-07b-census-20261117T010200 -type f;
  find $M/var/levin-phase-floor-07d/measurement $M/var/levin-phase-floor-07d/measurement-a2 -type f;
  find $M/var/levin-phase-floor-07c/census/out/stop3 -type f -name 'compare_census_calls.calls.jsonl'; } | LC_ALL=C sort | while IFS= read -r f; do shasum -a 256 "$f"; done > $R/extra_${TAG}.sha256
wc -l < $R/extra_${TAG}.sha256 | sed 's/^/extra files hashed: /' >> $R/protected_${TAG}_summary.txt
find $M/var/datastores $M/var/levin-phase-floor-06/wider/state/a3v2_copy \( -name '*-wal' -o -name '*-shm' \) | sed 's/^/WAL-or-SHM: /' >> $R/protected_${TAG}_summary.txt
echo "done $(date -u +%FT%TZ)" >> $R/protected_${TAG}_summary.txt
