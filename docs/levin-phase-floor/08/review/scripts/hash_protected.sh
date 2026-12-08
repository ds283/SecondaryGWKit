#!/bin/bash
# 08 Part C orchestrator. Usage: hash_protected.sh TAG. Read-only on everything it hashes;
# writes only into var/levin-phase-floor-08/review/checks/. Adapted from 07d's review/scripts/hash_protected.sh.
set -u
M=/Users/ds283/Documents/Code/SecondaryGWKit
W=/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43
R=$M/var/levin-phase-floor-08/review/checks
TAG=$1
S=$R/protected_${TAG}_summary.txt
echo "start $(date -u +%FT%TZ)" > $S
( cd $M && $M/venv/bin/python -I -B $R/check_inputs.py < $W/docs/levin-phase-floor/08/code/orchestrator_check/c0/manifest.tsv ) > $R/inputs_${TAG}.out 2>&1
echo "manifest-4458 exit $?: $(head -2 $R/inputs_${TAG}.out | tr '\n' ' ')" >> $S
{ ls $M/var/datastores/levin-phase-floor-07-r29* $M/var/datastores/levin-phase-floor-07a-r30* $M/var/datastores/levin-phase-floor-07b-r31* $M/var/datastores/levin-phase-floor-07c-r32* $M/var/datastores/handover-A3-v2-lambdacdm*;
  find $M/var/runs/levin-phase-floor-07-census-20261108T171137 $M/var/runs/levin-phase-floor-07a-census-20261112T132744 $M/var/runs/levin-phase-floor-07b-census-20261117T010200 $M/var/runs/levin-phase-floor-07c-census-20261119T201419 $M/var/runs/levin-phase-floor-07d-refs7-20261126T132734 $M/var/runs/levin-phase-floor-07d-diag5-20261130T102346 $M/var/runs/levin-phase-floor-07d-diag5-20261130T105407 -type f;
  find $M/var/levin-phase-floor-08/measurement $M/var/levin-phase-floor-08/measurement-add -type f; } | LC_ALL=C sort | $M/venv/bin/python -I -B $M/var/levin-phase-floor-08/review/scripts/hash_files.py > $R/extra_${TAG}.sha256
wc -l < $R/extra_${TAG}.sha256 | sed 's/^/extra files hashed: /' >> $S
shasum -a 256 $R/extra_${TAG}.sha256 | sed 's/^/listing sha256: /' >> $S
find $M/var/datastores $M/var/levin-phase-floor-06/wider/state/a3v2_copy \( -name '*-wal' -o -name '*-shm' \) | sed 's/^/WAL-or-SHM: /' >> $S
echo "done $(date -u +%FT%TZ)" >> $S
