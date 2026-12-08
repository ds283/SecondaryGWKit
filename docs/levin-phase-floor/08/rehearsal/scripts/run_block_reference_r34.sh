#!/bin/bash
# prompt 08 r34: 07d's rehearsal run_block_reference_r33.sh for R34: block_reference_r30.py (07d's copy f5ec8773, unchanged;
# no --reference) on R34's four block captures at the tree h (2fe8c438), one process each, at most four at once. Ray-free.
Z=/Users/ds283/Documents/Code/SecondaryGWKit/var/levin-phase-floor-08/rehearsal
PY=/Users/ds283/Documents/Code/SecondaryGWKit/venv/bin/python
T=/Users/ds283/Documents/Code/SecondaryGWKit-lpf08-2fe8c43
mkdir -p $Z/out/block_reference
cd $T || exit 9
one() { f=$1; b=$(basename $f .pkl)
  env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 PYTHONPATH=$T:$Z/scripts/capture $PY -B $Z/scripts/block_reference_r30.py $T $f $Z/out/block_reference/$b.json > $Z/out/block_reference/$b.txt 2>&1
  echo "$b exit $? $(date -u +%H:%M:%S)"; }
export -f one; export Z PY T
date -u
ls $Z/state/inputs/J4-h-*.pkl $Z/state/inputs/Y4-h-*.pkl | xargs -P 4 -L 1 bash -c 'one "$0"'
date -u
