#!/bin/bash
# perturbation-sound-speed prompt 02 §2.6: the six extract_*.py readers on L-a and Q-a, in the after
# worktree. Adapted from handover 24's run_all_readers.sh; run_readers_worktree.sh is unchanged.
M=/Users/ds283/Documents/Code/SecondaryGWKit
O=$M/var/perturbation-sound-speed-02
export READERS_PYTHON=$M/venv/bin/python READERS_TREE=/Users/ds283/Documents/Code/SecondaryGWKit-ss02-after
mkdir -p $O/readers
for spec in "L-a sound-speed-02-lcdm-after LambdaCDM" "Q-a sound-speed-02-qcd-after QCD_Cosmology"; do
  set -- $spec
  READERS_MODEL=$3 bash $O/certification/scripts/run_readers_worktree.sh $M/var/datastores/$2.sqlite $O/readers/$1 > $O/certification/out/readers_$1.txt 2>&1
  echo "readers $1 exit $?" >> $O/certification/out/readers_status.txt
done
echo "all readers done $(date -u +%FT%TZ)" >> $O/certification/out/readers_status.txt
