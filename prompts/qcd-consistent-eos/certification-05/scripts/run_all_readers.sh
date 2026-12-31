#!/bin/bash
# qcd-consistent-eos prompt 05 §2: the six extract_*.py readers on CL and QL, in the worktree.
# Adapted from prompts/perturbation-sound-speed/certification/scripts/run_all_readers.sh;
# run_readers_worktree.sh is that campaign's, unchanged.
M=/Users/ds283/Documents/Code/SecondaryGWKit
O=$M/var/qcd-consistent-eos-05
export READERS_PYTHON=$M/venv/bin/python READERS_TREE=$M-ce05
mkdir -p $O/readers
for spec in "CL consistent-eos-05-consistent-lowk QCD_Consistent" "QL consistent-eos-05-qcd-lowk QCD_Cosmology"; do
  set -- $spec
  READERS_MODEL=$3 bash $O/scripts/run_readers_worktree.sh $M/var/datastores/$2.sqlite $O/readers/$1 > $O/out/readers_$1.txt 2>&1
  echo "readers $1 exit $?" >> $O/out/readers_status.txt
done
echo "all readers done $(date -u +%FT%TZ)" >> $O/out/readers_status.txt
