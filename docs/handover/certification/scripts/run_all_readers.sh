#!/bin/bash
# handover prompt 24 Part B: the six readers of levin-phase-floor 09 on each after store, at the after tree; output under var/handover-24/readers/.
M=/Users/ds283/Documents/Code/SecondaryGWKit
export READERS_PYTHON=$M/venv/bin/python READERS_TREE=/Users/ds283/Documents/Code/SecondaryGWKit-cert24-after
mkdir -p $M/var/handover-24/readers
for spec in "L-a handover-24-lcdm-after LambdaCDM" "Q-a handover-24-qcd-after QCD_Cosmology"; do
  set -- $spec
  READERS_MODEL=$3 bash $M/var/handover-24/certification/scripts/run_readers_worktree.sh $M/var/datastores/$2.sqlite $M/var/handover-24/readers/$1 > $M/var/handover-24/certification/out/readers_$1.txt 2>&1
  echo "readers $1 exit $?" >> $M/var/handover-24/certification/out/readers_status.txt
done
echo "all readers done $(date -u +%FT%TZ)" >> $M/var/handover-24/certification/out/readers_status.txt
