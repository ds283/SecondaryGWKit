#!/bin/sh
# handover prompt 24 Part B: launch one registered build, detached. Usage: launch_build.sh TREE_NAME(before|after) SLUG STORE_NAME MODEL KMIN KMAX PURPOSE
# Prints the detached shell's pid. Run from anywhere. The driver and main.py are the TREE's own.
TREE=$1; SLUG=$2; STORE=$3; MODEL=$4; KMIN=$5; KMAX=$6; PURPOSE=$7
MAIN=/Users/ds283/Documents/Code/SecondaryGWKit
WT=/Users/ds283/Documents/Code/SecondaryGWKit-cert24-$TREE
cd $WT || exit 1
LOG=$MAIN/var/handover-24/certification/runs/$SLUG.launch.log
PYTHONPATH=. nohup ./venv/bin/python RunDrivers/scoped_pipeline_run.py \
  --k-min $KMIN --k-max $KMAX --k-count 3 --cpus 6 --models $MODEL \
  --register $SLUG --purpose "$PURPOSE" --campaign handover --prompt 24 \
  -- --database $MAIN/var/datastores/$STORE.sqlite --job-name handover-24-$SLUG --shards 4 --zend 250 --source-samples-log10z 100 \
  > $LOG 2>&1 < /dev/null &
echo $!
