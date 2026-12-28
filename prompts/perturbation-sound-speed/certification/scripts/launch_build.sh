#!/bin/bash
# perturbation-sound-speed prompt 02 §2.2: launch one registered build, detached.
# Adapted from docs/handover/certification/scripts/launch_build.sh (handover 24).
# Usage: launch_build.sh TREE(before|after) SLUG STORE_NAME MODEL KMIN KMAX PURPOSE
# Writes the command line, pid and launch time to certification/runs/SLUG.launch.txt, the driver's
# output to certification/runs/SLUG.launch.log, and prints the driver's pid. The driver and main.py
# are the TREE's own.
TREE=$1; SLUG=$2; STORE=$3; MODEL=$4; KMIN=$5; KMAX=$6; PURPOSE=$7
MAIN=/Users/ds283/Documents/Code/SecondaryGWKit
WT=/Users/ds283/Documents/Code/SecondaryGWKit-ss02-$TREE
O=$MAIN/var/perturbation-sound-speed-02/certification/runs
cd "$WT" || exit 1
[ -z "$(git status --short)" ] || { echo "worktree $WT is not clean" >&2; exit 1; }
[ -e "$MAIN/var/datastores/$STORE.sqlite" ] && { echo "store $STORE exists" >&2; exit 1; }
CMD=(./venv/bin/python RunDrivers/scoped_pipeline_run.py
  --k-min "$KMIN" --k-max "$KMAX" --k-count 3 --cpus 6 --models "$MODEL"
  --register "$SLUG" --purpose "$PURPOSE" --campaign perturbation-sound-speed --prompt 02
  -- --database "$MAIN/var/datastores/$STORE.sqlite" --job-name "sound-speed-02-$SLUG"
  --shards 4 --zend 250 --source-samples-log10z 100)
PYTHONPATH=. nohup "${CMD[@]}" > "$O/$SLUG.launch.log" 2>&1 < /dev/null &
PID=$!
{
  echo "launched: $(date '+%Y-%m-%d %H:%M:%S %z')"
  echo "cwd: $WT  (HEAD $(git rev-parse HEAD))"
  printf 'command: PYTHONPATH=. nohup'; printf ' %q' "${CMD[@]}"; echo
  echo "pid: $PID"
} > "$O/$SLUG.launch.txt"
echo "$PID"
