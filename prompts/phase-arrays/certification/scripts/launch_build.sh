#!/bin/bash
# phase-arrays prompt 02 (adapted from qcd-consistent-eos prompt 04's script) §2.2: launch one registered build, detached.
# Adapted from prompts/perturbation-sound-speed/certification/scripts/launch_build.sh.
# Usage: launch_build.sh SLUG(L|Q|C) STORE_NAME MODEL KMIN KMAX PURPOSE
# Writes the command line, pid and launch time to runs/SLUG.launch.txt, the driver's output to
# runs/SLUG.launch.log, and prints the driver's pid. The driver and main.py are the worktree's own.
SLUG=$1; STORE=$2; MODEL=$3; KMIN=$4; KMAX=$5; PURPOSE=$6
MAIN=/Users/ds283/Documents/Code/SecondaryGWKit
WT=$MAIN-pa02
O=$MAIN/var/phase-arrays-02/runs
cd "$WT" || exit 1
[ -z "$(git status --short)" ] || { echo "worktree $WT is not clean" >&2; exit 1; }
[ -e "$MAIN/var/datastores/$STORE.sqlite" ] && { echo "store $STORE exists" >&2; exit 1; }
CMD=(./venv/bin/python RunDrivers/scoped_pipeline_run.py
  --k-min "$KMIN" --k-max "$KMAX" --k-count 3 --cpus 6 --models "$MODEL"
  --register "$SLUG" --purpose "$PURPOSE" --campaign phase-arrays --prompt 02
  -- --database "$MAIN/var/datastores/$STORE.sqlite" --job-name "phase-arrays-02-$SLUG"
  --shards 4 --zend 250 --source-samples-log10z 100)
PYTHONPATH=. nohup "${CMD[@]}" > "$O/$SLUG.launch.log" 2>&1 < /dev/null &
PID=$!
disown
{
  echo "launched: $(date '+%Y-%m-%d %H:%M:%S %z')"
  echo "cwd: $WT  (HEAD $(git rev-parse HEAD))"
  printf 'command: PYTHONPATH=. nohup'; printf ' %q' "${CMD[@]}"; echo
  echo "pid: $PID"
} > "$O/$SLUG.launch.txt"
echo "$PID"
