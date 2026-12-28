#!/bin/bash
# perturbation-sound-speed prompt 02 §2.3 step 3: compare two readings in the after worktree, once as
# text and once with --json-summary. Adapted from handover 24's compare.sh.
# Usage: compare.sh NAME A B [pair]   ("pair" gives the QCD pair's one --pair spec)
NAME=$1; A=$2; B=$3; PAIR=$4
MAIN=/Users/ds283/Documents/Code/SecondaryGWKit
O=$MAIN/var/perturbation-sound-speed-02
R=$O/readings; OUT=$O/certification/out
cd /Users/ds283/Documents/Code/SecondaryGWKit-ss02-after || exit 1
ARGS=(--compare $R/$A.jsonl.gz $R/$B.jsonl.gz)
if [ "$PAIR" = pair ]; then
  ARGS+=(--pair 'row:QCD_Cosmology:T_z_representation=6->T_z_representation=7')
fi
{ printf 'cwd %s (HEAD %s)\ncommand: PYTHONPATH=. ./venv/bin/python -m tools.store_value_diff' "$PWD" "$(git rev-parse HEAD)"; printf ' %q' "${ARGS[@]}"; echo ' [--json-summary]'; } > $OUT/$NAME.command
PYTHONPATH=. ./venv/bin/python -m tools.store_value_diff "${ARGS[@]}" > $OUT/$NAME.txt 2> $OUT/$NAME.stderr; echo $? > $OUT/$NAME.exit
PYTHONPATH=. ./venv/bin/python -m tools.store_value_diff "${ARGS[@]}" --json-summary > $OUT/$NAME.json 2> $OUT/$NAME.json.stderr; echo $? > $OUT/$NAME.json.exit
echo "$NAME: text exit $(cat $OUT/$NAME.exit), json exit $(cat $OUT/$NAME.json.exit)"
