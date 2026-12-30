#!/bin/bash
# qcd-consistent-eos prompt 04 §2.3 step 3: compare a kept "before" reading with the new one, in the
# worktree, once as text and once with --json-summary, with no --pair.
# Adapted from prompts/perturbation-sound-speed/certification/scripts/compare.sh.
# Usage: compare.sh NAME(L|Q)
NAME=$1
MAIN=/Users/ds283/Documents/Code/SecondaryGWKit
O=$MAIN/var/qcd-consistent-eos-04
OUT=$O/out
cd "$MAIN-ce04" || exit 1
ARGS=(--compare $MAIN/var/perturbation-sound-speed-02/readings/$NAME-a.jsonl.gz $O/readings/$NAME.jsonl.gz)
{ printf 'cwd %s (HEAD %s)\ncommand: PYTHONPATH=. ./venv/bin/python -m tools.store_value_diff' "$PWD" "$(git rev-parse HEAD)"; printf ' %q' "${ARGS[@]}"; echo ' [--json-summary]'; } > $OUT/compare_$NAME.command
PYTHONPATH=. ./venv/bin/python -m tools.store_value_diff "${ARGS[@]}" > $OUT/compare_$NAME.txt 2> $OUT/compare_$NAME.stderr; echo $? > $OUT/compare_$NAME.exit
PYTHONPATH=. ./venv/bin/python -m tools.store_value_diff "${ARGS[@]}" --json-summary > $OUT/compare_$NAME.json 2> $OUT/compare_$NAME.json.stderr; echo $? > $OUT/compare_$NAME.json.exit
echo "compare $NAME: text exit $(cat $OUT/compare_$NAME.exit), json exit $(cat $OUT/compare_$NAME.json.exit)"
