#!/bin/bash
# phase-arrays prompt 02 (adapted from qcd-consistent-eos prompt 04's script) §2.3 step 3: compare a kept "before" reading with the new one, in the
# worktree, once as text and once with --json-summary, with no --pair.
# Adapted from prompts/perturbation-sound-speed/certification/scripts/compare.sh.
# Usage: compare.sh NAME(C|L|Q)
NAME=$1
MAIN=/Users/ds283/Documents/Code/SecondaryGWKit
O=$MAIN/var/phase-arrays-02
OUT=$O/out
cd "$MAIN-pa02" || exit 1
ARGS=(--compare $MAIN/var/qcd-consistent-eos-04/readings/$NAME.jsonl.gz $O/readings/$NAME.jsonl.gz)
{ printf 'cwd %s (HEAD %s)\ncommand: PYTHONPATH=. ./venv/bin/python -m tools.store_value_diff' "$PWD" "$(git rev-parse HEAD)"; printf ' %q' "${ARGS[@]}"; echo ' [--json-summary]'; } > $OUT/compare_$NAME.command
PYTHONPATH=. ./venv/bin/python -m tools.store_value_diff "${ARGS[@]}" > $OUT/compare_$NAME.txt 2> $OUT/compare_$NAME.stderr; echo $? > $OUT/compare_$NAME.exit
PYTHONPATH=. ./venv/bin/python -m tools.store_value_diff "${ARGS[@]}" --json-summary > $OUT/compare_$NAME.json 2> $OUT/compare_$NAME.json.stderr; echo $? > $OUT/compare_$NAME.json.exit
echo "compare $NAME: text exit $(cat $OUT/compare_$NAME.exit), json exit $(cat $OUT/compare_$NAME.json.exit)"
