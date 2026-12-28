#!/bin/bash
# perturbation-sound-speed prompt 02 §2.3 step 2: read one store in the worktree that wrote it.
# Adapted from handover 24's read_store.sh. Usage: read_store.sh TREE(before|after) STORE_NAME READING_NAME
TREE=$1; STORE=$2; OUT=$3
MAIN=/Users/ds283/Documents/Code/SecondaryGWKit
O=$MAIN/var/perturbation-sound-speed-02
cd /Users/ds283/Documents/Code/SecondaryGWKit-ss02-$TREE || exit 1
echo "tree $TREE HEAD $(git rev-parse HEAD); store $STORE; reading $OUT.jsonl.gz; $(date '+%F %T %z')"
PYTHONPATH=. ./venv/bin/python -m tools.store_value_diff --read $MAIN/var/datastores/$STORE.sqlite --out $O/readings/$OUT.jsonl.gz
rc=$?
echo "exit $rc $(date '+%F %T %z')"
exit $rc
