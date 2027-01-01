#!/bin/bash
# phase-arrays prompt 02 (adapted from qcd-consistent-eos prompt 04's script) §2.5: `runregistrykit store fingerprint` on each new store, in the worktree,
# without --write; then the digest beside the one its run recorded in status.json.
MAIN=/Users/ds283/Documents/Code/SecondaryGWKit
O=$MAIN/var/phase-arrays-02
cd "$MAIN-pa02" || exit 1
for spec in "L phase-arrays-02-lcdm" "Q phase-arrays-02-qcd" "C phase-arrays-02-consistent"; do
  set -- $spec
  { echo "# tree HEAD $(git rev-parse HEAD); store $2; $(date '+%F %T %z')"
    ./venv/bin/python -m runregistrykit store fingerprint $MAIN/var/datastores/$2.sqlite; rc=$?
    echo "# exit $rc"; } > $O/out/fingerprint_$1.txt 2>&1
  STATUS=$(ls -d $MAIN/var/runs/phase-arrays-02-$1-*/status.json)
  RECORDED=$($MAIN/venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["fingerprint"]["digest"])' "$STATUS")
  NOW=$(awk '/^digest:/{print $2}' $O/out/fingerprint_$1.txt)
  echo "$1: $(grep -E '^problems|^# exit' $O/out/fingerprint_$1.txt | tr '\n' ' '); now $NOW; recorded $RECORDED; $([ "$NOW" = "$RECORDED" ] && echo EQUAL || echo DIFFERENT)"
done | tee $O/out/fingerprint_compare.txt
