#!/bin/bash
# phase-arrays prompt 02 (adapted from qcd-consistent-eos prompt 04's script) §2.3 steps 1 and 2: the SHA-256 of every file of a new store, then its
# reading, made in the worktree that wrote it. Usage: read_store.sh SLUG(L|Q|C) STORE_NAME
SLUG=$1; STORE=$2
MAIN=/Users/ds283/Documents/Code/SecondaryGWKit
O=$MAIN/var/phase-arrays-02
cd "$MAIN" || exit 1
shasum -a 256 var/datastores/$STORE.sqlite var/datastores/$STORE-shard000[0-3].sqlite > $O/out/sha256_at_end_of_build_$SLUG.txt || exit 1
ls var/datastores/$STORE* > $O/out/files_at_end_of_build_$SLUG.txt
cd "$MAIN-pa02" || exit 1
{
  echo "tree HEAD $(git rev-parse HEAD); store $STORE; reading $SLUG.jsonl.gz; $(date '+%F %T %z')"
  PYTHONPATH=. ./venv/bin/python -m tools.store_value_diff --read $MAIN/var/datastores/$STORE.sqlite --out $O/readings/$SLUG.jsonl.gz
  rc=$?
  echo "exit $rc $(date '+%F %T %z')"
  exit $rc
} > $O/out/read_$SLUG.txt 2>&1
rc=$?
cat $O/out/read_$SLUG.txt
exit $rc
